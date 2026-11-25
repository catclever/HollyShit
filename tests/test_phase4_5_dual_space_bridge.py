"""
Verification & Regression Test Suite for Task #059:
Phase 4/5 Dual-Space Semantic Planning (z_god) + Conditional Z_clause Flow Bridge + Native Subspace Binding.

Covers:
  1) Masked `encode_tokens` & `encode_clause_bank_dual` single-pass invariance:
     - Mutating <PAD>-masked positions (`attention_mask == 0` / `w == pad_token_id`) yields EXACT `0.0` diff.
     - Invalid clause rows (`clause_valid_mask == False`) are strictly zeroed in both `z_bank` and `s_bank`.
     - `encode_clause_bank_dual` matches separate `encode_tokens` + `hippo_oracle` and `encoder(...)` outputs.
  2) `FlowMatching1DUnet.bind_encoder_subspace(encoder)`:
     - Orthonormalizes `encoder.char_subspace_proj.weight.T` (`P.T @ P == I_32`, max abs error < 1e-5) and sets `subspace_locked == 1`.
     - Preserves `subspace_proj` untouched across `calibrate_manifold` steps while calibrating `manifold_mean` / `manifold_std`.
     - Unlocked fallback mode uses per-feature mean centering (preventing scalar-mean PC1 bias under large constant feature offsets).
     - Preserves already-calibrated (`calib_steps > 0`) checkpoints on `load_state_dict(strict=True)` (including legacy checkpoints without `subspace_locked`) and refuses to overwrite when `bind_encoder_subspace(..., force=False)` is called.
  3) `MultiStreamRightBrain` v5 Dual-Space forward/backward, BFloat16/FP32 calibration safety, v4->v5 checkpoint upgrade, and legacy single-space backward compatibility:
     - Verified non-zero gradients into `main_stream`, `sem_prior_head`, `sem_bridge_proj`, `prior_head`, and `flow_matcher`.
     - `calibrate_s` & `calibrate_z` BFloat16 safety (#035 / #052) and zero-padding preservation in `normalize_s`.
     - Simulated v4 checkpoint `load_state_dict(strict=True)` upgrade hook without polluting non-persistent buffers (#045).
     - Legacy `s_discourse_seq=None` mode preserves `dual_space_active == False`, `sem_nll == 0.0`, `sem_cos == 0.0`.
  4) 40-step synthetic 2-clause sequence Dual-Space training convergence & end-to-end closed-loop rollout:
     - `total_loss` decreases significantly, `sem_cos > 0.85`, `thought_cos > 0.80`.
     - End-to-end closed-loop rollout (`step` / `step_clause` / `sample_candidate_clauses` -> `LeftBrainCrystallizer` -> `ContinuousToTextTranslatorCUDA` -> `encode_dual` re-encode) runs cleanly without NaNs or shape mismatches.
"""

import os
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.phase1_charencoder_cuda import TinyCharEncoderCUDA
from model.phase4_hippo_oracle import HiPPOOracleCUDA
from model.phase2_translator_cuda import ContinuousToTextTranslatorCUDA
from model.phase4_flow_unet_cuda import (
    FlowMatching1DUnet,
    LeftBrainCrystallizer,
)
from model.phase5_bicameral_right_brain import (
    MultiStreamRightBrain,
    crystallize_with_optional_attractors,
)
from training.train_phase5_mamba_flow_cuda import (
    encode_tokens,
    encode_clause_bank_to_2d,
    encode_clause_bank_dual,
)


def test_1_masked_encode_tokens_and_dual_clause_bank() -> None:
    print("▶ [Test 1] Masked encode_tokens & encode_clause_bank_dual single-pass invariance...")
    torch.manual_seed(101)
    pad_id = 0
    vocab_size = 256
    encoder = TinyCharEncoderCUDA(
        vocab_size=vocab_size,
        d_model=1024,
        n_heads=8,
        n_layers=2,
        max_seq_len=64,
        z_dim=1024,
        d_sub=32,
        pad_token_id=pad_id,
    ).eval()
    unet = LeftBrainCrystallizer(hidden_dim=1024, cond_dim=1024, num_layers=2, num_subbands=32).eval()
    unet.bind_encoder_subspace(encoder)
    hippo = HiPPOOracleCUDA(hidden_dim=1024, N=64, num_subbands=32).eval()

    # 1a. Explicit attention_mask invariance when mutating masked-out token IDs
    B, L = 3, 16
    w_a = torch.randint(4, vocab_size, (B, L))
    mask = torch.zeros((B, L), dtype=torch.float32)
    mask[0, :7] = 1.0
    mask[1, :11] = 1.0
    mask[2, :5] = 1.0

    w_b = w_a.clone()
    # Mutate every masked-out slot (`mask == 0`) with totally different token IDs
    w_b[mask == 0] = torch.randint(4, vocab_size, (int((mask == 0).sum().item()),))

    with torch.no_grad():
        h_a = encoder.encode_tokens(w_a, mask)
        h_b = encoder.encode_tokens(w_b, mask)
        pad_diff = (h_a - h_b).abs().max().item()
        pad_zero_norm = h_a[mask == 0].abs().max().item()

    assert pad_diff == 0.0, f"Expected exact 0.0 <PAD> invariance diff, got {pad_diff}"
    assert pad_zero_norm == 0.0, f"Expected masked positions to be strictly 0.0, got {pad_zero_norm}"

    # 1b. encode_clause_bank_dual single-pass equivalence & invalid clause zeroing
    M = 4
    w_bank = torch.randint(4, vocab_size, (2, M, L))
    w_bank[:, :, 10:] = pad_id
    clause_valid = torch.tensor([[True, True, False, False], [True, False, True, False]])

    with torch.no_grad():
        # Pre-calibrate unet so both calls share fixed normalization stats
        x_cal = encode_tokens(encoder, w_bank[0, :2])
        unet.calibrate_manifold(x_cal, valid_mask=(w_bank[0, :2] != pad_id))

        z_dual, s_dual_god = encode_clause_bank_dual(
            encoder, unet, hippo, w_bank, clause_valid, pad_token_id=pad_id, semantic_source="z_god"
        )
        z_dual_pool, s_dual_pool = encode_clause_bank_dual(
            encoder, unet, hippo, w_bank, clause_valid, pad_token_id=pad_id, semantic_source="s_pool"
        )
        z_single = encode_clause_bank_to_2d(encoder, unet, hippo, w_bank, clause_valid, pad_token_id=pad_id)

        # Verify invalid clause rows are strictly 0.0
        assert z_dual[~clause_valid].abs().max().item() == 0.0, "Invalid clause rows in z_bank must be strictly 0.0"
        assert s_dual_god[~clause_valid].abs().max().item() == 0.0, "Invalid clause rows in s_bank (z_god) must be strictly 0.0"
        assert s_dual_pool[~clause_valid].abs().max().item() == 0.0, "Invalid clause rows in s_bank (s_pool) must be strictly 0.0"

        # Verify single-pass z_bank matches encode_clause_bank_to_2d
        z_diff = (z_dual - z_single).abs().max().item()
        assert z_diff < 1e-5, f"z_dual vs z_single mismatch: {z_diff}"
        assert (z_dual - z_dual_pool).abs().max().item() < 1e-6

        # Verify s_dual_god matches direct encoder.forward on valid clauses
        s_ref = encoder(w_bank[0, :2], (w_bank[0, :2] != pad_id).float())
        s_diff = (s_dual_god[0, :2] - s_ref).abs().max().item()
        assert s_diff < 1e-5, f"s_dual_god vs encoder.forward mismatch: {s_diff}"

    print(f"   ✅ Passed! pad_diff={pad_diff:.1e}, z_diff={z_diff:.2e}, s_diff={s_diff:.2e}")


def test_2_flow_unet_subspace_binding_and_calibration() -> None:
    print("▶ [Test 2] FlowMatching1DUnet.bind_encoder_subspace & per-feature PCA fallback...")
    torch.manual_seed(202)
    encoder = TinyCharEncoderCUDA(vocab_size=128, d_model=1024, n_heads=8, n_layers=1, d_sub=32).eval()
    #Perturb char_subspace_proj slightly away from exact orthogonality to test QR orthonormalization
    with torch.no_grad():
        encoder.char_subspace_proj.weight.add_(0.05 * torch.randn_like(encoder.char_subspace_proj.weight))

    unet = FlowMatching1DUnet(hidden_dim=1024, cond_dim=1024, num_layers=2, num_subbands=32)
    assert int(unet.subspace_locked.item()) == 0

    bound_ok = unet.bind_encoder_subspace(encoder)
    assert bound_ok is True
    assert int(unet.subspace_locked.item()) == 1

    P = unet.subspace_proj.detach().float()
    eye_err = (P.T @ P - torch.eye(32)).abs().max().item()
    assert eye_err < 1e-5, f"Expected orthonormal P.T @ P == I_32, got max err {eye_err}"

    # Verify colinear span with encoder.char_subspace_proj.weight.T: ||(I - P P^T) W^T||_F ~ 0
    W_t = encoder.char_subspace_proj.weight.detach().float().T
    proj_residual = (W_t - P @ (P.T @ W_t)).norm().item() / W_t.norm().item()
    assert proj_residual < 1e-5, f"QR subspace does not span char_subspace_proj.weight.T: {proj_residual}"

    # Verify calibrate_manifold preserves locked subspace_proj across steps
    P_locked_copy = unet.subspace_proj.detach().clone()
    x_sample = torch.randn(4, 16, 1024, dtype=torch.bfloat16) + 3.0
    v_mask = torch.ones(4, 16, dtype=torch.bool)
    unet.calibrate_manifold(x_sample, valid_mask=v_mask)
    unet.calibrate_manifold(x_sample, valid_mask=v_mask)
    assert int(unet.calib_steps.item()) == 2
    subspace_drift = (unet.subspace_proj - P_locked_copy).abs().max().item()
    assert subspace_drift == 0.0, f"Locked subspace_proj drifted during calibrate_manifold: {subspace_drift}"

    # Verify already-calibrated checkpoint refuses overwrite unless force=True, and legacy ckpt upgrade sets subspace_locked=1
    legacy_sd = {k: v.clone() for k, v in unet.state_dict().items() if k != "subspace_locked"}
    custom_q, _ = torch.linalg.qr(torch.randn(1024, 32))
    legacy_sd["subspace_proj"] = custom_q.clone()
    legacy_sd["calib_steps"] = torch.tensor(12, dtype=torch.long)

    unet_resumed = FlowMatching1DUnet(hidden_dim=1024, cond_dim=1024, num_layers=2, num_subbands=32)
    unet_resumed.load_state_dict(legacy_sd, strict=True)
    assert int(unet_resumed.subspace_locked.item()) == 1, "Legacy calibrated ckpt should auto-lock subspace_proj!"
    assert (unet_resumed.subspace_proj - custom_q).abs().max().item() < 1e-6
    assert unet_resumed.bind_encoder_subspace(encoder, force=False) is False, "Must not overwrite calibrated ckpt subspace!"
    assert (unet_resumed.subspace_proj - custom_q).abs().max().item() < 1e-6

    # Verify unlocked fallback mode centers per-feature (no scalar-mean PC1 bias!)
    unet_fallback = FlowMatching1DUnet(hidden_dim=1024, cond_dim=1024, num_layers=2, num_subbands=32)
    assert int(unet_fallback.subspace_locked.item()) == 0
    # Create synthetic tokens with a huge constant per-feature mean vector `mu_bias` orthogonal to actual variance
    mu_bias = torch.randn(1, 1, 1024) * 50.0
    mu_bias_unit = F.normalize(mu_bias.reshape(-1), dim=0)
    # True signal varies only in a random 8-D subspace orthogonal to mu_bias
    raw_basis = torch.randn(1024, 8)
    raw_basis = raw_basis - torch.outer(mu_bias_unit, mu_bias_unit @ raw_basis)
    q_sig, _ = torch.linalg.qr(raw_basis)
    coeffs = torch.randn(8, 32, 8) * 2.0
    x_biased = coeffs @ q_sig.T + mu_bias  # (8, 32, 1024)
    unet_fallback.calibrate_manifold(x_biased, valid_mask=torch.ones(8, 32, dtype=torch.bool))
    # Top PC column `subspace_proj[:, 0]` should be orthogonal to `mu_bias_unit`!
    pc1_bias_leak = torch.abs(unet_fallback.subspace_proj[:, 0] @ mu_bias_unit).item()
    assert pc1_bias_leak < 0.05, f"Fallback PCA leaked constant feature offset into PC1: {pc1_bias_leak}"

    print(f"   ✅ Passed! eye_err={eye_err:.2e}, proj_res={proj_residual:.2e}, pc1_bias_leak={pc1_bias_leak:.4f}")


def test_3_right_brain_v5_dual_space_grad_bf16_and_upgrade() -> None:
    print("▶ [Test 3] MultiStreamRightBrain v5 Dual-Space gradients, BF16 calibration & v4->v5 upgrade...")
    torch.manual_seed(303)
    D = 1024
    rb = MultiStreamRightBrain(
        d_clause=D,
        d_mamba=D,
        n_layers_main=2,
        n_layers_aux=1,
        num_flow_layers=2,
        num_bands=32,
        sem_bands=6,
        num_branches=4,
        train_ode_steps=2,
    )
    rb.train()

    # 3a. BFloat16 calibration & padding preservation in normalize_s
    s_bf16 = torch.randn(6, 4, D, dtype=torch.bfloat16) * 2.5 + 0.7
    s_bf16[:, -1, :] = 0.0  # padded row
    z_bf16 = torch.randn(6, 4, D, dtype=torch.bfloat16) * 1.8 - 0.3
    z_bf16[:, -1, :] = 0.0

    assert rb.calibrate_s(s_bf16) is True
    assert rb.flow_matcher.calibrate_z(z_bf16) is True
    assert int(rb.s_calib_steps.item()) == 1
    assert rb.s_mean.dtype == torch.float32 and rb.s_std.dtype == torch.float32
    s_norm_out = rb.normalize_s(s_bf16.float())
    assert s_norm_out[:, -1, :].abs().max().item() == 0.0, "normalize_s must preserve all-zero padding rows at 0.0!"

    # 3b. Dual-Space forward + backward gradient flow into all 5 key subsystems
    target_valid = torch.tensor([[True, True, False]] * 6)
    stop_labels = torch.tensor([[0.0, 1.0, 0.0]] * 6)
    rb.zero_grad(set_to_none=True)
    loss, metrics = rb.compute_loss(
        z_discourse_seq=z_bf16.float(),
        target_valid_mask=target_valid,
        stop_labels=stop_labels,
        s_discourse_seq=s_bf16.float(),
        sem_self_cond_prob=0.5,
        return_metrics=True,
    )
    assert torch.isfinite(loss), f"Non-finite Dual-Space loss: {loss}"
    assert metrics["dual_space_active"] is True
    assert metrics["sem_nll"] != 0.0
    loss.backward()

    subsystems = {
        "main_stream": rb.main_stream,
        "sem_prior_head": rb.sem_prior_head,
        "sem_bridge_proj": rb.sem_bridge_proj,
        "prior_head": rb.prior_head,
        "flow_matcher": rb.flow_matcher,
    }
    grad_norms = {}
    for name, mod in subsystems.items():
        gn = sum(
            (p.grad.detach().float().norm().item() ** 2 for p in mod.parameters() if p.grad is not None)
        ) ** 0.5
        assert math_isfinite_positive(gn), f"Subsystem '{name}' received zero or NaN gradient (norm={gn})!"
        grad_norms[name] = gn

    # 3c. Legacy single-space mode (`s_discourse_seq=None`) backward compatibility
    rb.zero_grad(set_to_none=True)
    loss_leg, metrics_leg = rb.compute_loss(
        z_discourse_seq=z_bf16.float(),
        target_valid_mask=target_valid,
        stop_labels=stop_labels,
        s_discourse_seq=None,
        return_metrics=True,
    )
    assert torch.isfinite(loss_leg)
    assert metrics_leg["dual_space_active"] is False
    assert metrics_leg["sem_nll"] == 0.0
    assert metrics_leg["sem_cos"] == 0.0

    # Also test forward_context when s_main_seq is passed WITHOUT z_main_seq / z_lookback_seq
    ctx_s_only = rb.forward_context(z_main_seq=None, s_main_seq=s_bf16.float()[:, :2])
    assert ctx_s_only["h"].shape == (6, 2, D) and torch.isfinite(ctx_s_only["h"]).all()

    # 3d. Simulated v4 -> v5 checkpoint upgrade via load_state_dict(strict=True)
    v4_sd = {}
    v5_prefixes = ("s_mean", "s_std", "s_calib_steps", "sem_prior_head.", "sem_bridge_proj.", "z_to_s_bridge.")
    for k, v in rb.state_dict().items():
        if any(k == p or k.startswith(p) for p in v5_prefixes):
            continue
        v4_sd[k] = v.clone()
    v4_sd["flow_matcher.flow_version"] = torch.tensor(4, dtype=torch.long)

    rb_upgraded = MultiStreamRightBrain(
        d_clause=D, d_mamba=D, n_layers_main=2, n_layers_aux=1, num_flow_layers=2, num_bands=32, sem_bands=6
    )
    rb_upgraded.load_state_dict(v4_sd, strict=True)
    assert int(rb_upgraded.flow_matcher.flow_version.item()) == 5
    # Ensure non-persistent buffers were NOT leaked into state_dict (#045)
    up_sd_keys = set(rb_upgraded.state_dict().keys())
    for forbidden in ("flow_matcher.legendre_basis", "flow_matcher._char_slot_codebook", "flow_matcher.branch_load_ema"):
        assert forbidden not in up_sd_keys, f"Non-persistent buffer '{forbidden}' leaked into state_dict!"

    gn_str = ", ".join(f"{k}={v:.3e}" for k, v in grad_norms.items())
    print(f"   ✅ Passed! Grad norms: {gn_str}")


def math_isfinite_positive(val: float) -> bool:
    return (val == val) and (val != float("inf")) and (val > 0.0)


def test_4_dual_space_convergence_and_closed_loop_rollout() -> None:
    print("▶ [Test 4] 40-step synthetic 2-clause convergence & closed-loop bicameral rollout...")
    torch.manual_seed(404)
    pad_id = 0
    vocab_size = 128
    seq_len = 16
    D = 256
    nb = 16  # d_sub = 16 (fast & exact Legendre 16x16=256 for rapid 40-step convergence)

    # 4a. 40-step Dual-Space synthetic 2-clause sequence convergence test
    rb_fast = MultiStreamRightBrain(
        d_clause=D,
        d_mamba=D,
        n_layers_main=2,
        n_layers_aux=1,
        num_flow_layers=2,
        num_bands=nb,
        sem_bands=4,
        prior_hidden=D,
        num_branches=4,
        train_ode_steps=2,
    )
    rb_fast.train()

    # Construct 4 distinct deterministic 2-clause transitions: (clause 0 -> clause 1)
    B = 4
    s_seq = F.normalize(torch.randn(B, 2, D), dim=-1) * (D ** 0.5)
    z_seq = F.normalize(torch.randn(B, 2, D), dim=-1) * (D ** 0.5)
    valid_mask = torch.ones((B, 1), dtype=torch.bool)
    stop_lbl = torch.ones((B, 1), dtype=torch.float32)

    # Pre-calibrate whitening buffers on the synthetic manifold so metrics are measured in fixed coordinates
    for _ in range(5):
        rb_fast.calibrate_s(s_seq.reshape(-1, D), momentum=0.5)
        rb_fast.flow_matcher.calibrate_z(z_seq.reshape(-1, D), momentum=0.5)
    rb_fast.s_calib_steps.fill_(50)
    rb_fast.flow_matcher.calib_steps.fill_(50)

    opt = torch.optim.AdamW(rb_fast.parameters(), lr=2.5e-3, weight_decay=1e-4)
    first_loss = None
    last_metrics = {}
    for step in range(1, 41):
        opt.zero_grad(set_to_none=True)
        loss, m = rb_fast.compute_loss(
            z_discourse_seq=z_seq,
            target_valid_mask=valid_mask,
            stop_labels=stop_lbl,
            s_discourse_seq=s_seq,
            sem_self_cond_prob=0.35,
            return_metrics=True,
        )
        if first_loss is None:
            first_loss = m["total_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rb_fast.parameters(), 1.0)
        opt.step()
        last_metrics = m

    # Evaluate deterministic convergence with clean conditioning (sem_self_cond_prob=1.0 uses learned sem_prior_head!)
    rb_fast.eval()
    with torch.no_grad():
        _, eval_m = rb_fast.compute_loss(
            z_discourse_seq=z_seq,
            target_valid_mask=valid_mask,
            stop_labels=stop_lbl,
            s_discourse_seq=s_seq,
            sem_self_cond_prob=1.0,
            return_metrics=True,
        )

    final_loss = eval_m["total_loss"]
    sem_cos = eval_m["sem_cos"]
    thought_cos = eval_m["thought_cos"]
    print(
        f"   📈 40-step convergence: loss {first_loss:.3f} -> {final_loss:.3f} | "
        f"sem_cos={sem_cos:.4f} (>0.85) | thought_cos={thought_cos:.4f} (>0.80)"
    )
    assert final_loss < first_loss, f"Expected total_loss to decrease: {first_loss:.4f} -> {final_loss:.4f}"
    assert sem_cos > 0.85, f"Expected sem_cos > 0.85 after 40 steps, got {sem_cos:.4f}"
    assert thought_cos > 0.80, f"Expected thought_cos > 0.80 after 40 steps, got {thought_cos:.4f}"

    # 4b. End-to-End 1024-D Closed-Loop Rollout Test
    encoder = TinyCharEncoderCUDA(
        vocab_size=vocab_size, d_model=1024, n_heads=8, n_layers=1, max_seq_len=64, z_dim=1024, d_sub=32, pad_token_id=pad_id
    ).eval()
    unet = LeftBrainCrystallizer(hidden_dim=1024, cond_dim=1024, num_layers=2, num_subbands=32).eval()
    unet.bind_encoder_subspace(encoder)
    hippo = HiPPOOracleCUDA(hidden_dim=1024, N=64, num_subbands=32).eval()
    translator = ContinuousToTextTranslatorCUDA(d_model=1024, vocab_size=vocab_size).eval()
    unet.bind_translator_codebook(translator)

    rb_full = MultiStreamRightBrain(
        d_clause=1024, d_mamba=1024, n_layers_main=1, n_layers_aux=1, num_flow_layers=1, num_bands=32, sem_bands=6
    ).eval()
    rb_full.bind_left_brain_manifold(encoder, unet, translator)

    w_ctx = torch.randint(4, vocab_size, (2, 3, seq_len))
    w_ctx[:, :, 12:] = pad_id
    ctx_valid = torch.ones((2, 3), dtype=torch.bool)

    with torch.no_grad():
        z_ctx, s_ctx = encode_clause_bank_dual(
            encoder, unet, hippo, w_ctx, ctx_valid, pad_token_id=pad_id, semantic_source="z_god"
        )
        rb_full.flow_matcher.calibrate_z(z_ctx.reshape(-1, 1024))
        rb_full.calibrate_s(s_ctx.reshape(-1, 1024))

        # Test sample_next_clauses(return_dual=True)
        z_next_seq, s_next_seq = rb_full.sample_next_clauses(
            z_ctx[:, :2], s_in=s_ctx[:, :2], ode_steps=2, return_dual=True
        )
        assert z_next_seq.shape == (2, 2, 1024) and s_next_seq.shape == (2, 2, 1024)
        assert torch.isfinite(z_next_seq).all() and torch.isfinite(s_next_seq).all()

        # Test sample_candidate_clauses in Dual-Space mode
        z_cands, cand_scores, cand_info = rb_full.sample_candidate_clauses(
            z_ctx[:, :2], s_discourse_seq=s_ctx[:, :2], steps=2, num_candidates=4
        )
        assert z_cands.shape == (2, 4, 1024) and cand_scores.shape == (2, 4)
        assert "s_pred" in cand_info and cand_info["s_pred"].shape == (2, 1024)
        assert torch.isfinite(z_cands).all() and torch.isfinite(cand_scores).all()

        # Test closed-loop step_clause -> LeftBrainCrystallizer -> Translator -> encode_dual re-encode -> step
        z_th_1, h_1, st_1, info_1 = rb_full.step_clause(
            z_curr=z_ctx[:, 0], s_curr=s_ctx[:, 0], ode_steps=2, return_all=True
        )
        assert z_th_1.shape == (2, 1024) and "s_pred" in info_1
        x_gen = crystallize_with_optional_attractors(
            unet, z_th_1, None, None, None, steps=2, seq_len=seq_len
        )
        assert x_gen.shape == (2, seq_len, 1024) and torch.isfinite(x_gen).all()
        pred_ids = translator.decode_greedy(x_gen)
        # Ensure at least 1 non-pad token per row for re-encoding test
        pred_ids[:, 0] = torch.clamp(pred_ids[:, 0], min=4)
        re_mask = (pred_ids != pad_id)
        dual_re = encoder.encode_dual(pred_ids, re_mask.float(), return_hidden=True)
        s_re = dual_re["z_god"]
        z_re = hippo(
            unet.normalize(dual_re["h_tokens"]),
            return_sequence=False,
            valid_mask=re_mask,
            subspace_proj=unet.subspace_proj,
        )
        z_th_2, h_2, st_2, info_2 = rb_full.step_clause(
            z_curr=z_re, s_curr=s_re, states=st_1, ode_steps=2, return_all=True
        )
        assert z_th_2.shape == (2, 1024) and torch.isfinite(z_th_2).all()
        assert st_2["history_z"].shape == (2, 2, 1024)

    print("   ✅ Passed! Closed-loop rollout shapes and numerics verified cleanly.")


def main() -> None:
    print("=" * 88)
    print("🧪 Running Task #059 Phase 4/5 Dual-Space Bridge Verification Suite")
    print("=" * 88)
    test_1_masked_encode_tokens_and_dual_clause_bank()
    test_2_flow_unet_subspace_binding_and_calibration()
    test_3_right_brain_v5_dual_space_grad_bf16_and_upgrade()
    test_4_dual_space_convergence_and_closed_loop_rollout()
    print("=" * 88)
    print("🎉 ALL 4 TEST GROUPS PASSED SUCCESSFULLY!")
    print("=" * 88)


if __name__ == "__main__":
    main()
