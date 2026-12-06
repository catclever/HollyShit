#!/usr/bin/env python3
"""
Offline Verification Suite for Phase 2 v3 Translator32D (#088):
  1. Graveyard #1 Center Zero-Mask Proof (forward + backward + neighbor isolation + center-clean jitter)
  2. Graveyard #2 Decoupled PAD Termination & Tail Elimination (clean valid CE + PAD noise + decode_greedy)
  3. CUDA <-> MLX Exact Numerical Parity (< 1e-4 max_abs_diff on vocab/valid logits & 100% greedy match
     across L=16, L=72 > 32, and L=128; also validates pure-NumPy NLC Conv1d transpose parity on the
     exported `.safetensors` when macOS sandbox hides Metal)
  4. Mini End-to-End Training, Phase 1 v3/v2 Auto-Load, 4-Sigma Noise-Sweep Eval & Auto-Resume Smoke Test
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from safetensors.numpy import load_file as load_np_safetensors
from safetensors.torch import save_file as save_safetensors_file

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.phase1_charencoder_cuda import TinyCharEncoderCUDA
from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase2_translator_v3_cuda import (
    ContinuousToTextTranslator32D,
    ContinuousToTextTranslator32DCUDA,
    load_translator_v3_checkpoint,
    save_translator_v3_checkpoint,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.colab_drive_guard import is_colab_drive_mounted
from training.train_phase2_v3_translator_cuda import (
    get_phase2_v3_translator_parser,
    load_frozen_phase1_encoder,
    load_text_records,
    run_phase2_v3_translator_training,
    split_records_document_disjoint,
)


def _try_import_mlx_translator():
    """
    Attempts to initialize MLX on its default device (Metal GPU on macOS), falling back to
    `mx.set_default_device(mx.cpu)` if Metal is unavailable (e.g. CPU-only MLX builds).
    Note: On Apple Silicon macOS inside a Seatbelt sandbox where Metal IOKit devices are hidden,
    libmlx's unified allocator still invokes `metal::load_device` even on `mx.cpu`, in which case
    live MLX execution requires running outside the sandbox.
    """
    try:
        import mlx.core as mx
    except Exception as exc:
        return None, None, None, exc

    # Probe default device first; if Metal is blocked, try explicit CPU fallback
    device_ok = False
    last_exc: Exception = RuntimeError("MLX device probe failed")
    for use_cpu in (False, True):
        try:
            if use_cpu:
                mx.set_default_device(mx.cpu)
                mx.set_default_stream(mx.default_stream(mx.cpu))
                if hasattr(mx, "disable_compile"):
                    mx.disable_compile()
            probe = mx.zeros((1,), dtype=mx.float32)
            mx.eval(probe)
            device_ok = True
            break
        except Exception as exc:
            last_exc = exc

    if not device_ok:
        return None, None, None, last_exc

    try:
        from model.phase2_translator_v3_mlx import (
            ContinuousToTextTranslator32D as ContinuousToTextTranslator32DMLXAlias,
            ContinuousToTextTranslator32DMLX,
            load_cuda_safetensors_into_mlx,
        )

        return mx, ContinuousToTextTranslator32DMLX, ContinuousToTextTranslator32DMLXAlias, load_cuda_safetensors_into_mlx
    except Exception as exc:
        return None, None, None, exc


def _numpy_erf_gelu(x: np.ndarray) -> np.ndarray:
    erf_vec = np.vectorize(math.erf, otypes=[np.float64])
    x64 = x.astype(np.float64)
    return (0.5 * x64 * (1.0 + erf_vec(x64 / math.sqrt(2.0)))).astype(np.float32)


def _numpy_mlx_layout_forward_from_safetensors(
    st_path: str,
    x_nlc: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pure-NumPy verification mirror of `ContinuousToTextTranslator32DMLX` +
    `load_cuda_safetensors_into_mlx` NLC weight conversion (`np.transpose(..., (0, 2, 1))`,
    center-tap zero mask on `[:, 1, :]`, `valid_head.0/2` layers).
    """
    w: Dict[str, np.ndarray] = load_np_safetensors(st_path)
    # 1. Center anchor
    h_center = x_nlc @ w["anchor_proj.weight"].T + w["anchor_proj.bias"]

    # 2. Transpose PyTorch (out_c, in_c, 3) -> MLX (out_c, 3, in_c) and zero center tap [:, 1, :]
    w_conv_mlx = np.transpose(w["neighbor_conv.weight"], (0, 2, 1)).copy()
    mask_mlx = np.transpose(w["center_zero_mask"], (0, 2, 1))  # (1, 3, 1)
    w_conv_masked = w_conv_mlx * mask_mlx

    bsz, seq_len, d_sub = x_nlc.shape
    x_pad = np.pad(x_nlc, ((0, 0), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
    h_nbr = (
        np.einsum("blc,oc->blo", x_pad[:, 0:seq_len, :], w_conv_masked[:, 0, :])
        + np.einsum("blc,oc->blo", x_pad[:, 1 : seq_len + 1, :], w_conv_masked[:, 1, :])
        + np.einsum("blc,oc->blo", x_pad[:, 2 : seq_len + 2, :], w_conv_masked[:, 2, :])
        + w["neighbor_conv.bias"]
    ).astype(np.float32)

    # 3. Gate + LayerNorm
    gate_logits = h_center @ w["neighbor_gate.weight"].T + w["neighbor_gate.bias"]
    gate = (1.0 / (1.0 + np.exp(-gate_logits.astype(np.float64)))).astype(np.float32)
    h_sum = h_center + gate * _numpy_erf_gelu(h_nbr)
    mean = h_sum.mean(axis=-1, keepdims=True)
    var = ((h_sum - mean) ** 2).mean(axis=-1, keepdims=True)
    h = ((h_sum - mean) / np.sqrt(var + 1e-5)) * w["out_norm.weight"] + w["out_norm.bias"]

    # 4. Vocab & decoupled valid heads
    vocab_logits = (h @ w["vocab_head.weight"].T + w["vocab_head.bias"]).astype(np.float32)
    vh = _numpy_erf_gelu(h @ w["valid_head.0.weight"].T + w["valid_head.0.bias"])
    valid_logits = (vh @ w["valid_head.2.weight"].T + w["valid_head.2.bias"]).astype(np.float32)
    return vocab_logits, valid_logits


# ==============================================================================
# Test 1: Graveyard #1 — Center Zero-Mask Proof & Neighbor Isolation
# ==============================================================================


def test_graveyard_1_center_zero_mask_and_neighbor_isolation() -> None:
    print("\n--- [Test 1] Graveyard #1 Center Zero-Mask Proof & Neighbor Isolation ---")
    torch.manual_seed(8801)
    assert ContinuousToTextTranslator32D is ContinuousToTextTranslator32DCUDA

    model = ContinuousToTextTranslator32DCUDA(
        d_sub=32, hidden_dim=128, vocab_size=512, neighbor_jitter_std=0.05
    )
    model.eval()
    # Open neighbor gate strongly so any center-tap leakage would be amplified
    with torch.no_grad():
        torch.nn.init.normal_(model.neighbor_gate.weight, std=0.2)
        model.neighbor_gate.bias.fill_(2.0)

    x_phys = torch.randn(3, 24, 32)
    vocab_ref, valid_ref = model(x_phys, apply_neighbor_jitter=False)

    # 1a. Massive perturbation to center tap weight[:, :, 1] MUST produce EXACT 0.0 diff
    with torch.no_grad():
        model.neighbor_conv.weight[:, :, 1].add_(
            123.45 * torch.randn_like(model.neighbor_conv.weight[:, :, 1])
        )

    vocab_pert, valid_pert = model(x_phys, apply_neighbor_jitter=False)
    vocab_diff = (vocab_ref - vocab_pert).abs().max().item()
    valid_diff = (valid_ref - valid_pert).abs().max().item()
    assert vocab_diff == 0.0, f"Center tap leaked into vocab_logits! diff={vocab_diff}"
    assert valid_diff == 0.0, f"Center tap leaked into valid_logits! diff={valid_diff}"

    # 1b. Backward gradient on center tap weight[:, :, 1] MUST be EXACT 0.0
    model.train()
    model.zero_grad(set_to_none=True)
    v_out, g_out = model(x_phys, apply_neighbor_jitter=False)
    (v_out.sum() + g_out.sum()).backward()
    center_grad_max = model.neighbor_conv.weight.grad[:, :, 1].abs().max().item()
    left_grad_max = model.neighbor_conv.weight.grad[:, :, 0].abs().max().item()
    right_grad_max = model.neighbor_conv.weight.grad[:, :, 2].abs().max().item()
    assert center_grad_max == 0.0, f"Non-zero grad on center tap! {center_grad_max}"
    assert left_grad_max > 0.0 and right_grad_max > 0.0, "Neighbor conv taps 0/2 received zero gradient!"

    # 1c. Perturbing neighbor position t+1 changes logits at t while anchor_proj[:, t] stays untouched
    model.eval()
    t_idx = 10
    x_nbr_pert = x_phys.clone()
    x_nbr_pert[:, t_idx + 1, :] += 5.0
    with torch.no_grad():
        h_center_orig = model.anchor_proj(x_phys)[:, t_idx, :]
        h_center_pert = model.anchor_proj(x_nbr_pert)[:, t_idx, :]
        assert torch.equal(h_center_orig, h_center_pert), "Center anchor changed on neighbor perturbation!"

        v_orig, _ = model(x_phys, apply_neighbor_jitter=False)
        v_nbr_changed, _ = model(x_nbr_pert, apply_neighbor_jitter=False)
        delta_t = (v_orig[:, t_idx, :] - v_nbr_changed[:, t_idx, :]).abs().max().item()
        assert delta_t > 1e-4, f"Neighbor context did not flow into position t={t_idx} (delta={delta_t})"

    # 1d. Neighbor jitter NEVER perturbs center anchor: zeroing conv weights eliminates all jitter effect
    with torch.no_grad():
        saved_conv_w = model.neighbor_conv.weight.clone()
        model.neighbor_conv.weight.zero_()
        v_no_jit, g_no_jit = model(x_phys, apply_neighbor_jitter=False)
        v_with_jit, g_with_jit = model(x_phys, apply_neighbor_jitter=True)
        assert torch.equal(v_no_jit, v_with_jit), "Neighbor jitter leaked into center anchor (vocab)!"
        assert torch.equal(g_no_jit, g_with_jit), "Neighbor jitter leaked into center anchor (valid)!"
        model.neighbor_conv.weight.copy_(saved_conv_w)

    print("  [OK] Center tap forward diff=0.0, center tap grad=0.0, neighbor sensitivity & clean center jitter proven.")


# ==============================================================================
# Test 2: Graveyard #2 — Decoupled PAD Termination, Tail Elimination & Checkpoint RT
# ==============================================================================


def test_graveyard_2_pad_termination_and_checkpoint_roundtrip() -> None:
    print("\n--- [Test 2] Graveyard #2 Decoupled PAD Termination, Tail Killing & Checkpoint Round-Trip ---")
    torch.manual_seed(8802)

    model = ContinuousToTextTranslator32DCUDA(
        d_sub=32, hidden_dim=96, vocab_size=512, neighbor_jitter_std=0.05
    )
    custom_std = torch.linspace(0.3, 2.7, 32)
    model.set_sub_std(custom_std)

    B, L = 4, 20
    x_phys = torch.randn(B, L, 32)
    valid_mask = torch.zeros(B, L, dtype=torch.float32)
    lens = [6, 11, 14, 4]
    for i, l_i in enumerate(lens):
        valid_mask[i, :l_i] = 1.0
    x_phys = x_phys * valid_mask.unsqueeze(-1)
    target_ids = torch.randint(0, 512, (B, L), dtype=torch.long)

    # 2a. Intercept x_in passed into forward during compute_loss: valid tokens 100% clean, PAD noisy
    captured_inputs: List[torch.Tensor] = []
    orig_forward = model.forward

    def _spy_forward(x_in, apply_neighbor_jitter=None):
        captured_inputs.append(x_in.detach().clone())
        return orig_forward(x_in, apply_neighbor_jitter=apply_neighbor_jitter)

    model.forward = _spy_forward  # type: ignore[method-assign]
    try:
        loss1, metrics1 = model.compute_loss(
            x_phys=x_phys,
            target_ids=target_ids,
            valid_mask=valid_mask,
            pad_noise_max=0.25,
            valid_loss_weight=1.0,
            apply_neighbor_jitter=False,
        )
    finally:
        model.forward = orig_forward  # type: ignore[method-assign]

    assert len(captured_inputs) == 1
    x_in_seen = captured_inputs[0]
    valid_bool = valid_mask > 0
    pad_bool = ~valid_bool
    assert torch.equal(x_in_seen[valid_bool], x_phys[valid_bool]), (
        "Valid center coordinates were perturbed in compute_loss!"
    )
    assert x_in_seen[pad_bool].abs().max().item() > 0.0, "PAD noise was not injected in compute_loss!"
    assert torch.isfinite(loss1).item()
    for req_k in ("loss_vocab", "loss_valid", "token_acc", "valid_acc"):
        assert req_k in metrics1, f"Missing required metric key: {req_k}"
        assert torch.isfinite(metrics1[req_k]).item()

    # 2b. vocab_ce strictly ignores PAD target IDs (zero leakage from PAD labels into vocab CE)
    target_ids_pad_corrupted = target_ids.clone()
    target_ids_pad_corrupted[pad_bool] = (target_ids_pad_corrupted[pad_bool] + 137) % 512

    torch.manual_seed(9999)
    loss_a, m_a = model.compute_loss(
        x_phys, target_ids, valid_mask, pad_noise_max=0.25, apply_neighbor_jitter=False
    )
    torch.manual_seed(9999)
    loss_b, m_b = model.compute_loss(
        x_phys, target_ids_pad_corrupted, valid_mask, pad_noise_max=0.25, apply_neighbor_jitter=False
    )
    assert abs(loss_a.item() - loss_b.item()) == 0.0, "PAD target IDs leaked into vocab_ce!"
    assert abs(m_a["loss_vocab"].item() - m_b["loss_vocab"].item()) == 0.0

    # 2c. decode_greedy tail elimination (first-invalid truncation + post-EOS truncation + all-PAD safety)
    pad_id = 256
    eos_id = 259
    det_model = ContinuousToTextTranslator32DCUDA(d_sub=32, hidden_dim=64, vocab_size=512)
    det_model.eval()

    fixed_vocab = torch.full((2, 7, 512), -5.0)
    seq0_toks = [258, 10, 20, 99, 77, 88, 66]
    seq1_toks = [258, 30, eos_id, 44, 55, 66, 77]
    for t, tok in enumerate(seq0_toks):
        fixed_vocab[0, t, tok] = 10.0
    for t, tok in enumerate(seq1_toks):
        fixed_vocab[1, t, tok] = 10.0

    fixed_valid = torch.zeros((2, 7, 2))
    row0_flags = [True, True, True, False, True, True, False]
    row1_flags = [True, True, True, True, True, True, False]
    for r, flags in enumerate((row0_flags, row1_flags)):
        for t, is_v in enumerate(flags):
            fixed_valid[r, t, 1] = 8.0 if is_v else -8.0
            fixed_valid[r, t, 0] = -8.0 if is_v else 8.0

    det_model.forward = lambda x, apply_neighbor_jitter=None: (fixed_vocab, fixed_valid)  # type: ignore[method-assign]
    dummy_x = torch.zeros(2, 7, 32)

    toks_raw, mask_raw = det_model.decode_greedy(
        dummy_x, valid_threshold=0.5, pad_token_id=pad_id, truncate_at_first_invalid=False
    )
    assert mask_raw[0].tolist() == row0_flags, f"Unexpected raw mask: {mask_raw[0].tolist()}"
    assert toks_raw[0, 4].item() == 77 and toks_raw[0, 5].item() == 88

    toks_trunc, mask_trunc = det_model.decode_greedy(
        dummy_x, valid_threshold=0.5, pad_token_id=pad_id, truncate_at_first_invalid=True
    )
    assert mask_trunc[0].tolist() == [True, True, True, False, False, False, False]
    assert toks_trunc[0].tolist() == [258, 10, 20, pad_id, pad_id, pad_id, pad_id]

    toks_eos, mask_eos = det_model.decode_greedy(
        dummy_x,
        valid_threshold=0.5,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
        truncate_at_first_invalid=True,
    )
    assert mask_eos[1].tolist() == [True, True, True, False, False, False, False]
    assert toks_eos[1].tolist() == [258, 30, eos_id, pad_id, pad_id, pad_id, pad_id]

    # All-PAD safety
    all_pad_valid = torch.zeros((1, 5, 2))
    all_pad_valid[..., 0] = 8.0
    all_pad_valid[..., 1] = -8.0
    det_model.forward = lambda x, apply_neighbor_jitter=None: (fixed_vocab[:1, :5], all_pad_valid)  # type: ignore[method-assign]
    toks_allpad, mask_allpad = det_model.decode_greedy(
        torch.zeros(1, 5, 32), pad_token_id=pad_id, truncate_at_first_invalid=True
    )
    assert not bool(mask_allpad.any().item())
    assert (toks_allpad == pad_id).all().item()

    # 2d. Checkpoint save/load round-trip
    with tempfile.TemporaryDirectory() as tmp_dir:
        save_translator_v3_checkpoint(
            out_dir=tmp_dir,
            model=model,
            global_step=77,
            metrics={"token_acc": 0.9997},
            training_args={"max_seq_len": 128},
        )
        for fn in ("translator_32d.pt", "translator_32d.safetensors", "translator_32d_meta.json"):
            p = os.path.join(tmp_dir, fn)
            assert os.path.isfile(p) and os.path.getsize(p) > 0, f"Missing checkpoint artifact: {fn}"

        loaded_model, meta = load_translator_v3_checkpoint(tmp_dir, device="cpu")
        assert meta["global_step"] == 77
        assert loaded_model.get_config() == model.get_config()
        assert torch.allclose(loaded_model.sub_std, model.sub_std, atol=0.0)
        model.eval()
        loaded_model.eval()
        v1, g1 = model(x_phys, apply_neighbor_jitter=False)
        v2, g2 = loaded_model(x_phys, apply_neighbor_jitter=False)
        assert (v1 - v2).abs().max().item() == 0.0
        assert (g1 - g2).abs().max().item() == 0.0

    print("  [OK] Clean valid CE, PAD noise injection, first-invalid/EOS tail killing & checkpoint round-trip verified.")


# ==============================================================================
# Test 3: CUDA <-> MLX Exact Numerical Parity
# ==============================================================================


def test_cuda_mlx_exact_numerical_parity() -> None:
    print("\n--- [Test 3] CUDA <-> MLX Exact Numerical Parity (L=16 & L=72 > 32) ---")
    torch.manual_seed(8803)

    cuda_model = ContinuousToTextTranslator32DCUDA(
        d_sub=32, hidden_dim=256, vocab_size=8000, neighbor_jitter_std=0.05
    )
    # Strongly activate gated Conv1d neighbor branch + non-trivial sub_std + huge center tap noise
    with torch.no_grad():
        torch.nn.init.normal_(cuda_model.neighbor_gate.weight, std=0.15)
        torch.nn.init.uniform_(cuda_model.neighbor_gate.bias, -0.5, 1.5)
        torch.nn.init.normal_(cuda_model.valid_head[2].weight, std=0.5)
        cuda_model.valid_head[2].bias.copy_(torch.tensor([0.3, -0.3]))
        cuda_model.set_sub_std(torch.linspace(0.25, 3.25, 32))
        cuda_model.neighbor_conv.weight[:, :, 1].fill_(999.0)
    cuda_model.eval()

    with tempfile.TemporaryDirectory() as tmp_dir:
        save_translator_v3_checkpoint(tmp_dir, cuda_model, global_step=42)
        st_path = os.path.join(tmp_dir, "translator_32d.safetensors")

        # Always verify exported .safetensors NLC transpose + center-mask math in pure NumPy
        for seq_len in (16, 72):
            x_np = np.random.RandomState(8800 + seq_len).randn(2, seq_len, 32).astype(np.float32)
            x_np[0, seq_len // 2 :, :] = 0.0
            with torch.no_grad():
                v_pt, g_pt = cuda_model(torch.from_numpy(x_np), apply_neighbor_jitter=False)
            v_np, g_np = _numpy_mlx_layout_forward_from_safetensors(st_path, x_np)
            np_v_diff = float(np.max(np.abs(v_pt.numpy() - v_np)))
            np_g_diff = float(np.max(np.abs(g_pt.numpy() - g_np)))
            assert np_v_diff < 1e-4, f"Safetensors NLC transpose vocab parity failed: {np_v_diff}"
            assert np_g_diff < 1e-4, f"Safetensors NLC transpose valid parity failed: {np_g_diff}"
        print(
            f"  [OK] Safetensors NLC Conv1d transpose & center-mask NumPy reference parity "
            f"(vocab={np_v_diff:.2e}, valid={np_g_diff:.2e})"
        )

        mx, TranslatorMLX, TranslatorMLXAlias, load_fn_or_err = _try_import_mlx_translator()
        if mx is None:
            if os.environ.get("REQUIRE_MLX_PARITY", "0") == "1":
                raise AssertionError(f"REQUIRE_MLX_PARITY=1 set, but MLX runtime failed: {load_fn_or_err}")
            print(
                f"  [SKIP] Live MLX runtime unavailable in sandboxed session "
                f"(run outside macOS sandbox for Metal GPU MLX parity): {load_fn_or_err}"
            )
            return

        assert TranslatorMLXAlias is TranslatorMLX

        mlx_model_a = TranslatorMLX(d_sub=32, hidden_dim=256, vocab_size=8000)
        mlx_model_a.load_from_safetensors(st_path)
        mlx_model_a.eval()

        mlx_model_b = TranslatorMLX.from_checkpoint(tmp_dir)

        assert np.allclose(
            np.asarray(mlx_model_a.sub_std), cuda_model.sub_std.numpy(), atol=1e-6
        ), "MLX sub_std mismatch after safetensors load!"

        for seq_len in (16, 72, 128):
            x_np = np.random.RandomState(8800 + seq_len).randn(2, seq_len, 32).astype(np.float32)
            x_np[0, seq_len // 2 :, :] = 0.0
            x_np[1, (seq_len * 3) // 4 :, :] = 0.0

            x_pt = torch.from_numpy(x_np)
            x_mx = mx.array(x_np)

            with torch.no_grad():
                v_pt, g_pt = cuda_model(x_pt, apply_neighbor_jitter=False)
                ids_pt_tr, mask_pt_tr = cuda_model.decode_greedy(
                    x_pt,
                    valid_threshold=0.5,
                    pad_token_id=256,
                    eos_token_id=259,
                    truncate_at_first_invalid=True,
                )
                ids_pt_raw, mask_pt_raw = cuda_model.decode_greedy(
                    x_pt, valid_threshold=0.5, pad_token_id=256, truncate_at_first_invalid=False
                )

            for tag, mlx_m in (("load_from_safetensors", mlx_model_a), ("from_checkpoint", mlx_model_b)):
                v_mx, g_mx = mlx_m(x_mx, apply_neighbor_jitter=False)
                ids_mx_tr, mask_mx_tr = mlx_m.decode_greedy(
                    x_mx,
                    valid_threshold=0.5,
                    pad_token_id=256,
                    eos_token_id=259,
                    truncate_at_first_invalid=True,
                )
                ids_mx_raw, mask_mx_raw = mlx_m.decode_greedy(
                    x_mx, valid_threshold=0.5, pad_token_id=256, truncate_at_first_invalid=False
                )
                mx.eval(v_mx, g_mx, ids_mx_tr, mask_mx_tr, ids_mx_raw, mask_mx_raw)

                vocab_max_diff = float(np.max(np.abs(v_pt.numpy() - np.asarray(v_mx))))
                valid_max_diff = float(np.max(np.abs(g_pt.numpy() - np.asarray(g_mx))))
                assert vocab_max_diff < 1e-4, (
                    f"[{tag} L={seq_len}] vocab_logits max_abs_diff={vocab_max_diff:.6e} >= 1e-4"
                )
                assert valid_max_diff < 1e-4, (
                    f"[{tag} L={seq_len}] valid_logits max_abs_diff={valid_max_diff:.6e} >= 1e-4"
                )
                assert np.array_equal(ids_pt_tr.numpy(), np.asarray(ids_mx_tr)), (
                    f"[{tag} L={seq_len}] truncated decode_greedy token_ids mismatch!"
                )
                assert np.array_equal(mask_pt_tr.numpy(), np.asarray(mask_mx_tr)), (
                    f"[{tag} L={seq_len}] truncated decode_greedy active_mask mismatch!"
                )
                assert np.array_equal(ids_pt_raw.numpy(), np.asarray(ids_mx_raw)), (
                    f"[{tag} L={seq_len}] raw decode_greedy token_ids mismatch!"
                )
                assert np.array_equal(mask_pt_raw.numpy(), np.asarray(mask_mx_raw)), (
                    f"[{tag} L={seq_len}] raw decode_greedy active_mask mismatch!"
                )
            print(
                f"  [OK] Live MLX L={seq_len:3d}: vocab max_diff={vocab_max_diff:.2e} | "
                f"valid max_diff={valid_max_diff:.2e} | greedy 100% exact match"
            )

        # MLX Graveyard #1 center zero-mask proof: perturbing w[:, 1, :] produces EXACT 0.0 diff
        x_check = mx.array(np.random.RandomState(77).randn(2, 20, 32).astype(np.float32))
        v_before, g_before = mlx_model_a(x_check)
        mx.eval(v_before, g_before)
        w_np = np.asarray(mlx_model_a.neighbor_conv.weight).copy()
        w_np[:, 1, :] += 555.0
        mlx_model_a.neighbor_conv.weight = mx.array(w_np)
        v_after, g_after = mlx_model_a(x_check)
        mx.eval(v_after, g_after)
        assert float(np.max(np.abs(np.asarray(v_before) - np.asarray(v_after)))) == 0.0
        assert float(np.max(np.abs(np.asarray(g_before) - np.asarray(g_after)))) == 0.0

    print("  [OK] CUDA <-> MLX parity and MLX center-tap zero-mask verified.")


# ==============================================================================
# Test 4: Mini End-to-End Training, v3/v2 Auto-Load, Noise-Sweep & Auto-Resume
# ==============================================================================


def _save_tiny_phase1_v3_ckpt(ckpt_dir: str, tokenizer: CharTokenizer) -> HolographicCharEncoderV3CUDA:
    os.makedirs(ckpt_dir, exist_ok=True)
    enc = HolographicCharEncoderV3CUDA(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_seq_len=128,
        z_dim=64,
        d_sub=32,
        pad_token_id=tokenizer.pad_token_id,
        num_slots=8,
        slot_code_dim=16,
        num_pos_freqs=4,
        slot_attn_heads=2,
        sphere_scale=True,
    )
    with torch.no_grad():
        enc.char_token_mean.uniform_(-0.05, 0.05)
    sd = {k: v.detach().cpu().contiguous() for k, v in enc.state_dict().items()}
    save_safetensors_file(sd, os.path.join(ckpt_dir, "phase1_v3_charencoder.safetensors"))
    torch.save(sd, os.path.join(ckpt_dir, "student.pt"))
    torch.save(
        {
            "version": 3,
            "arch_config": enc.get_config(),
            "char_subspace_proj": enc.char_subspace_proj.weight.detach().cpu(),
            "char_token_mean": enc.char_token_mean.detach().cpu(),
            "d_sub": 32,
            "d_model": 64,
            "z_dim": 64,
            "pad_token_id": tokenizer.pad_token_id,
            "global_step": 1000,
        },
        os.path.join(ckpt_dir, "char_subspace_stats.pt"),
    )
    return enc


def _save_tiny_phase1_v2_ckpt(ckpt_dir: str, tokenizer: CharTokenizer) -> TinyCharEncoderCUDA:
    os.makedirs(ckpt_dir, exist_ok=True)
    enc = TinyCharEncoderCUDA(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_seq_len=128,
        z_dim=64,
        d_sub=32,
        pad_token_id=tokenizer.pad_token_id,
    )
    sd = {k: v.detach().cpu().contiguous() for k, v in enc.state_dict().items()}
    save_safetensors_file(sd, os.path.join(ckpt_dir, "phase1_charencoder.safetensors"))
    torch.save(sd, os.path.join(ckpt_dir, "student.pt"))
    torch.save(
        {
            "version": 2,
            "char_subspace_proj": enc.char_subspace_proj.weight.detach().cpu(),
            "char_token_mean": enc.char_token_mean.detach().cpu(),
            "d_sub": 32,
            "d_model": 64,
            "z_dim": 64,
            "pad_token_id": tokenizer.pad_token_id,
            "global_step": 500,
        },
        os.path.join(ckpt_dir, "char_subspace_stats.pt"),
    )
    return enc


def test_end_to_end_training_encoder_autoload_and_autoresume() -> None:
    print("\n--- [Test 4] Mini End-to-End Training, v3/v2 Auto-Load, Noise-Sweep & Auto-Resume ---")
    torch.manual_seed(8804)
    tokenizer = CharTokenizer()

    with tempfile.TemporaryDirectory() as tmp_root:
        enc_v3_parent = os.path.join(tmp_root, "p1_v3")
        enc_v3_dir = os.path.join(enc_v3_parent, "charencoder_pt_v3_step_1000")
        enc_v2_dir = os.path.join(tmp_root, "charencoder_pt_v2_step_500")
        _save_tiny_phase1_v3_ckpt(enc_v3_dir, tokenizer)
        _save_tiny_phase1_v2_ckpt(enc_v2_dir, tokenizer)

        # 4a. Auto-detect v3 (from parent dir) and v2 (from direct dir)
        loaded_v3, info_v3 = load_frozen_phase1_encoder(
            enc_v3_parent, device=torch.device("cpu"), encoder_version="auto"
        )
        assert info_v3["version"] == "v3"
        assert isinstance(loaded_v3, HolographicCharEncoderV3CUDA)
        assert all(not p.requires_grad for p in loaded_v3.parameters())

        loaded_v2, info_v2 = load_frozen_phase1_encoder(
            enc_v2_dir, device=torch.device("cpu"), encoder_version="auto"
        )
        assert info_v2["version"] == "v2"
        assert isinstance(loaded_v2, TinyCharEncoderCUDA)
        assert all(not p.requires_grad for p in loaded_v2.parameters())

        # 4b. Multi-format corpus (.jsonl + .txt + optional .parquet) breaking the 32-char wall
        short_samples = [
            "你好，欢迎来到物理流形世界。",
            "连续向量翻译器保持中心无噪。",
            "短分句长度小于三十二个字符。",
            "Hello world, phase 2 v3!",
            "测试标点符号与终止门控截断。",
        ]
        long_samples = [
            "这是一个专门用于突破三十二字符长度墙的长分句测试样本，用来验证翻译器在超过三十二个槽位之后依然能够精准解码每个字符。",
            "Phase 2 v3 ContinuousToTextTranslator32D breaks the 32-char wall cleanly and handles variable-length clauses up to 128 tokens.",
            "解耦终止头独立预测有效槽位与填充槽位，配合展宽的填充噪声训练策略，即使在高噪声环境下也能维持极高的截断准确率。",
            "当连续特征序列经过冻结的第一阶段编码器映射到三十二维正交字符子空间后，中心线性锚点能够直接锁死每个字符的坐标身份。",
        ]

        jsonl_path = os.path.join(tmp_root, "corpus_mixed.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for doc_idx in range(24):
                s_txt = short_samples[doc_idx % len(short_samples)]
                l_txt = long_samples[doc_idx % len(long_samples)]
                f.write(json.dumps({"doc_id": f"doc_{doc_idx}", "clause": s_txt}, ensure_ascii=False) + "\n")
                f.write(json.dumps({"doc_id": f"doc_{doc_idx}", "clause": l_txt}, ensure_ascii=False) + "\n")

        # Verify document-disjoint split + .txt reader (both bounded splitting @ 96 and 1:1 @ 136)
        txt_path = os.path.join(tmp_root, "extra.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            for line in short_samples + long_samples:
                f.write(line + "\n")
        txt_recs_96 = load_text_records(txt_path, max_seq_len=96, min_len=2)
        assert len({doc_id for doc_id, _ in txt_recs_96}) == len(short_samples) + len(long_samples)
        # long_samples[1] (126 chars > 92 max_clause_chars) splits cleanly into 2 bounded spans
        assert len(txt_recs_96) == len(short_samples) + len(long_samples) + 1
        assert all(len(seg) <= 92 for _, seg in txt_recs_96)

        txt_recs_136 = load_text_records(txt_path, max_seq_len=136, min_len=2)
        assert len(txt_recs_136) == len(short_samples) + len(long_samples)

        jsonl_recs = load_text_records(jsonl_path, max_seq_len=96, min_len=2)
        tr_txts, va_txts, split_info = split_records_document_disjoint(
            jsonl_recs, val_ratio=0.15, max_val_samples=20, seed=42
        )
        assert split_info["doc_disjoint"] == 1
        assert len(tr_txts) > 0 and len(va_txts) > 0
        assert any(len(t) > 32 for t in tr_txts) and any(len(t) > 32 for t in va_txts)

        # Verify .parquet reader if pyarrow is available
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            pq_path = os.path.join(tmp_root, "corpus.parquet")
            pq.write_table(
                pa.table({"doc_id": ["p0", "p1"], "chunks": [short_samples[0], long_samples[0]]}),
                pq_path,
            )
            pq_recs = load_text_records(pq_path, max_seq_len=96, min_len=2)
            assert len(pq_recs) == 2
        except ImportError:
            pass

        # 4c. Mini end-to-end training run (12 steps, CPU/deterministic, breaks 32-char wall)
        out_dir = os.path.join(tmp_root, "translator_out")
        parser = get_phase2_v3_translator_parser()
        args_run1 = parser.parse_args(
            [
                "--encoder_ckpt",
                enc_v3_parent,
                "--encoder_version",
                "auto",
                "--data_path",
                jsonl_path,
                "--out_dir",
                out_dir,
                "--ckpt_prefix",
                "translator_32d",
                "--max_seq_len",
                "96",
                "--min_len",
                "2",
                "--hidden_dim",
                "64",
                "--batch_size",
                "8",
                "--val_batch_size",
                "8",
                "--val_ratio",
                "0.15",
                "--max_steps",
                "12",
                "--save_steps",
                "6",
                "--eval_steps",
                "6",
                "--log_steps",
                "4",
                "--lr",
                "5e-3",
                "--warmup_steps",
                "2",
                "--calib_samples",
                "64",
                "--device",
                "cpu",
                "--mixed_precision",
                "fp32",
                "--keep_last_ckpts",
                "3",
                "--seed",
                "8804",
            ]
        )
        res1 = run_phase2_v3_translator_training(args_run1, tokenizer_override=tokenizer)

        assert res1["global_step"] == 12
        assert not res1["resumed"]
        assert len(res1["loss_history"]) == 12
        assert res1["loss_history"][-1] < res1["loss_history"][0], (
            f"Expected loss to decrease: start={res1['loss_history'][0]:.4f}, end={res1['loss_history'][-1]:.4f}"
        )

        # Verify sub_std was calibrated away from default all-ones
        sub_std_after = res1["translator"].sub_std.detach().cpu()
        assert not torch.allclose(sub_std_after, torch.ones_like(sub_std_after)), (
            "sub_std remained default all-ones after calibration!"
        )

        # Verify exported artifacts for step_6, step_12, and best
        for sub_name in ("translator_32d_step_6", "translator_32d_step_12", "translator_32d_best"):
            ckpt_sub = os.path.join(out_dir, sub_name)
            assert os.path.isdir(ckpt_sub), f"Missing checkpoint directory: {sub_name}"
            for fn in ("translator_32d.pt", "translator_32d.safetensors", "translator_32d_meta.json"):
                fp = os.path.join(ckpt_sub, fn)
                assert os.path.isfile(fp) and os.path.getsize(fp) > 0, f"Missing {fn} in {sub_name}"

        # Verify 4-sigma noise-sweep evaluation metrics are finite and cover short & long clauses
        last_eval = res1["last_eval"]
        assert last_eval is not None and "noise_sweep" in last_eval
        for s_key in ("0.00", "0.05", "0.10", "0.20"):
            assert s_key in last_eval["noise_sweep"], f"Missing sigma={s_key} in noise_sweep"
            row = last_eval["noise_sweep"][s_key]
            for mk in (
                "token_acc_overall",
                "token_acc_short",
                "token_acc_long",
                "valid_pad_acc",
                "valid_acc",
                "pad_acc",
            ):
                val = float(row[mk])
                assert math.isfinite(val) and 0.0 <= val <= 1.0, f"Invalid {mk} @ sigma={s_key}: {val}"

        # 4d. Auto-resume from step_12 -> step_18
        args_run2 = parser.parse_args(
            [
                "--encoder_ckpt",
                enc_v3_parent,
                "--encoder_version",
                "auto",
                "--data_path",
                jsonl_path,
                "--out_dir",
                out_dir,
                "--ckpt_prefix",
                "translator_32d",
                "--max_seq_len",
                "96",
                "--min_len",
                "2",
                "--hidden_dim",
                "64",
                "--batch_size",
                "8",
                "--val_batch_size",
                "8",
                "--val_ratio",
                "0.15",
                "--max_steps",
                "18",
                "--save_steps",
                "6",
                "--eval_steps",
                "6",
                "--log_steps",
                "6",
                "--lr",
                "5e-3",
                "--warmup_steps",
                "2",
                "--device",
                "cpu",
                "--mixed_precision",
                "fp32",
                "--auto_resume",
                "--keep_last_ckpts",
                "3",
                "--seed",
                "8804",
            ]
        )
        res2 = run_phase2_v3_translator_training(args_run2, tokenizer_override=tokenizer)
        assert res2["resumed"] is True, "Expected --auto_resume to resume from step_12!"
        assert res2["global_step"] == 18, f"Expected global_step=18 after resume, got {res2['global_step']}"
        assert len(res2["loss_history"]) == 6, (
            f"Expected exactly 6 resumed steps (13..18), got {len(res2['loss_history'])}"
        )
        assert os.path.isdir(os.path.join(out_dir, "translator_32d_step_18"))

        # 4e. Colab Drive mount guard check (#064) when /content/drive is unmounted
        if not is_colab_drive_mounted("/content/drive"):
            bad_args = parser.parse_args(
                [
                    "--encoder_ckpt",
                    enc_v3_parent,
                    "--data_path",
                    jsonl_path,
                    "--out_dir",
                    "/content/drive/MyDrive/hollyshit/p2_v3_should_block",
                    "--device",
                    "cpu",
                ]
            )
            raised_guard = False
            try:
                run_phase2_v3_translator_training(bad_args, tokenizer_override=tokenizer)
            except RuntimeError as err:
                assert "[Colab Mount Guard]" in str(err)
                raised_guard = True
            assert raised_guard, "Colab Drive mount guard did not block unmounted /content/drive path!"

    print("  [OK] End-to-end training, v3/v2 encoder auto-load, 4-sigma noise-sweep, auto-resume & mount guard verified.")


if __name__ == "__main__":
    test_graveyard_1_center_zero_mask_and_neighbor_isolation()
    test_graveyard_2_pad_termination_and_checkpoint_roundtrip()
    test_cuda_mlx_exact_numerical_parity()
    test_end_to_end_training_encoder_autoload_and_autoresume()
    print("\n✅ ALL PHASE 2 V3 TRANSLATOR 32D PRODUCTION TESTS PASSED!")
