import os
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.phase1_charencoder_cuda import (
    TinyCharEncoderCUDA,
)
from model.phase1_charencoder_mlx import (
    CharEncoderConfig,
    TinyCharEncoderMLX,
)
from training.losses.phase1_char_encoder_v2_loss import (
    AsymmetricNextClauseHeadCUDA,
    CharSubspaceAnchorHeadCUDA,
    OrderDirectionHeadCUDA,
    compute_phase1_v2_distill_loss,
    evaluate_phase1_v2_health,
    make_word_order_corrupted_tokens,
)


def test_auto_masking_invariance():
    print("=== [Test 1] Auto-Masking Invariance (PyTorch CUDA & MLX Mirror) ===")
    torch.manual_seed(42)
    vocab_size = 256
    d_model = 128
    z_dim = 128
    d_sub = 32
    pad_token_id = 0

    model = TinyCharEncoderCUDA(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=4,
        n_layers=2,
        z_dim=z_dim,
        d_sub=d_sub,
        pad_token_id=pad_token_id,
    )
    model.eval()

    B, L = 12, 24
    token_inputs = torch.randint(4, vocab_size, (B, L))
    # Variable valid lengths with trailing <PAD>=0
    for b in range(B):
        valid_len = 8 + (b % 14)
        token_inputs[b, 0] = 2  # <BOS>
        token_inputs[b, valid_len - 1] = 3  # <EOS>
        token_inputs[b, valid_len:] = pad_token_id

    explicit_mask = (token_inputs != pad_token_id).float()

    with torch.no_grad():
        dual_auto = model.encode_dual(token_inputs, None, return_hidden=True)
        dual_exp = model.encode_dual(token_inputs, explicit_mask, return_hidden=True)
        z_fwd_auto = model(token_inputs, None)
        z_fwd_exp = model(token_inputs, explicit_mask)
        sub_auto = model.encode_char_subspace(token_inputs, None)
        sub_exp = model.encode_char_subspace(token_inputs, explicit_mask)
        tok_auto = model.encode_tokens(token_inputs, None)
        tok_exp = model.encode_tokens(token_inputs, explicit_mask)

    err_z = (dual_auto["z_god"] - dual_exp["z_god"]).abs().max().item()
    err_s = (dual_auto["s_pool"] - dual_exp["s_pool"]).abs().max().item()
    err_sub = (dual_auto["h_sub"] - dual_exp["h_sub"]).abs().max().item()
    err_tok = (tok_auto - tok_exp).abs().max().item()
    err_fwd = (z_fwd_auto - z_fwd_exp).abs().max().item()
    err_sub2 = (sub_auto - sub_exp).abs().max().item()

    # Also verify padded positions in h_tokens and h_sub are strictly 0.0
    pad_tok_norm = tok_auto[explicit_mask == 0].abs().max().item()
    pad_sub_norm = sub_auto[explicit_mask == 0].abs().max().item()

    print(
        f"PyTorch max diffs: z_god={err_z:.1e}, s_pool={err_s:.1e}, h_sub={err_sub:.1e}, "
        f"h_tokens={err_tok:.1e}, forward={err_fwd:.1e} | pad_zero={max(pad_tok_norm, pad_sub_norm):.1e}"
    )
    assert err_z == 0.0 and err_s == 0.0 and err_sub == 0.0 and err_tok == 0.0
    assert err_fwd == 0.0 and err_sub2 == 0.0
    assert pad_tok_norm == 0.0 and pad_sub_norm == 0.0

    # Verify MLX mirror auto-masking invariance
    import mlx.core as mx

    mlx_cfg = CharEncoderConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=4,
        n_layers=2,
        z_dim=z_dim,
        d_sub=d_sub,
        pad_token_id=pad_token_id,
    )
    mlx_model = TinyCharEncoderMLX(mlx_cfg)
    x_mx = mx.array(token_inputs.numpy())
    mask_mx = mx.array(explicit_mask.numpy())
    mlx_auto = mlx_model.encode_dual(x_mx, None, return_hidden=True)
    mlx_exp = mlx_model.encode_dual(x_mx, mask_mx, return_hidden=True)
    mlx_err_z = float(mx.max(mx.abs(mlx_auto["z_god"] - mlx_exp["z_god"])).item())
    mlx_err_sub = float(mx.max(mx.abs(mlx_auto["h_sub"] - mlx_exp["h_sub"])).item())
    print(f"MLX max diffs: z_god={mlx_err_z:.1e}, h_sub={mlx_err_sub:.1e}")
    assert mlx_err_z == 0.0 and mlx_err_sub == 0.0
    print("✅ [Test 1] Passed!")


def test_legacy_checkpoint_compatibility():
    print("\n=== [Test 2] Legacy Checkpoint Backward Compatibility ===")
    torch.manual_seed(123)
    ref_model = TinyCharEncoderCUDA(
        vocab_size=512, d_model=128, n_heads=4, n_layers=2, z_dim=128, d_sub=32, pad_token_id=0
    )
    ref_model.eval()
    legacy_sd = {
        k: v
        for k, v in ref_model.state_dict().items()
        if k not in {"char_token_mean", "char_subspace_proj.weight"}
    }

    v2_model = TinyCharEncoderCUDA(
        vocab_size=512, d_model=128, n_heads=4, n_layers=2, z_dim=128, d_sub=32, pad_token_id=0
    )
    v2_model.eval()
    incompat = v2_model.load_state_dict(legacy_sd, strict=False)
    print(f"Missing keys (expected v2 head only): {incompat.missing_keys}")
    print(f"Unexpected keys: {incompat.unexpected_keys}")
    assert len(incompat.unexpected_keys) == 0
    assert set(incompat.missing_keys) == {"char_subspace_proj.weight", "char_token_mean"}

    # Verify masked forward output matches legacy masked forward output to 0.0
    x = torch.randint(4, 512, (8, 16))
    x[:, 12:] = 0
    mask = (x != 0).float()
    with torch.no_grad():
        z_legacy = ref_model(x, mask)
        z_v2_masked = v2_model(x, mask)
        z_v2_automask = v2_model(x, None)
    diff_masked = (z_legacy - z_v2_masked).abs().max().item()
    diff_automask = (z_legacy - z_v2_automask).abs().max().item()
    print(f"Legacy vs v2 masked diff={diff_masked:.2e}, auto-masked diff={diff_automask:.2e}")
    assert diff_masked < 1e-6 and diff_automask < 1e-6

    # Also verify Bag-of-Chars multiset invariance of make_word_order_corrupted_tokens
    corrupted = make_word_order_corrupted_tokens(x, mask, pad_token_id=0)
    for b in range(x.size(0)):
        orig_sorted = torch.sort(x[b]).values
        corr_sorted = torch.sort(corrupted[b]).values
        assert torch.equal(orig_sorted, corr_sorted), "Word-order corruption changed character multiset!"
        assert not torch.equal(x[b], corrupted[b]), "Word-order corruption left sequence unchanged!"
    print("✅ [Test 2] Passed!")


def test_100_step_phase1_v2_training():
    print("\n=== [Test 3] 100-Step Synthetic Phase 1 v2 Training Verification ===")
    torch.manual_seed(7)
    device = torch.device("cpu")

    vocab_size = 96
    d_model = 128
    z_dim = 128
    d_sub = 32
    B = 24
    L = 20

    student = TinyCharEncoderCUDA(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=4,
        n_layers=2,
        max_seq_len=64,
        z_dim=z_dim,
        d_sub=d_sub,
        pad_token_id=0,
    ).to(device)

    order_head = OrderDirectionHeadCUDA(z_dim=z_dim, hidden_dim=128).to(device)
    next_clause_head = AsymmetricNextClauseHeadCUDA(z_dim=z_dim, temperature=0.07).to(device)
    char_anchor_head = CharSubspaceAnchorHeadCUDA(
        d_sub=d_sub, vocab_size=vocab_size, init_scale=24.0
    ).to(device)

    # Construct synthetic padded clause batch + 5 teacher embeddings + isotropic z_target_truth
    token_inputs = torch.randint(4, vocab_size, (B, L), device=device)
    for b in range(B):
        vlen = 12 + (b % 8)
        token_inputs[b, 0] = 2  # <BOS>
        token_inputs[b, vlen - 1] = 3  # <EOS>
        if vlen < L:
            token_inputs[b, vlen:] = 0  # <PAD>
    attention_mask = (token_inputs != 0).float()

    # Isotropic unit-sphere target embeddings and 5 multi-view teacher embeddings
    q_rand, _ = torch.linalg.qr(torch.randn(z_dim, z_dim, device=device))
    z_target_truth = F.normalize(q_rand[:B], p=2, dim=-1) * (z_dim**0.5)
    batch_embs = [
        z_target_truth @ torch.randn(z_dim, 96, device=device) / (z_dim**0.5)
        for _ in range(5)
    ]

    init_health = evaluate_phase1_v2_health(
        student=student,
        token_inputs=token_inputs,
        attention_mask=attention_mask,
        z_target_truth=z_target_truth,
        batch_embs=batch_embs,
        order_head=order_head,
        char_anchor_head=char_anchor_head,
    )
    print(f"[Step 000] Health: {init_health}")

    params = (
        list(student.parameters())
        + list(order_head.parameters())
        + list(next_clause_head.parameters())
        + list(char_anchor_head.parameters())
    )
    optimizer = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)

    for step in range(1, 101):
        optimizer.zero_grad()
        loss, metrics = compute_phase1_v2_distill_loss(
            student=student,
            token_inputs=token_inputs,
            attention_mask=attention_mask,
            z_target_truth=z_target_truth,
            batch_embs=batch_embs,
            order_head=order_head,
            next_clause_head=next_clause_head,
            char_anchor_head=char_anchor_head,
            order_margin=0.25,
            w_distill=3.0,
            w_rel=2.0,
            w_order=2.5,
            w_next=0.5,
            w_char_iso=3.0,
            w_char_id=2.0,
            update_ema=True,
            ema_momentum=0.1,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()

        if step in (1, 25, 50, 75, 100):
            print(
                f"[Step {step:03d}] loss={loss.item():.4f} | "
                f"z_cos={metrics['z_god_cos'].item():.4f} | "
                f"shuf_cos={metrics['shuffled_order_cos'].item():.4f} | "
                f"order_acc={metrics['order_discrim_acc'].item():.4f} | "
                f"PC1={metrics['subspace_pc1_var_ratio'].item():.4f} | "
                f"PR={metrics['subspace_participation_ratio'].item():.2f}/32 | "
                f"char_acc={metrics['subspace_char_top1_acc'].item():.4f} | "
                f"next_acc={metrics['next_top1_acc'].item():.4f}"
            )

    final_health = evaluate_phase1_v2_health(
        student=student,
        token_inputs=token_inputs,
        attention_mask=attention_mask,
        z_target_truth=z_target_truth,
        batch_embs=batch_embs,
        order_head=order_head,
        char_anchor_head=char_anchor_head,
    )
    print(f"\n[Step 100] Final Health: {final_health}")

    assert final_health["masked_vs_auto_mask_max_diff"] == 0.0, (
        f"Expected 0.0 auto-mask diff, got {final_health['masked_vs_auto_mask_max_diff']}"
    )
    assert final_health["z_god_cos"] > 0.90, (
        f"Expected z_god_cos > 0.90, got {final_health['z_god_cos']:.4f}"
    )
    assert final_health["shuffled_order_cos"] < 0.45 and (
        final_health["shuffled_order_cos"] < final_health["z_god_cos"] - 0.45
    ), (
        f"Expected shuffled_order_cos << z_god_cos, got {final_health['shuffled_order_cos']:.4f}"
    )
    assert final_health["order_discrim_acc"] > 0.90, (
        f"Expected order_discrim_acc > 0.90, got {final_health['order_discrim_acc']:.4f}"
    )
    assert final_health["subspace_pc1_var_ratio"] < 0.12, (
        f"Expected subspace_pc1_var_ratio < 0.12, got {final_health['subspace_pc1_var_ratio']:.4f}"
    )
    assert final_health["subspace_participation_ratio"] > 22.0, (
        f"Expected subspace_participation_ratio > 22.0, got {final_health['subspace_participation_ratio']:.2f}"
    )
    assert final_health["subspace_char_top1_acc"] > 0.90, (
        f"Expected subspace_char_top1_acc > 0.90, got {final_health['subspace_char_top1_acc']:.4f}"
    )
    print("✅ [Test 3] All 100-step Phase 1 v2 targets verified!")


if __name__ == "__main__":
    test_auto_masking_invariance()
    test_legacy_checkpoint_compatibility()
    test_100_step_phase1_v2_training()
