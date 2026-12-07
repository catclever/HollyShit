"""Unit tests for Phase 4 v3 C+ Causal Broca Flow Left Brain (32D)."""

from __future__ import annotations

import torch

from model.phase2_translator_v3_cuda import ContinuousToTextTranslator32DCUDA

try:
    import model.phase4_causal_broca_v3_cuda as broca_mod
except ModuleNotFoundError:
    import model.phase4_causal_broca_v3_cuda_task_092 as broca_mod


def _build_small_broca(vocab_size: int = 320) -> broca_mod.CausalBrocaFlowLeftBrainV3:
    torch.manual_seed(42)
    return broca_mod.CausalBrocaFlowLeftBrainV3(
        d_sub=32,
        d_z=64,
        d_model=64,
        d_flow=64,
        n_layers=2,
        n_heads=4,
        ffn_mult=2,
        vocab_size=vocab_size,
        refiner_steps=3,
        refiner_hidden=64,
        d_macro=64,
        d_ctx=64,
    )


def test_micro_chunker_lossless_and_bounded() -> None:
    assert broca_mod.split_into_micro_chunks("") == []
    assert broca_mod.split_into_micro_chunks("短文本", max_chunk_chars=24) == ["短文本"]

    samples = [
        "他说：“今天天气真好啊！”然后转身离开了现场，留下大家面面相觑。接着又下起了小雨，真是意料之外。",
        "The quick brown fox jumps over the lazy dog; then it ran away (fast) and hid behind a tree!",
        "一二三四五六七八九十一二三四五六七八九十一二三四五六七八九十甲乙",
        "第一句很长很长很长很长很长很长很长，第二句，尾",
        "Alpha=123+456/789-000[test]{case}SuperLongUnbrokenTokenWithoutAnyDelimiterAtAll1234567890",
        "第一行结束。\n第二行开始：包含标点、顿号、分号；以及最后的收尾！》",
    ]
    for max_c in (16, 20, 24):
        for text in samples:
            chunks = broca_mod.split_into_micro_chunks(text, target_chunk_chars=max_c - 4, max_chunk_chars=max_c)
            assert "".join(chunks) == text, f"Lossy split for max_c={max_c}: {chunks}"
            assert all(1 <= len(c) <= max_c for c in chunks), f"Bound violated: {[len(c) for c in chunks]}"


def test_strict_causal_no_future_leakage() -> None:
    model = _build_small_broca()
    model.eval()

    bsz, seq_len = 2, 10
    torch.manual_seed(123)
    z_chunk = torch.randn(bsz, 64)
    z_macro = torch.randn(bsz, 64)
    has_macro = torch.tensor([1.0, 0.0])
    beat_idx = torch.tensor([2, 0])
    ctx_tokens = torch.randn(bsz, 5, 64)
    ctx_mask = torch.tensor([[True, True, True, False, False], [True, False, False, False, False]])

    cond_vec, kv_bank, kv_valid = model.build_conditioning(
        z_chunk, z_macro_wht=z_macro, has_macro=has_macro, beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask
    )

    # Identical target prefix 0..3, completely different suffix 4..9
    target_ids_a = torch.randint(0, 320, (bsz, seq_len))
    target_ids_b = target_ids_a.clone()
    target_ids_b[:, 4:] = (target_ids_a[:, 4:] + 137) % 320

    target_x_a = torch.randn(bsz, seq_len, 32)
    target_x_b = target_x_a.clone()
    target_x_b[:, 4:, :] = torch.randn(bsz, seq_len - 4, 32) * 5.0

    def _run(t_ids: torch.Tensor, t_x: torch.Tensor):
        prev_ids = torch.zeros_like(t_ids)
        prev_x = torch.zeros_like(t_x)
        prev_ids[:, 1:] = t_ids[:, :-1]
        prev_x[:, 1:, :] = t_x[:, :-1, :]
        is_start = torch.zeros((bsz, seq_len), dtype=torch.bool)
        is_start[:, 0] = True
        c_states, _ = model.forward_causal_states(
            prev_ids, prev_x, is_start, 0, cond_vec, kv_bank, kv_valid, use_cache=False, apply_reg=False
        )
        return c_states, model.crystallize(c_states, sigma_prior=0.0)

    with torch.no_grad():
        c_a, crys_a = _run(target_ids_a, target_x_a)
        c_b, crys_b = _run(target_ids_b, target_x_b)

    # Outputs on positions 0..4 depend ONLY on start_emb and target 0..3 -> must match strictly
    assert (c_a[:, :5] - c_b[:, :5]).abs().max().item() < 1e-5
    assert (crys_a["x1_wht"][:, :5] - crys_b["x1_wht"][:, :5]).abs().max().item() < 1e-5
    assert (crys_a["h_phys"][:, :5] - crys_b["h_phys"][:, :5]).abs().max().item() < 1e-5
    assert (crys_a["stop_logit"][:, :5] - crys_b["stop_logit"][:, :5]).abs().max().item() < 1e-5
    # Suffix positions 5..9 must actually differ
    assert (c_a[:, 5:] - c_b[:, 5:]).abs().max().item() > 1e-3


def test_kv_cache_matches_full_causal_forward() -> None:
    model = _build_small_broca()
    model.eval()

    bsz, seq_len = 2, 10
    torch.manual_seed(777)
    z_chunk = torch.randn(bsz, 64)
    ctx_tokens = torch.randn(bsz, 4, 64)
    ctx_mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    cond_vec, kv_bank, kv_valid = model.build_conditioning(z_chunk, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask)

    prev_ids = torch.randint(0, 320, (bsz, seq_len))
    prev_x = torch.randn(bsz, seq_len, 32)
    is_start = torch.zeros((bsz, seq_len), dtype=torch.bool)
    is_start[:, 0] = True

    with torch.no_grad():
        c_full, _ = model.forward_causal_states(
            prev_ids, prev_x, is_start, 0, cond_vec, kv_bank, kv_valid, past_kvs=None, use_cache=False, apply_reg=False
        )
        crys_full = model.crystallize(c_full, sigma_prior=0.0)

        # 1. Step-by-step incremental KV-cache (T_cur == 1)
        past_kvs = None
        step_states = []
        for t in range(seq_len):
            c_t, past_kvs = model.forward_causal_states(
                prev_ids[:, t : t + 1],
                prev_x[:, t : t + 1, :],
                is_start[:, t : t + 1],
                t,
                cond_vec,
                kv_bank,
                kv_valid,
                past_kvs=past_kvs,
                use_cache=True,
                apply_reg=False,
            )
            step_states.append(c_t)
        c_inc = torch.cat(step_states, dim=1)
        crys_inc = model.crystallize(c_inc, sigma_prior=0.0)

        # 2. Chunked KV-cache continuation (T_cur > 1 with past_kv is not None)
        c_p1, kv_p1 = model.forward_causal_states(
            prev_ids[:, :4], prev_x[:, :4, :], is_start[:, :4], 0, cond_vec, kv_bank, kv_valid,
            past_kvs=None, use_cache=True, apply_reg=False,
        )
        c_p2, _ = model.forward_causal_states(
            prev_ids[:, 4:], prev_x[:, 4:, :], is_start[:, 4:], 4, cond_vec, kv_bank, kv_valid,
            past_kvs=kv_p1, use_cache=True, apply_reg=False,
        )
        c_chunked = torch.cat([c_p1, c_p2], dim=1)

    assert (c_full - c_inc).abs().max().item() < 1e-5
    assert (c_full - c_chunked).abs().max().item() < 1e-5
    assert (crys_full["x1_wht"] - crys_inc["x1_wht"]).abs().max().item() < 1e-5
    assert (crys_full["h_phys"] - crys_inc["h_phys"]).abs().max().item() < 1e-5
    assert (crys_full["stop_logit"] - crys_inc["stop_logit"]).abs().max().item() < 1e-5


def test_pure_32d_output_and_frozen_translator_grad_flow() -> None:
    vocab_size = 320
    model = _build_small_broca(vocab_size=vocab_size)
    model.train()

    translator = ContinuousToTextTranslator32DCUDA(d_sub=32, hidden_dim=64, vocab_size=vocab_size)
    translator.eval()
    for p in translator.parameters():
        p.requires_grad_(False)

    bsz, seq_len = 2, 8
    torch.manual_seed(999)
    target_ids = torch.randint(0, vocab_size, (bsz, seq_len))
    target_h_sub = torch.randn(bsz, seq_len, 32)
    valid_mask = torch.tensor(
        [[True, True, True, True, True, True, False, False], [True, True, True, True, False, False, False, False]]
    )
    z_chunk = torch.randn(bsz, 64)
    z_macro = torch.randn(bsz, 64)
    has_macro = torch.tensor([1.0, 1.0])
    beat_idx = torch.tensor([1, 3])
    ctx_tokens = torch.randn(bsz, 3, 64)
    ctx_mask = torch.ones((bsz, 3), dtype=torch.bool)

    # Verify pure 32D crystallized shapes
    cond_vec, kv_bank, kv_valid = model.build_conditioning(
        z_chunk, z_macro_wht=z_macro, has_macro=has_macro, beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask
    )
    is_start = torch.zeros((bsz, seq_len), dtype=torch.bool)
    is_start[:, 0] = True
    c_states, _ = model.forward_causal_states(
        target_ids, target_h_sub, is_start, 0, cond_vec, kv_bank, kv_valid, use_cache=False, apply_reg=False
    )
    crys = model.crystallize(c_states, sigma_prior=0.0)
    assert crys["mu_wht"].shape == (bsz, seq_len, 32)
    assert crys["x1_wht"].shape == (bsz, seq_len, 32)
    assert crys["h_phys"].shape == (bsz, seq_len, 32)
    assert crys["stop_logit"].shape == (bsz, seq_len)

    # Verify loss backward: frozen translator grads are None; Left Brain grads are finite and non-zero
    model.zero_grad(set_to_none=True)
    loss_dict = model.compute_loss(
        target_ids=target_ids,
        target_h_sub=target_h_sub,
        valid_mask=valid_mask,
        z_chunk_wht=z_chunk,
        translator=translator,
        z_macro_wht=z_macro,
        has_macro=has_macro,
        beat_idx=beat_idx,
        ctx_tokens=ctx_tokens,
        ctx_mask=ctx_mask,
        sigma_prior=0.20,
    )
    assert torch.isfinite(loss_dict["loss"]).item()
    loss_dict["loss"].backward()

    for name, p in translator.named_parameters():
        assert p.grad is None, f"Frozen translator param {name} received gradient!"

    nonzero_params = 0
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Left Brain param {name} missing gradient!"
        assert torch.isfinite(p.grad).all().item(), f"Left Brain param {name} has non-finite gradient!"
        if p.grad.abs().max().item() > 0.0:
            nonzero_params += 1
    assert nonzero_params == sum(1 for _ in model.parameters()), "Some Left Brain params received zero gradient!"

    # Verify generate_batch for both use_true_len=False and use_true_len=True
    model.eval()
    gen_auto = model.generate_batch(
        z_chunk_wht=z_chunk, translator=translator, z_macro_wht=z_macro, has_macro=has_macro,
        beat_idx=beat_idx, ctx_tokens=ctx_tokens, ctx_mask=ctx_mask,
        max_gen_len=10, min_gen_len=2, stop_threshold=0.5, use_true_len=False, pad_token_id=256,
    )
    assert gen_auto["gen_ids"].shape == (bsz, 10)
    assert gen_auto["h_phys_gen"].shape == (bsz, 10, 32)
    assert gen_auto["stop_probs"].shape == (bsz, 10)
    assert (gen_auto["gen_lens"] >= 2).all().item() and (gen_auto["gen_lens"] <= 10).all().item()

    true_len = torch.tensor([4, 7], dtype=torch.long)
    gen_true = model.generate_batch(
        z_chunk_wht=z_chunk, translator=translator, max_gen_len=10,
        use_true_len=True, true_len=true_len, pad_token_id=256,
    )
    assert torch.equal(gen_true["gen_lens"], true_len)
    assert (gen_true["gen_ids"][0, 4:] == 256).all().item()
    assert (gen_true["gen_ids"][1, 7:] == 256).all().item()
    assert (gen_true["h_phys_gen"][0, 4:] == 0.0).all().item()
    assert (gen_true["h_phys_gen"][1, 7:] == 0.0).all().item()
