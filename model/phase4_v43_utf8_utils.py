"""Phase 4 v4.3-1.6M UTF-8 Byte-Safety, Token-Budget Chunking & Best-of-K Reranking Utilities.

Provides three production utilities for `SimplexFlowBrocaV43`:
  - `split_into_micro_chunks_by_tokens`: Lossless micro-chunking bounded by exact tokenizer
    token count (never splits multi-byte UTF-8 characters across beats).
  - `decode_simplex_utf8_viterbi`: Exact 8-state RFC 3629 UTF-8 Viterbi decoder over
    simplex probability trajectories `(B, L, V)` guaranteeing 100% strict UTF-8 validity.
  - `sample_simplex_best_of_k_p1`: Batched Best-of-K trajectory sampling with direct
    `encoder.encode_dual` `z_god` cosine-similarity reranking.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

__all__ = [
    "split_into_micro_chunks_by_tokens",
    "decode_simplex_utf8_viterbi",
    "sample_simplex_best_of_k_p1",
]

_PRIMARY_DELIMS = set("。！？!?；;\n")
_SECONDARY_DELIMS = set("，,：:、")
_ASCII_DELIMS = set(" \t()[]{}/=+-")
_CLOSING_CHARS = set("”\"’')）】]』》")


def split_into_micro_chunks_by_tokens(
    text: str,
    tokenizer: Any,
    target_chunk_tokens: int = 10,
    max_chunk_tokens: int = 12,
) -> List[str]:
    """Losslessly split text into micro-chunks bounded by exact tokenizer token length.

    Guarantees:
      - `"".join(chunks) == text` (100% lossless)
      - Never splits a multi-byte character across chunks (always slices on char boundaries)
      - Every chunk has token length <= `max_chunk_tokens` (for `max_chunk_tokens >= 4`)
    """
    if not text:
        return []
    if max_chunk_tokens < 1:
        raise ValueError(f"max_chunk_tokens must be >= 1, got {max_chunk_tokens}")

    _ = target_chunk_tokens  # retained for API compatibility
    n = len(text)
    char_lens = [len(tokenizer.encode(ch, add_special_tokens=False)) for ch in text]
    pref = [0] * (n + 1)
    for i, cl in enumerate(char_lens):
        pref[i + 1] = pref[i] + cl

    if pref[n] <= max_chunk_tokens:
        return [text]

    min_tok = max(1, min(4, max_chunk_tokens // 2))
    ascii_min_tok = max(1, max_chunk_tokens // 2)
    spans: List[Tuple[int, int]] = []
    pos = 0

    while pos < n:
        if pref[n] - pref[pos] <= max_chunk_tokens:
            spans.append((pos, n))
            break

        end_max = pos
        while end_max < n and (pref[end_max + 1] - pref[pos]) <= max_chunk_tokens:
            end_max += 1
        if end_max == pos:
            end_max = pos + 1

        split_end = 0

        # Priority 1: latest primary delimiter with token sum >= min_tok
        for i in range(end_max - 1, pos - 1, -1):
            if (pref[i + 1] - pref[pos]) < min_tok:
                break
            if text[i] in _PRIMARY_DELIMS:
                end = i + 1
                while end < end_max and text[end] in _CLOSING_CHARS:
                    end += 1
                split_end = end
                break

        # Priority 2: latest secondary delimiter with token sum >= min_tok
        if split_end == 0:
            for i in range(end_max - 1, pos - 1, -1):
                if (pref[i + 1] - pref[pos]) < min_tok:
                    break
                if text[i] in _SECONDARY_DELIMS:
                    end = i + 1
                    while end < end_max and text[end] in _CLOSING_CHARS:
                        end += 1
                    split_end = end
                    break

        # Priority 3: latest ASCII space/delimiter past half-budget
        if split_end == 0:
            for i in range(end_max - 1, pos - 1, -1):
                if (pref[i + 1] - pref[pos]) < ascii_min_tok:
                    break
                if text[i] in _ASCII_DELIMS:
                    split_end = i + 1
                    break

        # Priority 4: hard slice at end_max (always on char boundary)
        if split_end == 0:
            split_end = end_max

        spans.append((pos, split_end))
        pos = split_end

    # Rebalance tiny trailing chunk (<= 2 tokens) when >= 2 chunks exist
    if len(spans) >= 2:
        s1, e1 = spans[-2]
        s2, e2 = spans[-1]
        if (pref[e2] - pref[s2]) <= 2:
            comb_toks = pref[e2] - pref[s1]
            if comb_toks <= max_chunk_tokens:
                spans[-2] = (s1, e2)
                spans.pop()
            else:
                half = comb_toks * 0.5
                best_mid = e1
                best_diff = float("inf")
                for mid in range(s1 + 1, e2):
                    lt = pref[mid] - pref[s1]
                    rt = pref[e2] - pref[mid]
                    if lt <= max_chunk_tokens and rt <= max_chunk_tokens:
                        diff = abs(lt - half)
                        if diff < best_diff:
                            best_diff = diff
                            best_mid = mid
                spans[-2] = (s1, best_mid)
                spans[-1] = (best_mid, e2)

    return [text[s:e] for s, e in spans]


_UTF8_INCOMING: Tuple[Tuple[Tuple[int, int], ...], ...] = (
    ((0, 0), (1, 8)),                          # S0: S0+normal, S1+cont_all
    ((0, 1), (2, 8), (3, 9), (4, 10)),         # S1: S0+lead2, S2+cont_all, S2_E0+a0_bf, S2_ED+80_9f
    ((0, 4), (5, 8), (6, 11), (7, 12)),        # S2: S0+lead3_norm, S3+cont_all, S3_F0+90_bf, S3_F4+80_8f
    ((0, 2),),                                 # S2_E0: S0+lead3_e0
    ((0, 3),),                                 # S2_ED: S0+lead3_ed
    ((0, 6),),                                 # S3: S0+lead4_norm
    ((0, 5),),                                 # S3_F0: S0+lead4_f0
    ((0, 7),),                                 # S3_F4: S0+lead4_f4
)


def _slice_max(
    log_p: torch.Tensor,
    lo: int,
    hi: int,
    neg_inf_buf: torch.Tensor,
    zero_id_buf: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    end = min(hi, log_p.size(-1))
    if lo >= end:
        return neg_inf_buf, zero_id_buf
    vals, idx = log_p[..., lo:end].max(dim=-1)
    return vals, idx + lo


def _merge_max(
    a: Tuple[torch.Tensor, torch.Tensor], b: Tuple[torch.Tensor, torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    take_b = b[0] > a[0]
    return torch.where(take_b, b[0], a[0]), torch.where(take_b, b[1], a[1])


@torch.no_grad()
def decode_simplex_utf8_viterbi(
    probs: torch.Tensor,
    valid_lens: torch.Tensor,
    pad_token_id: int = 256,
    special_ids: Sequence[int] = (256, 257, 258, 259),
    return_per_row: bool = False,
) -> Union[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int, torch.Tensor]]:
    """Exact 8-state RFC 3629 UTF-8 Viterbi decoder over simplex probabilities `(B, L, V)`.

    Guarantees that every contiguous run of raw byte IDs `0..255` within `0..valid_lens[b]-1`
    decodes cleanly with `bytes.decode("utf-8", errors="strict")`.
    """
    if probs.ndim != 3:
        raise ValueError(f"Expected probs shape (B, L, V), got {tuple(probs.shape)}")
    bsz, seq_len, vocab_size = probs.shape
    device = probs.device
    v_lens = valid_lens.to(device=device, dtype=torch.long).clamp(min=0, max=seq_len)

    if seq_len == 0 or bsz == 0:
        empty_out = torch.full((bsz, seq_len), int(pad_token_id), device=device, dtype=torch.long)
        if return_per_row:
            return empty_out, 0, torch.zeros((bsz,), device=device, dtype=torch.long)
        return empty_out, 0

    log_p_raw = torch.log(probs.float().clamp(min=1e-9))
    log_p = log_p_raw.clone()
    special_set = {int(s) for s in special_ids}
    if 0 <= int(pad_token_id) < vocab_size and vocab_size > 1:
        special_set.add(int(pad_token_id))
    for sid in special_set:
        if 0 <= sid < vocab_size:
            log_p[..., sid] = float("-inf")

    neg_inf_buf = torch.full((bsz, seq_len), float("-inf"), device=device, dtype=torch.float32)
    zero_id_buf = torch.zeros((bsz, seq_len), device=device, dtype=torch.long)

    normal = _merge_max(
        _slice_max(log_p, 0, 128, neg_inf_buf, zero_id_buf),
        _slice_max(log_p, 256, vocab_size, neg_inf_buf, zero_id_buf),
    )
    if bool(torch.isneginf(normal[0]).any()):
        fallback = _slice_max(log_p_raw, 0, min(128, vocab_size), neg_inf_buf, zero_id_buf)
        bad = torch.isneginf(normal[0])
        normal = (torch.where(bad, fallback[0], normal[0]), torch.where(bad, fallback[1], normal[1]))

    cls_pairs = (
        normal,                                                                  # 0: normal
        _slice_max(log_p, 0xC2, 0xE0, neg_inf_buf, zero_id_buf),                 # 1: lead2
        _slice_max(log_p, 0xE0, 0xE1, neg_inf_buf, zero_id_buf),                 # 2: lead3_e0
        _slice_max(log_p, 0xED, 0xEE, neg_inf_buf, zero_id_buf),                 # 3: lead3_ed
        _merge_max(                                                              # 4: lead3_norm
            _slice_max(log_p, 0xE1, 0xED, neg_inf_buf, zero_id_buf),
            _slice_max(log_p, 0xEE, 0xF0, neg_inf_buf, zero_id_buf),
        ),
        _slice_max(log_p, 0xF0, 0xF1, neg_inf_buf, zero_id_buf),                 # 5: lead4_f0
        _slice_max(log_p, 0xF1, 0xF4, neg_inf_buf, zero_id_buf),                 # 6: lead4_norm
        _slice_max(log_p, 0xF4, 0xF5, neg_inf_buf, zero_id_buf),                 # 7: lead4_f4
        _slice_max(log_p, 0x80, 0xC0, neg_inf_buf, zero_id_buf),                 # 8: cont_all
        _slice_max(log_p, 0xA0, 0xC0, neg_inf_buf, zero_id_buf),                 # 9: cont_a0_bf
        _slice_max(log_p, 0x80, 0xA0, neg_inf_buf, zero_id_buf),                 # 10: cont_80_9f
        _slice_max(log_p, 0x90, 0xC0, neg_inf_buf, zero_id_buf),                 # 11: cont_90_bf
        _slice_max(log_p, 0x80, 0x90, neg_inf_buf, zero_id_buf),                 # 12: cont_80_8f
    )

    cls_sc = torch.stack([p[0] for p in cls_pairs], dim=0).to(device="cpu")  # (13, B, L)
    cls_id = torch.stack([p[1] for p in cls_pairs], dim=0).to(device="cpu")  # (13, B, L)

    dp = torch.full((bsz, 8), float("-inf"), dtype=torch.float32)
    dp[:, 0] = 0.0
    bp_state = torch.zeros((seq_len, bsz, 8), dtype=torch.long)
    bp_tok = torch.zeros((seq_len, bsz, 8), dtype=torch.long)

    for j in range(seq_len):
        next_dp = torch.full((bsz, 8), float("-inf"), dtype=torch.float32)
        for dst, edges in enumerate(_UTF8_INCOMING):
            if len(edges) == 1:
                src, c_idx = edges[0]
                next_dp[:, dst] = dp[:, src] + cls_sc[c_idx, :, j]
                bp_state[j, :, dst] = src
                bp_tok[j, :, dst] = cls_id[c_idx, :, j]
            else:
                cand_sc = torch.stack([dp[:, src] + cls_sc[c_idx, :, j] for src, c_idx in edges], dim=0)
                best_sc, best_e = cand_sc.max(dim=0)
                src_tbl = torch.tensor([src for src, _ in edges], dtype=torch.long)
                tok_tbl = torch.stack([cls_id[c_idx, :, j] for _, c_idx in edges], dim=0)
                next_dp[:, dst] = best_sc
                bp_state[j, :, dst] = src_tbl[best_e]
                bp_tok[j, :, dst] = tok_tbl.gather(0, best_e.unsqueeze(0)).squeeze(0)
        dp = next_dp

    bp_state_l = bp_state.tolist()
    bp_tok_l = bp_tok.tolist()
    v_lens_l = v_lens.to(device="cpu").tolist()
    out_cpu = torch.full((bsz, seq_len), int(pad_token_id), dtype=torch.long)
    for b in range(bsz):
        nk = int(v_lens_l[b])
        if nk <= 0:
            continue
        st = 0
        for j in range(nk - 1, -1, -1):
            out_cpu[b, j] = bp_tok_l[j][b][st]
            st = bp_state_l[j][b][st]

    out_ids = out_cpu.to(device=device)
    raw_argmax = probs.argmax(dim=-1)
    valid_mask = torch.arange(seq_len, device=device).unsqueeze(0) < v_lens.unsqueeze(1)
    # Bug Fix (#098): Track per-row UTF-8 repairs so Best-of-K reranking counts only the B selected
    # winners rather than summing across all K*B candidate rollouts (4x inflation in K=4 telemetry).
    per_row_repairs = ((out_ids != raw_argmax) & valid_mask).long().sum(dim=-1)
    n_repaired = int(per_row_repairs.sum().item())
    if return_per_row:
        return out_ids, n_repaired, per_row_repairs
    return out_ids, n_repaired



def _repeat_opt(t: Optional[torch.Tensor], k: int) -> Optional[torch.Tensor]:
    if t is None:
        return None
    return t.repeat_interleave(k, dim=0)


@torch.no_grad()
def sample_simplex_best_of_k_p1(
    model: Any,
    length_predictor: Optional[Any],
    encoder: Any,
    tokenizer: Any,
    z_chunk_raw: torch.Tensor,
    z_chunk_wht: torch.Tensor,
    z_macro_wht: Optional[torch.Tensor] = None,
    has_macro: Optional[torch.Tensor] = None,
    beat_idx: Optional[torch.Tensor] = None,
    ctx_tokens: Optional[torch.Tensor] = None,
    ctx_mask: Optional[torch.Tensor] = None,
    a_tokens: Optional[torch.Tensor] = None,
    a_ids: Optional[torch.Tensor] = None,
    a_mask: Optional[torch.Tensor] = None,
    k_candidates: int = 4,
    num_rounds: int = 4,
    ode_steps_per_round: int = 6,
    warm_start_t: float = 0.35,
    revision_enabled: bool = True,
    use_utf8_viterbi: bool = True,
    use_true_len: bool = False,
    true_len: Optional[torch.Tensor] = None,
    canvas_margin: int = 4,
    max_canvas_len: int = 16,
    valid_threshold: float = 0.5,
    pad_token_id: int = 256,
    seed: int = 42,
) -> Dict[str, Any]:
    """Batched Best-of-K Simplex ODE sampling with direct encoder `z_god` cosine reranking."""
    bsz = z_chunk_wht.size(0)
    device = z_chunk_wht.device
    z_raw = z_chunk_raw.to(device=device, dtype=torch.float32)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    k = int(k_candidates)
    if k <= 1:
        out = model.sample_batch_revisable(
            z_chunk_wht=z_chunk_wht,
            z_macro_wht=z_macro_wht,
            has_macro=has_macro,
            beat_idx=beat_idx,
            ctx_tokens=ctx_tokens,
            ctx_mask=ctx_mask,
            a_tokens=a_tokens,
            a_ids=a_ids,
            a_mask=a_mask,
            length_predictor=length_predictor,
            num_rounds=num_rounds,
            ode_steps_per_round=ode_steps_per_round,
            warm_start_t=warm_start_t,
            revision_enabled=revision_enabled,
            use_utf8_viterbi=use_utf8_viterbi,
            use_true_len=use_true_len,
            true_len=true_len,
            canvas_margin=canvas_margin,
            max_canvas_len=max_canvas_len,
            valid_threshold=valid_threshold,
            pad_token_id=pad_token_id,
            tokenizer=tokenizer,
            generator=gen,
        )
        gen_ids = out["gen_ids"]
        gen_lens = out["gen_lens"]
        cand_mask = (
            torch.arange(gen_ids.size(1), device=gen_ids.device).unsqueeze(0) < gen_lens.unsqueeze(1)
        ).float()
        z_cand = encoder.encode_dual(gen_ids, attention_mask=cand_mask, return_hidden=False)["z_god"]
        rt_cos = F.cosine_similarity(z_cand.to(device=device, dtype=torch.float32), z_raw, dim=-1)
        out["mean_best_rt_cos"] = float(rt_cos.mean().item()) if rt_cos.numel() > 0 else 0.0
        out["k_candidates"] = 1
        return out

    cand_out = model.sample_batch_revisable(
        z_chunk_wht=_repeat_opt(z_chunk_wht, k),
        z_macro_wht=_repeat_opt(z_macro_wht, k),
        has_macro=_repeat_opt(has_macro, k),
        beat_idx=_repeat_opt(beat_idx, k),
        ctx_tokens=_repeat_opt(ctx_tokens, k),
        ctx_mask=_repeat_opt(ctx_mask, k),
        a_tokens=_repeat_opt(a_tokens, k),
        a_ids=_repeat_opt(a_ids, k),
        a_mask=_repeat_opt(a_mask, k),
        length_predictor=length_predictor,
        num_rounds=num_rounds,
        ode_steps_per_round=ode_steps_per_round,
        warm_start_t=warm_start_t,
        revision_enabled=revision_enabled,
        use_utf8_viterbi=use_utf8_viterbi,
        use_true_len=use_true_len,
        true_len=_repeat_opt(true_len, k),
        canvas_margin=canvas_margin,
        max_canvas_len=max_canvas_len,
        valid_threshold=valid_threshold,
        pad_token_id=pad_token_id,
        tokenizer=tokenizer,
        generator=gen,
    )

    cand_ids = cand_out["gen_ids"]
    cand_lens = cand_out["gen_lens"]
    cand_confs = cand_out["gen_confs"]
    cand_mask = (
        torch.arange(cand_ids.size(1), device=cand_ids.device).unsqueeze(0) < cand_lens.unsqueeze(1)
    ).float()
    z_cand = encoder.encode_dual(cand_ids, attention_mask=cand_mask, return_hidden=False)["z_god"]
    z_chunk_raw_rep = z_raw.repeat_interleave(k, dim=0)
    rt_cos = F.cosine_similarity(
        z_cand.to(device=device, dtype=torch.float32), z_chunk_raw_rep.float(), dim=-1
    ).view(bsz, k)
    scores = rt_cos + 0.05 * cand_confs.to(device=device, dtype=torch.float32).view(bsz, k)
    best_k = scores.argmax(dim=1)
    best_rt_cos = rt_cos.gather(1, best_k.unsqueeze(1)).squeeze(1)

    win_idx = torch.arange(bsz, device=device, dtype=torch.long) * k + best_k
    win_idx_list = win_idx.tolist()
    per_row_rep = cand_out.get("n_utf8_repairs_per_row")
    if isinstance(per_row_rep, torch.Tensor) and per_row_rep.ndim == 1 and per_row_rep.numel() == bsz * k:
        win_repairs_per_row: Optional[torch.Tensor] = per_row_rep.to(
            device=win_idx.device, dtype=torch.long
        )[win_idx]
        win_n_utf8_repairs = int(win_repairs_per_row.sum().item())
    else:
        win_repairs_per_row = None
        win_n_utf8_repairs = int(cand_out.get("n_utf8_repairs", 0))

    out = {
        "gen_ids": cand_ids[win_idx],
        "gen_lens": cand_lens[win_idx],
        "pred_len": cand_out["pred_len"][win_idx],
        "gen_texts": [cand_out["gen_texts"][idx] for idx in win_idx_list],
        "gen_confs": cand_confs[win_idx],
        "mean_p_copy": cand_out.get("mean_p_copy", 0.0),
        "mean_revisions_per_beat": cand_out.get("mean_revisions_per_beat", 0.0),
        "n_utf8_repairs": win_n_utf8_repairs,
        "mean_best_rt_cos": float(best_rt_cos.mean().item()) if best_rt_cos.numel() > 0 else 0.0,
        "k_candidates": k,
    }
    if win_repairs_per_row is not None:
        out["n_utf8_repairs_per_row"] = win_repairs_per_row
    if "p1_final" in cand_out:
        out["p1_final"] = cand_out["p1_final"][win_idx]
    return out
