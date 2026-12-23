#!/usr/bin/env python3
"""Phase 4 v4.4 Coarse-Conditioned Left-Brain Production Trainer (#118).

Warm-starts `#098` `SimplexFlowBrocaV43` (8L, d_flow=512, 8H, stabilize_bf16=True) +
`AnchorV4ChunkLengthPredictor` on an exact 30%/40%/30% mixture (clean nested-k / calibrated
degraded / real filtered v6 GTA), with `z_chunk_clean_wht=None` length-predictor training,
Step-0 baseline, 4-Gate milestones, atomic resume, and unified `.safetensors` (`pca.*`) export.
"""

from __future__ import annotations

import argparse, os, random, sys, time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5, _fp32_guard
from model.phase5_v6_reasoning_deltanet import load_phase5_v6_planner
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    _move_state_to_cpu, _slice_active_ids, _spherical_mix_batched, _sync_if_cuda, build_full_sentence_cache,
    encode_ctx_batch, encode_real_active_ctx, get_amp_context, load_frozen_phase1_v3_encoder, resolve_device, set_seed,
)
from training.phase4_v44_coarse_utils import (
    GTAShardDataset, PrincipalSubspaceBasis, apply_calibrated_coarse_degradation, warm_start_from_p4_safetensors,
)
from training.phase4_v44_eval_suite import evaluate_v44_four_gates, format_v44_markdown_report
from training.train_phase4_v43_simplex_1p6m_cuda import (
    OmniOnlineBeatSampler, _atomic_write_json, _atomic_write_text, _warmup_cosine_lr, build_simplex_1p6m_models,
)

CLEAN_K_PROBS: Dict[int, float] = {64: 0.30, 128: 0.35, 256: 0.15, 1024: 0.20}
DEG_K_PROBS: Dict[int, float] = {64: 0.45, 128: 0.55}
GTA_K_PROBS: Dict[int, float] = {128: 0.60, 64: 0.25, 1024: 0.15}
_PROD_DEFAULTS: Dict[str, int] = {
    "steps": 20000, "batch_size": 64, "grad_accum": 4, "eval_val_n": 200, "final_eval_val_n": 1000,
    "eval_gta_n": 128, "swap_n": 64, "k_rerank": 4, "num_rounds": 4, "ode_steps_per_round": 6, "save_every": 1000, "eval_every": 5000,
}
_SMOKE_DEFAULTS: Dict[str, int] = {
    "steps": 2, "batch_size": 6, "grad_accum": 1, "eval_val_n": 4, "final_eval_val_n": 4,
    "eval_gta_n": 4, "swap_n": 4, "k_rerank": 1, "num_rounds": 2, "ode_steps_per_round": 2, "save_every": 1, "eval_every": 2,
}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 4 v4.4 Coarse-Conditioned Left-Brain Trainer (#118)")
    str_flags = (
        ("--p1_ckpt", "checkpoints/p1_v3/charencoder_pt_v3_best"),
        ("--p4_ckpt", "checkpoints/p4_v43_simplex_1p6m/phase4_v43_simplex_1p6m.safetensors"),
        ("--gta_cache_dir", "checkpoints/p4_v44_gta_cache"), ("--v6_ckpt", None),
        ("--omni_jsonl_path", None), ("--val_corpus_path", None),
        ("--out_dir", "checkpoints/phase4_v44_coarse_left_brain"), ("--device", "auto"),
    )
    flt_flags = (
        ("--lr", 8e-5), ("--min_lr", 1e-5), ("--clean_ratio", 0.30), ("--deg_ratio", 0.40), ("--gta_ratio", 0.30),
        ("--macro_dropout", 0.35), ("--stutter_weight", 15.0), ("--locked_corrupt_prob", 0.12),
        ("--l_ref_jitter_prob", 0.10), ("--warm_start_t", 0.35),
    )
    for flag, dval in str_flags:
        p.add_argument(flag, type=str, default=dval)
    for flag, dval in flt_flags:
        p.add_argument(flag, type=float, default=dval)
    for flag, dval in (("--warmup_steps", 1000), ("--max_train_rows", 0), ("--seed", 42)):
        p.add_argument(flag, type=int, default=dval)
    for k in _PROD_DEFAULTS:
        p.add_argument(f"--{k}", type=int, default=None)
    p.add_argument("--eval_step_0", dest="eval_step_0", action="store_true", default=True)
    p.add_argument("--no_eval_step_0", dest="eval_step_0", action="store_false")
    p.add_argument("--smoke", action="store_true")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    args = build_arg_parser().parse_args(argv)
    for k, v in (_SMOKE_DEFAULTS if args.smoke else _PROD_DEFAULTS).items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    args.n_layers, args.d_flow, args.n_heads, args.stabilize_bf16 = 8, 512, 8, True
    args.target_chunk_tokens, args.max_chunk_tokens, args.max_canvas_len, args.canvas_margin = 10, 12, 16, 4
    args.max_target_len, args.max_ctx_len, args.max_active_len, args.mix_50k_prob, args.full_mask_prob = 88, 96, 192, 0.20, 0.30
    return args


def compute_mixed_sub_counts(
    batch_size: int, clean_ratio: float = 0.30, deg_ratio: float = 0.40, gta_ratio: float = 0.30
) -> Tuple[int, int, int]:
    """Split `batch_size` into exact `(n_clean, n_deg, n_gta)` summing to `batch_size`."""
    bsz = max(1, int(batch_size))
    c_r, d_r, g_r = max(0.0, float(clean_ratio)), max(0.0, float(deg_ratio)), max(0.0, float(gta_ratio))
    tot = max(1e-8, c_r + d_r + g_r)
    n_clean = min(bsz, int(round(bsz * c_r / tot)))
    n_gta = min(bsz - n_clean, int(round(bsz * g_r / tot)))
    return n_clean, max(0, bsz - n_clean - n_gta), n_gta


def _sample_clamped_ks(n: int, k_probs: Dict[int, float], d_z: int, rng: random.Random) -> List[int]:
    merged: Dict[int, float] = {}
    for k, p in k_probs.items():
        if float(p) > 0.0:
            kk = max(1, min(int(k), int(d_z)))
            merged[kk] = merged.get(kk, 0.0) + float(p)
    if not merged:
        return [int(d_z)] * n
    ks = sorted(merged.keys())
    return rng.choices(ks, weights=[merged[k] for k in ks], k=n)


@torch.no_grad()
def build_mixed_v44_batch(
    online_sampler: OmniOnlineBeatSampler, gta_dataset: GTAShardDataset, encoder: Any, tokenizer: Any,
    basis: PrincipalSubspaceBasis, whitener: PureZGodWhitenerV5, batch_size: int,
    clean_ratio: float, deg_ratio: float, gta_ratio: float, macro_dropout: float,
    py_rng: random.Random, device: torch.device,
    max_chunk_tokens: int = 12, max_ctx_len: int = 96, max_active_len: int = 192,
) -> Dict[str, Any]:
    """Build unified 30%/40%/30% `(clean nested-k / calibrated degraded / real GTA)` batch."""
    pad_id = int(tokenizer.pad_token_id)
    n_clean, n_deg, n_gta = compute_mixed_sub_counts(batch_size, clean_ratio, deg_ratio, gta_ratio)
    amp_ctx, _ = get_amp_context(device)
    tgt_ids_l, tgt_len_l, pfx_ids_l, act_ids_l, b_idx_l, z_ck_l, z_mc_l = [], [], [], [], [], [], []

    n_online = n_clean + n_deg
    if n_online > 0:
        on_raw = online_sampler.sample_batch(n_online, py_rng)
        on_tgt = on_raw["tgt_ids"].to(device=device, dtype=torch.long, non_blocking=True)
        on_par = on_raw["parent_ids"].to(device=device, dtype=torch.long, non_blocking=True)
        with amp_ctx:
            z_ck_on = encoder.encode_dual(on_tgt, attention_mask=(on_tgt != pad_id).float(), return_hidden=False)["z_god"].float()
            z_mc_on = encoder.encode_dual(on_par, attention_mask=(on_par != pad_id).float(), return_hidden=False)["z_god"].float()
        z_ck_on_wht, z_mc_on_wht = whitener.whiten(z_ck_on), whitener.whiten(z_mc_on)

        if n_clean > 0:
            clean_ks = _sample_clamped_ks(n_clean, CLEAN_K_PROBS, basis.d_z, py_rng)
            clean_kt, z_c_in = torch.tensor(clean_ks, dtype=torch.long), z_ck_on_wht[:n_clean]
            z_c_aug = torch.empty_like(z_c_in)
            with _fp32_guard(device):
                for kv in sorted(set(clean_ks)):
                    m = (clean_kt == kv).to(device)
                    z_c_aug[m] = basis.truncate_and_lift(z_c_in[m], kv, whitener)[1]
            z_ck_l.append(z_c_aug); z_mc_l.append(z_mc_on_wht[:n_clean])

        if n_deg > 0:
            z_d_in, z_d_mac = z_ck_on_wht[n_clean:], z_mc_on_wht[n_clean:]
            act_d = on_raw["active_ids"][n_clean:].to(device=device, dtype=torch.long)
            act_m = act_d != pad_id
            has_row, z_pm_wht = act_m.any(dim=1), z_d_mac.clone()
            if bool(has_row.any()):
                eff_l = int(torch.nonzero(act_m.any(dim=0), as_tuple=False).max().item()) + 1
                with amp_ctx:
                    z_pm_raw = encoder.encode_dual(act_d[has_row, :eff_l], attention_mask=act_m[has_row, :eff_l].float(), return_hidden=False)["z_god"].float()
                z_pm_wht[has_row] = whitener.whiten(z_pm_raw)
            deg_ks = _sample_clamped_ks(n_deg, DEG_K_PROBS, basis.d_z, py_rng)
            deg_kt, z_d_aug = torch.tensor(deg_ks, dtype=torch.long), torch.empty_like(z_d_in)
            with _fp32_guard(device):
                for kv in sorted(set(deg_ks)):
                    m = (deg_kt == kv).to(device)
                    z_d_aug[m] = apply_calibrated_coarse_degradation(
                        z_d_in[m], z_pm_wht[m], basis, whitener, kv, (0.05, 0.35), (0.45, 0.88), (0.98, 1.12)
                    )[1]
                z_d_mac_deg = _spherical_mix_batched(z_d_mac, 0.50 + 0.50 * torch.rand((n_deg, 1), device=device, dtype=torch.float32))
            z_ck_l.append(z_d_aug); z_mc_l.append(z_d_mac_deg)
        tgt_ids_l.append(on_tgt); pfx_ids_l.append(on_raw["prefix_ids"]); act_ids_l.append(on_raw["active_ids"])
        tgt_len_l.append(on_raw["tgt_len"].to(device, torch.long, non_blocking=True))
        b_idx_l.append(on_raw["beat_idx"].to(device, torch.long, non_blocking=True))

    if n_gta > 0:
        gb = gta_dataset.sample_batch(
            n_gta, tokenizer, whitener, basis, rng=py_rng, k_probs=GTA_K_PROBS,
            max_chunk_tokens=max_chunk_tokens, max_ctx_len=max_ctx_len, max_active_len=max_active_len, device=device,
        )
        tgt_ids_l.append(gb["tgt_ids"].to(device, torch.long, non_blocking=True))
        tgt_len_l.append(gb["tgt_len"].to(device, torch.long, non_blocking=True))
        pfx_ids_l.append(gb["prefix_ids"]); act_ids_l.append(gb["active_ids"])
        b_idx_l.append(gb["beat_idx"].to(device, torch.long, non_blocking=True))
        z_ck_l.append(gb["z_chunk_aug_wht"]); z_mc_l.append(gb["z_macro_wht"])

    prefix_ids_cpu, active_ids_cpu = torch.cat(pfx_ids_l, dim=0), torch.cat(act_ids_l, dim=0)
    ctx_tokens, ctx_mask = encode_ctx_batch(encoder, prefix_ids_cpu, pad_id, device)
    a_tokens, _, a_mask = encode_real_active_ctx(encoder, active_ids_cpu, pad_id, device)
    a_ids = _slice_active_ids(active_ids_cpu, a_mask, pad_id, device)
    return {
        "tgt_ids": torch.cat(tgt_ids_l, dim=0), "tgt_len": torch.cat(tgt_len_l, dim=0),
        "beat_idx": torch.cat(b_idx_l, dim=0), "z_chunk_aug_wht": torch.cat(z_ck_l, dim=0),
        "z_macro_wht": torch.cat(z_mc_l, dim=0),
        "has_macro": (torch.rand(int(prefix_ids_cpu.size(0)), device=device) > float(macro_dropout)).float(),
        "ctx_tokens": ctx_tokens, "ctx_mask": ctx_mask, "a_tokens": a_tokens, "a_ids": a_ids, "a_mask": a_mask,
        "counts": {"clean": n_clean, "deg": n_deg, "gta": n_gta},
    }


def _save_v44_resume_ckpt(
    resume_path: str, step: int, steps: int, model: SimplexFlowBrocaV43,
    length_predictor: AnchorV4ChunkLengthPredictor, optimizer: torch.optim.Optimizer,
    history: List[Dict[str, float]], eval_milestones: List[Dict[str, Any]], step0_ref: Optional[Dict[str, Any]],
    elapsed_s: float, stats: Dict[str, torch.Tensor], py_rng: random.Random, device: torch.device,
) -> None:
    _sync_if_cuda(device)
    os.makedirs(os.path.dirname(resume_path) or ".", exist_ok=True)
    rs: Dict[str, Any] = {"device_type": device.type, "cpu_rng_state": torch.get_rng_state(), "py_rng_state": py_rng.getstate()}
    if device.type == "cuda" and torch.cuda.is_available():
        rs["cuda_rng_state"] = torch.cuda.get_rng_state(device)
    tmp_path = f"{resume_path}.tmp"
    torch.save({
        "step": int(step), "steps": int(steps), "elapsed_s": float(elapsed_s), "rng_state": rs,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "length_predictor_state_dict": {k: v.detach().cpu() for k, v in length_predictor.state_dict().items()},
        "optimizer_state_dict": _move_state_to_cpu(optimizer.state_dict()),
        "history": history, "eval_milestones": eval_milestones, "step0_ref": step0_ref,
        "g_mean": stats["g_mean"].detach().cpu().float(), "g_std": stats["g_std"].detach().cpu().float(),
    }, tmp_path)
    os.replace(tmp_path, resume_path)


def export_v44_safetensors(
    out_dir: str, model: SimplexFlowBrocaV43, length_predictor: AnchorV4ChunkLengthPredictor,
    stats: Dict[str, torch.Tensor], basis: PrincipalSubspaceBasis, args: Any,
    final_eval: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Export unified `.safetensors` (`model.*`, `len_pred.*`, `stats.*`, `pca.*`) + config JSON."""
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    sf_path, cfg_path = os.path.join(out_dir, "phase4_v44_coarse_left_brain.safetensors"), os.path.join(out_dir, "phase4_v44_coarse_left_brain_config.json")
    tensors: Dict[str, torch.Tensor] = {
        **{f"model.{k}": v.detach().cpu().clone().contiguous() for k, v in model.state_dict().items()},
        **{f"len_pred.{k}": v.detach().cpu().clone().contiguous() for k, v in length_predictor.state_dict().items()},
        "stats.g_mean": stats["g_mean"].detach().cpu().float().clone().contiguous(),
        "stats.g_std": stats["g_std"].detach().cpu().float().clone().contiguous(),
        **basis.to_safetensors_dict(),
    }
    tmp_sf = f"{sf_path}.tmp"; save_file(tensors, tmp_sf); os.replace(tmp_sf, sf_path)
    cfg: Dict[str, Any] = {
        "model_kind": "simplex_flow_coarse_v44", "has_pca_basis": True, "uses_h_perp_slots": False, "num_sem_slots": 0,
        **{k: int(getattr(model, k)) for k in ("d_z", "d_model", "d_macro", "d_ctx", "d_flow", "d_ptr", "n_layers", "n_heads", "vocab_size", "max_beats")},
        "simplex_gamma": float(model.simplex_gamma), "simplex_tau": float(model.simplex_tau), "stabilize_bf16": bool(model.stabilize_bf16),
        "pca_evr_128": round(float(basis.evr_cumsum[min(127, int(basis.d_z) - 1)].item()), 6),
        "final_verdict_gates": final_eval.get("verdict_gates") if final_eval else None,
        **{k: int(getattr(args, k, dv)) for k, dv in (("target_chunk_tokens", 10), ("max_chunk_tokens", 12), ("max_canvas_len", 16), ("canvas_margin", 4), ("max_target_len", 88), ("max_ctx_len", 96), ("max_active_len", 192), ("num_rounds", 4), ("ode_steps_per_round", 6), ("k_rerank", 4), ("steps", 20000), ("batch_size", 64), ("grad_accum", 4), ("warmup_steps", 1000))},
        **{k: float(getattr(args, k, dv)) for k, dv in (("warm_start_t", 0.35), ("lr", 8e-5), ("min_lr", 1e-5), ("clean_ratio", 0.30), ("deg_ratio", 0.40), ("gta_ratio", 0.30), ("macro_dropout", 0.35), ("stutter_weight", 15.0), ("locked_corrupt_prob", 0.12), ("l_ref_jitter_prob", 0.10))},
    }
    _atomic_write_json(cfg_path, cfg)
    return sf_path, cfg_path


def _write_milestone_files(out_dir: str, payload: Dict[str, Any], step0_ref: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    step = int(payload["step"])
    j_path, m_path = os.path.join(out_dir, f"eval_step_{step:06d}.json"), os.path.join(out_dir, f"eval_step_{step:06d}.md")
    _atomic_write_json(j_path, payload); _atomic_write_text(m_path, format_v44_markdown_report(payload, step0_ref=step0_ref))
    g1, g2, g3 = payload["gate1"], payload["gate2"], payload["gate3"]
    print(f"[EVAL step {step}] k1024 RT={g1['k1024_retention']['RT_cos']:.4f} SemR@1={g1['k1024_retention']['SemR@1']:.4f} | clean128 RT={g1['clean_k128']['RT_cos']:.4f} R@1={g1['clean_k128']['Val_Sem_R1']:.4f} | gta128 RT={g2['val_gta_real']['v6_tf_fused_k128']['RT_cos']:.4f} R@1={g2['val_gta_real']['v6_tf_fused_k128']['Val_Sem_R1']:.4f} | SwapWin={g3['degraded_swap_k128']['Swap_WinRate_pct']:.1f}% ZM_R@1={g3['zero_mean_baseline']['Val_Sem_R1']:.4f}", flush=True)
    return j_path, m_path


def train_phase4_v44(
    model: SimplexFlowBrocaV43, length_predictor: AnchorV4ChunkLengthPredictor, encoder: Any, tokenizer: Any,
    online_sampler: OmniOnlineBeatSampler, gta_dataset: GTAShardDataset, basis: PrincipalSubspaceBasis,
    whitener: PureZGodWhitenerV5, val_cache: Dict[str, Any], val_gta_pack: Dict[str, Any],
    stats: Dict[str, torch.Tensor], args: argparse.Namespace, device: torch.device, v6_planner: Optional[Any] = None,
) -> Dict[str, Any]:
    """Warm-started mixed-condition Stage A1 training loop with Step-0 baseline & atomic resume."""
    pad_id, grad_accum = int(tokenizer.pad_token_id), max(1, int(args.grad_accum))
    params = list(model.parameters()) + list(length_predictor.parameters())
    optimizer = torch.optim.AdamW(params, lr=float(args.lr), weight_decay=1e-2, betas=(0.9, 0.98), eps=1e-6)
    amp_ctx, _ = get_amp_context(device)
    py_rng = random.Random(int(args.seed))

    resume_path = os.path.join(args.out_dir, "resume_v44_coarse_left_brain.pt")
    start_step, elapsed_prior_s = 0, 0.0
    history: List[Dict[str, float]] = []
    eval_milestones: List[Dict[str, Any]] = []
    step0_ref: Optional[Dict[str, Any]] = None

    if os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"]); length_predictor.load_state_dict(ckpt["length_predictor_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step, elapsed_prior_s = int(ckpt["step"]), float(ckpt.get("elapsed_s", 0.0))
        history, eval_milestones, step0_ref = list(ckpt.get("history", [])), list(ckpt.get("eval_milestones", [])), ckpt.get("step0_ref")
        if "g_mean" in ckpt and "g_std" in ckpt:
            stats["g_mean"], stats["g_std"] = ckpt["g_mean"].detach().cpu().float(), ckpt["g_std"].detach().cpu().float().clamp(min=1e-5)
            whitener.g_mean.copy_(stats["g_mean"].to(device)); whitener.g_std.copy_(stats["g_std"].to(device))
        rs = ckpt.get("rng_state")
        if isinstance(rs, dict):
            if "py_rng_state" in rs: py_rng.setstate(rs["py_rng_state"])
            if rs.get("device_type") == device.type:
                if "cpu_rng_state" in rs: torch.set_rng_state(rs["cpu_rng_state"].cpu().to(torch.uint8))
                if device.type == "cuda" and "cuda_rng_state" in rs and torch.cuda.is_available():
                    torch.cuda.set_rng_state(rs["cuda_rng_state"].cpu().to(torch.uint8), device)
        print(f"[RESUME] Loaded v44_coarse_left_brain from step {start_step}/{args.steps}", flush=True)

    def _run_eval(ev_step: int, ev_val_n: int, ref_s0: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        ev = evaluate_v44_four_gates(
            model, length_predictor, encoder, tokenizer, basis, whitener, stats, val_cache, val_gta_pack,
            args, device, v6_planner=v6_planner, step=ev_step, step0_ref=ref_s0, val_n=ev_val_n,
        )
        _write_milestone_files(args.out_dir, ev, step0_ref=ref_s0)
        eval_milestones.append(ev)
        return ev

    if start_step == 0 and bool(args.eval_step_0) and step0_ref is None:
        step0_ref = _run_eval(0, int(args.eval_val_n), None)

    last_eval: Optional[Dict[str, Any]] = eval_milestones[-1] if eval_milestones else None
    model.train(); length_predictor.train()
    t0 = time.perf_counter()

    for step in range(start_step + 1, int(args.steps) + 1):
        cur_lr = _warmup_cosine_lr(step - 1, int(args.steps), float(args.lr), float(args.min_lr), int(args.warmup_steps))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        optimizer.zero_grad(set_to_none=True)
        acc_m: Dict[str, float] = {}

        for _ in range(grad_accum):
            mb = build_mixed_v44_batch(
                online_sampler, gta_dataset, encoder, tokenizer, basis, whitener, int(args.batch_size),
                float(args.clean_ratio), float(args.deg_ratio), float(args.gta_ratio), float(args.macro_dropout),
                py_rng, device, int(args.max_chunk_tokens), int(args.max_ctx_len), int(args.max_active_len),
            )
            # Bug Fix (#094 / #116 Degraded-Input Length Collapse):
            # (1) Problem: Training `AnchorV4ChunkLengthPredictor` on clean-only `z_chunk_clean_wht`
            #     causes predicted length collapse under coarse/degraded/GTA vectors at inference.
            # (2) Method: Pass `z_chunk_clean_wht=None` so `SimplexFlowBrocaV43.compute_loss` trains
            #     `length_predictor` directly on coarse/degraded/GTA `z_chunk_aug_wht`.
            # (3) Caveat: Keep `z_chunk_clean_wht=None` invariant in all v4.4+ coarse finetunes.
            with amp_ctx:
                loss, metrics = model.compute_loss(
                    target_ids=mb["tgt_ids"], valid_len=mb["tgt_len"], z_chunk_wht=mb["z_chunk_aug_wht"],
                    z_macro_wht=mb["z_macro_wht"], has_macro=mb["has_macro"], beat_idx=mb["beat_idx"],
                    ctx_tokens=mb["ctx_tokens"], ctx_mask=mb["ctx_mask"], a_tokens=mb["a_tokens"],
                    a_ids=mb["a_ids"], a_mask=mb["a_mask"], length_predictor=length_predictor,
                    full_mask_prob=float(args.full_mask_prob), locked_corrupt_prob=float(args.locked_corrupt_prob),
                    canvas_margin=int(args.canvas_margin), max_canvas_len=int(args.max_canvas_len),
                    pad_token_id=pad_id, z_chunk_clean_wht=None, stutter_weight=float(args.stutter_weight),
                    l_ref_jitter_prob=float(args.l_ref_jitter_prob),
                )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite loss at step {step}: {float(loss.detach().item())}")
            (loss / float(grad_accum)).backward()
            for mk, mv in metrics.items():
                acc_m[mk] = acc_m.get(mk, 0.0) + float(mv) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

        if step == 1 or step == 100 or step % 250 == 0 or step == int(args.steps):
            _sync_if_cuda(device)
            el = elapsed_prior_s + float(time.perf_counter() - t0)
            row = {"step": float(step), "lr": float(cur_lr), "elapsed_s": round(el, 2), **acc_m}
            history.append(row)
            print(f"[v44_coarse] step {step}/{args.steps} | loss={row['loss_total']:.4f} ce_v={row['loss_ce_valid']:.4f} len={row['loss_len']:.4f} stut={row['loss_stutter']:.4f} ptr={row['loss_ptr']:.4f} lr={cur_lr:.2e} ({el:.1f}s)", flush=True)

        if int(args.eval_every) > 0 and (step % int(args.eval_every) == 0):
            last_eval = _run_eval(step, int(args.final_eval_val_n) if step == int(args.steps) else int(args.eval_val_n), step0_ref)
            model.train(); length_predictor.train()

        if int(args.save_every) > 0 and (step % int(args.save_every) == 0):
            _save_v44_resume_ckpt(resume_path, step, int(args.steps), model, length_predictor, optimizer, history, eval_milestones, step0_ref, elapsed_prior_s + float(time.perf_counter() - t0), stats, py_rng, device)

    total_el = elapsed_prior_s + float(time.perf_counter() - t0)
    if last_eval is None or int(last_eval.get("step", -1)) != int(args.steps):
        last_eval = _run_eval(int(args.steps), int(args.final_eval_val_n), step0_ref)
    if start_step < int(args.steps):
        _save_v44_resume_ckpt(resume_path, int(args.steps), int(args.steps), model, length_predictor, optimizer, history, eval_milestones, step0_ref, total_el, stats, py_rng, device)
    model.eval(); length_predictor.eval()
    return {"history": history, "eval_milestones": eval_milestones, "step0_ref": step0_ref, "final_eval": last_eval, "train_seconds": round(total_el, 2)}


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    set_seed(int(args.seed))
    device = resolve_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[Setup] device={device} smoke={args.smoke} steps={args.steps} bs={args.batch_size}x{args.grad_accum}", flush=True)

    tokenizer = CharTokenizer()
    p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
    encoder = p1_bundle["encoder"]
    pca_path, val_pack_path = os.path.join(args.gta_cache_dir, "pca_basis_v44.pt"), os.path.join(args.gta_cache_dir, "val_gta_eval_pack.pt")
    for req_p in (pca_path, val_pack_path):
        if not os.path.isfile(req_p):
            raise FileNotFoundError(f"Required GTA cache file missing: {req_p}")
    basis, gta_dataset = PrincipalSubspaceBasis.load(pca_path, device=device), GTAShardDataset(args.gta_cache_dir)
    val_gta_pack = torch.load(val_pack_path, map_location="cpu", weights_only=False)

    online_sampler = OmniOnlineBeatSampler(
        tokenizer=tokenizer, val_corpus_path=args.val_corpus_path, target_chunk_tokens=args.target_chunk_tokens,
        max_chunk_tokens=args.max_chunk_tokens, max_target_len=args.max_target_len, max_ctx_len=args.max_ctx_len,
        max_active_len=args.max_active_len, max_train_rows=args.max_train_rows, seed=args.seed,
        mix_50k_prob=args.mix_50k_prob, omni_jsonl_path=args.omni_jsonl_path,
    )
    val_cache = build_full_sentence_cache(
        online_sampler.val_recs[: max(int(args.eval_val_n), int(args.final_eval_val_n))],
        encoder, tokenizer, args.max_target_len, args.max_ctx_len, max(16, int(args.batch_size)), device,
    )
    model, length_predictor = build_simplex_1p6m_models(
        encoder=encoder, tok_emb_unit=p1_bundle["tok_emb_unit"], d_flow=args.d_flow,
        n_layers=args.n_layers, n_heads=args.n_heads, device=device, stabilize_bf16=bool(args.stabilize_bf16),
    )
    stats = warm_start_from_p4_safetensors(model, length_predictor, args.p4_ckpt, device)
    whitener = PureZGodWhitenerV5(d_z=int(encoder.z_dim), principal_rank=min(128, int(encoder.z_dim))).to(device)
    whitener.g_mean.copy_(stats["g_mean"].to(device)); whitener.g_std.copy_(stats["g_std"].to(device))
    whitener.principal_basis.copy_(basis.V_all[:, : whitener.principal_rank].to(device))

    v6_planner = None
    if args.v6_ckpt and os.path.exists(args.v6_ckpt):
        v6_planner = load_phase5_v6_planner(args.v6_ckpt, device=device)["planner"].eval()
        gm_d = float((v6_planner.whitener.g_mean.cpu() - stats["g_mean"]).abs().max().item())
        gs_d = float((v6_planner.whitener.g_std.cpu() - stats["g_std"]).abs().max().item())
        assert gm_d < 1e-5 and gs_d < 1e-5, f"v6 whitener mismatch vs #098: g_mean={gm_d:.2e}, g_std={gs_d:.2e}"

    tr = train_phase4_v44(
        model, length_predictor, encoder, tokenizer, online_sampler, gta_dataset, basis, whitener,
        val_cache, val_gta_pack, stats, args, device, v6_planner=v6_planner,
    )
    sf_path, cfg_path = export_v44_safetensors(args.out_dir, model, length_predictor, stats, basis, args, final_eval=tr["final_eval"])
    report = {
        "task": "train_phase4_v44_coarse_left_brain_colab_118", "device": str(device), "gta_beats": len(gta_dataset),
        "val_corpus_source": online_sampler.val_corpus_source, "dedup_removed": int(online_sampler.dedup_removed),
        "args": vars(args), "train_seconds": tr["train_seconds"], "history": tr["history"], "step0_ref": tr["step0_ref"],
        "eval_milestones": tr["eval_milestones"], "final_eval": tr["final_eval"], "safetensors_path": sf_path, "config_path": cfg_path,
    }
    rep_j, rep_m = os.path.join(args.out_dir, "phase4_v44_coarse_left_brain_report.json"), os.path.join(args.out_dir, "phase4_v44_coarse_left_brain_report.md")
    _atomic_write_json(rep_j, report); _atomic_write_text(rep_m, format_v44_markdown_report(tr["final_eval"], step0_ref=tr["step0_ref"]))
    print(f"[DONE] Exported {sf_path} | Report: {rep_j}, {rep_m}", flush=True)
    return report


if __name__ == "__main__":
    main()
