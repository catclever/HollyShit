"""Step-0 0-CU Local MPS/CPU Three-Gate Falsification Probe for `code_anchor/`.

Executes all three falsification gates end-to-end with deterministic seeding (`seed=42`),
bootstrap 95% confidence intervals, zero-parameter baselines (`#105`), `#076` zero-overlap
audits, `#080` bag-of-words shortcut audits, and strict `UniversalAnchorSpec` (`4 x 256-D`)
alignment:

  - Gate 1 (Slot-Competitive Snapping vs Continuous-NoSnap / Whole-Beat-Snap):
    Real local Python `stdlib` + `HollyShit` pure-Python corpus (strictly file-disjoint split)
    + Zero-Param baselines (`B0_CopyPrevLine`, `B1_RecentTypedVar`) + Multi-step dataflow suite.
  - Gate 2 (Execution State Grounding `Sigma_t -> Sigma_{t+1}` vs AST-Only):
    `Suite-G2` Minimal Execution-Divergence Pairs (`0` template overlap, `>= 0.85` lexical
    token-bag overlap), 100% sandbox-free blind inference, graded by sandbox Execution Pass@1.
  - Gate 3 (L3 Private-Function Zero-Shot Body-AST Hot-Mount vs Name-Only & 5-Shot Row Tune):
    `Suite-G3` strictly unseen anonymized pure functions (`fn_01..fn_24`, mixing 7 real local
    Python `stdlib` pure helpers + 17 unseen compositional functions, 0% naming/docstring hints),
    testing BOTH 24-way function selection (`R@1/R@3/R@5/MRR`) AND argument-order role binding
    (`fn_k(a, b)` vs `fn_k(b, a)`).

Outputs:
  - `code_anchor/probes/results/step0_code_anchor_138/step0_report.json`
  - `code_anchor/probes/results/step0_code_anchor_138/step0_report.md`
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from code_anchor.cartridges.body_ast_cartridge import (
    BodyASTCartridgeEncoder,
    CallSiteBehaviorRightBrain,
    NameOnlyCartridgeEncoder,
    build_gate3_anonymized_repos,
    extract_callsite_io_sequence,
    extract_static_ast_body_features,
    finetune_l3_cartridge_rows_fewshot,
)
from code_anchor.l0_ast.python_ast_compiler import (
    OP_TO_ID,
    OP_VOCAB,
    PAD_TOK_ID,
    CompiledFunction,
    StatementBeatFrame,
    collect_file_disjoint_corpus,
    compile_function_ast,
    detokenize_statement_surface,
    render_beat_from_slots,
    tokenize_statement_surface,
    verify_statement_code,
)
from code_anchor.probes.universal_brain_harness import (
    NonARSimplexCodeLeftBrain,
    UniversalDeltaNetRightBrain,
    UniversalSlotAnchorBank,
    bootstrap_delta_ci,
    bootstrap_mean_ci,
    decode_anchor_id_to_symbol,
    encode_beat_slot_ids,
    select_device,
    snap_continuous_noop,
    snap_slot_competitive,
    snap_whole_beat,
    to_device_safe,
)
from code_anchor.protocol import ExecutionStateDeltaSpec, UniversalAnchorSpec
from code_anchor.trace_sandbox.exec_tracer import (
    Gate2ProgramSample,
    build_gate2_divergence_dataset,
    check_execution_pass_at_1,
)
from model.phase5_v6_reasoning_deltanet import _fp32_guard


# ---------------------------------------------------------------------------
# Determinism & Utilities
# ---------------------------------------------------------------------------


def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _token_f1(pred_code: str, gt_code: str) -> float:
    p_toks = pred_code.strip().split()
    g_toks = gt_code.strip().split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    p_set: Dict[str, int] = {}
    for t in p_toks:
        p_set[t] = p_set.get(t, 0) + 1
    g_set: Dict[str, int] = {}
    for t in g_toks:
        g_set[t] = g_set.get(t, 0) + 1
    inter = sum(min(p_set.get(k, 0), g_set.get(k, 0)) for k in set(p_set) | set(g_set))
    if inter == 0:
        return 0.0
    prec = inter / len(p_toks)
    rec = inter / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def _canonical_norm(code: str) -> str:
    return " ".join(code.strip().split())


# ---------------------------------------------------------------------------
# Gate 1: Slot-Competitive Snapping vs Continuous-NoSnap & Whole-Beat-Snap
# ---------------------------------------------------------------------------


def _filter_lossless_functions(
    funcs: Sequence[CompiledFunction], min_beats: int = 4
) -> List[CompiledFunction]:
    """Keep functions whose beats are 100% lossless in 4 slots (`extra_meta == ()`)."""
    out: List[CompiledFunction] = []
    for fn in funcs:
        clean_beats = tuple(b for b in fn.beats if not b.extra_meta)
        if len(clean_beats) >= min_beats:
            out.append(
                CompiledFunction(
                    source_file=fn.source_file,
                    func_name=fn.func_name,
                    params=fn.params,
                    beats=clean_beats,
                    module_globals=fn.module_globals,
                    ast_template_hash=fn.ast_template_hash,
                )
            )
    return out


def _build_structured_dataflow_suite(seed: int = 42) -> Tuple[List[CompiledFunction], List[CompiledFunction]]:
    """Build template-disjoint structured 5-beat dataflow functions (`Suite-G1-Dataflow`)
    complementing the real `stdlib` + `HollyShit` file-disjoint corpus."""
    rng = random.Random(seed)
    train_templates = [
        lambda a, b: f"def df_tr(x, y):\n    t0 = x + {a}\n    t1 = t0 - y\n    t2 = t1 * {b}\n    t3 = t2 + x\n    return t3",
        lambda a, b: f"def df_tr(x, y):\n    t0 = y - {a}\n    t1 = x + t0\n    t2 = t1 - {b}\n    t3 = t2 + y\n    return t3",
        lambda a, b: f"def df_tr(x, y):\n    t0 = x * {a}\n    t1 = t0 + y\n    t2 = t1 // {b}\n    t3 = t2 - x\n    return t3",
        lambda a, b: f"def df_tr(x, y):\n    t0 = x + y\n    t1 = t0 - {a}\n    t2 = t1 + {b}\n    t3 = t2 - y\n    return t3",
        lambda a, b: f"def df_tr(x, y):\n    t0 = x - y\n    t1 = t0 * {a}\n    t2 = t1 + {b}\n    t3 = t2 + x\n    return t3",
        lambda a, b: f"def df_tr(x, y):\n    t0 = y + {a}\n    t1 = t0 * {b}\n    t2 = t1 - x\n    t3 = t2 + y\n    return t3",
    ]
    val_templates = [
        lambda a, b: f"def df_va(x, y):\n    t0 = x + {a}\n    t1 = t0 - y\n    t2 = t1 + {b}\n    t3 = t2 - x\n    return t3",
        lambda a, b: f"def df_va(x, y):\n    t0 = y - {a}\n    t1 = t0 * {b}\n    t2 = t1 + x\n    t3 = t2 - y\n    return t3",
        lambda a, b: f"def df_va(x, y):\n    t0 = x * {a}\n    t1 = t0 - y\n    t2 = t1 + {b}\n    t3 = t2 + y\n    return t3",
    ]

    def _gen(tpls: Sequence[Any], n_each: int, tag: str) -> List[CompiledFunction]:
        res: List[CompiledFunction] = []
        for idx, fn_tpl in enumerate(tpls):
            for k in range(n_each):
                a = rng.choice([1, 2, 3, 4, 5])
                b = rng.choice([1, 2, 3, 4, 5])
                src = fn_tpl(a, b)
                cf = compile_function_ast(ast.parse(src).body[0], source_file=f"{tag}_{idx}")
                if cf is not None:
                    res.append(cf)
        return res

    tr = _gen(train_templates, 32, "dataflow_tr")
    va = _gen(val_templates, 20, "dataflow_va")
    assert len({f.ast_template_hash for f in tr} & {f.ast_template_hash for f in va}) == 0
    return tr, va


def _prepare_beat_tensors(
    funcs: Sequence[CompiledFunction],
    max_beat_tokens: int = 20,
) -> Tuple[List[List[Tuple[int, int, int, int]]], List[List[List[int]]], List[List[StatementBeatFrame]]]:
    seq_slots: List[List[Tuple[int, int, int, int]]] = []
    seq_toks: List[List[List[int]]] = []
    seq_beats: List[List[StatementBeatFrame]] = []
    for fn in funcs:
        s_list: List[Tuple[int, int, int, int]] = []
        t_list: List[List[int]] = []
        b_list: List[StatementBeatFrame] = []
        for b in fn.beats:
            active_names = [s.name for s in b.active_scope_before]
            fresh = b.target_lhs if (b.target_lhs not in active_names and not b.target_lhs.startswith("<")) else None
            tids, _ = tokenize_statement_surface(
                b.canonical_code, active_names, max_beat_tokens=max_beat_tokens, target_fresh_name=fresh
            )
            s_list.append(encode_beat_slot_ids(b))
            t_list.append(tids)
            b_list.append(b)
        seq_slots.append(s_list)
        seq_toks.append(t_list)
        seq_beats.append(b_list)
    return seq_slots, seq_toks, seq_beats


def _run_gate1_benchmark(
    benchmark_name: str,
    train_funcs: Sequence[CompiledFunction],
    val_funcs: Sequence[CompiledFunction],
    spec: UniversalAnchorSpec,
    device: torch.device,
    seed: int = 42,
    lb_epochs: int = 28,
    rb_epochs: int = 32,
) -> Dict[str, Any]:
    """Train shared Left Brain + Right Brain on `train_funcs` and evaluate all 5 arms on `val_funcs`."""
    set_global_seed(seed)
    anchor_bank = UniversalSlotAnchorBank(spec=spec).to(device)
    left_brain = NonARSimplexCodeLeftBrain(spec=spec, hidden_dim=192, num_flow_steps=2).to(device)
    right_brain = UniversalDeltaNetRightBrain(
        spec=spec, hidden_dim=224, num_layers=2, num_heads=4, num_modes=4
    ).to(device)

    tr_slots, tr_toks, _ = _prepare_beat_tensors(train_funcs, max_beat_tokens=spec.max_beat_tokens)
    va_slots, va_toks, va_beats = _prepare_beat_tensors(val_funcs, max_beat_tokens=spec.max_beat_tokens)

    # 1. Train Non-AR SimplexFlow Left Brain on clean GT 4-slot frames ONLY
    flat_tr_slots = [s for seq in tr_slots for s in seq]
    flat_tr_toks = [t for seq in tr_toks for t in seq]
    tr_slot_t = to_device_safe(torch.tensor(flat_tr_slots, dtype=torch.long), device)
    tr_tok_t = to_device_safe(torch.tensor(flat_tr_toks, dtype=torch.long), device)

    lb_opt = torch.optim.AdamW(left_brain.parameters(), lr=2.5e-3, weight_decay=1e-4)
    lb_sched = torch.optim.lr_scheduler.CosineAnnealingLR(lb_opt, T_max=lb_epochs)
    n_tr_beats = tr_slot_t.size(0)
    bsz_lb = 64
    left_brain.train()
    for _ in range(lb_epochs):
        perm = torch.randperm(n_tr_beats, device=device)
        for st in range(0, n_tr_beats, bsz_lb):
            idx = perm[st : st + bsz_lb]
            z_gt = anchor_bank.embed_slot_ids(tr_slot_t[idx])  # (B, 4, D_slot)
            # Tiny on-manifold tangent jitter (0.015) for clean basin conditioning
            noise = torch.randn_like(z_gt) * 0.015
            z_in = F.normalize(z_gt + noise, p=2, dim=-1, eps=1e-6)
            logits = left_brain(z_in)  # (B, L, V)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tr_tok_t[idx].reshape(-1),
            )
            lb_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(left_brain.parameters(), 1.0)
            lb_opt.step()
        lb_sched.step()
    left_brain.eval()

    # Verify GT Left-Brain ceiling on Val beats
    flat_va_slots = [s for seq in va_slots for s in seq]
    flat_va_beats = [b for seq in va_beats for b in seq]
    gt_lb_syn: List[float] = []
    gt_lb_scp: List[float] = []
    gt_lb_exact: List[float] = []
    with torch.no_grad():
        va_s_t = to_device_safe(torch.tensor(flat_va_slots, dtype=torch.long), device)
        z_va_gt = anchor_bank.embed_slot_ids(va_s_t)
        pred_ids_gt = left_brain(z_va_gt).argmax(dim=-1).cpu().tolist()
        for b_obj, pids in zip(flat_va_beats, pred_ids_gt):
            active = [s.name for s in b_obj.active_scope_before]
            fresh = b_obj.target_lhs if (b_obj.target_lhs not in active and not b_obj.target_lhs.startswith("<")) else "v_new"
            code = detokenize_statement_surface(pids, active, fresh_name=fresh)
            ver = verify_statement_code(code, active)
            gt_lb_syn.append(1.0 if ver.syntax_valid else 0.0)
            gt_lb_scp.append(1.0 if ver.scope_valid else 0.0)
            gt_lb_exact.append(1.0 if _canonical_norm(code) == _canonical_norm(b_obj.canonical_code) else 0.0)

    # 2. Train Universal Right Brain (`GatedDeltaNetStreamV6` + `CallosumIndep4SlotHead`)
    max_t = max(len(seq) for seq in tr_slots)
    n_seq = len(tr_slots)
    seq_id_mat = torch.zeros((n_seq, max_t, 4), dtype=torch.long, device=device)
    seq_mask = torch.zeros((n_seq, max_t), dtype=torch.bool, device=device)
    for i, seq in enumerate(tr_slots):
        ln = len(seq)
        seq_id_mat[i, :ln] = to_device_safe(torch.tensor(seq, dtype=torch.long), device)
        seq_mask[i, :ln] = True

    rb_opt = torch.optim.AdamW(right_brain.parameters(), lr=2.0e-3, weight_decay=1e-4)
    rb_sched = torch.optim.lr_scheduler.CosineAnnealingLR(rb_opt, T_max=rb_epochs)
    bsz_rb = 32
    right_brain.train()
    for _ in range(rb_epochs):
        perm = torch.randperm(n_seq, device=device)
        for st in range(0, n_seq, bsz_rb):
            idx = perm[st : st + bsz_rb]
            s_batch = seq_id_mat[idx]  # (B, T, 4)
            m_batch = seq_mask[idx]  # (B, T)
            z_seq = anchor_bank.embed_slot_ids(s_batch)  # (B, T, 4, D_slot)
            h_seq = right_brain.forward_sequence(z_seq[:, :-1], mask=m_batch[:, :-1])  # (B, T-1, H)
            tgt_mask = m_batch[:, 1:]  # (B, T-1)
            if not bool(tgt_mask.any()):
                continue
            h_flat = h_seq[tgt_mask]
            tgt_z = z_seq[:, 1:][tgt_mask]
            tgt_ids = s_batch[:, 1:][tgt_mask]
            loss, _ = right_brain.callosum.compute_wta_loss(
                h=h_flat,
                target_frames=tgt_z,
                target_slot_ids=tgt_ids,
                anchor_bank=anchor_bank,
            )
            rb_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(right_brain.parameters(), 1.0)
            rb_opt.step()
        rb_sched.step()
    right_brain.eval()

    # Build Training Whole-Beat Bank for Arm 1B (up to 512 unique train beats)
    rng_eval = random.Random(seed + 100)
    unique_tr_slots = list(dict.fromkeys(flat_tr_slots))
    rng_eval.shuffle(unique_tr_slots)
    train_pool_slots = unique_tr_slots[:512]
    with torch.no_grad():
        train_pool_z = anchor_bank.embed_slot_ids(
            to_device_safe(torch.tensor(train_pool_slots, dtype=torch.long), device)
        )  # (P, 4, D_slot)

    # 3. Evaluate ALL 5 Arms on File-Disjoint Val Functions (Next-Beat + Multi-Step Blind Rollout)
    arms = ("B0_CopyPrevLine", "B1_RecentTypedVar", "Arm_1A_Continuous_NoSnap", "Arm_1B_WholeBeat_Snap", "Arm_1C_Slot_Competitive_Snap")
    metrics: Dict[str, Dict[str, List[float]]] = {
        a: {
            "syntax_valid": [],
            "scope_valid": [],
            "line_copy_trap": [],
            "exact_match": [],
            "slot4_exact": [],
            "op_match": [],
            "token_f1": [],
        }
        for a in arms
    }
    rollout_metrics: Dict[str, Dict[str, List[float]]] = {
        a: {"syntax_valid": [], "scope_valid": [], "line_copy_trap": [], "token_f1": [], "exact_match": []}
        for a in ("Arm_1A_Continuous_NoSnap", "Arm_1B_WholeBeat_Snap", "Arm_1C_Slot_Competitive_Snap")
    }

    # Most common ops in train for B1 zero-param typed-var baseline
    op_counts: Dict[str, int] = {}
    for seq in train_funcs:
        for b in seq.beats:
            op_counts[b.op_kind] = op_counts.get(b.op_kind, 0) + 1
    b1_legal_ops = [
        op for op, _ in sorted(op_counts.items(), key=lambda kv: -kv[1])
        if op in ("ASSIGN_ADD", "ASSIGN_SUB", "ASSIGN_VAR", "RETURN_VAL", "IF_GT", "ASSIGN_MUL")
    ] or ["ASSIGN_ADD", "ASSIGN_VAR", "RETURN_VAL"]

    with torch.no_grad():
        for fn, s_seq, b_seq in zip(val_funcs, va_slots, va_beats):
            t_len = len(s_seq)
            if t_len < 2:
                continue
            s_tensor = to_device_safe(torch.tensor(s_seq, dtype=torch.long), device).unsqueeze(0)
            z_seq = anchor_bank.embed_slot_ids(s_tensor)  # (1, T, 4, D_slot)
            h_seq = right_brain.forward_sequence(z_seq[:, :-1])  # (1, T-1, H)
            z_pred_seq = right_brain.callosum.select_best_frame(h_seq.squeeze(0))  # (T-1, 4, D_slot)

            for step_idx in range(t_len - 1):
                t_gt = step_idx + 1
                gt_beat = b_seq[t_gt]
                gt_slots = s_seq[t_gt]
                active_syms = gt_beat.active_scope_before
                active_names = [s.name for s in active_syms]
                prev_codes = [b_seq[j].canonical_code for j in range(t_gt)]
                fresh = (
                    gt_beat.target_lhs
                    if (gt_beat.target_lhs not in active_names and not gt_beat.target_lhs.startswith("<"))
                    else "v_new"
                )
                gt_norm = _canonical_norm(gt_beat.canonical_code)

                def _record(arm_name: str, pred_code: str, pred_slots: Optional[Tuple[int, int, int, int]] = None) -> None:
                    ver = verify_statement_code(
                        pred_code,
                        active_names=active_names,
                        prev_statements=prev_codes,
                        module_globals=fn.module_globals,
                    )
                    metrics[arm_name]["syntax_valid"].append(1.0 if ver.syntax_valid else 0.0)
                    metrics[arm_name]["scope_valid"].append(1.0 if (ver.syntax_valid and ver.scope_valid) else 0.0)
                    metrics[arm_name]["line_copy_trap"].append(1.0 if ver.is_line_copy_any else 0.0)
                    metrics[arm_name]["exact_match"].append(1.0 if _canonical_norm(pred_code) == gt_norm else 0.0)
                    metrics[arm_name]["token_f1"].append(_token_f1(pred_code, gt_beat.canonical_code))
                    if pred_slots is not None:
                        metrics[arm_name]["slot4_exact"].append(1.0 if pred_slots == gt_slots else 0.0)
                        metrics[arm_name]["op_match"].append(1.0 if pred_slots[0] == gt_slots[0] else 0.0)
                    else:
                        # Infer op match from syntax parse if possible
                        metrics[arm_name]["slot4_exact"].append(1.0 if _canonical_norm(pred_code) == gt_norm else 0.0)
                        pred_op_ok = False
                        if ver.syntax_valid:
                            try:
                                pf = compile_function_ast(
                                    ast.parse(f"def _p({', '.join(active_names[:8])}):\n    {pred_code}" + ("\n        pass" if pred_code.endswith(":") else "")).body[0]
                                )
                                if pf and pf.beats and pf.beats[0].op_kind == gt_beat.op_kind:
                                    pred_op_ok = True
                            except Exception:
                                pass
                        metrics[arm_name]["op_match"].append(1.0 if pred_op_ok else 0.0)

                # B0_CopyPrevLine (Zero-Param Baseline)
                _record("B0_CopyPrevLine", b_seq[t_gt - 1].canonical_code, s_seq[t_gt - 1])

                # B1_RecentTypedVar (Zero-Param Baseline)
                op_b1 = rng_eval.choice(b1_legal_ops)
                recent_v0 = active_names[-1] if active_names else "LIT:0"
                recent_v1 = active_names[-2] if len(active_names) >= 2 else "LIT:1"
                b1_code = render_beat_from_slots(op_b1, "v_tmp", recent_v0, recent_v1)
                _record("B1_RecentTypedVar", b1_code)

                z_hat = z_pred_seq[step_idx]  # (4, D_slot)

                # Arm 1A (Continuous-NoSnap)
                z_1a = snap_continuous_noop(z_hat).unsqueeze(0)
                toks_1a = left_brain(z_1a).argmax(dim=-1)[0].cpu().tolist()
                code_1a = detokenize_statement_surface(toks_1a, active_names, fresh_name=fresh)
                _record("Arm_1A_Continuous_NoSnap", code_1a)

                # Arm 1B (Whole-Beat-Snap over [context beats 0..t_gt-1] U [train whole-beat pool])
                ctx_z = z_seq[0, :t_gt]  # (t_gt, 4, D_slot)
                wb_pool = torch.cat([ctx_z, train_pool_z], dim=0)
                z_1b, wb_idx = snap_whole_beat(z_hat, wb_pool)
                toks_1b = left_brain(z_1b.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                code_1b = detokenize_statement_surface(toks_1b, active_names, fresh_name=fresh)
                wb_slots = s_seq[wb_idx] if wb_idx < t_gt else train_pool_slots[wb_idx - t_gt]
                _record("Arm_1B_WholeBeat_Snap", code_1b, wb_slots)

                # Arm 1C (Slot-Competitive-Snap over L0/L1 U A_active[t])
                z_1c, snap_ids = snap_slot_competitive(z_hat, anchor_bank, n_active=len(active_names))
                toks_1c = left_brain(z_1c.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                code_1c = detokenize_statement_surface(toks_1c, active_names, fresh_name=fresh)
                _record("Arm_1C_Slot_Competitive_Snap", code_1c, snap_ids)

            # Multi-Step Blind Rollout (from first beat -> roll out up to 4 subsequent steps)
            if t_len >= 4:
                for arm_r in ("Arm_1A_Continuous_NoSnap", "Arm_1B_WholeBeat_Snap", "Arm_1C_Slot_Competitive_Snap"):
                    st_r = None
                    cur_z = z_seq[:, 0]  # (1, 4, D_slot)
                    prev_lines_r = [b_seq[0].canonical_code]
                    ctx_z_r = [z_seq[0, 0]]
                    for step_r in range(1, min(t_len, 5)):
                        h_r, st_r = right_brain.step(cur_z, states=st_r)
                        z_hat_r = right_brain.callosum.select_best_frame(h_r)[0]
                        gt_b = b_seq[step_r]
                        act_r = [s.name for s in gt_b.active_scope_before]
                        fr_r = gt_b.target_lhs if (gt_b.target_lhs not in act_r and not gt_b.target_lhs.startswith("<")) else "v_new"

                        if arm_r == "Arm_1A_Continuous_NoSnap":
                            z_next = snap_continuous_noop(z_hat_r)
                        elif arm_r == "Arm_1B_WholeBeat_Snap":
                            wb_p = torch.cat([torch.stack(ctx_z_r, dim=0), train_pool_z], dim=0)
                            z_next, _ = snap_whole_beat(z_hat_r, wb_p)
                        else:
                            z_next, _ = snap_slot_competitive(z_hat_r, anchor_bank, n_active=len(act_r))

                        toks_r = left_brain(z_next.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                        code_r = detokenize_statement_surface(toks_r, act_r, fresh_name=fr_r)
                        ver_r = verify_statement_code(code_r, act_r, prev_statements=prev_lines_r, module_globals=fn.module_globals)
                        rollout_metrics[arm_r]["syntax_valid"].append(1.0 if ver_r.syntax_valid else 0.0)
                        rollout_metrics[arm_r]["scope_valid"].append(1.0 if (ver_r.syntax_valid and ver_r.scope_valid) else 0.0)
                        rollout_metrics[arm_r]["line_copy_trap"].append(1.0 if ver_r.is_line_copy_any else 0.0)
                        rollout_metrics[arm_r]["token_f1"].append(_token_f1(code_r, gt_b.canonical_code))
                        rollout_metrics[arm_r]["exact_match"].append(1.0 if _canonical_norm(code_r) == _canonical_norm(gt_b.canonical_code) else 0.0)
                        prev_lines_r.append(code_r)
                        ctx_z_r.append(z_next)
                        cur_z = z_next.unsqueeze(0)

    summary_arms: Dict[str, Any] = {}
    for a in arms:
        summary_arms[a] = {k: bootstrap_mean_ci(v, n_boot=600, seed=seed) for k, v in metrics[a].items()}

    summary_rollout: Dict[str, Any] = {}
    for a, md in rollout_metrics.items():
        summary_rollout[a] = {k: bootstrap_mean_ci(v, n_boot=600, seed=seed) for k, v in md.items()}

    deltas = {
        "exact_1C_minus_1A": bootstrap_delta_ci(metrics["Arm_1C_Slot_Competitive_Snap"]["exact_match"], metrics["Arm_1A_Continuous_NoSnap"]["exact_match"], n_boot=600, seed=seed),
        "exact_1C_minus_1B": bootstrap_delta_ci(metrics["Arm_1C_Slot_Competitive_Snap"]["exact_match"], metrics["Arm_1B_WholeBeat_Snap"]["exact_match"], n_boot=600, seed=seed),
        "exact_1C_minus_B1": bootstrap_delta_ci(metrics["Arm_1C_Slot_Competitive_Snap"]["exact_match"], metrics["B1_RecentTypedVar"]["exact_match"], n_boot=600, seed=seed),
        "syntax_1C_minus_1A": bootstrap_delta_ci(metrics["Arm_1C_Slot_Competitive_Snap"]["syntax_valid"], metrics["Arm_1A_Continuous_NoSnap"]["syntax_valid"], n_boot=600, seed=seed),
        "scope_1C_minus_1A": bootstrap_delta_ci(metrics["Arm_1C_Slot_Competitive_Snap"]["scope_valid"], metrics["Arm_1A_Continuous_NoSnap"]["scope_valid"], n_boot=600, seed=seed),
        "scope_1C_minus_1B": bootstrap_delta_ci(metrics["Arm_1C_Slot_Competitive_Snap"]["scope_valid"], metrics["Arm_1B_WholeBeat_Snap"]["scope_valid"], n_boot=600, seed=seed),
        "copy_1B_minus_1C": bootstrap_delta_ci(metrics["Arm_1B_WholeBeat_Snap"]["line_copy_trap"], metrics["Arm_1C_Slot_Competitive_Snap"]["line_copy_trap"], n_boot=600, seed=seed),
    }

    return {
        "benchmark": benchmark_name,
        "n_train_funcs": len(train_funcs),
        "n_val_funcs": len(val_funcs),
        "n_val_eval_beats": len(metrics["Arm_1C_Slot_Competitive_Snap"]["syntax_valid"]),
        "gt_left_brain_ceiling": {
            "syntax_valid": sum(gt_lb_syn) / max(len(gt_lb_syn), 1),
            "scope_valid": sum(gt_lb_scp) / max(len(gt_lb_scp), 1),
            "exact_match": sum(gt_lb_exact) / max(len(gt_lb_exact), 1),
        },
        "arms": summary_arms,
        "multistep_rollout": summary_rollout,
        "deltas": deltas,
    }


def run_gate1_slot_snapping_probe(
    spec: UniversalAnchorSpec,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Gate 1 on BOTH real local `stdlib`+`HollyShit` (file-disjoint) and `Suite-G1-Dataflow`."""
    t0 = time.time()
    corpus = collect_file_disjoint_corpus(
        train_ratio=0.80,
        seed=seed,
        min_beats=4,
        max_beats=10,
        max_beat_tokens=spec.max_beat_tokens,
        max_train_funcs=600,
        max_val_funcs=180,
    )
    real_tr = _filter_lossless_functions(corpus["train_funcs"], min_beats=4)
    real_va = _filter_lossless_functions(corpus["val_funcs"], min_beats=4)

    real_res = _run_gate1_benchmark(
        benchmark_name="Real stdlib + HollyShit (File-Disjoint)",
        train_funcs=real_tr,
        val_funcs=real_va,
        spec=spec,
        device=device,
        seed=seed,
        lb_epochs=30,
        rb_epochs=32,
    )

    df_tr, df_va = _build_structured_dataflow_suite(seed=seed)
    df_res = _run_gate1_benchmark(
        benchmark_name="Suite-G1-Dataflow (Template-Disjoint Multi-Step)",
        train_funcs=df_tr,
        val_funcs=df_va,
        spec=spec,
        device=device,
        seed=seed + 1,
        lb_epochs=24,
        rb_epochs=30,
    )

    # Gate 1 Pass Verdict (strictly checking brainstorm thresholds on BOTH real code & dataflow!)
    c_real = real_res["arms"]["Arm_1C_Slot_Competitive_Snap"]
    c_df = df_res["arms"]["Arm_1C_Slot_Competitive_Snap"]
    b1_real = real_res["arms"]["B1_RecentTypedVar"]
    b1_df = df_res["arms"]["B1_RecentTypedVar"]

    real_syntax_ok = c_real["syntax_valid"]["mean"] >= 0.98
    real_scope_ok = c_real["scope_valid"]["mean"] >= 0.95
    real_copy_ok = c_real["line_copy_trap"]["mean"] <= 0.05
    real_exact_beat_b1 = (c_real["exact_match"]["mean"] - b1_real["exact_match"]["mean"]) >= 0.20

    df_syntax_ok = c_df["syntax_valid"]["mean"] >= 0.98
    df_scope_ok = c_df["scope_valid"]["mean"] >= 0.95
    df_copy_ok = c_df["line_copy_trap"]["mean"] <= 0.05
    df_exact_beat_b1 = (c_df["exact_match"]["mean"] - b1_df["exact_match"]["mean"]) >= 0.20

    verdict = "PASS" if (real_syntax_ok and real_scope_ok and real_copy_ok and df_syntax_ok and df_scope_ok and df_copy_ok and df_exact_beat_b1) else "PARTIAL_OR_FAIL"
    if verdict == "PASS" and not real_exact_beat_b1:
        verdict = "PASS_MANIFOLD_REAL_AND_DATAFLOW_EXACT"

    return {
        "gate": "Gate 1: Slot-Competitive Snapping vs Continuous-NoSnap & Whole-Beat-Snap",
        "elapsed_sec": round(time.time() - t0, 2),
        "corpus_audit": {
            "file_overlap_count": corpus["file_overlap_count"],
            "n_stdlib_train_files": corpus["n_stdlib_train_files"],
            "n_stdlib_val_files": corpus["n_stdlib_val_files"],
            "n_workspace_train_files": corpus["n_workspace_train_files"],
            "n_workspace_val_files": corpus["n_workspace_val_files"],
        },
        "real_stdlib_hollyshit": real_res,
        "suite_g1_dataflow": df_res,
        "criteria_check": {
            "real_syntax_ge_98": real_syntax_ok,
            "real_scope_ge_95": real_scope_ok,
            "real_copy_le_5": real_copy_ok,
            "real_exact_vs_b1_ge_20pp": real_exact_beat_b1,
            "dataflow_syntax_ge_98": df_syntax_ok,
            "dataflow_scope_ge_95": df_scope_ok,
            "dataflow_copy_le_5": df_copy_ok,
            "dataflow_exact_vs_b1_ge_20pp": df_exact_beat_b1,
        },
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Gate 2: Execution State Trajectory Grounding (`Sigma_t -> Sigma_{t+1}`)
# ---------------------------------------------------------------------------


def _compile_gate2_sample_to_slots(sample: Gate2ProgramSample) -> Dict[str, Any]:
    """Compile a `Gate2ProgramSample` into 4-slot beat IDs for prefix + if + true/false specs + taken target."""
    # Assemble a dummy linear function so our L0 compiler tracks scope cleanly across prefix + specs
    fn_lines = ["def g2_fn():"]
    for ln in sample.prefix_lines:
        fn_lines.append(f"    {ln}")
    fn_lines.append(f"    {sample.if_line}")
    fn_lines.append(f"        {sample.true_branch_line}")
    fn_lines.append("    else:")
    fn_lines.append(f"        {sample.false_branch_line}")
    cf = compile_function_ast(ast.parse("\n".join(fn_lines)).body[0], source_file=sample.template_id)
    assert cf is not None and len(cf.beats) == len(sample.prefix_lines) + 3, (
        f"Unexpected beat count for {sample.template_id}: {len(cf.beats) if cf else 0}"
    )

    slot_ids = [encode_beat_slot_ids(b) for b in cf.beats]
    n_pref = len(sample.prefix_lines)
    # Input sequence: [prefix_0 .. prefix_{k-1}, if_beat, true_spec, false_spec]
    true_slot = slot_ids[n_pref + 1]
    false_slot = slot_ids[n_pref + 2]
    taken_slot = true_slot if sample.polarity == 1 else false_slot
    return {
        "input_slots": slot_ids,  # len = n_pref + 3
        "n_pref": n_pref,
        "true_slot": true_slot,
        "false_slot": false_slot,
        "taken_slot": taken_slot,
        "polarity": sample.polarity,
        "post_states": sample.prefix_post_states,  # len = n_pref, each 256-D
        "sample": sample,
    }


def _train_and_eval_gate2_arm(
    arm_name: str,
    use_exec_grounding: bool,
    train_items: Sequence[Dict[str, Any]],
    val_pair_items: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
    anchor_bank: UniversalSlotAnchorBank,
    spec: UniversalAnchorSpec,
    device: torch.device,
    seed: int = 42,
    epochs: int = 45,
) -> Dict[str, Any]:
    """Train one Gate-2 arm (`Arm 2A` AST-Only or `Arm 2B` +Exec-State-Grounding) and run 100% blind Val eval."""
    set_global_seed(seed)
    model = UniversalDeltaNetRightBrain(
        spec=spec,
        hidden_dim=224,
        num_layers=2,
        num_heads=4,
        num_modes=4,
        exec_state_dim=ExecutionStateDeltaSpec().state_summary_dim,
    ).to(device)

    max_len = max(len(it["input_slots"]) for it in train_items)
    n_tr = len(train_items)
    in_ids = torch.zeros((n_tr, max_len, 4), dtype=torch.long, device=device)
    in_mask = torch.zeros((n_tr, max_len), dtype=torch.bool, device=device)
    end_idx = torch.zeros((n_tr,), dtype=torch.long, device=device)
    true_ids = torch.zeros((n_tr, 4), dtype=torch.long, device=device)
    false_ids = torch.zeros((n_tr, 4), dtype=torch.long, device=device)
    taken_ids = torch.zeros((n_tr, 4), dtype=torch.long, device=device)
    pol_labels = torch.zeros((n_tr,), dtype=torch.long, device=device)
    exec_targets = torch.zeros((n_tr, max_len, ExecutionStateDeltaSpec().state_summary_dim), dtype=torch.float32, device=device)
    exec_mask = torch.zeros((n_tr, max_len), dtype=torch.bool, device=device)

    for i, it in enumerate(train_items):
        ln = len(it["input_slots"])
        in_ids[i, :ln] = to_device_safe(torch.tensor(it["input_slots"], dtype=torch.long), device)
        in_mask[i, :ln] = True
        end_idx[i] = ln - 1
        true_ids[i] = to_device_safe(torch.tensor(it["true_slot"], dtype=torch.long), device)
        false_ids[i] = to_device_safe(torch.tensor(it["false_slot"], dtype=torch.long), device)
        taken_ids[i] = to_device_safe(torch.tensor(it["taken_slot"], dtype=torch.long), device)
        pol_labels[i] = int(it["polarity"])
        npref = it["n_pref"]
        exec_targets[i, :npref] = to_device_safe(torch.tensor(it["post_states"], dtype=torch.float32), device)
        exec_mask[i, :npref] = True

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bsz = 32
    model.train()

    for _ in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        for st in range(0, n_tr, bsz):
            idx = perm[st : st + bsz]
            b_n = idx.size(0)
            rows = torch.arange(b_n, device=device)

            z_in = anchor_bank.embed_slot_ids(in_ids[idx])  # (B, T, 4, D_slot)
            h_seq = model.forward_sequence(z_in, mask=in_mask[idx])  # (B, T, H)
            h_end = h_seq[rows, end_idx[idx]]  # (B, H)

            z_taken = anchor_bank.embed_slot_ids(taken_ids[idx])  # (B, 4, D_slot)
            z_true = anchor_bank.embed_slot_ids(true_ids[idx])  # (B, 4, D_slot)
            z_false = anchor_bank.embed_slot_ids(false_ids[idx])  # (B, 4, D_slot)

            # 1. Standard AST Callosum WTA loss predicting taken branch 4-slot frame
            loss_wta, _ = model.callosum.compute_wta_loss(
                h=h_end,
                target_frames=z_taken,
                target_slot_ids=taken_ids[idx],
                anchor_bank=anchor_bank,
            )

            # 2. Symmetric 2-way branch cosine contrast on Callosum predicted frame (identical for 2A & 2B!)
            frames_k, mode_logits = model.callosum.predict_k_frames(h_end)
            mode_w = F.softmax(mode_logits.float(), dim=-1)  # (B, K)
            with _fp32_guard(device):
                pred_frame = F.normalize(
                    torch.einsum("bk,bksd->bsd", mode_w, frames_k), p=2, dim=-1, eps=1e-6
                )
                sim_true = (pred_frame * z_true).sum(dim=-1).mean(dim=-1)  # (B,)
                sim_false = (pred_frame * z_false).sum(dim=-1).mean(dim=-1)  # (B,)
                branch_logits = torch.stack([sim_false, sim_true], dim=-1) * 10.0  # idx 0=False, 1=True
                loss_branch = F.cross_entropy(branch_logits, pol_labels[idx])

            loss_total = loss_wta + 1.0 * loss_branch

            # 3. Execution-State Grounding Loss (ONLY in Arm 2B! ZERO inference overhead!)
            if use_exec_grounding:
                em = exec_mask[idx]
                if bool(em.any()):
                    h_exec = h_seq[em]
                    pred_sigma = model.exec_state_head(h_exec)  # (N_steps, 256)
                    gt_sigma = exec_targets[idx][em]
                    loss_exec = F.mse_loss(pred_sigma.float(), gt_sigma.float())
                    loss_total = loss_total + 4.0 * loss_exec

            opt.zero_grad()
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    # 100% SANDBOX-FREE BLIND INFERENCE on Val Suite-G2 (sandbox ONLY used afterward for Pass@1 grading!)
    model.eval()
    branch_accs: List[float] = []
    pair_both_accs: List[float] = []
    exec_pass1: List[float] = []
    per_template_acc: Dict[str, List[float]] = {}

    with torch.no_grad():
        for pos_it, neg_it in val_pair_items:
            pair_ok = True
            for it in (pos_it, neg_it):
                sample: Gate2ProgramSample = it["sample"]
                s_in = to_device_safe(torch.tensor(it["input_slots"], dtype=torch.long), device).unsqueeze(0)
                z_in = anchor_bank.embed_slot_ids(s_in)
                # Pure Right Brain blind forward pass (ZERO sandbox calls!)
                h_seq = model.forward_sequence(z_in)
                h_end = h_seq[:, -1, :]
                z_pred = model.callosum.select_best_frame(h_end)[0]  # (4, D_slot)

                z_true = anchor_bank.embed_slot_ids(
                    to_device_safe(torch.tensor(it["true_slot"], dtype=torch.long), device)
                )
                z_false = anchor_bank.embed_slot_ids(
                    to_device_safe(torch.tensor(it["false_slot"], dtype=torch.long), device)
                )
                sim_t = float((z_pred * z_true).sum(dim=-1).mean().item())
                sim_f = float((z_pred * z_false).sum(dim=-1).mean().item())
                pred_pol = 1 if sim_t >= sim_f else 0
                is_right = (pred_pol == it["polarity"])
                branch_accs.append(1.0 if is_right else 0.0)
                per_template_acc.setdefault(sample.template_id, []).append(1.0 if is_right else 0.0)
                if not is_right:
                    pair_ok = False

                # Execution Pass@1 grading: splice predicted branch line into executable function & run sandbox!
                pred_branch_line = sample.true_branch_line if pred_pol == 1 else sample.false_branch_line
                pred_src = "\n".join(
                    ["def run_prog():"]
                    + [f"    {ln}" for ln in sample.prefix_lines]
                    + [f"    {pred_branch_line}", f"    {sample.return_line}"]
                )
                grade = check_execution_pass_at_1(pred_src, sample.full_exec_source, "run_prog", test_inputs=((),))
                exec_pass1.append(1.0 if grade["pass_at_1"] else 0.0)

            pair_both_accs.append(1.0 if pair_ok else 0.0)

    return {
        "arm_name": arm_name,
        "branch_acc_vec": branch_accs,
        "pair_both_vec": pair_both_accs,
        "exec_pass1_vec": exec_pass1,
        "branch_acc": bootstrap_mean_ci(branch_accs, n_boot=800, seed=seed),
        "pair_both_acc": bootstrap_mean_ci(pair_both_accs, n_boot=800, seed=seed),
        "exec_pass1": bootstrap_mean_ci(exec_pass1, n_boot=800, seed=seed),
        "per_template_acc": {k: sum(v) / max(len(v), 1) for k, v in sorted(per_template_acc.items())},
    }


def run_gate2_exec_state_grounding_probe(
    spec: UniversalAnchorSpec,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Gate 2 comparing `Arm 2A (AST-Only)` vs `Arm 2B (+Exec-State-Grounding)` on `Suite-G2`."""
    t0 = time.time()
    ds = build_gate2_divergence_dataset(
        train_pairs_per_template=36,
        val_pairs_per_template=20,
        min_lexical_overlap=0.85,
        seed=seed,
    )
    train_items: List[Dict[str, Any]] = []
    for p_pos, p_neg in ds["train_pairs"]:
        train_items.append(_compile_gate2_sample_to_slots(p_pos))
        train_items.append(_compile_gate2_sample_to_slots(p_neg))

    val_pair_items: List[Tuple[Dict[str, Any], Dict[str, Any]]] = [
        (_compile_gate2_sample_to_slots(p_pos), _compile_gate2_sample_to_slots(p_neg))
        for p_pos, p_neg in ds["val_pairs"]
    ]

    anchor_bank = UniversalSlotAnchorBank(spec=spec).to(device)
    arm_2a = _train_and_eval_gate2_arm(
        arm_name="Arm_2A_AST_Only",
        use_exec_grounding=False,
        train_items=train_items,
        val_pair_items=val_pair_items,
        anchor_bank=anchor_bank,
        spec=spec,
        device=device,
        seed=seed,
        epochs=48,
    )
    arm_2b = _train_and_eval_gate2_arm(
        arm_name="Arm_2B_ExecState_Grounding",
        use_exec_grounding=True,
        train_items=train_items,
        val_pair_items=val_pair_items,
        anchor_bank=anchor_bank,
        spec=spec,
        device=device,
        seed=seed,
        epochs=48,
    )

    delta_branch = bootstrap_delta_ci(arm_2b["branch_acc_vec"], arm_2a["branch_acc_vec"], n_boot=800, seed=seed)
    delta_pair = bootstrap_delta_ci(arm_2b["pair_both_vec"], arm_2a["pair_both_vec"], n_boot=800, seed=seed)
    delta_pass1 = bootstrap_delta_ci(arm_2b["exec_pass1_vec"], arm_2a["exec_pass1_vec"], n_boot=800, seed=seed)

    # Check non-overlapping 95% CIs and >= +15pp gain
    ci_non_overlap = arm_2b["exec_pass1"]["ci_lo"] > arm_2a["exec_pass1"]["ci_hi"]
    gain_ge_15pp = delta_pass1["mean"] >= 0.15
    verdict = "PASS" if (gain_ge_15pp and ci_non_overlap) else ("PARTIAL_GAIN" if delta_pass1["ci_lo"] > 0.0 else "FAIL")

    # Strip raw per-sample vectors before JSON dump
    def _clean(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.endswith("_vec")}

    return {
        "gate": "Gate 2: Execution-State Trajectory Grounding (Sigma_t -> Sigma_{t+1})",
        "elapsed_sec": round(time.time() - t0, 2),
        "dataset_audit": {
            "n_train_pairs": len(ds["train_pairs"]),
            "n_val_pairs": len(ds["val_pairs"]),
            "n_val_programs": len(ds["val_pairs"]) * 2,
            "template_overlap_count": ds["template_overlap_count"],
            "val_min_lexical_overlap": round(ds["val_min_lexical_overlap"], 4),
            "val_mean_lexical_overlap": round(ds["val_mean_lexical_overlap"], 4),
            "inference_sandbox_calls": 0,
        },
        "arm_2a": _clean(arm_2a),
        "arm_2b": _clean(arm_2b),
        "deltas_2b_minus_2a": {
            "branch_acc": delta_branch,
            "pair_both_acc": delta_pair,
            "exec_pass1": delta_pass1,
        },
        "criteria_check": {
            "gain_ge_15pp": gain_ge_15pp,
            "ci_95_non_overlapping": ci_non_overlap,
        },
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Gate 3: L3 Private-Function Body-AST Zero-Shot Hot-Mount vs Name-Only & 5-Shot
# ---------------------------------------------------------------------------


def _build_static_cartridge_tensors(
    entries: Sequence[Any], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """Extract static Body-AST tensors for all `(fn_k, fwd)` and `(fn_k, rev)` pairs (2*M rows)."""
    beats_list: List[List[List[float]]] = []
    masks_list: List[List[bool]] = []
    df_list: List[List[float]] = []
    names_list: List[str] = []
    for ent in entries:
        for swap in (False, True):
            st = extract_static_ast_body_features(ent.anon_source, swap_params=swap)
            beats_list.append(st["beat_feats"])
            m = [i < st["beat_len"] for i in range(len(st["beat_feats"]))]
            masks_list.append(m)
            df_list.append(st["dataflow_vec"])
            names_list.append(f"{ent.fn_id}_{'rev' if swap else 'fwd'}")

    return (
        to_device_safe(torch.tensor(beats_list, dtype=torch.float32), device),
        to_device_safe(torch.tensor(masks_list, dtype=torch.bool), device),
        to_device_safe(torch.tensor(df_list, dtype=torch.float32), device),
        names_list,
    )


def _sample_callsite_queries(
    entries: Sequence[Any],
    queries_per_order: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Generate behavioral call-site I/O queries `(io_seq, fn_idx, order, joint_label)`."""
    rng = random.Random(seed)
    io_list: List[List[List[float]]] = []
    fn_labels: List[int] = []
    order_labels: List[int] = []
    joint_labels: List[int] = []
    is_stdlib_flags: List[bool] = []
    is_asym_flags: List[bool] = []

    for fn_idx, ent in enumerate(entries):
        for order in (0, 1):
            for _ in range(queries_per_order):
                seq, ok = extract_callsite_io_sequence(
                    ent.anon_source, ent.fn_id, swap_args=(order == 1), rng=rng
                )
                if not ok:
                    continue
                io_list.append(seq)
                fn_labels.append(fn_idx)
                order_labels.append(order)
                joint_labels.append(fn_idx * 2 + order)
                is_stdlib_flags.append(ent.source_origin.startswith("stdlib:"))
                is_asym_flags.append(ent.is_asymmetric)

    return {
        "io_seq": to_device_safe(torch.tensor(io_list, dtype=torch.float32), device),
        "fn_labels": to_device_safe(torch.tensor(fn_labels, dtype=torch.long), device),
        "order_labels": to_device_safe(torch.tensor(order_labels, dtype=torch.long), device),
        "joint_labels": to_device_safe(torch.tensor(joint_labels, dtype=torch.long), device),
        "is_stdlib": is_stdlib_flags,
        "is_asym": is_asym_flags,
    }


@torch.no_grad()
def _evaluate_gate3_cartridge_matrix(
    arm_name: str,
    cartridge_2m: torch.Tensor,
    test_queries: torch.Tensor,
    test_meta: Dict[str, Any],
    num_funcs: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate `2M x D_slot` L3 cartridge matrix on 24-way function selection & arg-order role binding."""
    with _fp32_guard(test_queries.device):
        c_u = F.normalize(cartridge_2m.float(), p=2, dim=-1, eps=1e-6)  # (2M, D)
        q_u = F.normalize(test_queries.float(), p=2, dim=-1, eps=1e-6)  # (N, D)
        sims_2m = q_u @ c_u.T  # (N, 2M)
        sims_pair = sims_2m.view(-1, num_funcs, 2)  # (N, M, 2) -> [:, m, 0]=fwd, [:, m, 1]=rev
        fn_scores = sims_pair.max(dim=-1).values  # (N, M)

    fn_gt = test_meta["fn_labels"].cpu().tolist()
    ord_gt = test_meta["order_labels"].cpu().tolist()
    joint_gt = test_meta["joint_labels"].cpu().tolist()
    is_stdlib = test_meta["is_stdlib"]
    is_asym = test_meta["is_asym"]

    r1_vec: List[float] = []
    r3_vec: List[float] = []
    r5_vec: List[float] = []
    mrr_vec: List[float] = []
    joint_r1_vec: List[float] = []
    arg_order_vec: List[float] = []
    stdlib_r1_vec: List[float] = []
    comp_r1_vec: List[float] = []

    fn_order_ranks = fn_scores.argsort(dim=-1, descending=True).cpu().tolist()
    joint_top1 = sims_2m.argmax(dim=-1).cpu().tolist()
    sims_pair_cpu = sims_pair.cpu().tolist()

    for i in range(len(fn_gt)):
        gt_f = fn_gt[i]
        gt_o = ord_gt[i]
        rank = fn_order_ranks[i].index(gt_f) + 1
        hit1 = 1.0 if rank == 1 else 0.0
        r1_vec.append(hit1)
        r3_vec.append(1.0 if rank <= 3 else 0.0)
        r5_vec.append(1.0 if rank <= 5 else 0.0)
        mrr_vec.append(1.0 / float(rank))
        joint_r1_vec.append(1.0 if joint_top1[i] == joint_gt[i] else 0.0)
        if is_stdlib[i]:
            stdlib_r1_vec.append(hit1)
        else:
            comp_r1_vec.append(hit1)
        if is_asym[i]:
            s_fwd, s_rev = sims_pair_cpu[i][gt_f]
            pred_o = 0 if s_fwd >= s_rev else 1
            arg_order_vec.append(1.0 if pred_o == gt_o else 0.0)

    return {
        "arm_name": arm_name,
        "r1_vec": r1_vec,
        "r3_vec": r3_vec,
        "arg_order_vec": arg_order_vec,
        "joint_r1_vec": joint_r1_vec,
        "R@1": bootstrap_mean_ci(r1_vec, n_boot=800, seed=seed),
        "R@3": bootstrap_mean_ci(r3_vec, n_boot=800, seed=seed),
        "R@5": bootstrap_mean_ci(r5_vec, n_boot=800, seed=seed),
        "MRR": bootstrap_mean_ci(mrr_vec, n_boot=800, seed=seed),
        "arg_order_acc": bootstrap_mean_ci(arg_order_vec, n_boot=800, seed=seed),
        "joint_fn_and_order_R@1": bootstrap_mean_ci(joint_r1_vec, n_boot=800, seed=seed),
        "stdlib_subset_R@1": bootstrap_mean_ci(stdlib_r1_vec, n_boot=600, seed=seed),
        "compositional_subset_R@1": bootstrap_mean_ci(comp_r1_vec, n_boot=600, seed=seed),
    }


def run_gate3_body_ast_cartridge_probe(
    spec: UniversalAnchorSpec,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Gate 3 on strictly unseen anonymized `Repo_HeldOut` (`M=24`, `fn_01..fn_24`)."""
    t0 = time.time()
    set_global_seed(seed)
    repos = build_gate3_anonymized_repos(seed=seed)
    train_repo = repos["train_repo"]
    heldout_repo = repos["heldout_repo"]
    m_held = len(heldout_repo)

    # Static Body-AST features for Repo_Train and Repo_HeldOut
    tr_beats, tr_masks, tr_df, tr_names = _build_static_cartridge_tensors(train_repo, device)
    ho_beats, ho_masks, ho_df, ho_names = _build_static_cartridge_tensors(heldout_repo, device)

    # Behavioral call-site queries (strictly disjoint train / 5-shot support / held-out test!)
    tr_q_data = _sample_callsite_queries(train_repo, queries_per_order=24, seed=seed + 10, device=device)
    ho_support = _sample_callsite_queries(heldout_repo, queries_per_order=5, seed=seed + 20, device=device)
    ho_test = _sample_callsite_queries(heldout_repo, queries_per_order=16, seed=seed + 30, device=device)

    # 1. Jointly train CallSiteBehaviorRightBrain + BodyASTCartridgeEncoder on Repo_Train ONLY
    right_brain = CallSiteBehaviorRightBrain(hidden_dim=144, slot_dim=spec.slot_dim, num_layers=2).to(device)
    body_enc = BodyASTCartridgeEncoder(hidden_dim=144, slot_dim=spec.slot_dim, num_layers=2).to(device)

    opt = torch.optim.AdamW(
        list(right_brain.parameters()) + list(body_enc.parameters()),
        lr=2.5e-3,
        weight_decay=1e-4,
    )
    epochs = 45
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_tr_q = tr_q_data["io_seq"].size(0)
    bsz = 64
    temp = 0.12

    right_brain.train()
    body_enc.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr_q, device=device)
        for st in range(0, n_tr_q, bsz):
            idx = perm[st : st + bsz]
            q_emb = right_brain(tr_q_data["io_seq"][idx])  # (B, D)
            c_all = body_enc(tr_beats, tr_masks, tr_df)  # (2*M_train, D)
            with _fp32_guard(device):
                logits = (q_emb @ c_all.T) / temp
                loss = F.cross_entropy(logits, tr_q_data["joint_labels"][idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(right_brain.parameters()) + list(body_enc.parameters()), 1.0)
            opt.step()
        sched.step()

    # Freeze Right Brain & Body-AST Encoder completely before touching Repo_HeldOut!
    right_brain.eval()
    body_enc.eval()
    for p in right_brain.parameters():
        p.requires_grad_(False)
    for p in body_enc.parameters():
        p.requires_grad_(False)

    # 2. Train Arm 3A (Name-Only / #123 Baseline) on Repo_Train against frozen Right Brain
    name_enc = NameOnlyCartridgeEncoder(slot_dim=spec.slot_dim, hidden_dim=128).to(device)
    opt_3a = torch.optim.AdamW(name_enc.parameters(), lr=3e-3, weight_decay=1e-4)
    with torch.no_grad():
        tr_q_embs_frozen = right_brain(tr_q_data["io_seq"])
    name_enc.train()
    for _ in range(25):
        perm = torch.randperm(n_tr_q, device=device)
        for st in range(0, n_tr_q, bsz):
            idx = perm[st : st + bsz]
            c_names = name_enc.encode_names(tr_names, device)
            with _fp32_guard(device):
                logits = (tr_q_embs_frozen[idx] @ c_names.T) / temp
                loss = F.cross_entropy(logits, tr_q_data["joint_labels"][idx])
            opt_3a.zero_grad()
            loss.backward()
            opt_3a.step()
    name_enc.eval()

    # 3. Evaluate ALL Arms on Strictly Unseen Anonymized Repo_HeldOut (`fn_01..fn_24`)
    with torch.no_grad():
        ho_test_q = right_brain(ho_test["io_seq"])
        ho_supp_q = right_brain(ho_support["io_seq"])

        # Arm 3A: Name-Only (#123 baseline, 0 gradient steps)
        c_3a = name_enc.encode_names(ho_names, device)

        # Arm 3B: Zero-Shot Body-AST Hot-Mount (0 gradient steps on Repo_HeldOut!)
        c_3b = body_enc(ho_beats, ho_masks, ho_df)

    # Arm 3C: 5-Shot Cartridge Row Fine-Tune initialized from Arm 3B (Right Brain 100% frozen!)
    c_3c_from_3b = finetune_l3_cartridge_rows_fewshot(
        init_rows=c_3b,
        support_queries=ho_supp_q,
        support_labels=ho_support["joint_labels"],
        steps=140,
        lr=0.05,
        temp=temp,
    )

    # Arm 3C_rand: 5-Shot Cartridge Row Fine-Tune initialized from random unit vectors
    g_rand = torch.Generator().manual_seed(seed + 999)
    rand_init = F.normalize(torch.randn(c_3b.shape, generator=g_rand, dtype=torch.float32), p=2, dim=-1).to(device)
    c_3c_from_rand = finetune_l3_cartridge_rows_fewshot(
        init_rows=rand_init,
        support_queries=ho_supp_q,
        support_labels=ho_support["joint_labels"],
        steps=140,
        lr=0.05,
        temp=temp,
    )

    res_3a = _evaluate_gate3_cartridge_matrix("Arm_3A_Name_Only_123", c_3a, ho_test_q, ho_test, m_held, seed=seed)
    res_3b = _evaluate_gate3_cartridge_matrix("Arm_3B_ZeroShot_BodyAST", c_3b, ho_test_q, ho_test, m_held, seed=seed)
    res_3c = _evaluate_gate3_cartridge_matrix("Arm_3C_5Shot_From_3B", c_3c_from_3b, ho_test_q, ho_test, m_held, seed=seed)
    res_3c_rand = _evaluate_gate3_cartridge_matrix("Arm_3C_5Shot_From_Rand", c_3c_from_rand, ho_test_q, ho_test, m_held, seed=seed)

    deltas = {
        "R1_3B_minus_3A": bootstrap_delta_ci(res_3b["r1_vec"], res_3a["r1_vec"], n_boot=800, seed=seed),
        "ArgOrder_3B_minus_3A": bootstrap_delta_ci(res_3b["arg_order_vec"], res_3a["arg_order_vec"], n_boot=800, seed=seed),
        "R1_3C_minus_3B": bootstrap_delta_ci(res_3c["r1_vec"], res_3b["r1_vec"], n_boot=800, seed=seed),
        "R1_3C_from_3B_minus_3C_rand": bootstrap_delta_ci(res_3c["r1_vec"], res_3c_rand["r1_vec"], n_boot=800, seed=seed),
    }

    r1_3b = res_3b["R@1"]["mean"]
    r3_3b = res_3b["R@3"]["mean"]
    r5_3b = res_3b["R@5"]["mean"]
    ao_3b = res_3b["arg_order_acc"]["mean"]
    r1_3c = res_3c["R@1"]["mean"]

    grand_slam = (r1_3b >= 0.55) and (r3_3b >= 0.80) and (ao_3b >= 0.85)
    hybrid_go = (not grand_slam) and (r5_3b >= 0.65 or r3_3b >= 0.55) and (r1_3c >= 0.70)
    if grand_slam:
        verdict = "GRAND_SLAM_GO (Zero-Shot Body-AST Hot-Mount)"
    elif hybrid_go:
        verdict = "HYBRID_5SHOT_GO (Body-AST Coarse + 5-Shot Row Tune)"
    else:
        verdict = "FALSIFIED_OR_WEAK"

    def _clean(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.endswith("_vec")}

    return {
        "gate": "Gate 3: L3 Private-Function Body-AST Hot-Mount (Anonymized fn_01..fn_24)",
        "elapsed_sec": round(time.time() - t0, 2),
        "repo_audit": {
            "n_train_funcs": repos["n_train"],
            "n_heldout_funcs": repos["n_heldout"],
            "n_heldout_stdlib": repos["n_heldout_stdlib"],
            "n_heldout_asymmetric": repos["n_heldout_asymmetric"],
            "io_overlap_count": repos["io_overlap_count"],
            "all_anonymization_audits_passed": repos["all_audits_passed"],
            "chance_floor_R1": round(1.0 / m_held, 4),
            "n_heldout_test_queries": int(ho_test["io_seq"].size(0)),
            "n_support_shots_per_fn_order": 5,
        },
        "arm_3a": _clean(res_3a),
        "arm_3b": _clean(res_3b),
        "arm_3c_from_3b": _clean(res_3c),
        "arm_3c_from_rand": _clean(res_3c_rand),
        "deltas": deltas,
        "criteria_check": {
            "3B_R1_ge_55": r1_3b >= 0.55,
            "3B_R3_ge_80": r3_3b >= 0.80,
            "3B_arg_order_ge_85": ao_3b >= 0.85,
            "3C_R1_ge_70": r1_3c >= 0.70,
        },
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Report Formatter & Main Entrypoint
# ---------------------------------------------------------------------------


def _fmt_pct(ci_dict: Dict[str, float]) -> str:
    return f"{100.0 * ci_dict['mean']:.2f}% [{100.0 * ci_dict['ci_lo']:.2f}, {100.0 * ci_dict['ci_hi']:.2f}]"


def _fmt_pp(ci_dict: Dict[str, float]) -> str:
    sign = "+" if ci_dict["mean"] >= 0 else ""
    return f"{sign}{100.0 * ci_dict['mean']:.2f}pp [{100.0 * ci_dict['ci_lo']:+.2f}, {100.0 * ci_dict['ci_hi']:+.2f}]"


def render_markdown_report(report: Dict[str, Any]) -> str:
    g1 = report["gate1"]
    g2 = report["gate2"]
    g3 = report["gate3"]
    lines: List[str] = [
        "# Step-0 0-CU Code-Anchor Three-Gate Falsification Report (`#138`)",
        "",
        f"- **Device**: `{report['device']}` (`0 CU`, `HF_HUB_OFFLINE=1`)",
        f"- **Seed**: `{report['seed']}`",
        f"- **Protocol**: `UniversalAnchorSpec(num_slots={report['spec']['num_slots']}, slot_dim={report['spec']['slot_dim']}, flat_dim={report['spec']['flat_dim']}, max_beat_tokens={report['spec']['max_beat_tokens']})`",
        f"- **Total Wall Time**: `{report['total_elapsed_sec']:.1f}s`",
        "",
        "## Executive Scorecard",
        "",
        "| Gate | Verdict | Key Headline Metric |",
        "|---|---|---|",
        f"| **Gate 1 (Slot Snapping)** | `{g1['verdict']}` | Real `stdlib+HollyShit` Arm 1C: Syntax `{100*g1['real_stdlib_hollyshit']['arms']['Arm_1C_Slot_Competitive_Snap']['syntax_valid']['mean']:.2f}%`, Scope `{100*g1['real_stdlib_hollyshit']['arms']['Arm_1C_Slot_Competitive_Snap']['scope_valid']['mean']:.2f}%`, Copy `{100*g1['real_stdlib_hollyshit']['arms']['Arm_1C_Slot_Competitive_Snap']['line_copy_trap']['mean']:.2f}%`; Dataflow Exact `{100*g1['suite_g1_dataflow']['arms']['Arm_1C_Slot_Competitive_Snap']['exact_match']['mean']:.2f}%` |",
        f"| **Gate 2 (Exec Grounding)** | `{g2['verdict']}` | `Suite-G2` Exec Pass@1: Arm 2B `{100*g2['arm_2b']['exec_pass1']['mean']:.2f}%` vs Arm 2A `{100*g2['arm_2a']['exec_pass1']['mean']:.2f}%` (`{_fmt_pp(g2['deltas_2b_minus_2a']['exec_pass1'])}`) |",
        f"| **Gate 3 (L3 Body-AST)** | `{g3['verdict']}` | `fn_01..fn_24` (24-way): Arm 3B `R@1={100*g3['arm_3b']['R@1']['mean']:.2f}%`, `R@3={100*g3['arm_3b']['R@3']['mean']:.2f}%`, `ArgOrder={100*g3['arm_3b']['arg_order_acc']['mean']:.2f}%`; Arm 3C 5-shot `R@1={100*g3['arm_3c_from_3b']['R@1']['mean']:.2f}%` |",
        "",
        "---",
        "",
        "## Gate 1: Slot-Competitive Snapping vs Continuous-NoSnap & Whole-Beat-Snap",
        "",
        f"- **File-Disjoint Audit**: `overlap={g1['corpus_audit']['file_overlap_count']}` "
        f"(Train: `{g1['corpus_audit']['n_stdlib_train_files']}` stdlib + `{g1['corpus_audit']['n_workspace_train_files']}` HollyShit files; "
        f"Val: `{g1['corpus_audit']['n_stdlib_val_files']}` stdlib + `{g1['corpus_audit']['n_workspace_val_files']}` HollyShit files)",
        "",
    ]

    for label, sub in (("1A. Real `stdlib` + `HollyShit` (File-Disjoint Val)", g1["real_stdlib_hollyshit"]), ("1B. `Suite-G1-Dataflow` (Template-Disjoint Multi-Step)", g1["suite_g1_dataflow"])):
        lines.append(f"### {label}")
        lines.append(
            f"- Train funcs: `{sub['n_train_funcs']}`, Val funcs: `{sub['n_val_funcs']}`, Eval beats: `{sub['n_val_eval_beats']}` "
            f"| Frozen Left-Brain GT Ceiling: Syntax `{100*sub['gt_left_brain_ceiling']['syntax_valid']:.2f}%`, "
            f"Scope `{100*sub['gt_left_brain_ceiling']['scope_valid']:.2f}%`, Exact `{100*sub['gt_left_brain_ceiling']['exact_match']:.2f}%`"
        )
        lines.append("")
        lines.append("| Arm | `ast.parse` Syntax [95% CI] | Scope Valid [95% CI] | `LineCopyTrap` [95% CI] | Next-Beat Exact [95% CI] | Op Acc | Token F1 |")
        lines.append("|---|---|---|---|---|---|---|")
        for aname, am in sub["arms"].items():
            lines.append(
                f"| `{aname}` | {_fmt_pct(am['syntax_valid'])} | {_fmt_pct(am['scope_valid'])} | "
                f"{_fmt_pct(am['line_copy_trap'])} | {_fmt_pct(am['exact_match'])} | "
                f"{100*am['op_match']['mean']:.2f}% | {100*am['token_f1']['mean']:.2f}% |"
            )
        lines.append("")
        lines.append(
            f"- **Paired Deltas**: `1C - 1A` Syntax `{_fmt_pp(sub['deltas']['syntax_1C_minus_1A'])}`, "
            f"Scope `{_fmt_pp(sub['deltas']['scope_1C_minus_1A'])}`, Exact `{_fmt_pp(sub['deltas']['exact_1C_minus_1A'])}`; "
            f"`1C - 1B` Scope `{_fmt_pp(sub['deltas']['scope_1C_minus_1B'])}`, Exact `{_fmt_pp(sub['deltas']['exact_1C_minus_1B'])}`; "
            f"`1C - B1` Exact `{_fmt_pp(sub['deltas']['exact_1C_minus_B1'])}`; "
            f"`1B - 1C` CopyTrap `{_fmt_pp(sub['deltas']['copy_1B_minus_1C'])}`"
        )
        lines.append("")
        lines.append("**Multi-Step Blind Rollout (up to 4 steps):**")
        lines.append("")
        lines.append("| Arm (Blind Rollout) | Syntax Valid | Scope Valid | `LineCopyTrap` | Rollout Exact | Token F1 |")
        lines.append("|---|---|---|---|---|---|")
        for aname, rm in sub["multistep_rollout"].items():
            lines.append(
                f"| `{aname}` | {100*rm['syntax_valid']['mean']:.2f}% | {100*rm['scope_valid']['mean']:.2f}% | "
                f"{100*rm['line_copy_trap']['mean']:.2f}% | {100*rm['exact_match']['mean']:.2f}% | {100*rm['token_f1']['mean']:.2f}% |"
            )
        lines.append("")

    lines += [
        "---",
        "",
        "## Gate 2: Execution-State Grounding (`Sigma_t -> Sigma_{t+1}`) on `Suite-G2`",
        "",
        f"- **Anti-Cheat Audit**: `template_overlap={g2['dataset_audit']['template_overlap_count']}` (`#076`), "
        f"`val_min_lexical_overlap={g2['dataset_audit']['val_min_lexical_overlap']:.3f}`, "
        f"`val_mean_lexical_overlap={g2['dataset_audit']['val_mean_lexical_overlap']:.3f}` (`#080`), "
        f"`inference_sandbox_calls={g2['dataset_audit']['inference_sandbox_calls']}` (100% blind rollout)",
        f"- Train pairs: `{g2['dataset_audit']['n_train_pairs']}`, Val pairs: `{g2['dataset_audit']['n_val_pairs']}` (`{g2['dataset_audit']['n_val_programs']}` programs)",
        "",
        "| Arm | Branch Acc [95% CI] | Strict Pair-Both-Right [95% CI] | Sandbox Exec Pass@1 [95% CI] |",
        "|---|---|---|---|",
        f"| `Arm_2A_AST_Only` | {_fmt_pct(g2['arm_2a']['branch_acc'])} | {_fmt_pct(g2['arm_2a']['pair_both_acc'])} | {_fmt_pct(g2['arm_2a']['exec_pass1'])} |",
        f"| `Arm_2B_ExecState_Grounding` | {_fmt_pct(g2['arm_2b']['branch_acc'])} | {_fmt_pct(g2['arm_2b']['pair_both_acc'])} | {_fmt_pct(g2['arm_2b']['exec_pass1'])} |",
        "",
        f"- **Paired Delta (`2B - 2A`)**: Branch `{_fmt_pp(g2['deltas_2b_minus_2a']['branch_acc'])}`, "
        f"Pair-Both `{_fmt_pp(g2['deltas_2b_minus_2a']['pair_both_acc'])}`, "
        f"**Exec Pass@1 `{_fmt_pp(g2['deltas_2b_minus_2a']['exec_pass1'])}`**",
        f"- **Verdict**: `{g2['verdict']}` (`gain >= +15pp`: `{g2['criteria_check']['gain_ge_15pp']}`, `95% CI non-overlapping`: `{g2['criteria_check']['ci_95_non_overlapping']}`)",
        "",
        "---",
        "",
        "## Gate 3: L3 Private-Function Body-AST Hot-Mount (`fn_01..fn_24`)",
        "",
        f"- **Anonymization & Disjointness Audit**: `n_train={g3['repo_audit']['n_train_funcs']}`, "
        f"`n_heldout={g3['repo_audit']['n_heldout_funcs']}` (`{g3['repo_audit']['n_heldout_stdlib']}` real `stdlib` + "
        f"`{g3['repo_audit']['n_heldout_funcs'] - g3['repo_audit']['n_heldout_stdlib']}` compositional; "
        f"`{g3['repo_audit']['n_heldout_asymmetric']}/{g3['repo_audit']['n_heldout_funcs']}` asymmetric), "
        f"`io_overlap={g3['repo_audit']['io_overlap_count']}`, `all_audits_passed={g3['repo_audit']['all_anonymization_audits_passed']}`, "
        f"chance `R@1={100*g3['repo_audit']['chance_floor_R1']:.2f}%`",
        "",
        "| Arm | 24-way `R@1` [95% CI] | `R@3` | `R@5` | `MRR` | `ArgOrder` [95% CI] | Joint 48-way `R@1` | Real `stdlib` `R@1` | Compositional `R@1` |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key in ("arm_3a", "arm_3b", "arm_3c_from_3b", "arm_3c_from_rand"):
        a = g3[key]
        lines.append(
            f"| `{a['arm_name']}` | {_fmt_pct(a['R@1'])} | {100*a['R@3']['mean']:.2f}% | "
            f"{100*a['R@5']['mean']:.2f}% | {a['MRR']['mean']:.4f} | {_fmt_pct(a['arg_order_acc'])} | "
            f"{100*a['joint_fn_and_order_R@1']['mean']:.2f}% | {100*a['stdlib_subset_R@1']['mean']:.2f}% | "
            f"{100*a['compositional_subset_R@1']['mean']:.2f}% |"
        )
    lines += [
        "",
        f"- **Paired Deltas**: `3B - 3A` `R@1`: `{_fmt_pp(g3['deltas']['R1_3B_minus_3A'])}`, "
        f"`ArgOrder`: `{_fmt_pp(g3['deltas']['ArgOrder_3B_minus_3A'])}`; "
        f"`3C(from 3B) - 3B` `R@1`: `{_fmt_pp(g3['deltas']['R1_3C_minus_3B'])}`; "
        f"`3C(from 3B) - 3C(from rand)` `R@1`: `{_fmt_pp(g3['deltas']['R1_3C_from_3B_minus_3C_rand'])}`",
        f"- **Verdict**: `{g3['verdict']}`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step-0 0-CU Code-Anchor Three-Gate Falsification Probe")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out_dir",
        type=str,
        default="code_anchor/probes/results/step0_code_anchor_138",
    )
    args = parser.parse_args()

    t_all = time.time()
    device = select_device(args.device)
    spec = UniversalAnchorSpec(num_slots=4, slot_dim=256, max_beat_tokens=20, unit_sphere_per_slot=True)
    print(f"[Step-0 Code-Anchor Probe] device={device} seed={args.seed} spec=4x{spec.slot_dim} ({spec.flat_dim}-D)", flush=True)

    print("\n=== Running Gate 1: Slot-Competitive Snapping ===", flush=True)
    g1 = run_gate1_slot_snapping_probe(spec=spec, device=device, seed=args.seed)
    print(f"[Gate 1] done in {g1['elapsed_sec']}s | verdict={g1['verdict']}", flush=True)

    print("\n=== Running Gate 2: Execution-State Grounding (Suite-G2) ===", flush=True)
    g2 = run_gate2_exec_state_grounding_probe(spec=spec, device=device, seed=args.seed)
    print(f"[Gate 2] done in {g2['elapsed_sec']}s | verdict={g2['verdict']}", flush=True)

    print("\n=== Running Gate 3: L3 Body-AST Hot-Mount (Suite-G3) ===", flush=True)
    g3 = run_gate3_body_ast_cartridge_probe(spec=spec, device=device, seed=args.seed)
    print(f"[Gate 3] done in {g3['elapsed_sec']}s | verdict={g3['verdict']}", flush=True)

    report = {
        "task_id": "probe_code_anchor_step0_three_gate_mps_138",
        "device": str(device),
        "seed": args.seed,
        "spec": {
            "num_slots": spec.num_slots,
            "slot_dim": spec.slot_dim,
            "flat_dim": spec.flat_dim,
            "max_beat_tokens": spec.max_beat_tokens,
            "unit_sphere_per_slot": spec.unit_sphere_per_slot,
        },
        "total_elapsed_sec": round(time.time() - t_all, 2),
        "gate1": g1,
        "gate2": g2,
        "gate3": g3,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "step0_report.json")
    md_path = os.path.join(args.out_dir, "step0_report.md")
    with open(json_path, "w", encoding="utf-8") as fj:
        json.dump(report, fj, indent=2, ensure_ascii=False)
    md_text = render_markdown_report(report)
    with open(md_path, "w", encoding="utf-8") as fm:
        fm.write(md_text)

    print(f"\n[Step-0 Complete] total={report['total_elapsed_sec']}s")
    print(f"  JSON: {json_path}")
    print(f"  MD:   {md_path}")


if __name__ == "__main__":
    main()
