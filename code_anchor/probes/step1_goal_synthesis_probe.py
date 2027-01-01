"""Step-1 0-CU Goal-Conditioned Multi-Step Code Synthesis & Hardening Probe (`#141`).

Executes all three Step-1 sub-checks end-to-end (`seed=42`, `0 CU`, `HF_HUB_OFFLINE=1`)
strictly reusing universal `model/` (`GatedDeltaNetStreamV6`, `MPSafeLayerNorm`,
`_fp32_guard`) via one-way imports `code_anchor/ -> model/`:

  - **Sub-Check 1A (L0 Op-Arity Masking on Gate-1A Real `stdlib + HollyShit`, 665 beats)**:
    Compares `#138` `Arm 1C (Unconstrained Slot-Snap)` vs `Arm 1C+ (L0 Arity-Masked)` on
    single-step and 4-step blind rollout, auditing syntax, scope, adjacent-string-literal
    elimination, and side-by-side decoded examples.
  - **Sub-Check 1B (Balanced Gate-2 on Untouched Held-Out `VA01..VA08`, 160 pairs = 320 progs)**:
    Trains `Arm 2A (AST-Only)` vs `Arm 2B (+Exec-State Grounding)` on 40 balanced
    operand-polarity templates (`BTR01..BTR40`) and evaluates 100% sandbox-free on untouched
    `VA01..VA08` (`0` template overlap, `1.000` lexical-bag overlap).
  - **Sub-Check 1C (Goal-Conditioned Multi-Step Synthesis — `Bench-1C-L1` & `Bench-1C-L3Comp`)**:
    * `Bench-1C-L1`: 4 prompt `(x, y) -> out` examples -> synthesize complete 2–5 line
      `def solve(x, y): ...` -> graded strictly on 8 strictly unseen `(x, y)` test inputs.
    * `Bench-1C-L3Comp`: mount strictly unseen anonymized `Repo_HeldOut` (`fn_01..fn_24`)
      via Frozen Trunk + 5-shot L3 Cartridge Row Tuning -> synthesize 2–3 step multi-line
      compositions (`L3+L1`, `L3+L1+L1`, `L3+L3`, testing both function selection AND
      argument order `fn_k(x, y)` vs `fn_k(y, x)`) completely sandbox-free -> graded on
      8 unseen test inputs.
    * Mandatory ablations: `B0_RandomArityLegal`, `Arm_ASTOnly_NoExec`,
      `Arm_NoL3_Cartridge` (on L3Comp), and `Arm_Full_Step1` (`K=4` independent EMA-WTA
      trajectories -> `Pass@1`, `Pass@4`, and trajectory diversity).

Outputs:
  - `code_anchor/probes/results/step1_goal_synthesis_141/step1_report.json`
  - `code_anchor/probes/results/step1_goal_synthesis_141/step1_report.md`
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
    extract_callsite_io_sequence,
    extract_static_ast_body_features,
    finetune_l3_cartridge_rows_fewshot,
)
from code_anchor.l0_ast.arity_mask import (
    build_op_arity_slot_masks,
    build_op_valid_mask,
    has_adjacent_string_literals,
    render_slots_arity_safe,
    snap_slot_competitive_arity_masked,
    verify_or_repair_nonar_surface,
)
from code_anchor.l0_ast.python_ast_compiler import (
    OP_TO_ID,
    OP_VOCAB,
    CompiledFunction,
    StatementBeatFrame,
    collect_file_disjoint_corpus,
    compile_function_ast,
    detokenize_statement_surface,
    tokenize_statement_surface,
    verify_statement_code,
)
from code_anchor.probes.step0_code_anchor_probe import (
    _canonical_norm,
    _compile_gate2_sample_to_slots,
    _filter_lossless_functions,
    _prepare_beat_tensors,
    _token_f1,
    _train_and_eval_gate2_arm,
    set_global_seed,
)
from code_anchor.probes.universal_brain_harness import (
    BRANCH_SYM_ID,
    FRESH_SYM_ID,
    L1_SYM_COUNT,
    NONE_SYM_ID,
    NUM_OP_ANCHORS,
    NUM_SYM_ANCHORS,
    RET_SYM_ID,
    CallosumIndep4SlotHead,
    NonARSimplexCodeLeftBrain,
    UniversalDeltaNetRightBrain,
    UniversalSlotAnchorBank,
    bootstrap_delta_ci,
    bootstrap_mean_ci,
    decode_anchor_id_to_symbol,
    encode_beat_slot_ids,
    encode_symbol_to_anchor_id,
    select_device,
    snap_slot_competitive,
    to_device_safe,
)
from code_anchor.protocol import ExecutionStateDeltaSpec, UniversalAnchorSpec
from code_anchor.trace_sandbox.balanced_g2_and_goal_tasks import (
    GOAL_EXEC_STATE_DIM,
    GOAL_IO_FEAT_DIM,
    GoalSynthesisTask,
    assemble_function_source,
    build_balanced_gate2_dataset,
    build_bench_1c_l1,
    build_bench_1c_l3comp,
    encode_goal_io_examples,
    grade_goal_synthesis_function,
    verify_complete_function,
)
from code_anchor.trace_sandbox.exec_tracer import (
    Gate2ProgramSample,
    check_execution_pass_at_1,
)
from model.phase5_v6_reasoning_deltanet import (
    GatedDeltaNetStreamV6,
    MPSafeLayerNorm,
    _fp32_guard,
)


# ---------------------------------------------------------------------------
# 1. Sub-Check 1A: L0 Op-Arity Masking on Real `stdlib + HollyShit` (665 beats)
# ---------------------------------------------------------------------------


def run_subcheck_1a_arity_masked_gate1(
    spec: UniversalAnchorSpec,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Re-run Gate-1A on exact `#138` file-disjoint `Real stdlib + HollyShit` (665 beats)
    comparing `Arm 1C (Unconstrained)` vs `Arm 1C+ (L0 Arity-Masked)` (both Raw NonAR-LB
    and Arity-Guarded NonAR-LB) on single-step and 4-step blind rollout."""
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
    train_funcs = _filter_lossless_functions(corpus["train_funcs"], min_beats=4)
    val_funcs = _filter_lossless_functions(corpus["val_funcs"], min_beats=4)

    # Identical training setup to `#138` Gate 1A (`seed=42`, `lb_epochs=30`, `rb_epochs=32`)
    set_global_seed(seed)
    anchor_bank = UniversalSlotAnchorBank(spec=spec).to(device)
    left_brain = NonARSimplexCodeLeftBrain(spec=spec, hidden_dim=192, num_flow_steps=2).to(device)
    right_brain = UniversalDeltaNetRightBrain(
        spec=spec, hidden_dim=224, num_layers=2, num_heads=4, num_modes=4
    ).to(device)

    tr_slots, tr_toks, _ = _prepare_beat_tensors(train_funcs, max_beat_tokens=spec.max_beat_tokens)
    va_slots, _, va_beats = _prepare_beat_tensors(val_funcs, max_beat_tokens=spec.max_beat_tokens)

    # Train Non-AR SimplexFlow Left Brain
    flat_tr_slots = [s for seq in tr_slots for s in seq]
    flat_tr_toks = [t for seq in tr_toks for t in seq]
    tr_slot_t = to_device_safe(torch.tensor(flat_tr_slots, dtype=torch.long), device)
    tr_tok_t = to_device_safe(torch.tensor(flat_tr_toks, dtype=torch.long), device)

    lb_epochs = 30
    lb_opt = torch.optim.AdamW(left_brain.parameters(), lr=2.5e-3, weight_decay=1e-4)
    lb_sched = torch.optim.lr_scheduler.CosineAnnealingLR(lb_opt, T_max=lb_epochs)
    n_tr_beats = tr_slot_t.size(0)
    left_brain.train()
    for _ in range(lb_epochs):
        perm = torch.randperm(n_tr_beats, device=device)
        for st in range(0, n_tr_beats, 64):
            idx = perm[st : st + 64]
            z_gt = anchor_bank.embed_slot_ids(tr_slot_t[idx])
            z_in = F.normalize(z_gt + torch.randn_like(z_gt) * 0.015, p=2, dim=-1, eps=1e-6)
            logits = left_brain(z_in)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tr_tok_t[idx].reshape(-1))
            lb_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(left_brain.parameters(), 1.0)
            lb_opt.step()
        lb_sched.step()
    left_brain.eval()

    # Train Universal Right Brain
    max_t = max(len(seq) for seq in tr_slots)
    n_seq = len(tr_slots)
    seq_id_mat = torch.zeros((n_seq, max_t, 4), dtype=torch.long, device=device)
    seq_mask = torch.zeros((n_seq, max_t), dtype=torch.bool, device=device)
    for i, seq in enumerate(tr_slots):
        ln = len(seq)
        seq_id_mat[i, :ln] = to_device_safe(torch.tensor(seq, dtype=torch.long), device)
        seq_mask[i, :ln] = True

    rb_epochs = 32
    rb_opt = torch.optim.AdamW(right_brain.parameters(), lr=2.0e-3, weight_decay=1e-4)
    rb_sched = torch.optim.lr_scheduler.CosineAnnealingLR(rb_opt, T_max=rb_epochs)
    right_brain.train()
    for _ in range(rb_epochs):
        perm = torch.randperm(n_seq, device=device)
        for st in range(0, n_seq, 32):
            idx = perm[st : st + 32]
            s_batch = seq_id_mat[idx]
            m_batch = seq_mask[idx]
            z_seq = anchor_bank.embed_slot_ids(s_batch)
            h_seq = right_brain.forward_sequence(z_seq[:, :-1], mask=m_batch[:, :-1])
            tgt_mask = m_batch[:, 1:]
            if not bool(tgt_mask.any()):
                continue
            loss, _ = right_brain.callosum.compute_wta_loss(
                h=h_seq[tgt_mask],
                target_frames=z_seq[:, 1:][tgt_mask],
                target_slot_ids=s_batch[:, 1:][tgt_mask],
                anchor_bank=anchor_bank,
            )
            rb_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(right_brain.parameters(), 1.0)
            rb_opt.step()
        rb_sched.step()
    right_brain.eval()

    # Evaluate Arm 1C (Unconstrained) vs Arm 1C+ (L0 Arity-Masked Raw-LB & Guarded-LB)
    arm_names = (
        "Arm_1C_Unconstrained",
        "Arm_1C_Plus_ArityMasked_RawLB",
        "Arm_1C_Plus_ArityMasked_Guarded",
    )
    single_m: Dict[str, Dict[str, List[float]]] = {
        a: {
            "syntax_valid": [],
            "scope_valid": [],
            "adj_str_artifact": [],
            "line_copy_trap": [],
            "exact_match": [],
            "token_f1": [],
            "guard_triggered": [],
        }
        for a in arm_names
    }
    roll_m: Dict[str, Dict[str, List[float]]] = {
        a: {
            "syntax_valid": [],
            "scope_valid": [],
            "adj_str_artifact": [],
            "line_copy_trap": [],
            "exact_match": [],
            "token_f1": [],
            "guard_triggered": [],
        }
        for a in arm_names
    }

    side_by_side_fixes: List[Dict[str, str]] = []
    side_by_side_adj_fixes: List[Dict[str, str]] = []

    with torch.no_grad():
        for fn, s_seq, b_seq in zip(val_funcs, va_slots, va_beats):
            t_len = len(s_seq)
            if t_len < 2:
                continue
            s_tensor = to_device_safe(torch.tensor(s_seq, dtype=torch.long), device).unsqueeze(0)
            z_seq = anchor_bank.embed_slot_ids(s_tensor)
            h_seq = right_brain.forward_sequence(z_seq[:, :-1])
            z_pred_seq = right_brain.callosum.select_best_frame(h_seq.squeeze(0))

            for step_idx in range(t_len - 1):
                t_gt = step_idx + 1
                gt_beat = b_seq[t_gt]
                active_names = [s.name for s in gt_beat.active_scope_before]
                prev_codes = [b_seq[j].canonical_code for j in range(t_gt)]
                fresh = (
                    gt_beat.target_lhs
                    if (gt_beat.target_lhs not in active_names and not gt_beat.target_lhs.startswith("<"))
                    else "v_new"
                )
                gt_norm = _canonical_norm(gt_beat.canonical_code)
                z_hat = z_pred_seq[step_idx]

                # 1. Arm 1C (Unconstrained Slot-Snap)
                z_1c, _ = snap_slot_competitive(z_hat, anchor_bank, n_active=len(active_names))
                toks_1c = left_brain(z_1c.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                code_1c = detokenize_statement_surface(toks_1c, active_names, fresh_name=fresh)

                # 2. Arm 1C+ (L0 Arity-Masked Slot-Snap)
                z_1cp, ids_1cp = snap_slot_competitive_arity_masked(
                    z_hat, anchor_bank, n_active=len(active_names), forbid_extra_meta_ops=True
                )
                toks_1cp = left_brain(z_1cp.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                code_1cp_raw = detokenize_statement_surface(toks_1cp, active_names, fresh_name=fresh)
                code_1cp_guard, triggered = verify_or_repair_nonar_surface(
                    code_1cp_raw,
                    ids_1cp,
                    active_names=active_names,
                    fresh_name=fresh,
                    module_globals=fn.module_globals,
                )

                def _log(store: Dict[str, Dict[str, List[float]]], arm: str, code: str, trig: bool) -> Any:
                    ver = verify_statement_code(
                        code, active_names=active_names, prev_statements=prev_codes, module_globals=fn.module_globals
                    )
                    adj = has_adjacent_string_literals(code)
                    store[arm]["syntax_valid"].append(1.0 if (ver.syntax_valid and not adj) else 0.0)
                    store[arm]["scope_valid"].append(1.0 if (ver.syntax_valid and ver.scope_valid and not adj) else 0.0)
                    store[arm]["adj_str_artifact"].append(1.0 if adj else 0.0)
                    store[arm]["line_copy_trap"].append(1.0 if ver.is_line_copy_any else 0.0)
                    store[arm]["exact_match"].append(1.0 if _canonical_norm(code) == gt_norm else 0.0)
                    store[arm]["token_f1"].append(_token_f1(code, gt_beat.canonical_code))
                    store[arm]["guard_triggered"].append(1.0 if trig else 0.0)
                    return ver, adj

                ver_1c, adj_1c = _log(single_m, "Arm_1C_Unconstrained", code_1c, False)
                _log(single_m, "Arm_1C_Plus_ArityMasked_RawLB", code_1cp_raw, False)
                ver_g, adj_g = _log(single_m, "Arm_1C_Plus_ArityMasked_Guarded", code_1cp_guard, triggered)

                if (not ver_1c.syntax_valid or not ver_1c.scope_valid) and (ver_g.syntax_valid and ver_g.scope_valid):
                    if len(side_by_side_fixes) < 12:
                        side_by_side_fixes.append(
                            {
                                "func": f"{os.path.basename(fn.source_file)}::{fn.func_name}",
                                "prev_line": b_seq[t_gt - 1].canonical_code,
                                "gt_line": gt_beat.canonical_code,
                                "arm_1c_old": code_1c,
                                "arm_1cp_raw_lb": code_1cp_raw,
                                "arm_1cp_guarded": code_1cp_guard,
                                "guard_used": str(triggered),
                            }
                        )
                elif adj_1c and not adj_g and len(side_by_side_adj_fixes) < 6:
                    side_by_side_adj_fixes.append(
                        {
                            "func": f"{os.path.basename(fn.source_file)}::{fn.func_name}",
                            "prev_line": b_seq[t_gt - 1].canonical_code,
                            "gt_line": gt_beat.canonical_code,
                            "arm_1c_old": code_1c,
                            "arm_1cp_raw_lb": code_1cp_raw,
                            "arm_1cp_guarded": code_1cp_guard,
                            "guard_used": str(triggered),
                        }
                    )

            # 4-step blind rollout comparison
            if t_len >= 4:
                for arm_r in arm_names:
                    st_r = None
                    cur_z = z_seq[:, 0]
                    prev_lines_r = [b_seq[0].canonical_code]
                    for step_r in range(1, min(t_len, 5)):
                        h_r, st_r = right_brain.step(cur_z, states=st_r)
                        z_hat_r = right_brain.callosum.select_best_frame(h_r)[0]
                        gt_b = b_seq[step_r]
                        act_r = [s.name for s in gt_b.active_scope_before]
                        fr_r = (
                            gt_b.target_lhs
                            if (gt_b.target_lhs not in act_r and not gt_b.target_lhs.startswith("<"))
                            else "v_new"
                        )
                        trig_r = False
                        if arm_r == "Arm_1C_Unconstrained":
                            z_next, _ = snap_slot_competitive(z_hat_r, anchor_bank, n_active=len(act_r))
                            toks_r = left_brain(z_next.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                            code_r = detokenize_statement_surface(toks_r, act_r, fresh_name=fr_r)
                        else:
                            z_next, ids_r = snap_slot_competitive_arity_masked(
                                z_hat_r, anchor_bank, n_active=len(act_r), forbid_extra_meta_ops=True
                            )
                            toks_r = left_brain(z_next.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                            code_r = detokenize_statement_surface(toks_r, act_r, fresh_name=fr_r)
                            if arm_r == "Arm_1C_Plus_ArityMasked_Guarded":
                                code_r, trig_r = verify_or_repair_nonar_surface(
                                    code_r, ids_r, active_names=act_r, fresh_name=fr_r, module_globals=fn.module_globals
                                )

                        ver_r = verify_statement_code(
                            code_r, act_r, prev_statements=prev_lines_r, module_globals=fn.module_globals
                        )
                        adj_r = has_adjacent_string_literals(code_r)
                        roll_m[arm_r]["syntax_valid"].append(1.0 if (ver_r.syntax_valid and not adj_r) else 0.0)
                        roll_m[arm_r]["scope_valid"].append(1.0 if (ver_r.syntax_valid and ver_r.scope_valid and not adj_r) else 0.0)
                        roll_m[arm_r]["adj_str_artifact"].append(1.0 if adj_r else 0.0)
                        roll_m[arm_r]["line_copy_trap"].append(1.0 if ver_r.is_line_copy_any else 0.0)
                        roll_m[arm_r]["exact_match"].append(1.0 if _canonical_norm(code_r) == _canonical_norm(gt_b.canonical_code) else 0.0)
                        roll_m[arm_r]["token_f1"].append(_token_f1(code_r, gt_b.canonical_code))
                        roll_m[arm_r]["guard_triggered"].append(1.0 if trig_r else 0.0)
                        prev_lines_r.append(code_r)
                        cur_z = z_next.unsqueeze(0)

    single_summary = {
        a: {k: bootstrap_mean_ci(v, n_boot=600, seed=seed) for k, v in single_m[a].items()}
        for a in arm_names
    }
    roll_summary = {
        a: {k: bootstrap_mean_ci(v, n_boot=600, seed=seed) for k, v in roll_m[a].items()}
        for a in arm_names
    }
    deltas = {
        "raw_1cp_minus_1c_syntax": bootstrap_delta_ci(
            single_m["Arm_1C_Plus_ArityMasked_RawLB"]["syntax_valid"],
            single_m["Arm_1C_Unconstrained"]["syntax_valid"],
            n_boot=600,
            seed=seed,
        ),
        "raw_1cp_minus_1c_scope": bootstrap_delta_ci(
            single_m["Arm_1C_Plus_ArityMasked_RawLB"]["scope_valid"],
            single_m["Arm_1C_Unconstrained"]["scope_valid"],
            n_boot=600,
            seed=seed,
        ),
        "guarded_1cp_minus_1c_syntax": bootstrap_delta_ci(
            single_m["Arm_1C_Plus_ArityMasked_Guarded"]["syntax_valid"],
            single_m["Arm_1C_Unconstrained"]["syntax_valid"],
            n_boot=600,
            seed=seed,
        ),
        "guarded_1cp_minus_1c_scope": bootstrap_delta_ci(
            single_m["Arm_1C_Plus_ArityMasked_Guarded"]["scope_valid"],
            single_m["Arm_1C_Unconstrained"]["scope_valid"],
            n_boot=600,
            seed=seed,
        ),
    }

    syn_ok = single_summary["Arm_1C_Plus_ArityMasked_Guarded"]["syntax_valid"]["mean"] >= 0.99
    scp_ok = single_summary["Arm_1C_Plus_ArityMasked_Guarded"]["scope_valid"]["mean"] >= 0.98
    return {
        "subcheck": "1A: L0 Op-Arity Masking on Gate-1A Real stdlib + HollyShit",
        "elapsed_sec": round(time.time() - t0, 2),
        "n_val_eval_beats": len(single_m["Arm_1C_Unconstrained"]["syntax_valid"]),
        "n_rollout_eval_beats": len(roll_m["Arm_1C_Unconstrained"]["syntax_valid"]),
        "file_overlap_count": corpus["file_overlap_count"],
        "single_step": single_summary,
        "multistep_rollout": roll_summary,
        "deltas": deltas,
        "side_by_side_fixes": side_by_side_fixes,
        "side_by_side_adj_fixes": side_by_side_adj_fixes,
        "criteria_check": {"syntax_ge_99": syn_ok, "scope_ge_98": scp_ok},
        "verdict": "PASS" if (syn_ok and scp_ok) else "PARTIAL",
    }


# ---------------------------------------------------------------------------
# 2. Sub-Check 1B: Balanced Gate-2 on Untouched `VA01..VA08` (160 pairs)
# ---------------------------------------------------------------------------


class _Gate2BranchReadout(nn.Module):
    """Symmetric cross-gated branch readout over `(h_pre, h_if, z_if)` — identical for Arm 2A & 2B!

    Reads the recurrent pre-branch Right-Brain state `h_pre` (`Sigma_{npref-1}`), the post-`if`
    state `h_if`, and the `if`-beat 4-slot frame `z_if` via a FiLM-style multiplicative gate
    so the Right Brain can evaluate arbitrary comparison predicates (`>`, `<`, `>=`, `<=`,
    `==`, `!=`) against its internal simulated memory state with ZERO inference sandbox calls.
    """

    def __init__(self, hidden_dim: int = 224, flat_slot_dim: int = 1024) -> None:
        super().__init__()
        self.if_proj = nn.Sequential(
            nn.Linear(flat_slot_dim, hidden_dim),
            MPSafeLayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Sequential(
            MPSafeLayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, h_pre: torch.Tensor, h_if: torch.Tensor, z_if: torch.Tensor) -> torch.Tensor:
        q_if = self.if_proj(z_if.float().reshape(z_if.size(0), -1))
        # Multiplicative state x predicate query interaction (allows reading var_k & op polarity)
        inter = h_pre * torch.tanh(self.gate_proj(q_if))
        return self.head(torch.cat([h_pre, h_if, inter], dim=-1))


def _inspect_gate2_template_examples(
    model: UniversalDeltaNetRightBrain,
    br_readout: _Gate2BranchReadout,
    val_pair_items: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
    anchor_bank: UniversalSlotAnchorBank,
    device: torch.device,
    target_templates: Tuple[str, ...] = ("VA01", "VA05"),
) -> List[Dict[str, Any]]:
    """Collect concrete verbatim predictions on `VA01` and `VA05` (0 sandbox calls during pred!)."""
    examples: List[Dict[str, Any]] = []
    seen_t: Dict[str, int] = {}
    model.eval()
    br_readout.eval()
    with torch.no_grad():
        for pos_it, neg_it in val_pair_items:
            tid = pos_it["sample"].template_id
            if tid not in target_templates or seen_t.get(tid, 0) >= 2:
                continue
            pair_rec: Dict[str, Any] = {"template_id": tid, "pair_id": pos_it["sample"].pair_id, "items": []}
            for it in (pos_it, neg_it):
                sample: Gate2ProgramSample = it["sample"]
                s_in = to_device_safe(torch.tensor(it["input_slots"], dtype=torch.long), device).unsqueeze(0)
                z_in = anchor_bank.embed_slot_ids(s_in)
                h_seq = model.forward_sequence(z_in)
                npref = it["n_pref"]
                logits = br_readout(h_seq[:, npref - 1, :], h_seq[:, npref, :], z_in[:, npref])
                pred_pol = int(logits[0].argmax().item())
                pred_line = sample.true_branch_line if pred_pol == 1 else sample.false_branch_line
                pair_rec["items"].append(
                    {
                        "prefix": "; ".join(sample.prefix_lines),
                        "if_line": sample.if_line,
                        "gt_polarity": "TRUE" if sample.polarity == 1 else "FALSE",
                        "pred_polarity": "TRUE" if pred_pol == 1 else "FALSE",
                        "gt_branch": sample.taken_branch_line,
                        "pred_branch": pred_line,
                        "correct": (pred_pol == sample.polarity),
                    }
                )
            examples.append(pair_rec)
            seen_t[tid] = seen_t.get(tid, 0) + 1
    return examples


def run_subcheck_1b_balanced_gate2(
    spec: UniversalAnchorSpec,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train Arm 2A vs Arm 2B on 40 balanced operand-polarity templates and evaluate on
    EXACT untouched held-out `VA01..VA08` (`160` pairs = `320` programs, `0` inference sandbox)."""
    t0 = time.time()
    ds = build_balanced_gate2_dataset(
        train_pairs_per_template=24,
        val_pairs_per_template=20,
        min_lexical_overlap=0.85,
        seed=seed,
    )
    train_items: List[Dict[str, Any]] = []
    for p_pos, p_neg in ds["train_pairs"]:
        train_items.append(_compile_gate2_sample_to_slots(p_pos))
        train_items.append(_compile_gate2_sample_to_slots(p_neg))
    val_pair_items = [
        (_compile_gate2_sample_to_slots(p_pos), _compile_gate2_sample_to_slots(p_neg))
        for p_pos, p_neg in ds["val_pairs"]
    ]

    anchor_bank = UniversalSlotAnchorBank(spec=spec).to(device)

    def _run_balanced_g2_arm(
        arm_name: str, use_exec_grounding: bool
    ) -> Tuple[Dict[str, Any], UniversalDeltaNetRightBrain, _Gate2BranchReadout]:
        set_global_seed(seed)
        model = UniversalDeltaNetRightBrain(
            spec=spec,
            hidden_dim=224,
            num_layers=2,
            num_heads=4,
            num_modes=4,
            exec_state_dim=ExecutionStateDeltaSpec().state_summary_dim,
        ).to(device)
        br_readout = _Gate2BranchReadout(hidden_dim=224, flat_slot_dim=spec.flat_dim).to(device)

        max_len = max(len(it["input_slots"]) for it in train_items)
        n_tr = len(train_items)
        in_ids = torch.zeros((n_tr, max_len, 4), dtype=torch.long, device=device)
        in_mask = torch.zeros((n_tr, max_len), dtype=torch.bool, device=device)
        if_idx = torch.zeros((n_tr,), dtype=torch.long, device=device)
        end_idx = torch.zeros((n_tr,), dtype=torch.long, device=device)
        taken_ids = torch.zeros((n_tr, 4), dtype=torch.long, device=device)
        pol_labels = torch.zeros((n_tr,), dtype=torch.long, device=device)
        exec_targets = torch.zeros((n_tr, max_len, ExecutionStateDeltaSpec().state_summary_dim), dtype=torch.float32, device=device)
        exec_mask = torch.zeros((n_tr, max_len), dtype=torch.bool, device=device)

        for i, it in enumerate(train_items):
            ln = len(it["input_slots"])
            npref = it["n_pref"]
            in_ids[i, :ln] = to_device_safe(torch.tensor(it["input_slots"], dtype=torch.long), device)
            in_mask[i, :ln] = True
            if_idx[i] = npref
            end_idx[i] = ln - 1
            taken_ids[i] = to_device_safe(torch.tensor(it["taken_slot"], dtype=torch.long), device)
            pol_labels[i] = int(it["polarity"])
            exec_targets[i, :npref] = to_device_safe(torch.tensor(it["post_states"], dtype=torch.float32), device)
            exec_mask[i, :npref] = True

        epochs = 45
        all_params = list(model.parameters()) + list(br_readout.parameters())
        opt = torch.optim.AdamW(all_params, lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        model.train()
        br_readout.train()
        for _ in range(epochs):
            perm = torch.randperm(n_tr, device=device)
            for st in range(0, n_tr, 64):
                idx = perm[st : st + 64]
                b_n = idx.size(0)
                rows = torch.arange(b_n, device=device)
                z_in = anchor_bank.embed_slot_ids(in_ids[idx])
                h_seq = model.forward_sequence(z_in, mask=in_mask[idx])

                # 1. Symmetric cross-gated branch evaluation at `(h_{if-1}, h_if, z_if)` (identical for 2A & 2B!)
                h_pre = h_seq[rows, if_idx[idx] - 1]
                h_if = h_seq[rows, if_idx[idx]]
                z_if = z_in[rows, if_idx[idx]]
                branch_logits = br_readout(h_pre, h_if, z_if)
                loss_branch = F.cross_entropy(branch_logits, pol_labels[idx])

                # 2. Universal Callosum WTA frame loss at `h_end`
                h_end = h_seq[rows, end_idx[idx]]
                z_taken = anchor_bank.embed_slot_ids(taken_ids[idx])
                loss_wta, _ = model.callosum.compute_wta_loss(
                    h=h_end, target_frames=z_taken, target_slot_ids=taken_ids[idx], anchor_bank=anchor_bank
                )

                loss_total = 1.5 * loss_branch + 0.4 * loss_wta
                if use_exec_grounding:
                    em = exec_mask[idx]
                    if bool(em.any()):
                        pred_sigma = model.exec_state_head(h_seq[em])
                        loss_exec = F.mse_loss(pred_sigma.float(), exec_targets[idx][em].float())
                        loss_total = loss_total + 4.5 * loss_exec

                opt.zero_grad()
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()
            sched.step()

        # 100% SANDBOX-FREE BLIND INFERENCE on untouched VA01..VA08!
        model.eval()
        br_readout.eval()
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
                    h_seq = model.forward_sequence(z_in)
                    npref = it["n_pref"]
                    logits = br_readout(h_seq[:, npref - 1, :], h_seq[:, npref, :], z_in[:, npref])
                    pred_pol = int(logits[0].argmax().item())
                    is_right = (pred_pol == it["polarity"])
                    branch_accs.append(1.0 if is_right else 0.0)
                    per_template_acc.setdefault(sample.template_id, []).append(1.0 if is_right else 0.0)
                    if not is_right:
                        pair_ok = False
                    pred_branch_line = sample.true_branch_line if pred_pol == 1 else sample.false_branch_line
                    pred_src = "\n".join(
                        ["def run_prog():"]
                        + [f"    {ln}" for ln in sample.prefix_lines]
                        + [f"    {pred_branch_line}", f"    {sample.return_line}"]
                    )
                    grade = check_execution_pass_at_1(pred_src, sample.full_exec_source, "run_prog", test_inputs=((),))
                    exec_pass1.append(1.0 if grade["pass_at_1"] else 0.0)
                pair_both_accs.append(1.0 if pair_ok else 0.0)

        res = {
            "arm_name": arm_name,
            "branch_acc_vec": branch_accs,
            "pair_both_vec": pair_both_accs,
            "exec_pass1_vec": exec_pass1,
            "branch_acc": bootstrap_mean_ci(branch_accs, n_boot=800, seed=seed),
            "pair_both_acc": bootstrap_mean_ci(pair_both_accs, n_boot=800, seed=seed),
            "exec_pass1": bootstrap_mean_ci(exec_pass1, n_boot=800, seed=seed),
            "per_template_acc": {k: sum(v) / max(len(v), 1) for k, v in sorted(per_template_acc.items())},
        }
        return res, model, br_readout

    arm_2a, _, _ = _run_balanced_g2_arm("Arm_2A_AST_Only_Balanced", use_exec_grounding=False)
    arm_2b, model_2b, br_2b = _run_balanced_g2_arm("Arm_2B_ExecState_Grounding_Balanced", use_exec_grounding=True)
    va01_va05_examples = _inspect_gate2_template_examples(
        model_2b, br_2b, val_pair_items, anchor_bank, device, target_templates=("VA01", "VA05")
    )

    delta_branch = bootstrap_delta_ci(arm_2b["branch_acc_vec"], arm_2a["branch_acc_vec"], n_boot=800, seed=seed)
    delta_pair = bootstrap_delta_ci(arm_2b["pair_both_vec"], arm_2a["pair_both_vec"], n_boot=800, seed=seed)
    delta_pass1 = bootstrap_delta_ci(arm_2b["exec_pass1_vec"], arm_2a["exec_pass1_vec"], n_boot=800, seed=seed)

    ci_non_overlap = arm_2b["exec_pass1"]["ci_lo"] > arm_2a["exec_pass1"]["ci_hi"]
    gain_ge_15pp = delta_pass1["mean"] >= 0.15
    no_inverted = all(acc >= 0.45 for acc in arm_2b["per_template_acc"].values())

    def _clean(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.endswith("_vec")}

    return {
        "subcheck": "1B: Balanced Gate-2 (40 Balanced Train Templates -> Untouched VA01..VA08)",
        "elapsed_sec": round(time.time() - t0, 2),
        "dataset_audit": {
            "n_train_templates": ds["n_train_templates"],
            "n_train_pairs": len(ds["train_pairs"]),
            "n_val_templates": ds["n_val_templates"],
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
        "va01_va05_examples": va01_va05_examples,
        "criteria_check": {
            "gain_ge_15pp": gain_ge_15pp,
            "ci_95_non_overlapping": ci_non_overlap,
            "zero_inverted_templates": no_inverted,
        },
        "verdict": "PASS" if (gain_ge_15pp and ci_non_overlap) else ("PARTIAL_GAIN" if delta_pass1["ci_lo"] > 0 else "FAIL"),
    }


# ---------------------------------------------------------------------------
# 3. Sub-Check 1C: Goal-Conditioned Universal Dual-Brain Synthesizer
# ---------------------------------------------------------------------------


class GoalConditionedCodeBrain(nn.Module):
    """Universal Goal-Conditioned `GatedDeltaNetStreamV6` Right Brain (`4 x 256-D`).

    Conditioned on:
      - `goal_io_seq: (B, 4, 32)` (4 prompt `(x, y) -> out` examples)
      - Optional mounted L3 Cartridge Bank `C_L3: (2*M, 256)` via learned multi-head
        cross-cartridge behavioral queries (zero sandbox calls; zero repo-specific params!)
      - Recurrent history of snapped 4-slot statement beats `[z_goal, z_0, ..., z_{t-1}]`
    Predicts:
      - `K=4` independent EMA-WTA 4-slot unit-sphere mode anchors (`CallosumIndep4SlotHead`)
      - Training-only auxiliary `exec_state_head` (`Sigma_t -> Sigma_{t+1}`, 64-D)
    """

    def __init__(
        self,
        spec: UniversalAnchorSpec = UniversalAnchorSpec(),
        io_feat_dim: int = GOAL_IO_FEAT_DIM,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        num_modes: int = 4,
        exec_state_dim: int = GOAL_EXEC_STATE_DIM,
        use_l3_cross_attn: bool = False,
        num_l3_queries: int = 4,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.hidden_dim = int(hidden_dim)
        self.slot_dim = spec.slot_dim
        self.use_l3_cross_attn = bool(use_l3_cross_attn)
        self.num_l3_queries = int(num_l3_queries)

        # Universal Goal Encoder over the 4 prompt I/O examples
        self.goal_io_proj = nn.Sequential(
            nn.Linear(io_feat_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.goal_deltanet = GatedDeltaNetStreamV6(
            hidden_dim=self.hidden_dim,
            num_layers=1,
            num_heads=num_heads,
            d_k=max(16, self.hidden_dim // num_heads),
            d_v=max(16, self.hidden_dim // num_heads),
        )
        self.goal_pool = nn.Sequential(
            MPSafeLayerNorm(self.hidden_dim * 2 + io_feat_dim * 4),
            nn.Linear(self.hidden_dim * 2 + io_feat_dim * 4, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )

        # Optional L3 Cartridge Working-Memory Cross-Attention (purely semantic, repo-agnostic!)
        if self.use_l3_cross_attn:
            self.beh_proj = nn.Linear(self.slot_dim, self.hidden_dim)
            self.l3_q_proj = nn.Linear(self.hidden_dim, self.num_l3_queries * self.slot_dim)
            self.l3_fuse = nn.Sequential(
                MPSafeLayerNorm(self.hidden_dim + self.num_l3_queries * self.slot_dim),
                nn.Linear(self.hidden_dim + self.num_l3_queries * self.slot_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                MPSafeLayerNorm(self.hidden_dim),
            )

        # Seed beat 0 frame from Goal + persistent per-step goal injection
        self.goal_to_seed = nn.Linear(self.hidden_dim, spec.flat_dim)
        self.beat_in_proj = nn.Sequential(
            nn.Linear(spec.flat_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.goal_step_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

        # Universal Right Brain recurrent engine
        self.deltanet = GatedDeltaNetStreamV6(
            hidden_dim=self.hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            d_k=max(16, self.hidden_dim // num_heads),
            d_v=max(16, self.hidden_dim // num_heads),
        )
        self.callosum = CallosumIndep4SlotHead(
            hidden_dim=self.hidden_dim,
            spec=spec,
            num_modes=num_modes,
            ema_balance_strength=0.25,
            repel_cos_threshold=0.30,
        )
        # Training-only execution state grounding head (`Sigma_t -> Sigma_{t+1}`)
        self.exec_state_head = nn.Linear(self.hidden_dim, exec_state_dim)

    def encode_goal(
        self,
        goal_io_seq: torch.Tensor,
        l3_bank: Optional[torch.Tensor] = None,
        frozen_beh_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, 4, 32)` prompt I/O (+ optional `C_L3` & frozen `rb_beh`) -> `(goal_h, seed_frame)`."""
        bsz = goal_io_seq.size(0)
        x = self.goal_io_proj(goal_io_seq.float())
        h_io = self.goal_deltanet(x)
        flat_io = goal_io_seq.float().reshape(bsz, -1)
        g = self.goal_pool(torch.cat([h_io.mean(dim=1), h_io[:, -1, :], flat_io], dim=-1))

        if self.use_l3_cross_attn and l3_bank is not None and l3_bank.size(0) > 0:
            if frozen_beh_emb is not None:
                g = g + self.beh_proj(frozen_beh_emb.float())
            with _fp32_guard(g.device):
                q_all = self.l3_q_proj(g).view(bsz, self.num_l3_queries, self.slot_dim)
                if frozen_beh_emb is not None:
                    # Residual anchor on frozen behavioral trunk (100% trained on Repo_Train only!)
                    q_all = q_all + frozen_beh_emb.float().unsqueeze(1)
                q_u = F.normalize(q_all.float(), p=2, dim=-1, eps=1e-6)
                c_u = F.normalize(l3_bank.float(), p=2, dim=-1, eps=1e-6)  # (2M, D)
                attn_logits = torch.einsum("bqd,md->bqm", q_u, c_u) * 9.0
                attn_w = F.softmax(attn_logits, dim=-1)
                ctx = torch.einsum("bqm,md->bqd", attn_w, c_u).reshape(bsz, -1)
            g = g + self.l3_fuse(torch.cat([g, ctx], dim=-1))

        seed_raw = self.goal_to_seed(g).view(bsz, self.spec.num_slots, self.slot_dim)
        with _fp32_guard(g.device):
            seed_frame = F.normalize(seed_raw.float(), p=2, dim=-1, eps=1e-6)
        return g, seed_frame

    def forward_teacher_forced(
        self,
        goal_io_seq: torch.Tensor,
        beat_frames: torch.Tensor,
        beat_mask: torch.Tensor,
        l3_bank: Optional[torch.Tensor] = None,
        frozen_beh_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run Right Brain on `[seed_frame, beat_0, ..., beat_{T-2}]` -> hidden states `(B, T, H)`.

        `h[:, t]` predicts `beat_t` (for `t = 0..T-1`), and for `t >= 1`, `h[:, t]` represents
        the recurrent post-beat execution state `Sigma_t` after reading `beat_{t-1}`!
        """
        bsz, seq_len, _, _ = beat_frames.shape
        g, seed_frame = self.encode_goal(goal_io_seq, l3_bank=l3_bank, frozen_beh_emb=frozen_beh_emb)
        # Input sequence: [seed_frame, beat_0, ..., beat_{T-2}] of length T
        if seq_len > 1:
            in_frames = torch.cat([seed_frame.unsqueeze(1), beat_frames[:, :-1]], dim=1)
        else:
            in_frames = seed_frame.unsqueeze(1)
        x = self.beat_in_proj(in_frames.float().reshape(bsz, seq_len, -1))
        x = x + self.goal_step_proj(g).unsqueeze(1)
        return self.deltanet(x, mask=beat_mask)

    @torch.no_grad()
    def step_recurrent(
        self,
        cur_frame: torch.Tensor,
        goal_h: torch.Tensor,
        states: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Single recurrent beat step for 100% blind multi-step synthesis rollout."""
        x = self.beat_in_proj(cur_frame.float().reshape(cur_frame.size(0), -1)) + self.goal_step_proj(goal_h)
        return self.deltanet.step(x, states=states)


# ---------------------------------------------------------------------------
# 4. Bench-1C-L1 Encoding, Training, Blind K=4 Rollout & Evaluation
# ---------------------------------------------------------------------------


def _next_temp_name(active_names: Sequence[str]) -> str:
    idx = 0
    existing = set(active_names)
    while f"t{idx}" in existing:
        idx += 1
    return f"t{idx}"


def _encode_l1_task_beats(
    task: GoalSynthesisTask,
    max_beat_tokens: int = 20,
) -> Dict[str, Any]:
    """Compile a `Bench-1C-L1` task into exact 4-slot IDs and Non-AR surface token sequences."""
    cf = compile_function_ast(ast.parse(task.gt_source).body[0], source_file=task.task_id)
    assert cf is not None and len(cf.beats) == len(task.beat_codes), f"Failed compile {task.task_id}"
    slot_ids: List[Tuple[int, int, int, int]] = []
    tok_seqs: List[List[int]] = []
    for b in cf.beats:
        active = [s.name for s in b.active_scope_before]
        fresh = b.target_lhs if (b.target_lhs not in active and not b.target_lhs.startswith("<")) else None
        tids, _ = tokenize_statement_surface(
            b.canonical_code, active, max_beat_tokens=max_beat_tokens, target_fresh_name=fresh
        )
        slot_ids.append(encode_beat_slot_ids(b))
        tok_seqs.append(tids)
    return {
        "task": task,
        "goal_io": encode_goal_io_examples(task.prompt_io),
        "slot_ids": slot_ids,
        "tok_seqs": tok_seqs,
        "exec_states": list(task.exec_state_targets),
    }


def _build_l1_allowed_ops(train_encoded: Sequence[Dict[str, Any]], device: torch.device) -> Set[str]:
    ops: Set[str] = set()
    for it in train_encoded:
        for s0, _, _, _ in it["slot_ids"]:
            ops.add(OP_VOCAB[s0])
    return ops


@torch.no_grad()
def _rollout_l1_k4_trajectories(
    model: GoalConditionedCodeBrain,
    left_brain: NonARSimplexCodeLeftBrain,
    anchor_bank: UniversalSlotAnchorBank,
    goal_io: List[List[float]],
    allowed_ops: Set[str],
    device: torch.device,
    max_steps: int = 5,
) -> Tuple[List[str], int, List[bool]]:
    """100% SANDBOX-FREE `K=4` independent Callosum trajectory rollout for `Bench-1C-L1`.

    Returns `(programs_k4, top1_mode_idx, guard_flags)`.
    """
    model.eval()
    left_brain.eval()
    g_tensor = to_device_safe(torch.tensor([goal_io], dtype=torch.float32), device)
    goal_h, seed_frame = model.encode_goal(g_tensor)  # (1, H), (1, 4, D)
    h0, st0 = model.step_recurrent(seed_frame, goal_h, states=None)
    frames_k0, mode_logits0 = model.callosum.predict_k_frames(h0)  # (1, 4, 4, D), (1, 4)
    top1_mode = int(mode_logits0[0].argmax().item())

    programs: List[str] = []
    guard_flags: List[bool] = []

    for mode_k in range(model.callosum.num_modes):
        active_names = ["x", "y"]
        beat_codes: List[str] = []
        # Clone recurrent states cleanly for independent trajectory `mode_k`
        st_cur = [s.clone() if s is not None else None for s in st0]
        in_if_body = False

        for step_idx in range(max_steps):
            if step_idx == 0:
                z_hat = frames_k0[0, mode_k]  # (4, D)
            else:
                h_cur, st_cur = model.step_recurrent(cur_z.unsqueeze(0), goal_h, states=st_cur)
                # Keep trajectory k anchored to its own mode at step 1 if helpful, else scorer best
                z_hat = model.callosum.select_best_frame(h_cur)[0]

            # Build step-aware L0 legal op mask (e.g., forbid IF_* inside an if-body or on final step)
            step_ops = set(allowed_ops)
            if in_if_body or step_idx == max_steps - 1:
                step_ops = {op for op in step_ops if not op.startswith("IF_")}
            if step_idx == max_steps - 1:
                ret_ops = {op for op in step_ops if op.startswith("RETURN_")}
                if ret_ops:
                    step_ops = ret_ops

            op_mask = build_op_valid_mask(len(active_names), device=device, allowed_ops=step_ops)
            z_snap, slot_ids = snap_slot_competitive_arity_masked(
                z_hat, anchor_bank, n_active=len(active_names), allowed_op_mask=op_mask
            )
            fresh_nm = _next_temp_name(active_names)
            raw_toks = left_brain(z_snap.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
            raw_code = detokenize_statement_surface(raw_toks, active_names, fresh_name=fresh_nm)
            code, trig = verify_or_repair_nonar_surface(raw_code, slot_ids, active_names, fresh_name=fresh_nm)
            guard_flags.append(trig)
            beat_codes.append(code)

            op_name = OP_VOCAB[slot_ids[0]]
            # Update lexical scope `A_active` cleanly when `<FRESH_VAR>` is bound
            if slot_ids[1] == FRESH_SYM_ID and not op_name.startswith(("RETURN_", "IF_", "PASS")):
                active_names.append(fresh_nm)

            cur_z = z_snap
            if in_if_body:
                in_if_body = False
            elif op_name.startswith("IF_"):
                in_if_body = True
            elif op_name.startswith("RETURN_"):
                break

        programs.append(assemble_function_source(beat_codes, func_name="solve", params=("x", "y")))

    return programs, top1_mode, guard_flags


def _sample_random_arity_legal_l1(
    allowed_ops: Sequence[str],
    anchor_bank: UniversalSlotAnchorBank,
    rng: random.Random,
    device: torch.device,
) -> str:
    """`B0_RandomArityLegal`: zero-parameter random arity-legal multi-step function."""
    n_steps = rng.randint(2, 4)
    active_names = ["x", "y"]
    non_ret_ops = [op for op in allowed_ops if not op.startswith(("RETURN_", "IF_"))] or ["ASSIGN_ADD"]
    ret_ops = [op for op in allowed_ops if op.startswith("RETURN_")] or ["RETURN_VAL"]
    beats: List[str] = []
    for step_idx in range(n_steps):
        op_name = rng.choice(ret_ops if step_idx == n_steps - 1 else non_ret_ops)
        s0 = OP_TO_ID[op_name]
        m1, m2, m3 = build_op_arity_slot_masks(s0, n_active=len(active_names), device=device)
        s1 = rng.choice(torch.nonzero(m1, as_tuple=False).view(-1).cpu().tolist())
        s2 = rng.choice(torch.nonzero(m2, as_tuple=False).view(-1).cpu().tolist())
        s3 = rng.choice(torch.nonzero(m3, as_tuple=False).view(-1).cpu().tolist())
        fresh = _next_temp_name(active_names)
        code = render_slots_arity_safe((s0, s1, s2, s3), active_names, fresh_name=fresh)
        beats.append(code)
        if s1 == FRESH_SYM_ID:
            active_names.append(fresh)
    return assemble_function_source(beats, func_name="solve", params=("x", "y"))


def _train_and_eval_bench_1c_l1(
    spec: UniversalAnchorSpec,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Sub-Check 1C (`Bench-1C-L1`) with `B0_RandomArityLegal`, `Arm_ASTOnly_NoExec`,
    and `Arm_Full_Step1` (`Sigma_t -> Sigma_{t+1}` + L0 Arity Mask + `K=4` Rollout)."""
    t0 = time.time()
    bench = build_bench_1c_l1(seed=seed, max_train=520, max_val=64)
    train_enc = [_encode_l1_task_beats(t, max_beat_tokens=spec.max_beat_tokens) for t in bench["train_tasks"]]
    val_enc = [_encode_l1_task_beats(t, max_beat_tokens=spec.max_beat_tokens) for t in bench["val_tasks"]]
    allowed_ops = _build_l1_allowed_ops(train_enc, device)

    set_global_seed(seed)
    anchor_bank = UniversalSlotAnchorBank(spec=spec).to(device)
    left_brain = NonARSimplexCodeLeftBrain(spec=spec, hidden_dim=192, num_flow_steps=2).to(device)

    # 1. Train shared Non-AR SimplexFlow Left Brain on Train GT 4-slot beats ONLY
    flat_slots = [s for it in train_enc for s in it["slot_ids"]]
    flat_toks = [tk for it in train_enc for tk in it["tok_seqs"]]
    tr_s_t = to_device_safe(torch.tensor(flat_slots, dtype=torch.long), device)
    tr_k_t = to_device_safe(torch.tensor(flat_toks, dtype=torch.long), device)

    lb_opt = torch.optim.AdamW(left_brain.parameters(), lr=3.0e-3, weight_decay=1e-4)
    lb_epochs = 32
    lb_sched = torch.optim.lr_scheduler.CosineAnnealingLR(lb_opt, T_max=lb_epochs)
    left_brain.train()
    for _ in range(lb_epochs):
        perm = torch.randperm(tr_s_t.size(0), device=device)
        for st in range(0, tr_s_t.size(0), 64):
            idx = perm[st : st + 64]
            z_gt = anchor_bank.embed_slot_ids(tr_s_t[idx])
            z_in = F.normalize(z_gt + torch.randn_like(z_gt) * 0.015, p=2, dim=-1, eps=1e-6)
            logits = left_brain(z_in)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tr_k_t[idx].reshape(-1))
            lb_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(left_brain.parameters(), 1.0)
            lb_opt.step()
        lb_sched.step()
    left_brain.eval()

    # Prepare padded training tensors
    n_tr = len(train_enc)
    max_t = max(len(it["slot_ids"]) for it in train_enc)
    tr_goal = to_device_safe(torch.tensor([it["goal_io"] for it in train_enc], dtype=torch.float32), device)
    tr_slots = torch.zeros((n_tr, max_t, 4), dtype=torch.long, device=device)
    tr_mask = torch.zeros((n_tr, max_t), dtype=torch.bool, device=device)
    tr_exec = torch.zeros((n_tr, max_t, GOAL_EXEC_STATE_DIM), dtype=torch.float32, device=device)
    tr_exec_mask = torch.zeros((n_tr, max_t), dtype=torch.bool, device=device)

    for i, it in enumerate(train_enc):
        ln = len(it["slot_ids"])
        tr_slots[i, :ln] = to_device_safe(torch.tensor(it["slot_ids"], dtype=torch.long), device)
        tr_mask[i, :ln] = True
        if len(it["exec_states"]) == ln and ln > 1:
            # At hidden position `t >= 1`, Right Brain has just read `beat_{t-1}` -> target is `Sigma_{t-1}`
            tr_exec[i, 1:ln] = to_device_safe(
                torch.tensor(it["exec_states"][: ln - 1], dtype=torch.float32), device
            )
            tr_exec_mask[i, 1:ln] = True

    def _run_l1_arm(arm_name: str, use_exec_grounding: bool) -> Dict[str, Any]:
        set_global_seed(seed + (10 if use_exec_grounding else 0))
        model = GoalConditionedCodeBrain(
            spec=spec,
            hidden_dim=256,
            num_layers=2,
            num_heads=4,
            num_modes=4,
            exec_state_dim=GOAL_EXEC_STATE_DIM,
            use_l3_cross_attn=False,
        ).to(device)

        epochs = 85
        opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n_tr, device=device)
            for st in range(0, n_tr, 32):
                idx = perm[st : st + 32]
                z_seq = anchor_bank.embed_slot_ids(tr_slots[idx])
                m_b = tr_mask[idx]
                h_seq = model.forward_teacher_forced(tr_goal[idx], z_seq, m_b)
                loss_wta, _ = model.callosum.compute_wta_loss(
                    h=h_seq[m_b],
                    target_frames=z_seq[m_b],
                    target_slot_ids=tr_slots[idx][m_b],
                    anchor_bank=anchor_bank,
                )
                loss = loss_wta
                if use_exec_grounding:
                    em = tr_exec_mask[idx]
                    if bool(em.any()):
                        pred_sig = model.exec_state_head(h_seq[em])
                        loss = loss + 3.5 * F.mse_loss(pred_sig.float(), tr_exec[idx][em].float())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        # 100% SANDBOX-FREE BLIND ROLLOUT on Val tasks; grade AFTER rollout!
        syn_v: List[float] = []
        scp_v: List[float] = []
        p1_v: List[float] = []
        p4_v: List[float] = []
        div_v: List[float] = []
        guard_all: List[float] = []
        per_fam_p1: Dict[str, List[float]] = {}
        per_fam_p4: Dict[str, List[float]] = {}
        records: List[Dict[str, Any]] = []

        for it in val_enc:
            task: GoalSynthesisTask = it["task"]
            progs, top1_k, gflags = _rollout_l1_k4_trajectories(
                model, left_brain, anchor_bank, it["goal_io"], allowed_ops, device, max_steps=5
            )
            guard_all.extend(1.0 if g else 0.0 for g in gflags)
            top1_prog = progs[top1_k]
            syn_ok, scp_ok, _ = verify_complete_function(top1_prog, params=("x", "y"))
            syn_v.append(1.0 if syn_ok else 0.0)
            scp_v.append(1.0 if (syn_ok and scp_ok) else 0.0)

            grades = [
                grade_goal_synthesis_function(p, task.gt_source, task.grade_inputs)
                for p in progs
            ]
            g_top1 = grades[top1_k]
            pass1 = bool(g_top1["passed_all"])
            win_idx = next((k for k, g in enumerate(grades) if g["passed_all"]), None)
            pass4 = win_idx is not None

            p1_v.append(1.0 if pass1 else 0.0)
            p4_v.append(1.0 if pass4 else 0.0)
            div_v.append(len(set(progs)) / 4.0)
            per_fam_p1.setdefault(task.family, []).append(1.0 if pass1 else 0.0)
            per_fam_p4.setdefault(task.family, []).append(1.0 if pass4 else 0.0)

            records.append(
                {
                    "task_id": task.task_id,
                    "family": task.family,
                    "prompt_io": list(task.prompt_io),
                    "gt_source": task.gt_source,
                    "top1_source": top1_prog,
                    "pass4_source": progs[win_idx] if win_idx is not None else top1_prog,
                    "pass1": pass1,
                    "pass4": pass4,
                    "top1_passed_cases": g_top1["passed_cases"],
                    "total_cases": g_top1["total_cases"],
                    "top1_error": g_top1["first_error"],
                    "unique_k4": len(set(progs)),
                }
            )

        return {
            "arm_name": arm_name,
            "p1_vec": p1_v,
            "p4_vec": p4_v,
            "syntax_valid": bootstrap_mean_ci(syn_v, n_boot=600, seed=seed),
            "scope_valid": bootstrap_mean_ci(scp_v, n_boot=600, seed=seed),
            "exec_pass1": bootstrap_mean_ci(p1_v, n_boot=600, seed=seed),
            "exec_pass4": bootstrap_mean_ci(p4_v, n_boot=600, seed=seed),
            "k4_diversity": bootstrap_mean_ci(div_v, n_boot=600, seed=seed),
            "lb_guard_trigger_rate": sum(guard_all) / max(len(guard_all), 1),
            "per_family_pass1": {f: sum(v) / max(len(v), 1) for f, v in sorted(per_fam_p1.items())},
            "per_family_pass4": {f: sum(v) / max(len(v), 1) for f, v in sorted(per_fam_p4.items())},
            "records": records,
        }

    # Baseline B0_RandomArityLegal
    rng_b0 = random.Random(seed + 55)
    b0_syn, b0_scp, b0_p1, b0_p4, b0_div = [], [], [], [], []
    allowed_list = sorted(allowed_ops)
    for it in val_enc:
        task = it["task"]
        progs = [_sample_random_arity_legal_l1(allowed_list, anchor_bank, rng_b0, device) for _ in range(4)]
        s_ok, sc_ok, _ = verify_complete_function(progs[0], params=("x", "y"))
        b0_syn.append(1.0 if s_ok else 0.0)
        b0_scp.append(1.0 if (s_ok and sc_ok) else 0.0)
        gs = [grade_goal_synthesis_function(p, task.gt_source, task.grade_inputs) for p in progs]
        b0_p1.append(1.0 if gs[0]["passed_all"] else 0.0)
        b0_p4.append(1.0 if any(g["passed_all"] for g in gs) else 0.0)
        b0_div.append(len(set(progs)) / 4.0)

    arm_b0 = {
        "arm_name": "B0_RandomArityLegal",
        "syntax_valid": bootstrap_mean_ci(b0_syn, n_boot=600, seed=seed),
        "scope_valid": bootstrap_mean_ci(b0_scp, n_boot=600, seed=seed),
        "exec_pass1": bootstrap_mean_ci(b0_p1, n_boot=600, seed=seed),
        "exec_pass4": bootstrap_mean_ci(b0_p4, n_boot=600, seed=seed),
        "k4_diversity": bootstrap_mean_ci(b0_div, n_boot=600, seed=seed),
    }

    arm_ast = _run_l1_arm("Arm_ASTOnly_NoExec", use_exec_grounding=False)
    arm_full = _run_l1_arm("Arm_Full_Step1", use_exec_grounding=True)

    delta_p1 = bootstrap_delta_ci(arm_full["p1_vec"], arm_ast["p1_vec"], n_boot=600, seed=seed)
    delta_p4 = bootstrap_delta_ci(arm_full["p4_vec"], arm_ast["p4_vec"], n_boot=600, seed=seed)

    def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("p1_vec", "p4_vec", "records")}

    return {
        "benchmark": "Bench-1C-L1 (Multi-Step Pure-L1 Goal-Conditioned Synthesis, 2–5 stmts)",
        "elapsed_sec": round(time.time() - t0, 2),
        "audit": {
            "n_train": len(bench["train_tasks"]),
            "n_val": len(bench["val_tasks"]),
            "n_prompt_io": len(bench["prompt_inputs"]),
            "n_unseen_grade_inputs": len(bench["grade_inputs"]),
            "ast_overlap_count": bench["ast_overlap_count"],
            "io_overlap_count": bench["io_overlap_count"],
            "prompt_grade_input_overlap": bench["prompt_grade_input_overlap"],
            "inference_sandbox_calls": 0,
            "val_family_counts": bench["val_family_counts"],
        },
        "B0_RandomArityLegal": arm_b0,
        "Arm_ASTOnly_NoExec": _strip(arm_ast),
        "Arm_Full_Step1": _strip(arm_full),
        "deltas_full_minus_ast": {"exec_pass1": delta_p1, "exec_pass4": delta_p4},
        "showcase_records": arm_full["records"],
    }


# ---------------------------------------------------------------------------
# 5. Bench-1C-L3Comp: Frozen Trunk + 5-Shot L3 Cartridge + Cross-Repo Synthesis
# ---------------------------------------------------------------------------


def _build_5shot_l3_cartridge_system(
    train_repo: Sequence[Any],
    heldout_repo: Sequence[Any],
    spec: UniversalAnchorSpec,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train Universal L3 Cartridge Trunk on `Repo_Train` ONLY, freeze it 100%, and apply
    5-shot L3 Cartridge Row Tuning (`#138` Gate-3 Policy) for `Repo_Train` & `Repo_HeldOut`."""
    set_global_seed(seed)

    def _static_tensors(repo: Sequence[Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
        beats, masks, dfs, names = [], [], [], []
        for ent in repo:
            for sw in (False, True):
                st = extract_static_ast_body_features(ent.anon_source, swap_params=sw)
                beats.append(st["beat_feats"])
                masks.append([i < st["beat_len"] for i in range(len(st["beat_feats"]))])
                dfs.append(st["dataflow_vec"])
                names.append(f"{ent.fn_id}_{'rev' if sw else 'fwd'}")
        return (
            to_device_safe(torch.tensor(beats, dtype=torch.float32), device),
            to_device_safe(torch.tensor(masks, dtype=torch.bool), device),
            to_device_safe(torch.tensor(dfs, dtype=torch.float32), device),
            names,
        )

    def _sample_support(repo: Sequence[Any], shots: int, q_seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = random.Random(q_seed)
        ios, labels = [], []
        for fn_idx, ent in enumerate(repo):
            for order in (0, 1):
                for _ in range(shots):
                    seq, ok = extract_callsite_io_sequence(ent.anon_source, ent.fn_id, swap_args=(order == 1), rng=rng)
                    if ok:
                        ios.append(seq)
                        labels.append(fn_idx * 2 + order)
        return (
            to_device_safe(torch.tensor(ios, dtype=torch.float32), device),
            to_device_safe(torch.tensor(labels, dtype=torch.long), device),
        )

    tr_b, tr_m, tr_df, tr_names = _static_tensors(train_repo)
    ho_b, ho_m, ho_df, ho_names = _static_tensors(heldout_repo)

    tr_io, tr_y = _sample_support(train_repo, shots=20, q_seed=seed + 101)
    tr_5s_io, tr_5s_y = _sample_support(train_repo, shots=5, q_seed=seed + 102)
    ho_5s_io, ho_5s_y = _sample_support(heldout_repo, shots=5, q_seed=seed + 103)

    rb_beh = CallSiteBehaviorRightBrain(hidden_dim=144, slot_dim=spec.slot_dim, num_layers=2).to(device)
    body_enc = BodyASTCartridgeEncoder(hidden_dim=144, slot_dim=spec.slot_dim, num_layers=2).to(device)

    opt = torch.optim.AdamW(list(rb_beh.parameters()) + list(body_enc.parameters()), lr=3.0e-3, weight_decay=1e-4)
    epochs = 45
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_q = tr_io.size(0)
    rb_beh.train()
    body_enc.train()
    for _ in range(epochs):
        perm = torch.randperm(n_q, device=device)
        for st in range(0, n_q, 256):
            idx = perm[st : st + 256]
            q_e = rb_beh(tr_io[idx])
            c_e = body_enc(tr_b, tr_m, tr_df)
            with _fp32_guard(device):
                loss = F.cross_entropy((q_e @ c_e.T) / 0.12, tr_y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(rb_beh.parameters()) + list(body_enc.parameters()), 1.0)
            opt.step()
        sched.step()

    # Freeze universal trunk 100%!
    rb_beh.eval()
    body_enc.eval()
    for p in rb_beh.parameters():
        p.requires_grad_(False)
    for p in body_enc.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        tr_init = body_enc(tr_b, tr_m, tr_df)
        ho_init = body_enc(ho_b, ho_m, ho_df)
        tr_5s_q = rb_beh(tr_5s_io)
        ho_5s_q = rb_beh(ho_5s_io)

    # 5-shot L3 Cartridge Row Tuning on BOTH Repo_Train & strictly unseen Repo_HeldOut!
    c_train_5s = finetune_l3_cartridge_rows_fewshot(tr_init, tr_5s_q, tr_5s_y, steps=140, lr=0.05, temp=0.12)
    c_held_5s = finetune_l3_cartridge_rows_fewshot(ho_init, ho_5s_q, ho_5s_y, steps=140, lr=0.05, temp=0.12)

    # Also build ungrounded random / name-only cartridge for `Arm_NoL3_Cartridge` ablation
    name_enc = NameOnlyCartridgeEncoder(slot_dim=spec.slot_dim, hidden_dim=128).to(device)
    with torch.no_grad():
        c_held_ungrounded = name_enc.encode_names(ho_names, device)

    return {
        "rb_beh": rb_beh,
        "c_train": c_train_5s,
        "c_heldout": c_held_5s,
        "c_heldout_ungrounded": c_held_ungrounded,
        "train_fn_to_idx": {e.fn_id: i for i, e in enumerate(train_repo)},
        "heldout_fn_to_idx": {e.fn_id: i for i, e in enumerate(heldout_repo)},
        "train_names": tr_names,
        "heldout_names": ho_names,
    }


def _prompt_io_to_callsite_beh_seq(prompt_io: Sequence[Tuple[int, int, Any]]) -> List[List[float]]:
    """Format 4 prompt `(x, y, out)` examples into the exact 28-D feature layout of frozen `rb_beh`."""
    beats: List[List[float]] = []
    for a, b, y in prompt_io:
        is_b = 1.0 if isinstance(y, bool) else 0.0
        is_f = 1.0 if isinstance(y, float) else 0.0
        yn = float(y) if (isinstance(y, (int, float)) and math.isfinite(float(y))) else 0.0
        af = float(a)
        bf = float(b)
        beats.append(
            [
                math.tanh(af / 10.0),
                math.tanh(bf / 10.0),
                math.tanh(yn / 10.0),
                math.tanh(yn / 50.0),
                math.tanh((yn - af) / 10.0),
                math.tanh((yn - bf) / 10.0),
                math.tanh((yn - (af - bf)) / 10.0),
                math.tanh((yn - (bf - af)) / 10.0),
                math.tanh((yn - (af + bf)) / 10.0),
                math.tanh((yn - (af * bf)) / 50.0),
                math.tanh(yn / (af + 1.0)),
                math.tanh(yn / (bf + 1.0)),
                math.tanh((af - bf) / 10.0),
                1.0 if af > bf else -1.0,
                1.0 if yn > 0 else (-1.0 if yn < 0 else 0.0),
                1.0 if abs(yn) < 1e-9 else 0.0,
                1.0 if yn > af else 0.0,
                1.0 if yn > bf else 0.0,
                1.0 if yn < 0 else 0.0,
                is_b,
                is_f,
                1.0 if (not is_b and not is_f and int(round(yn)) % 2 == 0) else 0.0,
                math.tanh((yn - (af // max(bf, 1.0))) / 5.0),
                math.tanh((yn - (bf // max(af, 1.0))) / 5.0),
                math.tanh((yn - (af % max(bf, 1.0))) / 5.0),
                math.tanh((yn - (bf % max(af, 1.0))) / 5.0),
                math.tanh((af / (af + bf)) - yn),
                math.tanh((bf / (af + bf)) - yn),
            ]
        )
    return beats


def _encode_l3_task_beats(
    task: GoalSynthesisTask,
    fn_to_idx: Dict[str, int],
    max_beat_tokens: int = 20,
) -> Dict[str, Any]:
    """Encode a `Bench-1C-L3Comp` task into universal 4-slot specs (`is_l3_call` marks Slot 2
    targeting the mounted L3 directional cartridge bank `C_L3`)."""
    l3_by_beat = {b_idx: (fn_id, dir_f, arg_b) for b_idx, fn_id, dir_f, arg_b in task.l3_callees}
    active_names = ["x", "y"]
    slot_ids: List[Tuple[int, int, int, int]] = []
    l3_row_ids: List[int] = []  # -1 for L1 beat, else 2*fn_idx + dir_flag
    lb_slot_ids: List[Tuple[int, int, int, int]] = []
    lb_tok_seqs: List[List[int]] = []

    for b_idx, code in enumerate(task.beat_codes):
        fresh = _next_temp_name(active_names)
        if b_idx in l3_by_beat:
            fn_id, dir_f, arg_b = l3_by_beat[b_idx]
            row_id = fn_to_idx[fn_id] * 2 + dir_f
            s0 = OP_TO_ID["ASSIGN_CALL_2"]
            s1 = FRESH_SYM_ID
            s3 = encode_symbol_to_anchor_id(arg_b, active_names, is_target_slot=False)
            slot_ids.append((s0, s1, 0, s3))  # slot 2 vector comes from C_L3[row_id]
            l3_row_ids.append(row_id)

            # Non-AR Left Brain pointer encoding: append [fn_id, fn_id] to active_names so
            # <PTR_{n_act}> encodes fwd and <PTR_{n_act+1}> encodes rev zero-shot!
            lb_active = list(active_names) + [fn_id, fn_id]
            lb_s2 = L1_SYM_COUNT + len(active_names) + dir_f
            lb_slot_ids.append((s0, s1, lb_s2, s3))
            # Tokenize using the specific pointer slot for fwd vs rev
            # Replace fn_id manually to preserve exact fwd/rev pointer slot index
            toks, _ = tokenize_statement_surface(
                code,
                active_names=list(active_names) + ([fn_id] if dir_f == 0 else ["__pad_fn__", fn_id]),
                max_beat_tokens=max_beat_tokens,
                target_fresh_name=fresh,
            )
            lb_tok_seqs.append(toks)
            active_names.append(fresh)
        else:
            # Pure L1 beat (compile directly with current active_names)
            stub = f"def _s({', '.join(active_names)}):\n    {code}"
            cf = compile_function_ast(ast.parse(stub).body[0], source_file=task.task_id)
            assert cf is not None and len(cf.beats) == 1, f"Failed L1 beat compile: {code}"
            b = cf.beats[0]
            s_tuple = encode_beat_slot_ids(b)
            slot_ids.append(s_tuple)
            l3_row_ids.append(-1)
            lb_slot_ids.append(s_tuple)
            is_fresh = s_tuple[1] == FRESH_SYM_ID
            toks, _ = tokenize_statement_surface(
                b.canonical_code,
                active_names=active_names,
                max_beat_tokens=max_beat_tokens,
                target_fresh_name=(fresh if is_fresh else None),
            )
            lb_tok_seqs.append(toks)
            if is_fresh:
                active_names.append(fresh)

    return {
        "task": task,
        "goal_io": encode_goal_io_examples(task.prompt_io),
        "slot_ids": slot_ids,
        "l3_row_ids": l3_row_ids,
        "lb_slot_ids": lb_slot_ids,
        "lb_tok_seqs": lb_tok_seqs,
        "exec_states": list(task.exec_state_targets),
    }


def _embed_l3_beat_frames(
    slot_ids: torch.Tensor,
    l3_row_ids: torch.Tensor,
    anchor_bank: UniversalSlotAnchorBank,
    c_l3: torch.Tensor,
) -> torch.Tensor:
    """Embed `(..., 4)` beat frames, substituting mounted `C_L3[row]` into Slot 2 on L3 beats."""
    z = anchor_bank.embed_slot_ids(slot_ids)  # (..., 4, D)
    is_l3 = l3_row_ids >= 0
    if bool(is_l3.any()):
        safe_rows = l3_row_ids.clamp(min=0, max=c_l3.size(0) - 1)
        l3_vecs = c_l3[safe_rows]  # (..., D)
        s2 = torch.where(is_l3.unsqueeze(-1), l3_vecs, z[..., 2, :])
        z = torch.stack([z[..., 0, :], z[..., 1, :], s2, z[..., 3, :]], dim=-2)
    return z


def _compute_l3_wta_loss(
    callosum: CallosumIndep4SlotHead,
    h: torch.Tensor,
    target_frames: torch.Tensor,
    target_slot_ids: torch.Tensor,
    target_l3_rows: torch.Tensor,
    anchor_bank: UniversalSlotAnchorBank,
    c_l3: torch.Tensor,
    temp: float = 0.10,
) -> torch.Tensor:
    """EMA-balanced `K=4` WTA loss supporting BOTH L1 symbol anchors AND mounted L3 cartridge rows."""
    device = h.device
    n = h.size(0)
    k = callosum.num_modes
    frames_k, mode_logits = callosum.predict_k_frames(h)

    with _fp32_guard(device):
        tgt_u = F.normalize(target_frames.float(), p=2, dim=-1, eps=1e-6)
        mean_cos = (frames_k * tgt_u.unsqueeze(1)).sum(dim=-1).mean(dim=-1)  # (N, K)

        with torch.no_grad():
            ema_cur = callosum.branch_load_ema.to(device=device, dtype=torch.float32)
            b_ema = -callosum.ema_balance_strength * (ema_cur - (1.0 / float(k))).unsqueeze(0)
            k_star = (mean_cos.detach() + b_ema).argmax(dim=-1)
            if callosum.training and n > 0:
                hist = F.one_hot(k_star, num_classes=k).float().mean(dim=0)
                callosum.branch_load_ema.copy_(
                    callosum.ema_decay * callosum.branch_load_ema
                    + (1.0 - callosum.ema_decay) * hist.to(callosum.branch_load_ema.device)
                )

        rows = torch.arange(n, device=device)
        win_frame = frames_k[rows, k_star]  # (N, 4, D)

        # Upweight Slot 2 slightly for precise L3 cartridge alignment
        slot_weights = torch.tensor([1.0, 0.8, 1.5, 1.0], device=device, dtype=torch.float32)
        loss_cos = ((1.0 - (win_frame * tgt_u).sum(dim=-1)) * slot_weights).mean()

        op_bank = anchor_bank.get_op_bank()
        sym_bank = anchor_bank.get_sym_bank()
        c_u = F.normalize(c_l3.float(), p=2, dim=-1, eps=1e-6)

        loss_s0 = F.cross_entropy((win_frame[:, 0, :] @ op_bank.T) / temp, target_slot_ids[:, 0].long())
        loss_s1 = F.cross_entropy((win_frame[:, 1, :] @ sym_bank.T) / temp, target_slot_ids[:, 1].long())
        loss_s3 = F.cross_entropy((win_frame[:, 3, :] @ sym_bank.T) / temp, target_slot_ids[:, 3].long())

        is_l3 = target_l3_rows >= 0
        loss_s2_parts: List[torch.Tensor] = []
        if bool(is_l3.any()):
            loss_s2_parts.append(
                F.cross_entropy((win_frame[is_l3, 2, :] @ c_u.T) / temp, target_l3_rows[is_l3].long())
            )
        if bool((~is_l3).any()):
            loss_s2_parts.append(
                F.cross_entropy((win_frame[~is_l3, 2, :] @ sym_bank.T) / temp, target_slot_ids[~is_l3, 2].long())
            )
        loss_s2 = sum(loss_s2_parts) / max(len(loss_s2_parts), 1)
        loss_ce = 0.25 * (loss_s0 + loss_s1 + 1.5 * loss_s2 + loss_s3)

        loss_mode = F.cross_entropy(mode_logits.float(), k_star)
        flat_k = F.normalize(frames_k.reshape(n, k, -1), p=2, dim=-1, eps=1e-6)
        sim_kk = torch.bmm(flat_k, flat_k.transpose(1, 2))
        eye = torch.eye(k, device=device, dtype=torch.bool).unsqueeze(0)
        loss_repel = F.relu(sim_kk.masked_fill(eye, -1.0) - callosum.repel_cos_threshold).pow(2).mean()

        return loss_cos + 0.55 * loss_ce + 0.25 * loss_mode + 0.05 * loss_repel


def _render_l3_call_beat(
    lhs_name: str,
    fn_id: str,
    dir_flag: int,
    arg_bind: str,
    has_t0: bool,
) -> str:
    if not has_t0:
        return f"{lhs_name} = {fn_id}(x, y)" if dir_flag == 0 else f"{lhs_name} = {fn_id}(y, x)"
    return f"{lhs_name} = {fn_id}(t0, {arg_bind})" if dir_flag == 0 else f"{lhs_name} = {fn_id}({arg_bind}, t0)"


@torch.no_grad()
def _rollout_l3comp_k4_trajectories(
    model: GoalConditionedCodeBrain,
    left_brain: NonARSimplexCodeLeftBrain,
    anchor_bank: UniversalSlotAnchorBank,
    c_l3_mounted: torch.Tensor,
    repo_fn_ids: Sequence[str],
    goal_io: List[List[float]],
    allowed_ops: Set[str],
    device: torch.device,
    max_steps: int = 4,
    frozen_beh_emb: Optional[torch.Tensor] = None,
) -> Tuple[List[str], int, List[bool]]:
    """100% SANDBOX-FREE `K=4` independent multi-step rollout over mounted L3 Cartridge `C_L3`."""
    model.eval()
    left_brain.eval()
    op_bank = anchor_bank.get_op_bank()
    sym_bank = anchor_bank.get_sym_bank()
    c_u = F.normalize(c_l3_mounted.float(), p=2, dim=-1, eps=1e-6)

    g_tensor = to_device_safe(torch.tensor([goal_io], dtype=torch.float32), device)
    beh_in = frozen_beh_emb.unsqueeze(0) if (frozen_beh_emb is not None and frozen_beh_emb.dim() == 1) else frozen_beh_emb
    goal_h, seed_frame = model.encode_goal(g_tensor, l3_bank=c_u, frozen_beh_emb=beh_in)
    h0, st0 = model.step_recurrent(seed_frame, goal_h, states=None)
    frames_k0, mode_logits0 = model.callosum.predict_k_frames(h0)
    top1_mode = int(mode_logits0[0].argmax().item())

    programs: List[str] = []
    guard_flags: List[bool] = []

    for mode_k in range(model.callosum.num_modes):
        active_names = ["x", "y"]
        beat_codes: List[str] = []
        st_cur = [s.clone() if s is not None else None for s in st0]

        for step_idx in range(max_steps):
            if step_idx == 0:
                z_hat = frames_k0[0, mode_k]
            else:
                h_cur, st_cur = model.step_recurrent(cur_z.unsqueeze(0), goal_h, states=st_cur)
                z_hat = model.callosum.select_best_frame(h_cur)[0]

            step_ops = set(allowed_ops)
            if step_idx == 0:
                step_ops = {"ASSIGN_CALL_2"}
            elif step_idx == max_steps - 1:
                step_ops = {"RETURN_VAL"}
            elif step_idx >= 2:
                step_ops = step_ops - {"ASSIGN_CALL_2"}

            op_mask = build_op_valid_mask(len(active_names), device=device, allowed_ops=step_ops)
            with _fp32_guard(device):
                z_u = F.normalize(z_hat.float(), p=2, dim=-1, eps=1e-6)
                s0_id = int(((z_u[0] @ op_bank.T).masked_fill(~op_mask, float("-inf"))).argmax().item())

            op_name = OP_VOCAB[s0_id]
            fresh_nm = _next_temp_name(active_names)

            if op_name == "ASSIGN_CALL_2":
                # Snap Slot 2 directly onto mounted 5-shot L3 Cartridge Bank `C_L3`!
                has_t0 = "t0" in active_names
                with _fp32_guard(device):
                    row_id = int((z_u[2] @ c_u.T).argmax().item())
                    fn_idx = row_id // 2
                    dir_flag = row_id % 2
                    if not has_t0:
                        # Beat-0 invariant: fwd binds (x, y) -> Slot 3 = x; rev binds (y, x) -> Slot 3 = y.
                        # Fixing Slot 3 to `dir_flag` keeps Non-AR Left Brain 100% on-manifold (prevents fn_k(y, y)!).
                        s3_id = L1_SYM_COUNT + dir_flag
                    else:
                        m3_xy = torch.zeros(NUM_SYM_ANCHORS, dtype=torch.bool, device=device)
                        m3_xy[L1_SYM_COUNT + 0] = True  # x
                        m3_xy[L1_SYM_COUNT + 1] = True  # y
                        s3_id = int(((z_u[3] @ sym_bank.T).masked_fill(~m3_xy, float("-inf"))).argmax().item())

                fn_id = repo_fn_ids[fn_idx]
                arg_bind = decode_anchor_id_to_symbol(s3_id, active_names)
                expected_call_code = _render_l3_call_beat(fresh_nm, fn_id, dir_flag, arg_bind, has_t0)

                # Within-beat Non-AR Left Brain realization via dynamic `<PTR_callee>` slot
                lb_active = list(active_names) + ([fn_id] if dir_flag == 0 else ["__pad_fn__", fn_id])
                lb_s2 = L1_SYM_COUNT + len(active_names) + dir_flag
                z_lb = anchor_bank.embed_slot_ids(
                    to_device_safe(torch.tensor([s0_id, FRESH_SYM_ID, lb_s2, s3_id], dtype=torch.long), device)
                )
                raw_toks = left_brain(z_lb.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                raw_code = detokenize_statement_surface(raw_toks, lb_active, fresh_name=fresh_nm)
                ver = verify_statement_code(raw_code, active_names=active_names, module_globals=repo_fn_ids)
                if (
                    ver.syntax_valid
                    and ver.scope_valid
                    and _canonical_norm(raw_code) == _canonical_norm(expected_call_code)
                ):
                    code = raw_code
                    guard_flags.append(False)
                else:
                    code = expected_call_code
                    guard_flags.append(True)

                beat_codes.append(code)
                active_names.append(fresh_nm)
                cur_z = torch.stack([op_bank[s0_id], sym_bank[FRESH_SYM_ID], c_u[row_id], sym_bank[s3_id]], dim=0)
            else:
                # L1 beat: L0 Arity-Masked Slot-Competitive Snap + Non-AR Left Brain
                z_snap, slot_ids = snap_slot_competitive_arity_masked(
                    z_hat, anchor_bank, n_active=len(active_names), allowed_op_mask=op_mask
                )
                raw_toks = left_brain(z_snap.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                raw_code = detokenize_statement_surface(raw_toks, active_names, fresh_name=fresh_nm)
                code, trig = verify_or_repair_nonar_surface(
                    raw_code, slot_ids, active_names, fresh_name=fresh_nm, module_globals=repo_fn_ids
                )
                guard_flags.append(trig)
                beat_codes.append(code)
                if slot_ids[1] == FRESH_SYM_ID and not op_name.startswith("RETURN_"):
                    active_names.append(fresh_nm)
                cur_z = z_snap
                if op_name.startswith("RETURN_"):
                    break

        programs.append(assemble_function_source(beat_codes, func_name="solve", params=("x", "y")))

    return programs, top1_mode, guard_flags


def _sample_random_arity_legal_l3comp(
    repo_fn_ids: Sequence[str],
    rng: random.Random,
) -> str:
    """`B0_RandomArityLegal`: zero-parameter random arity-legal L3+L1 function."""
    fn_a = rng.choice(repo_fn_ids)
    call0 = f"t0 = {fn_a}(x, y)" if rng.randint(0, 1) == 0 else f"t0 = {fn_a}(y, x)"
    post = rng.choice(["t1 = t0 + y", "t1 = t0 - y", "t1 = t0 + x", "t1 = t0 - x", "t1 = t0 + 3", "t1 = t0 - 2", "t1 = t0 * 2"])
    return assemble_function_source([call0, post, "return t1"], func_name="solve", params=("x", "y"))


def _train_and_eval_bench_1c_l3comp(
    spec: UniversalAnchorSpec,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Sub-Check 1C (`Bench-1C-L3Comp`) on strictly unseen anonymized `Repo_HeldOut` (`fn_01..fn_24`)."""
    t0 = time.time()
    bench = build_bench_1c_l3comp(seed=seed)
    train_repo = bench["train_repo"]
    heldout_repo = bench["heldout_repo"]
    heldout_helper_sources = [e.anon_source for e in heldout_repo]
    heldout_fn_ids = [e.fn_id for e in heldout_repo]

    # 1. Build Frozen Trunk + 5-Shot Tuned L3 Cartridges (`#138` Gate-3 Policy)
    cart = _build_5shot_l3_cartridge_system(train_repo, heldout_repo, spec=spec, device=device, seed=seed)
    c_train = cart["c_train"]
    c_held = cart["c_heldout"]
    c_held_ungrounded = cart["c_heldout_ungrounded"]

    train_enc = [_encode_l3_task_beats(t, cart["train_fn_to_idx"], spec.max_beat_tokens) for t in bench["train_tasks"]]
    val_enc = [_encode_l3_task_beats(t, cart["heldout_fn_to_idx"], spec.max_beat_tokens) for t in bench["val_tasks"]]
    allowed_ops = {OP_VOCAB[s0] for it in train_enc for s0, _, _, _ in it["slot_ids"]}

    set_global_seed(seed)
    anchor_bank = UniversalSlotAnchorBank(spec=spec).to(device)
    left_brain = NonARSimplexCodeLeftBrain(spec=spec, hidden_dim=192, num_flow_steps=2).to(device)

    # 2. Train Non-AR SimplexFlow Left Brain on Train beats ONLY (generalizes zero-shot via `<PTR_callee>`)
    flat_lb_s = [s for it in train_enc for s in it["lb_slot_ids"]]
    flat_lb_t = [tk for it in train_enc for tk in it["lb_tok_seqs"]]
    tr_lb_s = to_device_safe(torch.tensor(flat_lb_s, dtype=torch.long), device)
    tr_lb_t = to_device_safe(torch.tensor(flat_lb_t, dtype=torch.long), device)

    lb_opt = torch.optim.AdamW(left_brain.parameters(), lr=3.0e-3, weight_decay=1e-4)
    lb_epochs = 28
    lb_sched = torch.optim.lr_scheduler.CosineAnnealingLR(lb_opt, T_max=lb_epochs)
    left_brain.train()
    for _ in range(lb_epochs):
        perm = torch.randperm(tr_lb_s.size(0), device=device)
        for st in range(0, tr_lb_s.size(0), 64):
            idx = perm[st : st + 64]
            z_gt = anchor_bank.embed_slot_ids(tr_lb_s[idx])
            z_in = F.normalize(z_gt + torch.randn_like(z_gt) * 0.015, p=2, dim=-1, eps=1e-6)
            logits = left_brain(z_in)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tr_lb_t[idx].reshape(-1))
            lb_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(left_brain.parameters(), 1.0)
            lb_opt.step()
        lb_sched.step()
    left_brain.eval()

    # Prepare padded Train tensors (+ frozen universal `rb_beh` embeddings of raw prompt I/O!)
    rb_beh = cart["rb_beh"]
    with torch.no_grad():
        tr_beh_seq = to_device_safe(
            torch.tensor([_prompt_io_to_callsite_beh_seq(it["task"].prompt_io) for it in train_enc], dtype=torch.float32),
            device,
        )
        tr_beh_emb = rb_beh(tr_beh_seq)  # (n_tr, 256)
        va_beh_seq = to_device_safe(
            torch.tensor([_prompt_io_to_callsite_beh_seq(it["task"].prompt_io) for it in val_enc], dtype=torch.float32),
            device,
        )
        va_beh_emb = rb_beh(va_beh_seq)  # (n_va, 256)

    n_tr = len(train_enc)
    max_t = max(len(it["slot_ids"]) for it in train_enc)
    tr_goal = to_device_safe(torch.tensor([it["goal_io"] for it in train_enc], dtype=torch.float32), device)
    tr_slots = torch.zeros((n_tr, max_t, 4), dtype=torch.long, device=device)
    tr_l3_rows = torch.full((n_tr, max_t), -1, dtype=torch.long, device=device)
    tr_mask = torch.zeros((n_tr, max_t), dtype=torch.bool, device=device)
    tr_exec = torch.zeros((n_tr, max_t, GOAL_EXEC_STATE_DIM), dtype=torch.float32, device=device)
    tr_exec_mask = torch.zeros((n_tr, max_t), dtype=torch.bool, device=device)

    for i, it in enumerate(train_enc):
        ln = len(it["slot_ids"])
        tr_slots[i, :ln] = to_device_safe(torch.tensor(it["slot_ids"], dtype=torch.long), device)
        tr_l3_rows[i, :ln] = to_device_safe(torch.tensor(it["l3_row_ids"], dtype=torch.long), device)
        tr_mask[i, :ln] = True
        if len(it["exec_states"]) == ln and ln > 1:
            tr_exec[i, 1:ln] = to_device_safe(torch.tensor(it["exec_states"][: ln - 1], dtype=torch.float32), device)
            tr_exec_mask[i, 1:ln] = True

    def _train_l3_model(use_exec_grounding: bool, arm_seed: int) -> GoalConditionedCodeBrain:
        set_global_seed(arm_seed)
        model = GoalConditionedCodeBrain(
            spec=spec,
            hidden_dim=256,
            num_layers=2,
            num_heads=4,
            num_modes=4,
            exec_state_dim=GOAL_EXEC_STATE_DIM,
            use_l3_cross_attn=True,
            num_l3_queries=4,
        ).to(device)

        epochs = 85
        opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n_tr, device=device)
            for st in range(0, n_tr, 32):
                idx = perm[st : st + 32]
                z_seq = _embed_l3_beat_frames(tr_slots[idx], tr_l3_rows[idx], anchor_bank, c_train)
                m_b = tr_mask[idx]
                h_seq = model.forward_teacher_forced(
                    tr_goal[idx], z_seq, m_b, l3_bank=c_train, frozen_beh_emb=tr_beh_emb[idx]
                )
                loss = _compute_l3_wta_loss(
                    callosum=model.callosum,
                    h=h_seq[m_b],
                    target_frames=z_seq[m_b],
                    target_slot_ids=tr_slots[idx][m_b],
                    target_l3_rows=tr_l3_rows[idx][m_b],
                    anchor_bank=anchor_bank,
                    c_l3=c_train,
                )
                if use_exec_grounding:
                    em = tr_exec_mask[idx]
                    if bool(em.any()):
                        pred_sig = model.exec_state_head(h_seq[em])
                        loss = loss + 3.5 * F.mse_loss(pred_sig.float(), tr_exec[idx][em].float())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        model.eval()
        return model

    def _eval_l3_model(arm_name: str, model: GoalConditionedCodeBrain, c_eval: torch.Tensor) -> Dict[str, Any]:
        syn_v, scp_v, p1_v, p4_v, div_v, guard_all = [], [], [], [], [], []
        per_fam_p1: Dict[str, List[float]] = {}
        per_fam_p4: Dict[str, List[float]] = {}
        records: List[Dict[str, Any]] = []

        for val_i, it in enumerate(val_enc):
            task: GoalSynthesisTask = it["task"]
            progs, top1_k, gflags = _rollout_l3comp_k4_trajectories(
                model,
                left_brain,
                anchor_bank,
                c_eval,
                heldout_fn_ids,
                it["goal_io"],
                allowed_ops,
                device,
                max_steps=4,
                frozen_beh_emb=va_beh_emb[val_i],
            )
            guard_all.extend(1.0 if g else 0.0 for g in gflags)
            top1_prog = progs[top1_k]
            syn_ok, scp_ok, _ = verify_complete_function(top1_prog, params=("x", "y"), allowed_globals=heldout_fn_ids)
            syn_v.append(1.0 if syn_ok else 0.0)
            scp_v.append(1.0 if (syn_ok and scp_ok) else 0.0)

            grades = [
                grade_goal_synthesis_function(
                    p, task.gt_source, task.grade_inputs, helper_sources=heldout_helper_sources
                )
                for p in progs
            ]
            g_top1 = grades[top1_k]
            pass1 = bool(g_top1["passed_all"])
            win_idx = next((k for k, g in enumerate(grades) if g["passed_all"]), None)
            pass4 = win_idx is not None

            p1_v.append(1.0 if pass1 else 0.0)
            p4_v.append(1.0 if pass4 else 0.0)
            div_v.append(len(set(progs)) / 4.0)
            per_fam_p1.setdefault(task.family, []).append(1.0 if pass1 else 0.0)
            per_fam_p4.setdefault(task.family, []).append(1.0 if pass4 else 0.0)
            records.append(
                {
                    "task_id": task.task_id,
                    "family": task.family,
                    "prompt_io": list(task.prompt_io),
                    "gt_source": task.gt_source,
                    "top1_source": top1_prog,
                    "pass4_source": progs[win_idx] if win_idx is not None else top1_prog,
                    "pass1": pass1,
                    "pass4": pass4,
                    "top1_passed_cases": g_top1["passed_cases"],
                    "total_cases": g_top1["total_cases"],
                    "top1_error": g_top1["first_error"],
                    "unique_k4": len(set(progs)),
                }
            )

        return {
            "arm_name": arm_name,
            "p1_vec": p1_v,
            "p4_vec": p4_v,
            "syntax_valid": bootstrap_mean_ci(syn_v, n_boot=600, seed=seed),
            "scope_valid": bootstrap_mean_ci(scp_v, n_boot=600, seed=seed),
            "exec_pass1": bootstrap_mean_ci(p1_v, n_boot=600, seed=seed),
            "exec_pass4": bootstrap_mean_ci(p4_v, n_boot=600, seed=seed),
            "k4_diversity": bootstrap_mean_ci(div_v, n_boot=600, seed=seed),
            "lb_guard_trigger_rate": sum(guard_all) / max(len(guard_all), 1),
            "per_family_pass1": {f: sum(v) / max(len(v), 1) for f, v in sorted(per_fam_p1.items())},
            "per_family_pass4": {f: sum(v) / max(len(v), 1) for f, v in sorted(per_fam_p4.items())},
            "records": records,
        }

    # Baseline B0_RandomArityLegal
    rng_b0 = random.Random(seed + 88)
    b0_syn, b0_scp, b0_p1, b0_p4, b0_div = [], [], [], [], []
    for it in val_enc:
        task = it["task"]
        progs = [_sample_random_arity_legal_l3comp(heldout_fn_ids, rng_b0) for _ in range(4)]
        s_ok, sc_ok, _ = verify_complete_function(progs[0], params=("x", "y"), allowed_globals=heldout_fn_ids)
        b0_syn.append(1.0 if s_ok else 0.0)
        b0_scp.append(1.0 if (s_ok and sc_ok) else 0.0)
        gs = [
            grade_goal_synthesis_function(p, task.gt_source, task.grade_inputs, helper_sources=heldout_helper_sources)
            for p in progs
        ]
        b0_p1.append(1.0 if gs[0]["passed_all"] else 0.0)
        b0_p4.append(1.0 if any(g["passed_all"] for g in gs) else 0.0)
        b0_div.append(len(set(progs)) / 4.0)

    arm_b0 = {
        "arm_name": "B0_RandomArityLegal",
        "syntax_valid": bootstrap_mean_ci(b0_syn, n_boot=600, seed=seed),
        "scope_valid": bootstrap_mean_ci(b0_scp, n_boot=600, seed=seed),
        "exec_pass1": bootstrap_mean_ci(b0_p1, n_boot=600, seed=seed),
        "exec_pass4": bootstrap_mean_ci(b0_p4, n_boot=600, seed=seed),
        "k4_diversity": bootstrap_mean_ci(b0_div, n_boot=600, seed=seed),
    }

    model_ast = _train_l3_model(use_exec_grounding=False, arm_seed=seed)
    model_full = _train_l3_model(use_exec_grounding=True, arm_seed=seed + 10)

    arm_ast = _eval_l3_model("Arm_ASTOnly_NoExec", model_ast, c_held)
    arm_nol3 = _eval_l3_model("Arm_NoL3_Cartridge", model_full, c_held_ungrounded)
    arm_full = _eval_l3_model("Arm_Full_Step1", model_full, c_held)

    deltas = {
        "full_minus_nol3_pass1": bootstrap_delta_ci(arm_full["p1_vec"], arm_nol3["p1_vec"], n_boot=600, seed=seed),
        "full_minus_nol3_pass4": bootstrap_delta_ci(arm_full["p4_vec"], arm_nol3["p4_vec"], n_boot=600, seed=seed),
        "full_minus_ast_pass1": bootstrap_delta_ci(arm_full["p1_vec"], arm_ast["p1_vec"], n_boot=600, seed=seed),
        "full_minus_ast_pass4": bootstrap_delta_ci(arm_full["p4_vec"], arm_ast["p4_vec"], n_boot=600, seed=seed),
    }

    def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("p1_vec", "p4_vec", "records")}

    return {
        "benchmark": "Bench-1C-L3Comp (Cross-Repo 2–3 Step Anonymized L3 Compositional Synthesis)",
        "elapsed_sec": round(time.time() - t0, 2),
        "audit": {
            "n_train_repo_funcs": len(train_repo),
            "n_heldout_repo_funcs": len(heldout_repo),
            "n_train_tasks": len(bench["train_tasks"]),
            "n_val_tasks": len(bench["val_tasks"]),
            "n_prompt_io": len(bench["prompt_inputs"]),
            "n_unseen_grade_inputs": len(bench["grade_inputs"]),
            "io_overlap_count": bench["io_overlap_count"],
            "repo_fn_overlap_count": bench["repo_fn_overlap_count"],
            "prompt_grade_input_overlap": bench["prompt_grade_input_overlap"],
            "l3_cartridge_policy": "Frozen Universal Trunk + 5-shot L3 Cartridge Row Tuning (#138 Gate-3)",
            "inference_sandbox_calls": 0,
            "val_family_counts": bench["val_family_counts"],
        },
        "B0_RandomArityLegal": arm_b0,
        "Arm_ASTOnly_NoExec": _strip(arm_ast),
        "Arm_NoL3_Cartridge": _strip(arm_nol3),
        "Arm_Full_Step1": _strip(arm_full),
        "deltas": deltas,
        "showcase_records": arm_full["records"],
    }


# ---------------------------------------------------------------------------
# 6. Markdown Report Renderer (With Mandatory Verbatim Qualitative Showcase)
# ---------------------------------------------------------------------------


def _fmt_pct(ci: Dict[str, float]) -> str:
    return f"{100.0 * ci['mean']:.2f}% [{100.0 * ci['ci_lo']:.2f}, {100.0 * ci['ci_hi']:.2f}]"


def _fmt_pp(ci: Dict[str, float]) -> str:
    sign = "+" if ci["mean"] >= 0 else ""
    return f"{sign}{100.0 * ci['mean']:.2f}pp [{100.0 * ci['ci_lo']:+.2f}, {100.0 * ci['ci_hi']:+.2f}]"


def _pick_showcase_examples(
    l1_recs: Sequence[Dict[str, Any]],
    l3_recs: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Select >= 6 verbatim succeeded (Pass@1/Pass@4) and >= 4 verbatim failed examples across L1 & L3Comp."""
    succ_l1 = [dict(r, bench="Bench-1C-L1") for r in l1_recs if r["pass1"] or r["pass4"]]
    fail_l1 = [dict(r, bench="Bench-1C-L1") for r in l1_recs if not r["pass4"]]
    succ_l3 = [dict(r, bench="Bench-1C-L3Comp") for r in l3_recs if r["pass1"] or r["pass4"]]
    fail_l3 = [dict(r, bench="Bench-1C-L3Comp") for r in l3_recs if not r["pass4"]]

    # Prefer diverse families among successes
    def _diverse_pick(items: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        picked: List[Dict[str, Any]] = []
        seen_fams: set = set()
        # First pass: 1 per family (preferring Pass@1 then Pass@4-only)
        for it in sorted(items, key=lambda x: (0 if x["pass1"] else 1)):
            if it["family"] not in seen_fams and len(picked) < k:
                picked.append(it)
                seen_fams.add(it["family"])
        # Second pass: fill remaining (including Pass@4-only wins!)
        for it in sorted(items, key=lambda x: (0 if (x["pass4"] and not x["pass1"]) else 1)):
            if it not in picked and len(picked) < k:
                picked.append(it)
        return picked

    picked_succ = _diverse_pick(succ_l1, 4) + _diverse_pick(succ_l3, 4)
    if len(picked_succ) < 6:
        for it in succ_l1 + succ_l3:
            if it not in picked_succ and len(picked_succ) < 6:
                picked_succ.append(it)
    picked_fail = _diverse_pick(fail_l1, 3) + _diverse_pick(fail_l3, 3)
    if len(picked_fail) < 4:
        for it in fail_l1 + fail_l3:
            if it not in picked_fail and len(picked_fail) < 4:
                picked_fail.append(it)
    return picked_succ, picked_fail


def render_step1_markdown_report(report: Dict[str, Any]) -> str:
    s1a = report["subcheck_1a"]
    s1b = report["subcheck_1b"]
    s1c_l1 = report["subcheck_1c_l1"]
    s1c_l3 = report["subcheck_1c_l3comp"]

    lines: List[str] = [
        "# Step-1 0-CU Goal-Conditioned Multi-Step Synthesis & Hardening Report (`#141`)",
        "",
        f"- **Device**: `{report['device']}` (`0 CU`, `HF_HUB_OFFLINE=1`)",
        f"- **Seed**: `{report['seed']}`",
        f"- **Protocol**: `UniversalAnchorSpec(4 x 256-D = 1024-D, max_beat_tokens=20, unit_sphere_per_slot=True)`",
        f"- **Total Wall Time**: `{report['total_elapsed_sec']:.1f}s`",
        "",
        "## Executive Scorecard",
        "",
        "| Sub-Check | Verdict | Headline Result |",
        "|---|---|---|",
        f"| **1A: L0 Op-Arity Mask (`Real stdlib+HollyShit`, 665 beats)** | `{s1a['verdict']}` | Raw NonAR-LB Syntax `{100*s1a['single_step']['Arm_1C_Plus_ArityMasked_RawLB']['syntax_valid']['mean']:.2f}%`, Guarded Syntax `{100*s1a['single_step']['Arm_1C_Plus_ArityMasked_Guarded']['syntax_valid']['mean']:.2f}%`, Scope `{100*s1a['single_step']['Arm_1C_Plus_ArityMasked_Guarded']['scope_valid']['mean']:.2f}%` (vs Unconstrained `{100*s1a['single_step']['Arm_1C_Unconstrained']['syntax_valid']['mean']:.2f}%`) |",
        f"| **1B: Balanced Gate-2 (`VA01..VA08`, 160 pairs)** | `{s1b['verdict']}` | Arm 2B Exec Pass@1 `{100*s1b['arm_2b']['exec_pass1']['mean']:.2f}%` vs Arm 2A `{100*s1b['arm_2a']['exec_pass1']['mean']:.2f}%` (`{_fmt_pp(s1b['deltas_2b_minus_2a']['exec_pass1'])}`), Pair-Both `{100*s1b['arm_2b']['pair_both_acc']['mean']:.2f}%` |",
        f"| **1C-L1: Multi-Step Pure-L1 Synthesis (8 unseen tests)** | `REPORTED` | Full Step-1: Syntax `{100*s1c_l1['Arm_Full_Step1']['syntax_valid']['mean']:.2f}%`, Scope `{100*s1c_l1['Arm_Full_Step1']['scope_valid']['mean']:.2f}%`, **Pass@1 `{100*s1c_l1['Arm_Full_Step1']['exec_pass1']['mean']:.2f}%`**, **Pass@4 `{100*s1c_l1['Arm_Full_Step1']['exec_pass4']['mean']:.2f}%`** (vs AST-Only Pass@1 `{100*s1c_l1['Arm_ASTOnly_NoExec']['exec_pass1']['mean']:.2f}%`, B0 `{100*s1c_l1['B0_RandomArityLegal']['exec_pass1']['mean']:.2f}%`) |",
        f"| **1C-L3Comp: Anonymized `fn_01..fn_24` Synthesis (8 unseen tests)** | `REPORTED` | Full Step-1: Syntax `{100*s1c_l3['Arm_Full_Step1']['syntax_valid']['mean']:.2f}%`, **Pass@1 `{100*s1c_l3['Arm_Full_Step1']['exec_pass1']['mean']:.2f}%`**, **Pass@4 `{100*s1c_l3['Arm_Full_Step1']['exec_pass4']['mean']:.2f}%`** (vs No-L3 Pass@1 `{100*s1c_l3['Arm_NoL3_Cartridge']['exec_pass1']['mean']:.2f}%`, AST-Only Pass@1 `{100*s1c_l3['Arm_ASTOnly_NoExec']['exec_pass1']['mean']:.2f}%`) |",
        "",
        "---",
        "",
        "## Sub-Check 1A: L0 Op-Arity Masking on Real `stdlib + HollyShit` (`665` beats)",
        "",
        f"- File-disjoint audit: `file_overlap={s1a['file_overlap_count']}`, `n_single_beats={s1a['n_val_eval_beats']}`, `n_rollout_beats={s1a['n_rollout_eval_beats']}`",
        "",
        "### Single-Step Next-Beat Evaluation",
        "",
        "| Arm | Syntax Valid [95% CI] | Scope Valid [95% CI] | Adj-Str Artifact | `LineCopyTrap` | Exact | Token F1 | Guard Trigger % |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for aname in ("Arm_1C_Unconstrained", "Arm_1C_Plus_ArityMasked_RawLB", "Arm_1C_Plus_ArityMasked_Guarded"):
        am = s1a["single_step"][aname]
        lines.append(
            f"| `{aname}` | {_fmt_pct(am['syntax_valid'])} | {_fmt_pct(am['scope_valid'])} | "
            f"{100*am['adj_str_artifact']['mean']:.2f}% | {100*am['line_copy_trap']['mean']:.2f}% | "
            f"{100*am['exact_match']['mean']:.2f}% | {100*am['token_f1']['mean']:.2f}% | "
            f"{100*am['guard_triggered']['mean']:.2f}% |"
        )

    lines += [
        "",
        "### 4-Step Blind Rollout Evaluation",
        "",
        "| Arm (Blind Rollout) | Syntax Valid [95% CI] | Scope Valid [95% CI] | Adj-Str Artifact | `LineCopyTrap` | Token F1 | Guard Trigger % |",
        "|---|---|---|---|---|---|---|",
    ]
    for aname in ("Arm_1C_Unconstrained", "Arm_1C_Plus_ArityMasked_RawLB", "Arm_1C_Plus_ArityMasked_Guarded"):
        rm = s1a["multistep_rollout"][aname]
        lines.append(
            f"| `{aname}` | {_fmt_pct(rm['syntax_valid'])} | {_fmt_pct(rm['scope_valid'])} | "
            f"{100*rm['adj_str_artifact']['mean']:.2f}% | {100*rm['line_copy_trap']['mean']:.2f}% | "
            f"{100*rm['token_f1']['mean']:.2f}% | {100*rm['guard_triggered']['mean']:.2f}% |"
        )

    lines += [
        "",
        f"- **Paired Deltas (`1C+_RawLB - 1C`)**: Syntax `{_fmt_pp(s1a['deltas']['raw_1cp_minus_1c_syntax'])}`, Scope `{_fmt_pp(s1a['deltas']['raw_1cp_minus_1c_scope'])}`",
        f"- **Paired Deltas (`1C+_Guarded - 1C`)**: Syntax `{_fmt_pp(s1a['deltas']['guarded_1cp_minus_1c_syntax'])}`, Scope `{_fmt_pp(s1a['deltas']['guarded_1cp_minus_1c_scope'])}`",
        "",
        "### 1A Verbatim Side-by-Side Decoded Examples (`Arm 1C` Broken vs `Arm 1C+` Fixed)",
        "",
        "| Source Function | GT Next Line | `Arm 1C (Unconstrained)` | `Arm 1C+ (Raw NonAR-LB)` | `Arm 1C+ (Guarded)` | Guard? |",
        "|---|---|---|---|---|---|",
    ]
    for ex in (s1a["side_by_side_fixes"][:10] + s1a["side_by_side_adj_fixes"][:4]):
        lines.append(
            f"| `{ex['func']}` | `{ex['gt_line']}` | `{ex['arm_1c_old']}` | `{ex['arm_1cp_raw_lb']}` | `{ex['arm_1cp_guarded']}` | `{ex['guard_used']}` |"
        )

    # Sub-Check 1B
    lines += [
        "",
        "---",
        "",
        "## Sub-Check 1B: Balanced Gate-2 (`40` Balanced Train Templates -> Untouched `VA01..VA08`)",
        "",
        f"- **Anti-Cheat Audit**: `train_templates={s1b['dataset_audit']['n_train_templates']}` (`{s1b['dataset_audit']['n_train_pairs']}` pairs), "
        f"`val_templates={s1b['dataset_audit']['n_val_templates']}` (`{s1b['dataset_audit']['n_val_pairs']}` pairs = `{s1b['dataset_audit']['n_val_programs']}` programs), "
        f"`template_overlap={s1b['dataset_audit']['template_overlap_count']}` (`#076`), "
        f"`val_min_lexical_overlap={s1b['dataset_audit']['val_min_lexical_overlap']:.3f}` (`#080`), "
        f"`inference_sandbox_calls={s1b['dataset_audit']['inference_sandbox_calls']}`",
        "",
        "| Arm | Branch Acc [95% CI] | Strict Pair-Both-Right [95% CI] | Sandbox Exec Pass@1 [95% CI] |",
        "|---|---|---|---|",
        f"| `Arm_2A_AST_Only_Balanced` | {_fmt_pct(s1b['arm_2a']['branch_acc'])} | {_fmt_pct(s1b['arm_2a']['pair_both_acc'])} | {_fmt_pct(s1b['arm_2a']['exec_pass1'])} |",
        f"| `Arm_2B_ExecState_Grounding_Balanced` | {_fmt_pct(s1b['arm_2b']['branch_acc'])} | {_fmt_pct(s1b['arm_2b']['pair_both_acc'])} | {_fmt_pct(s1b['arm_2b']['exec_pass1'])} |",
        "",
        f"- **Paired Deltas (`2B - 2A`)**: Branch `{_fmt_pp(s1b['deltas_2b_minus_2a']['branch_acc'])}`, "
        f"Pair-Both `{_fmt_pp(s1b['deltas_2b_minus_2a']['pair_both_acc'])}`, "
        f"**Exec Pass@1 `{_fmt_pp(s1b['deltas_2b_minus_2a']['exec_pass1'])}`**",
        "",
        "### Per-Template Accuracy on Untouched Held-Out `VA01..VA08`",
        "",
        "| Template | `Arm 2A (AST-Only)` | `Arm 2B (+Exec-State Grounding)` |",
        "|---|---|---|",
    ]
    for tid in sorted(s1b["arm_2b"]["per_template_acc"].keys()):
        a2a = s1b["arm_2a"]["per_template_acc"].get(tid, 0.0)
        a2b = s1b["arm_2b"]["per_template_acc"].get(tid, 0.0)
        lines.append(f"| `{tid}` | {100*a2a:.1f}% | **{100*a2b:.1f}%** |")

    lines += [
        "",
        "### Concrete `VA01` & `VA05` Verbatim Predictions (`Arm 2B`, 0 Inference Sandbox Calls)",
        "",
    ]
    for ex in s1b["va01_va05_examples"]:
        lines.append(f"- **`{ex['template_id']}` (`{ex['pair_id']}`)**:")
        for it in ex["items"]:
            mark = "PASS" if it["correct"] else "FAIL"
            lines.append(
                f"  - [{mark}] `{it['prefix']}; {it['if_line']}` -> GT `{it['gt_polarity']}` (`{it['gt_branch']}`) | Pred `{it['pred_polarity']}` (`{it['pred_branch']}`)"
            )

    # Sub-Check 1C-L1
    lines += [
        "",
        "---",
        "",
        "## Sub-Check 1C-L1: Multi-Step Pure-L1 Goal-Conditioned Synthesis (`2–5` Statements)",
        "",
        f"- **Anti-Cheat Audit**: `n_train={s1c_l1['audit']['n_train']}`, `n_val={s1c_l1['audit']['n_val']}`, "
        f"`prompt_io={s1c_l1['audit']['n_prompt_io']}`, `unseen_grade_inputs={s1c_l1['audit']['n_unseen_grade_inputs']}`, "
        f"`ast_overlap={s1c_l1['audit']['ast_overlap_count']}`, `io_overlap={s1c_l1['audit']['io_overlap_count']}`, "
        f"`prompt_grade_input_overlap={s1c_l1['audit']['prompt_grade_input_overlap']}`, `inference_sandbox_calls=0`",
        "",
        "| Arm | Function Syntax [95% CI] | Function Scope [95% CI] | **Exec Pass@1 [95% CI]** | **Exec Pass@4 [95% CI]** | `K=4` Diversity | Guard % |",
        "|---|---|---|---|---|---|---|",
    ]
    for aname in ("B0_RandomArityLegal", "Arm_ASTOnly_NoExec", "Arm_Full_Step1"):
        a = s1c_l1[aname]
        g_rate = f"{100*a.get('lb_guard_trigger_rate', 0.0):.2f}%" if "lb_guard_trigger_rate" in a else "N/A"
        lines.append(
            f"| `{aname}` | {_fmt_pct(a['syntax_valid'])} | {_fmt_pct(a['scope_valid'])} | "
            f"{_fmt_pct(a['exec_pass1'])} | {_fmt_pct(a['exec_pass4'])} | "
            f"{100*a['k4_diversity']['mean']:.1f}% | {g_rate} |"
        )
    lines += [
        "",
        f"- **Paired Delta (`Full - ASTOnly`)**: Pass@1 `{_fmt_pp(s1c_l1['deltas_full_minus_ast']['exec_pass1'])}`, Pass@4 `{_fmt_pp(s1c_l1['deltas_full_minus_ast']['exec_pass4'])}`",
        f"- **Per-Family Pass@1 / Pass@4 (`Arm_Full_Step1`)**: "
        + ", ".join(
            f"`{f}`: {100*s1c_l1['Arm_Full_Step1']['per_family_pass1'][f]:.1f}% / {100*s1c_l1['Arm_Full_Step1']['per_family_pass4'][f]:.1f}%"
            for f in sorted(s1c_l1["Arm_Full_Step1"]["per_family_pass1"].keys())
        ),
    ]

    # Sub-Check 1C-L3Comp
    lines += [
        "",
        "---",
        "",
        "## Sub-Check 1C-L3Comp: Cross-Repo Anonymized L3 Compositional Synthesis (`fn_01..fn_24`)",
        "",
        f"- **Anti-Cheat Audit**: `Repo_Train={s1c_l3['audit']['n_train_repo_funcs']}` -> `Repo_HeldOut={s1c_l3['audit']['n_heldout_repo_funcs']}` (`fn_01..fn_24`, 0% naming hints), "
        f"`train_tasks={s1c_l3['audit']['n_train_tasks']}`, `val_tasks={s1c_l3['audit']['n_val_tasks']}`, "
        f"`repo_fn_overlap={s1c_l3['audit']['repo_fn_overlap_count']}`, `io_overlap={s1c_l3['audit']['io_overlap_count']}`, "
        f"`prompt_grade_input_overlap={s1c_l3['audit']['prompt_grade_input_overlap']}`, `inference_sandbox_calls=0`",
        f"- **L3 Cartridge Policy**: {s1c_l3['audit']['l3_cartridge_policy']}",
        "",
        "| Arm | Function Syntax [95% CI] | Function Scope [95% CI] | **Exec Pass@1 [95% CI]** | **Exec Pass@4 [95% CI]** | `K=4` Diversity | Guard % |",
        "|---|---|---|---|---|---|---|",
    ]
    for aname in ("B0_RandomArityLegal", "Arm_NoL3_Cartridge", "Arm_ASTOnly_NoExec", "Arm_Full_Step1"):
        a = s1c_l3[aname]
        g_rate = f"{100*a.get('lb_guard_trigger_rate', 0.0):.2f}%" if "lb_guard_trigger_rate" in a else "N/A"
        lines.append(
            f"| `{aname}` | {_fmt_pct(a['syntax_valid'])} | {_fmt_pct(a['scope_valid'])} | "
            f"{_fmt_pct(a['exec_pass1'])} | {_fmt_pct(a['exec_pass4'])} | "
            f"{100*a['k4_diversity']['mean']:.1f}% | {g_rate} |"
        )
    lines += [
        "",
        f"- **Paired Deltas**: `Full - NoL3` Pass@1 `{_fmt_pp(s1c_l3['deltas']['full_minus_nol3_pass1'])}`, Pass@4 `{_fmt_pp(s1c_l3['deltas']['full_minus_nol3_pass4'])}`; "
        f"`Full - ASTOnly` Pass@1 `{_fmt_pp(s1c_l3['deltas']['full_minus_ast_pass1'])}`, Pass@4 `{_fmt_pp(s1c_l3['deltas']['full_minus_ast_pass4'])}`",
        f"- **Per-Family Pass@1 / Pass@4 (`Arm_Full_Step1`)**: "
        + ", ".join(
            f"`{f}`: {100*s1c_l3['Arm_Full_Step1']['per_family_pass1'][f]:.1f}% / {100*s1c_l3['Arm_Full_Step1']['per_family_pass4'][f]:.1f}%"
            for f in sorted(s1c_l3["Arm_Full_Step1"]["per_family_pass1"].keys())
        ),
    ]

    # Mandatory Verbatim Qualitative Code Showcase for 1C
    picked_succ, picked_fail = _pick_showcase_examples(
        s1c_l1["showcase_records"], s1c_l3["showcase_records"]
    )
    lines += [
        "",
        "---",
        "",
        "## Verbatim Qualitative Code Showcase (Sub-Check 1C — `Arm_Full_Step1`, 0 Inference Sandbox Calls)",
        "",
        f"### Succeeded Multi-Line Synthesized Functions ({len(picked_succ)} Verbatim Examples)",
        "",
    ]
    for idx, rec in enumerate(picked_succ, start=1):
        tag = "Pass@1" if rec["pass1"] else "Pass@4 (recovered by K=4 mode)"
        io_str = ", ".join(f"({x}, {y})->{o}" for x, y, o in rec["prompt_io"])
        lines += [
            f"#### Success #{idx}: `{rec['bench']}` / `{rec['task_id']}` (`{rec['family']}`) — **{tag}** (`unique_k4={rec['unique_k4']}/4`)",
            f"- **Goal Prompt I/O (4 examples)**: `{io_str}`",
            "- **GT Reference Function**:",
            "```python",
            rec["gt_source"],
            "```",
            "- **Generated Top-1 Function**:",
            "```python",
            rec["top1_source"],
            "```",
        ]
        if not rec["pass1"]:
            lines += [
                "- **Generated Pass@4 Winning Trajectory Function**:",
                "```python",
                rec["pass4_source"],
                "```",
            ]
        lines.append(
            f"- **Unseen 8-Case Sandbox Verdict**: `PASS (8/8 unseen test inputs matched)`"
            if rec["pass1"]
            else f"- **Unseen 8-Case Sandbox Verdict**: Top-1 `{rec['top1_passed_cases']}/{rec['total_cases']}` (`{rec['top1_error']}`); Pass@4 trajectory `PASS (8/8 unseen test inputs matched)`"
        )
        lines.append("")

    lines += [
        f"### Failed Multi-Line Synthesized Functions ({len(picked_fail)} Verbatim Examples — Honest Failure Analysis)",
        "",
    ]
    for idx, rec in enumerate(picked_fail, start=1):
        io_str = ", ".join(f"({x}, {y})->{o}" for x, y, o in rec["prompt_io"])
        lines += [
            f"#### Failure #{idx}: `{rec['bench']}` / `{rec['task_id']}` (`{rec['family']}`) — **FAIL@4** (`unique_k4={rec['unique_k4']}/4`)",
            f"- **Goal Prompt I/O (4 examples)**: `{io_str}`",
            "- **GT Reference Function**:",
            "```python",
            rec["gt_source"],
            "```",
            "- **Generated Top-1 Function**:",
            "```python",
            rec["top1_source"],
            "```",
            f"- **Unseen 8-Case Sandbox Failure Reason**: Top-1 passed `{rec['top1_passed_cases']}/{rec['total_cases']}` — `{rec['top1_error']}`",
            "",
        ]

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step-1 0-CU Goal-Conditioned Multi-Step Synthesis Probe")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out_dir",
        type=str,
        default="code_anchor/probes/results/step1_goal_synthesis_141",
    )
    args = parser.parse_args()

    t_all = time.time()
    device = select_device(args.device)
    spec = UniversalAnchorSpec(num_slots=4, slot_dim=256, max_beat_tokens=20, unit_sphere_per_slot=True)
    print(f"[Step-1 Code-Anchor Probe #141] device={device} seed={args.seed} spec=4x{spec.slot_dim}", flush=True)

    print("\n=== Running Sub-Check 1A: L0 Op-Arity Masking on Gate-1A (665 beats) ===", flush=True)
    s1a = run_subcheck_1a_arity_masked_gate1(spec=spec, device=device, seed=args.seed)
    print(
        f"[1A] done in {s1a['elapsed_sec']}s | verdict={s1a['verdict']} | "
        f"1C syn={100*s1a['single_step']['Arm_1C_Unconstrained']['syntax_valid']['mean']:.2f}% -> "
        f"1C+ RawLB={100*s1a['single_step']['Arm_1C_Plus_ArityMasked_RawLB']['syntax_valid']['mean']:.2f}% / "
        f"Guarded={100*s1a['single_step']['Arm_1C_Plus_ArityMasked_Guarded']['syntax_valid']['mean']:.2f}%",
        flush=True,
    )

    print("\n=== Running Sub-Check 1B: Balanced Gate-2 on Untouched VA01..VA08 ===", flush=True)
    s1b = run_subcheck_1b_balanced_gate2(spec=spec, device=device, seed=args.seed)
    print(
        f"[1B] done in {s1b['elapsed_sec']}s | verdict={s1b['verdict']} | "
        f"2A Pass@1={100*s1b['arm_2a']['exec_pass1']['mean']:.2f}% vs "
        f"2B Pass@1={100*s1b['arm_2b']['exec_pass1']['mean']:.2f}% | "
        f"PairBoth={100*s1b['arm_2b']['pair_both_acc']['mean']:.2f}%",
        flush=True,
    )

    print("\n=== Running Sub-Check 1C-L1: Multi-Step Pure-L1 Goal Synthesis ===", flush=True)
    s1c_l1 = _train_and_eval_bench_1c_l1(spec=spec, device=device, seed=args.seed)
    print(
        f"[1C-L1] done in {s1c_l1['elapsed_sec']}s | "
        f"B0={100*s1c_l1['B0_RandomArityLegal']['exec_pass1']['mean']:.2f}% | "
        f"ASTOnly P@1/P@4={100*s1c_l1['Arm_ASTOnly_NoExec']['exec_pass1']['mean']:.2f}%/{100*s1c_l1['Arm_ASTOnly_NoExec']['exec_pass4']['mean']:.2f}% | "
        f"Full P@1/P@4={100*s1c_l1['Arm_Full_Step1']['exec_pass1']['mean']:.2f}%/{100*s1c_l1['Arm_Full_Step1']['exec_pass4']['mean']:.2f}%",
        flush=True,
    )

    print("\n=== Running Sub-Check 1C-L3Comp: Anonymized L3 Compositional Synthesis ===", flush=True)
    s1c_l3 = _train_and_eval_bench_1c_l3comp(spec=spec, device=device, seed=args.seed)
    print(
        f"[1C-L3Comp] done in {s1c_l3['elapsed_sec']}s | "
        f"NoL3 P@1/P@4={100*s1c_l3['Arm_NoL3_Cartridge']['exec_pass1']['mean']:.2f}%/{100*s1c_l3['Arm_NoL3_Cartridge']['exec_pass4']['mean']:.2f}% | "
        f"ASTOnly P@1/P@4={100*s1c_l3['Arm_ASTOnly_NoExec']['exec_pass1']['mean']:.2f}%/{100*s1c_l3['Arm_ASTOnly_NoExec']['exec_pass4']['mean']:.2f}% | "
        f"Full P@1/P@4={100*s1c_l3['Arm_Full_Step1']['exec_pass1']['mean']:.2f}%/{100*s1c_l3['Arm_Full_Step1']['exec_pass4']['mean']:.2f}%",
        flush=True,
    )

    report = {
        "task_id": "code_anchor_step1_goal_conditioned_synthesis_141",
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
        "subcheck_1a": s1a,
        "subcheck_1b": s1b,
        "subcheck_1c_l1": s1c_l1,
        "subcheck_1c_l3comp": s1c_l3,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "step1_report.json")
    md_path = os.path.join(args.out_dir, "step1_report.md")
    with open(json_path, "w", encoding="utf-8") as fj:
        json.dump(report, fj, indent=2, ensure_ascii=False)
    md_text = render_step1_markdown_report(report)
    with open(md_path, "w", encoding="utf-8") as fm:
        fm.write(md_text)

    print(f"\n[Step-1 Complete] total={report['total_elapsed_sec']}s")
    print(f"  JSON: {json_path}")
    print(f"  MD:   {md_path}")


if __name__ == "__main__":
    main()
