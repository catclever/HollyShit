"""Step-2A 0-CU Prompt-I/O Execution-Feedback Iterative Repair & L3-Decouple Probe (`#143`).

Evaluates `UniversalRepairDeltaNetRightBrain` + `PromptResidualEncoder` on the EXACT `#141`
held-out goal-conditioned multi-step synthesis benchmarks (`seed=42`, `0 CU`, `HF_HUB_OFFLINE=1`):
  - `Bench-1C-L1`: `405` Train / `64` unseen Val tasks (`2–5` line pure-L1 Python functions,
    `0` AST-template overlap, `0` I/O overlap, `4` prompt I/O examples, `8` strictly unseen
    grading test inputs).
  - `Bench-1C-L3Comp`: `Repo_Train` (`tr_001..tr_076`, 76 funcs) -> `Repo_HeldOut` (`fn_01..fn_24`,
    24 unseen AST-anonymized functions mounted via `#138`/`#141` Frozen Trunk + 5-shot L3 Cartridge
    Row Tuning), `420` Train / `64` unseen Val tasks (`l3_plus_l1`, `l3_plus_l1_l1`, `l3_plus_l3`),
    `0` repo function overlap, `0` I/O overlap, `4` prompt I/O examples, `8` strictly unseen
    grading test inputs.

Four Controlled Inference Arms (sharing identical trained weights per benchmark, paired bootstrap 95% CIs):
  1. `Arm_0_Blind_Top1_Decoupled`: Round-0 Top-1 blind (`0` prompt-sandbox checks; isolates the
     L3 `exec_mse` subspace decoupling + L3 hard-negative cosine margin fix vs `#141`'s `3.12%`).
  2. `Arm_1_PromptFilter_K4_R0`: Round-0 `K=4` candidates reranked on the `4` `prompt_io` pairs
     ONLY (`0` repair rounds; isolates pure `K=4` test-time prompt selection + Occam parsimony).
  3. `Arm_2_ExecRepair_R1`: Up to `1` round of residual-conditioned Right-Brain repair (`R_max=1`).
  4. `Arm_3_ExecRepair_R3_Full`: Up to `3` rounds of residual-conditioned Right-Brain repair (`R_max=3`).

Outputs:
  - `code_anchor/probes/results/step2a_exec_repair_143/step2a_report.json`
  - `code_anchor/probes/results/step2a_exec_repair_143/step2a_report.md`
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from code_anchor.l0_ast.python_ast_compiler import OP_VOCAB
from code_anchor.probes.exec_repair_loop import (
    RESID_PER_IO_DIM,
    RepairSynthesisResult,
    UniversalRepairDeltaNetRightBrain,
    compute_repair_wta_and_l3_margin_loss,
    encode_program_to_4slot_frames,
    evaluate_candidate_on_prompt_io,
    safe_callsite_beh_seq,
    safe_unit_sphere,
    synthesize_with_prompt_repair,
)
from code_anchor.probes.step0_code_anchor_probe import set_global_seed
from code_anchor.probes.step1_goal_synthesis_probe import (
    _build_5shot_l3_cartridge_system,
    _build_l1_allowed_ops,
    _embed_l3_beat_frames,
    _encode_l1_task_beats,
    _encode_l3_task_beats,
)
from code_anchor.probes.universal_brain_harness import (
    NonARSimplexCodeLeftBrain,
    UniversalSlotAnchorBank,
    bootstrap_delta_ci,
    bootstrap_mean_ci,
    select_device,
    to_device_safe,
)
from code_anchor.protocol import UniversalAnchorSpec
from code_anchor.trace_sandbox.balanced_g2_and_goal_tasks import (
    GOAL_EXEC_STATE_DIM,
    GoalSynthesisTask,
    assemble_function_source,
    build_bench_1c_l1,
    build_bench_1c_l3comp,
    grade_goal_synthesis_function,
    verify_complete_function,
)


# ---------------------------------------------------------------------------
# 1. Strictly Train-Only Structured & On-Policy Faulty Draft Generators
# ---------------------------------------------------------------------------


def _perturb_l1_train_drafts(
    task: GoalSynthesisTask,
    all_train_tasks: Sequence[GoalSynthesisTask],
    rng: random.Random,
) -> List[str]:
    """Generate diverse syntactically/lexically valid flawed L1 drafts from a TRAIN task ONLY."""
    beats = list(task.beat_codes)
    candidates: List[Tuple[str, ...]] = []

    # 1. Tail constant / operator shifts (preserves Beat 0 `t0`, perturbs later step)
    tail_swaps = [
        (" + 1", " + 2"),
        (" + 2", " + 1"),
        (" + 3", " + 1"),
        (" - 1", " - 2"),
        (" - 2", " - 1"),
        (" - 3", " - 1"),
        (" + x", " - x"),
        (" - x", " + x"),
        (" + y", " - y"),
        (" - y", " + y"),
        (" * 2", " + 2"),
        (" * 3", " * 2"),
        (" // 2", " - 1"),
    ]
    if len(beats) >= 3:
        target_idx = len(beats) - 2
        orig_line = beats[target_idx]
        for old_s, new_s in tail_swaps:
            if old_s in orig_line:
                mod_b = list(beats)
                mod_b[target_idx] = orig_line.replace(old_s, new_s, 1)
                candidates.append(tuple(mod_b))
                break

    # 2. Beat-0 operand/polarity perturbation
    b0 = beats[0]
    b0_swaps = [
        ("x - y", "y - x"),
        ("y - x", "x - y"),
        ("x + y", "x - y"),
        ("x * 2", "y * 2"),
        ("y * 2", "x * 2"),
        ("x * 3", "x * 2"),
        ("y * 3", "y * 2"),
        ("x // 2", "y // 2"),
        ("y // 2", "x // 2"),
        ("x - 3", "x - 5"),
        ("x - 4", "x - 3"),
        ("x - 5", "x - 3"),
        ("y - 5", "y - 3"),
        ("y - 4", "y - 5"),
        ("y - 3", "y - 5"),
        ("x % 2", "y % 2"),
        ("y % 2", "x % 2"),
        ("y + 2", "y + 1"),
        ("x + 2", "x + 1"),
    ]
    for old_s, new_s in b0_swaps:
        if old_s in b0:
            mod_b = list(beats)
            mod_b[0] = b0.replace(old_s, new_s, 1)
            candidates.append(tuple(mod_b))
            break

    # 3. Structural branch/clamp counterfactuals (teaches stripping spurious clamps AND adding missing clamps)
    if task.family == "arith_3step":
        # Spurious clamp injection (models `#141` `L1_0077` failure mode!)
        clamp_hdr, clamp_bd = rng.choice(
            [("if t0 > 3:", "t0 = 3"), ("if t0 < 0:", "t0 = 0"), ("if t0 < 0:", "t0 = -t0")]
        )
        candidates.append((beats[0], clamp_hdr, clamp_bd, beats[1], beats[2]))
    elif task.family == "arith_4step":
        candidates.append(("t0 = x - 5", "if t0 < 0:", "t0 = -t0", "t1 = t0 - 2", "return t1"))
    elif task.family == "clamp_cond_5step":
        # Missing clamp (straight-line draft) + wrong clamp polarity
        candidates.append((beats[0], beats[3], beats[4]))
        alt_body = "t0 = -t0" if beats[2] == "t0 = 0" else "t0 = 0"
        candidates.append((beats[0], beats[1], alt_body, beats[3], beats[4]))
    elif task.family == "abs_4step":
        # Missing abs() + wrong sign
        tail_on_t0 = beats[2].replace("t2 =", "t1 =").replace("t1", "t0")
        candidates.append((beats[0], tail_on_t0, "return t1"))
        candidates.append((beats[0], "if t0 < 0:", "t0 = 0", tail_on_t0, "return t1"))
    elif task.family == "branch_4step" and len(beats) == 4:
        # Swapped true/false return arms + straight-line fallback
        candidates.append((beats[0], beats[1], beats[3], beats[2]))
        candidates.append(("t0 = x - y", "if t0 < 0:", "t0 = -t0", "t1 = t0 + y", "return t1"))

    # 4. Nearest-prompt-I/O Train neighbor draft (plausible whole-program Round-0 confusion)
    best_dist = 1e18
    nearest_src: Optional[str] = None
    p_outs = [float(o) for _, _, o in task.prompt_io]
    sample_pool = rng.sample(list(all_train_tasks), k=min(80, len(all_train_tasks)))
    for other in sample_pool:
        if other.task_id == task.task_id or other.gt_source == task.gt_source:
            continue
        dist = sum(abs(a - b) for a, b in zip(p_outs, (float(o) for _, _, o in other.prompt_io)))
        if dist < best_dist:
            best_dist = dist
            nearest_src = other.gt_source

    out_sources: List[str] = []
    seen_s: Set[str] = {task.gt_source}
    for cb in candidates:
        src = assemble_function_source(cb, func_name="solve", params=("x", "y"))
        syn_ok, scp_ok, _ = verify_complete_function(src, params=("x", "y"))
        if syn_ok and scp_ok and src not in seen_s:
            seen_s.add(src)
            out_sources.append(src)
    if nearest_src is not None and nearest_src not in seen_s:
        out_sources.append(nearest_src)
    return out_sources[:4]


def _perturb_l3_train_drafts(
    task: GoalSynthesisTask,
    train_fn_ids: Sequence[str],
    fn_to_idx: Dict[str, int],
    c_train_neighbors: List[List[int]],
    rng: random.Random,
) -> List[str]:
    """Generate targeted faulty L3Comp drafts strictly over `Repo_Train` (`tr_001..tr_076`)."""
    beats = list(task.beat_codes)
    l3_map = {b_i: (fn_id, dir_f, bind_a) for b_i, fn_id, dir_f, bind_a in task.l3_callees}
    assert 0 in l3_map, f"Expected Beat 0 L3 call in {task.task_id}"
    fn0, dir0, _ = l3_map[0]
    row0 = fn_to_idx[fn0] * 2 + dir0

    l1_posts = ["t1 = t0 + y", "t1 = t0 - y", "t1 = t0 + x", "t1 = t0 - x", "t1 = t0 + 3", "t1 = t0 - 2", "t1 = t0 * 2"]
    cand_beats: List[Tuple[str, ...]] = []

    # 1. Right Beat-0 `fn_a(dir_a)`, wrong Beat-1 L1 op (crucial for BOTH `l3_plus_l1*` AND `l3_plus_l3`!)
    wrong_l1 = rng.choice([op for op in l1_posts if len(beats) < 2 or op != beats[1]])
    cand_beats.append((beats[0], wrong_l1, "return t1"))

    # 2. Right Beat-0 `fn_a(dir_a)`, wrong Beat-1 L3 call (covers `#141` `L3VA_0001` & 2-hop `l3_plus_l3`!)
    if task.family == "l3_plus_l3" and 1 in l3_map:
        fn1, dir1, bind1 = l3_map[1]
        row1 = fn_to_idx[fn1] * 2 + dir1
        # 2a. Swapped 2nd-hop arg binding or direction (`(t0, x)` <-> `(x, t0)` or `x <-> y`)
        flip_dir1 = 1 - dir1
        alt_bind1 = "y" if bind1 == "x" else "x"
        line1_flip = f"t1 = {fn1}(t0, {bind1})" if flip_dir1 == 0 else f"t1 = {fn1}({bind1}, t0)"
        line1_bind = f"t1 = {fn1}(t0, {alt_bind1})" if dir1 == 0 else f"t1 = {fn1}({alt_bind1}, t0)"
        cand_beats.append((beats[0], line1_flip, "return t1"))
        cand_beats.append((beats[0], line1_bind, "return t1"))
        # 2b. Hard-negative 2nd-hop L3 neighbor callee
        neg_r1 = c_train_neighbors[row1][0]
        neg_fn1 = train_fn_ids[neg_r1 // 2]
        neg_d1 = neg_r1 % 2
        line1_neg = f"t1 = {neg_fn1}(t0, {bind1})" if neg_d1 == 0 else f"t1 = {neg_fn1}({bind1}, t0)"
        cand_beats.append((beats[0], line1_neg, "return t1"))
    else:
        rand_fn = rng.choice(train_fn_ids)
        cand_beats.append((beats[0], f"t1 = {rand_fn}(y, t0)", "return t1"))
        if task.family == "l3_plus_l1_l1" and len(beats) == 4:
            # Right Beat 0 & Beat 1, wrong Beat 2 step-3 op
            alt_s3 = rng.choice([op for op in ("t2 = t1 + 2", "t2 = t1 - 1", "t2 = t1 + x", "t2 = t1 - y") if op != beats[2]])
            cand_beats.append((beats[0], beats[1], alt_s3, "return t2"))

    # 3. Swapped Beat-0 argument direction (`tr_k(x, y)` <-> `tr_k(y, x)`)
    rev_b0 = f"t0 = {fn0}(y, x)" if dir0 == 0 else f"t0 = {fn0}(x, y)"
    mod_rev = list(beats)
    mod_rev[0] = rev_b0
    cand_beats.append(tuple(mod_rev))

    # 4. Hard-negative Beat-0 callee neighbor in `C_Train`
    neg_r0 = c_train_neighbors[row0][0]
    neg_fn0 = train_fn_ids[neg_r0 // 2]
    neg_d0 = neg_r0 % 2
    neg_b0 = f"t0 = {neg_fn0}(x, y)" if neg_d0 == 0 else f"t0 = {neg_fn0}(y, x)"
    mod_neg = list(beats)
    mod_neg[0] = neg_b0
    cand_beats.append(tuple(mod_neg))

    out_sources: List[str] = []
    seen_s: Set[str] = {task.gt_source}
    for cb in cand_beats:
        src = assemble_function_source(cb, func_name="solve", params=("x", "y"))
        syn_ok, scp_ok, _ = verify_complete_function(src, params=("x", "y"), allowed_globals=train_fn_ids)
        if syn_ok and scp_ok and src not in seen_s:
            seen_s.add(src)
            out_sources.append(src)
    return out_sources[:4]


# ---------------------------------------------------------------------------
# 2. Padded Unified Batch Builder & Training Harness
# ---------------------------------------------------------------------------


def _pack_repair_training_dataset(
    items: Sequence[Dict[str, Any]],
    max_target_beats: int,
    max_draft_beats: int,
    is_l3_mode: bool,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Pack mixed Round-0 (`has_repair=False`) and Repair (`has_repair=True`) records into tensors."""
    n = len(items)
    goal_io = torch.zeros((n, 4, 32), dtype=torch.float32, device=device)
    tgt_slots = torch.zeros((n, max_target_beats, 4), dtype=torch.long, device=device)
    tgt_l3_rows = torch.full((n, max_target_beats), -1, dtype=torch.long, device=device)
    tgt_mask = torch.zeros((n, max_target_beats), dtype=torch.bool, device=device)
    exec_targets = torch.zeros((n, max_target_beats, GOAL_EXEC_STATE_DIM), dtype=torch.float32, device=device)
    exec_mask = torch.zeros((n, max_target_beats), dtype=torch.bool, device=device)

    has_repair = torch.zeros((n,), dtype=torch.bool, device=device)
    draft_frames = torch.zeros((n, max_draft_beats, 4, 256), dtype=torch.float32, device=device)
    draft_mask = torch.zeros((n, max_draft_beats), dtype=torch.bool, device=device)
    res_feats = torch.zeros((n, 4, RESID_PER_IO_DIM), dtype=torch.float32, device=device)
    hop2_tx = torch.zeros((n, 256), dtype=torch.float32, device=device)
    hop2_ty = torch.zeros((n, 256), dtype=torch.float32, device=device)
    hop2_valid = torch.zeros((n,), dtype=torch.float32, device=device)
    beh_emb = torch.zeros((n, 256), dtype=torch.float32, device=device)

    for i, it in enumerate(items):
        goal_io[i] = to_device_safe(torch.tensor(it["goal_io"], dtype=torch.float32), device)
        ln = len(it["slot_ids"])
        tgt_slots[i, :ln] = to_device_safe(torch.tensor(it["slot_ids"], dtype=torch.long), device)
        tgt_mask[i, :ln] = True
        if is_l3_mode and "l3_row_ids" in it:
            tgt_l3_rows[i, :ln] = to_device_safe(torch.tensor(it["l3_row_ids"], dtype=torch.long), device)
        if "beh_emb" in it and it["beh_emb"] is not None:
            beh_emb[i] = it["beh_emb"]

        if len(it["exec_states"]) == ln and ln > 1:
            exec_targets[i, 1:ln] = to_device_safe(
                torch.tensor(it["exec_states"][: ln - 1], dtype=torch.float32), device
            )
            exec_mask[i, 1:ln] = True

        if it.get("has_repair", False):
            has_repair[i] = True
            df: torch.Tensor = it["draft_frames"]
            d_ln = min(df.size(0), max_draft_beats)
            draft_frames[i, :d_ln] = df[:d_ln]
            draft_mask[i, :d_ln] = True
            res_feats[i] = to_device_safe(torch.tensor(it["res_feats"], dtype=torch.float32), device)
            if is_l3_mode and it.get("hop2_tx") is not None and it.get("hop2_ty") is not None:
                hop2_tx[i] = it["hop2_tx"]
                hop2_ty[i] = it["hop2_ty"]
                hop2_valid[i] = float(it.get("hop2_valid", 0.0))

    return {
        "goal_io": goal_io,
        "tgt_slots": tgt_slots,
        "tgt_l3_rows": tgt_l3_rows,
        "tgt_mask": tgt_mask,
        "exec_targets": exec_targets,
        "exec_mask": exec_mask,
        "has_repair": has_repair,
        "draft_frames": draft_frames,
        "draft_mask": draft_mask,
        "res_feats": res_feats,
        "hop2_tx": hop2_tx,
        "hop2_ty": hop2_ty,
        "hop2_valid": hop2_valid,
        "beh_emb": beh_emb,
    }


def _train_nonar_left_brain(
    left_brain: NonARSimplexCodeLeftBrain,
    anchor_bank: UniversalSlotAnchorBank,
    flat_slots: Sequence[Tuple[int, int, int, int]],
    flat_toks: Sequence[Sequence[int]],
    device: torch.device,
    epochs: int = 30,
) -> None:
    tr_s = to_device_safe(torch.tensor(flat_slots, dtype=torch.long), device)
    tr_t = to_device_safe(torch.tensor(flat_toks, dtype=torch.long), device)
    opt = torch.optim.AdamW(left_brain.parameters(), lr=3.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    left_brain.train()
    for _ in range(epochs):
        perm = torch.randperm(tr_s.size(0), device=device)
        for st in range(0, tr_s.size(0), 64):
            idx = perm[st : st + 64]
            z_gt = anchor_bank.embed_slot_ids(tr_s[idx])
            z_in = F.normalize(z_gt + torch.randn_like(z_gt) * 0.015, p=2, dim=-1, eps=1e-6)
            logits = left_brain(z_in)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tr_t[idx].reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(left_brain.parameters(), 1.0)
            opt.step()
        sched.step()
    left_brain.eval()


# ---------------------------------------------------------------------------
# 3. Four-Arm Controlled Evaluator (`Arm_0`, `Arm_1`, `Arm_2`, `Arm_3`)
# ---------------------------------------------------------------------------

CONTROLLED_ARMS: Tuple[Tuple[str, int, bool], ...] = (
    ("Arm_0_Blind_Top1_Decoupled", 0, False),
    ("Arm_1_PromptFilter_K4_R0", 0, True),
    ("Arm_2_ExecRepair_R1", 1, True),
    ("Arm_3_ExecRepair_R3_Full", 3, True),
)


def _evaluate_four_controlled_arms(
    val_tasks: Sequence[GoalSynthesisTask],
    model: UniversalRepairDeltaNetRightBrain,
    left_brain: NonARSimplexCodeLeftBrain,
    anchor_bank: UniversalSlotAnchorBank,
    allowed_ops: Set[str],
    device: torch.device,
    seed: int = 42,
    max_beats: int = 5,
    is_l3_mode: bool = False,
    c_l3_mounted: Optional[torch.Tensor] = None,
    repo_fn_ids: Sequence[str] = (),
    helper_sources: Sequence[str] = (),
    rb_beh_frozen: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Run all 4 controlled arms strictly separated from `grade_inputs`, then grade post-hoc."""
    helper_map: Dict[str, str] = {}
    if is_l3_mode and helper_sources:
        for h_src in helper_sources:
            hm = ast.parse(h_src)
            if hm.body and isinstance(hm.body[0], ast.FunctionDef):
                helper_map[hm.body[0].name] = h_src

    arms_out: Dict[str, Any] = {}
    for arm_name, r_max, use_pfilter in CONTROLLED_ARMS:
        syn_v: List[float] = []
        scp_v: List[float] = []
        prompt_4of4_v: List[float] = []
        unseen_8of8_v: List[float] = []
        rounds_v: List[float] = []
        evals_v: List[float] = []
        guard_trigs = 0
        guard_beats = 0
        per_fam_prompt: Dict[str, List[float]] = {}
        per_fam_unseen: Dict[str, List[float]] = {}
        records: List[Dict[str, Any]] = []

        for task in val_tasks:
            # STRICT ANTI-CHEAT CALL: ONLY `task.prompt_io` is passed into synthesis!
            res: RepairSynthesisResult = synthesize_with_prompt_repair(
                model=model,
                left_brain=left_brain,
                anchor_bank=anchor_bank,
                prompt_io=task.prompt_io,
                allowed_ops=allowed_ops,
                device=device,
                max_repair_rounds=r_max,
                use_prompt_filter=use_pfilter,
                num_candidates_per_round=4,
                max_beats=max_beats,
                is_l3_mode=is_l3_mode,
                c_l3_mounted=c_l3_mounted,
                repo_fn_ids=repo_fn_ids,
                helper_sources=helper_sources,
                rb_beh_frozen=rb_beh_frozen,
            )
            if not use_pfilter:
                assert res.total_prompt_sandbox_evals == 0, "Arm_0 must perform 0 sandbox calls!"

            pred_src = res.final_source
            syn_ok, scp_ok, _ = verify_complete_function(
                pred_src, params=("x", "y"), allowed_globals=repo_fn_ids
            )
            syn_v.append(1.0 if syn_ok else 0.0)
            scp_v.append(1.0 if (syn_ok and scp_ok) else 0.0)

            # Post-hoc prompt audit (so Arm_0 also reports Prompt_4of4_Pass_Rate cleanly)
            if use_pfilter:
                p_all = res.passed_all_prompt
                p_cnt = res.final_prompt_passed
            else:
                obs_post = evaluate_candidate_on_prompt_io(
                    pred_src, task.prompt_io, helper_map=helper_map, allowed_globals=repo_fn_ids
                )
                p_all = obs_post.passed_all_prompt
                p_cnt = obs_post.prompt_passed_count

            # Post-synthesis grading strictly on the 8 unseen `task.grade_inputs`
            grade = grade_goal_synthesis_function(
                pred_src,
                task.gt_source,
                task.grade_inputs,
                helper_sources=helper_sources,
            )
            u_all = bool(grade["passed_all"])

            prompt_4of4_v.append(1.0 if p_all else 0.0)
            unseen_8of8_v.append(1.0 if u_all else 0.0)
            rounds_v.append(float(res.rounds_used))
            evals_v.append(float(res.total_prompt_sandbox_evals))
            guard_trigs += res.lb_guard_triggers
            guard_beats += res.lb_total_beats

            per_fam_prompt.setdefault(task.family, []).append(1.0 if p_all else 0.0)
            per_fam_unseen.setdefault(task.family, []).append(1.0 if u_all else 0.0)

            records.append(
                {
                    "task_id": task.task_id,
                    "family": task.family,
                    "prompt_io": list(task.prompt_io),
                    "gt_source": task.gt_source,
                    "final_source": pred_src,
                    "prompt_passed_cases": p_cnt,
                    "prompt_4of4": p_all,
                    "unseen_passed_cases": grade["passed_cases"],
                    "unseen_total_cases": grade["total_cases"],
                    "unseen_8of8": u_all,
                    "unseen_first_error": grade["first_error"],
                    "rounds_used": res.rounds_used,
                    "prompt_sandbox_evals": res.total_prompt_sandbox_evals,
                    "stopped_early": res.stopped_early,
                    "round_traces": [
                        {
                            "round_idx": rt.round_idx,
                            "parent_draft": rt.parent_draft,
                            "parent_residual_summary": rt.parent_residual_summary,
                            "candidates": list(rt.candidates),
                            "candidate_prompt_passes": list(rt.candidate_prompt_passes),
                            "selected_candidate": rt.selected_candidate,
                            "selected_prompt_passed": rt.selected_prompt_passed,
                            "selected_residual_summary": rt.selected_residual_summary,
                        }
                        for rt in res.round_traces
                    ],
                }
            )

        p_ci = bootstrap_mean_ci(prompt_4of4_v, n_boot=800, seed=seed)
        u_ci = bootstrap_mean_ci(unseen_8of8_v, n_boot=800, seed=seed)
        overfit_vec = [p - u for p, u in zip(prompt_4of4_v, unseen_8of8_v)]

        arms_out[arm_name] = {
            "arm_name": arm_name,
            "prompt_vec": prompt_4of4_v,
            "unseen_vec": unseen_8of8_v,
            "syntax_valid": bootstrap_mean_ci(syn_v, n_boot=800, seed=seed),
            "scope_valid": bootstrap_mean_ci(scp_v, n_boot=800, seed=seed),
            "prompt_4of4": p_ci,
            "unseen_8of8_pass1": u_ci,
            "prompt_overfit_gap": bootstrap_mean_ci(overfit_vec, n_boot=800, seed=seed),
            "mean_repair_rounds": sum(rounds_v) / max(len(rounds_v), 1),
            "mean_prompt_sandbox_evals": sum(evals_v) / max(len(evals_v), 1),
            "unseen_grade_sandbox_calls_during_synthesis": 0,
            "lb_guard_trigger_rate": guard_trigs / max(guard_beats, 1),
            "per_family_prompt_4of4": {
                f: sum(v) / max(len(v), 1) for f, v in sorted(per_fam_prompt.items())
            },
            "per_family_unseen_8of8": {
                f: sum(v) / max(len(v), 1) for f, v in sorted(per_fam_unseen.items())
            },
            "records": records,
        }

    deltas = {
        "arm1_minus_arm0_unseen": bootstrap_delta_ci(
            arms_out["Arm_1_PromptFilter_K4_R0"]["unseen_vec"],
            arms_out["Arm_0_Blind_Top1_Decoupled"]["unseen_vec"],
            n_boot=800,
            seed=seed,
        ),
        "arm2_minus_arm1_unseen": bootstrap_delta_ci(
            arms_out["Arm_2_ExecRepair_R1"]["unseen_vec"],
            arms_out["Arm_1_PromptFilter_K4_R0"]["unseen_vec"],
            n_boot=800,
            seed=seed,
        ),
        "arm3_minus_arm1_unseen": bootstrap_delta_ci(
            arms_out["Arm_3_ExecRepair_R3_Full"]["unseen_vec"],
            arms_out["Arm_1_PromptFilter_K4_R0"]["unseen_vec"],
            n_boot=800,
            seed=seed,
        ),
        "arm3_minus_arm2_unseen": bootstrap_delta_ci(
            arms_out["Arm_3_ExecRepair_R3_Full"]["unseen_vec"],
            arms_out["Arm_2_ExecRepair_R1"]["unseen_vec"],
            n_boot=800,
            seed=seed,
        ),
        "arm3_minus_arm0_unseen": bootstrap_delta_ci(
            arms_out["Arm_3_ExecRepair_R3_Full"]["unseen_vec"],
            arms_out["Arm_0_Blind_Top1_Decoupled"]["unseen_vec"],
            n_boot=800,
            seed=seed,
        ),
    }
    return {"arms": arms_out, "deltas": deltas}


# ---------------------------------------------------------------------------
# 4. End-to-End Benchmark Runners (`Bench-1C-L1` and `Bench-1C-L3Comp`)
# ---------------------------------------------------------------------------


def run_step2a_bench_1c_l1(
    spec: UniversalAnchorSpec,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train & evaluate `UniversalRepairDeltaNetRightBrain` on `Bench-1C-L1` (`64` unseen tasks)."""
    t0 = time.time()
    bench = build_bench_1c_l1(seed=seed, max_train=520, max_val=64)
    train_tasks: List[GoalSynthesisTask] = bench["train_tasks"]
    val_tasks: List[GoalSynthesisTask] = bench["val_tasks"]

    train_enc = [_encode_l1_task_beats(t, max_beat_tokens=spec.max_beat_tokens) for t in train_tasks]
    allowed_ops = _build_l1_allowed_ops(train_enc, device)

    set_global_seed(seed)
    anchor_bank = UniversalSlotAnchorBank(spec=spec).to(device)
    left_brain = NonARSimplexCodeLeftBrain(spec=spec, hidden_dim=192, num_flow_steps=2).to(device)

    flat_slots = [s for it in train_enc for s in it["slot_ids"]]
    flat_toks = [tk for it in train_enc for tk in it["tok_seqs"]]
    _train_nonar_left_brain(left_brain, anchor_bank, flat_slots, flat_toks, device, epochs=32)

    # Build Phase-1 clean Round-0 records + structured Train-only faulty repair records
    rng = random.Random(seed + 202)
    clean_records: List[Dict[str, Any]] = []
    structured_repair_records: List[Dict[str, Any]] = []

    for it in train_enc:
        task: GoalSynthesisTask = it["task"]
        base_rec = {
            "goal_io": it["goal_io"],
            "slot_ids": it["slot_ids"],
            "exec_states": it["exec_states"],
            "has_repair": False,
        }
        clean_records.append(base_rec)

        for draft_src in _perturb_l1_train_drafts(task, train_tasks, rng):
            obs = evaluate_candidate_on_prompt_io(draft_src, task.prompt_io)
            if obs.passed_all_prompt and not obs.has_vacuous_branch:
                continue
            d_frames = encode_program_to_4slot_frames(draft_src, anchor_bank, device, max_beats=5)
            structured_repair_records.append(
                {
                    "goal_io": it["goal_io"],
                    "slot_ids": it["slot_ids"],
                    "exec_states": it["exec_states"],
                    "has_repair": True,
                    "draft_frames": d_frames,
                    "res_feats": obs.per_io_features,
                }
            )

    set_global_seed(seed + 10)
    model = UniversalRepairDeltaNetRightBrain(
        spec=spec,
        hidden_dim=256,
        exec_slice_dim=48,
        num_layers=2,
        num_heads=4,
        num_modes=4,
        exec_state_dim=GOAL_EXEC_STATE_DIM,
        use_l3_cross_attn=False,
        l1_exec_weight=3.2,
        l3_trunk_grad_scale=0.05,
    ).to(device)

    max_tgt = max(len(it["slot_ids"]) for it in train_enc)
    pack_clean = _pack_repair_training_dataset(
        clean_records, max_target_beats=max_tgt, max_draft_beats=5, is_l3_mode=False, device=device
    )

    total_epochs = 62
    warmup_epochs = 28
    opt = torch.optim.AdamW(model.parameters(), lr=2.3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs)

    # Phase 1: Warm-start Round-0 clean synthesis (`epochs 0..27`)
    model.train()
    n_clean = len(clean_records)
    for _ in range(warmup_epochs):
        perm = torch.randperm(n_clean, device=device)
        for st in range(0, n_clean, 32):
            idx = perm[st : st + 64]
            z_tgt = anchor_bank.embed_slot_ids(pack_clean["tgt_slots"][idx])
            m_b = pack_clean["tgt_mask"][idx]
            h_seq = model.forward_unified_teacher_forced(pack_clean["goal_io"][idx], z_tgt, m_b)
            h_sem = model.extract_sem_state(h_seq)
            loss_wta, _ = compute_repair_wta_and_l3_margin_loss(
                model,
                h_sem[m_b],
                z_tgt[m_b],
                pack_clean["tgt_slots"][idx][m_b],
                anchor_bank,
                is_repair_phase=False,
            )
            em = pack_clean["exec_mask"][idx]
            loss_exec = (
                model.exec_state_head.compute_loss(h_seq[em], pack_clean["exec_targets"][idx][em])
                if bool(em.any())
                else (loss_wta * 0.0)
            )
            loss = loss_wta + loss_exec
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    # Collect On-Policy DAgger Round-0 flawed drafts strictly on Train tasks!
    model.eval()
    dagger_records: List[Dict[str, Any]] = []
    for it in train_enc:
        task = it["task"]
        r0_res = synthesize_with_prompt_repair(
            model=model,
            left_brain=left_brain,
            anchor_bank=anchor_bank,
            prompt_io=task.prompt_io,
            allowed_ops=allowed_ops,
            device=device,
            max_repair_rounds=0,
            use_prompt_filter=True,
            num_candidates_per_round=2,
            max_beats=5,
            is_l3_mode=False,
        )
        for cand_src in r0_res.round_traces[0].candidates:
            if cand_src == task.gt_source:
                continue
            obs_d = evaluate_candidate_on_prompt_io(cand_src, task.prompt_io)
            if obs_d.passed_all_prompt and not obs_d.has_vacuous_branch:
                continue
            df_d = encode_program_to_4slot_frames(cand_src, anchor_bank, device, max_beats=5)
            dagger_records.append(
                {
                    "goal_io": it["goal_io"],
                    "slot_ids": it["slot_ids"],
                    "exec_states": it["exec_states"],
                    "has_repair": True,
                    "draft_frames": df_d,
                    "res_feats": obs_d.per_io_features,
                }
            )
            break

    # Phase 2: Alternating Clean Round-0 Sub-Pass + Vectorized Repair Sub-Pass (`batch_size=128`)
    repair_only_records = structured_repair_records + dagger_records
    pack_repair = _pack_repair_training_dataset(
        repair_only_records, max_target_beats=max_tgt, max_draft_beats=5, is_l3_mode=False, device=device
    )
    n_repair = len(repair_only_records)
    model.train()
    for _ in range(total_epochs - warmup_epochs):
        # 2A. Fast Clean Round-0 pass (seq_len=max_tgt, zero residual_encoder overhead!)
        perm_c = torch.randperm(n_clean, device=device)
        for st in range(0, n_clean, 32):
            idx = perm_c[st : st + 32]
            z_tgt = anchor_bank.embed_slot_ids(pack_clean["tgt_slots"][idx])
            m_b = pack_clean["tgt_mask"][idx]
            h_seq = model.forward_unified_teacher_forced(pack_clean["goal_io"][idx], z_tgt, m_b)
            h_sem = model.extract_sem_state(h_seq)
            loss_wta, _ = compute_repair_wta_and_l3_margin_loss(
                model,
                h_sem[m_b],
                z_tgt[m_b],
                pack_clean["tgt_slots"][idx][m_b],
                anchor_bank,
                is_repair_phase=False,
            )
            em = pack_clean["exec_mask"][idx]
            loss_exec = (
                model.exec_state_head.compute_loss(h_seq[em], pack_clean["exec_targets"][idx][em])
                if bool(em.any())
                else (loss_wta * 0.0)
            )
            loss = loss_wta + loss_exec
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # 2B. Vectorized Repair pass (Structured + On-Policy DAgger)
        perm_r = torch.randperm(n_repair, device=device)
        for st in range(0, n_repair, 128):
            idx = perm_r[st : st + 128]
            z_tgt = anchor_bank.embed_slot_ids(pack_repair["tgt_slots"][idx])
            m_b = pack_repair["tgt_mask"][idx]
            has_rep = pack_repair["has_repair"][idx]
            resid_f = model.residual_encoder(pack_repair["res_feats"][idx])
            h_seq = model.forward_unified_teacher_forced(
                goal_io_seq=pack_repair["goal_io"][idx],
                target_frames=z_tgt,
                target_mask=m_b,
                has_repair_ctx=has_rep,
                draft_frames=pack_repair["draft_frames"][idx],
                draft_mask=pack_repair["draft_mask"][idx],
                resid_frame=resid_f,
            )
            h_sem = model.extract_sem_state(h_seq, resid_frame=resid_f, has_repair_mask=has_rep)
            loss_wta, _ = compute_repair_wta_and_l3_margin_loss(
                model,
                h_sem[m_b],
                z_tgt[m_b],
                pack_repair["tgt_slots"][idx][m_b],
                anchor_bank,
                is_repair_phase=True,
            )
            em = pack_repair["exec_mask"][idx]
            loss_exec = (
                model.exec_state_head.compute_loss(h_seq[em], pack_repair["exec_targets"][idx][em])
                if bool(em.any())
                else (loss_wta * 0.0)
            )
            loss = loss_wta + 0.5 * loss_exec
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()

    eval_res = _evaluate_four_controlled_arms(
        val_tasks=val_tasks,
        model=model,
        left_brain=left_brain,
        anchor_bank=anchor_bank,
        allowed_ops=allowed_ops,
        device=device,
        seed=seed,
        max_beats=5,
        is_l3_mode=False,
    )

    return {
        "benchmark": "Bench-1C-L1 (Multi-Step Pure-L1 Goal-Conditioned Synthesis & Repair, 64 unseen tasks)",
        "elapsed_sec": round(time.time() - t0, 2),
        "step1_ref_141": {"pass1": 0.046875, "pass4_oracle": 0.109375},
        "audit": {
            "n_train_tasks": len(train_tasks),
            "n_structured_repair_pairs": len(structured_repair_records),
            "n_onpolicy_dagger_pairs": len(dagger_records),
            "n_val_tasks": len(val_tasks),
            "n_prompt_io": len(bench["prompt_inputs"]),
            "n_unseen_grade_inputs": len(bench["grade_inputs"]),
            "ast_overlap_count": bench["ast_overlap_count"],
            "io_overlap_count": bench["io_overlap_count"],
            "prompt_grade_input_overlap": bench["prompt_grade_input_overlap"],
            "unseen_grade_calls_during_synthesis": 0,
            "val_family_counts": bench["val_family_counts"],
        },
        "arms": eval_res["arms"],
        "deltas": eval_res["deltas"],
    }


def run_step2a_bench_1c_l3comp(
    spec: UniversalAnchorSpec,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train & evaluate `UniversalRepairDeltaNetRightBrain` on `Bench-1C-L3Comp` (`fn_01..fn_24`)."""
    t0 = time.time()
    bench = build_bench_1c_l3comp(seed=seed)
    train_repo = bench["train_repo"]
    heldout_repo = bench["heldout_repo"]
    train_tasks: List[GoalSynthesisTask] = bench["train_tasks"]
    val_tasks: List[GoalSynthesisTask] = bench["val_tasks"]

    train_fn_ids = [e.fn_id for e in train_repo]
    train_helper_sources = [e.anon_source for e in train_repo]
    train_helper_map = {e.fn_id: e.anon_source for e in train_repo}
    heldout_fn_ids = [e.fn_id for e in heldout_repo]
    heldout_helper_sources = [e.anon_source for e in heldout_repo]

    # 1. Exact `#138`/`#141` Frozen Trunk + 5-Shot L3 Cartridge Row Tuning
    cart = _build_5shot_l3_cartridge_system(train_repo, heldout_repo, spec=spec, device=device, seed=seed)
    rb_beh = cart["rb_beh"]
    c_train = cart["c_train"]
    c_heldout = cart["c_heldout"]
    train_fn_to_idx = cart["train_fn_to_idx"]

    train_enc = [_encode_l3_task_beats(t, train_fn_to_idx, spec.max_beat_tokens) for t in train_tasks]
    allowed_ops = {OP_VOCAB[s0] for it in train_enc for s0, _, _, _ in it["slot_ids"]}

    set_global_seed(seed)
    anchor_bank = UniversalSlotAnchorBank(spec=spec).to(device)
    left_brain = NonARSimplexCodeLeftBrain(spec=spec, hidden_dim=192, num_flow_steps=2).to(device)

    flat_lb_s = [s for it in train_enc for s in it["lb_slot_ids"]]
    flat_lb_t = [tk for it in train_enc for tk in it["lb_tok_seqs"]]
    _train_nonar_left_brain(left_brain, anchor_bank, flat_lb_s, flat_lb_t, device, epochs=28)

    # Precompute frozen `rb_beh` 1-hop prompt embeddings and `C_Train` hard-negative neighbor table
    with torch.no_grad():
        tr_beh_seq = to_device_safe(
            torch.tensor(
                [safe_callsite_beh_seq([(float(x), float(y), o) for x, y, o in it["task"].prompt_io]) for it in train_enc],
                dtype=torch.float32,
            ),
            device,
        )
        tr_beh_emb = rb_beh(tr_beh_seq)  # (n_tr, 256)

        c_tr_u = safe_unit_sphere(c_train)
        sim_mat = c_tr_u @ c_tr_u.T
        c_train_neighbors: List[List[int]] = []
        for r_i in range(c_tr_u.size(0)):
            row_s = sim_mat[r_i].clone()
            # Exclude self and opposite-arg twin when finding distinct callee neighbor
            fn_base = (r_i // 2) * 2
            row_s[fn_base] = -1e9
            row_s[fn_base + 1] = -1e9
            top_n = torch.topk(row_s, k=min(4, c_tr_u.size(0) - 2)).indices.cpu().tolist()
            c_train_neighbors.append(top_n)

    # Build clean Round-0 records + structured Train-only L3 repair records
    rng = random.Random(seed + 303)
    clean_records: List[Dict[str, Any]] = []
    structured_repair_records: List[Dict[str, Any]] = []
    pending_tx_seqs: List[Tuple[Tuple[float, ...], ...]] = []
    pending_ty_seqs: List[Tuple[Tuple[float, ...], ...]] = []

    for idx_t, it in enumerate(train_enc):
        task = it["task"]
        clean_records.append(
            {
                "goal_io": it["goal_io"],
                "slot_ids": it["slot_ids"],
                "l3_row_ids": it["l3_row_ids"],
                "exec_states": it["exec_states"],
                "beh_emb": tr_beh_emb[idx_t],
                "has_repair": False,
            }
        )
        for draft_src in _perturb_l3_train_drafts(task, train_fn_ids, train_fn_to_idx, c_train_neighbors, rng):
            obs = evaluate_candidate_on_prompt_io(
                draft_src, task.prompt_io, helper_map=train_helper_map, allowed_globals=train_fn_ids
            )
            if obs.passed_all_prompt and not obs.has_vacuous_branch:
                continue
            d_frames = encode_program_to_4slot_frames(
                draft_src, anchor_bank, device, c_l3=c_train, fn_to_idx=train_fn_to_idx, max_beats=4
            )
            pending_tx_seqs.append(obs.hop2_tx_beh_seq)
            pending_ty_seqs.append(obs.hop2_ty_beh_seq)
            structured_repair_records.append(
                {
                    "goal_io": it["goal_io"],
                    "slot_ids": it["slot_ids"],
                    "l3_row_ids": it["l3_row_ids"],
                    "exec_states": it["exec_states"],
                    "beh_emb": tr_beh_emb[idx_t],
                    "has_repair": True,
                    "draft_frames": d_frames,
                    "res_feats": obs.per_io_features,
                    "hop2_valid": 1.0 if obs.has_valid_hop2_t0 else 0.0,
                }
            )

    if structured_repair_records:
        with torch.no_grad():
            tx_all = rb_beh(to_device_safe(torch.tensor(pending_tx_seqs, dtype=torch.float32), device))
            ty_all = rb_beh(to_device_safe(torch.tensor(pending_ty_seqs, dtype=torch.float32), device))
        for r_i, rec in enumerate(structured_repair_records):
            rec["hop2_tx"] = tx_all[r_i]
            rec["hop2_ty"] = ty_all[r_i]

    set_global_seed(seed + 20)
    model = UniversalRepairDeltaNetRightBrain(
        spec=spec,
        hidden_dim=256,
        exec_slice_dim=48,
        num_layers=2,
        num_heads=4,
        num_modes=4,
        exec_state_dim=GOAL_EXEC_STATE_DIM,
        use_l3_cross_attn=True,
        num_l3_queries=4,
        l1_exec_weight=2.5,
        l3_trunk_grad_scale=0.04,
    ).to(device)

    max_tgt = max(len(it["slot_ids"]) for it in train_enc)
    pack_clean = _pack_repair_training_dataset(
        clean_records, max_target_beats=max_tgt, max_draft_beats=4, is_l3_mode=True, device=device
    )

    total_epochs = 62
    warmup_epochs = 28
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs)

    # Phase 1: Warm-start L3-decoupled Round-0 synthesis (`epochs 0..27`)
    model.train()
    n_clean = len(clean_records)
    for _ in range(warmup_epochs):
        perm = torch.randperm(n_clean, device=device)
        for st in range(0, n_clean, 32):
            idx = perm[st : st + 32]
            z_tgt = _embed_l3_beat_frames(
                pack_clean["tgt_slots"][idx], pack_clean["tgt_l3_rows"][idx], anchor_bank, c_train
            )
            m_b = pack_clean["tgt_mask"][idx]
            h_seq = model.forward_unified_teacher_forced(
                pack_clean["goal_io"][idx],
                z_tgt,
                m_b,
                l3_bank=c_train,
                frozen_beh_emb=pack_clean["beh_emb"][idx],
            )
            h_sem = model.extract_sem_state(h_seq, l3_bank=c_train)
            loss_wta, _ = compute_repair_wta_and_l3_margin_loss(
                model=model,
                h_sem_flat=h_sem[m_b],
                target_frames_flat=z_tgt[m_b],
                target_slot_ids_flat=pack_clean["tgt_slots"][idx][m_b],
                anchor_bank=anchor_bank,
                target_l3_rows_flat=pack_clean["tgt_l3_rows"][idx][m_b],
                c_l3=c_train,
                is_repair_phase=False,
            )
            em = pack_clean["exec_mask"][idx]
            if bool(em.any()):
                prev_is_l3 = (pack_clean["tgt_l3_rows"][idx][:, :-1] >= 0)
                pad_l3 = torch.cat(
                    [torch.zeros((idx.size(0), 1), dtype=torch.bool, device=device), prev_is_l3], dim=1
                )
                loss_exec = model.exec_state_head.compute_loss(
                    h_seq[em], pack_clean["exec_targets"][idx][em], is_l3_beat_flat=pad_l3[em]
                )
            else:
                loss_exec = loss_wta * 0.0
            loss = loss_wta + loss_exec
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    # Collect On-Policy DAgger Round-0 flawed drafts strictly over `Repo_Train`!
    model.eval()
    dagger_records: List[Dict[str, Any]] = []
    dag_tx_seqs: List[Tuple[Tuple[float, ...], ...]] = []
    dag_ty_seqs: List[Tuple[Tuple[float, ...], ...]] = []

    for idx_t, it in enumerate(train_enc):
        task = it["task"]
        r0_res = synthesize_with_prompt_repair(
            model=model,
            left_brain=left_brain,
            anchor_bank=anchor_bank,
            prompt_io=task.prompt_io,
            allowed_ops=allowed_ops,
            device=device,
            max_repair_rounds=0,
            use_prompt_filter=True,
            num_candidates_per_round=2,
            max_beats=4,
            is_l3_mode=True,
            c_l3_mounted=c_train,
            repo_fn_ids=train_fn_ids,
            helper_sources=train_helper_sources,
            rb_beh_frozen=rb_beh,
        )
        for cand_src in r0_res.round_traces[0].candidates:
            if cand_src == task.gt_source:
                continue
            obs_d = evaluate_candidate_on_prompt_io(
                cand_src, task.prompt_io, helper_map=train_helper_map, allowed_globals=train_fn_ids
            )
            if obs_d.passed_all_prompt and not obs_d.has_vacuous_branch:
                continue
            df_d = encode_program_to_4slot_frames(
                cand_src, anchor_bank, device, c_l3=c_train, fn_to_idx=train_fn_to_idx, max_beats=4
            )
            dag_tx_seqs.append(obs_d.hop2_tx_beh_seq)
            dag_ty_seqs.append(obs_d.hop2_ty_beh_seq)
            dagger_records.append(
                {
                    "goal_io": it["goal_io"],
                    "slot_ids": it["slot_ids"],
                    "l3_row_ids": it["l3_row_ids"],
                    "exec_states": it["exec_states"],
                    "beh_emb": tr_beh_emb[idx_t],
                    "has_repair": True,
                    "draft_frames": df_d,
                    "res_feats": obs_d.per_io_features,
                    "hop2_valid": 1.0 if obs_d.has_valid_hop2_t0 else 0.0,
                }
            )
            break

    if dagger_records:
        with torch.no_grad():
            d_tx = rb_beh(to_device_safe(torch.tensor(dag_tx_seqs, dtype=torch.float32), device))
            d_ty = rb_beh(to_device_safe(torch.tensor(dag_ty_seqs, dtype=torch.float32), device))
        for r_i, rec in enumerate(dagger_records):
            rec["hop2_tx"] = d_tx[r_i]
            rec["hop2_ty"] = d_ty[r_i]

    # Phase 2: Alternating Clean Round-0 Sub-Pass + Vectorized L3 Repair Sub-Pass (`batch_size=128`)
    repair_only_records = structured_repair_records + dagger_records
    pack_repair = _pack_repair_training_dataset(
        repair_only_records, max_target_beats=max_tgt, max_draft_beats=4, is_l3_mode=True, device=device
    )
    n_repair = len(repair_only_records)
    model.train()
    for _ in range(total_epochs - warmup_epochs):
        # 2A. Fast Clean Round-0 pass (keeps Arm_0_Blind_Top1_Decoupled razor-sharp!)
        perm_c = torch.randperm(n_clean, device=device)
        for st in range(0, n_clean, 32):
            idx = perm_c[st : st + 32]
            z_tgt = _embed_l3_beat_frames(
                pack_clean["tgt_slots"][idx], pack_clean["tgt_l3_rows"][idx], anchor_bank, c_train
            )
            m_b = pack_clean["tgt_mask"][idx]
            h_seq = model.forward_unified_teacher_forced(
                pack_clean["goal_io"][idx],
                z_tgt,
                m_b,
                l3_bank=c_train,
                frozen_beh_emb=pack_clean["beh_emb"][idx],
            )
            h_sem = model.extract_sem_state(h_seq, l3_bank=c_train)
            loss_wta, _ = compute_repair_wta_and_l3_margin_loss(
                model=model,
                h_sem_flat=h_sem[m_b],
                target_frames_flat=z_tgt[m_b],
                target_slot_ids_flat=pack_clean["tgt_slots"][idx][m_b],
                anchor_bank=anchor_bank,
                target_l3_rows_flat=pack_clean["tgt_l3_rows"][idx][m_b],
                c_l3=c_train,
                is_repair_phase=False,
            )
            em = pack_clean["exec_mask"][idx]
            if bool(em.any()):
                prev_is_l3 = (pack_clean["tgt_l3_rows"][idx][:, :-1] >= 0)
                pad_l3 = torch.cat(
                    [torch.zeros((idx.size(0), 1), dtype=torch.bool, device=device), prev_is_l3], dim=1
                )
                loss_exec = model.exec_state_head.compute_loss(
                    h_seq[em], pack_clean["exec_targets"][idx][em], is_l3_beat_flat=pad_l3[em]
                )
            else:
                loss_exec = loss_wta * 0.0
            loss = loss_wta + loss_exec
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # 2B. Vectorized L3 Repair pass (`batch_size=128`)
        perm_r = torch.randperm(n_repair, device=device)
        for st in range(0, n_repair, 128):
            idx = perm_r[st : st + 128]
            z_tgt = _embed_l3_beat_frames(
                pack_repair["tgt_slots"][idx], pack_repair["tgt_l3_rows"][idx], anchor_bank, c_train
            )
            m_b = pack_repair["tgt_mask"][idx]
            has_rep = pack_repair["has_repair"][idx]
            resid_f = model.residual_encoder(
                pack_repair["res_feats"][idx],
                hop2_tx_emb=pack_repair["hop2_tx"][idx],
                hop2_ty_emb=pack_repair["hop2_ty"][idx],
                hop2_valid=pack_repair["hop2_valid"][idx],
                l3_bank=c_train,
            )
            h_seq = model.forward_unified_teacher_forced(
                goal_io_seq=pack_repair["goal_io"][idx],
                target_frames=z_tgt,
                target_mask=m_b,
                has_repair_ctx=has_rep,
                draft_frames=pack_repair["draft_frames"][idx],
                draft_mask=pack_repair["draft_mask"][idx],
                resid_frame=resid_f,
                l3_bank=c_train,
                frozen_beh_emb=pack_repair["beh_emb"][idx],
            )
            h_sem = model.extract_sem_state(
                h_seq, l3_bank=c_train, resid_frame=resid_f, has_repair_mask=has_rep
            )
            resid_f_exp = resid_f.unsqueeze(1).expand(-1, m_b.size(1), -1, -1)
            loss_wta, _ = compute_repair_wta_and_l3_margin_loss(
                model=model,
                h_sem_flat=h_sem[m_b],
                target_frames_flat=z_tgt[m_b],
                target_slot_ids_flat=pack_repair["tgt_slots"][idx][m_b],
                anchor_bank=anchor_bank,
                target_l3_rows_flat=pack_repair["tgt_l3_rows"][idx][m_b],
                c_l3=c_train,
                is_repair_phase=True,
                resid_frame_flat=resid_f_exp[m_b],
            )
            em = pack_repair["exec_mask"][idx]
            if bool(em.any()):
                prev_is_l3 = (pack_repair["tgt_l3_rows"][idx][:, :-1] >= 0)
                pad_l3 = torch.cat(
                    [torch.zeros((idx.size(0), 1), dtype=torch.bool, device=device), prev_is_l3], dim=1
                )
                loss_exec = model.exec_state_head.compute_loss(
                    h_seq[em], pack_repair["exec_targets"][idx][em], is_l3_beat_flat=pad_l3[em]
                )
            else:
                loss_exec = loss_wta * 0.0
            loss = loss_wta + 0.5 * loss_exec
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()

    # Evaluate on strictly unseen `Repo_HeldOut` (`fn_01..fn_24`)!
    eval_res = _evaluate_four_controlled_arms(
        val_tasks=val_tasks,
        model=model,
        left_brain=left_brain,
        anchor_bank=anchor_bank,
        allowed_ops=allowed_ops,
        device=device,
        seed=seed,
        max_beats=4,
        is_l3_mode=True,
        c_l3_mounted=c_heldout,
        repo_fn_ids=heldout_fn_ids,
        helper_sources=heldout_helper_sources,
        rb_beh_frozen=rb_beh,
    )

    return {
        "benchmark": "Bench-1C-L3Comp (Cross-Repo Anonymized fn_01..fn_24 L3 Synthesis & Repair, 64 unseen tasks)",
        "elapsed_sec": round(time.time() - t0, 2),
        "step1_ref_141": {"pass1": 0.03125, "pass4_oracle": 0.046875, "ast_only_pass1": 0.0625, "l3_plus_l3_pass1": 0.0},
        "audit": {
            "n_train_repo_funcs": len(train_repo),
            "n_heldout_repo_funcs": len(heldout_repo),
            "n_train_tasks": len(train_tasks),
            "n_structured_repair_pairs": len(structured_repair_records),
            "n_onpolicy_dagger_pairs": len(dagger_records),
            "n_val_tasks": len(val_tasks),
            "n_prompt_io": len(bench["prompt_inputs"]),
            "n_unseen_grade_inputs": len(bench["grade_inputs"]),
            "io_overlap_count": bench["io_overlap_count"],
            "repo_fn_overlap_count": bench["repo_fn_overlap_count"],
            "prompt_grade_input_overlap": bench["prompt_grade_input_overlap"],
            "l3_cartridge_policy": "Frozen Universal Trunk + 5-shot L3 Cartridge Row Tuning (#138 Gate-3)",
            "l3_exec_mse_trunk_scale": model.exec_state_head.l3_trunk_grad_scale,
            "unseen_grade_calls_during_synthesis": 0,
            "val_family_counts": bench["val_family_counts"],
        },
        "arms": eval_res["arms"],
        "deltas": eval_res["deltas"],
    }


# ---------------------------------------------------------------------------
# 5. Markdown Report Renderer (With Verbatim Multi-Round Repair Trajectories)
# ---------------------------------------------------------------------------


def _fmt_pct(ci: Dict[str, float]) -> str:
    return f"{100.0 * ci['mean']:.2f}% [{100.0 * ci['ci_lo']:.2f}, {100.0 * ci['ci_hi']:.2f}]"


def _fmt_pp(ci: Dict[str, float]) -> str:
    sign = "+" if ci["mean"] >= 0 else ""
    return f"{sign}{100.0 * ci['mean']:.2f}pp [{100.0 * ci['ci_lo']:+.2f}, {100.0 * ci['ci_hi']:+.2f}]"


def _select_multiround_repair_showcases(
    l1_arms: Dict[str, Any],
    l3_arms: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Select >= 6 genuine multi-round (`rounds_used >= 1`) repair wins (`8/8 Unseen PASS`)
    covering both `Bench-1C-L1` and `Bench-1C-L3Comp` (including `l3_plus_l3` when solved!),
    plus >= 3 honest failure / prompt-overfit cases."""
    l1_r0_map = {r["task_id"]: r for r in l1_arms["Arm_1_PromptFilter_K4_R0"]["records"]}
    l1_b0_map = {r["task_id"]: r for r in l1_arms["Arm_0_Blind_Top1_Decoupled"]["records"]}
    l3_r0_map = {r["task_id"]: r for r in l3_arms["Arm_1_PromptFilter_K4_R0"]["records"]}
    l3_b0_map = {r["task_id"]: r for r in l3_arms["Arm_0_Blind_Top1_Decoupled"]["records"]}

    def _collect_repair_wins(
        arm3_recs: Sequence[Dict[str, Any]],
        r0_map: Dict[str, Dict[str, Any]],
        b0_map: Dict[str, Dict[str, Any]],
        bench_tag: str,
    ) -> List[Dict[str, Any]]:
        wins: List[Dict[str, Any]] = []
        for rec in arm3_recs:
            tid = rec["task_id"]
            if not rec["unseen_8of8"]:
                continue
            # Prefer true multi-round repairs (`rounds_used >= 1` where Round-0 K=4 failed unseen)
            if rec["rounds_used"] >= 1 and not r0_map[tid]["unseen_8of8"]:
                wins.append(dict(rec, bench=bench_tag, blind_top1=b0_map[tid], r0_filter=r0_map[tid], true_multiround=True))
            elif not b0_map[tid]["unseen_8of8"] and len(rec["round_traces"]) >= 1:
                wins.append(dict(rec, bench=bench_tag, blind_top1=b0_map[tid], r0_filter=r0_map[tid], true_multiround=(rec["rounds_used"] >= 1)))
        wins.sort(
            key=lambda x: (
                0 if x["true_multiround"] else 1,
                0 if x["family"] == "l3_plus_l3" else 1,
                -x["rounds_used"],
            )
        )
        return wins

    wins_l1 = _collect_repair_wins(l1_arms["Arm_3_ExecRepair_R3_Full"]["records"], l1_r0_map, l1_b0_map, "Bench-1C-L1")
    wins_l3 = _collect_repair_wins(l3_arms["Arm_3_ExecRepair_R3_Full"]["records"], l3_r0_map, l3_b0_map, "Bench-1C-L3Comp")

    def _diverse_pick(pool: Sequence[Dict[str, Any]], target_k: int) -> List[Dict[str, Any]]:
        picked: List[Dict[str, Any]] = []
        seen_fams: Set[str] = set()
        for it in pool:
            if it["family"] not in seen_fams and len(picked) < target_k:
                picked.append(it)
                seen_fams.add(it["family"])
        for it in pool:
            if it not in picked and len(picked) < target_k:
                picked.append(it)
        return picked

    picked_wins = _diverse_pick(wins_l1, 4) + _diverse_pick(wins_l3, 4)
    if len(picked_wins) < 6:
        for it in list(wins_l1) + list(wins_l3):
            if it not in picked_wins and len(picked_wins) < 8:
                picked_wins.append(it)

    # Honest failure / prompt-overfit cases (`Arm_3_ExecRepair_R3_Full` where `not unseen_8of8`)
    fails_all: List[Dict[str, Any]] = []
    for bench_tag, recs in (
        ("Bench-1C-L1", l1_arms["Arm_3_ExecRepair_R3_Full"]["records"]),
        ("Bench-1C-L3Comp", l3_arms["Arm_3_ExecRepair_R3_Full"]["records"]),
    ):
        for r in recs:
            if not r["unseen_8of8"]:
                fails_all.append(dict(r, bench=bench_tag, is_overfit=bool(r["prompt_4of4"])))

    # Prioritize at least 1-2 genuine prompt-overfit cases (`4/4 prompt` yet `<8/8 unseen`) + multi-round unresolved cases
    overfits = [f for f in fails_all if f["is_overfit"]]
    unresolved = [f for f in fails_all if not f["is_overfit"]]
    picked_fails: List[Dict[str, Any]] = []
    for f in overfits[:2]:
        picked_fails.append(f)
    for f in _diverse_pick(unresolved, 4):
        if len(picked_fails) < 4 and f not in picked_fails:
            picked_fails.append(f)
    for f in fails_all:
        if len(picked_fails) < 4 and f not in picked_fails:
            picked_fails.append(f)

    return picked_wins, picked_fails


def render_step2a_markdown_report(report: Dict[str, Any]) -> str:
    b_l1 = report["bench_1c_l1"]
    b_l3 = report["bench_1c_l3comp"]
    a_l1 = b_l1["arms"]
    a_l3 = b_l3["arms"]

    lines: List[str] = [
        "# Step-2A 0-CU Prompt-I/O Execution-Feedback Repair & L3-Decouple Report (`#143`)",
        "",
        f"- **Device**: `{report['device']}` (`0 CU`, `HF_HUB_OFFLINE=1`)",
        f"- **Seed**: `{report['seed']}`",
        f"- **Protocol**: `UniversalAnchorSpec(4 x 256-D = 1024-D, max_beat_tokens=20, unit_sphere_per_slot=True)`",
        f"- **Total Wall Time**: `{report['total_elapsed_sec']:.1f}s`",
        "- **Anti-Cheat Guarantee**: `synthesize_with_prompt_repair` structurally accepts ONLY the `4` `prompt_io` examples (`0` calls on the `8` `unseen_grade_io` inputs during synthesis across all arms).",
        "",
        "## Executive Scorecard (`Unseen_8of8_Exec_Pass@1` Headline Metric)",
        "",
        "| Benchmark | `#141` Blind Pass@1 | `Arm_0_Blind_Top1_Decoupled` | `Arm_1_PromptFilter_K4_R0` | `Arm_2_ExecRepair_R1` | **`Arm_3_ExecRepair_R3_Full`** | Paired Gain (`Arm_3 - Arm_0`) | Paired Repair Gain (`Arm_3 - Arm_1`) |",
        "|---|---|---|---|---|---|---|---|",
        f"| **`Bench-1C-L1` (`64` unseen tasks)** | `{100*b_l1['step1_ref_141']['pass1']:.2f}%` | {_fmt_pct(a_l1['Arm_0_Blind_Top1_Decoupled']['unseen_8of8_pass1'])} | {_fmt_pct(a_l1['Arm_1_PromptFilter_K4_R0']['unseen_8of8_pass1'])} | {_fmt_pct(a_l1['Arm_2_ExecRepair_R1']['unseen_8of8_pass1'])} | **{_fmt_pct(a_l1['Arm_3_ExecRepair_R3_Full']['unseen_8of8_pass1'])}** | `{_fmt_pp(b_l1['deltas']['arm3_minus_arm0_unseen'])}` | `{_fmt_pp(b_l1['deltas']['arm3_minus_arm1_unseen'])}` |",
        f"| **`Bench-1C-L3Comp` (`fn_01..fn_24`, `64` unseen tasks)** | `{100*b_l3['step1_ref_141']['pass1']:.2f}%` | {_fmt_pct(a_l3['Arm_0_Blind_Top1_Decoupled']['unseen_8of8_pass1'])} | {_fmt_pct(a_l3['Arm_1_PromptFilter_K4_R0']['unseen_8of8_pass1'])} | {_fmt_pct(a_l3['Arm_2_ExecRepair_R1']['unseen_8of8_pass1'])} | **{_fmt_pct(a_l3['Arm_3_ExecRepair_R3_Full']['unseen_8of8_pass1'])}** | `{_fmt_pp(b_l3['deltas']['arm3_minus_arm0_unseen'])}` | `{_fmt_pp(b_l3['deltas']['arm3_minus_arm1_unseen'])}` |",
        "",
        "---",
        "",
        "## 1. `Bench-1C-L1` Controlled 4-Arm Breakdown (`2–5` Line Pure-L1 Synthesis)",
        "",
        f"- **Audit**: `train_tasks={b_l1['audit']['n_train_tasks']}`, `structured_repair_pairs={b_l1['audit']['n_structured_repair_pairs']}`, "
        f"`onpolicy_dagger_pairs={b_l1['audit']['n_onpolicy_dagger_pairs']}`, `val_tasks={b_l1['audit']['n_val_tasks']}`, "
        f"`ast_overlap={b_l1['audit']['ast_overlap_count']}`, `io_overlap={b_l1['audit']['io_overlap_count']}`, "
        f"`prompt_grade_overlap={b_l1['audit']['prompt_grade_input_overlap']}`, `unseen_grade_calls_during_synthesis={b_l1['audit']['unseen_grade_calls_during_synthesis']}`",
        "",
        "| Controlled Arm | Syntax Valid | Scope Valid | `Prompt_4of4_Pass` [95% CI] | **`Unseen_8of8_Exec_Pass@1` [95% CI]** | Overfit Gap (`Prompt - Unseen`) | Avg Rounds | Avg Prompt Sandbox Evals |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm_name, _, _ in CONTROLLED_ARMS:
        am = a_l1[arm_name]
        lines.append(
            f"| `{arm_name}` | {100*am['syntax_valid']['mean']:.2f}% | {100*am['scope_valid']['mean']:.2f}% | "
            f"{_fmt_pct(am['prompt_4of4'])} | **{_fmt_pct(am['unseen_8of8_pass1'])}** | "
            f"{_fmt_pp(am['prompt_overfit_gap'])} | {am['mean_repair_rounds']:.2f} | {am['mean_prompt_sandbox_evals']:.2f} |"
        )

    lines += [
        "",
        f"- **Paired Bootstrap 95% CIs (`Unseen_8of8_Exec_Pass@1`)**:",
        f"  - `Arm_1 - Arm_0` (`K=4` prompt selection): `{_fmt_pp(b_l1['deltas']['arm1_minus_arm0_unseen'])}`",
        f"  - `Arm_2 - Arm_1` (`1`-round residual repair): `{_fmt_pp(b_l1['deltas']['arm2_minus_arm1_unseen'])}`",
        f"  - `Arm_3 - Arm_1` (`3`-round residual repair): `{_fmt_pp(b_l1['deltas']['arm3_minus_arm1_unseen'])}`",
        f"  - `Arm_3 - Arm_2` (`R=2..3` multi-round gain): `{_fmt_pp(b_l1['deltas']['arm3_minus_arm2_unseen'])}`",
        f"  - `Arm_3 - Arm_0` (Full Step-2A vs Blind Top-1): `{_fmt_pp(b_l1['deltas']['arm3_minus_arm0_unseen'])}`",
        "",
        "### `Bench-1C-L1` Per-Family `Unseen_8of8_Exec_Pass@1` Across All 4 Arms",
        "",
        "| Family (`n_val`) | `Arm_0_Blind_Top1` | `Arm_1_PromptFilter_K4` | `Arm_2_ExecRepair_R1` | **`Arm_3_ExecRepair_R3_Full`** |",
        "|---|---|---|---|---|",
    ]
    for fam, cnt in sorted(b_l1["audit"]["val_family_counts"].items()):
        lines.append(
            f"| `{fam}` (`{cnt}`) | "
            f"{100*a_l1['Arm_0_Blind_Top1_Decoupled']['per_family_unseen_8of8'][fam]:.1f}% | "
            f"{100*a_l1['Arm_1_PromptFilter_K4_R0']['per_family_unseen_8of8'][fam]:.1f}% | "
            f"{100*a_l1['Arm_2_ExecRepair_R1']['per_family_unseen_8of8'][fam]:.1f}% | "
            f"**{100*a_l1['Arm_3_ExecRepair_R3_Full']['per_family_unseen_8of8'][fam]:.1f}%** |"
        )

    # Bench-1C-L3Comp section
    lines += [
        "",
        "---",
        "",
        "## 2. `Bench-1C-L3Comp` Controlled 4-Arm Breakdown (Anonymized `fn_01..fn_24` 5-Shot L3 Cartridge)",
        "",
        f"- **Audit**: `Repo_Train={b_l3['audit']['n_train_repo_funcs']}` -> `Repo_HeldOut={b_l3['audit']['n_heldout_repo_funcs']}` (`fn_01..fn_24`, 0% naming hints), "
        f"`train_tasks={b_l3['audit']['n_train_tasks']}`, `structured_repair_pairs={b_l3['audit']['n_structured_repair_pairs']}`, "
        f"`onpolicy_dagger_pairs={b_l3['audit']['n_onpolicy_dagger_pairs']}`, `val_tasks={b_l3['audit']['n_val_tasks']}`, "
        f"`repo_fn_overlap={b_l3['audit']['repo_fn_overlap_count']}`, `io_overlap={b_l3['audit']['io_overlap_count']}`, "
        f"`l3_exec_mse_trunk_scale={b_l3['audit']['l3_exec_mse_trunk_scale']}`, `unseen_grade_calls_during_synthesis={b_l3['audit']['unseen_grade_calls_during_synthesis']}`",
        f"- **`#141` Reference Baselines**: `Arm_Full_Step1` Pass@1 `3.12%` / Pass@4 `4.69%`, `Arm_ASTOnly_NoExec` Pass@1 `6.25%`, `l3_plus_l3` `0.00%`.",
        "",
        "| Controlled Arm | Syntax Valid | Scope Valid | `Prompt_4of4_Pass` [95% CI] | **`Unseen_8of8_Exec_Pass@1` [95% CI]** | Overfit Gap (`Prompt - Unseen`) | Avg Rounds | Avg Prompt Sandbox Evals |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm_name, _, _ in CONTROLLED_ARMS:
        am = a_l3[arm_name]
        lines.append(
            f"| `{arm_name}` | {100*am['syntax_valid']['mean']:.2f}% | {100*am['scope_valid']['mean']:.2f}% | "
            f"{_fmt_pct(am['prompt_4of4'])} | **{_fmt_pct(am['unseen_8of8_pass1'])}** | "
            f"{_fmt_pp(am['prompt_overfit_gap'])} | {am['mean_repair_rounds']:.2f} | {am['mean_prompt_sandbox_evals']:.2f} |"
        )

    lines += [
        "",
        f"- **Paired Bootstrap 95% CIs (`Unseen_8of8_Exec_Pass@1`)**:",
        f"  - `Arm_1 - Arm_0` (`K=4` prompt selection): `{_fmt_pp(b_l3['deltas']['arm1_minus_arm0_unseen'])}`",
        f"  - `Arm_2 - Arm_1` (`1`-round residual repair): `{_fmt_pp(b_l3['deltas']['arm2_minus_arm1_unseen'])}`",
        f"  - `Arm_3 - Arm_1` (`3`-round residual repair): `{_fmt_pp(b_l3['deltas']['arm3_minus_arm1_unseen'])}`",
        f"  - `Arm_3 - Arm_2` (`R=2..3` multi-round gain): `{_fmt_pp(b_l3['deltas']['arm3_minus_arm2_unseen'])}`",
        f"  - `Arm_3 - Arm_0` (Full Step-2A vs Blind Top-1): `{_fmt_pp(b_l3['deltas']['arm3_minus_arm0_unseen'])}`",
        "",
        "### `Bench-1C-L3Comp` Per-Family `Unseen_8of8_Exec_Pass@1` Across All 4 Arms (Tracking `l3_plus_l3`!)",
        "",
        "| Family (`n_val`) | `#141` Blind Pass@1 | `Arm_0_Blind_Top1_Decoupled` | `Arm_1_PromptFilter_K4` | `Arm_2_ExecRepair_R1` | **`Arm_3_ExecRepair_R3_Full`** |",
        "|---|---|---|---|---|---|",
    ]
    ref_l3_fam = {"l3_plus_l1": 2.8, "l3_plus_l1_l1": 7.1, "l3_plus_l3": 0.0}
    for fam, cnt in sorted(b_l3["audit"]["val_family_counts"].items()):
        lines.append(
            f"| `{fam}` (`{cnt}`) | {ref_l3_fam.get(fam, 0.0):.1f}% | "
            f"{100*a_l3['Arm_0_Blind_Top1_Decoupled']['per_family_unseen_8of8'][fam]:.1f}% | "
            f"{100*a_l3['Arm_1_PromptFilter_K4_R0']['per_family_unseen_8of8'][fam]:.1f}% | "
            f"{100*a_l3['Arm_2_ExecRepair_R1']['per_family_unseen_8of8'][fam]:.1f}% | "
            f"**{100*a_l3['Arm_3_ExecRepair_R3_Full']['per_family_unseen_8of8'][fam]:.1f}%** |"
        )

    # Mandatory Verbatim Multi-Round Repair Showcase
    picked_wins, picked_fails = _select_multiround_repair_showcases(a_l1, a_l3)
    lines += [
        "",
        "---",
        "",
        "## 3. Verbatim Multi-Round Execute-and-Repair Showcase (`Arm_3_ExecRepair_R3_Full`)",
        "",
        f"### Genuine Multi-Round Repair Trajectories -> `8/8` Unseen Sandbox PASS ({len(picked_wins)} Verbatim Trajectories)",
        "",
    ]
    for idx, rec in enumerate(picked_wins, start=1):
        io_str = ", ".join(f"({x}, {y})->{o}" for x, y, o in rec["prompt_io"])
        rtraces = rec["round_traces"]
        r0_tr = rtraces[0]
        lines += [
            f"#### Repair Trajectory #{idx}: `{rec['bench']}` / `{rec['task_id']}` (`{rec['family']}`) — **Repaired in Round {rec['rounds_used']}** (`evals={rec['prompt_sandbox_evals']}`)",
            f"- **Goal Prompt I/O (4 examples)**: `{io_str}`",
            "- **GT Reference Function** (hidden during synthesis):",
            "```python",
            rec["gt_source"],
            "```",
            f"- **Round-0 Flawed Draft** (`selected_prompt_pass={r0_tr['selected_prompt_passed']}/4`):",
            "```python",
            r0_tr["selected_candidate"],
            "```",
            f"- **Round-0 Prompt Sandbox Residual**: `{r0_tr['selected_residual_summary']}`",
        ]
        for rt in rtraces[1:]:
            lines += [
                f"- **Round-{rt['round_idx']} Right-Brain Repaired Candidate** (`selected_prompt_pass={rt['selected_prompt_passed']}/4`, `round_cands_pass={rt['candidate_prompt_passes']}`):",
                "```python",
                rt["selected_candidate"],
                "```",
                f"  - *Round-{rt['round_idx']} Prompt Residual*: `{rt['selected_residual_summary']}`",
            ]
        lines += [
            "- **Strict Unseen 8-Case Grading Verdict**: `PASS (8/8 unseen test inputs matched)`",
            "",
        ]

    lines += [
        f"### Honest Failure & Prompt-Overfit Analysis ({len(picked_fails)} Verbatim Cases)",
        "",
    ]
    for idx, rec in enumerate(picked_fails, start=1):
        io_str = ", ".join(f"({x}, {y})->{o}" for x, y, o in rec["prompt_io"])
        tag = "PROMPT-OVERFIT (4/4 Prompt PASS, Unseen FAIL)" if rec["is_overfit"] else f"UNRESOLVED AFTER {rec['rounds_used']} REPAIR ROUNDS"
        r0_tr = rec["round_traces"][0]
        lines += [
            f"#### Honest Failure #{idx}: `{rec['bench']}` / `{rec['task_id']}` (`{rec['family']}`) — **{tag}**",
            f"- **Goal Prompt I/O (4 examples)**: `{io_str}`",
            "- **GT Reference Function**:",
            "```python",
            rec["gt_source"],
            "```",
            f"- **Round-0 Draft** (`prompt_pass={r0_tr['selected_prompt_passed']}/4`):",
            "```python",
            r0_tr["selected_candidate"],
            "```",
            f"- **Final Selected Candidate after Round {rec['rounds_used']}** (`prompt_pass={rec['prompt_passed_cases']}/4`):",
            "```python",
            rec["final_source"],
            "```",
            f"- **Unseen 8-Case Grading Verdict**: `FAIL ({rec['unseen_passed_cases']}/{rec['unseen_total_cases']} unseen passed — {rec['unseen_first_error']})`",
            "",
        ]

    return "\n".join(lines)


def _strip_raw_vectors_for_json(bench_dict: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(bench_dict)
    clean_arms: Dict[str, Any] = {}
    for k, arm in bench_dict["arms"].items():
        clean_arms[k] = {ak: av for ak, av in arm.items() if ak not in ("prompt_vec", "unseen_vec")}
    out["arms"] = clean_arms
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Step-2A 0-CU Execution-Feedback Repair & L3-Decouple Probe")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out_dir",
        type=str,
        default="code_anchor/probes/results/step2a_exec_repair_143",
    )
    args = parser.parse_args()

    t_all = time.time()
    device = select_device(args.device)
    spec = UniversalAnchorSpec(num_slots=4, slot_dim=256, max_beat_tokens=20, unit_sphere_per_slot=True)
    print(f"[Step-2A Code-Anchor Repair Probe #143] device={device} seed={args.seed} spec=4x{spec.slot_dim}", flush=True)

    print("\n=== Running Bench-1C-L1: 4-Arm Execute-and-Repair Evaluation (64 unseen tasks) ===", flush=True)
    b_l1 = run_step2a_bench_1c_l1(spec=spec, device=device, seed=args.seed)
    a1 = b_l1["arms"]
    print(
        f"[Bench-1C-L1] done in {b_l1['elapsed_sec']}s | Unseen_8of8: "
        f"Arm0={100*a1['Arm_0_Blind_Top1_Decoupled']['unseen_8of8_pass1']['mean']:.2f}% -> "
        f"Arm1(K4)={100*a1['Arm_1_PromptFilter_K4_R0']['unseen_8of8_pass1']['mean']:.2f}% -> "
        f"Arm2(R1)={100*a1['Arm_2_ExecRepair_R1']['unseen_8of8_pass1']['mean']:.2f}% -> "
        f"Arm3(R3)={100*a1['Arm_3_ExecRepair_R3_Full']['unseen_8of8_pass1']['mean']:.2f}%",
        flush=True,
    )

    print("\n=== Running Bench-1C-L3Comp: L3-Decoupled + 4-Arm Execute-and-Repair (fn_01..fn_24, 64 unseen tasks) ===", flush=True)
    b_l3 = run_step2a_bench_1c_l3comp(spec=spec, device=device, seed=args.seed)
    a3 = b_l3["arms"]
    print(
        f"[Bench-1C-L3Comp] done in {b_l3['elapsed_sec']}s | Unseen_8of8: "
        f"Arm0={100*a3['Arm_0_Blind_Top1_Decoupled']['unseen_8of8_pass1']['mean']:.2f}% -> "
        f"Arm1(K4)={100*a3['Arm_1_PromptFilter_K4_R0']['unseen_8of8_pass1']['mean']:.2f}% -> "
        f"Arm2(R1)={100*a3['Arm_2_ExecRepair_R1']['unseen_8of8_pass1']['mean']:.2f}% -> "
        f"Arm3(R3)={100*a3['Arm_3_ExecRepair_R3_Full']['unseen_8of8_pass1']['mean']:.2f}% | "
        f"l3_plus_l3={100*a3['Arm_3_ExecRepair_R3_Full']['per_family_unseen_8of8'].get('l3_plus_l3', 0.0):.2f}%",
        flush=True,
    )

    raw_report = {
        "task_id": "code_anchor_step2a_exec_feedback_repair_and_l3_decouple_143",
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
        "bench_1c_l1": b_l1,
        "bench_1c_l3comp": b_l3,
    }

    md_text = render_step2a_markdown_report(raw_report)
    json_report = {
        **raw_report,
        "bench_1c_l1": _strip_raw_vectors_for_json(b_l1),
        "bench_1c_l3comp": _strip_raw_vectors_for_json(b_l3),
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "step2a_report.json")
    md_path = os.path.join(args.out_dir, "step2a_report.md")
    with open(json_path, "w", encoding="utf-8") as fj:
        json.dump(json_report, fj, indent=2, ensure_ascii=False)
    with open(md_path, "w", encoding="utf-8") as fm:
        fm.write(md_text)

    print(f"\n[Step-2A Complete] total={raw_report['total_elapsed_sec']}s", flush=True)
    print(f"  JSON: {json_path}", flush=True)
    print(f"  MD:   {md_path}", flush=True)


if __name__ == "__main__":
    main()
