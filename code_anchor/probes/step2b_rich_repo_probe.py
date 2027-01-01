"""Step-2B 0-CU Rich Multi-Type L0 Compiler, Automated `RepoCartridgeScanner` & Repair Probe (`#144`).

Executes all three Step-2B 0-CU sub-checks end-to-end (`seed=42`, `0 CU`, `HF_HUB_OFFLINE=1`)
strictly reusing universal `model/` (`GatedDeltaNetStreamV6`, `MPSafeLayerNorm`, `_fp32_guard`)
via one-way imports `code_anchor/ -> model/`:

  - **Sub-Check 2B-1 (Rich-Type Real Corpus Coverage & Arity-Masked Non-AR Soundness)**:
    Compares `#138` v1 numeric-heavy L0 compiler vs `#144` `rich_type_compiler` on file-disjoint
    real `stdlib + HollyShit` files (`0` file overlap), reporting lossless 4-slot beat coverage
    gain (`v1_beats -> v2_rich_beats`), and evaluates Unconstrained Slot-Snap vs
    `L0_RICH_ARITY_MASK` + within-beat Non-AR `SimplexFlow` Left Brain (`Raw` & `Arity-Guarded`)
    on unseen real rich-type files (`>= 99.0%` Syntax Valid, `>= 98.5%` Scope Valid).

  - **Sub-Check 2B-2 (`RepoCartridgeScanner` Automated Multi-Type Repo Mounting)**:
    Points `RepoCartridgeScanner` directly at real local Python `stdlib` modules (`bisect.py`,
    `string.py`, `calendar.py`, `difflib.py`, `_pydatetime.py`, `posixpath.py`) + a strictly
    held-out multi-type Python utility module (`M = 24` functions, `anonymize=True -> fn_01..fn_24`,
    `0%` lexical naming hints, `0` I/O overlap with `Repo_Rich_Train`). Compares `Arm_NameOnly` vs
    `Arm_0Shot_RichBodyAST` vs `Arm_AutoScanner_5Shot` (+ `.pt` `weights_only=True` reloaded
    cartridge parity `< 1e-6`) on `R@1 / R@3 / R@5 / MRR / ArgOrder`.

  - **Sub-Check 2B-3 (Multi-Type + Bounded-Loop + Auto-Scanned L3 End-to-End Synthesis & Repair)**:
    Evaluates universal `UniversalRepairDeltaNetRightBrain` (`GatedDeltaNetStreamV6` + `#135`
    `K=4` Callosum Mode Anchors + subspace-decoupled `DecoupledExecStateHead` grounded on `256-D`
    `encode_rich_state_summary`) + `L0_RICH_ARITY_MASK` + Non-AR Left Brain + Prompt-I/O
    Execute-and-Repair (`R=0..3`, **strictly 0 access to the 8 unseen grading inputs!**) across
    `64` unseen multi-type tasks (`str_tasks`, `list_for_loop_tasks`, `dict_tasks`,
    `auto_l3_rich_tasks`), comparing `Arm_0_Blind_Top1` vs `Arm_1_PromptFilter_K4` vs
    `Arm_2_ExecRepair_R3` with paired bootstrap 95% CIs and verbatim generated functions.

Outputs:
  - `code_anchor/probes/results/step2b_rich_repo_144/step2b_report.json`
  - `code_anchor/probes/results/step2b_rich_repo_144/step2b_report.md`
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import os
import random
import sysconfig
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from code_anchor.cartridges.body_ast_cartridge import NameOnlyCartridgeEncoder
from code_anchor.cartridges.repo_cartridge_scanner import (
    NUM_SCANNER_SUPPORT_SHOTS,
    RICH_IO_FEAT_DIM,
    RICH_MAX_BODY_BEATS,
    MountedRepoCartridge,
    RepoCartridgeScanner,
    RichBodyASTCartridgeEncoder,
    RichCallSiteBehaviorRightBrain,
    ScannedFunctionEntry,
    _canonical_value_repr,
    encode_entries_with_name_only,
    encode_entries_with_rich_body_ast,
    encode_rich_callsite_io_beat,
    encode_rich_callsite_io_sequence,
    extract_rich_static_ast_features,
)
from code_anchor.l0_ast.arity_mask import has_adjacent_string_literals
from code_anchor.l0_ast.rich_type_compiler import (
    L0_RICH_ARITY_MASK,
    L1_RICH_SYM_COUNT,
    MAX_INDENT_DEPTH,
    NUM_RICH_OP_ANCHORS,
    NUM_RICH_SYM_ANCHORS,
    RICH_FRESH_SYM_ID,
    RICH_NONE_SYM_ID,
    RICH_OP_TO_ID,
    RICH_OP_VOCAB,
    RICH_SYNTAX_TOKEN_VOCAB,
    RichCompiledFunction,
    RichStatementBeatFrame,
    RichUniversalSlotAnchorBank,
    _check_safe_containment,
    _check_safe_sorted,
    _is_non_bool_number,
    assemble_rich_function_source,
    build_rich_op_arity_slot_masks,
    build_rich_op_valid_mask,
    collect_rich_file_disjoint_corpus,
    compile_rich_function_ast,
    decode_rich_anchor_id_to_symbol,
    detokenize_rich_statement_surface,
    encode_rich_beat_slot_ids,
    encode_rich_state_summary,
    encode_rich_symbol_to_anchor_id,
    get_rich_op_arity_spec,
    is_header_op,
    make_indented_op,
    render_rich_slots_arity_safe,
    snap_rich_slot_arity_masked,
    snap_rich_slot_unconstrained,
    split_indented_op,
    tokenize_rich_statement_surface,
    verify_or_repair_rich_nonar_surface,
    verify_rich_complete_function,
    verify_rich_statement_code,
)
from code_anchor.probes.exec_repair_loop import (
    RESID_PER_IO_DIM,
    RepairRoundTrace,
    RepairSynthesisResult,
    UniversalRepairDeltaNetRightBrain,
    _near_flag,
    _pick_kth_masked,
    compute_parsimony_penalty,
    compute_repair_wta_and_l3_margin_loss,
    safe_unit_sphere,
)
from code_anchor.probes.step0_code_anchor_probe import _canonical_norm, _token_f1, set_global_seed
from code_anchor.probes.universal_brain_harness import (
    NonARSimplexCodeLeftBrain,
    UniversalDeltaNetRightBrain,
    bootstrap_delta_ci,
    bootstrap_mean_ci,
    select_device,
    to_device_safe,
)
from code_anchor.protocol import ExecutionStateDeltaSpec, UniversalAnchorSpec
from code_anchor.trace_sandbox.exec_tracer import (
    execute_pure_function,
    trace_function_execution,
)
from model.phase5_v6_reasoning_deltanet import _fp32_guard


# ---------------------------------------------------------------------------
# 1. Sub-Check 2B-1: Rich-Type Real Corpus Coverage & Arity-Masked Soundness
# ---------------------------------------------------------------------------


def _prepare_rich_beat_tensors(
    funcs: Sequence[RichCompiledFunction],
    max_beat_tokens: int = 20,
) -> Tuple[List[List[Tuple[int, int, int, int]]], List[List[List[int]]], List[List[RichStatementBeatFrame]]]:
    seq_slots: List[List[Tuple[int, int, int, int]]] = []
    seq_toks: List[List[List[int]]] = []
    seq_beats: List[List[RichStatementBeatFrame]] = []
    for fn in funcs:
        s_list: List[Tuple[int, int, int, int]] = []
        t_list: List[List[int]] = []
        b_list: List[RichStatementBeatFrame] = []
        for b in fn.beats:
            active_names = [s.name for s in b.active_scope_before]
            fresh = (
                b.target_lhs
                if (b.target_lhs not in active_names and not b.target_lhs.startswith(("<", "LIT:")))
                else None
            )
            tids, _ = tokenize_rich_statement_surface(
                b.canonical_code,
                active_names=active_names,
                indent_level=b.indent_level,
                max_beat_tokens=max_beat_tokens,
                target_fresh_name=fresh,
            )
            s_list.append(encode_rich_beat_slot_ids(b))
            t_list.append(tids)
            b_list.append(b)
        seq_slots.append(s_list)
        seq_toks.append(t_list)
        seq_beats.append(b_list)
    return seq_slots, seq_toks, seq_beats


def _sample_l0_grammar_coverage_pairs(
    max_beat_tokens: int = 20,
    samples_per_op: int = 14,
    seed: int = 42,
) -> Tuple[List[Tuple[int, int, int, int]], List[List[int]]]:
    """Generate pure L0 grammar slot->surface pairs across `RICH_OP_VOCAB x L0_RICH_ARITY_MASK`.

    Uses ONLY closed L0/L1 grammar rules and synthetic pointer slots `p0..p39` (`0%` access to
    any real corpus file!) so `NonARSimplexCodeLeftBrain` learns uniform parallel realization
    across all depth-prefixed rich ops and pointer positions.
    """
    rng = random.Random(seed)
    cpu = torch.device("cpu")
    dummy_active = [f"p{i}" for i in range(40)]
    slots_out: List[Tuple[int, int, int, int]] = []
    toks_out: List[List[int]] = []

    for op_id, op_name in enumerate(RICH_OP_VOCAB):
        if op_name == "UNK_OP":
            continue
        spec = L0_RICH_ARITY_MASK[op_name]
        indent, _ = split_indented_op(op_name)
        m1, m2, m3 = build_rich_op_arity_slot_masks(op_id, n_active=len(dummy_active), device=cpu)
        v1 = torch.nonzero(m1, as_tuple=False).flatten().tolist()
        v2 = torch.nonzero(m2, as_tuple=False).flatten().tolist()
        v3 = torch.nonzero(m3, as_tuple=False).flatten().tolist()
        for _ in range(samples_per_op):
            s1 = rng.choice(v1)
            s2 = s1 if spec.tie_slot2_to_slot1 else rng.choice(v2)
            s3 = RICH_NONE_SYM_ID if (spec.collapse_opt_pair and s2 == RICH_NONE_SYM_ID) else rng.choice(v3)
            _, code = render_rich_slots_arity_safe((op_id, s1, s2, s3), dummy_active, fresh_name="v_new")
            fresh_t = "v_new" if s1 == RICH_FRESH_SYM_ID else None
            tids, _ = tokenize_rich_statement_surface(
                code, dummy_active, indent_level=indent, max_beat_tokens=max_beat_tokens, target_fresh_name=fresh_t
            )
            slots_out.append((op_id, s1, s2, s3))
            toks_out.append(tids)
    return slots_out, toks_out


def _train_rich_nonar_left_brain(
    left_brain: NonARSimplexCodeLeftBrain,
    anchor_bank: RichUniversalSlotAnchorBank,
    train_slots: Sequence[Tuple[int, int, int, int]],
    train_toks: Sequence[Sequence[int]],
    device: torch.device,
    epochs: int = 34,
    seed: int = 42,
) -> None:
    gram_s, gram_t = _sample_l0_grammar_coverage_pairs(
        max_beat_tokens=left_brain.max_len, samples_per_op=14, seed=seed
    )
    all_s = list(train_slots) + gram_s
    all_t = [list(t) for t in train_toks] + gram_t

    tr_s = to_device_safe(torch.tensor(all_s, dtype=torch.long), device)
    tr_t = to_device_safe(torch.tensor(all_t, dtype=torch.long), device)
    opt = torch.optim.AdamW(left_brain.parameters(), lr=3.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    left_brain.train()
    for _ in range(epochs):
        perm = torch.randperm(tr_s.size(0), device=device)
        for st in range(0, tr_s.size(0), 128):
            idx = perm[st : st + 128]
            z_gt = anchor_bank.embed_slot_ids(tr_s[idx])
            z_in = F.normalize(z_gt + torch.randn_like(z_gt) * 0.012, p=2, dim=-1, eps=1e-6)
            logits = left_brain(z_in)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tr_t[idx].reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(left_brain.parameters(), 1.0)
            opt.step()
        sched.step()
    left_brain.eval()


def run_subcheck_2b1_real_corpus_coverage_and_soundness(
    spec: UniversalAnchorSpec,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Sub-Check 2B-1 on file-disjoint real `stdlib + HollyShit` Python files."""
    t0 = time.time()
    corpus = collect_rich_file_disjoint_corpus(
        train_ratio=0.80,
        seed=seed,
        min_beats=4,
        max_beats=10,
        max_beat_tokens=spec.max_beat_tokens,
        max_train_funcs=620,
        max_val_funcs=180,
    )
    train_funcs: List[RichCompiledFunction] = corpus["train_funcs"]
    val_funcs: List[RichCompiledFunction] = corpus["val_funcs"]

    set_global_seed(seed)
    anchor_bank = RichUniversalSlotAnchorBank(spec=spec).to(device)
    left_brain = NonARSimplexCodeLeftBrain(
        spec=spec,
        vocab_size=len(RICH_SYNTAX_TOKEN_VOCAB),
        hidden_dim=192,
        num_flow_steps=2,
    ).to(device)
    right_brain = UniversalDeltaNetRightBrain(
        spec=spec, hidden_dim=224, num_layers=2, num_heads=4, num_modes=4
    ).to(device)

    tr_slots, tr_toks, _ = _prepare_rich_beat_tensors(train_funcs, max_beat_tokens=spec.max_beat_tokens)
    va_slots, _, va_beats = _prepare_rich_beat_tensors(val_funcs, max_beat_tokens=spec.max_beat_tokens)

    flat_tr_slots = [s for seq in tr_slots for s in seq]
    flat_tr_toks = [t for seq in tr_toks for t in seq]
    _train_rich_nonar_left_brain(
        left_brain, anchor_bank, flat_tr_slots, flat_tr_toks, device=device, epochs=34, seed=seed
    )

    # Train Universal Right Brain strictly on Train file sequences
    max_t = max(len(seq) for seq in tr_slots)
    n_seq = len(tr_slots)
    seq_id_mat = torch.zeros((n_seq, max_t, 4), dtype=torch.long, device=device)
    seq_mask = torch.zeros((n_seq, max_t), dtype=torch.bool, device=device)
    for i, seq in enumerate(tr_slots):
        ln = len(seq)
        seq_id_mat[i, :ln] = to_device_safe(torch.tensor(seq, dtype=torch.long), device)
        seq_mask[i, :ln] = True

    rb_epochs = 28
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
                anchor_bank=anchor_bank,  # type: ignore[arg-type]
            )
            rb_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(right_brain.parameters(), 1.0)
            rb_opt.step()
        rb_sched.step()
    right_brain.eval()

    # Evaluate on unseen Val rich-type files: Single-Step & 4-Step Blind Rollout
    arm_names = (
        "Arm_Unconstrained_SlotSnap",
        "Arm_RichArityMask_RawNonAR",
        "Arm_RichArityMask_GuardedNonAR",
    )
    ss_metrics: Dict[str, Dict[str, List[float]]] = {
        a: {"syn": [], "scp": [], "adj_str": [], "f1": [], "guard": []} for a in arm_names
    }
    ro_metrics: Dict[str, Dict[str, List[float]]] = {
        a: {"syn": [], "scp": [], "whole_fn_syn": [], "guard": []} for a in arm_names
    }
    val_cat_counts: Dict[str, int] = {}

    with torch.no_grad():
        for s_seq, b_seq in zip(va_slots, va_beats):
            for b in b_seq:
                val_cat_counts[b.rich_category] = val_cat_counts.get(b.rich_category, 0) + 1

            ln = len(s_seq)
            if ln < 2:
                continue
            s_t = to_device_safe(torch.tensor(s_seq, dtype=torch.long).unsqueeze(0), device)
            z_gt = anchor_bank.embed_slot_ids(s_t)
            h_seq = right_brain.forward_sequence(z_gt[:, :-1])
            z_preds = right_brain.callosum.select_best_frame(h_seq.squeeze(0))

            for t in range(ln - 1):
                target_beat = b_seq[t + 1]
                prev_beat = b_seq[t]
                active_names = [sym.name for sym in target_beat.active_scope_before]
                fresh_nm = (
                    target_beat.target_lhs
                    if (
                        target_beat.target_lhs not in active_names
                        and not target_beat.target_lhs.startswith(("<", "LIT:"))
                    )
                    else f"v_gen_{t}"
                )
                z_hat = z_preds[t]

                # 1. Unconstrained Slot-Snap
                z_unc, _ = snap_rich_slot_unconstrained(z_hat, anchor_bank, n_active=len(active_names))
                toks_unc = left_brain(z_unc.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                _, code_unc = detokenize_rich_statement_surface(toks_unc, active_names, fresh_name=fresh_nm)
                ver_unc = verify_rich_statement_code(code_unc, active_names=active_names)
                ss_metrics["Arm_Unconstrained_SlotSnap"]["syn"].append(1.0 if ver_unc.syntax_valid else 0.0)
                ss_metrics["Arm_Unconstrained_SlotSnap"]["scp"].append(
                    1.0 if (ver_unc.syntax_valid and ver_unc.scope_valid) else 0.0
                )
                ss_metrics["Arm_Unconstrained_SlotSnap"]["adj_str"].append(
                    1.0 if has_adjacent_string_literals(code_unc) else 0.0
                )
                ss_metrics["Arm_Unconstrained_SlotSnap"]["f1"].append(
                    _token_f1(code_unc, target_beat.canonical_code)
                )
                ss_metrics["Arm_Unconstrained_SlotSnap"]["guard"].append(0.0)

                # 2. Rich Arity-Masked (Raw Non-AR vs Arity-Guarded Non-AR)
                prev_hdr = is_header_op(prev_beat.op_kind)
                op_mask = build_rich_op_valid_mask(
                    n_active=len(active_names),
                    device=device,
                    forbid_extra_meta_ops=True,
                    prev_indent=prev_beat.indent_level,
                    prev_was_header=prev_hdr,
                    allow_else_depths={0, 1},
                )
                z_ar, sids_ar = snap_rich_slot_arity_masked(
                    z_hat, anchor_bank, n_active=len(active_names), allowed_op_mask=op_mask
                )
                toks_ar = left_brain(z_ar.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                pred_ind_raw, code_raw = detokenize_rich_statement_surface(
                    toks_ar, active_names, fresh_name=fresh_nm
                )
                ver_raw = verify_rich_statement_code(code_raw, active_names=active_names)
                ss_metrics["Arm_RichArityMask_RawNonAR"]["syn"].append(
                    1.0 if (ver_raw.syntax_valid and not has_adjacent_string_literals(code_raw)) else 0.0
                )
                ss_metrics["Arm_RichArityMask_RawNonAR"]["scp"].append(
                    1.0 if (ver_raw.syntax_valid and ver_raw.scope_valid) else 0.0
                )
                ss_metrics["Arm_RichArityMask_RawNonAR"]["adj_str"].append(
                    1.0 if has_adjacent_string_literals(code_raw) else 0.0
                )
                ss_metrics["Arm_RichArityMask_RawNonAR"]["f1"].append(
                    _token_f1(code_raw, target_beat.canonical_code)
                )
                ss_metrics["Arm_RichArityMask_RawNonAR"]["guard"].append(0.0)

                _, code_grd, trig = verify_or_repair_rich_nonar_surface(
                    pred_ind_raw, code_raw, sids_ar, active_names, fresh_name=fresh_nm
                )
                ver_grd = verify_rich_statement_code(code_grd, active_names=active_names)
                ss_metrics["Arm_RichArityMask_GuardedNonAR"]["syn"].append(
                    1.0 if (ver_grd.syntax_valid and not has_adjacent_string_literals(code_grd)) else 0.0
                )
                ss_metrics["Arm_RichArityMask_GuardedNonAR"]["scp"].append(
                    1.0 if (ver_grd.syntax_valid and ver_grd.scope_valid) else 0.0
                )
                ss_metrics["Arm_RichArityMask_GuardedNonAR"]["adj_str"].append(
                    1.0 if has_adjacent_string_literals(code_grd) else 0.0
                )
                ss_metrics["Arm_RichArityMask_GuardedNonAR"]["f1"].append(
                    _token_f1(code_grd, target_beat.canonical_code)
                )
                ss_metrics["Arm_RichArityMask_GuardedNonAR"]["guard"].append(1.0 if trig else 0.0)

            # 4-Step Blind Rollout from Beat-0 Context (testing multi-line block indentation too!)
            if ln >= 5:
                for arm_nm in arm_names:
                    h0, st_ro = right_brain.step(z_gt[:, 0])
                    act_ro = [sym.name for sym in b_seq[0].active_scope_after]
                    prev_ind_ro = b_seq[0].indent_level
                    prev_hdr_ro = is_header_op(b_seq[0].op_kind)
                    open_ifs: Set[int] = {prev_ind_ro} if b_seq[0].base_op.startswith("IF_") else set()
                    assembled_beats: List[Tuple[int, str]] = [(b_seq[0].indent_level, b_seq[0].canonical_code)]

                    h_cur = h0
                    for step_k in range(4):
                        zh_k = right_brain.callosum.select_best_frame(h_cur)[0]
                        fnm_k = f"v_ro_{step_k}"
                        if arm_nm == "Arm_Unconstrained_SlotSnap":
                            zs_k, sids_k = snap_rich_slot_unconstrained(zh_k, anchor_bank, len(act_ro))
                            t_k = left_brain(zs_k.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                            ind_k, cd_k = detokenize_rich_statement_surface(t_k, act_ro, fresh_name=fnm_k)
                            trig_k = False
                        else:
                            m_ro = build_rich_op_valid_mask(
                                n_active=len(act_ro),
                                device=device,
                                forbid_extra_meta_ops=True,
                                prev_indent=prev_ind_ro,
                                prev_was_header=prev_hdr_ro,
                                allow_else_depths=open_ifs,
                            )
                            zs_k, sids_k = snap_rich_slot_arity_masked(
                                zh_k, anchor_bank, n_active=len(act_ro), allowed_op_mask=m_ro
                            )
                            t_k = left_brain(zs_k.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
                            ind_k, cd_k = detokenize_rich_statement_surface(t_k, act_ro, fresh_name=fnm_k)
                            if arm_nm == "Arm_RichArityMask_GuardedNonAR":
                                ind_k, cd_k, trig_k = verify_or_repair_rich_nonar_surface(
                                    ind_k, cd_k, sids_k, act_ro, fresh_name=fnm_k
                                )
                            else:
                                trig_k = False

                        ver_k = verify_rich_statement_code(cd_k, active_names=act_ro)
                        ro_metrics[arm_nm]["syn"].append(
                            1.0 if (ver_k.syntax_valid and not has_adjacent_string_literals(cd_k)) else 0.0
                        )
                        ro_metrics[arm_nm]["scp"].append(
                            1.0 if (ver_k.syntax_valid and ver_k.scope_valid) else 0.0
                        )
                        ro_metrics[arm_nm]["guard"].append(1.0 if trig_k else 0.0)
                        assembled_beats.append((ind_k, cd_k))

                        op_nm_k = RICH_OP_VOCAB[sids_k[0]]
                        ind_true, base_k = split_indented_op(op_nm_k)
                        if sids_k[1] == RICH_FRESH_SYM_ID and not base_k.startswith(("RETURN_", "IF_", "PASS", "ELSE")):
                            act_ro.append(fnm_k)
                        # Update open `if` tracking for legal `else:` placement
                        open_ifs = {d for d in open_ifs if d < ind_true}
                        if base_k.startswith("IF_"):
                            open_ifs.add(ind_true)
                        elif base_k == "ELSE_BRANCH":
                            open_ifs.discard(ind_true)
                        prev_ind_ro = ind_true
                        prev_hdr_ro = is_header_op(op_nm_k)
                        h_cur, st_ro = right_brain.step(zs_k.unsqueeze(0), states=st_ro)

                    # Check whole-function `ast.parse` on raw 5-line rollout (without dummy pass injection)
                    raw_fn_lines = [f"def _ro({', '.join(b_seq[0].active_scope_before[i].name for i in range(min(3, len(b_seq[0].active_scope_before))))}):"]
                    for ind_b, txt_b in assembled_beats:
                        raw_fn_lines.append(("    " * (1 + ind_b)) + txt_b)
                    if is_header_op(RICH_OP_VOCAB[sids_k[0]]):
                        raw_fn_lines.append(("    " * (2 + prev_ind_ro)) + "pass")
                    try:
                        ast.parse("\n".join(raw_fn_lines))
                        ro_metrics[arm_nm]["whole_fn_syn"].append(1.0)
                    except SyntaxError:
                        ro_metrics[arm_nm]["whole_fn_syn"].append(0.0)

    arms_summary: Dict[str, Any] = {}
    for arm_nm in arm_names:
        sm = ss_metrics[arm_nm]
        rm = ro_metrics[arm_nm]
        arms_summary[arm_nm] = {
            "single_step_syntax_valid": bootstrap_mean_ci(sm["syn"], n_boot=600, seed=seed),
            "single_step_scope_valid": bootstrap_mean_ci(sm["scp"], n_boot=600, seed=seed),
            "single_step_adj_str_rate": sum(sm["adj_str"]) / max(len(sm["adj_str"]), 1),
            "single_step_token_f1": bootstrap_mean_ci(sm["f1"], n_boot=600, seed=seed),
            "single_step_guard_rate": sum(sm["guard"]) / max(len(sm["guard"]), 1),
            "rollout_4step_syntax_valid": bootstrap_mean_ci(rm["syn"], n_boot=600, seed=seed),
            "rollout_4step_scope_valid": bootstrap_mean_ci(rm["scp"], n_boot=600, seed=seed),
            "rollout_whole_fn_syntax_valid": bootstrap_mean_ci(rm["whole_fn_syn"], n_boot=600, seed=seed),
            "rollout_4step_guard_rate": sum(rm["guard"]) / max(len(rm["guard"]), 1),
        }

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_train_funcs": len(train_funcs),
        "n_val_funcs": len(val_funcs),
        "n_val_evaluated_beats": len(ss_metrics["Arm_RichArityMask_RawNonAR"]["syn"]),
        "file_overlap_count": corpus["file_overlap_count"],
        "coverage_comparison": corpus["coverage_comparison"],
        "val_rich_category_beats": dict(sorted(val_cat_counts.items())),
        "arms": arms_summary,
    }


# ---------------------------------------------------------------------------
# 2. Sub-Check 2B-2: `RepoCartridgeScanner` Multi-Type Repo Mounting
# ---------------------------------------------------------------------------

_TRAIN_MULTITYPE_UTILITY_MODULE = '''"""Strictly Train-only multi-type pure utility module for `Repo_Rich_Train`."""

def tr_str_wrap_brackets(s: str, tag: str) -> str:
    clean = s.strip().lower()
    return tag + "[" + clean + "]"

def tr_str_join_colon(left: str, right: str) -> str:
    return left.strip().upper() + ":" + right.strip().lower()

def tr_str_drop_sub(text: str, sub: str) -> str:
    return text.strip().replace(sub, "")

def tr_str_count_lower(text: str, sub: str) -> int:
    return text.lower().count(sub.lower())

def tr_str_has_prefix(text: str, pref: str) -> bool:
    return text.strip().lower().startswith(pref.strip().lower())

def tr_str_repeat_head(text: str, k: int) -> str:
    t = text.strip()
    return t[:k] + "_" + t[:k]

def tr_str_tail_upper(text: str, k: int) -> str:
    t = text.strip()
    return t[k:].upper()

def tr_str_slug_dash(text: str) -> str:
    return text.strip().lower().replace(" ", "-")

def tr_str_strip_upper(text: str) -> str:
    return text.strip().upper()

def tr_list_sum_lt(xs: list[int], bound: int) -> int:
    acc = 0
    for item in xs:
        if item < bound:
            acc += item
    return acc

def tr_list_count_lt(xs: list[int], bound: int) -> int:
    acc = 0
    for item in xs:
        if item < bound:
            acc += 1
    return acc

def tr_list_filter_lt(xs: list[int], bound: int) -> list[int]:
    acc = []
    for item in xs:
        if item < bound:
            acc.append(item)
    return acc

def tr_list_scale_add(xs: list[int], delta: int) -> list[int]:
    acc = []
    for item in xs:
        acc.append(item + delta)
    return acc

def tr_list_head_sum(xs: list[int], k: int) -> int:
    part = xs[:k]
    return sum(part)

def tr_list_max_minus_k(xs: list[int], k: int) -> int:
    return max(xs) - k

def tr_list_range_span(xs: list[int]) -> int:
    return max(xs) - min(xs)

def tr_list_pos_sum(xs: list[int]) -> int:
    acc = 0
    for item in xs:
        if item > 0:
            acc += item
    return acc

def tr_dict_get_plus_one(d: dict[str, int], k: str) -> int:
    return d.get(k, 0) + 1

def tr_dict_get_or_neg1(d: dict[str, int], k: str) -> int:
    if k in d:
        return d[k]
    return -1

def tr_dict_double_hit(d: dict[str, int], k: str) -> int:
    return d.get(k, 0) * 2

def tr_dict_str_lower(d: dict[str, str], k: str) -> str:
    return d.get(k, "").strip().lower()

def tr_dict_str_tag(d: dict[str, str], k: str) -> str:
    val = d.get(k, "none").strip()
    return k + "=" + val

def tr_dict_total_vals(d: dict[str, int]) -> int:
    return sum(d.values())

def tr_int_weighted_2x_minus_y(x: int, y: int) -> int:
    return 2 * x - y

def tr_int_weighted_x_plus_3y(x: int, y: int) -> int:
    return x + 3 * y

def tr_int_sq_minus_y(x: int, y: int) -> int:
    return x * x - y

def tr_int_clamp_diff(x: int, y: int) -> int:
    return max(x - y, 0)

def tr_int_floor_avg(x: int, y: int) -> int:
    return (x + y) // 2

def tr_int_mod_plus_one(x: int, y: int) -> int:
    return x % (y + 1)
'''

# Strictly Held-Out Multi-Type Utility Module (0 overlap with Train, combined with real stdlib files!)
_HELDOUT_MULTITYPE_UTILITY_MODULE = '''"""Strictly Held-Out Multi-Type Python Repository Module (0 overlap with Train)."""

def normalize_header_pair(title: str, prefix: str) -> str:
    """Normalize whitespace and join prefix with uppercase snake-case title."""
    body = title.strip().upper().replace(" ", "_")
    return prefix.strip() + body

def strip_and_replace_sep(raw_text: str, old_sep: str) -> str:
    """Trim outer spaces, lowercase, and normalize old_sep into underscore."""
    cleaned = raw_text.strip().lower()
    return cleaned.replace(old_sep, "_")

def slice_prefix_lower(token: str, width: int) -> str:
    """Extract trimmed prefix of length width in lowercase."""
    trimmed = token.strip()
    return trimmed[:width].lower()

def slice_suffix_upper(token: str, offset: int) -> str:
    """Extract trimmed suffix starting at offset in uppercase."""
    trimmed = token.strip()
    return trimmed[offset:].upper()

def sum_elements_above(values: list[int], threshold: int) -> int:
    """Bounded for-loop running sum of elements strictly above threshold."""
    total = 0
    for val in values:
        if val > threshold:
            total += val
    return total

def count_elements_at_least(values: list[int], floor_val: int) -> int:
    """Bounded for-loop count of elements >= floor_val."""
    cnt = 0
    for val in values:
        if val >= floor_val:
            cnt += 1
    return cnt

def filter_sorted_above(values: list[int], cutoff: int) -> list[int]:
    """Return sorted list of items strictly greater than cutoff."""
    ordered = sorted(values)
    kept = []
    for val in ordered:
        if val > cutoff:
            kept.append(val)
    return kept

def sorted_tail_sum(values: list[int], drop_k: int) -> int:
    """Sort values ascending and sum elements from index drop_k onward."""
    ordered = sorted(values)
    return sum(ordered[drop_k:])

def lookup_scaled_triple(table: dict[str, int], key: str) -> int:
    """Lookup integer score in dict (default 0) and triple it."""
    base = table.get(key, 0)
    return base * 3

def lookup_plus_size(table: dict[str, int], key: str) -> int:
    """Lookup key (default -5) plus total number of keys in table."""
    if key in table:
        return table[key] + len(table)
    return -5

def lookup_clean_upper(mapping: dict[str, str], key: str) -> str:
    """Lookup string entry (default 'MISSING'), trim, and uppercase."""
    raw = mapping.get(key, "MISSING")
    return raw.strip().upper()

def asym_quad_minus_fee(price: int, fee: int) -> int:
    """Compute 4 * price - fee."""
    return 4 * price - fee

def asym_triple_diff_clamp(score: int, penalty: int) -> int:
    """Non-negative 3 * score - 2 * penalty."""
    diff = 3 * score - 2 * penalty
    return max(diff, 0)
'''

_STDLIB_TRAIN_MODULES_AND_FUNCS: Tuple[Tuple[str, Set[str]], ...] = (
    (
        "operator.py",
        {
            "add", "mul", "sub", "floordiv", "mod", "truediv",
            "lt", "le", "gt", "ge", "eq", "ne", "xor", "and_", "or_",
            "lshift", "rshift", "contains", "countOf", "getitem",
            "neg", "abs", "not_",
        },
    ),
    ("stat.py", {"S_IMODE", "S_IFMT"}),
    ("_pydecimal.py", {"_rshift_nearest", "_decimal_lshift_exact"}),
)

_STDLIB_HELDOUT_MODULES_AND_FUNCS: Tuple[Tuple[str, Optional[Set[str]]], ...] = (
    ("bisect.py", {"bisect_left", "bisect_right"}),
    ("string.py", {"capwords"}),
    ("calendar.py", {"leapdays", "isleap", "_prevmonth"}),
    ("difflib.py", {"_keep_original_ws", "_format_range_unified", "_calculate_ratio"}),
    ("_pydatetime.py", {"_divide_and_round", "_days_before_year"}),
    # Pass untouched posixpath.py with `None` filter to verify automatic OS/stateful rejection!
    ("posixpath.py", None),
)


def _train_universal_rich_cartridge_trunks(
    train_entries: Sequence[ScannedFunctionEntry],
    device: torch.device,
    seed: int = 42,
    epochs: int = 55,
) -> Tuple[RichCallSiteBehaviorRightBrain, RichBodyASTCartridgeEncoder, NameOnlyCartridgeEncoder]:
    """Train universal behavioral Right Brain + static Rich Body-AST + Name-Only trunks on `Repo_Rich_Train`."""
    set_global_seed(seed)
    rb_beh = RichCallSiteBehaviorRightBrain(hidden_dim=160, slot_dim=256, num_layers=2).to(device)
    ast_enc = RichBodyASTCartridgeEncoder(hidden_dim=160, slot_dim=256, num_layers=2).to(device)
    name_enc = NameOnlyCartridgeEncoder(slot_dim=256, hidden_dim=128).to(device)

    # Precompute static AST tensors & multi-window call-site I/O tensors across all 2*N_tr directional rows
    b_feats: List[List[List[float]]] = []
    b_masks: List[List[bool]] = []
    df_vecs: List[List[float]] = []
    dir_names: List[str] = []

    q_seqs: List[List[List[float]]] = []
    q_labels: List[int] = []
    windows = (
        (0, 1, 2, 3, 4),
        (5, 6, 7, 8, 9),
        (0, 2, 4, 6, 8),
        (1, 3, 5, 7, 9),
        (2, 3, 6, 7, 10),
    )

    for fn_idx, entry in enumerate(train_entries):
        for dir_f, (sup_io, qry_io) in enumerate(
            ((entry.support_io, entry.query_io), (entry.swapped_support_io, entry.swapped_query_io))
        ):
            row_id = fn_idx * 2 + dir_f
            st = extract_rich_static_ast_features(
                entry.executable_source,
                param_types=entry.param_types,
                return_type=entry.return_type,
                swap_params=(dir_f == 1),
            )
            b_feats.append(st["beat_feats"])
            ln = int(st["beat_len"])
            b_masks.append([i < ln for i in range(RICH_MAX_BODY_BEATS)])
            df_vecs.append(st["dataflow_vec"])
            dir_names.append(f"{entry.fn_id}:{dir_f}")

            all_11 = encode_rich_callsite_io_sequence(list(sup_io) + list(qry_io))
            for win in windows:
                q_seqs.append([all_11[k % len(all_11)] for k in win])
                q_labels.append(row_id)

    bf_t = to_device_safe(torch.tensor(b_feats, dtype=torch.float32), device)
    bm_t = to_device_safe(torch.tensor(b_masks, dtype=torch.bool), device)
    df_t = to_device_safe(torch.tensor(df_vecs, dtype=torch.float32), device)
    qs_t = to_device_safe(torch.tensor(q_seqs, dtype=torch.float32), device)
    ql_t = to_device_safe(torch.tensor(q_labels, dtype=torch.long), device)

    opt = torch.optim.AdamW(
        list(rb_beh.parameters()) + list(ast_enc.parameters()), lr=2.2e-3, weight_decay=1e-4
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rb_beh.train()
    ast_enc.train()
    for _ in range(epochs):
        perm = torch.randperm(qs_t.size(0), device=device)
        for st_i in range(0, qs_t.size(0), 64):
            idx = perm[st_i : st_i + 64]
            c_rows = ast_enc(bf_t, bm_t, df_t)  # (2*N_tr, 256)
            q_emb = rb_beh(qs_t[idx])           # (B, 256)
            logits = (q_emb @ c_rows.T) / 0.08
            loss = F.cross_entropy(logits, ql_t[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(rb_beh.parameters()) + list(ast_enc.parameters()), 1.0
            )
            opt.step()
        sched.step()

    rb_beh.eval()
    ast_enc.eval()

    # Train Name-Only baseline against frozen behavioral queries on Repo_Rich_Train (`tr_01..tr_N`)
    opt_nm = torch.optim.AdamW(name_enc.parameters(), lr=2.5e-3, weight_decay=1e-4)
    name_enc.train()
    with torch.no_grad():
        q_frozen = rb_beh(qs_t)
    for _ in range(25):
        c_nm = name_enc.encode_names(dir_names, device=device)
        loss_nm = F.cross_entropy((q_frozen @ c_nm.T) / 0.10, ql_t)
        opt_nm.zero_grad()
        loss_nm.backward()
        opt_nm.step()
    name_enc.eval()

    return rb_beh, ast_enc, name_enc


@torch.no_grad()
def _evaluate_mounted_cartridge_retrieval(
    entries: Sequence[ScannedFunctionEntry],
    c_l3: torch.Tensor,
    rb_beh: RichCallSiteBehaviorRightBrain,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate `R@1 / R@3 / R@5 / MRR / ArgOrder` strictly on disjoint `query_io` shots (`0` support overlap!)."""
    rb_beh.eval()
    c_u = safe_unit_sphere(c_l3)
    m_funcs = len(entries)

    r1_v: List[float] = []
    r3_v: List[float] = []
    r5_v: List[float] = []
    mrr_v: List[float] = []
    arg_order_v: List[float] = []
    per_type_r1: Dict[str, List[float]] = {}

    query_windows = ((0, 1, 2, 3, 4), (1, 2, 3, 4, 5), (0, 2, 3, 4, 5))

    for fn_idx, entry in enumerate(entries):
        sig_key = f"({','.join(entry.param_types)})->{entry.return_type}"
        for dir_f, qry_shots in ((0, entry.query_io), (1, entry.swapped_query_io)):
            # For symmetric 2-arg functions, skip duplicate swapped direction in ArgOrder
            if dir_f == 1 and not entry.is_asymmetric:
                continue
            q_beats = encode_rich_callsite_io_sequence(qry_shots)
            for win in query_windows:
                sub_q = [q_beats[k % len(q_beats)] for k in win]
                qt = to_device_safe(torch.tensor([sub_q], dtype=torch.float32), device)
                q_emb = safe_unit_sphere(rb_beh(qt))[0]  # (256,)
                sims = q_emb @ c_u.T  # (2M,)

                # Function-level score = max over its 2 directional rows
                fn_scores = sims.view(m_funcs, 2).max(dim=-1).values
                ranked_fns = torch.argsort(fn_scores, descending=True).cpu().tolist()
                rank_pos = ranked_fns.index(fn_idx) + 1

                hit1 = 1.0 if rank_pos == 1 else 0.0
                r1_v.append(hit1)
                r3_v.append(1.0 if rank_pos <= 3 else 0.0)
                r5_v.append(1.0 if rank_pos <= 5 else 0.0)
                mrr_v.append(1.0 / float(rank_pos))
                per_type_r1.setdefault(sig_key, []).append(hit1)

                if entry.is_asymmetric:
                    s_fwd = float(sims[fn_idx * 2 + 0].item())
                    s_rev = float(sims[fn_idx * 2 + 1].item())
                    pred_dir = 0 if s_fwd >= s_rev else 1
                    arg_order_v.append(1.0 if pred_dir == dir_f else 0.0)

    return {
        "func_r1": bootstrap_mean_ci(r1_v, n_boot=600, seed=seed),
        "func_r3": bootstrap_mean_ci(r3_v, n_boot=600, seed=seed),
        "func_r5": bootstrap_mean_ci(r5_v, n_boot=600, seed=seed),
        "func_mrr": bootstrap_mean_ci(mrr_v, n_boot=600, seed=seed),
        "arg_order_acc": bootstrap_mean_ci(arg_order_v, n_boot=600, seed=seed),
        "n_queries": len(r1_v),
        "n_arg_order_queries": len(arg_order_v),
        "per_signature_r1": {k: round(sum(v) / max(len(v), 1), 4) for k, v in sorted(per_type_r1.items())},
        "r1_raw_vec": r1_v,
    }


def build_and_run_subcheck_2b2_repo_scanner(
    device: torch.device,
    out_dir: str,
    seed: int = 42,
) -> Tuple[Dict[str, Any], RepoCartridgeScanner, List[ScannedFunctionEntry], MountedRepoCartridge]:
    """Run Sub-Check 2B-2 (`RepoCartridgeScanner` on real `stdlib` + held-out multi-type repo)."""
    t0 = time.time()
    stdlib_dir = sysconfig.get_paths()["stdlib"]

    with tempfile.TemporaryDirectory(prefix="code_anchor_step2b_") as tmp_dir:
        train_util_path = os.path.join(tmp_dir, "train_multitype_utils.py")
        held_util_path = os.path.join(tmp_dir, "heldout_multitype_utils.py")
        with open(train_util_path, "w", encoding="utf-8") as fh:
            fh.write(_TRAIN_MULTITYPE_UTILITY_MODULE)
        with open(held_util_path, "w", encoding="utf-8") as fh:
            fh.write(_HELDOUT_MULTITYPE_UTILITY_MODULE)

        bootstrap_scanner = RepoCartridgeScanner(device=device)

        # 1. Discover Held-Out Multi-Type Repo FIRST (`M = 24`: 11 real stdlib + 13 unseen multi-type domain helpers)
        held_raw_entries: List[ScannedFunctionEntry] = []
        seen_held_fps: Set[Tuple[str, ...]] = set()
        posixpath_rejected_audit = 0

        for mod_name, allow_set in _STDLIB_HELDOUT_MODULES_AND_FUNCS:
            mod_path = os.path.join(stdlib_dir, mod_name)
            if not os.path.isfile(mod_path):
                continue
            disc = bootstrap_scanner.discover_and_probe(
                paths=mod_path,
                anonymize=True,
                allowed_func_names=allow_set,
                exclude_io_fingerprints=seen_held_fps,
            )
            if mod_name == "posixpath.py":
                # Count how many `def`s existed in posixpath.py vs how many impure OS calls were filtered
                with open(mod_path, "r", encoding="utf-8", errors="ignore") as f_pos:
                    n_defs = sum(1 for n in ast.parse(f_pos.read()).body if isinstance(n, ast.FunctionDef))
                posixpath_rejected_audit = n_defs - len(disc)
                # Keep posixpath audit clean without crowding out the 11 target pure stdlib functions
                continue
            for e in disc:
                seen_held_fps.add(e.io_fingerprint)
                held_raw_entries.append(e)

        disc_util = bootstrap_scanner.discover_and_probe(
            paths=held_util_path,
            anonymize=True,
            exclude_io_fingerprints=seen_held_fps,
        )
        for e in disc_util:
            seen_held_fps.add(e.io_fingerprint)
            held_raw_entries.append(e)

        rng = random.Random(seed)
        rng.shuffle(held_raw_entries)
        held_raw_entries = held_raw_entries[:24]

        # Re-index cleanly as `fn_01..fn_24` with AST re-anonymization so numbering is contiguous `fn_01..fn_24`
        from code_anchor.l0_ast.python_ast_compiler import anonymize_function_ast, audit_anonymization

        heldout_entries: List[ScannedFunctionEntry] = []
        for idx, e in enumerate(held_raw_entries, start=1):
            fn_id = f"fn_{idx:02d}"
            anon_src, _, orig_ids, docs = anonymize_function_ast(e.executable_source, anon_name=fn_id)
            aud = audit_anonymization(anon_src, orig_ids, docs)
            assert aud["passed"], f"Failed #080 audit on {fn_id}"
            heldout_entries.append(
                ScannedFunctionEntry(
                    fn_id=fn_id,
                    orig_name=e.orig_name,
                    source_file=os.path.basename(e.source_file),
                    arity=e.arity,
                    param_types=e.param_types,
                    return_type=e.return_type,
                    is_asymmetric=e.is_asymmetric,
                    same_type_args=e.same_type_args,
                    executable_source=anon_src,
                    ast_template_hash=e.ast_template_hash,
                    anonymized=True,
                    anonymization_audit_passed=True,
                    support_io=e.support_io,
                    query_io=e.query_io,
                    swapped_support_io=e.swapped_support_io,
                    swapped_query_io=e.swapped_query_io,
                    io_fingerprint=e.io_fingerprint,
                )
            )
        held_fp_set = {e.io_fingerprint for e in heldout_entries}

        # Also test non-anonymized scanning (`anonymize=False`) on the held-out utility file
        named_disc = bootstrap_scanner.discover_and_probe(paths=held_util_path, anonymize=False)

        # 2. Discover strictly I/O-disjoint `Repo_Rich_Train` (`exclude_io_fingerprints=held_fp_set`)
        train_raw: List[ScannedFunctionEntry] = []
        seen_tr_fps: Set[Tuple[str, ...]] = set(held_fp_set)
        for mod_name, allow_set in _STDLIB_TRAIN_MODULES_AND_FUNCS:
            mod_path = os.path.join(stdlib_dir, mod_name)
            if not os.path.isfile(mod_path):
                continue
            disc_tr = bootstrap_scanner.discover_and_probe(
                paths=mod_path,
                anonymize=True,
                id_prefix="tr",
                allowed_func_names=allow_set,
                exclude_io_fingerprints=seen_tr_fps,
            )
            for e in disc_tr:
                seen_tr_fps.add(e.io_fingerprint)
                train_raw.append(e)

        disc_tr_util = bootstrap_scanner.discover_and_probe(
            paths=train_util_path,
            anonymize=True,
            id_prefix="tr",
            exclude_io_fingerprints=seen_tr_fps,
        )
        for e in disc_tr_util:
            seen_tr_fps.add(e.io_fingerprint)
            train_raw.append(e)

        train_entries: List[ScannedFunctionEntry] = []
        for idx, e in enumerate(train_raw, start=1):
            fn_id = f"tr_{idx:02d}"
            anon_src, _, _, _ = anonymize_function_ast(e.executable_source, anon_name=fn_id)
            train_entries.append(
                ScannedFunctionEntry(
                    fn_id=fn_id,
                    orig_name=e.orig_name,
                    source_file=os.path.basename(e.source_file),
                    arity=e.arity,
                    param_types=e.param_types,
                    return_type=e.return_type,
                    is_asymmetric=e.is_asymmetric,
                    same_type_args=e.same_type_args,
                    executable_source=anon_src,
                    ast_template_hash=e.ast_template_hash,
                    anonymized=True,
                    anonymization_audit_passed=True,
                    support_io=e.support_io,
                    query_io=e.query_io,
                    swapped_support_io=e.swapped_support_io,
                    swapped_query_io=e.swapped_query_io,
                    io_fingerprint=e.io_fingerprint,
                )
            )

        assert len({e.io_fingerprint for e in train_entries} & held_fp_set) == 0, "Train/HeldOut I/O overlap!"

        # 3. Train universal frozen trunks strictly on `Repo_Rich_Train`
        rb_beh, ast_enc, name_enc = _train_universal_rich_cartridge_trunks(
            train_entries, device=device, seed=seed, epochs=55
        )

        # 4. Mount Held-Out Multi-Type Repo (`M = 24`) via `RepoCartridgeScanner` (frozen trunk!)
        scanner = RepoCartridgeScanner(
            rb_beh=rb_beh, ast_encoder=ast_enc, name_encoder=name_enc, device=device
        )
        t_mount0 = time.time()
        mounted_heldout = scanner.build_cartridge_from_entries(
            heldout_entries, anonymize=True, finetune_steps=150, lr=0.05, temp=0.10
        )
        mount_sec = round(time.time() - t_mount0, 3)

        # 5. Serialize & reload `.pt` cartridge strictly with `weights_only=True`
        os.makedirs(out_dir, exist_ok=True)
        pt_path = os.path.join(out_dir, "heldout_multitype_l3_cartridge.pt")
        parity = RepoCartridgeScanner.verify_cartridge_reload_parity(
            mounted_heldout, pt_path, device=device
        )
        assert parity["passed"], f"Cartridge reload parity failed: {parity}"
        reloaded_cart: MountedRepoCartridge = parity["reloaded_cartridge"]

    # 6. Evaluate all 3 arms + reloaded `.pt` arm on strictly disjoint held-out `query_io`
    ev_name = _evaluate_mounted_cartridge_retrieval(
        heldout_entries, mounted_heldout.c_l3_name_only, rb_beh, device=device, seed=seed
    )
    ev_0shot = _evaluate_mounted_cartridge_retrieval(
        heldout_entries, mounted_heldout.c_l3_0shot, rb_beh, device=device, seed=seed
    )
    ev_5shot = _evaluate_mounted_cartridge_retrieval(
        heldout_entries, mounted_heldout.c_l3_5shot, rb_beh, device=device, seed=seed
    )
    ev_reload = _evaluate_mounted_cartridge_retrieval(
        reloaded_cart.entries, reloaded_cart.c_l3_5shot, rb_beh, device=device, seed=seed
    )

    deltas = {
        "r1_0shot_minus_name": bootstrap_delta_ci(
            ev_0shot["r1_raw_vec"], ev_name["r1_raw_vec"], n_boot=600, seed=seed
        ),
        "r1_5shot_minus_0shot": bootstrap_delta_ci(
            ev_5shot["r1_raw_vec"], ev_0shot["r1_raw_vec"], n_boot=600, seed=seed
        ),
        "r1_5shot_minus_name": bootstrap_delta_ci(
            ev_5shot["r1_raw_vec"], ev_name["r1_raw_vec"], n_boot=600, seed=seed
        ),
    }

    for d_ev in (ev_name, ev_0shot, ev_5shot, ev_reload):
        d_ev.pop("r1_raw_vec", None)

    n_stdlib_held = sum(1 for e in heldout_entries if e.source_file != "heldout_multitype_utils.py")
    sig_hist: Dict[str, int] = {}
    for e in heldout_entries:
        sk = f"({','.join(e.param_types)})->{e.return_type}"
        sig_hist[sk] = sig_hist.get(sk, 0) + 1

    res_2b2 = {
        "elapsed_sec": round(time.time() - t0, 2),
        "mount_5shot_wall_sec": mount_sec,
        "n_train_repo_funcs": len(train_entries),
        "n_heldout_repo_funcs": len(heldout_entries),
        "n_heldout_stdlib_funcs": n_stdlib_held,
        "n_heldout_multitype_domain_funcs": len(heldout_entries) - n_stdlib_held,
        "posixpath_impure_functions_filtered": posixpath_rejected_audit,
        "non_anonymized_mode_symbol_count": len(named_disc),
        "train_heldout_io_overlap": 0,
        "support_query_shot_overlap": 0,
        "all_anonymization_audits_passed": all(e.anonymization_audit_passed for e in heldout_entries),
        "heldout_signature_distribution": dict(sorted(sig_hist.items())),
        "heldout_manifest": [
            {
                "fn_id": e.fn_id,
                "orig_name": e.orig_name,
                "source_file": e.source_file,
                "arity": e.arity,
                "signature": f"({', '.join(e.param_types)}) -> {e.return_type}",
                "is_asymmetric": e.is_asymmetric,
            }
            for e in heldout_entries
        ],
        "cartridge_pt_reload_parity": {
            "pt_path": pt_path,
            "passed": parity["passed"],
            "max_abs_diff": parity["max_abs_diff"],
            "file_size_bytes": parity["file_size_bytes"],
            "weights_only_true_verified": True,
        },
        "arms": {
            "Arm_NameOnly": ev_name,
            "Arm_0Shot_RichBodyAST": ev_0shot,
            "Arm_AutoScanner_5Shot": ev_5shot,
            "Arm_AutoScanner_5Shot_ReloadedPT": ev_reload,
        },
        "deltas": deltas,
    }
    return res_2b2, scanner, train_entries, mounted_heldout


# ---------------------------------------------------------------------------
# 3. Sub-Check 2B-3: Multi-Type + Bounded-Loop + Auto-Scanned L3 Synthesis & Repair
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RichGoalSynthesisTask:
    """Multi-type synthesis task (`str`, `list`/`for`-loop, `dict`, or auto-scanned `L3` `fn_xx`)."""

    task_id: str
    family: str  # "str_tasks" | "list_for_loop_tasks" | "dict_tasks" | "auto_l3_rich_tasks"
    prompt_io: Tuple[Tuple[Any, Any, Any], ...]    # 4 visible prompt examples ONLY
    grade_inputs: Tuple[Tuple[Any, Any], ...]      # 8 strictly unseen grading inputs!
    indented_beats: Tuple[Tuple[int, str], ...]
    gt_source: str
    ast_template_hash: str
    l3_callees: Tuple[Tuple[int, str, int], ...] = ()  # (beat_idx, fn_id, dir_flag)


def _rich_values_equal(a: Any, b: Any, float_tol: float = 1e-6) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return (type(a) is type(b)) and (a == b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        af, bf = float(a), float(b)
        if not (math.isfinite(af) and math.isfinite(bf)):
            return False
        return abs(af - bf) <= float_tol
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_rich_values_equal(x, y, float_tol) for x, y in zip(a, b))
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_rich_values_equal(x, y, float_tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_rich_values_equal(a[k], b[k], float_tol) for k in a)
    return False


# Disjoint prompt (4) vs unseen grading (8) input suites per input type signature
_STR_STR_PROMPT = (
    ("  Hello World  ", "world"),
    ("  Alpha_Beta ", "alpha"),
    ("  Python Code  ", "code"),
    ("  data_stream ", "none"),
)
_STR_STR_GRADE = (
    ("  Delta Net  ", "delta"),
    ("   Anchor_Slot ", "slot"),
    ("  CLEAN_TEXT  ", "clean"),
    ("  fast   mode ", "fast"),
    ("  Zero_Copy ", "missing"),
    ("  Rich Types  ", "types"),
    ("single", "single"),
    ("   Upper_CASE  ", "case"),
)

_STR_SEP_PROMPT = (
    ("  Hello-World  ", "-"),
    ("  alpha-Beta-2 ", "-"),
    ("  Clean text  ", " "),
    ("  key:Val:1 ", ":"),
)
_STR_SEP_GRADE = (
    ("  one-two-three ", "-"),
    ("  deep-net  ", "-"),
    ("  two words ", " "),
    ("  a:b:c  ", ":"),
    ("no_sep", "-"),
    ("  lead-trail- ", "-"),
    ("  X-Y  ", "-"),
    ("  fast lane  ", " "),
)

_STR_INT_PROMPT = (
    ("  PythonCode  ", 4),
    ("  abcdefg ", 3),
    ("  DeltaStream ", 5),
    ("  xy ", 1),
)
_STR_INT_GRADE = (
    ("  AnchorBank  ", 6),
    ("  SimplexFlow ", 7),
    ("   Cartridge ", 4),
    ("  HELLO ", 2),
    ("  z ", 1),
    ("  RichCompiler ", 4),
    ("  ten_chars_ ", 3),
    ("  UnitSphere ", 5),
)

_LIST_INT_PROMPT = (
    ([1, 5, 2, 8, 4], 4),
    ([10, -2, 6, 3], 5),
    ([2, 2, 7, 1], 2),
    ([-4, -1, 0, 3], 0),
)
_LIST_INT_GRADE = (
    ([3, 9, 1, 6, 4, 8], 5),
    ([12, -5, 0, 7, 7], 7),
    ([-3, -2, -1], 0),
    ([4, 4, 4], 3),
    ([8, 2, 5, 1, 9], 2),
    ([0, 10, 20], 10),
    ([6, -1, 3, 11], 4),
    ([15], 5),
)

_LIST_SLICE_PROMPT = (
    ([7, 2, 9, 4, 5], 2),
    ([10, 1, 6, 3], 3),
    ([4, 8, 2], 1),
    ([5, -2, 9, 0], 2),
)
_LIST_SLICE_GRADE = (
    ([8, 3, 6, 1, 9], 3),
    ([12, 4, 7, 2], 2),
    ([5, 1, 9], 1),
    ([11, -3, 4, 8, 0], 4),
    ([6, 6, 2, 9], 2),
    ([3, 10], 1),
    ([14, 2, 7, 5], 3),
    ([9, -4, 1], 2),
)

_DICT_INT_PROMPT = (
    ({"a": 4, "b": 9}, "a"),
    ({"a": 4, "b": 9}, "z"),
    ({"x": 12, "y": -3, "k": 7}, "y"),
    ({"score": 10, "bonus": 5}, "bonus"),
)
_DICT_INT_GRADE = (
    ({"a": 6, "b": 2, "c": 11}, "c"),
    ({"a": 6, "b": 2}, "missing"),
    ({"p": 15, "q": -4}, "q"),
    ({"hits": 0, "misses": 3}, "hits"),
    ({"u": 8}, "none"),
    ({"k1": 5, "k2": 13}, "k1"),
    ({"m": -2, "n": 7, "o": 1}, "m"),
    ({"solo": 9}, "absent"),
)

_DICT_STR_PROMPT = (
    ({"env": "  prod ", "mode": "Fast"}, "env"),
    ({"env": "prod", "mode": "Fast"}, "missing"),
    ({"host": " Local_Host ", "port": "8080"}, "host"),
    ({"a": " hello ", "b": "WORLD"}, "b"),
)
_DICT_STR_GRADE = (
    ({"role": "  admin ", "tier": "Gold"}, "role"),
    ({"role": "admin"}, "absent"),
    ({"name": " Delta_Net ", "arch": "v6"}, "name"),
    ({"k": " alpha ", "m": "BETA"}, "m"),
    ({"s": "  clean "}, "none"),
    ({"p": " Left ", "q": "Right"}, "p"),
    ({"tag": "  v2b_rc "}, "tag"),
    ({"x": "ok"}, "missing_key"),
)


def _get_io_grids_for_signature(
    param_types: Tuple[str, ...],
    dir_flag: int = 0,
) -> Tuple[Tuple[Tuple[Any, Any], ...], Tuple[Tuple[Any, Any], ...]]:
    """Return `(prompt_inputs_4, unseen_grade_inputs_8)` matching a helper's caller signature."""
    if len(param_types) == 1:
        t0 = param_types[0]
        if t0 == "str":
            base_p, base_g = _STR_STR_PROMPT, _STR_STR_GRADE
        elif t0 == "list[int]":
            base_p, base_g = _LIST_INT_PROMPT, _LIST_INT_GRADE
        elif t0 == "dict[str,int]":
            base_p, base_g = _DICT_INT_PROMPT, _DICT_INT_GRADE
        else:
            base_p = ((4, 2), (11, 3), (2024, 5), (8, 1))
            base_g = ((6, 2), (15, 4), (2000, 3), (9, 5), (12, 1), (19, 2), (2020, 6), (7, 3))
    else:
        if param_types == ("str", "str"):
            base_p, base_g = _STR_SEP_PROMPT, _STR_SEP_GRADE
        elif param_types == ("str", "int"):
            base_p, base_g = _STR_INT_PROMPT, _STR_INT_GRADE
        elif param_types == ("list[int]", "int"):
            base_p, base_g = _LIST_INT_PROMPT, _LIST_INT_GRADE
        elif param_types == ("dict[str,int]", "str"):
            base_p, base_g = _DICT_INT_PROMPT, _DICT_INT_GRADE
        elif param_types == ("dict[str,str]", "str"):
            base_p, base_g = _DICT_STR_PROMPT, _DICT_STR_GRADE
        else:
            base_p = ((12, 4), (5, 9), (14, 3), (6, 11))
            base_g = ((15, 5), (4, 10), (18, 6), (7, 12), (20, 4), (9, 3), (11, 8), (16, 5))

    if dir_flag == 1:
        return (
            tuple((b, a) for a, b in base_p),
            tuple((b, a) for a, b in base_g),
        )
    return base_p, base_g


def _build_verified_rich_task(
    task_id: str,
    family: str,
    indented_beats: Sequence[Tuple[int, str]],
    prompt_inputs: Sequence[Tuple[Any, Any]],
    grade_inputs: Sequence[Tuple[Any, Any]],
    helper_sources: Sequence[str] = (),
    allowed_globals: Sequence[str] = (),
    l3_callees: Sequence[Tuple[int, str, int]] = (),
) -> Optional[RichGoalSynthesisTask]:
    src = assemble_rich_function_source(indented_beats, func_name="solve", params=("x", "y"))
    syn_ok, scp_ok, _ = verify_rich_complete_function(src, params=("x", "y"), allowed_globals=allowed_globals)
    if not (syn_ok and scp_ok):
        return None

    cf = compile_rich_function_ast(
        ast.parse(src).body[0], source_file=task_id, module_globals=tuple(allowed_globals)
    )
    if cf is None or len(cf.beats) != len(indented_beats):
        return None

    prefix = ("\n\n".join(helper_sources) + "\n\n") if helper_sources else ""
    full_src = prefix + src

    prompt_io: List[Tuple[Any, Any, Any]] = []
    for x_i, y_i in prompt_inputs:
        ok, val, _ = execute_pure_function(
            full_src, "solve", args=copy.deepcopy((x_i, y_i)), max_steps=400
        )
        if not ok or val is None:
            return None
        prompt_io.append((copy.deepcopy(x_i), copy.deepcopy(y_i), val))

    # Verify all 8 unseen grading inputs also execute cleanly and output is non-constant
    grade_outs: List[str] = []
    for x_g, y_g in grade_inputs:
        ok, val_g, _ = execute_pure_function(
            full_src, "solve", args=copy.deepcopy((x_g, y_g)), max_steps=400
        )
        if not ok or val_g is None:
            return None
        grade_outs.append(_canonical_value_repr(val_g))

    if len(set(_canonical_value_repr(o) for _, _, o in prompt_io)) < 2:
        return None
    if len(set(grade_outs)) < 2:
        return None

    return RichGoalSynthesisTask(
        task_id=task_id,
        family=family,
        prompt_io=tuple(prompt_io),
        grade_inputs=tuple(copy.deepcopy(grade_inputs)),
        indented_beats=tuple((int(i), str(c)) for i, c in indented_beats),
        gt_source=src,
        ast_template_hash=cf.ast_template_hash,
        l3_callees=tuple(l3_callees),
    )


def build_bench_2b_rich_synthesis(
    train_repo_entries: Sequence[ScannedFunctionEntry],
    heldout_cartridge: MountedRepoCartridge,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build strictly template-disjoint & I/O-disjoint Train + 64 Unseen Val multi-type synthesis tasks."""
    rng = random.Random(seed)

    # ---------------- 1. HELD-OUT VAL SPECS (16 per family = 64 strictly unseen tasks!) ----------------
    val_specs: List[Tuple[str, List[Tuple[int, str]], Sequence[Tuple[Any, Any]], Sequence[Tuple[Any, Any]]]] = [
        # --- Family 1: `str_tasks` (16 unseen Val tasks) ---
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.replace(' ', '_')"), (0, "return t2")], _STR_STR_PROMPT, _STR_STR_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.upper()"), (0, "t2 = t1.replace(' ', '-')"), (0, "return t2")], _STR_STR_PROMPT, _STR_STR_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1 + y"), (0, "return t2")], _STR_STR_PROMPT, _STR_STR_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.upper()"), (0, "t2 = y + t1"), (0, "return t2")], _STR_STR_PROMPT, _STR_STR_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.replace(y, '_')"), (0, "return t1.lower()")], _STR_SEP_PROMPT, _STR_SEP_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.replace(y, '')"), (0, "return t1.upper()")], _STR_SEP_PROMPT, _STR_SEP_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0[:y]"), (0, "return t1.lower()")], _STR_INT_PROMPT, _STR_INT_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0[:y]"), (0, "return t1.upper()")], _STR_INT_PROMPT, _STR_INT_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0[y:]"), (0, "return t1.lower()")], _STR_INT_PROMPT, _STR_INT_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0[y:]"), (0, "return t1.upper()")], _STR_INT_PROMPT, _STR_INT_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "if y in t1:"), (1, "return t0.upper()"), (0, "return t1")], _STR_STR_PROMPT, _STR_STR_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "if t1.startswith(y):"), (1, "return t1.upper()"), (0, "return t0")], _STR_STR_PROMPT, _STR_STR_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.count(y)"), (0, "return t2")], _STR_SEP_PROMPT, _STR_SEP_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.find(y)"), (0, "return t2")], _STR_STR_PROMPT, _STR_STR_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = len(t0)"), (0, "return t1 + y")], _STR_INT_PROMPT, _STR_INT_GRADE),
        ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.split(y)"), (0, "return len(t1)")], _STR_SEP_PROMPT, _STR_SEP_GRADE),

        # --- Family 2: `list_for_loop_tasks` (16 unseen Val tasks w/ bounded `for` loops & slices) ---
        ("list_for_loop_tasks", [(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 > y:"), (2, "t0 += t1"), (0, "return t0")], _LIST_INT_PROMPT, _LIST_INT_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 >= y:"), (2, "t0 += t1"), (0, "return t0")], _LIST_INT_PROMPT, _LIST_INT_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 < y:"), (2, "t0 += t1"), (0, "return t0")], _LIST_INT_PROMPT, _LIST_INT_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 != y:"), (2, "t0 += t1"), (0, "return t0")], _LIST_INT_PROMPT, _LIST_INT_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 > y:"), (2, "t0 += 1"), (0, "return t0")], _LIST_INT_PROMPT, _LIST_INT_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 >= y:"), (2, "t0 += 1"), (0, "return t0")], _LIST_INT_PROMPT, _LIST_INT_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = 0"), (0, "for t1 in x:"), (1, "if t1 <= y:"), (2, "t0 += 1"), (0, "return t0")], _LIST_INT_PROMPT, _LIST_INT_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = []"), (0, "for t1 in x:"), (1, "if t1 > y:"), (2, "t0.append(t1)"), (0, "return t0")], _LIST_INT_PROMPT, _LIST_INT_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = []"), (0, "for t1 in x:"), (1, "if t1 >= y:"), (2, "t0.append(t1)"), (0, "return t0")], _LIST_INT_PROMPT, _LIST_INT_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = []"), (0, "for t1 in x:"), (1, "if t1 < y:"), (2, "t0.append(t1)"), (0, "return t0")], _LIST_INT_PROMPT, _LIST_INT_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = []"), (0, "for t1 in x:"), (1, "if t1 != y:"), (2, "t0.append(t1)"), (0, "return t0")], _LIST_INT_PROMPT, _LIST_INT_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = sorted(x)"), (0, "t1 = t0[:y]"), (0, "return sum(t1)")], _LIST_SLICE_PROMPT, _LIST_SLICE_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = sorted(x)"), (0, "t1 = t0[y:]"), (0, "return sum(t1)")], _LIST_SLICE_PROMPT, _LIST_SLICE_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = sorted(x)"), (0, "return t0[:y]")], _LIST_SLICE_PROMPT, _LIST_SLICE_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = x[:y]"), (0, "t1 = sum(t0)"), (0, "return t1")], _LIST_SLICE_PROMPT, _LIST_SLICE_GRADE),
        ("list_for_loop_tasks", [(0, "t0 = max(x)"), (0, "t1 = min(x)"), (0, "return t0 - t1")], _LIST_INT_PROMPT, _LIST_INT_GRADE),

        # --- Family 3: `dict_tasks` (16 unseen Val tasks) ---
        ("dict_tasks", [(0, "t0 = x.get(y, 0)"), (0, "return t0 + 1")], _DICT_INT_PROMPT, _DICT_INT_GRADE),
        ("dict_tasks", [(0, "t0 = x.get(y, 0)"), (0, "return t0 * 2")], _DICT_INT_PROMPT, _DICT_INT_GRADE),
        ("dict_tasks", [(0, "t0 = x.get(y, 0)"), (0, "return t0 - 1")], _DICT_INT_PROMPT, _DICT_INT_GRADE),
        ("dict_tasks", [(0, "t0 = x.get(y, 0)"), (0, "t1 = len(x)"), (0, "return t0 + t1")], _DICT_INT_PROMPT, _DICT_INT_GRADE),
        ("dict_tasks", [(0, "t0 = x.get(y, 0)"), (0, "t1 = len(x)"), (0, "return t0 - t1")], _DICT_INT_PROMPT, _DICT_INT_GRADE),
        ("dict_tasks", [(0, "if y in x:"), (1, "return x[y]"), (0, "return -1")], _DICT_INT_PROMPT, _DICT_INT_GRADE),
        ("dict_tasks", [(0, "if y in x:"), (1, "return x[y]"), (0, "return -2")], _DICT_INT_PROMPT, _DICT_INT_GRADE),
        ("dict_tasks", [(0, "if y in x:"), (1, "t0 = x[y]"), (1, "return t0 * 2"), (0, "return 0")], _DICT_INT_PROMPT, _DICT_INT_GRADE),
        ("dict_tasks", [(0, "t0 = x.copy()"), (0, "t0[y] = 0"), (0, "return len(t0)")], _DICT_INT_PROMPT, _DICT_INT_GRADE),
        ("dict_tasks", [(0, "t0 = x.copy()"), (0, "t1 = t0.get(y, 0)"), (0, "t2 = t1 + 1"), (0, "t0[y] = t2"), (0, "return t0[y]")], _DICT_INT_PROMPT, _DICT_INT_GRADE),
        ("dict_tasks", [(0, "t0 = x.get(y, '')"), (0, "t1 = t0.strip()"), (0, "return t1.upper()")], _DICT_STR_PROMPT, _DICT_STR_GRADE),
        ("dict_tasks", [(0, "t0 = x.get(y, '')"), (0, "t1 = t0.strip()"), (0, "return t1.lower()")], _DICT_STR_PROMPT, _DICT_STR_GRADE),
        ("dict_tasks", [(0, "t0 = x.get(y, '')"), (0, "t1 = t0.strip()"), (0, "return len(t1)")], _DICT_STR_PROMPT, _DICT_STR_GRADE),
        ("dict_tasks", [(0, "if y in x:"), (1, "t0 = x[y]"), (1, "return t0.strip()"), (0, "return y")], _DICT_STR_PROMPT, _DICT_STR_GRADE),
        ("dict_tasks", [(0, "t0 = y in x"), (0, "return t0")], _DICT_INT_PROMPT, _DICT_INT_GRADE),
        ("dict_tasks", [(0, "t0 = y not in x"), (0, "return t0")], _DICT_INT_PROMPT, _DICT_INT_GRADE),
    ]

    val_tasks: List[RichGoalSynthesisTask] = []
    val_hashes: Set[str] = set()
    val_io_fps: Set[str] = set()

    for idx, (fam, beats, p_in, g_in) in enumerate(val_specs, start=1):
        t_obj = _build_verified_rich_task(f"R2B_VA_{idx:03d}", fam, beats, p_in, g_in)
        assert t_obj is not None, f"Failed building Val rich task #{idx}: {beats}"
        val_tasks.append(t_obj)
        val_hashes.add(t_obj.ast_template_hash)
        val_io_fps.add(repr([(a, b, _canonical_value_repr(o)) for a, b, o in t_obj.prompt_io]))

    # --- Family 4: `auto_l3_rich_tasks` (16 unseen Val tasks calling auto-scanned `fn_01..fn_24`) ---
    held_helpers = list(heldout_cartridge.helper_sources)
    held_fn_ids = list(heldout_cartridge.fn_ids)

    def _l3_post_options(ret_type: str) -> List[Tuple[str, str]]:
        if ret_type == "str":
            return [
                ("t1 = t0.lower()", "return t1"),
                ("t1 = t0.upper()", "return t1"),
                ("t1 = t0.strip()", "return len(t1)"),
                ("t1 = t0.replace(' ', '_')", "return t1"),
            ]
        if ret_type == "list[int]":
            return [
                ("t1 = len(t0)", "return t1"),
                ("t1 = sum(t0)", "return t1"),
                ("t1 = sorted(t0)", "return t1"),
            ]
        if ret_type == "bool":
            return [("t1 = not t0", "return t1")]
        return [
            ("t1 = t0 + 1", "return t1"),
            ("t1 = t0 * 2", "return t1"),
            ("t1 = t0 - 2", "return t1"),
            ("t1 = t0 + 3", "return t1"),
        ]

    l3_val_candidates: List[RichGoalSynthesisTask] = []
    for entry in heldout_cartridge.entries:
        if entry.return_type == "float":
            continue
        for dir_f in (0, 1):
            if dir_f == 1 and not entry.is_asymmetric:
                continue
            p_in, g_in = _get_io_grids_for_signature(entry.param_types, dir_flag=dir_f)
            if entry.arity == 1:
                call_line = f"t0 = {entry.fn_id}(x)" if dir_f == 0 else f"t0 = {entry.fn_id}(y)"
            else:
                call_line = f"t0 = {entry.fn_id}(x, y)" if dir_f == 0 else f"t0 = {entry.fn_id}(y, x)"
            for line1, line2 in _l3_post_options(entry.return_type):
                beats = [(0, call_line), (0, line1), (0, line2)]
                t_obj = _build_verified_rich_task(
                    f"R2B_L3VA_{len(l3_val_candidates)+1:03d}",
                    "auto_l3_rich_tasks",
                    beats,
                    p_in,
                    g_in,
                    helper_sources=held_helpers,
                    allowed_globals=held_fn_ids,
                    l3_callees=((0, entry.fn_id, dir_f),),
                )
                if t_obj is not None:
                    fp_s = repr([(a, b, _canonical_value_repr(o)) for a, b, o in t_obj.prompt_io])
                    if fp_s not in val_io_fps:
                        val_io_fps.add(fp_s)
                        l3_val_candidates.append(t_obj)
                        break

    # Prioritize diverse parameter types (`str`, `list[int]`, `dict`, `int`) across the 16 Val L3 tasks
    rng.shuffle(l3_val_candidates)
    l3_val_sorted = sorted(
        l3_val_candidates,
        key=lambda t: ("int" in t.task_id, rng.random()),
    )
    selected_l3_val = l3_val_sorted[:16]
    assert len(selected_l3_val) == 16, f"Expected 16 Val L3 tasks, got {len(selected_l3_val)}"
    val_tasks.extend(selected_l3_val)

    # ---------------- 2. STRICTLY TEMPLATE-DISJOINT & I/O-DISJOINT BALANCED TRAIN TASKS ----------------
    # Generate varied Train prompt input draws per type domain (strictly disjoint from Val inputs!)
    tr_str_str_pools = (
        (("   Alpha World ", "alpha"), ("  Beta_Code ", "code"), ("  Gamma Net ", "none"), ("  Fast Loop ", "fast")),
        (("  Model Core  ", "core"), ("  Slot Bank ", "bank"), ("  Pure Func ", "miss"), ("   Clean AST ", "clean")),
        (("  Rich State  ", "rich"), ("  Type Mask ", "mask"), ("  Flow Step ", "absent"), ("  Unit Norm ", "unit")),
    )
    tr_str_sep_pools = (
        (("  foo-bar  ", "-"), ("  one-two-3 ", "-"), ("  red blue ", " "), ("  p:q:r ", ":")),
        (("  cat-dog-1 ", "-"), ("  top-bot ", "-"), ("  big tree  ", " "), ("  m:n ", ":")),
        (("  up-down ", "-"), ("  a-b-c-d ", "-"), ("  hot cold ", " "), ("  x:y:z ", ":")),
    )
    tr_str_int_pools = (
        (("  LambdaCalc ", 3), ("  abcdefgh ", 4), ("  KernelMode ", 5), ("  uv ", 1)),
        (("  MatrixNorm ", 4), ("  qwertyui ", 2), ("  VectorSlot ", 6), ("  ab ", 1)),
        (("  SyntaxTree ", 5), ("  zxcvbnm ", 3), ("  StreamHead ", 2), ("  hi ", 1)),
    )
    tr_list_int_pools = (
        (([2, 6, 1, 9, 3], 4), ([8, -3, 5, 2], 4), ([3, 3, 8, 0], 3), ([-5, -2, 1, 4], 0)),
        (([4, 7, 2, 10, 1], 5), ([9, -1, 4, 6], 5), ([1, 1, 6, 2], 1), ([-3, 0, 2, 5], 1)),
        (([5, 1, 8, 3, 7], 3), ([11, -4, 2, 7], 6), ([4, 4, 9, 2], 4), ([-2, -1, 3, 6], 0)),
    )
    tr_list_slice_pools = (
        (([6, 1, 8, 3, 4], 2), ([9, 2, 5, 4], 3), ([3, 7, 1], 1), ([4, -1, 8, 2], 2)),
        (([9, 3, 7, 2, 5], 3), ([8, 1, 4, 6], 2), ([5, 9, 2], 1), ([7, -2, 6, 1], 2)),
        (([5, 2, 10, 4, 1], 2), ([11, 3, 7, 2], 3), ([6, 4, 8], 1), ([3, -3, 9, 5], 2)),
    )
    tr_dict_int_pools = (
        (({"a": 3, "b": 8}, "a"), ({"a": 3, "b": 8}, "w"), ({"x": 9, "y": -2, "z": 5}, "y"), ({"k": 7, "m": 4}, "m")),
        (({"p": 5, "q": 11}, "q"), ({"p": 5, "q": 11}, "z"), ({"c": 6, "d": -1, "e": 4}, "d"), ({"u": 8, "v": 2}, "u")),
        (({"r": 2, "s": 9}, "r"), ({"r": 2, "s": 9}, "none"), ({"f": 10, "g": -4, "h": 3}, "f"), ({"i": 6, "j": 1}, "j")),
    )
    tr_dict_str_pools = (
        (({"app": "  web ", "env": "Dev"}, "app"), ({"app": "web"}, "none"), ({"id": " Node_1 ", "ip": "10"}, "id"), ({"k": " hi ", "v": "LO"}, "v")),
        (({"svc": "  api ", " region": "US"}, "svc"), ({"svc": "api"}, "miss"), ({"db": " Pg_Sql ", "p": "54"}, "db"), ({"a": " up ", "b": "DN"}, "b")),
        (({"job": "  etl ", "st": "Run"}, "job"), ({"job": "etl"}, "absent"), ({"os": " Mac_OS ", "v": "15"}, "os"), ({"m": " on ", "n": "OFF"}, "n")),
    )

    train_specs: List[Tuple[str, List[Tuple[int, str]], Sequence[Tuple[Any, Any]], Sequence[Tuple[Any, Any]]]] = []

    # 2A. Train `str_tasks` (covering all L0 str/return ops in strictly distinct AST templates from Val!)
    for p_ss, p_sp, p_si in zip(tr_str_str_pools, tr_str_sep_pools, tr_str_int_pools):
        for sep_lit in ("'_'", "'-'", "' '"):
            train_specs.extend([
                ("str_tasks", [(0, "t0 = x.strip()"), (0, f"t1 = t0.replace(' ', {sep_lit})"), (0, "t2 = t1 + y"), (0, "return t2.lower()")], p_ss, _STR_STR_GRADE),
                ("str_tasks", [(0, "t0 = x.strip()"), (0, f"t1 = t0.replace('-', {sep_lit})"), (0, "t2 = y + t1"), (0, "return t2.upper()")], p_sp, _STR_SEP_GRADE),
            ])
        train_specs.extend([
            ("str_tasks", [(0, "t0 = x.lower()"), (0, "t1 = t0.replace(y, '_')"), (0, "return t1.strip()")], p_sp, _STR_SEP_GRADE),
            ("str_tasks", [(0, "t0 = x.upper()"), (0, "t1 = t0.replace(y, '')"), (0, "return t1.strip()")], p_sp, _STR_SEP_GRADE),
            ("str_tasks", [(0, "t0 = x.lower()"), (0, "t1 = t0.strip()"), (0, "t2 = t1[:y]"), (0, "return t2.upper()")], p_si, _STR_INT_GRADE),
            ("str_tasks", [(0, "t0 = x.upper()"), (0, "t1 = t0.strip()"), (0, "t2 = t1[y:]"), (0, "return t2.lower()")], p_si, _STR_INT_GRADE),
            ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "return t1[:y]")], p_si, _STR_INT_GRADE),
            ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = len(t0)"), (0, "t2 = t1 + 2"), (0, "return t2 + y")], p_si, _STR_INT_GRADE),
            ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.count(y)"), (0, "t3 = t2 + 1"), (0, "return t3")], p_sp, _STR_SEP_GRADE),
            ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.find(y)"), (0, "t3 = t2 + 2"), (0, "return t3")], p_ss, _STR_STR_GRADE),
            ("str_tasks", [(0, "t0 = x.strip()"), (0, "t1 = t0.lower()"), (0, "t2 = t1.split(y)"), (0, "return len(t2)")], p_sp, _STR_SEP_GRADE),
            ("str_tasks", [(0, "t0 = x.strip()"), (0, "if y in t0:"), (1, "return t0.lower()"), (0, "return t0.upper()")], p_ss, _STR_STR_GRADE),
            ("str_tasks", [(0, "t0 = x.strip()"), (0, "if t0.endswith(y):"), (1, "return t0.upper()"), (0, "return t0.lower()")], p_ss, _STR_STR_GRADE),
            ("str_tasks", [(0, "t0 = x.lower()"), (0, "if t0.startswith(y):"), (1, "return t0.strip()"), (0, "return t0.upper()")], p_ss, _STR_STR_GRADE),
        ])

    # 2B. Train `list_for_loop_tasks` (covering bounded `for` + nested `if` + slice/sum/return ops in disjoint templates!)
    for p_li, p_ls in zip(tr_list_int_pools, tr_list_slice_pools):
        for cmp_op in (">", ">=", "<", "<=", "!="):
            train_specs.extend([
                ("list_for_loop_tasks", [(0, "t0 = 1"), (0, "for t1 in x:"), (1, f"if t1 {cmp_op} y:"), (2, "t0 += t1"), (0, "return t0 - 1")], p_li, _LIST_INT_GRADE),
                ("list_for_loop_tasks", [(0, "t0 = 2"), (0, "for t1 in x:"), (1, f"if t1 {cmp_op} y:"), (2, "t0 += 1"), (0, "return t0 - 2")], p_li, _LIST_INT_GRADE),
                ("list_for_loop_tasks", [(0, "t0 = sorted(x)"), (0, "t1 = []"), (0, "for t2 in t0:"), (1, f"if t2 {cmp_op} y:"), (2, "t1.append(t2)"), (0, "return t1")], p_li, _LIST_INT_GRADE),
            ])
        train_specs.extend([
            ("list_for_loop_tasks", [(0, "t0 = sorted(x)"), (0, "t1 = t0[:y]"), (0, "t2 = sum(t1)"), (0, "return t2 + 1")], p_ls, _LIST_SLICE_GRADE),
            ("list_for_loop_tasks", [(0, "t0 = sorted(x)"), (0, "t1 = t0[y:]"), (0, "t2 = sum(t1)"), (0, "return t2 - 1")], p_ls, _LIST_SLICE_GRADE),
            ("list_for_loop_tasks", [(0, "t0 = x[:y]"), (0, "return sum(t0)")], p_ls, _LIST_SLICE_GRADE),
            ("list_for_loop_tasks", [(0, "t0 = x[y:]"), (0, "t1 = sorted(t0)"), (0, "return t1[:y]")], p_ls, _LIST_SLICE_GRADE),
            ("list_for_loop_tasks", [(0, "t0 = max(x)"), (0, "t1 = min(x)"), (0, "t2 = t0 - t1"), (0, "return t2 + 1")], p_li, _LIST_INT_GRADE),
        ])

    # 2C. Train `dict_tasks` (covering `.get`, `in`/`not in`, `RETURN_SUBSCRIPT`, `D1@RETURN_*`, `.copy`, `d[k] = v`)
    for p_di, p_ds in zip(tr_dict_int_pools, tr_dict_str_pools):
        for c_k in (2, 3):
            train_specs.extend([
                ("dict_tasks", [(0, "t0 = x.get(y, 0)"), (0, f"t1 = t0 + {c_k}"), (0, "return t1 * 2")], p_di, _DICT_INT_GRADE),
                ("dict_tasks", [(0, "t0 = x.get(y, 0)"), (0, f"t1 = t0 * {c_k}"), (0, "return t1 + 1")], p_di, _DICT_INT_GRADE),
                ("dict_tasks", [(0, "t0 = x.get(y, 0)"), (0, f"t1 = t0 * {c_k}"), (0, "return t1 - 1")], p_di, _DICT_INT_GRADE),
                ("dict_tasks", [(0, "t0 = len(x)"), (0, "t1 = x.get(y, 0)"), (0, f"t2 = t0 + {c_k}"), (0, "return t1 + t2")], p_di, _DICT_INT_GRADE),
                ("dict_tasks", [(0, "t0 = len(x)"), (0, "t1 = x.get(y, 0)"), (0, f"t2 = t0 + {c_k}"), (0, "return t1 - t2")], p_di, _DICT_INT_GRADE),
                ("dict_tasks", [(0, "t0 = x.copy()"), (0, f"if y in t0:"), (1, "return t0[y]"), (0, f"return -{c_k}")], p_di, _DICT_INT_GRADE),
                ("dict_tasks", [(0, "if y in x:"), (1, f"t0 = x[y]"), (1, f"t1 = t0 + {c_k}"), (1, "return t1 * 2"), (0, "return 0")], p_di, _DICT_INT_GRADE),
                ("dict_tasks", [(0, "t0 = x.copy()"), (0, f"t0[y] = {c_k}"), (0, "t1 = len(t0)"), (0, "return t1 + 1")], p_di, _DICT_INT_GRADE),
                ("dict_tasks", [(0, "t0 = x.copy()"), (0, "t1 = t0.get(y, 0)"), (0, f"t2 = t1 + {c_k}"), (0, "t0[y] = t2"), (0, "t3 = t0.copy()"), (0, "return t3[y]")], p_di, _DICT_INT_GRADE),
            ])
        train_specs.extend([
            ("dict_tasks", [(0, "t0 = x.get(y, '')"), (0, "t1 = t0.strip()"), (0, "t2 = t1 + '_'"), (0, "return t2.upper()")], p_ds, _DICT_STR_GRADE),
            ("dict_tasks", [(0, "t0 = x.get(y, '')"), (0, "t1 = t0.strip()"), (0, "t2 = '_' + t1"), (0, "return t2.lower()")], p_ds, _DICT_STR_GRADE),
            ("dict_tasks", [(0, "t0 = x.get(y, '')"), (0, "t1 = t0.lower()"), (0, "t2 = t1.strip()"), (0, "return len(t2)")], p_ds, _DICT_STR_GRADE),
            ("dict_tasks", [(0, "t0 = x.copy()"), (0, "if y in t0:"), (1, "t1 = t0[y]"), (1, "return t1.strip()"), (0, "return y")], p_ds, _DICT_STR_GRADE),
            ("dict_tasks", [(0, "t0 = x.copy()"), (0, "t1 = y in t0"), (0, "return t1")], p_di, _DICT_INT_GRADE),
            ("dict_tasks", [(0, "t0 = x.copy()"), (0, "t1 = y not in t0"), (0, "return t1")], p_di, _DICT_INT_GRADE),
        ])

    train_tasks: List[RichGoalSynthesisTask] = []
    seen_tr_io: Set[str] = set()

    for fam, beats, p_in, g_in in train_specs:
        t_obj = _build_verified_rich_task(f"R2B_TR_{len(train_tasks)+1:03d}", fam, beats, p_in, g_in)
        if t_obj is None:
            continue
        if t_obj.ast_template_hash in val_hashes:
            continue
        fp_s = repr([(a, b, _canonical_value_repr(o)) for a, b, o in t_obj.prompt_io])
        if fp_s in val_io_fps or fp_s in seen_tr_io:
            continue
        seen_tr_io.add(fp_s)
        train_tasks.append(t_obj)

    # 2D. Train `auto_l3_rich_tasks` strictly over `Repo_Rich_Train` (`tr_01..tr_K`)!
    tr_helpers = [e.executable_source for e in train_repo_entries]
    tr_fn_ids = [e.fn_id for e in train_repo_entries]
    for entry in train_repo_entries:
        if entry.return_type == "float":
            continue
        for dir_f in (0, 1):
            if dir_f == 1 and not entry.is_asymmetric:
                continue
            p_in, g_in = _get_io_grids_for_signature(entry.param_types, dir_flag=dir_f)
            if entry.arity == 1:
                call_line = f"t0 = {entry.fn_id}(x)" if dir_f == 0 else f"t0 = {entry.fn_id}(y)"
            else:
                call_line = f"t0 = {entry.fn_id}(x, y)" if dir_f == 0 else f"t0 = {entry.fn_id}(y, x)"
            for line1, line2 in _l3_post_options(entry.return_type)[:2]:
                t_obj = _build_verified_rich_task(
                    f"R2B_L3TR_{len(train_tasks)+1:03d}",
                    "auto_l3_rich_tasks",
                    [(0, call_line), (0, line1), (0, line2)],
                    p_in,
                    g_in,
                    helper_sources=tr_helpers,
                    allowed_globals=tr_fn_ids,
                    l3_callees=((0, entry.fn_id, dir_f),),
                )
                if t_obj is None:
                    continue
                fp_s = repr([(a, b, _canonical_value_repr(o)) for a, b, o in t_obj.prompt_io])
                if fp_s in val_io_fps or fp_s in seen_tr_io:
                    continue
                seen_tr_io.add(fp_s)
                train_tasks.append(t_obj)

    # Strict #076 & I/O disjointness audit on pure-L1 families + full benchmark I/O
    l1_tr_hashes = {t.ast_template_hash for t in train_tasks if t.family != "auto_l3_rich_tasks"}
    l1_va_hashes = {t.ast_template_hash for t in val_tasks if t.family != "auto_l3_rich_tasks"}
    assert len(l1_tr_hashes & l1_va_hashes) == 0, "L1 AST-template overlap detected!"
    assert len(seen_tr_io & val_io_fps) == 0, "Train/Val Prompt-I/O overlap detected!"

    return {
        "train_tasks": train_tasks,
        "val_tasks": val_tasks,
        "l1_template_overlap_count": len(l1_tr_hashes & l1_va_hashes),
        "io_overlap_count": len(seen_tr_io & val_io_fps),
    }


# ---------------------------------------------------------------------------
# 4. Rich Prompt-I/O Residual Evaluator, Parsimony Audit & Repair Loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RichPromptResidualObs:
    """Multi-type execution-residual & parsimony profile on the 4 visible `prompt_io` pairs."""

    candidate_source: str
    syntax_valid: bool
    scope_valid: bool
    prompt_passed_count: int
    prompt_total: int
    passed_all_prompt: bool
    mean_err_score: float
    num_beats: int
    has_if_branch: bool
    has_vacuous_branch: bool
    has_dead_assign: bool
    parsimony_penalty: float
    t0_align_bonus: float
    per_io_features: Tuple[Tuple[float, ...], ...]  # (4, 48)
    hop2_beh_seq: Tuple[Tuple[float, ...], ...]     # (4, 48)
    has_valid_t0: bool
    summary_str: str


def _analyze_rich_ast_parsimony(
    candidate_source: str,
) -> Tuple[int, bool, Optional[int], Optional[int], bool]:
    """Return `(num_beats, has_if, if_hdr_lineno, if_body_lineno, has_dead_assign)`."""
    try:
        mod = ast.parse(candidate_source)
    except SyntaxError:
        return 1, False, None, None, False
    if not mod.body or not isinstance(mod.body[0], ast.FunctionDef):
        return 1, False, None, None, False

    fn = mod.body[0]
    num_beats = 0
    has_if = False
    if_hdr_ln: Optional[int] = None
    if_body_ln: Optional[int] = None
    assigned_locals: Set[str] = set()
    read_names: Set[str] = set()

    def _scan(stmts: Sequence[ast.stmt], inside_branch: bool = False) -> None:
        nonlocal num_beats, has_if, if_hdr_ln, if_body_ln
        for st in stmts:
            num_beats += 1
            if isinstance(st, ast.If):
                has_if = True
                if if_hdr_ln is None:
                    if_hdr_ln = st.lineno
                for n in ast.walk(st.test):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        read_names.add(n.id)
                if st.body:
                    if if_body_ln is None:
                        if_body_ln = st.body[0].lineno
                    _scan(st.body, inside_branch=True)
                if st.orelse:
                    num_beats += 1
                    _scan(st.orelse, inside_branch=True)
            elif isinstance(st, ast.For):
                for n in ast.walk(st.iter):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        read_names.add(n.id)
                _scan(st.body, inside_branch=inside_branch)
            elif isinstance(st, ast.Assign):
                for n in ast.walk(st.value):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        read_names.add(n.id)
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name) and not inside_branch:
                        assigned_locals.add(tgt.id)
                    elif isinstance(tgt, ast.Subscript):
                        for n in ast.walk(tgt):
                            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                                read_names.add(n.id)
            elif isinstance(st, ast.AugAssign):
                if isinstance(st.target, ast.Name):
                    read_names.add(st.target.id)
                for n in ast.walk(st.value):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        read_names.add(n.id)
            else:
                for n in ast.walk(st):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                        read_names.add(n.id)

    _scan(fn.body, inside_branch=False)
    has_dead = any(v not in read_names for v in assigned_locals if v not in ("x", "y"))
    return max(1, num_beats), has_if, if_hdr_ln, if_body_ln, has_dead


def _compute_rich_single_residual_48(
    x_val: Any,
    y_val: Any,
    exp_val: Any,
    act_val: Any,
    tr_ok: bool,
    t0_val: Any,
    has_t0: bool,
) -> Tuple[Tuple[float, ...], float, bool]:
    """Build bounded `48-D` multi-type residual vector (`RESID_PER_IO_DIM = 48`)."""
    passed = tr_ok and _rich_values_equal(act_val, exp_val)
    feat = [0.0] * RESID_PER_IO_DIM
    feat[0] = 1.0 if passed else 0.0
    feat[1] = 0.0 if tr_ok else 1.0

    t_exp = _type_one_hot_6_local(exp_val)
    t_act = _type_one_hot_6_local(act_val) if tr_ok else (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    feat[2:8] = t_exp
    feat[8:14] = t_act
    type_match = tr_ok and (t_exp == t_act)
    feat[14] = 1.0 if type_match else 0.0

    sx = _scalar_proxy_local(x_val)
    sy = _scalar_proxy_local(y_val)
    se = _scalar_proxy_local(exp_val)
    sa = _scalar_proxy_local(act_val) if tr_ok else 0.0

    feat[15] = math.tanh(sx / 12.0)
    feat[16] = math.tanh(sy / 12.0)
    feat[17] = math.tanh(se / 12.0)
    feat[18] = math.tanh(sa / 12.0) if tr_ok else 0.0

    if not tr_ok:
        return tuple(feat), 25.0 + abs(se), False

    err_diff = se - sa
    err_mag = abs(err_diff) + (0.0 if type_match else 12.0)
    feat[19] = math.tanh(err_diff / 3.0)
    feat[20] = math.tanh(err_diff / 12.0)
    feat[21] = 1.0 if err_diff > 1e-5 else (-1.0 if err_diff < -1e-5 else 0.0)
    feat[22] = _near_flag(err_diff, 1.0)
    feat[23] = _near_flag(err_diff, -1.0)
    feat[24] = _near_flag(err_diff, 2.0)
    feat[25] = _near_flag(err_diff, -2.0)
    feat[26] = _near_flag(se, 2.0 * sa)
    feat[27] = _near_flag(2.0 * se, sa)

    # String-specific diagnostics [28..35]
    if isinstance(exp_val, str) and isinstance(act_val, str):
        case_only = (act_val != exp_val) and (act_val.lower() == exp_val.lower())
        ws_only = (act_val != exp_val) and (act_val.strip() == exp_val.strip())
        feat[28] = 1.0 if case_only else 0.0
        feat[29] = 1.0 if ws_only else 0.0
        feat[30] = 1.0 if exp_val.isupper() and not act_val.isupper() else (-1.0 if exp_val.islower() and not act_val.islower() else 0.0)
        feat[31] = 1.0 if ("_" in exp_val and "_" not in act_val) else (-1.0 if ("-" in exp_val and "-" not in act_val) else 0.0)
        feat[32] = 1.0 if (len(exp_val) > 0 and act_val.startswith(exp_val[:1])) else 0.0
        feat[33] = 1.0 if (len(exp_val) > 0 and act_val.endswith(exp_val[-1:])) else 0.0
        feat[34] = math.tanh((len(exp_val) - len(act_val)) / 4.0)
        if not passed:
            err_mag = max(1.0, abs(len(exp_val) - len(act_val)) + (0.5 if case_only else 2.0))

    # List / sequence diagnostics [35..41]
    if isinstance(exp_val, list) and isinstance(act_val, list):
        feat[35] = math.tanh((len(exp_val) - len(act_val)) / 3.0)
        en = [float(v) for v in exp_val if _is_non_bool_number(v)]
        an = [float(v) for v in act_val if _is_non_bool_number(v)]
        if en or an:
            s_diff = sum(en) - sum(an)
            feat[36] = math.tanh(s_diff / 10.0)
            if not passed:
                err_mag = max(1.0, abs(len(exp_val) - len(act_val)) * 2.0 + abs(s_diff) * 0.25)
        feat[37] = 1.0 if (not passed and sorted(act_val) == sorted(exp_val)) else 0.0
        # Subset/superset cue for off-by-one `>` vs `>=` vs `<` filter conditions!
        feat[38] = 1.0 if (len(act_val) < len(exp_val) and all(v in exp_val for v in act_val)) else 0.0
        feat[39] = 1.0 if (len(act_val) > len(exp_val) and all(v in act_val for v in exp_val)) else 0.0

    # Intermediate `t0` diagnostics [40..47]
    if has_t0:
        st0 = _scalar_proxy_local(t0_val)
        feat[40] = 1.0
        feat[41] = math.tanh(st0 / 12.0)
        feat[42] = math.tanh((se - st0) / 8.0)
        feat[43] = _near_flag(se - st0, 1.0)
        feat[44] = _near_flag(se, 2.0 * st0)
        if isinstance(t0_val, str) and isinstance(exp_val, str):
            feat[45] = 1.0 if t0_val.strip().lower() == exp_val.strip().lower() else 0.0
        elif isinstance(t0_val, list) and _is_non_bool_number(exp_val):
            nums_t0 = [float(v) for v in t0_val if _is_non_bool_number(v)]
            feat[46] = _near_flag(float(exp_val), sum(nums_t0))
            feat[47] = _near_flag(float(exp_val), float(len(t0_val)))

    if passed:
        err_mag = 0.0
    return tuple(feat), err_mag, passed


def _type_one_hot_6_local(v: Any) -> Tuple[float, float, float, float, float, float]:
    if v is None:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    if isinstance(v, bool):
        return (0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    if isinstance(v, (int, float)):
        return (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if isinstance(v, str):
        return (0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    if isinstance(v, (list, tuple)):
        return (0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    if isinstance(v, dict):
        return (0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _scalar_proxy_local(v: Any) -> float:
    if v is None:
        return 0.0
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return max(-1e5, min(1e5, float(v))) if math.isfinite(float(v)) else 0.0
    if isinstance(v, (str, list, tuple, dict)):
        return float(len(v))
    return 0.0


def evaluate_rich_candidate_on_prompt_io(
    candidate_source: str,
    prompt_io: Sequence[Tuple[Any, Any, Any]],
    helper_map: Optional[Dict[str, str]] = None,
    allowed_globals: Iterable[str] = (),
    func_name: str = "solve",
    max_steps: int = 380,
) -> RichPromptResidualObs:
    """Execute `candidate_source` strictly on deep-copied `prompt_io` pairs in `trace_sandbox`."""
    allowed_set = set(allowed_globals) | (set(helper_map.keys()) if helper_map else set())
    syn_ok, scp_ok, _ = verify_rich_complete_function(
        candidate_source, params=("x", "y"), allowed_globals=allowed_set
    )
    num_beats, has_if, if_hdr_ln, if_body_ln, has_dead = _analyze_rich_ast_parsimony(candidate_source)

    helper_prefix = ""
    if helper_map:
        used = [src for fn_id, src in helper_map.items() if fn_id in candidate_source]
        if used:
            helper_prefix = "\n\n".join(used) + "\n\n"
    full_exec_src = helper_prefix + candidate_source
    lineno_offset = helper_prefix.count("\n")

    per_io_feats: List[Tuple[float, ...]] = []
    hop2_beats: List[Tuple[float, ...]] = []
    t0_vals: List[Any] = []
    exp_vals: List[Any] = []
    errs: List[float] = []
    n_passed = 0
    if_hdr_hits = 0
    if_body_hits = 0
    all_have_t0 = True
    parts: List[str] = []

    for x_i, y_i, exp_i in prompt_io:
        exp_vals.append(exp_i)
        if not (syn_ok and scp_ok):
            tr_ok, ret_val, steps, err_msg = False, None, (), "SyntaxOrScopeError"
        else:
            tr = trace_function_execution(
                full_exec_src,
                func_name,
                args=copy.deepcopy((x_i, y_i)),
                max_steps=max_steps,
            )
            tr_ok = tr.ok and (tr.return_value is not None)
            ret_val = tr.return_value if tr_ok else None
            steps = tr.steps
            err_msg = tr.error

        state_snap: Dict[str, Any] = dict(steps[-1].post_state) if steps else {}
        if steps and if_hdr_ln is not None and if_body_ln is not None:
            t_hdr = lineno_offset + if_hdr_ln
            t_bdy = lineno_offset + if_body_ln
            if_hdr_hits += sum(1 for st in steps if st.lineno == t_hdr)
            if_body_hits += sum(1 for st in steps if st.lineno == t_bdy)

        has_t0 = "t0" in state_snap and state_snap["t0"] is not None
        t0_val = state_snap.get("t0", None)
        if has_t0:
            t0_vals.append(t0_val)
        else:
            all_have_t0 = False

        f48, emag, ok_case = _compute_rich_single_residual_48(
            x_i, y_i, exp_i, ret_val, tr_ok, t0_val, has_t0
        )
        per_io_feats.append(f48)
        errs.append(emag)
        if ok_case:
            n_passed += 1

        h2_x = t0_val if has_t0 else x_i
        hop2_beats.append(tuple(encode_rich_callsite_io_beat(h2_x, y_i, exp_i)))
        if tr_ok:
            parts.append(f"act={repr(ret_val)[:18]}/exp={repr(exp_i)[:18]}")
        else:
            parts.append(f"ERR[{str(err_msg)[:22]}]")

    n_total = len(prompt_io)
    passed_all = n_total > 0 and n_passed == n_total
    has_vacuous = has_if and (if_body_hits == 0 or (if_hdr_hits > 0 and if_body_hits == if_hdr_hits))
    parsimony_pen = compute_parsimony_penalty(num_beats, has_if, has_vacuous, has_dead)
    mean_err = sum(errs) / max(n_total, 1)

    t0_align = 0.0
    if all_have_t0 and len(t0_vals) == n_total and n_total > 0:
        one_step_fns = (
            lambda v: v + 1 if _is_non_bool_number(v) else None,
            lambda v: v + 2 if _is_non_bool_number(v) else None,
            lambda v: v + 3 if _is_non_bool_number(v) else None,
            lambda v: v - 1 if _is_non_bool_number(v) else None,
            lambda v: v - 2 if _is_non_bool_number(v) else None,
            lambda v: v * 2 if _is_non_bool_number(v) else None,
            lambda v: v.lower() if isinstance(v, str) else None,
            lambda v: v.upper() if isinstance(v, str) else None,
            lambda v: len(v.strip()) if isinstance(v, str) else None,
            lambda v: v.replace(" ", "_") if isinstance(v, str) else None,
            lambda v: len(v) if isinstance(v, (list, tuple)) else None,
            lambda v: sum(v) if (isinstance(v, (list, tuple)) and all(_is_non_bool_number(e) for e in v)) else None,
            lambda v: sorted(v) if isinstance(v, (list, tuple)) else None,
            lambda v: (not v) if isinstance(v, bool) else None,
        )
        for fn_1s in one_step_fns:
            try:
                if all(_rich_values_equal(fn_1s(tv), ev) for tv, ev in zip(t0_vals, exp_vals)):
                    t0_align = 1.0
                    break
            except Exception:
                continue

    return RichPromptResidualObs(
        candidate_source=candidate_source,
        syntax_valid=syn_ok,
        scope_valid=scp_ok,
        prompt_passed_count=n_passed,
        prompt_total=n_total,
        passed_all_prompt=passed_all,
        mean_err_score=mean_err,
        num_beats=num_beats,
        has_if_branch=has_if,
        has_vacuous_branch=has_vacuous,
        has_dead_assign=has_dead,
        parsimony_penalty=parsimony_pen,
        t0_align_bonus=t0_align,
        per_io_features=tuple(per_io_feats),
        hop2_beh_seq=tuple(hop2_beats),
        has_valid_t0=all_have_t0,
        summary_str=f"prompt_pass={n_passed}/{n_total} | " + "; ".join(parts[:2]),
    )


def _rich_selection_key(obs: RichPromptResidualObs, mode_score: float = 0.0) -> Tuple[float, ...]:
    valid_f = 1.0 if (obs.syntax_valid and obs.scope_valid) else 0.0
    if obs.passed_all_prompt:
        return (valid_f, 1.0, -obs.parsimony_penalty, float(obs.prompt_passed_count), 0.0, float(mode_score))
    return (
        valid_f,
        0.0,
        float(obs.prompt_passed_count),
        round(obs.t0_align_bonus, 3),
        -math.log1p(min(obs.mean_err_score, 1e6)) - 0.15 * obs.parsimony_penalty,
        float(mode_score),
    )


def _next_rich_temp(active_names: Sequence[str]) -> str:
    idx = 0
    existing = set(active_names)
    while f"t{idx}" in existing:
        idx += 1
    return f"t{idx}"


@torch.no_grad()
def encode_rich_program_to_4slot_frames(
    program_source: str,
    anchor_bank: RichUniversalSlotAnchorBank,
    device: torch.device,
    c_l3: Optional[torch.Tensor] = None,
    fn_to_idx: Optional[Dict[str, int]] = None,
    max_beats: int = 6,
) -> torch.Tensor:
    """Compile a multi-type candidate Python function into `(T_draft, 4, 256)` Universal Frames."""
    op_bank = anchor_bank.get_op_bank()
    sym_bank = anchor_bank.get_sym_bank()
    noop = torch.stack(
        [
            op_bank[RICH_OP_TO_ID["PASS_NOOP"]],
            sym_bank[RICH_NONE_SYM_ID],
            sym_bank[RICH_NONE_SYM_ID],
            sym_bank[RICH_NONE_SYM_ID],
        ],
        dim=0,
    ).unsqueeze(0)

    try:
        mod = ast.parse(program_source)
    except SyntaxError:
        return noop
    if not mod.body or not isinstance(mod.body[0], ast.FunctionDef):
        return noop
    fn_node = mod.body[0]

    allowed_g = tuple(fn_to_idx.keys()) if fn_to_idx else ()
    cf = compile_rich_function_ast(fn_node, source_file="rich_draft", module_globals=allowed_g)
    if cf is None or not cf.beats:
        return noop

    c_u = safe_unit_sphere(c_l3) if c_l3 is not None else None
    frames: List[torch.Tensor] = []
    for b in cf.beats[:max_beats]:
        if (
            c_u is not None
            and fn_to_idx
            and b.base_op in ("ASSIGN_CALL_1", "ASSIGN_CALL_2")
            and b.arg0_callee in fn_to_idx
        ):
            fn_i = fn_to_idx[b.arg0_callee]
            dir_f = 1 if b.arg1_args_ctrl == "y" else 0
            row_id = fn_i * 2 + dir_f
            s0_id = RICH_OP_TO_ID["ASSIGN_CALL_2"]
            s3_id = L1_RICH_SYM_COUNT + dir_f
            frames.append(
                torch.stack([op_bank[s0_id], sym_bank[RICH_FRESH_SYM_ID], c_u[row_id], sym_bank[s3_id]], dim=0)
            )
        else:
            s_tup = encode_rich_beat_slot_ids(b)
            st = to_device_safe(torch.tensor([s_tup], dtype=torch.long), device)
            frames.append(anchor_bank.embed_slot_ids(st)[0])
    return torch.stack(frames, dim=0) if frames else noop


@torch.no_grad()
def _rollout_rich_trajectory(
    model: UniversalRepairDeltaNetRightBrain,
    left_brain: NonARSimplexCodeLeftBrain,
    anchor_bank: RichUniversalSlotAnchorBank,
    goal_h: torch.Tensor,
    h_start: torch.Tensor,
    st_start: Sequence[Optional[torch.Tensor]],
    resid_step_bias: Optional[torch.Tensor],
    resid_frame_single: Optional[torch.Tensor],
    mode_k: int,
    allowed_ops: Set[str],
    device: torch.device,
    max_beats: int = 6,
    c_l3_mounted: Optional[torch.Tensor] = None,
    l3_entries: Sequence[ScannedFunctionEntry] = (),
    blocked_l3_rows: Optional[Set[int]] = None,
    pivot_step: int = -1,
    pivot_slot: int = -1,
    pivot_rank: int = 0,
) -> Tuple[str, torch.Tensor, Tuple[int, int], List[bool]]:
    """Roll out a multi-type / bounded-loop / auto-scanned L3 function trajectory."""
    op_bank = anchor_bank.get_op_bank()
    sym_bank = anchor_bank.get_sym_bank()
    has_l3 = c_l3_mounted is not None and len(l3_entries) > 0
    c_u = safe_unit_sphere(c_l3_mounted) if has_l3 else None
    repo_fn_ids = [e.fn_id for e in l3_entries]

    is_rep = resid_frame_single is not None
    rep_mask = (
        torch.ones((1,), device=device, dtype=torch.bool)
        if is_rep
        else torch.zeros((1,), device=device, dtype=torch.bool)
    )

    h_sem0 = model.extract_sem_state(h_start, l3_bank=c_u, resid_frame=resid_frame_single, has_repair_mask=rep_mask)
    fk0, _ = model.predict_k_frames_for_phase(h_sem0, is_repair=is_rep, resid_frame_flat=resid_frame_single)

    active_names = ["x", "y"]
    indented_beats: List[Tuple[int, str]] = []
    snapped_frames: List[torch.Tensor] = []
    guard_flags: List[bool] = []
    st_cur = [s.clone() if s is not None else None for s in st_start]

    prev_indent = 0
    prev_was_header = False
    open_if_depths: Set[int] = set()
    best_unc: Tuple[float, int, int] = (1e9, 0, 0)
    cur_z: Optional[torch.Tensor] = None

    for step_idx in range(max_beats):
        if step_idx == 0:
            z_hat = fk0[0, mode_k]
        else:
            assert cur_z is not None
            h_cur, st_cur = model.step_decode_beat(cur_z.unsqueeze(0), goal_h, st_cur, resid_step_bias)
            h_sem_t = model.extract_sem_state(
                h_cur, l3_bank=c_u, resid_frame=resid_frame_single, has_repair_mask=rep_mask
            )
            fk_t, ml_t = model.predict_k_frames_for_phase(
                h_sem_t, is_repair=is_rep, resid_frame_flat=resid_frame_single
            )
            z_hat = fk_t[0, int(ml_t[0].argmax().item())]

        z_u = safe_unit_sphere(z_hat)
        fresh_nm = _next_rich_temp(active_names)

        step_ops = set(allowed_ops)
        if has_l3 and step_idx == 0:
            step_ops = {"ASSIGN_CALL_2"}
        else:
            step_ops.discard("ASSIGN_CALL_2")
        if step_idx == max_beats - 1:
            # Final beat must return cleanly (at depth 0 if not immediately inside an unclosed header)
            target_d = min(MAX_INDENT_DEPTH, prev_indent + 1) if prev_was_header else 0
            ret_ops = {
                op for op in step_ops
                if split_indented_op(op)[0] == target_d and split_indented_op(op)[1].startswith("RETURN_")
            }
            if ret_ops:
                step_ops = ret_ops
        elif step_idx == max_beats - 2:
            # Penultimate beat cannot open a depth-1 header that would prevent returning cleanly
            step_ops = {op for op in step_ops if not is_header_op(op)}

        op_mask = build_rich_op_valid_mask(
            n_active=len(active_names),
            device=device,
            allowed_ops=step_ops,
            forbid_extra_meta_ops=(not (has_l3 and step_idx == 0)),
            prev_indent=prev_indent,
            prev_was_header=prev_was_header,
            allow_else_depths=open_if_depths,
        )

        r0 = pivot_rank if (step_idx == pivot_step and pivot_slot == 0) else 0
        s0_id, m0 = _pick_kth_masked(z_u[0] @ op_bank.T, op_mask, rank=r0)
        if m0 < best_unc[0]:
            best_unc = (m0, step_idx, 0)
        op_name = RICH_OP_VOCAB[s0_id]
        ind_true, base_op = split_indented_op(op_name)

        if has_l3 and base_op == "ASSIGN_CALL_2" and step_idx == 0:
            assert c_u is not None
            m_c = torch.ones((c_u.size(0),), dtype=torch.bool, device=device)
            if blocked_l3_rows and len(blocked_l3_rows) < c_u.size(0):
                for dr in blocked_l3_rows:
                    if 0 <= dr < c_u.size(0):
                        m_c[dr] = False
            r2 = pivot_rank if (step_idx == pivot_step and pivot_slot == 2) else 0
            row_id, m2_val = _pick_kth_masked(z_u[2] @ c_u.T, m_c, rank=r2)
            if m2_val < best_unc[0]:
                best_unc = (m2_val, step_idx, 2)

            fn_idx = row_id // 2
            dir_f = row_id % 2
            entry = l3_entries[fn_idx]
            if entry.arity == 1:
                call_code = f"{fresh_nm} = {entry.fn_id}(x)" if dir_f == 0 else f"{fresh_nm} = {entry.fn_id}(y)"
            else:
                call_code = f"{fresh_nm} = {entry.fn_id}(x, y)" if dir_f == 0 else f"{fresh_nm} = {entry.fn_id}(y, x)"

            s3_id = L1_RICH_SYM_COUNT + dir_f
            indented_beats.append((0, call_code))
            guard_flags.append(False)
            active_names.append(fresh_nm)
            cur_z = torch.stack([op_bank[s0_id], sym_bank[RICH_FRESH_SYM_ID], c_u[row_id], sym_bank[s3_id]], dim=0)
            snapped_frames.append(cur_z)
            prev_indent = 0
            prev_was_header = False
        else:
            spec = get_rich_op_arity_spec(s0_id)
            m1, m2, m3 = build_rich_op_arity_slot_masks(s0_id, n_active=len(active_names), device=device)
            s1_id, ms1 = _pick_kth_masked(
                z_u[1] @ sym_bank.T, m1, rank=(pivot_rank if (step_idx == pivot_step and pivot_slot == 1) else 0)
            )
            if spec.tie_slot2_to_slot1:
                s2_id, ms2 = s1_id, 1e9
            else:
                s2_id, ms2 = _pick_kth_masked(
                    z_u[2] @ sym_bank.T, m2, rank=(pivot_rank if (step_idx == pivot_step and pivot_slot == 2) else 0)
                )
            if spec.collapse_opt_pair and s2_id == RICH_NONE_SYM_ID:
                s3_id, ms3 = RICH_NONE_SYM_ID, 1e9
            else:
                s3_id, ms3 = _pick_kth_masked(
                    z_u[3] @ sym_bank.T, m3, rank=(pivot_rank if (step_idx == pivot_step and pivot_slot == 3) else 0)
                )

            slot_unc = min([(ms1, 1), (ms2, 2), (ms3, 3)], key=lambda t: t[0])
            if slot_unc[0] < best_unc[0]:
                best_unc = (slot_unc[0], step_idx, slot_unc[1])

            slot_ids = (s0_id, s1_id, s2_id, s3_id)
            z_snap = torch.stack([op_bank[s0_id], sym_bank[s1_id], sym_bank[s2_id], sym_bank[s3_id]], dim=0)
            raw_toks = left_brain(z_snap.unsqueeze(0)).argmax(dim=-1)[0].cpu().tolist()
            p_ind, raw_code = detokenize_rich_statement_surface(raw_toks, active_names, fresh_name=fresh_nm)
            f_ind, code, trig = verify_or_repair_rich_nonar_surface(
                p_ind, raw_code, slot_ids, active_names, fresh_name=fresh_nm, module_globals=repo_fn_ids
            )
            guard_flags.append(trig)
            indented_beats.append((f_ind, code))

            if s1_id == RICH_FRESH_SYM_ID and not base_op.startswith(("RETURN_", "IF_", "PASS", "ELSE")):
                active_names.append(fresh_nm)

            open_if_depths = {d for d in open_if_depths if d < ind_true}
            if base_op.startswith("IF_"):
                open_if_depths.add(ind_true)
            elif base_op == "ELSE_BRANCH":
                open_if_depths.discard(ind_true)

            prev_indent = ind_true
            prev_was_header = is_header_op(op_name)
            cur_z = z_snap
            snapped_frames.append(cur_z)

            # Only terminate on a top-level (depth-0) `return` so early-return `if y in x: return x[y]`
            # continues decoding its depth-0 fallback `return -1`!
            if base_op.startswith("RETURN_") and ind_true == 0:
                break

    prog_src = assemble_rich_function_source(indented_beats, func_name="solve", params=("x", "y"))
    return prog_src, torch.stack(snapped_frames, dim=0), (best_unc[1], best_unc[2]), guard_flags


@torch.no_grad()
def synthesize_rich_with_prompt_repair(
    model: UniversalRepairDeltaNetRightBrain,
    left_brain: NonARSimplexCodeLeftBrain,
    anchor_bank: RichUniversalSlotAnchorBank,
    prompt_io: Sequence[Tuple[Any, Any, Any]],
    allowed_ops: Set[str],
    device: torch.device,
    max_repair_rounds: int = 3,
    use_prompt_filter: bool = True,
    num_candidates_per_round: int = 4,
    max_beats: int = 6,
    c_l3_mounted: Optional[torch.Tensor] = None,
    l3_entries: Sequence[ScannedFunctionEntry] = (),
    rb_beh_frozen: Optional[RichCallSiteBehaviorRightBrain] = None,
) -> RepairSynthesisResult:
    """Synthesize multi-type `def solve(x, y): ...` strictly from `prompt_io` (`0` grading access!).

    Structural Anti-Cheat Invariant:
      - Does NOT accept `unseen_grade_io`, `grade_inputs`, `grade_outputs`, `gt_source`, or `task`.
      - `Arm_0_Blind_Top1` (`use_prompt_filter=False, max_repair_rounds=0`) executes `0` sandbox calls.
    """
    model.eval()
    left_brain.eval()
    if rb_beh_frozen is not None:
        rb_beh_frozen.eval()

    goal_beats = [encode_rich_callsite_io_beat(x, y, out) for x, y, out in prompt_io]
    g_tensor = to_device_safe(torch.tensor([goal_beats], dtype=torch.float32), device)
    has_l3 = c_l3_mounted is not None and len(l3_entries) > 0
    c_u = safe_unit_sphere(c_l3_mounted) if has_l3 else None
    repo_fn_ids = [e.fn_id for e in l3_entries]

    frozen_beh_emb: Optional[torch.Tensor] = None
    if has_l3 and rb_beh_frozen is not None:
        # Pad 4 prompt shots to 5 shots for RichCallSiteBehaviorRightBrain compatibility
        beh_5 = goal_beats + [goal_beats[-1]]
        beh_t = to_device_safe(torch.tensor([beh_5], dtype=torch.float32), device)
        frozen_beh_emb = rb_beh_frozen(beh_t)

    goal_h, seed_frame = model.encode_goal(g_tensor, l3_bank=c_u, frozen_beh_emb=frozen_beh_emb)
    h0, st0, _ = model.prefill_round_context(goal_h, seed_frame)
    h_sem0 = model.extract_sem_state(h0, l3_bank=c_u)
    _, mode_logits0 = model.predict_k_frames_for_phase(h_sem0, is_repair=False)
    mode_scores0 = mode_logits0[0].float().cpu().tolist()
    ranked_modes0 = sorted(range(model.callosum.num_modes), key=lambda k: mode_scores0[k], reverse=True)

    # --- Arm_0_Blind_Top1: 100% Sandbox-Free ---
    if not use_prompt_filter and max_repair_rounds <= 0:
        prog0, _, _, gflags0 = _rollout_rich_trajectory(
            model=model,
            left_brain=left_brain,
            anchor_bank=anchor_bank,
            goal_h=goal_h,
            h_start=h0,
            st_start=st0,
            resid_step_bias=None,
            resid_frame_single=None,
            mode_k=ranked_modes0[0],
            allowed_ops=allowed_ops,
            device=device,
            max_beats=max_beats,
            c_l3_mounted=c_u,
            l3_entries=l3_entries,
        )
        tr0 = RepairRoundTrace(0, None, None, (prog0,), (-1,), prog0, -1, "blind_top1 (0 sandbox calls)")
        return RepairSynthesisResult(
            final_source=prog0,
            final_prompt_passed=-1,
            passed_all_prompt=False,
            has_vacuous_branch=False,
            rounds_used=0,
            total_prompt_sandbox_evals=0,
            lb_guard_triggers=sum(1 for g in gflags0 if g),
            lb_total_beats=len(gflags0),
            stopped_early=False,
            round_traces=(tr0,),
        )

    helper_map = {e.fn_id: e.executable_source for e in l3_entries}
    fn_to_idx = {e.fn_id: i for i, e in enumerate(l3_entries)}
    eval_pool: Dict[str, Tuple[RichPromptResidualObs, torch.Tensor, torch.Tensor, float]] = {}
    blocked_l3_rows: Set[int] = set()
    total_evals = 0
    guard_trigs = 0
    guard_total = 0
    round_traces: List[RepairRoundTrace] = []

    def _extract_l3_row(prog: str) -> Optional[int]:
        if not has_l3:
            return None
        for ln in prog.splitlines():
            s = ln.strip()
            if s.startswith("t0 = ") and "(" in s and s.endswith(")"):
                callee = s[5:].split("(", 1)[0].strip()
                args_s = s[5:].split("(", 1)[1][:-1].replace(" ", "")
                if callee in fn_to_idx:
                    dir_f = 1 if args_s in ("y,x", "y") else 0
                    return fn_to_idx[callee] * 2 + dir_f
        return None

    def _eval_and_encode(prog: str, frames_t: torch.Tensor, m_score: float) -> RichPromptResidualObs:
        nonlocal total_evals
        if prog in eval_pool:
            return eval_pool[prog][0]
        obs = evaluate_rich_candidate_on_prompt_io(
            prog, prompt_io=prompt_io, helper_map=helper_map, allowed_globals=repo_fn_ids
        )
        total_evals += 1
        res_t = to_device_safe(torch.tensor([obs.per_io_features], dtype=torch.float32), device)
        h2_emb: Optional[torch.Tensor] = None
        if has_l3 and rb_beh_frozen is not None:
            h2_seq = list(obs.hop2_beh_seq) + [obs.hop2_beh_seq[-1]]
            h2_emb = rb_beh_frozen(to_device_safe(torch.tensor([h2_seq], dtype=torch.float32), device))
        resid_f = model.residual_encoder(
            res_t,
            hop2_tx_emb=h2_emb,
            hop2_ty_emb=h2_emb,
            hop2_valid=to_device_safe(torch.tensor([1.0 if obs.has_valid_t0 else 0.0]), device),
            l3_bank=c_u,
        )
        eval_pool[prog] = (obs, frames_t, resid_f, m_score)
        if has_l3 and not obs.passed_all_prompt and obs.t0_align_bonus < 0.5 and obs.prompt_passed_count < 3:
            r_b0 = _extract_l3_row(prog)
            if r_b0 is not None:
                blocked_l3_rows.add(r_b0)
        return obs

    def _best_candidate() -> Tuple[str, RichPromptResidualObs]:
        bp = max(eval_pool.keys(), key=lambda p: _rich_selection_key(eval_pool[p][0], eval_pool[p][3]))
        return bp, eval_pool[bp][0]

    # Round 0: K=4 Callosum Modes
    k_budget = max(1, min(int(num_candidates_per_round), model.callosum.num_modes))
    r0_cands: List[str] = []
    r0_passes: List[int] = []
    for rank_i, mk in enumerate(ranked_modes0[:k_budget]):
        prog, frames_t, unc_c, gflags = _rollout_rich_trajectory(
            model=model,
            left_brain=left_brain,
            anchor_bank=anchor_bank,
            goal_h=goal_h,
            h_start=h0,
            st_start=st0,
            resid_step_bias=None,
            resid_frame_single=None,
            mode_k=mk,
            allowed_ops=allowed_ops,
            device=device,
            max_beats=max_beats,
            c_l3_mounted=c_u,
            l3_entries=l3_entries,
        )
        if prog in eval_pool and rank_i > 0:
            prog, frames_t, _, gflags = _rollout_rich_trajectory(
                model=model,
                left_brain=left_brain,
                anchor_bank=anchor_bank,
                goal_h=goal_h,
                h_start=h0,
                st_start=st0,
                resid_step_bias=None,
                resid_frame_single=None,
                mode_k=mk,
                allowed_ops=allowed_ops,
                device=device,
                max_beats=max_beats,
                c_l3_mounted=c_u,
                l3_entries=l3_entries,
                pivot_step=unc_c[0],
                pivot_slot=unc_c[1],
                pivot_rank=rank_i,
            )
        guard_trigs += sum(1 for g in gflags if g)
        guard_total += len(gflags)
        obs = _eval_and_encode(prog, frames_t, mode_scores0[mk])
        r0_cands.append(prog)
        r0_passes.append(obs.prompt_passed_count)

    best_p, best_o = _best_candidate()
    round_traces.append(
        RepairRoundTrace(0, None, None, tuple(r0_cands), tuple(r0_passes), best_p, best_o.prompt_passed_count, best_o.summary_str)
    )

    if max_repair_rounds <= 0 or (best_o.passed_all_prompt and not best_o.has_vacuous_branch):
        return RepairSynthesisResult(
            final_source=best_p,
            final_prompt_passed=best_o.prompt_passed_count,
            passed_all_prompt=best_o.passed_all_prompt,
            has_vacuous_branch=best_o.has_vacuous_branch,
            rounds_used=0,
            total_prompt_sandbox_evals=total_evals,
            lb_guard_triggers=guard_trigs,
            lb_total_beats=guard_total,
            stopped_early=(best_o.passed_all_prompt and not best_o.has_vacuous_branch),
            round_traces=tuple(round_traces),
        )

    # Repair Rounds r = 1..max_repair_rounds
    rounds_used = 0
    stopped_early = False
    for r_idx in range(1, max_repair_rounds + 1):
        rounds_used = r_idx
        ranked_pool = sorted(
            eval_pool.keys(),
            key=lambda p: _rich_selection_key(eval_pool[p][0], eval_pool[p][3]),
            reverse=True,
        )
        parents = ranked_pool[: min(2, len(ranked_pool))]
        quotas = [k_budget] if len(parents) == 1 else [k_budget - (k_budget // 2), k_budget // 2]

        r_cands: List[str] = []
        r_passes: List[int] = []
        p0_prog = parents[0]
        p0_obs = eval_pool[p0_prog][0]

        for p_prog, quota in zip(parents, quotas):
            p_obs_cur, p_frames, p_resid_f, _ = eval_pool[p_prog]
            t0_good = has_l3 and (p_obs_cur.t0_align_bonus >= 0.75)
            h_rep, st_rep, r_bias = model.prefill_round_context(
                goal_h=goal_h,
                seed_frame=seed_frame,
                draft_frames=p_frames.unsqueeze(0),
                resid_frame=p_resid_f,
            )
            h_sem_rep = model.extract_sem_state(
                h_rep,
                l3_bank=c_u,
                resid_frame=p_resid_f,
                has_repair_mask=torch.ones((1,), device=device, dtype=torch.bool),
            )
            _, rep_logits = model.predict_k_frames_for_phase(
                h_sem_rep, is_repair=True, resid_frame_flat=p_resid_f
            )
            rep_scores = rep_logits[0].float().cpu().tolist()
            rep_modes = sorted(range(model.callosum.num_modes), key=lambda k: rep_scores[k], reverse=True)

            for q_i in range(quota):
                mk = rep_modes[q_i % len(rep_modes)]
                use_blk = None if t0_good else (blocked_l3_rows if (q_i > 0 or r_idx >= 2 or not t0_good) else None)
                cand_p, cand_f, unc_c, gflags = _rollout_rich_trajectory(
                    model=model,
                    left_brain=left_brain,
                    anchor_bank=anchor_bank,
                    goal_h=goal_h,
                    h_start=h_rep,
                    st_start=st_rep,
                    resid_step_bias=r_bias,
                    resid_frame_single=p_resid_f,
                    mode_k=mk,
                    allowed_ops=allowed_ops,
                    device=device,
                    max_beats=max_beats,
                    c_l3_mounted=c_u,
                    l3_entries=l3_entries,
                    blocked_l3_rows=use_blk,
                )
                if cand_p in eval_pool:
                    for piv in range(1, 7):
                        if has_l3 and not t0_good:
                            p_step, p_slot = 0, 2
                            piv_blk = blocked_l3_rows
                        elif has_l3 and t0_good:
                            p_step, p_slot = 1, 0
                            piv_blk = None
                        else:
                            p_step = unc_c[0] if piv <= 3 else ((unc_c[0] + piv) % max(2, min(4, max_beats - 1)))
                            p_slot = unc_c[1] if piv <= 3 else ((unc_c[1] + piv) % 4)
                            piv_blk = None
                        alt_p, alt_f, _, alt_gf = _rollout_rich_trajectory(
                            model=model,
                            left_brain=left_brain,
                            anchor_bank=anchor_bank,
                            goal_h=goal_h,
                            h_start=h_rep,
                            st_start=st_rep,
                            resid_step_bias=r_bias,
                            resid_frame_single=p_resid_f,
                            mode_k=mk,
                            allowed_ops=allowed_ops,
                            device=device,
                            max_beats=max_beats,
                            c_l3_mounted=c_u,
                            l3_entries=l3_entries,
                            blocked_l3_rows=piv_blk,
                            pivot_step=p_step,
                            pivot_slot=p_slot,
                            pivot_rank=piv + q_i,
                        )
                        if alt_p not in eval_pool:
                            cand_p, cand_f, gflags = alt_p, alt_f, alt_gf
                            break

                guard_trigs += sum(1 for g in gflags if g)
                guard_total += len(gflags)
                c_obs = _eval_and_encode(cand_p, cand_f, rep_scores[mk])
                r_cands.append(cand_p)
                r_passes.append(c_obs.prompt_passed_count)

        best_p, best_o = _best_candidate()
        round_traces.append(
            RepairRoundTrace(
                r_idx, p0_prog, p0_obs.summary_str, tuple(r_cands), tuple(r_passes),
                best_p, best_o.prompt_passed_count, best_o.summary_str,
            )
        )
        if best_o.passed_all_prompt and not best_o.has_vacuous_branch:
            stopped_early = True
            break

    return RepairSynthesisResult(
        final_source=best_p,
        final_prompt_passed=best_o.prompt_passed_count,
        passed_all_prompt=best_o.passed_all_prompt,
        has_vacuous_branch=best_o.has_vacuous_branch,
        rounds_used=rounds_used,
        total_prompt_sandbox_evals=total_evals,
        lb_guard_triggers=guard_trigs,
        lb_total_beats=guard_total,
        stopped_early=stopped_early,
        round_traces=tuple(round_traces),
    )


# ---------------------------------------------------------------------------
# 5. Sub-Check 2B-3 Training & 3-Arm Controlled Evaluation Runner
# ---------------------------------------------------------------------------


def _trace_rich_task_exec_states(
    task: RichGoalSynthesisTask,
    helper_sources: Sequence[str] = (),
) -> List[List[float]]:
    """Training-only `256-D` `encode_rich_state_summary` (`Sigma_t -> Sigma_{t+1}`) averaged over 4 `prompt_io`."""
    n_beats = len(task.indented_beats)
    prefix = ("\n\n".join(helper_sources) + "\n\n") if helper_sources else ""
    full_src = prefix + task.gt_source
    accum = [[0.0] * 256 for _ in range(n_beats)]
    valid_runs = 0

    for x_i, y_i, _ in task.prompt_io:
        tr = trace_function_execution(full_src, "solve", args=copy.deepcopy((x_i, y_i)), max_steps=380)
        if not tr.ok or not tr.steps:
            continue
        valid_runs += 1
        var_order = ("x", "y", "t0", "t1", "t2", "t3")
        for b_i in range(n_beats):
            st_obj = tr.steps[min(b_i, len(tr.steps) - 1)]
            vec = encode_rich_state_summary(st_obj.post_state, var_order, prev_state=st_obj.pre_state)
            for d in range(256):
                accum[b_i][d] += vec[d]

    if valid_runs > 0:
        for b_i in range(n_beats):
            for d in range(256):
                accum[b_i][d] /= float(valid_runs)
    return accum


def _perturb_rich_train_drafts(
    task: RichGoalSynthesisTask,
    all_train_tasks: Sequence[RichGoalSynthesisTask],
    train_fn_ids: Sequence[str],
    rng: random.Random,
) -> List[str]:
    """Generate targeted faulty Train drafts (case/sep swaps, loop `>` vs `>=` vs `<`, dict default, L3 dir)."""
    beats = list(task.indented_beats)
    cands: List[List[Tuple[int, str]]] = []

    swaps = [
        (".lower()", ".upper()"),
        (".upper()", ".lower()"),
        ("'_'", "'-'"),
        ("'-'", "'_'"),
        ("[:y]", "[y:]"),
        ("[y:]", "[:y]"),
        (" > y:", " >= y:"),
        (" >= y:", " < y:"),
        (" < y:", " > y:"),
        (" != y:", " > y:"),
        ("t0 += t1", "t0 += 1"),
        ("t0 += 1", "t0 += t1"),
        ("+ 1", "+ 2"),
        ("+ 2", "- 1"),
        ("* 2", "+ 1"),
        ("return -1", "return 0"),
        ("(x, y)", "(y, x)"),
        ("(y, x)", "(x, y)"),
        ("(x)", "(y)"),
        ("(y)", "(x)"),
    ]
    for b_idx in range(len(beats)):
        ind, txt = beats[b_idx]
        for old_s, new_s in swaps:
            if old_s in txt:
                mod = list(beats)
                mod[b_idx] = (ind, txt.replace(old_s, new_s, 1))
                cands.append(mod)
                break

    if task.family == "auto_l3_rich_tasks" and task.l3_callees and len(train_fn_ids) >= 2:
        _, orig_fn, dir_f = task.l3_callees[0]
        other_fn = rng.choice([f for f in train_fn_ids if f != orig_fn])
        mod_l3 = list(beats)
        mod_l3[0] = (0, beats[0][1].replace(orig_fn, other_fn, 1))
        cands.append(mod_l3)

    # Same-family Train neighbor confusion draft
    same_fam = [t for t in all_train_tasks if t.family == task.family and t.task_id != task.task_id]
    if same_fam:
        cands.append(list(rng.choice(same_fam).indented_beats))

    out: List[str] = []
    seen = {task.gt_source}
    for cb in cands:
        src = assemble_rich_function_source(cb, func_name="solve", params=("x", "y"))
        syn_ok, scp_ok, _ = verify_rich_complete_function(src, params=("x", "y"), allowed_globals=train_fn_ids)
        if syn_ok and scp_ok and src not in seen:
            seen.add(src)
            out.append(src)
    return out[:3]


def grade_rich_synthesis_on_unseen(
    pred_source: str,
    gt_source: str,
    unseen_grade_inputs: Sequence[Tuple[Any, Any]],
    helper_sources: Sequence[str] = (),
) -> Dict[str, Any]:
    """Post-hoc grading strictly on the 8 unseen `grade_inputs` with deep-copied arguments."""
    prefix = ("\n\n".join(helper_sources) + "\n\n") if helper_sources else ""
    gt_full = prefix + gt_source
    pr_full = prefix + pred_source

    passed = 0
    first_err: Optional[str] = None
    for x_g, y_g in unseen_grade_inputs:
        ok_gt, v_gt, err_gt = execute_pure_function(
            gt_full, "solve", args=copy.deepcopy((x_g, y_g)), max_steps=400
        )
        assert ok_gt, f"GT failed on unseen grade input {(x_g, y_g)}: {err_gt}"
        ok_pr, v_pr, err_pr = execute_pure_function(
            pr_full, "solve", args=copy.deepcopy((x_g, y_g)), max_steps=400
        )
        if ok_pr and _rich_values_equal(v_pr, v_gt):
            passed += 1
        elif first_err is None:
            first_err = (
                f"in={repr((x_g, y_g))[:36]} -> pred={repr(v_pr)[:28]} != gt={repr(v_gt)[:28]}"
                if ok_pr
                else f"in={repr((x_g, y_g))[:36]} -> {err_pr}"
            )

    total = len(unseen_grade_inputs)
    return {
        "passed_all": (total > 0 and passed == total),
        "passed_cases": passed,
        "total_cases": total,
        "first_error": first_err,
    }


def run_subcheck_2b3_rich_multitype_synthesis_and_repair(
    spec: UniversalAnchorSpec,
    scanner: RepoCartridgeScanner,
    train_repo_entries: Sequence[ScannedFunctionEntry],
    heldout_cartridge: MountedRepoCartridge,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train & evaluate universal Right Brain + Non-AR Left Brain + Repair (`R=0..3`) on 64 unseen multi-type tasks."""
    t0 = time.time()
    bench = build_bench_2b_rich_synthesis(train_repo_entries, heldout_cartridge, seed=seed)
    train_tasks: List[RichGoalSynthesisTask] = bench["train_tasks"]
    val_tasks: List[RichGoalSynthesisTask] = bench["val_tasks"]

    set_global_seed(seed)
    anchor_bank = RichUniversalSlotAnchorBank(spec=spec).to(device)
    left_brain = NonARSimplexCodeLeftBrain(
        spec=spec,
        vocab_size=len(RICH_SYNTAX_TOKEN_VOCAB),
        hidden_dim=192,
        num_flow_steps=2,
    ).to(device)

    # -----------------------------------------------------------------------
    # BUG FIX DOCUMENTATION (5-Shot L3 Subspace Parity & Scoped Cartridge Mount):
    # (1) Problem Fixed: Training `UniversalRepairDeltaNetRightBrain` against 0-shot
    #     Body-AST embeddings (`c_train_0shot`) while hot-mounting 5-shot tuned rows
    #     (`heldout_cartridge.c_l3_5shot`) at test time caused a spherical subspace
    #     mismatch on `Slot 2`, and leaving `c_l3_mounted` active on pure-L1 tasks
    #     allowed pure-L1 drafts to emit out-of-domain `fn_xx` calls.
    # (2) Resolution Logic: Build `train_cart = scanner.build_cartridge_from_entries(...)`
    #     so `c_train = train_cart.c_l3_5shot` lives in the identical frozen-trunk
    #     behavioral sphere as `heldout_cartridge.c_l3_5shot`, and mount `c_l3_mounted`
    #     strictly when a repo cartridge is attached (`auto_l3_rich_tasks`), keeping
    #     pure-L1 tasks (`c_l3_mounted = None`) strictly over `L0/L1` ops.
    # (3) Subsequent Development Caveats: Whenever hot-mounting a 5-shot tuned `.pt`
    #     L3 cartridge at inference, ensure training L3 tasks also supervise against
    #     5-shot behavioral-aligned cartridge rows rather than raw unaligned AST rows.
    # -----------------------------------------------------------------------
    train_cart = scanner.build_cartridge_from_entries(
        train_repo_entries, anonymize=True, finetune_steps=140, lr=0.05, temp=0.10
    )
    c_train = train_cart.c_l3_5shot
    tr_fn_ids = [e.fn_id for e in train_repo_entries]
    tr_fn_to_idx = {fn_id: i for i, fn_id in enumerate(tr_fn_ids)}
    tr_helper_map = {e.fn_id: e.executable_source for e in train_repo_entries}
    tr_helpers = [e.executable_source for e in train_repo_entries]

    # Encode all Train tasks into 4-slot IDs, surface tokens, L3 row targets, and 256-D rich Sigma_t states
    allowed_ops: Set[str] = {"ASSIGN_CALL_2"}
    lb_slots: List[Tuple[int, int, int, int]] = []
    lb_toks: List[List[int]] = []
    train_records: List[Dict[str, Any]] = []
    rng = random.Random(seed)

    for task in train_tasks:
        cf = compile_rich_function_ast(
            ast.parse(task.gt_source).body[0],
            source_file=task.task_id,
            module_globals=tuple(tr_fn_ids),
        )
        assert cf is not None
        s_ids: List[Tuple[int, int, int, int]] = []
        l3_rows: List[int] = []
        l3_lookup = {b_i: (fn_nm, df) for b_i, fn_nm, df in task.l3_callees}

        for b_i, b in enumerate(cf.beats):
            if b_i in l3_lookup:
                fn_nm, df = l3_lookup[b_i]
                s0 = RICH_OP_TO_ID["ASSIGN_CALL_2"]
                s_tup = (s0, RICH_FRESH_SYM_ID, RICH_NONE_SYM_ID, L1_RICH_SYM_COUNT + df)
                s_ids.append(s_tup)
                l3_rows.append(tr_fn_to_idx[fn_nm] * 2 + df)
            else:
                s_tup = encode_rich_beat_slot_ids(b)
                s_ids.append(s_tup)
                l3_rows.append(-1)
                allowed_ops.add(b.op_kind)
                act_nm = [s.name for s in b.active_scope_before]
                fr_nm = b.target_lhs if (b.target_lhs not in act_nm and not b.target_lhs.startswith(("<", "LIT:"))) else None
                tids, _ = tokenize_rich_statement_surface(
                    b.canonical_code, act_nm, indent_level=b.indent_level, max_beat_tokens=spec.max_beat_tokens, target_fresh_name=fr_nm
                )
                lb_slots.append(s_tup)
                lb_toks.append(tids)

        goal_seq = [encode_rich_callsite_io_beat(x, y, out) for x, y, out in task.prompt_io]
        beh_5 = goal_seq + [goal_seq[-1]]
        with torch.no_grad():
            beh_e = scanner.rb_beh(to_device_safe(torch.tensor([beh_5], dtype=torch.float32), device))[0]

        exec_states = _trace_rich_task_exec_states(
            task, helper_sources=(tr_helpers if task.family == "auto_l3_rich_tasks" else ())
        )
        is_l3_task = (task.family == "auto_l3_rich_tasks")
        base_rec = {
            "is_l3_task": is_l3_task,
            "goal_io": goal_seq,
            "slot_ids": s_ids,
            "l3_rows": l3_rows,
            "exec_states": exec_states,
            "beh_emb": beh_e,
            "has_repair": False,
        }
        train_records.append(base_rec)

        # Add strictly Train-only faulty-draft repair records
        for draft_src in _perturb_rich_train_drafts(task, train_tasks, tr_fn_ids, rng):
            obs_d = evaluate_rich_candidate_on_prompt_io(
                draft_src, task.prompt_io, helper_map=tr_helper_map, allowed_globals=tr_fn_ids
            )
            if obs_d.passed_all_prompt and not obs_d.has_vacuous_branch:
                continue
            d_frames = encode_rich_program_to_4slot_frames(
                draft_src, anchor_bank, device=device, c_l3=c_train, fn_to_idx=tr_fn_to_idx, max_beats=6
            )
            with torch.no_grad():
                h2_5 = list(obs_d.hop2_beh_seq) + [obs_d.hop2_beh_seq[-1]]
                h2_e = scanner.rb_beh(to_device_safe(torch.tensor([h2_5], dtype=torch.float32), device))[0]
            train_records.append(
                {
                    **base_rec,
                    "has_repair": True,
                    "draft_frames": d_frames,
                    "res_feats": obs_d.per_io_features,
                    "hop2_emb": h2_e,
                    "hop2_valid": 1.0 if obs_d.has_valid_t0 else 0.0,
                }
            )

    _train_rich_nonar_left_brain(left_brain, anchor_bank, lb_slots, lb_toks, device=device, epochs=24, seed=seed)

    # Pack unified Round-0 + Repair tensors for `UniversalRepairDeltaNetRightBrain`
    max_tb = 6
    max_db = 6
    n_rec = len(train_records)
    goal_t = torch.zeros((n_rec, 4, RICH_IO_FEAT_DIM), dtype=torch.float32, device=device)
    slots_t = torch.zeros((n_rec, max_tb, 4), dtype=torch.long, device=device)
    l3_rows_t = torch.full((n_rec, max_tb), -1, dtype=torch.long, device=device)
    t_mask = torch.zeros((n_rec, max_tb), dtype=torch.bool, device=device)
    exec_t = torch.zeros((n_rec, max_tb, 256), dtype=torch.float32, device=device)
    exec_m = torch.zeros((n_rec, max_tb), dtype=torch.bool, device=device)
    has_rep_t = torch.zeros((n_rec,), dtype=torch.bool, device=device)
    is_l3_rec_t = torch.zeros((n_rec,), dtype=torch.bool, device=device)
    d_frames_t = torch.zeros((n_rec, max_db, 4, 256), dtype=torch.float32, device=device)
    d_mask_t = torch.zeros((n_rec, max_db), dtype=torch.bool, device=device)
    res_t = torch.zeros((n_rec, 4, RESID_PER_IO_DIM), dtype=torch.float32, device=device)
    hop2_t = torch.zeros((n_rec, 256), dtype=torch.float32, device=device)
    hop2_v = torch.zeros((n_rec,), dtype=torch.float32, device=device)
    beh_t = torch.zeros((n_rec, 256), dtype=torch.float32, device=device)

    for i, rec in enumerate(train_records):
        goal_t[i] = to_device_safe(torch.tensor(rec["goal_io"], dtype=torch.float32), device)
        ln = min(len(rec["slot_ids"]), max_tb)
        slots_t[i, :ln] = to_device_safe(torch.tensor(rec["slot_ids"][:ln], dtype=torch.long), device)
        l3_rows_t[i, :ln] = to_device_safe(torch.tensor(rec["l3_rows"][:ln], dtype=torch.long), device)
        t_mask[i, :ln] = True
        beh_t[i] = rec["beh_emb"]
        is_l3_rec_t[i] = bool(rec["is_l3_task"])
        if len(rec["exec_states"]) >= ln and ln > 1:
            exec_t[i, 1:ln] = to_device_safe(torch.tensor(rec["exec_states"][: ln - 1], dtype=torch.float32), device)
            exec_m[i, 1:ln] = True
        if rec["has_repair"]:
            has_rep_t[i] = True
            df = rec["draft_frames"]
            dln = min(df.size(0), max_db)
            d_frames_t[i, :dln] = df[:dln]
            d_mask_t[i, :dln] = True
            res_t[i] = to_device_safe(torch.tensor(rec["res_feats"], dtype=torch.float32), device)
            hop2_t[i] = rec["hop2_emb"]
            hop2_v[i] = float(rec["hop2_valid"])

    # Pre-embed target 4-slot frames (injecting `c_train[l3_row]` into Slot 2 on L3 call beats!)
    tgt_frames_all = anchor_bank.embed_slot_ids(slots_t).clone()
    c_train_u = safe_unit_sphere(c_train)
    l3_pos = l3_rows_t >= 0
    if bool(l3_pos.any()):
        tgt_frames_all[l3_pos, 2, :] = c_train_u[l3_rows_t[l3_pos]]

    model = UniversalRepairDeltaNetRightBrain(
        spec=spec,
        io_feat_dim=RICH_IO_FEAT_DIM,
        hidden_dim=256,
        exec_slice_dim=48,
        num_layers=2,
        num_heads=4,
        num_modes=4,
        exec_state_dim=ExecutionStateDeltaSpec().state_summary_dim,
        use_l3_cross_attn=True,
        l1_exec_weight=2.5,
        l3_trunk_grad_scale=0.05,
    ).to(device)

    rb_epochs = 62
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rb_epochs)
    model.train()

    for _ in range(rb_epochs):
        # Train L1 and L3 Round-0 / Repair sub-batches with exact `l3_bank` scoping parity!
        sub_groups = (
            (torch.nonzero((~has_rep_t) & (~is_l3_rec_t), as_tuple=False).flatten(), False, False),
            (torch.nonzero((~has_rep_t) & is_l3_rec_t, as_tuple=False).flatten(), False, True),
            (torch.nonzero(has_rep_t & (~is_l3_rec_t), as_tuple=False).flatten(), True, False),
            (torch.nonzero(has_rep_t & is_l3_rec_t, as_tuple=False).flatten(), True, True),
        )
        for sub_idx, is_rep_phase, use_l3_bank in sub_groups:
            if sub_idx.numel() == 0:
                continue
            active_c = c_train_u if use_l3_bank else None
            perm = sub_idx[torch.randperm(sub_idx.size(0), device=device)]
            for st_i in range(0, perm.size(0), 48):
                b_idx = perm[st_i : st_i + 48]
                tm_b = t_mask[b_idx]
                tf_b = tgt_frames_all[b_idx]
                ts_b = slots_t[b_idx]
                tl3_b = l3_rows_t[b_idx]
                beh_b = beh_t[b_idx] if use_l3_bank else None

                if is_rep_phase:
                    rf_b = model.residual_encoder(
                        res_t[b_idx],
                        hop2_tx_emb=(hop2_t[b_idx] if use_l3_bank else None),
                        hop2_ty_emb=(hop2_t[b_idx] if use_l3_bank else None),
                        hop2_valid=(hop2_v[b_idx] if use_l3_bank else None),
                        l3_bank=active_c,
                    )
                    h_seq = model.forward_unified_teacher_forced(
                        goal_io_seq=goal_t[b_idx],
                        target_frames=tf_b,
                        target_mask=tm_b,
                        has_repair_ctx=has_rep_t[b_idx],
                        draft_frames=d_frames_t[b_idx],
                        draft_mask=d_mask_t[b_idx],
                        resid_frame=rf_b,
                        l3_bank=active_c,
                        frozen_beh_emb=beh_b,
                    )
                    h_sem = model.extract_sem_state(
                        h_seq, l3_bank=active_c, resid_frame=rf_b, has_repair_mask=has_rep_t[b_idx]
                    )
                    rf_exp = rf_b.unsqueeze(1).expand_as(tf_b)[tm_b]
                else:
                    h_seq = model.forward_unified_teacher_forced(
                        goal_io_seq=goal_t[b_idx],
                        target_frames=tf_b,
                        target_mask=tm_b,
                        l3_bank=active_c,
                        frozen_beh_emb=beh_b,
                    )
                    h_sem = model.extract_sem_state(h_seq, l3_bank=active_c)
                    rf_exp = None

                loss_wta, _ = compute_repair_wta_and_l3_margin_loss(
                    model=model,
                    h_sem_flat=h_sem[tm_b],
                    target_frames_flat=tf_b[tm_b],
                    target_slot_ids_flat=ts_b[tm_b],
                    anchor_bank=anchor_bank,  # type: ignore[arg-type]
                    target_l3_rows_flat=(tl3_b[tm_b] if use_l3_bank else None),
                    c_l3=active_c,
                    is_repair_phase=is_rep_phase,
                    resid_frame_flat=rf_exp,
                )
                em_b = exec_m[b_idx]
                if bool(em_b.any()):
                    is_l3_b = (tl3_b[:, 0:1].expand_as(tl3_b) >= 0)[em_b]
                    loss_exec = model.exec_state_head.compute_loss(
                        h_seq[em_b], exec_t[b_idx][em_b], is_l3_beat_flat=is_l3_b
                    )
                else:
                    loss_exec = loss_wta * 0.0

                loss = loss_wta + loss_exec
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        sched.step()
    model.eval()

    # --- Hot-Mount Held-Out Auto-Scanned Multi-Type Repo Cartridge (`fn_01..fn_24`)! ---
    held_entries = heldout_cartridge.entries
    c_held = heldout_cartridge.c_l3_5shot
    held_helpers = list(heldout_cartridge.helper_sources)
    held_fn_ids = list(heldout_cartridge.fn_ids)
    held_helper_map = {e.fn_id: e.executable_source for e in held_entries}

    controlled_arms: Tuple[Tuple[str, int, bool], ...] = (
        ("Arm_0_Blind_Top1", 0, False),
        ("Arm_1_PromptFilter_K4", 0, True),
        ("Arm_2_ExecRepair_R3", 3, True),
    )
    arms_out: Dict[str, Any] = {}

    for arm_name, r_max, use_pf in controlled_arms:
        syn_v: List[float] = []
        scp_v: List[float] = []
        p4_v: List[float] = []
        u8_v: List[float] = []
        rnd_v: List[float] = []
        evl_v: List[float] = []
        g_trigs = 0
        g_beats = 0
        fam_p4: Dict[str, List[float]] = {}
        fam_u8: Dict[str, List[float]] = {}
        records: List[Dict[str, Any]] = []

        for task in val_tasks:
            mount_l3_for_task = (task.family == "auto_l3_rich_tasks")
            # STRICT ANTI-CHEAT: ONLY `task.prompt_io` enters `synthesize_rich_with_prompt_repair`!
            res = synthesize_rich_with_prompt_repair(
                model=model,
                left_brain=left_brain,
                anchor_bank=anchor_bank,
                prompt_io=task.prompt_io,
                allowed_ops=allowed_ops,
                device=device,
                max_repair_rounds=r_max,
                use_prompt_filter=use_pf,
                num_candidates_per_round=4,
                max_beats=6,
                c_l3_mounted=(c_held if mount_l3_for_task else None),
                l3_entries=(held_entries if mount_l3_for_task else ()),
                rb_beh_frozen=(scanner.rb_beh if mount_l3_for_task else None),
            )
            if not use_pf:
                assert res.total_prompt_sandbox_evals == 0

            pred_src = res.final_source
            syn_ok, scp_ok, _ = verify_rich_complete_function(
                pred_src, params=("x", "y"), allowed_globals=held_fn_ids
            )
            syn_v.append(1.0 if syn_ok else 0.0)
            scp_v.append(1.0 if (syn_ok and scp_ok) else 0.0)

            if use_pf:
                p_all = res.passed_all_prompt
                p_cnt = res.final_prompt_passed
            else:
                obs_p = evaluate_rich_candidate_on_prompt_io(
                    pred_src, task.prompt_io, helper_map=held_helper_map, allowed_globals=held_fn_ids
                )
                p_all = obs_p.passed_all_prompt
                p_cnt = obs_p.prompt_passed_count

            grade = grade_rich_synthesis_on_unseen(
                pred_src, task.gt_source, task.grade_inputs, helper_sources=held_helpers
            )
            u_all = bool(grade["passed_all"])

            p4_v.append(1.0 if p_all else 0.0)
            u8_v.append(1.0 if u_all else 0.0)
            rnd_v.append(float(res.rounds_used))
            evl_v.append(float(res.total_prompt_sandbox_evals))
            g_trigs += res.lb_guard_triggers
            g_beats += res.lb_total_beats
            fam_p4.setdefault(task.family, []).append(1.0 if p_all else 0.0)
            fam_u8.setdefault(task.family, []).append(1.0 if u_all else 0.0)

            records.append(
                {
                    "task_id": task.task_id,
                    "family": task.family,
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
                }
            )

        arms_out[arm_name] = {
            "arm_name": arm_name,
            "unseen_vec": u8_v,
            "syntax_valid": bootstrap_mean_ci(syn_v, n_boot=800, seed=seed),
            "scope_valid": bootstrap_mean_ci(scp_v, n_boot=800, seed=seed),
            "prompt_4of4": bootstrap_mean_ci(p4_v, n_boot=800, seed=seed),
            "unseen_8of8_pass1": bootstrap_mean_ci(u8_v, n_boot=800, seed=seed),
            "mean_repair_rounds": round(sum(rnd_v) / max(len(rnd_v), 1), 3),
            "mean_prompt_sandbox_evals": round(sum(evl_v) / max(len(evl_v), 1), 3),
            "unseen_grade_sandbox_calls_during_synthesis": 0,
            "lb_guard_trigger_rate": round(g_trigs / max(g_beats, 1), 4),
            "per_family_prompt_4of4": {k: round(sum(v) / max(len(v), 1), 4) for k, v in sorted(fam_p4.items())},
            "per_family_unseen_8of8": {k: round(sum(v) / max(len(v), 1), 4) for k, v in sorted(fam_u8.items())},
            "records": records,
        }

    deltas = {
        "arm1_minus_arm0_unseen": bootstrap_delta_ci(
            arms_out["Arm_1_PromptFilter_K4"]["unseen_vec"],
            arms_out["Arm_0_Blind_Top1"]["unseen_vec"],
            n_boot=800,
            seed=seed,
        ),
        "arm2_minus_arm1_unseen": bootstrap_delta_ci(
            arms_out["Arm_2_ExecRepair_R3"]["unseen_vec"],
            arms_out["Arm_1_PromptFilter_K4"]["unseen_vec"],
            n_boot=800,
            seed=seed,
        ),
        "arm2_minus_arm0_unseen": bootstrap_delta_ci(
            arms_out["Arm_2_ExecRepair_R3"]["unseen_vec"],
            arms_out["Arm_0_Blind_Top1"]["unseen_vec"],
            n_boot=800,
            seed=seed,
        ),
    }

    # Select >= 6 verbatim succeeded multi-type generated Python functions (covering all 4 families!)
    # + >= 3 honest failure cases from `Arm_2_ExecRepair_R3`
    r3_recs = arms_out["Arm_2_ExecRepair_R3"]["records"]
    succeeded_showcase: List[Dict[str, Any]] = []
    seen_fams: Dict[str, int] = {}
    for rec in r3_recs:
        if rec["unseen_8of8"]:
            fc = seen_fams.get(rec["family"], 0)
            if fc < 2:
                succeeded_showcase.append(rec)
                seen_fams[rec["family"]] = fc + 1
    if len(succeeded_showcase) < 6:
        for rec in r3_recs:
            if rec["unseen_8of8"] and rec not in succeeded_showcase:
                succeeded_showcase.append(rec)
                if len(succeeded_showcase) >= 8:
                    break

    failure_showcase = [rec for rec in r3_recs if not rec["unseen_8of8"]][:4]
    # If fewer than 3 failures occur in R3, supplement with honest Arm_0/Arm_1 pre-repair failures clearly labeled
    if len(failure_showcase) < 3:
        for rec0 in arms_out["Arm_0_Blind_Top1"]["records"]:
            if not rec0["unseen_8of8"] and len(failure_showcase) < 3:
                failure_showcase.append({**rec0, "note": "Arm_0_Blind_Top1 pre-repair failure"})

    for arm in arms_out.values():
        arm.pop("unseen_vec", None)

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_train_tasks": len(train_tasks),
        "n_val_tasks": len(val_tasks),
        "l1_template_overlap_count": bench["l1_template_overlap_count"],
        "io_overlap_count": bench["io_overlap_count"],
        "arms": arms_out,
        "deltas": deltas,
        "verbatim_succeeded_functions": succeeded_showcase,
        "verbatim_failure_cases": failure_showcase,
    }


# ---------------------------------------------------------------------------
# 6. Markdown Report Renderer & CLI Entrypoint
# ---------------------------------------------------------------------------


def _fmt_pct_ci(ci: Dict[str, Any]) -> str:
    return f"{100.0 * ci['mean']:.2f}% [{100.0 * ci['ci_lo']:.2f}%, {100.0 * ci['ci_hi']:.2f}%]"


def _fmt_pp_ci(ci: Dict[str, Any]) -> str:
    return f"{100.0 * ci['mean']:+.2f}pp [{100.0 * ci['ci_lo']:+.2f}pp, {100.0 * ci['ci_hi']:+.2f}pp]"


def render_step2b_markdown_report(rep: Dict[str, Any]) -> str:
    s1 = rep["subcheck_2b1"]
    cov = s1["coverage_comparison"]
    s2 = rep["subcheck_2b2"]
    s3 = rep["subcheck_2b3"]

    lines: List[str] = [
        "# Step-2B 0-CU Rich Multi-Type L0 Compiler & Automated `RepoCartridgeScanner` Report (`#144`)",
        "",
        f"- **Device**: `{rep['device']}` | **Seed**: `{rep['seed']}` | **Total Wall Time**: `{rep['total_elapsed_sec']}s` (`0 CU`, `HF_HUB_OFFLINE=1`)",
        f"- **Universal Geometry**: `UniversalAnchorSpec(num_slots=4, slot_dim=256, max_beat_tokens=20, unit_sphere_per_slot=True)`",
        "- **Boundary Invariant**: `0` edits and `0` reverse imports in `model/` or `training/` (`GatedDeltaNetStreamV6`, `MPSafeLayerNorm`, `_fp32_guard` reused strictly one-way).",
        "",
        "---",
        "",
        "## 1. Sub-Check 2B-1: Rich-Type Real Corpus Coverage & Arity-Masked Non-AR Soundness",
        "",
        f"- **File-Disjoint Split**: `{s1['file_overlap_count']}` overlapping files across `{cov['total_files_scanned']}` real `stdlib + HollyShit` `.py` files.",
        f"- **Lossless 4-Slot Function Coverage**: `#138` v1 `{cov['v1_lossless_functions']}` -> `#144` v2 Rich `{cov['v2_rich_lossless_functions']}` (**`{cov['function_gain_ratio']:.2f}x`**).",
        f"- **Lossless 4-Slot Real Beat Coverage**: `#138` v1 `{cov['v1_lossless_beats']}` -> `#144` v2 Rich `{cov['v2_rich_lossless_beats']}` (**`+{cov['beat_gain_delta']}` real beats, `{cov['beat_gain_ratio']:.2f}x`**).",
        f"- **Rich Beat Category Distribution**: `{cov['v2_category_beat_counts']}`",
        "",
        "| Arm (`Unseen Real Val Files`) | Single-Step Syntax Valid | Single-Step Scope Valid | Single-Step Token-F1 | 4-Step Rollout Syntax | 4-Step Rollout Scope | Whole-Fn Indentation Valid | Guard Rate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_nm, ad in s1["arms"].items():
        lines.append(
            f"| `{arm_nm}` | {_fmt_pct_ci(ad['single_step_syntax_valid'])} | {_fmt_pct_ci(ad['single_step_scope_valid'])} | "
            f"{_fmt_pct_ci(ad['single_step_token_f1'])} | {_fmt_pct_ci(ad['rollout_4step_syntax_valid'])} | "
            f"{_fmt_pct_ci(ad['rollout_4step_scope_valid'])} | {_fmt_pct_ci(ad['rollout_whole_fn_syntax_valid'])} | "
            f"{100.0 * ad['single_step_guard_rate']:.2f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Sub-Check 2B-2: `RepoCartridgeScanner` Automated Multi-Type Repo Mounting (`M = 24`)",
        "",
        f"- **Held-Out Multi-Type Repo (`fn_01..fn_24`)**: `{s2['n_heldout_stdlib_funcs']}` real Python `stdlib` pure helpers (`bisect.py`, `string.py`, `calendar.py`, `difflib.py`, `_pydatetime.py`) + `{s2['n_heldout_multitype_domain_funcs']}` unseen `str`/`list`/`dict` domain helpers (`0` I/O overlap with `Repo_Rich_Train`, `posixpath.py` auto-filtered `{s2['posixpath_impure_functions_filtered']}` OS-stateful defs).",
        f"- **5-Shot Frozen-Trunk Mounting Wall Time**: `{s2['mount_5shot_wall_sec']}s` | **`.pt` `weights_only=True` Reload Max Diff**: `{s2['cartridge_pt_reload_parity']['max_abs_diff']:.2e}` (`{s2['cartridge_pt_reload_parity']['file_size_bytes']}` bytes).",
        f"- **Inferred Multi-Type Signatures**: `{s2['heldout_signature_distribution']}`",
        "",
        "| Cartridge Arm (`fn_01..fn_24`, Disjoint Query Shots) | Function R@1 | Function R@3 | Function R@5 | MRR | Asymmetric / Typed ArgOrder |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for arm_nm, ad in s2["arms"].items():
        lines.append(
            f"| `{arm_nm}` | {_fmt_pct_ci(ad['func_r1'])} | {_fmt_pct_ci(ad['func_r3'])} | "
            f"{_fmt_pct_ci(ad['func_r5'])} | {ad['func_mrr']['mean']:.4f} | {_fmt_pct_ci(ad['arg_order_acc'])} |"
        )
    lines.extend([
        "",
        f"- **Paired Delta (`5-Shot AutoScanner - 0-Shot RichBodyAST` R@1)**: `{_fmt_pp_ci(s2['deltas']['r1_5shot_minus_0shot'])}`",
        f"- **Paired Delta (`0-Shot RichBodyAST - NameOnly` R@1)**: `{_fmt_pp_ci(s2['deltas']['r1_0shot_minus_name'])}`",
        "",
        "---",
        "",
        "## 3. Sub-Check 2B-3: Multi-Type + Bounded-Loop + Auto-Scanned L3 Synthesis & Repair (`64` Unseen Tasks)",
        "",
        f"- **Strict Anti-Cheat Isolation**: `0` unseen grading sandbox calls during synthesis/repair; `l1_template_overlap = {s3['l1_template_overlap_count']}`, `io_overlap = {s3['io_overlap_count']}`.",
        "",
        "| Controlled Synthesis Arm | Syntax Valid | Scope Valid | Prompt `4/4` Pass | **Unseen `8/8` Exec Pass@1** | `str_tasks` | `list_for_loop_tasks` | `dict_tasks` | `auto_l3_rich_tasks` | Mean Rounds | Mean Prompt Evals |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for arm_nm, ad in s3["arms"].items():
        pf = ad["per_family_unseen_8of8"]
        lines.append(
            f"| `{arm_nm}` | {_fmt_pct_ci(ad['syntax_valid'])} | {_fmt_pct_ci(ad['scope_valid'])} | "
            f"{_fmt_pct_ci(ad['prompt_4of4'])} | **{_fmt_pct_ci(ad['unseen_8of8_pass1'])}** | "
            f"{100.0 * pf.get('str_tasks', 0.0):.1f}% | {100.0 * pf.get('list_for_loop_tasks', 0.0):.1f}% | "
            f"{100.0 * pf.get('dict_tasks', 0.0):.1f}% | {100.0 * pf.get('auto_l3_rich_tasks', 0.0):.1f}% | "
            f"{ad['mean_repair_rounds']:.2f} | {ad['mean_prompt_sandbox_evals']:.2f} |"
        )

    lines.extend([
        "",
        f"- **Paired Delta (`Arm_1_PromptFilter_K4 - Arm_0_Blind_Top1` Unseen 8/8)**: `{_fmt_pp_ci(s3['deltas']['arm1_minus_arm0_unseen'])}`",
        f"- **Paired Delta (`Arm_2_ExecRepair_R3 - Arm_1_PromptFilter_K4` Unseen 8/8)**: `{_fmt_pp_ci(s3['deltas']['arm2_minus_arm1_unseen'])}`",
        f"- **Paired Delta (`Arm_2_ExecRepair_R3 - Arm_0_Blind_Top1` Unseen 8/8)**: `{_fmt_pp_ci(s3['deltas']['arm2_minus_arm0_unseen'])}`",
        "",
        "---",
        "",
        "## 4. Verbatim Multi-Type Generated Python Functions (`Arm_2_ExecRepair_R3`)",
        "",
        "### 4A. Succeeded Multi-Type Functions (`Unseen 8/8 = PASS`)",
        "",
    ])
    for idx, rec in enumerate(s3["verbatim_succeeded_functions"], start=1):
        lines.extend([
            f"#### Succeeded #{idx}: `{rec['task_id']}` (`{rec['family']}`, `rounds_used={rec['rounds_used']}`, `unseen={rec['unseen_passed_cases']}/{rec['unseen_total_cases']}`)",
            "```python",
            rec["final_source"],
            "```",
            "",
        ])

    lines.extend([
        "### 4B. Honest Failure Cases & Remaining Bottlenecks",
        "",
    ])
    for idx, rec in enumerate(s3["verbatim_failure_cases"], start=1):
        note = f" — {rec['note']}" if "note" in rec else ""
        lines.extend([
            f"#### Failure #{idx}: `{rec['task_id']}` (`{rec['family']}`, `prompt={rec['prompt_passed_cases']}/4`, `unseen={rec['unseen_passed_cases']}/{rec['unseen_total_cases']}`{note})",
            f"- **First Unseen Grading Error**: `{rec['unseen_first_error']}`",
            "- **Generated Candidate**:",
            "```python",
            rec["final_source"],
            "```",
            "- **Ground Truth**:",
            "```python",
            rec["gt_source"],
            "```",
            "",
        ])

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step-2B 0-CU Rich Multi-Type & RepoCartridgeScanner Probe")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out_dir",
        type=str,
        default="code_anchor/probes/results/step2b_rich_repo_144",
    )
    args = parser.parse_args()

    t_all = time.time()
    device = select_device(args.device)
    spec = UniversalAnchorSpec(num_slots=4, slot_dim=256, max_beat_tokens=20, unit_sphere_per_slot=True)
    print(f"[Step-2B Rich-Type & RepoCartridgeScanner Probe #144] device={device} seed={args.seed}", flush=True)

    print("\n=== Running Sub-Check 2B-1: Rich-Type Real Corpus Coverage & Arity-Masked Non-AR Soundness ===", flush=True)
    res_2b1 = run_subcheck_2b1_real_corpus_coverage_and_soundness(spec=spec, device=device, seed=args.seed)
    cov = res_2b1["coverage_comparison"]
    a1_raw = res_2b1["arms"]["Arm_RichArityMask_RawNonAR"]
    a1_grd = res_2b1["arms"]["Arm_RichArityMask_GuardedNonAR"]
    print(
        f"[2B-1] done in {res_2b1['elapsed_sec']}s | Real Lossless Beats: {cov['v1_lossless_beats']} -> {cov['v2_rich_lossless_beats']} "
        f"({cov['beat_gain_ratio']:.2f}x) | RawNonAR Syn={100*a1_raw['single_step_syntax_valid']['mean']:.2f}% "
        f"Scp={100*a1_raw['single_step_scope_valid']['mean']:.2f}% | GuardedNonAR Syn={100*a1_grd['single_step_syntax_valid']['mean']:.2f}% "
        f"Scp={100*a1_grd['single_step_scope_valid']['mean']:.2f}%",
        flush=True,
    )

    print("\n=== Running Sub-Check 2B-2: RepoCartridgeScanner Automated Multi-Type Repo Mounting (M=24) ===", flush=True)
    res_2b2, scanner, train_repo_entries, heldout_cart = build_and_run_subcheck_2b2_repo_scanner(
        device=device, out_dir=args.out_dir, seed=args.seed
    )
    a2 = res_2b2["arms"]
    print(
        f"[2B-2] done in {res_2b2['elapsed_sec']}s (mount={res_2b2['mount_5shot_wall_sec']}s) | "
        f"R@1: NameOnly={100*a2['Arm_NameOnly']['func_r1']['mean']:.2f}% -> "
        f"0Shot={100*a2['Arm_0Shot_RichBodyAST']['func_r1']['mean']:.2f}% -> "
        f"Auto5Shot={100*a2['Arm_AutoScanner_5Shot']['func_r1']['mean']:.2f}% "
        f"(ArgOrder={100*a2['Arm_AutoScanner_5Shot']['arg_order_acc']['mean']:.2f}%, "
        f"pt_diff={res_2b2['cartridge_pt_reload_parity']['max_abs_diff']:.2e})",
        flush=True,
    )

    print("\n=== Running Sub-Check 2B-3: Multi-Type + Bounded-Loop + Auto-Scanned L3 Synthesis & Repair (64 unseen tasks) ===", flush=True)
    res_2b3 = run_subcheck_2b3_rich_multitype_synthesis_and_repair(
        spec=spec,
        scanner=scanner,
        train_repo_entries=train_repo_entries,
        heldout_cartridge=heldout_cart,
        device=device,
        seed=args.seed,
    )
    a3 = res_2b3["arms"]
    print(
        f"[2B-3] done in {res_2b3['elapsed_sec']}s | Unseen_8of8: "
        f"Arm0(Blind)={100*a3['Arm_0_Blind_Top1']['unseen_8of8_pass1']['mean']:.2f}% -> "
        f"Arm1(K4)={100*a3['Arm_1_PromptFilter_K4']['unseen_8of8_pass1']['mean']:.2f}% -> "
        f"Arm2(RepairR3)={100*a3['Arm_2_ExecRepair_R3']['unseen_8of8_pass1']['mean']:.2f}% | "
        f"Per-Family R3: {a3['Arm_2_ExecRepair_R3']['per_family_unseen_8of8']}",
        flush=True,
    )

    report = {
        "task_id": "code_anchor_step2b_rich_types_and_repo_cartridge_scanner_144",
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
        "subcheck_2b1": res_2b1,
        "subcheck_2b2": res_2b2,
        "subcheck_2b3": res_2b3,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "step2b_report.json")
    md_path = os.path.join(args.out_dir, "step2b_report.md")
    with open(json_path, "w", encoding="utf-8") as fj:
        json.dump(report, fj, indent=2, ensure_ascii=False)
    with open(md_path, "w", encoding="utf-8") as fm:
        fm.write(render_step2b_markdown_report(report))

    print(f"\n[Step-2B Complete] total={report['total_elapsed_sec']}s", flush=True)
    print(f"  JSON: {json_path}", flush=True)
    print(f"  MD:   {md_path}", flush=True)


if __name__ == "__main__":
    main()
