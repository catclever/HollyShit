#!/usr/bin/env python3
"""Phase 5 v6.3 Fine-Span Bi-DeltaNet + Multi-Span Compositional Readout Probe (Task #157).

Controlled `0-CU` Apple Silicon MPS / CPU experiment testing whether upgrading Right-Brain
prompt reading from `v6.3`'s coarse clause vibes + 1-clause pointer to:
  - `split_prompt_into_fine_spans` (`<= 10` CJK chars atomic bricks, `max_fine_spans = 32`),
  - `BiDeltaNetFineSpanReader` (2-layer forward + 2-layer backward `GatedDeltaNetStreamV6`,
    ZERO slot `pos_emb` `#040`, `1024-D` cross-clause entity bridge `#109b`), and
  - `MultiSpanCompositionalHeadV1` (`K_pick = 3` sphere-normalized ST `#040` + `<NULL>` sinks +
    soft `span_usage_accum` + bounded `g_glue <= 0.35` + targeted `1..3` span `a_ids`)
cures `#156`'s `VERDICT_PROMPT_READING_ALSO_BROKEN` failure on `Bucket_Grounded` and unseen
multi-hop entity routing (`Orion -> Lyra -> 降级`), under identical 800-step training budget:

Controlled Arms (`steps = 800`, `bs = 16`, `seed = 42`, identical Grounded batch schedule):
  1. `Ref_B1a_PromptSim_1NN` (zero-learning Train-bank retrieval)
  2. `Ref_B2a_CopyPrompt` (whole-prompt parroting control)
  3. `Arm_Frozen_v63` (untouched `v6.3` baseline, `max_abs_diff == 0.0`)
  4. `Arm_Coarse_v63_Control` (unfrozen original `v6.3` coarse-clause + 1-clause pointer
     trained on the EXACT same Grounded + `TRAIN_ENTITIES` schedule for `800` steps)
  5. `Arm_FineSpan_Comp` (Treatment: `FineSpanCompositionalPlannerV1` initialized from `v6.3`
     + `BiDeltaNetFineSpanReader` + `MultiSpanCompositionalHeadV1`, trained on the exact
     same `800` steps)

Three Grounded Evaluation Suites (Zero External Encyclopedia Confounding):
  - Suite 1: Held-Out Real Human `Val Bucket_Grounded` (`N = 178`: `Sub_EntityExtraction N = 46`
    + `Sub_MathLogic N = 132`, exact `#156` turns & `Pool64`), evaluated BOTH via direct
    end-to-end **`T2_OracleGT_B1` generated text** (`46 Sub_EntityExtraction + 32 Sub_MathLogic`)
    AND full `178`-turn continuous latent & 1-NN snapped `Pool64_SemR@1` (`#156` continuity).
  - Suite 2: Unseen `VAL_ENTITIES` Multi-Hop Routing Benchmark (`N = 32`: `Orion -> Lyra -> 降级`
    + `31` unseen 2-hop/3-hop competing-branch chains, `0%` overlap with `TRAIN_ENTITIES`),
    decoded directly through `T2_OracleGT_B1` (`TargetStateAcc`, `QueriedEntityPreservedRate`,
    `DistractorLeakRate`, `ExactHopRouteAcc`).
  - Suite 3: Verbatim side-by-side `T2_OracleGT_B1` Chinese outputs (`Frozen_v63` vs
    `Arm_Coarse_v63_Control` vs `Arm_FineSpan_Comp` + per-beat picked `1..3` fine bricks) on
    `val_198` (`春天小草断句`), `Orion -> Lyra`, 2 held-out `Sub_EntityExtraction` Val turns,
    `48吨水池`, and `val_185` (`杨太太做小便帽`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from model.fine_span_compositional_readout_v1_task_157 import (
        BiDeltaNetFineSpanReader,
        FineSpanCompositionalPlannerV1,
        MultiSpanCompositionalHeadV1,
        build_fine_span_token_pool,
        compute_greedy_oracle_multispan_targets,
        pack_selected_spans_for_t2_a_ids,
        split_prompt_into_fine_spans,
    )
except ImportError:
    from model.fine_span_compositional_readout_v1 import (
        BiDeltaNetFineSpanReader,
        FineSpanCompositionalPlannerV1,
        MultiSpanCompositionalHeadV1,
        build_fine_span_token_pool,
        compute_greedy_oracle_multispan_targets,
        pack_selected_spans_for_t2_a_ids,
        split_prompt_into_fine_spans,
    )

from experiments.phase5_v6_reasoning.callosum_manifold_snap_probe import (
    CURATED_SHOWCASE_REFERENCE_ANSWERS,
    ManifoldSnapBank,
    _clean_md_cell,
)
from experiments.phase5_v6_reasoning.corpus_callosum_v0_probe import (
    _build_synthetic_tiny_env,
    _collate_cot_records_batch,
    load_cot_jsonl_records,
    split_train_val_records,
)
from experiments.phase5_v6_reasoning.pure_mask_block_ladder_probe import (
    _max_base_param_abs_diff,
    _snapshot_base_params_cpu,
)
from experiments.phase5_v6_reasoning.right_brain_dumb_baseline_audit_probe import (
    extract_content_entities,
    paired_bootstrap_delta,
    reconstruct_split_metadata,
)
from experiments.phase5_v6_reasoning.s0_diagnostic_probe import (
    _atomic_write_json,
    _atomic_write_text,
    _safe_mean,
    assert_encoded_batch_healthy,
    resolve_s0_device,
)
from experiments.phase5_v6_reasoning.same_turn_discrete_readout_probe import (
    compute_weights_max_abs_diff,
    run_b1a_or_b2a_items,
    snapshot_model_weights,
)
from experiments.phase5_v6_reasoning.v63_prompt_grounded_vs_knowledge_wall_audit import (
    DEFAULT_TOP150_DISCOURSE_BIGRAMS,
    _batched_query_1nn_tabu_cpu,
    _count_clean_num_hits,
    build_bucket_and_quartile_slices,
    build_deterministic_pool64_indices,
    build_train_boilerplate_bigrams,
    classify_turn_grounding,
    compute_closed_loop_per_turn_bundle,
    compute_pool64_sem_r1_per_turn,
    extract_clean_math_numbers,
    make_deterministic_extra_distractors,
    run_batched_val_closed_loop_rollout_cpu,
    summarize_closed_loop_on_slice,
)
from experiments.phase5_v6_reasoning.v63_unfrozen_3beat_self_rollout_probe import (
    _build_synthetic_train_bank_and_meta,
    compute_v63_self_rollout_loss,
    compute_whitener_max_abs_diff,
    slice_encoded_turn_batch,
    snapshot_whitener_buffers,
)
from experiments.phase5_v6_reasoning.verify_reasoning_ablation import (
    TRAIN_ACTIONS,
    TRAIN_ENTITIES,
    TRAIN_STATES,
    TRAIN_VALUES,
    VAL_ENTITIES as BASE_VAL_ENTITIES,
    VAL_STATES,
)
from model.phase5_v6_reasoning_deltanet import (
    FrozenKnowledgePool,
    Phase5V6ReasoningPlanner,
    SoftTurnSpokenSubspaceDeflatorV6,
    load_frozen_simplex_broca_v43,
    load_phase5_v6_planner,
)
from model.pure_mask_block_ladder_lora_v1 import (
    ARM_T2_B1,
    PureMaskBlockLadderBrocaV1,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    _fmt_pct,
    encode_raw_char_ids,
    load_frozen_phase1_v3_encoder,
    non_stutter_rate,
    pack_id_sequences,
    set_seed,
)
from training.train_phase5_v6_reasoning_cuda import (
    _distinct_char_bigram_ratio,
    _encode_flat_ids_zgod,
    _has_native_bf16,
    decompose_target_into_macro_and_beats,
    encode_reasoning_batch,
)


# ---------------------------------------------------------------------------
# Constants & Strict Train/Val Disjoint Entity Pools
# ---------------------------------------------------------------------------

ARM_NAMES_ALL: Tuple[str, ...] = (
    "Ref_B1a_PromptSim_1NN",
    "Ref_B2a_CopyPrompt",
    "Arm_Frozen_v63",
    "Arm_Coarse_v63_Control",
    "Arm_FineSpan_Comp",
)

NEURAL_ARM_NAMES: Tuple[str, ...] = (
    "Arm_Frozen_v63",
    "Arm_Coarse_v63_Control",
    "Arm_FineSpan_Comp",
)

VAL_ENTITIES: Tuple[str, ...] = tuple(
    dict.fromkeys(
        list(BASE_VAL_ENTITIES)
        + [
            "节点Orion",
            "网关Lyra",
            "节点Draco",
            "缓存Vega",
        ]
    )
)

ORION_CANONICAL_PROMPT: str = (
    "节点Orion连向网关Lyra；网关Lyra状态为降级；"
    "节点Draco连向缓存Vega；缓存Vega状态为正常。"
    "请问节点Orion最终处于何种状态？"
)
ORION_CANONICAL_GT: str = "因此节点Orion最终处于降级状态。"

SPRING_VAL198_FALLBACK_PROMPT: str = (
    "对下列文本进行断句，并输出所有的句子。"
    "“美好的春天，温暖的阳光照耀着大地，小草从地里钻出来，迎接这个美好的季节。”"
)
SPRING_VAL198_FALLBACK_GT: str = (
    "美好的春天。 温暖的阳光照耀着大地。 小草从地里钻出来。 迎接这个美好的季节。"
)

POOL_48T_PROMPT: str = (
    "一个水池每小时进水12吨，同时排水4吨；水池总容量为48吨。请问从空池开始装满需要几小时？"
)
POOL_48T_GT: str = " ".join(CURATED_SHOWCASE_REFERENCE_ANSWERS["zh_logic_math"]).strip()

BEANIE_VAL185_FALLBACK_PROMPT: str = (
    "杨太太为孤儿院的孩子们制作小便帽。周一，她制作了10顶小便帽，"
    "周二和周三加起来制作的数量是周一的两倍，而周四比周一多制作了5顶，"
    "周五比周四少制作了5顶。然后，她均匀地分配小便帽并发送到5个孤儿院。"
    "杨太太向每个孤儿院发送了多少顶小便帽？"
)
BEANIE_VAL185_FALLBACK_GT: str = (
    "杨太太每天制作的小便帽数量如下： 周一：10顶 周二+周三：周一的两倍，即 10 × 2 = 20 顶 答案：11"
)

_ASCII_WORD_EXTRACT_RE = re.compile(r"[A-Za-z]{3,}")
_PUNCT_WS_STRIP_RE = re.compile(r"[\s，,。；;：:？！?!、“”\"‘’'()（）【】\[\]《》]+")


def extract_entity_core_token(entity_str: str) -> str:
    """Extract canonical identifier core (e.g. `'节点Orion'` -> `'orion'`, `'翠微信息'` -> `'翠微信息'`)."""
    m = _ASCII_WORD_EXTRACT_RE.search(entity_str or "")
    if m is not None:
        return m.group(0).lower()
    return (entity_str or "").strip().lower()


def assert_strict_entity_and_prompt_disjointness(
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    train_entities: Sequence[str] = TRAIN_ENTITIES,
    val_entities: Sequence[str] = VAL_ENTITIES,
) -> Dict[str, Any]:
    """Assert 0% overlap between `TRAIN_ENTITIES` and `VAL_ENTITIES` and 0 prompt leak."""
    tr_set = set(train_entities)
    va_set = set(val_entities)
    exact_overlap = tr_set & va_set
    if exact_overlap:
        raise AssertionError(f"TRAIN_ENTITIES & VAL_ENTITIES overlap: {sorted(exact_overlap)}")

    tr_cores = {extract_entity_core_token(e) for e in tr_set}
    va_cores = {extract_entity_core_token(e) for e in va_set}
    core_overlap = tr_cores & va_cores
    if core_overlap:
        raise AssertionError(
            f"TRAIN_ENTITIES & VAL_ENTITIES bare identifier overlap: {sorted(core_overlap)}"
        )

    for must_unseen in ("orion", "lyra", "draco", "vega", "zeta", "kappa"):
        if must_unseen in tr_cores:
            raise AssertionError(f"Unseen Val entity {must_unseen!r} leaked into TRAIN_ENTITIES!")

    tr_prompts = {str(r["prompt_text"]).strip() for r in train_records}
    va_prompts = {str(r["prompt_text"]).strip() for r in val_records}
    prompt_overlap = tr_prompts & va_prompts
    if prompt_overlap:
        raise AssertionError(
            f"Train/Val prompt overlap detected ({len(prompt_overlap)} turns)!"
        )

    # Verify zero occurrence of VAL_ENTITIES in training prompts/answers
    for r in train_records:
        full_tr = (str(r.get("prompt_text", "")) + " " + " ".join(r.get("ans_sents", []))).lower()
        for vc in va_cores:
            if len(vc) >= 4 and vc.isascii():
                if re.search(rf"\b{re.escape(vc)}\b", full_tr) or (
                    f"节点{vc}" in full_tr or f"网关{vc}" in full_tr or f"缓存{vc}" in full_tr
                ):
                    raise AssertionError(
                        f"Unseen VAL_ENTITY core {vc!r} leaked into training record!"
                    )
            elif len(vc) >= 3 and vc in full_tr:
                raise AssertionError(f"Unseen CJK VAL_ENTITY {vc!r} leaked into training record!")

    return {
        "n_train_entities": len(tr_set),
        "n_val_entities": len(va_set),
        "entity_overlap": 0,
        "core_overlap": 0,
        "prompt_overlap": 0,
    }


def _record_contains_val_entity(
    rec: Dict[str, Any],
    val_cores: Set[str],
) -> bool:
    txt = (str(rec.get("prompt_text", "")) + " " + " ".join(rec.get("ans_sents", []))).lower()
    for vc in val_cores:
        if len(vc) >= 4 and vc.isascii():
            if re.search(rf"\b{re.escape(vc)}\b", txt) or (vc in txt):
                return True
        elif len(vc) >= 3 and (vc in txt):
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Synthetic Disjoint `TRAIN_ENTITIES` (600) & Unseen `VAL_ENTITIES` MultiHop-32
# ---------------------------------------------------------------------------


def generate_train_entity_chains_600(
    n_total: int = 600,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Generate `600` strictly `TRAIN_ENTITIES`-only grounded turns (`0%` `VAL_ENTITIES` overlap).

    Composition:
      - `500` 2-hop / 3-hop shuffled competing-branch entity-routing turns (`TRAIN_ENTITIES` + `TRAIN_STATES`).
      - `50` 3-entity anti-interference attribute-routing turns (`TRAIN_ENTITIES` + `TRAIN_ACTIONS` + `TRAIN_VALUES`).
      - `50` verbatim multi-clause sentence-splitting turns (`TRAIN_ENTITIES` + `TRAIN_STATES`) so
        `span_usage_accum` learns position-free multi-beat sequential extraction.
    """
    assert len(set(TRAIN_ENTITIES) & set(VAL_ENTITIES)) == 0
    rng = random.Random(int(seed) + 15701)
    ents = list(TRAIN_ENTITIES)
    states = list(TRAIN_STATES)
    acts = list(TRAIN_ACTIONS)
    vals = list(TRAIN_VALUES)
    edge_verbs = ("连向", "调用", "指向")

    n_hop_turns = int(round(0.8334 * float(n_total)))
    n_rem = max(0, int(n_total) - n_hop_turns)
    n_attr_turns = n_rem // 2
    n_split_turns = n_rem - n_attr_turns

    records: List[Dict[str, Any]] = []

    # A. 2-hop & 3-hop shuffled competing-branch multi-hop chains (TRAIN_ENTITIES only)
    for i in range(n_hop_turns):
        target_chain = i % 2
        target_state_last = (i // 2) % 2 == 1
        n_hops = 1 + ((i // 4) % 2)  # 1 edge + state = 2-hop; 2 edges + state = 3-hop
        if (i // 8) % 3 == 2:
            n_hops = 3  # include 3-edge chains as well
        nodes = rng.sample(ents, 2 * (n_hops + 1))
        st2 = rng.sample(states, 2)
        chains = [nodes[: n_hops + 1], nodes[n_hops + 1 :]]
        c_states = [st2[0], st2[1]]
        path = chains[target_chain]
        src = path[0]
        t_state = c_states[target_chain]

        facts: List[Tuple[str, int, bool]] = []
        for c_id in (0, 1):
            cn = chains[c_id]
            for h in range(n_hops):
                v_edge = edge_verbs[(i + h + c_id) % len(edge_verbs)]
                facts.append((f"{cn[h]}{v_edge}{cn[h + 1]}", c_id, False))
            facts.append((f"{cn[-1]}状态为{c_states[c_id]}", c_id, True))

        rng.shuffle(facts)
        st_pos = [idx_f for idx_f, f in enumerate(facts) if f[2]]
        if (facts[st_pos[-1]][1] == target_chain) != target_state_last:
            i0, i1 = st_pos[0], st_pos[-1]
            facts[i0], facts[i1] = facts[i1], facts[i0]

        clauses = [
            body + ("。" if idx_f == len(facts) - 1 else "；")
            for idx_f, (body, _, _) in enumerate(facts)
        ]
        q_templates = (
            f"请问{src}最终处于何种状态？",
            f"请追踪{src}目前处于何种状态？",
            f"请汇报{src}的最终状态。",
        )
        q_clause = q_templates[i % len(q_templates)]
        prompt_beats = clauses + [q_clause]
        prompt_roles = [0] * len(clauses) + [1]

        think_beats = [f"{path[h]}连向{path[h + 1]}。" for h in range(n_hops)] + [
            f"{path[-1]}状态为{t_state}。"
        ]
        ans_templates = (
            f"因此{src}最终处于{t_state}状态。",
            f"{src}最终状态为{t_state}。",
        )
        ans_sent = ans_templates[i % len(ans_templates)]
        records.append(
            {
                "prompt_text": "".join(prompt_beats),
                "prompt_beats": prompt_beats,
                "prompt_roles": prompt_roles,
                "need_think": True,
                "think_beats": think_beats,
                "ans_sents": [ans_sent],
                "lang": "zh",
                "domain": "synth_train_multihop",
            }
        )

    # B. 3-entity anti-interference attribute extraction (TRAIN_ENTITIES only)
    for i in range(n_attr_turns):
        e3 = rng.sample(ents, 3)
        a3 = rng.sample(acts, 3)
        v3 = rng.sample(vals, 3)
        t_pos = i % 3
        t_e, t_a, t_v = e3[t_pos], a3[t_pos], v3[t_pos]
        p_beats = [
            f"{e3[0]}负责{a3[0]}，指标为{v3[0]}；",
            f"{e3[1]}负责{a3[1]}，指标为{v3[1]}；",
            f"{e3[2]}负责{a3[2]}，指标为{v3[2]}。",
            f"请问{t_e}负责什么动作及指标？",
        ]
        records.append(
            {
                "prompt_text": "".join(p_beats),
                "prompt_beats": p_beats,
                "prompt_roles": [0, 0, 0, 1],
                "need_think": True,
                "think_beats": [f"锁定{t_e}，{t_a}，指标{t_v}。"],
                "ans_sents": [f"{t_e}负责{t_a}，指标为{t_v}。"],
                "lang": "zh",
                "domain": "synth_train_entity_attr",
            }
        )

    # C. Verbatim multi-clause sentence-splitting turns (TRAIN_ENTITIES only)
    for i in range(n_split_turns):
        n_cl = 3 + (i % 2)
        chosen_e = rng.sample(ents, n_cl)
        chosen_s = [states[(i + j) % len(states)] for j in range(n_cl)]
        short_clauses = [f"{chosen_e[j]}状态{chosen_s[j]}" for j in range(n_cl)]
        quoted = "，".join(short_clauses) + "。"
        instr = "对下列文本进行断句，并输出所有的句子。"
        prompt_txt = f"{instr}“{quoted}”"
        records.append(
            {
                "prompt_text": prompt_txt,
                "prompt_beats": [instr] + short_clauses,
                "prompt_roles": [1] + [0] * n_cl,
                "need_think": False,
                "think_beats": [],
                "ans_sents": [f"{c}。" for c in short_clauses],
                "lang": "zh",
                "domain": "synth_train_sent_split",
            }
        )

    rng.shuffle(records)
    return records


def build_unseen_val_multihop_32(
    n_total: int = 32,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build Suite 2 (`N = 32` unseen `VAL_ENTITIES` 2-hop/3-hop chains + canonical `Orion -> Lyra`)."""
    assert len(set(TRAIN_ENTITIES) & set(VAL_ENTITIES)) == 0
    rng = random.Random(int(seed) + 15799)
    val_ents = list(VAL_ENTITIES)
    state_pool = list(dict.fromkeys(list(VAL_STATES) + ["降级", "正常"]))
    edge_verbs = ("连向", "调用", "指向")

    items: List[Dict[str, Any]] = [
        {
            "tag": "multihop_val_00_orion_lyra",
            "lang": "zh",
            "domain": "unseen_multihop",
            "n_hops": 2,
            "prompt": ORION_CANONICAL_PROMPT,
            "gt_text": ORION_CANONICAL_GT,
            "distractor_text": "因此节点Orion最终处于正常状态。",
            "queried_entity": "节点Orion",
            "queried_core": "orion",
            "target_state": "降级",
            "distractor_state": "正常",
            "distractor_entities": ["节点Draco", "缓存Vega"],
            "distractor_cores": ["draco", "vega"],
        }
    ]

    for idx in range(1, max(1, int(n_total))):
        target_chain = idx % 2
        target_state_last = (idx // 2) % 2 == 1
        n_edges = 1 + ((idx // 4) % 2)  # 1 edge + state (2-hop) or 2 edges + state (3-hop)
        nodes = rng.sample(val_ents, 2 * (n_edges + 1))
        st_pair = rng.sample(state_pool, 2)
        chains = [nodes[: n_edges + 1], nodes[n_edges + 1 :]]
        c_states = [st_pair[0], st_pair[1]]

        path = chains[target_chain]
        other_path = chains[1 - target_chain]
        src = path[0]
        t_state = c_states[target_chain]
        o_state = c_states[1 - target_chain]

        facts: List[Tuple[str, int, bool]] = []
        for c_id in (0, 1):
            cn = chains[c_id]
            for h in range(n_edges):
                ve = edge_verbs[(idx + h + c_id) % len(edge_verbs)]
                facts.append((f"{cn[h]}{ve}{cn[h + 1]}", c_id, False))
            facts.append((f"{cn[-1]}状态为{c_states[c_id]}", c_id, True))

        rng.shuffle(facts)
        st_pos = [k for k, f in enumerate(facts) if f[2]]
        if (facts[st_pos[-1]][1] == target_chain) != target_state_last:
            i0, i1 = st_pos[0], st_pos[-1]
            facts[i0], facts[i1] = facts[i1], facts[i0]

        clauses = [
            body + ("。" if k == len(facts) - 1 else "；")
            for k, (body, _, _) in enumerate(facts)
        ]
        q_clause = (
            f"请问{src}最终处于何种状态？"
            if (idx % 2 == 0)
            else f"请追踪{src}目前处于何种状态？"
        )
        prompt = "".join(clauses) + q_clause
        items.append(
            {
                "tag": f"multihop_val_{idx:02d}",
                "lang": "zh",
                "domain": "unseen_multihop",
                "n_hops": n_edges + 1,
                "prompt": prompt,
                "gt_text": f"因此{src}最终处于{t_state}状态。",
                "distractor_text": f"因此{src}最终处于{o_state}状态。",
                "queried_entity": src,
                "queried_core": extract_entity_core_token(src),
                "target_state": t_state,
                "distractor_state": o_state,
                "distractor_entities": list(other_path),
                "distractor_cores": [extract_entity_core_token(x) for x in other_path],
            }
        )

    return items[: int(n_total)]


# ---------------------------------------------------------------------------
# 2. Pre-Encoded Fine-Span + Coarse Grounded Cache (`fine_span_grounded_cache_157.pt`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _encode_grounded_split_157(
    records: Sequence[Dict[str, Any]],
    planner: Phase5V6ReasoningPlanner,
    encoder: Any,
    tokenizer: CharTokenizer,
    device: torch.device,
    max_fine_spans: int = 32,
    max_fine_span_chars: int = 10,
    k_pick: int = 3,
    batch_size: int = 32,
    use_bf16: bool = False,
    split_name: str = "train",
) -> Dict[str, torch.Tensor]:
    """Encode BOTH coarse `v6.3` tensors AND fine-span + greedy oracle tensors in one pass."""
    t0 = time.perf_counter()
    n_total = len(records)
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    d_z = int(planner.d_z)
    use_bil = bool(planner.use_bilingual_chunker)
    max_chunk_tokens = int(planner.max_en_chunk_tokens) if use_bil else 12
    kb_span_tokens = 40 if use_bil else 28
    max_sent_chars = 120 if use_bil else 88
    max_think_beats = min(10, max(1, int(planner.max_think_beats)))
    max_prompt_beats = 16
    max_prompt_micro_beats = 32
    max_sentences = 4
    max_beats_per_sent = 8

    ctx_z_all = torch.zeros((n_total, d_z), dtype=torch.float16)
    pb_z_all = torch.zeros((n_total, max_prompt_beats, d_z), dtype=torch.float16)
    pb_role_all = torch.zeros((n_total, max_prompt_beats), dtype=torch.long)
    pb_mask_all = torch.zeros((n_total, max_prompt_beats), dtype=torch.bool)

    pm_z_all = torch.zeros((n_total, max_prompt_micro_beats, d_z), dtype=torch.float16)
    pm_role_all = torch.zeros((n_total, max_prompt_micro_beats), dtype=torch.long)
    pm_mask_all = torch.zeros((n_total, max_prompt_micro_beats), dtype=torch.bool)

    fs_z_all = torch.zeros((n_total, max_fine_spans, d_z), dtype=torch.float16)
    fs_role_all = torch.zeros((n_total, max_fine_spans), dtype=torch.long)
    fs_mask_all = torch.zeros((n_total, max_fine_spans), dtype=torch.bool)

    need_think_all = torch.zeros((n_total,), dtype=torch.float32)
    th_z_all = torch.zeros((n_total, max_think_beats, d_z), dtype=torch.float16)
    th_val_all = torch.zeros((n_total, max_think_beats), dtype=torch.bool)

    s_z_all = torch.zeros((n_total, max_sentences, d_z), dtype=torch.float16)
    s_val_all = torch.zeros((n_total, max_sentences), dtype=torch.bool)
    b_z_all = torch.zeros((n_total, max_sentences, max_beats_per_sent, d_z), dtype=torch.float16)
    b_val_all = torch.zeros((n_total, max_sentences, max_beats_per_sent), dtype=torch.bool)

    oracle_targets_all = torch.full(
        (n_total, max_sentences, max_beats_per_sent, k_pick), -1, dtype=torch.long
    )
    oracle_glue_all = torch.full(
        (n_total, max_sentences, max_beats_per_sent), 0.5, dtype=torch.float16
    )

    kb_mean_all = torch.zeros((n_total, d_z), dtype=torch.float16)
    kb_has_all = torch.zeros((n_total,), dtype=torch.bool)

    # 1. Precompute fine spans + deduplicated P1 v3 string table across all fine spans in split
    per_turn_fine_spans: List[List[str]] = []
    per_turn_fine_roles: List[List[int]] = []
    uniq_fine_strs: List[str] = []
    fine_str_to_id: Dict[str, int] = {}

    for rec in records:
        f_sp, f_ro = split_prompt_into_fine_spans(
            str(rec["prompt_text"]),
            max_span_chars=max_fine_span_chars,
            max_fine_spans=max_fine_spans,
        )
        per_turn_fine_spans.append(f_sp)
        per_turn_fine_roles.append(f_ro)
        for sp in f_sp:
            if sp not in fine_str_to_id:
                fine_str_to_id[sp] = len(uniq_fine_strs)
                uniq_fine_strs.append(sp)

    encoder.eval()
    if uniq_fine_strs:
        f_seqs = [
            encode_raw_char_ids(s, tokenizer, max_len=32, from_tail=False) or [unk_id]
            for s in uniq_fine_strs
        ]
        f_ids_mat, _ = pack_id_sequences(f_seqs, max_len=32, pad_id=pad_id)
        z_fine_table = (
            _encode_flat_ids_zgod(encoder, f_ids_mat, pad_id, device, use_bf16=use_bf16)
            .detach()
            .cpu()
            .float()
        )
        u_fine_table = planner.whitener.whiten_unit(z_fine_table.to(device)).detach().cpu().float()
    else:
        z_fine_table = torch.zeros((0, d_z), dtype=torch.float32)
        u_fine_table = torch.zeros((0, d_z), dtype=torch.float32)

    for i in range(n_total):
        f_sp = per_turn_fine_spans[i]
        f_ro = per_turn_fine_roles[i]
        m_i = min(len(f_sp), max_fine_spans)
        for j in range(m_i):
            uid = fine_str_to_id[f_sp[j]]
            fs_z_all[i, j] = z_fine_table[uid].half()
            fs_role_all[i, j] = int(f_ro[j])
            fs_mask_all[i, j] = True

    # 2. Encode coarse turns & target beats + compute greedy oracle multi-span targets
    step_bs = max(1, int(batch_size))
    for st in range(0, n_total, step_bs):
        ed = min(st + step_bs, n_total)
        sub_recs = records[st:ed]
        raw_batch = _collate_cot_records_batch(
            recs=sub_recs,
            tokenizer=tokenizer,
            use_bilingual_chunker=use_bil,
            max_prompt_beats=max_prompt_beats,
            max_prompt_micro_beats=max_prompt_micro_beats,
            max_think_beats=max_think_beats,
            max_sentences=max_sentences,
            max_beats_per_sent=max_beats_per_sent,
            kb_span_tokens=kb_span_tokens,
            max_chunk_tokens=max_chunk_tokens,
            max_sent_chars=max_sent_chars,
        )
        enc = encode_reasoning_batch(
            encoder=encoder,
            whitener=planner.whitener,
            batch=raw_batch,
            pad_id=pad_id,
            device=device,
            use_bf16=use_bf16,
        )
        assert_encoded_batch_healthy(enc)

        # Separate `.cpu()` then `.half()` casts (Graveyard #139 MPS safety!)
        ctx_z_all[st:ed] = enc["ctx_z_raw"].detach().cpu().half()

        p_len = int(enc["prompt_beat_z_raw"].size(1))
        pb_z_all[st:ed, :p_len] = enc["prompt_beat_z_raw"].detach().cpu().half()
        pb_role_all[st:ed, :p_len] = enc["prompt_beat_role"].detach().cpu().long()
        pb_mask_all[st:ed, :p_len] = enc["prompt_beat_mask"].detach().cpu().bool()

        pm_len = int(enc["prompt_micro_z_raw"].size(1))
        pm_z_all[st:ed, :pm_len] = enc["prompt_micro_z_raw"].detach().cpu().half()
        pm_role_all[st:ed, :pm_len] = enc["prompt_micro_role"].detach().cpu().long()
        pm_mask_all[st:ed, :pm_len] = enc["prompt_micro_mask"].detach().cpu().bool()

        need_think_all[st:ed] = enc["need_think"].detach().cpu().float()
        th_len = int(enc["think_beat_z_raw"].size(1))
        if th_len > 0:
            th_z_all[st:ed, :th_len] = enc["think_beat_z_raw"].detach().cpu().half()
            th_val_all[st:ed, :th_len] = enc["think_beat_valid"].detach().cpu().bool()

        s_len = int(enc["ans_sent_macro_z_raw"].size(1))
        s_z_all[st:ed, :s_len] = enc["ans_sent_macro_z_raw"].detach().cpu().half()
        s_val_all[st:ed, :s_len] = enc["ans_sent_valid"].detach().cpu().bool()

        b_s = int(enc["ans_beat_z_raw"].size(1))
        b_k = int(enc["ans_beat_z_raw"].size(2))
        b_z_cpu = enc["ans_beat_z_raw"].detach().cpu().float()
        b_z_all[st:ed, :b_s, :b_k] = b_z_cpu.half()
        b_val_all[st:ed, :b_s, :b_k] = enc["ans_beat_valid"].detach().cpu().bool()

        u_b_cpu = (
            planner.whitener.whiten_unit(enc["ans_beat_z_raw"].reshape(-1, d_z))
            .view(ed - st, b_s, b_k, d_z)
            .detach()
            .cpu()
            .float()
        )

        pool: FrozenKnowledgePool = enc["knowledge_pool"]
        v_f = pool.span_valid.detach().cpu().float()
        sz_w = pool.span_z_wht.detach().cpu().float()
        v_sum = v_f.sum(dim=1, keepdim=True)
        kb_mean = (sz_w * v_f.unsqueeze(-1)).sum(dim=1) / v_sum.clamp(min=1.0)
        kb_mean_all[st:ed] = kb_mean.half()
        kb_has_all[st:ed] = v_sum.squeeze(-1) > 0.5

        # Compute exact self-derived greedy oracle multi-span targets per beat
        for loc_i, rec in enumerate(sub_recs):
            g_idx = st + loc_i
            f_sp = per_turn_fine_spans[g_idx]
            f_ro = per_turn_fine_roles[g_idx]
            m_i = len(f_sp)
            if m_i > 0:
                sp_u_turn = torch.stack(
                    [u_fine_table[fine_str_to_id[s]] for s in f_sp], dim=0
                )
            else:
                sp_u_turn = None

            ans_win: List[Tuple[str, List[str]]] = []
            for s_txt in rec["ans_sents"]:
                ans_win.extend(
                    decompose_target_into_macro_and_beats(
                        s_txt,
                        tokenizer,
                        max_sent_chars=max_sent_chars,
                        max_beats_per_sent=max_beats_per_sent,
                        target_chunk_tokens=10,
                        max_chunk_tokens=max_chunk_tokens,
                        use_bilingual_chunker=use_bil,
                    )
                )
            for s_idx, (_m_txt, beat_strs) in enumerate(ans_win[:max_sentences]):
                for k_idx, b_str in enumerate(beat_strs[:max_beats_per_sent]):
                    u_gt_bk = (
                        u_b_cpu[loc_i, s_idx, k_idx]
                        if (s_idx < b_s and k_idx < b_k)
                        else None
                    )
                    ora = compute_greedy_oracle_multispan_targets(
                        fine_spans=f_sp,
                        span_roles=f_ro,
                        target_beat_text=b_str,
                        k_pick=k_pick,
                        null_index=-1,
                        span_u=sp_u_turn,
                        u_gt_beat=u_gt_bk,
                    )
                    oracle_targets_all[g_idx, s_idx, k_idx] = torch.tensor(
                        ora["target_indices"], dtype=torch.long
                    )
                    oracle_glue_all[g_idx, s_idx, k_idx] = float(ora["needs_glue"])

        if ed == n_total or (ed % max(step_bs * 10, 1) == 0):
            print(
                f"[FineSpanCache:{split_name}] {ed}/{n_total} turns encoded "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    return {
        "ctx_z_raw": ctx_z_all,
        "prompt_beat_z_raw": pb_z_all,
        "prompt_beat_role": pb_role_all,
        "prompt_beat_mask": pb_mask_all,
        "prompt_micro_z_raw": pm_z_all,
        "prompt_micro_role": pm_role_all,
        "prompt_micro_mask": pm_mask_all,
        "fine_span_z_raw": fs_z_all,
        "fine_span_role": fs_role_all,
        "fine_span_mask": fs_mask_all,
        "need_think": need_think_all,
        "think_beat_z_raw": th_z_all,
        "think_beat_valid": th_val_all,
        "ans_sent_macro_z_raw": s_z_all,
        "ans_sent_valid": s_val_all,
        "ans_beat_z_raw": b_z_all,
        "ans_beat_valid": b_val_all,
        "oracle_span_targets": oracle_targets_all,
        "oracle_needs_glue": oracle_glue_all,
        "kb_mean_z_wht": kb_mean_all,
        "kb_has_valid": kb_has_all,
    }


def build_or_load_finespan_grounded_cache(
    cache_path: str,
    train_grounded_recs: Sequence[Dict[str, Any]],
    val_grounded_recs: Sequence[Dict[str, Any]],
    planner: Phase5V6ReasoningPlanner,
    encoder: Any,
    tokenizer: CharTokenizer,
    device: torch.device,
    max_fine_spans: int = 32,
    max_fine_span_chars: int = 10,
    k_pick: int = 3,
    batch_size: int = 32,
    use_bf16: bool = False,
    seed: int = 42,
    rebuild: bool = False,
) -> Dict[str, Any]:
    """Load or build `fine_span_grounded_cache_157.pt`."""
    expected_meta = {
        "format": "fine_span_grounded_cache_157_v1",
        "n_train_grounded": len(train_grounded_recs),
        "n_val_grounded": len(val_grounded_recs),
        "d_z": int(planner.d_z),
        "max_fine_spans": int(max_fine_spans),
        "max_fine_span_chars": int(max_fine_span_chars),
        "k_pick": int(k_pick),
        "use_bilingual_chunker": bool(planner.use_bilingual_chunker),
        "seed": int(seed),
    }
    if (not rebuild) and cache_path and os.path.isfile(cache_path):
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        meta = cached.get("meta", {})
        if all(meta.get(k) == v for k, v in expected_meta.items()):
            print(
                f"[FineSpanCache] Loaded valid cache from {cache_path} "
                f"(train={meta['n_train_grounded']}, val_grounded={meta['n_val_grounded']})",
                flush=True,
            )
            return cached
        print(f"[FineSpanCache] Metadata mismatch at {cache_path}; rebuilding...", flush=True)

    train_enc = _encode_grounded_split_157(
        records=train_grounded_recs,
        planner=planner,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        max_fine_spans=max_fine_spans,
        max_fine_span_chars=max_fine_span_chars,
        k_pick=k_pick,
        batch_size=batch_size,
        use_bf16=use_bf16,
        split_name="train_grounded",
    )
    val_enc = _encode_grounded_split_157(
        records=val_grounded_recs,
        planner=planner,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        max_fine_spans=max_fine_spans,
        max_fine_span_chars=max_fine_span_chars,
        k_pick=k_pick,
        batch_size=batch_size,
        use_bf16=use_bf16,
        split_name="val_grounded",
    )
    payload: Dict[str, Any] = {
        "meta": expected_meta,
        "train": train_enc,
        "val_grounded": val_enc,
    }
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        tmp = f"{cache_path}.tmp.{os.getpid()}"
        torch.save(payload, tmp)
        os.replace(tmp, cache_path)
        print(f"[FineSpanCache] Saved cache to {cache_path}", flush=True)
    return payload


def slice_finespan_turn_batch(
    split_tensors: Dict[str, torch.Tensor],
    indices: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Slice an MPS-safe trimmed minibatch supporting BOTH `Arm_Coarse_v63_Control` and `Arm_FineSpan_Comp`."""
    base_batch = slice_encoded_turn_batch(split_tensors, indices, device=device)
    idx_cpu = indices.detach().cpu().long()

    fs_m = split_tensors["fine_span_mask"][idx_cpu].bool()
    fs_len = max(1, int(fs_m.long().sum(dim=1).max().item()))
    s_len = int(base_batch["ans_beat_z_raw"].size(1))
    b_k_len = int(base_batch["ans_beat_z_raw"].size(2))

    # Separate CPU dtype cast before `.to(device)` (Graveyard #139 MPS safety!)
    fs_z = split_tensors["fine_span_z_raw"][idx_cpu, :fs_len].float().to(device)
    fs_r = split_tensors["fine_span_role"][idx_cpu, :fs_len].long().to(device)
    fs_m_dev = fs_m[:, :fs_len].to(device)

    ora_tgt = split_tensors["oracle_span_targets"][idx_cpu, :s_len, :b_k_len].long().to(device)
    ora_glue = split_tensors["oracle_needs_glue"][idx_cpu, :s_len, :b_k_len].float().to(device)

    return {
        **base_batch,
        "fine_span_z_raw": fs_z,
        "fine_span_role": fs_r,
        "fine_span_mask": fs_m_dev,
        "oracle_span_targets": ora_tgt,
        "oracle_needs_glue": ora_glue,
    }


# ---------------------------------------------------------------------------
# 3. Controlled 800-Step Trainers (`Arm_Coarse_v63_Control` vs `Arm_FineSpan_Comp`)
# ---------------------------------------------------------------------------


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    n_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(round(0.10 * float(n_steps))))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(max(1, warmup_steps))
        prog = float(step_idx - warmup_steps) / float(max(1, n_steps - warmup_steps))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def train_coarse_v63_control_arm(
    base_state_dict: Dict[str, torch.Tensor],
    planner_template: Phase5V6ReasoningPlanner,
    train_encoded: Dict[str, torch.Tensor],
    step_batch_indices: torch.Tensor,
    device: torch.device,
    lr_base: float = 5e-5,
    weight_decay: float = 1e-2,
    grad_clip: float = 1.0,
    rollout_horizon: int = 3,
    ckpt_path: str = "",
    retrain: bool = False,
    seed: int = 42,
) -> Tuple[Phase5V6ReasoningPlanner, Dict[str, Any]]:
    """Train `Arm_Coarse_v63_Control` (original `v6.3` coarse-clause + 1-clause pointer) on exact schedule."""
    arm_name = "Arm_Coarse_v63_Control"
    t0 = time.perf_counter()
    planner = copy.deepcopy(planner_template).float().to(device)
    planner.load_state_dict(base_state_dict, strict=True)
    whitener_snap = snapshot_whitener_buffers(planner)

    if (not retrain) and ckpt_path and os.path.isfile(ckpt_path):
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved_info = dict(saved.get("train_info", {}))
        if int(saved_info.get("steps", -1)) == int(step_batch_indices.size(0)):
            planner.load_state_dict(saved["planner_state_dict"], strict=True)
            planner = planner.float().to(device).eval()
            for p in planner.parameters():
                p.requires_grad_(False)
            w_diff = compute_whitener_max_abs_diff(planner, whitener_snap)
            if w_diff != 0.0:
                raise RuntimeError(f"Whitener drifted in cached {arm_name}: {w_diff}")
            saved_info["reused_checkpoint"] = True
            print(f"[Train:{arm_name}] Reused valid checkpoint from {ckpt_path}", flush=True)
            return planner, saved_info

    for p in planner.parameters():
        p.requires_grad_(True)
    for p in planner.whitener.parameters():
        p.requires_grad_(False)

    trainable = [p for p in planner.parameters() if p.requires_grad]
    n_trainable = sum(int(p.numel()) for p in trainable)
    n_steps = int(step_batch_indices.size(0))

    optimizer = torch.optim.AdamW(
        trainable, lr=float(lr_base), weight_decay=float(weight_decay)
    )
    scheduler = _make_warmup_cosine_scheduler(optimizer, n_steps)

    set_seed(int(seed) + 15710)
    planner.train()
    loss_hist: List[float] = []
    grad_hist: List[float] = []
    log_every = max(1, n_steps // 8)

    for step_i in range(n_steps):
        batch = slice_finespan_turn_batch(train_encoded, step_batch_indices[step_i], device=device)
        optimizer.zero_grad(set_to_none=True)
        loss, m_step = compute_v63_self_rollout_loss(
            planner=planner,
            batch=batch,
            mode="rollout_3beat",
            rollout_horizon=int(rollout_horizon),
            return_rollout_trace=False,
        )
        if not bool(torch.isfinite(loss).all().item()):
            raise RuntimeError(f"Non-finite loss in {arm_name} at step {step_i}: {loss.item()}")
        loss.backward()
        gnorm = float(
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=float(grad_clip)).item()
        )
        if not math.isfinite(gnorm):
            raise RuntimeError(f"Non-finite grad norm in {arm_name} at step {step_i}: {gnorm}")
        optimizer.step()
        scheduler.step()

        loss_hist.append(float(m_step["loss_total"]))
        grad_hist.append(gnorm)
        if step_i == 0 or (step_i + 1) == n_steps or ((step_i + 1) % log_every == 0):
            tw = min(25, len(loss_hist))
            print(
                f"[Train:{arm_name}] step {step_i + 1}/{n_steps} "
                f"loss={_safe_mean(loss_hist[-tw:]):.3f} "
                f"gnorm={_safe_mean(grad_hist[-tw:]):.3f} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    planner.eval()
    for p in planner.parameters():
        p.requires_grad_(False)

    whitener_diff = compute_whitener_max_abs_diff(planner, whitener_snap)
    if whitener_diff != 0.0:
        raise RuntimeError(f"Whitener drifted during {arm_name}: {whitener_diff}")

    weights_diff = compute_weights_max_abs_diff(
        planner, {f"p:{k}": v for k, v in base_state_dict.items()}
    )
    hw = min(20, len(loss_hist))
    tw = min(50, len(loss_hist))
    info: Dict[str, Any] = {
        "arm": arm_name,
        "reused_checkpoint": False,
        "ckpt_path": ckpt_path,
        "n_trainable_params": int(n_trainable),
        "steps": int(n_steps),
        "batch_size": int(step_batch_indices.size(1)),
        "lr_base": float(lr_base),
        "loss_init": _safe_mean(loss_hist[:hw]),
        "loss_final": _safe_mean(loss_hist[-tw:]),
        "grad_norm_mean": _safe_mean(grad_hist),
        "weights_max_abs_diff": float(weights_diff),
        "whitener_max_abs_diff": float(whitener_diff),
        "elapsed_s": float(time.perf_counter() - t0),
    }
    if ckpt_path:
        os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
        sd_cpu = {k: v.detach().cpu().clone() for k, v in planner.state_dict().items()}
        tmp = f"{ckpt_path}.tmp.{os.getpid()}"
        torch.save({"planner_state_dict": sd_cpu, "train_info": info}, tmp)
        os.replace(tmp, ckpt_path)
        print(f"[Train:{arm_name}] Saved checkpoint to {ckpt_path}", flush=True)
    return planner, info


def train_finespan_compositional_arm(
    base_state_dict: Dict[str, torch.Tensor],
    planner_template: Phase5V6ReasoningPlanner,
    train_encoded: Dict[str, torch.Tensor],
    step_batch_indices: torch.Tensor,
    device: torch.device,
    lr_base: float = 5e-5,
    lr_adapter: float = 4e-4,
    weight_decay: float = 1e-2,
    grad_clip: float = 1.0,
    rollout_horizon: int = 3,
    max_fine_spans: int = 32,
    max_fine_span_chars: int = 10,
    k_pick: int = 3,
    reader_sweeps: int = 3,
    ckpt_path: str = "",
    retrain: bool = False,
    seed: int = 42,
) -> Tuple[FineSpanCompositionalPlannerV1, Dict[str, Any]]:
    """Train `Arm_FineSpan_Comp` (`FineSpanCompositionalPlannerV1`) on the exact same schedule."""
    arm_name = "Arm_FineSpan_Comp"
    t0 = time.perf_counter()
    base_pl = copy.deepcopy(planner_template).float().to(device)
    base_pl.load_state_dict(base_state_dict, strict=True)
    whitener_snap = snapshot_whitener_buffers(base_pl)

    set_seed(int(seed) + 15720)
    comp_heads = min(4, int(base_pl.deltanet_heads))
    model = FineSpanCompositionalPlannerV1(
        base_planner=base_pl,
        reader_layers=2,
        reader_sweeps=int(reader_sweeps),
        k_pick=int(k_pick),
        comp_heads=comp_heads,
        max_fine_spans=int(max_fine_spans),
        max_fine_span_chars=int(max_fine_span_chars),
    ).float().to(device)

    if (not retrain) and ckpt_path and os.path.isfile(ckpt_path):
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved_info = dict(saved.get("train_info", {}))
        if int(saved_info.get("steps", -1)) == int(step_batch_indices.size(0)):
            model.load_state_dict(saved["model_state_dict"], strict=True)
            model = model.float().to(device).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            w_diff = compute_whitener_max_abs_diff(model.base_planner, whitener_snap)
            if w_diff != 0.0:
                raise RuntimeError(f"Whitener drifted in cached {arm_name}: {w_diff}")
            saved_info["reused_checkpoint"] = True
            print(f"[Train:{arm_name}] Reused valid checkpoint from {ckpt_path}", flush=True)
            return model, saved_info

    for p in model.parameters():
        p.requires_grad_(True)
    for p in model.base_planner.whitener.parameters():
        p.requires_grad_(False)

    base_params = model.base_trainable_parameters()
    adapter_params = model.adapter_parameters()
    all_trainable = base_params + adapter_params
    n_Steps = int(step_batch_indices.size(0))

    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": float(lr_base)},
            {"params": adapter_params, "lr": float(lr_adapter)},
        ],
        weight_decay=float(weight_decay),
    )
    scheduler = _make_warmup_cosine_scheduler(optimizer, n_Steps)

    set_seed(int(seed) + 15710)
    model.train()
    loss_hist: List[float] = []
    cos_hist: List[float] = []
    ora_hist: List[float] = []
    grad_hist: List[float] = []
    log_every = max(1, n_Steps // 8)

    for step_i in range(n_Steps):
        batch = slice_finespan_turn_batch(train_encoded, step_batch_indices[step_i], device=device)
        optimizer.zero_grad(set_to_none=True)
        loss, m_step = model.compute_compositional_loss(
            batch=batch, rollout_horizon=int(rollout_horizon)
        )
        if not bool(torch.isfinite(loss).all().item()):
            raise RuntimeError(f"Non-finite loss in {arm_name} at step {step_i}: {loss.item()}")
        loss.backward()
        gnorm = float(
            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=float(grad_clip)).item()
        )
        if not math.isfinite(gnorm):
            raise RuntimeError(f"Non-finite grad norm in {arm_name} at step {step_i}: {gnorm}")
        optimizer.step()
        scheduler.step()

        loss_hist.append(float(m_step["loss_total"]))
        cos_hist.append(float(m_step["loss_comp_cos"]))
        ora_hist.append(float(m_step["loss_oracle_align"]))
        grad_hist.append(gnorm)
        if step_i == 0 or (step_i + 1) == n_Steps or ((step_i + 1) % log_every == 0):
            tw = min(25, len(loss_hist))
            print(
                f"[Train:{arm_name}] step {step_i + 1}/{n_Steps} "
                f"loss={_safe_mean(loss_hist[-tw:]):.3f} "
                f"comp_cos={_safe_mean(cos_hist[-tw:]):.3f} "
                f"oracle_ce={_safe_mean(ora_hist[-tw:]):.3f} "
                f"gnorm={_safe_mean(grad_hist[-tw:]):.3f} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    whitener_diff = compute_whitener_max_abs_diff(model.base_planner, whitener_snap)
    if whitener_diff != 0.0:
        raise RuntimeError(f"Whitener drifted during {arm_name}: {whitener_diff}")

    base_weights_diff = compute_weights_max_abs_diff(
        model.base_planner, {f"p:{k}": v for k, v in base_state_dict.items()}
    )
    hw = min(20, len(loss_hist))
    tw = min(50, len(loss_hist))
    info: Dict[str, Any] = {
        "arm": arm_name,
        "reused_checkpoint": False,
        "ckpt_path": ckpt_path,
        "n_base_trainable_params": sum(int(p.numel()) for p in base_params),
        "n_adapter_trainable_params": sum(int(p.numel()) for p in adapter_params),
        "n_trainable_params": sum(int(p.numel()) for p in all_trainable),
        "steps": int(n_Steps),
        "batch_size": int(step_batch_indices.size(1)),
        "lr_base": float(lr_base),
        "lr_adapter": float(lr_adapter),
        "loss_init": _safe_mean(loss_hist[:hw]),
        "loss_final": _safe_mean(loss_hist[-tw:]),
        "comp_cos_loss_final": _safe_mean(cos_hist[-tw:]),
        "oracle_ce_final": _safe_mean(ora_hist[-tw:]),
        "grad_norm_mean": _safe_mean(grad_hist),
        "weights_max_abs_diff": float(base_weights_diff),
        "whitener_max_abs_diff": float(whitener_diff),
        "elapsed_s": float(time.perf_counter() - t0),
    }
    if ckpt_path:
        os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
        sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        tmp = f"{ckpt_path}.tmp.{os.getpid()}"
        torch.save({"model_state_dict": sd_cpu, "train_info": info}, tmp)
        os.replace(tmp, ckpt_path)
        print(f"[Train:{arm_name}] Saved checkpoint to {ckpt_path}", flush=True)
    return model, info


# ---------------------------------------------------------------------------
# 4. Evaluation Helpers: Batched FineSpan Rollout, T2 Decode & Text Scorers
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_batched_finespan_closed_loop_rollout(
    model: FineSpanCompositionalPlannerV1,
    val_encoded: Dict[str, torch.Tensor],
    val_recs: Sequence[Dict[str, Any]],
    thresholds: Dict[str, float],
    device: torch.device,
    snap_to_bank: bool = True,
    snap_bank_macro: Optional[ManifoldSnapBank] = None,
    snap_bank_micro: Optional[ManifoldSnapBank] = None,
    bank_texts_macro: Optional[Sequence[str]] = None,
    bank_texts_micro: Optional[Sequence[str]] = None,
    batch_size: int = 32,
    max_think_beats: int = 4,
    max_ans_sentences: int = 4,
    max_ans_beats_per_sent: int = 8,
    max_ans_total_beats: int = 12,
    flow_steps: int = 8,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Fast batched closed-loop rollout for `FineSpanCompositionalPlannerV1` (Latent & 1-NN Snap)."""
    model.eval()
    bp = model.base_planner
    n_total = len(val_recs)
    d_z = int(model.d_z)
    d_model = int(model.d_model)
    step_bs = max(1, int(batch_size))
    rows: List[Dict[str, Any]] = []

    for st in range(0, n_total, step_bs):
        ed = min(st + step_bs, n_total)
        bsz = ed - st
        b_seed = int(seed) + st
        set_seed(b_seed)
        rb_gen = torch.Generator(device=device) if device.type in ("cpu", "cuda") else None
        if rb_gen is not None:
            rb_gen.manual_seed(b_seed)

        batch = slice_finespan_turn_batch(
            val_encoded, torch.arange(st, ed, dtype=torch.long), device=device
        )
        pf = model.prefill_fine_spans(
            fine_span_z_raw=batch["fine_span_z_raw"],
            fine_span_role=batch["fine_span_role"],
            fine_span_mask=batch["fine_span_mask"],
            ctx_z_raw=batch["ctx_z_raw"],
        )
        h_ctx = pf["h_ctx"]
        u_ctx = pf["u_ctx"]
        h_prefill = pf["h_prefill"]
        r_prefill = pf["r_prefill"]
        span_z_raw = pf["span_z_raw"]
        span_u = pf["span_u"]
        span_role = pf["span_role"]
        span_mask = pf["span_mask"]
        h_span = pf["h_span"]
        h_bi_ctx = pf["h_bi_ctx"]
        span_rel_feats = pf["span_rel_feats"]
        u_query_anchor = pf["u_query_anchor"]
        micro_states = pf["micro_states"]
        m_f = int(span_u.size(1))

        zeros_u = torch.zeros((bsz, d_z), device=device, dtype=torch.float32)
        zeros_h = torch.zeros((bsz, d_model), device=device, dtype=torch.float32)
        tabu_macro: List[Set[int]] = [set() for _ in range(bsz)]
        tabu_micro: List[Set[int]] = [set() for _ in range(bsz)]

        p_nt = torch.sigmoid(bp.predict_need_think_logit(h_prefill, r_prefill, u_ctx)).reshape(bsz)
        think_active = (p_nt >= float(thresholds["need_think_threshold"])) & (
            int(max_think_beats) > 0
        )
        r_prev_prompt = r_prefill.clone()
        u_prev_think = zeros_u.clone()
        u_last_think = zeros_u.clone()
        actual_think_beats = torch.zeros((bsz,), device=device, dtype=torch.long)

        for t_th in range(int(max_think_beats)):
            if not bool(think_active.any().item()):
                break
            act_t = think_active.clone()
            h_mic_t, mic_cond_t, r_p_t, next_mic = model._step_micro_fine(
                phase_id=0,
                h_ctx=h_ctx,
                h_macro=zeros_h,
                u_macro=zeros_u,
                u_prev_beat=u_prev_think,
                beat_idx=torch.full((bsz,), t_th, device=device, dtype=torch.long),
                micro_states=micro_states,
                span_u=span_u,
                span_role=span_role,
                span_mask=span_mask,
                h_span=h_span,
                r_prev_prompt=r_prev_prompt,
            )
            micro_states = bp._masked_state_select(act_t, next_mic, micro_states)
            r_prev_prompt = torch.where(act_t.unsqueeze(-1), r_p_t, r_prev_prompt)

            th_out = bp.micro_flow_head.sample(
                mic_cond_t,
                model.whitener,
                u_prev=(u_prev_think if t_th > 0 else None),
                u_macro=None,
                steps=int(flow_steps),
                deterministic=False,
                generator=rb_gen,
            )
            u_th_raw = th_out["u_pred"]
            if snap_to_bank and snap_bank_micro is not None:
                u_fb_th, _ = _batched_query_1nn_tabu_cpu(
                    snap_bank_micro, u_th_raw, act_t, tabu_micro
                )
            else:
                u_fb_th = u_th_raw

            actual_think_beats = actual_think_beats + act_t.long()
            th_stop = torch.sigmoid(
                bp.predict_think_stop_logit(h_mic_t, r_p_t, u_fb_th, u_ctx, u_prev_think, t_th)
            ).reshape(bsz)
            u_prev_think = torch.where(act_t.unsqueeze(-1), u_fb_th, u_prev_think)
            u_last_think = torch.where(act_t.unsqueeze(-1), u_fb_th, u_last_think)
            think_active = act_t & (th_stop < float(thresholds["think_stop_threshold"]))

        macro_states = bp.macro_stream.init_state(bsz, device)
        u_prev_macro = zeros_u.clone()
        u_last_micro = u_last_think.clone()
        u_prev_ans = zeros_u.clone()
        span_usage_accum = torch.zeros((bsz, m_f), device=device, dtype=torch.float32)
        h_prev_pick = zeros_h.clone()
        u_prev_pick = zeros_u.clone()
        total_ans_beats = torch.zeros((bsz,), device=device, dtype=torch.long)
        turn_alive = torch.ones((bsz,), device=device, dtype=torch.bool)
        turn_stopped_flags = torch.zeros((bsz,), device=device, dtype=torch.bool)

        soft_deflator = (
            SoftTurnSpokenSubspaceDeflatorV6(bsz, d_z, r_max=16, device=device)
            if bp.use_soft_gs
            else None
        )

        ans_texts_b: List[List[str]] = [[] for _ in range(bsz)]
        ans_u_trace_b: List[List[torch.Tensor]] = [[] for _ in range(bsz)]
        ans_bank_ids_b: List[List[int]] = [[] for _ in range(bsz)]
        macro_texts_b: List[List[str]] = [[] for _ in range(bsz)]
        macro_bank_ids_b: List[List[int]] = [[] for _ in range(bsz)]

        beat1_macro_raw_u = zeros_u.detach().cpu().clone()
        beat1_micro_raw_u = zeros_u.detach().cpu().clone()
        global_b_step = 0

        for s in range(int(max_ans_sentences)):
            sent_act = turn_alive & (total_ans_beats < int(max_ans_total_beats))
            if not bool(sent_act.any().item()):
                break
            r_mac_ctx = r_prev_prompt if bp.uses_r_prev_feedback else r_prefill
            h_mac_s, mc_s, next_mac = bp.step_macro(
                h_ctx, r_mac_ctx, u_prev_macro, u_last_micro, s, macro_states
            )
            macro_states = bp._masked_state_select(sent_act, next_mac, macro_states)
            m_out = bp.macro_flow_head.sample(
                mc_s,
                model.whitener,
                u_prev=(u_prev_macro if s > 0 else None),
                u_macro=u_ctx,
                steps=int(flow_steps),
                deterministic=False,
                generator=rb_gen,
            )
            u_m_pred = m_out["u_pred"]
            if soft_deflator is not None and s >= 1:
                u_m_pred, _ = soft_deflator.soft_deflate(
                    u_m_pred, alpha=bp.current_soft_gs_alpha()
                )
            if s == 0:
                beat1_macro_raw_u = F.normalize(
                    u_m_pred.detach().cpu().float(), p=2, dim=-1, eps=1e-6
                )

            if snap_to_bank and snap_bank_macro is not None and bank_texts_macro is not None:
                u_mac_cur, mac_ids = _batched_query_1nn_tabu_cpu(
                    snap_bank_macro, u_m_pred, sent_act, tabu_macro
                )
                for b_i in range(bsz):
                    if mac_ids[b_i] >= 0:
                        macro_bank_ids_b[b_i].append(mac_ids[b_i])
                        macro_texts_b[b_i].append(str(bank_texts_macro[mac_ids[b_i]]).strip())
            else:
                u_mac_cur = u_m_pred

            ts_prob = torch.sigmoid(
                bp.predict_turn_stop_logit(h_mac_s, u_mac_cur, u_ctx, u_prev_macro, s)
            ).reshape(bsz)
            u_cum_sum = zeros_u.clone()
            beat_alive = sent_act.clone()

            for k in range(int(max_ans_beats_per_sent)):
                act_k = beat_alive & (total_ans_beats < int(max_ans_total_beats))
                if not bool(act_k.any().item()):
                    break
                b_idx_t = torch.full(
                    (bsz,),
                    min(k, int(bp.max_beats_per_sent) - 1),
                    device=device,
                    dtype=torch.long,
                )
                h_mic_k, mic_cond_k, r_fine_k, next_mic = model._step_micro_fine(
                    phase_id=1,
                    h_ctx=h_ctx,
                    h_macro=h_mac_s,
                    u_macro=u_mac_cur,
                    u_prev_beat=u_prev_ans,
                    beat_idx=b_idx_t,
                    micro_states=micro_states,
                    span_u=span_u,
                    span_role=span_role,
                    span_mask=span_mask,
                    h_span=h_span,
                    r_prev_prompt=r_prev_prompt,
                )
                micro_states = bp._masked_state_select(act_k, next_mic, micro_states)
                r_prev_prompt = torch.where(act_k.unsqueeze(-1), r_fine_k, r_prev_prompt)

                has_any_prev = (s > 0) or (k > 0)
                b_out = bp.micro_flow_head.sample(
                    mic_cond_k,
                    model.whitener,
                    u_prev=(u_prev_ans if has_any_prev else None),
                    u_macro=u_mac_cur,
                    steps=int(flow_steps),
                    deterministic=False,
                    generator=rb_gen,
                )
                comp_out = model.comp_head(
                    h_micro=h_mic_k,
                    h_macro=h_mac_s,
                    r_prompt=r_fine_k,
                    beat_idx=global_b_step,
                    u_gen_base=b_out["u_pred"],
                    h_span=h_span,
                    span_u=span_u,
                    span_role=span_role,
                    span_mask=span_mask,
                    span_usage_accum=span_usage_accum,
                    whitener=model.whitener,
                    h_bi_ctx=h_bi_ctx,
                    h_prev_pick=h_prev_pick,
                    u_query_anchor=u_query_anchor,
                    u_prev_pick=u_prev_pick,
                    span_rel_feats=span_rel_feats,
                    span_z_raw=span_z_raw,
                )
                u_comp_pred = comp_out["u_comp_unit"]
                if s == 0 and k == 0:
                    beat1_micro_raw_u = F.normalize(
                        u_comp_pred.detach().cpu().float(), p=2, dim=-1, eps=1e-6
                    )

                if snap_to_bank and snap_bank_micro is not None and bank_texts_micro is not None:
                    u_fb, mic_ids = _batched_query_1nn_tabu_cpu(
                        snap_bank_micro, u_comp_pred, act_k, tabu_micro
                    )
                else:
                    u_fb = u_comp_pred
                    mic_ids = [-1] * bsz

                u_fb_cpu = F.normalize(u_fb.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
                act_k_list = act_k.detach().cpu().tolist()
                for b_i in range(bsz):
                    if act_k_list[b_i]:
                        ans_u_trace_b[b_i].append(u_fb_cpu[b_i])
                        if mic_ids[b_i] >= 0 and bank_texts_micro is not None:
                            ans_bank_ids_b[b_i].append(mic_ids[b_i])
                            ans_texts_b[b_i].append(str(bank_texts_micro[mic_ids[b_i]]).strip())

                span_usage_accum = torch.where(
                    act_k.unsqueeze(-1),
                    span_usage_accum + comp_out["beat_span_usage"],
                    span_usage_accum,
                )
                h_prev_pick = torch.where(
                    act_k.unsqueeze(-1), comp_out["h_beat_pick"], h_prev_pick
                )
                u_prev_pick = torch.where(
                    act_k.unsqueeze(-1), comp_out["u_beat_pick"], u_prev_pick
                )

                u_prev_cum = u_cum_sum
                u_cum_sum = torch.where(act_k.unsqueeze(-1), u_cum_sum + u_fb, u_cum_sum)
                fuel = bp.compute_fuel_gauge_features(
                    u_curr=u_fb,
                    u_cum_sum=u_cum_sum,
                    u_prev_cum_sum=u_prev_cum,
                    u_macro=u_mac_cur,
                    u_prev=u_prev_ans,
                    beat_idx=torch.full((bsz,), k, device=device, dtype=torch.long),
                )
                bs_prob = torch.sigmoid(bp.predict_beat_stop_logit(h_mic_k, fuel)).reshape(bsz)
                u_prev_ans = torch.where(act_k.unsqueeze(-1), u_fb, u_prev_ans)
                u_last_micro = torch.where(act_k.unsqueeze(-1), u_fb, u_last_micro)
                total_ans_beats = total_ans_beats + act_k.long()
                global_b_step += 1

                b_stop = (bs_prob >= float(thresholds["beat_stop_threshold"])) | (
                    (k + 1) >= int(max_ans_beats_per_sent)
                )
                beat_alive = act_k & (~b_stop) & (total_ans_beats < int(max_ans_total_beats))

            if soft_deflator is not None:
                has_cum = u_cum_sum.norm(p=2, dim=-1, keepdim=True) > 1e-4
                u_push = torch.where(
                    has_cum, F.normalize(u_cum_sum, p=2, dim=-1, eps=1e-6), u_mac_cur
                )
                soft_deflator.push(u_push, active_mask=sent_act)

            s_stop = (ts_prob >= float(thresholds["turn_stop_threshold"])) | (
                (s + 1) >= int(max_ans_sentences)
            )
            turn_stopped_flags = turn_stopped_flags | (sent_act & s_stop)
            u_prev_macro = torch.where(sent_act.unsqueeze(-1), u_mac_cur, u_prev_macro)
            turn_alive = sent_act & (~s_stop) & (total_ans_beats < int(max_ans_total_beats))

        u_ctx_cpu = F.normalize(u_ctx.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
        for b_i in range(bsz):
            rec = val_recs[st + b_i]
            lang = str(rec.get("lang", "en"))
            sep = "" if lang == "zh" else " "
            full_txt = sep.join(t for t in ans_texts_b[b_i] if t).strip() if snap_to_bank else ""
            rows.append(
                {
                    "tag": f"val_grd_{st + b_i:03d}",
                    "lang": lang,
                    "domain": str(rec.get("domain", "general")),
                    "prompt": str(rec["prompt_text"]),
                    "gt_text": " ".join(rec["ans_sents"]).strip(),
                    "answer_text": full_txt,
                    "ans_beats": ans_texts_b[b_i],
                    "macro_texts": macro_texts_b[b_i],
                    "ans_u_trace": ans_u_trace_b[b_i],
                    "ans_bank_ids": ans_bank_ids_b[b_i],
                    "macro_bank_ids": macro_bank_ids_b[b_i],
                    "ans_is_ptr": [False for _ in ans_u_trace_b[b_i]],
                    "u_ctx": u_ctx_cpu[b_i],
                    "beat1_macro_raw_u": beat1_macro_raw_u[b_i],
                    "beat1_micro_raw_u": beat1_micro_raw_u[b_i],
                    "actual_think_beats": int(actual_think_beats[b_i].item()),
                    "n_ans_beats": len(ans_u_trace_b[b_i]),
                    "turn_stopped": bool(turn_stopped_flags[b_i].item()),
                }
            )
    return rows


@torch.no_grad()
def decode_items_with_t2_batched(
    arm_name: str,
    model_or_planner: Any,
    items: Sequence[Dict[str, Any]],
    left_bundle_t2: Dict[str, Any],
    encoder: Any,
    tokenizer: CharTokenizer,
    thresholds: Dict[str, float],
    batch_size: int = 16,
    k_simplex_candidates: int = 2,
    num_rounds: int = 4,
    ode_steps_per_round: int = 6,
    flow_steps: int = 8,
    max_think_beats: int = 4,
    max_ans_sentences: int = 3,
    max_ans_beats_per_sent: int = 4,
    max_ans_total_beats: int = 8,
    max_canvas_len: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Decode `items` directly to real Chinese/English text via frozen `#098` + `T2_OracleGT_B1`."""
    n_items = len(items)
    step_bs = max(1, int(batch_size))
    results: List[Dict[str, Any]] = []
    is_finespan = isinstance(model_or_planner, FineSpanCompositionalPlannerV1)
    lb_cfg = left_bundle_t2.get("config", {})
    eff_max_canvas = (
        min(20, max(6, int(lb_cfg.get("max_canvas_len", 16))))
        if max_canvas_len is None
        else min(20, max(6, int(max_canvas_len)))
    )
    eff_margin = int(lb_cfg.get("canvas_margin", 4))

    for st in range(0, n_items, step_bs):
        ed = min(st + step_bs, n_items)
        sub_items = items[st:ed]
        prompts = [str(it["prompt"]) for it in sub_items]

        if is_finespan:
            roll = model_or_planner.rollout_closed_loop_t2(
                prompt_texts=prompts,
                left_brain_bundle=left_bundle_t2,
                encoder=encoder,
                tokenizer=tokenizer,
                thresholds=thresholds,
                max_think_beats=int(max_think_beats),
                max_ans_sentences=int(max_ans_sentences),
                max_ans_beats_per_sent=int(max_ans_beats_per_sent),
                max_ans_total_beats=int(max_ans_total_beats),
                k_simplex_candidates=max(1, int(k_simplex_candidates)),
                num_rounds=max(1, int(num_rounds)),
                ode_steps_per_round=max(1, int(ode_steps_per_round)),
                flow_steps=int(flow_steps),
                max_ctx_len=96,
                max_active_len=96,
                max_canvas_len=eff_max_canvas,
                canvas_margin=eff_margin,
                seed=int(seed) + 15700 + st,
            )
            for loc_i, it in enumerate(sub_items):
                txt = str(roll["natural_texts"][loc_i])
                beats = list(roll["spoken_natural_beats"][loc_i])
                rt_vals = list(roll["rt_cos_trace"][loc_i])
                results.append(
                    {
                        "arm": arm_name,
                        "tag": str(it["tag"]),
                        "prompt": str(it["prompt"]),
                        "gt_text": str(it["gt_text"]),
                        "answer_text": txt,
                        "spoken_beats": beats,
                        "n_beats": len(beats),
                        "mean_rt_cos": _safe_mean(rt_vals),
                        "non_stutter": float(non_stutter_rate(txt)),
                        "distinct_bigram_ratio": float(_distinct_char_bigram_ratio(txt)),
                        "ans_u_trace": list(roll["ans_u_trace"][loc_i]),
                        "brick_traces": list(roll["brick_traces"][loc_i]),
                        "fine_spans": list(roll["fine_spans_per_prompt"][loc_i]),
                    }
                )
        else:
            pl: Phase5V6ReasoningPlanner = model_or_planner
            roll = pl.rollout_reasoning_closed_loop(
                prompt_texts=prompts,
                left_brain_bundle=left_bundle_t2,
                encoder=encoder,
                tokenizer=tokenizer,
                force_zero_think=False,
                need_think_threshold=float(thresholds["need_think_threshold"]),
                think_stop_threshold=float(thresholds["think_stop_threshold"]),
                max_think_beats=int(max_think_beats),
                max_ans_sentences=int(max_ans_sentences),
                max_ans_beats_per_sent=int(max_ans_beats_per_sent),
                max_ans_total_beats=int(max_ans_total_beats),
                beat_stop_threshold=float(thresholds["beat_stop_threshold"]),
                turn_stop_threshold=float(thresholds["turn_stop_threshold"]),
                feedback_mode="latent_direct",
                decode_think_beats=False,
                k_simplex_candidates=max(1, int(k_simplex_candidates)),
                num_rounds=max(1, int(num_rounds)),
                ode_steps_per_round=max(1, int(ode_steps_per_round)),
                flow_steps=int(flow_steps),
                max_ctx_len=96,
                max_active_len=192,
                max_canvas_len=eff_max_canvas,
                canvas_margin=eff_margin,
                deterministic_right_brain=False,
                seed=int(seed) + 15700 + st,
                coarse_proj_k=None,
            )
            for loc_i, it in enumerate(sub_items):
                txt = str(roll["natural_texts"][loc_i])
                beats = list(roll["spoken_natural_beats"][loc_i])
                rt_vals = [
                    float(tr["rt_cos"][loc_i].item())
                    for tr in roll["beat_traces"]
                    if bool(tr["active_mask"][loc_i].item())
                ] or [float(tr["rt_cos"][loc_i].item()) for tr in roll["beat_traces"]]
                results.append(
                    {
                        "arm": arm_name,
                        "tag": str(it["tag"]),
                        "prompt": str(it["prompt"]),
                        "gt_text": str(it["gt_text"]),
                        "answer_text": txt,
                        "spoken_beats": beats,
                        "n_beats": len(beats),
                        "mean_rt_cos": _safe_mean(rt_vals),
                        "non_stutter": float(non_stutter_rate(txt)),
                        "distinct_bigram_ratio": float(_distinct_char_bigram_ratio(txt)),
                        "ans_u_trace": list(roll["ans_u_trace"][loc_i]),
                        "brick_traces": [],
                        "fine_spans": [],
                    }
                )

    return results


def is_whole_prompt_echo(prompt_text: str, gen_text: str) -> bool:
    """Detect whole-prompt parroting (`>= 85%` character multiset copy AND length `>= 80%` of prompt)."""
    p_clean = _PUNCT_WS_STRIP_RE.sub("", (prompt_text or "").lower())
    g_clean = _PUNCT_WS_STRIP_RE.sub("", (gen_text or "").lower())
    if len(p_clean) < 6 or not g_clean:
        return False
    p_cnt = Counter(p_clean)
    g_cnt = Counter(g_clean)
    char_rec = float(sum((p_cnt & g_cnt).values())) / float(len(p_clean))
    len_ratio = float(len(g_clean)) / float(len(p_clean))
    return bool(char_rec >= 0.85 and len_ratio >= 0.80)


@torch.no_grad()
def evaluate_t2_grounded_text_rows(
    rows: Sequence[Dict[str, Any]],
    val_global_indices: Sequence[int],
    classifications_400: Sequence[Dict[str, Any]],
    encoder_cpu: Any,
    tokenizer: CharTokenizer,
    u_ref_raw_400: torch.Tensor,
    pool64_indices_400: torch.Tensor,
    extra_raw_distractors: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Score actual `T2_OracleGT_B1` generated text on held-out `Val Bucket_Grounded` turns."""
    n = len(rows)
    if n == 0:
        return {
            "summary": {
                "n_turns": 0,
                "pool64_sem_r1_text": 0.0,
                "gen_gt_cos_text": 0.0,
                "grounded_ent_rec_text": 0.0,
                "non_echo_grounded_ent_rec_text": 0.0,
                "prompt_num_rec_text": 0.0,
                "derived_num_rec_text": 0.0,
                "whole_prompt_echo_rate_text": 0.0,
                "non_stutter_text": 0.0,
                "mean_rt_cos": 0.0,
            },
            "per_turn": {},
        }

    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    pred_texts = [str(r["answer_text"]) for r in rows]
    uniq_texts = list(dict.fromkeys(pred_texts))
    t2id = {t: idx for idx, t in enumerate(uniq_texts)}
    seqs = [
        encode_raw_char_ids(t, tokenizer, max_len=240, from_tail=False) or [unk_id]
        for t in uniq_texts
    ]
    ids_mat, _ = pack_id_sequences(seqs, max_len=240, pad_id=pad_id)
    z_uniq = _encode_flat_ids_zgod(
        encoder_cpu, ids_mat, pad_id, torch.device("cpu"), use_bf16=False
    )
    u_uniq = F.normalize(z_uniq.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_gen = u_uniq[torch.tensor([t2id[t] for t in pred_texts], dtype=torch.long)]

    idx_global = torch.tensor(list(val_global_indices), dtype=torch.long)
    u_ref_all = F.normalize(u_ref_raw_400.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    bank = (
        torch.cat(
            [
                u_ref_all,
                F.normalize(extra_raw_distractors.detach().cpu().float(), p=2, dim=-1, eps=1e-6),
            ],
            dim=0,
        )
        if (extra_raw_distractors is not None and extra_raw_distractors.numel() > 0)
        else u_ref_all
    )
    sub_pool = pool64_indices_400[idx_global]  # (N, 64) where col 0 == true GT
    cands = bank[sub_pool]  # (N, 64, D)
    sims = torch.bmm(cands, u_gen.unsqueeze(-1)).squeeze(-1)
    pool64_r1 = (sims.argmax(dim=-1) == 0).float()
    gen_gt_cos = (u_gen * u_ref_all[idx_global]).sum(dim=-1)

    grd_hits = torch.zeros((n,), dtype=torch.float32)
    grd_tot = torch.zeros((n,), dtype=torch.float32)
    neg_hits = torch.zeros((n,), dtype=torch.float32)
    neg_tot = torch.zeros((n,), dtype=torch.float32)
    pnum_hits = torch.zeros((n,), dtype=torch.float32)
    pnum_tot = torch.zeros((n,), dtype=torch.float32)
    dnum_hits = torch.zeros((n,), dtype=torch.float32)
    dnum_tot = torch.zeros((n,), dtype=torch.float32)
    echo_flags = torch.zeros((n,), dtype=torch.float32)
    non_stut = torch.zeros((n,), dtype=torch.float32)
    rt_vals: List[float] = []

    for i, r in enumerate(rows):
        g_i = int(val_global_indices[i])
        cls_i = classifications_400[g_i]
        pred = str(r["answer_text"] or "")
        p_low = pred.lower()
        gt = str(r["gt_text"] or "")
        prm = str(r["prompt"] or "")

        gt_ents = extract_content_entities(gt)
        prm_ents = extract_content_entities(prm)
        grd_ents = gt_ents & prm_ents
        neg_ents = gt_ents & set(cls_i.get("premise_only_entities", []))

        if grd_ents:
            grd_hits[i] = float(sum(1 for e in grd_ents if e in p_low))
            grd_tot[i] = float(len(grd_ents))
        if neg_ents:
            neg_hits[i] = float(sum(1 for e in neg_ents if e in p_low))
            neg_tot[i] = float(len(neg_ents))

        gt_clean_nums = extract_clean_math_numbers(gt, include_occurrences=False)
        gt_num_map = {k: v for k, v in gt_clean_nums}
        pred_clean_nums = extract_clean_math_numbers(pred, include_occurrences=False)

        v_keys = cls_i["verbatim_prompt_nums"]
        d_keys = cls_i["derived_arith_nums"]
        if v_keys:
            pnum_hits[i] = float(_count_clean_num_hits(v_keys, gt_num_map, pred_clean_nums))
            pnum_tot[i] = float(len(v_keys))
        if d_keys:
            dnum_hits[i] = float(_count_clean_num_hits(d_keys, gt_num_map, pred_clean_nums))
            dnum_tot[i] = float(len(d_keys))

        echo_flags[i] = 1.0 if is_whole_prompt_echo(prm, pred) else 0.0
        non_stut[i] = float(non_stutter_rate(pred))
        if "mean_rt_cos" in r:
            rt_vals.append(float(r["mean_rt_cos"]))

    def _ratio(num_t: torch.Tensor, den_t: torch.Tensor) -> float:
        d = float(den_t.sum().item())
        return (float(num_t.sum().item()) / d) if d > 0.0 else 0.0

    return {
        "summary": {
            "n_turns": int(n),
            "pool64_sem_r1_text": float(pool64_r1.mean().item()),
            "gen_gt_cos_text": float(gen_gt_cos.mean().item()),
            "grounded_ent_rec_text": _ratio(grd_hits, grd_tot),
            "non_echo_grounded_ent_rec_text": _ratio(neg_hits, neg_tot),
            "prompt_num_rec_text": _ratio(pnum_hits, pnum_tot),
            "derived_num_rec_text": _ratio(dnum_hits, dnum_tot),
            "whole_prompt_echo_rate_text": float(echo_flags.mean().item()),
            "non_stutter_text": float(non_stut.mean().item()),
            "mean_rt_cos": _safe_mean(rt_vals),
        },
        "per_turn": {
            "pool64_sem_r1_text": pool64_r1,
            "gen_gt_cos_text": gen_gt_cos,
            "grd_hits": grd_hits,
            "grd_tot": grd_tot,
            "pnum_hits": pnum_hits,
            "pnum_tot": pnum_tot,
            "dnum_hits": dnum_hits,
            "dnum_tot": dnum_tot,
            "echo_flags": echo_flags,
        },
    }


@torch.no_grad()
def evaluate_unseen_multihop_32_rows(
    rows: Sequence[Dict[str, Any]],
    multihop_items: Sequence[Dict[str, Any]],
    u_gt_wht: torch.Tensor,
    u_dist_wht: torch.Tensor,
) -> Dict[str, Any]:
    """Evaluate Suite 2 (`N = 32` Unseen `VAL_ENTITIES` Multi-Hop Routing) on actual generated text."""
    n = len(multihop_items)
    if n == 0:
        return {"summary": {}, "per_turn": {}}

    tgt_state_acc = torch.zeros((n,), dtype=torch.float32)
    q_ent_pres = torch.zeros((n,), dtype=torch.float32)
    dist_leak = torch.zeros((n,), dtype=torch.float32)
    exact_route = torch.zeros((n,), dtype=torch.float32)
    latent_r1 = torch.zeros((n,), dtype=torch.float32)
    echo_rate = torch.zeros((n,), dtype=torch.float32)

    for i, (row, spec) in enumerate(zip(rows, multihop_items)):
        txt = str(row.get("answer_text", "") or "")
        low = txt.lower()
        t_st = str(spec["target_state"]).lower()
        d_st = str(spec["distractor_state"]).lower()
        q_ent = str(spec["queried_entity"]).lower()
        q_core = str(spec["queried_core"]).lower()
        d_cores = [str(c).lower() for c in spec["distractor_cores"]]

        has_t_state = t_st in low
        has_d_state = d_st in low
        has_q_ent = (q_ent in low) or (len(q_core) >= 2 and q_core in low)
        has_d_ent = any((len(dc) >= 2 and dc in low) for dc in d_cores)

        is_state_ok = has_t_state and (not has_d_state)
        is_leaked = has_d_state or has_d_ent

        tgt_state_acc[i] = 1.0 if is_state_ok else 0.0
        q_ent_pres[i] = 1.0 if has_q_ent else 0.0
        dist_leak[i] = 1.0 if is_leaked else 0.0
        exact_route[i] = 1.0 if (has_q_ent and is_state_ok and (not is_leaked)) else 0.0
        echo_rate[i] = 1.0 if is_whole_prompt_echo(str(spec["prompt"]), txt) else 0.0

        tr_u = row.get("ans_u_trace") or []
        if tr_u:
            u_mean = F.normalize(
                torch.stack([u.float() for u in tr_u], dim=0).mean(dim=0),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            c_gt = float((u_mean * u_gt_wht[i]).sum().item())
            c_dt = float((u_mean * u_dist_wht[i]).sum().item())
            latent_r1[i] = 1.0 if c_gt > c_dt else 0.0

    return {
        "summary": {
            "n_turns": int(n),
            "target_state_acc": float(tgt_state_acc.mean().item()),
            "queried_entity_preserved_rate": float(q_ent_pres.mean().item()),
            "distractor_leak_rate": float(dist_leak.mean().item()),
            "exact_hop_route_acc": float(exact_route.mean().item()),
            "two_cand_latent_r1": float(latent_r1.mean().item()),
            "whole_prompt_echo_rate": float(echo_rate.mean().item()),
            "orion_canonical_target_hit": bool(tgt_state_acc[0].item() > 0.5),
            "orion_canonical_entity_hit": bool(q_ent_pres[0].item() > 0.5),
            "orion_canonical_output": str(rows[0].get("answer_text", "")) if rows else "",
        },
        "per_turn": {
            "target_state_acc": tgt_state_acc,
            "queried_entity_preserved": q_ent_pres,
            "distractor_leak": dist_leak,
            "exact_hop_route_acc": exact_route,
        },
    }


def select_suite3_showcases_6(
    val_recs_400: Sequence[Dict[str, Any]],
    val_cls_400: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build Suite 3's 6 verbatim Chinese showcases (`val_198`, `Orion->Lyra`, 2 Val Entity, `48吨水池`, `val_185`)."""
    spring_idx = -1
    beanie_idx = -1
    for i, r in enumerate(val_recs_400):
        pt = str(r.get("prompt_text", ""))
        if spring_idx < 0 and ("小草从地里钻出来" in pt or "美好的春天" in pt):
            spring_idx = i
        if beanie_idx < 0 and ("小便帽" in pt or "杨太太" in pt):
            beanie_idx = i

    if spring_idx >= 0:
        p_spring = str(val_recs_400[spring_idx]["prompt_text"])
        g_spring = " ".join(val_recs_400[spring_idx]["ans_sents"]).strip()
        tag_spring = f"val_{spring_idx:03d}_spring_split"
    else:
        p_spring = SPRING_VAL198_FALLBACK_PROMPT
        g_spring = SPRING_VAL198_FALLBACK_GT
        tag_spring = "val_198_spring_split"

    if beanie_idx >= 0:
        p_beanie = str(val_recs_400[beanie_idx]["prompt_text"])
        g_beanie = " ".join(val_recs_400[beanie_idx]["ans_sents"]).strip()
        tag_beanie = f"val_{beanie_idx:03d}_mrs_yang_beanie"
    else:
        p_beanie = BEANIE_VAL185_FALLBACK_PROMPT
        g_beanie = BEANIE_VAL185_FALLBACK_GT
        tag_beanie = "val_185_mrs_yang_beanie"

    reserved = {idx for idx in (spring_idx, beanie_idx) if idx >= 0}
    ent_cands: List[Tuple[float, int]] = []
    for i, (r, c) in enumerate(zip(val_recs_400, val_cls_400)):
        if i in reserved or str(r.get("lang", "")) != "zh":
            continue
        if c["sub_bucket"] == "Sub_EntityExtraction":
            pt = str(r.get("prompt_text", ""))
            gt = " ".join(r.get("ans_sents", [])).strip()
            if 10 <= len(pt) <= 260 and 6 <= len(gt) <= 280:
                ent_cands.append((float(c["grounding_score"]), i))
    ent_cands.sort(key=lambda x: (-x[0], x[1]))

    extra_ent_items: List[Dict[str, str]] = []
    for rank_k in range(2):
        if rank_k < len(ent_cands):
            ei = ent_cands[rank_k][1]
            extra_ent_items.append(
                {
                    "tag": f"val_{ei:03d}_entity_ext_{rank_k + 1}",
                    "title": f"Held-Out Sub_EntityExtraction #{rank_k + 1} (`val_{ei:03d}`)",
                    "prompt": str(val_recs_400[ei]["prompt_text"]),
                    "gt_text": " ".join(val_recs_400[ei]["ans_sents"]).strip(),
                }
            )
        else:
            fb_p = (
                "请从下列记录中提取异常模块：网关Zeta状态正常；路由Kappa状态告警；缓存Sigma状态正常。"
                if rank_k == 0
                else "请提取句中提及的机构与传感数值：玉衡传感今日上报检测值415，系统运行稳定。"
            )
            fb_g = (
                "异常模块是路由Kappa，状态为告警。"
                if rank_k == 0
                else "机构为玉衡传感，传感数值为415。"
            )
            extra_ent_items.append(
                {
                    "tag": f"fallback_entity_ext_{rank_k + 1}",
                    "title": f"Held-Out Sub_EntityExtraction #{rank_k + 1}",
                    "prompt": fb_p,
                    "gt_text": fb_g,
                }
            )

    return [
        {
            "tag": tag_spring,
            "title": "Showcase #1 — `val_198` 春天小草断句 (Verbatim Sentence Splitting)",
            "lang": "zh",
            "prompt": p_spring,
            "gt_text": g_spring,
        },
        {
            "tag": "zh_multihop_entity",
            "title": "Showcase #2 — `Orion -> Lyra` 多跳无泄漏实体路由",
            "lang": "zh",
            "prompt": ORION_CANONICAL_PROMPT,
            "gt_text": ORION_CANONICAL_GT,
        },
        {
            "tag": extra_ent_items[0]["tag"],
            "title": f"Showcase #3 — {extra_ent_items[0]['title']}",
            "lang": "zh",
            "prompt": extra_ent_items[0]["prompt"],
            "gt_text": extra_ent_items[0]["gt_text"],
        },
        {
            "tag": extra_ent_items[1]["tag"],
            "title": f"Showcase #4 — {extra_ent_items[1]['title']}",
            "lang": "zh",
            "prompt": extra_ent_items[1]["prompt"],
            "gt_text": extra_ent_items[1]["gt_text"],
        },
        {
            "tag": "zh_logic_math_48t_pool",
            "title": "Showcase #5 — `48吨水池` (`12吨 / 4吨 / 48吨` 数字保真)",
            "lang": "zh",
            "prompt": POOL_48T_PROMPT,
            "gt_text": POOL_48T_GT,
        },
        {
            "tag": tag_beanie,
            "title": "Showcase #6 — `val_185` 杨太太做小便帽 (`10顶 / 5个孤儿院` 数字保真)",
            "lang": "zh",
            "prompt": p_beanie,
            "gt_text": g_beanie,
        },
    ]


# ---------------------------------------------------------------------------
# 5. Verdict Computation & Markdown Report Formatter
# ---------------------------------------------------------------------------


def _fmt_delta_pct(d: Dict[str, Any]) -> str:
    if int(d.get("n", 0)) == 0:
        return "`n/a`"
    star = "*" if d.get("ci_excludes_zero") else ""
    return (
        f"`{100.0 * float(d['delta']):+.1f}pp{star}` "
        f"[`{100.0 * float(d['ci_low']):+.1f}`, `{100.0 * float(d['ci_high']):+.1f}`]"
    )


def _clean_md_trunc(text: str, max_chars: int = 280) -> str:
    s = _clean_md_cell(text or "")
    return (s[: int(max_chars) - 3] + "...") if len(s) > int(max_chars) else s


def compute_finespan_verdict(
    suite1_t2: Dict[str, Dict[str, Any]],
    suite1_full178: Dict[str, Dict[str, Any]],
    suite2_mh32: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Summarize architectural lift of `Arm_FineSpan_Comp` over `Arm_Coarse_v63_Control` & `Arm_Frozen_v63`."""
    ent_fs = suite1_t2["Sub_EntityExtraction"]["Arm_FineSpan_Comp"]
    ent_cr = suite1_t2["Sub_EntityExtraction"]["Arm_Coarse_v63_Control"]
    ent_fz = suite1_t2["Sub_EntityExtraction"]["Arm_Frozen_v63"]

    mh_fs = suite2_mh32["Arm_FineSpan_Comp"]
    mh_cr = suite2_mh32["Arm_Coarse_v63_Control"]
    mh_fz = suite2_mh32["Arm_Frozen_v63"]

    g178_fs = suite1_full178["Bucket_Grounded"]["Arm_FineSpan_Comp"]
    g178_fz = suite1_full178["Bucket_Grounded"]["Arm_Frozen_v63"]

    beats_coarse_on_entity = (
        float(ent_fs["grounded_ent_rec_text"]) > float(ent_cr["grounded_ent_rec_text"]) + 0.05
        or float(ent_fs["pool64_sem_r1_text"]) > float(ent_cr["pool64_sem_r1_text"]) + 0.04
    )
    beats_coarse_on_multihop = (
        float(mh_fs["target_state_acc"]) > float(mh_cr["target_state_acc"]) + 0.10
        or float(mh_fs["exact_hop_route_acc"]) > float(mh_cr["exact_hop_route_acc"]) + 0.10
    )

    if beats_coarse_on_entity and beats_coarse_on_multihop:
        code = "PASS_FINESPAN_COMPOSITION_BREAKS_COARSE_BOTTLENECK"
    elif (
        float(ent_fs["grounded_ent_rec_text"]) > float(ent_fz["grounded_ent_rec_text"])
        or float(mh_fs["target_state_acc"]) > float(mh_fz["target_state_acc"])
    ):
        code = "PARTIAL_FINESPAN_IMPROVES_GROUNDED_FIDELITY"
    else:
        code = "FAIL_NO_FINESPAN_LIFT"

    summary = (
        f"On Sub_EntityExtraction T2 text (N={ent_fs['n_turns']}), Arm_FineSpan_Comp achieves "
        f"GroundedEntRec={_fmt_pct(ent_fs['grounded_ent_rec_text'])} & "
        f"Pool64_SemR@1={_fmt_pct(ent_fs['pool64_sem_r1_text'])} "
        f"(vs Arm_Coarse_v63_Control {_fmt_pct(ent_cr['grounded_ent_rec_text'])} / "
        f"{_fmt_pct(ent_cr['pool64_sem_r1_text'])}, Arm_Frozen_v63 "
        f"{_fmt_pct(ent_fz['grounded_ent_rec_text'])} / {_fmt_pct(ent_fz['pool64_sem_r1_text'])}, "
        f"EchoRate={_fmt_pct(ent_fs['whole_prompt_echo_rate_text'])}). "
        f"On Unseen VAL_ENTITIES MultiHop-32, TargetStateAcc={_fmt_pct(mh_fs['target_state_acc'])}, "
        f"QueriedEnt={_fmt_pct(mh_fs['queried_entity_preserved_rate'])}, "
        f"ExactHopRoute={_fmt_pct(mh_fs['exact_hop_route_acc'])} "
        f"(vs Coarse {_fmt_pct(mh_cr['target_state_acc'])} / {_fmt_pct(mh_cr['exact_hop_route_acc'])}, "
        f"Frozen {_fmt_pct(mh_fz['target_state_acc'])} / {_fmt_pct(mh_fz['exact_hop_route_acc'])}); "
        f"Bucket_Grounded-178 Latent Pool64={_fmt_pct(g178_fs['pool64_latent_sem_r1'])} "
        f"(vs Frozen {_fmt_pct(g178_fz['pool64_latent_sem_r1'])})."
    )
    return {
        "verdict_code": code,
        "summary": summary,
        "beats_coarse_on_entity": bool(beats_coarse_on_entity),
        "beats_coarse_on_multihop": bool(beats_coarse_on_multihop),
    }


def format_finespan_markdown_report(report: Dict[str, Any]) -> str:
    """Render full Task #157 Markdown report covering Training, Suite 1, Suite 2, and Suite 3."""
    meta = report["meta"]
    verdict = report["verdict"]
    tr_cr = report["training"]["Arm_Coarse_v63_Control"]
    tr_fs = report["training"]["Arm_FineSpan_Comp"]
    s1_t2 = report["suite1_t2_text_grounded"]
    s1_178 = report["suite1_full178_continuity"]
    s1_ci = report["suite1_paired_cis"]
    s2 = report["suite2_unseen_multihop_32"]
    s3 = report["suite3_showcases_6"]

    lines: List[str] = [
        "# Phase 5 v6.3 Fine-Span Bi-DeltaNet + Multi-Span Compositional Readout Probe (#157)",
        "",
        f"- **Device**: `{meta['device']}` | **Seed**: `{meta['seed']}` | "
        f"**Steps**: `{meta['steps']}` (`bs={meta['batch_size']}`) | "
        f"**Elapsed**: `{float(meta['total_elapsed_s']):.1f}s`",
        f"- **Disjointness & Leakage Locks**: `TRAIN_ENTITIES ∩ VAL_ENTITIES = {meta['entity_overlap']}` | "
        f"`Train ∩ Val Prompts = {meta['prompt_overlap']}` | "
        f"Train Grounded Human = `{meta['n_train_human_grounded']}` (`Sub_EntityExtraction` upweighted `2x`) + "
        f"Synthetic `TRAIN_ENTITIES` = `{meta['n_train_synth_chains']}`",
        f"- **Zero-Mutation Locks**: `Frozen_v63 max_abs_diff = {meta['frozen_v63_max_abs_diff']:.1e}` | "
        f"`Coarse whitener_diff = {tr_cr['whitener_max_abs_diff']:.1e}` | "
        f"`FineSpan whitener_diff = {tr_fs['whitener_max_abs_diff']:.1e}` | "
        f"`T2_OracleGT #098 base_diff = {meta['left_brain_base_max_abs_diff']:.1e}`",
        "",
        "## 0. Executive Verdict",
        "",
        f"- **Verdict**: **`{verdict['verdict_code']}`**",
        f"- **Summary**: {verdict['summary']}",
        "",
        "## 1. Controlled Training Summary (Identical `800`-Step Grounded Batch Schedule)",
        "",
        "| Arm | Trainable Params | Steps | `lr_base` / `lr_adapter` | `loss_init` | `loss_final` | `comp_cos_final` | `oracle_ce_final` | `elapsed_s` |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
        f"| `Arm_Coarse_v63_Control` | `{tr_cr['n_trainable_params']:,}` | `{tr_cr['steps']}` | "
        f"`{tr_cr['lr_base']:.1e}` / `-` | `{tr_cr['loss_init']:.3f}` | `{tr_cr['loss_final']:.3f}` | "
        f"`n/a` | `n/a` | `{tr_cr['elapsed_s']:.1f}s` |",
        f"| **`Arm_FineSpan_Comp`** | `{tr_fs['n_trainable_params']:,}` | `{tr_fs['steps']}` | "
        f"`{tr_fs['lr_base']:.1e}` / `{tr_fs['lr_adapter']:.1e}` | `{tr_fs['loss_init']:.3f}` | "
        f"`{tr_fs['loss_final']:.3f}` | `{tr_fs['comp_cos_loss_final']:.3f}` | "
        f"`{tr_fs['oracle_ce_final']:.3f}` | `{tr_fs['elapsed_s']:.1f}s` |",
        "",
        "## 2. Suite 1A — True End-to-End `T2_OracleGT_B1` Generated Text Scorecard on Held-Out `Val Bucket_Grounded`",
        "",
        "| Slice (`N`) | Arm | **`Pool64_SemR@1_Text`** | **`GroundedEntRec_Text`** | `NonEchoGrdEnt_Text` | `PromptNumRec_Text` | `DerivedNumRec_Text` | `Gen-GT Cos` | `WholePromptEcho` | `NonStutter` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sl_name in ("Sub_EntityExtraction", "Sub_MathLogic_32", "Combined_Grounded_78"):
        for aname in ARM_NAMES_ALL:
            m = s1_t2[sl_name][aname]
            lines.append(
                f"| `{sl_name}` (`{m['n_turns']}`) | `{aname}` | "
                f"**`{_fmt_pct(m['pool64_sem_r1_text'])}`** | "
                f"**`{_fmt_pct(m['grounded_ent_rec_text'])}`** | "
                f"`{_fmt_pct(m['non_echo_grounded_ent_rec_text'])}` | "
                f"`{_fmt_pct(m['prompt_num_rec_text'])}` | "
                f"`{_fmt_pct(m['derived_num_rec_text'])}` | "
                f"`{m['gen_gt_cos_text']:.3f}` | "
                f"`{_fmt_pct(m['whole_prompt_echo_rate_text'])}` | "
                f"`{_fmt_pct(m['non_stutter_text'])}` |"
            )

    lines += [
        "",
        "## 3. Suite 1B — Full `178`-Turn `#156` Continuity Scorecard (`Bucket_Grounded N=178`: Latent & 1-NN Snapped)",
        "",
        "| Slice (`N`) | Arm | **`Pool64_SemR@1` (Latent)** | `Cont_GT_Cos` | `Pool64_SemR@1` (1-NN Snap) | `GroundedEntRec` (Snap) | `PromptNumRec` (Snap) | `DerivedNumRec` (Snap) | `CL_Trap` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sl_name in ("Bucket_Grounded", "Sub_EntityExtraction", "Sub_MathLogic"):
        for aname in ARM_NAMES_ALL:
            m = s1_178[sl_name][aname]
            lines.append(
                f"| `{sl_name}` (`{m['n_turns']}`) | `{aname}` | "
                f"**`{_fmt_pct(m['pool64_latent_sem_r1'])}`** | `{m['cont_gt_cos']:.3f}` | "
                f"`{_fmt_pct(m['pool64_sem_r1'])}` | `{_fmt_pct(m['grounded_ent_rec'])}` | "
                f"`{_fmt_pct(m['prompt_num_rec'])}` | `{_fmt_pct(m['derived_num_rec'])}` | "
                f"`{_fmt_pct(m['cl_trap'])}` |"
            )

    lines += [
        "",
        "### Suite 1 Paired Bootstrap 95% CIs (`*` = CI excludes 0)",
        "",
        "| Comparison (`A - B`) | `Δ Sub_Ent GroundedEnt_Text` | `Δ Sub_Ent Pool64_Text` | `Δ Grounded178 Latent_Pool64` |",
        "|---|---:|---:|---:|",
    ]
    for pair_tag, ci_d in s1_ci.items():
        lines.append(
            f"| `{pair_tag}` | {_fmt_delta_pct(ci_d['sub_ent_grounded_ent_text'])} | "
            f"{_fmt_delta_pct(ci_d['sub_ent_pool64_text'])} | "
            f"{_fmt_delta_pct(ci_d['grounded178_latent_pool64'])} |"
        )

    lines += [
        "",
        "## 4. Suite 2 — Unseen `VAL_ENTITIES` Multi-Hop Routing Benchmark (`N = 32`, Direct `T2_OracleGT_B1` Text)",
        "",
        "| Arm | **`TargetStateAcc`** | **`QueriedEntityPreserved`** | **`DistractorLeakRate`** (lower=better) | **`ExactHopRouteAcc`** | `2-Cand Latent R@1` | `WholePromptEcho` | `Orion->Lyra` Exact Hit |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for aname in ARM_NAMES_ALL:
        m = s2[aname]
        orion_ok = (
            "PASS"
            if (m["orion_canonical_target_hit"] and m["orion_canonical_entity_hit"])
            else "FAIL"
        )
        lines.append(
            f"| `{aname}` | **`{_fmt_pct(m['target_state_acc'])}`** | "
            f"**`{_fmt_pct(m['queried_entity_preserved_rate'])}`** | "
            f"**`{_fmt_pct(m['distractor_leak_rate'])}`** | "
            f"**`{_fmt_pct(m['exact_hop_route_acc'])}`** | "
            f"`{_fmt_pct(m['two_cand_latent_r1'])}` | "
            f"`{_fmt_pct(m['whole_prompt_echo_rate'])}` | `{orion_ok}` |"
        )

    lines += [
        "",
        "## 5. Suite 3 — Verbatim Side-by-Side `T2_OracleGT_B1` Chinese Outputs & Per-Beat Picked Fine Bricks",
        "",
    ]
    for sc in s3:
        lines.append(f"### `{sc['tag']}` — {sc['title']}")
        lines.append(f"- **Prompt**: `{_clean_md_trunc(sc['prompt'], 320)}`")
        f_spans_fmt = " | ".join(f"[{idx}]{sp}" for idx, sp in enumerate(sc["fine_spans"]))
        lines.append(f"- **Segmented Fine Spans (`{len(sc['fine_spans'])}`)**: `{_clean_md_trunc(f_spans_fmt, 340)}`")
        lines.append(f"- **GT Reference**: `{_clean_md_trunc(sc['gt_text'], 300)}`")
        for aname in NEURAL_ARM_NAMES:
            arm_d = sc["arms"][aname]
            lines.append(
                f"- **`{aname}` [`T2_OracleGT_B1`]** (RT=`{arm_d['mean_rt_cos']:.3f}`, "
                f"beats=`{arm_d['n_beats']}`): `{_clean_md_trunc(arm_d['answer_text'], 300)}`"
            )
            if aname == "Arm_FineSpan_Comp" and arm_d["brick_traces"]:
                for bt in arm_d["brick_traces"]:
                    lines.append(
                        f"  - *Beat {bt['beat']}*: `{_clean_md_trunc(bt['text'], 90)}` "
                        f"<- Bricks `[{bt['slots_summary']}]` (`g_glue={bt['g_glue']:.2f}`, "
                        f"`exact_z={bt['single_brick_exact']}`, `a_ids_len={bt['active_a_ids_len']}`)"
                    )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. CLI & Main Experiment Orchestrator
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 5 v6.3 Fine-Span Compositional Readout Probe (Task #157)"
    )
    p.add_argument(
        "--v6_ckpt",
        type=str,
        default="checkpoints/p5_v63_a2_v46_10k/phase5_v6_reasoning_step_010000.safetensors",
    )
    p.add_argument(
        "--principal_basis_path",
        type=str,
        default="checkpoints/p5_v63_a2_v46_10k/principal_basis_v6.pt",
    )
    p.add_argument("--p1_ckpt", type=str, default="checkpoints/p1_v3/charencoder_pt_v3_best")
    p.add_argument("--p4_ckpt", type=str, default="checkpoints/p4_v43_simplex_1p6m")
    p.add_argument(
        "--oracle_t2_ckpt",
        type=str,
        default="checkpoints/pure_mask_t2_diag_148/t2_oraclegt_b1_lora.pt",
    )
    p.add_argument(
        "--data_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/reasoning_cot_v6_sample_4k.jsonl",
    )
    p.add_argument(
        "--state_cache_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/callosum_v0_states_cache.pt",
    )
    p.add_argument(
        "--finespan_cache_path",
        type=str,
        default="/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/s0_data/fine_span_grounded_cache_157.pt",
    )
    p.add_argument(
        "--ckpt_dir",
        type=str,
        default="checkpoints/v63_finespan_157",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="experiments/phase5_v6_reasoning/results/v63_finespan_157",
    )

    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr_base", type=float, default=5e-5)
    p.add_argument("--lr_adapter", type=float, default=4e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--rollout_horizon", type=int, default=3)
    p.add_argument("--n_synth_train", type=int, default=600)
    p.add_argument("--n_multihop_val", type=int, default=32)
    p.add_argument("--n_math_t2_val", type=int, default=32)
    p.add_argument("--max_fine_spans", type=int, default=32)
    p.add_argument("--max_fine_span_chars", type=int, default=10)
    p.add_argument("--k_pick", type=int, default=3)
    p.add_argument("--reader_sweeps", type=int, default=3)
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--rebuild_cache", action="store_true")

    p.add_argument("--flow_steps", type=int, default=8)
    p.add_argument("--k_simplex_candidates", type=int, default=2)
    p.add_argument("--num_rounds", type=int, default=4)
    p.add_argument("--sample_temp", type=float, default=0.55)
    p.add_argument("--top_k", type=int, default=12)
    p.add_argument("--t2_batch_size", type=int, default=16)
    p.add_argument("--n_boot", type=int, default=1000)

    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    return p


def _build_smoke_grounded_records() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Construct tiny disjoint Grounded Train & Val records strictly for CPU `--smoke` tests."""
    train_human = [
        {
            "prompt_text": "对下列句子断句并输出：“秋风吹过田野，稻穗低头微笑。”",
            "prompt_beats": ["对下列句子断句并输出：", "秋风吹过田野，", "稻穗低头微笑。"],
            "prompt_roles": [1, 0, 0],
            "need_think": False,
            "think_beats": [],
            "ans_sents": ["秋风吹过田野。", "稻穗低头微笑。"],
            "lang": "zh",
            "domain": "smoke_extract",
        },
        {
            "prompt_text": "仓库原有20箱牛奶，上午运进10箱，下午卖出6箱。现在仓库有多少箱牛奶？",
            "prompt_beats": ["仓库原有20箱牛奶，上午运进10箱，下午卖出6箱。", "现在仓库有多少箱牛奶？"],
            "prompt_roles": [0, 1],
            "need_think": True,
            "think_beats": ["20加10等于30，减去6等于24。"],
            "ans_sents": ["仓库原有20箱加10箱减6箱，现在有24箱牛奶。"],
            "lang": "zh",
            "domain": "smoke_math",
        },
        {
            "prompt_text": "请提取故障模块名称：青云科技状态正常；星海智造状态过载。",
            "prompt_beats": ["请提取故障模块名称：", "青云科技状态正常；星海智造状态过载。"],
            "prompt_roles": [1, 0],
            "need_think": False,
            "think_beats": [],
            "ans_sents": ["故障模块名称是星海智造，状态过载。"],
            "lang": "zh",
            "domain": "smoke_extract",
        },
    ]
    val_recs = [
        {
            "prompt_text": SPRING_VAL198_FALLBACK_PROMPT,
            "prompt_beats": [SPRING_VAL198_FALLBACK_PROMPT],
            "prompt_roles": [0],
            "need_think": False,
            "think_beats": [],
            "ans_sents": [
                "美好的春天。",
                "温暖的阳光照耀着大地。",
                "小草从地里钻出来。",
                "迎接这个美好的季节。",
            ],
            "lang": "zh",
            "domain": "smoke_val_198",
        },
        {
            "prompt_text": POOL_48T_PROMPT,
            "prompt_beats": [POOL_48T_PROMPT],
            "prompt_roles": [0],
            "need_think": True,
            "think_beats": ["12减4等于8，48除以8等于6。"],
            "ans_sents": [POOL_48T_GT],
            "lang": "zh",
            "domain": "smoke_val_math",
        },
        {
            "prompt_text": BEANIE_VAL185_FALLBACK_PROMPT,
            "prompt_beats": [BEANIE_VAL185_FALLBACK_PROMPT],
            "prompt_roles": [0],
            "need_think": True,
            "think_beats": ["周一10顶，共55顶分5个孤儿院得11顶。"],
            "ans_sents": [BEANIE_VAL185_FALLBACK_GT],
            "lang": "zh",
            "domain": "smoke_val_185",
        },
        {
            "prompt_text": "请提取句中异常节点：磐石存储状态正常；康泰基因状态告警。",
            "prompt_beats": ["请提取句中异常节点：", "磐石存储状态正常；康泰基因状态告警。"],
            "prompt_roles": [1, 0],
            "need_think": False,
            "think_beats": [],
            "ans_sents": ["异常节点是康泰基因，状态告警。"],
            "lang": "zh",
            "domain": "smoke_val_ent",
        },
    ]
    return train_human, val_recs


def run_probe(
    args: argparse.Namespace,
    env_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute the full Task #157 Fine-Span Compositional Readout experiment."""
    t_start = time.perf_counter()
    set_seed(int(args.seed))
    is_smoke = bool(getattr(args, "smoke", False))
    device = torch.device("cpu") if is_smoke else resolve_s0_device(args.device)
    use_bf16 = bool((not is_smoke) and device.type == "cuda" and _has_native_bf16(device))
    tokenizer = CharTokenizer()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))

    print(
        f"[Probe157] device={device} smoke={is_smoke} steps={args.steps} bs={args.batch_size} "
        f"lr_base={args.lr_base} lr_adapter={args.lr_adapter} seed={args.seed}",
        flush=True,
    )

    if is_smoke:
        syn = (
            env_override
            if env_override is not None
            else _build_synthetic_tiny_env(tokenizer=tokenizer, device=device, seed=int(args.seed))
        )
        encoder = syn["encoder"].eval()
        planner_frozen: Phase5V6ReasoningPlanner = syn["planner"].eval()
        left_bundle = syn["left_bundle"]
        thresholds = syn["thresholds"]
        train_recs_all, val_recs_400 = _build_smoke_grounded_records()
        eff_steps = min(int(args.steps), 2)
        eff_bs = min(int(args.batch_size), 2)
        eff_n_synth = 4
        eff_n_mh_val = 4
        eff_n_math_t2 = 2
        eff_flow_steps = 2
        eff_k_cands = 1
        eff_num_rounds = 1
        eff_ode_steps = 2
        eff_n_boot = min(int(args.n_boot), 30)
        eff_cache_path = ""
        eff_ckpt_dir = ""
        eff_t2_bs = 4
        state_cache = None
    else:
        records = load_cot_jsonl_records(args.data_path)
        state_cache = torch.load(args.state_cache_path, map_location="cpu", weights_only=False)
        n_val_turns = int(state_cache["meta"]["n_val_turns"])
        train_recs_all, val_recs_400 = split_train_val_records(
            records, n_val_turns=n_val_turns, seed=int(args.seed)
        )

        p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device)
        encoder = p1_bundle["encoder"].eval()
        left_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)

        v6_bundle = load_phase5_v6_planner(args.v6_ckpt, device=device)
        planner_frozen = v6_bundle["planner"].eval()
        thresholds = {
            "need_think_threshold": float(v6_bundle["need_think_threshold"]),
            "think_stop_threshold": float(v6_bundle["think_stop_threshold"]),
            "beat_stop_threshold": float(v6_bundle["beat_stop_threshold"]),
            "turn_stop_threshold": float(v6_bundle["turn_stop_threshold"]),
        }
        if args.principal_basis_path and os.path.isfile(args.principal_basis_path):
            pb_dict = torch.load(args.principal_basis_path, map_location="cpu", weights_only=False)
            planner_frozen.whitener.principal_basis.copy_(
                pb_dict["principal_basis"].float().to(device)
            )
            if "principal_singular_vals" in pb_dict:
                planner_frozen.whitener.principal_singular_vals.copy_(
                    pb_dict["principal_singular_vals"].float().to(device)
                )

        eff_steps = int(args.steps)
        eff_bs = int(args.batch_size)
        eff_n_synth = int(args.n_synth_train)
        eff_n_mh_val = int(args.n_multihop_val)
        eff_n_math_t2 = int(args.n_math_t2_val)
        eff_flow_steps = int(args.flow_steps)
        eff_k_cands = int(args.k_simplex_candidates)
        eff_num_rounds = int(args.num_rounds)
        eff_ode_steps = int(left_bundle.get("config", {}).get("ode_steps_per_round", 6))
        eff_n_boot = int(args.n_boot)
        eff_cache_path = str(args.finespan_cache_path)
        eff_ckpt_dir = str(args.ckpt_dir)
        eff_t2_bs = max(1, int(args.t2_batch_size))

    for p in encoder.parameters():
        p.requires_grad_(False)
    for p in planner_frozen.parameters():
        p.requires_grad_(False)

    base_state_dict = {k: v.detach().cpu().clone() for k, v in planner_frozen.state_dict().items()}
    frozen_snapshot = snapshot_model_weights(planner_frozen)

    # 1. Grounding Classification & 100% Grounded Training Dataset + Disjointness Locks
    boilerplate_bigrams = build_train_boilerplate_bigrams(train_recs_all, top_k=150)
    val_cls_400 = [
        classify_turn_grounding(
            str(r["prompt_text"]), " ".join(r["ans_sents"]).strip(), boilerplate_bigrams
        )
        for r in val_recs_400
    ]
    val_slices_400 = build_bucket_and_quartile_slices(val_cls_400)
    val_grounded_global_idx = val_slices_400["Bucket_Grounded"]  # exact 178 indices in Val-400!
    val_grounded_recs = [val_recs_400[i] for i in val_grounded_global_idx]

    # Map local 0..177 index -> sub-bucket
    local_ent_idx = [
        loc_i
        for loc_i, g_i in enumerate(val_grounded_global_idx)
        if val_cls_400[g_i]["sub_bucket"] == "Sub_EntityExtraction"
    ]
    local_math_idx = [
        loc_i
        for loc_i, g_i in enumerate(val_grounded_global_idx)
        if val_cls_400[g_i]["sub_bucket"] == "Sub_MathLogic"
    ]
    local_all_idx = list(range(len(val_grounded_recs)))

    # Filter Train-3600 to Bucket_Grounded & scrub any rare accidental VAL_ENTITIES string
    val_cores_set = {extract_entity_core_token(e) for e in VAL_ENTITIES}
    train_human_grounded: List[Dict[str, Any]] = []
    train_human_weights: List[float] = []
    for r in train_recs_all:
        if _record_contains_val_entity(r, val_cores_set):
            continue
        cls_tr = classify_turn_grounding(
            str(r["prompt_text"]), " ".join(r["ans_sents"]).strip(), boilerplate_bigrams
        )
        if cls_tr["bucket"] == "Bucket_Grounded":
            train_human_grounded.append(r)
            # Upweight Sub_EntityExtraction 2x for balanced extraction & entity-binding
            w_tr = 2.0 if cls_tr["sub_bucket"] == "Sub_EntityExtraction" else 1.0
            train_human_weights.append(w_tr)

    if is_smoke and not train_human_grounded:
        train_human_grounded = list(train_recs_all)
        train_human_weights = [1.0 for _ in train_human_grounded]

    synth_train_600 = generate_train_entity_chains_600(
        n_total=eff_n_synth, seed=int(args.seed)
    )
    train_combined_recs = train_human_grounded + synth_train_600
    train_sampling_weights = torch.tensor(
        train_human_weights + [1.5] * len(synth_train_600), dtype=torch.float32
    )

    unseen_multihop_32 = build_unseen_val_multihop_32(
        n_total=eff_n_mh_val, seed=int(args.seed)
    )
    disjoint_info = assert_strict_entity_and_prompt_disjointness(
        train_records=train_combined_recs,
        val_records=list(val_recs_400)
        + [{"prompt_text": it["prompt"], "ans_sents": [it["gt_text"]]} for it in unseen_multihop_32],
        train_entities=TRAIN_ENTITIES,
        val_entities=VAL_ENTITIES,
    )
    print(
        f"[Probe157] Grounded Train: human={len(train_human_grounded)} + synth={len(synth_train_600)} "
        f"= {len(train_combined_recs)} | Val Grounded={len(val_grounded_recs)} "
        f"(Ent={len(local_ent_idx)}, Math={len(local_math_idx)}) | Unseen MultiHop={len(unseen_multihop_32)}",
        flush=True,
    )

    # 2. Pre-encode & cache Fine-Span + Coarse Grounded splits once
    finespan_cache = build_or_load_finespan_grounded_cache(
        cache_path=eff_cache_path,
        train_grounded_recs=train_combined_recs,
        val_grounded_recs=val_grounded_recs,
        planner=planner_frozen,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        max_fine_spans=int(args.max_fine_spans),
        max_fine_span_chars=int(args.max_fine_span_chars),
        k_pick=int(args.k_pick),
        batch_size=8 if is_smoke else 32,
        use_bf16=use_bf16,
        seed=int(args.seed),
        rebuild=bool(args.rebuild_cache),
    )
    train_encoded = finespan_cache["train"]
    val_grounded_encoded = finespan_cache["val_grounded"]

    # 3. Shared deterministic `(steps, batch_size)` schedule across BOTH trained arms
    sched_gen = torch.Generator(device="cpu")
    sched_gen.manual_seed(int(args.seed) + 15705)
    flat_sampled = torch.multinomial(
        train_sampling_weights,
        num_samples=eff_steps * eff_bs,
        replacement=True,
        generator=sched_gen,
    )
    step_batch_indices = flat_sampled.view(eff_steps, eff_bs).long()

    ckpt_coarse = os.path.join(eff_ckpt_dir, "arm_coarse_v63_control.pt") if eff_ckpt_dir else ""
    ckpt_finespan = os.path.join(eff_ckpt_dir, "arm_finespan_comp.pt") if eff_ckpt_dir else ""

    planner_coarse, train_info_coarse = train_coarse_v63_control_arm(
        base_state_dict=base_state_dict,
        planner_template=planner_frozen,
        train_encoded=train_encoded,
        step_batch_indices=step_batch_indices,
        device=device,
        lr_base=float(args.lr_base),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        rollout_horizon=int(args.rollout_horizon),
        ckpt_path=ckpt_coarse,
        retrain=bool(args.retrain) or is_smoke,
        seed=int(args.seed),
    )
    planner_finespan, train_info_finespan = train_finespan_compositional_arm(
        base_state_dict=base_state_dict,
        planner_template=planner_frozen,
        train_encoded=train_encoded,
        step_batch_indices=step_batch_indices,
        device=device,
        lr_base=float(args.lr_base),
        lr_adapter=float(args.lr_adapter),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        rollout_horizon=int(args.rollout_horizon),
        max_fine_spans=int(args.max_fine_spans),
        max_fine_span_chars=int(args.max_fine_span_chars),
        k_pick=int(args.k_pick),
        reader_sweeps=int(args.reader_sweeps),
        ckpt_path=ckpt_finespan,
        retrain=bool(args.retrain) or is_smoke,
        seed=int(args.seed),
    )

    frozen_max_diff = compute_weights_max_abs_diff(planner_frozen, frozen_snapshot)
    if frozen_max_diff != 0.0:
        raise RuntimeError(f"Arm_Frozen_v63 mutated! max_abs_diff={frozen_max_diff}")

    # 4. Prepare Exact `#156` Pool64 Reference Vectors, Train Snap Banks & `T2_OracleGT_B1` Left Brain
    n_val_400 = len(val_recs_400)
    val_400_gt_texts = [" ".join(r["ans_sents"]).strip() for r in val_recs_400]
    pool64_indices_400, n_extra_pool = build_deterministic_pool64_indices(
        n_turns=n_val_400, gt_texts=val_400_gt_texts, pool_size=64, seed=int(args.seed)
    )
    extra_distractors = make_deterministic_extra_distractors(
        n_extra=n_extra_pool, d_z=int(planner_frozen.d_z), seed=int(args.seed) + 15699
    )

    ref_seqs_400 = [
        encode_raw_char_ids(t, tokenizer, max_len=240, from_tail=False) or [unk_id]
        for t in val_400_gt_texts
    ]
    ref_ids_400, _ = pack_id_sequences(ref_seqs_400, max_len=240, pad_id=pad_id)
    z_ref_raw_400 = _encode_flat_ids_zgod(encoder, ref_ids_400, pad_id, device, use_bf16=False)
    u_ref_raw_400 = F.normalize(z_ref_raw_400.detach().cpu().float(), p=2, dim=-1, eps=1e-6)
    u_ref_wht_400 = F.normalize(
        planner_frozen.whitener.whiten_unit(z_ref_raw_400).detach().cpu().float(),
        p=2,
        dim=-1,
        eps=1e-6,
    )

    if is_smoke or state_cache is None:
        tr_micro_bucket, tr_mic_meta, u_bank_macro, bank_texts_macro = (
            _build_synthetic_train_bank_and_meta(
                train_combined_recs, train_encoded, planner_frozen.whitener, tokenizer
            )
        )
        u_bank_micro = tr_micro_bucket["u_gt"]
        bank_texts_micro = [str(m["text"]).strip() for m in tr_mic_meta]
    else:
        tr_mic_meta, tr_mac_meta = reconstruct_split_metadata(
            train_recs_all, tokenizer=tokenizer, include_think_micro=True
        )
        tr_micro_bucket = state_cache["train"]["micro"]
        u_bank_macro = F.normalize(
            state_cache["train"]["macro"]["u_gt"].detach().cpu().float(), p=2, dim=-1, eps=1e-6
        )
        u_bank_micro = F.normalize(
            state_cache["train"]["micro"]["u_gt"].detach().cpu().float(), p=2, dim=-1, eps=1e-6
        )
        bank_texts_macro = [str(m["text"]).strip() for m in tr_mac_meta]
        bank_texts_micro = [str(m["text"]).strip() for m in tr_mic_meta]

    pb_cpu = planner_frozen.whitener.principal_basis.detach().cpu().float()
    snap_bank_macro = ManifoldSnapBank(
        u_bank_full=u_bank_macro, principal_basis=pb_cpu, device=torch.device("cpu")
    )
    snap_bank_micro = ManifoldSnapBank(
        u_bank_full=u_bank_micro, principal_basis=pb_cpu, device=torch.device("cpu")
    )

    ladder_broca = PureMaskBlockLadderBrocaV1(
        base=left_bundle["broca"],
        length_predictor=left_bundle.get("length_predictor"),
        lora_r=(4 if is_smoke else 16),
        lora_alpha=16.0,
        identical_adapter_init=True,
        default_sample_temp=float(args.sample_temp),
        default_top_k=int(args.top_k),
    ).to(device)
    base_snap_t2 = _snapshot_base_params_cpu(ladder_broca)
    if (not is_smoke) and args.oracle_t2_ckpt and os.path.isfile(args.oracle_t2_ckpt):
        ladder_broca.load_arm_checkpoint(ARM_T2_B1, args.oracle_t2_ckpt)
    ladder_broca.set_arm_mode(ARM_T2_B1)
    ladder_broca.eval()
    left_bundle_t2 = {
        **left_bundle,
        "broca": ladder_broca,
        "v46_model": None,
    }

    neural_models: Dict[str, Any] = {
        "Arm_Frozen_v63": planner_frozen,
        "Arm_Coarse_v63_Control": planner_coarse,
        "Arm_FineSpan_Comp": planner_finespan,
    }

    # 5. Suite 1B — Full 178-Turn `Bucket_Grounded` Continuity Rollouts (Latent + 1-NN Snap)
    n_grd = len(val_grounded_recs)
    val_grd_items = [
        {
            "tag": f"val_{val_grounded_global_idx[i]:03d}",
            "lang": str(val_grounded_recs[i].get("lang", "en")),
            "domain": str(val_grounded_recs[i].get("domain", "general")),
            "prompt": str(val_grounded_recs[i]["prompt_text"]),
            "gt_text": " ".join(val_grounded_recs[i]["ans_sents"]).strip(),
        }
        for i in range(n_grd)
    ]
    u_prompt_grd = F.normalize(
        planner_frozen.whitener.whiten_unit(
            val_grounded_encoded["ctx_z_raw"].float().to(device)
        )
        .detach()
        .cpu()
        .float(),
        p=2,
        dim=-1,
        eps=1e-6,
    )
    grd_prefills = [{"u_ctx": u_prompt_grd[i : i + 1]} for i in range(n_grd)]

    snapped_178_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    cont_178_by_arm: Dict[str, Optional[List[Dict[str, Any]]]] = {}
    for ref_arm in ("Ref_B1a_PromptSim_1NN", "Ref_B2a_CopyPrompt"):
        snapped_178_by_arm[ref_arm] = run_b1a_or_b2a_items(
            ref_arm,
            val_grd_items,
            grd_prefills,
            tr_micro_bucket,
            tr_mic_meta,
            max_ans_total_beats=6 if is_smoke else 12,
        )
        cont_178_by_arm[ref_arm] = None

    roll_bs = 4 if is_smoke else 32
    for aname in ("Arm_Frozen_v63", "Arm_Coarse_v63_Control"):
        pl_cur: Phase5V6ReasoningPlanner = neural_models[aname]
        snapped_178_by_arm[aname] = run_batched_val_closed_loop_rollout_cpu(
            arm_name=aname,
            planner=pl_cur,
            val_encoded=val_grounded_encoded,
            val_recs=val_grounded_recs,
            thresholds=thresholds,
            device=device,
            snap_to_bank=True,
            snap_bank_macro=snap_bank_macro,
            snap_bank_micro=snap_bank_micro,
            bank_texts_macro=bank_texts_macro,
            bank_texts_micro=bank_texts_micro,
            batch_size=roll_bs,
            max_think_beats=2 if is_smoke else 4,
            max_ans_sentences=2 if is_smoke else 4,
            max_ans_beats_per_sent=3 if is_smoke else 8,
            max_ans_total_beats=6 if is_smoke else 12,
            flow_steps=eff_flow_steps,
            seed=int(args.seed) + 20000,
        )
        cont_178_by_arm[aname] = run_batched_val_closed_loop_rollout_cpu(
            arm_name=aname,
            planner=pl_cur,
            val_encoded=val_grounded_encoded,
            val_recs=val_grounded_recs,
            thresholds=thresholds,
            device=device,
            snap_to_bank=False,
            batch_size=roll_bs,
            max_think_beats=2 if is_smoke else 4,
            max_ans_sentences=2 if is_smoke else 4,
            max_ans_beats_per_sent=3 if is_smoke else 8,
            max_ans_total_beats=6 if is_smoke else 12,
            flow_steps=eff_flow_steps,
            seed=int(args.seed) + 40000,
        )

    snapped_178_by_arm["Arm_FineSpan_Comp"] = run_batched_finespan_closed_loop_rollout(
        model=planner_finespan,
        val_encoded=val_grounded_encoded,
        val_recs=val_grounded_recs,
        thresholds=thresholds,
        device=device,
        snap_to_bank=True,
        snap_bank_macro=snap_bank_macro,
        snap_bank_micro=snap_bank_micro,
        bank_texts_macro=bank_texts_macro,
        bank_texts_micro=bank_texts_micro,
        batch_size=roll_bs,
        max_think_beats=2 if is_smoke else 4,
        max_ans_sentences=2 if is_smoke else 4,
        max_ans_beats_per_sent=3 if is_smoke else 8,
        max_ans_total_beats=6 if is_smoke else 12,
        flow_steps=eff_flow_steps,
        seed=int(args.seed) + 20000,
    )
    cont_178_by_arm["Arm_FineSpan_Comp"] = run_batched_finespan_closed_loop_rollout(
        model=planner_finespan,
        val_encoded=val_grounded_encoded,
        val_recs=val_grounded_recs,
        thresholds=thresholds,
        device=device,
        snap_to_bank=False,
        batch_size=roll_bs,
        max_think_beats=2 if is_smoke else 4,
        max_ans_sentences=2 if is_smoke else 4,
        max_ans_beats_per_sent=3 if is_smoke else 8,
        max_ans_total_beats=6 if is_smoke else 12,
        flow_steps=eff_flow_steps,
        seed=int(args.seed) + 40000,
    )

    encoder_cpu = copy.deepcopy(encoder).to(torch.device("cpu")).eval()
    val_grd_cls = [val_cls_400[g_i] for g_i in val_grounded_global_idx]

    # Map global Val-400 Pool64 table into local 178-turn + distractor space
    # Simply pass full 400 reference bank as `extra_distractors` by evaluating directly on global 400 bank!
    cl_178_bundles: Dict[str, Dict[str, Any]] = {}
    for aname in ARM_NAMES_ALL:
        b_cur = compute_closed_loop_per_turn_bundle(
            arm_name=aname,
            snapped_rows=snapped_178_by_arm[aname],
            cont_rows=cont_178_by_arm[aname],
            classifications=val_grd_cls,
            encoder_cpu=encoder_cpu,
            tokenizer=tokenizer,
            u_ref_raw_all=u_ref_raw_400[torch.tensor(val_grounded_global_idx, dtype=torch.long)],
            u_ref_wht_all=u_ref_wht_400[torch.tensor(val_grounded_global_idx, dtype=torch.long)],
            pool64_indices=build_deterministic_pool64_indices(
                n_turns=n_grd,
                gt_texts=[it["gt_text"] for it in val_grd_items],
                pool_size=64,
                seed=int(args.seed),
            )[0],
            extra_raw_distractors=make_deterministic_extra_distractors(
                n_extra=max(0, 64 - n_grd),
                d_z=int(planner_frozen.d_z),
                seed=int(args.seed) + 15699,
            ),
            extra_wht_distractors=make_deterministic_extra_distractors(
                n_extra=max(0, 64 - n_grd),
                d_z=int(planner_frozen.d_z),
                seed=int(args.seed) + 15699,
            ),
            boilerplate_bigrams=boilerplate_bigrams,
        )
        # Override Pool64 with the EXACT Val-400 Pool64 candidate table for 100% #156 parity!
        idx_g_t = torch.tensor(val_grounded_global_idx, dtype=torch.long)
        sub_pool_400 = pool64_indices_400[idx_g_t]
        pred_txts = [str(r["answer_text"]) for r in snapped_178_by_arm[aname]]
        u_txts = list(dict.fromkeys(pred_txts))
        t_map = {t: ix for ix, t in enumerate(u_txts)}
        s_ids, _ = pack_id_sequences(
            [encode_raw_char_ids(t, tokenizer, max_len=240, from_tail=False) or [unk_id] for t in u_txts],
            max_len=240,
            pad_id=pad_id,
        )
        u_gen_s = F.normalize(
            _encode_flat_ids_zgod(encoder_cpu, s_ids, pad_id, torch.device("cpu"), use_bf16=False)
            .detach()
            .cpu()
            .float(),
            p=2,
            dim=-1,
            eps=1e-6,
        )[torch.tensor([t_map[t] for t in pred_txts], dtype=torch.long)]

        raw_bank_400 = (
            torch.cat([u_ref_raw_400, extra_distractors], dim=0)
            if extra_distractors.numel() > 0
            else u_ref_raw_400
        )
        wht_bank_400 = (
            torch.cat([u_ref_wht_400, extra_distractors], dim=0)
            if extra_distractors.numel() > 0
            else u_ref_wht_400
        )
        b_cur["pool64_sem_r1"] = (
            torch.bmm(raw_bank_400[sub_pool_400], u_gen_s.unsqueeze(-1)).squeeze(-1).argmax(dim=-1)
            == 0
        ).float()

        src_c = cont_178_by_arm[aname] if cont_178_by_arm[aname] is not None else snapped_178_by_arm[aname]
        c_means = torch.stack(
            [
                F.normalize(torch.stack(r["ans_u_trace"], dim=0).float().mean(dim=0), p=2, dim=-1, eps=1e-6)
                if r["ans_u_trace"]
                else F.normalize(r["u_ctx"].float(), p=2, dim=-1, eps=1e-6)
                for r in src_c
            ],
            dim=0,
        )
        b_cur["pool64_latent_sem_r1"] = (
            torch.bmm(wht_bank_400[sub_pool_400], c_means.unsqueeze(-1)).squeeze(-1).argmax(dim=-1)
            == 0
        ).float()
        cl_178_bundles[aname] = b_cur

    suite1_full178 = {
        "Bucket_Grounded": {
            a: summarize_closed_loop_on_slice(cl_178_bundles[a], local_all_idx)
            for a in ARM_NAMES_ALL
        },
        "Sub_EntityExtraction": {
            a: summarize_closed_loop_on_slice(cl_178_bundles[a], local_ent_idx)
            for a in ARM_NAMES_ALL
        },
        "Sub_MathLogic": {
            a: summarize_closed_loop_on_slice(cl_178_bundles[a], local_math_idx)
            for a in ARM_NAMES_ALL
        },
    }

    # 6. Suite 1A + Suite 2 + Suite 3 — Direct `T2_OracleGT_B1` Real Text Decoding!
    # Select ALL `Sub_EntityExtraction` (`N=46`) + deterministic `32` `Sub_MathLogic` turns
    chosen_local_math = local_math_idx[: min(eff_n_math_t2, len(local_math_idx))]
    t2_s1_local_indices = local_ent_idx + chosen_local_math
    t2_s1_global_indices = [val_grounded_global_idx[i] for i in t2_s1_local_indices]
    t2_s1_items = [val_grd_items[i] for i in t2_s1_local_indices]
    n_s1_ent = len(local_ent_idx)

    showcases_6 = select_suite3_showcases_6(val_recs_400, val_cls_400)

    # Encode Suite 2 MultiHop-32 GT & Distractor vectors for 2-candidate latent R@1 + B1a/B2a prefills
    mh_gt_ids, _ = pack_id_sequences(
        [encode_raw_char_ids(it["gt_text"], tokenizer, max_len=96, from_tail=False) or [unk_id] for it in unseen_multihop_32],
        max_len=96,
        pad_id=pad_id,
    )
    mh_dt_ids, _ = pack_id_sequences(
        [encode_raw_char_ids(it["distractor_text"], tokenizer, max_len=96, from_tail=False) or [unk_id] for it in unseen_multihop_32],
        max_len=96,
        pad_id=pad_id,
    )
    mh_pr_ids, _ = pack_id_sequences(
        [encode_raw_char_ids(it["prompt"], tokenizer, max_len=96, from_tail=False) or [unk_id] for it in unseen_multihop_32],
        max_len=96,
        pad_id=pad_id,
    )
    u_mh_gt_wht = F.normalize(
        planner_frozen.whitener.whiten_unit(
            _encode_flat_ids_zgod(encoder, mh_gt_ids, pad_id, device, use_bf16=False)
        )
        .detach()
        .cpu()
        .float(),
        p=2,
        dim=-1,
        eps=1e-6,
    )
    u_mh_dt_wht = F.normalize(
        planner_frozen.whitener.whiten_unit(
            _encode_flat_ids_zgod(encoder, mh_dt_ids, pad_id, device, use_bf16=False)
        )
        .detach()
        .cpu()
        .float(),
        p=2,
        dim=-1,
        eps=1e-6,
    )
    u_mh_pr_wht = F.normalize(
        planner_frozen.whitener.whiten_unit(
            _encode_flat_ids_zgod(encoder, mh_pr_ids, pad_id, device, use_bf16=False)
        )
        .detach()
        .cpu()
        .float(),
        p=2,
        dim=-1,
        eps=1e-6,
    )

    s1_t2_rows_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    s2_mh_rows_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    s3_sc_rows_by_arm: Dict[str, List[Dict[str, Any]]] = {}

    for ref_arm in ("Ref_B1a_PromptSim_1NN", "Ref_B2a_CopyPrompt"):
        s1_t2_rows_by_arm[ref_arm] = [snapped_178_by_arm[ref_arm][i] for i in t2_s1_local_indices]
        mh_prefills = [{"u_ctx": u_mh_pr_wht[i : i + 1]} for i in range(len(unseen_multihop_32))]
        s2_mh_rows_by_arm[ref_arm] = run_b1a_or_b2a_items(
            ref_arm,
            unseen_multihop_32,
            mh_prefills,
            tr_micro_bucket,
            tr_mic_meta,
            max_ans_total_beats=4,
        )

    for aname, mod in neural_models.items():
        t_dec = time.perf_counter()
        # Combine Suite 1A + Suite 2 + Suite 3 into a single batched T2 pass per arm for speed!
        combined_t2_items = list(t2_s1_items) + list(unseen_multihop_32) + list(showcases_6)
        decoded_all = decode_items_with_t2_batched(
            arm_name=aname,
            model_or_planner=mod,
            items=combined_t2_items,
            left_bundle_t2=left_bundle_t2,
            encoder=encoder,
            tokenizer=tokenizer,
            thresholds=thresholds,
            batch_size=eff_t2_bs,
            k_simplex_candidates=eff_k_cands,
            num_rounds=eff_num_rounds,
            ode_steps_per_round=eff_ode_steps,
            flow_steps=eff_flow_steps,
            max_think_beats=2 if is_smoke else 4,
            max_ans_sentences=1 if is_smoke else 3,
            max_ans_beats_per_sent=2 if is_smoke else 4,
            max_ans_total_beats=2 if is_smoke else 8,
            max_canvas_len=None if is_smoke else 16,
            seed=int(args.seed),
        )
        n1 = len(t2_s1_items)
        n2 = len(unseen_multihop_32)
        s1_t2_rows_by_arm[aname] = decoded_all[:n1]
        s2_mh_rows_by_arm[aname] = decoded_all[n1 : n1 + n2]
        s3_sc_rows_by_arm[aname] = decoded_all[n1 + n2 :]
        print(
            f"[T2 Decode:{aname:24s}] decoded {len(combined_t2_items)} turns in "
            f"{time.perf_counter() - t_dec:.1f}s",
            flush=True,
        )

    # Verify zero #098 base mutation (Graveyard #120)
    left_brain_base_diff = _max_base_param_abs_diff(ladder_broca, base_snap_t2)
    if left_brain_base_diff != 0.0:
        raise RuntimeError(
            f"Graveyard #120 violation: #098 base weights drifted by {left_brain_base_diff}!"
        )
    frozen_max_diff = compute_weights_max_abs_diff(planner_frozen, frozen_snapshot)
    if frozen_max_diff != 0.0:
        raise RuntimeError(f"Arm_Frozen_v63 mutated! max_abs_diff={frozen_max_diff}")

    # 7. Score Suite 1A (`Sub_EntityExtraction`, `Sub_MathLogic_32`, `Combined_Grounded_78`) & Suite 2
    suite1_t2_summary: Dict[str, Dict[str, Any]] = {
        "Sub_EntityExtraction": {},
        "Sub_MathLogic_32": {},
        "Combined_Grounded_78": {},
    }
    s1_ent_pt_by_arm: Dict[str, Dict[str, torch.Tensor]] = {}

    ent_global_indices = t2_s1_global_indices[:n_s1_ent]
    math_global_indices = t2_s1_global_indices[n_s1_ent:]

    for aname in ARM_NAMES_ALL:
        rows_all = s1_t2_rows_by_arm[aname]
        ev_ent = evaluate_t2_grounded_text_rows(
            rows=rows_all[:n_s1_ent],
            val_global_indices=ent_global_indices,
            classifications_400=val_cls_400,
            encoder_cpu=encoder_cpu,
            tokenizer=tokenizer,
            u_ref_raw_400=u_ref_raw_400,
            pool64_indices_400=pool64_indices_400,
            extra_raw_distractors=extra_distractors,
        )
        ev_math = evaluate_t2_grounded_text_rows(
            rows=rows_all[n_s1_ent:],
            val_global_indices=math_global_indices,
            classifications_400=val_cls_400,
            encoder_cpu=encoder_cpu,
            tokenizer=tokenizer,
            u_ref_raw_400=u_ref_raw_400,
            pool64_indices_400=pool64_indices_400,
            extra_raw_distractors=extra_distractors,
        )
        ev_comb = evaluate_t2_grounded_text_rows(
            rows=rows_all,
            val_global_indices=t2_s1_global_indices,
            classifications_400=val_cls_400,
            encoder_cpu=encoder_cpu,
            tokenizer=tokenizer,
            u_ref_raw_400=u_ref_raw_400,
            pool64_indices_400=pool64_indices_400,
            extra_raw_distractors=extra_distractors,
        )
        suite1_t2_summary["Sub_EntityExtraction"][aname] = ev_ent["summary"]
        suite1_t2_summary["Sub_MathLogic_32"][aname] = ev_math["summary"]
        suite1_t2_summary["Combined_Grounded_78"][aname] = ev_comb["summary"]
        s1_ent_pt_by_arm[aname] = ev_ent["per_turn"]

    # Paired bootstrap CIs for Suite 1
    suite1_paired_cis: Dict[str, Any] = {}
    for p_idx, (p_tag, arm_a, arm_b) in enumerate(
        (
            ("Arm_FineSpan_Comp_minus_Arm_Coarse_v63_Control", "Arm_FineSpan_Comp", "Arm_Coarse_v63_Control"),
            ("Arm_FineSpan_Comp_minus_Arm_Frozen_v63", "Arm_FineSpan_Comp", "Arm_Frozen_v63"),
            ("Arm_FineSpan_Comp_minus_Ref_B1a", "Arm_FineSpan_Comp", "Ref_B1a_PromptSim_1NN"),
            ("Arm_Coarse_v63_Control_minus_Arm_Frozen_v63", "Arm_Coarse_v63_Control", "Arm_Frozen_v63"),
        )
    ):
        pta = s1_ent_pt_by_arm[arm_a]
        ptb = s1_ent_pt_by_arm[arm_b]
        if pta and "grd_tot" in pta and int(pta["grd_tot"].numel()) > 0:
            v_mask = pta["grd_tot"] > 0.5
            ra = torch.where(v_mask, pta["grd_hits"] / pta["grd_tot"].clamp(min=1.0), torch.zeros_like(pta["grd_hits"]))
            rb = torch.where(v_mask, ptb["grd_hits"] / ptb["grd_tot"].clamp(min=1.0), torch.zeros_like(ptb["grd_hits"]))
            ci_ent = paired_bootstrap_delta(ra[v_mask], rb[v_mask], n_boot=eff_n_boot, seed=int(args.seed) + p_idx * 17)
            ci_p64 = paired_bootstrap_delta(
                pta["pool64_sem_r1_text"],
                ptb["pool64_sem_r1_text"],
                n_boot=eff_n_boot,
                seed=int(args.seed) + p_idx * 17 + 1,
            )
        else:
            ci_ent = paired_bootstrap_delta(torch.zeros((0,)), torch.zeros((0,)), n_boot=eff_n_boot, seed=42)
            ci_p64 = ci_ent

        ci_lat178 = paired_bootstrap_delta(
            cl_178_bundles[arm_a]["pool64_latent_sem_r1"],
            cl_178_bundles[arm_b]["pool64_latent_sem_r1"],
            n_boot=eff_n_boot,
            seed=int(args.seed) + p_idx * 17 + 2,
        )
        suite1_paired_cis[p_tag] = {
            "sub_ent_grounded_ent_text": ci_ent,
            "sub_ent_pool64_text": ci_p64,
            "grounded178_latent_pool64": ci_lat178,
        }

    suite2_mh32_summary: Dict[str, Any] = {}
    for aname in ARM_NAMES_ALL:
        ev_mh = evaluate_unseen_multihop_32_rows(
            rows=s2_mh_rows_by_arm[aname],
            multihop_items=unseen_multihop_32,
            u_gt_wht=u_mh_gt_wht,
            u_dist_wht=u_mh_dt_wht,
        )
        suite2_mh32_summary[aname] = ev_mh["summary"]
        ms = ev_mh["summary"]
        print(
            f"[Suite2 MultiHop-32] {aname:24s} | TargetStateAcc={_fmt_pct(ms['target_state_acc'])} "
            f"QueriedEnt={_fmt_pct(ms['queried_entity_preserved_rate'])} "
            f"DistLeak={_fmt_pct(ms['distractor_leak_rate'])} "
            f"ExactRoute={_fmt_pct(ms['exact_hop_route_acc'])}",
            flush=True,
        )

    suite3_combined: List[Dict[str, Any]] = []
    for idx_sc, sc in enumerate(showcases_6):
        f_sp, _ = split_prompt_into_fine_spans(
            str(sc["prompt"]),
            max_span_chars=int(args.max_fine_span_chars),
            max_fine_spans=int(args.max_fine_spans),
        )
        arms_entry: Dict[str, Any] = {}
        for aname in NEURAL_ARM_NAMES:
            r_sc = s3_sc_rows_by_arm[aname][idx_sc]
            arms_entry[aname] = {
                "answer_text": str(r_sc["answer_text"]),
                "spoken_beats": list(r_sc["spoken_beats"]),
                "n_beats": int(r_sc["n_beats"]),
                "mean_rt_cos": float(r_sc["mean_rt_cos"]),
                "brick_traces": list(r_sc.get("brick_traces") or []),
            }
        suite3_combined.append(
            {
                "tag": str(sc["tag"]),
                "title": str(sc["title"]),
                "prompt": str(sc["prompt"]),
                "gt_text": str(sc["gt_text"]),
                "fine_spans": f_sp,
                "arms": arms_entry,
            }
        )

    verdict = compute_finespan_verdict(
        suite1_t2=suite1_t2_summary,
        suite1_full178=suite1_full178,
        suite2_mh32=suite2_mh32_summary,
    )
    total_elapsed = float(time.perf_counter() - t_start)

    report: Dict[str, Any] = {
        "meta": {
            "task_id": "v63_fine_span_compositional_readout_probe_157",
            "device": str(device),
            "smoke": bool(is_smoke),
            "seed": int(args.seed),
            "steps": int(eff_steps),
            "batch_size": int(eff_bs),
            "lr_base": float(args.lr_base),
            "lr_adapter": float(args.lr_adapter),
            "n_train_human_grounded": len(train_human_grounded),
            "n_train_synth_chains": len(synth_train_600),
            "n_val_grounded": len(val_grounded_recs),
            "n_val_sub_entity": len(local_ent_idx),
            "n_val_sub_math": len(local_math_idx),
            "n_unseen_multihop_val": len(unseen_multihop_32),
            "entity_overlap": int(disjoint_info["entity_overlap"]),
            "prompt_overlap": int(disjoint_info["prompt_overlap"]),
            "frozen_v63_max_abs_diff": float(frozen_max_diff),
            "left_brain_base_max_abs_diff": float(left_brain_base_diff),
            "total_elapsed_s": total_elapsed,
        },
        "verdict": verdict,
        "training": {
            "Arm_Coarse_v63_Control": train_info_coarse,
            "Arm_FineSpan_Comp": train_info_finespan,
        },
        "suite1_t2_text_grounded": suite1_t2_summary,
        "suite1_full178_continuity": suite1_full178,
        "suite1_paired_cis": suite1_paired_cis,
        "suite2_unseen_multihop_32": suite2_mh32_summary,
        "suite3_showcases_6": suite3_combined,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "v63_finespan_report.json")
    md_path = os.path.join(args.out_dir, "v63_finespan_report.md")
    _atomic_write_json(json_path, report)
    _atomic_write_text(md_path, format_finespan_markdown_report(report))

    print(
        f"[Probe157 DONE] elapsed={total_elapsed:.1f}s | verdict={verdict['verdict_code']} | "
        f"report={md_path}",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_probe(args)


if __name__ == "__main__":
    main()
