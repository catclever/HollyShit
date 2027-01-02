"""Fine-Span Bi-GatedDeltaNet Reader & Multi-Span Compositional 1024-D Readout (Task #157).

Upgrades Phase 5 v6.3 Right-Brain prompt reading and answer beat composition from coarse
17..40-token clause vibes + 1-clause pointer to:
  1. `split_prompt_into_fine_spans`:
     Deterministic atomic fine-span segmenter (`<= 10` CJK chars / `max_fine_spans = 32`)
     splitting on punctuation/quotes/brackets and relational/structural cues while keeping
     `[CJK prefix + ASCII identifier]` (`节点Orion`, `网关Lyra`), `[number + unit]`
     (`12吨`, `48吨`, `10顶`, `5个孤儿院`), and short clauses (`美好的春天`,
     `小草从地里钻出来`) intact.
  2. `BiDeltaNetFineSpanReader`:
     2-layer forward + 2-layer backward `GatedDeltaNetStreamV6` (`ZERO` slot `pos_emb`,
     Graveyard `#040`) interleaved with metric-preserving `1024-D` entity-bridge sweeps
     (`#109b`), producing directional contextualized `h_span` (`Orion -> Lyra` !=
     `Lyra -> Orion`) and query-attended summary `h_bi_ctx` over read-only turn-start
     prompt spans (`#039`).
  3. `MultiSpanCompositionalHeadV1` (`K_pick = 3`):
     Multi-slot compositional readout scoring fine spans via content+relational attention
     PLUS zero-shot `1024-D` cosine (`#109b`) with per-head `<NULL>` sink logits,
     sphere-normalized straight-through top-1 span selection (`#040`), soft cross-beat
     `span_usage_accum`, bounded discourse-glue residual `g_glue <= 0.35`, smooth
     all-`<NULL>` fallback to `u_gen_base`, exact `P1 v3` `z_raw` preservation on
     single-brick verbatim extractions, and `pack_selected_spans_for_t2_a_ids` packing
     ONLY the `1..3` selected fine spans into `T2_OracleGT_B1` `a_ids`.

Graveyard compliance:
  - `#039`: Strictly read-only turn-start prompt fine-span bank; self-generated beats
    never enter the copyable span pool.
  - `#040`: ZERO slot `pos_emb` anywhere in `BiDeltaNetFineSpanReader` or
    `MultiSpanCompositionalHeadV1`; `u_soft` normalized onto unit sphere (`u_soft_unit`)
    BEFORE straight-through top-1 swap.
  - `#109b` / `#111`: Zero-shot unseen entity matching & cross-clause entity bridging in
    frozen `1024-D` `P1 v3` whitened unit space.
  - `#120` / `#148`: Decodes beats (`<= 16..20` chars) strictly via frozen `#098` +
    `T2_OracleGT_B1` without mutating `#098` base weights or `whitener` buffers.
  - `#131` / `#139`: Strictly FP32/FP16 MPS-safe (ZERO `float64`/`.double()`, ZERO
    `.index_copy_()`, ZERO coupled `.to(device=..., dtype=...)`, ZERO unconditional
    `non_blocking=True`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.phase4_v4_anchor_flow_cuda import AnchorV4ChunkLengthPredictor
from model.phase4_v43_simplex_flow_cuda import SimplexFlowBrocaV43
from model.phase4_v43_utf8_utils import sample_simplex_best_of_k_p1
from model.phase5_v6_reasoning_deltanet import (
    GatedDeltaNetStreamV6,
    MPSafeLayerNorm,
    Phase5V6ReasoningPlanner,
    PromptCrossReadoutV6,
    PureZGodWhitenerV5,
    SoftTurnSpokenSubspaceDeflatorV6,
    _balanced_bce_with_logits,
    _cast_for_mod,
    _fp32_guard,
)

__all__ = [
    "FineSpanTokenPool",
    "split_prompt_into_fine_spans",
    "compute_greedy_oracle_multispan_targets",
    "build_fine_span_token_pool",
    "pack_selected_spans_for_t2_a_ids",
    "BiDeltaNetFineSpanReader",
    "MultiSpanCompositionalHeadV1",
    "FineSpanCompositionalPlannerV1",
]


# ---------------------------------------------------------------------------
# 1. Deterministic Fine-Grained Atomic Prompt Span Segmenter
# ---------------------------------------------------------------------------

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_IDENT_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+\-]*")
_CLEAN_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_\.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?(?![A-Za-z0-9_\.])"
)

# Protected atomic spans inside a clause that must NEVER be sliced mid-token:
#   1) Optional 1-2 CJK noun prefix + ASCII identifier (`节点Orion`, `网关Lyra`, `缓存Vega`)
#   2) Number (with optional thousands/decimal/% sign) + optional 1-4 CJK unit/noun (`12吨`, `5个孤儿院`, `10顶`)
#   3) Contiguous ASCII words/numbers (`Orion`, `routes`, `10,000`, `1.5`)
_PROTECTED_SPAN_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"[\u4e00-\u9fff]{0,2}[A-Za-z][A-Za-z0-9_+\-]*"),
    re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?[\u4e00-\u9fff]{0,4}"),
    re.compile(r"[A-Za-z0-9_+\-\.]+"),
)

# Punctuation/quote/bracket splitter that preserves numeric commas (`10,000`) and decimals (`1.5`)
_FINE_PUNCT_SPLIT_RE = re.compile(
    r"[，。；;：:？！?!、“”\"‘’'()（）【】\[\]《》\n\r\t]+"
    r"|(?<!\d),(?!\d)"
    r"|(?<!\d)\.(?!\d)"
)

_PRIMARY_SENT_SPLIT_RE = re.compile(r"([。！？!?\n；;]+)")

_QUERY_CLAUSE_CUE_RE = re.compile(
    r"(?:请问|请追踪|请汇报|请查询|请核实|请改写|请说明|请简要|请解释|请分析|请列举|请介绍|请概述|"
    r"对下列|输出所有|提取出|什么是|为什么|如何|怎么|怎样|哪一种|哪种|何种|是多少|需要几|有多少|"
    r"多少顶|几小时|几个|"
    r"what\s+is|what\s+are|how\s+does|how\s+do|how\s+can|how\s+to|how\s+many|how\s+much|"
    r"why\s+is|why\s+do|which\s+|explain\s+|describe\s+)",
    re.IGNORECASE,
)

# Leading interrogative markers split cleanly off the front of long query clauses
_LEADING_QUERY_PREFIXES: Tuple[str, ...] = (
    "请简要说明",
    "请改写说明",
    "请问",
    "请追踪",
    "请汇报",
    "请查询",
    "请核实",
    "请说明",
    "请解释",
)

# Directional relational edge cues -> split into `[left, cue, right]` so `Bi-GatedDeltaNet`
# explicitly observes the directional edge token between source and target entities.
_BINARY_EDGE_CUES_ZH: Tuple[str, ...] = (
    "路由至",
    "转发至",
    "映射至",
    "连向",
    "连接",
    "指向",
    "调用",
)
_BINARY_EDGE_CUES_EN: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(routes\s+to|connects\s+to|points\s+to|calls)\b", re.IGNORECASE),
)

# Predicate cues -> split BEFORE the cue (`[subject, cue + value]`) when `cue + value` fits,
# keeping bricks like `状态为降级`, `状态为正常`, `指标为120` intact!
_PREDICATE_VALUE_CUES_ZH: Tuple[str, ...] = (
    "初版指标为",
    "指标调整为",
    "最终处于",
    "目前处于",
    "总容量为",
    "状态为",
    "状态是",
    "指标为",
    "容量为",
    "负责",
    "处于",
)
_PREDICATE_VALUE_CUES_EN: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(status\s+is|value\s+is)\b", re.IGNORECASE),
)

# Overflow sub-splitting cues ONLY invoked when a clause still exceeds `max_span_chars`
_OVERFLOW_BOUNDARY_CUES_ZH: Tuple[str, ...] = (
    "同时",
    "如果",
    "并且",
    "而且",
    "然后",
    "随后",
    "但是",
    "其中",
    "以及",
    "多制作",
    "少制作",
    "制作的数量",
    "并发送到",
    "发送了",
    "制作了",
    "需要",
    "开始",
    "分配",
    "并",
    "而",
    "是",
)


def _has_cjk(text: str) -> bool:
    return bool(_CJK_CHAR_RE.search(text))


def _effective_span_limit(text: str, max_span_chars: int) -> int:
    if _has_cjk(text):
        return max(4, int(max_span_chars))
    return max(16, int(max_span_chars) * 2 + 4)


def _compute_protected_interior_positions(text: str) -> set[int]:
    """Return string cut indices `0 < idx < len(text)` that fall INSIDE an atomic protected span."""
    n = len(text)
    blocked: set[int] = set()
    for pat in _PROTECTED_SPAN_PATTERNS:
        for m in pat.finditer(text):
            st, ed = int(m.start()), int(m.end())
            if (ed - st) <= n:
                for pos in range(max(1, st + 1), min(n, ed)):
                    blocked.add(pos)
    return blocked


def _split_overflow_segment(seg: str, max_span_chars: int) -> List[str]:
    """Recursively split an overlong segment at structural cues or safe non-protected boundaries."""
    s = seg.strip()
    if not s:
        return []
    lim = _effective_span_limit(s, max_span_chars)
    if len(s) <= lim:
        return [s]

    if not _has_cjk(s) and " " in s:
        words = [w for w in s.split(" ") if w]
        if len(words) >= 2:
            mid_w = max(1, len(words) // 2)
            left_s = " ".join(words[:mid_w]).strip()
            right_s = " ".join(words[mid_w:]).strip()
            if left_s and right_s:
                return _split_overflow_segment(left_s, max_span_chars) + _split_overflow_segment(
                    right_s, max_span_chars
                )

    blocked = _compute_protected_interior_positions(s)
    mid = len(s) / 2.0
    best_cut: Optional[int] = None
    best_dist = float("inf")

    # 1. Prefer structural/discourse boundary cues outside protected spans
    for cue in _OVERFLOW_BOUNDARY_CUES_ZH:
        start_search = 0
        while True:
            pos = s.find(cue, start_search)
            if pos < 0:
                break
            cand_cuts = [pos, pos + len(cue)]
            for cut in cand_cuts:
                if 2 <= cut <= (len(s) - 2) and (cut not in blocked):
                    dist = abs(float(cut) - mid)
                    if dist < best_dist:
                        best_dist = dist
                        best_cut = cut
            start_search = pos + 1
        if best_cut is not None and best_dist <= max(3.0, 0.28 * float(len(s))):
            break

    # 2. Fallback: nearest safe non-protected character cut around `min(lim, mid)`
    if best_cut is None:
        target_pos = min(float(lim), mid)
        for cut in range(2, len(s) - 1):
            if cut not in blocked:
                dist = abs(float(cut) - target_pos)
                if dist < best_dist:
                    best_dist = dist
                    best_cut = cut

    # 3. Last-resort hard cut only if entire string is one giant protected token (> 2 * lim)
    if best_cut is None:
        if len(s) <= lim * 2:
            return [s]
        best_cut = lim

    left_part = s[:best_cut].strip()
    right_part = s[best_cut:].strip()
    if not left_part or not right_part:
        return [s]
    return _split_overflow_segment(left_part, max_span_chars) + _split_overflow_segment(
        right_part, max_span_chars
    )


def _split_relational_and_predicates(seg: str, max_span_chars: int) -> List[str]:
    """Split a punctuation-free clause around leading query prefixes, edge verbs, and predicates."""
    s = seg.strip()
    if not s:
        return []

    out_prefix: List[str] = []
    for q_pref in _LEADING_QUERY_PREFIXES:
        if s.startswith(q_pref) and (len(s) - len(q_pref)) >= 3:
            out_prefix.append(q_pref)
            s = s[len(q_pref) :].strip()
            break

    # 1. Binary relational edge cues (`节点Orion连向网关Lyra` -> `["节点Orion", "连向", "网关Lyra"]`)
    for edge_cue in _BINARY_EDGE_CUES_ZH:
        pos = s.find(edge_cue)
        if pos > 0 and (pos + len(edge_cue)) < len(s):
            left = s[:pos].strip()
            right = s[pos + len(edge_cue) :].strip()
            if left and right:
                return (
                    out_prefix
                    + _split_relational_and_predicates(left, max_span_chars)
                    + [edge_cue]
                    + _split_relational_and_predicates(right, max_span_chars)
                )

    for en_edge_re in _BINARY_EDGE_CUES_EN:
        m = en_edge_re.search(s)
        if m is not None and m.start() > 0 and m.end() < len(s):
            left = s[: m.start()].strip()
            cue_txt = m.group(0).strip()
            right = s[m.end() :].strip()
            if left and right:
                return (
                    out_prefix
                    + _split_relational_and_predicates(left, max_span_chars)
                    + [cue_txt]
                    + _split_relational_and_predicates(right, max_span_chars)
                )

    # 2. Predicate value cues (`网关Lyra状态为降级` -> `["网关Lyra", "状态为降级"]`)
    for pred_cue in _PREDICATE_VALUE_CUES_ZH:
        pos = s.find(pred_cue)
        if pos > 0 and (pos + len(pred_cue)) < len(s):
            subj = s[:pos].strip()
            pred_val = s[pos:].strip()
            if subj and pred_val:
                lim_pv = _effective_span_limit(pred_val, max_span_chars)
                if len(pred_val) <= lim_pv:
                    pred_parts = [pred_val]
                else:
                    val_only = s[pos + len(pred_cue) :].strip()
                    pred_parts = [pred_cue] + _split_overflow_segment(val_only, max_span_chars)
                return out_prefix + _split_overflow_segment(subj, max_span_chars) + pred_parts

    for en_pred_re in _PREDICATE_VALUE_CUES_EN:
        m = en_pred_re.search(s)
        if m is not None and m.start() > 0 and m.end() < len(s):
            subj = s[: m.start()].strip()
            pred_val = s[m.start() :].strip()
            if subj and pred_val:
                return (
                    out_prefix
                    + _split_overflow_segment(subj, max_span_chars)
                    + _split_overflow_segment(pred_val, max_span_chars)
                )

    return out_prefix + _split_overflow_segment(s, max_span_chars)


def split_prompt_into_fine_spans(
    prompt_text: str,
    max_span_chars: int = 10,
    max_fine_spans: int = 32,
) -> Tuple[List[str], List[int]]:
    """Deterministically segment `prompt_text` into `(fine_spans, span_roles)` (`<= max_span_chars`).

    Returns:
      - `fine_spans`: `List[str]` of length `1..max_fine_spans`
      - `span_roles`: `List[int]` where `0 = FACT/BODY` and `1 = QUERY`
    """
    raw = (prompt_text or "").strip()
    if not raw:
        return [" "], [0]

    # Reconstruct primary sentences with trailing delimiter so we accurately tag `0=FACT/BODY` vs `1=QUERY`
    parts = _PRIMARY_SENT_SPLIT_RE.split(raw)
    primary_clauses: List[Tuple[str, int]] = []
    idx = 0
    while idx < len(parts):
        body = parts[idx]
        delim = parts[idx + 1] if (idx + 1) < len(parts) else ""
        idx += 2
        if not body or not body.strip():
            continue
        is_q = (
            ("？" in delim)
            or ("?" in delim)
            or body.strip().endswith("？")
            or body.strip().endswith("?")
            or bool(_QUERY_CLAUSE_CUE_RE.search(body))
        )
        # Note: if a sentence contains quoted body text after an instruction colon (e.g. `val_198`),
        # split at quote boundaries first so quoted payload clauses stay `role = 0` (`FACT/BODY`)!
        if is_q and ("“" in body or '"' in body):
            q_split = re.split(r"([“”\"])", body)
            in_quote = False
            for qp in q_split:
                if qp in ("“", '"') and not in_quote:
                    in_quote = True
                    continue
                if qp in ("”", '"') and in_quote:
                    in_quote = False
                    continue
                if qp and qp.strip():
                    role_q = 0 if in_quote else (1 if bool(_QUERY_CLAUSE_CUE_RE.search(qp)) else 0)
                    primary_clauses.append((qp, role_q))
        else:
            primary_clauses.append((body, 1 if is_q else 0))

    fine_spans: List[str] = []
    span_roles: List[int] = []

    for clause_txt, role_id in primary_clauses:
        sub_clauses = [c.strip() for c in _FINE_PUNCT_SPLIT_RE.split(clause_txt) if c and c.strip()]
        for sub_c in sub_clauses:
            bricks = _split_relational_and_predicates(sub_c, max_span_chars=int(max_span_chars))
            for br in bricks:
                b_clean = br.strip()
                if b_clean:
                    fine_spans.append(b_clean)
                    span_roles.append(int(role_id))

    if not fine_spans:
        return [raw[: max(1, int(max_span_chars))]], [0]

    cap = max(1, int(max_fine_spans))
    if len(fine_spans) > cap:
        # Preserve trailing [QUERY] spans at the tail so long prompts never lose their question!
        tail_keep = min(8, cap // 3)
        head_keep = cap - tail_keep
        fine_spans = fine_spans[:head_keep] + fine_spans[-tail_keep:]
        span_roles = span_roles[:head_keep] + span_roles[-tail_keep:]

    return fine_spans, span_roles


# ---------------------------------------------------------------------------
# 2. Self-Derived Greedy Oracle Multi-Span Alignment Matcher (Zero External LLM)
# ---------------------------------------------------------------------------

_ORACLE_GLUE_STOP_CHARS = set(
    "的了是在有和与及或而并把被让给向从到对为以于之其这那个些种每很更最都也还就才又再只不没无非吗呢吧啊呀哦"
    "请问何什怎哪几，。；：？！、“”‘’()（）【】[] \t\n"
)


def _extract_weighted_match_units(text: str) -> Tuple[Dict[str, float], set[str], set[str]]:
    """Extract `(unit_weights, ascii_entities, math_num_keys)` for greedy oracle brick matching."""
    s = (text or "").strip()
    weights: Dict[str, float] = {}
    ascii_ents: set[str] = set()
    num_keys: set[str] = set()
    if not s:
        return weights, ascii_ents, num_keys

    for m in _ASCII_IDENT_RE.finditer(s):
        tok = m.group(0).lower()
        if len(tok) >= 2:
            key = f"en:{tok}"
            weights[key] = max(weights.get(key, 0.0), 3.5)
            ascii_ents.add(tok)

    for m in _CLEAN_NUM_RE.finditer(s):
        raw_n = m.group(0).replace(",", "").strip()
        if raw_n:
            is_pct = raw_n.endswith("%")
            try:
                val = float(raw_n[:-1] if is_pct else raw_n)
                n_key = f"{round(val, 6):g}" + ("%" if is_pct else "")
                u_key = f"num:{n_key}"
                weights[u_key] = max(weights.get(u_key, 0.0), 3.2)
                num_keys.add(n_key)
            except ValueError:
                pass

    cjk_chars: List[str] = [ch for ch in s if "\u4e00" <= ch <= "\u9fff"]
    for idx, ch in enumerate(cjk_chars):
        w_ch = 0.12 if (ch in _ORACLE_GLUE_STOP_CHARS) else 1.0
        c_key = f"zh1:{ch}"
        weights[c_key] = weights.get(c_key, 0.0) + w_ch
        if idx + 1 < len(cjk_chars):
            c2 = cjk_chars[idx + 1]
            if (ch not in _ORACLE_GLUE_STOP_CHARS) and (c2 not in _ORACLE_GLUE_STOP_CHARS):
                bg_key = f"zh2:{ch}{c2}"
                weights[bg_key] = max(weights.get(bg_key, 0.0), 1.25)

    return weights, ascii_ents, num_keys


def compute_greedy_oracle_multispan_targets(
    fine_spans: Sequence[str],
    span_roles: Sequence[int],
    target_beat_text: str,
    k_pick: int = 3,
    null_index: Optional[int] = None,
    span_u: Optional[torch.Tensor] = None,
    u_gt_beat: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Greedily match up to `k_pick` prompt fine spans against `target_beat_text`.

    Assigns `eff_null` (`len(fine_spans)` by default, or `null_index` such as `-1` for
    trim-invariant caching) to unused heads when `0, 1,` or `2` spans suffice.
    """
    m_f = len(fine_spans)
    eff_null = m_f if null_index is None else int(null_index)
    k_max = max(1, int(k_pick))

    tgt_clean = (target_beat_text or "").strip()
    if m_f == 0 or not tgt_clean:
        return {
            "target_indices": [eff_null] * k_max,
            "picked_spans": [],
            "n_picked": 0,
            "coverage": 0.0,
            "needs_glue": 0.5,
        }

    tgt_units, tgt_ascii, tgt_nums = _extract_weighted_match_units(tgt_clean)
    tgt_total_w = sum(tgt_units.values())
    if tgt_total_w <= 1e-6:
        return {
            "target_indices": [eff_null] * k_max,
            "picked_spans": [],
            "n_picked": 0,
            "coverage": 0.0,
            "needs_glue": 0.5,
        }

    span_unit_list: List[Dict[str, float]] = []
    span_ascii_list: List[set[str]] = []
    span_num_list: List[set[str]] = []
    fact_ascii_union: set[str] = set()
    fact_num_union: set[str] = set()
    has_fact_spans = any(int(r) == 0 for r in span_roles[:m_f])

    for j in range(m_f):
        su, sa, sn = _extract_weighted_match_units(fine_spans[j])
        span_unit_list.append(su)
        span_ascii_list.append(sa)
        span_num_list.append(sn)
        if int(span_roles[j]) == 0:
            fact_ascii_union |= sa
            fact_num_union |= sn

    use_cos = (
        span_u is not None
        and u_gt_beat is not None
        and span_u.ndim == 2
        and int(span_u.size(0)) >= m_f
    )
    if use_cos:
        span_u_f = F.normalize(span_u[:m_f].detach().cpu().float(), p=2, dim=-1, eps=1e-6)
        u_gt_f = F.normalize(u_gt_beat.detach().cpu().float().reshape(-1), p=2, dim=-1, eps=1e-6)
        u_accum = torch.zeros_like(u_gt_f)
        cur_cos = 0.0
    else:
        span_u_f = None
        u_gt_f = None
        u_accum = None
        cur_cos = 0.0

    covered_keys: set[str] = set()
    picked_indices: List[int] = []

    for _step in range(k_max):
        best_j = -1
        best_score = -1.0

        for j in range(m_f):
            if j in picked_indices:
                continue
            role_j = int(span_roles[j]) if j < len(span_roles) else 0
            sa_j = span_ascii_list[j]
            sn_j = span_num_list[j]

            # Exclude interrogative [QUERY] spans whenever [FACT/BODY] spans exist, unless the
            # query span carries a target entity/number absent from all [FACT/BODY] spans.
            if has_fact_spans and role_j == 1:
                unique_q_ent = ((sa_j & tgt_ascii) - fact_ascii_union) or (
                    (sn_j & tgt_nums) - fact_num_union
                )
                if not unique_q_ent:
                    continue

            # Hard guard against false-positive ASCII identifiers or numbers (`Draco`, `12` != `48`)
            if (sa_j - tgt_ascii) or (sn_j - tgt_nums):
                continue

            su_j = span_unit_list[j]
            span_w = sum(su_j.values())
            if span_w <= 0.25:
                continue

            new_gain = 0.0
            for uk, uw in su_j.items():
                if (uk in tgt_units) and (uk not in covered_keys):
                    new_gain += min(uw, tgt_units[uk])

            marg_prec = new_gain / max(span_w, 1e-6)
            marg_rec = new_gain / max(tgt_total_w, 1e-6)

            cos_gain = 0.0
            if use_cos and span_u_f is not None and u_gt_f is not None and u_accum is not None:
                cand_u = F.normalize(u_accum + span_u_f[j], p=2, dim=-1, eps=1e-6)
                cand_cos = float((cand_u * u_gt_f).sum().item())
                cos_gain = cand_cos - cur_cos

            # Require substantive newly-covered lexical units with clean span precision
            exact_sub = (fine_spans[j].strip() in tgt_clean) and (len(fine_spans[j].strip()) >= 2)
            passes_lexical = (new_gain >= 1.5 and marg_prec >= 0.45) or (
                exact_sub and new_gain >= 1.0 and marg_prec >= 0.60
            )
            if not passes_lexical:
                continue

            marg_f1 = (2.0 * marg_prec * marg_rec) / max(marg_prec + marg_rec, 1e-6)
            score = marg_f1 + 0.35 * marg_prec + (0.12 * max(0.0, cos_gain))
            if exact_sub:
                score += 0.15
            if score > best_score:
                best_score = score
                best_j = j

        if best_j < 0:
            break

        picked_indices.append(best_j)
        for uk in span_unit_list[best_j].keys():
            if uk in tgt_units:
                covered_keys.add(uk)
        if use_cos and span_u_f is not None and u_gt_f is not None and u_accum is not None:
            u_accum = u_accum + span_u_f[best_j]
            cur_cos = float((F.normalize(u_accum, p=2, dim=-1, eps=1e-6) * u_gt_f).sum().item())

    covered_w = sum(tgt_units[k] for k in covered_keys if k in tgt_units)
    coverage = min(1.0, float(covered_w / max(tgt_total_w, 1e-6)))

    # Verbatim single-brick extraction (`小草从地里钻出来`) needs zero discourse glue (`0.0`);
    # multi-brick or glue-framed answers (`因此节点Orion最终处于降级状态`) need glue (`1.0`).
    if len(picked_indices) == 1 and (
        coverage >= 0.88 or fine_spans[picked_indices[0]].strip() == tgt_clean.strip("。，；！？!? ")
    ):
        needs_glue = 0.0
    elif len(picked_indices) >= 1 and coverage < 0.88:
        needs_glue = 1.0
    elif len(picked_indices) >= 2:
        needs_glue = 0.65
    else:
        needs_glue = 0.5

    padded_targets = list(picked_indices[:k_max]) + [eff_null] * max(0, k_max - len(picked_indices))
    return {
        "target_indices": padded_targets,
        "picked_spans": [fine_spans[j] for j in picked_indices],
        "n_picked": len(picked_indices),
        "coverage": coverage,
        "needs_glue": float(needs_glue),
    }


# ---------------------------------------------------------------------------
# 3. Read-Only Turn-Start Fine-Span Token Pool & Targeted T2 `a_ids` Packer (#039)
# ---------------------------------------------------------------------------


@dataclass
class FineSpanTokenPool:
    """Immutable turn-start read-only fine-span pool (`#039` compliant)."""

    span_texts: List[List[str]]
    span_z_raw: torch.Tensor      # (B, M_f, d_z)
    span_z_wht: torch.Tensor      # (B, M_f, d_z)
    span_role: torch.Tensor       # (B, M_f) long
    span_valid: torch.Tensor      # (B, M_f) bool
    span_tokens: torch.Tensor     # (B, M_f, L_s, d_enc)
    span_ids: torch.Tensor        # (B, M_f, L_s) long
    span_tok_mask: torch.Tensor   # (B, M_f, L_s) bool
    source_tag: str = "turn_start_frozen"


@torch.no_grad()
def build_fine_span_token_pool(
    prompt_texts: Sequence[str],
    encoder: Any,
    tokenizer: Any,
    whitener: PureZGodWhitenerV5,
    device: torch.device,
    max_span_chars: int = 10,
    max_fine_spans: int = 32,
    max_span_tokens: int = 24,
    pad_token_id: Optional[int] = None,
    source_tag: str = "turn_start_frozen",
) -> FineSpanTokenPool:
    """Encode turn-start prompt fine spans into a read-only `FineSpanTokenPool` (`#039`)."""
    tag_norm = str(source_tag).strip().lower()
    if tag_norm == "self_generated" or ("self" in tag_norm and "gen" in tag_norm):
        raise ValueError(
            f"Graveyard #039 violation: self-generated history ({source_tag!r}) "
            "must NEVER enter FineSpanTokenPool!"
        )

    bsz = len(prompt_texts)
    pad_id = (
        int(getattr(tokenizer, "pad_token_id", 256))
        if pad_token_id is None
        else int(pad_token_id)
    )
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    d_z = int(whitener.d_z)
    d_enc = int(getattr(encoder, "d_model", d_z))
    max_l = max(1, int(max_span_tokens))

    all_span_texts: List[List[str]] = []
    all_span_roles: List[List[int]] = []
    all_span_ids: List[List[List[int]]] = []
    m_f_max = 1

    for p_txt in prompt_texts:
        f_spans, f_roles = split_prompt_into_fine_spans(
            p_txt, max_span_chars=max_span_chars, max_fine_spans=max_fine_spans
        )
        tok_list: List[List[int]] = []
        kept_texts: List[str] = []
        kept_roles: List[int] = []
        for sp_t, sp_r in zip(f_spans, f_roles):
            ids = [int(t) for t in tokenizer.encode(sp_t, add_special_tokens=False)[:max_l]]
            if not ids:
                ids = [unk_id]
            tok_list.append(ids)
            kept_texts.append(sp_t)
            kept_roles.append(int(sp_r))
        all_span_texts.append(kept_texts)
        all_span_roles.append(kept_roles)
        all_span_ids.append(tok_list)
        m_f_max = max(m_f_max, len(tok_list))

    span_ids = torch.full((bsz, m_f_max, max_l), pad_id, device=device, dtype=torch.long)
    span_tok_mask = torch.zeros((bsz, m_f_max, max_l), device=device, dtype=torch.bool)
    span_valid = torch.zeros((bsz, m_f_max), device=device, dtype=torch.bool)
    span_role = torch.zeros((bsz, m_f_max), device=device, dtype=torch.long)
    span_z_raw = torch.zeros((bsz, m_f_max, d_z), device=device, dtype=torch.float32)
    span_z_wht = torch.zeros((bsz, m_f_max, d_z), device=device, dtype=torch.float32)
    span_tokens = torch.zeros((bsz, m_f_max, max_l, d_enc), device=device, dtype=torch.float32)

    flat_coords: List[Tuple[int, int]] = []
    flat_seqs: List[List[int]] = []
    for b in range(bsz):
        for s_i, (ids, r_id) in enumerate(zip(all_span_ids[b], all_span_roles[b])):
            ln = min(len(ids), max_l)
            if ln <= 0:
                continue
            span_ids[b, s_i, :ln] = torch.tensor(ids[:ln], device=device, dtype=torch.long)
            span_tok_mask[b, s_i, :ln] = True
            span_valid[b, s_i] = True
            span_role[b, s_i] = int(r_id)
            flat_coords.append((b, s_i))
            flat_seqs.append(ids[:ln])

    if flat_coords:
        n_flat = len(flat_coords)
        flat_ids = torch.full((n_flat, max_l), pad_id, device=device, dtype=torch.long)
        flat_mask = torch.zeros((n_flat, max_l), device=device, dtype=torch.float32)
        for idx, seq in enumerate(flat_seqs):
            ln = len(seq)
            flat_ids[idx, :ln] = torch.tensor(seq, device=device, dtype=torch.long)
            flat_mask[idx, :ln] = 1.0

        for st in range(0, n_flat, 128):
            ed = min(st + 128, n_flat)
            out = encoder.encode_dual(
                flat_ids[st:ed],
                attention_mask=flat_mask[st:ed],
                return_hidden=True,
            )
            z_r = out["z_god"].float()
            z_w = whitener.whiten(z_r)
            h_t = out["h_tokens"].float() * flat_mask[st:ed].unsqueeze(-1)
            for loc_i, (b, s_i) in enumerate(flat_coords[st:ed]):
                span_z_raw[b, s_i] = z_r[loc_i]
                span_z_wht[b, s_i] = z_w[loc_i]
                span_tokens[b, s_i] = h_t[loc_i]

    return FineSpanTokenPool(
        span_texts=all_span_texts,
        span_z_raw=span_z_raw,
        span_z_wht=span_z_wht,
        span_role=span_role,
        span_valid=span_valid,
        span_tokens=span_tokens,
        span_ids=span_ids,
        span_tok_mask=span_tok_mask,
        source_tag=source_tag,
    )


@torch.no_grad()
def pack_selected_spans_for_t2_a_ids(
    picked_span_indices: Sequence[Sequence[int]],
    span_tokens: torch.Tensor,
    span_ids: torch.Tensor,
    span_tok_mask: torch.Tensor,
    span_valid: torch.Tensor,
    max_active_len: int = 96,
    pad_token_id: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ONLY the `1..3` non-null selected fine spans' `span_tokens` & `span_ids` for `T2_OracleGT_B1`.

    Guarantees:
      - Zero unselected/distractor spans leak into `a_ids`.
      - Duplicate indices within the same beat are deduplicated in head order `m = 0, 1, 2`.
      - All-`<NULL>` beats produce an empty `a_mask[b]` (`False` everywhere).
    """
    device = span_tokens.device
    bsz, m_f, _max_l, d_enc = span_tokens.shape
    max_act = max(1, int(max_active_len))

    valid_cpu = span_valid.detach().cpu().tolist()
    packed_toks: List[torch.Tensor] = []
    packed_ids: List[torch.Tensor] = []
    packed_lens: List[int] = []

    for b in range(bsz):
        picks_b = picked_span_indices[b] if b < len(picked_span_indices) else []
        seen_b: set[int] = set()
        row_toks: List[torch.Tensor] = []
        row_ids: List[torch.Tensor] = []
        running = 0
        for raw_idx in picks_b:
            s_idx = int(raw_idx)
            if s_idx < 0 or s_idx >= m_f or s_idx in seen_b:
                continue
            if not bool(valid_cpu[b][s_idx]):
                continue
            seen_b.add(s_idx)
            t_mask = span_tok_mask[b, s_idx]
            n_tok = int(t_mask.long().sum().item())
            if n_tok <= 0 or running >= max_act:
                continue
            take = min(n_tok, max_act - running)
            row_toks.append(span_tokens[b, s_idx][t_mask][:take])
            row_ids.append(span_ids[b, s_idx][t_mask][:take])
            running += take

        if row_toks:
            packed_toks.append(torch.cat(row_toks, dim=0))
            packed_ids.append(torch.cat(row_ids, dim=0))
            packed_lens.append(running)
        else:
            packed_toks.append(torch.zeros((0, d_enc), device=device, dtype=torch.float32))
            packed_ids.append(torch.zeros((0,), device=device, dtype=torch.long))
            packed_lens.append(0)

    eff_len = max(max(packed_lens, default=0), 1)
    a_tokens = torch.zeros((bsz, eff_len, d_enc), device=device, dtype=torch.float32)
    a_ids = torch.full((bsz, eff_len), int(pad_token_id), device=device, dtype=torch.long)
    a_mask = torch.zeros((bsz, eff_len), device=device, dtype=torch.bool)

    for b, ln in enumerate(packed_lens):
        if ln > 0:
            a_tokens[b, :ln] = packed_toks[b]
            a_ids[b, :ln] = packed_ids[b]
            a_mask[b, :ln] = True

    return a_tokens, a_ids, a_mask


# ---------------------------------------------------------------------------
# 4. Bidirectional GatedDeltaNet Fine-Span Reader (ZERO `pos_emb`, #040)
# ---------------------------------------------------------------------------


class BiDeltaNetFineSpanReader(nn.Module):
    """Causal + Anti-Causal `Bi-GatedDeltaNet` Fine-Span Reader with `1024-D` Entity Bridge.

    Graveyard `#040` / `#109b` invariants:
      - Strictly ZERO `pos_emb` over prompt span indices anywhere!
      - Sequential order & directional binding (`节点Orion -> 连向 -> 网关Lyra` vs
        `网关Lyra -> 连向 -> 节点Orion`) arise purely from the 2-layer forward
        `GatedDeltaNetStreamV6` and 2-layer backward `GatedDeltaNetStreamV6`.
      - Cross-clause multi-hop entity linking on unseen entities (`Orion -> Lyra -> 降级`)
        uses permutation-invariant `1024-D` unit-sphere cosine (`span_u @ span_u^T`) across
        `num_sweeps` recurrent message-passing sweeps.
    """

    def __init__(
        self,
        d_z: int = 1024,
        d_model: int = 512,
        num_layers: int = 2,
        num_heads: int = 8,
        d_k: int = 64,
        d_v: int = 64,
        d_role: int = 32,
        num_sweeps: int = 3,
    ) -> None:
        super().__init__()
        self.d_z = int(d_z)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.d_k = int(d_k)
        self.d_v = int(d_v)
        self.d_role = int(d_role)
        self.num_sweeps = max(1, int(num_sweeps))
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by num_heads={self.num_heads}"
            )
        self.d_attn_head = self.d_model // self.num_heads

        # ZERO pos_emb anywhere (#040)
        self.role_emb = nn.Embedding(2, self.d_role)  # 0=FACT/BODY, 1=QUERY
        in_dim = self.d_z + self.d_role + 1  # +1 for entity-agnostic 1024-D query-match scalar
        self.in_proj = nn.Sequential(
            MPSafeLayerNorm(in_dim),
            nn.Linear(in_dim, self.d_model),
            nn.SiLU(),
        )

        self.fwd_stream = GatedDeltaNetStreamV6(
            hidden_dim=self.d_model,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            d_k=self.d_k,
            d_v=self.d_v,
        )
        self.bwd_stream = GatedDeltaNetStreamV6(
            hidden_dim=self.d_model,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            d_k=self.d_k,
            d_v=self.d_v,
        )

        self.fuse_proj = nn.Sequential(
            MPSafeLayerNorm(2 * self.d_model),
            nn.Linear(2 * self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.bridge_proj = nn.Sequential(
            MPSafeLayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
        )
        # Sharp 1024-D entity-identity bridge temperature (~14.0)
        self.bridge_temp_param = nn.Parameter(
            torch.tensor(math.log(math.expm1(14.0)), dtype=torch.float32)
        )
        self.bridge_gate_logit = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))
        self.hop_probe = nn.Linear(self.d_model, 1)
        self.out_norm = MPSafeLayerNorm(self.d_model)

        # Position-free query-attended prompt summary `h_bi_ctx`
        self.ctx_q_norm = MPSafeLayerNorm(self.d_model)
        self.ctx_kv_norm = MPSafeLayerNorm(self.d_model)
        self.ctx_q_proj = nn.Linear(self.d_model, self.d_model)
        self.ctx_k_proj = nn.Linear(self.d_model, self.d_model)
        self.ctx_v_proj = nn.Linear(self.d_model, self.d_model)
        self.ctx_o_proj = nn.Linear(self.d_model, self.d_model)

        with torch.no_grad():
            nn.init.normal_(self.bridge_proj[1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.bridge_proj[1].bias)
            nn.init.normal_(self.ctx_o_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.ctx_o_proj.bias)

    def forward(
        self,
        span_u: torch.Tensor,
        span_role: torch.Tensor,
        span_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        bsz, m_f, _ = span_u.shape
        device = span_u.device
        if m_f == 0:
            return {
                "h_span": torch.zeros((bsz, 0, self.d_model), device=device, dtype=torch.float32),
                "h_bi_ctx": torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32),
                "span_rel_feats": torch.zeros((bsz, 0, 4), device=device, dtype=torch.float32),
                "u_query_anchor": torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32),
            }

        m_bool = (
            span_mask.to(device)
            if span_mask.dtype == torch.bool
            else (span_mask.float().to(device) > 0.5)
        )
        roles = span_role.long().to(device).clamp(0, 1)
        m_f_float = m_bool.float().unsqueeze(-1)

        with _fp32_guard(device):
            u_n = F.normalize(span_u.float().to(device), p=2, dim=-1, eps=1e-6)
            q_mask = m_bool & (roles == 1)
            has_q = q_mask.any(dim=-1)  # (B,)

            # 1024-D metric-preserving query match scalar per span (`#109b` zero-shot entity lock)
            sim_mat = torch.bmm(u_n, u_n.transpose(1, 2))  # (B, M_f, M_f)
            q_sim_masked = sim_mat.masked_fill(~q_mask.unsqueeze(1), -2.0)
            q_max_sim = q_sim_masked.max(dim=-1).values.clamp(-1.0, 1.0)
            q_match = torch.where(has_q.unsqueeze(-1), q_max_sim, torch.zeros_like(q_max_sim))
            q_match = q_match * m_bool.float()  # (B, M_f)

            # Query anchor in 1024-D unit space (prefers substantive query entity spans)
            eff_anchor_mask = torch.where(has_q.unsqueeze(-1), q_mask, m_bool)
            u_query_anchor = F.normalize(
                (u_n * eff_anchor_mask.float().unsqueeze(-1)).sum(dim=1),
                p=2,
                dim=-1,
                eps=1e-6,
            )

            # Cross-clause 1024-D entity bridge matrix `W_bridge` (strictly position-free!)
            has_any = m_bool.any(dim=-1)
            safe_col_mask = m_bool.clone()
            safe_col_mask[:, 0] = safe_col_mask[:, 0] | (~has_any)
            b_temp = F.softplus(self.bridge_temp_param.float()).clamp(min=1.0, max=40.0)
            bridge_logits = (b_temp * sim_mat).masked_fill(
                ~safe_col_mask.unsqueeze(1), float("-inf")
            )
            w_bridge = F.softmax(bridge_logits, dim=-1) * m_bool.float().unsqueeze(1)

        r_emb = self.role_emb(roles).float()
        x_base = self.in_proj(torch.cat([u_n, r_emb, q_match.unsqueeze(-1)], dim=-1)) * m_f_float

        x_cur = x_base
        hop_traces: List[torch.Tensor] = [q_match]
        h_span = x_base

        for sw in range(self.num_sweeps):
            h_fwd = self.fwd_stream(x_cur, mask=m_bool)
            bwd_rev = self.bwd_stream(
                torch.flip(x_cur, dims=[1]),
                mask=torch.flip(m_bool, dims=[1]),
            )
            h_bwd = torch.flip(bwd_rev, dims=[1]) * m_f_float
            h_fused = self.fuse_proj(torch.cat([h_fwd, h_bwd], dim=-1))
            h_span = self.out_norm(x_base + h_fused) * m_f_float

            hop_sig = torch.sigmoid(self.hop_probe(h_span).float().squeeze(-1)) * m_bool.float()
            if len(hop_traces) < 4:
                hop_traces.append(hop_sig)

            if (sw + 1) < self.num_sweeps:
                with _fp32_guard(device):
                    h_bridged = torch.bmm(w_bridge, h_span.float())
                b_gate = torch.sigmoid(self.bridge_gate_logit.float())
                x_cur = (x_base + b_gate * self.bridge_proj(h_bridged)) * m_f_float

        while len(hop_traces) < 4:
            hop_traces.append(hop_traces[-1])
        span_rel_feats = torch.stack(hop_traces[:4], dim=-1)  # (B, M_f, 4)

        # Query-attended prompt summary `h_bi_ctx` (position-free)
        pool_mask = torch.where(has_q.unsqueeze(-1), q_mask, m_bool)
        q_pool = (h_span.float() * pool_mask.float().unsqueeze(-1)).sum(dim=1) / (
            pool_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        )
        q_h = self.ctx_q_proj(self.ctx_q_norm(q_pool)).view(
            bsz, self.num_heads, 1, self.d_attn_head
        )
        kv_n = self.ctx_kv_norm(h_span)
        k_h = self.ctx_k_proj(kv_n).view(bsz, m_f, self.num_heads, self.d_attn_head).transpose(1, 2)
        v_h = self.ctx_v_proj(kv_n).view(bsz, m_f, self.num_heads, self.d_attn_head).transpose(1, 2)

        with _fp32_guard(device):
            scores = torch.matmul(q_h.float(), k_h.float().transpose(-1, -2)) * (
                self.d_attn_head ** -0.5
            )
            scores = scores.masked_fill(~safe_col_mask.view(bsz, 1, 1, m_f), float("-inf"))
            attn = F.softmax(scores, dim=-1) * m_bool.view(bsz, 1, 1, m_f).float()
            ctx_agg = torch.matmul(attn, v_h.float()).squeeze(2).reshape(bsz, self.d_model)

        h_bi_ctx = (q_pool + self.ctx_o_proj(_cast_for_mod(ctx_agg, self.ctx_o_proj.weight))) * (
            has_any.float().unsqueeze(-1)
        )
        return {
            "h_span": h_span,
            "h_bi_ctx": h_bi_ctx,
            "span_rel_feats": span_rel_feats,
            "u_query_anchor": u_query_anchor,
        }


# ---------------------------------------------------------------------------
# 5. Multi-Span Compositional 1024-D Readout (`K_pick = 3`, #039 / #040 / #109b)
# ---------------------------------------------------------------------------


class MultiSpanCompositionalHeadV1(nn.Module):
    """Multi-span (`K_pick = 3`) `1024-D` compositional readout with sphere-normalized ST (`#040`).

    At each answer beat:
      - Generates `K_pick = 3` sequential compositional slot queries (`m = 0, 1, 2`).
      - Scores prompt fine spans via position-free content+relational attention
        `dot(Q_m(q_m), K_m([h_span_j, role_j, usage_j, rel_feats_j, intra_used_j])) / sqrt(d_head)`
        (`0.5 * mean_h + 0.5 * amax_h`) PLUS metric-preserving `1024-D` cosine
        `scale_m * cos(u_anchor_m(q_m), span_u_j)` (`#109b`), alongside a `<NULL>` sink logit.
      - Normalizes `u_soft_m` onto the unit sphere BEFORE the straight-through top-1 swap (`#040`):
        `u_pick_m = u_hard_m.detach() + (u_soft_unit_m - u_soft_unit_m.detach())`.
      - Combines active bricks with bounded discourse-glue residual `g_glue <= 0.35` (falling back
        smoothly to `u_gen_base` when all 3 heads choose `<NULL>`), and preserves exact `P1 v3`
        `span_z_raw` when a single brick dominates (`w_dom >= 0.75` and `g_glue < 0.10`).
    """

    def __init__(
        self,
        d_model: int = 512,
        d_z: int = 1024,
        k_pick: int = 3,
        d_attn: int = 256,
        num_heads: int = 4,
        d_role: int = 32,
        d_beat: int = 32,
        max_beats: int = 32,
        non_null_threshold: float = 0.50,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_z = int(d_z)
        self.k_pick = int(k_pick)
        self.d_attn = int(d_attn)
        self.num_heads = int(num_heads)
        if self.d_attn % self.num_heads != 0:
            raise ValueError(
                f"d_attn={self.d_attn} must be divisible by num_heads={self.num_heads}"
            )
        self.d_head = self.d_attn // self.num_heads
        self.d_role = int(d_role)
        self.d_beat = int(d_beat)
        self.max_beats = max(4, int(max_beats))
        self.non_null_threshold = float(non_null_threshold)

        # ZERO prompt slot pos_emb anywhere (#040)! (`beat_step_emb` indexes generation step only.)
        self.role_emb = nn.Embedding(2, self.d_role)
        self.beat_step_emb = nn.Embedding(self.max_beats, self.d_beat)
        self.slot_queries = nn.Parameter(torch.randn(self.k_pick, self.d_model) * 0.02)

        q_raw_dim = 4 * self.d_model + self.d_beat
        self.q_base_proj = nn.Sequential(
            MPSafeLayerNorm(q_raw_dim),
            nn.Linear(q_raw_dim, self.d_model),
            nn.SiLU(),
        )
        self.slot_q_norms = nn.ModuleList(
            [MPSafeLayerNorm(2 * self.d_model) for _ in range(self.k_pick)]
        )
        self.q_projs = nn.ModuleList(
            [nn.Linear(2 * self.d_model, self.d_attn) for _ in range(self.k_pick)]
        )

        # Key features: [h_span (D), role_emb (d_role), usage_feats (2), rel_feats (4), intra_beat_used (1)]
        k_in_dim = self.d_model + self.d_role + 7
        self.k_norms = nn.ModuleList([MPSafeLayerNorm(k_in_dim) for _ in range(self.k_pick)])
        self.k_projs = nn.ModuleList(
            [nn.Linear(k_in_dim, self.d_attn) for _ in range(self.k_pick)]
        )

        # Metric-preserving 1024-D anchor synthesis & per-head positive cosine scales (#109b)
        self.anchor_mix_logits = nn.Linear(2 * self.d_model, 3)  # [u_query, u_gen_base, u_prev_pick]
        d_anc_bn = max(32, min(128, self.d_model))
        self.anchor_res_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * self.d_model, d_anc_bn),
                    nn.SiLU(),
                    nn.Linear(d_anc_bn, self.d_z),
                )
                for _ in range(self.k_pick)
            ]
        )
        init_cos_sp = math.log(math.expm1(3.5))
        self.cos_scales = nn.Parameter(
            torch.full((self.k_pick,), init_cos_sp, dtype=torch.float32)
        )

        # Per-head `<NULL>` sink logits & active brick weights
        self.null_base_logits = nn.Parameter(
            torch.tensor([-0.6, 0.0, 0.6][: self.k_pick] + [0.6] * max(0, self.k_pick - 3), dtype=torch.float32)
        )
        self.null_projs = nn.ModuleList(
            [nn.Linear(2 * self.d_model, 1) for _ in range(self.k_pick)]
        )
        self.head_weight_projs = nn.ModuleList(
            [nn.Linear(2 * self.d_model, 1) for _ in range(self.k_pick)]
        )
        self.head_weight_bias = nn.Parameter(
            torch.full((self.k_pick,), math.log(math.expm1(1.25)), dtype=torch.float32)
        )
        self.picked_h_proj = nn.Linear(self.d_model, self.d_model)

        # Bounded discourse-glue residual (`g_glue = 0.35 * sigmoid(glue_gate(q))`)
        self.glue_gate = nn.Sequential(
            MPSafeLayerNorm(self.d_model),
            nn.Linear(self.d_model, max(32, self.d_model // 2)),
            nn.SiLU(),
            nn.Linear(max(32, self.d_model // 2), 1),
        )
        d_glue_bn = max(32, min(128, self.d_model))
        self.glue_vec_proj = nn.Sequential(
            MPSafeLayerNorm(self.d_model),
            nn.Linear(self.d_model, d_glue_bn),
            nn.SiLU(),
            nn.Linear(d_glue_bn, self.d_z),
        )

        with torch.no_grad():
            for m in range(self.k_pick):
                nn.init.zeros_(self.null_projs[m].weight)
                nn.init.zeros_(self.null_projs[m].bias)
                nn.init.zeros_(self.head_weight_projs[m].weight)
                nn.init.zeros_(self.head_weight_projs[m].bias)
                nn.init.zeros_(self.anchor_res_projs[m][2].weight)
                nn.init.zeros_(self.anchor_res_projs[m][2].bias)
            nn.init.zeros_(self.glue_vec_proj[3].weight)
            nn.init.zeros_(self.glue_vec_proj[3].bias)

    def forward(
        self,
        h_micro: torch.Tensor,
        h_macro: torch.Tensor,
        r_prompt: torch.Tensor,
        beat_idx: Union[int, torch.Tensor],
        u_gen_base: torch.Tensor,
        h_span: torch.Tensor,
        span_u: torch.Tensor,
        span_role: torch.Tensor,
        span_mask: torch.Tensor,
        span_usage_accum: torch.Tensor,
        whitener: PureZGodWhitenerV5,
        h_bi_ctx: Optional[torch.Tensor] = None,
        h_prev_pick: Optional[torch.Tensor] = None,
        u_query_anchor: Optional[torch.Tensor] = None,
        u_prev_pick: Optional[torch.Tensor] = None,
        span_rel_feats: Optional[torch.Tensor] = None,
        span_z_raw: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        bsz, m_f, _ = span_u.shape
        device = h_micro.device

        if isinstance(beat_idx, int):
            b_ids = torch.full(
                (bsz,), min(max(0, beat_idx), self.max_beats - 1), device=device, dtype=torch.long
            )
        else:
            b_ids = beat_idx.long().to(device).reshape(bsz).clamp(0, self.max_beats - 1)
        b_emb = self.beat_step_emb(b_ids).float()

        h_ctx_in = (
            torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)
            if h_bi_ctx is None
            else h_bi_ctx.float().to(device)
        )
        q_base = self.q_base_proj(
            torch.cat(
                [
                    h_micro.float().to(device),
                    h_macro.float().to(device),
                    r_prompt.float().to(device),
                    h_ctx_in,
                    b_emb,
                ],
                dim=-1,
            )
        )

        with _fp32_guard(device):
            u_gen_n = F.normalize(u_gen_base.float().to(device), p=2, dim=-1, eps=1e-6)
            glue_gate_logit = self.glue_gate(q_base).float().squeeze(-1)
            g_glue = 0.35 * torch.sigmoid(glue_gate_logit)
            u_glue_unit = F.normalize(
                u_gen_n + 0.50 * self.glue_vec_proj(q_base).float(), p=2, dim=-1, eps=1e-6
            )

            if m_f == 0:
                z_raw_fb, z_wht_fb = whitener.to_left_brain_pair(
                    whitener.unit_to_wht_shell(u_gen_n)
                )
                empty_logits = torch.zeros((bsz, self.k_pick, 1), device=device, dtype=torch.float32)
                return {
                    "u_comp_unit": u_gen_n,
                    "z_raw_comp": z_raw_fb,
                    "z_wht_comp": z_wht_fb,
                    "all_logits": empty_logits,
                    "p_null": torch.ones((bsz, self.k_pick), device=device, dtype=torch.float32),
                    "p_spans": torch.zeros((bsz, self.k_pick, 0), device=device, dtype=torch.float32),
                    "top1_idx": torch.zeros((bsz, self.k_pick), device=device, dtype=torch.long),
                    "head_weights": torch.zeros((bsz, self.k_pick), device=device, dtype=torch.float32),
                    "picked_mask": torch.zeros((bsz, self.k_pick), device=device, dtype=torch.bool),
                    "picked_span_indices": [[] for _ in range(bsz)],
                    "g_glue": g_glue,
                    "glue_gate_logit": glue_gate_logit,
                    "beat_span_usage": torch.zeros((bsz, 0), device=device, dtype=torch.float32),
                    "h_beat_pick": torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32),
                    "u_beat_pick": u_gen_n,
                    "single_brick_exact_mask": torch.zeros((bsz,), device=device, dtype=torch.bool),
                }

            eff_mask = (
                span_mask.to(device)
                if span_mask.dtype == torch.bool
                else (span_mask.float().to(device) > 0.5)
            )
            has_any = eff_mask.any(dim=-1)  # (B,)
            n_valid = eff_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            safe_mask = eff_mask.clone()
            safe_mask[:, 0] = safe_mask[:, 0] | (~has_any)

            roles = span_role.long().to(device).clamp(0, 1)
            r_emb = self.role_emb(roles).float()
            span_u_unit = F.normalize(span_u.float().to(device), p=2, dim=-1, eps=1e-6)
            h_span_f = h_span.float().to(device)

            usage_clamped = span_usage_accum.float().to(device).clamp(0.0, 3.0)
            usage_visited = (usage_clamped >= 0.45).float()
            usage_feats = torch.stack([usage_clamped, usage_visited], dim=-1)  # (B, M_f, 2)

            rel_f = (
                torch.zeros((bsz, m_f, 4), device=device, dtype=torch.float32)
                if span_rel_feats is None
                else span_rel_feats.float().to(device)
            )
            u_q_anc = (
                u_gen_n
                if u_query_anchor is None
                else F.normalize(u_query_anchor.float().to(device), p=2, dim=-1, eps=1e-6)
            )
            u_p_anc = (
                u_gen_n
                if u_prev_pick is None
                else F.normalize(
                    torch.where(
                        u_prev_pick.float().to(device).norm(p=2, dim=-1, keepdim=True) > 1e-4,
                        u_prev_pick.float().to(device),
                        u_gen_n,
                    ),
                    p=2,
                    dim=-1,
                    eps=1e-6,
                )
            )

            h_slot_ctx = (
                torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)
                if h_prev_pick is None
                else h_prev_pick.float().to(device)
            )
            intra_beat_used = torch.zeros((bsz, m_f), device=device, dtype=torch.float32)

            all_logits_list: List[torch.Tensor] = []
            p_null_list: List[torch.Tensor] = []
            p_spans_list: List[torch.Tensor] = []
            top1_idx_list: List[torch.Tensor] = []
            u_pick_list: List[torch.Tensor] = []
            w_list: List[torch.Tensor] = []
            h_pick_list: List[torch.Tensor] = []

            for m in range(self.k_pick):
                slot_q_vec = self.slot_queries[m].float().unsqueeze(0).expand(bsz, -1)
                q_m_in = torch.cat([q_base, slot_q_vec + h_slot_ctx], dim=-1)
                q_m_norm = self.slot_q_norms[m](q_m_in).float()

                k_m_in = torch.cat(
                    [h_span_f, r_emb, usage_feats, rel_f, intra_beat_used.unsqueeze(-1)],
                    dim=-1,
                )
                k_m_norm = self.k_norms[m](k_m_in).float()

                q_h = self.q_projs[m](q_m_norm).float().view(bsz, self.num_heads, 1, self.d_head)
                k_h = (
                    self.k_projs[m](k_m_norm)
                    .float()
                    .view(bsz, m_f, self.num_heads, self.d_head)
                    .transpose(1, 2)
                )
                head_scores = torch.matmul(q_h, k_h.transpose(-1, -2)).squeeze(2) * (
                    self.d_head ** -0.5
                )
                attn_logits = 0.5 * head_scores.mean(dim=1) + 0.5 * head_scores.amax(dim=1)

                # Metric-preserving 1024-D anchor cosine (#109b zero-shot unseen entity matching)
                mix_w = F.softmax(self.anchor_mix_logits(q_m_norm).float(), dim=-1)  # (B, 3)
                u_anc_base = (
                    mix_w[:, 0:1] * u_q_anc
                    + mix_w[:, 1:2] * u_gen_n
                    + mix_w[:, 2:3] * u_p_anc
                )
                u_anc_m = F.normalize(
                    u_anc_base + 0.25 * self.anchor_res_projs[m](q_m_norm).float(),
                    p=2,
                    dim=-1,
                    eps=1e-6,
                )
                cos_1024 = (u_anc_m.unsqueeze(1) * span_u_unit).sum(dim=-1)
                raw_span_logits = attn_logits + F.softplus(self.cos_scales[m].float()) * cos_1024
                masked_span_logits = raw_span_logits.masked_fill(~eff_mask, float("-inf"))

                null_logit_m = (
                    self.null_base_logits[m].float().view(1, 1)
                    + self.null_projs[m](q_m_norm).float()
                    + 0.5 * torch.log(n_valid)
                )
                all_logits_m = torch.cat([masked_span_logits, null_logit_m], dim=-1)  # (B, M_f + 1)
                all_probs_m = F.softmax(all_logits_m, dim=-1)
                p_null_m = torch.where(
                    has_any, all_probs_m[:, -1], torch.ones((bsz,), device=device, dtype=torch.float32)
                )

                safe_span_logits = raw_span_logits.masked_fill(~safe_mask, float("-inf"))
                p_spans_m = F.softmax(safe_span_logits, dim=-1) * eff_mask.float()

                # Sphere-Normalized Straight-Through Top-1 (#040 Jacobian Rule):
                # Normalize u_soft onto the unit sphere BEFORE the straight-through swap!
                u_soft_m = torch.bmm(p_spans_m.unsqueeze(1), span_u_unit).squeeze(1)
                u_soft_unit_m = F.normalize(u_soft_m, p=2, dim=-1, eps=1e-6)
                top1_idx_m = p_spans_m.argmax(dim=-1)
                u_hard_m = span_u_unit.gather(
                    1, top1_idx_m.view(bsz, 1, 1).expand(bsz, 1, self.d_z)
                ).squeeze(1)
                u_pick_m = u_hard_m.detach() + (u_soft_unit_m - u_soft_unit_m.detach())
                u_pick_m = torch.where(has_any.unsqueeze(-1), u_pick_m, u_gen_n)

                hw_raw = (
                    self.head_weight_projs[m](q_m_norm).float().squeeze(-1)
                    + self.head_weight_bias[m].float()
                )
                w_m = (1.0 - p_null_m) * F.softplus(hw_raw) * has_any.float()

                h_soft_m = torch.bmm(p_spans_m.unsqueeze(1), h_span_f).squeeze(1)
                h_slot_ctx = h_slot_ctx + (1.0 - p_null_m).unsqueeze(-1) * self.picked_h_proj(
                    h_soft_m
                ).float()
                intra_beat_used = (
                    intra_beat_used + (1.0 - p_null_m).unsqueeze(-1) * p_spans_m
                ).clamp(0.0, 2.0)

                all_logits_list.append(all_logits_m)
                p_null_list.append(p_null_m)
                p_spans_list.append(p_spans_m)
                top1_idx_list.append(top1_idx_m)
                u_pick_list.append(u_pick_m)
                w_list.append(w_m)
                h_pick_list.append(h_soft_m)

            all_logits = torch.stack(all_logits_list, dim=1)    # (B, K_pick, M_f + 1)
            p_null = torch.stack(p_null_list, dim=1)            # (B, K_pick)
            p_spans = torch.stack(p_spans_list, dim=1)          # (B, K_pick, M_f)
            top1_idx = torch.stack(top1_idx_list, dim=1)        # (B, K_pick)
            u_picks = torch.stack(u_pick_list, dim=1)           # (B, K_pick, d_z)
            head_weights = torch.stack(w_list, dim=1)           # (B, K_pick)

            # Smooth fallback to `u_gen_base` when all K_pick heads choose `<NULL>`
            p_all_null = torch.prod(p_null, dim=1)  # (B,)
            g_glue_eff = g_glue * (1.0 - p_all_null)
            v_bricks = (head_weights.unsqueeze(-1) * u_picks).sum(dim=1)
            v_comp = (
                v_bricks
                + g_glue_eff.unsqueeze(-1) * u_glue_unit
                + p_all_null.unsqueeze(-1) * u_gen_n
            )
            u_comp_blend = F.normalize(v_comp, p=2, dim=-1, eps=1e-6)

            # Determine active non-null picked spans per row (deduplicated in head order)
            raw_non_null = (
                ((1.0 - p_null) >= self.non_null_threshold)
                & has_any.unsqueeze(-1)
            )  # (B, K_pick)
            picked_mask = torch.zeros_like(raw_non_null)
            picked_span_indices: List[List[int]] = [[] for _ in range(bsz)]
            top1_cpu = top1_idx.detach().cpu().tolist()
            nn_cpu = raw_non_null.detach().cpu().tolist()
            valid_cpu = eff_mask.detach().cpu().tolist()
            for b in range(bsz):
                seen_s: set[int] = set()
                for m in range(self.k_pick):
                    if not nn_cpu[b][m]:
                        continue
                    s_i = int(top1_cpu[b][m])
                    if 0 <= s_i < m_f and valid_cpu[b][s_i] and (s_i not in seen_s):
                        seen_s.add(s_i)
                        picked_span_indices[b].append(s_i)
                        picked_mask[b, m] = True

            # Single-brick dominance exact `P1 v3` manifold preservation (`w >= 0.75, g_glue < 0.10`)
            w_sum = head_weights.sum(dim=-1)  # (B,)
            w_max_val, dom_head = head_weights.max(dim=-1)  # (B,)
            w_dom_share = w_max_val / (w_sum + p_all_null).clamp(min=1e-6)
            single_dom_mask = (
                has_any
                & (w_max_val >= 0.75)
                & (w_dom_share >= 0.75)
                & (g_glue < 0.10)
            )
            dom_u_pick = u_picks.gather(
                1, dom_head.view(bsz, 1, 1).expand(bsz, 1, self.d_z)
            ).squeeze(1)
            u_comp_unit = torch.where(single_dom_mask.unsqueeze(-1), dom_u_pick, u_comp_blend)

            z_raw_shell, z_wht_shell = whitener.to_left_brain_pair(
                whitener.unit_to_wht_shell(u_comp_unit)
            )
            if span_z_raw is not None and m_f > 0:
                dom_span_idx = top1_idx.gather(1, dom_head.unsqueeze(1)).squeeze(1).clamp(0, m_f - 1)
                z_raw_dom = (
                    span_z_raw.float()
                    .to(device)
                    .gather(1, dom_span_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_z))
                    .squeeze(1)
                )
                z_wht_dom = whitener.whiten(z_raw_dom)
                # Smooth interpolation from 0.75 -> 1.0 share, landing bit-exact when single brick is pure
                n_active_heads = picked_mask.long().sum(dim=-1)
                pure_single = single_dom_mask & (n_active_heads == 1) & (w_dom_share >= 0.92)
                interp_alpha = ((w_dom_share - 0.75) / 0.25).clamp(0.0, 1.0).unsqueeze(-1)
                z_raw_interp = interp_alpha * z_raw_dom + (1.0 - interp_alpha) * z_raw_shell
                z_raw_interp = torch.where(pure_single.unsqueeze(-1), z_raw_dom, z_raw_interp)
                z_wht_interp = whitener.whiten(z_raw_interp)
                z_raw_comp = torch.where(single_dom_mask.unsqueeze(-1), z_raw_interp, z_raw_shell)
                z_wht_comp = torch.where(single_dom_mask.unsqueeze(-1), z_wht_interp, z_wht_shell)
            else:
                z_raw_comp = z_raw_shell
                z_wht_comp = z_wht_shell

            # Soft/hard usage increment for cross-beat progression
            one_hot_picks = F.one_hot(top1_idx.clamp(0, m_f - 1), num_classes=m_f).float()
            hard_usage = (one_hot_picks * picked_mask.float().unsqueeze(-1)).sum(dim=1)
            soft_usage = ((1.0 - p_null).unsqueeze(-1) * p_spans).sum(dim=1)
            beat_span_usage = (0.5 * hard_usage + 0.5 * soft_usage) * eff_mask.float()

            h_picks_stack = torch.stack(h_pick_list, dim=1)  # (B, K_pick, D)
            active_mass = (1.0 - p_null).unsqueeze(-1)
            h_beat_pick = (active_mass * h_picks_stack).sum(dim=1) / active_mass.sum(dim=1).clamp(
                min=1.0
            )
            u_beat_pick = torch.where(
                (w_sum > 1e-4).unsqueeze(-1),
                F.normalize(v_bricks, p=2, dim=-1, eps=1e-6),
                u_comp_unit,
            )

        return {
            "u_comp_unit": u_comp_unit,
            "z_raw_comp": z_raw_comp,
            "z_wht_comp": z_wht_comp,
            "all_logits": all_logits,
            "p_null": p_null,
            "p_spans": p_spans,
            "top1_idx": top1_idx,
            "head_weights": head_weights,
            "picked_mask": picked_mask,
            "picked_span_indices": picked_span_indices,
            "g_glue": g_glue,
            "glue_gate_logit": glue_gate_logit,
            "beat_span_usage": beat_span_usage,
            "h_beat_pick": h_beat_pick,
            "u_beat_pick": u_beat_pick,
            "single_brick_exact_mask": single_dom_mask,
        }


# ---------------------------------------------------------------------------
# 6. FineSpanCompositionalPlannerV1 Wrapper Around Phase5V6ReasoningPlanner
# ---------------------------------------------------------------------------


class FineSpanCompositionalPlannerV1(nn.Module):
    """Modular Fine-Span Compositional Right-Brain wrapper around `Phase5V6ReasoningPlanner`."""

    def __init__(
        self,
        base_planner: Phase5V6ReasoningPlanner,
        reader_layers: int = 2,
        reader_sweeps: int = 3,
        k_pick: int = 3,
        d_comp_attn: Optional[int] = None,
        comp_heads: int = 4,
        max_fine_spans: int = 32,
        max_fine_span_chars: int = 10,
        non_null_threshold: float = 0.50,
    ) -> None:
        super().__init__()
        self.base_planner = base_planner
        self.d_z = int(base_planner.d_z)
        self.d_model = int(base_planner.d_model)
        self.k_pick = int(k_pick)
        self.max_fine_spans = int(max_fine_spans)
        self.max_fine_span_chars = int(max_fine_span_chars)

        eff_comp_attn = (
            max(64, self.d_model // 2) if d_comp_attn is None else int(d_comp_attn)
        )
        # Ensure divisibility by comp_heads
        if eff_comp_attn % int(comp_heads) != 0:
            eff_comp_attn = int(comp_heads) * max(8, eff_comp_attn // int(comp_heads))

        self.reader = BiDeltaNetFineSpanReader(
            d_z=self.d_z,
            d_model=self.d_model,
            num_layers=int(reader_layers),
            num_heads=int(base_planner.deltanet_heads),
            d_k=int(base_planner.deltanet_d_k),
            d_v=int(base_planner.deltanet_d_v),
            d_role=32,
            num_sweeps=int(reader_sweeps),
        )
        self.fine_readout = PromptCrossReadoutV6(
            d_model=self.d_model,
            d_z=self.d_z,
            num_heads=int(base_planner.deltanet_heads),
            d_role=32,
            use_ctx_h=True,
        )
        self.bi_ctx_gate = nn.Linear(self.d_model, self.d_model)
        with torch.no_grad():
            nn.init.normal_(self.bi_ctx_gate.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.bi_ctx_gate.bias)

        self.comp_head = MultiSpanCompositionalHeadV1(
            d_model=self.d_model,
            d_z=self.d_z,
            k_pick=self.k_pick,
            d_attn=eff_comp_attn,
            num_heads=int(comp_heads),
            d_role=32,
            d_beat=32,
            max_beats=max(int(base_planner.max_beats_per_sent) * 4, 32),
            non_null_threshold=float(non_null_threshold),
        )

    @property
    def whitener(self) -> PureZGodWhitenerV5:
        return self.base_planner.whitener

    def adapter_parameters(self) -> List[nn.Parameter]:
        """Return newly added Fine-Span Reader & Compositional Head parameters."""
        out: List[nn.Parameter] = []
        for mod in (self.reader, self.fine_readout, self.bi_ctx_gate, self.comp_head):
            for p in mod.parameters():
                if p.requires_grad:
                    out.append(p)
        return out

    def base_trainable_parameters(self) -> List[nn.Parameter]:
        """Return trainable pretrained `base_planner` parameters (excluding frozen `whitener`)."""
        whitener_ids = {id(p) for p in self.base_planner.whitener.parameters()}
        return [
            p
            for p in self.base_planner.parameters()
            if p.requires_grad and (id(p) not in whitener_ids)
        ]

    def prefill_fine_spans(
        self,
        fine_span_z_raw: torch.Tensor,
        fine_span_role: torch.Tensor,
        fine_span_mask: torch.Tensor,
        ctx_z_raw: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Encode read-only turn-start fine spans through `BiDeltaNetFineSpanReader` + base prefill."""
        bsz, m_f, _ = fine_span_z_raw.shape
        device = fine_span_z_raw.device
        f_mask = (
            fine_span_mask.to(device)
            if fine_span_mask.dtype == torch.bool
            else (fine_span_mask.float().to(device) > 0.5)
        )
        f_role = fine_span_role.long().to(device).clamp(0, 1)
        f_z_raw = fine_span_z_raw.float().to(device)

        base_pf = self.base_planner._encode_prompt_and_prefill(
            prompt_beat_z_raw=f_z_raw,
            prompt_beat_role=f_role,
            prompt_beat_mask=f_mask,
            ctx_z_raw=ctx_z_raw,
            knowledge_pool=None,
        )
        span_u: torch.Tensor = base_pf["prompt_u"]
        reader_out = self.reader(span_u=span_u, span_role=f_role, span_mask=f_mask)
        h_span = reader_out["h_span"]
        h_bi_ctx = reader_out["h_bi_ctx"]
        r_fine_prefill, _ = self.fine_readout(
            h_bi_ctx, span_u, f_role, f_mask, prompt_ctx_h=h_span
        )
        h_ctx = base_pf["h_ctx"] + self.bi_ctx_gate(h_bi_ctx)
        h_prefill = base_pf["h_prefill"] + 0.5 * h_bi_ctx

        return {
            "h_ctx": h_ctx,
            "u_ctx": base_pf["u_ctx"],
            "h_prefill": h_prefill,
            "r_prefill": r_fine_prefill,
            "span_z_raw": f_z_raw,
            "span_u": span_u,
            "span_role": f_role,
            "span_mask": f_mask,
            "h_span": h_span,
            "h_bi_ctx": h_bi_ctx,
            "span_rel_feats": reader_out["span_rel_feats"],
            "u_query_anchor": reader_out["u_query_anchor"],
            "micro_states": base_pf["micro_states"],
        }

    def _step_micro_fine(
        self,
        phase_id: int,
        h_ctx: torch.Tensor,
        h_macro: torch.Tensor,
        u_macro: torch.Tensor,
        u_prev_beat: torch.Tensor,
        beat_idx: torch.Tensor,
        micro_states: Optional[List[torch.Tensor]],
        span_u: torch.Tensor,
        span_role: torch.Tensor,
        span_mask: torch.Tensor,
        h_span: torch.Tensor,
        r_prev_prompt: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """Step `base_planner.micro_stream` while reading contextualized `h_span` via `fine_readout`."""
        bp = self.base_planner
        bsz = h_ctx.size(0)
        device = h_ctx.device
        max_slot = bp.beat_emb.num_embeddings - 1
        b_clamped = beat_idx.long().to(device).clamp(0, max_slot)
        b_emb = bp.beat_emb(b_clamped).float()
        p_emb = bp.phase_emb(
            torch.full((bsz,), int(phase_id), device=device, dtype=torch.long)
        ).float()

        if bp.uses_r_prev_feedback:
            r_fb = (
                torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)
                if r_prev_prompt is None
                else r_prev_prompt.float()
            )
            in_parts = [
                u_prev_beat.float(),
                u_macro.float(),
                h_macro.float(),
                h_ctx.float(),
                r_fb,
                p_emb,
                b_emb,
            ]
        else:
            in_parts = [
                u_prev_beat.float(),
                u_macro.float(),
                h_macro.float(),
                h_ctx.float(),
                p_emb,
                b_emb,
            ]

        x_in = bp.micro_in_proj(torch.cat(in_parts, dim=-1))
        h_micro, next_micro_states = bp.micro_stream.step(x_in, micro_states)
        r_fine, _ = self.fine_readout(
            h_micro, span_u, span_role, span_mask, prompt_ctx_h=h_span
        )
        r_ret = torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)
        micro_cond = bp.micro_cond_proj(
            torch.cat(
                [h_micro.float(), h_macro.float(), u_macro.float(), r_fine.float(), r_ret, p_emb],
                dim=-1,
            )
        )
        return h_micro, micro_cond, r_fine, next_micro_states

    def compute_compositional_loss(
        self,
        batch: Dict[str, Any],
        rollout_horizon: int = 3,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """End-to-end differentiable compositional loss + greedy oracle multi-span alignment CE."""
        bp = self.base_planner
        fine_span_z_raw: torch.Tensor = batch["fine_span_z_raw"]
        fine_span_role: torch.Tensor = batch["fine_span_role"]
        fine_span_mask: torch.Tensor = batch["fine_span_mask"]
        ctx_z_raw: Optional[torch.Tensor] = batch.get("ctx_z_raw")

        need_think: torch.Tensor = batch["need_think"]
        think_beat_z_raw: torch.Tensor = batch["think_beat_z_raw"]
        think_beat_valid: torch.Tensor = batch["think_beat_valid"]
        ans_sent_macro_z_raw: torch.Tensor = batch["ans_sent_macro_z_raw"]
        ans_sent_valid: torch.Tensor = batch["ans_sent_valid"]
        ans_beat_z_raw: torch.Tensor = batch["ans_beat_z_raw"]
        ans_beat_valid: torch.Tensor = batch["ans_beat_valid"]
        oracle_span_targets: Optional[torch.Tensor] = batch.get("oracle_span_targets")
        oracle_needs_glue: Optional[torch.Tensor] = batch.get("oracle_needs_glue")

        device = fine_span_z_raw.device
        bsz, s_max, m_max, _ = ans_beat_z_raw.shape
        m_f = int(fine_span_z_raw.size(1))
        t_th_max = int(think_beat_z_raw.size(1))
        horizon = max(1, int(rollout_horizon))
        use_rollout = horizon > 1

        th_val = (
            think_beat_valid.to(device)
            if think_beat_valid.dtype == torch.bool
            else (think_beat_valid.float().to(device) > 0.5)
        )
        s_val = (
            ans_sent_valid.to(device)
            if ans_sent_valid.dtype == torch.bool
            else (ans_sent_valid.float().to(device) > 0.5)
        )
        b_val = (
            (
                ans_beat_valid.to(device)
                if ans_beat_valid.dtype == torch.bool
                else (ans_beat_valid.float().to(device) > 0.5)
            )
            & s_val.unsqueeze(-1)
        )
        nt_target = need_think.float().to(device).reshape(bsz)

        th_val_cpu = th_val.detach().cpu()
        s_val_cpu = s_val.detach().cpu()
        b_val_cpu = b_val.detach().cpu()
        th_step_counts_cpu = [int(x) for x in th_val_cpu.long().sum(dim=0).tolist()]
        s_step_counts_cpu = [int(x) for x in s_val_cpu.long().sum(dim=0).tolist()]
        b_step_counts_cpu = [
            [int(x) for x in row] for row in b_val_cpu.long().sum(dim=0).tolist()
        ]

        th_active_steps = [t for t in range(t_th_max) if th_step_counts_cpu[t] > 0]
        s_active_steps = [s for s in range(s_max) if s_step_counts_cpu[s] > 0]
        b_active_coords = [
            (s, k)
            for s in s_active_steps
            for k in range(m_max)
            if b_step_counts_cpu[s][k] > 0
        ]
        t_think = len(th_active_steps)
        t_macro = len(s_active_steps)
        t_micro = len(b_active_coords)

        pf = self.prefill_fine_spans(
            fine_span_z_raw=fine_span_z_raw,
            fine_span_role=fine_span_role,
            fine_span_mask=fine_span_mask,
            ctx_z_raw=ctx_z_raw,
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

        nt_logits = bp.predict_need_think_logit(h_prefill, r_prefill, u_ctx)
        loss_need_think = _balanced_bce_with_logits(nt_logits, nt_target)

        if t_th_max > 0:
            u_think_gt_all = self.whitener.whiten_unit(
                think_beat_z_raw.float().to(device).reshape(-1, self.d_z)
            ).view(bsz, t_th_max, self.d_z)
            z_think_wht_all = self.whitener.whiten(
                think_beat_z_raw.float().to(device).reshape(-1, self.d_z)
            ).view(bsz, t_th_max, self.d_z)
        else:
            u_think_gt_all = torch.zeros((bsz, 0, self.d_z), device=device, dtype=torch.float32)
            z_think_wht_all = torch.zeros((bsz, 0, self.d_z), device=device, dtype=torch.float32)

        u_macro_gt_all = self.whitener.whiten_unit(
            ans_sent_macro_z_raw.float().to(device).reshape(-1, self.d_z)
        ).view(bsz, s_max, self.d_z)
        z_macro_wht_all = self.whitener.whiten(
            ans_sent_macro_z_raw.float().to(device).reshape(-1, self.d_z)
        ).view(bsz, s_max, self.d_z)
        u_beat_gt_all = self.whitener.whiten_unit(
            ans_beat_z_raw.float().to(device).reshape(-1, self.d_z)
        ).view(bsz, s_max, m_max, self.d_z)
        z_beat_wht_all = self.whitener.whiten(
            ans_beat_z_raw.float().to(device).reshape(-1, self.d_z)
        ).view(bsz, s_max, m_max, self.d_z)

        zeros_u = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)
        zeros_h = torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)

        # 1. <think> phase
        think_counts = th_val.long().sum(dim=1)
        u_prev_think = zeros_u.clone()
        u_last_think = zeros_u.clone()
        r_prev_prompt = r_prefill.clone()

        th_z1_steps: List[torch.Tensor] = []
        th_cond_steps: List[torch.Tensor] = []
        th_uprev_steps: List[torch.Tensor] = []
        th_mu_steps: List[torch.Tensor] = []
        th_sig_steps: List[torch.Tensor] = []
        th_stop_logits_list: List[torch.Tensor] = []
        th_stop_tgts_list: List[torch.Tensor] = []

        if t_think > 0:
            th_mask_cpu = torch.stack([th_val_cpu[:, t] for t in th_active_steps], dim=0)
            th_t_cpu, th_b_cpu = torch.nonzero(th_mask_cpu, as_tuple=True)
            th_active_counts = [th_step_counts_cpu[t] for t in th_active_steps]
            th_mask_dev = th_mask_cpu.to(device)
            th_t_dev = th_t_cpu.to(device)
            th_b_dev = th_b_cpu.to(device)
        else:
            th_active_counts = []
            th_mask_dev = torch.zeros((0, bsz), device=device, dtype=torch.bool)
            th_t_dev = torch.zeros((0,), device=device, dtype=torch.long)
            th_b_dev = torch.zeros((0,), device=device, dtype=torch.long)

        for t in th_active_steps:
            act_t = th_val[:, t]
            h_mic_t, mic_cond_t, r_p_t, next_mic = self._step_micro_fine(
                phase_id=0,
                h_ctx=h_ctx,
                h_macro=zeros_h,
                u_macro=zeros_u,
                u_prev_beat=u_prev_think,
                beat_idx=torch.full((bsz,), t, device=device, dtype=torch.long),
                micro_states=micro_states,
                span_u=span_u,
                span_role=span_role,
                span_mask=span_mask,
                h_span=h_span,
                r_prev_prompt=r_prev_prompt,
            )
            micro_states = bp._masked_state_select(act_t, next_mic, micro_states)
            r_prev_prompt = torch.where(act_t.unsqueeze(-1), r_p_t, r_prev_prompt)

            u_gt_t = u_think_gt_all[:, t, :]
            z_wht_t = z_think_wht_all[:, t, :]
            mu_t, sig_t = bp.micro_flow_head.predict_prior(
                mic_cond_t, u_prev=(u_prev_think if t > 0 else None), u_macro=None
            )
            th_z1_steps.append(z_wht_t)
            th_cond_steps.append(mic_cond_t)
            th_uprev_steps.append(u_prev_think if t > 0 else zeros_u)
            th_mu_steps.append(mu_t)
            th_sig_steps.append(sig_t)

            ts_l = bp.predict_think_stop_logit(h_mic_t, r_p_t, u_gt_t, u_ctx, u_prev_think, t)
            th_stop_logits_list.append(ts_l[act_t])
            th_stop_tgts_list.append((think_counts == (t + 1)).float()[act_t])

            u_prev_think = torch.where(act_t.unsqueeze(-1), u_gt_t, u_prev_think)
            u_last_think = torch.where(act_t.unsqueeze(-1), u_gt_t, u_last_think)

        # 2. <answer> phase with Multi-Span Compositional Readout & contiguous self-rollout feedback
        if t_macro > 0:
            macro_mask_cpu = torch.stack([s_val_cpu[:, s] for s in s_active_steps], dim=0)
            macro_t_cpu, macro_b_cpu = torch.nonzero(macro_mask_cpu, as_tuple=True)
            macro_active_counts = [s_step_counts_cpu[s] for s in s_active_steps]
            macro_mask_dev = macro_mask_cpu.to(device)
            macro_t_dev = macro_t_cpu.to(device)
            macro_b_dev = macro_b_cpu.to(device)
        else:
            macro_active_counts = []
            macro_mask_dev = torch.zeros((0, bsz), device=device, dtype=torch.bool)
            macro_t_dev = torch.zeros((0,), device=device, dtype=torch.long)
            macro_b_dev = torch.zeros((0,), device=device, dtype=torch.long)

        if t_micro > 0:
            micro_mask_cpu = torch.stack(
                [b_val_cpu[:, s, k] for (s, k) in b_active_coords], dim=0
            )
            micro_t_cpu, micro_b_cpu = torch.nonzero(micro_mask_cpu, as_tuple=True)
            micro_active_counts = [b_step_counts_cpu[s][k] for (s, k) in b_active_coords]
            micro_mask_dev = micro_mask_cpu.to(device)
            micro_t_dev = micro_t_cpu.to(device)
            micro_b_dev = micro_b_cpu.to(device)
            u_micro_gt_steps = torch.stack(
                [u_beat_gt_all[:, s, k, :] for (s, k) in b_active_coords], dim=1
            )
            v_micro_gt_steps = micro_mask_dev.transpose(0, 1)
        else:
            micro_active_counts = []
            micro_mask_dev = torch.zeros((0, bsz), device=device, dtype=torch.bool)
            micro_t_dev = torch.zeros((0,), device=device, dtype=torch.long)
            micro_b_dev = torch.zeros((0,), device=device, dtype=torch.long)
            u_micro_gt_steps = None
            v_micro_gt_steps = None

        sent_counts = s_val.long().sum(dim=1)
        beat_counts = b_val.long().sum(dim=2)

        macro_states = bp.macro_stream.init_state(bsz, device)
        u_prev_macro = zeros_u.clone()
        u_last_micro = u_last_think.clone()
        u_prev_ans_beat = zeros_u.clone()
        span_usage_accum = torch.zeros((bsz, m_f), device=device, dtype=torch.float32)
        h_prev_pick = zeros_h.clone()
        u_prev_pick = zeros_u.clone()
        ans_chain_len = torch.zeros((bsz,), device=device, dtype=torch.long)

        soft_deflator = (
            SoftTurnSpokenSubspaceDeflatorV6(bsz, self.d_z, r_max=16, device=device)
            if bp.use_soft_gs
            else None
        )

        macro_z1_steps: List[torch.Tensor] = []
        macro_cond_steps: List[torch.Tensor] = []
        macro_uprev_steps: List[torch.Tensor] = []
        macro_umacro_steps: List[torch.Tensor] = []
        macro_mu_steps: List[torch.Tensor] = []
        macro_sig_steps: List[torch.Tensor] = []
        macro_nce_losses: List[torch.Tensor] = []
        soft_gs_losses: List[torch.Tensor] = []
        ts_logits_list: List[torch.Tensor] = []
        ts_tgts_list: List[torch.Tensor] = []

        micro_z1_steps: List[torch.Tensor] = []
        micro_cond_steps: List[torch.Tensor] = []
        micro_uprev_steps: List[torch.Tensor] = []
        micro_umacro_steps: List[torch.Tensor] = []
        micro_mu_steps: List[torch.Tensor] = []
        micro_sig_steps: List[torch.Tensor] = []

        comp_cos_losses: List[torch.Tensor] = []
        comp_nce_losses: List[torch.Tensor] = []
        oracle_ce_losses: List[torch.Tensor] = []
        glue_bce_losses: List[torch.Tensor] = []
        bs_logits_list: List[torch.Tensor] = []
        bs_tgts_list: List[torch.Tensor] = []

        macro_cursor = 0
        micro_cursor = 0
        t_mic = 0

        for t_mac, s in enumerate(s_active_steps):
            n_s = macro_active_counts[t_mac]
            active_s = s_val[:, s]
            idx_s = macro_b_dev[macro_cursor : macro_cursor + n_s]
            macro_cursor += n_s

            r_macro_ctx = r_prev_prompt if bp.uses_r_prev_feedback else r_prefill
            h_macro_s, macro_cond_s, next_macro_states = bp.step_macro(
                h_ctx, r_macro_ctx, u_prev_macro, u_last_micro, s, macro_states
            )
            macro_states = bp._masked_state_select(active_s, next_macro_states, macro_states)

            u_macro_gt_s = u_macro_gt_all[:, s, :]
            z_macro_wht_s = z_macro_wht_all[:, s, :]
            mu_macro_all, sig_macro_all = bp.macro_flow_head.predict_prior(
                macro_cond_s,
                u_prev=(u_prev_macro if s > 0 else None),
                u_macro=u_ctx,
            )
            if soft_deflator is not None and s >= 1:
                mu_macro_eff, _ = soft_deflator.soft_deflate(
                    mu_macro_all, alpha=bp.current_soft_gs_alpha()
                )
                with _fp32_guard(device):
                    u_m_gt_n = F.normalize(u_macro_gt_s.float(), p=2, dim=-1, eps=1e-6)
                    soft_gs_losses.append(
                        (1.0 - (mu_macro_eff.float() * u_m_gt_n).sum(dim=-1))[active_s].mean()
                    )
            else:
                mu_macro_eff = mu_macro_all

            macro_z1_steps.append(z_macro_wht_s)
            macro_cond_steps.append(macro_cond_s)
            macro_uprev_steps.append(u_prev_macro if s > 0 else zeros_u)
            macro_umacro_steps.append(u_ctx)
            macro_mu_steps.append(mu_macro_all)
            macro_sig_steps.append(sig_macro_all)

            if n_s >= 2:
                macro_nce_losses.append(
                    bp.anti_stag_nce(mu_macro_eff[idx_s], u_macro_gt_s[idx_s])
                )

            u_macro_pred_n = F.normalize(mu_macro_eff.float(), p=2, dim=-1, eps=1e-6)
            u_macro_for_micro = u_macro_pred_n if use_rollout else u_macro_gt_s

            ts_l = bp.predict_turn_stop_logit(
                h_macro_s, u_macro_for_micro, u_ctx, u_prev_macro, s
            )
            ts_logits_list.append(ts_l[active_s])
            ts_tgts_list.append((sent_counts == (s + 1)).float()[active_s])

            u_cum_sum = zeros_u.clone()

            for k in range(m_max):
                n_b = b_step_counts_cpu[s][k]
                if n_b == 0:
                    continue
                active_b = b_val[:, s, k]
                idx_b = micro_b_dev[micro_cursor : micro_cursor + n_b]
                micro_cursor += n_b

                if use_rollout:
                    reset_b = active_b & (ans_chain_len >= horizon)
                    if bool(reset_b.any().item()):
                        u_prev_ans_beat = torch.where(
                            reset_b.unsqueeze(-1), u_prev_ans_beat.detach(), u_prev_ans_beat
                        )
                        r_prev_prompt = torch.where(
                            reset_b.unsqueeze(-1), r_prev_prompt.detach(), r_prev_prompt
                        )
                        micro_states = [
                            torch.where(
                                reset_b.view((bsz,) + (1,) * (st.ndim - 1)), st.detach(), st
                            )
                            for st in micro_states
                        ]
                        ans_chain_len = torch.where(
                            reset_b, torch.zeros_like(ans_chain_len), ans_chain_len
                        )

                h_mic_sk, mic_cond_sk, r_fine_sk, next_mic = self._step_micro_fine(
                    phase_id=1,
                    h_ctx=h_ctx,
                    h_macro=h_macro_s,
                    u_macro=u_macro_for_micro,
                    u_prev_beat=u_prev_ans_beat,
                    beat_idx=torch.full((bsz,), k, device=device, dtype=torch.long),
                    micro_states=micro_states,
                    span_u=span_u,
                    span_role=span_role,
                    span_mask=span_mask,
                    h_span=h_span,
                    r_prev_prompt=r_prev_prompt,
                )
                micro_states = bp._masked_state_select(active_b, next_mic, micro_states)
                r_prev_prompt = torch.where(active_b.unsqueeze(-1), r_fine_sk, r_prev_prompt)

                u_gt_sk = u_beat_gt_all[:, s, k, :]
                z_wht_sk = z_beat_wht_all[:, s, k, :]
                has_prev_beat = (s > 0) or (k > 0)

                mu_mic_all, sig_mic_all = bp.micro_flow_head.predict_prior(
                    mic_cond_sk,
                    u_prev=(u_prev_ans_beat if has_prev_beat else None),
                    u_macro=u_macro_for_micro,
                )
                micro_z1_steps.append(z_wht_sk)
                micro_cond_steps.append(mic_cond_sk)
                micro_uprev_steps.append(u_prev_ans_beat if has_prev_beat else zeros_u)
                micro_umacro_steps.append(u_macro_for_micro)
                micro_mu_steps.append(mu_mic_all)
                micro_sig_steps.append(sig_mic_all)

                comp_out = self.comp_head(
                    h_micro=h_mic_sk,
                    h_macro=h_macro_s,
                    r_prompt=r_fine_sk,
                    beat_idx=torch.full((bsz,), t_mic, device=device, dtype=torch.long),
                    u_gen_base=mu_mic_all,
                    h_span=h_span,
                    span_u=span_u,
                    span_role=span_role,
                    span_mask=span_mask,
                    span_usage_accum=span_usage_accum,
                    whitener=self.whitener,
                    h_bi_ctx=h_bi_ctx,
                    h_prev_pick=h_prev_pick,
                    u_query_anchor=u_query_anchor,
                    u_prev_pick=u_prev_pick,
                    span_rel_feats=span_rel_feats,
                    span_z_raw=span_z_raw,
                )
                u_comp = comp_out["u_comp_unit"]

                with _fp32_guard(device):
                    u_gt_n = F.normalize(u_gt_sk.float(), p=2, dim=-1, eps=1e-6)
                    cos_loss_row = 1.0 - (u_comp.float() * u_gt_n).sum(dim=-1)
                    comp_cos_losses.append(cos_loss_row[active_b].mean())

                    if (
                        oracle_span_targets is not None
                        and m_f > 0
                        and s < oracle_span_targets.size(1)
                        and k < oracle_span_targets.size(2)
                    ):
                        raw_tgt = oracle_span_targets[:, s, k, :].long().to(device)  # (B, K_pick)
                        is_null_t = (raw_tgt < 0) | (raw_tgt >= m_f)
                        eff_tgt = torch.where(
                            is_null_t,
                            torch.full_like(raw_tgt, m_f),
                            raw_tgt.clamp(0, max(0, m_f - 1)),
                        )
                        # Guard against masked span index
                        picked_valid = span_mask.gather(
                            1, eff_tgt.clamp(0, max(0, m_f - 1))
                        )
                        eff_tgt = torch.where(
                            (~is_null_t) & (~picked_valid),
                            torch.full_like(eff_tgt, m_f),
                            eff_tgt,
                        )
                        log_p_all = F.log_softmax(comp_out["all_logits"].float(), dim=-1)
                        nll_m = -log_p_all.gather(2, eff_tgt.unsqueeze(-1)).squeeze(-1)  # (B, K_pick)
                        w_ce = torch.where(eff_tgt < m_f, 1.5, 1.0)
                        nll_weighted = (nll_m * w_ce).mean(dim=-1)
                        oracle_ce_losses.append(nll_weighted[active_b].mean())

                    if (
                        oracle_needs_glue is not None
                        and s < oracle_needs_glue.size(1)
                        and k < oracle_needs_glue.size(2)
                    ):
                        g_tgt = oracle_needs_glue[:, s, k].float().to(device).clamp(0.0, 1.0)
                        gbce = F.binary_cross_entropy_with_logits(
                            comp_out["glue_gate_logit"].float(), g_tgt, reduction="none"
                        )
                        glue_bce_losses.append(gbce[active_b].mean())

                if n_b >= 2:
                    prev_b_sub = u_prev_ans_beat[idx_b] if has_prev_beat else None
                    if t_mic > 0 and u_micro_gt_steps is not None and v_micro_gt_steps is not None:
                        bh_u = u_micro_gt_steps[idx_b, :t_mic, :]
                        bh_v = v_micro_gt_steps[idx_b, :t_mic]
                        comp_nce_losses.append(
                            bp.anti_stag_nce(
                                u_comp[idx_b],
                                u_gt_sk[idx_b],
                                u_hist=bh_u,
                                hist_mask=bh_v,
                                u_prev=prev_b_sub,
                            )
                        )
                    else:
                        comp_nce_losses.append(
                            bp.anti_stag_nce(u_comp[idx_b], u_gt_sk[idx_b], u_prev=prev_b_sub)
                        )

                u_fb = u_comp if use_rollout else u_gt_sk
                u_prev_cum = u_cum_sum
                u_new_cum = torch.where(active_b.unsqueeze(-1), u_cum_sum + u_fb, u_cum_sum)
                fuel = bp.compute_fuel_gauge_features(
                    u_curr=u_fb,
                    u_cum_sum=u_new_cum,
                    u_prev_cum_sum=u_prev_cum,
                    u_macro=u_macro_for_micro,
                    u_prev=u_prev_ans_beat,
                    beat_idx=torch.full((bsz,), k, device=device, dtype=torch.long),
                )
                bs_l = bp.predict_beat_stop_logit(h_mic_sk, fuel)
                bs_logits_list.append(bs_l[active_b])
                bs_tgts_list.append((beat_counts[:, s] == (k + 1)).float()[active_b])

                span_usage_accum = torch.where(
                    active_b.unsqueeze(-1),
                    span_usage_accum + comp_out["beat_span_usage"].detach(),
                    span_usage_accum,
                )
                h_prev_pick = torch.where(
                    active_b.unsqueeze(-1), comp_out["h_beat_pick"].detach(), h_prev_pick
                )
                u_prev_pick = torch.where(
                    active_b.unsqueeze(-1), comp_out["u_beat_pick"].detach(), u_prev_pick
                )
                u_cum_sum = u_new_cum
                u_prev_ans_beat = torch.where(active_b.unsqueeze(-1), u_fb, u_prev_ans_beat)
                u_last_micro = torch.where(active_b.unsqueeze(-1), u_fb, u_last_micro)
                ans_chain_len = torch.where(active_b, ans_chain_len + 1, ans_chain_len)
                t_mic += 1

            u_prev_macro = torch.where(active_s.unsqueeze(-1), u_macro_for_micro, u_prev_macro)
            if soft_deflator is not None:
                soft_deflator.push(u_macro_for_micro.detach(), active_mask=active_s)

        zero = torch.zeros((), device=device, dtype=torch.float32)

        all_micro_z1 = list(th_z1_steps) + list(micro_z1_steps)
        all_micro_cond = list(th_cond_steps) + list(micro_cond_steps)
        all_micro_uprev = list(th_uprev_steps) + list(micro_uprev_steps)
        all_micro_umacro = [zeros_u for _ in th_z1_steps] + list(micro_umacro_steps)
        all_micro_mu = list(th_mu_steps) + list(micro_mu_steps)
        all_micro_sig = list(th_sig_steps) + list(micro_sig_steps)

        if (t_think + t_micro) > 0:
            comb_counts = list(th_active_counts) + list(micro_active_counts)
            comb_mask_dev = torch.cat([th_mask_dev, micro_mask_dev], dim=0)
            comb_t_dev = torch.cat([th_t_dev, micro_t_dev + t_think], dim=0)
            comb_b_dev = torch.cat([th_b_dev, micro_b_dev], dim=0)
            loss_micro_flow, _ = bp.micro_flow_head.compute_loss_batched(
                z1_wht_steps=torch.stack(all_micro_z1, dim=0),
                cond_steps=torch.stack(all_micro_cond, dim=0),
                whitener=self.whitener,
                active_mask=comb_mask_dev,
                u_prev_steps=torch.stack(all_micro_uprev, dim=0),
                u_macro_steps=torch.stack(all_micro_umacro, dim=0),
                mu_u_steps=torch.stack(all_micro_mu, dim=0),
                sigma_128_steps=torch.stack(all_micro_sig, dim=0),
                step_idx=comb_t_dev,
                batch_idx=comb_b_dev,
                step_counts=comb_counts,
                return_metrics=False,
            )
        else:
            loss_micro_flow = zero

        if t_macro > 0:
            loss_macro_flow, _ = bp.macro_flow_head.compute_loss_batched(
                z1_wht_steps=torch.stack(macro_z1_steps, dim=0),
                cond_steps=torch.stack(macro_cond_steps, dim=0),
                whitener=self.whitener,
                active_mask=macro_mask_dev,
                u_prev_steps=torch.stack(macro_uprev_steps, dim=0),
                u_macro_steps=torch.stack(macro_umacro_steps, dim=0),
                mu_u_steps=torch.stack(macro_mu_steps, dim=0),
                sigma_128_steps=torch.stack(macro_sig_steps, dim=0),
                step_idx=macro_t_dev,
                batch_idx=macro_b_dev,
                step_counts=macro_active_counts,
                return_metrics=False,
            )
        else:
            loss_macro_flow = zero

        loss_comp_cos = torch.stack(comp_cos_losses).mean() if comp_cos_losses else zero
        loss_comp_nce = torch.stack(comp_nce_losses).mean() if comp_nce_losses else zero
        loss_oracle_align = torch.stack(oracle_ce_losses).mean() if oracle_ce_losses else zero
        loss_glue_gate = torch.stack(glue_bce_losses).mean() if glue_bce_losses else zero
        loss_macro_nce = torch.stack(macro_nce_losses).mean() if macro_nce_losses else zero
        loss_soft_gs = torch.stack(soft_gs_losses).mean() if soft_gs_losses else zero

        loss_think_stop = (
            _balanced_bce_with_logits(
                torch.cat(th_stop_logits_list, dim=0),
                torch.cat(th_stop_tgts_list, dim=0),
            )
            if th_stop_logits_list
            else zero
        )
        loss_turn_stop = (
            _balanced_bce_with_logits(
                torch.cat(ts_logits_list, dim=0),
                torch.cat(ts_tgts_list, dim=0),
            )
            if ts_logits_list
            else zero
        )
        loss_beat_stop = (
            _balanced_bce_with_logits(
                torch.cat(bs_logits_list, dim=0),
                torch.cat(bs_tgts_list, dim=0),
            )
            if bs_logits_list
            else zero
        )

        total_loss = (
            1.30 * loss_comp_cos
            + 0.35 * loss_comp_nce
            + 0.90 * loss_oracle_align
            + 0.25 * loss_glue_gate
            + 0.45 * loss_micro_flow
            + 0.50 * loss_macro_flow
            + 0.20 * loss_macro_nce
            + 0.40 * loss_need_think
            + 0.40 * loss_think_stop
            + 0.55 * loss_beat_stop
            + 0.50 * loss_turn_stop
            + (bp.soft_gs_loss_weight * loss_soft_gs if bp.use_soft_gs else zero)
        )

        return total_loss, {
            "loss_total": float(total_loss.detach().item()),
            "loss_comp_cos": float(loss_comp_cos.detach().item()),
            "loss_comp_nce": float(loss_comp_nce.detach().item()),
            "loss_oracle_align": float(loss_oracle_align.detach().item()),
            "loss_glue_gate": float(loss_glue_gate.detach().item()),
            "loss_micro_flow": float(loss_micro_flow.detach().item()),
            "loss_macro_flow": float(loss_macro_flow.detach().item()),
            "loss_beat_stop": float(loss_beat_stop.detach().item()),
            "loss_turn_stop": float(loss_turn_stop.detach().item()),
        }

    @torch.no_grad()
    def rollout_closed_loop_t2(
        self,
        prompt_texts: Sequence[str],
        left_brain_bundle: Dict[str, Any],
        encoder: Any,
        tokenizer: Any,
        thresholds: Dict[str, float],
        max_think_beats: int = 4,
        max_ans_sentences: int = 3,
        max_ans_beats_per_sent: int = 4,
        max_ans_total_beats: int = 8,
        k_simplex_candidates: int = 2,
        num_rounds: int = 4,
        ode_steps_per_round: int = 6,
        flow_steps: int = 8,
        max_ctx_len: int = 96,
        max_active_len: int = 96,
        max_canvas_len: Optional[int] = None,
        canvas_margin: Optional[int] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """End-to-end closed-loop rollout decoding beats via `T2_OracleGT_B1` + targeted `1..3` span `a_ids`."""
        was_training = self.training
        self.eval()
        bp = self.base_planner
        device = next(self.parameters()).device
        bsz = len(prompt_texts)
        pad_id = int(getattr(tokenizer, "pad_token_id", 256))
        unk_id = int(getattr(tokenizer, "unk_token_id", 0))

        broca: SimplexFlowBrocaV43 = left_brain_bundle["broca"]
        len_pred: Optional[AnchorV4ChunkLengthPredictor] = left_brain_bundle.get("length_predictor")
        lb_cfg: Dict[str, Any] = left_brain_bundle.get("config", {})
        warm_start_t = float(lb_cfg.get("warm_start_t", 0.35))
        eff_max_canvas_len = (
            min(20, max(6, int(lb_cfg.get("max_canvas_len", 16))))
            if max_canvas_len is None
            else min(20, max(6, int(max_canvas_len)))
        )
        eff_canvas_margin = (
            int(lb_cfg.get("canvas_margin", 4))
            if canvas_margin is None
            else int(canvas_margin)
        )
        eff_whole_word_lock = bool(lb_cfg.get("whole_word_lock", False))
        eff_en_lex_weight = float(lb_cfg.get("en_lexicon_penalty_weight", 0.0))

        # 1. Build immutable turn-start read-only FineSpanTokenPool (#039) + ctx_z_raw
        pool = build_fine_span_token_pool(
            prompt_texts=prompt_texts,
            encoder=encoder,
            tokenizer=tokenizer,
            whitener=self.whitener,
            device=device,
            max_span_chars=self.max_fine_span_chars,
            max_fine_spans=self.max_fine_spans,
            max_span_tokens=24,
            pad_token_id=pad_id,
            source_tag="turn_start_frozen",
        )
        ctx_seqs = [
            (tokenizer.encode(t or " ", add_special_tokens=False)[-max_ctx_len:] or [unk_id])
            for t in prompt_texts
        ]
        c_max = max(max((len(s) for s in ctx_seqs), default=1), 1)
        c_ids = torch.full((bsz, c_max), pad_id, device=device, dtype=torch.long)
        c_mask = torch.zeros((bsz, c_max), device=device, dtype=torch.float32)
        for b_i, seq in enumerate(ctx_seqs):
            c_ids[b_i, : len(seq)] = torch.tensor(seq, device=device, dtype=torch.long)
            c_mask[b_i, : len(seq)] = 1.0
        ctx_z_raw = encoder.encode_dual(c_ids, attention_mask=c_mask, return_hidden=False)[
            "z_god"
        ].float()

        pf = self.prefill_fine_spans(
            fine_span_z_raw=pool.span_z_raw,
            fine_span_role=pool.span_role,
            fine_span_mask=pool.span_valid,
            ctx_z_raw=ctx_z_raw,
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

        rb_gen = torch.Generator(device=device) if device.type in ("cpu", "cuda") else None
        if rb_gen is not None:
            rb_gen.manual_seed(int(seed))

        zeros_u = torch.zeros((bsz, self.d_z), device=device, dtype=torch.float32)
        zeros_h = torch.zeros((bsz, self.d_model), device=device, dtype=torch.float32)

        # 2. Adaptive <think> phase
        p_nt = torch.sigmoid(bp.predict_need_think_logit(h_prefill, r_prefill, u_ctx)).reshape(bsz)
        think_active = (p_nt >= float(thresholds["need_think_threshold"])) & (
            int(max_think_beats) > 0
        )
        r_prev_prompt = r_prefill.clone()
        u_prev_think = zeros_u.clone()
        u_last_think = zeros_u.clone()
        actual_think_beats = [0 for _ in range(bsz)]

        for t_th in range(int(max_think_beats)):
            if not bool(think_active.any().item()):
                break
            act_t = think_active.clone()
            h_mic_t, mic_cond_t, r_p_t, next_mic = self._step_micro_fine(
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
                self.whitener,
                u_prev=(u_prev_think if t_th > 0 else None),
                u_macro=None,
                steps=int(flow_steps),
                deterministic=False,
                generator=rb_gen,
            )
            u_th = th_out["u_pred"]
            for b_i in range(bsz):
                if bool(act_t[b_i].item()):
                    actual_think_beats[b_i] += 1
            th_stop = torch.sigmoid(
                bp.predict_think_stop_logit(h_mic_t, r_p_t, u_th, u_ctx, u_prev_think, t_th)
            ).reshape(bsz)
            u_prev_think = torch.where(act_t.unsqueeze(-1), u_th, u_prev_think)
            u_last_think = torch.where(act_t.unsqueeze(-1), u_th, u_last_think)
            think_active = act_t & (th_stop < float(thresholds["think_stop_threshold"]))

        # 3. <answer> phase with Multi-Span Compositional Readout & T2_OracleGT_B1 decoding
        macro_states = bp.macro_stream.init_state(bsz, device)
        u_prev_macro = zeros_u.clone()
        u_last_micro = u_last_think.clone()
        u_prev_ans = zeros_u.clone()
        u_cum_sum = zeros_u.clone()
        span_usage_accum = torch.zeros((bsz, m_f), device=device, dtype=torch.float32)
        h_prev_pick = zeros_h.clone()
        u_prev_pick = zeros_u.clone()

        sent_idx = [0 for _ in range(bsz)]
        beat_in_sent = [0 for _ in range(bsz)]
        needs_new_macro = [True for _ in range(bsz)]
        turn_stopped = [False for _ in range(bsz)]

        h_macro_cur = zeros_h.clone()
        u_macro_cur = zeros_u.clone()
        z_macro_wht_cur = zeros_u.clone()
        turn_stop_prob_cur = torch.zeros((bsz,), device=device, dtype=torch.float32)

        soft_deflator = (
            SoftTurnSpokenSubspaceDeflatorV6(bsz, self.d_z, r_max=16, device=device)
            if bp.use_soft_gs
            else None
        )

        spoken_beats: List[List[str]] = [[] for _ in range(bsz)]
        ans_u_trace: List[List[torch.Tensor]] = [[] for _ in range(bsz)]
        rt_cos_trace: List[List[float]] = [[] for _ in range(bsz)]
        brick_traces: List[List[Dict[str, Any]]] = [[] for _ in range(bsz)]

        for t_beat in range(int(max_ans_total_beats)):
            if all(turn_stopped):
                break
            need_m = torch.tensor(needs_new_macro, device=device, dtype=torch.bool)
            if bool(need_m.any().item()):
                for b_i in torch.nonzero(need_m, as_tuple=False).squeeze(-1).tolist():
                    sb = slice(b_i, b_i + 1)
                    st_sub = [st[sb] for st in macro_states]
                    r_mac_ctx = r_prev_prompt[sb] if bp.uses_r_prev_feedback else r_prefill[sb]
                    hm, mc, next_st = bp.step_macro(
                        h_ctx[sb],
                        r_mac_ctx,
                        u_prev_macro[sb],
                        u_last_micro[sb],
                        sent_idx[b_i],
                        st_sub,
                    )
                    for l_i in range(len(macro_states)):
                        macro_states[l_i][sb] = next_st[l_i]
                    m_out = bp.macro_flow_head.sample(
                        mc,
                        self.whitener,
                        u_prev=(u_prev_macro[sb] if sent_idx[b_i] > 0 else None),
                        u_macro=u_ctx[sb],
                        steps=int(flow_steps),
                        deterministic=False,
                        generator=rb_gen,
                    )
                    u_m_new = m_out["u_pred"]
                    if soft_deflator is not None and sent_idx[b_i] >= 1:
                        u_m_new, _ = soft_deflator.soft_deflate(
                            u_m_new, alpha=bp.current_soft_gs_alpha(), row_indices=b_i
                        )
                        _, z_m_wht = self.whitener.to_left_brain_pair(
                            self.whitener.unit_to_wht_shell(u_m_new)
                        )
                    else:
                        z_m_wht = m_out["z_wht_exact"]
                    ts_l = bp.predict_turn_stop_logit(
                        hm, u_m_new, u_ctx[sb], u_prev_macro[sb], sent_idx[b_i]
                    )
                    h_macro_cur[sb] = hm
                    u_macro_cur[sb] = u_m_new
                    z_macro_wht_cur[sb] = z_m_wht
                    turn_stop_prob_cur[sb] = torch.sigmoid(ts_l)
                    u_cum_sum[sb] = 0.0
                    needs_new_macro[b_i] = False

            active_ans = torch.tensor(
                [not ts for ts in turn_stopped], device=device, dtype=torch.bool
            )
            b_idx_t = torch.tensor(
                [min(k_s, int(bp.max_beats_per_sent) - 1) for k_s in beat_in_sent],
                device=device,
                dtype=torch.long,
            )
            h_mic, mic_cond, r_fine, next_mic = self._step_micro_fine(
                phase_id=1,
                h_ctx=h_ctx,
                h_macro=h_macro_cur,
                u_macro=u_macro_cur,
                u_prev_beat=u_prev_ans,
                beat_idx=b_idx_t,
                micro_states=micro_states,
                span_u=span_u,
                span_role=span_role,
                span_mask=span_mask,
                h_span=h_span,
                r_prev_prompt=r_prev_prompt,
            )
            micro_states = bp._masked_state_select(active_ans, next_mic, micro_states)
            r_prev_prompt = torch.where(active_ans.unsqueeze(-1), r_fine, r_prev_prompt)

            mic_out = bp.micro_flow_head.sample(
                mic_cond,
                self.whitener,
                u_prev=(u_prev_ans if t_beat > 0 else None),
                u_macro=u_macro_cur,
                steps=int(flow_steps),
                deterministic=False,
                generator=rb_gen,
            )
            comp_out = self.comp_head(
                h_micro=h_mic,
                h_macro=h_macro_cur,
                r_prompt=r_fine,
                beat_idx=t_beat,
                u_gen_base=mic_out["u_pred"],
                h_span=h_span,
                span_u=span_u,
                span_role=span_role,
                span_mask=span_mask,
                span_usage_accum=span_usage_accum,
                whitener=self.whitener,
                h_bi_ctx=h_bi_ctx,
                h_prev_pick=h_prev_pick,
                u_query_anchor=u_query_anchor,
                u_prev_pick=u_prev_pick,
                span_rel_feats=span_rel_feats,
                span_z_raw=span_z_raw,
            )
            u_comp = comp_out["u_comp_unit"]
            z_raw_comp = comp_out["z_raw_comp"]
            z_wht_comp = comp_out["z_wht_comp"]
            picked_indices = comp_out["picked_span_indices"]

            # Pack ONLY the 1..3 selected fine spans into (a_tokens, a_ids, a_mask)!
            a_tokens, a_ids, a_mask = pack_selected_spans_for_t2_a_ids(
                picked_span_indices=picked_indices,
                span_tokens=pool.span_tokens,
                span_ids=pool.span_ids,
                span_tok_mask=pool.span_tok_mask,
                span_valid=pool.span_valid,
                max_active_len=max_active_len,
                pad_token_id=pad_id,
            )

            pfx_seqs: List[List[int]] = []
            for b_i in range(bsz):
                pfx_txt = (prompt_texts[b_i] or "") + "".join(spoken_beats[b_i])
                p_ids = tokenizer.encode(pfx_txt, add_special_tokens=False)[-max_ctx_len:]
                pfx_seqs.append(p_ids if p_ids else [unk_id])
            p_len_max = max(max((len(s) for s in pfx_seqs), default=1), 1)
            pfx_ids = torch.full((bsz, p_len_max), pad_id, device=device, dtype=torch.long)
            for b_i, seq in enumerate(pfx_seqs):
                pfx_ids[b_i, : len(seq)] = torch.tensor(seq, device=device, dtype=torch.long)
            pfx_mask = pfx_ids != pad_id
            ctx_tokens = encoder.encode_tokens(pfx_ids, attention_mask=pfx_mask.float()).float()
            broca_b_idx = torch.tensor(
                [min(k_s, int(broca.max_beats) - 1) for k_s in beat_in_sent],
                device=device,
                dtype=torch.long,
            )
            has_macro_t = torch.ones((bsz,), device=device, dtype=torch.float32)

            dec_out = sample_simplex_best_of_k_p1(
                model=broca,
                length_predictor=len_pred,
                encoder=encoder,
                tokenizer=tokenizer,
                z_chunk_raw=z_raw_comp,
                z_chunk_wht=z_wht_comp,
                z_macro_wht=z_macro_wht_cur,
                has_macro=has_macro_t,
                beat_idx=broca_b_idx,
                ctx_tokens=ctx_tokens,
                ctx_mask=pfx_mask,
                a_tokens=a_tokens,
                a_ids=a_ids,
                a_mask=a_mask,
                k_candidates=max(1, int(k_simplex_candidates)),
                num_rounds=int(num_rounds),
                ode_steps_per_round=int(ode_steps_per_round),
                warm_start_t=warm_start_t,
                revision_enabled=True,
                use_utf8_viterbi=True,
                canvas_margin=eff_canvas_margin,
                max_canvas_len=eff_max_canvas_len,
                pad_token_id=pad_id,
                seed=int(seed) + 50000 + t_beat * 10007,
                whole_word_lock=eff_whole_word_lock,
                en_lexicon_penalty_weight=eff_en_lex_weight,
                context_allowlist_texts=prompt_texts,
            )
            gen_texts = list(dec_out["gen_texts"])
            gen_ids = dec_out["gen_ids"]
            gen_lens = dec_out["gen_lens"]
            gen_mask = (
                torch.arange(gen_ids.size(1), device=device).unsqueeze(0) < gen_lens.unsqueeze(1)
            ).float()
            z_rt_raw = encoder.encode_dual(
                gen_ids, attention_mask=gen_mask, return_hidden=False
            )["z_god"].float()
            rt_cos = F.cosine_similarity(z_rt_raw, z_raw_comp, dim=-1, eps=1e-6)

            u_prev_cum = u_cum_sum.clone()
            u_cum_sum = torch.where(active_ans.unsqueeze(-1), u_cum_sum + u_comp, u_cum_sum)
            fuel = bp.compute_fuel_gauge_features(
                u_curr=u_comp,
                u_cum_sum=u_cum_sum,
                u_prev_cum_sum=u_prev_cum,
                u_macro=u_macro_cur,
                u_prev=u_prev_ans,
                beat_idx=torch.tensor(beat_in_sent, device=device, dtype=torch.long),
            )
            bs_prob = torch.sigmoid(bp.predict_beat_stop_logit(h_mic, fuel)).reshape(bsz)

            span_usage_accum = torch.where(
                active_ans.unsqueeze(-1),
                span_usage_accum + comp_out["beat_span_usage"],
                span_usage_accum,
            )
            h_prev_pick = torch.where(
                active_ans.unsqueeze(-1), comp_out["h_beat_pick"], h_prev_pick
            )
            u_prev_pick = torch.where(
                active_ans.unsqueeze(-1), comp_out["u_beat_pick"], u_prev_pick
            )

            p_null_cpu = comp_out["p_null"].detach().cpu().tolist()
            w_cpu = comp_out["head_weights"].detach().cpu().tolist()
            top1_cpu = comp_out["top1_idx"].detach().cpu().tolist()
            pmask_cpu = comp_out["picked_mask"].detach().cpu().tolist()
            glue_cpu = comp_out["g_glue"].detach().cpu().tolist()
            exact_cpu = comp_out["single_brick_exact_mask"].detach().cpu().tolist()

            for b_i in range(bsz):
                if turn_stopped[b_i]:
                    continue
                txt_b = str(gen_texts[b_i])
                spoken_beats[b_i].append(txt_b)
                ans_u_trace[b_i].append(u_comp[b_i].detach().cpu().float())
                rt_cos_trace[b_i].append(float(rt_cos[b_i].detach().cpu().item()))

                slots_desc: List[str] = []
                picked_texts_b: List[str] = []
                for m_i in range(self.k_pick):
                    s_idx = int(top1_cpu[b_i][m_i])
                    if pmask_cpu[b_i][m_i] and 0 <= s_idx < len(pool.span_texts[b_i]):
                        sp_txt = pool.span_texts[b_i][s_idx]
                        picked_texts_b.append(sp_txt)
                        slots_desc.append(f"m{m_i}:'{sp_txt}'(w={w_cpu[b_i][m_i]:.2f})")
                    else:
                        slots_desc.append(f"m{m_i}:<NULL>(p={p_null_cpu[b_i][m_i]:.2f})")
                brick_traces[b_i].append(
                    {
                        "beat": len(spoken_beats[b_i]),
                        "text": txt_b,
                        "picked_indices": list(picked_indices[b_i]),
                        "picked_texts": picked_texts_b,
                        "slots_summary": ", ".join(slots_desc),
                        "g_glue": float(glue_cpu[b_i]),
                        "single_brick_exact": bool(exact_cpu[b_i]),
                        "active_a_ids_len": int(a_mask[b_i].long().sum().item()),
                    }
                )

                b_stop = (float(bs_prob[b_i].item()) >= float(thresholds["beat_stop_threshold"])) or (
                    beat_in_sent[b_i] + 1 >= int(max_ans_beats_per_sent)
                )
                if b_stop:
                    if soft_deflator is not None:
                        sb_p = slice(b_i, b_i + 1)
                        u_emit = u_cum_sum[sb_p]
                        u_push = (
                            F.normalize(u_emit, p=2, dim=-1, eps=1e-6)
                            if float(u_emit.norm(p=2, dim=-1).item()) > 1e-4
                            else u_macro_cur[sb_p]
                        )
                        soft_deflator.push(u_push, row_indices=b_i)
                    if (
                        float(turn_stop_prob_cur[b_i].item())
                        >= float(thresholds["turn_stop_threshold"])
                    ) or (sent_idx[b_i] + 1 >= int(max_ans_sentences)):
                        turn_stopped[b_i] = True
                    else:
                        u_prev_macro[b_i] = u_macro_cur[b_i]
                        u_last_micro[b_i] = u_comp[b_i]
                        needs_new_macro[b_i] = True
                        sent_idx[b_i] += 1
                        beat_in_sent[b_i] = 0
                else:
                    beat_in_sent[b_i] += 1

            u_prev_ans = torch.where(active_ans.unsqueeze(-1), u_comp, u_prev_ans)

        if was_training:
            self.train()

        return {
            "natural_texts": ["".join(bs) for bs in spoken_beats],
            "spoken_natural_beats": spoken_beats,
            "ans_u_trace": ans_u_trace,
            "rt_cos_trace": rt_cos_trace,
            "brick_traces": brick_traces,
            "fine_spans_per_prompt": pool.span_texts,
            "actual_think_beats": actual_think_beats,
            "turn_stopped": turn_stopped,
        }
