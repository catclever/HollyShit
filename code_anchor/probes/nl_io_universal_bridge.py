"""Step-3 Bilingual 4-Slot Propositional Intent Encoder & Dual-Modality Universal Bridge (`#145`).

Bridges Natural-Language task specifications in **Chinese (`ZH`) and English (`EN`)** + small/ambiguous
Prompt I/O examples (`2–4` pairs) into the identical modality-agnostic `UniversalAnchorSpec`
(`K_e = 4` slots x `256-D` unit sphere) consumed by universal `model/` (`GatedDeltaNetStreamV6`).

Core Components:
  1. `BilingualSubwordTokenizer`:
     Self-contained, zero-download deterministic bilingual (`ZH` CJK char + bigram, `EN` word +
     morphological stem + char-3gram, plus shared code/literal symbol anchors) tokenizer and
     zero-parameter surface TF/N-gram bag encoder for `B0_LexicalNearestTrain` (`#080`/`#105`).
  2. `BilingualIntentFrameEncoder`:
     Maps `ZH` or `EN` natural-language specifications into `UniversalAnchorSpec (4 x 256-D)`
     unit-sphere propositional frames (`[OP_OR_PRED, TARGET_OR_ARG0, PRIMARY_OR_ARG1, SECONDARY_OR_META]`):
       - Per-language vocabulary-centered embeddings + per-language `MPSafeLayerNorm` to eliminate
         `#134` shared-midpoint antipodal collapse and language-centroid anisotropy.
       - Bidirectional linear-state `GatedDeltaNetStreamV6` encoder handling passive voice and
         clause-order inversions across `ZH` and `EN`.
       - Zero-`pos_emb` (`#040`) orthogonal Role-Query Slot Attention emitting `2` compositional
         propositional beats `(B, 2, 4, 256)` + holistic primary frame `(B, 4, 256)` on `S^{255}`.
       - Zero-repo-param L3 Behavioral-Card Cross-Attention Router mapping NL domain intent onto
         `RepoCartridgeScanner` 5-shot `c_l3_5shot` rows (`fn_01..fn_24`) for 1-hop & 2-hop calls.
  3. `DualModalityUniversalRightBrain` & `DualModalityUniversalSynthesizer`:
     Feeds `[NL_Intent_Frames (2 x 4x256-D), IO_Goal_Frame (1 x 4x256-D)]` with clean modality
     dropout so ONE single universal `GatedDeltaNetStreamV6` Right Brain natively executes:
       - `IO-Only` (`has_nl=False, has_io=True`, Blind or `R=3` Repair)
       - `NL-Only` (`has_nl=True, has_io=False`, `0` prompt I/O, `0` sandbox calls)
       - `NL + IO` (`has_nl=True, has_io=True`, Dual-Modality + `R=3` Prompt-I/O Repair)
     with bit-exact teacher-forced mask vs recurrent `.step()` equivalence and strict `0` access
     to `unseen_grade_io`.

Strict Architectural & Anti-Cheat Invariants:
  - One-way imports ONLY: `code_anchor/ -> model/` (`GatedDeltaNetStreamV6`, `MPSafeLayerNorm`, `_fp32_guard`).
  - MPS/CPU Safety (`#131`): ZERO `.index_copy_`, ZERO unconditional `non_blocking=True`.
  - Self-contained 0-download offline execution (`HF_HUB_OFFLINE=1`).
"""

from __future__ import annotations

import ast
import copy
import hashlib
import math
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from code_anchor.cartridges.repo_cartridge_scanner import (
    RICH_IO_FEAT_DIM,
    RichCallSiteBehaviorRightBrain,
    ScannedFunctionEntry,
    encode_rich_callsite_io_beat,
)
from code_anchor.l0_ast.rich_type_compiler import (
    CANONICAL_INT_VALUES,
    CANONICAL_STR_LITERAL_MAP,
    L1_RICH_SYM_COUNT,
    L1_RICH_SYM_TO_ID,
    MAX_INDENT_DEPTH,
    NUM_RICH_SYM_ANCHORS,
    RICH_FRESH_SYM_ID,
    RICH_NONE_SYM_ID,
    RICH_OP_TO_ID,
    RICH_OP_VOCAB,
    RichCompiledFunction,
    RichStatementBeatFrame,
    RichUniversalSlotAnchorBank,
    _is_non_bool_number,
    assemble_rich_function_source,
    build_rich_op_arity_slot_masks,
    build_rich_op_valid_mask,
    compile_rich_function_ast,
    decode_rich_anchor_id_to_symbol,
    detokenize_rich_statement_surface,
    encode_rich_beat_slot_ids,
    encode_rich_symbol_to_anchor_id,
    get_rich_op_arity_spec,
    is_header_op,
    split_indented_op,
    verify_or_repair_rich_nonar_surface,
    verify_rich_complete_function,
)
from code_anchor.probes.exec_repair_loop import (
    RESID_PER_IO_DIM,
    DecoupledExecStateHead,
    RepairRoundTrace,
    RepairSynthesisResult,
    _pick_kth_masked,
    compute_parsimony_penalty,
    safe_unit_sphere,
)
from code_anchor.probes.step2b_rich_repo_probe import (
    RichPromptResidualObs,
    evaluate_rich_candidate_on_prompt_io,
)
from code_anchor.probes.universal_brain_harness import (
    CallosumIndep4SlotHead,
    NonARSimplexCodeLeftBrain,
    to_device_safe,
)
from code_anchor.protocol import ExecutionStateDeltaSpec, SlotRole, UniversalAnchorSpec
from model.phase5_v6_reasoning_deltanet import (
    GatedDeltaNetStreamV6,
    MPSafeLayerNorm,
    _fp32_guard,
)

# ---------------------------------------------------------------------------
# 1. Constants & Phase Tags
# ---------------------------------------------------------------------------

ZH_BUCKET_SIZE: int = 2048
EN_BUCKET_SIZE: int = 2048
SYM_VOCAB_SIZE: int = 128
MAX_NL_TOKENS: int = 48
NUM_INTENT_BEATS: int = 2
MAX_PROMPT_SHOTS: int = 4

LANG_EN: int = 0
LANG_ZH: int = 1
LANG_SYM: int = 2

PHASE_NL_INTENT_0: int = 0
PHASE_NL_INTENT_1: int = 1
PHASE_IO_GOAL: int = 2
PHASE_DRAFT_BEAT: int = 3
PHASE_RESIDUAL_BEAT: int = 4
PHASE_TARGET_BEAT: int = 5
NUM_DUAL_PHASES: int = 6

_SHARED_CODE_SYMBOLS: Tuple[str, ...] = (
    "<PAD>",
    "x",
    "y",
    "''",
    "' '",
    "'_'",
    "'-'",
    "','",
    "'.'",
    "'/'",
    "':'",
    "'\\n'",
    "'0'",
    "'a'",
    "[]",
    "{}",
    "true",
    "false",
    "none",
    ">=",
    "<=",
    "!=",
    "==",
    ">",
    "<",
    "//",
    "%",
    "+",
    "-",
    "*",
    "-5",
    "-4",
    "-3",
    "-2",
    "-1",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "16",
    "32",
    "64",
    "100",
    "400",
)
_SYM_TO_ID: Dict[str, int] = {s: i for i, s in enumerate(_SHARED_CODE_SYMBOLS)}
assert len(_SHARED_CODE_SYMBOLS) <= SYM_VOCAB_SIZE

_EN_STOPWORDS: Set[str] = {
    "a", "an", "the", "of", "it", "its", "be", "is", "are", "was", "were",
    "been", "being", "that", "this", "these", "those", "which", "will", "would",
    "can", "may", "do", "does", "has", "have", "had", "we", "you", "our",
    "given", "input", "inputs", "parameter", "parameters", "argument", "arguments",
}

_TOKEN_PATTERN = re.compile(
    r"'(?:\\n|[^']){0,3}'|\"(?:\\n|[^\"]){0,3}\"|-\d+|\d+|//|>=|<=|!=|==|[a-zA-Z_][a-zA-Z0-9_]*|[\u4e00-\u9fff]|[><%+\-*]"
)


def _stable_bucket(key: str, num_buckets: int) -> int:
    """Deterministic cross-platform SHA1 hash bucket in `[1, num_buckets - 1]` (0 reserved for PAD)."""
    digest = hashlib.sha1(key.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], byteorder="little", signed=False)
    return 1 + (val % (num_buckets - 1))


def _light_en_stem(word: str) -> str:
    """Deterministic lightweight English morphological stemmer (zero external downloads)."""
    w = word.lower()
    if len(w) <= 4:
        return w
    if w.endswith("ies") and len(w) > 5:
        return w[:-3] + "y"
    for suf in ("ing", "ed", "es", "ly", "er", "or", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            stem = w[: -len(suf)]
            if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
                stem = stem[:-1]
            return stem
    return w


# ---------------------------------------------------------------------------
# 2. Deterministic Zero-Download Bilingual Subword Tokenizer & Lexical BoW
# ---------------------------------------------------------------------------


class BilingualSubwordTokenizer:
    """Deterministic offline `ZH` / `EN` character + subword + code-symbol tokenizer."""

    def __init__(self, max_tokens: int = MAX_NL_TOKENS) -> None:
        self.max_tokens = int(max_tokens)

    @staticmethod
    def detect_language(text: str) -> str:
        cjk_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        return "zh" if cjk_count >= 2 else "en"

    @staticmethod
    def _normalize_quoted_literal(tok: str) -> Optional[str]:
        if len(tok) >= 2 and tok[0] in ("'", '"') and tok[-1] == tok[0]:
            inner = tok[1:-1]
            cand = f"'{inner}'"
            if cand in _SYM_TO_ID:
                return cand
        return None

    def tokenize_to_streams(
        self,
        text: str,
        lang: Optional[str] = None,
    ) -> Tuple[List[int], List[int], List[int]]:
        """Encode `text` into `(lang_stream_ids, main_tok_ids, subword_tok_ids)` up to `max_tokens`.

        - `lang_stream_ids[i] in {LANG_EN (0), LANG_ZH (1), LANG_SYM (2)}`
        - Code variables (`x`, `y`), signed numbers (`-1`, `0`, `10`, ...), and quoted literals
          (`'_'`, `'-'`, `' '`, `''`, `':'`) map directly to shared `LANG_SYM` IDs across BOTH
          languages while natural-language words/characters stay strictly in per-language centered
          `LANG_ZH` vs `LANG_EN` streams (`#134` anti-collapse).
        """
        detected = lang if lang in ("zh", "en") else self.detect_language(text)
        raw_matches = _TOKEN_PATTERN.findall(text)

        streams: List[int] = []
        main_ids: List[int] = []
        sub_ids: List[int] = []

        # Map textual literal names in ZH/EN to canonical symbol tokens alongside words
        lower_txt = text.lower()
        prev_cjk: Optional[str] = None

        for raw_tok in raw_matches:
            if len(streams) >= self.max_tokens:
                break

            q_lit = self._normalize_quoted_literal(raw_tok)
            if q_lit is not None:
                streams.append(LANG_SYM)
                main_ids.append(_SYM_TO_ID[q_lit])
                sub_ids.append(_SYM_TO_ID[q_lit])
                prev_cjk = None
                continue

            low = raw_tok.lower()
            if low in _SYM_TO_ID:
                streams.append(LANG_SYM)
                main_ids.append(_SYM_TO_ID[low])
                sub_ids.append(_SYM_TO_ID[low])
                prev_cjk = None
                continue

            if len(raw_tok) == 1 and "\u4e00" <= raw_tok <= "\u9fff":
                c_id = _stable_bucket(f"zh_ch:{raw_tok}", ZH_BUCKET_SIZE)
                bg_id = (
                    _stable_bucket(f"zh_bg:{prev_cjk}{raw_tok}", ZH_BUCKET_SIZE)
                    if prev_cjk is not None
                    else c_id
                )
                streams.append(LANG_ZH)
                main_ids.append(c_id)
                sub_ids.append(bg_id)
                prev_cjk = raw_tok
                continue

            prev_cjk = None
            if low in _EN_STOPWORDS and detected == "en":
                continue
            stem = _light_en_stem(low)
            w_id = _stable_bucket(f"en_w:{low}", EN_BUCKET_SIZE)
            # Combine stem + leading/trailing 3-gram in subword bucket
            tri = stem[:4] if len(stem) >= 4 else stem
            s_id = _stable_bucket(f"en_st:{stem}:{tri}", EN_BUCKET_SIZE)
            streams.append(LANG_EN)
            main_ids.append(w_id)
            sub_ids.append(s_id)

        # Append explicit delimiter symbol cues when written out verbally (e.g. "underscore"/"下划线")
        verbal_lits: List[str] = []
        if ("underscore" in lower_txt or "下划线" in text) and "'_'" not in text:
            verbal_lits.append("'_'")
        if ("hyphen" in lower_txt or "dash" in lower_txt or "连字符" in text or "短横" in text) and "'-'" not in text:
            verbal_lits.append("'-'")
        if ("space" in lower_txt or "空格" in text) and (
            "replace" in lower_txt or "turn" in lower_txt or "convert" in lower_txt
            or "substitute" in lower_txt or "替换" in text or "换成" in text or "转为" in text or "改写" in text
        ):
            verbal_lits.append("' '")
        for vl in verbal_lits:
            if len(streams) < self.max_tokens:
                streams.append(LANG_SYM)
                main_ids.append(_SYM_TO_ID[vl])
                sub_ids.append(_SYM_TO_ID[vl])

        if not streams:
            streams = [LANG_ZH if detected == "zh" else LANG_EN]
            main_ids = [1]
            sub_ids = [1]

        return streams[: self.max_tokens], main_ids[: self.max_tokens], sub_ids[: self.max_tokens]

    def encode_batch(
        self,
        texts: Sequence[str],
        device: torch.device,
        langs: Optional[Sequence[Optional[str]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batch-encode `texts` -> `(stream_ids, main_ids, sub_ids, mask)` of shape `(B, L_max)`."""
        bsz = len(texts)
        encoded = [
            self.tokenize_to_streams(t, lang=(langs[i] if langs is not None else None))
            for i, t in enumerate(texts)
        ]
        max_len = max(1, min(self.max_tokens, max(len(e[0]) for e in encoded)))

        st_mat = torch.zeros((bsz, max_len), dtype=torch.long)
        mn_mat = torch.zeros((bsz, max_len), dtype=torch.long)
        sb_mat = torch.zeros((bsz, max_len), dtype=torch.long)
        mk_mat = torch.zeros((bsz, max_len), dtype=torch.bool)

        for i, (st, mn, sb) in enumerate(encoded):
            ln = min(len(st), max_len)
            st_mat[i, :ln] = torch.tensor(st[:ln], dtype=torch.long)
            mn_mat[i, :ln] = torch.tensor(mn[:ln], dtype=torch.long)
            sb_mat[i, :ln] = torch.tensor(sb[:ln], dtype=torch.long)
            mk_mat[i, :ln] = True

        return (
            to_device_safe(st_mat, device),
            to_device_safe(mn_mat, device),
            to_device_safe(sb_mat, device),
            to_device_safe(mk_mat, device),
        )

    @staticmethod
    def encode_surface_lexical_bow(text: str, dim: int = 1024) -> torch.Tensor:
        """Zero-parameter L2-normalized surface character/word N-gram bag for `B0_LexicalNearestTrain`."""
        vec = torch.zeros((dim,), dtype=torch.float32)
        low = text.lower().strip()
        # Surface words + CJK unigrams/bigrams + char 3-grams
        words = re.findall(r"[a-z0-9_']+|-?\d+|[\u4e00-\u9fff]", low)
        for idx, tok in enumerate(words):
            b1 = _stable_bucket(f"bow1:{tok}", dim)
            vec[b1] += 1.0
            if idx + 1 < len(words):
                b2 = _stable_bucket(f"bow2:{tok}_{words[idx + 1]}", dim)
                vec[b2] += 1.25
        for i in range(max(0, len(low) - 2)):
            tri = low[i : i + 3]
            if not tri.isspace():
                vec[_stable_bucket(f"bowc3:{tri}", dim)] += 0.35
        norm = float(vec.norm(p=2).item())
        return vec / max(norm, 1e-6)


# ---------------------------------------------------------------------------
# 3. Auto-Probed L3 Behavioral Card Builder (`0%` `orig_name` Leakage!)
# ---------------------------------------------------------------------------


def build_auto_probed_behavioral_card(
    entry: ScannedFunctionEntry,
    dir_flag: int = 0,
) -> Tuple[str, str]:
    """Synthesize a brief bilingual `(zh_card, en_card)` strictly from anonymized AST + probe shots.

    Anti-Leakage Invariant (`#080`):
      Reads ONLY `entry.executable_source` (which is already anonymized `def fn_xx(v0, v1): ...`
      with docstrings stripped and `audit_anonymization` passed), `entry.param_types`,
      `entry.return_type`, and `entry.support_io` / `entry.swapped_support_io`.
      NEVER reads `entry.orig_name` or `entry.source_file`!
    """
    mod = ast.parse(entry.executable_source)
    fn_node = [n for n in mod.body if isinstance(n, ast.FunctionDef)][0]
    params = [a.arg for a in fn_node.args.args]

    if entry.arity == 1:
        caller_arg = "y" if dir_flag == 1 else "x"
        t_in = entry.param_types[0]
        sig_en = f"unary helper on {caller_arg} ({t_in} -> {entry.return_type})"
        sig_zh = f"单参数辅助函数 作用于 {caller_arg} ({t_in} -> {entry.return_type})"
        p0_var, p1_var = params[0], None
        a0_label, a1_label = caller_arg, ""
    else:
        if dir_flag == 0:
            t0, t1 = entry.param_types[0], entry.param_types[1]
            a0_label, a1_label = "x", "y"
        else:
            t0, t1 = entry.param_types[1], entry.param_types[0]
            a0_label, a1_label = "y", "x"
        p0_var, p1_var = params[0], params[1]
        sig_en = f"binary helper ({a0_label}:{t0}, {a1_label}:{t1}) -> {entry.return_type}"
        sig_zh = f"双参数辅助函数 ({a0_label}:{t0}, {a1_label}:{t1}) -> {entry.return_type}"

    # Inspect anonymized AST operations & constants
    methods: List[str] = []
    builtins_used: List[str] = []
    binops: List[str] = []
    cmpops: List[str] = []
    str_consts: List[str] = []
    int_consts: List[int] = []
    has_for = False
    has_while = False
    has_if = False
    has_slice_prefix = False
    has_slice_suffix = False

    for node in ast.walk(fn_node):
        if isinstance(node, ast.For):
            has_for = True
        elif isinstance(node, ast.While):
            has_while = True
        elif isinstance(node, ast.If):
            has_if = True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                methods.append(node.func.attr)
            elif isinstance(node.func, ast.Name):
                builtins_used.append(node.func.id)
        elif isinstance(node, ast.BinOp):
            op_nm = {
                ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul",
                ast.FloorDiv: "floordiv", ast.Div: "div", ast.Mod: "mod",
                ast.BitAnd: "bitand", ast.BitOr: "bitor", ast.BitXor: "bitxor",
                ast.LShift: "lshift", ast.RShift: "rshift",
            }.get(type(node.op), "op")
            binops.append(op_nm)
        elif isinstance(node, ast.Compare) and node.ops:
            c_nm = {
                ast.Gt: "gt", ast.GtE: "ge", ast.Lt: "lt", ast.LtE: "le",
                ast.Eq: "eq", ast.NotEq: "ne", ast.In: "in", ast.NotIn: "notin",
            }.get(type(node.ops[0]), "cmp")
            cmpops.append(c_nm)
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            if node.slice.upper is not None and node.slice.lower is None:
                has_slice_prefix = True
            elif node.slice.lower is not None and node.slice.upper is None:
                has_slice_suffix = True
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, str) and len(node.value) <= 10:
                str_consts.append(repr(node.value))
            elif isinstance(node.value, int) and not isinstance(node.value, bool):
                int_consts.append(int(node.value))

    # Determine directional operand role in key asymmetric expressions (e.g. 4*a0 - a1 vs bisect)
    unparsed_anon = ast.unparse(fn_node)
    if p0_var and a0_label:
        unparsed_dir = re.sub(rf"\b{re.escape(p0_var)}\b", f"ARG({a0_label})", unparsed_anon)
    else:
        unparsed_dir = unparsed_anon
    if p1_var and a1_label:
        unparsed_dir = re.sub(rf"\b{re.escape(p1_var)}\b", f"ARG({a1_label})", unparsed_dir)

    en_cues: List[str] = [sig_en]
    zh_cues: List[str] = [sig_zh]

    if has_while and "floordiv" in binops and ("lt" in cmpops or "gt" in cmpops):
        if "lt" in cmpops and "gt" not in cmpops:
            en_cues.append(f"binary search left insertion index in sorted list {a0_label} for target {a1_label}")
            zh_cues.append(f"在有序列表 {a0_label} 中二分查找目标 {a1_label} 的左侧插入下标")
        else:
            en_cues.append(f"binary search right insertion index in sorted list {a0_label} after target {a1_label}")
            zh_cues.append(f"在有序列表 {a0_label} 中二分查找目标 {a1_label} 的右侧插入下标")
    if "capitalize" in methods and "join" in methods:
        en_cues.append(f"split words capitalize title-case and join spaces on {a0_label}")
        zh_cues.append(f"将字符串 {a0_label} 按词切分并将首字母大写后以空格拼接")
    if 400 in int_consts and 100 in int_consts and 4 in int_consts:
        if entry.return_type == "bool":
            en_cues.append(f"check leap year divisibility by 4 100 400 on {a0_label}")
            zh_cues.append(f"判断年份 {a0_label} 是否满足 4 100 400 闰年整除条件")
        elif "sub" in binops:
            en_cues.append(f"count leap years between {a0_label} and {a1_label} via 4 100 400")
            zh_cues.append(f"统计年份区间 {a0_label} 到 {a1_label} 之间的闰年数量")
    if 365 in int_consts:
        en_cues.append(f"cumulative days before year {a0_label}")
        zh_cues.append(f"计算年份 {a0_label} 之前的累计天数")

    if "strip" in methods:
        en_cues.append("trim outer whitespace")
        zh_cues.append("去除首尾空白")
    if "lower" in methods:
        en_cues.append("lowercase")
        zh_cues.append("转为小写")
    if "upper" in methods:
        en_cues.append("uppercase")
        zh_cues.append("转为大写")
    if "replace" in methods:
        en_cues.append(f"replace substring constants {','.join(str_consts[:2])}")
        zh_cues.append(f"替换子串分隔符 {','.join(str_consts[:2])}")
    if has_slice_prefix:
        en_cues.append(f"prefix slice first {a1_label} items/chars of {a0_label}")
        zh_cues.append(f"截取 {a0_label} 的前 {a1_label} 位前缀")
    if has_slice_suffix:
        en_cues.append(f"suffix slice from offset {a1_label} onward on {a0_label}")
        zh_cues.append(f"从下标 {a1_label} 起截取 {a0_label} 的后缀")
    if "sorted" in builtins_used:
        en_cues.append(f"sort elements of {a0_label} ascending")
        zh_cues.append(f"对列表 {a0_label} 升序排序")
    if has_for:
        en_cues.append(f"loop iterate over {a0_label}")
        zh_cues.append(f"遍历列表 {a0_label}")
    if "append" in methods:
        en_cues.append("filter collect matching elements into list")
        zh_cues.append("筛选符合条件的元素收集为新列表")
    if "sum" in builtins_used or (has_for and "add" in binops and 1 not in int_consts):
        en_cues.append("accumulate sum of elements")
        zh_cues.append("累加元素总和")
    if has_for and "add" in binops and 1 in int_consts:
        en_cues.append("count number of matching elements")
        zh_cues.append("统计满足条件的元素个数")
    if "get" in methods or ("in" in cmpops and "dict" in ",".join(entry.param_types)):
        en_cues.append(f"dictionary lookup key {a1_label} in mapping {a0_label}")
        zh_cues.append(f"在字典映射 {a0_label} 中查找键 {a1_label}")
    if "len" in builtins_used:
        en_cues.append("length/size len")
        zh_cues.append("长度或键数量")
    if "max" in builtins_used:
        en_cues.append("clamp floor max")
        zh_cues.append("下限保底 max")
    if "gt" in cmpops:
        en_cues.append(f"strictly greater than {a1_label} (>)")
        zh_cues.append(f"严格大于阈值 {a1_label} (>)")
    if "ge" in cmpops:
        en_cues.append(f"at least {a1_label} (>=)")
        zh_cues.append(f"不小于阈值 {a1_label} (>=)")
    if binops:
        en_cues.append("arith:" + ",".join(sorted(set(binops))))
        zh_cues.append("运算:" + ",".join(sorted(set(binops))))
    if int_consts:
        small_ints = [str(c) for c in int_consts if -10 <= c <= 20]
        if small_ints:
            en_cues.append("consts:" + ",".join(small_ints[:4]))
            zh_cues.append("常数:" + ",".join(small_ints[:4]))
    if "ARG(" in unparsed_dir and len(unparsed_dir) <= 180:
        # Include compact anonymized expression skeleton (contains only v0/v1 -> ARG(x)/ARG(y), zero orig_name!)
        body_lines = [ln.strip() for ln in unparsed_dir.splitlines()[1:] if ln.strip()]
        skel = " ; ".join(body_lines)[:110]
        en_cues.append(f"ast:{skel}")
        zh_cues.append(f"结构:{skel}")

    return (" | ".join(zh_cues), " | ".join(en_cues))


# ---------------------------------------------------------------------------
# 4. Bilingual 4-Slot Propositional Intent Frame Encoder (`UniversalAnchorSpec`)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# BUG FIX & GRAVEYARD GUARD DOCUMENTATION (`#134` Shared-Midpoint Antipodal Collapse):
# (1) Problem Prevented: Mapping Chinese (`ZH`) and English (`EN`) tokens through a single
#     uncentered embedding table or regressing `(z_zh, z_en)` solely toward their floating
#     midpoint `(z_zh + z_en) / 2` creates language-ID centroid offsets (`mu_zh != mu_en`)
#     and antipodal residual collapse around the midpoint (`#134`).
# (2) Resolution Logic: `BilingualIntentFrameEncoder` enforces per-language vocabulary
#     mean-centering (`E_zh - mean(E_zh)`, `E_en - mean(E_en)`) + separate per-language
#     `MPSafeLayerNorm` layers BEFORE entering the shared `Bi-GatedDeltaNetStreamV6` trunk,
#     and grounds BOTH `z_zh` and `z_en` directly onto fixed orthonormal `256-D` cross-polytope
#     `RichUniversalSlotAnchorBank` targets + symmetric cross-lingual InfoNCE (`tau=0.07`).
# (3) Subsequent Development Caveats: Keep `ZH` and `EN` natural-language vocabularies in
#     their dedicated centered streams (`LANG_ZH`, `LANG_EN`), sharing only explicit formal
#     code symbols (`x`, `y`, numbers, quoted literals) in `LANG_SYM`.
# ---------------------------------------------------------------------------
class BilingualIntentFrameEncoder(nn.Module):
    """Maps `ZH` or `EN` NL specifications into `UniversalAnchorSpec (K_e = 4 x 256-D)` frames."""

    def __init__(
        self,
        spec: UniversalAnchorSpec = UniversalAnchorSpec(),
        hidden_dim: int = 192,
        num_layers: int = 2,
        num_heads: int = 4,
        num_intent_beats: int = NUM_INTENT_BEATS,
    ) -> None:
        super().__init__()
        assert spec.num_slots == 4 and spec.slot_dim == 256 and spec.unit_sphere_per_slot
        self.spec = spec
        self.hidden_dim = int(hidden_dim)
        self.slot_dim = spec.slot_dim
        self.num_slots = spec.num_slots
        self.num_intent_beats = int(num_intent_beats)
        self.tokenizer = BilingualSubwordTokenizer(max_tokens=MAX_NL_TOKENS)

        # Per-language main & subword embeddings (centered dynamically in `_embed_centered_tokens`)
        self.en_main_emb = nn.Embedding(EN_BUCKET_SIZE, self.hidden_dim, padding_idx=0)
        self.en_sub_emb = nn.Embedding(EN_BUCKET_SIZE, self.hidden_dim, padding_idx=0)
        self.zh_main_emb = nn.Embedding(ZH_BUCKET_SIZE, self.hidden_dim, padding_idx=0)
        self.zh_sub_emb = nn.Embedding(ZH_BUCKET_SIZE, self.hidden_dim, padding_idx=0)
        self.sym_emb = nn.Embedding(SYM_VOCAB_SIZE, self.hidden_dim, padding_idx=0)

        self.en_norm = MPSafeLayerNorm(self.hidden_dim)
        self.zh_norm = MPSafeLayerNorm(self.hidden_dim)
        self.sym_norm = MPSafeLayerNorm(self.hidden_dim)

        # Bidirectional linear-state GatedDeltaNet over read-only NL specification tokens
        d_head = max(16, self.hidden_dim // num_heads)
        self.fwd_deltanet = GatedDeltaNetStreamV6(
            hidden_dim=self.hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            d_k=d_head,
            d_v=d_head,
        )
        self.bwd_deltanet = GatedDeltaNetStreamV6(
            hidden_dim=self.hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            d_k=d_head,
            d_v=d_head,
        )
        ctx_dim = self.hidden_dim * 2
        self.ctx_norm = MPSafeLayerNorm(ctx_dim)

        # Orthogonal Role-Query Slot Attention: (num_intent_beats * 4 + 4 primary) = 12 queries, ZERO pos_emb (#040)
        total_queries = (self.num_intent_beats + 1) * self.num_slots
        q_init, _ = torch.linalg.qr(torch.randn(ctx_dim, ctx_dim, dtype=torch.float32))
        self.role_queries = nn.Parameter(q_init[:total_queries, :ctx_dim].contiguous() * 0.5)
        self.key_proj = nn.Linear(ctx_dim, ctx_dim, bias=False)
        self.val_proj = nn.Linear(ctx_dim, ctx_dim, bias=False)

        self.slot_out_proj = nn.Sequential(
            MPSafeLayerNorm(ctx_dim * 2),
            nn.Linear(ctx_dim * 2, self.slot_dim),
            nn.SiLU(),
            nn.Linear(self.slot_dim, self.slot_dim),
        )

        # Universal L3 Behavioral-Card Cross-Attention Router (Hop 1 = Beat 0, Hop 2 = Beat 1)
        self.card_query_proj = nn.Sequential(
            MPSafeLayerNorm(self.num_slots * self.slot_dim + ctx_dim),
            nn.Linear(self.num_slots * self.slot_dim + ctx_dim, self.slot_dim),
            nn.SiLU(),
            nn.Linear(self.slot_dim, self.slot_dim),
        )
        self.l3_gate_head = nn.Sequential(
            MPSafeLayerNorm(self.num_slots * self.slot_dim + ctx_dim),
            nn.Linear(self.num_slots * self.slot_dim + ctx_dim, 1),
        )

    def _embed_centered_tokens(
        self,
        stream_ids: torch.Tensor,
        main_ids: torch.Tensor,
        sub_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Per-language vocabulary-centered token lookup avoiding `#134` language centroid offset."""
        with _fp32_guard(stream_ids.device):
            en_mw = self.en_main_emb.weight
            en_sw = self.en_sub_emb.weight
            en_m_cent = en_mw - en_mw[1:].mean(dim=0, keepdim=True)
            en_s_cent = en_sw - en_sw[1:].mean(dim=0, keepdim=True)

            zh_mw = self.zh_main_emb.weight
            zh_sw = self.zh_sub_emb.weight
            zh_m_cent = zh_mw - zh_mw[1:].mean(dim=0, keepdim=True)
            zh_s_cent = zh_sw - zh_sw[1:].mean(dim=0, keepdim=True)

            en_tok = self.en_norm(
                F.embedding(main_ids.clamp(0, EN_BUCKET_SIZE - 1), en_m_cent, padding_idx=0)
                + 0.65 * F.embedding(sub_ids.clamp(0, EN_BUCKET_SIZE - 1), en_s_cent, padding_idx=0)
            )
            zh_tok = self.zh_norm(
                F.embedding(main_ids.clamp(0, ZH_BUCKET_SIZE - 1), zh_m_cent, padding_idx=0)
                + 0.65 * F.embedding(sub_ids.clamp(0, ZH_BUCKET_SIZE - 1), zh_s_cent, padding_idx=0)
            )
            sym_tok = self.sym_norm(self.sym_emb(main_ids.clamp(0, SYM_VOCAB_SIZE - 1)))

            is_zh = (stream_ids == LANG_ZH).unsqueeze(-1)
            is_sym = (stream_ids == LANG_SYM).unsqueeze(-1)
            out = torch.where(is_sym, sym_tok, torch.where(is_zh, zh_tok, en_tok))
            return out * mask.float().unsqueeze(-1)

    @staticmethod
    def _reverse_valid_prefix(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Reverse each sequence's valid prefix `[0..len_i-1]` cleanly without `.index_copy_`."""
        bsz, seq_len, _ = x.shape
        lengths = mask.long().sum(dim=1, keepdim=True)  # (B, 1)
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(bsz, seq_len)
        rev_idx = torch.where(pos < lengths, (lengths - 1 - pos).clamp(min=0), pos)
        return torch.gather(x, dim=1, index=rev_idx.unsqueeze(-1).expand_as(x))

    def encode_from_pretokenized(
        self,
        stream_ids: torch.Tensor,
        main_ids: torch.Tensor,
        sub_ids: torch.Tensor,
        mask: torch.Tensor,
        c_l3: Optional[torch.Tensor] = None,
        l3_card_embs: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Fast forward over pre-tokenized `(B, L)` tensors without repeated string regex/hashing."""
        dev = stream_ids.device
        max_l = max(1, int(mask.long().sum(dim=1).max().item()))
        if max_l < stream_ids.size(1):
            stream_ids = stream_ids[:, :max_l]
            main_ids = main_ids[:, :max_l]
            sub_ids = sub_ids[:, :max_l]
            mask = mask[:, :max_l]
        tok_x = self._embed_centered_tokens(stream_ids, main_ids, sub_ids, mask)

        h_fwd = self.fwd_deltanet(tok_x, mask=mask)
        rev_x = self._reverse_valid_prefix(tok_x, mask)
        h_bwd_rev = self.bwd_deltanet(rev_x, mask=mask)
        h_bwd = self._reverse_valid_prefix(h_bwd_rev, mask)

        h_ctx = self.ctx_norm(torch.cat([h_fwd, h_bwd], dim=-1))  # (B, L, 2H)
        m_f = mask.float().unsqueeze(-1)
        h_mean = (h_ctx * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)  # (B, 2H)

        bsz, _, ctx_dim = h_ctx.shape
        n_q = self.role_queries.size(0)
        with _fp32_guard(dev):
            keys = self.key_proj(h_ctx.float())
            vals = self.val_proj(h_ctx.float())
            q = self.role_queries.float().unsqueeze(0).expand(bsz, n_q, ctx_dim)
            scores = torch.bmm(q, keys.transpose(1, 2)) / math.sqrt(float(ctx_dim))
            scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))
            attn_w = F.softmax(scores, dim=-1)
            q_ctx = torch.bmm(attn_w, vals)

        global_rep = h_mean.unsqueeze(1).expand(bsz, n_q, ctx_dim)
        raw_slots = self.slot_out_proj(torch.cat([q_ctx, global_rep], dim=-1))
        unit_all = safe_unit_sphere(raw_slots)

        b_slots = self.num_intent_beats * self.num_slots
        intent_beats = unit_all[:, :b_slots, :].view(bsz, self.num_intent_beats, self.num_slots, self.slot_dim)
        primary_frame = unit_all[:, b_slots:, :].view(bsz, self.num_slots, self.slot_dim)

        beat_flat = intent_beats.reshape(bsz, self.num_intent_beats, -1)
        h_exp = h_mean.unsqueeze(1).expand(bsz, self.num_intent_beats, ctx_dim)
        l3_in = torch.cat([beat_flat, h_exp], dim=-1)
        l3_queries = safe_unit_sphere(self.card_query_proj(l3_in))  # (B, 2, 256)
        l3_gate_logits = self.l3_gate_head(l3_in).squeeze(-1)       # (B, 2)

        if c_l3 is not None and l3_card_embs is not None and c_l3.size(0) > 0:
            with _fp32_guard(dev):
                c_u = safe_unit_sphere(c_l3)
                cards_u = safe_unit_sphere(l3_card_embs)
                sims = torch.einsum("bhd,md->bhm", l3_queries, cards_u) / 0.07
                ret_c = torch.einsum("bhm,md->bhd", F.softmax(sims, dim=-1), c_u)
                g_prob = torch.sigmoid(l3_gate_logits).unsqueeze(-1)
                s2_orig = intent_beats[:, :, 2, :]
                s2_routed = safe_unit_sphere((1.0 - g_prob) * s2_orig + g_prob * ret_c)
                intent_beats = torch.stack(
                    [intent_beats[:, :, 0, :], intent_beats[:, :, 1, :], s2_routed, intent_beats[:, :, 3, :]],
                    dim=2,
                )

        return {
            "primary_frame": primary_frame,
            "intent_beats": intent_beats,
            "l3_queries": l3_queries,
            "l3_gate_logits": l3_gate_logits,
            "h_mean": h_mean,
        }

    def encode_all(
        self,
        texts: Sequence[str],
        device: Optional[torch.device] = None,
        langs: Optional[Sequence[Optional[str]]] = None,
        c_l3: Optional[torch.Tensor] = None,
        l3_card_embs: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode `texts` into `primary_frame: (B, 4, 256)`, `intent_beats: (B, 2, 4, 256)`, and L3 queries."""
        dev = device if device is not None else self.en_main_emb.weight.device
        stream_ids, main_ids, sub_ids, mask = self.tokenizer.encode_batch(texts, device=dev, langs=langs)
        return self.encode_from_pretokenized(
            stream_ids, main_ids, sub_ids, mask, c_l3=c_l3, l3_card_embs=l3_card_embs
        )

    def forward(
        self,
        texts: Sequence[str],
        device: Optional[torch.device] = None,
        langs: Optional[Sequence[Optional[str]]] = None,
    ) -> torch.Tensor:
        """Return holistic `UniversalAnchorSpec` `(B, 4, 256)` unit-sphere propositional frame."""
        return self.encode_all(texts, device=device, langs=langs)["primary_frame"]

    @torch.no_grad()
    def encode_mounted_l3_cards(
        self,
        entries: Sequence[ScannedFunctionEntry],
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Encode auto-probed bilingual behavioral cards for `2M` directional L3 rows into `(2M, 256)`."""
        dev = device if device is not None else self.en_main_emb.weight.device
        zh_cards: List[str] = []
        en_cards: List[str] = []
        for entry in entries:
            for dir_f in (0, 1):
                zc, ec = build_auto_probed_behavioral_card(entry, dir_flag=dir_f)
                zh_cards.append(zc)
                en_cards.append(ec)
        out_zh = self.encode_all(zh_cards, device=dev, langs=["zh"] * len(zh_cards))["l3_queries"][:, 0, :]
        out_en = self.encode_all(en_cards, device=dev, langs=["en"] * len(en_cards))["l3_queries"][:, 0, :]
        return safe_unit_sphere(0.5 * out_zh + 0.5 * out_en)


# ---------------------------------------------------------------------------
# 5. Canonical 2-Beat Propositional Target Builder & Stage-A Concept Pretraining
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_canonical_2beat_intent_targets(
    slot_ids_seq: Sequence[Tuple[int, int, int, int]],
    anchor_bank: RichUniversalSlotAnchorBank,
    device: torch.device,
    l3_rows_seq: Optional[Sequence[int]] = None,
    c_l3: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map a compiled function's `T` 4-slot beats into `(intent_2beats: (2, 4, 256), primary: (4, 256))`.

    Because `RichUniversalSlotAnchorBank` is a `256-D` cross-polytope orthonormal basis, spherical
    superposition of stage-1 (`[0..mid-1]`) and stage-2 (`[mid..end]`) non-trivial content beats
    losslessly preserves every constituent op/symbol anchor on `S^{255}` while keeping L3 Slot-2
    directional vectors sharp.
    """
    s_t = to_device_safe(torch.tensor(list(slot_ids_seq), dtype=torch.long), device)
    frames = anchor_bank.embed_slot_ids(s_t).clone()  # (T, 4, 256)
    c_u = safe_unit_sphere(c_l3) if (c_l3 is not None and c_l3.size(0) > 0) else None

    if l3_rows_seq is not None and c_u is not None:
        for t_i, r_id in enumerate(l3_rows_seq):
            if r_id >= 0:
                frames[t_i, 2, :] = c_u[r_id]

    t_len = frames.size(0)
    # Filter out pure `RETURN_VAL(t_k)` boilerplate when `t_len >= 3` so Beat 1 focuses on substantive ops,
    # and skip `t0 = 0 / []` accumulator init when `FOR_ITER` + `D1@IF_*` + `D2@*` follow.
    content_indices: List[int] = list(range(t_len))
    if t_len >= 3:
        last_op = RICH_OP_VOCAB[slot_ids_seq[-1][0]]
        if last_op == "RETURN_VAL":
            content_indices = content_indices[:-1]
    if len(content_indices) >= 3:
        first_op = RICH_OP_VOCAB[slot_ids_seq[content_indices[0]][0]]
        second_op = RICH_OP_VOCAB[slot_ids_seq[content_indices[1]][0]]
        if first_op in ("ASSIGN_CONST", "ASSIGN_LIST") and second_op.startswith("FOR_"):
            # Drop `t0 = 0` and `for t1 in x:` from Beat 0 so Beat 0 = `D1@IF_*` and Beat 1 = `D2@BODY`!
            if len(content_indices) >= 4:
                content_indices = content_indices[2:]
            else:
                content_indices = content_indices[1:]

    if len(content_indices) == 1:
        b0 = frames[content_indices[0]]
        b1 = frames[min(t_len - 1, content_indices[0] + 1)]
    elif l3_rows_seq is not None and any(r >= 0 for r in l3_rows_seq):
        # Keep Hop-1 L3 call strictly isolated in Beat 0, and Hop-2 L3 or L1 post-op in Beat 1!
        b0 = frames[0]
        rest_idx = [idx for idx in content_indices if idx > 0]
        if not rest_idx:
            b1 = frames[-1]
        elif l3_rows_seq[rest_idx[0]] >= 0:
            # 2-hop L3: keep Slot 2 pure `c_u[row_hop2]`, blend Slot 0 with any return op!
            hop2_f = frames[rest_idx[0]].clone()
            if t_len - 1 > rest_idx[0]:
                ret_f = frames[t_len - 1]
                hop2_f[0] = safe_unit_sphere(hop2_f[0] + 0.75 * ret_f[0])
            b1 = safe_unit_sphere(hop2_f)
        else:
            b1 = safe_unit_sphere(frames[rest_idx].mean(dim=0))
    else:
        mid = max(1, len(content_indices) // 2)
        idx0 = content_indices[:mid]
        idx1 = content_indices[mid:]
        b0 = safe_unit_sphere(frames[idx0].mean(dim=0))
        b1 = safe_unit_sphere(frames[idx1].mean(dim=0))

    primary = safe_unit_sphere(0.55 * b0 + 0.45 * b1)
    return torch.stack([b0, b1], dim=0), primary


def _build_atomic_bilingual_concept_bank() -> List[Tuple[str, str, Tuple[str, str, str, str]]]:
    """Self-contained atomic single-operation bilingual (`ZH`, `EN`) lexicon grounding bank.

    Contains ONLY single-operation L0/L1 primitive concepts across active/passive/synonym phrasings
    (`0%` multi-step program templates, `0%` access to Held-Out Val tasks!).
    """
    raw_concepts: List[Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, str, str, str]]] = [
        (
            ("去除 x 首尾空白", "将 x 两端空格剔除", "裁掉字符串 x 头尾空白字符"),
            ("strip outer whitespace from x", "trim leading and trailing spaces of x", "after outer spaces are pruned from x"),
            ("ASSIGN_METH_STRIP", "<FRESH_VAR>", "x", "<NONE>"),
        ),
        (
            ("把 x 转为小写", "将字符串转为全小写形式", "转换为小写字母"),
            ("convert x to lowercase", "lowercase version of x", "turn characters into lower case"),
            ("ASSIGN_METH_LOWER", "<FRESH_VAR>", "x", "<NONE>"),
        ),
        (
            ("把 x 转为大写", "将字符串提升为全大写", "转换为大写字母"),
            ("convert x to uppercase", "uppercase version of x", "promote text to upper case"),
            ("ASSIGN_METH_UPPER", "<FRESH_VAR>", "x", "<NONE>"),
        ),
        (
            ("把空格悉数替换为下划线 '_'", "将空白改写为下划线", "空格换成 '_'"),
            ("replace spaces with underscores '_'", "spaces turned into underscores", "substitute ' ' with '_'"),
            ("ASSIGN_STR_REPLACE_UNDER", "<FRESH_VAR>", "x", "LIT:' '"),
        ),
        (
            ("把空格替换为连字符 '-'", "将空格换成短横线 '-'", "空格改写为 '-'"),
            ("replace spaces with hyphens '-'", "convert spaces into dashes '-'", "turn ' ' into '-'"),
            ("ASSIGN_STR_REPLACE_DASH", "<FRESH_VAR>", "x", "LIT:' '"),
        ),
        (
            ("将分隔符 y 替换为下划线 '_'", "把子串 y 换成下划线"),
            ("replace delimiter y with underscore '_'", "substitute y by '_'"),
            ("ASSIGN_STR_REPLACE_UNDER", "<FRESH_VAR>", "x", "y"),
        ),
        (
            ("剔除所有子串 y", "删除字符串中的 y", "将 y 替换为空串 ''"),
            ("remove every occurrence of y", "delete substring y from text", "strip out substring y"),
            ("ASSIGN_STR_REPLACE_EMPTY", "<FRESH_VAR>", "x", "y"),
        ),
        (
            ("把连字符 '-' 换成空格", "将短横线改写为空格 ' '"),
            ("replace hyphens '-' with spaces", "turn dashes '-' into spaces"),
            ("ASSIGN_STR_REPLACE_SPACE", "<FRESH_VAR>", "x", "LIT:'-'"),
        ),
        (
            ("把下划线 '_' 换成连字符 '-'", "下划线改写为短横线"),
            ("swap underscores '_' to dashes '-'", "replace '_' with hyphens '-'"),
            ("ASSIGN_STR_REPLACE_DASH", "<FRESH_VAR>", "x", "LIT:'_'"),
        ),
        (
            ("截取前 y 个字符前缀", "保留开头长度为 y 的前缀"),
            ("take the first y characters prefix", "slice prefix of length y"),
            ("ASSIGN_SLICE_PREFIX", "<FRESH_VAR>", "x", "y"),
        ),
        (
            ("从下标 y 起截取后缀", "丢弃前 y 项保留后续部分"),
            ("slice from index y onward", "drop the first y elements and keep suffix"),
            ("ASSIGN_SLICE_SUFFIX", "<FRESH_VAR>", "x", "y"),
        ),
        (
            ("在末尾拼接后缀 y", "求 x 与 y 的总和", "x 加上 y"),
            ("append suffix y to the end", "sum x and y together", "combine x plus y"),
            ("RETURN_ADD", "<RET>", "x", "y"),
        ),
        (
            ("把前缀 y 拼在前面", "将 y 置于前端拼接"),
            ("prepend y in front", "prefix y ahead of the string"),
            ("RETURN_ADD", "<RET>", "y", "x"),
        ),
        (
            ("计算 x 减去 y 的差值", "从 x 中扣除 y"),
            ("difference x minus y", "subtract y from x", "deduct y from x"),
            ("ASSIGN_SUB", "<FRESH_VAR>", "x", "y"),
        ),
        (
            ("返回 y 减去 x", "用 y 扣去 x"),
            ("return y minus x", "subtract x from y"),
            ("RETURN_SUB", "<RET>", "y", "x"),
        ),
        (
            ("x 与 y 的乘积", "x 乘以 y"),
            ("product of x and y", "multiply x by y"),
            ("ASSIGN_MUL", "<FRESH_VAR>", "x", "y"),
        ),
        (
            ("求 x 的平方", "x 自乘平方"),
            ("square x", "x squared"),
            ("ASSIGN_MUL", "<FRESH_VAR>", "x", "x"),
        ),
        (
            ("x 的两倍", "将数值翻倍乘 2"),
            ("twice x", "double the value times 2"),
            ("RETURN_MUL", "<RET>", "x", "LIT:2"),
        ),
        (
            ("3 倍", "乘以 3"),
            ("triple times 3", "three times"),
            ("RETURN_MUL", "<RET>", "x", "LIT:3"),
        ),
        (
            ("4 倍", "四倍"),
            ("quadruple times 4", "four times"),
            ("RETURN_MUL", "<RET>", "x", "LIT:4"),
        ),
        (
            ("x 整除 2 折半", "除以 2 取整商"),
            ("halve x via integer division", "integer half of x floor divide by 2"),
            ("ASSIGN_FLOORDIV", "<FRESH_VAR>", "x", "LIT:2"),
        ),
        (
            ("x 整除 y 的商", "对 y 做向下整除"),
            ("integer floor division of x by y", "quotient of x floor-divided by y"),
            ("RETURN_FLOORDIV", "<RET>", "x", "y"),
        ),
        (
            ("对 10 取模保留余数", "除以 10 的余数"),
            ("remainder modulo 10", "mod 10"),
            ("RETURN_MOD", "<RET>", "x", "LIT:10"),
        ),
        (
            ("判断 x 是否为偶数", "对 2 取余等于 0"),
            ("when x is even", "divisible by 2 modulo 2"),
            ("ASSIGN_MOD", "<FRESH_VAR>", "x", "LIT:2"),
        ),
        (
            ("上限封顶为 10", "最高不超过 10"),
            ("cap at an upper ceiling of 10", "at most 10 capped at 10"),
            ("RETURN_MIN_2", "<RET>", "x", "LIT:10"),
        ),
        (
            ("上限封顶为 8", "最高不超过 8"),
            ("capping at a maximum of 8", "upper ceiling of 8"),
            ("RETURN_MIN_2", "<RET>", "x", "LIT:8"),
        ),
        (
            ("保底值 0 不小于 0", "负数按 0 保底"),
            ("clamping negative up to minimum floor of 0", "non-negative floor 0"),
            ("RETURN_MAX_2", "<RET>", "x", "LIT:0"),
        ),
        (
            ("最低不小于 1", "下限保底为 1"),
            ("never below 1", "minimum floor of 1"),
            ("RETURN_MAX_2", "<RET>", "x", "LIT:1"),
        ),
        (
            ("绝对差值距离", "取绝对值 abs"),
            ("absolute distance abs", "absolute magnitude"),
            ("ASSIGN_CALL_1", "<FRESH_VAR>", "abs", "x"),
        ),
        (
            ("严格大于 y", "超出阈值 y"),
            ("strictly greater than y", "strictly exceeding y", "above threshold y"),
            ("D1@IF_GT", "<BRANCH>", "x", "y"),
        ),
        (
            ("达到或超过 y 不小于 y", "至少为 y"),
            ("at least y", "reaches y or higher", "greater than or equal to y"),
            ("D1@IF_GE", "<BRANCH>", "x", "y"),
        ),
        (
            ("严格小于 y", "低于 y"),
            ("strictly below y", "smaller than y", "less than y"),
            ("D1@IF_LT", "<BRANCH>", "x", "y"),
        ),
        (
            ("不超过 y 小于等于 y", "至多为 y"),
            ("do not exceed y", "at most y", "less than or equal to y"),
            ("D1@IF_LE", "<BRANCH>", "x", "y"),
        ),
        (
            ("累加元素总和", "汇总符合条件的数值"),
            ("accumulate sum of matching elements", "sum elements"),
            ("D2@AUG_ADD", "x", "x", "y"),
        ),
        (
            ("统计元素个数计数", "计算满足条件的项数"),
            ("count how many items", "tally matching elements"),
            ("D2@AUG_ADD", "x", "x", "LIT:1"),
        ),
        (
            ("筛选保留元素收集为列表", "按原序保留符合条件的项"),
            ("filter items into a list", "collect matching elements preserving order"),
            ("D2@EXPR_LIST_APPEND", "<NONE>", "x", "y"),
        ),
        (
            ("对列表 x 升序排序", "从小到大排列列表 x"),
            ("sort list x ascending", "ordered ascending values of x"),
            ("ASSIGN_CALL_1", "<FRESH_VAR>", "sorted", "x"),
        ),
        (
            ("列表最大值与最小值之差极差", "求最大项与最小项的跨度"),
            ("span range max minus min of list x", "maximum minus minimum of x"),
            ("ASSIGN_CALL_1", "<FRESH_VAR>", "max", "x"),
        ),
        (
            ("在字典 x 中查找整数键 y 默认 0", "读取映射 x 的键 y 缺失以 0 兜底"),
            ("fetch integer key y from dict x with default 0", "lookup y in mapping x defaulting missing to 0"),
            ("ASSIGN_DICT_GET_ZERO", "<FRESH_VAR>", "x", "y"),
        ),
        (
            ("在字符串字典 x 中读取键 y 缺失默认空串", "查询字典 x 键 y 不存在返回 ''"),
            ("lookup string value for key y with empty fallback", "fetch key y from string dict x default ''"),
            ("ASSIGN_DICT_GET_EMPTY_STR", "<FRESH_VAR>", "x", "y"),
        ),
        (
            ("若键 y 存在于字典 x 中", "检查 y 是否在映射表 x 内"),
            ("if key y exists in dict x", "should key y be present in mapping x"),
            ("IF_IN", "<BRANCH>", "y", "x"),
        ),
        (
            ("缺失时默认返回 -1", "否则安全返回 -1"),
            ("otherwise fall back to -1", "returning -1 when absent"),
            ("RETURN_VAL", "<RET>", "LIT:-1", "<NONE>"),
        ),
        (
            ("缺失时以 -2 兜底返回", "否则返回 -2"),
            ("otherwise fall back to -2", "return -2 if missing"),
            ("RETURN_VAL", "<RET>", "LIT:-2", "<NONE>"),
        ),
        (
            ("复制字典 x 并写入键 y", "拷贝映射表 x"),
            ("copy dict x before updating key y", "clone mapping x"),
            ("ASSIGN_METH_COPY", "<FRESH_VAR>", "x", "<NONE>"),
        ),
        (
            ("统计子串 y 出现次数", "计算 y 的频次"),
            ("count occurrences of substring y", "frequency count of y"),
            ("ASSIGN_METH_COUNT", "<FRESH_VAR>", "x", "y"),
        ),
        (
            ("查找子串 y 首次出现的起始下标", "定位 y 的位置"),
            ("find starting index of substring y", "locate position of y"),
            ("ASSIGN_METH_FIND", "<FRESH_VAR>", "x", "y"),
        ),
        (
            ("按分隔符 y 切分字符串并统计段数", "以 y 分割为片段列表"),
            ("split on separator y and return segment count", "split string by delimiter y"),
            ("ASSIGN_METH_SPLIT", "<FRESH_VAR>", "x", "y"),
        ),
    ]

    pairs: List[Tuple[str, str, Tuple[str, str, str, str]]] = []
    for zh_tup, en_tup, slots in raw_concepts:
        for z_s in zh_tup:
            for e_s in en_tup:
                pairs.append((z_s, e_s, slots))
    return pairs


def _encode_symbolic_4slot_tuple(
    slot_strs: Tuple[str, str, str, str],
    active_names: Sequence[str] = ("x", "y"),
) -> Tuple[int, int, int, int]:
    op_nm, s1_s, s2_s, s3_s = slot_strs
    s0 = RICH_OP_TO_ID[op_nm]
    s1 = encode_rich_symbol_to_anchor_id(s1_s, active_names, is_target_slot=True)
    s2 = encode_rich_symbol_to_anchor_id(s2_s, active_names, is_target_slot=False)
    s3 = encode_rich_symbol_to_anchor_id(s3_s, active_names, is_target_slot=False)
    return (s0, s1, s2, s3)


def _soft_orthonormal_anchor_ce(
    pred_frames: torch.Tensor,
    target_frames: torch.Tensor,
    op_bank: torch.Tensor,
    sym_bank: torch.Tensor,
    is_l3_slot2_mask: Optional[torch.Tensor] = None,
    temp: float = 0.07,
) -> torch.Tensor:
    """Exact multi-label cross-entropy against orthonormal `256-D` `op_bank` & `sym_bank` anchors.

    Because `op_bank` (`332 x 256`) and `sym_bank` (`170 x 256`) are orthonormal unit vectors,
    `F.relu(tgt_slot @ bank.T)` recovers the exact positive weights of the 1-or-2 active anchors
    in `tgt_slot` (`0.0` on all 330 absent ops!), providing full negative repulsion across all
    inactive anchors instead of weak 1/256 cosine gradients.
    """
    orig_shape = pred_frames.shape[:-2]
    p_flat = pred_frames.reshape(-1, 4, pred_frames.size(-1)).float()
    t_flat = target_frames.reshape(-1, 4, target_frames.size(-1)).float()

    with _fp32_guard(pred_frames.device):
        # Slot 0 -> op_bank (332-way)
        w0 = F.relu(t_flat[:, 0, :] @ op_bank.T)
        p0 = w0 / w0.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        l0 = -(p0 * F.log_softmax((p_flat[:, 0, :] @ op_bank.T) / temp, dim=-1)).sum(dim=-1).mean()

        # Slots 1 & 3 -> sym_bank (170-way)
        w1 = F.relu(t_flat[:, 1, :] @ sym_bank.T)
        p1 = w1 / w1.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        l1 = -(p1 * F.log_softmax((p_flat[:, 1, :] @ sym_bank.T) / temp, dim=-1)).sum(dim=-1).mean()

        w3 = F.relu(t_flat[:, 3, :] @ sym_bank.T)
        p3 = w3 / w3.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        l3 = -(p3 * F.log_softmax((p_flat[:, 3, :] @ sym_bank.T) / temp, dim=-1)).sum(dim=-1).mean()

        # Slot 2 -> sym_bank ONLY on non-L3 beats
        w2 = F.relu(t_flat[:, 2, :] @ sym_bank.T)
        p2 = w2 / w2.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        ce2_all = -(p2 * F.log_softmax((p_flat[:, 2, :] @ sym_bank.T) / temp, dim=-1)).sum(dim=-1)
        if is_l3_slot2_mask is not None:
            m_non_l3 = ~is_l3_slot2_mask.reshape(-1)
            l2 = ce2_all[m_non_l3].mean() if bool(m_non_l3.any()) else (l0 * 0.0)
        else:
            l2 = ce2_all.mean()

        # Weight Slot 0 (`op_or_pred`) 1.8x so predicate discrimination never lags argument slots!
        _ = orig_shape
        return 0.40 * l0 + 0.20 * l1 + 0.20 * l2 + 0.20 * l3


def _build_factorized_2clause_bilingual_bank(
    concept_bank: Sequence[Tuple[str, str, Tuple[str, str, str, str]]],
    seed: int = 42,
    num_compositions: int = 360,
) -> List[Tuple[str, str, Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
    """Generate factorized 2-clause active & inverted/passive (`ZH`, `EN`) pairs (`0%` Val access!).

    Pairs random independent `(Clause_1, Clause_2)` from `concept_bank` in BOTH active order
    (`"先 C1，再 C2"` / `"First C1, then C2"`) AND inverted/passive order (`"在 C1 之后，C2"` /
    `"C2 after C1"`), breaking any spurious Train literal-to-operator correlation!
    """
    rng = random.Random(seed + 101)
    stage1_pool = [c for c in concept_bank if not c[2][0].startswith("RETURN_")]
    stage2_pool = list(concept_bank)
    out: List[Tuple[str, str, Tuple[int, int, int, int], Tuple[int, int, int, int]]] = []

    for idx in range(num_compositions):
        z1, e1, s1_str = rng.choice(stage1_pool)
        z2, e2, s2_str = rng.choice(stage2_pool)
        s1_ids = _encode_symbolic_4slot_tuple(s1_str, active_names=("x", "y"))
        # In stage 2, allow referencing intermediate `t0` when stage 1 assigned `<FRESH_VAR>`
        s2_mod = (
            s2_str[0],
            s2_str[1],
            "t0" if (s2_str[2] == "x" and s1_str[1] == "<FRESH_VAR>" and idx % 2 == 0) else s2_str[2],
            s2_str[3],
        )
        s2_ids = _encode_symbolic_4slot_tuple(s2_mod, active_names=("x", "y", "t0"))

        if idx % 3 == 0:
            # Inverted English ("Return/Do C2 after C1") + Active/After Chinese
            zh_txt = f"将 {z1} 之后，再 {z2}。"
            en_txt = f"{e2.capitalize()} after {e1}."
        elif idx % 3 == 1:
            # Passive/Conditional inversion in BOTH languages
            zh_txt = f"先 {z1}，随后 {z2} 并返回。"
            en_txt = f"Once {e1}, {e2}."
        else:
            zh_txt = f"{z1}，并且 {z2}。"
            en_txt = f"First {e1}, and then {e2}."

        out.append((zh_txt, en_txt, s1_ids, s2_ids))
    return out


def train_bilingual_intent_encoder(
    encoder: BilingualIntentFrameEncoder,
    anchor_bank: RichUniversalSlotAnchorBank,
    train_specs_records: Sequence[Dict[str, Any]],
    train_repo_entries: Sequence[ScannedFunctionEntry],
    c_train_l3: torch.Tensor,
    device: torch.device,
    stage_a_epochs: int = 20,
    stage_b_epochs: int = 34,
    seed: int = 42,
) -> Dict[str, float]:
    """Train `BilingualIntentFrameEncoder` strictly on atomic/factorized concepts + `Train` tasks (`0` Val!)."""
    torch.manual_seed(seed)
    encoder.train()
    op_bank = anchor_bank.get_op_bank()
    sym_bank = anchor_bank.get_sym_bank()

    # --- Stage A: Atomic + Factorized 2-Clause Active/Inverted Grounding (Pre-tokenized ONCE!) ---
    concept_bank = _build_atomic_bilingual_concept_bank()
    comp2_bank = _build_factorized_2clause_bilingual_bank(
        concept_bank, seed=seed, num_compositions=(360 if stage_b_epochs > 0 else 120)
    )

    zh_a = [p[0] for p in concept_bank] + [c[0] for c in comp2_bank]
    en_a = [p[1] for p in concept_bank] + [c[1] for c in comp2_bank]

    sids_1 = [_encode_symbolic_4slot_tuple(p[2]) for p in concept_bank]
    b0_ids = sids_1 + [c[2] for c in comp2_bank]
    b1_ids = sids_1 + [c[3] for c in comp2_bank]

    b0_f = anchor_bank.embed_slot_ids(to_device_safe(torch.tensor(b0_ids, dtype=torch.long), device))
    b1_f = anchor_bank.embed_slot_ids(to_device_safe(torch.tensor(b1_ids, dtype=torch.long), device))
    tgt_2b_a = torch.stack([b0_f, b1_f], dim=1)               # (N_a, 2, 4, 256)
    tgt_pr_a = safe_unit_sphere(0.55 * b0_f + 0.45 * b1_f)    # (N_a, 4, 256)

    st_za, mn_za, sb_za, mk_za = encoder.tokenizer.encode_batch(zh_a, device=device, langs=["zh"] * len(zh_a))
    st_ea, mn_ea, sb_ea, mk_ea = encoder.tokenizer.encode_batch(en_a, device=device, langs=["en"] * len(en_a))

    opt_a = torch.optim.AdamW(encoder.parameters(), lr=3.0e-3, weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=max(1, stage_a_epochs))

    n_a = len(zh_a)
    for _ in range(stage_a_epochs):
        perm_t = torch.randperm(n_a, device=device)
        for st in range(0, n_a, 96):
            b_idx = perm_t[st : st + 96]
            if b_idx.numel() < 4:
                continue
            bt_pr = tgt_pr_a[b_idx]
            bt_2b = tgt_2b_a[b_idx]
            oz = encoder.encode_from_pretokenized(st_za[b_idx], mn_za[b_idx], sb_za[b_idx], mk_za[b_idx])
            oe = encoder.encode_from_pretokenized(st_ea[b_idx], mn_ea[b_idx], sb_ea[b_idx], mk_ea[b_idx])

            pz, pe = oz["primary_frame"], oe["primary_frame"]
            iz, ie = oz["intent_beats"], oe["intent_beats"]

            with _fp32_guard(device):
                loss_ce = 0.5 * (
                    _soft_orthonormal_anchor_ce(iz, bt_2b, op_bank, sym_bank, temp=0.07)
                    + _soft_orthonormal_anchor_ce(ie, bt_2b, op_bank, sym_bank, temp=0.07)
                    + 0.5 * _soft_orthonormal_anchor_ce(pz, bt_pr, op_bank, sym_bank, temp=0.07)
                    + 0.5 * _soft_orthonormal_anchor_ce(pe, bt_pr, op_bank, sym_bank, temp=0.07)
                )
                loss_cos = (
                    (1.0 - (iz * bt_2b).sum(dim=-1)).mean()
                    + (1.0 - (ie * bt_2b).sum(dim=-1)).mean()
                )
                loss_xling_cos = (
                    (1.0 - (iz * ie).sum(dim=-1)).mean()
                    + 0.5 * (1.0 - (pz * pe).sum(dim=-1)).mean()
                )
                flat_z = safe_unit_sphere(iz.reshape(b_idx.numel(), -1))
                flat_e = safe_unit_sphere(ie.reshape(b_idx.numel(), -1))
                logits_ze = (flat_z @ flat_e.T) / 0.07
                labels = torch.arange(b_idx.numel(), device=device)
                loss_nce = 0.5 * (
                    F.cross_entropy(logits_ze, labels) + F.cross_entropy(logits_ze.T, labels)
                )
                loss_center = flat_z.mean(dim=0).pow(2).sum() + flat_e.mean(dim=0).pow(2).sum()
                loss = loss_ce + 0.75 * loss_cos + 0.85 * loss_xling_cos + 0.35 * loss_nce + 0.20 * loss_center

            opt_a.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt_a.step()
        sched_a.step()

    if stage_b_epochs <= 0 or len(train_specs_records) == 0:
        encoder.eval()
        return {"final_intent_train_loss": 0.0}

    # --- Stage B: Joint Replay of Factorized Stage-A + Train Multi-Clause + L3 Auto-Card Alignment ---
    tr_zh_cards: List[str] = []
    tr_en_cards: List[str] = []
    for entry in train_repo_entries:
        for df in (0, 1):
            zc, ec = build_auto_probed_behavioral_card(entry, dir_flag=df)
            tr_zh_cards.append(zc)
            tr_en_cards.append(ec)

    has_cards = len(tr_zh_cards) > 0 and c_train_l3.size(0) == len(tr_zh_cards)
    if has_cards:
        st_cz, mn_cz, sb_cz, mk_cz = encoder.tokenizer.encode_batch(
            tr_zh_cards, device=device, langs=["zh"] * len(tr_zh_cards)
        )
        st_ce, mn_ce, sb_ce, mk_ce = encoder.tokenizer.encode_batch(
            tr_en_cards, device=device, langs=["en"] * len(tr_en_cards)
        )
        c_tr_u = safe_unit_sphere(c_train_l3)
    else:
        c_tr_u = None

    flat_zh_b: List[str] = []
    flat_en_b: List[str] = []
    flat_t2b: List[torch.Tensor] = []
    flat_tpr: List[torch.Tensor] = []
    flat_r0: List[int] = []
    flat_r1: List[int] = []

    for rec in train_specs_records:
        zv = list(rec["zh_variants"])
        ev = list(rec["en_variants"])
        # Add clause-inverted surface views of multi-clause Train specs so Train never biases active order!
        if "，" in zv[0]:
            parts_z = [p.strip("。 ") for p in zv[0].split("，", 1)]
            if len(parts_z) == 2 and parts_z[0] and parts_z[1]:
                zv.append(f"{parts_z[1]}（在{parts_z[0]}之后）。")
        if "," in ev[0] or ";" in ev[0]:
            sep_c = ";" if ";" in ev[0] else ","
            parts_e = [p.strip(". ") for p in ev[0].split(sep_c, 1)]
            if len(parts_e) == 2 and parts_e[0] and parts_e[1]:
                ev.append(f"{parts_e[1].capitalize()} after {parts_e[0].lower()}.")

        n_v = max(len(zv), len(ev))
        for v_i in range(n_v):
            flat_zh_b.append(zv[v_i % len(zv)])
            flat_en_b.append(ev[v_i % len(ev)])
            flat_t2b.append(rec["target_2beats"])
            flat_tpr.append(rec["target_primary"])
            flat_r0.append(int(rec["l3_row_beat0"]))
            flat_r1.append(int(rec["l3_row_beat1"]))

    # Mix in 180 factorized 2-clause items as anti-co-occurrence replay!
    for k_rep in range(min(180, len(comp2_bank))):
        c_item = comp2_bank[k_rep]
        idx_a = len(concept_bank) + k_rep
        flat_zh_b.append(c_item[0])
        flat_en_b.append(c_item[1])
        flat_t2b.append(tgt_2b_a[idx_a])
        flat_tpr.append(tgt_pr_a[idx_a])
        flat_r0.append(-1)
        flat_r1.append(-1)

    st_zb, mn_zb, sb_zb, mk_zb = encoder.tokenizer.encode_batch(
        flat_zh_b, device=device, langs=["zh"] * len(flat_zh_b)
    )
    st_eb, mn_eb, sb_eb, mk_eb = encoder.tokenizer.encode_batch(
        flat_en_b, device=device, langs=["en"] * len(flat_en_b)
    )
    all_t2b = torch.stack(flat_t2b, dim=0)
    all_tpr = torch.stack(flat_tpr, dim=0)
    all_r0 = to_device_safe(torch.tensor(flat_r0, dtype=torch.long), device)
    all_r1 = to_device_safe(torch.tensor(flat_r1, dtype=torch.long), device)

    opt_b = torch.optim.AdamW(encoder.parameters(), lr=2.2e-3, weight_decay=1e-4)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(1, stage_b_epochs))

    n_b = len(flat_zh_b)
    last_loss = 0.0
    for _ in range(stage_b_epochs):
        card_bank: Optional[torch.Tensor] = None
        if has_cards and c_tr_u is not None:
            cz_live = encoder.encode_from_pretokenized(st_cz, mn_cz, sb_cz, mk_cz)["l3_queries"][:, 0, :]
            ce_live = encoder.encode_from_pretokenized(st_ce, mn_ce, sb_ce, mk_ce)["l3_queries"][:, 0, :]
            with _fp32_guard(device):
                n_c = cz_live.size(0)
                lbl_c = torch.arange(n_c, device=device)
                loss_card_step = (
                    (1.0 - (cz_live * ce_live).sum(dim=-1)).mean()
                    + 0.5 * (1.0 - (cz_live * c_tr_u).sum(dim=-1)).mean()
                    + 0.5 * (1.0 - (ce_live * c_tr_u).sum(dim=-1)).mean()
                    + 0.40 * F.cross_entropy((cz_live @ ce_live.T) / 0.07, lbl_c)
                )
            opt_b.zero_grad()
            loss_card_step.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt_b.step()
            with torch.no_grad():
                cz_d = encoder.encode_from_pretokenized(st_cz, mn_cz, sb_cz, mk_cz)["l3_queries"][:, 0, :]
                ce_d = encoder.encode_from_pretokenized(st_ce, mn_ce, sb_ce, mk_ce)["l3_queries"][:, 0, :]
                card_bank = safe_unit_sphere(0.5 * cz_d + 0.5 * ce_d).detach()

        perm_b = torch.randperm(n_b, device=device)
        for st in range(0, n_b, 96):
            b_idx = perm_b[st : st + 96]
            if b_idx.numel() < 4:
                continue
            tgt_2b = all_t2b[b_idx]
            tgt_pr = all_tpr[b_idx]
            r0_t = all_r0[b_idx]
            r1_t = all_r1[b_idx]
            l3_s2_mask = torch.stack([r0_t >= 0, r1_t >= 0], dim=1)  # (B, 2)

            oz = encoder.encode_from_pretokenized(
                st_zb[b_idx], mn_zb[b_idx], sb_zb[b_idx], mk_zb[b_idx],
                c_l3=c_tr_u, l3_card_embs=card_bank,
            )
            oe = encoder.encode_from_pretokenized(
                st_eb[b_idx], mn_eb[b_idx], sb_eb[b_idx], mk_eb[b_idx],
                c_l3=c_tr_u, l3_card_embs=card_bank,
            )

            with _fp32_guard(device):
                loss_ce = 0.5 * (
                    _soft_orthonormal_anchor_ce(oz["intent_beats"], tgt_2b, op_bank, sym_bank, is_l3_slot2_mask=l3_s2_mask, temp=0.07)
                    + _soft_orthonormal_anchor_ce(oe["intent_beats"], tgt_2b, op_bank, sym_bank, is_l3_slot2_mask=l3_s2_mask, temp=0.07)
                )
                loss_2b = (
                    (1.0 - (oz["intent_beats"] * tgt_2b).sum(dim=-1)).mean()
                    + (1.0 - (oe["intent_beats"] * tgt_2b).sum(dim=-1)).mean()
                )
                loss_pr = (
                    (1.0 - (oz["primary_frame"] * tgt_pr).sum(dim=-1)).mean()
                    + (1.0 - (oe["primary_frame"] * tgt_pr).sum(dim=-1)).mean()
                )
                loss_xling = (
                    (1.0 - (oz["intent_beats"] * oe["intent_beats"]).sum(dim=-1)).mean()
                    + 0.5 * (1.0 - (oz["primary_frame"] * oe["primary_frame"]).sum(dim=-1)).mean()
                )

                fz = safe_unit_sphere(oz["intent_beats"].reshape(b_idx.numel(), -1))
                fe = safe_unit_sphere(oe["intent_beats"].reshape(b_idx.numel(), -1))
                logits_ze = (fz @ fe.T) / 0.07
                lbl = torch.arange(b_idx.numel(), device=device)
                loss_nce = 0.5 * (F.cross_entropy(logits_ze, lbl) + F.cross_entropy(logits_ze.T, lbl))
                loss_cent = fz.mean(dim=0).pow(2).sum() + fe.mean(dim=0).pow(2).sum()

                g0_tgt = (r0_t >= 0).float()
                g1_tgt = (r1_t >= 0).float()
                loss_gate = 0.25 * (
                    F.binary_cross_entropy_with_logits(oz["l3_gate_logits"][:, 0].float(), g0_tgt)
                    + F.binary_cross_entropy_with_logits(oe["l3_gate_logits"][:, 0].float(), g0_tgt)
                    + F.binary_cross_entropy_with_logits(oz["l3_gate_logits"][:, 1].float(), g1_tgt)
                    + F.binary_cross_entropy_with_logits(oe["l3_gate_logits"][:, 1].float(), g1_tgt)
                )

                loss_l3_card = loss_2b * 0.0
                if card_bank is not None:
                    for hop_i, r_t in ((0, r0_t), (1, r1_t)):
                        m_l3 = r_t >= 0
                        if bool(m_l3.any()):
                            qz_h = oz["l3_queries"][m_l3, hop_i, :]
                            qe_h = oe["l3_queries"][m_l3, hop_i, :]
                            tgt_r = r_t[m_l3]
                            loss_l3_card = loss_l3_card + 0.5 * (
                                F.cross_entropy((qz_h @ card_bank.T) / 0.07, tgt_r)
                                + F.cross_entropy((qe_h @ card_bank.T) / 0.07, tgt_r)
                            )

                loss = (
                    1.25 * loss_ce
                    + 1.25 * loss_2b
                    + 0.65 * loss_pr
                    + 0.90 * loss_xling
                    + 0.35 * loss_nce
                    + 0.20 * loss_cent
                    + 0.50 * loss_gate
                    + 0.90 * loss_l3_card
                )
                last_loss = float(loss.detach().item())

            opt_b.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt_b.step()
        sched_b.step()

    encoder.eval()
    return {"final_intent_train_loss": round(last_loss, 5)}


# ---------------------------------------------------------------------------
# 6. Masked Variable-Shot Prompt Residual Encoder & Dual-Modality Right Brain
# ---------------------------------------------------------------------------


class VariableShotPromptResidualEncoder(nn.Module):
    """Encodes `2..4` masked prompt-I/O execution residuals into `(B, 4, 256)` Universal Frames."""

    def __init__(
        self,
        spec: UniversalAnchorSpec = UniversalAnchorSpec(),
        per_io_dim: int = RESID_PER_IO_DIM,
        hidden_dim: int = 192,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.per_io_dim = int(per_io_dim)
        self.hidden_dim = int(hidden_dim)
        self.slot_dim = spec.slot_dim

        self.in_proj = nn.Sequential(
            nn.Linear(self.per_io_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.deltanet = GatedDeltaNetStreamV6(
            hidden_dim=self.hidden_dim,
            num_layers=1,
            num_heads=num_heads,
            d_k=max(16, self.hidden_dim // num_heads),
            d_v=max(16, self.hidden_dim // num_heads),
        )
        self.pool_proj = nn.Sequential(
            MPSafeLayerNorm(self.hidden_dim * 2 + self.per_io_dim * 2),
            nn.Linear(self.hidden_dim * 2 + self.per_io_dim * 2, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, spec.flat_dim),
        )
        self.hop2_diag_proj = nn.Linear(3, self.slot_dim)
        self.hop2_slot_gate = nn.Parameter(torch.tensor(0.85, dtype=torch.float32))

    def forward(
        self,
        res_feat_seq: torch.Tensor,
        shot_mask: Optional[torch.Tensor] = None,
        hop2_tx_emb: Optional[torch.Tensor] = None,
        hop2_ty_emb: Optional[torch.Tensor] = None,
        hop2_valid: Optional[torch.Tensor] = None,
        l3_bank: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode `(B, K<=4, 48)` prompt residuals -> unit-sphere `(B, 4, 256)` anchor frames."""
        bsz, k_shots, _ = res_feat_seq.shape
        if shot_mask is None:
            s_mask = torch.ones((bsz, k_shots), dtype=torch.bool, device=res_feat_seq.device)
        else:
            s_mask = shot_mask.to(device=res_feat_seq.device, dtype=torch.bool)

        clean_seq = torch.nan_to_num(res_feat_seq.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-10.0, 10.0)
        x = self.in_proj(clean_seq)
        h_io = self.deltanet(x, mask=s_mask)

        mf = s_mask.float().unsqueeze(-1)
        denom = mf.sum(dim=1).clamp(min=1.0)
        h_mean = (h_io * mf).sum(dim=1) / denom
        last_idx = (s_mask.long().sum(dim=1) - 1).clamp(min=0)
        h_last = h_io[torch.arange(bsz, device=res_feat_seq.device), last_idx]
        f_mean = (clean_seq * mf).sum(dim=1) / denom
        f_max = (clean_seq.masked_fill(~s_mask.unsqueeze(-1), -10.0)).max(dim=1).values.clamp(min=-10.0)

        pooled = torch.cat([h_mean, h_last, f_mean, f_max], dim=-1)
        raw_slots = self.pool_proj(pooled).view(bsz, self.spec.num_slots, self.slot_dim)

        if (
            l3_bank is not None
            and l3_bank.size(0) > 0
            and hop2_tx_emb is not None
            and hop2_ty_emb is not None
        ):
            with _fp32_guard(raw_slots.device):
                c_u = safe_unit_sphere(l3_bank)
                q_tx = safe_unit_sphere(hop2_tx_emb)
                q_ty = safe_unit_sphere(hop2_ty_emb)
                sim_tx = q_tx @ c_u.T
                sim_ty = q_ty @ c_u.T
                max_tx = sim_tx.max(dim=-1, keepdim=True).values
                max_ty = sim_ty.max(dim=-1, keepdim=True).values
                ret_tx = F.softmax(sim_tx * 14.0, dim=-1) @ c_u
                ret_ty = F.softmax(sim_ty * 14.0, dim=-1) @ c_u
                v_mask = (
                    torch.ones((bsz, 1), device=raw_slots.device, dtype=torch.float32)
                    if hop2_valid is None
                    else hop2_valid.float().view(bsz, 1).clamp(0.0, 1.0)
                )
                diag_delta = v_mask * self.hop2_diag_proj(
                    torch.cat([max_tx, max_ty, max_tx - max_ty], dim=-1)
                )
                gate = torch.sigmoid(self.hop2_slot_gate)
                s0 = raw_slots[:, 0, :]
                s1 = raw_slots[:, 1, :] + diag_delta
                s2 = raw_slots[:, 2, :] + v_mask * (gate * ret_tx + (1.0 - gate) * q_tx) * 2.0
                s3 = raw_slots[:, 3, :] + v_mask * (gate * ret_ty + (1.0 - gate) * q_ty) * 2.0
                raw_slots = torch.stack([s0, s1, s2, s3], dim=1)

        return safe_unit_sphere(raw_slots)


class DualModalityUniversalRightBrain(nn.Module):
    """Universal `GatedDeltaNetStreamV6` Right Brain supporting `IO-Only`, `NL-Only`, and `NL + IO`.

    Consumes `[NL_Intent_Beat_0 (4x256), NL_Intent_Beat_1 (4x256), IO_Goal_Beat (4x256)]`
    (+ `[Draft_Beats, Residual_Beat]` during Prompt-I/O Repair Rounds `r = 1..3`) with exact
    batched-mask vs step-by-step recurrence equivalence!
    """

    def __init__(
        self,
        spec: UniversalAnchorSpec = UniversalAnchorSpec(),
        io_feat_dim: int = RICH_IO_FEAT_DIM,
        hidden_dim: int = 256,
        exec_slice_dim: int = 48,
        num_layers: int = 2,
        num_heads: int = 4,
        num_modes: int = 4,
        exec_state_dim: int = ExecutionStateDeltaSpec().state_summary_dim,
        num_l3_queries: int = 4,
        l1_exec_weight: float = 2.2,
        l3_trunk_grad_scale: float = 0.05,
    ) -> None:
        super().__init__()
        assert hidden_dim > exec_slice_dim and (hidden_dim - exec_slice_dim) >= 64
        self.spec = spec
        self.io_feat_dim = int(io_feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.exec_slice_dim = int(exec_slice_dim)
        self.sem_dim = self.hidden_dim - self.exec_slice_dim
        self.slot_dim = spec.slot_dim
        self.num_l3_queries = int(num_l3_queries)

        # 1. Variable-Shot Prompt I/O Goal Encoder (`2..4` examples -> `(io_h, io_goal_frame)`)
        self.goal_io_proj = nn.Sequential(
            nn.Linear(self.io_feat_dim, self.hidden_dim),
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
            MPSafeLayerNorm(self.hidden_dim * 2 + self.io_feat_dim * 2),
            nn.Linear(self.hidden_dim * 2 + self.io_feat_dim * 2, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.io_to_frame = nn.Linear(self.hidden_dim, spec.flat_dim)

        # 2. NL Intent Summary Conditioning Projection (`(B, 2, 4, 256)` -> `(B, H)`)
        self.nl_goal_proj = nn.Sequential(
            MPSafeLayerNorm(NUM_INTENT_BEATS * spec.flat_dim),
            nn.Linear(NUM_INTENT_BEATS * spec.flat_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.dual_goal_fuse = nn.Sequential(
            MPSafeLayerNorm(self.hidden_dim * 2 + 2),
            nn.Linear(self.hidden_dim * 2 + 2, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
        )

        # 3. Variable-Shot Prompt Residual Encoder
        self.residual_encoder = VariableShotPromptResidualEncoder(
            spec=spec, per_io_dim=RESID_PER_IO_DIM, hidden_dim=192, num_heads=4
        )

        # 4. Universal L3 Cartridge Working-Memory Cross-Attention
        self.beh_proj = nn.Linear(self.slot_dim, self.hidden_dim)
        self.l3_q_proj = nn.Linear(self.hidden_dim, self.num_l3_queries * self.slot_dim)
        self.l3_fuse = nn.Sequential(
            MPSafeLayerNorm(self.hidden_dim + self.num_l3_queries * self.slot_dim),
            nn.Linear(self.hidden_dim + self.num_l3_queries * self.slot_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
        )
        self.step_l3_q = nn.Linear(self.sem_dim, 2 * self.slot_dim)
        self.step_l3_fuse = nn.Sequential(
            MPSafeLayerNorm(self.sem_dim + 4 * self.slot_dim),
            nn.Linear(self.sem_dim + 4 * self.slot_dim, self.sem_dim),
            nn.SiLU(),
            nn.Linear(self.sem_dim, self.sem_dim),
            MPSafeLayerNorm(self.sem_dim),
        )

        # 5. Unified Recurrent Stream (`GatedDeltaNetStreamV6`)
        self.beat_in_proj = nn.Sequential(
            nn.Linear(spec.flat_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.phase_emb = nn.Embedding(NUM_DUAL_PHASES, self.hidden_dim)
        self.goal_step_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.resid_step_proj = nn.Sequential(
            nn.Linear(spec.flat_dim, self.hidden_dim),
            MPSafeLayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.deltanet = GatedDeltaNetStreamV6(
            hidden_dim=self.hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            d_k=max(16, self.hidden_dim // num_heads),
            d_v=max(16, self.hidden_dim // num_heads),
        )

        # 6. Subspace-Decoupled `#135` K=4 Callosum Mode Head + Direct 256-D NL-Beat Pointer + Repair Scorer
        self.callosum = CallosumIndep4SlotHead(
            hidden_dim=self.sem_dim,
            spec=spec,
            num_modes=num_modes,
            ema_balance_strength=0.25,
            repel_cos_threshold=0.28,
        )
        self.nl_beat_attn = nn.Sequential(
            MPSafeLayerNorm(self.sem_dim),
            nn.Linear(self.sem_dim, num_modes * NUM_INTENT_BEATS),
        )
        self.nl_slot_gate = nn.Sequential(
            MPSafeLayerNorm(self.sem_dim),
            nn.Linear(self.sem_dim, num_modes * spec.num_slots),
        )
        self.repair_mode_scorer = nn.Sequential(
            MPSafeLayerNorm(self.sem_dim),
            nn.Linear(self.sem_dim, self.sem_dim // 2),
            nn.SiLU(),
            nn.Linear(self.sem_dim // 2, num_modes),
        )
        self.hop2_pointer_gate = nn.Sequential(
            MPSafeLayerNorm(self.sem_dim),
            nn.Linear(self.sem_dim, 3),
        )
        self.exec_state_head = DecoupledExecStateHead(
            sem_dim=self.sem_dim,
            exec_slice_dim=self.exec_slice_dim,
            exec_state_dim=exec_state_dim,
            l1_exec_weight=l1_exec_weight,
            l3_trunk_grad_scale=l3_trunk_grad_scale,
        )

    def encode_io_goal(
        self,
        goal_io_seq: torch.Tensor,
        io_shot_mask: Optional[torch.Tensor] = None,
        l3_bank: Optional[torch.Tensor] = None,
        frozen_beh_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, K<=4, 48)` prompt I/O shots -> `(io_h: (B, H), io_frame: (B, 4, 256))`."""
        bsz, k_shots, _ = goal_io_seq.shape
        dev = goal_io_seq.device
        if io_shot_mask is None:
            s_mask = torch.ones((bsz, k_shots), dtype=torch.bool, device=dev)
        else:
            s_mask = io_shot_mask.to(device=dev, dtype=torch.bool)

        clean = torch.nan_to_num(goal_io_seq.float(), nan=0.0, posinf=1.0, neginf=-1.0)
        x = self.goal_io_proj(clean)
        h_io = self.goal_deltanet(x, mask=s_mask)

        mf = s_mask.float().unsqueeze(-1)
        denom = mf.sum(dim=1).clamp(min=1.0)
        h_mean = (h_io * mf).sum(dim=1) / denom
        last_idx = (s_mask.long().sum(dim=1) - 1).clamp(min=0)
        h_last = h_io[torch.arange(bsz, device=dev), last_idx]
        f_mean = (clean * mf).sum(dim=1) / denom
        f_max = (clean.masked_fill(~s_mask.unsqueeze(-1), -5.0)).max(dim=1).values.clamp(min=-5.0)

        g = self.goal_pool(torch.cat([h_mean, h_last, f_mean, f_max], dim=-1))

        if l3_bank is not None and l3_bank.size(0) > 0:
            if frozen_beh_emb is not None:
                g = g + self.beh_proj(frozen_beh_emb.float())
            with _fp32_guard(dev):
                q_all = self.l3_q_proj(g).view(bsz, self.num_l3_queries, self.slot_dim)
                if frozen_beh_emb is not None:
                    anchor_pad = torch.zeros_like(q_all)
                    n_anc = max(1, self.num_l3_queries - 1)
                    anchor_pad[:, :n_anc, :] = frozen_beh_emb.float().unsqueeze(1).expand(bsz, n_anc, self.slot_dim)
                    q_all = q_all + anchor_pad
                q_u = safe_unit_sphere(q_all)
                c_u = safe_unit_sphere(l3_bank)
                attn_w = F.softmax(torch.einsum("bqd,md->bqm", q_u, c_u) * 10.0, dim=-1)
                ctx = torch.einsum("bqm,md->bqd", attn_w, c_u).reshape(bsz, -1)
            g = g + self.l3_fuse(torch.cat([g, ctx], dim=-1))

        io_frame = safe_unit_sphere(self.io_to_frame(g).view(bsz, self.spec.num_slots, self.slot_dim))
        return g, io_frame

    def fuse_dual_goal_context(
        self,
        nl_intent_beats: Optional[torch.Tensor],
        has_nl: torch.Tensor,
        io_h: Optional[torch.Tensor],
        has_io: torch.Tensor,
        l3_bank: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fuse optional `NL` (`(B, 2, 4, 256)`) and optional `IO` (`(B, H)`) cleanly under modality dropout."""
        bsz = has_nl.size(0)
        dev = has_nl.device
        m_nl = has_nl.float().view(bsz, 1)
        m_io = has_io.float().view(bsz, 1)

        if nl_intent_beats is not None:
            nl_h = self.nl_goal_proj(nl_intent_beats.float().reshape(bsz, -1)) * m_nl
        else:
            nl_h = torch.zeros((bsz, self.hidden_dim), dtype=torch.float32, device=dev)

        if io_h is not None:
            io_masked = io_h.float() * m_io
        else:
            io_masked = torch.zeros((bsz, self.hidden_dim), dtype=torch.float32, device=dev)

        fused = self.dual_goal_fuse(torch.cat([nl_h, io_masked, m_nl, m_io], dim=-1))

        if l3_bank is not None and l3_bank.size(0) > 0 and nl_intent_beats is not None:
            # Allow NL Slot-2 L3 pointers in Beat 0 / Beat 1 to inform global goal context too!
            with _fp32_guard(dev):
                c_u = safe_unit_sphere(l3_bank)
                q_nl = safe_unit_sphere(nl_intent_beats[:, :, 2, :])  # (B, 2, 256)
                q_g = safe_unit_sphere(self.l3_q_proj(fused).view(bsz, self.num_l3_queries, self.slot_dim))
                q_mix = torch.cat([q_nl, q_g[:, 2:, :]], dim=1) if self.num_l3_queries >= 2 else q_g
                w = F.softmax(torch.einsum("bqd,md->bqm", q_mix, c_u) * 11.0, dim=-1)
                ctx = torch.einsum("bqm,md->bqd", w, c_u).reshape(bsz, -1)
            fused = fused + m_nl * self.l3_fuse(torch.cat([fused, ctx], dim=-1))
        return fused

    def _embed_step_input(
        self,
        frames: torch.Tensor,
        phase_ids: torch.Tensor,
        goal_h: torch.Tensor,
        resid_step_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        flat = frames.float().reshape(*frames.shape[:-2], self.spec.flat_dim)
        x = self.beat_in_proj(flat) + self.phase_emb(phase_ids)
        g_bias = self.goal_step_proj(goal_h)
        if x.dim() == 3 and g_bias.dim() == 2:
            g_bias = g_bias.unsqueeze(1)
        x = x + g_bias
        if resid_step_bias is not None:
            rb = resid_step_bias
            if x.dim() == 3 and rb.dim() == 2:
                rb = rb.unsqueeze(1)
            x = x + rb
        return x

    def extract_sem_state(
        self,
        h: torch.Tensor,
        l3_bank: Optional[torch.Tensor] = None,
        resid_frame: Optional[torch.Tensor] = None,
        has_repair_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_shape = h.shape[:-1]
        h_sem = h[..., : self.sem_dim].reshape(-1, self.sem_dim)
        if l3_bank is None or l3_bank.size(0) == 0:
            return h_sem.view(*orig_shape, self.sem_dim)

        n_flat = h_sem.size(0)
        with _fp32_guard(h.device):
            c_u = safe_unit_sphere(l3_bank)
            q_step = safe_unit_sphere(self.step_l3_q(h_sem).view(n_flat, 2, self.slot_dim))
            w_step = F.softmax(torch.einsum("nqd,md->nqm", q_step, c_u) * 10.0, dim=-1)
            ctx_step = torch.einsum("nqm,md->nqd", w_step, c_u)

            if resid_frame is not None:
                rf = resid_frame
                if rf.dim() == 3 and len(orig_shape) == 2:
                    rf = rf.unsqueeze(1).expand(orig_shape[0], orig_shape[1], 4, self.slot_dim)
                rf_flat = rf.reshape(n_flat, 4, self.slot_dim)
                q_res = safe_unit_sphere(rf_flat[:, 2:4, :])
                w_res = F.softmax(torch.einsum("nqd,md->nqm", q_res, c_u) * 12.0, dim=-1)
                ctx_res = torch.einsum("nqm,md->nqd", w_res, c_u)
                if has_repair_mask is not None:
                    rm = has_repair_mask.float()
                    if rm.dim() == 1 and len(orig_shape) == 2:
                        rm = rm.unsqueeze(1).expand(orig_shape[0], orig_shape[1])
                    ctx_res = ctx_res * rm.reshape(n_flat, 1, 1)
            else:
                ctx_res = torch.zeros_like(ctx_step)

            l3_feat = torch.cat([ctx_step.reshape(n_flat, -1), ctx_res.reshape(n_flat, -1)], dim=-1)
        h_sem_out = h_sem + self.step_l3_fuse(torch.cat([h_sem, l3_feat], dim=-1))
        return h_sem_out.view(*orig_shape, self.sem_dim)

    def predict_k_frames_for_phase(
        self,
        h_sem: torch.Tensor,
        is_repair: bool = False,
        resid_frame_flat: Optional[torch.Tensor] = None,
        has_l3: bool = False,
        nl_beats_flat: Optional[torch.Tensor] = None,
        has_nl_flat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        frames_k, r0_logits = self.callosum.predict_k_frames(h_sem)
        n_items = h_sem.size(0)
        k_modes = self.callosum.num_modes

        if nl_beats_flat is not None and (has_nl_flat is None or bool(has_nl_flat.any())):
            with _fp32_guard(h_sem.device):
                alpha = F.softmax(
                    self.nl_beat_attn(h_sem).float().view(n_items, k_modes, NUM_INTENT_BEATS),
                    dim=-1,
                )
                nl_ctx = safe_unit_sphere(
                    torch.einsum("nkb,nbsd->nksd", alpha, nl_beats_flat.float())
                )
                g_raw = torch.sigmoid(
                    self.nl_slot_gate(h_sem).float().view(n_items, k_modes, self.spec.num_slots, 1)
                )
                m_nl = (
                    torch.ones((n_items, 1, 1, 1), dtype=torch.float32, device=h_sem.device)
                    if has_nl_flat is None
                    else has_nl_flat.float().view(n_items, 1, 1, 1)
                )
                g_eff = 0.72 * g_raw * m_nl
                frames_k = safe_unit_sphere((1.0 - g_eff) * frames_k + g_eff * nl_ctx)

        if not is_repair:
            return frames_k, r0_logits
        if has_l3 and resid_frame_flat is not None:
            gw = F.softmax(self.hop2_pointer_gate(h_sem).float(), dim=-1)
            w_keep = gw[:, 0].view(-1, 1, 1)
            w_tx = gw[:, 1].view(-1, 1, 1)
            w_ty = gw[:, 2].view(-1, 1, 1)
            r_tx = resid_frame_flat[:, 2, :].unsqueeze(1)
            r_ty = resid_frame_flat[:, 3, :].unsqueeze(1)
            s2_blend = safe_unit_sphere(w_keep * frames_k[:, :, 2, :] + w_tx * r_tx + w_ty * r_ty)
            frames_k = torch.stack(
                [frames_k[:, :, 0, :], frames_k[:, :, 1, :], s2_blend, frames_k[:, :, 3, :]], dim=2
            )
        rep_logits = self.repair_mode_scorer(h_sem)
        return frames_k, rep_logits

    def forward_dual_modality_teacher_forced(
        self,
        target_frames: torch.Tensor,
        target_mask: torch.Tensor,
        nl_intent_beats: torch.Tensor,
        has_nl: torch.Tensor,
        goal_io_seq: torch.Tensor,
        io_shot_mask: torch.Tensor,
        has_io: torch.Tensor,
        has_repair_ctx: Optional[torch.Tensor] = None,
        draft_frames: Optional[torch.Tensor] = None,
        draft_mask: Optional[torch.Tensor] = None,
        resid_frame: Optional[torch.Tensor] = None,
        l3_bank: Optional[torch.Tensor] = None,
        frozen_beh_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Unified teacher-forced forward supporting `IO-Only`, `NL-Only`, `NL+IO`, & Repair.

        Stream layout entering `GatedDeltaNetStreamV6`:
          `[NL_Beat_0 (1, mask=has_nl), NL_Beat_1 (1, mask=has_nl), IO_Goal_Beat (1, mask=has_io),`
          ` Draft_Beats (L_d, mask=has_repair & draft_mask), Resid_Beat (1, mask=has_repair), Target[:, :-1]]`

        Because `GatedDeltaNetStreamV6` freezes matrix state `S` on `mask == False`, the state at
        index `2` (after `IO_Goal_Beat`) for Round-0 items is bit-identical to stepping ONLY the
        active modality beats (`[NL_0, NL_1]`, `[IO_Goal]`, or `[NL_0, NL_1, IO_Goal]`)!
        """
        bsz, t_out, _, _ = target_frames.shape
        dev = target_frames.device
        nl_bool = has_nl.to(device=dev, dtype=torch.bool)
        io_bool = has_io.to(device=dev, dtype=torch.bool)
        assert bool((nl_bool | io_bool).all()), "At least one modality (NL or IO) must be active!"

        beh_masked = (
            frozen_beh_emb * io_bool.float().unsqueeze(-1)
            if frozen_beh_emb is not None
            else None
        )
        io_h, io_frame = self.encode_io_goal(
            goal_io_seq, io_shot_mask=io_shot_mask, l3_bank=l3_bank, frozen_beh_emb=beh_masked
        )
        goal_h = self.fuse_dual_goal_context(nl_intent_beats, nl_bool, io_h, io_bool, l3_bank=l3_bank)

        prefix_f: List[torch.Tensor] = [
            nl_intent_beats[:, 0:1, :, :],
            nl_intent_beats[:, 1:2, :, :],
            io_frame.unsqueeze(1),
        ]
        prefix_m: List[torch.Tensor] = [
            nl_bool.unsqueeze(1),
            nl_bool.unsqueeze(1),
            io_bool.unsqueeze(1),
        ]
        prefix_p: List[torch.Tensor] = [
            torch.full((bsz, 1), PHASE_NL_INTENT_0, dtype=torch.long, device=dev),
            torch.full((bsz, 1), PHASE_NL_INTENT_1, dtype=torch.long, device=dev),
            torch.full((bsz, 1), PHASE_IO_GOAL, dtype=torch.long, device=dev),
        ]

        use_rep = (
            has_repair_ctx is not None
            and bool(has_repair_ctx.any())
            and draft_frames is not None
            and resid_frame is not None
        )
        if not use_rep:
            if t_out > 1:
                prefix_f.append(target_frames[:, :-1])
                prefix_m.append(target_mask[:, 1:])
                prefix_p.append(torch.full((bsz, t_out - 1), PHASE_TARGET_BEAT, dtype=torch.long, device=dev))
            full_f = torch.cat(prefix_f, dim=1)
            full_m = torch.cat(prefix_m, dim=1)
            full_p = torch.cat(prefix_p, dim=1)
            x_in = self._embed_step_input(full_f, full_p, goal_h, resid_step_bias=None)
            h_full = self.deltanet(x_in, mask=full_m)
            # Last active prefix beat is index 2 (`IO_Goal`) when `io_bool` else index 1 (`NL_Beat_1`)!
            h_first = torch.where(io_bool.unsqueeze(-1), h_full[:, 2, :], h_full[:, 1, :]).unsqueeze(1)
            if t_out > 1:
                return torch.cat([h_first, h_full[:, 3 : 2 + t_out, :]], dim=1)
            return h_first

        assert has_repair_ctx is not None and draft_frames is not None and resid_frame is not None
        rep_bool = has_repair_ctx.to(device=dev, dtype=torch.bool) & io_bool
        l_draft = draft_frames.size(1)
        d_mask = draft_mask.to(device=dev, dtype=torch.bool) & rep_bool.unsqueeze(1) if draft_mask is not None else rep_bool.unsqueeze(1).expand(bsz, l_draft)

        prefix_f.extend([draft_frames, resid_frame.unsqueeze(1)])
        prefix_m.extend([d_mask, rep_bool.unsqueeze(1)])
        prefix_p.extend([
            torch.full((bsz, l_draft), PHASE_DRAFT_BEAT, dtype=torch.long, device=dev),
            torch.full((bsz, 1), PHASE_RESIDUAL_BEAT, dtype=torch.long, device=dev),
        ])
        if t_out > 1:
            prefix_f.append(target_frames[:, :-1])
            prefix_m.append(target_mask[:, 1:])
            prefix_p.append(torch.full((bsz, t_out - 1), PHASE_TARGET_BEAT, dtype=torch.long, device=dev))

        full_f = torch.cat(prefix_f, dim=1)
        full_m = torch.cat(prefix_m, dim=1)
        full_p = torch.cat(prefix_p, dim=1)

        x_base = self._embed_step_input(full_f, full_p, goal_h, resid_step_bias=None)
        r_bias = self.resid_step_proj(resid_frame.float().reshape(bsz, -1)) * rep_bool.float().unsqueeze(-1)
        bias_seq = torch.zeros_like(x_base)
        # Residual beat starts at index `3 + l_draft`
        bias_seq[:, 3 + l_draft :, :] = r_bias.unsqueeze(1)
        h_full = self.deltanet(x_base + bias_seq, mask=full_m)

        h0_r0 = torch.where(io_bool.unsqueeze(-1), h_full[:, 2, :], h_full[:, 1, :])
        h0_rep = h_full[:, 3 + l_draft, :]
        h_first = torch.where(rep_bool.unsqueeze(-1), h0_rep, h0_r0).unsqueeze(1)
        if t_out > 1:
            h_rest = h_full[:, 4 + l_draft :, :]
            return torch.cat([h_first, h_rest], dim=1)
        return h_first

    @torch.no_grad()
    def prefill_dual_modality_context(
        self,
        goal_h: torch.Tensor,
        nl_intent_beats: Optional[torch.Tensor] = None,
        has_nl: bool = False,
        io_frame: Optional[torch.Tensor] = None,
        has_io: bool = False,
        draft_frames: Optional[torch.Tensor] = None,
        resid_frame: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], Optional[torch.Tensor]]:
        """Step-by-step recurrent context prefill bit-identical to `forward_dual_modality_teacher_forced`."""
        assert has_nl or has_io, "At least one of has_nl or has_io must be True!"
        bsz = goal_h.size(0)
        dev = goal_h.device
        states: Optional[List[torch.Tensor]] = None
        h_cur: Optional[torch.Tensor] = None

        if has_nl:
            assert nl_intent_beats is not None
            p0 = torch.full((bsz,), PHASE_NL_INTENT_0, dtype=torch.long, device=dev)
            x0 = self._embed_step_input(nl_intent_beats[:, 0], p0, goal_h, resid_step_bias=None)
            h_cur, states = self.deltanet.step(x0, states=states)

            p1 = torch.full((bsz,), PHASE_NL_INTENT_1, dtype=torch.long, device=dev)
            x1 = self._embed_step_input(nl_intent_beats[:, 1], p1, goal_h, resid_step_bias=None)
            h_cur, states = self.deltanet.step(x1, states=states)

        if has_io:
            assert io_frame is not None
            pio = torch.full((bsz,), PHASE_IO_GOAL, dtype=torch.long, device=dev)
            xio = self._embed_step_input(io_frame, pio, goal_h, resid_step_bias=None)
            h_cur, states = self.deltanet.step(xio, states=states)

        assert h_cur is not None and states is not None
        if draft_frames is None or resid_frame is None or not has_io:
            return h_cur, states, None

        p_draft = torch.full((bsz,), PHASE_DRAFT_BEAT, dtype=torch.long, device=dev)
        for t in range(draft_frames.size(1)):
            xd = self._embed_step_input(draft_frames[:, t], p_draft, goal_h, resid_step_bias=None)
            h_cur, states = self.deltanet.step(xd, states=states)

        r_bias = self.resid_step_proj(resid_frame.float().reshape(bsz, -1))
        p_res = torch.full((bsz,), PHASE_RESIDUAL_BEAT, dtype=torch.long, device=dev)
        xr = self._embed_step_input(resid_frame, p_res, goal_h, resid_step_bias=r_bias)
        h_cur, states = self.deltanet.step(xr, states=states)
        return h_cur, states, r_bias

    @torch.no_grad()
    def step_decode_beat(
        self,
        prev_target_frame: torch.Tensor,
        goal_h: torch.Tensor,
        states: Sequence[Optional[torch.Tensor]],
        resid_step_bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        bsz = prev_target_frame.size(0)
        p_tgt = torch.full((bsz,), PHASE_TARGET_BEAT, dtype=torch.long, device=prev_target_frame.device)
        xt = self._embed_step_input(prev_target_frame, p_tgt, goal_h, resid_step_bias=resid_step_bias)
        return self.deltanet.step(xt, states=states)


# ---------------------------------------------------------------------------
# 7. Dual-Modality Loss, 1/2-Hop Rich+L3 Rollout & Prompt-Only Repair Synthesizer
# ---------------------------------------------------------------------------


def compute_dual_modality_wta_loss(
    model: DualModalityUniversalRightBrain,
    h_sem_flat: torch.Tensor,
    target_frames_flat: torch.Tensor,
    target_slot_ids_flat: torch.Tensor,
    anchor_bank: RichUniversalSlotAnchorBank,
    target_l3_rows_flat: Optional[torch.Tensor] = None,
    c_l3: Optional[torch.Tensor] = None,
    is_repair_phase: bool = False,
    resid_frame_flat: Optional[torch.Tensor] = None,
    nl_beats_flat: Optional[torch.Tensor] = None,
    has_nl_flat: Optional[torch.Tensor] = None,
    temp_l1: float = 0.10,
    temp_l3: float = 0.07,
    l3_margin: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """`#135` `K=4` EMA-WTA loss with L3 1-hop & 2-hop hard-negative Slot-2 margin alignment."""
    callosum = model.callosum
    dev = h_sem_flat.device
    n = h_sem_flat.size(0)
    k = callosum.num_modes
    has_l3 = c_l3 is not None and target_l3_rows_flat is not None
    frames_k, mode_logits = model.predict_k_frames_for_phase(
        h_sem_flat,
        is_repair=is_repair_phase,
        resid_frame_flat=resid_frame_flat,
        has_l3=has_l3,
        nl_beats_flat=nl_beats_flat,
        has_nl_flat=has_nl_flat,
    )

    with _fp32_guard(dev):
        tgt_u = safe_unit_sphere(target_frames_flat)
        slot_cos = (frames_k * tgt_u.unsqueeze(1)).sum(dim=-1)
        mean_cos = slot_cos.mean(dim=-1)

        with torch.no_grad():
            ema_cur = callosum.branch_load_ema.to(device=dev, dtype=torch.float32)
            b_ema = -callosum.ema_balance_strength * (ema_cur - (1.0 / float(k))).unsqueeze(0)
            k_star = (mean_cos.detach() + b_ema).argmax(dim=-1)
            if callosum.training and n > 0:
                hist = F.one_hot(k_star, num_classes=k).float().mean(dim=0)
                callosum.branch_load_ema.copy_(
                    callosum.ema_decay * callosum.branch_load_ema
                    + (1.0 - callosum.ema_decay) * hist.to(callosum.branch_load_ema.device)
                )

        rows = torch.arange(n, device=dev)
        win_frame = frames_k[rows, k_star]

        slot_weights = (
            torch.tensor([1.0, 0.85, 1.85, 1.15], device=dev, dtype=torch.float32)
            if has_l3
            else torch.tensor([1.0, 1.0, 1.1, 1.1], device=dev, dtype=torch.float32)
        )
        loss_cos = ((1.0 - (win_frame * tgt_u).sum(dim=-1)) * slot_weights).mean()

        op_bank = anchor_bank.get_op_bank()
        sym_bank = anchor_bank.get_sym_bank()
        loss_s0 = F.cross_entropy((win_frame[:, 0, :] @ op_bank.T) / temp_l1, target_slot_ids_flat[:, 0].long())
        loss_s1 = F.cross_entropy((win_frame[:, 1, :] @ sym_bank.T) / temp_l1, target_slot_ids_flat[:, 1].long())
        loss_s3 = F.cross_entropy((win_frame[:, 3, :] @ sym_bank.T) / temp_l1, target_slot_ids_flat[:, 3].long())

        loss_margin = win_frame.sum() * 0.0
        if has_l3:
            assert c_l3 is not None and target_l3_rows_flat is not None
            c_u = safe_unit_sphere(c_l3)
            is_l3 = target_l3_rows_flat >= 0
            s2_parts: List[torch.Tensor] = []
            if bool(is_l3.any()):
                l3_targets = target_l3_rows_flat[is_l3].long()
                sims_l3 = win_frame[is_l3, 2, :] @ c_u.T
                s2_parts.append(F.cross_entropy(sims_l3 / temp_l3, l3_targets))
                n_l3 = sims_l3.size(0)
                pos_sim = sims_l3[torch.arange(n_l3, device=dev), l3_targets]
                pos_mask = F.one_hot(l3_targets, num_classes=c_u.size(0)).bool()
                hardest_neg = sims_l3.masked_fill(pos_mask, -1e9).max(dim=-1).values
                loss_margin = F.relu(l3_margin - (pos_sim - hardest_neg)).mean()
            if bool((~is_l3).any()):
                s2_parts.append(
                    F.cross_entropy(
                        (win_frame[~is_l3, 2, :] @ sym_bank.T) / temp_l1,
                        target_slot_ids_flat[~is_l3, 2].long(),
                    )
                )
            loss_s2 = sum(s2_parts) / max(len(s2_parts), 1)
            loss_ce = 0.25 * (loss_s0 + loss_s1 + 2.0 * loss_s2 + loss_s3)
        else:
            loss_s2 = F.cross_entropy((win_frame[:, 2, :] @ sym_bank.T) / temp_l1, target_slot_ids_flat[:, 2].long())
            loss_ce = 0.25 * (loss_s0 + loss_s1 + loss_s2 + loss_s3)

        loss_mode = F.cross_entropy(mode_logits.float(), k_star)
        flat_k = safe_unit_sphere(frames_k.reshape(n, k, -1))
        sim_kk = torch.bmm(flat_k, flat_k.transpose(1, 2))
        eye = torch.eye(k, device=dev, dtype=torch.bool).unsqueeze(0)
        loss_repel = F.relu(sim_kk.masked_fill(eye, -1.0) - callosum.repel_cos_threshold).pow(2).mean()

        total = loss_cos + 0.60 * loss_ce + 0.85 * loss_margin + 0.25 * loss_mode + 0.05 * loss_repel
        return total, {"loss_total": float(total.detach().item())}


def _next_temp_var(active_names: Sequence[str]) -> str:
    idx = 0
    existing = set(active_names)
    while f"t{idx}" in existing:
        idx += 1
    return f"t{idx}"


@torch.no_grad()
def encode_dual_program_to_4slot_frames(
    program_source: str,
    anchor_bank: RichUniversalSlotAnchorBank,
    device: torch.device,
    c_l3: Optional[torch.Tensor] = None,
    fn_to_idx: Optional[Dict[str, int]] = None,
    max_beats: int = 6,
) -> Tuple[torch.Tensor, List[Tuple[int, int, int, int]], List[int]]:
    """Compile a Python function (including 1-hop & 2-hop L3 calls!) into `(T, 4, 256)` frames."""
    op_bank = anchor_bank.get_op_bank()
    sym_bank = anchor_bank.get_sym_bank()
    s0_noop = RICH_OP_TO_ID["PASS_NOOP"]
    noop = torch.stack(
        [op_bank[s0_noop], sym_bank[RICH_NONE_SYM_ID], sym_bank[RICH_NONE_SYM_ID], sym_bank[RICH_NONE_SYM_ID]],
        dim=0,
    ).unsqueeze(0)

    try:
        mod = ast.parse(program_source)
    except SyntaxError:
        return noop, [(s0_noop, RICH_NONE_SYM_ID, RICH_NONE_SYM_ID, RICH_NONE_SYM_ID)], [-1]
    if not mod.body or not isinstance(mod.body[0], ast.FunctionDef):
        return noop, [(s0_noop, RICH_NONE_SYM_ID, RICH_NONE_SYM_ID, RICH_NONE_SYM_ID)], [-1]

    allowed_g = tuple(fn_to_idx.keys()) if fn_to_idx else ()
    cf = compile_rich_function_ast(mod.body[0], source_file="dual_prog", module_globals=allowed_g)
    if cf is None or not cf.beats:
        return noop, [(s0_noop, RICH_NONE_SYM_ID, RICH_NONE_SYM_ID, RICH_NONE_SYM_ID)], [-1]

    c_u = safe_unit_sphere(c_l3) if (c_l3 is not None and c_l3.size(0) > 0) else None
    frames: List[torch.Tensor] = []
    slot_ids_out: List[Tuple[int, int, int, int]] = []
    l3_rows_out: List[int] = []

    for b in cf.beats[:max_beats]:
        if (
            c_u is not None
            and fn_to_idx
            and b.base_op in ("ASSIGN_CALL_1", "ASSIGN_CALL_2")
            and b.arg0_callee in fn_to_idx
        ):
            fn_i = fn_to_idx[b.arg0_callee]
            s0_id = RICH_OP_TO_ID["ASSIGN_CALL_2"]
            # Distinguish Hop-1 `fn(x, y)` / `fn(y, x)` / `fn(x)` from Hop-2 `fn(t0, y)` / `fn(y, t0)` / `fn(t0)`
            a_first = b.arg1_args_ctrl
            a_second = b.extra_meta[0] if b.extra_meta else None
            if a_first == "t0":
                dir_f = 0
                comp_idx = 1 if a_second == "y" else 0
            elif a_second == "t0":
                dir_f = 1
                comp_idx = 1 if a_first == "y" else 0
            else:
                dir_f = 1 if a_first == "y" else 0
                comp_idx = dir_f

            row_id = fn_i * 2 + dir_f
            s3_id = L1_RICH_SYM_COUNT + comp_idx
            s_tup = (s0_id, RICH_FRESH_SYM_ID, RICH_NONE_SYM_ID, s3_id)
            frames.append(
                torch.stack([op_bank[s0_id], sym_bank[RICH_FRESH_SYM_ID], c_u[row_id], sym_bank[s3_id]], dim=0)
            )
            slot_ids_out.append(s_tup)
            l3_rows_out.append(row_id)
        else:
            s_tup = encode_rich_beat_slot_ids(b)
            st = to_device_safe(torch.tensor([s_tup], dtype=torch.long), device)
            frames.append(anchor_bank.embed_slot_ids(st)[0])
            slot_ids_out.append(s_tup)
            l3_rows_out.append(-1)

    return torch.stack(frames, dim=0), slot_ids_out, l3_rows_out


@dataclass(frozen=True)
class DualModalityUniversalSynthesizer:
    """End-to-end Dual-Modality Bridge bundling Intent Encoder + Universal Right Brain + Non-AR Left Brain."""

    intent_encoder: BilingualIntentFrameEncoder
    right_brain: DualModalityUniversalRightBrain
    left_brain: NonARSimplexCodeLeftBrain
    anchor_bank: RichUniversalSlotAnchorBank


def _dual_selection_key(
    obs: RichPromptResidualObs,
    has_nl: bool,
    nl_align_cos: float,
    mode_score: float,
) -> Tuple[float, ...]:
    """Candidate ranking key using ONLY `prompt_io` residuals + optional `NL` frame alignment."""
    valid_f = 1.0 if (obs.syntax_valid and obs.scope_valid) else 0.0
    if obs.passed_all_prompt:
        if has_nl:
            # When NL spec is present, an `if` guard or clamp requested by NL may be unexercised on
            # 2-3 small prompt points (`ambig_numeric_branch`!). Rank prompt-passing candidates by
            # predicate-weighted spherical alignment with the NL Propositional Intent Frames!
            dead_pen = 1.5 if obs.has_dead_assign else 0.0
            nl_score = float(nl_align_cos) + 0.05 * math.tanh(float(mode_score) / 3.0) - dead_pen
            return (valid_f, 1.0, round(nl_score, 4), float(obs.prompt_passed_count), 0.0, float(mode_score))
        return (valid_f, 1.0, -obs.parsimony_penalty, float(obs.prompt_passed_count), 0.0, float(mode_score))

    err_term = -math.log1p(min(obs.mean_err_score, 1e6)) - (0.05 if has_nl else 0.15) * obs.parsimony_penalty
    align_bonus = max(obs.t0_align_bonus, 0.5 * nl_align_cos if has_nl else 0.0)
    return (
        valid_f,
        0.0,
        float(obs.prompt_passed_count),
        round(align_bonus, 4),
        err_term,
        float(mode_score),
    )


_STR_ONLY_BASE_OPS: Set[str] = {
    "ASSIGN_METH_STRIP", "ASSIGN_METH_LOWER", "ASSIGN_METH_UPPER", "ASSIGN_METH_SPLIT",
    "ASSIGN_METH_JOIN", "ASSIGN_METH_STARTSWITH", "ASSIGN_METH_ENDSWITH", "ASSIGN_METH_FIND",
    "ASSIGN_STR_REPLACE_EMPTY", "ASSIGN_STR_REPLACE_UNDER", "ASSIGN_STR_REPLACE_DASH",
    "ASSIGN_STR_REPLACE_SPACE", "SELF_STR_REPLACE", "IF_STARTSWITH", "IF_ENDSWITH",
    "RETURN_METH_STRIP", "RETURN_METH_LOWER", "RETURN_METH_UPPER",
}
_LIST_LOOP_BASE_OPS: Set[str] = {
    "ASSIGN_LIST", "EXPR_LIST_APPEND", "EXPR_LIST_EXTEND", "FOR_ITER", "FOR_RANGE_LEN",
}
_DICT_ONLY_BASE_OPS: Set[str] = {
    "ASSIGN_DICT_EMPTY", "ASSIGN_DICT_1", "DICT_SETITEM", "ASSIGN_DICT_GET_NONE",
    "ASSIGN_DICT_GET_ZERO", "ASSIGN_DICT_GET_EMPTY_STR", "ASSIGN_METH_COPY",
    "ASSIGN_METH_KEYS", "ASSIGN_METH_VALUES", "ASSIGN_METH_ITEMS", "RETURN_DICT_GET",
}
_SLICE_BASE_OPS: Set[str] = {
    "ASSIGN_SLICE_PREFIX", "ASSIGN_SLICE_SUFFIX", "RETURN_SLICE_PREFIX", "RETURN_SLICE_SUFFIX",
}


def filter_ops_by_visible_modality_types(
    allowed_ops: Set[str],
    prompt_io: Optional[Sequence[Tuple[Any, Any, Any]]] = None,
    nl_spec: Optional[str] = None,
    has_l3: bool = False,
) -> Set[str]:
    """Prune cross-type runtime-error L0/L1 ops strictly from visible `prompt_io[0]` or `nl_spec`."""
    if has_l3:
        return set(allowed_ops)

    forbidden_bases: Set[str] = set()
    if prompt_io is not None and len(prompt_io) > 0:
        x0, y0 = prompt_io[0][0], prompt_io[0][1]
        if _is_non_bool_number(x0) and _is_non_bool_number(y0):
            forbidden_bases |= (
                _STR_ONLY_BASE_OPS | _LIST_LOOP_BASE_OPS | _DICT_ONLY_BASE_OPS | _SLICE_BASE_OPS
                | {"IF_IN", "IF_NOTIN", "ASSIGN_SUBSCRIPT", "RETURN_SUBSCRIPT", "ASSIGN_METH_COUNT"}
            )
        elif isinstance(x0, str):
            forbidden_bases |= (_LIST_LOOP_BASE_OPS | _DICT_ONLY_BASE_OPS)
            if isinstance(y0, str):
                forbidden_bases |= _SLICE_BASE_OPS
        elif isinstance(x0, (list, tuple)):
            forbidden_bases |= (_STR_ONLY_BASE_OPS | _DICT_ONLY_BASE_OPS)
        elif isinstance(x0, dict):
            forbidden_bases |= (_LIST_LOOP_BASE_OPS | _SLICE_BASE_OPS)
            if x0 and not any(isinstance(v, str) for v in x0.values()):
                forbidden_bases |= _STR_ONLY_BASE_OPS
    elif nl_spec is not None and len(nl_spec.strip()) > 0:
        low = nl_spec.lower()
        is_dict = any(w in low for w in ("dict", "mapping", "字典", "映射"))
        is_list = any(w in low for w in ("list", "列表"))
        is_str = any(
            w in low
            for w in (
                "strip", "trim", "lowercase", "uppercase", "substring", "space", "underscore",
                "hyphen", "dash", "prefix", "suffix", "split", "空白", "小写", "大写", "子串",
                "空格", "下划线", "连字符", "短横", "前缀", "后缀", "切分", "字符串",
            )
        )
        if is_dict:
            forbidden_bases |= (_LIST_LOOP_BASE_OPS | _SLICE_BASE_OPS)
        elif is_list and not is_str:
            forbidden_bases |= (_STR_ONLY_BASE_OPS | _DICT_ONLY_BASE_OPS)
        elif is_str and not is_list:
            forbidden_bases |= (_LIST_LOOP_BASE_OPS | _DICT_ONLY_BASE_OPS)
        elif not (is_dict or is_list or is_str):
            forbidden_bases |= (_STR_ONLY_BASE_OPS | _LIST_LOOP_BASE_OPS | _DICT_ONLY_BASE_OPS | _SLICE_BASE_OPS)

    filtered = {op for op in allowed_ops if split_indented_op(op)[1] not in forbidden_bases}
    return filtered if any(split_indented_op(op)[1].startswith("RETURN_") for op in filtered) else set(allowed_ops)


@torch.no_grad()
def _rollout_dual_trajectory(
    synthesizer: DualModalityUniversalSynthesizer,
    goal_h: torch.Tensor,
    h_start: torch.Tensor,
    st_start: Sequence[Optional[torch.Tensor]],
    resid_step_bias: Optional[torch.Tensor],
    resid_frame_single: Optional[torch.Tensor],
    mode_k: int,
    allowed_ops: Set[str],
    device: torch.device,
    max_beats: int = 6,
    nl_beats_single: Optional[torch.Tensor] = None,
    has_nl_bool: bool = False,
    c_l3_mounted: Optional[torch.Tensor] = None,
    l3_entries: Sequence[ScannedFunctionEntry] = (),
    blocked_l3_beat0_rows: Optional[Set[int]] = None,
    pivot_step: int = -1,
    pivot_slot: int = -1,
    pivot_rank: int = 0,
) -> Tuple[str, torch.Tensor, Tuple[int, int], List[bool]]:
    """Roll out a multi-type / bounded-loop / 1-or-2-hop anonymized L3 Python function."""
    model = synthesizer.right_brain
    left_brain = synthesizer.left_brain
    anchor_bank = synthesizer.anchor_bank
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
    has_nl_t = torch.tensor([has_nl_bool], device=device, dtype=torch.bool)

    h_sem0 = model.extract_sem_state(h_start, l3_bank=c_u, resid_frame=resid_frame_single, has_repair_mask=rep_mask)
    fk0, _ = model.predict_k_frames_for_phase(
        h_sem0,
        is_repair=is_rep,
        resid_frame_flat=resid_frame_single,
        has_l3=has_l3,
        nl_beats_flat=nl_beats_single,
        has_nl_flat=has_nl_t,
    )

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
    hop1_return_type: Optional[str] = None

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
                h_sem_t,
                is_repair=is_rep,
                resid_frame_flat=resid_frame_single,
                has_l3=has_l3,
                nl_beats_flat=nl_beats_single,
                has_nl_flat=has_nl_t,
            )
            z_hat = fk_t[0, int(ml_t[0].argmax().item())]

        z_u = safe_unit_sphere(z_hat)
        fresh_nm = _next_temp_var(active_names)

        step_ops = set(allowed_ops)
        if has_l3 and step_idx == 0:
            step_ops = {"ASSIGN_CALL_2"}
        elif has_l3 and step_idx == 1 and "t0" in active_names:
            # Allow BOTH 2nd-hop L3 call (`ASSIGN_CALL_2`) AND all valid L1 post-ops!
            step_ops = set(allowed_ops) | {"ASSIGN_CALL_2"}
        else:
            step_ops.discard("ASSIGN_CALL_2")

        if step_idx == max_beats - 1:
            target_d = min(MAX_INDENT_DEPTH, prev_indent + 1) if prev_was_header else 0
            ret_ops = {
                op for op in step_ops
                if split_indented_op(op)[0] == target_d and split_indented_op(op)[1].startswith("RETURN_")
            }
            if ret_ops:
                step_ops = ret_ops
        elif step_idx == max_beats - 2:
            step_ops = {op for op in step_ops if not is_header_op(op)}

        allow_extra_meta = has_l3 and step_idx in (0, 1)
        op_mask = build_rich_op_valid_mask(
            n_active=len(active_names),
            device=device,
            allowed_ops=step_ops,
            forbid_extra_meta_ops=(not allow_extra_meta),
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

        if has_l3 and base_op == "ASSIGN_CALL_2" and step_idx in (0, 1):
            assert c_u is not None
            m_c = torch.ones((c_u.size(0),), dtype=torch.bool, device=device)
            if step_idx == 0 and blocked_l3_beat0_rows and len(blocked_l3_beat0_rows) < c_u.size(0):
                for dr in blocked_l3_beat0_rows:
                    if 0 <= dr < c_u.size(0):
                        m_c[dr] = False
            elif step_idx == 1 and hop1_return_type is not None:
                # Type-safe 2nd-hop mask: only allow mounted L3 functions whose param accepts `t0`'s type!
                type_compatible_rows: List[int] = []
                for f_i, ent2 in enumerate(l3_entries):
                    if ent2.arity == 1:
                        if ent2.param_types[0] in (hop1_return_type, "any"):
                            type_compatible_rows.append(f_i * 2 + 0)
                    else:
                        if ent2.param_types[0] in (hop1_return_type, "any"):
                            type_compatible_rows.append(f_i * 2 + 0)
                        if ent2.param_types[1] in (hop1_return_type, "any"):
                            type_compatible_rows.append(f_i * 2 + 1)
                if type_compatible_rows:
                    m_c.fill_(False)
                    for vr in type_compatible_rows:
                        m_c[vr] = True

            r2 = pivot_rank if (step_idx == pivot_step and pivot_slot == 2) else 0
            row_id, m2_val = _pick_kth_masked(z_u[2] @ c_u.T, m_c, rank=r2)
            if m2_val < best_unc[0]:
                best_unc = (m2_val, step_idx, 2)

            fn_idx = row_id // 2
            dir_f = row_id % 2
            entry = l3_entries[fn_idx]

            if step_idx == 0:
                hop1_return_type = entry.return_type
                if entry.arity == 1:
                    call_code = f"{fresh_nm} = {entry.fn_id}(x)" if dir_f == 0 else f"{fresh_nm} = {entry.fn_id}(y)"
                else:
                    call_code = f"{fresh_nm} = {entry.fn_id}(x, y)" if dir_f == 0 else f"{fresh_nm} = {entry.fn_id}(y, x)"
                s3_id = L1_RICH_SYM_COUNT + dir_f
            else:
                # 2nd-hop L3 call consuming `t0`!
                if entry.arity == 1:
                    call_code = f"{fresh_nm} = {entry.fn_id}(t0)"
                    s3_id = L1_RICH_SYM_COUNT + 0
                else:
                    m3_xy = torch.zeros(NUM_RICH_SYM_ANCHORS, dtype=torch.bool, device=device)
                    m3_xy[L1_RICH_SYM_COUNT + 0] = True
                    m3_xy[L1_RICH_SYM_COUNT + 1] = True
                    r3 = pivot_rank if (step_idx == pivot_step and pivot_slot == 3) else 0
                    s3_id, ms3 = _pick_kth_masked(z_u[3] @ sym_bank.T, m3_xy, rank=r3)
                    if ms3 < best_unc[0]:
                        best_unc = (ms3, step_idx, 3)
                    comp_arg = decode_rich_anchor_id_to_symbol(s3_id, active_names)
                    call_code = (
                        f"{fresh_nm} = {entry.fn_id}(t0, {comp_arg})"
                        if dir_f == 0
                        else f"{fresh_nm} = {entry.fn_id}({comp_arg}, t0)"
                    )

            indented_beats.append((0, call_code))
            guard_flags.append(False)
            active_names.append(fresh_nm)
            cur_z = torch.stack([op_bank[s0_id], sym_bank[RICH_FRESH_SYM_ID], c_u[row_id], sym_bank[s3_id]], dim=0)
            snapped_frames.append(cur_z)
            prev_indent = 0
            prev_was_header = False
        else:
            spec_op = get_rich_op_arity_spec(s0_id)
            m1, m2, m3 = build_rich_op_arity_slot_masks(s0_id, n_active=len(active_names), device=device)
            s1_id, ms1 = _pick_kth_masked(
                z_u[1] @ sym_bank.T, m1, rank=(pivot_rank if (step_idx == pivot_step and pivot_slot == 1) else 0)
            )
            if spec_op.tie_slot2_to_slot1:
                s2_id, ms2 = s1_id, 1e9
            else:
                s2_id, ms2 = _pick_kth_masked(
                    z_u[2] @ sym_bank.T, m2, rank=(pivot_rank if (step_idx == pivot_step and pivot_slot == 2) else 0)
                )
            if spec_op.collapse_opt_pair and s2_id == RICH_NONE_SYM_ID:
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

            if base_op.startswith("RETURN_") and ind_true == 0:
                break

    prog_src = assemble_rich_function_source(indented_beats, func_name="solve", params=("x", "y"))
    return prog_src, torch.stack(snapped_frames, dim=0), (best_unc[1], best_unc[2]), guard_flags


@torch.no_grad()
def synthesize_dual_modality(
    synthesizer: DualModalityUniversalSynthesizer,
    allowed_ops: Set[str],
    device: torch.device,
    nl_spec: Optional[str] = None,
    prompt_io: Optional[Sequence[Tuple[Any, Any, Any]]] = None,
    max_repair_rounds: int = 3,
    use_prompt_filter: bool = True,
    num_candidates_per_round: int = 4,
    max_beats: int = 6,
    c_l3_mounted: Optional[torch.Tensor] = None,
    l3_entries: Sequence[ScannedFunctionEntry] = (),
    l3_card_embs: Optional[torch.Tensor] = None,
    rb_beh_frozen: Optional[RichCallSiteBehaviorRightBrain] = None,
) -> RepairSynthesisResult:
    """Synthesize `def solve(x, y): ...` across `IO-Only`, `NL-Only`, or `NL + IO + Repair`.

    Strict Structural Anti-Cheat Invariants:
      1. Signature DOES NOT ACCEPT `unseen_grade_io`, `grade_inputs`, `grade_outputs`, `gt_source`, or `task`.
      2. When `prompt_io is None` (`Arm_C_NL_Only_Blind_{ZH,EN}`) or `use_prompt_filter=False`
         (`Arm_A_IO_Only_Blind`), executes **ZERO** sandbox calls (`total_prompt_sandbox_evals == 0`)!
      3. When `use_prompt_filter=True` (`Arm_B` / `Arm_D`), executes candidates ONLY on `prompt_io`!
    """
    intent_enc = synthesizer.intent_encoder
    model = synthesizer.right_brain
    left_brain = synthesizer.left_brain
    anchor_bank = synthesizer.anchor_bank

    intent_enc.eval()
    model.eval()
    left_brain.eval()
    if rb_beh_frozen is not None:
        rb_beh_frozen.eval()

    has_nl = nl_spec is not None and len(str(nl_spec).strip()) > 0
    has_io = prompt_io is not None and len(prompt_io) > 0
    assert has_nl or has_io, "Must provide at least `nl_spec` or `prompt_io`!"

    has_l3 = c_l3_mounted is not None and len(l3_entries) > 0
    c_u = safe_unit_sphere(c_l3_mounted) if has_l3 else None
    repo_fn_ids = [e.fn_id for e in l3_entries]
    fn_to_idx = {e.fn_id: i for i, e in enumerate(l3_entries)}

    nl_beats: Optional[torch.Tensor] = None
    if has_nl:
        assert nl_spec is not None
        active_cards = l3_card_embs
        if has_l3 and active_cards is None:
            active_cards = intent_enc.encode_mounted_l3_cards(l3_entries, device=device)
        enc_out = intent_enc.encode_all([nl_spec], device=device, c_l3=c_u, l3_card_embs=active_cards)
        nl_beats = enc_out["intent_beats"]  # (1, 2, 4, 256)

    io_h: Optional[torch.Tensor] = None
    io_frame: Optional[torch.Tensor] = None
    if has_io:
        assert prompt_io is not None
        goal_beats = [encode_rich_callsite_io_beat(x, y, out) for x, y, out in prompt_io[:MAX_PROMPT_SHOTS]]
        k_shots = len(goal_beats)
        g_tensor = to_device_safe(torch.tensor([goal_beats], dtype=torch.float32), device)
        s_mask = torch.ones((1, k_shots), dtype=torch.bool, device=device)

        frozen_beh_emb: Optional[torch.Tensor] = None
        if has_l3 and rb_beh_frozen is not None:
            beh_5 = [goal_beats[i % k_shots] for i in range(5)]
            frozen_beh_emb = rb_beh_frozen(to_device_safe(torch.tensor([beh_5], dtype=torch.float32), device))

        io_h, io_frame = model.encode_io_goal(
            g_tensor, io_shot_mask=s_mask, l3_bank=c_u, frozen_beh_emb=frozen_beh_emb
        )

    goal_h = model.fuse_dual_goal_context(
        nl_intent_beats=nl_beats,
        has_nl=torch.tensor([has_nl], dtype=torch.bool, device=device),
        io_h=io_h,
        has_io=torch.tensor([has_io], dtype=torch.bool, device=device),
        l3_bank=c_u,
    )
    h0, st0, _ = model.prefill_dual_modality_context(
        goal_h=goal_h,
        nl_intent_beats=nl_beats,
        has_nl=has_nl,
        io_frame=io_frame,
        has_io=has_io,
    )
    h_sem0 = model.extract_sem_state(h0, l3_bank=c_u)
    has_nl_t = torch.tensor([has_nl], device=device, dtype=torch.bool)
    _, mode_logits0 = model.predict_k_frames_for_phase(
        h_sem0, is_repair=False, has_l3=has_l3, nl_beats_flat=nl_beats, has_nl_flat=has_nl_t
    )
    mode_scores0 = mode_logits0[0].float().cpu().tolist()
    ranked_modes0 = sorted(range(model.callosum.num_modes), key=lambda k: mode_scores0[k], reverse=True)
    effective_ops = filter_ops_by_visible_modality_types(
        allowed_ops, prompt_io=prompt_io, nl_spec=nl_spec, has_l3=has_l3
    )

    # --- Blind Top-1 Arms (`Arm_A_IO_Only_Blind`, `Arm_C_NL_Only_Blind_{ZH,EN}`): ZERO Sandbox Calls! ---
    if (not has_io) or (not use_prompt_filter and max_repair_rounds <= 0):
        prog0, _, _, gflags0 = _rollout_dual_trajectory(
            synthesizer=synthesizer,
            goal_h=goal_h,
            h_start=h0,
            st_start=st0,
            resid_step_bias=None,
            resid_frame_single=None,
            mode_k=ranked_modes0[0],
            allowed_ops=effective_ops,
            device=device,
            max_beats=max_beats,
            nl_beats_single=nl_beats,
            has_nl_bool=has_nl,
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

    assert prompt_io is not None
    vis_prompt_io = list(prompt_io[:MAX_PROMPT_SHOTS])
    helper_map = {e.fn_id: e.executable_source for e in l3_entries}
    # eval_pool: prog -> (obs, frames_t, resid_f, nl_align_cos, mode_score)
    eval_pool: Dict[str, Tuple[RichPromptResidualObs, torch.Tensor, torch.Tensor, float, float]] = {}
    blocked_l3_rows: Set[int] = set()
    total_evals = 0
    guard_trigs = 0
    guard_total = 0
    round_traces: List[RepairRoundTrace] = []

    def _compute_nl_align_cos(prog: str) -> float:
        if not has_nl or nl_beats is None:
            return 0.0
        _, s_ids_c, l3_r_c = encode_dual_program_to_4slot_frames(
            prog, anchor_bank, device=device, c_l3=c_u, fn_to_idx=fn_to_idx, max_beats=max_beats
        )
        cand_2b, _ = build_canonical_2beat_intent_targets(
            s_ids_c, anchor_bank, device=device, l3_rows_seq=l3_r_c, c_l3=c_u
        )
        slot_cos = (nl_beats[0] * cand_2b).sum(dim=-1)  # (2, 4)
        w = torch.tensor([0.50, 0.12, 0.20, 0.18], device=device, dtype=torch.float32)
        return float((slot_cos * w).sum(dim=-1).mean().item())

    def _extract_beat0_l3_row(prog: str) -> Optional[int]:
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
            prog, prompt_io=vis_prompt_io, helper_map=helper_map, allowed_globals=repo_fn_ids
        )
        total_evals += 1
        k_p = len(obs.per_io_features)
        res_t = to_device_safe(torch.tensor([obs.per_io_features], dtype=torch.float32), device)
        s_m = torch.ones((1, k_p), dtype=torch.bool, device=device)

        h2_tx_e: Optional[torch.Tensor] = None
        h2_ty_e: Optional[torch.Tensor] = None
        if has_l3 and rb_beh_frozen is not None and k_p > 0:
            h2_seq = [obs.hop2_beh_seq[i % k_p] for i in range(5)]
            h2_tx_e = rb_beh_frozen(to_device_safe(torch.tensor([h2_seq], dtype=torch.float32), device))
            h2_ty_e = h2_tx_e

        resid_f = model.residual_encoder(
            res_t,
            shot_mask=s_m,
            hop2_tx_emb=h2_tx_e,
            hop2_ty_emb=h2_ty_e,
            hop2_valid=to_device_safe(torch.tensor([1.0 if obs.has_valid_t0 else 0.0]), device),
            l3_bank=c_u,
        )
        nl_cos = _compute_nl_align_cos(prog)
        eval_pool[prog] = (obs, frames_t, resid_f, nl_cos, m_score)

        if has_l3 and not obs.passed_all_prompt and obs.t0_align_bonus < 0.5 and obs.prompt_passed_count < max(1, k_p - 1):
            # Only block Beat 0 if NL didn't strongly endorse this exact Beat-0 L3 callee
            if not has_nl or nl_cos < 0.52:
                r_b0 = _extract_beat0_l3_row(prog)
                if r_b0 is not None:
                    blocked_l3_rows.add(r_b0)
        return obs

    def _best_candidate() -> Tuple[str, RichPromptResidualObs]:
        bp = max(
            eval_pool.keys(),
            key=lambda p: _dual_selection_key(eval_pool[p][0], has_nl, eval_pool[p][3], eval_pool[p][4]),
        )
        return bp, eval_pool[bp][0]

    # Round 0: K=4 Callosum Mode Rollouts
    k_budget = max(1, min(int(num_candidates_per_round), model.callosum.num_modes))
    r0_cands: List[str] = []
    r0_passes: List[int] = []
    for rank_i, mk in enumerate(ranked_modes0[:k_budget]):
        prog, frames_t, unc_c, gflags = _rollout_dual_trajectory(
            synthesizer=synthesizer,
            goal_h=goal_h,
            h_start=h0,
            st_start=st0,
            resid_step_bias=None,
            resid_frame_single=None,
            mode_k=mk,
            allowed_ops=effective_ops,
            device=device,
            max_beats=max_beats,
            nl_beats_single=nl_beats,
            has_nl_bool=has_nl,
            c_l3_mounted=c_u,
            l3_entries=l3_entries,
        )
        if prog in eval_pool and rank_i > 0:
            prog, frames_t, _, gflags = _rollout_dual_trajectory(
                synthesizer=synthesizer,
                goal_h=goal_h,
                h_start=h0,
                st_start=st0,
                resid_step_bias=None,
                resid_frame_single=None,
                mode_k=mk,
                allowed_ops=effective_ops,
                device=device,
                max_beats=max_beats,
                nl_beats_single=nl_beats,
                has_nl_bool=has_nl,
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

    clean_early_stop = best_o.passed_all_prompt and (
        (not best_o.has_vacuous_branch and not best_o.has_dead_assign)
        or (has_nl and not best_o.has_dead_assign)
    )
    if max_repair_rounds <= 0 or clean_early_stop:
        return RepairSynthesisResult(
            final_source=best_p,
            final_prompt_passed=best_o.prompt_passed_count,
            passed_all_prompt=best_o.passed_all_prompt,
            has_vacuous_branch=best_o.has_vacuous_branch,
            rounds_used=0,
            total_prompt_sandbox_evals=total_evals,
            lb_guard_triggers=guard_trigs,
            lb_total_beats=guard_total,
            stopped_early=clean_early_stop,
            round_traces=tuple(round_traces),
        )

    # Repair Rounds r = 1..max_repair_rounds (STRICTLY `prompt_io` residuals ONLY!)
    rounds_used = 0
    stopped_early = False
    for r_idx in range(1, max_repair_rounds + 1):
        rounds_used = r_idx
        ranked_pool = sorted(
            eval_pool.keys(),
            key=lambda p: _dual_selection_key(eval_pool[p][0], has_nl, eval_pool[p][3], eval_pool[p][4]),
            reverse=True,
        )
        parents = ranked_pool[: min(2, len(ranked_pool))]
        quotas = [k_budget] if len(parents) == 1 else [k_budget - (k_budget // 2), k_budget // 2]

        r_cands: List[str] = []
        r_passes: List[int] = []
        p0_prog = parents[0]
        p0_obs = eval_pool[p0_prog][0]

        for p_prog, quota in zip(parents, quotas):
            p_obs_cur, p_frames, p_resid_f, p_nl_cos, _ = eval_pool[p_prog]
            t0_good = has_l3 and (p_obs_cur.t0_align_bonus >= 0.70 or (has_nl and p_nl_cos >= 0.55))

            h_rep, st_rep, r_bias = model.prefill_dual_modality_context(
                goal_h=goal_h,
                nl_intent_beats=nl_beats,
                has_nl=has_nl,
                io_frame=io_frame,
                has_io=has_io,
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
                h_sem_rep,
                is_repair=True,
                resid_frame_flat=p_resid_f,
                has_l3=has_l3,
                nl_beats_flat=nl_beats,
                has_nl_flat=has_nl_t,
            )
            rep_scores = rep_logits[0].float().cpu().tolist()
            rep_modes = sorted(range(model.callosum.num_modes), key=lambda k: rep_scores[k], reverse=True)

            for q_i in range(quota):
                mk = rep_modes[q_i % len(rep_modes)]
                use_blk = None if t0_good else (blocked_l3_rows if (q_i > 0 or r_idx >= 2) else None)
                cand_p, cand_f, unc_c, gflags = _rollout_dual_trajectory(
                    synthesizer=synthesizer,
                    goal_h=goal_h,
                    h_start=h_rep,
                    st_start=st_rep,
                    resid_step_bias=r_bias,
                    resid_frame_single=p_resid_f,
                    mode_k=mk,
                    allowed_ops=effective_ops,
                    device=device,
                    max_beats=max_beats,
                    nl_beats_single=nl_beats,
                    has_nl_bool=has_nl,
                    c_l3_mounted=c_u,
                    l3_entries=l3_entries,
                    blocked_l3_beat0_rows=use_blk,
                )
                if cand_p in eval_pool:
                    for piv in range(1, 7):
                        if has_l3 and not t0_good and piv <= 3:
                            p_step, p_slot = 0, 2
                            piv_blk = blocked_l3_rows
                        elif has_l3 and (t0_good or piv > 3):
                            p_step = 1
                            p_slot = 2 if (piv % 2 == 1) else (0 if piv == 2 else 3)
                            piv_blk = None
                        else:
                            p_step = unc_c[0] if piv <= 3 else ((unc_c[0] + piv) % max(2, min(4, max_beats - 1)))
                            p_slot = unc_c[1] if piv <= 3 else ((unc_c[1] + piv) % 4)
                            piv_blk = None
                        alt_p, alt_f, _, alt_gf = _rollout_dual_trajectory(
                            synthesizer=synthesizer,
                            goal_h=goal_h,
                            h_start=h_rep,
                            st_start=st_rep,
                            resid_step_bias=r_bias,
                            resid_frame_single=p_resid_f,
                            mode_k=mk,
                            allowed_ops=effective_ops,
                            device=device,
                            max_beats=max_beats,
                            nl_beats_single=nl_beats,
                            has_nl_bool=has_nl,
                            c_l3_mounted=c_u,
                            l3_entries=l3_entries,
                            blocked_l3_beat0_rows=piv_blk,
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
        stop_ok = best_o.passed_all_prompt and (
            (not best_o.has_vacuous_branch and not best_o.has_dead_assign)
            or (has_nl and not best_o.has_dead_assign)
        )
        if stop_ok:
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
