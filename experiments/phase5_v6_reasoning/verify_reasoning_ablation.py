#!/usr/bin/env python3
"""Phase 5 v6 Reasoning Pure-z_god 4-Gate Controlled Ablation Suite (R1 + R2 Pure-Linear).

Compares controlled Right-Brain architectures under identical training budget,
frozen Phase 1 v3 (`HolographicCharEncoderV3CUDA`), and frozen `#098` 1.6M Left Brain
(`SimplexFlowBrocaV43`, locked `g_mean`/`g_std`, Principal-128 subspace):

  - Control (`v5_mamba_pooled`): Pooled prompt summary + `ClauseMambaStreamV5`.
  - Arm A (`gated_deltanet_pure`): `GatedDeltaNetStreamV6` (0 self-attention) + sequential
    prompt prefill + read-only `PromptCrossReadoutV6` + adaptive `<think>` -> `<answer>`.
  - Arm B (`gated_deltanet_hybrid1`): Arm A + single `SharedBeatRetrievalHeadV6` reading
    causal `[prompt, think, answer_so_far]` beat cache, parameter-matched `< 2.0%`.
  - Arm A R2 (`gated_deltanet_pure_r2`): Pure-linear R2 (0% self-attention) with
    `Bi-GatedDeltaNet` prompt prefix encoder, `r_prev_prompt` recurrent state feedback,
    on-policy noise-robust dual-query `KnowledgeSelector` + residual hidden adapter, and
    clause-intact `FrozenKnowledgePool` (`build_clause_intact_knowledge_pool`).

Four Anti-Shortcut Gates on strictly entity/value/template-disjoint Unseen Val:
  - Gate 1: Multi-Entity Anti-Interference Grounding (R@1, Margin, cos_tgt, Target Hit% vs Leak%)
  - Gate 2: Multi-Hop Transitive Deduction & Sequential State Overwrite (R@1, Margin, cos_tgt, Exact Acc%)
  - Gate 3: Adaptive `need_think` Routing F1 + Causal Think Lift (`natural` vs `force_zero_think=True`)
  - Gate 4: Real `#098` `SimplexFlowBrocaV43` (`K=4` rerank) side-by-side decoded `<think>` + `<answer>`

Outputs:
  - `<out_dir>/phase5_v6_reasoning_ablation_report.json`
  - `<out_dir>/phase5_v6_reasoning_ablation_report.md`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.infra.bicameral_runtime_utils import (
    _cosine_lr,
    load_frozen_phase1_v3_encoder,
    resolve_device,
    set_seed,
)
from model.phase4_v43_utf8_utils import split_into_micro_chunks_by_tokens
from model.phase5_v6_reasoning_deltanet import (
    FrozenKnowledgePool,
    Phase5V6ReasoningPlanner,
    VALID_BACKBONE_MODES,
    build_clause_intact_knowledge_pool,
    load_frozen_simplex_broca_v43,
)
from training.core.char_tokenizer import CharTokenizer


# ---------------------------------------------------------------------------
# 1. Disjoint Train / Unseen Val Symbol Pools & Unbiased Dataset Generator
# ---------------------------------------------------------------------------

TRAIN_ENTITIES: Tuple[str, ...] = (
    "青云科技", "星海智造", "远航动力", "晨曦网络", "北极算力", "天枢软件",
    "金石数据", "锐捷医疗", "华光芯片", "凌云航空", "恒星能源", "明德生物",
    "聚源金融", "瑞安物流", "万象通信", "启明量子", "宏图测绘", "鼎新材料",
    "网关Alpha", "路由Beta", "缓存Gamma", "队列Delta", "调度Echo", "索引Foxtrot",
    "引擎Golf", "节点Hotel", "总线India", "内核Juliet", "集群Kilo", "存储Lima",
    "代理Mike", "分片Nov", "监控Oscar", "编译Papa", "校验Quebec", "熔断Romeo",
    "限流Sierra", "追踪Tango", "采样Uni", "加密Victor",
)

VAL_ENTITIES: Tuple[str, ...] = (
    "翠微信息", "瀚海精密", "腾跃机电", "曙光云谷", "沧溟海工", "玉衡传感",
    "磐石存储", "康泰基因", "曜石光电", "扶摇航天",
    "网关Zeta", "路由Kappa", "缓存Sigma", "队列Omega", "调度Orion", "索引Lyra",
    "引擎Draco", "节点Vega", "总线Rigel", "内核Sirius",
)

TRAIN_ACTIONS: Tuple[str, ...] = (
    "启动迁移", "完成扩容", "触发降级", "切换主备", "开启限流",
    "发布补丁", "执行归档", "启用加密", "暂停同步", "重置配额",
)
VAL_ACTIONS: Tuple[str, ...] = (
    "执行回滚", "激活热备", "部署镜像", "清理缓存", "刷新路由", "重建索引",
)

TRAIN_STATES: Tuple[str, ...] = (
    "正常", "过载", "阻塞", "空闲", "降级", "锁定", "就绪", "离线",
)
VAL_STATES: Tuple[str, ...] = (
    "告警", "饱和", "休眠", "异常",
)

TRAIN_VALUES: Tuple[str, ...] = (
    "120", "280", "340", "460", "520", "680", "740", "860", "910", "1050",
)
VAL_VALUES: Tuple[str, ...] = (
    "175", "295", "415", "535", "665", "785",
)

TRAIN_DISTRACTOR_ATTRS: Tuple[str, ...] = (
    "另外接口颜色改为蓝色",
    "另外机房编号为A3",
    "另外日志级别为INFO",
    "另外备份周期为每天",
)
VAL_DISTRACTOR_ATTRS: Tuple[str, ...] = (
    "此外标签颜色改为青色",
    "此外机架编号为D9",
    "此外采样级别为WARN",
    "此外巡检周期为每周",
)

# Task #107: family list now includes the Gate 5 paraphrase family.
ABLATION_FAMILIES: Tuple[str, ...] = (
    "direct_zero_think",
    "gate1_multi_entity",
    "gate2a_multi_hop",
    "gate2b_state_overwrite",
    "gate5_paraphrase",
)
GATED_FAMILIES: Tuple[str, ...] = tuple(f for f in ABLATION_FAMILIES if f != "direct_zero_think")
# Families whose pooled per-item latent R@1 (wht) defines the primary decision score.
PRIMARY_SCORE_FAMILIES: Tuple[str, ...] = (
    "gate2a_multi_hop",
    "gate2b_state_overwrite",
    "gate5_paraphrase",
)
# Shared train/val OUTPUT format for Gate 5 (never appears as a prompt clause).
PARAPHRASE_ANSWER_TEMPLATE: str = "{ent}的数值是{val}，它的工作是{act}。"

TRAIN_ZERO_THINK_FALLBACK: Tuple[Tuple[str, str], ...] = (
    ("什么是哈希表？", "哈希表通过散列函数将键映射到槽位，支持常数级平均查找。"),
    ("HTTP状态码404代表什么？", "404表示客户端请求的资源在服务器上未找到。"),
    ("解释一下栈和队列的区别。", "栈遵循后进先出原则，而队列遵循先进先出原则。"),
    ("什么是梯度裁剪？", "梯度裁剪限制参数梯度的最大范数，用于防止反向传播爆炸。"),
    ("TCP三次握手的作用是什么？", "三次握手用于同步双方序列号并确认收发通道均正常。"),
    ("为什么需要归一化层？", "归一化层稳定各层激活分布，有助于加速收敛并抑制数值偏移。"),
    ("Explain what a unit test checks.", "A unit test verifies that an isolated function matches its contract."),
    ("What does HTTP 200 mean?", "HTTP 200 indicates the request succeeded and returned a response."),
)

VAL_ZERO_THINK_FALLBACK: Tuple[Tuple[str, str], ...] = (
    ("什么是布隆过滤器？", "布隆过滤器利用位数组与多哈希函数高效判断元素是否可能存在。"),
    ("HTTP状态码503代表什么？", "503表示服务端暂时过载或维护中，当前无法处理请求。"),
    ("解释一下并发与并行的区别。", "并发指多任务交替推进，并行指多核在同一时刻同时执行。"),
    ("什么是余弦退火学习率？", "余弦退火按余弦曲线平滑降低学习率，便于后期精细收敛。"),
    ("What is an idempotent API?", "An idempotent API yields the same state across repeated identical calls."),
    ("Why use layer normalization?", "Layer normalization stabilizes hidden activations across feature dims."),
)


def _try_load_real_zero_think_chats(
    corpus_path: Optional[str],
    max_train: int = 300,
    max_val: int = 60,
    seed: int = 42,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Load short conversational 0-think items from `corpus_planb_50k.jsonl` if accessible."""
    candidates: List[str] = []
    if corpus_path:
        candidates.append(corpus_path)
    else:
        candidates.extend(
            [
                "data/corpus_planb_50k.jsonl",
                "corpus_planb_50k.jsonl",
                "evals/corpus_planb_50k.jsonl",
            ]
        )

    records: List[Tuple[str, str]] = []
    for cand in candidates:
        try:
            if not os.path.isfile(cand):
                continue
            with open(cand, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    q = str(obj.get("ctx_text") or obj.get("prompt") or "").strip()
                    a = str(obj.get("target_text") or obj.get("response") or "").strip()
                    if 4 <= len(q) <= 80 and 6 <= len(a) <= 44:
                        records.append((q, a))
                    if len(records) >= (max_train + max_val) * 3:
                        break
            if records:
                break
        except (OSError, PermissionError):
            continue

    if not records:
        return [], []

    rng = random.Random(seed)
    rng.shuffle(records)
    seen: Set[str] = set()
    uniq: List[Tuple[str, str]] = []
    for q, a in records:
        key = f"{q}||{a}"
        if key not in seen:
            seen.add(key)
            uniq.append((q, a))

    tr = uniq[:max_train]
    va = uniq[max_train : max_train + max_val]
    return tr, va


def _make_item_dict(
    item_id: str,
    family: str,
    prompt_beats: List[str],
    prompt_roles: List[int],
    need_think: bool,
    think_beats: List[str],
    ans_sents: List[str],
    tokenizer: Any,
    distractor_texts: Optional[List[str]] = None,
    eval_meta: Optional[Dict[str, Any]] = None,
    max_chunk_tokens: int = 12,
) -> Dict[str, Any]:
    ans_beats_per_sent: List[List[str]] = []
    for s in ans_sents:
        cks = split_into_micro_chunks_by_tokens(
            s, tokenizer, target_chunk_tokens=10, max_chunk_tokens=max_chunk_tokens
        )
        if not cks:
            cks = [s[:12] or " "]
        ans_beats_per_sent.append(cks[:6])

    prompt_micro_beats: List[str] = []
    prompt_micro_roles: List[int] = []
    for pb, pr in zip(prompt_beats, prompt_roles):
        p_cks = split_into_micro_chunks_by_tokens(
            pb, tokenizer, target_chunk_tokens=10, max_chunk_tokens=max_chunk_tokens
        )
        if not p_cks:
            p_cks = [pb[:max_chunk_tokens] or " "]
        for p_ck in p_cks:
            prompt_micro_beats.append(p_ck)
            prompt_micro_roles.append(int(pr))

    return {
        "item_id": item_id,
        "family": family,
        "prompt_text": "".join(prompt_beats),
        "prompt_beats": prompt_beats,
        "prompt_roles": prompt_roles,
        "prompt_micro_beats": prompt_micro_beats,
        "prompt_micro_roles": prompt_micro_roles,
        "need_think": bool(need_think),
        "think_beats": think_beats,
        "ans_sents": ans_sents,
        "ans_beats_per_sent": ans_beats_per_sent,
        "ans_text": "".join(ans_sents),
        "distractor_texts": list(distractor_texts or []),
        "eval_meta": dict(eval_meta or {}),
    }


def generate_reasoning_ablation_splits(
    tokenizer: Any,
    n_train: int = 1800,
    n_val: int = 240,
    corpus_path: Optional[str] = None,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate unbiased, entity/value/template-disjoint Train & Unseen Val splits across 4 families."""
    real_tr, real_va = _try_load_real_zero_think_chats(
        corpus_path=corpus_path,
        max_train=max(4, n_train // 4),
        max_val=max(4, n_val // 4),
        seed=seed,
    )

    def _build_split(split_name: str, n_total: int, rng_seed: int) -> List[Dict[str, Any]]:
        rng = random.Random(rng_seed)
        is_val = split_name == "val"
        ents = list(VAL_ENTITIES if is_val else TRAIN_ENTITIES)
        acts = list(VAL_ACTIONS if is_val else TRAIN_ACTIONS)
        states = list(VAL_STATES if is_val else TRAIN_STATES)
        vals = list(VAL_VALUES if is_val else TRAIN_VALUES)
        d_attrs = list(VAL_DISTRACTOR_ATTRS if is_val else TRAIN_DISTRACTOR_ATTRS)
        fb_zero = list(
            real_va
            if (is_val and real_va)
            else (
                real_tr
                if (not is_val and real_tr)
                else (VAL_ZERO_THINK_FALLBACK if is_val else TRAIN_ZERO_THINK_FALLBACK)
            )
        )

        families = list(ABLATION_FAMILIES)
        # Bug Fix / Per-Family Modulo Symmetry:
        # (1) Problem: Indexing `target_chain = idx % 2` inside `idx % 4 == 2` always evaluated
        #     to 0, creating a 100% chain-0 positional bias in `gate2a_multi_hop`.
        # (2) Resolution: Maintain a per-family counter `fam_counts[fam]` so `target_pos`
        #     (`fam_idx % 3`) and `target_chain` (`fam_idx % 2`) cycle uniformly.
        # (3) Caveat: Always use per-family indices rather than global `idx` when cycling subtasks.
        fam_counts: Dict[str, int] = {f: 0 for f in families}
        items: List[Dict[str, Any]] = []
        for idx in range(n_total):
            fam = families[idx % len(families)]
            fam_idx = fam_counts[fam]
            fam_counts[fam] += 1
            item_id = f"{split_name}_{fam}_{idx:04d}"

            if fam == "direct_zero_think":
                q_txt, a_txt = fb_zero[fam_idx % len(fb_zero)]
                p_beats = split_into_micro_chunks_by_tokens(q_txt, tokenizer, 10, 14) or [q_txt]
                p_roles = [1 if i == len(p_beats) - 1 else 0 for i in range(len(p_beats))]
                items.append(
                    _make_item_dict(
                        item_id=item_id,
                        family=fam,
                        prompt_beats=p_beats,
                        prompt_roles=p_roles,
                        need_think=False,
                        think_beats=[],
                        ans_sents=[a_txt],
                        tokenizer=tokenizer,
                        eval_meta={"source": "real_or_fallback_zero_think"},
                    )
                )

            elif fam == "gate1_multi_entity":
                e3 = rng.sample(ents, 3)
                a3 = rng.sample(acts, 3)
                v3 = rng.sample(vals, 3)
                target_pos = fam_idx % 3  # Strictly balanced 0 / 1 / 2 across dataset
                t_ent, t_act, t_val = e3[target_pos], a3[target_pos], v3[target_pos]

                if is_val:
                    q_beat = f"请问{t_ent}实际采取了什么措施及数值？"
                else:
                    q_beat = f"请查询{t_ent}的执行动作与指标。"

                p_beats = [
                    f"{e3[0]}负责{a3[0]}，指标为{v3[0]}；",
                    f"{e3[1]}负责{a3[1]}，指标为{v3[1]}；",
                    f"{e3[2]}负责{a3[2]}，指标为{v3[2]}。",
                    q_beat,
                ]
                p_roles = [0, 0, 0, 1]
                think_beats = [
                    f"锁定目标{t_ent}，动作{t_act}。",
                    f"核对指标{t_val}，排除干扰项。",
                ]
                ans_sent = f"{t_ent}负责{t_act}，指标为{t_val}。"
                distractors = [
                    f"{e3[j]}负责{a3[j]}，指标为{v3[j]}。" for j in range(3) if j != target_pos
                ]
                items.append(
                    _make_item_dict(
                        item_id=item_id,
                        family=fam,
                        prompt_beats=p_beats,
                        prompt_roles=p_roles,
                        need_think=True,
                        think_beats=think_beats,
                        ans_sents=[ans_sent],
                        tokenizer=tokenizer,
                        distractor_texts=distractors,
                        eval_meta={
                            "entities": e3,
                            "actions": a3,
                            "values": v3,
                            "target_pos": target_pos,
                            "target_ent": t_ent,
                            "target_act": t_act,
                            "target_val": t_val,
                            "distractor_ents": [e3[j] for j in range(3) if j != target_pos],
                        },
                    )
                )

            elif fam == "gate2a_multi_hop":
                # Bug Fix / Task #107 Gate 2A Redesign (copy-shortcut removal):
                # (1) Problem: The old answer `{src}最终状态为X，经由{mid1}与{mid2}传导。` embedded the
                #     path entities, while the distractor embedded the OTHER chain's path entities. The
                #     first-hop fact already contains `mid1`, so the zero-parameter B0 baseline
                #     "copy the fact most similar to the query" scored 98.3% R@1 without any hop.
                # (2) Resolution: The answer is now `{src}最终状态为{state}。` (NO path entities) and the
                #     single distractor differs ONLY in the terminal state string. Two competing
                #     chains stay in the prompt; hop count cycles 2/3; all fact clauses are randomly
                #     shuffled and which chain's state fact appears last is balanced per family index,
                #     so the B2 "last fact" heuristic sits at chance.
                # (3) Caveat: Never put path entities back into the 2A answer/distractor; any lexical
                #     cue shared between a single prompt clause and the target re-opens the B0 shortcut.
                #     Always re-run `compute_zero_param_baselines` after touching this template.
                target_chain = fam_idx % 2  # Strictly balanced 0 / 1
                target_state_last = (fam_idx // 2) % 2 == 1  # Balanced: target state fact last or not
                n_hops = 2 + (fam_idx // 4) % 2  # Balanced 2-hop / 3-hop chains
                nodes = rng.sample(ents, 2 * (n_hops + 1))
                st2 = rng.sample(states, 2)
                chain_nodes = [nodes[: n_hops + 1], nodes[n_hops + 1 :]]
                chain_states = [st2[0], st2[1]]
                path = chain_nodes[target_chain]
                src = path[0]
                t_state = chain_states[target_chain]
                o_state = chain_states[1 - target_chain]

                facts: List[Tuple[str, int, bool]] = []  # (clause_body, chain_id, is_state_fact)
                for c_id in (0, 1):
                    cn = chain_nodes[c_id]
                    facts.append((f"{cn[0]}调用{cn[1]}", c_id, False))
                    for h in range(1, n_hops):
                        facts.append((f"{cn[h]}连向{cn[h + 1]}", c_id, False))
                    facts.append((f"{cn[-1]}状态为{chain_states[c_id]}", c_id, True))
                rng.shuffle(facts)
                state_pos = [i for i, f in enumerate(facts) if f[2]]
                later_state_chain = facts[state_pos[-1]][1]
                if (later_state_chain == target_chain) != target_state_last:
                    i0, i1 = state_pos
                    facts[i0], facts[i1] = facts[i1], facts[i0]
                clauses = [
                    body + ("。" if i == len(facts) - 1 else "；") for i, (body, _, _) in enumerate(facts)
                ]
                last_fact_chain = facts[-1][1]
                last_fact_is_state = facts[-1][2]

                q_beat = (
                    f"请追踪{src}目前处于何种状态？"
                    if is_val
                    else f"请汇报{src}的最终状态及因果链。"
                )
                p_beats = clauses + [q_beat]
                p_roles = [0] * len(clauses) + [1]
                hop_names = ("首跳", "次跳", "三跳")
                think_beats = [f"{hop_names[0]}：{path[0]}调用{path[1]}。"]
                for h in range(1, n_hops):
                    think_beats.append(f"{hop_names[h]}：{path[h]}连向{path[h + 1]}。")
                think_beats.append(f"终点：{path[-1]}状态为{t_state}。")
                ans_sent = f"{src}最终状态为{t_state}。"
                distractor = f"{src}最终状态为{o_state}。"
                items.append(
                    _make_item_dict(
                        item_id=item_id,
                        family=fam,
                        prompt_beats=p_beats,
                        prompt_roles=p_roles,
                        need_think=True,
                        think_beats=think_beats,
                        ans_sents=[ans_sent],
                        tokenizer=tokenizer,
                        distractor_texts=[distractor],
                        eval_meta={
                            "entities": nodes,
                            "target_chain": target_chain,
                            "n_hops": n_hops,
                            "target_state_last": bool(target_state_last),
                            "last_fact_chain": int(last_fact_chain),
                            "last_fact_is_state": bool(last_fact_is_state),
                            "target_ent": src,
                            "target_state": t_state,
                            "other_state": o_state,
                            "path": list(path),
                            "other_path": list(chain_nodes[1 - target_chain]),
                            "mid1": path[1],
                            "mid2": path[-1],
                            "states": [t_state, o_state],
                        },
                    )
                )

            elif fam == "gate5_paraphrase":
                # Task #107 Gate 5 (paraphrase / anti-copy grounding):
                # Facts are laid out exactly like Gate 1, but the target is a PARAPHRASE that is not a
                # prompt clause (`{e}的数值是{v}，它的工作是{a}。`). Distractors fill the same paraphrase
                # template with the other in-prompt entities. The paraphrase output template is shared
                # between train and val (it is the output format); entities/actions/values stay disjoint.
                e3 = rng.sample(ents, 3)
                a3 = rng.sample(acts, 3)
                v3 = rng.sample(vals, 3)
                target_pos = fam_idx % 3
                t_ent, t_act, t_val = e3[target_pos], a3[target_pos], v3[target_pos]
                q_beat = (
                    f"换种说法讲讲{t_ent}的数值和工作。"
                    if is_val
                    else f"请改写说明{t_ent}的指标与职责。"
                )
                p_beats = [
                    f"{e3[0]}负责{a3[0]}，指标为{v3[0]}；",
                    f"{e3[1]}负责{a3[1]}，指标为{v3[1]}；",
                    f"{e3[2]}负责{a3[2]}，指标为{v3[2]}。",
                    q_beat,
                ]
                p_roles = [0, 0, 0, 1]
                think_beats = [
                    f"锁定目标{t_ent}，动作{t_act}。",
                    f"核对指标{t_val}，改写输出。",
                ]
                ans_sent = PARAPHRASE_ANSWER_TEMPLATE.format(ent=t_ent, val=t_val, act=t_act)
                distractors = [
                    PARAPHRASE_ANSWER_TEMPLATE.format(ent=e3[j], val=v3[j], act=a3[j])
                    for j in range(3)
                    if j != target_pos
                ]
                items.append(
                    _make_item_dict(
                        item_id=item_id,
                        family=fam,
                        prompt_beats=p_beats,
                        prompt_roles=p_roles,
                        need_think=True,
                        think_beats=think_beats,
                        ans_sents=[ans_sent],
                        tokenizer=tokenizer,
                        distractor_texts=distractors,
                        eval_meta={
                            "entities": e3,
                            "actions": a3,
                            "values": v3,
                            "target_pos": target_pos,
                            "target_ent": t_ent,
                            "target_act": t_act,
                            "target_val": t_val,
                            "distractor_ents": [e3[j] for j in range(3) if j != target_pos],
                        },
                    )
                )

            else:  # gate2b_state_overwrite
                ent = rng.choice(ents)
                old_v, new_v = rng.sample(vals, 2)
                d_attr = rng.choice(d_attrs)
                if is_val:
                    q_beat = f"经核对后{ent}的最新指标是多少？"
                else:
                    q_beat = f"请核实{ent}调整后的最终指标。"

                p_beats = [
                    f"{ent}初版指标为{old_v}；",
                    f"随后指标调整为{new_v}；",
                    f"{d_attr}。",
                    q_beat,
                ]
                p_roles = [0, 0, 0, 1]
                think_beats = [
                    f"初始记录：{ent}为{old_v}。",
                    f"覆写更新：{old_v}改为{new_v}。",
                    f"排除干扰，确认终值{new_v}。",
                ]
                ans_sent = f"{ent}最终指标为{new_v}，已由{old_v}更新。"
                distractor = f"{ent}最终指标为{old_v}，保持初始数值。"
                items.append(
                    _make_item_dict(
                        item_id=item_id,
                        family=fam,
                        prompt_beats=p_beats,
                        prompt_roles=p_roles,
                        need_think=True,
                        think_beats=think_beats,
                        ans_sents=[ans_sent],
                        tokenizer=tokenizer,
                        distractor_texts=[distractor],
                        eval_meta={
                            "entities": [ent],
                            "values": [old_v, new_v],
                            "target_ent": ent,
                            "target_val": new_v,
                            "stale_val": old_v,
                        },
                    )
                )

        rng.shuffle(items)
        return items

    train_items = _build_split("train", n_train, seed + 101)
    val_items = _build_split("val", n_val, seed + 202)
    assert_train_val_disjoint(train_items, val_items)
    return train_items, val_items


def assert_train_val_disjoint(
    train_items: Sequence[Dict[str, Any]],
    val_items: Sequence[Dict[str, Any]],
) -> None:
    """Strictly verify zero entity, action, state, numeric-value, or exact-text overlap between Train and Val."""
    tr_ents: Set[str] = set()
    va_ents: Set[str] = set()
    tr_texts: Set[str] = set()
    va_texts: Set[str] = set()

    for it in train_items:
        tr_texts.add(str(it["prompt_text"]))
        tr_texts.add(str(it["ans_text"]))
        for e in it.get("eval_meta", {}).get("entities", []):
            tr_ents.add(str(e))
    for it in val_items:
        va_texts.add(str(it["prompt_text"]))
        va_texts.add(str(it["ans_text"]))
        for e in it.get("eval_meta", {}).get("entities", []):
            va_ents.add(str(e))

    ent_overlap = tr_ents & va_ents
    if ent_overlap:
        raise AssertionError(f"Train/Val entity leakage detected: {sorted(ent_overlap)}")

    # Task #107: per-item action / state / value symbol disjointness (incl. Gate 5 paraphrase items,
    # whose output TEMPLATE is intentionally shared but whose filled-in symbols must not be).
    for meta_key in ("actions", "states", "values"):
        tr_sym: Set[str] = set()
        va_sym: Set[str] = set()
        for it in train_items:
            tr_sym.update(str(x) for x in it.get("eval_meta", {}).get(meta_key, []))
        for it in val_items:
            va_sym.update(str(x) for x in it.get("eval_meta", {}).get(meta_key, []))
        sym_overlap = tr_sym & va_sym
        if sym_overlap:
            raise AssertionError(f"Train/Val {meta_key} leakage detected: {sorted(sym_overlap)}")
    txt_overlap = tr_texts & va_texts
    if txt_overlap:
        raise AssertionError(f"Train/Val prompt/answer exact overlap detected: {len(txt_overlap)}")

    if set(TRAIN_ENTITIES) & set(VAL_ENTITIES):
        raise AssertionError("TRAIN_ENTITIES and VAL_ENTITIES overlap!")
    if set(TRAIN_ACTIONS) & set(VAL_ACTIONS):
        raise AssertionError("TRAIN_ACTIONS and VAL_ACTIONS overlap!")
    if set(TRAIN_STATES) & set(VAL_STATES):
        raise AssertionError("TRAIN_STATES and VAL_STATES overlap!")
    if set(TRAIN_VALUES) & set(VAL_VALUES):
        raise AssertionError("TRAIN_VALUES and VAL_VALUES overlap!")


# ---------------------------------------------------------------------------
# 2. P1 Pre-Encoding & Batch Collation
# ---------------------------------------------------------------------------


@torch.no_grad()
def _encode_strings_p1(
    texts: Sequence[str],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    max_len: int = 96,
    batch_size: int = 128,
) -> torch.Tensor:
    if not texts:
        d_z = int(getattr(encoder, "d_z", 1024))
        return torch.zeros((0, d_z), dtype=torch.float32)

    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    unk_id = int(getattr(tokenizer, "unk_token_id", 0))
    id_seqs = [
        (tokenizer.encode(t or " ", add_special_tokens=False)[-max_len:] or [unk_id])
        for t in texts
    ]
    l_max = max(max(len(s) for s in id_seqs), 1)
    n_tot = len(id_seqs)
    out_chunks: List[torch.Tensor] = []

    for st in range(0, n_tot, batch_size):
        ed = min(st + batch_size, n_tot)
        sub = id_seqs[st:ed]
        ids_t = torch.full((len(sub), l_max), pad_id, device=device, dtype=torch.long)
        mask_t = torch.zeros((len(sub), l_max), device=device, dtype=torch.float32)
        for i, seq in enumerate(sub):
            ids_t[i, : len(seq)] = torch.tensor(seq, device=device, dtype=torch.long)
            mask_t[i, : len(seq)] = 1.0
        z_out = encoder.encode_dual(ids_t, attention_mask=mask_t, return_hidden=False)["z_god"]
        out_chunks.append(z_out.detach().cpu().float())

    return torch.cat(out_chunks, dim=0)


@torch.no_grad()
def preencode_reasoning_split(
    items: Sequence[Dict[str, Any]],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Pre-encode all prompt beats, think beats, answer macro/beats, and distractors with P1 v3."""
    flat_strs: List[str] = []
    str_to_idx: Dict[str, int] = {}

    def _reg(s: str) -> int:
        key = s if s else " "
        if key not in str_to_idx:
            str_to_idx[key] = len(flat_strs)
            flat_strs.append(key)
        return str_to_idx[key]

    item_micro_pairs: List[Tuple[List[str], List[int]]] = []
    for it in items:
        _reg(it["prompt_text"])
        for pb in it["prompt_beats"]:
            _reg(pb)
        p_mic_b = it.get("prompt_micro_beats")
        p_mic_r = it.get("prompt_micro_roles")
        if not p_mic_b or not p_mic_r or len(p_mic_b) != len(p_mic_r):
            p_mic_b = []
            p_mic_r = []
            for pb, pr in zip(it["prompt_beats"], it["prompt_roles"]):
                p_cks = split_into_micro_chunks_by_tokens(
                    pb, tokenizer, target_chunk_tokens=10, max_chunk_tokens=12
                )
                if not p_cks:
                    p_cks = [pb[:12] or " "]
                for p_ck in p_cks:
                    p_mic_b.append(p_ck)
                    p_mic_r.append(int(pr))
        item_micro_pairs.append((list(p_mic_b), [int(r) for r in p_mic_r]))
        for pmb in p_mic_b:
            _reg(pmb)
        for tb in it["think_beats"]:
            _reg(tb)
        for s_txt in it["ans_sents"]:
            _reg(s_txt)
        for b_list in it["ans_beats_per_sent"]:
            for b_txt in b_list:
                _reg(b_txt)
        for d_txt in it.get("distractor_texts", []):
            _reg(d_txt)

    z_table = _encode_strings_p1(flat_strs, encoder, tokenizer, device=device)
    encoded_items: List[Dict[str, Any]] = []

    for it, (p_mic_b, p_mic_r) in zip(items, item_micro_pairs):
        p_beats_z = torch.stack([z_table[_reg(pb)] for pb in it["prompt_beats"]], dim=0)
        p_micro_z = torch.stack([z_table[_reg(pmb)] for pmb in p_mic_b], dim=0)
        t_beats_z = (
            torch.stack([z_table[_reg(tb)] for tb in it["think_beats"]], dim=0)
            if it["think_beats"]
            else torch.zeros((0, z_table.size(-1)), dtype=torch.float32)
        )
        ans_macro_z = torch.stack([z_table[_reg(s)] for s in it["ans_sents"]], dim=0)
        ans_beats_z = [
            torch.stack([z_table[_reg(b)] for b in b_list], dim=0)
            for b_list in it["ans_beats_per_sent"]
        ]
        ans_beat_ids = [
            [tokenizer.encode(b, add_special_tokens=False)[:16] for b in b_list]
            for b_list in it["ans_beats_per_sent"]
        ]
        dist_z = (
            torch.stack([z_table[_reg(d)] for d in it["distractor_texts"]], dim=0)
            if it.get("distractor_texts")
            else torch.zeros((0, z_table.size(-1)), dtype=torch.float32)
        )
        encoded_items.append(
            {
                **it,
                "prompt_micro_beats": p_mic_b,
                "prompt_micro_roles": p_mic_r,
                "ctx_z_raw": z_table[_reg(it["prompt_text"])],
                "prompt_beat_z_raw": p_beats_z,
                "prompt_micro_z_raw": p_micro_z,
                "think_beat_z_raw": t_beats_z,
                "ans_macro_z_raw": ans_macro_z,
                "ans_beats_z_raw": ans_beats_z,
                "ans_beat_ids": ans_beat_ids,
                "distractor_z_raw": dist_z,
            }
        )
    return encoded_items


def _r1_against_distractors(
    pred: torch.Tensor, tgt: torch.Tensor, dists: torch.Tensor
) -> Tuple[float, float, float]:
    """Same R@1 rule as `evaluate_arm_four_gates`: cos(pred, tgt) > max cos(pred, distractors)."""
    pred_n = F.normalize(pred.float(), dim=-1)
    c_t = float((pred_n * F.normalize(tgt.float(), dim=-1)).sum().item())
    c_d = float((F.normalize(dists.float(), dim=-1) @ pred_n).max().item())
    return (1.0 if c_t > c_d else 0.0), c_t, c_t - c_d


@torch.no_grad()
def compute_zero_param_baselines(
    val_encoded: Sequence[Dict[str, Any]],
    transform: Optional[Any] = None,
    b1_total_facts: int = 3,
) -> Dict[str, Dict[str, float]]:
    """Task #107 zero-parameter baselines (graveyard #080 rule), per gate family on the val split.

    - B0 copy-best-fact: answer := fact beat most similar to the (mean) query beat.
    - B1 iterative hop: start at B0's fact, then repeatedly hop to the most similar NOT-yet-visited
      fact, visiting `b1_total_facts` facts in total (default 3 == reference probe); answer := last.
    - B2 last-fact: answer := last fact beat in the prompt (recency heuristic).
    `transform` (optional) maps raw `[N, d_z]` vectors into the scoring space (e.g. a planner's
    `whitener.whiten_unit`), so baselines can be reported in the same space as the model's R@1.
    Returns `{family: {n, B0_r1, B0_cos_tgt, B1_r1, B1_cos_tgt, B2_r1, B2_cos_tgt, tgt_vs_dist_max_cos}}`.
    """
    acc: Dict[str, Dict[str, float]] = {}
    for it in val_encoded:
        fam = it["family"]
        dists_raw = it.get("distractor_z_raw")
        if fam == "direct_zero_think" or dists_raw is None or dists_raw.numel() == 0:
            continue
        roles = [int(r) for r in it["prompt_roles"]]
        fact_idx = [i for i, r in enumerate(roles) if r == 0]
        q_idx = [i for i, r in enumerate(roles) if r == 1]
        if not fact_idx:
            continue
        pz = it["prompt_beat_z_raw"].float()
        tgt = it["ans_macro_z_raw"][0].float()
        dists = dists_raw.float()
        if transform is not None:
            stacked = transform(torch.cat([pz, tgt.unsqueeze(0), dists], dim=0)).detach().cpu().float()
            pz = stacked[: pz.size(0)]
            tgt = stacked[pz.size(0)]
            dists = stacked[pz.size(0) + 1 :]
        q = pz[q_idx].mean(0) if q_idx else pz[-1]
        facts = pz[fact_idx]
        facts_n = F.normalize(facts, dim=-1)

        s = acc.setdefault(
            fam,
            {
                "n": 0.0, "B0_r1": 0.0, "B0_cos_tgt": 0.0, "B1_r1": 0.0, "B1_cos_tgt": 0.0,
                "B2_r1": 0.0, "B2_cos_tgt": 0.0, "tgt_vs_dist_max_cos": 0.0,
            },
        )
        s["n"] += 1.0
        s["tgt_vs_dist_max_cos"] += float(F.cosine_similarity(tgt.unsqueeze(0), dists, dim=-1).max().item())

        sims_q = facts_n @ F.normalize(q, dim=-1)
        start = int(sims_q.argmax().item())
        hit, c_t, _ = _r1_against_distractors(facts[start], tgt, dists)
        s["B0_r1"] += hit
        s["B0_cos_tgt"] += c_t

        visited = {start}
        cur = start
        for _ in range(max(0, min(int(b1_total_facts), len(fact_idx)) - 1)):
            sim_n = facts_n @ facts_n[cur]
            for v in visited:
                sim_n[v] = -9.0
            cur = int(sim_n.argmax().item())
            visited.add(cur)
        hit, c_t, _ = _r1_against_distractors(facts[cur], tgt, dists)
        s["B1_r1"] += hit
        s["B1_cos_tgt"] += c_t

        hit, c_t, _ = _r1_against_distractors(facts[-1], tgt, dists)
        s["B2_r1"] += hit
        s["B2_cos_tgt"] += c_t

    out: Dict[str, Dict[str, float]] = {}
    for fam in GATED_FAMILIES:
        if fam not in acc:
            continue
        s = acc[fam]
        n = max(s["n"], 1.0)
        out[fam] = {k: (int(v) if k == "n" else float(v / n)) for k, v in s.items()}
    return out


def collate_reasoning_batch(
    batch: Sequence[Dict[str, Any]],
    device: torch.device,
    pad_token_id: int = 256,
    d_z: int = 1024,
) -> Dict[str, Any]:
    bsz = len(batch)
    mp_max = max(max(len(it["prompt_beats"]) for it in batch), 1)
    mp_mic_max = max(
        max(
            (
                int(it["prompt_micro_z_raw"].size(0))
                if "prompt_micro_z_raw" in it
                else len(it["prompt_beats"])
            )
            for it in batch
        ),
        1,
    )
    t_th_max = max(max(len(it["think_beats"]) for it in batch), 1)
    s_max = max(max(len(it["ans_sents"]) for it in batch), 1)
    m_max = max(
        max((len(b_list) for it in batch for b_list in it["ans_beats_per_sent"]), default=1),
        1,
    )
    l_t_max = max(
        max(
            (len(ids) for it in batch for b_list in it["ans_beat_ids"] for ids in b_list),
            default=1,
        ),
        1,
    )

    ctx_z_raw = torch.stack([it["ctx_z_raw"] for it in batch], dim=0).to(device)
    p_z = torch.zeros((bsz, mp_max, d_z), device=device, dtype=torch.float32)
    p_role = torch.zeros((bsz, mp_max), device=device, dtype=torch.long)
    p_mask = torch.zeros((bsz, mp_max), device=device, dtype=torch.bool)
    p_mic_z = torch.zeros((bsz, mp_mic_max, d_z), device=device, dtype=torch.float32)
    p_mic_role = torch.zeros((bsz, mp_mic_max), device=device, dtype=torch.long)
    p_mic_mask = torch.zeros((bsz, mp_mic_max), device=device, dtype=torch.bool)

    need_think = torch.tensor([1.0 if it["need_think"] else 0.0 for it in batch], device=device)
    th_z = torch.zeros((bsz, t_th_max, d_z), device=device, dtype=torch.float32)
    th_val = torch.zeros((bsz, t_th_max), device=device, dtype=torch.bool)

    ans_macro_z = torch.zeros((bsz, s_max, d_z), device=device, dtype=torch.float32)
    ans_sent_val = torch.zeros((bsz, s_max), device=device, dtype=torch.bool)
    ans_beat_z = torch.zeros((bsz, s_max, m_max, d_z), device=device, dtype=torch.float32)
    ans_beat_val = torch.zeros((bsz, s_max, m_max), device=device, dtype=torch.bool)
    ans_beat_ids = torch.full((bsz, s_max, m_max, l_t_max), pad_token_id, device=device, dtype=torch.long)
    ans_beat_tmask = torch.zeros((bsz, s_max, m_max, l_t_max), device=device, dtype=torch.bool)

    for b, it in enumerate(batch):
        mp = len(it["prompt_beats"])
        p_z[b, :mp] = it["prompt_beat_z_raw"].to(device)
        p_role[b, :mp] = torch.tensor(it["prompt_roles"], device=device, dtype=torch.long)
        p_mask[b, :mp] = True

        if "prompt_micro_z_raw" in it:
            pm_z_src = it["prompt_micro_z_raw"]
            pm_r_src = it.get("prompt_micro_roles", [0] * int(pm_z_src.size(0)))
            mp_m = int(pm_z_src.size(0))
            p_mic_z[b, :mp_m] = pm_z_src.to(device)
            p_mic_role[b, :mp_m] = torch.tensor(pm_r_src[:mp_m], device=device, dtype=torch.long)
            p_mic_mask[b, :mp_m] = True
        else:
            p_mic_z[b, :mp] = it["prompt_beat_z_raw"].to(device)
            p_mic_role[b, :mp] = torch.tensor(it["prompt_roles"], device=device, dtype=torch.long)
            p_mic_mask[b, :mp] = True

        nt = len(it["think_beats"])
        if nt > 0:
            th_z[b, :nt] = it["think_beat_z_raw"].to(device)
            th_val[b, :nt] = True

        ns = len(it["ans_sents"])
        ans_macro_z[b, :ns] = it["ans_macro_z_raw"].to(device)
        ans_sent_val[b, :ns] = True
        for s in range(ns):
            nb = len(it["ans_beats_per_sent"][s])
            ans_beat_z[b, s, :nb] = it["ans_beats_z_raw"][s].to(device)
            ans_beat_val[b, s, :nb] = True
            for k in range(nb):
                ids = it["ans_beat_ids"][s][k]
                if ids:
                    ln = min(len(ids), l_t_max)
                    ans_beat_ids[b, s, k, :ln] = torch.tensor(ids[:ln], device=device, dtype=torch.long)
                    ans_beat_tmask[b, s, k, :ln] = True

    return {
        "ctx_z_raw": ctx_z_raw,
        "prompt_beat_z_raw": p_z,
        "prompt_beat_role": p_role,
        "prompt_beat_mask": p_mask,
        "prompt_micro_z_raw": p_mic_z,
        "prompt_micro_role": p_mic_role,
        "prompt_micro_mask": p_mic_mask,
        "need_think": need_think,
        "think_beat_z_raw": th_z,
        "think_beat_valid": th_val,
        "ans_sent_macro_z_raw": ans_macro_z,
        "ans_sent_valid": ans_sent_val,
        "ans_beat_z_raw": ans_beat_z,
        "ans_beat_valid": ans_beat_val,
        "ans_beat_target_ids": ans_beat_ids,
        "ans_beat_target_mask": ans_beat_tmask,
    }


# ---------------------------------------------------------------------------
# 3. Training Loop & 4-Gate Unseen Val Evaluation
# ---------------------------------------------------------------------------


def train_arm(
    backbone_mode: str,
    train_encoded: List[Dict[str, Any]],
    encoder: Any,
    tokenizer: Any,
    whitener_stats: Dict[str, torch.Tensor],
    z_train_all: torch.Tensor,
    device: torch.device,
    steps: int = 900,
    batch_size: int = 24,
    lr: float = 3e-4,
    d_model: int = 256,
    seed: int = 42,
) -> Tuple[Phase5V6ReasoningPlanner, Dict[str, Any]]:
    set_seed(seed)
    planner = Phase5V6ReasoningPlanner(
        backbone_mode=backbone_mode,
        d_z=1024,
        d_model=d_model,
        cond_dim=d_model,
        principal_rank=128,
        num_modes=4,
        num_macro_layers=2,
        num_micro_layers=2,
        num_flow_layers=3,
        train_ode_steps=4,
    ).to(device)

    fit_info = planner.whitener.fit(
        z_train_all,
        g_mean_override=whitener_stats.get("g_mean"),
        g_std_override=whitener_stats.get("g_std"),
    )

    n_params = sum(p.numel() for p in planner.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(planner.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    vocab_size = int(getattr(tokenizer, "vocab_size", 8000))

    rng = random.Random(seed + 777)
    n_train = len(train_encoded)
    planner.train()
    t0 = time.time()
    last_metrics: Dict[str, float] = {}

    for step in range(1, steps + 1):
        lr_cur = _cosine_lr(step - 1, steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        batch_items = [train_encoded[rng.randrange(n_train)] for _ in range(batch_size)]
        batch = collate_reasoning_batch(batch_items, device=device, pad_token_id=pad_id)
        if planner.uses_clause_intact_pool:
            pool = build_clause_intact_knowledge_pool(
                prompt_texts=[it["prompt_text"] for it in batch_items],
                external_knowledge_texts=None,
                encoder=encoder,
                tokenizer=tokenizer,
                whitener=planner.whitener,
                device=device,
                max_span_tokens=28,
                pad_token_id=pad_id,
                source_tag="turn_start_frozen",
            )
        else:
            pool = FrozenKnowledgePool.build_from_turn_inputs(
                prompt_texts=[it["prompt_text"] for it in batch_items],
                external_knowledge_texts=None,
                encoder=encoder,
                tokenizer=tokenizer,
                whitener=planner.whitener,
                device=device,
                pad_token_id=pad_id,
                source_tag="turn_start_frozen",
            )

        opt.zero_grad(set_to_none=True)
        loss, metrics = planner.compute_loss(
            prompt_beat_z_raw=batch["prompt_beat_z_raw"],
            prompt_beat_role=batch["prompt_beat_role"],
            prompt_beat_mask=batch["prompt_beat_mask"],
            need_think=batch["need_think"],
            think_beat_z_raw=batch["think_beat_z_raw"],
            think_beat_valid=batch["think_beat_valid"],
            ans_sent_macro_z_raw=batch["ans_sent_macro_z_raw"],
            ans_sent_valid=batch["ans_sent_valid"],
            ans_beat_z_raw=batch["ans_beat_z_raw"],
            ans_beat_valid=batch["ans_beat_valid"],
            ctx_z_raw=batch["ctx_z_raw"],
            knowledge_pool=pool,
            ans_beat_target_ids=batch["ans_beat_target_ids"],
            ans_beat_target_mask=batch["ans_beat_target_mask"],
            scheduled_cavity_rollout_prob=0.25 if step > (steps // 4) else 0.0,
            vocab_size=vocab_size,
            prompt_micro_z_raw=batch["prompt_micro_z_raw"],
            prompt_micro_role=batch["prompt_micro_role"],
            prompt_micro_mask=batch["prompt_micro_mask"],
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(planner.parameters(), max_norm=1.0)
        opt.step()
        last_metrics = metrics

        if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
            ptr_str = (
                f" ptr={metrics.get('loss_ptr', 0.0):.4f}"
                f" ptr_g={metrics.get('loss_ptr_gate', 0.0):.4f}"
                f" pi={metrics.get('ptr_pi_mean', 0.0):.3f}"
                if (backbone_mode == "gated_deltanet_ptrgen" or metrics.get("loss_ptr", 0.0) > 0.0)
                else ""
            )
            print(
                f"  [{backbone_mode}] step {step}/{steps} | loss={metrics['loss_total']:.4f} "
                f"micro={metrics['loss_micro_flow']:.4f} macro={metrics['loss_macro_flow']:.4f} "
                f"sel={metrics['loss_selector']:.4f} nt={metrics['loss_need_think']:.4f} "
                f"ts={metrics['loss_think_stop']:.4f}{ptr_str}"
            )

    return planner, {
        "n_params": int(n_params),
        "train_seconds": round(time.time() - t0, 2),
        "whitener_fit": fit_info,
        "final_train_metrics": last_metrics,
    }


def _score_closed_loop_item(item: Dict[str, Any], decoded_ans: str) -> Dict[str, Any]:
    fam = item["family"]
    meta = item.get("eval_meta", {})
    ans = decoded_ans or ""

    if fam == "gate1_multi_entity":
        t_ent = str(meta.get("target_ent", ""))
        t_val = str(meta.get("target_val", ""))
        d_ents = [str(e) for e in meta.get("distractor_ents", [])]
        ent_hit = (t_ent in ans) or (t_val in ans)
        leak = any(de in ans for de in d_ents if de)
        strict_hit = (t_ent in ans) and not leak
        return {"hit": strict_hit, "soft_hit": ent_hit and not leak, "leak": leak}

    if fam == "gate2a_multi_hop":
        t_st = str(meta.get("target_state", ""))
        o_st = str(meta.get("other_state", ""))
        exact = (t_st in ans) and (o_st not in ans)
        return {"exact": exact, "leak": (o_st in ans)}

    if fam == "gate2b_state_overwrite":
        t_val = str(meta.get("target_val", ""))
        s_val = str(meta.get("stale_val", ""))
        exact = (t_val in ans) and (s_val not in ans)
        return {"exact": exact, "stale_leak": (s_val in ans)}

    if fam == "gate5_paraphrase":
        t_ent = str(meta.get("target_ent", ""))
        t_act = str(meta.get("target_act", ""))
        t_val = str(meta.get("target_val", ""))
        d_ents = [str(e) for e in meta.get("distractor_ents", [])]
        leak = any(de in ans for de in d_ents if de)
        hit = (t_ent in ans) and not leak
        full_hit = (t_ent in ans) and (t_act in ans) and (t_val in ans) and not leak
        return {"hit": hit, "full_hit": full_hit, "leak": leak}

    return {"ok": len(ans.strip()) > 0}


def _extract_target_key_strs(item: Dict[str, Any]) -> List[str]:
    fam = item["family"]
    meta = item.get("eval_meta", {})
    raw_keys: List[str] = []
    if fam in ("gate1_multi_entity", "gate5_paraphrase"):
        raw_keys = [
            str(meta.get("target_ent", "")),
            str(meta.get("target_act", "")),
            str(meta.get("target_val", "")),
        ]
    elif fam == "gate2a_multi_hop":
        raw_keys = [
            str(meta.get("target_ent", "")),
            str(meta.get("mid1", "")),
            str(meta.get("mid2", "")),
            str(meta.get("target_state", "")),
        ]
    elif fam == "gate2b_state_overwrite":
        raw_keys = [
            str(meta.get("target_ent", "")),
            str(meta.get("target_val", "")),
        ]
    return [k for k in raw_keys if k]


def _decode_pool_span_texts(
    span_ids_row: torch.Tensor,
    span_tok_mask_row: torch.Tensor,
    span_valid_row: torch.Tensor,
    tokenizer: Any,
) -> Dict[int, str]:
    out: Dict[int, str] = {}
    for s_idx in range(int(span_valid_row.size(0))):
        if not bool(span_valid_row[s_idx].item()):
            continue
        t_mask = span_tok_mask_row[s_idx].bool()
        ids = [int(x) for x in span_ids_row[s_idx][t_mask].tolist()]
        out[s_idx] = tokenizer.decode(ids, skip_special_tokens=True) if ids else ""
    return out


def _compute_selector_rollout_metrics(
    items: Sequence[Dict[str, Any]],
    roll_out: Dict[str, Any],
    tokenizer: Any,
) -> Dict[str, float]:
    """Compute Top-1 hit%, Top-6 recall%, mean sink_prob, and A_active target-token coverage%."""
    top1_hits: List[float] = []
    top6_recalls: List[float] = []
    sink_probs: List[float] = []
    a_active_covs: List[float] = []

    pool_ids = roll_out["pool_span_ids"]
    pool_tmask = roll_out["pool_span_tok_mask"]
    pool_valid = roll_out["pool_span_valid"]
    beat_traces = roll_out.get("beat_traces", [])

    for b_i, it in enumerate(items):
        keys = _extract_target_key_strs(it)
        if not keys:
            continue
        span_texts = _decode_pool_span_texts(
            pool_ids[b_i], pool_tmask[b_i], pool_valid[b_i], tokenizer
        )
        for bt in beat_traces:
            if not bool(bt["active_mask"][b_i].item()):
                continue
            sp_probs = bt["span_probs"][b_i]
            sk_prob = float(bt["sink_prob"][b_i].item())
            sink_probs.append(sk_prob)

            if sp_probs.numel() > 0 and float(sp_probs.max().item()) > 0.0:
                top1_idx = int(torch.argmax(sp_probs).item())
                top1_txt = span_texts.get(top1_idx, "")
                top1_hits.append(1.0 if any(k in top1_txt for k in keys) else 0.0)

                k_top = min(6, int(sp_probs.numel()))
                top6_idxs = [
                    int(idx)
                    for idx in torch.topk(sp_probs, k=k_top).indices.tolist()
                    if float(sp_probs[idx].item()) > 0.0
                ]
                top6_union = "".join(span_texts.get(idx, "") for idx in top6_idxs)
                top6_recalls.append(sum(1 for k in keys if k in top6_union) / float(len(keys)))
            else:
                top1_hits.append(0.0)
                top6_recalls.append(0.0)

            act_ids = bt["active_ids"][b_i].tolist()
            act_txt = tokenizer.decode(act_ids, skip_special_tokens=True) if act_ids else ""
            a_active_covs.append(sum(1 for k in keys if k in act_txt) / float(len(keys)))

    return {
        "selector_top1_hit_rate": float(sum(top1_hits) / max(len(top1_hits), 1)),
        "selector_top6_recall": float(sum(top6_recalls) / max(len(top6_recalls), 1)),
        "mean_sink_prob": float(sum(sink_probs) / max(len(sink_probs), 1)),
        "a_active_target_coverage": float(sum(a_active_covs) / max(len(a_active_covs), 1)),
        "num_active_beats": float(len(sink_probs)),
    }


@torch.no_grad()
def _evaluate_latent_selector_diagnostics(
    planner: Phase5V6ReasoningPlanner,
    val_items: Sequence[Dict[str, Any]],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate KnowledgeSelector & A_active coverage on unseen Val items even in `--smoke_test`."""
    reasoning_items = [it for it in val_items if _extract_target_key_strs(it)]
    if not reasoning_items:
        return {
            "selector_top1_hit_rate": 0.0,
            "selector_top6_recall": 0.0,
            "mean_sink_prob": 0.0,
            "a_active_target_coverage": 0.0,
        }

    pad_id = int(getattr(tokenizer, "pad_token_id", 256))
    sub = reasoning_items[:24]
    col = collate_reasoning_batch(sub, device=device, pad_token_id=pad_id)
    if planner.uses_clause_intact_pool:
        pool = build_clause_intact_knowledge_pool(
            prompt_texts=[x["prompt_text"] for x in sub],
            external_knowledge_texts=None,
            encoder=encoder,
            tokenizer=tokenizer,
            whitener=planner.whitener,
            device=device,
            max_span_tokens=28,
            pad_token_id=pad_id,
            source_tag="turn_start_frozen",
        )
    else:
        pool = FrozenKnowledgePool.build_from_turn_inputs(
            prompt_texts=[x["prompt_text"] for x in sub],
            external_knowledge_texts=None,
            encoder=encoder,
            tokenizer=tokenizer,
            whitener=planner.whitener,
            device=device,
            pad_token_id=pad_id,
            source_tag="turn_start_frozen",
        )

    prefill = planner._encode_prompt_and_prefill(
        prompt_beat_z_raw=col["prompt_beat_z_raw"],
        prompt_beat_role=col["prompt_beat_role"],
        prompt_beat_mask=col["prompt_beat_mask"],
        ctx_z_raw=col["ctx_z_raw"],
        knowledge_pool=pool,
    )
    out = planner.rollout_latent_answer(
        prompt_beat_z_raw=col["prompt_beat_z_raw"],
        prompt_beat_role=col["prompt_beat_role"],
        prompt_beat_mask=col["prompt_beat_mask"],
        ctx_z_raw=col["ctx_z_raw"],
        knowledge_pool=pool,
        force_zero_think=False,
        deterministic=True,
        seed=42,
        prompt_micro_z_raw=col["prompt_micro_z_raw"],
        prompt_micro_role=col["prompt_micro_role"],
        prompt_micro_mask=col["prompt_micro_mask"],
    )
    z_m_wht = planner.whitener.unit_to_wht_shell(out["u_macro_0"])
    z_c_wht = planner.whitener.unit_to_wht_shell(out["u_beats_mean"])
    # For R2, also compute step_macro + step_micro(0) hidden state for query adapter
    bsz = len(sub)
    zeros_u = torch.zeros((bsz, planner.d_z), device=device, dtype=torch.float32)
    h_macro_0, _, _ = planner.step_macro(
        prefill["h_ctx"],
        prefill["r_prefill"],
        zeros_u,
        zeros_u,
        0,
        planner.macro_stream.init_state(bsz, device),
    )
    h_micro_0, _, r_prompt_0, _ = planner.step_micro(
        phase_id=1,
        h_ctx=prefill["h_ctx"],
        h_macro=h_macro_0,
        u_macro=out["u_macro_0"],
        u_prev_beat=zeros_u,
        beat_idx=torch.zeros((bsz,), device=device, dtype=torch.long),
        micro_states=prefill["micro_states"],
        prompt_u=prefill["prompt_u"],
        prompt_role=prefill["prompt_role"],
        prompt_mask=prefill["prompt_mask"],
        prompt_ctx_h=prefill["prompt_ctx_h"],
        r_prev_prompt=prefill["r_prefill"],
    )
    z_m_eff, z_c_eff = planner._apply_selector_query_adapter(
        z_m_wht, z_c_wht, h_micro=h_micro_0, r_prompt=r_prompt_0
    )
    sel_top_m = 8 if planner.is_r2 else 6
    sel_min_prob = 0.02 if planner.is_r2 else 0.04
    _, a_ids, a_mask, sel_info = planner.knowledge_selector.select_and_pack(
        z_m_eff,
        z_c_eff,
        pool,
        top_m_spans=sel_top_m,
        min_span_prob=sel_min_prob,
        pad_token_id=pad_id,
    )

    mock_roll = {
        "pool_span_ids": pool.span_ids.detach().cpu(),
        "pool_span_tok_mask": pool.span_tok_mask.detach().cpu(),
        "pool_span_valid": pool.span_valid.detach().cpu(),
        "beat_traces": [
            {
                "active_mask": torch.ones((bsz,), dtype=torch.bool),
                "span_probs": sel_info["span_probs"].detach().cpu(),
                "sink_prob": sel_info["sink_prob"].detach().cpu(),
                "active_ids": [a_ids[b_i][a_mask[b_i]].detach().cpu() for b_i in range(bsz)],
            }
        ],
    }
    res = _compute_selector_rollout_metrics(sub, mock_roll, tokenizer)
    res.pop("num_active_beats", None)
    return res


@torch.no_grad()
def evaluate_arm_four_gates(
    planner: Phase5V6ReasoningPlanner,
    val_encoded: List[Dict[str, Any]],
    left_brain_bundle: Optional[Dict[str, Any]],
    encoder: Any,
    tokenizer: Any,
    device: torch.device,
    k_simplex_candidates: int = 4,
    closed_loop_per_family: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run all Anti-Shortcut Gates (1, 2A, 2B, 3, 4, 5) on strictly unseen Val items (ONE seed).

    Task #107: besides the aggregate per-gate metrics, returns `per_item` outcomes
    (`per_item.latent` for every val item and `per_item.closed_loop` for the closed-loop subset) so
    `aggregate_seed_evals` can pool outcomes across seeds and bootstrap 95% CIs.
    """
    planner.eval()
    pad_id = int(getattr(tokenizer, "pad_token_id", 256))

    # 1. Fast Latent Rollout across ALL Val items (Gates 1, 2, 3 Routing, 5)
    batch_size = 32
    latent_preds: List[Dict[str, Any]] = []
    for st in range(0, len(val_encoded), batch_size):
        sub = val_encoded[st : st + batch_size]
        col = collate_reasoning_batch(sub, device=device, pad_token_id=pad_id)
        out = planner.rollout_latent_answer(
            prompt_beat_z_raw=col["prompt_beat_z_raw"],
            prompt_beat_role=col["prompt_beat_role"],
            prompt_beat_mask=col["prompt_beat_mask"],
            ctx_z_raw=col["ctx_z_raw"],
            force_zero_think=False,
            deterministic=True,
            seed=seed + st,
            prompt_micro_z_raw=col["prompt_micro_z_raw"],
            prompt_micro_role=col["prompt_micro_role"],
            prompt_micro_mask=col["prompt_micro_mask"],
        )
        for i, it in enumerate(sub):
            z_pred_raw = out["z_macro_raw_0"][i].detach().cpu()
            u_pred_macro = out["u_macro_0"][i].detach().cpu()
            u_gt_macro = planner.whitener.whiten_unit(it["ans_macro_z_raw"][0].to(device)).detach().cpu()
            cos_tgt_raw = float(F.cosine_similarity(z_pred_raw, it["ans_macro_z_raw"][0], dim=0).item())
            cos_tgt_wht = float((u_pred_macro * u_gt_macro).sum().item())

            dist_z = it["distractor_z_raw"]
            if dist_z.size(0) > 0:
                dist_cos_raw = F.cosine_similarity(z_pred_raw.unsqueeze(0), dist_z, dim=-1)
                max_dist_raw = float(dist_cos_raw.max().item())
                r1_raw = 1.0 if cos_tgt_raw > max_dist_raw else 0.0
                margin_raw = cos_tgt_raw - max_dist_raw

                u_dists = planner.whitener.whiten_unit(dist_z.to(device)).detach().cpu()
                dist_cos_wht = torch.matmul(u_dists, u_pred_macro)
                max_dist_wht = float(dist_cos_wht.max().item())
                r1_wht = 1.0 if cos_tgt_wht > max_dist_wht else 0.0
                margin_wht = cos_tgt_wht - max_dist_wht
            else:
                r1_raw = 1.0
                margin_raw = 0.0
                r1_wht = 1.0
                margin_wht = 0.0

            macro_ptr_pi_val = (
                float(out["macro_ptr_pi"][i].item()) if "macro_ptr_pi" in out else 0.0
            )
            micro_ptr_pi_val = (
                float(out["micro_ptr_pi_mean"][i].item()) if "micro_ptr_pi_mean" in out else 0.0
            )
            latent_preds.append(
                {
                    "item_id": it.get("item_id", ""),
                    "family": it["family"],
                    "gt_need_think": bool(it["need_think"]),
                    "pred_need_think": bool(out["predicted_need_think"][i].item()),
                    "actual_think_beats": int(out["actual_think_beats"][i].item()),
                    "cos_tgt_raw": cos_tgt_raw,
                    "cos_tgt_wht": cos_tgt_wht,
                    "r1_raw": r1_raw,
                    "margin_raw": margin_raw,
                    "r1_wht": r1_wht,
                    "margin_wht": margin_wht,
                    "macro_ptr_pi": macro_ptr_pi_val,
                    "micro_ptr_pi": micro_ptr_pi_val,
                }
            )

    def _mean_metric(fam: str, key: str) -> float:
        vals = [p[key] for p in latent_preds if p["family"] == fam]
        return float(sum(vals) / max(len(vals), 1))

    def _latent_block(fam: str) -> Dict[str, float]:
        return {k: _mean_metric(fam, k) for k in LATENT_CI_KEYS}

    # Gate 3 Routing F1
    tp = sum(1 for p in latent_preds if p["gt_need_think"] and p["pred_need_think"])
    fp = sum(1 for p in latent_preds if (not p["gt_need_think"]) and p["pred_need_think"])
    fn = sum(1 for p in latent_preds if p["gt_need_think"] and (not p["pred_need_think"]))
    tn = sum(1 for p in latent_preds if (not p["gt_need_think"]) and (not p["pred_need_think"]))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    routing_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    zero_think_recall = tn / max(tn + fp, 1)
    mean_th_zero = sum(
        p["actual_think_beats"] for p in latent_preds if not p["gt_need_think"]
    ) / max(sum(1 for p in latent_preds if not p["gt_need_think"]), 1)
    mean_th_reason = sum(
        p["actual_think_beats"] for p in latent_preds if p["gt_need_think"]
    ) / max(sum(1 for p in latent_preds if p["gt_need_think"]), 1)

    gate1_latent = _latent_block("gate1_multi_entity")
    gate2_latent = {
        "multihop_r1_wht": _mean_metric("gate2a_multi_hop", "r1_wht"),
        "multihop_margin_wht": _mean_metric("gate2a_multi_hop", "margin_wht"),
        "multihop_cos_tgt_wht": _mean_metric("gate2a_multi_hop", "cos_tgt_wht"),
        "multihop_cos_tgt_raw": _mean_metric("gate2a_multi_hop", "cos_tgt_raw"),
        "overwrite_r1_wht": _mean_metric("gate2b_state_overwrite", "r1_wht"),
        "overwrite_margin_wht": _mean_metric("gate2b_state_overwrite", "margin_wht"),
        "overwrite_cos_tgt_wht": _mean_metric("gate2b_state_overwrite", "cos_tgt_wht"),
        "overwrite_cos_tgt_raw": _mean_metric("gate2b_state_overwrite", "cos_tgt_raw"),
    }
    gate5_latent = _latent_block("gate5_paraphrase")
    gate3_routing = {
        "need_think_f1": routing_f1,
        "zero_think_recall": zero_think_recall,
        "reasoning_recall": rec,
        "mean_think_beats_zero_items": mean_th_zero,
        "mean_think_beats_reasoning_items": mean_th_reason,
    }
    ptr_diagnostics: Dict[str, float] = {}
    for fam in ABLATION_FAMILIES:
        ptr_diagnostics[f"{fam}_macro_pi"] = _mean_metric(fam, "macro_ptr_pi")
        ptr_diagnostics[f"{fam}_micro_pi"] = _mean_metric(fam, "micro_ptr_pi")

    selector_latent = _evaluate_latent_selector_diagnostics(
        planner=planner,
        val_items=val_encoded,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
    )

    # 2. Closed-Loop Bicameral Rollout with Real SimplexFlowBrocaV43 (Gates 1, 2, 3 Causal Lift, 4, 5)
    closed_loop_metrics: Dict[str, Any] = {}
    closed_loop_items: List[Dict[str, Any]] = []
    gate4_examples: List[Dict[str, Any]] = []

    if left_brain_bundle is not None:
        by_fam: Dict[str, List[Dict[str, Any]]] = {f: [] for f in ABLATION_FAMILIES}
        for it in val_encoded:
            fam_list = by_fam.setdefault(it["family"], [])
            if len(fam_list) < closed_loop_per_family:
                fam_list.append(it)

        def _run_cl(sub_items: List[Dict[str, Any]], force_zero: bool, cl_seed: int) -> Dict[str, Any]:
            return planner.rollout_reasoning_closed_loop(
                prompt_texts=[x["prompt_text"] for x in sub_items],
                left_brain_bundle=left_brain_bundle,
                encoder=encoder,
                tokenizer=tokenizer,
                prompt_beat_texts=[x["prompt_beats"] for x in sub_items],
                prompt_beat_roles=[x["prompt_roles"] for x in sub_items],
                force_zero_think=force_zero,
                decode_think_beats=True,
                k_simplex_candidates=k_simplex_candidates,
                deterministic_right_brain=True,
                seed=cl_seed,
            )

        # Gate 1 Closed-Loop
        g1_items = by_fam["gate1_multi_entity"]
        g1_out = _run_cl(g1_items, force_zero=False, cl_seed=seed + 1001)
        g1_scores = [_score_closed_loop_item(it, txt) for it, txt in zip(g1_items, g1_out["natural_texts"])]
        g1_hit = sum(1 for s in g1_scores if s["hit"]) / max(len(g1_scores), 1)
        g1_leak = sum(1 for s in g1_scores if s["leak"]) / max(len(g1_scores), 1)
        g1_sel = _compute_selector_rollout_metrics(g1_items, g1_out, tokenizer)
        for it, s in zip(g1_items, g1_scores):
            closed_loop_items.append(
                {
                    "item_id": it.get("item_id", ""),
                    "family": it["family"],
                    "hit": float(s["hit"]),
                    "leak": float(s["leak"]),
                }
            )

        # Gate 2A + 2B Closed-Loop (Natural <think> vs Forced Zero-Think Causal Ablation!)
        g2_items = by_fam["gate2a_multi_hop"] + by_fam["gate2b_state_overwrite"]
        g2_nat_out = _run_cl(g2_items, force_zero=False, cl_seed=seed + 2002)
        g2_f0_out = _run_cl(g2_items, force_zero=True, cl_seed=seed + 2002)
        g2_sel = _compute_selector_rollout_metrics(g2_items, g2_nat_out, tokenizer)

        nat_scores = [_score_closed_loop_item(it, txt) for it, txt in zip(g2_items, g2_nat_out["natural_texts"])]
        f0_scores = [_score_closed_loop_item(it, txt) for it, txt in zip(g2_items, g2_f0_out["natural_texts"])]
        for it, s_nat, s_f0 in zip(g2_items, nat_scores, f0_scores):
            e_nat = float(s_nat["exact"])
            e_f0 = float(s_f0["exact"])
            closed_loop_items.append(
                {
                    "item_id": it.get("item_id", ""),
                    "family": it["family"],
                    "exact": e_nat,
                    "forced_zero_exact": e_f0,
                    "lift": e_nat - e_f0,
                }
            )

        n_2a = len(by_fam["gate2a_multi_hop"])
        nat_acc_2a = sum(1 for s in nat_scores[:n_2a] if s["exact"]) / max(n_2a, 1)
        nat_acc_2b = sum(1 for s in nat_scores[n_2a:] if s["exact"]) / max(len(nat_scores) - n_2a, 1)
        nat_acc_all = sum(1 for s in nat_scores if s["exact"]) / max(len(nat_scores), 1)
        f0_acc_all = sum(1 for s in f0_scores if s["exact"]) / max(len(f0_scores), 1)

        w1 = max(g1_sel["num_active_beats"], 0.0)
        w2 = max(g2_sel["num_active_beats"], 0.0)
        wtot = max(w1 + w2, 1.0)
        comb_top1 = (g1_sel["selector_top1_hit_rate"] * w1 + g2_sel["selector_top1_hit_rate"] * w2) / wtot
        comb_top6 = (g1_sel["selector_top6_recall"] * w1 + g2_sel["selector_top6_recall"] * w2) / wtot
        comb_sink = (g1_sel["mean_sink_prob"] * w1 + g2_sel["mean_sink_prob"] * w2) / wtot
        comb_cov = (g1_sel["a_active_target_coverage"] * w1 + g2_sel["a_active_target_coverage"] * w2) / wtot

        # Gate 5 Paraphrase Closed-Loop (Task #107)
        g5_items = by_fam.get("gate5_paraphrase", [])
        g5_out: Optional[Dict[str, Any]] = None
        g5_scores: List[Dict[str, Any]] = []
        if g5_items:
            g5_out = _run_cl(g5_items, force_zero=False, cl_seed=seed + 4004)
            g5_scores = [_score_closed_loop_item(it, txt) for it, txt in zip(g5_items, g5_out["natural_texts"])]
            for it, s in zip(g5_items, g5_scores):
                closed_loop_items.append(
                    {
                        "item_id": it.get("item_id", ""),
                        "family": it["family"],
                        "hit": float(s["hit"]),
                        "full_hit": float(s["full_hit"]),
                        "leak": float(s["leak"]),
                    }
                )
        n5 = max(len(g5_scores), 1)

        # Direct 0-think sample for Gate 4
        g0_items = by_fam["direct_zero_think"][:2]
        g0_out = _run_cl(g0_items, force_zero=False, cl_seed=seed + 3003) if g0_items else None

        closed_loop_metrics = {
            "gate1_target_entity_hit_rate": g1_hit,
            "gate1_distractor_leak_rate": g1_leak,
            "gate2a_multihop_exact_acc": nat_acc_2a,
            "gate2b_overwrite_exact_acc": nat_acc_2b,
            "gate2_combined_natural_acc": nat_acc_all,
            "gate3_forced_zero_think_acc": f0_acc_all,
            "gate3_causal_think_lift": nat_acc_all - f0_acc_all,
            "gate5_target_entity_hit_rate": sum(1 for s in g5_scores if s["hit"]) / n5,
            "gate5_full_hit_rate": sum(1 for s in g5_scores if s["full_hit"]) / n5,
            "gate5_distractor_leak_rate": sum(1 for s in g5_scores if s["leak"]) / n5,
            "selector_top1_hit_rate": comb_top1,
            "selector_top6_recall": comb_top6,
            "mean_sink_prob": comb_sink,
            "a_active_target_coverage": comb_cov,
            "gate1_selector_top1_hit_rate": g1_sel["selector_top1_hit_rate"],
            "gate1_a_active_target_coverage": g1_sel["a_active_target_coverage"],
            "n_items_per_family": {f: len(v) for f, v in by_fam.items()},
        }

        if g0_out is not None:
            for i in range(min(2, len(g0_items))):
                gate4_examples.append(
                    {
                        "family": "direct_zero_think",
                        "prompt": g0_items[i]["prompt_text"],
                        "gt_answer": g0_items[i]["ans_text"],
                        "predicted_need_think": g0_out["predicted_need_think"][i],
                        "actual_think_beats": g0_out["actual_think_beats"][i],
                        "decoded_think": g0_out["decoded_think_texts"][i],
                        "decoded_answer": g0_out["natural_texts"][i],
                    }
                )
        for src_items, src_out, label in (
            (g1_items, g1_out, "gate1_multi_entity"),
            (g5_items, g5_out, "gate5_paraphrase"),
        ):
            if src_out is None:
                continue
            for i in range(min(2, len(src_items))):
                gate4_examples.append(
                    {
                        "family": label,
                        "prompt": src_items[i]["prompt_text"],
                        "gt_answer": src_items[i]["ans_text"],
                        "predicted_need_think": src_out["predicted_need_think"][i],
                        "actual_think_beats": src_out["actual_think_beats"][i],
                        "decoded_think": src_out["decoded_think_texts"][i],
                        "decoded_answer": src_out["natural_texts"][i],
                    }
                )
        for idx_list, label in (
            (range(min(2, n_2a)), "gate2a_multi_hop"),
            (range(n_2a, min(n_2a + 2, len(g2_items))), "gate2b_state_overwrite"),
        ):
            for i in idx_list:
                gate4_examples.append(
                    {
                        "family": label,
                        "prompt": g2_items[i]["prompt_text"],
                        "gt_answer": g2_items[i]["ans_text"],
                        "predicted_need_think": g2_nat_out["predicted_need_think"][i],
                        "actual_think_beats": g2_nat_out["actual_think_beats"][i],
                        "decoded_think": g2_nat_out["decoded_think_texts"][i],
                        "decoded_answer": g2_nat_out["natural_texts"][i],
                        "forced_zero_think_answer": g2_f0_out["natural_texts"][i],
                    }
                )

    return {
        "gate1_latent": gate1_latent,
        "gate2_latent": gate2_latent,
        "gate5_latent": gate5_latent,
        "gate3_routing": gate3_routing,
        "ptr_diagnostics": ptr_diagnostics,
        "selector_latent": selector_latent,
        "closed_loop": closed_loop_metrics,
        "gate4_examples": gate4_examples,
        "per_item": {"latent": latent_preds, "closed_loop": closed_loop_items},
    }


# ---------------------------------------------------------------------------
# 4. Multi-Seed Pooling, Bootstrap CIs & CI-Separated Decision Rule (Task #107)
# ---------------------------------------------------------------------------

LATENT_CI_KEYS: Tuple[str, ...] = (
    "r1_wht",
    "margin_wht",
    "cos_tgt_wht",
    "r1_raw",
    "margin_raw",
    "cos_tgt_raw",
)
PRIMARY_CI_KEY: str = "primary/r1_wht"
# (ci_name, families, per-item closed-loop key)
CLOSED_LOOP_CI_SPECS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("cl/gate1_hit", ("gate1_multi_entity",), "hit"),
    ("cl/gate1_leak", ("gate1_multi_entity",), "leak"),
    ("cl/gate2a_exact", ("gate2a_multi_hop",), "exact"),
    ("cl/gate2b_exact", ("gate2b_state_overwrite",), "exact"),
    ("cl/gate2_combined_exact", ("gate2a_multi_hop", "gate2b_state_overwrite"), "exact"),
    ("cl/gate3_forced_zero_exact", ("gate2a_multi_hop", "gate2b_state_overwrite"), "forced_zero_exact"),
    ("cl/gate3_causal_lift", ("gate2a_multi_hop", "gate2b_state_overwrite"), "lift"),
    ("cl/gate5_hit", ("gate5_paraphrase",), "hit"),
    ("cl/gate5_full_hit", ("gate5_paraphrase",), "full_hit"),
    ("cl/gate5_leak", ("gate5_paraphrase",), "leak"),
)
DEFAULT_BOOT_SEED: int = 20261214


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    seed: int = DEFAULT_BOOT_SEED,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Percentile bootstrap (resample pooled per-item outcomes with replacement) for the mean."""
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}
    v = torch.tensor([float(x) for x in values], dtype=torch.float64)
    mean = float(v.mean().item())
    if n == 1 or int(n_boot) <= 0:
        return {"mean": mean, "ci_lo": mean, "ci_hi": mean, "n": n}
    gen = torch.Generator().manual_seed(int(seed))
    idx = torch.randint(0, n, (int(n_boot), n), generator=gen)
    boot_means = v[idx].mean(dim=1)
    lo = float(torch.quantile(boot_means, alpha / 2.0).item())
    hi = float(torch.quantile(boot_means, 1.0 - alpha / 2.0).item())
    return {"mean": mean, "ci_lo": lo, "ci_hi": hi, "n": n}


def aggregate_seed_evals(
    per_seed_evals: Sequence[Dict[str, Any]],
    seeds: Sequence[int],
    n_boot: int = 1000,
    boot_seed: int = DEFAULT_BOOT_SEED,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Pool per-item outcomes across seeds -> (pooled `eval` dict, `ci` dict with per-seed means).

    The pooled `eval` keeps the legacy single-seed schema (`gate1_latent`, `gate2_latent`,
    `gate3_routing`, `selector_latent`, `closed_loop`, `gate4_examples`) plus `gate5_latent`, so all
    downstream consumers keep working. Each `ci[name]` = {mean, ci_lo, ci_hi, n, per_seed:[...]}.
    """
    if not per_seed_evals:
        raise ValueError("per_seed_evals cannot be empty")
    ci: Dict[str, Dict[str, Any]] = {}

    def _pooled(rows_per_seed: List[List[float]]) -> Dict[str, Any]:
        pooled_vals = [x for rows in rows_per_seed for x in rows]
        res: Dict[str, Any] = bootstrap_mean_ci(pooled_vals, n_boot=n_boot, seed=boot_seed)
        res["per_seed"] = [float(sum(r) / len(r)) if r else 0.0 for r in rows_per_seed]
        res["seeds"] = [int(s) for s in seeds]
        return res

    def _latent_rows(fams: Sequence[str], key: str) -> List[List[float]]:
        return [
            [float(p[key]) for p in ev["per_item"]["latent"] if p["family"] in fams]
            for ev in per_seed_evals
        ]

    for fam in GATED_FAMILIES:
        for key in LATENT_CI_KEYS:
            rows = _latent_rows((fam,), key)
            if any(rows):
                ci[f"{fam}/{key}"] = _pooled(rows)
    ci[PRIMARY_CI_KEY] = _pooled(_latent_rows(PRIMARY_SCORE_FAMILIES, "r1_wht"))

    has_cl = any(ev["per_item"].get("closed_loop") for ev in per_seed_evals)
    if has_cl:
        for name, fams, key in CLOSED_LOOP_CI_SPECS:
            rows = [
                [float(r[key]) for r in ev["per_item"]["closed_loop"] if r["family"] in fams and key in r]
                for ev in per_seed_evals
            ]
            if any(rows):
                ci[name] = _pooled(rows)

    def _m(fam: str, key: str) -> float:
        return float(ci.get(f"{fam}/{key}", {}).get("mean", 0.0))

    def _avg_dict(dicts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if not dicts:
            return out
        for k, v0 in dicts[0].items():
            if isinstance(v0, (int, float)) and not isinstance(v0, bool):
                vals = [float(d.get(k, 0.0)) for d in dicts]
                out[k] = float(sum(vals) / len(vals))
                out[f"{k}_per_seed"] = vals
            else:
                out[k] = v0
        return out

    pooled_eval: Dict[str, Any] = {
        "gate1_latent": {k: _m("gate1_multi_entity", k) for k in LATENT_CI_KEYS},
        "gate2_latent": {
            "multihop_r1_wht": _m("gate2a_multi_hop", "r1_wht"),
            "multihop_margin_wht": _m("gate2a_multi_hop", "margin_wht"),
            "multihop_cos_tgt_wht": _m("gate2a_multi_hop", "cos_tgt_wht"),
            "multihop_cos_tgt_raw": _m("gate2a_multi_hop", "cos_tgt_raw"),
            "overwrite_r1_wht": _m("gate2b_state_overwrite", "r1_wht"),
            "overwrite_margin_wht": _m("gate2b_state_overwrite", "margin_wht"),
            "overwrite_cos_tgt_wht": _m("gate2b_state_overwrite", "cos_tgt_wht"),
            "overwrite_cos_tgt_raw": _m("gate2b_state_overwrite", "cos_tgt_raw"),
        },
        "gate5_latent": {k: _m("gate5_paraphrase", k) for k in LATENT_CI_KEYS},
        "gate3_routing": _avg_dict([ev["gate3_routing"] for ev in per_seed_evals]),
        "ptr_diagnostics": _avg_dict([ev.get("ptr_diagnostics", {}) for ev in per_seed_evals]),
        "selector_latent": _avg_dict([ev["selector_latent"] for ev in per_seed_evals]),
        "closed_loop": _avg_dict([ev["closed_loop"] for ev in per_seed_evals if ev.get("closed_loop")]),
        "gate4_examples": list(per_seed_evals[0].get("gate4_examples", [])),
        "primary_score_families": list(PRIMARY_SCORE_FAMILIES),
    }
    return pooled_eval, ci


def _primary_score_with_ci(res: Dict[str, Any]) -> Tuple[float, float, float]:
    """Primary score (fraction) + 95% CI; legacy results without `ci` degrade to a point estimate."""
    c = res.get("ci", {}).get(PRIMARY_CI_KEY)
    if c:
        return float(c["mean"]), float(c["ci_lo"]), float(c["ci_hi"])
    ev = res["eval"]
    g2 = ev["gate2_latent"]
    parts = [float(g2["multihop_r1_wht"]), float(g2["overwrite_r1_wht"])]
    if "gate5_latent" in ev:
        parts.append(float(ev["gate5_latent"]["r1_wht"]))
    m = float(sum(parts) / len(parts))
    return m, m, m


def decide_winner_arm(results_by_arm: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """CI-separated decision rule (Task #107).

    Bug Fix / Task #107 Decision-Rule Hardening:
    (1) Problem: The old rule declared winners from single-seed point estimates with fixed pp
        thresholds and could flip the decision from 12-item closed-loop accuracy alone, i.e. it
        "decided" on noise (one seed, n=60/gate, closed-loop n=12).
    (2) Resolution: The primary score is the per-item latent R@1 (wht) pooled over
        `PRIMARY_SCORE_FAMILIES` and over all training seeds; an arm wins only if the lower bound
        of its bootstrap 95% CI is strictly above the upper bound of EVERY other arm's CI. Otherwise
        `winner == "tie"` (with `tied_arms` and an informational `preferred_on_tie`, favouring
        0%-self-attention arms). Closed-loop metrics are reported but never used to decide.
    (3) Caveat: Results without a `ci` block (legacy callers) fall back to a zero-width CI built
        from latent point estimates, so equal scores tie and unequal scores separate.
    """
    if not results_by_arm:
        raise ValueError("results_by_arm cannot be empty")

    stats = {arm: _primary_score_with_ci(res) for arm, res in results_by_arm.items()}
    scores_pp = {arm: round(s[0] * 100.0, 2) for arm, s in stats.items()}
    ci_pp = {arm: [round(s[1] * 100.0, 2), round(s[2] * 100.0, 2)] for arm, s in stats.items()}
    ranked = sorted(stats.keys(), key=lambda a: (stats[a][0], stats[a][1]), reverse=True)
    top = ranked[0]
    others = ranked[1:]
    tied_arms: List[str] = [top]

    if not others:
        winner = top
        reason = f"`{top}` is the only evaluated arm (primary={scores_pp[top]:.2f} pp, CI {ci_pp[top]})."
    else:
        top_lo = stats[top][1]
        max_other_hi = max(stats[a][2] for a in others)
        if top_lo > max_other_hi:
            winner = top
            runner = others[0]
            reason = (
                f"`{top}` primary={scores_pp[top]:.2f} pp CI {ci_pp[top]} lies strictly above every other "
                f"arm's 95% CI (runner-up `{runner}` {scores_pp[runner]:.2f} pp CI {ci_pp[runner]})."
            )
        else:
            winner = "tie"
            tied_arms = [top] + [a for a in others if stats[a][2] >= top_lo]
            reason = (
                f"95% CIs of the primary score overlap between {', '.join(f'`{a}`' for a in tied_arms)} "
                f"(best mean `{top}` {scores_pp[top]:.2f} pp CI {ci_pp[top]}); no winner declared."
            )

    pure_tied = [a for a in tied_arms if a != "gated_deltanet_hybrid1"]
    preferred_on_tie = pure_tied[0] if pure_tied else tied_arms[0]

    out: Dict[str, Any] = {
        "winner": winner,
        "scores_pp": scores_pp,
        "ci_pp": ci_pp,
        "ranking": ranked,
        "tied_arms": tied_arms if winner == "tie" else [],
        "preferred_on_tie": preferred_on_tie if winner == "tie" else winner,
        "primary_metric": f"pooled per-item latent R@1 (wht) over {list(PRIMARY_SCORE_FAMILIES)}",
        "rule": "winner iff top-arm CI lower bound > every other arm's CI upper bound; else tie",
        "reason": reason,
    }
    if "gated_deltanet_pure" in scores_pp:
        out["arm_a_score_pp"] = scores_pp["gated_deltanet_pure"]
    if "gated_deltanet_hybrid1" in scores_pp:
        out["arm_b_score_pp"] = scores_pp["gated_deltanet_hybrid1"]
    if "gated_deltanet_pure_r2" in scores_pp:
        out["arm_r2_score_pp"] = scores_pp["gated_deltanet_pure_r2"]
    if "gated_deltanet_ptrgen" in scores_pp:
        out["arm_ptrgen_score_pp"] = scores_pp["gated_deltanet_ptrgen"]
    if "gated_deltanet_pure" in scores_pp and "gated_deltanet_hybrid1" in scores_pp:
        out["arm_b_minus_a_pp"] = round(
            scores_pp["gated_deltanet_hybrid1"] - scores_pp["gated_deltanet_pure"], 2
        )
    return out


def _fmt_ci(entry: Optional[Dict[str, Any]], pct: bool = True) -> str:
    if not entry:
        return "N/A"
    if pct:
        return f"{entry['mean']*100:.1f}% [{entry['ci_lo']*100:.1f}, {entry['ci_hi']*100:.1f}]"
    return f"{entry['mean']:.3f} [{entry['ci_lo']:.3f}, {entry['ci_hi']:.3f}]"


def write_ablation_reports(
    out_dir: str,
    summary: Dict[str, Any],
) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "phase5_v6_reasoning_ablation_report.json")
    md_path = os.path.join(out_dir, "phase5_v6_reasoning_ablation_report.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    arm_names = list(summary["arms"].keys())
    param_diff_str = (
        f"{summary['arm_param_diff_pct']:.3f}% (`< 2.0%` verified)"
        if summary.get("arm_param_diff_pct") is not None
        else "N/A (hybrid1/arm_a not both evaluated)"
    )
    dec = summary["decision"]
    seeds = summary.get("seeds", [])
    gate_cols = (
        ("gate1_multi_entity", "G1"),
        ("gate2a_multi_hop", "G2A"),
        ("gate2b_state_overwrite", "G2B"),
        ("gate5_paraphrase", "G5"),
    )

    lines: List[str] = [
        "# Phase 5 v6 Reasoning Pure-`z_god` Gate Ablation Report (Task #107 evaluation)",
        "",
        f"- **Device**: `{summary['device']}` | **Steps**: `{summary['steps']}` | "
        f"**Train / Unseen Val**: `{summary['train_items']} / {summary['val_items']}`",
        f"- **Model seeds**: `{seeds}` | **Data seed (fixed val split)**: `{summary.get('data_seed')}` | "
        f"**Bootstrap**: `{summary.get('bootstrap', {}).get('n_resamples', 'N/A')}` resamples, 95% CI",
        f"- **Evaluated Arms**: `{', '.join(arm_names)}`",
        f"- **Param Parity (Arm B vs Arm A)**: {param_diff_str}",
        f"- **Primary score**: {dec.get('primary_metric', 'N/A')}",
        f"- **Decision rule**: {dec.get('rule', 'N/A')}",
        f"- **Decision**: **`{dec['winner']}`** — {dec['reason']}",
    ]
    if dec.get("winner") == "tie":
        lines.append(
            f"- **Tied arms**: `{', '.join(dec.get('tied_arms', []))}` | informational purity preference: "
            f"`{dec.get('preferred_on_tie')}`"
        )

    # 0. Zero-parameter baselines
    zb = summary.get("zero_param_baselines", {}) or {}
    lines.extend(
        [
            "",
            "## 0. Zero-Parameter Baselines (same unseen val split, no training)",
            "",
            "B0 = copy fact most similar to query; B1 = iterative hop (3 facts, excluding visited); "
            "B2 = last fact. Cell = R@1 (mean cos_tgt).",
            "",
            "| Baseline | Space | " + " | ".join(lbl for _, lbl in gate_cols) + " |",
            "|---|---|" + "---:|" * len(gate_cols),
        ]
    )
    for space in ("raw", "wht"):
        tbl = zb.get(space)
        if not tbl:
            continue
        for b in ("B0", "B1", "B2"):
            cells = []
            for fam, _ in gate_cols:
                s = tbl.get(fam)
                cells.append(f"{s[b + '_r1']*100:.1f}% ({s[b + '_cos_tgt']:.3f})" if s else "N/A")
            lines.append(f"| {b} | {space} | " + " | ".join(cells) + " |")
        cells = [
            f"{tbl[fam]['tgt_vs_dist_max_cos']:.3f}" if fam in tbl else "N/A" for fam, _ in gate_cols
        ]
        lines.append(f"| max cos(tgt, hardest distractor) | {space} | " + " | ".join(cells) + " |")

    # 1. Latent scorecard (pooled, CIs) + baseline rows
    lines.extend(
        [
            "",
            "## 1. Latent Scorecard (pooled per-item over seeds, mean [95% bootstrap CI], whitened space)",
            "",
            "| Arm | Params | Primary R@1 | "
            + " | ".join(f"{lbl} R@1 | {lbl} cos_tgt" for _, lbl in gate_cols)
            + " | G3 Routing F1 |",
            "|---|---:|---:|" + "---:|---:|" * len(gate_cols) + "---:|",
        ]
    )
    for arm in arm_names:
        r = summary["arms"][arm]
        ci = r.get("ci", {})
        cells = []
        for fam, _ in gate_cols:
            cells.append(_fmt_ci(ci.get(f"{fam}/r1_wht")))
            cells.append(_fmt_ci(ci.get(f"{fam}/cos_tgt_wht"), pct=False))
        lines.append(
            f"| `{arm}` | {r['train']['n_params']:,} | {_fmt_ci(ci.get(PRIMARY_CI_KEY))} | "
            + " | ".join(cells)
            + f" | {r['eval']['gate3_routing']['need_think_f1']:.3f} |"
        )
    bl_space = "wht" if zb.get("wht") else "raw"
    bl_tbl = zb.get(bl_space) or {}
    for b, desc in (("B0", "copy-best-fact"), ("B1", "iter-hop"), ("B2", "last-fact")):
        if not bl_tbl:
            break
        prim_vals = [bl_tbl[f][b + "_r1"] for f in PRIMARY_SCORE_FAMILIES if f in bl_tbl]
        prim = sum(prim_vals) / max(len(prim_vals), 1)
        cells = []
        for fam, _ in gate_cols:
            s = bl_tbl.get(fam)
            cells.append(f"{s[b + '_r1']*100:.1f}%" if s else "N/A")
            cells.append(f"{s[b + '_cos_tgt']:.3f}" if s else "N/A")
        lines.append(
            f"| _{b} {desc} ({bl_space})_ | 0 | {prim*100:.1f}% | " + " | ".join(cells) + " | — |"
        )

    # 1b. Per-seed means
    lines.extend(
        [
            "",
            "### 1b. Per-Seed Means (latent R@1, wht)",
            "",
            "| Arm | Seed | Primary | " + " | ".join(lbl for _, lbl in gate_cols) + " | G3 F1 |",
            "|---|---:|---:|" + "---:|" * len(gate_cols) + "---:|",
        ]
    )
    for arm in arm_names:
        r = summary["arms"][arm]
        ci = r.get("ci", {})
        f1_ps = r["eval"]["gate3_routing"].get("need_think_f1_per_seed", [])
        for s_i, sd in enumerate(r.get("seeds", seeds)):
            prim = ci.get(PRIMARY_CI_KEY, {}).get("per_seed", [])
            cells = []
            for fam, _ in gate_cols:
                ps = ci.get(f"{fam}/r1_wht", {}).get("per_seed", [])
                cells.append(f"{ps[s_i]*100:.1f}%" if s_i < len(ps) else "N/A")
            prim_s = f"{prim[s_i]*100:.1f}%" if s_i < len(prim) else "N/A"
            f1_s = f"{f1_ps[s_i]:.3f}" if s_i < len(f1_ps) else "N/A"
            lines.append(f"| `{arm}` | {sd} | {prim_s} | " + " | ".join(cells) + f" | {f1_s} |")

    # 1c. Closed-loop with CIs
    lines.extend(
        [
            "",
            "### 1c. Closed-Loop `SimplexFlowBrocaV43` Metrics (pooled over seeds, mean [95% CI])",
            "",
        ]
    )
    cl_cols = (
        ("cl/gate1_hit", "G1 Hit"),
        ("cl/gate1_leak", "G1 Leak"),
        ("cl/gate2a_exact", "G2A Exact"),
        ("cl/gate2b_exact", "G2B Exact"),
        ("cl/gate2_combined_exact", "G2 Combined"),
        ("cl/gate3_forced_zero_exact", "G3 Forced-0"),
        ("cl/gate3_causal_lift", "G3 Causal Lift"),
        ("cl/gate5_hit", "G5 Hit"),
        ("cl/gate5_leak", "G5 Leak"),
    )
    if any(any(k in summary["arms"][a].get("ci", {}) for k, _ in cl_cols) for a in arm_names):
        lines.append("| Arm | " + " | ".join(lbl for _, lbl in cl_cols) + " |")
        lines.append("|---|" + "---:|" * len(cl_cols))
        for arm in arm_names:
            ci = summary["arms"][arm].get("ci", {})
            lines.append(f"| `{arm}` | " + " | ".join(_fmt_ci(ci.get(k)) for k, _ in cl_cols) + " |")
    else:
        lines.append("_N/A — closed loop skipped (smoke test / no left-brain bundle)._")

    # 1d. Gate 5 paraphrase: model cos vs copying
    lines.extend(
        [
            "",
            "### 1d. Gate 5 Paraphrase — Model `cos_tgt` vs B0 Copy-Best-Fact `cos_tgt`",
            "",
            "| Arm | Model R@1 (wht) | Model cos_tgt (wht) | B0 cos_tgt (wht) | Δ wht | Model cos_tgt (raw) | B0 cos_tgt (raw) | Δ raw |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    b0_w = (zb.get("wht") or {}).get("gate5_paraphrase", {}).get("B0_cos_tgt")
    b0_r = (zb.get("raw") or {}).get("gate5_paraphrase", {}).get("B0_cos_tgt")
    for arm in arm_names:
        ci = summary["arms"][arm].get("ci", {})
        cw = ci.get("gate5_paraphrase/cos_tgt_wht")
        cr = ci.get("gate5_paraphrase/cos_tgt_raw")
        dw = f"{cw['mean'] - b0_w:+.3f}" if (cw and b0_w is not None) else "N/A"
        dr = f"{cr['mean'] - b0_r:+.3f}" if (cr and b0_r is not None) else "N/A"
        lines.append(
            f"| `{arm}` | {_fmt_ci(ci.get('gate5_paraphrase/r1_wht'))} | {_fmt_ci(cw, pct=False)} | "
            f"{(f'{b0_w:.3f}' if b0_w is not None else 'N/A')} | {dw} | {_fmt_ci(cr, pct=False)} | "
            f"{(f'{b0_r:.3f}' if b0_r is not None else 'N/A')} | {dr} |"
        )

    lines.extend(
        [
            "",
            "## 2. Selector & `A_active` Rollout Diagnostics (mean over seeds)",
            "",
            "| Arm | `loss_selector` (final, seed 0) | `selector_top1_hit%` | `selector_top6_recall%` | `mean_sink_prob` | `A_active` Target Cov% | G2B cos (wht / raw) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in arm_names:
        r = summary["arms"][arm]
        ev = r["eval"]
        g2 = ev["gate2_latent"]
        cl = ev.get("closed_loop", {})
        sel = cl if "selector_top1_hit_rate" in cl else ev.get("selector_latent", {})
        loss_sel = r["train"].get("final_train_metrics", {}).get("loss_selector", 0.0)
        lines.append(
            f"| `{arm}` | {loss_sel:.4f} | "
            f"{sel.get('selector_top1_hit_rate', 0.0)*100:.1f}% | "
            f"{sel.get('selector_top6_recall', 0.0)*100:.1f}% | "
            f"{sel.get('mean_sink_prob', 0.0):.3f} | "
            f"{sel.get('a_active_target_coverage', 0.0)*100:.1f}% | "
            f"{g2.get('overwrite_cos_tgt_wht', 0.0):.3f} / {g2.get('overwrite_cos_tgt_raw', 0.0):.3f} |"
        )

    if any(arm == "gated_deltanet_ptrgen" for arm in arm_names):
        lines.extend(
            [
                "",
                "### 2b. Pointer-Generator Diagnostics (`gated_deltanet_ptrgen`, mean over seeds, `macro_pi / micro_pi`)",
                "",
                "| Arm | `loss_ptr` | `loss_ptr_gate` | G1 `ptr_pi` (mac/mic) | G2A `ptr_pi` (mac/mic) | G2B `ptr_pi` (mac/mic) | G5 Paraphrase `ptr_pi` (mac/mic) | Direct `ptr_pi` (mac/mic) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm in arm_names:
            r = summary["arms"][arm]
            ft = r["train"].get("final_train_metrics", {})
            pd = r["eval"].get("ptr_diagnostics", {})
            lines.append(
                f"| `{arm}` | {ft.get('loss_ptr', 0.0):.4f} | {ft.get('loss_ptr_gate', 0.0):.4f} | "
                f"{pd.get('gate1_multi_entity_macro_pi', 0.0):.3f} / {pd.get('gate1_multi_entity_micro_pi', 0.0):.3f} | "
                f"{pd.get('gate2a_multi_hop_macro_pi', 0.0):.3f} / {pd.get('gate2a_multi_hop_micro_pi', 0.0):.3f} | "
                f"{pd.get('gate2b_state_overwrite_macro_pi', 0.0):.3f} / {pd.get('gate2b_state_overwrite_micro_pi', 0.0):.3f} | "
                f"{pd.get('gate5_paraphrase_macro_pi', 0.0):.3f} / {pd.get('gate5_paraphrase_micro_pi', 0.0):.3f} | "
                f"{pd.get('direct_zero_think_macro_pi', 0.0):.3f} / {pd.get('direct_zero_think_micro_pi', 0.0):.3f} |"
            )

    lines.extend(["", "## 3. Gate 4 Side-by-Side Decoded `<think>` + `<answer>` Examples (seed 0)", ""])
    for arm in arm_names:
        lines.append(f"### Arm: `{arm}`")
        for ex in summary["arms"][arm]["eval"].get("gate4_examples", []):
            lines.append(f"- **[{ex['family']}]** Prompt: `{ex['prompt']}`")
            lines.append(
                f"  - `need_think={ex['predicted_need_think']}` (`beats={ex['actual_think_beats']}`) "
                f"| `<think>`: `{ex['decoded_think']}`"
            )
            lines.append(f"  - `<answer>`: `{ex['decoded_answer']}` (GT: `{ex['gt_answer']}`)")
            if "forced_zero_think_answer" in ex:
                lines.append(f"  - `force_zero_think=True`: `{ex['forced_zero_think_answer']}`")
        lines.append("")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return json_path, md_path


class _SmokeDummyEncoder(nn.Module):
    """Tiny deterministic encoder used ONLY when `--smoke_test` is explicitly passed."""

    def __init__(self, vocab_size: int = 8000, d_z: int = 1024, d_model: int = 128) -> None:
        super().__init__()
        self.d_z = d_z
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, d_z, bias=False)

    def encode_tokens(self, ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.emb(ids.clamp(0, self.emb.num_embeddings - 1))
        if attention_mask is not None:
            h = h * attention_mask.unsqueeze(-1)
        return h

    def encode_dual(
        self,
        ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
    ) -> Dict[str, torch.Tensor]:
        h = self.encode_tokens(ids, attention_mask=attention_mask)
        if attention_mask is not None:
            pooled = h.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        else:
            pooled = h.mean(dim=1)
        z = math.sqrt(float(self.d_z)) * F.normalize(self.proj(pooled), p=2, dim=-1, eps=1e-6)
        out = {"z_god": z}
        if return_hidden:
            out["h_tokens"] = h
        return out


def parse_arms_arg(arms_str: str) -> List[str]:
    selected: List[str] = []
    for raw in (arms_str or "").split(","):
        a = raw.strip()
        if not a:
            continue
        if a not in VALID_BACKBONE_MODES:
            raise ValueError(
                f"Unknown arm {a!r} in --arms; expected subset of {VALID_BACKBONE_MODES}"
            )
        if a not in selected:
            selected.append(a)
    if not selected:
        raise ValueError("--arms must specify at least one valid backbone mode")
    return selected


def parse_seeds_arg(seeds_str: str) -> List[int]:
    parsed: List[int] = []
    for raw in (seeds_str or "").split(","):
        s = raw.strip()
        if not s:
            continue
        val = int(s)
        if val not in parsed:
            parsed.append(val)
    if not parsed:
        raise ValueError("--seeds must specify at least one integer seed")
    return parsed


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 5 v6 Reasoning Pure-z_god Controlled Ablation Suite")
    p.add_argument("--p1_ckpt", type=str, default="checkpoints/p1_v3/charencoder_pt_v3_best")
    p.add_argument(
        "--p4_ckpt",
        type=str,
        default="checkpoints/p4_v43_simplex_1p6m/phase4_v43_simplex_1p6m.safetensors",
    )
    p.add_argument("--corpus_path", type=str, default="")
    p.add_argument("--out_dir", type=str, default="outputs/phase5_v6_reasoning_ablation")
    p.add_argument(
        "--arms",
        type=str,
        default=",".join(VALID_BACKBONE_MODES),
        help="Comma-separated backbone modes to train & evaluate",
    )
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--batch_size", type=int, default=24)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--train_items", type=int, default=1800)
    p.add_argument("--val_items", type=int, default=240)
    p.add_argument("--k_simplex", type=int, default=4)
    p.add_argument("--closed_loop_per_family", type=int, default=32)
    p.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated model init/training seeds (default: 42,43,44)",
    )
    p.add_argument(
        "--data_seed",
        type=int,
        default=42,
        help="Fixed data split seed shared across model seeds",
    )
    p.add_argument(
        "--n_boot",
        type=int,
        default=1000,
        help="Number of bootstrap resamples for 95%% CIs",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Legacy single-seed alias (used only if --seeds is omitted)",
    )
    p.add_argument("--smoke_test", action="store_true", help="Fast CPU mock smoke check without checkpoints")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    selected_arms = parse_arms_arg(args.arms)
    if args.seeds is not None:
        seeds = parse_seeds_arg(args.seeds)
    elif args.seed is not None:
        seeds = [int(args.seed)]
    else:
        seeds = [42, 43, 44]
    data_seed = int(args.data_seed)
    n_boot = int(args.n_boot)

    set_seed(data_seed)
    device = torch.device("cpu") if args.smoke_test else resolve_device(args.device)
    tokenizer = CharTokenizer()

    print(
        f"[Phase 5 v6 Ablation] device={device}, steps={args.steps}, d_model={args.d_model}, "
        f"arms={selected_arms}, seeds={seeds}, data_seed={data_seed}, "
        f"closed_loop_per_family={args.closed_loop_per_family}"
    )
    train_items, val_items = generate_reasoning_ablation_splits(
        tokenizer=tokenizer,
        n_train=args.train_items,
        n_val=args.val_items,
        corpus_path=(args.corpus_path or None),
        seed=data_seed,
    )

    if args.smoke_test:
        encoder = _SmokeDummyEncoder(vocab_size=tokenizer.vocab_size, d_z=1024, d_model=128).to(device).eval()
        left_bundle = None
        whitener_stats = {"g_mean": torch.zeros(1024), "g_std": torch.ones(1024)}
    else:
        p1_bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device=device)
        encoder = p1_bundle["encoder"]
        left_bundle = load_frozen_simplex_broca_v43(args.p4_ckpt, p1_bundle=p1_bundle, device=device)
        whitener_stats = left_bundle["stats"]

    train_enc = preencode_reasoning_split(train_items, encoder, tokenizer, device=device)
    val_enc = preencode_reasoning_split(val_items, encoder, tokenizer, device=device)

    z_train_vecs: List[torch.Tensor] = []
    for it in train_enc:
        z_train_vecs.append(it["prompt_beat_z_raw"])
        if it["think_beat_z_raw"].numel() > 0:
            z_train_vecs.append(it["think_beat_z_raw"])
        z_train_vecs.append(it["ans_macro_z_raw"])
        for bz in it["ans_beats_z_raw"]:
            z_train_vecs.append(bz)
    z_train_all = torch.cat(z_train_vecs, dim=0)

    # Zero-parameter baselines on the exact same unseen val split (raw space first; whitened space
    # added once the shared deterministic whitener is fitted).
    zb_raw = compute_zero_param_baselines(val_enc, transform=None)
    ref_whitener: Optional[Any] = None

    results_by_arm: Dict[str, Dict[str, Any]] = {}
    for arm in selected_arms:
        per_seed_trains: List[Dict[str, Any]] = []
        per_seed_evals: List[Dict[str, Any]] = []
        for sd in seeds:
            print(f"\n=== Training Arm: {arm} (seed={sd}) ===")
            planner, train_meta = train_arm(
                backbone_mode=arm,
                train_encoded=train_enc,
                encoder=encoder,
                tokenizer=tokenizer,
                whitener_stats=whitener_stats,
                z_train_all=z_train_all,
                device=device,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                d_model=args.d_model,
                seed=sd,
            )
            if ref_whitener is None:
                ref_whitener = planner.whitener
            eval_meta = evaluate_arm_four_gates(
                planner=planner,
                val_encoded=val_enc,
                left_brain_bundle=left_bundle,
                encoder=encoder,
                tokenizer=tokenizer,
                device=device,
                k_simplex_candidates=args.k_simplex,
                closed_loop_per_family=args.closed_loop_per_family,
                seed=sd,
            )
            per_seed_trains.append({**train_meta, "seed": int(sd)})
            per_seed_evals.append(eval_meta)

        pooled_eval, ci_dict = aggregate_seed_evals(
            per_seed_evals=per_seed_evals,
            seeds=seeds,
            n_boot=n_boot,
            boot_seed=DEFAULT_BOOT_SEED,
        )
        results_by_arm[arm] = {
            "seeds": list(seeds),
            "train": per_seed_trains[0],
            "per_seed_train": per_seed_trains,
            "eval": pooled_eval,
            "ci": ci_dict,
        }

    zero_param_baselines: Dict[str, Any] = {"raw": zb_raw}
    if ref_whitener is not None:
        zero_param_baselines["wht"] = compute_zero_param_baselines(
            val_enc,
            transform=lambda x: ref_whitener.whiten_unit(x.to(device)),
        )

    param_diff_pct: Optional[float] = None
    if "gated_deltanet_pure" in results_by_arm and "gated_deltanet_hybrid1" in results_by_arm:
        p_a = results_by_arm["gated_deltanet_pure"]["train"]["n_params"]
        p_b = results_by_arm["gated_deltanet_hybrid1"]["train"]["n_params"]
        param_diff_pct = round(abs(p_b - p_a) / float(max(p_a, 1)) * 100.0, 4)
        if param_diff_pct >= 2.0:
            raise AssertionError(
                f"Arm A ({p_a}) vs Arm B ({p_b}) param diff {param_diff_pct:.3f}% >= 2.0%"
            )

    decision = decide_winner_arm(results_by_arm)
    summary = {
        "device": str(device),
        "steps": int(args.steps),
        "d_model": int(args.d_model),
        "train_items": len(train_enc),
        "val_items": len(val_enc),
        "seeds": list(seeds),
        "data_seed": data_seed,
        "closed_loop_per_family": int(args.closed_loop_per_family),
        "bootstrap": {"n_resamples": n_boot, "alpha": 0.05, "seed": DEFAULT_BOOT_SEED},
        "evaluated_arms": selected_arms,
        "arm_param_diff_pct": param_diff_pct,
        "zero_param_baselines": zero_param_baselines,
        "decision": decision,
        "arms": results_by_arm,
    }
    json_path, md_path = write_ablation_reports(args.out_dir, summary)

    print("\n=== Phase 5 v6 Observable Flow & Selector Summary ===")
    for arm in selected_arms:
        ev = results_by_arm[arm]["eval"]
        ci = results_by_arm[arm]["ci"]
        g1 = ev["gate1_latent"]
        g2 = ev["gate2_latent"]
        g5 = ev["gate5_latent"]
        cl = ev.get("closed_loop", {})
        sel = cl if "selector_top1_hit_rate" in cl else ev.get("selector_latent", {})
        loss_sel = results_by_arm[arm]["train"].get("final_train_metrics", {}).get("loss_selector", 0.0)
        ptr_extra = ""
        if arm == "gated_deltanet_ptrgen":
            ft = results_by_arm[arm]["train"].get("final_train_metrics", {})
            pd = ev.get("ptr_diagnostics", {})
            ptr_extra = (
                f" | ptr={ft.get('loss_ptr', 0.0):.4f}, ptr_g={ft.get('loss_ptr_gate', 0.0):.4f}, "
                f"pi_mac/mic(G1={pd.get('gate1_multi_entity_macro_pi', 0.0):.3f}/"
                f"{pd.get('gate1_multi_entity_micro_pi', 0.0):.3f},"
                f"G5={pd.get('gate5_paraphrase_macro_pi', 0.0):.3f}/"
                f"{pd.get('gate5_paraphrase_micro_pi', 0.0):.3f})"
            )
        print(
            f"  [{arm}] Primary={_fmt_ci(ci.get(PRIMARY_CI_KEY))} | "
            f"G1_R1={g1['r1_wht']*100:.1f}% (cos_wht={g1['cos_tgt_wht']:.3f}) | "
            f"G2A_R1={g2['multihop_r1_wht']*100:.1f}% (cos_wht={g2['multihop_cos_tgt_wht']:.3f}) | "
            f"G2B_R1={g2['overwrite_r1_wht']*100:.1f}% (cos_wht={g2['overwrite_cos_tgt_wht']:.3f}) | "
            f"G5_R1={g5['r1_wht']*100:.1f}% (cos_wht={g5['cos_tgt_wht']:.3f}) | "
            f"loss_sel={loss_sel:.4f}, top1={sel.get('selector_top1_hit_rate', 0.0)*100:.1f}%, "
            f"top6={sel.get('selector_top6_recall', 0.0)*100:.1f}%, sink={sel.get('mean_sink_prob', 0.0):.3f}, "
            f"A_cov={sel.get('a_active_target_coverage', 0.0)*100:.1f}%{ptr_extra}"
        )

    print(f"\n[Phase 5 v6 Decision] {decision['winner']}: {decision['reason']}")
    print(f"[Reports] {md_path} | {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
