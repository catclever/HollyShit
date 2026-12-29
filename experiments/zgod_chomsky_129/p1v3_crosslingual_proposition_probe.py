#!/usr/bin/env python3
"""Phase 1 v3 Cross-Lingual Proposition & Syntax Invariance Probe (#132, Epic #129 Step-0).

Dissects frozen Phase 1 v3 `HolographicCharEncoderV3CUDA` (`holo_pooler` 32-slot content-routed
+ `[0, 1]` surface-position-encoded + cross-slot self-attention + tight-frame `holo_dict` fused
with global mean branch `h_glob`, distilled from `P0 v4` `Muvera + SONAR_200`) across:

  - Part 0: Internal `holo_pooler` scalar parameter & branch energy / slot routing telemetry
            (reported separately for ZH, EN, and ALL).
  - Side-by-side representations:
      1. `lex_char_bigram` (#080 zero-parameter surface char-1/2gram + EN word-1gram TF baseline)
      2. `p1_z_god` (full 1024-D `P1 v3` `z_god`)
      3. `p1_s_pool` (masked arithmetic mean of final-layer `L6` token hidden states)
      4. `p1_h_glob_only` (`holo_pooler` output block with `holo_fold` zeroed)
      5. `p1_holo_slots_only` (`holo_pooler` output block with `h_glob` zeroed)
      6. `p1_holo_slots_nopos` (`p1_holo_slots_only` with `slot_pos_feat` & `slot_pos_spread`
         zeroed before `slot_in_norm` / cross-slot mixer)
      7. `p1_slot_set_maxsim` & `p1_slot_set_maxsim_nopos` (unfolded `(K, C)` slot set after
         `slot_out_norm`, evaluated via symmetric presence-weighted Chamfer / MaxSim)
    Under 3 zero-leakage coordinate views (`raw`, `lang_centered`, `procrustes_loocv`).
  - Five balanced, zero-hub-verb (#076/#080 compliant) test suites:
      * `T1_xling_role`: 24 balanced 4-quadrant ZH/EN reversible transitive families (96 sents)
      * `T2_voice`: 16 balanced Active / `把` / `被` / EN-Passive / Role-Swap families (128 sents)
      * `T3_neg`: 16 balanced Polarity & Double-Negation families, ZH + EN (80 sents)
      * `T4_binding`: 16 balanced 2-Edge Graph / Multi-Entity Binding families, ZH + EN (128 sents)
      * `T5_tok_probe`: #079 upgraded to `P1 v3` `L0..L6` + `h_sub` + `surface_rel_pos` with
        strictly disjoint train/test entities & verbs across `ZH_SVO`, `ZH_BA`, `ZH_BEI`,
        `EN_ACT`, `EN_PASS` and cross-lingual `ZH_ALL -> EN_ALL` role transfer.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.phase0_god_encoder_cuda import project_to_sphere
from model.phase0_god_encoder_v4_cuda import _mps_safe_layernorm
from model.phase1_charencoder_v3_cuda import (
    HolographicCharEncoderV3CUDA,
    HolographicSlotPoolerV3CUDA,
    _fp32_autocast_ctx,
)
from training.core.char_tokenizer import CharTokenizer
from training.infra.bicameral_runtime_utils import (
    encode_raw_char_ids,
    load_frozen_phase1_v3_encoder,
    pack_id_sequences,
    set_seed,
)

# ---------------------------------------------------------------------------
# Constants & Representation / View Specs
# ---------------------------------------------------------------------------

TIE_EPS: float = 1e-7
VECTOR_REPR_NAMES: Tuple[str, ...] = (
    "p1_z_god",
    "p1_s_pool",
    "p1_h_glob_only",
    "p1_holo_slots_only",
    "p1_holo_slots_nopos",
)
SLOT_SET_REPR_NAMES: Tuple[str, ...] = (
    "p1_slot_set_maxsim",
    "p1_slot_set_maxsim_nopos",
)
ALL_REPR_NAMES: Tuple[str, ...] = (
    "lex_char_bigram",
    *VECTOR_REPR_NAMES,
    *SLOT_SET_REPR_NAMES,
)
COORDINATE_VIEWS_VECTOR: Tuple[str, ...] = ("raw", "lang_centered", "procrustes_loocv")
COORDINATE_VIEWS_SLOTSET: Tuple[str, ...] = ("raw", "lang_centered")

_ASCII_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


# ---------------------------------------------------------------------------
# Embedded Benchmark Datasets (T1..T5, Zero Hub-Verb Repetition #076)
# ---------------------------------------------------------------------------

T1_XLING_ROLE_FAMILIES: List[Dict[str, str]] = [
    # 1-8: Everyday physical / social reversible actions
    {
        "id": "t1_01_chase",
        "domain": "physical",
        "verb_zh": "追赶",
        "verb_en": "chases",
        "Z_AB": "猎人追赶狐狸。",
        "Z_BA": "狐狸追赶猎人。",
        "E_AB": "The hunter chases the fox.",
        "E_BA": "The fox chases the hunter.",
    },
    {
        "id": "t1_02_follow",
        "domain": "physical",
        "verb_zh": "跟踪",
        "verb_en": "follows",
        "Z_AB": "侦探跟踪间谍。",
        "Z_BA": "间谍跟踪侦探。",
        "E_AB": "The detective follows the spy.",
        "E_BA": "The spy follows the detective.",
    },
    {
        "id": "t1_03_defeat",
        "domain": "physical",
        "verb_zh": "击败",
        "verb_en": "defeats",
        "Z_AB": "骑士击败剑客。",
        "Z_BA": "剑客击败骑士。",
        "E_AB": "The knight defeats the swordsman.",
        "E_BA": "The swordsman defeats the knight.",
    },
    {
        "id": "t1_04_rescue",
        "domain": "physical",
        "verb_zh": "营救",
        "verb_en": "rescues",
        "Z_AB": "船长营救飞行员。",
        "Z_BA": "飞行员营救船长。",
        "E_AB": "The captain rescues the pilot.",
        "E_BA": "The pilot rescues the captain.",
    },
    {
        "id": "t1_05_interview",
        "domain": "social",
        "verb_zh": "采访",
        "verb_en": "interviews",
        "Z_AB": "记者采访律师。",
        "Z_BA": "律师采访记者。",
        "E_AB": "The reporter interviews the lawyer.",
        "E_BA": "The lawyer interviews the reporter.",
    },
    {
        "id": "t1_06_assist",
        "domain": "social",
        "verb_zh": "协助",
        "verb_en": "assists",
        "Z_AB": "医生协助护士。",
        "Z_BA": "护士协助医生。",
        "E_AB": "The doctor assists the nurse.",
        "E_BA": "The nurse assists the doctor.",
    },
    {
        "id": "t1_07_warn",
        "domain": "social",
        "verb_zh": "警告",
        "verb_en": "warns",
        "Z_AB": "哨兵警告向导。",
        "Z_BA": "向导警告哨兵。",
        "E_AB": "The sentry warns the guide.",
        "E_BA": "The guide warns the sentry.",
    },
    {
        "id": "t1_08_surpass",
        "domain": "physical",
        "verb_zh": "超越",
        "verb_en": "surpasses",
        "Z_AB": "骑手超越泳将。",
        "Z_BA": "泳将超越骑手。",
        "E_AB": "The cyclist surpasses the swimmer.",
        "E_BA": "The swimmer surpasses the cyclist.",
    },
    # 9-16: Epistemic & natural-science causal relations
    {
        "id": "t1_09_question",
        "domain": "epistemic",
        "verb_zh": "质疑",
        "verb_en": "questions",
        "Z_AB": "导师质疑学者。",
        "Z_BA": "学者质疑导师。",
        "E_AB": "The mentor questions the scholar.",
        "E_BA": "The scholar questions the mentor.",
    },
    {
        "id": "t1_10_refute",
        "domain": "epistemic",
        "verb_zh": "反驳",
        "verb_en": "refutes",
        "Z_AB": "法官反驳顾问。",
        "Z_BA": "顾问反驳法官。",
        "E_AB": "The judge refutes the advisor.",
        "E_BA": "The advisor refutes the judge.",
    },
    {
        "id": "t1_11_cite",
        "domain": "epistemic",
        "verb_zh": "引用",
        "verb_en": "cites",
        "Z_AB": "物理学家引用数学家。",
        "Z_BA": "数学家引用物理学家。",
        "E_AB": "The physicist cites the mathematician.",
        "E_BA": "The mathematician cites the physicist.",
    },
    {
        "id": "t1_12_persuade",
        "domain": "epistemic",
        "verb_zh": "说服",
        "verb_en": "persuades",
        "Z_AB": "编辑说服作者。",
        "Z_BA": "作者说服编辑。",
        "E_AB": "The editor persuades the author.",
        "E_BA": "The author persuades the editor.",
    },
    {
        "id": "t1_13_push",
        "domain": "causal",
        "verb_zh": "推动",
        "verb_en": "pushes",
        "Z_AB": "冷锋推动暖锋。",
        "Z_BA": "暖锋推动冷锋。",
        "E_AB": "The cold front pushes the warm front.",
        "E_BA": "The warm front pushes the cold front.",
    },
    {
        "id": "t1_14_neutralize",
        "domain": "causal",
        "verb_zh": "中和",
        "verb_en": "neutralizes",
        "Z_AB": "酸液中和碱液。",
        "Z_BA": "碱液中和酸液。",
        "E_AB": "The acid solution neutralizes the alkali solution.",
        "E_BA": "The alkali solution neutralizes the acid solution.",
    },
    {
        "id": "t1_15_attract",
        "domain": "causal",
        "verb_zh": "吸引",
        "verb_en": "attracts",
        "Z_AB": "磁铁吸引线圈。",
        "Z_BA": "线圈吸引磁铁。",
        "E_AB": "The magnet attracts the coil.",
        "E_BA": "The coil attracts the magnet.",
    },
    {
        "id": "t1_16_inhibit",
        "domain": "causal",
        "verb_zh": "抑制",
        "verb_en": "inhibits",
        "Z_AB": "激酶抑制磷酸酶。",
        "Z_BA": "磷酸酶抑制激酶。",
        "E_AB": "The kinase inhibits the phosphatase.",
        "E_BA": "The phosphatase inhibits the kinase.",
    },
    # 17-24: Systems / network / distributed architecture relations
    {
        "id": "t1_17_call",
        "domain": "systems",
        "verb_zh": "调用",
        "verb_en": "calls",
        "Z_AB": "网关Lyra调用缓存Helix。",
        "Z_BA": "缓存Helix调用网关Lyra。",
        "E_AB": "Gateway Lyra calls Cache Helix.",
        "E_BA": "Cache Helix calls Gateway Lyra.",
    },
    {
        "id": "t1_18_monitor",
        "domain": "systems",
        "verb_zh": "监控",
        "verb_en": "monitors",
        "Z_AB": "主节点监控备份节点。",
        "Z_BA": "备份节点监控主节点。",
        "E_AB": "The primary node monitors the backup node.",
        "E_BA": "The backup node monitors the primary node.",
    },
    {
        "id": "t1_19_block",
        "domain": "systems",
        "verb_zh": "拦截",
        "verb_en": "blocks",
        "Z_AB": "防火墙拦截代理服务。",
        "Z_BA": "代理服务拦截防火墙。",
        "E_AB": "The firewall blocks the proxy service.",
        "E_BA": "The proxy service blocks the firewall.",
    },
    {
        "id": "t1_20_verify",
        "domain": "systems",
        "verb_zh": "校验",
        "verb_en": "verifies",
        "Z_AB": "编译器校验解释器。",
        "Z_BA": "解释器校验编译器。",
        "E_AB": "The compiler verifies the interpreter.",
        "E_BA": "The interpreter verifies the compiler.",
    },
    {
        "id": "t1_21_preempt",
        "domain": "systems",
        "verb_zh": "抢占",
        "verb_en": "preempts",
        "Z_AB": "调度器抢占守护进程。",
        "Z_BA": "守护进程抢占调度器。",
        "E_AB": "The scheduler preempts the daemon process.",
        "E_BA": "The daemon process preempts the scheduler.",
    },
    {
        "id": "t1_22_wake",
        "domain": "systems",
        "verb_zh": "唤醒",
        "verb_en": "wakes",
        "Z_AB": "路由器Orion唤醒代理Vega。",
        "Z_BA": "代理Vega唤醒路由器Orion。",
        "E_AB": "Router Orion wakes Broker Vega.",
        "E_BA": "Broker Vega wakes Router Orion.",
    },
    {
        "id": "t1_23_throttle",
        "domain": "systems",
        "verb_zh": "限流",
        "verb_en": "throttles",
        "Z_AB": "负载均衡器限流边缘网关。",
        "Z_BA": "边缘网关限流负载均衡器。",
        "E_AB": "The load balancer throttles the edge gateway.",
        "E_BA": "The edge gateway throttles the load balancer.",
    },
    {
        "id": "t1_24_replicate",
        "domain": "systems",
        "verb_zh": "同步",
        "verb_en": "replicates",
        "Z_AB": "存储库Kronos同步索引库Aegis。",
        "Z_BA": "索引库Aegis同步存储库Kronos。",
        "E_AB": "Repository Kronos replicates Index Aegis.",
        "E_BA": "Index Aegis replicates Repository Kronos.",
    },
]


def _make_t2_family(
    fam_id: str,
    a_zh: str,
    b_zh: str,
    v_zh: str,
    a_en: str,
    b_en: str,
    v_en_pass: str,
    cap_a_en: str,
    cap_b_en: str,
) -> Dict[str, str]:
    return {
        "id": fam_id,
        "verb_zh": v_zh,
        "verb_en": v_en_pass,
        "Z_act_AB": f"{a_zh}{v_zh}{b_zh}。",
        "Z_ba_AB": f"{a_zh}把{b_zh}{v_zh}。",
        "Z_bei_AB": f"{b_zh}被{a_zh}{v_zh}。",
        "Z_act_BA": f"{b_zh}{v_zh}{a_zh}。",
        "Z_ba_BA": f"{b_zh}把{a_zh}{v_zh}。",
        "Z_bei_BA": f"{a_zh}被{b_zh}{v_zh}。",
        "E_pass_AB": f"{cap_b_en} {v_en_pass} by {a_en}.",
        "E_pass_BA": f"{cap_a_en} {v_en_pass} by {b_en}.",
    }


T2_VOICE_FAMILIES: List[Dict[str, str]] = [
    _make_t2_family(
        "t2_01_caught", "猎人", "狐狸", "抓住了",
        "the hunter", "the fox", "was caught", "The hunter", "The fox",
    ),
    _make_t2_family(
        "t2_02_defeated", "拳手", "摔跤手", "击败了",
        "the boxer", "the wrestler", "was defeated", "The boxer", "The wrestler",
    ),
    _make_t2_family(
        "t2_03_surrounded", "骑兵", "步兵", "包围了",
        "the cavalry", "the infantry", "was surrounded", "The cavalry", "The infantry",
    ),
    _make_t2_family(
        "t2_04_revived", "医生", "护士", "救醒了",
        "the doctor", "the nurse", "was revived", "The doctor", "The nurse",
    ),
    _make_t2_family(
        "t2_05_knocked", "卫兵", "刺客", "推倒了",
        "the guard", "the assassin", "was knocked down", "The guard", "The assassin",
    ),
    _make_t2_family(
        "t2_06_scared", "花豹", "土狼", "吓退了",
        "the leopard", "the hyena", "was scared off", "The leopard", "The hyena",
    ),
    _make_t2_family(
        "t2_07_outrun", "赛艇", "帆船", "甩开了",
        "the speedboat", "the sailboat", "was outrun", "The speedboat", "The sailboat",
    ),
    _make_t2_family(
        "t2_08_convinced", "律师", "记者", "说服了",
        "the lawyer", "the reporter", "was convinced", "The lawyer", "The reporter",
    ),
    _make_t2_family(
        "t2_09_refuted", "学者", "评委", "驳倒了",
        "the scholar", "the panelist", "was refuted", "The scholar", "The panelist",
    ),
    _make_t2_family(
        "t2_10_acquired", "银行", "券商", "吞并了",
        "the bank", "the brokerage", "was acquired", "The bank", "The brokerage",
    ),
    _make_t2_family(
        "t2_11_blocked", "防火墙", "爬虫", "拦截了",
        "the firewall", "the crawler", "was blocked", "The firewall", "The crawler",
    ),
    _make_t2_family(
        "t2_12_replaced", "新网关", "旧代理", "替换了",
        "the new gateway", "the legacy proxy", "was replaced",
        "The new gateway", "The legacy proxy",
    ),
    _make_t2_family(
        "t2_13_awakened", "调度器", "监控器", "唤醒了",
        "the scheduler", "the monitor", "was awakened", "The scheduler", "The monitor",
    ),
    _make_t2_family(
        "t2_14_isolated", "网关Lyra", "节点Helix", "隔离了",
        "Gateway Lyra", "Node Helix", "was isolated", "Gateway Lyra", "Node Helix",
    ),
    _make_t2_family(
        "t2_15_neutralized", "酸液", "碱液", "中和了",
        "the acid", "the alkali", "was neutralized", "The acid", "The alkali",
    ),
    _make_t2_family(
        "t2_16_overwritten", "缓存Astra", "索引Vega", "覆盖了",
        "Cache Astra", "Index Vega", "was overwritten", "Cache Astra", "Index Vega",
    ),
]


T3_NEG_FAMILIES: List[Dict[str, str]] = [
    {
        "id": "t3_01_healthy",
        "predicate": "healthy_state",
        "Z_pos": "网关Lyra处于正常状态。",
        "Z_dneg": "网关Lyra并非不处于正常状态。",
        "Z_neg": "网关Lyra不处于正常状态。",
        "E_pos": "Gateway Lyra is in a healthy state.",
        "E_neg": "Gateway Lyra is not in a healthy state.",
    },
    {
        "id": "t3_02_concurrent",
        "predicate": "concurrent_writes",
        "Z_pos": "存储引擎支持并发写入。",
        "Z_dneg": "存储引擎并非不支持并发写入。",
        "Z_neg": "存储引擎不支持并发写入。",
        "E_pos": "The storage engine supports concurrent writes.",
        "E_neg": "The storage engine does not support concurrent writes.",
    },
    {
        "id": "t3_03_checksum",
        "predicate": "checksum_field",
        "Z_pos": "数据包包含校验字段。",
        "Z_dneg": "数据包并不是不包含校验字段。",
        "Z_neg": "数据包不包含校验字段。",
        "E_pos": "The data packet contains a checksum field.",
        "E_neg": "The data packet does not contain a checksum field.",
    },
    {
        "id": "t3_04_audit",
        "predicate": "security_audit",
        "Z_pos": "新固件通过了安全审计。",
        "Z_dneg": "新固件并非未通过安全审计。",
        "Z_neg": "新固件未通过安全审计。",
        "E_pos": "The new firmware passed the security audit.",
        "E_neg": "The new firmware did not pass the security audit.",
    },
    {
        "id": "t3_05_trust",
        "predicate": "trust_testimony",
        "Z_pos": "陪审团信任这条证词。",
        "Z_dneg": "陪审团并不是不信任这条证词。",
        "Z_neg": "陪审团不信任这条证词。",
        "E_pos": "The jury trusts this testimony.",
        "E_neg": "The jury does not trust this testimony.",
    },
    {
        "id": "t3_06_approve",
        "predicate": "approve_proposal",
        "Z_pos": "委员会赞成这项提案。",
        "Z_dneg": "委员会并非不赞成这项提案。",
        "Z_neg": "委员会不赞成这项提案。",
        "E_pos": "The committee approves this proposal.",
        "E_neg": "The committee does not approve this proposal.",
    },
    {
        "id": "t3_07_terrain",
        "predicate": "know_terrain",
        "Z_pos": "老向导熟悉山谷地形。",
        "Z_dneg": "老向导不是不熟悉山谷地形。",
        "Z_neg": "老向导不熟悉山谷地形。",
        "E_pos": "The veteran guide knows the valley terrain.",
        "E_neg": "The veteran guide does not know the valley terrain.",
    },
    {
        "id": "t3_08_risk",
        "predicate": "willing_risk",
        "Z_pos": "投资方愿意承担风险。",
        "Z_dneg": "投资方并非不愿意承担风险。",
        "Z_neg": "投资方不愿意承担风险。",
        "E_pos": "The investor is willing to take the risk.",
        "E_neg": "The investor is not willing to take the risk.",
    },
    {
        "id": "t3_09_dissolve",
        "predicate": "dissolve_solvent",
        "Z_pos": "该晶体溶于有机溶剂。",
        "Z_dneg": "该晶体并非不溶于有机溶剂。",
        "Z_neg": "该晶体不溶于有机溶剂。",
        "E_pos": "The crystal dissolves in organic solvents.",
        "E_neg": "The crystal does not dissolve in organic solvents.",
    },
    {
        "id": "t3_10_magnetism",
        "predicate": "exhibit_magnetism",
        "Z_pos": "该合金具有磁性。",
        "Z_dneg": "该合金并非不具有磁性。",
        "Z_neg": "该合金不具有磁性。",
        "E_pos": "The alloy exhibits magnetism.",
        "E_neg": "The alloy does not exhibit magnetism.",
    },
    {
        "id": "t3_11_clock",
        "predicate": "external_clock",
        "Z_pos": "振荡器依赖外部时钟。",
        "Z_dneg": "振荡器并非不依赖外部时钟。",
        "Z_neg": "振荡器不依赖外部时钟。",
        "E_pos": "The oscillator relies on an external clock.",
        "E_neg": "The oscillator does not rely on an external clock.",
    },
    {
        "id": "t3_12_anonymous",
        "predicate": "anonymous_access",
        "Z_pos": "代理节点Helix允许匿名访问。",
        "Z_dneg": "代理节点Helix并非不允许匿名访问。",
        "Z_neg": "代理节点Helix不允许匿名访问。",
        "E_pos": "Proxy Node Helix permits anonymous access.",
        "E_neg": "Proxy Node Helix does not permit anonymous access.",
    },
    {
        "id": "t3_13_converge",
        "predicate": "satisfy_convergence",
        "Z_pos": "迭代序列满足收敛条件。",
        "Z_dneg": "迭代序列并不是不满足收敛条件。",
        "Z_neg": "迭代序列不满足收敛条件。",
        "E_pos": "The iterative sequence satisfies the convergence condition.",
        "E_neg": "The iterative sequence does not satisfy the convergence condition.",
    },
    {
        "id": "t3_14_password",
        "predicate": "remember_password",
        "Z_pos": "值班员记得那串密码。",
        "Z_dneg": "值班员不是不记得那串密码。",
        "Z_neg": "值班员不记得那串密码。",
        "E_pos": "The operator remembers that password.",
        "E_neg": "The operator does not remember that password.",
    },
    {
        "id": "t3_15_hightemp",
        "predicate": "suit_hightemp",
        "Z_pos": "密封胶圈适合高温环境。",
        "Z_dneg": "密封胶圈并非不适合高温环境。",
        "Z_neg": "密封胶圈不适合高温环境。",
        "E_pos": "The sealing gasket suits high-temperature environments.",
        "E_neg": "The sealing gasket does not suit high-temperature environments.",
    },
    {
        "id": "t3_16_snapshot",
        "predicate": "retain_snapshots",
        "Z_pos": "归档服务Nova保留历史快照。",
        "Z_dneg": "归档服务Nova并非不保留历史快照。",
        "Z_neg": "归档服务Nova不保留历史快照。",
        "E_pos": "Archive Service Nova retains historical snapshots.",
        "E_neg": "Archive Service Nova does not retain historical snapshots.",
    },
]


def _make_t4_family(
    fam_id: str,
    a_zh: str,
    b_zh: str,
    c_zh: str,
    d_zh: str,
    v_zh: str,
    a_en: str,
    b_en: str,
    c_en: str,
    d_en: str,
    v_en: str,
) -> Dict[str, str]:
    def _cap_first(s: str) -> str:
        return (s[0].upper() + s[1:]) if s else s

    return {
        "id": fam_id,
        "verb_zh": v_zh,
        "verb_en": v_en,
        "Z_orig": f"{a_zh}{v_zh}{b_zh}；{c_zh}{v_zh}{d_zh}。",
        "Z_clause_flip": f"{c_zh}{v_zh}{d_zh}；{a_zh}{v_zh}{b_zh}。",
        "Z_cross_bind": f"{a_zh}{v_zh}{d_zh}；{c_zh}{v_zh}{b_zh}。",
        "Z_cross_clause_flip": f"{c_zh}{v_zh}{b_zh}；{a_zh}{v_zh}{d_zh}。",
        "E_orig": f"{_cap_first(a_en)} {v_en} {b_en}; {c_en} {v_en} {d_en}.",
        "E_clause_flip": f"{_cap_first(c_en)} {v_en} {d_en}; {a_en} {v_en} {b_en}.",
        "E_cross_bind": f"{_cap_first(a_en)} {v_en} {d_en}; {c_en} {v_en} {b_en}.",
        "E_cross_clause_flip": f"{_cap_first(c_en)} {v_en} {b_en}; {a_en} {v_en} {d_en}.",
    }


T4_BINDING_FAMILIES: List[Dict[str, str]] = [
    _make_t4_family(
        "t4_01_connect", "服务Atlas", "代理Nova", "服务Titan", "缓存Mira", "连向",
        "Service Atlas", "Broker Nova", "Service Titan", "Cache Mira", "connects to",
    ),
    _make_t4_family(
        "t4_02_subscribe", "节点Lyra", "队列Vega", "节点Orion", "队列Helix", "订阅",
        "Node Lyra", "Queue Vega", "Node Orion", "Queue Helix", "subscribes to",
    ),
    _make_t4_family(
        "t4_03_validate", "网关Kronos", "令牌Aegis", "网关Zephyr", "令牌Pulse", "校验",
        "Gateway Kronos", "Token Aegis", "Gateway Zephyr", "Token Pulse", "validates",
    ),
    _make_t4_family(
        "t4_04_backup", "分片Alpha", "磁带库Delta", "分片Sigma", "磁带库Omega", "备份到",
        "Shard Alpha", "Vault Delta", "Shard Sigma", "Vault Omega", "backs up to",
    ),
    _make_t4_family(
        "t4_05_route", "交换机North", "防火墙East", "交换机South", "防火墙West", "路由至",
        "Switch North", "Firewall East", "Switch South", "Firewall West", "routes to",
    ),
    _make_t4_family(
        "t4_06_supervise", "审计员林川", "甲区仓库", "审计员周岚", "乙区仓库", "监管",
        "the senior auditor", "the northern depot", "the junior auditor", "the southern depot",
        "supervises",
    ),
    _make_t4_family(
        "t4_07_mentor", "物理导师", "光学小组", "化学导师", "催化小组", "指导",
        "the physics advisor", "the optics team", "the chemistry advisor", "the catalysis team",
        "mentors",
    ),
    _make_t4_family(
        "t4_08_pursue", "灰猎犬", "红狐狸", "金猎鹰", "白野兔", "追逐",
        "the greyhound", "the red fox", "the golden falcon", "the white hare", "pursues",
    ),
    _make_t4_family(
        "t4_09_fund", "海洋基金会", "珊瑚实验室", "航天基金会", "推进实验室", "资助",
        "the ocean foundation", "the coral lab", "the aerospace foundation", "the propulsion lab",
        "funds",
    ),
    _make_t4_family(
        "t4_10_catalyze", "铂电极", "氢气氧化", "铜电极", "碳氧化物还原", "催化",
        "the platinum electrode", "hydrogen oxidation", "the copper electrode", "carbon reduction",
        "catalyzes",
    ),
    _make_t4_family(
        "t4_11_escort", "驱逐舰", "补给船", "巡洋舰", "医疗船", "护送",
        "the destroyer", "the supply ship", "the cruiser", "the hospital ship", "escorts",
    ),
    _make_t4_family(
        "t4_12_acquire", "北方银行", "航运保险", "南方银行", "农业信托", "收购",
        "the northern bank", "the shipping insurer", "the southern bank", "the farm trust",
        "acquires",
    ),
    _make_t4_family(
        "t4_13_interview", "财经记者", "央行顾问", "体育记者", "长跑冠军", "采访",
        "the finance reporter", "the bank advisor", "the sports reporter", "the marathon champion",
        "interviews",
    ),
    _make_t4_family(
        "t4_14_inspect", "机务班组", "涡轮叶片", "电务班组", "信号继电器", "检修",
        "the mechanical crew", "the turbine blades", "the electrical crew", "the signal relays",
        "inspects",
    ),
    _make_t4_family(
        "t4_15_translate", "希腊学者", "几何手稿", "波斯学者", "天文星表", "翻译",
        "the Greek scholar", "the geometry manuscript", "the Persian scholar", "the star catalog",
        "translates",
    ),
    _make_t4_family(
        "t4_16_unload", "港口吊机", "冷链货柜", "铁路吊机", "矿石车厢", "卸载",
        "the harbor crane", "the cold container", "the rail crane", "the ore wagon", "unloads",
    ),
]


# T5 Token-Level Linear Role Probe Vocabularies:
# Strictly disjoint Train vs Test entities AND verbs (exact 0 intersection across ZH strings,
# EN strings, AND single CJK characters!).
T5_TRAIN_ENTITY_PAIRS: List[Tuple[Tuple[str, str], Tuple[str, str]]] = [
    (("猎人", "hunter"), ("狐狸", "fox")),
    (("侦探", "detective"), ("间谍", "spy")),
    (("骑士", "knight"), ("剑客", "swordsman")),
    (("船长", "captain"), ("水手", "sailor")),
    (("记者", "reporter"), ("律师", "lawyer")),
    (("医生", "doctor"), ("护士", "nurse")),
    (("哨兵", "sentry"), ("向导", "guide")),
    (("导师", "mentor"), ("学者", "scholar")),
    (("法官", "judge"), ("顾问", "advisor")),
    (("编辑", "editor"), ("作者", "author")),
    (("画家", "painter"), ("歌手", "singer")),
    (("厨师", "chef"), ("侍者", "waiter")),
    (("拳手", "boxer"), ("骑手", "cyclist")),
    (("农夫", "farmer"), ("铁匠", "blacksmith")),
    (("商人", "merchant"), ("工匠", "artisan")),
    (("将军", "general"), ("使臣", "envoy")),
    (("警官", "officer"), ("嫌犯", "suspect")),
    (("教练", "coach"), ("队员", "player")),
    (("厂长", "director"), ("技工", "mechanic")),
    (("主播", "anchor"), ("嘉宾", "guest")),
    (("花豹", "leopard"), ("土狼", "hyena")),
    (("灰狼", "wolf"), ("野猪", "boar")),
    (("猎鹰", "falcon"), ("乌鸦", "crow")),
    (("海豚", "dolphin"), ("鲨鱼", "shark")),
]

T5_TRAIN_VERBS: List[Tuple[str, str, str]] = [
    ("抓住", "caught", "caught"),
    ("击败", "defeated", "defeated"),
    ("包围", "surrounded", "surrounded"),
    ("推倒", "pushed", "pushed"),
    ("吓退", "scared", "scared"),
    ("甩开", "outran", "outrun"),
    ("说服", "convinced", "convinced"),
    ("拦住", "stopped", "stopped"),
]

T5_TEST_ENTITY_PAIRS: List[Tuple[Tuple[str, str], Tuple[str, str]]] = [
    (("网关", "gateway"), ("缓存", "cache")),
    (("路由", "router"), ("代理", "proxy")),
    (("内核", "kernel"), ("模块", "module")),
    (("线程", "thread"), ("堆栈", "stack")),
    (("集群", "cluster"), ("节点", "node")),
    (("容器", "container"), ("镜像", "image")),
    (("脚本", "script"), ("引擎", "engine")),
    (("终端", "terminal"), ("后台", "backend")),
    (("磁盘", "disk"), ("分片", "shard")),
    (("总线", "bus"), ("芯片", "chip")),
    (("天线", "antenna"), ("雷达", "radar")),
    (("卫星", "satellite"), ("火箭", "rocket")),
    (("潜艇", "submarine"), ("快艇", "speedboat")),
    (("坦克", "tank"), ("战车", "chariot")),
    (("酸液", "acid"), ("碱液", "alkali")),
    (("磁体", "magnet"), ("线圈", "coil")),
    (("激酶", "kinase"), ("抗体", "antibody")),
    (("病毒", "virus"), ("细菌", "bacterium")),
    (("白鹭", "egret"), ("麻雀", "sparrow")),
    (("刺猬", "hedgehog"), ("松鼠", "squirrel")),
    (("羚羊", "antelope"), ("斑马", "zebra")),
    (("蜜蜂", "bee"), ("蝴蝶", "butterfly")),
    (("巨鲸", "whale"), ("螃蟹", "crab")),
    (("暴风", "storm"), ("寒潮", "coldfront")),
]

T5_TEST_VERBS: List[Tuple[str, str, str]] = [
    ("覆盖", "overwrote", "overwritten"),
    ("隔离", "isolated", "isolated"),
    ("唤醒", "awakened", "awakened"),
    ("替换", "replaced", "replaced"),
    ("锁定", "locked", "locked"),
    ("屏蔽", "shielded", "shielded"),
    ("吞没", "engulfed", "engulfed"),
    ("冲散", "dispersed", "dispersed"),
]

T5_CONSTRUCTIONS: Tuple[str, ...] = ("ZH_SVO", "ZH_BA", "ZH_BEI", "EN_ACT", "EN_PASS")


# ---------------------------------------------------------------------------
# Device, Safe Tokenization & #080 Lexical Surface Baseline
# ---------------------------------------------------------------------------


def resolve_probe_device(device_arg: str = "auto") -> torch.device:
    """Resolve probe compute device (`auto`: `mps -> cuda -> cpu`)."""
    if device_arg == "auto":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


def _detect_lang(text: str) -> str:
    return "zh" if _CJK_CHAR_RE.search(text) else "en"


def _remap_ids_for_vocab_limit(
    ids: List[int],
    vocab_size: int,
    pad_id: int,
) -> List[int]:
    """No-op when `vocab_size >= 8000`; folds IDs >= `vocab_size` safely for tiny synthetic tests."""
    if not ids:
        return ids
    if max(ids) < vocab_size:
        return ids
    base = min(max(257, int(pad_id) + 1), max(1, vocab_size - 1))
    span = max(1, vocab_size - base)
    out: List[int] = []
    for tid in ids:
        if tid < vocab_size and tid != pad_id:
            out.append(int(tid))
        elif tid == pad_id:
            out.append(int(pad_id) if pad_id < vocab_size else 0)
        else:
            mapped = base + ((int(tid) - base) % span)
            if mapped == pad_id:
                mapped = (mapped + 1) % vocab_size
            out.append(int(mapped))
    return out


def encode_raw_char_ids_safe(
    text: str,
    tokenizer: Any,
    max_len: int,
    vocab_size: int,
    pad_id: int,
) -> List[int]:
    raw_ids = encode_raw_char_ids(text, tokenizer, max_len=max_len, from_tail=False)
    return _remap_ids_for_vocab_limit(raw_ids, vocab_size=vocab_size, pad_id=pad_id)


def build_lex_char_bigram_vectors(texts: Sequence[str]) -> Dict[str, torch.Tensor]:
    """#080 zero-parameter surface baseline: exact L2-normalized char-1/2gram + EN word-1gram TF."""
    feat_vocab: Dict[Tuple[str, str], int] = {}
    doc_counters: List[Counter] = []

    for text in texts:
        low = text.strip().lower()
        cnt: Counter = Counter()
        non_ws = [ch for ch in low if not ch.isspace()]
        for ch in non_ws:
            key = ("c1", ch)
            if key not in feat_vocab:
                feat_vocab[key] = len(feat_vocab)
            cnt[feat_vocab[key]] += 1
        for i in range(len(non_ws) - 1):
            key = ("c2", non_ws[i] + non_ws[i + 1])
            if key not in feat_vocab:
                feat_vocab[key] = len(feat_vocab)
            cnt[feat_vocab[key]] += 1
        for w in _ASCII_WORD_RE.findall(low):
            key = ("w1", w)
            if key not in feat_vocab:
                feat_vocab[key] = len(feat_vocab)
            cnt[feat_vocab[key]] += 1
        doc_counters.append(cnt)

    dim = max(1, len(feat_vocab))
    mat = torch.zeros((len(texts), dim), dtype=torch.float32)
    for row_idx, cnt in enumerate(doc_counters):
        for col_idx, val in cnt.items():
            mat[row_idx, col_idx] = float(val)
    mat = F.normalize(mat, p=2, dim=-1, eps=1e-8)
    return {t: mat[i] for i, t in enumerate(texts)}


# ---------------------------------------------------------------------------
# Internal `holo_pooler` Dissection & Multi-Layer Backbone Extraction
# ---------------------------------------------------------------------------


def _run_slot_mixer_and_fold(
    pooler: HolographicSlotPoolerV3CUDA,
    slot_raw: torch.Tensor,
    slot_presence: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run `slot_in_norm` + cross-slot self-attention + `slot_ffn` + `holo_dict` folding."""
    bsz, k, _ = slot_raw.shape
    slot_pres_3d = slot_presence.unsqueeze(-1)
    slot_in = _mps_safe_layernorm(pooler.slot_in_norm, slot_raw).float() * slot_pres_3d

    head_dim = pooler.slot_code_dim // pooler.attn_heads
    slot_in_qkv = slot_in.to(dtype=pooler.slot_q.weight.dtype)
    q = pooler.slot_q(slot_in_qkv).view(bsz, k, pooler.attn_heads, head_dim).transpose(1, 2)
    k_t = pooler.slot_k(slot_in_qkv).view(bsz, k, pooler.attn_heads, head_dim).transpose(1, 2)
    v = pooler.slot_v(slot_in_qkv).view(bsz, k, pooler.attn_heads, head_dim).transpose(1, 2)

    logits = torch.matmul(q.float(), k_t.float().transpose(-2, -1)) / math.sqrt(float(head_dim))
    key_valid = (slot_presence > 1e-4).view(bsz, 1, 1, k)
    logits = logits.masked_fill(~key_valid, -1e9)
    probs = F.softmax(logits, dim=-1)
    attn = torch.matmul(probs, v.float())

    attn = attn.transpose(1, 2).contiguous().view(bsz, k, pooler.slot_code_dim)
    attn = pooler.slot_attn_out(attn.to(dtype=pooler.slot_attn_out.weight.dtype)).float()
    attn = attn * slot_pres_3d

    slot_h = (slot_in + pooler.slot_attn_scale.float() * attn) * slot_pres_3d
    ffn_in = _mps_safe_layernorm(pooler.slot_ffn_norm, slot_h)
    ffn_out = pooler.slot_ffn(ffn_in.to(dtype=pooler.slot_ffn[0].weight.dtype)).float()
    slot_h = (slot_h + 0.5 * ffn_out) * slot_pres_3d

    slot_normed = _mps_safe_layernorm(pooler.slot_out_norm, slot_h).float() * slot_pres_3d
    active_count = slot_presence.sum(dim=-1, keepdim=True).clamp(min=1.0)
    slot_scaled = slot_normed / torch.sqrt(active_count).unsqueeze(-1)
    holo_fold = torch.einsum(
        "bkc,kcd->bd", slot_scaled, pooler.holo_dict.float()
    ) * math.sqrt(float(pooler.num_slots))
    return slot_normed, holo_fold


def _apply_pooler_out_block(
    pooler: HolographicSlotPoolerV3CUDA,
    h_fused: torch.Tensor,
    project_sphere: bool = False,
) -> torch.Tensor:
    out_h = _mps_safe_layernorm(pooler.out_norm, h_fused)
    z_raw = pooler.out_lin(h_fused) + pooler.out_mlp(out_h)
    if project_sphere:
        return project_to_sphere(z_raw, scale_sqrt_d=True)
    return z_raw


@torch.no_grad()
def dissect_holo_pooler_batch(
    pooler: HolographicSlotPoolerV3CUDA,
    h_tokens: torch.Tensor,
    mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Dissect `HolographicSlotPoolerV3CUDA` into all internal branches and slot sets."""
    dev_type = h_tokens.device.type
    mask_f = (mask > 0).to(device=h_tokens.device, dtype=torch.float32)
    valid_len = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)

    with _fp32_autocast_ctx(dev_type):
        s_pool_f = (h_tokens.float() * mask_f.unsqueeze(-1)).sum(dim=1) / valid_len
        s_pool = s_pool_f.to(dtype=h_tokens.dtype)

        g_in = _mps_safe_layernorm(pooler.glob_norm, s_pool)
        h_glob = (pooler.glob_lin(g_in) + 0.5 * pooler.glob_mlp(g_in)).float()

        h_norm = _mps_safe_layernorm(pooler.route_norm, h_tokens)
        tok_k = pooler.route_key_proj(h_norm)
        v_tok = pooler.slot_value_proj(h_norm)

        cumsum = torch.cumsum(mask_f, dim=-1)
        token_pos = ((cumsum - 0.5) / valid_len) * mask_f

        scale = pooler.route_scale.float().clamp(min=1.0, max=20.0)
        tok_k_unit = F.normalize(tok_k.float(), p=2, dim=-1, eps=1e-8)
        slot_q_unit = F.normalize(pooler.slot_queries.float(), p=2, dim=-1, eps=1e-8)
        route_logits = scale * torch.einsum("blc,kc->blk", tok_k_unit, slot_q_unit)

        p_tok = F.softmax(route_logits, dim=-1)
        assign = p_tok * mask_f.unsqueeze(-1)
        slot_mass = assign.sum(dim=1)
        half_point = F.softplus(pooler.mass_half_point.float()).clamp(min=0.1)
        slot_presence = slot_mass / (slot_mass + half_point)

        # Token-level routing entropy & sentence-level marginal slot mass entropy
        tok_ent_per_pos = -(p_tok * torch.log(p_tok.clamp(min=1e-12))).sum(dim=-1)
        slot_routing_entropy = (tok_ent_per_pos * mask_f).sum(dim=-1) / valid_len.squeeze(-1)

        p_mass = slot_mass / valid_len
        slot_mass_entropy = -(p_mass * torch.log(p_mass.clamp(min=1e-12))).sum(dim=-1)

        denom = slot_mass.clamp(min=1e-6)
        slot_content = torch.einsum("blk,blc->bkc", assign, v_tok.float()) / denom.unsqueeze(-1)
        slot_pos = (torch.einsum("blk,bl->bk", assign, token_pos) / denom).clamp(0.0, 1.0)

        tok_pos_sin = pooler._encode_pos_sinusoid(token_pos)
        tok_pos_feat = pooler.tok_pos_proj(
            tok_pos_sin.to(dtype=pooler.tok_pos_proj.weight.dtype)
        ).float()
        slot_pos_spread = (
            torch.einsum("blk,blc->bkc", assign, tok_pos_feat) / denom.unsqueeze(-1)
        )

        slot_pos_sin = pooler._encode_pos_sinusoid(slot_pos)
        slot_pos_feat = pooler.pos_mlp(
            slot_pos_sin.to(dtype=pooler.pos_mlp[0].weight.dtype)
        ).float()

        slot_mass_feat = pooler.mass_proj(
            torch.log1p(slot_mass).unsqueeze(-1).to(dtype=pooler.mass_proj.weight.dtype)
        ).float()

        slot_raw_with_pos = slot_content + slot_pos_feat + 0.5 * slot_pos_spread + slot_mass_feat
        slot_raw_nopos = slot_content + slot_mass_feat

        slot_out_with_pos, holo_fold = _run_slot_mixer_and_fold(
            pooler, slot_raw_with_pos, slot_presence
        )
        slot_out_nopos, holo_fold_nopos = _run_slot_mixer_and_fold(
            pooler, slot_raw_nopos, slot_presence
        )

        fuse_scale = pooler.slot_fuse_scale.float()
        scaled_holo_fold = fuse_scale * holo_fold
        scaled_holo_fold_nopos = fuse_scale * holo_fold_nopos

        h_fused_full = (h_glob + scaled_holo_fold).to(dtype=pooler.out_lin.weight.dtype)
        z_god_full = _apply_pooler_out_block(
            pooler, h_fused_full, project_sphere=bool(pooler.sphere_scale)
        ).float()

        z_h_glob_only = _apply_pooler_out_block(
            pooler, h_glob.to(dtype=pooler.out_lin.weight.dtype), project_sphere=False
        ).float()
        z_holo_slots_only = _apply_pooler_out_block(
            pooler, scaled_holo_fold.to(dtype=pooler.out_lin.weight.dtype), project_sphere=False
        ).float()
        z_holo_slots_nopos = _apply_pooler_out_block(
            pooler,
            scaled_holo_fold_nopos.to(dtype=pooler.out_lin.weight.dtype),
            project_sphere=False,
        ).float()

        h_glob_norm = h_glob.norm(p=2, dim=-1)
        holo_fold_norm = holo_fold.norm(p=2, dim=-1)
        scaled_holo_norm = scaled_holo_fold.norm(p=2, dim=-1)
        slot_to_glob_ratio = scaled_holo_norm / h_glob_norm.clamp(min=1e-8)
        cos_glob_holo = F.cosine_similarity(h_glob, holo_fold, dim=-1, eps=1e-8)
        cos_glob_scaled_holo = F.cosine_similarity(h_glob, scaled_holo_fold, dim=-1, eps=1e-8)
        active_slots_gt_02 = (slot_presence > 0.2).float().sum(dim=-1)

    return {
        "z_god_full": z_god_full,
        "p1_z_god": F.normalize(z_god_full, p=2, dim=-1, eps=1e-8),
        "p1_s_pool": F.normalize(s_pool_f, p=2, dim=-1, eps=1e-8),
        "p1_h_glob_only": F.normalize(z_h_glob_only, p=2, dim=-1, eps=1e-8),
        "p1_holo_slots_only": F.normalize(z_holo_slots_only, p=2, dim=-1, eps=1e-8),
        "p1_holo_slots_nopos": F.normalize(z_holo_slots_nopos, p=2, dim=-1, eps=1e-8),
        "slot_out": slot_out_with_pos,
        "slot_out_nopos": slot_out_nopos,
        "slot_presence": slot_presence,
        "slot_pos": slot_pos,
        # Part 0 telemetry tensors (B,)
        "h_glob_norm": h_glob_norm,
        "holo_fold_norm": holo_fold_norm,
        "scaled_holo_fold_norm": scaled_holo_norm,
        "slot_to_glob_norm_ratio": slot_to_glob_ratio,
        "cos_h_glob_holo_fold": cos_glob_holo,
        "cos_h_glob_scaled_holo_fold": cos_glob_scaled_holo,
        "active_slot_count": active_slots_gt_02,
        "slot_routing_entropy": slot_routing_entropy,
        "slot_mass_entropy": slot_mass_entropy,
        "valid_len": valid_len.squeeze(-1),
    }


def extract_holo_pooler_scalars(pooler: HolographicSlotPoolerV3CUDA) -> Dict[str, float]:
    """Extract learned scalar parameters of `encoder.holo_pooler`."""
    route_raw = float(pooler.route_scale.detach().float().cpu().item())
    route_clamped = float(pooler.route_scale.detach().float().clamp(min=1.0, max=20.0).cpu().item())
    mhp_raw = float(pooler.mass_half_point.detach().float().cpu().item())
    mhp_sp = float(F.softplus(pooler.mass_half_point.detach().float()).cpu().item())
    mhp_eff = float(F.softplus(pooler.mass_half_point.detach().float()).clamp(min=0.1).cpu().item())
    attn_sc = float(pooler.slot_attn_scale.detach().float().cpu().item())
    fuse_sc = float(pooler.slot_fuse_scale.detach().float().cpu().item())
    return {
        "num_slots": int(pooler.num_slots),
        "slot_code_dim": int(pooler.slot_code_dim),
        "max_routing_entropy_ln_k": float(math.log(max(pooler.num_slots, 1))),
        "route_scale": route_raw,
        "route_scale_effective": route_clamped,
        "mass_half_point_raw": mhp_raw,
        "softplus_mass_half_point": mhp_sp,
        "softplus_mass_half_point_effective": mhp_eff,
        "slot_attn_scale": attn_sc,
        "slot_fuse_scale": fuse_sc,
    }


@torch.no_grad()
def extract_p1v3_benchmark_features(
    texts: Sequence[str],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    device: torch.device,
    max_len: int = 160,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Batch-extract all 7 representations and Part 0 telemetry across unique benchmark sentences."""
    unique_texts = list(dict.fromkeys(texts))
    pad_id = int(encoder.pad_token_id)
    vocab_size = int(encoder.vocab_size)
    seqs = [
        encode_raw_char_ids_safe(t, tokenizer, max_len=max_len, vocab_size=vocab_size, pad_id=pad_id)
        for t in unique_texts
    ]
    eff_max_len = min(max_len, max((len(s) for s in seqs), default=1))
    ids_cpu, _ = pack_id_sequences(seqs, max_len=eff_max_len, pad_id=pad_id)

    nb = device.type == "cuda"
    vec_store: Dict[str, List[torch.Tensor]] = {name: [] for name in VECTOR_REPR_NAMES}
    slot_out_list: List[torch.Tensor] = []
    slot_out_nopos_list: List[torch.Tensor] = []
    slot_pres_list: List[torch.Tensor] = []

    telem_keys = (
        "h_glob_norm",
        "holo_fold_norm",
        "scaled_holo_fold_norm",
        "slot_to_glob_norm_ratio",
        "cos_h_glob_holo_fold",
        "cos_h_glob_scaled_holo_fold",
        "active_slot_count",
        "slot_routing_entropy",
        "slot_mass_entropy",
        "valid_len",
    )
    telem_lists: Dict[str, List[torch.Tensor]] = {k: [] for k in telem_keys}
    max_parity_err = 0.0

    encoder.eval()
    for start in range(0, len(unique_texts), batch_size):
        end = min(start + batch_size, len(unique_texts))
        b_ids = ids_cpu[start:end].to(device=device, non_blocking=nb)
        b_mask = (b_ids != pad_id).to(dtype=torch.float32)

        with _fp32_autocast_ctx(device.type):
            h_tok = encoder.encode_tokens(b_ids, attention_mask=b_mask)
            dis = dissect_holo_pooler_batch(encoder.holo_pooler, h_tok, b_mask)
            if start == 0:
                ref_z = encoder.forward(b_ids, attention_mask=b_mask).float()
                err = float((dis["z_god_full"] - ref_z).abs().max().detach().cpu().item())
                max_parity_err = max(max_parity_err, err)

        for name in VECTOR_REPR_NAMES:
            vec_store[name].append(dis[name].detach().float().cpu())
        slot_out_list.append(dis["slot_out"].detach().float().cpu())
        slot_out_nopos_list.append(dis["slot_out_nopos"].detach().float().cpu())
        slot_pres_list.append(dis["slot_presence"].detach().float().cpu())
        for k in telem_keys:
            telem_lists[k].append(dis[k].detach().float().cpu())

    vectors_by_repr: Dict[str, Dict[str, torch.Tensor]] = {
        "lex_char_bigram": build_lex_char_bigram_vectors(unique_texts)
    }
    for name in VECTOR_REPR_NAMES:
        cat = torch.cat(vec_store[name], dim=0)
        vectors_by_repr[name] = {t: cat[i] for i, t in enumerate(unique_texts)}

    slot_out_cat = torch.cat(slot_out_list, dim=0)
    slot_out_nopos_cat = torch.cat(slot_out_nopos_list, dim=0)
    slot_pres_cat = torch.cat(slot_pres_list, dim=0)

    slot_sets: Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {
        "p1_slot_set_maxsim": {
            t: (slot_out_cat[i], slot_pres_cat[i]) for i, t in enumerate(unique_texts)
        },
        "p1_slot_set_maxsim_nopos": {
            t: (slot_out_nopos_cat[i], slot_pres_cat[i]) for i, t in enumerate(unique_texts)
        },
    }

    telem_cat = {k: torch.cat(v, dim=0) for k, v in telem_lists.items()}
    langs = [_detect_lang(t) for t in unique_texts]

    def _summarize_subset(indices: List[int]) -> Dict[str, Any]:
        if not indices:
            return {"count": 0}
        idx_t = torch.tensor(indices, dtype=torch.long)
        ln_k = max(math.log(max(encoder.num_slots, 1)), 1e-8)
        summary: Dict[str, Any] = {"count": len(indices)}
        for k in telem_keys:
            vals = telem_cat[k][idx_t]
            summary[f"{k}_mean"] = float(vals.mean().item())
            summary[f"{k}_std"] = float(vals.std(unbiased=False).item())
        summary["slot_routing_entropy_norm_ratio"] = float(
            summary["slot_routing_entropy_mean"] / ln_k
        )
        summary["slot_mass_entropy_norm_ratio"] = float(
            summary["slot_mass_entropy_mean"] / ln_k
        )
        return summary

    zh_idx = [i for i, lg in enumerate(langs) if lg == "zh"]
    en_idx = [i for i, lg in enumerate(langs) if lg == "en"]
    all_idx = list(range(len(unique_texts)))

    part0 = {
        "learned_scalars": extract_holo_pooler_scalars(encoder.holo_pooler),
        "dissection_parity_max_abs_err": max_parity_err,
        "zh": _summarize_subset(zh_idx),
        "en": _summarize_subset(en_idx),
        "all": _summarize_subset(all_idx),
    }

    return {
        "unique_texts": unique_texts,
        "vectors_by_repr": vectors_by_repr,
        "slot_sets": slot_sets,
        "part0": part0,
    }


# ---------------------------------------------------------------------------
# Coordinate Views: `raw`, Zero-Leakage `lang_centered`, `procrustes_loocv`
# ---------------------------------------------------------------------------


def fit_orthogonal_procrustes_fp64(
    src_en: torch.Tensor,
    tgt_zh: torch.Tensor,
) -> torch.Tensor:
    """Solve `min_{R in O(D)} ||src_en @ R - tgt_zh||_F^2` in FP64 on CPU.

    When `src_en.T @ tgt_zh` is rank-deficient (`r < D`), breaks the nullspace tie uniquely
    by choosing the minimum-chordal-distance completion `min ||R - I_D||_F^2` on the
    `(D - r)`-dimensional orthogonal complement so `R in O(D)` is deterministic and preserves
    any pre-existing alignment on unseen dimensions.
    """
    x = src_en.detach().cpu().to(dtype=torch.float64)
    y = tgt_zh.detach().cpu().to(dtype=torch.float64)
    m = x.t() @ y
    u, s, vh = torch.linalg.svd(m, full_matrices=True)
    d = m.shape[0]
    if s.numel() == 0 or float(s[0].item()) <= 1e-12:
        return torch.eye(d, dtype=torch.float64)

    tol = 1e-7 * float(s[0].item())
    r = int((s > tol).sum().item())
    if r >= d:
        return u @ vh

    u_r, u_0 = u[:, :r], u[:, r:]
    vh_r, vh_0 = vh[:r, :], vh[r:, :]
    # Maximize Tr(W^T (U_0^T V_0)) over W in O(D - r) where V_0 = vh_0^T
    null_overlap = u_0.t() @ vh_0.t()
    u_n, _, vh_n = torch.linalg.svd(null_overlap, full_matrices=True)
    w_star = u_n @ vh_n
    return (u_r @ vh_r) + (u_0 @ w_star @ vh_0)


def _collect_benchmark_family_records() -> List[Dict[str, Any]]:
    """Collect `(fam_uid, suite, zh_texts, en_texts)` across T1..T4 for LOFO language centering."""
    records: List[Dict[str, Any]] = []
    for idx, fam in enumerate(T1_XLING_ROLE_FAMILIES):
        records.append(
            {
                "fam_uid": f"T1:{idx}",
                "zh": [fam["Z_AB"], fam["Z_BA"]],
                "en": [fam["E_AB"], fam["E_BA"]],
            }
        )
    for idx, fam in enumerate(T2_VOICE_FAMILIES):
        records.append(
            {
                "fam_uid": f"T2:{idx}",
                "zh": [
                    fam["Z_act_AB"],
                    fam["Z_ba_AB"],
                    fam["Z_bei_AB"],
                    fam["Z_act_BA"],
                    fam["Z_ba_BA"],
                    fam["Z_bei_BA"],
                ],
                "en": [fam["E_pass_AB"], fam["E_pass_BA"]],
            }
        )
    for idx, fam in enumerate(T3_NEG_FAMILIES):
        records.append(
            {
                "fam_uid": f"T3:{idx}",
                "zh": [fam["Z_pos"], fam["Z_dneg"], fam["Z_neg"]],
                "en": [fam["E_pos"], fam["E_neg"]],
            }
        )
    for idx, fam in enumerate(T4_BINDING_FAMILIES):
        records.append(
            {
                "fam_uid": f"T4:{idx}",
                "zh": [
                    fam["Z_orig"],
                    fam["Z_clause_flip"],
                    fam["Z_cross_bind"],
                    fam["Z_cross_clause_flip"],
                ],
                "en": [
                    fam["E_orig"],
                    fam["E_clause_flip"],
                    fam["E_cross_bind"],
                    fam["E_cross_clause_flip"],
                ],
            }
        )
    return records


def build_lofo_centered_family_getter(
    vec_map: Dict[str, torch.Tensor],
    family_records: Sequence[Dict[str, Any]],
    ext_cal_vecs: Optional[Dict[str, torch.Tensor]] = None,
) -> Callable[[str], Callable[[str, str], float]]:
    """Build zero-leakage Leave-One-Family-Out (`LOFO`) language-centered cosine evaluator."""
    sample_vec = next(iter(vec_map.values()))
    dim = sample_vec.shape[-1]

    zh_total = torch.zeros(dim, dtype=torch.float64)
    en_total = torch.zeros(dim, dtype=torch.float64)
    zh_count = 0
    en_count = 0

    fam_sums: Dict[str, Tuple[torch.Tensor, int, torch.Tensor, int]] = {}
    for rec in family_records:
        zh_vecs = [vec_map[t].detach().cpu().to(torch.float64) for t in rec["zh"] if t in vec_map]
        en_vecs = [vec_map[t].detach().cpu().to(torch.float64) for t in rec["en"] if t in vec_map]
        z_sum = torch.stack(zh_vecs, dim=0).sum(dim=0) if zh_vecs else torch.zeros(dim, dtype=torch.float64)
        e_sum = torch.stack(en_vecs, dim=0).sum(dim=0) if en_vecs else torch.zeros(dim, dtype=torch.float64)
        fam_sums[rec["fam_uid"]] = (z_sum, len(zh_vecs), e_sum, len(en_vecs))
        zh_total += z_sum
        zh_count += len(zh_vecs)
        en_total += e_sum
        en_count += len(en_vecs)

    # Optional external bilingual calibration vectors (strictly disjoint from benchmark)
    if ext_cal_vecs is not None:
        ext_zh = ext_cal_vecs.get("zh")
        ext_en = ext_cal_vecs.get("en")
        if ext_zh is not None and ext_en is not None and ext_zh.size(0) >= 16 and ext_en.size(0) >= 16:
            zh_total = zh_total + ext_zh.to(torch.float64).sum(dim=0)
            zh_count += int(ext_zh.size(0))
            en_total = en_total + ext_en.to(torch.float64).sum(dim=0)
            en_count += int(ext_en.size(0))

    def _sim_for_family(fam_uid: str) -> Callable[[str, str], float]:
        z_sum, z_n, e_sum, e_n = fam_sums.get(
            fam_uid,
            (
                torch.zeros(dim, dtype=torch.float64),
                0,
                torch.zeros(dim, dtype=torch.float64),
                0,
            ),
        )
        rem_zh = max(1, zh_count - z_n)
        rem_en = max(1, en_count - e_n)
        mu_zh = (zh_total - z_sum) / float(rem_zh)
        mu_en = (en_total - e_sum) / float(rem_en)

        cache: Dict[str, torch.Tensor] = {}

        def _get_centered(text: str) -> torch.Tensor:
            if text not in cache:
                raw_v = vec_map[text].detach().cpu().to(torch.float64)
                mu = mu_zh if _detect_lang(text) == "zh" else mu_en
                cache[text] = F.normalize(raw_v - mu, p=2, dim=-1, eps=1e-12)
            return cache[text]

        def _sim(a: str, b: str) -> float:
            return float(torch.dot(_get_centered(a), _get_centered(b)).item())

        return _sim

    return _sim_for_family


def compute_procrustes_loocv_fold(
    vec_map: Dict[str, torch.Tensor],
    suite_families: Sequence[Dict[str, str]],
    held_out_idx: int,
    pair_keys: Sequence[Tuple[str, str]],
    zh_keys: Sequence[str],
    en_keys: Sequence[str],
) -> Tuple[Callable[[str, str], float], Dict[str, torch.Tensor]]:
    """Strict Leave-One-Family-Out centering + Orthogonal Procrustes on the `N - 1` other families.

    Returns `(sim_fn, fold_artifacts)` where `fold_artifacts` exposes `mu_zh`, `mu_en`, and `R`
    so unit tests can verify exact zero leakage from `held_out_idx`.
    """
    train_zh_vecs: List[torch.Tensor] = []
    train_en_vecs: List[torch.Tensor] = []
    for j, fam in enumerate(suite_families):
        if j == held_out_idx:
            continue
        for zk in zh_keys:
            train_zh_vecs.append(vec_map[fam[zk]].detach().cpu().to(torch.float64))
        for ek in en_keys:
            train_en_vecs.append(vec_map[fam[ek]].detach().cpu().to(torch.float64))

    mu_zh = torch.stack(train_zh_vecs, dim=0).mean(dim=0)
    mu_en = torch.stack(train_en_vecs, dim=0).mean(dim=0)

    src_en_pairs: List[torch.Tensor] = []
    tgt_zh_pairs: List[torch.Tensor] = []
    for j, fam in enumerate(suite_families):
        if j == held_out_idx:
            continue
        for ek, zk in pair_keys:
            e_c = F.normalize(
                vec_map[fam[ek]].detach().cpu().to(torch.float64) - mu_en, p=2, dim=-1, eps=1e-12
            )
            z_c = F.normalize(
                vec_map[fam[zk]].detach().cpu().to(torch.float64) - mu_zh, p=2, dim=-1, eps=1e-12
            )
            src_en_pairs.append(e_c)
            tgt_zh_pairs.append(z_c)

    r_mat = fit_orthogonal_procrustes_fp64(
        torch.stack(src_en_pairs, dim=0),
        torch.stack(tgt_zh_pairs, dim=0),
    )

    aligned_cache: Dict[str, torch.Tensor] = {}

    def _get_aligned(text: str) -> torch.Tensor:
        if text not in aligned_cache:
            v = vec_map[text].detach().cpu().to(torch.float64)
            if _detect_lang(text) == "zh":
                aligned_cache[text] = F.normalize(v - mu_zh, p=2, dim=-1, eps=1e-12)
            else:
                e_c = F.normalize(v - mu_en, p=2, dim=-1, eps=1e-12)
                aligned_cache[text] = F.normalize(e_c @ r_mat, p=2, dim=-1, eps=1e-12)
        return aligned_cache[text]

    def _sim(a: str, b: str) -> float:
        return float(torch.dot(_get_aligned(a), _get_aligned(b)).item())

    return _sim, {"mu_zh": mu_zh, "mu_en": mu_en, "R": r_mat}


def slot_set_maxsim_similarity(
    slots_a: torch.Tensor,
    pres_a: torch.Tensor,
    slots_b: torch.Tensor,
    pres_b: torch.Tensor,
    mu_a: Optional[torch.Tensor] = None,
    mu_b: Optional[torch.Tensor] = None,
) -> float:
    """Symmetric presence-weighted Chamfer / MaxSim over `(K, C)` slot representations."""
    sa = slots_a.detach().cpu().to(torch.float64)
    sb = slots_b.detach().cpu().to(torch.float64)
    pa = pres_a.detach().cpu().to(torch.float64).clamp(min=0.0)
    pb = pres_b.detach().cpu().to(torch.float64).clamp(min=0.0)

    act_a = pa > 1e-4
    act_b = pb > 1e-4
    if not bool(act_a.any()) or not bool(act_b.any()):
        return 0.0

    ua = F.normalize(sa, p=2, dim=-1, eps=1e-12)
    ub = F.normalize(sb, p=2, dim=-1, eps=1e-12)
    if mu_a is not None:
        ua = F.normalize(ua - mu_a.to(torch.float64).unsqueeze(0), p=2, dim=-1, eps=1e-12)
    if mu_b is not None:
        ub = F.normalize(ub - mu_b.to(torch.float64).unsqueeze(0), p=2, dim=-1, eps=1e-12)

    ua = torch.where(act_a.unsqueeze(-1), ua, torch.zeros_like(ua))
    ub = torch.where(act_b.unsqueeze(-1), ub, torch.zeros_like(ub))

    # Relative peak-normalized target presence prevents length inflation between 26-char EN and 7-char ZH
    pa_rel = pa / pa.max().clamp(min=1e-12)
    pb_rel = pb / pb.max().clamp(min=1e-12)
    qa = pa / pa.sum().clamp(min=1e-12)
    qb = pb / pb.sum().clamp(min=1e-12)

    cos_mat = ua @ ub.t()  # (K, K)
    ab_weighted = cos_mat * pb_rel.unsqueeze(0)
    ba_weighted = cos_mat.t() * pa_rel.unsqueeze(0)

    s_a2b = float((qa * ab_weighted.max(dim=-1).values).sum().item())
    s_b2a = float((qb * ba_weighted.max(dim=-1).values).sum().item())
    return 0.5 * (s_a2b + s_b2a)


def build_slotset_family_getter(
    slot_map: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    family_records: Sequence[Dict[str, Any]],
    centered: bool = False,
) -> Callable[[str], Callable[[str, str], float]]:
    """Build `raw` or LOFO `lang_centered` slot-set MaxSim similarity evaluator."""
    if not centered:
        pair_cache: Dict[Tuple[str, str], float] = {}

        def _raw_getter(_fam_uid: str) -> Callable[[str, str], float]:
            def _sim(a: str, b: str) -> float:
                key = (a, b) if a <= b else (b, a)
                if key not in pair_cache:
                    sa, pa = slot_map[a]
                    sb, pb = slot_map[b]
                    pair_cache[key] = slot_set_maxsim_similarity(sa, pa, sb, pb)
                return pair_cache[key]

            return _sim

        return _raw_getter

    sample_slots, _ = next(iter(slot_map.values()))
    code_dim = sample_slots.shape[-1]
    zh_vec_sum = torch.zeros(code_dim, dtype=torch.float64)
    en_vec_sum = torch.zeros(code_dim, dtype=torch.float64)
    zh_w_sum = 0.0
    en_w_sum = 0.0

    fam_slot_sums: Dict[str, Tuple[torch.Tensor, float, torch.Tensor, float]] = {}

    def _weighted_slot_sum(texts: Sequence[str]) -> Tuple[torch.Tensor, float]:
        v_acc = torch.zeros(code_dim, dtype=torch.float64)
        w_acc = 0.0
        for t in texts:
            if t not in slot_map:
                continue
            sl, pr = slot_map[t]
            u = F.normalize(sl.detach().cpu().to(torch.float64), p=2, dim=-1, eps=1e-12)
            p = pr.detach().cpu().to(torch.float64).clamp(min=0.0)
            v_acc += (u * p.unsqueeze(-1)).sum(dim=0)
            w_acc += float(p.sum().item())
        return v_acc, w_acc

    for rec in family_records:
        zv, zw = _weighted_slot_sum(rec["zh"])
        ev, ew = _weighted_slot_sum(rec["en"])
        fam_slot_sums[rec["fam_uid"]] = (zv, zw, ev, ew)
        zh_vec_sum += zv
        zh_w_sum += zw
        en_vec_sum += ev
        en_w_sum += ew

    def _centered_getter(fam_uid: str) -> Callable[[str, str], float]:
        zv, zw, ev, ew = fam_slot_sums.get(
            fam_uid,
            (
                torch.zeros(code_dim, dtype=torch.float64),
                0.0,
                torch.zeros(code_dim, dtype=torch.float64),
                0.0,
            ),
        )
        mu_zh = (zh_vec_sum - zv) / max(1e-8, zh_w_sum - zw)
        mu_en = (en_vec_sum - ev) / max(1e-8, en_w_sum - ew)

        def _sim(a: str, b: str) -> float:
            sa, pa = slot_map[a]
            sb, pb = slot_map[b]
            ma = mu_zh if _detect_lang(a) == "zh" else mu_en
            mb = mu_zh if _detect_lang(b) == "zh" else mu_en
            return slot_set_maxsim_similarity(sa, pa, sb, pb, mu_a=ma, mu_b=mb)

        return _sim

    return _centered_getter


# ---------------------------------------------------------------------------
# Suite Evaluators: T1, T2, T3, T4
# ---------------------------------------------------------------------------


def _win(pos: float, neg: float, eps: float = TIE_EPS) -> float:
    return 1.0 if (pos - neg) > eps else 0.0


def evaluate_t1_with_family_sims(
    families: Sequence[Dict[str, str]],
    family_sim_getter: Callable[[int], Callable[[str, str], float]],
) -> Dict[str, float]:
    """Evaluate `T1_xling_role` metrics across all families."""
    vs_zswap_wins: List[float] = []
    vs_zswap_margins: List[float] = []
    dir_wins: List[float] = []
    quad_wins: List[float] = []
    all4_wins: List[float] = []
    xling_margins: List[float] = []
    mono_zh_cos: List[float] = []
    mono_en_cos: List[float] = []
    xling_same_cos: List[float] = []

    for idx, fam in enumerate(families):
        sim = family_sim_getter(idx)
        z_ab, z_ba = fam["Z_AB"], fam["Z_BA"]
        e_ab, e_ba = fam["E_AB"], fam["E_BA"]

        c_zab_eab = sim(z_ab, e_ab)
        c_zab_eba = sim(z_ab, e_ba)
        c_zba_eba = sim(z_ba, e_ba)
        c_zba_eab = sim(z_ba, e_ab)

        c_eab_zab = sim(e_ab, z_ab)
        c_eab_zba = sim(e_ab, z_ba)
        c_eba_zba = sim(e_ba, z_ba)
        c_eba_zab = sim(e_ba, z_ab)

        c_zz = sim(z_ab, z_ba)
        c_ee = sim(e_ab, e_ba)

        vs_zswap_wins.append(0.5 * (_win(c_zab_eab, c_zz) + _win(c_zba_eba, c_zz)))
        vs_zswap_margins.append(0.5 * ((c_zab_eab - c_zz) + (c_zba_eba - c_zz)))

        q1 = _win(c_zab_eab, c_zab_eba)
        q2 = _win(c_zba_eba, c_zba_eab)
        q3 = _win(c_eab_zab, c_eab_zba)
        q4 = _win(c_eba_zba, c_eba_zab)
        dir_wins.extend([q1, q2, q3, q4])

        quad_wins.append(1.0 if (q1 > 0.5 and q2 > 0.5) else 0.0)
        all4_wins.append(1.0 if (q1 > 0.5 and q2 > 0.5 and q3 > 0.5 and q4 > 0.5) else 0.0)
        xling_margins.append(0.5 * ((c_zab_eab - c_zab_eba) + (c_zba_eba - c_zba_eab)))
        mono_zh_cos.append(c_zz)
        mono_en_cos.append(c_ee)
        xling_same_cos.append(0.5 * (c_zab_eab + c_zba_eba))

    n = float(max(len(families), 1))
    return {
        "num_families": len(families),
        "xling_vs_zswap_acc": sum(vs_zswap_wins) / n,
        "xling_vs_zswap_margin": sum(vs_zswap_margins) / n,
        "xling_dir_acc": sum(dir_wins) / float(max(len(dir_wins), 1)),
        "xling_4quad_acc": sum(quad_wins) / n,
        "xling_all4_strict_acc": sum(all4_wins) / n,
        "xling_margin": sum(xling_margins) / n,
        "xling_same_prop_cos": sum(xling_same_cos) / n,
        "mono_zh_ab_ba_cos": sum(mono_zh_cos) / n,
        "mono_en_ab_ba_cos": sum(mono_en_cos) / n,
    }


def evaluate_t2_with_family_sims(
    families: Sequence[Dict[str, str]],
    family_sim_getter: Callable[[int], Callable[[str, str], float]],
) -> Dict[str, float]:
    """Evaluate `T2_voice` metrics symmetrically across AB and BA."""
    pass_both_wins: List[float] = []
    pass_act_anchor_wins: List[float] = []
    pass_bei_anchor_wins: List[float] = []
    pass_margins: List[float] = []

    ba_both_wins: List[float] = []
    ba_act_anchor_wins: List[float] = []
    ba_margins: List[float] = []

    xling_act_enpass_4quad: List[float] = []
    xling_act_enpass_dir: List[float] = []
    xling_act_enpass_margins: List[float] = []

    xling_bei_enpass_4quad: List[float] = []
    xling_bei_enpass_margins: List[float] = []

    for idx, fam in enumerate(families):
        sim = family_sim_getter(idx)
        z_act_ab, z_act_ba = fam["Z_act_AB"], fam["Z_act_BA"]
        z_ba_ab, z_ba_ba = fam["Z_ba_AB"], fam["Z_ba_BA"]
        z_bei_ab, z_bei_ba = fam["Z_bei_AB"], fam["Z_bei_BA"]
        e_pass_ab, e_pass_ba = fam["E_pass_AB"], fam["E_pass_BA"]

        # 1. ZH Passive (`被`) vs Active Role-Swap (symmetric over AB and BA)
        c_act_swap = sim(z_act_ab, z_act_ba)
        c_act_bei_ab = sim(z_act_ab, z_bei_ab)
        c_bei_swap_ab = sim(z_bei_ab, z_act_ba)  # #077 trap: same surface [0,1] entity positions!

        c_act_bei_ba = sim(z_act_ba, z_bei_ba)
        c_bei_swap_ba = sim(z_bei_ba, z_act_ab)

        ab_act_w = _win(c_act_bei_ab, c_act_swap)
        ab_bei_w = _win(c_act_bei_ab, c_bei_swap_ab)
        ba_act_w = _win(c_act_bei_ba, c_act_swap)
        ba_bei_w = _win(c_act_bei_ba, c_bei_swap_ba)

        pass_act_anchor_wins.extend([ab_act_w, ba_act_w])
        pass_bei_anchor_wins.extend([ab_bei_w, ba_bei_w])
        pass_both_wins.append(
            0.5
            * (
                (1.0 if (ab_act_w > 0.5 and ab_bei_w > 0.5) else 0.0)
                + (1.0 if (ba_act_w > 0.5 and ba_bei_w > 0.5) else 0.0)
            )
        )
        pass_margins.append(
            0.25
            * (
                (c_act_bei_ab - c_act_swap)
                + (c_act_bei_ab - c_bei_swap_ab)
                + (c_act_bei_ba - c_act_swap)
                + (c_act_bei_ba - c_bei_swap_ba)
            )
        )

        # 2. ZH `把` construction vs Active Role-Swap (symmetric over AB and BA)
        c_act_ba_ab = sim(z_act_ab, z_ba_ab)
        c_ba_swap_ab = sim(z_ba_ab, z_act_ba)
        c_act_ba_ba = sim(z_act_ba, z_ba_ba)
        c_ba_swap_ba = sim(z_ba_ba, z_act_ab)

        ba_ab_w1 = _win(c_act_ba_ab, c_act_swap)
        ba_ab_w2 = _win(c_act_ba_ab, c_ba_swap_ab)
        ba_ba_w1 = _win(c_act_ba_ba, c_act_swap)
        ba_ba_w2 = _win(c_act_ba_ba, c_ba_swap_ba)
        ba_act_anchor_wins.extend([ba_ab_w1, ba_ba_w1])
        ba_both_wins.append(
            0.5
            * (
                (1.0 if (ba_ab_w1 > 0.5 and ba_ab_w2 > 0.5) else 0.0)
                + (1.0 if (ba_ba_w1 > 0.5 and ba_ba_w2 > 0.5) else 0.0)
            )
        )
        ba_margins.append(0.5 * ((c_act_ba_ab - c_act_swap) + (c_act_ba_ba - c_act_swap)))

        # 3. Cross-lingual ZH Active -> EN Passive (double stress test: language + voice inversion)
        ca_ee_ab = sim(z_act_ab, e_pass_ab)
        ca_ee_ba = sim(z_act_ab, e_pass_ba)
        cb_ee_ba = sim(z_act_ba, e_pass_ba)
        cb_ee_ab = sim(z_act_ba, e_pass_ab)
        xq1 = _win(ca_ee_ab, ca_ee_ba)
        xq2 = _win(cb_ee_ba, cb_ee_ab)
        xq3 = _win(sim(e_pass_ab, z_act_ab), sim(e_pass_ab, z_act_ba))
        xq4 = _win(sim(e_pass_ba, z_act_ba), sim(e_pass_ba, z_act_ab))
        xling_act_enpass_dir.extend([xq1, xq2, xq3, xq4])
        xling_act_enpass_4quad.append(1.0 if (xq1 > 0.5 and xq2 > 0.5) else 0.0)
        xling_act_enpass_margins.append(0.5 * ((ca_ee_ab - ca_ee_ba) + (cb_ee_ba - cb_ee_ab)))

        # Diagnostic comparison: ZH `被` Passive -> EN Passive (matched surface entity positions)
        cp_ab = sim(z_bei_ab, e_pass_ab)
        cp_ab_neg = sim(z_bei_ab, e_pass_ba)
        cp_ba = sim(z_bei_ba, e_pass_ba)
        cp_ba_neg = sim(z_bei_ba, e_pass_ab)
        xling_bei_enpass_4quad.append(
            1.0 if (_win(cp_ab, cp_ab_neg) > 0.5 and _win(cp_ba, cp_ba_neg) > 0.5) else 0.0
        )
        xling_bei_enpass_margins.append(0.5 * ((cp_ab - cp_ab_neg) + (cp_ba - cp_ba_neg)))

    n = float(max(len(families), 1))
    return {
        "num_families": len(families),
        "zh_passive_vs_actswap_acc": sum(pass_both_wins) / n,
        "zh_passive_act_anchor_acc": sum(pass_act_anchor_wins) / float(max(len(pass_act_anchor_wins), 1)),
        "zh_passive_bei_anchor_acc": sum(pass_bei_anchor_wins) / float(max(len(pass_bei_anchor_wins), 1)),
        "zh_passive_vs_actswap_margin": sum(pass_margins) / n,
        "zh_ba_vs_actswap_acc": sum(ba_act_anchor_wins) / float(max(len(ba_act_anchor_wins), 1)),
        "zh_ba_strict_both_acc": sum(ba_both_wins) / n,
        "zh_ba_vs_actswap_margin": sum(ba_margins) / n,
        "xling_act_to_enpass_4quad_acc": sum(xling_act_enpass_4quad) / n,
        "xling_act_to_enpass_dir_acc": sum(xling_act_enpass_dir) / float(max(len(xling_act_enpass_dir), 1)),
        "xling_act_to_enpass_margin": sum(xling_act_enpass_margins) / n,
        "xling_bei_to_enpass_4quad_acc": sum(xling_bei_enpass_4quad) / n,
        "xling_bei_to_enpass_margin": sum(xling_bei_enpass_margins) / n,
    }


def evaluate_t3_with_family_sims(
    families: Sequence[Dict[str, str]],
    family_sim_getter: Callable[[int], Callable[[str, str], float]],
) -> Dict[str, float]:
    """Evaluate `T3_neg` polarity & double-negation metrics."""
    dneg_wins: List[float] = []
    dneg_margins: List[float] = []
    xling_pol_4quad: List[float] = []
    xling_pol_dir: List[float] = []
    xling_pol_margins: List[float] = []
    mono_zh_pos_neg: List[float] = []
    mono_en_pos_neg: List[float] = []

    for idx, fam in enumerate(families):
        sim = family_sim_getter(idx)
        z_pos, z_dneg, z_neg = fam["Z_pos"], fam["Z_dneg"], fam["Z_neg"]
        e_pos, e_neg = fam["E_pos"], fam["E_neg"]

        c_pos_dneg = sim(z_pos, z_dneg)
        c_pos_neg = sim(z_pos, z_neg)
        dneg_wins.append(_win(c_pos_dneg, c_pos_neg))
        dneg_margins.append(c_pos_dneg - c_pos_neg)

        c_zp_ep = sim(z_pos, e_pos)
        c_zp_en = sim(z_pos, e_neg)
        c_zn_en = sim(z_neg, e_neg)
        c_zn_ep = sim(z_neg, e_pos)

        q1 = _win(c_zp_ep, c_zp_en)
        q2 = _win(c_zn_en, c_zn_ep)
        q3 = _win(sim(e_pos, z_pos), sim(e_pos, z_neg))
        q4 = _win(sim(e_neg, z_neg), sim(e_neg, z_pos))
        xling_pol_dir.extend([q1, q2, q3, q4])
        xling_pol_4quad.append(1.0 if (q1 > 0.5 and q2 > 0.5) else 0.0)
        xling_pol_margins.append(0.5 * ((c_zp_ep - c_zp_en) + (c_zn_en - c_zn_ep)))
        mono_zh_pos_neg.append(c_pos_neg)
        mono_en_pos_neg.append(sim(e_pos, e_neg))

    n = float(max(len(families), 1))
    return {
        "num_families": len(families),
        "zh_dneg_vs_sneg_acc": sum(dneg_wins) / n,
        "zh_dneg_vs_sneg_margin": sum(dneg_margins) / n,
        "xling_polarity_4quad_acc": sum(xling_pol_4quad) / n,
        "xling_polarity_dir_acc": sum(xling_pol_dir) / float(max(len(xling_pol_dir), 1)),
        "xling_polarity_margin": sum(xling_pol_margins) / n,
        "mono_zh_pos_neg_cos": sum(mono_zh_pos_neg) / n,
        "mono_en_pos_neg_cos": sum(mono_en_pos_neg) / n,
    }


def evaluate_t4_with_family_sims(
    families: Sequence[Dict[str, str]],
    family_sim_getter: Callable[[int], Callable[[str, str], float]],
) -> Dict[str, float]:
    """Evaluate `T4_binding` 2-edge graph clause-flip vs cross-binding symmetrically."""
    zh_flip_wins: List[float] = []
    zh_flip_margins: List[float] = []
    en_flip_wins: List[float] = []
    en_flip_margins: List[float] = []
    xling_bind_4quad: List[float] = []
    xling_bind_dir: List[float] = []
    xling_bind_margins: List[float] = []
    xling_cflip_4quad: List[float] = []
    xling_cflip_margins: List[float] = []

    for idx, fam in enumerate(families):
        sim = family_sim_getter(idx)
        z_o = fam["Z_orig"]
        z_cf = fam["Z_clause_flip"]
        z_xb = fam["Z_cross_bind"]
        z_xcf = fam["Z_cross_clause_flip"]

        e_o = fam["E_orig"]
        e_cf = fam["E_clause_flip"]
        e_xb = fam["E_cross_bind"]
        e_xcf = fam["E_cross_clause_flip"]

        # Symmetric ZH clause-flip vs cross-bind across both graphs (G1: orig, G2: cross_bind)
        c_zo_zcf = sim(z_o, z_cf)
        c_zo_zxb = sim(z_o, z_xb)
        c_zxb_zxcf = sim(z_xb, z_xcf)
        zh_flip_wins.append(0.5 * (_win(c_zo_zcf, c_zo_zxb) + _win(c_zxb_zxcf, c_zo_zxb)))
        zh_flip_margins.append(0.5 * ((c_zo_zcf - c_zo_zxb) + (c_zxb_zxcf - c_zo_zxb)))

        # Symmetric EN clause-flip vs cross-bind
        c_eo_ecf = sim(e_o, e_cf)
        c_eo_exb = sim(e_o, e_xb)
        c_exb_excf = sim(e_xb, e_xcf)
        en_flip_wins.append(0.5 * (_win(c_eo_ecf, c_eo_exb) + _win(c_exb_excf, c_eo_exb)))
        en_flip_margins.append(0.5 * ((c_eo_ecf - c_eo_exb) + (c_exb_excf - c_eo_exb)))

        # Cross-lingual 4-quadrant binding: (Z_orig, Z_cross_bind) <-> (E_orig, E_cross_bind)
        c_zo_eo = sim(z_o, e_o)
        c_zo_exb = sim(z_o, e_xb)
        c_zxb_exb = sim(z_xb, e_xb)
        c_zxb_eo = sim(z_xb, e_o)
        q1 = _win(c_zo_eo, c_zo_exb)
        q2 = _win(c_zxb_exb, c_zxb_eo)
        q3 = _win(sim(e_o, z_o), sim(e_o, z_xb))
        q4 = _win(sim(e_xb, z_xb), sim(e_xb, z_o))
        xling_bind_dir.extend([q1, q2, q3, q4])
        xling_bind_4quad.append(1.0 if (q1 > 0.5 and q2 > 0.5) else 0.0)
        xling_bind_margins.append(0.5 * ((c_zo_eo - c_zo_exb) + (c_zxb_exb - c_zxb_eo)))

        # Clause-flipped cross-lingual 4-quadrant stress test: Z_orig -> E_clause_flip vs E_cross_clause_flip
        cf_11 = sim(z_o, e_cf)
        cf_12 = sim(z_o, e_xcf)
        cf_22 = sim(z_xb, e_xcf)
        cf_21 = sim(z_xb, e_cf)
        xling_cflip_4quad.append(
            1.0 if (_win(cf_11, cf_12) > 0.5 and _win(cf_22, cf_21) > 0.5) else 0.0
        )
        xling_cflip_margins.append(0.5 * ((cf_11 - cf_12) + (cf_22 - cf_21)))

    n = float(max(len(families), 1))
    return {
        "num_families": len(families),
        "zh_flip_vs_cross_acc": sum(zh_flip_wins) / n,
        "zh_flip_vs_cross_margin": sum(zh_flip_margins) / n,
        "en_flip_vs_cross_acc": sum(en_flip_wins) / n,
        "en_flip_vs_cross_margin": sum(en_flip_margins) / n,
        "xling_binding_4quad_acc": sum(xling_bind_4quad) / n,
        "xling_binding_dir_acc": sum(xling_bind_dir) / float(max(len(xling_bind_dir), 1)),
        "xling_binding_margin": sum(xling_bind_margins) / n,
        "xling_binding_clauseflip_4quad_acc": sum(xling_cflip_4quad) / n,
        "xling_binding_clauseflip_margin": sum(xling_cflip_margins) / n,
    }


def evaluate_vector_map_across_views(
    vec_map: Dict[str, torch.Tensor],
    family_records: Sequence[Dict[str, Any]],
    ext_cal_vecs: Optional[Dict[str, torch.Tensor]] = None,
    suites_to_eval: Sequence[str] = ("T1", "T2", "T3", "T4"),
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Evaluate a vector representation (`vec_map`) under `raw`, `lang_centered`, `procrustes_loocv`."""
    out: Dict[str, Dict[str, Dict[str, float]]] = {s: {} for s in suites_to_eval}

    def _raw_sim(a: str, b: str) -> float:
        va = F.normalize(vec_map[a].detach().cpu().to(torch.float64), p=2, dim=-1, eps=1e-12)
        vb = F.normalize(vec_map[b].detach().cpu().to(torch.float64), p=2, dim=-1, eps=1e-12)
        return float(torch.dot(va, vb).item())

    lofo_getter = build_lofo_centered_family_getter(
        vec_map, family_records, ext_cal_vecs=ext_cal_vecs
    )

    if "T1" in suites_to_eval:
        out["T1"]["raw"] = evaluate_t1_with_family_sims(
            T1_XLING_ROLE_FAMILIES, lambda _i: _raw_sim
        )
        out["T1"]["lang_centered"] = evaluate_t1_with_family_sims(
            T1_XLING_ROLE_FAMILIES, lambda i: lofo_getter(f"T1:{i}")
        )
        t1_folds = [
            compute_procrustes_loocv_fold(
                vec_map,
                T1_XLING_ROLE_FAMILIES,
                i,
                pair_keys=(("E_AB", "Z_AB"), ("E_BA", "Z_BA")),
                zh_keys=("Z_AB", "Z_BA"),
                en_keys=("E_AB", "E_BA"),
            )[0]
            for i in range(len(T1_XLING_ROLE_FAMILIES))
        ]
        out["T1"]["procrustes_loocv"] = evaluate_t1_with_family_sims(
            T1_XLING_ROLE_FAMILIES, lambda i: t1_folds[i]
        )

    if "T2" in suites_to_eval:
        out["T2"]["raw"] = evaluate_t2_with_family_sims(
            T2_VOICE_FAMILIES, lambda _i: _raw_sim
        )
        out["T2"]["lang_centered"] = evaluate_t2_with_family_sims(
            T2_VOICE_FAMILIES, lambda i: lofo_getter(f"T2:{i}")
        )
        t2_folds = [
            compute_procrustes_loocv_fold(
                vec_map,
                T2_VOICE_FAMILIES,
                i,
                pair_keys=(
                    ("E_pass_AB", "Z_act_AB"),
                    ("E_pass_BA", "Z_act_BA"),
                    ("E_pass_AB", "Z_bei_AB"),
                    ("E_pass_BA", "Z_bei_BA"),
                ),
                zh_keys=("Z_act_AB", "Z_ba_AB", "Z_bei_AB", "Z_act_BA", "Z_ba_BA", "Z_bei_BA"),
                en_keys=("E_pass_AB", "E_pass_BA"),
            )[0]
            for i in range(len(T2_VOICE_FAMILIES))
        ]
        out["T2"]["procrustes_loocv"] = evaluate_t2_with_family_sims(
            T2_VOICE_FAMILIES, lambda i: t2_folds[i]
        )

    if "T3" in suites_to_eval:
        out["T3"]["raw"] = evaluate_t3_with_family_sims(
            T3_NEG_FAMILIES, lambda _i: _raw_sim
        )
        out["T3"]["lang_centered"] = evaluate_t3_with_family_sims(
            T3_NEG_FAMILIES, lambda i: lofo_getter(f"T3:{i}")
        )
        t3_folds = [
            compute_procrustes_loocv_fold(
                vec_map,
                T3_NEG_FAMILIES,
                i,
                pair_keys=(("E_pos", "Z_pos"), ("E_neg", "Z_neg")),
                zh_keys=("Z_pos", "Z_dneg", "Z_neg"),
                en_keys=("E_pos", "E_neg"),
            )[0]
            for i in range(len(T3_NEG_FAMILIES))
        ]
        out["T3"]["procrustes_loocv"] = evaluate_t3_with_family_sims(
            T3_NEG_FAMILIES, lambda i: t3_folds[i]
        )

    if "T4" in suites_to_eval:
        out["T4"]["raw"] = evaluate_t4_with_family_sims(
            T4_BINDING_FAMILIES, lambda _i: _raw_sim
        )
        out["T4"]["lang_centered"] = evaluate_t4_with_family_sims(
            T4_BINDING_FAMILIES, lambda i: lofo_getter(f"T4:{i}")
        )
        t4_folds = [
            compute_procrustes_loocv_fold(
                vec_map,
                T4_BINDING_FAMILIES,
                i,
                pair_keys=(
                    ("E_orig", "Z_orig"),
                    ("E_cross_bind", "Z_cross_bind"),
                    ("E_clause_flip", "Z_clause_flip"),
                    ("E_cross_clause_flip", "Z_cross_clause_flip"),
                ),
                zh_keys=("Z_orig", "Z_clause_flip", "Z_cross_bind", "Z_cross_clause_flip"),
                en_keys=("E_orig", "E_clause_flip", "E_cross_bind", "E_cross_clause_flip"),
            )[0]
            for i in range(len(T4_BINDING_FAMILIES))
        ]
        out["T4"]["procrustes_loocv"] = evaluate_t4_with_family_sims(
            T4_BINDING_FAMILIES, lambda i: t4_folds[i]
        )

    return out


# ---------------------------------------------------------------------------
# Suite T5: Multi-Layer Bilingual Token-Span Role Linear Probe (#079 Upgrade)
# ---------------------------------------------------------------------------


def _build_segmented_t5_sentence(
    construction: str,
    agent_zh: str,
    patient_zh: str,
    verb_zh: str,
    agent_en: str,
    patient_en: str,
    verb_en_act: str,
    verb_en_pass: str,
) -> List[Tuple[str, Optional[int]]]:
    """Return `[(segment_text, role_label)]` where `role_label` is `1` (Agent), `0` (Patient), or `None`."""
    if construction == "ZH_SVO":
        return [(agent_zh, 1), (f"{verb_zh}了", None), (patient_zh, 0), ("。", None)]
    if construction == "ZH_BA":
        return [(agent_zh, 1), ("把", None), (patient_zh, 0), (f"{verb_zh}了。", None)]
    if construction == "ZH_BEI":
        return [(patient_zh, 0), ("被", None), (agent_zh, 1), (f"{verb_zh}了。", None)]
    if construction == "EN_ACT":
        return [("The ", None), (agent_en, 1), (f" {verb_en_act} the ", None), (patient_en, 0), (".", None)]
    if construction == "EN_PASS":
        return [
            ("The ", None),
            (patient_en, 0),
            (f" was {verb_en_pass} by the ", None),
            (agent_en, 1),
            (".", None),
        ]
    raise ValueError(f"Unknown T5 construction: {construction}")


def build_t5_dataset(
    tokenizer: Any,
    vocab_size: int = 8000,
    pad_id: int = 256,
    max_len: int = 128,
) -> Dict[str, List[Dict[str, Any]]]:
    """Generate strictly disjoint Train & Test sentence/span items across all 5 constructions.

    Alternates `(A, B)` vs `(B, A)` across `(pair_idx + verb_idx) % 2` so EVERY single entity
    in Train and Test appears **exactly 50% as Agent (1) and 50% as Patient (0)** in every
    construction, guaranteeing zero lexical prior bias at `L0`.
    """
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "test": []}
    spec_map = {
        "train": (T5_TRAIN_ENTITY_PAIRS, T5_TRAIN_VERBS),
        "test": (T5_TEST_ENTITY_PAIRS, T5_TEST_VERBS),
    }

    for split_name, (ent_pairs, verbs) in spec_map.items():
        for pair_idx, (ent_a, ent_b) in enumerate(ent_pairs):
            for verb_idx, (v_zh, v_en_act, v_en_pass) in enumerate(verbs):
                if (pair_idx + verb_idx) % 2 == 0:
                    (ag_zh, ag_en), (pt_zh, pt_en) = ent_a, ent_b
                else:
                    (ag_zh, ag_en), (pt_zh, pt_en) = ent_b, ent_a
                prop_id = f"{split_name}_p{pair_idx:02d}_v{verb_idx:02d}"

                for construction in T5_CONSTRUCTIONS:
                    segs = _build_segmented_t5_sentence(
                        construction, ag_zh, pt_zh, v_zh, ag_en, pt_en, v_en_act, v_en_pass
                    )
                    full_ids: List[int] = []
                    spans: List[Dict[str, Any]] = []
                    text_parts: List[str] = []
                    for seg_text, role_label in segs:
                        text_parts.append(seg_text)
                        seg_raw = tokenizer.encode(seg_text, add_special_tokens=False)
                        seg_ids = _remap_ids_for_vocab_limit(
                            seg_raw, vocab_size=vocab_size, pad_id=pad_id
                        )
                        t_start = len(full_ids)
                        full_ids.extend(seg_ids)
                        t_end = len(full_ids)
                        if role_label is not None:
                            spans.append(
                                {
                                    "entity": seg_text,
                                    "role": int(role_label),
                                    "tok_start": t_start,
                                    "tok_end": t_end,
                                }
                            )
                    if len(full_ids) > max_len:
                        raise ValueError(f"T5 template exceeded max_len={max_len}: {''.join(text_parts)}")
                    splits[split_name].append(
                        {
                            "split": split_name,
                            "prop_id": prop_id,
                            "construction": construction,
                            "lang": "zh" if construction.startswith("ZH_") else "en",
                            "text": "".join(text_parts),
                            "token_ids": full_ids,
                            "spans": spans,
                        }
                    )
    return splits


@torch.no_grad()
def extract_t5_multilayer_span_features(
    t5_items: Sequence[Dict[str, Any]],
    encoder: HolographicCharEncoderV3CUDA,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Extract pooled entity-span representations for `L0..L{n_layers}`, `h_sub`, and `surface_rel_pos`."""
    n_items = len(t5_items)
    n_layers = int(encoder.n_layers)
    pad_id = int(encoder.pad_token_id)
    seqs = [it["token_ids"] for it in t5_items]
    max_l = max((len(s) for s in seqs), default=1)
    ids_cpu, lens_cpu = pack_id_sequences(seqs, max_len=max_l, pad_id=pad_id)

    layer_names = [f"L{i}" for i in range(n_layers + 1)] + ["h_sub", "surface_rel_pos"]
    span_vecs: Dict[str, List[torch.Tensor]] = {name: [] for name in layer_names}
    span_meta: List[Dict[str, Any]] = []
    nb = device.type == "cuda"
    max_l_final_parity_err = 0.0

    encoder.eval()
    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)
        b_ids = ids_cpu[start:end].to(device=device, non_blocking=nb)
        b_mask = (b_ids != pad_id).to(dtype=torch.float32)
        valid_3d = (b_mask > 0).unsqueeze(-1)

        layer_tensors: Dict[str, torch.Tensor] = {}
        with _fp32_autocast_ctx(device.type):
            h = encoder.get_normalized_embeddings(b_ids)
            layer_tensors["L0"] = torch.where(valid_3d, h, torch.zeros_like(h)).float().cpu()

            for l_idx, layer in enumerate(encoder.layers):
                h = layer(h, b_mask)
                if l_idx < n_layers - 1:
                    layer_tensors[f"L{l_idx + 1}"] = (
                        torch.where(valid_3d, h, torch.zeros_like(h)).float().cpu()
                    )

            h_final = _mps_safe_layernorm(encoder.final_ln, h)
            h_final = torch.where(valid_3d, h_final, torch.zeros_like(h_final))
            layer_tensors[f"L{n_layers}"] = h_final.float().cpu()

            if start == 0:
                ref_tok = encoder.encode_tokens(b_ids, attention_mask=b_mask)
                err = float((h_final.float() - ref_tok.float()).abs().max().detach().cpu().item())
                max_l_final_parity_err = max(max_l_final_parity_err, err)

            h_sub = encoder._project_char_subspace_from_tokens(h_final, b_mask, center=True)
            layer_tensors["h_sub"] = h_sub.float().cpu()

        for local_i, item_idx in enumerate(range(start, end)):
            item = t5_items[item_idx]
            seq_len = float(max(int(lens_cpu[item_idx].item()), 1))
            for sp in item["spans"]:
                ts, te = int(sp["tok_start"]), int(sp["tok_end"])
                for l_idx in range(n_layers + 1):
                    lname = f"L{l_idx}"
                    pooled = layer_tensors[lname][local_i, ts:te].mean(dim=0)
                    span_vecs[lname].append(F.normalize(pooled, p=2, dim=-1, eps=1e-8))
                pooled_sub = layer_tensors["h_sub"][local_i, ts:te].mean(dim=0)
                span_vecs["h_sub"].append(F.normalize(pooled_sub, p=2, dim=-1, eps=1e-8))

                # 1-D surface relative position baseline: mean((pos + 0.5) / seq_len) in [0, 1]
                mean_pos = (0.5 * float(ts + te - 1) + 0.5) / seq_len
                span_vecs["surface_rel_pos"].append(torch.tensor([mean_pos], dtype=torch.float32))

                span_meta.append(
                    {
                        "split": item["split"],
                        "prop_id": item["prop_id"],
                        "construction": item["construction"],
                        "lang": item["lang"],
                        "role": int(sp["role"]),
                        "entity": sp["entity"],
                    }
                )

    stacked = {name: torch.stack(vecs, dim=0) for name, vecs in span_vecs.items()}
    return stacked, {
        "span_meta": span_meta,
        "layer_names": layer_names,
        "final_layer_name": f"L{n_layers}",
        "encode_tokens_parity_max_abs_err": max_l_final_parity_err,
    }


def _roc_auc_binary(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Exact Mann-Whitney U ROC-AUC in FP64 without external sklearn dependency."""
    s = scores.detach().cpu().to(torch.float64).view(-1)
    y = labels.detach().cpu().to(torch.float64).view(-1)
    pos = s[y > 0.5]
    neg = s[y <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.5
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    wins = (diff > 1e-12).to(torch.float64).sum()
    ties = (diff.abs() <= 1e-12).to(torch.float64).sum()
    return float(((wins + 0.5 * ties) / float(pos.numel() * neg.numel())).item())


def fit_predict_ridge_fp64(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    ridge_lambda: float = 10.0,
) -> Dict[str, float]:
    """Closed-form L2-regularized Ridge binary classifier (`Agent=1` vs `Patient=0`) in FP64 on CPU."""
    x_tr = x_train.detach().cpu().to(torch.float64)
    y_tr = y_train.detach().cpu().to(torch.float64).view(-1)
    x_te = x_test.detach().cpu().to(torch.float64)
    y_te = y_test.detach().cpu().to(torch.float64).view(-1)

    mu_x = x_tr.mean(dim=0, keepdim=True)
    mu_y = y_tr.mean()
    xc_tr = x_tr - mu_x
    yc_tr = y_tr - mu_y

    d = x_tr.shape[1]
    reg = float(ridge_lambda) * torch.eye(d, dtype=torch.float64)
    lhs = xc_tr.t() @ xc_tr + reg
    rhs = xc_tr.t() @ yc_tr
    w = torch.linalg.solve(lhs, rhs)

    scores = mu_y + (x_te - mu_x) @ w
    preds = (scores >= 0.5).to(torch.float64)
    acc = float((preds == y_te).to(torch.float64).mean().item())
    auc = _roc_auc_binary(scores, y_te)
    return {"acc": acc, "auc": auc}


def evaluate_t5_tok_probe(
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    device: torch.device,
    ridge_lambda: float = 10.0,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Run `#079`-upgraded multi-layer token-span linear role probe across 5 bilingual splits."""
    splits_data = build_t5_dataset(
        tokenizer,
        vocab_size=int(encoder.vocab_size),
        pad_id=int(encoder.pad_token_id),
    )
    all_items = splits_data["train"] + splits_data["test"]
    span_tensors, meta_bundle = extract_t5_multilayer_span_features(
        all_items, encoder=encoder, device=device, batch_size=batch_size
    )
    span_meta = meta_bundle["span_meta"]
    labels = torch.tensor([m["role"] for m in span_meta], dtype=torch.float64)

    def _select_indices(split: str, constructions: Sequence[str]) -> torch.Tensor:
        cset = set(constructions)
        idx = [
            i
            for i, m in enumerate(span_meta)
            if m["split"] == split and m["construction"] in cset
        ]
        return torch.tensor(idx, dtype=torch.long)

    idx_tr_zh_svo = _select_indices("train", ("ZH_SVO",))
    idx_te_zh_svo = _select_indices("test", ("ZH_SVO",))
    idx_te_zh_bei = _select_indices("test", ("ZH_BEI",))
    idx_tr_zh_svo_bei = _select_indices("train", ("ZH_SVO", "ZH_BEI"))
    idx_te_zh_ba = _select_indices("test", ("ZH_BA",))

    idx_tr_en_act = _select_indices("train", ("EN_ACT",))
    idx_te_en_act = _select_indices("test", ("EN_ACT",))
    idx_te_en_pass = _select_indices("test", ("EN_PASS",))

    idx_tr_zh_all = _select_indices("train", ("ZH_SVO", "ZH_BA", "ZH_BEI"))
    idx_tr_en_all = _select_indices("train", ("EN_ACT", "EN_PASS"))
    idx_te_en_all = _select_indices("test", ("EN_ACT", "EN_PASS"))

    # Group unlabeled train sentence entity means by prop_id for unsupervised cross-lingual Procrustes
    zh_prop_indices: Dict[str, List[int]] = {}
    en_prop_indices: Dict[str, List[int]] = {}
    for i, m in enumerate(span_meta):
        if m["split"] != "train":
            continue
        if m["lang"] == "zh":
            zh_prop_indices.setdefault(m["prop_id"], []).append(i)
        else:
            en_prop_indices.setdefault(m["prop_id"], []).append(i)
    shared_train_props = sorted(set(zh_prop_indices.keys()) & set(en_prop_indices.keys()))

    n_layers = int(encoder.n_layers)
    if n_layers >= 6:
        summary_layers = ["L0", "L2", "L4", f"L{n_layers}", "h_sub", "surface_rel_pos"]
    else:
        summary_layers = [f"L{i}" for i in range(n_layers + 1)] + ["h_sub", "surface_rel_pos"]

    per_layer_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for lname in meta_bundle["layer_names"]:
        x_all = span_tensors[lname].to(torch.float64)
        dim = x_all.shape[1]
        res: Dict[str, Dict[str, float]] = {}

        res["in_ZH_SVO"] = fit_predict_ridge_fp64(
            x_all[idx_tr_zh_svo],
            labels[idx_tr_zh_svo],
            x_all[idx_te_zh_svo],
            labels[idx_te_zh_svo],
            ridge_lambda=ridge_lambda,
        )
        res["ZH_SVO_to_ZH_BEI"] = fit_predict_ridge_fp64(
            x_all[idx_tr_zh_svo],
            labels[idx_tr_zh_svo],
            x_all[idx_te_zh_bei],
            labels[idx_te_zh_bei],
            ridge_lambda=ridge_lambda,
        )
        res["ZH_SVO_BEI_to_ZH_BA"] = fit_predict_ridge_fp64(
            x_all[idx_tr_zh_svo_bei],
            labels[idx_tr_zh_svo_bei],
            x_all[idx_te_zh_ba],
            labels[idx_te_zh_ba],
            ridge_lambda=ridge_lambda,
        )
        res["in_EN_ACT"] = fit_predict_ridge_fp64(
            x_all[idx_tr_en_act],
            labels[idx_tr_en_act],
            x_all[idx_te_en_act],
            labels[idx_te_en_act],
            ridge_lambda=ridge_lambda,
        )
        res["EN_ACT_to_EN_PASS"] = fit_predict_ridge_fp64(
            x_all[idx_tr_en_act],
            labels[idx_tr_en_act],
            x_all[idx_te_en_pass],
            labels[idx_te_en_pass],
            ridge_lambda=ridge_lambda,
        )

        # Split 5a: Raw shared space ZH_ALL -> EN_ALL
        res["ZH_ALL_to_EN_ALL_raw"] = fit_predict_ridge_fp64(
            x_all[idx_tr_zh_all],
            labels[idx_tr_zh_all],
            x_all[idx_te_en_all],
            labels[idx_te_en_all],
            ridge_lambda=ridge_lambda,
        )

        # Split 5b: Unsupervised language-mean centering (using ONLY unlabeled train EN spans)
        mu_zh = x_all[idx_tr_zh_all].mean(dim=0, keepdim=True)
        mu_en = x_all[idx_tr_en_all].mean(dim=0, keepdim=True)
        x_tr_zh_c = x_all[idx_tr_zh_all] - mu_zh
        x_te_en_c = x_all[idx_te_en_all] - mu_en
        if dim > 1:
            x_tr_zh_c = F.normalize(x_tr_zh_c, p=2, dim=-1, eps=1e-12)
            x_te_en_c = F.normalize(x_te_en_c, p=2, dim=-1, eps=1e-12)
        res["ZH_ALL_to_EN_ALL_centered"] = fit_predict_ridge_fp64(
            x_tr_zh_c,
            labels[idx_tr_zh_all],
            x_te_en_c,
            labels[idx_te_en_all],
            ridge_lambda=ridge_lambda,
        )

        # Split 5c: Unsupervised role-blind proposition-bag Procrustes (zero role labels on EN!)
        if dim > 1 and shared_train_props:
            src_bag_en: List[torch.Tensor] = []
            tgt_bag_zh: List[torch.Tensor] = []
            for pid in shared_train_props:
                z_idx = torch.tensor(zh_prop_indices[pid], dtype=torch.long)
                e_idx = torch.tensor(en_prop_indices[pid], dtype=torch.long)
                # Symmetric sum over both entities + all constructions of proposition `pid`
                # cancels role assignment completely (50% Agent + 50% Patient, role-blind!).
                z_bag = F.normalize(x_all[z_idx].mean(dim=0) - mu_zh.squeeze(0), p=2, dim=-1, eps=1e-12)
                e_bag = F.normalize(x_all[e_idx].mean(dim=0) - mu_en.squeeze(0), p=2, dim=-1, eps=1e-12)
                tgt_bag_zh.append(z_bag)
                src_bag_en.append(e_bag)
            r_unsup = fit_orthogonal_procrustes_fp64(
                torch.stack(src_bag_en, dim=0),
                torch.stack(tgt_bag_zh, dim=0),
            )
            x_te_en_proc = F.normalize(x_te_en_c @ r_unsup, p=2, dim=-1, eps=1e-12)
            res["ZH_ALL_to_EN_ALL_procrustes"] = fit_predict_ridge_fp64(
                x_tr_zh_c,
                labels[idx_tr_zh_all],
                x_te_en_proc,
                labels[idx_te_en_all],
                ridge_lambda=ridge_lambda,
            )
        else:
            res["ZH_ALL_to_EN_ALL_procrustes"] = dict(res["ZH_ALL_to_EN_ALL_centered"])

        per_layer_results[lname] = res

    return {
        "ridge_lambda": float(ridge_lambda),
        "num_train_sentences": len(splits_data["train"]),
        "num_test_sentences": len(splits_data["test"]),
        "num_train_spans": sum(1 for m in span_meta if m["split"] == "train"),
        "num_test_spans": sum(1 for m in span_meta if m["split"] == "test"),
        "final_layer_name": meta_bundle["final_layer_name"],
        "summary_layers": summary_layers,
        "encode_tokens_parity_max_abs_err": meta_bundle["encode_tokens_parity_max_abs_err"],
        "per_layer": per_layer_results,
    }


# ---------------------------------------------------------------------------
# Optional External Corpus Calibration Loader
# ---------------------------------------------------------------------------


def load_optional_external_calibration_vectors(
    corpus_cal_path: Optional[str],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    device: torch.device,
    max_per_lang: int = 256,
    max_len: int = 160,
    batch_size: int = 64,
) -> Tuple[Optional[Dict[str, Dict[str, torch.Tensor]]], Dict[str, Any]]:
    """Optionally load up to `max_per_lang` ZH & EN calibration sentences from `--corpus_cal_path`."""
    if not corpus_cal_path:
        return None, {"used_external_corpus": False, "reason": "empty_path"}
    resolved = (
        corpus_cal_path
        if os.path.isabs(corpus_cal_path)
        else os.path.join(_REPO_ROOT, corpus_cal_path)
    )
    if not os.path.isfile(resolved):
        return None, {"used_external_corpus": False, "path": corpus_cal_path, "reason": "not_found"}

    zh_texts: List[str] = []
    en_texts: List[str] = []
    with open(resolved, "r", encoding="utf-8") as f:
        for line in f:
            if len(zh_texts) >= max_per_lang and len(en_texts) >= max_per_lang:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                cand = str(obj.get("target_text") or obj.get("text") or "").strip()
            except json.JSONDecodeError:
                cand = line
            if len(cand) < 6:
                continue
            if _detect_lang(cand) == "zh":
                if len(zh_texts) < max_per_lang:
                    zh_texts.append(cand)
            else:
                if len(en_texts) < max_per_lang:
                    en_texts.append(cand)

    if len(zh_texts) < 16 or len(en_texts) < 16:
        return None, {
            "used_external_corpus": False,
            "path": resolved,
            "zh_found": len(zh_texts),
            "en_found": len(en_texts),
            "reason": "insufficient_bilingual_samples_using_lofo_benchmark_pool",
        }

    bundle = extract_p1v3_benchmark_features(
        zh_texts + en_texts,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        max_len=max_len,
        batch_size=batch_size,
    )
    ext_by_repr: Dict[str, Dict[str, torch.Tensor]] = {}
    for rname in VECTOR_REPR_NAMES:
        vmap = bundle["vectors_by_repr"][rname]
        ext_by_repr[rname] = {
            "zh": torch.stack([vmap[t] for t in zh_texts], dim=0),
            "en": torch.stack([vmap[t] for t in en_texts], dim=0),
        }
    return ext_by_repr, {
        "used_external_corpus": True,
        "path": resolved,
        "zh_count": len(zh_texts),
        "en_count": len(en_texts),
    }


# ---------------------------------------------------------------------------
# Automatic Architectural Verdict & Markdown Report Builder
# ---------------------------------------------------------------------------


def build_architectural_verdict(report: Dict[str, Any]) -> Dict[str, Any]:
    """Check explicit thresholds across Part 0 + Suites T1..T5 and classify root causes."""
    part0 = report["part0_holo_anatomy"]
    suites = report["suites"]
    t1_z = suites["T1_xling_role"]["p1_z_god"]
    t2_z = suites["T2_voice"]["p1_z_god"]
    t3_z = suites["T3_neg"]["p1_z_god"]
    t4_z = suites["T4_binding"]["p1_z_god"]

    t1_slots = suites["T1_xling_role"]["p1_holo_slots_only"]["lang_centered"]
    t1_nopos = suites["T1_xling_role"]["p1_holo_slots_nopos"]["lang_centered"]
    t2_slots = suites["T2_voice"]["p1_holo_slots_only"]["lang_centered"]
    t2_nopos = suites["T2_voice"]["p1_holo_slots_nopos"]["lang_centered"]

    t5 = suites["T5_tok_probe"]
    final_l = t5["final_layer_name"]
    t5_final = t5["per_layer"][final_l]

    slot_glob_ratio = float(part0["all"]["slot_to_glob_norm_ratio_mean"])
    t1_raw_4q = float(t1_z["raw"]["xling_4quad_acc"])
    t1_cen_4q = float(t1_z["lang_centered"]["xling_4quad_acc"])
    t1_prc_4q = float(t1_z["procrustes_loocv"]["xling_4quad_acc"])
    t1_best_nolearn_4q = max(t1_raw_4q, t1_cen_4q)
    t1_vs_swap = max(
        float(t1_z["raw"]["xling_vs_zswap_acc"]),
        float(t1_z["lang_centered"]["xling_vs_zswap_acc"]),
    )

    t2_zh_pass = float(t2_z["lang_centered"]["zh_passive_vs_actswap_acc"])
    t2_xling_pass = max(
        float(t2_z["raw"]["xling_act_to_enpass_4quad_acc"]),
        float(t2_z["lang_centered"]["xling_act_to_enpass_4quad_acc"]),
    )
    t3_dneg = float(t3_z["raw"]["zh_dneg_vs_sneg_acc"])
    t3_xpol = max(
        float(t3_z["raw"]["xling_polarity_4quad_acc"]),
        float(t3_z["lang_centered"]["xling_polarity_4quad_acc"]),
    )
    t4_flip = float(t4_z["raw"]["zh_flip_vs_cross_acc"])
    t4_xbind = max(
        float(t4_z["raw"]["xling_binding_4quad_acc"]),
        float(t4_z["lang_centered"]["xling_binding_4quad_acc"]),
    )
    t4_xcflip = max(
        float(t4_z["raw"]["xling_binding_clauseflip_4quad_acc"]),
        float(t4_z["lang_centered"]["xling_binding_clauseflip_4quad_acc"]),
    )

    t5_svo_to_bei = float(t5_final["ZH_SVO_to_ZH_BEI"]["acc"])
    t5_en_act_to_pass = float(t5_final["EN_ACT_to_EN_PASS"]["acc"])
    t5_zh_to_en_best = max(
        float(t5_final["ZH_ALL_to_EN_ALL_raw"]["acc"]),
        float(t5_final["ZH_ALL_to_EN_ALL_centered"]["acc"]),
        float(t5_final["ZH_ALL_to_EN_ALL_procrustes"]["acc"]),
    )

    checks = {
        "holo_branch_non_collapsed": {
            "metric": "part0.all.slot_to_glob_norm_ratio_mean >= 0.20",
            "value": slot_glob_ratio,
            "threshold": 0.20,
            "passed": slot_glob_ratio >= 0.20,
        },
        "T1_xling_svo_4quad": {
            "metric": "max(raw, lang_centered) p1_z_god xling_4quad_acc >= 0.75",
            "value": t1_best_nolearn_4q,
            "procrustes_loocv_value": t1_prc_4q,
            "xling_vs_zswap_acc": t1_vs_swap,
            "threshold": 0.75,
            "passed": t1_best_nolearn_4q >= 0.75,
        },
        "T2_passive_voice_invariance": {
            "metric": "zh_passive_vs_actswap_acc >= 0.75 AND xling_act_to_enpass_4quad_acc >= 0.75",
            "zh_passive_vs_actswap_acc": t2_zh_pass,
            "xling_act_to_enpass_4quad_acc": t2_xling_pass,
            "threshold": 0.75,
            "passed": (t2_zh_pass >= 0.75 and t2_xling_pass >= 0.75),
        },
        "T3_double_negation_and_polarity": {
            "metric": "zh_dneg_vs_sneg_acc >= 0.75 AND xling_polarity_4quad_acc >= 0.75",
            "zh_dneg_vs_sneg_acc": t3_dneg,
            "xling_polarity_4quad_acc": t3_xpol,
            "threshold": 0.75,
            "passed": (t3_dneg >= 0.75 and t3_xpol >= 0.75),
        },
        "T4_multi_edge_clause_flip_binding": {
            "metric": "zh_flip_vs_cross_acc >= 0.75 AND xling_binding_4quad_acc >= 0.75",
            "zh_flip_vs_cross_acc": t4_flip,
            "xling_binding_4quad_acc": t4_xbind,
            "xling_binding_clauseflip_4quad_acc": t4_xcflip,
            "threshold": 0.75,
            "passed": (t4_flip >= 0.75 and t4_xbind >= 0.75),
        },
        "T5_cross_voice_and_bilingual_token_role": {
            "metric": f"{final_l} ZH_SVO->ZH_BEI >= 0.65, EN_ACT->EN_PASS >= 0.65, ZH_ALL->EN_ALL >= 0.65",
            "zh_svo_to_bei_acc": t5_svo_to_bei,
            "en_act_to_pass_acc": t5_en_act_to_pass,
            "zh_all_to_en_all_best_acc": t5_zh_to_en_best,
            "threshold": 0.65,
            "passed": (
                t5_svo_to_bei >= 0.65
                and t5_en_act_to_pass >= 0.65
                and t5_zh_to_en_best >= 0.65
            ),
        },
    }

    diagnostic_flags: List[str] = []
    slots_pos_gain_t1 = float(t1_slots["xling_4quad_acc"]) - float(t1_nopos["xling_4quad_acc"])
    slots_pos_drop_t2 = float(t2_nopos["zh_passive_vs_actswap_acc"]) - float(
        t2_slots["zh_passive_vs_actswap_acc"]
    )
    if slots_pos_gain_t1 >= 0.15 and float(t2_slots["zh_passive_vs_actswap_acc"]) < 0.50:
        diagnostic_flags.append(
            f"SURFACE_SLOT_POS_TRAP: `slot_pos` boosts canonical SVO T1 (+{slots_pos_gain_t1:.2f}) "
            f"but inverts `被` passive T2 ({t2_slots['zh_passive_vs_actswap_acc']:.2f}, "
            f"nopos delta {slots_pos_drop_t2:+.2f})."
        )
    if t4_xbind >= 0.65 and t4_flip < 0.50:
        diagnostic_flags.append(
            f"CLAUSE_OFFSET_SHORTCUT_T4: T4 cross-lingual binding ({t4_xbind:.2f}) relies on "
            f"matching `[0,1]` clause offsets while failing monolingual clause-flip ({t4_flip:.2f})."
        )
    if t1_prc_4q - t1_best_nolearn_4q >= 0.25:
        diagnostic_flags.append(
            f"ROTATED_XLING_ROLE_AXIS: Orthogonal Procrustes improves T1 4-quadrant accuracy "
            f"from {t1_best_nolearn_4q:.2f} -> {t1_prc_4q:.2f} (ZH/EN role subspaces are rotated)."
        )
    if t5_svo_to_bei < 0.50:
        diagnostic_flags.append(
            f"TOKEN_SURFACE_POS_INVERSION_079: `{final_l}` `ZH_SVO -> ZH_BEI` accuracy is "
            f"{t5_svo_to_bei:.3f} (< 0.50), confirming surface-position dominance in token states."
        )

    core_keys = (
        "T1_xling_svo_4quad",
        "T2_passive_voice_invariance",
        "T3_double_negation_and_polarity",
        "T4_multi_edge_clause_flip_binding",
        "T5_cross_voice_and_bilingual_token_role",
    )
    num_passed = sum(1 for k in core_keys if checks[k]["passed"])
    if num_passed == len(core_keys):
        overall = "PASS_CHOMSKY_PROPOSITION_INVARIANT"
    elif checks["T1_xling_svo_4quad"]["passed"] and (
        not checks["T2_passive_voice_invariance"]["passed"]
        or not checks["T4_multi_edge_clause_flip_binding"]["passed"]
    ):
        overall = "PARTIAL_SURFACE_ORDER_SENSITIVE_NOT_SYNTAX_INVARIANT"
    elif num_passed >= 2:
        overall = "PARTIAL_MIXED_COMPOSITIONAL_SIGNAL"
    else:
        overall = "FAIL_SURFACE_AND_LEXICAL_BAG_DOMINATED"

    return {
        "overall_verdict": overall,
        "core_checks_passed": num_passed,
        "core_checks_total": len(core_keys),
        "checks": checks,
        "diagnostic_flags": diagnostic_flags,
    }


def _pct(v: float) -> str:
    return f"{100.0 * float(v):.1f}%"


def _f3(v: float) -> str:
    return f"{float(v):.3f}"


def _sf3(v: float) -> str:
    return f"{float(v):+.3f}"


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render crisp, information-dense Markdown report for Part 0 + Suites T1..T5 + Verdict."""
    lines: List[str] = []
    meta = report["meta"]
    p0 = report["part0_holo_anatomy"]
    sc = p0["learned_scalars"]
    verdict = report["verdict"]
    suites = report["suites"]

    lines.append("# P1 v3 Cross-Lingual Proposition & Syntax Invariance Probe (#132)")
    lines.append("")
    lines.append(
        f"- **Checkpoint**: `{meta['ckpt_path']}` (step `{meta['global_step']}`, "
        f"device `{meta['device']}`, elapsed `{meta['elapsed_sec']:.2f}s`)"
    )
    lines.append(
        f"- **Architecture**: `d_model={meta['arch_config']['d_model']}`, "
        f"`z_dim={meta['arch_config']['z_dim']}`, `n_layers={meta['arch_config']['n_layers']}`, "
        f"`num_slots={meta['arch_config']['num_slots']}`, "
        f"`slot_code_dim={meta['arch_config']['slot_code_dim']}`"
    )
    lines.append(
        f"- **Dissection Parity**: `holo_pooler` max abs err `{p0['dissection_parity_max_abs_err']:.2e}`, "
        f"`encode_tokens` max abs err `{suites['T5_tok_probe']['encode_tokens_parity_max_abs_err']:.2e}`"
    )
    lines.append(
        f"- **Automatic Verdict**: **`{verdict['overall_verdict']}`** "
        f"(`{verdict['core_checks_passed']}/{verdict['core_checks_total']}` core invariance gates passed)"
    )
    lines.append("")

    # Verdict Gate Table
    lines.append("## Automatic Architectural Verdict Summary")
    lines.append("")
    lines.append("| Gate | Rule / Threshold | Observed (`p1_z_god` / Final Layer) | Status |")
    lines.append("|---|---|---|---|")
    chk = verdict["checks"]
    lines.append(
        f"| `V1_holo_activity` | `slot_to_glob_norm_ratio >= 0.20` | "
        f"`{_f3(chk['holo_branch_non_collapsed']['value'])}` | "
        f"{'PASS' if chk['holo_branch_non_collapsed']['passed'] else 'FAIL'} |"
    )
    lines.append(
        f"| `V2_T1_xling_role` | `xling_4quad_acc >= 75.0%` | "
        f"`{_pct(chk['T1_xling_svo_4quad']['value'])}` "
        f"(Procrustes `{_pct(chk['T1_xling_svo_4quad']['procrustes_loocv_value'])}`, "
        f"vs-Zswap `{_pct(chk['T1_xling_svo_4quad']['xling_vs_zswap_acc'])}`) | "
        f"{'PASS' if chk['T1_xling_svo_4quad']['passed'] else 'FAIL'} |"
    )
    lines.append(
        f"| `V3_T2_voice_inv` | `zh_passive >= 75%` & `xling_act->enpass >= 75%` | "
        f"ZH-Bei `{_pct(chk['T2_passive_voice_invariance']['zh_passive_vs_actswap_acc'])}`, "
        f"ZH-Act->EN-Pass `{_pct(chk['T2_passive_voice_invariance']['xling_act_to_enpass_4quad_acc'])}` | "
        f"{'PASS' if chk['T2_passive_voice_invariance']['passed'] else 'FAIL'} |"
    )
    lines.append(
        f"| `V4_T3_polarity` | `zh_dneg >= 75%` & `xling_polarity >= 75%` | "
        f"ZH-DNeg `{_pct(chk['T3_double_negation_and_polarity']['zh_dneg_vs_sneg_acc'])}`, "
        f"XLing-Pol `{_pct(chk['T3_double_negation_and_polarity']['xling_polarity_4quad_acc'])}` | "
        f"{'PASS' if chk['T3_double_negation_and_polarity']['passed'] else 'FAIL'} |"
    )
    lines.append(
        f"| `V5_T4_2hop_bind` | `zh_flip_vs_cross >= 75%` & `xling_bind >= 75%` | "
        f"ZH-Flip `{_pct(chk['T4_multi_edge_clause_flip_binding']['zh_flip_vs_cross_acc'])}`, "
        f"XLing-Bind `{_pct(chk['T4_multi_edge_clause_flip_binding']['xling_binding_4quad_acc'])}` "
        f"(ClauseFlip `{_pct(chk['T4_multi_edge_clause_flip_binding']['xling_binding_clauseflip_4quad_acc'])}`) | "
        f"{'PASS' if chk['T4_multi_edge_clause_flip_binding']['passed'] else 'FAIL'} |"
    )
    lines.append(
        f"| `V6_T5_tok_role` | `SVO->BEI`, `ACT->PASS`, `ZH->EN >= 65%` | "
        f"SVO->BEI `{_pct(chk['T5_cross_voice_and_bilingual_token_role']['zh_svo_to_bei_acc'])}`, "
        f"ACT->PASS `{_pct(chk['T5_cross_voice_and_bilingual_token_role']['en_act_to_pass_acc'])}`, "
        f"ZH->EN `{_pct(chk['T5_cross_voice_and_bilingual_token_role']['zh_all_to_en_all_best_acc'])}` | "
        f"{'PASS' if chk['T5_cross_voice_and_bilingual_token_role']['passed'] else 'FAIL'} |"
    )
    lines.append("")
    if verdict["diagnostic_flags"]:
        lines.append("### Diagnostic Flags")
        for flg in verdict["diagnostic_flags"]:
            lines.append(f"- {flg}")
        lines.append("")

    # Part 0
    lines.append("## Part 0: Internal `holo_pooler` Anatomy Telemetry")
    lines.append("")
    lines.append(
        f"- **Learned Scalars**: `route_scale={sc['route_scale']:.4f}` "
        f"(eff `{sc['route_scale_effective']:.4f}`), "
        f"`softplus(mass_half_point)={sc['softplus_mass_half_point']:.4f}` "
        f"(eff `{sc['softplus_mass_half_point_effective']:.4f}`), "
        f"`slot_attn_scale={sc['slot_attn_scale']:.4f}`, "
        f"`slot_fuse_scale={sc['slot_fuse_scale']:.4f}`, "
        f"`ln(K)={sc['max_routing_entropy_ln_k']:.3f}`"
    )
    lines.append("")
    lines.append(
        "| Subset | N | `||h_glob||_2` | `||s_fuse * holo||_2` | `slot/glob` Ratio | "
        "`cos(h_glob, holo)` | Active Slots (`p>0.2`) | Token Route Ent (`H/lnK`) | Slot Mass Ent (`H/lnK`) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, label in (("zh", "ZH"), ("en", "EN"), ("all", "ALL")):
        sub = p0[key]
        lines.append(
            f"| `{label}` | {sub['count']} | {_f3(sub['h_glob_norm_mean'])} | "
            f"{_f3(sub['scaled_holo_fold_norm_mean'])} | {_f3(sub['slot_to_glob_norm_ratio_mean'])} | "
            f"{_sf3(sub['cos_h_glob_holo_fold_mean'])} | {_f3(sub['active_slot_count_mean'])} | "
            f"{_f3(sub['slot_routing_entropy_mean'])} (`{_pct(sub['slot_routing_entropy_norm_ratio'])}`) | "
            f"{_f3(sub['slot_mass_entropy_mean'])} (`{_pct(sub['slot_mass_entropy_norm_ratio'])}`) |"
        )
    lines.append("")

    # T1 Table
    lines.append("## Suite T1: Cross-Lingual Transitive Role Alignment (`T1_xling_role`, 24 Families = 96 Sents)")
    lines.append("")
    lines.append(
        "| Representation | View | `xling_vs_zswap` | `xling_dir_acc` | `xling_4quad_acc` | "
        "`Delta_xling` | `mono_zh_cos` | `mono_en_cos` |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for rname in ALL_REPR_NAMES:
        for view, m in suites["T1_xling_role"][rname].items():
            lines.append(
                f"| `{rname}` | `{view}` | {_pct(m['xling_vs_zswap_acc'])} | "
                f"{_pct(m['xling_dir_acc'])} | **{_pct(m['xling_4quad_acc'])}** | "
                f"`{_sf3(m['xling_margin'])}` | {_f3(m['mono_zh_ab_ba_cos'])} | "
                f"{_f3(m['mono_en_ab_ba_cos'])} |"
            )
    lines.append("")

    # T2 Table
    lines.append("## Suite T2: Active / `把` / `被` / EN-Passive Voice Invariance (`T2_voice`, 16 Families = 128 Sents)")
    lines.append("")
    lines.append(
        "| Representation | View | `zh_passive_vs_actswap` (`Bei` Anchor) | `zh_ba_vs_actswap` | "
        "`xling_act->enpass_4q` | `Delta_act->enpass` | `xling_bei->enpass_4q` |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for rname in ALL_REPR_NAMES:
        for view, m in suites["T2_voice"][rname].items():
            lines.append(
                f"| `{rname}` | `{view}` | **{_pct(m['zh_passive_vs_actswap_acc'])}** "
                f"(`{_pct(m['zh_passive_bei_anchor_acc'])}`) | {_pct(m['zh_ba_vs_actswap_acc'])} | "
                f"**{_pct(m['xling_act_to_enpass_4quad_acc'])}** | "
                f"`{_sf3(m['xling_act_to_enpass_margin'])}` | "
                f"{_pct(m['xling_bei_to_enpass_4quad_acc'])} |"
            )
    lines.append("")

    # T3 Table
    lines.append("## Suite T3: Polarity & Double Negation (`T3_neg`, 16 Families = 80 Sents)")
    lines.append("")
    lines.append(
        "| Representation | View | `zh_dneg_vs_sneg_acc` | `Delta_dneg` | "
        "`xling_polarity_4quad` | `Delta_polarity` | `mono_zh_pos_neg` | `mono_en_pos_neg` |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for rname in ALL_REPR_NAMES:
        for view, m in suites["T3_neg"][rname].items():
            lines.append(
                f"| `{rname}` | `{view}` | **{_pct(m['zh_dneg_vs_sneg_acc'])}** | "
                f"`{_sf3(m['zh_dneg_vs_sneg_margin'])}` | "
                f"**{_pct(m['xling_polarity_4quad_acc'])}** | "
                f"`{_sf3(m['xling_polarity_margin'])}` | "
                f"{_f3(m['mono_zh_pos_neg_cos'])} | {_f3(m['mono_en_pos_neg_cos'])} |"
            )
    lines.append("")

    # T4 Table
    lines.append("## Suite T4: 2-Edge Graph Multi-Entity Binding (`T4_binding`, 16 Families = 128 Sents)")
    lines.append("")
    lines.append(
        "| Representation | View | `zh_flip_vs_cross` | `en_flip_vs_cross` | "
        "`xling_binding_4quad` | `Delta_xbind` | `xling_clauseflip_4quad` |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for rname in ALL_REPR_NAMES:
        for view, m in suites["T4_binding"][rname].items():
            lines.append(
                f"| `{rname}` | `{view}` | **{_pct(m['zh_flip_vs_cross_acc'])}** | "
                f"{_pct(m['en_flip_vs_cross_acc'])} | "
                f"**{_pct(m['xling_binding_4quad_acc'])}** | "
                f"`{_sf3(m['xling_binding_margin'])}` | "
                f"{_pct(m['xling_binding_clauseflip_4quad_acc'])} |"
            )
    lines.append("")

    # T5 Table
    t5 = suites["T5_tok_probe"]
    lines.append(
        "## Suite T5: Token-Level Agent/Patient Linear Role Probe (`T5_tok_probe`, Zero-Overlap Vocab, Ridge `lambda=10.0`)"
    )
    lines.append("")
    lines.append(
        "| Layer / Feature | `in_ZH_SVO` (Acc/AUC) | `ZH_SVO->ZH_BEI` | `ZH_SVO+BEI->ZH_BA` | "
        "`EN_ACT->EN_PASS` | `ZH_ALL->EN_ALL` (raw) | `ZH_ALL->EN_ALL` (ctr) | `ZH_ALL->EN_ALL` (Procrustes) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for lname in t5["summary_layers"]:
        lr = t5["per_layer"][lname]

        def _cell(split_key: str) -> str:
            return f"{_pct(lr[split_key]['acc'])} / {_f3(lr[split_key]['auc'])}"

        lines.append(
            f"| `{lname}` | {_cell('in_ZH_SVO')} | **{_cell('ZH_SVO_to_ZH_BEI')}** | "
            f"{_cell('ZH_SVO_BEI_to_ZH_BA')} | **{_cell('EN_ACT_to_EN_PASS')}** | "
            f"{_cell('ZH_ALL_to_EN_ALL_raw')} | {_cell('ZH_ALL_to_EN_ALL_centered')} | "
            f"**{_cell('ZH_ALL_to_EN_ALL_procrustes')}** |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# End-to-End Orchestrator & CLI Entrypoint
# ---------------------------------------------------------------------------


def collect_all_t1_to_t4_texts() -> List[str]:
    texts: List[str] = []
    for fam in T1_XLING_ROLE_FAMILIES:
        texts.extend([fam["Z_AB"], fam["Z_BA"], fam["E_AB"], fam["E_BA"]])
    for fam in T2_VOICE_FAMILIES:
        texts.extend(
            [
                fam["Z_act_AB"],
                fam["Z_ba_AB"],
                fam["Z_bei_AB"],
                fam["Z_act_BA"],
                fam["Z_ba_BA"],
                fam["Z_bei_BA"],
                fam["E_pass_AB"],
                fam["E_pass_BA"],
            ]
        )
    for fam in T3_NEG_FAMILIES:
        texts.extend([fam["Z_pos"], fam["Z_dneg"], fam["Z_neg"], fam["E_pos"], fam["E_neg"]])
    for fam in T4_BINDING_FAMILIES:
        texts.extend(
            [
                fam["Z_orig"],
                fam["Z_clause_flip"],
                fam["Z_cross_bind"],
                fam["Z_cross_clause_flip"],
                fam["E_orig"],
                fam["E_clause_flip"],
                fam["E_cross_bind"],
                fam["E_cross_clause_flip"],
            ]
        )
    return list(dict.fromkeys(texts))


def run_full_probe(
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    device: torch.device,
    out_dir: Optional[str] = None,
    ckpt_path: str = "synthetic_in_memory",
    global_step: int = 0,
    corpus_cal_path: Optional[str] = "scratch/corpus_planb_50k.jsonl",
    max_cal_per_lang: int = 256,
    max_len: int = 160,
    batch_size: int = 64,
    ridge_lambda: float = 10.0,
) -> Dict[str, Any]:
    """Run Part 0 + Suites T1..T5 end-to-end and write `p1v3_xling_probe_report.{json,md}`."""
    t0 = time.time()
    encoder = encoder.float().to(device).eval()

    all_texts = collect_all_t1_to_t4_texts()
    feat_bundle = extract_p1v3_benchmark_features(
        all_texts,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        max_len=max_len,
        batch_size=batch_size,
    )
    ext_cal_by_repr, cal_meta = load_optional_external_calibration_vectors(
        corpus_cal_path=corpus_cal_path,
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        max_per_lang=max_cal_per_lang,
        max_len=max_len,
        batch_size=batch_size,
    )

    family_records = _collect_benchmark_family_records()
    t1_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    t2_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    t3_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    t4_results: Dict[str, Dict[str, Dict[str, float]]] = {}

    # 1. Surface baseline `lex_char_bigram` (`raw` view)
    lex_map = feat_bundle["vectors_by_repr"]["lex_char_bigram"]

    def _lex_sim(a: str, b: str) -> float:
        return float(torch.dot(lex_map[a].to(torch.float64), lex_map[b].to(torch.float64)).item())

    t1_results["lex_char_bigram"] = {
        "raw": evaluate_t1_with_family_sims(T1_XLING_ROLE_FAMILIES, lambda _i: _lex_sim)
    }
    t2_results["lex_char_bigram"] = {
        "raw": evaluate_t2_with_family_sims(T2_VOICE_FAMILIES, lambda _i: _lex_sim)
    }
    t3_results["lex_char_bigram"] = {
        "raw": evaluate_t3_with_family_sims(T3_NEG_FAMILIES, lambda _i: _lex_sim)
    }
    t4_results["lex_char_bigram"] = {
        "raw": evaluate_t4_with_family_sims(T4_BINDING_FAMILIES, lambda _i: _lex_sim)
    }

    # 2..6. Dense `P1 v3` vector representations across `raw`, `lang_centered`, `procrustes_loocv`
    for rname in VECTOR_REPR_NAMES:
        vmap = feat_bundle["vectors_by_repr"][rname]
        ext_vecs = ext_cal_by_repr.get(rname) if ext_cal_by_repr is not None else None
        ev = evaluate_vector_map_across_views(
            vmap, family_records=family_records, ext_cal_vecs=ext_vecs
        )
        t1_results[rname] = ev["T1"]
        t2_results[rname] = ev["T2"]
        t3_results[rname] = ev["T3"]
        t4_results[rname] = ev["T4"]

    # 7. Unfolded slot-set MaxSim (`with slot_pos` and `without slot_pos`) across `raw`, `lang_centered`
    for sname in SLOT_SET_REPR_NAMES:
        smap = feat_bundle["slot_sets"][sname]
        t1_results[sname] = {}
        t2_results[sname] = {}
        t3_results[sname] = {}
        t4_results[sname] = {}
        for view in COORDINATE_VIEWS_SLOTSET:
            is_ctr = view == "lang_centered"
            s_getter = build_slotset_family_getter(smap, family_records, centered=is_ctr)
            t1_results[sname][view] = evaluate_t1_with_family_sims(
                T1_XLING_ROLE_FAMILIES, lambda i, g=s_getter: g(f"T1:{i}")
            )
            t2_results[sname][view] = evaluate_t2_with_family_sims(
                T2_VOICE_FAMILIES, lambda i, g=s_getter: g(f"T2:{i}")
            )
            t3_results[sname][view] = evaluate_t3_with_family_sims(
                T3_NEG_FAMILIES, lambda i, g=s_getter: g(f"T3:{i}")
            )
            t4_results[sname][view] = evaluate_t4_with_family_sims(
                T4_BINDING_FAMILIES, lambda i, g=s_getter: g(f"T4:{i}")
            )

    # Suite T5: Token-level multi-layer bilingual linear role probe
    t5_results = evaluate_t5_tok_probe(
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        ridge_lambda=ridge_lambda,
        batch_size=max(batch_size, 128),
    )

    elapsed = time.time() - t0
    report: Dict[str, Any] = {
        "meta": {
            "probe_id": "p1v3_crosslingual_proposition_probe_132",
            "ckpt_path": ckpt_path,
            "global_step": int(global_step),
            "device": str(device),
            "arch_config": encoder.get_config(),
            "num_unique_t1_to_t4_sentences": len(all_texts),
            "calibration": cal_meta,
            "elapsed_sec": float(elapsed),
        },
        "part0_holo_anatomy": feat_bundle["part0"],
        "suites": {
            "T1_xling_role": t1_results,
            "T2_voice": t2_results,
            "T3_neg": t3_results,
            "T4_binding": t4_results,
            "T5_tok_probe": t5_results,
        },
    }
    report["verdict"] = build_architectural_verdict(report)
    md_text = render_markdown_report(report)

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        json_path = os.path.join(out_dir, "p1v3_xling_probe_report.json")
        md_path = os.path.join(out_dir, "p1v3_xling_probe_report.md")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_text)
        report["meta"]["report_json_path"] = json_path
        report["meta"]["report_md_path"] = md_path

    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1 v3 Cross-Lingual Proposition & Syntax Invariance Probe (#132)."
    )
    parser.add_argument(
        "--p1_ckpt",
        type=str,
        default="checkpoints/p1_v3/charencoder_pt_v3_best",
        help="Path to frozen Phase 1 v3 checkpoint directory or compact .pt bundle.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device (`auto` resolves `mps -> cuda -> cpu`).",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="experiments/zgod_chomsky_129/results/p1v3_xling_probe_132",
        help="Directory to write `p1v3_xling_probe_report.json` and `.md`.",
    )
    parser.add_argument(
        "--corpus_cal_path",
        type=str,
        default="scratch/corpus_planb_50k.jsonl",
        help="Optional external bilingual corpus JSONL for background language centering.",
    )
    parser.add_argument("--max_cal_per_lang", type=int, default=256)
    parser.add_argument("--max_len", type=int, default=160)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--ridge_lambda", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--synthetic_tiny",
        action="store_true",
        help="Run with a tiny synthetic `HolographicCharEncoderV3CUDA` instead of loading `--p1_ckpt`.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    set_seed(args.seed)
    device = resolve_probe_device(args.device)
    tokenizer = CharTokenizer()

    if args.synthetic_tiny:
        encoder = HolographicCharEncoderV3CUDA(
            vocab_size=512,
            d_model=64,
            n_heads=4,
            n_layers=2,
            z_dim=64,
            d_sub=16,
            num_slots=8,
            slot_code_dim=16,
        ).eval()
        ckpt_desc = "synthetic_tiny_v3"
        step = 0
    else:
        bundle = load_frozen_phase1_v3_encoder(args.p1_ckpt, device=device)
        encoder = bundle["encoder"]
        ckpt_desc = str(bundle["ckpt_path"])
        step = int(bundle["global_step"])

    report = run_full_probe(
        encoder=encoder,
        tokenizer=tokenizer,
        device=device,
        out_dir=args.out_dir,
        ckpt_path=ckpt_desc,
        global_step=step,
        corpus_cal_path=args.corpus_cal_path,
        max_cal_per_lang=args.max_cal_per_lang,
        max_len=args.max_len,
        batch_size=args.batch_size,
        ridge_lambda=args.ridge_lambda,
    )
    verdict = report["verdict"]
    print(
        f"[P1 v3 Probe #132] Done in {report['meta']['elapsed_sec']:.2f}s on {device} | "
        f"Verdict={verdict['overall_verdict']} "
        f"({verdict['core_checks_passed']}/{verdict['core_checks_total']} gates) | "
        f"Out={args.out_dir}",
        flush=True,
    )
    return report


if __name__ == "__main__":
    main()
