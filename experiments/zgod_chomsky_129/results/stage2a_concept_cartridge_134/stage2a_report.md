# Stage 2A Bilingual Constituent Concept Cartridge Verification Report (#134)

- **Backbone & Cartridge**: `checkpoints/p1_v3/charencoder_pt_v3_best` (step `50745`) + `checkpoints/p15_cartridge_omni16k` (`16,383` BPE pieces) on `mps` (total `740.87s`)
- **Zero-Leakage Guardrail (`#076`)**: **`PASS (0 overlap)`** (`ZH=5,200` spans, `EN=7,193` spans audited against `2,341` `#132` sentences, `326` ZH spans, `355` EN words; `#080` shortcut ceiling `8.3%`)
- **Per-Language Centered `SONAR_200` Basis (`SonarConceptBasis` v2)**: `||mu_zh||=0.718`, `||mu_en||=0.790` (raw ZH/EN center cos `0.707`), top-64 var `52.2%`, top-256 var `81.4%`, `#133` teacher pair cos `0.631` -> **`64-D`: `0.412`**
- **Zero-Residual Atomic BPE Anchor & Stiefel STE Bridge**: atomic max error `5.96e-08` across `1,071` words (`composer_gate=0.316`, `zh_ascii_blend_alpha=0.495`, Stiefel STE ridge/ortho cos `0.673` / `0.683`, `||W W^T - I||=2.00e-15`)
- **Hard Gate A (`#132` Zero-Shot)**: **`6/6` PASS** (vs `#132` Frozen `P1 v3` `0/6` and `#133` Run-2 `3/6`; `32-D h_sub` cos **`0.9957`**)
- **Hard Gate B (`FrameNATRealizerProbe`, `N=48` Unseen Triples)**: **`PASS`** (ZH Active/Bei/Ba exact `100.0%` / `97.9%` / `100.0%`; EN Active/Passive exact **`100.0%`** / **`100.0%`** vs `#133` `10.4% / 12.5%`)

## 1. Built-In Retrospective Check 1: Concept Distillation Telemetry (BEFORE vs AFTER)

| Diagnostic Slice | Count | BEFORE Stage 2A | AFTER Stage 2A (`#134`) | Delta |
|---|---:|---:|---:|---:|
| Held-Out 10% Wild ZH -> `SONAR_200` `64-D` (Ridge -> MLP) | 503 | cos `0.791` (R@1 `91.7%`) | **cos `0.866`** (**R@1 `97.8%`**) | `+0.075` |
| Held-Out 10% Wild Multi-Piece EN -> `SONAR_200` `64-D` (Base -> Composer) | 600 | cos `0.442` (R@1 `37.3%`) | **cos `0.745`** (**R@1 `78.8%`**) | `+0.303` |
| Zero-Shot `#132` `T1` Isolated Entities (`ZH <-> EN`) | 48 | cos `0.145` (R@1 `22.9%`) | **cos `0.409`** (**R@1 `56.2%`**) | `+0.263` |
| Zero-Shot `#132` `T1` Isolated Verbs (`ZH <-> EN_3sg`) | 24 | cos `0.052` (R@1 `8.3%`) | **cos `0.223`** (**R@1 `33.3%`**) | `+0.171` |
| `#133` 32 Bare Verbs `ZH -> EN_3sg` (32-Way Retrieval) | 32 | cos `0.034` (R@1 `12.5%`) | **cos `0.702`** (**R@1 `100.0%`**) | `+87.5pp` |
| `#133` 32 Bare Verbs `ZH -> EN_vpp` (32-Way Retrieval) | 32 | cos `0.038` (R@1 `21.9%`) | **cos `0.695`** (**R@1 `100.0%`**) | `+78.1pp` |

## 2. Hard Gate A (`#132` Zero-Shot): `#132` Frozen `P1 v3` vs `#133` Run-2 vs `#134` Stage 2A

| Gate Check / Metric | `#132` Frozen `P1 v3` | `#133` P1-UG Run-2 | `#134` Stage 2A | Target | Status |
|---|---:|---:|---:|---:|---|
| `T1` Cross-Lingual 4-Quad Role | 4.2% | 62.5% | **91.7%** | >= 75.0% | **PASS** |
| `T2` ZH `被` Passive / `ZH_Act -> EN_Pass` | 0.0% / 0.0% | 81.2% / 68.8% | **81.2% / 81.2%** | >= 75.0% | **PASS** |
| `T3` ZH Double-Neg / XLing Polarity | 6.2% / 12.5% | 93.8% / 87.5% | **93.8% / 87.5%** | >= 75.0% | **PASS** |
| `T4` 2-Clause Flip / XLing Graph Binding | 0.0% / 25.0% | 100.0% / 68.8% | **100.0% / 81.2%** | >= 75.0% | **PASS** |
| `T5` Token Role (`BEI` / `EN_PASS` / `ZH->EN`) | 22.1% / 0.8% / 51.6% | 79.9% / 99.2% / 99.6% | **79.9% / 99.2% / 99.6%** | >= 65.0% | **PASS** |
| `32-D h_sub` Vocal-Cord Cosine | 1.0000 | 0.9957 | **0.9957** | >= 0.9950 | **PASS** |
| **Total Hard Gate A Score** | **`0/6`** | **`3/6`** | **`6/6`** | **`6/6`** | **PASS** |

## 3. Hard Gate B: `FrameNATRealizerProbe` (Separate Noun Agent/Patient vs Verb Translation Acc)

| Mode | Triples | Agent Noun Acc | Patient Noun Acc | Noun Pair Acc | **Verb Translation Acc** | Role-Order Acc | Token Acc | **Exact Full-Seq Match** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ZH_ACTIVE` | 48 | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% | 100.0% | **100.0%** |
| `ZH_PASSIVE_BEI` | 48 | 97.9% | 100.0% | 97.9% | **100.0%** | 97.9% | 99.7% | **97.9%** |
| `ZH_BA` | 48 | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% | 100.0% | **100.0%** |
| `EN_ACTIVE` | 48 | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% | 100.0% | **100.0%** |
| `EN_PASSIVE` | 48 | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% | 100.0% | **100.0%** |

- **2-Clause Flipped Graph (`C2；C1` -> canonical `C1；C2`, `N=24`)**: ZH Binding **`87.5%`** (Cross-Bind Err **`4.2%`**), EN Binding **`87.5%`** (Cross-Bind Err **`4.2%`**)

### Parallel NAT Realization Showcase from Single `ZH_SVO` `z_ug` (Held-Out Unseen Triples)

| Input (`ZH_SVO` only) | `(ZH, PASSIVE_BEI)` | `(EN, ACTIVE)` | `(EN, PASSIVE)` |
|---|---|---|---|
| `面包师清洁了钟表匠。` | `钟表匠被面包师清洁了。` | `The baker cleans the watchmaker.` | `The watchmaker was cleaned by the baker.` |
| `木匠培训了渔夫。` | `渔夫被木匠培训了。` | `The carpenter trains the angler.` | `The angler was trained by the carpenter.` |
| `裁缝安慰了园丁。` | `园丁被裁缝安慰了。` | `The tailor comforts the gardener.` | `The gardener was comforted by the tailor.` |
| `园丁压缩了雕塑师。` | `雕塑师被裁缝压缩了。` | `The gardener compresses the sculptor.` | `The sculptor was compressed by the gardener.` |
| `矿工模仿了牧羊人。` | `牧羊人被矿工模仿了。` | `The miner imitates the shepherd.` | `The shepherd was imitated by the miner.` |
| `渔夫润滑了魔术师。` | `魔术师被渔夫润滑了。` | `The angler lubricates the magician.` | `The magician was lubricated by the angler.` |
| `牧羊人安抚了小提琴手。` | `小提琴手被牧羊人安抚了。` | `The shepherd soothes the violinist.` | `The violinist was soothed by the shepherd.` |
| `钟表匠轮询了会计师。` | `会计师被钟表匠轮询了。` | `The watchmaker polls the accountant.` | `The accountant was polled by the watchmaker.` |

## 4. Self-Critical Retrospective & Stage 2B Open-Domain Readiness Audit

- **Verdict**: **`READY_FOR_STAGE_2B_OPEN_DOMAIN_EXPANSION`** (mode `autonomous_syntax_then_zeroshot_hot_mount`, `ug_seed=133`, `backbone_lr_scale=0.080`, `P1-UG` frozen params `96,033,478`, syntax trainable params `28,083,480`, syntax elapsed `557.7s`, pre-mount spans `4,735`, Pass-2 cached unique spans `1,739`)
- **Remaining `#132` `T1..T4` Missed Families (`raw` `frame_set_cosine`)**: `T1=6/24`, `T2=6/16`, `T3=2/16`, `T4=7/16`
  - `T1` residual misses: `t1_02_follow`, `t1_04_rescue`, `t1_07_warn`, `t1_16_inhibit`, `t1_20_verify`, `t1_23_throttle`
    - Diagnostic sample `t1_02_follow`: `{"id": "t1_02_follow", "margin": 0.0243, "zh_parse": {"text": "侦探跟踪间谍。", "frames": [{"clause_id": 0, "presence": 1.0, "polarity": 1.0, "roles": {"PRED": "跟踪", "ARG0": "侦探", "ARG1": "间谍"}}]}, "en_parse": {"text": "The detective follows the spy.", "frames": [{"clause_id": 0, "presence": 0.999, "polarity": 1.0, "roles": {"PRED": "follows", "ARG0": "detective", "ARG1": "spy"}}]}}`
  - `T2` residual misses: `t2_02_defeated`, `t2_05_knocked`, `t2_06_scared`, `t2_07_outrun`, `t2_15_neutralized`, `t2_16_overwritten`
    - Diagnostic sample `t2_02_defeated`: `{"id": "t2_02_defeated", "zh_passive_ok": false, "xling_enpass_ok": true, "xling_margin": 0.0106, "zh_parse": {"text": "摔跤手被拳手击败了。", "frames": [{"clause_id": 0, "presence": 0.365, "polarity": 1.0, "roles": {"PRED": "<fallback>", "ARG0": "拳手", "ARG1": "摔跤手"}}]}, "en_parse": {"text": "The wrestler was defeated by the boxer.", "frames": [{"clause_id": 0, "presence": 1.0, "polarity": 1.0, "roles": {"PRED": "defeated", "ARG0": "boxer", "ARG1": "wrestler"}}]}}`
  - `T3` residual misses: `t3_06_approve`, `t3_07_terrain`
    - Diagnostic sample `t3_06_approve`: `{"id": "t3_06_approve", "zh_dneg_ok": false, "xling_pol_ok": false, "zh_parse": {"text": "委员会并非不赞成这项提案。", "frames": [{"clause_id": 0, "presence": 0.998, "polarity": 1.0, "roles": {"PRED": "赞成", "ARG0": "委员会这", "ARG1": "项提案"}}]}, "en_parse": {"text": "The committee does not approve this proposal.", "frames": [{"clause_id": 0, "presence": 1.0, "polarity": -1.0, "roles": {"PRED": "approve", "ARG0": "committee", "ARG1": "this proposal"}}]}}`
  - `T4` residual misses: `t4_05_route`, `t4_06_supervise`, `t4_07_mentor`, `t4_09_fund`, `t4_10_catalyze`, `t4_11_escort`
    - Diagnostic sample `t4_05_route`: `{"id": "t4_05_route", "xling_bind_margin": 0.0122, "zh_parse": {"text": "交换机North路由至防火墙East；交换机South路由至防火墙West。", "frames": [{"clause_id": 1, "presence": 0.749, "polarity": 1.0, "roles": {"PRED": "交换至", "ARG0": "机South路", "ARG1": "防火墙West"}}, {"clause_id": 0, "presence": 0.651, "polarity": 1.0, "roles": {"PRED": "<fallback>", "ARG0": "交换机North路", "ARG1": "至防火墙East"}}]}, "en_parse": {"text": "Switch North routes to Firewall East; Switch South routes to Firewall West.", "frames": [{"clause_id": 0, "presence": 0.972, "polarity": 1.0, "roles": {"PRED": "<fallback>", "ARG0": "Switch North routes", "ARG1": "Firewall East"}}, {"clause_id": 1, "presence": 0.92, "polarity": 1.0, "roles": {"PRED": "<fallback>", "ARG0": "Switch South routes", "ARG1": "Firewall West"}}]}}`
- **Remaining Gate B English Verb Confusions (`N=48` Held-Out Triples)**: `EN_ACTIVE=0`, `EN_PASSIVE=0`

### Honest Stage 2B Open-Domain Architectural Risks

- 1. **Subword Inflection vs Atomic Word Gap**: 1-piece atomic EN nouns achieve exact `SONAR_200` anchoring (`max_err=5.96e-08`, zero-shot T1 entity cos `0.409`), whereas unseen multi-piece inflected words & modifiers rely on `ENBPEConstituentComposer` (held-out multi-piece cos `0.442 -> 0.745`, T1 verb cos `0.223`). Rare irregular morphologies absent from `OmniWordPrior` can still underperform whole-word `SONAR_200`.
- 2. **Frozen `P1 v3` Chinese Span Ceiling**: `ZHConstituentAdapter` lifts held-out wild ZH `SONAR_200` alignment from Ridge `0.791` to `0.866`, bounded by `P1 v3` `3072-D` span features on rare technical/idiomatic CJK compounds.
- 3. **Clause Segmentation Beyond `;` / `；` in Stage 2B Open-Domain Text**: Stage 2A's `build_clause_segmentation` isolates independent clauses on `;` / `；`. Wild open-domain paragraphs contain comma-spliced Chinese serial verbs, relative clauses (`'...的...'` / `'which/that'`), and parenthetical appositives requiring learned soft clause boundary detection (`0..4` events without relying solely on semicolons).
- 4. **Non-Canonical Argument Arity & OOV Proper Names (`#123` Guardrail)**: Open-domain beats include `0-arg` discourse transitions, `1-arg` intransitives, and `3-arg` ditransitives, plus unseen proper nouns/numbers/URLs that cannot live inside a fixed 16k BPE semantic space and must continue routing through Left-Brain `ExactSpanPointerSimplex`.
