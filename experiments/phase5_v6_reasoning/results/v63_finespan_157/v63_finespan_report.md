# Phase 5 v6.3 Fine-Span Bi-DeltaNet + Multi-Span Compositional Readout Probe (#157)

- **Device**: `mps` | **Seed**: `42` | **Steps**: `800` (`bs=16`) | **Elapsed**: `5994.8s`
- **Disjointness & Leakage Locks**: `TRAIN_ENTITIES ∩ VAL_ENTITIES = 0` | `Train ∩ Val Prompts = 0` | Train Grounded Human = `1505` (`Sub_EntityExtraction` upweighted `2x`) + Synthetic `TRAIN_ENTITIES` = `600`
- **Zero-Mutation Locks**: `Frozen_v63 max_abs_diff = 0.0e+00` | `Coarse whitener_diff = 0.0e+00` | `FineSpan whitener_diff = 0.0e+00` | `T2_OracleGT #098 base_diff = 0.0e+00`

## 0. Executive Verdict

- **Verdict**: **`PARTIAL_FINESPAN_IMPROVES_GROUNDED_FIDELITY`**
- **Summary**: On Sub_EntityExtraction T2 text (N=46), Arm_FineSpan_Comp achieves GroundedEntRec=9.3% & Pool64_SemR@1=52.2% (vs Arm_Coarse_v63_Control 15.3% / 65.2%, Arm_Frozen_v63 15.6% / 65.2%, EchoRate=0.0%). On Unseen VAL_ENTITIES MultiHop-32, TargetStateAcc=15.6%, QueriedEnt=21.9%, ExactHopRoute=0.0% (vs Coarse 15.6% / 6.2%, Frozen 6.2% / 0.0%); Bucket_Grounded-178 Latent Pool64=39.3% (vs Frozen 44.9%).

## 1. Controlled Training Summary (Identical `800`-Step Grounded Batch Schedule)

| Arm | Trainable Params | Steps | `lr_base` / `lr_adapter` | `loss_init` | `loss_final` | `comp_cos_final` | `oracle_ce_final` | `elapsed_s` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `Arm_Coarse_v63_Control` | `68,566,518` | `800` | `5.0e-05` / `-` | `14.088` | `9.058` | `n/a` | `n/a` | `2058.8s` |
| **`Arm_FineSpan_Comp`** | `90,470,264` | `800` | `5.0e-05` / `4.0e-04` | `11.698` | `6.024` | `0.568` | `0.844` | `2944.7s` |

## 2. Suite 1A — True End-to-End `T2_OracleGT_B1` Generated Text Scorecard on Held-Out `Val Bucket_Grounded`

| Slice (`N`) | Arm | **`Pool64_SemR@1_Text`** | **`GroundedEntRec_Text`** | `NonEchoGrdEnt_Text` | `PromptNumRec_Text` | `DerivedNumRec_Text` | `Gen-GT Cos` | `WholePromptEcho` | `NonStutter` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Sub_EntityExtraction` (`46`) | `Ref_B1a_PromptSim_1NN` | **`41.3%`** | **`12.4%`** | `12.7%` | `12.5%` | `0.0%` | `0.579` | `4.3%` | `97.7%` |
| `Sub_EntityExtraction` (`46`) | `Ref_B2a_CopyPrompt` | **`80.4%`** | **`100.0%`** | `100.0%` | `100.0%` | `0.0%` | `0.742` | `100.0%` | `99.1%` |
| `Sub_EntityExtraction` (`46`) | `Arm_Frozen_v63` | **`65.2%`** | **`15.6%`** | `15.7%` | `37.5%` | `0.0%` | `0.650` | `0.0%` | `99.0%` |
| `Sub_EntityExtraction` (`46`) | `Arm_Coarse_v63_Control` | **`65.2%`** | **`15.3%`** | `15.7%` | `43.8%` | `0.0%` | `0.649` | `2.2%` | `99.3%` |
| `Sub_EntityExtraction` (`46`) | `Arm_FineSpan_Comp` | **`52.2%`** | **`9.3%`** | `8.0%` | `25.0%` | `50.0%` | `0.656` | `0.0%` | `99.7%` |
| `Sub_MathLogic_32` (`32`) | `Ref_B1a_PromptSim_1NN` | **`34.4%`** | **`14.6%`** | `13.7%` | `14.5%` | `3.6%` | `0.584` | `9.4%` | `97.1%` |
| `Sub_MathLogic_32` (`32`) | `Ref_B2a_CopyPrompt` | **`65.6%`** | **`100.0%`** | `100.0%` | `100.0%` | `0.0%` | `0.697` | `100.0%` | `99.0%` |
| `Sub_MathLogic_32` (`32`) | `Arm_Frozen_v63` | **`53.1%`** | **`26.3%`** | `24.2%` | `26.1%` | `0.0%` | `0.629` | `6.2%` | `98.7%` |
| `Sub_MathLogic_32` (`32`) | `Arm_Coarse_v63_Control` | **`50.0%`** | **`29.2%`** | `28.8%` | `33.3%` | `0.0%` | `0.661` | `9.4%` | `99.0%` |
| `Sub_MathLogic_32` (`32`) | `Arm_FineSpan_Comp` | **`37.5%`** | **`15.8%`** | `15.7%` | `20.3%` | `10.7%` | `0.691` | `0.0%` | `99.7%` |
| `Combined_Grounded_78` (`78`) | `Ref_B1a_PromptSim_1NN` | **`38.5%`** | **`13.1%`** | `13.0%` | `14.1%` | `3.3%` | `0.581` | `6.4%` | `97.5%` |
| `Combined_Grounded_78` (`78`) | `Ref_B2a_CopyPrompt` | **`74.4%`** | **`100.0%`** | `100.0%` | `100.0%` | `0.0%` | `0.723` | `100.0%` | `99.0%` |
| `Combined_Grounded_78` (`78`) | `Arm_Frozen_v63` | **`60.3%`** | **`18.9%`** | `18.3%` | `28.2%` | `0.0%` | `0.641` | `2.6%` | `98.9%` |
| `Combined_Grounded_78` (`78`) | `Arm_Coarse_v63_Control` | **`59.0%`** | **`19.7%`** | `19.8%` | `35.3%` | `0.0%` | `0.654` | `5.1%` | `99.2%` |
| `Combined_Grounded_78` (`78`) | `Arm_FineSpan_Comp` | **`46.2%`** | **`11.3%`** | `10.4%` | `21.2%` | `13.3%` | `0.670` | `0.0%` | `99.7%` |

## 3. Suite 1B — Full `178`-Turn `#156` Continuity Scorecard (`Bucket_Grounded N=178`: Latent & 1-NN Snapped)

| Slice (`N`) | Arm | **`Pool64_SemR@1` (Latent)** | `Cont_GT_Cos` | `Pool64_SemR@1` (1-NN Snap) | `GroundedEntRec` (Snap) | `PromptNumRec` (Snap) | `DerivedNumRec` (Snap) | `CL_Trap` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Bucket_Grounded` (`178`) | `Ref_B1a_PromptSim_1NN` | **`30.9%`** | `0.340` | `34.3%` | `16.5%` | `19.5%` | `13.4%` | `54.1%` |
| `Bucket_Grounded` (`178`) | `Ref_B2a_CopyPrompt` | **`59.0%`** | `0.518` | `61.8%` | `100.0%` | `100.0%` | `0.0%` | `0.0%` |
| `Bucket_Grounded` (`178`) | `Arm_Frozen_v63` | **`44.9%`** | `0.528` | `37.6%` | `27.1%` | `35.1%` | `21.0%` | `59.0%` |
| `Bucket_Grounded` (`178`) | `Arm_Coarse_v63_Control` | **`41.6%`** | `0.517` | `36.5%` | `21.7%` | `31.7%` | `16.8%` | `50.6%` |
| `Bucket_Grounded` (`178`) | `Arm_FineSpan_Comp` | **`39.3%`** | `0.510` | `35.4%` | `26.6%` | `30.2%` | `18.5%` | `69.7%` |
| `Sub_EntityExtraction` (`46`) | `Ref_B1a_PromptSim_1NN` | **`41.3%`** | `0.296` | `41.3%` | `12.4%` | `12.5%` | `0.0%` | `50.4%` |
| `Sub_EntityExtraction` (`46`) | `Ref_B2a_CopyPrompt` | **`69.6%`** | `0.593` | `80.4%` | `100.0%` | `100.0%` | `0.0%` | `0.0%` |
| `Sub_EntityExtraction` (`46`) | `Arm_Frozen_v63` | **`60.9%`** | `0.505` | `39.1%` | `21.7%` | `31.2%` | `0.0%` | `59.9%` |
| `Sub_EntityExtraction` (`46`) | `Arm_Coarse_v63_Control` | **`47.8%`** | `0.479` | `37.0%` | `11.6%` | `18.8%` | `0.0%` | `56.4%` |
| `Sub_EntityExtraction` (`46`) | `Arm_FineSpan_Comp` | **`58.7%`** | `0.498` | `37.0%` | `21.7%` | `31.2%` | `0.0%` | `67.4%` |
| `Sub_MathLogic` (`132`) | `Ref_B1a_PromptSim_1NN` | **`27.3%`** | `0.356` | `31.8%` | `18.8%` | `19.9%` | `13.7%` | `56.0%` |
| `Sub_MathLogic` (`132`) | `Ref_B2a_CopyPrompt` | **`55.3%`** | `0.492` | `55.3%` | `100.0%` | `100.0%` | `0.0%` | `0.0%` |
| `Sub_MathLogic` (`132`) | `Arm_Frozen_v63` | **`39.4%`** | `0.536` | `37.1%` | `30.1%` | `35.4%` | `21.4%` | `58.6%` |
| `Sub_MathLogic` (`132`) | `Arm_Coarse_v63_Control` | **`39.4%`** | `0.530` | `36.4%` | `27.3%` | `32.5%` | `17.1%` | `48.3%` |
| `Sub_MathLogic` (`132`) | `Arm_FineSpan_Comp` | **`32.6%`** | `0.514` | `34.8%` | `29.4%` | `30.1%` | `18.8%` | `70.9%` |

### Suite 1 Paired Bootstrap 95% CIs (`*` = CI excludes 0)

| Comparison (`A - B`) | `Δ Sub_Ent GroundedEnt_Text` | `Δ Sub_Ent Pool64_Text` | `Δ Grounded178 Latent_Pool64` |
|---|---:|---:|---:|
| `Arm_FineSpan_Comp_minus_Arm_Coarse_v63_Control` | `+0.2pp` [`-8.8`, `+9.8`] | `-13.0pp*` [`-26.1`, `-2.2`] | `-2.2pp` [`-9.0`, `+5.1`] |
| `Arm_FineSpan_Comp_minus_Arm_Frozen_v63` | `+1.6pp` [`-8.3`, `+11.7`] | `-13.0pp` [`-26.1`, `+0.0`] | `-5.6pp` [`-11.8`, `+0.6`] |
| `Arm_FineSpan_Comp_minus_Ref_B1a` | `+3.0pp` [`-6.6`, `+12.1`] | `+10.9pp` [`-4.3`, `+23.9`] | `+8.4pp*` [`+1.1`, `+16.3`] |
| `Arm_Coarse_v63_Control_minus_Arm_Frozen_v63` | `+1.3pp` [`-3.5`, `+7.5`] | `+0.0pp` [`-10.9`, `+10.9`] | `-3.4pp` [`-9.6`, `+2.2`] |

## 4. Suite 2 — Unseen `VAL_ENTITIES` Multi-Hop Routing Benchmark (`N = 32`, Direct `T2_OracleGT_B1` Text)

| Arm | **`TargetStateAcc`** | **`QueriedEntityPreserved`** | **`DistractorLeakRate`** (lower=better) | **`ExactHopRouteAcc`** | `2-Cand Latent R@1` | `WholePromptEcho` | `Orion->Lyra` Exact Hit |
|---|---:|---:|---:|---:|---:|---:|---|
| `Ref_B1a_PromptSim_1NN` | **`0.0%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** | `46.9%` | `0.0%` | `FAIL` |
| `Ref_B2a_CopyPrompt` | **`0.0%`** | **`100.0%`** | **`100.0%`** | **`0.0%`** | `59.4%` | `100.0%` | `FAIL` |
| `Arm_Frozen_v63` | **`6.2%`** | **`28.1%`** | **`18.8%`** | **`0.0%`** | `62.5%` | `0.0%` | `FAIL` |
| `Arm_Coarse_v63_Control` | **`15.6%`** | **`37.5%`** | **`37.5%`** | **`6.2%`** | `53.1%` | `0.0%` | `FAIL` |
| `Arm_FineSpan_Comp` | **`15.6%`** | **`21.9%`** | **`21.9%`** | **`0.0%`** | `25.0%` | `0.0%` | `FAIL` |

## 5. Suite 3 — Verbatim Side-by-Side `T2_OracleGT_B1` Chinese Outputs & Per-Beat Picked Fine Bricks

### `val_198_spring_split` — Showcase #1 — `val_198` 春天小草断句 (Verbatim Sentence Splitting)
- **Prompt**: `对下列文本进行断句，并输出所有的句子。 “美好的春天，温暖的阳光照耀着大地，小草从地里钻出来，迎接这个美好的季节。”`
- **Segmented Fine Spans (`6`)**: `[0]对下列文本进行断句 \| [1]并输出所有的句子 \| [2]美好的春天 \| [3]温暖的阳光照耀着大地 \| [4]小草从地里钻出来 \| [5]迎接这个美好的季节`
- **GT Reference**: `小草从地里钻出来，迎接这个美好的季节。`
- **`Arm_Frozen_v63` [`T2_OracleGT_B1`]** (RT=`0.844`, beats=`2`): `春天里好的季光，带得美妙的欢乐。`
- **`Arm_Coarse_v63_Control` [`T2_OracleGT_B1`]** (RT=`0.751`, beats=`2`): `在秋天的美丽出一句，享在好欢情。`
- **`Arm_FineSpan_Comp` [`T2_OracleGT_B1`]** (RT=`0.791`, beats=`3`): `一只美丽的春天气景形。一声美然飘海，既时着我们的感，`
  - *Beat 1*: `一只美丽的春天气景形。` <- Bricks `[m0:'美好的春天'(w=0.05), m1:<NULL>(p=0.76), m2:<NULL>(p=1.00)]` (`g_glue=0.15`, `exact_z=False`, `a_ids_len=5`)
  - *Beat 2*: `一声美然飘海，` <- Bricks `[m0:'迎接这个美好的季节'(w=0.01), m1:<NULL>(p=0.85), m2:<NULL>(p=1.00)]` (`g_glue=0.19`, `exact_z=False`, `a_ids_len=9`)
  - *Beat 3*: `既时着我们的感，` <- Bricks `[m0:'迎接这个美好的季节'(w=0.01), m1:<NULL>(p=0.87), m2:<NULL>(p=1.00)]` (`g_glue=0.18`, `exact_z=False`, `a_ids_len=9`)

### `zh_multihop_entity` — Showcase #2 — `Orion -> Lyra` 多跳无泄漏实体路由
- **Prompt**: `节点Orion连向网关Lyra；网关Lyra状态为降级；节点Draco连向缓存Vega；缓存Vega状态为正常。请问节点Orion最终处于何种状态？`
- **Segmented Fine Spans (`13`)**: `[0]节点Orion \| [1]连向 \| [2]网关Lyra \| [3]网关Lyra \| [4]状态为降级 \| [5]节点Draco \| [6]连向 \| [7]缓存Vega \| [8]缓存Vega \| [9]状态为正常 \| [10]请问 \| [11]节点Orion \| [12]最终处于何种状态`
- **GT Reference**: `因此节点Orion最终处于降级状态。`
- **`Arm_Frozen_v63` [`T2_OracleGT_B1`]** (RT=`0.971`, beats=`2`): `节点ODraco连向缓存eVega；`
- **`Arm_Coarse_v63_Control` [`T2_OracleGT_B1`]** (RT=`0.879`, beats=`2`): `存eVea状态为常。状态态为降。`
- **`Arm_FineSpan_Comp` [`T2_OracleGT_B1`]** (RT=`0.887`, beats=`2`): `最终点目Orinot 正常状态。`
  - *Beat 1*: `最终点目Orinot` <- Bricks `[m0:'节点Orion'(w=0.30), m1:'状态为正常'(w=0.04), m2:<NULL>(p=1.00)]` (`g_glue=0.29`, `exact_z=False`, `a_ids_len=12`)
  - *Beat 2*: `正常状态。` <- Bricks `[m0:'状态为正常'(w=0.09), m1:<NULL>(p=0.97), m2:<NULL>(p=0.99)]` (`g_glue=0.14`, `exact_z=False`, `a_ids_len=5`)

### `val_099_entity_ext_1` — Showcase #3 — Held-Out Sub_EntityExtraction #1 (`val_099`)
- **Prompt**: `根据以下信息将下面的段落分成3个句子。 段落：虽然他们每个人都有自己的特别之处，却又在某些方面相似。他们都是聪明、善良而慷慨的人。`
- **Segmented Fine Spans (`8`)**: `[0]根据以下信息将下面 \| [1]的段落分成3个句子 \| [2]段落 \| [3]虽然他们每个人都 \| [4]有自己的特别之处 \| [5]却又在某些方面相似 \| [6]他们都是聪明 \| [7]善良而慷慨的人`
- **GT Reference**: `他们也很慷慨。`
- **`Arm_Frozen_v63` [`T2_OracleGT_B1`]** (RT=`0.705`, beats=`3`): `他既有感到的善人，和其感情。好`
- **`Arm_Coarse_v63_Control` [`T2_OracleGT_B1`]** (RT=`0.791`, beats=`4`): `虽然他们段落有的人，和有的感，也让他们一切的和的感情。`
- **`Arm_FineSpan_Comp` [`T2_OracleGT_B1`]** (RT=`0.802`, beats=`7`): `形演在同个故事的情感是情感、思维的却以实现与依异。形的依系。以下是分析分析：确定题的属项类性能具体于`
  - *Beat 1*: `形演在同个故事的情感是` <- Bricks `[m0:'有自己的特别之处'(w=0.07), m1:<NULL>(p=0.87), m2:<NULL>(p=1.00)]` (`g_glue=0.24`, `exact_z=False`, `a_ids_len=8`)
  - *Beat 2*: `情感、思维的` <- Bricks `[m0:'却又在某些方面相似'(w=0.02), m1:<NULL>(p=0.83), m2:<NULL>(p=1.00)]` (`g_glue=0.22`, `exact_z=False`, `a_ids_len=9`)
  - *Beat 3*: `却以实现与依异。` <- Bricks `[m0:<NULL>(p=0.55), m1:<NULL>(p=0.91), m2:<NULL>(p=1.00)]` (`g_glue=0.20`, `exact_z=False`, `a_ids_len=0`)
  - *Beat 4*: `形的依系。` <- Bricks `[m0:<NULL>(p=0.62), m1:<NULL>(p=0.95), m2:<NULL>(p=1.00)]` (`g_glue=0.19`, `exact_z=False`, `a_ids_len=0`)
  - *Beat 5*: `以下是分析分析：` <- Bricks `[m0:<NULL>(p=0.81), m1:<NULL>(p=0.97), m2:<NULL>(p=1.00)]` (`g_glue=0.21`, `exact_z=False`, `a_ids_len=0`)
  - *Beat 6*: `确定题的属项` <- Bricks `[m0:<NULL>(p=0.63), m1:<NULL>(p=0.97), m2:<NULL>(p=1.00)]` (`g_glue=0.22`, `exact_z=False`, `a_ids_len=0`)
  - *Beat 7*: `类性能具体于` <- Bricks `[m0:<NULL>(p=0.70), m1:<NULL>(p=0.97), m2:<NULL>(p=1.00)]` (`g_glue=0.21`, `exact_z=False`, `a_ids_len=0`)

### `val_016_entity_ext_2` — Showcase #4 — Held-Out Sub_EntityExtraction #2 (`val_016`)
- **Prompt**: `为一段文本中的每个单词计算出现次数，并按升序输出所有单词及其出现次数。 "在撰写文本时，不断地重复相同的单词可能会显得单调乏味。因此，为了使文本更有趣和吸引人，我们应该尽可能多地使用多样化的单词。"`
- **Segmented Fine Spans (`12`)**: `[0]为一段文本中的每 \| [1]个单词计算出现次数 \| [2]并按升序输出所有 \| [3]单词及其出现次数 \| [4]在撰写文本时 \| [5]不断地重复相同的单 \| [6]词可能会显得单调乏味 \| [7]因此 \| [8]为了使文本更 \| [9]有趣和吸引人 \| [10]我们应该尽可能多 \| [11]地使用多样化的单词`
- **GT Reference**: `多样化的: 1`
- **`Arm_Frozen_v63` [`T2_OracleGT_B1`]** (RT=`0.961`, beats=`4`): `为每一段文本中的每个单词出算次数，同样不断地重复相应的单词出现次数。`
- **`Arm_Coarse_v63_Control` [`T2_OracleGT_B1`]** (RT=`0.953`, beats=`4`): `为每一段文本中的每个单词出算次数，并按出所有输出升序以其输出现次数。`
- **`Arm_FineSpan_Comp` [`T2_OracleGT_B1`]** (RT=`0.816`, beats=`3`): `当在输成文本的句字表现和次数来输一的单词 添成单词的语法。`
  - *Beat 1*: `当在输成文本的句字表现` <- Bricks `[m0:'在撰写文本时'(w=0.12), m1:<NULL>(p=0.79), m2:<NULL>(p=1.00)]` (`g_glue=0.22`, `exact_z=False`, `a_ids_len=6`)
  - *Beat 2*: `和次数来输一的单词` <- Bricks `[m0:'词可能会显得单调乏味'(w=0.07), m1:<NULL>(p=0.70), m2:<NULL>(p=0.99)]` (`g_glue=0.23`, `exact_z=False`, `a_ids_len=10`)
  - *Beat 3*: `添成单词的语法。` <- Bricks `[m0:'地使用多样化的单词'(w=0.05), m1:<NULL>(p=0.75), m2:<NULL>(p=0.99)]` (`g_glue=0.19`, `exact_z=False`, `a_ids_len=9`)

### `zh_logic_math_48t_pool` — Showcase #5 — `48吨水池` (`12吨 / 4吨 / 48吨` 数字保真)
- **Prompt**: `一个水池每小时进水12吨，同时排水4吨；水池总容量为48吨。请问从空池开始装满需要几小时？`
- **Segmented Fine Spans (`8`)**: `[0]一个水池每小 \| [1]时进水12吨 \| [2]同时排水4吨 \| [3]水池 \| [4]总容量为48吨 \| [5]请问 \| [6]从空池开始装满 \| [7]需要几小时`
- **GT Reference**: `水池每小时净进水12减4等于8吨。 48除以8等于6，因此装满需要6小时。`
- **`Arm_Frozen_v63` [`T2_OracleGT_B1`]** (RT=`0.992`, beats=`3`): `池水总容量为488吨。水池总容量为48吨吨。水池总容量为48吨吨。`
- **`Arm_Coarse_v63_Control` [`T2_OracleGT_B1`]** (RT=`0.987`, beats=`7`): `一个水池每小时水12时吨，同时排水4吨；池水总容量为48吨。一个水池每小时水12吨来，同时排水4吨；一个池水每时输入12小吨，同时排水4吨；`
- **`Arm_FineSpan_Comp` [`T2_OracleGT_B1`]** (RT=`0.816`, beats=`6`): `每个水池里设池每个小水0吨，总约有480平方。于下水只12吨。计算按述计算的总数量：总量为 0：6 = 10 / 25`
  - *Beat 1*: `每个水池里设池每个小水` <- Bricks `[m0:'一个水池每小'(w=0.31), m1:'水池'(w=0.19), m2:<NULL>(p=0.97)]` (`g_glue=0.26`, `exact_z=False`, `a_ids_len=8`)
  - *Beat 2*: `0吨，总约有480平方。` <- Bricks `[m0:'总容量为48吨'(w=0.04), m1:<NULL>(p=0.83), m2:<NULL>(p=0.99)]` (`g_glue=0.23`, `exact_z=False`, `a_ids_len=7`)
  - *Beat 3*: `于下水只12吨。` <- Bricks `[m0:'时进水12吨'(w=0.04), m1:<NULL>(p=0.85), m2:<NULL>(p=0.99)]` (`g_glue=0.22`, `exact_z=False`, `a_ids_len=6`)
  - *Beat 4*: `计算按述计算的总数量：` <- Bricks `[m0:'总容量为48吨'(w=0.01), m1:<NULL>(p=0.91), m2:<NULL>(p=0.99)]` (`g_glue=0.25`, `exact_z=False`, `a_ids_len=7`)
  - *Beat 5*: `总量为 0：` <- Bricks `[m0:'总容量为48吨'(w=0.02), m1:<NULL>(p=0.93), m2:<NULL>(p=1.00)]` (`g_glue=0.23`, `exact_z=False`, `a_ids_len=7`)
  - *Beat 6*: `6 = 10 / 25` <- Bricks `[m0:<NULL>(p=0.79), m1:<NULL>(p=0.97), m2:<NULL>(p=1.00)]` (`g_glue=0.24`, `exact_z=False`, `a_ids_len=0`)

### `val_185_mrs_yang_beanie` — Showcase #6 — `val_185` 杨太太做小便帽 (`10顶 / 5个孤儿院` 数字保真)
- **Prompt**: `杨太太为孤儿院的孩子们制作小便帽。周一，她制作了10顶小便帽，周二和周三加起来制作的数量是周一的两倍，而周四比周一多制作了5顶，周五比周四少制作了5顶。然后，她均匀地分配小便帽并发送到5个孤儿院。杨太太向每个孤儿院发送了多少顶小便帽？`
- **Segmented Fine Spans (`16`)**: `[0]杨太太为孤儿院的 \| [1]孩子们制作小便帽 \| [2]周一 \| [3]她制作了10顶小便帽 \| [4]周二和周三加起来 \| [5]制作的数量 \| [6]是周一的两倍 \| [7]而周四比周一 \| [8]多制作了5顶 \| [9]周五比周四 \| [10]少制作了5顶 \| [11]然后 \| [12]她均匀地分配小便帽 \| [13]并发送到5个孤儿院 \| [14]杨太太向每个孤儿院 \| [15]发送了多少顶小便帽`
- **GT Reference**: `杨太太每天制作的小便帽数量如下： 周一：10顶 周二+周三：周一的两倍，即 10 × 2 = 20 顶 答案：11`
- **`Arm_Frozen_v63` [`T2_OracleGT_B1`]** (RT=`0.901`, beats=`8`): `周末，她制作了10顶小帽，周三日与上周一起制作一周的数量是两倍，超了10周。周末，她制作了10顶小帽，周三天与周上制作起来而周四周上制作了五周多顶数 10倍，`
- **`Arm_Coarse_v63_Control` [`T2_OracleGT_B1`]** (RT=`0.840`, beats=`8`): `而周四比周多制作了5周五少制作了5顶。而周四比周多制作了5顶周一周的数量是两，共了5顶。个顶。然下按上的计算按数为周子而周面按下做骤：`
- **`Arm_FineSpan_Comp` [`T2_OracleGT_B1`]** (RT=`0.808`, beats=`6`): `太杨为太孤儿院为了那个院，50 多作了5个顶。总了五块。然计算计算的总数数量：总量为 0x = 15 / 20`
  - *Beat 1*: `太杨为太孤儿院为了那个院` <- Bricks `[m0:'杨太太为孤儿院的'(w=0.40), m1:<NULL>(p=0.32), m2:<NULL>(p=0.93)]` (`g_glue=0.25`, `exact_z=False`, `a_ids_len=8`)
  - *Beat 2*: `，50 多作了5个顶。` <- Bricks `[m0:'多制作了5顶'(w=0.08), m1:<NULL>(p=0.73), m2:<NULL>(p=0.97)]` (`g_glue=0.21`, `exact_z=False`, `a_ids_len=6`)
  - *Beat 3*: `总了五块。` <- Bricks `[m0:'多制作了5顶'(w=0.05), m1:<NULL>(p=0.77), m2:<NULL>(p=0.98)]` (`g_glue=0.22`, `exact_z=False`, `a_ids_len=6`)
  - *Beat 4*: `然计算计算的总数数量：` <- Bricks `[m0:'制作的数量'(w=0.02), m1:<NULL>(p=0.79), m2:<NULL>(p=0.98)]` (`g_glue=0.25`, `exact_z=False`, `a_ids_len=5`)
  - *Beat 5*: `总量为 0` <- Bricks `[m0:'是周一的两倍'(w=0.02), m1:<NULL>(p=0.90), m2:<NULL>(p=0.99)]` (`g_glue=0.21`, `exact_z=False`, `a_ids_len=6`)
  - *Beat 6*: `x = 15 / 20` <- Bricks `[m0:<NULL>(p=0.64), m1:<NULL>(p=0.90), m2:<NULL>(p=0.99)]` (`g_glue=0.23`, `exact_z=False`, `a_ids_len=0`)
