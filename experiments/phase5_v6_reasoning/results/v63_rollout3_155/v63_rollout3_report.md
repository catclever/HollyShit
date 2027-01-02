# Phase 5 v6.3 Unfrozen 3-Beat On-Policy Self-Rollout Probe (#155)

- **Device**: `mps` | **Seed**: `42` | **Steps**: `600` | **BatchSize**: `16` | **LR**: `3.0e-05` | **Rollout Horizon**: `3` | **Elapsed**: `5632.7s`
- **Split Integrity**: Train `3600` turns / Val `400` turns (prompt overlap = `0`) | Train Bank: `micro=59659`, `macro=8952`
- **Integrity Locks**: `Frozen_v63 max_abs_diff = 0.0e+00` | `TF_1Step weights_diff = 1.012e-02` (`whitener=0.0e+00`) | `Rollout_3Beat weights_diff = 1.019e-02` (`whitener=0.0e+00`) | `T2_OracleGT #098 base_diff = 0.0e+00`

## 0. Automated Verdict

- **Verdict**: **`FAIL_ROLLOUT3_INSUFFICIENT`**
- **Summary**: Unfrozen 3-beat self-rollout (SemR@1=32.8%) neither significantly beats Ref_B1a (45.3%) nor significantly improves over Arm_TF_1Step (40.6%) or Arm_Frozen_v63 (34.4%) on paired 95% CI — proving 3-beat self-rollout on 3.6k turns is insufficient to cure v6.3 closed-loop drift.

## 1. Controlled Unfrozen Training Summary (Identical Seed, Data & Batch Schedule)

| Arm | Mode | Horizon | Steps | `loss_init` | `loss_final` | `mic_flow_final` | `mac_flow_final` | `weights_max_diff` | `elapsed_s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Arm_TF_1Step` | `tf_1step` | `1` | `600` | `8.309` | `7.853` | `3.355` | `3.229` | `1.012e-02` | `1744.7s` |
| `Arm_Rollout_3Beat` | `rollout_3beat` | `3` | `600` | `13.009` | `11.679` | `4.787` | `3.425` | `1.019e-02` | `3006.1s` |

## 2. View A — Exact `#150` Snapped Closed-Loop Scorecard (`Val-64`, Direct Apples-to-Apples vs `Ref_B1a`)

| Arm | **`64-way SemR@1`** | `AnsEntRec` | **`NovelAnsEntRec`** | `AnsNumRec` | `Gen-GT Cos` | `CL_Trap` | `Top10Hub` | `UniqSnap` | `Beats` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ref_B1a_PromptSim_1NN` | **`45.3%`** | `10.1%` | **`7.6%`** | `20.4%` | `0.574` | `52.4%` | `2.9%` | `99.7%` | `5.9` |
| `Arm_Frozen_v63` | **`34.4%`** | `10.5%` | **`7.3%`** | `17.7%` | `0.590` | `66.8%` | `7.3%` | `87.1%` | `7.0` |
| `Arm_TF_1Step` | **`40.6%`** | `11.8%` | **`8.6%`** | `13.3%` | `0.585` | `59.4%` | `8.6%` | `89.1%` | `7.0` |
| `Arm_Rollout_3Beat` | **`32.8%`** | `9.8%` | **`6.8%`** | `17.7%` | `0.575` | `63.5%` | `8.0%` | `85.9%` | `7.0` |

### View A Paired Bootstrap 95% CIs (`*` = 95% CI excludes 0)

| Comparison (`A - B`) | **`Δ SemR@1`** | `Δ AnsEntRec` | **`Δ NovelAnsEntRec`** | `Δ AnsNumRec` | `Δ Gen-GT Cos` |
|---|---:|---:|---:|---:|---:|
| `Arm_Rollout_3Beat_minus_Ref_B1a` | **`-12.5pp` [`-25.0`, `+0.0`]** | `+4.3pp` [`-1.2`, `+10.2`] | **`+0.6pp` [`-3.9`, `+6.1`]** | `-3.7pp` [`-13.1`, `+4.2`] | `+0.001` [`-0.043`, `+0.047`] |
| `Arm_Rollout_3Beat_minus_Arm_Frozen_v63` | **`-1.6pp` [`-9.4`, `+4.7`]** | `+1.0pp` [`-2.3`, `+5.2`] | **`+0.1pp` [`-2.1`, `+2.7`]** | `-1.4pp` [`-6.0`, `+3.3`] | `-0.015` [`-0.042`, `+0.012`] |
| `Arm_Rollout_3Beat_minus_Arm_TF_1Step` | **`-7.8pp` [`-17.2`, `+1.6`]** | `-0.4pp` [`-3.8`, `+3.9`] | **`-1.9pp` [`-4.3`, `+0.3`]** | `+2.5pp` [`-2.0`, `+7.3`] | `-0.010` [`-0.032`, `+0.012`] |
| `Arm_TF_1Step_minus_Arm_Frozen_v63` | **`+6.2pp` [`-1.6`, `+15.6`]** | `+1.4pp` [`-1.1`, `+3.7`] | **`+2.0pp` [`-0.2`, `+4.1`]** | `-3.9pp` [`-8.8`, `+0.5`] | `-0.005` [`-0.032`, `+0.022`] |
| `Arm_TF_1Step_minus_Ref_B1a` | **`-4.7pp` [`-15.6`, `+7.8`]** | `+4.7pp*` [`+0.4`, `+10.3`] | **`+2.5pp` [`-1.5`, `+7.2`]** | `-6.2pp` [`-16.7`, `+2.5`] | `+0.012` [`-0.032`, `+0.065`] |
| `Arm_Frozen_v63_minus_Ref_B1a` | **`-10.9pp` [`-23.4`, `+1.6`]** | `+3.3pp` [`-1.1`, `+9.2`] | **`+0.5pp` [`-3.6`, `+5.4`]** | `-2.4pp` [`-12.6`, `+7.9`] | `+0.016` [`-0.032`, `+0.074`] |

## 3. View B — Pure Continuous Closed-Loop Latent Metrics (`Val-64`) & Single-Step TF Val Sanity

| Arm | `CL_Cos_to_GT` | `64-way Latent SemR@1` | `CL_Trap (adj>0.85)` | `CL_Trap (prev>ref)` | `MeanStopBeat` | `RunawayRate` | `TF Val_Micro_Cos` | `TF Val_Macro_Cos` | `TF Val_Loss` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Arm_Frozen_v63` | `0.397` | `45.3%` | `3.0%` | `82.0%` | `6.7` | `17.2%` | `0.591` | `0.494` | `8.781` |
| `Arm_TF_1Step` | `0.394` | `46.9%` | `1.4%` | `75.8%` | `6.5` | `20.3%` | `0.590` | `0.495` | `8.514` |
| `Arm_Rollout_3Beat` | `0.403` | `43.8%` | `2.7%` | `80.1%` | `6.9` | `21.9%` | `0.552` | `0.487` | `8.934` |

## 4. 4 Fixed Chinese Showcase Prompts — Side-by-Side (1-NN Snapped & `T2_OracleGT_B1` Continuous Decode)

### `zh_hollywood_editing` — 好莱坞剪辑权
- **Prompt**: `在好莱坞，如果导演不具备影片的剪辑控制权，如何保障电影的艺术一致性呢？例如，詹姆斯·卡梅隆坚持亲自参与剪辑，但很多导演却无法这样做。`
- **GT / Ref**: `在好莱坞工业化体系中，导演失去最终剪辑权的现象确实普遍存在，但电影的艺术一致性往往通过多维度的协作机制得以保障。 这一复杂系统的运作逻辑可分为五个层面剖析： 权力制衡体系 这种精密的权利配比，恰是好莱坞维持产业规模与艺术创新动态平衡的关键所在。`
- **`Ref_B1a_PromptSim_1NN` (Bank 1-NN)**: `由于其强调对于文化和社会议题的重视，电影《黑豹》之所以获得成功，并在超级英雄电影中成为一股清流，是因为它开创了一种新的方式来展示这些主题。`
- **`Arm_Frozen_v63` [View A Snapped]**: `这些电影都是在剧情、赎”类似的影片。导演等方面与“肖申克的救使得这部电影成为了前所未作片，导演和演员都展示了这部电影有着让人难以忘怀完成制作。`
- **`Arm_Frozen_v63` [View B `T2_OracleGT_B1`]** (RT=`0.795`, beats=`5`): `当电影电影《如何导演剪辑不缺导演的电影形，适演导演影克·电影·情形并独当剧片，以下是以下些详点：`
- **`Arm_TF_1Step` [View A Snapped]**: `这些电影都是在剧情、赎”类似的影片。导演等方面与“肖申克的救有的电影。这部电影有着让人难以忘怀统故事，使得这部电影成为了前所未作片，导演和演员都展示了`
- **`Arm_TF_1Step` [View B `T2_OracleGT_B1`]** (RT=`0.762`, beats=`6`): `电影剧情如果导演的电影《导演卡克·麦伦斯本电影由才以具体的剪影，并适导演影《克莱斯影相以下是以一些步骤：共要点：`
- **`Arm_Rollout_3Beat` [View A Snapped]**: `这些电影都是在剧情、相似的电影：这部电影有着让人难以忘怀动的故事。使得这部电影成为了前所未明故事的风格，这部影片以倒叙手法展开，情节设计也让人流连忘返。`
- **`Arm_Rollout_3Beat` [View B `T2_OracleGT_B1`]** (RT=`0.753`, beats=`6`): `电影《为导演的电影电影同种情形的复制，配演克莱·麦斯电影·又突出的情影，以下是以一步：说骤：`

### `zh_tcm_hematuria` — 中医血尿
- **Prompt**: `根据患者症状：肉眼血尿、尿频、尿急、尿痛及尿常规检查结果红细胞满视野，肾B超无异常，以及舌象和脉象特点，请问该患者的首选用药是什么？`
- **GT / Ref**: `根据患者的症状表现：肉眼血尿、尿频、尿急、尿痛，以及尿常规检查结果显示红细胞满视野，加上肾B超无异常，这些症状指向下尿路的问题，最常见的可能是急性膀胱炎或尿路感染。 从中医的角度来说，这种情况多被视为湿热下注引起的病症。 常用的中药方剂有清热利湿的功效，如八正散。 因此，应在专业中医师的指导下进行个体化治疗。`
- **`Ref_B1a_PromptSim_1NN` (Bank 1-NN)**: `根据患者的症状和病史，首先考虑的诊断是急性泪腺炎。为了进一步明确诊断，建议进行以下检查：血常规：检查白细胞计数及分类，以了解是否存在细菌感染的`
- **`Arm_Frozen_v63` [View A Snapped]**: `这个病人的症状看起来很严喘，伴有头痛、发热、和黄疸，这些症状常见于肝气郁结所根据患者的症状表现，主要是气血亏虚和肾阳不足的症状。上有明显差异。`
- **`Arm_Frozen_v63` [View B `T2_OracleGT_B1`]** (RT=`0.797`, beats=`8`): `根据该患者的病症表现下，患血频、尿黄象，尿胞痛及低血异点，此中检示及患液临血性有点同时，该症者的症状出现是尿及异血，便会感起患症异血。的症生。`
- **`Arm_TF_1Step` [View A Snapped]**: `根据患者的症状表现，症状：出汗、乏力、胀、肠鸣便溏、舌苔白、低、白细胞偏低及血小板显根据患者的症状表现，主要是气血亏虚和肾阳不足的症状。存在显著差异。`
- **`Arm_TF_1Step` [View B `T2_OracleGT_B1`]** (RT=`0.831`, beats=`8`): `根据患者提到的病状症状，患血尿及B异胞，症状及尿血无频，尿血及白红异点，此且患者出现的症状感，异痛，尿血液可的形征。会导致肾血病。`
- **`Arm_Rollout_3Beat` [View A Snapped]**: `根据患者的症状表现，大和黄疸，这些症状提示有肝阳上亢的低、白细胞偏低及血小板显该患者的症状，从而引起四肢的缺血性症状气管哮喘，还有高血压，导致出血和斑疹等症状。`
- **`Arm_Rollout_3Beat` [View B `T2_OracleGT_B1`]** (RT=`0.845`, beats=`8`): `根据该患者的症状表现，患血频、尿白，症状及尿血无频，尿水及白血度，此症患者的症状普显出，尿痛，液血可患症出现的症状。常血肾病。`

### `zh_direct_qa` — 哈希表
- **Prompt**: `什么是哈希表？请简要说明它的平均查找时间复杂度。`
- **GT / Ref**: `哈希表是一种通过散列函数将键映射到数组槽位的数据结构。 在冲突较少的情况下，它的平均查找时间复杂度为O(1)。`
- **`Ref_B1a_PromptSim_1NN` (Bank 1-NN)**: `由于我无法直接生成图表或图像，但可以通过文字描述和示例来指导你如何创建哈希问题的可视化。以下是一个基于链地址法（Separate Chaining）的哈希表示例，以及可视化的分步说明：哈希表可视化示例（链地址法）`
- **`Arm_Frozen_v63` [View A Snapped]**: `“选择常数”通常指描述分宜性的关键要素，常用于生物分子的相互作用率的关键参数（如解离常数`
- **`Arm_Frozen_v63` [View B `T2_OracleGT_B1`]** (RT=`0.790`, beats=`5`): `哈间杂度是指其中的概念因能的形质，并能实现与其因度。的既性。以下是详细的说述：`
- **`Arm_TF_1Step` [View A Snapped]**: `常用于生物分子的相互作用“选择常数”通常指描述分率的关键参数（如解离常数抑制常数 K_i 等）。`
- **`Arm_TF_1Step` [View B `T2_OracleGT_B1`]** (RT=`0.777`, beats=`4`): `哈直杂度是指其中的定率因能的关性，通过实现分析并具体测试数其具因的定性。`
- **`Arm_Rollout_3Beat` [View A Snapped]**: `常用于生物分子的相互作用率的关键参数（如解离常数子间相互作用强度或反应效素浓度。这一结论是数学中的基本性所以结论是对的，任何数都等于零”这个说法出正确的结论。`
- **`Arm_Rollout_3Beat` [View B `T2_OracleGT_B1`]** (RT=`0.819`, beats=`6`): `哈子理解是由宇宙中的函度本的具体点，通过实现分析并分析目的定质。以下是详细的说述：详细说解述：`

### `zh_logic_math` — 48吨水池
- **Prompt**: `一个水池每小时进水12吨，同时排水4吨；水池总容量为48吨。请问从空池开始装满需要几小时？`
- **GT / Ref**: `水池每小时净进水12减4等于8吨。 48除以8等于6，因此装满需要6小时。`
- **`Ref_B1a_PromptSim_1NN` (Bank 1-NN)**: `一个棱长4分米的正方体容器装满水，体积为：4 × 4 × 4 = 64 \ 立方分米将这些水倒入长8分米、宽2.5分米的长方体容器后，水的体积保持不变。因此，水的高度是3.2 分米。`
- **`Arm_Frozen_v63` [View A Snapped]**: `将这些水倒入长8分米、后，水的体积保持不变。因此，宽为 8 分米。25分钟，游泳25分钟的游泳速度是每5分钟100米，因此有方程：`
- **`Arm_Frozen_v63` [View B `T2_OracleGT_B1`]** (RT=`0.781`, beats=`6`): `当水池每个水的吨水为1 4=120吨。当计水每池的流水含水期为0分时，因此每次水时流量为约0时。`
- **`Arm_TF_1Step` [View A Snapped]**: `将这些水倒入长8分米、后，水的体积保持不变。因此，宽为 8 分米。游泳25分钟的游泳速度是5分钟，因此总游泳时间是6×25小时35分钟。`
- **`Arm_TF_1Step` [View B `T2_OracleGT_B1`]** (RT=`0.833`, beats=`3`): `当水池每个水吨水为1 共160吨。计算每户输积的水量：`
- **`Arm_Rollout_3Beat` [View A Snapped]**: `将这些水倒入长8分米、器装满水，体积为：因此，宽为 8 分米。后，水的体积保持不变。游泳25分钟的游泳速度是5分钟，因此总游泳时间是6×255 × 30 = 150 分钟`
- **`Arm_Rollout_3Beat` [View B `T2_OracleGT_B1`]** (RT=`0.811`, beats=`4`): `当水池中池的水水为.共160吨。依计算计成用的数量：池的总量：`
