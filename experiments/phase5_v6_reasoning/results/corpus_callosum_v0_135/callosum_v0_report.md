# Corpus Callosum v0 — 3-Arm Innovation-Flow Controlled Probe Report (#135)

- **Device**: `mps` | **Seed**: `42` | **Steps**: `1500` | **Batch Size**: `256` | **LR**: `0.0008` | **Elapsed**: `1815.3s`
- **Cache Split**: `train_turns=3600` (`micro=59659`, `macro=8952`) | `val_turns=400` (`micro=2674`, `macro=1011`)

## 1. Val Micro-Beat Latent Scorecard

| Arm | Params | `top1_wht` | `oracle_bo4` | `CopyPrevTrap` | `pair_cos(K=4)` | `pred_par_E` (`gt`) | `orth_top1` | `orth_ora` | `OracleAcc` | `BranchEnt` | `alpha` | `beta` | `rho` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `legacy_v63_no_ptr` | `13.92M` | `0.668` | `0.716` | **`8.8%`** | `0.820` | `0.223` (`0.149`, `1.50x`) | **`0.617`** | `0.668` | `45.2%` | `1.38` | `0.00` | `0.00` | `1.00` |
| `callosum_full_u_indep4` | `12.22M` | `0.621` | `0.652` | **`26.9%`** | `0.233` | `0.277` (`0.149`, `1.86x`) | **`0.563`** | `0.594` | `71.3%` | `1.38` | `0.00` | `0.00` | `1.00` |
| `callosum_delta_v0` | `12.55M` | `0.466` | `0.517` | **`59.3%`** | `0.267` | `0.265` (`0.149`, `1.78x`) | **`0.384`** | `0.442` | `62.6%` | `1.38` | `0.29` | `0.65` | `0.95` |

## 2. Val Macro-Sentence Latent Scorecard

| Arm | Params | `top1_wht` | `oracle_bo4` | `CopyPrevTrap` | `pair_cos(K=4)` | `pred_par_E` (`gt`) | `orth_top1` | `orth_ora` | `OracleAcc` | `BranchEnt` | `alpha` | `beta` | `rho` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `legacy_v63_no_ptr` | `13.92M` | `0.538` | `0.636` | **`41.6%`** | `0.724` | `0.401` (`0.239`, `1.68x`) | **`0.393`** | `0.502` | `44.1%` | `1.39` | `0.00` | `0.00` | `1.00` |
| `callosum_full_u_indep4` | `12.22M` | `0.432` | `0.523` | **`39.4%`** | `0.177` | `0.252` (`0.239`, `1.06x`) | **`0.295`** | `0.382` | `60.4%` | `1.39` | `0.00` | `0.00` | `1.00` |
| `callosum_delta_v0` | `12.55M` | `0.400` | `0.504` | **`66.3%`** | `0.249` | `0.270` (`0.239`, `1.13x`) | **`0.253`** | `0.351` | `54.8%` | `1.38` | `0.31` | `0.65` | `0.98` |

## 3. Closed-Loop Multi-Beat Write-Back Rollout Scorecard (`disable_pointer=True`)

| Arm | `CL RT` | `CL SemR@1` | `EntRec` | `NonStut` | `UTF8` | `CopyPrevTrap_CL` | `AdjBeatCos_CL` | `StopBeat` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `legacy_v63_no_ptr` | `0.812` | `62.5%` | `33.3%` | `99.3%` | `100.0%` | **`64.5%`** | `0.330` | `7.88` |
| `callosum_full_u_indep4` | `0.779` | `56.2%` | `32.1%` | `99.1%` | `100.0%` | **`77.7%`** | `0.400` | `8.00` |
| `callosum_delta_v0` | `0.758` | `31.2%` | `38.3%` | `99.1%` | `100.0%` | **`82.3%`** | `0.359` | `10.19` |

## 4. Acceptance Gates Evaluation (vs Arm 0 `legacy_v63_no_ptr`)

| Arm | Gate | Status | Criterion | Observed |
|---|---|---|---|---|
| `callosum_full_u_indep4` | `gate1_trap_collapse` | FAIL | `micro CopyPrevTrap < 15.0% AND <= Arm0 - 10.0pp` | `26.9% (Arm0=8.8%)` |
| `callosum_full_u_indep4` | `gate2_orth_progression` | FAIL | `micro orth_dir_cos >= Arm0 + 0.030 AND pred_par_E/gt_par_E < 1.80x` | `orth=0.563 (Arm0=0.617), par_ratio=1.86x (Arm0=1.50x)` |
| `callosum_full_u_indep4` | `gate3_multimodal_diversity` | **PASS** | `micro pair_cos < 0.65 AND branch_ent > 1.10 AND oracle_acc > 35.0%` | `pair_cos=0.233, ent=1.38, oracle_acc=71.3%` |
| `callosum_full_u_indep4` | `gate4_fidelity_and_closed_loop` | FAIL | `micro top1_wht >= Arm0 - 0.010 AND CL_Trap <= Arm0 AND CL_RT >= 0.80 AND NonStut >= 90%` | `wht=0.621 (Arm0=0.668), CL_Trap=77.7% (Arm0=64.5%), CL_RT=0.779, NonStut=99.1%` |
| `callosum_full_u_indep4` | **OVERALL** | 1/4 PASS | - | - |
| `callosum_delta_v0` | `gate1_trap_collapse` | FAIL | `micro CopyPrevTrap < 15.0% AND <= Arm0 - 10.0pp` | `59.3% (Arm0=8.8%)` |
| `callosum_delta_v0` | `gate2_orth_progression` | FAIL | `micro orth_dir_cos >= Arm0 + 0.030 AND pred_par_E/gt_par_E < 1.80x` | `orth=0.384 (Arm0=0.617), par_ratio=1.78x (Arm0=1.50x)` |
| `callosum_delta_v0` | `gate3_multimodal_diversity` | **PASS** | `micro pair_cos < 0.65 AND branch_ent > 1.10 AND oracle_acc > 35.0%` | `pair_cos=0.267, ent=1.38, oracle_acc=62.6%` |
| `callosum_delta_v0` | `gate4_fidelity_and_closed_loop` | FAIL | `micro top1_wht >= Arm0 - 0.010 AND CL_Trap <= Arm0 AND CL_RT >= 0.80 AND NonStut >= 90%` | `wht=0.466 (Arm0=0.668), CL_Trap=82.3% (Arm0=64.5%), CL_RT=0.758, NonStut=99.1%` |
| `callosum_delta_v0` | **OVERALL** | 1/4 PASS | - | - |

## 5. Verbatim Bilingual Showcase Outputs (Side-by-Side Across Arm 0 / Arm 1 / Arm 2)

### `zh_direct_qa` (`zh`)
- **Prompt**: `什么是哈希表？请简要说明它的平均查找时间复杂度。`

| Arm | `RT` | `NonStut` | `<think>` | `<answer>` |
|---|---:|---:|---|---|
| `legacy_v63_no_ptr` | `0.754` | `100.0%` | `好的，问是问题是“用户道 \| 所现的概念， \| 因此是在相和的 \| 因此即相值是有 \| 差为 30， \| 即3.50，` | `哈复杂度是指列子数中的定据和具体的问题的定度，以便应用于原件之间的分能度和时间的定率。` |
| `callosum_full_u_indep4` | `0.714` | `100.0%` | `好的，我问题用户是要解平 \| 题问题的含度： \| 因此，需要确能的其 \| 所以因此需要说明度。 \| 因此，所能需要说述 \| 因此，需要说明相` | `我所单子的定程度是描述的某种变度的具式的过程，以下是其具体的概述和分成具体的描述：算法定义组成的理：A化式本共系构成的流程` |
| `callosum_delta_v0` | `0.653` | `100.0%` | `嗯，问用户是指用何足 \| 量更称， \| if = 1 = 5 num度复sum= 18. \| 于是，就能被复应的情度： \| def = reverse(nums= 1* \|  而是有所f的进件提醒，` | `数学是希的常年的希字很多是一例如4，这里一下是ser查的代表h的一刻：这是rex4,列表的题的确思是： A学"现系的结义[` |

### `en_direct_qa` (`en`)
- **Prompt**: `What is the boiling point of water at standard atmospheric pressure?`

| Arm | `RT` | `NonStut` | `<think>` | `<answer>` |
|---|---:|---:|---|---|
| `legacy_v63_no_ptr` | `0.909` | `97.9%` | `(0-think)` | `The point of the boiling standard is point standard  atmospheric and water pressure of the boiling pressure in and atmospheric in pressure and atmospheric, including, and there like techniques, the face to take, the have pressure and the boiling, and their is classified of nature. ` |
| `callosum_full_u_indep4` | `0.872` | `97.5%` | `(0-think)` | `The boiling of a point standard point and  are atmospheric pressure and boiling.` |
| `callosum_delta_v0` | `0.842` | `100.0%` | `(0-think)` | `The boiling of the atmospheric that is boiling standard atmospheric point boiling, str, and the boiling point of the ` |

### `zh_logic_math` (`zh`)
- **Prompt**: `一个水池每小时进水12吨，同时排水4吨；水池总容量为48吨。请问从空池开始装满需要几小时？`

| Arm | `RT` | `NonStut` | `<think>` | `<answer>` |
|---|---:|---:|---|---|
| `legacy_v63_no_ptr` | `0.756` | `100.0%` | `好吧，我正看这个问题 \| ，主题是想是题目一 \| 140里， \| 即104=20， \| 即140+25= \| 150时。` | `每时从空池节出水吨队：1吨时进水池含多，总容约20吨水。计算所需时的数量为：节计总数量间表：` |
| `callosum_full_u_indep4` | `0.736` | `90.5%` | `好的，我这个 \| 决这个问题。 \| 要的是空池的水里 \| 2为140， \| 所以4+1025= \| 4=250，` | `排间1120时，整量11为20时。12 量。` |
| `callosum_delta_v0` | `0.706` | `99.0%` | `好我，我现在解决这个问题 \| ，是精空营成清a小 \| 为30, result= 124时5时0*4, \|  result_result = string = 13时 =310*0. \|  result_3_string_string =1 = 120 =3. \| string_=_string_string(1 =1 = 5 3.` | `时程室需在140吨，方间为 140ct25分. 15 xt50分。t50 mes。20 + 2Co3室 is 2 38 c a 38) c. the following and the steps:sample` |

### `zh_multihop_entity` (`zh`)
- **Prompt**: `节点Orion连向网关Lyra；网关Lyra状态为降级；节点Draco连向缓存Vega；缓存Vega状态为正常。请问节点Orion最终处于何种状态？`

| Arm | `RT` | `NonStut` | `<think>` | `<answer>` |
|---|---:|---:|---|---|
| `legacy_v63_no_ptr` | `0.721` | `100.0%` | `(0-think)` | `它会处于向缓态连接流程的处于连接/应的文本程序，即处被处于期缓文本的流存节点的区域。` |
| `callosum_full_u_indep4` | `0.767` | `100.0%` | `(0-think)` | `当需要正在输入条件下，需要正置在输入条件下骤来即将处到随置输入随态条存。将现进到输入的条置：` |
| `callosum_delta_v0` | `0.660` | `100.0%` | `(0-think)` | `利于无网*c=利存A无维地网a区无\不错v= 网aiva区平处分无传7` |

### `en_multihop_entity` (`en`)
- **Prompt**: `Service Atlas calls Broker Nova; Broker Nova routes to Cache Helix; Cache Helix status is throttled; Service Titan calls Cache Mira; Cache Mira status is healthy. What is the final status of Service Atlas?`

| Arm | `RT` | `NonStut` | `<think>` | `<answer>` |
|---|---:|---:|---|---|
| `legacy_v63_no_ptr` | `0.884` | `99.3%` | `(0-think)` | `The is a broker rot broker th led healthy routes t is a service is th service calls titan is service to service and healthy in the broker.Atl, Broker, Cache as nova, and cache, the titan rot is li and, and Service the Calls, Mira as. Broker, and rot is a li cache broker of ` |
| `callosum_full_u_indep4` | `0.829` | `100.0%` | `(0-think)` | `Atl Broker is Cache SERVICE.Atl cache The Broker.` |
| `callosum_delta_v0` | `0.764` | `96.4%` | `(0-think)` | `Atl service Broker cache As of calls, Service, Broker, th callled in the service to atl broker Service calls of ` |

### `en_code_debug` (`en`)
- **Prompt**: `In Python, nums = [1, 2, 3, 4]; res = [x * 2 for x in nums if x % 2 == 0]. What is sum(res) and why?`

| Arm | `RT` | `NonStut` | `<think>` | `<answer>` |
|---|---:|---:|---|---|
| `legacy_v63_no_ptr` | `0.898` | `100.0%` | `The title is python  \| for nums of  \| x = 2 = int(1] \| 3, 4) in 2 \| 2] ^2 = [is (1, 4] \| x = 2x(3 (1) ^ 2.` | `x = [2(int(3, 2, 1)]` |
| `callosum_full_u_indep4` | `0.908` | `100.0%` | `The Solve for  \| publicing \| int = x= [2) =  \| 1 is (2, 4, 25] \| x = int = [2, 4) ^  \| x =2) ^(x = 4.` | `x=3) int = 4(42,2) ^5.` |
| `callosum_delta_v0` | `0.873` | `100.0%` | `The given the following  \| including  \| x == n)+(x = \|  x=+))^x(== \| =x)+)^(== \| =[x)^积)^===` | `24 for = 283.30]` |
