# Phase 5 v6 Reasoning Pure-`z_god` Gate Ablation Report (Task #107 evaluation)

- **Device**: `mps` | **Steps**: `700` | **Train / Unseen Val**: `1800 / 240`
- **Model seeds**: `[42, 43, 44]` | **Data seed (fixed val split)**: `42` | **Bootstrap**: `1000` resamples, 95% CI
- **Evaluated Arms**: `gated_deltanet_pure, gated_deltanet_ptrgen`
- **Param Parity (Arm B vs Arm A)**: N/A (hybrid1/arm_a not both evaluated)
- **Primary score**: pooled per-item latent R@1 (wht) over ['gate2a_multi_hop', 'gate2b_state_overwrite', 'gate5_paraphrase']
- **Decision rule**: winner iff top-arm CI lower bound > every other arm's CI upper bound; else tie
- **Decision**: **`tie`** — 95% CIs of the primary score overlap between `gated_deltanet_pure`, `gated_deltanet_ptrgen` (best mean `gated_deltanet_pure` 79.63 pp CI [75.69, 83.56]); no winner declared.
- **Tied arms**: `gated_deltanet_pure, gated_deltanet_ptrgen` | informational purity preference: `gated_deltanet_pure`

## 0. Zero-Parameter Baselines (same unseen val split, no training)

B0 = copy fact most similar to query; B1 = iterative hop (3 facts, excluding visited); B2 = last fact. Cell = R@1 (mean cos_tgt).

| Baseline | Space | G1 | G2A | G2B | G5 |
|---|---|---:|---:|---:|---:|
| B0 | raw | 100.0% (0.967) | 60.4% (0.558) | 0.0% (0.726) | 100.0% (0.789) |
| B1 | raw | 0.0% (0.490) | 70.8% (0.425) | 68.8% (0.355) | 0.0% (0.404) |
| B2 | raw | 33.3% (0.701) | 39.6% (0.455) | 68.8% (0.355) | 33.3% (0.554) |
| max cos(tgt, hardest distractor) | raw | 0.572 | 0.858 | 0.848 | 0.647 |
| B0 | wht | 100.0% (0.957) | 62.5% (0.395) | 0.0% (0.643) | 100.0% (0.718) |
| B1 | wht | 0.0% (0.335) | 72.9% (0.227) | 91.7% (0.221) | 0.0% (0.217) |
| B2 | wht | 33.3% (0.619) | 45.8% (0.291) | 91.7% (0.221) | 33.3% (0.418) |
| max cos(tgt, hardest distractor) | wht | 0.457 | 0.813 | 0.808 | 0.526 |

## 1. Latent Scorecard (pooled per-item over seeds, mean [95% bootstrap CI], whitened space)

| Arm | Params | Primary R@1 | G1 R@1 | G1 cos_tgt | G2A R@1 | G2A cos_tgt | G2B R@1 | G2B cos_tgt | G5 R@1 | G5 cos_tgt | G3 Routing F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_pure` | 17,141,831 | 79.6% [75.7, 83.6] | 88.2% [82.6, 93.1] | 0.582 [0.573, 0.592] | 49.3% [41.7, 57.6] | 0.635 [0.626, 0.643] | 100.0% [100.0, 100.0] | 0.724 [0.716, 0.731] | 89.6% [84.7, 94.4] | 0.579 [0.570, 0.589] | 0.981 |
| `gated_deltanet_ptrgen` | 18,146,962 | 76.9% [72.5, 80.8] | 77.8% [70.8, 84.7] | 0.623 [0.595, 0.651] | 51.4% [43.8, 59.7] | 0.629 [0.619, 0.638] | 99.3% [97.9, 100.0] | 0.702 [0.694, 0.709] | 79.9% [72.9, 86.1] | 0.561 [0.550, 0.572] | 0.956 |
| _B0 copy-best-fact (wht)_ | 0 | 54.2% | 100.0% | 0.957 | 62.5% | 0.395 | 0.0% | 0.643 | 100.0% | 0.718 | — |
| _B1 iter-hop (wht)_ | 0 | 54.9% | 0.0% | 0.335 | 72.9% | 0.227 | 91.7% | 0.221 | 0.0% | 0.217 | — |
| _B2 last-fact (wht)_ | 0 | 56.9% | 33.3% | 0.619 | 45.8% | 0.291 | 91.7% | 0.221 | 33.3% | 0.418 | — |

### 1b. Per-Seed Means (latent R@1, wht)

| Arm | Seed | Primary | G1 | G2A | G2B | G5 | G3 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_pure` | 42 | 79.2% | 87.5% | 47.9% | 100.0% | 89.6% | 1.000 |
| `gated_deltanet_pure` | 43 | 79.2% | 89.6% | 45.8% | 100.0% | 91.7% | 1.000 |
| `gated_deltanet_pure` | 44 | 80.6% | 87.5% | 54.2% | 100.0% | 87.5% | 0.942 |
| `gated_deltanet_ptrgen` | 42 | 79.2% | 83.3% | 50.0% | 100.0% | 87.5% | 1.000 |
| `gated_deltanet_ptrgen` | 43 | 75.7% | 72.9% | 56.2% | 97.9% | 72.9% | 1.000 |
| `gated_deltanet_ptrgen` | 44 | 75.7% | 77.1% | 47.9% | 100.0% | 79.2% | 0.867 |

### 1c. Closed-Loop `SimplexFlowBrocaV43` Metrics (pooled over seeds, mean [95% CI])

| Arm | G1 Hit | G1 Leak | G2A Exact | G2B Exact | G2 Combined | G3 Forced-0 | G3 Causal Lift | G5 Hit | G5 Leak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_pure` | 6.2% [2.1, 11.5] | 1.0% [0.0, 3.1] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `gated_deltanet_ptrgen` | 7.3% [2.1, 12.5] | 2.1% [0.0, 5.2] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |

### 1d. Gate 5 Paraphrase — Model `cos_tgt` vs B0 Copy-Best-Fact `cos_tgt`

| Arm | Model R@1 (wht) | Model cos_tgt (wht) | B0 cos_tgt (wht) | Δ wht | Model cos_tgt (raw) | B0 cos_tgt (raw) | Δ raw |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_pure` | 89.6% [84.7, 94.4] | 0.579 [0.570, 0.589] | 0.718 | -0.139 | 0.694 [0.687, 0.702] | 0.789 | -0.095 |
| `gated_deltanet_ptrgen` | 79.9% [72.9, 86.1] | 0.561 [0.550, 0.572] | 0.718 | -0.156 | 0.682 [0.673, 0.690] | 0.789 | -0.107 |

## 2. Selector & `A_active` Rollout Diagnostics (mean over seeds)

| Arm | `loss_selector` (final, seed 0) | `selector_top1_hit%` | `selector_top6_recall%` | `mean_sink_prob` | `A_active` Target Cov% | G2B cos (wht / raw) |
|---|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_pure` | 0.9571 | 66.6% | 92.1% | 0.136 | 78.8% | 0.724 / 0.785 |
| `gated_deltanet_ptrgen` | 0.5966 | 77.5% | 99.3% | 0.114 | 95.3% | 0.702 / 0.769 |

### 2b. Pointer-Generator Diagnostics (`gated_deltanet_ptrgen`, mean over seeds)

| Arm | `loss_ptr` | `loss_ptr_gate` | G1 `ptr_pi` | G2A `ptr_pi` | G2B `ptr_pi` | G5 Paraphrase `ptr_pi` | Direct `ptr_pi` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_pure` | 0.0000 | 0.0000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `gated_deltanet_ptrgen` | 0.0026 | 0.1250 | 0.221 | 0.012 | 0.001 | 0.059 | 0.001 |

## 3. Gate 4 Side-by-Side Decoded `<think>` + `<answer>` Examples (seed 0)

### Arm: `gated_deltanet_pure`
- **[direct_zero_think]** Prompt: `HTTP状态码503代表什么？`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `表示043理客户的资源在服务找到。` (GT: `503表示服务端暂时过载或维护中，当前无法处理请求。`)
- **[direct_zero_think]** Prompt: `What is an idempotent API?`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `ATP hit an intifia es that trese escuded and returned a respones.` (GT: `An idempotent API yields the same state across repeated identical calls.`)
- **[gate1_multi_entity]** Prompt: `缓存Sigma负责部署镜像，指标为295；索引Lyra负责激活热备，指标为535；曙光云谷负责刷新路由，指标为785。请问曙光云谷实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `光云设置，动目责动启动。 | 指标，排除50对性干扰。`
  - `<answer>`: `问曙光云谷技量负责，指标为60。` (GT: `曙光云谷负责刷新路由，指标为785。`)
- **[gate1_multi_entity]** Prompt: `翠微信息负责清理缓存，指标为415；曜石光电负责重建索引，指标为295；沧溟海工负责刷新路由，指标为665。请问翠微信息实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `翠云设定，动件目标启动。 | 指标40，核查对不干扰。`
  - `<answer>`: `翠云负翠微信数量负责，指标为460。` (GT: `翠微信息负责清理缓存，指标为415。`)
- **[gate5_paraphrase]** Prompt: `网关Zeta负责清理缓存，指标为665；瀚海精密负责重建索引，指标为535；调度Orion负责激活热备，指标为785。换种说法讲讲网关Zeta的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `网定度技，启动调动。 | 核标标为60，对核反杀。`
  - `<answer>`: `清算网络上的重值数值是至40，其60，它作途是降复。` (GT: `网关Zeta的数值是665，它的工作是清理缓存。`)
- **[gate5_paraphrase]** Prompt: `节点Vega负责刷新路由，指标为785；腾跃机电负责重建索引，指标为535；引擎Draco负责激活热备，指标为415。换种说法讲讲腾跃机电的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `腾索定器，激可攻动移动。 | 指标，核205对性修录。`
  - `<answer>`: `负到腾机的重值负输，指值是2。` (GT: `腾跃机电的数值是535，它的工作是重建索引。`)
- **[gate2a_multi_hop]** Prompt: `索引Lyra状态为休眠；节点Vega连向内核Sirius；瀚海精密状态为饱和；翠微信息调用总线Rigel；扶摇航天连向索引Lyra；曜石光电调用节点Vega；内核Sirius连向瀚海精密；总线Rigel连向扶摇航天。请追踪翠微信息目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `首点：翠微调连向摇航天。 | 次跳：次l连向瀚迷航天。 | 三线：希符连向转航天。 | 状态：终头化为卡海状态。`
  - `<answer>`: `微明状态最终为 为态。` (GT: `翠微信息最终状态为休眠。`)
  - `force_zero_think=True`: `微明控最终态为l标为态。`
- **[gate2a_multi_hop]** Prompt: `缓存Sigma状态为休眠；引擎Draco调用翠微信息；索引Lyra状态为饱和；康泰基因调用总线Rigel；翠微信息连向扶摇航天；扶摇航天连向索引Lyra；内核Sirius连向缓存Sigma；总线Rigel连向内核Sirius。请追踪引擎Draco目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `首序：翠jo调用令信跳。 | 跳次：连云l连向命失频。 | 三：LIM跳换连跳。 | 关态：缓状态为La状态。`
  - `<answer>`: `Dote最终状态为标#。` (GT: `引擎Draco最终状态为饱和。`)
  - `force_zero_think=True`: `Torg最终态为Dm标为饱。`
- **[gate2b_state_overwrite]** Prompt: `内核Sirius初版指标为665；随后指标调整为295；此外机架编号为D9。经核对后内核Sirius的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `初始录：I8录量为60。 | 更新改为：102607。 | 号除干扰，确认确值50。`
  - `<answer>`: `核终NIric指量最终为1050，已经由6080更新。` (GT: `内核Sirius最终指标为295，已由665更新。`)
  - `force_zero_think=True`: `V.Ili核的最终指标为1050，已经由6080更新。`
- **[gate2b_state_overwrite]** Prompt: `康泰基因初版指标为785；随后指标调整为665；此外机架编号为D9。经核对后康泰基因的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `记录：初因录量为560。 | 更新改为：186070。 | 排除干扰，确认正扰60。`
  - `<answer>`: `康泰指标指示数量最终为65，已1600更新。` (GT: `康泰基因最终指标为665，已由785更新。`)
  - `force_zero_think=True`: `平际数标指数指标为最后65，已由600更新。`

### Arm: `gated_deltanet_ptrgen`
- **[direct_zero_think]** Prompt: `HTTP状态码503代表什么？`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `请问户204处的资源源在服务上找到。` (GT: `503表示服务端暂时过载或维护中，当前无法处理请求。`)
- **[direct_zero_think]** Prompt: `What is an idempotent API?`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `What is an isated the quent escuded and returnde a response.` (GT: `An idempotent API yields the same state across repeated identical calls.`)
- **[gate1_multi_entity]** Prompt: `缓存Sigma负责部署镜像，指标为295；索引Lyra负责激活热备，指标为535；曙光云谷负责刷新路由，指标为785。请问曙光云谷实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `光云定，启动目标启动。 | 指对标，10205修制。`
  - `<answer>`: `曙光云数值的数值是160，它是用登工。` (GT: `曙光云谷负责刷新路由，指标为785。`)
- **[gate1_multi_entity]** Prompt: `翠微信息负责清理缓存，指标为415；曜石光电负责重建索引，指标为295；沧溟海工负责刷新路由，指标为665。请问翠微信息实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `翠明目标，动石理锁启动。 | 核标40指，对标录调断。`
  - `<answer>`: `数据曜光电的数值为360是它的发工。` (GT: `翠微信息负责清理缓存，指标为415。`)
- **[gate5_paraphrase]** Prompt: `网关Zeta负责清理缓存，指标为665；瀚海精密负责重建索引，指标为535；调度Orion负责激活热备，指标为785。换种说法讲讲网关Zeta的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `Apt指码按e重动。 | 核标60，对指编变5。`
  - `<answer>`: `网rChte的数值是 50，其作是调换。` (GT: `网关Zeta的数值是665，它的工作是清理缓存。`)
- **[gate5_paraphrase]** Prompt: `节点Vega负责刷新路由，指标为785；腾跃机电负责重建索引，指标为535；引擎Draco负责激活热备，指标为415。换种说法讲讲腾跃机电的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `腾机锁定，动目致动推动。 | 对变指标，核制20输5。`
  - `<answer>`: `传输的值是非0的是工作0。` (GT: `腾跃机电的数值是535，它的工作是重建索引。`)
- **[gate2a_multi_hop]** Prompt: `索引Lyra状态为休眠；节点Vega连向内核Sirius；瀚海精密状态为饱和；翠微信息调用总线Rigel；扶摇航天连向索引Lyra；曜石光电调用节点Vega；内核Sirius连向瀚海精密；总线Rigel连向扶摇航天。请追踪翠微信息目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `首点：翠l调用跳摇航天。 | 次跳：zel连向瀚航天。 | 三线：智l连向微追踪天。 | 状态：密精态为饱海状态。`
  - `<answer>`: `最终态为状态状态为。` (GT: `翠微信息最终状态为休眠。`)
  - `force_zero_think=True`: `最终态联网状态最为0-断为态。`
- **[gate2a_multi_hop]** Prompt: `缓存Sigma状态为休眠；引擎Draco调用翠微信息；索引Lyra状态为饱和；康泰基因调用总线Rigel；翠微信息连向扶摇航天；扶摇航天连向索引Lyra；内核Sirius连向缓存Sigma；总线Rigel连向内核Sirius。请追踪引擎Draco目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `首跳：ID高C索器启动。 | 追入Ril连向次z连流。 | 三：Lil连向跳mus。 | 态缓存Sgma为状态。`
  - `<answer>`: `最终状态为D0为态。` (GT: `引擎Draco最终状态为饱和。`)
  - `force_zero_think=True`: `最终状态擎D态为0为态。`
- **[gate2b_state_overwrite]** Prompt: `内核Sirius初版指标为665；随后指标调整为295；此外机架编号为D9。经核对后内核Sirius的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `tus初记录为：4060 | 更新改为：103600。 | 号除干扰，确认确值10。`
  - `<answer>`: `最终数标指标iLI为950160，已经由6080更新。` (GT: `内核Sirius最终指标为295，已由665更新。`)
  - `force_zero_think=True`: `最终数标指版指标为i660，10，已经由608更0更新。`
- **[gate2b_state_overwrite]** Prompt: `康泰基因初版指标为785；随后指标调整为665；此外机架编号为D9。经核对后康泰基因的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `初始记录：数因是2065 | 更新修写为：12060。 | 号除干扰，确认确值60。`
  - `<answer>`: `康泰指标最终指标为20660，已820更新。` (GT: `康泰基因最终指标为665，已由785更新。`)
  - `force_zero_think=True`: `基因最新指标指标为20660，已820更新。`
