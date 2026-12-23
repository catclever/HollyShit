# Phase 5 v6 Reasoning Pure-`z_god` Gate Ablation Report (Task #107 evaluation)

- **Device**: `mps` | **Steps**: `700` | **Train / Unseen Val**: `1800 / 240`
- **Model seeds**: `[42]` | **Data seed (fixed val split)**: `42` | **Bootstrap**: `1000` resamples, 95% CI
- **Evaluated Arms**: `gated_deltanet_ptrgen, gated_deltanet_ptrgen_tan, gated_deltanet_ptrgen_roll, gated_deltanet_ptrgen_tan_roll`
- **Param Parity (Arm B vs Arm A)**: N/A (hybrid1/arm_a not both evaluated)
- **Primary score**: pooled per-item latent R@1 (wht) over ['gate2a_multi_hop', 'gate2b_state_overwrite', 'gate5_paraphrase']
- **Decision rule**: winner iff top-arm CI lower bound > every other arm's CI upper bound; else tie
- **Decision**: **`tie`** — 95% CIs of the primary score overlap between `gated_deltanet_ptrgen`, `gated_deltanet_ptrgen_tan`, `gated_deltanet_ptrgen_tan_roll`, `gated_deltanet_ptrgen_roll` (best mean `gated_deltanet_ptrgen` 70.14 pp CI [63.19, 77.78]); no winner declared.
- **Tied arms**: `gated_deltanet_ptrgen, gated_deltanet_ptrgen_tan, gated_deltanet_ptrgen_tan_roll, gated_deltanet_ptrgen_roll` | informational purity preference: `gated_deltanet_ptrgen`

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
| `gated_deltanet_ptrgen` | 18,077,973 | 70.1% [63.2, 77.8] | 39.6% [27.1, 52.1] | 0.572 [0.550, 0.596] | 45.8% [31.2, 60.4] | 0.654 [0.640, 0.671] | 100.0% [100.0, 100.0] | 0.746 [0.733, 0.759] | 64.6% [50.0, 77.1] | 0.585 [0.566, 0.604] | 1.000 |
| `gated_deltanet_ptrgen_tan` | 18,077,976 | 68.8% [61.1, 75.7] | 43.8% [29.2, 58.3] | 0.575 [0.553, 0.598] | 45.8% [31.2, 60.4] | 0.657 [0.641, 0.673] | 100.0% [100.0, 100.0] | 0.745 [0.732, 0.758] | 60.4% [45.8, 72.9] | 0.581 [0.560, 0.601] | 1.000 |
| `gated_deltanet_ptrgen_roll` | 19,076,438 | 68.1% [61.1, 75.0] | 47.9% [35.4, 62.5] | 0.585 [0.562, 0.611] | 41.7% [27.1, 56.2] | 0.652 [0.636, 0.669] | 100.0% [100.0, 100.0] | 0.751 [0.737, 0.764] | 62.5% [50.0, 75.1] | 0.594 [0.574, 0.612] | 1.000 |
| `gated_deltanet_ptrgen_tan_roll` | 19,076,441 | 68.8% [61.1, 76.4] | 39.6% [27.1, 54.2] | 0.567 [0.545, 0.589] | 47.9% [33.3, 62.5] | 0.653 [0.638, 0.669] | 97.9% [93.8, 100.0] | 0.665 [0.651, 0.679] | 60.4% [45.8, 75.0] | 0.582 [0.562, 0.600] | 1.000 |
| _B0 copy-best-fact (wht)_ | 0 | 54.2% | 100.0% | 0.957 | 62.5% | 0.395 | 0.0% | 0.643 | 100.0% | 0.718 | — |
| _B1 iter-hop (wht)_ | 0 | 54.9% | 0.0% | 0.335 | 72.9% | 0.227 | 91.7% | 0.221 | 0.0% | 0.217 | — |
| _B2 last-fact (wht)_ | 0 | 56.9% | 33.3% | 0.619 | 45.8% | 0.291 | 91.7% | 0.221 | 33.3% | 0.418 | — |

### 1b. Per-Seed Means (latent R@1, wht)

| Arm | Seed | Primary | G1 | G2A | G2B | G5 | G3 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 42 | 70.1% | 39.6% | 45.8% | 100.0% | 64.6% | 1.000 |
| `gated_deltanet_ptrgen_tan` | 42 | 68.8% | 43.8% | 45.8% | 100.0% | 60.4% | 1.000 |
| `gated_deltanet_ptrgen_roll` | 42 | 68.1% | 47.9% | 41.7% | 100.0% | 62.5% | 1.000 |
| `gated_deltanet_ptrgen_tan_roll` | 42 | 68.8% | 39.6% | 47.9% | 97.9% | 60.4% | 1.000 |

### 1c. Closed-Loop `SimplexFlowBrocaV43` Metrics (pooled over seeds, mean [95% CI])

| Arm | G1 Hit | G1 Leak | G2A Exact | G2B Exact | G2 Combined | G3 Forced-0 | G3 Causal Lift | G5 Hit | G5 Leak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `gated_deltanet_ptrgen_tan` | 6.2% [0.0, 18.8] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `gated_deltanet_ptrgen_roll` | 6.2% [0.0, 18.8] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| `gated_deltanet_ptrgen_tan_roll` | 6.2% [0.0, 18.8] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |

### 1d. Gate 5 Paraphrase — Model `cos_tgt` vs B0 Copy-Best-Fact `cos_tgt`

| Arm | Model R@1 (wht) | Model cos_tgt (wht) | B0 cos_tgt (wht) | Δ wht | Model cos_tgt (raw) | B0 cos_tgt (raw) | Δ raw |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 64.6% [50.0, 77.1] | 0.585 [0.566, 0.604] | 0.718 | -0.132 | 0.700 [0.686, 0.714] | 0.789 | -0.088 |
| `gated_deltanet_ptrgen_tan` | 60.4% [45.8, 72.9] | 0.581 [0.560, 0.601] | 0.718 | -0.137 | 0.697 [0.682, 0.711] | 0.789 | -0.092 |
| `gated_deltanet_ptrgen_roll` | 62.5% [50.0, 75.1] | 0.594 [0.574, 0.612] | 0.718 | -0.124 | 0.706 [0.691, 0.719] | 0.789 | -0.083 |
| `gated_deltanet_ptrgen_tan_roll` | 60.4% [45.8, 75.0] | 0.582 [0.562, 0.600] | 0.718 | -0.136 | 0.697 [0.683, 0.711] | 0.789 | -0.091 |

## 2. Selector & `A_active` Rollout Diagnostics (mean over seeds)

| Arm | `loss_selector` (final, seed 0) | `selector_top1_hit%` | `selector_top6_recall%` | `mean_sink_prob` | `A_active` Target Cov% | G2B cos (wht / raw) |
|---|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 0.5949 | 70.1% | 99.2% | 0.105 | 94.6% | 0.746 / 0.802 |
| `gated_deltanet_ptrgen_tan` | 0.5950 | 68.0% | 99.5% | 0.108 | 94.8% | 0.745 / 0.801 |
| `gated_deltanet_ptrgen_roll` | 0.5952 | 72.7% | 99.5% | 0.104 | 94.9% | 0.751 / 0.805 |
| `gated_deltanet_ptrgen_tan_roll` | 0.5952 | 72.7% | 99.5% | 0.107 | 94.9% | 0.665 / 0.739 |

### 2b. Pointer-Generator Diagnostics (mean over seeds, `macro_pi / micro_pi`)

| Arm | `loss_ptr` | `loss_ptr_gate` | `loss_froll` | G1 `ptr_pi` (mac/mic) | G2A `ptr_pi` (mac/mic) | G2B `ptr_pi` (mac/mic) | G5 Paraphrase `ptr_pi` (mac/mic) | Direct `ptr_pi` (mac/mic) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 0.0157 | 0.3192 | 0.0000 | 0.207 / 0.101 | 0.209 / 0.095 | 0.210 / 0.091 | 0.209 / 0.095 | 0.202 / 0.087 |
| `gated_deltanet_ptrgen_tan` | 0.0164 | 0.3186 | 0.0000 | 0.207 / 0.098 | 0.207 / 0.095 | 0.209 / 0.090 | 0.208 / 0.094 | 0.202 / 0.087 |
| `gated_deltanet_ptrgen_roll` | 0.0186 | 0.3184 | 0.3521 | 0.207 / 0.109 | 0.208 / 0.094 | 0.209 / 0.091 | 0.209 / 0.094 | 0.203 / 0.088 |
| `gated_deltanet_ptrgen_tan_roll` | 0.0173 | 0.3187 | 0.3512 | 0.207 / 0.108 | 0.208 / 0.094 | 0.203 / 0.091 | 0.208 / 0.094 | 0.203 / 0.088 |

## 3. Gate 4 Side-by-Side Decoded `<think>` + `<answer>` Examples (seed 0)

### Arm: `gated_deltanet_ptrgen`
- **[direct_zero_think]** Prompt: `HTTP状态码503代表什么？`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `呼问040的资户源在服务上未找到。` (GT: `503表示服务端暂时过载或维护中，当前无法处理请求。`)
- **[direct_zero_think]** Prompt: `What is an idempotent API?`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `Ahtn it idiates that rent isoceded and refuint a response.` (GT: `An idempotent API yields the same state across repeated identical calls.`)
- **[gate1_multi_entity]** Prompt: `缓存Sigma负责部署镜像，指标为295；索引Lyra负责激活热备，指标为535；曙光云谷负责刷新路由，指标为785。请问曙光云谷实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `光云新路由，指标为5。 | 引标热备，写为2050。`
  - `<answer>`: `问曙光云发的数据值为20标为20。` (GT: `曙光云谷负责刷新路由，指标为785。`)
- **[gate1_multi_entity]** Prompt: `翠微信息负责清理缓存，指标为415；曜石光电负责重建索引，指标为295；沧溟海工负责刷新路由，指标为665。请问翠微信息实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `翠微信踪负理目标缓14， | 6溟负工清指，标为65。`
  - `<answer>`: `数据云信息数列的值量为；指标为460。` (GT: `翠微信息负责清理缓存，指标为415。`)
- **[gate5_paraphrase]** Prompt: `网关Zeta负责清理缓存，指标为665；瀚海精密负责重建索引，指标为535；调度Orion负责激活热备，指标为785。换种说法讲讲网关Zeta的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `Zeta负责清理6， | 激指调度热备，为785。`
  - `<answer>`: `网频thaer数值是 50，工作是调存。` (GT: `网关Zeta的数值是665，它的工作是清理缓存。`)
- **[gate5_paraphrase]** Prompt: `节点Vega负责刷新路由，指标为785；腾跃机电负责重建索引，指标为535；引擎Draco负责激活热备，指标为415。换种说法讲讲腾跃机电的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `腾跃机责重建，指标为5， | 热o负动指标，为520。`
  - `<answer>`: `腾跃器的负责为，指值是10。` (GT: `腾跃机电的数值是535，它的工作是重建索引。`)
- **[gate2a_multi_hop]** Prompt: `索引Lyra状态为休眠；节点Vega连向内核Sirius；瀚海精密状态为饱和；翠微信息调用总线Rigel；扶摇航天连向索引Lyra；曜石光电调用节点Vega；内核Sirius连向瀚海精密；总线Rigel连向扶摇航天。请追踪翠微信息目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `翠微信息调用总线Rel； | R线gel连向扶摇航天。 | 扶摇航天连向Lyyra； | 瀚海状态为精密饱和；`
  - `<answer>`: `最终态密状态为。` (GT: `翠微信息最终状态为休眠。`)
  - `force_zero_think=True`: `线网微调最终态为 态为饱。`
- **[gate2a_multi_hop]** Prompt: `缓存Sigma状态为休眠；引擎Draco调用翠微信息；索引Lyra状态为饱和；康泰基因调用总线Rigel；翠微信息连向扶摇航天；扶摇航天连向索引Lyra；内核Sirius连向缓存Sigma；总线Rigel连向内核Sirius。请追踪引擎Draco目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `Drco调调用翠微信息； | 总线Rilege连向s。 | 连核S向erSigmau | 缓存Sigma为休态；`
  - `<answer>`: `最终d状态为路休态。` (GT: `引擎Draco最终状态为饱和。`)
  - `force_zero_think=True`: `Dor最终态为态。`
- **[gate2b_state_overwrite]** Prompt: `内核Sirius初版指标为665；随后指标调整为295；此外机架编号为D9。经核对后内核Sirius的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `s初版ris指标为650 | 调后标调整为：295； | 扰号干挥，确号为29。`
  - `<answer>`: `最终In指版指标为660150，已经由6080更新。` (GT: `内核Sirius最终指标为295，已由665更新。`)
  - `force_zero_think=True`: `最终iI指数标为660150，已经为6080更新。`
- **[gate2b_state_overwrite]** Prompt: `康泰基因初版指标为785；随后指标调整为665；此外机架编号为D9。经核对后康泰基因的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `康泰基因初指标为785； | 调指标调整为6065； | 号除机架编认为D69。`
  - `<answer>`: `康物最终指版指标果为968，已新2600。` (GT: `康泰基因最终指标为665，已由785更新。`)
  - `force_zero_think=True`: `康经指标基调最终为168，已2600更新。`

### Arm: `gated_deltanet_ptrgen_tan`
- **[direct_zero_think]** Prompt: `HTTP状态码503代表什么？`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `表示5040的客户端存在服务器中找到。` (GT: `503表示服务端暂时过载或维护中，当前无法处理请求。`)
- **[direct_zero_think]** Prompt: `What is an idempotent API?`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `Ahtins a idfiates that reen isoceded and fenturne a response.` (GT: `An idempotent API yields the same state across repeated identical calls.`)
- **[gate1_multi_entity]** Prompt: `缓存Sigma负责部署镜像，指标为295；索引Lyra负责激活热备，指标为535；曙光云谷负责刷新路由，指标为785。请问曙光云谷实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `曙云路由，指标为5。 | 引干热备，指标为520。`
  - `<answer>`: `责曙光云列的数据价值为5值为20。` (GT: `曙光云谷负责刷新路由，指标为785。`)
- **[gate1_multi_entity]** Prompt: `翠微信息负责清理缓存，指标为415；曜石光电负责重建索引，指标为295；沧溟海工负责刷新路由，指标为665。请问翠微信息实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `清存微信微布标为416， | 指标溟海工，修为650。`
  - `<answer>`: `数储到微翠数据的价值为，指标为40。` (GT: `翠微信息负责清理缓存，指标为415。`)
- **[gate5_paraphrase]** Prompt: `网关Zeta负责清理缓存，指标为665；瀚海精密负责重建索引，指标为535；调度Orion负责激活热备，指标为785。换种说法讲讲网关Zeta的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `Zeta清踪为6， | 激指调度热备，为785。`
  - `<answer>`: `网频thaer数值是 50，工作是其复作。` (GT: `网关Zeta的数值是665，它的工作是清理缓存。`)
- **[gate5_paraphrase]** Prompt: `节点Vega负责刷新路由，指标为785；腾跃机电负责重建索引，指标为535；引擎Draco负责激活热备，指标为415。换种说法讲讲腾跃机电的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `腾跃机负重建，指标为5， | Dro负干动，指标15。`
  - `<answer>`: `腾值器的是值负责，指值是20。` (GT: `腾跃机电的数值是535，它的工作是重建索引。`)
- **[gate2a_multi_hop]** Prompt: `索引Lyra状态为休眠；节点Vega连向内核Sirius；瀚海精密状态为饱和；翠微信息调用总线Rigel；扶摇航天连向索引Lyra；曜石光电调用节点Vega；内核Sirius连向瀚海精密；总线Rigel连向扶摇航天。请追踪翠微信息目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `翠微信息调用总线Rel； | R线gel连向扶摇航天。 | 扶摇航天连向索引Lra； | 瀚海精密状态为饱和；`
  - `<answer>`: `状态D最终态为。` (GT: `翠微信息最终状态为休眠。`)
  - `force_zero_think=True`: `最终存联海状态为 为态。`
- **[gate2a_multi_hop]** Prompt: `缓存Sigma状态为休眠；引擎Draco调用翠微信息；索引Lyra状态为饱和；康泰基因调用总线Rigel；翠微信息连向扶摇航天；扶摇航天连向索引Lyra；内核Sirius连向缓存Sigma；总线Rigel连向内核Sirius。请追踪引擎Draco目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `Drco调调用翠微信息； | 连向核Siel连ius。 | 连向缓存ISSigmau | 存Sigma为休态；`
  - `<answer>`: `最终DL状态为成休态。` (GT: `引擎Draco最终状态为饱和。`)
  - `force_zero_think=True`: `最终Do引态为态。`
- **[gate2b_state_overwrite]** Prompt: `内核Sirius初版指标为665；随后指标调整为295；此外机架编号为D9。经核对后内核Sirius的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `初版核Sis指标为650 | 随后标调整为：295； | 号除编号确认为95。`
  - `<answer>`: `最终内指数I指标为660，80，已经由6800更新。` (GT: `内核Sirius最终指标为295，已由665更新。`)
  - `force_zero_think=True`: `最终性指标I9为60，160，已经为6080更新。`
- **[gate2b_state_overwrite]** Prompt: `康泰基因初版指标为785；随后指标调整为665；此外机架编号为D9。经核对后康泰基因的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `康泰基因初指标为785； | 调指标调整为了665； | 号机架编号确认为69。`
  - `<answer>`: `康泰因最终指版指标为968，已新200。` (GT: `康泰基因最终指标为665，已由785更新。`)
  - `force_zero_think=True`: `康泰最终标数指标为968，已2600。`

### Arm: `gated_deltanet_ptrgen_roll`
- **[direct_zero_think]** Prompt: `HTTP状态码503代表什么？`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `X示503号的客户在t 服件站上找到。` (GT: `503表示服务端暂时过载或维护中，当前无法处理请求。`)
- **[direct_zero_think]** Prompt: `What is an idempotent API?`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `Athptin a efiates that rent isoceded and refuint a response.` (GT: `An idempotent API yields the same state across repeated identical calls.`)
- **[gate1_multi_entity]** Prompt: `缓存Sigma负责部署镜像，指标为295；索引Lyra负责激活热备，指标为535；曙光云谷负责刷新路由，指标为785。请问曙光云谷实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `曙云路由，指标为5。 | 引记热备，标为2050。`
  - `<answer>`: `光云负责编列的曙光值为2标为520。` (GT: `曙光云谷负责刷新路由，指标为785。`)
- **[gate1_multi_entity]** Prompt: `翠微信息负责清理缓存，指标为415；曜石光电负责重建索引，指标为295；沧溟海工负责刷新路由，指标为665。请问翠微信息实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `清存微信息目标清理16， | 指标溟海工，修为650。`
  - `<answer>`: `数据链数值的微光输含是，指值为40。` (GT: `翠微信息负责清理缓存，指标为415。`)
- **[gate5_paraphrase]** Prompt: `网关Zeta负责清理缓存，指标为665；瀚海精密负责重建索引，指标为535；调度Orion负责激活热备，指标为785。换种说法讲讲网关Zeta的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `Zeta责清理6， | 激O调度指备，为785。`
  - `<answer>`: `Cheta的网频数值是 680，它的是转。` (GT: `网关Zeta的数值是665，它的工作是清理缓存。`)
- **[gate5_paraphrase]** Prompt: `节点Vega负责刷新路由，指标为785；腾跃机电负责重建索引，指标为535；引擎Draco负责激活热备，指标为415。换种说法讲讲腾跃机电的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `腾跃机责重建，指标为5， | Do负备，对指标105。`
  - `<answer>`: `腾跃器的是值负责，指值是20。` (GT: `腾跃机电的数值是535，它的工作是重建索引。`)
- **[gate2a_multi_hop]** Prompt: `索引Lyra状态为休眠；节点Vega连向内核Sirius；瀚海精密状态为饱和；翠微信息调用总线Rigel；扶摇航天连向索引Lyra；曜石光电调用节点Vega；内核Sirius连向瀚海精密；总线Rigel连向扶摇航天。请追踪翠微信息目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `翠微信息调用总线Rel； | R线gel连向扶摇航天。 | 索航天连向摇航引Lya； | 瀚海精密为为饱状态；`
  - `<answer>`: `最终态密态状态为。` (GT: `翠微信息最终状态为休眠。`)
  - `force_zero_think=True`: `最终微信调状态为 态为饱。`
- **[gate2a_multi_hop]** Prompt: `缓存Sigma状态为休眠；引擎Draco调用翠微信息；索引Lyra状态为饱和；康泰基因调用总线Rigel；翠微信息连向扶摇航天；扶摇航天连向索引Lyra；内核Sirius连向缓存Sigma；总线Rigel连向内核Sirius。请追踪引擎Draco目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `调引擎Drac翠微信息； | 连线Relige连向s。 | 连向核SirSigmau | 缓存Sgma状态；`
  - `<answer>`: `最终Dl态为状态。` (GT: `引擎Draco最终状态为饱和。`)
  - `force_zero_think=True`: `Dor最终态为为饱。`
- **[gate2b_state_overwrite]** Prompt: `内核Sirius初版指标为665；随后指标调整为295；此外机架编号为D9。经核对后内核Sirius的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `s初版ris指标为650 | 指标调整后为2095； | 机架排D，确除为19。`
  - `<answer>`: `最终内版指标数标为i66为50，已经由6800更新。` (GT: `内核Sirius最终指标为295，已由665更新。`)
  - `force_zero_think=True`: `最终iI调数指标为60，650，已经由20680更新。`
- **[gate2b_state_overwrite]** Prompt: `康泰基因初版指标为785；随后指标调整为665；此外机架编号为D9。经核对后康泰基因的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `康泰基因初版标为785； | 调指标调整为6065； | 号除机架确认为D96。`
  - `<answer>`: `康泰基指版指标均值为960已，860。` (GT: `康泰基因最终指标为665，已由785更新。`)
  - `force_zero_think=True`: `康泰指版指标终号为1650，已60。`

### Arm: `gated_deltanet_ptrgen_tan_roll`
- **[direct_zero_think]** Prompt: `HTTP状态码503代表什么？`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `X表示04号的客户文件在端上未找到。` (GT: `503表示服务端暂时过载或维护中，当前无法处理请求。`)
- **[direct_zero_think]** Prompt: `What is an idempotent API?`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `Aptthin a eifies that ean isoceded and fenurt a response.` (GT: `An idempotent API yields the same state across repeated identical calls.`)
- **[gate1_multi_entity]** Prompt: `缓存Sigma负责部署镜像，指标为295；索引Lyra负责激活热备，指标为535；曙光云谷负责刷新路由，指标为785。请问曙光云谷实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `光云路由，指标为5。 | 热标为50，指标为52。`
  - `<answer>`: `着曙光云发启的数字值为5标为0。` (GT: `曙光云谷负责刷新路由，指标为785。`)
- **[gate1_multi_entity]** Prompt: `翠微信息负责清理缓存，指标为415；曜石光电负责重建索引，指标为295；沧溟海工负责刷新路由，指标为665。请问翠微信息实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `清存微信清理指标为41， | 指标溟海工，修为650。`
  - `<answer>`: `数信息云数值的缓存数量是标为40。` (GT: `翠微信息负责清理缓存，指标为415。`)
- **[gate5_paraphrase]** Prompt: `网关Zeta负责清理缓存，指标为665；瀚海精密负责重建索引，指标为535；调度Orion负责激活热备，指标为785。换种说法讲讲网关Zeta的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `taZ负责清理6， | 激O调度指备，为785。`
  - `<answer>`: `Creta的网频数值是 是80，作的是移。` (GT: `网关Zeta的数值是665，它的工作是清理缓存。`)
- **[gate5_paraphrase]** Prompt: `节点Vega负责刷新路由，指标为785；腾跃机电负责重建索引，指标为535；引擎Draco负责激活热备，指标为415。换种说法讲讲腾跃机电的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `腾跃机电负责重标为5， | 激o热备，指标标105。`
  - `<answer>`: `腾跃传输的重为数，其转值是0。` (GT: `腾跃机电的数值是535，它的工作是重建索引。`)
- **[gate2a_multi_hop]** Prompt: `索引Lyra状态为休眠；节点Vega连向内核Sirius；瀚海精密状态为饱和；翠微信息调用总线Rigel；扶摇航天连向索引Lyra；曜石光电调用节点Vega；内核Sirius连向瀚海精密；总线Rigel连向扶摇航天。请追踪翠微信息目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `翠微信息调用总线Rel； | R线gel连向扶摇航天。 | 扶摇航天连向索引Ly天； | 瀚海精状态为饱和；`
  - `<answer>`: `最终态密状态为。` (GT: `翠微信息最终状态为休眠。`)
  - `force_zero_think=True`: `线微网最终状态为 为饱。`
- **[gate2a_multi_hop]** Prompt: `缓存Sigma状态为休眠；引擎Draco调用翠微信息；索引Lyra状态为饱和；康泰基因调用总线Rigel；翠微信息连向扶摇航天；扶摇航天连向索引Lyra；内核Sirius连向缓存Sigma；总线Rigel连向内核Sirius。请追踪引擎Draco目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `Drco调调用翠微信息； | 连向核线Seirius。 | 连向核SirSigmau | 缓SSgma为状态；`
  - `<answer>`: `最终Do态为正态。` (GT: `引擎Draco最终状态为饱和。`)
  - `force_zero_think=True`: `最终擎Dal态为为饱。`
- **[gate2b_state_overwrite]** Prompt: `内核Sirius初版指标为665；随后指标调整为295；此外机架编号为D9。经核对后内核Sirius的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `s初版ris指标为65： | 调整指标后为2095； | 机号确除编号为D99。`
  - `<answer>`: `最终in数I指标为6为0650，已经为6080更新。` (GT: `内核Sirius最终指标为295，已由665更新。`)
  - `force_zero_think=True`: `最终I指向核数标为6为650，已经由6800更新。`
- **[gate2b_state_overwrite]** Prompt: `康泰基因初版指标为785；随后指标调整为665；此外机架编号为D9。经核对后康泰基因的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `康泰基因初指标为785； | 调指标调整为6065； | 排除机架号确为D96。`
  - `<answer>`: `最初版指标基I均值为60了，680。` (GT: `康泰基因最终指标为665，已由785更新。`)
  - `force_zero_think=True`: `最终版指标果数值为965，620。已经由806版更新。`
