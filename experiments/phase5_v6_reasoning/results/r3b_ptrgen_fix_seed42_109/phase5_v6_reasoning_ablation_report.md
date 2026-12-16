# Phase 5 v6 Reasoning Pure-`z_god` Gate Ablation Report (Task #107 evaluation)

- **Device**: `mps` | **Steps**: `700` | **Train / Unseen Val**: `1800 / 240`
- **Model seeds**: `[42]` | **Data seed (fixed val split)**: `42` | **Bootstrap**: `1000` resamples, 95% CI
- **Evaluated Arms**: `gated_deltanet_ptrgen`
- **Param Parity (Arm B vs Arm A)**: N/A (hybrid1/arm_a not both evaluated)
- **Primary score**: pooled per-item latent R@1 (wht) over ['gate2a_multi_hop', 'gate2b_state_overwrite', 'gate5_paraphrase']
- **Decision rule**: winner iff top-arm CI lower bound > every other arm's CI upper bound; else tie
- **Decision**: **`gated_deltanet_ptrgen`** — `gated_deltanet_ptrgen` is the only evaluated arm (primary=79.17 pp, CI [72.92, 85.42]).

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
| `gated_deltanet_ptrgen` | 18,146,965 | 79.2% [72.9, 85.4] | 79.2% [66.7, 89.6] | 0.520 [0.502, 0.539] | 52.1% [37.5, 66.7] | 0.642 [0.627, 0.655] | 100.0% [100.0, 100.0] | 0.698 [0.685, 0.710] | 85.4% [75.0, 93.8] | 0.544 [0.527, 0.560] | 1.000 |
| _B0 copy-best-fact (wht)_ | 0 | 54.2% | 100.0% | 0.957 | 62.5% | 0.395 | 0.0% | 0.643 | 100.0% | 0.718 | — |
| _B1 iter-hop (wht)_ | 0 | 54.9% | 0.0% | 0.335 | 72.9% | 0.227 | 91.7% | 0.221 | 0.0% | 0.217 | — |
| _B2 last-fact (wht)_ | 0 | 56.9% | 33.3% | 0.619 | 45.8% | 0.291 | 91.7% | 0.221 | 33.3% | 0.418 | — |

### 1b. Per-Seed Means (latent R@1, wht)

| Arm | Seed | Primary | G1 | G2A | G2B | G5 | G3 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 42 | 79.2% | 79.2% | 52.1% | 100.0% | 85.4% | 1.000 |

### 1c. Closed-Loop `SimplexFlowBrocaV43` Metrics (pooled over seeds, mean [95% CI])

| Arm | G1 Hit | G1 Leak | G2A Exact | G2B Exact | G2 Combined | G3 Forced-0 | G3 Causal Lift | G5 Hit | G5 Leak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 6.2% [0.0, 15.6] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |

### 1d. Gate 5 Paraphrase — Model `cos_tgt` vs B0 Copy-Best-Fact `cos_tgt`

| Arm | Model R@1 (wht) | Model cos_tgt (wht) | B0 cos_tgt (wht) | Δ wht | Model cos_tgt (raw) | B0 cos_tgt (raw) | Δ raw |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 85.4% [75.0, 93.8] | 0.544 [0.527, 0.560] | 0.718 | -0.173 | 0.671 [0.658, 0.683] | 0.789 | -0.117 |

## 2. Selector & `A_active` Rollout Diagnostics (mean over seeds)

| Arm | `loss_selector` (final, seed 0) | `selector_top1_hit%` | `selector_top6_recall%` | `mean_sink_prob` | `A_active` Target Cov% | G2B cos (wht / raw) |
|---|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 0.5962 | 70.6% | 99.9% | 0.120 | 93.2% | 0.698 / 0.766 |

### 2b. Pointer-Generator Diagnostics (`gated_deltanet_ptrgen`, mean over seeds, `macro_pi / micro_pi`)

| Arm | `loss_ptr` | `loss_ptr_gate` | G1 `ptr_pi` (mac/mic) | G2A `ptr_pi` (mac/mic) | G2B `ptr_pi` (mac/mic) | G5 Paraphrase `ptr_pi` (mac/mic) | Direct `ptr_pi` (mac/mic) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 0.0210 | 0.0239 | 0.026 / 0.044 | 0.000 / 0.002 | 0.000 / 0.001 | 0.009 / 0.002 | 0.000 / 0.001 |

## 3. Gate 4 Side-by-Side Decoded `<think>` + `<answer>` Examples (seed 0)

### Arm: `gated_deltanet_ptrgen`
- **[direct_zero_think]** Prompt: `HTTP状态码503代表什么？`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `X表5040客户的口源在服务内没找发现。` (GT: `503表示服务端暂时过载或维护中，当前无法处理请求。`)
- **[direct_zero_think]** Prompt: `What is an idempotent API?`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `Aptints a fides that ean isolated fundection as tespones.` (GT: `An idempotent API yields the same state across repeated identical calls.`)
- **[gate1_multi_entity]** Prompt: `缓存Sigma负责部署镜像，指标为295；索引Lyra负责激活热备，指标为535；曙光云谷负责刷新路由，指标为785。请问曙光云谷实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `光云路责刷标为85。 | 指标标10，205修录。`
  - `<answer>`: `曙光云资列的数值为120标为50。` (GT: `曙光云谷负责刷新路由，指标为785。`)
- **[gate1_multi_entity]** Prompt: `翠微信息负责清理缓存，指标为415；曜石光电负责重建索引，指标为295；沧溟海工负责刷新路由，指标为665。请问翠微信息实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `清微信息清理指为415， | 指标见核，核除2060。`
  - `<answer>`: `清翠微信曜数值的数量是5的指标是0。` (GT: `翠微信息负责清理缓存，指标为415。`)
- **[gate5_paraphrase]** Prompt: `网关Zeta负责清理缓存，指标为665；瀚海精密负责重建索引，指标为535；调度Orion负责激活热备，指标为785。换种说法讲讲网关Zeta的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `清理网关Ze为65； | 标指引，核计2085。`
  - `<answer>`: `Oeth的数值数是a 520，工作是的调换。` (GT: `网关Zeta的数值是665，它的工作是清理缓存。`)
- **[gate5_paraphrase]** Prompt: `节点Vega负责刷新路由，指标为785；腾跃机电负责重建索引，指标为535；引擎Draco负责激活热备，指标为415。换种说法讲讲腾跃机电的数值和工作。`
  - `need_think=True` (`beats=3`) | `<think>`: `腾跃机负责重标为35， | 刷新路点Ve87； | 干扰目标，进行确定。`
  - `<answer>`: `传输器的价值0，指动是0。` (GT: `腾跃机电的数值是535，它的工作是重建索引。`)
- **[gate2a_multi_hop]** Prompt: `索引Lyra状态为休眠；节点Vega连向内核Sirius；瀚海精密状态为饱和；翠微信息调用总线Rigel；扶摇航天连向索引Lyra；曜石光电调用节点Vega；内核Sirius连向瀚海精密；总线Rigel连向扶摇航天。请追踪翠微信息目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `微微信息调用总线Rel； | Rigel连向扶摇航天。 | 向扶航天连向索引Lya； | 状态Lyra为休态；`
  - `<answer>`: `最终状态联态上状态为。` (GT: `翠微信息最终状态为休眠。`)
  - `force_zero_think=True`: `最终INL态上状态为 为标。`
- **[gate2a_multi_hop]** Prompt: `缓存Sigma状态为休眠；引擎Draco调用翠微信息；索引Lyra状态为饱和；康泰基因调用总线Rigel；翠微信息连向扶摇航天；扶摇航天连向索引Lyra；内核Sirius连向缓存Sigma；总线Rigel连向内核Sirius。请追踪引擎Draco目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `Drcoo调用翠微信息； | 连向核Segirius。 | 连向核SiuSigma； | 存Sigma休状态；`
  - `<answer>`: `etd最终状态为指态。` (GT: `引擎Draco最终状态为饱和。`)
  - `force_zero_think=True`: `最终状态为leD擎为标。`
- **[gate2b_state_overwrite]** Prompt: `内核Sirius初版指标为665；随后指标调整为295；此外机架编号为D9。经核对后内核Sirius的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `s初版Sir指标为65； | 调指标调后为295； | 号除干扰，确认确值10。`
  - `<answer>`: `最终数指标限irit为10560，已经由6080更新。` (GT: `内核Sirius最终指标为295，已由665更新。`)
  - `force_zero_think=True`: `最终性Il数指标为610260，并已经由8060更新。`
- **[gate2b_state_overwrite]** Prompt: `康泰基因初版指标为785；随后指标调整为665；此外机架编号为D9。经核对后康泰基因的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `康泰因初版基标为785； | 后指标调整为了66； | 排除干扰，确认公值60。`
  - `<answer>`: `康泰指标最终指标为2068，已2600。` (GT: `康泰基因最终指标为665，已由785更新。`)
  - `force_zero_think=True`: `最终I标指版指标为20650，已200。`
