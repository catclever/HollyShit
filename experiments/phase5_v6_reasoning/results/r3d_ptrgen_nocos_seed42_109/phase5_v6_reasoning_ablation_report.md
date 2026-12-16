# Phase 5 v6 Reasoning Pure-`z_god` Gate Ablation Report (Task #107 evaluation)

- **Device**: `mps` | **Steps**: `700` | **Train / Unseen Val**: `1800 / 240`
- **Model seeds**: `[42]` | **Data seed (fixed val split)**: `42` | **Bootstrap**: `1000` resamples, 95% CI
- **Evaluated Arms**: `gated_deltanet_ptrgen`
- **Param Parity (Arm B vs Arm A)**: N/A (hybrid1/arm_a not both evaluated)
- **Primary score**: pooled per-item latent R@1 (wht) over ['gate2a_multi_hop', 'gate2b_state_overwrite', 'gate5_paraphrase']
- **Decision rule**: winner iff top-arm CI lower bound > every other arm's CI upper bound; else tie
- **Decision**: **`gated_deltanet_ptrgen`** — `gated_deltanet_ptrgen` is the only evaluated arm (primary=73.61 pp, CI [66.67, 80.56]).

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
| `gated_deltanet_ptrgen` | 18,146,835 | 73.6% [66.7, 80.6] | 77.1% [64.6, 89.6] | 0.567 [0.540, 0.600] | 47.9% [33.3, 62.5] | 0.638 [0.624, 0.652] | 100.0% [100.0, 100.0] | 0.724 [0.712, 0.734] | 72.9% [60.4, 85.4] | 0.574 [0.557, 0.589] | 1.000 |
| _B0 copy-best-fact (wht)_ | 0 | 54.2% | 100.0% | 0.957 | 62.5% | 0.395 | 0.0% | 0.643 | 100.0% | 0.718 | — |
| _B1 iter-hop (wht)_ | 0 | 54.9% | 0.0% | 0.335 | 72.9% | 0.227 | 91.7% | 0.221 | 0.0% | 0.217 | — |
| _B2 last-fact (wht)_ | 0 | 56.9% | 33.3% | 0.619 | 45.8% | 0.291 | 91.7% | 0.221 | 33.3% | 0.418 | — |

### 1b. Per-Seed Means (latent R@1, wht)

| Arm | Seed | Primary | G1 | G2A | G2B | G5 | G3 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 42 | 73.6% | 77.1% | 47.9% | 100.0% | 72.9% | 1.000 |

### 1c. Closed-Loop `SimplexFlowBrocaV43` Metrics (pooled over seeds, mean [95% CI])

| Arm | G1 Hit | G1 Leak | G2A Exact | G2B Exact | G2 Combined | G3 Forced-0 | G3 Causal Lift | G5 Hit | G5 Leak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 6.2% [0.0, 15.6] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |

### 1d. Gate 5 Paraphrase — Model `cos_tgt` vs B0 Copy-Best-Fact `cos_tgt`

| Arm | Model R@1 (wht) | Model cos_tgt (wht) | B0 cos_tgt (wht) | Δ wht | Model cos_tgt (raw) | B0 cos_tgt (raw) | Δ raw |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 72.9% [60.4, 85.4] | 0.574 [0.557, 0.589] | 0.718 | -0.144 | 0.695 [0.683, 0.706] | 0.789 | -0.094 |

## 2. Selector & `A_active` Rollout Diagnostics (mean over seeds)

| Arm | `loss_selector` (final, seed 0) | `selector_top1_hit%` | `selector_top6_recall%` | `mean_sink_prob` | `A_active` Target Cov% | G2B cos (wht / raw) |
|---|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 0.5952 | 76.8% | 99.5% | 0.121 | 95.4% | 0.724 / 0.785 |

### 2b. Pointer-Generator Diagnostics (`gated_deltanet_ptrgen`, mean over seeds, `macro_pi / micro_pi`)

| Arm | `loss_ptr` | `loss_ptr_gate` | G1 `ptr_pi` (mac/mic) | G2A `ptr_pi` (mac/mic) | G2B `ptr_pi` (mac/mic) | G5 Paraphrase `ptr_pi` (mac/mic) | Direct `ptr_pi` (mac/mic) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_ptrgen` | 0.0221 | 0.0162 | 0.059 / 0.156 | 0.000 / 0.002 | 0.000 / 0.000 | 0.007 / 0.003 | 0.000 / 0.002 |

## 3. Gate 4 Side-by-Side Decoded `<think>` + `<answer>` Examples (seed 0)

### Arm: `gated_deltanet_ptrgen`
- **[direct_zero_think]** Prompt: `HTTP状态码503代表什么？`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `X议5040的客户资在返服务器上未找到。` (GT: `503表示服务端暂时过载或维护中，当前无法处理请求。`)
- **[direct_zero_think]** Prompt: `What is an idempotent API?`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `AT this a isiced the quent suceded and returne a response.` (GT: `An idempotent API yields the same state across repeated identical calls.`)
- **[gate1_multi_entity]** Prompt: `缓存Sigma负责部署镜像，指标为295；索引Lyra负责激活热备，指标为535；曙光云谷负责刷新路由，指标为785。请问曙光云谷实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `曙光云谷指路为85。 | 指标200，对干变录5。`
  - `<answer>`: `光云曙责开的值数指值为5标为75。` (GT: `曙光云谷负责刷新路由，指标为785。`)
- **[gate1_multi_entity]** Prompt: `翠微信息负责清理缓存，指标为415；曜石光电负责重建索引，指标为295；沧溟海工负责刷新路由，指标为665。请问翠微信息实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `清微信息清理指为415， | 指标40，核除干核65。`
  - `<answer>`: `命明云光数值的数字值为7标，为40。` (GT: `翠微信息负责清理缓存，指标为415。`)
- **[gate5_paraphrase]** Prompt: `网关Zeta负责清理缓存，指标为665；瀚海精密负责重建索引，指标为535；调度Orion负责激活热备，指标为785。换种说法讲讲网关Zeta的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `清理网关Ze为65； | 核标60，对指编变85。`
  - `<answer>`: `Anth网络的数值是 480，它的工作是重存。` (GT: `网关Zeta的数值是665，它的工作是清理缓存。`)
- **[gate5_paraphrase]** Prompt: `节点Vega负责刷新路由，指标为785；腾跃机电负责重建索引，指标为535；引擎Draco负责激活热备，指标为415。换种说法讲讲腾跃机电的数值和工作。`
  - `need_think=True` (`beats=2`) | `<think>`: `腾跃机负责重标为35， | 指标1020指，打核5。`
  - `<answer>`: `传输的价值是万0，其工作是值0。` (GT: `腾跃机电的数值是535，它的工作是重建索引。`)
- **[gate2a_multi_hop]** Prompt: `索引Lyra状态为休眠；节点Vega连向内核Sirius；瀚海精密状态为饱和；翠微信息调用总线Rigel；扶摇航天连向索引Lyra；曜石光电调用节点Vega；内核Sirius连向瀚海精密；总线Rigel连向扶摇航天。请追踪翠微信息目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `微微信息调用总线Rel； | Rigel连向扶摇航天。 | 向扶航天连向索引Lya； | 饱瀚海精状态为饱和；`
  - `<answer>`: `资态状最终状态为休。` (GT: `翠微信息最终状态为休眠。`)
  - `force_zero_think=True`: `线微天最终状态为L 为天。`
- **[gate2a_multi_hop]** Prompt: `缓存Sigma状态为休眠；引擎Draco调用翠微信息；索引Lyra状态为饱和；康泰基因调用总线Rigel；翠微信息连向扶摇航天；扶摇航天连向索引Lyra；内核Sirius连向缓存Sigma；总线Rigel连向内核Sirius。请追踪引擎Draco目前处于何种状态？`
  - `need_think=True` (`beats=4`) | `<think>`: `Drcoo调用翠微信息； | 连向核Segirius。 | 连向核SiuSigma； | 存Sigma休状态；`
  - `<answer>`: `Lta最终状态为D状饱。` (GT: `引擎Draco最终状态为饱和。`)
  - `force_zero_think=True`: `状态最终擎lOD为态。`
- **[gate2b_state_overwrite]** Prompt: `内核Sirius初版指标为665；随后指标调整为295；此外机架编号为D9。经核对后内核Sirius的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `s初版Sir指标为65； | 调指标调后为295； | 号除干扰，确认为295。`
  - `<answer>`: `最终指标intLi指标为6080，已经被2860更新。` (GT: `内核Sirius最终指标为295，已由665更新。`)
  - `force_zero_think=True`: `最终数指标irIn为660，180，已经由60更配更新。`
- **[gate2b_state_overwrite]** Prompt: `康泰基因初版指标为785；随后指标调整为665；此外机架编号为D9。经核对后康泰基因的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `康泰因初版基标为785； | 后指标调整为了66； | 号除干扰，确认公值65。`
  - `<answer>`: `康因指标最终指标值为9650，已20。` (GT: `康泰基因最终指标为665，已由785更新。`)
  - `force_zero_think=True`: `康因指标最终数标约为9650，已820加。`
