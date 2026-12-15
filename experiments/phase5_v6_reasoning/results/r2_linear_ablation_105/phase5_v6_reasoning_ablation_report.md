# Phase 5 v6 Reasoning Pure-`z_god` 4-Gate Ablation Report

- **Device**: `mps` | **Steps**: `900` | **Train / Unseen Val**: `1800 / 240`
- **Evaluated Arms**: `gated_deltanet_pure, gated_deltanet_pure_r2`
- **Param Parity (Arm B vs Arm A)**: N/A (hybrid1/arm_a not both evaluated)
- **Selected Architecture**: **`gated_deltanet_pure_r2`** — `gated_deltanet_pure_r2` leads `gated_deltanet_pure` by +1.12 pp (score=50.56 pp).

## 1. Quantitative 4-Gate Scorecard (Unseen Entity/Template-Disjoint Val)

| Arm | Params | G1 R@1 (wht) | G1 cos (wht / raw) | G1 Hit% / Leak% | G2A MultiHop R@1 | G2A cos (wht / raw) | G2B Overwrite R@1 | G2 Exact Acc% | G3 Routing F1 | G3 Causal Lift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_pure` | 17,141,831 | 85.0% | 0.560 / 0.668 | 0.0% / 0.0% | 48.3% | 0.659 / 0.740 | 100.0% | 0.0% | 1.000 | +0.0 pp |
| `gated_deltanet_pure_r2` | 19,518,039 | 71.7% | 0.604 / 0.694 | 12.5% / 0.0% | 51.7% | 0.671 / 0.746 | 100.0% | 0.0% | 1.000 | +0.0 pp |

## 2. Selector & `A_active` Rollout Diagnostics

| Arm | `loss_selector` (final) | `selector_top1_hit%` | `selector_top6_recall%` | `mean_sink_prob` | `A_active` Target Cov% | G2B cos (wht / raw) |
|---|---:|---:|---:|---:|---:|---:|
| `gated_deltanet_pure` | 1.1759 | 68.4% | 93.9% | 0.159 | 80.3% | 0.721 / 0.781 |
| `gated_deltanet_pure_r2` | 0.8633 | 75.4% | 100.0% | 0.132 | 99.1% | 0.771 / 0.819 |

## 3. Gate 4 Side-by-Side Decoded `<think>` + `<answer>` Examples

### Arm: `gated_deltanet_pure`
- **[direct_zero_think]** Prompt: `HTTP状态码503代表什么？`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `请示50号客户的资件 起源在服务系统上未找到。` (GT: `503表示服务端暂时过载或维护中，当前无法处理请求。`)
- **[direct_zero_think]** Prompt: `Why use layer normalization?`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `ATP isit we indicaies the queat usceded and returndear seponse.` (GT: `Layer normalization stabilizes hidden activations across feature dims.`)
- **[gate1_multi_entity]** Prompt: `沧溟海工负责执行回滚，指标为665；总线Rigel负责刷新路由，指标为295；路由Kappa负责部署镜像，指标为415。请问路由Kappa实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `p锁定目进制，义动启动。 | 40指标，核除干排干扰。`
  - `<answer>`: `Pa负布负责负部Kaba指标为360。` (GT: `路由Kappa负责部署镜像，指标为415。`)
- **[gate1_multi_entity]** Prompt: `曙光云谷负责部署镜像，指标为535；扶摇航天负责清理缓存，指标为295；缓存Sigma负责重建索引，指标为175。请问扶摇航天实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `曙云目标动置，动力启动。 | 指标50，排除2什干扰。`
  - `<answer>`: `航天负责负清动缓移，指标为50。` (GT: `扶摇航天负责清理缓存，指标为295。`)
- **[gate2a_multi_hop]** Prompt: `索引Lyra调用曙光云谷；总线Rigel调用磐石存储；曙光云谷连向网关Zeta；磐石存储连向曜石光电；网关Zeta状态为告警。曜石光电状态为休眠；请追踪索引Lyra目前处于何种状态？`
  - `need_think=True` (`beats=3`) | `<think>`: `首动：Lior用调储T。 | 次骤：跳云谷曙IZ连T。 | 最点状态：终光换为状态。`
  - `<answer>`: `Loram存下最终状态为链，由着向源存光与光云谷导传导航。` (GT: `索引Lyra最终状态为告警，经由曙光云谷与网关Zeta传导。`)
  - `force_zero_think=True`: `最终态为Lorta状态下经，由据曙光线与闭维i储信传导航。`
- **[gate2a_multi_hop]** Prompt: `缓存Sigma调用节点Vega；腾跃机电调用总线Rigel；节点Vega连向扶摇航天；总线Rigel连向内核Sirius；扶摇航天状态为饱和。内核Sirius状态为休眠；请追踪缓存Sigma目前处于何种状态？`
  - `need_think=True` (`beats=3`) | `<think>`: `首腾：Sima追踪调动。 | 次跳：InZier连流。 | 状态为：终端天回状态。`
  - `<answer>`: `最终收gmLa缓存状态为分，由缓存引导，传导与N联传流。` (GT: `缓存Sigma最终状态为饱和，经由节点Vega与扶摇航天传导。`)
  - `force_zero_think=True`: `SgmLa缓存储最终状态分，因至优踪制，与太N引导传导。`
- **[gate2b_state_overwrite]** Prompt: `队列Omega初版指标为415；随后指标调整为535；此外采样级别为WARN。经核对后队列Omega的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `初始记录：Okg为60。 | 更改更为：502640。 | 号除干扰，确认公值50。`
  - `<answer>`: `最终NOmet经指标为650，已新4200。` (GT: `队列Omega最终指标为535，已由415更新。`)
  - `force_zero_think=True`: `最终tOmex经指标为650，已新4020。`
- **[gate2b_state_overwrite]** Prompt: `沧溟海工初版指标为535；随后指标调整为295；此外标签颜色改为青色。经核对后沧溟海工的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `初始记录数量为520。 | 更新改为：50203]。 | 号除干扰，确认均值40。`
  - `<answer>`: `最终海版指标指量为5204，已经2050更新。` (GT: `沧溟海工最终指标为295，已由535更新。`)
  - `force_zero_think=True`: `平溟指标数标最终衡为205，已经5020更新。`

### Arm: `gated_deltanet_pure_r2`
- **[direct_zero_think]** Prompt: `HTTP状态码503代表什么？`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `403请求客户的资索在服序号上并未找到。` (GT: `503表示服务端暂时过载或维护中，当前无法处理请求。`)
- **[direct_zero_think]** Prompt: `Why use layer normalization?`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `AT indets a rifies that ean issocueded and fenture a response.` (GT: `Layer normalization stabilizes hidden activations across feature dims.`)
- **[gate1_multi_entity]** Prompt: `沧溟海工负责执行回滚，指标为665；总线Rigel负责刷新路由，指标为295；路由Kappa负责部署镜像，指标为415。请问路由Kappa实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `ap定点，目落追制动动。 | 指标40，排除特排干扰。`
  - `<answer>`: `Pael负责负缓刷量p指标为340。` (GT: `路由Kappa负责部署镜像，指标为415。`)
- **[gate1_multi_entity]** Prompt: `曙光云谷负责部署镜像，指标为535；扶摇航天负责清理缓存，指标为295；缓存Sigma负责重建索引，指标为175。请问扶摇航天实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `天引船目置，破动动启动。 | 指标40，排除干扰75。`
  - `<answer>`: `航云移动负责署谷负责，指标为520。` (GT: `扶摇航天负责清理缓存，指标为295。`)
- **[gate2a_multi_hop]** Prompt: `索引Lyra调用曙光云谷；总线Rigel调用磐石存储；曙光云谷连向网关Zeta；磐石存储连向曜石光电；网关Zeta状态为告警。曜石光电状态为休眠；请追踪索引Lyra目前处于何种状态？`
  - `need_think=True` (`beats=3`) | `<think>`: `首端：Liar追踪高休。 | 步骤：跳曙光云ZT连电。 | 底点：态为曙ta状态。`
  - `<answer>`: `索引Lirato最状态为链，由曙光云存储与hac传导导。` (GT: `索引Lyra最终状态为告警，经由曙光云谷与网关Zeta传导。`)
  - `force_zero_think=True`: `itLare最储状态为容，由着引云存储与te传导。`
- **[gate2a_multi_hop]** Prompt: `缓存Sigma调用节点Vega；腾跃机电调用总线Rigel；节点Vega连向扶摇航天；总线Rigel连向内核Sirius；扶摇航天状态为饱和。内核Sirius状态为休眠；请追踪缓存Sigma目前处于何种状态？`
  - `need_think=True` (`beats=3`) | `<think>`: `首动放：igma器追缓。 | 次级：Vi连向次空引动。 | 状态升端：IS天状。。`
  - `<answer>`: `STamal存储最终状态道，由引维和eni传流导机引导。` (GT: `缓存Sigma最终状态为饱和，经由节点Vega与扶摇航天传导。`)
  - `force_zero_think=True`: `{SamamL缓最后状态，由引干Veenit”传导。`
- **[gate2b_state_overwrite]** Prompt: `队列Omega初版指标为415；随后指标调整为535；此外采样级别为WARN。经核对后队列Omega的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `初始录O手记为：400。 | 更新更改为：20540。 | 号除干扰，确认公值50。`
  - `<answer>`: `最终tomel指指标为540，已520更新。` (GT: `队列Omega最终指标为535，已由415更新。`)
  - `force_zero_think=True`: `Votem最终指标为040，已520更新。`
- **[gate2b_state_overwrite]** Prompt: `沧溟海工初版指标为535；随后指标调整为295；此外标签颜色改为青色。经核对后沧溟海工的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `初始
记录：量为520。 | 更新改为：201570。 | 号除干扰，确认消值40。`
  - `<answer>`: `最终指标指量指标为2055，已经320更新。` (GT: `沧溟海工最终指标为295，已由535更新。`)
  - `force_zero_think=True`: `最终引指标数量为2050，已经420更新。`
