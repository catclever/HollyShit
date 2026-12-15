# Phase 5 v6 Reasoning Pure-`z_god` 4-Gate 3-Arm Ablation Report

- **Device**: `mps` | **Steps**: `900` | **Train / Unseen Val**: `1800 / 240`
- **Param Parity (Arm B vs Arm A)**: `0.006%` (`< 2.0%` verified)
- **Selected Architecture**: **`gated_deltanet_hybrid1`** — Arm B leads closed-loop exact accuracy by +6.25 pp.

## 1. Quantitative 4-Gate Scorecard (Unseen Entity/Template-Disjoint Val)

| Arm | Params | G1 R@1 (wht) | G1 Hit% / Leak% | G2A MultiHop R@1 | G2B Overwrite R@1 | G2 Exact Acc% | G3 Routing F1 | G3 Causal Lift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v5_mamba_pooled` | 15,234,663 | 23.3% | 0.0% / 0.0% | 45.0% | 100.0% | 0.0% | 1.000 | +0.0 pp |
| `gated_deltanet_pure` | 17,141,831 | 85.0% | 0.0% / 0.0% | 48.3% | 100.0% | 0.0% | 1.000 | +0.0 pp |
| `gated_deltanet_hybrid1` | 17,140,751 | 78.3% | 0.0% / 0.0% | 51.7% | 100.0% | 6.2% | 0.994 | +6.2 pp |

## 2. Gate 4 Side-by-Side Decoded `<think>` + `<answer>` Examples

### Arm: `v5_mamba_pooled`
- **[direct_zero_think]** Prompt: `HTTP状态码503代表什么？`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `440请示客户请求的资源在服务器上未找到。` (GT: `503表示服务端暂时过载或维护中，当前无法处理请求。`)
- **[direct_zero_think]** Prompt: `Why use layer normalization?`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `AT insote revifises that an isoaled fundctien match seses ` (GT: `Layer normalization stabilizes hidden activations across feature dims.`)
- **[gate1_multi_entity]** Prompt: `沧溟海工负责执行回滚，指标为665；总线Rigel负责刷新路由，指标为295；路由Kappa负责部署镜像，指标为415。请问路由Kappa实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `定锁定焦目标，属动打开。 | 40指标，排除干扰录5。`
  - `<answer>`: `pa负责负责刷新由，指标为450。` (GT: `路由Kappa负责部署镜像，指标为415。`)
- **[gate1_multi_entity]** Prompt: `曙光云谷负责部署镜像，指标为535；扶摇航天负责清理缓存，指标为295；缓存Sigma负责重建索引，指标为175。请问扶摇航天实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `定光目标缓存，动作移动。 | 指标20，50核除干扰。`
  - `<answer>`: `问光谷负责缓化，指标为520。` (GT: `扶摇航天负责清理缓存，指标为295。`)
- **[gate2a_multi_hop]** Prompt: `索引Lyra调用曙光云谷；总线Rigel调用磐石存储；曙光云谷连向网关Zeta；磐石存储连向曜石光电；网关Zeta状态为告警。曜石光电状态为休眠；请追踪索引Lyra目前处于何种状态？`
  - `need_think=True` (`beats=3`) | `<think>`: `首跳：光云休态为金高技。 | 跳次：ILM存储连上。 | 底点：态为Ze追闭状态。`
  - `<answer>`: `资云头最终状态为态，由于由曙s存储和Limria传导。` (GT: `索引Lyra最终状态为告警，经由曙光云谷与网关Zeta传导。`)
  - `force_zero_think=True`: `宇态头源状态为限，由于曙光网存储和Lima传导。`
- **[gate2a_multi_hop]** Prompt: `缓存Sigma调用节点Vega；腾跃机电调用总线Rigel；节点Vega连向扶摇航天；总线Rigel连向内核Sirius；扶摇航天状态为饱和。内核Sirius状态为休眠；请追踪缓存Sigma目前处于何种状态？`
  - `need_think=True` (`beats=3`) | `<think>`: `首号：云级高C天动调制。 | ：连接加KMIc追踪量。 | 点为Codat追败状态。`
  - `<answer>`: `航天状态终为态，由于通过与缓存线Lumetom传导。` (GT: `缓存Sigma最终状态为饱和，经由节点Vega与扶摇航天传导。`)
  - `force_zero_think=True`: `终航天状态为限，由于缓存和Lu传导。`
- **[gate2b_state_overwrite]** Prompt: `队列Omega初版指标为415；随后指标调整为535；此外采样级别为WARN。经核对后队列Omega的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `初始录目标，记录为 60 | 更新改为：501230。 | 号除干扰，确认均值45。`
  - `<answer>`: `最终版指标数指标为204，已经520更新。` (GT: `队列Omega最终指标为535，已由415更新。`)
  - `force_zero_think=True`: `最终指标数标指标为520，已经5200更新。`
- **[gate2b_state_overwrite]** Prompt: `沧溟海工初版指标为535；随后指标调整为295；此外标签颜色改为青色。经核对后沧溟海工的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `初始记录为量为120。 | 更新改为：102507。 | 号除干扰，确认综值40。`
  - `<answer>`: `平化指标指标最终为20，已经1520更新。` (GT: `沧溟海工最终指标为295，已由535更新。`)
  - `force_zero_think=True`: `平衡指标集指标最后520，已经1020更新。`

### Arm: `gated_deltanet_pure`
- **[direct_zero_think]** Prompt: `HTTP状态码503代表什么？`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `请表4503请求客户的态源在服务服源器上未找到。` (GT: `503表示服务端暂时过载或维护中，当前无法处理请求。`)
- **[direct_zero_think]** Prompt: `Why use layer normalization?`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `ATP isit we indicates the quest suceded and returndear sesponse.` (GT: `Layer normalization stabilizes hidden activations across feature dims.`)
- **[gate1_multi_entity]** Prompt: `沧溟海工负责执行回滚，指标为665；总线Rigel负责刷新路由，指标为295；路由Kappa负责部署镜像，指标为415。请问路由Kappa实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `p锁定目进制，义动启动。 | 指标60，排除干扰干扰。`
  - `<answer>`: `e平era负责分负布pa指标为360。` (GT: `路由Kappa负责部署镜像，指标为415。`)
- **[gate1_multi_entity]** Prompt: `曙光云谷负责部署镜像，指标为535；扶摇航天负责清理缓存，指标为295；缓存Sigma负责重建索引，指标为175。请问扶摇航天实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `曙空目标摇存，动力启动。 | 指标50，排除干扰对录。`
  - `<answer>`: `航天负责负清动缓存，指标为520。` (GT: `扶摇航天负责清理缓存，指标为295。`)
- **[gate2a_multi_hop]** Prompt: `索引Lyra调用曙光云谷；总线Rigel调用磐石存储；曙光云谷连向网关Zeta；磐石存储连向曜石光电；网关Zeta状态为告警。曜石光电状态为休眠；请追踪索引Lyra目前处于何种状态？`
  - `need_think=True` (`beats=3`) | `<think>`: `首动：Lior用调储踪。 | 步骤：曙谷连跳到ZeT。 | 状态：终地征为ta状态。`
  - `<answer>`: `Loram存下最终状态为，由经路素存储与曙光集成a传指导传。` (GT: `索引Lyra最终状态为告警，经由曙光云谷与网关Zeta传导。`)
  - `force_zero_think=True`: `#状Ramel存下最终状线，由着光源存储并与云谷传播指导。`
- **[gate2a_multi_hop]** Prompt: `缓存Sigma调用节点Vega；腾跃机电调用总线Rigel；节点Vega连向扶摇航天；总线Rigel连向内核Sirius；扶摇航天状态为饱和。内核Sirius状态为休眠；请追踪缓存Sigma目前处于何种状态？`
  - `need_think=True` (`beats=3`) | `<think>`: `首动：Lim腾跃机查踪。 | 次跳：连inier追到。 | 天头：终状态为回饱状态。`
  - `<answer>`: `最终Lgma缓存储状态为干，因由轨度与太N传导流传导。` (GT: `缓存Sigma最终状态为饱和，经由节点Vega与扶摇航天传导。`)
  - `force_zero_think=True`: `主egma踪缓态状最终存分，由干存维进导与N维传导流。`
- **[gate2b_state_overwrite]** Prompt: `队列Omega初版指标为415；随后指标调整为535；此外采样级别为WARN。经核对后队列Omega的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `初始记录：Okg为60。 | 更新改为：052030。 | 号除干扰，确认公值50。`
  - `<answer>`: `最终NOmet经指标为650，已新1400。` (GT: `队列Omega最终指标为535，已由415更新。`)
  - `force_zero_think=True`: `最终tOme指标指标为650，已新1400。`
- **[gate2b_state_overwrite]** Prompt: `沧溟海工初版指标为535；随后指标调整为295；此外标签颜色改为青色。经核对后沧溟海工的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `初始记录数量为520。 | 更新改为：50207]。 | 2除干扰，确认共值50。`
  - `<answer>`: `最终海版指标指量为5205，已经1020更新。` (GT: `沧溟海工最终指标为295，已由535更新。`)
  - `force_zero_think=True`: `最终冰版指标指量为5204，已经2050更新。`

### Arm: `gated_deltanet_hybrid1`
- **[direct_zero_think]** Prompt: `HTTP状态码503代表什么？`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `表示 50客户请求的资源存在服务器统未找到。` (GT: `503表示服务端暂时过载或维护中，当前无法处理请求。`)
- **[direct_zero_think]** Prompt: `Why use layer normalization?`
  - `need_think=False` (`beats=0`) | `<think>`: ``
  - `<answer>`: `Timant L indifeas the rest suiceded and returned a respones.` (GT: `Layer normalization stabilizes hidden activations across feature dims.`)
- **[gate1_multi_entity]** Prompt: `沧溟海工负责执行回滚，指标为665；总线Rigel负责刷新路由，指标为295；路由Kappa负责部署镜像，指标为415。请问路由Kappa实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `本K取目，定K动化启动。 | 指标40，核除干排干扰。`
  - `<answer>`: `Kel负责负责请配部ap指，标为40。` (GT: `路由Kappa负责部署镜像，指标为415。`)
- **[gate1_multi_entity]** Prompt: `曙光云谷负责部署镜像，指标为535；扶摇航天负责清理缓存，指标为295；缓存Sigma负责重建索引，指标为175。请问扶摇航天实际采取了什么措施及数值？`
  - `need_think=True` (`beats=2`) | `<think>`: `曙云目标，动动引动亮毁。 | 40指标，排除干扰干扰。`
  - `<answer>`: `升云负责负责清云负制，指标为40。` (GT: `扶摇航天负责清理缓存，指标为295。`)
- **[gate2a_multi_hop]** Prompt: `索引Lyra调用曙光云谷；总线Rigel调用磐石存储；曙光云谷连向网关Zeta；磐石存储连向曜石光电；网关Zeta状态为告警。曜石光电状态为休眠；请追踪索引Lyra目前处于何种状态？`
  - `need_think=True` (`beats=3`) | `<think>`: `首端：Sra调用云存T。 | 跳步：曜云连技智Z连T。 | 关点状态为曙光追a状态。`
  - `<answer>`: `Toram最终存储状态为经由，由青云存线与维石光导传导学。` (GT: `索引Lyra最终状态为告警，经由曙光云谷与网关Zeta传导。`)
  - `force_zero_think=True`: `Latem存为最终状态云输入，由于光云链与维石与em传导学。`
- **[gate2a_multi_hop]** Prompt: `缓存Sigma调用节点Vega；腾跃机电调用总线Rigel；节点Vega连向扶摇航天；总线Rigel连向内核Sirius；扶摇航天状态为饱和。内核Sirius状态为休眠；请追踪缓存Sigma目前处于何种状态？`
  - `need_think=True` (`beats=3`) | `<think>`: `首次：追入Lima存动。 | 次：Vi连连向次N进动。 | 状：终点为陆地免饱状态。`
  - `<answer>`: `摇踪最终态为存m状态 ，由干流与V转In导传导。` (GT: `缓存Sigma最终状态为饱和，经由节点Vega与扶摇航天传导。`)
  - `force_zero_think=True`: `缓存igma最终状态 ，由存维，由DRI亚传线向u通`
- **[gate2b_state_overwrite]** Prompt: `队列Omega初版指标为415；随后指标调整为535；此外采样级别为WARN。经核对后队列Omega的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `记录：SO初a为520。 | 更新改为："52030。 | 号除干扰，确认综值50。`
  - `<answer>`: `最终teg指标指标为205，已020更新。` (GT: `队列Omega最终指标为535，已由415更新。`)
  - `force_zero_think=True`: `最终tega最后指标为050，150更已。`
- **[gate2b_state_overwrite]** Prompt: `沧溟海工初版指标为535；随后指标调整为295；此外标签颜色改为青色。经核对后沧溟海工的最新指标是多少？`
  - `need_think=True` (`beats=3`) | `<think>`: `初始据动记录为51520 | 更新改为：102507。 | 号除干扰，确认确值50。`
  - `<answer>`: `最终移版指标指5为105，已列200更新。` (GT: `沧溟海工最终指标为295，已由535更新。`)
  - `force_zero_think=True`: `最终指标指标量为520，已经5020更新。`
