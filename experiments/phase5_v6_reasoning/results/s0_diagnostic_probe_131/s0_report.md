# Phase 5 v6.3 S0 Diagnostic Probe Report (#131)

- **Device**: `mps` | **Seed**: `42` | **Probes**: `s0_1,s0_2,s0_3,s0_4` | **Elapsed**: `675.0s`
- **v6 Checkpoint**: `checkpoints/p5_v63_a2_v46_10k/phase5_v6_reasoning_step_010000.safetensors`
- **Left Brain**: `p4=checkpoints/p4_v43_simplex_1p6m/phase4_v43_simplex_1p6m.safetensors`, `v46_mounted=True`, `zh_k128_mode=exact`, `eval_coarse_proj_k=128`

## 1. Probe S0-1: Pointer-Copy Hijack Ablation

> Note: `evaluate_val_latent_v6` evaluates pointer-fused macro/micro predictions (`prompt_pointer_head` + `_apply_pointer_fusion_inference`). The `no_ptr` arm zeros `pi` globally (including `A_active` narrowing and Route A `free_gen_mask`).

| Arm | `snap_thr` | `fused_wht` | `fused_raw` | `bo4_raw` | `CopyPrevTrap` | `mean_pi` | `snap_rate` | `CL RT` | `CL SemR@1` | `EntRec` | `NonStut` | `UTF8` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_v63` | `0.55` | `0.372` | `0.547` | `0.610` | `39.6%` | `0.408` | `35.4%` | `0.897` | `68.8%` | `46.2%` | `98.8%` | `100.0%` |
| `snap_080` | `0.80` | `0.383` | `0.555` | `0.613` | `37.2%` | `0.404` | `24.4%` | `0.895` | `75.0%` | `44.9%` | `99.1%` | `100.0%` |
| `blend_only` | `1.01` | `0.384` | `0.556` | `0.614` | `38.3%` | `0.403` | `0.0%` | `0.889` | `68.8%` | `44.9%` | `99.6%` | `100.0%` |
| `no_ptr` | `1.01` | `0.403` | `0.566` | `0.615` | `30.2%` | `0.000` | `0.0%` | `0.841` | `62.5%` | `34.6%` | `99.5%` | `100.0%` |

### S0-1 Side-by-Side Bilingual Showcase (`<think>` + `<answer>` + `pi`)

#### `zh_direct_qa` (`zh`)
- **Prompt**: `什么是哈希表？请简要说明它的平均查找时间复杂度。`

| Arm | `pi` | `RT` | `<think>` | `<answer>` |
|---|---:|---:|---|---|
| `baseline_v63` | `0.69` | `0.874` | `什么是哈希么？ \| 的是， \| 因此即等于1的 \| 即为1.25， \| 即10.5， \| 即15.0，` | `什么是哈希表啊？什么是哈希表啊？` |
| `snap_080` | `0.37` | `0.802` | `什么是哈希表啊？ \| 的，是， \| 因此即等于1的 \| 即为1.5。 \| 3为1.5， \| 即3.50，` | `什么是哈希表啊？希产成的一个基含度是。什么是哈希表么？和哈原列的一对物，因为其是对具体内发现的复据性的情度。` |
| `blend_only` | `0.44` | `0.858` | `什么是哈希表啊？ \| 的，是， \| 即此是等于1的 \| 即为1.5， \| 即为3.5， \| 3为5.0。` | `什么是哈希表啊？哈H是一的功能？什么是哈希表啊？是物体的某的产度，以其由于哈希物质发现的定的属度。` |
| `no_ptr` | `0.00` | `0.731` | `好的，问题是否问是用户满 \| 量的关思是的 \| 因此时间的值是 \| 即为5.0， \| 即10.5， \| 即1.50，` | `哈间杂度是一种的表的集合量和概件的具的程度，以便在整述具体期间的发现题的属的程度。` |

#### `en_direct_qa` (`en`)
- **Prompt**: `What is the boiling point of water at standard atmospheric pressure?`

| Arm | `pi` | `RT` | `<think>` | `<answer>` |
|---|---:|---:|---|---|
| `baseline_v63` | `0.33` | `0.924` | `(0-think)` | `What is the boiling point point of the water at water is boiling point of the point standard and boiling.Sure, the water point and time, and point of the boiling and water standard of their atmospheric in the and water of in the boiling.` |
| `snap_080` | `0.36` | `0.925` | `(0-think)` | `What is the boiling following point of the water at boiling and the the point of water standard  boiling.Sure, the point of the point, and water of in the atmospheric in pressure, and their atmospheric, and water is to the boiling ` |
| `blend_only` | `0.32` | `0.907` | `(0-think)` | `The is what point the boiling point of a water at water is boiling the point of standard boiling.Sure, the water point and bright, and point of the boiling and where that is that point atmosphere. and pressure and boiling. The boiling.` |
| `no_ptr` | `0.00` | `0.905` | `(0-think)` | `The water of point of the atmospheric pressure standard in the boiling standard point and atmospheric a pressure of boiling and their pressure in atmospheric, including, and there like to , and take face, and atmospheric pressure, atmospheric, and you the boiling and take. ` |

#### `zh_logic_math` (`zh`)
- **Prompt**: `一个水池每小时进水12吨，同时排水4吨；水池总容量为48吨。请问从空池开始装满需要几小时？`

| Arm | `pi` | `RT` | `<think>` | `<answer>` |
|---|---:|---:|---|---|
| `baseline_v63` | `0.78` | `0.973` | `好，我现在看这一问题 \| 题，主题是要池到0 \| 10公里， \| 就是10^20= \| 即10+2=40， \| 即10+325=` | `池水池总容量为48吨。池水池总容量为48吨。` |
| `snap_080` | `0.66` | `0.915` | `好吧，我正看这个问题 \| ，问题是题目到一 \| 140里， \| 即104=20， \| 即180+25= \| 140时。` | `池水池总容量为48吨。池水池总容量为48吨。，同4吨。` |
| `blend_only` | `0.77` | `0.939` | `好吧，我正看这个问题 \| ，问题是题目到一 \| 140里， \| 即10=320， \| 即140+25= \| 120米。` | `水池容总容量为48吨。水池总容量为48吨。，4吨。` |
| `no_ptr` | `0.00` | `0.769` | `好吧，我现在这个问题 \| 题，题目是说一张叫空 \| 140米， \| 即10=320， \| 即140+25= \| 140米。` | `定池排水从12个水共：万池需成18吨水，同时耗来水吨池。计算按期间的总数：` |

#### `zh_multihop_entity` (`zh`)
- **Prompt**: `节点Orion连向网关Lyra；网关Lyra状态为降级；节点Draco连向缓存Vega；缓存Vega状态为正常。请问节点Orion最终处于何种状态？`

| Arm | `pi` | `RT` | `<think>` | `<answer>` |
|---|---:|---:|---|---|
| `baseline_v63` | `0.54` | `0.895` | `(0-think)` | `Dra点codrarestaurantco连向缓存/Va；` |
| `snap_080` | `0.41` | `0.813` | `(0-think)` | `点连节点Drcova向缓存Vga；适续处向缓存V状态。` |
| `blend_only` | `0.45` | `0.789` | `(0-think)` | `c连点节点DravoV向缓存ga；且依缓状态。` |
| `no_ptr` | `0.00` | `0.734` | `(0-think)` | `它输入处于O态连的流程可LNowSQR)连处于文本的节件进制。连向进行分态。` |

#### `en_multihop_entity` (`en`)
- **Prompt**: `Service Atlas calls Broker Nova; Broker Nova routes to Cache Helix; Cache Helix status is throttled; Service Titan calls Cache Mira; Cache Mira status is healthy. What is the final status of Service Atlas?`

| Arm | `pi` | `RT` | `<think>` | `<answer>` |
|---|---:|---:|---|---|
| `baseline_v63` | `0.59` | `0.876` | `(0-think)` | `Cache Mira is A healthy is what healthy.` |
| `snap_080` | `0.61` | `0.901` | `(0-think)` | `Cache is Mira Status is healthy is what is.The Mira to healthy is miraled.` |
| `blend_only` | `0.52` | `0.896` | `(0-think)` | `Cache Mira Status Cache is healthy he is what is.The mira calls healthy is mira as.` |
| `no_ptr` | `0.00` | `0.861` | `(0-think)` | `The routes of he brokerled is th routes healthy is atl cache serviceled, healthy is a broker to the service and and call of the service.Atl, Mira as Mira as as broker, and well t is titan rot is cacheled, and Nova, Broker; Mira is Li broker, and Service. Atl Mira is Cache titan ` |

#### `en_code_debug` (`en`)
- **Prompt**: `In Python, nums = [1, 2, 3, 4]; res = [x * 2 for x in nums if x % 2 == 0]. What is sum(res) and why?`

| Arm | `pi` | `RT` | `<think>` | `<answer>` |
|---|---:|---:|---|---|
| `baseline_v63` | `0.63` | `0.939` | `The title is welcome  \| different of one  \| int(x = 2 = /1) \| 3, 4) in 2 \| 3 = (x^2, 4(1)] \| 2 is (3, 45.` | `32725=308.` |
| `snap_080` | `0.79` | `0.940` | `The Title is Python! \| the nums of  \| int(x = 2, 1] \|  if 2, *3] \| [2/2] if = 3(1. \| ^ 2x = ([2) + 3.` | `for * x = if (2]` |
| `blend_only` | `0.73` | `0.946` | `The title is python  \| for nums of  \| int {x= 2 = 4] \|  [ 2x = 3, 1) ^ 2} \|  is (3, 92] \| x = [(2, 3) -1.` | `for [ x = x= * 2]` |
| `no_ptr` | `0.00` | `0.906` | `The title is python  \| features for  \| x = 2 = int (1] \| 3, 4) in 2 \| x = (2^2, 3) - 1] \| 5 is (3, 40.` | `36251840.` |

## 2. Probe S0-2: Real Next-Beat Conditional-Mean Decode Falsification Test

### Curated Bilingual Set (`n=4` groups)

| `M` | `pre_norm` | `cos(mean,prm)` | `cos(1gt,prm)` | `mean->gt` | `MeanTrap` | `k1024 RT` | `k1024 PrmOvl` | `k1024 NonStut` | `k128 RT` | `k128 PrmOvl` | `k128 NonStut` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `1.000` | `0.437` | `0.437` | `1.000` | `0.0%` | `0.863` | `68.5%` | `99.3%` | `0.821` | `58.4%` | `99.2%` |
| `2` | `0.909` | `0.444` | `0.407` | `0.909` | `0.0%` | `0.884` | `65.0%` | `97.6%` | `0.817` | `71.8%` | `100.0%` |
| `4` | `0.774` | `0.542` | `0.426` | `0.774` | `0.0%` | `0.837` | `54.7%` | `100.0%` | `0.815` | `48.5%` | `99.3%` |
| `8` | `0.736` | `0.535` | `0.395` | `0.736` | `9.4%` | `0.843` | `49.9%` | `98.2%` | `0.828` | `40.6%` | `99.0%` |

#### `zh_direct_qa` (`zh`) — `什么是哈希表？请简要说明它的平均查找时间复杂度。`

| `M` | `pre_norm` | `cos(mean,prm)` | `k1024` decoded (RT / PrmOvl) | `k128` decoded (RT / PrmOvl) |
|---:|---:|---:|---|---|
| `1` | `1.000` | `0.484` | `用哈希分散存记对键值。` (`0.91` / `20.0%`) | `对哈希配置重值的号用输出` (`0.77` / `25.0%`) |
| `2` | `0.848` | `0.548` | `用过哈希分希位置函数。` (`0.86` / `30.0%`) | `用哈希函数的直速输出。` (`0.82` / `30.0%`) |
| `4` | `0.737` | `0.574` | `用出搜函数中价值序列。` (`0.82` / `0.0%`) | `用数字去哈整率的分找出。` (`0.79` / `27.3%`) |
| `8` | `0.656` | `0.589` | `用于哈数象查函数排值。` (`0.80` / `20.0%`) | `用哈杂度确定输出的常值列` (`0.78` / `33.3%`) |

#### `en_direct_qa` (`en`) — `What is the boiling point of water at standard atmospheric pressure?`

| `M` | `pre_norm` | `cos(mean,prm)` | `k1024` decoded (RT / PrmOvl) | `k128` decoded (RT / PrmOvl) |
|---:|---:|---:|---|---|
| `1` | `1.000` | `0.297` | `Water is at boiling of pressure is 10.` (`0.82` / `87.5%`) | `Water is a boiling pressure to 10.` (`0.83` / `57.1%`) |
| `2` | `0.907` | `0.270` | `Water is standard boiling pressure, 100 was pressure.` (`0.87` / `75.0%`) | `106 Boiling is standard is water c.` (`0.77` / `71.4%`) |
| `4` | `0.718` | `0.322` | `Water is the boiling standard boiling point of 10 /9c.` (`0.80` / `80.0%`) | `12 is boiling of Pressure is the by 10.` (`0.75` / `66.7%`) |
| `8` | `0.745` | `0.297` | `Water is at pressure standard boiling standard is 10000.` (`0.83` / `88.9%`) | `1 water standard boiling of pressure is about 100.` (`0.84` / `66.7%`) |

#### `zh_logic_math` (`zh`) — `一个水池每小时进水12吨，同时排水4吨；水池总容量为48吨。请问从空池开始装满需要几小时？`

| `M` | `pre_norm` | `cos(mean,prm)` | `k1024` decoded (RT / PrmOvl) | `k128` decoded (RT / PrmOvl) |
|---:|---:|---:|---|---|
| `1` | `1.000` | `0.682` | `吨。每小时进排水为8。` (`0.92` / `100.0%`) | `小时吨80流水。` (`0.84` / `71.4%`) |
| `2` | `0.979` | `0.685` | `力。每小时洗进水量为8。` (`0.91` / `80.0%`) | `0小时水量为吨。` (`0.84` / `85.7%`) |
| `4` | `0.843` | `0.743` | `每摄水吨满小时少为8吨。` (`0.92` / `81.8%`) | `每小时水约80吨。` (`0.88` / `75.0%`) |
| `8` | `0.795` | `0.726` | `每小时要装水量为68吨。` (`0.89` / `90.9%`) | `每小时耗为60吨。` (`0.82` / `62.5%`) |

#### `en_multihop_entity` (`en`) — `Service Atlas calls Broker Nova; Broker Nova routes to Cache Helix; Cache Helix status is throttled; Service Titan calls Cache Mira; Cache Mira status is healthy. What is the final status of Service Atlas?`

| `M` | `pre_norm` | `cos(mean,prm)` | `k1024` decoded (RT / PrmOvl) | `k128` decoded (RT / PrmOvl) |
|---:|---:|---:|---|---|
| `1` | `1.000` | `0.285` | `Atl as Service of the Healthy.` (`0.80` / `66.7%`) | `Atlas is a Service of ` (`0.85` / `80.0%`) |
| `2` | `0.900` | `0.275` | `The calls of Servicethled.` (`0.89` / `75.0%`) | `The Status of Healthy final ` (`0.84` / `100.0%`) |
| `4` | `0.798` | `0.529` | `Atl broker service rot Broker th healthy.` (`0.82` / `57.1%`) | `He t Service rotThled.` (`0.84` / `25.0%`) |
| `8` | `0.749` | `0.529` | `Atl as rot He brokerthled.` (`0.86` / `0.0%`) | `He T as Atlservice thled.` (`0.87` / `0.0%`) |

### Corpus-Mined Neighborhood Set (`n=16` groups)

| `M` | `pre_norm` | `cos(mean,prm)` | `cos(1gt,prm)` | `mean->gt` | `MeanTrap` | `k1024 RT` | `k1024 PrmOvl` | `k1024 NonStut` | `k128 RT` | `k128 PrmOvl` | `k128 NonStut` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `1.000` | `0.320` | `0.320` | `1.000` | `0.0%` | `0.944` | `30.0%` | `96.9%` | `0.887` | `31.0%` | `99.6%` |
| `2` | `0.789` | `0.365` | `0.287` | `0.789` | `0.0%` | `0.847` | `32.9%` | `96.9%` | `0.811` | `33.5%` | `99.5%` |
| `4` | `0.644` | `0.364` | `0.232` | `0.644` | `12.5%` | `0.807` | `33.3%` | `100.0%` | `0.799` | `34.9%` | `100.0%` |
| `8` | `0.554` | `0.382` | `0.213` | `0.554` | `27.3%` | `0.817` | `48.1%` | `99.5%` | `0.797` | `40.9%` | `100.0%` |

#### `corpus_zh_00` (`zh`) — `生成一篇有关环保的文章，重点介绍如何减少塑料污染，并给出实用建议。
塑料污染越来越严重，大量废弃物进入海洋，危害环境和生物。深入探讨如何减少塑料污染，并给出实用建议。`

| `M` | `pre_norm` | `cos(mean,prm)` | `k1024` decoded (RT / PrmOvl) | `k128` decoded (RT / PrmOvl) |
|---:|---:|---:|---|---|
| `1` | `1.000` | `0.597` | `总之，塑料污染减少是每个` (`0.97` / `54.5%`) | ` 整体减少塑料污染就是一` (`0.90` / `63.6%`) |
| `2` | `0.871` | `0.628` | `环境污染不仅是每个问题，` (`0.89` / `36.4%`) | `环保不要是一个生态污染，` (`0.84` / `54.5%`) |
| `4` | `0.589` | `0.532` | `不看出污保下的是，` (`0.77` / `50.0%`) | `环保，还是能放在一下，` (`0.79` / `33.3%`) |
| `8` | `0.566` | `0.515` | `总是污染来说，` (`0.77` / `50.0%`) | `整体结论是个体都能染的，` (`0.70` / `18.2%`) |

#### `corpus_zh_01` (`zh`) — `先化简, 再求值: <=ft(1-x+(3)/(x+1) ) / \frac{x^{2}+4 x+4}{x+1}, 其中 x=\tan 45^{\circ}+<=ft(1/2 )^{-1}.`

| `M` | `pre_norm` | `cos(mean,prm)` | `k1024` decoded (RT / PrmOvl) | `k128` decoded (RT / PrmOvl) |
|---:|---:|---:|---|---|
| `1` | `1.000` | `0.584` | `简先化数代式 = f(` (`0.96` / `62.5%`) | `=简式先化(数简式Pf=` (`0.90` / `63.6%`) |
| `2` | `0.860` | `0.709` | `<st{ \fcr(2=` (`0.90` / `90.0%`) | `x =frt(s(2^` (`0.89` / `87.5%`) |
| `4` | `0.694` | `0.746` | `16 = t{2^(` (`0.88` / `85.7%`) | `x=16^2/3t(` (`0.88` / `88.9%`) |
| `8` | `0.694` | `0.757` | `x = 1}){2f(` (`0.91` / `100.0%`) | `x=(316)^(` (`0.89` / `83.3%`) |

#### `corpus_zh_02` (`zh`) — `根据某个主题，生成一个包含逻辑概述和相关事实的新闻文章。
主题：“人工智能进入医疗行业”`

| `M` | `pre_norm` | `cos(mean,prm)` | `k1024` decoded (RT / PrmOvl) | `k128` decoded (RT / PrmOvl) |
|---:|---:|---:|---|---|
| `1` | `1.000` | `0.091` | `总体来说，` (`1.00` / `0.0%`) | `体总是总体来说，` (`0.94` / `0.0%`) |
| `2` | `0.700` | `0.179` | `总体对和来说，` (`0.79` / `16.7%`) | `研究当般体验和总体，` (`0.73` / `11.1%`) |
| `4` | `0.644` | `0.161` | `总对的来说，` (`0.77` / `20.0%`) | `总体于未来的发展，` (`0.79` / `12.5%`) |
| `8` | `0.571` | `0.345` | `总之，智能的来` (`0.76` / `50.0%`) | `总论，人工智能的总及，` (`0.83` / `55.6%`) |

#### `corpus_zh_03` (`zh`) — `描述制作一本自己的DIY手工笔记本的过程。`

| `M` | `pre_norm` | `cos(mean,prm)` | `k1024` decoded (RT / PrmOvl) | `k128` decoded (RT / PrmOvl) |
|---:|---:|---:|---|---|
| `1` | `1.000` | `0.207` | `完成完以上步骤后，` (`0.99` / `0.0%`) | `然后完成下的步骤，` (`0.91` / `12.5%`) |
| `2` | `0.810` | `0.302` | `当执行步骤时，` (`0.87` / `0.0%`) | `当序以进行过程后，` (`0.86` / `25.0%`) |
| `4` | `0.577` | `0.200` | `当现进骤后，` (`0.71` / `0.0%`) | `并激动以下成就，` (`0.68` / `0.0%`) |
| `8` | `0.404` | `0.285` | `要获现过程后：` (`0.74` / `33.3%`) | `要获受功能过程后：` (`0.72` / `25.0%`) |

## 3. Probe S0-3: `K=4` Mode-Query Branch Collapse & Diversity Audit

| Head | `pair_cos` (p10/p50/p90) | `tether(mu)` (min/max) | `AncTrap` | `E_top1 Trap` | `AnyEsc|AncTrap` | `mu_wht` | `E_top1_wht` | `Oracle_boK` | `OracleAcc` | `branch_load_ema` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `micro_flow_head` | `0.814` (`0.67`/`0.83`/`0.93`) | `0.811` (`0.50`/`0.95`) | `9.1%` | `31.5%` | `18.5%` | `0.357` | `0.399` | `0.465` | `32.6%` | `[0.23,0.24,0.27,0.25]` |
| `macro_flow_head` | `0.785` (`0.64`/`0.81`/`0.90`) | `0.845` (`0.51`/`0.96`) | `21.2%` | `42.4%` | `0.0%` | `0.502` | `0.535` | `0.601` | `43.5%` | `[0.26,0.25,0.26,0.23]` |

### S0-3 Showcase First Answer Beat: All `K` Branches + `mu_u` (Pure Flow, No Pointer Snap)

#### `zh_direct_qa` (`zh` | `pair_cos=0.869`)
- **Prompt**: `什么是哈希表？请简要说明它的平均查找时间复杂度。`

| Branch | `Energy` | `cos(u, mu)` | `cos(u, ctx)` | `RT` | Decoded Text |
|---|---:|---:|---:|---:|---|
| `mu_u` | `-` | `1.000` | `0.611` | `0.803` | `哈希杂度一种是由鸡数的表` |
| `k=0` | `2.326` | `0.904` | `0.651` | `0.839` | `哈希杂度是指一种常数的分` |
| `k=1 *` | `2.637` | `0.865` | `0.643` | `0.820` | `哈h杂度是指一个常希的表` |
| `k=2` | `2.421` | `0.837` | `0.600` | `0.826` | `哈希·哈l)是一种直率表` |
| `k=3` | `2.281` | `0.862` | `0.584` | `0.779` | `什度是由简表的一个么数所` |

#### `en_direct_qa` (`en` | `pair_cos=0.899`)
- **Prompt**: `What is the boiling point of water at standard atmospheric pressure?`

| Branch | `Energy` | `cos(u, mu)` | `cos(u, ctx)` | `RT` | Decoded Text |
|---|---:|---:|---:|---:|---|
| `mu_u` | `-` | `1.000` | `0.669` | `0.783` | `Water is the pressure and point ` |
| `k=0` | `2.825` | `0.917` | `0.639` | `0.847` | `Boiling pressure of the point standard ` |
| `k=1` | `2.920` | `0.936` | `0.744` | `0.903` | `The boiling of atmospheric is standard ` |
| `k=2` | `2.846` | `0.931` | `0.663` | `0.899` | `At boiling   pressure is a point ` |
| `k=3 *` | `2.998` | `0.896` | `0.764` | `0.945` | `The point of is the standard atmospheric ` |

#### `zh_logic_math` (`zh` | `pair_cos=0.833`)
- **Prompt**: `一个水池每小时进水12吨，同时排水4吨；水池总容量为48吨。请问从空池开始装满需要几小时？`

| Branch | `Energy` | `cos(u, mu)` | `cos(u, ctx)` | `RT` | Decoded Text |
|---|---:|---:|---:|---:|---|
| `mu_u` | `-` | `1.000` | `0.709` | `0.743` | `容下每个水量是120水，` |
| `k=0 *` | `2.792` | `0.811` | `0.774` | `0.799` | `万池节成12水的水源：` |
| `k=1` | `2.588` | `0.878` | `0.789` | `0.803` | `池共成15小时以20个水` |
| `k=2` | `2.265` | `0.814` | `0.692` | `0.804` | `每40吨以120水，` |
| `k=3` | `2.333` | `0.855` | `0.711` | `0.836` | `当一天需要每池的2个水，` |

#### `zh_multihop_entity` (`zh` | `pair_cos=0.859`)
- **Prompt**: `节点Orion连向网关Lyra；网关Lyra状态为降级；节点Draco连向缓存Vega；缓存Vega状态为正常。请问节点Orion最终处于何种状态？`

| Branch | `Energy` | `cos(u, mu)` | `cos(u, ctx)` | `RT` | Decoded Text |
|---|---:|---:|---:|---:|---|
| `mu_u` | `-` | `1.000` | `0.566` | `0.702` | `可是它处于L态连接输级，` |
| `k=0` | `2.191` | `0.886` | `0.580` | `0.802` | `它可处于在线连流程库进行` |
| `k=1 *` | `2.242` | `0.895` | `0.601` | `0.751` | `它会处于连接缓文本中的进` |
| `k=2` | `2.090` | `0.850` | `0.656` | `0.800` | `可连接在LROV程序)` |
| `k=3` | `2.103` | `0.883` | `0.514` | `0.762` | `它处在输入传本的过程连进` |

#### `en_multihop_entity` (`en` | `pair_cos=0.859`)
- **Prompt**: `Service Atlas calls Broker Nova; Broker Nova routes to Cache Helix; Cache Helix status is throttled; Service Titan calls Cache Mira; Cache Mira status is healthy. What is the final status of Service Atlas?`

| Branch | `Energy` | `cos(u, mu)` | `cos(u, ctx)` | `RT` | Decoded Text |
|---|---:|---:|---:|---:|---|
| `mu_u` | `-` | `1.000` | `0.607` | `0.744` | `He Broker; th Service types broker led ` |
| `k=0` | `2.324` | `0.811` | `0.595` | `0.813` | `Atl broker Led is Service th service ` |
| `k=1` | `2.493` | `0.915` | `0.624` | `0.825` | `He broker t is a service cache led ` |
| `k=2` | `2.440` | `0.915` | `0.679` | `0.830` | `There Broker Cache Service t He calls service ` |
| `k=3 *` | `2.672` | `0.822` | `0.522` | `0.867` | `Healthy is a service rot to broker is ` |

#### `en_code_debug` (`en` | `pair_cos=0.661`)
- **Prompt**: `In Python, nums = [1, 2, 3, 4]; res = [x * 2 for x in nums if x % 2 == 0]. What is sum(res) and why?`

| Branch | `Energy` | `cos(u, mu)` | `cos(u, ctx)` | `RT` | Decoded Text |
|---|---:|---:|---:|---:|---|
| `mu_u` | `-` | `1.000` | `0.686` | `0.905` | `for = in range( int(x = 1, 4])` |
| `k=0` | `1.418` | `0.738` | `0.482` | `0.827` | `for if_nums(input(0) *]:` |
| `k=1 *` | `1.944` | `0.929` | `0.758` | `0.897` | `if = x = < int(4(0, 1)]` |
| `k=2` | `1.794` | `0.909` | `0.751` | `0.938` | `if = x = (int(2, 1, 4]` |
| `k=3` | `1.319` | `0.609` | `0.366` | `0.836` | `for x in example in python is the 0]:` |

## 4. Probe S0-4: Parallel-vs-Orthogonal New-Information Progression Decomposition

> Subspace: $S_{\text{known}} = \text{span}(u_{\text{ctx}}, u_{\text{prev}})$ via exact 2-vector Modified Gram-Schmidt.

### Answer Micro-Beats (All Steps)

| Predictor | `gt_par_E` | `pred_par_E` | `excess` | `total_wht_cos` | `par_contrib` | `orth_contrib` | **`orth_dir_cos`** | `par_share` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mu_u` | `0.135` | `0.224` | `+0.089` | `0.357` | `0.127` | `0.229` | **`0.276`** | `35.7%` |
| `u_energy_top1` | `0.135` | `0.324` | `+0.188` | `0.399` | `0.165` | `0.234` | **`0.300`** | `41.3%` |
| `u_oracle_best4` | `0.135` | `0.305` | `+0.169` | `0.465` | `0.168` | `0.298` | **`0.377`** | `36.0%` |
| `u_fused` | `0.135` | `0.385` | `+0.250` | `0.373` | `0.176` | `0.197` | **`0.258`** | `47.2%` |

### Answer Micro-Beats (Steps with `u_prev`)

| Predictor | `gt_par_E` | `pred_par_E` | `excess` | `total_wht_cos` | `par_contrib` | `orth_contrib` | **`orth_dir_cos`** | `par_share` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mu_u` | `0.139` | `0.183` | `+0.044` | `0.330` | `0.107` | `0.223` | **`0.263`** | `32.5%` |
| `u_energy_top1` | `0.139` | `0.322` | `+0.183` | `0.380` | `0.160` | `0.220` | **`0.284`** | `42.1%` |
| `u_oracle_best4` | `0.139` | `0.297` | `+0.158` | `0.449` | `0.164` | `0.286` | **`0.364`** | `36.4%` |
| `u_fused` | `0.139` | `0.396` | `+0.257` | `0.355` | `0.174` | `0.181` | **`0.241`** | `49.0%` |

### Answer Macro-Sentences (All Steps)

| Predictor | `gt_par_E` | `pred_par_E` | `excess` | `total_wht_cos` | `par_contrib` | `orth_contrib` | **`orth_dir_cos`** | `par_share` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mu_u` | `0.189` | `0.345` | `+0.155` | `0.502` | `0.230` | `0.272` | **`0.364`** | `45.8%` |
| `u_energy_top1` | `0.189` | `0.361` | `+0.172` | `0.535` | `0.237` | `0.298` | **`0.401`** | `44.4%` |
| `u_oracle_best4` | `0.189` | `0.349` | `+0.160` | `0.601` | `0.238` | `0.363` | **`0.483`** | `39.6%` |
| `u_fused` | `0.189` | `0.451` | `+0.262` | `0.520` | `0.263` | `0.257` | **`0.360`** | `50.5%` |
