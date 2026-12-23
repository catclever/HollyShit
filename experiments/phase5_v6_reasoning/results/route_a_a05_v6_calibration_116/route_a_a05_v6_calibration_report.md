# Route A Step A0.5: Real Trained v6 Right-Brain Coarse Calibration (#116)

- Device: `mps` | Smoke: `False` | Train/Val turns: `1600/240` (Native multi-sent Val: `97`) | Val beats: `814` | Elapsed: `254.97s`
- v6 Checkpoint: `/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/p5_v6_step7000/resume_phase5_v6_reasoning.pt` (`backbone=gated_deltanet_ptrgen`, `d_model=512`, whitener max diff: `g_mean=0.00e+00`, `g_std=0.00e+00`)
- Native-Only Val GT `CrossSentMacroCos` (`97` turns, `101` pairs): `raw=0.5010` (med `0.4887`), `wht=0.3223` (med `0.2886`)

## Part A0.5-1: Teacher-Forced v6 Principal-k Subspace Error Geometry

- Train EVR Curve: `k=16`: 0.2701 | `k=32`: 0.3979 | `k=64`: 0.5615 | `k=96`: 0.6731 | `k=128`: 0.7570 | `k=192`: 0.8688 | `k=256`: 0.9278 | `k=512`: 0.9861 | `k=1024`: 1.0000
- Predicted Macro vs GT `wht_cos`: mean `0.4882` (med `0.5130`, p10 `0.1918`, p90 `0.7382`)
- Pointer `pi` stats: TF micro mean=`0.1172` (`>=0.5`: 0.059, `>=0.8`: 0.026) | PredMacro micro mean=`0.1588` | Macro mean=`0.0824`

### All Clean Val Beats

| Variant | N | FullWht (mean/med/p10/p90) | Cos@32 (m/med/p10/p90) | Cos@64 (m/med/p10/p90) | Cos@128 (m/med/p10/p90) | Cos@256 (m/med) | NormR@64/128 | PMeanPred/GT@128 | NN@64/128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v6_tf_mu | 814 | 0.554/0.561/0.375/0.741 | 0.679/0.704/0.443/0.884 | 0.655/0.666/0.433/0.864 | 0.617/0.627/0.399/0.829 | 0.570/0.579 | 1.099/1.036 | 0.263/0.312 | 0.630/0.557 |
| v6_tf_flow | 814 | 0.645/0.662/0.425/0.846 | 0.750/0.791/0.508/0.937 | 0.726/0.753/0.504/0.925 | 0.695/0.715/0.455/0.904 | 0.654/0.674 | 1.132/1.072 | 0.379/0.312 | 0.718/0.657 |
| v6_tf_fused | 814 | 0.650/0.666/0.415/0.860 | 0.752/0.796/0.507/0.941 | 0.728/0.755/0.490/0.929 | 0.697/0.720/0.441/0.908 | 0.659/0.675 | 1.124/1.068 | 0.406/0.312 | 0.719/0.658 |
| v6_pred_macro_fused | 814 | 0.374/0.364/0.085/0.667 | 0.465/0.494/0.065/0.825 | 0.424/0.433/0.060/0.775 | 0.383/0.378/0.052/0.725 | 0.355/0.340 | 1.180/1.079 | 0.495/0.312 | 0.757/0.702 |

### Native Multi-Sentence Val Beats Only

| Variant | N | FullWht (mean/med/p10/p90) | Cos@32 (m/med/p10/p90) | Cos@64 (m/med/p10/p90) | Cos@128 (m/med/p10/p90) | Cos@256 (m/med) | NormR@64/128 | PMeanPred/GT@128 | NN@64/128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v6_tf_mu | 440 | 0.547/0.552/0.376/0.737 | 0.665/0.686/0.423/0.877 | 0.640/0.646/0.420/0.864 | 0.604/0.611/0.390/0.829 | 0.554/0.559 | 1.109/1.037 | 0.227/0.292 | 0.618/0.543 |
| v6_tf_flow | 440 | 0.642/0.653/0.431/0.841 | 0.746/0.780/0.514/0.941 | 0.719/0.736/0.499/0.929 | 0.688/0.700/0.438/0.907 | 0.644/0.656 | 1.136/1.075 | 0.368/0.292 | 0.701/0.635 |
| v6_tf_fused | 440 | 0.646/0.654/0.425/0.857 | 0.745/0.779/0.518/0.942 | 0.719/0.738/0.477/0.931 | 0.688/0.697/0.423/0.909 | 0.647/0.659 | 1.129/1.072 | 0.394/0.292 | 0.702/0.637 |
| v6_pred_macro_fused | 440 | 0.352/0.340/0.089/0.608 | 0.419/0.442/0.031/0.745 | 0.378/0.385/0.025/0.707 | 0.340/0.332/0.015/0.641 | 0.313/0.297 | 1.186/1.080 | 0.499/0.292 | 0.728/0.665 |

## Part A0.5-2: Frozen #098 Decode & Degraded Condition-Swap (`decode_n=128`, `swap_n=64`)

| Condition | WhtGT | RT_cos | CondRT | ValSemR@1 | BigramF1 | CharAcc | NonStut | UTF8% | SwapTgt | SwapOrig | SwapDelta | SwapWin% | CondSwapWin% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gt_k128 | 0.8731 | 0.8713 | 0.8430 | 0.9844 | 0.4185 | 0.2309 | 0.9980 | 100.0 | 0.8730 | 0.3296 | +0.5435 | 100.0 | 100.0 |
| v6_tf_fused_full1024 | 0.6677 | 0.6750 | 0.7853 | 0.5469 | 0.1972 | 0.1271 | 0.9977 | 100.0 | 0.6593 | 0.3303 | +0.3290 | 96.9 | 100.0 |
| v6_tf_fused_k128 | 0.6439 | 0.6762 | 0.7833 | 0.5625 | 0.1910 | 0.1219 | 0.9991 | 100.0 | 0.6941 | 0.3343 | +0.3598 | 96.9 | 100.0 |
| v6_tf_fused_k64 | 0.5888 | 0.6281 | 0.7435 | 0.4766 | 0.1277 | 0.0922 | 1.0000 | 100.0 | 0.6375 | 0.3333 | +0.3042 | 96.9 | 100.0 |
| v6_pred_macro_fused_k128 | 0.3271 | 0.4474 | 0.7745 | 0.1250 | 0.0489 | 0.0326 | 0.9984 | 100.0 | 0.4655 | 0.3101 | +0.1554 | 85.9 | 100.0 |
| zero_mean_baseline | 0.2203 | 0.3152 | 0.4227 | 0.0078 | 0.0016 | 0.0036 | 1.0000 | 100.0 | 0.3044 | 0.3260 | -0.0216 | 43.8 | 0.0 |

### A0.5-2 Side-by-Side Decoded Beat Samples

| # | GT | gt_k128 | v6_tf_fused_full1024 | v6_tf_fused_k128 | v6_tf_fused_k64 | v6_pred_macro_fused_k128 | zero_mean_baseline |
|---:|---|---|---|---|---|---|---|
| 1 | `要处理心理健康的问题，` | `处理心理健康的问题，` | `找出心理的健康，` | `要找好心理健康的问想，` | `要解身心健康的方面，` | `保养好身心健康的心理有力` | `要的` |
| 2 | `首先需要认识到问题的存在` | `需要先认到一同问题 ` | `需要先对以下问题，` | `首先需要理出一些问题，` | `首先需要考定一些问题，` | `可以下考虑几种方面轻压力` | `需的` |
| 3 | `，并且寻求专业帮助。` | `帮助并寻求专业。` | `心和问状。` | `意问题和心理。` | `维问题和情感。` | `下减少和心理压力：` | `要的` |
| 4 | `以下是一些可` | `以下是一些可以些 ` | `以下是一些可建议：` | `以下是一些可能建议：` | `以下是一些可用建议：` | `以下是一些可能建议：` | `目的` |
| 5 | `能有用的建议：` | `能有用的建议：` | `能建议的建议：` | `能有建议的建议：` | `些以下建议的建议：` | `以下建议的建议：` | `否的` |
| 6 | `* 环境方面：` | ` 面境环境：` | ` 保护自然环境方面，` | `应对环境保护环境，` | `保护生态关于环境；` | `积持合作和发展服务规划的` | `进的` |
| 7 | `侧重于保护自然世界。` | `保护于自然是重方面。` | `保护环境受生态方面。` | `保护环境对自然保护。` | `保护环境可护的问题。` | `市场合作和促进行业的能力` | `具的` |
| 8 | `具体主题如气候变化、` | `具体变主题：气候，` | `节成气候生态等、` | `共类气候环境、生态能因、` | `气候环境下变化和生物、` | `具体描述以下基据分析进行` | `进的。` |
| 9 | `温室气体排放、` | `温室气体放温气排放、` | `温生物源、` | `温水排、水、气候、` | `云候污染、生水、` | `属体范和产务，` | `进的` |
| 10 | `生物多样性丧失、` | `生物多样性丧失、` | `水候污染等、` | `水候污化、生态能源、` | `水温产生化和问题、` | `具体分类和风险： ` | `携的。` |

## Part A0.5-3: v6 Closed-Loop Showcase Rollout (`full1024` vs `proj_k128` vs `proj_k64`)

| Arm | ProjK | MeanBeats | MeanRT | MeanPi | NonStut | UTF8% | ProjCalls |
|---|---:|---:|---:|---:|---:|---:|---:|
| full1024 | None | 4.88 | 0.8494 | 0.2318 | 0.9967 | 100.0 | 0 |
| proj_k128 | 128 | 4.88 | 0.8086 | 0.2259 | 0.9971 | 100.0 | 8 |
| proj_k64 | 64 | 4.88 | 0.7690 | 0.2187 | 0.9954 | 100.0 | 8 |

#### [zh_hashtable] `什么是哈希表？请简要说明它的平均查找时间复杂度。`
- **full1024** (`4` beats, `NonStut=1.000`, `RT=0.744`): `哈函数中是H的概度为相现杂度的数，进而分表的常数。相为。`
- **proj_k128** (`4` beats, `NonStut=1.000`, `RT=0.715`): `其什度是指希号中的高为必度是x和列的常数，具体计分出中的类的变数是要的相式。`
- **proj_k64** (`4` beats, `NonStut=1.000`, `RT=0.700`): `该温度之终是太空的加度因间杂度的列组现的函数，具体按是组成常类的参数。次等为15。`

#### [zh_company_x_news] `公司 X 宣布将在未来几个月内开展一项新项目，据悉该项目将重点关注可持续发展和环境保护 根据提供的输入文本，生成一篇类似于新闻报道的文章。`
- **full1024** (`4` beats, `NonStut=1.000`, `RT=0.767`): `科技组织将在未来发展可期发展新的环境，持续发展和环境保护的实步。`
- **proj_k128** (`4` beats, `NonStut=1.000`, `RT=0.791`): `科技规展将有注在实施能产环境发展和可产的影响，发展环境措施和可持续保产实现的影响。`
- **proj_k64** (`4` beats, `NonStut=1.000`, `RT=0.765`): `政策正在推进产品保护的计动将增强应对环境发展，实现资源进展和保护措施的影响的进步。`

#### [zh_luxury_car_rewrite] `此次车展展出了最新型号的豪车，包括Buggati、Lamborghini、Ferrari等品牌，他们的价格高昂、配置豪华，吸引了大批车迷前来观展 修改这篇文章，使其更容易理解。`
- **full1024** (`3` beats, `NonStut=1.000`, `RT=0.901`): `此辆汽车展现了最新的号型豪车，包B吸引到了大批车迷展`
- **proj_k128** (`3` beats, `NonStut=1.000`, `RT=0.764`): `该机车出展现有最新的0色车有和色豪车，吸迷到来了大批展观车`
- **proj_k64** (`3` beats, `NonStut=0.963`, `RT=0.658`): `上期展现了最新的惊色批车车有惊批车、车客户引到了大批观展`

#### [zh_ai_data_analysis] `能否为我提供一些关于AI数据分析的小贴士？<eoh>`
- **full1024** (`4` beats, `NonStut=0.974`, `RT=0.849`): `利用人工智能分析的数据需可用据型的数据，以可以以下一些的步骤：1. 数据分析：`
- **proj_k128** (`4` beats, `NonStut=0.977`, `RT=0.863`): `利用人工智能进行数据分析具并利用数据的数据分析，您可以以下几些步骤来实施：1.数据分析。`
- **proj_k64** (`4` beats, `NonStut=1.000`, `RT=0.848`): `使用人工智能可分析数据需具并利用数量的数据分析，以下可以是一些步骤来提供测1. 数据分析。`

#### [en_team_dynamic] `What advice would you give for building an effective team dynamic?<eoh>`
- **full1024** (`4` beats, `NonStut=1.000`, `RT=0.932`): `The woile for buding ective woul de `
- **proj_k128** (`4` beats, `NonStut=1.000`, `RT=0.860`): `The whoe boldresign wou he cesptire `
- **proj_k64** (`4` beats, `NonStut=1.000`, `RT=0.801`): `I thre olde on rethe roduceal `

#### [en_africa_countries] `Select all countries that are located in Africa`
- **full1024** (`8` beats, `NonStut=1.000`, `RT=0.931`): `The seal conturies rou the conturies fo net conturies rone ts contrides `
- **proj_k128** (`8` beats, `NonStut=1.000`, `RT=0.864`): `The sre conretries thes or corestrien thes or procestion fore ts poncetries `
- **proj_k64** (`8` beats, `NonStut=1.000`, `RT=0.812`): `Theore ros the rocaties ho tre proctiens th ore procties ho tre `

#### [en_css_website] `Create a cascading stylesheet for a website.`
- **full1024** (`8` beats, `NonStut=1.000`, `RT=0.874`): `The a sre costriced as othe cortined a tescorin sat necotir s`
- **proj_k128** (`8` beats, `NonStut=1.000`, `RT=0.827`): `The hoe preaces or thas oe prasedicon hs a eprocides tha noeprices no`
- **proj_k64** (`8` beats, `NonStut=1.000`, `RT=0.812`): `The ae the or prodaces ol the podic netha reordic metho re`

#### [zh_aapl_stock] `股票代码：AAPL（苹果公司） 帮我生成一份五年内某支股票的股票价格报告。`
- **full1024** (`4` beats, `NonStut=1.000`, `RT=0.796`): `A苹果公司（P股BinaC股元A公司0 205)`
- **proj_k128** (`4` beats, `NonStut=1.000`, `RT=0.786`): `苹果L公司公司AIn Ab公司（Pian A基邦公司(AIn）= $205a年`
- **proj_k64** (`4` beats, `NonStut=1.000`, `RT=0.755`): `苹果A公司由APin股产股资公司< AJob：=185年 20股资公司 A 国。`
