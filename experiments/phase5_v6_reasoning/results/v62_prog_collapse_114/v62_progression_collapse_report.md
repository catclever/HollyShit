# Phase 5 v6.2 Turn-Wide GS Progression & Coupled Subspace RVQ Collapse (#114)

- Device: `mps` | Smoke: `False` | Best RVQ: `subspace_p256_rvq32x2`

## Exp 1: Subspace RVQ Reconstruction & Frozen #098 Left-Brain Decode

| Config | EVR | RawCos | WhtCos | CharAcc | BigramF1 | RT_cos | NonStut | UTF8% | BF1_Ret% | RT_Ret% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| oracle_clean_p1 | 1.0000 | 0.9994 | 0.9994 | 0.6552 | 0.7617 | 0.9629 | 0.9963 | 100.0 | 100.0 | 100.0 |
| naive_full1024_rvq8 | 1.0000 | 0.7817 | 0.6937 | 0.1786 | 0.2905 | 0.7732 | 1.0000 | 100.0 | 38.1 | 80.3 |
| subspace_p256_rvq16x2 | 0.9278 | 0.8939 | 0.8504 | 0.2733 | 0.4766 | 0.8820 | 1.0000 | 100.0 | 62.6 | 91.6 |
| subspace_p256_rvq16x3 | 0.9278 | 0.9323 | 0.9042 | 0.3275 | 0.5696 | 0.9084 | 0.9970 | 100.0 | 74.8 | 94.3 |
| subspace_p256_rvq32x2 | 0.9278 | 0.9522 | 0.9323 | 0.3484 | 0.6132 | 0.9238 | 0.9978 | 100.0 | 80.5 | 95.9 |

## Exp 2: 3-Arm Turn-Wide GS Horizontal Progression

| Arm | CopyPrev% | Period2Osc% | CrossSentRep% | MacroCos | ProgAUC | IntraDocR@1 | RawCos | WhtCos | BeatStopF1 | TurnStopF1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v6_static_baseline | 51.89 | 29.61 | 48.41 | 0.7259 | 0.4819 | 0.2548 | 0.4205 | 0.2343 | 0.6468 | 0.9917 |
| v62_intra_sent_gs | 0.00 | 0.00 | 0.00 | 0.7100 | 0.5583 | 0.2915 | 0.3749 | 0.1192 | 0.6822 | 0.9917 |
| v62_turn_wide_gs | 0.00 | 0.00 | 0.00 | 0.3627 | 0.5316 | 0.2575 | 0.3612 | 0.0942 | 0.6534 | 0.9917 |

## Exp 3: 4-Arm Closed-Loop Frozen #098 Left-Brain

| Arm | ManifoldNN | CL_SemR@1 | EntRec | DistBigram% | P2Echo% | XSentOvlp% | Runaway% | NonStut | UTF8% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cl_static_cont_flow | 0.5509 | 0.3333 | 0.0000 | 76.7 | 1.2 | 9.1 | 0.0 | 0.9987 | 100.0 |
| cl_turn_gs_cont_flow | 0.3903 | 0.2083 | 0.0000 | 88.1 | 1.2 | 0.3 | 4.2 | 0.9979 | 100.0 |
| cl_turn_gs_wiring_a_bridge | 0.3607 | 0.1250 | 0.0000 | 91.5 | 0.0 | 0.7 | 0.0 | 0.9975 | 100.0 |
| cl_turn_gs_wiring_b_direct_rvq | 0.3438 | 0.1250 | 0.0000 | 79.0 | 16.4 | 6.0 | 12.5 | 0.9934 | 100.0 |

### Benchmark Showcase Side-by-Side Decoded Texts

#### [zh_hashtable] `什么是哈希表？请简要说明它的平均查找时间复杂度。`
- **cl_static_cont_flow** (`6` beats): `基本用可能的过析是数量可以组文串中：具体值。 杂的根据，及。基础。 | 以下是一些应用的步况：7. 基于更识 想法：`
- **cl_turn_gs_cont_flow** (`5` beats): `程机是可的是使用模像在一用需要组成的硬件和共可和组成特等。e | e`
- **cl_turn_gs_wiring_a_bridge** (`6` beats): `见下列少学家技术质量的说用餐能目序利出情件，可以深呼吸高在学习风g。el 数据进行计划， | 具加一种基件的视历性质：| 0s发积`
- **cl_turn_gs_wiring_b_direct_rvq** (`6` beats): `语，语，t水` 语， | 是，是，`

#### [zh_company_x_news] `公司 X 宣布将在未来几个月内开展一项新项目，据悉该项目将重点关注可持续发展和环境保护
根据提供的输入文本，生成一篇类似于新闻报道的文章。`
- **cl_static_cont_flow** (`6` beats): `科能您在未来利用机园推动户来发现该行业的能力来营业的 | 根据和消费的环境，环境的重的影势。 a加强，环p。`
- **cl_turn_gs_cont_flow** (`6` beats): `科技传布在2年全球存有了企业和为广泛的机场存在，能 | 面年，尽e`
- **cl_turn_gs_wiring_a_bridge** (`6` beats): `数您可以运动的质量；以下的自新生验和80 健康变成为其里。 | 吸争在的高的保会等领域，便略整个市场、研略或中体国家公导的所在理论和产争`
- **cl_turn_gs_wiring_b_direct_rvq** (`8` beats): `当国里的会议：是学服务流行可供大数据流境显乐和是的山纪， | 且学学可用现体等对机子进行方虑 明午正在古子豆排。是，`

#### [zh_luxury_car_rewrite] `此次车展展出了最新型号的豪车，包括Buggati、Lamborghini、Ferrari等品牌，他们的价格高昂、配置豪华，吸引了大批车迷前来观展
修改这篇文章，使其更容易理解。`
- **cl_static_cont_flow** (`5` beats): `最用的电车进人们在该列现机的飞售。次的火品基础。 | 当前这一期是计的范景在，基础的火色选择，来路。`
- **cl_turn_gs_cont_flow** (`5` beats): `我以年被潜在大麻至鲁士、贵。 | 我，e`
- **cl_turn_gs_wiring_a_bridge** (`6` beats): `科学家担定AI1 它来通到类itho =《小富西出生期， | 月乐线上传，我面发生时中医饭
表2年决定具备的重虑商务`
- **cl_turn_gs_wiring_b_direct_rvq** (`5` beats): `是，是学学， | 是学是，`

#### [zh_ai_data_analysis] `能否为我提供一些关于AI数据分析的小贴士？<eoh>`
- **cl_static_cont_flow** (`5` beats): `可以提供应用分析。具体数据化的应用方法。明确分析。跟据方面。 | 以下是一些建议的方法：1. 软测：数据，需求。`
- **cl_turn_gs_cont_flow** (`7` beats): `您可以使用型机器配于 可设标分业数量，具。 | 以下是一些可能常用的方现行1. 分析建议： es`
- **cl_turn_gs_wiring_a_bridge** (`6` beats): `可以使用优化工机的标片拼用程可注化为自动设置，什么机是将计算您的领域来常。数以探索不需的季落。 | 以下是一些性能的介小：1,并学布存学人识`
- **cl_turn_gs_wiring_b_direct_rvq** (`8` beats): `《红歌公园是一道全语战车多工构、一下：简，是学 | 是学是学是学学，`

#### [en_team_dynamic] `What advice would you give for building an effective team dynamic?<eoh>`
- **cl_static_cont_flow** (`2` beats): `> | !E0}!`
- **cl_turn_gs_cont_flow** (`3` beats): `1', @<op ! | Domphe HTC Lmth>`
- **cl_turn_gs_wiring_a_bridge** (`5` beats): `!<! | ∀ 是计算机 0Te !D Coystle htmlth>`
- **cl_turn_gs_wiring_b_direct_rvq** (`5` beats): `简学: 东日科河 | 是 下g性思议：合确解决任务的目施。是，`

#### [en_africa_countries] `Select all countries that are located in Africa`
- **cl_static_cont_flow** (`2` beats): `E! | phITanct 0;`
- **cl_turn_gs_cont_flow** (`2` beats): `h'ip { | Thtm DELp>10`
- **cl_turn_gs_wiring_a_bridge** (`3` beats): `!<! | 我是能在着失Ye。维，与日人耶！`
- **cl_turn_gs_wiring_b_direct_rvq** (`5` beats): `是学 | 作品灵：发计歌 。学，时，时学`

#### [en_css_website] `Create a cascading stylesheet for a website.`
- **cl_static_cont_flow** (`2` beats): `O<! | CHDT_ty: 0;`
- **cl_turn_gs_cont_flow** (`2` beats): `ThOp ! | ohtmCL_D`
- **cl_turn_gs_wiring_a_bridge** (`5` beats): `!<! | 𺀙'学]：Ones [ OX面文：#Ho dinplc:`
- **cl_turn_gs_wiring_b_direct_rvq** (`4` beats): `是， | 时，语，是学`

#### [zh_aapl_stock] `股票代码：AAPL（苹果公司）
帮我生成一份五年内某支股票的股票价格报告。`
- **cl_static_cont_flow** (`5` beats): `哪体产品数据对置要配列的价值。值的产品根据。 | 当前按述包入条型的数据：数据基定，加件范围。`
- **cl_turn_gs_cont_flow** (`6` beats): `使用线5位公型软件可以型交票数据供以配等。 | 应用在线基本是：0现中分制，为以+等，`
- **cl_turn_gs_wiring_a_bridge** (`7` beats): `函数可能联系计算中个人（4. 回到有要的密码。io倾视数学知念（<m: | `里是们的序数符，当认 下 严士，菜本r均1 同 以下是一个参解片：`
- **cl_turn_gs_wiring_b_direct_rvq** (`8` beats): `且先生的机的时题：是，是， | 直到20年度伦全晰障
是，是，是学`
