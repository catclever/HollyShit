# P1-UG Chomskyan Role-Frame Prototype Verification Report (#133)

- **Backbone**: `checkpoints/p1_v3/charencoder_pt_v3_best` (step `50745`, device `mps`, total elapsed `616.57s`)
- **Two-Pass Constituent Isolation & Frozen PCA `W_concept`**: paired span cos `0.070` -> 64-D `0.090` (top-64 var `69.4%`, wild spans `ZH=512` / `EN=512` from `/Users/kael/.gemini/antigravity/brain/65b02f14-c057-4f1a-b740-e0ebab41e207/scratch/corpus_planb_50k.jsonl`)
- **Tier-2 Freeze (`#081`)**: frozen `92,353,540` params (`tok_emb` + `L0..L3` + `char_subspace_proj` + `W_concept`); trained `28,083,480` syntax/polarity params
- **Zero-Leakage Guardrail (`#076`)**: **`PASS (0 overlap)`** (checked against `2341` `#132` sentences, `326` ZH spans, `355` EN words)
- **Pre-Training Surface Shortcut Audit (`#080`)**: max shortcut `8.3%` (`lex_char_bigram` ZH-Passive `0.0%`, Clause-Flip `0.0%`, `surface_rel_pos` Cross-Passive `8.3%`)
- **Hard Gate A (`#132` Zero-Shot)**: **`3/6` gates passed** (`32-D h_sub` mean cosine `0.9957`)
- **Hard Gate B (`FrameNATRealizerProbe`)**: **`PARTIAL/FAIL`** on `48` held-out unseen triples (`1152` balanced train triples, min entity Agent/Patient count `18/15`, `proto_scale=12.14`)

## Hard Gate A: Zero-Shot `#132` Suites (`T1..T4`) — Frozen `P1 v3` vs `P1-UG`

| Representation | View | `T1 xling_4quad` | `T2 zh_passive` | `T2 zh_act->en_pass` | `T3 zh_dneg` | `T3 xling_pol` | `T4 zh_flip` | `T4 xling_bind` (`cflip`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `p1v3_z_god_frozen` | `raw` | **0.0%** | **0.0%** | **0.0%** | **6.2%** | **6.2%** | **0.0%** | **12.5%** (`0.0%`) |
| `p1v3_z_god_frozen` | `lang_centered` | **4.2%** | **0.0%** | **0.0%** | **6.2%** | **12.5%** | **0.0%** | **25.0%** (`0.0%`) |
| `p1v3_z_god_frozen` | `procrustes_loocv` | **4.2%** | **0.0%** | **6.2%** | **6.2%** | **81.2%** | **0.0%** | **18.8%** (`0.0%`) |
| `p1_ug_flat_1024` | `raw` | **62.5%** | **81.2%** | **68.8%** | **93.8%** | **87.5%** | **100.0%** | **50.0%** (`31.2%`) |
| `p1_ug_flat_1024` | `lang_centered` | **58.3%** | **84.4%** | **75.0%** | **93.8%** | **87.5%** | **100.0%** | **43.8%** (`31.2%`) |
| `p1_ug_flat_1024` | `procrustes_loocv` | **45.8%** | **84.4%** | **37.5%** | **93.8%** | **87.5%** | **100.0%** | **25.0%** (`31.2%`) |
| `p1_ug_frame_set` | `raw` | **62.5%** | **81.2%** | **68.8%** | **93.8%** | **87.5%** | **100.0%** | **68.8%** (`62.5%`) |
| `p1_ug_frame_set` | `lang_centered` | **62.5%** | **78.1%** | **68.8%** | **87.5%** | **68.8%** | **100.0%** | **62.5%** (`68.8%`) |

## Hard Gate A (`T5_tok_probe`): Unseen Token-Span Linear Role Transfer (`Ridge lambda=10.0`)

| Feature | `in_ZH_SVO` | `ZH_SVO->ZH_BEI` | `ZH_SVO+BEI->ZH_BA` | `EN_ACT->EN_PASS` | `ZH_ALL->EN_ALL` (raw) | `ZH_ALL->EN_ALL` (ctr) | `ZH_ALL->EN_ALL` (Procrustes) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L_top_frozen` | 96.6% | **22.1%** | 48.7% | **0.8%** | **51.6%** | 49.5% | 49.9% |
| `L_top_active` | 97.1% | **24.5%** | 51.0% | **0.0%** | **51.7%** | 53.1% | 51.3% |
| `h_rel` | 99.7% | **50.3%** | 97.7% | **99.2%** | **98.6%** | 99.7% | 49.1% |
| `h_role_tok` | 98.7% | **79.9%** | 96.1% | **99.2%** | **99.6%** | 99.6% | 99.6% |
| `h_sub` | 57.6% | **63.8%** | 67.2% | **13.8%** | **50.0%** | 50.5% | 51.6% |
| `surface_rel_pos` | 100.0% | **0.0%** | 100.0% | **0.0%** | **50.0%** | 50.0% | 50.0% |

## Hard Gate B: `FrameNATRealizerProbe` (Parallel Non-Autoregressive Decode from Single `ZH_SVO` `z_ug`)

| Target Realization Mode | Held-Out Triples | Exact Role-Order Acc | Parallel Token Acc | Exact Full-Seq Match |
|---|---:|---:|---:|---:|
| `ZH_ACTIVE` | 48 | **100.0%** | 100.0% | 100.0% |
| `ZH_PASSIVE_BEI` | 48 | **100.0%** | 100.0% | 100.0% |
| `ZH_BA` | 48 | **100.0%** | 100.0% | 100.0% |
| `EN_ACTIVE` | 48 | **10.4%** | 84.7% | 10.4% |
| `EN_PASSIVE` | 48 | **12.5%** | 89.0% | 12.5% |

- **2-Clause Flipped Graph Preservation (`C2；C1` encoded -> canonical `C1；C2` realized, `N=24`)**: ZH Binding Acc **`100.0%`** (Cross-Bind Error **`0.0%`**), EN Binding Acc **`83.3%`** (Cross-Bind Error **`8.3%`**)

### Side-by-Side Parallel NAT Realizations from Single `ZH_SVO` `z_ug` (Unseen Triples)

| Input (`ZH_SVO` only) | `(ZH, ACTIVE)` | `(ZH, PASSIVE_BEI)` | `(EN, ACTIVE)` | `(EN, PASSIVE)` |
|---|---|---|---|---|
| `面包师清洁了钟表匠。` | `面包师清洁了钟表匠。` | `钟表匠被面包师清洁了。` | `The baker observes the watchmaker.` | `The watchmaker was encouraged by the baker.` |
| `木匠培训了渔夫。` | `木匠培训了渔夫。` | `渔夫被木匠培训了。` | `The carpenter invites the angler.` | `The angler was trained by the carpenter.` |
| `裁缝安慰了园丁。` | `裁缝安慰了园丁。` | `园丁被裁缝安慰了。` | `The tailor greets the gardener.` | `The gardener was criticized by the tailor.` |
| `园丁压缩了雕塑师。` | `园丁压缩了雕塑师。` | `雕塑师被园丁压缩了。` | `The gardener stretches the sculptor.` | `The sculptor was praised by the gardener.` |
| `矿工模仿了牧羊人。` | `矿工模仿了牧羊人。` | `牧羊人被矿工模仿了。` | `The miner polls the shepherd.` | `The shepherd was observed by the miner.` |
| `渔夫润滑了魔术师。` | `渔夫润滑了魔术师。` | `魔术师被渔夫润滑了。` | `The angler reinforces the magician.` | `The magician was challenged by the angler.` |
| `牧羊人安抚了小提琴手。` | `牧羊人安抚了小提琴手。` | `小提琴手被牧羊人安抚了。` | `The shepherd invites the violinist.` | `The violinist was soothed by the shepherd.` |
| `钟表匠轮询了会计师。` | `钟表匠轮询了会计师。` | `会计师被钟表匠轮询了。` | `The watchmaker polls the accountant.` | `The accountant was observed by the watchmaker.` |

### 2-Clause Flipped Input (`C2；C1`) -> Canonical Parallel Realizations

| Input (`C2；C1` Flipped) | Decoded `(ZH, TWO_CLAUSE)` | Decoded `(EN, TWO_CLAUSE)` |
|---|---|---|
| `面包师清洁钟表匠；木匠培训渔夫。` | `木匠培训渔夫；面包师雇佣钟表匠。` | `The carpenter forgives the angler; the baker greets the watchmaker.` |
| `矿工模仿牧羊人；裁缝安慰园丁。` | `裁缝安慰园丁；矿工雇佣牧羊人。` | `The tailor trains the gardener; the miner calibrates the shepherd.` |
| `矿工模仿牧羊人；渔夫润滑魔术师。` | `渔夫润滑魔术师；矿工轮询牧羊人。` | `The angler visits the magician; the miner criticizes the shepherd.` |
| `牧羊人安抚小提琴手；钟表匠轮询会计师。` | `钟表匠轮询会计师；牧羊人轮询小提琴手。` | `The watchmaker imitates the accountant; the shepherd invites the violinist.` |
