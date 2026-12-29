# P1 v3 Cross-Lingual Proposition & Syntax Invariance Probe (#132)

- **Checkpoint**: `checkpoints/p1_v3/charencoder_pt_v3_best` (step `50745`, device `cpu`, elapsed `126.41s`)
- **Architecture**: `d_model=1024`, `z_dim=1024`, `n_layers=6`, `num_slots=32`, `slot_code_dim=64`
- **Dissection Parity**: `holo_pooler` max abs err `0.00e+00`, `encode_tokens` max abs err `0.00e+00`
- **Automatic Verdict**: **`FAIL_SURFACE_AND_LEXICAL_BAG_DOMINATED`** (`0/5` core invariance gates passed)

## Automatic Architectural Verdict Summary

| Gate | Rule / Threshold | Observed (`p1_z_god` / Final Layer) | Status |
|---|---|---|---|
| `V1_holo_activity` | `slot_to_glob_norm_ratio >= 0.20` | `0.208` | PASS |
| `V2_T1_xling_role` | `xling_4quad_acc >= 75.0%` | `4.2%` (Procrustes `4.2%`, vs-Zswap `0.0%`) | FAIL |
| `V3_T2_voice_inv` | `zh_passive >= 75%` & `xling_act->enpass >= 75%` | ZH-Bei `0.0%`, ZH-Act->EN-Pass `0.0%` | FAIL |
| `V4_T3_polarity` | `zh_dneg >= 75%` & `xling_polarity >= 75%` | ZH-DNeg `6.2%`, XLing-Pol `12.5%` | FAIL |
| `V5_T4_2hop_bind` | `zh_flip_vs_cross >= 75%` & `xling_bind >= 75%` | ZH-Flip `0.0%`, XLing-Bind `25.0%` (ClauseFlip `0.0%`) | FAIL |
| `V6_T5_tok_role` | `SVO->BEI`, `ACT->PASS`, `ZH->EN >= 65%` | SVO->BEI `32.8%`, ACT->PASS `1.0%`, ZH->EN `46.2%` | FAIL |

### Diagnostic Flags
- SURFACE_SLOT_POS_TRAP: `slot_pos` boosts canonical SVO T1 (+0.33) but inverts `被` passive T2 (0.09, nopos delta -0.09).
- TOKEN_SURFACE_POS_INVERSION_079: `L6` `ZH_SVO -> ZH_BEI` accuracy is 0.328 (< 0.50), confirming surface-position dominance in token states.

## Part 0: Internal `holo_pooler` Anatomy Telemetry

- **Learned Scalars**: `route_scale=5.7416` (eff `5.7416`), `softplus(mass_half_point)=0.3459` (eff `0.3459`), `slot_attn_scale=0.5080`, `slot_fuse_scale=0.4845`, `ln(K)=3.466`

| Subset | N | `||h_glob||_2` | `||s_fuse * holo||_2` | `slot/glob` Ratio | `cos(h_glob, holo)` | Active Slots (`p>0.2`) | Token Route Ent (`H/lnK`) | Slot Mass Ent (`H/lnK`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ZH` | 256 | 36.133 | 6.789 | 0.188 | +0.030 | 20.379 | 1.591 (`45.9%`) | 1.594 (`46.0%`) |
| `EN` | 176 | 32.417 | 7.630 | 0.236 | -0.015 | 32.000 | 1.415 (`40.8%`) | 1.418 (`40.9%`) |
| `ALL` | 432 | 34.619 | 7.131 | 0.208 | +0.012 | 25.113 | 1.520 (`43.8%`) | 1.522 (`43.9%`) |

## Suite T1: Cross-Lingual Transitive Role Alignment (`T1_xling_role`, 24 Families = 96 Sents)

| Representation | View | `xling_vs_zswap` | `xling_dir_acc` | `xling_4quad_acc` | `Delta_xling` | `mono_zh_cos` | `mono_en_cos` |
|---|---|---:|---:|---:|---:|---:|---:|
| `lex_char_bigram` | `raw` | 0.0% | 1.0% | **0.0%** | `+0.000` | 0.846 | 0.988 |
| `p1_z_god` | `raw` | 0.0% | 55.2% | **0.0%** | `+0.001` | 0.977 | 0.976 |
| `p1_z_god` | `lang_centered` | 0.0% | 54.2% | **4.2%** | `+0.002` | 0.964 | 0.886 |
| `p1_z_god` | `procrustes_loocv` | 0.0% | 50.0% | **4.2%** | `-0.001` | 0.963 | 0.876 |
| `p1_s_pool` | `raw` | 0.0% | 56.2% | **8.3%** | `+0.001` | 0.963 | 0.966 |
| `p1_s_pool` | `lang_centered` | 0.0% | 56.2% | **12.5%** | `+0.002` | 0.949 | 0.860 |
| `p1_s_pool` | `procrustes_loocv` | 0.0% | 52.1% | **8.3%** | `+0.000` | 0.949 | 0.847 |
| `p1_h_glob_only` | `raw` | 0.0% | 49.0% | **0.0%** | `+0.001` | 0.975 | 0.974 |
| `p1_h_glob_only` | `lang_centered` | 0.0% | 52.1% | **4.2%** | `+0.001` | 0.967 | 0.894 |
| `p1_h_glob_only` | `procrustes_loocv` | 0.0% | 44.8% | **0.0%** | `-0.001` | 0.967 | 0.886 |
| `p1_holo_slots_only` | `raw` | 0.0% | 57.3% | **16.7%** | `+0.002` | 0.981 | 0.981 |
| `p1_holo_slots_only` | `lang_centered` | 27.1% | 61.5% | **41.7%** | `+0.030` | 0.439 | 0.741 |
| `p1_holo_slots_only` | `procrustes_loocv` | 27.1% | 63.5% | **37.5%** | `+0.051` | 0.265 | 0.328 |
| `p1_holo_slots_nopos` | `raw` | 0.0% | 50.0% | **4.2%** | `+0.000` | 0.999 | 0.998 |
| `p1_holo_slots_nopos` | `lang_centered` | 0.0% | 49.0% | **8.3%** | `+0.001` | 0.968 | 0.964 |
| `p1_holo_slots_nopos` | `procrustes_loocv` | 0.0% | 54.2% | **0.0%** | `+0.002` | 0.955 | 0.879 |
| `p1_slot_set_maxsim` | `raw` | 93.8% | 55.2% | **8.3%** | `+0.000` | 0.754 | 0.850 |
| `p1_slot_set_maxsim` | `lang_centered` | 0.0% | 50.0% | **4.2%** | `-0.000` | 0.344 | 0.497 |
| `p1_slot_set_maxsim_nopos` | `raw` | 79.2% | 50.0% | **4.2%** | `+0.000` | 0.802 | 0.865 |
| `p1_slot_set_maxsim_nopos` | `lang_centered` | 0.0% | 51.0% | **12.5%** | `+0.001` | 0.350 | 0.465 |

## Suite T2: Active / `把` / `被` / EN-Passive Voice Invariance (`T2_voice`, 16 Families = 128 Sents)

| Representation | View | `zh_passive_vs_actswap` (`Bei` Anchor) | `zh_ba_vs_actswap` | `xling_act->enpass_4q` | `Delta_act->enpass` | `xling_bei->enpass_4q` |
|---|---|---:|---:|---:|---:|---:|
| `lex_char_bigram` | `raw` | **68.8%** (`68.8%`) | 0.0% | **0.0%** | `+0.000` | 0.0% |
| `p1_z_god` | `raw` | **0.0%** (`21.9%`) | 21.9% | **0.0%** | `-0.001` | 12.5% |
| `p1_z_god` | `lang_centered` | **0.0%** (`21.9%`) | 21.9% | **0.0%** | `-0.003` | 6.2% |
| `p1_z_god` | `procrustes_loocv` | **0.0%** (`21.9%`) | 21.9% | **6.2%** | `-0.003` | 12.5% |
| `p1_s_pool` | `raw` | **0.0%** (`9.4%`) | 25.0% | **0.0%** | `-0.001` | 18.8% |
| `p1_s_pool` | `lang_centered` | **0.0%** (`9.4%`) | 25.0% | **0.0%** | `-0.003` | 6.2% |
| `p1_s_pool` | `procrustes_loocv` | **0.0%** (`9.4%`) | 25.0% | **0.0%** | `-0.004` | 6.2% |
| `p1_h_glob_only` | `raw` | **0.0%** (`25.0%`) | 15.6% | **6.2%** | `-0.001` | 0.0% |
| `p1_h_glob_only` | `lang_centered` | **0.0%** (`28.1%`) | 12.5% | **0.0%** | `-0.002` | 6.2% |
| `p1_h_glob_only` | `procrustes_loocv` | **0.0%** (`25.0%`) | 12.5% | **0.0%** | `-0.002` | 0.0% |
| `p1_holo_slots_only` | `raw` | **9.4%** (`12.5%`) | 84.4% | **0.0%** | `-0.002` | 0.0% |
| `p1_holo_slots_only` | `lang_centered` | **9.4%** (`12.5%`) | 81.2% | **18.8%** | `-0.039` | 12.5% |
| `p1_holo_slots_only` | `procrustes_loocv` | **6.2%** (`12.5%`) | 81.2% | **18.8%** | `-0.009` | 25.0% |
| `p1_holo_slots_nopos` | `raw` | **6.2%** (`28.1%`) | 15.6% | **0.0%** | `-0.000` | 0.0% |
| `p1_holo_slots_nopos` | `lang_centered` | **0.0%** (`25.0%`) | 21.9% | **0.0%** | `-0.003` | 12.5% |
| `p1_holo_slots_nopos` | `procrustes_loocv` | **0.0%** (`31.2%`) | 21.9% | **6.2%** | `-0.003` | 6.2% |
| `p1_slot_set_maxsim` | `raw` | **31.2%** (`46.9%`) | 53.1% | **6.2%** | `-0.000` | 12.5% |
| `p1_slot_set_maxsim` | `lang_centered` | **12.5%** (`43.8%`) | 56.2% | **0.0%** | `-0.000` | 0.0% |
| `p1_slot_set_maxsim_nopos` | `raw` | **34.4%** (`46.9%`) | 75.0% | **0.0%** | `-0.000` | 12.5% |
| `p1_slot_set_maxsim_nopos` | `lang_centered` | **3.1%** (`31.2%`) | 46.9% | **0.0%** | `-0.002` | 12.5% |

## Suite T3: Polarity & Double Negation (`T3_neg`, 16 Families = 80 Sents)

| Representation | View | `zh_dneg_vs_sneg_acc` | `Delta_dneg` | `xling_polarity_4quad` | `Delta_polarity` | `mono_zh_pos_neg` | `mono_en_pos_neg` |
|---|---|---:|---:|---:|---:|---:|---:|
| `lex_char_bigram` | `raw` | **0.0%** | `-0.084` | **0.0%** | `+0.000` | 0.903 | 0.948 |
| `p1_z_god` | `raw` | **6.2%** | `-0.047` | **6.2%** | `+0.001` | 0.899 | 0.988 |
| `p1_z_god` | `lang_centered` | **6.2%** | `-0.071` | **12.5%** | `+0.002` | 0.852 | 0.943 |
| `p1_z_god` | `procrustes_loocv` | **6.2%** | `-0.080` | **81.2%** | `+0.050` | 0.848 | 0.940 |
| `p1_s_pool` | `raw` | **0.0%** | `-0.089` | **0.0%** | `+0.001` | 0.908 | 0.987 |
| `p1_s_pool` | `lang_centered` | **0.0%** | `-0.119` | **25.0%** | `+0.001` | 0.882 | 0.943 |
| `p1_s_pool` | `procrustes_loocv` | **0.0%** | `-0.126` | **81.2%** | `+0.037` | 0.882 | 0.941 |
| `p1_h_glob_only` | `raw` | **6.2%** | `-0.055` | **18.8%** | `+0.001` | 0.882 | 0.986 |
| `p1_h_glob_only` | `lang_centered` | **6.2%** | `-0.070` | **6.2%** | `+0.003` | 0.852 | 0.943 |
| `p1_h_glob_only` | `procrustes_loocv` | **6.2%** | `-0.079` | **81.2%** | `+0.050` | 0.849 | 0.941 |
| `p1_holo_slots_only` | `raw` | **0.0%** | `-0.005` | **0.0%** | `+0.001` | 0.998 | 0.993 |
| `p1_holo_slots_only` | `lang_centered` | **0.0%** | `-0.196` | **6.2%** | `+0.013` | 0.907 | 0.865 |
| `p1_holo_slots_only` | `procrustes_loocv` | **0.0%** | `-0.205` | **12.5%** | `+0.029` | 0.907 | 0.821 |
| `p1_holo_slots_nopos` | `raw` | **0.0%** | `-0.003` | **0.0%** | `+0.001` | 0.999 | 0.993 |
| `p1_holo_slots_nopos` | `lang_centered` | **0.0%** | `-0.253` | **12.5%** | `+0.013` | 0.894 | 0.821 |
| `p1_holo_slots_nopos` | `procrustes_loocv` | **0.0%** | `-0.302` | **18.8%** | `+0.050` | 0.876 | 0.762 |
| `p1_slot_set_maxsim` | `raw` | **100.0%** | `+0.011` | **6.2%** | `-0.000` | 0.784 | 0.850 |
| `p1_slot_set_maxsim` | `lang_centered` | **6.2%** | `-0.008` | **0.0%** | `-0.000` | 0.358 | 0.568 |
| `p1_slot_set_maxsim_nopos` | `raw` | **100.0%** | `+0.008` | **0.0%** | `-0.000` | 0.824 | 0.860 |
| `p1_slot_set_maxsim_nopos` | `lang_centered` | **6.2%** | `-0.024` | **6.2%** | `-0.001` | 0.343 | 0.557 |

## Suite T4: 2-Edge Graph Multi-Entity Binding (`T4_binding`, 16 Families = 128 Sents)

| Representation | View | `zh_flip_vs_cross` | `en_flip_vs_cross` | `xling_binding_4quad` | `Delta_xbind` | `xling_clauseflip_4quad` |
|---|---|---:|---:|---:|---:|---:|
| `lex_char_bigram` | `raw` | **0.0%** | 0.0% | **0.0%** | `+0.000` | 0.0% |
| `p1_z_god` | `raw` | **0.0%** | 0.0% | **12.5%** | `+0.003` | 0.0% |
| `p1_z_god` | `lang_centered` | **0.0%** | 0.0% | **25.0%** | `+0.006` | 0.0% |
| `p1_z_god` | `procrustes_loocv` | **0.0%** | 0.0% | **18.8%** | `+0.003` | 0.0% |
| `p1_s_pool` | `raw` | **0.0%** | 0.0% | **25.0%** | `+0.004` | 6.2% |
| `p1_s_pool` | `lang_centered` | **0.0%** | 0.0% | **31.2%** | `+0.008` | 0.0% |
| `p1_s_pool` | `procrustes_loocv` | **0.0%** | 0.0% | **18.8%** | `+0.004` | 6.2% |
| `p1_h_glob_only` | `raw` | **0.0%** | 0.0% | **18.8%** | `+0.003` | 0.0% |
| `p1_h_glob_only` | `lang_centered` | **0.0%** | 0.0% | **25.0%** | `+0.005` | 0.0% |
| `p1_h_glob_only` | `procrustes_loocv` | **0.0%** | 0.0% | **6.2%** | `+0.002` | 0.0% |
| `p1_holo_slots_only` | `raw` | **12.5%** | 6.2% | **6.2%** | `+0.001` | 0.0% |
| `p1_holo_slots_only` | `lang_centered` | **6.2%** | 3.1% | **31.2%** | `+0.010` | 12.5% |
| `p1_holo_slots_only` | `procrustes_loocv` | **3.1%** | 6.2% | **31.2%** | `+0.007` | 6.2% |
| `p1_holo_slots_nopos` | `raw` | **3.1%** | 3.1% | **0.0%** | `+0.000` | 0.0% |
| `p1_holo_slots_nopos` | `lang_centered` | **3.1%** | 0.0% | **12.5%** | `+0.004` | 0.0% |
| `p1_holo_slots_nopos` | `procrustes_loocv` | **0.0%** | 3.1% | **0.0%** | `+0.002` | 6.2% |
| `p1_slot_set_maxsim` | `raw` | **53.1%** | 18.8% | **25.0%** | `+0.000` | 0.0% |
| `p1_slot_set_maxsim` | `lang_centered` | **9.4%** | 0.0% | **6.2%** | `+0.003` | 0.0% |
| `p1_slot_set_maxsim_nopos` | `raw` | **21.9%** | 12.5% | **12.5%** | `+0.000` | 0.0% |
| `p1_slot_set_maxsim_nopos` | `lang_centered` | **3.1%** | 0.0% | **31.2%** | `+0.006` | 0.0% |

## Suite T5: Token-Level Agent/Patient Linear Role Probe (`T5_tok_probe`, Zero-Overlap Vocab, Ridge `lambda=10.0`)

| Layer / Feature | `in_ZH_SVO` (Acc/AUC) | `ZH_SVO->ZH_BEI` | `ZH_SVO+BEI->ZH_BA` | `EN_ACT->EN_PASS` | `ZH_ALL->EN_ALL` (raw) | `ZH_ALL->EN_ALL` (ctr) | `ZH_ALL->EN_ALL` (Procrustes) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L0` | 50.0% / 0.500 | **50.0% / 0.500** | 50.0% / 0.500 | **50.0% / 0.500** | 50.0% / 0.500 | 50.0% / 0.500 | **50.0% / 0.500** |
| `L2` | 95.1% / 0.996 | **16.4% / 0.053** | 32.3% / 0.233 | **1.0% / 0.000** | 50.5% / 0.481 | 50.5% / 0.481 | **50.0% / 0.491** |
| `L4` | 100.0% / 1.000 | **33.1% / 0.091** | 40.9% / 0.274 | **1.0% / 0.000** | 47.1% / 0.423 | 44.0% / 0.423 | **44.5% / 0.409** |
| `L6` | 97.7% / 0.998 | **32.8% / 0.198** | 43.0% / 0.359 | **1.0% / 0.000** | 45.1% / 0.434 | 45.3% / 0.435 | **46.2% / 0.463** |
| `h_sub` | 86.2% / 0.951 | **52.3% / 0.568** | 59.6% / 0.652 | **10.4% / 0.030** | 50.0% / 0.480 | 48.8% / 0.481 | **47.8% / 0.475** |
| `surface_rel_pos` | 100.0% / 1.000 | **0.0% / 0.000** | 100.0% / 1.000 | **0.0% / 0.000** | 50.0% / 0.318 | 50.0% / 0.318 | **50.0% / 0.318** |
