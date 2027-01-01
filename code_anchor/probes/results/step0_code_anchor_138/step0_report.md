# Step-0 0-CU Code-Anchor Three-Gate Falsification Report (`#138`)

- **Device**: `cpu` (`0 CU`, `HF_HUB_OFFLINE=1`)
- **Seed**: `42`
- **Protocol**: `UniversalAnchorSpec(num_slots=4, slot_dim=256, flat_dim=1024, max_beat_tokens=20)`
- **Total Wall Time**: `889.2s`

## Executive Scorecard

| Gate | Verdict | Key Headline Metric |
|---|---|---|
| **Gate 1 (Slot Snapping)** | `PARTIAL_OR_FAIL` | Real `stdlib+HollyShit` Arm 1C: Syntax `95.94%`, Scope `95.79%`, Copy `9.92%`; Dataflow Exact `33.33%` |
| **Gate 2 (Exec Grounding)** | `PARTIAL_GAIN` | `Suite-G2` Exec Pass@1: Arm 2B `60.94%` vs Arm 2A `50.62%` (`+10.31pp [+3.12, +17.81]`) |
| **Gate 3 (L3 Body-AST)** | `FALSIFIED_OR_WEAK` | `fn_01..fn_24` (24-way): Arm 3B `R@1=34.64%`, `R@3=49.61%`, `ArgOrder=74.48%`; Arm 3C 5-shot `R@1=71.35%` |

---

## Gate 1: Slot-Competitive Snapping vs Continuous-NoSnap & Whole-Beat-Snap

- **File-Disjoint Audit**: `overlap=0` (Train: `100` stdlib + `36` HollyShit files; Val: `24` stdlib + `10` HollyShit files)

### 1A. Real `stdlib` + `HollyShit` (File-Disjoint Val)
- Train funcs: `458`, Val funcs: `145`, Eval beats: `665` | Frozen Left-Brain GT Ceiling: Syntax `99.51%`, Scope `98.89%`, Exact `95.31%`

| Arm | `ast.parse` Syntax [95% CI] | Scope Valid [95% CI] | `LineCopyTrap` [95% CI] | Next-Beat Exact [95% CI] | Op Acc | Token F1 |
|---|---|---|---|---|---|---|
| `B0_CopyPrevLine` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 8.72% [6.77, 10.83] | 25.41% | 28.19% |
| `B1_RecentTypedVar` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 0.45% [0.00, 1.05] | 0.45% [0.00, 1.05] | 3.01% | 14.71% |
| `Arm_1A_Continuous_NoSnap` | 76.39% [72.93, 79.55] | 70.98% [67.22, 74.29] | 9.02% [6.92, 11.28] | 6.47% [4.81, 8.27] | 16.09% | 26.03% |
| `Arm_1B_WholeBeat_Snap` | 100.00% [100.00, 100.00] | 91.58% [89.47, 93.53] | 9.92% [7.82, 12.48] | 8.57% [6.62, 10.68] | 23.01% | 27.07% |
| `Arm_1C_Slot_Competitive_Snap` | 95.94% [94.44, 97.29] | 95.79% [94.14, 97.29] | 9.92% [7.82, 12.48] | 8.57% [6.47, 10.83] | 23.61% | 28.03% |

- **Paired Deltas**: `1C - 1A` Syntax `+19.55pp [+16.24, +23.16]`, Scope `+24.81pp [+21.50, +28.42]`, Exact `+2.11pp [+0.75, +3.61]`; `1C - 1B` Scope `+4.21pp [+1.95, +6.77]`, Exact `+0.00pp [-0.75, +0.90]`; `1C - B1` Exact `+8.12pp [+6.02, +10.38]`; `1B - 1C` CopyTrap `+0.00pp [-0.90, +0.75]`

**Multi-Step Blind Rollout (up to 4 steps):**

| Arm (Blind Rollout) | Syntax Valid | Scope Valid | `LineCopyTrap` | Rollout Exact | Token F1 |
|---|---|---|---|---|---|
| `Arm_1A_Continuous_NoSnap` | 76.14% | 69.51% | 11.17% | 4.17% | 23.25% |
| `Arm_1B_WholeBeat_Snap` | 100.00% | 86.36% | 17.80% | 5.68% | 22.13% |
| `Arm_1C_Slot_Competitive_Snap` | 97.35% | 97.35% | 17.99% | 5.68% | 23.05% |

### 1B. `Suite-G1-Dataflow` (Template-Disjoint Multi-Step)
- Train funcs: `192`, Val funcs: `60`, Eval beats: `240` | Frozen Left-Brain GT Ceiling: Syntax `100.00%`, Scope `100.00%`, Exact `100.00%`

| Arm | `ast.parse` Syntax [95% CI] | Scope Valid [95% CI] | `LineCopyTrap` [95% CI] | Next-Beat Exact [95% CI] | Op Acc | Token F1 |
|---|---|---|---|---|---|---|
| `B0_CopyPrevLine` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 0.00% [0.00, 0.00] | 8.33% | 39.06% |
| `B1_RecentTypedVar` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 0.00% [0.00, 0.00] | 5.83% [2.92, 9.17] | 24.17% | 44.89% |
| `Arm_1A_Continuous_NoSnap` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 0.00% [0.00, 0.00] | 33.33% [27.92, 39.58] | 41.67% | 82.25% |
| `Arm_1B_WholeBeat_Snap` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 0.00% [0.00, 0.00] | 33.33% [27.92, 39.58] | 41.67% | 82.25% |
| `Arm_1C_Slot_Competitive_Snap` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 0.00% [0.00, 0.00] | 33.33% [27.92, 39.58] | 41.67% | 82.25% |

- **Paired Deltas**: `1C - 1A` Syntax `+0.00pp [+0.00, +0.00]`, Scope `+0.00pp [+0.00, +0.00]`, Exact `+0.00pp [+0.00, +0.00]`; `1C - 1B` Scope `+0.00pp [+0.00, +0.00]`, Exact `+0.00pp [+0.00, +0.00]`; `1C - B1` Exact `+27.50pp [+22.08, +33.75]`; `1B - 1C` CopyTrap `+0.00pp [+0.00, +0.00]`

**Multi-Step Blind Rollout (up to 4 steps):**

| Arm (Blind Rollout) | Syntax Valid | Scope Valid | `LineCopyTrap` | Rollout Exact | Token F1 |
|---|---|---|---|---|---|
| `Arm_1A_Continuous_NoSnap` | 100.00% | 100.00% | 0.00% | 33.33% | 78.75% |
| `Arm_1B_WholeBeat_Snap` | 100.00% | 100.00% | 0.00% | 33.33% | 78.75% |
| `Arm_1C_Slot_Competitive_Snap` | 100.00% | 100.00% | 0.00% | 33.33% | 78.75% |

---

## Gate 2: Execution-State Grounding (`Sigma_t -> Sigma_{t+1}`) on `Suite-G2`

- **Anti-Cheat Audit**: `template_overlap=0` (`#076`), `val_min_lexical_overlap=1.000`, `val_mean_lexical_overlap=1.000` (`#080`), `inference_sandbox_calls=0` (100% blind rollout)
- Train pairs: `279`, Val pairs: `160` (`320` programs)

| Arm | Branch Acc [95% CI] | Strict Pair-Both-Right [95% CI] | Sandbox Exec Pass@1 [95% CI] |
|---|---|---|---|
| `Arm_2A_AST_Only` | 50.00% [45.00, 55.62] | 0.00% [0.00, 0.00] | 50.62% [45.94, 56.25] |
| `Arm_2B_ExecState_Grounding` | 59.38% [54.37, 65.00] | 50.62% [43.12, 58.75] | 60.94% [56.25, 66.25] |

- **Paired Delta (`2B - 2A`)**: Branch `+9.38pp [+1.88, +17.19]`, Pair-Both `+50.62pp [+43.12, +58.75]`, **Exec Pass@1 `+10.31pp [+3.12, +17.81]`**
- **Verdict**: `PARTIAL_GAIN` (`gain >= +15pp`: `False`, `95% CI non-overlapping`: `False`)

---

## Gate 3: L3 Private-Function Body-AST Hot-Mount (`fn_01..fn_24`)

- **Anonymization & Disjointness Audit**: `n_train=76`, `n_heldout=24` (`7` real `stdlib` + `17` compositional; `24/24` asymmetric), `io_overlap=0`, `all_audits_passed=True`, chance `R@1=4.17%`

| Arm | 24-way `R@1` [95% CI] | `R@3` | `R@5` | `MRR` | `ArgOrder` [95% CI] | Joint 48-way `R@1` | Real `stdlib` `R@1` | Compositional `R@1` |
|---|---|---|---|---|---|---|---|---|
| `Arm_3A_Name_Only_123` | 9.24% [7.29, 11.46] | 16.41% | 25.26% | 0.2010 | 52.99% [49.48, 57.03] | 7.03% | 13.39% | 7.54% |
| `Arm_3B_ZeroShot_BodyAST` | 34.64% [31.25, 38.02] | 49.61% | 62.63% | 0.4731 | 74.48% [71.48, 77.34] | 33.33% | 23.66% | 39.15% |
| `Arm_3C_5Shot_From_3B` | 71.35% [67.84, 74.87] | 91.54% | 95.70% | 0.8210 | 91.80% [89.71, 93.75] | 68.36% | 66.96% | 73.16% |
| `Arm_3C_5Shot_From_Rand` | 71.09% [67.58, 74.61] | 91.15% | 95.70% | 0.8193 | 91.80% [89.71, 93.75] | 68.10% | 66.52% | 72.98% |

- **Paired Deltas**: `3B - 3A` `R@1`: `+25.39pp [+21.48, +28.91]`, `ArgOrder`: `+21.48pp [+16.15, +26.56]`; `3C(from 3B) - 3B` `R@1`: `+36.72pp [+32.42, +41.02]`; `3C(from 3B) - 3C(from rand)` `R@1`: `+0.26pp [+0.00, +0.65]`
- **Verdict**: `FALSIFIED_OR_WEAK`
