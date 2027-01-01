# Anti-Cheat Controls Audit Report (`#147`): Enumerative Search, Keyword Rules & Blind `IND_01..IND_20`

- **Device**: `cpu` | **Seed**: `42` | **Wall Time**: `752.69s` (`0 CU`, `HF_HUB_OFFLINE=1`)
- **Train Time**: `intent_encoder=317.86s`, `right_brain=212.53s` | `heldout_repo_5shot_r1=93.75%`
- **Boundary Invariant**: `0` edits & `0` reverse imports in `model/` or `training/`; `0` calls to `grade_inputs` during search/synthesis.

## 1. `#145` Reproduction Parity Check (`Bench-Step3-DualModality`, `N = 64`)

| Arm | `#145` Ref | `#147` Repro | Delta |
| :--- | :---: | :---: | :---: |
| `Arm_B_IO_Only_RepairR3` | 12.50% | 12.50% | +0.00pp |
| `Arm_C_NL_Only_Blind_ZH` | 17.19% | 17.19% | +0.00pp |
| `Arm_C_NL_Only_Blind_EN` | 9.38% | 9.38% | +0.00pp |
| `Arm_D_NL_Plus_IO_RepairR3_ZH` | 31.25% | 31.25% | +0.00pp |
| `Arm_D_NL_Plus_IO_RepairR3_EN` | 25.00% | 25.00% | +0.00pp |

## 2. `Independent-Blind-20` (`IND_01..IND_20`) Overlap & Expressibility Audit

- **Tasks**: `20` vs `309` Train tasks
- **Flat 4-Slot L0 Expressible**: `10/20` (non-flat chained/nested: `['IND_04', 'IND_05', 'IND_08', 'IND_09', 'IND_10', 'IND_11', 'IND_12', 'IND_13', 'IND_14', 'IND_18']`)
- **L0 `ast_template_hash` Overlap**: `2` (['IND_15', 'IND_16'])
- **Generic Python AST-Skeleton Overlap**: `2` (['IND_15', 'IND_16'])
- **Prompt I/O Fingerprint Overlap**: `0` | Prompt Input Pair Overlap: `3` | Grade Input Pair Overlap: `4`

## 3. Side-by-Side Scorecards

### `Bench-Step3-DualModality-64` (`N = 64`)

| Arm | Syntax Valid | Prompt Pass | **Unseen `8/8` Pass@1** | Mean Evals |
| :--- | :---: | :---: | :---: | :---: |
| `B_EnumSearch_TypedCanonical@4` | 100.0% | 35.9% | **20.31% [10.94%, 31.25%]** | 3.12 |
| `B_EnumSearch_TypedCanonical@8` | 100.0% | 50.0% | **32.81% [21.88%, 43.75%]** | 5.20 |
| `B_EnumSearch_TypedCanonical@12` | 100.0% | 59.4% | **43.75% [32.81%, 56.25%]** | 6.83 |
| `B_EnumSearch_TypedCanonical@16` | 100.0% | 67.2% | **46.88% [34.38%, 59.38%]** | 8.14 |
| `B_EnumSearch_TypedCanonical@32` | 100.0% | 73.4% | **51.56% [39.06%, 64.06%]** | 12.00 |
| `B_EnumSearch_TypedCanonical@64` | 100.0% | 84.4% | **57.81% [45.31%, 70.31%]** | 17.28 |
| `B_EnumSearch_TypedCanonical@128` | 100.0% | 89.1% | **62.50% [51.56%, 75.00%]** | 22.22 |
| `B_EnumSearch_RandomLegal@12` | 100.0% | 51.6% | **35.94% [25.00%, 48.44%]** | 8.05 |
| `B_EnumSearch_RandomLegal@16` | 100.0% | 54.7% | **39.06% [28.12%, 51.56%]** | 9.73 |
| `B_EnumSearch_RandomLegal@64` | 100.0% | 73.4% | **51.56% [39.06%, 64.06%]** | 22.80 |
| `B_EnumSearch_RandomLegal@128` | 100.0% | 92.2% | **62.50% [50.00%, 73.44%]** | 29.28 |
| `B_KeywordRule_Blind_ZH` | 100.0% | 62.5% | **60.94% [48.44%, 71.88%]** | 0.00 |
| `B_KeywordRule_Blind_EN` | 100.0% | 57.8% | **56.25% [43.75%, 67.19%]** | 0.00 |
| `B_KeywordRule_PromptFilter_ZH` | 100.0% | 70.3% | **68.75% [57.81%, 79.69%]** | 1.72 |
| `B_KeywordRule_PromptFilter_EN` | 100.0% | 65.6% | **62.50% [50.00%, 73.44%]** | 1.84 |
| `Arm_B_IO_Only_RepairR3` | 100.0% | 29.7% | **12.50% [4.69%, 21.88%]** | 15.06 |
| `Arm_C_NL_Only_Blind_ZH` | 100.0% | 25.0% | **17.19% [7.81%, 26.56%]** | 0.00 |
| `Arm_C_NL_Only_Blind_EN` | 100.0% | 14.1% | **9.38% [3.12%, 17.19%]** | 0.00 |
| `Arm_D_NL_Plus_IO_RepairR3_ZH` | 100.0% | 43.8% | **31.25% [20.31%, 42.19%]** | 11.77 |
| `Arm_D_NL_Plus_IO_RepairR3_EN` | 100.0% | 35.9% | **25.00% [15.62%, 35.94%]** | 12.70 |

- **Crossover `B*` (`TypedCanonical` >= `Arm_D`)**: `ZH (31.25% @ 11.77 evals) -> B*=8` | `EN (25.00% @ 12.70 evals) -> B*=8`
- **`Arm_D_ZH - Enum@12`**: `-12.50pp [-26.56pp, +1.56pp]` | **`Arm_D_ZH - Enum@16`**: `-15.62pp [-29.69pp, +0.00pp]` | **`Arm_D_ZH - Rand@16`**: `-7.81pp [-21.88pp, +6.25pp]`
- **`Arm_D_EN - Enum@12`**: `-18.75pp [-32.81pp, -4.69pp]` | **`Arm_D_EN - Enum@16`**: `-21.88pp [-35.94pp, -7.81pp]` | **`Arm_D_EN - Rand@16`**: `-14.06pp [-28.12pp, +0.00pp]`
- **`Arm_D_ZH - KeywordRule_Blind_ZH`**: `-29.69pp [-42.19pp, -17.19pp]` | **`Arm_D_ZH - KeywordRule_PF_ZH`**: `-37.50pp [-50.00pp, -25.00pp]`
- **`Arm_D_EN - KeywordRule_Blind_EN`**: `-31.25pp [-46.88pp, -14.06pp]` | **`Arm_D_EN - KeywordRule_PF_EN`**: `-37.50pp [-53.12pp, -20.31pp]`
- **`Arm_C_ZH - KeywordRule_Blind_ZH`**: `-43.75pp [-56.25pp, -31.25pp]` | **`Arm_C_EN - KeywordRule_Blind_EN`**: `-46.88pp [-60.94pp, -31.25pp]`
- **`Arm_D_ZH - Arm_B`**: `+18.75pp [+7.81pp, +31.25pp]` | **`Arm_D_EN - Arm_B`**: `+12.50pp [+1.56pp, +25.00pp]`

### `Bench-Step3-L1Only-48` (`N = 48`)

| Arm | Syntax Valid | Prompt Pass | **Unseen `8/8` Pass@1** | Mean Evals |
| :--- | :---: | :---: | :---: | :---: |
| `B_EnumSearch_TypedCanonical@4` | 100.0% | 45.8% | **25.00% [14.58%, 37.50%]** | 3.12 |
| `B_EnumSearch_TypedCanonical@8` | 100.0% | 62.5% | **39.58% [25.00%, 54.17%]** | 4.92 |
| `B_EnumSearch_TypedCanonical@12` | 100.0% | 72.9% | **52.08% [37.50%, 66.67%]** | 6.21 |
| `B_EnumSearch_TypedCanonical@16` | 100.0% | 81.2% | **54.17% [39.58%, 68.75%]** | 7.19 |
| `B_EnumSearch_TypedCanonical@32` | 100.0% | 87.5% | **58.33% [45.83%, 70.83%]** | 9.42 |
| `B_EnumSearch_TypedCanonical@64` | 100.0% | 95.8% | **60.42% [47.92%, 75.00%]** | 11.81 |
| `B_EnumSearch_TypedCanonical@128` | 100.0% | 95.8% | **60.42% [47.92%, 75.00%]** | 14.48 |
| `B_EnumSearch_RandomLegal@12` | 100.0% | 66.7% | **45.83% [31.25%, 60.42%]** | 7.54 |
| `B_EnumSearch_RandomLegal@16` | 100.0% | 70.8% | **50.00% [35.42%, 64.58%]** | 8.79 |
| `B_EnumSearch_RandomLegal@64` | 100.0% | 89.6% | **62.50% [47.92%, 75.00%]** | 16.27 |
| `B_EnumSearch_RandomLegal@128` | 100.0% | 100.0% | **64.58% [50.00%, 77.08%]** | 19.92 |
| `B_KeywordRule_Blind_ZH` | 100.0% | 83.3% | **81.25% [68.75%, 91.67%]** | 0.00 |
| `B_KeywordRule_Blind_EN` | 100.0% | 77.1% | **75.00% [62.50%, 87.50%]** | 0.00 |
| `B_KeywordRule_PromptFilter_ZH` | 100.0% | 93.8% | **91.67% [83.33%, 97.92%]** | 1.27 |
| `B_KeywordRule_PromptFilter_EN` | 100.0% | 87.5% | **83.33% [72.92%, 93.75%]** | 1.54 |
| `Arm_B_IO_Only_RepairR3` | 100.0% | 37.5% | **14.58% [6.25%, 25.00%]** | 14.83 |
| `Arm_C_NL_Only_Blind_ZH` | 100.0% | 33.3% | **22.92% [10.42%, 35.42%]** | 0.00 |
| `Arm_C_NL_Only_Blind_EN` | 100.0% | 18.8% | **12.50% [4.17%, 22.92%]** | 0.00 |
| `Arm_D_NL_Plus_IO_RepairR3_ZH` | 100.0% | 58.3% | **41.67% [29.17%, 56.25%]** | 10.35 |
| `Arm_D_NL_Plus_IO_RepairR3_EN` | 100.0% | 43.8% | **29.17% [16.67%, 41.67%]** | 11.69 |

- **Crossover `B*` (`TypedCanonical` >= `Arm_D`)**: `ZH (41.67% @ 10.35 evals) -> B*=12` | `EN (29.17% @ 11.69 evals) -> B*=8`
- **`Arm_D_ZH - Enum@12`**: `-10.42pp [-27.08pp, +8.33pp]` | **`Arm_D_ZH - Enum@16`**: `-12.50pp [-29.17pp, +6.25pp]` | **`Arm_D_ZH - Rand@16`**: `-8.33pp [-25.00pp, +10.42pp]`
- **`Arm_D_EN - Enum@12`**: `-22.92pp [-39.58pp, -6.25pp]` | **`Arm_D_EN - Enum@16`**: `-25.00pp [-41.67pp, -8.33pp]` | **`Arm_D_EN - Rand@16`**: `-20.83pp [-37.50pp, -2.08pp]`
- **`Arm_D_ZH - KeywordRule_Blind_ZH`**: `-39.58pp [-56.25pp, -22.92pp]` | **`Arm_D_ZH - KeywordRule_PF_ZH`**: `-50.00pp [-64.58pp, -35.42pp]`
- **`Arm_D_EN - KeywordRule_Blind_EN`**: `-45.83pp [-64.58pp, -25.00pp]` | **`Arm_D_EN - KeywordRule_PF_EN`**: `-54.17pp [-70.83pp, -35.42pp]`
- **`Arm_C_ZH - KeywordRule_Blind_ZH`**: `-58.33pp [-72.92pp, -43.75pp]` | **`Arm_C_EN - KeywordRule_Blind_EN`**: `-62.50pp [-79.17pp, -43.75pp]`
- **`Arm_D_ZH - Arm_B`**: `+27.08pp [+12.50pp, +41.67pp]` | **`Arm_D_EN - Arm_B`**: `+14.58pp [+0.00pp, +29.17pp]`

### `Independent-Blind-20` (`N = 20`)

| Arm | Syntax Valid | Prompt Pass | **Unseen `8/8` Pass@1** | Mean Evals |
| :--- | :---: | :---: | :---: | :---: |
| `B_EnumSearch_TypedCanonical@4` | 100.0% | 20.0% | **5.00% [0.00%, 15.00%]** | 3.65 |
| `B_EnumSearch_TypedCanonical@8` | 100.0% | 30.0% | **10.00% [0.00%, 25.00%]** | 6.75 |
| `B_EnumSearch_TypedCanonical@12` | 100.0% | 45.0% | **15.00% [0.00%, 30.00%]** | 9.25 |
| `B_EnumSearch_TypedCanonical@16` | 100.0% | 60.0% | **30.00% [10.00%, 50.00%]** | 10.90 |
| `B_EnumSearch_TypedCanonical@32` | 100.0% | 60.0% | **30.00% [10.00%, 50.00%]** | 16.50 |
| `B_EnumSearch_TypedCanonical@64` | 100.0% | 70.0% | **40.00% [20.00%, 60.00%]** | 23.15 |
| `B_EnumSearch_TypedCanonical@128` | 100.0% | 70.0% | **40.00% [20.00%, 60.00%]** | 29.55 |
| `B_EnumSearch_RandomLegal@12` | 100.0% | 40.0% | **20.00% [5.00%, 40.00%]** | 9.70 |
| `B_EnumSearch_RandomLegal@16` | 100.0% | 50.0% | **30.00% [10.00%, 50.00%]** | 11.85 |
| `B_EnumSearch_RandomLegal@64` | 100.0% | 65.0% | **35.00% [15.00%, 55.00%]** | 24.80 |
| `B_EnumSearch_RandomLegal@128` | 100.0% | 65.0% | **35.00% [15.00%, 55.00%]** | 34.40 |
| `B_KeywordRule_Blind_ZH` | 100.0% | 35.0% | **25.00% [10.00%, 45.00%]** | 0.00 |
| `B_KeywordRule_Blind_EN` | 100.0% | 25.0% | **20.00% [5.00%, 40.00%]** | 0.00 |
| `B_KeywordRule_PromptFilter_ZH` | 100.0% | 35.0% | **25.00% [10.00%, 45.00%]** | 2.75 |
| `B_KeywordRule_PromptFilter_EN` | 100.0% | 35.0% | **20.00% [5.00%, 40.00%]** | 2.90 |
| `Arm_B_IO_Only_RepairR3` | 100.0% | 20.0% | **0.00% [0.00%, 0.00%]** | 15.15 |
| `Arm_C_NL_Only_Blind_ZH` | 100.0% | 0.0% | **0.00% [0.00%, 0.00%]** | 0.00 |
| `Arm_C_NL_Only_Blind_EN` | 100.0% | 10.0% | **5.00% [0.00%, 15.00%]** | 0.00 |
| `Arm_D_NL_Plus_IO_RepairR3_ZH` | 100.0% | 5.0% | **5.00% [0.00%, 15.00%]** | 15.45 |
| `Arm_D_NL_Plus_IO_RepairR3_EN` | 100.0% | 20.0% | **5.00% [0.00%, 15.00%]** | 13.90 |

- **Crossover `B*` (`TypedCanonical` >= `Arm_D`)**: `ZH (5.00% @ 15.45 evals) -> B*=4` | `EN (5.00% @ 13.90 evals) -> B*=4`
- **`Arm_D_ZH - Enum@12`**: `-10.00pp [-25.00pp, +0.00pp]` | **`Arm_D_ZH - Enum@16`**: `-25.00pp [-45.00pp, -5.00pp]` | **`Arm_D_ZH - Rand@16`**: `-25.00pp [-50.00pp, +0.00pp]`
- **`Arm_D_EN - Enum@12`**: `-10.00pp [-25.00pp, +0.00pp]` | **`Arm_D_EN - Enum@16`**: `-25.00pp [-45.00pp, -5.00pp]` | **`Arm_D_EN - Rand@16`**: `-25.00pp [-50.00pp, +0.00pp]`
- **`Arm_D_ZH - KeywordRule_Blind_ZH`**: `-20.00pp [-40.00pp, -5.00pp]` | **`Arm_D_ZH - KeywordRule_PF_ZH`**: `-20.00pp [-40.00pp, -5.00pp]`
- **`Arm_D_EN - KeywordRule_Blind_EN`**: `-15.00pp [-35.00pp, +0.00pp]` | **`Arm_D_EN - KeywordRule_PF_EN`**: `-15.00pp [-35.00pp, +0.00pp]`
- **`Arm_C_ZH - KeywordRule_Blind_ZH`**: `-25.00pp [-45.00pp, -10.00pp]` | **`Arm_C_EN - KeywordRule_Blind_EN`**: `-15.00pp [-35.00pp, +0.00pp]`
- **`Arm_D_ZH - Arm_B`**: `+5.00pp [+0.00pp, +15.00pp]` | **`Arm_D_EN - Arm_B`**: `+5.00pp [+0.00pp, +15.00pp]`

## 4. Per-Family Breakdown (`Unseen 8/8 Exec Pass@1`)

### `Bench-Step3-DualModality-64`

| Arm | `ambig_numeric_branch` | `anon_l3_composition` | `list_loop_and_dict` | `multi_edit_string` |
| :--- | :---: | :---: | :---: | :---: |
| `B_EnumSearch_TypedCanonical@12` | 0.0% | 18.8% | 87.5% | 68.8% |
| `B_EnumSearch_TypedCanonical@16` | 0.0% | 25.0% | 87.5% | 75.0% |
| `B_EnumSearch_TypedCanonical@64` | 0.0% | 50.0% | 87.5% | 93.8% |
| `B_EnumSearch_TypedCanonical@128` | 0.0% | 68.8% | 87.5% | 93.8% |
| `B_KeywordRule_Blind_ZH` | 68.8% | 0.0% | 93.8% | 81.2% |
| `B_KeywordRule_Blind_EN` | 62.5% | 0.0% | 81.2% | 81.2% |
| `B_KeywordRule_PromptFilter_ZH` | 81.2% | 0.0% | 93.8% | 100.0% |
| `B_KeywordRule_PromptFilter_EN` | 75.0% | 0.0% | 87.5% | 87.5% |
| `Arm_B_IO_Only_RepairR3` | 0.0% | 6.2% | 37.5% | 6.2% |
| `Arm_C_NL_Only_Blind_ZH` | 18.8% | 0.0% | 18.8% | 31.2% |
| `Arm_C_NL_Only_Blind_EN` | 18.8% | 0.0% | 12.5% | 6.2% |
| `Arm_D_NL_Plus_IO_RepairR3_ZH` | 31.2% | 0.0% | 50.0% | 43.8% |
| `Arm_D_NL_Plus_IO_RepairR3_EN` | 25.0% | 12.5% | 43.8% | 18.8% |

### `Independent-Blind-20`

| Arm | `ambig_numeric_branch` | `list_loop_and_dict` | `multi_edit_string` |
| :--- | :---: | :---: | :---: |
| `B_EnumSearch_TypedCanonical@12` | 0.0% | 50.0% | 0.0% |
| `B_EnumSearch_TypedCanonical@16` | 0.0% | 100.0% | 0.0% |
| `B_EnumSearch_TypedCanonical@64` | 0.0% | 100.0% | 28.6% |
| `B_EnumSearch_TypedCanonical@128` | 0.0% | 100.0% | 28.6% |
| `B_KeywordRule_Blind_ZH` | 14.3% | 66.7% | 0.0% |
| `B_KeywordRule_Blind_EN` | 0.0% | 66.7% | 0.0% |
| `B_KeywordRule_PromptFilter_ZH` | 14.3% | 66.7% | 0.0% |
| `B_KeywordRule_PromptFilter_EN` | 0.0% | 66.7% | 0.0% |
| `Arm_B_IO_Only_RepairR3` | 0.0% | 0.0% | 0.0% |
| `Arm_C_NL_Only_Blind_ZH` | 0.0% | 0.0% | 0.0% |
| `Arm_C_NL_Only_Blind_EN` | 0.0% | 16.7% | 0.0% |
| `Arm_D_NL_Plus_IO_RepairR3_ZH` | 0.0% | 16.7% | 0.0% |
| `Arm_D_NL_Plus_IO_RepairR3_EN` | 0.0% | 16.7% | 0.0% |

## 5. Verbatim `IND_01..IND_20` Results (Zero-Shot Blind Evaluation)

### `IND_01` (`ambig_numeric_branch`, `param_types=['int', 'int']`, `flat_4slot=True`)
- **ZH**: 备货缺口按目标库存 y 减去现有数量 x 再乘以 2 计算；如果手里货已经够用或超出目标，缺口直接记为 0，不能出负数。
- **EN**: Compute how many spare units to pack as double the gap between target stock y and on-hand count x. Should stock already meet or exceed the target, report 0 rather than a negative shortfall.
- **Prompt I/O**: `(3, 7) -> 8; (5, 11) -> 12; (2, 5) -> 6`
- **GT Source**: `t0 = y - x ; t0 = t0 * 2 ; t0 = max(t0, 0) ; return t0`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=16)` | `Arm_D_EN=0/8 (e=16)` | `Arm_B=0/8 (e=16)` | `KW_PF_ZH=2/8 (e=4)` | `KW_PF_EN=0/8 (e=4)` | `Enum@16=0/8 (e=16)`
  - `Arm_D_ZH`: `t0 = x * 2 ; t1 = t0 + y ; return max(t1, 0)`
  - `Arm_D_EN`: `t0 = x + y ; return min(t0, 8)`
  - `KW_PF_ZH`: `if x > 2: ; return x - y ; return x + y`
  - `Enum@16`:  `t0 = x + y ; return t0 - 1`

### `IND_02` (`ambig_numeric_branch`, `param_types=['int', 'int']`, `flat_4slot=True`)
- **ZH**: 总配额由基础额度 x、附加额度 y 以及固定的 4 个缓冲单位相加得出，但单次最多只能批到 64，超过部分会被截断。
- **EN**: Combine base allowance x, bonus quota y, and a flat overhead of 4 units. The allocated total is capped strictly at 64, discarding anything above that ceiling.
- **Prompt I/O**: `(10, 12) -> 26; (5, 8) -> 17; (20, 15) -> 39`
- **GT Source**: `t0 = x + y ; t0 = t0 + 4 ; t0 = min(t0, 64) ; return t0`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=13)` | `Arm_D_EN=3/8 (e=13)` | `Arm_B=3/8 (e=16)` | `KW_PF_ZH=4/8 (e=4)` | `KW_PF_EN=4/8 (e=4)` | `Enum@16=3/8 (e=11)`
  - `Arm_D_ZH`: `t0 = x + y ; return min(t0, 4)`
  - `Arm_D_EN`: `t0 = x + y ; if x >= 6: ; return t0 + 4 ; return t0`
  - `KW_PF_ZH`: `t0 = x + y ; return min(t0, 64)`
  - `Enum@16`:  `t0 = x + y ; return t0 + 4`

### `IND_03` (`ambig_numeric_branch`, `param_types=['int', 'int']`, `flat_4slot=True`)
- **ZH**: 先把两笔数值 x 和 y 合计起来；一旦第一笔 x 严格大于 10，就从总和里扣掉 5 作为抵扣（刚好等于 10 不扣）。
- **EN**: Start from the sum of x and y, then deduct 5 whenever x rises strictly above 10; an x of exactly 10 qualifies for no deduction.
- **Prompt I/O**: `(4, 7) -> 11; (8, 3) -> 11; (6, 9) -> 15`
- **GT Source**: `t0 = x + y ; if x > 10: ; t0 = t0 - 5 ; return t0`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=2/8 (e=14)` | `Arm_D_EN=2/8 (e=4)` | `Arm_B=3/8 (e=15)` | `KW_PF_ZH=3/8 (e=1)` | `KW_PF_EN=3/8 (e=4)` | `Enum@16=3/8 (e=1)`
  - `Arm_D_ZH`: `if y < x: ; return x - y ; return x + y`
  - `Arm_D_EN`: `t0 = x + y ; if x >= 10: ; return t0 + 4 ; return t0`
  - `KW_PF_ZH`: `if x > 10: ; return x - y ; return x + y`
  - `Enum@16`:  `t0 = x + y ; return t0`

### `IND_04` (`ambig_numeric_branch`, `param_types=['int', 'int']`, `flat_4slot=False`)
- **ZH**: 算一下 x 和 y 之间相差多少（不管谁大谁小，取绝对值），不过差值最多只算到 16，再大也按 16 算。
- **EN**: Measure the unsigned distance between x and y regardless of order, truncating any gap wider than 16 down to 16.
- **Prompt I/O**: `(10, 4) -> 6; (8, 3) -> 5; (15, 9) -> 6`
- **GT Source**: `t0 = abs(x - y) ; t0 = min(t0, 16) ; return t0`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=15)` | `Arm_D_EN=4/8 (e=12)` | `Arm_B=2/8 (e=16)` | `KW_PF_ZH=8/8 (e=1)` | `KW_PF_EN=2/8 (e=1)` | `Enum@16=2/8 (e=2)`
  - `Arm_D_ZH`: `t0 = x(y) ; t1 = abs(2) ; return min(t1, 8)`
  - `Arm_D_EN`: `t0 = x - y ; return min(t0, 16)`
  - `KW_PF_ZH`: `t0 = x - y ; t1 = abs(t0) ; return min(t1, 16)`
  - `Enum@16`:  `t0 = x - y ; return t0`

### `IND_05` (`ambig_numeric_branch`, `param_types=['int', 'int']`, `flat_4slot=False`)
- **ZH**: 先对 x 做整除除以 2（向下取整）；如果 x 本身是奇数，就在结果里额外加上 y，偶数则保持不变。
- **EN**: Floor-divide x by 2. When x happens to be odd, add y to that quotient; even values of x are left untouched.
- **Prompt I/O**: `(8, 5) -> 4; (12, 3) -> 6; (6, 9) -> 3`
- **GT Source**: `t0 = x // 2 ; if x % 2 != 0: ; t0 = t0 + y ; return t0`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=16)` | `Arm_D_EN=2/8 (e=15)` | `Arm_B=0/8 (e=16)` | `KW_PF_ZH=0/8 (e=4)` | `KW_PF_EN=0/8 (e=4)` | `Enum@16=0/8 (e=16)`
  - `Arm_D_ZH`: `t0 = y // y ; return t0 + 2`
  - `Arm_D_EN`: `t0 = x // y ; return t0 + 2`
  - `KW_PF_ZH`: `t0 = x % 2 ; if t0 == 0: ; t1 = x // 2 ; return t1 + y ; return x + y`
  - `Enum@16`:  `t0 = x + y ; return t0`

### `IND_06` (`ambig_numeric_branch`, `param_types=['int', 'int']`, `flat_4slot=True`)
- **ZH**: 把 x 翻倍后再叠加 y，最后结果必须落在 0 到 100 的闭区间里：低于 0 一律抬到 0，高于 100 一律压到 100。
- **EN**: Double x and add y, then clamp the outcome to the closed interval [0, 100] so anything below 0 becomes 0 and anything above 100 becomes 100.
- **Prompt I/O**: `(10, 5) -> 25; (25, 10) -> 60; (15, 20) -> 50`
- **GT Source**: `t0 = x * 2 ; t0 = t0 + y ; t0 = max(t0, 0) ; t0 = min(t0, 100) ; return t0`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=16)` | `Arm_D_EN=1/8 (e=15)` | `Arm_B=5/8 (e=4)` | `KW_PF_ZH=1/8 (e=2)` | `KW_PF_EN=1/8 (e=2)` | `Enum@16=3/8 (e=6)`
  - `Arm_D_ZH`: `t0 = x(x) ; t1 = t0 * y ; return max(t1, 0)`
  - `Arm_D_EN`: `t0 = x + y ; return min(t0, y)`
  - `KW_PF_ZH`: `t0 = x - y ; return t0`
  - `Enum@16`:  `t0 = x + y ; return t0 + x`

### `IND_07` (`ambig_numeric_branch`, `param_types=['int', 'int']`, `flat_4slot=True`)
- **ZH**: 通常用 x 整除 y（向下取整）来分批；但如果每批大小 y 不是正数（0 或负数），就不拆分，直接把 x 原样返回。
- **EN**: Split x into batches using floor division by y, except when batch size y is zero or negative—in that case skip splitting and hand back x as is.
- **Prompt I/O**: `(12, 3) -> 4; (20, 4) -> 5; (15, 5) -> 3`
- **GT Source**: `if y <= 0: ; return x ; t0 = x // y ; return t0`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=16)` | `Arm_D_EN=1/8 (e=16)` | `Arm_B=0/8 (e=16)` | `KW_PF_ZH=4/8 (e=1)` | `KW_PF_EN=0/8 (e=3)` | `Enum@16=3/8 (e=4)`
  - `Arm_D_ZH`: `t0 = sorted(x) ; t1 = t0 // y ; t2 = sum(t1) ; if t2 < 1: ; return t1 + t2 ; return x - y`
  - `Arm_D_EN`: `if x > y: ; t0 = x - y ; return t0 * 2 ; return 0`
  - `KW_PF_ZH`: `if y > 0: ; return x // y ; return 0`
  - `Enum@16`:  `t0 = x // y ; return t0`

### `IND_08` (`multi_edit_string`, `param_types=['str', 'str']`, `flat_4slot=False`)
- **ZH**: 把路径标题 x 去掉首尾空白、全部转成小写，并把里面的空格都换成短横线，再拼接在目录前缀 y 和斜杠 '/' 的后面。
- **EN**: Trim surrounding whitespace from title x, fold it to lowercase, swap every space for a hyphen, and attach it after prefix y followed by '/'.
- **Prompt I/O**: `('  Hello World  ', 'docs') -> 'docs/hello-world'; ('API Guide', 'v2') -> 'v2/api-guide'`
- **GT Source**: `t0 = x.strip().lower() ; t0 = t0.replace(' ', '-') ; t0 = y + '/' + t0 ; return t0`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=16)` | `Arm_D_EN=0/8 (e=16)` | `Arm_B=0/8 (e=16)` | `KW_PF_ZH=0/8 (e=4)` | `KW_PF_EN=0/8 (e=4)` | `Enum@16=0/8 (e=16)`
  - `Arm_D_ZH`: `t0 = x.strip() ; t1 = t0.lower() ; return y + t1`
  - `Arm_D_EN`: `t0 = x.strip() ; t1 = t0.lower() ; t2 = t1.replace('_', '-') ; return t2`
  - `KW_PF_ZH`: `t0 = x.strip() ; t1 = t0.lower() ; t2 = t1.replace(' ', '-') ; return t2`
  - `Enum@16`:  `t0 = x.strip() ; return t0.lower()`

### `IND_09` (`multi_edit_string`, `param_types=['str', 'int']`, `flat_4slot=False`)
- **ZH**: 清理编号 x 时，先剥离前后空白并删掉所有短横线，再统一改为大写，最后只截取开头的 y 个字符。
- **EN**: Clean up identifier x by removing outer whitespace and every hyphen, uppercasing the remainder, and keeping only the first y characters.
- **Prompt I/O**: `(' ab-cd-ef ', 4) -> 'ABCD'; ('x-yz-12', 3) -> 'XYZ'`
- **GT Source**: `t0 = x.strip().replace('-', '') ; t0 = t0.upper() ; return t0[:y]`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=16)` | `Arm_D_EN=0/8 (e=14)` | `Arm_B=3/8 (e=16)` | `KW_PF_ZH=1/8 (e=4)` | `KW_PF_EN=3/8 (e=3)` | `Enum@16=2/8 (e=16)`
  - `Arm_D_ZH`: `t0 = x.strip() ; t1 = t0.lower() ; t2 = t1.replace(y, '-') ; return t2`
  - `Arm_D_EN`: `t0 = x.replace(y, '') ; return max(t0, y)`
  - `KW_PF_ZH`: `t0 = x.strip() ; t1 = t0.upper() ; t2 = t1.replace(' ', '-') ; return t2`
  - `Enum@16`:  `t0 = x.strip() ; t1 = t0[:y] ; return t1.lower()`

### `IND_10` (`multi_edit_string`, `param_types=['str', 'str']`, `flat_4slot=False`)
- **ZH**: 忽略大小写来查词：先把 x 转成小写并删掉其中所有空格，把 y 去掉首尾空白并转成小写，再看后者是不是前者的子串（返回布尔值）。
- **EN**: Perform a loose containment check: lowercase x with all spaces stripped out, lowercase y with outer whitespace trimmed, and report True if the cleaned y appears inside the cleaned x.
- **Prompt I/O**: `('Hello World', ' lowor ') -> True; ('Py Test', 'XYZ') -> False`
- **GT Source**: `t0 = x.lower().replace(' ', '') ; t1 = y.strip().lower() ; return t1 in t0`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=16)` | `Arm_D_EN=0/8 (e=15)` | `Arm_B=0/8 (e=16)` | `KW_PF_ZH=0/8 (e=4)` | `KW_PF_EN=4/8 (e=3)` | `Enum@16=4/8 (e=8)`
  - `Arm_D_ZH`: `t0 = x.lower() ; t1 = t0.replace(' ', '-') ; return t1.lower()`
  - `Arm_D_EN`: `t0 = x.strip() ; t1 = t0.lower() ; if t1.endswith(y): ; return t1.upper() ; return t1`
  - `KW_PF_ZH`: `t0 = x.strip() ; t1 = t0.lower() ; if y in t1: ; t2 = t1.replace(' ', '_') ; return t2 ; return t1`
  - `Enum@16`:  `t0 = x.lower() ; return y in t0`

### `IND_11` (`multi_edit_string`, `param_types=['str', 'str']`, `flat_4slot=False`)
- **ZH**: 把标签前缀 y 变成大写，后面接一个冒号 ':'；正文 x 则去掉前后空白、把逗号换成冒号，并且清除里面所有空格，最后拼成一体。
- **EN**: Uppercase label y and follow it with a colon ':'. For body text x, strip outer whitespace, turn every comma into a colon, delete all spaces, and append it to that prefix.
- **Prompt I/O**: `('a, b, c ', 'tag') -> 'TAG:a:b:c'; ('1, 2', 'id') -> 'ID:1:2'`
- **GT Source**: `t0 = x.strip().replace(',', ':') ; t0 = t0.replace(' ', '') ; return y.upper() + ':' + t0`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=16)` | `Arm_D_EN=0/8 (e=16)` | `Arm_B=0/8 (e=16)` | `KW_PF_ZH=0/8 (e=4)` | `KW_PF_EN=0/8 (e=4)` | `Enum@16=0/8 (e=16)`
  - `Arm_D_ZH`: `t0 = x.strip(y) ; t1 = t0.upper() ; t2 = t1(y) ; return t0 + t1`
  - `Arm_D_EN`: `t0 = x.strip(y) ; t1 = t0.lower() ; return t1 + '_'`
  - `KW_PF_ZH`: `t0 = x.strip() ; t1 = t0.upper() ; t2 = t1.replace(' ', ',') ; return t2`
  - `Enum@16`:  `t0 = x.strip() ; return t0.lower()`

### `IND_12` (`multi_edit_string`, `param_types=['str', 'int']`, `flat_4slot=False`)
- **ZH**: 先剔除 x 两端的多余空白，再跳过开头的 y 个字符留下后缀，最后把后缀里的句点 '.' 替换成下划线 '_' 并转为小写。
- **EN**: Strip outer whitespace from x first, drop the leading y characters, then lowercase the remaining suffix while converting every period '.' into an underscore '_'.
- **Prompt I/O**: `('  PRE.File.TXT', 4) -> 'file_txt'; ('v1.Data.CSV  ', 3) -> 'data_csv'`
- **GT Source**: `t0 = x.strip() ; t0 = t0[y:] ; return t0.replace('.', '_').lower()`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=16)` | `Arm_D_EN=1/8 (e=16)` | `Arm_B=1/8 (e=16)` | `KW_PF_ZH=3/8 (e=4)` | `KW_PF_EN=1/8 (e=4)` | `Enum@16=1/8 (e=16)`
  - `Arm_D_ZH`: `t0 = x.strip() ; t1 = t0.lower() ; t2 = t1.replace(y, '_') ; return t2`
  - `Arm_D_EN`: `t0 = x.strip() ; t1 = t0.lower() ; t2 = t1.lower() ; return t2`
  - `KW_PF_ZH`: `t0 = x.strip() ; t1 = t0.lower() ; t2 = t1.replace('.', '_') ; return t2`
  - `Enum@16`:  `t0 = x.strip() ; t1 = t0[:y] ; return t1.lower()`

### `IND_13` (`multi_edit_string`, `param_types=['str', 'str']`, `flat_4slot=False`)
- **ZH**: 先把 x 去掉两端空白并转小写，再把下划线 '_' 改成短横线 '-'。如果结果里已经含有字母 'a' 就直接返回；否则在前面补上 y。
- **EN**: Trim x, convert it to lowercase, and replace underscores '_' with hyphens '-'. Leave that result untouched if it contains 'a'; otherwise prepend y.
- **Prompt I/O**: `(' Alpha_One ', 'pre-') -> 'alpha-one'; ('Beta_2', 'k:') -> 'beta-2'`
- **GT Source**: `t0 = x.strip().lower() ; t1 = t0.replace('_', '-') ; if 'a' in t1: ; return t1 ; return y + t1`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=16)` | `Arm_D_EN=2/8 (e=8)` | `Arm_B=2/8 (e=12)` | `KW_PF_ZH=2/8 (e=3)` | `KW_PF_EN=2/8 (e=2)` | `Enum@16=2/8 (e=12)`
  - `Arm_D_ZH`: `t0 = x.strip() ; t1 = t0.upper() ; t2 = t1.replace(' ', '-') ; return t2`
  - `Arm_D_EN`: `t0 = x.strip() ; t1 = t0.lower() ; t2 = t1.replace('_', '-') ; return t2`
  - `KW_PF_ZH`: `t0 = x.strip() ; t1 = t0.lower() ; return t1 + y`
  - `Enum@16`:  `t0 = x.strip() ; t1 = t0.replace('_', '-') ; return t1.lower()`

### `IND_14` (`multi_edit_string`, `param_types=['str', 'str']`, `flat_4slot=False`)
- **ZH**: 规范化资源键 x：去掉首尾空白，斜杠 '/' 改下划线 '_'，冒号 ':' 改短横线 '-'。若处理完变成空串就返回 '0'；否则在末尾接上下划线 '_' 和小写的 y。
- **EN**: Normalize key x by trimming outer whitespace, swapping '/' for '_', and swapping ':' for '-'. Return '0' if nothing remains; otherwise append '_' followed by lowercased y.
- **Prompt I/O**: `('  a/b:1  ', 'DEV') -> 'a_b-1_dev'; ('src/main', 'Prod') -> 'src_main_prod'`
- **GT Source**: `t0 = x.strip().replace('/', '_') ; t0 = t0.replace(':', '-') ; if t0 == '': ; return '0' ; return t0 + '_' + y.lower()`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=16)` | `Arm_D_EN=0/8 (e=16)` | `Arm_B=0/8 (e=16)` | `KW_PF_ZH=0/8 (e=3)` | `KW_PF_EN=0/8 (e=4)` | `Enum@16=0/8 (e=16)`
  - `Arm_D_ZH`: `t0 = x.strip() ; t1 = t0.lower() ; t2 = t1.replace(t1, '-') ; return t2`
  - `Arm_D_EN`: `t0 = x.replace(x, '_') ; t1 = t0.lower() ; t2 = y(t1) ; return t2 - 1`
  - `KW_PF_ZH`: `t0 = x.strip() ; t1 = t0.lower() ; return t1 + y`
  - `Enum@16`:  `t0 = x.strip() ; return t0.lower()`

### `IND_15` (`list_loop_and_dict`, `param_types=['list[int]', 'int']`, `flat_4slot=True`)
- **ZH**: 遍历整数列表 x，统计里面严格小于阈值 y 的元素一共有多少个（等于 y 不算在内）。
- **EN**: Scan through integer list x and tally how many entries fall strictly below threshold y, excluding values equal to y.
- **Prompt I/O**: `([1, 5, 3, 8], 4) -> 2; ([10, 2, 7], 5) -> 1`
- **GT Source**: `t0 = 0 ; for t1 in x: ; if t1 < y: ; t0 += 1 ; return t0`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=8/8 (e=12)` | `Arm_D_EN=8/8 (e=8)` | `Arm_B=2/8 (e=16)` | `KW_PF_ZH=8/8 (e=1)` | `KW_PF_EN=8/8 (e=1)` | `Enum@16=8/8 (e=11)`
  - `Arm_D_ZH`: `t0 = 0 ; for t1 in x: ; if t1 < y: ; t0 += 1 ; return t0`
  - `Arm_D_EN`: `t0 = 0 ; for t1 in x: ; if t1 < y: ; t0 += 1 ; return t0`
  - `KW_PF_ZH`: `t0 = 0 ; for t1 in x: ; if t1 < y: ; t0 += 1 ; return t0`
  - `Enum@16`:  `t0 = 0 ; for t1 in x: ; if t1 < y: ; t0 += 1 ; return t0`

### `IND_16` (`list_loop_and_dict`, `param_types=['list[int]', 'int']`, `flat_4slot=True`)
- **ZH**: 把列表 x 里所有不低于 y（大于或等于 y）的整数挑出来求和；如果没有满足条件的项，总和就是 0。
- **EN**: Total up every number in list x that meets or exceeds y; if nothing qualifies, the sum is 0.
- **Prompt I/O**: `([2, 6, 4, 9], 4) -> 19; ([1, 3, 5], 6) -> 0`
- **GT Source**: `t0 = 0 ; for t1 in x: ; if t1 >= y: ; t0 += t1 ; return t0`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=16)` | `Arm_D_EN=2/8 (e=16)` | `Arm_B=2/8 (e=16)` | `KW_PF_ZH=8/8 (e=1)` | `KW_PF_EN=8/8 (e=1)` | `Enum@16=8/8 (e=8)`
  - `Arm_D_ZH`: `if x > y: ; t0 = x - y ; return t0 * 2 ; return 0`
  - `Arm_D_EN`: `if y > y: ; t0 = x - y ; return t0 * 2 ; return 0`
  - `KW_PF_ZH`: `t0 = 0 ; for t1 in x: ; if t1 >= y: ; t0 += t1 ; return t0`
  - `Enum@16`:  `t0 = 0 ; for t1 in x: ; if t1 >= y: ; t0 += t1 ; return t0`

### `IND_17` (`list_loop_and_dict`, `param_types=['list[int]', 'int']`, `flat_4slot=True`)
- **ZH**: 将整数列表 x 中所有值不等于 y 的元素累加起来，遇到等于 y 的项直接跳过。
- **EN**: Add together all elements of integer list x except those equal to y, skipping every occurrence of y.
- **Prompt I/O**: `([3, 5, 3, 2], 3) -> 7; ([1, 4, 6], 2) -> 11`
- **GT Source**: `t0 = 0 ; for t1 in x: ; if t1 != y: ; t0 += t1 ; return t0`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=16)` | `Arm_D_EN=0/8 (e=15)` | `Arm_B=0/8 (e=16)` | `KW_PF_ZH=8/8 (e=1)` | `KW_PF_EN=8/8 (e=1)` | `Enum@16=8/8 (e=14)`
  - `Arm_D_ZH`: `t0 = x * y ; return t0 - y`
  - `Arm_D_EN`: `t0 = sorted(x) ; t1 = t0[:y] ; t1 = sum(t1) ; return 10 + 1`
  - `KW_PF_ZH`: `t0 = 0 ; for t1 in x: ; if t1 != y: ; t0 += t1 ; return t0`
  - `Enum@16`:  `t0 = 0 ; for t1 in x: ; if t1 != y: ; t0 += t1 ; return t0`

### `IND_18` (`list_loop_and_dict`, `param_types=['dict', 'str']`, `flat_4slot=False`)
- **ZH**: 查字典 x 里键 y 对应的整数值：如果键不存在直接返回 0；只要键存在，就在它的值上额外加上字典当前的键总数 len(x)（即使原来的值是 0 也要加）。
- **EN**: Look up key y in mapping x. Whenever the key is absent, return 0; if it exists (even with a stored value of 0), add the mapping's key count len(x) to that value.
- **Prompt I/O**: `({'a': 3, 'b': 5}, 'a') -> 5; ({'k': 2}, 'm') -> 0`
- **GT Source**: `t0 = x.get(y, 0) ; if y in x: ; t0 = t0 + len(x) ; return t0`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=3/8 (e=16)` | `Arm_D_EN=3/8 (e=16)` | `Arm_B=3/8 (e=16)` | `KW_PF_ZH=6/8 (e=4)` | `KW_PF_EN=6/8 (e=4)` | `Enum@16=8/8 (e=14)`
  - `Arm_D_ZH`: `t0 = x.get(y, 0) ; return t0 * 3`
  - `Arm_D_EN`: `t0 = x.get(y, 0) ; return t0 * 3`
  - `KW_PF_ZH`: `t0 = x.get(y, 0) ; t1 = len(x) ; return t0 + t1`
  - `Enum@16`:  `t0 = x.get(y, 0) ; if y in x: ; t0 = t0 + len(x) ; return t0`

### `IND_19` (`list_loop_and_dict`, `param_types=['dict', 'str']`, `flat_4slot=True`)
- **ZH**: 从字符串字典 x 中取出键 y 对应的文本，键不存在时当作空串 '' 处理；随后去掉首尾空白并转成大写返回。
- **EN**: Fetch string entry y from dictionary x, defaulting to '' when the key is missing, then trim outer whitespace and convert the text to uppercase.
- **Prompt I/O**: `({'host': '  api '}, 'host') -> 'API'; ({'host': 'web'}, 'port') -> ''`
- **GT Source**: `t0 = x.get(y, '') ; t0 = t0.strip() ; return t0.upper()`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=0/8 (e=16)` | `Arm_D_EN=0/8 (e=16)` | `Arm_B=0/8 (e=16)` | `KW_PF_ZH=8/8 (e=1)` | `KW_PF_EN=8/8 (e=1)` | `Enum@16=8/8 (e=2)`
  - `Arm_D_ZH`: `t0 = x.strip() ; t1 = t0.get(y, '') ; t2 = t1.strip() ; return t2`
  - `Arm_D_EN`: `t0 = x.get(y, '') ; t1 = t0.strip() ; t2 = t1.upper() ; return t2 + '_'`
  - `KW_PF_ZH`: `t0 = x.get(y, '') ; t1 = t0.strip() ; return t1.upper()`
  - `Enum@16`:  `t0 = x.get(y, '') ; t1 = t0.strip() ; return t1.upper()`

### `IND_20` (`list_loop_and_dict`, `param_types=['dict', 'str']`, `flat_4slot=True`)
- **ZH**: 先拷贝一份字典 x 以免改动原对象；如果键 y 确实存在于拷贝中，就直接返回它对应的值（哪怕值本身是 None 或 0）；如果键不存在，就返回字典当前的条目数。
- **EN**: Work on a shallow copy of mapping x. Should key y be present, return its mapped value verbatim (even if that value is None or 0); otherwise return how many entries the mapping holds.
- **Prompt I/O**: `({'a': 10, 'b': 20}, 'a') -> 10; ({'a': 10, 'b': 20}, 'c') -> 2`
- **GT Source**: `t0 = x.copy() ; if y in t0: ; return t0[y] ; return len(t0)`
- **Scores (`unseen X/8`, `evals`)**: `Arm_D_ZH=6/8 (e=15)` | `Arm_D_EN=6/8 (e=15)` | `Arm_B=6/8 (e=16)` | `KW_PF_ZH=6/8 (e=4)` | `KW_PF_EN=6/8 (e=4)` | `Enum@16=8/8 (e=13)`
  - `Arm_D_ZH`: `t0 = x.copy() ; if y in t0: ; return t0[y] ; return 0`
  - `Arm_D_EN`: `t0 = x.copy() ; if y in t0: ; return t0[y] ; return 0`
  - `KW_PF_ZH`: `if y in x: ; return x[y] ; return 0`
  - `Enum@16`:  `if y in x: ; return x[y] ; return len(x)`
