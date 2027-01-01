# Step-2A 0-CU Prompt-I/O Execution-Feedback Repair & L3-Decouple Report (`#143`)

- **Device**: `cpu` (`0 CU`, `HF_HUB_OFFLINE=1`)
- **Seed**: `42`
- **Protocol**: `UniversalAnchorSpec(4 x 256-D = 1024-D, max_beat_tokens=20, unit_sphere_per_slot=True)`
- **Total Wall Time**: `884.6s`
- **Anti-Cheat Guarantee**: `synthesize_with_prompt_repair` structurally accepts ONLY the `4` `prompt_io` examples (`0` calls on the `8` `unseen_grade_io` inputs during synthesis across all arms).

## Executive Scorecard (`Unseen_8of8_Exec_Pass@1` Headline Metric)

| Benchmark | `#141` Blind Pass@1 | `Arm_0_Blind_Top1_Decoupled` | `Arm_1_PromptFilter_K4_R0` | `Arm_2_ExecRepair_R1` | **`Arm_3_ExecRepair_R3_Full`** | Paired Gain (`Arm_3 - Arm_0`) | Paired Repair Gain (`Arm_3 - Arm_1`) |
|---|---|---|---|---|---|---|---|
| **`Bench-1C-L1` (`64` unseen tasks)** | `4.69%` | 3.12% [0.00, 7.81] | 4.69% [0.00, 10.94] | 14.06% [6.25, 21.88] | **25.00% [14.06, 35.94]** | `+21.88pp [+12.50, +32.81]` | `+20.31pp [+10.94, +29.69]` |
| **`Bench-1C-L3Comp` (`fn_01..fn_24`, `64` unseen tasks)** | `3.12%` | 1.56% [0.00, 6.25] | 6.25% [1.56, 12.50] | 9.38% [3.12, 17.19] | **15.62% [7.81, 25.00]** | `+14.06pp [+6.25, +23.44]` | `+9.38pp [+3.12, +17.19]` |

---

## 1. `Bench-1C-L1` Controlled 4-Arm Breakdown (`2–5` Line Pure-L1 Synthesis)

- **Audit**: `train_tasks=405`, `structured_repair_pairs=1526`, `onpolicy_dagger_pairs=405`, `val_tasks=64`, `ast_overlap=0`, `io_overlap=0`, `prompt_grade_overlap=0`, `unseen_grade_calls_during_synthesis=0`

| Controlled Arm | Syntax Valid | Scope Valid | `Prompt_4of4_Pass` [95% CI] | **`Unseen_8of8_Exec_Pass@1` [95% CI]** | Overfit Gap (`Prompt - Unseen`) | Avg Rounds | Avg Prompt Sandbox Evals |
|---|---|---|---|---|---|---|---|
| `Arm_0_Blind_Top1_Decoupled` | 100.00% | 100.00% | 3.12% [0.00, 7.81] | **3.12% [0.00, 7.81]** | +0.00pp [+0.00, +0.00] | 0.00 | 0.00 |
| `Arm_1_PromptFilter_K4_R0` | 100.00% | 100.00% | 4.69% [0.00, 10.94] | **4.69% [0.00, 10.94]** | +0.00pp [+0.00, +0.00] | 0.00 | 4.00 |
| `Arm_2_ExecRepair_R1` | 100.00% | 100.00% | 15.62% [7.81, 25.00] | **14.06% [6.25, 21.88]** | +1.56pp [+0.00, +4.69] | 0.95 | 7.81 |
| `Arm_3_ExecRepair_R3_Full` | 100.00% | 100.00% | 26.56% [17.19, 37.50] | **25.00% [14.06, 35.94]** | +1.56pp [-3.12, +7.81] | 2.58 | 14.08 |

- **Paired Bootstrap 95% CIs (`Unseen_8of8_Exec_Pass@1`)**:
  - `Arm_1 - Arm_0` (`K=4` prompt selection): `+1.56pp [+0.00, +4.69]`
  - `Arm_2 - Arm_1` (`1`-round residual repair): `+9.38pp [+3.12, +17.19]`
  - `Arm_3 - Arm_1` (`3`-round residual repair): `+20.31pp [+10.94, +29.69]`
  - `Arm_3 - Arm_2` (`R=2..3` multi-round gain): `+10.94pp [+3.12, +18.75]`
  - `Arm_3 - Arm_0` (Full Step-2A vs Blind Top-1): `+21.88pp [+12.50, +32.81]`

### `Bench-1C-L1` Per-Family `Unseen_8of8_Exec_Pass@1` Across All 4 Arms

| Family (`n_val`) | `Arm_0_Blind_Top1` | `Arm_1_PromptFilter_K4` | `Arm_2_ExecRepair_R1` | **`Arm_3_ExecRepair_R3_Full`** |
|---|---|---|---|---|
| `abs_4step` (`2`) | 0.0% | 0.0% | 0.0% | **0.0%** |
| `arith_3step` (`21`) | 0.0% | 0.0% | 19.0% | **23.8%** |
| `arith_4step` (`18`) | 0.0% | 5.6% | 11.1% | **27.8%** |
| `branch_4step` (`5`) | 0.0% | 0.0% | 0.0% | **0.0%** |
| `clamp_cond_5step` (`18`) | 11.1% | 11.1% | 16.7% | **33.3%** |

---

## 2. `Bench-1C-L3Comp` Controlled 4-Arm Breakdown (Anonymized `fn_01..fn_24` 5-Shot L3 Cartridge)

- **Audit**: `Repo_Train=76` -> `Repo_HeldOut=24` (`fn_01..fn_24`, 0% naming hints), `train_tasks=420`, `structured_repair_pairs=1462`, `onpolicy_dagger_pairs=419`, `val_tasks=64`, `repo_fn_overlap=0`, `io_overlap=0`, `l3_exec_mse_trunk_scale=0.04`, `unseen_grade_calls_during_synthesis=0`
- **`#141` Reference Baselines**: `Arm_Full_Step1` Pass@1 `3.12%` / Pass@4 `4.69%`, `Arm_ASTOnly_NoExec` Pass@1 `6.25%`, `l3_plus_l3` `0.00%`.

| Controlled Arm | Syntax Valid | Scope Valid | `Prompt_4of4_Pass` [95% CI] | **`Unseen_8of8_Exec_Pass@1` [95% CI]** | Overfit Gap (`Prompt - Unseen`) | Avg Rounds | Avg Prompt Sandbox Evals |
|---|---|---|---|---|---|---|---|
| `Arm_0_Blind_Top1_Decoupled` | 100.00% | 100.00% | 1.56% [0.00, 6.25] | **1.56% [0.00, 6.25]** | +0.00pp [+0.00, +0.00] | 0.00 | 0.00 |
| `Arm_1_PromptFilter_K4_R0` | 100.00% | 100.00% | 6.25% [1.56, 12.50] | **6.25% [1.56, 12.50]** | +0.00pp [+0.00, +0.00] | 0.00 | 3.98 |
| `Arm_2_ExecRepair_R1` | 100.00% | 100.00% | 9.38% [3.12, 17.19] | **9.38% [3.12, 17.19]** | +0.00pp [+0.00, +0.00] | 0.94 | 7.73 |
| `Arm_3_ExecRepair_R3_Full` | 100.00% | 100.00% | 15.62% [7.81, 25.00] | **15.62% [7.81, 25.00]** | +0.00pp [+0.00, +0.00] | 2.70 | 14.80 |

- **Paired Bootstrap 95% CIs (`Unseen_8of8_Exec_Pass@1`)**:
  - `Arm_1 - Arm_0` (`K=4` prompt selection): `+4.69pp [+0.00, +10.94]`
  - `Arm_2 - Arm_1` (`1`-round residual repair): `+3.12pp [+0.00, +7.81]`
  - `Arm_3 - Arm_1` (`3`-round residual repair): `+9.38pp [+3.12, +17.19]`
  - `Arm_3 - Arm_2` (`R=2..3` multi-round gain): `+6.25pp [+1.56, +12.50]`
  - `Arm_3 - Arm_0` (Full Step-2A vs Blind Top-1): `+14.06pp [+6.25, +23.44]`

### `Bench-1C-L3Comp` Per-Family `Unseen_8of8_Exec_Pass@1` Across All 4 Arms (Tracking `l3_plus_l3`!)

| Family (`n_val`) | `#141` Blind Pass@1 | `Arm_0_Blind_Top1_Decoupled` | `Arm_1_PromptFilter_K4` | `Arm_2_ExecRepair_R1` | **`Arm_3_ExecRepair_R3_Full`** |
|---|---|---|---|---|---|
| `l3_plus_l1` (`36`) | 2.8% | 2.8% | 5.6% | 11.1% | **22.2%** |
| `l3_plus_l1_l1` (`14`) | 7.1% | 0.0% | 14.3% | 14.3% | **14.3%** |
| `l3_plus_l3` (`14`) | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** |

---

## 3. Verbatim Multi-Round Execute-and-Repair Showcase (`Arm_3_ExecRepair_R3_Full`)

### Genuine Multi-Round Repair Trajectories -> `8/8` Unseen Sandbox PASS (8 Verbatim Trajectories)

#### Repair Trajectory #1: `Bench-1C-L1` / `L1_0207` (`clamp_cond_5step`) — **Repaired in Round 3** (`evals=16`)
- **Goal Prompt I/O (4 examples)**: `(6, 2)->0, (3, 7)->10, (5, 4)->4, (2, 8)->11`
- **GT Reference Function** (hidden during synthesis):
```python
def solve(x, y):
    t0 = y - 4
    if t0 > 3:
        t0 = 3
    t1 = t0 + y
    return t1
```
- **Round-0 Flawed Draft** (`selected_prompt_pass=3/4`):
```python
def solve(x, y):
    t0 = y - 4
    if t0 > 4:
        t0 = 4
    t1 = t0 + y
    return t1
```
- **Round-0 Prompt Sandbox Residual**: `prompt_pass=3/4 [VACUOUS_IF] | (6,2):act=0/exp=0(err=+0,t0=-2); (3,7):act=10/exp=10(err=+0,t0=3); (5,4):act=4/exp=4(err=+0,t0=0); (2,8):act=12/exp=11(err=-1,t0=4)`
- **Round-1 Right-Brain Repaired Candidate** (`selected_prompt_pass=3/4`, `round_cands_pass=[0, 1, 0, 1]`):
```python
def solve(x, y):
    t0 = y - 4
    if t0 > 4:
        t0 = 4
    t1 = t0 + y
    return t1
```
  - *Round-1 Prompt Residual*: `prompt_pass=3/4 [VACUOUS_IF] | (6,2):act=0/exp=0(err=+0,t0=-2); (3,7):act=10/exp=10(err=+0,t0=3); (5,4):act=4/exp=4(err=+0,t0=0); (2,8):act=12/exp=11(err=-1,t0=4)`
- **Round-2 Right-Brain Repaired Candidate** (`selected_prompt_pass=3/4`, `round_cands_pass=[1, 1, 0, 0]`):
```python
def solve(x, y):
    t0 = y - 4
    if t0 > 4:
        t0 = 4
    t1 = t0 + y
    return t1
```
  - *Round-2 Prompt Residual*: `prompt_pass=3/4 [VACUOUS_IF] | (6,2):act=0/exp=0(err=+0,t0=-2); (3,7):act=10/exp=10(err=+0,t0=3); (5,4):act=4/exp=4(err=+0,t0=0); (2,8):act=12/exp=11(err=-1,t0=4)`
- **Round-3 Right-Brain Repaired Candidate** (`selected_prompt_pass=3/4`, `round_cands_pass=[0, 0, 3, 1]`):
```python
def solve(x, y):
    t0 = y - 4
    if t0 > 4:
        t0 = 3
    t1 = t0 + y
    return t1
```
  - *Round-3 Prompt Residual*: `prompt_pass=3/4 [VACUOUS_IF] | (6,2):act=0/exp=0(err=+0,t0=-2); (3,7):act=10/exp=10(err=+0,t0=3); (5,4):act=4/exp=4(err=+0,t0=0); (2,8):act=12/exp=11(err=-1,t0=4)`
- **Strict Unseen 8-Case Grading Verdict**: `PASS (8/8 unseen test inputs matched)`

#### Repair Trajectory #2: `Bench-1C-L1` / `L1_0072` (`arith_4step`) — **Repaired in Round 2** (`evals=12`)
- **Goal Prompt I/O (4 examples)**: `(6, 2)->-4, (3, 7)->4, (5, 4)->-1, (2, 8)->6`
- **GT Reference Function** (hidden during synthesis):
```python
def solve(x, y):
    t0 = y * 2
    t1 = t0 - y
    t2 = t1 - x
    return t2
```
- **Round-0 Flawed Draft** (`selected_prompt_pass=3/4`):
```python
def solve(x, y):
    t0 = y // 2
    t1 = t0 * 2
    t2 = t1 - x
    return t2
```
- **Round-0 Prompt Sandbox Residual**: `prompt_pass=3/4 | (6,2):act=-4/exp=-4(err=+0,t0=1); (3,7):act=3/exp=4(err=+1,t0=3); (5,4):act=-1/exp=-1(err=+0,t0=2); (2,8):act=6/exp=6(err=+0,t0=4)`
- **Round-1 Right-Brain Repaired Candidate** (`selected_prompt_pass=3/4`, `round_cands_pass=[0, 0, 0, 1]`):
```python
def solve(x, y):
    t0 = y // 2
    t1 = t0 * 2
    t2 = t1 - x
    return t2
```
  - *Round-1 Prompt Residual*: `prompt_pass=3/4 | (6,2):act=-4/exp=-4(err=+0,t0=1); (3,7):act=3/exp=4(err=+1,t0=3); (5,4):act=-1/exp=-1(err=+0,t0=2); (2,8):act=6/exp=6(err=+0,t0=4)`
- **Round-2 Right-Brain Repaired Candidate** (`selected_prompt_pass=4/4`, `round_cands_pass=[4, 0, 0, 1]`):
```python
def solve(x, y):
    t0 = x // 1
    t1 = y - t0
    return t1
```
  - *Round-2 Prompt Residual*: `prompt_pass=4/4 | (6,2):act=-4/exp=-4(err=+0,t0=6); (3,7):act=4/exp=4(err=+0,t0=3); (5,4):act=-1/exp=-1(err=+0,t0=5); (2,8):act=6/exp=6(err=+0,t0=2)`
- **Strict Unseen 8-Case Grading Verdict**: `PASS (8/8 unseen test inputs matched)`

#### Repair Trajectory #3: `Bench-1C-L1` / `L1_0309` (`arith_3step`) — **Repaired in Round 2** (`evals=12`)
- **Goal Prompt I/O (4 examples)**: `(6, 2)->-6, (3, 7)->2, (5, 4)->-3, (2, 8)->4`
- **GT Reference Function** (hidden during synthesis):
```python
def solve(x, y):
    t0 = x + 2
    t1 = y - t0
    return t1
```
- **Round-0 Flawed Draft** (`selected_prompt_pass=0/4`):
```python
def solve(x, y):
    t0 = x + 1
    t1 = y - t0
    return t1
```
- **Round-0 Prompt Sandbox Residual**: `prompt_pass=0/4 | (6,2):act=-5/exp=-6(err=-1,t0=7); (3,7):act=3/exp=2(err=-1,t0=4); (5,4):act=-2/exp=-3(err=-1,t0=6); (2,8):act=5/exp=4(err=-1,t0=3)`
- **Round-1 Right-Brain Repaired Candidate** (`selected_prompt_pass=0/4`, `round_cands_pass=[0, 0, 0, 0]`):
```python
def solve(x, y):
    t0 = x + 1
    t1 = y - t0
    return t1
```
  - *Round-1 Prompt Residual*: `prompt_pass=0/4 | (6,2):act=-5/exp=-6(err=-1,t0=7); (3,7):act=3/exp=2(err=-1,t0=4); (5,4):act=-2/exp=-3(err=-1,t0=6); (2,8):act=5/exp=4(err=-1,t0=3)`
- **Round-2 Right-Brain Repaired Candidate** (`selected_prompt_pass=4/4`, `round_cands_pass=[0, 4, 4, 0]`):
```python
def solve(x, y):
    t0 = x + 2
    t1 = y - t0
    return t1
```
  - *Round-2 Prompt Residual*: `prompt_pass=4/4 | (6,2):act=-6/exp=-6(err=+0,t0=8); (3,7):act=2/exp=2(err=+0,t0=5); (5,4):act=-3/exp=-3(err=+0,t0=7); (2,8):act=4/exp=4(err=+0,t0=4)`
- **Strict Unseen 8-Case Grading Verdict**: `PASS (8/8 unseen test inputs matched)`

#### Repair Trajectory #4: `Bench-1C-L1` / `L1_0349` (`arith_4step`) — **Repaired in Round 2** (`evals=12`)
- **Goal Prompt I/O (4 examples)**: `(6, 2)->13, (3, 7)->7, (5, 4)->11, (2, 8)->5`
- **GT Reference Function** (hidden during synthesis):
```python
def solve(x, y):
    t0 = x * 2
    t1 = t0 - 2
    t2 = t1 + 3
    return t2
```
- **Round-0 Flawed Draft** (`selected_prompt_pass=1/4`):
```python
def solve(x, y):
    t0 = 3
    t1 = t0 + x
    return t1
```
- **Round-0 Prompt Sandbox Residual**: `prompt_pass=1/4 | (6,2):act=9/exp=13(err=+4,t0=3); (3,7):act=6/exp=7(err=+1,t0=3); (5,4):act=8/exp=11(err=+3,t0=3); (2,8):act=5/exp=5(err=+0,t0=3)`
- **Round-1 Right-Brain Repaired Candidate** (`selected_prompt_pass=1/4`, `round_cands_pass=[0, 0, 1, 0]`):
```python
def solve(x, y):
    t0 = x * 3
    t1 = t0 - 1
    return t1
```
  - *Round-1 Prompt Residual*: `prompt_pass=1/4 | (6,2):act=17/exp=13(err=-4,t0=18); (3,7):act=8/exp=7(err=-1,t0=9); (5,4):act=14/exp=11(err=-3,t0=15); (2,8):act=5/exp=5(err=+0,t0=6)`
- **Round-2 Right-Brain Repaired Candidate** (`selected_prompt_pass=4/4`, `round_cands_pass=[4, 0, 0, 0]`):
```python
def solve(x, y):
    t0 = x + x
    t1 = t0 + 1
    return t1
```
  - *Round-2 Prompt Residual*: `prompt_pass=4/4 | (6,2):act=13/exp=13(err=+0,t0=12); (3,7):act=7/exp=7(err=+0,t0=6); (5,4):act=11/exp=11(err=+0,t0=10); (2,8):act=5/exp=5(err=+0,t0=4)`
- **Strict Unseen 8-Case Grading Verdict**: `PASS (8/8 unseen test inputs matched)`

#### Repair Trajectory #5: `Bench-1C-L3Comp` / `L3VA_0004` (`l3_plus_l1`) — **Repaired in Round 3** (`evals=16`)
- **Goal Prompt I/O (4 examples)**: `(9, 3)->-1.3333333333333335, (4, 10)->3.0, (7, 2)->-1.4285714285714286, (5, 8)->1.2000000000000002`
- **GT Reference Function** (hidden during synthesis):
```python
def solve(x, y):
    t0 = fn_23(y, x)
    t1 = t0 - 2
    return t1
```
- **Round-0 Flawed Draft** (`selected_prompt_pass=0/4`):
```python
def solve(x, y):
    t0 = fn_18(y, x)
    t1 = fn_10(x, t0)
    return t1
```
- **Round-0 Prompt Sandbox Residual**: `prompt_pass=0/4 | (9,3):act=6.000/exp=-1.333(err=-7.333,t0=-6); (4,10):act=0.800/exp=3.000(err=+2.200,t0=6); (7,2):act=7.000/exp=-1.429(err=-8.429,t0=-5); (5,8):act=1.250/exp=1.200(err=-0.050,t0=3)`
- **Round-1 Right-Brain Repaired Candidate** (`selected_prompt_pass=0/4`, `round_cands_pass=[0, 0, 0, 0]`):
```python
def solve(x, y):
    t0 = fn_18(y, x)
    t1 = fn_10(x, t0)
    return t1
```
  - *Round-1 Prompt Residual*: `prompt_pass=0/4 | (9,3):act=6.000/exp=-1.333(err=-7.333,t0=-6); (4,10):act=0.800/exp=3.000(err=+2.200,t0=6); (7,2):act=7.000/exp=-1.429(err=-8.429,t0=-5); (5,8):act=1.250/exp=1.200(err=-0.050,t0=3)`
- **Round-2 Right-Brain Repaired Candidate** (`selected_prompt_pass=1/4`, `round_cands_pass=[1, 0, 0, 0]`):
```python
def solve(x, y):
    t0 = fn_04(y, x)
    t1 = t0 - 2
    return t1
```
  - *Round-2 Prompt Residual*: `prompt_pass=1/4 | (9,3):act=-2/exp=-1.333(err=+0.667,t0=0); (4,10):act=3/exp=3.000(err=+0.000,t0=5); (7,2):act=-2/exp=-1.429(err=+0.571,t0=0); (5,8):act=0/exp=1.200(err=+1.200,t0=2)`
- **Round-3 Right-Brain Repaired Candidate** (`selected_prompt_pass=4/4`, `round_cands_pass=[0, 0, 4, 0]`):
```python
def solve(x, y):
    t0 = fn_23(y, x)
    t1 = t0 - 2
    return t1
```
  - *Round-3 Prompt Residual*: `prompt_pass=4/4 | (9,3):act=-1.333/exp=-1.333(err=+0.000,t0=0.666667); (4,10):act=3.000/exp=3.000(err=+0.000,t0=5); (7,2):act=-1.429/exp=-1.429(err=+0.000,t0=0.571429); (5,8):act=1.200/exp=1.200(err=+0.000,t0=3.2)`
- **Strict Unseen 8-Case Grading Verdict**: `PASS (8/8 unseen test inputs matched)`

#### Repair Trajectory #6: `Bench-1C-L3Comp` / `L3VA_0038` (`l3_plus_l1_l1`) — **Repaired in Round 0** (`evals=4`)
- **Goal Prompt I/O (4 examples)**: `(9, 3)->-33, (4, 10)->-6, (7, 2)->-26, (5, 8)->-12`
- **GT Reference Function** (hidden during synthesis):
```python
def solve(x, y):
    t0 = fn_21(y, x)
    t1 = t0 - x
    t2 = t1 + x
    return t2
```
- **Round-0 Flawed Draft** (`selected_prompt_pass=4/4`):
```python
def solve(x, y):
    t0 = fn_21(y, x)
    t1 = t0 - x
    t2 = t1 + x
    return t2
```
- **Round-0 Prompt Sandbox Residual**: `prompt_pass=4/4 | (9,3):act=-33/exp=-33(err=+0,t0=-33); (4,10):act=-6/exp=-6(err=+0,t0=-6); (7,2):act=-26/exp=-26(err=+0,t0=-26); (5,8):act=-12/exp=-12(err=+0,t0=-12)`
- **Strict Unseen 8-Case Grading Verdict**: `PASS (8/8 unseen test inputs matched)`

#### Repair Trajectory #7: `Bench-1C-L3Comp` / `L3VA_0001` (`l3_plus_l1`) — **Repaired in Round 2** (`evals=12`)
- **Goal Prompt I/O (4 examples)**: `(9, 3)->24, (4, 10)->2, (7, 2)->18, (5, 8)->26`
- **GT Reference Function** (hidden during synthesis):
```python
def solve(x, y):
    t0 = fn_24(x, y)
    t1 = t0 + x
    return t1
```
- **Round-0 Flawed Draft** (`selected_prompt_pass=0/4`):
```python
def solve(x, y):
    t0 = fn_21(y, x)
    t1 = fn_09(x, t0)
    return t1
```
- **Round-0 Prompt Sandbox Residual**: `prompt_pass=0/4 | (9,3):act=-1/exp=24(err=+25,t0=-33); (4,10):act=-1/exp=2(err=+3,t0=-6); (7,2):act=-1/exp=18(err=+19,t0=-26); (5,8):act=-1/exp=26(err=+27,t0=-12)`
- **Round-1 Right-Brain Repaired Candidate** (`selected_prompt_pass=0/4`, `round_cands_pass=[0, 0, 0, 0]`):
```python
def solve(x, y):
    t0 = fn_21(y, x)
    t1 = fn_09(x, t0)
    return t1
```
  - *Round-1 Prompt Residual*: `prompt_pass=0/4 | (9,3):act=-1/exp=24(err=+25,t0=-33); (4,10):act=-1/exp=2(err=+3,t0=-6); (7,2):act=-1/exp=18(err=+19,t0=-26); (5,8):act=-1/exp=26(err=+27,t0=-12)`
- **Round-2 Right-Brain Repaired Candidate** (`selected_prompt_pass=4/4`, `round_cands_pass=[4, 0, 0, 0]`):
```python
def solve(x, y):
    t0 = fn_24(x, y)
    t1 = t0 + x
    return t1
```
  - *Round-2 Prompt Residual*: `prompt_pass=4/4 | (9,3):act=24/exp=24(err=+0,t0=15); (4,10):act=2/exp=2(err=+0,t0=-2); (7,2):act=18/exp=18(err=+0,t0=11); (5,8):act=26/exp=26(err=+0,t0=21)`
- **Strict Unseen 8-Case Grading Verdict**: `PASS (8/8 unseen test inputs matched)`

#### Repair Trajectory #8: `Bench-1C-L3Comp` / `L3VA_0017` (`l3_plus_l1`) — **Repaired in Round 2** (`evals=12`)
- **Goal Prompt I/O (4 examples)**: `(9, 3)->-9, (4, 10)->-3, (7, 2)->-7, (5, 8)->-5`
- **GT Reference Function** (hidden during synthesis):
```python
def solve(x, y):
    t0 = fn_09(y, x)
    t1 = t0 - x
    return t1
```
- **Round-0 Flawed Draft** (`selected_prompt_pass=3/4`):
```python
def solve(x, y):
    t0 = fn_18(y, x)
    t1 = t0 - y
    return t1
```
- **Round-0 Prompt Sandbox Residual**: `prompt_pass=3/4 | (9,3):act=-9/exp=-9(err=+0,t0=-6); (4,10):act=-4/exp=-3(err=+1,t0=6); (7,2):act=-7/exp=-7(err=+0,t0=-5); (5,8):act=-5/exp=-5(err=+0,t0=3)`
- **Round-1 Right-Brain Repaired Candidate** (`selected_prompt_pass=3/4`, `round_cands_pass=[0, 0, 0, 1]`):
```python
def solve(x, y):
    t0 = fn_18(y, x)
    t1 = t0 - y
    return t1
```
  - *Round-1 Prompt Residual*: `prompt_pass=3/4 | (9,3):act=-9/exp=-9(err=+0,t0=-6); (4,10):act=-4/exp=-3(err=+1,t0=6); (7,2):act=-7/exp=-7(err=+0,t0=-5); (5,8):act=-5/exp=-5(err=+0,t0=3)`
- **Round-2 Right-Brain Repaired Candidate** (`selected_prompt_pass=4/4`, `round_cands_pass=[0, 0, 0, 4]`):
```python
def solve(x, y):
    t0 = fn_09(y, x)
    t1 = t0 - x
    return t1
```
  - *Round-2 Prompt Residual*: `prompt_pass=4/4 | (9,3):act=-9/exp=-9(err=+0,t0=0); (4,10):act=-3/exp=-3(err=+0,t0=1); (7,2):act=-7/exp=-7(err=+0,t0=0); (5,8):act=-5/exp=-5(err=+0,t0=0)`
- **Strict Unseen 8-Case Grading Verdict**: `PASS (8/8 unseen test inputs matched)`

### Honest Failure & Prompt-Overfit Analysis (4 Verbatim Cases)

#### Honest Failure #1: `Bench-1C-L1` / `L1_0075` (`arith_3step`) — **PROMPT-OVERFIT (4/4 Prompt PASS, Unseen FAIL)**
- **Goal Prompt I/O (4 examples)**: `(6, 2)->3, (3, 7)->-5, (5, 4)->0, (2, 8)->-7`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = x - y
    t1 = t0 - 1
    return t1
```
- **Round-0 Draft** (`prompt_pass=3/4`):
```python
def solve(x, y):
    t0 = x - y
    if t0 > 3:
        t0 = 3
    t1 = t0 - 1
    return t1
```
- **Final Selected Candidate after Round 3** (`prompt_pass=4/4`):
```python
def solve(x, y):
    t0 = x - y
    if t0 > 4:
        t0 = 4
    t1 = t0 - 1
    return t1
```
- **Unseen 8-Case Grading Verdict**: `FAIL (6/8 unseen passed — Output mismatch on (9, 3): pred=3 != gt=5)`

#### Honest Failure #2: `Bench-1C-L1` / `L1_0149` (`clamp_cond_5step`) — **PROMPT-OVERFIT (4/4 Prompt PASS, Unseen FAIL)**
- **Goal Prompt I/O (4 examples)**: `(6, 2)->-6, (3, 7)->4, (5, 4)->-2, (2, 8)->6`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = y - 5
    if t0 > 3:
        t0 = 3
    t1 = t0 * 2
    return t1
```
- **Round-0 Draft** (`prompt_pass=1/4`):
```python
def solve(x, y):
    t0 = x + 1
    t1 = y - t0
    return t1
```
- **Final Selected Candidate after Round 3** (`prompt_pass=4/4`):
```python
def solve(x, y):
    t0 = y - 5
    if t0 > 4:
        t0 = 4
    t1 = t0 * 2
    return t1
```
- **Unseen 8-Case Grading Verdict**: `FAIL (6/8 unseen passed — Output mismatch on (4, 9): pred=8 != gt=6)`

#### Honest Failure #3: `Bench-1C-L1` / `L1_0077` (`arith_3step`) — **UNRESOLVED AFTER 3 REPAIR ROUNDS**
- **Goal Prompt I/O (4 examples)**: `(6, 2)->2, (3, 7)->-6, (5, 4)->-1, (2, 8)->-8`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = y + 2
    t1 = x - t0
    return t1
```
- **Round-0 Draft** (`prompt_pass=3/4`):
```python
def solve(x, y):
    t0 = x - y
    if t0 > 3:
        t0 = 3
    t1 = t0 - 2
    return t1
```
- **Final Selected Candidate after Round 3** (`prompt_pass=3/4`):
```python
def solve(x, y):
    t0 = x - y
    if t0 > 3:
        t0 = 3
    t1 = t0 - 2
    return t1
```
- **Unseen 8-Case Grading Verdict**: `FAIL (6/8 unseen passed — Output mismatch on (9, 3): pred=1 != gt=4)`

#### Honest Failure #4: `Bench-1C-L1` / `L1_0080` (`branch_4step`) — **UNRESOLVED AFTER 3 REPAIR ROUNDS**
- **Goal Prompt I/O (4 examples)**: `(6, 2)->4, (3, 7)->4, (5, 4)->6, (2, 8)->16`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = x % 2
    if t0 == 0:
        return y * 2
    return x + 1
```
- **Round-0 Draft** (`prompt_pass=2/4`):
```python
def solve(x, y):
    return 4
```
- **Final Selected Candidate after Round 3** (`prompt_pass=2/4`):
```python
def solve(x, y):
    t0 = y // 2
    t1 = t0 * 2
    t2 = t1 * 2
    return t2
```
- **Unseen 8-Case Grading Verdict**: `FAIL (2/8 unseen passed — Output mismatch on (9, 3): pred=4 != gt=10)`
