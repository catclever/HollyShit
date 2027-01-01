# Step-3 0-CU Bilingual (`ZH` & `EN`) Propositional Intent + Prompt-I/O Universal Brain Bridge Report (`#145`)

- **Device**: `cpu` | **Seed**: `42` | **Total Wall Time**: `654.13s` (`0 CU`, `HF_HUB_OFFLINE=1`)
- **Universal Geometry**: `UniversalAnchorSpec(num_slots=4, slot_dim=256, max_beat_tokens=20, unit_sphere_per_slot=True)`
- **Boundary Invariant**: `0` edits and `0` reverse imports in `model/` or `training/` (`GatedDeltaNetStreamV6`, `MPSafeLayerNorm`, `_fp32_guard` reused strictly one-way).
- **Anti-Cheat Audit (`#076` / `#080` / `#143`)**: `n_train=309`, `n_val=64` (`16 x 4` families), `ast_template_overlap=0`, `io_overlap=0`, `unseen_grade_calls_during_synthesis=0`.

---

## 1. Cross-Lingual (`ZH <-> EN`) 4-Slot Propositional Frame Invariance (`64` Unseen Val Tasks)

- **Unit-Sphere Max Norm Deviation (`||z||_2 - 1`)**: `1.19e-07`
- **Primary 4-Slot `ZH <-> EN` Cosine (`Unseen Paraphrased Val`)**: `0.7611` (`[0.7300, 0.7871]`) vs Shuffled Non-Matching Baseline `+0.4883`
- **2-Beat Compositional `ZH <-> EN` Cosine**: `0.6794` (`[0.6485, 0.7094]`)
- **Per-Slot `ZH <-> EN` Cosine**: `{'op_or_pred': 0.5295, 'target_or_arg0': 0.9185, 'primary_or_arg1': 0.7875, 'secondary_or_meta': 0.8091}`
- **64-Way Unseen Cross-Lingual Retrieval**: `ZH -> EN R@1 = 59.38%` (`R@5 = 82.81%`), `EN -> ZH R@1 = 60.94%`
- **End-to-End `ZH` vs `EN` Synthesis Parity (`Arm_D`)**: `ZH = 31.25%` vs `EN = 25.00%` (Task-level agreement `84.38%`, Paired Delta `+6.25pp [-3.12pp, +15.62pp]`)

---

## 2. Controlled 7-Arm Synthesis Scorecard (`64` Unseen Tasks, `8` Unseen Grading Inputs)

| Controlled Arm | Syntax Valid | Scope Valid | Prompt Pass (`2-3` shots) | **Unseen `8/8` Exec Pass@1** | Overall Overfit Gap | `ambig_branch` Overfit Gap | Mean Rounds | Mean Prompt Evals |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_LexicalNearestTrain` | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 18.75% [9.38%, 28.12%] | **4.69% [0.00%, 10.94%]** | +14.1pp | +37.5pp | 0.00 | 0.00 |
| `Arm_A_IO_Only_Blind` | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 3.12% [0.00%, 7.81%] | **1.56% [0.00%, 4.69%]** | +1.6pp | +0.0pp | 0.00 | 0.00 |
| `Arm_B_IO_Only_RepairR3` | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 29.69% [18.75%, 42.19%] | **12.50% [4.69%, 20.31%]** | +17.2pp | +56.2pp | 2.80 | 15.06 |
| `Arm_C_NL_Only_Blind_ZH` | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 25.00% [15.62%, 35.94%] | **17.19% [9.38%, 26.56%]** | +7.8pp | +25.0pp | 0.00 | 0.00 |
| `Arm_C_NL_Only_Blind_EN` | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 14.06% [6.25%, 23.44%] | **9.38% [3.12%, 17.19%]** | +4.7pp | +12.5pp | 0.00 | 0.00 |
| `Arm_D_NL_Plus_IO_RepairR3_ZH` | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 43.75% [31.25%, 56.25%] | **31.25% [20.31%, 42.19%]** | +12.5pp | +43.8pp | 1.97 | 11.77 |
| `Arm_D_NL_Plus_IO_RepairR3_EN` | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 35.94% [25.00%, 46.88%] | **25.00% [15.62%, 35.94%]** | +10.9pp | +25.0pp | 2.23 | 12.70 |

### Paired Bootstrap 95% CIs (`Unseen 8/8 Exec Pass@1`)
- **`Arm_D (NL+IO+Repair ZH)` - `Arm_B (IO-Only Repair R3)`**: `+18.75pp [+7.81pp, +31.25pp]`
- **`Arm_D (NL+IO+Repair EN)` - `Arm_B (IO-Only Repair R3)`**: `+12.50pp [+0.00pp, +23.44pp]`
- **`Arm_D (NL+IO+Repair ZH)` - `Arm_C (NL-Only Blind ZH)`**: `+14.06pp [+6.25pp, +23.44pp]`
- **`Arm_D (NL+IO+Repair EN)` - `Arm_C (NL-Only Blind EN)`**: `+15.62pp [+6.25pp, +26.56pp]`
- **`Arm_D (NL+IO+Repair ZH)` - `B0_LexicalNearestTrain`**: `+26.56pp [+14.06pp, +39.06pp]`
- **Cross-Lingual Parity (`Arm_D_ZH - Arm_D_EN`)**: `+6.25pp [-3.12pp, +15.62pp]`

---

## 3. Per-Family `Unseen 8/8 Exec Pass@1` (& `Prompt Pass`) Breakdown

| Controlled Arm | `ambig_numeric_branch` (Unseen / Prompt) | `multi_edit_string` (Unseen / Prompt) | `list_loop_and_dict` (Unseen / Prompt) | `anon_l3_composition` (Unseen / Prompt) |
| :--- | :---: | :---: | :---: | :---: |
| `B0_LexicalNearestTrain` | **0.0%** (37.5%) | **0.0%** (0.0%) | **6.2%** (18.8%) | **12.5%** (18.8%) |
| `Arm_A_IO_Only_Blind` | **0.0%** (0.0%) | **0.0%** (0.0%) | **6.2%** (12.5%) | **0.0%** (0.0%) |
| `Arm_B_IO_Only_RepairR3` | **0.0%** (56.2%) | **6.2%** (12.5%) | **37.5%** (43.8%) | **6.2%** (6.2%) |
| `Arm_C_NL_Only_Blind_ZH` | **18.8%** (43.8%) | **31.2%** (25.0%) | **18.8%** (31.2%) | **0.0%** (0.0%) |
| `Arm_C_NL_Only_Blind_EN` | **18.8%** (31.2%) | **6.2%** (6.2%) | **12.5%** (18.8%) | **0.0%** (0.0%) |
| `Arm_D_NL_Plus_IO_RepairR3_ZH` | **31.2%** (75.0%) | **43.8%** (37.5%) | **50.0%** (62.5%) | **0.0%** (0.0%) |
| `Arm_D_NL_Plus_IO_RepairR3_EN` | **25.0%** (50.0%) | **18.8%** (25.0%) | **43.8%** (56.2%) | **12.5%** (12.5%) |

---

## 4. Verbatim Side-by-Side Showcase (`Arm_B IO-Only` vs `Arm_C NL-Only` vs `Arm_D NL+IO+Repair`)

### Case #1: `S3_AMB_01` (`ambig_numeric_branch`)
- **ZH Spec**: 先求 x 减去 y 的差值，但返回值上限必须封顶为 10（一旦超出 10 则按 10 返回）。
- **EN Spec**: Cap the difference (x minus y) at an upper ceiling of 10 before returning it.
- **Small Prompt I/O**: `(7, 2) -> 5; (6, 4) -> 2; (9, 1) -> 8`
- **`Arm_B (IO-Only Repair R=3)`** (`prompt=3/3`, `unseen=4/8`, err: `in=(18, 3) -> pred=15 != gt=10`):
```python
def solve(x, y):
    if x == y:
        return x * 4
    return x - y
```
- **`Arm_C (NL-Only Blind ZH, 0 I/O)`** (`unseen=8/8`):
```python
def solve(x, y):
    t0 = x - y
    return min(t0, 10)
```
- **`Arm_D (NL + IO + Repair R=3)`** (`ZH unseen=8/8` in `r=0` | `EN unseen=8/8` in `r=0`):
```python
def solve(x, y):
    t0 = x - y
    return min(t0, 10)
```

### Case #2: `S3_AMB_02` (`ambig_numeric_branch`)
- **ZH Spec**: 若 x 与 y 相加之和严格超出 16 则封顶返回 16，未超过时原样返回两数总和。
- **EN Spec**: Return 16 whenever the sum of x and y strictly exceeds 16; otherwise yield their raw sum.
- **Small Prompt I/O**: `(4, 5) -> 9; (7, 3) -> 10; (6, 6) -> 12`
- **`Arm_B (IO-Only Repair R=3)`** (`prompt=2/3`, `unseen=3/8`, err: `in=(12, 9) -> pred=21 != gt=16`):
```python
def solve(x, y):
    if x == y:
        return x * 3
    return x + y
```
- **`Arm_C (NL-Only Blind ZH, 0 I/O)`** (`unseen=4/8`):
```python
def solve(x, y):
    t0 = x + y
    if x >= 16:
        return t0 + 4
    return t0
```
- **`Arm_D (NL + IO + Repair R=3)`** (`ZH unseen=8/8` in `r=0` | `EN unseen=8/8` in `r=0`):
```python
def solve(x, y):
    t0 = x + y
    return min(t0, 16)
```

### Case #3: `S3_AMB_09` (`ambig_numeric_branch`)
- **ZH Spec**: 将 x 与 y 汇总求和后，返回该总和对 10 取模所得的余数。
- **EN Spec**: Take the remainder modulo 10 after summing x and y together.
- **Small Prompt I/O**: `(3, 4) -> 7; (2, 6) -> 8; (1, 5) -> 6`
- **`Arm_B (IO-Only Repair R=3)`** (`prompt=3/3`, `unseen=1/8`, err: `in=(7, 8) -> pred=8 != gt=5`):
```python
def solve(x, y):
    t0 = x + y
    t1 = abs(t0)
    return min(t1, 8)
```
- **`Arm_C (NL-Only Blind ZH, 0 I/O)`** (`unseen=8/8`):
```python
def solve(x, y):
    t0 = x + y
    return t0 % 10
```
- **`Arm_D (NL + IO + Repair R=3)`** (`ZH unseen=8/8` in `r=0` | `EN unseen=8/8` in `r=1`):
```python
def solve(x, y):
    t0 = x + y
    return t0 % 10
```

### Case #4: `S3_STR_01` (`multi_edit_string`)
- **ZH Spec**: 将 x 首尾空白剔除并转为全小写之后，把内部所有空格悉数替换为下划线 '_' 返回。
- **EN Spec**: After outer spaces are trimmed from x and the text is lowercased, return it with spaces turned into underscores '_'.
- **Small Prompt I/O**: `('  Hello World  ', 'world') -> 'hello_world'; ('  Alpha Beta ', 'alpha') -> 'alpha_beta'; ('  data stream ', 'none') -> 'data_stream'`
- **`Arm_B (IO-Only Repair R=3)`** (`prompt=0/3`, `unseen=0/8`, err: `in=('  Delta Net  ', 'delta') -> pred='DELTA NET' != gt='delta_net'`):
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.replace(y, ' ')
    return t1.upper()
```
- **`Arm_C (NL-Only Blind ZH, 0 I/O)`** (`unseen=8/8`):
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.lower()
    t2 = t1.replace(' ', '_')
    return t2
```
- **`Arm_D (NL + IO + Repair R=3)`** (`ZH unseen=8/8` in `r=0` | `EN unseen=8/8` in `r=1`):
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.lower()
    t2 = t1.replace(' ', '_')
    return t2
```

### Case #5: `S3_STR_03` (`multi_edit_string`)
- **ZH Spec**: 抹去 x 头尾空白并转为小写字母后，在末尾直接拼接上后缀字符串 y 返回。
- **EN Spec**: Append suffix y to the end of x once x has been trimmed of outer spaces and converted to lowercase.
- **Small Prompt I/O**: `('  Hello World  ', 'world') -> 'hello worldworld'; ('  Alpha Beta ', 'alpha') -> 'alpha betaalpha'; ('  data stream ', 'none') -> 'data streamnone'`
- **`Arm_B (IO-Only Repair R=3)`** (`prompt=0/3`, `unseen=0/8`, err: `in=('  Delta Net  ', 'delta') -> pred='delta net' != gt='delta netdelta'`):
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.lower()
    if t1.endswith(y):
        return t1.upper()
    return t1
```
- **`Arm_C (NL-Only Blind ZH, 0 I/O)`** (`unseen=8/8`):
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.lower()
    return t1 + y
```
- **`Arm_D (NL + IO + Repair R=3)`** (`ZH unseen=8/8` in `r=0` | `EN unseen=8/8` in `r=0`):
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.lower()
    return t1 + y
```

### Case #6: `S3_STR_05` (`multi_edit_string`)
- **ZH Spec**: 去除 x 首尾空白并将其中出现的分隔符 y 替换为下划线 '_'，最终以全小写返回。
- **EN Spec**: Return the lowercased string obtained by trimming outer spaces from x and substituting delimiter y with '_'.
- **Small Prompt I/O**: `('  Hello-World  ', '-') -> 'hello_world'; ('  Clean text  ', ' ') -> 'clean_text'; ('  key:Val:1 ', ':') -> 'key_val_1'`
- **`Arm_B (IO-Only Repair R=3)`** (`prompt=0/3`, `unseen=0/8`, err: `in=('  one-two-three ', '-') -> pred='ONE_TWO_THREE' != gt='one_two_three'`):
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.replace(y, '_')
    return t1.upper()
```
- **`Arm_C (NL-Only Blind ZH, 0 I/O)`** (`unseen=8/8`):
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.lower()
    t2 = t1.replace(y, '_')
    return t2
```
- **`Arm_D (NL + IO + Repair R=3)`** (`ZH unseen=8/8` in `r=0` | `EN unseen=8/8` in `r=0`):
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.lower()
    t2 = t1.replace(y, '_')
    return t2
```

### Case #7: `S3_LDC_01` (`list_loop_and_dict`)
- **ZH Spec**: 遍历整数列表 x，仅将严格大于阈值 y 的元素累加求和并返回总和。
- **EN Spec**: Iterate through list x and accumulate the sum of elements strictly exceeding y.
- **Small Prompt I/O**: `([1, 5, 2, 8, 4], 4) -> 13; ([10, -2, 6, 3], 5) -> 16; ([2, 2, 7, 1], 2) -> 7`
- **`Arm_B (IO-Only Repair R=3)`** (`prompt=1/3`, `unseen=1/8`, err: `in=([12, -5, 0, 7, 7], 7) -> pred=22 != gt=12`):
```python
def solve(x, y):
    t0 = sorted(x)
    t1 = t0[:y]
    t2 = sum(t1)
    return t2 + 1
```
- **`Arm_C (NL-Only Blind ZH, 0 I/O)`** (`unseen=8/8`):
```python
def solve(x, y):
    t0 = 0
    for t1 in x:
        if t1 > y:
            t0 += t1
    return t0
```
- **`Arm_D (NL + IO + Repair R=3)`** (`ZH unseen=8/8` in `r=0` | `EN unseen=8/8` in `r=0`):
```python
def solve(x, y):
    t0 = 0
    for t1 in x:
        if t1 > y:
            t0 += t1
    return t0
```

### Case #8: `S3_LDC_03` (`list_loop_and_dict`)
- **ZH Spec**: 在列表 x 中逐个排查，把所有严格小于 y 的数值汇总相加返回。
- **EN Spec**: Traverse list x and sum only those elements strictly smaller than y.
- **Small Prompt I/O**: `([1, 5, 2, 8, 4], 4) -> 3; ([10, -2, 6, 3], 5) -> 1; ([2, 2, 7, 1], 2) -> 1`
- **`Arm_B (IO-Only Repair R=3)`** (`prompt=1/3`, `unseen=4/8`, err: `in=([3, 9, 1, 6, 4, 8], 5) -> pred=3 != gt=8`):
```python
def solve(x, y):
    t0 = 0
    for t1 in x:
        if t1 < y:
            t0 += 1
    return t0
```
- **`Arm_C (NL-Only Blind ZH, 0 I/O)`** (`unseen=0/8`):
```python
def solve(x, y):
    if x in y:
        t0 = x - y
        return t0 * 2
    return 0
```
- **`Arm_D (NL + IO + Repair R=3)`** (`ZH unseen=8/8` in `r=1` | `EN unseen=8/8` in `r=0`):
```python
def solve(x, y):
    t0 = 0
    for t1 in x:
        if t1 < y:
            t0 += t1
    return t0
```

### Case #9: `S3_LDC_09` (`list_loop_and_dict`)
- **ZH Spec**: 在整数字典 x 中读取键 y（若键缺失则以 0 兜底），并将取出的数值翻倍乘 2 返回。
- **EN Spec**: Fetch integer key y from dictionary x defaulting to 0 when absent, then return twice that value.
- **Small Prompt I/O**: `({'a': 4, 'b': 9}, 'a') -> 8; ({'a': 4, 'b': 9}, 'z') -> 0; ({'score': 10, 'bonus': 5}, 'bonus') -> 10`
- **`Arm_B (IO-Only Repair R=3)`** (`prompt=1/3`, `unseen=4/8`, err: `in=({'a': 6, 'b': 2, 'c': 11}, 'c') -> pred=33 != gt=22`):
```python
def solve(x, y):
    t0 = x.get(y, 0)
    return t0 * 3
```
- **`Arm_C (NL-Only Blind ZH, 0 I/O)`** (`unseen=8/8`):
```python
def solve(x, y):
    t0 = x.get(y, 0)
    return t0 * 2
```
- **`Arm_D (NL + IO + Repair R=3)`** (`ZH unseen=8/8` in `r=0` | `EN unseen=8/8` in `r=0`):
```python
def solve(x, y):
    t0 = x.get(y, 0)
    return t0 * 2
```

---

## 5. Honest Residual Failure Cases

### Failure #1: `S3_AMB_03` (`ambig_numeric_branch`, `Arm_D_NL_Plus_IO_RepairR3_ZH`, `prompt=0/2`, `unseen=5/8`)
- **ZH Spec**: 从 x 的两倍里扣去 y，若所得差值为负数则按保底值 0 返回。
- **EN Spec**: Subtract y from twice x, clamping any negative outcome up to a minimum floor of 0.
- **First Unseen Grading Error**: `in=(6, 4) -> pred=0 != gt=8`
- **Generated Candidate**:
```python
def solve(x, y):
    t0 = x * 0
    t1 = t0 - y
    return max(t1, 0)
```
- **Ground Truth**:
```python
def solve(x, y):
    t0 = x * 2
    t1 = t0 - y
    return max(t1, 0)
```

### Failure #2: `S3_AMB_04` (`ambig_numeric_branch`, `Arm_D_NL_Plus_IO_RepairR3_ZH`, `prompt=3/3`, `unseen=0/8`)
- **ZH Spec**: 把 x 与 y 相加求和；只要 x 达到或超过 8，就在该总和之上额外奖励 4。
- **EN Spec**: Add x and y together, granting an extra bonus of 4 provided that x is at least 8.
- **First Unseen Grading Error**: `in=(8, 2) -> pred=8 != gt=14`
- **Generated Candidate**:
```python
def solve(x, y):
    t0 = x + y
    return min(t0, 8)
```
- **Ground Truth**:
```python
def solve(x, y):
    t0 = x + y
    if x >= 8:
        return t0 + 4
    return t0
```

### Failure #3: `S3_AMB_05` (`ambig_numeric_branch`, `Arm_D_NL_Plus_IO_RepairR3_ZH`, `prompt=2/2`, `unseen=3/8`)
- **ZH Spec**: 当 x 为偶数（对 2 取模为 0）时先将 x 整除 2 折半再加上 y；若 x 为奇数则直接返回 x 加 y。
- **EN Spec**: Halve x via integer division by 2 before adding y whenever x is even; for odd x, return x plus y.
- **First Unseen Grading Error**: `in=(5, 3) -> pred=5 != gt=8`
- **Generated Candidate**:
```python
def solve(x, y):
    t0 = x // 2
    t1 = t0 + y
    return max(t1, 0)
```
- **Ground Truth**:
```python
def solve(x, y):
    t0 = x % 2
    if t0 == 0:
        t1 = x // 2
        return t1 + y
    return x + y
```

### Failure #4: `S3_AMB_06` (`ambig_numeric_branch`, `Arm_D_NL_Plus_IO_RepairR3_ZH`, `prompt=2/2`, `unseen=0/8`)
- **ZH Spec**: 先计算 x 乘以 y 的积，随后从中扣掉一个 x 并返回。
- **EN Spec**: Deduct x from the product of x and y, returning what remains.
- **First Unseen Grading Error**: `in=(3, 5) -> pred=3 != gt=12`
- **Generated Candidate**:
```python
def solve(x, y):
    t0 = 0
    return x
```
- **Ground Truth**:
```python
def solve(x, y):
    t0 = x * y
    return t0 - x
```
