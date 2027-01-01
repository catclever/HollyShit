# Step-1 0-CU Goal-Conditioned Multi-Step Synthesis & Hardening Report (`#141`)

- **Device**: `cpu` (`0 CU`, `HF_HUB_OFFLINE=1`)
- **Seed**: `42`
- **Protocol**: `UniversalAnchorSpec(4 x 256-D = 1024-D, max_beat_tokens=20, unit_sphere_per_slot=True)`
- **Total Wall Time**: `912.0s`

## Executive Scorecard

| Sub-Check | Verdict | Headline Result |
|---|---|---|
| **1A: L0 Op-Arity Mask (`Real stdlib+HollyShit`, 665 beats)** | `PASS` | Raw NonAR-LB Syntax `99.85%`, Guarded Syntax `100.00%`, Scope `100.00%` (vs Unconstrained `95.49%`) |
| **1B: Balanced Gate-2 (`VA01..VA08`, 160 pairs)** | `PASS` | Arm 2B Exec Pass@1 `80.62%` vs Arm 2A `51.56%` (`+29.06pp [+21.56, +35.62]`), Pair-Both `76.25%` |
| **1C-L1: Multi-Step Pure-L1 Synthesis (8 unseen tests)** | `REPORTED` | Full Step-1: Syntax `100.00%`, Scope `100.00%`, **Pass@1 `4.69%`**, **Pass@4 `10.94%`** (vs AST-Only Pass@1 `0.00%`, B0 `0.00%`) |
| **1C-L3Comp: Anonymized `fn_01..fn_24` Synthesis (8 unseen tests)** | `REPORTED` | Full Step-1: Syntax `100.00%`, **Pass@1 `3.12%`**, **Pass@4 `4.69%`** (vs No-L3 Pass@1 `0.00%`, AST-Only Pass@1 `6.25%`) |

---

## Sub-Check 1A: L0 Op-Arity Masking on Real `stdlib + HollyShit` (`665` beats)

- File-disjoint audit: `file_overlap=0`, `n_single_beats=665`, `n_rollout_beats=528`

### Single-Step Next-Beat Evaluation

| Arm | Syntax Valid [95% CI] | Scope Valid [95% CI] | Adj-Str Artifact | `LineCopyTrap` | Exact | Token F1 | Guard Trigger % |
|---|---|---|---|---|---|---|---|
| `Arm_1C_Unconstrained` | 95.49% [93.98, 96.99] | 95.34% [93.83, 96.99] | 0.45% | 9.92% | 8.57% | 28.03% | 0.00% |
| `Arm_1C_Plus_ArityMasked_RawLB` | 99.85% [99.55, 100.00] | 99.70% [99.25, 100.00] | 0.00% | 9.92% | 8.57% | 28.05% | 0.00% |
| `Arm_1C_Plus_ArityMasked_Guarded` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 0.00% | 9.92% | 8.57% | 28.27% | 1.05% |

### 4-Step Blind Rollout Evaluation

| Arm (Blind Rollout) | Syntax Valid [95% CI] | Scope Valid [95% CI] | Adj-Str Artifact | `LineCopyTrap` | Token F1 | Guard Trigger % |
|---|---|---|---|---|---|---|
| `Arm_1C_Unconstrained` | 97.35% [96.02, 98.67] | 97.35% [96.02, 98.67] | 0.00% | 17.99% | 23.05% | 0.00% |
| `Arm_1C_Plus_ArityMasked_RawLB` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 0.00% | 17.99% | 22.85% | 0.00% |
| `Arm_1C_Plus_ArityMasked_Guarded` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 0.00% | 17.99% | 23.04% | 0.38% |

- **Paired Deltas (`1C+_RawLB - 1C`)**: Syntax `+4.36pp [+2.86, +5.86]`, Scope `+4.36pp [+2.86, +5.86]`
- **Paired Deltas (`1C+_Guarded - 1C`)**: Syntax `+4.51pp [+3.01, +6.17]`, Scope `+4.66pp [+3.01, +6.17]`

### 1A Verbatim Side-by-Side Decoded Examples (`Arm 1C` Broken vs `Arm 1C+` Fixed)

| Source Function | GT Next Line | `Arm 1C (Unconstrained)` | `Arm 1C+ (Raw NonAR-LB)` | `Arm 1C+ (Guarded)` | Guard? |
|---|---|---|---|---|---|
| `pdb.py::_help_message_from_doc` | `prefix = ''` | `return =` | `v_new = None` | `v_new = None` | `False` |
| `reprlib.py::repr_dict` | `return ''` | `self = + +` | `v_new = '' + 1` | `v_new = '' + 1` | `False` |
| `locale.py::delocalize` | `dd = conv['']` | `__ghost_ptr_4('')` | `__ghost_ptr_4('')` | `str('')` | `True` |
| `ipaddress.py::compare_networks` | `return 1` | `v_new = len(:)` | `v_new = len(self)` | `v_new = len(self)` | `False` |
| `textwrap.py::dedent` | `pass` | `if indent <:` | `if indent < 0:` | `if indent < 0:` | `False` |
| `textwrap.py::dedent` | `if margin:` | `if re::` | `if re < 0:` | `if re < 0:` | `False` |
| `linecache.py::lazycache` | `return False` | `v_new = [])` | `v_new = set()` | `v_new = set()` | `False` |
| `linecache.py::lazycache` | `return True` | `v_new = [])` | `v_new = module_globals()` | `v_new = module_globals()` | `False` |
| `_pylong.py::int_to_decimal_string` | `sign = ''` | `if pow10_cache is not:` | `if pow10_cache is not None:` | `if pow10_cache is not None:` | `False` |
| `dis.py::_disassemble_bytes` | `lineno_width = 0` | `v_new = file(:)` | `v_new = file(show_lineno)` | `v_new = file(show_lineno)` | `False` |
| `pdb.py::_help_message_from_doc` | `prefix = ''` | `return '' ''` | `formatted = ''` | `formatted = ''` | `False` |
| `pdb.py::lookupmodule` | `return filename` | `return '' ''` | `v_new = ''` | `v_new = ''` | `False` |
| `tempfile.py::_sanitize_params` | `if dir is None:` | `return '' ''` | `v_new = ''` | `v_new = ''` | `False` |

---

## Sub-Check 1B: Balanced Gate-2 (`40` Balanced Train Templates -> Untouched `VA01..VA08`)

- **Anti-Cheat Audit**: `train_templates=40` (`900` pairs), `val_templates=8` (`160` pairs = `320` programs), `template_overlap=0` (`#076`), `val_min_lexical_overlap=1.000` (`#080`), `inference_sandbox_calls=0`

| Arm | Branch Acc [95% CI] | Strict Pair-Both-Right [95% CI] | Sandbox Exec Pass@1 [95% CI] |
|---|---|---|---|
| `Arm_2A_AST_Only_Balanced` | 50.00% [44.69, 55.62] | 0.00% [0.00, 0.00] | 51.56% [46.25, 57.19] |
| `Arm_2B_ExecState_Grounding_Balanced` | 80.62% [76.25, 85.00] | 76.25% [70.00, 83.12] | 80.62% [76.25, 85.00] |

- **Paired Deltas (`2B - 2A`)**: Branch `+30.63pp [+23.12, +37.50]`, Pair-Both `+76.25pp [+70.00, +83.12]`, **Exec Pass@1 `+29.06pp [+21.56, +35.62]`**

### Per-Template Accuracy on Untouched Held-Out `VA01..VA08`

| Template | `Arm 2A (AST-Only)` | `Arm 2B (+Exec-State Grounding)` |
|---|---|---|
| `VA01` | 50.0% | **100.0%** |
| `VA02` | 50.0% | **100.0%** |
| `VA03` | 50.0% | **0.0%** |
| `VA04` | 50.0% | **45.0%** |
| `VA05` | 50.0% | **100.0%** |
| `VA06` | 50.0% | **100.0%** |
| `VA07` | 50.0% | **100.0%** |
| `VA08` | 50.0% | **100.0%** |

### Concrete `VA01` & `VA05` Verbatim Predictions (`Arm 2B`, 0 Inference Sandbox Calls)

- **`VA01` (`VA01_pair_000`)**:
  - [PASS] `a = 1; b = 10; c = b - a; c -= 1; d = c + 2; if d > 0:` -> GT `TRUE` (`res = a + d`) | Pred `TRUE` (`res = a + d`)
  - [PASS] `a = 10; b = 1; c = b - a; c -= 1; d = c + 2; if d > 0:` -> GT `FALSE` (`res = b - d`) | Pred `FALSE` (`res = b - d`)
- **`VA01` (`VA01_pair_001`)**:
  - [PASS] `a = 0; b = 4; c = b - a; c -= 1; d = c + 2; if d > 0:` -> GT `TRUE` (`res = a + d`) | Pred `TRUE` (`res = a + d`)
  - [PASS] `a = 4; b = 0; c = b - a; c -= 1; d = c + 2; if d > 0:` -> GT `FALSE` (`res = b - d`) | Pred `FALSE` (`res = b - d`)
- **`VA05` (`VA05_pair_000`)**:
  - [PASS] `a = 9; b = 6; c = a + b; d = c // 2; e = a - d; if e >= 0:` -> GT `TRUE` (`res = a - d`) | Pred `TRUE` (`res = a - d`)
  - [PASS] `a = 6; b = 9; c = a + b; d = c // 2; e = a - d; if e >= 0:` -> GT `FALSE` (`res = b + d`) | Pred `FALSE` (`res = b + d`)
- **`VA05` (`VA05_pair_001`)**:
  - [PASS] `a = 6; b = 0; c = a + b; d = c // 2; e = a - d; if e >= 0:` -> GT `TRUE` (`res = a - d`) | Pred `TRUE` (`res = a - d`)
  - [PASS] `a = 0; b = 6; c = a + b; d = c // 2; e = a - d; if e >= 0:` -> GT `FALSE` (`res = b + d`) | Pred `FALSE` (`res = b + d`)

---

## Sub-Check 1C-L1: Multi-Step Pure-L1 Goal-Conditioned Synthesis (`2–5` Statements)

- **Anti-Cheat Audit**: `n_train=405`, `n_val=64`, `prompt_io=4`, `unseen_grade_inputs=8`, `ast_overlap=0`, `io_overlap=0`, `prompt_grade_input_overlap=0`, `inference_sandbox_calls=0`

| Arm | Function Syntax [95% CI] | Function Scope [95% CI] | **Exec Pass@1 [95% CI]** | **Exec Pass@4 [95% CI]** | `K=4` Diversity | Guard % |
|---|---|---|---|---|---|---|
| `B0_RandomArityLegal` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 100.0% | N/A |
| `Arm_ASTOnly_NoExec` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 0.00% [0.00, 0.00] | 1.56% [0.00, 4.69] | 100.0% | 4.96% |
| `Arm_Full_Step1` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 4.69% [0.00, 10.94] | 10.94% [4.69, 18.75] | 99.6% | 6.74% |

- **Paired Delta (`Full - ASTOnly`)**: Pass@1 `+4.69pp [+0.00, +10.94]`, Pass@4 `+9.38pp [+3.12, +17.19]`
- **Per-Family Pass@1 / Pass@4 (`Arm_Full_Step1`)**: `abs_4step`: 0.0% / 0.0%, `arith_3step`: 4.8% / 4.8%, `arith_4step`: 0.0% / 11.1%, `branch_4step`: 0.0% / 20.0%, `clamp_cond_5step`: 11.1% / 16.7%

---

## Sub-Check 1C-L3Comp: Cross-Repo Anonymized L3 Compositional Synthesis (`fn_01..fn_24`)

- **Anti-Cheat Audit**: `Repo_Train=76` -> `Repo_HeldOut=24` (`fn_01..fn_24`, 0% naming hints), `train_tasks=420`, `val_tasks=64`, `repo_fn_overlap=0`, `io_overlap=0`, `prompt_grade_input_overlap=0`, `inference_sandbox_calls=0`
- **L3 Cartridge Policy**: Frozen Universal Trunk + 5-shot L3 Cartridge Row Tuning (#138 Gate-3)

| Arm | Function Syntax [95% CI] | Function Scope [95% CI] | **Exec Pass@1 [95% CI]** | **Exec Pass@4 [95% CI]** | `K=4` Diversity | Guard % |
|---|---|---|---|---|---|---|
| `B0_RandomArityLegal` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 100.0% | N/A |
| `Arm_NoL3_Cartridge` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 98.0% | 0.63% |
| `Arm_ASTOnly_NoExec` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 6.25% [1.56, 12.50] | 6.25% [1.56, 12.50] | 94.1% | 0.98% |
| `Arm_Full_Step1` | 100.00% [100.00, 100.00] | 100.00% [100.00, 100.00] | 3.12% [0.00, 7.81] | 4.69% [0.00, 10.94] | 96.9% | 2.49% |

- **Paired Deltas**: `Full - NoL3` Pass@1 `+3.12pp [+0.00, +7.81]`, Pass@4 `+4.69pp [+0.00, +10.94]`; `Full - ASTOnly` Pass@1 `-3.12pp [-7.81, +0.00]`, Pass@4 `-1.56pp [-4.69, +0.00]`
- **Per-Family Pass@1 / Pass@4 (`Arm_Full_Step1`)**: `l3_plus_l1`: 2.8% / 5.6%, `l3_plus_l1_l1`: 7.1% / 7.1%, `l3_plus_l3`: 0.0% / 0.0%

---

## Verbatim Qualitative Code Showcase (Sub-Check 1C — `Arm_Full_Step1`, 0 Inference Sandbox Calls)

### Succeeded Multi-Line Synthesized Functions (7 Verbatim Examples)

#### Success #1: `Bench-1C-L1` / `L1_0399` (`arith_3step`) — **Pass@1** (`unique_k4=4/4`)
- **Goal Prompt I/O (4 examples)**: `(6, 2)->7, (3, 7)->22, (5, 4)->13, (2, 8)->25`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = y * 3
    t1 = t0 + 1
    return t1
```
- **Generated Top-1 Function**:
```python
def solve(x, y):
    t0 = y * 3
    t1 = t0 + 1
    return t1
```
- **Unseen 8-Case Sandbox Verdict**: `PASS (8/8 unseen test inputs matched)`

#### Success #2: `Bench-1C-L1` / `L1_0046` (`clamp_cond_5step`) — **Pass@1** (`unique_k4=4/4`)
- **Goal Prompt I/O (4 examples)**: `(6, 2)->-1, (3, 7)->1, (5, 4)->-1, (2, 8)->2`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = y - 5
    if t0 < 0:
        t0 = 0
    t1 = t0 - 1
    return t1
```
- **Generated Top-1 Function**:
```python
def solve(x, y):
    t0 = y - 5
    if t0 < 0:
        t0 = 0
    t1 = t0 - 1
    return t1
```
- **Unseen 8-Case Sandbox Verdict**: `PASS (8/8 unseen test inputs matched)`

#### Success #3: `Bench-1C-L1` / `L1_0275` (`branch_4step`) — **Pass@4 (recovered by K=4 mode)** (`unique_k4=4/4`)
- **Goal Prompt I/O (4 examples)**: `(6, 2)->8, (3, 7)->6, (5, 4)->7, (2, 8)->7`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = x - y
    if x >= y:
        return x + 2
    return y - 1
```
- **Generated Top-1 Function**:
```python
def solve(x, y):
    t0 = x // 2
    t1 = t0 + 2
    t2 = t1 + 3
    return t2
```
- **Generated Pass@4 Winning Trajectory Function**:
```python
def solve(x, y):
    t0 = x - y
    if x >= y:
        return x + 2
    return y - 1
```
- **Unseen 8-Case Sandbox Verdict**: Top-1 `1/8` (`Output mismatch on (9, 3): pred=9 != gt=11`); Pass@4 trajectory `PASS (8/8 unseen test inputs matched)`

#### Success #4: `Bench-1C-L1` / `L1_0060` (`arith_4step`) — **Pass@4 (recovered by K=4 mode)** (`unique_k4=4/4`)
- **Goal Prompt I/O (4 examples)**: `(6, 2)->13, (3, 7)->20, (5, 4)->16, (2, 8)->21`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = y * 2
    t1 = t0 + x
    t2 = t1 + 3
    return t2
```
- **Generated Top-1 Function**:
```python
def solve(x, y):
    t0 = x + y
    t1 = t0 + 1
    t2 = t1 + y
    return t2
```
- **Generated Pass@4 Winning Trajectory Function**:
```python
def solve(x, y):
    t0 = y * 2
    t1 = t0 + x
    t2 = t1 + 3
    return t2
```
- **Unseen 8-Case Sandbox Verdict**: Top-1 `0/8` (`Output mismatch on (9, 3): pred=16 != gt=18`); Pass@4 trajectory `PASS (8/8 unseen test inputs matched)`

#### Success #5: `Bench-1C-L3Comp` / `L3VA_0012` (`l3_plus_l1`) — **Pass@1** (`unique_k4=4/4`)
- **Goal Prompt I/O (4 examples)**: `(9, 3)->0, (4, 10)->-8, (7, 2)->0, (5, 8)->-5`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = fn_14(y, x)
    t1 = t0 - y
    return t1
```
- **Generated Top-1 Function**:
```python
def solve(x, y):
    t0 = fn_14(y, x)
    t1 = t0 - y
    return t1
```
- **Unseen 8-Case Sandbox Verdict**: `PASS (8/8 unseen test inputs matched)`

#### Success #6: `Bench-1C-L3Comp` / `L3VA_0043` (`l3_plus_l1_l1`) — **Pass@1** (`unique_k4=4/4`)
- **Goal Prompt I/O (4 examples)**: `(9, 3)->7.5, (4, 10)->-5.428571428571429, (7, 2)->6.555555555555555, (5, 8)->-2.230769230769231`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = fn_10(x, y)
    t1 = t0 - y
    t2 = t1 + x
    return t2
```
- **Generated Top-1 Function**:
```python
def solve(x, y):
    t0 = fn_10(x, y)
    t1 = t0 - y
    t2 = t1 + x
    return t2
```
- **Unseen 8-Case Sandbox Verdict**: `PASS (8/8 unseen test inputs matched)`

#### Success #7: `Bench-1C-L3Comp` / `L3VA_0004` (`l3_plus_l1`) — **Pass@4 (recovered by K=4 mode)** (`unique_k4=3/4`)
- **Goal Prompt I/O (4 examples)**: `(9, 3)->-1.3333333333333335, (4, 10)->3.0, (7, 2)->-1.4285714285714286, (5, 8)->1.2000000000000002`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = fn_23(y, x)
    t1 = t0 - 2
    return t1
```
- **Generated Top-1 Function**:
```python
def solve(x, y):
    t0 = fn_06(x, y)
    t1 = fn_20(y, t0)
    return t1
```
- **Generated Pass@4 Winning Trajectory Function**:
```python
def solve(x, y):
    t0 = fn_23(y, x)
    t1 = t0 - 2
    return t1
```
- **Unseen 8-Case Sandbox Verdict**: Top-1 `0/8` (`Output mismatch on (11, 4): pred=-97 != gt=-1.2727272727272727`); Pass@4 trajectory `PASS (8/8 unseen test inputs matched)`

### Failed Multi-Line Synthesized Functions (6 Verbatim Examples — Honest Failure Analysis)

#### Failure #1: `Bench-1C-L1` / `L1_0077` (`arith_3step`) — **FAIL@4** (`unique_k4=4/4`)
- **Goal Prompt I/O (4 examples)**: `(6, 2)->2, (3, 7)->-6, (5, 4)->-1, (2, 8)->-8`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = y + 2
    t1 = x - t0
    return t1
```
- **Generated Top-1 Function**:
```python
def solve(x, y):
    t0 = x - y
    if t0 > 3:
        t0 = 3
    t1 = t0 - 2
    return t1
```
- **Unseen 8-Case Sandbox Failure Reason**: Top-1 passed `6/8` — `Output mismatch on (9, 3): pred=1 != gt=4`

#### Failure #2: `Bench-1C-L1` / `L1_0080` (`branch_4step`) — **FAIL@4** (`unique_k4=4/4`)
- **Goal Prompt I/O (4 examples)**: `(6, 2)->4, (3, 7)->4, (5, 4)->6, (2, 8)->16`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = x % 2
    if t0 == 0:
        return y * 2
    return x + 1
```
- **Generated Top-1 Function**:
```python
def solve(x, y):
    t0 = x - y
    if t0 < 0:
        t0 = -t0
    t1 = t0 + y
    return t1
```
- **Unseen 8-Case Sandbox Failure Reason**: Top-1 passed `0/8` — `Output mismatch on (9, 3): pred=9 != gt=10`

#### Failure #3: `Bench-1C-L1` / `L1_0139` (`arith_4step`) — **FAIL@4** (`unique_k4=4/4`)
- **Goal Prompt I/O (4 examples)**: `(6, 2)->-2, (3, 7)->-1, (5, 4)->-2, (2, 8)->0`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = x // 2
    t1 = t0 + 1
    t2 = t1 - x
    return t2
```
- **Generated Top-1 Function**:
```python
def solve(x, y):
    t0 = x - 5
    if t0 < 0:
        t0 = -t0
    t1 = t0 - 2
    return t1
```
- **Unseen 8-Case Sandbox Failure Reason**: Top-1 passed `1/8` — `Output mismatch on (9, 3): pred=2 != gt=-4`

#### Failure #4: `Bench-1C-L3Comp` / `L3VA_0001` (`l3_plus_l1`) — **FAIL@4** (`unique_k4=4/4`)
- **Goal Prompt I/O (4 examples)**: `(9, 3)->24, (4, 10)->2, (7, 2)->18, (5, 8)->26`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = fn_24(x, y)
    t1 = t0 + x
    return t1
```
- **Generated Top-1 Function**:
```python
def solve(x, y):
    t0 = fn_24(x, y)
    t1 = fn_21(y, t0)
    return t1
```
- **Unseen 8-Case Sandbox Failure Reason**: Top-1 passed `0/8` — `Output mismatch on (11, 4): pred=-72 != gt=30`

#### Failure #5: `Bench-1C-L3Comp` / `L3VA_0037` (`l3_plus_l1_l1`) — **FAIL@4** (`unique_k4=4/4`)
- **Goal Prompt I/O (4 examples)**: `(9, 3)->8, (4, 10)->3, (7, 2)->7, (5, 8)->3`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = fn_01(y, x)
    t1 = t0 + 3
    t2 = t1 - 1
    return t2
```
- **Generated Top-1 Function**:
```python
def solve(x, y):
    t0 = fn_13(x, y)
    t1 = t0 - 2
    return t1
```
- **Unseen 8-Case Sandbox Failure Reason**: Top-1 passed `2/8` — `Output mismatch on (11, 4): pred=7 != gt=9`

#### Failure #6: `Bench-1C-L3Comp` / `L3VA_0051` (`l3_plus_l3`) — **FAIL@4** (`unique_k4=4/4`)
- **Goal Prompt I/O (4 examples)**: `(9, 3)->531, (4, 10)->332, (7, 2)->273, (5, 8)->395`
- **GT Reference Function**:
```python
def solve(x, y):
    t0 = fn_08(x, y)
    t1 = fn_17(t0, x)
    return t1
```
- **Generated Top-1 Function**:
```python
def solve(x, y):
    t0 = fn_15(x, y)
    t1 = fn_13(y, t0)
    return t1
```
- **Unseen 8-Case Sandbox Failure Reason**: Top-1 passed `0/8` — `Output mismatch on (11, 4): pred=15 != gt=913`
