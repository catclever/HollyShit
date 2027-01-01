# Step-2B 0-CU Rich Multi-Type L0 Compiler & Automated `RepoCartridgeScanner` Report (`#144`)

- **Device**: `cpu` | **Seed**: `42` | **Total Wall Time**: `524.82s` (`0 CU`, `HF_HUB_OFFLINE=1`)
- **Universal Geometry**: `UniversalAnchorSpec(num_slots=4, slot_dim=256, max_beat_tokens=20, unit_sphere_per_slot=True)`
- **Boundary Invariant**: `0` edits and `0` reverse imports in `model/` or `training/` (`GatedDeltaNetStreamV6`, `MPSafeLayerNorm`, `_fp32_guard` reused strictly one-way).

---

## 1. Sub-Check 2B-1: Rich-Type Real Corpus Coverage & Arity-Masked Non-AR Soundness

- **File-Disjoint Split**: `0` overlapping files across `247` real `stdlib + HollyShit` `.py` files.
- **Lossless 4-Slot Function Coverage**: `#138` v1 `606` -> `#144` v2 Rich `872` (**`1.44x`**).
- **Lossless 4-Slot Real Beat Coverage**: `#138` v1 `3377` -> `#144` v2 Rich `4893` (**`+1516` real beats, `1.45x`**).
- **Rich Beat Category Distribution**: `{'dict': 46, 'list': 94, 'loop_or_block': 2908, 'scalar_or_call': 1770, 'str': 75}`

| Arm (`Unseen Real Val Files`) | Single-Step Syntax Valid | Single-Step Scope Valid | Single-Step Token-F1 | 4-Step Rollout Syntax | 4-Step Rollout Scope | Whole-Fn Indentation Valid | Guard Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Arm_Unconstrained_SlotSnap` | 96.88% [95.68%, 97.96%] | 96.76% [95.56%, 97.84%] | 24.55% [22.02%, 27.08%] | 96.77% [95.04%, 98.28%] | 96.55% [94.83%, 98.06%] | 22.41% [15.52%, 29.31%] | 0.00% |
| `Arm_RichArityMask_RawNonAR` | 99.88% [99.64%, 100.00%] | 99.88% [99.64%, 100.00%] | 21.05% [18.84%, 23.27%] | 100.00% [100.00%, 100.00%] | 99.57% [98.92%, 100.00%] | 85.34% [78.45%, 91.38%] | 0.00% |
| `Arm_RichArityMask_GuardedNonAR` | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 21.35% [19.15%, 23.62%] | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 85.34% [78.45%, 91.38%] | 0.96% |

---

## 2. Sub-Check 2B-2: `RepoCartridgeScanner` Automated Multi-Type Repo Mounting (`M = 24`)

- **Held-Out Multi-Type Repo (`fn_01..fn_24`)**: `11` real Python `stdlib` pure helpers (`bisect.py`, `string.py`, `calendar.py`, `difflib.py`, `_pydatetime.py`) + `13` unseen `str`/`list`/`dict` domain helpers (`0` I/O overlap with `Repo_Rich_Train`, `posixpath.py` auto-filtered `20` OS-stateful defs).
- **5-Shot Frozen-Trunk Mounting Wall Time**: `0.128s` | **`.pt` `weights_only=True` Reload Max Diff**: `0.00e+00` (`177840` bytes).
- **Inferred Multi-Type Signatures**: `{'(dict[str,int],str)->int': 2, '(dict[str,str],str)->str': 1, '(int)->bool': 1, '(int)->int': 1, '(int,int)->float': 1, '(int,int)->int': 4, '(int,int)->list[int]': 1, '(int,int)->str': 1, '(list[int],int)->int': 5, '(list[int],int)->list[int]': 1, '(str,int)->str': 2, '(str,str)->str': 4}`

| Cartridge Arm (`fn_01..fn_24`, Disjoint Query Shots) | Function R@1 | Function R@3 | Function R@5 | MRR | Asymmetric / Typed ArgOrder |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Arm_NameOnly` | 6.94% [3.47%, 11.11%] | 16.67% [11.11%, 22.22%] | 24.31% [18.06%, 31.25%] | 0.1819 | 92.36% [88.19%, 96.53%] |
| `Arm_0Shot_RichBodyAST` | 51.39% [43.75%, 59.72%] | 68.06% [60.42%, 75.69%] | 74.31% [66.67%, 81.94%] | 0.6214 | 84.72% [78.47%, 90.28%] |
| `Arm_AutoScanner_5Shot` | 93.75% [89.58%, 97.22%] | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 0.9688 | 100.00% [100.00%, 100.00%] |
| `Arm_AutoScanner_5Shot_ReloadedPT` | 93.75% [89.58%, 97.22%] | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 0.9688 | 100.00% [100.00%, 100.00%] |

- **Paired Delta (`5-Shot AutoScanner - 0-Shot RichBodyAST` R@1)**: `+42.36pp [+33.33pp, +50.69pp]`
- **Paired Delta (`0-Shot RichBodyAST - NameOnly` R@1)**: `+44.44pp [+35.42pp, +54.17pp]`

---

## 3. Sub-Check 2B-3: Multi-Type + Bounded-Loop + Auto-Scanned L3 Synthesis & Repair (`64` Unseen Tasks)

- **Strict Anti-Cheat Isolation**: `0` unseen grading sandbox calls during synthesis/repair; `l1_template_overlap = 0`, `io_overlap = 0`.

| Controlled Synthesis Arm | Syntax Valid | Scope Valid | Prompt `4/4` Pass | **Unseen `8/8` Exec Pass@1** | `str_tasks` | `list_for_loop_tasks` | `dict_tasks` | `auto_l3_rich_tasks` | Mean Rounds | Mean Prompt Evals |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Arm_0_Blind_Top1` | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 21.88% [12.50%, 32.81%] | **21.88% [12.50%, 32.81%]** | 31.2% | 12.5% | 25.0% | 18.8% | 0.00 | 0.00 |
| `Arm_1_PromptFilter_K4` | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 21.88% [12.50%, 32.81%] | **21.88% [12.50%, 32.81%]** | 31.2% | 12.5% | 25.0% | 18.8% | 0.00 | 4.00 |
| `Arm_2_ExecRepair_R3` | 100.00% [100.00%, 100.00%] | 100.00% [100.00%, 100.00%] | 39.06% [28.12%, 51.56%] | **37.50% [26.56%, 50.00%]** | 43.8% | 50.0% | 31.2% | 25.0% | 2.05 | 12.17 |

- **Paired Delta (`Arm_1_PromptFilter_K4 - Arm_0_Blind_Top1` Unseen 8/8)**: `+0.00pp [+0.00pp, +0.00pp]`
- **Paired Delta (`Arm_2_ExecRepair_R3 - Arm_1_PromptFilter_K4` Unseen 8/8)**: `+15.62pp [+7.81pp, +25.00pp]`
- **Paired Delta (`Arm_2_ExecRepair_R3 - Arm_0_Blind_Top1` Unseen 8/8)**: `+15.62pp [+7.81pp, +25.00pp]`

---

## 4. Verbatim Multi-Type Generated Python Functions (`Arm_2_ExecRepair_R3`)

### 4A. Succeeded Multi-Type Functions (`Unseen 8/8 = PASS`)

#### Succeeded #1: `R2B_VA_006` (`str_tasks`, `rounds_used=0`, `unseen=8/8`)
```python
def solve(x, y):
    t0 = x.upper()
    t1 = t0.replace(y, '')
    return t1.strip()
```

#### Succeeded #2: `R2B_VA_007` (`str_tasks`, `rounds_used=0`, `unseen=8/8`)
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.lower()
    return t1[:y]
```

#### Succeeded #3: `R2B_VA_017` (`list_for_loop_tasks`, `rounds_used=1`, `unseen=8/8`)
```python
def solve(x, y):
    t0 = 1
    for t1 in x:
        if t1 > y:
            t0 += t1
    return t0 - 1
```

#### Succeeded #4: `R2B_VA_018` (`list_for_loop_tasks`, `rounds_used=1`, `unseen=8/8`)
```python
def solve(x, y):
    t0 = 1
    for t1 in x:
        if t1 >= y:
            t0 += t1
    return t0 - 1
```

#### Succeeded #5: `R2B_VA_039` (`dict_tasks`, `rounds_used=1`, `unseen=8/8`)
```python
def solve(x, y):
    t0 = x.copy()
    if y in t0:
        return t0[y]
    return -2
```

#### Succeeded #6: `R2B_VA_045` (`dict_tasks`, `rounds_used=0`, `unseen=8/8`)
```python
def solve(x, y):
    t0 = x.get(y, '')
    t1 = t0.lower()
    t2 = t1.strip()
    return len(t2)
```

#### Succeeded #7: `R2B_L3VA_005` (`auto_l3_rich_tasks`, `rounds_used=0`, `unseen=8/8`)
```python
def solve(x, y):
    t0 = fn_03(x, y)
    t1 = t0 + 1
    return t1
```

#### Succeeded #8: `R2B_L3VA_025` (`auto_l3_rich_tasks`, `rounds_used=0`, `unseen=8/8`)
```python
def solve(x, y):
    t0 = fn_13(x, y)
    t1 = t0.lower()
    return t1
```

### 4B. Honest Failure Cases & Remaining Bottlenecks

#### Failure #1: `R2B_VA_001` (`str_tasks`, `prompt=0/4`, `unseen=1/8`)
- **First Unseen Grading Error**: `in=('  Delta Net  ', 'delta') -> pred='DELTA NET' != gt='delta_net'`
- **Generated Candidate**:
```python
def solve(x, y):
    t0 = x.strip()
    if y in t0:
        return t0.lower()
    return t0.upper()
```
- **Ground Truth**:
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.lower()
    t2 = t1.replace(' ', '_')
    return t2
```

#### Failure #2: `R2B_VA_002` (`str_tasks`, `prompt=2/4`, `unseen=5/8`)
- **First Unseen Grading Error**: `in=('  Delta Net  ', 'delta') -> pred='DELTA NET' != gt='DELTA-NET'`
- **Generated Candidate**:
```python
def solve(x, y):
    t0 = x.upper()
    t1 = t0.replace(y, '')
    return t1.strip()
```
- **Ground Truth**:
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.upper()
    t2 = t1.replace(' ', '-')
    return t2
```

#### Failure #3: `R2B_VA_003` (`str_tasks`, `prompt=0/4`, `unseen=1/8`)
- **First Unseen Grading Error**: `in=('  Delta Net  ', 'delta') -> pred='  Delta Net  delta' != gt='delta netdelta'`
- **Generated Candidate**:
```python
def solve(x, y):
    return x + y
```
- **Ground Truth**:
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.lower()
    t2 = t1 + y
    return t2
```

#### Failure #4: `R2B_VA_004` (`str_tasks`, `prompt=0/4`, `unseen=0/8`)
- **First Unseen Grading Error**: `in=('  Delta Net  ', 'delta') -> pred='delta_netdelta' != gt='deltaDELTA NET'`
- **Generated Candidate**:
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.replace(' ', '_')
    t2 = t1 + y
    return t2.lower()
```
- **Ground Truth**:
```python
def solve(x, y):
    t0 = x.strip()
    t1 = t0.upper()
    t2 = y + t1
    return t2
```
