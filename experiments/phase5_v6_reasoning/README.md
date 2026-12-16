# Phase 5 v6 Reasoning Right Brain Experiments (`#104` / `#105` / `#107`)

本目录集中保存 Phase 5 v6 推理右脑（纯 `z_god` 空间，对接冻结 P1 v3 与 `#098` 1.6M 左脑）的全部受控消融脚本、诊断探针及实测结果。

## 目录内容

- `verify_reasoning_ablation.py`：受控门禁消融主脚本（已按 `#107` 重设 Gate 2A 无路径实体、新增 Gate 5 改写门、每表内置 B0/B1/B2 零参数基线、支持 `--seeds` 多种子 bootstrap 95% 置信区间与重叠判 `tie`）。
- `probe_zero_param_baselines.py`：`#105` 复盘用零参数基线探针（按墓地 `#080` 规范审计 Gate 1/2A/2B）。
- `probe_left_brain_tolerance.py`：`#107` 方案 A 冻结 `#098` 左脑容忍度探针（3 档 `A_active` 候选池 × 5 档余弦精度 × 随机/模板均值双方向）。
- `results/`：
  - `r1_3arm_ablation_104/`：`#104` 三臂四门 Mac MPS 900 步原始报告（`.md` / `.json`）
  - `r2_linear_ablation_105/`：`#105` 纯线性 `gated_deltanet_pure` vs `gated_deltanet_pure_r2` Mac MPS 900 步报告（`.md` / `.json`）
  - `probe_a_left_brain_107/`：`#107` 60 条 × 27 组 `#098` 左脑容忍度实测全表（`probe_a_results.json`）
  - `r3_ptrgen_ablation_109/`：`#109` 方案 B（`gated_deltanet_pure` vs `gated_deltanet_ptrgen`）3 种子新门禁 Mac MPS 报告（`.md` / `.json`）
  - `r3b_ptrgen_fix_seed42_109/`：`#109b` 微拍粒度对齐 + 1024-D 原空间余弦残差单种子快测（首次在 `<think>` 中完整跑通 4 跳未见实体链）
  - `r3c_ptrgen_handoff_seed42_109/`：`#109c` `<think> -> <answer>` 交接修复复测（定位 `ptr_gate_head` 依赖 `cos(u_copy, mu_gen)` 导致的 40 实体训练捷径）
  - `r3d_ptrgen_nocos_seed42_109/`：`#109d` 移除 `cos_prior` 后最终止损复测（微拍 `G1 ptr_pi` 升至 `0.156`，确认 40 实体合成集已达泛化瓶颈，封板 `#109`）

## 核心阶段性结论

1. **`#104` 三臂对照**：逐拍顺序预填充 + 纯线性 `GatedDeltaNet`（0% self-attention）将 Gate 1 潜在 R@1 从 v5 池化的 `23.3%` 提至 `85.0%`，证明池化输入是实体串台根因。
2. **`#105` 第二轮精修与零参数审计**：
   - 在轨扰动 Selector + 完整短句池将闭环 `A_active` 覆盖率从 `80.3%` 提至 `99.1%`（Gate 1 达 `100.0%`）；
   - 零参数基线审计发现旧版 Gate 1（B0 `100.0%`）与旧版 Gate 2A（B0 `98.3%`）可被字面拷贝击穿，且右脑流匹配输出 `cos_tgt_wht` 仅 `0.56~0.67`（与 `#099` `0.604` 天花板一致），症结在于输出原语缺少潜空间拷贝。
3. **`#107` 评测修复与方案 A 探针**：
   - 新 Gate 2A 在真 P1 v3 编码下将 B0 压回接近随机（`58.3%` wht / `60.4%` raw），新增 Gate 5 改写门（B0 `cos_wht = 0.651`）；
   - 方案 A 探针（`n=60`, MPS）证明：即使给完美 `correct_only` 候选池，只要 `z` 朝模板均值偏移到 `alpha = 0.85`，`#098` 数值命中仍从 `93.3%` 骤降至 `3.3%`（`alpha <= 0.80` 归 `0.0%`），直接支持下一步转向**潜空间指针-生成头（方案 B）**。

## 常用复现命令

```bash
# 1. 单元测试
.venv/bin/python -m unittest -v tests/test_phase5_v6_reasoning_deltanet.py

# 2. 新评测 3 种子 Mac MPS 对照（示例）
.venv/bin/python -u experiments/phase5_v6_reasoning/verify_reasoning_ablation.py \
  --device mps --steps 900 --seeds 42,43,44 --data_seed 42 \
  --arms gated_deltanet_pure,gated_deltanet_pure_r2

# 3. 方案 A 左脑容忍度探针（MPS）
.venv/bin/python -u experiments/phase5_v6_reasoning/probe_left_brain_tolerance.py \
  --device mps --max_items 60
```
