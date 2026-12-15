# HollyShit Experiments Index

本目录按主题归档纯粹的探索性消融实验、诊断探针脚本及其结果产物。

> **目录边界约定**：
> - `model/` 与 `training/`（含 `training/infra/`）：主干模型与共享运行时基础设施，**严禁反向引用 `evals/` 或 `experiments/`**。
> - `evals/`：正式阶段毕业验收脚本与仍被正式 Colab Notebook 调用的验证入口。
> - `experiments/<topic>/`：纯粹探索性实验脚本、探针与实验结果记录，只单向依赖 `model/` 与 `training/`。

## 主题目录

| 主题目录 | 对应阶段 / 任务 | 内容说明 |
|---|---|---|
| [`phase4_plan_b_and_v35/`](phase4_plan_b_and_v35/) | Phase 4 早期探索（Plan B / `#093`） | Plan B 左脑原型、Wave Flow 验证与 Phase 4 v3.5 双向 32-D Flow 50k 验毒消融 |
| [`phase5_v5_right_brain/`](phase5_v5_right_brain/) | Phase 5 v5 (`#099`) | 纯 `z_god` 右脑四项受控动力学探索（反停滞 / 双速节拍 / 球面多峰流 / 闭环防漂移） |
| [`phase5_v6_reasoning/`](phase5_v6_reasoning/) | Phase 5 v6 (`#104` / `#105` / `#107`) | 纯线性 GatedDeltaNet 推理右脑多门消融、零参数基线审计与 `#098` 左脑容忍度探针（含全部实测结果） |
