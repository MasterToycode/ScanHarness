# M5 真实 API 自主扫描完成记录（agent_real4）

> ## 勘误（2026-11-27，判据修复轮后）
>
> 本文写于 completion 判据修复之前，以下两点已失效，其余几何数字仍有效：
>
> 1. **"Agent 自主输出 `STOP_COMPLETE`" 不准确**：20 轮真实 VLM 的 `completion_assessment.recommendation` 全部是 `CONTINUE`（17 SELECT_VIEW / 2 EXPAND / 1 REVISIT）。STOP 是系统 `CompletionGateV2` 判定后由 loop 执行的停止，不是模型输出的动作。
> 2. **该 COMPLETE 依赖两个恒真指标**：`high_value_unobserved_count` 恒 0、`region_coverage_fraction` 恒 1.0（`scan_loop_v2.py` 旧逻辑只数 `observed` 或 `confidence ≥ 0.6` 的行，而未被观测过的区域置信度被钳在 0.55 以下）。按修复后口径重算：**11 个高价值未观测区、区域覆盖率 0.7963**；默认 gate 配置 4 项不达标，`completion_gate_v2_saturated.json` 下 1 项不达标（`11 > 8`）。
>
> 不受影响：R@2cm 0.9741、P@2cm 0.9676、Chamfer-L1 8.93 mm、3674 表面体素、20 次调用与墙钟。该 run 现标记 `protocol_status = exploratory`（无预注册配置哈希，且核心代码在 run 之后被修改过，只能 artifact-replay）。详见 [M5_FIX_ROUND_REPORT.md](M5_FIX_ROUND_REPORT.md)。

## 结论

真实 DeepSeek VLM + Isaac Sim 飞机场景完成一次完整闭环，Agent 自主输出 `STOP_COMPLETE`，不是预算、步数或人工终止。

- episode：`runs/m5_agent/experiments/agent_real4_20261124_172911`
- 终止码：`STOP_COMPLETE`
- 终止原因：`CompletionGateV2: coverage + quality + consistency + residual value + structural evidence all passed`
- 执行步数：24；coarse 7 步后进入 FINE
- 墙钟：1244.5 s
- 真实 API：20 次 `deepseek-flash` 调用（prompt 662,128 / completion 31,867 / reasoning 0）
- 平均延迟：9.25 s；最大 12.88 s

## 离线 GT（仅评价，未进入在线决策）

GT：`assets/aircraft_fuselage_s3_gt.obj`，lift 0.45，8000 采样点。

| 指标 | 值 |
|---|---|
| 最终 SURFACE 体素 | 3674 |
| recall@1cm | 0.4881 |
| recall@2cm | 0.9741 |
| recall@4cm | 0.9990 |
| precision@2cm | 0.9676 |
| Chamfer L1 | 8.93 mm |
| recon→GT 中位距离 | 6.84 mm |

## Completion Gate 末次证据（在线，未读 GT）

- Coverage PASS：undone 0.2384、directional 0.3738、high-value unobserved 0、band x0–x5 均 ≥0.35
- Quality PASS：well observed 0.5536、sampling 0.9603、boundary 0.1489、plane stability 0.0105 m
- Consistency PASS：cross-view 0.0096 m、point-to-plane 0.0115 m、overlap 0.7616、pose drift 0.0245 m
- Residual PASS：feasible 29、best gain 65、recent growth 27/2 versions
- Structural PASS：region coverage 1.0、unresolved high-confidence 0

## VLM 全局认知证据

- `object_model` 每步随快照落盘，包含 frame revision、extent、observed/unobserved cells、coverage、structural hypotheses。
- VLM 在 step 10 明确引用上一轮执行失败：“previous attempt ... failed execution and produced no measurement, so the hypothesis is unresolved, not refuted”，并改选其他区域。
- VLM 目标为 `obj_*` cell，不再混用 `fus_*`。
- 原始意图见 `vlm/step_*/attempt_00/global_intent.json`，请求/响应见同目录。

## 产物

- Open3D 点云与截图：`runs/m5_agent/evaluation/aircraft_real4/open3d/`（`agent_real4.ply`、`agent_real4_open3d.png`、top/side/3q）
- 离线 GT 与轨迹：`runs/m5_agent/evaluation/aircraft_real4/`（`GT_RECONSTRUCTION_METRICS.csv`、`VLM_DECISION_TRACE.jsonl`、`COMPLETION_DECISION_TRACE.jsonl`、`COVERAGE_VS_TIME.csv` 等）
- 报告图：`runs/m5_agent/evaluation/aircraft_real4/figures/`
- 单步云：`runs/m5_agent/experiments/agent_real4_20261124_172911/clouds/step_000.npz` … `step_023.npz`

## 限制

- 单次真实运行，n=1；不是与 Greedy 的配对统计结论。
- 2 cm 体素量化下 recall@2cm 不是毫米级完整重建证明。
- 底盘在第 23 步附近仍有一次执行失败，随后恢复；不是全程无失败。
- VLM 的 5 张输入图分辨率有限（点云视图 768×199），不能证明模型完全依赖视觉而非表格证据。
