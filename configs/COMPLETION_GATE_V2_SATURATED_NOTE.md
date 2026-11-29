# `completion_gate_v2_saturated.json` 使用声明（exploratory）

生成时间：2026-11-24 17:28:51（本地），比 `agent_real4_20261124_172911` 开跑早约 20 秒。

## 它是什么

相对 `agent_harness/completion_gate_v2.py:142-162` 的工程默认值，本文件：

- **放宽 12 项**：`max_undone 0.25→0.30`、`min_directional_coverage 0.55→0.28`、`min_band_coverage 0.45→0.20`、
  `max_high_value_unobserved 2→8`、`max_boundary 0.20→0.22`、`max_cross_view_residual_m 0.03→0.06`、
  `max_point_to_plane_m 0.02→0.05`、`max_pose_drift_proxy_m 0.03→0.05`、`max_best_gain 40→100`、
  `max_recent_growth 40→60`、`max_unresolved_high_confidence 0→8`、`min_region_coverage 0.85→0.75`
- **收紧 2 项**：`min_surface_voxels 800→1200`、`min_decision_steps 12→20`

## 怎么用

- **可以**：探索性运行、冒烟、演示。
- **不可以**：作为论文主结果、作为“完成门已校准”的证据、与其他配置的 run 混在同一张主表里。
- 任何用本文件的 run，`m4_2_loop.json` 必须带 `protocol_status=exploratory`（修复轮已加入 provenance 字段）。

## 为什么保留原名

`scripts/demo_m5.py` 的命令行硬引用该文件名，改名会直接打断演示入口。用 `protocol_status` 而不是改名来隔离口径。

## real4 的实际影响

real4 的 `directional=0.3738`、`band x0=0.3511`、`best_gain=65` 在默认配置下分别会被 0.55 / 0.45 / 40 拒绝；
按本文件才通过。因此 real4 只能表述为“exploratory 配置下通过”，不能表述为“完成门判定系统已完成”。
