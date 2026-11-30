# M5 停规则离线标定（CompletionGateV2）

只读离线标定：读已录 episode 的 snapshot 与 GT 评分曲线，不跑 Isaac、不调 API。
完整数据见 `runs/m5_v2/_logs/stop_rule_calibration.json`。
本文件由脚本自动生成；人工版见 `docs/M5_STOP_RULE_CALIBRATION_20261130.md`。

## 常数（config 值）

| 常数 | 值 | 量纲/来源 |
|---|---|---|
| `best_gain_relative_fraction` | 0.0765 | 本跑自身首窗最大校准增益的比例（无量纲） |
| `best_gain_baseline_window` | 3 | 决策步数（无量纲） |
| `max_frontier_shrink_fraction` | 0.05 | 滑窗前后的前沿比例变化（无量纲，对称：增长/收缩都算进展） |
| `growth_window_steps` | 2 | 决策步数（无量纲） |
| `no_progress_fraction` | 0.02 | 本跑自身首窗新增表面体素中位数的比例（无量纲） |
| `no_progress_window` | 4 | 连续决策步数（无量纲） |
| `max_cross_view_residual_m` | 0.045 | 2 cm 体素边长 + 2.5 cm 实测位姿漂移噪声地板（米） |
| `max_best_gain` / `max_recent_growth` | 40.0 / 40.0 | 仅当快照缺 frontier 字段时的 legacy 绝对回退 |

## 真实门回放（shipped config，逐个快照顺序重放，首个 allowed 即停）

| episode | 实际步数 | 新规则停步 | 停步比例 | 停步时召回/最终 | 是否可信 |
|---|---|---|---|---|---|
| H_deepseek_aircraft_full_smoke2 | 58 | 44 | 0.77 | 0.9973 | 可信（自身产出枯竭，非完成） |
| H_gpt6_aircraft_full_gate1 | 43 | 40 | 0.95 | 0.9997 | 可信（残余价值耗尽，非完成） |
| H_gpt61sol_aircraft_full_gate1b | 126 | 74 | 0.59 | 0.9995 | 可信（自身产出枯竭，非完成） |
| H_deepseek_aircraft_s3_r2 | 46 | 29 | 0.64 | 0.9989 | 可信（残余价值耗尽，非完成） |
| H_deepseek_mug_r2 | 53 | 17 | 0.33 | 0.9948 | 可信（残余价值耗尽，非完成） |
| H_gpt6_chair_r2_named | 4 | None | n/a | n/a | 不可信（未停/覆盖不足） |
| H_deepseek_chair_gfix2 | 75 | 38 | 0.51 | 0.9949 | 可信（自身产出枯竭，非完成） |
| H_deepseek_chair_r2 | 62 | 27 | 0.44 | 0.9878 | 不达标（GT 保留 <99%） |

## 敏感性（每个常数单独 ±20%，离散量取相邻档）

| 常数 | base | down | up | 最大停步变化 | 停→不停 | 最低 GT 保留 | 刀锋 |
|---|---|---|---|---|---|---|---|
| `best_gain_relative_fraction` | 0.0765 | 0.0612 | 0.0918 | 1 | False | 0.98776 | 否 |
| `max_frontier_shrink_fraction` | 0.05 | 0.04 | 0.06 | 0 | False | 0.98776 | 否 |
| `no_progress_fraction` | 0.02 | 0.016 | 0.024 | 0 | False | 0.98776 | 否 |
| `max_cross_view_residual_m` | 0.045 | 0.036 | 0.054 | 0 | False | 0.98776 | 否 |
| `best_gain_baseline_window` | 3 | 2 | 4 | 0 | False | 0.98776 | 否 |
| `growth_window_steps` | 2 | 1 | 3 | 1 | False | 0.98776 | 否 |
| `no_progress_window` | 4 | 3 | 5 | 19 | False | 0.98776 | 是 |
| `no_progress_initial_window` | 3 | 2 | 4 | 0 | False | 0.98776 | 否 |
| `prediction_discount_window` | 5 | 4 | 6 | 0 | False | 0.98776 | 否 |
| `prediction_discount_ratio` | 10.0 | 8.0 | 12.0 | 0 | False | 0.98776 | 否 |
| `max_best_gain` | 40.0 | 32.0 | 48.0 | 0 | False | 0.98776 | 否 |
| `max_recent_growth` | 40.0 | 32.0 | 48.0 | 0 | False | 0.98776 | 否 |

## frontier 网格（脚本仅建议，config 值为准）

| frontier | 有效 | H_deepseek_aircraft_full_smoke2 | H_gpt6_aircraft_full_gate1 | H_gpt61sol_aircraft_full_gate1b | H_deepseek_aircraft_s3_r2 | H_deepseek_mug_r2 | H_gpt6_chair_r2_named | H_deepseek_chair_gfix2 | H_deepseek_chair_r2 |
|---|---|---|---|---|---|---|---|---|---|
| 0.02 | False | 44 | 40 | 74 | 36 | 17 | None | 38 | 27 |
| 0.03 | False | 44 | 40 | 74 | 36 | 17 | None | 38 | 27 |
| 0.05 | False | 44 | 40 | 74 | 29 | 17 | None | 38 | 27 |
| 0.08 | False | 44 | 40 | 74 | 29 | 17 | None | 38 | 27 |
| 0.12 | False | 44 | 40 | 74 | 29 | 17 | None | 38 | 27 |
| 0.18 | False | 44 | 40 | 74 | 29 | 17 | None | 38 | 27 |
| 0.25 | False | 44 | 40 | 74 | 29 | 14 | None | 38 | 27 |
| 0.35 | False | 44 | 40 | 74 | 29 | 13 | None | 38 | 27 |

config `max_frontier_shrink_fraction` = 0.05；脚本建议 band = None，排除已披露的 chair_r2 后建议 band = (2, 5)。

## 说明

- 常数唯一合法来源：本跑自身首窗、2 cm 体素尺度、实测位姿漂移地板；不用物体尺寸/体素总数/候选数。
- `legacy_absolute_fallback`：仅在快照缺 frontier 字段时使用绝对 40；正常快照不触发（重放已验证 32/48 停步不变）。
- `chair_r2` 停止在 28 步、保留 98.78%，低于 99% 门槛，如实标“不达标”：该 run 的尾部是策略 validator 连拒导致的 STOP_UNCERTAIN，门看不到 GT 与策略失败。
- `chair_r2_named` 仅 4 个 snapshot、无 loop 文件，结构上无法满足 12 步下限。
- `gate1b` 停在 74 步（NO_PROGRESS）而非 61：61 步 raw undone=0.2527 > 0.25，饱和守卫不放行；保留 99.95%。
- 未停的格子不调常数凑停；mug 18 步（99.60%）距下限 6 步，未改 min_decision_steps。
