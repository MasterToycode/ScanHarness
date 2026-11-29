# M4-3.2 R2.1 — 逐 Tick 监控：实验报告

日期：2026-11-21
说明：本轮全部为真实 Isaac Sim 6.2 headless 运行（除历史轨迹注入为离线数值回放）。所有阈值未改动：R2=3°、R3=12°。图：`runs/m3_2_2/r2_1_probe/figures/r2_1_monitor.png`。

## 1. 运行清单

| # | 目的 | 命令/模式 | 产物 |
|---|---|---|---|
| E1 | R5.1 生产斜坡下的正常臂窗口 | `_scratch/b2a_r2_1_probe.py --mode normal_arm` | `runs/m3_2_2/r2_1_probe/r2_1_normal/` |
| E2 | 真实物理下触发 R2 | `--mode inject_fast` | `runs/m3_2_2/r2_1_probe/r2_1_inject/` |
| E3 | 历史 11.71° 轨迹：端点 vs 逐 tick | `_scratch/b2a_r2_1_history_injection.py` | `runs/m3_2_2/r2_1_probe/history_injection.json` |
| E4 | 生产闭环（2 步，监控默认开） | `scripts/run_m3_2_2_episode.py --policy mock_vlm --max-steps 2 --label r2_1_ep2 --config _scratch/m3_agent_b2a.yaml --motion-trace-dir runs/m3_2_2/r2_1_ep2_motion` | `runs/m3_2_2/r2_1_ep2_20261121_211707/` |
| E5 | 原始 R5 两步序列回归（带监控） | `--mode replay` | `runs/m3_2_2/r2_1_probe/r2_1_replay/` |

## 2. E1 正常臂窗口（R5.1 生产路径）

- 400 ticks（ramp 396 + hold 4），墙钟 7.84 s；`_drive_arm` ok=True，final error 0.02827 rad。
- 监控：`OK`，max tilt **0.8484°**，max drift **0.5916°**（pitch 0.5916 / roll 0.0006 / yaw 0.0281），first_violation 空。
- 结论：R5.1 斜坡下窗口内不再出现 >3° 漂移，监控不误报。

## 3. E2 注入触发（验证检出，不是生产语义）

- 绕过 R5.1 斜坡，直接单步下发历史 step-1 关节目标；监控在**第 32 tick** 返回 False 并中止。
- 首次越限：tilt **3.2815°**、drift **3.0247°**、pitch delta 2.397°、roll delta 1.931°、yaw delta 0.556°；原因 `tilt_drift_exceeded`（R2），未到 12°。
- 停止后不再 `app.update()` 下发新目标（探针循环 break），CSV 33 行。
- 结论：真实物理下 3° 级瞬时漂移可被逐 tick 检出；端点法在该窗口没有记录，无法判定。

## 4. E3 历史注入：端点法 vs 逐 tick

轨迹：`runs/m3_2_2/b2a_r1_r4_regression12_motion/base_attitude.csv`，窗口 48.4–49.8 s（step-0 臂运动）。

- 82 个样本；基线 tilt 0.6639°；max tilt **11.7064°**；max drift **11.0426°**。
- 端点漂移 **2.1717°** → 端点检查**不会**停止（<3°）；逐 tick 检查在 **48.5 s** 首次越 3°。
- 绝对倾角 11.71° < 12°，因此是 R2 而非 R3；若继续到 25° 则由 R3 兜底。
- 结论：直接证明 R2.1 修复的漏检类型；该证据来自历史真实轨迹，不是合成。

## 5. E4 生产闭环（2 步）

- 终止 `STOP_BUDGET`（预算 2），2 步均 `executed_ok`，`consecutive_failures=0`，墙钟 **114.263 s**。
- 快照：`snap_s0000_map0001_c0000_p0001_r0001`、`snap_s0001_map0002_c0001_p0002_r0002`；地图 map_version 1→3，est_coverage 0.26499。
- 每步臂窗口：step0 **535** tick（retract 180 + drive_arm 355），max tilt 1.1577°，max drift 0.9201°；step1 **475** tick（180+295），max tilt 0.8519°，max drift 0.5687°；两步均 `OK`，无 `arm_window_safety_stop`。
- 轨迹：4,883 样本；全局最大倾角 4.7414° 出现在底盘行驶阶段（不属于臂窗口，R3 12° 门未触发）。
- CSV：`arm_windows/plan_0001_a1_move_to_view.csv`（190,160 B）、`plan_0002_a1_move_to_view.csv`（167,463 B）。
- 结论：监控在真实闭环中覆盖 retract 与 drive_arm 两条路径，不误停，不改变原有 2 步行为。

## 6. E5 原始 R5 两步序列回归

- 使用 R5 失败 run 的两个原始 plan 原样回放（R5.1 生产代码 + 监控安装）。
- 两步均 `OK`；窗口 529 / 486 ticks；max tilt **0.850° / 0.850°**，max drift **0.5674° / 0.5670°**；无安全中止。
- 与改前对照（同 plan、无 R5.1）：25.234°、z 抬升 8 cm。R5.1 斜坡仍然是主要抑制手段，R2.1 监控作为兜底。

## 7. 边界与未验证

- E2 是注入测试：直接关节目标，绕过生产斜坡；只证明“监控器能检出”，不代表生产会出现该漂移。
- 生产路径自然出现 >3° 臂窗口漂移的场景在 R5.1 后未复现；R3 12° 硬门的真实触发仍由既有 R1–R4 诊断 run（`b2a_r3_gate4_*`）与单测覆盖。
- 未执行 12 步长回归（任务边界）。
- GT 未参与本轮任何在线步骤。
