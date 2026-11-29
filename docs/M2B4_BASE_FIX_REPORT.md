# M2-B4 底盘运动修复报告

## 1. 结论

A0 的 `base_move_incomplete` 不是预算不足，也不是 A* 路径不可达。真实 trace 显示：机器人在距离第一个航点 0.069 m 时航向误差为 -2.78 rad（约 -159°），控制器仍给出最小线速度 0.055 m/s，同时以饱和角速度 -0.7 rad/s 转向；机器人边转边走，900 次更新内绕到 1.55 m 外，随后在继续 300 次偏航修正时发生前倾并侧翻到 90.82°。

修复采用三处最小改动：

1. **ALIGN_TO_PATH**：航向误差大于 35° 时线速度置零，先原地对齐，再跟踪路径。
2. **姿态 abort**：每步读实际底盘位姿，倾角超过 12° 立即停止并返回 `base_tilt_exceeded`，不再按平面假设继续。
3. **有界恢复**：底盘未到位/超时，先停车稳定 20 个 update，重新从实测位姿规划并重试一次；只有视角级失败才退休候选组，底盘执行失败不再整组永久退休。

## 2. 失败 trace（修复前）

`runs/m2b4_traces_before/base_local_000008.csv`，动作 `local_000008`：

| 项 | 值 |
|---|---|
| 规划 base | `(0.67445, 1.12503, 0.300) yaw -95.449°` |
| 起点 base | `(0.69591, 0.98620, 0.29746) yaw -117.766°` |
| 初始航向误差 | `-2.78 rad` |
| 初始线速度 / 角速度 | `0.055 m/s / -0.7 rad/s` |
| 路径长度 | `0.10 m`，3 航点 |
| updates | `1220`（900 + 300 + 20） |
| 终点 base | `(2.24015, 0.82761, 0.31788)` |
| 底盘位移 | `1.5524 m` |
| 倾角变化 | `0.27° → 16.62° → 90.82°` |
| 最终结果 | `timed_out`，`base_error 1.5937 m`，`yaw_err 93.71°` |

trace 中航向误差在第一步就大于 90°，线速度却已经非零；这是“边转边走、绕圈远离”的直接原因。

## 3. 修复后同一动作

`runs/m2b4_traces_after/base_local_000008.csv`，同一候选：

| 项 | 值 |
|---|---|
| 起点 base | `(1.10340, 1.20122)` |
| 目标 base | `(1.03330, 1.12063)` |
| updates | `274` |
| 终点 base | `(1.07067, 1.16090)` |
| 最终位置误差 | `0.0347 m`（小于 0.15 m 到位容差） |
| 最终结果 | `OK`，无超时、无倾角 abort |

动作结束时 `SETTLE` 阶段记录 `settled`，没有出现旧版的绕圈或侧翻。

## 4. 修复后 A0 扫描

`runs/m2b3_episodes/m2b4_after_A0_20261115_132243`：

- 12/12 决策步成功，12 个 valid capture，0 motion failure，0 safety rejection。
- `termination.terminated_reason = STOP_BUDGET`，`decision_steps=12`，`successful_actions=12`，`valid_scan_captures=12`。
- 与修复前 A0（11 步、9 capture、2 次底盘失败、1 次 STOP）相比，底盘执行失败消失。
- GT 离线评价（6 万点确定性抽样，仅评价）：`union_visible_fraction=0.32776`；修复前同口径为 `0.26138`。该差异来自轨迹改变和更多有效视角，不作为“覆盖率提升”结论；本阶段目标不是优化 IG。

## 5. 边界与未证明项

- 12° 是本次姿态 abort 阈值，依据是实测失稳前明显超过 12°；不是对所有载荷/地面的通用稳定性证明。
- 35° 对齐阈值避免了本轮大航向误差绕圈；不同底盘/速度下应作为配置重新标定。
- 有界恢复只重试一次，且只在未倾覆的超时/未到位场景重规划；已经倾覆不重试。
- trace 的 `contact_state` / `collision_state` 仍为 `unavailable`；没有采集接触力或关节力矩。
- `updates` 是 `app.update()` 次数，不是秒；物理 dt 未写入旧 episode。
- 修复后 A0 的 GT 可见覆盖仍受候选/可达空间限制，不能把底盘修复等同于覆盖率修复。

## 6. 相关文件

- 控制：`m2b/platform/isaac_sim.py`（`_drive_to`、`_execute_move_to_view`、`IsaacScanConfig`）
- trace：`m2b/mobile/trace.py`
- 运行：`scripts/run_m2b3_episode.py --motion-trace-dir`
- 审计：`docs/M2B4_BASE_MOTION_AUDIT.md`
- 轨迹：`runs/m2b4_traces_before/`、`runs/m2b4_traces_after/`
