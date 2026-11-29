# M4-3.2 R1 逐 tick 底盘姿态轨迹报告

日期：2026-11-21
配置：`_scratch/m3_agent_b2a.yaml`（versioning 全开），`--policy mock_vlm`，headless

## 1. 轨迹文件

| 项 | 值 |
|---|---|
| run | `runs/m3_2_2/b2a_r1_trace3b_20261121_133349` |
| CSV | `runs/m3_2_2/b2a_r1_trace3b_motion/base_attitude.csv` |
| 采样模式 | `app_update`（包装 `SimulationApp.update`，每个物理 tick 一次） |
| 样本数 | **4 553** |
| 时间跨度 | 94.734 s（monotonic 90955.703 → 91050.437）≈ **48.1 Hz** |
| 首样本 | x 1.37278, y −0.00037, z 0.24000, yaw 179.3496°, **tilt 0.2284°** |
| 末样本 | x 1.38512, y 0.05398, z 0.32144, yaw −171.8418°, **tilt 25.0161°** |
| 最大 tilt | **25.0161°**（sample 4553） |

## 2. 关键现象：倾斜发生在末端约 0.25 s 内

| 区间 | 样本 | monotonic_s | tilt |
|---|---|---|---|
| 第一次 >20° | 4538 | 91050.187 | 20.4835° |
| 最后一次 | 4553 | 91050.437 | 25.0161° |

- 16 个样本 >20°，全部落在 **0.25 s**（16 个 tick）内；此前 tilt 一直在 0.23–0.30°。
- 这与取证的结论一致：底盘在臂运动结束/采集瞬间被"甩"到 25°，不是缓慢爬升；逐帧日志（约 10 Hz）会完全漏掉，逐 tick 记录能看到。
- 同时刻 yaw 从 179° 附近跳到 −171.8°（跨越 ±180°，对应车体转向/侧翻）。

## 3. 本次 run 的闭环结果

| 步 | action | 结果 | 说明 |
|---|---|---|---|
| 0 | SELECT_VIEW | `executed_ok`，pos_err 0.06296，map 1→2 | 正常 |
| 1 | REVISIT_REGION | `execution_failed`，pos_err 0.22514 | R2 检出 tilt 增量 24.731°、yaw 误差增长 6.17°；`capture_discarded:yes`，**未融合**；`STOP_UNCERTAIN`，失败计数不增加 |
| — | — | 终止 `safety_gate:base_attitude_drift tilt_delta_deg=24.730936` | 2 步记录（第 2 步为安全停止），地图停在 `map_version=2` |

- 25.016° 采集帧被丢弃后，`map_summary.n_frames=2`（bootstrap + step0），无第 3 帧。
- 终止码 `STOP_UNCERTAIN`，`stop_status=CONTINUE`，`completion_allowed=false`——安全停止没有被写成完成。

## 4. 对照：R3 / R4 诊断 run

为验证"倾斜基座之后不得再动"，人为关闭上游拦截（仅诊断，不代表默认配置）：

| run | 关闭项 | 结果 |
|---|---|---|
| `b2a_r3_gate4_20261121_133616` | `--no-attitude-monitor --no-pool-safety` | 步 1 融合 25° 帧（诊断）；步 2 **`STOP_UNCERTAIN` / `safety_gate:base_tilt_exceeded`**，`base_tilt_deg=25.0161`，motion backend 未调用 |
| `b2a_r4_pool4_20261121_133828` | `--no-attitude-monitor` | 步 1 融合 25° 帧（诊断）；步 2 日志 `base attitude unsafe: every candidate marked infeasible`，**`STOP_NO_FEASIBLE_VIEW`**，0 运动 |

两个诊断 run 的轨迹与 `b2a_r1_trace3b` 逐值一致（同场景、确定性），最大 tilt 25.0161°、4 553 样本。

## 5. 口径与限制

- 轨迹是**仿真真实底盘位姿**（`robot.world_from_base()`），不是 GT、不进入策略。
- 采样间隔取决于物理步进，约 20.8 ms；tilt 由旋转矩阵 `acos(R[2,2])` 计算。
- CSV 时间列是 `time.monotonic()`，只用于同机排序，不跨 run 比较。
- 未做 12 步 run：按任务要求短程验证后停下等验收。
- 诊断 run 中 25° 帧确实被融合（这是为了把基座留在倾斜状态、让 R3/R4 有输入），**不能当作有效重建数据**；默认路径（R2 开启）不会产生该帧。
