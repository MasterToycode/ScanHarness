# M4-3.2 Batch 2A · R1–R4 安全验收

日期：2026-11-21
判定：**PASS（有条件）**——功能与隔离全部通过；Session 完整性一项未通过（见 §5）。

## 1. R1–R4 功能验收

| 项 | 判定 | 证据 |
|---|---|---|
| R1 逐物理 tick 记录底盘姿态 | PASS | 3 个单测；Isaac 4,553 tick / 45.7 Hz / 99.61 s，`app_update` 模式 |
| R2 臂前后姿态漂移检测 | PASS（有盲区） | 单元 3 例；真实步 1 检出 tilt +24.731°、yaw +6.174°，`unsafe=true`；但端点法看不到窗口内瞬态，见 §3.5 |
| R3 执行前 Safety Gate | PASS | 7 个闭环用例（含 R3 专项 2 例）；真实诊断 run 在 25.016° 拦截，backend 0 调用 |
| R4 候选姿态过滤 | PASS | 单元 3 例 + 闭环 2 例；翻倒基座 `feasible_candidate_count=0`，0 运动 |
| 安全停止语义 | PASS | `STOP_UNCERTAIN`、`allowed=false`、`execution_status=safety_stopped`、失败计数 0 |
| 原系统不回归 | PASS | 全量 1233 单测 OK（92.3 s）；水平基座用例仍执行 |

## 2. R3 专项（本轮新增）

目的：证明安全停止来自 **R3 自身**，而不是 R4 先把候选清空。

- 测试隔离：`LoopConfigV2(pool_safety_enabled=False, safety_gate_enabled=True)`，俯仰 25° 的假基座。
- 断言：`STOP_UNCERTAIN`；reason `safety_gate:base_tilt_exceeded`；`len(steps)==1`；
  `decision_steps==0`；`consecutive_failures==0`；`execution_status=="safety_stopped"`；
  `backend.calls==[]`；`sim.executions==0`；`sim.update_calls==0`；
  `stop_report.allowed is not True`；`completion_allowed is not True`；非 `STOP_COMPLETE`。
- **红验证**：临时把 `if cfg.safety_gate_enabled:` 改为 `if False and ...`，测试失败
  （`STOP_BUDGET != STOP_UNCERTAIN`）；随后从备份逐字节恢复（sha256 `d9a78f6c…f563` 一致），测试转绿。
  日志：`_scratch/b2a_final/r3_mutation_red.log`、`r3_green.log`。
- 第二个用例断言默认开关：`safety_gate_enabled=True`、`pool_safety_enabled=True`、`max_base_tilt_deg=12.0`，
  且默认配置下倾斜基座不会执行运动。

> 结论：生产代码本身已满足 R3 要求，本轮只新增测试，未改运动控制器。

## 3. 异常检测（真实运行）

| 层 | 观测 | 结果 |
|---|---|---|
| R1 | 轨迹首 0.23°、末 25.0161°；>12° 27 tick；>20° 16 tick 集中在 **0.266 s** | 倾斜是末端突跳，非渐升 |
| R2 | 步 1：before 0.2852° → after 25.0161°（Δ24.7309°），yaw 增长 6.174° | `unsafe=true`，原因 `tilt_drift_exceeded`、`absolute_tilt_exceeded`、`yaw_drift_exceeded` |
| R3（诊断） | 25.0161° 基座，`pool_safety_enabled=False` | `STOP_UNCERTAIN`，motion backend **0** 调用 |
| R4（诊断） | 翻倒基座，`attitude_monitor=False` | 全候选 `feasible=False`，`STOP_NO_FEASIBLE_VIEW`，0 运动 |

## 3.5 R2 端点法的盲区（已知限制，本轮未修）

主运行轨迹 >3° 分段共 6 段，其中臂运动窗口内出现 **11.71°** 的瞬时峰值：

| 区间 (s) | 峰值 | 说明 |
|---|---|---|
| 0.640–0.921 | 4.74° | 起步 |
| 48.484–48.843 | 7.03° | 臂窗口内 |
| **48.968–49.531** | **11.71°** | 距 12° 门仅 **0.29°** |
| 49.734–49.765 | 3.13° | 臂窗口末端 |
| 98.656–98.859 | 5.16° | — |
| 98.984–99.609 | 25.02° | 最终失稳 |

R2 只比较臂动作的前后端点（step0：0.283°→1.315°，判安全），因此漏掉 48.97–49.53 s 的 11.71°。
若峰值越 12° 后回落到端点附近，当前实现不会 abort、不会打 drift 标记。R1 的逐 tick 记录能看到这个峰值。
建议：R2 下一轮改用“臂窗口内逐 tick 最大 tilt + 端点变化”作为判定输入（复用 R1 recorder）。

## 4. 异常帧不污染地图

- 主运行步 1：`capture_discarded:yes`，`new_surface_voxels=0`，`new_free_voxels=0`，
  `simulator.update` 0 次，`map_version` 停在 2，`n_frames=2`。
- StepRecorder 逐步地图对（`--record-steps` 运行）：
  `step_0001` 的 `state/dirs/done` 相对 `map_before` 变化均为 **0**；
  `step_0000` 的变化为 2,098 / 828 / 288。图：`fig7_map_before_after.png`。
- 点云：最终 1,300 点，来自 2 个有效帧；没有异常帧贡献。

## 5. Session 可追溯性（**未完全通过**）

| 层 | 结果 |
|---|---|
| 主运行 session | 仅含 step0：1 snapshot / 1 decision / 1 execution / 1 metrics；`manifest.steps` 长度 1 |
| 安全停止步 | `loop.steps[1].session_paths = {}`，无 decision/execution/snapshot 落盘 |
| 开启 `--record-steps --integrity` 后 | `session_integrity_report.json` 为 **INCOMPLETE**，1 个 error：`decision_ref` —— `steps/step_0001/decisions/attempt_00/decision.json` 引用的 `snap_s0001_…json` 不在 `snapshots/` |
| 仍可追溯的部分 | 终止原因、tilt_delta、`capture_discarded` 在 `loop.steps[1]` 与 `m3_2_2_loop.json` 中完整；StepRecorder 的 `step_0001/step.json` 状态为 `safety_stopped` |

原因：安全停止在“执行后 session 记录”之前 break，所以 session 不写该步；StepRecorder 的决策 attempt 已写，
形成悬空引用。**这不是地图污染，也不是运动错误，是持久化顺序缺口。**

结论：安全验收的“Session 可完整追溯”一项 **FAIL**。修复代价小（在安全停止分支补写 world/snapshot/decision/metrics + step link），
但属生产代码变更，按纪律未擅自动手，等批准。

## 6. 明确不声称

- 不声称底盘物理失稳已修复（R5 未做）。
- 不声称 12 步可持续运行。
- 不声称安全停止已写入默认 Session。
- 不声称 3°/5° 阈值已标定（工程初值）。
- 不声称 R2 能检出臂窗口内“越限后又回落”的瞬时峰值（端点法限制，见 §3.5）。

## 判定汇总

| 验收项 | 结论 |
|---|---|
| R1–R4 功能测试 | PASS |
| 异常姿态可检测 | PASS |
| 异常帧不污染地图 | PASS |
| 不安全状态继续运动 | 被阻止（PASS） |
| Session 完整追溯 | **FAIL（1 项）** |
| 终止语义诚实 | PASS |
