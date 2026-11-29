# M4-3.2 R2.1 — 逐 Tick 机械臂窗口姿态监控：只读审计

日期：2026-11-21
状态：审计完成，实现与验证见后续四份报告。

## 1. 审计范围

- `docs/M4_3_2_R5_1_PRODUCTION_ACCEPTANCE.md`、`M4_3_2_R5_BASE_STABILITY_REPORT.md`、`M4_3_2_R1_R4_*` 五份文档
- `m2b/platform/isaac_sim.py`（`_execute_move_to_view` / `_retract_arm` / `_drive_arm` / `_drive_to`）
- `agent_harness/motion_wiring.py`、`executor.py`、`scan_loop_v2.py`、`motion_safety.py`
- 现有 R2/R3 安全实现与测试 `tests/test_m4_3_2_b2a_safety_loop.py`

## 2. 事实

1. 机械臂运动只有两个入口：`_retract_arm()` 和 `_drive_arm()`；两者都由 `_execute_move_to_view()` 在一次 `MOVE_TO_VIEW` 内按顺序调用（`m2b/platform/isaac_sim.py:967` 起）。
2. `_execute_move_to_view` 原先忽略 `_retract_arm()` 的返回值；`_drive_arm` 返回 `(ok, updates, worst)` 但执行结果里没有“窗口安全中止”概念。
3. 原 R2 是**事后端点比较**：`agent_harness/motion_wiring.py:477-489` 用 `base_recovery_runs[-1].base_tilt_deg` 与 `result.actual_base_pose` 计算 `base_attitude_drift`。这看不到窗口内峰值——R1–R4 回归中 48.968–49.531 s 的 11.71° 峰值，端点值只有 0.283°→1.315°。
4. 原 R3 是执行前门：`agent_harness/motion_safety.py::pre_execution_safety`，12° 绝对倾角，`scan_loop_v2.py` 在 stale 检查之后、`executor.execute` 之前调用。
5. 融合时机：Isaac `_capture` 只设 `_pending`；`scan_loop_v2.py` 仅当未触发安全停止时调用 `self.simulator.update(...)` 才 `_fuse_pending()`。因此“安全停止→丢弃帧”的落点已经存在，缺的是逐 tick 检出。
6. 阈值集中在 `agent_harness/motion_safety.py`：`MAX_BASE_TILT_DEG=12.0`、`DEFAULT_ATTITUDE_DRIFT_DEG=3.0`、`DEFAULT_YAW_DRIFT_DEG=5.0`。
7. 循环现有分支：`execution.detail.base_attitude_drift.unsafe` → `discard_pending_capture()` + `STOP_UNCERTAIN`，不增加普通失败计数，不产生 COMPLETE。R2.1 复用该分支，不新造终止语义。

## 3. 缺口

- 无任何按 physics tick 的姿态采样；`_drive_arm` 的每 tick 只有关节位置回读。
- 端点法对“先越限后回落”无感（正是 R1–R4 的 11.71° 现象）。
- `_retract_arm` 的窗口完全不在 R2 内。
- 中止后必须保证不再下发新目标，且不进入 capture；原实现没有该中断协议。

## 4. 设计决定

- 监控逻辑放在 `agent_harness/motion_safety.py`（不 import m2b）；`m2b` 只提供 `set_arm_tick_hook()` 和每 tick 的 `_arm_tick()` 采样点，避免 m2b 依赖 harness。
- 每个 phase（`retract` / `drive_arm`）以 phase 起点姿态为基线，避免底盘行驶的位移被当成 R2 漂移。
- 绝对倾角、相对倾角漂移、yaw 漂移分开计算、分开报码；任一越限即返回 `False`。
- 姿态缺失/非有限 → `UNKNOWN` + fail-closed，不当作 FRESH。
- 不改 R5.1 斜坡参数（0.01 rad/tick、0.5 rad 触发下沿、1e3/1e2 软增益），不改 IK/A*/NBV/Prompt。
