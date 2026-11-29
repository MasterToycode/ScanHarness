# M4-3.2 R2.1 — 逐 Tick 机械臂窗口姿态监控：实现报告

日期：2026-11-21
状态：实现完成；生产路径默认开启（`attitude_monitor=True`），关闭时保留原端点检查。

## 1. 一页结论

- R2 由“臂前后端点比较”改为“每个 physics tick 采样 + 窗口内最大值判定”，阈值仍为 3°（相对漂移）与 12°（绝对倾角）。
- 覆盖 `_retract_arm` 与 `_drive_arm` 全部物理 tick；越限立即停止下发目标。
- 安全停止沿用既有 `base_attitude_drift.unsafe` 分支：丢弃 capture、不融合、`STOP_UNCERTAIN`、不计普通失败、不产生 COMPLETE。
- 每个动作输出 `arm_windows/<action_id>.csv`（19 列）与 `detail.arm_window` 摘要。
- R5.1 斜坡参数与运动语义未改动。

## 2. 改动清单

### 2.1 `agent_harness/motion_safety.py`

新增：

- `pitch_roll_deg(pose)`：与 R1 tick 记录器一致的去 yaw 分解（`pitch=atan2(-m20, hypot(m21,m22))`、`roll=atan2(m21,m22)`）。
- `ARM_WINDOW_CSV_FIELDS`：`timestamp_s, physics_tick, episode_id, step_id, arm_motion_phase, x_m, y_m, z_m, base_pitch_deg, base_roll_deg, base_yaw_deg, base_tilt_deg, delta_pitch_deg, delta_roll_deg, delta_yaw_deg, max_tilt_deg, max_drift_deg, joint_positions, safety_status`。
- `ArmWindowMonitor(episode_id, step_id, *, tilt_tolerance_deg=3.0, yaw_tolerance_deg=5.0, max_tilt_deg=12.0)`：
  - `on_tick(sample) -> bool`：每 phase 首样本以 `phase_start_pose` 建基线；绝对 tilt > 12 → `absolute_tilt_exceeded`；否则 `|tilt - baseline| > 3` → `tilt_drift_exceeded`；否则 `|yaw drift| > 5` → `yaw_drift_exceeded`；姿态缺失 → `attitude_unknown` 并 fail-closed。
  - 维护 `max_tilt / max_drift / max_pitch / max_roll / max_yaw_drift`、`first_violation`；峰值不会被后续恢复覆盖。
  - `summary()`、`drift_payload()`（兼容循环现有 R2 字段）、`write_csv()`。

### 2.2 `m2b/platform/isaac_sim.py`

- `IsaacScanSimulator` 增加 `_arm_tick_hook`、`_arm_ticks_total`、`_arm_phase*`；新增 `set_arm_tick_hook()`、`_begin_arm_window(phase)`、`_arm_tick(phase)`。
- `_retract_arm()` 改为返回 `bool`，每次 `app.update()` 后调用 `_arm_tick("retract")`。
- `_drive_arm()` 在斜坡与 hold 的每次 `app.update()` 后调用 `_arm_tick("drive_arm")`；返回 `False` 时置 `motion["safety_stop"]=True`、`error="arm_window_safety_stop"` 并立即返回，不再下发 hold 目标。
- `_execute_move_to_view()`：retract 失败 → `FAILED / arm_window_safety_stop`（不进 base drive）；`_drive_arm` 安全停止 → `FAILED / arm_window_safety_stop`，**不 `_capture`**，`_pending` 保持空。
- `_execute_move_base()` 的 retract 失败同样返回安全失败。
- `_begin_arm_window`/`_arm_tick` 使用 `getattr` 兜底，兼容既有测试桩；未装 hook 时零额外工作（不采样、不读姿态）。

### 2.3 `agent_harness/motion_wiring.py`

- `IsaacMotionBackend.set_window_context(episode_id, step_id)`。
- `execute()` 在 `attitude_monitor` 开启且仿真器支持时安装 `ArmWindowMonitor.on_tick`，`finally` 必移除。
- 结束后写入 `detail["arm_window"]`；若 `status != OK`，写入 `detail["base_attitude_drift"] = monitor.drift_payload()` 并追加 `arm_window_safety_stop`。
- 新增 `_write_arm_window_csv()`：写到 `simulator.episode_dir/arm_windows/<action_id>.csv`，写失败不影响运动。

### 2.4 `agent_harness/executor.py`

- `backend.execute(plan)` 前调用可选的 `set_window_context(episode_id, step_id)`，使 CSV 行带 episode/step 身份。

## 3. 开关与兼容

- 生产入口 `scripts/run_m3_2_2_episode.py` 已默认 `attitude_monitor=True`（`--no-attitude-monitor` 可关）；关闭时 backend 走旧的端点 `base_attitude_drift`，行为与 R5.1 一致。
- 新监控不改变 R3 12° 门、12° 物理阈值、`_drive_arm` 斜坡触发条件、IK/A*/NBV/候选评分。
- R2.1 新增对 `m2b/platform/isaac_sim.py` 的监控改动，属于 m05087 允许的“实现逐 Tick 监控所必需”；该文件自 R5.1 起即为显式冻结例外，本次未新增冻结文件。

## 4. 已知限制

- R3 的 “DEGRADED fail closed” 在 `chain=None` 时仍按 R1–R4 的口径放行（只拦 `consistency.ok=False`/`observation_valid=False`），原因与披露见 `docs/M4_3_2_R1_R4_SAFETY_ACCEPTANCE.md`。
- 注入用探针是“直接单步关节目标”，绕过了 R5.1 斜坡；它只用于验证监控器在真实物理下能检出峰值，不是生产路径。
- 12 步长回归未在本轮执行（按任务边界）。

## 5. 工程安全

| 文件 | 字节 | sha256 |
|---|---|---|
| `m2b/platform/isaac_sim.py` | 78,681 | `b5b05ad53396d1b694a0d3cd7541ef696fffdb9687a69c3dc52c918c463f9c66` |
| `agent_harness/motion_safety.py` | 18,975 | `de6ca2a92064da9e0c31d77802f6eeb67a68b9b6b8d596c53d1d15c6aa61db9e` |
| `agent_harness/motion_wiring.py` | 25,568 | `ddd26212f2abcb3ef64c457e70feac36c6bfde275c80801f3bfc68fb344e24e6` |
| `agent_harness/executor.py` | 26,518 | `4b96bc78607c56c5d12c7026b0956be501d70afc4e976414297f33d76978f20e` |
| `tests/test_m4_3_2_r2_1_arm_window.py` | 16,887 | `74142c48f1670ac2790bcd6507bd4ba2ea5f3ecc623033bfadd0b8bc58608a13` |

- `rgbd_recon/**` 未改动；`m2b/**` 仅 `platform/isaac_sim.py`（R5.1 既有例外）。
- 62 文件冻结区：changed=1（isaac_sim）、missing=0、added=0；47 FROZEN 契约对象零改动；MANIFEST `49a369dc…7853c8` 未变。
- R5.1 参数核对：`arm_transit_rad_per_update=0.01`、`arm_transit_min_travel_rad=0.5`、`arm_transit_stiffness=1.0e3`、`arm_transit_damping=1.0e2` 均未改。
