# M4-3.2 R1–R4 运动安全实现报告

日期：2026-11-21
范围：M4-3.2 Motion Failure Forensics 报告 R1–R4（不含 R5）
结论口径：**只建立运动状态监测与安全保护，不宣称修复底盘物理失稳根因。**

> **2026-11-21 晚追加**：R3 专项闭环测试与 12 步回归已完成；实现未变，新增 2 个测试后全量
> **1233 OK / 92.3 s**。详见 `docs/M4_3_2_R1_R4_FINAL_REGRESSION_REPORT.md`。


## 0. 一页结论

| 项 | 结果 |
|---|---|
| R1 逐 tick 底盘姿态 | 已实现；Isaac 3 步 run 记录 **4 553** 个物理 tick 样本，含 tilt，最大 **25.0161°** |
| R2 臂运动前后姿态监测 | 已实现；检测到 tilt 增量 **24.731°** + yaw 误差增长 **6.17°**，丢弃采集帧、未融合 |
| R3 执行前 Safety Gate | 已实现；25.016° 时在 motion backend 之前拦截，`STOP_UNCERTAIN`，0 次底盘指令 |
| R4 候选可行性纳入姿态 | 已实现；不安全姿态下全部候选标 `feasible=False`，0 可行候选 → 0 运动 |
| 单测 | **1231 OK / 87.4 s**（原 1211 + 20 新增）；新增测试先红后绿 |
| 冻结区 | 62/62 未变；47 FROZEN + MANIFEST + 74 归档未改（`verify_frozen.py` 13/14，C13 因本轮授权改动预期为红） |
| 阈值 | 12° 安全门、0.20 m 位姿误差阈值均未下调 |
| 12 步 | **未跑**，等本轮人工验收后再申请 |

## 1. 设计边界

- 不改 `m2b/**`、`rgbd_recon/**`：所有监测与拦截都在 `agent_harness` 适配层和入口脚本完成。
- 不改 IK、A*、底盘控制器、候选评分权重、VLM 动作语义。
- 新增逻辑只在"拒绝不安全动作"方向生效，不改变任何安全轨迹。
- 所有新模块可独立测试；关闭时回退到原行为（见 §6 开关表）。

## 2. R1：逐物理 tick 底盘姿态记录

新增 `agent_harness/motion_trace.py`（136 行，`BaseAttitudeRecorder`）：

- 采样源优先级：`simulator._inner.app.update`（每个物理 tick 一次）→ 不可包装时回退 `robot.world_from_base`。
- CSV 字段：`sample,monotonic_s,source,x_m,y_m,z_m,yaw_deg,tilt_deg`。
- `attach()` 允许在 `reset()` 之前调用（Isaac 的 `robot` 在 scene setup 时才创建）：app 模式每 tick 动态取 `inner.robot`；缺失时跳过采样，不抛异常。
- 采样异常绝不影响仿真；`detach()` 恢复原方法；`save()` 写 CSV 并返回摘要。

接线（`scripts/run_m3_2_2_episode.py`）：

- 新增 `--motion-trace-dir`（文件或目录；目录时写 `base_attitude.csv`）。
- 同时把路径写入冻结的 `IsaacScanConfig.motion_trace_dir`（只读使用，未改 `m2b`）。
- 报告 JSON 增加 `motion_trace` 摘要（mode / samples / max_tilt / first / last）。

## 3. R2：臂运动窗口姿态漂移

`agent_harness/motion_safety.py::base_attitude_drift`（228 行文件的一部分）比较：

- 臂到达时倾角：执行 detail 的 `base_recovery_runs[-1].base_tilt_deg`；
- 臂结束后倾角：`ActionResult.actual_base_pose`；
- yaw：计划 yaw（`base_plan.matrix_to_from`）vs 实际 yaw，与到达时 yaw 误差（`base_yaw_error_deg`）相减得到增长量。

阈值（`HonestExecutionConfig`，默认关闭该监测，入口脚本显式开启）：

- `max_attitude_drift_deg = 3.0`（初始参考值，**未标定**）
- `max_yaw_drift_deg = 5.0`（初始参考值，**未标定**）
- 追加失败码 `base_attitude_drift_during_arm`；另外若绝对倾角 > 12° 也标不安全（`absolute_tilt_exceeded`）。
- 绝对倾角与"运动前后变化量"分开记录：`tilt_before_deg` / `tilt_after_deg` / `tilt_delta_deg`。

闭环处理（`scan_loop_v2.py`）：

- 执行后检测 `execution.detail.base_attitude_drift.unsafe`；
- 调 `InstrumentedSimulator.discard_pending_capture()` 丢弃刚采集的 `_pending` 帧（**不调用 `simulator.update`，不融合、不增点云**）；
- 以 `STOP_UNCERTAIN` + `safety_gate:base_attitude_drift tilt_delta_deg=…` 终止；
- **不增加普通运动失败计数**，也不写入 `completion`。

## 4. R3：执行前 Safety Gate

`motion_safety.py::pre_execution_safety` 读取统一 Snapshot 的 `robot_state`：

- `transforms.world_from_base`（缺失回退 `base_pose_world`）→ tilt；
- 可选 `live_base_pose` 交叉检查（取较大值）；
- 门限 `max_base_tilt_deg = 12.0`（沿用现有安全门，未下调）。

判定：

- 无姿态/非有限 → `base_attitude_unknown`，拒绝；
- `meta.status` 非 `available/degraded` → `robot_state_unknown`，拒绝；
- `degraded` 且自检失败（`consistency.ok=False`）或 `observation_valid=False` → `robot_state_degraded`，拒绝；
- 超过 12° → `base_tilt_exceeded`，拒绝。

**口径披露**：`chain=None` 导致的 degraded（缺 EE 位姿，`unavailable` 含 `end_effector_pose`）不属于底盘安全状态，放行并记 `robot_meta_degraded_non_base`；这是对"DEGRADED fail-closed"的收窄解释，仅针对非底盘安全原因的降级。

闭环：在 `DecisionValidator` 通过之后、`executor.execute` 之前插入；拒绝时 `STOP_UNCERTAIN`，记录 `execution_status="safety_stopped"`、`base_tilt_deg`，不调用 motion backend。

## 5. R4：候选池姿态过滤

`motion_safety.py::filter_pool_for_base_attitude`：

- 用当前 observation 的 `robot.base_pose` 计算 tilt；
- tilt > 12° → `base_attitude_unsafe`；姿态缺失 → `base_attitude_unknown`；
- 用 `dataclasses.replace` 把每个候选改为 `feasible=False`，不改几何、不删候选；
- `diagnostics.base_attitude_filter` 记录原因、倾角、候选数。

闭环：`generate()` 后与 EXPAND 后各过滤一次；过滤发生在池提交与 Snapshot 构建之前，因此策略与 Validator 看到的是同一份不可行池。

## 6. 开关表

| 开关 | 默认 | 位置 | 关闭后 |
|---|---|---|---|
| `LoopConfigV2.safety_gate_enabled` | `True` | scan_loop_v2 | R2/R3 都不动作 |
| `LoopConfigV2.pool_safety_enabled` | `True` | scan_loop_v2 | R4 不过滤 |
| `LoopConfigV2.max_base_tilt_deg` | `12.0` | scan_loop_v2 | 不改现有安全门 |
| `HonestExecutionConfig.attitude_monitor` | `False`（入口脚本设 `True`） | motion_wiring | 不做 R2 检测 |
| `--no-attitude-monitor` | 未指定 | 入口脚本 | 诊断用，关闭 R2 |
| `--no-pool-safety` | 未指定 | 入口脚本 | 诊断用，关闭 R4 |

保持 dataclass 默认关闭 R2 是为了让既有调用者行为逐字节不变；生产入口显式开启。

## 7. 已知限制（不掩盖）

1. R2 的 3°/5° 是初始参考，**没有标定数据**；报告只声称"能检测到 24.7° 量级漂移"，不声称阈值最优。
2. R2 只有适配器包装路径能保证丢弃帧（`discard_pending_capture` 在 `InstrumentedSimulator` 上）；未包装的 legacy 路径只能终止、无法撤回 pending。
3. R3 的 degraded 收窄解释见 §4；若要求"任何 degraded 一律停"，需要先让 world model 在不带 chain 时也能给出可用 EE 位姿。
4. R4 只改 `feasible`，不重排候选；策略仍可能"选择"不可行候选但 Validator/Executor 会拒绝。
5. 真实 VLM API 未参与本轮。
6. 底盘物理失稳根因未修（R5 未执行）。

## 8. 复现

```powershell
# R1+R2：3 步，带逐 tick 轨迹
$env:OMNI_KIT_ACCEPT_EULA='YES'
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 3 `
  --label b2a_r1_trace3b --config _scratch\m3_agent_b2a.yaml `
  --motion-trace-dir runs\m3_2_2\b2a_r1_trace3b_motion

# R3 演示（诊断：临时关闭 R2/R4，让倾斜基座进入 gate）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 4 `
  --label b2a_r3_gate4 --config _scratch\m3_agent_b2a.yaml `
  --no-attitude-monitor --no-pool-safety --motion-trace-dir runs\m3_2_2\b2a_r3_gate4_motion

# R4 演示（诊断：临时关闭 R2）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 4 `
  --label b2a_r4_pool4 --config _scratch\m3_agent_b2a.yaml `
  --no-attitude-monitor --motion-trace-dir runs\m3_2_2\b2a_r4_pool4_motion
```
