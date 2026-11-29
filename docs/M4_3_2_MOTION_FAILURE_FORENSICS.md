# M4-3.2 运动失败取证报告（Motion Failure Forensics）

- 状态：`READ_ONLY_AUDIT_COMPLETE`（未改任何生产代码、未跑 Isaac、未调 API）
- 审计对象：`b2a_isaac12_r2_20261121_024112`（Versioning ON）、`b2a_off12_20261121_023019`（Versioning OFF）、`b2a_isaac3_r2_20261121_023858`（3 步对照）
- 结论一句话：**第 4 个决策步的连续 3 次失败，是第 2 步采集后底盘（chassis）从"水平"变成"侧倾 25.02°、随后翻倒到 ~99°"造成的；相机 0.225 m 位姿误差是底盘姿态变化的刚体位移，不是机械臂跟踪误差。根因在底盘物理稳定性，不在版本管理、IK、A* 或候选评分。**

---

## 0. 结论与置信度（先给判断，再给证据）

| # | 结论 | 置信度 | 主要证据 |
|---|---|---|---|
| C1 | 第 2 步（step index 1）的 `position_error=0.225137 m` 是**相机位姿**误差，不是底盘位置误差 | 确定 | `motion_wiring.py:393-400`；执行记录 `position_error_m` 与 `pose_diagnostics.fk_position_error_m` 同值 |
| C2 | 相机误差的 **≥92% 来自底盘姿态变化**，机械臂跟踪误差最多贡献 1.7 cm | 高 | 关节误差 0.02612 rad × 0.65 m ≈ 0.017 m；底盘倾斜 25.02° 的刚体位移预测 0.2274 m ≈ 实测 0.2251 m（差 1%） |
| C3 | 底盘在"基座驱动结束（tilt=0.285°）"与"采集帧（tilt=25.02°）"之间发生了 ~24.7° 的侧倾 | 高 | `exec_step001` 的 `base_recovery_runs[0].base_tilt_deg=0.2852` 与 `world_s0002` 的 base 矩阵 tilt=25.0161°；期间只执行了机械臂运动（67 updates） |
| C4 | 第 3/4 步（step index 2/3）的 2.139 / 1.631 m 是**已翻倒底盘**继续被驱动产生的伪误差，不是规划或 IK 失败 | 确定 | `base_runs[0]`：第一步控制 tick 即 `tilt=99.03° / 96.73°`，`updates=1`，`failure_reason=base_tilt_exceeded` |
| C5 | 12 步终止码 `STOP_EXECUTION_FAILURE` 是既有运动链问题的正确上报，不是 Versioning 引入 | 高 | ON/OFF 两组逐 step 记录逐字段一致（含 `position_error_m` 到 1e-12），候选 id 与顺序一致，仅 snapshot 身份与候选池大小不同 |
| C6 | 底盘为何失稳（CoM/接触/地形）**未证实** | 低 | 没有逐 tick 轨迹、没有接触力/力矩、没有 tilt 遥测；只能确认"发生在机械臂运动时段" |

**给 Batch 2A 验收的定性**：12 步验收项仍为 **BLOCKED（既有运动链）**；本次审计把"第 4 步失败"从"原因不明"降为"底盘在第 2 步采集时已侧倾 25°、随后翻倒"，并给出可复现的最小修复范围（§7）。

---

## 1. 数据与复现

| 用途 | 路径 |
|---|---|
| ON 主证据（session 完整链） | `runs/m3_2_2/scan_session/run_b2a_isaac12_r2_20261121_024112/b2a_isaac12_r2_20261121_024112/` |
| ON 运行摘要 | `runs/m3_2_2/b2a_isaac12_r2_20261121_024112/m3_2_2_loop.json` |
| OFF 对照 | `runs/m3_2_2/b2a_off12_20261121_023019/m3_2_2_loop.json` + `decisions/decision_000N_step00M.json` |
| 3 步对照 | `runs/m3_2_2/scan_session/run_b2a_isaac3_r2_20261121_023858/...` |

复现脚本（只读，已随审计留在 `_scratch/`）：

```powershell
& D:\isaac\sim62\Scripts\python.exe _scratch\forensic_tilt.py      # 世界状态 tilt/yaw/相机偏移
& D:\isaac\sim62\Scripts\python.exe _scratch\forensic_exec.py      # 执行记录（需兼容嵌套 detail）
& D:\isaac\sim62\Scripts\python.exe _scratch\forensic_diff.py      # ON/OFF 逐字段对照
& D:\isaac\sim62\Scripts\python.exe _scratch\forensic_numbers.py   # 倾斜刚体位移预测
```

确定性：3 步 run 的 step0–2 与 12 步 run 的前三步逐值相同；`tilt`、`yaw`、`position_error` 全部一致。因此本故障可稳定复现，不是随机物理噪声。

---

## 2. 故障时间线

| 时刻 | 事件 | 关键数值 |
|---|---|---|
| step 0 | 选 `gc_pool_m2b1_section_x+0.00_s-1`，底盘 1.82 m → 机械臂 → 采集 | base_err 0.0909 m、tilt 0.283°、相机误差 0.0630 m、`executed_ok` |
| step 1 | 选 `gc_rel_p_15_10_6_00_060_-0.08`，底盘 1.98 m（31 航点，1996 updates，未超时） | base_err 0.0736 m、yaw err 1.99°、**tilt 0.285°** |
| step 1 · 机械臂 | `_drive_arm` 67 updates 后采集（`captured_frame=2`） | `arm_reached=true`、joint err **0.02612 rad** |
| step 1 · 采集时 | 底盘已侧倾 | `world_s0002` base tilt **25.0161°**、z +0.0214 m、yaw 相对规划 +8.16° |
| step 1 · 判定 | 相机位姿误差 0.2251 m > 0.20 m 硬门 | `honest_failures=["pose_error_exceeded"]`，`execution_failed`（但观测有效并已融合，map_version 2→3） |
| step 2 | 选 `gc_rel_p_17_10_5_00_045_-0.08`；基座驱动第一个控制 tick | **tilt=99.03°**、`updates=1`、`base_tilt_exceeded` |
| step 3 | 选 `gc_pool_m2b1_overview_a07_d-0.12`；第一个控制 tick | **tilt=96.73°**、`updates=1`、`base_tilt_exceeded` |
| 结束 | 连续 3 次执行失败 | `STOP_EXECUTION_FAILURE`（`3 consecutive execution failures`），`decision_steps=4` |

一句话：**底盘在第 2 步采集时已经"斜着"，决策循环又给了它两次"站起来开车"的机会，但物理上它只会继续倒。**

---

## 3. 每步运动执行数据表

| step | action | candidate_id | status | base_err (m) | yaw_err (°) | 驱动末 tilt (°) | base updates | path (m) | arm joint err (rad) | position_error (m) | obs valid | captured |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | SELECT_VIEW | `gc_pool_m2b1_section_x+0.00_s-1` | executed_ok | 0.0909 | 3.12 | 0.283 | 1797 | 1.82 | 0.02638 | 0.0630 | true | 1 |
| 1 | REVISIT_REGION | `gc_rel_p_15_10_6_00_060_-0.08` | execution_failed | 0.0736 | 1.99 | 0.285 | 1996 | 1.98 | 0.02612 | **0.2251** | true | 2 |
| 2 | REVISIT_REGION | `gc_rel_p_17_10_5_00_045_-0.08` | execution_failed | 0.6284 | **157.67** | —（首 tick 即 99.03） | 1 | — | — | 2.1391 | false | — |
| 3 | SELECT_VIEW | `gc_pool_m2b1_overview_a07_d-0.12` | execution_failed | 1.8934 | 0.80 | —（首 tick 即 96.73） | 1 | — | — | 1.6307 | false | — |

补充：

- step 1 的 IK：`arm_ik.ok=true`、`position_error_m=1.4e-16`、`rotation_error_deg=0.0`（候选 `attempts[0]` 的 IK 旋转误差为 1.2e-6°）；`attempts[0].source="preferred"`。
- step 0 的 IK：preferred 先失败（0.1195 m / 1.508°），`derived_0.55` 成功（3e-9）；不是本次失败原因。
- 关节限位：`world_s0002` 的 `joint_limit_margin_rad=0.5953`，四个世界状态中最小；无越界。
- step 2/3 根本没有进入 IK/机械臂阶段（`base_tilt_exceeded` 在基座阶段返回），所以没有 `arm_ik`、`arm_reached`、`captured_frame` 字段。

---

## 4. 失败阶段定位（逐问回答）

### Q1：0.225 / 2.139 / 1.631 m 的精确定义

`position_error_m = || actual_camera_pose.translation − plan.goal.pose_world_optical[:3,3] ||₂`，在 `agent_harness/motion_wiring.py:393-400` 计算，用的是"实测关节 + 实测底盘"的 FK 相机位姿，不是底盘位置误差。

- 硬门：`max_position_error_m=0.20`（`motion_wiring.py:264`）→ 超过记 `pose_error_exceeded`。
- 软门：`strict_position_error_m=0.10`（`:265`）→ 只标 degraded，不判失败。
- 底盘另有一组独立指标：`base_error_m`（XY 距离）、`base_yaw_error_deg`、`base_tilt_deg`，由 `m2b/platform/isaac_sim.py` 的 `_execute_move_to_view` 记录。
- 因此 0.225 m 是"相机没到规划位置"，2.139/1.631 m 是"翻倒后的相机离目标更远"，都不是"底盘开了 2 m 没到"。

### Q2：误差来自底盘还是机械臂？

底盘。定量拆分：

- 机械臂跟踪误差：`arm_joint_error_rad=0.02612`，相机到腕部杠杆约 0.65 m → 位移上界 **≤0.017 m**。
- 底盘姿态变化：基座到目标相机的刚体半径 `|r| = 0.5247 m`，倾角 `θ = 25.02°`；纯倾斜造成的相机位移 `|r|·2sin(θ/2) = 0.2274 m`。
- 实测 `position_error = 0.2251 m`，与 0.2274 m 相差 **1%**。

结论：0.225 m 基本完全由底盘倾斜解释；机械臂只占不到 8%。

### Q3：底盘是否真正到达规划目标？

到达了位置，但没有保持姿态：

- 驱动结束时：`base_error=0.0736 m`（< 0.15 m 容差）、`yaw_err=1.99°`、`tilt=0.285°` → 按当时的判据算"到了"。
- 采集时：底盘 XY 相对规划 0.0644 m（仍算近），但 **tilt 25.02°**、yaw 相对规划 +8.16°、z +0.0214 m。
- 第 2/3 步：从未到达（首 tick 就 abort，`base_error` 0.628 / 1.893 m 是"翻倒姿态"与"平面目标"的距离，没有物理意义）。

### Q4：IK 是否成功？是否关节越界？

- step 1：**成功**，执行侧 IK 在 `actual_base` 上解，残差 1.4e-16，旋转误差 1.2e-6°。
- step 0：preferred 失败（0.1195 m）后 `derived_0.55` 成功；属于正常的可行性搜索，不是故障。
- step 2/3：**没有执行 IK**（基座阶段就因 tilt 超限返回）。
- 关节限位：四个世界状态 `joint_limit_margin_rad` 分别为 1.53 / 0.657 / 0.595 / 3.035 rad，均 > 0，无越界。

### Q5：A* 路径与实际执行路径是否一致？

**无法证明。** 本次运行没有开 `--motion-trace-dir`，产物里只有聚合量：

- step 1：`path_length_m=1.9763`、`base_path_waypoints=31`、`updates=1996`、`timed_out=false`、终点 `base_error=0.0736`。
- 没有逐 tick 的 (`x`, `y`, `yaw`, `tilt`) 轨迹，也没有轮速/滑移记录，因此"A* 规划路径 vs 实际轨迹"的一致性或偏离点无法回答。
- 也正因如此，C6（失稳触发机制）只能给"未证实"。

### Q6：执行器是否存在提前终止、超时或控制误差？

- step 1：**没有超时**（`timed_out=false`），1996 个更新后按"位置进入容差"正常返回；失败发生在之后的机械臂/采集阶段。
- 失败分类是 `pose_error_exceeded`，即"相机位姿没到"，不是控制器报错、不是提前终止。
- step 2/3：tilt 门在**第一个控制 tick** 就触发（`updates=1`），属于保护性 abort，是正确行为；问题在于此时底盘已经倒了 0.2 秒以上，门只是"事后发现"。

### Q7：第一次失败后，为什么下一轮仍选择"不可执行"的候选？

不是"重复选同一个"，而是"候选可行性的判据看不到底盘姿态"：

1. 候选池的 `motion_feasibility` 由 `agent_harness/candidates.py` 在**候选自带的平面基座位姿**（z=0.3、无倾斜）上做 A*/IK 判定。step 2 的候选 `gc_rel_p_17_10_5_00_045_-0.08` 记录为 `feasible=true / path_and_ik_feasible`。
2. 实际底盘此刻已经 25° 倾斜，而"平面基座 + 倾斜实际底盘"的差异不在可行性模型里；执行器只知道"目标基座位姿是水平的"，不知道"车已经歪了"。
3. step 1 的失败原因在快照里只记成 `execution_failed`（`agent_history.failed_candidates`，`snap_s0002`），没有把"底盘 tilt=25°"写进候选可行性或状态有效性；策略看不到"车倒了"这个物理事实。

所以是**状态有效性（state validity）缺失**，不是候选评分或重复选择问题。

### Q8：是否存在失败候选未退休、重复选择、目标位姿转换错误？

- **未退休**：step 2 的池里，step 1 的失败候选仍在，但标为 `feasible=null / not_checked_budget`（可行性检查预算 48/72 用尽）；step 3 的池里，step 2 的失败候选仍以 `feasible=true / path_and_ik_feasible` 存在。只有 `agent_history.failed_candidates` 记了 id 与 `execution_failed`，池内 feasibility 不随执行失败更新。
- **未重复选择**：4 步选了 4 个不同候选，没有同一 id 连选。
- **目标位姿转换正确**：执行 `plan.goal.pose_world_optical` 与候选 `camera_pose_world_optical` 逐值一致（step 1 的 0.9048/0.0483/0.5326 等），没有符号/坐标系翻转错误。
- 补充：候选池 72 条、`max_feasibility_checks=48`，被预算跳过的候选标 `feasible=null / not_checked_budget`（step 2 池里 step 1 候选即是），这属于设计行为，不是本次故障原因。

---

## 5. Versioning ON/OFF 对照

| 项目 | ON（`b2a_isaac12_r2_...`） | OFF（`b2a_off12_...`） | 是否一致 |
|---|---|---|---|
| 4 步候选 id 序列 | `[section_x+0.00_s-1, gc_rel_p_15..., gc_rel_p_17..., overview_a07_d-0.12]` | 同左 | 是 |
| `position_error_m` 四步 | 0.062963972 / 0.225137059 / 2.139056082 / 1.630680656 | 同左（差 <1e-12） | 是 |
| `execution_status` / 终止 | executed_ok, failed×3 / `STOP_EXECUTION_FAILURE`，4 步 | 同左 | 是 |
| 步数 / 失败计数 | 4 步，3 连败 | 4 步，3 连败 | 是 |
| snapshot 身份 | `snap_s000N_map..._c..._p..._r...` | `snap_000N_map...` | **否（预期）** |
| 候选池大小 | 72 | 48 | **否（待解释）** |

**最早出现差异的环节**：snapshot 身份（预期，版本化命名）与候选池大小（ON 证据在融合后计算，多出当前帧带来的候选；OFF 在融合前计算）。在"运动输入"层面，两组的候选、目标位姿、执行结果、误差完全一致。

**能否证明版本管理没有改变运动输入**：在**本次 4 步**上可以——逐 step 记录逐字段一致到 1e-12；但不能外推到所有场景，因为候选池规模确实不同（72 vs 48），理论上可能改变后续选择。报告结论只限定在本次证据范围。

---

## 6. 根因证据与置信度

| 证据 | 来源 | 说明 |
|---|---|---|
| E1 相机误差是位姿误差 | `motion_wiring.py:393-400` + `exec_step001.position_error_m=0.225137` | 判据是相机 FK 到目标相机的欧氏距离 |
| E2 机械臂跟踪很好 | `arm_joint_error_rad=0.02612`，`arm_reached=true` | 杠杆 0.65 m → ≤1.7 cm |
| E3 采集时底盘已倾 25° | `world_s0002` `robot_sensor.base_pose.matrix_world_base`，`acos(R[2,2])=25.0161°` | FK 一致 `max_abs_delta=5.5e-17`，不是位姿拼接错 |
| E4 倾斜发生在基座驱动之后 | `exec_step001.base_recovery_runs[0].base_tilt_deg=0.2852` vs 采集时 25.0161° | 两者之间只有 `_drive_arm`（67 updates） |
| E5 倾斜量级正好解释相机误差 | 刚体位移公式 0.2274 m vs 实测 0.2251 m | 误差 1%，方向一致 |
| E6 第 3/4 步是翻倒后续 | `base_runs[0]`：tilt 99.03°/96.73°，`updates=1` | `base_tilt_exceeded` 在首 tick |
| E7 终止语义正确 | `m3_2_2_loop.json`：`STOP_EXECUTION_FAILURE`，3 连败 | 没有被误记成 `STOP_COMPLETE` |
| E8 触发机制未证实 | 无 motion trace / 接触力 / 力矩 | 只能定位到"机械臂运动时段" |

**根因表述（按置信度分层）**：

1. **必要条件（确定）**：第 2 步采集时底盘姿态已从 0.285° 变到 25.02°；相机 0.225 m 误差是它的刚体后果。
2. **直接机制（高）**：底盘在机械臂伸出/回收的 67 个更新内失稳；机械臂贡献不足 8%。
3. **触发原因（未证实）**：可能是机械臂低位横伸（相机 z=0.3906，相对基座水平 0.48 m）造成 CoM 偏移，也可能是轮/万向轮接触或地形；本次没有遥测，不能写成"已证实"。

---

## 7. 最小修复建议（仅建议，未实施）

> 原则：不改 IK、A*、底盘控制器、12 步失败阈值；优先在 `agent_harness/` 适配层做"状态有效性 + 归因"，把物理问题暴露成明确失败，而不是让它伪装成相机位姿误差。

| # | 建议 | 落点（非冻结） | 目的 |
|---|---|---|---|
| R1 | 所有 M2/M4 实验默认开 `--motion-trace-dir`；记录逐 tick base (`x,y,yaw,tilt`) | 启动脚本/配置 | 让 Q5/Q6/触发机制可回答 |
| R2 | 机械臂运动前后各采一次底盘姿态；若 `|Δtilt| > 3°` 或 `|Δyaw| > 5°`，判 `base_attitude_drift_during_arm`，不把该帧当有效采集 | `agent_harness/motion_wiring.py` | 把"底盘动了"从 `pose_error_exceeded` 里分离出来，防止 0.225 m 被误读为臂误差（阈值 3°/5° 为示例，须用正常 episode 标定后再定，不得拿来放宽 12° 安全门） |
| R3 | 执行前状态有效性：当前 `tilt > base_max_tilt_deg (12°)` 或 `robot_state` degraded → 不向底盘发运动指令，直接记失败并终止 | `agent_harness/scan_loop_v2.py` / `executor.py` | 避免第 3/4 步"对着倒下的车继续规划" |
| R4 | 候选可行性加入当前底盘姿态：`tilt > 阈值` 时候选标 `infeasible`，不再出现 `feasible=true` 却必然 abort | `agent_harness/candidates.py` | 修 Q7 的状态有效性缺口 |
| R5 | 物理根因（CoM/轮接触/臂加速度）只能在 `m2b/` 改，属冻结区，需人工批准后另开任务 | `m2b/platform/isaac_sim.py`（冻结） | 真正的"不再倒"修复 |

不建议：降低 0.20 m 位姿门、降低 12° tilt 门、把失败改成成功、给第 2 步的 25° 倾斜帧"补正"。

---

## 8. 预计修改文件与冻结区

| 文件 | 层 | 是否冻结 | 拟改内容 |
|---|---|---|---|
| `agent_harness/motion_wiring.py` | Harness 适配 | 否 | R2：arm 前后底盘姿态对比、新失败码 |
| `agent_harness/scan_loop_v2.py` | Harness 闭环 | 否 | R3：执行前状态有效性门 |
| `agent_harness/executor.py` | Harness 执行器 | 否 | R3：同上前置检查（或由 loop 统一） |
| `agent_harness/candidates.py` | Harness 候选 | 否 | R4：可行性纳入当前 tilt |
| `scripts/run_*.py` / `configs/*.yaml` | 入口/配置 | 否 | R1：默认 trace 开关（实验用） |
| `m2b/platform/isaac_sim.py` | 仿真驱动 | **是（冻结区）** | 仅 R5，需人工批准；本次不动 |
| `m2b/**`、`rgbd_recon/**` | 冻结区 | **是** | 本次零改动；如需物理修复另批 |

本次审计自身：**生产代码 0 改动**；47 个 FROZEN 文件、Freeze MANIFEST/Attestation、74 个归档均未触碰；仅新增本报告与 `_scratch/forensic_*.py` 只读脚本。

注意：`verify_frozen.py` 的 C13（"生产 287/287 未变"）当前为 **FAIL**，因为 Batch 2A 的 M2 实现按授权改了 6 个生产文件（`_scratch/verify_b2a_intended_changes.py` 已核对为 6 改 + 22 增 + 0 删）；这是**冻结时刻不变量**，与本次审计无关。C1–C12、C14 仍全 PASS，冻结区 62/62 `FROZEN ZONE OK`。

---

## 9. 修复后的回归测试方案

| 测试 | 类型 | 断言 |
|---|---|---|
| T1 机械臂期间底盘漂移注入 | 单测（fake sim） | 注入 `tilt 25°` after arm → `execution_failed`，failure code 为 `base_attitude_drift_during_arm`，不产生有效采集、不融合 |
| T2 倒地状态执行门 | 单测 + 闭环 | 起始 `tilt=99°` → 不调用 `_drive_to`，终止原因明确（`STOP_UNCERTAIN` 或 `STOP_EXECUTION_FAILURE`），不消耗 3 连败预算 |
| T3 候选可行性 | 单测 | `tilt > 阈值` 时该候选 `feasible=false`，reason 可读 |
| T4 正常路径不回归 | 单测 | 水平基座 + 正常臂运动仍 `executed_ok`；原有 1211 单测全绿 |
| T5 确定性复跑 | Isaac 3 步 | 与 `b2a_isaac3_r2` 的版本/ID/误差一致（允许浮点噪声） |
| T6 ON/OFF 一致性 | 离线对比 | loop 记录除 snapshot/versions 字段外逐字段相等（本次已有基线） |
| T7 冻结区 | 哈希 | `verify_frozen.py` 14/14、`verify_frozen_hashes.py` 62/62、生产 287 文件若 R5 未动则不变 |

通过标准：T1–T3 必须先红后绿；T4/T5/T6 不退化；T7 全绿。**在 R2/R3/R4 实现前，不应重跑 12 步并宣称通过**——物理失稳会让结果再次 BLOCKED。

---

## 10. 未验证项与边界

- 没有逐 tick 轨迹 → A* 规划路径与实际执行路径的一致性未验证。
- 没有接触力/轮速/力矩 → 底盘失稳的触发机制未证实（只能定位到"机械臂运动时段"）。
- 没有真实 VLM API 参与：本次 ON 为 `legacy_greedy`，结论只对运动链成立。
- 3 步 run 只到 3 步，未覆盖第 2 步之后的倾覆过程；12 步 run 才暴露。
- 本报告不把"倾斜 25°"写成"已证实是 CoM 导致的"；它只是与证据一致的机制假设。

---

## 11. 复现命令（只读）

```powershell
# 1) 世界状态 tilt / yaw / 相机偏移
& D:\isaac\sim62\Scripts\python.exe _scratch\forensic_tilt.py

# 2) 执行记录（嵌套 detail；step 0 用 forensic_step0.py）
& D:\isaac\sim62\Scripts\python.exe _scratch\forensic_exec23.py

# 3) 候选可行性 / 失败候选留存
& D:\isaac\sim62\Scripts\python.exe _scratch\forensic_cands.py

# 4) ON/OFF 逐字段对照
& D:\isaac\sim62\Scripts\python.exe _scratch\forensic_diff.py

# 5) 倾斜刚体位移预测（0.2274 vs 0.2251）
& D:\isaac\sim62\Scripts\python.exe _scratch\forensic_numbers.py
```

（完）
