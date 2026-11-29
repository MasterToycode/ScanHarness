# M2-B4 底盘运动链与 `base_move_incomplete` 审计

审计对象：`D:\isaac\embodied_ai`（Isaac Sim 6.2 扫描栈），M2-B3 A0–A3 四组消融实验。
审计性质：只读。未修改任何代码，未重跑 Isaac；所有数字来自 `runs/m2b3_episodes/` 已落盘产物与源码。

## 0. 快照与可复现性声明

- 审计时 `m2b/platform/isaac_sim.py` 为 1430 行，SHA256 `8BFEA2B6C26D884B85D17C53BDAC729E73B9B6D1BDCB0999DE4DCC8DD8EA1850`，mtime `2026-11-15 13:10:49`。审计进行中该文件被外部追加被动记录器 `MotionTracer`（配置项 `motion_trace_dir`，`isaac_sim.py:254-255`），`scripts/run_m2b3_episode.py:355,388` 同步新增 `--motion-trace-dir`；控制输出、容差、预算**未变**（逐项核对 :236-253）。因此本文代码行号按当前 1430 行版本给出，控制逻辑与 A* 四组实验（02:57–03:16）一致。
- 仓库无 `.git`（`git status` 返回 `not a git repository`），无法取出实验当时的字节版本；**参数以每组 `run_config.json` 为准**（它是 `dataclasses.asdict(config)` 的落盘副本，可视为实验真值）。
- 证据源：`runs/m2b3_episodes/m2b3_ablation_A0_20261115_025749_20261115_025750/`、`..._A1_20261115_030408_...`、`..._A2_20261115_031024_...`、`..._A3_20261115_031629_...` 的 `episode.json` / `run_config.json`，以及 `runs/m2b3_ablation_full.log`。

## 1. 调用链（决策 → 执行 → 回写）

| # | 环节 | 代码位置 | 关键事实 |
|---|---|---|---|
| 1 | 策略决策 | `scripts/run_m2b3_episode.py:126-206` | `plan_next_view(...)` 返回 `(camera_pose, diag)`；`diag` 键为 `candidate_id, group_key, family, gain, score, motion_cost, arm_cost_rad, n_scored, n_feasible, target_world, camera_xyz, fov_deg, map_frames, target_surface, failed_groups`（:185-203），**没有 `base_pose_world`** |
| 2 | 动作构造 | `m2b/platform/policies/local_greedy.py:37-56` | `RobotAction(f"local_{simulation_frame_id:06d}", MOVE_TO_VIEW, target_camera_pose_world=pose, preferred_base_pose_world=diag.get("base_pose_world")=None, standoff_m=0.55)` |
| 3 | 主循环 | `m2b/platform/runner.py:38-78` | obs → `policy.act` (:43) → `simulator.execute` (:44) → `simulator.update` (:47) → `policy.update` (:48)；`failed = status∈{FAILED,TIMEOUT} or not observation_valid` (:59)；连续 5 次失败终止 (:76-78) |
| 4 | 仿真入口 | `m2b/platform/isaac_sim.py:398-440` | 安全门 `_validate_action_safety` (:401-426) → `_dispatch` (:427) |
| 5 | 视角动作 | `isaac_sim.py:939-1012` | `_plan_base_for_target` (:945) → `_retract_arm` (:955) → 轨迹记录器 (:956-967) → `_drive_to` (:963) → 读实际位姿 (:968-974) → 失败判定 (:988-991) → 臂 IK/驱动 (:993-1008) → `_capture` (:1009) |
| 6 | 底盘规划 | `isaac_sim.py:1125-1209`、`m2b/motion/astar.py:81-124` | 候选位姿 = `preferred`(恒 None) + `derived_{standoff}`，standoff 依次 0.55 / 0.60 / 0.45 / 0.55 / 0.70 / 0.85 (:1143-1149)；A* 栅格 `res 0.05 m, margin 2.0 m, robot_radius 0.30 m` (:1111-1123) |
| 7 | 底盘控制 | `isaac_sim.py:1253-1419` | 逐航点（从 `index=1` 起）heading→(v,ω) 闭环，:1264-1324；随后原地 yaw 对齐 :1351-1392；`stop()+step(20)` :1393-1395 |
| 8 | 轮驱 | `isaac_sim.py:148-161` → `m2b/mobile/base.py:178-193` | 差速逆解 → `set_dof_velocity_targets`；`step(n)` = n 次 `app.update()` (:221-240) |
| 9 | 实际位姿 | `m2b/mobile/base.py:204-211` | `articulation.get_world_poses()`（chassis 根），**全流程唯一位姿来源** |
| 10 | 结果回写 | `isaac_sim.py:1086-1105` | `ActionResult(actual_camera_pose, actual_base_pose, actual_arm_state_rad, ...)` |
| 11 | 策略反馈 | `local_greedy.py:58-63` → `run_m2b3_episode.py:208-215` | 任一失败 → `retire(group_key)` |

## 2. 真实参数

（来源：`run_config.json` 的 `simulator_config`，与 `isaac_sim.py:226-258` 逐项一致）

| 参数 | 值 | 位置 |
|---|---|---|
| 底盘位置容差 `base_pos_tolerance_m` | **0.15 m** | `isaac_sim.py:236` |
| 航点容差 `base_waypoint_tolerance_m` | **0.06 m** | :238 |
| A* 末端松弛 `base_goal_slack_m` | **0.10 m** | :237，判定处 :1166 |
| yaw 容差 `yaw_tolerance_rad` | **2°** | :253；只在原地对齐环生效 :1354 |
| 航点预算 `waypoint_max_updates` | **900** | :242 |
| yaw 预算 `yaw_max_updates` | **300** | :243 |
| 臂预算 / 容差 | 360 updates / 0.03 rad | :244-245 |
| 收臂 `retract_updates` | 180 | :241 |
| 速度 | v_max 0.30、v_min 0.04 m/s、k_d 0.8 | :246-248 |
| 角速度（航点） | k_ω 1.6、ω_max 0.7 rad/s | :249-250 |
| 角速度（对齐） | k_ω 1.2、ω_max 0.6 rad/s | :251-252 |
| 轮半径 / 轮距 | 0.24 m / **0.62841034 m** | `m2b/mobile/base.py:33-34` |
| 轮速上限 / 阻尼 | 20 rad/s / 1.0e3 | `base.py:46-47` |
| 名义物理步长 | 1/60 s（默认） | `base.py:48`，实际值被 `SimulationManager.get_physics_dt()` 覆盖（`base.py:146`）**且未落盘** |
| A* 栅格 | res 0.05 m、膨胀 6 格 = 0.30 m、8 连通 | `astar.py:15-18,46-52` |

**sim time 与 updates 的关系**：预算单位是 `app.update()` 次数（`isaac_sim.py:240` 注释：`budget (updates == app.update calls)`）。仿真时间 = updates × physics_dt，但 dt 未被记录，因此四组实验的**真实仿真时长不可精确复原**；按名义 1/60 计，900 updates = 15 s，1220 updates ≈ 20.3 s。**未计入预算的运动**：每次动作先 `_retract_arm()` 180 次 update（:955, :1246-1251），每次成功动作末尾 `_capture()` 最多 240 次 update（:577），二者都不出现在 `detail["updates"]` 里。

## 3. A0 第 8/9 步失败的全部可提取证据

A0 与 A1 的 `episode.json` 逐帧数值**完全一致**（含时间戳字段除外），下列数据同时适用两组。

| 字段 | 第 8 步（`local_000008`） | 第 9 步（`local_000008`，重号） |
|---|---|---|
| 候选 / 分组 / 族 | `m2b1_t7_level_r1.15_a02_d+0.02` / `m2b1_g7:level` / level | `m2b1_t7_high_r1.45_a01_d+0.26` / `m2b1_g7:high` / high |
| gain / score / motion_cost | 53.0 / 443.53 / 0.1195 | 110.0 / 70.90 / 1.5515 |
| 目标相机位姿（世界） | (0.62223, 0.57751, 0.610) | (0.97183, 0.40555, 0.850) |
| `preferred_base_pose_world` | None | None |
| base_source | `derived_0.55` | `derived_0.55` |
| **计划底盘位姿** | **(0.67445, 1.12503, 0.300)，yaw −95.449°** | (1.37365, 0.78109, 0.300)，yaw −136.936° |
| **动作开始时实际位姿** | **(0.69591, 0.98620, 0.29746)，yaw −117.766°** | (2.24015, 0.82761, 0.31788)，yaw −1.740° |
| 路径长度 / 航点数 | 0.1000 m / 3 | 0.8500 m / 18 |
| updates | **1220** | **1220** |
| `timed_out` | true | true |
| `base_error_m` | **1.5937** | 1.2493 |
| `base_yaw_error_deg` | **93.71** | 156.78 |
| 动作结束时实际位姿 | (2.24015, 0.82761, 0.31788)，yaw −1.740° | (2.61416, 0.92906, 0.31793)，yaw 19.84° |
| 失败原因 | `base_move_incomplete` | `base_move_incomplete` |
| 观测 | 无新拍摄，沿用第 7 步 SensorFrame | 同 |

关键算术与推断：

1. **`updates = 1220 = 900 + 300 + 20`**（航点 900 + 对齐 300 + 收尾 20，:1266/:1352/:1394）。说明**航点索引 1 就超时**（此前无任何航点成功，否则总更新数必大于 1220），且 yaw 对齐环 300 次全部耗尽。`_drive_to` 返回的 `timed_out_waypoint`（:1418）**没有写进 `detail`**（:975-985 只取 `updates`/`timed_out`），上述结论只能靠这段算术反推。
2. **底盘姿态在崩塌，不在"慢慢移动"**：`robot.base_pose` 的 z 与倾角（底盘 Z 轴与竖直夹角 `acos(R[2,2])`）逐帧为
   `0.240 m / 0.27°`（第 7 步初）→ `0.29746 m / **16.62°**`（第 8 步初，即第 7 步动作结束时）→ `0.31788 m / **90.82°**`（第 8 步结束）→ 第 9、10 步维持 `0.318 m / 90.82°`。
   即第 7 步动作内底盘已前倾 16.6°，第 8 步动作内**侧翻到 90.8°**（底盘 Z 轴变成水平）。
3. **失败动作的实际位移 1.55 m**：从 (0.69591, 0.98620) 到 (2.24015, 0.82761)，Δ=(+1.5442, −0.1586)，模 1.5524 m，而计划只要求 0.10 m。这不是"没走到"，是"失控地走远了"。
4. **同一动作末端的相机位姿偏差**：第 8 帧 `poses.errors.planned_to_actual_translation_m = 0.16103 m`、`rotation 18.98°`，即第 7 步拍摄时相机已偏离计划 16 cm/19°，与底盘前倾一致。
5. **第 7 步动作内的臂位形大幅变化**：关节 `[-0.539,-1.039,2.686,-4.290,-1.056,-0.267]` → `[-0.717,-0.805,2.655,-1.821,0.754,-3.158]`（腕 6 轴翻转约 2.89 rad），相机伸展到底盘前上方 0.83 m、z=0.819（底盘 z=0.240）。
6. **A2/A3 的反证**：完全相同的候选 `m2b1_g9:level`（A0/A1 第 7 步执行的那个）在 A2/A3 被安全门以 `camera_inside_base` 拒绝（`runs/m2b3_ablation_full.log:1079-1080`），其后 A2/A3 底盘倾角全程 0.27–0.38°、z=0.240 不变，**未发生倾覆**。A0/A1 无安全门 → 执行了该动作 → 底盘翻倒。

缺失（精确复现所必需，均为 **unavailable**）：

- 逐 update 的底盘 xy/yaw/姿态、指令轮速与实际轮速、航点索引、剩余路径；
- A* 路径的**航点坐标**（只存了长度与个数）与栅格占用快照；
- `timed_out_waypoint`（代码里有，未落盘）；
- physics_dt 与每次动作的仿真时长、累计 sim time；
- 接触/碰撞状态、法向力、轮子打滑量、臂关节力矩；
- 场景接触对（臂↔机身、球轮↔地面）。

另需注意的记录口径问题：失败步的 `frames[i].observation_valid` 仍是 `true`（它来自上一次成功的 SensorFrame），真正的本次结果在 `steps[i].observation_valid=false`；`episode.json` 也没有写 `terminated_reason`（只在 stdout 的 `M2B3_EPISODE_RESULT` 行里）。

## 4. 对任务书 Case A–E 的判定

| 假设 | 判定 | 依据 |
|---|---|---|
| **A 预算不足** | **部分成立（放大器），不是根因** | 900 updates = 15 s，按实测推进速度 0.04–0.08 m/s 可走 0.6–1.2 m，是 0.05 m 栅格间距的 12–24 倍；正常步（第 2 步，12 航点、0.612 m）只用 883 updates。失败步是"零推进"，不是"推进太慢"。但一次失败固定烧掉 1220 updates + 退役 1 组，A0/A1 两次失败后即在 9 次捕获处 STOP（`terminated_reason=policy_stop`） |
| **B 停滞（stall）** | **现象成立，原因不成立** | 对 0.10 m 路径的航点 1，900 次 update 内始终未进入 0.06 m 容差；但同期底盘实际移动 1.55 m，属"不可控运动"而非静止 |
| **C 振荡（oscillation）** | **无法判定，且非首要** | 无逐帧轨迹，无法确认是否在航点附近来回；结局是单方向 1.55 m 逃逸 + 姿态翻转，形态不符有界振荡。yaw 300 次未收敛（93.7°/156.8°），底盘侧翻后平面 yaw 已失去意义，不能据此判振荡 |
| **D A*/差速不匹配** | **存在设计缺陷，非本次触发原因** | `_drive_to` 从 `index=1` 起（:1264）丢弃 A* 首点；0.05 m 栅格中心点 + 0.06 m 容差（容差 > 栅格间距）；纯点追踪、不用路径切向（:1267-1291）；A* 8 连通 + 0.30 m 膨胀使路径呈阶梯。第 8 步目标方位角 +98.6° 而车头朝 −117.77°，需侧向平移 + 22° 转向（推导位姿的固有几何）。但成功步里位移≈路径长度（第 2 步 0.612/0.507，第 5 步 0.736/0.646），说明正常情况下跟得住；1.55 m 逃逸超出该机理解释范围 |
| **E 完成判据** | **成立（判据缺口，放大器）** | 只看 xy 距离 0.15 m + `timed_out`（:988），yaw 只记录不判定；**无姿态/翻滚判据**（16.6° 继续跑、90.8° 仍只报 `base_move_incomplete`）；三层容差 0.06（航点）< 0.10（A* slack）< 0.15（成功门限）口径不一；`timed_out` 一票否决，即便最终落在 0.15 m 内也判失败 |
| **F（任务书未列）物理失稳/侧翻** | **成立，是直接原因（高置信）** | z 0.240→0.297→0.318，倾角 0.27°→16.62°→90.82°；`docs/evidence/mobile_base_report.md:99-106` 已记录该机型"无前球轮时静止前倾 ~30°、抬臂时 ~95°"，`同文件:120-122` 明确前球轮是**低摩擦滑动球、非可转向脚轮**；A2/A3 同一候选被安全门拒绝后全程未倾覆，构成自然对照 |

## 5. 候选根因排序与下一步测量

| 排序 | 候选根因 | 支持证据 | 需要的测量 |
|---|---|---|---|
| R1 | 底盘在第 7→8 步动作中失稳并侧翻（前倾 16.6° → 90.8°），此后一切容差判定失去意义 | 倾角/z 单调升级；`base_error` 1.59 m、逃逸 1.55 m；yaw 环 300 次不收敛 | 逐 update 的 `base_tilt_deg`/`base_z`（现有 tracer 已录 xy/yaw，**未录姿态**）；底盘与地面接触对数、支撑多边形 |
| R2 | 臂前伸 0.83 m + 低摩擦滑动球轮 → 动态失稳（第 7 步动作内触发） | 臂位形大改（腕翻转 2.89 rad）；拍摄时相机已偏 0.161 m/18.98°；历史 30°/95° 倾覆记录；A2/A3 安全门拒绝同候选后不倾覆 | 臂 q / q̇ / 关节力矩曲线；底盘 CoM 投影；球轮法向力 |
| R3 | 无停滞/无进展检测、无恢复：900 次 update 空转，失败后仅退役视角 | `updates=1220` 精确等于预算上限；A0/A1 两次失败即 STOP | 每 update 的 `path_progress_m`（tracer 已加）；失败分类（base/exec vs view） |
| R4 | 速度下限与栅格分辨率耦合：0.05 m 间距落在 `k_d·d` 死区（0.8×0.05=0.04 = v_min），底盘长期贴着最低速爬行 | 第 2 步 12 航点 883 updates ≈ 74/航点 ≈ 0.05 m ÷ 0.04 m/s × 60 Hz | 实测轮速 vs 指令轮速（tracer 已加）；`sim_time_s`/`physics_dt_s` |
| R5 | 目标底盘位姿为几何推导、无朝向约束，且丢弃 A* 首点 | 第 8 步需侧向平移；`preferred_base_pose_world` 恒 None | 路径切向与车头夹角分布；`timed_out_waypoint` 落盘 |

**不做代码修改**前提下，下一步只需一次带 `--motion-trace-dir` 的复跑（tracer 已在工作树中）拿到 R1/R3/R4 的判定数据；R1 还需补 `base_tilt_deg`、`base_z`、接触对数三项字段——当前 tracer 把 `contact_state`/`collision_state` 写死为 `"unavailable"`（`isaac_sim.py:1320-1321,1345-1346,1388-1389`）。

## 6. LocalGreedy 的退役策略是否成立

**是"任一 FAILED 即退役"**：`local_greedy.py:58-63` 把 `status∈{FAILED,TIMEOUT}` 或 `not observation_valid` 一律交给 `_on_failure`，`run_m2b3_episode.py:208-215` 无条件把该候选的 `group_key` 加入 `state["failed"]`，下一轮 `plan_next_view` 以 `failed_keys` 排除整组。不区分失败来源（视角安全 / 观测质量 / 底盘执行）。

**对 `base_move_incomplete` 不成立**，理由三条：

1. 因果错位：失败原因是底盘执行层（侧翻），与该视角的增益/可达性无关；退役该组等于把执行故障记成视角故障。
2. 代价实测：A0/A1 连续退役 `m2b1_g7:level`、`m2b1_g7:high` 后，planner 返回 `None` → `STOP`（`local_stop`，`terminated_reason=policy_stop`），12 步预算只用了 9 次捕获；A2/A3 在 4 步内退役 3 组（`m2b1_g9:level`、`m2b1_g8:level`、`m2b1_g8:under_low`，`runs/m2b3_ablation_full.log:1080,1084,1086`）。
3. 观测已失效：失败后 `sensor` 仍是上一帧、底盘已偏离，此时按"该视角不可行"重排，等于用陈旧状态做决策（A0 第 9 步候选从 level 跳到 high、motion_cost 1.55 即此效应）。

建议改为按失败类别分流：视角级失败（`view_safety_rejected:*`、`INVALID_OBSERVATION`、`arm_ik_failed_at_actual_base`）→ 退役该 group；底盘/执行级失败（`base_move_incomplete`、`arm_move_incomplete`）→ 进恢复流程（重定位、限次重试、或直接中止该 episode 并标注 `base_upset`），**不退役视角**。

## 7. 结论

`base_move_incomplete` 在本批 A0–A3 中不是"预算不够"或"A* 跟踪抖动"，而是**底盘物理失稳**：第 7 步动作内底盘前倾到 16.62°（z 0.240→0.297），第 8 步动作内继续翻到 90.82°（z=0.318），控制器仍按平面假设用 0.06 m 航点容差追一个 0.10 m 的路径，900 次 update 内既未收敛也无法感知自身姿态，最终以 1.55 m 的逃逸位移和 1.59 m 的位置误差报 `base_move_incomplete`。平台侧的放大因素有三个：无姿态判据、无停滞检测、任一失败即退役视角。A2/A3 用安全门挡掉了同一个危险候选（`camera_inside_base`），底盘全程未倾覆——这既是本结论的对照证据，也说明"安全门恰好充当了姿态保护"是偶然而非设计。
