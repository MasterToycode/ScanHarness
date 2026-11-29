# M3-2.2 三层世界模型设计（Unified World Model）

> 版本：`m3-2.2.world.1`（`agent_harness/world/types.py::WORLD_SCHEMA_VERSION`）
> 范围：本批只描述**在线状态**。不接真 VLM、不改 `m2b/**`、`rgbd_recon/**`、IK 与底盘核心。

## 1. 为什么需要三层，而不是一张图

M2-B4 迭代里，目标和环境共用两张 `VoxelMap`，但语义、分辨率、更新时机、可信度全不同：

| 维度 | Target Reconstruction Map | Global Environment Map | Robot & Sensor State |
| --- | --- | --- | --- |
| 内容 | 被扫描物体表面（飞机机身）+ 未观测空间 + frontier | 工作台/地面/障碍物、占用/自由/未知 | 底盘、机械臂、相机的实测位姿与执行状态 |
| 来源 | 相机深度 + target_mask，经 `VoxelMap.update` 融合 | 相机深度（无 mask 部分）经环境图融合 | 机器人 FK/实测位姿 + 上一次执行结果 |
| 分辨率 | 0.02 m（生产）/ 0.05 m（测试） | 0.04 m（环境图 spec） | 连续量，无体素 |
| 三种状态 | UNKNOWN / FREE / SURFACE（+ done、dirs 方向位） | UNKNOWN / FREE / SURFACE（环境不区分"已观测方向"） | 无体素状态，只有"实测/命令/未知"字段 |
| 是否可信去驱动决策 | 是（Evidence 的输入） | 是（可行性/碰撞的输入） | 是（版本/一致性检查的输入） |
| 绝不允许 | 把 UNKNOWN 当 FREE | 用 GT mesh 补全环境 | 把命令位姿当实测位姿 |

把它们混成一张图会立刻产生三类错误：环境表面被当作目标覆盖率（虚高）、目标的 UNKNOWN 被当作可走空间（撞）、命令位姿被当作已到达（假装成功）。所以本批把三层拆成独立容器，只在 `WorldState` 里并列引用，**没有**跨层融合函数。

## 2. 聚合容器：`WorldState`

`agent_harness/world/types.py` 定义 `WorldState`，字段：

```
schema_version / episode_id / run_id / decision_step
map_version / env_version / state_version / evidence_version
target: TargetLayerSnapshot
environment: EnvironmentLayerSnapshot
robot_sensor: RobotSensorState
notes: tuple[str, ...]
```

四个版本是契约核心：

- `map_version` —— `BeliefMap` 拥有；只有被接受的观测（`accepted=True`）才 +1。
- `env_version` —— `EnvironmentMapAdapter` 拥有；环境图 4 个计数器 `(n_surface, n_done, n_free, n_frames)` 变化时 +1。
- `state_version` —— `WorldModel` 拥有；每摄取一帧观测 +1（无论地图是否变化）。
- `evidence_version` —— 构建该 `WorldState` 时所用 Evidence 快照的 `map_version`；等于 `map_version` 才代表"证据与地图同步"，否则写出 `notes`。

`WorldState.as_dict()` 输出 `versions{...}` 子对象和 `target / environment / robot_sensor` 三个独立子对象，JSON 里可以直接看出哪一层缺失（缺失层写 `status="unavailable"` 与原因，而不是空对象冒充）。

## 3. 第 1 层：Target Reconstruction Map

构建器：`agent_harness/world/target_layer.py::build_target_layer(belief, *, evidence, pointcloud_ref, accumulated_points, max_regions, max_frontiers, max_patches, status, notes)`。

内容（`TargetLayerSnapshot`）：

- 体素统计：`surface_voxels / done_voxels / free_voxels / frontier_voxels`、`est_coverage`（`n_done / n_surface`，**只作参考，不是 GT 覆盖率**）。
- 区域：`observed_regions` / `unknown_regions`（最多 `max_regions`，按已观测表面积降序）。
- 表面 patch：来自 `EvidenceSnapshot.patches`，按状态优先级截断（`unreliable < under_sampled < unexplored < mixed < well_observed`），保留 `patch_count` 与 `patches_truncated` 标记。
- frontier：surface/free-unknown 两类 bin，按体素数量降序，最多 `max_frontiers`。
- `uncertainty`：**唯一诚实的写法**

```json
{
  "per_voxel_confidence": null,
  "confidence_basis": "not modelled: VoxelMap has no per-voxel confidence field",
  "unavailable_metrics": ["per_voxel_confidence", "observation_timestamps"],
  "unknown_surface_voxels": <frontier 体素数>
}
```

`VoxelMap` 本身没有逐体素时间戳/置信度（M3-1 审计已确认），所以这里不发明一个"看起来像置信度"的数字。`belief.voxel_history` 提供了 `obs_count/first_step/last_step` 的只读视图，用于 Evidence 的完整性指标；但**不在世界模型里**把它包装成概率。

## 4. 第 2 层：Global Environment Map

适配器：`agent_harness/world/env_map.py::EnvironmentMapAdapter(target_env, *, workspace_bounds=None, robot_footprint_radius_m=None, res_override=None)`。

- `refresh()`：读取环境图的 4 个计数器，若变化则 `env_version += 1`。`version` 属性读取时也做一次 O(1) 检查，因此不会拿到陈旧版本号。
- `snapshot()`：产出 `EnvironmentLayerSnapshot`，含 `occupancy_summary{occupied, free, unknown, unknown_fraction}`、`obstacles{count, z_band, bbox}`、`support_objects{identified:false, floor_voxels, elevated_voxels}`、`workspace_bounds`、`robot_footprint_radius_m`、`target_clearance_m`、`occupancy_ref`。
- `export_npz(path)` / `restore_npz(path)`：8 键格式（`res_m / dims / lo_m / state / dirs / done / env_version / fingerprint`），原子写；restore 后 `n_frames=0`、只还原环境层（target 图为空），这些偏差写进 docstring 和测试。
- **UNKNOWN 永不并入 FREE**：`unknown_voxels = n_voxels - occupied - free`，任何计数陈旧导致 `unknown < 0` 时抛 `RuntimeError` 而不是 clamp。
- 不用 GT 补全：适配器只读 `target_env.env`，不知道也不访问 `ground_truth_mesh`。

## 5. 第 3 层：Robot & Sensor State

构建器：`agent_harness/world/robot_state.py::build_robot_sensor_state(observation, *, chain=None, commanded_pose=None, execution=None, frame_age_steps=None, state_version=0)`。

内容（`RobotSensorState`）：

- `base_pose{position, yaw, matrix_world_base, linear_velocity_mps: null, angular_velocity_radps: null}`
- `arm{joint_positions_rad, joint_velocities_radps: null, joint_limit_margin_rad: null, end_effector_pose_world}`
- `camera{pose_world_optical, intrinsics, extrinsics_translation_m, timestamp_s, observation_valid, frame_age_steps, depth_valid_ratio}`
- `transforms{world_base, base_arm, base_ee, ee_camera}` —— 四段变换各自 4×4，键名与 `m2b/platform` 一致
- `commanded_camera_pose_world_optical`（计划值，与实测值分开）
- `consistency`：`transforms_ok / notes / max_abs_delta`；自检链路 `world_from_base ∘ base_from_arm ∘ fk(q) ∘ mount ≡ camera_pose`，实测 delta 2.776e-17，注入 1 cm 误差时 `ok=False`
- `unavailable`：`["base_velocity", "arm_joint_velocities", "pose_uncertainty", "ee_pose", "joint_limit_margin"]`（`ee_pose` 仅当 `chain` 缺失时）

**关键实现事实**：`chain.fk(q)` 返回 `base_link → wrist`，不含安装板；`base_from_arm` 是 `arm_base → base_link` 常量。所以 `T_base_ee = base_from_arm · fk(q)`，漏掉这一项会差 0.42 m（`world-robot` 子代理实测），这是本层最容易写错的一行。

速度/协方差/接触力在本仓不存在（审计 G 表已记），因此字段写 `null` 并列入 `unavailable`；`observation.robot` 只有 4 字段，不虚构。

## 6. 更新时机与调用链

每摄取一帧观测，`WorldModel.update_from_observation` 做四件事，顺序固定：

1. `env_adapter.refresh()` —— 先让环境版本追上真实计数；
2. `build_target_layer(...)` —— 从 `belief` 读目标统计与 Evidence patch；
3. `env_adapter.snapshot()` —— 生成环境层；
4. `build_robot_sensor_state(...)` —— 用同一 `observation` 与 `state_version+1` 生成机器人层。

然后组装 `WorldState`，检查 `evidence.map_version == map_version`，不一致写 note 并照实记录 `evidence_version`（不修正、不隐瞒）。

在线闭环里它只在**融合之后**被调用（`scan_loop_v2.py` 的顺序：evidence → candidates → world → snapshot → decision），因此快照看到的地图与决策依据一致。

## 7. 不变量（测试已覆盖）

1. `target` 与 `environment` 是两个对象，字段互不包含（`TestWorldModel.test_layers_are_separate`）。
2. `occupied + free + unknown == dims.prod()`，且 `unknown > 0` 时 `unknown_fraction ∈ [0,1]`。
3. `state_version` 严格 +1/帧；`map_version` 单调不减；`env_version` 单调不减。
4. 机器人层速度/协方差为 `null` 且列在 `unavailable`；`transforms_ok` 由四段链自检得出。
5. 任何一层缺数据时 `status != "available"`，并写明原因；不允许用 0 冒充"没有"。
6. 三层 JSON 中不得出现 `ground_truth` / `gt_*` 键（`TestGroundTruthIsolation`）。

## 8. 已知限制

- 目标层没有逐体素置信度、时间戳、观测次数（证据层有 `obs_count`，世界模型不重复暴露）。
- 环境层 `restore_npz` 不还原 target 图、不还原 `MapSpec` 规则与 `n_frames`；只保证数组与 `env_version` 逐元素一致。
- 环境层 `support_objects.identified=false`：没有语义标签，只有几何统计（地面/抬高体素计数）。
- 机器人层无速度/力矩/协方差/接触传感器；`pose_uncertainty_m` 恒 `null`。
- `est_coverage` 仍是 `n_done/n_surface`，分母为"已发现表面"，会高估真实覆盖率（审计已记录，本批不改口径）。

## 9. 与上一层的衔接

- 输入：`ObservationBundle`（`m2b/platform/observation.py`）、`BeliefMap` 与 `EvidenceSnapshot`（`agent_harness/`）。
- 输出：`WorldState` → `SnapshotBuilder.build(...)` → `ScanStateSnapshot`（VLM 唯一输入，见 `M3_2_2_VLM_CONTRACT.md`）。
- 本批新增文件全部在 `agent_harness/world/` 与 `agent_harness/` 顶层，冻结区零修改（`M3_2_2_COMPATIBILITY` 节见实现报告）。


## 10. 实现补充（本批收尾修订）

- 目标层 patch 现在携带几何：`PatchEvidence` 新增 `centroid_world_m / voxel_count / area_estimate_m2 / normal_world`（证据层从 patch index 抄写），因此 `target_map.patches[*]` 的质心/体素数不再恒为 0；`TargetLayerSnapshot` 仍是截断后的摘要，不含体素数组。
- patch 状态排序改用枚举 `.value`（`PatchStatus.UNDER_SAMPLED` -> `under_sampled`），此前 `str(enum)` 使优先级映射全部落到默认值，截断顺序不可信。
- `WorldState` 三层的时间戳/版本仍由各自 owner 维护；`SnapshotBuilder` 不重新计算任何地图量，只做拷贝、截断与索引。
