# M3-2 数据契约：证据快照、Sidecar、ScanContext / ScanDecision、Motion Backend

> 本文件是 M3-2 批次 1 的**冻结接口**。任何下游（全局视角、VLM、离线报告）只依赖这里写明的字段与校验规则；字段名、单位、枚举值、语义一旦发布即视为契约，变更必须升版本号。
>
> 三个版本号（互相独立，不要混用）：
>
> | 契约 | 版本常量 | 值 |
> | --- | --- | --- |
> | 证据快照 | `EVIDENCE_SCHEMA_VERSION` | `m3-2.1` |
> | Patch 索引 | `PATCH_SCHEMA_VERSION` | `patch-1` |
> | 扫描上下文/决策 | `VLM_CONTRACT_VERSION` | `m3-2.scan-io.1` |
> | Sidecar 索引文件 | `INDEX_SCHEMA` | `m3-2-evidence-index.1` |

---

## 1. `ReconstructionEvidenceSnapshot`

每个被接受的 `map_version` 一份。JSON 顶层键（按 `as_dict()` 实际输出）：

| 字段 | 类型 | 语义 |
| --- | --- | --- |
| `schema_version` | str | `m3-2.1` |
| `map_version` | int | 该证据对应的地图版本；`map_v<NNNNNN>` 目录名由它决定 |
| `observation_id` | str \| null | 触发该版本的观测（`obs_%06d`）；bootstrap 版本可为 null |
| `decision_step` | int | harness 的决策步计数 |
| `episode_id` / `run_id` | str | 归属 |
| `created_utc` | str | ISO-8601 UTC |
| `patch_size_m` | float | patch 边长（默认 0.15） |
| `patch_count` | int | 本版本**全部** patch 数（不是截断后的数量） |
| `patches` | list | 逐 patch 细节，最多 `max_patches` 条（最差优先） |
| `aggregates` | dict[str, MetricValue] | 场景级聚合，**永远覆盖全部 patch** |
| `surface_frontiers` | list[FrontierBin] | 表面前沿簇（最多 `max_frontiers`），`kind="surface"` |
| `unknown_frontiers` | list[FrontierBin] | 自由/未知边界簇，`kind="free_unknown"` |
| `unexplored_view_directions` | list[DirectionBin] | 26 方向直方图（按未覆盖降序） |
| `candidate_potentials` | list[CandidatePotential] | 候选位姿收益（调用方传入候选时才有） |
| `unavailable_metrics` | list[str] | 审计用：本版本**任意位置**（任一 patch、聚合、module 级）不可用的指标 id 并集 |
| `metric_provenance` | dict[str, str] | 指标名 → `family.metric.vN` |
| `computation_time_s` | float | 本次 build 墙钟耗时 |
| `computation_cost` | dict[str, float] | 分族耗时、缓存经济、地图内存、patch 数等（见 §1.4） |
| `frame_fingerprint` | str | `sha1("map_version=<v>;" + depth.float32 bytes)[:16]` |
| `notes` | list[str] | 截断、缓存、降级等人类可读说明 |

### 1.1 `MetricValue`

```json
{
  "name": "reliability_score",
  "value": 0.732674,
  "unit": "ratio",
  "valid_range": [0.0, 1.0],
  "availability": "degraded",
  "provenance": "reliability.score.v1",
  "unavailable_reason": null,
  "sample_count": 607,
  "inputs": ["patch_voxels"]
}
```

硬校验（构造时执行，不靠文档约束）：

- `availability == "unavailable"` → `value is None` 且 `unavailable_reason` 非空；
- `availability != "unavailable"` → `value` 非 None 且落在 `valid_range` 内；
- `unit` 必须来自契约常量表；`provenance` 必须匹配 `family.metric.vN`。

`availability` 三级语义：`available` = 输入齐全；`degraded` = 算出来了但输入是兜底（例如无采样数用体素观测计数、部分体素无历史返回）；`unavailable` = 不算。

### 1.2 `PatchEvidence`

```json
{
  "patch_id": "p_11_9_6",
  "status": "under_sampled",
  "completeness": {"completeness_score": {...}, "...": {}},
  "reliability":  {"reliability_score": {...}, "...": {}},
  "exploration":  {"undone_fraction": {...}, "...": {}},
  "notes": []
}
```

- `status` ∈ `well_observed / under_sampled / unreliable / unexplored / mixed`，裁定顺序见质量指标文档 §3.5。
- 三族 dict 的键稳定；某指标不可用时仍在 dict 中，值为 `unavailable` 的 `MetricValue`（不省略键）。
- patch 的几何（质心/体素数/面积/法向）在 `SurfacePatchIndex.records()`，**不重复塞进每个快照的 patch 条目**；快照只携带指标与状态。需要几何时用 `patch_index.record(patch_id)` 或从 `FrontierBin.patch_ids` 反查。

### 1.3 `FrontierBin` / `DirectionBin` / `CandidatePotential`

| 类型 | 字段 |
| --- | --- |
| `FrontierBin` | `frontier_id`（`sf_*` / `fu_*`）、`kind`、`centroid_world_m`、`count`、`patch_ids`（≤8）、`mean_undone_fraction` |
| `DirectionBin` | `direction_index`（0–25）、`direction`（归一化 `[x,y,z]`）、`surface_voxels_uncovered`、`patch_ids`（≤8） |
| `CandidatePotential` | `candidate_id`、`camera_pose_world_optical`（4×4）、`predicted_surface_gain`、`predicted_free_unknown_gain`、`predicted_total_gain`、`frontier_ids`、`patch_ids`、`available`、`unavailable_reason` |

上限语义：`max_frontiers` 只截**列表**；`aggregates.surface_frontier_voxels` 等始终是全图值，因此列表 `count` 之和可以小于聚合。

### 1.4 `computation_cost` 键

`completeness_s`、`reliability_s`、`exploration_s`、`assemble_s`、`total_s`、`cache_hits`、`cache_misses`、`cache_evictions`、`cache_hit_rate`（**本次 build 增量**）、`cache_hits_total`、`cache_misses_total`（builder 生命周期累计，键名区分）、`touched_patches`、`patch_count`、`snapshot_metric_values`、`map_memory_mb`；`measure_memory=True` 时另有 `peak_python_mb`。

---

## 2. Sidecar 存储契约（`sidecar.py`）

### 2.1 布局（全部相对 memory root）

```
agent_memory/episodes/<episode_id>/evidence/
    index.json                       # 版本清单（m3-2-evidence-index.1）
    builder_state.json               # 可选：增量缓存检查点
    map_v000000/evidence.json        # 一个版本一份，写一次不再改
    map_v000001/evidence.json
```

一个 `map_version` 恰好对应一个 `map_v%06d` 目录；`list_versions()` 只认这个宽度。

### 2.2 规则

| 规则 | 行为 |
| --- | --- |
| 原子写 | 先写 `<name>.tmp` 再 `os.replace`；崩溃只会留下旧文件或新文件 |
| 不覆盖 | 同一版本重复写抛 `FileExistsError`；`overwrite=True` 才允许 |
| schema 校验 | `schema_version != m3-2.1` 抛 `ValueError`，拒绝静默混版本 |
| 相对路径 | index 里只存 POSIX 相对路径（如 `episodes/a/evidence/map_v000004/evidence.json`），**永不写绝对路径** |
| 损坏隔离 | `index.json` 解析失败 → 重命名为 `index.json.corrupt-<utcstamp>` 并重建空索引；`evidence.json` 损坏 → 抛 `ValueError`，不悄悄修复 |
| 无点云 | 只写 JSON 指标；patch 几何是质心/计数/法向三元组，**不写第二套点云** |
| 历史查询 | `patch_history(patch_id, family, metric)` 返回 `[(version, value_or_None)]`，patch 缺席的版本保留 `None` 而不是跳过 |

### 2.3 可用查询

`write(snapshot, overwrite=False) -> str`（返回相对路径）、`read(map_version)`、`latest()`、`list_versions()`、`index()`、`patch_history(...)`、`save_state(payload)` / `load_state()`、`query_patches(status=None, limit=64)`。

---

## 3. `ScanContext` / `ScanDecision`（冻结的 agent I/O）

### 3.1 `ScanContext`（只读、可序列化、无 GT）

| 字段 | 类型 | 语义 |
| --- | --- | --- |
| `contract_version` | str | `m3-2.scan-io.1` |
| `episode_id` / `run_id` | str | 归属 |
| `decision_step` / `map_version` | int | 决策时的步数与地图版本 |
| `observation` | `ObservationRef` | 当前帧：`observation_id`、`simulation_frame_id`、depth/rgb/target_mask 产物路径（相对）、`intrinsics`、`valid_depth_ratio`、`valid_target_pixels`、`observation_valid`、`invalid_reason`、`pose_source` |
| `camera_pose_world_optical` | 4×4 list | camera_optical → world |
| `robot_state` | dict | 底盘位姿、关节角、位姿来源（**观测，不是控制指令**） |
| `accumulated_cloud_ref` / `accumulated_point_count` | str / int | 累计点云的渲染引用与点数；不内嵌点 |
| `render_refs` | list[`RenderRef`] | 视图：`view_id`、`path`、位姿、宽高、点数 |
| `evidence` | dict[str, `EvidenceSummary`] | 三族证据摘要：`family`、`aggregates`、`worst_patches`、`unavailable_metrics` |
| `candidate_proposals` | list[`CandidateProposal`] | 候选：`candidate_id`、`pose`、三类收益、`target_patch_ids`、`frontier_ids`、`feasible`、`feasibility_reason` |
| `observation_history` | list[`ObservationGain`] | `observation_id`、`decision_step`、`valid`、`new_surface_voxels`、`new_free_voxels`、`map_version_after` |
| `region_hint` | str \| null | 48 区仅作提示，**不是依赖** |
| `gt_present` | bool，恒 False | 校验器硬拒 True |
| `notes` | list[str] | 附加说明 |

`validate_context()` 拒绝：`gt_present=True`；缺三族证据；含任何控制字段（`FORBIDDEN_CONTROL_FIELDS`：`velocity`、`velocit*`、`wheel`、`speed`、`joint`、`torque`、`trajectory`、`waypoint`、`control`、`throttle`、`angular`、`linear`、`steer`、`twist`）。`robot_state` 子树例外（它是观测），但 `ScanDecision` 上仍禁。

### 3.2 `ScanDecision`（唯一输出形状）

| 字段 | 类型 | 语义 |
| --- | --- | --- |
| `contract_version` | str | 必须等于上下文的版本 |
| `action` | enum | `continue / select_view / verify_region / stop_proposed / uncertain` |
| `based_on_map_version` | int | 必须与 `context.map_version` 一致 |
| `target_patch_ids` / `target_frontier_ids` | list[str] | 必须存在于上下文证据中 |
| `candidate_id` | str \| null | `select_view` 时必填且必须在 `candidate_proposals` 里 |
| `suggested_camera_pose_world_optical` | 4×4 \| null | 建议目标位姿（**不是关节角/轮速**） |
| `claims` | list[`EvidenceClaim`] | `claim`、`metric_id`、`value`、`unit`、`threshold`、`source` |
| `stop_evidence` | `StopEvidence` \| null | `summary`、`verified`、`unverified`、`blocking_conditions`、`remaining_unknown_frontier_count`、`remaining_undone_fraction` |
| `rationale` | str | 决策理由 |
| `uncertainty_reason` | str \| null | `uncertain` 时必填 |
| `agent_name` | str | 决策来源（如 `legacy_greedy`、`mock_vlm`） |

`validate_decision(decision, context)` 拒绝：版本不匹配；含控制字段；`select_view` 无 `candidate_id` 或候选不在上下文；`verify_region` 无 `target_patch_ids`；`stop_proposed` 无 `stop_evidence` 或 `blocking_conditions` 非空；`uncertain` 无 `uncertainty_reason`；patch/frontier id 不在上下文中。`assert_valid_decision()` 用于生产路径开关式断言。

**VLM 输出边界**：决策只能是"看哪、验哪、停不停"，**永不输出底盘速度、机械臂关节角、控制轨迹**。执行层（Motion Backend）是唯一能把位姿目标变成运动的地方。

---

## 4. Motion Backend 契约（`motion_backend.py`）

| 类型 | 字段 |
| --- | --- |
| `CameraPoseGoal` | `pose_world_optical`、`target_patch_ids`、`candidate_id`、`quality_goal`、`map_version`、`metadata` |
| `PoseFeasibility` | `feasible`、`reason`、`ik_ok`、`clearance_m`、`work_distance_m`、`base_pose_world`、`detail` |
| `TimedPose` | `t_s`、`q_rad`、`base_pose_world`、`camera_pose_world_optical`（为未来时间参数化轨迹预留） |
| `MotionPlan` | `plan_id`、`goal`、`feasibility`、`q_goal_rad`、`base_pose_world`、`waypoints_world`、`trajectory`、`duration_estimate_s`、`metadata` |
| `ExecutionResult` | `plan_id`、`status ∈ {ok, failed, aborted, not_executed}`、`reached_camera_pose_world_optical`、`position_error_m`、`detail` |

`MotionBackend` 协议只有 `name`、`capabilities`、`plan(goal)`、`execute(plan)`。

`LegacyMotionBackend` 是 M2-B4 链路的 Adapter：

- 未注入 planner → `plan()` 返回 `feasible=False, reason="legacy_planner_not_wired"`（**诚实拒绝**，不假装规划成功）；
- 未注入 simulator → `execute()` 返回 `not_executed`；
- 两者都在时，把目标位姿包成 `ActionType.MOVE_TO_VIEW` + `Transform(camera_optical→world)` 交给既有 `simulator.execute`；
- `capabilities()` = `{backend: "legacy_m2b4", planner_wired, executor_wired, supports_trajectories: False, supports_base_replan: True}`。

边界：本批**没有**修改 `m2b/motion/`、`m2b/mobile/`、`m2b/platform/isaac_sim.py` 的运动链路；质量评估/全局视角/VLM 都不得直调轮速或关节控制器。未来要返回时间参数化轨迹时，扩 `TimedPose` / `trajectory` 字段即可，不需要改本契约的形状。

---

## 5. GT 隔离契约

| 层 | 允许接触 GT？ | 强制手段 |
| --- | --- | --- |
| `agent_harness/evidence/**` | 否 | API 无 GT 参数；单测检查无 `evaluation`/mesh import |
| `agent_harness/vlm_contracts.py` | 否 | `validate_context` 硬拒 `gt_present=True` |
| harness 在线路径 | 否 | `EPISODE_END` 只写 `evaluation_persisted_by_runner: bool`，不落 evaluation 数值 |
| `scripts/run_m3_2_evidence_experiment.py`（E7） | 是，**仅离线** | GT 只在实验脚本内 `load_reference_mesh`，结果写 `report.json` 的 E7 段 |
| `m2b/platform/episode.py` / `isaac_sim.py` | 是（既有行为） | 磁盘 `record.json`/`episode.json` 含 GT 字段，离线评价合法 |

`tests/test_m2b3_gt_isolation.py` 继续守着"在线模块不得 import 评估器"；M3-2 新增的守护测试在 `tests/test_m3_2_integration.py`。

---

## 6. 版本与稳定性承诺

1. **patch id 跨版本稳定**：只由世界坐标 cell 决定，map 增长不会重编号；消失的 patch（理论上不发生，因为表面单调）在历史查询里以 `None` 出现。
2. **指标键稳定**：contracts 的 `PROVENANCE` 表是唯一真相；新增指标必须加 `family.metric.vN` 并升 `EVIDENCE_SCHEMA_VERSION`。
3. **不可用原因字符串是契约的一部分**：报告里可以直接按字符串聚合，改词要升版本。
4. **快照自描述**：`as_dict()` 自带 `schema_version` 与 `metric_provenance`，离线读者不需要读代码即可解释每个数字。
5. **不写绝对路径**：跨机器/跨容器搬运 `agent_memory/` 不会因路径失效。

---

## 7. 与 M3-1 memory 的关系（不重复存几何）

| 数据 | 唯一来源 | 证据层做什么 |
| --- | --- | --- |
| 体素地图 | `BeliefMap` / 平台 `TargetEnvMap` | 只读；不复制、不改融合 |
| 点云 | 平台累计点云（`_points`）/ M3-1 memory 观测 arrays | 只在 `accumulated_cloud_ref` 里引用；不落第二套 |
| 观测数组 | `<memory_root>/episodes/<eid>/observations/obs_*/arrays.npz` | sidecar 只写指标 JSON |
| Agent 状态 | `<memory_root>/episodes/<eid>/agent_state.json` | 证据层不写、不读 GT |
| 证据 | `<memory_root>/episodes/<eid>/evidence/map_v*/evidence.json` | 本层新增，按 `map_version` 一一对应 |

一句话：**几何只有一个来源，质量证据是挂在 `map_version` 上的旁路数据（sidecar），可以随时删掉而不影响扫描。**
