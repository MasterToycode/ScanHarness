# M4-3.2 Batch 1 兼容性审计（契约字段 ↔ 现有生产数据）

- **状态**：`FROZEN`
- **版本**：`m4-3.2.b1.2.compat.1`
- **日期**：2026-11-21
- **上游**：`docs/M4_3_2_BATCH1_CONTRACT.md`（`m4-3.2.b1.contract.1`）、`docs/schemas/m4_3_2/{global_assessment,global_planning_intent,experience_ledger,completion_assessment}.schema.json`（`m4-3.2.ga.3` / `m4-3.2.gpi.3` / `m4-3.2.el.3` / `m4-3.2.ca.3`，v1.2）、四份只读审计 `docs/M4_3_2_audit/B1_{A_world_model,B_spatial_memory,C_candidates_vlm,D_exec_completion}.md`
- **方法**：① 逐字段读 4 份 schema（权威字段名以 schema 的 `required` + 属性名为准）；② 对每个字段在审计 §5 字段表中查生产来源；③ 对 12 个关键争议点（版本语义、commanded/execution、region 绑定、qa_gain、prediction_error、evidence_refs、completion 阈值）直接读源码复核 `file:line`；④ 复核不到的一律 `NOT_IMPLEMENTED`，并写"当前最接近的实现"。**行号为 2026-11-21 磁盘快照，任何改动后需重校。**
- **分类口径**：`EXISTING_DIRECT` 同义可直接映射 / `EXISTING_TRANSFORMED` 需换算（4×4→位置+前向量、计数→比率、词表重命名）/ `PARTIAL` 字段存在但恒空·恒 null·仅内存·仅离线·仅 prompt 侧 / `NOT_IMPLEMENTED` 完全不存在 / `DEFERRED` 本批不该实现。

## §1 契约字段 ↔ 生产字段总表

> 来源模块简称：`snap`=agent_harness/world/snapshot.py，`tgt`=world/target_layer.py，`rs`=world/robot_state.py，`ev`=evidence/*，`loop`=scan_loop_v2.py，`vlm`=vlm_live.py，`sg`=stop_guard.py，`rec`=recording/*。

### metadata（6）

| 新契约字段(JSON path) | 现有生产字段(文件:行) | 来源模块 | 分类 |
|---|---|---|---|
| `metadata.assessment_id` | 无；最近 `metadata.snapshot_id`（snap `snap_{step}_map{ver}`） | snap:634,698 | NOT_IMPLEMENTED |
| `metadata.episode_id` | `metadata.episode_id` | snap:705 | EXISTING_DIRECT |
| `metadata.episode_step` | `metadata.decision_step` | snap:707 | EXISTING_DIRECT |
| `metadata.observation_count` | `map_version`（= 接受观测帧计数） | belief.py:426-427 → snap:701 | EXISTING_DIRECT |
| `metadata.generated_at` | `metadata.timestamp_utc` | snap:700 | EXISTING_TRANSFORMED |
| `metadata.decision_mode` | 无；policy 名只在 CLI/run 目录，未进任何快照 | loop 无写入点 | NOT_IMPLEMENTED |

### versions（8）

| 新契约字段 | 现有生产字段 | 来源 | 分类 |
|---|---|---|---|
| `versions.map_version` | `metadata.map_version`（接受帧计数，非内容版本） | snap:701；belief.py:426-427 | EXISTING_DIRECT |
| `versions.map_content_version` | 无；最近 `EpisodeMapStore` 的 `content_hash`（只记录不比较、不外发） | rec/map_store.py:625-629 | NOT_IMPLEMENTED |
| `versions.env_version` | env meta `version`，签名 `(n_surface,n_done,n_free,n_frames)` | world/env_map.py:232-253 | EXISTING_DIRECT |
| `versions.env_content_version` | 无；最近 env npz 导出（无内容哈希） | world/env_map.py:232-253 | NOT_IMPLEMENTED |
| `versions.state_version` | `metadata.state_version`（每次 update 无条件 +1） | world_state.py:119 → snap:703 | EXISTING_DIRECT |
| `versions.evidence_version` | `metadata.evidence_version`，实现上是 map_version 的别名 | world_state.py:143-147 → snap:704 | EXISTING_TRANSFORMED |
| `versions.candidate_pool_version` | 无；最近候选签名只做缓存键，不出现在落盘 | snap:805 | NOT_IMPLEMENTED |
| `versions.*.{availability,semantics}` | 无（契约层注释字段） | 契约 §4 | DEFERRED |

### robot（17）

| 新契约字段 | 现有生产字段 | 来源 | 分类 |
|---|---|---|---|
| `robot.availability` | `meta.status`（AVAILABLE/DEGRADED）+ `unavailable` 列表，无独立布尔 | rs:291-306 | EXISTING_TRANSFORMED |
| `robot.source` | `meta.source` = 数据来源类名（不是 ISAAC_FK 枚举） | rs:299 | EXISTING_TRANSFORMED |
| `robot.state_version` | `meta.version` = state_version | rs:293 | EXISTING_DIRECT |
| `robot.base_pose_world.position_m` | `base_position_m`（另有 `base_pose_world` 4×4） | rs:307,309 | EXISTING_TRANSFORMED |
| `robot.base_pose_world.yaw_rad` | `base_yaw_rad` | rs:308 | EXISTING_DIRECT |
| `robot.arm_joint_positions_rad` | `joint_positions_rad` | rs:312 | EXISTING_DIRECT |
| `robot.end_effector_pose_world_from_tool` | `ee_pose_world`（4×4；契约只允许 4×4+位置） | rs:315 | EXISTING_TRANSFORMED |
| `robot.camera_pose_world_from_optical` | `camera_pose_world_optical`（4×4） | rs:316 | EXISTING_TRANSFORMED |
| `robot.commanded_camera_pose_world_from_optical` | `commanded_pose_world` 键存在但恒 null；loop 侧根本不传 execution | rs:324；loop:908-914 | PARTIAL |
| `robot.observation_valid` | `observation_valid` | rs:320 | EXISTING_DIRECT |
| `robot.depth_valid_ratio` | `depth_valid_ratio` | rs:322 | EXISTING_DIRECT |
| `robot.execution_status` | `execution_status` 存在（loop 未传 → 恒 UNKNOWN/None） | rs:326 | PARTIAL |
| `robot.last_execution` | `last_execution` 键存在恒 null | rs:327 | PARTIAL |
| `robot.pose_uncertainty_m` | `pose_uncertainty_m` 键存在恒 None（无位姿协方差来源） | rs:325 | NOT_IMPLEMENTED |
| `robot.freshness.{status,method,age_steps}` | `freshness` 只在 prompt 侧出现且恒 FRESH；快照侧只有 `frame_age_steps`，且默认 None、StepRecorder 明确记录"未上报" | vlm:390-407；rs:321；rec/step_recorder.py:528-535 | PARTIAL |
| `robot.freshness.stale_reasons` | 无 | — | NOT_IMPLEMENTED |
| `robot.unavailable_fields` | `unavailable_fields` | rs:329 | EXISTING_TRANSFORMED |

### spatial · grids（3）

| 新契约字段 | 现有生产字段 | 来源 | 分类 |
|---|---|---|---|
| `spatial.grids.patch_grid{res,lo,dims}` | `DEFAULT_PATCH_SIZE_M=0.15`、`patch_size_m: 0.15`、patch cell 世界网格定义 | ev/contracts.py:32；configs/m3_agent.yaml:80；ev/patches.py:15-24 | EXISTING_DIRECT |
| `spatial.grids.frontier_bin_grid{res,origin}` | `frontier_bin_size_m=0.30`、世界原点对齐 `floor(p/size)` | ev/exploration.py:177,304-322 | EXISTING_DIRECT |
| `spatial.grids.region_partition` | 6 bands × 8 sectors（`X_BANDS=6`/`AZIMUTH_SECTORS=8`），kind 写死 fuselage | regions.py:42-44,208-221 | EXISTING_TRANSFORMED |

### spatial · patches（14）

| 新契约字段 | 现有生产字段 | 来源 | 分类 |
|---|---|---|---|
| `patches[].patch_id` | `PatchSummary.patch_id`（世界网格 id，无 episode 前缀） | tgt:121 | EXISTING_DIRECT |
| `patches[].centroid_world_m` | `centroid_world_m` | tgt:122 | EXISTING_DIRECT |
| `patches[].voxel_count` | `voxel_count` | tgt:123 | EXISTING_DIRECT |
| `patches[].area_estimate_m2` | 仅 `PatchEvidence.area_estimate_m2`；`PatchSummary` 无此字段（快照层丢弃） | ev/contracts.py:273；world/types.py:108-131 | PARTIAL |
| `patches[].normal_world` | 仅 `PatchEvidence.normal_world`；PatchSummary 无此字段 | ev/contracts.py:274 | PARTIAL |
| `patches[].status` | `status` | tgt:124 | EXISTING_DIRECT |
| `patches[].undone_fraction` | `undone_fraction` | tgt:127 | EXISTING_DIRECT |
| `patches[].completeness_score` | `completeness_score` | tgt:125 | EXISTING_DIRECT |
| `patches[].reliability_score` | `reliability_score` | tgt:126 | EXISTING_DIRECT |
| `patches[].surface_gain_potential` | 无；最近候选 `predicted_surface_gain` | snap:1216 | NOT_IMPLEMENTED |
| `spatial.patch_count` | `patch_count` | tgt:225 | EXISTING_DIRECT |
| `spatial.patches_truncated` | `patches_truncated`（patch 有真截断标志） | tgt:226 | EXISTING_DIRECT |
| `patches[]` 排序语义 | 按严重度排序（非 patch_id 序） | tgt:103-110 | EXISTING_TRANSFORMED |
| `patches[]` 上限 | `max_patches` 配置（默认小于全量） | tgt:110 | EXISTING_DIRECT |

### spatial · regions（9）

| 新契约字段 | 现有生产字段 | 来源 | 分类 |
|---|---|---|---|
| `regions[].region_id` | `region_id`，形如 `fus_x{band}_{sector}`（结构名，无 episode 前缀） | regions.py:214 → tgt:57 | EXISTING_DIRECT |
| `regions[].bounds_lo/hi` | `bounds_lo_m` / `bounds_hi_m` | tgt:66-67 | EXISTING_DIRECT |
| `regions[].status` | `status`（UNRESOLVED/UNKNOWN/RESOLVED 词表） | tgt:58 | EXISTING_DIRECT |
| `regions[].observed/done/frontier counts` | `observed_surface_count` / `done_surface_count` / `frontier_voxel_count` | tgt:59-65 | EXISTING_DIRECT |
| `regions[].observation_count/first/last/angular_diversity` | 同名字段 | tgt:60-63 | EXISTING_DIRECT |
| `regions[].coverage` | `coverage = done/observed`（分母是已发现表面） | tgt:46,68 | EXISTING_DIRECT |
| `regions[].priority` + `priority_is_heuristic` | `priority` 2/1/0 + `priority_basis` 说明 | tgt:50-55,69-70 | EXISTING_DIRECT |
| `regions[].confidence` | 无（契约恒 null） | — | NOT_IMPLEMENTED |
| `spatial.regions_truncated` | 无：observed/unknown 各截 12 条且无标志 | tgt:220-222 | NOT_IMPLEMENTED |

### spatial · frontiers / relationships / totals（10）

| 新契约字段 | 现有生产字段 | 来源 | 分类 |
|---|---|---|---|
| `frontiers[].{frontier_id,kind,count,centroid}` | 同名字段 | tgt:143-147 | EXISTING_DIRECT |
| `frontiers[].mean_undone_fraction` | 同名字段（free_unknown 恒 null） | tgt:148 | EXISTING_DIRECT |
| `frontiers[].provenance` | 只有 `EVIDENCE_BINS` 一种来源（`CANDIDATE_SEEDS` 未实现） | tgt:134-137 | PARTIAL |
| `relationships.patch_to_region` | 无落盘；最近 `AABB first-hit` 推导 | global_planner/compiler.py:97-127 | NOT_IMPLEMENTED |
| `relationships.frontier_patch_ids` | `FrontierBin.patch_ids` 存在于证据层，`FrontierSummary` 丢弃 | ev/contracts.py:333；world/types.py:89-96 | PARTIAL |
| `relationships.region_lineage` | 无 | — | NOT_IMPLEMENTED |
| `totals.{surface,done,free,frontier}_voxels` | 同名字段 | tgt:213-216 | EXISTING_DIRECT |
| `totals.est_coverage` | `est_coverage`（n_done/n_surface，口径注释在文档不在数据） | tgt:217 | EXISTING_DIRECT |
| `totals.res_m` / `accumulated_points` | `res_m` / `accumulated_points` | tgt:209,219 | EXISTING_DIRECT |
| `totals.unknown_surface_voxels` | `uncertainty.unknown_surface_voxels`，实际赋值 = `n_frontier`（语义错位） | tgt:191-196 | PARTIAL |

### observation_adequacy（11）

| 新契约字段 | 现有生产字段 | 来源 | 分类 |
|---|---|---|---|
| `observation_adequacy.coverage` | evidence 聚合 `completeness_score` / 目标层 `est_coverage` | ev/completeness.py:599-612 | EXISTING_TRANSFORMED |
| `directional_coverage.mean` | 加权 `direction_coverage`（逐 patch 固定 /26） | completeness.py:605-611 | EXISTING_TRANSFORMED |
| `directional_coverage.min` | 无逐 patch 最小值聚合 | — | NOT_IMPLEMENTED |
| `directional_coverage.patches_below_threshold` + `threshold` | 无阈值概念 | — | NOT_IMPLEMENTED |
| `observation_counts.median/max` | 无中位/最大；只有加权 `support_observations` | completeness.py:599 | NOT_IMPLEMENTED |
| `observation_counts.patches_never_observed` | 无 | — | NOT_IMPLEMENTED |
| `depth_validity.median/min` | 仅逐帧 `robot.depth_valid_ratio`，无 episode 聚合 | rs:268-274,322 | PARTIAL |
| `boundary_fraction` | 加权 `boundary_fraction` | completeness.py:611 | EXISTING_TRANSFORMED |
| `frontier_distribution.{surface,free_unknown,max_per_patch}` | frontier 计数 / bin 最大 count | ev/exploration.py:537-658 | EXISTING_TRANSFORMED |
| `denominators.coverage_denominator` | `n_surface` 可推；`growth_behavior` 未声明 | tgt:213 | PARTIAL |
| `overall.status` | 无整体充足度判定 | — | NOT_IMPLEMENTED |

### geometric_consistency（5）

| 新契约字段 | 现有生产字段 | 来源 | 分类 |
|---|---|---|---|
| `cross_view_residual` | `cross_view_depth_residual_m` + 聚合 | ev/reliability.py:432-456,659 | EXISTING_TRANSFORMED |
| `reliability_state_counts` | patch 状态集合可数出（SUPPORTED/PROVISIONAL/…来自 `PatchStatus`） | ev/completeness.py:155-170；tgt:117-118 | EXISTING_TRANSFORMED |
| `observation_conflicts` | 无（冲突只在 notes 文本里） | — | NOT_IMPLEMENTED |
| `reliability_calibrated` | 无；M4-2.2B 实测 reliability 与 GT 误差 Spearman −0.18，本就不可校准 | docs/M4_2_2BC_FINAL_REPORT.md | NOT_IMPLEMENTED |
| `independent_geometric_validation` | 无 | — | NOT_IMPLEMENTED |

### candidate_pool（19）

| 新契约字段 | 现有生产字段 | 来源 | 分类 |
|---|---|---|---|
| `candidate_pool.candidate_count` | `candidate_count` 但等于**截断后**条数；总量在 `total_candidates` | snap:1186-1188 | EXISTING_TRANSFORMED |
| `candidate_pool.candidates_truncated` | `truncated` + `total_candidates` | snap:1187-1189 | EXISTING_DIRECT |
| `candidate_pool.region_binding` | 无（契约恒 UNMAPPED） | — | NOT_IMPLEMENTED |
| `candidates[].candidate_id` | `candidate_id`（`cand_<sig>`，无 episode 前缀） | snap:1206；candidates.py:1069-1072 | EXISTING_DIRECT |
| `candidates[].id_scope` | 语义为全局唯一但无 scope 字段 | candidates.py:1069-1072 | EXISTING_TRANSFORMED |
| `candidates[].source` | `source`（6 类来源字符串） | snap:1207 | EXISTING_DIRECT |
| `candidates[].target_patch_ids` | `target_patch_ids` | snap:1208 | EXISTING_DIRECT |
| `candidates[].target_frontier_ids` | `target_frontier_ids` | snap:1209 | EXISTING_DIRECT |
| `candidates[].target_region_ids` | 键存在但**恒空**（实测 0/48 非空） | snap:1215 | PARTIAL |
| `candidates[].target_region_binding` | 无（恒 UNMAPPED） | — | NOT_IMPLEMENTED |
| `geometry.camera_pose_world_from_optical` | `camera_pose_world_optical`（4×4） | snap:1210 | EXISTING_TRANSFORMED |
| `geometry.camera_position_world_m` | `camera_position_m`（4×4 平移列现取） | snap:1212 | EXISTING_TRANSFORMED |
| `geometry.camera_forward_world` | 无字段；可由 4×4 旋转第 3 列现算 | snap:1210 | EXISTING_TRANSFORMED |
| `geometry.target_point_world_m` | `target_point_world`（实测 48/48 非空） | snap:1202,1214；viewpoint_manager.py:405 | EXISTING_DIRECT |
| `geometry.view_direction_world` | 无字段；`target − camera` 可现算 | snap:1210,1214 | EXISTING_TRANSFORMED |
| `predicted.{surface,free_unknown,total}_gain` | `predicted_*`（voxel 当量） | snap:1216-1218 | EXISTING_DIRECT |
| `quality_adjusted_gain` | 快照层 48/48 null；prompt 侧现算重填 | snap:1236-1238；vlm:1442-1448 | PARTIAL |
| `geometric_quality_prior` | `quality_prior`，仅 `quality_aware_ranking` 开启时非空 | snap:1233-1235 | PARTIAL |
| `standoff_m` / `motion_cost_m` | `standoff_m` / `motion_cost_m` | snap:1232,1224 | EXISTING_DIRECT |
| `feasibility.{status,reason}` | `feasible` 三值 + `feasibility_reason` + `collision_status` 需合成枚举 | snap:1225-1231,1203-1204 | EXISTING_TRANSFORMED |

### intent / compilation（13）

| 新契约字段 | 现有生产字段 | 来源 | 分类 |
|---|---|---|---|
| `intent_type=SELECT_CANDIDATE` | 决策 `action_type` 走 select 分支 | decisions.py:62-67 | EXISTING_DIRECT |
| `intent_type=EXPAND_CANDIDATES` | `expand()` 扩池路径存在 | viewpoint_manager.py:334 | PARTIAL |
| `intent_type=REQUEST_EVIDENCE` | 无；无可执行的取证据动作 | — | NOT_IMPLEMENTED |
| `intent_type=REQUEST_STOP` | `blocked_reason` 被写但 validator 必拒；STOP_COMPLETE 33 run 内 0 次 | compiler.py:275-283；decisions.py:750-756 | PARTIAL |
| `payload.candidate_id` | 决策 `candidate_id` | decisions.py 决策 dataclass | EXISTING_DIRECT |
| `payload.strategy` | 无显式 EXPAND 标记，只能由 expand 调用推断 | viewpoint_manager.py:334 | EXISTING_TRANSFORMED |
| `payload.target_region_ids` | 键存在恒空 | snap:1215 | PARTIAL |
| `payload.target_frontier_ids/target_patch_ids` | 同名字段 | snap:1208-1209 | EXISTING_DIRECT |
| `payload.requested_view_directions` | 只进 diagnostics，不改变候选池 | viewpoint_manager.py:334 | DEFERRED |
| `payload.evidence_gap` | 无 gap 结构 | — | NOT_IMPLEMENTED |
| `payload.requested_tool` | 只读工具注册表存在，但无 intent 级 tool 请求字段 | vlm_tools.py:59-67 | DEFERRED |
| `payload.requested_status` | 只有一个 `blocked_reason` 字符串 | compiler.py:275-283 | PARTIAL |
| `payload.reasons/unresolved_requirements` | `CompletionAssessment.unresolved_requirements` | global_planner/contracts.py:282-321 | EXISTING_DIRECT |
| `compilation.compile_status` | 无（编译结果不落盘） | — | NOT_IMPLEMENTED |
| `compilation.action_type` | 编译产物含 5 动作之一 | decisions.py:62-67 | EXISTING_TRANSFORMED |
| `compilation.compile_reason/deferred_fields` | 无 | — | NOT_IMPLEMENTED |
| `provenance.control_fields_present` | 控制字段禁令校验（子串匹配，有误杀） | vlm_contracts.py:342 | EXISTING_TRANSFORMED |

### experience_ledger（16）

| 新契约字段 | 现有生产字段 | 来源 | 分类 |
|---|---|---|---|
| `entry.execution_id` | 服务端铸 id（`exe_`/`dec_` 体系） | rec/ids.py:61 | EXISTING_DIRECT |
| `entry.episode_step` / `attempt` | `episode_step` 有；`attempt` 三义混用 | loop:1074；motion_wiring.py:347；rec/ids.py:61 | PARTIAL |
| `identity.{decision_id,candidate_id,snapshot_id}` | 同名字段 | snap:634,1206 | EXISTING_DIRECT |
| `identity.plan_id` | `CameraPosePlan.plan_id`（`plan_{counter:04d}`，执行链路已有，但未写进账本） | motion_backend.py:140,253-256 | EXISTING_DIRECT |
| `versions.{map,env}_version` | 快照 metadata 四版本 | snap:701-704 | EXISTING_TRANSFORMED |
| `versions.map_content_version` | 无 | rec/map_store.py:625-629（仅哈希） | NOT_IMPLEMENTED |
| `target.attribution_status` | 无 | — | NOT_IMPLEMENTED |
| `target.{target_region_ids,target_region_binding}` | 恒空 / UNMAPPED | snap:1215 | PARTIAL |
| `prediction.*` | 候选 `predicted_*` | snap:1216-1218 | EXISTING_DIRECT |
| `actual.{new_surface,new_free}_voxels` | 单步整图 delta `max(0, after−before)`，不可归因给单候选 | loop:1554-1555 | EXISTING_TRANSFORMED |
| `actual.gain_scope` | 事实即全局单步增量 | loop:1554-1555 | EXISTING_DIRECT |
| `execution.status/moved/position_error_m` | Motion `ExecutionResult` + 规划/实际位姿差 | motion_backend.py；motion_wiring.py:347 | EXISTING_TRANSFORMED |
| `execution.observation_valid/fusion_status` | `observation_valid` + 质量闸结果 | rs:320；loop:908-914 | PARTIAL |
| `execution.honest_failures` | `failure_reason` 单字段 | m2b/platform/action.py ActionResult | PARTIAL |
| `comparison.status` | 无 | — | NOT_IMPLEMENTED |
| `comparison.prediction_error` | 仅 policy 侧现算（agent_harness vlm 路径），不落盘、未校准 | vlm:422-441 | PARTIAL |
| `comparison.error_definition/calibrated` | 无（口径写在契约里，数据里没有） | — | NOT_IMPLEMENTED |
| `evidence_refs` + `evidence_refs_availability` | 无生产者（StepRecorder 不写 refs 键） | rec/step_recorder.py | NOT_IMPLEMENTED |
| `tool_calls.{name,ok,result_availability}` | `ToolCallRecord` 只有 name/args 摘要，无结果体 | vlm:190-197；vlm_tools.py:59-67 | PARTIAL |
| `ledger_status` | 无（本批不落账本） | — | DEFERRED |

### completion_assessment（13）

| 新契约字段 | 现有生产字段 | 来源 | 分类 |
|---|---|---|---|
| `assessment_id` | 无；StopGuard 不铸 id | sg:164-172 | PARTIAL |
| `completion_profile.{profile_id,status}` | 无 profile 概念，阈值硬编码 | sg:132-141 | NOT_IMPLEMENTED |
| `completion_profile.budget_steps` | `task_state.remaining_budget` / `budget_available` | snap:693-694 | EXISTING_DIRECT |
| `completion_profile.thresholds_calibrated` | 无标注（事实未校准） | sg:132-141 | EXISTING_TRANSFORMED |
| `status` | StopGuard 6 状态（CONTINUE/…词表与契约 4 值不同） | sg:164-172 | PARTIAL |
| `trigger_reason` | 无 | — | NOT_IMPLEMENTED |
| `allowed` | StopGuard `allowed`（33 run / 339 步全 false） | sg:164-172 | EXISTING_DIRECT |
| `reason_codes` | 只有 episode 终止码（STOP_BUDGET 等），未映射 14 枚举 | m2b/platform/runner.py 终止语义 | PARTIAL |
| `criteria[]`（7 family） | 7 组阈值检查（0.75/0.60/0.10/0.15/0.10/200/5000/5.0），无 criterion 结构 | sg:132-141 | PARTIAL |
| `required/passed/failed/unknown_criteria` | 无分类统计 | — | NOT_IMPLEMENTED |
| `evidence_refs` | 无 | — | NOT_IMPLEMENTED |
| `rules_compliance`（6 条） | 部分禁令由 validator 强制（gt 隔离/控制字段/不可自报完成） | vlm_contracts.py:342；decisions.py:750-756 | PARTIAL |
| `provenance.assessor` | StopGuard 本身是规则评估器（RULE_BASED_V0） | sg:164-172 | EXISTING_TRANSFORMED |
| `stop_guard_status` | StopGuard 状态透传 | sg:164-172 | EXISTING_DIRECT |

**合计 154 行**：`EXISTING_DIRECT` 55 / `EXISTING_TRANSFORMED` 31 / `PARTIAL` 29 / `NOT_IMPLEMENTED` 35 / `DEFERRED` 4。

## §2 关键差异与风险

| # | 差异 | 影响 | 规避 |
|---|---|---|---|
| 1 | `map_version` 是**接受观测帧计数**（belief.py:426-427），不是内容版本；`map_content_version` 完全不存在 | 两次同帧数但不同内容的运行会得到同一版本号，快照/账本无法判定"地图是否真的变了" | 契约里两者并列声明，`map_content_version` 只写 `NOT_IMPLEMENTED`；Batch 2 用**融合前后权威地图状态的逐体素差分**（在线 `INCREMENTAL_VOXEL_DIFF`）递增；`map_store.content_hash` 只做检查点完整性/恢复校验，不得拿来当版本值；不得重定义 `map_version` |
| 2 | `state_version` 每次 update **无条件 +1**（world_state.py:119），是调用计数，不是状态变化次数 | age_steps / freshness 若用 state_version 差值算，会把"空转调用"当时效 | `freshness.method` 只能写 `VERSION_EQUALITY_ONLY`，不写数值时效；age_steps 留空并在文档注明调用计数语义 |
| 3 | `evidence_version` 是 `map_version` 的**别名**（world_state.py:143-147） | 契约把它当独立版本，会把同一版本号误当两条独立证据链 | 映射为 `EXISTING_TRANSFORMED` + `semantics=ALIAS_OF_MAP_VERSION`；Batch 2 才解耦 |
| 4 | `env_version` 签名 `(n_surface,n_done,n_free,n_frames)` 是 **dirs-only**（env_map.py:241-247 盲区）：同一计数、内容不同则版本不变 | 环境图版本回退/错配不可见 | 契约把 `env_version` 标为 `LEGACY_COUNT_SIGNATURE`（保留旧语义，不得重定义）；`env_content_version` 由 Batch 2 的逐体素差分补齐 dirs-only 盲区；不改 npz 旧格式可读性 |
| 5 | 所有 id（patch/region/frontier/candidate）**无 episode 前缀**，且 candidate 有两套命名空间（`cand_<sig>` 与 step 目录名） | 跨 episode 拼接/去重会撞 id；账本 `identity.candidate_id` 无法定位到目录 | 契约要求 `id_scope` 显式声明（WORLD_GRID / STRUCTURE_NAME / PER_CALL），示例数据只作同 episode 内引用 |
| 6 | `target_region_ids` **键存在但恒空**（snapshot.py:1215，实测 0/48），不是"未映射" | 若把空数组写成"已绑定"，会让 GA 的 `relationships.patch_to_region` 看起来像已实现 | 契约区分 `UNMAPPED`（本批恒值）与 `[]`（真空）；快照层如实写 UNMAPPED + 0/48 实测 |
| 7 | `quality_adjusted_gain` 在快照层 **48/48 null**（snapshot.py:1236-1238，viewpoint_manager.py:405 也不填），只在 prompt 组装时现算（vlm:1442-1448） | 直接读快照会得到"质量加权收益不存在"，误判为坏数据 | 契约用 `availability` + `derivation=TOTAL_GAIN_TIMES_QUALITY_PRIOR`，不把 prompt 重算值写成落盘值 |
| 8 | `prediction_error` 只在 policy 侧现算（vlm:422-441），**不落盘、未校准**，且分母是整图单步 delta | 无法做跨运行预测-实际回归；写"已校准"即造假 | 契约 `calibrated=false` 硬编码；Batch 2 只落盘 `ACTUAL_MINUS_PREDICTED_TOTAL` 原值 |
| 9 | `evidence_refs` 在账本/完成层**无生产者**（StepRecorder 不写 refs），`tool_calls` 只有 name+args 摘要（vlm:190-197，结果体被丢） | 无法从账本回溯某条证据/工具输出 | 契约 `evidence_refs_availability=NOT_IMPLEMENTED`；Batch 2 由 StepRecorder 侧补 ref，不在证据层造 ref |
| 10 | completion 阈值**硬编码**（sg:132-141，0.75/0.60/0.10/0.15/0.10/200/5000/5.0），且 `completion.py` 是**死码**（harness.py:99 只构造不消费）；33 run / 339 步 `allowed=true` 0 次 | 契约 `completion_profile` 一旦写成"已配置"就是假的；COMPLETE 判定实际不可达 | profile 写 `UNCONFIGURED`、`thresholds_calibrated=false`、`calibration.basis=NONE`；未标定一律不得 COMPLETE（R14），只能 UNCERTAIN/INCOMPLETE；Batch 4 才抽 profile，assessor 只建议不终止 |
| 11 | `candidate_count` 语义是**截断后条数**（snap:1186-1188），总量在 `total_candidates` | 用 `candidate_count` 当候选池规模会低估池子 | 契约 `candidate_count` 映射 `total_candidates`，`candidates[]` 长度另计；示例数据显式给两值 |
| 12 | `camera_forward_world` / `view_direction_world` 无落盘字段（可从 4×4 旋转第 3 列与 target−camera 现算）；prompt 也从不发候选朝向（候选 ≤14 条） | VLM 侧看不到朝向，契约若假定"每次都发"就是过度声明 | 契约标 `EXISTING_TRANSFORMED` 并要求 `derivation` 注释；Batch 3 才进 prompt |

## §3 Batch 2 / 3 / 4 / 5 最小改动清单

### Batch 2 — 内容版本 + 账本落盘

| # | 要加什么 | 为什么 | 前置条件 | 不许做什么 |
|---|---|---|---|---|
| B2-1 | `map_content_version`：融合前后对权威 `TargetEnvMap.target` 做逐体素差分（`state`/`dirs`/`done`），内容变才 +1 | §2-1：帧计数无法区分内容变化 | 融合入口唯一（`isaac_sim.py:567` 起）；差分只需前后快照对比 | 不许改 `VoxelMap`/`belief` 融合语义；不许重定义 `map_version`（保持兼容名）；**不许用每帧全量哈希替代在线差分** |
| B2-2 | `env_content_version`：同 B2-1 的逐体素差分（`state`/`dirs`/`done`）；`env_version` 保持四计数器旧签名不动 | §2-4 dirs-only 盲区 | 先加对照单测（dirs 同、内容不同；计数器同、内容不同） | 不许改 env 图语义；不许把 `env_version` 重定义为接受帧计数；不许破坏旧 npz 可读性 |
| B2-3 | `experience_ledger.jsonl`：每步写 `prediction`（候选快照）+ `actual`（map delta）+ `execution`（motion 结果） | 契约 EL 现在零生产者 | gain scope 已是全局单步 delta（loop:1554-1555） | 不许把整图 delta 标成 `ATTRIBUTED`（只能 PARTIAL/UNATTRIBUTED）；不许回填历史 run |
| B2-4 | `comparison.prediction_error` 落盘 + `calibrated=false`（该字段永不属于完成标定门） | 现在只在内存里算（vlm:422-441） | B2-3 账本存在 | 不许宣称已校准；不许改 policy 的选择逻辑 |
| B2-5 | `evidence_refs` 生产者：StepRecorder 写相对路径 ref | §2-9 无生产者 | recording/schema 与 A–F 段落已存在 | 不许写绝对路径；不许在 evidence 层伪造 ref |

### Batch 3 — region 绑定 + 候选朝向

| # | 要加什么 | 为什么 | 前置条件 | 不许做什么 |
|---|---|---|---|---|
| B3-1 | `candidates[].target_region_ids` 真实绑定：用 candidate `target_point_world` 做 AABB first-hit（逻辑可借 compiler.py:97-127）填 region_id | 现在键存在恒空（0/48），GA/EL 的 region 语义全断 | 候选 `target_point_world` 48/48 非空（snap:1202,1214） | 不许把 UNMAPPED 改成 `[]` 冒充已绑定；不许改 `regions.py` 分区（fuselage 写死 6×8） |
| B3-2 | `relationships.patch_to_region` 落盘 + `derivation=AABB_FIRST_HIT_DERIVED` | 让 patch/region 两层可对账 | B3-1 的绑定器 | 不许声称是几何上唯一的真值（first-hit 有歧义） |
| B3-3 | 候选朝向进 prompt：`camera_forward_world` / `view_direction_world` 现算后发（vlm:1437-1452） | 契约假定有朝向，实测 prompt 无 | 4×4 已发（snap:1210） | 不许发四元数（契约 §6 只 4×4）；不许改候选池生成 |
| B3-4 | `requested_view_directions` 从 diagnostics 升级为生效（viewpoint_manager.py:334） | 现在方向请求无效 | B3-3 朝向可用 | 不许直接改 `CandidateGenerationConfig` 默认值 |

### Batch 4 — completion profile + 独立 assessor

| # | 要加什么 | 为什么 | 前置条件 | 不许做什么 |
|---|---|---|---|---|
| B4-1 | `completion_profile` 文件（profile_id/budget/thresholds）+ 读取器，把 sg:132-141 的 8 个硬编码阈值抽出来 | 现在阈值不可配置、`profile.status` 只能 UNCONFIGURED | 先决定 `completion.py`（harness.py:99 死码）是复活还是删除 | 不许改 StopGuard 的判定语义；不许放宽 allowed 条件来"跑出完成" |
| B4-2 | 独立 assessor：只读快照+账本，输出 CA 文档，`allowed` 仅建议 | 契约要求 RULE_BASED_V0 的独立评估者 | B4-1 + B2-3 账本 | 不许让 assessor 终止 episode；不许与 StopGuard 共享可变状态 |
| B4-3 | `criteria[]` 7 family + `verdict/calibrated`（未标定 false，COMPLETE 要求 true）+ `reason_codes` 14 枚举映射（由终止码 + sg 6 状态映射） | 现在只有一组阈值，没有 criterion 结构 | B4-1 | 不许宣称阈值已校准（M4-2.2B：reliability 与 GT 误差不可分）；不许增加第 15 个码而不写进 schema |
| B4-4 | `rules_compliance` 6 条逐条给证据 ref | 契约要求可审计 | B2-5 ref 生产者 | 不许把"未检查"写成 true |

### Batch 5 — 存储与重放

| # | 要加什么 | 为什么 | 前置条件 | 不许做什么 |
|---|---|---|---|---|
| B5-1 | map_store 同版本重复写显式上报（现在 `FileExistsError` 被吞，loop:548-554）+ 先比 `content_hash` 再决定是否写 | 静默吞掉重复版本会让"版本未推进"不可见 | map_store.py:681-689 已有 changed index 与哈希 | 不许静默覆盖或删除旧版本 |
| B5-2 | `resume` / `replay`：从 checkpoint 恢复并校验 ledger 对齐（身份校验用 `(episode_id, execution_id)`，候选追溯用 `(snapshot_id, candidate_pool_version, candidate_id)`） | 现在无 resume 入口 | B2-3 账本；每 5 版本 checkpoint 已存在 | 不许重写已封存 episode 目录 |
| B5-3 | 环境图落盘（现在 `environment_map` 永空，loop:1509-1514 vs world_state.py:73） | 环境层快照不可复现 | B2-2 内容版本 | 不许让环境图参与决策（当前不参与） |
| B5-4 | `attempt` 三义统一（loop:1074 策略槽位 / motion_wiring.py:347 重试 / rec/ids.py:61 目录） | 账本 `attempt` 语义必须唯一 | 先冻结目录命名 | 不许改动既有 run 目录结构 |

## §4 契约对现有系统的侵入性评估

**结论：零代码侵入。本批只新增文档、schema 与示例数据，未修改任何生产代码。**

证据：

1. **生产源码哈希清单**：`docs/M4_3_2_audit/B1_source_hashes_before.txt`，287 个 `.py` 文件的 SHA256。本轮抽查的关键文件（`agent_harness/world/snapshot.py`、`agent_harness/scan_loop_v2.py`、`agent_harness/vlm_live.py`、`agent_harness/stop_guard.py`、`agent_harness/evidence/patches.py`）当前哈希与清单一致。
2. **冻结区哈希清单**：`docs/M4_3_2_audit/E0_frozen_hashes.txt`，共 63 行 = 62 个文件（`m2b/**` + `rgbd_recon/**`）的 SHA256 + 1 行注释，未变化。
3. **新增文件全部在 `docs/` 下**：`docs/M4_3_2_BATCH1_CONTRACT.md`、`docs/M4_3_2_BATCH1_COMPATIBILITY.md`、`docs/schemas/m4_3_2/*.schema.json` 及 `_scratch/m4_3_2_batch1_contract/` 下的校验脚本与示例。均不在任何 import 路径上（`agent_harness/` 不引用 `docs/`）。
4. **运行行为零变化**：默认配置未改（`configs/m3_agent.yaml` 各段仍 `enabled:false`），测试夹具未改；因此 1116 个单测的通过状态不受本批影响（本轮未执行测试，也禁止执行 Isaac）。
5. **约束自检**：本轮只读源码与审计；唯一写入文件是本文件。未调用 API、未启动 Isaac、未写 `runs/`。

风险：契约字段数是生产字段的约 2.5 倍（154 映射行 / 约 60 个真实落盘键），未来若有人把契约当成"现状描述"阅读，会高估系统能力——因此每条映射都强制带 `file:line` 与 5 值分类，`NOT_IMPLEMENTED` 必须写明"最近实现"。

## §5 兼容性判定（逐 schema 一句话）

- **`global_assessment`（`m4-3.2.ga.3`）**：能在不改生产代码的前提下表达快照真实数据（metadata/versions/robot/spatial/candidate_pool 的 ~70% 字段有直接或可换算来源）；`map_content_version`、`env_content_version`、`candidate_pool_version`、`robot.pose_uncertainty_m`、`robot.freshness.stale_reasons`、`regions_truncated`、`relationships.{patch_to_region,region_lineage}`、`observation_adequacy.{min,median,thresholds}`、`geometric_consistency.{observation_conflicts,independent_geometric_validation}`、`quality_adjusted_gain`、`candidates[].target_region_ids` 只能写 `UNMAPPED` / `NOT_IMPLEMENTED` / `null`。
- **`global_planning_intent`（`m4-3.2.gpi.3`）**：`SELECT_CANDIDATE` 全字段可映射（candidate_id/patch/frontier/reasons）；`EXPAND_CANDIDATES` 只能 `PARTIAL`（`strategy` 需推断，`requested_view_directions` 为 `DEFERRED`）；`REQUEST_EVIDENCE` 无动作载体 → `REJECTED_PREFLIGHT`/`NOT_IMPLEMENTED`；`REQUEST_STOP` 的 `requested_status=COMPLETE` 与现有 STOP_COMPLETE 不可达（339 步 0 次）冲突，只能 `DEFERRED`。
- **`experience_ledger`（`m4-3.2.el.3`）**：prediction/actual/execution 主体可写（predicted_* 直取、delta 为全局单步、motion 结果现成）；`identity.plan_id`、`map_content_version`、`comparison.{status,error_definition}`、`evidence_refs`、`ledger_status` 只能 `NOT_IMPLEMENTED` / `DEFERRED`；`prediction_error` 只能 `PARTIAL` 且 `calibrated=false`。
- **`completion_assessment`（`m4-3.2.ca.3`）**：只有 `stop_guard_status`、`allowed`、`budget_steps`、`rules_compliance` 的一部分可由现有 StopGuard/任务状态映射；`completion_profile`（`UNCONFIGURED`）、`trigger_reason`、`criteria[]` 结构、`required/passed/failed/unknown_criteria`、`reason_codes` 14 枚举、`evidence_refs`、`provenance.assessor` 在本批全部 `NOT_IMPLEMENTED`，`status` 只能取 `INCOMPLETE`/`UNCERTAIN`（`COMPLETE` 在现有 339 步数据中从未出现，不得示例化）。


## §6 Batch 1.1 增补兼容性（版本语义 / 几何 / 闭包）

### 6.1 版本字段

| 契约字段 | 分类 | 生产来源（现状） | 缺口 |
|---|---|---|---|
| `versions.map_version` | EXISTING_DIRECT | `snapshot.metadata.map_version`（`belief.py:426-427`） | 语义仍是接受帧计数（保留为兼容名） |
| `versions.map_content_version` | NOT_IMPLEMENTED | 无 | Batch 2A：融合前后逐体素差分（真实数组 `state`/`dirs`/`done`）；`map_store.content_hash` 只做检查点校验 |
| `versions.env_content_version` | NOT_IMPLEMENTED | `env_version`（`env_map.py:251`）只是近似 | Batch 2A：`env_content_version` = 逐体素差分（`state`/`dirs`/`done`）；`env_version` 保留四计数器 legacy 语义 |
| `versions.evidence_version` | TRANSFORMED | 目前是 `map_version` 别名（`world_state.py:143-147`） | Batch 2 起由逐 patch 证据状态独立递增；**不得**再别名 |
| `versions.state_version` | EXISTING_DIRECT | `world_state.py:119` 调用计数 | 只能表达"调用过"，不能表达"内容变过" |
| `versions.candidate_pool_version` | NOT_IMPLEMENTED | 候选只带 `map_version`（`candidates.py:1069-1072`） | Batch 2：以候选 id 集合+位姿+预测增益做签名 |
| `version_policy`（4 常量） | CONTRACT_ONLY | 无 | 纯契约声明，无需生产实现 |

### 6.2 候选几何与 prompt

| 契约字段 | 分类 | 生产来源 | 说明 |
|---|---|---|---|
| `geometry.camera_position_world_m` | EXISTING_DIRECT | 候选 `camera_position_m` | prompt 已可用 |
| `geometry.camera_pose_world_from_optical` | EXISTING_DIRECT | 候选 4×4（`candidates.py`） | 保留在 GA；**暂不进 prompt** |
| `geometry.camera_forward_world` | EXISTING_TRANSFORMED | 4×4 旋转第 3 列 | 派生，需在 adapter 归一化 |
| `geometry.target_point_world_m` | EXISTING_DIRECT | Batch 0.1 已修（48/48 非空） | 旧 M4-2 录制才为 null |
| `geometry.view_direction_world` | EXISTING_TRANSFORMED | `normalize(target − position)` | 派生；与光轴区分 |
| `candidate_pool.prompt_rendering` | CONTRACT_ONLY | 无 | 冻结"4 向量 / 4 位小数 / 4×4 仅 GA" |

### 6.3 引用闭包

| 契约字段 | 分类 | 生产来源 | 缺口 |
|---|---|---|---|
| `reference_set`（GA） | NOT_IMPLEMENTED | 无 | Batch 2：快照侧汇总 candidate/patch/region/frontier id 与 `closure_status` |
| `reference_closure`（GPI） | NOT_IMPLEMENTED | 无 | Batch 2：编译器在生成意图时附带 `(snapshot_id, pool_version, candidate_ids)` |
| `spatial.region_index` / `regions_total` | EXISTING_TRANSFORMED | `regions` 全量 48（`regions.py`） | 当前 Snapshot 只序列化 12+12，需扩为全量摘要 |
| `evidence_ref.episode_id` | CONTRACT_ONLY | 无逐 ref 生产者 | 可由文档 `episode_id` 填充；跨 episode 引用必须拒绝 |
| `identity.candidate_pool_version` / `versions.candidate_pool_version`（EL） | NOT_IMPLEMENTED | 无 | Batch 2 账本落盘时随候选一起写 |
| `ledger_ref_closure`（EL） | NOT_IMPLEMENTED | 无 | 账本写入完成后自检标记 |
| `completion_profile.config_source` / `threshold_relaxation` / `threshold_provenance` | NOT_IMPLEMENTED | 硬编码 8 项阈值（`stop_guard.py:132-139`） | Batch 4：任务级配置落地；放宽禁止 |

### 6.4 语义规则

| 规则 | 依赖的生产能力 | 当前可否校验 |
|---|---|---|
| R10 版本语义 | 版本字段存在且带语义（契约侧可校验） | 可（示例层） |
| R11 引用闭包 | 候选池版本 + 可解析 id 集合 | 契约层可校验；生产侧需 Batch 2 铸造 |
| R12 账本唯一追溯 | `(candidate_id, candidate_pool_version)` | 契约层可校验；生产侧 Batch 2 |
| R13 几何自洽 | 4×4 与派生向量 | 可（示例层）；生产侧 adapter 补派生 |

**判定**：Batch 1.1 的所有新增字段在现有生产中要么有直接来源、要么明确标 `NOT_IMPLEMENTED`，没有一条是靠"假设已存在"写出来的。闭包与版本语义的实现在 Batch 2，与本批"只冻结接口"的边界一致。
