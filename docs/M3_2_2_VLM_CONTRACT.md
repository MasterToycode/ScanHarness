# M3-2.2 VLM 决策契约（冻结）

> `SNAPSHOT_SCHEMA_VERSION = "m3-2.2.snapshot.1"`（`agent_harness/world/snapshot.py`）
> `DECISION_SCHEMA_VERSION = "m3-2.2.decision.1"`（`agent_harness/decisions.py`）
> 本批**不接真 VLM**：契约先冻结，Mock/规则策略与未来 `VLMPolicy` 走同一入口。

## 1. 单向数据流

```
WorldState ──SnapshotBuilder──> ScanStateSnapshot ──agent──> ScanDecision ──Validator──> DecisionExecutor
     ▲                                                                                      │
     └────────────────── ObservationBundle / Evidence / Candidates（融合后） ◄───────────────┘
```

Agent 只看得到 `ScanStateSnapshot`；它**不能**读地图对象、不能读 GT、不能直接调运动或传感器。执行器只接受通过 `DecisionValidator` 的 `ScanDecision`。

## 2. `ScanStateSnapshot`：VLM 的唯一输入

九个业务段 + 两个附加段（`attachments`、`notes`），全部 JSON 可序列化：

| 段 | 内容 | 关键约束 |
| --- | --- | --- |
| `metadata` | `schema_version / snapshot_id / episode_id / run_id / decision_step / timestamp_utc / map_version / env_version / state_version / evidence_version / world_schema_version` | `snapshot_id = snap_<step:03d>_map<map_version:04d>`；版本必须能对上 |
| `task_state` | `task_id / task_requirements / remaining_budget / completed_steps / budget_available` | 预算耗尽时 `budget_available=false`，agent 不得据此声称完成 |
| `robot_state` | 底盘位姿、关节角、相机位姿、命令位姿、`pose_uncertainty_m`、`execution_status`、`consistency`、`unavailable` | 与世界模型机器人层同源，速度/协方差 `null` 并列入 `unavailable` |
| `sensor_state` | 相机内参/外参、`current_rgb_ref`、`current_depth_visualization_ref`、`frame_age_steps`、`observation_quality`、`unavailable` | 引用为**项目相对路径**；缺图写 `unavailable`，不伪造 |
| `target_map` | 表面/done/free/frontier 体素数、`est_coverage`、区域、patch 列表、frontier bins、`uncertainty` | `est_coverage` 明确标注为 `n_done/n_surface`，不是 GT |
| `environment_map` | `occupancy_summary`、`obstacles`、`support_objects`、`workspace_bounds`、`target_clearance_m` | UNKNOWN 独立计数，永不并入 FREE |
| `reconstruction_evidence` | 六个分片 `completeness / reliability / exploration / frontier / visibility / uncertainty / unattributed` + `evidence_index` | 每个指标带 `value/unit/valid/available/availability/unavailable_reason` |
| `candidate_views` | `candidate_count / total_candidates / truncated / candidate_list` | 每个候选至少含 `candidate_id / source / target_patch_ids / camera_pose_world_optical / predicted_*_gain / motion_cost / feasible / feasibility_reason` |
| `agent_history` | `recent_decisions / recent_observations / failed_candidates / map_changes / history_limit / exploration_progress` | 历史只读，用于"别重复失败" |
| `attachments` | `AttachmentRef` 列表：`kind / path(相对项目根) / map_version / evidence_version / width / height / title / generated_utc` | 7 类 PNG：`rgb / depth / pointcloud_views / completeness_heatmap / reliability_heatmap / environment_topdown / candidate_distribution`；渲染输入（原始 RGB-D 帧、目标表面点、环境点）由 `build(..., sensor_frame=, points_xyz=, env_points_xyz=)` 旁路注入，**不进** JSON |
| `notes` | 构建期诚实说明（缓存命中、截断、渲染失败原因等） | 只读诊断，不进决策依据 |

冻结规则（测试覆盖）：

1. 九个段始终存在；无数据时 `available=False` + `reason`，不省略。
2. `evidence_index` 键形如 `<family>.<metric>.aggregate` 或 `<family>.patch_<id>.<metric>`，`ScanDecision.evidence_refs` 只能引用其中已存在的键。
3. 任何键不得包含 `ground_truth` / `gt_`（`FORBIDDEN_KEY_SUBSTRINGS`；`SnapshotBuilder` 组装后扫描并抛错）。
4. 截断是显式的：`max_patches / max_frontiers / max_candidates / max_history` 触顶时写 `truncated=True` 与计数。
5. 附件路径必须落在项目根内；越界时渲染器拒绝并写 `notes`。

## 3. `ScanDecision`：Agent 的唯一输出

```json
{
  "schema_version": "m3-2.2.decision.1",
  "decision_id": "decision_step003",
  "based_on": {"snapshot_id": "snap_003_map0003", "map_version": 3, "evidence_version": 3},
  "reconstruction_assessment": {
    "completeness": "sufficient|insufficient|unknown",
    "geometry_reliability": "reliable|partially_reliable|unreliable|unknown",
    "exploration_status": "active|saturated|blocked|unknown",
    "structural_understanding": "sufficient|partial|insufficient|unknown"
  },
  "action": {
    "type": "SELECT_VIEW|REVISIT_REGION|EXPAND_CANDIDATES|STOP_COMPLETE|STOP_BLOCKED",
    "candidate_id": null,
    "target_patch_ids": [], "target_frontier_ids": [], "target_region_ids": [],
    "requested_view_directions": [],
    "suggested_camera_pose_world_optical": null,
    "expand_reason": null, "blocked_reason": null,
    "failed_candidate_ids": [], "recovery_conditions": [],
    "motion_cost": null
  },
  "evidence_refs": ["completeness.completeness_score.aggregate", "reliability.reliability_score.aggregate"],
  "stop_recommendation": false,
  "reason": "为什么做这个决定",
  "agent_name": "mock_vlm",
  "capability_notes": [],
  "confidence": null
}
```

五动作语义：

- `SELECT_VIEW`：必须给 `candidate_id`，且该候选在快照里 `feasible != false`。
- `REVISIT_REGION`：必须给 `target_patch_ids`（可给 `candidate_id`），patch 必须存在于快照。
- `EXPAND_CANDIDATES`：只能通过 `requested_view_directions / target_patch_ids / target_frontier_ids / target_region_ids` 表达"想看哪里"，**禁止裸 XYZ 位置**；必须给 `expand_reason`。
- `STOP_COMPLETE`：必须同时引用 completeness 与 reliability 两族证据，且 `stop_recommendation=true`；执行前仍要过 StopGuard。
- `STOP_BLOCKED`：必须给可审计的 `blocked_reason` 与 `recovery_conditions`；**不等于完成**，终止码单独记为 `STOP_BLOCKED`。

## 4. Decision Validator：十项检查

`DecisionValidator(snapshot, *, strict=True, require_feasible=True)`；`validate(decision_or_mapping)` 返回 `ValidationResult(ok, issues, fallbacks, checked)`，`issues` 是 `ValidationIssue(code, message, severity)`。

| # | 检查 | 典型拒绝码 |
| --- | --- | --- |
| 1 | `format` | `missing_schema_version` / `missing_decision_id` / `missing_reason`(warning) |
| 2 | `snapshot_id` | `snapshot_mismatch` / `snapshot_id_unavailable` |
| 3 | `versions` | `stale_decision`（`based_on.map_version` 与快照不一致） |
| 4 | `candidate_exists` | `unknown_candidate` / `candidate_known_failed`（该候选在本 episode 已失败） |
| 5 | `candidate_feasible` | `candidate_infeasible` / `no_candidate_for_revisit` |
| 6 | `no_control_fields` | `control_field`（velocity/wheel/joint/torque/trajectory/waypoint/throttle/steer/twist 等） |
| 7 | `evidence_refs` | `unknown_evidence` / `invalid_evidence` / `unavailable_evidence` |
| 8 | `action_payload` | `missing_candidate` / `missing_patch` / `missing_expand_reason` / `pose_not_verified` |
| 9 | `stop_evidence` | `stop_without_evidence` / `stop_evidence_incomplete` / `stop_completeness_not_sufficient` |
| 10 | `blocked_evidence` | `blocked_reason_missing` / `blocked_recovery_missing` |

重要设计点：

- 校验失败**不**崩溃：`fallbacks=["request_regeneration"]`；stale/快照不匹配再加 `"refresh_context"`。在线闭环收到失败会请求重生成或走 `fallback_policy`，而不是让机器人失控。
- `validate()` 同时接受 `ScanDecisionV2` 与原始 JSON `Mapping`。传 JSON 时先扫控制字段再 `from_dict`，因为 `from_dict` 会丢弃未知键——不扫描就等于让控制量悄悄通过。
- `min_confidence` 之类阈值本批不启用；`confidence` 字段保留为 `null` 占位，避免制造假把握。
- **失败候选闭环**：执行 `failed/rejected/infeasible` 的 candidate 会写入下一份快照的 `agent_history.failed_candidates`（`{candidate_id, reason, step}`，受 `max_history` 上限）；策略应自行过滤，Validator 兜底拒绝重试。
- **可见性投影**：把 v2 决策交给旧执行器时，`target_patch_ids/target_frontier_ids` 只保留快照当前可见的截断集；REVISIT 若没有可见 patch 会降级成 SELECT_VIEW，而不是报契约错误。

## 5. Global Viewpoint Manager：候选契约

`GlobalViewpointManager(provider, limit=72, expand_limit=144)` 输出 `ViewCandidateSet`；`ViewCandidate` 冻结字段：

```
candidate_id, map_version, source,
target_patch_ids, target_frontier_ids, target_region_ids,
camera_pose_world_optical, base_pose_world, standoff_m,
expected_information_gain{surface, free_unknown, total},
motion_feasibility{feasible, reason, collision_status},
motion_cost, path_length_m, quality_priority, provenance,
predicted_visibility_m2(None), predicted_observation_quality(None)
```

- `collision_status ∈ {path_and_ik_feasible, rejected, not_checked}`；`feasible=None` 表示"未检查"（预算用尽），不是"可行"。
- `predicted_visibility_m2` / `predicted_observation_quality` 恒 `null` 并注明"无验证模型"，不编造预期质量。
- `expand()` 只在 `EXPAND_CANDIDATES` 时调用：扩大 standoff `{0.35, 0.90}`、方位角 ≥16、眼高偏移 `{-0.14, 0.30}`，上限 `expand_limit`；原有候选去重保留。

## 6. 三条策略共用一份契约

`make_snapshot_policy(kind)`：

- `mock_vlm`（`MockVLMPolicy`）：确定性规则——可靠性缺陷→REVISIT_REGION；完整度缺陷→SELECT_VIEW；frontier 高→SELECT_VIEW；无候选→EXPAND/STOP；指标达标→STOP_COMPLETE（双族证据）；否则 utility 排序。
- `mock_agent`（`MockAgentBridgePolicy`）：把快照转回 M3-1 的 `ScanContext`，复用已验收的 `MockGlobalAgent`，再用 `legacy_decision_to_v2` 转回 v2；pose-only 决策被诚实降级为 `STOP_BLOCKED`（"pose 不是 checked candidate"）。
- `greedy`（`GreedySnapshotPolicy`）：最大 gain/motion_cost，明确**不是** M2-B4 的 LocalGreedyNBV，只作对照基线。

实测（12 步 Isaac，见测试报告）：`mock_vlm` 12/12 步执行成功，`STOP_BUDGET`；`mock_agent` 12 步中 11 成功、5 步因旧策略输出被 v2 Validator 拒绝而走 fallback（拒绝码见 `StepRecord.notes` 的 `primary_rejected:*`）。桥接策略只用于证明旧策略可被“关在契约里”运行，不应作为最终 Agent 形态。

三者都只依赖快照字段，输出都过同一个 Validator；测试 `test_all_policies_validate_on_one_snapshot` 在同一快照上跑三条策略，全部通过且不含控制字。

## 7. 禁止事项（红线）

1. 决策里不得出现关节角、轮速、速度、力矩、轨迹、waypoint、throttle/steer/twist。
2. 不得用 `suggested_camera_pose_world_optical` 绕过候选可行性检查；`pose_not_verified` 会拒绝。
3. 不得把 `est_coverage` 当 GT 覆盖率；不得在快照/决策里写 `gt_*`。
4. 不得声称"未知物体绝对几何完整"；STOP_COMPLETE 只代表"在给定证据与阈值下操作上完成"。
5. 不得让 validator 失败后继续执行；必须重生成或走 fallback。

## 8. 版本与兼容

- 快照/决策都带 `schema_version`；`ScanStateSnapshot.from_dict` 与 `ScanDecisionV2.from_dict` 做结构校验，缺字段立刻报错。
- M3-1 的 `ScanContext` / `legacy ScanDecision` 仍保留（`vlm_contracts.py`），由 `scan_context_bridge.py` 双向转换；本批不删旧契约。
- 未来接真 VLM 时只需实现 `decide(snapshot) -> ScanDecision`，其余（Validator/Executor/StopGuard/Session）不变。
