# M4-3.1 审计：状态→动作语义对齐

日期：2026-11-19。范围：M4-2.3 全局 VLM 闭环的 8 条已知问题 + 「VLM 没有记忆」判断。**本阶段只审计，未改代码**；每条给出结论（确认/部分确认/未复现）与 `file:line` 证据。

## 0. 结论摘要

| # | 用户问题 | 审计结论 | 关键证据 |
|---|---|---|---|
| 1 | 候选缺几何位置/质心 | **确认** | 快照只有 `camera_pose_world_optical`/`base_pose_world`，无 `target_point_world`；prompt 候选表连位姿都不给（`snapshot.py:1169-1209`、`vlm_live.py:1147-1171`） |
| 2 | 位姿来自评估而非真实 | **部分确认** | 候选 `base_pose_world` 是几何反推（`GC` 生成期），执行时 `motion_wiring.py:160` 又用 `base_pose_from_camera_pose` 重算；无「已校验可达」标记回写 |
| 3 | Prompt 无世界版本 | **未复现** | `_context_text` 的 `snapshot` 段含 map/env/state/evidence 四版本（`vlm_live.py:1095-1103`） |
| 4 | 缺 reliability 指标直接 `STOP_UNCERTAIN` | **确认** | `stop_guard.py:327-340` 规则 4；reliability 族为空即 `missing metric` → 终止 |
| 5 | `_last_observation_id` 跨 loop 共享 | **确认** | `harness.py:130,184` 单实例字段；`scan_loop_v2.py:877` 直接读 |
| 6 | 失败候选未标记 | **未复现** | 快照 `agent_history.failed_candidates`（`snapshot.py:1285-1315`）与 prompt（`vlm_live.py:1179`）都带 |
| 7 | 区域优先级不可见 | **确认** | `target_layer._region_dict` 只有 status（`target_layer.py:40-45`），无 priority/覆盖/新鲜度 |
| 8 | 动作语义不一致 | **确认** | 缺证据 → `STOP_UNCERTAIN`（同上），而非 `CONTINUE/EXPAND` 或 `STOP_BLOCKED` |
| 9 | 执行结果缺 patch 映射 | **部分确认** | `ExecutorOutcome` 只有 `candidate_id`（`executor.py:52-58`）；`plan.json` 里有 `target_patch_ids`，但 outcome 不带 |
| 10 | 三条链证据集不同 | **确认** | Mock 用 `region_hint`（`policies.py:246-252`）；VLM 用完整 snapshot；Legacy 只拿候选表；`region_hint` 仅 legacy 桥接构造（`scan_context_bridge.py:200`） |

## 1. 候选几何（问题 1/2）

- 生成层 `GeneratedCandidate` 有 `target_point_world`、`camera_pose_world_optical`、`base_pose_world`、`standoff_m`（`candidates.py`），但快照投影 `_candidate_view` **未拷** `target_point_world`，也无 `centroid_world_m`/`target_patch_centroid`。
- Prompt 候选表（`vlm_live.py:1147-1171`）只给 `candidate_id/source/gains/motion_cost/feasible/patch/frontier/standoff/prior/region`，**不给 `camera_pose`、`base_pose`、`target_point`**。模型只能凭 id 与增益猜「去哪看」，这正是 M4-2.3 中 overview/section 偏好的可解释来源之一。
- `base_pose_world` 的可达性：`candidates.py` 生成时只是 `eye - backoff·dir` 几何反推；`motion_wiring.IsaacPosePlanner` 会重算 standoff（`motion_wiring.py:150-175`），并做 A*+IK；但**验证结果不回写候选/快照**，所以模型看到的 `motion_cost` 与最终执行可能不一致。
- 「Patch 是否被选中/执行」不在提示中：实测执行后只有步级 `new_surface_voxels`，没有按 candidate 归因。

## 2. 世界状态摘要（问题 3/7）

- 四版本**在** prompt：`snapshot.snapshot_id/map_version/env_version/state_version/evidence_version/decision_step/remaining_budget`。
- 但**区域层缺失**：`regions_observed`/`regions_unknown` 只含 id/status；没有 `priority`、`observation_count`、`last_seen_step`、`coverage`、`frontier_count`。Mock 策略有 `region_hint`（`policies.py:246`），VLM 没有等价输入。
- `target_map` 摘要只有全局数（surface/done/frontier/est_coverage/res/points/region_count/patch_count），没有「已覆盖/未覆盖区域列表」的结构化视图。

## 3. StopGuard 语义（问题 4/8）

- 规则顺序：预算→失败→无候选→缺指标（`STOP_UNCERTAIN`）→完成→继续（`stop_guard.py:263-368`）。
- 「缺指标」的触发面很宽：reliability 族为空（未开启质量、或 patch 数为 0）、exploration 聚合缺失、`availability=unavailable` 都算 missing。
- 真实后果：M4-2.3 的 benchmark 与 M4-3.0 基线里，只要 reliability patch 为 0，扫描在第 1 步就可能 `STOP_UNCERTAIN`；这与「缺信息应该先继续扫描/主动查询」相矛盾。
- 「执行受阻」与「证据缺失」共用一个终止码族：`STOP_BLOCKED` 只在动作层出现，guard 不产出；用户要求的 6 类停止语义没有一一映射。

## 4. Loop/观测状态（问题 5/6/9）

- `harness._last_observation_id` 是 `AgentHarness` 字段（`harness.py:130`），`scan_loop_v2` 直接读（`:877`）；同一进程内若复用 harness（同一 Episode 重跑）或并发 loop，会读到上一次的观测 id。
- 失败候选**已**在 `agent_history`（`:1285-1315`）与 prompt（`:1179`），并有 `candidate_known_failed` 校验（`decisions.py:387`）；未复现「重复选择」的路由缺陷，但**失败候选与候选池的可见性仍不一致**：VLM 的 `candidates` 列表过滤了 `feasible is False`，失败候选可能整条消失，模型只能从 history 读到 id。
- `ExecutorOutcome` 无 `target_patch_ids`；`plan.json` 有；`ScanDecisionV2` 有。结果层没有「实际扫了哪个 patch」的字段，StepRecorder 的 `execution.json` 只能从 plan 侧读。

## 5. 三条 Policy 链的证据不对称（问题 10）

| 链 | 输入 | 候选 | 失败处理 | 停止 |
|---|---|---|---|---|
| MockGlobalAgent | `ScanContext`（`region_hint`） | `snapshot_to_scan_context` 构造 | 过滤 `failed_candidates`（`policies.py:198`） | 自主阈值 + StopGuard |
| LegacyGreedy | 组合观测 + planner 位姿 | 无 candidate_id | planner 内部 | 终止码 |
| Global VLM | 9 段 snapshot + 10 工具 | `candidate_views`（截 48） | history 只读 | Intent → Compiler → Validator → StopGuard |

- 三条链**没有同一份「候选 + 失败 + 区域优先级」视图**；公平比较会被输入差污染。
- VLM 的候选表 14 条（`max_candidates_in_prompt=14`），Mock 用全池（48 可见）；这也是「VLM 看起来更差」的混杂因素之一。

## 6. 「VLM 没有记忆」判断的审计

- **事实层**：VLM 每步都拿到新 Snapshot，含 `agent_history`（decisions/failed_candidates/region_observation_counts）与 `evidence_index`；所以「无记忆」不准确。
- **可用性层**：`agent_history` 只保留最近 12 条决策、24 条失败；没有「每个区域被看过几次、增益多少、上次何时」的聚合；`observation_history` 只给最近 8 条。模型无法形成「全局扫描账本」。
- **归因层**：执行后的真实增益只在步级，未回灌候选，模型无法学习「上次选这类视角实际收益如何」。
- **结论**：VLM 有「最近若干步的流水」，没有「按区域/候选累计的经验」。用户判断在此意义上成立；但不是「完全无记忆」。

## 7. 最小修复清单（Phase 1 实施）

1. `snapshot._candidate_view` 增 `target_point_world`/`target_patch_centroid`/`camera_position`/`base_position`/`standoff_m`；prompt 候选表加 `surface_gain/free/total/target_point/position/motion_cost/feasible`。
2. `target_layer._region_dict` 增 `priority`、`observation_count`、`last_seen_step`、`coverage`、`frontier_count`；prompt 的 `regions_observed/unknown` 加这些字段，并新增 `regions_unresolved`。
3. `StopGuard`：缺指标 → `STOP_BLOCKED`（blocking semantics），loop 在预算未尽时继续/EXPAND；`STOP_UNCERTAIN` 仅保留给「证据互相矛盾」。
4. Loop 内自持观测/决策计数与 id（不再读 `harness._last_observation_id`），Snapshot 增 `episode_step`/`observation_count`。
5. `ExecutorOutcome` 增 `target_patch_ids`、`patches_touched`、`actual_new_surface_voxels`（由 loop 回填），StepRecorder 的 `execution.json` 写这些字段。
6. 统一三链输入：`ScanContext.region_hint` 由 snapshot 的区域优先级生成，Mock 与 VLM 共用；候选可见性对三链一致（同一 `candidate_list`，同一失败集合）。

## 8. 未验证/风险

- 未跑「缺 reliability 触发 STOP_UNCERTAIN」的定量统计（M4-3.0 日志可补）。
- 未验证 `base_pose_world` 与 `IsaacPosePlanner` 实际执行位姿的偏差分布（需要一次 12 步记录）。
- 区域优先级需要 `region_observation_counts` 的真实累计，M4-2.3 只有步级；修复时要新增累计字段，不能伪造。
- 任何修复都必须默认关闭/向后兼容，并通过 `Ran 1040` 基线与冻结区检查。
