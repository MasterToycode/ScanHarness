# M4-3.1 实现报告：状态→动作语义对齐

日期：2026-11-19。基线 `Ran 1040 tests`（M4-2.3）；本批结束 `Ran 1048 tests` OK。冻结区 `m2b/**`、`rgbd_recon/**`、MotionBackend、Session 核心、`ScanDecisionV2` 字段、Validator 规则均未修改。

## 1. 修复清单

| # | 缺陷 | 修复 | 文件 |
|---|---|---|---|
| 1 | 候选无几何位置 | 快照候选新增 `target_point_world`、`camera_position_m`、`base_position_m`、`target_region_ids`；prompt 候选表新增前三项 | `world/snapshot.py:1169-1230`、`vlm_live.py:1147-1180` |
| 2 | 区域无优先级/覆盖 | 区域 dict 新增 `priority`（UNRESOLVED=2/UNKNOWN=1/OBSERVED=0）、`coverage=done/observed`、`first/last_observed_step`、`bounds_lo/hi_m`、`priority_basis`；prompt 的 `regions_observed/unknown` 自动带出 | `world/target_layer.py:40-70` |
| 3 | 缺证据直接终止 | Loop 对 `guard_status=STOP_UNCERTAIN` **不再立即终止**：预算未尽则记录 `guard:STOP_UNCERTAIN_continue` 并继续决策；连续 3 步仍缺才以 **STOP_BLOCKED** 终止（不再用 UNCERTAIN 表示操作受阻） | `scan_loop_v2.py:1016-1033` |
| 4 | 观测 id 跨 loop 共享 | Loop 自持 `_current_observation_id`，在每次候选生成前从 harness 取一次并固定用于本轮；不再在生成时读可变字段 | `scan_loop_v2.py:806,866,879` |
| 5 | 执行结果缺 patch | `ExecutorOutcome` 新增 `target_patch_ids`，从 goal/decision 填入并进 `as_dict()` → `execution.json` | `executor.py:52-95` |
| 6 | EXPAND 只有 patch 目标时被拒 | 编译器把 patch 质心映射到包含它的 region（读 `target_map.patches.centroid_world_m` + region bounds），补 `target_region_ids`；不改 Validator | `global_planner/compiler.py:84-130,226` |

未改：`ScanDecisionV2` 字段、`DecisionValidator` 检查项（仅编译器产出更完整载荷）、StopGuard 阈值与规则顺序。

## 2. 语义约定（修复后）

- **缺证据**：Guard 仍输出 `STOP_UNCERTAIN`（"拒绝声称完成"），但 Loop 将其视为**可继续**信号；只有持久缺口才升级为 `STOP_BLOCKED`。`STOP_BUDGET` 仍是预算终止，与完成严格分开。
- **优先级**：区域 priority 是规划启发式（未解决 > 未知 > 已观测），不冒充完成概率；`priority_basis` 随字段输出。
- **候选几何**：`target_point_world` 来自候选生成时的目标点，`camera_position_m`/`base_position_m` 来自候选位姿平移；三者都是**候选生成期**的快照值，不是执行后位姿。执行后的实际位姿仍在 `execution.reached_camera_pose_world_optical`。
- **失败候选**：仍在 `agent_history.failed_candidates`（M4-2.3 已有），并由 `candidate_known_failed` 校验；本批未改。
- **世界版本**：prompt 的 `snapshot` 段本就含四版本，审计已标注"未复现"；本批未动。

## 3. 兼容性

- 快照新增键是**追加**：旧消费者按 key 读取不受影响；`tests/test_m3_2_2_snapshot.py::CANDIDATE_KEYS` 已同步，旧会话 JSON 只读。
- 默认关闭的新能力（quality/multires）不参与；`observation_quality.enabled=false`、`multiresolution.enabled=false` 时新增字段为空/None，不是伪造值。
- Loop 的 `STOP_UNCERTAIN` 继续行为只在 `stop_guard_mode != shadow` 时生效；shadow 模式完全不终止。
- 测试：新增 `tests/test_m4_3_1_alignment.py`（8 例）；全量 1048 全绿；`codegraph sync` 已跑。

## 4. 验证（真实调用）

`scripts/run_m4_2_3_benchmark.py --mode old,new --limit 3`（同一 3 个历史快照，真实 DeepSeek）：

| 模式 | 合法决策 | 缺口 | 工具调用 | prompt tokens | 延迟 |
|---|---|---|---|---|---|
| old | 3/3 | 0 | 0 | 27,075 | 2.59 s |
| new（含几何字段） | 2/3 | 17 | 15 | 116,316 | 11.44 s |

- 新的候选几何字段使单状态 prompt 从 ~29.5k 增至 ~38.7k tokens（+31%）。
- 唯一不合法状态是 `snap_015_map0016`：模型输出 `EXPAND_CANDIDATES` 且只给 patch 目标 → Validator `expand_targets_missing`。**该失败直接触发了第 6 项修复**（编译器补 region）；修复后未重跑全量，需下一轮验证。
- 这次探针是 **n=3**，不能作为"新链路更好"的统计证据。

## 5. 未做（如实列出）

- 未跑 12 步 × A0/A1/A2/A3 × ≥3 种子的闭环对照；未跑 B0/B1 工具价值新配对；未跑 C（停止一致性）真实 Episode。
- 未验证"修复后 EXPAND 合法率"（需要再调 3 次 API）。
- 未实现任务书要求的独立 patch 记录格式扩展（`map_before/after` 仍以 npz 存整图 + delta；每 patch 的 `observation_count/independent_views/valid_depth_ratio` 仍在证据/可靠性侧，不重复写）。
- 未做"每 step 独立目录 + patches 子目录"的存储改造；当前 StepRecorder 是每步一目录、每类一文件，功能等价但布局不同。
- 未实现 region 的 `VALID_VISITED/QUALITY_INSUFFICIENT/...` 新枚举；映射沿用 RegionStatus + priority，避免破坏 M3-1 契约。

## 追加修复（goal round 1）

- iewpoint_manager.ViewCandidate 增加 	arget_point_world 字段并在 s_dict()/_convert() 透传；此前该键只在快照层读取，provider 的 GeneratedCandidate.target_point_world 不会到达快照，导致候选几何链路断在中间。
- scripts/run_m4_3_1_geometry_ablation.py 增加 --sessions-root/--episode 过滤，避免消融误选历史（无新字段）快照；--episode 过滤兼容 State 对象（按 .path 匹配）。
- 已知缺口：候选 	arget_region_ids 仍为空，provider 未填；区域信息来自快照 	arget_map.observed_regions。

## 追加修复（goal round 2）：历史通道

- `scan_loop_v2.py` 两处 `snapshot_builder.build(...)` 增 `recent_decisions=list(self._decision_history)`；此前只传 `failed_candidates`，所有录制快照的 `agent_history.recent_decisions` 均为空，prompt 的历史通道实际从未生效。
- `tests/test_m4_3_1_alignment.py` 增 2 例：源码断言两处 build 均传历史；snapshot builder 可接受 max_history。
- 新增 `scripts/run_m4_3_1_memory_ablation.py`（P0/P1/P2/P3 四档，真实 API，tools off，无 GT）；首轮在历史为空的历史快照上无效（tokens 逐状态完全相同），改用新生成的含历史快照 `m431_mem_src_20261119_162017` 复跑。
- 已知空白：prompt 无 patch 级账本；历史条目仅 action/candidate_id/patch/短 reason。


## 5. A 基线跑通过程中修掉的三个真缺陷（goal round 3）

跑 A0/A1/A2 时暴露并修复，均有回归测试：

1. **_LegacyLivePolicy 读不到候选**：candidate_views 在快照里是 dict，代码用
   getattr(snapshot, "candidate_views") 拿到的是 None → 候选恒 0，A0 直接
   STOP_BLOCKED。改为 snapshot.get("candidate_views") 后 A0 正常 12 步。
2. **回退候选未过滤可行**：legacy planner 的位姿找不到匹配候选时按 gain 选，可能选到
   easible=false → candidate_infeasible。现在只从 easible is not False 的候选里选。
3. **STOP_BLOCKED 缺审计字段**：ailed_candidate_ids / 
ecovery_conditions 为空 →
   locked_audit_missing。现在填入失败候选与原因。

另外：loop 的日志方法名笔误（self.log → self._log）让 A0 首次直接崩；现在每次被拒
attempt 打印 [m4-3.1] step N attempt M rejected: <codes>，便于定位契约拒绝 cascade。

新增 	ests/test_m4_3_1_live_baseline.py（3 例）钉住上述行为。
