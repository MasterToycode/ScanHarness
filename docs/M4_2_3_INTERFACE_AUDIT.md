# M4-2.3 接口审计（Phase 0）

日期：2026-11-19。范围：M4-2.3A 统一世界快照、M4-2.3B 全局重建推理。**本审计未改任何代码、未跑 Isaac、未调用真实 API、未读 GT。** 所有结论以磁盘当前代码为准，细节证据见两份子审计：

- `docs/M4_2_3_audit/SNAPSHOT_AND_TOOLS.md`（380 行，世界模型/快照/工具/质量/多分辨率/环境/机器人/Session）
- `docs/M4_2_3_audit/VLM_POLICY_AND_LOOP.md`（449 行，VLM 适配器/契约/闭环/StopGuard/持久化）

## 1. 结论摘要（先看这 10 条）

1. **快照已有 9 段 + 附件**：`metadata/task_state/robot_state/sensor_state/target_map/environment_map/reconstruction_evidence/candidate_views/agent_history`，加 `attachments`、`notes`；四个版本号全在 `metadata`（`world/snapshot.py:674-686`）。
2. **质量证据已进快照**：`reconstruction_evidence.observation_quality`（patch 截 24）与 `.reliability_memory`（patch 截 32），关闭时 `available:false`（`snapshot.py:654-655,1397-1429`）。**没有** MEASURED/ESTIMATED/RQF 这类命名；真实枚举是 `available/degraded/unavailable` + 报告级 `ok/degraded/unusable` + 可靠性 5 态（`quality/contracts.py:23-44`）。
3. **MultiRes 没进快照**：`WorldModel` 无字段、`SnapshotBuilder` 无段；C1 mirror 只进 `LoopResultV2.multires`（`scan_loop_v2.py:1485,1579`）。**A 必须补这一层**。
4. **环境三态是真的**（UNKNOWN = n − occupied − free），且零 GT import；但 `TargetEnvMap.summary()` 带 `"gt_in_policy"` 键（`target_env.py:316`），直接塞进快照会被 GT 守卫误杀——扩展时必须白名单字段。
5. **两套只读工具**：`vlm_tools.py` 5 个（读录制快照，仅 map summary 带版本）；`vlm_live.py::LiveWorldToolRegistry` 6 个（读活对象，每次响应带四版本信封）。缺：multires、scan history、local surface。
6. **stale 只在三处检查**：validator（`decisions.py:484-520`）、executor（`executor.py:197-201`）、RealVLMPolicy（`vlm_live.py:644-660`）；快照构建器只写 note 不拒绝，loop 无断言。
7. **无独立 prompt 文件**：唯一 system prompt 是 `vlm_live.py:67-128` 的 Python 字面量；候选表 14 列、截断 14、排序 `(-surface_gain,-total_gain,motion_cost)`。**B 必须拆出 prompt 文件并冻结版本**。
8. **动作与校验**：五动作线上值 `SELECT_VIEW/REVISIT_REGION/EXPAND_CANDIDATES/STOP_COMPLETE/STOP_BLOCKED`；validator 10 项检查、13 类错误码、6 个 warning，**无任何收益类规则**（`decisions.py:442-451,474-771`）。新增检查项风险低（validator 测试多为软断言）。
9. **持久化缺口**：StepRecorder 六 section 无 quality/multires；在线 `reconstruction.json.observation_quality` 恒 `unavailable`（`scan_loop_v2.py:502-509`、`step_recorder.py:833-836`）。加 section 的精确位置：`recording/schema.py::SECTION_KEYS` + `StepHandle._track()`（`step_recorder.py:420-429`）。
10. **两个真实风险**：① `snapshot_id = snap_{step}_map{ver}` 无 episode tag，跨 Episode 扁平化会串号（`snapshot.py:611`，`ids.py:65-66` 的带 tag 版本未被使用）；② reliability 记的是融合后版本，质量报告是融合前版本——混用同一 `evidence_version` 会让人误以为同源（`harness.py:281-282,434`）。

## 2. 能力盘点（M4-2.3A 六类信息 × 现状）

| 需求 | 现有实现 | 差距 | 最小改动 |
|---|---|---|---|
| A 目标重建图（点云/表面/未观测/方向/边界/区域覆盖/密度/coarse-fine） | `target_map` 段（surface/done/frontier/regions/est_coverage）+ `agent_history` | 无 coarse/fine；区域级覆盖率只有 unresolved 计数 | 把 multires summary 挂进 `target_map["multires"]`；region 级覆盖从 regions 现算 |
| B 质量证据（RQF/几何/深度/入射/跨视角/观测次数/可靠性/新鲜度） | `observation_quality`（sensor+geometric+cross_view+patch_stats）、`reliability_memory`（5 态/score/计数） | 枚举命名不同；freshness 未显式；score 语义易误读 | 在快照里加 `evidence_freshness`（基于 last_observed_step 与 decision_step 差）；文档标注 score 非校准概率 |
| C 多分辨率（coarse/fine/分配/一致性/allocated fraction/时间戳） | `MultiResolutionMap.summary()` + `LoopResultV2.multires` | 不进 Snapshot/WorldModel；无一致性字段 | 新增 `world/multires_adapter.py`（轻量只读快照器），Snapshot 接一段；`allocated_fraction` 由 adaptive 提供 |
| D 环境（障碍/free/unknown/机器人占用/可通行/边界） | `environment_map` 段（occupancy_summary + obstacles + workspace） | 无 robot occupancy 标记；边界只有计数 | 环境段补 `robot_footprint` 与 `boundary_cells` 计数；不得用 GT 填充 |
| E 机器人（底盘/关节/相机/工作距离/执行状态/约束/上次结果） | `robot_state` 段 + `sensor_state` + `agent_history.last_execution` | 无显式“运动约束”；pose_uncertainty 全 unavailable | 只读补充：`motion_limits` 取现成 MotionBackend/planner 配置（无则 unavailable）；不伪造 |
| F 扫描历史（决策/候选/失败/区域次数/增益/质量变化/重访/预算） | `agent_history`（recent_decisions/failed_candidates/map_changes）+ task_state.remaining_budget | 无逐区域观测次数汇总、无历史质量曲线 | 历史汇总加 `region_observation_counts` 与 `quality_trend`（从 reliability memory 聚合） |

## 3. 只读工具映射（目标 10 接口 → 现有）

| 目标接口 | 现有 | 决策 |
|---|---|---|
| `get_world_summary()` | `get_map_summary` + snapshot 顶层 | 保留 `get_map_summary`，新增 `get_world_summary`（三图+机器人+预算，一次给全） |
| `query_global_region(region_id)` | `get_region_evidence` | 直接映射，补 region 级覆盖/观测次数 |
| `query_local_surface(region_id)` | 无 | **新增**（读 target_map 表面点/体素与 multires fine 单元，限制返回量） |
| `query_patch_quality(patch_id)` | `get_patch_quality` | 复用；补 `freshness`、`evidence_state` |
| `query_cross_view_consistency(region_id)` | 质量报告 cross_view + reliability 逐 patch | 用 `get_patch_quality` 聚合，不新增第 11 个工具 |
| `query_multires_map(region_id)` | 无 | **新增** `get_multires_summary`（粗/细计数、分配比例、一致性、时间戳） |
| `get_unknown_frontiers()` | `get_frontiers` | 复用 |
| `get_candidate_views(region_id)` | `get_candidate_views` | 复用（limit clamp 15） |
| `get_robot_state()` | `get_robot_state` | 复用；补 motion_limits（无则 unavailable） |
| `get_scan_history(region_id)` | 无 | **新增**（历史决策/失败候选/区域观测次数/增益序列，限制条数） |

所有新增工具沿用 `LiveWorldToolRegistry._respond`：结构化 JSON、`versions` 四版本戳、大小限制、只读、无 GT。

## 4. GlobalPlanningIntent 与现有契约的关系

- **不修改** `ScanDecisionV2` 字段（冻结）；intent 作为 VLM 输出与审计产物，由 `Global Plan Compiler` 编译为 `ScanDecisionV2`。
- 动作映射：`SELECT_VIEW→SELECT_VIEW`、`REVISIT_REGION→REVISIT_REGION`、`EXPAND_CANDIDATES→EXPAND_CANDIDATES`、`STOP_COMPLETE→STOP_COMPLETE`、`STOP_BLOCKED→STOP_BLOCKED`；编译器只做“意图→合法载荷”，合法性仍由 `DecisionValidator` 判定。
- evidence_refs 编译时过滤为快照 `evidence_index` 中真实存在的键；不存在的引用写进 `capability_notes` 并降级该 gap 的 severity，不静默通过。
- 停止：intent 的 `completion_assessment` 只作为建议；`STOP_COMPLETE` 决策仍触发 loop 的 StopGuard 复验（现状 `scan_loop_v2.py:1132-1236`），被拒走 fallback/继续/UNCERTAIN 三分支。

## 5. 需要扩展/新增的最小清单

新增（不重写）：
1. `agent_harness/global_planner/contracts.py` — GlobalPlanningIntentV1（**已落盘**，待测试/冻结）。
2. `agent_harness/global_planner/compiler.py` — intent → ScanDecisionV2。
3. `agent_harness/global_planner/orchestrator.py` — 主动查询预算与审计（包装现有工具调用循环）。
4. `agent_harness/global_planner/policy.py` — `GlobalReconstructionPolicy`（复用 `RealVLMPolicy` 的 HTTP/重试/落盘，换 prompt 与解析）。
5. `agent_harness/prompts/global_reconstruction_v1.md` — **已落盘**。
6. `agent_harness/world/multires_adapter.py` — 只读 multires → 快照段（同版本）。
7. 扩展 `vlm_live.LiveWorldToolRegistry` 3 个工具 + 快照 `target_map["multires"]` + `metadata.snapshot_uid`。
8. `tests/test_m4_2_3_*.py` 与实验脚本 `scripts/run_m4_2_3_benchmark.py`、`scripts/run_m4_2_3_live.py`。

不改：`m2b/**`、`rgbd_recon/**`、`MotionBackend` 接口、`ScanDecisionV2` 字段、validator 核心规则、Session 核心协议、API 客户端。

## 6. 兼容性与风险

- **默认关闭**：新 policy/新工具/新快照段均由配置或参数启用；关闭时快照字节级不变（用现有 `test_m4_2_2b_integration` 同型断言）。
- **旧 Prompt/旧 Policy**：`RealVLMPolicy` 不修改 system prompt 常量；新策略只读 prompt 文件。
- **旧 Session**：只读取；不回写、不重评级。
- **GT 边界**：新工具与 intent 校验只接受快照 evidence index 与候选 id；离线 evaluator 才读 GT。
- **已知缺陷（本批不修，记录）**：candidate 实测增益未按 candidate_id 归因（只有每步一个 `new_surface_voxels`）→ B 的“计划增益 vs 实际增益”只能到步级；`snapshot_id` 无 episode tag → 新增 `snapshot_uid` 而不改旧 id；reliability 记融合后版本、质量报告记融合前版本 → 快照加 `quality_phase` 标注。

## 7. 验收映射

| m07881 验收项 | 落地位置 | 证据 |
|---|---|---|
| 同版本全局点云/环境/机器人 | A 快照 `metadata.snapshot_uid` + 四版本 | Experiment A |
| C1 与质量证据可读 | `target_map.multires` + 质量两段 + 3 工具 | Experiment A |
| 主动查询 Region/Patch/Frontier/Candidate | 主动查询编排 + 工具审计 | Experiment B |
| 区分结构缺失与低质量 | prompt §“两种失败模式” + gap.kind | Experiment C |
| 带 evidence_refs 的 intent | `contracts.py` 硬校验 | 单测 |
| intent → 合法 ScanDecisionV2 | `compiler.py` + validator | Experiment D |
| Validator/StopGuard 拦截 | 现有实现 + 新增回归 | Experiment D |
| 旧/新 prompt 配对 | `run_m4_2_3_benchmark.py` | Experiment C |
| 真实 API 主动查询 | `GlobalReconstructionPolicy` | Experiment B/C |
| Isaac 一轮完整循环 | `run_m4_2_3_live.py`（复用 v2 loop） | Experiment E |

## 8. 未覆盖

- 未跑单测/Isaac/API；`_rec_finish` 的 map_version 差 1 疑点未复核；env npz 序号 vs env_version 未核；旧 Session 在新增 section 后的完整性评级未验证。
- 2026-11-19 14:38 新建的 `agent_harness/global_planner/contracts.py` 属于本批 2.3B 落点，审计已按“新增模块”纳入，不重复建。
