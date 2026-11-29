# M3-2 Batch 2 设计：从证据到真实闭环

> 批次目标：把 Evidence → Global Candidate Provider → Agent Policy → Decision Executor →
> Motion Backend → `simulator.execute` → 新观测 → 地图/证据更新 → 再决策 连成**真实运行**的闭环。
> 本批不接真 VLM，用确定性 `MockGlobalAgent` 验证接口与闭环；`LegacyGreedyPolicy`
> 包装 M2-B4 现有 Local Greedy NBV，作为同协议对照。
>
> 功能四态口径：**已实现**（代码存在）/ **已接线**（真实调用链到达）/ **已测试**（单测）/
> **已在 Isaac 实际运行**（headless 真机跑过）。四态是四个独立事实，不互相替代。

---

## 1. 起点：Phase 0 审计结论（不改冻结区）

三份审计文档（`docs/M3_2_BATCH2_PHASE0_{CANDIDATES,MOTION,LOOP}.md`）给出的关键事实：

### 1.1 M2-B4 候选从哪来、受什么限制

- 真实链路：`scripts/run_m2b3_episode.py:107-216` 的闭包 → `m2b/nbv/target_nbv.plan_next_view` →
  `m2b/nbv/view_pool.generate_view_pool` → `score_target_views` → 分层截断 → 逐个 A* +
  `check_candidate` → `target_nbv.py:282` 取 `(score, gain)` 最大值。
- **无预生成候选册**：池每步重建；但目标来自 frontier/surface 的**均值聚类质心**
  （`m2b/nbv/candidates.py:55-69`）与地图 bbox 极值（`view_pool.py:118-143`），
  相机是固定环状格点（12 方位 × 5 高度差 × 2 半径），因此**覆盖范围是局部团簇，不是全局
  Patch 级规划**。
- 实测塌缩：6/6 步选中 `high` 族、`a00`、`d+0.26`、`r1.15`；`gain` 97→46；
  `map_estimated_coverage=0.2815`，`STOP_BUDGET`。
- 可行性双轨：规划期 IK 容差被生产放宽到 **0.15 m / 2°**（`run_m2b3_episode.py:150-160`），
  执行期在实测底盘位姿上重解只要 **0.01 m / 2°**（`isaac_sim.py:1043-1048`）；
  `_coarse_arm_points` 调 `chain.fk_frames` 而 `UrdfChain` 无该方法，臂碰撞检查退化成腕点检查；
  净空只在 `env_occluders` 上下文内包含环境。
- `score_views` 输出的是「未被遮挡、会把 undone SURFACE 翻成 done 的体素数」，
  是**收益代理**，不是覆盖率也不是重建质量。

### 1.2 运动接口（可安全外部驱动的前提）

- `IsaacScanSimulator.execute(RobotAction)` 是同步的：`_plan_base_for_target` →
  `_retract_arm` → `_drive_to` → 底盘验收（0.15 m，1 次重试）→ 实测底盘重解 IK（0.01 m/2°）→
  `_drive_arm` → `_capture`。
- 四条硬前提：`action_id` 全局唯一；每次 execute 后必须 `update()`；execute 抛
  `ValueError/RuntimeError` 会冒泡，必须自带 try/except；`execution_status` 从不产生
  `TIMEOUT`，超时表现为 `FAILED + *_incomplete + detail.timed_out=True`。
- **臂没到位仍报 OK**：定位精度只写进 `detail["arm_reached"]`，`execution_status` 仍是 `OK`。
  本批的 Motion Backend 因此必须自己做诚实判定（见 §4.3）。
- 安全门开启时 `MOVE_BASE/MOVE_ARM` 一律拒绝，只有 `MOVE_TO_VIEW` 通过。

### 1.3 闭环缺口

`runner.run_scan_episode` 的循环是「terminated? → observation → policy.act →
execute → update → policy.update」，没有证据、没有候选池、没有决策版本、没有 StopGuard。
Batch 1 只解决了「证据怎么算、怎么存」，没有解决「谁来选、选完怎么真的走过去」。

---

## 2. 闭环架构（真实文件与调用顺序）

```
IsaacScanSimulator (冻结, 未改)
        │ reset()/observation()/execute()/update()
        ▼
InstrumentedSimulator (agent_harness/adapters.py, 只增不改)
        │  harness.build_decision_evidence(observation)      ← 融合后地图 + 未融合历史
        ▼
GlobalCandidateProvider (agent_harness/candidates.py)
        │  patches / frontiers / directions → 位姿种子 → score_views 增益
        │  → check_candidate + BaseGrid.plan 真可行性 → CandidatePool
        ▼
build_scan_context (agent_harness/scan_loop.py)
        │  ScanContext(map_version = 证据版本, 三族证据, 候选、历史收益)
        ▼
policy.decide(context) -> ScanDecision           (policies.py)
        │  SELECT_VIEW / VERIFY_REGION / CONTINUE / UNCERTAIN / STOP_PROPOSED
        ▼
DecisionExecutor.execute(...)                    (executor.py)
        │  validate_decision → 版本一致 → 候选解析 → CameraPoseGoal
        │  → backend.plan() → 可行才 backend.execute() → 失败可重试备选
        ▼
IsaacPosePlanner + IsaacMotionBackend            (motion_wiring.py)
        │  base_pose_from_camera_pose + BaseGrid + check_candidate（复用冻结实现）
        │  RobotAction(MOVE_TO_VIEW, preferred_base, standoff) → simulator.execute
        │  诚实判定：状态/arm_reached/观测/位置误差 → ok | failed | aborted
        ▼
scan_loop 调 simulator.update(observation, raw_result)   ← 真实融合，每次都调
        │  体素增量 → ObservationGain
        ▼
下一轮（map_version+1，证据重建，候选重建，重新决策）
```

每轮落盘：`decisions/round_NNN.json`（决策 + 完整 ScanContext + 候选池 + 计划/执行），
episode 结束落 `batch2_loop.json`（每步结果、终止码、地图摘要）。

---

## 3. 全局候选契约（本批新增）

`GeneratedCandidate`（`agent_harness/candidates.py`）字段：
`candidate_id / source / target_patch_ids / target_frontier_ids / target_point_world /
camera_pose_world_optical / base_pose_world / predicted_surface_gain /
predicted_free_unknown_gain / predicted_total_gain / feasible / feasibility_reason /
motion_cost / path_length_m / arm_cost_rad / clearance_m / standoff_m /
quality_priority / metadata`。

候选来源（`SOURCE_PRIORITY`，只影响排序，不伪造可行性）：

| source | 触发 | 优先级 |
| --- | --- | --- |
| `reliability_review` | patch `reliability_score < 0.5` | 1.0 |
| `under_sampled_fill` | `completeness_score < 0.45` 或 `under_sampled` | 0.9 |
| `direction_gap` | `unexplored` 或未覆盖观察方向 | 0.8 |
| `frontier_expand` | Surface Frontier bin | 0.6 |
| `fallback_scan` | 无 patch/frontier 目标时的全图退化 | 0.3 |

位姿来源两类，**都进同一候选池、同一增益口径**：
1. **证据几何种子**：patch 质心 → standoff×方位×高度差，底盘落在安全环
   （1.15–1.45 m）或 `base_backoff` 背后；
2. **M2-B4 成熟视角池种子**（`_legacy_pool_seeds`）：直接复用
   `generate_view_pool` 的环状安全机位，按最近证据 patch 距离（≤0.60 m）打 source 标签。
   这类种子继承基线已验证的运动安全性（M2-B4 自身执行误差 2–6 cm），
   避免几何种子把臂推到可行性检查覆盖不到的分支。

去重、每目标配额（`max_seeds_per_target=12`）、池份额（`pool_share=0.55`）、
fov 取内参（`2*atan(h/2/fy)`，真实 58.7°，非占位 30.2°）均已实现。

**可行性是三元而不是二元**：`True`/`False`/`None`（超出 `max_feasibility_checks` 预算，
reason=`not_checked_budget`）。执行器只把 `True` 当真，`None` 交给 Motion Backend 复核。

---

## 4. 三类执行器契约

### 4.1 Policy（`agent_harness/policies.py`）

```python
decide(context: ScanContext) -> ScanDecision
```

- `MockGlobalAgent`：确定性规则，读完整上下文（三族 aggregates、worst patches、
  surface frontiers、候选、历史收益），先复查可靠性异常，再补采样不足/方向缺口，
  再按 `surface_gain_weight*norm_surface_gain + quality_priority_weight*priority
  - motion_cost_weight*norm_motion_cost - risk_weight*risk` 选候选；
  指标达标才 `STOP_PROPOSED`；无候选且不达标 `UNCERTAIN`。权重为初始工程参数。
- `LegacyGreedyPolicy`：包装 M2-B4 的 `plan_next_view`，返回同一 `ScanDecision` 契约，
  作为「同协议、同执行器、同评测」的基线。
- 两者都不能直接输出关节角/轮速/轨迹；`validate_decision()` 会拒绝控制字段。

### 4.2 Decision Executor（`agent_harness/executor.py`）

- 先 `validate_decision(decision, context)`；再检查 `based_on_map_version == context.map_version`，
  过期决策**拒绝执行**，不"修复"。
- `SELECT_VIEW`：按 `candidate_id` 解析；`VERIFY_REGION`：在同 patch 的可行候选里取最大增益；
  `CONTINUE/UNCERTAIN`：交回退策略；`STOP_PROPOSED`：**必须**经独立 StopGuard。
- 计划不可行不执行；一个候选不可行时按增益尝试至多 2 个已验证备选，逐条记录拒绝原因
  （真实 Isaac 12 步运行中出现过两次「provider 可行 / planner 不可行」，靠这条避免卡死）。
- 每次执行保存 `MotionPlan` 与 `ExecutionResult`，每决策写一份 JSON 日志。

### 4.3 Motion Backend（`agent_harness/motion_wiring.py`）

- `IsaacPosePlanner`：优先使用 provider 已验证的 `goal.base_pose_world + standoff_m`
  （保证规划与候选检查同一底盘位姿），再退到 standoff 试验；真实调
  `base_pose_from_camera_pose`、`BaseGrid.plan`、`check_candidate`，容差与生产一致
  （5.5 rad / 0.15 m / 2°）。
- `IsaacMotionBackend`：构造 `MOVE_TO_VIEW`，透传 `preferred_base_pose_world` 与 `standoff_m`；
  execute 整段 try/except；**诚实判定**：状态非 OK、`arm_reached=False`、`observation_valid=False`、
  位置误差 > 0.20 m 任一失败 → `failed`；0.10–0.20 m → `ok` 但标 `pose_accuracy_degraded`。
- `LegacyMotionBackend` 保持诚实缺省：无 planner 时 `feasible=False, reason=legacy_planner_not_wired`。

### 4.4 StopGuard（`agent_harness/stop_guard.py`）

独立于 Agent 的自然语言判断，规则顺序固定：
预算（含 `remaining_steps<=0`）→ `STOP_BUDGET`（非完成）；近窗失败 ≥2 → `STOP_EXECUTION_FAILURE`；
无可行候选 → `STOP_NO_FEASIBLE_VIEW`；7 项质量指标任一缺失/NaN → `STOP_UNCERTAIN`（拒绝声称完成）；
7 项全过且最佳候选增益 <5 → `OPERATIONALLY_COMPLETE`（唯一允许 `allowed=True`）；否则 `CONTINUE`。
`STOP_BUDGET` 与 `STOP_EXECUTION_FAILURE` 永远不等于成功。

---

## 5. 功能四态表（真实状态）

| 能力 | 已实现 | 已接线 | 已测试 | Isaac 实际运行 |
| --- | --- | --- | --- | --- |
| 证据→ScanContext（含 map_version 一致） | ✅ | ✅ | ✅ | ✅ 12/24 步 |
| GlobalCandidateProvider（patch/frontier/direction + 池种子） | ✅ | ✅ | ✅ 6 用例 | ✅ 每步 72 候选 |
| 真可行性检查（A* + IK + 净空 + 环境） | ✅ | ✅ | ✅ | ✅ feasible 30–41/72 |
| MockGlobalAgent（全局质量优先规则） | ✅ | ✅ | ✅ 43 用例（含 Legacy） | ✅ 12/24 步 |
| LegacyGreedyPolicy（同协议基线） | ✅ | ✅ | ✅ | ✅ 12/24 步 |
| DecisionExecutor（版本/重试/停止门） | ✅ | ✅ | ✅ 8 用例 | ✅ 0 失败 12 步 |
| IsaacPosePlanner + IsaacMotionBackend | ✅ | ✅ | ✅ 10 用例 | ✅ 位置误差 0.014–0.188 m |
| 诚实执行判定（arm_reached/观测/误差） | ✅ | ✅ | ✅ | ✅ 捕获上游 0.165 m 未达标 |
| StopGuard（6 状态、拒绝假完成） | ✅ | ✅ | ✅ 44 用例 | ⚠️ 只在预算终止路径触发 |
| 决策 JSON / 计划 / 执行落盘 | ✅ | ✅ | ✅ | ✅ 每轮 round_NNN.json |
| GT 离线对比与可视化 | ✅ | — | — | ✅ 独立脚本 |
| 真 VLM | ❌ 本批不做 | — | — | — |
| 时间参数化轨迹 | ❌ 本批不做 | — | — | — |

---

## 6. 配置（`configs/m3_agent.yaml`）

新增 5 段，默认零侵入（`enabled: false`）：

- `candidate_provider`：`max_candidates` 等；
- `motion_backend`：`backend`、`max_position_error_m`、`require_arm_reached`、`require_valid_observation`；
- `stop_guard`：7 项阈值 + `max_recent_failures`；
- `decision_loop`：`max_steps`、失败/空转/策略错误上限；
- `decision_logging`：`format: json`、`directory`。

本批实验用 `scripts/run_m3_2_batch2_episode.py` 显式开启 `reconstruction_evidence`、
`candidate_provider`、`decision_loop`；harness-off 回归不受影响（证据默认关，
`tests/test_m3_2_integration.py` 覆盖）。

---

## 7. 冻结区与合规

- 未修改：`m2b/motion/**`、`m2b/mobile/**`、`m2b/nbv/**`、`m2b/platform/isaac_sim.py`、
  `rgbd_recon/**`、`runner.py`。
- 复用而非重写：`score_views`、`generate_view_pool`、`check_candidate`、
  `base_pose_from_camera_pose`、`BaseGrid.plan`、`action.ActionType/ RobotAction`。
- 在线路径零 GT：`ScanContext.gt_present` 恒 False；loop 结束不落 evaluation；GT 只出现在
  `scripts/compare_batch2_policies.py`。
- Agent 不输出控制量：`validate_decision` 对控制字段硬拒绝，单测覆盖。

---

## 8. 已知设计取舍与风险

1. **候选可行性 ≠ 执行可达**：provider 用规划期容差（0.15 m）判可行，执行期真实底盘重解 IK
   是 0.01 m/2°；两者一致时有 2–19 cm 的最终位姿误差。已用「诚实判定 + 备选重试」兜住，
   但根因在 M2-B4 运动链本身（见实现报告「上游缺陷」），本批不修。
2. **增益是代理指标**：`score_views` 数的是「将翻成 done 的体素」，不是重建精度；
   Mock 的"全局优先"因此可能优先补低质量 patch 而非最大化新表面积。实验报告按真实 GT 指标
   评价，不用代理指标自证。
3. **StopGuard 阈值是工程初值**：7 项阈值来自 Batch 1 单帧证据分布，未在 24 步上校准；
   本批 12/24 步实验均为 `STOP_BUDGET`，尚未产出一条"质量达标主动停止"的轨迹。
4. **池种子比例**：`pool_share=0.55` 是为了继承运动安全性；代价是几何种子探索能力被压到 45%。
   若未来 Motion Backend 能返回时间参数化轨迹，可再提高几何种子占比。
