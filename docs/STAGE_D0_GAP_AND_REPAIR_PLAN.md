# M4-3.2 Stage D0 — Gap and Repair Plan

状态：`D0_PLAN_DRAFT / AWAITING_ACCEPTANCE`
依据：`docs/STAGE_D0_AGENT_DATA_FLOW_AUDIT.md`、`docs/STAGE_D0_MODULE_STATUS.csv`、`docs/STAGE_D0_12STEP_TRACEABILITY.csv`
原则：只修数据链最小断点；不改 NBV 评分、IK/A*、StopGuard、R2.1/R5.1/R5.2、`rgbd_recon/**`；新功能默认关闭、可回归。

---

## 0. 一页摘要

12 步闭环能“看→选→动→融合→再看”，但反馈链有 5 个硬断点：

1. **Region 不参与决策**（0/864 候选、12/12 决策无 region）。
2. **候选身份不稳定**（173/305 ID 跨步复用，位姿漂移至 1.31 m）。
3. **Observation 反向追溯断**（execution 无 observation_id；manifest 全 null）。
4. **未检查可行性的候选可被执行**（step1 选中 `feasible=null` 仍执行成功）。
5. **经验不闭环**（无 ledger；history 只写不读；无 prediction_error）。

D1 的最小修复建议**只做 1–5 的“可追溯/可读取”部分**，不改变默认选择行为：Region 绑定、候选身份字段、ID 链、可行性门槛、误差持久化、账本读写骨架（开关默认关）。预计 5–6 个工作日，3 步 Isaac smoke 验证，不做 12 步、不接真实 VLM。

---

## 1. 优先级总表

| 优先级 | 问题 | 影响 | 最小修复 | 预计 |
|---|---|---|---|---|
| **P0-1** | Region 未绑定候选/决策，`region_index=[]` | 无法用结构区域表达缺口；真实 VLM 拿不到 region 语义 | `generate(region_ids=...)` + 写 `region_index`；候选/决策填 `target_region_ids` | 1.5–2 d |
| **P0-2** | 候选 ID 跨池复用、无 pool 归属 | 经验/统计无法区分同 ID 不同几何 | 候选记录 `geometry_hash` + `pool_version`；ID 在池内稳定、跨池可区分 | 1 d |
| **P0-3** | execution↔observation 链断；manifest null | 无法从执行反查观测；审计不完整 | execution 写 `observation_id`；manifest 链接填 observation | 0.5 d |
| **P0-4** | `feasible=null` 被放行 | 可执行未经检查的候选 | 执行前要求 `feasible is True`，或策略必须显式声明“允许未检查” | 0.5 d |
| **P0-5** | 无 `prediction_error` 落盘 | 无法评估预测质量、无法做经验学习 | history/step 持久化 predicted/actual/error/selected 归属 | 0.5 d |
| **P1-1** | 无 Experience Ledger | 无经验反馈基础 | 最小 producer + reader 骨架，**默认关闭**、不改选择 | 1.5–2 d |
| **P1-2** | Patch/候选/Region 截断 | 决策看不到 24/48 之外内容 | 截断改为显式 top-k 配置 + `truncated` 元数据 | 1 d |
| **P1-3** | Patch 无观测链接/生命周期 | 无法回答“这块是谁看到的” | 记录 observation ids、first/last seen、map_version | 1 d |
| **P1-4** | Region 无质量态 | 无法区分可靠/低质区域 | 定义 region quality（由 patch 聚合，需标定） | 1–2 d |
| **P2-1** | 无候选退休/淘汰集合 | 生成与选择不可分离 | 池记录 retired + reason | 1 d |
| **P2-2** | 经验无去重/过期/冲突/泛化 | 经验会陈旧、重复 | 按 (candidate, geometry) 去重；TTL；聚合层 | 2–3 d |
| **P2-3** | 无区域级结构缺口表达 | 只能 patch 级重访 | region-level frontier/gap 摘要 | 2–3 d |

---

## 2. P0 详细方案

### P0-1 Region 绑定与索引

**证据**
- 候选 `target_region_ids` 0/864；决策 12/12 空；`metadata.region_index` 0/12。
- `scan_loop_v2.py:1214-1228` 调 `viewpoint_manager.generate(...)` 未传 `region_ids`。
- `viewpoint_manager.py:211/236/363` 仅在传入 `region_ids` 时建立 patch→region 查找。

**修复**
1. `generate(region_ids=...)`：由 snapshot 的 region 摘要生成 `region_id → patch ids` 映射（复用 `regions.py` 的 `RegionGrid`，不新建分区）。
2. 候选的 `target_region_ids` 由命中的 patch 反查填充；决策保留同一引用。
3. Snapshot 写 `metadata.region_index`：全部 48 个 region 的紧凑摘要（id、status、patch 数、unknown 占比），不再只写前 12。
4. 若 region 无法映射 patch：显式 `UNMAPPED`，不填假值。

**测试**
- 单测：候选 region 绑定非空；`region_index` 覆盖 48；无映射时 `UNMAPPED`。
- 集成：3 步 fake/Isaac，决策 `target_region_ids` 与候选一致；region 引用可在 snapshot 内解析。
- 回归：关闭开关时逐字节等价（新增 `region_binding_enabled` 默认关）。

**风险**：候选/决策行为会变（region 进入 prompt）。因此 D1 先在开关下跑对照，不默认开。

---

### P0-2 候选身份稳定性

**证据**
- 305 唯一 ID、173 跨步复用、最大位姿漂移 1.3076 m。
- ID 由 patch + direction 种子生成，无 pool_version/geometry hash。

**修复**
1. 候选记录新增（仅内部/记录字段）：`geometry_hash`（位姿 1e-4 量化 + target + direction，复用 `versioning/pool.py` 的 `geometry_hash`）、`pool_version`、`logical_target_key`。
2. ID 生成保持稳定，但**同 ID 不同 geometry 时**在记录中显式标记 `geometry_changed=true`；session 候选文件写 hash。
3. 决策/执行保留 `candidate_pool_version`（已有）与 `geometry_hash`，用于“同一 ID 是否同一候选”的判定。

**测试**：同一 ID 位姿变化 → hash 变化；相同位姿跨池 → hash 相同；旧 run 重放仍可读。

**风险**：不改 ID 文本，避免破坏历史；只加字段。若未来要改 ID 公式，走契约版本流程。

---

### P0-3 Observation 链补齐

**证据**：manifest `observation_id` 12/12 null；execution.json 无该字段；step.json 有 12/12。

**修复**
1. execution 记录写 `observation_id`（来自 capture 结果）。
2. manifest step link 填 `observation_id`。
3. 保持 step.json 原字段不变（兼容旧 reading）。

**测试**：execution→observation 可解析；manifest 非 null；旧 run 读取不报错。

**风险**：低；只加字段。

---

### P0-4 未检查可行性门槛

**证据**：step1 选中 `feasible=null`，validator 放行（`decisions.py:552-585` 条件 `feasible is not False`），执行成功但未经检查。

**修复（二选一，建议 A）**
- A：`DecisionValidator` 要求 `feasible is True` 才允许 `SELECT_VIEW/REVISIT_REGION`；`null` 视为 `not_checked` → 拒绝（`feasibility_not_checked`）。
- B：策略必须显式写 `allow_unchecked_feasibility=true` 才放行；默认拒绝。

**测试**：null 被拒；true 通过；false 被拒；旧 run 不受影响（仅新决策）。

**风险**：会减少可选候选（本 run 288/864 为 null）。需在 3 步 smoke 观察候选可用性；若大量拒绝，回到 B 并记录策略声明。

---

### P0-5 prediction_error 持久化

**证据**：history 有 predicted/actual，无 error；`vlm_live.py:422-459` 只算 prompt。

**修复**
1. 在 history 回填时写 `prediction_error = predicted_surface_gain - actual_new_surface_voxels`（同口径）；`gain_available=false` 时写 `null`。
2. step 记录/决策 outcome 写 `selected_candidate_id` 与 `geometry_hash`。
3. 明确 `accumulated_points` 不等于覆盖率（沿用已有 note）。

**测试**：正/负误差；缺失时 null；与 CSV 对账。

---

## 3. P1 详细方案

### P1-1 Experience Ledger 骨架（默认关闭）

- **写**：每步一条 entry：`(episode_id, execution_id, snapshot_id, candidate_id, geometry_hash, region_ids, predicted, actual, error, status, timestamp)`；JSONL，原子 append。
- **读**：`ExperienceSummary`（最近 N 条、按 region/candidate 聚合的产出率）；Mock 只读“最近 5 条中是否有高预测低实际”的摘要，但**默认关闭**。
- **契约**：复用冻结 `experience_ledger.schema.json` 字段；不足字段先在内部记录，不改 schema。
- **测试**：写读一致；关闭时零文件；读取不影响决策（行为等价测试）。
- **风险**：读取路径若默认开，会改变选择；D1 必须默认关，等 D2 实验。

### P1-2 截断显式化

- Snapshot 的 48/24/12 改为配置 `max_candidates/max_patches/max_regions`，默认保持现值；写 `truncated` + `total`。
- 测试：超限时元数据正确；关闭时输出不变。

### P1-3 Patch 生命周期

- patch 记录增 `observation_ids`（cap 8）、`first_seen_map_version`、`last_seen_map_version`。
- 测试：多步更新；旧快照可读。

### P1-4 Region 质量态

- 由 patch 的 reliability/completeness 聚合出 region quality（UNKNOWN/PROVISIONAL/SUPPORTED/DEGRADED），阈值需标定；先只写不决策。
- 测试：聚合单调；无法聚合时 UNKNOWN。

---

## 4. P2（不在 D1）

- 候选退休集合与选择阶段分离。
- 经验去重（按 geometry_hash）、TTL、冲突处理、单次经验 vs 可泛化策略。
- Region-level 结构缺口（frontier/gap 摘要）。
- 完成判定与 VLM 全局规划（后续 Stage）。

---

## 5. D1 最小修复包（建议范围）

**包含**：P0-1（开关）、P0-2、P0-3、P0-4、P0-5、P1-1（写读骨架，默认关）。
**不包含**：P1-2/3/4、P2 全部；不改 NBV 评分/阈值/StopGuard/IK/A*；不接真实 API；不跑 12 步。

**验收**
1. 新增测试先 RED 后 GREEN；全量回归（预计 1309 + 新增）。
2. fake sim 3 步 + Isaac 3 步：region 绑定、候选 hash、observation 链、null 拒绝、error 落盘、账本关闭时零产物。
3. 对照：开关关闭时行为与当前逐字节一致（除新增记录字段）。
4. 冻结：47 FROZEN 13/14（C13 既有例外）、62 frozen changed=1（`isaac_sim.py` 既有例外）、MANIFEST/74 归档不变；`rgbd_recon/**` 零改动。
5. 出具 D1 报告与 SHA256。

**决策点（需人工）**
- P0-4 采用 A（严格拒绝）还是 B（策略声明）。
- P0-1 是否在 D1 默认开启（建议默认关，先对照）。
- 是否允许修改 `DecisionValidator` 的可行性判断（影响执行接受面）。

---

## 6. 复现与证据

- 审计 CSV：`docs/STAGE_D0_12STEP_TRACEABILITY.csv`、`docs/STAGE_D0_MODULE_STATUS.csv`。
- 审计脚本：`_scratch/stage_d0/{audit_chain,audit_checks,audit_metrics,make_outputs}.py`。
- 主要代码位置：`agent_harness/candidates.py:521-625`、`viewpoint_manager.py:211/236/363`、`scan_loop_v2.py:1214-1228/1284-1285/1440-1445/1539-1557/2161-2167/2389-2419`、`snapshot.py:568-570/1094/1330-1364`、`target_layer.py:160`、`policies_v2.py:195-200`、`decisions.py:552-585`。
