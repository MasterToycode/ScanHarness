# M4-3.2 Stage D0 — Agent Data Feedback Chain Audit

状态：`D0_AUDIT_COMPLETE / AWAITING_ACCEPTANCE`
日期：2026-11-22
审计对象：`runs/m3_2_2/stageC_r5_2_12step_20261122_135234`（12 步，Stage C 正式运行）
审计方式：静态代码审计 + 既有 Session 数据核验；**未改生产代码、未重跑 Isaac、未接真实 VLM API**。

---

## 0. 一页结论

**核心问题**：机器人每次完成 RGB-D 观测和地图融合后，是否真正利用新空间信息与历史执行经验影响下一轮 Policy 决策？

**答案**：
- **空间记忆 → 决策**：存在，但只到“聚合证据 + patch 目标”一级。每步候选池由当前 `TargetEnvMap` 的证据重新生成，`candidate.map_version` 与 `snapshot.map_version` 12/12 一致，选中候选 12/12 属于当前池；因此**最新观测确实影响下一步候选与选择**。
- **Region 参与决策**：**不成立**。48 个 region 中 snapshots 只带 12 个，`region_index` 12/12 为空；候选 `target_region_ids` **0/864**，决策 `target_region_ids` **12/12 为空**。Region 目前是旁路统计，不是决策空间。
- **历史经验影响决策**：**不成立（UNVERIFIED）**。无 Experience Ledger 生产者；`agent_history` 只写不读（Mock 仅读 `failed_candidates`，本 run 为 0）。预测/实际增益虽被回填，但从未进入下一轮决策。
- **自主探索基础**：**部分具备**。完整链路 `Snapshot → Candidate Pool → Decision → Execution → Fusion → Map Version` 可追溯；缺“经验反馈、region 语义、观测级追溯、完成判定”四块。

**模块判定**（44 项能力逐项见 `STAGE_D0_MODULE_STATUS.csv`）：

| 模块 | 判定 | 一句话 |
|---|---|---|
| D0-A Candidate Generation | **PARTIAL** | 生成/增益/可行性齐全；ID 跨池复用、48/72 截断、可选未检查候选 |
| D0-B Region / Patch | **PARTIAL** | Patch 部分参与（3/12 REVISIT）；Region 不参与任何决策 |
| D0-C Policy Decision | **PARTIAL** | 输入/绑定/追溯强；历史不读、证据只引聚合 |
| D0-D ExecutionOutcome | **PARTIAL** | 执行/融合/版本强；observation 链接断、无 prediction_error、失败路径本 run 未验 |
| D0-E Experience Ledger | **MISSING** | 无生产者、无读取闭环；schema 冻结但未实现 |
| 全局 ID/版本一致性 | **PARTIAL** | 七版本单调一致；region/experience ID 缺失，observation 链条不完整 |

---

## 1. 审计范围与方法

### 1.1 数据对象

| 项目 | 值 |
|---|---|
| Run 根 | `runs/m3_2_2/stageC_r5_2_12step_20261122_135234/` |
| Session | `runs/m3_2_2/scan_session/run_stageC_r5_2_12step_20261122_135234/stageC_r5_2_12step_20261122_135234/` |
| 步数 | 12/12 `executed_ok`，`STOP_BUDGET` |
| Session integrity | **COMPLETE**（180 文件，0 issue/warning） |
| link report | checked 36，12 steps，missing `[]` |
| 地图 | `map_version` 1→13，surface 760→3 555，done 0→2 529 |
| 候选 | 每步 72，共 864 条 |
| 快照投影 | 每步 48 候选 / 24 patch / 12 region |

### 1.2 证据分级

- **IMPLEMENTED**：代码路径存在，且本 Session 有运行证据。
- **PARTIAL**：链路只实现一部分，或运行证据只覆盖部分环节。
- **MISSING**：代码/产物明确不存在。
- **UNVERIFIED**：代码可能有，但本 Session 无法证明其实际作用（尤其“历史影响决策”）。

### 1.3 只读取证脚本

| 脚本 | 用途 |
|---|---|
| `_scratch/stage_d0/audit_chain.py` | Snapshot→Pool→Decision→Execution→Fusion 关联 |
| `_scratch/stage_d0/audit_checks.py` | 12 步 ID/版本/引用一致性 |
| `_scratch/stage_d0/audit_metrics.py` | 候选身份、增益、可行性统计 |
| `_scratch/stage_d0/make_outputs.py` | 生成两份 CSV |

输入：`chain.json`、`checks.json`、`metrics.json`（均在 `_scratch/stage_d0/`）。

---

## 2. 架构与主链路

```text
RGB-D capture
  → TargetEnvMap fusion (map_version / map_content_version +1)
  → Evidence builder (completeness / reliability / exploration)
  → World model snapshot (target patches + regions + candidate views)
  → Global candidate provider (72 candidates, geometry + gain + feasibility)
  → Policy (MockVLM / LocalGreedy / RealVLM) reads snapshot
  → ScanDecisionV2 + DecisionValidator
  → Motion Backend (base + arm)
  → ExecutionOutcome (position error, observation validity)
  → StepRecorder + ScanSession (snapshot/decision/execution/step)
  → 下一轮 fusion 前的地图版本
```

关键事实：决策与候选均绑定同一 `snapshot_id`；执行结果不回写选中候选，而是写入 `agent_history[-1]` 供下一轮快照使用。

---

## 3. D0-A Candidate Generation — PARTIAL

### 3.1 生成与新鲜度

- 生成：`agent_harness/candidates.py:521-625`（`GlobalCandidateProvider.generate`），输入为证据目标 + 当前 `TargetEnvMap`。
- 每步 72 条，`source` 为 `global_candidate_provider` / `evidence_target`。
- 新鲜度：12/12 步 `candidate.map_version == snapshot.map_version`；决策 `based_on.map_version` 同值；无跨快照候选。

### 3.2 身份稳定性 —— 主要问题

- 305 个唯一 ID；**173 个跨步复用**。
- 同一 ID 在不同 map_version 下位姿最大漂移 **1.3076 m**（`gc_dir_p_15_10_6_00_060_+0.00#2`）。
- 候选 ID 由 patch + 方向种子生成（`candidates.py::_seeds_for_target`），**无 pool_version / content hash 前缀**；因此“同一 ID”不等于“同一候选”，会干扰经验回溯与命中统计。

### 3.3 增益与可行性

- 每候选有 `expected_information_gain`（`candidates.py:590-598`）。
- 预测 vs 实际新增表面：**0.50–15.21×，中位 1.19**；step1 预测 34 / 实际 517，step0 预测 399 / 实际 270。
- 12 池 864 条：`feasible=True` 411、`False` 165、`null` 288。
- **step1 选中候选 `feasible=null`（未做可行性检查）仍被执行且成功**；`decisions.py:552-585` 的校验条件是 `feasible is not False`，`null` 被放行。

### 3.4 截断与选择分离

- Snapshot 只投影前 **48/72**（`snapshot.py:568-570`，`max_candidates=48`，notes 标 truncated）。
- 选中候选 12/12 都在 48 内；池内排名 `[2,34,2,4,5,4,1,8,4,1,1,4]`。
- 无显式“淘汰集合/退休原因”落盘，因此生成、淘汰、选择三阶段只能靠池排名近似区分。

**结论 PARTIAL**：生成与新鲜度成立；身份、截断、未检查候选三处削弱可追溯性。

---

## 4. D0-B Region / Patch — PARTIAL

### 4.1 Region

- 48 个 fuselage 扇区（6 波段 × 8 方位，`regions.py:129-159`）。
- 每步由 SURFACE 体素 `grid.assign` 统计（`belief.py:631-690`）；状态只有 `UNKNOWN / OBSERVED / UNRESOLVED`，**无 reliability 态**。
- 快照只带 `observed_regions` 前 **12**（`target_layer.py:160`，`max_regions=12`）+ `unknown_regions`（step0 12 → step11 1）。
- `metadata.region_index` **12/12 为空**。

**Region 是否参与决策：否。**
- 候选 `target_region_ids`：**0/864**。
- 决策 `target_region_ids`：**12/12 空**。
- 根因：`scan_loop_v2.py:1214-1228` 调 `viewpoint_manager.generate(...)` 时未传 `region_ids`；`viewpoint_manager.py:211/236/363` 仅在传入 `region_ids` 时建立 patch→region 查找。Region 从未绑定到候选。

### 4.2 Patch

- 世界对齐 0.15 m 网格，ID `p_x_y_z`（`evidence/patches.py`）。
- 快照只保留前 **24**（`snapshot.py:568`，`max_patches=24`）；实际每步 27→53，12/12 标 `patches_truncated=True`。
- Patch 记录 7 字段：centroid / completeness / reliability / status / support_observations / undone_fraction / voxel_count。
- **无 observation id、无 first/last seen、无版本**；`0/288` patch 行含观测链接。
- 最终快照：19 个 `unreliable` + 5 个 `under_sampled`，**0 个 reliable**。

### 4.3 参与决策的程度

- 3/12 决策为 `REVISIT_REGION`，目标 patch 进入候选；9/12 为 `SELECT_VIEW`，依据 aggregate completeness。
- Patch 是“部分参与”：能触发重访，但不能表达“哪块区域结构上缺失”。

**结论 PARTIAL**：Patch 有空间记忆价值；Region 仅是旁路统计，尚未成为决策空间。

---

## 5. D0-C Policy Decision — PARTIAL

### 5.1 输入与绑定

- 调用：`scan_loop_v2.py:1440-1445` `chooser.decide(snapshot_dict)`；同一 snapshot 交 `validator_factory(snapshot_dict)`。
- 12/12 `based_on.snapshot_id`、`based_on.map_version` 与当前快照一致；无 stale 拒绝、无过期执行。
- 快照 notes `cache_hit=False` 12/12，`map_version` 每步递增。

### 5.2 输出与可追溯

- 动作：SELECT_VIEW 9、REVISIT_REGION 3。
- 理由：completeness 0.276→0.629；steps 1/4/7 触发 `reliability_score below floor 0.6`。
- `evidence_refs` 每步 8 条，**全部 aggregate ID**（可解析），无 patch 级 ref；REVISIT 的理由也只引用 reliability 聚合。
- 选中候选 12/12 在池内、12/12 在 48 条快照视图内。

### 5.3 历史经验读取 —— 关键缺口

- `policies_v2.py:195-200` 的 Mock 只读 `agent_history.failed_candidates`。
- `recent_decisions`、`predicted/actual gains` 在快照中，但代码不读。
- 本 run `failed_candidates=0` → **历史对 12 步决策的实际影响为零，判定 UNVERIFIED**。

**结论 PARTIAL**：输入新鲜、决策绑定强；历史反馈与 patch 级证据引用缺失。

---

## 6. D0-D ExecutionOutcome — PARTIAL

- 12/12 `executed_ok`；相机位置误差 0.01413–0.07254 m；base/arm/observation 全部成功。
- 计划：`steps/step_NNNN/motion/plan.json`；实际：execution detail 的 `reached_camera_pose_world_optical` + `position_error_m`；planned vs actual 可直接比较。
- 融合：12/12 `map_version +1`；`new_surface` 合计 2,795；`delta.n_changed` 326–3,276（合计 24,505）。
- 观测：`step.json.ids.observations` 与 `sensor/observation.json.observation_id` 一致 12/12。
- **断链**：manifest `observation_id` 12/12 为 `null`；execution.json 无 `observation_id`。Observation 只能经 step 目录追溯，不能从 execution 直接反查。
- **无 `prediction_error` 落盘**；预测/实际两个数在 `agent_history` 里，但误差字段只存在于真实 VLM prompt 层（`vlm_live.py:422-459`）。
- 本 run 0 失败/0 安全中止；失败记录路径由 Stage C 单测覆盖，本 Session 无运行证据。

**结论 PARTIAL**：正向执行链完整；反向追溯（execution→observation）与误差记录缺。

---

## 7. D0-E Experience Ledger — MISSING

### 7.1 是否存在

- `agent_harness/` 内无 ledger / Experience 实现（grep 仅 `stop_guard.py` 注释）。
- 冻结契约 `docs/schemas/m4_3_2/experience_ledger.schema.json`（18,715 B）存在，但**无生产者**；Session 内 0 个 ledger 文件。

### 7.2 实际存在的是 bounded history

`snapshot.agent_history`（`snapshot.py:1330-1364`）：

| 段 | 内容 | 本 run 实际 |
|---|---|---|
| `recent_decisions` | 最近 12 条决策摘要 | 0→8 |
| `recent_observations` | 最近观测 | **恒 0**（loop 未传，`scan_loop_v2.py:1284-1285`） |
| `failed_candidates` | 失败候选 | 0 |
| `map_changes` | 地图变化摘要 | 0 |

历史条目字段：step / action / candidate_id / target_patch_ids / reason / validation_ok / map_version / gain_available / predicted_surface_gain / predicted_total_gain / actual_new_surface_voxels / actual_new_free_voxels。
**缺**：snapshot_id、execution_id、region ids、observation ids、prediction_error。

### 7.3 是否有读写闭环

- 写入：决策后 `scan_loop_v2.py:1539-1557`；融合后回填 `:2161-2167`；下一轮快照带上。
- 读取：仅 `policies_v2.py:195-200` 读 `failed_candidates`。
- 结论：**有写入、无有效读取**；本 run 无失败候选，故历史对决策影响为 0。
- 过期/重复/冲突/泛化：均无机制（仅 12 条 trim）。

**结论 MISSING**：账本层不存在；现有 history 是“有界诊断记录”，不是经验反馈。

---

## 8. 全局版本与 ID 一致性 — PARTIAL

### 8.1 七版本（12 步）

| 版本 | 起点→终点 | 单调 | 快照一致 |
|---|---|---|---|
| `map_version` | 1→12（决策时），最终 13 | 是 | 12/12 |
| `map_content_version` | 0→11 | 是 | 12/12 |
| `env_version` | 0→11（LEGACY_COUNT_SIGNATURE） | 是 | 12/12 |
| `env_content_version` | 0→11 | 是 | 12/12 |
| `state_version` | 1→12 | 是 | 12/12 |
| `evidence_version` | 1→12 | 是 | 12/12 |
| `candidate_pool_version` | 1→12 | 是 | 12/12 |

无跨快照引用；`snapshot.metadata.versions` 与 loop 同步。

### 8.2 九类 ID

| ID | 唯一 | 可追溯 | 缺口 |
|---|---|---|---|
| snapshot | 12/12 | 是 | — |
| decision | 12/12 | 是 | — |
| execution | 12/12 | 是 | 无 observation_id |
| candidate | 池内唯一 | 部分 | 跨池 173 复用，位姿漂移 1.31 m |
| pool | 版本号 1–12 | 是 | 无独立 pool_id |
| region | 48 个存在 | 否 | 未进候选/决策/region_index |
| patch | 池内唯一 | 部分 | 24 截断，无观测链接 |
| observation | 12/12 | 是（经 step） | manifest 为 null |
| experience | 无 | — | 不存在 |

### 8.3 12 步关联审计表

见 `docs/STAGE_D0_12STEP_TRACEABILITY.csv`（12 行 × 40 列）：每步的七版本、snapshot/decision/execution/observation、候选池排名、融合前后 map_version、selected 可行性、integrity。

---

## 9. 研究问题回答

1. **是否具备真正的空间记忆？**
   **部分**。地图/证据/候选/快照是真实、版本化、可追溯的；但记忆的“读出”只到聚合证据和 patch 目标，region 与经验未进入决策。

2. **Mock Agent 是否真正利用空间记忆？**
   **是，但只利用当前一轮**。12/12 决策随地图版本更新、候选与 patch 目标变化；不利用跨轮经验。

3. **Candidate 选择是否受最新观测影响？**
   **是**。候选由当前证据生成，选中候选 12/12 属于当前池，map_version 12/12 对齐。

4. **Region / Patch 是否表达结构性遗漏？**
   **Patch 部分表达**（3/12 重访、completeness/reliability 字段）；**Region 不表达**（未绑定候选，无 reliability 态）。

5. **Experience Ledger 是否形成读写闭环？**
   **否**。只有写入的 bounded history；无读取者、无误差字段、无账本。

6. **是否具备最基本的自主探索能力？**
   **闭环能跑，但反馈不完整**：能“看→选→动→融合→再看”，不能“从上次结果学习/纠偏”。按“自主”严格口径，**尚未具备**；按“在线闭环扫描”口径，**已具备**。

7. **接真实 VLM 前必须补哪些数据契约？**
   （a）region→candidate 绑定与 `region_index`；（b）候选稳定身份（pool_version + geometry hash）；（c）execution↔observation↔decision 全链 ID；（d）prediction_error 与 selected-candidate 归属；（e）patch 观测链接；（f）经验账本读取者。详见 `STAGE_D0_GAP_AND_REPAIR_PLAN.md`。

8. **哪些可复用、哪些需重设计？**
   可复用：TargetEnvMap、证据层、候选 provider、Snapshot/ScanDecisionV2 契约、Session/Integrity、R2.1/R5.1/R5.2。
   需重设计/补齐：region 语义与索引、候选身份模型、经验账本与读取接口、观测追溯字段、完成判定（后续 Stage）。

---

## 10. 不声称

- 本审计不代表 Stage D1 已开始，也不提出本轮代码改动。
- 未验证真实 VLM 的行为（本 run 为 `mock_vlm`，0 次 API 调用）。
- 未覆盖失败/安全中止在本 Session 的实际记录（0 次发生；相关路径由 Stage C 单测覆盖）。
- 未评价重建精度/覆盖率（另有 Stage C 报告与离线 GT 评价）。

---

## 11. 复现

```powershell
& D:\isaac\sim62\Scripts\python.exe _scratch\stage_d0\audit_chain.py
& D:\isaac\sim62\Scripts\python.exe _scratch\stage_d0\audit_checks.py
& D:\isaac\sim62\Scripts\python.exe _scratch\stage_d0\audit_metrics.py
& D:\isaac\sim62\Scripts\python.exe _scratch\stage_d0\make_outputs.py
```

输出：`docs/STAGE_D0_12STEP_TRACEABILITY.csv`、`docs/STAGE_D0_MODULE_STATUS.csv`。
