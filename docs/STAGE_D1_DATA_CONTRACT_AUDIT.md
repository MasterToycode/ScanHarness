# M4-3.2 Stage D1 — 数据契约审计

日期：2026-11-22  
对象：Stage D0 审计出的数据关联缺口（P0-1…P0-5、P1-1）在 D1 实现前后的契约对照。结论只描述代码与数据，不声称在线 VLM 能力。

## 0. 结论

- 候选、决策、执行、观测、融合、历史、账本现在有**可解析的 ID 与版本链**；Region 与经验账本仍受冻结 schema 与 patch 编号体系限制，分别做到候选级绑定与 `PARTIAL` 账本。
- 旧契约的两个真实缺陷（选中 `feasible=null` / `feasible=False` 仍执行）已被严格门关闭；D0 基线数据保留，作为缺陷证据。
- 预测与实际同单位、不同窗口，`prediction_error` 只作记录，**不是标定误差**，也不用于决策。

## 1. 身份与版本

| 对象 | 字段 | 语义 | 来源 | 关闭开关时 |
|---|---|---|---|---|
| Snapshot | `snapshot_id` | `snap_s{step}_map{map}_c{content}_p{pool}_r{ordinal}`，唯一 | `versioning/step_versions.compose_snapshot_id` | 仍生成（版本 0 占位） |
| Snapshot | `metadata.versions` | 七版本（map/map_content/env/env_content/state/evidence/candidate_pool） | loop build | 同 |
| Candidate | `candidate_id` | 旧公式，不改 | provider | 同 |
| Candidate | `geometry_hash` | 位姿(1e-4 量化)+目标点+方向 | `versioning/pool.geometry_hash` | 不写入 |
| Candidate | `logical_target_key` | 逻辑目标键（含 region 与否存在两处口径） | pool/provider | 不写入 |
| Candidate | `pool_version` | 所属候选池版本（单调整数） | `PoolRevisionManager.commit` | null |
| Candidate | `geometry_changed` | 同 ID 但几何/hash 变化 | loop 注解 | null |
| Decision | `based_on.snapshot_id` / `map_version` | 决策依据 | validator | 同 |
| Decision | `selected_candidate_id` | 决策候选 | policy | 同 |
| Decision | `target_region_ids` | 复制候选 region | `policies_v2` | 空 |
| Execution | `execution_id` | `exe_{episode}_s{step:04d}_{index:02d}` | recorder/loop | 同 |
| Execution | `executed_candidate_id` | 实际执行候选（fallback 后） | executor | 同 |
| Execution | `observation_id` | basis 观测 | `_prepared_ids` | 同（若 recorder 关闭则 null） |
| Observation | `obs_{tag}_s{step}_f{frame}` | 被接受帧 | `_rec_begin` | 同 |
| Ledger | `identity.*` | episode/execution/snapshot/candidate/pool/decision | `experience_ledger.build_entry` | 不创建 |

规则：版本是值，不是哈希；`candidate_pool_version` 是单调整数，`geometry_hash` 是内容哈希但**不**当版本。Snapshot 与 Decision 只在内容层引用，跨快照不共享 ID。

## 2. 字段对照（实现前 → 后）

### 2.1 候选视图（Snapshot `candidate_views`）

| 字段 | 前 | 后（identity 开） | 后（identity 关） |
|---|---|---|---|
| `candidate_id` | 有 | 有 | 有 |
| `target_patch_ids` | 有（截断） | 有 | 有 |
| `target_region_ids` | 空 | 候选目标点绑定（144/144） | 空 |
| `geometry_hash` | 无 | 有（144/144） | 无 |
| `pool_version` | 无 | 有（1/2/3） | 无 |
| `geometry_changed` | 无 | 有 | 无 |
| `target_point_world` | 有 | 有 | 有 |
| `predicted_surface_gain` | 有 | 有 | 有 |

快照 `metadata` 新增（region 开）：`region_index`（48 行）、`region_index_rows`、`region_index_derivation="SNAPSHOT_CENTROID_ASSIGN"`、`region_unmapped_patches`；`pool_identity` 摘要。

### 2.2 决策

| 字段 | 前 | 后 |
|---|---|---|
| `target_region_ids` | 12/12 空 | 复制候选绑定值 3/3（B2），关时仍空 |
| `selected_candidate_id` | 仅有 candidate | 同，且与执行候选可区分 |
| feasibility 语义 | `feasible is not False` | `is True`；None 码 `feasibility_not_checked` |

### 2.3 执行与观测

| 位置 | 前 | 后 |
|---|---|---|
| execution.json `observation_id` | 无（嵌套 `execution` 内才有） | 顶层有，3/3 |
| execution.json `observation_fresh` | 无 | 有，basis 是否新帧 |
| manifest step link `observation_id` | null 12/12（Stage C） | 3/3 有（D1 B2） |
| `ids.executions` | 有 | 同 |
| `executed_candidate_id` | 无 | 有（fallback 时为实际候选） |

### 2.4 历史（snapshot `agent_history` 与 StepRecord）

新增：`snapshot_id`、`decision_id`、`observation_id`、`observation_fresh`、`execution_id`、`selected_candidate_id`、`executed_candidate_id`、`candidate_geometry_hash`、`candidate_pool_version`、`predicted_surface_gain`、`new_surface_voxels`（实际新增）、`prediction_error`、`prediction_error_definition`。

语义：
- `prediction_error = predicted_surface_gain - new_surface_voxels`（用户指定符号，definition 字符串同时落盘）。
- 预测来自候选视锥内的 frontier 体素上界；实际来自全图一步融合新增 surface，两者**同单位不同窗口**，所以该误差只能看方向/量级，不能当测量误差。
- `gain_available=false`：StepRecord 保留 predicted 供诊断，history 的 predicted/actual/error 全为 null（维持 B01 测试语义）。

### 2.5 Ledger（P1-1，schema-valid 子集）

| 分区 | 实际字段 | 与任务要求差异 |
|---|---|---|
| `identity` | episode/execution/snapshot/candidate/pool_version/decision | 齐 |
| `prediction` | availability, metric, surface_gain, total_gain, attribution_note | 齐 |
| `actual` | availability, gain_scope, new_surface/free | 齐 |
| `comparison` | status=DEFERRED, prediction_error=null, calibrated=false | **未写数值**（schema 只允许 COMPARABLE 时写） |
| `target` | patch ids、`region_ids=[]`、`binding=UNMAPPED` | **region 必空**（schema maxItems=0） |
| `execution` | status, fusion_status, observation_valid | 齐（observation_valid 可为 null） |
| `versions` | map/map_content/env/candidate_pool | 齐 |
| `provenance` | recorder/subject/isolation_verified/synthetic | 齐 |

结论：ledger 能准确记“做了什么、预测多少、实际多少、执行如何”，但**不能**按 region 聚合、不能存误差数值；任务要求的“最近 N/按 region 聚合”只能做到 candidate/时间维度，region 聚合标记 UNAVAILABLE。

## 3. 契约冲突（未改冻结 schema）

1. **region ids**：GA/EL 冻结 schema 要求 `target_region_ids=[]` 且 `target_region_binding=UNMAPPED`（Stage D0 已发现）。D1 的 Region 绑定只进 Snapshot/Decision，不进 GA/EL，避免伪造或改冻结契约。
2. **prediction_error 符号**：EL schema 定义为 `ACTUAL_MINUS_PREDICTED_TOTAL`；用户 D1 任务明确 `predicted − actual`。D1 在 StepRecord/history 用用户符号，ledger 因 schema 只写 DEFERRED，等契约修订再落数值。
3. **observation 语义**：D0 提出“执行后才产生观测”，但 recorder 的 observation 在 `_rec_begin` 即铸造；D1 采用 basis 语义 + `observation_fresh`，没有把执行后帧伪造成 basis。
4. **patch 编号**：provider 的 `p_15_9_6` 与 evidence 索引的 `p_10_10_6` 不是同一坐标系/编号，导致按名映射为空；D1 改用目标点 `grid.assign`，但这意味着 region→patch 的反向索引不完整（33 个 UNMAPPED）。
5. **error 定义三套**：`vlm_live.py` 的 `actual−predicted`、冻结 EL 的 total 口径、D1 的 surface 口径；D1 只落盘自己的 definition，不宣称统一。

## 4. Stage D0 基线缺陷（D1 的验证对象）

- Stage C 12 步 864 条候选：`true=411 / false=165 / null=288`；选中候选 10 true、**1 false、1 null**（旧契约接受）。
- 候选 305 个 ID 中 173 个跨步复用，最大位姿漂移 1.31 m；旧数据无 `pool_version` 可判定“同 ID 是否同逻辑目标”。
- 12/12 decision 的 `target_region_ids=[]`；`region_index` 缺失；候选 region 绑定 0/864。
- 12/12 manifest `observation_id=null`；execution 无观测链接。
- 0 条 `prediction_error`、0 条 ledger、history `recent_observations` 恒 0。

D1 B2 对照：region 144/144、index 48、identity 144/144、observation 3/3、errors 3 条（+129/+171/−461）、ledger 3 条；拒绝路径与全池不可行由单测/集成覆盖。

## 5. 跨模块语义表

| 语义 | 代码位置 | 说明 |
|---|---|---|
| feasible 门 | `agent_harness/decisions.py` | 唯一校验点；`is True`；REVISIT 池规则 |
| region 绑定 | `scan_loop_v2._annotate_candidate_regions`、`_region_patch_map`、`_region_index` | 目标点粒度；`SNAPSHOT_CENTROID_ASSIGN` |
| 候选身份 | `versioning/pool.py` + `viewpoint_manager._convert` + `_annotate_pool_identity` | hash/版本注解 |
| observation basis | `scan_loop_v2._prepared_ids` + `world/session.record_execution` | 顶层字段 |
| prediction error | `scan_loop_v2._record_actual_gain` | 符号与 availability |
| ledger | `agent_harness/experience_ledger.py` + `recording/atomic.append_jsonl` | JSONL + meta |
| 开关 | `LoopConfigV2` + script CLI | 默认全关 |

## 6. 工程哈希

| 文件 | 大小 (B) | SHA256 |
|---|---|---|
| `agent_harness/scan_loop_v2.py` | 136,883 | `18bf9e38bac7fd60af656dd540cc0c3775fcfa85d1422841e915d24d76a426fc` |
| `agent_harness/decisions.py` | 35,871 | `b5ebd66d51bcc51b11ffe1c2b9133903967115002e3e355d42ca82e25f3a0d3d` |
| `agent_harness/world/snapshot.py` | 66,131 | `22141c1f8d2ba12fa78ec2aca5549d7fbee05c7e092fb16d9210b151c67d3bdd` |
| `agent_harness/world/session.py` | 37,607 | `52bded0d504300975ba86c340406ffe19468329d46c5aebfcdd7498ac1d7e2e2` |
| `agent_harness/viewpoint_manager.py` | 18,692 | `afaddb34021084377a623c8eaa3d1c676f5e3a38553a95cee5752dde7fbaa649` |
| `agent_harness/policies_v2.py` | 24,627 | `dad509e4c478dc47c82e8540ad462af5f8a44684601320926c15d768034effd6` |
| `agent_harness/recording/step_recorder.py` | 58,588 | `526d400e2e264e2465f32dbf4d6e9b5a6467e7dc0524e068f2ade42b1b54b164` |
| `agent_harness/recording/atomic.py` | 6,155 | `45e257d155498f0e41f83245802fe2a70c6a61141669eaf1fb0285985028adcd` |
| `agent_harness/experience_ledger.py` | 42,141 | `8683ea57d3e19052004a83057c5dcec6ce4c4027aa45cc527349a3365a911f70` |
| `agent_harness/versioning/pool.py` | 9,836 | `3481cb1075760471867917458944818e50ea9ebd22ca69218021e429b6094fb8` |
| `scripts/run_m3_2_2_episode.py` | 27,871 | `b7bd00f21e80561229db8db4b20238e68279e09a2598289374d21f2bdb1125d7` |
| `tests/test_m4_3_2_d1_region_candidate.py` | 17,927 | `d40d49aa3224427c97542e108c2329ab8c0d7b7b6fbbbf1b5bea38d5aca92582` |
| `tests/test_m4_3_2_d1_feasibility_gate.py` | 10,231 | `8fbd28adf57ed35717d0bfca285c12a2c2a516d605adeb38dab29ef9a9380e36` |
| `tests/test_m4_3_2_d1_experience_ledger.py` | 21,541 | `1be08bd32ae7f81632608344d6a60c72b8d00a742a68cbcc226fdaf662194d04` |
| `tests/test_m4_3_2_d1_loop_integration.py` | 12,455 | `ceac57a28507250039a848b36aca07a685f747c6cab0c408ef96d1238020f5cc` |
| `CLAUDE.md` | 44,364 | `da0b7faf035dc56d57659bf4313683d6771242c1817cf9c3a447b0fb1f2fbc99` |

冻结：62 文件 `changed=1`（`m2b/platform/isaac_sim.py`，R5.1 既有例外）、`missing=0`、`added=0`；47 FROZEN `13/14`（C13 为 Batch 1 时刻不变量，预期失效）；MANIFEST `49a369dc…7853c8` 未变。
