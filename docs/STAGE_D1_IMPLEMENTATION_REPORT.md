# M4-3.2 Stage D1 — 数据关联与安全契约实现报告

日期：2026-11-22  
范围：Stage D0 提出的 P0-1…P0-5 与 P1-1（m07294）。本批只做数据关联、身份、持久化与安全门，不做策略/探索/经验排序。

## 0. 一页结论

| 项 | 判定 | 依据 |
|---|---|---|
| P0-1 Region 绑定 | **PASS（有粒度限制）** | 开关两模式均测；B 模式 views 144/144 带 region、`metadata.region_index` 48 行、决策复制 3/3；限制：按候选目标点绑定，不能逐 patch 归属（patch 命名体系不一致），33 个 patch UNMAPPED |
| P0-2 Candidate 身份 | **PASS** | B 模式 144/144 views 带 `geometry_hash`/`pool_version`；pool_version 1→2→3；同 ID 不同几何标 `geometry_changed`；A 模式 0/144 且字段不进快照 |
| P0-3 Observation 关联 | **PASS** | B 模式 execution.json 与 manifest link 均 3/3 有 `observation_id`，与 step 的 basis 观测一致；失败不伪造；旧 Session 兼容（缺失即缺字段） |
| P0-4 严格可行性门 | **PASS（Isaac 无真实拒绝）** | `feasible is True` 才允许；None→`feasibility_not_checked`；全池不可行走 `STOP_BLOCKED/no_feasible_candidate`；单测/集成覆盖拒绝与 fallback；真实 Isaac 冒烟 3/3 选中均为 true，未触发拒绝 |
| P0-5 预测-实际记录 | **PASS（口径已声明）** | 每步 `selected_candidate_id`/`candidate_geometry_hash`/`candidate_pool_version`/`predicted_surface_gain`/`new_surface_voxels`（实际新增，StepRecord 既有字段）/`prediction_error` 落盘；符号 = predicted − actual（+129/+171/−461）；definition 写入；`gain_available=false` 时 error/actual 为 null |
| P1-1 Experience Ledger | **PARTIAL** | 3 条 JSONL、CLOSED、ref closure CLOSED、malformed 0、关闭零文件；冻结 schema 限制 `target_region_ids` 必空、`prediction_error` 只能 DEFERRED，故 region 聚合不可用、误差列不可用；未接策略读取（按任务要求） |

整体按 **PARTIAL 交付**：五项 P0 功能完成，P1-1 受冻结 schema 约束只能部分满足；没有把单测通过写成在线 VLM 能力。

## 1. 目标与边界

- 目标：让候选—决策—执行—观测—融合—经验在数据层可追溯，并把“可行才执行”收紧为硬契约，为后续真实 VLM 多轮决策建立可信输入。
- 未做：真实 VLM API、12 步回归、经验排序、NBV/IG 改动、阈值调整、区域 reliability 算法。
- 开关默认全关；关闭时行为与 D0 前一致（1309 基线不变，见 §5）。

## 2. 开关与入口

`LoopConfigV2`（`agent_harness/scan_loop_v2.py`）新增：

| 字段 | 默认 | 作用 |
|---|---|---|
| `region_binding_enabled` | `False` | 生成候选时传 `region_ids`、计算 region→patch 索引、快照写 `metadata.region_index`、按候选目标点回填 `target_region_ids` |
| `candidate_identity_enabled` | `False` | 候选 commit 后写 `geometry_hash`/`pool_version`/`geometry_changed`，快照候选视图输出身份键 |
| `experience_ledger_enabled` | `False` | 每步追加 JSONL 经验条目并写 meta/summary |
| `experience_ledger_dir` | `None` | ledger 根目录；关闭或 None 时不创建任何文件 |

CLI（`scripts/run_m3_2_2_episode.py`）：`--region-binding`、`--candidate-identity`、`--experience-ledger-dir`。

## 3. 实现

### 3.1 P0-1 Region 绑定

- `GlobalViewpointManager.generate(..., region_ids=...)` 与 `expand(...)` 转发 region_ids；候选 `target_region_ids` 由候选目标点所属 region 写入。
- `scan_loop_v2._region_patch_map`：基于 patch 质心 + `RegionGrid.assign`（先做 lo/hi 边界判定，避免 clip 把界外点强行归区），产出 region→patch 映射；`_region_index` 用 `belief.get_region_summaries()` 生成全部 48 行。
- Snapshot `build()` 新 kwarg：`region_index`、`region_index_derivation`、`region_unmapped_patch_count`、`pool_identity`；metadata 写入 `region_index`、`region_index_rows`、`region_index_derivation=SNAPSHOT_CENTROID_ASSIGN`、`region_unmapped_patches`。
- 决策层 `policies_v2` 的候选动作复制 `target_region_ids`，不做“补全/改写”；Decision 原样保留。
- 真实 Isaac 冒烟发现：provider 的 patch 命名（`p_15_9_6`）与 evidence 索引（`p_10_10_6`）不是同一体系，按名字匹配会得到 0 映射。修法：`_annotate_candidate_regions` 按候选 `target_point_world` 调 `grid.assign` 回填 region id，越界/无效保持空；在 `_commit_pool` 末尾（身份注解之后）执行。
- 限制：因此 region 绑定是**候选目标点粒度**，不是 patch 级归属；`region_unmapped_patches` 如实记录（B2 逐步 27/32/33，末步 33）。未新增 reliability，Region 三态保持 UNKNOWN/OBSERVED/UNRESOLVED。

### 3.2 P0-2 Candidate 身份

- `ViewCandidate` 新增可选字段：`geometry_hash`、`logical_target_key`、`pool_version`、`geometry_changed`；`as_dict` 惰性输出（默认 None 不带键）。
- 复用 `agent_harness/versioning/pool.py` 的 `geometry_hash`（位姿 1e-4 量化 + 目标点 + 方向）与 `logical_target_key`；`_convert` 时计算。
- `_commit_pool` 改为使用 `PoolRevisionManager.commit()` 的返回（identities/revisions/superseded），再 `_annotate_pool_identity` 用 `dataclasses.replace` 回填 `pool_version` 与 `geometry_changed`；无 versioning runtime 时用 `VersioningConfig(enabled=True,pool_version=True)` 临时 manager，保证身份仍可用。
- 旧 `candidate_id` 公式不变；同 ID 不同几何只标记 `geometry_changed=True`，不改写 ID。快照仅在开关开启时输出身份键。
- 观察：A 模式 0/144；B 模式 144/144，pool_version 1/2/3。

### 3.3 P0-3 Observation 关联

- 语义：`observation_id` 为**决策依据帧（basis）**，而非执行后新帧；`observation_fresh` 表示该 basis 是否为本次新采集。
- `_prepared_ids` 在准备采集时记录 `observation_id`/`observation_frame`/`observation_fresh`（recorder 关闭时也记录 fresh，不伪造 ID）。
- `world/session.py::record_execution` 把 `observation_id`/`observation_fresh` 提到 execution JSON 顶层（原先只在嵌套 `execution` 内，导致 manifest 有、execution.json 无）。
- `recording/step_recorder.py::record_motion` 同样写入 execution 顶层；manifest step link 使用同一值。
- 旧 Session：字段缺失即保持缺失，不补造。

### 3.4 P0-4 严格可行性

- `DecisionValidator`（`agent_harness/decisions.py`）由 `feasible is not False` 改为 `feasible is True`；`None` 返回 `feasibility_not_checked`。
- REVISIT_REGION：带候选时同一规则；无候选时池中存在 true 才通过，全 None→`feasibility_not_checked`，全 False→`no_feasible_candidate_for_revisit`。
- `require_feasible=False` 保持旧跳过语义（仅供显式诊断）。
- loop：若一步所有决策均被拒且拒绝原因属于可行性集合、且池内可行数为 0，则以 `STOP_BLOCKED`、reason `no_feasible_candidate` 结束；该路径构造 `blocked_record`（原代码在 `decision is None` 分支引用未定义 `record`）。
- D0 基线 864 条池数据中，选中候选有 1 条 `feasible=False`、1 条 `None` 被旧契约接受；新契约下会被拒。真实 Isaac 冒烟 3/3 选中均为 true（未触发），拒绝路径由 16 个单测 + 集成用例覆盖。

### 3.5 P0-5 预测-实际

- `StepRecordV2` 与 loop history 增加：`snapshot_id`、`decision_id`、`observation_id`、`observation_fresh`、`execution_id`、`selected_candidate_id`、`executed_candidate_id`、`candidate_geometry_hash`、`candidate_pool_version`、`predicted_surface_gain`、`new_surface_voxels`（实际新增）、`prediction_error`、`prediction_error_definition`。
- 定义：`prediction_error = predicted_surface_gain - new_surface_voxels`，字符串 `PREDICTED_SURFACE_MINUS_ACTUAL_SURFACE_VOXELS`。与冻结 ledger schema 的 `ACTUAL_MINUS_PREDICTED_TOTAL` 不一致，已在契约审计中列为冲突，不修改 schema。
- `_record_actual_gain`：`gain_available=False` 时 `prediction_error`/`new_surface_voxels` 为 null，`predicted_surface_gain` 保留在 StepRecord（供诊断），history 中 predicted 也置 null 以保持 `tests/test_m4_3_2_b01_loop.py::TestHistoricalGains` 语义。
- B2 实测：predicted 399/250/166，actual 270/79/627，error +129/+171/−461；正负号与定义一致。

### 3.6 P1-1 Experience Ledger

- 新模块 `agent_harness/experience_ledger.py`：`SCHEMA_VERSION="m4-3.2.el.3"`；`build_entry`、`append`、`read_recent`、`read_all`、`summary`、`finalize`、`load_summary`。
- `recording/atomic.py::append_jsonl`：单行 JSONL 原子追加（临时文件 + 替换或 O_APPEND 单写），失败不污染已有行。
- 每条 entry 为 schema-valid 子集：`identity`（episode/execution/snapshot/candidate/candidate_pool_version/decision）、`prediction`（AVAILABLE/DEFERRED + surface/total）、`actual`（AVAILABLE/UNAVAILABLE + new surface/free）、`comparison`（`status=DEFERRED`、`prediction_error=null`、`calibrated=false`）、`target`（patch ids、`target_region_ids=[]`、`target_region_binding=UNMAPPED`）、`execution`（status/fusion_status）、`versions`（map/map_content/env/candidate_pool）、`provenance`、`episode_step`、`attempt`。
- `meta.json` 记录 `closed`/条目数/ref closure；`finalize` 写 CLOSED。关闭时不创建目录。
- 限制（PARTIAL）：冻结 schema 禁止 region ids 与 prediction_error 数值，故 `target_region_binding=UNMAPPED`、比较 DEFERRED；region 聚合因此标记为不可用（ledger summary 不含 region 聚合）。未接策略读取，经验不参与排序（按任务要求）。

## 4. 测试

### 4.1 新增单测（61 个）

| 文件 | 用例 | 覆盖 |
|---|---|---|
| `tests/test_m4_3_2_d1_region_candidate.py` | 16 | 开关、region_index 48 行、候选 region、决策复制、identity 字段、pool_version、geometry_changed、UNMAPPED、旧行为 |
| `tests/test_m4_3_2_d1_feasibility_gate.py` | 16 | true/false/null、REVISIT 池规则、错误码、`require_feasible=False`、fallback 不被绕过 |
| `tests/test_m4_3_2_d1_experience_ledger.py` | 22 | entry 构建、schema 校验、原子追加、read_recent/read_all、summary、关闭零文件、损坏行、ref closure、meta |
| `tests/test_m4_3_2_d1_loop_integration.py` | 7 | region/identity、严格门、fallback、observation/error、ledger、开关关闭回归 |

### 4.2 RED 证据

- 单测 RED：W2 首跑 `Ran 16 — FAILED (failures=6)`（严格门未实现），实现后 16/16 绿。
- 集成 RED：把 `decisions.py` 的 `if feasible is not True:` 临时改成 `if False and feasible is not True:`，`unchecked-only` 用例失败（`STOP_BUDGET != STOP_UNCERTAIN`）；恢复后哈希不变。日志 `docs/stage_d1_logs/red_integration.log`。
- GREEN：`docs/stage_d1_logs/green_integration.log`（7/7，8.43 s）。

### 4.3 全量

`Ran 1370 tests in 149.832 s — OK`（1309 基线 + 61 新增）。日志 `docs/stage_d1_logs/full_suite_final.log`。`CLAUDE.md` 已更新为 1370、+61 Stage D1，并登记 4 个测试文件。

## 5. Isaac 冒烟（3 步，`mock_vlm`，`_scratch/m3_agent_b2a.yaml`）

| 运行 | 开关 | 步数/终止 | 墙钟 | Integrity | 结果 |
|---|---|---|---|---|---|
| A `runs/m3_2_2/d1_smokeA_off_20261122_211204` | 全关 | 3 / `STOP_BUDGET` | 1046.1 s（启动异常慢） | COMPLETE（45 文件，0 issue） | region 0/144、index 无、identity 0、pool_version null、ledger 无 |
| B1 `runs/m3_2_2/d1_smokeB_on_20261122_213001` | 全开 | 3 / `STOP_BUDGET` | 148.5 s | COMPLETE | identity 1/2/3、ledger 3；region 仍 0（patch 名不匹配，已修） |
| B2 `runs/m3_2_2/d1_smokeB2_on_20261122_213442` | 全开（修复后） | 3 / `STOP_BUDGET` | 148.8 s | COMPLETE | region 144/144、index 48、unmapped 27/32/33（末步 33）、decision 3/3；identity 144/144、pool_version 1/2/3；observation 3/3；ledger 3、CLOSED；errors +129/+171/−461 |

- A/B2 的三步候选与位置误差逐值相同（0.019924012258 / 0.020464042029 / 0.016300328246 m），地图 surface 1736、done 774、free 6080、map_version 4、coverage 0.4458525；开关未改变运动/融合行为。B1 仅 step2 `new_surface` 626 vs 627、step0 free 1391 vs 1392（1 体素，0.06%），来自浮点/物理边界非确定性，已如实记录。
- Step 0→2 候选：`gc_pool_m2b1_section_x+0.00_s-1`、`gc_pool_m2b1_section_x-0.55_s-1`、`gc_dir_p_13_9_6_00_060_+0.00`。
- 未触发真实可行性拒绝（选中均为 true）；拒绝与 BLOCKED 路径由单测/集成覆盖，不作“Isaac 已验证拒绝”的声明。

## 6. 工程安全

- 未改 `rgbd_recon/**`、IK/FK、A*、NBV/IG、StopGuard、R2.1/R5.1/R5.2 参数。
- 冻结 62：`changed=1`（`m2b/platform/isaac_sim.py`，R5.1 起既有授权例外），missing/added 0；日志 `docs/stage_d1_logs/frozen62_final.log`。47 个 FROZEN 文件 13/14（C13 为 Batch 1 时刻的“生产代码未变”不变量，此后授权改动使其必然失效）；MANIFEST `49a369dcbe9b266e81bc97e352f4585ea1ac537956106cfb81b7ff95397853c8`、Attestation、74 归档未变。
- 未跑真实 VLM API、未跑 12 步回归。
- 生产代码/测试哈希见 `docs/STAGE_D1_DATA_CONTRACT_AUDIT.md` §6。

## 7. 未解决与限制

1. Region 绑定是候选目标点粒度，非 patch 级；`region_unmapped_patches=33` 是 patch 命名体系不一致的真实反映，修它需要统一 patch 编号（未在 D1 范围）。
2. 严格门后每步仍有 24 条 `feasible=null`（`max_feasibility_checks=48` / 72 候选）；D1 只保证它们不被执行，不让它们“变可行”。扩大检查预算需单独评估耗时。
3. `scan_context_bridge` 仍把 snapshot_id 当 observation_id（legacy 桥），D1 未修；D1 路径（逐次执行）已正确。
4. 冻结 ledger schema 与任务字段冲突：region ids 必空、error 只能 DEFERRED；P1-1 因此 PARTIAL。
5. `logical_target_key` 存在两处口径（provider 侧不含 region，pool 侧含 region）；当前仅记录，不参与选择。
6. 单次 Isaac 冒烟无法证明阈值余量；Step 11 余量审计已在 Stage C.1 完成，本批未重跑 12 步。

## 8. 复现

```powershell
# 单测
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -v

# B2 冒烟（三开关全开）
$env:M4_3_2_DIAG_DIR="runs\m3_2_2\d1_smokeB2_diag"
$env:M4_3_2_DIAG_RUN_ID="d1_smokeB2"
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 3 `
  --label d1_smokeB2 --config _scratch\m3_agent_b2a.yaml --record-steps --integrity `
  --region-binding --candidate-identity --experience-ledger-dir runs\m3_2_2\d1_smokeB2_ledger
```

产物：`runs/m3_2_2/d1_smokeB2_on_20261122_213442/`、session `runs/m3_2_2/scan_session/run_d1_smokeB2_on_20261122_213442/`、ledger `runs/m3_2_2/d1_smokeB2_ledger/experience_ledger.jsonl`。
