# D1.1-B · Experience Ledger v4 契约审计与设计（只读）

- 审计对象：Experience Ledger v3 冻结契约（`docs/schemas/m4_3_2/experience_ledger.schema.json`，`m4-3.2.el.3`）、v3 实现（`agent_harness/experience_ledger.py`）、唯一生产者（`agent_harness/scan_loop_v2.py::_ledger_append`）、底层落盘（`agent_harness/recording/atomic.py::append_jsonl`）、契约文档（`docs/M4_3_2_BATCH1_CONTRACT.md` §7–§11）、真实产物（`runs/m3_2_2/d1_smokeB2_ledger/`）。
- 边界：**只读**。未修改任何代码、未新建/改写任何 schema 文件、未跑写操作。本笔记是本次唯一落盘物。文末「草案已实跑」的校验用 `python -` 内存执行，不落文件。
- 结论用途：为 D2 的 "独立 v4 + v3 只读兼容" 提供冻结输入。

---

## 0. 五条结论

1. **v3 装不下 D1.1 的 20 个字段**。逐项判定：OK 4、PARTIAL 4、MISSING 5、RENAME 1、CONFLICT 6。其中 6 个 CONFLICT 里有 3 个是**语义标错**（把原始体素计数标成 `VOXEL_EQUIVALENT`、实际增益只有全图 delta、误差定义只允许 `ACTUAL_MINUS_PREDICTED_TOTAL`），加字段补不了，必须换契约。
2. **v3 的 `DEFERRED` 掩盖了真实情况**。真实 ledger 3 条的预测口径是「候选视锥内新增表面体素」、实测口径是「全图融合前后差值」，两者**本来就不同口径**；v3 一律写 `DEFERRED`，读的人无法区分「还没校准」与「根本不可比」。v4 把这件事显式成 `UNCOMPARABLE_SCOPE`。
3. **v4 必须是独立 schema + 独立模块**。`experience_ledger.schema.json` 的 sha256 是 `d338eda242a59438…efbe94`（与 `docs/M4_3_2_BATCH1_2_SHA256_MANIFEST.txt` 一致），`experience_ledger.py` 在 `docs/STAGE_D1_SHA256_MANIFEST.txt` 里由 `_scratch/d1/make_manifest.py:9` 生成。动任一字节都会让 Layer-1 冻结清单与 D1 证据清单失效。
4. **兼容靠「文件名 + 行内 `schema_version`」双判据，历史文件只读不迁移**。注意一个不对称：v3 的行**物理上不可能**带 `schema_version`（`experience_ledger.py:110-124` 的键白名单会拒），所以行内判据只对 v4 生效，v3 只能靠文件名/结构嗅探。
5. **v4 草案已实跑校验**：3 条真实 ledger 重投影行全部通过，11 个负例全部按预期被拒（含 `oneOf` 排他、`region_binding` 耦合、`scope→metric` 允许表、缺 `execution_id`）。见 §7.3。

---

## 1. 审计方法与只读证据

| 手段 | 用途 | 说明 |
|---|---|---|
| `read` / `grep` | 读契约、实现、测试、真实产物 | 未执行 `git`（仓库无 `.git`，见 CLAUDE.md 注意事项 13） |
| `pwsh Get-FileHash` | 确认冻结文件字节未变 | 与既有 manifest 对照 |
| `pwsh ConvertFrom-Json` | 逐键读真实 ledger 的实测值 | 见 §7 的原始值列 |
| `python -`（stdin，不落盘） | 用 `jsonschema` 校验 v4 草案 | 3 正例 + 11 负例 + 2 边界正例 |

未做的事（诚实声明）：没有跑 `python -m unittest discover`（本次零改动，无需回归；D2 才需要）；没有修改任何文件；没有用 jsonschema 校验 v3 冻结 schema 本身（`_scratch/d1/validate_ledger_schema.py` 已是既有闸门）。

**只读合规自证**（审计结束时实测，与 manifest 逐字节一致）：

| 文件 | 实测 sha256 | manifest 记录 |
|---|---|---|
| `docs/schemas/m4_3_2/experience_ledger.schema.json` | `d338eda242a594387f535ca7611d70fdd75b1d5ce1fc5e39800c2676b1efbe94` | 同（`docs/M4_3_2_BATCH1_2_SHA256_MANIFEST.txt`） |
| `agent_harness/experience_ledger.py` | `8683ea57d3e19052004a83057c5dcec6ce4c4027aa45cc527349a3365a911f70`（42141 B） | 同（`docs/STAGE_D1_SHA256_MANIFEST.txt`） |

---

## 2. v3 事实基线

### 2.1 冻结与不可改性

| 文件 | 冻结证据 | 处置 |
|---|---|---|
| `docs/schemas/m4_3_2/experience_ledger.schema.json`（691 行） | sha256 `d338eda242a594387f535ca7611d70fdd75b1d5ce1fc5e39800c2676b1efbe94`，见 `docs/M4_3_2_BATCH1_2_SHA256_MANIFEST.txt` | 只读；v4 另起文件 |
| `agent_harness/experience_ledger.py`（1051 行） | `docs/STAGE_D1_SHA256_MANIFEST.txt` 成员 | 只读；v4 另起模块 |
| `agent_harness/recording/atomic.py` | 不得改（M4-2.2A 冻结区） | 只复用 API |

### 2.2 落盘投影形态

v3 的磁盘格式不是 schema 顶层文档，而是**每行一条 `$defs/entry`**，envelope 只在 `finalize()` 写一次进 meta.json（`experience_ledger.py:12-29` 的 "on-disk projection" 说明）。这一点决定了 v4 的判据设计：逐行要有自己的版本标记，不能指望外层 envelope。

- 账本：`<dir>/experience_ledger.jsonl`（`experience_ledger.py:85`），一行一条。
- 摘要：`<dir>/experience_ledger.meta.json`（`:86`），9 键，tmp + `os.replace` 原子写（`:848-867`）。

### 2.3 v3 字段地图（结构事实）

| v3 路径 | 行号 | 语义/取值 | D1.1 相关性 |
|---|---|---|---|
| `execution_id` | schema:119-123 / entry required :105 | `^exe_…$`，与 `identity.execution_id` 双写 | 要求字段 #4 |
| `episode_step` / `attempt` | :124 / :128-132 | 步号、该步第 k 次尝试 | 排序与重试追溯 |
| `identity.episode_id` | :175-179 | 必填 | #1 |
| `identity.snapshot_id` | :156-161 | 可空 | #2 |
| `identity.decision_id` | :144-149 | 可空 | #3 |
| `identity.candidate_id` | :150-155 | 可空、无模式约束 | #7 |
| `identity.candidate_pool_version` | :168-174 | 可空 int | #9 |
| `versions.candidate_pool_version` | :222-227 | 与 identity 双写（`build_entry:681-685` 校验一致） | #9 |
| `target.target_patch_ids` | :240-245 | 候选 `target_patch_ids` 直接拷（`world/snapshot.py:1254` 同样直接拷） | #10 |
| `target.target_frontier_ids` | :246-251 | 同上 | — |
| `target.target_region_ids` | :252-259 | **`maxItems: 0`，恒空** | #11 |
| `target.target_region_binding` | :260-262 | `const UNMAPPED` | #11 |
| `target.attribution_status` | :263-271 | ATTRIBUTED / PARTIAL / UNATTRIBUTED | #10 |
| `prediction.surface_gain` | :290-295 | **`integer`**，写侧把 float 四舍五入（`experience_ledger.py:281-298`） | #12 |
| `prediction.free_unknown_gain` | :296-301 | 可空 int | — |
| `prediction.total_gain` | :302-307 | number，加权合成 | #12 |
| `prediction.metric` | :308-310 | **`const "VOXEL_EQUIVALENT"`** | #14 |
| `prediction.unit` | :311-317 | voxel / voxel_equivalent | — |
| `actual.new_surface_voxels` | :333-338 | 可空 int（全图单步差） | #13 |
| `actual.new_free_voxels` | :339-344 | 可空 int | — |
| `actual.gain_scope` | :345-348 | **`const GLOBAL_STEP_DELTA`** | #17 |
| `execution.status` | :369-377 | OK/FAILED/INVALID_OBSERVATION/TIMEOUT/NOT_ATTEMPTED | — |
| `execution.observation_valid` | :397-402 | 可空 bool（生产侧恒 `null`，`:559-562`） | — |
| `execution.fusion_status` | :403-410 | FUSED/REJECTED_BY_QUALITY_GATE/NOT_ATTEMPTED/UNKNOWN | — |
| `execution.executed_candidate_id` | :419-426 | 可空、**`^cand_…$`** | #7 |
| `comparison.status` | :437-446 | **COMPARABLE / NOT_COMPARABLE / DEFERRED** | #18 |
| `comparison.prediction_error` | :447-452 | number\|null，受 `allOf:547-627` 约束 | #20 |
| `comparison.error_definition` | :453-462 | **仅 `["ACTUAL_MINUS_PREDICTED_TOTAL", null]`** | #19 |
| `comparison.calibrated` | :469-472 | `const false` | — |
| `provenance.*` | :517-545 | subject / synthetic / isolation_verified / recorder | — |
| `evidence_refs*` | :475-516 | 无生产者，`NOT_IMPLEMENTED` | — |

### 2.4 v3 的六条硬限制（后文用 L1…L6 引用）

- **L1 `target_region_ids` 恒空**：schema `maxItems: 0`（:252-259），写侧主动丢弃并记 note（`experience_ledger.py:417-456`，:439-443）。即使生成侧已经能给出 region（`viewpoint_manager.py:68`、`scan_loop_v2.py:844-884`），账本也不转发（`:522-523` 只取 patches/frontiers）。
- **L2 预测增益被降精度**：`surface_gain` 是 `integer`，写侧 `_optional_int_rounded` 四舍五入并在 `target.attribution_note` 里留 note（真实值 `"prediction.surface_gain rounded float->int (399.0->399)"`）。
- **L3 `comparison.status` 只能 `DEFERRED`**：`experience_ledger.py:570-593` 对任何非 `DEFERRED` 直接 `ValueError`；`prediction_error` 非 null 也直接拒绝。
- **L4 误差定义只允许一种**：schema `:453-462` 只接受 `ACTUAL_MINUS_PREDICTED_TOTAL`；而实际代码里存在三套公式（见 §4.4）。
- **L5 没有观测窗口**：entry 键白名单 `:110-124` 里没有任何 `observation_id`、`geometry_hash`、`scope` 平铺字段。
- **L6 唯一性未强制**：`ExperienceLedger.append` / `_check_entry`（`:754-846`）不检查重复 `(episode_id, execution_id)`，`summary()` 的 closure 只查 `pool_version` 非空 + id 格式（`:942-949`）。契约 R12 的唯一性只写在文本里。

### 2.5 `append_jsonl` 的保证与边界

`agent_harness/recording/atomic.py:54-85`：

| 保证 | 证据 | 对 v4 的约束 |
|---|---|---|
| 单次 `os.write` 整行 + `fsync` | :78-82 | 不会出现半行，除非进程被强杀在 write 中 |
| 不建父目录 | :57-59 | 写入前必须 `mkdir`（v3 在 `:795-796` 做） |
| `allow_nan=False`、`sort_keys=True`、紧凑分隔符 | :64-74 | 不能写 NaN/Inf；键序稳定（利于哈希比对） |
| 返回**含换行**的 sha256 | :60, :85 | 逐行内容哈希可比对 |
| `write_json_atomic` 用 `.tmp-partial` + `os.replace` | :88-109、:19 | meta 写一半可被 `find_partial_writes` 识别 |

结论：v4 可以原样复用这两个函数，不需要新的落盘原语。

---

## 3. D1.1 要求字段逐项对照（20 项）

判定口径：**OK** = 现契约可直接承载且语义正确；**PARTIAL** = 有字段但约束/完备性不足；**MISSING** = 无承载字段；**RENAME** = 有等价字段但命名/位置需改变；**CONFLICT** = 现约束与要求**语义矛盾**，不破坏冻结无法满足。

| # | D1.1 字段 | v3 承载 | 证据 | 判定 | 差距 |
|---|---|---|---|---|---|
| 1 | `episode_id` | `identity.episode_id` | schema:175-179；writer:770-774 | **OK** | — |
| 2 | `snapshot_id` | `identity.snapshot_id` | schema:156-161；`scan_loop_v2.py:531` | **OK** | 可空，需语义约束（见 §5.6 S3） |
| 3 | `decision_id` | `identity.decision_id` | schema:144-149；`scan_loop_v2.py:534` | **OK** | — |
| 4 | `execution_id` | entry + identity 双写 | schema:119-123,180-184 | **PARTIAL** | 格式 OK，**唯一性无任何代码检查**（L6） |
| 5 | `basis_observation_id` | 无 | 键白名单 :110-124；生产者有 `StepRecordV2.observation_id`（:135）但未转发 | **MISSING** | 账本与观测帧无链接；`decision.context.observation_id` 实为 snapshot_id，不可替代 |
| 6 | `result_observation_id` | 无 | 同上 | **MISSING** | 且追加时点拿不到结果帧（见 §4.5） |
| 7 | `candidate_id` | `identity.candidate_id` | schema:150-155；`scan_loop_v2.py:510` | **PARTIAL** | 可空违反 R12；只记 selected，不记 executed（`execution.executed_candidate_id` 实际恒缺） |
| 8 | `geometry_hash` | 无 | `StepRecordV2.candidate_geometry_hash` :149 未转发 | **MISSING** | 候选身份不可复算 |
| 9 | `pool_version` | identity + versions 双写 | schema:168-174,222-227；:681-685 | **RENAME** | 两处同名不同位置，消费侧易错；v4 合并为单值 |
| 10 | `canonical_patch_ids` | `target.target_patch_ids` | schema:240-245；`scan_loop_v2.py:522-523` | **PARTIAL** | 无 canonical 排序/去重/截断标记；真实值未排序（§7.2） |
| 11 | `region_ids` | `target.target_region_ids` | schema:252-259 | **CONFLICT** | `maxItems: 0`，物理不可写（L1） |
| 12 | `predicted_gain` | `prediction.surface_gain` | schema:290-295 | **CONFLICT** | int 强转 + 同时存在 `total_gain` 但无 scope 区分（L2） |
| 13 | `actual_gain` | `actual.new_surface_voxels` | schema:333-348 | **PARTIAL** | 只有全图单步 delta，不携带任何归因范围 |
| 14 | `prediction_metric` | `prediction.metric` | schema:308-310 | **CONFLICT** | `const VOXEL_EQUIVALENT`，但 `surface_gain` 是**原始体素数**，标错单位 |
| 15 | `actual_metric` | 无 | schema:323-359 | **MISSING** | 只有 `gain_scope`，无 metric |
| 16 | `prediction_scope` | 无 | — | **MISSING** | 实际口径是候选视锥（`candidates.py:661`），无字段表达 |
| 17 | `actual_scope` | `actual.gain_scope` | schema:345-348 | **OK** | 值正确（GLOBAL_STEP_DELTA），但 `const` 无法扩展 |
| 18 | `comparison_status` | `comparison.status` | schema:437-446 | **CONFLICT** | 枚举不兼容（NOT_COMPARABLE/DEFERRED vs 要求的四态），且写侧钉死 `DEFERRED`（L3） |
| 19 | `prediction_error_definition` | `comparison.error_definition` | schema:453-462 | **CONFLICT** | 只允许 `ACTUAL_MINUS_PREDICTED_TOTAL`，与代码实际公式不符（L4） |
| 20 | `prediction_error` | `comparison.prediction_error` | schema:447-452 + allOf:547-627 | **CONFLICT** | 结构约束对，但口径不可达（L3/L4）；未约束符号 |

**统计：OK 4 / PARTIAL 4 / MISSING 5 / RENAME 1 / CONFLICT 6。**

注意 OK 里的 2 号：`snapshot_id` 可空是合理的（无快照的合成行），但 v4 需要一条运行时规则保证「真实执行行必须有 snapshot」（§5.6 S3），否则追溯链断在第一步。

---

## 4. 六处冲突的机理

### 4.1 region_ids 物理不可写（L1）

- 现象：D1 已在生成侧接通 region 绑定（`scan_loop_v2.py:844-884`，`replace(candidate, target_region_ids=(str(ids[idx]),))` :878），但账本层 `maxItems: 0`，写侧主动丢弃。
- 机理：`_normalize_target`（`experience_ledger.py:417-456`）把 `target_region_ids` 从输入里删掉，写 `[]` + `UNMAPPED` + note，`summary()` 里再把 `region_aggregation` 报成 `UNAVAILABLE`（:959）。
- 后果：任何「按 region 统计预测/实测增益」的分析在 v3 上都不可能；D1 的 region 工作只能停在候选侧，无法进 GA/校准。
- v4 处置：`region_ids` + `region_binding` 两字段耦合（UNMAPPED ⇒ 空数组，BOUND ⇒ 非空）。**粒度必须写清**：当前绑定是"候选目标点所在的那 1 个 region"（`:878`，单点 `grid.assign`），不是"覆盖面集合"。schema 因此只约束 `minItems: 1` 不锁上限，给 D2 的 patch 级绑定留空间。

### 4.2 预测增益：降精度 + 双增益 + 单位标错

三层叠加：

1. **降精度**：`surface_gain` 是 `integer`（schema:290-295），写侧四舍五入（`experience_ledger.py:281-298`）。真实产物里 3 条全部留下 note `"… rounded float->int (399.0->399)"` 等。
2. **双增益无区分**：`surface_gain`（原始体素计数）与 `total_gain`（加权合成）并列（schema:290-307），但 `metric` 只有一个 `VOXEL_EQUIVALENT`，读的人无法判断哪个是测量、哪个是策略打分。
3. **cap 主导**：`candidates.py:663-667` 的合成为 `total = surface + w·min(free, 2·surface+100)`。用真实 3 条反算：

| 条目 | `surface_gain` | `total_gain` | 反算 `(total-surface)/w` | cap `2·surface+100` | 结论 |
|---|---|---|---|---|---|
| step0 | 399 | 443.9 | 44.9 / 0.05 = **898** | 898 | 恰好命中上限 |
| step1 | 250 | 268.85 | 18.85 / 0.05 = **377** | 600 | 未命中 |
| step2 | 166 | 187.6 | 21.6 / 0.05 = **432** | 432 | 恰好命中上限 |

反算要求 `w = 0.05`（`candidates.py:150` 的默认值）才是整数；而该 run 的配置 `_scratch/m3_agent_b2a.yaml:107` 写的是 `free_unknown_weight: 0.5`。**配置声明值与生效值不一致**，且 3 条里 2 条的 `total_gain` 由 cap 公式决定。→ v4 必须记录**生效**的 `metric_params`，并在 D2 复核生成侧参数来源（§8 R6）。

### 4.3 comparison 三状态不可用（L3）

- schema 枚举是 `COMPARABLE / NOT_COMPARABLE / DEFERRED`（:437-446），D1.1 要求的是 `COMPARABLE / UNCOMPARABLE_SCOPE / UNCOMPARABLE_WINDOW / UNAVAILABLE`。
- 更严重：写侧把 `status` 钉死成 `DEFERRED`（`:570-593`），任何 `COMPARABLE` 都抛 `ValueError`。所以 v3 永远产不出可比记录，`allOf:549-595` 那段 COMPARABLE 约束**在真实产物里从未被触发**。
- 后果：v3 账本对"校准"是零信息——`DEFERRED` 同时表示"还没算"和"算不出来"。

### 4.4 prediction_error：三套公式 + 符号相反 + 不可达

| 位置 | 公式 | 符号 | 是否落盘 |
|---|---|---|---|
| `scan_loop_v2.py:2967-2971`、`:54` | `predicted_surface − actual_surface`，定义串 `PREDICTED_SURFACE_MINUS_ACTUAL_SURFACE_VOXELS` | 预测−实测 | 进 `StepRecordV2.prediction_error`，**不进账本** |
| `vlm_live.py:422-441` | `actual_surface − predicted_surface` | 实测−预测 | 进 policy 诊断 |
| schema `:453-462` | `ACTUAL_MINUS_PREDICTED_TOTAL`（total 口径） | 实测−预测（total） | 允许，但写侧禁止（L3） |

三处同名不同义、其中两处**符号相反**。契约 §7.3 规则③要求 error 只作诊断、不得作完成证据，这一点三处都没写进 schema。v4 固定为 `error = actual − predicted`（与 `vlm_live.py:441`、schema 定义串同向），legacy 的 `PREDICTED_SURFACE_MINUS_ACTUAL_SURFACE_VOXELS` 在迁移表里显式改名（§6.4），不加负号硬转。

### 4.5 观测窗口四件套缺失（L5）

- `StepRecordV2` 里有 `observation_id`（:135）与 `observation_fresh`（:155），obs id 在 `:621-622` 铸造；但 `_ledger_append`（:487-571）一个都没转发。
- 结果帧语义：`runs/m3_2_2/d1_smokeB2_on_20261122_213442/m3_2_2_loop.json` 的 `loop.steps` 显示 step k 的 `observation_id` 是 `…_s000k_f00000k`，而 step k 的融合结果成为 step k+1 的 basis（`…_s0001_f000001` 等）→ **末步的结果帧永远拿不到 id**（final-frame hole），所以 v4 的 `result_observation_id` 末条必须允许 `null`，且这是正常值不是缺失。
- `decision.context.observation_id` **实为 snapshot_id**（真实文件里是 `snap_s0000_map0001_c0000_p0001_r0001`），已在 `D1_B_observation_prediction.md` 判为 ID 错绑 → v4 绝不能用它填 `basis_observation_id`，必须从 `StepRecordV2.observation_id` 转发。

### 4.6 身份三缺：pool 双写、唯一性不查、executed 恒缺

- `pool_version` 在 `identity`（:168-174）与 `versions`（:222-227）各写一份，`build_entry:681-685` 强制一致——冗余但至少一致。v4 收成单值。
- 唯一性：v3 无检查（L6）。真实产物 3 条不重复是运气（loop 每个执行 id 天然唯一），但**崩溃重启后重放**会重复记账，而 `summary()` 的 closure 仍然报 `CLOSED`（`:942-949`）。更细的唯一性论证见 `docs/M4_3_2_audit/B1_2_B_ledger_identity.md` §6，本笔记不重复。
- `execution.executed_candidate_id` 在真实 3 条里**字段整体缺失**（`_ledger_append` 的 execution 字典只有 status/observation_valid/fusion_status/failure_reason，:558-567）。契约规则⑨「决策候选与执行候选分开记」在 v3 上实际未满足：发生替换时账本只剩 selected。
- 还有一个坑：v3 的 `executed_candidate_id` 要求 `^cand_…$`（schema:419-426，`experience_ledger.py:89`），而真实候选 id 是 `gc_pool_m2b1_section_x+0.00_s-1`、`gc_dir_p_13_9_6_00_060_+0.00`（`gc_` 前缀）→ **一旦有人真的转发，v3 会直接 `ValueError`**（`:560-566`）。v4 必须去掉前缀正则。

---

## 5. v4 设计

### 5.1 放置与命名

| 项 | 取值 | 理由 |
|---|---|---|
| schema | `docs/schemas/m4_3_2/experience_ledger.v4.schema.json`（新文件） | 不碰 el.3 字节 |
| 实现 | `agent_harness/experience_ledger_v4.py`（新模块） | 不碰 STAGE_D1 清单成员 |
| `schema_version` | `const "m4-3.2.el.4"` | 沿用 `m4-3.2.<对象>.el.<n>` 命名，n 递增 |
| `document_version`（meta） | 先 `"DRAFT"`，lead 冻结后改 `"FROZEN"` | 与 v3 的 meta 语义分离，抑制「未定稿却当冻结用」 |
| 数据文件 | `experience_ledger.v4.jsonl` / `experience_ledger.v4.meta.json` | 目录混放也能靠文件名分流 |
| 开关 | `LoopConfigV2.experience_ledger_v4_enabled = False`（新增） | 默认关闭，保持 D1 行为不变 |

### 5.2 三层版本判据

| 优先级 | 手段 | 命中条件 | 结论 |
|---|---|---|---|
| 1 | 行内 `schema_version` | `== "m4-3.2.el.4"` → v4；`== "m4-3.2.el.3"` → v3 | 最强，但**只有 v4 行会有它** |
| 2 | 文件名 | 含 `.v4.` → v4；精确 `experience_ledger.jsonl` → v3 | 目录混放、整文件读时可靠 |
| 3 | 结构嗅探 | 有 `identity`/`versions`/`prediction.surface_gain` → v3；有 `comparison.status ∈ 四态` 且 `prediction.gain` → v4 | 兜底，用于人工构造/被改名的文件 |
| 4 | 都不命中 | 计 `UNKNOWN_VERSION`，**保留原行但不进任何模型**，计数进 meta | 不猜、不改写 |

不对称性必须写进实现注释：v3 的键白名单（`:110-124`）会拒绝任何多出的 `schema_version`，所以「给 v3 行补版本号」这条路物理上不存在——历史文件只能靠文件名与结构识别。

### 5.3 字段表（必填 / 可选）

`●` 必填不可空，`◐` 必填可 null，`○` 可选。

| 字段 | 类型 | | 说明 |
|---|---|---|---|
| `schema_version` | `"m4-3.2.el.4"` | ● | 行级判据 |
| `episode_id` | string | ● | |
| `execution_id` | `^exe_…$` | ● | 唯一键半边 |
| `episode_step` | int ≥0 | ● | 排序/窗口 |
| `attempt` | int ≥0 | ● | 同一步重试（沿用 v3 三义之一并锁死） |
| `snapshot_id` | string\|null | ◐ | 真实执行必须非空（§5.6 S3） |
| `decision_id` | string\|null | ◐ | |
| `basis_observation_id` | string | ● | 本步决策依据帧 |
| `result_observation_id` | string\|null | ◐ | 末步为 null（final-frame hole） |
| `candidate_id` | string\|null | ◐ | **selected**（决策侧） |
| `executed_candidate_id` | string\|null | ◐ | **executed**（执行侧，替换时与 selected 不同） |
| `pool_version` | int ≥0 | ● | 合并 v3 双写 |
| `geometry_hash` | `^[0-9a-f]{16}$`\|null | ◐ | 与 `versioning/pool.py:115-116` 同源 |
| `canonical_patch_ids` | string[]（uniqueItems） | ● | 排序去重后（§5.6 S1） |
| `region_ids` | string[] | ● | 与 `region_binding` 耦合 |
| `region_binding` | `UNMAPPED`\|`BOUND` | ● | |
| `prediction` | `$defs/gain_measurement` | ● | 见下 |
| `actual` | `$defs/gain_measurement` | ● | 同上 |
| `comparison` | `$defs/comparison` | ● | 见下 |
| `execution_status` | 5 态 | ● | 沿用 v3 枚举 |
| `fusion_status` | 4 态 | ● | 沿用 |
| `observation_fresh` | bool | ● | `UNCOMPARABLE_WINDOW` 的判据（`scan_loop_v2.py:155`） |
| `failure_reason` | string\|null | ○ | FAILED 时必填 |
| `synthetic` | bool | ● | 诚实性（沿用 v3 provenance） |
| `recorder` | `SCAN_LOOP_V2`\|`StepRecorderV2`\|`SYNTHETIC_EXAMPLE` | ● | 新增前者，补 D1_C:485 的缺口 |

20 个 D1.1 字段全覆盖：`prediction.{gain,metric,scope}` ↔ #12/#14/#16，`actual.{gain,metric,scope}` ↔ #13/#15/#17，`comparison.{status,error_definition,error}` ↔ #18/#19/#20。

**命名取舍**：把「增益 + 口径 + 范围 + 可用性」收成一个 `gain_measurement` 值对象，预测/实测两侧共用同一 `$defs`。理由是 §4 的六处冲突里有一半来自「两侧字段各写各的、规则无法复用」；共用定义后 `scope→metric` 允许表、`availability↔gain` 空值一致性只需写一次，两侧不可能漂移。若 lead 要求严格平铺名字，映射是机械的（`prediction_gain = prediction.gain`，其余同理），schema 规则要写两遍——这是本设计唯一有争议的点（§8 R9）。

`comparison` 三键：`status`（四态）、`error_definition`（`ACTUAL_MINUS_PREDICTED`\|null）、`error`（number\|null），外加可选 `reason`（说明为何不可比，v3 的 `DEFERRED` 缺的正是这个）。

### 5.4 枚举

| 枚举 | 取值 | 与 v3 的关系 |
|---|---|---|
| `comparison.status` | `COMPARABLE` / `UNCOMPARABLE_SCOPE` / `UNCOMPARABLE_WINDOW` / `UNAVAILABLE` | v3 `COMPARABLE` 保留；`NOT_COMPARABLE` 拆成三个有信息量的态；`DEFERRED` 取消（"没算"不是一种可比性状态，见 §5.7） |
| `gain_metric` | `SURFACE_VOXELS` / `FREE_UNKNOWN_VOXELS` / `TOTAL_VOXELS` / `VOXEL_EQUIVALENT` | 取代 `const VOXEL_EQUIVALENT`；`VOXEL_EQUIVALENT` 只给真正的加权合成用 |
| `gain_scope` | `CANDIDATE_VIEW_FRUSTUM` / `CANDIDATE_TARGET_SET` / `PATCH_SUBSET` / `REGION_SUBSET` / `GLOBAL_STEP_DELTA` | 取代 `const GLOBAL_STEP_DELTA`；前四个是预测侧的真实口径 |
| `availability` | `AVAILABLE` / `DEGRADED` / `STALE` / `UNAVAILABLE` | 从 v3 六态里去掉 `UNKNOWN`（与 `UNAVAILABLE` 语义重叠）和 `UNMAPPED`（那是绑定态不是可用性） |
| `error_definition` | `ACTUAL_MINUS_PREDICTED`（仅 COMPARABLE 时非 null） | 取代 `ACTUAL_MINUS_PREDICTED_TOTAL`；符号固定实测−预测 |

### 5.5 v4 schema 草案（已实跑，见 §7.3）

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://embodied-ai.local/schemas/m4_3_2/experience_ledger.v4.schema.json",
  "title": "M4-3.2 Experience Ledger entry v4",
  "description": "一行一条执行记录。与 el.3 的差别：预测/实测各自携带 metric+scope；comparison 区分口径不可比/窗口不可比/不可用；prediction_error 只在 COMPARABLE 时为数值，符号固定 actual - predicted。",
  "type": "object",
  "additionalProperties": false,
  "required": ["schema_version","episode_id","execution_id","episode_step","attempt",
               "snapshot_id","decision_id","basis_observation_id","result_observation_id",
               "candidate_id","executed_candidate_id","pool_version","geometry_hash",
               "canonical_patch_ids","region_ids","region_binding",
               "prediction","actual","comparison",
               "execution_status","fusion_status","observation_fresh","synthetic","recorder"],
  "properties": {
    "schema_version": {"const": "m4-3.2.el.4"},
    "episode_id": {"type": "string", "minLength": 1},
    "execution_id": {"type": "string", "pattern": "^exe_[A-Za-z0-9_.:-]+$"},
    "episode_step": {"type": "integer", "minimum": 0},
    "attempt": {"type": "integer", "minimum": 0},
    "snapshot_id": {"type": ["string","null"]},
    "decision_id": {"type": ["string","null"]},
    "basis_observation_id": {"type": "string", "minLength": 1},
    "result_observation_id": {"type": ["string","null"]},
    "candidate_id": {"type": ["string","null"]},
    "executed_candidate_id": {"type": ["string","null"]},
    "pool_version": {"type": "integer", "minimum": 0},
    "geometry_hash": {"type": ["string","null"], "pattern": "^[0-9a-f]{16}$"},
    "canonical_patch_ids": {"type": "array", "items": {"type":"string","minLength":1}, "uniqueItems": true},
    "region_ids": {"type": "array", "items": {"type":"string","minLength":1}, "uniqueItems": true},
    "region_binding": {"enum": ["UNMAPPED","BOUND"]},
    "prediction": {"$ref": "#/$defs/gain_measurement"},
    "actual": {"$ref": "#/$defs/gain_measurement"},
    "comparison": {"$ref": "#/$defs/comparison"},
    "execution_status": {"enum": ["OK","FAILED","INVALID_OBSERVATION","TIMEOUT","NOT_ATTEMPTED"]},
    "fusion_status": {"enum": ["FUSED","REJECTED_BY_QUALITY_GATE","NOT_ATTEMPTED","UNKNOWN"]},
    "observation_fresh": {"type": "boolean"},
    "failure_reason": {"type": ["string","null"]},
    "synthetic": {"type": "boolean"},
    "recorder": {"enum": ["SCAN_LOOP_V2","StepRecorderV2","SYNTHETIC_EXAMPLE"]}
  },
  "$defs": {
    "gain_measurement": {
      "type": "object",
      "additionalProperties": false,
      "required": ["gain","metric","scope","availability"],
      "properties": {
        "gain": {"type": ["number","null"]},
        "metric": {"enum": ["SURFACE_VOXELS","FREE_UNKNOWN_VOXELS","TOTAL_VOXELS","VOXEL_EQUIVALENT", null]},
        "scope": {"enum": ["CANDIDATE_VIEW_FRUSTUM","CANDIDATE_TARGET_SET","PATCH_SUBSET","REGION_SUBSET","GLOBAL_STEP_DELTA", null]},
        "availability": {"enum": ["AVAILABLE","DEGRADED","STALE","UNAVAILABLE"]},
        "metric_params": {"type": ["object","null"], "additionalProperties": false,
                          "properties": {"free_unknown_weight": {"type":"number","minimum":0}}}
      },
      "oneOf": [
        {"properties": {"availability": {"enum": ["AVAILABLE","DEGRADED"]},
                        "gain": {"type": "number"},
                        "metric": {"type": "string"},
                        "scope": {"type": "string"}}},
        {"properties": {"availability": {"enum": ["STALE","UNAVAILABLE"]},
                        "gain": {"type": "null"},
                        "metric": {"type": "null"},
                        "scope": {"type": "null"}}}
      ],
      "allOf": [
        {"if": {"properties": {"scope": {"const": "CANDIDATE_VIEW_FRUSTUM"}}},
         "then": {"properties": {"metric": {"enum": ["SURFACE_VOXELS","VOXEL_EQUIVALENT"]}}}},
        {"if": {"properties": {"scope": {"const": "CANDIDATE_TARGET_SET"}}},
         "then": {"properties": {"metric": {"enum": ["SURFACE_VOXELS","TOTAL_VOXELS"]}}}},
        {"if": {"properties": {"scope": {"const": "PATCH_SUBSET"}}},
         "then": {"properties": {"metric": {"enum": ["SURFACE_VOXELS"]}}}},
        {"if": {"properties": {"scope": {"const": "REGION_SUBSET"}}},
         "then": {"properties": {"metric": {"enum": ["SURFACE_VOXELS"]}}}},
        {"if": {"properties": {"scope": {"const": "GLOBAL_STEP_DELTA"}}},
         "then": {"properties": {"metric": {"enum": ["SURFACE_VOXELS","FREE_UNKNOWN_VOXELS","TOTAL_VOXELS"]}}}}
      ]
    },
    "comparison": {
      "type": "object",
      "additionalProperties": false,
      "required": ["status","error_definition","error"],
      "properties": {
        "status": {"enum": ["COMPARABLE","UNCOMPARABLE_SCOPE","UNCOMPARABLE_WINDOW","UNAVAILABLE"]},
        "error_definition": {"enum": ["ACTUAL_MINUS_PREDICTED", null]},
        "error": {"type": ["number","null"]},
        "reason": {"type": ["string","null"]}
      },
      "oneOf": [
        {"properties": {"status": {"const": "COMPARABLE"},
                        "error": {"type": "number"},
                        "error_definition": {"const": "ACTUAL_MINUS_PREDICTED"}}},
        {"properties": {"status": {"const": "UNCOMPARABLE_SCOPE"}, "error": {"type": "null"}, "error_definition": {"type": "null"}}},
        {"properties": {"status": {"const": "UNCOMPARABLE_WINDOW"}, "error": {"type": "null"}, "error_definition": {"type": "null"}}},
        {"properties": {"status": {"const": "UNAVAILABLE"}, "error": {"type": "null"}, "error_definition": {"type": "null"}}}
      ]
    }
  },
  "allOf": [
    {"if": {"properties": {"comparison": {"properties": {"status": {"const": "COMPARABLE"}}}}},
     "then": {"properties": {
        "prediction": {"properties": {"availability": {"const": "AVAILABLE"}, "gain": {"type": "number"}}},
        "actual": {"properties": {"availability": {"const": "AVAILABLE"}, "gain": {"type": "number"}}}}}},
    {"if": {"properties": {"region_binding": {"const": "UNMAPPED"}}},
     "then": {"properties": {"region_ids": {"maxItems": 0}}}},
    {"if": {"properties": {"region_binding": {"const": "BOUND"}}},
     "then": {"properties": {"region_ids": {"minItems": 1}}}},
    {"if": {"properties": {"execution_status": {"const": "FAILED"}}},
     "then": {"properties": {"failure_reason": {"type": "string", "minLength": 1}}}},
    {"if": {"properties": {"fusion_status": {"const": "FUSED"}}},
     "then": {"properties": {"actual": {"properties": {"availability": {"const": "AVAILABLE"}}}}}}
  ]
}
```

一条实现注意（v3 踩过、v4 必须避开）：`COMPARABLE ⇒ 两侧 availability=AVAILABLE` 这条**只能写在根级 `allOf/then`**。若塞进 `comparison.oneOf` 的 COMPARABLE 分支，约束会作用在 `comparison` 对象上、找不到 `prediction`/`actual` 键而静默失效（v3 放在根级 :566-593 是对的）。

### 5.6 schema 表达不了的运行时规则

Schema 只能保证结构与枚举（契约 §8 已声明，:344）。以下 4 条必须由 writer/validator 保证，并配单测：

- **S1 `canonical_patch_ids` 必须字典序排序 + 去重**。`evidence/patches.py:98-99` 的 id 是 `p_<ix>_<iy>_<iz>`，字典序即坐标序；真实产物 step2 是 `["p_13_9_6","p_16_9_6","p_14_9_6","p_12_9_6"]`，**未排序**。v4 写入前排序，读侧可据此做集合比较。
- **S2 `COMPARABLE` 要求 `prediction.scope == actual.scope` 且 `prediction.metric == actual.metric`**。JSON Schema 无法比较两个属性值，只能运行时校验（这也是 v4 把 `error` 与 `status` 的联动放 schema、把**同口径**判断留运行时的分界）。
- **S3 真实执行行（`execution_status ∈ {OK, FAILED, INVALID_OBSERVATION, TIMEOUT}`）必须 `snapshot_id` 非空**；`NOT_ATTEMPTED` 允许 null。
- **S4 唯一性**：`(episode_id, execution_id)` 在同目录内唯一，**跨 v3/v4 文件也要查**（混放时同一 episode 可能出现两份）；重复即拒绝写入并计数，不静默覆盖。

### 5.7 `comparison.status` 派生算法（确定性，先到先得）

```
if prediction.gain is None or actual.gain is None:            -> UNAVAILABLE
elif prediction.availability != AVAILABLE or actual.availability != AVAILABLE:
                                                              -> UNAVAILABLE
elif prediction.scope != actual.scope or prediction.metric != actual.metric:
                                                              -> UNCOMPARABLE_SCOPE
elif observation_fresh is False or fusion_status != FUSED:     -> UNCOMPARABLE_WINDOW
else:                                                         -> COMPARABLE
                                                               error = actual.gain - prediction.gain
```

优先级 `UNAVAILABLE > UNCOMPARABLE_SCOPE > UNCOMPARABLE_WINDOW > COMPARABLE`，单调、可复算。写侧只按此表填，不自由发挥。`reason` 字段存人话解释（例如 "prediction scoped to candidate frustum, actual is whole-map step delta"），固定文案模板，便于聚合统计。

**关于取消 `DEFERRED`**：v3 的 `DEFERRED` 表示"口径对上了但先不算"。v4 认为这个状态有害——它让 100% 的行看起来"只是还没算"，掩盖了"预测与实测口径本来不同"。如果 D2 确实需要"暂不计算"的过渡态，正确答案是**不写 comparison 行**（该执行还没到可比阶段），而不是写一个值不确定的状态。

---

## 6. v3 只读兼容与迁移

### 6.1 三条只读原则

1. **不重写**：任何 v3 文件的 mtime/内容（sha256）在 v4 读之后必须逐字节不变。
2. **不原地升级**：不给 v3 行补 `schema_version`（物理上会被 v3 校验器拒，见 §5.2）；需要 v4 视图时**另建目录**写重投影结果。
3. **不混写**：一个 v4 writer 实例只写 `experience_ledger.v4.jsonl`；绝不 append 到 v3 文件（v3 的 `_check_entry` 也会因未知顶层键拒绝）。

### 6.2 reader 契约

```
read_ledger_dir(root) -> {v3: [...], v4: [...], unknown: [...], malformed: int, files: [...]}
  for path in sorted(glob("experience_ledger*.jsonl"), key=name):
      line_no = 0
      for raw in read_text(path, "utf-8", errors="replace").splitlines():
          line_no += 1
          if not raw.strip(): continue
          try: row = json.loads(raw)
          except JSONDecodeError: malformed += 1; continue     # 只计数，不中断
          ver = detect_version(row, path.name)                  # §5.2 四层
          if ver is None: unknown.append((path, line_no)); continue
          if ver == 3: validate_v3_shape(row) or malformed += 1
          else:        validate_v4_shape(row) or malformed += 1
```

要点：逐行容错（一行坏不毁全文件）；未知版本保留引用不丢弃；`malformed` 与 `unknown` 分开计数；**不**跨文件去重，去重只在显式的 `summary_mixed()` 里做并报告冲突。

### 6.3 writer 隔离

- v4 writer 构造时校验目录内**不存在** `experience_ledger.jsonl`（同名 episode）——存在则要求显式 `allow_coexist=True`，并在 meta 里记 `coexists_with_v3: true`。
- 同一进程同时开 v3 与 v4（迁移期对拍）时，两个 writer 写两个文件名，互不可见。
- v3 侧零改动：D2 只加 `experience_ledger_v4_enabled` 一个开关和一条旁路调用，`_ledger_append` 的现有行为（:487-571）保持逐字节不变。

### 6.4 v3 → v4 迁移映射

| v3 | v4 | 变换 |
|---|---|---|
| `identity.episode_id` | `episode_id` | 直搬 |
| `identity.snapshot_id` | `snapshot_id` | 直搬 |
| `identity.decision_id` | `decision_id` | 直搬 |
| `execution_id`（entry/identity 双写） | `execution_id` | 合并为单值，校验一致 |
| （缺） | `basis_observation_id` | **从 loop 的 `StepRecordV2.observation_id` 补**；历史 run 若无 loop 记录则置 `"UNKNOWN"` 并计入 `unrecoverable_fields`（不许静默填 snapshot_id） |
| （缺） | `result_observation_id` | 取下一步 basis；末步 `null` |
| `identity.candidate_id` | `candidate_id` | 直搬（语义=selected） |
| （缺） | `executed_candidate_id` | 从 loop `StepRecordV2.executed_candidate_id` 补；历史 run 缺则 `null` 并在 meta 记 `executed_identity_missing: n` |
| `identity.candidate_pool_version` + `versions.candidate_pool_version` | `pool_version` | 取同一值，冲突即拒 |
| （缺） | `geometry_hash` | 从 loop `candidate_geometry_hash` 补 |
| `target.target_patch_ids` | `canonical_patch_ids` | 排序去重 |
| `target.target_region_ids`（恒空） | `region_ids` | `[]`；binding 视生成侧证据定 `UNMAPPED`/`BOUND` |
| `target.target_region_binding` | `region_binding` | 直搬 |
| `prediction.surface_gain`（int） | `prediction.gain`（number） | 保留整数值本身；四舍五入的原始 float 已丢，记 `precision_loss: true` |
| `prediction.total_gain` | `prediction.metric_params` | **不迁移为 `gain`**：它是加权合成分，若迁移必须标 `metric=TOTAL_VOXELS` 且带 `free_unknown_weight` |
| `prediction.metric`（const VOXEL_EQUIVALENT） | `prediction.metric` | 纠正为 `SURFACE_VOXELS`（因为 `surface_gain` 是原始计数） |
| `prediction.scope`（缺） | `prediction.scope` | 由生产者语义定为 `CANDIDATE_VIEW_FRUSTUM`，记 `scope_inferred: true` |
| `actual.new_surface_voxels` | `actual.gain` | 直搬，`metric=SURFACE_VOXELS` |
| `actual.gain_scope` | `actual.scope` | `GLOBAL_STEP_DELTA` 直搬 |
| `actual.metric`（缺） | `actual.metric` | `SURFACE_VOXELS` |
| `comparison.status`（DEFERRED） | `comparison.status` | **按 §5.7 重算**，不照搬：口径不同 → `UNCOMPARABLE_SCOPE` |
| `comparison.prediction_error` | `comparison.error` | 恒 null → null（保持） |
| `comparison.error_definition` | `comparison.error_definition` | null → null |
| `execution.status` / `fusion_status` | 同名 | 直搬 |
| （缺） | `observation_fresh` | 从 loop 取；历史缺则 `true` 并记 `fresh_inferred` |
| `provenance.synthetic` / `recorder` | 同名 | `recorder` 映射：`SESSION_JSON` → `SCAN_LOOP_V2`（本 run 实际由 loop 写入），`StepRecorderV2`/`SYNTHETIC_EXAMPLE` 直搬 |

**legacy error 定义**：v3 的 `PREDICTED_SURFACE_MINUS_ACTUAL_SURFACE_VOXELS`（`scan_loop_v2.py:54`）与 v4 的 `ACTUAL_MINUS_PREDICTED` 符号相反。迁移时**不**做数值取反，只在 v4 行里写 `error_definition=ACTUAL_MINUS_PREDICTED` 且 `error=null`（本次 3 条都不可比），并在迁移报告里列 legacy 定义名。

### 6.5 迁移/兼容测试清单（18 条）

| # | 类型 | 输入 | 期望 |
|---|---|---|---|
| T1 | 判据 | v4 行（带 `schema_version`）放进 `experience_ledger.v4.jsonl` | 识别 v4，正常解析 |
| T2 | 判据 | v3 行放进 `experience_ledger.jsonl` | 识别 v3，正常解析 |
| T3 | 判据 | 结构像 v4 但无 `schema_version`、文件名也无法判定 | 计 `UNKNOWN_VERSION`，不进任何模型，不抛异常 |
| T4 | 混放 | 同目录同时有 v3 与 v4 文件 | 两个模型各自聚合；`summary_mixed()` 报 `v3_entries/v4_entries` 两个计数 |
| T5 | 负例 | **v3 行塞进 v4 文件**（含 `identity`/`versions`） | 被 v4 校验拒（`additionalProperties`），计 `malformed`，不污染 v4 集合 |
| T6 | 负例 | **v4 行塞进 v3 文件** | v3 校验拒（未知顶层键）；v4 reader 因文件名判 v3 而不接收 |
| T7 | 负例 | **缺 `execution_id`** | 拒（required） |
| T8 | 负例 | `execution_id = "exe-0001"`（下划线缺失） | 拒（pattern） |
| T9 | 负例 | `comparison.status=UNCOMPARABLE_SCOPE` 但 `error=5.0` | 拒（`oneOf` 排他） |
| T10 | 负例 | `comparison.status=COMPARABLE` 但 `error=null` | 拒 |
| T11 | 负例 | `COMPARABLE` 但 `actual.availability=UNAVAILABLE` | 拒（根级 if/then） |
| T12 | 负例 | `availability=AVAILABLE` 但 `gain=null` | 拒（`gain_measurement.oneOf`） |
| T13 | 负例 | `scope=GLOBAL_STEP_DELTA` 配 `metric=VOXEL_EQUIVALENT` | 拒（`scope→metric` 允许表） |
| T14 | 负例 | `region_binding=UNMAPPED` 但 `region_ids=["r_1"]` | 拒（`maxItems: 0`） |
| T15 | 负例 | 同目录两条 `(episode_id, execution_id)` 相同（一 v3 一 v4） | 写入被拒 + 计数，不静默覆盖（S4） |
| T16 | 不变量 | 读一个 v3 目录后比对 sha256 + mtime | 逐字节不变（只读原则 1） |
| T17 | 不变量 | v3 文件末尾截断半行 | `malformed=1`，不抛异常，其余行仍解析 |
| T18 | 不变量 | 只有 `meta` 无 `jsonl`（或反之） | 报 `PARTIAL_WRITE`，不把 `CLOSED` 当默认 |

补充回归面：现有 30 个 v3 测试（`tests/test_m4_3_2_d1_experience_ledger.py`）+ 2 个 loop 集成测试（`tests/test_m4_3_2_d1_loop_integration.py:271/:284`）在 D2 之后必须**全绿**——它们是「v3 未被改动」的证据，而不是可选回归。

---

## 7. 真实 ledger 的 v4 重投影

### 7.1 v3 实测值（逐键读出，非推测）

`runs/m3_2_2/d1_smokeB2_ledger/experience_ledger.jsonl`，3 行；对应 episode `d1_smokeB2_on_20261122_213442`，meta `entry_count=3 / CLOSED / CLOSED / malformed 0 / recorder StepRecorderV2 / elapsed finalized 2026-11-22T13:37:12Z`。

三条共同点（**这是 v3 的系统性缺失，不是个别现象**）：`execution.observation_valid = null`、`execution.executed_candidate_id` 字段缺失、`target.target_region_ids = []`、`target_region_binding = UNMAPPED`、`comparison.status = DEFERRED`、`comparison.prediction_error = null`、`comparison` 里连 `error_definition` 键都没有、`identity.plan_id = null`。

### 7.2 逐条差异（v3 → v4）

| 字段 | step0 | step1 | step2 | v4 变化 |
|---|---|---|---|---|
| `prediction.gain` | 399（int，note 记 399.0→399） | 250 | 166 | 保留数值，`metric=SURFACE_VOXELS`（否定 VOXEL_EQUIVALENT） |
| `prediction.total_gain` | 443.9 | 268.85 | 187.6 | 降级为 `metric_params.free_unknown_weight=0.05` + 反算 free 分量；不再冒充可比值 |
| `actual.gain` | 270 | 79 | 627 | 直搬，`metric=SURFACE_VOXELS` |
| `comparison.status` | DEFERRED | DEFERRED | DEFERRED | **UNCOMPARABLE_SCOPE**（预测=候选视锥，实测=全图 delta） |
| `comparison.error` | null | null | null | null（不可比，不是"没算"） |
| `basis_observation_id` | （缺） | （缺） | （缺） | `…_s0000_f000000` / `…_s0001_f000001` / `…_s0002_f000002` |
| `result_observation_id` | （缺） | （缺） | （缺） | `…_s0001_f000001` / `…_s0002_f000002` / **`null`**（final-frame hole） |
| `geometry_hash` | （缺） | （缺） | （缺） | `3abba24baebe426c` / `920bce5b861ce944` / `308b9fb33be52112` |
| `executed_candidate_id` | （缺） | （缺） | （缺） | 补 `gc_pool_m2b1_section_x+0.00_s-1` 等（本 run 无替换，与 selected 相同） |
| `pool_version` | 1（双写） | 2 | 3 | 单值 |
| `canonical_patch_ids` | `["p_13_10_6"]` | `["p_10_10_6"]` | `["p_13_9_6","p_16_9_6","p_14_9_6","p_12_9_6"]` → 排序为 `["p_12_9_6","p_13_9_6","p_14_9_6","p_16_9_6"]` | 排序去重 |
| `region_ids` / `binding` | `[]`/UNMAPPED | `[]`/UNMAPPED | `[]`/UNMAPPED | 不变；**本 run 无法证明 region 绑定是否开启**（trace 0 命中，快照未落盘） |
| `observation_fresh` | （缺） | （缺） | （缺） | 三条 `true`（loop json 实测 fresh=True） |
| `recorder` | SESSION_JSON | 同 | 同 | `SCAN_LOOP_V2`（实际写入者就是 loop） |

**净变化**：每条 +5 个字段（basis/result obs、geometry_hash、executed_candidate_id、observation_fresh）、+1 个枚举取值修正（metric）、+1 个状态语义修正（DEFERRED → UNCOMPARABLE_SCOPE）、-1 个冗余双写（pool_version）、-1 个误导性字段（total_gain 降级）。**没有任何一条变成 COMPARABLE**——因为生产侧的预测口径确实不是全图 delta，这是真实结论不是 v4 的缺陷（见 §8 R2）。

### 7.3 草案实跑校验结果

用 `jsonschema`（Draft 2020-12）对 §5.5 的 schema 跑：

- 正例 3/3：上述 3 条重投影行（含末条 `result_observation_id=null`、`region_ids=[]`）全部通过。
- 负例 11/11 全部按预期被拒：v3 字段入 v4（`identity` 多余属性）、`versions` 多余属性、非 COMPARABLE 带 error、COMPARABLE 缺 error、COMPARABLE 但 actual 不可用、缺 `execution_id`、`exe-0001` 不匹配、`region_ids` 非空却 UNMAPPED、`scope/metric` 不匹配、`availability=AVAILABLE` 但 gain null。
- 边界正例 2/2：全 `GLOBAL_STEP_DELTA` 两侧 + COMPARABLE 且 error=-129.0 通过；`actual` UNAVAILABLE（三键全 null）+ `fusion_status=NOT_ATTEMPTED` + `comparison=UNAVAILABLE` 通过。

即：草案的**排他性**（同一行只可能落进一种 comparison 分支）与**耦合性**（availability/gain、binding/region_ids、scope/metric）都是实测过的，不是纸面设计。

上面这一轮用的是**本笔记 §5.5 那段 JSON 本身**（从文件里抽出来喂给 `jsonschema`），不是另写一份副本。另外把真实 v3 行直接喂给 v4 schema，被 `additionalProperties` 拒（多出 `identity`/`versions`/`target`/`execution`/`provenance` 五个键）——这是负例 T5 用真实数据的版本。

---

## 8. 风险与未决

| # | 风险 | 证据 | 处置 |
|---|---|---|---|
| R1 | v3/v4 双账本导致同一 episode 被两份聚合、数字打架 | §6.3 | writer 互斥 + `summary_mixed()` 分账；文档写明「同一 episode 只认一个版本」 |
| R2 | **v4 上线后 0 条 COMPARABLE**（本 run 3/3 都是 SCOPE 不可比） | §7.2 | D2 必须先决定：要么预测侧也产 `GLOBAL_STEP_DELTA`（代价大），要么接受长期 0 校准并明确写进报告；否则 v4 只是把「不可比」说得更清楚 |
| R3 | `^cand_` 正则与真实 `gc_*` id 冲突（v3 会 ValueError） | `experience_ledger.py:89`、`:560-566` | v4 去掉前缀正则，只做非空 + 无空白校验 |
| R4 | 崩溃重启重复记账，closure 仍报 CLOSED | L6、`:942-949` | v4 writer 自己做 `(episode_id, execution_id)` 去重（跨格式），重复即拒并计数 |
| R5 | region 绑定是「目标点 1 个 region」，不是覆盖面 | `scan_loop_v2.py:878`、`:844-884` | 语义写进 schema 描述；统计时不得当覆盖率用；patch 级绑定待 D2 裁定 |
| R6 | `free_unknown_weight` 声明值 0.5 与生效值 0.05 不一致 | `_scratch/m3_agent_b2a.yaml:107` vs §4.2 反算 | v4 记**生效**参数；D2 复核生成侧配置接线，否则同一配置在两处得不同 total |
| R7 | `result_observation_id` 末条恒 null 被误读成数据缺失 | final-frame hole | schema 允许 null + 文档写死；消费侧必须容忍 |
| R8 | v4 新模块也要进 SHA 清单；D2 若同时改 `scan_loop_v2.py`，D1 清单会失效 | `_scratch/d1/make_manifest.py:9` | D2 交付时同步更新清单或注明「清单只代表 D1 时刻」，二选一，不能都不做 |
| R9 | `prediction/actual` 收成值对象 vs D1.1 平铺命名 | §5.3 | 若 lead 要平铺，规则写两遍即可，语义不变；这是纯命名取舍，建议值对象 |
| R10 | `comparison.reason` 是自由文本，聚合时不可统计 | §5.7 | 用固定文案模板（SCOPE/WINDOW/UNAVAILABLE 各一条），只允许在末尾追加细节 |

---

## 9. D2 施工顺序（每步都可独立验证）

1. **落 schema 文件**（新，`document_version=DRAFT`）+ 3 条重投影 fixture（`synthetic=true`，放 `docs/examples/m4_3_2/`）→ 验证：§7.3 的正/负例全绿。
2. **新模块 `experience_ledger_v4.py`**：writer/reader/summary/closure，含 S1–S4 与跨格式去重 → 验证：§6.5 的 18 条。
3. **接线**：`LoopConfigV2` 加 `experience_ledger_v4_enabled=False`，loop 里加一条旁路；`_ledger_append`（:487-571）**逐字节不动** → 验证：既有 30+2 测试全绿 + v3 产物 sha 不变。
4. **迁移工具**：读 v3 目录 → 写 v4 到新目录 → 产出 `migration_report.json`（补了多少、哪些不可恢复）→ 验证：本 run 3 条一致，`unrecoverable_fields` 为空。
5. **对拍**：同一 episode 同时开 v3/v4，比 `summary` 的 `predicted_surface_sum` / `actual_surface_sum` → 验证：两个和相等（数字必须对得上，除 total_gain 降级外）。

---

## 附录 A · 证据索引

- 契约：`docs/schemas/m4_3_2/experience_ledger.schema.json:7,8-13,16,19,32-48,51-61,62-101,102-689,119-123,124,128-132,133-186,187-228,230-279,252-262,263-277,280-322,323-359,360-428,419-426,429-474,437-472,475-516,517-545,547-688`
- v3 实现：`agent_harness/experience_ledger.py:12-29,31-67,83-106,110-176,182-209,258-314,340-361,364-386,389-414,417-456,459-518,521-593,596-642,648-719,725-978,799-846,848-867,870-902,904-961,981-1047`
- 底层 IO：`agent_harness/recording/atomic.py:19,54-85,88-109,150-171,180-189`
- 生产者：`agent_harness/scan_loop_v2.py:54,114-123,132-206,445-485,487-571,599-630,818-910,1618-1642,2664-2697,2903-2928,2930-2976`
- 口径定义：`agent_harness/candidates.py:138,150-152,171,206-208,661,663-667`；`agent_harness/versioning/pool.py:33,36-41,92-116,119-147`；`agent_harness/evidence/patches.py:98-99`；`agent_harness/viewpoint_manager.py:59-94,139-148`；`agent_harness/recording/ids.py:43-119`；`agent_harness/vlm_live.py:422-441`；`agent_harness/world/snapshot.py:1254`
- 契约文档：`docs/M4_3_2_BATCH1_CONTRACT.md:242-267,305-320,324-344,348-357,361-386,389-409`
- 真实产物：`runs/m3_2_2/d1_smokeB2_ledger/experience_ledger.jsonl`（3 行）、`…/experience_ledger.meta.json`、`runs/m3_2_2/d1_smokeB2_on_20261122_213442/m3_2_2_loop.json`、`…/decisions/decision_000{0,1,2}_step00{0,1,2}.json`、`…/session_link_report.json`
- 既有测试：`tests/test_m4_3_2_d1_experience_ledger.py:164-531`、`tests/test_m4_3_2_d1_loop_integration.py:145-146,271-284`
- 相关前序审计：`docs/M4_3_2_audit/D1_B_observation_prediction.md`、`D1_C_feasibility_ledger.md`、`B1_2_B_ledger_identity.md`

## 附录 B · 与 D1.1 字段名的路径映射（若需平铺命名）

| D1.1 | 本设计路径 |
|---|---|
| `predicted_gain` / `actual_gain` | `prediction.gain` / `actual.gain` |
| `prediction_metric` / `actual_metric` | `prediction.metric` / `actual.metric` |
| `prediction_scope` / `actual_scope` | `prediction.scope` / `actual.scope` |
| `comparison_status` / `prediction_error_definition` / `prediction_error` | `comparison.status` / `comparison.error_definition` / `comparison.error` |
| `canonical_patch_ids` / `region_ids` | 同名平铺 |

（`pool_version` 为单值平铺；其余字段同名平铺。）
