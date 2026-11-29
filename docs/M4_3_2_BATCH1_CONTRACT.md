# M4-3.2 Batch 1 · 全局规划数据契约（Contract Freeze）

- **版本**：`m4-3.2.b1.2.contract.1`（v1.1 归档在 `docs/archive/m4_3_2_batch1_v1_1/`，v1 归档在 `docs/archive/m4_3_2_batch1_v1/`）
- **状态**：`FROZEN`
- **日期**：2026-11-21
- **范围**：只定义数据契约与语义，不实现任何算法；生产代码零修改。
- **依据**：`docs/M4_3_2_BATCH1_READ_ONLY_AUDIT.md` 与 `docs/M4_3_2_audit/B1_{A,B,C,D}_*.md` 的只读审计；所有"现有实现"结论均可回溯到 `文件:行号`。

> 本文件与四个 Schema 是本批唯一需要人工冻结的对象。冻结前不得写 Batch 2 代码。

## 修订记录（Batch 1 → Batch 1.1）

| # | 修订点 | v1 写法 | v1.1 写法 |
|---|---|---|---|
| 1 | 版本语义 | `evidence_version` 是 `map_version` 别名，未定义递增检测 | 拆成 7 个版本，明确 `INCREMENTAL_VOXEL_DIFF` / `INCREMENTAL_EVIDENCE_DIFF` / `CONTENT_HASH`；哈希只做检查点完整性 |
| 2 | 候选几何 | 5 字段已定义但 prompt 展示未冻结 | 5 字段全保留 + `prompt_rendering` 冻结为"位置/前向/目标点/观察方向 4 向量，4×4 仅 GA" |
| 3 | 引用闭包 | 只有"引用必须在 GA 中存在" | 新增 `reference_set` / `reference_closure`：候选与 frontier 绑定 snapshot + 池版本；截断不得破坏闭包；账本唯一追溯 |
| 4 | 其余五项 | 待确认 | Region 空数组+UNMAPPED、Profile 任务级配置但禁止未标定放宽、ref 统一 `ref_type+ref_id+episode_id`、region bbox episode-local、prediction_error 不进 GA —— 全部冻结 |
| 5 | 报告一致性 | `find_forbidden_keys` 原始命中非 0 | 契约键改名后原始命中 0；示例 13 正 + 16 反 |
| 6 | 示例命名 | `ga_invalid_candidate_ref.json` / `ga_invalid_region_ref.json` 实为 GPI 文档 | 改名 `gpi_invalid_*`（内容未变） |

---

## 1. 设计边界

1. **复用不重建**：契约描述的是 `WorldModel / SnapshotBuilder / BeliefMap / EvidenceBuilder / RealVLMPolicy / ScanDecisionV2 / DecisionValidator / DecisionExecutor / StopGuard / GlobalViewpointManager` 之间**如何交换数据**，不引入第二套世界模型、记忆或决策系统。
2. **零代码侵入**：本批只新增 `docs/**`（schema、示例、报告），不触碰 `agent_harness/**`、`m2b/**`、`rgbd_recon/**`、`scripts/**`、`tests/**`、`configs/**`、`*.cmd`。
3. **诚实标注**：现有系统不产生的字段一律 `NOT_IMPLEMENTED` / `UNAVAILABLE` / `UNMAPPED` / `DEFERRED`，不得用 0、空数组或 `[]` 冒充"没有"。
4. **在线无 GT**：契约中不出现 `ground_truth` / `gt_*` / `accuracy` / 真实重建误差；`calibrated` 一律 `false`。
5. **动作不扩展**：四种高层意图必须编译到现有五个动作（`SELECT_VIEW / EXPAND_CANDIDATES / REVISIT_REGION / STOP_COMPLETE / STOP_BLOCKED`）之一；无承载者标 `DEFERRED`。

## 2. 数据链（目标形态）

```text
WorldModel / Spatial Memory
   → GlobalAssessment (GA)            统一全局认知（本批冻结）
   → Global VLM Planner
   → GlobalPlanningIntent (GPI)       高层意图（本批冻结）
   → compiler → ScanDecisionV2        现有五动作（不改）
   → DecisionValidator → Executor → Motion/Fusion
   → ExperienceLedger (EL)            每步执行经验（本批冻结）
   → CompletionAssessor (CA)          独立完成判定（本批冻结）
   → 下一轮 GlobalAssessment
```

现有实现里这条链**已有 1→2 与 3→4 的部分连线**（`snapshot.py` 组装、`vlm_live.py` 渲染、`compiler.py` 编译、`executor.py` 执行），但没有 EL 落盘、没有独立 CA、没有 CA→下一轮 GA 的回灌。本批只冻结"接口长什么样"，把缺口标清楚。

---

## 3. 全局 ID 命名空间

**现状（审计实据）**：四类空间/决策 ID **都没有 episode 前缀**（`evidence/patches.py:95-100`、`regions.py:199-232`、`evidence/exploration.py:891`、`candidates.py:1069-1072`）。因此跨 Episode 直接比较 ID 是错的。

| ID | 生产者 | 作用域（`id_scope`） | 唯一性 | 跨 Episode 可比 | 生命周期 |
|---|---|---|---|---|---|
| `episode_id` | session/recording（`recording/ids.py:28-40`） | `EPISODE_LOCAL` | 全局唯一（含时间戳） | 是（作为前缀） | 一次 episode |
| `patch_id`（`p_ix_iy_iz`） | `evidence/patches.py:95-100` | `WORLD_GRID` | 世界网格内唯一 | **可比值**（同一物理格），但必须带 `grid{res_m,lo_m,dims}` 才能解码 | 随地图只增 |
| `region_id`（`fus_x*` / `gen_x*y*z*`） | `regions.py:199-232` | `STRUCTURE_NAME` | 结构名唯一 | **不可比**：bbox 来自本 episode 首帧（`belief.py:529-551`） | 初始化后冻结 |
| `frontier_id`（`sf_*` / `fu_*`） | `evidence/exploration.py:685,744` | `WORLD_GRID` | 世界网格内唯一 | 可比值 | 每轮重算 |
| `candidate_id`（`gc_*` / `cand_%03d`） | `candidates.py:1069-1072`、`exploration.py:891` | `PER_CALL` | 同轮唯一，跨轮可能重名 | **不可比** | 每步重铸 |
| `execution_id`（`exe_*`） | `recording/ids.py:91-100` | `EPISODE_LOCAL` | episode 内唯一 | 否 | 一次执行 |
| `decision_id` / `snapshot_id` / `observation_id` | 服务端铸造（`recording/ids.py:65-86`） | `EPISODE_LOCAL` | episode 内唯一 | 否 | 一步 |

**契约规则**

- **复合身份**：跨 Episode 引用一律写成"`episode_id` + 本地 id"；单文档内部只允许引用同 `episode_id` 的对象（跨对象校验强制）。
- **区域不可比**：`region_id` 必须与 `bounds_lo_m/hi_m` + `bounds_scope: EPISODE_LOCAL` 一起出现；只给 id 视为不完整。
- **lineage**：现有代码无 Region 拆分/合并（`regions.py` 全文无相关符号），契约固定 `region_lineage: "NONE"`（表示"明确不存在"，不是未知）。
- **候选 ID 歧义**：`candidates.py`（`gc_*`）与 `exploration.py`（`cand_%03d`）是两套命名空间；契约只允许引用"当前快照候选池"里的 id，`id_scope: PER_CALL`。

---

## 4. 版本语义（本批重点）

### 4.1 现状

| 版本 | 现有位置 | 真实语义 | 递增条件 | 证据 |
|---|---|---|---|---|
| `map_version` | `snapshot.metadata.map_version` | **被 belief 接受的观测计数** | 每 accept 一帧 +1，重复内容也 +1 | `belief.py:426-427` |
| `env_version` | 同上 | **Legacy Count Signature**：`(n_surface, n_done, n_free, n_frames)` 四计数器签名，不是接受帧计数，也不感知 `dirs`-only 变化 | 任一计数器变化时 +1（`dirs` 变化不涨） | `env_map.py:224-253` |
| `state_version` | 同上 | **调用计数** | 每次 `update_from_observation` 无条件 +1 | `world_state.py:119` |
| `evidence_version` | 同上 | **`map_version` 的别名** | 随 map_version | `world_state.py:143-147` |
| `map_content_version` | 无 | 不存在 | — | `NOT_IMPLEMENTED` |
| `candidate_pool_version` | 无 | 不存在（候选只带 `map_version`） | — | `NOT_IMPLEMENTED` |

### 4.2 冻结语义（目标）

**两条正交的版本轴**

- **地图内容轴**（`map_content_version` / `env_content_version`）：回答"几何/占据有没有变"。
- **证据状态轴**（`evidence_version`）：回答"关于这片表面的观测证据有没有变"（方向、次数、充分性、边界、采样）。
- **观测计数**（`observation_count` / 兼容名 `map_version`）：回答"接受了多少帧"，只是计数，不是内容版本。

三者可以不同步：同一内容重复融合 → 只有计数涨；质量闸拒帧但地图已写 → 内容版本必须涨、计数不涨；补拍同一目标不同方向 → 证据版本涨、内容可能不变。

| 名称 | 语义（`semantics`） | 递增检测（`detection`） | 递增条件 |
|---|---|---|---|
| `observation_count` | `ACCEPTED_OBSERVATION_COUNT` | `COUNTER` | 每 accept 一帧 +1（重复内容也 +1） |
| `map_version` | `ACCEPTED_OBSERVATION_COUNT` | `COUNTER` | **兼容名**，与 `observation_count` 同值；保留旧语义不改代码 |
| `map_content_version` | `CONTENT_VERSION` | `INCREMENTAL_VOXEL_DIFF` | 权威地图 `TargetEnvMap.target` 体素内容（occupancy / surface_mask / done_flag / free_mask）真实变化时 +1；相同内容重复融合不 +1；**质量闸拒绝但地图已写入也必须 +1** |
| `env_content_version` | `CONTENT_VERSION` | `INCREMENTAL_VOXEL_DIFF` | 环境图体素内容（`state`/`dirs`/`done`）真实变化时 +1；重复融合不 +1；`env_version` 的 dirs-only 盲区由它补齐 |
| `env_version` | `LEGACY_COUNT_SIGNATURE` | `COUNTER` | **兼容名，保留旧语义**：`(n_surface, n_done, n_free, n_frames)` 计数签名，不得重定义为 `ACCEPTED_OBSERVATION_COUNT`；不做内容比较 |
| `state_version` | `CALL_COUNT` | `COUNTER` | 每次 `update_from_observation` +1；**不得**当作缓存失效或时效判断的唯一依据 |
| `evidence_version` | `EVIDENCE_STATE_VERSION` | `INCREMENTAL_EVIDENCE_DIFF` | 逐 patch 证据状态（`observation_count_by_patch` / `observed_directions` / `completeness_score` / `boundary_fraction` / `sample_counts_by_patch`）变化时 +1；**不是** `map_content_version` 的别名，也不随每帧无条件 +1 |
| `candidate_pool_version` | `POOL_SIGNATURE_VERSION` | `CONTENT_HASH` | 候选集合签名（id 集合 + 位姿 + 预测增益）变化即 +1 |

**参与/排除字段（冻结）**

| 版本 | `included_fields` | `excluded_fields` |
|---|---|---|
| `map_content_version` / `env_content_version` | `state`（occupancy/surface/done 位）、`dirs`（观测方向位）、`done`（三者即 `VoxelMap` 真实数组，`voxel_map.py:133-140`） | 计数器 `n_surface`/`n_done`/`n_free`/`n_frames`（**真实存在但属计数**）；`last_seen_step`/`reliability_state`/`evidence_refs`（**`VoxelMap` 上无此字段**，不是"已排除"）；网格几何 `res/dims/lo`、`MapSpec`、目标图、`env_vNNNNNN.npz` 文件编号 |
| `env_version`（legacy） | 四个 env 计数器 `n_surface`/`n_done`/`n_free`/`n_frames` + 适配器恢复基线（`env_map.py:224-230`） | `state`/`done` 内容、`dirs`（完整数组）、网格几何、`MapSpec`、目标图、npz 编号 |
| `evidence_version` | `observation_count_by_patch`, `observed_directions`, `completeness_score`, `boundary_fraction`, `sample_counts_by_patch` | `occupancy`, `surface_mask`, `reliability_ewma`（reliability 未校准，不算证据状态） |

**机制分工（冻结）**

- **在线递增**：`INCREMENTAL_VOXEL_DIFF` —— 融合前后逐体素差分，只看参与字段；这是唯一的在线 `map_content_version` 递增机制。
- **内容哈希**：`CHECKPOINT_INTEGRITY_ONLY` —— `map_store` 的 `content_hash` 只用于检查点/整图完整性校验（重放、损坏检测），**不得**作为在线版本递增依据（全量 sha256 每帧成本不可接受，且会把时间戳类噪声算进版本）。
- **观测计数**：`ACCEPTED_OBSERVATIONS` —— 独立计数，不参与内容版本推导。

**缓存失效规则（Batch 2 实现，本批冻结）**

- Snapshot 段缓存键至少包含 `(map_content_version, env_content_version, candidate_pool_version, state_version)`；现状键为 `(map_version, env_version, candidate_signature)`（`snapshot.py:805`），漏 `state_version`、且 `map_version` 非内容版本。
- EvidenceBuilder 缓存键必须包含会改变几何的输入（`boundary_fraction`、`sample_counts_by_patch` 等已在 Batch 0.1 补入），**不得**再漏；`map_version` 不入键。
- 质量闸关闭时地图写入但版本不涨的双写问题（`isaac_sim.py:646-686` + belief 拒绝）由 Batch 5 统一兜底；本批只冻结"内容变必涨"。

**同一内容重复融合**：允许 `observation_count` 增长，不允许 `map_content_version` 增长。二者必须在 GA 中同时出现，便于识别"看了但没长"。

**实现状态（2026-11-21 全仓检索）**

- `map_content_version` / `env_content_version` / `candidate_pool_version` 在 `m2b/`、`agent_harness/`、`scripts/`、`tests/` 中 **0 命中** → 本批全部 `NOT_IMPLEMENTED`，Batch 2A 才落地。
- `env_version` 是**惰性物化的变更纪元号**：`refresh()` 时比较签名，变化才 +1（`env_map.py:249-253`）；`n_frames` 无条件 +1（`voxel_map.py:244`），所以"同内容重复融合 → 版本 +1"在生产路径成立。
- `dirs`-only 变化不涨 `env_version` 只在"直接改数组 + `_recount()`"路径可达（审计探针 P2：3→3）；生产 `update()` 路径因 `n_frames` 必然 +1 而"碰巧"可见——这是实现细节，不得写进契约语义。

---

## 5. Missing / Unknown 语义

统一六态（契约所有 `availability` 字段共用）：

| 值 | 含义 | 数据形态要求 |
|---|---|---|
| `AVAILABLE` | 真实产生且可用于决策 | 值必须非 null |
| `DEGRADED` | 可用但降级（如深度有效率低） | 值可非 null，需 `note` |
| `UNKNOWN` | 缺值/未测 | **值必须 null**，禁止填 0 |
| `UNAVAILABLE` | 当前系统不产生（如 `pose_uncertainty_m`） | 值必须 null，并列入 `unavailable_fields` |
| `STALE` | 过期（时间/步数超限） | 值可保留，但必须给 `stale_reasons` |
| `UNMAPPED` | 空间关系未建立（≠ 没有关系） | 关系字段用该常量；**不得**用空数组表示 |

**硬规则**

1. `0` 只表示"真实测得的零"，永不表示未知。
2. `null` 表示"没有值"；`availability` 说明原因。
3. 空数组表示"集合为空"（确实没有成员），`UNMAPPED` 表示"映射关系不存在"。二者不可互换：候选的 `target_region_ids` 恒空是因为关系未建立，语义以 `target_region_binding="UNMAPPED"` 为准。
4. 字段缺失必须显式列入 `unavailable_fields` / `unmapped_fields`，不得静默省略。
5. 截断必须伴随 `*_truncated: true`（当前 regions 截 12 无 flag，`target_layer.py:220-222`，Batch 2 修）。

## 6. 坐标系与单位

| 名称 | 轴/约定 | 用法 |
|---|---|---|
| `world` | Isaac 世界系：X 右、Y 前、Z 上；米 | 一切空间位置/向量 |
| `base` | 底盘系 | 仅机器人状态内部 |
| `camera_usd` | X 右、Y 上、−Z 前 | 仅 Isaac 层 |
| `camera_optical` | X 右、Y 下、+Z 前（OpenCV） | 反投影、候选位姿矩阵 |

**位姿表示**：全链路唯一形态是 4×4 齐次矩阵 `to_frame ← from_frame`；候选位姿固定 `world ← camera_optical`（`pose4.matrix_4x4`，`from_frame: camera_optical`，`to_frame: world`）。**候选链路没有四元数**，不要在契约里引入四元数；如未来需要，用 `EXISTING_TRANSFORMED` 明确换算。

**四个易混概念（契约强制区分）**

| 概念 | 字段 | 定义 | 现状 |
|---|---|---|---|
| 相机位置 | `geometry.camera_position_world_m` | 4×4 的平移部分 | 有值 |
| 相机完整位姿 | `geometry.camera_pose_world_from_optical` | 4×4（含旋转） | 有值（但**不进 prompt**） |
| 相机朝向 | `geometry.camera_forward_world` | 4×4 旋转第 3 列（optical +Z），单位向量 | `EXISTING_TRANSFORMED`（派生） |
| 观察目标点 | `geometry.target_point_world_m` | 候选注视点（世界系 m） | 有值，已修（Batch 0.1 前曾全 null） |
| 目标空间区域 | `target_region_binding` | 区域级目标 | `UNMAPPED`（恒空） |
| 观察方向 | `geometry.view_direction_world` | `normalize(target_point − camera_position)` | `EXISTING_TRANSFORMED` |

`view_direction_world` 与 `camera_forward_world` **不等价**：前者指向观察目标，后者是相机光轴；VLM 选择候选时报"为什么去那儿"必须用前者。

**VLM Prompt 展示格式（Batch 1.1 冻结）**

| 表达 | 字段 | 精度 | 说明 |
|---|---|---|---|
| 紧凑语义向量 | `camera_position_world_m` | 4 位小数（0.1 mm） | 相机在哪 |
| | `camera_forward_world` | 4 位小数 | 相机光轴朝哪（由 4×4 派生） |
| | `target_point_world_m` | 4 位小数 | 看向哪个点 |
| | `view_direction_world` | 4 位小数 | 观察方向（由前两者派生） |
| 规范位姿 | `camera_pose_world_from_optical.matrix_4x4` | 保留在 GA | **暂不进 prompt**（`prompt_rendering.matrix="GA_ONLY_UNTIL_POSE_TOOL"`），等只读位姿工具落地再开放 |

- 4 向量是 prompt 的默认形态；4×4 是规范来源，二者必须自洽（`R13` 校验：前向量 = 旋转第 3 列，观察方向 = normalize(target − position)）。
- 单位统一 m；prompt 中不得出现四元数（候选链路无四元数）。

**单位表**：位置 m、面积 m²、体积 m³、增益体素/体素当量、关节角 rad、角度 rad、覆盖率/比例 ratio（0–1）、步数 count。

---

## 7. 四个契约

### 7.1 GlobalAssessment（`docs/schemas/m4_3_2/global_assessment.schema.json`）

作用：一个 episode 某一时刻的**全局空间认知**，供任意策略（LocalGreedy / Mock / RealVLM）读取同一份事实。

段：`metadata` / `versions` / `version_policy` / `robot` / `spatial` / `observation_adequacy` / `geometric_consistency` / `candidate_pool` / `reference_set` / `provenance`。

不变量：

- `version_policy` 四项常量固定：在线递增=`INCREMENTAL_VOXEL_DIFF`、哈希=`CHECKPOINT_INTEGRITY_ONLY`、证据独立于地图内容=true、观测计数=`ACCEPTED_OBSERVATIONS`。
- `versions` 七项齐全且带 `semantics` / `detection`；`map_version.semantics="ACCEPTED_OBSERVATION_COUNT"`；`map_content_version` 在 Batch 2 之前 `value=null` + `availability=UNAVAILABLE`，但语义已冻结为 `CONTENT_VERSION`。
- `metadata.snapshot_id` 必填（可 null）；示例为合成值。**当前实现该 id 只含 step+map_version，EXPAND 二次 build 会撞名（Batch 2 修）。**
- `spatial.region_index` 覆盖全部 Region（48 个），`regions` 是 Top-K 详情；`regions_total` 给出全量数，`regions_truncated` 必须如实。
- `spatial.relationships.patch_to_region="UNMAPPED"`；若给派生值必须 `patch_to_region_derivation="AABB_FIRST_HIT_DERIVED"`，且不得写成已存储映射。
- `spatial.relationships.region_to_frontier="UNMAPPED"`、`region_lineage="NONE"`。
- `observation_adequacy.denominators.growth_behavior` 必须如实：`est_coverage` 分母随发现增长 → 跨轮不可直接比较。
- `geometric_consistency.reliability_calibrated=false`、`independent_geometric_validation.status="NOT_IMPLEMENTED"`：**覆盖率高 ≠ 几何精度高**。
- `candidate_pool.candidates[*].id_scope="PER_CALL"`；每条候选必须带 5 个几何字段（位置/位姿/朝向/目标点/观察方向），且互相自洽（R13）。
- `candidate_pool.prompt_rendering` 固定为 `vectors=POSITION_FORWARD_TARGET_VIEW_DIRECTION`、`matrix=GA_ONLY_UNTIL_POSE_TOOL`、`decimals=4`、`units=m`。
- `reference_set` 必填：候选 id、可解析的 patch/region/frontier id、`closure_status`、`truncated_but_closed`（见 §7.5）。

### 7.2 GlobalPlanningIntent（`docs/schemas/m4_3_2/global_planning_intent.schema.json`）

作用：VLM 的高层意图（选候选 / 扩池 / 补证据 / 请求停止），必须经 `compiler` 编译为现有五动作。

**映射表（Batch 1 冻结）**

| 意图 | payload 关键字段 | 编译动作 | 现状判定 |
|---|---|---|---|
| `SELECT_CANDIDATE` | `candidate_id` | `SELECT_VIEW` | `MAPPABLE`（候选需在快照且 `feasible≠false`） |
| `EXPAND_CANDIDATES` | `strategy` + `target_{region,frontier,patch}_ids` + `requested_view_directions` | `EXPAND_CANDIDATES` | `MAPPABLE` 但 `PARTIAL`：direction 不参与生成；region 缺省时可能 `expand_targets_missing` 被拒 |
| `REQUEST_EVIDENCE` | `evidence_gap` + `requested_tool` | `REVISIT_REGION` | `PARTIAL`：只是复用现有候选重拍，不生成新视角；`expected_evidence` 无消费者 → `DEFERRED` |
| `REQUEST_STOP` | `requested_status` + `reasons` | `STOP_COMPLETE` / `STOP_BLOCKED` | `STOP_COMPLETE`：`DEFERRED`（StopGuard+阈值不可达）；`STOP_BLOCKED`：`NOT_IMPLEMENTED`（编译产物缺 recovery 字段必被 Validator 拒） |

**规则**

- `compilation` 块只能由编译器填写；`compile_status="DEFERRED"` 时 `action_type=null`，不得伪造。
- `reference_closure` 必填（`snapshot_id` / `candidate_pool_version` / `candidate_ids` / `closure_status`）；`SELECT_CANDIDATE` 的候选必须落在 `candidate_ids` 内，否则编译期拒绝（§7.5）。
- 所有 `evidence_ref` 必填 `episode_id`；跨 episode 引用拒绝。
- 停止请求**不是**完成判定：`REQUEST_STOP(COMPLETE)` 必须转交 CompletionAssessor；VLM 无法绕过。
- `rationale` 不得包含控制字段（`velocity`/`joint`/`wheel` 等）；现有子串规则会整条拒绝（真实案例：`reasoning_summary` 含 "wheel" 被拒）。

### 7.3 ExperienceLedger（`docs/schemas/m4_3_2/experience_ledger.schema.json`）

作用：每次执行（成功/失败/被质量闸拒绝）一条可追溯记录。

计量与归因（Batch 1 冻结）：

| 量 | 口径 | 现有实现 |
|---|---|---|
| `prediction.total_gain` | 候选预测（体素当量） | `candidates.py:758-764` |
| `actual.new_surface_voxels` | 融合前后全图差值 | `scan_loop_v2.py:1759-1788`，单步 |
| `actual.gain_scope` | **固定 `GLOBAL_STEP_DELTA`** | 不可归因到单 patch/单候选 |
| `target.attribution_status` | 只有能归因到目标 patch 才是 `ATTRIBUTED` | 现状最多 `PARTIAL` |
| `comparison.prediction_error` | `actual_total − predicted_total`，同口径、单步 | 仅 policy 现算（`vlm_live.py:422-441`），**未校准**、不落盘 |
| `execution.executed_candidate_id` | 执行器**实际执行**的候选（可能被替换，与决策候选不同） | 失败表记实际执行候选（`scan_loop_v2.py:1450-1459`）；账本尚未落盘 |

规则：

1. 全局单步增益**不得**记成某个 patch 的收益；`ATTRIBUTED` 需 `target_patch_ids` 非空且有归因证据（Batch 2 才可能）。
2. `comparison.status="COMPARABLE"` 只在两侧 `AVAILABLE` 且口径一致时成立，否则 `NOT_COMPARABLE` + `prediction_error=null`。
3. `prediction_error` 仅供趋势/诊断，**不得**作为质量指标或完成证据（B0.1 实测偏乐观约 5×）。
4. 失败执行同样入账：`execution.status=FAILED`、`fusion_status=NOT_ATTEMPTED`、`actual.availability=UNAVAILABLE`。
5. `evidence_refs_availability` 必须如实：账本侧当前无 ref 生产者 → `NOT_IMPLEMENTED`。
6. **身份与追溯分离**：执行记录身份是 `(episode_id, execution_id)`，全局唯一、不得重复登记；候选追溯是 `(snapshot_id, candidate_pool_version, candidate_id)` 三元组。
7. 同一候选在同一池版本下可被**多次独立执行**，每次执行产生独立 entry（新的 `execution_id`）；失败、恢复、重试各自保留 entry，不得合并或覆盖。
8. `candidate_pool_version` 是单调递增的**版本值**；候选集合签名哈希只是变化检测手段，不得拿来当版本值。`ledger_ref_closure` 必须 `CLOSED`（§7.5）。
9. **决策候选与实际执行候选必须分开记录**：`identity.candidate_id` 永远是决策选中的候选；执行器替换候选时，`execution.executed_candidate_id` 必须记录实际执行的那个。失败表记的是实际执行候选，不是决策候选。

### 7.4 CompletionAssessment（`docs/schemas/m4_3_2/completion_assessment.schema.json`）

作用：独立于 VLM 的任务完成评估；与"机器人还能不能继续"严格分开。

四状态：`COMPLETE / INCOMPLETE / BLOCKED / UNCERTAIN`；`BLOCKED` 是工程/资源约束，`UNCERTAIN` 是证据不足。

**Completion Profile（任务级配置接口，本批只定义不实现）**

| 项 | 说明 | 现状 |
|---|---|---|
| `profile_id` | 任务配置 id；`UNCONFIGURED` 时禁止 COMPLETE | `NOT_IMPLEMENTED` |
| `budget_steps` | 扫描预算 | 现有 CLI `--max-steps` |
| `config_source` | `TASK_CONFIG` / `DEFAULT_HARDCODED`；任务级配置允许 | `NOT_IMPLEMENTED` |
| `threshold_relaxation` | 固定 `FORBIDDEN`：允许任务级配置阈值，但禁止为通过而放宽未标定阈值 | 硬编码 |
| `criteria[*]` | 每条：id / 家族 / 指标 / 方向 / 阈值 | 硬编码 8 项完成阈值（`stop_guard.py:132-139`）+ 2 项失败窗口参数（`:140-141`） |
| `thresholds_calibrated` | 该 Profile 的阈值是否来自可追溯标定；未标定必须 `false`，且此时禁止 COMPLETE | 现状 `false`（工程硬编码，从未标定） |
| `calibration` | 标定来源：`basis`+`method`+`reference`+`calibrated_at`；`basis=SYNTHETIC_EXAMPLE` 只证明格式，不是实验标定 | `NOT_IMPLEMENTED` |
| `status` | `UNCONFIGURED` / `CONFIGURED` / `CALIBRATED`；**COMPLETE 只允许 `CALIBRATED`** | 硬编码 |
| 家族 | COVERAGE / DIRECTION / FRONTIER / SENSOR_VALIDITY / GEOMETRIC_CONSISTENCY / BUDGET / EXECUTION | 现覆盖 7 项 |

**七条强制规则（Schema + 语义双重保证）**

1. 缺少必要证据不能 COMPLETE（`unknown_criteria` 非空即拒绝）。
2. 仅达到扫描预算不能 COMPLETE（`reason_codes` 含 `BUDGET_EXHAUSTED` 或 `stop_guard_status=BUDGET_EXHAUSTED` 时拒绝 COMPLETE）。
3. 运动失败不能 COMPLETE（`EXECUTION_FAILURES` 同理）。
4. 候选池为空不代表 COMPLETE。
5. VLM 的停止请求不代表 COMPLETE（`rules_compliance.vlm_stop_request_not_completion=true`）。
6. `reliability_score` 未校准（ρ=−0.18）不得描述为几何准确率；契约禁止任何 accuracy 字段。
7. COMPLETE 必须由独立评估给出（`provenance.assessor="RULE_BASED_V0"`，且 `allowed=true`）。
8. **标定门**：COMPLETE 要求 `completion_profile.status=CALIBRATED`、`thresholds_calibrated=true`、`calibration.basis` 不为 `NONE`、所有 required criteria `calibrated=true`；未标定时只能输出 `UNCERTAIN`（证据不足）或 `INCOMPLETE`，不得宣称质量验收完成。
9. 阈值放宽与标定是两件事：允许任务级配置（`config_source=TASK_CONFIG`），但 `threshold_relaxation=FORBIDDEN`，未标定阈值不得为通过而放宽；标定缺失时原因码用 `THRESHOLDS_UNCALIBRATED` / `CALIBRATION_MISSING` / `CRITERION_UNCALIBRATED`。

**与 StopGuard 分工（本批不改 StopGuard）**：StopGuard 继续做"能否继续执行"的门（6 状态，仅 OPERATIONALLY_COMPLETE 放行）；CompletionAssessor 回答"任务是否完成"。CA 借用 StopGuard 指标，但输出自己的 `status/allowed/reason_codes`；工程终止必须带 `BLOCKED` 或 `INCOMPLETE`，不得映射成 `COMPLETE`。

---

### 7.5 引用闭包与唯一追溯（Batch 1.1 新增）

**问题**：`patch_id` / `region_id` / `frontier_id` 都没有 episode 前缀（`patches.py:95-100`、`regions.py:199-232`），`candidate_id` 每步重铸、跨轮可重名（`candidates.py:1069-1072`）。只给一个 id，既不能证明它属于本 episode，也不能定位到当时那一版候选池。

**冻结规则**

1. **候选与池版本绑定**：`candidate_id` 必须与 `candidate_pool_version` 一起出现才构成可追溯身份。GA 的 `reference_set` 与 GPI 的 `reference_closure` 都必须给出 `(snapshot_id, candidate_pool_version, candidate_ids)` 三元组。
2. **引用必须在闭包内**：`SELECT_CANDIDATE` 的 `payload.candidate_id` 与所有 `ref_type=CANDIDATE` 的证据引用，必须在该文档的 `candidate_ids` 集合内；否则编译期直接拒绝（`R11`）。
3. **闭包状态必须诚实**：`closure_status=CLOSED` 表示所有被引用对象都能在本集合解析；只要有一条引用解析不了，就必须 `BROKEN` 并拒绝引用它的意图，不得"带病编译"。
4. **Top-K 截断不得破坏闭包**：`patches/regions/frontiers/candidates` 可截断，但所有被引用对象的 id 必须仍在 `resolvable_*` 集合里；发生截断时 `truncated_but_closed=true`（`R11` 双向检查：截断→必须 true；true→引用必须全部可解析）。
5. **Region 全量保留**：48 个 Region 不截断，以 `region_index` 紧凑摘要（id/status/coverage/frontier 数）给出；详细对象仍走 Top-K。这样"哪个区域还没看"永远可回答。
6. **账本唯一追溯**：ExperienceLedger 每条 entry 的 `identity` 必须同时有 `candidate_id` 与 `candidate_pool_version`（`R12`）；**唯一性约束在 `(episode_id, execution_id)` 上，不在候选上**——同一候选在同一池版本下可以被多次独立执行，每次一个新 entry。`(snapshot_id, candidate_pool_version, candidate_id)` 只用于追溯，`ledger_ref_closure` 必须为 `CLOSED`。
7. **episode 上下文**：所有 `evidence_ref` 增加必填 `episode_id`；跨 episode 引用会被 `R2` 拒绝。
8. **快照 id 唯一性**：一个 `snapshot_id` 只能标识一次 GA build。当前 EXPAND 会二次 build 并复用同一 snapshot id（`snapshot.py:634` 只含 step+map_version），Batch 2A 必须把池版本/构建序号纳入 id；在此之前，引用 `(snapshot_id, candidate_pool_version, candidate_id)` 时不得假定 snapshot id 唯一。

> 这条规则的实现代价很低（id + 一个整数 + 两个集合），但它把"VLM 引用了一个不存在的候选/补拍了一个别处的 patch"从"运行时静默失败"变成"编译期可判定拒绝"。

---

## 8. 跨对象语义校验（Schema 表达不了的）

由 `_scratch/m4_3_2_batch1_contract/validate_contracts.py` 执行，逐条配反例：

1. 引用的 `candidate_id/patch_id/frontier_id/region_id` 必须在同 episode 的 GA 中存在。
2. 跨对象 `episode_id` 必须一致。
3. 候选 region 绑定必须 `UNMAPPED` 且 `target_region_ids` 为空。
4. COMPLETE 时 criteria 全部 PASS、`required ⊆ passed`、`failed/unknown` 空、profile 已配置、`allowed=true`。
5. 工程终止状态不得与 COMPLETE 共存。
6. 失败类 reason codes 不得与 COMPLETE 共存。
7. 禁止 `accuracy` / `ground_truth` / `gt_` 键（复用 `find_forbidden_keys`）。
8. `availability` 非 AVAILABLE/DEGRADED 时数值必须 null。
9. `comparison` 三个状态的耦合规则（COMPARABLE ↔ prediction_error 非 null ↔ 两侧 AVAILABLE）。
10. 版本语义分离：`evidence_version` 不得退化为计数或别名；`map_content_version` 必须声明参与/排除字段（R10）。
11. 引用闭包：被引用对象可解析；截断→`truncated_but_closed`；`CLOSED` 声明为真；意图候选在闭包内（R11）。
12. 账本唯一追溯：`(candidate_id, candidate_pool_version)` 缺一不可、不重复；`ledger_ref_closure=CLOSED`（R12）。
13. 候选几何自洽：`camera_forward` = 旋转第 3 列；`view_direction` = normalize(target − position)；位置 = 平移列（R13）。
14. 完成标定门：COMPLETE → `profile.status=CALIBRATED` + `thresholds_calibrated=true` + 标定来源非 NONE + criteria 全 PASS 且已标定；未标定却 COMPLETE 一律拒绝（R14）。
15. 旧版本语义不得重定义：`env_version` 必须是 `LEGACY_COUNT_SIGNATURE` 且参与字段为四计数器；内容版本必须声明 `state/dirs/done` 参与、计数器排除（R10）。

声明：**JSON Schema 只保证结构与枚举；业务关系由上述校验器保证。**

---

## 9. 与现有系统的兼容边界

| 现有契约 | 本批动作 |
|---|---|
| `ScanDecisionV2` 五动作 | 只读引用；不新增、不改名 |
| `DecisionValidator` 十项检查 | 只读；意图必须过它 |
| `Snapshot` 11 段 | GA 是其"语义投影"，不是替代 |
| `StopGuard` 6 状态 | 只读；CA 借用指标 |
| `TargetEnvMap` | 权威地图不变；GA 只引用摘要 |
| `map_store` / `recording` | 只读；EL 未来落盘到它旁边 |

---

## 10. 人工审查结论（Batch 1.1 定稿）

v1 的 8 个待确认点在 Batch 1.1 已由人工审查给出结论：

| # | 议题 | 结论（已冻结） |
|---|---|---|
| 1 | `map_content_version` 计算位置 | **在线用逐体素差分**（`INCREMENTAL_VOXEL_DIFF`）；内容哈希只做检查点完整性；`evidence_version` 独立于地图内容，不得别名 |
| 2 | candidate 朝向是否进 prompt | 进：4 向量（位置/前向/目标点/观察方向），4 位小数；4×4 仅留 GA，等只读位姿工具 |
| 3 | `target_region_ids` 空数组 vs 省略 | 保留空数组 + `target_region_binding="UNMAPPED"`；下游不得把 `[]` 当"无关联" |
| 4 | region bbox 跨 episode | 只在当前 Episode 内有效（`bounds_scope=EPISODE_LOCAL`），不允许跨 episode 复用 |
| 5 | Completion Profile 能否放宽 | 允许任务级配置（`config_source=TASK_CONFIG`），但 `threshold_relaxation=FORBIDDEN`；未标定阈值不得为通过而放宽 |
| 6 | `evidence_refs` ref 语法 | 统一 `ref_type + ref_id + episode_id`，保留 episode 上下文（§7.5） |
| 7 | `prediction_error` 是否进 GA | 不进 GA；只留在 EL 的 `comparison` 且 `calibrated=false` |
| 8 | patch/region 截断上限 | Region 全量（48）以 `region_index` 保留；patch/frontier/candidate 走 Top-K + 引用闭包，具体数值 Batch 2 调 |

仍开放：Top-K 具体数值（patch 24 / frontier 24 / candidate 24）需要 Batch 2 用真实快照的体积-信息权衡定；不影响契约冻结。

**Batch 1.2 补充结论（v1.2 定稿）**

| 议题 | 结论 |
|---|---|
| `env_version` | 保留旧语义，显式标注 `LEGACY_COUNT_SIGNATURE`；四计数器签名，不是接受帧计数；`dirs`-only 变化由 `env_content_version` 覆盖 |
| 内容版本实现路线 | 在线逐体素差分（融合前后权威地图状态）；`map_store.content_hash` 只做检查点完整性/恢复，不参与版本递增；`map_version` 兼容语义不变 |
| 账本身份 | `(episode_id, execution_id)` 唯一；候选追溯 `(snapshot_id, candidate_pool_version, candidate_id)`；同一候选可多次执行；失败/恢复/重试各留 entry |
| 完成标定门 | COMPLETE 必须 `CALIBRATED` + 标定来源 + criteria 已标定；未标定只能 `UNCERTAIN`/`INCOMPLETE`；合成标定示例必须标 `synthetic` |

---

## 11. 交付物

| 文件 | 说明 | 状态 |
|---|---|---|
| `docs/M4_3_2_BATCH1_READ_ONLY_AUDIT.md` | 只读审计（4 路并行整合） | DRAFT_NOT_FROZEN |
| `docs/M4_3_2_BATCH1_CONTRACT.md` | 本文件：四大契约语义（v1.2，含标定可追溯性） | FROZEN |
| `docs/M4_3_2_BATCH1_COMPATIBILITY.md` | 逐字段兼容性 | FROZEN |
| `docs/M4_3_2_BATCH1_VALIDATION_REPORT.md` | 正反例 + 语义校验结果（v1.2，37 例 / R1–R14） | FROZEN |
| `docs/M4_3_2_BATCH1_FREEZE_CHECKLIST.md` | 冻结检查清单 | FROZEN |
| `docs/M4_3_2_BATCH1_SHA256_REPORT.md` | 生产代码/交付物 SHA256 对比 | FROZEN |
| `docs/schemas/m4_3_2/*.schema.json` | 4 个 Schema（Draft 2020-12，版本 `ga.3/gpi.3/el.3/ca.3`） | FROZEN |
| `docs/examples/m4_3_2/*.json` | 16 正例 + 21 反例（合成数据） | FROZEN |
| `docs/archive/m4_3_2_batch1_v1_1/` | v1.1 全部产物（4 schema + 29 示例 + 6 文档 + SCHEMA_HASHES） | 只读归档 |
| `docs/archive/m4_3_2_batch1_v1/` | v1 全部产物（4 schema + 24 示例 + 5 文档） | 只读归档 |
| `docs/M4_3_2_BATCH1_2_CHANGE_AUDIT.md` | Batch 1.2 变更审计（P0-1..P1-5 前后差异） | FROZEN |
| `docs/M4_3_2_BATCH1_2_SHA256_MANIFEST.txt` | Layer-1 冻结清单：**仅 47 个冻结对象**（4 Schema + 37 示例 + 6 文档）的 SHA256；不含自身、Attestation 或归档哈希 | 证据 |
| `docs/M4_3_2_BATCH1_FREEZE_ATTESTATION.md` | Layer-2 冻结见证：MANIFEST 的 SHA256 + 批准人/日期 + 9 步复核结果；不进入 47 集合 | 证据 |
| `docs/M4_3_2_BATCH1_2_1_ARCHIVE_INVENTORY.txt` | 两代只读归档逐文件清单（34 + 40 = 74 文件） | 证据 |
| `docs/M4_3_2_BATCH1_2_1_FREEZE_PROTOCOL_VALIDATION.md` | 冻结协议验证报告（P0-1..P0-4） | 证据 |
| `docs/M4_3_2_audit/B1_2_*.md` | Batch 1.2 三路只读审计笔记 | — |
| `_scratch/m4_3_2_batch1_contract/validate_contracts.py` | 校验器（R1–R14，不进生产） | — |
| `docs/M4_3_2_audit/B1_{A,B,C,D}_*.md` | 四份原始审计笔记 | — |
| `docs/M4_3_2_audit/B1_source_hashes_before.txt` | 源码 SHA256 基线（287 文件） | — |

冻结后状态改为 `FROZEN`（由人工批准，不由脚本改）。

---

## 12. 冻结记录（Freeze Record，待人工批准）

本文件是 47 个冻结对象之一，由 Layer-1 MANIFEST 计算哈希。为避免哈希循环，**本文件只记录标识符，不记录任何哈希**：

| 字段 | 当前值 | 冻结时填写 |
|---|---|---|
| `contract_version` | `m4-3.2.b1.2.contract.1` | 不变 |
| `document_version` | `FROZEN` | `FROZEN`（2026-11-21 执行） |
| `approver` | `USER（人工批准，会话消息 m01945）` | 已批准 |
| `approval_date` | `2026-11-21` | 已批准 |
| `freeze_manifest_id` | `m4-3.2-b1.2.1.freeze-manifest.1` | 不变（标识符，不是哈希） |
| `freeze_manifest_path` | `docs/M4_3_2_BATCH1_2_SHA256_MANIFEST.txt` | 不变 |
| `freeze_attestation_path` | `docs/M4_3_2_BATCH1_FREEZE_ATTESTATION.md` | 不变 |

规则：

1. `approver` / `approval_date` 在收到明确「批准冻结」后才填写；未批准前保持 `PENDING`。
2. `freeze_manifest_id` 是稳定标识符；**不得**把 MANIFEST 的 SHA256 写入本文件（MANIFEST 反过来哈希本文件，会形成循环）。MANIFEST 的哈希只出现在 Freeze Attestation。
3. 本文件的冻结哈希由 MANIFEST 记录；本文件不自我引用。
4. 若冻结后需改字段：先解冻（新 `manifest_id`），改完重新验证、重新批准、重新冻结，旧版本进 `docs/archive/`。

> 冻结已执行（2026-11-21）：47/47 正式文件 `FROZEN`；MANIFEST `m4-3.2-b1.2.1.freeze-manifest.1`；MANIFEST 的 SHA256 仅记录在 Freeze Attestation。
