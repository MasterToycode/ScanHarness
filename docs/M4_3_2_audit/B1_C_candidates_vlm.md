# B1-C 审计：Candidate 系统 + VLM 输入/输出 + Intent 编译（M4-3.2 Batch1，只读）

范围：`agent_harness/candidates.py`、`viewpoint_manager.py`、`viewpoint.py`、`world/snapshot.py`（候选序列化）、
`scan_loop_v2.py`（生成/EXPAND/决策流）、`vlm_live.py`、`decisions.py`、`global_planner/{contracts,compiler,policy,orchestrator}.py`、
`prompts/global_reconstruction_v1.md`、`scan_context_bridge.py`、`policies_v2.py`。
方法：源码逐行 + `runs/` 已落盘 JSON 只读复算。未改代码、未启动 Isaac、未发 API。
等级：`IMPLEMENTED` / `PARTIAL` / `NOT_IMPLEMENTED` / `INFERRED` / `UNKNOWN`。

**一句话结论**：候选侧"几何"已基本补齐（4×4 位姿 + `target_point_world` 实测非空），但**区域绑定恒空**（`target_region_ids` 0/48）；
VLM 侧 prompt 有 16 个顶层键、5 张 768 px 图、10 个只读工具，但 `multires`/`quality_evidence` 恒空、候选只发 ≤14 条且**不发朝向**；
intent→decision 编译链**两处硬断**：`STOP_BLOCKED` 编译产物必被 validator 拒（缺 recovery/failed_ids），`EXPAND` 的 `requested_view_directions` 对生成零作用。

---

## §1 Candidate 字段总表

三层：生成层 `GeneratedCandidate`（`candidates.py:195-261`）→ 视图层 `ViewCandidate`（`viewpoint_manager.py:58-130`）→ 快照层 `_candidate_view`（`world/snapshot.py:1192-1240`）→ prompt 层（`vlm_live.py:1425-1452`）。

| 字段 | 类型 | 单位/坐标系 | producer（行号） | 进 prompt | 现状（实测/静态） |
|---|---|---|---|---|---|
| `candidate_id` | str | — | `candidates.py:1068-1072`（几何种子）、`:996`（pool 种子） | ✅ | 跨轮可重复（无 episode/map_version 前缀） |
| `source` | str | 枚举 5 值 | `candidates.py:78-82` | ✅ | reliability_review/under_sampled_fill/direction_gap/frontier_expand/fallback_scan |
| `target_patch_ids` | tuple[str] | patch id | `candidates.py` seed | ✅ | 唯一稳定空间锚（实测每条 1 个 patch） |
| `target_frontier_ids` | tuple[str] | frontier bin id | 同上 | ✅ | 多数空（frontier 源才非空） |
| `target_region_ids` | tuple[str] | region id | `viewpoint_manager.py:363`（只查 `region_lookup`） | ✅（读到即 `[]`） | **恒空**：`scan_loop_v2.py:880-894`、`:1699-1737` 均不传 `region_ids`（实测 0/48 非空） |
| `target_point_world` | 3×float | 世界系 m（候选注视点） | `candidates.py:203`；快照 `snapshot.py:1202,1214` | ✅ | **非空**（实测 0/48 null） |
| `camera_pose_world_optical` | 4×4 | world←camera_optical（含旋转+平移） | `candidates.py:204` | ❌ | 有值（prompt 不发） |
| `base_pose_world` | 4×4 | world←base | `candidates.py:205` | ❌ | 有值 |
| `camera_position_m` | 3×float | 世界系 m（位姿平移） | 快照派生 `snapshot.py:1212` | ✅ | 有值 |
| `base_position_m` | 3×float | 世界系 m | 快照派生 `snapshot.py:1213` | ✅ | 有值 |
| `predicted_surface_gain` | int | 体素数 | `candidates.py:663-667` | ✅ | 有值 |
| `predicted_free_unknown_gain` | int | 体素数 | 同上（权重 0.05、上限 2×surface+100） | ✅ | 有值 |
| `predicted_total_gain` | float | 体素当量 | `candidates.py:758-764` | ✅ | 有值 |
| `expected_information_gain` | dict 3 键 | 体素 | `viewpoint_manager.py:108-112` | ❌（分项另发） | 快照有值 |
| `motion_cost` | float | m（路径+0.15×臂） | `candidates.py:716-717` | ✅ | 未检查时 null |
| `path_length_m` | float | m | 同上 | ❌ | 未检查时 null |
| `arm_cost_rad` | float | rad | `candidates.py:700` | ❌ | 同上 |
| `clearance_m` | float | m | `candidates.py:701` | ❌ | 同上 |
| `standoff_m` | float | m（0.45/0.60，expand 加 0.35/0.90） | `candidates.py:1036-1048` | ✅ | 有值 |
| `geometric_quality_prior` | float [0.05,1] | 无量纲（距离先验） | `candidates.py:757-764` | ✅ | 有值 |
| `quality_adjusted_gain` | float | 体素当量 | `candidates.py:259`（生成层算）/ `viewpoint_manager.py:405`（读不到→None） | ✅（prompt 重算） | **快照层恒 null**（实测 48/48），prompt 用 `total×prior` 重算（`vlm_live.py:1442-1448`） |
| `quality_priority` | float | 无量纲 | `candidates.py:746` | ❌ | 有值 |
| `feasible` | bool\|null | 三态 | `candidates.py:675-719` | ✅ | 实测 true35/false11/null2 |
| `feasibility_reason` | str | — | 同上 | ✅ | `ok`/`path_unreachable`/`not_checked_budget` |
| `collision_status` | str | 枚举 | `viewpoint_manager.py:366-371` | 仅快照 `motion_feasibility` | 有值 |
| `provenance` | str | — | `viewpoint_manager.py:403` | ❌ | evidence_geometry/pool |
| `predicted_visibility_m2` / `predicted_observation_quality` | null | — | `viewpoint_manager.py:77-78` | ❌ | **恒 None**（无验证模型） |
| `map_version` | int | 版本 | `_convert` | ❌ | 有值 |
| `metadata` | dict | — | provider | ❌ | 含 free_gain_raw / pool_family 等 |

**四元数**：全链路无四元数；唯一位姿表示是 4×4 齐次矩阵（`world←camera_optical`）。项目 wxyz 约定（`rgbd_recon/transforms.py`）不参与候选层。
**序列化保留**：patch/frontier/`target_point_world`/4×4 全保留；`target_region_ids` 保留字段但恒空；`quality_adjusted_gain` 保留字段但恒 null。

---

## §2 VLM prompt 结构

两条通路：`RealVLMPolicy`（`--policy deepseek`，`vlm_live.py:67-128` 字面量 system prompt）与
`GlobalReconstructionPolicy`（`--policy global_vlm`，`prompts/global_reconstruction_v1.md` 143 行）。
两路共用 `_context_text`（`vlm_live.py:1349-1475`）；全局通路再追加 3 键（`global_planner/policy.py:77-103`）。

### 2.1 顶层键（`_context_text`，`json.dumps(indent=2)`）

| 顶层键 | 行号 | 内容 | 现状 |
|---|---|---|---|
| `snapshot` | `1385-1393` | 4 版本 + `decision_step` + `remaining_budget` | `remaining_budget` 实测 null（取 `ctx`，非 `task_state`） |
| `target_map` | `1394-1407` | 9 计数（surface/done/free/frontier/est_coverage/res/points/regions/patches） | 有值；`est_coverage` 是发现面代理 |
| `evidence_aggregates` | `1371-1378,1408` | completeness/reliability/exploration 各 metric{value,unit,availability} | 有值，NA 用 availability 而非 0 |
| `worst_patches` | `1409` | ≤8（`max_patches_in_prompt`） | 截断 |
| `regions_observed` / `regions_unknown` | `1410-1411` | 各 ≤10 | 截断（实测 11 个 unknown 只剩 10） |
| `environment` | `1412-1423` | 占位/自由/未知体素 + 障碍数 + 工作区 bounds | 有值 |
| `robot` | `1424` → `_robot_prompt_block` `335-408` | base/arm/camera/execution/一致性 + `unavailable[]` | Batch 0.1 已修（真实数值，不填 0） |
| `candidates` | `1425-1452` | ≤14（`max_candidates_in_prompt`），仅 `feasible!=False`，按 -surface/-total/motion_cost 排序 | 见 §1；**不发 4×4、不发朝向** |
| `candidate_counts` | `1453-1457` | visible/feasible/total | `visible`=快照全量(≤48)，与模型只看 14 条不一致 |
| `history` | `1458-1464` | recent_decisions ≤6、failed ≤6、`recent_gains`、`last_step_gain`、`stop_denials` ≤3 | Batch 0.1 已修数值 |
| `evidence_refs_available` | `1380-1381,1465` | ≤60 个 evidence id（仅名字） | 只能按 patch/aggregate 工具取值 |
| `notes` | `1466-1473` | 6 条静态口径（free≠surface 等） | 纯文本，无约束力 |
| `multires`（仅全局） | `policy.py:87-90` | 未启用时 `{available:false,reason}` | **恒空** |
| `quality_evidence`（仅全局） | `policy.py:91-95` | observation_quality + reliability_memory + caution | 前两段在此配置下为空 dict |
| `output_contract`（仅全局） | `policy.py:96-102` | type/schema/必带 evidence_refs/必抄 snapshot_id/forbidden 4 项 | 见 §3-Q10 |

### 2.2 图片（`vlm_live.py:1280-1322`，`IMAGE_KINDS:59-65`）

| kind | 来源渲染 | 尺寸（实测 run_meta） | 说明 |
|---|---|---|---|
| `rgb` | `world/attachments.py:579` | 768×553 | 当前帧 RGB |
| `pointcloud_views` | `attachments.py:665` | 768×266 | XY/XZ/YZ 三视图 |
| `completeness_heatmap` | `attachments.py:763` | 768×334 | patch 质心按 completeness 着色 |
| `candidate_distribution` | `attachments.py:967` | 768×637 | 候选按 source 着色 |
| `frontier_distribution` | `attachments.py:773` | 768×256 | frontier bin 分布 |

张数：`RealVLMConfig.max_images=4`（`vlm_live.py:1024`）→ 只发前 4；`make_global_policy` 设 `max_images=5`（`policy.py:222`）→ 全局策略发 5 张。
长边统一降采样到 768 px（`:1316`），`data:image/png;base64` 内联（`policy.py:64-70` / `vlm_live.py:1336-1341`），并在 audit 目录落 `{kind}.png`（`:1320`）。

### 2.3 工具（`LiveWorldToolRegistry`，`vlm_live.py:472-1013`；schema `531-652`；派发 `658-696`）

| 工具 | 输入 | 返回 `data` 结构 |
|---|---|---|
| `get_map_summary` | 无 | `{map_version,env_version,target{9 计数+note},environment{5 计数}}`（`698-723`） |
| `get_patch_quality` | `limit`1-20、`patch_id` | `{found,count,patches[快照 patch 行]}`（`725-741`） |
| `get_frontiers` | `kind`∈surface/free_unknown/all、`limit`1-24 | frontier bin 列表 |
| `get_candidate_views` | `limit`1-40（**服务端 clamp 15**，`:767`）、`feasible_only` | 候选行（**无 4×4、无 `target_point_world`**） |
| `get_robot_state` | 无 | 机器人块（对象属性，值正确） |
| `get_region_evidence` | `limit`1-48 | 区域摘要 + 支撑计数 |
| `get_world_summary` | 无 | 目标/环境/多分辨率/执行/预算一站式 |
| `get_multires_summary` | 无 | coarse/fine 计数；未启用时为空态 |
| `get_scan_history` | `limit`1-24、`region_id` | 决策/失败/逐区域观测次数 |
| `get_local_surface` | `region_id`/`patch_id`、`limit`1-400 | 有界体素中心点（无 GT、无全量云） |

统一信封 `{"versions":{4 版本},"data":...}`（`:527-528`）；工具消息体 `body[:12000]` 截断（`:1539`）；
`registry.calls` 记录 `ToolCallRecord(name,arguments,ok,result,error,versions)`（`:181-197`），但 `as_dict()` **不含 `result`**（`:190-197`）→ run_meta 里工具返回体永久丢失。

---

## §3 逐题回答

### Q1 Candidate 的产生路径（IMPLEMENTED）
`GlobalCandidateProvider.generate`（`candidates.py:501+`）四条 + 一条兜底：
1. **evidence patches**（`_targets`，`candidates.py:840-929`）：输入 `ReconstructionEvidenceSnapshot.patches`（`completeness_score`/`reliability_score`/`status`/`support_observations`/`undone_fraction`），产出 `reliability_review` / `under_sampled_fill`；
2. **direction gaps**（`:890-916`）：输入 `evidence.unexplored_view_directions`（26 向 bin），source=`direction_gap`；
3. **surface frontiers**（`:918-928`）：输入 `evidence.frontiers`（surface），source=`frontier_expand`；
4. **legacy M2-B4 view pool**（`_legacy_pool_seeds`，`:946-1014`）：输入 M2-B4 候选池（`pool_share=0.55`），id `gc_pool_{view.candidate_id}`；
5. 兜底 `fallback_scan`（`:931-944`）：targets 为空时用 `target_map` 表面质心。
每个 target 再按 `azimuth×eye_height_delta(-0.08/0/0.10/0.22)×standoff(0.45/0.60)` 生成相机 eye，`look_at` 求朝向（`:1016-1093`），base 站位于 eye 反方向 `base_backoff_m=0.55` 并夹到工作区环 1.15-1.45 m（`:1054-1067`）。

### Q2 `candidate_id` 生成（PARTIAL：可复现，但不唯一、无 episode 前缀）
- 几何种子：`f"gc_{source[:3]}_{anchor}_{slot:02d}_{standoff*100:03d}_{delta:+.2f}"`（`candidates.py:1068-1072`；anchor=首个 patch_id / frontier_id / `"fb"`）；
- pool 种子：`f"gc_pool_{view.candidate_id}"`（`:996`）；
- 冲突后缀 `#2`/`#3`（`:720-726`）。
→ 同一 map 上重跑**可复现**；但**跨轮/跨 episode 同名**（无 episode、无 map_version、无 observation_id），下游只能靠 patch/frontier 交集消歧。Batch 0 已登记，Batch1 仍未修。

### Q3 Candidate 的实际字段（IMPLEMENTED，见 §1）
生 20 字段 + `as_dict` 派生 1 个；视图层 24 字段；快照层 23 键；prompt 层 17 键。
**完整相机位姿**：有——`camera_pose_world_optical` 是 4×4（旋转+平移，world←optical），`base_pose_world` 同；但**没有四元数**，也**没有**独立的 `camera_orientation`/`view_direction` 字段。

### Q4 几何字段逐项（IMPLEMENTED / 部分）
| 字段 | 语义 | 坐标系 | 谁填 | 实测 |
|---|---|---|---|---|
| `camera_position_m` | 相机位置 | 世界系 m | 快照 `snapshot.py:1212` 取 4×4 平移 | 有值（`[0.191,0.561,0.838]`） |
| `camera_pose_world` | **不存在该键**；只有 `camera_pose_world_optical` | world←optical | `candidates.py:204` | 有值，prompt 不发 |
| `target_point_world` | 相机注视的世界点（patch 质心/前沿中心） | 世界系 m | `candidates.py:1079`（几何目标）/`:1000`（pool 种子）；快照 `snapshot.py:1202,1214` | **非空**：show12 快照 48/48 有值（Batch 0 的"14/14 null"来自 M4-3.1 之前的录制，A2 快照候选行只有 14 键、无该字段） |
| `view_direction` / `view_directions` | **候选上不存在** | — | — | 仅 `DecisionActionSpec.requested_view_directions`（`decisions.py:150`）与 `expand` diagnostics（`viewpoint_manager.py:271,334`） |
| `target_region_ids` | 候选所属区域 | region id | `viewpoint_manager.py:363` | **恒空**（0/48），因为 loop 从不传 `region_ids` |

### Q5 绑定 Patch / Region / Frontier
| 绑定 | 字段 | 证据 | 序列化后保留 |
|---|---|---|---|
| Patch | `target_patch_ids` | 生成自 evidence patches；快照 `snapshot.py:1208`；prompt `vlm_live.py:1435`；compiler 复制 `compiler.py:249` | ✅ |
| Frontier | `target_frontier_ids` | frontier 源候选；快照 `snapshot.py:1209`；prompt `1436` | ✅ |
| Region | `target_region_ids` | 字段存在（`viewpoint_manager.py:67`、快照 `1215`），但**producer 永不填**（`scan_loop_v2.py:880-894`/`:1699-1737` 未传 `region_ids`） | 字段保留、值恒空 |

### Q6 feasibility 判定（IMPLEMENTED）
`check_candidate`（IK + 关节增量 ≤5.5 rad + 相机净空 + body_check）+ A* 路径（`path_unreachable` / `path_endpoint_far`）（`candidates.py:675-719`）。
三态：`True`=几何/IK/路径全过；`False`=真实拒绝并带 reason；`None`=**预算内未检查**，reason=`not_checked_budget`（`:670`），代码注释明确"never feasible"。
写者：`GlobalCandidateProvider`；预算：`fair_feasibility_budget`（每源 quota=`max(2,48/源数)`，`:636-654`）+ `quality_aware_ranking`（`:757-764`）+ 源轮转（`:812`）。
下游语义：validator 只拒 `feasible is False`（`decisions.py:581-589`）；compiler 同（`compiler.py:244-245`）；executor 对 `None` 放行给后端 `plan()` 判（`executor.py:469-472`）。

### Q7 EXPAND 后新候选如何进下一轮 Snapshot（IMPLEMENTED，但方向参数无效）
`scan_loop_v2.py:1190-1308`：`_expand`（`:1699-1737`）→ `GlobalViewpointManager.expand(...)`（`:253-343`）→ 返回 `ViewCandidateSet`（`:338-343`）→ `pool=expanded` → 重建 snapshot（`:1227-1244`，`SnapshotBuilder.build` 重跑、`candidate_limit=72` 截断）→ 第二轮 `policy.decide`（`:1260`）→ validator（`:1273`）。
`expand` 真实签名（`viewpoint_manager.py:253-273`，全 keyword-only）：
`expand(*, base, evidence, target_map, env_map=None, chain=None, current_q=None, current_base=None, grid=None, base_from_arm=None, patch_index=None, observation_id=None, map_version=0, target_patch_ids=(), target_frontier_ids=(), target_region_ids=(), view_directions=(), region_ids=None) -> ViewCandidateSet`。
扩池手段：standoff 并 `{0.35,0.90}`、azimuth≥16、eye delta 并 `{-0.14,0.30}`、`max_candidates≥min(144)`、`max_feasibility_checks≥72`（`:276-285`）；合并后按 `overlap(patches/frontiers/regions)` 排序、去重 id、截断 `expand_limit=144`（`:304-325`）。
**`view_directions` 只写 `diagnostics["requested_view_directions"]`（`:334`），对生成零作用**（`gen` 只吃 evidence，不吃方向）。

### Q8 VLM 实收输入（IMPLEMENTED，见 §2）
- prompt 顶层键：16 个（含全局通路 3 个附加键）；候选仅 ≤14 条、仅 `feasible!=False`、**不含 4×4 与朝向**；`target_region_ids` 恒 `[]`；`quality_adjusted_gain` 由 prompt 重算所以有值。
- 图片：5 类（全局策略）/4 类（RealVLMPolicy），长边 768 px，实测 `768×553 / 768×266 / 768×334 / 768×637 / 768×256`。
- 工具：10 个只读，统一 `{versions,data}` 信封，单条消息 12 000 字符截断，候选查询 clamp 15。
- 实测（`runs/m4_2/m431_GT_A2_20261119_191030/vlm/step_000/attempt_00/run_meta.json`）：3 轮、5 次工具调用、5 图、首轮 prompt 14 952 tokens、累计 58 582 tokens。

### Q9 VLM 输出 → `ScanDecisionV2`（IMPLEMENTED；两条通路）
| 环节 | RealVLMPolicy | GlobalReconstructionPolicy |
|---|---|---|
| 提取 JSON | `_extract_json` `vlm_live.py:1708-1720` | 同（继承） |
| 解析 | `_parse` `vlm_live.py:1722-1771` → `ScanDecisionV2.from_dict`（`decisions.py:190-283`） | `_parse` `policy.py:106-184` → `GlobalPlanningIntentV1.from_dict`（`contracts.py:382-398`）→ `compile_intent`（`compiler.py:193-326`） |
| 强制字段 | `schema_version`、`decision_id`（`id_space` 优先）、`agent_name`；`based_on` 三字段被真实 metadata **覆盖**（`:1751-1753`） | `intent_id`、`snapshot_id`、`agent_name` 被覆盖（`policy.py:143-147`）；`snapshot_id` 不符抛 `StaleSnapshotError`（`:159-162`） |
| 动作枚举 | `SELECT_VIEW / REVISIT_REGION / EXPAND_CANDIDATES / STOP_COMPLETE / STOP_BLOCKED`（`decisions.py:62-67`，与 `contracts.py:40 NEXT_ACTIONS` 完全一致） | 同 |
| 校验 | `DecisionValidator.validate`（`decisions.py:423-465`）十项：`format / snapshot_id / versions / candidate_exists / candidate_feasible / no_control_fields / evidence_refs / action_payload / stop_evidence / blocked_evidence`（`:442-451`） | 同（编译产物仍进同一 validator） |

必存在字段：`schema_version`、`decision_id`、`based_on{snapshot_id,map_version,evidence_version}`、`reconstruction_assessment` 四枚举、`action.kind`。
关键检查：`snapshot_id` 必须等于快照（`:484-498`）；`map_version` 过期→`stale_decision`（`:505-512`）；SELECT 候选必须在快照且未在 `failed_candidates`（`:531-550`）；`feasible=False` 拒（`:581-589`）；REVISIT 需至少一个非 False 候选靶向那些 patch（`:552-579`）；证据必须在 `evidence_index` 且 `valid/available` 非 False（`:602-625`）；EXPAND 禁带位姿且需 region/frontier/direction 之一 + reason（`:654-676`）；STOP 不许带候选/位姿（`:677-685`）；STOP_COMPLETE 要 completeness=sufficient + reliability∈{reliable,partially_reliable}+双族证据+`stop_recommendation`（`:687-740`）；STOP_BLOCKED 要 reason 且 `failed_candidate_ids|recovery_conditions`（`:742-771`）。
拒绝后 loop：换 `fallback_policy` 重试（`scan_loop_v2.py:1071-1102`），累计 `policy_errors`，达 `max_policy_errors=3` → `STOP_UNCERTAIN`（`:1125-1128`）；EXPAND 路径失败→第二轮决策 invalid 直接 `STOP_UNCERTAIN`（`:1297-1308`）；STOP_COMPLETE 被 StopGuard 拒→`fallback_on_denied_stop` 或继续（`:1332-1392`）。

### Q10 看起来有意义但无执行作用（IMPLEMENTED 判断，≥3 例）
| # | 字段/机制 | 位置 | 为什么无作用 |
|---|---|---|---|
| 1 | `output_contract.must_copy_snapshot_id` 的价值有限 | `policy.py:96-102`；`policy.py:143-147` | `intent_id`/`agent_name` 被覆盖；只有 `snapshot_id` 真的强制（`:159-162`），其余是提示词 |
| 2 | `multires` 块 | `policy.py:87-90` | 未启用时恒 `{available:false}`，`get_multires_summary` 也返回同空态 |
| 3 | `quality_evidence.observation_quality/reliability_memory` | `policy.py:91-95` | 质量层默认关闭 → 两段空 dict，只剩 `caution` 一句 |
| 4 | `global_goal.priority` | `contracts.py:147-156` | 无消费者：compiler 只读 objective/target_regions/target_patches（`compiler.py:220-268`） |
| 5 | `expected_evidence` / `planning.information_needed` | `contracts.py:148,193` | 不编译、不校验、不落 decision，仅落 intent JSON |
| 6 | `assessment.uncertain_regions` | `contracts.py:236` | compiler 不读（`compiler.py:220-227` 只取 `target_regions()`） |
| 7 | `planning.strategy` 的 5 值 | `contracts.py:39,190-205`；`compiler.py:177-184` | 仅 `EXPLORE/EXPAND`→`exploration=active`、`STOP` 无关；其余值对动作无影响 |
| 8 | `requested_view_directions` | `decisions.py:150`；`viewpoint_manager.py:334` | 只进 diagnostics，生成器不读 → EXPAND 方向对候选零影响 |
| 9 | `candidate_counts.visible` | `vlm_live.py:1453-1457` | 报快照全量（≤48），模型实际只见 ≤14 条（`:1451`） |
| 10 | `notes` 6 条 | `vlm_live.py:1466-1473` | 静态口径文本，无字段约束 |
| 11 | `QueryBudget` / `tool_efficiency` / `cap_query_budget` | `orchestrator.py:19-122`；`__init__.py:18-30` | **未接线**：真实工具上限只有 `max_tool_rounds=3`（轮数，不是调用数） |
| 12 | `validate_intent_refs` | `contracts.py:401-437` | `compiler.py:24` 只 import 不调用（dead），引用校验实际由 compiler 过滤替代 |

**工具返回体是否保留**：`ToolCallRecord.as_dict()`（`vlm_live.py:190-197`）仍不含 `result` → run_meta/`last_audit`（`:1193,1218`）只有 name/arguments/ok/error/versions。Batch 0 的问题**仍在**；只有 `orchestrator.summarize_tool_usage` 在内存里算过 `result_bytes`（`orchestrator.py:52-60`）并写进 `last_audit["tool_usage"]`，正文不可复盘。

---

## §4 未解决问题

| # | 现象 | 证据 | 影响 | 建议（Batch2/3/4） |
|---|---|---|---|---|
| 1 | **`STOP_BLOCKED` 编译产物必被 validator 拒** | `compiler.py:275-283` 只填 `blocked_reason`；`decisions.py:750-756` 要求 `failed_candidate_ids` 或 `recovery_conditions` | 模型一说"卡住"就 invalid → fallback → 最终 `STOP_UNCERTAIN`，blocked 语义丢失 | Batch2 契约：compiler 从 gap/评估派生 recovery_conditions，或 validator 放宽 |
| 2 | **`EXPAND` 的 `requested_view_directions` 不参与生成** | `viewpoint_manager.py:334`；`scan_loop_v2.py:1728` | 模型"往这个方向补"的意图落空，扩池仍是全局均匀 | Batch2：把方向用于候选筛选或标 DEFERRED |
| 3 | **`target_region_ids` 恒空** | `viewpoint_manager.py:363`；`scan_loop_v2.py:880-894`、`:1699-1737` | 无区域绑定的断链仍在（Batch 0 C§7.2 未修） | Batch2：loop 传 `region_ids`（`regions.py` 已有 patch→region 映射） |
| 4 | **候选几何无朝向** | prompt 只发 `camera_position_m`+`target_point_world`（`vlm_live.py:1438-1440`） | 模型只能靠点+patch 猜视线，选 view 的质量上限受限 | Batch3：至少给 `view_direction`（`normalize(target - camera)`） |
| 5 | `target_point_world` 旧录制全空，新代码已填 | `snapshot.py:1202,1214`；show12 快照 0/48 null；A2 快照候选行仅 14 键 | 历史会话不可用作"几何可见"证据；消融/重放需注意 | Batch2 实验统一用 ≥M4-3.1 快照 |
| 6 | **REVISIT 不是"重新生成视角"，只是复用现有候选** | `executor.py:452-468`：按 `target_patch_ids` 交集挑 `feasible=True` 的最大收益候选；无匹配→`no_feasible_candidate_for_target_patches` | "补证据"可能补到同方向同位置，跨视角残差改善不可保证 | Batch2 契约标明 REVISIT 语义；Batch4 再谈新视角生成 |
| 7 | REVISIT 目标 patch 可能被快照截断而拒 | `decisions.py:640-653`（unknown_patch）+ `patches_truncated`（实测 true） | 模型点名截断外 patch → invalid | Batch2：compiler 已过滤，但 intent 的 `gap_patches` 也可能越界 → 报告 dropped 并提示 |
| 8 | **控制字段子串误杀自然语言** | `contracts.py:342` 对整段 JSON 做子串扫描；实测 `runs/m4_2_live_vlm/step_001/attempt_00/intent_invalid.json`：`reasoning_summary="wheel speed 0.5"` → `intent carries control fields: ['wheel']` | 模型只要在理由里写 wheel/torque/trajectory 就整条意图被拒 | Batch2：只扫字段名（键），或在违约时降级为 warning |
| 9 | **工具返回体不落盘** | `vlm_live.py:190-197`、`:1193/:1218` | 无法复盘"模型查到了什么"，Experiment-B 的工具价值只能靠 bytes 计数 | Batch2：`as_dict(include_result=True)` 或单独 `tools/round_NN.json` |
| 10 | `QueryBudget` 未接线 | `orchestrator.py:19-29`；实际只有 `max_tool_rounds=3` | 一轮并发多个工具不受调用数/字节/时长约束 | Batch2：接线或删除，避免"已实现预算"的错觉 |
| 11 | prompt 的 `quality_adjusted_gain` 与快照字段不同源 | 快照恒 null（`viewpoint_manager.py:405`），prompt 重算（`vlm_live.py:1442-1448`） | 审计时同一 key 两处含义不同，容易误判 | Batch2：在 `_convert` 补算，快照与 prompt 同源 |
| 12 | `visible` 计数与实际可见量不一致 | `vlm_live.py:1453-1457` vs `:1451` | 模型可能以为有 48 个候选可选 | Batch2：改名为 `total_candidates` 或补 `shown` |

---

## §5 供契约使用的映射：`GlobalPlanningIntentV1` 四类意图 → `ScanDecisionV2`

| 意图类别 | 可映射动作 | 证据（行号） | 判定 |
|---|---|---|---|
| **选候选**（`next_action=SELECT_VIEW` + `planning.candidate_id`） | `SELECT_VIEW` | `compiler.py:237-253`：候选必须在快照且 `feasible is not False`，复制 patch/frontier，`target_region_ids=目标区域` | **IMPLEMENTED** |
| **扩池**（`next_action=EXPAND_CANDIDATES`，`strategy∈{EXPLORE,EXPAND}`） | `EXPAND_CANDIDATES` | `compiler.py:259-268`：`expand_reason` + patch→region 反查（`_regions_for_patches` `:97-127`）；validator `decisions.py:654-676` | **PARTIAL**：可生成 spec，但若 intent 未给 `target_regions` 且 patch 质心落不进任何 region bounds → `target_region_ids=[]`、无 frontier/direction → `expand_targets_missing` 被拒；`view_directions` 不参与生成（§4-2） |
| **补证据**（`next_action=REVISIT_REGION`，`strategy∈{REVISIT,CONFIRM}`） | `REVISIT_REGION` | `compiler.py:254-258`（target_patches+gap_patches 去重、≤8）；validator `decisions.py:552-579,635-653`；执行语义 `executor.py:452-468`、`scan_context_bridge.py:409-410`（→ legacy `VERIFY_REGION`） | **PARTIAL**：动作可编译，但"补证据"= 复用现有候选重拍，**不生成新视角**；`information_needed`/`expected_evidence` 无字段承接 → 这两项必须标 **DEFERRED** |
| **请求停止**（`STOP_COMPLETE` / `STOP_BLOCKED`） | `STOP_COMPLETE` / `STOP_BLOCKED` | `compiler.py:269-274` / `:275-283`；validator `decisions.py:687-740` / `:742-771`；StopGuard 二次否决 `scan_loop_v2.py:1310-1392` | `STOP_COMPLETE` **PARTIAL**（受 StopGuard + completeness≥0.75 判据约束，Batch 0 D 已证不可达 → 实际 **DEFERRED**）；`STOP_BLOCKED` **NOT_IMPLEMENTED**（编译产物缺 recovery 字段，必被拒，§4-1） |

**必须标 DEFERRED 的项**（给契约用）：
1. 视角方向约束（`requested_view_directions`）——动作字段存在但生成器不读（`viewpoint_manager.py:334`）。
2. "补证据"的期望证据清单（`expected_evidence` / `information_needed`）——无任何消费者（`contracts.py:148,193`）。
3. 以未检查可行性（`feasible=null`）候选为目标的精确选择意图——compiler/validator 只区分 `False`，`null` 放行给后端。
4. 相机位姿直给（`suggested_camera_pose_world_optical`）——intent 契约无此字段；compiler 的 SELECT 分支要求 `candidate_id`（`compiler.py:238-240`），pose-only 路径只在 legacy 桥接（`executor.py:469-472`）。
5. 区域级目标（`target_region_ids`）作为候选生成约束——intent 可带 `target_regions`，但候选侧 region 绑定恒空（§4-3），只能当"目标区域"元数据。

---

## 附：本次新增实证 / 对 Batch 0 结论的修订

1. `target_point_world` **不再是全 null**：`snapshot.py:1202,1214` 已填；最新 v2 录制 `runs/m3_2_2/scan_session/run_m4_2_3_show12_20261119_203823/.../snapshots/snap_011_map0008.json` 48/48 非空。Batch 0 的 "14/14 null" 来自 M4-2 时代录制（`run_m4_2_A2_thinking_high_20261118_181824` 的候选行只有 14 键，无该字段）。
2. `quality_adjusted_gain` 快照层仍恒 null（48/48），但 prompt 用 `total×prior` 重算（`vlm_live.py:1442-1448`）——所以模型看到的是有值的，审计要看两层。
3. `target_region_ids` 仍恒空（48/48），与 Batch 0 一致。
4. 新增发现：`STOP_BLOCKED` 编译必拒（§4-1）、控制字段子串误杀（§4-8，有真实 `intent_invalid.json` 实证）、REVISIT 执行语义是"复用候选"（§4-6）。
