# M4-3.2 Batch 1 只读审计整合报告

- **状态**：`DRAFT_NOT_FROZEN`
- **版本**：`m4-3.2.b1.audit.1`
- **日期**：2026-11-21
- **方法**：四路只读审计（A WorldModel/Snapshot、B 空间记忆、C Candidate/VLM、D 执行/完成）整合；整合时对关键结论做源码复核。**一切以当前磁盘源码为准**；历史文档只作背景，与源码冲突处显式标注。
- **范围**：`agent_harness/**`（`m2b/**`、`rgbd_recon/**` 为冻结区，只读引用）。未启动 Isaac、未发 API、未跑单测、未改任何 `.py`/`.yaml`/`.cmd`。
- **基线**：Batch 0.1 已合入（`docs/M4_3_2_BATCH01_IMPLEMENTATION.md:16`：1116 tests OK / 98.1 s；冻结区 62/62 哈希不变）。本轮未复跑。
- **等级**：`IMPLEMENTED` 链路闭合｜`PARTIAL` 有实现但缺字段/截断/只覆盖部分路径｜`NOT_IMPLEMENTED` 无实现或恒空｜`UNMAPPED` 空间关系未建立｜`DEFERRED` 有字段但无消费者/无执行作用｜`INFERRED` 由代码结构推断。
- **输入**：`docs/M4_3_2_audit/B1_{A_world_model,B_spatial_memory,C_candidates_vlm,D_exec_completion}.md`；参考 `docs/M4_3_2_INTERFACE_AUDIT.md`、`docs/M4_3_2_BATCH01_IMPLEMENTATION.md`、`docs/M4_3_2_BATCH1_CONTRACT.md`（`m4-3.2.b1.contract.1`，DRAFT）。
- **唯一写入**：本文件。

> **Batch 1.1 说明（2026-11-21）**：本审计只读事实未变，无需修订。Batch 1.1 的改动全部在契约/示例/校验层（版本语义拆分、候选几何与 prompt 格式、引用闭包、报告一致性）；审计中的"未实现/恒空/别名"结论与冻结后的 `NOT_IMPLEMENTED` 标注一一对应。契约版本现为 `m4-3.2.b1.1.contract.1`。

## §1 现有架构真实调用图

```text
Observation
  m2b/platform/isaac_sim.py::observation()                 scan_loop_v2.py:811,1551
  └─ ObservationBundle{sensor=SensorFrame, robot=RobotState}   m2b/platform/observation.py
      │
      ├─(1) harness.build_decision_evidence()              scan_loop_v2.py:865 → harness.py:513-563
      │        → ReconstructionEvidenceSnapshot(map_version = map_before)   harness.py:551
      │
      ├─(2) GlobalViewpointManager.generate()              scan_loop_v2.py:880-894
      │        → GlobalCandidatePool
      │        ╎ region_ids 未传 → target_region_ids 恒空   [UNMAPPED]
      │
      ├─(3) WorldModel.update_from_observation()           scan_loop_v2.py:908-914 → world_state.py:98-171
      │        ├ env.refresh()                             world_state.py:115-117 → env_map.py:232-253
      │        ├ build_target_layer()                      world_state.py:121-130 → target_layer.py:154-229
      │        ├ env.snapshot()                            world_state.py:131 → env_map.py:267-348
      │        ├ build_robot_sensor_state()                world_state.py:134-141 → robot_state.py:130-330
      │        ╎ execution=None                            scan_loop_v2.py:913 → execution_status/last_execution 恒空
      │        └ WorldState(四版本)                        world_state.py:156-171
      │
      ├─(4) SnapshotBuilder.build()                        scan_loop_v2.py:929-944 → snapshot.py:595-757
      │        ├ _map_segments(cache)                      snapshot.py:805 key=(map_version,env_version,candidate_sig)
      │        ├ _evidence_segments                        snapshot.py:642,863-1001
      │        ├ _candidate_segment(48)                    snapshot.py:1160-1240
      │        ├ find_forbidden_keys()                     snapshot.py:730-732（只扫快照 payload）
      │        └ _render_attachments()                     snapshot.py:734-742
      │
      ├─(5) policy.decide()                                scan_loop_v2.py:1076（主/兜底 chooser）/ :1260（global）
      ├─(6) DecisionValidator.validate()                   scan_loop_v2.py:1081/:1273 → decisions.py:423-465
      ├─(7) DecisionExecutor.execute()                     scan_loop_v2.py:1421-1431 → executor.py:363-374
      │        └ IsaacMotionBackend.execute()              motion_wiring.py:400-485
      │
      ├─(8) simulator.update() → BeliefMap.update          scan_loop_v2.py:1547；map_version+1 belief.py:426-427
      ├─(9) actual gain = after−before（clamp≥0）          scan_loop_v2.py:1543-1555
      │        └ _record_actual_gain()                     scan_loop_v2.py:1564-1570,1759-1788
      │        ╎ 候选/patch 级归因                         [NOT_IMPLEMENTED]
      │
      ├─(10) StopGuard.evaluate()                          scan_loop_v2.py:607,971 → stop_guard.py:240-370
      │        ╎ StopReport.summary/evidence 落盘          [NOT_IMPLEMENTED：0/33]
      │
      ├─(11) session 落盘（融合之前）                      scan_loop_v2.py:1466-1536（融合在 :1547）
      │        ╎ environment_map/                          [NOT_IMPLEMENTED：属性名错 :1510]
      │
      └─(12) RealVLMPolicy._context_text()                 vlm_live.py:1349-1475
               ╎ snapshot.notes / task_state / sensor_state 丢弃   [PARTIAL]
               ╎ tool 返回体                               [NOT_IMPLEMENTED：vlm_live.py:190-197]
```

**文档设计但代码不存在 / 未接线的边**：

| 边 | 现状证据 | 判定 |
|---|---|---|
| 第四层世界模型 | 只有 3 层快照 + 4 个版本计数（`world/types.py:135,195,270`；`world/world_state.py:156-171`） | `NOT_IMPLEMENTED`（“四层”不成立） |
| 九段快照 | 实际 11 个顶层段：metadata/task_state/robot_state/sensor_state/target_map/environment_map/reconstruction_evidence/candidate_views/agent_history/attachments/notes（`snapshot.py:712-756`；已核对录制快照键） | 文档口径修正 |
| patch→region 存储关系 | 无字段；唯一路径是 compiler AABB 反查 `compiler.py:97-127` | `UNMAPPED`（派生，非存储） |
| region→frontier 关系 | `FrontierSummary` 无 `region_id`（`world/types.py:89-96`） | `NOT_IMPLEMENTED` |
| 候选→region 绑定 | `ViewCandidate.target_region_ids` 只由 `_convert(region_lookup)` 填（`viewpoint_manager.py:363`），在线 `generate()` 不传 `region_ids`（`scan_loop_v2.py:880-894`） | `UNMAPPED`（实测 48/48 空） |
| execution→world 反馈 | loop 恒传 `execution=None`（`scan_loop_v2.py:913`） | `NOT_IMPLEMENTED` |
| environment map 落盘 | loop 读 `world_model.env_adapter`，而 `WorldModel` 只存 `self.env`（`scan_loop_v2.py:1510` vs `world_state.py:73`） | `NOT_IMPLEMENTED`（目录 0 文件） |
| `completion.py` 在线路径 | 只构造（`harness.py:99`），`evaluate()`（`completion.py:64`）全仓无调用 | 死码 |
| 候选级账本 / resume | 历史仅 12 条内存环（`scan_loop_v2.py:1162-1180`）；无 loader；`map_store.load_target` 仅测试调用 | `NOT_IMPLEMENTED` |

## §2 数据生产者/消费者矩阵

| 字段 | producer（文件:行） | consumer（文件:行） | 状态 | 缺陷 |
|---|---|---|---|---|
| `robot_state` 全段 | `world/robot_state.py:130-330`（由 `world_state.py:134-141` 调用） | `world/snapshot.py:715`；`vlm_live.py:335-408` | PARTIAL | `execution_status`/`last_execution` 恒空；速度/协方差恒 None（`robot_state.py:310-325`） |
| `observation_valid` | `m2b/platform/camera_pipeline.py:98` | `robot_state.py:320` → prompt | IMPLEMENTED | sensor 缺属性时 `bool(None)` 静默 False |
| `depth_valid_ratio` | `robot_state.py:268-274`（分子 `camera_pipeline.py:53-55`） | prompt robot 块 | IMPLEMENTED | 无时序戳 |
| `robot.commanded_camera_pose_world_optical` | `robot_state.py:279-281`（`commanded_pose=None`） | 快照 robot 段 | NOT_IMPLEMENTED | 恒 None → planned↔actual 不可审计 |
| `robot.execution_status` / `last_execution` | `robot_state.py:283-288`；loop 传 None `scan_loop_v2.py:913` | prompt robot 块 | NOT_IMPLEMENTED | 恒 `None`/`{}`，与已有增益不一致 |
| `robot.base_velocity/pose_uncertainty/joint_velocities` | `robot_state.py:310-325`（`UNAVAILABLE_FROM_SIM` `:71`） | prompt `unavailable[]` | NOT_IMPLEMENTED | 仿真未测，硬编码 None |
| candidate `camera_pose_world_optical` | `candidates.py:204,1077` | `snapshot.py:1200,1210`；`viewpoint_manager.py:379` | IMPLEMENTED | 4×4 有值但**不进 prompt** |
| candidate `target_point_world` | `candidates.py:1000,1079` | `snapshot.py:1202,1214`；`vlm_live.py:1440` | IMPLEMENTED | 最新录制 48/48 非空；旧 M4-2 录制无该键（14 键行） |
| candidate 朝向 / `view_direction` | 仅隐含在 4×4 旋转中 | 无独立字段；prompt 不发 | NOT_IMPLEMENTED | 模型只能靠位置+patch 猜视线 |
| `target_patch_ids` | `candidates.py` seed；`snapshot.py:1208` | prompt `:1435`；`compiler.py:249`；`executor.py:104` | IMPLEMENTED | 唯一稳定空间锚，实测每条 1 个 patch |
| `target_frontier_ids` | `candidates.py:1002,1081` | `snapshot.py:1209`；prompt `:1436` | PARTIAL | 多数为空，仅 frontier 源非空 |
| `target_region_ids` | 机制在 `viewpoint_manager.py:199-236,363`；在线无调用方 | `snapshot.py:1215`；prompt `:1449` | UNMAPPED | 恒空（本轮 48/48；历史 9144/9144） |
| `predicted_surface_gain` / `predicted_total_gain` | `candidates.py:663-667,758-764` | `snapshot.py:1216-1218`；prompt `:1429-1432`；history `:1173-1178` | IMPLEMENTED | free gain 权重 0.05、上限 `2×surface+100` |
| `quality_adjusted_gain` | `candidates.py:259`（仅 `as_dict`）；dataclass 无该字段（`:195-218`） | `viewpoint_manager.py:405`（getattr→None）；prompt 重算 `vlm_live.py:1442-1448` | PARTIAL | 快照层 48/48 null，同一 key prompt 有值 |
| `actual_new_surface_voxels` / `free` | `scan_loop_v2.py:1543-1555,1564-1570,1759-1788` | `snapshot.py:1344`；`loop.json.step_log`；prompt history | PARTIAL | 步级、整图、clamp≥0，不可归因 |
| `prediction_error` | `vlm_live.py:422-441` | 仅 prompt `last_step_gain` | PARTIAL | 不落盘、未校准；实测偏乐观约 5× |
| `map_version` | `belief.py:426-427`（每次 accept +1） | `snapshot.py:701`；target layer；缓存键 `:805` | PARTIAL | 接受帧计数，非内容版本；重复内容也 +1 |
| `env_version` | `env_map.py:232-253`（签名含 `n_frames`） | `snapshot.py:702`；缓存键 `:805` | PARTIAL | 混合计数；dirs-only 变化不涨 |
| `state_version` | `world_state.py:119`（无条件 +1） | `snapshot.py:703`；`robot_state.py:293`；freshness `vlm_live.py:390-407` | IMPLEMENTED（计数） | 纯调用计数；复用 world_state 会共享版本 |
| `evidence_version` | `world_state.py:143-147`；`snapshot.py:760-794` | `snapshot.py:704`；evidence index | PARTIAL | 从不独立递增，是 `map_version` 别名 |
| `execution_id` | `recording/ids.py:91-100`（服务端铸） | `execution_results/*.json`；`motion/execution.json` | IMPLEMENTED | `plan_id` 每 backend 从 1 重排，跨 episode 不唯一 |
| `evidence_refs` | `decisions.py:602-622`；VLM evidence index | validator；compiler | NOT_IMPLEMENTED（账本侧） | executor/recording 层 0 命中 |
| `completeness/reliability/est_coverage` | `evidence/completeness.py:562-615`；`evidence/reliability.py:68-86`；`voxel_map.py:347-351` | `stop_guard.py:517-545`；prompt aggregates | PARTIAL | 全部未校准；est_coverage 分母随发现增长 |
| tool call 返回体 | `vlm_live.py:1200-1221`；`vlm_tools.py:51-67` | `decisions/attempt_NN/tools.json` | NOT_IMPLEMENTED | `ToolCallRecord.as_dict()` 不含 `result`（`:190-197`） |
| patch↔region 关系 | `viewpoint_manager.py:346-353`（需 `region_ids`）；`compiler.py:97-127`（AABB first-hit） | compiler EXPAND 分支 | UNMAPPED | 无存储字段；反查吃截断后的 24 patch/12+12 region |
| region↔frontier 关系 | 无 | 无 | NOT_IMPLEMENTED | 区域只有 `frontier_voxel_count`（`belief.py:692`） |
| frontier→patch_ids | `exploration.py:692`（surface 成员）；`:725-759`（free-unknown 邻近） | target layer 丢弃 `patch_ids`（`target_layer.py:134-151`） | PARTIAL | snapshot 层不能反查 patch |
| snapshot `notes` | `snapshot.py:632-756` | 无 VLM 消费者（`vlm_live.py:1466-1473` 固定 6 条） | NOT_IMPLEMENTED | `stale_evidence`/`cache_hit`/截断提示不进 prompt |
| quality/reliability 视图 | `harness.last_quality`（`harness.py:450`）；`_quality_payload` `scan_loop_v2.py:745-758` | `snapshot.py:1437-1469` | PARTIAL | 读的是上一步已融合帧，滞后一帧且无版本戳 |
| `environment_map` 落盘 | `session.py:408-420`（未被调用） | 无 | NOT_IMPLEMENTED | `scan_loop_v2.py:1510` 取错属性；5 个 session 的 `environment_map/` 均 0 文件 |
| `snapshot_id` / `snapshot_uid` | `snapshot.py:634,709` | 决策 `based_on`；session 链接 | PARTIAL | 只含 step+map_version；EXPAND 同一步第二次 build 撞名 |
| 终止码 vs 任务 outcome | `scan_loop_v2.py:37-44`；`stop_guard.py:164-172` | `loop.json.termination` | PARTIAL | 无独立 `outcome` 字段；工程终止与完成共用一套码 |
| `predicted_visibility` | 无生产者；`snapshot.py:1068-1116` 只读 metadata | prompt/evidence index | NOT_IMPLEMENTED | 恒 `available=false`（原因文案 `:1112`） |

## §3 三套空间划分与关系

### 3.1 对照表

| 划分 | 定义（判据） | 粒度/数量 | id 规则 | 唯一性 | 动态性 |
|---|---|---|---|---|---|
| Patch | 世界对齐规则网格：`floor((ijk+0.5)*res/0.15)`，成员=落在该 cell 的 SURFACE 体素；**非连通域**（`evidence/patches.py:15-24,244-252`） | 0.15 m 立方；无上限，上报截 256（`builder.py:114`） | `p_<ix>_<iy>_<iz>`（`patches.py:98-100`） | 同网格内唯一；跨 `map_version` 稳定 | 每次 accepted 观测只增成员；`ordinal()` 会平移（`:311-317`） |
| Region（fuselage） | X 向 6 等分带 × Y-Z 8 方位扇区，扇区边界 −22.5°+k·45°，与冻结 bbox 求交取 AABB（`regions.py:11-21,198-221`） | 6×8=**48**；相邻扇区 AABB 重叠（`:133-144`） | `fus_x{xi}_{label}`（`:214`） | 同 Episode 唯一；bbox 来自首帧 → **同名不同范围** | 首个有 surface 观测时 freeze 一次（`belief.py:423,529-551`） |
| Region（generic） | bbox 三轴分箱 `bins=clip(ceil(extent/0.15),1,8)`（`regions.py:245-254`） | `nx·ny·nz ≤ 512` | `gen_x{ix}_y{iy}_z{iz}`（`:261`） | 同上 | 同上 |
| Frontier（体素级） | `SURFACE & done==0`；`done` 需 ≥2 个夹角 >35° 方向（`voxel_map.py:181-205`） | 单个体素；无 id | 无 | 无 | 每帧融合后即时变化 |
| Frontier（surface bin） | 未完成 SURFACE 体素按世界原点 0.30 m bin 聚类（`exploration.py:664-707`） | 30 cm bin；上报 ≤64 | `sf_<ix>_<iy>_<iz>`（`:685`） | 世界 bin 网格内唯一 | 每次 evidence 构建重算；可增可消 |
| Frontier（free_unknown bin） | FREE 体素且 6 邻 ≥1 个 UNKNOWN（`exploration.py:277-301`） | 30 cm bin；上报 ≤64 | `fu_<ix>_<iy>_<iz>`（`:744`） | 同上 | 随 free 膨胀增长（不保证单调） |

三套网格互不嵌套：patch 原点 `map.lo`（Isaac 实际 `(-2.0,-1.5,-0.4)`，0.15/0.02=7.5 非整数）；frontier bin 原点 `(0,0,0)`（−2.0/0.3=−6.67）；region 用冻结 bbox 且扇区重叠（`regions.py:198-221`；`isaac_sim.py:215-217,566-573`）。

### 3.2 关系矩阵

| 关系 | 方向 | 状态 | 证据 | 契约写法 |
|---|---|---|---|---|
| Patch↔Region | patch→region | `UNMAPPED`（无存储）/ `PARTIAL`（运行时派生） | 无字段（`evidence/contracts.py:259-323`、`world/types.py:109-119`）；唯一 join 是 AABB first-hit（`compiler.py:97-127`） | 只能写 `UNMAPPED` + `AABB_FIRST_HIT_DERIVED` |
| Patch↔Region | region→patch | `NOT_IMPLEMENTED` | `generate(region_ids=...)` 存在（`viewpoint_manager.py:199-236`），在线两处调用均不传（`scan_loop_v2.py:880-894,1710-1730`）；`expand` 收到也不转发（`viewpoint_manager.py:272` vs `:286-299`） | 不得声称已绑定 |
| Region↔Frontier | 双向 | `NOT_IMPLEMENTED` | `FrontierBin`/`FrontierSummary` 均无 `region_id`（`contracts.py:325-344`；`types.py:89-96`）；无 join 代码 | `UNMAPPED`，不得用空数组冒充“无前沿” |
| Patch↔Frontier | frontier→patch | `PARTIAL` | surface：成员关系 `exploration.py:692`；free_unknown：Chebyshev ≤2 bin 邻近（`:725-759`） | 必须带 `provenance`（成员 vs 邻近） |
| Patch↔Frontier | patch→frontier | `NOT_IMPLEMENTED` | `PatchEvidence`/`PatchSummary` 无 frontier 字段（`contracts.py:259-323`；`types.py:109-119`） | `NOT_IMPLEMENTED` |
| Frontier→Patch（world 层） | frontier→patch | `PARTIAL/丢失` | `target_layer._frontier_bins` 只拷 id/kind/count/centroid/mean_undone_fraction，丢弃 `patch_ids`（`target_layer.py:134-151`） | snapshot 层 `NOT_IMPLEMENTED` |
| Region→前沿体素数 | region→count | `IMPLEMENTED`（仅计数） | `frontier_voxel_count = count - done_count`（`belief.py:692`） | 只能给数量，不能给 id 列表 |
| Region lineage | 跨 Episode | `NOT_IMPLEMENTED` | `regions.py` 全文无 split/merge/parent/children/lineage | 固定 `lineage="NONE"` |

### 3.3 ID 命名空间结论

`patch_id`（`p_*`）、`region_id`（`fus_x*` / `gen_x*y*z*`）、`frontier_id`（`sf_*`/`fu_*`）、`candidate_id`（`gc_*` / `cand_%03d`）**全部无 episode 前缀**。作用域：patch/frontier = `WORLD_GRID`（跨 Episode 同 id 指同一物理格/箱）；region = `STRUCTURE_NAME` 但 bbox episode-local（跨 Episode 同 id 通常指不同物理范围）；candidate = `PER_CALL`（跨轮/跨 Episode 同名不同物）。两套 candidate 命名空间（`candidates.py:1069-1072` vs `exploration.py:891`）互不引用。

## §4 逐域结论

### A. WorldModel / Snapshot（8 条）

1. `[IMPLEMENTED]` WorldModel 是“地图+适配器上的只读投影器”：不存地图，只存引用与 `_last`；`WorldState` 四版本来自 `belief/env/world_state/evidence`（`world_state.py:70-78,156-171`）。
2. `[IMPLEMENTED]` 快照 11 段；VLM 只读 13 个顶层键（RealVLMPolicy），全局策略再追加 `multires`/`quality_evidence`/`output_contract` 3 键（`vlm_live.py:1349-1475`；`global_planner/policy.py:87-102`）。
3. `[NOT_IMPLEMENTED]` **P-01**：`environment_map/` 永空且完全静默——loop 取 `env_adapter`，`WorldModel` 只存 `env`（`scan_loop_v2.py:1510` vs `world_state.py:73`）；`adapter is None` 时连 `environment_npz_skipped` 都不写。实测 5 个 session 的 `environment_map/` 均 0 文件。
4. `[PARTIAL]` **P-02**：`snapshot_id = snap_{steps:03d}_map{map_version:04d}`，`uid` 不含 `state_version`（`snapshot.py:634,709`）；EXPAND 后同一步第二次 build（`scan_loop_v2.py:1230-1244`）撞名。
5. `[NOT_IMPLEMENTED]` **P-08**：`execution_status`/`last_execution` 恒空（`robot_state.py:283-288`；loop `execution=None` `scan_loop_v2.py:913`）；`commanded_camera_pose` 恒 None（`robot_state.py:279-281`）；`sensor_refs` 未传（`:929-944`）→ `frame_age_steps` 恒 None（`snapshot.py:1291`）。
6. `[PARTIAL]` 版本语义：`map_version`=接受帧计数（`belief.py:426-427`）；`env_version`=四计数混合、含 `n_frames`（`env_map.py:224-253`）；`state_version`=无条件调用计数（`world_state.py:119`）；`evidence_version`=别名（`world_state.py:143-147`）。
7. `[PARTIAL]` 段缓存键 `(map_version, env_version, candidate_signature)`（`snapshot.py:805`），只缓存 target/environment/notes；跨步因 `n_frames` 必 miss，实际只服务同一步 EXPAND 第二次 build；`cache_hits/misses` 不落盘（`scan_loop_v2.py:1498-1508` 无该键）。
8. `[PARTIAL]` 静默与滞后：regions 各截 12 无 flag（`target_layer.py:220-222`），frontier bins 合并截 24 也无 flag（`:134-151`）；patches 有 `patches_truncated`（`:226`）。`observation_quality`/`reliability_memory` 来自上一步已融合帧（`scan_loop_v2.py:928`；`harness.py:450`），无版本戳；`environment_map.meta.status` 恒 `available`（`env_map.py:319`），空图也一样。

### B. 空间记忆（8 条）

1. `[IMPLEMENTED]` Patch 是 0.15 m **规则网格单元**，不是连通域；`area_estimate_m2 = voxel_count·res²` 是面积上偏估计（`patches.py:546-579`）。
2. `[IMPLEMENTED]` Region 网格在首个有 surface 的观测 freeze 一次，之后 bbox 不回写；fuselage 恒 48，generic ≤512（`belief.py:423,529-551`；`regions.py:42-48,198-254`）。
3. `[PARTIAL]` Frontier 至少三种同名概念：体素级（无 id）、surface bin、free_unknown bin；证据层每轮重建，无独立 store（`exploration.py:664-707`；`contracts.py:325-344`）。
4. `[UNMAPPED]` patch→region 无存储；runtime 唯一 join 是 compiler 的 AABB first-hit，且吃截断后的 24 patch / 12+12 region（`compiler.py:97-127`）——“patch 属于某 region”不是存储事实。
5. `[NOT_IMPLEMENTED]` region→patch 与 region→frontier 均未建立；`generate(region_ids)` 机制可用且被单测覆盖，但在线无调用方（`viewpoint_manager.py:199-236,272,286-299`）。
6. `[PARTIAL]` frontier→patch 只在 evidence 层；surface 是成员关系、free_unknown 是 ≤2 bin 邻近启发；world 层丢弃 `patch_ids`（`exploration.py:692,725-759`；`target_layer.py:134-151`）。
7. `[IMPLEMENTED]` ID 作用域结论见 §3.3；region bbox episode-local、扇区 AABB 重叠，first-hit 归属依赖列表顺序（`regions.py:133-144`；`compiler.py:118-126`，`INFERRED`）。
8. `[PARTIAL]` 只有单 patch 的 26 方向覆盖有固定分母；所有聚合比例/计数的分母（或绝对量）随“已发现表面/自由空间”增长，跨版本、跨 Episode 不可直接比（`completeness.py:310-318,562-585`；`voxel_map.py:347-351`；`exploration.py:568-575`）。

### C. Candidate / VLM（8 条）

1. `[IMPLEMENTED]` 候选五源：patches 证据、direction gaps、surface frontiers、legacy M4-B4 pool、fallback（`candidates.py:840-1014`）；id 同图可复现但无 episode/map_version 前缀（`:1069-1072`）。
2. `[IMPLEMENTED]` **`target_point_world` 已修**：生成端填 `candidates.py:1000,1079`，快照端填 `snapshot.py:1202,1214`；最新录制 10 份快照各 48/48 非空。Batch 0 的“14/14 null”来自旧 M4-2 录制（候选行只有 14 键，无该字段）。
3. `[DEFERRED]` 朝向不进 prompt：4×4 `camera_pose_world_optical` 在快照里有值，但 prompt 只发 `camera_position_m` + `target_point_world`（`vlm_live.py:1438-1440`）；无独立 `view_direction` 字段。
4. `[UNMAPPED]` `target_region_ids` 恒空：`generate()` 两个在线调用点都不传 `region_ids`（`scan_loop_v2.py:880-894,1710-1730`）；`expand` 收了 `region_ids` 也不转给 `generate`（`viewpoint_manager.py:272` vs `:286-299`）；本轮 48/48 空。
5. `[PARTIAL]` `quality_adjusted_gain` 两层含义：`GeneratedCandidate` dataclass 无该属性（`candidates.py:195-218`），视图层 `getattr` 得 None（`viewpoint_manager.py:405`）→ 快照 48/48 null；prompt 用 `total×prior` 重算（`vlm_live.py:1442-1448`）。
6. `[NOT_IMPLEMENTED]` **`STOP_BLOCKED` 编译必拒**：compiler 只填 `blocked_reason`（`compiler.py:275-283`）；validator 要求 `failed_candidate_ids` 或 `recovery_conditions`（`decisions.py:750-756`）→ 意图永远 invalid → fallback/`STOP_UNCERTAIN`。
7. `[PARTIAL]` 控制字段子串误杀：对整段 intent JSON 做子串扫描（`global_planner/contracts.py:342`），实测 `reasoning_summary="wheel speed 0.5"` → 整条意图以 `intent carries control fields: ['wheel']` 被拒。
8. `[DEFERRED]` 无效/丢失链：`requested_view_directions` 只进 diagnostics（`viewpoint_manager.py:334`），不参与生成；REVISIT 只是按 patch 交集复用现有 feasible 候选（`executor.py:452-468`）；工具返回体不落盘（`vlm_live.py:190-197`），`QueryBudget` 未接线（`orchestrator.py:19-122`）。

### D. 执行 / 经验 / 完成（8 条）

1. `[IMPLEMENTED]` 执行链诚实：失败必落盘；成功判定三闸（sim 状态 / 臂到点 / 位姿误差）；`ExecutionResult` 只有 `plan_id/status/reached_camera_pose_world_optical/position_error_m/detail`（`motion_backend.py:40,151-169`；`motion_wiring.py:404-415,451-485`）。
2. `[PARTIAL]` 经验只有“步级”：`new_surface = max(0, after−before)`，单位=5 cm 表面体素个数，作用域=整图累计，不能归因到候选/patch；recording 里只有字符串 note `new_surface_voxels=N`（`scan_loop_v2.py:533-534,1543-1555`）。
3. `[PARTIAL]` `attempt` 三义：chooser 槽位（`scan_loop_v2.py:1074`）、backend 重试号（`motion_wiring.py:347`）、recorder 目录号（`recording/ids.py:61`）；`plan_id` 每 backend 从 1 重排（`motion_wiring.py:317-318`）。
4. `[PARTIAL]` 历史仅 12 条内存环（`scan_loop_v2.py:1162-1180`），持久化只靠每步 snapshot 的 `agent_history`；无 loader、无 resume、成功候选不入账（只有 `failed_candidates`）。
5. `[NOT_IMPLEMENTED]` **`STOP_COMPLETE` 双闸不可达**：33 个 loop / `step_log` 339 步内 `allowed=true` **0 次**，`339/339` 步 action 全是 `SELECT_VIEW`；`termination.stop_status` 只有 CONTINUE 20 / STOP_BUDGET 13；7 阈值中 4 项差 ≥3×（`stop_guard.py:132-141,517-545`）。
6. `[PARTIAL]` 终止码语义被污染：`STOP_UNCERTAIN` 8/8 真实原因是“策略/校验器死锁”；唯一的 `STOP_NO_FEASIBLE_VIEW` 真实原因是“EXPAND 没能加候选”；`STOP_BLOCKED` 5/33 是 legacy 位姿匹配不到候选（`scan_loop_v2.py:1124-1145,1197-1215`；`run_m4_2_live_scan.py:416-434`）。
7. `[NOT_IMPLEMENTED]` `completion.py` 死码（`harness.py:99` 构造；`completion.py:64 evaluate` 无调用）；三套完成语义并存（StopGuard / completion.py / validator 自评）；缺 `completion_profile`、稳定 reason codes、per-criteria `evidence_refs`、`outcome` 与 `termination_code` 分离；`StopReport.summary/evidence` 落盘时被裁掉（0/33）。
8. `[PARTIAL]` `map_version` 与内容脱钩；同版本重复写抛 `FileExistsError` 被静默吞（`scan_loop_v2.py:548-554`）；`content_hash` 只记不比较（`map_store.py:625-629,681-689`）；`reconstruction.json.map_version_before` 恒 null（`scan_loop_v2.py:527`）；GT 键扫描只覆盖 snapshot/step.json，不覆盖 `m4_2_loop.json`/session（`snapshot.py:298-313,730-732`；`step_recorder.py:154,1241`）。

## §5 未解决问题清单（按优先级）

| 编号 | 问题 | 证据 | 影响 | 建议（不重写） |
|---|---|---|---|---|
| U-01 | 无 `map_content_version`；`map_version` 是接受帧计数 | `belief.py:426-427`；`snapshot.py:701` | B2 账本、B5 重放 | 先冻结“观测计数 vs 内容版本”双字段语义；内容哈希低频采样，不替换旧字段 |
| U-02 | 无候选/patch 级实际增益；成功候选不入账；账本仅内存 12 条 | `scan_loop_v2.py:1162-1180,1543-1555,1759-1788`；`step_recorder.py:733-869` | B2/B5 归因 | 先在 `execution_results/*.json` 加数字字段（`actual_*`、`target_patch_ids`、`attribution_status`），再谈学习 |
| U-03 | `snapshot_id` 同一步撞名；`environment_map` 从不落盘 | `snapshot.py:634,709`；`scan_loop_v2.py:1510`；session 目录 0 文件 | B2 账本/审计 | `snapshot_id` 加 attempt/state_version；取属性改 `getattr(world_model,"env",None)` 并显式写 skipped note |
| U-04 | 执行反馈恒空（`execution=None`、无 commanded pose、无 frame age） | `scan_loop_v2.py:913`；`robot_state.py:279-288`；`snapshot.py:1291` | B2/B4 | loop 传 `executor_outcome` 与 `decision` 的 commanded pose；或在契约标 `NOT_IMPLEMENTED` |
| U-05 | 候选→区域绑定恒空（缺一行调用） | `scan_loop_v2.py:880-894,1710-1730`；`viewpoint_manager.py:363` | B3 区域规划 | 由 evidence patches × observed_regions bounds 生成 `region_ids` 传入 `generate`；`expand` 同步转发 |
| U-06 | `STOP_COMPLETE` 不可达（4/7 阈值差 ≥3×，策略从不提案） | `stop_guard.py:132-141,517-545`；33 loop/339 步/0 allowed | B4 | 先离线构造满足阈值的历史快照跑通 `allowed=true`，再谈在线；阈值进 profile 前保持现状 |
| U-07 | `STOP_BLOCKED` 编译必拒 + 终止路径不对称（BLOCKED 一句话即终止，COMPLETE 双闸） | `compiler.py:275-283`；`decisions.py:750-756`；`scan_loop_v2.py:1394-1404` | B4 | compiler 从 gap/评估派生 `recovery_conditions`；BLOCKED 也记录 guard 状态 |
| U-08 | 终止码语义污染；5 个零信息 run 被记成 BLOCKED | 33 loop 解析；`scan_loop_v2.py:1124-1145,1197-1215` | B4/B5 | 拆码（`STOP_BRIDGE_MISMATCH` / `STOP_POLICY_DEADLOCK` / `STOP_EXPAND_EMPTY`），先不改枚举名 |
| U-09 | 三套完成语义并存；`completion.py` 死码；缺 completion_profile/criteria id/evidence refs/outcome | `harness.py:99`；`completion.py:64`；`stop_guard.py:548-582` | B4 | 冻结时只保留 StopGuard 一条；`completion.py` 标 `NOT_IMPLEMENTED` 或删除接线 |
| U-10 | 重复 map 版本静默复用；`content_hash` 不比较；`map_version_before` 恒 null | `scan_loop_v2.py:548-554,527`；`map_store.py:625-629,681-689` | B2 | 同版本先比 `content_hash`，不一致告警；loop 传真实 before |
| U-11 | environment 层恒 `available`；workspace bounds/footprint 恒 None；support 恒 False | `env_map.py:319,341-344`；`plugins.py:140` | B2/B3 | 用 `occupied+free==0 → degraded` 替代常量；产线传 bounds；support 标 `UNAVAILABLE` |
| U-12 | 快照 notes / 质量滞后 / 截断提示不进 prompt；regions 与 frontier 截断无 flag | `snapshot.py:756`；`vlm_live.py:1466-1473`；`target_layer.py:134-151,220-222` | B2/B4 | prompt 合并关键 notes；质量/可靠性带 `frame_step`；所有截断加 `*_truncated` |
| U-13 | 候选朝向不进 prompt（4×4 有值但只发位置+目标点） | `vlm_live.py:1438-1440`；`snapshot.py:1210` | B3 | 发 `camera_forward_world` 或 `view_direction_world`（从 4×4 派生），不要新增四元数 |
| U-14 | `EXPAND` 的 `requested_view_directions` 对生成零作用 | `viewpoint_manager.py:334`；`scan_loop_v2.py:1728` | B3 | 用于候选筛选/排序，或在契约标 `DEFERRED` |
| U-15 | 控制字段子串误杀自然语言 | `global_planner/contracts.py:342`；真实 `intent_invalid.json` | B2/B3 | 只扫字段名（键），或违约降级为 warning |
| U-16 | 工具返回体丢弃、无 evidence_refs 链接；QueryBudget 未接线 | `vlm_live.py:190-197,1200-1221`；`orchestrator.py:19-122` | B5 归因 | 记录加 `result_sha256` + `result_refs`（或压缩体）；预算要么接线要么删除 |
| U-17 | 四类空间/候选 ID 无 episode 前缀；region 无 lineage | `patches.py:98`；`regions.py:214,261`；`exploration.py:685,744`；`candidates.py:1069` | B2/B3 | 契约强制复合身份（`episode_id`+local id）与 `id_scope`；lineage 固定 `NONE` |
| U-18 | GT 键扫描覆盖缺口（`m4_2_loop.json`/session/`detail`；只拦键名） | `snapshot.py:298-313,730-732`；`step_recorder.py:154,1241` | B5 | 扩展扫描到 loop/session；补 `gtcoverage` 等无下划线变体 |
| U-19 | `predicted_visibility` 恒不可用；`per_voxel_confidence` 恒 None | `snapshot.py:1068-1116`；`target_layer.py:193-194` | B3/B4 | 契约显式标 `NOT_IMPLEMENTED`，不要当“已算但不适用” |

## §6 对 Batch 1 契约的输入

契约草案已存在：`docs/M4_3_2_BATCH1_CONTRACT.md`（`m4-3.2.b1.contract.1`，DRAFT_NOT_FROZEN）；四个 Schema 在 `docs/schemas/m4_3_2/{global_assessment,global_planning_intent,experience_ledger,completion_assessment}.schema.json`。本节只给“能否映射”的边界。

### 6.1 可直接映射进契约的现有字段

| 契约段 | 现有字段/路径 | 等级 |
|---|---|---|
| `versions` | `snapshot.metadata.{map,env,state,evidence}_version`（`snapshot.py:701-704`） | PARTIAL（语义见 U-01） |
| `metadata` | `snapshot_id/snapshot_uid/decision_step/episode_id/run_id`（`:705-709`） | PARTIAL（U-03） |
| `spatial.target` | surface/done/free/frontier/est_coverage/res/accumulated_points/region_count（`target_layer.py:213-220`） | IMPLEMENTED |
| `spatial.patches` | `target_map.patches[]` + `patch_count/patches_truncated`（`types.py:109-119`；`target_layer.py:225-226`） | IMPLEMENTED（须带 grid） |
| `spatial.regions` | region 摘要 + bounds + priority + `region_count`（`target_layer.py:40-71,220-222`） | PARTIAL（截 12，U-12） |
| `spatial.frontiers` | `frontier_bins[]`（`target_layer.py:134-151`） | PARTIAL（无 `patch_ids`/`region_id`） |
| `environment` | occupied/free/unknown/unknown_fraction/obstacle_count/bbox/target_clearance（`env_map.py:330-345`） | IMPLEMENTED（空图 None） |
| `robot` | `RobotSensorState` 全部可用字段 + `unavailable[]`（`robot_state.py:305-330`；`vlm_live.py:335-408`） | PARTIAL（U-04） |
| `observation_adequacy` | completeness/reliability/exploration 三族指标 + `availability`（`snapshot.py:665-678`） | PARTIAL（未校准） |
| `candidate_pool` | id/source/patch_ids/frontier_ids/target_point/position/gains/prior/feasible/reason/standoff（`snapshot.py:1205-1240`） | PARTIAL（region 空、朝向缺） |
| `experience`（步级） | predicted/actual 5 键 + `prediction_error`（`scan_loop_v2.py:1759-1788`；`vlm_live.py:422-441`） | PARTIAL（步级、不落盘） |
| `completion`（StopGuard 侧） | `status/allowed/reasons/blocking_conditions/metrics_used/unavailable_metrics`（`stop_guard.py:190-211,263-267,366`） | IMPLEMENTED（映射需固定） |

### 6.2 必须标 `NOT_IMPLEMENTED` / `UNMAPPED` / `DEFERRED`

| 字段 | 标记 | 证据 |
|---|---|---|
| `map_content_version` / `candidate_pool_version` | `NOT_IMPLEMENTED` | 无字段；`map_version` 非内容版本（`belief.py:426-427`） |
| `snapshot` 唯一身份 | `PARTIAL` → 修前视作不可用 | `snapshot.py:634,709` |
| `candidate.target_region_ids` / `target_region_binding` | `UNMAPPED` | 恒空（`viewpoint_manager.py:363`；`scan_loop_v2.py:880-894`） |
| `patch_to_region` / `region_to_frontier` | `UNMAPPED` | §3.2；`compiler.py:97-127` 只是派生 |
| `region_lineage` | `NONE`（明确不存在） | `regions.py` 无相关符号 |
| `frontier.patch_ids`（snapshot 层） | `NOT_IMPLEMENTED` | `target_layer.py:134-151` 丢弃 |
| `predicted_visibility` | `NOT_IMPLEMENTED` | `snapshot.py:1068-1116` |
| `per_voxel_confidence` | `NOT_IMPLEMENTED` | `target_layer.py:193-194` |
| `robot.*_velocity` / `pose_uncertainty_m` | `NOT_IMPLEMENTED` | `robot_state.py:310-325` |
| `robot.commanded_camera_pose` / `execution_status` / `last_execution` | `NOT_IMPLEMENTED` | `robot_state.py:279-288`；loop `:913` |
| `sensor_state.frame_age_steps` | `NOT_IMPLEMENTED` | `snapshot.py:1291` |
| `environment.workspace_bounds_*` / `robot_footprint_radius_m` / `support_objects_identified` | `NOT_IMPLEMENTED` | `env_map.py:319,341-344`；`plugins.py:140` |
| `per_candidate_actual_gain` / `per_patch_actual_gain` / `successful_candidates[]` | `NOT_IMPLEMENTED` | `scan_loop_v2.py:1162-1180` 只有 failed 名单 |
| `prediction_error`（账本可重放） | `PARTIAL` | `vlm_live.py:422-441` 只在 policy 侧现算 |
| `evidence_refs[]`（账本侧） | `NOT_IMPLEMENTED` | executor/recording 0 命中 |
| `tool_calls[].result` | `NOT_IMPLEMENTED` | `vlm_live.py:190-197` |
| `completion_profile` / `criteria[].id` / `completion.evidence_refs` / `outcome` | `NOT_IMPLEMENTED` | `stop_guard.py:132-141,548-582`；`completion.py` 死码 |
| `resume` / `replay` 游标 | `NOT_IMPLEMENTED` | `map_store.load_target` 仅测试调用 |
| `requested_view_directions` 对生成的作用 | `DEFERRED` | `viewpoint_manager.py:334` |
| `expected_evidence` / `planning.information_needed` | `DEFERRED` | `global_planner/contracts.py:148,193` 无消费者 |
| pose-only 意图 / 区域级生成约束 | `DEFERRED` | `compiler.py:238-240` 要求候选 id；region 绑定空 |
| REVISIT 生成新视角 | `DEFERRED` | `executor.py:452-468` 复用候选 |

### 6.3 契约必须带上的三条硬约束

1. **截断可见**：patches 有 flag；regions/frontier 目前无，契约层先要求 `regions_truncated`/`frontiers_truncated`，实现前写 `NOT_IMPLEMENTED`。
2. **空数组 ≠ 无关系**：`target_region_ids=[]` 必须配 `target_region_binding="UNMAPPED"`；`frontier.patch_ids` 缺失不得输出 `[]`。
3. **可用性而非 0**：所有未产生字段用 `availability=UNAVAILABLE` + null，禁止填 0（与 `docs/M4_3_2_BATCH1_CONTRACT.md §5` 一致）。

## §7 与历史报告的差异

| # | 历史说法 | 本轮结论（以源码为准） | 证据 |
|---|---|---|---|
| 1 | Batch 0：“候选 `target_point_world` 14/14 null、未修”；Batch 0.1 §9.3 仍称“可能为 null（快照未填）” | **已填**：快照 `_candidate_view` 从候选取 `target_point_world`；最新 10 份快照各 48/48 非空。旧的 14/14 来自 M4-2 旧录制（候选行仅 14 键，无该字段） | `snapshot.py:1202,1214`；`candidates.py:1000,1079`；录制复核 |
| 2 | 快照层 `quality_adjusted_gain` 视为可用增益 | **快照 48/48 null**：dataclass 无该属性，视图层 getattr 得 None；prompt 用 `total×prior` 重算，模型看到的是重算值 | `candidates.py:195-218,259`；`viewpoint_manager.py:405`；`vlm_live.py:1442-1448` |
| 3 | 未提 `environment_map` 落盘 | **从不落盘且静默**：loop 取不存在的 `env_adapter`；实测 5 个 session 的 `environment_map/` 0 文件 | `scan_loop_v2.py:1510` vs `world_state.py:73`；session 目录 |
| 4 | Batch 0 已判 `completion.py` 死插件 | **确认死码**：仅 `harness.py:99` 构造；`completion.py:64 evaluate()` 全仓 0 次非测试调用 | `harness.py:99`；`completion.py:64`；grep |
| 5 | Batch 0 未提 `STOP_BLOCKED` 编译链 | **编译必拒**：compiler 只填 `blocked_reason`，validator 强制 `failed_candidate_ids|recovery_conditions` | `compiler.py:275-283`；`decisions.py:750-756` |
| 6 | D 笔记称“7 个 run 是 steps=0”；“339 步” | **修正**：33 个 loop 的 `step_log` 合计 339 步，但 `steps_run` 合计 345；7 个零信息 run 中 5 个 `steps_run=1`（`step_log` 空，`STOP_BLOCKED`）+ 2 个 `steps_run=0`（`STOP_UNCERTAIN`）。`allowed=true` 仍为 0，`339/339` 步 `SELECT_VIEW` | 本轮逐 JSON 解析 33 个 `runs/m4_2/**/m4_2_loop.json` |
| 7 | “四层世界模型 / 九段快照” | **3 层 + 四版本计数；11 段快照**（键清单见 §1） | `world/types.py:135,195,270`；`world_state.py:156-171`；录制快照键 |
| 8 | VLM prompt 顶层键数量口径不一（A 记 13、C 记 16） | **两者都对但对象不同**：`RealVLMPolicy._context_text` 13 键；`GlobalReconstructionPolicy` 追加 `multires`/`quality_evidence`/`output_contract` 3 键 = 16 键 | `vlm_live.py:1349-1475`；`global_planner/policy.py:87-102` |
| 9 | A 笔记称 regions 是“唯一静默截断” | **不止一处**：frontier bins 合并后截 24 也无 flag（patches/quality/reliability 有 flag） | `target_layer.py:134-151,220-226`；`snapshot.py:1446,1467` |
| 10 | Batch 0 称快照缓存键漏 `env_version` | **已修**：现键为 `(map_version, env_version, candidate_signature)`；仍漏 `state_version`/`evidence_version` | `snapshot.py:805`；`M4_3_2_BATCH01_IMPLEMENTATION.md:85` |

## 附录：复核范围与未核实项

- 复核方式：逐行读取 `agent_harness/` 关键文件 + 解析 33 个 `m4_2_loop.json` + 解析 10 份最新快照（候选 48/48、目标点、region、`quality_adjusted_gain`）+ 检查 5 个 session 的 `environment_map/` 文件数。未运行单测/Isaac/API。
- 未核实：sidecar JSON 中 `surface_frontiers/unknown_frontiers/candidate_potentials` 的逐字段形态（仅核代码路径 `evidence/sidecar.py:106-134`）；历史 9144/9144 计数未复算，本轮用 48/48 快照作当前证据；`m4b4` 冻结区行为未重审。
- 结论使用限制：所有“未校准”“不可比”均是对现有实现的判定，不是对算法的否定；Batch 2-5 的修复顺序应服从 U-01/U-03（版本与身份）先行，否则账本/完成判定没有可信主键。
