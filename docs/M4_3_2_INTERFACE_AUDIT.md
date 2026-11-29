# M4-3.2 Batch 0 · 接口审计（Evidence-Grounded Global Planning & Completion）

日期：2026-11-20。范围：`agent_harness/`、`m2b/`、`rgbd_recon/`、`offline_eval/`、`configs/`、`scripts/`、`tests/`、`runs/m4_2_3`、`runs/m4_3_1`。
**本阶段未修改任何 .py / .yaml / .cmd。** 唯一写入物：本文件 + `docs/M4_3_2_audit/` 下 4 份分项审计（A/B/C/D）。

分项证据（本文件所有 `file:line` 均可在对应分项里看到上下文与代码原文）：

| 分项 | 文件 | 覆盖 |
|---|---|---|
| A | [docs/M4_3_2_audit/A_spatial_memory.md](M4_3_2_audit/A_spatial_memory.md) | 世界模型 / 地图权威源 / 版本号 / ID 稳定性 / 分区 |
| B | [docs/M4_3_2_audit/B_evidence_quality.md](M4_3_2_audit/B_evidence_quality.md) | 每个指标的数学定义 / 可用性 / 成本 / GT 隔离 |
| C | [docs/M4_3_2_audit/C_vlm_io.md](M4_3_2_audit/C_vlm_io.md) | 真实 prompt / 工具 / 附件 / 候选绑定 / 三链差异 |
| D | [docs/M4_3_2_audit/D_planning_stop.md](M4_3_2_audit/D_planning_stop.md) | 闭环调用链 / M4-3.1 真实数字 / 停止语义 / 收益归因 |

---

## 0. 结论摘要（先看这 10 条）

**一句话**：模块都在、契约大体自洽，但「数据真的进了 VLM」「候选真的绑定空间缺口」「完成判据真的可达」这三件事**当前都不成立**，且各有明确的代码级原因。M4-3.1 的实测结果不是模型能力差，而是三个 bug + 一套不可达阈值。

| # | 结论 | 类型 | 关键证据 |
|---|---|---|---|
| 1 | **权威地图只有一个**：`TargetEnvMap`（`m2b/platform/isaac_sim.py:567` 唯一构造）。`BeliefMap` 与 `EnvironmentMapAdapter` 只持引用；Snapshot 是**有损投影**（无 ndarray）。 | 已实现 | A§1；`adapters.py:59-67`、`belief.py:183-184`、`env_map.py:190-191`、`target_layer.py:168` |
| 2 | **VLM 拿不到机器人状态**：`vlm_live.py:1066` 读的是 `sensor_state` 而不是 `robot_state`，8 键全 `null`；只有调 `get_robot_state` 才有，而 301 份 run_meta 里只调过 **1 次**。 | **缺陷** | C§7.1 |
| 3 | **VLM 拿不到候选几何**：`candidate.target_point_world` 在 prompt 里 14/14 为 `null`；只有 `camera_position_m` 三个浮点，无朝向。模型只能凭 `patch id + standoff` 猜"看哪儿"。 | **断链** | C§7.1、`snapshot.py:1182-1230`、`vlm_live.py:1147-1172` |
| 4 | **候选与区域完全没绑上**：`target_region_ids` 实测 **9144/9144 全空**（7 份快照 336/336）。根因是 `scan_loop_v2.py:869-883` 调 `generate()` 时没传 `region_ids`，而 `candidates.py` 全文 0 次出现 "region"。区域 `priority` 有，但**没有桥**。 | **断链** | C§7.1、A§8、D§4.1 |
| 5 | **历史增益是假的**：`vlm_live.py:1183` 用 `list(dict)` 把 `exploration_progress` 渲染成 **6 个键名**（`["accumulated_points","done_voxels",...]`），模型看到的"最近收益"是字符串列表。 | **缺陷** | C§7.1 |
| 6 | **`EXPAND_CANDIDATES` 必然终结回合**：`scan_loop_v2.py:1679` 传 `requested_patch_ids=`，`viewpoint_manager.py:268` 形参是 `target_patch_ids` → TypeError 被吞 → 直接 `STOP_NO_FEASIBLE_VIEW`。M4-3.1 的 A2-s1 8 步终止就是这个。 | **缺陷（P0）** | D§3.1、`runs/m4_3_1/A2_s1.log:380` |
| 7 | **证据缺失分支是死代码**：`scan_loop_v2.py:1025` 用未定义变量 `unseen`（`:808` 声明的是 `unseen_steps`）→ NameError，从未执行。 | **缺陷（P0）** | D§5.3、§7 #4 |
| 8 | **`STOP_COMPLETE` 零正例且当前不可达**：33 个真实 loop 里终止码 BUDGET 13 / UNCERTAIN 8 / EXEC_FAILURE 6 / BLOCKED 5 / NO_FEASIBLE 1 / **COMPLETE 0**；`allowed=true` 0 次。判据 `completeness≥0.75` 而真实最高 0.5636，`frontier≤200` 而真实最低 970，`best_gain<5` 而真实 145.8~289.9。 | **未实现（可标注）** | D§5.2-5.4 |
| 9 | **geometry/memory/stop 三个消融都是离线快照回放**，不是实时闭环：`ReplayWorld`、无运动、无 GT、无终止码；`stop_consistency` 根本没接 StopGuard。 | 实验口径 | D§2.2、`scripts/run_m4_3_1_*.py:29-41` |
| 10 | **质量闸关闭时 `map_version` 与地图内容脱钩**：`isaac_sim.py:657` 的闸被 `quality_config.enabled` 短路，`target_pixels_below_N` 帧仍写 VoxelMap，但 belief 拒绝 → 版本不涨；`map_store` 以版本为键并静默吞 `FileExistsError`。 | **风险（影响 Batch1 一切版本化设计）** | A§10 断链 5、`scan_loop_v2.py:537-543` |

**对用户三个审查点的直接回答**：

1. **当前数据是否真正进入 VLM** —— **部分进入**。进的是：15 段 JSON（29,153 字符）+ 5 张 768 px 图 + 60 条证据 ref + 14 条候选 + 6 条历史；工具调用确实闭环（`vlm_live.py:1235-1260` 回灌 `role="tool"`，301 份记录 469 次调用）。**没进的是**：机器人状态（bug）、候选几何（未发）、真实增益（渲染错）、区域优先级（无桥）、已成功候选（不在失败名单）。
2. **候选是否能绑定真实空间缺口** —— **不能**。区域 id 全空（9144/9144），`target_point_world` 全 null，`patch_ids` 是唯一可用的空间锚但只覆盖 8 个 patch。
3. **Completion Evidence 是否有足够可靠依据** —— **不够**。只有覆盖率/自洽性代理，**没有任何几何误差量**（B§6 #1）；`reliability_score≥0.60` 是未校准的工程阈值，且被 M4-2.2B 的 ρ=−0.18 结论证伪过（B§4）；`completion.py` 是死插件（`harness.py:99` 构造，全仓 0 调用，D§6.1）。

---

## 1. 当前真实架构

```text
                    ┌──────────────────────────── 唯一真源 ────────────────────────────┐
                    │  m2b/platform/isaac_sim.py:567  TargetEnvMap（target + env 双 VoxelMap）│
                    │  isaac_sim.py:657-692 质量闸 → update() → belief 计数                 │
                    └───────┬───────────────────────────────┬──────────────────────────┘
                            │ 引用                           │ 引用
                    ┌───────▼────────┐              ┌───────▼──────────────┐
                    │ BeliefMap       │              │ EnvironmentMapAdapter│
                    │ belief.py:183   │              │ world/env_map.py:190 │
                    │ (三态+方向掩码)  │              │ (env 摘要/npz)        │
                    └───────┬────────┘              └───────┬──────────────┘
                            │                               │
                    ┌───────▼───────────────────────────────▼──────────────┐
                    │ WorldModel.update_from_observation  world/world_state.py:98 │
                    │  → map_version / env_version / state_version / evidence_version │
                    └───────┬──────────────────────────────────────────────┘
                            │
        ┌───────────────────▼────────────────────┐
        │ SnapshotBuilder  world/snapshot.py:690  │  11 段 + forbidden-key 扫描
        │ target / environment / robot / evidence / candidates / history …
        └───────┬───────────────────┬────────────┘
                │                   │
   ┌────────────▼───────┐   ┌───────▼────────────────────────────────────────┐
   │ Policy 三选一        │   │ RealVLMPolicy  vlm_live.py:848  decide()        │
   │ A0 legacy_greedy    │   │  _context_text:1062 → 15 段 JSON 29,153 字符    │
   │ A1 mock_agent       │   │  _images:993      → 5 张 768 px                 │
   │ A2 global_vlm       │   │  _chat:1198       → tool loop（真回灌）          │
   └────────┬───────────┘   └───────┬────────────────────────────────────────┘
            │                       │ ScanDecisionV2 / Intent
            │              ┌────────▼─────────┐
            │              │ compiler.py:180   │ 证据 ref 过滤（只查键存在）
            │              └────────┬─────────┘
            │              ┌────────▼─────────┐
            └──────────────► DecisionValidator  decisions.py:520
                           └────────┬─────────┘
                    ┌───────────────▼─────────────────┐
                    │ DecisionExecutor  executor.py:173│
                    │  → IsaacMotionBackend motion_wiring.py │
                    │  → A* / IK / 底盘（m2b，冻结区）        │
                    └───────────────┬─────────────────┘
                                    │ 真实执行 → 新观测
                    ┌───────────────▼─────────────────┐
                    │ fusion（TargetEnvMap.update）    │
                    │ 步级 new_surface/new_free（无候选归因）│
                    └───────────────┬─────────────────┘
                                    │
                    ┌───────────────▼─────────────────┐
                    │ StopGuard  stop_guard.py:224     │
                    │ 6 状态，无 STOP_COMPLETE 正例      │
                    └───────────────┬─────────────────┘
                                    │
                    ┌───────────────▼─────────────────┐
                    │ Session / Recording（M4-2.2A）    │
                    └─────────────────────────────────┘
```

**只有一条真源、一条执行链；问题不在结构，在字段。**

---

## 2. 模块调用链（step 级，真实代码路径）

`run_m4_2_live_scan.py --policy global_vlm` → `GlobalReconstructionPolicy`（`global_planner/policy.py`）→ `AgentScanLoopV2.run()`（`scan_loop_v2.py:776`）：

| # | 步骤 | 代码 | 开关（默认） |
|---|---|---|---|
| 1 | 观测 → harness 接受/拒绝 | `isaac_sim.py:657-692`；`belief.py:344-348` | `enabled:true` |
| 2 | 地图版本推进 | `world_state.py:98-172` | `world_model.enabled`（live 路径 true） |
| 3 | 证据计算（完整性/可靠性/探索） | `evidence/builder.py` | `reconstruction_evidence.enabled`（live 路径 **true**；YAML 默认 false） |
| 4 | 快照组装（11 段） | `world/snapshot.py:690-725` | `scan_state.enabled`（true） |
| 5 | 策略决策 A0/A1/A2 | `policies.py` / `policies_v2.py` / `vlm_live.py:848` | `--policy` |
| 6 | 证据 ref 过滤 | `compiler.py:215` | 恒开 |
| 7 | 契约校验 | `decisions.py:520-625` | `decision.validator=strict` |
| 8 | 执行（IK/A*/底盘） | `executor.py:449`；`motion_wiring.py` | `motion_backend.enabled`（live 路径 **false**，走 legacy 但同一执行器） |
| 9 | 融合 + 步级增益 | `scan_loop_v2.py:1504-1527` | `fuse_after_execution` |
| 10 | StopGuard | `scan_loop_v2.py:960-1037`、`:1279` | `stop_guard_mode=enforce` |
| 11 | 落盘（session / recording / loop.json） | `world/session.py`、`recording/`（默认 off） | `session.enabled`（true） |

旁路（容易误判）：`scan_loop.py`（M3-2 Batch2 旧闭环）与 `completion.py`（死插件）都不在 live 路径上；三个 `run_m4_3_1_*` 脚本走 `ReplayWorld`，**不执行、不融合、不产生终止码**（D§2.2）。

---

## 3. 模块输入输出契约（现状）

| 模块 | 输入 | 输出 | 状态 |
|---|---|---|---|
| `TargetEnvMap` | depth + class image + pose | 三态体素 + 方向掩码 + 计数 | 冻结区，权威 |
| `BeliefMap` | 同上（引用） | 逐帧观测史、区域摘要、`get_map_summary()` | 计数与 VoxelMap 同源，free 采样是第二套实现 |
| `WorldModel` | observation | 三层快照 + 四版本 | 完整 |
| `SnapshotBuilder` | world + evidence + candidates + history | 11 段 JSON（无 ndarray） | 完整；字段有死区（见 §6） |
| `EvidenceBuilder` | 融合前地图 + 历史帧 | 26 个 aggregate + patch/frontier | 完整；**全图重算**，缓存签名不含 `map_version`（B§5.2） |
| `RealVLMPolicy` | snapshot + 图片 + 工具 | `ScanDecisionV2` | 完整；输入有 5 处断链 |
| `Compiler` | Intent/Decision + snapshot | 合法 Decision | **只按"键存在"过滤 ref**（`compiler.py:215`） |
| `DecisionValidator` | Decision + snapshot | 通过/拒绝码 | 严格（三重守 candidate id） |
| `Executor` | Decision + backend | `ExecutorOutcome` | 无 `target_patch_ids`/`actual_gain` |
| `StopGuard` | 6 族指标 + 候选池 | 6 状态 + reasons | 完整；**完成分支不可达** |
| `Session/Recording` | 每步全量 | json/npz + integrity | 完整；恢复入口未接线 |

---

## 4. 四态清单

### 4.1 已实现且可用

三层世界模型（`world/types.py:29-389`）、Snapshot 11 段 + forbidden-key 扫描（`snapshot.py:690-725`）、map_store checkpoint/delta + content_hash（`recording/map_store.py:88-99`）、env npz 导出恢复（`env_map.py:371-489`）、8 类附件 PNG（`world/attachments.py:93-103`）、multires 被动 mirror（`multires/online.py:1-78`）、26 方向覆盖 + frontier + undone 比例（`exploration.py:554-567,697-706`）、sensor/geometric 分项质量（`quality/sensor.py:105-179`、`geometric.py:195-396`）、candidate id 三重校验（`compiler.py:242-245`、`decisions.py:536-548`、`executor.py:449-451`）。

### 4.2 部分实现

| 能力 | 缺口 |
|---|---|
| 区域优先级可见 | 字段有（`target_layer.py:43-55`），键名是 `last_observed_step`/`frontier_voxel_count`；`regions_unresolved` 未进 prompt；`target_layer.py:222` 的 `(unknown or unresolved)` 互斥会丢区 |
| Snapshot 版本键缓存 | 只键 `(map_version, candidate_signature)`，不含 `env_version`（`snapshot.py:584`） |
| 地图持久化 | target 双通道（map_store + belief_snapshot）、env 双通道（session npz + step_recorder npz）并存 |
| 断点续跑 | 库层三个恢复入口齐备，`scripts/` 零调用 |
| multires | 已接入但不进任何决策；`consistency` 仅版本级 |
| 工具调用 | 真闭环，但 `QueryBudget` 未接进 `_chat`（只事后统计）；`ToolCallRecord.as_dict()` 丢返回体 |

### 4.3 未实现

分区与物体类别解耦（`regions.py:42/44` 写死 6×8=48）、分区细分/合并/lineage、ID 跨 Episode 命名空间（patch/region 均无 episode 前缀）、`episode_step`/`observation_count` 进 Snapshot、free 空间单一实现（`belief.py:394-419` vs `voxel_map.py:298-331`）、per-candidate / per-patch 实际增益、`STOP_COMPLETE` 全链路。

### 4.4 仅文档声称（代码无对应）

| 声称 | 实际 |
|---|---|
| M4-3.1 §0 第 7 条「`_region_dict` 只有 status」 | 已被代码推翻，字段早已存在（`target_layer.py:40-71`）→ 文档滞后于代码 |
| `M4_3_1_IMPLEMENTATION_REPORT.md:11/:20`「STOP_UNCERTAIN 不再立即终止、升级 STOP_BLOCKED」 | 分支用未定义 `unseen` → NameError，从未执行 |
| 同文件 `:9`「候选新增 `target_region_ids`」 | 9144/9144 为空（同文件 `:58` 自认） |
| 同文件 `:82`「每次被拒打印 `[m4-3.1] step N attempt M rejected`」 | `A2_s1.log`/`A2_s2.log` 无此行 |
| CLAUDE.md / M4-2.2C「7 类 PNG」 | 实际 8 类（多 `frontier_distribution`） |
| `M4_3_1_EXPERIMENT_REPORT.md:148` A2_s2「1 步」 | 执行 1 步 / **决策 3 轮** / 4 次 API |
| 同报告「连续 3 次契约拒绝（unknown_candidate/candidate_infeasible）」 | 实际码是 `invalid_evidence` + `unavailable_evidence` |
| 同报告 A2_s1「STOP_NO_FEASIBLE_VIEW（无可行候选）」 | 实际是 `expand()` 签名 TypeError |
| 「证据聚合 27 个指标」 | 代码发布 26 条（7+12+7，B§6 注） |

---

## 5. M4-3.1 遗留问题（14 条，逐条核实）

| # | 问题 | 位置 | 仍存在 |
|---|---|---|---|
| 1 | `expand()` 形参名不匹配 → EXPAND 必崩 | `scan_loop_v2.py:1679` vs `viewpoint_manager.py:268` | **是（P0）** |
| 2 | 编译器只按"键存在"过滤证据 | `compiler.py:215-216` | **是** |
| 3 | 校验失败重试无反馈、不重建快照 | `scan_loop_v2.py:1059-1107` | **是**（两次 36,026 tokens 逐字相同） |
| 4 | `unseen` 未定义 → NameError | `scan_loop_v2.py:1025` vs `:808` | **是（P0）** |
| 5 | 候选 `target_region_ids` 全空 | `scan_loop_v2.py:869-883` | **是** |
| 6 | `completion.py` 接线但从不调用 | `harness.py:99` | **是**（死插件） |
| 7 | 增益未回灌候选/patch | `scan_loop_v2.py:1520-1521` | **是** |
| 8 | `STOP_COMPLETE` 真实数据不可达 | `stop_guard.py:132-139` | **是** |
| 9 | `STOP_NO_FEASIBLE_VIEW` 语义被 EXPAND bug 污染 | `scan_loop_v2.py:1178` | **是** |
| 10 | 失败候选从未再次被选中 | `decisions.py:542-549` | 未验证（非缺陷） |
| 11 | 单次位姿超差 `failure_reason=null` | `motion_wiring.py:404-465` | **是** |
| 12 | 停止一致性实验未调用 StopGuard | `scripts/run_m4_3_1_stop_consistency.py:174-214` | **是** |
| 13 | 记忆消融 p2/p3 等价、repeat 率构造性 0 | `run_m4_3_1_memory_ablation.py:46-53,96-103` | **是** |
| 14 | 拒绝日志行未落 stdout | `scan_loop_v2.py:1105` | **是** |

**M4-3.1 真实数字**（数据源 `runs/m4_2/m431_*/m4_2_loop.json`，D§2.1）：

| 组 | 步数 | 执行成功 | 终止码 | 备注 |
|---|---|---|---|---|
| A0 ×3 | 12/12/12 | 12/12/11 | BUDGET ×3 | s3 一次 `pose_error_exceeded` 0.2124 m |
| A1 ×3 | 12/12/12 | 9/9/9 | EXEC_FAILURE ×3 | 第 9-11 步连续 `base_tilt_exceeded`；三次逐值相同 |
| A2 ×3 | **8 / 1 / 12** | 7/1/12 | NO_FEASIBLE / UNCERTAIN / BUDGET | 8 步=EXPAND bug；1 步=同一证据 ref 死锁（决策 3 轮） |

---

## 6. 重复模块与数据断链

**断链（按影响排序）**

1. **`accumulated_points` 与 `surface_voxels` 并排发给 VLM 且无口径说明**（`vlm_live.py:1104-1117`）——一个是含重复的原始测量点数，一个是去重体素数；模型会把前者增长读成覆盖率增长。
2. **候选 `target_point_world` / 4×4 / `target_region_ids` 不发或为空**（C§7.1-7.2）——"去哪个方向补"只能猜。
3. **free 空间两套实现**（`belief.py:394-419` vs `voxel_map.py:298-331`）——发给模型的 free 数与策略用的 free 数可能不是同一个数。
4. **env 版本两条线**：npz 文件名是 Session 自增序号（`session.py:419`），内部才是 `env_version`，无对齐校验。
5. **区域"未解决"两套语义**：`belief.py:674-678`（区域级 26 方向全 done）vs `voxel_map.py:282-296`（逐体素掩码）。
6. **`map_version` 与地图内容脱钩**（质量闸关闭时）；`map_store` 静默吞 `FileExistsError`（`scan_loop_v2.py:537-543`）。

**重复实现（谁是第二套）**

| 主题 | 第一套（权威） | 第二套（旁路） |
|---|---|---|
| target 落盘 | `EpisodeMapStore.save_target` | `BeliefMap.export_snapshot` |
| env 落盘 | `Session.record_environment_npz` | `StepRecorder.record_environment` |
| free 采样 | `VoxelMap.update` | `BeliefMap.update_from_observation` |
| 地图摘要 | `BeliefMap.get_map_summary` | `TargetEnvMap` delta |
| 观测 id | `AgentHarness._last_observation_id` | `WorldModel._last_observation_id`（死字段） |
| 空间分区 | `evidence/patches.py`（世界对齐 patch） | `regions.py`（区域网格）——两套同时进 prompt，语义未对齐 |
| 完成判定 | `StopGuard` | `completion.py`（死接线） |

---

## 7. 修改风险

| 风险 | 说明 | 规避 |
|---|---|---|
| **冻结区** | `m2b/**`、`rgbd_recon/**` 不得重构；覆盖数字基线依赖 `VoxelMap.update()` 语义（SURFACE 按体素幂等、free 只改 UNKNOWN） | 只经 harness adapter 修；确需改时先给调用证据 |
| **GT 隔离红线** | `snapshot.py:112` 的 `FORBIDDEN_KEY_SUBSTRINGS` + `harness.py:320-324`；新增任何字段都要过 `find_forbidden_keys` | Batch1 起每加字段必过该检查 + `test_m2b3_gt_isolation` |
| **版本语义** | 断链 6 一旦被增量/缓存复用，会把两份地图混成一份 | Batch1 契约先定义 `map_content_version` 或强制写入失败即回滚 |
| **默认关闭** | 现有 18 个开关默认 off；开一个都会改变 live 行为 | 新模块一律新开关，默认 off，回归跑 1057 基线 |
| **文档滞后** | M4-3.1 报告有 5 处与代码/数据不符（§4.4） | 以代码与 runs 为准；本次审计已逐条登记 |
| **单次时长** | 12 步 live 约 766–1288 s；API 单步 10–40 s | 实验预算按 12 步/20 min 估 |

---

## 8. 最小侵入式修改方案（Batch1 的设计输入）

### 8.1 先修 4 个 P0（不改架构，各 1–5 行）

| # | 修法 | 文件 |
|---|---|---|
| 1 | `_expand()` 的 kwargs 改名 `requested_patch_ids` → `target_patch_ids`（或反之），并让 `expand()` 返回值能被 `_candidate_segment` 直接吃 | `scan_loop_v2.py:1679` / `viewpoint_manager.py:268` |
| 2 | `unseen` → `unseen_steps` | `scan_loop_v2.py:1025` |
| 3 | `sensor_state` → `robot_state` | `vlm_live.py:1066` |
| 4 | `recent_gains` 改读 `exploration_progress` 的 6 个标量 + 本步新增 | `vlm_live.py:1183` |

（另两个便宜修复：`_history` 的 `observed_regions/unknown_regions` 键名、`_local_surface` 的切片忽略 `idx`。）

### 8.2 Batch1 必须新建的契约（现有代码无法承载）

1. `GlobalAssessment`：**两族分离**——`coverage/observation adequacy`（可直接用）+ `consistency/reliability`（必须 `DEGRADED` 标注）；**禁止**出现 accuracy/误差字段。
2. `metadata.episode_step` / `observation_count`；`regions_unresolved` 独立列表。
3. ID 命名空间：`f"{episode_id}:{local_id}"`，或契约层显式声明"跨 episode 禁止比较"。
4. `attempted_candidates`（含成功）+ validator 一条检查；现在只有失败的进名单。
5. `per-candidate / per-patch actual_gain`（落 `execution_results/exec_*.json`）。
6. `completion_profile`（YAML 全 `null`，实验标注定，不许写死）+ `CompletionAssessor` 输出 `COMPLETE/INCOMPLETE/BLOCKED/UNCERTAIN` + reason codes。
7. 终止码拆分：`STOP_MOTION_FAILURE`（单次）/`STOP_NO_CANDIDATE`（池真空）/`STOP_EXPAND_FAILED`（工具失败）/`STOP_EVIDENCE_MISSING`，与现有 `STOP_BUDGET`/`STOP_COMPLETE` 并列。
8. 缓存键加 `env_version`；`builder.py` 签名加 `map_version`。

### 8.3 顺序（依赖关系）

```
P0 修复（4 项）→ Batch1 契约冻结 → Batch2 账本/收益回填 → Batch3 规划（robot/patch/region 进 prompt）
→ Batch4 联合完成判定（先造离线 STOP_COMPLETE 正例，再进 Isaac）
```

**Batch4 的前置硬条件**：先用满足阈值的合成/历史快照跑通 `OPERATIONALLY_COMPLETE → allowed=true → STOP_COMPLETE` 全链路（当前该分支从未执行过），否则"自主完成"无法证明。

---

## 9. E0 基线（本次实测）

| 项 | 值 | 产物 |
|---|---|---|
| 单测 | **Ran 1057 tests in 107.1 s — OK** | `docs/M4_3_2_audit/E0_unittest_baseline.log` |
| 测试文件 | 67 个 `test_*.py` | `tests/` |
| 冻结区 | `m2b/` + `rgbd_recon/` 共 **62 个 .py**，聚合 sha256 `3c78fca51781ed85deeac6903516b57a9a8ba8bb3c2fe0e071f007c998dbf09f` | `docs/M4_3_2_audit/E0_frozen_hashes.txt` |
| M4-3.1 原始结果 | 12 次 Isaac 闭环 + 63 次离线 API | `runs/m4_2/m431_*/`、`runs/m4_3_1/{memory,geometry,stop,eval}/` |
| 当前代码状态 | `map_version` 与内容可能脱钩（§6 断链 6） | 见 A§10 |

> 注：CLAUDE.md 写「1009 个单测」，实测 1057（新增 M4-3.1 的 3 个文件）。文档数字需更新。

---

## 10. 本次审计未覆盖 / 未验证（诚实登记）

- `evidence/exploration.py` 的 `frontier_id` 生成规则未逐行核实。
- `world/robot_state.py` 四段变换数值自检未逐行验证（只核契约）。
- `env` 版本"`n_frames` 归零导致下次 refresh 再 bump"是**推断**，无运行证据。
- 「`candidate_known_failed` 从未触发」只说明 M4-3.1 的 22 个 loop 里没有重复选失败候选，不能证明校验一定生效（可能只是没被触发）。
- 三链公平性：A0 有位姿无证据、A1 有证据聚合无位姿无工具、A2 有图有工具但位姿残、历史坏——**输入不对称未消除，跨组数字不可当能力比较**。
- 未跑真实 API（本阶段零调用），所有 VLM 结论来自已有 `runs/**/run_meta.json` 与 request_log。

---

## 11. Batch 0.1 修复状态（2026-11-20 追记）

本审计的 4 个 P0 已由 Batch 0.1 处理，证据见 `docs/M4_3_2_BATCH01_{IMPLEMENTATION,TEST_REPORT,DATA_FLOW_REPORT}.md`：

| 审计项 | 状态 |
|---|---|
| P0-1 EXPAND kwargs（§6 断链 6） | ✅ 已修（4 个 kwargs + 异常不再静默；闭环与变异测试） |
| P0-2 缺失证据 NameError（§6 断链 7） | ✅ 已修（连续 3 次 → STOP_BLOCKED，恢复清零） |
| P0-3 机器人状态读错段（§6 断链 2） | ✅ 已修（`robot_state`，真实快照有数值） |
| P0-4 历史增益键名（§6 断链 5） | ✅ 已修（dict + 实测/预测/偏差） |
| 候选 ↔ 区域断链（§6 断链 4） | ⛔ 未修，Batch 2/3 |
| 候选 `target_point_world` 为 null（§6 断链 3） | ⛔ 未修 |
| `map_version` 与内容脱钩（§6 断链 10） | ⚠️ 已写成检测测试，未改底层 |
| STOP_COMPLETE 不可达（§6 断链 8） | ⛔ 未动，Batch 4 |

单测基线已从 1057 增至 **1116**（+59）；冻结区 62/62 哈希不变。
