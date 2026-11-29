# M4-3.2 Batch 0.1 · 数据流报告

日期：2026-11-20
主题：从传感器到 VLM prompt 的每一条链，修前缺在哪、修后通到哪、还有哪段没接。

## 0. 一句话

修前：机器人状态、历史增益、候选—区域绑定三条链在「快照 → prompt」这一步断掉；EXPAND 与证据缺失两个决策分支在「决策 → 执行」这一步断掉。修后前三条中两条接通（机器人、历史增益），候选—区域仍断；两个分支里 EXPAND 接通、缺失证据分支可运行并正确归类为 `STOP_BLOCKED`。

## 1. 全局链路

```text
Isaac/假仿真 ──ObservationBundle──► InstrumentedSimulator ──► AgentHarness
      │                                   │                       │
      │                          belief.target_map        evidence builder
      │                                   │                       │
      └── robot/camera/joints ──► WorldModel.update_from_observation
                                          │
                       world_sensor / belief / env ──► SnapshotBuilder ──► snapshot dict
                                                            │                    │
                                              ScanPolicy(RealVLMPolicy) ◄──── _context_text
                                                            │
                                     ScanDecisionV2 ──► DecisionValidator ──► DecisionExecutor
                                                            │
                                          fuse ──► 增益回填 ──► 下一步 snapshot
```

唯一权威：`TargetEnvMap`（`m2b/platform/isaac_sim.py:567`）；`BeliefMap` 只持引用，Snapshot 是**有损投影**。本批不改这条拓扑。

## 2. 逐字段：修前 / 修后 / 仍缺

| 链 | 生产者 | 快照键 | prompt 键 | 修前 | 修后 |
|---|---|---|---|---|---|
| 底盘位姿 | `WorldModel` robot 层 | `robot_state.base_pose` | `robot.fields.base_pose` | 读 `sensor_state` → `null` | ✅ 数值（真实快照 `[1.3866, 0.0055, 0.2400]`, yaw `3.1282`） |
| 关节角 | 同上 | `robot_state.arm.joint_positions_rad` | `robot.fields.arm` | `null` | ✅ 6 个数值 |
| 末端位姿 | 同上 | `robot_state.arm.end_effector_pose_world` | 同上 | 缺失 | ✅ 4×4 |
| 相机位姿 | 同上 | `robot_state.camera.pose_world_optical` | `robot.fields.camera` | `null` | ✅ 4×4 |
| 观测有效性 / 帧龄 | 同上 | `robot_state.camera.observation_valid` / `frame_age_steps` | 同上 | `null` | ✅ 有效性与 `depth_valid_ratio`（`frame_age_steps` 仍可为 null，如实保留） |
| 执行结果 | 同上 | `robot_state.execution_status` / `last_execution` | `robot.fields.*` | `null` | ✅ |
| 状态版本 | `LayerMeta` | `robot_state.meta.version` vs `metadata.state_version` | `robot.freshness` | 无 | ✅ `FRESH/STALE/UNKNOWN` + 原因 |
| 历史探索进度 | `SnapshotBuilder` | `agent_history.exploration_progress`（dict） | `history.recent_gains` | `list(dict)` = 6 个键名 | ✅ 字典原样（`surface_voxels=3120` 等） |
| 上一步实测增益 | `scan_loop_v2._record_actual_gain` | `agent_history.recent_decisions[-1]` 的 5 个契约键 | `history.last_step_gain` | 不存在 | ✅ `actual=8 / predicted=40 / prediction_error=-32`（闭环实测） |
| 区域观测计数 | `LiveWorldToolRegistry` | —（工具 `get_history`） | 工具返回 | 读错键 → 恒空 | ✅ `observed`/`unknown` 两套键 |
| patch 表面点 | 工具 `get_local_surface` | `target_map`（VoxelMap） | 工具返回 | `points[:N]`，idx 未生效 | ✅ flat 索引解码；失败给 reason |
| 候选 → 区域 | `GlobalViewpointManager`/`candidates` | `candidate_views.candidate_list[].target_region_ids` | `candidates[].target_region_ids` | 全空（9144/9144） | ⛔ 仍空（Batch 2/3） |
| 候选 → 3D 点 | 同上 | `target_point_world` | `candidates[].target_point_world` | `null` | ⛔ 仍可能 null（快照 `_candidate_view` 未填） |

## 3. 决策分支的两条断链

### 3.1 EXPAND_CANDIDATES（已接通）

```text
prompt 候选不足 → VLM 选 EXPAND_CANDIDATES
   → Validator（需 region/frontier/view-direction 目标）
   → loop._expand          ← 修前：4 个 kwargs 全错 → TypeError 被吞 → None
   → GlobalViewpointManager.expand(base=pool, target_patch_ids=..., view_directions=...)
   → ViewCandidateSet（旧池 ∪ 新候选）
   → SnapshotBuilder.build(pool=expanded) → 下一轮 decision
```

失败路径（修后）：异常类型进 `_ExpandError` → `record.notes += expand_error:<Type>` → 终止 reason 带异常名，仍用 `STOP_NO_FEASIBLE_VIEW`。

### 3.2 证据缺失（已可运行）

```text
StopGuard.evaluate → StopReport(STOP_UNCERTAIN)
   → loop 侧 unseen_steps.append(step)      ← 修前：用了未定义的 unseen → NameError
   → 连续 3 次 → STOP_BLOCKED（reason 明确）
   → 任一步非 STOP_UNCERTAIN → 清零（恢复即复位）
```

## 4. 版本与缓存：谁代表「内容」

| 版本 | 含义（代码现状） | 是否随内容 | 本批处置 |
|---|---|---|---|
| `map_version` | 被 belief 接受的观测计数（`belief.py:426-427`） | ❌ 相同内容重复融合也会 +1 | 记录缺陷；Batch 2 必须定语义或引入 `content_version` |
| `env_version` | 环境图更新计数 | 基本随内容 | 已加入快照段缓存键（`snapshot.py:805`） |
| `state_version` | 机器人/执行层版本 | 随状态 | 用于 `robot.freshness` |
| `evidence_version` | 证据快照版本 | 随地图版本 | 只做标记；builder 缓存**不**以它为键 |

两处缓存修正：

1. **快照段缓存**：`(map_version, candidates)` → `(map_version, env_version, candidates)`。
   原因：被 belief 拒绝、只更新 env 的帧会让 env 图层变化而 `map_version` 不动 → 旧键返回陈旧环境段。
2. **证据缓存签名**：`(voxel_count, sum(obs), OR(dirs), sum(done))` → 再加 `boundary_fraction`、`sample_counts_by_patch`。
   原因：`completeness` 的边界比例会因**相邻 patch** 新增体素而变，而本 patch 的四个旧量都不变 → 旧签名假命中。
   `map_version` **不加**：它编号观测次数而非内容，加了会假失效。

## 5. 信息损失点（有损投影，属设计而非 bug）

- 快照 `target_map.patches` 截断到 `max_patches`；`evidence_index` 截到 60 条；候选截到 `max_candidates_in_prompt`(14)；区域 10+10；历史 6 条。prompt 实测 ~29 KB。
- 证据段只保留 aggregate + 少量 patch；per-patch 明细要靠 `target_map.patches` 与只读工具按需查。
- `sensor_state` 段仍保留（相机内参/外参），本批不再用它替代 robot 状态，但也没删除——旧会话可读。

## 6. 仍然断开 / 下一批必做

1. **候选 ↔ 区域 ↔ patch 三方绑定**：`target_region_ids` 仍空；VLM 无法说「去补 3 号区域」。根因在 `scan_loop_v2.py` 生成候选未传 `region_ids`，`candidates.py` 全文无 region 概念。
2. **`map_version` 语义**：完成判定若依赖它，必须先有内容级版本。
3. **质量闸关闭的双写**：VoxelMap 写、belief 拒 → 内容与版本脱钩，需在 Batch 5 持久化层以内容哈希兜底。
4. **`prediction_error` 校准**：目前只是符号正确的差值（predicted 40 → actual 8），不能作为质量信号进入完成判定。
