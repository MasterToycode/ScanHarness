# M4-2.3A 统一世界快照设计

日期：2026-11-19。目标：让 VLM 在一次决策里读到**同一版本**的三层世界 + 质量证据 + 多分辨率摘要 + 历史，而不新增第二个世界模型。

## 1. 设计原则

1. **一个世界模型**：继续用 `WorldModel`（target VoxelMap / environment map / robot+sensor）作为唯一几何来源；本批只扩展 `ScanStateSnapshot` 的**读视图**。
2. **版本即一致性**：四版本（map/env/state/evidence）写入 `metadata`；新增 `snapshot_uid = episode_id:snapshot_id` 解决旧 `snapshot_id` 跨 Episode 撞号。
3. **未知 ≠ 自由**：环境图沿用 `n − occupied − free` 的 UNKNOWN 计数；快照不做任何 GT 补全。
4. **证据可追溯**：质量与多分辨率都带 `available/stale/source` 与证据来源；无数据写 `unavailable`，不填零。
5. **默认关闭**：`observation_quality.enabled=false`、`multiresolution.enabled=false`、`multires` 段只在 mirror/开关存在时出现；关闭时旧快照字段与字节不变。

## 2. 快照六类信息映射

| 类别 | 快照段 | 内容 | 来源 |
|---|---|---|---|
| A Target Map | `target_map` | surface/done/free/frontier 计数、est_coverage、region_count/unresolved、patch 摘要、accumulated_points、res、`multires`（新） | `WorldModel.target`、`EvidenceBuilder.patch_index`、`build_multires_view` |
| B Quality | `reconstruction_evidence.observation_quality` / `.reliability_memory` | sensor 分项计数、geometric（密度/入射/PCA）、cross-view（残差/法向）、patch 统计；reliability 五态 + score + 计数 | `QualityPipeline`、`ReliabilityMemory` |
| C MultiRes | `target_map.multires` | coarse/fine 计数、分辨率、allocated_fraction、stale、memory、regions | `world/multires_adapter.py` |
| D Environment | `environment_map` | occupied/free/unknown、unknown_fraction、obstacles、workspace bounds、机器人足迹半径 | `EnvironmentMapAdapter.snapshot()` |
| E Robot | `robot_state`、`sensor_state` | base/arm/camera、四变换、commanded、execution、unavailable | `build_robot_sensor_state` |
| F History | `agent_history` | recent_decisions、failed_candidates、map_changes；工具 `get_scan_history` 补区域计数 | `scan_loop_v2` 上下文 |

## 3. 多分辨率视图（A 的新增部分）

`build_multires_view(multires, *, map_version, decision_step, region_limit=24)`：

- 输入可为 `OnlineMultiresMirror` 或 `MultiResolutionMap`；`None` → `available=false` + reason。
- 输出：`coarse_res_m/fine_res_m`、`coarse_surface_cells/fine_surface_cells`、`coarse_cells/fine_cells`、`unknown_cells/free_cells`、`allocated_regions`、`allocated_fraction`、`fine_fraction_of_coarse`、`memory_bytes`、`observation_frames`、`regions[]`（截断标记）、`stale`、`consistency{checked,coarse_fine_same_version}`、`updated_utc`、`decision_step`。
- **只读**：不触发融合、不改 mirror 版本；版本不一致时 `stale=true` 而不是静默混合。
- 该段由 `SnapshotBuilder.build(..., multires=...)` 注入 `target_map["multires"]`；loop 每步同时把 mirror 传给快照与工具注册表，保证「快照与工具同源」。

## 4. 查询接口（10 个）

保留 6 个已验证工具，新增 4 个：

| 工具 | 读什么 | 边界 |
|---|---|---|
| `get_world_summary` | 目标/环境/多分辨率/机器人/预算 + `snapshot_uid` | 固定小对象 |
| `get_multires_summary` | 多分辨率视图；无 mirror 时回退快照段 | 只读、可 `available=false` |
| `get_scan_history` | 最近决策、失败候选、区域观测计数 | limit ≤ 24 |
| `get_local_surface` | 单 patch/区域的表面采样（体素中心） | limit ≤ 400，不返回原始点云、无 GT |

所有响应沿用 `{versions:{map,env,state,evidence}, data:{...}}`；调用方版本与快照不一致时必须丢弃结果。工具不会执行运动，也不能绕过 Validator。

## 5. 版本与 stale 规则

- 快照构建时写入四版本与 `snapshot_uid`；工具响应带**实时**版本。
- `RealVLMPolicy.decide` 在调用前比对实时版本与快照版本，不一致抛 `StaleSnapshotError`；`GlobalReconstructionPolicy` 额外校验 `intent.snapshot_id` 与快照一致。
- Validator 继续检查 `based_on` 的 `snapshot_id/map_version/evidence_version`；本批未放宽。
- 已知限制：质量报告用融合前地图、reliability 记融合后版本；快照中两者共用 `evidence_version`，文档标注 `quality_phase` 概念，未新增第五版本号（审计建议保持四键兼容）。

## 6. 视觉附件

沿用 `AttachmentRenderer` 8 类（rgb/depth/pointcloud_views/completeness_heatmap/reliability_heatmap/environment_topdown/candidate_distribution/frontier_distribution）；`RealVLMConfig.max_images=5`（API 成本上限）。附件写入 `attachments`（相对路径 + 尺寸），同 `snapshot_id`；渲染器**不接收 GT**。

## 7. 默认关闭与兼容

- `observation_quality` / `multiresolution` 段默认 `enabled:false`；未启用时：`multires` 段不出现、质量两段 `available=false`、工具诚实返回 `available=false`。
- 旧 Session 只读：快照加载沿用既有 schema（九段），新增段为**可选**；旧 Episode 不重写、不重评级。
- 回滚：删除新段/新工具不改变旧行为；`--quality` 与 `--multires-mirror` 是显式开关。

## 8. 验证（Experiment A 实测）

真实 Isaac 2 步（`runs/m4_2_3/sessions/.../m4_2_3a_snapshot2_20261119_145250`）：

- 快照 `snap_001_map0002`：`snapshot_uid` 存在；四版本 map=2/env=1/state=2/evidence=2；`multires.available=true`、coarse 80 / fine 875、`stale=false`、`multires_map_version=2`。
- 质量：`observation_quality.available=true`，sensor/geometric/cross_view 均有数据、patch_stats 24；`reliability_memory.patches` 32。
- 附件 8 类齐全（rgb/depth/pointcloud_views/completeness_heatmap/reliability_heatmap/environment_topdown/candidate_distribution/frontier_distribution）。
- StepRecorder：`step.json.sections` 含 8 段（新增 quality/multires），`integrity: COMPLETE (0 issues)`。
- 工具：`get_world_summary` 返回四版本 + multires；`get_multires_summary` 可用；`get_scan_history` 有界；`get_local_surface` 在无 map 时诚实 `available=false`（单测覆盖）。

## 9. 已知限制

- 区域级「观测次数」在快照历史里仍是步级，不是逐区域累计；工具已提供 region 过滤但底层来自 regions 段。
- 多分辨率一致性只做版本级校验，没有做 coarse/fine 几何重叠率。
- 附件渲染在会话记录里仍默认关闭（API 成本），Experiment A 用显式 `--attachments` 验证。
