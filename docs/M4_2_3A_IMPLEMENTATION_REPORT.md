# M4-2.3A 实现报告

日期：2026-11-19。范围：统一世界快照扩展 + 10 个只读工具 + 每步质量/多分辨率持久化。**未改** `m2b/**`、`rgbd_recon/**`、MotionBackend、Session 核心协议、API 客户端。

## 1. 新增/修改清单

| 文件 | 类型 | 行数 | 作用 |
|---|---|---|---|
| `agent_harness/world/multires_adapter.py` | 新增 | 168 | `build_multires_view(multires,*,map_version,decision_step,region_limit=24)`：只读摘要，`available/stale/consistency` |
| `agent_harness/world/snapshot.py` | 修改 | +约 20 | `build(..., multires=None)` 注入 `target_map["multires"]`；`metadata["snapshot_uid"]` |
| `agent_harness/vlm_live.py` | 修改 | +约 250 | `LiveWorldToolRegistry` 6→10 工具；ctor 增 `multires`；`_world_summary/_multires_summary/_history/_local_surface`；`_patch_flat_indices` |
| `agent_harness/recording/schema.py` | 修改 | +8 | `quality/`、`multires/` 两 section 与文件名 |
| `agent_harness/recording/step_recorder.py` | 修改 | +45 | `record_quality(report,*,evidence_version=None)`、`record_multires(view)`；缺失写 unavailable |
| `agent_harness/scan_loop_v2.py` | 修改 | +15 | 两处 snapshot build 传 `multires=`；`_rec_quality`；ctx 增 `multires` |
| `scripts/run_m3_2_2_episode.py` | 修改 | +7 | `--quality` 开关；`_harness_config` 用 `getattr` 读旧参数（M4-2 runner 兼容） |
| `tests/test_m4_2_3a_snapshot.py` | 新增 | 190 | 9 例：multires 视图不可用/可用/stale；四工具输出；未知工具 |
| `tests/test_m4_2_2a_step_recorder.py` | 修改 | +2 | 覆盖新增两 section |

## 2. 快照段的实现要点

- **版本戳**：`snapshot_uid = f"{episode_id}:{snapshot_id}"` 只在 `metadata` 增加，`snapshot_id` 格式不变（避免破坏旧 Session 与既有断言）。
- **multires 段**：只有 `multires` 参数非空时出现；`None` → `available=false` + reason，不写零。
- **工具同源**：loop 把同一个 `multires_mirror` 同时传给 SnapshotBuilder 与工具注册表，避免「快照与工具看到的不是一张图」。
- **质量记录**：`_rec_quality` 在 snapshot 建成后调用；`record_quality` 写 `quality/quality.json`，`record_multires` 写 `multires/multires.json`，都进 `step.json.sections` 与 SHA256 索引。
- **诚实边界**：`get_local_surface` 只返回体素中心采样（≤400），不返回原始传感器点；`get_scan_history` 明说「增益是步级、未按 candidate 归因」。

## 3. 工具语义

| 工具 | 返回 | 限制 |
|---|---|---|
| `get_world_summary` | target/environment/multires/robot/budget/snapshot_uid | 固定小对象 |
| `get_multires_summary` | multires 视图（无 mirror 回退快照段） | 只读 |
| `get_scan_history` | decisions/failed_candidates/region_observation_counts | limit ≤ 24 |
| `get_local_surface` | patch/region 表面采样 + multires fine cells | limit ≤ 400，无 GT |

所有工具响应 `{versions:{map,env,state,evidence}, data}`；policy 在 decide 前比对实时版本与快照版本，不一致抛 `StaleSnapshotError`。

## 4. 兼容性

- 默认关闭：`observation_quality.enabled=false`、`multiresolution.enabled=false`；关闭时旧快照九段与字节不变（`test_m4_2_2b_integration` 的同型断言验证质量开关不改变 map/termination）。
- 旧工具测试已更新（6→10）；新增字段不改变既有工具输出键。
- 旧 Session 只读：`snapshots/*.json` 未重写；新 sections 只对**新** Episode 生效。
- `m2b/**`、`rgbd_recon/**` 本轮修改 0。

## 5. 验证

- 单测：`tests/test_m4_2_3a_snapshot.py` 9 例 + 既有 VLM 工具用例全绿。
- 真实 Isaac（Experiment A）：快照含 multires（coarse 80/fine 875、stale=false）、质量 available（24 patch + 32 reliability patch）、8 类附件、`integrity COMPLETE (0 issues)`、`step.json.sections` 8 段。
- 全量回归见 `M4_2_3_EXPERIMENT_REPORT.md` / 最终报告。

## 6. 未做/限制

- 区域级观测次数在快照中仍是步级汇总（工具可从 regions 过滤，但底层没有逐区域累计）。
- 多分辨率一致性只做版本级（`coarse_fine_same_version`），未做几何重叠率。
- 附件在 Session 中默认关闭（成本），Experiment A 用 `--attachments` 单独验证。
- 质量报告用融合前地图、reliability 记融合后版本，共用 `evidence_version`，文档已标注该语义差，未引入第五版本号（保持四键兼容）。
