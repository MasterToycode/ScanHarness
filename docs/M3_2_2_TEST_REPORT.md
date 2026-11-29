# M3-2.2 Test Report — Unified World Model & VLM Decision Contract

日期：2026-11-17 / 2026-11-18（本地）  
证据等级：真实执行（Isaac Sim 6.2 headless + 单元/契约测试），无 GT 参与在线路径。  
范围：世界模型、Snapshot/Decision 契约、Validator、三策略兼容、在线闭环、StopGuard 接线、GT 隔离、性能。

## 0. 结论摘要

| 项目 | 结果 |
|---|---|
| 全量单测 | `Ran 686 tests in 64.794s` → **OK**（502 基线 + 184 新增） |
| M3-2.2 子集 | `Ran 184 tests in 24.507s` → OK |
| Isaac 12 步闭环（mock_vlm） | **12/12 `executed_ok`**，`STOP_BUDGET`，map_v 13，GT 仅离线 |
| Isaac 12 步闭环（mock_agent） | 12 步、11 次成功执行、1 次运动失败，`STOP_BUDGET`，map_v 12 |
| 附件渲染 | 3 步 × 7 类 PNG = 21 文件，1.75 MB，相对路径可解析 |
| StopGuard | 首次真实参与预算/失败路径（此前是死调用，见 AUDIT） |
| 冻结区 | `m2b/**`、`rgbd_recon/**` 零修改（本轮 diff 核对） |

## 1. 测试环境

- Windows 11 + Isaac Sim 6.2.0，Python `D:\isaac\sim62\Scripts\python.exe` 3.12.10，RTX 5070 Ti 16 GB（sm_120）。
- NumPy 2.3.1 / SciPy 1.17.0 / Matplotlib 3.10.8 / trimesh；无 pytest，全部 `unittest`。
- 命令（项目根 `D:\isaac\embodied_ai`）：
  - 全量：`python -m unittest discover -s tests -t .`
  - 子集：`python -m unittest discover -s tests -p "test_m3_2_2_*.py" -t .`
  - 闭环：`python scripts/run_m3_2_2_episode.py --policy mock_vlm --max-steps 12 --label <label>`
  - 附件：追加 `--attachments`（建议小步数，如实测 3 步）

## 2. Test A–H 覆盖映射

| 计划项 | 落点 | 关键断言 | 状态 |
|---|---|---|---|
| A 世界模型一致性 | `test_m3_2_2_loop.py::TestWorldModel`、`test_m3_2_2_env_map.py`(25)、`test_m3_2_2_robot_state.py`(25) | 三层分离（target/environment/robot_sensor）；UNKNOWN 不计 free；版本单调；四变换自检 2.8e-17；速度/协方差诚实置 None | 已测试 |
| B 证据一致性 | `test_m3_2_2_snapshot.py` 证据段 + batch1 `test_m3_2_2_*`/`test_agent_harness_belief.py` | evidence_index 三族 attribution；patch-weighted 聚合不被丢弃；map_version 一致 | 已测试 |
| C Snapshot 契约 | `test_m3_2_2_snapshot.py`(45)、`test_m3_2_2_attachments.py`(18) | 9 段顶层键；snapshot_id 确定性；候选截断；附件相对路径+尺寸；无 GT 键 | 已测试 |
| D Decision 契约/Validator | `test_m3_2_2_decisions.py`(4)、`test_m3_2_2_loop.py::TestDecisionContract` | 未知候选拒、控制字段拒、STOP_COMPLETE 需证据、STOP_BLOCKED 需原因、过期 map_version 拒、失败候选拒 | 已测试 |
| E 三策略兼容 | `test_m3_2_2_loop.py::TestPolicyCompatibility` | 同一 Snapshot 下 mock_vlm / mock_agent / greedy 均通过 Validator，输出无控制字段 | 已测试 |
| F Isaac 真实闭环 | 本文 §3 | 12 步真实运动、每次决策→执行→融合→重规划；Session 与 link_report 一致 | 已运行 |
| G GT 隔离 | `test_m3_2_2_loop.py::TestGroundTruthIsolation`、`test_m3_2_2_snapshot.py` GT 守卫 | 新模块文本扫描 0 命中；`ScanContext.gt_present=False`；Session 目录无 GT 文件 | 已测试 |
| H 性能 | 本文 §5 + `TestPerformance` | snapshot 6.7–7.4 ms / ~104 KB（合成）；真实 432 KB/步；env 2.58 M 体素 7.5 ms | 已测试/已测量 |

## 3. Isaac 真实闭环证据

### 3.1 mock_vlm 12 步（`runs/m3_2_2/m3_2_2_mock12b_20261117_232020`）

终止：`STOP_BUDGET`（reason: max_steps reached; StopGuard evaluated with remaining_steps=0；`stop_status=STOP_BUDGET`、`allowed=false`、`budget_exhausted` 与 `not_completion` 同时成立）。  
地图终态：`surface=3914, done=2113, frontier=1801, free=11690, est_coverage=0.5399, frames=13, regions 48（45 unresolved / 3 unknown）`。  
wall：500.245 s（≈41.7 s/步，主要成本为 Isaac 物理推进，与 M2-B4 一致）。

| step | action | candidate | status | pos_err[m] | new_surface | map_v |
|---|---|---|---|---|---|---|
| 0 | SELECT_VIEW | gc_und_p_16_9_5_00_060_-0.08 | executed_ok | 0.0621 | 546 | 1→2 |
| 1 | SELECT_VIEW | gc_rel_p_18_9_7_00_060_-0.08 | executed_ok | 0.1114 | 811 | 2→3 |
| 2 | REVISIT_REGION | gc_pool_m2b1_section_x-0.55_s-1 | executed_ok | 0.0485 | 246 | 3→4 |
| 3 | REVISIT_REGION | gc_pool_m2b1_t0_under_low_r1.45_a01_d-0.10 | executed_ok | 0.1649 | 346 | 4→5 |
| 4 | SELECT_VIEW | gc_rel_p_19_9_7_00_060_-0.08 | executed_ok | 0.0152 | 314 | 5→6 |
| 5 | SELECT_VIEW | gc_rel_p_19_9_7_00_060_-0.08 | executed_ok | 0.0760 | 69 | 6→7 |
| 6 | SELECT_VIEW | gc_rel_p_19_9_7_00_045_-0.08 | executed_ok | 0.0061 | 81 | 7→8 |
| 7 | SELECT_VIEW | gc_rel_p_16_10_5_00_060_-0.08 | executed_ok | 0.0603 | 159 | 8→9 |
| 8 | REVISIT_REGION | gc_pool_m2b1_t1_high_r1.15_a02_d+0.26 | executed_ok | 0.0453 | 203 | 9→10 |
| 9 | REVISIT_REGION | gc_pool_m2b1_section_x+0.00_s-1 | executed_ok | 0.0678 | 68 | 10→11 |
| 10 | REVISIT_REGION | gc_pool_m2b1_section_x-0.55_s-1 | executed_ok | 0.0882 | 164 | 11→12 |
| 11 | SELECT_VIEW | gc_pool_m2b1_t10_high_r1.45_a01_d+0.26 | executed_ok | 0.0802 | 147 | 12→13 |

- 每次决策 `validation_ok=true`，`validation_issues=[]`；`based_on_map_version` 与 Snapshot `map_version` 逐步一致（见 `m3_2_2_loop.json` steps）。
- 5 次 `REVISIT_REGION` 均由「可靠性缺陷」分支触发，说明质量证据确实进入了决策，而非只看 frontier。
- `session_link_report.json`：`{"checked": 12, "ok": true}`；每个 step 的 world_state / snapshot / decision / execution / candidates / metrics 均可解析。

### 3.2 mock_agent 12 步（`runs/m3_2_2/m3_2_2_mockagent12_20261117_232908`）

终止 `STOP_BUDGET`；`surface=2977, done=1063, est=0.3571`；wall 259.971 s；12 步中 11 次 `executed_ok`、第 3 步 `execution_failed`（未被重复选中）。  
策略桥接路径有 5 步出现「primary decision rejected → fallback greedy_over_snapshot accepted」——MockGlobalAgent 的旧决策在 v2 契约下被拒（如 REVISIT 目标 patch 不在可见截断集），回落策略被 Validator 接受后执行；本轮已把拒绝码写入 `StepRecord.notes`（`primary_rejected:<codes>`）以便追溯。  
结论：三策略可共用同一 Snapshot/Validator/Executor；桥接策略质量低于原生 mock_vlm（预期，见 EXPERIMENT 之外的诚实说明）。

### 3.3 附件 3 步（`runs/m3_2_2/m3_2_2_attach3b_20261117_233916`）

3 步 × 7 类 = 21 PNG（1.75 MB）：`rgb`（30–116 KB，真实 320×240 帧）、`depth`、`pointcloud_views`、`completeness_heatmap`、`reliability_heatmap`、`environment_topdown`、`candidate_distribution`。  
每张图标题含 `map_version / evidence_version / snapshot_id / step / utc`；快照 `attachments` 记录 `kind, path(相对), width, height`。人工读图确认：RGB 不再是占位符；completeness 热力图落在机身 patch 质心（x 0.4–0.8、y ±0.1、z 0.47–0.67），颜色 0–1 可辨。

## 4. StopGuard 真接线证据

- 预算路径：第 13 次评估以 `remaining_steps=0` 调用 `StopGuard.evaluate(..., budget_exhausted=True)`，返回 `STOP_BUDGET / allowed=False / reasons=["budget_exhausted","not_completion"]`，与「预算耗尽 ≠ 完成」的契约一致（审计 G11 修复）。
- 失败路径（早期 9 步 run）：连续 2 次真实运动失败触发 `STOP_EXECUTION_FAILURE`，`metrics_used` 为真实值（completeness 0.367、reliability 0.354、unreliable_patch_fraction 0.741），不是空值占位。
- `m3_2_2_loop.json.stop_reports` 逐 step 记录 guard 状态；`STOP_ERROR/STOP_UNCERTAIN` 路径不再静默绕过 guard。

## 5. 性能与存储

| 指标 | 实测 |
|---|---|
| Snapshot 构建（合成 48×36，104 个候选预算） | 6.7–7.4 ms；约 104 KB JSON |
| Snapshot 构建（真实 12 步，48 候选截断） | 约 432 KB/步（含 24 patch、48 候选、8 历史） |
| Candidates 段 | 约 313 KB/步（72 生成 / 48 进 snapshot） |
| WorldState | 约 30 KB/步 |
| Session 总量（12 步，无附件） | 75 文件 / 9.29 MB（mock_vlm）、9.24 MB（mock_agent） |
| Session 总量（3 步 + 7 附件/步） | 21 文件 / 2.31 MB（另附件 1.75 MB 在 episode 目录） |
| 环境层快照 | 2.58 M 体素 7.5 ms，export 60 ms，restore 40 ms |
| 闭环 wall（12 步） | 500 s（mock_vlm）/ 260 s（mock_agent），主要成本为物理推进 |
| 全量测试 | 686 用例 64.8 s；M3-2.2 子集 184 用例 24.5 s |

## 6. GT 隔离证据

1. `ScanContext.gt_present=False`，且 `validate_context` 拒绝 True；v2 Snapshot 无任何 `ground_truth`/`gt_*` 键（`FORBIDDEN_KEY_SUBSTRINGS` 守卫 + 快照键扫描）。
2. `tests/test_m3_2_2_loop.py::TestGroundTruthIsolation` 对本轮新增 13 个模块做文本扫描，除守卫自身声明外 0 命中。
3. 在线路径不 import `rgbd_recon.evaluation`；Session/episode 目录中无 GT mesh/点云文件（仅点云、体素、决策、图）。
4. 附件渲染只读 world/evidence/pool/sensor，不含 GT；本轮 GPU 帧来自 `SensorFrame.rgb/depth`（仿真观测），不是 GT 渲染。

## 7. 本轮修复的缺陷（均先失败后修复，未删改测试期望）

| # | 现象 | 根因 | 修复 |
|---|---|---|---|
| 1 | Isaac 0 步 `STOP_ERROR: name 'region_ids' is not defined` | `GlobalViewpointManager.generate` 使用未定义参数 | 新增 `region_ids` 形参与 `_region_lookup`，补 4 个 ViewpointManager 用例 |
| 2 | `TypeError: sequence item 0 ... ValidationIssue` | `scan_loop_v2` 把 `ValidationIssue` 当 str join | 改 `f"{issue.code}: {issue.message}"` |
| 3 | 每步 `STOP_UNCERTAIN: missing metric completeness_score` | patch-weighted 聚合 provenance=`aggregate.weighted.v1`，snapshot 无法归族 | `_AGGREGATE_FAMILY_BY_NAME` 补全 26 个指标名→族映射 |
| 4 | 同一候选被反复选中（4 次 rejected） | 循环不记录失败候选 | loop 追踪 `failed_candidates` 并注入 Snapshot；policy 过滤；Validator 新增 `candidate_known_failed` |
| 5 | 合法 SELECT_VIEW 被 executor 判 `target_patch_ids not in context` | v2 候选 patch 超出 Snapshot 截断集，桥接直接透传 | `v2_to_legacy_decision` 按可见 patch/frontier 投影，VERIFY 无 patch 降级 SELECT_VIEW |
| 6 | 附件 RGB 全为 `rgb_unavailable` | builder 只传结构 sensor_state，无原始帧 | `build(..., sensor_frame=, points_xyz=, env_points_xyz=)`；loop 注入当前帧与点云 |
| 7 | 热力图所有点堆在原点 | `PatchEvidence` 无几何；`str(PatchStatus.X)` 使排序全失效 | PatchEvidence 增 centroid/voxel_count/area/normal；`_patch_severity` 用 `.value`；状态输出用 `.value` |
| 8 | `session_dir` 打印 bound method、`decision_ids` 为空 | `session.root` 是方法；decisions 未 append | 兼容调用 root()；补 `decisions.append` |
| 9 | 配置阈值不生效 | runner 直接 `StopGuardConfig()` 硬编码 | 新增 `_stop_guard_config()` 从 YAML 段构造（审计「死配置」类问题） |

## 8. 未覆盖 / 已知限制（诚实清单）

1. **崩溃续跑未实现**：审计 G14（三重 EPISODE_END / 无恢复）只做到「Session 逐步落盘 + link_report 可校验」，loop 重启续跑未实现。
2. **时间参数化轨迹未做**：MotionBackend 仅规划→执行，trajectory 字段保持 None（按任务书范围）。
3. **24 步未跑**：M3-2.1 已证第 13 步起底盘失败属上游运动链限制；本批 12 步为任务书要求。
4. **附件图坐标范围**：heatmap 只画 Snapshot 截断后的 24 patch，不是全图；标题已写明 `24 scored`。
5. **mock_agent 桥接**：5/12 步依赖 fallback，说明旧 MockGlobalAgent 语义与 v2 契约存在系统性缺口（REVISIT patch 可见性、pose-only 候选），需在下一批以原生 snapshot policy 重写而非桥接。
6. **单次运行波动**：12 步单次结果（500 s、est 0.54）无重复实验，不能当统计结论；复现需同 label 重跑。

## 9. 复现命令

```powershell
cd D:\isaac\embodied_ai
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -t .
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 12 --label m3_2_2_mock12
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_agent --max-steps 12 --label m3_2_2_mockagent12
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 3 --label m3_2_2_attach3 --attachments
```
