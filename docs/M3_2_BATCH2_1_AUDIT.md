# M3-2.1 审计：文档一致性、三指标口径与离线评价可用性

> 审计员：eval-auditor（task-13）｜只读审计，**未修改任何 .py / .yaml**，未启动 Isaac，只写本文件。
> 审计快照时间：2026-11-17 16:11–16:20（Windows 11，`D:\isaac\embodied_ai`）。
> 方法：读源码（带行号）、读 `runs/` 下的 JSON / NPZ、在 `D:\isaac\sim62\Scripts\python.exe`（3.12.10）里用 trimesh 4.11.1 / scipy 1.17.0 独立复算；跑了一次 Batch2 单测子集（离线，15.5 s）。
> 口径规矩：**每条结论先给判断，再给 file:line 证据**；文中的「实测」一律指本审计自己算出来的数，不是引用别人报告里的数。

---

## 0. 审计边界与方法

### 0.1 审计对象（快照哈希）

| 文件 | 总行 | 非空行 | SHA256 前 16 位 | mtime |
| --- | --- | --- | --- | --- |
| `agent_harness/candidates.py` | 944 | 869 | `5D467C630F6D2695` | 2026-11-17 16:12:20 |
| `agent_harness/harness.py` | 624 | — | `418BE7D72E5DA555` | 2026-11-16 21:0x |
| `agent_harness/policies.py` | 1126 | 972 | `FEB24DB865E5EBCA` | 2026-11-16 20:04:49 |
| `agent_harness/scan_loop.py` | 704 | 653 | `881C446A9CA25C0A` | 2026-11-16 20:12:59 |
| `agent_harness/stop_guard.py` | 620 | 529 | `EFE8FC6550BAC83B` | 2026-11-16 20:02:49 |
| `agent_harness/executor.py` | 597 | 549 | `4E055181AE6AC750` | 2026-11-16 20:35:40 |
| `agent_harness/motion_wiring.py` | 513 | 473 | `7015CA1D264482D9` | 2026-11-16 20:35:14 |
| `scripts/run_m3_2_batch2_episode.py` | 251 | 216 | `A8A5ABCA302B4193` | 2026-11-17 16:12:29 |
| `scripts/compare_batch2_policies.py` | 423 | 378 | `E006D5F5E01885F7` | 2026-11-17 16:14:00 |
| `configs/m3_agent.yaml` | 155 | — | `6808A8E4DD241568` | 2026-11-16 20:07:34 |
| `runs/m3_2_batch2/compare12_final/compare_report.json` | — | — | `E9F76B91FF48DF7E` | 2026-11-17 16:14:04 |

项目**没有 git**（`Test-Path .git` = False），所以「改之前是什么样」只能靠本审计当场记录的大小/哈希/行数，不能事后 diff。

### 0.2 并发修改告警（读本文件前必须知道）

审计期间（16:12–16:14）**有其他协作者正在改代码并重跑产物**，本审计亲测到：

1. `agent_harness/candidates.py` 从 39,171 B / 918 总行 变为 41,204 B / 944 总行（16:12:20）。
2. `scripts/run_m3_2_batch2_episode.py` 于 16:12:29 修改（现 10,642 B）。
3. `scripts/compare_batch2_policies.py` 从 364 总行（本审计 16:12 前后读到的版本，SHA256 前缀 `56DDBDC59581528E`）变为 423 总行（16:14:00）。
4. `runs/m3_2_batch2/compare12_final/compare_report.json` 与 `figures/*.png` 于 **16:14:04 被重新生成**（三张 PNG 同一秒）。
5. 16:16:27 的进程快照显示：`python scripts/run_batch2_1_ablation.py --groups A,B,C,D`（父子两个进程）与 `run_m3_2_batch2_episode.py --label b21_b_shar…` 正在跑；`runs/m3_2_batch2_1/` 下已有 A 组产物（16:15:26）与 `ablation_runs.json`（16:15:30）。

因此本审计对**当前行号**负责，对「16:12 之前的行号」只能在注明快照后引用。凡涉及被改文件的结论，本文都写了两遍状态（旧 / 新）并附时间戳。**这一点本身也是审计结论**：Batch 2.1 的代码与产物处于活跃变更中，任何「文档 vs 实现一致」的判断都必须带快照时间，否则第二天就会失效。

### 0.3 不覆盖的内容

- 不评价 Isaac 侧运动链质量（见 `docs/M3_2_BATCH2_PHASE0_MOTION.md`）；
- 不评价策略好坏、不做新实验（A/B/C/D 消融在别人手里，16:16 仍在跑）；
- 不跑全量 450 单测（只跑了 Batch2 子集：`python -m unittest discover -s tests -p "test_m3_2_batch2*.py"` → `Ran 152 tests … OK`，15.535 s）。

---

## 1. 结论摘要（先看这 12 条）

1. **三个指标定义各自成立，代码层没有把哪个当另一个用**；但 `est_coverage` 与 `completeness_score` 共用同一套「26 方向掩码」机器，把它们当两条独立证据属于**结构性重复计数**（§3.4）。
2. **`completeness_curve.png` 的 y 轴标注错误在本审计期间被修好了**：旧版 `scripts/compare_batch2_policies.py:271` 确实是 `set_ylabel("GT surface coverage")`，当前 423 行版已改为 `:279` 的 `Completeness Score\n(evidence metric, not GT)`，`:283` 标题也声明 no GT。**任务书的判断成立，但只对 16:14:00 之前的快照成立**（§3.5）。
3. 曲线取值**仍然**来自 `completeness_score`（`:402`），任务书这一半也对；曲线还**差一步**：第 12 个点是 `map_version 12`，不是最终地图（§3.6）。
4. **`pool_share=0.0` 在当前代码里确实一个 Legacy 种子都不放**（`:439`、`:450`），任务书引用的 `:441-442 max(1, share)` 下限已不在当前快照；另有新回归测试钉住该语义（`tests/test_m3_2_batch2_1_pool_share.py:88-113`）（§4.2）。
5. **`by_source` 无法反推 Legacy 占比**：来源标签是按目标 patch 状态贴的（`:703-710`、`:820-840`），合并后又按来源优先级整体重排（`:493-500`）。用现有 12 步产物可以证明「至少 2 个 Legacy 种子被贴成 reliability_review」（34 > 32，§4.4）。
6. **不存在把 Legacy 重新塞回来的 fallback**：池生成异常只记 `pool_error` 并把份额让给几何种子（`:444-446`、`:450-451`）。
7. GT 采样缓存与 GT mesh **完全对齐**（8000 点全部落在网格上，最大距离 2e-06 m），但它**没有 seed、没有元数据、不校验 mesh/lift/数量**（`:88-95`）；缓存曾被删掉重建，导致同一份 4190 点云在两份报告里 @4cm 覆盖 0.994 与 0.9925（§5.3）。
8. surface npz **单位是米**、z 从 0.45 起，与 `--gt-lift 0.45` 对齐；键名 `points` / `map_version`（§5.4）。
9. **4 cm 覆盖的饱和是结构性的**：用 300k 稠密采样 + 2 cm 体素做「理想重建」，@2cm 与 @4cm 就已经是 **100.0%**，@1cm 上限 51–52%（§8.1）。
10. **报告缺一个方向**：现有脚本只算 GT→重建（recall），不算重建→GT（precision）。实测 mock precision 中位 8.61 mm / p90 21.1 mm / **max 50.8 mm**，legacy 6.42 / 13.87 / 29.5 mm（§8.4）。
11. **StopGuard 在这两条 12 步轨迹里从未被调用**——报告 §5 写「评估过，但从未 `allowed=True`」不成立：12 步全是 `SELECT_VIEW`，无任何 `stop_report`，而 `stop_guard.evaluate` 的唯一调用点在 `agent_harness/executor.py:398`（只有 `STOP_PROPOSED` 才走到）（§2.2）。
12. 文档行数口径：`Measure-Object -Line` **不数空行**，所以实现文档里 5/8 个文件的数字与非空行数**精确相等**；3 个文件因 11-17 的改动漂移（candidates 833→869、run 脚本 206→216、compare 脚本 281→378）。文件数「7 个」却列了 8 行（§2.4）。

---

## 2. Q1：文档描述 vs 代码实际

### 2.1 偏差表

| # | 文档位置 | 文档说法 | 实际（带证据） | 严重度 |
| --- | --- | --- | --- | --- |
| 1 | `docs/M3_2_BATCH2_EXPERIMENT_REPORT.md:197` | StopGuard「是（评估过，但从未 `allowed=True`）」 | **从未被调用**：两 run 的 `batch2_loop.json` 12 步全 `SELECT_VIEW`、无 `stop_report`；`evaluate()` 唯一调用点 `agent_harness/executor.py:398`，只在 `STOP_PROPOSED` 分支 | 高（把「没用上」写成「用过但拒了」） |
| 2 | `docs/M3_2_BATCH2_DESIGN.md:189` | StopGuard「⚠️ 只在预算终止路径触发」 | **正好反了**：预算路径 `agent_harness/scan_loop.py:388-393` 直接发 `STOP_BUDGET`，不碰 StopGuard；`budget_exhausted=False` 是硬编码（`scan_loop.py:444`），所以 `stop_guard.py:96-101` 的「规则 1」在闭环里是死代码 | 高 |
| 3 | `docs/M3_2_BATCH2_IMPLEMENTATION.md:9` | 「新增文件（7 个）」 | 表里列了 **8** 行（`:13-20`：candidates / motion_wiring / executor / scan_loop / policies / stop_guard / run 脚本 / compare 脚本） | 低 |
| 4 | `docs/M3_2_BATCH2_IMPLEMENTATION.md:4` | 「行数为 `Measure-Object -Line` 实测，**包含空行与注释**」 | `Measure-Object -Line` **不含空行**。实测非空行：motion_wiring 473 / executor 549 / scan_loop 653 / policies 972 / stop_guard 529 —— 与文档 5 个数字**逐一对上**；因此口径是「非空行」，文档这句自我描述写错了 | 中（口径描述错，数字对） |
| 5 | 同表 `:13` / `:19` / `:20` | candidates 833、run 脚本 206、compare 脚本 281 | 当前非空行 869 / 216 / 378 —— 三个文件都在 2026-11-17 16:12–16:14 被改过（`candidates.py` 由 918 总行变 944 总行），文档没回填 | 中（文档已过期，非原始错误） |
| 6 | `configs/m3_agent.yaml:111-116`、`:120-130` | 用 YAML 配 `motion_backend.max_position_error_m: 0.10`、`stop_guard` 七阈值 | **死配置**：`scripts/run_m3_2_batch2_episode.py:174` 直接 `HonestExecutionConfig()`（默认硬门 **0.20**、严格 0.10，`agent_harness/motion_wiring.py:264-265`），`:175` 直接 `StopGuardConfig()`（默认值，`stop_guard.py:86-141`），两处都不读 YAML | 高（改配置不生效，且 0.10 会被误读成硬门） |
| 7 | `docs/M3_2_BATCH2_DESIGN.md:198-205` | 「新增 5 段，默认零侵入（`enabled: false`）」 | YAML 实际 `stop_guard.enabled: true`（`:121`）、`decision_logging.enabled: true`（`:143`）；只有 candidate_provider / motion_backend / decision_loop 是 false。另外 `run_m3_2_batch2_episode.py:93-96` 会强制打开 evidence / decision_loop / candidate_provider，所以「零侵入」只在**不跑这个脚本**时成立 | 中 |
| 8 | `docs/M3_2_BATCH2_EXPERIMENT_REPORT.md:63-70` | 每次运行写 `episode.json` / `run_config.json` | 两个 episode 根目录下**只有** `batch2_loop.json`（142,664 B / 142,348 B）+ `decisions/`；`episode.json` 是 `scripts/run_m2b3_episode.py` 的产物，本入口 `:219` 不写 | 中 |
| 9 | `docs/M3_2_BATCH2_DESIGN.md:189` | 「候选每步 72、feasible 30–41/72」 | 实测 12 步 mock feasible = 41,35,30,37,35,39,29,36,37,**18**,26,34；legacy = 41,37,30,**44**,39,35,37,35,38,38,33,39 → 合并区间 **18–44**，不是 30–41 | 低（数字不准） |
| 10 | `docs/M3_2_BATCH2_IMPLEMENTATION.md:96-106` | 上游缺陷：「`feasibility._coarse_arm_points` 调 `chain.fk_frames` 而 `UrdfChain` 无该方法」 | 代码事实对（`m2b/nbv/feasibility.py:103` 调，`rgbd_recon/robot/urdf_chain.py` 无该方法），但**后果被低估**：`:102-106` 用 `try/except AttributeError` **静默退化**成「只有腕部 1 个点」做臂-图碰撞检查，于是 `arm_collision` 几乎不可能触发（第 1 轮诊断里 0 次，只有 `camera_too_close` 6 次 + `arm_motion_too_large` 1 次） | 中（是「静默降级」，不是「一调就崩」） |
| 11 | `docs/M3_2_BATCH2_EXPERIMENT_REPORT.md:197` | 测试「44 用例」 | `tests/test_m3_2_batch2_stop_guard.py` 实测 **44** ✓ | 一致 |
| 12 | `docs/M3_2_BATCH2_IMPLEMENTATION.md:22-23` | 「5 文件 1,764 行，6+8+10+43+44 = 111 用例」 | 非空行 193+243+127+741+460 = **1,764** ✓；单文件用例 6/8/10/43/44 = **111** ✓（本审计逐个文件跑过，全绿） | 一致 |

### 2.2 三条硬偏差详解

**(1) StopGuard 根本没上场。** `AgentScanLoop.run()` 只有在策略返回 `STOP_PROPOSED` 时才走 `executor` 的停止门（`agent_harness/scan_loop.py:427` → `agent_harness/executor.py:375-430`）；`budget_exhausted=False` 写死在 `scan_loop.py:444`，而预算耗尽在更早的 `scan_loop.py:388-393` 就已经 `break`。实测两条轨迹 12 步全 `SELECT_VIEW`，`step` 记录里连 `stop_report` 键都没有（`runs/m3_2_batch2/batch2_mock12b_20261116_211140/batch2_loop.json`）。报告 `:197` 的「评估过」与设计 `:189` 的「只在预算路径触发」合在一起正好把事实说反。

**(2) YAML 的 motion/stop 段是死配置。** `scripts/run_m3_2_batch2_episode.py:174-175` 用默认构造函数；`_harness_config()`（`:87-99`）只把 `reconstruction_evidence` / `decision_loop` / `candidate_provider` 三段塞进 HarnessConfig，**没有任何代码把 `sections["motion_backend"]` 或 `["stop_guard"]` 传给构造器**。后果：把 `max_position_error_m` 从 0.10 改成别的值、或调 StopGuard 阈值，实验行为**一点都不变**。报告 `§4.4` 引用的 0.20 硬门来自 `motion_wiring.py:264`（代码默认），不是 YAML 的 0.10——这个数被两个地方同时写、含义不同，很容易在下一轮被误用。

**(3) episode 产物清单不实。** 报告 `:63-70` 声称四类产物，实际 episode 根只有 `batch2_loop.json`（`scripts/run_m3_2_batch2_episode.py:219` 是唯一的写盘点），`<label>_surface.npz` 落在 `runs/m3_2_batch2/` 而非 episode 目录（`:223-230`；实测 4 个 npz 全在该层）。`agent_memory/` 也在**项目根**（YAML `:17` `memory_root: agent_memory`），不在 episode 里——报告这一条按「每次运行写」读会让人去 episode 目录找，找不到。

### 2.3 核对一致的项（不只报坏消息）

1. 候选生成口径：72 / `max_seeds_per_target=12` / `max_feasibility_checks=48` / `fov 58.7` / `base_ring 1.15–1.45` / `pool_share 0.55` 与 `agent_harness/candidates.py:110-132` 完全一致；设计 `:103-122` 与实现 `:45-70` 的说法都对得上。
2. 可行性三元（`feasible is None` = `not_checked_budget`）与代码一致：`candidates.py:520`。
3. 设计引用的行号仍然准确：`m2b/nbv/candidates.py:55-69` 是 `_cluster_centres`（贪心空间聚类）；`m2b/nbv/view_pool.py:118-143` 是 `_add_extreme_targets`（用**当前**目标图 bbox 的极值补目标）。
4. 执行判定的两个阈值（0.20 硬门 / 0.10 仅标 `pose_accuracy_degraded`）与 `motion_wiring.py:389-422` 一致；实测 12 步最大位置误差 0.1884 m（mock）/0.1674 m（legacy），都落在「ok + degraded」区间，没有触发硬门——这也解释了 24 步跑为什么在第 13 步才因 ≥0.20 失败。

### 2.4 计数与行数口径（供后续回填文档）

| 文件 | 文档值 | 当前总行 | 当前非空行 | 判断 |
| --- | --- | --- | --- | --- |
| `agent_harness/candidates.py` | 833 | 944 | 869 | 漂移（文件 16:12:20 被改） |
| `agent_harness/motion_wiring.py` | 473 | 513 | 473 | **精确** |
| `agent_harness/executor.py` | 549 | 597 | 549 | **精确** |
| `agent_harness/scan_loop.py` | 653 | 704 | 653 | **精确** |
| `agent_harness/policies.py` | 972 | 1126 | 972 | **精确** |
| `agent_harness/stop_guard.py` | 529 | 620 | 529 | **精确** |
| `scripts/run_m3_2_batch2_episode.py` | 206 | 251 | 216 | 漂移（16:12:29 被改） |
| `scripts/compare_batch2_policies.py` | 281 | 423 | 378 | 漂移（16:14:00 被改） |

单测实测（`-m unittest tests.<file>`，逐个跑）：`test_m3_2_batch2_{candidates,executor,motion,policies,stop_guard}` = 6/8/10/43/44 = **111**；Batch2.1 新增 `{pool_share,evaluation,visualization}` = 6/25/10 = **41**；子集合计 **152**，全绿。

### 2.5 追加核对（逐条，含「文档对」的项）

| 文档说法 | 文档位置 | 代码事实 | 判断 |
| --- | --- | --- | --- |
| 候选源优先级 reliability → under_sampled → direction_gap → frontier → fallback | `DESIGN.md:103-122` | `agent_harness/candidates.py:703-710`（贴 source）+ `:724-778`（方向缺口/前沿/兜底目标的构造顺序） | 一致 |
| `max_seeds_per_target=12`、`max_candidates=72`、`max_score_cells=4096` | `DESIGN.md:110-115` | `candidates.py:110-115` | 一致 |
| 「池种子 + 几何种子双源，**去重**后统一排序」 | `DESIGN.md:116-120` | `candidates.py:452-453`（合并）+ `:493-500`（排序）+ `:570-576`（**只按 id 去重**） | 半对：去重是 id 级，不是位姿级 |
| executor 版本门 + 备选重试最多 2 个 | `DESIGN.md:146-154` | `agent_harness/executor.py:313-343`（`_alternative_candidates(limit=2)`）+ `:278-287`（`feasible is False` 判不可行） | 一致 |
| `IsaacPosePlanner` 用候选已验证的 base_pose，容差 5.5 rad / 0.15 m / 2° | `DESIGN.md:156-165` | `candidates.py:389-394`（候选侧 `FeasibilityConfig`）；执行侧另有 0.20 / 0.10 m（`motion_wiring.py:249-267`） | 一致（两套阈值不是同一件事） |
| StopGuard 7 指标、规则顺序、唯一 `allowed=True` | `DESIGN.md:167-173` | `stop_guard.py:67-75`、`:79-82`、`:523-525`；YAML 七值与代码默认逐项相同 | 一致（但**没接线**，§2.2） |
| 每轮 10 步调用链（观察→证据→池→上下文→校验→决策→计划执行→融合→计数→落盘） | `IMPLEMENTATION.md:45-70` | `scan_loop.py:399 / 400 / 406 / 407 / 421 / 427 / 435 / 448 / 462 / 470` 逐项对得上 | 一致 |
| 「只有 executed 才 update」 | `IMPLEMENTATION.md:60` | `scan_loop.py:448-450`（`if outcome.executed and fuse_after_execution`） | 一致 |
| 24 步都在第 13 步后连续失败 | `EXPERIMENT_REPORT.md:130-152` | `runs/m3_2_batch2/compare24/compare_report.json`：mock 16 步停、legacy 15 步停，`STOP_EXECUTION_FAILURE` | 一致（legacy 与 12 步同值，§6.4） |
| 报告 §2.3 的 by_source / feasible / unchecked 数字 | `EXPERIMENT_REPORT.md:115-127` | `round_001.json` 诊断：34/22/8/8、ok 41、camera_too_close 6、arm_motion_too_large 1、not_checked_budget 24 | 一致（41+6+1+24=72 ✓） |

---

## 3. Q2：`gt_coverage` / `est_coverage` / `completeness_score`

### 3.1 `gt_coverage`（离线、只在比较脚本里）

- 定义：把 GT 网格表面均匀采样 `GT_SAMPLES=8000` 点，对每个采样点找**最近的重建 SURFACE 体素中心**，统计距离 ≤ τ 的比例；τ ∈ {0.04, 0.02, 0.01} m（`scripts/compare_batch2_policies.py:36-40`）。
- 主字段 `coverage` = **τ=4 cm** 那一档（`:40`、`:183`）；`coverage_by_tolerance_m` 才给三档（`:179-181`，键名 `f"{tol:.2f}"` → `"0.04"/"0.02"/"0.01"`）。
- 脚本自己写了免责声明：这是「重建完整度代理」，**不是** M2-B4 的 `GT visible`，不可跨口径比较（`:190-194`）。
- GT 只在这里读（`from rgbd_recon.evaluation import load_reference_mesh`，`:168`）；在线侧 `ScanContext.gt_present` 恒 False（`agent_harness/scan_loop.py:326`）。

### 3.2 `est_coverage`（在线、地图内部）

- 定义：`n_done / n_surface`（`m2b/mapping/voxel_map.py:347-351`）；`n_done` = 既在 `state==SURFACE`、又被「≥2 个**方向上有区分**的观测」命中的体素（`:46-52` 的 `min_dirs=2` / `min_angle_deg`，`:182-184`、`:210`）。
- 语义：**地图自认为「已经看过两遍」的比例**，与真实覆盖率无固定关系。报告 `:172-183` 明确说了这一点。
- 它不进策略也不进完成判据：`agent_harness/completion.py:23-27` 明确拒绝把 `est_coverage` 当完成依据（只作 basis 披露，`:176-177`）。

### 3.3 `completeness_score`（在线、证据层）

- 定义：`0.4·direction_coverage + 0.4·sampling_adequacy + 0.2·(1 − boundary_fraction)`，剪到 [0,1]（`agent_harness/evidence/completeness.py:45-49`；权重来自 `CompletenessConfig` 默认 `(0.4,0.4,0.2)`）。
- 三个分量各自的含义与「降级」规则写在 `completeness.py:20-44`；聚合是**按 surface 体素数加权平均**（`:56-63`、`:562-585`）。
- **两个必须知道的降级事实**（这条比数字本身重要）：
  1. `sampling_adequacy` 在没有 per-patch 采样计数时会退化成 `clip(mean_obs_count / target_observations, 0, 1)`，并标 `DEGRADED`（`:340-349`）。实测第 1 步就是这条路：JSON 里 `availability: "degraded"`（`runs/m3_2_batch2/batch2_mock12b_20261116_211140/decisions/round_001.json`）。
  2. 但**总分不会因此变 DEGRADED**：`completeness.py:399-414` 组装总分时只在分量 `UNAVAILABLE` 时才放弃（`:389-397`），`DEGRADED` 的 0.4 权重照常计入；聚合层面 `:577` 的 `degraded` 只判断「是否覆盖了全部 surface 体素」，与分量降级无关。于是第 1 步总分 `0.276208` 被标成 `available`——**其中 40% 的权重来自降级代理量**。曲线用的就是这串数。
- 逐分量核对（round_001）：`direction_coverage=0.0664`、`sampling_adequacy=0.3333`（degraded）、`boundary_fraction=0.4184` → `0.4×0.0664 + 0.4×0.3333 + 0.2×0.5816 = 0.2762` ✓ 与 JSON 一致。

### 3.4 三者是否被混用

**代码层：没有混用。** 三条链路互不读取：

- `gt_coverage` 只在 `scripts/compare_batch2_policies.py`（离线），在线代码里没有 GT 读取；
- `est_coverage` 只从 `VoxelMap` 冒到 `map_summary`，被报告表格引用；
- `completeness_score` 只从证据层进 `ScanContext`，被 `MockGlobalAgent`（`agent_harness/policies.py:615-639`）和 `StopGuard`（`stop_guard.py:67-75`）消费。

**但有两处「事实上的混用」需要点名：**

1. **指标重复计数**：`est_coverage` 的 `n_done` 判据是「26 方向掩码里至少 2 个方向」（`m2b/mapping/voxel_map.py:46-52`、`:182-184`），而 `completeness_score` 的第一项 `direction_coverage` 是「26 方向掩码 OR 之后的 popcount / 26」（`agent_harness/evidence/completeness.py:20-24`）。两者吃的是**同一份掩码**，把「est_coverage 0.4804」与「completeness 0.5869」并列当两条独立进展证据，是重复计数。报告 `§0` 表格与 `§2.2` 表格并列了这两个数，读起来会以为是两件事。
2. **标注混用（图表层）**：见 §3.5。

### 3.5 `completeness_curve.png` 的 y 轴：两个时间点的状态

| 时间点 | 文件 | 事实 |
| --- | --- | --- |
| 16:12（旧版 364 总行，SHA 前缀 `56DDBDC5…`） | `scripts/compare_batch2_policies.py:271` | `axe.set_ylabel("GT surface coverage")` —— **任务书描述属实**；同函数 `:344`（旧行号）把 `curves[policy]` 填成 `[float(step["completeness_score"] or 0.0) …]`，即「标签写 GT、值来自 completeness」 |
| 16:14:00（现版 423 总行，SHA 前缀 `E006D5F5…`） | `:257-264` docstring、`:279`、`:283` | docstring 主动写明「y 轴以前写的 GT surface coverage 是错的」；`set_ylabel("Completeness Score\n(evidence metric, not GT)")`；标题 `per-step evidence completeness (online metric, no GT)`；`:416` 另出 `gt_coverage_compare.png` 专画 GT 覆盖 |

结论：**值确实来自 `completeness_score`（任务书这半句对），但标签已在审计期间被修正**。磁盘上的 `figures/completeness_curve.png` 是 16:14:04 重生成的，所以现在打开图看到的是新标签；旧图已被覆盖，无法再取证（这也是「没有 git / write-once 只对 run 目录生效」的代价）。

### 3.6 曲线还差一步，且 `None` 会被画成 0

- `:402` 逐 step 取的是 `round_NNN.json` 里 `context.evidence.completeness.aggregates.completeness_score.value`；而 `context.map_version` 是**该轮决策前**的版本（`agent_harness/scan_loop.py:310`）。实测：`round_001` 的 `context.map_version=1`、`map_version_after=2`；`round_012` 的 `context.map_version=12`、`map_version_after=13`。
- 所以曲线的第 12 个点（mock `0.586868`）描述的是 **map_version 12**，而报告 `§0` 的 `est_coverage 0.4804` / GT 覆盖 `0.9925` 是**跑完之后** map_version 13 的状态。把 0.5869 与 0.4804 放在同一段话里比较，会差一个融合帧。
- 另外 `float(step["completeness_score"] or 0.0)` 会把「证据缺失（None）」画成 0：缺一轮就会在曲线上留下一个假的谷底。当前两条轨迹没有缺轮，但这是潜在坑。

### 3.7 四个数字、四个分母：为什么不能横向比较

| 数字 | 定义式 | 分母 | 实测（mock） |
| --- | --- | --- | --- |
| `est_coverage` | `n_done / n_surface` | 4190 个 SURFACE 体素 | 0.480430（2013/4190） |
| `completeness_score` | 0.4·方向覆盖 + 0.4·采样充分 + 0.2·(1−边界比例) | patch 的 surface 体素（加权） | 0.586868（map_version 12） |
| GT 覆盖 @4 cm | `#{d ≤ 4 cm} / 8000` | 8000 个 GT 采样点 | 0.9925 |
| GT 覆盖 @1 cm | 同上，τ=1 cm | 8000 个 GT 采样点 | 0.456875 |

- `est_coverage` 与 `completeness_score` **同源**（同一张体素图的 26 方向掩码），只是重新分组 → 不能当两条独立证据（§3.4）。
- 体素数不能折成面积：`4190 × 0.04² = 1.676 m²` 只是**下界**（斜面上的一个体素覆盖的表面大于 `res²`），所以「体素数 × 格面积 ÷ 1.8464」这种换算是错的。
- 能横向比较的只有**同一指标跨策略**：GT@1cm 0.4569 vs 0.3533（+10.4 pp）、precision@1cm 56.0% vs 73.2%（−17.2 pp）。把 0.5869 与 0.4804 放在一句话里比大小，是拿两个分母做减法。

---

## 4. Q3：`pool_share` 的真实语义

### 4.1 代码路径（当前快照，`agent_harness/candidates.py`）

1. 配置默认：`use_legacy_view_pool=True`、`pool_share=0.55`（`:131-132`）。
2. 是否启用池：`legacy_enabled = use_legacy_view_pool and share_requested > 0.0`（`:439`）。
3. 份额取整：`share = int(round(share_requested * max_candidates)) if legacy_enabled else 0`（`:447-449`）。
4. 取池：`pool_used = pool_seeds[:share] if share > 0 else []`（`:450`）；几何种子补满：`geometry_used = seeds[: max(0, max_candidates - len(pool_used))]`（`:451`）；合并：`(pool_used + geometry_used)[:max_candidates]`（`:452-453`）。
5. 池内生成：`_legacy_pool_seeds()` 调 M2-B4 的 `generate_view_pool(target_map, LowAngleConfig(), CandidateConfig(max_candidates=max(60, 3×max_candidates)), env_map)`（`:780-800`），把每个池视图按「最近 patch 质心 ≤ 0.60 m」贴上 patch 状态标签，id 前缀 `gc_pool_`，`metadata.provider="legacy_view_pool"`（`:820-845`）。
6. 合并后统一排序 `(-SOURCE_PRIORITY, -predicted_gain, candidate_id)`（`:493-500`），**再**做可行性（`:525`）。
7. id 去重只在同 id 时加 `#2` 后缀（`:570-576`），不按位姿去重。

### 4.2 `pool_share=0.0` 到底放几个 Legacy 种子：**0 个**

- `:439` 的 `share_requested > 0.0` 直接把池关掉，`:450` 的 `if share > 0 else []` 保证不取；`:436-438` 的注释写得很直白：「`pool_share == 0` 必须意味着**一个** Legacy 种子都不放」。
- 任务书引用的 `max(1, share)` 下限在当前 944 行快照里**不存在**（全文只有 `max(1, int(cfg.azimuths))` 在 `:859`，与份额无关）。由于没有 git，本审计无法取回 16:12 前的正文比对，只能确认「当前已无该下限」。
- 新回归测试把语义钉死了：`tests/test_m3_2_batch2_1_pool_share.py:88-113` 用 `side_effect=AssertionError` 断言 share=0 时 **`_legacy_pool_seeds` 根本不被调用**，并断言 `legacy_pool_enabled False`、`legacy_pool_seeds_used 0`、`by_provenance` 里没有 `legacy_pool`。本审计实跑该文件：6 个用例全过。
- 另有旁证：`scripts/run_batch2_1_ablation.py:27-32` 的 A 组就是 `share=0.00`，16:15:26 已产出 A 组 episode（`runs/m3_2_batch2_1/b21_a_share00_20261117_161441`），说明 0 份额能端到端跑通。

### 4.3 预算分配（`max_candidates` 与份额的关系）

| 组 | `pool_share` | `max_candidates=72` 时池种子上限 | 几何种子预算 | 24 预算时（测试实测） |
| --- | --- | --- | --- | --- |
| A | 0.00 | 0 | 72 | 0 + 24 |
| B | 0.30 | `round(21.6)=22` | 50 | 7 + 17 |
| C | 0.55 | `round(39.6)=40` | 32 | 13 + 11 |
| D | 0.80 | `round(57.6)=58` | 14 | 19 + 5 |

（`int(round())` 用的是银行家舍入，份额正好落在 .5 时会取偶；测试用的是 24 预算，见 `tests/test_m3_2_batch2_1_pool_share.py:120-131`。）

### 4.4 为什么 `by_source` 的比例和份额对不上（四个机制）

1. **来源标签与「出身」无关**：池种子 100% 继承「最近 patch 的状态」当来源（`candidates.py:820-840`：unreliable / under_sampled / unexplored / frontier → `reliability_review` / `under_sampled_fill` / `direction_gap` / `frontier_expand`）；几何种子按它服务的目标贴来源（`:703-710`）。所以 `by_source` 只是「这些候选瞄准什么缺陷」，不是「从哪来」。
2. **合并后整体重排**：`:493-500` 把池种子和几何种子放在一起按来源优先级排，**份额只决定成员，不决定先后**；`:525` 的 48 个可行性预算按这个顺序花，于是高优先级来源（`reliability_review`）先被检查，低优先级来源的候选可能整批 `not_checked_budget`（`:520`）。
3. **截断顺序偏袒池**：合并时池在前、几何在后（`:452-453`），真到截断时被砍的是几何种子。
4. **去重只按 id**（`:570-576`）：池 id（`gc_pool_*`）与几何 id（`gc_<src3>_...`）不会撞，所以去重基本不改变比例；但几何种子之间可能撞 id → 加 `#2`。

**用现有 12 步产物可以证明「by_source 不是出身」**：C 组份额 40/32，几何种子最多 32 个；而第 1 轮诊断 `by_source = {reliability_review: 34, under_sampled_fill: 22, direction_gap: 8, frontier_expand: 8}`（`round_001.json` 的 `candidate_pool.diagnostics`）——`reliability_review` 有 **34 > 32**，所以**至少有 2 个 Legacy 池种子被贴成了 `reliability_review`**。反过来也成立：`under_sampled_fill=22` + `direction_gap=8` + `frontier_expand=8 = 38`，恰好能把「40 个池种子扣掉那 2 个」填满，说明这批池种子大多瞄准采样不足/方向缺口，而不是可靠性缺陷。

**另一条可能被忽略的「变相兜底」**：策略过滤条件是 `feasible is not False`（`agent_harness/policies.py:584`），即 `feasible=None`（没做可行性检查）**也算可选项**；`executor` 对显式 `candidate_id` 直接执行，不要求 `feasible is True`（`agent_harness/executor.py:432-466`）。实测 mock 的 12 步里有 **4 步**选中的是 `feasible=None` 的同一个候选 `gc_fro_p_17_9_6_00_045_-0.08`（步骤 5/7/10/11）。也就是说 48 的可行性预算只是「检查预算」，不是「可选门槛」。

### 4.5 是否存在 fallback 把 Legacy 重新引入：**没有**

- 池生成异常：`try/except Exception`（`:441-446`）只把 `pool_seeds=[]` 并记 `pool_error`，随后 `:450-451` 由几何种子补满整份预算。异常路径有测试：`tests/test_m3_2_batch2_1_pool_share.py:149-170`（`RuntimeError("pool exploded")` → `legacy_pool_seeds_used 0`、`geometry_seeds_used > 0`）。
- 池为空（例如 `generate_view_pool` 返回空）：返回 `[]` → 有效份额 0，不伪造种子（测试 `:133-138` 用 3 个池种子验证份额缩水而不是补齐）。
- 唯一「重新引入」的路径是**反过来的**：份额 > 0 但池给不出足够种子时，`geometry_used` 会吃满剩余预算（`:450-451`）。这会把实际比例推向几何侧，诊断字段 `pool_share_effective` 如实报告（`:630-633`）。

### 4.6 现有产物无法回溯出身（这是当前最大的评价缺口）

- 12 步产物的 `candidate_pool.diagnostics` 只有 17 个键：`by_source`、`feasibility_reasons`、`seed_count`、`target_count`、`feasible_count`、`infeasible_count`、`unchecked_count`、`feasibility_checks`、`fov_deg`、`grid_available`、`patch_geometry_available`、`score_cells_cap`、`start_pose_available`、`free_unknown_boundary_points`、`schema_version` 等——**没有** `by_provenance` / `pool_share_requested` / `legacy_pool_seeds_used`（这些是 16:12:20 那次改动才加的，`:630-638`）。
- 所以对**已发生的** 12 步实验，只能靠 candidate_id 前缀反推：mock 的 12 次选择里，`gc_pool_*` 有 **5 次**（步骤 1、2、6、8、9），`gc_rel_*`/`gc_fro_*` 有 7 次——即池种子占候选池 56%，却只占实际选择 42%。这个差距是真的（策略按增益/可靠性选，不按出身选），但**没有一行落盘证据能直接证明**，只能靠 id 命名推断。
- 正在跑的 A/B/C/D 会第一次带上 `by_provenance` 与 `legacy_pool_seeds_used`，届时才有「份额 → 池规模 → 选择比例」的完整三元组。本审计**不预判**其结果（16:16 时 B 组还在跑）。

### 4.7 12 步实际选择（mock，靠 id 前缀反推出身）

| step | `candidate_id`（截断） | `feasible` | `candidate_source` | 出身（按 id 推断） |
| --- | --- | --- | --- | --- |
| 1 | `gc_pool_m2b1_section_x+0.00_s-1` | True | reliability_review | **legacy_pool** |
| 2 | `gc_pool_m2b1_section_x+0.00_s+1` | True | reliability_review | **legacy_pool** |
| 3 | `gc_rel_p_17_9_7_00_045_-0.08` | True | reliability_review | evidence_geometry |
| 4 | `gc_rel_p_18_9_7_00_060_-0.08` | True | reliability_review | evidence_geometry |
| 5 | `gc_fro_p_17_9_6_00_045_-0.08` | **None** | frontier_expand | evidence_geometry |
| 6 | `gc_pool_m2b1_t7_high_r1.45_a00_d+0.26` | True | reliability_review | **legacy_pool** |
| 7 | 同 step 5 | **None** | frontier_expand | evidence_geometry |
| 8 | `gc_pool_m2b1_overview_a04_d-0.12` | True | reliability_review | **legacy_pool** |
| 9 | `gc_pool_m2b1_t0_high_r1.45_a02_d+0.26` | True | reliability_review | **legacy_pool** |
| 10 | 同 step 5 | **None** | frontier_expand | evidence_geometry |
| 11 | 同 step 5 | **None** | frontier_expand | evidence_geometry |
| 12 | `gc_rel_p_17_9_5_00_045_-0.08` | True | reliability_review | evidence_geometry |

统计：池出身 **5/12（42%）**，几何 7/12；`feasible=None` 被选中 **4/12**（且是**同一个** id 重复选 4 次）；12 次执行全部 `executed_ok`。三条读法：
1. 池占候选 **56%**、占实际选择 **42%** → 池种子的增益/优先级在排序里输给几何种子（不是因为不可行，前 5 个池候选都是 `feasible=True`）。
2. 「同一个未检查候选连选 4 次」说明策略侧的去重/多样性不足（`policies.py:673-690` 的 utility 只在增益变化时才换人），与份额无关，但会直接影响「每步新增表面」。
3. 这些 `feasible=None` 的执行都成功了 → 48 的预算确实只是检查预算（§4.4 末段）。

---

## 5. Q4：GT 采样缓存与 surface npz

### 5.1 GT 网格（`assets/aircraft_fuselage_s3_gt.obj`）

- 顶点 56,169 / 面 112,450；面积 **1.846423 m²**；`is_watertight=False`；lift 0.45 后 bbox = `[-0.8592,-0.135,0.45] .. [0.8592,0.135,0.7154]`，extent `[1.7183, 0.2699, 0.2654]` m。
- **面片绕向不一致**：面法向与「径向朝外」的夹角余弦均值只有 **+0.056**，朝外 56.3% / 朝内 43.7%。这直接影响 §7 的「不可用清单」。

### 5.2 `runs/m3_2_batch2/gt_samples_8000.npy`

- shape `(8000, 3)`、float64、无重复行；bbox `[-0.8574,-0.1343,0.4501] .. [0.8592,0.1350,0.7153]`，与 GT（lift 0.45）一致。
- **对齐验证**：8000 个采样点到 GT 网格的最近距离 mean 0 / median 0 / **max 2e-06 m** → 缓存与 mesh **完全对齐**，没有坐标平移/缩放/单位错误。
- mtime 2026-11-16 21:30:09，SHA 前缀 `86E5E7548F81F216`，192,128 B。

### 5.3 缓存机制的三个缺陷（都已造成过实际后果）

1. **无 seed**：`_cached_gt_samples()` 用 `mesh.sample(GT_SAMPLES, return_index=True)`（`:92`），trimesh 默认无种子 → 每次重建缓存都换一批点。
2. **无元数据 / 不校验**：`:90-91` 存在即 `np.load`，不校验 mesh 路径、lift、点数、范围；换个 GT 或换 lift 仍会复用旧缓存（会静默错位）。
3. **实测后果**：同一份 4190 点云，`runs/m3_2_batch2/compare_mock12b/compare_report.json`（21:20:24）给 GT@4cm = **0.9940**，`compare12_final`（21:30:56，16:14:04 重生成）给 **0.9925**；两份报告之间 `gt_samples_8000.npy` 的 mtime 是 21:30:09——**缓存被删掉重新采样过**。这不是脚本 bug，是「可比性」被破坏：报告里没有缓存哈希，读者无从知道两次对比用的是不是同一批 GT 点。
4. 附带一个真实风险：`scripts/compare_batch2_policies.py:58-69` 找不到 episode 内 npz 时会去父目录 `glob("*{token}*surface*.npz")` 再 `glob("*surface*.npz")` 兜底并取 `sorted()[-1]`。`runs/m3_2_batch2/` 里同时有 `mock12b_surface.npz` 与 `mock24_surface.npz`，若某次 label 是 `mock12` 而 episode 目录没存 npz，`*mock12*surface*.npz` 会命中 `mock12b_surface.npz`（字符串 `mock12b` 包含 `mock12`），**静默拿错点云**。当前两条对比用的 label 是 `mock12b`/`legacy12b`，没踩到，但这是随时会踩的坑。

### 5.4 surface npz（`runs/m3_2_batch2/{mock12b,legacy12b}_surface.npz`）

| 文件 | 键 | shape / dtype | bbox | `map_version` |
| --- | --- | --- | --- | --- |
| `mock12b_surface.npz` | `points`, `map_version` | (4190, 3) float64 | `[-0.85,-0.15,0.45] .. [0.87,0.15,0.73]` | 13 |
| `legacy12b_surface.npz` | `points`, `map_version` | (2562, 3) float64 | `[-0.85,-0.13,0.45] .. [0.87,0.13,0.71]` | 13 |

- 单位**米**；z 下界正好 0.45，与 `--gt-lift 0.45` 对齐；上界比 GT 高 1.5 cm（2 cm 体素 + 深度噪声），属预期。
- 写入点：`scripts/run_m3_2_batch2_episode.py:223-230`，取的是 `harness.belief.target_map.surface_points()`（`m2b/mapping/voxel_map.py:357-359`），即**SURFACE 体素中心**——不是原始点、不是网格顶点。所有「重建→GT」的距离都从体素中心算起，天然带 ±1 cm 量级的量化台阶。
- 读取键的顺序是「先找 `surface_points`，没有再取第一个键」（`compare_batch2_policies.py:214`、`:398`），所以 `points` 键能读对；但如果将来有人存了多数组，这里会静默取错。

### 5.5 同一份点云、三份报告（数字漂移的直接证据）

| 报告 | 生成时间 | mock @4 / @2 / @1 cm | legacy @4 / @2 / @1 cm | 备注 |
| --- | --- | --- | --- | --- |
| `runs/m3_2_batch2/compare12/compare_report.json` | 21:30 前 | `None` | `None` | 两条 run 都没带 `--save-map`，脚本静默降级（`:395-401`），地图统计仍有值 |
| `runs/m3_2_batch2/compare_mock12b/compare_report.json` | 2026-11-16 21:20:24 | **0.9940 / 0.948375 / 0.462125** | — | 用旧缓存 |
| `runs/m3_2_batch2/compare12_final/compare_report.json` | 2026-11-16 21:30:56（16:14:04 重生成） | **0.9925 / 0.94575 / 0.456875** | 0.8955 / 0.770125 / 0.35325 | `gt_samples_8000.npy` 的 mtime 21:30:09 落在两次之间 |
| `runs/m3_2_batch2/compare24/compare_report.json` | 21:30:58 | 0.9925 / 0.946375 / 0.460625 | 0.8955 / 0.770125 / 0.35325 | mock `n_surface=4218`（不是 4190） |

读法：mock 的那份 4190 点云在 16 分钟内出现了两套数（@1cm 0.4621 → 0.4569，差 0.5 pp）。差值的量级与 §6.3 的 1 cm 抽样 std（0.7 pp）同量级，**所以它不是 bug，但也说明「报告里的 1 cm 数字精确到小数点后 4 位」是虚假精度**。真正要修的是缓存的可追溯性（seed + 哈希入盘），不是数字本身。

---

## 6. Q5：现有评价脚本的容差、采样与字段命名

### 6.1 容差与采样

- 容差 `COVERAGE_TOLERANCES_M = (0.04, 0.02, 0.01)`（`:39`），主口径取第一项 0.04（`:40`）。三档同时算，键名 `"0.04"/"0.02"/"0.01"`（`:180`）。
- GT 采样 8000（`:38`）：在 1.8464 m² 上平均每点覆盖 ~2.3e-4 m²，**点间距约 15 mm**。这已经与 1 cm 档同量级，所以 1 cm 那档本身带采样噪声（§6.3 量化）。

### 6.2 字段命名一致性（JSON vs 图 vs 报告）

| JSON 字段 | 图/报告里的说法 | 判断 |
| --- | --- | --- |
| `gt_coverage.coverage` | 报告 `§0`「GT@4cm」 | 名字没带容差，容易读成「无容差覆盖率」；值确实是 4 cm 档（`:40`、`:183`） |
| `gt_coverage.coverage_by_tolerance_m` | 图例「GT coverage @4 cm/@2 cm/@1 cm」 | **一致**（`:325` 用 `f"GT coverage @{tol*100:.0f} cm"`） |
| `gt_coverage.distance_median_m` / `distance_p90_m` | 报告「中位误差 / p90」 | **方向缺失**：只算 GT→重建（`:177-178`），不是双向 |
| （无） | 报告没有 precision 字段 | **缺一个方向**（§8.4） |
| `decision_latency_mean_s` / `max` | 报告「决策延迟」 | **名不副实**：取的是每步 `wall_time_s`（`:136`、`:228-229`），含物理推进与运动（`:180` docstring 自己承认），不是纯决策耗时 |
| `selected_sources` | 报告「候选来源分布」 | **有 bug**：`:234-237` 用 `str(source)` 做键、再用 `r["selected_source"] == source` 计数；legacy 全是 `None` → 键 `"None"` 但计数比的是字符串 → 结果为 `{"None": 0}`，**12 步全落空却显示 0**，且各桶之和不等于 `steps_run` |
| `collision_count` | 表格「collision 未统计」 | 恒 `None`，有 note 说明（`:249-253`），**一致** |
| `motion_failure_rate` | 报告「失败率 0.0」 | **一致**（`:201`、`:224`）；口径是「outcome 不在 {executed_ok, stop_approved}」，不是物理碰撞 |
| `final_map.est_coverage` | 报告 `§0`「est_coverage」 | **一致**（`:238-241`） |

### 6.3 采样噪声实测（这是「数字能差多少」的硬约束）

用 10 个 seed 重采样 GT（每次 8000 点），对同一份重建点云计算覆盖：

| 点云 | @4 cm（均值±std） | @2 cm | @1 cm |
| --- | --- | --- | --- |
| mock12b (4190) | 0.9934 ± 0.0007 | 0.9462 ± 0.0021 | 0.4603 ± 0.0070 |
| legacy12b (2562) | 0.8825 ± 0.0034 | 0.7570 ± 0.0052 | 0.3507 ± 0.0071 |

- 报告里的值：mock `0.9925 / 0.94575 / 0.456875`、legacy `0.8955 / 0.770125 / 0.35325`。
- mock 三档都在 1σ 内；**legacy @4cm 的 0.8955 偏离均值 0.8825 约 3.8σ（+1.3 pp）** —— 这正是「缓存只有一次抽样」的直接代价：两策略的 @4cm 差距被这一抽样**低估了约 1.4 pp**（报告的 9.7 pp vs 10 次重采样的 11.1 pp）。
- 1 cm 档的抽样 std ≈ 0.7 pp，且 8000 点的间距（15 mm）与 1 cm 同量级，所以 1 cm 档只能看到「百分位级」差异，不能拿 0.1 pp 说事。

### 6.4 24 步数据对 legacy 没有增量

`runs/m3_2_batch2/compare24/compare_report.json`（21:30:58）：legacy 15 步 `STOP_EXECUTION_FAILURE`，但 `n_surface=2562`、`est_coverage=0.41881`、GT `0.8955 / 0.770125 / 0.35325` —— 与 12 步**逐值相同**（第 13 步起没有新融合帧）。而报告 `§3` 把 24 步当独立一组数据展示；对 legacy 而言它不提供任何新信息（只提供了「第 13 步起运动失败」这一条）。mock 24 步 `n_surface=4218`、`est=0.48957`、GT@2cm 0.946375，@4cm 仍 0.9925（与 12 步同档，也在噪声内）。

### 6.5 `compare_report.json` 的实际结构（下游消费者需要知道）

- 顶层：`gt`（绝对路径字符串）、`gt_lift_m`、`episodes`（数组，每项 `{summary, steps}`）。
- `summary`（26 个键）：`episode_id` / `policy` / `steps_run` / `max_steps` / `stop_code` / `stop_reasons` / `motion_failure_rate` / `executed_ok` / `mean_position_error_m` / `max_position_error_m` / `decision_latency_mean_s` / `decision_latency_max_s` / `candidate_count_mean` / `feasible_candidate_count_mean` / `selected_sources` / `final_map{map_version,n_surface,n_done,n_free,est_coverage,n_frames}` / `surface_points` / `wall_time_total_s` / `base_path_length_m` / `collision_count` / `collision_count_note` / `gt_coverage{…}`。
- `steps[i]`（16 个键）：`step` / `action` / `outcome` / `moved` / `candidate_count` / `feasible_candidate_count` / `wall_time_s` / `position_error_m` / `execution_status` / `map_version_after` / `completeness_score` / `reliability_score` / `undone_surface_fraction` / `unreliable_patch_fraction` / `selected_source` / `base_path_length_m`。
- 缺的键（建议补）：`schema_version`、`gt_sha256`、`gt_samples_sha256` / `gt_samples_seed`、`precision{τ}`、`chamfer`、`coverage_ceiling`（理想壳上限）、`surface_npz_path` / `surface_npz_sha256`、`evidence_map_version`（曲线每点对应哪个地图版本）。
- 数字类型注意：`gt_coverage.coverage_by_tolerance_m` 的键是**字符串**（`"0.04"`），下游若按 float 索引会直接 `KeyError`；`selected_source` 在 legacy 侧恒 `None`。

---

## 7. Q6：环境可用工具清单（实测）

### 7.1 可用

| 能力 | 实测 | 备注 |
| --- | --- | --- |
| Python | 3.12.10（`D:\isaac\sim62\Scripts\python.exe`） | 项目唯一指定解释器 |
| numpy / scipy | 2.3.1 / 1.17.0 | `scipy.spatial.cKDTree` 可用，用于「点到点集」的最近邻 |
| trimesh | **4.11.1** | `trimesh.proximity.closest_point(mesh, pts)` **可用** |
| open3d | **0.20.0** | 可 `import open3d`（离线）；项目规矩：**不得在 Isaac Kit 进程内启动**（`CLAUDE.md` 注意事项 9） |
| matplotlib | 3.10.8 | 比较脚本用 `Agg` 后端，无显示需求 |

`trimesh.proximity.closest_point` 的**返回顺序是个坑**（实测）：`(closest (N,3), distance (N,), face_id (N,))` —— 先点、再距离、再面号。单点验证（本审计实跑）：

```
point (0.0000, 0.0000, 0.6000) → closest (-0.00083, 0.00069, 0.60657), dist 0.006659 m, face 72030
mock12b 前 3 个 SURFACE 体素中心 → 0.007828 / 0.007550 / 0.011548 m（face 111225 / 111134 / 109312）
```

`ProximityQuery(mesh).signed_distance` 也能跑，但**在这个 GT 上不可信**（见 7.2）。

### 7.2 不可用 / 不可信（必须写进任何后续评价）

1. **`signed_distance` 的符号不可解释**：GT `is_watertight=False` 且面法向混向（朝外 56.3% / 朝内 43.7%，均值余弦 +0.056）。实测 mock 有 84.2% 的点被判「内部」、legacy 72.8%，但平均偏移向量只有 1.6 mm / 1.1 mm 量级、方向与径向的余弦仅 −0.13 / −0.11 —— 说明「内部」这个标签来自最近三角形的法向朝向，不是几何包含关系。**结论：只算无符号距离；别用 signed distance 谈「内缩/外扩偏差」，也别用 `contains` 判内外。**
2. **不能算体积 / 水密性 / 质量属性**：网格不水密（含 44% 法向朝内），`mesh.volume`、`is_volume` 不可信。
3. **不能算「GT visible」**：那需要 GT 相机位姿 + 可见性测试，而在线侧是 oracle 语义掩码（`target_mask_source=oracle_semantic`），离线脚本没有逐帧 GT 位姿，**不可复算**。报告 `:190-194` 的免责声明已经正确承认了这一点。
4. **不能算碰撞数**：Isaac 侧没有接触仪表（`compare_batch2_policies.py:249-253`），只能给净空近似。
5. **不能算真实重建精度**：仿真内 GT 与 USD 同源，`CLAUDE.md` 注意事项 4/12 已规定「accuracy 不能当独立精度证据」；本审计的 precision 数字只能说明「融合表面与 GT 导出的偏差」，不能外推到真实扫描。

### 7.3 已可算 / 需补的指标

- 现在就能算（且本审计已经算过）：recall@{4,2,1} cm、precision@{4,2,1} cm（用 `closest_point`）、双向距离 median/p90/max、chamfer-L1/L2（定义写清）、点密度（点/m²）、体素壳厚度比。
- 需要新增代码才能算：点法向与 GT 面法向夹角（需要重建法向估计，属 `offline_eval` 规划）、体素级 precision（按 patch 分组）、与 GT 的「漏扫区域」可视化。
- 环境侧已有一个**新模块** `offline_eval/metrics.py`（16:17:24 快照，`SCHEMA_VERSION="m3-2.1.eval.1"`，`:37-38`），提供 `load_gt_mesh` / `sample_gt_surface`（`seed=DEFAULT_SAMPLE_SEED`，`:177`）/ `closest_points_on_mesh`（`:192`）/ `evaluate_cloud`。**但 `scripts/compare_batch2_policies.py` 没有引用它**（该文件里无 `offline_eval` 字样），所以「现有产物」仍是旧的单方向口径。本审计的 Q6/Q7 结论与该模块的目标一致，建议直接切换过去。

### 7.4 正确用法（本审计实跑过的调用形状）

```python
import numpy as np, trimesh
from rgbd_recon.evaluation import load_reference_mesh

mesh = load_reference_mesh("assets/aircraft_fuselage_s3_gt.obj", center=(0.0, 0.0, 0.45))
closest, dist, face_id = trimesh.proximity.closest_point(mesh, points)  # 顺序：点 / 距离 / 面号
recall_1cm    = float(np.mean(gt_tree.query(gt_samples, k=1)[0] <= 0.01))   # GT 采样 -> 重建
precision_1cm = float(np.mean(dist <= 0.01))                                # 重建 -> GT 三角面
# 法向夹角（若传入重建法向）：dot(mesh.face_normals[face_id], n_recon)
```

三个易错点：①`closest_point` 的返回顺序（点、距离、面号）；②`face_id` 是 `mesh.faces` 的下标，取法向要 `mesh.face_normals[face_id]`；③`points` 必须是 float64 的 `(N,3)`，传 float32 会被静默提升但大小写/形状错会抛。

---

## 8. Q7：当前实验数字的可信度边界

### 8.1 4 cm 覆盖为什么必然饱和

三条独立证据指向同一结论：

1. **结构上饱和**：把 GT 用 300k 稠密采样再按 2 cm 体素唯一化（得到 3340 个理想体素中心，等价于「完美重建」），对独立的 8000 点 GT 采样计算覆盖：**@4 cm = 100.0%、@2 cm = 100.0%、@1 cm = 52.34%**。也就是说，只要重建是一层 2 cm 体素，4 cm 与 2 cm 两档在数学上就已经是满分，**不可能区分 90% 与 99%**。
2. **容差/体素比**：4 cm 是 2 cm 体素的两个格距，任何 GT 采样点只要落在某个观测体素的两格之内就计为「覆盖」；实际重建点云还比理想壳更厚（下一段），等价于把容差再放大。
3. **实测一致**：mock 4190 个 SURFACE 体素、GT 面积 1.8464 m²，理想单层（2 cm 体素）在 300k 稠密采样下是 **3340–3513** 个（区间来自采样 seed：不同 seed 落在边界格里的体素不同）→ 观测壳是理想层的 **1.19–1.25 倍**（legacy 2562 = 0.73–0.77 倍），壳越厚，@4 cm 越容易满。

因此 **@4 cm 的 99.25% vs 89.55% 只能读作「都接近饱和、mock 略好」，不能读作「覆盖率差 9.7 个点」**。报告 `:158-170` 已经写了「4 cm 已饱和」，但 `§0` 结论表仍把 99.25 放第一位，读者第一眼还是会当成主指标。

### 8.2 体素壳厚度与噪声

- 理想单层 3340–3513 → mock 4190（1.19–1.25×）、legacy 2562（0.73–0.77×）。legacy 壳偏薄，这既解释了它 @1cm 更低（点少、洞多），也解释了它 precision 更好。
- z 上界：mock 0.73 vs GT 0.7154（+1.5 cm）；壳内点的法向厚度分布 p05/p95：mock −25.2/+5.9 mm、legacy −15.4/+10.8 mm（无符号距离的分布宽度 31 mm / 26 mm）。
- **不要**把 signed distance 的「84% 在内部」当结论（§7.2）。

### 8.3 采样噪声（重复 §6.3 的结论）

- @1 cm：std ≈ 0.7 pp（两策略都是）；@2 cm：0.2–0.5 pp；@4 cm：0.07–0.34 pp。
- 单次缓存抽样可以让 legacy @4cm 偏 +1.3 pp（3.8σ）。所以「两策略差 9.7 pp」这个数本身的 1σ 不确定度约 ±1 pp 量级，**必须在报告里写出来**。

### 8.4 报告缺的方向：precision（重建→GT）

本审计用 `trimesh.proximity.closest_point` 对同一份 npz 算的（报告里没有这个方向）：

| 点云 | median | p90 | max | ≤1 cm | ≤2 cm | ≤4 cm |
| --- | --- | --- | --- | --- | --- | --- |
| mock12b (4190) | **8.61 mm** | 21.10 mm | **50.84 mm** | 56.0% | 88.4% | 99.6% |
| legacy12b (2562) | **6.42 mm** | 13.87 mm | 29.45 mm | 73.2% | 98.3% | 100% |

读法：**mock 覆盖更多但更「毛」**（有 50.8 mm 的离群点、@1cm 精度只有 56%），**legacy 覆盖少但更准**。只报 GT→重建的 p90（15.22 vs 41.47 mm）会把 mock 说成「全面更好」，而实际上 mock 在 precision 方向更差（p90 21.1 vs 13.9 mm）。这就是「必须双向报」的理由。

### 8.5 建议的最小可信指标集（按重要性排序）

| # | 指标 | 为什么必须 |
| --- | --- | --- |
| 1 | recall@1 cm / @2 cm（GT 采样 → 重建**网格面**最近点，不是体素中心） | 唯一在「不饱和区」的分辨力；体素中心会把量化误差算进精度 |
| 2 | precision@1 cm / @2 cm（重建点 → GT 三角面，`closest_point`） | 补上缺失方向，防止「覆盖多但更毛」被读成全面更好 |
| 3 | 双向距离 median / p90 / **max**（米） | 分布尾部（50.8 mm 离群）比均值更能暴露融合错误 |
| 4 | chamfer-L1 / L2（**键名带定义与单位**） | 单值汇总，便于跨 run 对比；定义必须写死 |
| 5 | 点数 + 密度（点/m²）+ 壳厚比（n_surface / n_ideal） | 解释「为什么 recall 高/低」；壳厚是 4 cm 饱和的根因 |
| 6 | 采样不确定度（同缓存多次重采样的 std，或固定 seed + 缓存哈希） | 让 pp 级差异可判 |
| 7 | 同源声明（GT 与 USD 是否同源、lift、是否 oracle 语义） | `CLAUDE.md` 硬规矩，缺了数字不可引用 |

**必须一起落盘的元数据**（现在缺）：`schema_version`、GT 路径 + SHA256、`lift_m`、采样 `seed` + 点数、缓存文件 SHA256、容差列表、`gt_present=False` 声明。`offline_eval/metrics.py` 的 `sample_gt_surface` 已经返回 `metadata`（含 `seed`/`cache_path`/`mesh_area_m2`，`:146-189`），把它写进 `compare_report.json` 即可闭环。

### 8.6 现在不能说的话（给写报告的人）

- ❌「GT 覆盖率 99.25%」→ ✅「@4 cm 代理覆盖率 99.25%（该档已饱和，理想重建也 100%）」
- ❌「覆盖率比基线高 9.7 个百分点」→ ✅「@4 cm 高 9.7 pp（1σ ≈ 1 pp，且该档饱和）；@1 cm 高 10.4 pp（0.4569 vs 0.3533），@1 cm 上限约 52%」
- ❌「重建精度 10.3 mm」→ ✅「GT→重建中位 10.33 mm；重建→GT 中位 8.61 mm，p90 21.1 mm，max 50.8 mm」
- ❌「StopGuard 拒绝了假完成」→ ✅「本轮 StopGuard 未被调用（无 STOP_PROPOSED），完成判定未经验证」
- ❌「est_coverage 0.48 说明扫了一半」→ ✅「地图内 48% 的 SURFACE 体素被 ≥2 个方向看到；它与 GT 覆盖无可比性」

### 8.7 如果只允许报三个数

| 位次 | 数字 | 值（mock / legacy） | 为什么是它 |
| --- | --- | --- | --- |
| 1 | GT 覆盖 **@1 cm** | 0.4569 ± 0.0070 / 0.3533 ± 0.0071 | 唯一不饱和、且有明确上限（~52%）可对照 |
| 2 | **precision@1 cm**（重建→GT） | 0.560 / 0.732 | 防「覆盖多但更毛」被读成全面更好 |
| 3 | 双向距离 **p90**（米） | GT→重建 15.22 / 41.47；重建→GT 21.10 / 13.87 | 尾部比均值更能暴露融合错误 |

其余指标（@4cm、est_coverage、completeness_score）都保留，但要**标饱和/标口径**。三个数一起报，任何单边优化都会立刻露馅：例如把体素调粗可以让 @1cm 变好看（量化点更少但更靠中），precision 会同步变差。

---

## 9. 建议（按性价比排序）

1. **把 `compare_batch2_policies.py` 切到 `offline_eval.metrics`**，一次补齐 precision / chamfer / 法向 / 元数据，并把 `selected_sources` 的 `str(None)` bug 修掉（`:234-237`），口径统一到 `m3-2.1.eval.1`。工作量：半天（脚本 423 行，改 `gt_coverage()` + `summarise()` 两处）。
2. **GT 缓存加 seed + 写 SHA256 进报告**（`:88-95` 与 `:389`），并把 `gt_samples_8000.npy` 的哈希写进 `compare_report.json`；同时把父目录 `glob` 兜底（`:58-69`）改成显式 `--surface` 参数，杜绝拿错点云。
3. **@4 cm 从主口径降级为附录**，主表改 @1 cm + precision + 双向距离；同时把「理想壳 100% / 上限 52%」写进表头。
4. **补 StopGuard 的真实触发路径**：要么在预算耗尽前调用一次 `stop_guard.evaluate(...)` 并落盘报告（哪怕不允许停机），要么把报告 §5 与设计 §4.4 的措辞改成「未触发」。当前 `budget_exhausted=False` 硬编码（`scan_loop.py:444`）让规则 1 成了死代码，这是可信度问题不是功能问题。
5. **把 `motion_backend` / `stop_guard` 两段 YAML 接到构造函数**（`run_m3_2_batch2_episode.py:174-175`），或把 YAML 里这两段删掉——现在两处数值不一致（YAML 0.10 / 代码 0.20），迟早有人按错的那个写报告。

### 9.1 下一份报告的自检清单（8 条，逐条打勾）

- [ ] 每个覆盖数字都带**容差**，并标出该档是否饱和（4 cm、2 cm 已饱和）
- [ ] recall 与 precision **两个方向都报**，且写明各自分母
- [ ] GT 采样缓存写 `seed` + `sha256` 进 JSON；换 mesh/lift 时缓存必须失效
- [ ] 明确声明 GT 与 USD 是否同源、`lift_m`、语义掩码是否 oracle
- [ ] `est_coverage` 不与任何 GT 数字并列比较
- [ ] 终止语义与**实际调用**一致（StopGuard 未调用就写「未调用」，不要写「评估过」）
- [ ] 文档里的行数/文件数/用例数用脚本重新核对（非空行口径，`Measure-Object -Line`）
- [ ] 产物清单**先 `ls` 再写**（episode 根只有 `batch2_loop.json` 这一条就踩过）

---

## 附录 A：本审计用过的复现命令

```powershell
# 版本与网格
& D:\isaac\sim62\Scripts\python.exe -c "import numpy, scipy, trimesh, open3d; print(numpy.__version__, scipy.__version__, trimesh.__version__, open3d.__version__)"

# 行数三口径（总行 / 非空行 / Measure-Object -Line）
$f='agent_harness/candidates.py'; (Get-Content $f).Count; (Get-Content $f | Where-Object {$_ -match '\S'}).Count; (Get-Content $f | Measure-Object -Line).Lines

# Batch2 / Batch2.1 单测子集
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -p "test_m3_2_batch2*.py" -t .

# 采样噪声与理想壳上限（本审计的复算脚本，内联执行，未落盘）
& D:\isaac\sim62\Scripts\python.exe -c "..."   # 见 §6.3 / §8.1 的数
```

## 附录 B：关键实测数字速查

| 项目 | mock_global_agent | legacy_greedy |
| --- | --- | --- |
| 步数 / 终止码 | 12 / `STOP_BUDGET` | 12 / `STOP_BUDGET` |
| `n_surface` / `n_done` / `est_coverage` | 4190 / 2013 / 0.480430 | 2562 / 1073 / 0.418813 |
| GT 覆盖 @4 / @2 / @1 cm | 0.9925 / 0.94575 / 0.456875 | 0.8955 / 0.770125 / 0.35325 |
| GT→重建 median / p90 | 10.33 / 15.22 mm | 11.52 / 41.47 mm |
| 重建→GT median / p90 / max | 8.61 / 21.10 / 50.84 mm | 6.42 / 13.87 / 29.45 mm |
| 位置误差 mean / max | 0.0812 / 0.1884 m | 0.0680 / 0.1674 m |
| 底盘路径 / 总墙钟 | 14.232 m / 468.1 s | 2.714 m / 509.8 s |
| 每步候选 / 可行（均值） | 72 / 33.08 | 72 / 37.17 |
| 选中来源（落盘） | `{reliability_review: 8, frontier_expand: 4}` | `{"None": 0}`（结构性缺失，见 §6.2） |

## 附录 C：本审计未覆盖 / 待复核

1. 被 16:12:20 改写的 `candidates.py` 旧内容（无 git，无法 diff）；`max(1, share)` 是否真在旧版里，只能由改动人确认。
2. A/B/C/D 消融结果（16:16 仍在跑），本文不预判；它的 `by_provenance` 才是 Q3 的完整答案。
3. `m2b/nbv/*` 的可行性阈值本身（属 Phase 0 审计范围）。
4. 450 全量单测没跑（只跑了 152 个 Batch2 子集）；Batch2.1 的 `offline_eval` / 可视化新模块只确认存在且测试全绿，未做代码级审计。
5. `docs/M3_2_BATCH2_*` 三份文档的历史版本（只有当前版本，无法追改）。

## 附录 D：七个问题的一句话答案

| # | 问题 | 一句话答案 |
| --- | --- | --- |
| 1 | 文档 vs 实现是否一致 | 主体一致（候选/执行/循环/阈值都对得上），但有 3 条硬偏差：StopGuard 从未被调用、YAML 的 motion/stop 段是死配置、episode 产物清单不实；另有文件数 7 vs 8 与 3 个行数过期 |
| 2 | 三指标是否混用 | 代码层不混用；但 `est_coverage` 与 `completeness_score` 同源（同一张 26 方向掩码），并列引用等于重复计数 |
| 3 | ylabel 是否错 | 旧版（`:271`）确实错，**审计期间已被改成** `:279` 的正确标签；曲线值从头到尾都来自 `completeness_score` |
| 4 | `pool_share=0` 是否还有 Legacy | 当前版本 **0 个**（`:439` + `:450` + 新测试）；`max(1, share)` 已不在当前快照；没有把 Legacy 塞回来的 fallback |
| 5 | GT 缓存 / npz 对齐 | GT 采样与 mesh 完全对齐（max 2e-06 m），但缓存无 seed/元数据、曾被重建；surface npz 单位米、z 从 0.45 起、与 lift 一致 |
| 6 | 工具可用性 | trimesh 4.11.1 `closest_point` 可用（注意返回顺序）、scipy cKDTree 可用、open3d 0.20.0 可导入（别在 Kit 进程里）；signed distance / 体积 / GT visible / 碰撞数**不可信或不可算** |
| 7 | 可信度边界 | 4 cm 与 2 cm 结构性饱和（理想壳就是 100%）、1 cm 上限 ~52%、抽样 std 0.7 pp、报告缺 precision 方向；最小可信集 = recall@1/2cm + precision@1/2cm + 双向 p90/max + 密度 + 抽样不确定度 + 同源声明 |

---

*本文件由 task-13 审计产出，只读审计；所有改动建议都在 §9，未落任何代码。*
