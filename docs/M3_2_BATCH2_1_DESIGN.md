# M3-2 Batch 2.1 设计：评价体系修正 + 全局候选来源消融

版本：`m3-2.batch2.1.design.1`
日期：2026-11-17
前置交付：M3-2 Batch 2（`docs/M3_2_BATCH2_DESIGN.md` / `..._IMPLEMENTATION.md` / `..._EXPERIMENT_REPORT.md`）

---

## 1. 研究问题

Batch 2 交付了一个能真正闭环运行的 Agent 扫描循环，但留下三个必须先回答的问题：

1. **MockGlobalAgent 的 GT Coverage 提升是否真实、可信？** 原先只报单向覆盖（GT 采样点 → 重建表面体素最近距离），表面体素因深度噪声/量化变厚时会虚高。
2. **候选生成是否真正"全局"？** 当前候选有 55% 的预算来自 M2-B4 的 Legacy 视角池（`pool_share=0.55`），必须用消融证明 Evidence 几何候选的独立价值。
3. **新机制相对传统候选池到底带来了什么收益？** 需要用同一套双向指标、同一执行器、同一预算做四组对照。

本阶段不接 VLM、不重写 Harness、不改冻结区运动链路；目标是让平台具备**可信评价体系、可解释候选生成、可复现消融实验**。

---

## 2. 审计结论（先行摘要）

详细审计见 `docs/M3_2_BATCH2_1_AUDIT.md`。已确认的三件事：

### 2.1 三个"覆盖率"必须分开说

| 名称 | 定义 | 数据来源 | 所处位置 |
|---|---|---|---|
| `gt_coverage` | GT 表面采样点到最近 SURFACE 体素中心的距离 ≤ τ 的比例 | GT mesh（离线） | 只在 `scripts/compare_batch2_policies.py` |
| `est_coverage` | `n_done / n_surface`，分母是"已发现表面" | 在线体素图 | 在线，可进 ScanContext |
| `completeness_score` | Evidence 层的完整性评分（支持度/方向覆盖/采样充分度加权） | 在线证据 | 在线，可进 ScanContext |

三者定义、量纲、分母都不同，**任何对比表都必须标注用的是哪一个**。Batch 2 报告里 99%/94%/45% 全部是 `gt_coverage`（单向、距离阈值），不是 `est_coverage`，也不是 `completeness_score`。

### 2.2 曲线标注错误（已确认并修复）

`scripts/compare_batch2_policies.py` 的 `build_figure()` 原先：

- 曲线数据 = 每步 `step_metrics()` 里的 `completeness_score`；
- 纵轴标签 = `"GT surface coverage"`。

**标签与数据不一致，属真实标注错误。** 已修复为：

- 纵轴 `Completeness Score (evidence metric, not GT)`，标题注明 "online metric, no GT"；
- 新增独立图 `gt_coverage_compare.png`，只画最终离线 GT 覆盖（@1/2/4 cm 分组柱状）；
- JSON 字段保持 `completeness_score` / `gt_coverage` 分离，不互相推算。

> 约束：没有逐步保存的 Surface Map，就**不允许**从 Completeness Score 推算 GT Coverage。本轮只画最终 GT 覆盖；逐步 GT 覆盖需要后续每步落盘地图（下批可做）。

### 2.3 `pool_share` 语义缺陷（已确认并修复）

`agent_harness/candidates.py` 原实现：

```python
if pool_seeds:
    share = int(round(float(cfg.pool_share) * int(cfg.max_candidates)))
    seeds = pool_seeds[: max(1, share)] + seeds[: max(0, int(cfg.max_candidates) - share)]
```

问题：`max(1, share)` 让 `pool_share=0.0` 仍然放入 **1 个** Legacy 种子，A 组（纯 Evidence）会被静默污染。修复后：

- `pool_share == 0.0` → `legacy_pool_enabled=False`，**不调用** `_legacy_pool_seeds()`，Legacy 种子数恒 0；
- 实际比例按 `min(pool_share*max_candidates, len(pool_seeds))` 取，池不足时缩小而不是伪造；
- 每个候选带 `metadata["provenance"] ∈ {legacy_pool, evidence_geometry}`；
- diagnostics 新增 `legacy_pool_enabled / legacy_pool_seeds_used / geometry_seeds_used / pool_share_effective / by_provenance / seed_by_provenance / legacy_pool_error`，并在每次决策 JSON 里落盘。

单测：`tests/test_m3_2_batch2_1_pool_share.py`（6 例）锁定上述语义，包括 `share=0` 时 pool 函数**不得被调用**、池不足时缩容、pool 抛异常时几何种子不受影响。

---

## 3. 双向评价体系

新增顶层包 `offline_eval/`（**只被离线脚本/测试 import**，在线路径零依赖；`agent_harness/**` 不 import 它，GT 红线不变）。

### 3.1 保留指标（与历史可比）

沿用 Batch 2 的 GT 采样缓存 `runs/m3_2_batch2/gt_samples_8000.npy`（8000 点，同一批点用于所有实验），保留：

- GT Recall @1 cm / @2 cm / @4 cm（即原 `gt_coverage`）；
- 最近距离中位数、p90（GT → Recon）。

### 3.2 新增指标

记重建表面体素中心集合 `P`（|P|=N），GT 表面采样集合 `G`（|G|=8000），GT 网格 `M`。

| 指标 | 定义 | 单位 |
|---|---|---|
| Recall(τ) | `mean_{g∈G} [ d(g, P) ≤ τ ]` | ratio |
| Precision(τ) | `mean_{p∈P} [ d(p, M) ≤ τ ]`，`d(p,M)` 为到**真实三角面**的最近距离（`trimesh.proximity.closest_point`） | ratio |
| F1(τ) | `2PR/(P+R)`，`P+R=0` 记 `None` | ratio |
| `distance.gt_to_recon.{mean,median,p90}_m` | `d(g,P)` 的统计量 | m |
| `distance.recon_to_gt.{mean,median,p90}_m` | `d(p,M)` 的统计量 | m |
| Chamfer-L1 | `0.5*(mean_g d(g,P) + mean_p d(p,M))` | m |
| Chamfer-L2 | `0.5*(mean_g d(g,P)² + mean_p d(p,M)²)` | m² |
| 表面密度 | `N / area(M)` | points/m² |
| 法向一致性（估计） | 局部 PCA 法向 vs 最近 GT 三角面法向：均值/中位夹角、≤30° 比例、点到面距离中位 | deg / m |

**为什么 Precision 用三角面而不是稀疏采样**：8000 点在 1.85 m² 上平均间距约 1.5 cm，用稀疏点近似会造成 >1 cm 的伪误差；`trimesh.proximity.closest_point` 给出真实三角面最近点，无此偏差。

**法向必须标注为估计值**：`VoxelMap` 只有观测方向 bitmask，没有可靠法向；`offline_eval` 用 12 近邻局部 PCA 估法向，结果写 `estimated=True` + `estimation_method`。夹角用 `|n_p · n_gt|`（法向符号无意义），不伪造"精确法向误差"。

### 3.3 口径边界（写进报告，防止误读）

- 4 cm 容差在 2 cm 体素地图上接近饱和（GT 面积 1.85 m²，体素噪声会把表面"糊"厚），**必须同时报 @1 cm、@2 cm、Precision 与距离分位数**；
- 1 cm 容差已接近体素量化下限（半对角线 ≈1.7 cm），只能作为相对比较，不能当绝对精度；
- 这些仍不是项目 M2-B4 报告里的 "GT visible"（后者叠加可见性条件），不可与 32.78%/37.38% 直接比较；
- Chamfer 明确双向平均，L1/L2 分别报，禁止把平方距离当距离。

---

## 4. 候选来源消融实验

### 4.1 四组设计

| 组 | `pool_share` | 候选来源 | 目的 |
|---|---:|---|---|
| A | 0.00 | 100% Evidence 几何 | 纯新机制的独立能力上限 |
| B | 0.30 | 30% Legacy + 70% Evidence | 少量成熟机位辅助 |
| C | 0.55 | 当前 Batch 2 默认 | 复现基线 |
| D | 0.80 | Legacy 主导 | Legacy 依赖度上界 |

组间只改 `pool_share`，其余全部固定：

| 控制项 | 固定值 |
|---|---|
| 场景 / 机身 / 初始位姿 | m2b1_workcell.usd，config 默认 spawn |
| 传感器 | 240×320，fx≈213.33，fov 由 intrinsics 推 |
| 地图 | res 0.02 m，bounds 180×130×70 |
| 决策预算 | 12 步（不用 24 步：上游运动链第 13 步后已知失败） |
| 候选预算 | `max_candidates=72`，`max_feasibility_checks=48` |
| 策略 / 执行器 / StopGuard | `MockGlobalAgent` + `DecisionExecutor` + `StopGuard` |
| 运动 | `IsaacPosePlanner` + `IsaacMotionBackend`（同一链路） |
| GT | 只在离线评价脚本读取 |

### 4.2 记录指标

- 候选：`candidate_count / feasible / infeasible / unchecked`、`by_source`、`by_provenance`、`legacy_pool_available / used`、`pool_share_effective`、各来源**实际被选中次数**；
- 运动：`executed_ok`、`motion_failure_rate`、位置误差、`base_path_length`、`wall_time`、`clearance`（明确说明**不是**碰撞次数）；
- 重建：`surface_voxel_count`、GT Recall @1/2/4 cm、Precision、F1、Chamfer、距离中位/p90、法向一致性（估计）；
- 行为：每轮选中来源、重复视角步（执行位姿 ≤0.10 m 且 ≤10° 视为重复）、目标 Patch 切换次数、`surface_frontier_voxels` 序列、`distinct_target_patches`。

### 4.3 可视化

`scripts/plot_candidates_3views.py`（新增）：

- 每轮 XY / XZ / YZ 三投影，按 `candidate_source` 分色，三态标记（可行实心 / 不可行叉 / 未检查空心）；
- 选中候选画星并标 id；
- 叠加观测表面点云与机器人位置；
- 额外一张 3D 散点图，用于判断候选是否绕机身四周分布而非单一平面；
- 缺文件时 exit 2 并打印明确原因，不抛 traceback。

### 4.4 执行策略

1. **第一轮**：A/B/C/D 各跑一次 12 步（独立进程，顺序执行），先验证日志/指标/地图完整；
2. **第二轮**（视第一轮结果）：选有代表性的配置（预计 A 与 C）换 3 个初始位姿复现；若当前代码无法安全换初始位姿，先报告原因，不改冻结区；
3. 所有原始产物写 `runs/m3_2_batch2_1/`，**不覆盖** `runs/m3_2_batch2/`。

---

## 5. 架构与边界

允许修改：`agent_harness/candidates.py`（已确认的 pool 语义缺陷）、`scripts/compare_batch2_policies.py`、新增 `offline_eval/`、新增实验/评价/绘图脚本、`configs/m3_agent.yaml`、新增测试与文档。

冻结不动：`m2b/motion/**`、`m2b/mobile/**`、`m2b/nbv/**`、`m2b/platform/isaac_sim.py`、`rgbd_recon/**`、`m2b/platform/runner.py`。

禁止：接 VLM、输出关节角/轮速、重写 MotionBackend/NBV、把 GT 引入在线决策、为提升 Coverage 改评价口径、手动筛轨迹。

GT 红线自检：
- `ScanContext.gt_present` 默认 `False`（既有断言）；
- `offline_eval` 不被 `agent_harness/**`、`m2b/**` import（测试文本扫描）；
- GT 覆盖率只出现在 `runs/m3_2_batch2_1/evaluation/` 与离线文档。

---

## 6. 风险与已知问题

| 风险 | 现状 | 处理 |
|---|---|---|
| 上游运动链第 13 步后退化 | Batch 2 已实测（3.2–3.6 m 底盘偏差） | 只用 12 步；如实记录终止码 |
| 纯几何候选可能"纸面可行、执行失败" | A 组第一轮已出现 `base_tilt_exceeded`（1 步失败后重复重试同一候选） | 作为消融结论报告；失败重试/候选黑名单列入下批 |
| 4 cm 覆盖饱和 | 已知 | 同时报 @1/@2 cm、Precision、距离分位 |
| 碰撞无计数 | 模拟器无接触事件 | 报告 `collision_count=null`，只说净空检查 |
| 单场景/单初始位姿 | 第一轮 | 第二轮换初始位姿复现后再谈泛化 |

---

## 7. 交付物清单

1. `docs/M3_2_BATCH2_1_AUDIT.md`（审计）
2. `docs/M3_2_BATCH2_1_DESIGN.md`（本文件）
3. `docs/M3_2_BATCH2_1_IMPLEMENTATION.md`
4. `docs/M3_2_BATCH2_1_EXPERIMENT_REPORT.md`
5. `offline_eval/`（双向评价模块）
6. `scripts/run_batch2_1_ablation.py`、`scripts/evaluate_batch2_1_ablation.py`、`scripts/plot_candidates_3views.py`
7. `tests/test_m3_2_batch2_1_{evaluation,pool_share,visualization}.py`
8. `runs/m3_2_batch2_1/{a,b,c,d}_surface.npz`、每组 `decisions/round_NNN.json`、`ablation_runs.json`
9. `runs/m3_2_batch2_1/evaluation/ablation_eval.json`、`summary_table.md`、三张对比图、候选三视图

---

## 8. 四态标注（初稿，实验完成后更新）

| 功能 | 已实现 | 已接线 | 已测试 | 已在 Isaac 实际运行 |
|---|---|---|---|---|
| 评价曲线标注修复 | 是 | 是 | 是（图渲染） | 是（Batch 2 数据重绘） |
| 双向评价模块 `offline_eval` | 是 | 离线脚本 | 是 | 是（Batch 2 两臂 + 四组） |
| `pool_share=0` 彻底关闭 Legacy | 是 | 是（CLI `--pool-share`） | 是（6 例） | 是（A 组实测 0 Legacy 种子） |
| 候选三视图可视化 | 是 | 是 | 是（冒烟） | 是（真实决策 JSON） |
| 四组消融 12 步 | 是 | 是 | — | 是（第一轮 + 第二轮） |
| 换初始位姿复现（第二轮） | 是（`--spawn-*`） | 是 | — | 部分（仅朝向可变，位置会复位失败） |

---

## 9. 执行中的修订（第一轮 → 第二轮，实际发生的改动）

第一轮按原设计跑完四组后，暴露出两个必须修的缺陷；修完再跑第二轮，专门把"候选本身是否可执行"与"循环是否反复撞同一候选"
分开。设计因此新增两项受控开关（都默认关闭/不影响 Batch 2 语义）：

| 修订 | 出处 | 内容 | 默认值 |
|---|---|---|---|
| R1 候选 standoff | `agent_harness/candidates.py` | 默认从 `(0.45, 0.60, 0.75)` 改为 `(0.45, 0.60)`：第一轮 0.75 m 几何候选 8 次执行里 6 次 `base_tilt_exceeded`（0.45/0.60 的 6 次全成功） | 生效（0.75 仍可显式覆盖复现） |
| R2 垂直视角 | `agent_harness/candidates.py` | `_camera_optical_from_look_at` 对 `\|view_z\|>1-1e-6` 改用 X 轴 up：第一轮 D 组第 6 步曾以 `ValueError: up vector is parallel to the view direction` 终止整段 episode | 生效 |
| R3 失败候选抑制 | `agent_harness/scan_loop.py` | `LoopConfig.suppress_failed_candidates=False`；开启后同一失败候选不再进入下一轮候选池 | 关闭（仅消融第二轮开启） |
| R4 初始位姿开关 | `scripts/run_m3_2_batch2_episode.py` | `--spawn-x/--spawn-y/--spawn-yaw-deg`，用于"≥3 初始位姿复现" | 不传=出厂位姿 |

第二轮协议：R1+R2 生效、R3 开启、`max_consecutive_failures=6`，其余控制项与第一轮完全相同。C 组两轮逐值一致
（surface 4190、GT@2cm 0.9457），说明修订只影响失败面，不改变"本来能跑通"的轨迹。

初始位姿结论（详见实验报告 §6）：该 USD 场景只有出厂位姿可复位；同位姿改朝向可行（yaw 90° 跑 8 步后失败，
yaw 0° 复位即 `depth frame contains no finite values`），改位置一律复位失败。跨位姿统计因此只有朝向维度，
且需要先修 spawn 合法性与底盘行驶稳定性。
