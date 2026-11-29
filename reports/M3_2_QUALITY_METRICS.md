# M3-2 三族质量指标：数学定义、单位与适用条件

> 本文件回答一个工程问题：**屏幕上那个 0.49 到底是怎么算出来的，什么时候它不算数**。
> 所有指标都由 `agent_harness/evidence/` 的代码实现，本文与代码一一对应；公式里出现的常量要么来自 `CompletenessConfig` / `ReliabilityConfig` / `ExplorationConfig`，要么是模块级 `UPPER_CASE` 常量，全部可在代码中 greps 到。
>
> 设计红线（来自 M3-2 任务书，代码里也是硬约束）：
> 1. 只读输入：地图、体素历史、当前深度、历史观测——从不写入，不建第二套点云。
> 2. 零 GT：本层没有接受 ground truth 参数的任何入口；GT 只出现在离线评价脚本里。
> 3. 算不出来就 `UNAVAILABLE` 并给原因，**禁止用 0 或默认值伪装测量结果**；部分可算标 `DEGRADED`。

---

## 0. 通用约定

### 0.1 一个指标是一个 `MetricValue`

| 字段 | 含义 | 约束 |
| --- | --- | --- |
| `name` | 稳定指标键，如 `completeness_score` | 在快照内唯一 |
| `value` | 数值；标量 `float`，bins 另存 | `UNAVAILABLE` 时为 `None` |
| `unit` | `ratio` / `count` / `m` / `deg` / `samples_per_m2` / `s` / `MB` | 见 `contracts.UNIT_*` |
| `valid_range` | `(low, high)` 闭区间 | 构造时校验 `UNAVAILABLE` 必无值、有值必落在区间内 |
| `availability` | `available` / `degraded` / `unavailable` | `degraded` = 算出来了但输入不全（如无采样数用体素观测数兜底） |
| `provenance` | `family.metric.vN` | 可回溯到实现版本，禁止匿名数字 |
| `unavailable_reason` | 具体原因字符串 | 永不空泛（不用 "unknown error"） |
| `sample_count` | 支撑该值的样本量 | 如 patch 的体素数，可为 `None` |
| `inputs` | 该指标消费的输入名 | 便于审计"这个数用了什么" |

### 0.2 空间与体素约定

- 体素分辨率 `res` 来自 `MapSpec`（真实 episode 为 **0.020 m**），三态 `UNKNOWN=0 / FREE=1 / SURFACE=2`。
- 每个表面体素记录 26 位方向掩码 `dirs`（体素中心 → 光心方向的离散 bin）与观测计数 `obs_count`（M3-2 新增只读历史数组）。
- Patch 索引是世界对齐的立方 cell，默认边长 `0.15 m`；patch id 形如 `p_<ix>_<iy>_<iz>`，**只由世界坐标决定，跨 map_version 稳定**，与 48 区机身网格无关。
- `area_m2 = voxel_count * res²`（按体素计的上界估计，不是解析面积）。

### 0.3 三族各回答一个问题

| 族 | 回答的问题 | 典型误用（明确不支持） |
| --- | --- | --- |
| Completeness | 这块表面**被看得够不够多、够不够全**？ | 不等于精度；不等于"几何正确" |
| Reliability | 这块表面的几何**自身一致吗、多视角对得上吗**？ | 不等于覆盖率；不是绝对测量不确定度 |
| Exploration | **还该往哪看**？已知表面还有多少没做完？自由空间边界在哪？ | `UNKNOWN` 体素**不是**表面，不进表面收益 |

---

## 1. Completeness 族（`completeness.py`）

逐 patch，对 patch 当前所有 `SURFACE` 体素统计。

| 指标 | 公式 | 单位 | 有效范围 |
| --- | --- | --- | --- |
| `support_observations` | `mean(obs_count)` over patch voxels | `count`（浮点均值） | `[0, +∞)` |
| `direction_coverage` | `popcount(OR(dirs bits)) / 26` | `ratio` | `[0, 1]` |
| `sampling_adequacy`（有采样数） | `clip(samples / (target_density × area_m2), 0, 1)` | `ratio` | `[0, 1]` |
| `sampling_adequacy`（兜底） | `clip(mean_obs_count / target_observations, 0, 1)`，标 `DEGRADED` | `ratio` | `[0, 1]` |
| `sample_density` | `samples / area_m2`，无采样数时 `UNAVAILABLE(sample_counts_unavailable)` | `samples_per_m2` | `[0, +∞)` |
| `boundary_fraction` | `boundary_voxels / voxels`；体素 6 邻域中 `SURFACE` 邻居数 `< boundary_neighbour_threshold` 记为 boundary | `ratio` | `[0, 1]` |
| `completeness_score` | `clip(w0·direction_coverage + w1·sampling_adequacy + w2·(1 − boundary_fraction), 0, 1)`，默认 `(0.4, 0.4, 0.2)` | `ratio` | `[0, 1]` |

要点：

- **`direction_coverage` 的"视角多样性"是记录方向多样性**，不是相机位置数，也不按可靠性加权；26 个方向 bin 的 OR 覆盖率是其上限口径。
- **`completeness_score` 缺项不重归一化**：任一组件 `UNAVAILABLE`，整个分数 `UNAVAILABLE(components_unavailable:<name>)`，避免用 2 项算出的 0.8 冒充 3 项分数。
- 采样充分度有两种模式，**兜底模式一律 `DEGRADED`**：M3-2 的证据层看不到原始像素，只有体素观测计数，所以不能用它冒充"每平米点数"。
- `boundary_fraction` 高 = 薄片/边缘 patch，法向与重建都更不可信；它是惩罚项 `(1 − boundary_fraction)`。
- 默认阈值：`target_observations=3`、`target_density_samples_per_m2=2000`、`boundary_neighbour_threshold=4`、权重 `(0.4, 0.4, 0.2)`。

### 1.1 Patch 级聚合与"well observed"规则

- 场景聚合是**按表面体素数加权**的均值（`aggregate.weighted.v1`），只评估了一部分体素时标 `DEGRADED`。
- 一个 patch 被判定 `well observed` 需同时满足：`completeness_score` 可用且 `≥ 0.6`（模块常量 `WELL_OBSERVED_SCORE_THRESHOLD`）**且** `support_observations ≥ target_observations`。
- `well_observed_patch_fraction` 的分母是本版本被评估的 patch 数；一个都评估不了时返回 `UNAVAILABLE`，不返回 0.0。

### 1.2 不可用原因

`no_surface_voxels`、`voxel_history_unavailable`、`sample_counts_unavailable`、`components_unavailable:<metric>`。

---

## 2. Reliability 族（`reliability.py`）

### 2.1 为什么必须用"融合前"地图

跨视角残差若拿**当前帧**去比**已经融合当前帧的地图**，残差恒为 ~0，连错到离谱的深度都会"通过"。因此：

- 输入的历史表面来自 `target_map`（仅含更早帧）与 `historical` 列表；
- 当前深度帧**尚未融合**；
- 若 `current_observation_id` 出现在 `historical` 中会被剔除；调用方必须传该参数，否则排除规则不生效（builder 已强制传）。

### 2.2 子体素历史点（关键实现决定）

体素中心最多偏离真实表面半个体素对角线（`res=0.05` 时 0.043 m），而默认评分阈值是 0.02 m——直接用体素中心会让一次完美扫描看起来"不可靠"。实现取**历史深度在体素中心投影处的反投影均值**作为该体素的代表点；均值仍落在同一表面上。未被任何历史帧覆盖的体素退回体素中心，并把该指标标 `DEGRADED`（绝不静默 `available`）。

### 2.3 逐 patch 指标

| 指标 | 公式 | 单位 | 有效范围 / 条件 |
| --- | --- | --- | --- |
| `cross_view_depth_residual_m` | `median \|z_cam(p_i) − D_cur[nearest_px(p_i)]\|`；保留条件：像素在帧内、深度有限且在 `[0.05, 20] m`、`\|Δ\| ≤ residual_outlier_m=0.10`，存活样本 `≥ min_samples=8` | `m` | `[0, +∞)` |
| `point_to_plane_residual_m` | 历史代表点 PCA（最小特征向量）拟合平面 `(c, n)`；当前帧反投影点按体素归属落到 patch 后取 `median \|(q_j − c)·n\|`；需 `voxel_count ≥ min_patch_voxels=4` 且当前点 `≥ 3` | `m` | `[0, +∞)` |
| `depth_valid_ratio` | 有效样本数 / 样本数；有效 = 帧内 ∧ 有限 ∧ `[0.05, 20] m`；投到帧外或相机后方按**无效**计 | `ratio` | `[0, 1]` |
| `incidence_deg` | `arccos(clip(\|n·(cam − c)/‖cam − c‖\|, 0, 1))`；0° 为正对 | `deg` | `[0, 90]` |
| `camera_distance_m` | `mean ‖p_i − cam‖` | `m` | `[0, +∞)` |
| `local_plane_stability_m` | 历史代表点到自身拟合平面的 RMS 距离 | `m` | `[0, +∞)` |
| `reliability_score` | `0.45·clip(1 − cv/score_threshold, 0, 1) + 0.35·clip(1 − p2p/score_threshold, 0, 1) + 0.20·depth_valid_ratio` | `ratio` | `[0, 1]` |

- `score_threshold_m` 默认 **0.02 m**，是工程阈值，不是学习参数。
- 两个残差只缺一个：剩余权重重新归一化，标 `DEGRADED`；两个都缺：`UNAVAILABLE(no_residual_metrics)`——只用 `depth_valid_ratio` 凑出的分数会宣称没测过的几何一致性。
- 不可用原因：`no_historical_surface`、`no_current_depth_overlap`、`insufficient_samples`、`patch_too_small`、`degenerate_plane`、`camera_at_centroid`、`no_residual_metrics`。

### 2.4 聚合与已承认的局限

- 聚合：`reliability_score`、`depth_valid_ratio` 按表面体素加权；两个残差取 patch 中位数；`unreliable_patch_fraction` = 分数 `< 0.5` 的已评分 patch 占比；附计数 `patch_count / scored_patch_count / historical_observation_count / surface_voxel_count`。
- **已知局限（实测发现，不是猜测）**：`point_to_plane` 对"整块沿法向平移"的扰动可能漏检——受扰点会体素化到地图中不存在的层而丢弃（E4 的 `bias_+20mm` 实测 p2p 仅 0.0079 m）。同一扰动由 `cross_view` 捕获（0.0145 → 0.0313 m），分数从 0.506 掉到 0.395，所以**不要单独引用 p2p 判定深度偏差**。
- 不建模：协方差传播、时间衰减、逐点不确定性、遮挡推理（除最近像素深度外）、光照/反光导致的深度失效。

---

## 3. Exploration 族（`exploration.py`）

### 3.1 两条不可协商的规则

1. **未知空间不是物体表面**：`UNKNOWN` 体素不进 `surface_frontiers`、`surface_voxels`、表面收益预测；自由/未知边界单独报，`kind="free_unknown"`。
2. **表面收益不在本层重算**：候选相机的表面收益直接只读调用 M2-B 的 `m2b.nbv.scoring.score_views`（含义：视锥+深度窗+方向补全+入射角+地图遮挡下**将变成 done 的 frontier 表面体素**数）；本层不引入新评分算法。

### 3.2 逐 patch 指标

| 指标 | 公式 | 单位 | 说明 |
| --- | --- | --- | --- |
| `undone_fraction` | `undone_surface_voxels / surface_voxels`（`state==SURFACE ∧ done==0`） | `ratio` | patch 里还没被"看够"的表面比例 |
| `surface_frontier_voxels` | patch 内同时是 `SURFACE` 与 frontier 的体素数 | `count` | 注意：按 patch 归属统计，bin 是全局聚类 |
| `unexplored_directions` | `26 − popcount(OR(dirs))` | `count` | 从未观测过的方向 bin 数 |

### 3.3 前沿簇（`FrontierBin`）与方向直方图

- surface frontier：`SURFACE ∧ done==0` 的体素，按 `frontier_bin_size_m=0.30` 世界对齐网格聚类，id `sf_<ix>_<iy>_<iz>`，附质心、体素数、涉及 patch、平均 undone。
- free–unknown frontier：`FREE` 且 6 邻域 `UNKNOWN` 数 `≥ min_free_neighbours=1`，同法聚类，id `fu_<ix>_<iy>_<iz>`。
- **上限语义**：`max_frontiers=64` 只截*报告列表*（按体素数降序、id 升序），聚合 `surface_frontier_voxels` / `free_unknown_frontier_voxels` 始终覆盖全图。因此 bin 计数之和可以小于聚合值，这是刻意的：cap 不得改变测量总量。
- 方向直方图：全图 26 个方向 bin，每个 bin 报未覆盖的体素数，按未覆盖降序取 `direction_top_k=26`；patch id 最多挂 8 个。

### 3.4 候选位姿（`CandidatePotential`）

| 字段 | 公式/来源 |
| --- | --- |
| `predicted_surface_gain` | `score_views(...)` 原值（将变 done 的 frontier 表面体素数） |
| `predicted_free_unknown_gain` | 候选视锥内、满足深度窗与遮挡的自由/未知边界体素数（视锥计数） |
| `predicted_total_gain` | `surface + 0.5 × free_unknown`；权重是模块常量 `FREE_UNKNOWN_GAIN_WEIGHT=0.5`（两个边界体素抵一个表面体素，表面完成永远是主目标） |
| `available` / `unavailable_reason` | 算不出来时 `available=False`，**不是静默 0** |

### 3.5 聚合与 patch 状态

- 聚合：`surface_frontier_voxels`、`free_unknown_frontier_voxels`、`undone_surface_fraction`、`unexplored_direction_fraction`、`fully_explored_patch_fraction`、`free_voxels`、`surface_voxels`。
- patch `status`（builder 统一裁定）：`UNRELIABLE`（reliability_score < 0.5）> `UNDER_SAMPLED`（completeness_score < 0.5）> `UNEXPLORED`（undone ≥ 1 或 26 个方向全未覆盖）> `WELL_OBSERVED`（分数 ≥ 0.8 且 undone ≤ 0 且 reliability ≥ 0.7）> `MIXED`。

---

## 4. 不可用矩阵（哪些输入决定哪些指标）

| 指标 | 地图 | `voxel_history` | 当前深度帧 | 历史深度帧 | patch 索引 | 采样数（可选） |
| --- | --- | --- | --- | --- | --- | --- |
| completeness 全部 | ✓ | ✓ | | | ✓ | 仅 `sample_density` / 精确 `sampling_adequacy` |
| reliability 残差 | ✓ | ✓ | ✓ | ✓ | ✓ | |
| exploration patch 指标 | ✓ | ✓ | | | ✓ | |
| candidate potential | ✓ | | | | | 需内参 + 候选位姿 + `score_views` |

缺任一项 → 对应指标 `UNAVAILABLE`，不得用 0 填充；快照顶层 `unavailable_metrics` 汇总所有不可用项（已命名空间化，如 `completeness.sample_density`，不会出现 `completeness.completeness.*`）。

---

## 5. 常量与阈值总表（全部为工程阈值，非学习参数）

| 常量 | 值 | 位置 |
| --- | --- | --- |
| `target_observations` | 3 | `CompletenessConfig` |
| `target_density_samples_per_m2` | 2000 | `CompletenessConfig` |
| `boundary_neighbour_threshold` | 4 | `CompletenessConfig` |
| completeness 权重 | 0.4 / 0.4 / 0.2 | `CompletenessConfig.weights` |
| `WELL_OBSERVED_SCORE_THRESHOLD` | 0.6 | `completeness.py` |
| `max_history_observations` | 6 | `ReliabilityConfig` |
| `max_points_per_patch` | 64 | `ReliabilityConfig` |
| `residual_outlier_m` | 0.10 | `ReliabilityConfig` |
| `min_samples` | 8 | `ReliabilityConfig` |
| `min_patch_voxels` | 4 | `ReliabilityConfig` |
| `score_threshold_m` | 0.02 | `ReliabilityConfig` |
| reliability 权重 | 0.45 / 0.35 / 0.20 | `reliability.py` |
| `unreliable_patch_fraction` 阈值 | 0.5 | `reliability.py` |
| `frontier_bin_size_m` | 0.30 | `ExplorationConfig` |
| `max_frontiers` | 64 | `ExplorationConfig` |
| `candidate_max_cells` | 4096 | `ExplorationConfig` |
| `direction_top_k` | 26 | `ExplorationConfig` |
| `min_free_neighbours` | 1 | `ExplorationConfig` |
| `FREE_UNKNOWN_GAIN_WEIGHT` | 0.5 | `exploration.py` |
| 深度有效窗 | 0.05 – 20.0 m | `reliability.py` / `MapSpec` |
| `DEFAULT_PATCH_SIZE_M` | 0.15 | `contracts.py` |

---

## 6. 与文献概念的关系（借用概念，不是复刻实现）

| 概念 | 来源方向 | 本实现取什么 | 刻意不做什么 |
| --- | --- | --- | --- |
| RQF / 重建质量因子 | 主动重建评价 | 支持度、方向多样性、采样充分度、边界比例的组合 | 不做学习型质量回归 |
| 无参考 PCQA | 点云质量评价 | 局部平面稳定性、点面残差、跨视角一致性 | 不用 GT 训练/校准 |
| SEE / 概率可见性 | 探索收益估计 | frontier 聚类、方向直方图、候选视锥收益 | 不引入概率可见性模型（本批不接 VLM/学习先验） |

一句话：这些指标是**工程可解释的质量证据**，不是论文指标的复刻，也不是"置信度"。

---

## 7. 已知局限（写在报告里，别在演示时忘掉）

1. **不是精度**：`completeness_score` 高只说明看得多看得全，不说明几何准。
2. **不是完成度**：`undone_surface_fraction` 的分母是*已发现*表面；未发现表面不在分母里，不能当"重建完成度"对外宣称。
3. **`estimated_coverage` 仍会高估**：上游 `n_done / n_surface` 口径在真实 24 步 episode 上比 GT 可见率高约 19.4 pp（审计记录），本层没有改它，只是另给了 `undone_surface_fraction`。
4. **2 cm 体素量化**：所有 patch 质心/法向都受 `res` 限制；E7 因此改用"GT 覆盖缺口"而非质心距离做误差代理（质心中位 4.09 mm、p90 14.31 mm 主要是量化）。
5. **单帧场景**：一帧时历史为空，reliability 全部不可用——这是**诚实行为**，不是 bug（Isaac 1 步冒烟第一版即如此）。
6. **p2p 漏检平面整体偏移**（见 2.4），判定深度偏差请用 `cross_view`。
7. **候选收益只继承 `score_views` 的可见性假设**（视锥+深度窗+方向+遮挡），不是概率可见性，也不建模运动代价。

---

## 8. 真实数值示例（可复跑）

### 8.1 离线：`runs/m3_2_evidence/full_run3`（6 帧真实 episode，最后一版 map_version=6）

| 指标 | 值 | 可用性 |
| --- | --- | --- |
| `completeness_score` | 0.4928 | available |
| `direction_coverage` | 0.0903 | available |
| `boundary_fraction` | 0.3363 | available |
| `sampling_adequacy` | 0.8099 | degraded（无采样数，体素观兜底） |
| `support_observations` | 2.5131 | degraded |
| `well_observed_patch_fraction` | 0.0625（2/32） | available |
| `reliability_score` | 0.4793 | degraded（部分 patch 无残差） |
| `cross_view_depth_residual_m` | 0.01979 m | degraded |
| `point_to_plane_residual_m` | 0.00744 m | degraded |
| `depth_valid_ratio` | 0.7263 | available |
| `unreliable_patch_fraction` | 0.68 | available |
| `undone_surface_fraction` | 0.7300 | available |
| `unexplored_direction_fraction` | 0.9507 | available |
| `surface_frontier_voxels` / `free_unknown_frontier_voxels` | 892 / 2426 | available |

### 8.2 在线：Isaac headless 1 步冒烟（`m3_2_smoke_evidence_20261116_180254`，map_version=1）

| 指标 | 值 | 可用性 |
| --- | --- | --- |
| `completeness_score` | 0.2482 | available |
| `direction_coverage` | 0.0691 | available |
| `undone_surface_fraction` | 0.8511 | available |
| `reliability_score` | 0.7327 | degraded |
| `cross_view_depth_residual_m` | 0.00368 m | degraded |
| `unreliable_patch_fraction` | 0.0625 | available |
| 每帧证据耗时 | 0.0923 s（首次，含索引构建） | — |

online 的 `cross_view` 比离线小一个量级，原因是 Isaac 里的位姿/深度同源且无扰动，离线 episode 的位姿与深度存在渲染级差异——这正好说明该指标在"数据链是否自洽"上有区分力，而不是一个常数噪声。
