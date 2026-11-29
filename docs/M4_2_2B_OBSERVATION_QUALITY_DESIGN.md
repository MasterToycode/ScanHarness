# M4-2.2B — Observation Quality Estimator 设计

本阶段目标：让 Harness 在**每一帧观测**上产出可追溯、可离线校验的质量证据，并把它以
**默认关闭、可单独开启、可消融**的方式接入 M4-2.2 世界模型，而不改动融合核心。

- 状态：Phase 1–3 已实现；B0–B4 shadow 实验已跑；在线策略接入**未做**（见 §7 与实验报告的否定结论）。
- 不新增 VLM API、不训练模型、不做 ICP/SLAM、不改 RGB-D 反投影、不改 `m2b/**`、`rgbd_recon/**`。
- GT 只允许出现在离线评价脚本；在线模块（`agent_harness/quality/`）无任何 GT 读取路径。

## 1. 为什么需要它

M4-2.1 的根因结论（`docs/M4_2_1_ROOT_CAUSE.md`）是：单帧几何 2–4 mm 很好，退化发生在
**多帧累积 + 2 cm 体素量化**；而 DeepSeek 组选了大量大视锥 `overview/high` 候选，表面体素多但
precision@2cm 只有 73–75%，对照 Local Greedy 96%。证据在三个层面缺：

1. 传感器层：现有 `SensorFrame.quality` 只有 15 个字段，没有 near/far/non-finite 分项，无法判断
   "无效是因为空 mask、还是深度截断、还是 NaN"；
2. 几何层：只有整帧的可靠度（依赖历史地图、融合前），没有**本帧局部**的密度/入射角/平面残差；
3. 跨视角层：没有"本帧与历史表面是否一致"的度量，也没有"是否独立视角"的计数。

## 2. 模块与数据流

```
SensorFrame ──► sensor.assess_sensor_quality ──┐
             └► geometric.assess_geometric_quality ─┤
map_before  ──► crossview.assess_cross_view ───────┤─► pipeline.QualityPipeline.assess
patch_index ───────────────────────────────────────┘        │
                                                            ▼
                                              ObservationQualityReport
                                                   │            │
                            reliability.ReliabilityMemory   world/snapshot.py
                                    │  (per-patch, sparse)     │
                                    ▼                          ▼
                            ReliabilitySnapshot      reconstruction_evidence.observation_quality /
                                                     .reliability_memory  (VLM/Policy 可见摘要)
```

- 逐帧 report 不写盘（体积大），只保留在 `harness.last_quality`；需要持久化时由 StepRecorder /
  Session 在后续版本接入（本阶段未接）。
- `reliability` 只存统计，不复制点云、不存像素。

## 3. 契约（`agent_harness/quality/contracts.py`）

`QUALITY_SCHEMA_VERSION = "m4-2.2b.quality.1"`。全部 dataclass frozen；不可用量一律
`None + unavailable`，不得填 0/1。

| 类型 | 作用 | 关键字段 |
|---|---|---|
| `SensorQualityReport` | 单帧传感器分项 | `counts{nan,inf,zero,near_clipped,far_clipped,valid,non_finite,target…}`, `ratios{valid_depth_ratio,near_clipped_ratio,…}`, `depth_stats_m{min,median,p90,max}`, `depth_stats_scope`, `mask_status`, `status` |
| `GeometricQualityReport` | 本帧局部几何 | `sample_count`, `density_per_m2`, `mean_spacing_m`, `incidence_deg_median/p10`, `plane_residual_rms_m`, `curvature`, `outlier_ratio` |
| `CrossViewReport` | 与历史表面一致性 | `correspondence_count`, `p2p_median/p90/max`, `plane_median/p90`, `normal_angle_median/p90`, `independent_views` |
| `PatchQualityStats` | 单帧逐 patch 汇总 | `patch_id`, `sample_count`, `density_per_m2`, `incidence_deg_median`, `residual_median_m`, `normal_consistency`, `centroid_world_m` |
| `ObservationQualityReport` | 一帧总报告 | `sensor`, `geometric`, `cross_view`, `patch_stats`, `status`, `cost_ms`, `unavailable` |
| `PatchReliability` | 逐 patch 累积 | `observation_count`, `valid/invalid_observation_count`, `independent_view_count`, `last_step`, EWMA(valid/incidence/density/residual/normal), `state`, `score`, `evidence_version` |
| `ReliabilitySnapshot` | 可序列化快照 | `patches`, `summary`, `map_version`, `evidence_version` |
| `PredictedQuality` | 候选预测 | `predicted_visible_known_surface_m2`, `predicted_working_distance_m`, `predicted_incidence_quality`, `predicted_sampling_density`, `unknown_visible_fraction`, `quality_vector`, `prediction_confidence`, `supporting_evidence`, `unavailable` |

单位：长度 m、密度 `m^-2`、角度 deg、面积 `m^2`；`predicted_sampling_density` 是
**像素密度代理** `fx·fy/d²`（px/m²），不是点采样密度；`predicted_valid_depth_ratio` 恒为
`None`（无标定模型，不伪造）。

## 4. 各模块语义与边界

### 4.1 Sensor（`sensor.py`）
复用 `m2b.platform.quality.assess_observation` 的门限与 valid 判定（不复制规则），额外给出
**互斥分项计数**：NaN、Inf、0、`near<depth_min`、`far>depth_max`、有效；target 归一化比率以
`target_pixels` 为分母；深度分位优先用 target∩valid 子集（`depth_stats_scope="target"`）。
`status`：门限 invalid 或 valid_target=0 → `unusable`；valid ratio < 0.5 或 near ratio > 5% →
`degraded`；否则 `ok`。

### 4.2 Geometric（`geometric.py`）
在 target 像素上按 `sample_stride` 反投影、最多 `max_points`；`cKDTree` 求半径邻居密度与最近邻
间距；PCA(k=16) 法向，入射角用 `|n·v|`（符号无关）；邻域平面残差 RMS 中位、曲率
`λmin/Σλ`、离群比例。**平面度不等于完整性**：只描述"这块表面测得平不平"，不声称覆盖。
点数不足 → 全部指标 `None + unavailable`（保守，避免下游拿半套指标）。

### 4.3 Cross-view（`crossview.py`）
历史点取 `map_before` 的 SURFACE 体素中心（只读、不改地图），当前点按 `cross_view_max_points`
子采样；最近距离 ≤ `cross_view_max_distance_m` 才算 correspondence；p2p 分位 + point-to-plane
（历史 k=12 邻域 PCA，符号无关）+ 法向夹角；`independent_views` 用相机位姿平移 ≥0.10 m 或旋转
≥15° 计数（工程先验，非标定）。无相机历史时 `independent_views=0` 且记 `camera_history`
unavailable，**不把 0 当"已充分观测"**。不引入 ICP。

### 4.4 Reliability memory（`reliability.py`）
按 `patch_id` 稀疏增量（patch 网格与 Evidence 相同，不建第二套空间索引）：
- 计数：`observation_count`、valid/invalid（帧 `sensor.status=="unusable"` 记 invalid）；
- EWMA（α=0.4）：valid ratio、incidence、density、residual、normal consistency；
- `independent_view_count`：与"该 patch 上次更新的相机位姿"比较，平移/旋转超阈值才 +1；
- 状态机：`UNKNOWN`（0 次）→ `PROVISIONAL`（证据不足）→ `SUPPORTED`（≥2 次且独立视角≥2 且无冲突）；
  `INCONSISTENT`（cross p90 > 阈值或 normal consistency < cos(阈值)，且至少 1 次观测）；
  `STALE`（`step-last_step > stale_after_steps`）。优先级 UNKNOWN → INCONSISTENT → STALE →
  SUPPORTED → PROVISIONAL。
- `score`：0.4·valid + 0.3·|cos(incidence)| + 0.3·consistency，缺失项剔除后按权重重归一；
  全缺失 → `None + unavailable=["score"]`。
- 持久化：`to_dict/from_dict/as_json/load_json/save_json`，原子写（tmp+os.replace），无绝对路径。

**阈值标定**：初版 `inconsistent_residual_p90_m=0.03` 在 2 cm 体素图上把 49/89 patch 标成
INCONSISTENT，而这些 patch 的 GT 误差中位 7.8 mm 并不比 SUPPORTED 的 9.4 mm 差 —— 阈值低于
噪声地板。B 实验后改为 `0.06 m / 45°`（仍是工程先验，不是校准概率），并在实验报告里如实给出
"reliability score 与 GT 误差 Spearman −0.18" 的否定结论。

### 4.5 Predicted quality（`predicted.py`）
只用**已知重建表面 + patch 法向 + 视锥几何**：
- `predicted_visible_known_surface_m2`：可见已知 SURFACE 体素面积上界（无遮挡模型，标
  `no_occlusion_model` / `visible_known_surface_is_upper_bound`）；
- `predicted_working_distance_m`：可见表面距离中位，退 patch 质心/standoff；
- `predicted_incidence_quality`：patch 法向与视线 `|cos|` 均值（退化 patch 会偏低，需 patch ≥3 体素）；
- `unknown_visible_fraction`：视锥内 FREE-UNKNOWN 边界体素占比（未知≠表面，仅表示潜在新信息）；
- `prediction_confidence`：工程启发式（可见点数/法向可用率/reliability 覆盖率），**不是概率**。

### 4.6 Pipeline（`pipeline.py`）
编排 sensor → 反投影点 → geometric → cross-view → 逐 patch 统计；任一子阶段异常记
`unavailable:<stage>:<ExcType>`，不抛出、不阻断扫描。逐 patch 统计：密度、入射角（≥8 点）、
与历史平面的残差中位与法向一致性（≥12 点，PCA 退化则 `None`）。`valid_depth_ratio` 逐 patch
恒 `None`：无效像素没有 3D 坐标，无法诚实归属到 patch（用帧级比率，报告注明）。

## 5. 接线（默认关闭）

- `config.observation_quality` 段：`enabled:false`、`patch_size_m:0.15`、`sample_stride:4`、
  `max_points:6000`、`k_neighbors:16`、`density_radius_m:0.05`、`cross_view:true`、
  `store_reliability:true`。
- `plugins.build_quality_pipeline / build_reliability_memory`：关闭时返回 `None`，Harness 不 import
  质量模块（零开销）。
- `harness.on_observation`：在 `belief.update_from_observation` **之前**算 report（用融合前地图，保证
  cross-view 不比较自身）；融合后更新 reliability；异常只写 `quality_error`。
- `world/snapshot.py`：在 `reconstruction_evidence` 下新增 `observation_quality` 与
  `reliability_memory` 两段（不新增顶层段、不改九段结构），patch/reliability 列表截断并标注
  `*_truncated`。`ScanDecisionV2` 不变。
- 在线策略**没有**消费这些新证据：M4-2.2B 只做 shadow（见 §7）。

## 6. F0 修复（M4-2.2B 之前存在的断管）

| 编号 | 现象 | 修复 |
|---|---|---|
| F0-1 | `ViewCandidate` 无 `geometric_quality_prior`，`_convert` 不拷贝，快照恒 `None` | 字段 + 透传 + `quality_adjusted_gain` |
| F0-2 | 策略读 `expected_information_gain`/`motion_feasibility`，快照行只写 `predicted_*`/`feasible` → 增益恒 0、B1 实为 candidate_id 字典序 | 快照行补写两组兼容键（保留 `feasible` 旧键） |
| F0-3 | `_interleave_by_source` 在 quality-aware 排序后又按 raw total 重排 → prior 排序丢失 | 按 `quality_adjusted_gain`（无则 total×prior）排序 |

这三处都有回归测试（`tests/test_m4_2_2b_pipeline.py`、`tests/test_m3_2_2_snapshot.py`），并在实验
报告里标注"B1 伪基线"的历史影响。

## 7. 本阶段**不做**的事

- 不让质量分数改变选点、不做自适应分辨率触发（依据见实验报告：reliability↔GT 误差关系弱且方向不对）；
- 不把逐帧质量写入 StepRecorder / Session（体积与接口另开批次）；
- 不做跨 episode 的可靠性迁移（Episode 隔离由实例 + 落盘路径保证）；
- 不把 `predicted_visible_known_surface` 当作真实信息增益（它只是视锥上界）。
