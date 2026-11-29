# 重建质量证据核对（task-2）

审计日期：2026-11-20。仅核对当前源码与已有小型 JSON/报告；未启动 Isaac、API、评价批处理，未改产品源码或历史数据。本文不是新增实验。机器可读摘录：[quality.json](<quality.json>)。

## 1. 网页应先讲清的五件事

1. **离线 GT recall、precision、F1 与在线 completeness 是不同问题。** Recall 问真值表面有多少被重建点接近；precision 问重建点有多少接近真值三角面；completeness 只描述已发现表面的多向支持、采样与边界，不能替代真实覆盖率。
2. **必须分开两代 reliability。** M3-2 的 evidence reliability 是当前候选与 StopGuard 的输入；M4-2.2B 的 quality reliability memory 是另一个公式/状态机，默认关闭，既有证据主要来自 shadow 回放。不能把后一代的 ρ=-0.18 直接套到前一代公式。
3. **新质量分数未验证成 GT 精度预测器。** 已有 6 episode / 34 有效录制帧 / 204 patch 的探索性回放，quality reliability score 对 GT patch 误差的报告相关为 −0.1809288；跨视角残差为 +0.0978932；不足以驱动质量排序或自适应分辨率。负号方向本身正确，弱相关才是问题。
4. **默认关闭不等于没有接线。** 当前 Harness 有融合前质量测量、融合后 reliability 累积，v2 loop 可把 quality/reliability 摘要转发进 snapshot 并交给 recorder；这不证明已启用，更不证明启用后改善重建。候选 predicted quality 工厂目前仅定义，无在线调用消费者。
5. **数值要附版本与实验口径。** 全文真实样本分别属于 Batch2.1 离线评价与 M4-2.2B shadow，不能与 M2-B4 的 GT visible、M4-2.1 修复后、M4-3.1 运行混成一列。

依据：[离线定义](<../../../offline_eval/metrics.py#L9-L25>)、[候选 evidence 消费](<../../../agent_harness/candidates.py#L840-L875>)、[StopGuard](<../../../agent_harness/stop_guard.py#L64-L75>)、[原始负结果](<../../../runs/m4_2_2b/quality/run6/report.json#L5330-L5355>)。

## 2. 离线 GT 评价：精确公式与 None

令重建输入 P={p_j} 为 SURFACE 体素中心，真值三角网格为 M，真值面积均匀采样 S={s_i}。定义 a_i=min_j ||s_i−p_j||；b_j=min_{x∈M} ||p_j−x||。两个方向并不对称：a 用重建 KD-tree，b 用最近三角面真实距离，**不是最近 GT 采样点距离**。

| 输出 | 实现公式 / 单位 / 默认 | 源码 |
|---|---|---|
| recall(τ) | Σ1[a_i≤τ]/|S|；ratio；τ=0.01,0.02,0.04 m | [metrics:326–347](<../../../offline_eval/metrics.py#L326-L347>) |
| precision(τ) | Σ1[b_j≤τ]/|P|；ratio | [metrics:329–347](<../../../offline_eval/metrics.py#L329-L347>) |
| F1(τ) | 2PR/(P+R)；P+R=0 时 **None**，不是 0 | [metrics:347](<../../../offline_eval/metrics.py#L347>) |
| Chamfer L1 | 0.5(mean(a)+mean(b))；m；不是双向和，也不是中位数 | [metrics:349–354](<../../../offline_eval/metrics.py#L349-L354>) |
| Chamfer L2 | 0.5(mean(a²)+mean(b²))；m²；**不再开平方** | [metrics:349–354](<../../../offline_eval/metrics.py#L349-L354>) |
| 双向距离分位 | count / mean / median / p90；m；NumPy median、percentile(90)，当前默认线性分位插值 | [metrics:105–113](<../../../offline_eval/metrics.py#L105-L113>) |
| density | |P| / area(M)；points/m²；分母是整个 GT 网格面积，不是观测面积；area≤0 为 None | [metrics:425–429](<../../../offline_eval/metrics.py#L425-L429>) |
| GT 法向误差 | θ_j=acos(clip(|n̂_j·n_GT,closest_face|,0,1))，deg；输出 mean/median、≤30° 比例 | [metrics:364–383](<../../../offline_eval/metrics.py#L364-L383>) |
| GT point-to-plane | median |(p_j−closest_triangle_point_j)·n_GT,face|；m | [metrics:370–382](<../../../offline_eval/metrics.py#L370-L382>) |

### 2.1 采样、输入及可用性

- `evaluate_cloud(points, *, mesh, samples=None, tolerances=DEFAULT_TOLERANCES_M, normals=None) -> dict`；schema=`m3-2.1.eval.1`。输入必须有限 `(N,3)`；**它本身不做体素化、不做外表面筛选、不筛 GT 可见面**。默认 S=8000、seed=0、面积均匀 `trimesh.sample.sample_surface`。已有 cache 会原样复用并忽略 requested count；cache 载入元数据 seed=None，不能倒推其历史随机种子。参见 [输入/默认](<../../../offline_eval/metrics.py#L37-L65>)、[采样](<../../../offline_eval/metrics.py#L138-L189>)。
- 若 |S|<1000，recall/F1/Chamfer/GT→recon distance 标 degraded；precision/recon→GT 仍 available。抽样误差无置信区间或多 seed 估计。参见 [availability](<../../../offline_eval/metrics.py#L386-L411>)。
- P 为空时 recall/precision/F1/Chamfer 是顶层 None，距离 summary 的均值/中位/p90 为 None，normals unavailable；不是“0 精度”。未提供 normals 时法向不可用，不自动生成。参见 [空云](<../../../offline_eval/metrics.py#L286-L324>)、[缺法向](<../../../offline_eval/metrics.py#L356-L362>)。
- 法向由调用脚本生成：`estimate_normals(points, *, k=12)`，KD-tree 最近 min(12,N) 邻居（含自身），局部中心化，SVD 的最小奇异方向，归一化。SVD 异常退到 +Z；N<3 返回零向量，若把它直接交给 evaluator，后者会拒绝零法向。因此不能宣称任意少点输入都有法向评价。参见 [PCA](<../../../scripts/evaluate_batch2_1_ablation.py#L48-L70>)、[零法向拒绝](<../../../offline_eval/metrics.py#L78-L89>)。
- GT 含内部结构：[元数据](<../../../assets/aircraft_fuselage/processed/ground_truth_metadata.json#L49-L52>) 明示 hollow shells/ribs。当前 evaluator 不按这段文字自动剔除内部面，所以“整个 GT 采样 recall”不能改称“可见外壳覆盖”。旧单视角可见采样另有背面+深度一致性筛选：[visible_reference_samples](<../../../rgbd_recon/evaluation.py#L207-L259>)。

### 2.2 四个容易混淆的 coverage

| 名称 | 真正分母 / 特点 | 不可替代谁 |
|---|---|---|
| Batch2 `gt_coverage` | GT 采样点中到 SURFACE 中心距离≤τ的比例；默认主 τ=0.04 m，也给 0.02/0.01；空云硬返回 coverage=0 | 定义接近 recall，但历史空值和缓存实现不同，不是 M2-B4 GT visible |
| Batch2.1 `recall` | 上述 a_i≤τ；空云 None；默认主表可看 2 cm，需显式标注 | 不能只报 recall 不报 precision |
| `est_coverage` | 已发现表面中的 n_done/n_surface | 不是完整目标 GT 面积比例 |
| `completeness_score` | 已发现 patch 支持方向、采样、边界组合 | 不是 GT 精度或目标整体覆盖率 |

源码：[gt_coverage](<../../../scripts/compare_batch2_policies.py#L167-L195>)、[默认阈值](<../../../scripts/compare_batch2_policies.py#L36-L40>)。旧 compare 的采样 cache 无当前 evaluator 的种子元数据保证，勿在跨版本图中拼接；当前样本使用已有 8k cache，未对其二进制重新验真。

## 3. 可手算例：离线双向评价

以下为**教学构造，不是实验点云**。设 a=[0,0.01,0.03,0.06] m，b=[0,0.01,0.02] m，在 τ=0.02 m：

- R=2/4=0.5；P=3/3=1（边界等号通过）；F1=2/3≈0.666667。
- mean(a)=0.025 m，mean(b)=0.01 m；Chamfer L1=0.0175 m。
- mean(a²)=0.00115 m²，mean(b²)=0.0001666667 m²；Chamfer L2=0.0006583333 m²。
- a 的 median=0.02 m，p90=0.051 m；b 的 median=0.01 m，p90=0.018 m（线性分位）。
- 两边在该 τ 下均无命中，则 F1=None；它不是“已经证实 0 分”那种展示逻辑。

## 4. M3-2 在线 evidence：无 GT 的三族

这是 [evidence 包](<../../../agent_harness/evidence/contracts.py>) 的 `MetricValue`（value/unit/availability/provenance/sample_count/reason）体系，**不是**下一节的 M4-2.2B Report。

### 4.1 completeness

对 patch k 中当前 SURFACE 中心数 N_k、分辨率 r，代理面积 A_k=N_k r²（不是真实 mesh 表面积）。

| 指标 | 公式与默认 | 源码 |
|---|---|---|
| support_observations | mean(voxel_history.obs_count)；以体素数为 sample_count | [completeness:298–308](<../../../agent_harness/evidence/completeness.py#L298-L308>) |
| direction_coverage | popcount(OR 全 patch 的 26-bit dirs)/26；**不是逐体素平均** | [completeness:310–318](<../../../agent_harness/evidence/completeness.py#L310-L318>) |
| sampling_adequacy | 若提供实际样本 count S_k：clip(S_k/(2000×A_k),0,1)；density=S_k/A_k | [completeness:320–339](<../../../agent_harness/evidence/completeness.py#L320-L339>) |
| sampling fallback | 无实际 count 而有 obs_count：clip(mean_obs/3,0,1)，标 degraded；sample_density=None/unavailable | [completeness:340–378](<../../../agent_harness/evidence/completeness.py#L340-L378>) |
| boundary_fraction | patch 中 SURFACE 体素的 6 面邻居里，同为 SURFACE 的数量<4 的比例；边外 padding 为非 SURFACE | [boundary](<../../../agent_harness/evidence/completeness.py#L513-L530>) |
| completeness_score | clip(0.4D+0.4A+0.2(1−B),0,1)；权重自定义时不重新归一 | [默认](<../../../agent_harness/evidence/completeness.py#L175-L189>)、[公式](<../../../agent_harness/evidence/completeness.py#L389-L414>) |

缺 obs_count 且缺 sample counts → adequacy/score None；history 数组非数值或长度不匹配不可用，负/非有限条目被夹成 0。scene score、direction、boundary 用有效 patch 的 SURFACE 数加权；部分缺失标 degraded；well_observed 是 score≥0.6 且 mean_obs≥3，比例分母为非空 assessed patch 数，不是体素数。参见 [history](<../../../agent_harness/evidence/completeness.py#L471-L494>)、[加权](<../../../agent_harness/evidence/completeness.py#L562-L585>)、[well observed](<../../../agent_harness/evidence/completeness.py#L425-L432>)、[汇总](<../../../agent_harness/evidence/completeness.py#L633-L657>)。

**手算**：N=10、r=0.02 m → A=0.004 m²；方向 OR 命中 13 个 → D=0.5；实际采样4个 → adequacy=4/(2000×0.004)=0.5；边界2个 → B=0.2；score=0.2+0.2+0.16=0.56。这里 0.56 没有 GT 几何精度含义。

### 4.2 evidence reliability（旧版，非 B reliability memory）

历史最多6帧、每 patch 最多64个 SURFACE 中心（固定 seed=0 随机无放回），先用历史深度投影的有效返回均值作亚体素代表点；无历史覆盖则用体素中心，并标 degraded。历史剔除 current observation id。

- cross_view_depth_residual_m：代表点投影到当前光学相机，最近像素，深度窗口 [0.05,20] m；取 |z_pred−depth|，剔除>0.10 m，剩余至少8个才取 median，否则 None。
- point_to_plane_residual_m：历史代表点 PCA 平面；当前有效深度反投影、落到此 patch 的点到该平面绝对距离 median。patch至少4个体素，当前至少3点；退化共线平面不可用。
- depth_valid_ratio：能投影到当前有效深度的代表点 / 全部代表点（视锥外也算分母），不是整图 target valid ratio。
- incidence_deg：patch 平面法向与 centroid→camera 的 acos(|dot|)，0°正视；camera_distance_m 是代表点到相机的**均值**；local_plane_stability_m 是历史点拟合平面 RMS。
- score：0.45 clip(1−cross/0.02)+0.35 clip(1−plane/0.02)+0.20 valid。仅缺一个残差则删除该项后重新归一并 degraded；两个残差均缺则 None（不会只靠 valid 打分）。scene score/valid 为体素数加权；两个 residual 为 patch 间 median；unreliable fraction 为有 score 的 patch 中 score<0.5 的比例。

依据：[定义/非自证原则](<../../../agent_harness/evidence/reliability.py#L1-L96>)、[默认](<../../../agent_harness/evidence/reliability.py#L243-L257>)、[实际采样/投影](<../../../agent_harness/evidence/reliability.py#L407-L442>)、[p2plane](<../../../agent_harness/evidence/reliability.py#L549-L599>)、[组合公式](<../../../agent_harness/evidence/reliability.py#L618-L655>)。

**时序要精确**：普通逐帧测量发生在 belief.update 前；但决策时 `decision_evidence` 还会按**融合后当前地图**构造新证据，历史列表排除刚融合帧，不宜只写“所有 evidence 永远用融合前 map”。这比纯 pre-fusion B quality 更复杂；本审计只确认代码接线，不把注释中的“不会自证”提升为独立验证。参见 [普通路径](<../../../agent_harness/harness.py#L197-L222>)、[决策重算](<../../../agent_harness/harness.py#L520-L558>)。

### 4.3 exploration

- surface_frontier_voxels=当前 SURFACE 且 !done 的数量；undone_surface_fraction=该数/n_surface，**不是“有0次观测的表面”或“几何上邻接 UNKNOWN 的表面”**。StopGuard 部分注释如此描述，但聚合实现才是准绳。
- patch unexplored_directions=26−popcount(OR patch dirs)；scene unexplored_direction_fraction=mean_{surface voxel}((26−popcount(dirs_v))/26)。**这两个聚合口径不同，不能拿 patch OR 推 scene fraction。**
- free_unknown_frontier 是有≥1个 UNKNOWN 六邻居的 FREE 体素，未知体素不能当 surface；0.30 m world bins，按 count desc/id asc 截断最多64个。聚合计数截断前已算，bin count 求和可能小于总数。
- 候选 surface gain 复用 `m2b.nbv.scoring.score_views`；free_unknown 视锥内采样上限4096，等间隔确定性采样、不外推回总数。此 evidence 模块的 total=surface+0.5free。
- **当前候选生成器不是上述0.5口径**：total=surface+0.05 min(free,2surface+100)，再乘距离先验进入质量感知排序；不要把两个字段同名就混成同公式。

依据：[三族解释与 bins](<../../../agent_harness/evidence/exploration.py#L9-L63>)、[默认](<../../../agent_harness/evidence/exploration.py#L164-L181>)、[scene 公式](<../../../agent_harness/evidence/exploration.py#L548-L604>)、[采样与旧 total](<../../../agent_harness/evidence/exploration.py#L912-L961>)、[当前 candidate total](<../../../agent_harness/candidates.py#L659-L668>)。

**真实在线消费**：旧 evidence 的 unreliable/completeness<0.45 可生成 reliability_review/under_sampled_fill；StopGuard 必需 completeness/reliability/undone/direction/unreliable/frontier 7项，默认阈值依次≥0.75、≥0.60、≤0.10、≤0.15、≤0.10、≤200、≤5000，另 gain None 或<5；预算耗尽不是完成，必需证据缺失为 STOP_UNCERTAIN。参见 [候选消费](<../../../agent_harness/candidates.py#L840-L875>)、[StopGuard 配置](<../../../agent_harness/stop_guard.py#L64-L141>)、[缺证据/完成规则](<../../../agent_harness/stop_guard.py#L327-L369>)。

## 5. M4-2.2B quality pipeline：另一套报告与状态机

### 5.1 默认工程阈值

当前 [QualityConfig](<../../../agent_harness/quality/contracts.py#L55-L78>)：sample_stride=4、max_points=6000、k_neighbors=16、density_radius=0.05 m、cross_view_max_points=1500、matching distance=0.10 m、residual_outlier=0.05 m、min_geometric=200、min_cross_view=100、max_incidence=85°、stale_after_steps=20、supported observations/views=2/2、inconsistent p90=0.06 m、normal=45°、score weights=(0.4,0.3,0.3)。阈值不是概率标定，不要写“置信度达到60%”。

### 5.2 sensor 与旧质量闸不能混写

[旧 gate](<../../../m2b/platform/quality.py#L19-L32>) 默认 enabled=False；开启时拒绝空 target、target near_ratio>0.30、valid_target<1000，depth窗口[0.05,20] m，camera near plane=0.01 m。旧 gate valid_depth_ratio=全图 valid/Npix；near ratio 分母 target。关闭兼容路径仍留 failure_reason，但除空 mask 外 status 可为 valid，故不能仅看到 reason 就说“该帧被拦截”。参见 [gate 实际判定](<../../../m2b/platform/quality.py#L121-L167>)。

[B sensor](<../../../agent_harness/quality/sensor.py#L95-L161>) 有 mask 时全部 ratios 以 target_count 为分母：valid、near、far，invalid=1−valid；NaN/Inf/0/near/far分项计数，负深度不在 near/zero/far中（仍被 invalid 比率涵盖），不能说这些 counters 构成完备互斥分割。深度 quantile 是 valid target；target为空时回落 image 统计但 target ratios=None。

status=unusable 若 gate invalid 或 valid_target=0；否则 valid ratio<0.5 或 target near ratio>0.05 为 degraded。**无 mask 陷阱**：当前实现后段直接取 `counts["valid_target_pixels"]`，而该键仅 mask 非 None 时建立；无 mask 会 KeyError，不应按函数签名宣传已支持无 mask。Harness 外层捕获异常并令 quality_report=None。参见 [sensor:163–179](<../../../agent_harness/quality/sensor.py#L163-L179>)、[Harness 异常路径](<../../../agent_harness/harness.py#L430-L449>)。

### 5.3 geometric（单帧无 GT）

采样顺序是**valid target 的行优先 flat 索引每4个取1个**，不是2D步长4；超过6000用固定 seed=20261119 无放回；只要求深度有限且>0，不再复做 near/far。N<200时7个 metric 全None/unavailable。

| 指标 | 实际计算 |
|---|---|
| density_per_m2 | mean(radius=0.05 m 球内邻居数，**含自身**)/(πr²)，分析子样本代理 |
| mean_spacing_m | 名称叫 mean，实际 median 最近非自身邻居距离（k=2取第2列） |
| normals | 局部 k=min(16,N) 协方差 C=XᵀX/k，最小特征向量；符号任意 |
| incidence | θ=acos(|n·unit(point−camera)|)，报告 median/p10，deg |
| plane_residual_rms_m | 每个邻域 sqrt(mean((Xn)²))，再取这些 RMS 的 **median**；不是整帧 global RMS |
| curvature | 每邻域 λmin/Σλ，再取 finite 值 median；无量纲 |
| outlier_ratio | 全部(point,neighbor)局部平面 signed residual 的 |residual|>0.05 m 比例 |

依据：[采样](<../../../agent_harness/quality/geometric.py#L143-L171>)、[密度/间距](<../../../agent_harness/quality/geometric.py#L195-L212>)、[PCA](<../../../agent_harness/quality/geometric.py#L215-L248>)、[分位和 status](<../../../agent_harness/quality/geometric.py#L381-L427>)。几何退化不是 GT 错误：曲面、薄边、深度边界也会提高残差。

### 5.4 cross-view（融合前地图）

当前帧 P 最多1500，seed=0；历史 H 为 `map_before.state==SURFACE` 的**体素中心**，不做旧 evidence 的历史亚体素 refinement。KD-tree nearest 距离≤0.10 m 才是 correspondence，之外视作新表面排除（所以低残差不能证明没漏新表面）。p2p 输出 median/p90/max，m；PCA 历史邻域 k=12、至少4，λmax≤1e−18 或 λmid≤1e−6λmax 判退化；plane 输出 median/p90；法向角用 |cos|，deg。匹配<100 → unavailable；否则 p2p_p90>0.06 m 或 normal_median>45° → degraded。plane residual **不**直接控制 cross-view status。

独立视角=供给的每个历史 pose 与当前的平移≥0.10 m **或**旋转≥15°；不是历史 pose 之间去重后的 distinct viewpoint 数。无 pose/current/history 时 independent_views=0 且 camera_history unavailable（这个0是伴随不可用标记的哨兵）。参见 [crossview:74–88](<../../../agent_harness/quality/crossview.py#L74-L88>)、[匹配/状态](<../../../agent_harness/quality/crossview.py#L158-L226>)、[独立视角](<../../../agent_harness/quality/crossview.py#L349-L377>)、[平面退化](<../../../agent_harness/quality/crossview.py#L381-L420>)。

### 5.5 Pipeline 采样与 patch 统计并不等于 geometric

[QualityPipeline.assess](<../../../agent_harness/quality/pipeline.py#L253-L383>)：sensor→2D stride反投影→另算geometric→PCA normals→cross-view→patch stats→report status。pipeline 的2D rows%4=cols%4=0，通常约1/16像素；超限 seed=0。**geometric 则约1/4有效像素且seed不同**，不能把 sample_count/密度分母混读。参见 [反投影](<../../../agent_harness/quality/pipeline.py#L49-L102>)。

patch stats 以 voxel flat→patch ordinal 分配，仅已存在 patch；valid_depth_ratio 恒None（无效深度没有3D归属）。patch density 的邻居计数**排除自身**，与 geometric 密度再次不同。patch incidence 至少8点；patch residual/normal consistency 至少12当前点，历史 centroid邻域最多16/至少6。`_pca_normal` 当前以 λmin≤0 拒绝，理想完全共面 patch 也可能不可用；不能把其 None 解释成“物体没有平面”。参见 [patch实现](<../../../agent_harness/quality/pipeline.py#L134-L242>)。

异常处理边界：geometric/cross-view/patch stats各自 try/except 降级，sensor与反投影不在该内部保护内；整个 Harness `_compute_quality` 再兜底，不是每个 estimator 都单独“永不抛错”。

### 5.6 ReliabilityMemory

每个出现的 patch 累积 observation_count；valid/invalid分别计数。可用标量 EWMA：new=0.4current+0.6previous，首次值直接赋，None/nonfinite不更新。每个 patch 比较**最近一次记录的相机**，平移≥0.10 m或旋转≥15°计独立视角；首 pose也计1。不是所有已见视角成对去重。

- 状态优先级：UNKNOWN(obs≤0) → INCONSISTENT(p90>0.06 或 normal_consistency<cos45°) → STALE(step−last>20) → SUPPORTED(obs≥2且independent≥2) → PROVISIONAL。SUPPORTED 不是“高精度”，未显式要求 valid_observation_count≥2。
- 分数组件 V=valid_depth_ratio，I=|cos(incidence_deg)|，C=min(normal_consistency,clip(1−residual/0.06))，其中有哪项用哪项。residual优先 EWMA p90，缺失回落median。
- score=(0.4V+0.3I+0.3C)/(可用组件权重和)；全部组件缺失None。patch valid_depth_ratio 在当前 pipeline 恒None，所以**实际常是0.3I与0.3C重新归一**，不是完整三项。
- memory 的 p90 来源是**整个帧的 plane_p90**，无则 p2p_p90；逐 patch 共享该帧值并EWMA，不能标成“本patch实测p90”。cross-view status unavailable 时整帧p90不给 memory。

依据：[update](<../../../agent_harness/quality/reliability.py#L193-L221>)、[状态/score](<../../../agent_harness/quality/reliability.py#L399-L435>)、[EWMA/consistency](<../../../agent_harness/quality/reliability.py#L453-L519>)、[frame p90](<../../../agent_harness/quality/reliability.py#L522-L539>)。

**手算新旧差异**：B memory 无V、I=cos60°=0.5、normal_consistency=0.9、p90=0.03m → C=min(0.9,0.5)=0.5，score=(0.3×0.5+0.3×0.5)/0.6=0.5。旧 evidence 若 cross=0.01m、plane=0.005m、valid=0.8 → 0.45×0.5+0.35×0.75+0.2×0.8=0.6475；两者不能同名合并。

### 5.7 predicted quality（候选移动前的代理）

[预测器](<../../../agent_harness/quality/predicted.py#L472-L677>)仅投影当前已知SURFACE；无遮挡模型，是上界：A_visible=N_inside r²（m²）；工作距离优先已见点欧氏距离median，否则target patch centroid，再否则candidate standoff；采样密度代理 fx fy / d²。incidence来自patch法向；未知比例 N_free_unknown_visible/(N_known_visible+N_free_unknown_visible+1e−12)，free_unknown投影最多20000，确定性stride。

quality_vector：working_distance_score=exp(−0.5((d−0.55)/0.40)²)，incidence_score=clip(incidence_quality)，known_surface_score=Nk/(Nk+Nu)，sampling_score=clip((0.55/d)²,0,1)。prediction_confidence=0.5(1−exp(−Nk/64))+0.25normal_availability+0.25reliability_coverage；Nk=0再上限0.05+0.10reliability_coverage；工程启发式，**非校准概率**。

predicted_valid_depth_ratio始终None，无sensor validity模型；没有新发现表面/GT coverage预测。缺intrinsics退回640×480、horizontal FOV60°并标fallback/unavailable。可见面积相关高不等于重建GT精度高，也不证明动作可行。参见 [边界/默认](<../../../agent_harness/quality/predicted.py#L13-L75>)。

## 6. 实际接入、disabled、shadow、mirror

| 能力 | 当前可确认事实 | 证据 |
|---|---|---|
| M3-2 evidence | 配置默认false；开启且新闭环使用时，patch/frontier/direction实入candidate，聚合实入StopGuard | [config](<../../../configs/m3_agent.yaml#L73-L90>)、[candidate](<../../../agent_harness/candidates.py#L840-L890>) |
| B quality pipeline/memory | 配置默认false，plugins关闭返回None；Harness有真实测量和累积接线，不是未实现 | [config](<../../../configs/m3_agent.yaml#L201-L214>)、[factory](<../../../agent_harness/plugins.py#L252-L274>)、[Harness](<../../../agent_harness/harness.py#L416-L475>) |
| B 摘要转发 | 当前 loop 把quality/reliability传入snapshot，snapshot放在reconstruction_evidence.observation_quality/reliability_memory；有recorder调用 | [loop](<../../../agent_harness/scan_loop_v2.py#L916-L935>)、[snapshot](<../../../agent_harness/world/snapshot.py#L660-L671>) |
| B predicted quality | 工厂注明shadow scoring；当前agent_harness内仅工厂返回函数，无在线消费调用；实验脚本调用它 | [factory](<../../../agent_harness/plugins.py#L277-L283>)、[离线调用](<../../../scripts/run_m4_2_2b_quality_experiment.py#L526-L549>) |
| C mirror | 默认配置false；v2 loop可旁路mirror传给snapshot；这不是用quality可靠性自动决定fine分配 | [config](<../../../configs/m3_agent.yaml#L216-L223>)、[loop](<../../../agent_harness/scan_loop_v2.py#L916-L932>) |

**审计措辞**：默认关、支持可选转发、离线shadow验证、被动mirror、算法决策消费是五个不同状态。旧报告 [B实验:89–94](<../../../docs/M4_2_2B_EXPERIMENT_REPORT.md#L89-L94>)“质量只在内存”的建议已被当前snapshot/recorder代码超越，不能当现状复述。也不能因此宣称所有现存episode都开了quality；需逐run配置/产物证明。

## 7. 真实样本 A：Batch2.1 三向指标卡

来源：[ablation_eval.json:1–170](<../../../runs/m3_2_batch2_1_r2/evaluation/ablation_eval.json#L1-L170>)，arm=`b21_a_share00`，episode=`b21_a_share00_20261117_163434`，policy=mock_global_agent。**历史Batch2.1修复/消融版本，不是最新M4-3.1。**

| 上屏字段 | 值与证据口径 |
|---|---|
| 预算/执行 | max_steps=12；steps_run=10；executed_ok=6；STOP_NO_FEASIBLE_VIEW；不能写12次成功采集 |
| 有效帧 | map_summary.n_frames=8（融合帧）；报告没有独立valid_scan_captures字段，**有效采集数严格口径未知**。6是executed_ok动作数，不能强改成帧数 |
| 点/分辨率 | 3529 SURFACE中心，r=0.02m；n_done=963；est_coverage=963/3529=0.2728818362 |
| GT / sampling | 8k cached样本，GT area=1.8464226356m²；cache seed=null；GT z lift=0.45m |
| 2cm指标 | Recall=6978/8000=0.87225；Precision=3030/3529=0.8586001700；F1=0.8653712624 |
| 双向距离 | GT→recon mean=0.01485927115m、median=0.01068335701m、p90=0.02693136810m；recon→GT mean=0.01006635691m、median=0.00806579085m、p90=0.02235635411m |
| Chamfer | L1=0.0124628140324m；L2=0.000307101618527m² |
| 法向 | PCA k12、estimated=true；angle median=22.26244462°；≤30°=0.6064040805；GT p2plane median=0.007891457002m |
| 脚本 | evaluate_batch2_1_ablation→evaluate_cloud；wrapper将recall/precision/F1的键从`0.02m`改成`0.02`，counts仍是`0.02m`；不能只按键后缀判版本 |

脚本证据：[evaluate_arm](<../../../scripts/evaluate_batch2_1_ablation.py#L315-L350>)。**本轮没有重新跑该评价**，只有报表读数与算术核对。

### 7.1 GT同源来源链

GT由 [build_aircraft_gt:37–47](<../../../scripts/build_aircraft_gt.py#L37-L47>) 的Fus1–Fus5与assembly transforms生成；仿真资产的Blender导出同样读这些transforms并导出active objects：[build_aircraft_blend:159–215](<../../../scripts/build_aircraft_blend.py#L159-L215>)、[OBJ导出:230–247](<../../../scripts/build_aircraft_blend.py#L230-L247>)。USD转换输入该Blender OBJ：[convert:13–16](<../../../scripts/convert_aircraft_usd.py#L13-L16>)。S3分别把USD与GT放大3倍、底部归零：[USD构造](<../../../scripts/build_aircraft_s3_usd.py#L65-L82>)、[GT构造](<../../../scripts/build_aircraft_s3_gt.py#L12-L23>)；GT元数据还明示[source/scale](<../../../assets/aircraft_fuselage_s3_gt.json#L2-L7>)。

因此是**同源CAD/网格的仿真几何一致性评价，不是独立实物计量精度**。本轮未重读大USD/OBJ做几何哈希比对，所以不声称当前二进制逐三角形完全相等。GT accuracy再小也不能替代真实相机噪声、位姿误差、真实分割误差验证。

## 8. 真实样本 B：ρ=−0.18 的否定结果卡

原始：[run6/report.json:5330–5355](<../../../runs/m4_2_2b/quality/run6/report.json#L5330-L5355>)。报告schema=`m4-2.2b.quality.1`，created_utc=2026-11-18T18:06:15Z；最多6 episode、每个最多6**有效录制帧**、合计34帧；map r=0.02m、patch=0.15m、GT8k/lift0.45m。源episode完整预算与成功动作数不在此report统一记录，**未知**，不能写“6×6步扫描”。

| 项 | 原始数值 / 解读 |
|---|---|
| score 对 GT patch median error | 204对；报告Spearman=−0.18092882232792193；弱负关联，不支持误差预测器 |
| cross_view_p90 对 error | 204对；+0.09789315221462849；接近零 |
| 逐patch valid_depth_ratio | usable=0；相关=None；有意不把无效像素伪分到patch |
| 状态 | PROVISIONAL53 / SUPPORTED119 / INCONSISTENT32 / UNKNOWN0 / STALE0 |
| B4 已知可见面积预测 | 144合成候选；+0.8315891005546178；对比的是GT采样z-buffer**可见比例**，不是precision/recall或新表面质量 |

产生方法：[_load_frames](<../../../scripts/run_m4_2_2b_quality_experiment.py#L77-L115>)只纳入meta.valid为真（缺字段默认true）的帧；[replay](<../../../scripts/run_m4_2_2b_quality_experiment.py#L326-L377>)融合前算质量、再target-only融合；[_patch_errors](<../../../scripts/run_m4_2_2b_quality_experiment.py#L172-L194>)算SURFACE中心到GT最近三角面的逐patch median。[_goals](<../../../scripts/run_m4_2_2b_quality_experiment.py#L429-L466>)只保留有GT对应、有限score的patch配对。GT仍是第7节同源网格，不是独立真实精度。

**统计限制必须跟随数字**：脚本 `_spearman` 用 `argsort(argsort(x))` 生成顺序秩，不是含ties平均秩的标准Spearman处理；应标“报告中的Spearman实现”，不把小数精度冒充统计稳健性。源代码见 [159–169](<../../../scripts/run_m4_2_2b_quality_experiment.py#L159-L169>)。B4 `_visible_gt_area` 仅GT采样投影+粗z-buffer，同像素深度差≤0.02m计可见；不是物理renderer逐像素的独立测量：[203–241](<../../../scripts/run_m4_2_2b_quality_experiment.py#L203-L241>)。

状态误差对比（历史报告汇总）：SUPPORTED median7.97mm、PROVISIONAL6.57mm、INCONSISTENT8.11mm，分布不构成可靠分离；[实验报告:34–50](<../../../docs/M4_2_2B_EXPERIMENT_REPORT.md#L34-L50>)。本轮未重新计算三组统计，网页如精选此表应标“历史报告汇总”，优先引用原始ρ卡。

## 9. 给 root 的精选建议与本轮限制

优先做三个小卡片：①双向GT距离图+手算；②四种coverage分母对照；③quality score不是GT精度（ρ=-0.18负结果）。如需细节展开，再放PCA/采样/None和新旧reliability对照。

本轮仅写本证据文件与配套JSON。未做全量test、未跑Isaac、未调用API、未读大点云/GT二进制、未新建实验产物。来源行号基于2026-11-20当前磁盘源码；公式审计可证定义和接线，不能证执行配置、物理可靠性、独立GT精度或统计显著性。
