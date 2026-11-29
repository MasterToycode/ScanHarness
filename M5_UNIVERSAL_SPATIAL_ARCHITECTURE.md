# M5 Universal Spatial Architecture

日期：2026-11-23
状态：实现版（三类几何 mock Pilot 已完成；真实 API Pilot 待费用批准，见实验报告）

## 1. 目标与边界

本层把原有飞机专用扫描闭环升级为**对象无关**的 coarse-to-fine 自主扫描：

```text
initial RGB-D -> object frame -> generic coarse regions -> directional candidates
-> real robot captures -> generic region rows -> real-VLM global choice
-> region-aware candidates -> local NBV -> execution -> fusion -> re-plan
-> independent completion assessment
```

约束（来自任务书）：

- 不重写 `scan_loop_v2`、低层运动、VLM provider/validator、Snapshot/VersionVector；
- 不把 TOP/BELLY/NOSE/TAIL 或固定 48 region 写进通用路径；
- GT 只允许离线评价，不进入 VLM 输入、候选或在线 gate；
- `STOP_BUDGET`、安全停止、无可行候选都不等于 COMPLETE。

旧飞机路径保留为 Legacy Adapter：`region_binding_enabled` + 非 generic 分支仍然调用
`coarse_to_fine_regions.py`，`generic_spatial_enabled=False` 时行为不变。

## 2. 模块划分

| 模块 | 职责 | 状态 |
|---|---|---|
| `agent_harness/generic_spatial.py` | ObjectFrameV2、GenericGrid、DirectionalViewRegion、GenericRegion、probe specs、coarse readiness/model | 新，70 tests |
| `agent_harness/scan_loop_v2.py` | 每步构造 generic state、region_index、probes、VLM metadata、v2 gate 调用 | 增量接入 |
| `agent_harness/candidates.py` | `region_probes` 生成无 SURFACE 区域的候选；候选携带 `target_region_ids` | 增量 |
| `agent_harness/viewpoint_manager.py` | 把 region probe 与 patch 候选合并到同一 pool | 增量 |
| `agent_harness/coarse_to_fine_policy.py` | COARSE 几何阶段；FINE 真实 VLM；FINE→EXPAND_COARSE 有界回退 | 增量 |\n| `agent_harness/coarse_map_view.py` | 从 fine VoxelMap 只读聚出 0.08 m 三态 coarse 视图（UNKNOWN 不压成 FREE） | 新，6 tests |
| `agent_harness/prompts/global_reconstruction_v5.md` | 通用 region/object frame/band 语义与动作契约 | 新 |
| `agent_harness/completion_gate_v2.py` | 五类证据独立 gate | 新，80 tests |
| `agent_harness/vlm_live.py` | 提示词上下文增加 object_frame/band_coverage/coarse_readiness | 增量 |
| `scripts/make_m5_generic_scenes.py` | 程序化 mug/chair 场景（无 GT 初始化） | 新 |
| `scripts/evaluate_m5_scan_experiment.py` | 离线 GT 评价（只在此读 GT）；`scripts/render_m5_report.py` 出图 | 复用/扩展 |

## 3. 空间表示

### 3.1 ObjectFrameV2

- 输入：当前累计 SURFACE 点（传感器证据，不允许 GT/STL）。
- 输出：`origin`、右手 `axes`、`extent`、`confidence`、`source`(`pca`/`world`)、`frame_id`、`version`。
- `source="world"` 是重力对齐回退：不声称旋转，confidence=0。
- `stable_update(previous,new)`：旋转 >20° 或任一 extent 变化 >25% 时保持旧 frame，否则接受并 version+1；`frame_id` 不变。
- 稳定 ID 的边界：同一 episode 内 cell id 稳定；跨 episode 以 `frame_id=episode_id` 区分，不冒充跨物体同一身份。

### 3.2 GenericGrid（Coarse View Region）

- 归一化 OBB 按 `target_cell_m` 分格；每轴 bins=clamp(round(extent/cell),1,max_cells)；
  cell 下限 `4*resolution`，避免小于融合分辨率。
- id 形状：`obj_<frame_id>_l0_<ix>_<iy>_<iz>`，扁平顺序 `(ix*ny+iy)*nz+iz`。
- 每格是 Coarse View Region：不依赖已有 SURFACE，决定“从哪里看”。
- `observed_fraction` 是 3×3×3 子格占用代理，不是 GT coverage。
- 状态阶梯：`UNOBSERVED -> COARSE_OBSERVED -> NEEDS_FINE_SCAN -> WELL_RECONSTRUCTED`；
  `BLOCKED` 由运动层携带；`UNCERTAIN` 由后续阶段写入。

### 3.3 Directional view sectors

- `fibonacci_directions(16)` 生成近均匀球面方向（数量 12–24，可配）。
- 每个方向对应一组“从该方向可见的 cell”；`feasible` 在 generic 路径先置 True，
  真正的可达性仍由候选生成/IK/safety/运动过滤，方向本身不授予执行权。
- `observation_count/observed` 用来表达粗扫阶段方向覆盖；captures 由真实有效观测推进。

### 3.4 三层 Region

1. **Coarse View Region**：GenericGrid + view sectors（上文）。
2. **Fine Geometry Region**：保留现有 patch/SURFACE 质量链路（completeness/reliability），
   本层不重建第二套几何。
3. **Semantic Region**：VLM 的假设层。当前实现用 generic cell 上的
   `structural_hypothesis`/`hypothesis_confidence` 表达；VLM 选 region 只是先验，
   不写 SURFACE，不改变三态地图。

## 4. 候选生成（关键接口）

`candidates.generate(..., region_probes=())`：

```text
generic_region_probe_specs(rows, views, max_regions)
 -> GenericProbe(region_id, point_world, directions, priority)
 -> _Target(region ids, point, directions)
 -> visibility/FOV/standoff/IK/A*/safety
 -> GeneratedCandidate(target_region_ids=..., candidate_id=gc_reg_<region>_...)
```

- probe 的 `point_world` 是 cell 中心，方向是 cell 外向视线；**即使该 cell 的
  observed_surface_count==0 也能生成候选**。
- 候选仍必须通过原有 Feasibility/安全 gate；VLM 指定区域不能绕过。
- 同一 Region 无可行候选时，policy 的 region goal 会被 validator/executor 拒绝，
  循环用局部 NBV 或换 region，不允许无限 REVISIT。

## 5. 阶段策略

`CoarseToFinePolicy`：

- COARSE：不调用 API，按 region novelty + predicted total gain + 短基座距离选 `SELECT_VIEW`；
  `generic_coarse_ready` 为真才切 FINE，或达到 `max_coarse_steps` 的硬保护。
- FINE：每次有效观测后调用真实 VLM；`metadata.scan_stage="FINE"`。
- `FINE→EXPAND_COARSE`：当 generic 表仍报告 `coarse_readiness.ready=false` 且
  `region_coverage_fraction<0.85`，且已连续 fine 决策 ≥4，切回 COARSE；最多
  `max_coarse_expansions=2` 次，避免振荡。
- 所有 coarse/fine 决策仍走原 validator/executor；coarse 决策 note 明确
  “stage transition, not completion”。

## 6. 快照与 VLM 输入

每步写入 `metadata`（仅在 generic/region binding 开启时）：

- `region_table_version="m5.generic.regions.1"`
- `object_frame`：frame.as_dict()
- `region_index`：generic rows（含 cell/status/observed counts/fine support/
  expected_presence/evidence_source）
- `band_coverage`：按第一轴分带的 observed surface 分布（均匀=1）
- `coarse_readiness`：ready/reasons/metrics
- `coarse_model`：frame + rows + views 摘要（26 字段）
- `structural_hypotheses`、`region_coverage_fraction`、`pose_drift_proxy_m`

VLM 侧（`vlm_live._context_text`）已经发送：RGB、真实地图点云四视图
（XY/XZ/YZ/isometric）、completeness/reliability 热图、候选分布、frontier 分布、
region_index、object_frame、band_coverage、coarse_readiness、候选与历史。
GT 不在任何字段中。

Prompt v5 明确：object frame 由传感器测量；generic region 不是语义部件；
未观测 cell 可以选；假设不能冒充 SURFACE；预算/安全停止不是 COMPLETE。

## 7. 独立 Completion Gate v2

`CompletionGateV2` 五类证据（全部 PASS 才可能 COMPLETE）：

| 证据 | 关键量 | 消费者 |
|---|---|---|
| Coverage | surface voxels、undone、directional coverage、每 band coverage、unobserved/high-value region | `CompletionGateV2` |
| Quality | well-observed patch、sampling adequacy、boundary、plane stability | 同上 |
| Consistency | cross-view residual、point-to-plane、overlap proxy、pose drift proxy、depth valid | 同上 |
| Residual value | feasible count、best gain、remaining surface、recent growth、failures | 同上 |
| Structural | VLM 假设置信度/是否被观测支持、region coverage、underside-like unresolved | 同上 |

- 缺指标 → `UNKNOWN` → `UNCERTAIN`；feasible=0 → FAIL，不能 COMPLETE；
- `stable_rounds=2` 连续确认才 COMPLETE；预算/执行失败路径永不 COMPLETE；
- `overlap_ratio` 在缺省时用 `1-undone_surface_fraction` 代理，`pose_drift_proxy_m`
  取最近执行的 max position error；两者在报告中标注为代理，不是新测量。

**未标定**：v2 的阈值是工程起始值，没有用 GT 标定；这与旧 calibrated gate
（`configs/completion_gate_calibrated.json`）不同。旧 gate 继续作为 shadow/enforce
的第二意见，不因 v2 而放宽。

## 8. 已知限制（必须写进报告）

1. **Coarse 层是只读聚合视图，不是独立持久化地图**：`agent_harness/coarse_map_view.py`
   从同一 0.02 m `VoxelMap` 按 0.08 m 聚合出三态视图（SURFACE > FREE > UNKNOWN，
   UNKNOWN 不会聚成 FREE），并附到 `metadata.coarse_model.coarse_map` 供 VLM 使用；
   fine 仍是唯一真值。没有第二份可独立更新的 coarse voxel 存储，也没有 coarse-only
   的回写路径。
2. **方向覆盖是证据代理**：view region `observed` 由该方向目标 cell 是否已有
   SURFACE 推出，不是相机真实视线日志；captures 只用于 readiness 计数。
3. **band_coverage 是分布代理**：均匀分布=1，不等于“该带已完整扫描”。
4. **Completion v2 未标定**，且 consistency 的 overlap/pose 是代理；没有一次
   真实 COMPLETE 被验证。
5. **对象资产**是程序化 mug/chair（pedestal 支撑），不是真实扫描件；mug/chair
   的 GT 仅离线用于评价（若提供）。
6. **VLM 假设层**目前只有 per-cell baseline 置信度，没有持久化 VLM 语义假设历史；
   prompt 要求模型引用 region id，但不强制产生新假设。
7. 低层运动仍是冻结 M2-B4 栈：长路径会 timeout，near-base 过滤是工程规避，
   不是通用运动能力提升。

## 9. 数据流与版本

```text
RGBD frame + actual FK
 -> TargetEnvMap (0.02 m, UNKNOWN/FREE/SURFACE + done mask)
 -> generic_step():
      surface_points -> ObjectFrameV2 (stable_update)
      -> GenericGrid -> view regions -> GenericRegion rows
 -> region_index -> region probes -> candidates
 -> VLM (FINE) -> ScanDecisionV2 -> Validator -> Executor
 -> capture -> fusion -> map_version+1 -> next generic_step
 -> completion_gate_v2.evaluate(snapshot)
```

同一 map version 内不重复计入 surface growth；`region_id` 只依赖 frame_id+cell；
frame 更新被 `stable_update` 限制，避免地图更新导致区域身份漂移。

## 10. 开关

`LoopConfigV2`：

```text
generic_spatial_enabled=False
generic_cell_m=0.10
generic_max_cells_per_axis=6
generic_direction_count=16
generic_min_direction_coverage=0.40
generic_max_remaining_high_value=12
generic_max_coarse_expansions=2
completion_v2_mode="off"   # off|shadow|enforce
completion_v2_stable_rounds=2
```

CLI：

```powershell
python scripts\run_m4_2_live_scan.py --headless --policy generic_c2f `
  --scene-usd assets\m5_generic\mug_scene.usd --generic-spatial `
  --completion-v2-mode shadow --completion-gate-mode shadow `
  --completion-gate-config configs\completion_gate_calibrated.json `
  --max-steps 0 --wall-clock-budget-s 1800 `
  --max-attitude-drift-deg 10 --max-yaw-drift-deg 20 `
  --label m5_generic_mug
```

`--policy generic_mock` 用 Mock 内层仅验证阶段/候选/元数据，不产生 API 费用。

