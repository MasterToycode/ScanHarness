# M5 Implementation Report — Universal Coarse-to-Fine Autonomous Scanning

日期：2026-11-23。对象：`D:\isaac\embodied_ai`。

## 1. 结论先行

- 已完成 **通用空间表示 + 通用粗扫策略 + Region-aware 候选 + Completion Gate v2** 的第一版接入，旧飞机
  coarse-to-fine 路径保留为 `--policy coarse_to_fine`，新通用路径为 `--policy generic_c2f` / `generic_mock`。
- 真实 Isaac 冒烟已证明：同一套通用代码在 **mug（杯+把手）** 与 **chair（椅）** 上都能从零开始生成
  `obj_<frame>_l0_...` 区域；aircraft 在 8 次捕获后 readiness 自主进入 FINE，mug/chair 到 8 步 coarse cap 仍
  未 ready，由 cap 切 FINE。没有写死 48 区、没有飞机语义、没有 GT 初始化。
- **真实 API 飞机验证已完成**（2026-11-24）：`m5_generic_aircraft_real2_20261124_010759`
  45 步 / 43 次 deepseek-flash，GT recall@2 0.9821、precision@2 0.9789、Chamfer 8.56 mm；
  终止是墙钟 `STOP_BUDGET`，不是 COMPLETE。详见 `M5_REAL_API_AIRCRAFT_RUN.md`。
- **尚未完成**：mug/chair 的真实 API Pilot、与 Local Greedy 的跨物体配对实验、五类证据阈值的
  GT 校准、不可达区域的 BLOCKED 语义。因此本报告不声明 M5 十项能力全部 PASS。

## 2. 修改文件与原因

### 新增模块

| 文件 | 作用 | 行数 |
|---|---|---|
| `agent_harness/generic_spatial.py` | 通用 ObjectFrameV2 / GenericGrid / view sectors / region 表 / region probes / generic coarse readiness | 1401 |
| `agent_harness/completion_gate_v2.py` | 五类证据的独立 Completion Gate（Coverage/Quality/Consistency/Residual/Structural） | 996 |
| `agent_harness/coarse_map_view.py` | fine VoxelMap 的只读 0.08 m coarse 三态聚合视图 | 137 |
| `agent_harness/prompts/global_reconstruction_v5.md` | 面向通用区域的 VLM 输出契约 | — |
| `tests/test_generic_spatial.py` | 70 tests | — |
| `tests/test_completion_gate_v2.py` | 80 tests | — |
| `tests/test_coarse_map_view.py` | 6 tests | — |
| `tests/test_m5_generic_loop.py` | 8 tests，验证 loop 接入、阶段切换与增益反馈 | — |
| `scripts/make_m5_generic_scenes.py` | 程序化生成 mug / chair 场景 USD | — |
| `scripts/export_m5_gt_obj.py` | 仅离线：把 USD 网格三角化导出 GT OBJ | — |

### 修改模块（最小侵入）

| 文件 | 修改 |
|---|---|
| `agent_harness/scan_loop_v2.py` | 新增 generic 状态与 `_generic_step`；`_region_probes` / `_coarse_region_rows` / `_region_index` / `_coarse_model` 的 generic 分支；`_attach_coarse_model` 注入 `object_frame`、`band_coverage`、`coarse_readiness`、`region_coverage_fraction`、`high_value_unobserved_count`、`pose_drift_proxy_m`；`_completion_v2_report` 与 enforce 终止；decision history 记录 `position_error_m` |
| `agent_harness/coarse_to_fine_policy.py` | Generic region 的 band 统计；`_ready` 优先读 `coarse_readiness`；FINE → EXPAND_COARSE（`max_coarse_expansions=2`） |
| `agent_harness/vlm_live.py` | VLM 输入增加 `cell`、`object_frame`、`band_coverage`、`coarse_readiness` |
| `agent_harness/global_planner/contracts.py` / `policy.py` | Prompt 版本升到 v5 |
| `scripts/run_m4_2_live_scan.py` | 新增 generic / completion-v2 CLI；`generic_c2f`、`generic_mock` 策略 |
| `scripts/evaluate_m5_scan_experiment.py` | `--episode` 过滤，避免跨物体 GT 混算 |

低层运动、IK/FK/A*、safety gate、R2.1/R5.1/R5.2 验收逻辑均未改。

## 3. 数据流

```text
Initial RGB-D
  -> target_map.surface_points()
  -> ObjectFrameV2（PCA；失败则 world frame，source 如实记录）
  -> GenericGrid（OBB 归一化 3D cell，cell 大小按尺寸与分辨率自适应）
  -> View regions（Fibonacci 16 方向；每个方向记录 observation_count）
  -> GenericRegionRow（无 SURFACE 的 cell 也可作为 probe）
  -> CoarseToFinePolicy(COARSE)：选 view/region，不调 API
  -> 真实运动（候选仍过 feasibility / IK / safety）
  -> RGB-D + 融合
  -> readiness（captures / direction coverage / region coverage / stability）
  -> FINE：真实 VLM 读 object_frame + region table + 点云视图 + 候选
  -> VLM 选 region / candidate；harness 校验目标，死目标回退局部 NBV
  -> Completion Gate v2（五类证据，独立于 VLM）
  -> COMPLETE / INCOMPLETE / BLOCKED / UNCERTAIN / STOP_BUDGET
```

## 4. 已实现的通用性要点

1. **Region 身份**：`obj_<frame_id>_l0_<ix>_<iy>_<iz>`，无 `fus_*`；cell 数由 OBB 尺寸与 `generic_cell_m`
   决定，`generic_max_cells_per_axis` 封顶。杯子实际得到 4×3×4=48 cell（巧合，不是写死）。
2. **无 SURFACE 也可探索**：`generic_region_probe_specs` 从 cell 中心与视方向生成候选种子；mug 第 1 步
   就执行了 `gc_reg_..._l0_3_1_2_...`，证明“未出现 SURFACE 的区域”能进入候选池。
3. **阶段循环**：COARSE → FINE（readiness）→ 若 FINE 连续 4 步仍 readiness=False 且 region coverage
   < 0.85，则 EXPAND_COARSE（最多 2 次）→ FINE。
4. **Completion 独立**：VLM 只能通过 `STOP_COMPLETE` 提议，最终判定由 Gate v2 做；缺证据返回
   UNKNOWN/UNCERTAIN，预算耗尽返回 STOP_BUDGET，执行失败返回 STOP_EXECUTION_FAILURE。
5. **GT 隔离**：GT OBJ 只在 `export_m5_gt_obj.py` 与 `evaluate_m5_scan_experiment.py` 的离线路径读取；
   loop、policy、VLM 输入均无 GT 字段。

## 5. 已验证内容

| 项目 | 结果 |
|---|---|
| `tests/test_generic_spatial.py` | 70 tests OK |
| `tests/test_completion_gate_v2.py` | 80 tests OK |
| `tests/test_coarse_map_view.py` | 6 tests OK |
| `tests/test_m5_generic_loop.py` | 8 tests OK |
| 目标集（generic + gate v2 + c2f policy + loop + generic loop） | 175 tests OK |
| 全量回归 | **1644 tests OK**（`_scratch/m5_full7.log`） |
| mug 场景加载 | `mesh_prims=6`，首帧 `target_px=7771` |
| chair 场景加载 | `mesh_prims=10`，首帧 `target_px=21646` |
| mug generic 8 步（旧阈值） | 6 次捕获后 `ready=True region_cov=0.58 captures=6` 进 FINE；阈值已收紧，见下行 |
| chair generic 10 步（旧阈值） | 6 次捕获后进 FINE；收紧后改为 8 步 cap |
| mug generic 20 步 | 8 个 coarse 步后由 cap 切 FINE；GT recall@2 0.9086 / @4 0.9464，precision@2 0.9886 |
| chair generic 20 步 | 8 个 coarse 步后由 cap 切 FINE；GT recall@2 0.7144 / @4 0.8216，precision@2 1.0000 |
| aircraft generic 20 步 | 8 次捕获后 ready；GT recall@2 0.9138 / @4 0.9895，precision@2 0.9676 |

## 6. 已知限制（必须写进验收）

1. **不是真正的双分辨率地图**：当前 coarse view 由同一张 0.02 m target map 的 SURFACE 点聚合而来，
   没有独立的 coarse voxel 层；`fine_support_ratio` 用 done 点支持率代理。
2. **方向覆盖是代理**：view region 的 `observation_count` 由“最近新增 SURFACE 所属方向”标记，
   `directional_coverage` 不等于相机真实朝向覆盖率；band coverage 只是 cell[0] 的占用比例。
3. **Completion Gate v2 阈值未校准**：23 个字段都是工程起始值；没有一条真实 episode 触发 COMPLETE，
   所以“COMPLETE 准确性”未被验证。不得在报告里写“校准完成”。
4. **VLM 假设层很薄**：`structural_hypotheses` 目前由高置信 cell + expected_presence 组成，
   没有独立的语义假设生成器；VLM 的语义判断尚未结构化回写为可验证假设。
5. **程序化资产**：mug/chair 是 pxr 生成的简化几何，不等于真实物体；材料、纹理、透明件均未覆盖。
6. **低层运动未改**：长路径底盘失效仍是共同上限（旧 aircraft Pilot 中 2.2–2.3 m 误差）。
   通用策略通过 near-base 过滤缓解，但没有修复底盘。
7. **真实 API 未在通用对象上调用**：M5 通用路径的 VLM prompt v5 只做了 mock 接线，尚无一次真实
   deepseek-flash 调用；需要费用批准后补一轮。

## 7. 复现命令

```powershell
# 程序化场景（已生成过可跳过）
& D:\isaac\sim62\Scripts\python.exe scripts\make_m5_generic_scenes.py

# mug / chair generic mock（无 API 费用）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_live_scan.py --headless --policy generic_mock --max-steps 12 --scene-usd assets\m5_generic\mug_scene.usd --completion-v2-mode shadow --completion-gate-mode shadow --completion-gate-config configs\completion_gate_calibrated.json --coarse-completion-mode shadow --label m5_generic_mug12

# 离线 GT 评价（GT 只在这里读）
& D:\isaac\sim62\Scripts\python.exe scripts\evaluate_m5_scan_experiment.py --episode-root runs\m5_generic\experiments --out runs\m5_generic\evaluation\mug --gt assets\m5_generic\mug_gt.obj --gt-lift 0.0 --episode m5_generic_mug12
```

## 8. 文件清单（实现部分）

- `agent_harness/generic_spatial.py`
- `agent_harness/completion_gate_v2.py`
- `agent_harness/coarse_map_view.py`
- `agent_harness/prompts/global_reconstruction_v5.md`
- `agent_harness/scan_loop_v2.py`（generic 分支与 v2 接入）
- `agent_harness/coarse_to_fine_policy.py`（generic readiness / EXPAND_COARSE）
- `agent_harness/vlm_live.py`（generic 输入）
- `scripts/make_m5_generic_scenes.py`
- `scripts/export_m5_gt_obj.py`
- `scripts/run_m4_2_live_scan.py`（generic/v2 CLI）
- `scripts/evaluate_m5_scan_experiment.py`（`--episode`）
- `tests/test_generic_spatial.py`
- `tests/test_completion_gate_v2.py`
- `tests/test_coarse_map_view.py`
- `tests/test_m5_generic_loop.py`
- `assets/m5_generic/{mug_scene.usd,chair_scene.usd,mug_gt.obj,chair_gt.obj}`









