# M2-B.1 最终报告：架空工作单元、Target/Environment 地图与低角度 Online Greedy NBV

> 日期：2026-11-13  
> 项目：`D:\isaac\embodied_ai`  
> 状态：**实现与实验完成，停止等待验收**。未进入 M2-B.2，未使用 ICP/SLAM/RL。

## 0. 结论摘要

1. **支撑架成功把 S=3 机身抬到 H=0.45 m**，两架固定支撑（Rear x=-0.45 m / Front x=+0.15 m）有真实碰撞体、底座触地、无穿透、0.20 mm 装配间隙；原飞机/GT 资产未改。
2. **Target/Environment 双地图**已接入扫描策略：机身、支架、地面、机器人由 Isaac semantic segmentation 分到目标/环境；支架和地面不再贡献 IG，也不会进入飞机点云。
3. **低角度在线 NBV**每轮从当前 map 重新生成 58 个候选（高/平视/侧低/仰视四族），重算 target-only IG、A* 路径、IK/限位/净空和 `J=IG/(motion+eps)`；12 轮全部 rank 1 选中、全部正增益。
4. GT 评价（S=3 机身，只算可见表面）：
   - visible union **0.39004**（39.00%），occluded 0.60996；
   - accuracy 中位 **0.7795 µm**，5 mm 内 **99.98%**；
   - visible completeness 中位 **1.0499 mm**，5 mm 内 **97.23%**；
   - F-score@5 mm **0.98586**，Chamfer **1.620 mm**；
   - **底部（z ≤ H+0.04 m）可见率 46.38%**。
5. 无支架 A/B（同 12 次策略）：visible union **0.31976**、底部可见率 **10.27%**；支撑架带来 **+7.03 pp 总覆盖、+36.11 pp 底部覆盖**，代价是重建精度中位从 1.11 µm 变为 0.78 µm（仍亚毫米）。
6. 145/145 单测通过；GUI 可在 Isaac 看工作单元/机器人，Open3D 独立窗口看实时彩色点云与候选/选中/路径叠加。

## 1. 边界与复用

- 不改 M1/M2 已验收代码与 canonical；新代码在 `m2b/`、`scripts/`、`tests/`。
- 飞机使用 `assets/aircraft_fuselage_s3.usd` 的 S=3 版本；支撑架独立资产 `assets/m2b1/m2b1_supports.usd`，工作单元 `assets/m2b1/m2b1_workcell.usd` 以引用方式装配（飞机 +0.450 m），原资产 mtime/哈希不变。
- GT 只做离线评价；策略不读 GT、mesh、GT pose 或预生成视角册子。
- 仍禁止：ICP、SLAM、NBV 预生成册子、底盘 teleport、TSDF、移动底盘直接改根 Transform。

## 2. 工作单元审计要点

详见 `docs/M2B1_WORKCELL_AUDIT.md`（303 行，15 表）。

| 项 | 结果 |
|---|---|
| S=3 机身 | 1.718304×0.269928×0.265374 m，底 z=0，原无 collider |
| 地面 | z=0，6×6 m |
| Carter 底盘 | 轮半径 0.240872 m，车顶 0.4204，实跑底盘 z≈0.240 |
| 臂座 | 离地 0.6609 m |
| 原始相机 z | 实跑 0.271–0.287 m |
| 腹面 | 0.4682 m² = GT 面积 25.36% |
| 相机 z=0.27 时腹面可见率 | 0% |
| 支撑高度推荐 | H∈[0.40,0.60]，推荐 0.45–0.50 |
| 支撑架代价 | 机腹 ≥1 眼位 73.3%（无支架 75.9%，−2.6 pp） |

机理：不是地面本身挡视线，而是地面把相机限制在 z>0，而腹面法向 −Z；只有把机身抬到相机上方，腹面才变成正面。

## 3. 支撑架设计与资产

详见 `docs/M2B1_SUPPORT_DESIGN.md`（247 行）与 `preview_design.png`。

- 高度 **H=0.450 m**；站位 Rear x=-0.450、Front x=+0.150；跨距 0.60 m。
- 两站不等高：Rear 接触 z=0.5421 m，Front 接触 z=0.4603 m（差 81.8 mm），避免等高造成 2.9° 倾斜。
- 每架：0.34×0.40×0.02 m 底座 + 立柱 + V 形横梁 + 4 mm 橡胶垫；18 mesh / 18 collision（14 convexHull + 4 精确垫网格）。
- 验证：底座 min z=0，穿透 0，最差截面净距 +0.203 mm，垫到蒙皮 0.235 mm；CoM x=-0.0598 在四接触点凸包内（反力约 0.35W/0.65W）。
- 相机可达：36/36 侧视低眼位 IK 有解；H=0.45 时腹面最差入射角 73.8°（<75°）。
- 风险：腕/臂网格未做精确 self-collision；0.2 mm 是间隙不是夹紧；支架会进点云，必须按语义剔除（已做）；Fus1 段 −42 mm 侧向偏移，若后续修装配需重生成前站。

## 4. Target/Environment 地图

`m2b/mapping/target_env.py`：

- `TargetEnvMap` 持两个同网格 `VoxelMap`：`target` 只收飞机像素，`env` 只收支架/地面/机器人；`update(depth, labels, T_world_from_camera_optical, K)`。
- labels 0=ignore、1=target、2=environment；`split_depth()` 只按 visibility 切分，不会凭空制造深度。
- 地图只来自当前 RGB-D + semantic segmentation；GT 不进入。
- 支架像素遮挡的机身带不会写成 target surface，因此 IG 不会把被支架挡住的部分算作可观测。

语义输入：`CameraSensor(annotators=["rgb","distance_to_image_plane","semantic_segmentation",...])`；`info["idToLabels"]` 给出 `support/aircraft/ground`。实测分到 target 约 1.4–1.6 万像素/帧、env 约 6 万像素/帧。

## 5. 低角度 NBV

`m2b/nbv/view_pool.py`、`target_nbv.py`：

- `LowAngleConfig(standoff=0.55, radii=(1.15,1.45), azimuths=12, eye_height_deltas=(-0.10,-0.04,0.02,0.12,0.26), eye_z_min=0.12, eye_z_max=0.95, base_z=0.24, max_candidates=60)`；
- 四族：`side_low`、`under_low`、`level`、`high`；目标点来自当前 target frontier/surface 聚类，每轮重生成。
- `plan_next_view()` 每轮：候选 → target-only IG（环境遮挡）→ A* → IK/限位/净空 → `score = gain/(path + 0.15·arm_cost + eps)`；不保留 cursor/册子。
- `group_key()` 用于零增益失败组，比 `group_id` 更细，避免一个失败仰视把同半径侧视全部剪掉。
- 改动 `run_m2b1_scan.py` 的世界点云只保留 target 像素；支架/地面点不进入重建。

## 6. Canonical 结果

### 6.1 运行

| 项 | 值 |
|---|---|
| run | `runs/m2b1_canonical_20261113_231016` |
| 决策数 | 12 + init（13 帧） |
| 累计点 | 331,517（target-only） |
| 世界点云 | 每帧 target-only；environment 只进地图 |
| 预估覆盖 | 0.61034 |
| 支撑架 | H=0.45，Rear −0.45 / Front +0.15 |
| 地图 | res=0.02 m，bounds [−1.8,−1.3,−0.2]..[1.8,1.3,1.2] |
| 每轮候选 | 58 左右；可行 55 左右 |
| 选中 | 每轮 rank 1 |

### 6.2 逐轮选择

| iter | family / id | base | IG | actual gain | score |
|---:|---|---|---:|---:|---:|
| 0 | high / t0_high_r1.45_a00 | 1.54,−0.03 | 94 | 198 | 187.48 |
| 1 | level / t0_level_r1.45_a00 | 1.52,−0.03 | 54 | 12 | 273.95 |
| 2 | under_low / t0_under_low_r1.45_a00 | 1.52,−0.03 | 47 | 164 | 401.44 |
| 3 | high / t0_high_r1.15_a00 | 1.30,−0.01 | 76 | 216 | 131.23 |
| 4 | level / t0_level_r1.15_a00 | 1.34,−0.01 | 63 | 365 | 349.52 |
| 5 | under_low / t0_under_low_r1.15_a00 | 1.34,0.01 | 15 | 93 | 121.31 |
| 6 | under_low / t0_under_low_r1.15_a00 | 1.36,0.01 | 18 | 4 | 526.69 |
| 7 | under_low / t0_under_low_r1.15_a11 | 1.206,−0.565 | 44 | 50 | 73.92 |
| 8 | level / t0_level_r1.15_a11 | 1.206,−0.565 | 17 | 52 | 121.96 |
| 9 | level / t0_level_r1.15_a10 | 0.805,−0.986 | 41 | 28 | 62.91 |
| 10 | under_low / t0_under_low_r1.15_a10 | 0.785,−1.006 | 23 | 45 | 96.70 |
| 11 | level / t0_level_r1.45_a10 | 0.935,−1.246 | 19 | 43 | 44.45 |

所有 12 轮 `execution_result=ok`，无失败分类；候选 id 每轮变化，无固定 left/top/right 序列。

### 6.3 GT 指标

| 指标 | 值 |
|---|---:|
| visible union | **0.39004**（39.00%） |
| occluded | 0.60996 |
| accuracy 中位 | **0.7795 µm** |
| accuracy 5 mm 内 | 99.984% |
| visible completeness 中位 | **1.0499 mm** |
| visible completeness 5 mm 内 | 97.23% |
| F-score@5 mm | **0.98586** |
| Chamfer | **1.620 mm** |
| 底部可见率（z≤H+0.04） | **46.38%**（1590/3428） |
| 输出点数 | 331,366 |

底部定义：GT 面积采样点中 world z ≤ 0.49 m 的子集；不是单独“腹部法线”面。

## 7. 无支架 A/B

| 指标 | 有支架 H=0.45 | 无支架 H=0 | Δ |
|---|---:|---:|---:|
| visible union | 0.39004 | 0.31976 | **+7.03 pp** |
| 底部可见率 | 0.46383 | 0.10268 | **+36.11 pp** |
| accuracy 中位 | 0.779 µm | 1.109 µm | −0.33 µm |
| accuracy 5 mm | 99.984% | 99.860% | +0.12 pp |
| completeness 中位 | 1.050 mm | 1.002 mm | +0.048 mm |
| F-score@5 mm | 0.98586 | 0.98739 | −0.0015 |
| Chamfer | 1.620 mm | 1.694 mm | −0.074 mm |
| 点数 | 331,366 | 429,885 | — |

无支架 run：`runs/m2b1_nosupport_20261113_231736`；有支架：`runs/m2b1_canonical_20261113_231016`；汇总 `runs/m2b1_ab_comparison.json`。

结论：支撑架的主要收益是**可见覆盖与底部覆盖**，不是精度；无支架仍能重建侧面，但底部几乎不可见。

## 8. GUI 与实时显示

- Isaac GUI：`scripts/run_m2b1_scan.py --gui --max-iterations 3 --hold-seconds 60 --label m2b1_gui`；截图 `runs/m2b1_gui_workcell.png`（机器人、工作单元、两个支撑架）。
- Open3D：`scripts/live_cloud_viewer.py --dir runs/live_cloud --follow-mode`，独立进程，真实 RGB/Depth/Normal 三种模式，逐点颜色；截图 `runs/m2b1_live_cloud.png`。
- `scripts/publish_live_cloud.py` 的 `publish_plan()` 叠加绿候选、红选中、黄 A* 路径、蓝 base；扫描中实时更新。
- 注意：Isaac 原生 `UsdGeom.Points` 的逐点颜色不可靠，GUI 点云仅作辅助；彩色主显示在 Open3D。

## 9. 测试与可复现

- 全仓 `python -m unittest discover -s tests -v`：**145 tests OK**（日志 `runs/unit_tests_m2b1.log`）。
- 新增/修改：
  - `m2b/mapping/target_env.py`、`m2b/nbv/view_pool.py`、`m2b/nbv/target_nbv.py`；
  - `m2b/mobile/robot.py`：`semantic_labels()`；
  - `scripts/run_m2b1_scan.py`、`scripts/evaluate_m2b1.py`；
  - `tests/test_m2b1_mapping.py`、`tests/test_m2b1_nbv.py`（27 条）。
- 复现：
  ```powershell
  cd D:\isaac\embodied_ai
  $env:OMNI_KIT_ACCEPT_EULA='YES'
  D:\isaac\sim62\Scripts\python.exe scripts\run_m2b1_scan.py --headless --max-iterations 12 --label m2b1_canonical
  D:\isaac\sim62\Scripts\python.exe scripts\evaluate_m2b1.py runs\m2b1_canonical_<timestamp> --lift-h 0.45
  # 无支架 A/B
  D:\isaac\sim62\Scripts\python.exe scripts\run_m2b1_scan.py --headless --max-iterations 12 --no-supports --label m2b1_nosupport
  D:\isaac\sim62\Scripts\python.exe scripts\evaluate_m2b1.py runs\m2b1_nosupport_<timestamp> --lift-h 0.0
  ```

## 10. 已知限制

1. **无完整机械臂网格 self-collision/规划**：净空只查 6 个关节原点与粗采样；腕壳离地未证明。
2. **支撑架遮挡** 2.6 pp（机腹 ≥1 眼位 73.3% vs 75.9%）；横梁窄带仍会进入 env 地图。
3. **底部覆盖 46.4%** 不是 100%；12 个视角 + 支撑架限制，仍有侧面/支架遮挡。
4. **无支架 A/B 不等视觉条件**：同一策略、同 12 次决策，但目标高度不同；是工作单元 A/B，不是同视角对照。
5. **语义标签来自 Isaac 仿真器**：作为感知层输入，不是真实分割网络；未做标签噪声鲁棒性。
6. **底盘到位容差 0.15 m、轮滑 4–5%**；支撑架只做静力/几何接触，未做长期夹紧/振动。
7. Isaac 原生 Points 颜色不可靠；Open3D 才是彩色主显示。

## 11. 产物索引

| 类型 | 路径 |
|---|---|
| 审计 | `docs/M2B1_WORKCELL_AUDIT.md` |
| 支撑架设计 | `docs/M2B1_SUPPORT_DESIGN.md` |
| 工作单元资产 | `assets/m2b1/m2b1_workcell.usd` |
| 支撑架资产 | `assets/m2b1/m2b1_supports.usd` |
| 验证 JSON | `assets/m2b1/m2b1_support_validation.json`、`m2b1_support_parts.json` |
| 有支架 canonical | `runs/m2b1_canonical_20261113_231016` |
| 无支架 A/B | `runs/m2b1_nosupport_20261113_231736` |
| A/B 汇总 | `runs/m2b1_ab_comparison.json` |
| GUI 截图 | `runs/m2b1_gui_workcell.png` |
| Open3D 截图 | `runs/m2b1_live_cloud.png` |
| 测试日志 | `runs/unit_tests_m2b1.log` |

## 12. 停止条件

M2-B.1 按任务书在“12+ 在线决策 + GT 评价 + A/B + GUI + 报告”后停止。未进入 M2-B.2，未做多机器人/移动底盘新算法/RL。
