# M1-B1 最终报告：固定机身的多视角 RGB-D 采集与真实位姿点云融合

## 0. 交付摘要

M1-B1 已完成 **B1-A（多视角采集）** 与 **B1-B（真实位姿驱动的点云融合）**，没有使用 ICP、TSDF、Marching Cubes、Mesh 重建、SLAM、机械臂、移动底盘、NBV、路径规划或 ROS 2。

- 采集：同一台虚拟 `RtxCamera` + `CameraSensor`，640×480，14 个视角（前/中/后 × 4 方位 + 机头/机尾），每视角 8 件产物。
- 融合：逐帧读取世界系 PLY，校验坐标系后拼接、1.5 mm voxel downsample，再裁剪到机身包围盒；总点数 4,107,799 → 2,228,035（voxel）→ 46,173（机身裁切）。
- GT：使用与 USD 同源的 `aircraft_fuselage_gt.obj`；精度中位 **1.209e-6 m**，可见完整度中位 **0.661 mm**，Chamfer **0.872 mm**，5 mm F-score **0.995**。
- 测试：56 个不依赖 Isaac Sim 的 unittest 全部通过（日志 `runs/unit_tests_final.log`）。
- canonical 数据：`runs/m1b1_canonical_20261113_145240/`。

> **GT 同源声明**：GT 网格与 Isaac 场景 USD 来自同一套 Eclipson Model Z STL 装配。accuracy 主要验证“RGB-D 采集 → 位姿 → 反投影 → 世界系”链路与渲染几何一致，不是源网格制造精度的独立证据。可见完整度使用渲染深度做可见性筛选，相对更有独立性。

## 1. 任务边界与完成情况

| 要求 | 完成情况 |
|---|---|
| B1-A 同一台 RGB-D 相机、可配置多视角 | 14 视角，配置 `configs/multiview_scan.toml` |
| 支持指定世界位置、LookAt、方位/俯仰、预设列表 | `ViewpointConfig` + `generate_viewpoints()` |
| 移动后渲染预热、数据对应当前位姿 | `MultiViewCameraController`：5 次 update，actual vs commanded ≤1e-5 m / 1e-3°；采集后再验漂移 |
| 每视角 8 件 + frame_id/timestamp | 每帧目录含 `RGB.png`、`Depth.npy`、`Depth.png`、`intrinsics.json`、`camera_pose.json`、`metadata.json`、`pointcloud_camera.ply`、`pointcloud_world.ply` |
| 复用 Geometry Layer | 直接调用 `reconstruct_frame()`，未改 `geometry.py` |
| 真实位姿融合、Voxel Downsampling、可选离群过滤 | `fusion.py`；本轮未开启离群过滤 |
| 禁止 ICP | 未使用 ICP；每个点云已在 world 系 |
| GT 区分可见/遮挡/完整 | `multiview/evaluation.py` 输出 union visible、occluded、theoretical full |
| Accuracy / Completeness / Chamfer / F-score | 全部输出到 `multiview_evaluation.json` |
| 可视化与最终 PLY | `fused_pointcloud.ply`、`fused_scene_pointcloud.ply`、`fused_cloud.png`、`fused_vs_gt.png`、`views_overview.png` |
| 完成后停止 | 本报告为终点，不进入 TSDF/Mesh/SLAM/机器人阶段 |

## 2. 软件架构

```text
rgbd_recon/
├─ types.py / transforms.py / geometry.py / io.py / evaluation.py
├─ sim/
│  ├─ camera.py        # RtxCamera + CameraSensor；新增 refresh()/set_world_pose()
│  ├─ capture.py       # warm-up 轮询 RGB/Depth
│  └─ scene.py         # AircraftSceneSpec / build_aircraft_scene
└─ multiview/
   ├─ viewpoints.py    # ViewpointConfig / ViewSpec / generate_viewpoints
   ├─ controller.py    # 位姿设置、预热、actual/commanded 校验、逐帧采集
   ├─ sequence.py      # 序列目录、每帧 8 件写入、文件完整性检查
   ├─ fusion.py        # world 点云校验、拼接、voxel、可选离群
   └─ evaluation.py    # 多视角可见性并集、accuracy/completeness/Chamfer/F-score

scripts/
├─ run_multiview_scan.py / .ps1
└─ fuse_pointclouds.py

configs/multiview_scan.toml
```

数据流：

```text
ViewpointConfig ──> generate_viewpoints()
        │
        ▼
MultiViewCameraController.apply_view()  ← RGBDCamera.set_world_pose()
        │  app.update() × warmup；refresh()；actual vs commanded
        ▼
capture_frame() ──> RGBDFrame ──> reconstruct_frame() ──> 2 个 PointCloud
        │
        ▼
write_view() ──> views/view_XXX/{8 files + metadata}
        │
        ▼
fuse_sequence() ──> world 拼接 ──> voxel ──> aircraft bbox 裁剪
        │
        ▼
evaluate_multiview() + Open3D 截图
```

## 3. 坐标系与位姿

沿用 M1-A 的显式约定，没有新增隐式翻转：

- `Transform`：`p_to = R_to_from @ p_from + t_to_from_m`；`from_frame`/`to_frame` 必须明确。
- 世界系 `world`：Isaac 世界，Z 上，米。
- USD 相机系：X 右、Y 上、−Z 前。
- 光学系 `camera_optical`：X 右、Y 下、+Z 前；反投影使用此系。
- `RGBDFrame.camera_pose` 固定是 `T_world_from_camera_optical`。
- `look_at_rotation()` 返回 USD 相机系；控制器写入前显式 `@ usd_from_optical().rotation` 转成光学系，避免 180° 约定错配。
- 每个视角的实际位姿在 `refresh()` 后读回，写入 `metadata.json` 的 `pose.actual_pose`；采集后再读一次，记录 `pose_drift_during_capture`。

本轮修复了一个真实问题：控制器最初把 `look_at_rotation()` 的 USD 系旋转直接当 optical 系比较，第二视角报 `rotation error 1.800e+02 deg`。修复方式是显式乘以 `usd_from_optical().rotation`；修复后两视角 smoke 与 14 视角全序列的 actual/commanded 误差为 0，位姿移动检查全部通过。

## 4. 视角设计

`configs/multiview_scan.toml` 的关键配置：

| 项 | 值 |
|---|---:|
| 分辨率 | 640×480（`resolution_hw=(480,640)`） |
| 机身中心 | `(0, 0, 0.30) m` |
| 长轴 | `auto`，实测 `x`（机身长 0.5728 m） |
| 站点分数 | `0.55, 0.0, -0.55` |
| 方位角 | `45°, 135°, 225°, 315°` |
| 俯仰角 | 环视 25°，端视 12° |
| 距离 | 环视 0.65 m，端视 0.65 m |
| 地面净空 | 0.12 m |
| 视角数 | 3×4 + 2 = 14 |

视角列表：

```text
front_az045, front_az135, front_az225, front_az315
mid_az045,   mid_az135,   mid_az225,   mid_az315
rear_az045,  rear_az135,  rear_az225,  rear_az315
nose_end, tail_end
```

目标点按站点沿机身长轴偏移；环视方向 `dir=cos(az)*long_axis + sin(az)*side`，再叠加俯仰。所有 eye 的 Z 都高于地面净空；机头/机尾沿 ±X 端视。扩展 24/36 视角只需改 TOML 的方位/站点列表，不需要改采集核心。

## 5. 采集结果

canonical：`runs/m1b1_canonical_20261113_145240/`

- 14 个视角全部采集成功，`all_checks_passed=true`；完整控制台与阶段日志在序列根 `run.log`。
- 每视角 307,200 像素；端视 209,988/211,411 有效像素（其余视角地面填满视场，307,200 全有限）。
- 总有效深度像素 4,107,799；每帧 `frame_id`、`timestamp`、`intrinsics`、`camera_pose` 齐全。
- 除首帧外，所有视角 `moved_from_previous` 非空：相对上一视角平移 0.80–1.84 m，旋转 46.75–180°，说明相机确实移动且不是复用旧位姿。
- 每帧 `pose_drift_during_capture` 均为 0。
- 相机内参保持 `fx=888.8888484166017`、`fy=888.8888790774249`、`cx=319.5`、`cy=239.5`；`fx/fy≈1`。

逐视角数据：

| frame | view | valid pixels | wall (s) |
|---|---|---:|---:|
| view_000 | front_az045 | 307,200 | 0.41 |
| view_001 | front_az135 | 307,200 | 0.23 |
| view_002 | front_az225 | 307,200 | 0.15 |
| view_003 | front_az315 | 307,200 | 0.15 |
| view_004 | mid_az045 | 307,200 | 0.14 |
| view_005 | mid_az135 | 307,200 | 0.14 |
| view_006 | mid_az225 | 307,200 | 0.14 |
| view_007 | mid_az315 | 307,200 | 0.14 |
| view_008 | rear_az045 | 307,200 | 0.14 |
| view_009 | rear_az135 | 307,200 | 0.14 |
| view_010 | rear_az225 | 307,200 | 0.14 |
| view_011 | rear_az315 | 307,200 | 0.14 |
| view_012 | nose_end | 209,988 | 0.13 |
| view_013 | tail_end | 211,411 | 0.12 |

## 6. 融合过程

1. `load_world_clouds()`：逐视图读取 `metadata.json` 与 `pointcloud_world.ply`，校验：
   - `coordinate_frames.world == "world"`
   - `coordinate_frames.camera == "camera_optical"`
   - `camera_pose.to_frame == "world"`
   - PLY 点数与 metadata `world_points` 一致。
2. `fuse_arrays()`：拼接所有 XYZ/RGB；Open3D `voxel_down_sample(0.0015 m)`。
3. 可选 `remove_statistical_outlier`；本轮关闭（`remove_outliers=false`），避免改变真实薄壁/孔洞边缘。
4. 为聚焦机身，将融合点裁剪到 USD/GT 包围盒 ±0.02 m；完整场景云另存，便于追溯。
5. 输出 `fused_pointcloud.ply`（机身）与 `fused_scene_pointcloud.ply`（完整场景）。
6. 融合与评价日志在 `fused/fusion.log`；GT 细节在 `fused/multiview_evaluation.json`。

数值：

| 项 | 值 |
|---|---:|
| raw points | 4,107,799 |
| after voxel (1.5 mm) | 2,228,035 |
| aircraft crop | 46,173 |
| outlier removed | 0 |
| fused scene PLY | 33,420,758 B |
| fused aircraft PLY | 692,824 B |

**没有 ICP**。每帧已经由 `P_world = T_world_from_camera_optical @ P_camera_optical` 变到统一世界系；融合只做坐标系校验、拼接、降采样和裁剪。

## 7. Ground Truth 评价

GT：`assets/aircraft_fuselage/processed/aircraft_fuselage_gt.obj`，与 USD 同源，米制，中心 `(0,0,0.30)`。评价代码在 `rgbd_recon/multiview/evaluation.py`，只读取采集产物，不进入重建。

### 7.1 可见性

在 GT 表面均匀采样 50,000 点；对每个视角：

1. 三角形法线背向剔除；
2. 投影到深度图；
3. 若投影深度与渲染深度差 ≤8 mm，则记为可见。

并集结果：

| 项 | 数量 | 比例 |
|---|---:|---:|
| 总 GT 采样 | 50,000 | 100% |
| 任一视角可见（union） | 28,837 | 57.674% |
| 所有视角均不可见（occluded） | 21,163 | 42.326% |

逐视角可见采样数 6,312–13,089。端视和低方位视角覆盖较少；42.3% 遮挡主要来自机身下表面/内部，以及 14 个均为地平线以上的视角。**不能把遮挡区域计入扫描算法失败**。

### 7.2 Accuracy

46,173 个裁切后融合点到 GT 网格的距离：

| 指标 | 值 |
|---|---:|
| median | 1.209414e-6 m |
| mean | 1.596424e-5 m |
| RMSE | 5.563947e-5 m |
| p95 | 1.041815e-4 m |
| max | 6.779142e-4 m |
| ≤1 mm | 100% (46,173/46,173) |

单点最大 0.678 mm，主要来自 voxel 中心与薄壁/孔洞边缘的离散化。

### 7.3 Completeness

对 **union visible** 的 28,837 个 GT 采样点，计算到融合云最近邻距离：

| 指标 | 值 |
|---|---:|
| median | 6.613414e-4 m |
| mean | 8.559642e-4 m |
| RMSE | 1.203428e-3 m |
| p95 | 2.418475e-3 m |
| max | 7.709810e-3 m |
| ≤1 mm | 81.239% (23,427/28,837) |
| ≤2 mm | 93.522% (26,969/28,837) |
| ≤5 mm | 98.960% (28,537/28,837) |
| ≤10 mm | 100% |

### 7.4 全表面（含遮挡）覆盖

以全部 50,000 个 GT 采样点计算完整度，仅作为“理论完整表面”参考：

| 阈值 | 覆盖比例 |
|---|---:|
| ≤1 mm | 56.066% |
| ≤2 mm | 77.540% |
| ≤5 mm | 88.844% |
| ≤10 mm | 95.948% |
| ≤20 mm | 99.630% |

这组数值的上限受“14 个视角只能看到 57.7% 表面”约束；不能据此宣称完整模型已重建。

### 7.5 Chamfer 与 F-score

Chamfer 定义为 `mean(accuracy distances) + mean(visible completeness distances)`：

```text
0.872 mm
```

F-score 使用 precision（accuracy ≤ τ / 全部融合点）与 recall（visible completeness ≤ τ / union visible）：

| τ | precision | recall | F-score |
|---:|---:|---:|---:|
| 1 mm | 1.000 | 0.812 | 0.896 |
| 2 mm | 1.000 | 0.935 | 0.967 |
| 5 mm | 1.000 | 0.990 | 0.995 |
| 10 mm | 1.000 | 1.000 | 1.000 |
| 20 mm | 1.000 | 1.000 | 1.000 |

## 8. 可视化

在 `runs/m1b1_canonical_20261113_145240/fused/`：

- `fused_cloud.png`：46,173 点融合机身，Open3D 等轴视角。
- `fused_vs_gt.png`：灰色 GT 网格 + 融合点云叠加，用于目检是否贴合。
- `views_overview.png`：14 个视角分别着色、各自裁剪到机身包围盒后叠加，展示多视角覆盖关系。
- `fused_pointcloud.ply` / `fused_scene_pointcloud.ply`：可用 `scripts/view_cloud.py` 独立进程打开。

![融合点云](../runs/m1b1_canonical_20261113_145240/fused/fused_cloud.png)

![融合点云 vs GT 网格](../runs/m1b1_canonical_20261113_145240/fused/fused_vs_gt.png)

![14 视角覆盖](../runs/m1b1_canonical_20261113_145240/fused/views_overview.png)

```powershell
& D:\isaac\sim62\Scripts\python.exe scripts\view_cloud.py `
  runs\m1b1_canonical_20261113_145240\fused\fused_pointcloud.ply
```

### 8.1 Isaac GUI 内查看

独立 viewer 把 PLY 写成 `UsdGeom.Points`，不调用重建/融合：

```powershell
.\scripts\show_cloud_in_isaac.ps1 `
  --cloud runs\m1b1_canonical_20261113_145240\fused\fused_pointcloud.ply
```

- 默认隐藏原 USD 机身，避免网格遮挡点云；`--show-mesh` 可叠加对照。
- `--headless --screenshot runs\isaac_cloud_view.png` 可离屏截图。
- 已实测：GUI 中 `/World/FusedCloud` 为 `Points` prim，46,173 点；截图 `runs/isaac_cloud_view.png`、`runs/isaac_cloud_gui.png`。

![Isaac GUI 中的融合点云](../runs/isaac_cloud_view.png)

## 9. 运行时间与资源

canonical 采集（14 视角）：

| 阶段 | 时间 |
|---|---:|
| boot / Kit 启动 | 12.953 s |
| 场景构建 | 0.077 s |
| 相机创建 | 0.236 s |
| play | 0.072 s |
| 14 帧采集+重建+写盘 | 2.393 s |
| 单帧首次采集 | 0.41 s |
| 单帧后续采集 | 0.12–0.23 s |
| 进程 RSS | 5,020.5 MB |
| 系统可用内存 | 2,805.1 MB |

融合与评价：

| 阶段 | 时间 |
|---|---:|
| 融合（读 14 个 PLY + voxel + 裁剪 + 写 PLY） | 2.707 s |
| GT 评价（50k 采样 × 14 视角 + 最近邻） | 15.807 s |
| 融合 + 评价（不含截图） | 18.514 s |

单相机、单进程；逐帧采集、逐帧写盘；没有一次性加载全部 RGB-D 原始图。

## 10. 复现命令

```powershell
cd D:\isaac\embodied_ai

# B1-A：14 视角采集
.\scripts\run_multiview_scan.ps1 --headless --label m1b1_canonical

# B1-B：融合 + GT 评价 + 截图
.\scripts\fuse_pointclouds.ps1 --sequence runs\m1b1_canonical_20261113_145240

# 单测
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -v
```

两视角冒烟：`--limit-views 2`。扩展视角：只改 `configs/multiview_scan.toml` 的 `azimuths_deg` / `stations_fraction` / 端视开关，不改 `controller.py` 与 `fusion.py`。

## 11. 已知问题与限制

1. **遮挡率高**：14 个环视/端视都在地平线以上，union visible 仅 57.674%；下表面和内部不可见。这是视角设计的限制，不是融合失败。若下一阶段需要更高覆盖，应增加低仰角或下视视角，而不是用 ICP 强行补面。
2. **GT 同源**：accuracy 与 USD 同源，不能当作源 STL 制造精度的独立验证；可见完整度相对更有独立性。
3. **地面点**：单帧世界点云含地面；这是“场景扫描”的正常结果。最终 `fused_pointcloud.ply` 已按机身 bbox 裁剪；`fused_scene_pointcloud.ply` 保留完整场景。逐帧 PLY 未裁剪，便于复查。
4. **薄壁/孔洞**：1.5 mm voxel 与渲染深度边缘会让少量点偏离；最大 0.678 mm。若需要更细的孔洞边缘，可降低 voxel 或关闭裁剪，但会增加点数与内存。
5. **无 ICP**：融合完全依赖真实位姿。相机位姿读回误差为 0（实际 vs commanded），因此本实验没有位姿漂移；真实机器人上必须有运动学/标定误差处理，这属于后续阶段。
6. **端视距离**：机头/机尾距离 0.65 m，目标在画面中较小；仍能提供端部轮廓，但细节少于环视。
7. **运行时间**：采集很快（2.4 s），GT 评价较慢（15.8 s），因为 50k 采样 × 14 视角的可见性筛选和最近邻；这是离线评价成本，不是扫描实时性。
8. **未实现**：ICP、TSDF、Marching Cubes、Mesh 重建、SLAM、机械臂、底盘、NBV、路径规划、ROS 2。

## 12. 结论

本轮把“同一台虚拟 RGB-D 相机多视角采集 → 真实位姿世界变换 → 无 ICP 融合 → GT 评价”完整跑通：

- 14 视角、8 件/帧、位姿逐帧校验；
- 4,107,799 个原始世界点 → 2,228,035 voxel 点 → 46,173 机身点；
- 可见区域精度中位 1.2 µm、完整度中位 0.661 mm、5 mm F-score 0.995；
- 明确区分 visible / occluded / theoretical full，未把遮挡算作失败。

可直接进入下一阶段（例如增加低仰角视角、研究 ICP/TSDF 的可选对照，或把相机装到机械臂），但本阶段按任务书要求在此停止，等待研究者验收。
