# M1-A / M1-B0 / M1-B1 / M2-A 架构说明：Isaac Sim 6.2 RGB-D 点云重建

本文件描述 `D:\isaac\embodied_ai` 中 M1-A 的软件结构、坐标约定和数据接口。M1-A 的范围是：固定物体、固定 RGB-D 相机、单帧采集、自己实现深度反投影、导出 PLY。多视角融合、ICP、TSDF、机械臂、移动底盘、NBV 均不在本阶段实现。

## 1. 设计原则

1. **几何层不依赖 Isaac Sim。** `rgbd_recon/geometry.py`、`transforms.py`、`types.py` 只依赖 NumPy；所有单元测试都可以在普通 Python 进程里运行。
2. **反投影自己实现。** 官方 `pointcloud` annotator 只用于跑完之后的交叉检查，不参与重建。
3. **Ground Truth 只用于评价。** 立方体尺寸只出现在 `run_m1a.py` 的评价段；`reconstruct_frame()` 的入参只有 `RGBDFrame`。
4. **写入不可覆盖。** 每次运行创建独立 `runs/<label>_<timestamp>/`；数据文件使用 `_require_new`，只有 `metadata.json` 在运行收尾时由 `update_run_metadata()` 更新一次，以写入最终的 10 项检查和时间。
5. **GUI 分进程。** Isaac Kit 只负责采集；Open3D 在另一个进程加载 PLY，避免两个事件循环互相干扰。

## 2. 目录结构

```text
D:\isaac\embodied_ai\
├─ ARCHITECTURE.md
├─ M1A_TEST_REPORT.md
├─ README.md
├─ rgbd_recon\
│  ├─ __init__.py           # 对外导出三个数据类型
│  ├─ types.py              # CameraIntrinsics / RGBDFrame / PointCloud
│  ├─ transforms.py         # Transform、四元数、look_at、USD↔optical
│  ├─ geometry.py           # 有效深度、反投影、颜色、世界变换
│  ├─ evaluation.py         # GT 评价，不进入重建
│  ├─ io.py                 # JSON/PNG/NPY/二进制 PLY/run bundle
│  ├─ visualize.py          # Open3D 延迟导入、截图、交互显示
│  └─ sim\
│     ├─ __init__.py
│     ├─ scene.py           # PrimitiveTarget / MeshTarget / 静态场景
│     ├─ camera.py          # RtxCamera + CameraSensor
│     └─ capture.py         # warm-up 轮询、RGBDFrame 构造
├─ scripts\
│  ├─ run_m1a.py            # 采集→重建→评价→写工件的主脚本
│  ├─ run_m1a.ps1           # 设置 EULA 后调用 run_m1a.py
│  └─ view_cloud.py         # 独立 Open3D 进程查看/截图
├─ tests\                   # 56 个 unittest，不依赖 Isaac
├─ runs\                    # 每次运行的独立产物
└─ probes\                  # API 探针与目标工厂冒烟测试（证据保留）
```

依赖方向：

```text
types.py ──> transforms.py ──> geometry.py ──> evaluation.py
                                  │
                                  ├──> io.py ──> scripts/run_m1a.py
                                  └──> visualize.py ──> scripts/view_cloud.py

sim/scene.py, sim/camera.py, sim/capture.py ──> scripts/run_m1a.py
        │
        └── Isaac Sim 6.2 APIs
```

`geometry.py`、`types.py`、`transforms.py`、`evaluation.py` 不 import `isaacsim`、`omni` 或 `open3d`。

## 3. 坐标系

所有变换都显式命名，禁止 `T1`、`T2`。`Transform` 的字段语义固定为：

```text
p_to = rotation_to_from @ p_from + translation_to_from_m
from_frame = 源坐标系
to_frame   = 目标坐标系
```

### 3.1 三个坐标系

| 名称 | 常量 | 轴 | 说明 |
|---|---|---|---|
| Isaac 世界系 | `WORLD_FRAME = "world"` | X 右、Y 前、Z 上 | 米；右手系；USD stage 世界坐标 |
| USD 相机系 | `CAMERA_USD_FRAME = "camera_usd"` | X 右、Y 上、**−Z 前** | USD `Camera` prim 的局部系 |
| 光学相机系 | `CAMERA_OPTICAL_FRAME = "camera_optical"` | X 右、Y 下、**+Z 前** | OpenCV/pinhole 约定；反投影使用此系 |

两者之间的固定变换：

```text
T_camera_usd_from_camera_optical = diag(1, -1, -1)
```

代码位置：`rgbd_recon/transforms.py` 的 `usd_from_optical()`。不允许在几何或采集代码里直接翻转 XYZ 符号。

### 3.2 相机位姿

`RGBDCamera.camera_pose` 返回的是：

```text
T_world_from_camera_optical
```

读取链：

```text
RtxCamera.get_world_poses()          # position + quaternion wxyz，USD 系
        │
        ▼
T_world_from_camera_usd = [R_world_from_usd | position]
        │
        ▼ compose T_camera_usd_from_camera_optical
T_world_from_camera_optical
```

因此 `frame.camera_pose.from_frame == "camera_optical"`、`to_frame == "world"`。`RGBDFrame` 在构造时会拒绝其它 `from_frame` 的位姿。

四元数统一为 **wxyz（标量在前）**，与 Isaac Sim 一致；`matrix_from_quaternion_wxyz()` 与 `quaternion_wxyz_from_matrix()` 互为逆变换。

### 3.3 相机朝向

`look_at_rotation(eye, target, up)` 返回 `R_world_from_camera_usd`，列向量为 `[right, up, backward]`，其中 `backward = normalize(eye - target)`，所以 USD 相机的 `-Z` 指向目标。该旋转再用 `quaternion_wxyz_from_matrix()` 转成 wxyz 写入 `set_world_poses()`。

## 4. 相机层

### 4.1 API 选择

使用 Isaac Sim 6.2 推荐的：

```python
from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor
```

没有使用已弃用的 `isaacsim.sensors.camera.Camera` 旧接口。

### 4.2 配置

`CameraConfig` 的默认值（米）：

| 字段 | 值 | 说明 |
|---|---:|---|
| `resolution_hw` | `(240, 320)` | `(height, width)`，与 NumPy 一致 |
| `eye_world_m` | `(1.4, -1.4, 1.2)` | 世界系相机位置 |
| `target_world_m` | `(0.0, 0.0, 0.3)` | 立方体中心 |
| `up_world` | `(0, 0, 1)` | 世界 Z 上 |
| `focal_length_m` | `0.024` | 24 mm；**不是** `24.0` |
| `horizontal_aperture_m` | `0.036` | 36 mm |
| `vertical_aperture_m` | `0.027` | 27 mm |
| `near_clip_m` / `far_clip_m` | `0.01` / `100.0` | 裁剪范围 |
| `tick_rate_hz` | `30.0` | RTX 相机 tick |

`set_focal_lengths()` 的 wrapper 会把数值乘 10 写入 USD 属性，而 aperture 使用默认的 20.955 时两者标度不一致。实测 `set_focal_lengths(24.0)` 会得到 `fx≈3665`、HFOV≈5° 的“长焦”，画面只剩立方体一小块。因此焦距和光圈必须使用同一单位（米）显式设置：

```python
camera.set_focal_lengths(0.024)
camera.set_apertures(horizontal_apertures=0.036, vertical_apertures=0.027)
```

### 4.3 内参

`fx`/`fy` 从 prim 的 `focalLength`、`horizontalAperture`、`verticalAperture` 读回；`cx`/`cy` 使用图像中心 `(W−1)/2`、`(H−1)/2`。当前相机没有 lens offset 或 principal-point 偏移，因此这两个值没有可读的 prim 来源；将来若使用带偏移的相机，需要扩展 `CameraIntrinsics` 的读取路径。

```text
fx = focal_length / horizontal_aperture * width
fy = focal_length / vertical_aperture  * height
cx = (width  - 1) / 2
cy = (height - 1) / 2
```

`CameraSensor` 构造时会调用 `enforce_square_pixels(modes="horizontal")`，因此实测 `fx ≈ fy`：

```text
fx = 213.33332229543683
fy = 213.33332965403437
cx = 159.5
cy = 119.5
fx/fy = 0.999999966
```

`K`：

```text
[213.33332229543683, 0,                  159.5]
[0,                  213.33332965403437, 119.5]
[0,                  0,                  1.0  ]
```

像素约定：`u` 向右、`v` 向下、整数坐标位于像素中心；`cx/cy` 使用 `(W-1)/2`、`(H-1)/2`。

### 4.4 数据读取

`CameraSensor.get_data(name)` 返回 **二元组** `(warp_array | None, info_dict)`：

```python
rgb, _ = sensor.get_data("rgb")                       # (H, W, 3) uint8
depth, _ = sensor.get_data("distance_to_image_plane") # (H, W, 1) float32, 米
cloud, info = sensor.get_data("pointcloud")           # 官方点云，仅交叉检查
```

实测 warm-up 需要 3 次 `app.update()`；play 前两次返回 `data is None`。`capture_frame()` 最多轮询 `max_updates=240` 次，判空只看 `data is None`，然后校验 shape/dtype。

深度定义固定为 `distance_to_image_plane`：沿相机光轴的 Z 距离，单位米。`RGBDFrame.depth_type` 会拒绝其它值。

## 5. 几何层

### 5.1 有效深度

有效像素条件：

```text
finite(depth) and depth > 0 and min_depth_m <= depth <= max_depth_m
```

默认 `min_depth_m=0.05`、`max_depth_m=20.0`。统计分为互斥四类：`nonfinite`、`nonpositive`、`out_of_range`、`valid`。Isaac 背景的 NaN/Inf 因此在进入点云前被剔除。

### 5.2 反投影

对有效像素 `(u, v)`，令 `Z = depth[v, u]`：

```text
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
Z = Z
```

即 `P_camera_optical = (X, Y, Z)`。实现使用 `np.nonzero` 一次性取出所有有效像素，`float64` 中间量计算后转 `float32`，没有逐像素 Python 循环（`rgbd_recon/geometry.py:140-181`）。

### 5.3 世界变换

```text
P_world = T_world_from_camera_optical · P_camera_optical
```

代码：`transform_camera_points_to_world()` 调用 `Transform.apply()`，即 `P @ R.T + t`。`pointcloud_world.coordinate_frame` 直接取 `frame.camera_pose.to_frame`，当前为 `"world"`。

### 5.4 颜色

颜色按 `pixel_uv` 逐点采样，`colors_from_rgb(rgb, pixel_uv)` 返回 `(N, 3) uint8`；`PointCloud` 在构造时校验点数与颜色数严格一致。相机系和世界系点云共享同一份颜色数组。

## 6. 数据接口

### 6.1 `CameraIntrinsics`

```text
width: int
height: int
fx, fy, cx, cy: float
K: (3, 3) float64 属性
```

### 6.2 `RGBDFrame`

```text
rgb:        (H, W, 3) uint8
depth:      (H, W) float32，米
intrinsics: CameraIntrinsics
camera_pose: Transform，from_frame == "camera_optical"
timestamp:  float，Unix 秒
frame_id:   str
depth_type: "distance_to_image_plane"
```

### 6.3 `PointCloud`

```text
points:            (N, 3) float32，米
colors:            (N, 3) uint8
coordinate_frame:  "camera_optical" 或 "world"
timestamp:         float
```

### 6.4 运行目录

每次运行生成：

```text
runs/m1a_canonical_20261113_005652/
├─ RGB.png
├─ Depth.npy              # float32 米，唯一度量深度源
├─ Depth.png              # 8-bit 可视化，不是度量数据
├─ intrinsics.json
├─ camera_pose.json
├─ pointcloud_camera.ply
├─ pointcloud_world.ply
├─ metadata.json
└─ run.log
```

`metadata.json` 的关键字段：

```text
schema_version, created_utc, frame_id, timestamp_unix_s
depth_type = "distance_to_image_plane"
depth_units = "metres"
resolution {width, height}
intrinsics {width, height, fx, fy, cx, cy, K, units, pixel_convention}
camera_pose {convention, from_frame, to_frame, rotation_to_from,
             translation_to_from_m, matrix_to_from, quaternion_wxyz_to_from}
reconstruction {total_pixels, valid_pixels, valid_ratio,
                rejected_nonfinite, rejected_nonpositive, rejected_out_of_range,
                min_depth_m, max_depth_m, mean_depth_m,
                min_depth_threshold_m, max_depth_threshold_m}
depth_png_display {display_min_m, display_max_m, note}
pointclouds {camera, world}  # file, coordinate_frame, points
artifacts, run_info
```

`camera_pose.json` 与 `metadata.camera_pose` 使用同一套字段；`matrix_to_from` 是 4×4，末行 `[0,0,0,1]`，满足 `p_world = matrix_to_from @ [p_optical, 1]`。

PLY 为 binary little-endian，每个点 15 字节：`x,y,z` float32 + `red,green,blue` uchar；header 的 comment 记录 `coordinate_frame` 和点数。

## 7. 运行流程

`scripts/run_m1a.py` 的顺序：

1. 解析参数，先 boot `SimulationApp({"headless": not --gui})`；**在 boot 之前不 import 任何 `omni`/`isaacsim` 模块**。
2. boot 后 import Isaac 模块、`rgbd_recon.sim`。
3. 创建 `runs/<label>_<timestamp>/` 和 `run.log`。
4. `build_scene()`：DomeLight + 6 m 地面 + 0.6 m 立方体。
5. `RGBDCamera()`：设置焦距/光圈/裁剪、`set_world_poses()`、创建 `CameraSensor`、读回 K 与位姿。
6. 8 个立方体角点投影检查：全部落在 320×240 内，否则立即报错。
7. `app_utils.play(commit=True)`，`capture_frame()` 轮询 RGB/Depth。
8. `reconstruct_frame()`：纯 NumPy 反投影 + 世界变换 + 颜色。
9. 官方 `pointcloud` 读取与统计，只写入 evaluation。
10. GT 评价：盒面距离、覆盖率、bbox、六面残差。
11. `write_run_bundle()` 写 8 个工件 + 初始 metadata。
12. `read_ply_binary()` 读回世界点云，校验点数与颜色数。
13. 更新 `checks`、`phase_timings_s`，`update_run_metadata()` 写入最终记录。
14. 全部 10 项检查通过则 exit 0，否则 exit 2；`app.close()`。

## 8. 场景与目标接口

M1-A 基线：`SceneSpec` + `build_scene()` 创建 0.6 m 立方体，位于 `(0, 0, 0.3)`，地面 6 m，DomeLight 1000。

已实现的扩展接口（不改变基线运行）：

- `PrimitiveTargetSpec(shape="cube"|"sphere"|"cylinder", size_m, height_m, center_world_m, color)` + `build_primitive_target()`；
- `MeshTargetSpec(usd_path, prim_path, center_world_m, orientation_wxyz, scale_xyz)` + `build_mesh_target()`：通过 `UsdGeom.Xform` + `GetReferences().AddReference()` 引用外部 USD，再设置世界平移/朝向/尺度；没有写死任何飞机机身路径。

`probes/scene_targets_probe.py` 已实测：USD 球体引用 bbox `[-0.3,-0.3,0]..[0.3,0.3,0.6]`；primitive 球 `[-0.2,0.2]`、圆柱 `[-1.2,-0.8]×[-0.2,0.2]×[0,0.8]`，均符合配置。基线运行仍只用立方体，Sphere/Cylinder/Mesh 的 GT 评价尚未定义。

## 9. 为后续阶段保留的接口

- **多视角融合**：`RGBDFrame.camera_pose` 每帧独立；`PointCloud.coordinate_frame` 统一为 `"world"`。后续融合层只需接收 `PointCloud` 列表，不需要修改几何层；多视角采集需在每帧采集前刷新相机位姿（见下一条）。
- **机械臂**：相机位姿来自 `set_world_poses()`/`get_world_poses()` 的通用 `Transform`。当前 M1-A 的 `RGBDCamera` 在构造时缓存位姿，`capture_frame()` 直接使用该缓存；上机械臂时应在每帧采集前重新读取 `get_world_poses()`，或把正运动学得到的位姿注入 `RGBDFrame`。`RGBDFrame` 的数据契约不变，但 `capture_frame()` 需要改为接收/刷新位姿；这不涉及重写 `geometry.py` 或相机内参逻辑。
- **移动底盘/NBV**：M1-A 不含底盘、路径规划和 NBV；这些模块将来接在“给定下一相机位姿”之上，不进入 `geometry.py`。
- **官方点云**：当前只用于 `evaluation.official_cross_check`；将来可用于回归测试，但不能替代自实现反投影。

## 10. 已知边界

- 单帧只重建当前可见表面，背面和内部没有数据。
- 低分辨率 320×240 会触发 Isaac 的 post-AA/DLSS 关闭警告；实测不影响 RGB/Depth 取数，但边缘混合像素会让极少数点偏离盒面（最大 19.5 mm）。
- Open3D 的 `set_zoom` 是相机距离缩放，不是 FOV 缩放；对只有立方体的小点云使用过小 zoom 会把相机放进包围盒内部。`view_cloud.py` 的 `--camera-view` 用精确 FOV + 外参复现 RGB 视角。
- `metadata.json` 的最终检查包含 10 项；初始写入时只有前 8 项，收尾时由 `update_run_metadata()` 补齐。数据文件仍严格 write-once。

## 11. M1-B0 扩展：外部机身 USD 与网格 GT

M1-B0 没有修改 `geometry.py`、`transforms.py`、`types.py`，只在场景层与评价层增加外部资产支持。

### 11.1 装配与 GT

- 资产审计、单位证据与修订装配见 `assets/aircraft_fuselage/processed/ASSEMBLY_REPORT.md`。
- `Fus2` 是上盖/座舱盖，`Fus1` 是前段下半壳体；`Fus1` 沿 raw `+Z` 平移 `145.822 mm` 与 `Fus2` 同站叠放；`Fus3/Fus4` 绕 raw `+Y` 旋转 180°；`Fus5` 单位阵。
- 修订后活动件总长 `0.57276758 m`，GT 网格 `0.57276758 × 0.08997583 × 0.08845814 m`，56,169 verts / 112,450 tris；`Fus1_intake` 为前段进气口备选，不进入 GT。
- GT 坐标系 `aircraft_local`（`+X` 机头、`+Y` 横向、`+Z` 上），只用于评价，不进入反投影。

### 11.2 场景层

- `AircraftSceneSpec(usd_path, prim_path="/World/Aircraft", center_world_m=(0,0,0.30), ground_size_m=6.0, light_intensity=1000.0)`
- `build_aircraft_scene(spec)`：用 `build_mesh_target()` 的同一套 USD reference 接口加载机身，不写死路径；M1-A 的 `build_scene()` 立方体路径保持不变。
- `scripts/run_m1b0.py` 以固定相机 `(0.75, −1.0, 0.72) m` 看向 `(0, 0, 0.30) m`，640×480，focal `0.050 m`，apertures `0.036 × 0.027 m`。
- `_aircraft_world_bounds()` 用 `UsdGeom.BBoxCache` 从已加载 USD 读世界包围盒，不用 GT OBJ 常量。

### 11.3 评价层

- `load_reference_mesh(path)`：读 GT OBJ（米制 `aircraft_local`）。
- `mesh_surface_distances(points_world, mesh, ...)`：点到 GT 三角面的最近距离。
- `visible_reference_samples(mesh, camera_pose, intrinsics, depth, ...)`：从 GT 采样，先按三角形法线做背面剔除，再用“投影深度 vs 渲染深度”一致性筛可见点，避免把背面/内部表面算进完整度。
- `evaluate_against_mesh(...)`：输出 accuracy（区域内点到面距离）与 visible completeness（可见 GT 点到重建点云距离）。

### 11.4 坐标系

- GT：`aircraft_local`，`+X` 机头、`+Y` 横向、`+Z` 上，原点在活动件 AABB 中心，米制。
- USD：Isaac `world`，`up_axis=Z`，`meters_per_unit=1.0`；mesh 在 `/World/mesh`。
- 相机：仍然显式区分 `camera_usd`（+X 右、+Y 上、−Z 前）与 `camera_optical`（+X 右、+Y 下、+Z 前），最终 `RGBDFrame.camera_pose` 仍是 `camera_optical → world`。
- GT 只进入 `evaluation.py`，不进入 `RGBDFrame` 或反投影。

### 11.5 重要限制

GT 网格与 USD 来自同一份源 STL 装配，因此 accuracy 主要验证“RGB-D→位姿→反投影”链路与渲染几何一致，不能当作源网格制造精度的独立证据；visible completeness 相对更有独立性。详细数值见 `M1B0_FINAL_REPORT.md`。


## 12. M1-B1 扩展：多视角采集与真实位姿融合

M1-B1 不改 `geometry.py`、`transforms.py`、`types.py`；新增 `rgbd_recon/multiview/`、`configs/multiview_scan.toml`、`scripts/run_multiview_scan.py`、`scripts/fuse_pointclouds.py`。

### 12.1 模块

```text
rgbd_recon/multiview/
├─ viewpoints.py   # ViewpointConfig / ViewSpec / ViewpointLayout / generate_viewpoints
├─ controller.py   # MultiViewCameraController：设位姿、预热、actual vs commanded、逐帧采集
├─ sequence.py     # create_sequence_dir / write_view / verify_view_files
├─ fusion.py       # load_world_clouds / fuse_arrays / fuse_sequence
└─ evaluation.py   # evaluate_multiview：union visible / occluded / full coverage
```

### 12.2 视角生成

`generate_viewpoints(bounds_min, bounds_max, config)` 从 USD `BBoxCache` 包围盒出发：

- `long_axis="auto"` 取最长轴；也可显式 `x`/`y`/`z`；
- `side = cross(up_world, long_axis)`；
- 站点中心 = `center + fraction * half_length * long_axis`；
- 环视方向 = `cos(az)*long_axis + sin(az)*side`，再叠加俯仰；
- eye = target + distance * (cos(elev)*dir + sin(elev)*up)；
- 机头/机尾沿 ±long_axis，端视距离/俯仰单独配置；
- `ground_z + ground_clearance` 以下直接报错。

默认 14 视角 = 3 个站点 × 4 方位 + 2 个端视；数量只由配置决定。

### 12.3 相机控制与位姿校验

`RGBDCamera` 新增：

```text
refresh() -> T_world_from_camera_optical
set_world_pose(eye, target, up) -> T_world_from_camera_optical
```

`MultiViewCameraController.apply_view()`：

1. 由 `look_at_rotation()` 得到 USD 相机系旋转；
2. 显式 `@ usd_from_optical().rotation` 得到 optical 系 commanded 位姿；
3. `camera.set_world_pose()`；
4. 5 次 `app.update()`；
5. `camera.refresh()` 读回 actual；检查平移 ≤1e-5 m、旋转 ≤1e-3°；
6. 检查相对上一视角确实移动；
7. `capture_view()` 采集后再 `refresh()`，检查采集期间没有漂移。

这一步修复了 USD/optical 约定错配导致的 180° 误差：不能直接把 `look_at_rotation()` 的旋转当 optical 位姿。

### 12.4 每视角数据

`write_view()` 在 `views/view_XXX/` 写 8 件：

```text
RGB.png, Depth.npy, Depth.png, intrinsics.json,
camera_pose.json, metadata.json,
pointcloud_camera.ply, pointcloud_world.ply
```

`metadata.json` 记录 `frame_id`、`view_id`、`timestamp`、commanded/actual pose、`actual_from_commanded`、`moved_from_previous`、capture、reconstruction、depth 显示范围。所有 PLY 都是 binary little-endian；度量深度只以 `Depth.npy` 为准。

### 12.5 融合

```text
P_world = T_world_from_camera_optical @ P_camera_optical
```

- 每帧已经在 world 系，融合不做配准；
- `load_world_clouds()` 逐帧校验 `world` / `camera_optical` / `camera_pose.to_frame` 和点数；
- `fuse_arrays()` 拼接后 Open3D `voxel_down_sample`；
- 可选 `remove_statistical_outlier`；
- 最终脚本再裁剪到机身 bbox ±0.02 m，另存完整场景 PLY。

没有 ICP、TSDF、Marching Cubes、Mesh 重建。

### 12.6 多视角 GT 评价

`evaluate_multiview(points, mesh, views)`：

1. 在 GT 表面固定 seed 采样 50,000 点；
2. 每个视角做三角形法线背向剔除 + 投影深度与渲染深度一致性（≤8 mm）筛选；
3. 对所有视角的可见 mask 取并集；
4. accuracy：裁切后融合点到 GT 网格距离；
5. visible completeness：union visible GT 点到融合云最近邻；
6. theoretical full coverage：全部 GT 采样点到融合云最近邻（含遮挡，仅参考）；
7. Chamfer = mean(accuracy) + mean(visible completeness)；
8. F-score = precision/recall 的调和平均。

`occluded` 明确不计入重建失败；GT 与 USD 同源，报告必须声明。

### 12.7 已知边界

- 14 视角均在地平线以上，下表面/内部不可见，union visible 只有 57.7%；
- 逐帧 PLY 含地面，最终机身 PLY 已裁切；
- 无 ICP，位姿误差在仿真中为 0；真实机器人需另做标定/运动学误差处理；
- GT 与 USD 同源，accuracy 不是源网格制造精度的独立证据。

## 13. M2-A 扩展：固定底座机械臂与末端相机

M2-A 不改 `geometry.py`、`transforms.py`、`types.py`、`multiview/fusion.py` 的算法本体；新增 `rgbd_recon/robot/` 与 `scripts/run_robot_scan.py`。

### 13.1 模块

| 模块 | 职责 |
|---|---|
| `robot/urdf_chain.py` | 解析 UR10e URDF，纯 NumPy 串行 FK，关节限位 |
| `robot/ik.py` | scipy 最小二乘 IK，多初值 + 轴角残差 |
| `robot/camera_mount.py` | wrist↔camera_optical 固定变换、look-at 目标 |
| `robot/loader.py` | Articulation、base 固定、wrist 相机、关节读写 |
| `robot/scan_plan.py` | 由目标 bbox 计算 left/top/right 三视角 |
| `scripts/run_robot_scan.py` | 三视角执行、保存、FK/GT 融合与评价 |

### 13.2 坐标链

```text
T_world_from_camera_optical
  = T_world_from_base
  @ T_base_from_tool(q_actual)
  @ T_tool_from_camera_optical
```

- `base_link` 固定在 `(0.7, 0, 0)`；
- `tool` 为 `wrist_3_link`；
- mount 平移 `(0, 0, 0.08) m`，旋转单位阵；
- 实际 q 从 `Articulation.get_dof_positions()` 读取；FK 位姿用于重建；
- Isaac Camera Prim 的 `get_world_poses()` 只用于误差验证。

### 13.3 三视角

| 视角 | 位置（世界 m） | 看向 | up |
|---|---|---|---|
| left | `(cx, cy-half_y-0.55, cz+0.25)` | bbox 中心 | +Z |
| top | `(cx, cy, cz+half_z+0.45)` | bbox 中心 | +X |
| right | `(cx, cy+half_y+0.55, cz+0.25)` | bbox 中心 | +Z |

每个目标先由 `tool_target_from_camera_target()` 转成 wrist 目标，再 IK；IK 失败则本阶段直接报错，不静默换视角。

### 13.4 每视角数据

`RGB.png`、`Depth.npy`、`Depth.png`、`intrinsics.json`、`joint_states.json`、`commanded_joint_positions.json`、`fk_camera_pose.json`、`gt_camera_pose.json`、`camera_pose_error.json`、`pointcloud_camera.ply`、`pointcloud_world_fk.ply`、`pointcloud_world_gt.ply`、`metadata.json`。

### 13.5 融合与评价

- FK / GT 两套世界点云分别拼接 + 1.5 mm voxel + 机身 bbox 裁剪；**无 ICP**。
- 评价复用 `evaluate_multiview()`：可见/遮挡/全表面、accuracy、completeness、Chamfer、F-score。
- 本阶段固定三视角，不做 NBV / 自主探索 / 连续碰撞规划。

### 13.6 已知边界

- UR10e 几何/物理来自 Isaac 自带测试资产 `ur10e_physics.usd`，不是官方生产机器人包；
- 关节目标后直接 `app.update()` 到稳态，没有连续轨迹插值、扫掠碰撞、自碰撞检查；
- right 视角 RGB 左缘可见机械臂本体，机身点云裁剪后已排除，但原始 RGB 未做机器人遮挡剔除；
- 三视角仅覆盖约 45% 可见表面，是视角数量限制，不是重建失败；
- GT 与 USD 同源，评价是仿真内几何一致性，不是真实扫描仪精度。

## 14. M2-B/B.1 扩展：物理移动底盘、Target/Environment 地图与低角度 NBV

M2-B 在 M2-A 之上增加**物理差速底盘**（Carter，真实轮关节驱动，禁止 teleport）和**在线体素地图**；M2-B.1 再增加**架空工作单元**与 **Target/Environment 分离**。M1 的 Geometry/Camera/IO 与 M2-A 的 FK/IK 复用不变。

### 14.1 模块

| 模块 | 职责 |
|---|---|
| `m2b/mobile/base.py` | Carter 差速轮驱动、轮速→位移、实际位姿读取 |
| `m2b/mobile/robot.py` | 底盘 + UR10e + wrist RGB-D；`capture_camera`、`semantic_labels()` |
| `m2b/mapping/voxel_map.py` | 三态体素图（surface/free/unknown）、frontier、26 方向覆盖 |
| `m2b/mapping/target_env.py` | target/env 双图、语义标签切分、环境障碍/净空 |
| `m2b/nbv/candidates.py` | M2-B 候选（frontier/surface 聚类） |
| `m2b/nbv/view_pool.py` | M2-B.1 低角度/支架两侧/多高度候选池，每轮重生成 |
| `m2b/nbv/scoring.py` / `target_nbv.py` | IG（视锥/深度/入射角/遮挡）与贪心选择 |
| `m2b/motion/astar.py` | 2D 8 邻域 A*，障碍膨胀 |
| `m2b/nbv/feasibility.py` | IK、关节限位、腕点净空/粗碰撞 |
| `scripts/run_m2b1_scan.py` | 12+ 轮闭环：收臂→A*→轮驱→IK→采集→双图更新→决策 |
| `scripts/live_cloud_viewer.py` | Open3D 独立进程实时彩色点云/候选/路径 |

### 14.2 工作单元与坐标

- 飞机 S=3 资产 `assets/aircraft_fuselage_s3.usd` 原底 z=0；工作单元 `assets/m2b1/m2b1_workcell.usd` 把飞机抬到 **H=0.45 m**（引用装配，不改原资产）。
- 两个固定支撑架 `assets/m2b1/m2b1_supports.usd`：Rear x=-0.45 m、Front x=+0.15 m，两鞍座不等高（接触 z 0.5421/0.4603 m），18 mesh/18 collision。
- 机器人基座位姿由实际轮驱积分得到；相机位姿仍由 `T_world_from_base @ T_base_from_tool(q_actual) @ T_tool_from_camera_optical` 计算，GT 只用于验证/评价。

### 14.3 Target/Environment 与 NBV

```text
depth + semantic class image (aircraft / support / ground / robot)
  → TargetEnvMap.update
      target VoxelMap: 仅 aircraft 像素 → IG / coverage
      env VoxelMap:    support/ground/robot → A* / 净空 / 遮挡
  → 每轮 generate_view_pool（side_low / under_low / level / high）
  → target-only IG + env 遮挡 + A* + IK/限位/净空
  → J = IG / (path_length + 0.15·arm_cost + eps)
  → 执行当前最高分，再观测、再重算
```

- 候选池每轮重建，无 cursor、无预生成册子；
- 支架像素遮挡的机身带不会被写成 target surface，因此不会被 IG 误算；
- GT、mesh、GT pose 不进入策略；GT 仅在 `evaluate_m2b1.py` 中离线使用。

### 14.4 评价

`scripts/evaluate_m2b1.py` 读取每帧 target-only `pointcloud_world_fk.ply` + depth + FK pose，按 `--lift-h` 平移 GT mesh；输出 visible/occluded、accuracy、visible completeness、Chamfer、F-score、底部 coverage（GT z ≤ H+0.04 m）。

### 14.5 已知边界

- 无完整机械臂网格 self-collision/连续规划；净空仍为关节原点/粗采样；
- 底盘到位容差 0.15 m、轮滑 4–5%；
- 底部覆盖 46.4%，不是全覆盖；支架本身造成 2.6 pp 机腹遮挡；
- 语义标签来自 Isaac 仿真 annotator，不是真实分割网络；
- Isaac 原生 `UsdGeom.Points` 逐点色不可靠，彩色主显示用 Open3D。
