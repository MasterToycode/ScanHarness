# M1-A 测试报告：单帧 RGB-D 点云重建

- 日期：2026-11-13
- 环境：Windows 11 / Isaac Sim 6.2.0 / Python 3.12.10 / RTX 5070 Ti 16 GB / 系统内存 16 GB
- 解释器：`D:\isaac\sim62\Scripts\python.exe`
- 基线运行：`runs/m1a_canonical_20261113_005652/`
- 结论：M1-A1、M1-A2 通过，M1-A3 按任务书未实现。10 项集成检查全部通过，46 项无 Isaac 单元测试全部通过。
- 注：M1-B0 新增 3 项 mesh 评价单测，M1-B1 又新增 7 项多视角单测，当前仓库共 56 项；本报告的 46 项是 M1-A 当时的测试集，结论不变。

## 1. 范围与验收拆分

| 子阶段 | 内容 | 状态 |
|---|---|---|
| M1-A1 | RGB、Depth、K、相机位姿正确获取与落盘 | 通过 |
| M1-A2 | 自实现反投影、world 变换、RGB 上色、PLY 导出 | 通过 |
| M1-A3 | 连续采集并刷新点云 | 未实现（任务书写明“之后再做”） |

本阶段没有实现多视角融合、ICP、TSDF、mesh reconstruction、SLAM、机械臂、移动底盘、NBV、路径规划、自主探索或 ROS 2。

## 2. 复现方式

```powershell
cd D:\isaac\embodied_ai
.\scripts\run_m1a.ps1 --headless --label m1a_canonical
```

等价的直接调用：

```powershell
$env:OMNI_KIT_ACCEPT_EULA = "YES"
& D:\isaac\sim62\Scripts\python.exe scripts\run_m1a.py --headless --label m1a_canonical
```

无 Isaac 单元测试：

```powershell
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -v
```

查看点云（独立 Open3D 进程）：

```powershell
& D:\isaac\sim62\Scripts\python.exe scripts\view_cloud.py `
  runs\m1a_canonical_20261113_005652\pointcloud_world.ply
```

`run_m1a.ps1` 只设置 `OMNI_KIT_ACCEPT_EULA=YES`、透传参数并返回 `run_m1a.py` 的退出码。全部检查通过时进程 exit 0；否则 exit 2。

依赖变更：新增 `open3d==0.20.0`。安装过程中 `psutil` 曾被升到 7.2.2，与 `isaacsim-kernel 6.2.0.0` 的 `psutil==5.9.8` 约束冲突，已回退；没有升级 NumPy、SciPy、Torch 或 Isaac Sim。`pytest` 未安装，测试统一使用标准库 `unittest`。

## 3. 软件架构

```text
Simulation Layer   sim/scene.py, sim/camera.py, sim/capture.py
        │  只在这里 import isaacsim / omni
        ▼
RGBDFrame ──> Geometry Layer   geometry.py（纯 NumPy）
        │         ├─ 有效深度筛选
        │         ├─ Depth → camera_optical XYZ
        │         ├─ camera_optical → world
        │         └─ RGB 颜色采样
        ▼
PointCloud ──> IO Layer   io.py（JSON/PNG/NPY/二进制 PLY）
        ├─────> Visualization Layer   visualize.py（Open3D 延迟导入，独立进程）
        └─────> Evaluation Layer   evaluation.py（GT 只在这里出现）
```

详细结构与接口见 [ARCHITECTURE.md](../ARCHITECTURE.md)。几何层、类型层、变换层、评价层都不 import `isaacsim`、`omni` 或 `open3d`，因此单元测试可以在没有 Kit 的普通 Python 进程中运行。

## 4. 相机 API 使用方式

使用 Isaac Sim 6.2 的 `isaacsim.sensors.experimental.rtx.RtxCamera` + `CameraSensor`，没有使用已弃用的旧 `Camera` API。

```python
from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor

cam = RtxCamera("/World/RGBD_Camera", tick_rate=30.0)
cam.camera.set_focal_lengths(0.024)  # 米；不能写 24.0
cam.camera.set_apertures(horizontal_apertures=0.036, vertical_apertures=0.027)
cam.camera.set_clipping_ranges(0.01, 100.0)
cam.set_world_poses(
    positions=np.array([[1.4, -1.4, 1.2]]),
    orientations=np.array([[w, x, y, z]]),  # wxyz
)
sensor = CameraSensor(
    cam,
    resolution=(240, 320),  # (height, width)
    annotators=["rgb", "distance_to_image_plane", "pointcloud"],
)
```

关键事实（均在本机实测）：

| 项目 | 实测结果 |
|---|---|
| `get_data()` 返回 | `(warp_array | None, info_dict)` 二元组，必须解包 |
| RGB | `(240, 320, 3)` uint8 |
| Depth | `(240, 320, 1)` float32，米，`distance_to_image_plane` |
| 官方 pointcloud | `(76800, 3)` float32，世界系，仅用于交叉检查 |
| warm-up | `app_utils.play(commit=True)` 后约 3 次 `app.update()` 出数；判空用 `data is None` |
| 焦距标度 | `set_focal_lengths(24.0)` 会写 240，配合默认 aperture 得到 `fx≈3665`、HFOV≈5°；必须 `0.024` 米 |
| 方像素 | `CameraSensor` 自动 `enforce_square_pixels`，实测 `fx/fy=0.999999966` |

低分辨率 320×240 会触发 “post-AA/DLSS requires at least 300 px” 警告；实测不影响 RGB/Depth 数据，但边缘抗锯齿被关闭，边缘混合像素会让极少数点偏离立方体表面。

## 5. 内外参与坐标系

### 5.1 内参（从相机 prim 读回）

```text
fx = focal_length / horizontal_aperture * width
fy = focal_length / vertical_aperture  * height
cx = (width  - 1) / 2
cy = (height - 1) / 2
```

基线结果：

```text
width=320, height=240
fx=213.33332229543683
fy=213.33332965403437
cx=159.5
cy=119.5

K = [213.33332229543683, 0,                  159.5]
    [0,                  213.33332965403437, 119.5]
    [0,                  0,                  1.0  ]
```

像素约定：`u` 向右、`v` 向下、整数坐标在像素中心。

### 5.2 相机位姿

`get_world_poses()` 返回 USD 相机系位姿；先构造 `T_world_from_camera_usd`，再右乘固定变换 `T_camera_usd_from_camera_optical = diag(1,-1,-1)`，得到：

```text
T_world_from_camera_optical
translation = (1.399999976158142, -1.399999976158142, 1.2000000476837158)  m
rotation =
  [ 0.7071067682499419,  0.29261525164790136, -0.6437206947101813]
  [ 0.7071067941231529, -0.2926152595041619,   0.6437206627180685]
  [-1.4418617744205164e-08, -0.9103585142175292, -0.4138204629928931]
quaternion_wxyz = (0.5001677333037605, -0.7767790050501812,
                   -0.3217524029586995, 0.20717627051699658)
```

前向为 `R @ [0,0,1] = (-0.6437207, 0.6437207, -0.4138205)`，与 `normalize(target - eye)` 一致（误差 < 1e-6）。所有 JSON 字段都带 `from_frame`/`to_frame`，没有 `T1`/`T2`。

### 5.3 单像素算例（图像中心 `u=160, v=120`）

```text
depth[120,160] = 1.7150583267211914 m
X = (160 - 159.5) * 1.71505833 / 213.3333223 = 0.00401967 m
Y = (120 - 119.5) * 1.71505833 / 213.3333297 = 0.00401967 m
Z = 1.71505833 m
P_camera_optical = (0.00401967, 0.00401967, 1.71505833)

P_world = T_world_from_camera_optical @ P_camera_optical
        = (0.29999999, -0.29431538, 0.48661448) m
RGB[120,160] = (147, 185, 203)
```

该点落在立方体 `+X` 面上（x≈0.3 m），说明反投影方向、世界变换和颜色采样一致。

## 6. 几何验证

### 6.1 GT 定义

GT = 轴对齐立方体 `center=(0,0,0.3) m`、`size=0.6 m`、`min=(−0.3,−0.3,0)`、`max=(0.3,0.3,0.6)`。评价函数 `box_surface_distance()` 计算每个点到盒表面的精确欧氏距离。GT 只在 `scripts/run_m1a.py` 的评价段使用；`reconstruct_frame()` 的入参只有 `RGBDFrame`。

### 6.2 全点云

49840 个点中包含地面；全点云的盒面距离中位数为 0.728 m、p95 为 2.268 m，这不是重建误差，而是地面点本身离立方体很远。因此另外报告两个子集：

| 子集 | 点数 | 中位 | 均值 | RMSE | p95 | 最大 |
|---|---:|---:|---:|---:|---:|---:|
| 距盒面 ≤2 cm (`cube_region_2cm`) | 6092 | 2.26e-7 m | 2.45e-4 m | 1.80e-3 m | 7.87e-7 m | 1.95e-2 m |
| 距盒面 ≤1 mm | 5952 | — | — | — | — | — |

`cube_region_2cm` 的 1/2/5/10/20 mm 覆盖率分别为 5952/5958/5980/6018/6092，即 97.70% / 97.80% / 98.16% / 98.79% / 100%。

最大 19.5 mm 的离群点来自立方体与地面接触的边缘、以及 320×240 下被关闭的抗锯齿边缘混合；不是系统性坐标偏移。只保留 ≤1 mm 的点时，bbox extent 为：

```text
0.60080281 × 0.60080373 × 0.60000072 m
```

与 0.6 m 立方体的尺寸误差 < 0.9 mm。

### 6.3 六面分解

| 面 | 5 mm 内点数 | 中位绝对残差 |
|---|---:|---:|
| +X | 2411 | 1.37e-7 m |
| -X | 20 | 1.84e-3 m |
| +Y | 20 | 1.84e-3 m |
| -Y | 2411 | 4.59e-7 m |
| +Z | 1228 | 1.43e-7 m |
| -Z | 44 | 9.34e-4 m |

可见三个面（+X、−Y、+Z）的残差在亚微米量级；不可见三个面只有边缘/地面接触处的少量点，这与单视角可见表面的预期一致。

### 6.4 官方点云交叉检查

官方 `pointcloud` annotator 只用于跑完后的独立对照，不进入重建。

| 比较 | 点数 | 中位 | 均值 | RMSE | p95 | 最大 |
|---|---:|---:|---:|---:|---:|---:|
| our → official | 49840 | 5.14e-7 m | 5.30e-7 m | 5.83e-7 m | 9.50e-7 m | 1.67e-6 m |
| official(cube) → ours | 6692 | 5.49e-7 m | 5.57e-7 m | 6.07e-7 m | 9.65e-7 m | 1.51e-6 m |

差异在亚微米量级，说明自实现反投影与 Isaac 官方世界点云一致；同时因为点数完全一致（49840 vs 49840），这不是抽样造成的假一致。

## 7. 单元测试

`python -m unittest discover -s tests -v`：

```text
Ran 46 tests in 0.528s
OK
```

| 模块 | 数量 | 覆盖内容 |
|---|---:|---|
| `tests/test_transforms.py` | 14 | 恒等、平移、Z 轴旋转、look_at 前向、up 平行拒绝、compose/inverse、frame 不匹配拒绝、非正交/反射拒绝、四元数往返、USD↔optical flip |
| `tests/test_geometry.py` | 16 | 恒定深度中心/四角理论值、平面性、投影↔反投影、相机后方点拒绝、恒等/平移/旋转位姿、NaN/Inf/0/超范围计数、全无效返回空/抛错、阈值校验、float64 深度拒绝、颜色逐点对应、越界 uv 拒绝 |
| `tests/test_io.py` | 10 | run 目录唯一、拒绝覆盖、PLY 二进制布局与 roundtrip、空点云、JSON NumPy 序列化、Depth.npy/Depth.png、RGB dtype 拒绝、8 个必需工件、metadata 只更新 run_info |
| `tests/test_evaluation.py` | 6 | 已知盒面距离、非法 extent 拒绝、三可见面评价、空点云、相同/平移点云比较、空参考拒绝 |

这些测试全部不依赖 Isaac Sim；日志在 `runs/unit_tests.log`。

## 8. 集成验收

基线运行输出：

```text
ALL CHECKS PASSED: True
```

| # | 检查 | 结果 | 证据 |
|---:|---|---|---|
| 1 | Isaac Sim 正常启动 | 通过 | boot 17.342 s |
| 2 | 目标物体可见 | 通过 | `RGB.png` 中立方体三面清晰 |
| 3 | RGB 正常获取 | 通过 | `(240,320,3)` uint8，`rgb_dtype_shape_ok` |
| 4 | Depth 正常获取 | 通过 | `(240,320)` float32 米，`depth_dtype_shape_ok` |
| 5 | 内参与位姿读取 | 通过 | fx/fy/cx/cy 与 4×4 矩阵已落盘 |
| 6 | 点云生成 | 通过 | 49840 个世界点 |
| 7 | 坐标方向正确 | 通过 | 8 角点全部落在图像内；中心像素算例与官方点云交叉独立验证方向，见 §9 |
| 8 | 尺寸与几何一致 | 通过 | ≤1 mm 子集 extent 0.600803×0.600804×0.600001 m |
| 9 | PLY 导出 | 通过 | binary PLY，读回点数与逐点 RGB 颜色均与内存点云一致 |
| 10 | Open3D 加载显示 | 通过 | 独立进程窗口 `pointcloud_world.ply` 截图确认 |

10 项检查名：

```text
rgb_dtype_shape_ok, depth_dtype_shape_ok, camera_pose_frame_ok,
cube_inside_image, valid_pixels_positive,
gt_cube_region_median_le_2mm, gt_cube_region_95pct_le_5mm,
official_cross_check_median_le_5mm,
ply_roundtrip_count_ok, ply_colors_match
```

`metadata.json` 初始写入时只有前 8 项；PLY 两项在文件落盘并读回后由 `update_run_metadata()` 补入，最终 10 项全为 `true`，`all_checks_passed=true`。

## 9. 坐标方向验证

立方体 8 个世界角点投影到 320×240：

```text
u ∈ [115.364, 203.636]
v ∈ [80.222, 169.541]
```

全部落在图像内。按 GT 距盒面 ≤2 cm 选出的立方体像素 bbox 约为 u≈[116,203]、v≈[81,169]，与投影 bbox 相符；这个比较只能作为位置/朝向的辅助检查，不能单独证明投影方向（比较对象本身来自同一相机与 GT 选择）。

方向自洽性由两条独立证据给出：

1. §5.3 的中心像素：`depth[120,160]=1.7150583267211914 m`，反投影并做世界变换后得到 `(0.29999999, -0.29431538, 0.48661448) m`，落在立方体 `+X` 面上。
2. 官方 `pointcloud` 交叉：49840 对 49840，中位差 `5.14e-7 m`；官方点云是独立实现。

由此确认：

- `u` 向右、`v` 向下；
- `cx=(W−1)/2=159.5`、`cy=(H−1)/2=119.5`；
- `camera_pose` 是 `camera_optical → world`（+X 右、+Y 下、+Z 前），前向 `R@[0,0,1]=(-0.6437207, 0.6437207, -0.4138205)`；USD 相机系的 `-Z 前` 只是采集链中的中间表示；
- 世界点由 `P_world = T_world_from_camera_optical @ P_optical` 得到，没有手工翻转 XYZ。

## 10. 点云结果

| 属性 | 值 |
|---|---|
| 分辨率 | 320×240 |
| 总像素 | 76800 |
| 有效深度 | 49840（64.9%） |
| 无效深度 | 26960（全部 NaN/Inf 背景） |
| 非正/超范围 | 0 / 0 |
| 深度范围 | 1.2990334 – 6.0507836 m |
| 平均深度 | 2.1805698 m |
| 世界点云 | 49840 点，`coordinate_frame="world"` |
| 相机点云 | 49840 点，`coordinate_frame="camera_optical"` |
| 世界 bbox | min `(-2.999897, -1.463474, -1.18e-6)`；max `(1.463474, 2.999898, 0.600000)` m |
| 点云文件 | world 747,829 B；camera 747,838 B |

图像与点云：

- [RGB.png](../runs/m1a_canonical_20261113_005652/RGB.png)：立方体 `+X/-Y/+Z` 三面，蓝色，居中。
- [Depth.png](../runs/m1a_canonical_20261113_005652/Depth.png)：按有效深度线性映射到 0–255，**近处暗、远处亮**（0=最近，255=最远）；黑色同时包含最近处与 NaN/Inf 无效背景，因此不能只看黑色判断无效区，度量值以 `Depth.npy` 为准。
- [cloud_world_camera_view.png](../runs/m1a_canonical_20261113_005652/cloud_world_camera_view.png)：Open3D 按 RGB-D 相机视角渲染的世界点云。
- [cloud_world_closeup.png](../runs/m1a_canonical_20261113_005652/cloud_world_closeup.png)：裁剪 `|x|,|y|≤0.45 m` 的近景。
- [cloud_cube_surface.png](../runs/m1a_canonical_20261113_005652/cloud_cube_surface.png)：只保留距立方体表面 ≤1 mm 的 5952 点，按相机同一视角渲染；用于检查边长与三面形状，地面点已剔除。

RGB 与 Depth 是同一帧、同一相机参数；`Depth.png` 只用于可视化，度量值以 `Depth.npy`（float32 米）为准。

## 11. 运行时间与资源占用

| 阶段 | 时间 |
|---|---:|
| Kit boot | 17.342 s |
| 场景创建 | 0.117 s |
| 相机创建/内参读取 | 0.265 s |
| timeline play | 0.120 s |
| 采集（含 warm-up） | 0.316 s |
| 反投影 + world 变换 + 颜色 | 0.0041 s |
| 官方点云读取/统计 | 0.0025 s |
| 工件保存 + PLY 读回 | 0.035 s |
| **总计** | **18.283 s** |

资源：进程 RSS 4430.2 MB，系统可用内存 701.8 MB。主要内存由 Kit/RTX 渲染器占用，不是点云本身（49840×3 float32 约 0.6 MB）。单相机、320×240、单帧满足 16 GB 机器约束。系统可用内存偏低是因为同一台机器上还有桌面/浏览器/聊天软件；不是本进程泄漏。

## 12. 已知问题与边界

1. **单帧只重建可见表面。** 立方体背面、内部和地面遮挡区没有数据；这不是缺陷，是 M1-A 的范围。
2. **边缘离群点最大 19.5 mm。** 来自立方体与地面接触边、320×240 低分辨率下关闭的 post-AA/DLSS，以及深度边缘混合。主体中位误差为 2.26e-7 m；报告同时给出 ≤1 mm 子集，避免只用中位数掩盖尾部。
3. **GT 评价的 cube_region 含地面接触点。** 6092 个 ≤2 cm 点中有少量地面点，因此全点 bbox 的 x/y extent 为 0.635 m；只保留 ≤1 mm 时 extent 为 0.6008 m。两种口径都在报告中列出。
4. **`metadata.json` 分两次写。** 初始 8 项检查，收尾补 PLY 两项和完整 timings；数据文件仍然 write-once，只有 metadata 允许一次受控更新（不是原子替换）。
5. **Open3D 的 zoom 不是 FOV。** 对只有立方体的小点云使用 `set_zoom(0.5~0.9)` 会把相机放进包围盒内部，出现“隧道/内壁”画面；`view_cloud.py --camera-view` 用 `PinholeCameraParameters` 精确设置外参和 HFOV 来避免。
6. **低分辨率警告。** Isaac 会打印 post-AA/DLSS 被禁用、`DistanceToImagePlaneSDbuff` 缺 renderVar 等 warning；error 数为 0，RGB/Depth/点云均正常。
7. **未做实时性优化。** 单帧总时间主要花在 Kit 启动；反投影本身 4.1 ms。M1-A3 的连续采集/刷新未实现。
8. **未在 640×480 下跑基线。** 分辨率是配置项，但本轮交付与 GT 数据都基于 320×240；切换到 640×480 需要重新记录该配置下的内参与边缘误差。

## 13. 证据文件索引

| 内容 | 路径 |
|---|---|
| 架构说明 | [ARCHITECTURE.md](../ARCHITECTURE.md) |
| 运行日志 | `runs/m1a_canonical_20261113_005652/run.log` |
| 最终元数据 | `runs/m1a_canonical_20261113_005652/metadata.json` |
| 内参 | `runs/m1a_canonical_20261113_005652/intrinsics.json` |
| 相机位姿 | `runs/m1a_canonical_20261113_005652/camera_pose.json` |
| 世界点云 | `runs/m1a_canonical_20261113_005652/pointcloud_world.ply` |
| 相机点云 | `runs/m1a_canonical_20261113_005652/pointcloud_camera.ply` |
| RGB | `runs/m1a_canonical_20261113_005652/RGB.png` |
| Depth（度量） | `runs/m1a_canonical_20261113_005652/Depth.npy` |
| Depth（可视化） | `runs/m1a_canonical_20261113_005652/Depth.png` |
| 单测日志 | `runs/unit_tests.log` |
| 相机 API 探针 | `probes/PROBE_REPORT.md` |
| 目标工厂冒烟 | `probes/scene_targets_probe.log` |

