# M1-B0 最终报告：Eclipson Model Z 机身单视角 RGB-D 点云重建

- 日期：2026-11-13
- 状态：**修订装配已重建并重跑；等待研究者确认装配**
- Canonical run：`runs/m1b0_canonical_20261113_133440/`
- 运行命令：`.\scripts\run_m1b0.ps1 --headless --label m1b0_canonical`
- 退出码：0；`11/11` checks 通过

## 0. 结论摘要

1. 六件机身 STL 已完成逐字节归档、SHA-256 清单、几何审计和单位推断。
2. 第一次“按 raw Z 连续串接”的装配被否决：`Fus1`/`Fus2` 之间有 **30–50 mm 真实空腔**。修订后把 `Fus1` 前段下壳体沿 raw `+Z` 平移 **145.822 mm**，与 `Fus2` 上盖/座舱盖叠放在同一轴向站；`Fus3/Fus4` 仍绕 raw `+Y` 旋转 180°，`Fus5` 不旋转。
3. 修订后活动件总长 **572.768 mm**（原 706.941 mm），`Fus1`/`Fus2` 后缘与 `Fus3` 前缘有 5 mm 搭接；30–50 mm 的**轴向断节**消失，但上下壳仍有局部开口/边界间距（见 §14）。
4. 已生成 Blender 装配 `.blend`、组合 GT 网格和 Isaac USD；USD 的包围盒、`up_axis=Z`、`meters_per_unit=1.0` 均与 GT 一致。
5. 在 Isaac Sim 6.2 中用固定 `RtxCamera + CameraSensor` 采集 640×480 RGB-D，自行反投影得到 `251,311` 个有效点；飞机区域 `12,337` 点。
6. 对 GT 网格：飞机区域点到面距离中位 `1.68e-7 m`、p95 `5.71e-7 m`，1 mm 内 100%。可见表面完整度中位 `0.850 mm`，5 mm 内 `98.11%`。官方点云交叉中位 `5.58e-8 m`。
7. 无 Isaac 单测 `49/49 OK`（M1-B0 当时；`runs/unit_tests_after_backface.log`），M1-A 基线未回归；背向剔除后再跑 M1-B0 得到当前 canonical。
8. **重要限定**：GT 与 USD 来自同一份源网格，因此“精度”证明的是 RGB-D/位姿/反投影链路与渲染几何一致，不是对源网格本身制造精度的独立验证；完整度指标相对更有独立性。
9. 装配仍是几何 + 参考图/视频推导的候选，**不是作者公布的装配矩阵**。`Fus2` 与 `Fus1` 的精确前后搭接量仍需研究者看预览确认。

## 1. 范围与禁止项

本阶段只做：机身 STL → 审计 → Blender 装配 → GT → USD → Isaac 固定相机 **单视角** RGB-D → 单帧点云 → GT 评价。

明确未实现：多视角融合、ICP、TSDF、Mesh Reconstruction、SLAM、机械臂、移动底盘、NBV、路径规划、自主探索、ROS 2。M1-A 的立方体基线、`rgbd_recon/geometry.py` 和原有 46 项无 Isaac 单测均保留；M1-B0 时新增 3 项 mesh 评价测试后共 49 项，M1-B1 后当前共 56 项。

## 2. 交付物

| 类别 | 路径 |
|---|---|
| 资产来源与许可 | `assets/aircraft_fuselage/source/SOURCE.md` |
| SHA-256 清单 | `assets/aircraft_fuselage/source/source_manifest.json` |
| STL 几何审计 | `assets/aircraft_fuselage/processed/mesh_validation.json` |
| 装配报告与预览 | `assets/aircraft_fuselage/processed/ASSEMBLY_REPORT.md`、`assembly_preview.png` |
| 装配变换 | `assets/aircraft_fuselage/processed/assembly_transforms.json` |
| GT 网格 | `assets/aircraft_fuselage/processed/aircraft_fuselage_gt.obj` / `.ply` |
| GT 元数据 | `assets/aircraft_fuselage/processed/ground_truth_metadata.json` |
| Blender 工程 | `assets/aircraft_fuselage/blender/aircraft_fuselage_assembly.blend` |
| Blender 预览 | `assets/aircraft_fuselage/processed/blender_preview_{side,top,front_quarter,rear_quarter}.png` |
| Isaac USD | `assets/aircraft_fuselage/isaac/aircraft_fuselage.usd` |
| USD 验证 | `assets/aircraft_fuselage/isaac/usd_validation.json` |
| 采集与点云 | `runs/m1b0_canonical_20261113_133440/` |
| 运行入口 | `scripts/run_m1b0.py`、`scripts/run_m1b0.ps1` |
| 构建日志 | `assets/aircraft_fuselage/blender_build.log`、`assets/aircraft_fuselage/isaac/convert.log` |
| 本报告 | `M1B0_FINAL_REPORT.md` |

`runs/m1b0_canonical_20261113_133440/` 内含：`RGB.png`、`Depth.npy`、`Depth.png`、`intrinsics.json`、`camera_pose.json`、`pointcloud_camera.ply`、`pointcloud_world.ply`、`metadata.json`、`gt_evaluation.json`、`run.log`、`cloud_world_view.png`、`cloud_aircraft_camera.png`。

## 3. 资产、许可与来源

- 来源：Pinshape item 45402，标题 “RC plane fuselage - Eclipson model Z”，作者 **Eclipson airplanes**，许可 **CC BY 4.0**。
- 原始文件位于 `D:\isaac\embodied_ai\sources\airplanes\`，未修改。
- 工作副本逐字节复制到 `assets/aircraft_fuselage/source/eclipson_model_z/`；每件 SHA-256 记录在 `source_manifest.json`，可用 `Get-FileHash` 复核。
- 页面只提供 STL 和打印说明，**没有装配矩阵或逐件位姿**；装配推导依据见 §5。

## 4. 几何审计

审计脚本：`scripts/audit_aircraft_stl.py`。下表为逐件独立网格的统计；`boundary` 是开放边，`nonmanifold` 是非流形边，`degenerate` 是零面积三角形。

| 零件 | 顶点 / 三角形 | 尺寸 (mm) | watertight | boundary / nonmanifold | duplicate / degenerate |
|---|---:|---|---:|---:|---:|
| Fus1 | 12,939 / 25,906 | 74.538 × 66.881 × 140.351 | true | 0 / 0 | 0 / 0 |
| Fus1_intake | 13,512 / 27,052 | 74.538 × 66.881 × 140.351 | true | 0 / 0 | 0 / 0 |
| Fus2 | 11,470 / 22,975 | 77.241 × 57.151 × 152.000 | false | 2 / 1 | 0 / 0 |
| Fus3 | 19,579 / 39,186 | 76.010 × 77.585 × 165.000 | true | 0 / 0 | 0 / 0 |
| Fus4 | 6,969 / 13,958 | 43.074 × 46.386 × 146.000 | false | 0 / 8 | 0 / 0 |
| Fus5 | 5,212 / 10,425 | 26.723 × 35.133 × 122.768 | false | 5 / 3 | 0 / 0 |

`Fus2`、`Fus4`、`Fus5` 不是水密网格；这是打印件本身的开放边/非流形边，不是导入造成的。GT 使用合并后网格，允许内部表面存在（机身是壳体，不是实体）。

## 5. 单位与装配修订

### 5.1 单位

按公开翼展 `1100 mm` 与零件尺寸判断 raw unit 为 **mm**；GT/USD 乘 `0.001` 转米。没有把“乘 0.001”当作未经验证的默认规则。

### 5.2 第一次装配为什么被否决

第一次把 raw Z 区间当作机身纵轴，得到 `Fus1→Fus2→Fus3→Fus4→Fus5` 的 706.94 mm 长链。实测接缝：

| 方向 | 中位 | p95 | max |
|---|---:|---:|---:|
| `Fus1` rear 边界 → `Fus2` | `42.96 mm` | `48.66 mm` | `49.11 mm` |
| `Fus2` front 边界 → `Fus1` | `31.26 mm` | `47.20 mm` | `49.87 mm` |

这是 30–50 mm 的真实空腔，不是渲染阴影。结论：**raw Z 是打印排版位置，不是装配坐标**；不能再用区间连续直接拼。

### 5.3 修订后的变换

| 零件 | 角色 | raw 装配变换 |
|---|---|---|
| `Fus1` | 前段下半壳体（含座舱/前部开口） | 沿 raw `+Z` 平移 **+145.822 mm** |
| `Fus1_intake` | `Fus1` 的互斥前段变体（带进气口） | 同一平移；不进入 GT |
| `Fus2` | 上盖/座舱盖（两个螺栓孔、矩形开口） | 单位阵，叠放在 `Fus1` 上方 |
| `Fus3` | 中段主壳体 | 绕 raw `+Y` 旋转 180°：`(x,y,z)->(-x,y,-z)` |
| `Fus4` | 后段主壳体 | 同 `Fus3` |
| `Fus5` | 尾锥 | 单位阵 |

`Fus1` 的平移量由几何决定：取 `Fus2` 的 raw Z 最大值减去 `Fus1` 的 raw Z 最大值，使两者在 `aircraft_local` 中的后缘平面对齐。

### 5.4 修订后的轴向关系

```text
Fus5  -0.28638 .. -0.16362
Fus4  -0.16662 .. -0.02062
Fus3  -0.02562 ..  0.13938
Fus2   0.13438 ..  0.28638   (上盖/座舱盖)
Fus1   0.13438 ..  0.27474   (下壳体，与 Fus2 同站)
```

- `Fus1`/`Fus2` 是同一前段站的**上下叠放**，不再前后串接。
- `Fus2` 后缘与 `Fus3` 前缘重叠 5 mm；`Fus1` 后缘与 `Fus3` 前缘也在 5 mm 内。
- 修订后活动件总长 **572.768 mm**，而不是 706.941 mm；30–50 mm 的轴向断节消失。上下壳之间仍有局部开口/边界间距，不能称为完整闭合蒙皮。

### 5.5 几何与参考证据

- **截面**：x = 150/200 mm 处，`Fus1` 是下方 U 形壳，`Fus2` 是上方拱壳；x = 75/100 mm 处已进入 `Fus3`，显示完整环。见 `assembly_preview.png` 右下。
- **上盖特征**：`Fus2` 有两个圆孔和矩形开口，和装配视频 `assets/aircraft_fuselage/reference/f_033.jpg` / `f_036.jpg` 中带两个 M3 螺栓孔的长条黑色盖板一致。
- **座舱开口**：`Fus1` 顶部是开放壳体，外侧有菱形开口；公开照片 `assets/aircraft_fuselage/reference/eclipson_ref1.jpg` / `assets/aircraft_fuselage/reference/eclipson_ref_203770.jpg` 显示真实 Model Z 的透明座舱位于机头后方。
- **备选件**：`Fus1_intake` 与 `Fus1` 包围盒相同，表面中位差 `0.46 mm`，差异集中在进气口；按同一平移处理，不进入 GT。

### 5.6 装配不确定性（必须报告）

作者没有公开逐件装配矩阵；本报告是**几何 + 参考图/视频推导的候选**。`Fus2` 与 `Fus1` 的精确前后搭接量、`Fus2` 前端是否应再后退几毫米，仍需研究者看 `assembly_preview.png`、`blender_preview_side.png` 后确认。没有为了视觉效果移动任何零件；所有变换都在 `assembly_transforms.json`。

## 6. GT 网格

生成脚本：`scripts/build_aircraft_gt.py`；预览脚本：`scripts/render_assembly_preview.py`。

- 文件：`aircraft_fuselage_gt.obj`、`aircraft_fuselage_gt.ply`
- 坐标系：`aircraft_local`，`+X` 机头、`+Y` 横向、`+Z` 上
- 原点：五件活动件 AABB 中心
- 尺寸：`0.57276758 × 0.08997583 × 0.08845814 m`
- 顶点 / 三角形：`56,169 / 112,450`
- 表面面积约 `0.205158 m²`
- 包含：Fus1 + Fus2 + Fus3 + Fus4 + Fus5
- 不包含：`Fus1_intake`（备选）、打印支撑、舵面/机翼/起落架
- 用途：**只用于评价**，不参与反投影、位姿求解或 USD 生成

## 7. Blender 装配

- 版本：Blender `4.5.10 LTS`，`C:\Program Files\Blender Foundation\Blender 4.5\blender.exe`
- 脚本：`scripts/build_aircraft_blend.py`
- 导入：`bpy.ops.wm.stl_import(filepath=..., global_scale=1.0, use_scene_unit=False, forward_axis="Y", up_axis="Z", use_mesh_validate=True)`
- 每件 `obj.matrix_world = Matrix(local_transform_4x4)`；五件活动件挂在 `AircraftFuselage` empty 下；`Fus1_intake` 放入隐藏的 `Alternatives` 集合。
- 输出：`assets/aircraft_fuselage/blender/aircraft_fuselage_assembly.blend`
- Blender 装配 bbox 与 GT 一致：`0.572767615 × 0.089975849 × 0.088458106 m`
- 预览是 Workbench 渲染，共四张：侧视、俯视、前 3/4、后 3/4。

## 8. USD 转换

- 脚本：`scripts/convert_aircraft_usd.py`
- 转换器：Isaac Sim 自带 `omni.kit.asset_converter`
- 关键实现：`create_converter_task(...)` 后必须 `asyncio.run(task.wait_until_finished())`；只轮询 `is_finished()` 不会推进转换。
- 关键选项：`use_meter_as_world_unit=True`、`single_mesh=True`、`smooth_normals=True`、`create_world_as_default_root_prim=True`、`merge_all_meshes=True`、`convert_stage_up_z=True`、`convert_stage_up_y=False`。
- 输出：`assets/aircraft_fuselage/isaac/aircraft_fuselage.usd`，`5,055,214 B`
- 验证：`up_axis=Z`、`meters_per_unit=1.0`、默认 prim `/World`、mesh prim `/World/mesh`、bbox `−0.286384..0.286384 / −0.044988..0.044988 / −0.044229..0.044229`；与 GT extent 一致。

## 9. Isaac 场景与相机

场景：`AircraftSceneSpec` + `build_aircraft_scene`，USD 引用到 `/World/Aircraft`，中心 `(0,0,0.30) m`；6 m 地面；DomeLight 1000。

相机（`RtxCamera + CameraSensor`，640×480）：

| 项 | 值 |
|---|---|
| eye | `(0.75, −1.00, 0.72) m` |
| target | `(0, 0, 0.30) m` |
| up | `+Z`（视线不平行） |
| focal length | `0.050 m` |
| apertures | `0.036 × 0.027 m` |
| clip | `0.01 – 100 m` |
| `fx, fy` | `888.8888484166017`, `888.8888790774249` |
| `cx, cy` | `319.5`, `239.5` |
| 位姿 | `camera_optical → world`，`p_world = R @ p_optical + t` |
| 深度 | `distance_to_image_plane`，沿光轴，米 |

`CameraSensor` 会强制方像素，所以 `fx≈fy`；读回值与理论 `f/aperture*W` 的差异 < `1e-7`。全部 8 个 USD 包围盒角点投影在图像内，uv bbox `[160.680, 513.105] × [175.498, 324.116]`。包围盒由 `UsdGeom.BBoxCache` 从已加载 USD 读回，不使用 GT OBJ 的常量。

## 10. 采集与反投影

- 分辨率 `640×480`；warm-up `3` 次 `app.update()`。
- 有效深度 `251,311 / 307,200`（`81.81%`）；无效 `55,889` 全是飞机/地面之外的 `NaN/Inf` 背景，`0` 个非正或超范围。
- 深度范围 `1.128008 – 5.351342 m`，均值 `2.205499 m`。
- 反投影仍是 `X=(u−cx)Z/fx, Y=(v−cy)Z/fy, Z=Depth`；相机系 → 世界系用 `T_world_from_camera_optical`；颜色按同一 `(u,v)` 取。
- 输出：相机系 `pointcloud_camera.ply`、世界系 `pointcloud_world.ply`，binary little-endian，15 B/点。

## 11. GT 评价

GT 评价写入 `gt_evaluation.json`，官方点云交叉写入 `metadata.json` 的 `run_info.official_cross_check`；两者都不进入重建。`run_m1b0.py` 在 `reconstruct_frame()` 返回后才加载 GT OBJ。

### 11.1 精度（飞机区域 12,337 点）

| 指标 | 值 |
|---|---:|
| 中位 | `1.6784277e-7 m` |
| 均值 | `1.2093273e-6 m` |
| RMSE | `7.4396285e-6 m` |
| p95 | `5.7065032e-7 m` |
| 最大 | `1.7901280e-4 m` |
| 1/2/5/10/20 mm 内 | `100% / 100% / 100% / 100% / 100%` |

飞机区域定义：世界坐标系中 GT bbox 向外扩 `2 cm`；源点云 `251,311` 点中有 `12,337` 点在区域内。

### 11.2 可见表面完整度

从 GT 网格均匀采样 `20,000` 点，先用法线朝向剔除 `9,931` 个背面样本，再用“投影深度 vs 渲染深度”一致性保留当前相机下可见的 `5,032` 点（深度差 ≤ `8 mm`，seed=0），最后算每个可见 GT 点到**飞机区域点云（12,337 点）**的最近距离。

| 指标 | 值 |
|---|---:|
| 中位 | `8.4999083e-4 m` |
| 均值 | `1.2387069e-3 m` |
| RMSE | `1.6689513e-3 m` |
| p95 | `3.7303722e-3 m` |
| 最大 | `7.4571552e-3 m` |
| ≤1 mm | `60.00%`（3,019 / 5,032） |
| ≤2 mm | `83.68%`（4,211 / 5,032） |
| ≤5 mm | `98.11%`（4,937 / 5,032） |
| ≤10 mm | `100%` |

### 11.3 官方点云交叉验证

官方 `pointcloud` annotator 在区域内也是 `12,337` 点；本实现点云到官方点云：中位 `5.5755040e-8 m`、均值 `5.9881476e-8 m`、RMSE `6.6755506e-8 m`、p95 `1.1461323e-7 m`、最大 `2.6294364e-7 m`。

### 11.4 如何解读

- **精度指标是“管线一致性”**：GT/USD 来自同一源网格，亚微米中位主要证明位姿、内参、深度反投影和坐标变换没有系统性偏差；不能据此宣称源网格本身有亚微米制造精度。
- **完整度指标更接近独立评价**：它从 GT 采样，并同时做法线背向剔除与深度一致性筛选，衡量“相机应该看到的表面有多少被点云覆盖”；中位 0.85 mm、5 mm 内 98.11% 是本次更有信息量的指标。
- 最大误差 `0.179 mm`（精度）/`7.46 mm`（完整度）出现在薄壁边缘、遮挡边界和采样间隙，属单视角可见表面重建的预期边界。

## 12. 性能与资源

| 阶段 | 时间 |
|---|---:|
| boot | `13.408 s` |
| scene | `0.081 s` |
| camera setup | `0.192 s` |
| play | `0.077 s` |
| capture | `0.196 s` |
| reconstruct | `0.028 s` |
| official pointcloud | `0.011 s` |
| save | `0.057 s` |
| total | `21.666 s` |

进程 RSS `4,964.0 MB`；系统可用内存 `3,314.6 MB`。单相机、单帧、640×480，无并行/多 GPU。

## 13. 视觉证据

| 内容 | 文件 |
|---|---|
| RGB（640×480） | `runs/m1b0_canonical_20261113_133440/RGB.png` |
| Depth 可视化（近暗远亮） | `runs/m1b0_canonical_20261113_133440/Depth.png` |
| 世界点云（Open3D 相机视角，含地面） | `runs/m1b0_canonical_20261113_133440/cloud_world_view.png` |
| 飞机区域点云（裁剪 bbox） | `runs/m1b0_canonical_20261113_133440/cloud_aircraft_camera.png` |
| 装配预览（按零件着色 + 截面） | `assets/aircraft_fuselage/processed/assembly_preview.png` |
| Blender 侧视 | `assets/aircraft_fuselage/processed/blender_preview_side.png` |

点云轮廓与 RGB 一致：机头在前、尾锥在后；前段能看到 `Fus2` 上盖/座舱盖与 `Fus1` 下壳体的叠放关系。没有补面，开口保留。

## 14. 已知问题与边界

1. **装配未获作者确认**：变换由几何 + 参考图/视频推导，未见官方装配矩阵；研究者在验收时应重点看 `assembly_preview.png`、`blender_preview_side.png` 和 `RGB.png` 的前段搭接。
2. **开口壳体**：`Fus1` 顶部/前端、`Fus2` 底部都是开放壳体；这可能是有意的座舱/电池/电机舱。上下壳/座舱开口边界仍有局部间隙（约 10–36 mm 量级），不是完整闭合蒙皮。源 STL 集没有独立透明 `Canopy` 件，**透明座舱件不在本集**；当前 GT 忠实反映给定 STL 的几何，不补面。
3. **单视角**：只重建当前相机可见表面；背面、内部肋、被遮挡区域不在覆盖率评价内。
4. **GT 同源**：GT/USD 来自同一份 Blender 导出网格，精度指标是管线一致性；完整度指标更接近独立评价。
5. **透明座舱件不在本集**：本次源集是活动件 `Fus1`–`Fus5` + 备选 `Fus1_intake`，共 6 个 STL，没有独立的透明 `Canopy` 件；`Fus2` 提供前段上盖/座舱开口结构，RGB/点云中开口保留是给定几何的真实结果，不是漏面。
6. **拓扑缺陷**：`Fus2` 有 2 条边界边/1 条非流形边，`Fus4` 有 8 条非流形边，`Fus5` 有 5 条边界边/3 条非流形边；保留原样，未静默修补。
7. **未做**：多视角、ICP、TSDF、SLAM、机械臂、底盘、NBV；按要求在 M1-B0 停止。

## 15. 复现

```powershell
# 1. 重建 GT 与装配变换
& D:\isaac\sim62\Scripts\python.exe scripts\build_aircraft_gt.py

# 2. 装配预览
& D:\isaac\sim62\Scripts\python.exe scripts\render_assembly_preview.py

# 3. Blender 工程与预览
& 'C:\Program Files\Blender Foundation\Blender 4.5\blender.exe' --background --factory-startup --python scripts\build_aircraft_blend.py

# 4. USD
$env:OMNI_KIT_ACCEPT_EULA='YES'
& D:\isaac\sim62\Scripts\python.exe scripts\convert_aircraft_usd.py

# 5. 单视角 RGB-D / 点云 / GT 评价
& .\scripts\run_m1b0.ps1 --headless --label m1b0_canonical
```

验收门槛：`ALL CHECKS PASSED: True`；`rgb_dtype_shape_ok`、`depth_dtype_shape_ok`、`camera_pose_frame_ok`、`aircraft_inside_image`、`valid_pixels_positive`、`gt_accuracy_median_le_2mm`、`gt_accuracy_p95_le_5mm`、`gt_visible_completeness_median_le_5mm`、`official_cross_check_median_le_5mm`、`ply_roundtrip_count_ok`、`ply_colors_match` 共 11 项全 true。

## 16. 验收清单

- [x] 资产归档、SHA-256、许可与单位证据
- [x] 逐件拓扑/尺寸审计
- [x] 修订装配变换与 GT 重建
- [x] Blender `.blend` 与四张预览
- [x] USD 转换与坐标系/单位验证
- [x] Isaac 固定相机 RGB-D 采集
- [x] 自行反投影、彩色点云、二进制 PLY
- [x] 11 项集成 checks（`ALL CHECKS PASSED: True`）
- [x] GT 精度/可见完整度/官方点云交叉
- [x] 49 项无 Isaac 单测（M1-B0 当时；M1-B1 后共 56 项）
- [ ] 研究者确认修订装配（当前唯一未闭环项）
- [ ] 多视角/ICP/TSDF/SLAM（明确不在本阶段）
