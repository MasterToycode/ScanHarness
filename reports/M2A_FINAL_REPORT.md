# M2-A 固定底座机械臂 + 末端 RGB-D 三视角扫描报告

日期：2026-11-13  
工程：`D:\\isaac\\embodied_ai`  
状态：**完成，等待研究者验收**；未进入 M2-B、SLAM/NBV/移动底盘。

---

## 0. 结论摘要

- 在 Isaac Sim 6.2 中加载了固定底座 UR10e，末端 `wrist_3_link` 下安装 `RtxCamera + CameraSensor`。
- 相机位姿**由实际关节角 + 自写 URDF FK 计算**；Isaac Camera Prim 位姿只用于独立验证。
- 三视角 `left / top / right` 由飞机 USD 包围盒计算，三帧均完成真实关节运动、RGB-D 采集、FK/GT 两套世界点云。
- 20 项运行 check 全部通过（每视角 6 项 + 2 项融合）；FK/GT 平移误差最大 **0.0181 mm**，旋转误差最大 **0.00173°**，远低于 5 mm / 0.5° 门槛。
- FK 点云、GT 点云分别融合并评价；两者精度接近，位姿误差对最终点云的实测影响为：中位 **8.72 µm**、p95 **22.29 µm**、max **0.95 mm**。
- 66 项不依赖 Isaac 的单测通过（M1 的 56 项 + M2 新增 10 项）。

canonical 运行：

```text
runs/m2a_canonical_20261113_161629/
```

---

## 1. 任务边界

本阶段只做：

1. 固定底座六自由度机械臂；
2. 相机固定安装在末端；
3. 用实际关节角 + FK 计算相机位姿；
4. 三视角（左/上/右）扫描；
5. FK Pose Fusion 与 GT Pose Fusion 两套结果；
6. 量化 FK/GT 位姿误差；
7. 单元测试与报告。

明确**没有做**：ICP、TSDF、Marching Cubes、Mesh 重建、SLAM、NBV、移动底盘、ROS 2、自主路径规划。  
三视角是固定规则生成的验证性扫描，不是自主探索。

---

## 2. 软件架构

```text
rgbd_recon/
  robot/
    urdf_chain.py      URDF 解析 + 纯 NumPy FK
    ik.py              scipy 数值 IK（多初值 + 关节限位）
    camera_mount.py    wrist -> camera_optical 固定安装关系
    loader.py          Isaac Articulation / 相机 / base 固定
    scan_plan.py       由目标 bbox 生成 left/top/right 三视角
  sim/
    camera.py          RtxCamera + CameraSensor（复用）
    capture.py         RGB-D 抓取（capture 前刷新真实位姿）
    scene.py           飞机 + 地面 + 灯光（复用）
  geometry.py          Depth -> camera XYZ -> world（未改）
  types.py             CameraIntrinsics / RGBDFrame / PointCloud（未改）
  multiview/
    fusion.py          拼接 + voxel（无 ICP）
    evaluation.py      可见/遮挡/全表面 GT 评价（复用）
tests/
  test_robot.py        FK / IK / mount / 三视角规划
scripts/
  run_robot_scan.py    本阶段主入口
  run_robot_scan.ps1   EULA + 启动包装
```

M1-A / M1-B0 / M1-B1 的 `geometry.py`、`types.py`、`fusion.py`、`evaluation.py` 未重写；M2 只新增 robot 层与入口。

---

## 3. 坐标系链

```text
p_world = T_world_from_camera_optical @ p_camera_optical

T_world_from_camera_optical
  = T_world_from_base
  @ T_base_from_tool(q_actual)
  @ T_tool_from_camera_optical
```

- `world`：Isaac 世界系，Z 向上，米。
- `base_link`：机械臂底座，`base_world_m=(0.7, 0, 0)`，yaw=0。
- `wrist_3_link`：UR10e 末端 tool frame。
- `camera_optical`：+X 右、+Y 下、+Z 前；与 M1 完全一致。
- 相机 mount：`T_tool_from_camera_optical`，平移 `(0, 0, 0.08) m`，旋转为单位阵。

`Transform` 的约定仍是：

```text
p_to = R_to_from @ p_from + t_to_from
```

`capture_frame()` 现在在数据就绪后调用 `camera.refresh()`；因此 `frame.camera_pose` 是**移动后的实际 GT 位姿**，不是相机初始化时缓存的旧位姿。这是本轮修掉的一个真实 bug。

---

## 4. 机械臂资产与运动学

### 4.1 资产

- 几何/物理：`D:\\isaac\\sim62\\Lib\\site-packages\\isaacsim\\exts\\isaacsim.asset.transformer.rules\\data\\tests\\ur10e\\configuration\\ur10e_physics.usd`
  - 28 个 Mesh，6 个 revolute joint，`/ur10e/root_joint` 带 ArticulationRootAPI。
  - bbox 约 `(-0.0949,-0.0949,0) .. (1.2312,0.2906,0.2746)`（未加 0.7 m 底座偏移）。
- 运动学：`D:\\isaac\\sim62\\Lib\\site-packages\\isaacsim\\extsDeprecated\\isaacsim.robot_motion.motion_generation\\motion_policy_configs\\universal_robots\\ur10e\\ur10e.urdf`
  - 6 个 revolute：`shoulder_pan_joint`、`shoulder_lift_joint`、`elbow_joint`、`wrist_1_joint`、`wrist_2_joint`、`wrist_3_joint`。
  - 解析 origin xyz/rpy、axis、limit；固定关节不占 q。

> 说明：UR10e 资产是 Isaac Sim 自带的测试用 `ur10e_physics.usd`，不是 Universal Robots 官方发布的完整机器人包。几何、关节名、链关系已实测；正式生产使用前应替换为官方 UR10e 资产并重新做 FK/GT 验证。

### 4.2 FK 验证

纯 Python URDF FK 零位 `wrist_3_link` 位置：

```text
(1.18425, 0.29070, 0.06085) m
```

Isaac USD 零位读回：

```text
(1.18417375, 0.29070115, 0.06020118) m（base 加 0.7 后为 1.88417, 0.29070, 0.06020）
```

二者位置误差约 `1.5e-7 m`；证明关节顺序、origin、axis、tool link 均正确。

---

## 5. IK 与三视角规划

- `solve_ik()`：scipy `least_squares`，轴角残差 + 位置残差加权；当前 q / 零位 / 3 个随机初值；严格检查 URDF 关节限位。
- 三视角由飞机 USD 世界包围盒生成：
  - `left = (cx, cy - half_y - 0.55, cz + 0.25)`
  - `right = (cx, cy + half_y + 0.55, cz + 0.25)`
  - `top = (cx, cy, cz + half_z + 0.45)`
  - 全部看向 bbox 中心；top 的 up 轴取 `+X`，避免与视线平行。
- 三视角均先做 IK 成功性检查，再执行关节目标；没有直接搬用 M1-B1 的虚拟相机位置。

飞机实际 bbox（场景坐标）：

```text
[-0.286384, -0.044988, 0.305771] .. [0.286384, 0.044988, 0.394229] m
```

---

## 6. 实际运行结果

### 6.1 每视角关节与位姿

| 视角 | 实际 q (rad) | FK 相机位置 (m) | GT 相机位置 (m) | 平移误差 | 旋转误差 |
|---|---|---|---:|---:|---:|
| left | `[-2.47204, -0.83808, 0.59624, -0.35058, -2.37872, 2.68646]` | `(-0.000679, -0.595508, 0.597778)` | `(-0.000673, -0.595514, 0.597778)` | **8.30 µm** | **0.000525°** |
| top | `[-3.39288, -1.49835, 1.04967, -1.12010, -1.57083, 2.89014]` | `(-0.000765, 0.000107, 0.842923)` | `(-0.000770, 0.000091, 0.842917)` | **18.11 µm** | **0.001692°** |
| right | `[-4.14595, -0.78954, 0.49614, -0.16599, -1.05329, 3.38311]` | `(-0.000490, 0.595751, 0.597869)` | `(-0.000495, 0.595741, 0.597875)` | **12.29 µm** | **0.001292°** |

- 关节实际值与命令值最大偏差：**0.002175 rad**（约 0.125°），来自位置伺服稳态误差，不是 FK 误差。
- 三视角均通过 5 mm / 0.5° 检查。
- 相机内参：`fx=213.3333`、`fy=213.3333`、`cx=159.5`、`cy=119.5`，320×240；`CameraSensor` 强制方像素。
- 有效深度像素：left 54,448；top 76,800；right 54,599（top 全画面命中地面/飞机）。

### 6.2 每视角保存的 12 类数据

`views/view_000..002/` 每目录包含：

```text
RGB.png
Depth.npy
Depth.png
intrinsics.json
joint_states.json
commanded_joint_positions.json
fk_camera_pose.json
gt_camera_pose.json
camera_pose_error.json
pointcloud_camera.ply
pointcloud_world_fk.ply
pointcloud_world_gt.ply
metadata.json
```

`metadata.json` 还记录 `timestamp`、`frame_id`、`coordinate_frames`、capture 统计、重建统计、实际/命令关节角、FK/GT 位姿误差。

### 6.3 在 Isaac GUI 里看机械臂移动

canonical 默认 `--headless`，不会出现窗口。要看真实运动：

```powershell
.\scripts\run_robot_scan.ps1 --gui --steps 600 --view-hold-seconds 3 --hold-seconds 20 --skip-eval
```

- `--gui` 打开 Isaac 窗口；
- `--steps 600` 每个视角用 600 个 `app.update()` 做线性关节插值，肉眼可见转动；
- `--view-hold-seconds 3` 每个视角停 3 秒；
- `--hold-seconds 20` 结束后停留 20 秒；
- `--skip-eval` 跳过 GT 评价，缩短演示；
- GUI 自动切到 `DemoCamera`，同时框住机械臂与飞机；该相机不参与重建。
- 示例截图：`runs/m2a_gui_moving.png`。

---

## 7. FK / GT 两套融合与评价

### 7.1 融合

- FK 点云：每帧用 `T_world_from_camera_optical_fk` 变换后拼接。
- GT 点云：每帧用 Isaac Camera Prim 读回的 `T_world_from_camera_optical_gt` 变换后拼接。
- 二者都只做：坐标一致性检查 → 拼接 → 1.5 mm voxel → 机身 bbox ±2 cm 裁剪；**无 ICP**。

| 量 | FK | GT |
|---|---:|---:|
| 原始世界点 | 185,847 | 185,847 |
| voxel 后 | 177,334 | 177,334 |
| 机身裁剪后 | 11,104 | 11,115 |

产物：

```text
fused/fused_fk_full.ply
fused/fused_gt_full.ply
fused/fused_fk_aircraft.ply
fused/fused_gt_aircraft.ply
fused/fused_fk_aircraft.png
fused/fused_gt_aircraft.png
fused/fusion_evaluation.json
```

### 7.2 GT 评价

以 `aircraft_fuselage_gt.obj` 为基准，按飞机场景位姿 `(0,0,0.35)` 平移；GT 与 USD 同源，因此这是“仿真内一致性 + 几何精度”评价，不是独立扫描仪精度。

| 指标 | FK 点云 | GT 点云 |
|---|---:|---:|
| accuracy 中位 | **4.98 µm** | **0.326 µm** |
| accuracy p95 | 15.54 µm | 4.51 µm |
| accuracy max | 0.422 mm | 0.426 mm |
| 1 mm 内 | 100% | 100% |
| 可见完整度中位 | 1.213 mm | 1.213 mm |
| 可见 5 mm 内 | **95.66%** | 95.65% |
| 可见表面占比 | 45.14% | 45.15% |
| 遮挡表面占比 | 54.86% | 54.85% |
| 5 mm F-score | **0.9778** | 0.9778 |
| 10 mm F-score | 1.000 | 1.000 |

FK 与 GT 点云直接最近邻：

```text
median 8.72 µm
p95   22.29 µm
max    0.95 mm
```

结论：本轮 FK 误差在点云上只造成约 5–9 µm 级差异；最终精度主要受深度/采样/可见性限制，而不是 FK 位姿误差。

![FK 融合机身点云](../runs/m2a_canonical_20261113_161629/fused/fused_fk_aircraft.png)

---

## 8. 运行时间与资源

canonical 运行：

- Kit 启动约 11.4 s；
- 三视角执行 + 采集 + 保存 + 融合 + 评价约 14.34 s（脚本 `timings_s.total`，不含 Kit 启动/关闭）；
- 整个进程墙钟约 26 s；
- 240×320，单相机，三视角，单进程；
- 未使用多 GPU / 并行。

---

## 9. 测试

- `python -m unittest discover -s tests -v`
- `Ran 66 tests in 1.38s`，`OK`。
- 日志：`runs/unit_tests_after_m2a.log`。
- 新增 `tests/test_robot.py`：6 关节链、零位 FK、限位拒绝、IK 求解、mount 变换、look-at 朝向、相机 target 往返、三视角 bbox 规划。

M1-A / M1-B0 / M1-B1 的 56 项测试全部保留并通过。

---

## 10. 已知问题与边界

1. **UR10e 资产是 Isaac 测试用 `ur10e_physics.usd`**，不是官方完整机器人包；正式使用应换官方资产并重验 FK/GT。
2. **没有连续碰撞/自碰撞规划**：IK 只检查关节限位，关节目标后直接 `app.update()` 到稳态；未做轨迹插值、扫掠碰撞、自碰撞检查。三视角是固定验证性位置，不是自主规划器。
3. **right 视角 RGB 左缘可见机械臂本体**（约画面边缘）；机身点云裁剪后已排除，但原始 RGB 没有做机器人遮挡剔除。
4. **三视角覆盖有限**：可见表面 45.14%，遮挡 54.86%；这是三视角的几何上限，不是算法失败。
5. **GT 与 USD 同源**：评价证明“仿真内几何一致 + FK 正确”，不能替代真实扫描仪精度。
6. 相机分辨率沿用 M1-A 的 320×240；M1-B1 的 640×480 未用于本阶段。
7. 未做 ICP / TSDF / SLAM / NBV / 移动底盘 / ROS 2。

---

## 11. 复现

```powershell
cd D:\isaac\embodied_ai
.\scripts\run_robot_scan.ps1 --headless --label m2a_canonical
```

单测：

```powershell
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -v
```

查看 FK/GT 融合点云：

```powershell
& D:\isaac\sim62\Scripts\python.exe scripts\view_cloud.py `
  runs\m2a_canonical_20261113_161629\fused\fused_fk_aircraft.ply --show
```

---

## 12. 交付清单

- 代码：`rgbd_recon/robot/{urdf_chain,ik,camera_mount,loader,scan_plan}.py`
- 入口：`scripts/run_robot_scan.py`、`scripts/run_robot_scan.ps1`
- 数据：`runs/m2a_canonical_20261113_161629/`（3 视角 × 12 类工件 + 两套融合 + 评价）
- 测试：`tests/test_robot.py`，总计 66 项
- 文档：本报告、`M2A_AUDIT_AND_PLAN.md`
- 截图：`fused/fused_fk_aircraft.png`、`fused/fused_gt_aircraft.png`
