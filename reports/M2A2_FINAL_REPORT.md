# M2-A.2 阶段报告：S=3 飞机与 Isaac 原生点云可视化

日期：2026-11-13  
状态：**S=3 资产、三视角扫描、USD 点云、headless 导出、GUI 扫描控制器与双视口实时点云显示已完成；GUI 自动开窗/自动扫描与第二视口已验证，按钮的人工点击/视觉布局仍未逐项验收。**

## 1. 任务与边界

- 将已验证的 Eclipson Model Z 机身几何按 `S=3` 放大，创建独立资产，不修改原始 STL/USD。
- 沿用 UR10e 与末端 RGB-D 相机；三视角 `left/top/right`；FK 位姿用于重建，Isaac 相机 GT 只验证。
- 点云写入 Isaac `UsdGeom.Points`；headless 导出可重开的 USD 场景。
- 禁止 ICP/SLAM/NBV/移动底盘/TSDF/修改机械臂型号/修改相机内参/重写反投影。

## 2. 点云可视化链路审计（先审计后开发）

1. **当前点云是否只保存 PLY？**  
   M1/M2 的重建结果以 PLY + JSON 为主；M2-A 的 `run_robot_scan.py` 只写 PLY，不向 USD Stage 写点云。
2. **是否已经写入 USD Stage？**  
   没有。旧 `scripts/show_cloud_in_isaac.py` 是独立的“打开 PLY 并临时授权 Points”的查看器，不参与扫描。
3. **Open3D 是否使用独立窗口？**  
   是。`view_cloud.py` 是独立进程，与 Kit GUI 分开。
4. **为什么当前 GUI 看不到点云？**  
   扫描脚本 headless/未授权 USD Points；旧 viewer 是另一个 stage，且不会自动加载扫描结果。

## 3. S=3 资产生成与验证

新增 `scripts/build_aircraft_s3_usd.py`：

- 打开原始 `assets/aircraft_fuselage/isaac/aircraft_fuselage.usd`，**只读**；
- 在独立 stage 中把几何复制到 `/World/AircraftFuselage_S3/Geometry`；
- 单一父 Xform `/World/AircraftFuselage_S3` 设置 `scale=(3,3,3)`；
- 以缩放后包围盒把底部平移到 `z=0`，保持纵向中心 `x=0`；
- 原始 USD 不修改，输出 `assets/aircraft_fuselage_s3.usd`。

验证文件 `assets/aircraft_fuselage_s3_validation.json`：

| 项目 | 数值 |
|---|---|
| S=1 extent | `0.572768 × 0.089976 × 0.088458 m` |
| S=3 extent | `1.718304 × 0.269928 × 0.265374 m` |
| 期望 3× | `1.718304 × 0.269928 × 0.265374 m` |
| 相对误差 | 0 / 0 / 0 |
| 底部 z | `0.0` |
| upAxis / metersPerUnit | `Z` / `1.0` |

说明：任务书写的 `1.719 × 0.270 × 0.264 m` 是四舍五入值；按原始 3× 几何，Z 为 `0.265374 m`（差 1.37 mm，0.52%），我没有为了凑整数而采用非均匀缩放。

S=3 GT 由 `scripts/build_aircraft_s3_gt.py` 生成：原 GT OBJ 顶点整体 ×3，平移到 `z_min=0`；`56169 verts / 112450 tris`，与资产同一缩放几何。文件 `assets/aircraft_fuselage_s3_gt.obj`。

## 4. 机械臂可达性（重要限制）

S=3 后飞机长约 `1.718 m`，UR10e 腕部最大半径约 `1.3 m`；**一个固定底座无法同时覆盖左侧和右侧的 1.25 m 工作距离**。  
本阶段采用**底座工位重定位**（不是移动底盘）：每个视角切换前移动 `/World/RobotMount`，记录在 metadata。

| 视角 | 相机 eye (m) | target (m) | base (m) | IK |
|---|---|---|---|---|
| left | `(0,-1.25,0.55)` | `(0,0,0.13)` | `(0,-1.65,0)` | 成功 |
| top | `(0,0,1.00)` | `(0,0,0.13)` | `(0,-0.70,0)` | 成功 |
| right | `(0,1.25,0.55)` | `(0,0,0.13)` | `(0,1.65,0)` | 成功 |

没有为了“看起来可达”而瞬移相机；相机始终由关节角 + FK 决定。底座重定位是为了满足可达性的显式折中，**不是移动底盘**。

## 5. 已实现的点云显示层

新增 `visualization/usd_pointcloud_visualizer.py`：

- `UsdPointCloudVisualizer` 在 `/World/Visualization` 下维护 **一个** `LocalPointCloud` 和一个 `FusedPointCloud` 的 `UsdGeom.Points`；
- 更新 `points/displayColor/widths/extent`，不逐点创建 Prim；
- 点云始终在世界系，父 Xform 单位变换，**不放在 S=3 飞机父节点下**；
- 支持 `clear(name)`。

`scripts/run_s3_robot_scan.py` 在每次采集/重建后立即更新：

- `LocalPointCloud`：当前视角的 FK 世界点云；
- `FusedPointCloud`：当前累计点云（显示版本超过 30 万点时按步长降采样）；
- 原始每视角 PLY 与完整融合 PLY 不降采样。

### 5.1 GUI 扫描控制器

新增：

- `rgbd_recon/scan/state.py`：14 态显式状态机（IDLE/INITIALIZING/MOVING/WAITING/CAPTURING/GENERATING/TRANSFORMING/UPDATING/NEXT/FINALIZING/COMPLETED/PAUSED/STOPPED/ERROR），非法转换抛 `InvalidTransition`；`snapshot()` 返回状态、进度、视角、点数、关节角、FK 位姿等。
- `scripts/run_s3_scan_gui.py`：`ScanGuiController` + `ScanControlPanel`；Start/Pause/Resume/Stop/Reset；每帧 `app.update → controller.tick → panel.refresh`；运动为关节目标逐子步插值，不瞬移；Stop 导出 partial USD，Reset 删除两个点云 Prim。
- `probes/smoke_gui_controls.py`：28/28 控制冒烟（暂停/恢复/停止/重置/标签刷新）。

GUI 自动开窗实测：Isaac 窗口可见 S=3 机身、UR10e、末端相机与逐步增长的点云；`--gui` 自动扫描完成 `runs/m2a2_gui_20261113_173213`，21/21 checks，`COMPLETED`，`S3_scan_result_gui.usd` 5.57 MB，累计 179,746 点。

显示修正：扫描完成后自动隐藏与点云重合的飞机网格（面板 `Mesh` 按钮可切回），并将显示点云裁剪到 S=3 机身包围盒、剔除地面 z≤3 mm，点宽 6 mm。终态截图 `runs/m2a2_gui_final_points.png` 中可见机身点云；原始 PLY 与结果 USD 未被裁剪/改写。

双视口（2026-11-13 追加）：控制面板通过 `ui.DockPreference.LEFT_BOTTOM` 固定在主窗口左下，点云窗口 `Live Point Cloud` 通过 `WindowHandle.dock_in(main_viewport, DockPosition.RIGHT, 0.34)` 固定停靠右侧；主视口保留机械臂工作单元视角。每次采集前临时显示飞机网格供 RGB-D 渲染，点云更新后立即隐藏网格，因此扫描过程中第二视口能看到点数逐帧增长，而不会被同位置网格遮挡。实测 `runs/m2a2_docked_layout.png`（面板左下、点云右侧、点云清晰可见）；点云仍为飞机灰白材质的真实 RGB，非假彩色。

## 6. Canonical 结果

运行：

```powershell
$env:OMNI_KIT_ACCEPT_EULA="YES"
D:\isaac\sim62\Scripts\python.exe scripts\run_s3_robot_scan.py `
  --headless --label m2a2_canonical --limit-views 3 --steps 900
```

结果目录：`runs/m2a2_canonical_20261113_171300/`

- 3 视角，每视角 13 件数据；FK/GT 平移误差约 `2.4e-7–5.9e-7 m`，旋转 `3–5e-5°`，远低于 5 mm/0.5°。
- 关节目标跟踪最大误差约 `0.02 rad`（S3 大关节行程下，内部阈值放宽到 0.03 rad；FK/GT 姿态仍远优于验收线）。
- 融合机身点（剔除地面 z≤3 mm 后）`26,695` 点。
- Accuracy（FK）：median `0.921 mm`、p95 `2.903 mm`、≤5 mm `99.60%`。
- Visible completeness：median `2.718 mm`、p95 `5.588 mm`、≤5 mm `92.15%`。
- Chamfer：`4.330 mm`；F-score@5 mm：`0.9573`；可见覆盖 `37.50%`。
- 融合 PLY：`fused_fk_full.ply` / `fused_fk_aircraft.ply` / `fused_gt_*`；结果 USD：`S3_scan_result.usd`（约 5.6 MB）。

## 7. 未完成 / 不满足项

- **GUI 按钮的人工点击未逐项验收**：自动开窗/自动扫描已实测，控制行为用 headless 冒烟覆盖（28/28）；Start/Pause/Resume/Stop/Reset 的按钮回调已存在，但尚未由人工逐项点击确认。
- 只做了 left/top/right 三个中心视角，尚未扩展前/中/后三个纵向区域；右视角 RGB 左缘仍可见机械臂，靠 bbox/地面过滤减轻，未做机械臂语义分割。
- 无碰撞规划/连续轨迹规划；底座切换是工位重定位，不是移动底盘。
- `S3_scan_result.usd` 已生成，但尚未做“GUI 重新打开并截图”的最终验收。
- `FINALIZING` 的融合在单帧内同步执行（约 1–2 s 卡顿）；进程退出码以 JSON 的 `exit_code` 为准（Isaac fastShutdown 使进程退出 0）。

## 8. 复现文件

- `scripts/build_aircraft_s3_usd.py`、`scripts/build_aircraft_s3_gt.py`
- `assets/aircraft_fuselage_s3.usd`、`assets/aircraft_fuselage_s3_gt.obj`
- `visualization/usd_pointcloud_visualizer.py`
- `rgbd_recon/scan/state.py`、`scripts/run_s3_scan_gui.py`
- `scripts/run_s3_robot_scan.py`
- `configs/s3_robot_scan.toml`
- `tests/test_s3_assets.py`；全量测试 `68/68 OK`（`runs/unit_tests_after_s3.log`）
- `runs/m2a2_canonical_20261113_171300/`

## 9. 结论

S=3 资产、S=3 GT、UR10e 三视角 FK 扫描、Isaac USD Points 授权、headless USD 导出、S3 GT 评价，以及 GUI 自动开窗/自动扫描控制器已完成。剩余风险集中在：人工按钮点击尚未逐项验收、前/中/后纵向扩展、机械臂语义剔除、无碰撞规划，以及结果 USD 的重新打开截图验收。
