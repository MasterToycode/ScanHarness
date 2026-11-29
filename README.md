# Isaac Sim RGB-D 重建与自主扫描

## 当前阅读入口（2026-11-25）

- **写论文与查看真实 API 实验**：[资料索引](docs/PROJECT_INDEX.md)。最新 M5 与 coarse-to-fine 的真实 API 报告、CSV 和 trace 保留在根目录。
- **查找运行数据、管理后续实验**：[运行目录说明](runs/README.md)、[API 工件索引](runs/API_ARTIFACT_INDEX.csv)、[资料保留规则](docs/PROJECT_DATA_GUIDE.md)。正式实验路径不迁移，核心代码和配置不改。
- **早期里程碑与方法报告**：统一放到 `reports/`，路径对照见[报告目录](reports/ROOT_FILE_INDEX.md)。它们是论文证据，不是垃圾，未删除。
- **运行与环境约束**：[CLAUDE.md](CLAUDE.md)；演示仍可双击 `demo_m2b4_scan.cmd`。
- 根目录仅移除已被正式报告替代的旧 M3 审计/实施流水和 `ucode.elf` 崩溃产物；删除前完整备份到 `D:\isaac\_archive\embodied_ai_root_20261125`。

下方是早期 M1/M2 使用说明与历史实验口径，不代表最新 M5 能力；历史文中的根目录报告名可按 `reports/ROOT_FILE_INDEX.md` 查找。

## M1-A / M1-B0 / M1-B1 历史说明

M1-A：固定物体 + 固定 RGB-D 相机，采集一帧 RGB/Depth，使用自行实现的 NumPy 反投影生成相机系与世界系彩色点云，导出 binary PLY，并用 Open3D 独立进程查看。

组会汇报页：`group_meeting.html`（本机双击即可，含演示口径与数据边界）。

项目入口索引：[docs/PROJECT_INDEX.md](docs/PROJECT_INDEX.md)；早期清理记录已移至项目外备份，详见该索引。

- 相机：`RtxCamera` + `CameraSensor`（Isaac Sim 6.2 推荐 API）
- 分辨率：320×240；深度：`distance_to_image_plane`，float32，米
- 物体：0.6 m 立方体，中心 `(0, 0, 0.3) m`
- 相机：eye `(1.4, -1.4, 1.2) m`，look-at `(0, 0, 0.3) m`
- 基线结果：49840 个有效点；GT 主体中位误差 `2.26e-7 m`，官方点云交叉中位 `5.14e-7 m`

## 一键演示：M2-B4 稳定扫描 + Open3D 实时点云

双击根目录的 **`demo_m2b4_scan.cmd`**：

```text
1 = Live scan（Isaac + Open3D 实时）
2 = 只打开已有 PLY（不跑 Isaac）
```

选 1 后直接运行 **LocalGreedy 6 步**，固定使用 M2-B4 的航向对齐、倾角 abort、有界恢复与质量闸。脚本自动打开两个窗口：

- **Isaac Sim**：物理底盘、机械臂、底盘真实运动、相机视角；
- **Open3D Live Cloud**：每完成一次采集就刷新累计目标点云。`1/2/3` 切换 RGB/Depth/Normal，`R` 重置视角，`Q`/`Esc` 退出。

Live scan 用 `--fast-motion` 演示速度（0.8 m/s、放宽到位容差）；数据协议不变，正式实验不加该开关。

结果固定保存在：

- Episode：`runs\m2b4_episodes\m2b4_demo_*`
- 实时点云流：`runs\m2b4_live_cloud\latest_cloud.npz`
- 每步底盘轨迹：`runs\m2b4_demo_traces\<时间戳>\base_*.csv`
- 每步 RGB/Depth/语义/点云：`runs\m2b4_episodes\m2b4_demo_*\views\<step>\`
- 最终点云：`views\<step>\pointcloud_world_fk.ply`

命令行等价（不想双击时）：

```powershell
.\demo_m2b4_scan.cmd
```

`demo_m2b4_scan.cmd` 只做三件事：设置 EULA、启动 `live_cloud_viewer.py`、启动 `run_m2b3_episode.py --gui --live-cloud-dir --quality-gate --motion-trace-dir`。没有外部网络，不接 VLM API。

旧的 `demo_m2b3_scan.cmd` 保留作为历史演示入口，不包含 M2-B4 的底盘修复与轨迹记录。

## M2-B3：观测质量与共享视角安全

默认行为与旧版一致；新增能力通过开关启用：

```powershell
# 观测质量闸：5cm 近裁剪比例、有效目标像素、语义 mask 状态
python scripts\run_m2b3_episode.py --policy fixed --max-steps 1 --quality-gate

# 所有策略共用的相机安全校验（净空 / 工作距离 / 底盘）
python scripts\run_m2b3_episode.py --policy local_greedy --max-steps 1 --safety-filter --safety-clearance 0.12

# 两者同时开启
python scripts\run_m2b3_episode.py --policy fixed --max-steps 1 --quality-gate --safety-filter
```

质量报告写入每帧 `quality.json` / `metadata.json`；无效观测不写入目标地图、不增加点云。安全拒绝会返回 `view_safety_rejected:<reason>`，不会执行运动。安全开启时，`MOVE_BASE`/`MOVE_ARM` 目前会被显式拒绝为 `unsupported_action_under_safety_filter`；三种现有策略只发 `MOVE_TO_VIEW`。

当前验证范围是 A0–A3 一步兼容性 smoke、A0–A3 11–12 步尝试（因 `base_move_incomplete` 只到 9 个有效捕获）与 180 项单测；**没有**得到可比 12/24 步覆盖率结论，也没有真实 depth/pose 噪声 provider。详见 `docs/M2B3_EXPERIMENT_REPORT.md`。

文档：`docs/M2B3_INTERFACE_AUDIT.md`、`docs/M2B3_IMPLEMENTATION_REPORT.md`、`docs/M2B3_TEST_REPORT.md`、`docs/M2B3_EXPERIMENT_REPORT.md`。

限制：没有完整机械臂 self-collision / 连续轨迹碰撞证明；没有真实 VLM API；没有 depth/pose noise provider；全量 A0–A3 覆盖消融尚未执行。

## M1-B0：Eclipson Model Z 机身单视角

```powershell
.\scripts\run_m1b0.ps1 --headless --label m1b0
```

- 输入：`sources/airplanes/Fus1..Fus5.stl`（含 `Fus1_intake` 备选）
- 资产/审计/GT：`assets/aircraft_fuselage/{source,processed,blender,isaac}/`
- 装配：Blender 4.5.10 LTS；修订变换见 `assets/aircraft_fuselage/processed/ASSEMBLY_REPORT.md`
- USD：`assets/aircraft_fuselage/isaac/aircraft_fuselage.usd`（Z-up，米制）
- 输出目录：`runs/m1b0_canonical_20261113_133440/`（640×480，12,337 个飞机区域点，11/11 checks）
- 报告：`M1B0_FINAL_REPORT.md`

装配为几何 + 参考图/视频推导的修订候选，不是作者公布的矩阵；`Fus1` 前段下壳体与 `Fus2` 上盖/座舱盖的叠放关系需研究者确认。源 STL 集没有独立透明 `Canopy` 件，座舱开口保留是给定几何的结果。

## M1-B1：固定机身的多视角采集与真实位姿融合

```powershell
.\scripts\run_multiview_scan.ps1 --headless --label m1b1_canonical
.\scripts\fuse_pointclouds.ps1 --sequence runs\m1b1_canonical_20261113_145240
```

- 14 视角：前/中/后 × 4 方位 + 机头/机尾；640×480；配置见 `configs/multiview_scan.toml`
- 每帧独立目录，含 8 件：RGB、Depth.npy、Depth.png、intrinsics、camera_pose、metadata、camera/world PLY
- 融合：真实 `camera_pose` 世界变换 → 拼接 → 1.5 mm voxel → 机身 bbox 裁剪；**无 ICP**
- canonical：`runs/m1b1_canonical_20261113_145240/`；最终 PLY 46,173 点
- GT：可见完整度中位 0.661 mm，Chamfer 0.872 mm，5 mm F-score 0.995；可见 57.7%，遮挡 42.3%（14 个视角均在地平线以上）
- 报告：`M1B1_FINAL_REPORT.md`

### 在 Isaac GUI 里查看融合点云

```powershell
.\scripts\show_cloud_in_isaac.ps1 --cloud runs\m1b1_canonical_20261113_145240\fused\fused_pointcloud.ply
```

- 独立 viewer：只读取 PLY 并写成 `UsdGeom.Points`，不跑重建/融合。
- 默认隐藏原 USD 机身，避免点云被网格遮挡；加 `--show-mesh` 可叠加对照。
- 加 `--headless --screenshot runs\isaac_cloud_view.png` 可离屏截图。
- 示例截图：`runs/isaac_cloud_view.png`（1280×720）、`runs/isaac_cloud_gui.png`（GUI）。

## M2-A：固定底座机械臂 + 末端 RGB-D 三视角

```powershell
.\scripts\run_robot_scan.ps1 --headless --label m2a_canonical
```

- 机器人：Isaac 自带 UR10e `ur10e_physics.usd`，固定底座 `(0.7, 0, 0)`，相机在 `wrist_3_link` 下。
- 三视角：left/top/right，由飞机世界 bbox 计算；全部通过 IK、关节限位和实际关节运动。
- 相机位姿：**实际关节角 + 纯 NumPy URDF FK**；Isaac Camera Prim 只做 GT 验证。
- 每视角 12 类工件：RGB、Depth.npy、Depth.png、intrinsics、joint_states、commanded、fk/gt pose、pose error、camera/world FK PLY、metadata；另保存 GT 世界点云用于对照。
- FK/GT 平移误差 max 0.0181 mm，旋转 max 0.00173°；20/20 checks 通过（每视角 6 项 + 2 项融合）。
- 融合：FK 与 GT 各一套；1.5 mm voxel，无机身外点 ICP。
- canonical：`runs/m2a_canonical_20261113_161629/`（11,104 FK 机身点；5 mm F-score 0.978）
- 报告：`M2A_FINAL_REPORT.md`

### 看机械臂真实移动

```powershell
.\scripts\run_robot_scan.ps1 --gui --steps 600 --view-hold-seconds 3 --hold-seconds 20 --skip-eval
```

- 默认 `--headless` 不显示界面；加 `--gui` 才打开窗口。
- `--steps 600` 把每个视角的关节目标插值成 600 步，肉眼能看到机械臂转动，而不是瞬移。
- `--view-hold-seconds 3` 每个视角停 3 秒；`--hold-seconds 20` 最后停留 20 秒。
- GUI 使用 `DemoCamera` 同时框住机械臂和飞机；该相机不参与重建。
- `--skip-eval` 跳过约 15 秒的 GT 评价，只看运动时用。

### M2-A.2：S=3 飞机 + Isaac 实时点云

```powershell
# 资产（已生成，可复跑）
python scripts\build_aircraft_s3_usd.py
python scripts\build_aircraft_s3_gt.py

# headless 三视角 + S3 GT 评价 + USD 导出
python scripts\run_s3_robot_scan.py --headless --label m2a2_canonical --limit-views 3 --steps 900

# GUI 实时扫描（Start/Pause/Resume/Stop/Reset）
python scripts\run_s3_scan_gui.py --gui
```

- S=3 资产：`assets/aircraft_fuselage_s3.usd`，原始资产未改；尺寸 `1.718304 × 0.269928 × 0.265374 m`，底部 `z=0`。
- 点云：`/World/Visualization/{LocalPointCloud,FusedPointCloud}`，单个 `UsdGeom.Points`，不逐点建 Prim。
- GUI 双视口：启动后控制面板固定在主窗口 **左下**，**Live Point Cloud** 固定停靠在 **右侧**；主视口保留机械臂工作单元。采集前临时显示飞机网格，点云更新后自动隐藏网格，扫描过程中第二视口实时看到点云增长。面板 `Mesh` 按钮可手动切回网格。截图 `runs/m2a2_docked_layout.png`。
- GUI canonical：`runs/m2a2_gui_20261113_173213/`，21/21 checks，`S3_scan_result_gui.usd`。
- headless canonical：`runs/m2a2_canonical_20261113_171300/`，accuracy 中位 `0.921 mm`，5 mm F-score `0.957`。
- 已知限制：S=3 左右两侧需要底座工位重定位；无碰撞规划；右视角左缘可见机械臂；人工 GUI 按钮逐项点击尚未验收。
- 报告：`reports/M2A2_FINAL_REPORT.md`

### 环境

```text
Windows 11
Isaac Sim 6.2.0
Python 3.12.10  ->  D:\isaac\sim62\Scripts\python.exe
NumPy 2.3.1, SciPy 1.17.0, Pillow 12.3.0, Open3D 0.20.0
GPU RTX 5070 Ti 16 GB；系统内存 16 GB
```

Isaac 需要 EULA 变量；`scripts/run_m1a.ps1` 已自动设置：

```powershell
$env:OMNI_KIT_ACCEPT_EULA = "YES"
```

依赖变更：本轮只新增 `open3d==0.20.0`。Open3D 安装时曾把 `psutil` 升到 7.2.2，与 `isaacsim-kernel 6.2.0.0` 要求的 `psutil==5.9.8` 冲突，已回退并验证；`pytest` 未安装，单测使用标准库 `unittest`。没有升级 NumPy、SciPy、Torch 或 Isaac Sim。

Open3D 只用于查看，不在 Isaac Kit 进程内启动。

## M2-B：物理移动底盘 + 在线贪心 NBV

- `scripts/run_m2b_scan.py`：物理轮驱 Carter + UR10e + wrist RGB-D；每轮从
  当前 VoxelMap 重新生成候选、重算 IG、A*、IK/净空，选当前最高分；不是预生成
  视角册子。
- `scripts/live_cloud_viewer.py`：Open3D 独立实时彩色点云窗口（RGB/Depth/Normal）。
- 结果：`runs/m2b_final_20261113_192001`；GT 评价
  `m2b_gt_evaluation.json`；报告 `M2B_FINAL_REPORT.md`、架构
  `docs/M2B_ARCHITECTURE.md`、迁移审计
  `docs/MANISKILL_TO_ISAAC_MIGRATION.md`。
- 基线：`runs/m2b_fixed12_20261113_193156`（9 帧固定视角，与贪心前 9 帧等预算）；
  等预算 GT 可见覆盖 16.22% vs 26.55%，详见报告第 6 节。
- `publish_live_cloud.py` 的 `latest_plan.npz` 叠加候选底盘、选中、A* 路径和当前底盘；
  截图 `runs/m2b_gui_plan.png`。

```powershell
$env:OMNI_KIT_ACCEPT_EULA='YES'
D:\isaac\sim62\Scripts\python.exe scripts\run_m2b_scan.py --headless --max-iterations 12 --map-res 0.02 --label m2b_repro
D:\isaac\sim62\Scripts\python.exe scripts\evaluate_m2b.py runs\m2b_repro_<timestamp>
```

## 组会演示（最短路径）

双击根目录的两个 `.cmd` 即可，不需要手敲 Python 路径或改工作目录：

| 文件 | 用途 |
|---|---|
| `demo_live_cloud.cmd` | 只演示 Open3D 实时点云：自动开查看器 + 循环发 RGB/Depth/Normal 三帧 |
| `demo_m2b1_gui.cmd` | 演示 M2-B.1：Open3D 实时点云 + Isaac GUI 里机器人/支撑架/飞机，跑 5 次决策 |
| `demo_m2b4_scan.cmd` | M2-B4 稳定底盘 + 质量闸的 6 步实时扫描；Open3D + Isaac 双窗口 |

演示时看两个窗口：

- **Isaac Sim**：机械臂、移动底盘、两个支撑架、飞机。
- **Open3D**：实时刷新的飞机点云；按 `1/2/3` 切 RGB/Depth/Normal，`R` 重置视角，`Q` 退出。

`demo_live_cloud.cmd` 的源点云是 M1-B1 的融合飞机点云（46,173 点），只用于验证查看器；`demo_m2b1_gui.cmd` 才是 M2-B.1 的实时采集。

## M2-B.1：架空工作单元 + Target/Environment 地图 + 低角度 NBV

- 支撑架：`assets/m2b1/m2b1_workcell.usd`（H=0.45 m）；飞机/GT 原资产未改。
- Target/Environment 双地图：`m2b/mapping/target_env.py`；支架/地面只进 env，不进飞机点云。
- 低角度候选：`m2b/nbv/view_pool.py`（side_low/under_low/level/high）；每轮 `plan_next_view()` 重算 IG/A*/IK/净空。
- 有支架 canonical：`runs/m2b1_canonical_20261113_231016`；无支架 A/B：
  `runs/m2b1_nosupport_20261113_231736`；汇总 `runs/m2b1_ab_comparison.json`。
- 报告：`reports/M2B1_FINAL_REPORT.md`；审计/支撑设计
  `docs/M2B1_WORKCELL_AUDIT.md`、`docs/M2B1_SUPPORT_DESIGN.md`。

```powershell
$env:OMNI_KIT_ACCEPT_EULA='YES'
D:\isaac\sim62\Scripts\python.exe scripts\run_m2b1_scan.py --headless --max-iterations 12 --label m2b1_canonical
D:\isaac\sim62\Scripts\python.exe scripts\evaluate_m2b1.py runs\m2b1_canonical_<timestamp> --lift-h 0.45
# 无支架 A/B
D:\isaac\sim62\Scripts\python.exe scripts\run_m2b1_scan.py --headless --max-iterations 12 --no-supports --label m2b1_nosupport
D:\isaac\sim62\Scripts\python.exe scripts\evaluate_m2b1.py runs\m2b1_nosupport_<timestamp> --lift-h 0.0
```

## 运行

```powershell
cd D:\isaac\embodied_ai
.\scripts\run_m1a.ps1 --headless --label m1a_canonical
```

默认 headless；需要 Isaac GUI 时加 `--gui`。单帧跑完脚本会关闭窗口；要停下来观察场景，加 `--hold-seconds`：

```powershell
.\scripts\run_m1a.ps1 --gui --hold-seconds 30 --label m1a_gui
```

`--hold-seconds` 只在 `--gui` 下生效；窗口关闭后进程退出。

分辨率与运行目录：

```powershell
.\scripts\run_m1a.ps1 --headless --width 640 --height 480 --runs-root runs --label m1a_640
```

成功时 exit 0 并打印 `ALL CHECKS PASSED: True`；任一检查失败 exit 2。每次运行生成独立目录：

```text
runs/<label>_<timestamp>/
├─ RGB.png
├─ Depth.npy              # float32 米，度量深度
├─ Depth.png              # 8-bit 可视化
├─ intrinsics.json
├─ camera_pose.json
├─ pointcloud_camera.ply
├─ pointcloud_world.ply
├─ metadata.json
└─ run.log
```

## 测试

```powershell
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -v
```

56 个 unittest，全部不依赖 Isaac Sim。覆盖坐标变换、恒定深度反投影、投影往返、无效深度过滤、颜色一致性、PLY 二进制布局、run bundle、GT 盒面/mesh 评价、多视角 viewpoints、融合与可见性评价。

## 查看点云

```powershell
& D:\isaac\sim62\Scripts\python.exe scripts\view_cloud.py `
  runs\m1a_canonical_20261113_005652\pointcloud_world.ply
```

按 RGB-D 相机视角截图，不弹窗：

```powershell
& D:\isaac\sim62\Scripts\python.exe scripts\view_cloud.py `
  runs\m1a_canonical_20261113_005652\pointcloud_world.ply `
  --camera-view --dark --point-size 3 --no-show `
  --screenshot runs\m1a_canonical_20261113_005652\view.png
```

裁剪到物体附近：`--crop-half 0.45`；只保留距立方体表面 1 mm 内的点：`--box-center 0 0 0.3 --box-extent 0.6 0.6 0.6 --box-tol 0.001`。

## 目录

```text
rgbd_recon/          纯 NumPy 几何层 + Isaac 适配层
  types.py           CameraIntrinsics / RGBDFrame / PointCloud
  transforms.py      Transform、四元数、look_at、USD↔optical
  geometry.py        有效深度、反投影、世界变换、颜色
  evaluation.py      GT 盒面距离与官方点云比较（只在评价段调用）
  io.py              JSON/PNG/NPY/二进制 PLY/run bundle
  visualize.py       Open3D 延迟导入、截图、交互
  sim/               场景、相机、采集
  multiview/         viewpoints / controller / sequence / fusion / evaluation
  robot/             URDF FK / IK / mount / Articulation / 三视角规划
scripts/             run_m1a.py / run_m1b0.py / run_multiview_scan.py / fuse_pointclouds.py / run_robot_scan.py / view_cloud.py / audit_aircraft_stl.py / build_aircraft_*.py / convert_aircraft_usd.py
configs/multiview_scan.toml  M1-B1 视角、融合、GT 评价配置
assets/aircraft_fuselage/  M1-B0 原始 STL、审计、Blender、GT、USD
tests/               188 个无 Isaac 单测（M1 + M2 + M2-B/M2-B.1/M2-B.3/M2-B.4）
runs/                每次运行的独立产物
probes/              相机 API 探针与目标工厂冒烟证据
```

## 文档

- [ARCHITECTURE.md](ARCHITECTURE.md)：坐标系、数据接口、相机 API 陷阱、运行流程、后续阶段接口
- [M1A_TEST_REPORT.md](reports/M1A_TEST_REPORT.md)：M1-A 的 GT 验证、单元测试、10 项集成验收、时间与资源、已知问题
- [M1B0_FINAL_REPORT.md](reports/M1B0_FINAL_REPORT.md)：M1-B0 的资产审计、装配推导、USD、单视角 GT 评价与已知问题
- [M1B1_FINAL_REPORT.md](reports/M1B1_FINAL_REPORT.md)：M1-B1 的 14 视角采集、无 ICP 融合、可见/遮挡/全表面 GT 评价与已知问题
- [M2A_FINAL_REPORT.md](reports/M2A_FINAL_REPORT.md)：M2-A 的 UR10e + 末端相机、FK/IK、三视角、FK/GT 位姿误差与两套融合
- [reports/M2B1_FINAL_REPORT.md](reports/M2B1_FINAL_REPORT.md)：M2-B.1 的架空工作单元、支撑架、Target/Environment 双图、低角度 NBV、12 决策、A/B 与已知限制
- [docs/M2B4_FINAL_REPORT.md](docs/M2B4_FINAL_REPORT.md)：M2-B4 的底盘对齐/倾角 abort/有界恢复、终止语义、A0–A3 与限制
- [docs/M2B4_BASE_FIX_REPORT.md](docs/M2B4_BASE_FIX_REPORT.md)：A0 绕圈/侧翻的 trace 证据与修复
- [docs/M2B4_TEST_REPORT.md](docs/M2B4_TEST_REPORT.md)：188 项单测、A0 修复前后、24 步与 A0–A3 结果

## 边界

- M2-B/M2-B.1 已包含物理差速底盘、在线体素地图、低角度 Online Greedy NBV、固定支撑架与 Target/Environment 分离；仍不含 ICP、SLAM、完整机械臂 self-collision/轨迹规划、TSDF、Marching Cubes、Mesh 重建、ROS 2。
- M2-A/M2-B 的 UR10e 几何/物理使用 Isaac 自带测试资产；没有连续碰撞/自碰撞规划；M2-B.1 的支撑架为固定几何，0.2 mm 是间隙不是夹紧。
- 架构为后续阶段保留接口：`RGBDFrame.camera_pose` 为通用 optical→world 变换；融合层消费 world 点云列表，几何层不需要改。多视角采集使用 `MultiViewCameraController` 在每帧前设置并读回相机位姿，不改反投影与内参逻辑；M2 的 FK 位姿直接填入同一 `camera_pose` 字段。


