# CLAUDE.md — embodied_ai（Isaac Sim RGB-D 重建 / 自主扫描）

给 Claude Code / DSH 会话用的项目记忆。**开始任何工作前先读完本文件的「注意事项」一节**，那里列的坑都真实踩过。

## 2026-11-25 文件位置补记

- 最新论文/API 入口：[docs/PROJECT_INDEX.md](docs/PROJECT_INDEX.md)。M5 与 coarse-to-fine 的真实 API 报告和配套 CSV/trace 仍在根目录。
- 下文历史上写为根路径的 M1/M2 正式报告与 M3 方法/实验报告，现原样放在 `reports/`；逐项对照见 [reports/ROOT_FILE_INDEX.md](reports/ROOT_FILE_INDEX.md)。引用裸报告名时先按该表定位，不要误判为证据被删。
- 旧 M3 接口审计、实施流水、兼容性快照已删除原位，完整副本在 `D:\isaac\_archive\embodied_ai_root_20261125\root`；下文引用这些文件是历史记录，不是当前交付要求。
- 下方里程碑/测试数量/“当前瓶颈”均按各段历史日期理解，最新 M5 能力与边界以真实 API 报告为准。

## 项目概览

`D:\isaac\embodied_ai` 是一个以里程碑（M1-A → M2-B4）推进的**仿真内主动三维扫描**项目：在 NVIDIA Isaac Sim 6.2 中搭建"移动底盘 + UR10e 机械臂 + 腕部 RGB-D 相机"的工作单元，对 Eclipson Model Z 机身做 RGB-D 采集、自行实现反投影与世界系融合，并用在线贪心 NBV（Next-Best-View）自主决定下一个拍摄位姿。

已交付的里程碑（从旧到新，全部有报告）：

| 阶段 | 内容 | 关键结果 |
|---|---|---|
| M1-A | 固定相机单帧重建 | 49,840 点；GT 中位误差 2.26e-7 m |
| M1-B0 | 外部机身 STL 装配 + USD + 单视角 | 12,337 机身处点，11/11 checks |
| M1-B1 | 14 视角采集 + 真实位姿融合（无 ICP） | 46,173 点；5 mm F-score 0.995 |
| M2-A | 固定底座 UR10e + 腕部相机三视角 | FK/GT 平移误差 0.0181 mm；F-score 0.978 |
| M2-A.2 | S=3 小飞机 + Isaac 实时点云双视口 GUI | accuracy 0.921 mm；F-score 0.957 |
| M2-B | 物理差速底盘 + 在线体素地图 + 贪心 NBV | 等预算 GT 覆盖 26.55% vs 固定基线 16.22% |
| M2-B.1 | 架空工作单元 + Target/Env 双图 + 低角度候选 | 底部覆盖 46.4%，支撑造成 2.6 pp 遮挡 |
| M2-B.2/3 | 审计 + VLM-ready 平台层（Observation/Action/Policy 解耦）+ 质量闸 + 安全 filter | 180→188 单测 |
| M2-B4 | 底盘执行可靠性 + 终止语义重建 | 12/12 与 24/24 全部成功；GT visible 32.78% / 37.38% |

**当前瓶颈（下一步方向）**：目标 GT visible 50% / 底部 60%，实测最好 32.78% / 22.29%。结论是"加预算追覆盖率无效"，优先做**真实故障注入**与**候选/可达性联合设计**。策略目前只优化局部覆盖、不知道重建质量；相机位置误差与深度噪声尚未建模——这两项补齐后才会考虑 VLM/VLA 选区（见 `research/welding-vlm-planning/discussion.html`）。

## 技术栈

- Windows 11；Isaac Sim **6.2.0**；Python **3.12.10** at `D:\isaac\sim62\Scripts\python.exe`
- NumPy 2.3.1、SciPy 1.17.0（IK 用 `scipy.optimize.least_squares`）、Pillow 12.3.0、Open3D 0.20.0（**只做查看，不在 Kit 进程里启动**）
- 单测用标准库 `unittest`（**没有 pytest**）
- Blender 4.5.10 LTS 仅用于机身离线装配（`assets/aircraft_fuselage/blender/`）
- 硬件：RTX 5070 Ti 16 GB / sm_120，系统内存 16 GB —— **不要并行跑多个 Isaac 实例或大点云批处理**
- 无外网、无 VLM API；`MockVLMPolicy` 是确定性状态机，**不是**语言模型

## 目录结构

```text
rgbd_recon/            # M1 几何/相机/IO/评价，纯 NumPy，不 import isaacsim
  types.py             # CameraIntrinsics / RGBDFrame / PointCloud
  transforms.py        # Transform、四元数 wxyz、look_at、usd_from_optical()
  geometry.py          # 有效深度过滤、反投影、世界变换、颜色
  evaluation.py        # GT 盒面/网格距离、可见性（只在评价段调用）
  io.py                # JSON/PNG/NPY/binary PLY/run bundle（write-once）
  visualize.py         # Open3D 延迟导入
  sim/                 # scene.py / camera.py / capture.py（Isaac 适配层）
  multiview/           # viewpoints / controller / sequence / fusion / evaluation
  robot/               # urdf_chain(FK) / ik / camera_mount / loader / scan_plan
  scan/state.py        # 旧式扫描状态（M2-B 早期）
m2b/                   # M2-B 起的移动扫描栈
  mobile/              # base.py(差速轮驱) / robot.py(底盘+臂+腕相机) / kinematics / trace
  mapping/             # voxel_map.py(三态体素图) / target_env.py(Target-Env 双图)
  nbv/                 # candidates / view_pool(低角度候选池) / scoring(IG) / target_nbv / feasibility(IK+净空) / greedy
  motion/astar.py      # 2D 8 邻域 A*，障碍膨胀
  platform/            # ★ M2-B.3 平台层：策略与仿真解耦的唯一正确改动点
    action.py          # RobotAction / ActionResult / ActionType
    observation.py     # ObservationBundle / SensorFrame / RobotState / CameraPoseTriplet
    policy.py          # ScanPolicy Protocol / PolicyDecision
    policies/          # fixed_view / local_greedy / mock_vlm
    runner.py          # run_scan_episode()：唯一 episode 主循环
    isaac_sim.py       # IsaacScanSimulator（1420 行，Isaac 后端）
    quality.py         # 观测质量闸；safety.py 相机净空/工作距离 filter
    camera_pipeline.py # RawCapture → SensorFrame
    episode.py         # EpisodeRecorder / EpisodeReplay
    target_mask.py / pose_provider.py / observation_adapter.py(VLM 适配)
  state.py             # ObservationRecord / DecisionRecord / ScanState
agent_harness/         # ★ M3-1 Agent 接口层（可选，默认关闭；不 import isaacsim/m2b 实体）
  contracts.py         # 冻结契约：枚举 + dataclass + 3 个 Protocol
  config.py            # YAML 开关（enabled 默认 False）+ memory_root 相对路径校验
  plugins.py           # 模块工厂：关闭时返回 None（这是"关插件零侵入"的唯一机制）
  harness.py           # AgentHarness：一帧的编排（记忆→信念→状态→trace→快照）
  adapters.py          # InstrumentedSimulator：包住 simulator 的零侵入装饰器
  belief.py            # 体素级观测史 + 区域状态 + 快照（只读 target_env.target）
  regions.py           # 区域网格：fuselage 6×8=48 / generic ≤8^3
  memory.py            # L1 观测 / L2 全局地图 / L3 agent state 三层落盘 + resume
  state.py            # 计数器、位姿引用、终止码映射、checkpoint
  trace.py             # append-only JSONL trace，崩溃续号（尾部 64 KiB 扫描）
  tools.py             # 7 读 + 3 写建议工具，统一 {ok,data,error}
  viewpoint.py         # 全局视角契约 + 既有 local 候选池包装 + xyzw↔wxyz 转换点
  completion.py        # 保守完成控制器（只建议、不终止）
  vlm_contracts.py     # ★ M3-2 冻结 ScanContext / ScanDecision + 控制字段禁令 + 校验器
  motion_backend.py    # ★ M3-2 CameraPoseGoal/Plan/ExecutionResult + LegacyMotionBackend 适配
  candidates.py        # ★ M3-2 Batch2 GlobalCandidateProvider：证据→位姿种子→增益→真可行性
  motion_wiring.py     # ★ M3-2 Batch2 IsaacPosePlanner + IsaacMotionBackend（诚实执行判定）
  executor.py          # ★ M3-2 Batch2 DecisionExecutor：版本校验/可行才执行/备选重试/停止门
  scan_loop.py         # ★ M3-2 Batch2 AgentScanLoop：真实闭环 + ScanContext 组装 + 每轮落盘
  policies.py          # ★ M3-2 Batch2 MockGlobalAgent + LegacyGreedyPolicy（同契约）
  stop_guard.py        # ★ M3-2 Batch2 独立 StopGuard（6 状态，拒绝以 estimated_coverage 宣告完成）
  evidence/            # ★ M3-2 重建证据层（只读、无 GT、不建第二套点云；默认关闭）
    contracts.py       #   版本/枚举/MetricValue 硬校验/快照 dataclass/PROVENANCE 表
    patches.py         #   世界对齐 SurfacePatchIndex（patch id 跨 map_version 稳定）
    completeness.py    #   支持度/方向覆盖/采样充分/边界比例/completeness_score
    reliability.py     #   跨视角残差/point-to-plane/入射角/距离/平面稳定性（必须用融合前地图）
    exploration.py     #   surface+free-unknown frontier/26 方向直方图/候选收益（复用 score_views）
    sidecar.py         #   每 map_version 一份 JSON（原子写、相对路径、损坏隔离）
    builder.py         #   三族编排 + 精确签名缓存 + 截断/成本/指纹
  world/               # ★ M3-2.2 三层世界模型（目标/环境/机器人分离，默认关闭）
    types.py           #   WorldState + 三层快照 + LayerMeta；schema m3-2.2.world.1
    target_layer.py    #   目标层摘要（patch/frontier 截断，几何随 PatchEvidence 携带）
    env_map.py         #   EnvironmentMapAdapter：版本/快照/npz 导出恢复（UNKNOWN 独立）
    robot_state.py     #   四段变换自检 + 速度/协方差不可用诚实标记
    world_state.py     #   WorldModel.update_from_observation：四版本推进
    snapshot.py        #   ScanStateSnapshot + SnapshotBuilder（九段/index/截断/附件旁路）
    attachments.py     #   7 类 PNG 渲染（相对路径 + 版本戳，无 GT）
    session.py         #   ScanSession：world/snapshot/decision/execution/candidates/metrics/env
  decisions.py         # ★ M3-2.2 ScanDecisionV2 五动作 + DecisionValidator 十项检查
  viewpoint_manager.py # ★ M3-2.2 GlobalViewpointManager（13 字段候选 + expand 扩池）
  policies_v2.py       # ★ M3-2.2 MockVLMPolicy / MockAgentBridgePolicy / GreedySnapshotPolicy
  scan_context_bridge.py # ★ M3-2.2 v2 Snapshot <-> M3-1 ScanContext/legacy 决策转换
  scan_loop_v2.py      # ★ M3-2.2 14 步在线闭环（evidence→snapshot→policy→validator→exec→fuse→session）
  recording/           # ★ M4-2.2A 实验持久化（默认关闭；不改冻结区）
    ids.py             #   服务端 ID：episode/snapshot/decision/attempt/observation/frame/execution
    atomic.py          #   原子写 + sha256 + 越界检查 + 残留 .tmp-partial 检测
    schema.py          #   每步目录/文件名/schema 版本常量
    map_store.py       #   EpisodeMapStore：checkpoint + delta、内容哈希、按需恢复
    step_recorder.py   #   StepRecorder：A 传感器/B 机器人/C 重建/D 环境/E 决策/F 运动
    integrity.py       #   SessionIntegrityValidator：15+4 项内容级检查，COMPLETE/INCOMPLETE/CORRUPTED
  vlm_tools.py         # ★ M4-1 只读会话工具注册表（快照→5 个只读查询，供 DeepSeek function calling）
  quality/             # ★ M4-2.2B 观测质量（默认关闭；不改融合核心）
    contracts.py       #   9 契约 + QualityConfig；不可用量 None+unavailable，不填 0
    sensor.py          #   分项计数 nan/inf/zero/near/far + target 归一化比率 + 深度分位
    geometric.py       #   KD-tree 密度/间距 + PCA 法向 + |n·v| 入射角 + 平面残差/曲率/离群
    crossview.py       #   历史 SURFACE 最近邻 p2p/point-to-plane + 法向夹角 + 独立视角
    reliability.py     #   逐 patch 稀疏累积 + EWMA + 5 态（UNKNOWN/PROVISIONAL/SUPPORTED/INCONSISTENT/STALE）
    predicted.py       #   候选预测：可见已知面积上界/工作距离/入射/像素密度代理/未知占比
    pipeline.py        #   sensor→geometric→cross-view→逐 patch 统计→ObservationQualityReport
  multires/            # ★ M4-2.2C 多分辨率地图（默认关闭；并列表示层，不替换 VoxelMap）
    contracts.py       #   MULTIRES_SCHEMA_VERSION + CoarseRegion/RegionAllocation/MultiResSummary
    grid.py            #   WorldGrid：lo/res/dims/flat=ix*dny+iy*dz+iz，与 VoxelMap 同约定
    map.py             #   MultiResolutionMap：coarse 0.08 + fine 0.02、双 pass 集成、查询/序列化/npz
    adaptive.py        #   分配评分（复杂度 0.5 + 边界 0.3 + 近 UNKNOWN 0.2）；reliability 权重 0
    online.py          #   OnlineMultiresMirror：被动 C1 mirror（每帧双分辨率集成，不参与决策）
scripts/               # 全部入口脚本（run_*.py / evaluate_*.py / live_cloud_viewer.py / publish_live_cloud.py）
configs/               # multiview_scan.toml / s3_robot_scan.toml / m3_agent.yaml
assets/                # 机身 STL→OBJ/USD、S3 资产、m2b1 工作单元与支撑架、Carter 底盘
tests/                 # 1370 个 unittest，全部不依赖 Isaac
runs/                  # 每次运行独立产物（大量 .ply/.npz/.png，勿随手指读）
docs/ reports/         # 架构审计、设计、最终报告
presentation/ research/# 组会页面与 VLM 规划调研（HTML + 截图）
probes/                # API 探针与冒烟证据（保留，别删）
sources/airplanes/     # Fus1..Fus5.stl 原始件（含 Fus1_intake 备选，不进 GT）
```

`group_meeting.html` = 组会汇报页（根目录双击）；`docs/PROJECT_INDEX.md` = 入口索引。

## 常用命令

所有 Isaac 运行前都需要 EULA 变量（`.ps1`/`.cmd` 已自带，手敲 Python 时要手动设）：

```powershell
$env:OMNI_KIT_ACCEPT_EULA='YES'
```

**一键演示（最常用，双击即可）**

```powershell
.\demo_m2b4_scan.cmd          # M2-B4 6 步实时扫描：Isaac GUI + Open3D 实时点云双窗口
.\demo_m2b3_scan.cmd          # 历史演示入口（无 M2-B4 底盘修复）
.\demo_m2b1_gui.cmd           # M2-B.1 工作单元 + 5 次决策
.\demo_live_cloud.cmd         # 只验证 Open3D 查看器（循环发三帧）
```

`.cmd` 文件是 **GBK 编码**，用 UTF-8 工具读会乱码——要看内容用 `Get-Content`（PowerShell 自动按 ANSI）或直接看 README。

**M2-B4 / 平台层 episode（当前主入口）**

```powershell
D:\isaac\sim62\Scripts\python.exe scripts\run_m2b3_episode.py --policy local_greedy --max-steps 12 --label m2b4_12 --quality-gate --safety-filter --motion-trace-dir runs\m2b4_traces
```

- `--policy`：`fixed` / `local_greedy` / `mock_vlm`（换策略只需换这一个参数，`run_scan_episode()` 不变）
- `--headless` 是**默认**，`--gui` 才开窗；`--hold-seconds` 仅 GUI 生效
- `--quality-gate`（`--max-near-clip-ratio 0.30`、`--min-valid-target-points 1000`）、`--safety-filter`（`--safety-clearance 0.12`）
- `--fast-motion` 只改运动时序，**不改变策略**，正式实验禁用
- `--no-views` 不写 views 工件；`--live-cloud-dir` 发布 `latest_cloud.npz` 给 Open3D

**早期里程碑复现**

```powershell
.\scripts\run_m1a.ps1 --headless --label m1a_canonical
.\scripts\run_m1b0.ps1 --headless --label m1b0
.\scripts\run_multiview_scan.ps1 --headless --label m1b1_canonical
.\scripts\fuse_pointclouds.ps1 --sequence runs\m1b1_canonical_20261113_145240
.\scripts\run_robot_scan.ps1 --headless --label m2a_canonical
python scripts\run_s3_scan_gui.py --gui                     # M2-A.2 GUI 双视口
python scripts\run_m2b1_scan.py --headless --max-iterations 12 --label m2b1_canonical
python scripts\evaluate_m2b1.py runs\m2b1_canonical_<ts> --lift-h 0.45
```

**测试（改任何非 Isaac 模块后必跑）**

```powershell
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -v
```

1370 个单测（188 基线 + 66 M3-1 + 85 M3-2 批次1 + 111 M3-2 Batch2 + 52 Batch2.1 + 184 M3-2.2 + 7 M4-1 + 115 M4-2.2A + 18 M4-2 + 8 M4-2.1 + 120 M4-2.2B + 55 M4-2.2C + 95 M4-3.2 Batch2A + 22 M4-3.2 R1-R4 motion safety + 12 R5.1 arm transit + 14 R2.1 + 11 R2.1 contract arm window + 11 Stage B session persistence + 9 Stage C yaw diagnostic + 10 R5.2 retract ramp + 9 Stage C.1 diag finalize + 61 Stage D1 data association），约 150 秒完成，不启动 Isaac。M2-B4 相关：`test_m2b4_termination.py`、`test_m2b4_recovery.py`；M3-1 相关：`test_agent_harness_{belief,memory,tools,integration}.py`；M3-2 批次1：`test_m3_2_{completeness,reliability,exploration,integration}.py`；Batch2：`test_m3_2_batch2_{candidates,executor,motion,policies,stop_guard}.py`；Batch2.1：`test_m3_2_batch2_1_{evaluation,pool_share,visualization,suppression,candidates_vertical}.py`；M4-2.1：`test_m4_2_1_candidate_quality.py`；M4-2.2B：`test_m4_2_2b_{sensor,geometric,crossview,reliability,predicted,pipeline,integration}.py`；M4-2.2C：`test_m4_2_2c_{multires,resolution}.py`；M4-3.2 Batch 0.1：`test_m4_3_2_b01_{loop,vlm_input,versions,integration}.py`（+59）；M4-3.2 Batch 2A：`test_m4_3_2_b2a_{map_content,evidence_version,pool,snapshot_identity,stale,state_fingerprint,env_store,step_versions,runtime,loop_integration}.py`（+95）；M4-3.2 R5.1：`test_m4_3_2_r5_1_arm_transit.py`（+12）；M4-3.2 R2.1：`test_m4_3_2_r2_1_arm_window.py`（+14）、`test_m4_3_2_r2_1_contract.py`（+11 契约审计）、`test_m4_3_2_stageB_session.py`（+11 会话持久化）、`test_m4_3_2_r5_2_retract.py`（+10 retract 平滑）、`test_m4_3_2_stage_c1_diag_finalize.py`（+9 诊断收尾）；Stage D1：`test_m4_3_2_d1_{region_candidate,feasibility_gate,experience_ledger,loop_integration}.py`（+61 数据关联）。

**M3-1 Agent Harness（可选层）**

```powershell
# 带 harness 跑（默认读 configs/m3_agent.yaml，产物在 agent_memory/ 与 runs/m3_agent/）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_agent_episode.py --policy fixed --max-steps 6 --label m3_demo
# 关掉 harness = 完全等价 M2-B4 路径（不加任何 agent_memory 文件）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_agent_episode.py --policy fixed --max-steps 2 --harness off --label m3_regression
```

测试若需把 memory 指到临时目录，设环境变量 `AGENT_HARNESS_MEMORY_ROOT`（生产不要设）。

**M3-2 重建证据层（默认关闭，只读旁路）**

```powershell
# 9 项离线实验（真实 episode 重放 + 合成几何 + 离线 GT 关联；约 22 s，产物 runs/m3_2_evidence/full_run3/）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_evidence_experiment.py --episode runs\m2b4_episodes\m2b4_demo_20261116_001803 --label full_run3 --gt assets\aircraft_fuselage_s3_gt.obj --gt-lift 0.45

# 开证据跑 Isaac（先复制 configs/m3_agent.yaml，把 reconstruction_evidence 的 enabled/persist_sidecar 改 true）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_agent_episode.py --policy fixed --max-steps 1 --label m3_2_smoke --harness-config <你的副本>.yaml
```

- 证据产物：`agent_memory/episodes/<eid>/evidence/map_v<NNNNNN>/evidence.json` + `index.json`；trace 多出 `EVIDENCE_COMPUTED`（字段在 `event["detail"]`）。
- 关键约束：证据必须在**融合前**地图上算；GT 只在离线实验脚本里；不建第二套点云。
- 理论/口径看 `M3_2_QUALITY_METRICS.md`，接口看 `M3_2_DATA_CONTRACT.md`。

**M3-2 Batch 2 闭环（证据→全局候选→Agent→执行，默认全关）**

```powershell
# Mock 全局 Agent，12 步，落决策 JSON + 融合表面点云；约 8 分钟/12 步
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_batch2_episode.py --policy mock_global_agent --max-steps 12 --label batch2_mock12 --save-map runs\m3_2_batch2\mock12_surface.npz
# 同协议 LegacyGreedy 基线
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_batch2_episode.py --policy legacy_greedy --max-steps 12 --label batch2_legacy12 --save-map runs\m3_2_batch2\legacy12_surface.npz
# 离线 GT 对比（GT 只在这里读），产出 compare_report.json + 两张图
& D:\isaac\sim62\Scripts\python.exe scripts\compare_batch2_policies.py --episode runs\m3_2_batch2\<mock_ep> --episode runs\m3_2_batch2\<legacy_ep> --out runs\m3_2_batch2\compare12
```

- 每轮 `decisions/round_NNN.json`（决策 + ScanContext + 候选池 + Plan/Execution），episode 根 `batch2_loop.json`。
- 12 步实测两策略都能跑满；24 步两策略都在第 13 步后连续运动失败（底盘 3.3–3.5 m 偏差，上游运动链问题），终止码 `STOP_EXECUTION_FAILURE`（明确不是完成）。
- 文档：`docs/M3_2_BATCH2_DESIGN.md`、`docs/M3_2_BATCH2_IMPLEMENTATION.md`、`docs/M3_2_BATCH2_EXPERIMENT_REPORT.md`；Phase 0 审计三份 `docs/M3_2_BATCH2_PHASE0_*.md`。

**M3-2.2 世界模型 / VLM 决策契约（默认全关，只有新入口启用）**

```powershell
# 12 步真实闭环（mock_vlm：读 Snapshot -> ScanDecisionV2 -> Validator -> MotionBackend）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 12 --label m3_2_2_mock12
# 同契约的旧策略桥接（证明 MockGlobalAgent 可被关在 v2 契约里运行）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_agent --max-steps 12 --label m3_2_2_mockagent12
# 7 类附件 PNG（RGB/DEPTH/点云/两张热力图/环境俯视/候选分布），建议小步数
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 3 --label m3_2_2_attach --attachments
```

- Session 目录：`runs/m3_2_2/scan_session/<run>/<episode>/{world_states,snapshots,decisions,execution_results,candidates,metrics,environment_map}`；`session_link_report.json` 校验快照/决策/执行链路完整。
- 配置：`configs/m3_agent.yaml` 的 `world_model / scan_state / decision / session` 四段默认 `enabled:false`；`--config` 可覆盖，`_scratch/m3_2_2_on.yaml` 是全开版。
- StopGuard 现在真的在预算/失败路径被调用（预算耗尽 ≠ 完成）；`--stop-guard-mode shadow|budget|enforce` 可切换。
- 文档：`docs/M3_2_2_INTERFACE_AUDIT.md`、`M3_2_2_WORLD_MODEL_DESIGN.md`、`M3_2_2_VLM_CONTRACT.md`、`M3_2_2_IMPLEMENTATION_REPORT.md`、`M3_2_2_TEST_REPORT.md`、`M3_2_2_PERFORMANCE_REPORT.md`。

**M3-2 Batch 2.1（双向评价 + pool_share 消融，GT 只在离线脚本）**

```powershell
# 四组消融（pool_share 0.0/0.3/0.55/0.8），每组 12 步，约 25 分钟；第二轮加 --suppress-failed-candidates
& D:\isaac\sim62\Scripts\python.exe scripts\run_batch2_1_ablation.py --out-root runs\m3_2_batch2_1_r2 --groups A,B,C,D --max-steps 12 --suppress-failed-candidates --max-consecutive-failures 6
# 离线双向评价（GT 只在这里读）：Recall/Precision/F1@1-2-4cm、Chamfer、距离分位、法向、行为统计
& D:\isaac\sim62\Scripts\python.exe scripts\evaluate_batch2_1_ablation.py --run-root runs\m3_2_batch2_1_r2 --out runs\m3_2_batch2_1_r2\evaluation
# 候选池三视图 + 3D（XY/XZ/YZ，source 分色、三态、选中星、机器人位姿）
& D:\isaac\sim62\Scripts\python.exe scripts\plot_candidates_3views.py --episode runs\m3_2_batch2_1_r2\b21_c_share55_* --out runs\m3_2_batch2_1_r2\figures\C --rounds 1,2,3 --surface-npz runs\m3_2_batch2_1_r2\c_surface.npz
# 换初始朝向（位置变体在该 USD 里会复位失败：depth frame contains no finite values）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_batch2_episode.py --policy mock_global_agent --max-steps 12 --pool-share 0.55 --suppress-failed-candidates --spawn-yaw-deg 90 --label b21_y090
```

- `offline_eval/` 只离线：`evaluate_cloud` 输出 `recall/precision/f1`（τ 键 `"0.01m"` 等）、`chamfer.l1_m/l2_m2`、双向距离分位、密度、PCA 法向（`estimated=True`，夹角用 `|cos|`）。`agent_harness/**` 不 import 它。
- 三指标不可混用：`gt_coverage`（离线，GT 采样点到 SURFACE 体素中心）、`est_coverage`（`n_done/n_surface`，分母是已发现表面，偏高）、`completeness_score`（证据完整性）。
- 候选默认 standoff 只有 0.45/0.60 m：0.75 m 在冻结 M2-B4 驱动栈上 6/8 次 `base_tilt_exceeded`（复现需显式覆盖 `CandidateGenerationConfig`）。
- `suppress_failed_candidates` 默认关闭（Batch 2 行为不变），仅消融开启；`--spawn-x/--spawn-y/--spawn-yaw-deg` 也只在实验里用。
- 文档：`docs/M3_2_BATCH2_1_{DESIGN,IMPLEMENTATION,EXPERIMENT_REPORT}.md`、`docs/M3_2_BATCH2_1_AUDIT.md`。

**M4-1 真实 DeepSeek VLM 决策（读录制 Session，不进 Isaac）**

```powershell
# 单状态：快照 + 4 张附件 -> deepseek-flash -> ScanDecisionV2 -> DecisionValidator
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_1_vlm_probe.py --session-episode runs\m3_2_2\scan_session\run_m3_2_2_attach3b_20261117_233916 --step 2 --label first_call
# 带函数调用（5 个只读工具；模型自己决定查什么）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_1_vlm_tools.py --session-episode runs\m3_2_2\scan_session\run_m3_2_2_attach3b_20261117_233916 --step 2 --label tools_call
# 主实验 12 步会话（无附件，纯文本）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_1_vlm_probe.py --session-episode runs\m3_2_2\scan_session\run_m3_2_2_mock12b_20261117_232020 --step 5 --label step5_text --images none
```

- 密钥：优先 `$env:DEEPSEEK_API_KEY`，缺失时回落到 `~/.dsh/.credentials.yaml`（日志只记 `key_source`，不落密钥）。
- 产物 `runs/m4_1/<label>/`：`request_log.json`（含图片 sha256，无 base64 无密钥）、`response_raw.json`、`response_text.txt`、`response_reasoning.txt`、`decision.json`、`validation.json`、`run_meta.json`。
- `deepseek-flash` 是 reasoning 模型：`max_tokens` 低于 ~4000 时 token 全被 `reasoning_tokens` 吃掉、`content` 为空（`finish_reason=length`），默认给 6000。
- 附件默认只发 4 类（rgb / completeness / reliability / candidate_distribution）并降采样到 768 px；工具 `get_candidate_views` 的 limit 服务端 clamp 到 15。
- 报告：`docs/M4_1_PROBE_REPORT.md`；已知问题：候选 `predicted_total_gain` 被 free-unknown 主导，模型会一直挑 overview 候选。

**M4-2 真实 GUI 在线闭环（DeepSeek 作为策略，会真实移动与真实调用 API）**

```powershell
# GUI 在线冒烟：真实 Isaac GUI + DeepSeek + 每步 viewport 截图
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_live_scan.py --gui --policy deepseek --thinking off --max-steps 3 --label m4_2_gui_smoke
# 思考等级消融 A0/A1/A2/A3 + 基线 B0(LocalGreedy)/B1(Mock)，各 36 决策，独立 GUI 进程
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_ablation.py --groups A0,A1,A2,A3,B0,B1 --max-steps 36 --skip-existing
# 离线 GT 评价（只在这里读 GT）
& D:\isaac\sim62\Scripts\python.exe scripts\evaluate_m4_2_runs.py
# 每步 viewport 截图合成动图
& D:\isaac\sim62\Scripts\python.exe scripts\make_m4_2_gui_gif.py --episode runs\m4_2\<episode>
```

- 每步产物：`runs/m4_2/<episode>/vlm/step_XXX/`（request_log / response_raw / reasoning / decision / run_meta / 实际发送的 5 张图）、`gui_shots/step_NNN.png`（Isaac viewport 捕获，锁屏也能出图）、`live_status.json`、`m4_2_loop.json`；session 在 `runs/m4_2_session/scan_session/<run>/<episode>/`。
- 密钥同 M4-1：优先 `$env:DEEPSEEK_API_KEY`，回落 `~/.dsh/.credentials.yaml`（只记 `key_source`）。真实调用按次计费，批量跑前先报预计次数。
- 思考四档是**请求预算**（off=disabled；low/high/max = budget 512/4096/16384，max_tokens 8000/12000/26000）；服务端 budget 只是建议，报告里必须同时给实际 `reasoning_tokens`。
- `MAX_TOKENS` 低于 ~4000 会被 reasoning 吃满、`content` 为空（`finish_reason=length`），policy 会自动翻倍重试一次。
- 候选收益已修：`free_unknown_weight=0.05`、free 增益上限 `2×surface+100`、来源轮转；不要再回到 0.5。
- GUI 证据是 viewport capture（`omni.kit.viewport.capture_viewport_to_file`）+ omni.ui 状态面板 + `runs/live_cloud/` 实时点云；桌面锁屏时 OS 截图不可用，别把锁屏截图当 Isaac 画面。
- `visualization/live_scan_overlay.py` 在 Isaac 视口内画融合点云（`/World/LiveScan`，UsdGeom.Points，10 mm 点宽 + 4 mm 外偏**仅可视化**），用于证明点云随步增长；实测 `runs/m4_2/m4_2_gui_growth_20261118_200019`。
- 文档：`docs/M4_2_LIVE_ARCHITECTURE.md`、`docs/M4_2_IMPLEMENTATION_REPORT.md`、`docs/M4_2_LIVE_EXPERIMENT_REPORT.md`、`docs/M4_2_FAILURE_ANALYSIS.md`。

**M4-2.2A 实验持久化 / StepRecorder（默认关闭）**

```powershell
# 真实 Isaac 短闭环 + 逐帧落盘 + 内容级完整性校验
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 3 --label m4_2_2a_isaac3 --record-steps --integrity --session-root runs\m4_2_2a\sessions
# 关闭时行为与 M4-2.1 完全一致（不创建任何记录目录）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 3 --no-record-steps --label m4_2_2a_off
# 损坏注入演练（复制真实会话后截断 NPZ / 删件 / 留 .tmp-partial）
& D:\isaac\sim62\Scripts\python.exe _scratch\drill_m4_2_2a_integrity.py
```

- 产物：`<recording root>/<episode_tag>/steps/step_NNNN/{sensor,robot,reconstruction,environment,decisions/attempt_NN,motion}` + `maps/<tag>/{target,environment}` + `session_integrity_report.json`。
- ID 全部服务端铸造（`dec_{tag}_s{step}_a{attempt}`、`obs_{tag}_s{step}_f{sim}`、`snap_{tag}_s{step}_m{map}`）；VLM 返回的 id 不当文件名。
- 地图：每步 delta（changed index + before/after），每 5 版本 checkpoint；`content_hash` 是重放后全量数组 sha256。
- 完整性：坏内容 → CORRUPTED；缺件/残留写/版本回退 → INCOMPLETE；全绿 → COMPLETE；旧 M3/M4 Session 只读、不重新评级。
- 文档：`docs/M4_2_2A_INTERFACE_AUDIT.md`、`M4_2_2A_IMPLEMENTATION_REPORT.md`、`M4_2_2A_DATA_INTEGRITY_REPORT.md`、`M4_2_2A_TEST_REPORT.md`、`M4_2_2A_PERFORMANCE_REPORT.md`；审计细节 `docs/M4_2_2a_audit/`。

**M4-2.2B 观测质量 / M4-2.2C 多分辨率（默认关闭，纯离线验证）**

```powershell
# B：B0–B4 shadow 实验（真实 session 帧回放；GT 只在评价段落读）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_2b_quality_experiment.py --out runs\m4_2_2b\quality\run6 --label run6
& D:\isaac\sim62\Scripts\python.exe scripts\render_m4_2_2b.py --report runs\m4_2_2b\quality\run6\report.json
# C：固定观测分辨率扫描（r=0.08/0.04/0.02/0.01）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_2c_resolution_experiment.py --episodes b21_a_share00_20261117_163434 --max-frames 6 --resolutions 0.08,0.04,0.02,0.01 --label res_run1
# C：C0/C1/C2 组合（单分辨率 / coarse+fine 全覆盖 / 自适应 64 格）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_2c_multires_experiment.py --label c_run2
# 在线 C1 mirror（真实 Isaac，被动，不传给 policy）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_agent --max-steps 12 --multires-mirror --no-session
& D:\isaac\sim62\Scripts\python.exe scripts\render_m4_2_2c.py
```

- 质量层与 multires 都 `enabled:false`（`configs/m3_agent.yaml` 的 `observation_quality` / `multiresolution`）；关闭时 `plugins` 返回 None，关闭 vs 开启的融合结果逐值相等（`tests/test_m4_2_2b_integration.py`）。
- B 的否定结论：reliability score 与 GT patch 误差 Spearman −0.18、三态误差不可分 → **不用于选点/分配**；predicted 可见已知面积与离线 GT 可见比例 ρ=0.83（可用）。
- C 的真实收益：同精度下内存 24.2→12.37 MiB（−49%）、融合 8.26→3.40 ms；自适应 64 格只覆盖 21% GT → recall 0.84→0.23（覆盖代价，不是质量下降）。
- **在线闭环未接（策略级）**：C1 已作为被动 mirror 跑通 12 步 Isaac（--multires-mirror，中位 3.7 ms/帧、9.82 MiB，不参与决策）；没有策略读 multires 或质量摘要，不要把离线数字写成在线效果。
- 文档：`docs/M4_2_2BC_INTERFACE_AUDIT.md`、`M4_2_2B_{OBSERVATION_QUALITY_DESIGN,IMPLEMENTATION_REPORT,EXPERIMENT_REPORT,PERFORMANCE_REPORT}.md`、`M4_2_2C_{MULTIRESOLUTION_DESIGN,IMPLEMENTATION_REPORT,EXPERIMENT_REPORT}.md`、`M4_2_2BC_FINAL_REPORT.md`；子审计 `docs/M4_2_2b_audit/`。

**查看点云**

```powershell
& D:\isaac\sim62\Scripts\python.exe scripts\view_cloud.py <ply> --camera-view --dark --point-size 3 --no-show --screenshot out.png
& D:\isaac\sim62\Scripts\python.exe scripts\live_cloud_viewer.py --npz runs\m2b4_live_cloud\latest_cloud.npz   # 1/2/3 切 RGB/Depth/Normal，R 重置，Q 退出
```

## 核心架构

### 1. 分层与依赖方向（硬约束）

```text
types.py → transforms.py → geometry.py → evaluation.py
                             ├→ io.py → scripts/run_*.py
                             └→ visualize.py
sim/ + m2b/platform/isaac_sim.py  ← 唯一接触 Isaac 的层
```

- `geometry.py` / `transforms.py` / `types.py` / `evaluation.py` / `m2b/platform/*`（除 `isaac_sim.py`）**不得 import `isaacsim` / `omni` / `open3d`**。
- `m2b/platform/__init__.py` 明确声明只依赖 NumPy 与本项目数据类型，Isaac 对象由 runner 传入。
- boot 顺序：**先 `SimulationApp({"headless": not gui})`，再 import 任何 `omni`/`isaacsim` 模块**。违反会崩。

### 2. 坐标系（最容易出错的地方）

| 名称 | 常量 | 轴 |
|---|---|---|
| Isaac 世界系 | `world` | X 右、Y 前、Z 上（米，右手系） |
| USD 相机系 | `camera_usd` | X 右、Y 上、**−Z 前** |
| 光学相机系 | `camera_optical` | X 右、Y 下、**+Z 前**（OpenCV，反投影用这个） |

- 固定变换 `T_camera_usd_from_camera_optical = diag(1, -1, -1)`，**只能**通过 `transforms.usd_from_optical()` 使用；禁止在业务代码里手翻符号。
- `Transform` 字段语义固定：`p_to = rotation_to_from @ p_from + translation_to_from_m`，`from_frame`/`to_frame` 必须显式命名（禁 `T1`/`T2`）。
- 四元数统一 **wxyz（标量在前）**，与 Isaac 一致。
- `RGBDFrame.camera_pose` 永远表示 `camera_optical → world`，构造时会拒绝其它 `from_frame`。
- 机械臂链：`T_world_from_camera_optical = T_world_from_base @ T_base_from_tool(q_actual) @ T_tool_from_camera_optical`；`tool = wrist_3_link`，mount 平移 `(0,0,0.08) m`。

### 3. 平台层（M2-B.3）：策略只认三样东西

```python
class ScanPolicy(Protocol):
    name: str
    def reset(self, task: dict | None = None) -> None: ...
    def act(self, observation: ObservationBundle) -> PolicyDecision: ...
    def update(self, action_result: ActionResult) -> None: ...
```

- `ObservationBundle` 是策略**唯一**可读对象：`sensor`(RGB/depth/intrinsics/四种位姿/target_mask)、`robot`(底盘/相机/关节)、`accumulated_target_cloud`、`coverage_state`、`environment_summary`、`scan_history`、`previous_action(_result)`、`task_description`。
- `RobotAction.action_type`：`MOVE_TO_VIEW | MOVE_BASE | MOVE_ARM | CAPTURE_RGBD | STOP | WAIT`。`MOVE_TO_VIEW` 必须给 `target_camera_pose_world`，`MOVE_BASE` 必须给 `preferred_base_pose_world`。**策略永远不直接调 Isaac**。
- `ActionResult.execution_status ∈ {OK, FAILED, INVALID_OBSERVATION, TIMEOUT}`；`FAILED` 必须有 `failure_reason`。
- 每种 sensor frame 记录四种位姿：`planned`（策略要的）/ `actual`（执行后 FK）/ `mapping`（实际用于反投影，**必须是 actual**）/ `ground_truth`（仅诊断）。runner 不许把 invalid 帧回落成 planned 或 GT。
- 新增策略 = 在 `m2b/platform/policies/` 加一个实现 + 在 `run_m2b3_episode.py::_build_policy` 加分支，**不要改 `runner.py`**。

### 4. Episode 主循环与终止语义

`run_scan_episode(simulator=, policy=, task=, episode_id=, recorder=, max_steps=200, on_step=, max_consecutive_failures=5)`：

```text
simulator.reset → 循环{ terminated? → observation() → policy.act() → simulator.execute() → simulator.update() → policy.update() → record() }
→ simulator.evaluate() → recorder.finalize()
```

终止码（M2-B4 定稿，写入 `episode.json.termination`）：`STOP_BUDGET / STOP_LOW_GAIN / STOP_NO_FEASIBLE_VIEW / STOP_EXECUTION_FAILURE / STOP_POLICY`。
**STOP 是策略决策，不算失败**；`termination` 同时记 `decision_steps / action_attempts / successful_actions / valid_scan_captures / invalid_scan_captures / motion_failures / safety_rejections / retries / budget_exhausted`。改覆盖率口径前先确认这些计数没有被重复记。

### 5. 地图与 NBV

```text
depth + 语义 class image (aircraft / support / ground / robot)
  → TargetEnvMap.update      target 图=只收 aircraft 像素；env 图=支撑/地面/机器人
  → 每轮 generate_view_pool  (side_low / under_low / level / high，不预生成册子、无 cursor)
  → target-only IG + env 遮挡 + A* + IK/限位/腕点净空
  → J = IG / (path_length + 0.15·arm_cost + eps)
  → 执行当前最高分 → 再观测 → 重算
```

无效观测（质量闸拒绝）**不写入 target 地图、不增加点云**——这是 M2-B3 修掉的关键 bug。

### 6. 数据与 run 目录

- 每次运行新建 `runs/<label>_<timestamp>/`，数据文件 write-once（`_require_new`），只有 `metadata.json` 允许收尾更新一次。
- 主要产物：`RGB.png`、`Depth.npy`（**唯一度量深度源**，float32 米）、`Depth.png`（仅可视化，不是数据）、`intrinsics.json`、`camera_pose.json`、`pointcloud_{camera,world}.ply`、`metadata.json`、`run.log`。
- PLY 一律 binary little-endian，15 字节/点（xyz float32 + rgb uchar）。
- episode：`episode.json` + `frames/NNNN/{sensor.npz,record.json}`；GT 只允许出现在 `poses.ground_truth` 与离线 `evaluate()`。

## 注意事项（都是实际踩过的）

1. **焦距单位陷阱**：`set_focal_lengths()` 会把值 ×10 写入 USD 属性。必须用米：`set_focal_lengths(0.024)` + `set_apertures(0.036, 0.027)`。传 `24.0` 会得到 fx≈3665、HFOV≈5° 的"长焦"，画面只剩一小块。
2. **`CameraSensor.get_data(name)` 返回二元组** `(array, info)`，不是数组。深度用 `"distance_to_image_plane"`（沿光轴 Z，米），不要用 ray distance。
3. **warm-up**：play 后前两次取数返回 `None`，需要约 3 次 `app.update()`；`capture_frame()` 轮询上限 240 次，判空只看 `data is None`。
4. **GT 隔离是红线**：GT 网格 / GT 相机位姿 / GT 覆盖率**不得**进入 mapping、policy 或 observation。唯一消费者是离线 `evaluate_*.py`。改代码后自检有没有把 GT 漏进策略可见字段（`tests/test_m2b3_gt_isolation.py` 就是守这条）。
5. **语义标签来自 Isaac annotator，不是真实分割网络**；`target_mask_source` 必须如实标注（`oracle_semantic` / `perception` / `future_real` / `none`）。
6. **无 ICP / SLAM / TSDF / Marching Cubes / Mesh 重建 / ROS 2**。融合靠真实位姿直接拼接 + voxel downsample，不要"顺手加个 ICP"。
7. **无完整机械臂 self-collision 与连续轨迹规划**；净空校验是关节原点/粗采样近似。别在文档里写成"已验证无碰撞"。
8. **依赖版本敏感**：Open3D 0.20.0 安装曾把 `psutil` 升到 7.2.2，与 `isaacsim-kernel 6.2.0.0` 要求的 `psutil==5.9.8` 冲突——装包后要回退 psutil 并验证。不要升级 NumPy/SciPy/Torch/Isaac Sim。
9. **Open3D 必须在独立进程**（`live_cloud_viewer.py`）。Isaac Kit 进程里启动第二个事件循环会互相干扰。
10. **GUI 演示的 `bad` 观感先查窗口生命周期**：曾出现"脚本报错"，实际是用户提前关掉了 Isaac 窗口；`demo_m2b4_scan.cmd` 已改为检查返回码、失败显式打印 `[ERROR]`、缺 `latest_cloud.npz` 时告警。
11. **6 步 GUI 扫描点云后期不增长是正常现象**：局部贪心会重复覆盖已有表面（新增表面 760→7），不是重建丢点；每步约 25 s 主要花在物理逐帧推进（底盘数百次 `app.update`、机械臂约 70 帧），IK/重建不是瓶颈。
12. **报告口径要说清"修复前/后"**：柱状图基线 3 步 16.22%、12 步 32.78%、24 步 37.38%；旧的 42.75% 是**修复前**轨迹，不能混用。组会页面里 `max_near_clip_ratio=0.30`、`min_valid_target_points=1000`、`min_camera_clearance_m=0.12` 属于"已修复项"。
13. **`runs/` 与 `assets/*/blender` 里有 30 MB+ 的 PLY/OBJ/BLEND**，不要整目录读入上下文，也不要随手删除——canonical run 是报告的证据。当前 10,878 文件 / 1,017 MB，`.git` 不存在（无版本控制，改动前自己留证据）。M1-A…M2-B.4 的运行已整组归档到 `D:\isaac\_archive\embodied_ai_20261120`（`runs/m1b1_canonical_*` 除外，演示脚本硬引用），清理记录与恢复方法见 `docs/CLEANUP_2026-11-20.md`、`docs/EXPERIMENT_DATA_INDEX.md`。
14. **中文文档 + GBK 批处理**：`.cmd` 与部分 `.ps1` 的汉字是 GBK；用 `read` 工具（UTF-8）读 `.cmd` 会乱码，也不要试图"修编码"，改批处理时保持原编码。
15. **改代码前先确认范围**：原 `runs/m2b2_audit/_scratch/` 里的 `probe*.py`、`new_plots.py` 是一次性审计脚本，不是产品代码——该目录已随 M1/M2 归档到 `D:\isaac\_archive\embodied_ai_20261120\runs\m2b2_audit\_scratch\`，不要把归档里的脚本当 API 依赖。

## 代码检索方式

项目根有 **CodeGraph 索引**（`.codegraph/`，127 个 Python 文件 / 2,363 节点 / 5,789 关系）。问"谁调用谁""这个函数在哪定义""改这个会影响什么"时**优先用 CodeGraph，而不是 grep**：

```powershell
codegraph explore "run_scan_episode termination semantics"   # 一次拿到相关符号源码 + 调用路径 + 影响面
codegraph status                                             # 索引统计与 pending changes
codegraph sync                                               # 只同步变更文件（增删文件后跑）
```

注意：
- `codegraph explore` 的输出是**逐字节的当前磁盘源码**，可以当作已经 Read 过。
- 索引有 pending changes 时先 `codegraph sync`，否则可能读到旧节点。
- `grep` 工具仍适合跨文件找字符串常量、配置键、中文文案；`glob` 找文件。
- 单行超长或 GBK 文件（`.cmd`、部分 CSV、日志）用 `pwsh` + `Get-Content`，不要用 `read`。

## 交付风格（本项目的既定习惯）

- 中文写文档，报告放根目录（M1*/M2*/M3*）或 `docs/`、`reports/`；M3-1 的 5 份文档都在根目录（`M3_INTERFACE_AUDIT.md` / `M3_1_ARCHITECTURE.md` / `M3_1_IMPLEMENTATION_REPORT.md` / `M3_1_TEST_REPORT.md` / `M3_1_DEMO_GUIDE.md`），M3-2 的 7 份也在根目录（`M3_2_AUDIT.md` / `M3_2_QUALITY_METRICS.md` / `M3_2_DATA_CONTRACT.md` / `M3_2_IMPLEMENTATION_REPORT.md` / `M3_2_EXPERIMENT_REPORT.md` / `M3_2_PERFORMANCE_REPORT.md` / `M3_2_COMPATIBILITY_REPORT.md`）；结论先给数字，再给口径（多少步、几个有效采集、GT visible 多少、是不是抽样离线 GT）。
- 任何覆盖/精度数字都要带：预算步数、有效采集数、评价脚本、GT 是否同源。仿真内 GT 与 USD 同源时，accuracy **不能**当作独立精度证据。
- 未达标就写未达标。"最好成绩 42.75%（修复前）/ 37.38%（修复后 24 步）"比"覆盖率显著提升"有用得多。

## M4-2.1 · 诊断脚本（Root Cause）

```powershell
cd D:\isaac\embodied_ai
# 逐帧采集（真实运动 + 逐帧落盘：depth/mask/内参/四种位姿/融合前后地图对）
& D:\isaac\sim62\Scripts\python.exe scripts\collect_m4_2_1_frames.py --source-session runs\m4_2_session\scan_session\run_m4_2_A2_thinking_high_20261118_181824\m4_2_A2_thinking_high_20261118_181824 --candidate-steps 0,10,20,28 --limit 18 --label a2mix18
# E1 单帧几何 / E2 位姿误差 / E3 融合与累积
& D:\isaac\sim62\Scripts\python.exe scripts\analyze_m4_2_1_e1.py --source memory --out runs\m4_2_1\e1_memory --stride 6
& D:\isaac\sim62\Scripts\python.exe scripts\analyze_m4_2_1_e1_summary.py
& D:\isaac\sim62\Scripts\python.exe scripts\analyze_m4_2_1_e2.py --out runs\m4_2_1\e2
& D:\isaac\sim62\Scripts\python.exe scripts\analyze_m4_2_1_e3.py --frames runs\m4_2_1\frames\a2mix18_20261118_214241
# GT 对比（同一 8k 采样集）
& D:\isaac\sim62\Scripts\python.exe scripts\compare_m4_2_1_clouds.py --clouds "A0=runs/m4_2/m4_2_A0_thinking_off_surface.npz" "C3=runs/m4_2_1/C3_off36_surface.npz" --out runs/m4_2_1/gt_compare.json
```

- 候选质量修复（`agent_harness/candidates.py`）：`quality_prior_reference_m=0.45`、`quality_aware_ranking=True`、
  `fair_feasibility_budget=True`；设为 `None`/`False` 可完全退回 M4-2 行为。
- 修复后选择行为：`direction_gap` 从被 `feasible=null` 排除变为主力来源；12 步 precision@2cm 74.9%→93.0%。
- 报告：`docs/M4_2_1_ROOT_CAUSE.md`、`M4_2_1_IMPLEMENTATION_REPORT.md`、`M4_2_1_EXPERIMENT_REPORT.md`、
  `M4_2_1_E{1,2,3}_*.md`、`M4_2_1_E4_VLM_DECISION_REPORT.md`、`M4_2_1_DATA_AUDIT.md`。


