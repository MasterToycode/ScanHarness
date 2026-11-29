# Harness 代码地图（组会速查）

日期：2026-11-19。范围：当前磁盘代码，不是旧报告口径。只读梳理，未改任何代码。

## 0. 先分清两个 "harness"

| 说法 | 指什么 | 入口 |
|---|---|---|
| 狭义 `agent_harness/` | 旁路观测/记忆/证据/世界模型/决策契约层，默认关闭 | `agent_harness/__init__.py` |
| 广义 "统一 Harness" | 上面这层 + Isaac 仿真 + 体素地图 + VLM 策略 + 运动执行组成的整条闭环 | `scripts/run_m4_2_live_scan.py` |

组会里说"我们的 harness"通常指广义；说"harness 开关"指狭义。两者不要混。

## 1. 分层（依赖只能向下）

```text
L4 入口/实验    scripts/run_m4_2_live_scan.py  run_m3_2_2_episode.py
                run_m4_2_3_benchmark.py  run_m4_3_1_*.py
L3 决策/闭环    scan_loop_v2.py  vlm_live.py  global_planner/
                decisions.py  executor.py  motion_wiring.py  stop_guard.py
L2 世界/证据    harness.py  belief.py  evidence/  world/  candidates.py
                viewpoint_manager.py  multires/  quality/  recording/
L1 记忆/接线    memory.py  state.py  trace.py  adapters.py  config.py  plugins.py
L0 平台/几何    m2b/platform/isaac_sim.py（唯一碰 Isaac）
                m2b/mapping/  m2b/nbv/  m2b/motion/  rgbd_recon/
```

硬约束：`agent_harness/**` 不 import `isaacsim` / `omni` / `open3d`；`m2b/mapping`、`rgbd_recon` 纯 NumPy。Isaac 只在 `m2b/platform/isaac_sim.py` 和入口脚本里出现。

## 2. 目录表

| 目录 | 放什么 | 备注 |
|---|---|---|
| `rgbd_recon/` | M1 几何：相机/变换/反投影/融合/IO/评价；`sim/` Isaac 适配、`multiview/`、`robot/` | 纯 NumPy，不 import Isaac |
| `m2b/mapping/` | `voxel_map.py` 三态体素图；`target_env.py` Target/Env 双图 | **全局地图核心** |
| `m2b/nbv/` | 候选生成、IG 评分、目标 NBV、可行性、贪心 | 旧局部策略 |
| `m2b/mobile/` `motion/` `execution/` | 差速底盘、UR10e、A*、执行 | 冻结的运动链 |
| `m2b/platform/` | `isaac_sim.py`（1420 行，唯一 Isaac 后端）、`runner.py` 旧 episode 循环、`policies/` | `run_scan_episode` 在这里 |
| `agent_harness/` | 旁路 harness：契约、证据、世界模型、决策、执行、VLM、持久化 | 见第 3 节 |
| `offline_eval/` | 离线 GT 指标（Chamfer/F-score/coverage） | GT 只允许在这里读 |
| `scripts/` | 所有入口/实验/分析脚本 | 正式入口见第 6 节 |
| `tests/` | 67 个文件、1057 个 unittest，不启动 Isaac | `unittest discover` |
| `configs/` | `m3_agent.yaml` 总开关；两个旧 toml | 插件默认关 |
| `agent_memory/` | L1 观测 / L2 全局地图 / L3 agent state + manifest | 运行产物 |
| `runs/` | 每次运行独立目录（57 个顶层 run） | 报告证据，勿整目录读 |
| `assets/` | 机身 STL/OBJ/USD、S3、工作单元、Carter | 30 MB+ 文件 |
| `visualization/` | Isaac 视口点云 `/World/LiveScan`、USD 点云可视化 | 只可视化 |
| `docs/` | 设计/审计/实验报告（M2→M4） | 入口 `docs/PROJECT_INDEX.md`（偏旧） |
| `reports/` `presentation/` `research/` | M2 报告、组会页、VLM 规划调研 | `group_meeting.html` 在根目录 |
| `probes/` `_scratch/` | API 探针、一次性审计脚本 | 不是产品代码 |
| `sources/` | Fus1..Fus5 原始 STL | 不进 GT 的备选件 |

## 3. agent_harness 包内分组

| 组 | 文件 | 职责 |
|---|---|---|
| 契约/开关 | `contracts.py` `config.py` `plugins.py` | 冻结 dataclass/Protocol；YAML 开关；关闭时工厂返回 None |
| 接线 | `adapters.py` | `InstrumentedSimulator` 包住 simulator，融合后回调 `harness.on_observation` |
| 每帧编排 | `harness.py` | 记忆→证据→质量→belief 更新→state→trace |
| 地图/记忆 | `belief.py` `regions.py` `memory.py` `state.py` `trace.py` | 体素观测史、48 区域、L1/L2/L3 落盘、JSONL trace |
| 证据 | `evidence/` | patches/completeness/reliability/exploration/sidecar/builder，三族只读指标 |
| 世界模型 | `world/` | target/env/robot 三层、`WorldModel`、十段 Snapshot、附件、Session |
| 决策契约 | `decisions.py` `vlm_contracts.py` | `ScanDecisionV2` 五动作 + 十项 Validator；M3-2 旧契约 |
| 候选/视角 | `candidates.py` `viewpoint_manager.py` | 证据→位姿种子→增益→真可行性；全局候选池 + expand |
| 闭环 | `scan_loop_v2.py`（当前）`scan_loop.py`（Batch2 旧版） | 16 步在线闭环 |
| 执行 | `executor.py` `motion_wiring.py` `motion_backend.py` | 版本校验→真可行性→运动；诚实执行判定 |
| 停止 | `stop_guard.py` | 6 状态独立完成门；只有 `OPERATIONALLY_COMPLETE` 允许停 |
| VLM | `vlm_live.py`（在线）`vlm_tools.py`（M4-1 离线）`policies_v2.py`（mock） | DeepSeek 策略、工具注册表、审计；mock 策略 |
| 全局推理 | `global_planner/` + `prompts/global_reconstruction_v1.md` | `GlobalPlanningIntentV1` → 编译器 → `ScanDecisionV2` |
| 持久化 | `recording/` | StepRecorder / EpisodeMapStore / 完整性校验 |
| 质量/多分辨率 | `quality/` `multires/` | 默认关；multires 目前只做被动 mirror |

## 4. 三条核心代码路径

### 4.1 全局点云维护（点级）

```text
IsaacScanSimulator._fuse_pending()            m2b/platform/isaac_sim.py:646
  ├─ reconstruct_frame(target-only depth)     :675
  ├─ self._points = concat(self._points, cloud.points)   :691
  ├─ self._colors = concat(...)                :692
  └─ ObservationBundle.accumulated_target_cloud = self._points   :391
```

- 只收 `target_mask` 内的机身处点；无效帧/质量闸拒绝帧不写点。
- 只拼接，不去重、不下采样、不做 ICP/TSM；点数随帧单调增长。
- 点级之外还有一层体素级"全局地图"，见 4.2；组会里要区分是问哪一个。
- 持久化：`PersistentMemory.write_global_map()` `agent_harness/memory.py:319`；`EpisodeMapStore` `agent_harness/recording/map_store.py:315` 存 checkpoint+delta。
- 多分辨率 mirror：`OnlineMultiresMirror.update_from_sensor()` `agent_harness/multires/online.py:56`，被动，不参与决策。
- 实时可视化发布的是体素表面点，不是 `_points`：`run_m4_2_live_scan.py:623` 取 `belief.target_map.surface_points()`。

### 4.2 全局地图（体素级）

```text
VoxelMap                         m2b/mapping/voxel_map.py:82
  UNKNOWN / FREE / SURFACE       :9
  state / done / dirs 数组
TargetEnvMap.update()            m2b/mapping/target_env.py:205
  split_depth() → target 图 + env 图（同一栅格）   :126
BeliefMap.update_from_observation()   agent_harness/belief.py:288
  obs_count / first_step / last_step / map_version++   :388-427
SurfacePatchIndex                agent_harness/evidence/patches.py:103
  world-aligned 稳定 patch id，跨 map_version 不变
EvidenceBuilder.build()          agent_harness/evidence/builder.py:93
  三族：completeness / reliability / exploration   :56
WorldModel.update_from_observation()  agent_harness/world/world_state.py:98
  四版本：map_version / env_version / state_version / evidence_version
SnapshotBuilder.build()          agent_harness/world/snapshot.py:551
```

- `target_map` 是唯一的扫描统计来源；`env_map` 只供 A*、净空、遮挡。
- `belief` 不重建点云、不融合深度；它只记录"每个体素被哪些观测看过"。
- VLM 看到的不是原始地图，而是 `ScanStateSnapshot` 的十段摘要：metadata / task_state / robot_state / sensor_state / target_map / environment_map / reconstruction_evidence / candidate_views / agent_history / attachments（`snapshot.py:501`）。
- GT 不进入以上任何一处；GT 只在 `offline_eval/` 和 `evaluate_*.py`。

### 4.3 VLM 循环闭环（在线主链）

```text
scripts/run_m4_2_live_scan.py:488  main()
  ├─ IsaacScanSimulator                      m2b/platform/isaac_sim.py:293
  ├─ wrap_if_enabled → InstrumentedSimulator agent_harness/adapters.py:33
  ├─ GlobalCandidateProvider                 agent_harness/candidates.py:501
  ├─ GlobalViewpointManager                  agent_harness/viewpoint_manager.py:182
  ├─ IsaacPosePlanner / IsaacMotionBackend   agent_harness/motion_wiring.py:68/270
  ├─ StopGuard                               agent_harness/stop_guard.py:214
  ├─ DecisionExecutor                        agent_harness/executor.py:164
  └─ AgentScanLoopV2.run()                   agent_harness/scan_loop_v2.py:776
```

单步顺序（`scan_loop_v2.py:823-1590`）：

1. `observed = simulator.observation()`，取上一帧融合后的状态。
2. `harness.build_decision_evidence()`：当前地图上的证据，跨视角残差只对历史帧（`harness.py:513`）。
3. `viewpoint_manager.generate()`：证据→候选池（`scan_loop_v2.py:869`）。
4. `world_model.update_from_observation()`：三层世界状态（`:897`）。
5. `SnapshotBuilder.build()`：十段快照（`:918`）。
6. `StopGuard` 先评一次（`:960`）；`STOP_BUDGET/FAILURE/NO_VIEW` 直接终止。
7. `policy.decide(snapshot)`（`:1061`）：
   - `RealVLMPolicy.decide()` `vlm_live.py:848`：版本校验→工具→图片→消息→HTTP→`_parse`。
   - `GlobalReconstructionPolicy` `global_planner/policy.py:40`：模型输出 `GlobalPlanningIntentV1`，`compile_intent()` `compiler.py:193` 编译成 `ScanDecisionV2`。
8. `DecisionValidator.validate()` `decisions.py:406`：十项检查；非法决策回退或终止（`:1066`）。
9. `EXPAND_CANDIDATES` 扩池后重新决策（`:1168`）；`STOP_COMPLETE` 必须再过一次 StopGuard（`:1277`）。
10. `executor.execute()`（`:1387`）→ `IsaacMotionBackend` → `simulator.execute(MOVE_TO_VIEW)`。
11. `simulator.update()` → `_fuse_pending()` 融合新帧（`:1511-1524`）。
12. `multires` mirror、StepRecorder、Session、`on_step`（GUI/实时点云）。
13. 终止码写 `termination`，落 `m4_2_loop.json`。

VLM 侧细节：

- 只读工具 10 个：`get_map_summary` / `get_patch_quality` / `get_frontiers` / `get_candidate_views` / `get_robot_state` / `get_region_evidence` / `get_world_summary` / `get_multires_summary` / `get_scan_history` / `get_local_surface`（`vlm_live.py:297-420`）。
- 模型只能输出五动作：`SELECT_VIEW` / `REVISIT_REGION` / `EXPAND_CANDIDATES` / `STOP_COMPLETE` / `STOP_BLOCKED`（`decisions.py:62`）。
- 控制字段（关节角、轮速、轨迹、力矩）在解析前被 `control_field_hits()` 拒绝（`decisions.py:345`，全局策略在 `global_planner/policy.py:134` 先筛）。
- `STOP_COMPLETE` 需要 StopGuard 的 `allowed=True`；`reliability_score` 不是误差概率，不能单独作完成证据。
- 审计产物：`runs/m4_2/<episode>/vlm/step_NNN/attempt_NN/{request_log,response_raw,response_text,response_reasoning,decision}.json`；全局版多 `global_intent.json`、`compile_report.json`。

## 5. 关键契约与红线

1. 坐标系：`T_world_from_camera_optical` 只经 `rgbd_recon/transforms.py`；四元数 wxyz。
2. 位姿：`RGBDFrame.camera_pose` 永远是 optical→world；映射用 `actual` FK，不用 planned/GT。
3. 无效帧：质量闸拒绝的帧不写 target 地图、不加点、不 bump map_version。
4. 版本链：`map_version`（belief）→ `env_version`（env adapter）→ `state_version`（world）→ `evidence_version`（构建证据时的 map_version）。快照与实时世界版本不一致 → `StaleSnapshotError`（`vlm_live.py:861`）。
5. GT 隔离：GT 只允许出现在 `poses.ground_truth` 和离线 `evaluate_*.py`。
6. 默认关闭：`agent_harness` 关闭时对象图与 M2-B4 逐字节一致（`adapters.py:162`）。

## 6. 当前正式入口

```powershell
# GUI 在线闭环：DeepSeek 作为策略（默认 deepseek；全局意图用 global_vlm）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_live_scan.py --gui --policy global_vlm --thinking off --max-steps 3 --label m4_2_smoke

# 无 API 的契约冒烟（mock 策略）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 3 --label m3_2_2_smoke

# 离线 GT 评价（只在这里读 GT）
& D:\isaac\sim62\Scripts\python.exe scripts\evaluate_m4_2_runs.py
```

## 7. 产物在哪

| 路径 | 内容 |
|---|---|
| `runs/m4_2/<episode>/vlm/step_NNN/attempt_NN/` | 每步请求/响应/意图/编译/决策 |
| `runs/m4_2/<episode>/decisions/` | 决策 JSON |
| `runs/m4_2/<episode>/gui_shots/` | Isaac viewport 截图 |
| `runs/m4_2/<episode>/live_attachments/` | 当步发给 VLM 的图片 |
| `runs/m4_2/<episode>/m4_2_loop.json` | 终止、步日志、policy、VLM 配置 |
| `runs/m4_2_session/scan_session/run_<episode>/` | world/snapshot/decision/execution/candidates/metrics/env |
| `runs/live_cloud/latest_cloud.npz` | 实时点云（`surface_points`） |
| `agent_memory/episodes/<eid>/` | L1 观测、L2 地图版本、trace、checkpoint |
| `runs/m4_3_1/{memory,geometry,stop,eval,sessions}/` | M4-3.1 消融 |

## 8. 组会可讲的 5 个点

1. 分层：仿真/融合冻结，harness 旁路观测，VLM 只读快照。
2. 版本链：四个版本号 + 快照一致性，解决"模型对着过期地图决策"。
3. 决策契约：五动作 + 十项 Validator + 独立 StopGuard，VLM 不能碰控制量。
4. 证据三族：completeness / reliability / exploration，只读、可消融、无 GT。
5. 诚实边界：multires 只是被动 mirror；reliability 不用于选点；无 ICP/SLAM；语义标签是 oracle；部分 M4-3.1 对照未做。

## 9. 已知文档漂移

- `CLAUDE.md` 的 `agent_harness` 清单还没收录 `vlm_live.py` 与 `global_planner/`（当前在线主链已使用）。
- `docs/PROJECT_INDEX.md` 仍停留在 M1/M2，未覆盖 M3/M4。
- 以本文件与当前代码为准；旧报告只用于数字口径。
