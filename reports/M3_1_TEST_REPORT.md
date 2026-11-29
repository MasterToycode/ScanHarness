# M3-1 测试报告

> 结论先说：**254 个单测全绿（188 基线 + 66 新增，10.4 s 内跑完，不启动 Isaac）；Isaac Sim 内联验证通过（harness 开/关各跑 1 步，evaluation 字段逐一相同，关掉时 `agent_memory/` 文件数 11 → 11 不新增）。未做 24 步 harness-on 全流程与 GUI 演示实拍，见 §6 未覆盖项。**

## 1. 验证环境

| 项 | 值 |
|---|---|
| 日期 | 2026-11-16 |
| 机器 | RTX 5070 Ti 16 GB / sm_120，系统内存 16 GB |
| Isaac Sim | 6.2.0（headless，`isaacsim.exp.base.python`） |
| Python | `D:\isaac\sim62\Scripts\python.exe` 3.12.10 |
| 测试框架 | 标准库 `unittest`（项目无 pytest） |
| 跑单测耗时 | `Ran 254 tests in 10.357s`（含导入，wall 11.4 s） |

## 2. 测试总览

```powershell
cd D:\isaac\embodied_ai
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -t . -v
# 期望最后三行：Ran 254 tests in ~10.4s / OK
```

| 文件 | 用例数 | 行数 | 覆盖对象 |
|---|---|---|---|
| `tests/test_agent_harness_belief.py` | 22 | 746 | `BeliefMap` / `RegionGrid`：观测史、命中集一致性、区域状态、快照往返、指纹校验 |
| `tests/test_agent_harness_memory.py` | 6 | 479 | `PersistentMemory`：三层落盘、resume 往返、manifest 损坏隔离 |
| `tests/test_agent_harness_tools.py` | 27 | 779 | `AgentToolInterface` 10 个工具、`ExecutionTrace` 崩溃续号、`viewpoint` / `completion` 契约 |
| `tests/test_agent_harness_integration.py` | 11 | 434 | `AgentHarness` + `InstrumentedSimulator` 端到端（假 simulator，无 Isaac）、**开关等价性** |
| **新增合计** | **66** | **2 438** | |
| 基线（M2-A→M2-B4） | 188 | — | 几何/变换/地图/NBV/平台层/GT 隔离 |
| **总计** | **254** | | 全部通过，无 skip、无 xfail |

## 3. 逐模块证据（都是实测值，不是设计意图）

### 3.1 信念地图：命中集必须与 `VoxelMap.update()` 完全对齐

这是本轮最关键的一致性约束——`VoxelMap.update()` 不返回体素索引，信念层只能按同一公式（`voxel_map.py:268-274`）自行体素化，因此**必须逐帧对照**：

| 帧 | `VoxelMap.n_surface_new` | `BeliefMap` 新增表面体素 | 一致 |
|---|---|---|---|
| 1 | 1600 | 1600 | ✅ |
| 2 | 1520 | 1520 | ✅ |
| 3 | 800 | 800 | ✅ |

其他已断言的行为：

- 零新增体素的合法帧仍 `accepted=True`，`map_version` 仍 +1（不因"没新东西"丢帧）。
- `observed_surface_voxels = hit - new`；`new_free_voxels` 是**去重后**体素数。
- 每体素 `obs_count / first_step / last_step / first_obs / last_obs` 与注入顺序一致；重复观测同体素时 `first_*` 不变、`last_*` 前进。
- 区域：fuselage profile = 6 纵段 × 8 方位扇区 = **48** 个；未观测区域 `angular_diversity=None`、`confidence` 恒 `None`（本层不编造置信度）。
- `angular_diversity = popcount(OR{区域表面体素 26 位 dirs}) / 26`（与 `VoxelMap.dirs` 同义，不引入第二套方向定义）。
- 快照往返：`export_snapshot()` → `restore_snapshot()` 后 `state/dirs/done/obs_count/first_*/last_*` 逐数组相等；指纹不符/计数器与数组不符/dirs 超 26 位/state 越界均 `ValueError` 且**不改动任何数组**。

### 3.2 记忆：三层落盘 + 可 resume

- 目录结构按层级生成，`manifest.json` 记录 `episodes[]` 与 `maps[]`，所有路径**相对化**（绝对路径禁入，测试断言产物文本里不含 `D:\`）。
- resume 往返：写 checkpoint → 新 `PersistentMemory` 实例 + `AgentStateManager.load_checkpoint()` → 计数器/位姿引用/`unresolved_regions`/`episode_status` 全部还原。
- `manifest.json` 损坏：隔离为 `manifest.json.corrupt-<ts>` 并重建，不阻塞后续写入（返回的 manifest 为空但可用）。
- `state_log.jsonl` 每观测一行，可 `keep_state_log=false` 关闭。

### 3.3 工具与 trace

- 10 个工具统一返回 `{ok, data, error}`；依赖对象的工具在缺失时返回 `ok=false` + 明确 error 码（`belief_map_not_available` / `agent_state_not_available` / `no_observation_history_source`），**这是设计好的降级**。
- 写建议类（`propose_view` / `submit_decision` / `export_snapshot`）不触碰地图与策略：测试断言调用前后 `map_version`、`n_surface`、策略对象均未变。
- `ExecutionTrace` 崩溃续号实测：已有 3 条事件时重启 → 下一条为 `evt_000004`；尾部有半行残尾时 → 跳过坏行、下一条为 `evt_000002`，残尾记入 `last_read_skipped_lines`（尾部扫描窗口 64 KiB）。

### 3.4 集成：开关等价性（本轮的回归保证）

用假 simulator（实现 reset/observation/execute/update/terminated/evaluate，无 Isaac 依赖）跑 `run_scan_episode()` 两次：

| 断言 | 结果 |
|---|---|
| `--harness off`（`HarnessConfig.disabled()`）时 `run_scan_episode` 返回的 summary 与"完全不包装饰器"逐字段相等 | ✅ `test_runner_summary_identical` |
| 关闭时 `wrap_if_enabled()` 返回原始 simulator 对象（不是包装器） | ✅ |
| 关闭时不写任何 `agent_memory/` 文件 | ✅ |
| 打开时 `AgentHarness` 计数器：`map_version / decision_step / motion_step / observation_count` 各自独立推进 | ✅ |
| runner 对 STOP 也调 `update()`，但 `simulation_frame_id` 未变 → **不重复记帧**（`adapters.py` 的 `_last_frame_id` 判定） | ✅ |
| `EPISODE_END` 事件不含 `evaluation`（GT 红线），只带 `evaluation_persisted_by_runner: true` | ✅ |
| `MAP_UPDATED` 的 `map_version_before != map_version_after` | ✅ |

## 4. Isaac Sim 内联验证（真实仿真，不是假对象）

两条命令都跑通了（headless，各约 55 s wall）：

```powershell
# A. harness on
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_agent_episode.py --policy fixed --max-steps 1 --label m3_smoke_harness
# B. harness off
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_agent_episode.py --policy fixed --max-steps 1 --harness off --label m3_smoke_no_harness
```

| 字段 | A（on） | B（off） | 说明 |
|---|---|---|---|
| `instrumented` | `true` | `false` | 装饰器只在 on 时生效 |
| `steps` | 1 | 1 | 相同 |
| `terminated_reason` | `STOP_BUDGET` | `STOP_BUDGET` | 1 步预算用尽的正常终止 |
| `map_estimated_coverage` | 0.14885114885114886 | 0.14885114885114886 | **完全相同** |
| `target_surface / target_done / target_frontier` | 1001 / 149 / 852 | 1001 / 149 / 852 | **完全相同** |
| `env_surface / accumulated_points` | 10007 / 22391 | 10007 / 22391 | **完全相同** |
| `captures` | 2 | 2 | bootstrap + 1 帧 |
| 相机/底盘实际位姿（`last_result`） | 见下 | 见下 | 逐数值相同 |
| `harness_counters` | `map_version=2 decision_step=1 motion_step=1 observation_count=2 valid=2 invalid=0` | `null` | off 时不产生计数器 |
| `agent_memory/` 文件数 | 11 | 11 → **11（不新增）** | 硬证据：off 路径零写入 |

A/B 的 `actual_camera_pose.translation_to_from_m` 均为 `[0.7273424519106727, -0.7007930343862601, 0.4647984609979377]`，`base_error_m=0.07877544871550454`，`base_yaw_error_deg=4.37934652974865`，`arm_joint_error_rad=0.02749092577917711` —— 装饰器没有扰动仿真时序或执行细节。

A 的 `m3_harness.json`：`plugins.modules` 七项（belief_map / persistent_memory / agent_state / observation_builder / global_viewpoint / completion_controller / trace）全 `true`；B 的全 `false`。

### 4.1 真实产物上的数据级 resume 验证（2026-11-16 补测）

不只单测里的合成数据，用 A run 的**真实产物**做了一次恢复验证（一次性探针，未入库）：

```text
rebuilt dims (200,150,90) == summary.grid.dims
restore_snapshot -> map_version 2 | n_surface 1001 | n_done 149   （与 summary.json 一致）
observation history: 2 条 [obs_000001, obs_000002]
unresolved 41 / unknown 7                                        （与 agent_state.json 一致）
load_latest_checkpoint: episode_status=STOP_BUDGET obs=2 map_version=2
AgentStateManager.load_checkpoint -> decision_step 1, unresolved 41, status STOP_BUDGET
load_global_map -> 2；manifest.latest_map_version=2；恢复后下一次写入版本 = 3
```

含义：**地图三数组 + 观测史 + Agent State 都能从落盘产物完整重建，计数器不回绕**。仍未做的是"把这份状态装回 Isaac simulator 继续跑"（见 §6.2）。

## 5. 产物结构核验（A run 实际目录）

```text
agent_memory/ (11 files)
  manifest.json                      829 B   episodes=1, latest_map_version=2
  episodes/m3_smoke_harness_20261116_012815/
    agent_state.json                10 552 B  episode_status=STOP_BUDGET, obs=2, unresolved=41
    agent_state_log.jsonl            9 716 B  2 行（每观测一行）
    trace.jsonl                     14 218 B  6 事件
    observations/obs_000001/{arrays.npz 206 918 B, meta.json 4 531 B}
    observations/obs_000002/{arrays.npz 254 812 B, meta.json 4 516 B}
  maps/map_v000002/
    belief_voxels.npz               88 254 B  9 个数组，各 2 700 000 元素
    belief_snapshot.json             4 976 B  区域网格 + 观测史 + 指纹
    summary.json                     1 368 B  n_surface=1001 n_done=149 n_free=3002
```

- `trace.jsonl` 事件序列：`EPISODE_START → OBSERVATION_CAPTURED → MAP_UPDATED → OBSERVATION_CAPTURED → MAP_UPDATED → EPISODE_END`（`event_id` 连续 `evt_000001..6`，`decision_step` 0→1）。
- `belief_voxels.npz` keys：`state / dirs / done / obs_count / first_step / last_step / first_obs / last_obs / free_seen`，与 `VoxelMap` 三数组同长（dims 200×150×90，res 0.02 m）。
- 只写了 `map_v000002` 一版快照：`snapshot_every_n_observations=5` + episode 末强制一次，故 2 帧观测只落末版（避免每帧全量数组）。
- 区域统计：48 = 41 UNRESOLVED + 7 UNKNOWN + 0 COVERED（1 步扫描，符合预期）。

## 6. 未覆盖与未验证（必须读）

1. **未做 24 步 harness-on 全流程**：只跑了 1 步冒烟。因此**没有**"harness 开启下的 24 步覆盖率"这种数字；M2-B4 的 32.78% / 37.38% 仍是旧路径实测，不能与 harness 产物混算。
2. **未做 Isaac 内联 resume**：resume 在单测（合成数据）与真实产物（§4.1，数据级）上都验证过，但"把恢复出的状态装回 Isaac simulator 继续跑"**没跑过**——接入点还没有"从 checkpoint 重建仿真器状态"的路径（M3-2 的活）。
3. **未实拍 GUI 6 步演示**：`--gui` 路径本次只验证了 headless；GUI 组合（Isaac 视口 + Open3D 实时点云）沿用 `demo_m2b4_scan.cmd` 的既有做法，未再跑一遍。
4. **没有 GT 覆盖率对照**：GT 隔离是红线，harness 全程不接触 GT，`est_coverage` 的分母是**已发现表面**（24 步历史实测 0.5683 vs GT visible 0.37382，高估 19 pp）。要 GT 数字必须离线跑 `scripts/evaluate_m2b1.py`。
5. **上游三处缺陷未修**（详见 `M3_1_IMPLEMENTATION_REPORT.md` §4）：`ActionResult.observation_valid` 默认 False 导致非采集动作被判失败；`record.json` 同帧 observation 与 map_snapshot 差一帧；`map_estimated_coverage` 口径高估。
6. **无并发/性能基准**：多 episode 同时写同一 `memory_root` 未测（当前假设单进程单 episode）；每版快照全量 2.7 M 元素 × 9 数组 ≈ 88 KB（压缩后），扫描尺度放大后需重新评估写盘开销。
7. **无 pytest 覆盖报告**：项目用 `unittest`，没有行覆盖率数字；用例是按行为断言写的，不是按覆盖率补的。

## 7. 复验清单（改任何 `agent_harness/` 文件后）

```powershell
cd D:\isaac\embodied_ai
# 1) 全量单测（必须 254 OK）
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -t . -v
# 2) Isaac 冒烟（必须 instrumented=true 且 steps=1 STOP_BUDGET）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_agent_episode.py --policy fixed --max-steps 1 --label m3_smoke_harness
# 3) 关闭回归（必须 instrumented=false 且 agent_memory 文件数不变）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_agent_episode.py --policy fixed --max-steps 1 --harness off --label m3_smoke_no_harness
# 4) 可选：索引同步
codegraph sync
```

判据：步骤 1 出现 `Ran 254 tests ... OK`；步骤 2/3 的 `map_estimated_coverage / target_surface / accumulated_points` 三字段必须完全相等。
