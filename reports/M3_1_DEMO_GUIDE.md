# M3-1 演示指南：带 Agent Harness 的主动扫描

> 面向现场演示与首次上手。所有命令都在 `D:\isaac\embodied_ai` 下执行。
> 配套文档：`M3_1_ARCHITECTURE.md`（为什么这么分层）、`M3_1_IMPLEMENTATION_REPORT.md`（交付了什么）、`M3_1_TEST_REPORT.md`（验证到什么程度）、`M3_INTERFACE_AUDIT.md`（改造前的接口取证）。

## 0. 准备（约 2 分钟，只需一次）

```powershell
cd D:\isaac\embodied_ai
$env:OMNI_KIT_ACCEPT_EULA='YES'      # 脚本里已 setdefault，手敲 Python 时才必须
Test-Path D:\isaac\sim62\Scripts\python.exe   # 应为 True
```

- **同一时刻只跑一个 Isaac 实例**（16 GB 显存/内存，并行会崩）。
- 想从空白开始看产物：`Remove-Item -Recurse agent_memory`（可选；不删也能跑，manifest 会追加新 episode）。

## 1. 演示 A：带 harness 的 6 步扫描（GUI，约 3 分钟）

**窗口 1（先开，等它挂住不退出）**

```powershell
& D:\isaac\sim62\Scripts\python.exe scripts\live_cloud_viewer.py --npz runs\m3_agent\live\latest_cloud.npz
```

**窗口 2**

```powershell
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_agent_episode.py `
    --policy local_greedy --max-steps 6 --gui --hold-seconds 2 `
    --quality-gate --live-cloud-dir runs\m3_agent\live --label m3_demo
```

- 左窗口 = Isaac 视口（看底盘/机械臂真的动），右窗口 = Open3D 实时点云（按 `1/2/3` 切 RGB/Depth/Normal，`R` 重置，`Q` 退出）。
- 每步约 25 s，主要是物理逐帧推进（底盘几百次 `app.update`、机械臂约 70 帧），**不是** IK 或重建慢。
- 6 步 GUI 后期点云增长变慢是正常的：局部贪心在重复覆盖已有表面（新增表面 760→7），不是丢点。

## 2. 演示 B：headless 冒烟（约 60 s，最快拿到证据）

```powershell
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_agent_episode.py --policy fixed --max-steps 1 --label m3_smoke_harness
```

成功时最后一行是 `M3_AGENT_RESULT {...}`。本机实测（`m3_smoke_harness_20261116_012815`）：

```text
instrumented=true  steps=1  terminated_reason=STOP_BUDGET
counters: map_version=2 decision_step=1 motion_step=1 observation_count=2 valid=2 invalid=0
map: target_surface=1001  target_done=149  target_frontier=852  est_coverage=0.1489
```

## 3. 演示 C：关掉 harness 的回归（约 60 s）

```powershell
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_agent_episode.py --policy fixed --max-steps 1 --harness off --label m3_smoke_no_harness
```

- `m3_harness.json` 里 `enabled=false`、`plugins` 全部 `enabled=false`、`counters=null`、`map_summary=null`。
- `agent_memory/` **不新增任何文件**（实测文件数 11 → 11）。
- 这条路径与 `scripts\run_m2b3_episode.py` 等价：策略、仿真、recorder 都是 M2-B4 原样。

## 4. 现场怎么讲（三句 + 一张表）

1. **信念地图（Belief）** 把"看过哪些表面"从内存里的体素图升级成**有观测史的结构**：每个表面体素记 `obs_count / first_step / last_step / first_obs / last_obs`，再按 6 纵段 × 8 方位扇区 = 48 个区域汇总成 UNKNOWN / UNRESOLVED / COVERED。
2. **三层记忆（Memory）** 把每帧观测、每版地图、Agent 状态落盘，可 resume；产物是纯 JSON + NPZ，能被外部进程直接读。
3. **契约化（Contracts）** 视角提供者、完成判定、工具调用、trace 都走 Protocol + YAML 开关；关掉开关 = 完全等价旧系统。

| 计数器 | 含义 | 什么时候 +1 |
|---|---|---|
| `map_version` | 地图被接受的更新次数 | 一帧观测被 belief 接受 |
| `decision_step` | 策略决策次数 | 每次 `execute()` 前 |
| `motion_step` | 运动/采集动作次数 | `MOVE_TO_VIEW / MOVE_ARM / MOVE_BASE / SCAN` |
| `observation_count` | 实际落盘的观测帧 | `simulation_frame_id` 变化的帧 |

四个计数器**永不混用**：报告里写"6 步"到底指哪一个，必须点名。

## 5. 产物怎么读

```text
agent_memory/
  manifest.json                                  # 所有 episode / 所有地图版本索引
  episodes/<episode_id>/
    agent_state.json                             # 最新 Agent 状态（checkpoint）
    agent_state_log.jsonl                        # 每次观测后的状态快照（一行一个）
    trace.jsonl                                  # append-only 执行 trace
    observations/obs_000001/{meta.json,arrays.npz}
  maps/map_v000002/
    belief_voxels.npz                            # state/dirs/done/obs_count/first_step/last_step/first_obs/last_obs/free_seen
    spec.json                                    # MapSpec（res=0.02, min_dirs=2, min_angle_deg=35, pad=0.2…）
    summary.json                                 # 计数、区域统计、grid（bounds/dims）
    belief_snapshot.json                         # 区域网格 + 观测史 + 指纹
```

实测（冒烟 run）：

| 文件 | 看什么 | 真实值 |
|---|---|---|
| `manifest.json` | `episodes[0].episode_status` / `latest_map_version` | `STOP_BUDGET` / `2` |
| `trace.jsonl` | 6 条事件 | `EPISODE_START → OBSERVATION_CAPTURED → MAP_UPDATED → OBSERVATION_CAPTURED → MAP_UPDATED → EPISODE_END` |
| `agent_state.json` | `episode_status` / `unresolved_regions` | `STOP_BUDGET` / 41 个（+7 UNKNOWN = 48） |
| `maps/map_v000002/summary.json` | `n_surface` / `n_done` / `est_coverage` | 1001 / 149 / 0.1489 |
| `belief_voxels.npz` | `state==2` 计数 | 1001 表面体素、149 已覆盖 |

读代码片段（已验证可直接跑）：

```python
import json
from pathlib import Path
import numpy as np

root = Path(r"D:\isaac\embodied_ai\agent_memory")
ep = root / "episodes" / "m3_smoke_harness_20261116_012815"
state = json.loads((ep / "agent_state.json").read_text(encoding="utf-8"))
trace = [json.loads(l) for l in (ep / "trace.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
print(state["episode_status"], state["observation_count"], len(state["unresolved_regions"]))
print([e["event_type"] for e in trace])

with np.load(root / "maps" / "map_v000002" / "belief_voxels.npz") as a:
    print("surface:", int((a["state"] == 2).sum()), "done:", int(a["done"].sum()))
    print("obs_count>1 的体素:", int((a["obs_count"] > 1).sum()))
```

注意：`est_coverage = n_done / n_surface` 的**分母是已发现表面**，不是 GT 覆盖率。24 步历史实测 0.5683 vs GT visible 0.37382（高估 19 pp），所以报告里不要拿它当覆盖率。

## 6. Agent 工具接口（10 个，统一 `{ok, data, error}`）

| 类型 | 工具 |
|---|---|
| 只读（7） | `get_map_summary` / `list_regions` / `get_region` / `get_observation_history` / `get_agent_state` / `get_last_execution` / `list_candidate_views` |
| 写建议（3，不直接执行） | `propose_view` / `submit_decision` / `export_snapshot` |

- episode 内由 `plugins.build_tools(belief, state, memory, renderer)` 组装，harness 每帧调用。
- 离线只有 `memory` 时，依赖实时对象的工具有意返回 `ok=false` + `error=belief_map_not_available / agent_state_not_available`，**这是预期降级**，不是坏掉。
- 工具永远不改地图、不改策略：`submit_decision` 只写"建议"到状态里，真正执行仍然只走 `runner → simulator.execute()`。

## 7. 故障排查（按概率排序）

1. **只跑了 1 步就停**：`STOP_BUDGET` 是正常终止（`--max-steps 1` 的预算用完），不是失败。
2. **`agent_memory/` 没生成**：检查命令里没有 `--harness off`，以及 `configs/m3_agent.yaml` 的 `enabled: true`。
3. **`m3_harness.json` 里 `enabled=false`**：说明走的是旧路径，检查 `--harness` 参数与 config 是否存在（不存在时脚本会 `SystemExit` 并提示用 `--harness off`）。
4. **产物跑到临时目录**：环境变量 `AGENT_HARNESS_MEMORY_ROOT` 被设了（只有测试该设），`Remove-Item Env:AGENT_HARNESS_MEMORY_ROOT`。
5. **Isaac 窗口闪退/脚本报 `[ERROR]`**：先看是不是演示中手动关了 Isaac 窗口（脚本已检查返回码并显式报错）。Open3D 必须独立进程，不要在 Kit 里起第二个事件循环。

## 8. 一句话结论

M3-1 交付的是**可关可开的观测层**：打开时给每个表面体素记观测史、给 48 个区域记状态、把每帧观测/每版地图/Agent 状态落盘、并用 trace 串起来；关掉时 M2-B4 的扫描行为与产物字节级不变。下一步（M3-2）才是让 agent 真正"用"这些结构做选区与停机决策。
