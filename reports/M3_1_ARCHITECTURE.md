# M3-1 架构设计：Agent Harness 接口层

M3-1 在已验收的 M2-B4 主动扫描栈**旁边**加一层"给外部 agent 用的接口层"。它不改扫描算法、不改 runner、不改记录格式，只做四件事：把仿真器的每一帧变成**可归属、可追溯、可恢复**的观测记忆；把"世界现在是什么状态"变成**可查询**的结构；把"还能问什么、能不能收工"变成**可校验的契约**；把以上全部变成**可以整体关掉**的插件。

整层由 `agent_harness/` 一个顶层包承载，与既有 `m2b/`、`rgbd_recon/` 零文件碰撞。

---

## 1. 边界：这一层是什么、不是什么

| 是 | 不是 |
| --- | --- |
| 观测→记忆的落盘管线（L1/L2/L3 三层） | 扫描策略（仍是 `LocalGreedyNBVPolicy` / `FixedViewPolicy` / TBD 的 VLM 策略） |
| 从地图派生的区域级信念（UNKNOWN/OBSERVED/UNRESOLVED） | 新的 NBV 打分、新的候选池、全局规划器 |
| 外部 agent 的只读查询工具 + 写建议工具 | VLM 调用、网络请求、prompt 工程 |
| 完成状态机的**建议者** | 终止决定者（终止权仍归 `m2b/platform/runner.py`） |
| 崩溃可恢复的 agent 状态（checkpoint + trace） | ICP/SLAM/TSDF 等新几何管线 |

核心判据：**把 `agent_harness/` 整个删掉，M2-B4 的入口脚本与产物必须一字不变。** 这一点由 `tests/test_agent_harness_integration.py::TestHarnessOff` 与"关插件不加任何文件"的断言守着。

---

## 2. 包结构与依赖方向

```
agent_harness/
  contracts.py   ← 冻结的数据契约（dataclass + 枚举 + 3 个 Protocol）
  config.py      ← YAML 配置，默认 enabled: false
  plugins.py     ← 可选模块工厂，禁用时返回 None；项目根/memory 根解析
  harness.py     ← AgentHarness：唯一同时认识所有模块的地方，编排一帧
  adapters.py    ← InstrumentedSimulator：包住既有 simulator 的装饰器
  belief.py      ← 持久信念地图（体素级观测史 + 区域级状态）
  regions.py     ← 区域网格（fuselage / generic 两档 profile）
  memory.py      ← 三层持久记忆的落盘/回读/索引
  state.py       ← Agent State（计数器、位姿引用、终止码映射、checkpoint）
  trace.py       ← append-only 执行 trace（JSONL）
  tools.py       ← Agent 工具接口（只读查询 + 写建议 + 工具清单）
  viewpoint.py   ← 全局视角契约（包装既有 local NBV 候选池，不新建规划器）
  completion.py  ← 完成控制器（只建议、不终止）
```

依赖是**单向**的，任何反向 import 都是设计错误：

```
contracts ← config ← plugins ← harness ← adapters ← scripts/run_m3_agent_episode.py
                       ↖ belief / regions / memory / state / trace / tools / viewpoint / completion
```

- `contracts.py` 只 import `rgbd_recon.transforms`（`Transform`），不 import `m2b.*`，也不 import Isaac Sim / Open3D —— 契约必须能在裸 Python 进程里构造和断言。
- `belief.py` 只**读** `target_env.target`（`VoxelMap` 的 `state/dirs/done/lo/hi/dims/spec`），不写、不调 `update()`。
- `memory.py` / `state.py` / `trace.py` / `completion.py` 不 import `m2b.platform`，避免把 Isaac 依赖链带进记忆层。
- 只有 `adapters.py` 知道仿真器的存在，而且只用鸭子类型（`reset/observation/execute/update/terminated/map_snapshot/execution_snapshot/evaluate` + `target_env`）。

---

## 3. 一帧的完整数据流

`run_scan_episode` 的循环一行都没改。接入点在循环外部：

```
run_scan_episode(simulator=wrapped, policy=policy, ...)
   │
   ├─ simulator.reset(task)                    ← wrapped.reset
   │     ├─ inner.reset(task)                  仿真实体：建图 + 拍 bootstrap 帧 + 融合
   │     ├─ 取 inner.target_env  → new AgentHarness(...)
   │     ├─ harness.start(task)                → trace: EPISODE_START
   │     └─ harness.on_observation(inner.observation())   → obs_000001
   │
   └─ for step in range(max_steps):
         obs      = wrapped.observation()        → inner.observation()   （纯读）
         decision = policy.act(obs)              → 策略仍直接持有原始 simulator
         result   = wrapped.execute(action)      → inner.execute(action)
         │           ├─ harness.advance_decision_step()      （decision_step += 1，含 STOP）
         │           └─ 记录 sim_map_revision_before
         wrapped.update(obs, result)             → inner.update(obs, result)：融合 pending 帧
         │           └─ harness.on_observation(inner.observation(), action_result=result, action=...)
         policy.update(result)
```

`harness.on_observation` 内部的固定顺序（顺序本身是语义的一部分）：

1. 由 observation bundle 构造 `ObservationRecord`（位姿、内参、深度范围、质量、掩码来源）；
2. `memory.save_observation()`：写 L1（`meta.json` + 压缩 `arrays.npz`），回填 artifacts 相对路径；
3. `belief.update_from_observation()`：命中体素 → 更新体素级观测史 → 更新区域状态；返回 `MapUpdateResult`；
4. `map_version` 只有在 `accepted=True` 时 +1（无效帧不动）；
5. `state.record_observation/update_map_reference/update_camera_state/update_robot_state/...`；
6. `trace.append()`：每次观测写 `OBSERVATION_CAPTURED|OBSERVATION_REJECTED`，accepted 时再写 `MAP_UPDATED`；
7. 每 `snapshot_every_n_observations` 帧写一次 L2 全局地图快照；
8. `state.save_checkpoint()`。

episode 结束后入口脚本调一次 `wrapped.finish(termination=..., evaluation=...)`：写最终 L2 快照、按终止码定 `episode_status`、追加 `EPISODE_END`。

**为什么用装饰器而不是改 `isaac_sim.py`**：`IsaacScanSimulator.observation()` 是纯读（读 `_last_sensor` + 实时机器人状态），`update()` 只做 `_fuse_pending()`，融合发生在 `update()` 时刻。因此"融合后再取一次 observation"拿到的正是刚融合的那一帧，无需任何新接口。这条性质是接入的前提，已在 `M3_INTERFACE_AUDIT.md` 的调用链分析中确认。

---

## 4. 四个计数器，永不混用

| 计数器 | 含义 | 谁 +1 | 用途 |
| --- | --- | --- | --- |
| `observation_count` | 收到并记录的帧数（含 bootstrap） | `on_observation` 每次 | L1 目录序号、agent 对话轮次的锚 |
| `valid_observation_count` | 被 belief 接受的帧数 | `accepted=True` | 判断"这段记忆里有多少真数据" |
| `invalid_observation_count` | 被拒绝的帧数 | `accepted=False` | 质量闸/传感器问题的量化 |
| `decision_step` | 已执行的动作数（**含 STOP**） | `execute()` 前 | 把观测挂到"第几次决策"上 |
| `motion_step` | 真正产生了位移的动作数 | `MOVE_TO_VIEW/MOVE_ARM/MOVE_BASE/SCAN` 且 `execution_status=="OK"` | 区分"想了"和"动了" |
| `map_version` | 信念地图的版本号 | 每次整帧被接受 | 快照/查询/决策的并发对齐基准 |

`map_version` 与仿真器自己的 `_map_revision` **不是同一个东西**：前者是 harness 的版本，后者是仿真器的版本。trace 里两个都记（`map_version_*` 与 `detail.sim_map_revision`），但绝不互相赋值——两者的差值本身就是"有多少帧被 harness 拒绝"的证据。

---

## 5. 插件化：一层布尔开关，两条路径

`config.py` 里 `enabled: false` 是唯一默认值。模块生效的条件恒为 `config.enabled and section.enabled`：

```python
def module_enabled(self, name): return bool(self.enabled) and bool(self.section(name).enabled)
```

`plugins.py` 的每个工厂在关闭时返回 `None`，`harness.py` 的每个入口在关闭时立刻返回。因此"插件关闭"有两级，都是零成本：

1. **入口级**：`wrap_if_enabled()` 直接返回原始 simulator，对象图与 M2-B4 完全一致，连一次方法调用都不多；
2. **模块级**：只关某几个 section 时，其余模块照常工作，`AgentHarness` 的每个钩子对 `None` 模块短路。

可单独开关的 7 个模块：`belief_map`、`persistent_memory`、`agent_state`、`observation_builder`、`global_viewpoint`、`completion_controller`、`trace`。
`policy` section 只记录"动作来源"标签（`legacy_greedy|fixed|mock_agent|external_agent`），不改变实际策略——策略仍由入口脚本决定。

---

## 6. 三层记忆

```
<memory_root>/                              # 默认 <repo>/agent_memory（YAML 里必须是相对路径）
├── manifest.json                           # 索引：episodes / 最新 map_version / 更新时间
├── episodes/<episode_id>/
│   ├── observations/<obs_id>/
│   │   ├── meta.json                       # ObservationRecord.as_dict()，artifacts 为相对路径
│   │   └── arrays.npz                      # rgb / depth / target_mask（压缩，深度保持 float32）
│   ├── agent_state.json                    # L3：最新 Agent State 快照（原子写）
│   ├── agent_state_log.jsonl               # L3：每次 checkpoint 追加一行（诊断用）
│   └── trace.jsonl                         # append-only 执行 trace
└── maps/map_v<NNNNNN>/                     # L2：每次快照一个目录
    ├── map.npz                             # 体素三数组 + 体素级观测史 + 网格指纹
    ├── summary.json                        # MapSummary + 网格指纹副本
    └── regions.json                        # 区域状态
```

设计要点：

- **绝对路径禁入落盘内容**，全部相对 `memory_root`；换机器/换目录仍可读。
- **原子写**：先写 `*.tmp` 再 `os.replace`，中断只会留下临时文件，不会留下半截 json。
- **L1 与 L2 不互相解释**：L1 记"这一帧看到了什么"，L2 记"此刻地图是什么"。审计已实测既有 `record.json` 里同一帧的 `coverage_state` 与 `map_snapshot` 不同步（前者动作前、后者融合后），所以两条线各自独立，靠 `map_version` 对齐。
- **resume 不依赖仿真器**：`load_episode()` + `load_global_map()` + `load_latest_checkpoint()` 三件套即可在裸进程里恢复 Agent 状态。
- **地图快照必须带网格指纹**（`res/dims/lo/hi` + spec 9 标量），因为 `VoxelMap` 本身没有序列化能力，且改了 `--map-res` 后旧快照会静默错位。

---

## 7. 区域模型：把"哪里没看够"变成结构

区域不是网格的装饰，而是**外部 agent 唯一能高效阅读的粒度**——体素有几十万，区域只有几十。

- **冻结时机**：第一帧成功融合后，用*已观测表面点*的 bbox 冻结网格边界。不用 GT 边界、不用 config 里的 bounds、之后不再改。
- **fuselage profile**：沿机身纵轴分段 × 绕轴方位角扇区，符合"S3 机身"这一真实任务；`generic` profile：均匀三维网格，给别的物体用。
- **三态**：`UNKNOWN`（区域内尚无表面体素）→ `UNRESOLVED`（有表面体素，但存在未达 `min_dirs` 的体素）→ `OBSERVED`（区域内表面体素全部达标）。
- **`confidence` 恒为 `None`**：M3-1 没有标定过的置信度模型，填数字就是造假。`angular_diversity` 用地图里真实的 26 方向 bitmask 统计，不是估计值。

---

## 8. 完成控制器：只建议，不终止

`runner.py` 是唯一的终止决定者。`ConservativeCompletionController` 的输出是 `CompletionReport(status, stop_allowed, basis, reasons, evidence)`：

- `allow_complete: false`（默认）→ `stop_allowed` 恒为 `False`，`basis` 也如实标注为 `NONE`；
- 即使 `allow_complete: true`，也只在"没有 unknown 区域 + 没有 unresolved 区域 + 未耗尽预算 + 传感器健康"同时成立时才建议 `STOP_COMPLETE`；
- **禁止用 `est_coverage` 当完成度**：它的定义是 `n_done / n_surface`，分母是"已发现表面"，审计实测 24 步 episode 该值 0.5683 而 GT visible 只有 0.37382，高估 19 pp。它最多作为 evidence 出现，且必须注明定义。

---

## 9. GT 隔离

红线：**任何在线决策、任何落盘内容、任何 agent 可查询字段，都不得来自 GT。**

| 允许 | 禁止 |
| --- | --- |
| `observation.sensor.*`（含 `poses.ground_truth` 字段本身不作为状态输入） | `simulator.evaluate()` 的结果进入 belief/tools/completion |
| `target_env.target` 的体素数组 | GT mesh、GT 覆盖率 |
| belief 自己累积的观测史 | 由 GT bbox 划分区域 |

落地手段：`belief` 不持有 `evaluate` 的引用；`tools` 只接 belief/state/memory；`completion` 只读 belief 的 summary/regions；集成测试给假仿真器挂了一个"一访问就抛异常"的 `ground_truth_mesh` 属性，并要求 trace 与 L1 全文不出现 `gt_visible_coverage`。

---

## 10. M3-1 明确不做的事

- 不写新的 NBV 打分/全局规划器（只给 `GlobalViewpointProtocol` 契约 + 包装既有 local 候选池）；
- 不接任何 VLM/网络调用（`DecisionSource.EXTERNAL_AGENT` 与 `ViewDecision` 线路留位，`view_decision_from_wire` 已实现 xyzw→wxyz 的唯一转换点）；
- 不改 `m2b/**` 与 `rgbd_recon/**` 的任何行为语义；
- 不加 ICP/SLAM/TSDF；
- 不为提升覆盖率调参——M3-1 交付的是**接口正确性**，不是覆盖率数字。

---

## 11. 扩展点（M3-2 及以后）

1. **接真 VLM**：实现 `GlobalViewpointProtocol` 的真实 provider（`generate_candidates` 用 belief 的区域摘要 + frontier），用 `validate_view_decision()` 拦非法位姿，把 `DecisionSource.EXTERNAL_AGENT` 写进 trace；
2. **全局区域规划**：把 `regions.py` 的三态喂给一个区域优先级打分器，替代"局部贪心重复覆盖同一片表面"的现状；
3. **观测噪声建模**：`ObservationRecord` 已留 `pose_source` 与 `observation_quality` 字段，可在此接位姿噪声与深度误差传播；
4. **中断恢复实跑**：`memory` 的 resume 能力已在纯 Python 侧验证，下一步接进 Isaac 进程级重跑。
