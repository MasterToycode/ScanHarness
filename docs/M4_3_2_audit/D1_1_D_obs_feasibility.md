# D1.1-D/E 只读审计：Observation 双向关联与 feasibility 三态语义

- 审计对象：`D:\isaac\embodied_ai`，M4-3.2 Stage D1
- 审计性质：**只读**。未运行 Isaac，未修改任何代码，未创建除本文件外的任何文件
- 代码基线：本次审计期间 `agent_harness/scan_loop_v2.py` 正被并发修改（2834 → 2989 行），**本文所有行号均为审计当次快照，引用时请按符号名定位**
- 离线微基准：纯 `numpy/scipy`，直接 import `m2b.nbv.feasibility`，不启动 `SimulationApp`（命令见 §A.2）

---

## 0. 结论摘要

1. **result 侧观测在代码里根本不存在**：`captured_frame`（执行自己产生的那一帧）只活在 `ExecutionResult.detail` 里（`m2b/platform/isaac_sim.py:1304`、`:1382`，`agent_harness/motion_wiring.py:426` 透传），从未被铸成任何 ID；`step_recorder.py:1178-1180` 把 **basis** 观测 ID 写进 `motion/execution.json`，字段名却叫 `observation_id`，注释还写着 "basis frame the decision was made against"。全库 `basis_observation_id|result_observation_id` grep = **0 命中**，这两个名字是待设计的新字段，不是既有字段。
2. **`scan_context_bridge.py:106-107` 是 P0 级错绑**：`ObservationRef.observation_id = meta["snapshot_id"]`、`simulation_frame_id = meta["decision_step"]`，即"快照版本号当观测 ID、决策步号当仿真帧号"。它能过校验只是因为 `vlm_contracts.py:451-452` 只查非空字符串；改成 `null` 必须同步改这条校验器，否则一改就红。
3. **三态在 Validator 处分得清，在终止处混掉了**：`decisions.py:596-613` 明确区分 `False→candidate_infeasible` 与 `None→feasibility_not_checked`（D1 已用 16 例锁住，Null≠False 成立）；但 `scan_loop_v2.py:1916-1930` 把两者塞进同一个 `feasibility_block` 集合，只要 `_feasible_count(pool)==0` 就终止成 `STOP_BLOCKED` + `no_feasible_candidate: every candidate in the pool is infeasible or not feasibility-checked`——**"没验证"被写成了"不可行"**。
4. **可见集 ≠ 检查集（新发现，且比 null 本身更致命）**：检查按 fair_order 走（`candidates.py:636-654`），快照按 pool order 取前 48（`world/snapshot.py:1192-1231`，截断在 `:1217`），两套顺序不同 → 12 步真实 run 里，策略看到的 48 个候选中每步有 **0–5 个 `null`**（合计 22 个），同时有 **13 个已判 `true` 的候选被挤出可见窗口**。也就是说策略既看见了"没查过的"，也看不见"查过能飞的"。
5. **修 null 语义不必先加预算**：48 次检查实测 2.4 s（step0）～9.6 s（step8），72 次（全查）9.0 s～10.4 s，即 +0.9～6.3 s/步、占一个 ~50 s 决策步的 2%～13%；而未检查的 24 个候选在无环境遮挡的微基准里 **18/24 与 24/24 是运动学可行的**（上界）。真正零成本的修复是**让检查顺序覆盖可见窗口**（见 §4.3 方案 B）：可见集里 `null` 归零，fair_budget 的轮转语义还能保住。

---

## 1. Observation 双向关联

### 1.1 现存 ID 命名空间全景

同一个 step 目录里同时存在 **6 套** ID，语义不同、格式不同、可读性不同：

| # | 命名空间 | 生成点 | 形态（实测） | 语义 |
|---|---|---|---|---|
| A | harness belief 观测计数 | `scan_loop_v2.py:1618` `harness._last_observation_id` | `obs_000001` | M3-1 时代的**知识计数**，与传感器帧无绑定 |
| B | recorder 观测 ID | `recording/ids.py:83-86` | `obs_<tag>_s0000_f000000` | `_rec_begin` 铸的 basis 身份（**ID 内嵌 step**） |
| C | recorder 帧 ID | `recording/ids.py:88-89` | `frm_000000` | 纯帧号，可跨 step 复用 |
| D | session 快照 ID | `recording/ids.py:65-66` **但实测不是它** | `snap_s0001_map0002_c0001_p0002_r0002` | 版本化快照身份（map/coverage/patch/reliability 四版本编进去） |
| E | 执行 ID | `recording/ids.py:91` + `step_recorder.py:1184-1189` | `exe_<tag>_<run>_s0000_00` | 每次尝试一条 |
| F | 决策 ID | `recording/ids.py:68/73` | `dec_<tag>_<run>_s0000_a00` | attempt 级 |

**要点**：`ids.py:65-66` 的 `snapshot_id(step, map_version)` 与实测 D 的形态不一致 → 说明 `snapshot_id` 现在由 `world/snapshot.py` 侧自己的 versioning 生成，`ids.snapshot_id` 已经是**死代码或旁路**（P3，需在改 ID 体系前裁定归属）。这一点直接解释 `scan_context_bridge.py:106` 为什么会把 snapshot 版本串塞进 `observation_id` 字段——两个 ID 域从来没有在类型层面分开过（都是 `str`）。

另一个混合现场：`candidates/candidates_s0000.json` 里 `pool.observation_id = "obs_000001"`（A 域，`viewpoint_manager.py:156/230/251`），而同一个 episode 的 `execution_results/*.json` 里 `observation_id = "obs_<tag>_s0000_f000000"`（B 域）。**同一份实验数据、同一字段名、两个 ID 体系**（见 §1.4 混用点 M-09）。

### 1.2 basis 侧：真实来源与四个缺陷

basis（"这个决策基于哪一帧观测"）的唯一真实来源是 `_rec_begin`：

```text
scan_loop_v2.py:589-641  _rec_begin(step, observation, world_state, snapshot_dict, map_before)
  :599-603  frame_id = sensor.simulation_frame_id or snapshot.metadata.frame_id or 0
  :604-605  fresh = (self._last_basis_frame is None) or (frame_id != self._last_basis_frame)
  :606-609  self._prepared_ids = {"frame_id", "observation_fresh"}
  :610-611  if self.recorder is None: return          # ← 直接返回，_prepared_ids 里没有 ID
  :621-623  observation_id = ids.observation_id(step, frame_id)
  :624      self._prepared_ids["observation_id"] = observation_id
  :627-632  handle.record_observation(sensor, observation_id=..., frame_id=..., sensor_frame=...)
```

缺陷（按严重度）：

| 编号 | 位置 | 问题 | 影响 |
|---|---|---|---|
| O-01 P1 | `:610-611` | recorder 关闭时直接 return，`_prepared_ids` 里**没有** `observation_id` 键 | 下游一律 `.get("observation_id") → None`，但**没有原因码**，无法区分"关录制"与"没有观测" |
| O-02 P1 | `:621-623` | 无论 `fresh` 与否都铸新 ID（ID 内嵌 step） | 同一物理帧被重复命名：若 step k 与 k+1 共用 frame N，则 `obs_..s000k_f00000N` 与 `obs_..s000(k+1)_f00000N` 并存，**同一帧两个 ID**；`step_recorder.py:477-479` 的重复检查只在同 step 内生效，抓不到 |
| O-03 P2 | `:604-605` | `fresh` 只比较相邻两帧，且从不上行 | `stale` 语义只落 `observation_fresh` 布尔，**不进入 ID/终止/证据**；存档 **301** 条执行记录里 `observation_fresh=false` 出现 **0 次**，该分支**从未被执行**，等于没测 |
| O-04 P2 | `:627-632` | `record_observation` 只收 sensor 帧，**不收 `observation_valid` / `invalid_reason` / `target_valid_pixels`** | 观测有效性没有落到 recorder；`SensorFrame` 明明有这些字段（`m2b/platform/observation.py:62-67`：`target_valid_pixels` / `observation_valid` / `invalid_reason` / `target_mask_source`） |

### 1.3 result 侧：真实来源、三重丢失

result（"这次执行自己产生了哪一帧观测"）的真实来源只有一条链：

```text
m2b/platform/isaac_sim.py:1303-1305   MOVE_TO_VIEW 执行尾
    sensor = self._capture(...)
    detail["captured_frame"] = int(sensor.simulation_frame_id)
    status  = "OK" if sensor.observation_valid else "INVALID_OBSERVATION"
m2b/platform/isaac_sim.py:1382        CAPTURE_RGBD 同构（detail 只有 captured_frame）
motion_wiring.py:344 (def execute)      IsaacMotionBackend.execute 的 detail 组装段 :425-545
    :426  result_detail = dict(result.detail)        # captured_frame 透传
    :497  detail["observation_valid"] = getattr(result, "observation_valid", False)
    :502  detail["honest_failures"] = ...
    :406-420  异常路径 → ExecutionResult(status="failed", detail={backend,action_id,exception,attempt})
              # ← 无 captured_frame、无 observation_valid
motion_backend.py:284-289             infeasible → status="aborted"，同样无 captured_frame
```

三重丢失：

1. **没有 ID**：`captured_frame` 是整数帧号，不是 recorder 的 `obs_...` ID；那一刻 recorder 也没写观测记录（`record_observation` 只在下一步 `_rec_begin` 才调）。
2. **只存在于 detail**：`ExecutionResult` 无 `as_dict`（`motion_backend.py`），所以 `step_recorder.py:1169` 的 `_to_jsonable(execution)` 落到 `:129` 的 `str(value)`，`steps/step_NNNN/motion/execution.json` 里 `execution` 字段是**Python repr 字符串**（实测：单引号 dict，含 `captured_frame=1`、`observation_valid=True`）——机器可读性为零。
3. **与 basis 混写**：`_rec_motion`（`scan_loop_v2.py:684-702`）把 basis 的 `observation_id` 传给 `record_motion`，`step_recorder.py:1177-1180` 原样写到 `motion/execution.json`：

```text
step_recorder.py:1177-1180
    doc["observation_id"] = str(observation_id)      # ← 其实是 basis
    doc["observation_fresh"] = bool(observation_fresh)
```

实测证据（`runs/m3_2_2/scan_session/run_d1_smokeB2_on_20261122_213442/.../steps/step_0000/`）：`motion/execution.json` 顶层键 = `decision_id, decision_id_origin, execution(repr), execution_id, observation_fresh, observation_id, step`，其中 `observation_id = obs_<tag>_s0000_f000000`（basis），`execution` repr 里 `captured_frame=1`（result）。**两个语义被压进一条记录、一个字段名。**

**好消息**：result 侧数据其实**已经结构化地存在**于 session 侧。实测 `execution_results/exe_..._s0000_00.json`：

```json
"execution": { "status": "executed_ok", ...,
  "execution": { "status": "ok", "detail": { "captured_frame": 1, "observation_valid": true,
                                             "honest_failures": [], "execution_status": "OK" } } }
```

即 `execution_payload["execution"]["detail"]["captured_frame"]` **无需新增任何采集代码**就能拿到 result 帧号与有效性。存档全量统计（`runs/m3_2_2/scan_session/**` + `runs/m4_2_2a/sessions/**`，可解析 **301** 条执行记录）：`279` 条有 `captured_frame`、**`22` 条没有**（`status=execution_failed` 的失败路径，`NO_CAPTURE` 分支有真实样本）；而 **`observation_valid` 只有 `True`（279/279），`False` 一次都没出现过** → `CAPTURE_INVALID` 分支至今**纯合成**、无真实样本（见 O-03 同类问题）。

### 1.4 混用点清单

| 编号 | 严重度 | 位置 | 现状 | 应然 |
|---|---|---|---|---|
| M-01 | **P0** | `scan_context_bridge.py:106` | `observation_id = meta["snapshot_id"]` | 读 `basis_observation_id`；缺失则 `None` + 原因码 |
| M-02 | **P0** | `scan_context_bridge.py:107` | `simulation_frame_id = meta["decision_step"]` | 读 `frame_id`（recorder 域）或 `basis_frame_id` |
| M-03 | P1 | `vlm_contracts.py:451-452` | 只校验 `observation.observation_id` 非空 | 允许 `None`，但要求 `unavailable_reason` 属于枚举 |
| M-04 | P1 | `world/session.py:93-105` + `:459-513` | `_LINK_KEYS` 只有单一 `observation_id`；`append_step_link` **按 step 整行重写**（`observation_id: None if None`） | 拆 `basis_observation_id` / `result_observation_id`；append 改为**合并**语义（保旧非空值） |
| M-05 | P1 | `scan_loop_v2.py:2423-2432` | 执行前安全门停止的那次 `append_step_link` **不传 `observation_id`** → 该 step 的 link 被重写成 `observation_id=None`，D1 已接的 basis 关联在**终止那一步丢掉** | 同上（合并语义）；或该调用补齐 `observation_id=self._prepared_ids.get("observation_id")` |
| M-05b | 记录（非缺陷） | `scan_loop_v2.py:1129-1184` | `_session_persist_snapshot` **不写 step link**（只写 snapshot/candidates/metrics），所以不存在"首次写入清空 obs id"的路径；真正的 clobber 只有 M-05 一处 | `observation_id` 只在 `_session_persist_decision`(`:1245`) 与 `_session_persist_execution`(`:1297`) 落 link；第二次 `_session_persist_decision`(`:2580`，不传 obs id) 因 `:1203-1204` 的 `_session_decision_ids` 去重而 early-return，**不构成 clobber**（但语义脆弱：任何新增的 `append_step_link` 调用都必须全量传字段，否则就是下一个 M-05） |
| M-06 | P1 | `step_recorder.py:1169` + `:129` | `ExecutionResult` 无 `as_dict` → `str(value)` 落盘 | `ExecutionResult` 补 `as_dict()`（或 `dataclasses.asdict`），`motion/execution.json` 写结构体 |
| M-07 | P2 | `scan_loop_v2.py:690-697` → `step_recorder.py:1131-1199` | `record_motion(..., ik=getattr(outcome,"execution",None))`：`ik` 参数收的是 **execution 对象**，落盘后 `plan.json`/`execution.json` 的 `ik` 键永远不是 IK 结果 | 传真实 IK 结果（`outcome.execution.detail["arm_ik"]`）或删掉该参数 |
| M-08 | P2 | `scan_context_bridge.py:108/113/115/116` | `depth_artifact` 给可视化 PNG；`valid_target_pixels=None`；`invalid_reason=None`；`pose_source="robot_fk"`（契约默认 `sim_actual_fk`） | 从 `SensorFrame` 取真值：`m2b/platform/observation.py:62-67` 的 `target_valid_pixels / observation_valid / invalid_reason / target_mask_source`；`pose_source` 由 `poses.mapping` 的实际来源决定 |
| M-09 | P2 | `viewpoint_manager.py:156/230/251` → `candidates_s*.json` 的 `pool.observation_id` | 塞的是 harness 域 `obs_000001` | 换名为 `belief_observation_id`，别叫 `observation_id` |
| M-10 | P2 | `scan_loop_v2.py:1618` | `harness._last_observation_id`（私有属性跨层抓取） | 走公开字段/契约 |
| M-11 | P3 | `scan_context_bridge.py:105-117` 全块 | 只拿得到 `meta` / `sensor_state` 两个 dict | 让 bridge 持有 `SensorFrame`（或快照里的有效性段），否则 M-08 无解 |
| M-12 | P1（证据缺口） | `run_stageC_r5_2_12step_.../manifest.json` 全部 12 条 link | `observation_id` **全部为 `None`**——D1 的 link 接线是在 smoke 之后才完成的（smoke 3/3 非空、stage C 12/12 空） | 历史 run 里"某步基于哪一帧"**无法回答**；下游凡是把 `observation_id` 当必填的都已在吃 null。新字段必须容忍历史 null，且报告不得声称历史 run 有 basis 关联 |

消费者影响面（改字段前必须同步）：

- `executor.py:587`（`_write` 把 `context.observation.observation_id` 写进 decision log）→ v2 路径（mock_vlm）的 `decisions/*.json` 实测**没有** `context` 键，所以 M-01 的错绑目前主要污染 legacy 路径
- `vlm_contracts.py:451`（`validate_context` 只查非空，见 M-03）、`scan_loop.py:508`（legacy 循环把该 ID 写进 trace）
- `scan_loop_v2.py:1085-1094` `_guard_report` → StopGuard（`stop_guard.evaluate(context, ..., feasible_candidate_count=self._feasible_count(pool))`）：**错的 obs ID 与"只数 True"的可行数同时进入 StopGuard**，是 F-01/F-03 的上游
- `policies_v2.py:481,485`：只 import 并调用 `snapshot_to_scan_context`，**自己不读 `.observation`**（改字段不会直接影响它，但会经 `legacy_decision_to_v2` 间接影响）

### 1.5 独立字段设计（最小改动方案）

**字段（session link + StepRecordV2 + recorder 三处同名）**

| 字段 | 类型 | 语义 | 何时为 null |
|---|---|---|---|
| `basis_observation_id` | `str \| None` | 决策所依据的观测身份（B 域 `obs_...`） | 录制关闭 / 帧号缺失 |
| `basis_observation_valid` | `bool \| None` | 该 basis 帧本身是否有效观测 | 未记录（保持 `None`，**不要**用 fresh 推断） |
| `basis_frame_id` | `int \| None` | 帧号（原 `frame_id`） | 同上 |
| `basis_frame_reused` | `bool` | 与上一步共用同一帧（原 `observation_fresh` 取反） | — |
| `basis_unavailable_reason` | `str \| None` | 见 §1.6 枚举 | 有 ID 时为 `None` |
| `result_observation_id` | `str \| None` | 执行自己产生的观测身份 | 无捕获 / 捕获无效 / 丢弃 |
| `result_observation_kind` | `str \| None` | `recorder_obs` / `captured_frame_proxy` | 无 result 时 `None` |
| `result_unavailable_reason` | `str \| None` | 见 §1.6 枚举 | 有 ID 时为 `None` |

**result ID 的两条合法路径（推荐同时支持，按可得性择一，绝不伪造）**

1. `captured_frame_proxy`（即时可得）：在 `_session_persist_execution` 就地铸
   `cap_<tag>_s<step:04d>_f<frame:06d>`（新增 `ids.captured_observation_id(step, frame)`，放 `ids.py:83-86` 旁边）。
   代价：0 行采集改动，数据已在 payload 里。
2. `recorder_obs`（权威）：下一步 `_rec_begin` 为同一帧铸出 `obs_...` 后回填
   把 `result_observation_id` 升级为 recorder ID、`result_observation_kind="recorder_obs"`，
   proxy 保留在 `result_observation_proxy_id`，并加 `resolves_to` 指向 recorder ID（可追溯，不丢信息）。
   实现要点：`_prepared_ids` 增加 `last_captured_frame`（上一步的 `detail.captured_frame`）；
   `_rec_begin` 里 `if last_captured_frame is not None and frame_id == last_captured_frame:` 才回填（时序不变式：step k 的 result 帧 == step k+1 的 basis 帧，实测 **13/13** 对可用样本成立：D1 smoke 2/2、12 步 run 11/11）。
   回填走 `append_step_link(step=k)`（已有 upsert 语义，`session.py:502-505`），**但必须先把 append 改成合并语义**（M-04），否则回填会把 basis 清空。

**写入点（3 处 + 1 处合并修复）**

| 写入点 | 现有位置 | 动作 |
|---|---|---|
| basis 铸造 | `scan_loop_v2.py:621-624` | `_prepared_ids` 增加 `basis_observation_id / basis_frame_id / basis_frame_reused / basis_observation_valid / basis_unavailable_reason` |
| basis 落盘 | `:1987-2001`（StepRecordV2）、`:692-697`（record_motion）、`:1985/2203/2269`（persist_decision）、`:2508/2597`（persist_execution） | 统一改传新字段名；`record_motion` 收 `basis_observation_id`（改字段名，不改值来源） |
| result 落盘 | `:2558-2599` `_session_persist_execution` | 从 `execution_payload["execution"]["detail"]` 取 `captured_frame` / `observation_valid`，铸 proxy ID，写 link + `record_execution` payload |
| link 合并 | `session.py:459-513` | `append_step_link` 对**未显式传入**的键保留上一次的值；或所有 call site 强制全量传（前者更安全）。**现状反例已存在**：`scan_loop_v2.py:2423-2432` 的 `append_step_link` 漏传 `observation_id`，安全门停止那一步的 basis 关联被抹成 `None`（M-05） |

`_LINK_KEYS`（`session.py:93-105`）新增上述键；`integrity.py:375` / `:954-961` 的既有 `observation_id` 检查保持不变，新键**缺失时视为 `None`、不得判 INCOMPLETE**（否则全部历史 session 立刻 INCOMPLETE）。

### 1.6 "无有效观测 → null + 原因码" 判定

**枚举（新增，放 `agent_harness/recording/schema.py` 或 `ids.py` 旁的常量块）**

```text
BASIS_UNAVAILABLE_REASONS = {
  "RECORDER_DISABLED",     # 录制关闭（_rec_begin 提前 return）
  "NO_FRAME_ID",           # sensor.simulation_frame_id 与 metadata.frame_id 都缺失
  "RECORD_FAILED",         # record_observation 抛异常（:639-640 已捕获）
}
RESULT_UNAVAILABLE_REASONS = {
  "RECORDER_DISABLED",
  "ACTION_HAS_NO_CAPTURE", # STOP / EXPAND_CANDIDATES / 纯 MOVE_BASE（无 capture）
  "NO_CAPTURE",            # 执行 failed / aborted / infeasible → detail 无 captured_frame
  "CAPTURE_INVALID",       # 有 captured_frame 但 observation_valid=False
  "CAPTURE_DISCARDED",     # 安全门丢弃 pending capture（:2472-2480 safety_gate）
  "FUSION_FAILED",         # 捕获成功但 simulator.update 失败（:2639-2644）；ID 仍存在，用 kind 标记而非 null
}
```

**判定伪代码（result 侧）**

```text
def resolve_result_observation(step, outcome, recording_on) -> (id|None, kind|None, reason|None):
    if not recording_on:                                   return None, None, "RECORDER_DISABLED"
    action_kind = outcome.record["decision"]["action"]
    if action_kind not in CAPTURING_ACTIONS:               return None, None, "ACTION_HAS_NO_CAPTURE"
    detail = outcome.record.get("execution", {}).get("detail") or {}
    if "captured_frame" not in detail:                     return None, None, "NO_CAPTURE"
    frame = int(detail["captured_frame"])
    if detail.get("observation_valid") is False:           return None, None, "CAPTURE_INVALID"
    if detail.get("safety_gate_discarded"):                return None, None, "CAPTURE_DISCARDED"
    proxy = ids.captured_observation_id(step, frame)       # cap_<tag>_s<step>_f<frame>
    return proxy, "captured_frame_proxy", None
```

**basis 侧**

```text
def resolve_basis_observation(step, frame_id, recording_on, record_ok) -> (id|None, reason|None, reused):
    if not recording_on:    return None, "RECORDER_DISABLED", False
    if frame_id is None:    return None, "NO_FRAME_ID", False
    if not record_ok:       return None, "RECORD_FAILED", False
    if frame_id == last_frame:  return first_id_for_that_frame, None, True   # 复用首个 ID，见 O-02
    return ids.observation_id(step, frame_id), None, False
```

**硬规则（必须写进契约）**

1. `null` 只能配一个**枚举内的**原因码；`reason is None and id is None` 是非法的（应被校验器拒绝）。
2. `null` **不得**参与任何"可行性/有效性"判定的负向结论——它只表示"未知"。
3. `result_observation_kind == "captured_frame_proxy"` 时，ID 可被追溯但**不是** recorder 观测记录，读端不得当作"有传感器落盘"。
4. 同一帧两次记录（O-02）必须在 `basis_frame_reused=true` 时指回**同一个** ID；不得每次新铸。

---

## 2. Feasibility 三态

### 2.1 三态的产生位置

```text
agent_harness/candidates.py:656-719
  :670  reason = "not_checked_budget"          # ← 初值就是"预算"
  :675  if checked < cfg.max_feasibility_checks and chain is not None and current_q is not None:
  :685-687  world_from_base = seed.base_pose（可选 .compose(base_from_arm)）
  :691-699  with env_occluders(target_map, env_map) as check_map:  verdict = check_candidate(...)
  :702-703  feasible = bool(verdict.ok);  reason = str(verdict.reason)
  :704-715  再叠 A* 路径：path_unreachable / path_endpoint_far
  :716-717  仅 feasible 时算 motion_cost
  :718-719  else: feasible = None            # ← 三态的 null，且 reason 仍是 not_checked_budget
```

配置（`candidates.py:103-177`）：`max_candidates=72`（`:138`）、`max_feasibility_checks=48`（`:143`）、`fair_feasibility_budget=True`（`:174`）、`quality_aware_ranking=True`（`:177`）、`standoff_candidates_m=(0.45,0.60)`（`:121`）。
检查预算分配（`:636-654`）：`quota = max(2, 48 // n_sources)`，按 source 轮转（`SOURCE_PRIORITY, -gain, id`），超 quota 的整块 append → **检查顺序 = fair_order**。
池顺序（`:757-764` 质量重排 + `:812` `_interleave_by_source`）→ **池顺序 ≠ 检查顺序**（这是 §2.3 的根因）。

三态投影到快照：`world/snapshot.py:1233-1293` `_candidate_view` 每候选输出 `motion_feasibility{feasible, reason, collision_status}`（`:1271-1275`）+ 顶层 `feasible` / `feasibility_reason`（`:1276-1277`）——**三态在两处原样保留**（`None if feasible is None else bool(feasible)`），`collision_status` 由 `viewpoint_manager.py:383-390` 按三态映射：`True→"path_and_ik_feasible"`、`False→"rejected"`、`None→"not_checked"`。快照候选数上限 48（`snapshot.py:568-570`），`_candidate_segment`（`snapshot.py:1192-1231`）取 `raw[: self.max_candidates]`（`:1217`，注释 "pool order preserved" 在 `:1222`）。
（顺带一个措辞问题：`"path_and_ik_feasible"` 读起来像"完整轨迹已验证"，但 `viewpoint_manager.py:11` 的模块 docstring 自己写着 "never claimed as a full trajectory check"，叠加 F-07 的 `fk_frames` 缺失，这个标签属于**过度承诺**，建议改成 `"ik_and_clearance_ok"`。）

**原因码混淆（P1）**：`chain is None` 或 `current_q is None`（无 IK 能力）时走 `else` 分支，`feasible=None` 但 `reason` 仍是 `not_checked_budget` → 读端无法区分"没预算"与"没能力"，而这两者的补救动作完全不同（前者补查、后者补数据）。

### 2.2 真实数量（逐 step 实测）

数据源：`runs/.../stageC_r5_2_12step_20261122_135234/.../candidates/candidates_s0000..0011.json`（12 步，全部 `executed_ok`）与 `runs/.../d1_smokeB2_on_20261122_213442`（3 步）。每步 `pool` 72 个候选、`diagnostics.feasibility_checks=48`、`unchecked_count=24`。

| step | pool 72: true/false/**null** | 可见 48: true/false/**null** | 被挤出的 true | 可见 null 占比 |
|---|---|---|---|---|
| s00 | 39 / 9 / **24** | 36 / 8 / **4** | 3 | 8.3% |
| s01 | 35 / 13 / **24** | 31 / 12 / **5** | 4 | 10.4% |
| s02 | 40 / 8 / **24** | 40 / 6 / **2** | 0 | 4.2% |
| s03 | 34 / 14 / **24** | 34 / 14 / **0** | 0 | 0% |
| s04 | 36 / 12 / **24** | 36 / 11 / **1** | 0 | 2.1% |
| s05 | 33 / 15 / **24** | 33 / 14 / **1** | 0 | 2.1% |
| s06 | 31 / 17 / **24** | 30 / 17 / **1** | 1 | 2.1% |
| s07 | 36 / 12 / **24** | 35 / 11 / **2** | 1 | 4.2% |
| s08 | 33 / 15 / **24** | 33 / 15 / **0** | 0 | 0% |
| s09 | 34 / 14 / **24** | 31 / 14 / **3** | 3 | 6.3% |
| s10 | 30 / 18 / **24** | 29 / 18 / **1** | 1 | 2.1% |
| s11 | 30 / 18 / **24** | 30 / 16 / **2** | 0 | 4.2% |
| **合计** | null 恒 288 | **null 22** | **13** | 均值 3.8% |

D1 B2 smoke 三步同源（`s00 39/9/24`、`s01 35/13/24`、`s02 34/14/24`；可见 36/8/**4**、31/12/**5**、34/14/**0**），与 12 步 run 前两步逐值相同 → 数字可复现。

**来源分解**（`diagnostics`，s00）：`by_source` = direction_gap 8 / frontier_expand 8 / reliability_review 34 / under_sampled_fill 22；`feasibility_reasons` = `ok 39`、`camera_too_close 8`、`ik_failed 1`、`not_checked_budget 24`；`by_provenance` = evidence_geometry 32 / legacy_pool 40。
**哪些被检查**：`checks=48` 全是 fair_order 前 48；`null 24` 一律是 fair_order 尾部（含 `gc_pool_m2b1_overview_*`、`gc_pool_m2b1_section_*`、`gc_und_p_*`、`gc_rel_p_*` 等），**未检查 ≠ 不可行**：微基准（无环境遮挡）显示这 24 个里 s00 有 **18 个 `ok`**（4 `ik_failed`、2 `arm_motion_too_large`），s08 有 **24/24 `ok`**。

### 2.3 可见集 ≠ 检查集（新发现，P1）

三条独立机制叠加：

1. **检查顺序** = fair_order（source 轮转），**可见顺序** = pool order（`_interleave_by_source` 后取前 48）。
2. 快照硬截断 48，池 72 → 24 个永远不可见；其中**已判 `true` 的**每步被埋 0–4 个，12 步累计 **13** 个。
3. 策略只看可见 48（`policies_v2.py:97` `_feasible()` = `feasible is True`），所以它对可见的 `null` 无解：

- 12 步里 **22 个可见候选是 `null`**（每步 0–5），reason 全 `not_checked_budget`；
- 真实 VLM 已经把这件事踩出来了：`docs/M4_2_1_E4_VLM_DECISION_REPORT.md:175` 记录 104 份 decision 中 **"unchecked" 出现 43 次**，模型反复因 `feasible=null` 拒绝 `direction_gap` 候选；
- 反过来，**13 个 `true` 候选**在 12 步里从未进入策略视野（s00:3、s01:4、s06:1、s07:1、s09:3、s10:1，其余 0）。

结论：`null` 的危害不在"Candidate 没被检查"，而在"**没被检查的 Candidate 出现在策略的选项里，同时被检查好的掉出了窗口**"。只修 `null` 的语义、不修可见/检查错位，仍然是"策略看见假选项"。

### 2.4 检查成本（离线微基准，未跑 Isaac）

环境：本机，`D:\isaac\sim62\Scripts\python.exe`，纯 numpy/scipy；map 取真实 `reconstruction/map_before.npz`（re-target 成 `VoxelMap`），`current_q` 取同 step `robot/robot.json` 的 `arm.joint_positions_rad`，候选位姿取 `candidates_s*.json`；**未启用 env_occluders**（环境体素没落盘，见下）。`check_candidate` 单次调用即 `m2b/nbv/feasibility.py:49-97` 全流程（IK + 关节增量 + 腕点净空 + 粗臂点）。

| 指标 | s00（surface 760） | s08（surface 3022） |
|---|---|---|
| 未检查 24 个：mean / median / p90 / max | 77.1 / 12.0 / 355.1 / 410.5 ms | — |
| 已检查 24 个：mean / median / p90 / max | 69.0 / 23.5 / 72.9 / **1037.0** ms | — |
| **48 次检查总耗时（实测求和）** | **2.42 s** | **9.56 s** |
| 追加 24 次（=> 全查 72）总耗时 | 8.74 s（+6.33 s） | 10.43 s（+0.87 s） |
| 其中 `_surface_tree` 重建（每候选一次，`feasibility.py:81`） | 1.4 ms × 48 ≈ 76 ms | 2.0 ms × 48 ≈ 95 ms |

`_surface_tree` 随地图增长：step0/4/8/11 的 surface 体素 760 / 2273 / 3022 / 3464，重建 1.59 / 1.71 / 1.98 / 2.25 ms → 每步 76–108 ms（占检查总时 **2–3%**，可顺手 hoist）。
**成本结构**：耗时被 IK 失败主导（`rgbd_recon/robot/ik.py:65-112`，`least_squares` `max_nfev=400`，`xtol=ftol=gtol=1e-12`）；成功的候选 median 只有 12 ms，失败的能到 1.0 s。所以"多查 24 个"的代价**取决于这 24 个里有多少会 IK 失败**：s00 的 24 个含 4 个 `ik_failed` → +6.3 s；s08 的 24 个全 `ok` → +0.87 s。
**参考尺度**：M2-B4 每步 ~25 s（物理推进为主）；`docs/M4_3_2_R1_R4_PERFORMANCE_REPORT.md:14` 约 50 s/decision step。即 48 次检查占 5%–19%，全查 17%–21%。

**离线可复现性缺口（P1 审计发现）**：`check_candidate` 在 `env_occluders(target_map, env_map)` 里跑（`candidates.py:691`），而 `env_occluders`（`m2b/nbv/target_nbv.py:64-97`）**临时**把 env 表面并进 target，`finally` 精确还原（`:94-96`）→ 环境遮挡**不落在任何 map 快照里**，`steps/step_NNNN/environment/` 只有 `environment.json`（1975 B 摘要），没有体素网格。后果：**`camera_too_close` 的判定在离线永远无法复算**。实测校验：用无遮挡 map 重跑已检查的 48 个，s00 与记录一致 31/48、s08 一致 36/48；不一致全部落在 `camera_too_close`(8/7 条) 与 2–4 条 `arm_motion_too_large`/`ik_failed` 边界 → **不是随机噪声，而是缺 env 遮挡 + 可能的 `current_q` 取值差异**。

### 2.5 三态在终止/守卫处的混用

| 编号 | 严重度 | 位置 | 现状 | 应然 |
|---|---|---|---|---|
| F-01 | **P0** | `scan_loop_v2.py:1916-1930` | `feasibility_block = {candidate_infeasible, no_feasible_candidate_for_revisit, feasibility_not_checked} & codes`；`self._feasible_count(pool)==0` 即终止 | 分三态；`null` 存在时不得断言 "no feasible candidate"（现文案自己都写了 "infeasible **or not feasibility-checked**"） |
| F-02 | P1 | `scan_loop_v2.py:786-790` `_feasible_count` | 只数 `True`，不区分 false/null | 改为 `feasibility_census(pool)` 返回五元组，保留 `_feasible_count` 作薄封装（兼容 1370 测试） |
| F-03 | P1 | `stop_guard.py:311-320` + `scan_loop_v2.py:1073+`/`2453` | `no_feasible_candidates or feasible <= 0` → `STOP_NO_FEASIBLE_VIEW` | 仅当 census 判定 `NO_FEASIBLE_CANDIDATE` 才给该码；含 null 时给 `FEASIBILITY_UNRESOLVED` |
| F-04 | P1 | `candidates.py:670` + `:718-719` | `chain/current_q` 缺失也报 `not_checked_budget` | 单独 `checker_unavailable` 码（区分"没预算"与"没能力"） |
| F-05 | P1 | `scan_loop_v2.py:1921` | 全局 census 用 **pool 72**，而策略只看到 48 | 终止判定应与"策略可见集"同population，或同时输出 visible/pool 两份 census |
| F-06 | P2 | `decisions.py:596-613` | 已正确区分 `False`/`not True` | 保持；新增终止侧用例把这条语义钉死（见 §5） |
| F-07 | P2 | `m2b/nbv/feasibility.py:100-110` | `_coarse_arm_points` 调 `chain.fk_frames(q)`，而 `UrdfChain` 无此方法（`rgbd_recon/robot/urdf_chain.py` 只有 `fk_matrix/fk/load_ur10e_chain`）→ **恒 `AttributeError` 退化成单腕点**，机身-臂碰撞等于没查 | 与本文同源发现见 `docs/M3_2_BATCH2_1_AUDIT.md:82`，至今未修；三态语义里 `body_check=True` 因此**名不副实**，任何"已验证无碰撞"的措辞都不可用 |

---

## 3. 三态终止/状态定义

### 3.1 census 与判定伪代码

```text
# 输入：pool（候选集合，每项含 feasible: true|false|null + reason）
#       visible：snapshot 暴露的子集（当前前 48）；两份 census 都要出
def census(items) -> dict:
    c = {total: 0, n_true: 0, n_false: 0,
         n_null_budget: 0,       # None 且 reason == "not_checked_budget"
         n_null_unavailable: 0,  # None 且 reason == "checker_unavailable"（F-04 新增后）
         n_null_cleared: 0}      # None 且被 suppress/expired 跳过（预留）
    for it in items:
        c.total += 1
        if it.feasible is True:   c.n_true += 1
        elif it.feasible is False:c.n_false += 1
        elif it.reason == "not_checked_budget": c.n_null_budget += 1
        elif it.reason == "checker_unavailable":c.n_null_unavailable += 1
        else:                                  c.n_null_cleared += 1
    return c

def feasibility_state(c, *, extra_checks_left: int) -> str:
    if c.total == 0:            return "NO_CANDIDATE_POOL"            # 与三态正交，另设
    if c.n_true > 0:            return "HAS_FEASIBLE_CANDIDATE"       # 正常继续，不终止
    if c.n_null_budget > 0:
        if extra_checks_left > 0: return "FEASIBILITY_UNRESOLVED"     # 还能补查 → 未定
        return "NO_VERIFIED_FEASIBLE_CANDIDATE"                       # 想查但不允许 → 未证伪
    if c.n_null_unavailable > 0 or c.n_null_cleared > 0:
        return "NO_VERIFIED_FEASIBLE_CANDIDATE"                       # 有 null 但不可补查
    return "NO_FEASIBLE_CANDIDATE"                                    # 全查、全 False
```

### 3.2 优先级（为什么这个顺序）

1. `HAS_FEASIBLE_CANDIDATE`（`n_true > 0`）先判——有正例就没有终止问题，**任何 null/false 都不能覆盖一个 True**。
2. `n_null_budget > 0` 且仍有补查额度 → `FEASIBILITY_UNRESOLVED`：这是**唯一可恢复**的档，必须排在"未证伪"之前给它行动机会。
3. `n_null_*`（不可补查/无能力）→ `NO_VERIFIED_FEASIBLE_CANDIDATE`：证据弱于 false，不能升级为"不可行"结论。
4. 只剩 `n_false == total` → `NO_FEASIBLE_CANDIDATE`：**唯一**有资格说"所有候选都不可行"的状态。
5. `total == 0` → `NO_CANDIDATE_POOL`：与三态正交（不是"不可行"，是"没生成"）。

核心不变式：**`null` 永远不许被"收缩"成 false**；三种 null 都要原样出现在终止负载里。

### 3.3 错误码（相容现有 1370 测试的加法式方案）

保留 `_TERMINAL_BLOCKED = "STOP_BLOCKED"`（`scan_loop_v2.py:45`，被 `:1831/:2313` 引用），**新增**两个字段而不是新终止码：

```text
termination = {
  "code": "STOP_BLOCKED",                      # 不变（传输层）
  "feasibility_state": "NO_FEASIBLE_CANDIDATE" # 新增：三态/五档之一
  | "NO_VERIFIED_FEASIBLE_CANDIDATE" | "FEASIBILITY_UNRESOLVED"
  | "HAS_FEASIBLE_CANDIDATE" | "NO_CANDIDATE_POOL",
  "blocked_reason_code": "feasibility:all_checked_all_false"
  | "feasibility:null_present_budget"
  | "feasibility:null_present_unavailable"
  | "feasibility:null_present_cleared"
  | "feasibility:pool_empty",
  "census_pool":    {total, n_true, n_false, n_null_budget, n_null_unavailable, n_null_cleared},
  "census_visible": {同上},                     # F-05：与策略视野对齐
  "reason": "<人类可读>",                        # 文案随 state 改，禁止混句式
}
```

配套 `notes` 同步：`("feasibility_state:<state>", "census:true=..,false=..,null_budget=..")`，并把原 `"no_feasible_candidate"` 改为按 state 取 `"no_feasible_candidate"` / `"no_verified_feasible_candidate"` / `"feasibility_unresolved"` 三选一（`_rec_finish(status=...)` 同名）。
如确需独立终止码，放进 `cfg.strict_feasibility_states=False` 开关（默认关）：开启时用 `STOP_NO_VERIFIED_FEASIBLE_CANDIDATE` / `STOP_FEASIBILITY_UNRESOLVED`，关闭时退回 `STOP_BLOCKED` + 字段。默认关是刻意的——1370 测试与历史运行报告都按 `STOP_BLOCKED` 读。

### 3.4 与 StopGuard 的对齐

`stop_guard.py:311-320` 的 `no_feasible_candidates or feasible <= 0` 必须改成消费 census（或至少消费 `feasibility_state`），否则出现"终止码说 STOP_NO_FEASIBLE_VIEW、人话又说 not checked"的自相矛盾。`stop_guard.py:80` 的优先级（预算 > 执行失败 > no_feasible > evidence）不变，只把 no_feasible 档按三态细分。

---

## 4. 自适应检查剩余候选：成本 / 收益 / 禁止项

### 4.1 成本（实测）

| 场景 | 追加检查数 | 追加耗时（实测） | 占 ~50 s 决策步 |
|---|---|---|---|
| s00 的 24 个未检查（含 4 个 IK 失败） | 24 | **+6.33 s** | +12.7% |
| s08 的 24 个未检查（全 ok） | 24 | **+0.87 s** | +1.7% |
| 保守补查 12 个（按质量权重排序） | 12 | **+0.14～4.3 s**（12 ms/次 median → 355 ms/次 p90 外推） | +0.3～8.6% |
| 最坏单候选（实测 max） | 1 | 1.04 s | 2.1% |

外推依据：单次检查 median 12–24 ms、p90 355 ms、max 1037 ms；耗时分位数被 IK 失败拉长（`max_nfev=400`）。上面两行实测（+6.33 s / +0.87 s）就是"24 个里有几次 IK 失败"决定代价的直接证据。

### 4.2 收益

- 上限证据（无 env 遮挡）：未检查 24 个里 s00 **18/24 可行**、s08 **24/24 可行** → 补查**很可能**补出 `true`，且这些候选正是 fair_budget 想照顾的 `direction_gap`/`under_sampled_fill` 尾部。
- 折扣：真实 `camera_too_close` 比例在已检查集是 7–8/48（≈16%），env 遮挡会把一部分 `ok` 翻成 `camera_too_close`；按此折扣，24 个未检查的**期望可行数 ≈ 14–20 个（60%–85%）**。
- 反向证据：12 步 run 里**没有一步**出现 `n_true==0`，所以三态终止/补查在现有轨迹上**从未被触发**——收益是"防止未来误判"，不是"立刻涨覆盖率"。这一点必须写进报告，别把潜在收益说成实测收益。
- 被埋的 13 个 `true` 是**纯损失**（不花任何检查预算就能拿回来，只需调顺序，见 §4.3 方案 B）。

### 4.3 三个候选方案（推荐 B）

| 方案 | 做法 | 成本 | 收益 | 风险 |
|---|---|---|---|---|
| A 提预算 | `max_feasibility_checks` 48→72 | +0.9～6.3 s/步 | 全部候选有结论 | **默认提预算=改变实验口径**；`quality_aware_ranking`/`motion_cost` 的统计性质随之变化，等于换实验设定。**不推荐默认开启** |
| **B 检查顺序覆盖可见窗口**（推荐） | fair_order 只在**前 48（=快照窗口）**内轮转；超窗口的不查 | **≈0 s** | 可见集 `null` 归零（22→0）、策略不再看见假选项、VLM "unchecked" 拒选自然消失；fair_budget 轮转语义保住 | 需重跑一次 12 步核对候选分布是否失真（`pool_share` 与 source 轮转仍在前 48 内生效，理论不破） |
| C 自适应补查（A 的收敛版） | 仅当 `n_true==0` 且 state=`FEASIBILITY_UNRESOLVED` 时，对最高 `quality_adjusted_gain` 的未检查候选补查 ≤12 个，每 episode 总额度受 `max_extra_feasibility_checks` 限 | +0.4～3.2 s/步，**只在会终止的那一步发生** | 把"假终止"变成"有结论或无结论" | 新配置项必须默认 `0`/`False`；需要新测试锁上限 |

**建议组合**：先落 B（零成本，治"策略看见 null"），再把 C 作为**默认关闭**的安全网（治"真全不可行 vs 没查完"的区分）。A 只在消融实验里显式开启。

### 4.4 禁止项（必须写进实现约束）

1. **禁止默认提高 `max_feasibility_checks`**：48 是 D1 口径的一部分，改默认等于换实验设定；提预算必须显式配置并单独标注。
2. **禁止执行未验证候选**（把 `null` 当 `true` 用、"先动手再验证"）：`executor.py` 的"可行才执行"（`decisions.py:604-613`）不得放宽。
3. **禁止把 `null` 折算成 `false`**（包括"保守起见算不可行"）：这正是 F-01 的错。
4. **禁止无上限补查**：补查必须有 `≤12`/步 + `≤N`/episode 双上限，且要把"补查了几次、多花多少秒"写进 `metrics`（否则成本不可审计）。
5. **禁止重复检查同一候选**：缓存键 = (`candidate_id`, `map_version`, `q` 哈希)；机器人在同一位置重叠检查是纯浪费。
6. **禁止在补查里放宽 A* / `position_tolerance_m` / `max_arm_joint_delta_rad`**：只允许"多查"，不允许"放松判据"。
7. **禁止把 `captured_frame_proxy` 当成"有传感器落盘"** 用于证据完整性判定。

---

## 5. 测试建议（RED→GREEN，共 4 组）

### 5.1 `tests/test_m4_3_2_d1_1_observation_links.py`

1. `test_basis_id_matches_manifest_and_step_record`：每步 `manifest.steps[i].basis_observation_id == StepRecordV2.basis_observation_id == steps/step_NNNN/sensor/observation.json` 的 `observation_id`（注意观测记录在 `sensor/` 下，没有 `observation/` 目录）。
2. `test_result_id_of_step_k_equals_basis_of_step_k1`：`result_observation_id(k) → resolves_to == basis_observation_id(k+1)`（`frame k+1`）；不相等则必须两处都为 `None` 且原因码齐备。
3. `test_result_null_when_execution_failed / aborted / infeasible`：三种 outcome 都必须 `result_observation_id=None` + `NO_CAPTURE`。
4. `test_result_null_when_observation_valid_false`：合成 `detail{"captured_frame":7,"observation_valid":False}` → `CAPTURE_INVALID`。
5. `test_recorder_off_yields_null_with_reason`：`recorder=None` → `basis/result = None` 且 `basis_unavailable_reason == "RECORDER_DISABLED"`，并断言**没有创建任何 step 目录**（守住 M4-2.2A "关就是零侵入"）。
6. `test_duplicate_frame_does_not_mint_second_id`：连续两步同帧 → 同一 ID、`basis_frame_reused=true`、`observation_ids` 不出现新条目（守 O-02）。
7. `test_link_append_merges_instead_of_clobbering`：先写一条带 `basis_observation_id` 的 link，再走**安全门停止路径**（`scan_loop_v2.py:2423-2432` 那种不传 `observation_id` 的 `append_step_link`）→ 最终 link 里 basis 仍存在（守 M-04/M-05；当前实现会挂，这就是 RED）。
8. `test_bridge_uses_real_ids`：`scan_context_bridge` 输出 `observation_id` 必须是 recorder 域，**不等于** `snapshot_id`；`simulation_frame_id` 必须是帧号（守 M-01/M-02）。
9. `test_validator_allows_null_with_reason`：`observation_id=None` + 合法原因码 → `validate_context` 通过；`None` + `reason=None` → 拒绝（守 M-03）。

### 5.2 `tests/test_m4_3_2_d1_1_feasibility_states.py`

10. `test_all_checked_all_false` → `NO_FEASIBLE_CANDIDATE` + `feasibility:all_checked_all_false`。
11. `test_false_plus_null_budget_with_quota` → `FEASIBILITY_UNRESOLVED`（不得出现 `no_feasible_candidate` 文案）。
12. `test_false_plus_null_budget_quota_exhausted` → `NO_VERIFIED_FEASIBLE_CANDIDATE`。
13. `test_false_plus_null_unavailable` → `NO_VERIFIED_FEASIBLE_CANDIDATE` + `null_present_unavailable`（守 F-04 的原因码拆分）。
14. `test_true_present_never_terminal`：`n_true=1, n_false=30, n_null=24` → `HAS_FEASIBLE_CANDIDATE`，**不进 BLOCKED 分支**。
15. `test_empty_pool` → `NO_CANDIDATE_POOL`。
16. `test_census_pool_vs_visible`：pool 72 与可见 48 的 census 分别落盘，且终止判定使用可见集（守 F-05）。
17. `test_stop_guard_not_claiming_no_feasible_view_with_null`：`feasible=0, null=24` → 不得给 `STOP_NO_FEASIBLE_VIEW`（守 F-03）。
18. 复用现有 D1 16 例（`tests/test_m4_3_2_d1_feasibility_gate.py`）：断言 `null → feasibility_not_checked`、`false → candidate_infeasible` 的分离在**终止层**依然成立。

### 5.3 `tests/test_m4_3_2_d1_1_visibility_budget.py`

19. `test_checked_covers_visible_window`（方案 B）：`max_feasibility_checks=48`、`max_candidates=72` → 快照可见 48 个里 `null == 0`；`pool` 里的 24 个仍为 `null` 且 `unchecked_count=24`。
20. `test_fair_rotation_still_applies_within_window`：窗口内仍按 source 轮转（`by_source_feasible` 四族都 > 0），防"修 null 把 fair_budget 修没了"。
21. `test_adaptive_pass_capped`（方案 C）：触发补查时 `extra_checks <= 12`、每 episode 累计 `<= max_extra_feasibility_checks`、`metrics` 里记 `extra_checks` 与 `extra_seconds`。

### 5.4 回归护栏

22. `test_candidates_config_defaults_unchanged`：`max_feasibility_checks=48`、`max_candidates=72`、`max_extra_feasibility_checks` 默认 `0`（守禁止项 1/4）。
23. `test_execution_requires_true`：`feasible=None` 的候选即便被策略点名也必须被拒（守禁止项 2），且拒绝码是 `feasibility_not_checked` 而非 `candidate_infeasible`。
24. `test_legacy_session_without_new_keys_reads_as_none`：旧 session（无 basis/result 键）读取不炸、不判 INCOMPLETE（守 `_LINK_KEYS` 扩展的向后兼容）。

---

## 6. 未决问题（需裁定后才能动代码）

1. **`snapshot_id` 的归属**：`ids.py:65-66` 的 `snapshot_id(step, map_version)` 与实测 versioning 形态并存 → 改 ID 体系前必须先裁定哪一个是权威，否则 `_LINK_KEYS` 里永远有个"两个域混用一个字段名"的坑。
2. **result ID 采 proxy 还是回填**：proxy (`cap_...`) 立即可得但要新增"代理 ID"概念；回填（下一步用 recorder ID 覆盖）语义最干净但要等一步、且依赖 M-04 的合并修复。二选一需要拍板（本文建议**都写**：proxy 立即写、`resolves_to` 后补）。
3. **三态终止是否要独立终止码**：默认加法方案（`STOP_BLOCKED` + `feasibility_state`）不动 1370 测试；独立码需要同步改报告与下游脚本。
4. **方案 B 是否改变实验口径**："检查顺序覆盖可见窗口"会让候选的 `motion_cost`/`quality_adjusted_gain` 分布略变（因为被检查集合变了）。需要一轮 12 步 A/B 证明对 `gt_coverage` 与 `precision@2cm` 无系统性影响，才敢默认启用。
5. **`env_occluders` 是否落盘**：不落盘则 `camera_too_close` 永久不可离线复核（§2.4 缺口）。落盘方案（每步存 env 体素或存"遮挡贡献摘要"）需要存储预算裁定。
6. **`_coarse_arm_points` 的 `fk_frames` 缺失**（F-07）：修它会让 `body_check=True` 真正生效，但同时会改变历史可行性判定（更多候选变 `camera_too_close`）→ 属于"修了会动口径"的改动，需单独排期。

---

## 附录 A：复现方式

### A.1 数据位置

- 12 步真实 run：`runs/m3_2_2/scan_session/run_stageC_r5_2_12step_20261122_135234/stageC_r5_2_12step_20261122_135234/`
  - 候选三态：`candidates/candidates_s0000..0011.json`（`motion_feasibility.{feasible,reason,collision_status}`，`diagnostics.{feasibility_checks,unchecked_count,feasibility_reasons,by_source,by_source_feasible}`）
  - step 记录：`steps/step_NNNN/{sensor/observation.{json,npz}, robot/robot.json, reconstruction/map_before.npz, motion/{plan,execution}.json, step.json}`
  - session：`manifest.json` / `manifest.jsonl`（step link）、`execution_results/*.json`（含 `execution.execution.detail.captured_frame`）
- 3 步 D1 B2 smoke：`runs/m3_2_2/scan_session/run_d1_smokeB2_on_20261122_213442/d1_smokeB2_on_20261122_213442/`

### A.2 微基准（不跑 Isaac，只读；本次审计用的就是它）

```powershell
cd D:\isaac\embodied_ai
& D:\isaac\sim62\Scripts\python.exe -c @"
import json, time, numpy as np
from m2b.mapping.voxel_map import VoxelMap, MapSpec
from m2b.nbv.candidates import ViewCandidate
from m2b.nbv.feasibility import FeasibilityConfig, check_candidate
from rgbd_recon.robot.urdf_chain import load_ur10e_chain
from rgbd_recon.transforms import Transform
base=r'runs/m3_2_2/scan_session/run_stageC_r5_2_12step_20261122_135234/stageC_r5_2_12step_20261122_135234'
step=0
d=np.load(base+rf'/steps/step_{step:04d}/reconstruction/map_before.npz')
lo=np.asarray(d['lo_m'],float); dims=np.asarray(d['dims'],int); res=float(d['res_m'][0])
vm=VoxelMap(MapSpec(res=res), bounds=np.vstack([lo, lo+dims*res]))
vm.state=d['state']; vm.done=d['done']; vm.dirs=d['dirs']
q0=np.asarray(json.load(open(base+rf'/steps/step_{step:04d}/robot/robot.json'))['arm']['joint_positions_rad'],float)
cands=json.load(open(base+rf'/candidates/candidates_s{step:04d}.json'))['candidates']
chain=load_ur10e_chain(); cfg=FeasibilityConfig()
ts=[]
for c in cands[:48]:
    m=np.asarray(c['camera_pose_world_optical'],float); b=np.asarray(c['base_pose_world'],float)
    v=ViewCandidate(candidate_id=c['candidate_id'],
        base_pose=Transform.from_matrix(b, from_frame='base_link', to_frame='world'),
        camera_pose=Transform.from_matrix(m, from_frame='camera_optical', to_frame='world'),
        target_world=np.asarray(c['target_point_world'],float), kind=c['source'], metadata={})
    t=time.perf_counter(); check_candidate(v, chain=chain, current_q=q0, map=vm, world_from_base=v.base_pose, config=cfg)
    ts.append(time.perf_counter()-t)
print('n=%d total=%.2f s mean=%.1f ms median=%.1f ms p90=%.1f ms max=%.1f ms'
      % (len(ts), sum(ts), np.mean(ts)*1e3, np.median(ts)*1e3, np.percentile(ts,90)*1e3, max(ts)*1e3))
"@
```

注意三点（都是踩过的）：

1. `world_from_base` 必须用 `from_frame='base_link'`（用 `'mobile_base'` 会 `ValueError: target to_frame must be 'base_link', got 'mobile_base'`，抛自 `rgbd_recon/robot/ik.py:81`）。
2. `VoxelMap` 只能 `MapSpec(res=...) + bounds=` 构造，`MapSpec` 没有 `lo` 参数；`state/done/dirs` 直接赋值。
3. 这个基准**没有 env 遮挡**，与真实 `candidates.py:691` 的调用不等价（§2.4 缺口），所以"未检查候选可行率"是上界。

### A.3 本次审计的取证口径

- 所有"实测"数字都来自上述只读文件或 A.2 的命令输出；"推理"处已标 `≈` 或写明"上界/折扣"。
- 未启动 Isaac Sim，未跑任何 episode，未修改 `agent_harness/**`、`m2b/**`、`tests/**`。
- 本文行号对应审计当次磁盘内容；`scan_loop_v2.py` 正被并发修改（2834→2989 行），引用时请按符号名（`_rec_begin` / `_session_persist_execution` / `_feasible_count`）定位。
