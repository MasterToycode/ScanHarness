# M2-B4 终止语义审计：LocalGreedy NBV 的 `--max-steps`、失败恢复与 `terminated_reason`

审计对象：D:\isaac\embodied_ai（Isaac Sim 扫描平台，M2-B3 阶段真实运行）
审计方式：只读代码 + 只读真实产物，未修改任何代码、未启动仿真。
审计时间：2026-11-15

---

## 0. 快照与口径

### 0.1 被审计文件哈希（SHA256 前 12 位）

| 文件 | 行数 | SHA256[:12] |
|---|---|---|
| `m2b/platform/runner.py` | 89 | 574566F0B6AC |
| `m2b/platform/policy.py` | 36 | 472D9FA7DE76 |
| `m2b/platform/action.py` | 100 | A69EEB19C995 |
| `m2b/platform/episode.py` | 116 | 2EDC7A943FD7 |
| `m2b/platform/policies/local_greedy.py` | 63 | 30832F9EF08F |
| `m2b/platform/policies/fixed_view.py` | 60 | 45796760C525 |
| `m2b/platform/policies/mock_vlm.py` | 95 | 4F6184634934 |
| `m2b/platform/isaac_sim.py` | 1430 | 8BFEA2B6C26D |
| `m2b/platform/quality.py` | 185 | EAC8EBEA0E43 |
| `m2b/platform/safety.py` | 154 | C19027F31009 |
| `m2b/nbv/target_nbv.py` | 282 | 48B719935101 |
| `m2b/nbv/view_pool.py` | 377 | 92BBAB7699E5 |
| `m2b/nbv/feasibility.py` | 110 | 7E34F5873644 |
| `m2b/motion/astar.py` | 124 | E70D2C01519A |
| `scripts/run_m2b3_episode.py` | 463 | 3BD9798B8CF0 |

> 审计期间（2026-11-15 13:10:49 / 13:11:13）另有一个 agent 对 `m2b/platform/isaac_sim.py` 与 `scripts/run_m2b3_episode.py` 写入了**运动轨迹埋点**（`detail["motion_trace"]`、`_drive_to(..., trace=...)`，`isaac_sim.py` 增 2 行、脚本由 461 行变 463 行）。该改动不触及终止语义；上表哈希与下文行号均对应**埋点之后**的状态。

### 0.2 被审计的真实运行

| 运行 | 目录 |
|---|---|
| A0 | `runs/m2b3_episodes/m2b3_ablation_A0_20261115_025749_20261115_025750` |
| A1 | `runs/m2b3_episodes/m2b3_ablation_A1_20261115_030408_20261115_030408` |
| A2 | `runs/m2b3_episodes/m2b3_ablation_A2_20261115_031024_20261115_031024` |
| A3 | `runs/m2b3_episodes/m2b3_ablation_A3_20261115_031629_20261115_031629` |

共同配置：`policy=local_greedy`、`--max-steps 12`、`--max-consecutive-failures 5`、`map-res 0.02`、`scene assets/m2b1/m2b1_workcell.usd`、`fast_motion=false`、`base_pos_tolerance_m 0.15`、`drive_max 0.3 m/s`、`waypoint_max_updates 900`（`isaac_sim.py:242`）。
门控差异：A0 无门控；A1 仅质量门控；A2 仅安全过滤；A3 质量+安全。
全部日志：`runs/m2b3_ablation_full.log`（1474 行）。

---

## 1. Q1：`--max-steps 12` 到底控制什么

**结论：它控制"策略决策轮数"，即 `run_scan_episode` 的 for 循环迭代次数。一次迭代 = 一次 `observation()` + 一次 `policy.act()` + 一次 `simulator.execute()`。初始化捕获不计入；失败动作和无效观测都要计入；循环层没有任何重试。**

### 1.1 唯一实现点

`m2b/platform/runner.py:38`：

```python
for step in range(int(max_steps)):
```

循环体内每一步固定执行（`runner.py:42-48`）：

```python
obs = simulator.observation()
decision = policy.act(obs)
result = simulator.execute(decision.action)
simulator.update(obs, result)
policy.update(result)
```

`scripts/run_m2b3_episode.py:307` 是参数声明（`default=12`），`:417` 原样传入 `max_steps=int(args.max_steps)`；runner 侧默认值 200（`runner.py:24`），两者无耦合。

### 1.2 初始化捕获是否计数：不计数

`m2b/platform/isaac_sim.py:351-366`：`reset()` 在循环开始**之前**建场景、建地图，然后 `sensor = self._capture("init", planned=None)` + `self._fuse_pending()`（`:362-363`）。runner 在 `loop` 之前调用 `simulator.reset(task)`（`runner.py:32`）。

所以 A0/A1 的 9 个融合帧 = 1 个 init + 8 个策略帧；A2/A3 的 10 个 `map_frames` = 1 个 init + 9 个策略帧。**预算 12 只覆盖策略帧，init 永远免费，且每个进程只能 reset 一次**（`isaac_sim.py:353-355` 对重复 reset 抛错）。

### 1.3 失败动作是否计数：计数

runner 没有任何"失败后重试/跳过/退回"分支：`execute()` 返回 FAILED 后仍然走完 `update/record/steps.append`，该 `step` 已被消耗（`runner.py:44-71`）。A0/A1 的 2 次 `base_move_incomplete` 各占 1 步。

### 1.4 无效观测是否计数：计数

`INVALID_OBSERVATION` 与 FAILED 走同一条记录路径（`isaac_sim.py:1009-1011` 生成状态，`runner.py:59` 会把 `observation_valid=False` 也算进失败），同样消耗 1 步。A0–A3 实际**没有**出现过一次 INVALID_OBSERVATION，此项在本批数据中未被触发，但语义成立。

### 1.5 重试是否计数：没有"重试"这一层

- 循环级：无重试，`retries = 0` 是结构性事实。
- 执行器内部**有**重试/重规划，但对外不可见、不占步：
  - 底盘位姿候选枚举：`preferred` → 请求 standoff → `base_standoff_m=0.6` → `(0.45, 0.55, 0.7, 0.85)` 依次尝试（`isaac_sim.py:1125` 起），全部失败才返回 `no_reachable_base_pose`（`:952`）。
  - 每个 waypoint 最多 900 次物理更新，超时即 `timed_out=True`（`:1266`）；之后还有整段偏航对齐 300 次更新 + 20 次 settle，因此一次超时动作的 `updates` 恒为 1220（A0/A1 实测值即 1220）。

### 1.6 一个易错点：STOP 也吃一步

`runner.py:73-75` 在 `steps.append`（`:61-71`）之后才判 STOP，所以 **STOP 帧本身占 1 步**。A0/A1 的 11 步 = 8 捕获 + 2 底盘失败 + 1 STOP，12 步预算实际只跑了 11 步，第 12 步从未使用。

另注：`max_steps` 在 `fixed_view` 策略下还有第二种含义——截断候选列表（`run_m2b3_episode.py:230` `selected = candidates[::stride][: max(1, int(args.max_steps))]`）。LocalGreedy 不走该分支，但同名参数在两处语义不同，属于命名债务。

---

## 2. Q2：`min_gain` 是否真的能产生"低增益 STOP"

**结论：不能。生产配置把阈值设成 0.0，该分支在 A0–A3 中不可达；即便可达，也只会退化成统一的 `policy_stop`，不会产生任何"低增益"终止原因。**

证据链：

1. 配置项默认 `min_gain: float = 1.0`（`m2b/nbv/target_nbv.py:51`）。
2. 生产调用显式传 0：`scripts/run_m2b3_episode.py:151` `nbv_config=TargetNBVConfig(min_gain=0.0, max_gain_candidates=240)`。
3. 唯一使用点：`target_nbv.py:242` `if gain < float(cfg.min_gain): continue` —— 它只把候选**从打分列表里跳过**，不返回、不停止、不写入任何终止原因。
4. gain 来自 `score_views`，是"可见 frontier 体素计数"（`m2b/nbv/scoring.py:41-79`，`scores = np.zeros(...)` 起步、逐候选累加），**恒 ≥ 0**；`min_gain=0.0` 时 `gain < 0.0` 永假，`:242` 是死代码路径。
5. 若阈值设为 >0，全部候选被跳过 → `scored` 为空 → `target_nbv.py:279-282` 返回 `(None, scored)` → `local_greedy.py:39-44` 发 STOP，reason 固定为 `"local planner found no executable view"`，runner 侧 `terminated_reason="policy_stop"`。与"无候选""全不可行""规划器异常"**完全同一个出口**。

旁证：`run_m2b3_episode.py:131-139` 另有一套"零增益退休"启发式（下一步规划前比较 `target_surface` 是否增长），A0–A3 的日志里**一条 `zero-gain group retired` 都没有**（全部退休来自失败路径，见 §7）。也就是说，"低增益"这一语义在当前数据与当前实现里都没有真正生效过。

---

## 3. Q3：无候选 / 全不可行 / 全安全拒绝 / 全 IK 失败分别发生什么

### 3.1 规划器侧（决定了"提前 STOP"）

| 场景 | 判定位置 | 返回值 | planner diag.reason | 帧内 STOP reason | `terminated_reason` |
|---|---|---|---|---|---|
| 候选池为空（含地图过冷回退后仍空） | `target_nbv.py:179-180` | `(None, [])` | `no_gain_candidate`（`run_m2b3_episode.py:176`） | `local planner found no executable view`（`local_greedy.py:42`） | `policy_stop` |
| 全部被 `min_gain` 跳过 | `target_nbv.py:242` → `:279-282` | `(None, scored)` | 同上，`n_scored=0` | 同上 | `policy_stop` |
| 全部不可行（path/IK/关节量/近距/碰撞） | `target_nbv.py:245-282`（`path_unreachable` 在 `:252`；其余由 `feasibility.check_candidate` 给出） | `(None, scored)` | 同上，`n_scored>0` | 同上 | `policy_stop` |
| 规划器抛 `ValueError/RuntimeError` | `run_m2b3_episode.py:167-173` | `(None, diag)` | `planner_unavailable` | 同上 | `policy_stop` |
| 全部 IK 失败（规划侧 `ik_failed`） | `m2b/nbv/feasibility.py` | 计入"全部不可行" | `no_gain_candidate` | 同上 | `policy_stop` |

**关键缺陷**：`run_m2b3_episode.py:174-182` 在 `best is None` 时构造的 diag 里 `n_feasible` 被**硬编码为 0**（`:178`），只保留 `n_scored`。因此从落盘数据**无法**区分"候选池为空 / 全被 min_gain 淘汰 / 全不可行 / 全 IK 失败"——除了 `n_scored==0` 能识别空池，其余三者不可分辨，且 `scored` 列表在返回后即被丢弃，240 个候选各自的拒绝原因**unavailable**。

真实案例（A0/A1 末步，f10）：`n_scored=240, n_feasible=0` → STOP。

### 3.2 执行器侧（不终止，只记失败）

| 场景 | 判定位置 | 结果 | 是否终止 |
|---|---|---|---|
| 全部安全拒绝 | `isaac_sim.py:404-429` | `FAILED / view_safety_rejected:<reason>`，不拍摄、不进地图，追加一条 `_history`（`:421-428`） | 否，仅经 `max_consecutive_failures` 或预算耗尽间接终止 |
| IK 失败（执行侧） | `isaac_sim.py:1003` | `FAILED / arm_ik_failed_at_actual_base` | 否 |
| 无底盘可达位姿 | `isaac_sim.py:952` | `FAILED / no_reachable_base_pose` | 否 |
| 底盘未到位 | `isaac_sim.py:990`（MOVE_TO_VIEW）/ `:1046`（MOVE_BASE） | `FAILED / base_move_incomplete`，不拍摄 | 否 |

安全过滤只在 `MOVE_TO_VIEW` 上生效；开启后 `MOVE_BASE`/`MOVE_ARM` 会被整体拒绝，reason=`unsupported_action_under_safety_filter`（`isaac_sim.py:878-889`）。A2/A3 的 3 次失败全部是 `camera_inside_base`，且都发生在**规划已通过**之后的执行前校验——即规划器与安全器的判据不一致，候选被"选了再扔"。

---

## 4. Q4：`max_consecutive_failures` 的口径

**结论：只按"策略决策步"计数，不按底层动作/waypoint 计数；INVALID_OBSERVATION 与 STOP 都算失败；耗尽即硬停，无恢复动作。**

### 4.1 计数规则

`runner.py:59-60`：

```python
failed = result.execution_status in {"FAILED", "TIMEOUT"} or not result.observation_valid
consecutive_failures = consecutive_failures + 1 if failed else 0
```

- 粒度：每次循环迭代更新一次，与 §1 的"决策步"同粒度；底层 900 次 waypoint 更新、4 个 standoff 尝试都不单独计数。
- `INVALID_OBSERVATION` 会命中 `not observation_valid` 这一项（`m2b/platform/action.py:69` `observation_valid: bool = False`；`isaac_sim.py:1086-1107` 对无 sensor 的结果显式置 False）。
- **STOP 也算失败**：`_make_result()` 在 `sensor is None`（STOP/WAIT）时 `observation_valid=False`（`isaac_sim.py:1084-1105`）。A0/A1 日志报告 `consecutive_failures=3`，而真实失败只有 2 次——第 3 次是终止用的 STOP 帧。
- 顺序：先累加/重置（`:60`）、再 append 步（`:61-71`）、**最后**才判 STOP（`:73-75`）与连败（`:76-78`）。因此 STOP 既不会"清零"计数，也不会被连败判定抢先（同一帧若既是 STOP 又是第 5 次连败，报 `policy_stop`）。
- 退出返回的 `consecutive_failures` 是**出口时的尾部连败数**，不是本回合最大连败。A2/A3 末步成功 → 日志写 0，实际最大连败为 2（f09、f10 连续安全拒绝）。

### 4.2 耗尽时发生什么

`runner.py:76-78`：

```python
if consecutive_failures >= int(max_consecutive_failures):
    terminated_reason = "consecutive_failures"
    break
```

- 达到阈值（`>=`，默认 5，来自 `run_m2b3_episode.py` 的 `--max-consecutive-failures`）立即 `break`，随后 `evaluate()` + `finalize()`。
- **没有任何恢复动作**：不换候选、不重新规划、不回退到备用视图、不重试。策略层也拿不到"我即将被连败终止"的信号（`local_greedy.update()` 只做退休，`local_greedy.py:58-63`）。
- 本轮 A0–A3 均未触发（A0/A1 尾部 3 连败、A2/A3 最大 2 连败，阈值 5）。该分支的唯一测试是 `tests/test_m2b3_quality_safety.py:283-294`（fake simulator，`max_steps=10, max_consecutive_failures=2`，断言 `terminated_reason=="consecutive_failures"` 且 `len(steps)==2`）；`policy_stop`/`max_steps`/STOP 计入失败这三条**无测试**。

---

## 5. Q5：现有终止表示与缺失的区分

### 5.1 现有四个字面量

`terminated_reason` 只可能是（`runner.py:37, 40, 74, 77`）：

| 值 | 触发点 | 语义 |
|---|---|---|
| `max_steps` | `runner.py:37` 初始化，循环自然走完 | 预算耗尽 |
| `simulator_terminated` | `runner.py:39-41` | 仿真器自报结束 |
| `policy_stop` | `runner.py:73-75` | 策略发 STOP |
| `consecutive_failures` | `runner.py:76-78` | 连续失败达阈值 |

**`simulator_terminated` 实际不可达**：`_done=True` 只在 `_dispatch` 的 STOP 分支设置（`isaac_sim.py:927-929`），而 runner 在处理同一个 STOP 时已先 `break`（`:73-75`）；且 `reset()` 每进程只能跑一次（`isaac_sim.py:353-355`），无法在进程内制造第二次终止。

### 5.2 落盘现状：`terminated_reason` 根本没有写进 episode.json

- `EpisodeRecorder.finalize(evaluation, **extra)` 只写 `episode_id / frame_count / frames / evaluation` + 传入的 extra（`m2b/platform/episode.py:78-88`）。
- runner 调用处只传 `steps=steps`（`runner.py:81`），**没有传 `terminated_reason`**；脚本的 `_write_run_config`（`run_m2b3_episode.py:270`）也只写 steps + evaluation。
- 结果：`episode.json` 顶层只有 `episode_id / frame_count / frames / evaluation / steps`；`runs/m2b3_ablation_summary.json` 里四组 `"terminated_reason": null` 全部为 null。该汇总文件由**仓库中不存在的临时聚合脚本**生成（全仓无任何 `.py/.ps1` 引用 `m2b3_ablation_summary`），它读取的 key 在 episode.json 中不存在。
- 唯一可靠来源是 stdout 的 `M2B3_EPISODE_RESULT {json}`（`run_m2b3_episode.py:449, 452`），随日志留存。

### 5.3 缺失的区分（逐条）

1. **预算耗尽 vs 循环漏跑**：都落在初始化的 `max_steps`，无法区分"恰好跑满"与"代码路径异常退出"。
2. **`policy_stop` 是个筐**：至少 5 种成因共用一个值——无候选、全不可行、全被 min_gain 淘汰、规划器异常、地图为空/过冷。
3. **没有"目标达成"终止**：runner 和策略都不比较覆盖率目标，唯一能提前结束的路径是"规划器找不到视图"。覆盖率达标从来不是终止条件。
4. **单次执行失败不构成终止原因**：FAILED 只能通过"连败 5 次"或"预算耗尽"间接体现，无法表达"底盘连续打滑导致本回合报废"。
5. **安全拒绝不进终止语义**：只体现为 FAILED 帧 + `_history` 条目。A2/A3 明明 3 次被安全器拦下，终止原因却写 `max_steps`。
6. **无效观测同理**：质量门控拒绝只影响该帧是否入图（`isaac_sim.py:653-663`），终止记录里零信息。
7. **`simulator_terminated` 是死枚举**（§5.1）。
8. **决策步 ≠ 动作尝试 ≠ 捕获尝试 ≠ 成功捕获**：四个量现在全部由调用者从 frames 数出来，episode.json 里没有独立字段。
9. **STOP 没有独立出口**：`ActionType.STOP`（`action.py:12-18`）先被记成一步失败，再被记成 `policy_stop`，导致"策略主动收尾"在统计上等价于"策略失败"。
10. **无 attempt/step 索引**：`steps[i].step` 有，但 `action_id` 会重复（见 §6），无法唯一定位一次尝试。

---

## 6. Q6：A0–A3 计数（真实字段 vs 派生）

### 6.1 计数表

| 指标 | A0 | A1 | A2 | A3 | 性质与来源 |
|---|---|---|---|---|---|
| 决策步 decision_steps | 11 | 11 | 12 | 12 | **派生**：`len(episode.json.frames)` |
| `execute()` 调用次数 | 11 | 11 | 12 | 12 | **派生**：与决策步 1:1（`runner.py:38-71`） |
| OK | 9 | 9 | 9 | 9 | **真实**：`frames[].action_result.execution_status` 计数 |
| FAILED | 2 | 2 | 3 | 3 | **真实**：同上 |
| INVALID_OBSERVATION | 0 | 0 | 0 | 0 | **真实**：同上 |
| STOP 帧 | 1 | 1 | 0 | 0 | **真实**：`frames[].policy.action.action_type == "STOP"` |
| 有效捕获 valid_scan_captures | 8 | 8 | 9 | 9 | **真实**：`action_result.observation_valid` 为真的帧 |
| 无效捕获 | 0 | 0 | 0 | 0 | **真实**：INVALID_OBSERVATION 帧 |
| 拍摄尝试（策略帧） | 8 | 8 | 9 | 9 | **派生**：`action_result.detail` 含 `captured_frame` 键的帧（`isaac_sim.py:1010`） |
| 底盘运动失败 | 2 | 2 | 0 | 0 | **真实**：`failure_reason=="base_move_incomplete"` |
| 安全拒绝 | 0 | 0 | 3 | 3 | **真实**：`failure_reason` 前缀 `view_safety_rejected:` |
| 重试 | 0 | 0 | 0 | 0 | **结构性**：循环层无重试（执行器内部重试不可见） |
| `evaluation.captures` | 9 | 9 | 13 | 13 | **真实但语义混杂**：见 §6.3 |
| `evaluation.map_frames` | 9 | 9 | 10 | 10 | **真实**：融合进地图的帧数（含 init） |
| 预算使用 | 11/12 | 11/12 | 12/12 | 12/12 | **派生** |
| `terminated_reason` | `policy_stop` | `policy_stop` | `max_steps` | `max_steps` | **仅日志**（stdout），episode.json 无 |
| 日志尾部连败数 | 3 | 3 | 0 | 0 | **真实字段**，但是尾部连败非最大连败 |
| 最大连败 | 3 | 3 | 2 | 2 | **派生**：由 frames 序列推得 |

失败明细：

- A0/A1：f08 `base_move_incomplete`（`base_error=1.5937 m`、`base_yaw_error=93.71°`、`updates=1220`、`timed_out=true`、路径长度 0.10 m）；f09 同类（`base_error=1.2493 m`、`yaw=156.78°`、`updates=1220`、路径 0.85 m）；f10 = STOP。
- A2/A3：f07、f09、f10 均为 `view_safety_rejected:camera_inside_base`；A2 在 f11 成功捕获一次（因此 12 步跑满）。
- A2/A3 的 f07 曾选中 `m2b1_t9_level_r1.15_a02_d+0.02`（gain 87），被安全器拒；f08 改选 `m2b1_t1_level`（gain 62）成功。

### 6.2 `action_id` 不是唯一键

`action_id = f"local_{observation.sensor.simulation_frame_id:06d}"`（`local_greedy.py:48`）。捕获失败时 `simulation_frame_id` 不前进，下一次决策会生成**同名 id**：

- A0/A1 1 次重复：`local_000008` 连续出现在 f08、f09；
- A2/A3 3 次重复：`local_000007` 在 f07、f08；`local_000008` 在 f09、f10、f11。

`candidate_id` 在四组中**零重复**，是唯一可靠的"对象标识"，但它不进终止记录。

### 6.3 `captures` 语义被污染

`evaluate()["captures"] = len(self._history)`（`isaac_sim.py:465`，`coverage_state` 同源 `:855`）。而 `_history` 的写入有两类：

1. 融合帧（`_fuse_pending`，`isaac_sim.py:691-711`）；
2. 安全拒绝动作（`isaac_sim.py:421-428`，不拍摄也照样 append）。

底盘/IK 失败**不写** `_history`（`isaac_sim.py:990`、`:1003` 的失败分支直接 return，未走到 `:1009` 的 `_capture`）。于是：

- A0：1 init + 8 融合 = 9（2 次底盘失败被排除）；
- A2：1 init + 9 融合 + 3 次安全拒绝 = 13，而 `map_frames=10`。

跨运行比较 `captures` 会把"被安全器拦下的动作"算成"捕获"，A2/A3 的 13 因此**不可与 A0/A1 的 9 直接比较**。真正可比的量是 `map_frames`（9/9/10/10）与 `valid_scan_captures`（8/8/9/9）。

### 6.4 顺带核到的实验数值（仅作交叉验证）

`runs/m2b3_ablation_summary.json`：A0/A1 `est 0.5784 / GT visible 26.138% / bottom 13.448% / acc_med 0.9078 mm / F@5mm 0.9822`；A2 `0.5767 / 26.570% / 13.915% / 0.7935 mm / 0.9809`；A3 `0.5850 / 26.546% / 13.856% / 0.8361 mm / 0.9788`。四组 `terminated_reason` 均为 `null`（见 §5.2）。

---

## 7. Q7：LocalGreedy 的候选退休

**结论：有两条路径；失败路径把"一次可恢复的底盘超时"当成"整组候选永久作废"，组粒度是 `(target, family)`，一个 lattice 组约 24 个候选（12 方位 × 2 半径），因此一次瞬时失败会让最多 24 个从未尝试的候选集体消失，且永不恢复。**

### 7.1 路径 A：零增益退休（数据驱动，A0–A3 未触发）

`scripts/run_m2b3_episode.py:131-139`，在**下一次**规划开始时比较上一次动作前后的目标表面体素数：

```python
if state["last_group"] is not None and state["last_surface"] is not None:
    if surface <= state["last_surface"]:
        state["failed"].add(state["last_group"])
        log(f"[m2b3] zero-gain group retired: {state['last_group']}")
```

日志里 0 条此类记录。

### 7.2 路径 B：失败退休（主导路径）

`local_greedy.py:58-63` → `on_failure(self._last, result)` → `run_m2b3_episode.py:208-215`：

```python
group = diagnostic.get("group_key")
state["failed"].add(group)
log(f"[m2b3] failed group retired: {group} ({action_result.failure_reason})")
```

触发条件是**任意** `FAILED` / `TIMEOUT` / `observation_valid=False`（`local_greedy.py:61`），不区分失败类别：底盘超时、IK 失败、安全拒绝、质量门控拒绝、无效深度，统统退休整组。

`group_key(candidate) = f"m2b1_g{target_index}:{family}"`（`m2b/nbv/view_pool.py:146-156`），`family ∈ {side_low, under_low, level, high, overview, section}`。lattice 由 `base_radii_m=(1.15,1.45)` × `azimuths=12` 生成（`view_pool.py:72-73`），即每个 `(target, family)` 组约 24 个候选。

过滤在生成侧：`if cid in visited or cid in failed or bucket in failed: continue`（`view_pool.py:229`，overview `:279`，section `:317`）。而 `visited` 在**每次选中时**就登记（`run_m2b3_episode.py:204`），所以"选过一次但执行失败"的候选 id 也被永久排除，等于双重惩罚。

### 7.3 可恢复底盘失败会不会误退休：会，且 A0/A1 就这么结束了

A0/A1 时间线：

1. f08 选中 `m2b1_g7:level`，`base_move_incomplete`（路径仅 0.10 m，却 1220 次更新未到位）→ **整组 g7:level 退休**；
2. f09 选中同 target 的 `m2b1_g7:high`，同样 `base_move_incomplete`（0.85 m 路径）→ **整组 g7:high 退休**；
3. f10 重新规划：`n_scored=240`、`n_feasible=0` → STOP，`policy_stop`。

两次底盘超时（且第一步的路径只有 0.10 m，属于控制器卡住而非几何不可达）就抹掉了 target 7 的两个族共约 48 个候选，直接把"还有 240 个候选可打分"变成"没有可行视图"。这不是覆盖率的自然收敛，而是**失败处理策略制造的提前终止**。

A2/A3 之所以没停：3 次安全拒绝退休了 `m2b1_g9:level`、`m2b1_g8:level`、`m2b1_g8:under_low`，但池子仍有冗余候选，所以继续跑到 12 步。同样是"一次失败消灭整组"，只是运气更好。

### 7.4 缺失的机制

- 失败类别感知：底盘超时（可重试/可换位姿）与安全拒绝（几何上真的不行）应区别对待；
- 组内计数与阈值：现在是一次失败即判死刑，没有"每组最多 N 次"；
- 过期/复活：`failed` 集合只增不减，无 TTL、无重试预算；
- 重试动作：循环层没有"同一目标换 standoff 重来"的能力，只能等下一次贪心重选（而候选已被排除）。

---

## 8. Q8：建议的向后兼容 schema（仅设计，不改代码）

原则：**只增字段，不改既有字段语义**；`terminated_reason` 继续写（先让它进 episode.json，这一步就能消掉 4 个 null）；新字段一律可选，旧 reader 忽略未知 key 即可。

### 8.1 episode 级

```json
"termination": {
  "reason": "budget_exhausted",
  "detail_reason": "policy_stop:no_feasible_view",
  "legacy_reason": "policy_stop",
  "step_index": 10,
  "budget": {"max_steps": 12, "max_consecutive_failures": 5},
  "counters": {
    "decision_steps": 11,
    "action_attempts": 11,
    "successful_actions": 9,
    "valid_scan_captures": 8,
    "invalid_scan_captures": 0,
    "motion_failures": 2,
    "safety_rejections": 0,
    "retries": 0,
    "consecutive_failures": 3,
    "max_consecutive_failures": 3
  }
}
```

`reason` 枚举（建议值，与现有四字面量的映射写在 `legacy_reason`）：

| 新枚举 | 旧值 | 判定依据 |
|---|---|---|
| `budget_exhausted` | `max_steps` | 循环走完未 break |
| `policy_stop:no_candidate` | `policy_stop` | `n_scored == 0` |
| `policy_stop:no_feasible_view` | `policy_stop` | `n_scored > 0 && n_feasible == 0` |
| `policy_stop:low_gain` | `policy_stop` | 全部候选被 `min_gain` 淘汰（需修 §3.1 的硬编码 0） |
| `policy_stop:planner_error` | `policy_stop` | `diag.reason == "planner_unavailable"` |
| `policy_stop:goal_reached` | — | 未来覆盖率目标达成 |
| `repeated_failure` | `consecutive_failures` | 连败阈值 |
| `simulator_terminated` | `simulator_terminated` | 保留（当前不可达） |

### 8.2 step 级（追加到 `frames[].action_result` 或 `steps[]`）

```json
"attempt": {
  "step_index": 0,
  "attempt_index": 0,
  "action_type": "MOVE_TO_VIEW",
  "attempt_key": "local_000000#0",
  "outcome": "captured",
  "capture": {"attempted": true, "valid": true, "frame_id": 1, "fused": true},
  "primitive_attempts": {"base_plan": 1, "drive_updates": 222, "arm_updates": 69},
  "retired_group": null
}
```

`attempt_key`（action_id + 序号）修复 §6.2 的重复 id 问题；`outcome` 枚举：`captured / invalid_observation / base_failure / arm_failure / safety_rejected / policy_stop / noop`。

### 8.3 四个指标的精确定义（供实现与文档统一）

| 字段 | 定义 | 与现状的差异 |
|---|---|---|
| `decision_steps` | 执行过的策略决策数（含终止用的 STOP 帧） | 现无字段，需从 `len(frames)` 推 |
| `action_attempts` | `simulator.execute()` 被调用的次数 | 今天恒等于 `decision_steps`；独立出来是为了将来加重试预算后不被混淆 |
| `successful_actions` | `execution_status == "OK"` 且 `observation_valid == true` 的决策数（STOP 不计入） | 现在 OK 里含"拍了但质量门控拒绝"之外的情况需澄清：建议 OK 只表示执行成功，有效捕获另计 |
| `valid_scan_captures` | 真正进入地图的捕获帧数（不含 init） | A0=8、A2=9；≠ `map_frames-1` 当且仅当质量门控拒绝时 |

### 8.4 兼容性注意

1. **不要改 `captures` 的含义**——它现在是 `len(_history)`，包含安全拒绝；改语义会让 A2/A3 从 13 变 9，历史对比断裂。建议新增 `capture_events`（现语义）、`fused_frames`、`safety_rejections`，把 `captures` 标注 deprecated。
2. `terminated_reason` 顶层字面量**保持不变**（仅新增 `termination` 对象），`runs/m2b3_ablation_summary.json` 这类外部聚合脚本可继续读旧 key。
3. 最小改动（仍属建议，本次未实施）：`runner.py:81` 改为 `recorder.finalize(evaluation, steps=steps, terminated_reason=terminated_reason, consecutive_failures=consecutive_failures)`，一步即可让 §5.2 的 null 消失。

---

## 9. 与既有文档的冲突

`docs/M2B3_EXPERIMENT_REPORT.md` §6（第 70-74 行）称："四组实验都因底盘控制器 `base_move_incomplete` 提前结束……每组约 9 个可用捕获"。

**该因果描述对 A2/A3 是错的**：

- A2/A3 的 3 次失败全部是 `view_safety_rejected:camera_inside_base`，**没有任何一次底盘失败**；
- A2/A3 的终止原因是 `max_steps`（跑满 12 步），不是提前结束；
- A2/A3 是 9 次有效捕获 / 13 次捕获事件，而 `captures=13` 里混了 3 次安全拒绝（§6.3），"约 9 个可用捕获"这句话本身对 A2/A3 成立，但它与"底盘失败"的因果被错配。

同一文档第 76-81 行的数值表与 `runs/m2b3_ablation_summary.json` 一致，问题只出在因果叙述。建议改为："A0/A1 因底盘 `base_move_incomplete` 连败后无可行视图而 `policy_stop`（11/12 步）；A2/A3 跑满 12 步（`max_steps`），其 3 次失败为安全过滤拒绝（`camera_inside_base`）。"

另：`runs/m2b3_ablation_summary.json` 的 `terminated_reason: null` 不应被当作"未终止"的证据——该 key 从未被写入 episode.json（§5.2），是聚合脚本读空。

---

## 10. 结论摘要

1. `--max-steps 12` = 最多 12 次"决策-执行"循环；init 捕获免费；失败与无效观测各占 1 步；无循环级重试；STOP 也占 1 步（A0/A1 实际只用 11 步）。
2. `min_gain` 在生产配置下是 0.0，且 gain 恒 ≥ 0，阈值分支不可达；即便可达也只落到统一的 `policy_stop`，不存在"低增益终止"语义。
3. 无候选 / 全不可行 / 全 IK 失败 / 规划异常**全部**产出同一个 STOP（reason `local planner found no executable view`）与同一个 `terminated_reason="policy_stop"`；`n_feasible` 被硬编码 0，落盘后不可分辨。
4. 全部安全拒绝与执行侧 IK/底盘失败**不终止**，只经连败阈值或预算耗尽间接结束；A2/A3 即如此（`max_steps`）。
5. `max_consecutive_failures` 按决策步计数，STOP 与 INVALID_OBSERVATION 都算失败；耗尽即硬 `break`，无恢复动作；A0/A1 的 3 连败 = 2 次真实失败 + 1 次 STOP。
6. `terminated_reason` 有四个字面量，其中 `simulator_terminated` 不可达；且该字段**从未写入 episode.json**，四组汇总里的 null 是缺失而非"未终止"。
7. 退休是"一次失败即整组永久作废"，组粒度 `(target, family)`（约 24 候选）；A0/A1 的两次可恢复底盘超时抹掉 target 7 的两个族，直接导致 `n_feasible=0` → STOP。
8. 建议只增不改：episode 级 `termination{reason,detail_reason,legacy_reason,counters}` + step 级 `attempt{...}`，并显式区分 decision_steps / action_attempts / successful_actions / valid_scan_captures；`captures` 语义不得变更。

### 复现方式（只读）

```powershell
D:\isaac\sim62\Scripts\python.exe -c "import json,pathlib; d=pathlib.Path(r'D:\isaac\embodied_ai\runs\m2b3_episodes\m2b3_ablation_A0_20261115_025749_20261115_025750'); s=json.loads((d/'episode.json').read_text(encoding='utf-8')); f=s['frames']; print(len(f), sum(1 for x in f if x['action_result']['execution_status']=='OK'), s['evaluation']['captures'], s['evaluation']['map_frames'])"
```

预期输出：`11 9 9 9`。A2 目录同理，预期 `12 9 13 10`。

### 证据索引

- 终止判定：`m2b/platform/runner.py:37-41,59-60,73-78`；`m2b/platform/policies/local_greedy.py:39-44,58-63`
- 预算与 CLI：`scripts/run_m2b3_episode.py:307,417-418`
- 规划出口：`m2b/nbv/target_nbv.py:179-180,242,252,279-282`
- 安全/底盘/IK 失败：`m2b/platform/isaac_sim.py:404-429,952,990,1003,1046`
- 落盘：`m2b/platform/episode.py:78-88`；`m2b/platform/isaac_sim.py:362,465,855`
- 真实计数：四组 `runs/m2b3_episodes/m2b3_ablation_A*_*/episode.json`；`runs/m2b3_ablation_full.log`；`runs/m2b3_ablation_summary.json`
- 唯一终止测试：`tests/test_m2b3_quality_safety.py:283-294`
