# M2-B4 有界恢复报告

## 1. 原则

一次可恢复的执行失败不应永久退休整组候选。策略层只对**视角级失败**退休候选组；底盘/机械臂的**执行级失败**先交给运动恢复，恢复耗尽后才以执行失败终止，不在第一次失败时删除约 24 个未尝试候选。

## 2. 实现

`m2b/platform/isaac_sim.py`：

- `IsaacScanConfig.base_recovery_attempts = 1`：首次失败后最多重试 1 次。
- `base_recovery_settle_updates = 20`：重试前停车稳定 20 个 `app.update()`。
- 重试时从**实测底盘位姿**重新调用 `_plan_base_for_target`，而不是复用旧路径。
- 姿态超限（`tilt_exceeded`）**不重试**，直接返回 `base_tilt_exceeded`，避免侧翻后继续执行。
- 失败 detail 记录 `base_recovery_runs`，每次尝试的路径长度、updates、超时、位置误差、倾角独立保存。

`m2b/platform/policies/local_greedy.py`：

- `view_safety_rejected:*`、`arm_ik_failed*`、无效观测：调用 `on_failure` 退休该 `group_key`。
- `base_move_incomplete` / `base_tilt_exceeded` / 其他底盘执行失败：不立即退休。
- 重试耗尽仍失败时，由 runner 的连续失败预算终止，而不是把暂态故障伪装成“策略没有可行视角”。

## 3. 终止层面的配套

`m2b/platform/runner.py`：

- `STOP` 不计为失败，不再触发连续失败计数。
- 无候选/全不可行/全 IK 失败 -> `STOP_NO_FEASIBLE_VIEW`。
- 明确低增益 -> `STOP_LOW_GAIN`（只有策略显式给出 `stop_reason` 时才使用；生产 `min_gain=0.0` 下不会伪造该分支）。
- 连续执行失败 -> `STOP_EXECUTION_FAILURE`。
- 预算耗尽 -> `STOP_BUDGET`。
- 任意其他策略停止 -> `STOP_POLICY`。
- 每步记录 `attempt.outcome`、`capture.attempted/valid/fused`；终止对象记录计数器，不覆盖旧 `steps`。

## 4. 证据

`runs/m2b3_episodes/m2b4_after_A0_20261115_132243/episode.json`：

```text
termination.terminated_reason = STOP_BUDGET
decision_steps = 12
action_attempts = 12
successful_actions = 12
valid_scan_captures = 12
invalid_scan_captures = 0
motion_failures = 0
consecutive_failures = 0
```

同一轮 trace 的 `base_local_000008.csv` 显示修复后 274 updates 到位（0.0347 m），而不是旧版 1220 updates 后 1.55 m 位移和 90.82° 倾角。

## 5. 边界

- 这不是完整导航栈：没有逐路点碰撞复查，没有接触力/力矩估计，没有对已倾覆底盘的自动扶正。
- 恢复只覆盖“未到位/超时”且未倾覆的情况；不覆盖底盘被卡死、轮子打滑导致长期零进度。
- 轨迹重试上限为 1，属于保守实现；没有证明对所有失败类型都足够。
- `base_move_incomplete` 在重试耗尽后仍会作为执行失败上报；不会改写为 `policy_stop`。
