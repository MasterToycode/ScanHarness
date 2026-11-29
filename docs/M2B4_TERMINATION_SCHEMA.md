# M2-B4 终止与计数语义

## 1. 终止原因

| 代码 | 含义 | 判定位置 |
|---|---|---|
| `STOP_BUDGET` | 决策预算耗尽，仍有动作可能 | runner 循环自然结束 |
| `STOP_LOW_GAIN` | 策略显式报告低增益（生产 `min_gain=0.0` 下不应出现） | 策略 `stop_reason` |
| `STOP_NO_FEASIBLE_VIEW` | 无候选、全不可行、全 IK 失败、规划无解 | 策略 `stop_reason=no_feasible_view` |
| `STOP_EXECUTION_FAILURE` | 连续执行失败达到上限 | runner `max_consecutive_failures` |
| `STOP_POLICY` | 其他策略主动停止 | 策略 STOP |
| `STOP_QUALITY_SATISFIED` | 预留；当前未实现质量达标终止 | — |

旧 `terminated_reason="policy_stop"`、`"consecutive_failures"` 不再作为新 episode 的规范值；历史 run 不重写。

## 2. 计数器

`episode.json` 新增 `termination` 对象：

```json
{
  "terminated": true,
  "terminated_reason": "STOP_BUDGET",
  "detail_reason": null,
  "budget_exhausted": true,
  "budget": 12,
  "decision_steps": 12,
  "action_attempts": 12,
  "successful_actions": 12,
  "valid_scan_captures": 12,
  "invalid_scan_captures": 0,
  "motion_failures": 0,
  "safety_rejections": 0,
  "retries": 0,
  "consecutive_failures": 0,
  "max_consecutive_failures": 5,
  "last_failure_reason": null,
  "scan_completed": false,
  "reconstruction_quality_satisfied": null
}
```

定义：

- `decision_steps`：策略被调用并产生动作的循环次数；包含 STOP 所在步。
- `action_attempts`：执行器被调用的次数。
- `successful_actions`：`execution_status == "OK"` 的次数，不把无效观测算作成功动作。
- `valid_scan_captures`：观测有效并被接图的次数。
- `invalid_scan_captures`：观测无效的次数（质量闸拒绝也计入）。
- `motion_failures`：`base_*` / `arm_*` 执行失败次数。
- `safety_rejections`：共享安全层拒绝次数。
- `retries`：保留字段；当前恢复计数器独立记录，未在 runner 中累加。
- `consecutive_failures`：当前连续失败数；STOP 不计入。
- `last_failure_reason`：最近一次失败原因。
- `budget_exhausted`：是否由预算耗尽终止。
- `scan_completed`：动作级完成标志，不等于覆盖达标。
- `reconstruction_quality_satisfied`：预留，当前 `None`。

## 3. 每步记录

每一步新增：

```json
{
  "attempt": {
    "attempt_key": "attempt_0000",
    "outcome": "valid",
    "capture": {"attempted": true, "valid": true, "fused": true}
  }
}
```

`outcome` 只表示该动作是否产生有效观测；`capture.attempted` 表示动作是否涉及采集/观测；`capture.fused` 表示是否被接图。三者不互相替代。

## 4. 兼容性

- 保留 `steps` 列表、`evaluation`、`episode_id` 等旧字段。
- 旧字段 `captures` 的语义未修改，避免历史 run 的计数在报告中变化。
- 旧 episode 没有 `termination` 时，`EpisodeReplay` 仍可读取；新代码不伪造旧值。
- A0/A1/A2/A3 新 run 的计数以 `termination` 为准；旧 run 的 `null` 明确标注为历史缺口。

## 5. 已知缺口

- `retries` 尚未由 `base_recovery_runs` 自动汇总；目前重试次数在 `detail` 中。
- `STOP_LOW_GAIN` 与 `STOP_QUALITY_SATISFIED` 只是 schema 预留，未形成生产触发路径。
- `captures` 与 `valid_scan_captures` 的差异需在报告中解释，不能直接横比新旧 run。
