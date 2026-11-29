# M2-B4 最终报告

## 1. 结论

M2-B4 的两个目标已完成到可验证范围：

- **底盘执行可靠性**：A0 在真实 Isaac 中从“第 8 步绕圈并侧翻、11 步提前 STOP”变为 **12/12 成功、12 个有效采集、0 底盘失败**；24 步同样 **24/24 成功**。
- **终止语义**：新增 `STOP_BUDGET / STOP_LOW_GAIN / STOP_NO_FEASIBLE_VIEW / STOP_EXECUTION_FAILURE / STOP_POLICY`，`termination` 对象写入 `episode.json`；STOP 不再被算作失败，A2/A3 的安全拒绝和 A0 的底盘失败不再混成同一个 `policy_stop`。

本轮**没有**提升覆盖到 50%/60%。A0 12 步 GT visible 0.32776，24 步 0.37382；A0–A3 的差异主要由轨迹改变和安全拒绝造成，不能作为覆盖率优化结论。

## 2. 根因与修复

失败动作 `local_000008` 的计划路径只有 0.10 m，但起点航向误差 -2.78 rad；旧控制器仍给 0.055 m/s 线速度，同时以饱和角速度转向，导致边转边走、1.55 m 绕圈，最终侧翻到 90.82°。详细证据见 `docs/M2B4_BASE_MOTION_AUDIT.md`。

修复：

- 航向误差 >35° 时线速度置零，先原地对齐；
- 每步读实际底盘倾角，>12° 立即 abort；
- 未到位/超时先停车稳定，重新从实测位姿规划并重试 1 次；
- 底盘执行失败不再立即退休整组候选，只有视角级失败退休；
- `--motion-trace-dir` 保存逐 update 轨迹。

## 3. 结果

### A0 修复前后

| 项 | 修复前 | 修复后 12 | 修复后 24 |
|---|---:|---:|---:|
| 决策步 | 11 | 12 | 24 |
| 有效采集 | 9 | 12 | 24 |
| 底盘失败 | 2 | 0 | 0 |
| 终止 | 旧 `policy_stop` | `STOP_BUDGET` | `STOP_BUDGET` |
| GT visible | 0.26138 | 0.32776 | 0.37382 |
| 底部覆盖 | — | 0.20333 | 0.22287 |

### A0–A3（12 步，6 万点抽样离线 GT）

| 组 | 有效采集 | 安全拒绝 | GT visible | 底部覆盖 |
|---|---:|---:|---:|---:|
| A0 | 12 | 0 | 0.32776 | 0.20333 |
| A1 质量门 | 12 | 0 | 0.32776 | 0.20333 |
| A2 安全门 | 10 | 2 | 0.27102 | 0.08081 |
| A3 质量+安全 | 10 | 2 | 0.27102 | 0.08081 |

A2/A3 的拒绝原因均为 `view_safety_rejected:camera_inside_base`。安全门减少了可用视角，因此覆盖下降；本轮不据此判断安全门的最终收益，它还需要与候选生成/可达性联合设计。

## 4. 终止与恢复

`episode.json` 现在包含：

```json
{
  "termination": {
    "terminated_reason": "STOP_BUDGET",
    "budget_exhausted": true,
    "decision_steps": 12,
    "action_attempts": 12,
    "successful_actions": 12,
    "valid_scan_captures": 12,
    "invalid_scan_captures": 0,
    "motion_failures": 0,
    "safety_rejections": 0,
    "consecutive_failures": 0
  }
}
```

- STOP 不再计入 consecutive failures。
- 无可行视角 -> `STOP_NO_FEASIBLE_VIEW`；预算耗尽 -> `STOP_BUDGET`；连续执行失败 -> `STOP_EXECUTION_FAILURE`；策略主动停止 -> `STOP_POLICY`。
- `STOP_LOW_GAIN` 仅由策略显式给出 `stop_reason` 时使用；生产 `min_gain=0.0` 下不伪造该分支。
- 详细 schema：`docs/M2B4_TERMINATION_SCHEMA.md`。

## 5. 测试与产物

- 188/188 单元测试通过：`runs/unit_tests_m2b4_final.log`。
- 独立底座运动测试（不经过策略、不读 GT，直接给左右轮速度）：直线 0.7447 m / 期望 0.75 m（-0.71%），倾角 0.229°；1.5 s 转向 43.016° / 期望 42.97°，倾角 0.280°。证据 `runs/m2b4_base_motion_test.json`。
- 关键 run：
  - 修复前 A0：`runs/m2b3_episodes/m2b4_before_A0_20261115_131119`
  - 修复后 A0 12：`runs/m2b3_episodes/m2b4_after_A0_20261115_132243`
  - 修复后 A0 24：`runs/m2b3_episodes/m2b4_after_A0_24_20261115_133511`
  - A0–A3：`runs/m2b3_episodes/m2b4_ab_A*`
- 轨迹：`runs/m2b4_traces_before/`、`runs/m2b4_traces_after/`、`runs/m2b4_traces_24/`、`runs/m2b4_traces_ab_A*/`。
- 报告：
  - `docs/M2B4_BASE_MOTION_AUDIT.md`
  - `docs/M2B4_TERMINATION_AUDIT.md`
  - `docs/M2B4_BASE_FIX_REPORT.md`
  - `docs/M2B4_RECOVERY_REPORT.md`
  - `docs/M2B4_TERMINATION_SCHEMA.md`
  - `docs/M2B4_TEST_REPORT.md`
  - `docs/M2B4_FINAL_REPORT.md`

## 6. 已知限制

- 有界重试的“失败后重试成功”分支未在真实 Isaac 中强制触发；代码路径与单测覆盖，但缺少真实故障注入。
- 没有完整机械臂 self-collision/连续轨迹碰撞证明；12° 倾角阈值是本轮实测阈值，不是通用稳定性证明。
- 没有真实深度噪声/位姿标定误差；FK/GT 仍是理想仿真。
- A0 修复后 GT 覆盖仍低于旧 M2-B 的 39%–42.75% 结果；轨迹改变、候选顺序变化和安全门都会影响覆盖，本轮不把底盘修复包装成覆盖提升。
- A0–A3 只做了 12 步，没有 24 步 A1–A3 对照；A1 与 A0 相同只说明本轮没有触发质量拒绝。

## 7. 停止点

代码、测试、轨迹、报告已落盘；M2-B4 到此停止，等待研究者验收。后续若继续，应先做真实故障注入与候选/可达性联合设计，不应直接在当前候选空间上加预算刷覆盖率。
