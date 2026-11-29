# M2-B4 测试报告

## 1. 单元测试

命令：

```powershell
cd D:\isaac\embodied_ai
D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -v
```

结果：`Ran 188 tests in 5.130s`，`OK`，日志 `runs/unit_tests_m2b4_final.log`。

新增/调整：

- `tests/test_m2b4_termination.py`：3 项
  - `STOP` 不计为失败，分类为 `STOP_NO_FEASIBLE_VIEW`；
  - 预算耗尽分类为 `STOP_BUDGET`；
  - `decision_steps/action_attempts/valid_scan_captures` 计数一致。
- `tests/test_m2b4_recovery.py`：4 项
  - `base_move_incomplete` 不退休候选组；
  - `view_safety_rejected:*` 退休；
  - `INVALID_OBSERVATION` 退休；
  - `MotionTracer` CSV 表头与行数。
- `tests/test_m2b3_quality_safety.py`：旧断言从 `consecutive_failures` 更新为 `STOP_EXECUTION_FAILURE`，并检查 termination 计数器。

## 2. 真实 A0 回归

### 修复前

`runs/m2b3_episodes/m2b4_before_A0_20261115_131119`

- 11 个决策步，9 个 valid capture，2 次底盘失败，1 次 STOP；旧代码没有 `termination`。
- GT：visible 0.26138，6 万点确定性抽样。

### 修复后 12 步

`runs/m2b3_episodes/m2b4_after_A0_20261115_132243`

- 12 个决策步，12 个 valid capture，0 motion failure，0 safety rejection。
- `termination.terminated_reason = STOP_BUDGET`，`budget_exhausted=true`。
- GT：visible 0.32776，bottom 0.20333，accuracy median 0.9547 mm，visible completeness median 2.7678 mm，Chamfer 5.6212 mm（6 万点抽样，离线评价）。

### 修复后 24 步

`runs/m2b3_episodes/m2b4_after_A0_24_20261115_133511`

- 24/24 决策步成功，24 个 valid capture，0 motion failure。
- `termination.terminated_reason = STOP_BUDGET`。
- GT：visible 0.37382，bottom 0.22287；accuracy median 1.1251 mm，Chamfer 6.2391 mm。

## 3. A0–A3 12 步对照

| 组 | 决策步 | 有效采集 | 底盘失败 | 安全拒绝 | 终止 | GT visible | 底部覆盖 |
|---|---:|---:|---:|---:|---|---:|---:|
| A0 无门 | 12 | 12 | 0 | 0 | `STOP_BUDGET` | 0.32776 | 0.20333 |
| A1 质量门 | 12 | 12 | 0 | 0 | `STOP_BUDGET` | 0.32776 | 0.20333 |
| A2 安全门 | 12 | 10 | 0 | 2 | `STOP_BUDGET` | 0.27102 | 0.08081 |
| A3 质量+安全 | 12 | 10 | 0 | 2 | `STOP_BUDGET` | 0.27102 | 0.08081 |

说明：

- A1 与 A0 相同，因为本轮没有触发质量拒绝；不能据此宣称质量门“无影响”。
- A2/A3 的 2 次安全拒绝均为 `view_safety_rejected:camera_inside_base`；拒绝后没有底盘失败，但可用视角减少，覆盖下降。
- 四组均未达到 50%/60%；本轮目标是运动可靠性与终止语义，不是覆盖率优化。
- 覆盖率数值为 6 万点确定性抽样后的离线 GT 评价；与历史全量点评价不可逐位横比。

## 4. 运动轨迹证据

- 修复前：`runs/m2b4_traces_before/base_local_000008.csv`，1220 updates，1.55 m 位移，90.82° 倾角。
- 修复后：`runs/m2b4_traces_after/base_local_000008.csv`，274 updates，0.0347 m 到位误差，无倾角 abort。
- 修复后 A0–A3 每组都有独立 trace：`runs/m2b4_traces_ab_A*/`。

### 独立底座运动测试

`probes/m2b4_base_motion_test.py` 不经过扫描策略、不读 GT，直接给左右轮速度：

```text
straight_distance_m = 0.74471   (expected 0.75, -0.71%)
straight_tilt_deg   = 0.2286
turn_yaw_deg        = 43.0156   (0.5 rad/s × 1.5 s = 42.97°)
turn_tilt_deg       = 0.2801
updates             = 430
physics_dt_s        = 0.0166667
```

证据：`runs/m2b4_base_motion_test.json`、`runs/m2b4_base_motion_test.log`。

## 5. 未完成/限制

- 没有单独构造“底盘被卡死且不可恢复”的真实场景，因此有界恢复的重试分支只由代码路径与单元测试覆盖，未在真实 Isaac 中强制触发。
- A0–A3 的 6 万点抽样评价用于速度；它不替代全量点云评价。
- 没有接真实相机噪声/位姿误差；所有 FK/GT 仍是理想仿真。
- 没有做 24 步的 A1–A3 对照，只做了 A0 24 步。
- 覆盖率下降的解释是轨迹与安全门改变，不是因果实验；不能据此得出“安全门有害”的结论。
