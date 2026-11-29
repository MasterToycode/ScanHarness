# M4-3.2 R1–R4 测试报告

日期：2026-11-21
基线：1211 个单测（Batch 2A 结束）；本轮后 **1231 个，87.4 s，全部 OK**

> **2026-11-21 晚追加（最终闭环回归）**：新增 2 个 R3 专项用例（`TestR3StrongerEarlyStop`），
> 全量 **1233 OK / 92.3 s**；并用“临时禁用 gate”的变异验证测试有效性（红日志
> `_scratch/b2a_final/r3_mutation_red.log`），文件已逐字节恢复。详见
> `docs/M4_3_2_R1_R4_FINAL_REGRESSION_REPORT.md`。下文的 1231 数字保留为当次交付记录。


## 1. 先红后绿

### 1.1 红基线（实现前）

命令：

```powershell
& D:\isaac\sim62\Scripts\python.exe -m unittest `
  tests.test_m4_3_2_b2a_motion_trace `
  tests.test_m4_3_2_b2a_motion_safety `
  tests.test_m4_3_2_b2a_safety_loop
```

日志：`_scratch/b2a_r1_r4/red_r1_r4.log`
结果：`Ran 6 tests … FAILED (failures=2, errors=3)`

| 失败 | 原因（红） |
|---|---|
| `test_m4_3_2_b2a_motion_safety` 整模块 | `ModuleNotFoundError: agent_harness.motion_safety` |
| `test_unsafe_base_pool_has_no_executable_candidate` | `TypeError: LoopConfigV2 got unexpected 'safety_gate_enabled'` |
| `test_tilted_base_never_reaches_the_motion_backend` | 倾斜基座仍执行（steps=2） |
| `test_drifting_capture_is_not_fused_and_run_stops_safety` | 漂移帧仍被融合（`update_calls=2`） |
| `test_m4_3_2_b2a_motion_trace` | 模块不存在（导入即错） |

### 1.2 绿（实现后）

- 三个新模块：`Ran 20 tests … OK`（trace 3 + safety 12 + loop 5）
- 全量：`Ran 1231 tests in 87.414s — OK`（日志 `_scratch/b2a_r1_r4/full_final.log`）

## 2. 用例与覆盖

### 2.1 R1 `tests/test_m4_3_2_b2a_motion_trace.py`（3）

| 用例 | 断言 |
|---|---|
| 每 tick 采样 | 每次 `app.update()` 恰好 1 个样本；同时记录 tilt=25°、z=0.3、8 个字段齐全 |
| detach + save | detach 后更新不再采样；CSV 头部与行数正确 |
| 回退路径 | `app.update` 不可赋值时回退 `robot.world_from_base`，仍记录 tilt |

### 2.2 R2/R3/R4 单元 `tests/test_m4_3_2_b2a_motion_safety.py`（12）

| 组 | 用例 | 断言 |
|---|---|---|
| R2 | 臂窗口漂移 | before 0.2852° / after 25.016° → tilt 增量 >24°、yaw 增长 >5°、`unsafe=True` |
| R2 | 水平姿态 | 增量 <3° → `unsafe=False` |
| R2 | 姿态缺失 | `available=False`、`unsafe=True`、reason `attitude_unavailable` |
| R3 | 水平可执行 | `allowed=True`、`ALLOW` |
| R3 | 25° | `base_tilt_exceeded`、`SAFETY_STOP` |
| R3 | degraded 且自检不一致 | `robot_state_degraded`、拒绝 |
| R3 | degraded 仅因缺 chain | 放行并记 `robot_meta_degraded_non_base`（口径见实现报告 §4） |
| R3 | robot_state 缺失 | `base_attitude_unknown`、拒绝 |
| R3 | tilt 辅助函数 | 矩阵 12° 正确；`None` → `None` |
| R4 | 25° 过滤 | 全部候选 `feasible=False` + `base_attitude_unsafe` + diagnostics |
| R4 | 水平不过滤 | 候选 id/feasible 保持 |
| R4 | 姿态未知 | 全部 `base_attitude_unknown` |

### 2.3 闭环 `tests/test_m4_3_2_b2a_safety_loop.py`（5）

| 用例 | 断言 |
|---|---|
| 倾斜基座无运动 | R4 先清空可行池 → 终止于 `STOP_NO_FEASIBLE_VIEW/STOP_UNCERTAIN`，backend 调用 0、仿真执行 0 |
| gate 拦截（池可行） | `pool_safety_enabled=False` 时 25° 触发 gate：`STOP_UNCERTAIN`、reason `safety_gate:base_tilt_exceeded`、`execution_status=safety_stopped`、backend 0 调用 |
| 漂移帧丢弃 | backend 返回带 `base_attitude_drift.unsafe` 的失败 → `simulator.update` 0 次、`_pending is None`、终止 `safety_gate:base_attitude_drift` |
| 无 gate 时 R4 仍拦 | `safety_gate_enabled=False` 时 pool filter 生效，backend 0 调用，不出现 COMPLETE/BUDGET |
| 水平回归 | tilt 0.5° 正常运行，≥1 步、≥1 次执行、非 `STOP_UNCERTAIN` |

## 3. 与验收项对照

| 验收项（m03516） | 证据 |
|---|---|
| R1 逐 tick 姿态 | 单测 3 个 + Isaac run 4 553 样本（轨迹报告） |
| R2–R4 测试先红后绿 | §1 红日志；§2 绿结果 |
| 25° 漂移不产生有效融合帧 | R2 闭环用例 `update_calls=0`；Isaac `b2a_r1_trace3b` 步 2 `capture_discarded:yes`、地图不涨 |
| 99°/翻倒不触发底盘运动 | R4 闭环用例 backend 0 调用；Isaac `b2a_r4_pool4` 0 运动 |
| 水平状态不回归 | `TestLevelRegression` + 全量 1231 |
| 原 1211 测试全过 | `Ran 1231 … OK`（1211 + 20） |
| 短程 Isaac 后再申请 12 步 | 本轮跑 3 次短程（轨迹/R3/R4），未跑 12 步 |

## 4. 未覆盖 / 未证明

- 未做变异测试（本轮只做红→绿；门限常量已有直接用例）。
- 未用真实 chain 构造 degraded 自检不一致的闭环（fake world model `chain=None`；该分支由单元测试覆盖）。
- 未测多线程/多进程下 recorder（单进程仿真）。
- 未验证 3°/5° 阈值在更多样本上的假阳/假阴率（无标定集）。
- 未跑真实 VLM API、未跑 12 步。
