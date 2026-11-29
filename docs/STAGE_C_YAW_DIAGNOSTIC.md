# Stage C-Diag — Retract 阶段 Yaw 漂移的逐 Tick 观测诊断

**日期**：2026-11-22
**状态**：观测诊断完成；未修改控制器、未改阈值、未实施 R5.2；Stage C 维持 **BLOCKED**
**代码范围**：仅 `m2b/platform/isaac_sim.py`（R5.1 起的既有冻结例外），环境变量启用，默认关闭
**关联任务**：m06075（Stage C-Diag 任务书）、m06118（实现方案批准补充）

---

## 0. 一页结论

Stage C 第 3 次尝试在 **retract** 阶段触发 `yaw_drift_exceeded`（相位内 +5.775°）。本轮用独立、默认关闭的逐 tick 观测证明：

1. **retract 开始前不存在可解释的残余角速度**：结束后 20 tick 稳定期内 yaw rate 约 **−0.008 °/s**、底盘 `wz` 约 **−0.0037 rad/s**、轮速 ≤ **0.015 rad/s**。因此"前一次底盘运动未停稳"（假设 B）**可排除**。
2. **yaw 是在 retract 期间产生的**：早期（tick 1–13）为与臂大关节运动同期的小幅振荡（最大 −8.5 °/s、正峰 +9.4 °/s）；**晚期 tick 47–60 持续正转 +4.88°，峰值 37.0 °/s**，全程净 +5.775°，在 tick 60 首次越过 5° 门。
3. 晚期正转同时伴随 **底盘 z 抬升 7.9 mm、vx 0.386 m/s、wz 0.587 rad/s、tilt 1.446°**，而**轮子目标速度恒为 0、实测多数 <0.01 rad/s**：底盘在几乎不滚轮的情况下平移与偏航，属打滑/瞬时失接触，不是轮速驱动。
4. **两次独立运行逐值一致**（yaw/tilt/z/vx/wheel/wz 差异为 0），且与未开启诊断的 Stage C 运行逐 tick 轨迹相同（1,071 个 arm tick，yaw/tilt 差 0）。
5. 关节 effort 接口在 Isaac 位置驱动下恒返回 0，已全部标 `unavailable`，不伪造；因此"yaw rate 与 effort 的直接相关"**无法回答**，只能用关节位置/速度时序作代理。

证据强度：**B 排除 = 高置信**；**A（retract 臂反作用为触发）= 中高置信**；**D（接触/求解放大）= 无法排除、可能**；不宣称已定位到唯一物理机制。

---

## 1. 任务与边界

只做观测诊断，回答六问（见 `STAGE_C_YAW_CAUSAL_ANALYSIS.md`）。不做：

- 不修改臂轨迹、底盘指令、`motion_wiring`、`motion_safety`、`scan_loop_v2`、StopGuard、IK/A*/NBV、阈值；
- 不额外驻车/制动/重规划；
- 不改 R2.1/R5.1 已验收语义；
- 不宣布 Stage C 通过，不进入 R5.2。

新增行为仅在 `M4_3_2_DIAG_DIR` 设置时生效；未设置时零额外传感器读取、零文件写入，`_drive_to` 的 `drive.step(20)` 保持原调用。

---

## 2. 方法

### 2.1 独立 CSV

新增 `stage_c_yaw_diag_ticks.csv`（每 run 一份），**不扩展** arm-window CSV、不改 `agent_harness/motion_safety.py`。

采集点：

| 时点 | `sample_role` | 说明 |
|---|---|---|
| 底盘速度下发归零后的稳定期 | `settle` | `drive.stop()` 后 20 次 `step(1)`，逐 tick |
| retract 起点 | `pre_retract` | 写入目标起始姿态/关节 |
| retract / drive_arm 全程 | `tick` | 每个 physics tick |
| 安全停止最后一 tick | `tick`（`safety_status=stop_requested`） | 写入后 flush + summary |

### 2.2 字段（48 列）

`diag_seq, run_id, action_id, step_index, step_index_source, phase, sample_role, diag_phase_window_id, physics_tick, arm_physics_tick, phase_tick, host_time_s, sim_time_s, x_m, y_m, z_m, yaw_deg, pitch_deg, roll_deg, tilt_deg, yaw_rate_fd_deg_s, vx_mps, vy_mps, wz_rad_s, wheel_left_actual_rad_s, wheel_right_actual_rad_s, wheel_left_target_rad_s, wheel_right_target_rad_s, q0..q5, dq0..dq5, effort0..effort5, safety_status, note`

- `step_index`：从 `plan_(\d+)` 推断为 0-based，`step_index_source=plan_id_inferred`；不可推断时 `unavailable`。
- `diag_phase_window_id`：诊断侧独立窗口号（`<action_id>:wN`），**不声明**与原 arm-window `phase_window_id` 相同；Join 用 `(action_id, arm_physics_tick)`。
- 读取失败/非有限值一律字符串 `unavailable`，不写 0。
- effort 全零时统一 `unavailable` 且 `note=efforts_unavailable(api_reports_zero)`。

### 2.3 时钟与 Join

- `physics_tick`：从 `execute` 起每次 `app.update` 递增，与仿真推进一一对应；
- `arm_physics_tick`：从 `_begin_arm_window` 起递增，与 arm-window CSV 的 `physics_tick` 同源；
- 验证：两次 run 与 arm-window CSV **1071/1071** 行匹配，最大 Δyaw **4.99e-10°**、Δtilt **4.43e-12°**（仅浮点格式差）。

与未开启诊断的 Stage C run 比较：候选动作序列、位置误差、地图版本、最终 coverage 逐值相同；1,071 个 arm tick 的 yaw/tilt **差为 0**。

---

## 3. 代码改动（`m2b/platform/isaac_sim.py`）

| 位置 | 内容 |
|---|---|
| 文件头 | `import csv/json/os/re` |
| 常量 | `DIAG_DIR_ENV=M4_3_2_DIAG_DIR`、`DIAG_RUN_ENV=M4_3_2_DIAG_RUN_ID`、`DIAG_CSV_NAME`、`DIAG_UNAVAILABLE`、`DIAG_JOINT_FIELDS`、`DIAG_FIELDS` |
| 工具函数 | `diag_is_enabled`、`parse_step_index`、`diag_number`、`diag_pitch_roll_deg`、`diag_yaw_rate_deg_s` |
| `_DiagTickWriter` | 懒建目录、header 去重、缺字段填充、32 行 flush、`summary()` |
| `IsaacScanSimulator` | `_diag_init/_diag_read_state/_diag_record/_diag_write_summary/_diag_report` |
| `execute` | 设置 action 上下文与 step 索引 |
| `_begin_arm_window` | 铸 `diag_phase_window_id`、写 `pre_retract` |
| `_arm_tick` | 先调安全 hook，再写 `tick` 行（含 `safety_status`） |
| `_drive_to` | 关闭时保持 `drive.step(20)`；开启时 `20×step(1)` 逐 tick 写 settle |
| `_execute_move_to_view` recovery settle | 同上逐 tick |
| `evaluate` | 写 `stage_c_yaw_diag_summary.json` 并落 `diag` payload |

**关闭路径**：`_diag_init` 在 env 未设置时 `writer=None`；所有写入点判空；`_drive_to` 的 `step(20)` 原样保留。测试验证关闭时无文件产生。

**已知修复**：单测用 `object.__new__` 构造的 simulator 没有 `_diag_writer`，全部访问改 `getattr`；`parse_step_index` 支持裸 `plan_0001`。

---

## 4. 运行

配置：`_scratch/m3_agent_b2a.yaml`（versioning 全开、env_store、checkpoint_every=2），`mock_vlm`，3 步，R2.1/R5.1 全开。`M4_3_2_DIAG_DIR` 指向 run 目录，`M4_3_2_DIAG_RUN_ID` 标 run id。

| run | 目录 | 结果 | 墙钟 | diag 行 | arm tick | 采样均值/最大 |
|---|---|---|---|---|---|---|
| b1 | `runs/m3_2_2/r2_1_yawdiag_b1_20261122_121950` | 3 次尝试，第 3 次 retract 安全停止；integrity COMPLETE | 113.417 s | 1116 | 1071 | 0.932 / 2.119 ms |
| b2 | `runs/m3_2_2/r2_1_yawdiag_b2_20261122_122203` | 同上，逐值一致 | 113.745 s | 1116 | 1071 | 0.927 / 2.375 ms |
| Stage C（无诊断对照） | `runs/m3_2_2/r2_1_12step_20261121_235225` | 同上 | 117.725 s | — | 1071 | — |

诊断开启后墙钟为 113.4/113.7 s，低于对照 117.7 s 但落在重复运行方差内（Stage C 重复运行为 110.9 s）；**判定依据是 tick 数、控制目标、姿态轨迹逐值一致**，不是墙钟。

丢样：0；`physics_tick` 连续；`diag_seq` 单调。

---

## 5. 交付物

- `docs/STAGE_C_YAW_DIAGNOSTIC.csv`：两次 run 合并 2,232 行、48 列（1,420,987 B）。
- `runs/m3_2_2/r2_1_yawdiag_b1_diag/`、`..._b2_diag/`：原始 `stage_c_yaw_diag_ticks.csv` + `stage_c_yaw_diag_summary.json`。
- 本文件：方法与实现。

## 6. 复现

```powershell
$env:OMNI_KIT_ACCEPT_EULA='YES'
$env:M4_3_2_DIAG_DIR='runs\m3_2_2\r2_1_yawdiag_b1_diag'
$env:M4_3_2_DIAG_RUN_ID='r2_1_yawdiag_b1'
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 3 --label r2_1_yawdiag_b1 --config _scratch\m3_agent_b2a.yaml --record-steps --integrity --motion-trace-dir runs\m3_2_2\r2_1_yawdiag_b1_motion
```

---

## 7. 限制

1. **effort 不可用**：Isaac 位置驱动下 `get_dof_efforts()` 恒 0，已标 `unavailable`；Q4 只能用关节速度/位置代理。
2. **无接触力/轮扭矩传感**：无法区分"臂反作用直接推动"与"接触摩擦/求解放大"。
3. **无 IMU 角速度真值**：`wz` 来自根速度 API，yaw rate 用相邻 tick 的 yaw 差分。
4. **单场景、单任务、两 run**：结论限于 `m2b1_workcell` + 当前底盘/臂参数。
5. 未在轮子滚动状态下重复本诊断；plan_0001/0002 的对照来自同一 run 内的其他 retract。

## 8. 不声称

- 不声称找到唯一物理机制；
- 不声称 yaw 漂移已消除或 Stage C 可通过；
- 不声称 B 假设之外的所有替代解释已排除（D 仍可能）；
- 不声称改控制器/阈值是正确修复——最小修复建议见因果分析文档，需另批。

---

## 9. 交付哈希与核验

| 对象 | 大小 | SHA256 |
|---|---|---|
| `m2b/platform/isaac_sim.py`（改前 = `b5b05ad5…f9c66`，R5.1/R2.1 版本） | 97,202 B | `92997314d50a0da197d6fa49b36cb30ba223c792d66a27a48464b8bbe74ca1ae` |
| `tests/test_m4_3_2_stage_c_yawdiag.py` | 5,380 B | `436d8dea0fc91e714c990f07334fda71c00954347f4cd515fbd391f7ff88687f` |
| `docs/STAGE_C_YAW_DIAGNOSTIC.csv` | 1,420,987 B | `4727352aa8d1f815b282fc316f780f4bfccced33edc2cd21b3c76eb51f227333` |
| `docs/STAGE_C_YAW_CAUSAL_ANALYSIS.md` | 8,879 B | `481a2d3c3ecd42da9e03c061b0cd0692fa366a370de2479a1565fee298977de0` |

- 全量单测：**Ran 1290 tests in 116.872 s — OK**（`_scratch/stage_c_diag_full3.log`）。
- 冻结区：62 文件 `changed=1`（`m2b/platform/isaac_sim.py`，R5.1 起的授权例外），missing/added 0；47 FROZEN 13/14（C13 为 Batch 1 时刻不变量，预期 FAIL）；MANIFEST `49a369dc…7853c8`、74 归档未变（日志 `_scratch/stage_c_diag_frozen62.log`、`_scratch/stage_c_diag_freeze47.log`）。
- 变更 diff：本轮开始前未单独留 `isaac_sim.py` 副本（项目无 git），因此以「改前哈希 + §3 变更清单 + 改后哈希」记录；未用人工重建 diff 冒充精确补丁。此点在报告中如实披露。
