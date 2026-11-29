# M4-3.2 Batch 2A · R1–R4 数据完整性报告

日期：2026-11-21
主运行：`runs/m3_2_2/b2a_r1_r4_regression12_20261121_173010`
补充运行：`runs/m3_2_2/b2a_r1_r4_integrity3_20261121_173229`（`--record-steps --integrity --save-map`）

## 结论摘要

| 链 | 结论 | 关键证据 |
|---|---|---|
| A 运动安全 | PASS | 4,553 tick；R2/R3/R4 均在真实/诊断运行中生效 |
| B 观测质量 | PASS | 丢弃帧后地图三数组变化 0；`update` 0 次 |
| C 地图版本 | PASS | 七版本与快照 7/7 一致；内容变才涨 |
| D Snapshot/Candidate | PASS（EXPAND 未触发） | 快照 ID 唯一、ordinal 1→2、池闭包 CLOSED |
| E Session 持久化 | **FAIL（1 项）** | 安全停止步无 session；recorder 报告 `INCOMPLETE`（decision_ref） |
| F 完成/终止语义 | PASS | `STOP_UNCERTAIN`、`allowed=false`、失败计数 0 |

## A. 运动安全链

- R1：`runs/m3_2_2/b2a_r1_r4_regression12_motion/base_attitude.csv`，4,553 行，
  99.609 s，45.7 Hz；首 0.2284°，末/最大 25.0161°；>12° 27 tick，>20° 16 tick（窗口 0.266 s）。
- R2：步 1 `base_attitude_drift`：before 0.2852°、after 25.0161°、Δ24.7309°、yaw 增长 6.174°，
  `reasons = [tilt_drift_exceeded, absolute_tilt_exceeded, yaw_drift_exceeded]`。
- R3：诊断运行在 25.0161° 时 `allowed=false / base_tilt_exceeded`，motion backend 0 调用。
- R4：诊断运行日志 `every candidate marked infeasible`，`feasible_candidate_count=0`，0 运动。
- 安全停止后无下一轮执行：`decision_steps=1`，`steps_run=2`，循环 break。

## B. 观测质量链

| 检查 | 结果 |
|---|---|
| 异常帧是否被丢弃 | 是：`capture_discarded:yes`，`simulator._pending is None` |
| 是否进入融合 | 否：`InstrumentedSimulator.update()` 未被调用（`update_calls=0`） |
| 地图是否变化 | 否：`map_before` vs `map_after` 的 `state/dirs/done` 变化均 **0** |
| 正常帧对照 | 步 0 变化 2,098 / 828 / 288（确实融合） |
| 点云是否增加异常帧 | 否：最终 1,300 点、`n_frames=2` |

逐步地图对来自 `--record-steps` 的 `steps/step_000{0,1}/reconstruction/{map_before,map_after}.npz`。

## C. 地图版本链

| step | map_version | map_content | env_version | env_content | state | evidence | candidate_pool |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 0 | 1 | 1 | 1 |
| 1 | 2 | 1 | 1 | 1 | 2 | 2 | 2 |

- 版本语义：`map_version=ACCEPTED_OBSERVATION_COUNT`、`env_version=LEGACY_COUNT_SIGNATURE`、
  `map_content/env_content=CONTENT_VERSION`（`INCREMENTAL_VOXEL_DIFF`，`state/dirs/done`）、
  `state_version=CALL_COUNT`、`evidence_version=EVIDENCE_STATE_VERSION`、`candidate_pool_version=POOL_SIGNATURE_VERSION`。
- 快照 metadata 的七版本与 `versions_step_0000.json` 逐值一致（7/7 全 True）。
- `versions_step_0001.map_delta` 显示 `target_changed=true / env_changed=true`：
  这是步 0 融合在步 1 开始时的提交，不是异常帧的写入。
- 安全停止步没有新内容：`new_surface_voxels=0`、`map_version` 保持 2。

## D. Snapshot 与 Candidate 链

| 检查 | 结果 |
|---|---|
| 快照唯一性 | `snap_s0000_…r0001`、`snap_s0001_…r0002`，2 个唯一 ID |
| ordinal | 1、2，session 树 `_ordinal.json` 一致 |
| 池版本 | 1 → 2；`reference_set.closure_status=CLOSED` |
| 候选追溯 | 选中候选 `gc_pool_m2b1_section_x+0.00_s-1` 存在于 `candidates_s0000.json`（True） |
| 旧候选误用 | 未发现：每步决策引用当步快照 |
| Stale Guard | 未触发（无 stale 事件），终止原因不是 stale |
| EXPAND | 本轮未触发，**未验证新池版本与第二快照身份**（单测覆盖） |

## E. Session 持久化（失败项）

**默认 session（主运行）**

- `manifest.counts`：snapshots 1、decisions 1、execution_results 1、metrics 1、world_states 1、candidates 1。
- `manifest.steps` 长度 1，仅 step0；step1 的 `session_paths={}`。
- 安全停止信息仍在 `m3_2_2_loop.json → loop.steps[1]`（`execution_status=safety_stopped`、notes）与
  `termination`。

**开启 `--record-steps --integrity`（补充运行）**

- `steps/step_0001/step.json` 状态 `safety_stopped`，notes 含 `capture_discarded:yes`、`tilt_delta_deg`。
- `session_integrity_report.json`：**INCOMPLETE**，1 error：
  - `decision_ref`：`steps/step_0001/decisions/attempt_00/decision.json` 引用的
    `snap_s0001_map0002_c0001_p0002_r0002.json` 不在 `snapshots/`。
- 原因：session 的 snapshot/decision 写入在 execute 之后；安全停止在此之前 break，
  而 StepRecorder 的 decision attempt 已先写，形成悬空引用。

**仍然通过的部分**

- 40 个 JSON 文件全部可解析（0 失败）。
- 12 个 NPZ 全部可加载（0 失败）：observation、map_before/after、delta、target checkpoint。
- env store `verify()` 返回空问题列表；checkpoint v0 + delta v1 可重放。
- target map checkpoint 存在且 `content_hash` 记录完整。
- 候选文件、metrics、world_state、snapshot 均可读。

## E2. 轨迹数据（R1）与 R2 端点法盲区

- 文件：`runs/m3_2_2/b2a_r1_r4_regression12_motion/base_attitude.csv`
  （`sample,monotonic_s,source,x_m,y_m,z_m,yaw_deg,tilt_deg`）。
- 4,553 行 + 表头，无缺列/空值；跨度 99.609 s（≈45.7 Hz），`source=app_update`。
- >3° 分段（`_scratch/b2a_final/tilt_excursions.py`）共 6 段：4.74°@0.64–0.92 s、7.03°@48.48–48.84 s、
  **11.71°@48.97–49.53 s**、3.13°@49.73–49.77 s、5.16°@98.66–98.86 s、25.02°@98.98–99.61 s。
- R2 只比较臂窗口前后端点（0.283°→1.315°），因此漏掉 11.71° 瞬态；峰值距 12° 门 0.29°。
  若“越限后回落”，当前实现不会 abort 也不会打 drift 标记。R1 逐 tick 数据能看到该峰值。
  建议下一轮把 R2 输入改为“臂窗口内逐 tick 最大 tilt + 端点变化”（复用 R1 recorder）。

## F. Completion 与终止语义

| 检查 | 结果 |
|---|---|
| 终止码 | `STOP_UNCERTAIN`（非 COMPLETE / BUDGET / EXECUTION_FAILURE） |
| `stop_report.allowed` | `False` |
| `stop_status` | `CONTINUE` |
| 普通失败计数 | `consecutive_failures=0`（安全停止不耗预算） |
| step 记录 completion | `completion_allowed=False` |
| 是否出现虚假 COMPLETE | 否 |

## G. 冻结区与哈希审计

| 项 | 结果 |
|---|---|
| 47 个 FROZEN 契约文件 | 未变（C1–C12、C14 PASS；C13「生产未变」FAIL 属预期，Batch 2A 已授权改生产） |
| Freeze MANIFEST | `m4-3.2-b1.2.1.freeze-manifest.1` / `49a369dc…7853c8`，未变 |
| Freeze Attestation | 未变 |
| 74 归档 | 逐文件哈希 0 差异（C12 PASS） |
| 62 冻结区 `.py`（`m2b/**`+`rgbd_recon/**`） | 62/62 逐文件一致：changed 0 / missing 0 / added 0（`FROZEN ZONE OK`） |
| 本批改动 | 仅 `tests/test_m4_3_2_b2a_safety_loop.py`（+2 用例）与文档；生产代码未改（R3 已满足） |

日志：`_scratch/b2a_final/final_freeze47.log`、`final_frozen62.log`、`full_suite.log`。

## H. 已知缺口与建议

1. **安全停止步不落 session**（P0 数据完整性）：建议在安全停止分支补写
   `world_state/snapshot/decision/metrics` + `append_step_link(status="safety_stopped")`，
   使默认 session 与 StepRecorder 引用闭合。属生产代码变更，需批准。
2. **EXPAND 未在真实运行验证**：建议下一次 12 步（R5 后）确保至少一次 EXPAND，核对新池版本与第二快照。
3. **StepRecorder 的 `motion/execution.json` 存 `repr()` 字符串**：可读性差、不可结构化解析；
   本次靠正则从字符串取 drift。建议后续改为结构化 dict（不影响本轮结论）。
4. **`map_version_after=0` 哨兵**：安全停止步的 loop 记录中该字段为 0，容易被误读为“地图回退”；
   建议统一写当前版本或 null 并加状态说明。
5. **R2 端点法盲区**：臂窗口内 11.71° 瞬态未被 drift 记录（距门 0.29°）；建议下一轮改为窗口内逐 tick 峰值判定，
   属算法变更，需批准。
