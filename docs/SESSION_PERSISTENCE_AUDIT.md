# Session 持久化与引用完整性审计（Stage B）

- 日期：2026-11-21
- 范围：`agent_harness/scan_loop_v2.py` 的 Session 写盘路径与 `agent_harness/world/session.py` 的链接语义
- 结论：**根因已复现并定位**；修改白名单与测试设计已提交。本文只记录审计与设计，验收结果见 `SESSION_PERSISTENCE_ACCEPTANCE.md`。
- 未实现：进程崩溃恢复（仅写中止标记并明确披露，不声称可恢复）。

## 0. 一句话结论

`decision_ref` 悬空不是单一写盘 bug，而是**“决策/执行记录先写、session 快照后写”的顺序问题**：所有在步末之前 `break` 的早退路径（安全中止、安全门、全拒、EXPAND 失败、stale 终止）只写了 `StepRecorder` 的 `steps/` 副本，没有把当步快照写进 `ScanSession`，导致 `decision.json` 里的 `based_on.snapshot_id` 指向不存在的文件。修复方式是在**快照构建后立即持久化**、**决策通过 Validator 后立刻写 decision**、**执行后写 execution 并 upsert 链接**，并让所有早退路径复用同一组幂等 helper。

## 1. 复现

对 2026-11-21 17:32 的真实安全中止 run：

```text
runs/m3_2_2/scan_session/run_b2a_r1_r4_integrity3_20261121_173229/
  b2a_r1_r4_integrity3_20261121_173229/
```

调用 `agent_harness/recording/integrity.py::SessionIntegrityValidator`：

```text
status = INCOMPLETE
issues = [IntegrityIssue(
  code='decision_ref', severity='error',
  message='snapshot file snap_s0001_map0002_c0001_p0002_r0002.json is missing from snapshots/',
  path='steps/step_0001/decisions/attempt_00/decision.json',
  step=1)]
```

同目录下 `steps/step_0001/step.json` 的状态是 `safety_stopped`，说明 StepRecorder 已写完该步；而 session 的 `snapshots/` 只有 step 0 的 `snap_s0000_map0001_c0000_p0001_r0001.json`。两侧文件都在，只是**没有进入同一个命名空间**。

## 2. 当前状态流（修复前）

```text
observe
  → 构建 snapshot（内存）
  → policy
  → validator
  → _rec_attempt（StepRecorder 写 attempt_XX/decision.json，引用 snapshot_id）
  → executor.execute
  → 安全中止 / 安全门 / 全拒 / EXPAND 失败 / stale 终止
       └─ break（未写 session 的 snapshot/decision/execution）
  → 正常步末：才写 world_state / snapshot / decision / execution / candidates / metrics
```

问题点：

1. **顺序颠倒**：attempt 记录在 `_rec_attempt` 内写，早于 session 快照；正常步里被拒 attempt 同样引用“尚未写入”的快照。
2. **早退绕过**：所有 `break` 分支没有 session 写盘，安全中止是已复现的一例。
3. **错误被吞**：`_session_record` 捕获所有写异常后只打日志并返回 `None`，调用方无法判断写成功与否。
4. **无中止痕迹**：异常退出时没有 `session_abort.json`，事后无法区分“安全中止”和“进程崩溃”。

## 3. 修改白名单

| 文件 | 改动 | 理由 |
|---|---|---|
| `agent_harness/scan_loop_v2.py` | 持久化 helper、调用点、`run` 薄包装、persistence report；融合异常不再记为 `fused_map_v` | 唯一需要改的生产文件 |
| `tests/test_m4_3_2_stageB_session.py` | 新增 9 个回归测试 | 覆盖正常/安全中止/异常/失败注入 |
| `tests/test_m4_3_1_alignment.py` | 源码内省目标 `run` → `_run_impl` | 仅因循环体改名，语义不变 |
| `CLAUDE.md` | 单测数与文件清单 | 工程记录 |

**不改**：R2.1/R5.1 监控与斜坡、IK/A*/NBV/StopGuard、`rgbd_recon/**`、47 个冻结契约文件、MANIFEST/Attestation/74 归档。

## 4. 新状态流（修复后）

```text
构建 snapshot
  → _session_persist_snapshot（写 world/snapshot/candidates/metrics，校验文件存在）
  → policy → validator
  → _session_persist_decision（写 decision + link=decision_pending_execution；
       若 snapshot 未持久化则拒绝写 decision 并记错误）
  → executor.execute
  → _session_persist_execution（写 execution + upsert link）
  → 任一早退分支：只更新 link 状态（safety_stopped / executed_ok / failed）
  → 步末：幂等 upsert（不重复写）
  → episode 结束：session_persistence_report.json
  → 异常：session_abort.json（含 step/error/id 集合，recovery_supported=false）
```

关键不变量：

- 任何 decision 的 `based_on.snapshot_id` 必须在写 decision 之前就存在。
- 每步最多一个 link；`append_step_link` 按 step upsert。
- 只有真实完成的执行才写 `executed_ok`；安全中止写 `safety_stopped`，不得写完成。
- id 集合（snapshot/decision/execution）由 loop 自己登记，持久化报告可核对。

## 5. 测试设计（11 类）

| # | 场景 | 注入方式 | 断言要点 |
|---|---|---|---|
| 1 | 正常两步 | mock_vlm + FakeScanSimulator | 引用全部存在；integrity COMPLETE |
| 2 | 链接去重 | 同上 | step 升序、无重复 |
| 3 | 重载 | `ScanSession` 重开 | link_report ok；三类记录可加载 |
| 4 | 安全中止 | `_DriftBackend` 注入 `base_attitude_drift.unsafe` | STOP_UNCERTAIN；safety_stopped；引用齐全；COMPLETE |
| 5 | 安全中止计数 | 同上 | `consecutive_failures==0` |
| 6 | 被拒 attempt + 备选 | 首个候选不可行 | attempt 快照已存在；COMPLETE |
| 7 | 全部决策被拒 | `max_policy_errors=1` | 无 decision_ref issue |
| 8 | 快照提交失败 | patch `record_snapshot` 抛错 | 记错误；不产生悬空 decision；integrity ≠ COMPLETE |
| 9 | 中途异常 | backend 第二次 `execute` 抛错 | 有 `session_abort.json`；已完成步引用仍可解析 |
| 10 | Map Fusion 失败 | patch simulator `update` 抛错 | 记 `fusion_failed`；不写 `fused_map_v`、不虚报点数；引用完整 |
| 11 | Observation 未生成 | `observation()` 在第 3 步抛错 | 有 abort 标记；前序 step 引用可解析 |

说明：Observation 非法/未生成由 #11（生成失败）与质量闸测试覆盖；#10 覆盖 Map Fusion 失败。真实 Isaac 安全中止未单独跑，安全中止路径由 #4/#5 覆盖。

## 6. 代码位置

- `agent_harness/scan_loop_v2.py`
  - `_session_record`、`_session_persist_snapshot/decision/execution`、`_persist_step`
  - `run()` / `_run_impl()`、`session_abort.json` 写入
  - `EXECUTION_BEFORE_FUSION` / 早退分支
- `agent_harness/world/session.py`：`append_step_link`（upsert）、`link_report`、`load_*`
- `agent_harness/recording/integrity.py`：`SessionIntegrityValidator`（本次未改）

## 7. 未解决与边界

1. **崩溃恢复未实现**：只写 `session_abort.json` 标记，`recovery_supported=false`。
2. **无决策早退**（validator 全拒、EXPAND 失败等）不写 manifest link——没有 decision_id 可链；但 attempt 引用的 snapshot 已存在，不会悬空。
3. **旧 session 不改写**：`integrity3` 保持 INCOMPLETE，作为历史证据；新逻辑只影响新 run。
4. **真实 Isaac 安全中止未跑**：避免为了造故障而改生产；由单测注入覆盖。
5. mapper 层的 `map_version_before/after` 语义沿用原实现，本阶段未重定义。

## 8. 复现命令

```powershell
# 对旧 run 复现悬空
& D:\isaac\sim62\Scripts\python.exe -c "from agent_harness.recording.integrity import SessionIntegrityValidator as V; print(V('runs/m3_2_2/scan_session/run_b2a_r1_r4_integrity3_20261121_173229/b2a_r1_r4_integrity3_20261121_173229', episode_id='b2a_r1_r4_integrity3_20261121_173229').validate(write_report=False).status)"

# 新测试
& D:\isaac\sim62\Scripts\python.exe -m unittest tests.test_m4_3_2_stageB_session -v
```
