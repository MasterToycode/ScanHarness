# Session 持久化与引用完整性验收（Stage B）

- 日期：2026-11-21
- 任务：`m05583`（Stage B）——修复 Session 持久化与 `decision_ref` 悬空，为 12 步回归建立状态基础
- 结论：**PASS（限本阶段声明范围）**；进程崩溃恢复**未实现**，已明确披露，不计入通过项
- 单测：**Ran 1281 tests in 116.152 s — OK**（新增 11 例，`_scratch/stageB_full3.log`）

## 0. 一句话结论

正常闭环、安全中止、被拒 attempt、快照提交失败、Map Fusion 失败、Observation 生成失败、中途异常、重启重读 八类路径的 Session 记录现在都能被 `SessionIntegrityValidator` 正确解析：**不再出现 `decision_ref` 悬空**；安全中止写 `safety_stopped` 而非完成；融合失败不再被写成 `fused_map_v`。

## 1. 验收判据与结果

| # | 判据 | 结果 | 证据 |
|---|---|---|---|
| 1 | 正常执行持久化完整 | PASS | 真实 Isaac 2 步 `stageB_session2`：2 链接、integrity COMPLETE、0 issues |
| 2 | 安全中止持久化完整 | PASS（单测） | `TestSafetyStopPersistence`：STOP_UNCERTAIN、`safety_stopped`、引用齐全、COMPLETE |
| 3 | 异常退出有标记且不误判完成 | PASS（单测） | `session_abort.json`（step/error/id 集合，`recovery_supported=false`） |
| 4 | decision/execution/snapshot 关联正确 | PASS | manifest 每条链接逐字段核验；decision `based_on.snapshot_id` 存在 |
| 5 | Map Version 与 Snapshot 一致 | PASS | 真实 run：map 1→2，snapshot `map0001/map0002`；七版本向量随快照落盘 |
| 6 | 不重复提交/矛盾状态 | PASS | link 按 step upsert（升序、无重复）；重复步不产生第二条链接 |
| 7 | 未完成不得记成功 | PASS | 安全中止 status=`safety_stopped`；融合失败 notes=`fusion_failed:*`、增益不可用 |
| 8 | 失败注入可观测 | PASS | 快照失败→`session_errors`；全拒→无 `decision_ref`；融合/观测失败→错误记录或 abort |
| 9 | 冻结契约与生产边界 | PASS | 仅 `scan_loop_v2.py` + 测试；47 FROZEN 未变、62/62（1 个 R5.1 例外）、74 归档未变 |

## 2. 变更清单

| 文件 | 规模/哈希 | 说明 |
|---|---|---|
| `agent_harness/scan_loop_v2.py` | 108,335 B `b930c894d7a9372758600a9e68f920d4fb0b1848b261918ed47ecd959c235a2e` | helper + 调用点 + `run` 薄包装 + 融合失败诚实化 |
| `tests/test_m4_3_2_stageB_session.py` | 15,068 B `ed43c8a9bd900984a7db0aa46d188b7d2d94aeed30267d9921b4d94901a0dace` | 11 个回归用例 |
| `tests/test_m4_3_1_alignment.py` | 6,021 B `b9cd8ac8b3174a99e9736f12f55e3e30ada92de5563f5166d6f1fedc0e090e9c` | 源码内省目标 `run`→`_run_impl`（无语义变化） |
| `CLAUDE.md` | 44,010 B `9a4e25d8726dea0df5190bc39e3aadfde0af95346df9eb160794163737c10903` | 1281 单测 / +11 Stage B |

diff（相对 `_scratch/b2a_final/scan_loop_v2.py.bak`）：`_scratch/stageB/scan_loop_v2.stageB.diff`，24,590 B `6bc123b2ed0b8c7de3e83fdc6d30a87c6b0a92b714b3d11f92a28200ad9e2b35`，363 insertions / 44 deletions（`git diff --no-index`；项目无 git 仓库，故用文件级 diff）。

## 3. 测试结果

### 3.1 新增 11 例（全绿）

```text
tests.test_m4_3_2_stageB_session — Ran 11 tests in 6.4 s — OK
```

覆盖：正常两步 / link upsert / 重载 / 安全中止 ×2 / 被拒 attempt / 全拒 / 快照提交失败 / 融合失败 / 观测生成失败 / 中途异常。

### 3.2 红→绿

- RED：禁用 `_session_persist_snapshot`（模拟旧顺序）→ 9 例中 5 failures，日志 `_scratch/stageB_red.log`。
- 之后新增的融合/观测两例在实现融合诚实化前也会失败（`fused_map_v` 仍被写入）。

### 3.3 全量

**Ran 1281 tests in 116.152 s — OK**（`_scratch/stageB_full3.log`）。

## 4. 三类执行结果

### 4.1 正常执行（真实 Isaac，2 步）

```text
runs/m3_2_2/scan_session/run_stageB_session2_20261121_233619/
  stageB_session2_20261121_233619/
```

- 2/2 步 `executed_ok`，`STOP_BUDGET`，wall **113.641 s**，位置误差 0.0205 / 0.0145 m。
- `session_integrity_report.json`：status **COMPLETE**，checked 30，errors 0，warnings 0。
- `session_persistence_report.json`：`step_links=2`、`linked_steps=[0,1]`、`session_errors=[]`、`integrity_status=COMPLETE`、`crash_recovery_supported=false`。
- manifest 两条链接：

| step | status | snapshot_id | decision_id | execution_id |
|---|---|---|---|---|
| 0 | executed_ok | `snap_s0000_map0001_c0000_p0001_r0001` | `dec_…_s0000_a00` | `exe_…_s0000_00` |
| 1 | executed_ok | `snap_s0001_map0002_c0001_p0002_r0002` | `dec_…_s0001_a00` | `exe_…_s0001_00` |

### 4.2 安全中止（单测注入）

- `_DriftBackend` 注入 `base_attitude_drift.unsafe` → `STOP_UNCERTAIN`；最后一条链接 `status=safety_stopped` 且带 `execution_id`；snapshot/decision/execution 文件全部存在；integrity **COMPLETE**；`consecutive_failures=0`（不耗普通失败预算）。
- 未跑真实 Isaac 安全中止（避免为了造故障改生产）；该路径由单测覆盖，并在 §7 披露。

### 4.3 异常退出（单测注入）

- 第二次 `execute` 抛 `RuntimeError`：`session_abort.json` 存在，`step=1`、`recovery_supported=false`、错误文本保留；已完成 step 0 的引用仍可解析。
- `observation()` 中途抛错：同样写 abort 标记，前序链接可解析。

## 5. 引用完整性证据

- manifest → snapshot/decision/execution：逐链接 `is_file()` 通过，且 snapshot `metadata.snapshot_id`、decision `decision_id`/`based_on.snapshot_id`、execution `decision_id` 与 link 一致。
- StepRecorder `steps/step_*/decisions/attempt_*/decision.json`：所有 `based_on.snapshot_id` 在 session `snapshots/` 中存在（被拒 attempt 也成立）。
- 旧故障 run（`b2a_r1_r4_integrity3_20261121_173229`）保持 **INCOMPLETE**，未被改写；新逻辑只影响新 run。

## 6. 冻结、哈希与工程边界

- `verify_frozen_hashes.py`：62/62，`changed=1`（`m2b/platform/isaac_sim.py`，R5.1 既有例外），missing/added 0。
- `verify_frozen.py`：**13/14**；C1–C12、C14 PASS；C13「生产代码 287/287 未变」为 Batch 1 冻结时刻不变量，R5.1 起已有授权例外，预期 FAIL（不掩盖）。
- MANIFEST `49a369dcbe9b266e81bc97e352f4585ea1ac537956106cfb81b7ff95397853c8`、47 FROZEN、74 归档逐哈希未变；`rgbd_recon/**` 零改动。
- 真实 run 哈希：`manifest.json` `d4a4901732c0c01ada9f366f24210a4988f07bcbe6bd995c3883eceadc75bfe9`、`session_integrity_report.json` `5e8b7c1bc5f4d0785a6555ffecea3a606084f5df206637cb1ddd9db3256b59d5`、`session_persistence_report.json` `50482316d49c649229a7eee50cb8eaf54fa5eafbf8dbad7ac2ce04a5836a0323`。

## 7. 未实现/未验证（明确披露）

1. **进程崩溃恢复未实现**：只写 `session_abort.json`，不提供 resume；报告与 manifest 均标 `recovery_supported=false`。
2. **真实 Isaac 安全中止未跑**：由注入测试覆盖，不声称实机验证。
3. **无决策早退不写 manifest link**：没有 decision_id 可链；但被拒 attempt 引用的快照已存在，不产生悬空。
4. **Observation 非法但未抛错** 的语义仍由既有质量闸处理，本阶段未改其判定；#11 覆盖的是“未生成/抛错”。
5. **历史 run 不回填**：旧 INCOMPLETE 保留为证据，不重新评级。

## 8. 结论

- 按任务书声明范围：**PASS**。
- 不声称：崩溃恢复、长时运行稳定性、12 步可用性（Stage C 未启动）。
- 下一步（需人工批准）：Stage C 12 步 Isaac 回归（`r2_1_12step`，不得绕过保护）。

## 9. 复现命令

```powershell
# 定向测试
& D:\isaac\sim62\Scripts\python.exe -m unittest tests.test_m4_3_2_stageB_session -v

# 全量
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests

# 真实 2 步（已跑）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 2 --label stageB_session2 --config _scratch\m3_agent_b2a.yaml --record-steps --integrity --save-map runs\m3_2_2\stageB_session2_surface.npz

# 冻结检查
& D:\isaac\sim62\Scripts\python.exe _scratch\verify_frozen_hashes.py
& D:\isaac\sim62\Scripts\python.exe _scratch\m4_3_2_batch1_contract\verify_frozen.py
```
