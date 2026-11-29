# M4-3.2 Stage C.1 — 诊断日志生命周期修复与回归收尾

日期：2026-11-22  
范围：只修诊断 CSV 的 flush/close/summary 生命周期；只读审计 Step 11 安全余量。  
结论：**PASS（限声明范围）**——诊断数据在正常/安全中止/异常路径均完整落盘；生产运动控制与冻结区未改；12 步运行未重跑。

---

## §0 一页结论

| 项 | 结果 |
|---|---|
| 缺失的最后 12 个 arm tick | 已修复：正常结束路径 flush + close + summary |
| 诊断 Summary | 生成 `stage_c_yaw_diag_summary.json`，20 个必需字段齐全 |
| Smoke（3 步，诊断开） | `stageC1_smoke3_final`：2 414/2 414 arm tick，0 缺失、0 重复，integrity **PASS** |
| Smoke（2 步，诊断关） | `stageC1_off2`：无 CSV、无 summary、`DIAGNOSTICS_DISABLED`；位置误差与开启时逐值相同 |
| 行为等价 | 前两步相机位置误差、每 action arm tick 数逐值一致；无额外 physics step |
| 定向测试 | 9 例，RED（32≠40）→ GREEN 9/9 |
| 全量测试 | **1 309 tests OK / 114.383 s**（最终代码复跑） |
| 冻结 | 62 文件 changed=1（`m2b/platform/isaac_sim.py`，R5.1 既有授权例外）；47 FROZEN 13/14（C13 预期 FAIL）；MANIFEST/74 归档未变 |
| Step 11 余量 | 无阈值被突破；joint 余量 6.5e-5 rad、phase-yaw 余量 1.18°、base 位置余量 0.056 m；发现 2 处判据口径不一致（未改） |

---

## §1 问题与根因

Stage C 的 12 步运行中，诊断 CSV 记录 9 464/9 476 个 arm tick，缺最后 12 个（9465–9476），且没有 summary JSON。

根因（只读审计确认）：

1. `scripts/run_m3_2_2_episode.py` 正常收尾只调用 `loop.run()` 与报告落盘，**没有调用 `simulator.evaluate()`**；诊断 writer 的 `_diag_report()` 从未执行。
2. `m2b/platform/isaac_sim.py::_DiagTickWriter` 每 32 行 `flush()` 一次。9 728 = 32 × 304，末尾 12 行留在 Python 缓冲区，进程结束时随文件对象回收而丢失。
3. 入口脚本没有异常路径的诊断收尾，也没有统一 summary。

影响：只影响最后 12 个 tick 的 wheel/dq/effort 列；R2.1 arm-window CSV 的姿态安全记录完整，Stage C 的安全判定不受影响。完整率 99.87%。

---

## §2 实施前审计（只读）

| 审计项 | 结论 |
|---|---|
| `_DiagTickWriter` | 懒打开；每 32 行 flush；`close()` 幂等（handle 置 None）；`summary()` 只含 rows/path/run_id |
| `_diag_report()` | flush → 写 summary → close；**不修改机器人、不推进 physics**；重复调用安全（flush/close 为空操作） |
| `simulator.evaluate()` | 除诊断外还计算地图评价 payload；范围大于本任务需要，**未采用** |
| runner 正常路径 | `main()` 内 loop.run 后直接写 report；无 finalize |
| runner 异常路径 | `except BaseException` 写 error 文件；无诊断 finalize |
| 生命周期 | simulator 在 try 内创建；`app.close()` 在 finally；诊断 writer 只由 simulator 持有 |
| 重复 finalize | 脚本侧用 `_c1_diag_finalized` 标记，第二次直接返回缓存（`ALREADY_FINALIZED`） |

结论：只改入口脚本即可安全实现，不需要动 `m2b/platform/isaac_sim.py`。

---

## §3 修改（生产文件仅入口脚本）

文件：`scripts/run_m3_2_2_episode.py`（27 073 B，SHA256 `5ee3004fb29b7bb05e4305827f6a0615834aa0dc1c83b91d847f8617c79ec78c`）。

新增模块级函数：

- `_diag_csv_rows(path)`：读 CSV。
- `_arm_window_ticks(dir)`：从 `arm_windows/*.csv` 提取每个 `action_id` 的 expected `physics_tick` 集合。
- `_finalize_diag(simulator, *, run_status, episode_dir, run_id)`：
  1. 解析 `simulator._inner`；无 writer → 返回 `None`（不创建任何文件）。
  2. 已 finalize → 返回缓存并把 `finalize_status` 标为 `ALREADY_FINALIZED`。
  3. 调用既有窄接口 `_diag_report()`（flush + close + 其自带 summary）。
  4. 读取 CSV，统计 tick/settle/pre、缺失、重复、step_index 不可用、first/last tick。
  5. 以 arm-window CSV 做 `(action_id, arm_physics_tick)` join；缺失/多余 action 记入 `join_mismatch_actions`。
  6. 生成 summary（20 个必需字段 + 诊断扩展），原子写 `stage_c_yaw_diag_summary.json`；写后回读校验 `summary_matches_csv`。
  7. 任何异常内部捕获并写 `finalize_status=ERROR` / `integrity_status=FAILED`；不抛出，避免掩盖原始异常。
- 调用点：
  - 正常：`loop.run()` 之后立即 finalize；`run_status` 取 `termination.stop_status`，并去掉 `StopStatus.` 枚举前缀。
  - 异常：`except BaseException` 中先 finalize（`run_status="ERROR"`），再写原有 error 文件；finalize 异常被吞，不覆盖原始 traceback。
- `report["diagnostics"]` 写入 summary 或 `{"diagnostic_enabled": false, "finalize_status": "DIAGNOSTICS_DISABLED"}`。

未修改：`m2b/platform/isaac_sim.py`、`agent_harness/**`、`rgbd_recon/**`、R2.1 监控、R5.1/R5.2 参数、IK/FK/A*/NBV、StopGuard、Session。

---

## §4 测试（先 RED 后 GREEN）

新增 `tests/test_m4_3_2_stage_c1_diag_finalize.py`（8 871 B，SHA256 `4800bf1511a062b8d2bc544eae01cd7763a1bc65b7b8022be4df846c58bd6854`），9 例：

| 用例 | 断言 |
|---|---|
| 正常结束 | 40 tick 中缓冲的 8 行在 finalize 后全部落盘；summary PASS |
| 安全中止 | 最后有效 tick 保留；`run_status=STOP_UNCERTAIN` |
| 异常路径 | 7 行全部可读；summary 写出；原异常不被诊断覆盖 |
| 重复 finalize | 第二次 `ALREADY_FINALIZED`，CSV 字节不变 |
| 诊断关闭 | 不创建目录/文件；返回 None |
| writer 失败 | `finalize_status=ERROR`、`integrity_status=FAILED`、flush/close false |
| 缺失 tick | 40 expected/39 written → missing=1、PARTIAL、action 进 mismatch |
| summary/CSV 一致 | 回读计数一致；step_index 不可用被计数 |
| 无 arm-window CSV | expected=unavailable、PARTIAL（不虚报 PASS） |

RED 证据：把 `_finalize_diag` 替换为 no-op 后，正常结束用例失败 `32 != 40`（`_scratch/stage_c1/red_unit.log`）；早期未加 `import csv` 时 7 个用例 NameError（已修）。  
GREEN：9/9 OK（`_scratch/stage_c1/green_unit.log`）。  
全量：**Ran 1309 tests in 114.383 s — OK**（最终代码复跑，`_scratch/stage_c1/full_suite_final.log`）。

日志副本：`docs/stage_c1_logs/{red_unit,green_unit,full_suite}.log`。

---

## §5 Isaac Smoke（原配置，2–3 步）

配置 `_scratch/m3_agent_b2a.yaml`（versioning 全开、env_store、checkpoint_every=2），`mock_vlm`，R2.1/R3/R4 全开，R5.1/R5.2 原参数，未改任何阈值。

### 5.1 诊断开启

| 项 | 值 |
|---|---|
| run | `runs/m3_2_2/stageC1_smoke3_final_20261122_194125` |
| 步数 / 终止 | 3 步 / `STOP_BUDGET` |
| 墙钟 | 171.828 s |
| 位置误差 | 0.019924012258237964 / 0.01449562625113897 / 0.014476728251554594 m |
| Session integrity | COMPLETE（45 文件，0 issue） |
| 地图 | v4，surface 2 133、done 767、est_coverage 0.3595874 |
| 诊断 CSV | `runs/m3_2_2/stageC1_smoke3_final_diag/stage_c_yaw_diag_ticks.csv`，2 480 数据行（2 414 tick + 60 settle + 6 pre），48 列 |
| 诊断 summary | `runs/m3_2_2/stageC1_smoke3_final_diag/stage_c_yaw_diag_summary.json`（与 CSV 同目录） |
| expected / written | 2 414 / 2 414 |
| missing / duplicate | 0 / 0 |
| join | 3/3 action 完全匹配，`join_mismatch_actions=[]` |
| first / last tick | 0 / 2 474 |
| flush / close | true / true |
| finalize / integrity | FINALIZED / PASS |
| summary 自校验 | `summary_matches_csv=true` |

### 5.2 诊断关闭

| 项 | 值 |
|---|---|
| run | `runs/m3_2_2/stageC1_off2_20261122_194446` |
| 步数 / 终止 | 2 步 / `STOP_BUDGET`，122.253 s |
| 位置误差 | 0.019924012258237964 / 0.01449562625113897 m（与 5.1 前两步逐值相同） |
| 诊断产物 | 无 CSV、无 summary；report 为 `DIAGNOSTICS_DISABLED` |
| Session integrity | COMPLETE（30 文件） |

### 5.3 行为等价

- 同一 action 的 arm tick 数完全一致（diagnostics on vs off）。
- 相机位置误差逐值相同（<1e-12）。
- `_drive_to`/`_drive_arm` 指令、关节顺序、R5.1/R5.2 参数未变。
- finalize 在 `loop.run()` 之后执行，**不增加 physics step**；诊断采样开销仍约 0.93 ms/tick（M2 实测），关闭时为 0。

---

## §6 Step 11 安全余量审计（只读，使用 Stage C 原始数据）

数据源：`runs/m3_2_2/stageC_r5_2_12step_20261122_135234/arm_windows/plan_0012_*.csv`、session `execution_results/*s0011*`、loop JSON。分析脚本 `_scratch/stage_c1/step11_audit.py`，结果 `_scratch/stage_c1/step11_audit.json`。

### 6.1 逐步余量（0-based step 编号）

| step | candidate | joint err / 0.03 | hold | base err / 0.15 | phase-yaw max / 5° | action-yaw / 5° | tilt / 12° |
|---|---|---|---|---|---|---|---|
| 0 | section | 0.028745 | 4 | 0.0905 | 0.009 | 86.11* | 0.849 |
| 1 | rel | 0.028838 | 5 | 0.1129 | 0.014 | 83.96* | 0.851 |
| 2 | overview | 0.029571 | 5 | 0.0695 | 0.013 | 57.26* | 0.850 |
| 3 | side_low | 0.027782 | 6 | 0.0710 | 0.024 | 56.98* | 0.850 |
| 4 | dir | 0.029132 | 3 | 0.0665 | 0.034 | 110.81* | 0.850 |
| 5 | dir | 0.026595 | 5 | 0.0930 | 0.014 | 89.62* | 0.467 |
| 6 | high | 0.029156 | 4 | 0.0685 | 0.005 | 74.73* | 0.378 |
| 7 | frontier | 0.028258 | 4 | 0.0626 | 0.010 | 55.80* | 0.849 |
| 8 | rel | **0.029943** | 6 | 0.0553 | 0.005 | 0.99* | 0.850 |
| 9 | overview | 0.026751 | 5 | 0.0751 | 0.006 | 24.02* | 0.852 |
| 10 | section | 0.028662 | 4 | 0.0950 | 0.020 | 114.97* | 0.850 |
| 11 | dir | **0.029935** | **24** | 0.0941 | **3.822** | **5.200** | **1.535** |

\* action-yaw 列是「动作开始到结束的绝对 yaw 变化」，包含底盘在 phase 之间转动的部分；R2.1 的 5° 门是 **phase-local**，上表 phase-yaw 才是被判据使用的值。step 11 的 5.20° 不应被读成“突破 5°”。

### 6.2 判定与解释

1. **joint error**：0.0266–0.02994，全部 <0.03。step 11 余量 **6.5e-5 rad（0.22%）**，但 step 8 余量更小（5.7e-5）。<br>这是停止条件的必然结果：`_drive_arm` 在首个 ≤0.03 的 tick 停止，final error 自然贴在阈值下沿；不是“反复逼近失败边界”。
2. **step 11 的特殊性**：hold 24 tick（其余 3–6）、tilt 1.535°、action drift 1.241°、phase-yaw 3.822° 均最高。arm ramp 286 tick，总 310 tick；arm 墙钟 6.15 s。base 位置误差 0.0941 m（余量 0.056 m），base yaw 误差 2.0102°。
3. **yaw 口径**：轨迹显示 drive_arm 末 12 tick yaw 从 −2.10° 加速到 −3.82°（末 tick 仍在变化），到 gate 5° 还有 1.18°；按当前 rate 约需再 0.14 s。phase-local 判据没有触发；**action-level 5.20° 超出 5°**，但契约 B 明确 yaw 保留 phase-local（tilt 才是 action-level）。这是定义差异，不是违规。
4. **base yaw 停止阈值**：`yaw_tolerance_rad` = 2.0° 只用于对齐循环的停止判断，不参与执行验收；step 11 最终 2.0102°、step 3 最高 5.6829° 均被接受。验收只看 base 位置误差（0.15 m）。这是另一处“阈值 ≠ 验收门”的口径差异，已在报告中披露，**未改**。
5. **可重复性**：12 步只跑了一次（本阶段禁止重跑）。step 11 的 yaw 行为是单次观测；step 8 的 joint error 更紧，说明 joint 贴阈值不是 step 11 独有。没有证据表明存在跨 step 的单调恶化趋势（tilt 除 step 11 外均 ≤0.852°）。
6. **候选相关性**：step 11 是 `gc_dir_p_16_9_6_00_060_+0.00`（direction-gap），但 step 4/5 也是 dir 类且 phase-yaw ≤0.034°，无法从单样本归因到候选类型。
7. **是否需要新实验**：不需要为此单独跑 Isaac；建议未来（需新授权）评估「收敛式停止（joint error 变化率）」与「action-level yaw 门」，不在本阶段实施。

### 6.3 与 Stage C 报告的口径澄清

Stage C 报告中的 `0.0725 m` 是 `pose_diagnostics.fk_position_error_m`（相机 FK 位置误差），**不是** base 位置误差；step 11 的 `base_error_m` 为 0.0941 m（阈值 0.15 m），相机位置误差为 0.0725 m（strict 0.10 m）。两者都未超限，但不可混用。Stage C 报告不改写，以本节为准。

---

## §7 工程完整性

| 项 | 结果 |
|---|---|
| 生产文件改动 | 仅 `scripts/run_m3_2_2_episode.py` |
| 新增测试 | `tests/test_m4_3_2_stage_c1_diag_finalize.py`（9 例） |
| 全量测试 | 1 309 OK / 114.383 s（最终代码） |
| 62 冻结文件 | 62/62 存在；changed=1（`m2b/platform/isaac_sim.py`，R5.1/R5.2 既有授权例外），missing=0，added=0 |
| 47 FROZEN 契约 | 13/14 PASS；C13「生产 287 文件未变」为 Batch 1 时刻不变量，预期 FAIL |
| MANIFEST | `49a369dcbe9b266e81bc97e352f4585ea1ac537956106cfb81b7ff95397853c8` 未变 |
| 74 归档 | 0 差异 |
| `rgbd_recon/**` | 零改动 |

哈希：

| 文件 | 大小 | SHA256 |
|---|---|---|
| `scripts/run_m3_2_2_episode.py` | 27 073 | `5ee3004fb29b7bb05e4305827f6a0615834aa0dc1c83b91d847f8617c79ec78c` |
| `tests/test_m4_3_2_stage_c1_diag_finalize.py` | 8 871 | `4800bf1511a062b8d2bc544eae01cd7763a1bc65b7b8022be4df846c58bd6854` |
| `docs/STAGE_C1_DIAG_INTEGRITY.csv` | 1 637 | `a1d0c0a956779d65349050954c96882532979857c76f1e195c47d044d3ff554d` |
| smoke diag CSV | 1 593 849 | `027f484cf698105b198a8a79e9ba3a0df6b7e9e53dc5cecad67953604e8fbab4` |
| smoke summary（diag 目录内） | 949 | `183371860ccdb2e7a8611c1c5a330e625efc815b288fae59f12b50eb8d14e655` |
| `docs/stage_c_yaw_diag_summary.json`（副本） | 1 084 | `3cda3bb0feaa5337a12b5be9060f27ba0bf215f4af9396d067427ab502ce8039` |

诊断完整性表：`docs/STAGE_C1_DIAG_INTEGRITY.csv`（21 项检查全部 PASS）。  
日志：`docs/stage_c1_logs/`。

---

## §8 已知限制（必须随结论一起读）

1. **进程被杀（SIGKILL/断电）未测试**：只覆盖正常结束、单测模拟的安全中止与同步异常；`flush` 不是 `fsync`，OS 崩溃仍可能丢最后缓冲。
2. **首个 tick 之前中止**：writer 尚未创建，不产生 summary（这是预期的“未启用/未采样”，不是 COMPLETE）。
3. 通过私有方法 `IsaacScanSimulator._diag_report()` 收尾；本阶段禁止改 `m2b/**`，因此未把它提升为公开 API。
4. 未真实触发 Isaac 安全中止（安全中止路径由单测 `_DriftBackend` 覆盖）；未重跑 12 步。
5. `summary_matches_csv` 是写后回读的自检，不是独立审计；独立审计见 `STAGE_C1_DIAG_INTEGRITY.csv`（脚本从 CSV 重建 join）。
6. Step 11 的 action-level yaw 5.20° 与 base yaw 2.01° 是**判据口径**披露，不代表当前安全门失效；本阶段未改阈值。

---

## §9 复现

```powershell
# 单测
& D:\isaac\sim62\Scripts\python.exe -m unittest tests.test_m4_3_2_stage_c1_diag_finalize -v
# 全量
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests
# 诊断开 smoke（3 步）
$env:M4_3_2_DIAG_DIR='runs\m3_2_2\stageC1_smoke3_final_diag'
$env:M4_3_2_DIAG_RUN_ID='stageC1_smoke3_final'
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 3 --label stageC1_smoke3_final --config _scratch\m3_agent_b2a.yaml --record-steps --integrity
# 诊断关 smoke（2 步）
Remove-Item Env:M4_3_2_DIAG_DIR; Remove-Item Env:M4_3_2_DIAG_RUN_ID
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 2 --label stageC1_off2 --config _scratch\m3_agent_b2a.yaml --record-steps --integrity
# 完整性表 / Step 11 审计
& D:\isaac\sim62\Scripts\python.exe _scratch\stage_c1\make_integrity_csv.py
& D:\isaac\sim62\Scripts\python.exe _scratch\stage_c1\step11_audit.py
```

---

## §10 状态

- Stage C.1：**PASS**（诊断生命周期 + 完整性 + 行为等价），限 §8 声明范围。
- Stage C 仍为 PASS（12 步回归），但**不是扫描完成**；`STOP_BUDGET` 不是 COMPLETE。
- 未启动 Stage D，未接真实 VLM API，未改控制器/阈值，未重跑 12 步。
- 等待人工验收后再进入 Stage D（Agent 数据反馈链审计）。
