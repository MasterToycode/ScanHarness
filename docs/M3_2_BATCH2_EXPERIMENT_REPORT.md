# M3-2 Batch 2 实验报告：Agent 决策闭环与两策略对照

版本：`m3-2.batch2.experiment.1`
日期：2026-11-16
实验脚本：`scripts/run_m3_2_batch2_episode.py`（在线闭环）、`scripts/compare_batch2_policies.py`（离线 GT 评价）
数据目录：`runs/m3_2_batch2/`

---

## 0. 结论（先读这一段）

1. **闭环真的跑起来了**：观测 → 信念图 → 证据 → ScanContext → 全局候选 → Policy 决策 → 契约校验 → MotionBackend 规划/执行 → 新观测 → 融合 → 再决策，12 步连续无中断。12 步实验里 Mock 全局 Agent 12/12 次执行成功（`executed_ok`），没有一次靠"伪造到达"蒙过去。
2. **Mock 全局 Agent 在重建完整度上明显优于 Legacy 贪心**（12 步，同一场景/预算/地图分辨率/评价协议）：

   | 指标（12 步，GT 仅离线） | MockGlobalAgent | LegacyGreedy | 差值 |
   |---|---|---|---|
   | GT 表面覆盖 @4 cm | **99.25%** | 89.55% | +9.7 pp |
   | GT 表面覆盖 @2 cm | **94.58%** | 77.01% | +17.6 pp |
   | GT 表面覆盖 @1 cm | **45.69%** | 35.33% | +10.4 pp |
   | 最近距离中位数 | **10.33 mm** | 11.52 mm | −1.2 mm |
   | 最近距离 p90 | **15.22 mm** | 41.47 mm | −26.3 mm |
   | 目标图 surface 体素 | **4,190** | 2,562 | ×1.64 |
   | 目标图 done 体素 | **2,013** | 1,073 | ×1.88 |
   | est_coverage（done/surface） | 0.4804 | 0.4188 | +6.2 pp |
   | 底盘累计行驶 | 14.23 m | 2.71 m | ×5.3 |
   | 决策延迟（均值/最大） | 39.0 / 78.4 s | 42.5 / 63.2 s | — |
   | 运动失败率 | 0.00 | 0.00 | — |

   机制上的解释：Legacy 的候选池 12 步累计只走了 2.71 m 底盘（平均 0.23 m/步），大量步是在几乎同一机位换臂姿重复看已有表面；Mock 有 8/12 步选了 `reliability_review`（主动去复查低可靠性 Patch），并愿意为全局缺口开 14.23 m 底盘。**"更全局"体现为更愿意移动 + 主动复查，而不是候选数量更多**（两者候选数都是 72）。
3. **24 步没有跑完，且两策略都是被上游运动链卡住的**：Mock 在第 14 步开始出现位置误差 0.20 m 的失败，第 15–16 步底盘 FAILED（偏差 3.43 m），16 步终止 `STOP_EXECUTION_FAILURE`；Legacy 在第 13–15 步连续底盘 FAILED（3.48 / 3.28 / 3.56 m），15 步终止。**这是冻结区 `m2b/platform/isaac_sim.py` 运动链的问题，不是策略差异；`STOP_EXECUTION_FAILURE` 明确不是"完成"。**
4. **没有任何一条轨迹触发 `OPERATIONALLY_COMPLETE`**：12 步与 24 步都以 `STOP_BUDGET` 或 `STOP_EXECUTION_FAILURE` 收尾，StopGuard 从未批准停机。诚实地说：现在还没有"Agent 判断已经扫够了"的证据。
5. **闭环延迟由物理推进主导**：证据层单帧约 60 ms，而每步端到端 32–42 s（均值 39 s），其中绝大部分是 Isaac 物理逐帧推进（底盘数百次 `app.update`）+ 臂运动。**证据/候选/决策不是性能瓶颈**。

---

## 1. 实验设置

### 1.1 场景与协议

| 项 | 值 |
|---|---|
| 场景 | `assets/m2b1_workcell.usd`（S=3 机身 + 支撑架 + 地面） |
| 机身 | `assets/aircraft_fuselage_s3.usd`，Xform translate +0.45 m |
| 机器人 | Carter 差速底盘 + UR10e + 腕部 RGB-D |
| 初始位姿 | config 默认 spawn（与 M2-B4 12/24 步实验一致） |
| 传感器 | 240×320，`camera_focal_length_m=0.024` → fx≈213.33，HFOV≈73.7°，深度单位米 |
| 地图 | `map_res_m=0.02`，bounds lo `[-1.8,-1.3,-0.2]` / hi `[1.8,1.3,1.2]`（180×130×70） |
| 决策预算 | 12 步 / 24 步（两策略完全相同） |
| 证据 | patch 0.15 m、max_patches 256、reliability 开、history 6 |
| 候选 | `max_candidates=72`、`max_feasibility_checks=48`、fov 58.7°、安全环 1.15–1.45 m |
| GT | 只被 `compare_batch2_policies.py` 读取，在线闭环全程零接触 |
| 运行模式 | headless（`--headless` 默认） |

### 1.2 两条策略的定义

- **LegacyGreedyPolicy**：包装 M2-B4 的 `plan_next_view`（`scripts/run_m2b3_episode.py` 的本地 Planner 桥），行为保持原样；只输出相机位姿，不产生 `candidate_id`，因此选中源记为 `None`。
- **MockGlobalAgent**：读完整 `ScanContext` 的确定性规则策略（`agent_harness/policies.py`），优先级：可靠性缺陷复查 → 采样/方向不足 → 大新增表面收益 → 运动代价/可行性/预算；所有输出过 `validate_decision()`。

两者共用：同一 `belief map`、同一 `evidence`、同一 `GlobalCandidateProvider`、同一 `IsaacMotionBackend`、同一 `StopGuard`、同一执行与评价协议。切换只改 `--policy`。

### 1.3 产物

每次运行写：
- `episode.json` / `run_config.json`：平台层 episode 元数据
- `batch2_loop.json`：`policy`、`steps_run`、`termination`、`map_summary`、`plugins`、每步 `decision/plan/execution`
- `decisions/round_NNN.json`：该轮 ScanContext + 候选池全量 + 决策 + Plan/Execution
- `decisions/decision_NNNN_stepNNN.json`：执行器落盘的决策记录
- `<label>_surface.npz`（`--save-map`）：融合后的 SURFACE 体素中心（`points` + `map_version`）
- `agent_memory/`：L1 观测 / L2 地图快照 / L3 agent state / trace

---

## 2. 12 步结果

### 2.1 汇总表

| 项 | MockGlobalAgent | LegacyGreedy |
|---|---|---|
| episode | `batch2_mock12b_20261116_211140` | `batch2_legacy12b_20261116_212003` |
| 步数 / 预算 | 12 / 12 | 12 / 12 |
| 终止码 | `STOP_BUDGET` | `STOP_BUDGET` |
| 执行成功 | 12 | 12 |
| 运动失败率 | 0.00 | 0.00 |
| 位置误差 均值 / 最大 | 0.081 / 0.188 m | 0.068 / 0.167 m |
| map_version | 13 | 13 |
| n_frames | 13 | 13 |
| surface / done / free | 4,190 / 2,013 / 10,854 | 2,562 / 1,073 / 7,972 |
| est_coverage | 0.4804 | 0.4188 |
| GT @4 cm / @2 cm / @1 cm | 99.25 / 94.58 / 45.69 % | 89.55 / 77.01 / 35.33 % |
| GT 距离 中位 / p90 | 10.33 / 15.22 mm | 11.52 / 41.47 mm |
| 底盘累计行驶 | 14.23 m | 2.71 m |
| wall time 合计 | 468.1 s | 509.8 s |
| 决策延迟 均值 / 最大 | 39.0 / 78.4 s | 42.5 / 63.2 s |
| 候选数 均值 / 可行数 均值 | 72.0 / 33.08 | 72.0 / 37.17 |
| 选中源分布 | reliability_review 8, frontier_expand 4 | 全部 None（legacy 只给位姿） |

对应文件：`runs/m3_2_batch2/compare12_final/compare_report.json`、`figures/candidates_step1.png`、`figures/completeness_curve.png`。

### 2.2 逐步证据曲线

前 5 步（`completeness_score` / `reliability_score`）：

| 步 | Mock | Legacy |
|---|---|---|
| 1 | 0.276 / 0.607 | 0.276 / 0.607 |
| 2 | 0.329 / 0.580 | 0.339 / 0.586 |
| 3 | 0.328 / 0.336 | 0.408 / 0.533 |
| 4 | 0.365 / 0.352 | 0.446 / 0.302 |
| 5 | 0.390 / 0.331 | 0.489 / 0.441 |

解读：
- Mock 的 completeness 上升更慢——因为它前 8 步优先去复查低可靠性 Patch（`reliability_review`），没有先刷覆盖率；Legacy 直接追 frontier，所以前期 completeness 涨得快。
- **最终 GT 覆盖与表面体素量反而 Mock 更高**：说明"先补质量、后扩覆盖"在这个场景里没有牺牲总覆盖，反而拿到了 1.64 倍的表面体素。这是本轮实验最有价值的一条证据，但它只在一个场景、一个初始位姿上成立，不能外推。

### 2.3 候选池（第 1 步，两策略同图同证据，可复现）

```
target_count=22, seed_count=72, candidate_count=72,
feasible_count=41, infeasible_count=7, unchecked_count=24, feasibility_checks=48
by_source: reliability_review=34, under_sampled_fill=22, direction_gap=8, frontier_expand=8
feasibility_reasons: ok=41, camera_too_close=6, arm_...
```

- 候选来自真实证据：`reliability_review` 占最大头（可靠性 score <0.5 的 Patch），其次 `under_sampled_fill`、方向缺口、frontier。
- 可行性是真算的：`check_candidate`（IK + 关节限位 + 腕点净空 + 环境碰撞）与 A* 路径终点 slack ≤0.10 m；不可行原因逐条保留。
- `unchecked_count=24` 是因为 `max_feasibility_checks=48` 的预算截断，不是"默认可行"。

---

## 3. 24 步结果

| 项 | MockGlobalAgent | LegacyGreedy |
|---|---|---|
| episode | `batch2_mock24_20261116_205236` | `batch2_legacy24_20261116_210153` |
| 实跑步数 / 预算 | 16 / 24（提前终止） | 15 / 24（提前终止） |
| 终止码 | `STOP_EXECUTION_FAILURE` | `STOP_EXECUTION_FAILURE` |
| 执行成功 | 13 | 12 |
| 运动失败率 | 0.188 | 0.20 |
| 位置误差 均值 / 最大 | 0.081 / 0.200 m | 0.067 / 0.167 m |
| surface / done / free | 4,218 / 2,065 / 10,888 | 2,562 / 1,073 / 7,972 |
| est_coverage | 0.4896 | 0.4188 |
| GT @4 cm / @2 cm / @1 cm | 99.25 / 94.64 / 46.06 % | 89.55 / 77.01 / 35.33 % |
| GT 距离 中位 / p90 | 10.30 / 15.03 mm | 11.52 / 41.47 mm |
| 底盘累计行驶 | 14.79 m | 2.71 m |
| 选中源分布 | reliability_review 11, frontier_expand 5 | 全部 None |

### 3.1 失败序列（诚实记录）

- **Mock**：step 14 位置误差 0.2001 m（`honest_failures=['pose_error_exceeded']`），但模拟器确实采到了新帧，观测仍被融合（map 14→15）——这是"执行失败但数据可用"的边界情况，记录为失败而不是成功；step 15–16 底盘 `FAILED`，`base_error` 3.43 m；随后 3 次连续失败 → `STOP_EXECUTION_FAILURE`。
- **Legacy**：step 13–15 底盘 `FAILED`，`base_error` 3.48 / 3.28 / 3.56 m，同样触发连续失败终止。
- 两策略在"第 13 步之后"进入同一种退化：底盘走不到目标（3 m 级偏差），不是候选不可行、不是 IK 失败、不是 `policy` 抛错。**根因在冻结的 M2-B4 运动链（底盘驱动/重规划/验收），本批按边界要求没有改它。**
- 因此 24 步实验的结论只能是：**在当前运动链路下，超过约 13 步的连续自主扫描不可靠；这不构成对策略优劣的额外证据。**

---

## 4. 指标定义与口径（必读，防误用）

### 4.1 GT 表面覆盖（本轮新增）

```
对 GT 网格表面均匀采样 8000 点（缓存到 runs/m3_2_batch2/gt_samples_8000.npy，保证两次运行可比）
对每个 GT 采样点，求到"融合后 SURFACE 体素中心"的最近距离 d
coverage(τ) = mean(d <= τ)，报告 τ = 4 cm / 2 cm / 1 cm
```

**这是重建完整度代理，不是项目一直用的 "GT visible"。**

- 本项目 M2-B4 报告里的 12 步 / 24 步 GT visible 是 32.78% / 37.38%，与本文 99% 量级的数字**不可直接比较**：那个口径还叠加了可见性/观测条件约束，本口径只问"GT 表面附近有没有已观测表面体素"。
- 4 cm 容差在同为 2 cm 体素的地图上已经饱和：单次深度返回受噪声影响会把表面"糊"成多层体素，4 cm 内几乎必然有体素。**要比较就用 @2 cm / @1 cm 与距离中位数/p90**，1 cm 已接近该体素的量化下限（体素半对角线 ≈1.7 cm）。
- 三个容差与中位/p90 一起报告，就是为了避免单点数字被误读成"重建精度 10 mm"。

### 4.2 其他指标

| 指标 | 定义 | 归属 |
|---|---|---|
| surface / done / free 体素 | `VoxelMap` 三态计数（`n_surface` / `n_done` / `n_free`） | 在线（无 GT） |
| est_coverage | `n_done / n_surface`（**不是** GT 覆盖，分母是已发现表面） | 在线（无 GT） |
| 位置误差 | 规划相机位姿 vs 执行后 FK 实测位姿的平移差 | 在线（无 GT） |
| 运动失败率 | `outcome != executed_ok/stop_approved` 的步占比 | 在线 |
| 决策延迟 | 单步 `wall_time_s`（含物理推进，不等于算法耗时） | 在线 |
| 底盘累计行驶 | 各步 `execution.detail.base_path_length_m` 求和 | 在线 |
| 碰撞次数 | **不统计**：M2-B4 模拟器不输出接触事件，只有净空近似 | 明确缺口 |

---

## 5. 四态标注（功能是否真的落地）

| 功能 | 已实现 | 已接线 | 已测试 | 已在 Isaac 实际运行 |
|---|---|---|---|---|
| ReconstructionEvidenceSnapshot（三族） | 是 | 是（`agent_harness/harness.py`） | 是（85 用例） | 是（每次观测一条 `EVIDENCE_COMPUTED`） |
| GlobalCandidateProvider | 是（`candidates.py`） | 是（`scan_loop.py`） | 是（6 用例） | 是（72 候选/步，33–41 可行） |
| IsaacPosePlanner（真可行性） | 是（`motion_wiring.py`） | 是 | 是（10 用例） | 是（IK + A* + 净空逐候选检查） |
| IsaacMotionBackend（诚实判定） | 是 | 是 | 是 | 是（12 步 12 次 `ok`，失败显式记 `honest_failures`） |
| MockGlobalAgent | 是（`policies.py`） | 是 | 是（43 用例） | 是（12 步） |
| LegacyGreedyPolicy | 是 | 是 | 是 | 是（12 步） |
| DecisionExecutor（版本门/备选） | 是（`executor.py`） | 是 | 是（8 用例） | 是（含不可行备选重试） |
| StopGuard | 是（`stop_guard.py`） | 是 | 是（44 用例） | 是（评估过，但从未 `allowed=True`） |
| ScanContext / ScanDecision 契约 | 是（`vlm_contracts.py`） | 是（每次决策都过 `validate_decision`） | 是 | 是 |
| harness-off 回归 | 是 | 是 | 是 | 是（M3-2 批次 1 冒烟：on/off 指标逐值相同） |

---

## 6. 已知问题与下批清单

1. **13 步后底盘运动崩溃（最高优先级）**：`base_error` 3.2–3.6 m 连续出现，两策略同点触发。需在 M2-B4 冻结区单独定位（底盘重规划/验收/`_drive_to` 超时语义），不是 Batch2 能修的。建议下批前先做**真实故障注入**（强行让底盘偏航/打滑）并建立失败注入下的恢复策略。
2. **质量证据的 completeness 上限偏低**：12 步最高 0.39–0.49，StopGuard 阈值 0.75 永远达不到，所以从未 `OPERATIONALLY_COMPLETE`。需要拆解 `completeness_score` 的哪一项拖后腿（方向覆盖与边界比例在凸曲面物体上天然偏低），再决定是调口径还是继续扫。
3. **结果只有一个场景/一个初始位姿**：Mock 的优势（GT @2 cm +17.6 pp）需要在 2–3 个初始位姿与不同机身（`assets/aircraft_fuselage*`）上复现，才能升格为结论。
4. **候选仍有相当比例来自 Legacy 池**：`use_legacy_view_pool=True` + `pool_share=0.55`，纯证据驱动的几何种子只占 45%。要证明"全局"，下一步应关掉池种子做消融（可开关，已有 `--candidate-limit` 与 config）。
5. **碰撞没有计数**：模拟器无接触事件，报告里 `collision_count=null`；要么接 Isaac 接触传感器，要么在文档里长期标注"未验证无碰撞"。
6. **GT 覆盖口径需要更强的工具**：本轮已加多容差与距离分位数，但"表面体素被噪声糊厚"仍会虚高覆盖。下批建议加**法向一致性 / 点到面距离中位数 / 表面密度**三项，替代单一覆盖百分比。

---

## 7. 复现命令

```powershell
$env:OMNI_KIT_ACCEPT_EULA='YES'

# Mock 12 步（约 8 分钟）
D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_batch2_episode.py --policy mock_global_agent --max-steps 12 --label batch2_mock12 --save-map runs\m3_2_batch2\mock12_surface.npz

# Legacy 12 步
D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_batch2_episode.py --policy legacy_greedy --max-steps 12 --label batch2_legacy12 --save-map runs\m3_2_batch2\legacy12_surface.npz

# 离线 GT 对比（GT 只在这里读）
D:\isaac\sim62\Scripts\python.exe scripts\compare_batch2_policies.py `
  --episode runs\m3_2_batch2\batch2_mock12b_20261116_211140 `
  --episode runs\m3_2_batch2\batch2_legacy12b_20261116_212003 `
  --out runs\m3_2_batch2\compare12_final
```

24 步只需把 `--max-steps 12` 换成 `24`（注意第 13 步后的上游运动失败会提前终止，属已知问题）。

---

## 8. 附：文件清单

| 文件 | 内容 |
|---|---|
| `runs/m3_2_batch2/compare12_final/compare_report.json` | 12 步逐步指标 + 汇总 + GT 覆盖（多容差） |
| `runs/m3_2_batch2/compare12_final/figures/candidates_step1.png` | 第 1 步候选池（绿=可行、红=不可行、星=选中） |
| `runs/m3_2_batch2/compare12_final/figures/completeness_curve.png` | 两策略逐步 completeness / reliability 曲线 |
| `runs/m3_2_batch2/compare24/...` | 24 步同构产物 |
| `runs/m3_2_batch2/batch2_mock12b_20261116_211140/decisions/` | 每轮 ScanContext + 候选池 + 决策 + Plan/Execution JSON |
| `runs/m3_2_batch2/mock12b_surface.npz` / `legacy12b_surface.npz` | 融合后 SURFACE 体素中心（离线 GT 评价输入） |
| `runs/m3_2_batch2/gt_samples_8000.npy` | GT 采样缓存（保证两次对比用同一批点） |
