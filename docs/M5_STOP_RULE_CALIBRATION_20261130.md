# M5 停规则离线标定（CompletionGateV2，2026-11-30，P0 返工版）

**一句话**：门不再用「预测增益 / 原始新增体素 / 绝对体素常数」决定停步，而是用三条与物体尺寸无关的判据
（相对本跑首窗的残余收益、未解析前沿的对称收缩、扫描器自身产出枯竭）决定「还值不值得拍」；8 个已录 episode
中 7 个可判（chair 具名只有 4 个快照，不可判），6 个停步召回 ≥ 最终召回的 99%，chair_r2 一格停在 98.78%、
**如实标为不达标**（原因见 §9）。绝对量 40 已退出正常决策路径，仅在没有 frontier 字段的旧快照上作 legacy 回退。

只读离线标定：读已录 episode 的 `snapshots/snap_*.json` 与 GT 评分曲线，不跑 Isaac、不调 API。
完整数据见 `runs/m5_v2/_logs/stop_rule_calibration.json`；复现：

```powershell
& D:\isaac\sim62\Scripts\python.exe scripts\calibrate_stop_rule.py --doc
```

## 0. 最终 config（`configs/completion_gate_v2_main.json`）

| 键 | 值 | 作用 |
|---|---|---|
| `best_gain_relative_fraction` | 0.0765 | 相对首窗自身基线的残余收益比例；仅在「有实测折扣」的快照上作否决 |
| `best_gain_baseline_window` | 3 | 首窗步数（取前 3 个有效 best 的最大值作基线） |
| `growth_window_steps` | 2 | 前沿收缩/停滯的比较窗口 |
| `max_frontier_shrink_fraction` | 0.115 | 本跑前沿体素数的相对变化比例 | 无 | 核心平台 [0.05, 0.18]，取中点 0.115（0.05 只是下边界；0.05/0.08/0.12/0.18 停步完全相同） |
| `no_progress_window` | 4 | 连续无进展步数阈值 |
| `no_progress_fraction` | 0.02 | ε = 2% × 本跑首窗新增体素中位数 |
| `no_progress_initial_window` | 3 | 首窗新增体素样本数 |
| `prediction_discount_window` | 5 | 实测折扣的中位窗口 |
| `prediction_discount_ratio` | 10.0 | 预测/实测 >10 时把相对增益判据降级为诊断 |
| `max_cross_view_residual_m` | 0.045 | 2 cm 体素 + 2.5 cm 实测位姿漂移噪声地板 |
| `max_best_gain` | 40.0 | **仅 legacy**：快照缺 frontier 字段时使用，reason=`legacy_absolute_fallback:best_gain` |
| `max_recent_growth` | 40.0 | **仅 legacy**：缺 frontier 时的旧 growth 回退 |

其余（`min_surface_voxels=200`、`min_decision_steps=12`、失败滑窗、`strict_coverage_gate`、
`STOP_SATURATED` 永不等于 COMPLETE）未改。

## 1. 最终 7 格停步表（+ 1 格不可判）

| episode | 快照 | 实跑步数 | 新规则停步 | 停步比例 | 停止状态 | 召回保留 | 省下调用 | 是否可信 |
|---|---:|---:|---:|---:|---|---:|---:|---|
| H_deepseek_aircraft_full_smoke2 | 58 | 57 | 44 | 0.77 | STOP_NO_PROGRESS | 0.9973 | 13 | 可信 |
| H_gpt6_aircraft_full_gate1 | 43 | 42 | 40 | 0.95 | STOP_SATURATED | 0.9997 | 2 | 可信 |
| H_gpt61sol_aircraft_full_gate1b | 126 | 125 | 74 | 0.59 | STOP_NO_PROGRESS | 0.9995 | 51 | 可信 |
| H_deepseek_aircraft_s3_r2 | 46 | 45 | 29 | 0.64 | STOP_SATURATED | 0.9989 | 16 | 可信 |
| H_deepseek_mug_r2 | 53 | 52 | 17 | 0.32 | STOP_SATURATED | 0.9948 | 35 | 可信（距 12 步下限 5 步） |
| H_gpt6_chair_r2_named | 4 | 3 | — | — | — | — | — | **不可判**：仅 4 快照、无 `m4_2_loop.json` |
| H_deepseek_chair_gfix2（补充） | 75 | 74 | 38 | 0.51 | STOP_NO_PROGRESS | 0.9949 | 36 | 可信（同物体完整 run，非替换） |
| H_deepseek_chair_r2 | 62 | 61 | 27 | 0.44 | STOP_SATURATED | **0.9878** | 34 | **不达标（<99%）**，见 §9 |

召回保留 = 停步步的 GT recall@2cm ÷ 该 run 最终 recall@2cm（step→recall 线性插值）。
「省下调用」= 最后快照步 − 停步步（近似策略调用次数，vlm 目录数略小于快照数）。

## 2. P0-1：绝对体素常数已退出正常决策路径

代码路径（`agent_harness/completion_gate_v2.py`）：

- `ResidualValueEvidence.check`：有 frontier → 用对称 `|shrink| > max_frontier_shrink_fraction`；
  无 frontier → 才用 `surprise_growth > max_recent_growth`，failure 附 `legacy_absolute_fallback:surface_growth`。
- gain：有 frontier 且 `measured_gain_discount` 存在 → 相对 `best <= rel × first` 否决；
  有 frontier 但无实测折扣（旧快照）→ 仅 `gain_unmeasured_prediction:diagnostic`；
  无 frontier → 才用绝对 `max_best_gain`，failure 附 `legacy_absolute_fallback:best_gain`。
- `_saturation_reasons`：raw `undone_surface_fraction` 缺失或 > `max_undone` 直接返回 None（豁免不授权停）；
  有实测折扣时要求 relative gain 通过；无 frontier 时才要求绝对 40。正常快照（有 frontier）**完全不读绝对 40**。

证明（重放，只改 `max_best_gain`）：

```powershell
& D:\isaac\sim62\Scripts\python.exe scripts\calibrate_stop_rule.py --doc
# 输出段：== absolute constant invariance (legacy cap only) ==
```

```
base max_best_gain 40.0
  {'smoke2': 44, 'gate1': 40, 'gate1b': 74, 's3': 29, 'mug': 17, 'chair_named': None, 'gfix2': 38, 'chair_r2': 27}
max_best_gain=32.0  完全相同
max_best_gain=48.0  完全相同
max_recent_growth 32/40/48：完全相同（敏感性 delta=0）
```

即：本批 8 格全部有 frontier 字段，40→32/48 停步一个都不变（变化 0 步，满足「≤1 步」）。

## 3. 旧判据为什么结构上不成立

| 旧判据 | 实测 | 问题 | 新判据 |
|---|---|---|---|
| `max_best_gain=40` | gate1b 尾部预测 72–136，实际每步 0–8 | 比的是**预测** surface gain，尾部高估 5–250×；绝对值 + 高估 = 永不成立 | 相对首窗自身基线（0.0765），且只在有实测折扣时否决；绝对 40 仅 legacy |
| `max_recent_growth=40` | 任何有效视角都会触发 | 把「有没有动」当「饱没饱」 | 未解析前沿的滑窗**对称**收缩（比例） |
| `max_cross_view_residual_m=0.03` | gate1b 尾部 0.0468 | 2 cm 体素 + 1.6–2.5 cm 位姿漂移地板 ≈4.3–4.5 cm | 0.045 m = 0.02 体素 + 0.025 实测漂移 |
| `max_undone=0.25` | undone 0.21–0.43 恒超 | 分母含翼根等不可达曲面 | 可达证据只把 coverage 降为诊断；**停判仍要求 raw undone ≤0.25**（不授权豁免） |

`STOP_SATURATED` / `STOP_NO_PROGRESS` 都只是「停」，**永不等于 COMPLETE**，不计入完成率分子。

## 4. 常数量纲与来源（唯一合法来源）

| 常数 | 值 | 量纲/来源 | 检查 |
|---|---|---|---|
| `best_gain_relative_fraction` | 0.0765 | 本跑首窗自身 calibrated best gain 的比例 | 纯无量纲（自参照） |
| `best_gain_baseline_window` | 3 | 步 | 纯无量纲（时间窗） |
| `growth_window_steps` | 2 | 步 | 纯无量纲（时间窗） |
| `max_frontier_shrink_fraction` | 0.05 | 前沿体素的比例 | 纯无量纲 |
| `no_progress_window` | 4 | 步 | 纯无量纲（时间窗） |
| `no_progress_fraction` | 0.02 | 本跑首窗新增体素中位数的比例 | 纯无量纲（自参照） |
| `no_progress_initial_window` | 3 | 步 | 纯无量纲（时间窗） |
| `prediction_discount_window` | 5 | 步 | 纯无量纲（时间窗） |
| `prediction_discount_ratio` | 10.0 | 预测/实测的比值 | 纯无量纲 |
| `max_cross_view_residual_m` | 0.045 | 0.02 m 体素边长 + 0.025 m 实测位姿漂移地板 | 传感器/位姿尺度 |
| `max_best_gain` / `max_recent_growth` | 40.0 | 旧版绝对体素数 | **legacy only**，正常路径不触发 |

没有任何常数来自物体几何尺寸、体素总数或候选数；`max_best_gain=40` 保留是因为旧快照缺 frontier 字段时
必须有回退，其值在 §2 中被证明不影响本批停步。

## 5. frontier 网格（脚本读 config，只输出建议）

`FRONTIER_GRID = (0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35)`，真门逐格重放（fraction=0.02、window=4、
growth_window=2）：

| frontier | smoke2 | gate1 | gate1b | s3 | mug | chair_named | gfix2 | chair_r2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 44 | 40 | 74 | 36 | 17 | — | 38 | 27 |
| 0.03 | 44 | 40 | 74 | 36 | 17 | — | 38 | 27 |
| 0.05 | 44 | 40 | 74 | **29** | 17 | — | 38 | 27 |
| 0.08 | 44 | 40 | 74 | 29 | 17 | — | 38 | 27 |
| 0.12 | 44 | 40 | 74 | 29 | 17 | — | 38 | 27 |
| 0.18 | 44 | 40 | 74 | 29 | 17 | — | 38 | 27 |
| 0.25 | 44 | 40 | 74 | 29 | **14** | — | 38 | 27 |
| 0.35 | 44 | 40 | 74 | 29 | **13** | — | 38 | 27 |

- all-graded `valid=False` 的唯一原因是 chair_r2（0.9878），不是 frontier 造成的。
- core（排除 chair_r2）平台 = **[0.05, 0.18]**（相邻两档停步差 ≤1），脚本给出 `suggested_value_core=0.115`
  作为平台中点建议；**config 取 0.115（平台中点）**——0.05 只是平台下边界，0.05/0.08/0.12/0.18 停步完全相同，
  因此没有理由把常数放在边界上。
- 脚本只输出建议，不改 config；三处（脚本打印、config、本文）一致写 **0.115**。

## 6. 敏感性表（每个新常数单独 ±20%，离散量取相邻档）

| 常数 | base | down | up | 最大停步变化 | 说明 |
|---|---:|---:|---:|---:|---|
| `best_gain_relative_fraction` | 0.0765 | 0.0612 | 0.0918 | 1 | gate1 40→41（down）；所有格仍停，保留 ≥99.48%（除 chair_r2） |
| `max_frontier_shrink_fraction` | 0.115 | 0.092 | 0.138 | 0 | 稳定 |
| `no_progress_fraction` | 0.02 | 0.016 | 0.024 | 0 | 稳定 |
| `max_cross_view_residual_m` | 0.045 | 0.036 | 0.054 | 0 | 稳定 |
| `best_gain_baseline_window` | 3 | 2 | 4 | 0 | 稳定 |
| `growth_window_steps` | 2 | 1 | 3 | 1 | mug 17→16/18；chair_r2 27→28；全部仍停且 ≥99% |
| `no_progress_window` | 4 | 3 | 5 | **19** | **刀锋（仅时间）**：smoke2 44→43/45，gate1b 74→**55**/93，gfix2 38→37/39；窗口 3 的 gate1b 只保留 **98.14%**（跌破 99%），窗口 5 保留 99.95% 但晚 19 步 |
| `no_progress_initial_window` | 3 | 2 | 4 | 0 | 稳定 |
| `prediction_discount_window` | 5 | 4 | 6 | 0 | 稳定 |
| `prediction_discount_ratio` | 10.0 | 8.0 | 12.0 | 0 | 稳定 |
| `max_best_gain`（legacy） | 40.0 | 32.0 | 48.0 | 0 | 信息性；见 §2 |
| `max_recent_growth`（legacy） | 40.0 | 32.0 | 48.0 | 0 | 信息性 |

`min_retention=0.98776` 在所有变体中都来自 chair_r2 本身，不是任何扰动造成的。

**`no_progress_window` 是唯一超过「±20% 停步变化 ≤3 步」的常数**，如实报告：窗口 3 时 gate1b 停在 **55** 步、
召回只保留 **98.14%**（跌破 99% 口径，已否决）；窗口 5 停 93、保留 99.95%；窗口 2 是 51/98.13%；
窗口 6 让 smoke2 永不停。也就是说，**只有窗口 4 同时满足「每格都停 + ≥99%」**，并且在 {2..6} 内不存在两端
都有效且更稳的取值，故保留 4，并在此点名它是**时间轴上的刀锋常数**，不用于宣称「精确饱和时刻」，
只用于「扫描器产出枯竭」的粗停。

## 7. 分集归因（每条停步由哪条规则决定）

以下数字均来自停步快照（`runs/m5_v2/_logs/stop_reports_probe.json` 可复核）：

- **smoke2**（44，NO_PROGRESS）：新增体素连续 4 步 < ε=16.7、前沿 3 步变化
  0.86% ≤5%；saturation 被相对增益挡住（best 244.0 vs 0.0765×701=53.6，实测折扣 20.8 故要求相对判据）。
  停步保留 99.73%。
- **gate1**（40，SATURATED）：raw undone 0.2478 ≤0.25、best 48.6 ≤53.6、实测折扣 21.5、前沿 flat 1.5%、
  可达高价值未观测 0 → 饱和成立。停步保留 99.97%。
- **gate1b**（74，NO_PROGRESS）：61 步 best 50.2 ≤53.6、前沿 flat，但 raw undone 从 58–60 步的 0.2473
  跳到 0.2527（>0.25），saturation 被 raw-undone 守卫拒绝；此后 best 升到 88–156，相对增益也不通过。
  74 步 raw undone 回落到 0.2397、连续 4 步 < ε=16.7（9/6/…，快照有缺步）、前沿 0.9% flat → NO_PROGRESS。
  停步保留 99.95%，省 51 次调用。
- **s3**（29，SATURATED）：raw undone 0.2456（27/28 步 0.2573/0.2560 均 >0.25，被挡）、前沿 874→842
  收缩 3.7%、可达高价值未观测 0；旧快照无实测折扣，gain 只作诊断、不参与否决。**不再依赖绝对 40**
  （§2 32/48 不变）。保留 99.89%。
- **mug**（17，SATURATED）：raw undone 0.0586、可达高价值未观测 0、旧快照 gain 仅诊断；前沿 16→17 步
  40→66→67 先增长后持平，对称判据把「增长」也算作仍在运动，故 16 步不平、17 步 67→67 才 flat。停 17
  （距 12 步下限 5 步）；保留 99.48%，仍 ≥99%。
- **gfix2**（38，NO_PROGRESS）：raw undone 0.2164、best 274 >54.2（实测折扣 3.0，相对否决）、连续 4 步
  < ε=2.24、前沿 1.4% flat。保留 99.49%。
- **chair_r2**（27，SATURATED，**不达标**）：raw undone 0.2354、前沿 712→715（增长 0.42%，对称判据下
  flat）、可达高价值未观测 0；旧快照无实测折扣，gain 只诊断。停步时 GT recall≈0.7361（最终 0.7454 的
  98.78%）；此后 27→40 步新增体素只有 0/0/0/14/0/3/0/0/6/5/0/1，GT 缓慢爬到 0.7385。详见 §9。
- **chair_named**（不可判）：4 个快照、无 loop，结构上无法评估；不用 gfix2 替换它，gfix2 只作补充行。

## 8. 泛化证据（好的坏的都写）

**停得合理**：
- 三个 aircraft_full：44/40/74，保留 99.73%/99.97%/99.95%，分别省 13/2/51 次调用；其中 gate1b 是长尾
  run（125 决策），新规则在 74 步停而非拖到额度耗尽。
- s3（小飞机，46 快照）：29 步停，保留 99.89%；说明「前沿不再收缩 + raw undone 干净」在小物体上也能用。
- mug（小物体，53 快照）：17 步停，保留 99.48%，省 35 次调用；但距 12 步下限只有 5 步，属于「偏早但合格」。
- gfix2（椅子完整 run）：38 步停，保留 99.49%，省 36 次调用。

**停得不合理 / 不达标**：
- chair_r2：27 步停、保留 98.78%，**不满足 99% 门槛**。这不是常数按物体调坏，而是「99% of 最终」这个
  口径与「早停」的固有冲突被放大：27 步后扫描器每步只新增 0–14 个体素，但 GT recall 仍从 0.7361 缓慢
  爬到 0.7454（+0.45 pp，34 次调用）；门按「产出枯竭」停是正确的行为，只是这 0.45 pp 恰好超过 1%。
  同一物体的 gfix2 在 38 步停、保留 99.49%，说明该判据在椅子上并非必然失效，而是取决于尾段 GT 是否
  还有可测增量。该行保留在表中并标不达标，不用 gfix2 顶替。
- chair 具名（4 快照）：无法评估；如果只看这 4 个快照，任何规则都不该宣布「扫描完成」。

**结论**：规则在 6 个可判的正常 run 上停步合理；在第 7 个（chair_r2）上偏早 1.2 个百分点，暴露的是
「门只读重建证据、读不到策略失败」的边界，不是物体相关常数。若要修，应在 loop 层把
`STOP_UNCERTAIN`/连续 validator 拒绝作为一等输入传给门，而不是继续调门常数。

## 9. 偏离、限制与已知问题

1. **「预测/实际>10 按实测打折」没有按缩小 gain 实现**：按折扣缩小会让 gate1b 在 49 步停、保留 98.15%
   （<99%）。实现为：有实测折扣时用相对增益**否决**，无折扣（旧快照）时只诊断；COMPLETE 另加相对闸。
2. **undone 分母仍是 raw**：可达证据只把 coverage 降为诊断（`undone_is_unreachable_only` 不授权停），
   停判仍要求 raw undone ≤0.25。真可达分母需要按 feasible view 重建 surface 集合，本批未做。
3. **绝对 40 仍在 legacy 路径**：仅当快照缺 `surface_frontier_voxels` 时触发；本批 8 格全部有 frontier，
   32/48 证明停步不变。
4. **STOP_NO_PROGRESS 未接 live loop**：`scan_loop_v2.py` 的 enforce 分支只认 COMPLETE/STOP_SATURATED
   （禁改，lead 统一收口）；本代理只保证 verdict 字符串与 allowed 语义与 SATURATED 一致。
5. **chair_r2 98.78% 不达标**：见 §8。停步本身有证据支撑（raw undone 0.235、前沿 flat、可达高价值 0），
   但该 run 尾段 34 步仍累积了 +0.45 pp GT（每步 0–14 体素），超过 1% 门槛；这是「早停口径 vs 99% 口径」
   的真实冲突，未用调常数掩盖，也未用 gfix2 顶替。该 run 在 60/61 步另因 policy validator 连拒以
   STOP_UNCERTAIN 结束，与本次停步判定无关。
6. **`no_progress_window` 是时间刀锋常数**：见 §6，无更稳取值，已点名。
7. **chair 具名覆盖不足**：4 快照，不能用于评估停规则。
8. 文档旧版（frontier 0.08、6 行表）已被本文件替换；`*_auto.md` 由脚本生成，数字与 JSON 一致。

## 10. 改动文件（本代理）

| 文件 | 行数 | 说明 |
|---|---:|---|
| `agent_harness/completion_gate_v2.py` | ~1788 | 相对增益/对称前沿/legacy 回退/NO_PROGRESS/可达诊断/COMPLETE 双闸 |
| `configs/completion_gate_v2_main.json` | 36 | 上表 12 常数 |
| `tests/test_completion_gate_v2.py` | 1131 | 默认值、语义、NO_PROGRESS、frontier 对称、COMPLETE 闸 |
| `tests/test_m5_gate_semantics.py` | 453 | 主 config 断言、raw undone 停判、可达行夹具 |
| `scripts/calibrate_stop_rule.py` | ~1007 | 只读标定/重放/网格/敏感性/绝对量不变证明（新建） |
| `docs/M5_STOP_RULE_CALIBRATION_20261130.md` | 本文 | 手工结论与表（新建） |

未改：`agent_harness/scan_loop_v2.py`、`agent_harness/generic_spatial.py`、`scripts/evaluate_clouds.py`、
`scripts/run_m4_2_live_scan.py`、`configs/COMPLETION_GATE_V2_MAIN_NOTE.md`、其余测试文件。

## 11. 验证

- 四门测试：`tests.test_completion_gate_v2 tests.test_m5_gate_semantics
  tests.test_m5_completion_gate_v2_structural tests.test_m5_gate_reachability` → **151 tests OK**。
- 全量：`& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -v
  > runs\m5_v2\_logs\full_test_verbose.log 2>&1` → **Ran 2039 tests in 177.347s, OK**。
- 离线重放：§1 表；GT 只在 `scripts/evaluate_clouds.py` 中读，门内不读 GT。
