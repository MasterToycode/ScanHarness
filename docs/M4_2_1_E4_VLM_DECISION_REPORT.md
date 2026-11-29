# M4-2.1 E4：VLM 候选决策分析报告

**分析对象**：M4-2.1 六组历史 Session（A0/A1/A2/A3 为 DeepSeek VLM 四档思考预算，B0 为 Local Greedy，B1 为 MockGlobalAgent），共 139 个 `step_log` 行（116 个 `executed_ok`）。
**分析脚本**：`scripts/analyze_m4_2_1_e4.py`（1,880 行，纯离线，不 import Isaac / m2b / agent_harness）。
**GT**：只在离线脚本读 `assets/aircraft_fuselage_s3_gt.obj`（lift 0.45），未写入任何在线结构。
**复现命令**：

```powershell
cd D:\isaac\embodied_ai
& D:\isaac\sim62\Scripts\python.exe scripts\analyze_m4_2_1_e4.py --out runs\m4_2_1\e4
```

---

## 0. 结论先行

1. **预测增益作为“单步收益预测”不可靠，只能算弱排序信号。** 全体 `executed_ok` 的 Spearman ρ(predicted_surface, actual_new_surface)=**0.379**（n=116，p=3×10⁻⁵），但分组极不稳定：A0 为 **−0.200**（p=0.606）、B0 为 0.273（p=0.345），A1/A2 约 0.46–0.49，A3/B1 为 0.62/0.66。更关键的是**族间系统偏差**：`overview` 实际/预测仅 **0.311**、`high` 的中位数比仅 **0.246**，而 `direction_gap` 为 **1.432**。同一族内部，`local_legacy` 的 ρ 甚至是 **−0.189**。预测值不能直接当作“能新增多少表面”的估计。

2. **VLM 的选择主要不是“追 free-unknown/大视锥”，而是“追 prompt 第一行的 predicted_surface + 跳过 feasible=null”。** A 组 78 个成功步中，**51/78（65.4%）**选中的就是重建 prompt 的第 1 行，**66/78（84.6%）**在前两行；被选候选的预测表面百分位均值 **0.975–0.996**，但预测 free-unknown 百分位只有 **0.279–0.430**（低于池中位数 0.5）。同时 A 组 104 份 decision 中 **43 份**明确写了 “unchecked”；`direction_gap` 作为 prompt 第 1 行出现 27 次，只被选 5 次（18.5%）。所以更准确的解释是：**评分器把 overview/high 这类宽/高视角的 predicted_surface 高估了，prompt 又按 predicted_surface 排序把它们放在前面；VLM 顺着排序选，并避开 feasible=null 的 patch 候选**。说“VLM 主动把大视锥当高收益”并不准确，说“评分器 + prompt 排序把大视锥推到高收益位置”才准确。

3. **实际质量最差的族是 `high`，其次是 `overview`；`section` 不是最差，`direction_gap` 反而被低估。** `high` 25 次尝试只有 **13 次成功（52.0%）**，成功步实际新增中位数仅 **29** 体素；A2 的 high 只有 **1/7** 成功、均值 15，A3 的 high 均值 **13**。`overview` 成功率 9/10 但实际/预测仅 **0.311**，中位数 72。`section` 44 次尝试 42 次成功（95.5%），实际/预测 **0.994**，中位数 109.5，是真正的工作马。`direction_gap` 实际/预测 **1.432**、中位数 **153**，却是 A 组选得最少的族之一（5/78）。

---

## 1. 数据、连接与口径

### 1.1 六组

| 组 | episode slug | 策略 | 思考档 |
|---|---|---|---|
| A0 | `A0_thinking_off_20261118_175425` | DeepSeek VLM | off |
| A1 | `A1_thinking_low_20261118_180243` | DeepSeek VLM | low (512) |
| A2 | `A2_thinking_high_20261118_181824` | DeepSeek VLM | high (4096) |
| A3 | `A3_thinking_max_20261118_183811` | DeepSeek VLM | max (16384) |
| B0 | `B0_local_greedy_20261118_192936` | Local Greedy | — |
| B1 | `B1_mock_agent_20261118_190534` | MockGlobalAgent | — |

Episode 在 `runs/m4_2/m4_2_<slug>/`，Session 在 `runs/m4_2_session/scan_session/run_m4_2_<slug>/m4_2_<slug>/`。连接键是 `m4_2_loop.json.step_log[].step = N`：

- `candidates/candidates_sNNNN.json`（4 位补零）；
- `snapshots/snap_NNN_mapMMMM.json`（3 位补零）；
- `vlm/step_NNN/decision.json`（A 组）；
- `execution_results/exec_stepNNN.json`。

**没有找不到候选的步**：所有 `executed_ok` 步的 `candidate_id` 都能在对应 `candidates_sNNNN.json` 中找到（缺失 0）。A 组 `decision.json.action.candidate_id` 与 `step_log.candidate_id` 在 95 个执行步上全部一致（不一致 0）。

### 1.2 三个口径必须先说清

- **actual**：`step_log.new_surface_voxels`，单位是 2 cm 体素个数；只有 `execution_status == "executed_ok"` 时才是“实际观测到的收益”。`infeasible` / `execution_failed` 的 0 不是“观测到零收益”，而是“没执行/没观测”，因此不进入相关性和局部精度统计。
- **predicted**：`candidates_sNNNN.json` 里 `expected_information_gain.surface_voxels`。候选 JSON 只有 `surface_voxels` 与 `free_unknown_voxels`，**没有单独的 unknown 字段**；`total = surface + 0.05 × min(free, 2×surface+100)`。
- **实际排序**：`actual_rank_in_episode` 是该步在**同一 episode 已执行步**中的实际收益排名；它不是“未选候选的反事实收益”，本数据没有反事实。

`per_step.csv` 保留全部 **139** 行（含 23 个非 ok 步，带状态），相关性和族统计只用 116 个 `executed_ok`。`candidate_pool.csv` 是 139 步 × 72 候选 = **10,008** 行。

> 非 ok 步的 `new_surface_voxels` 不是 0 收益观测。若把它也计入，A3 为 3,411（含 failed step 30 的 28），B1 为 3,588（含 failed step 26 的 12）；本报告统一用 `executed_ok` 的 **3,383 / 3,576**。

### 1.3 候选池、prompt 与族解析

- 每步候选池 **72** 个；Snapshot 的 `candidate_views.candidate_list` 截断为 **48** 个（`truncated=true`）；VLM prompt 只放 **14** 行。
- Prompt 重建严格按 `agent_harness/vlm_live.py:797-805`：过滤 `feasible is not False`，按 `(-predicted_surface_gain, -predicted_total_gain, +motion_cost)` 排序，取前 14；序列化字段见 `:875-891`；prompt 里明确提示 `predicted_total_gain = surface + 0.05×min(free, 2×surface+100); free space is NOT surface`（`:905`）。
- 族解析：先看 `metadata.pool_family`（legacy pool 的 section/overview/high/level/side_low/under_low），否则按 candidate_id 前缀 `gc_dir_/gc_fro_/gc_rel_/gc_und_` 解析为 direction_gap/frontier_expand/reliability_patch/under_sampled_patch。
- `candidate_source` 是候选来源（`reliability_review` / `under_sampled_fill` / `direction_gap`），**不是族**；例如 section 候选既可能来自 `reliability_review`，也可能来自 `under_sampled_fill`。族按上面的规则单独解析。139 行里的来源分布是：`reliability_review` 79、`direction_gap` 41、`under_sampled_fill` 19。
- `feasible` 分布也很关键：selected 的 legacy 候选几乎全是 `feasible=true`（只有 1 个 high 是 null），而 selected 的 `direction_gap` **41/41 全是 null**；所以模型写 “unchecked” 不是措辞问题，而是字段真的没有值。

### 1.4 离线局部精度代理

对每个 `executed_ok` 候选：

1. 取 `camera_pose_world_optical` 的平移 t，光轴 +Z 为方向；
2. 在深度 0.20–1.20 m 上步进 0.01 m，取离 GT 最近的采样点，记 offset；
3. 只保留 offset ≤ 0.05 m 的候选，作为“该视角光轴附近的 GT 表面点”；
4. 在最终点云中取该点 3 cm 球内点（敏感性 6 cm），统计这些点的 GT 距离 ≤ 2 cm 的比例。

这是**代理指标**，不是在线精度；GT 只在离线读。3 cm 球内点很少（三族合计 1,122 点 / 105 个可用候选，平均约 10.7 点/候选，patch 约 12.6 点/候选），所以它只能作为弱证据，不能单独推翻体素收益的结论。

### 1.5 全点云离线评价

`offline_eval.metrics.evaluate_cloud`，GT 采样 8,000 点、seed 0，容差 1/2/4 cm；`recall_2cm` 是 GT 覆盖，`precision_2cm` 是点云点到 GT 的距离 ≤2 cm 比例，`F1@2cm` 是两者调和平均；另给中位距离与 Chamfer L1。GT 与仿真同源，accuracy 不能当独立精度证据。

---

## 2. 预测增益 vs 实际新增表面

### 2.1 分组 Spearman

![fig1 predicted vs actual](../runs/m4_2_1/e4/fig1_pred_vs_actual.png)

| 组 | n (ok) | surface ρ | p | free-unknown ρ | p | total ρ | p |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 | 9 | **−0.200** | 0.606 | 0.217 | 0.576 | −0.150 | 0.700 |
| A1 | 17 | 0.492 | 0.045 | −0.411 | 0.101 | 0.503 | 0.040 |
| A2 | 20 | 0.463 | 0.040 | 0.089 | 0.710 | 0.459 | 0.042 |
| A3 | 32 | 0.615 | 0.0002 | −0.344 | 0.054 | 0.617 | 0.0002 |
| B0 | 14 | 0.273 | 0.345 | −0.516 | 0.059 | 0.273 | 0.345 |
| B1 | 24 | 0.655 | 0.0005 | −0.329 | 0.116 | 0.655 | 0.0005 |
| **ALL** | **116** | **0.379** | **3×10⁻⁵** | **−0.239** | **0.0099** | **0.378** | **3×10⁻⁵** |

读法：

- **不能按组稳定复现**。A0 是负相关且不显著；B0 不显著；A1/A2 只有 0.46–0.49；A3/B1 才到 0.62–0.66。
- **free-unknown 不是“越多越好”**。全体 ρ=−0.239（p=0.0099），即预测 free-unknown 越高的步，实际新增表面反而略少；分组里 A1/A3/B0/B1 也都是负的。`total` 与 `surface` 几乎一样，因为 free 权重只有 0.05。
- **pooled 0.379 有一部分来自族间差异，而不是同一族内的预测能力**。见 2.2。

### 2.2 同族内相关与 standoff

| 族组 | n | surface ρ | p | free ρ | p |
|---|---:|---:|---:|---:|---:|
| overview_section | 51 | **0.554** | <0.001 | −0.102 | 0.476 |
| local_legacy | 30 | **−0.189** | 0.318 | −0.412 | 0.024 |
| patch_evidence | 35 | **0.568** | 0.0004 | −0.418 | 0.012 |

- `overview_section` 与 `patch_evidence` 内部还有正排序信号；`local_legacy` 内部是负的。也就是说，pooled 的正相关并不能证明“预测在每一族都能用”。
- standoff 与实际/预测比值的 ρ=**−0.205**（n=114，p=0.029）：站得越远，实际兑现比例越低。但 standoff 只有 0.45/0.55/0.60 三个离散值，这个相关很弱，只能作为“远视角更容易高估”的旁证。

### 2.3 结论

预测增益**不是校准过的收益估计**：绝对比值在族间差 4–5 倍（overview 0.311 vs direction_gap 1.432），同族内 local 还是负相关。它最多能在一个族内做粗排序；跨族直接比大小会被族偏差主导。

---

## 3. 候选池与选择行为

### 3.1 Top-1 预测表面候选是否被选中

| 组 | n (ok) | Top-1（全池） | Top-1（feasible 池） | prompt 第 1 行 | prompt 前 2 行 | 中位 prompt 行 |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 9 | 6 (66.7%) | 6 (66.7%) | 6 (66.7%) | 7 (77.8%) | 1 |
| A1 | 17 | 14 (82.4%) | 14 (82.4%) | 14 (82.4%) | 16 (94.1%) | 1 |
| A2 | 20 | 13 (65.0%) | 13 (65.0%) | 13 (65.0%) | 14 (70.0%) | 1 |
| A3 | 32 | 18 (56.2%) | 18 (56.2%) | 18 (56.2%) | 29 (90.6%) | 1 |
| B0 | 14 | 0 (0%) | 0 (0%) | — | — | — |
| B1 | 24 | 4 (16.7%) | 5 (20.8%) | — | — | — |
| **A 合计** | **78** | **51 (65.4%)** | **51 (65.4%)** | **51 (65.4%)** | **66 (84.6%)** | **1** |

B0/B1 不读 prompt，所以 prompt 列是“—”。B0 的策略是贪心最大化 `total/max(cost,0.1)`；B1 是 MockGlobalAgent，直接返回固定规则选出的候选。

### 3.2 被选候选在池中的百分位

![fig5 free vs surface](../runs/m4_2_1/e4/fig5_free_vs_surface.png)

| 组 | 预测 surface 百分位 | 预测 free-unknown 百分位 | 预测 total 百分位 |
|---|---:|---:|---:|
| A0 | 0.975 | 0.330 | 0.975 |
| A1 | 0.996 | 0.430 | 0.996 |
| A2 | 0.978 | 0.279 | 0.978 |
| A3 | 0.991 | 0.335 | 0.991 |
| B0 | 0.865 | 0.445 | 0.865 |
| B1 | 0.672 | 0.198 | 0.672 |

这张表是回答“是不是在追 free-unknown”的关键：VLM 被选候选的 surface 百分位接近 1，free 百分位只有 0.28–0.43（**低于池中位数**）。如果 VLM 在追 free-unknown，free 百分位应该显著高于 0.5；实际不是。

### 3.3 预测排名 vs 实际收益排名

| 组 | 中位预测排名（池 72） | 中位实际排名（同 episode 已执行步） | 中位实际百分位 | 中位（预测百分位 − 实际百分位） |
|---|---:|---:|---:|---:|
| A0 | 1 | 5.0 / 9 | 0.556 | 0.444 |
| A1 | 1 | 9.0 / 17 | 0.529 | 0.471 |
| A2 | 1 | 10.0 / 20 | 0.550 | 0.450 |
| A3 | 1 | 16.5 / 32 | 0.516 | 0.462 |
| B0 | 8 | 7.5 / 14 | 0.536 | 0.289 |
| B1 | 10 | 12.5 / 24 | 0.521 | 0.146 |

读法：A 组被选候选在 72 个候选里预测排名中位数是 **1**，但实际收益在已执行步里只是**中位数**（百分位 0.52–0.56）。也就是说，**“预测第一”并没有带来“实际第一”**；实际兑现大致就是该 episode 的中等水平。B0 的预测排名中位数本来就是 8，实际 7.5，差距小；B1 预测 10、实际 12.5，也接近中位数。

注意：预测排名在 72 池内，实际排名在已执行步内，两个集合不同；这里比较的是**百分位**，不是同一集合的名次。没有未选候选的反事实。

### 3.4 选择行为的直接证据：prompt 顺序 + feasible 过滤

![fig3 selection](../runs/m4_2_1/e4/fig3_selection.png)

- A 组 95 个执行步的 prompt 共 1,330 个槽位：`overview_section` 占 **24.1%**，`local_legacy` **44.0%**，`patch_evidence` **32.0%**。
- 实际选中：`overview_section` **51/78（65.4%）**，`local_legacy` **22/78（28.2%）**，`patch_evidence` **5/78（6.4%）**。patch 的槽位占 32%，选中只占 6.4%。
- prompt 第 1 行的族分布：section 29、overview 11、direction_gap 27、high 23、side_low 5。
- 第 1 行族与实际选中族一致的比例：section **27/29（93.1%）**、high **16/23（69.6%）**、overview **7/11（63.6%）**、side_low **5/5**、direction_gap **5/27（18.5%）**。全部 95 步中 60 步同族（63.2%）。
- **direction_gap 不是“看不见”，而是被可行性字段挡住**：它的 `feasible=null`、`motion_cost=null`；VLM 的 decision 理由里反复写 “unchecked”。104 份 A 组 decision 中，“unchecked”出现 **43** 次，“feasibility”出现 33 次，“direction_gap”出现 27 次。典型原文：A0 step 0 “the higher-gain direction_gap candidates (355-395) are unchecked for feasibility, so the best verified feasible view is selected”；A0 step 5 “the higher-ranked direction_gap candidates are unchecked (feasible=null) and cannot be selected”。

因此，VLM 的行为可以拆成两层：

1. **模型层**：按 prompt 顺序选，偏好可验证的（feasible 不为 null）候选；不是按 free-unknown 选。
2. **评分器/prompt 层**：predicted_surface 排序把 overview/high 推到前面；这些族的预测又被高估（见第 4 节）。模型只是“接住了”这个排序。

---

## 4. 族别统计：预测、实际、成功率

![fig2 family calibration](../runs/m4_2_1/e4/fig2_family_calibration.png)

### 4.1 六族总表（全部组，含非 ok 尝试）

| family | 尝试 | 成功 | 单步成功率 | 预测 surface 合计 | 实际合计 | 实际/预测 | 实际均值 | 实际中位数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| section | 44 | 42 | **95.5%** | 8,854 | 8,805 | **0.994** | 209.6 | 109.5 |
| overview | 10 | 9 | 90.0% | 2,241 | 698 | **0.311** | 77.6 | 72 |
| high | 25 | 13 | **52.0%** | 1,526 | 1,095 | 0.718 | 84.2 | **29** |
| level | 3 | 3 | 100% | 225 | 803 | 3.569 | 267.7 | 247 |
| side_low | 16 | 14 | 87.5% | 1,810 | 1,119 | 0.618 | 79.9 | 77 |
| direction_gap | 41 | 35 | 85.4% | 4,343 | 6,221 | **1.432** | 177.7 | **153** |

- `level` 只有 n=3（A0 1、A2 1、B0 1），中位数 247 不能当作稳定族结论；表里保留是为了完整。
- `high` 是唯一“成功率最低 + 实际中位数最低”两项都差的族：25 次尝试只有 13 次成功，成功步中位数 29；均值 84.2 被 A1（6/8、均值 70.3）和 B0（2/2、均值 303）的少数成功步拉高。A2 的 high 是 **1/7 成功、均值 15**；A3 的 high 是 **4/6 成功、均值 13**；A0 的 high **0/2**。
- `overview` 成功率高（9/10），但实际/预测只有 0.311，中位数 72；A3 的 overview 5/5 成功、均值仅 40.6、比值 0.192。它是“能执行但兑现差”的族。
- `section` 是最稳的工作马：42/44 成功，实际/预测 0.994，中位数 109.5；A3 晚期的 section 仍有均值 141、比值 0.75。
- `direction_gap` 是“被低估”的族：41 次尝试 35 次成功，实际/预测 1.432，中位数 153；A 组只选了 5 次（A1 2 次均值 205.5、A2 1 次 332、A3 2 次 214），B0 6 次均值 245.7，B1 24 次均值 149。

### 4.2 族组（overview_section / local_legacy / patch_evidence）A/B 对比

| 范围 | n (ok) | 占比 | 预测合计 | 实际合计 | 实际/预测 | 实际均值 |
|---|---:|---:|---:|---:|---:|---:|
| A · overview_section | 51 | 65.4% | 11,095 | 9,503 | 0.857 | 186.3 |
| A · local_legacy | 22 | 28.2% | 2,704 | 1,883 | 0.696 | 85.6 |
| A · patch_evidence | 5 | 6.4% | 1,055 | 1,171 | 1.110 | 234.2 |
| B0 · local_legacy | 8 | 57.1% | 857 | 1,134 | 1.323 | 141.8 |
| B0 · patch_evidence | 6 | 42.9% | 710 | 1,474 | 2.076 | 245.7 |
| B1 · patch_evidence | 24 | 100% | 2,578 | 3,576 | 1.387 | 149.0 |
| B 合计 · local_legacy | 8 | — | 857 | 1,134 | 1.323 | 141.8 |
| B 合计 · patch_evidence | 30 | — | 3,288 | 5,050 | 1.536 | 168.3 |

这张表回答“VLM vs Legacy 的族偏好差”：

- A 组把 65.4% 的选择给了 overview_section；B0 是 local 57.1% + patch 42.9%；B1 是 patch 100%。
- A 组只给 patch 6.4%，但 A 的 5 次 patch 实际均值 234.2，**高于 A 的 section 186.3 和 local 85.6**。A 组对 patch 的“少选”不是因为它实际差，而是因为 `feasible=null` 被模型当成不可选。
- B 组 local 均值 141.8、patch 168.3，和 A 的 local 85.6 形成对照：A 的 local 里混入了大量 high（见 4.1），把 local 均值拉低。

### 4.3 分组 × 族组的实际/预测比

| 组 | overview_section | local_legacy | patch_evidence |
|---|---:|---:|---:|
| A0 | 1.160 (n=7) | 2.928 (n=2) | — |
| A1 | 1.008 (n=9) | 0.594 (n=6) | 0.983 (n=2) |
| A2 | 0.908 (n=13) | 0.733 (n=6) | 1.814 (n=1) |
| A3 | **0.611 (n=22)** | **0.347 (n=8)** | 0.943 (n=2) |
| B0 | — | 1.323 (n=8) | 2.076 (n=6) |
| B1 | — | — | 1.387 (n=24) |

族偏差不是某一组的偶然：A2/A3 的 overview_section 比值都低于 1，A3 只有 0.611；A3 的 local 只有 0.347；而 B0/B1 的 patch 都大于 1.3。就这批数据看，**步数更多的 A2/A3 里 legacy 宽视角的高估更明显，patch 反而更被低估**；不能把它直接外推成“步数必然导致偏差”。

---

## 5. 离线局部精度代理

![fig4 local precision](../runs/m4_2_1/e4/fig4_local_precision.png)

3 cm 球、2 cm 容差（主指标；纵轴从 0.90 起，不是 0）：

| 族组 | 可用候选 | 无 GT 目标 | 3 cm 点数 | 3 cm 微平均 | 3 cm 中位 | 6 cm 微平均 | 6 cm 中位 |
|---|---:|---:|---:|---:|---:|---:|---:|
| overview_section | 46 | 4 | 440 | **0.982** | 1.000 | **0.746** | 0.747 |
| local_legacy | 24 | 6 | 242 | 0.971 | 1.000 | 0.893 | 0.979 |
| patch_evidence | 35 | 0 | 440 | **0.934** | 0.933 | 0.853 | 0.878 |

- 3 cm 球里，三族都在 0.93 以上；patch 最低（0.934 vs 0.982），差距约 4.8 个百分点（约 411/440 vs 432/440）。每个候选平均 10–13 个点（patch 约 12.6 点/候选），同一候选内的点高度相关，统计功效很低。**不能据此说 patch 的几何质量最差**。
- 6 cm 球里，overview_section 反而最低（0.746），local 最高（0.893），patch 居中（0.853）。这说明“宽视角局部邻域里的点更多但更脏”，和全点云 precision 的方向一致。
- 10 个候选的光轴上 5 cm 内没有 GT 表面：high **6/13**（offset 0.084–0.095 m），section **4/42**（offset 0.0608 m）。high 的高“无目标”比例，和它 52% 的成功率、29 的中位收益一致；但要注意这是“光轴最近点 >5 cm”的代理，不是严格的“视角空”。即使不把它当空视角，也说明 high 的瞄准点经常不在 GT 表面上。

**结论**：局部精度代理不能区分“哪族最差”；它只支持“overview/high 的宽视角局部点更脏、high 经常瞄不到 GT”这一辅证。真正区分族的是体素收益和成功率（第 4 节）。

---

## 6. 端到端结果：决策质量确实影响重建

这一节不是任务 5 条分析的核心，但它是“候选决策是否有后果”的最终证据。所有数字来自同一脚本的 `cloud_eval.csv` 与 `loop.map_summary`。

### 6.1 地图与运动成本

| 组 | 尝试 | ok | 实际合计 | 帧数 | n_surface | n_done | est_coverage | frontier | 预测 motion_cost 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | 12 | 9 | 2,683 | 10 | 3,443 | 1,357 | 0.394 | 2,086 | 3.74 m |
| A1 | 19 | 17 | 3,120 | 18 | 3,880 | 2,102 | 0.542 | 1,778 | 5.46 m |
| A2 | 29 | 20 | 3,371 | 21 | 4,131 | 2,076 | 0.503 | 2,055 | 6.76 m |
| A3 | 35 | 32 | 3,383 | 34 | 4,171 | 2,373 | 0.569 | 1,798 | 12.21 m |
| B0 | 15 | 14 | 2,608 | 15 | 3,368 | 2,116 | **0.628** | 1,252 | 1.84 m |
| B1 | 29 | 24 | 3,576 | 27 | 4,348 | 3,008 | **0.692** | 1,340 | —（null） |

- A3 用了 34 帧、预测运动成本 12.21 m，est_coverage 只有 0.569；B0 只用 15 帧、1.84 m 就到 0.628；B1 27 帧到 0.692。
- A 组发现了更多表面体素（A3 4,171 vs B0 3,368），但完成率更低、残余 frontier 更多（A3 1,798 vs B0 1,252）。这不是“没看到”，而是“看到了但没扫完/没扫准”。
- `est_coverage = n_done / n_surface`，分母是已发现表面，不是 GT；A 组发现更多表面会压低这个比值。因此不能只用 est_coverage 说 B 更好，必须同时看下面的 GT 评价。
- `motion_cost` 是候选的预测路径成本，不是实际底盘轨迹；B1 的 direction_gap 候选全是 null，无法求和。A 组选择的远视角多，运动成本明显更高。

### 6.2 最终点云 GT 评价

| 组 | 点数 | recall@2cm | precision@2cm | F1@2cm | 中位 GT 距离 | Chamfer L1 |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 3,443 | 0.786 | 0.749 | 0.767 | 10.34 mm | 15.35 mm |
| A1 | 3,880 | 0.827 | 0.726 | 0.773 | 11.18 mm | 14.91 mm |
| A2 | 4,131 | 0.869 | 0.748 | 0.804 | 10.40 mm | 14.18 mm |
| A3 | 4,171 | 0.829 | 0.733 | 0.778 | 11.13 mm | 15.05 mm |
| B0 | 3,368 | **0.922** | **0.962** | **0.942** | **7.08 mm** | **9.76 mm** |
| B1 | 4,348 | **0.967** | 0.910 | **0.938** | 8.54 mm | 9.99 mm |

- B0 用 15 帧就把 F1 做到 0.942、中位距离 7.08 mm；A3 用 34 帧只有 0.778、11.13 mm。A2 是 A 组最好的（0.804），仍低于 B0/B1。
- A 组的 precision@2cm 只有 0.73–0.75，B 组 0.91–0.96；这和既有 M4-2 总报告的“DeepSeek 组多出的是厚/斜表面返回”一致。
- **因果不能过度声称**：A 组运动更多、终止原因不同、累计点云帧数不同，这些都可能贡献几何误差；本分析只能说明“决策质量与最终重建质量同向”，不能把全部差异归因于候选族选择。B1 的 motion_cost 全 null，也无法做等运动对照。

---

## 7. 三条结论（对应任务问题）

### 结论 1：预测增益是否可靠？

**不可靠。** 全体 ρ=0.379 只是弱排序信号；分组从 A0 的 −0.200 到 B1 的 0.655，A0/B0 不显著。绝对校准在族间差 4–5 倍（overview 0.311、direction_gap 1.432），同族 local 内部还是负相关（−0.189）。free-unknown 与实际的 pooled 相关是 **−0.239**，不能作为收益代理；`total` 因为 free 权重 0.05，几乎等同于 surface。被选候选的预测排名中位数是 1，但实际收益百分位只有 0.52–0.56——**预测第一没有带来实际第一**。

### 结论 2：VLM 偏好是否可解释为“预测把大视锥当高收益”？

**要分两层。** 作为“VLM 主动追 free-unknown/大视锥”的解释：**不成立**。被选候选的 free-unknown 百分位只有 0.279–0.430，低于池中位数；VLM 的理由是 feasibility，不是 frustum 大小。
作为“评分器把宽/高视角估高，prompt 又把它们排前面”的解释：**成立，且证据充分**。overview 实际/预测 0.311、high 中位数比 0.246，而 section 0.994；A 组 51/78 选 prompt 第 1 行、66/78 选前两行；direction_gap 作为第 1 行 27 次只选 5 次，因为 `feasible=null` 被写成 “unchecked”。所以更准确的说法是：**评分器 + prompt 排序 + feasible 字段共同把 VLM 推向了 overview/high；VLM 本身并没有在优化 free-unknown**。

### 结论 3：哪些候选族实际质量最差？

**`high` 最差，`overview` 第二；`section` 不是最差，`direction_gap` 被低估。**

- high：25 次尝试只有 13 次成功（52.0%），成功步实际中位数 **29**；A2 **1/7**、A3 均值 **13**、A0 0/2；6/13 的 high 候选光轴 5 cm 内没有 GT 表面。
- overview：9/10 成功，但实际/预测 **0.311**、中位数 72；A3 均值 40.6、比值 0.192。
- section：42/44 成功、比值 0.994、中位数 109.5，是工作马；A3 晚期仍有均值 141。
- direction_gap：比值 **1.432**、中位数 **153**，A 组只选 5 次；它的 `feasible=null` 让它被系统性跳过。

---

## 8. 复现与产物

### 8.1 一键复现

```powershell
cd D:\isaac\embodied_ai
& D:\isaac\sim62\Scripts\python.exe scripts\analyze_m4_2_1_e4.py --out runs\m4_2_1\e4
```

脚本只用 NumPy/SciPy/matplotlib 与 `offline_eval.metrics`，不启动 Isaac，不写 `m2b/**`、`rgbd_recon/**`、`agent_harness/**`。

### 8.2 关键数字的读取命令

```powershell
# 分组 Spearman / 选择 / 族校准 / 局部精度都在 summary.json
& D:\isaac\sim62\Scripts\python.exe -c "import json; s=json.load(open('runs/m4_2_1/e4/summary.json')); print(json.dumps(s['spearman'], indent=2, ensure_ascii=False))"

# 组级结果（帧数、est_coverage、F1、中位距离）
Import-Csv runs\m4_2_1\e4\group_summary.csv | Format-Table group,n_ok,actual_sum_ok,map_n_frames,map_est_coverage,cloud_f1_2cm,cloud_median_gt_mm

# 族级成功率和实际/预测比
Import-Csv runs\m4_2_1\e4\family_stats.csv | Where-Object { $_.scope -eq 'all' -and $_.level -eq 'family' } | Format-Table name,n_attempts,n_ok,success_rate,actual_mean,calibration_sum_ratio

# A 组 decision 理由里的可行性关键词（unchecked=43 / 104）
Import-Csv runs\m4_2_1\e4\vlm_reason_keywords.csv | Format-Table
```

### 8.3 产物清单

| 文件 | 行/数量 | 内容 |
|---|---:|---|
| `scripts/analyze_m4_2_1_e4.py` | 1,880 行 | 全部分析、统计、图 |
| `runs/m4_2_1/e4/per_step.csv` | 139 行 | 每步预测/实际/排名/状态（含非 ok） |
| `runs/m4_2_1/e4/candidate_pool.csv` | 10,008 行 | 每步 72 候选的池内排名 |
| `runs/m4_2_1/e4/family_stats.csv` | 48 行 | 族/族组 × 组/全体，成功率、校准 |
| `runs/m4_2_1/e4/prompt_stats.csv` | 5 行 | prompt 槽位族分布 |
| `runs/m4_2_1/e4/prompt_conformance.csv` | 16 行 | prompt 第 1 行族 × 实际选中族 |
| `runs/m4_2_1/e4/vlm_reason_keywords.csv` | 5 行 | A 组 decision 理由里的可行性关键词计数 |
| `runs/m4_2_1/e4/local_precision.csv` | 116 行 | 每个 ok 候选的 3/6 cm 局部精度 |
| `runs/m4_2_1/e4/local_precision_summary.csv` | 94 行 | 局部精度聚合 |
| `runs/m4_2_1/e4/cloud_eval.csv` | 6 行 | 最终点云 GT 评价 |
| `runs/m4_2_1/e4/group_summary.csv` | 6 行 | 组级结果汇总 |
| `runs/m4_2_1/e4/summary.json` | — | 全部聚合（含 GT 边界、口径、notes） |
| `runs/m4_2_1/e4/fig1_pred_vs_actual.png` | — | 预测 vs 实际散点（分组） |
| `runs/m4_2_1/e4/fig2_family_calibration.png` | — | 族校准比 + 实际中位数 |
| `runs/m4_2_1/e4/fig3_selection.png` | — | 族选择份额 + prompt 行分布 |
| `runs/m4_2_1/e4/fig4_local_precision.png` | — | 3/6 cm 局部精度 |
| `runs/m4_2_1/e4/fig5_free_vs_surface.png` | — | 池百分位 + standoff 兑现比 |

图 1–5 均用原生 `read_image` 逐张检查过：fig1 标题不再截断；fig2 对 n<5 的 level 加了 hatch 并标注；fig3 标了第 1 行/前 2 行比例；fig4 纵轴从 0.90 起并在标题注明；fig5 对 3 个离散 standoff 加 ±4 mm 抖动（仅为可见性，不是测量噪声）。

---

## 9. 局限

1. **没有反事实**：未选候选没有实际收益，无法计算“如果选另一个会怎样”；所有实际排名只在已执行步内比较。
2. **每组 n=1**：这是六条真实 episode，不是多 seed 的对照实验；终止原因不同（A0/A1 STOP_UNCERTAIN、A2/B1 STOP_EXECUTION_FAILURE、A3 STOP_BUDGET、B0 STOP_UNCERTAIN），不能把组间差异当成单一变量的因果效应。
3. **GT 同源**：GT 网格来自同一仿真资产，accuracy 不是独立精度证据；recall/precision 用于组间相对比较。
4. **局部精度代理弱**：3 cm 球内平均 10–13 点/候选，且同一候选内的点高度相关；patch 与 overview_section 的 3 cm 差异约 21/440 点。6 cm 更稳但仍受累计点云和轨迹影响。不要用它单独给族排序。
5. **B1 motion_cost 全 null**：无法做等运动成本对照；A 组运动成本更高是“选择远视角”的后果，但也可能是点云变差的共同原因，不能全部归因于候选族。
6. **prompt 重建是离线复刻**：按 `vlm_live.py` 的过滤/排序/截断规则重建，95 个执行步全部能重建；但 rejected 的 9 次 VLM 调用没有持久化 snapshot/candidates，无法重建其 prompt，只能从 decision 文件看到它们被 validator 拒绝。

### 附：被拒绝的 VLM 尝试（有 vlm 目录、无 step_log 行）

| 组 | 执行步 | VLM decision 文件 | 被拒步 |
|---|---:|---:|---|
| A0 | 12 | 15 | 12, 13, 14 |
| A1 | 19 | 22 | 4, 6, 21 |
| A2 | 29 | 31 | 27, 29 |
| A3 | 35 | 36 | 20 |
| **A 合计** | **95** | **104** | **9** |

A0 的 termination 正是 “policy produced no valid decision (validator rejected all attempts)”；A1 同样。这解释了 A0/A1 的提前停止：不是“没有候选”，而是连续被 validator 拒绝。
