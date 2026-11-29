# M4-2.1 · 根因综合（E1–E4 汇总）

**结论先行**：M4-2 中 DeepSeek 组「点云更厚、precision 低、GT 覆盖反而低」不是 VLM 解析错误、
不是控制字段越界、也不是运动执行误差，而是**给 VLM 的候选增益口径与视角质量脱钩**：

> 增益 = 「视锥内将被翻成 done 的表面体素数」；大视锥、远距离的 `overview/section` 机位因此得分最高；
> 但这些视角的单帧深度精度比近距离 `high/local` 差 2–4 倍，新增体素 19% 超过 2 cm；
> VLM 又严格按 prompt 里 predicted gain 排序选第一行 → 系统性偏向远视锥 → 点云变厚、precision 下降。

---

## 1. 五层证据链

### E2（位姿）— 排除项
- 命令 vs 实际平移中位 60–93 mm、p90 104–529 mm（B1 最差），六组同量级。
- 融合使用 `poses.mapping == poses.actual`，几何不被命令误差污染；GT 位姿与 actual 在本仿真一致，
  所以「GT 位姿重融合」无信息量。
- 位姿误差的真实影响是**视角偏移**（0.06–0.09 m @0.6 m ≈ 6–9°），压低目标像素占比（A 18–20% vs B 27–29%）。

### E1（单帧）— 首要变量
- A 组自己的帧：单帧精度 **4.6–5.9 mm**、帧内 p90 19–22 mm；B0/B1：**1.4–1.7 mm**、p90 4–8 mm。
- 工作距离：A **0.59–0.61 m**，B **0.42–0.48 m**；0.55–0.60 m 段沿轴残差 ~11 mm，是 0.30–0.40 m 段的 6 倍。
- 同批定向采集：`section` 4.64 mm vs `high` 2.06 mm（2.2×）。

### E3（融合）— 放大量化地板，暴露坏增量
- 独立单帧 2.06 mm → 融合 7.37 mm、p90 17.9 mm、precision@2cm 92.8%；
  **只融合 1 帧就已经 6.70 mm** → 退化地板来自 2 cm 体素中心表示（半对角线 ~1.7 cm），不是「帧太多」。
- 累积 1→12 帧：median 6.70→7.37 mm，p90 17.2→17.9 mm，缓慢上升。
- 逐帧新增体素质量：`section` 13.2 mm / **18.9% 坏**（单帧 `frame_009` 高达 26.2 mm / 73% 坏）；
  `high` 6.9 mm / **0% 坏**；`overview` 9.1 mm / 2.6% 坏。
  → A 组 p90 36–38 mm 只能由这类「坏增量」解释；量化地板（~15–18 mm）对所有组相同。

### E4（候选与决策）— 机制
- `Spearman(predicted_surface_gain, actual_new_surface)` pooled **0.379**（A0 −0.200、B0 0.273 不显著）；
  族间实际/预测比差 4–5 倍：`section` 0.994、`overview` 0.311、`high` 0.718、`direction_gap` **1.432**。
- VLM **65.4% 选 prompt 第一行**、84.6% 前两行；被选候选 predicted surface 百分位 0.975–0.996。
- `direction_gap`（实际收益最高、中位 153 voxels）41/41 因 `feasible=null` 被跳过，且在 A 组只占选择 6.4%。
- 「VLM 追 free-unknown」不成立（被选 free 百分位 0.28–0.43）；真因是**评分器把 overview/high 估高 + prompt 按 predicted 排序**。

### 组级结果（GT 离线，8,000 采样，同一缓存）
| 组 | 步数/终止 | precision@2cm | p90 | recall@2cm | F1@2 |
|---|---|---|---|---|---|
| A0 (off) | 12 / STOP_UNCERTAIN | 74.9% | 37.8 mm | 78.6% | 76.7% |
| A1 (low) | 19 / STOP_UNCERTAIN | 73.4% | 35.8 mm | 82.7% | — |
| A2 (high) | 29 / STOP_EXECUTION_FAILURE | 74.9% | 36.6 mm | 86.9% | — |
| A3 (max) | 35 / STOP_BUDGET | 73.3% | 36.1 mm | 82.9% | 77.8% |
| B0 local | 15 / STOP_UNCERTAIN | **96.2%** | **15.8 mm** | 92.2% | 94.2% |
| B1 mock | 29 / STOP_EXECUTION_FAILURE | 91.0% | 19.4 mm | **96.7%** | 93.8% |

---

## 2. 因果链（可复核）

1. **候选生成**：增益只数「视锥内 undone→done 的体素」，无几何质量项；`overview/section` 视锥大、距离远，
   predicted gain 天然最高，并占据 snapshot 的 48 条候选列表前部。
2. **可行性预算**：48 次检查按全局排序消耗，`direction_gap`/近距离候选大量落在 `feasible=null`；
   snapshot 的 `feasible` 过滤与 VLM 的 “unchecked” 判读把它们排除（43 份 decision 明写 unchecked）。
3. **Prompt 排序**：候选表按 predicted 排序（VLM 65% 选第一行），且未给距离/质量信息，
   模型无从判断「这一个 overview 会比那个 patch 特写更毛」。
4. **视角执行**：远视锥机位工作距离 0.59–0.61 m，单帧深度误差 5–6 mm；
   `section` 增量体素 13 mm、19% >2 cm。
5. **融合**：2 cm 体素量化地板 + 坏增量 → 最终云 median 10–11 mm、p90 36–38 mm、precision 73–75%。
6. **表现**：GT 覆盖反而低于 B0/B1（A 的体素多但位置偏、p90 大），F1 低 16–18 pp。

**一句话**：VLM 没有「理解错」，它在最大化被给错的效用函数。

---

## 3. 与「思考等级」的关系

- A0→A3 的 precision 73.3–74.9%、p90 35.8–37.8 mm 几乎不随 thinking 变化（A3 max 也只是 35 步把 recall 推到 82.9%）。
- 说明**瓶颈在候选/效用口径**，不在推理深度；thinking 只放大 API 成本（prompt ×5–6、延迟 ×3.5–4）。
- E4 进一步显示：thinking 高的组 Top-1 命中略好（A3 0.615 vs A0 −0.200），
  但因为整个候选集都偏「远视锥」，排名再好也在错误的子集里选。

---

## 4. 据此确定的修复（Phase 6，独立开关）

| # | 修复 | 落点 | 开关 |
|---|---|---|---|
| F1 | 距离先验 `geometric_quality_prior=(0.45/standoff)²∈[0.05,1]`，与增益并列 | `agent_harness/candidates.py` | `quality_prior_reference_m`（None 关闭） |
| F2 | 候选池按 `total_gain × quality_prior` 排序（bounded snapshot 不再被远视锥占满） | 同上 | `quality_aware_ranking` |
| F3 | 各族公平可行性预算（每源配额，`direction_gap` 不再被 48 次检查耗尽） | 同上 | `fair_feasibility_budget` |
| F4 | Prompt 暴露 `standoff_m` / `geometric_quality_prior` / `quality_adjusted_gain`，并注明「free-unknown 不是表面、增益接近时优先质量」 | `agent_harness/vlm_live.py`、`world/snapshot.py` | 默认开 |
| F5 | 记录缺陷（不影响几何，但影响复算）：decision 文件名覆盖、`agent_memory/maps` 跨 episode 撞号、session link 只查存在 | `vlm_live.py`、`memory.py`、`world/session.py` | 单列修复 |

**不采用**：删离群点/截断点云提 precision（任务明令禁止）、改融合阈值、给 VLM GT 信息。

## 5. 验证（12 步，同场景/同执行器/同预算，thinking=off）

| 组 | 步数 | precision@2cm | p90 | recall@2cm | F1@2 | median |
|---|---|---|---|---|---|---|
| C2 = A0 原版 | 12 | 74.9% | 37.8 mm | 78.6% | 76.7% | 10.3 mm |
| **C3 = 修复后** | 12 | **93.0%** | **18.1 mm** | **83.6%** | **88.0%** | **7.8 mm** |
| 参考 B0 local | 15 | 96.2% | 15.8 mm | 92.2% | 94.2% | 7.1 mm |

- 修复后 12 步：precision +18.1 pp、p90 −19.7 mm、F1 +11.3 pp、median −2.6 mm，接近 B0。
- 选择行为从「section/overview 主导」变为 `direction_gap` 6 次、`section` 4 次、`overview` 1 次、`side_low` 1 次。
- C3 36 步与 3 次重复仍在运行/待跑（见实验报告的执行状态）。

## 6. 诚实边界

1. 组级 n=1；E1/E3 的族别样本小（4–5 帧/族），结论方向明确但置信区间未给。
2. 体素量化地板是共同项，本轮不主张换分辨率；若换 res=0.01，绝对精度会改善但不改变「远视锥更毛」的排序。
3. `poses.ground_truth == actual` 限制了位姿对照的信息量（M2-B4 仿真特性，不是本轮引入）。
4. 记录缺陷（decision 覆盖、map 撞号）让部分组的历史逐步重建不完整；已单列，不与几何结论混用。
5. 尚未完成 4 思考等级 × 3 重复 × 36 步的完整矩阵；已完成的证据足以定位并验证修复方向，
   全矩阵属于验收指标统计，需按实验报告的成本表继续投入。

## 7. 产物索引

- `docs/M4_2_1_DATA_AUDIT.md`（Phase 0，589 行）
- `docs/M4_2_1_E1_SINGLE_FRAME_REPORT.md`、`M4_2_1_E2_MOTION_REPORT.md`、`M4_2_1_E3_FUSION_REPORT.md`
- `docs/M4_2_1_E4_VLM_DECISION_REPORT.md`（390 行）
- `runs/m4_2_1/{e1_memory,e2,e3,e4,frames,viz}/`
- `runs/m4_2_1/gt_compare.json`（五组 GT 对比）
