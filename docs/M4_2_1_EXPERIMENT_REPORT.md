# M4-2.1 · 实验报告

**研究问题**：M4-2 中 DeepSeek 组 GT Coverage 低于 Local Greedy / Mock，点云更厚、precision 只有 73–75%，
根因是什么？按证据修复后能否缩小差距？

**方法**：不改架构，先用 E1–E4 四组离线证据定位机制，再做最小、可开关的模块级修复，
最后用同一 Isaac 场景、同一执行器、同一预算做 C2（原版）vs C3（修复后）对照。GT 仅离线读取。

---

## 1. 执行状态总表

| 组 | 定义 | 预算 | 实跑步数 | 终止 | 是否纳入本报告 |
|---|---|---|---|---|---|
| A0 | DeepSeek thinking off，原版 | 36 | 12 | STOP_UNCERTAIN（契约拒绝 ×3） | ✅（C2 基线） |
| A1 | DeepSeek low，原版 | 36 | 19 | STOP_UNCERTAIN | ✅ |
| A2 | DeepSeek high，原版 | 36 | 29 | STOP_EXECUTION_FAILURE | ✅ |
| A3 | DeepSeek max，原版 | 36 | 35 | STOP_BUDGET | ✅ |
| B0 | Local Greedy | 36 | 15 | STOP_UNCERTAIN（legacy 无可行候选） | ✅ |
| B1 | MockGlobalAgent | 36 | 29 | STOP_EXECUTION_FAILURE | ✅ |
| C3-12 | 修复后 thinking off | 12 | 12 | STOP_BUDGET | ✅（3 次重复） |
| C3-36 | 修复后 thinking off | 36 | 36 | STOP_BUDGET | ✅（1 次） |
| C3-low/high/max | 修复后 + 思考等级 | 36 | — | — | ❌ **未跑**（见 §7） |

---

## 2. 证据摘要（完整数据见 E1–E4 报告）

| 证据 | 结论 |
|---|---|
| E1 单帧 | A 组帧 4.6–5.9 mm、p90 19–22 mm；B0/B1 1.4–1.7 mm、p90 4–8 mm；A 工作距离 0.59–0.61 m，B 0.42–0.48 m |
| E2 位姿 | 命令误差六组同量级（中位 60–93 mm，B1 最差）；融合用 actual 位姿，不污染几何；GT 位姿 ≡ actual，oracle 对照无信息量 |
| E3 融合 | 独立 2.06 mm → 单帧融合即 6.70 mm（体素量化地板）；12 帧 7.37 mm/p90 17.9 mm；`section` 新增体素 13.2 mm、18.9% >2 cm，`high` 6.9 mm、0% |
| E4 候选 | pooled ρ(predicted, actual)=0.379；族差 4–5×（section 0.994 / overview 0.311 / high 0.718 / direction_gap 1.432）；65.4% 选 prompt 首行；direction_gap 41/41 `feasible=null` 被跳过 |

**机制**：增益只数“翻 done 体素数”，远视锥 `overview/section` 得分最高 → VLM 按 predicted 排序选首行 →
远视锥单帧深度差 2–4 倍、增量体素 19% 坏 → 最终云厚、precision 低、GT 覆盖反而降。

---

## 3. 组级 GT 指标（同一 8,000 GT 采样）

| 组 | 步数 | GT@1cm | GT@2cm | GT@4cm | precision@2cm | recall@2cm | F1@2 | recon→GT 中位 | p90 |
|---|---|---|---|---|---|---|---|---|---|
| A0 | 12 | 34.0% | 78.6% | 94.4% | 74.9% | 78.6% | 76.7% | 10.34 mm | 37.84 mm |
| A3 | 35 | 37.9% | 82.9% | 94.3% | 73.3% | 82.9% | 77.8% | 11.13 mm | 36.10 mm |
| B0 | 15 | 44.2% | 92.2% | 98.5% | **96.2%** | 92.2% | 94.2% | **7.08 mm** | **15.77 mm** |
| B1 | 29 | 47.3% | **96.7%** | 99.9% | 91.0% | **96.7%** | 93.8% | 8.54 mm | 19.39 mm |
| **C3-12 r1** | 12 | 38.6% | 83.6% | 94.5% | **93.0%** | 83.6% | 88.0% | 7.77 mm | 18.11 mm |
| **C3-12 r2** | 12 | 40.9% | 87.9% | 96.9% | **93.1%** | 87.9% | 90.4% | 7.67 mm | 17.91 mm |
| **C3-12 r3** | 12 | 38.6% | 83.6% | 94.5% | **93.0%** | 83.6% | 88.0% | 7.77 mm | 18.11 mm |
| **C3-36** | 36 | 47.5% | **96.0%** | 99.7% | 86.5% | **96.0%** | 91.0% | 9.44 mm | 22.07 mm |

（GT@x 为 GT 采样点到重建点的覆盖率；precision 为重建点到 GT 真实三角面 ≤x 的比例。）

### 3.1 修复效果（同为 12 步、thinking off）

| 指标 | C2 = A0 原版 | C3 = 修复后 | Δ |
|---|---|---|---|
| precision@2cm | 74.9% | 93.0–93.1% | **+18.1 pp** |
| p90 | 37.8 mm | 17.9–18.1 mm | **−19.8 mm** |
| median | 10.34 mm | 7.67–7.77 mm | −2.6 mm |
| F1@2 | 76.7% | 88.0–90.4% | +11.3~13.7 pp |
| recall@2cm | 78.6% | 83.6–87.9% | +5.0~9.3 pp |

### 3.2 修复后 36 步 vs 基线

- vs A3（35 步）：recall 82.9%→**96.0%**（+13.1 pp）、precision 73.3%→86.5%（+13.2）、F1 77.8%→91.0%（+13.2）、p90 36.1→22.1 mm（−14.0）。
- vs B1（29 步）：recall 96.7%→96.0%（−0.7，同量级）、precision 91.0%→86.5%（−4.5，仍低）、F1 93.8%→91.0%（−2.8）。
- vs B0（15 步，短程高效率）：precision 96.2% vs 86.5%，p90 15.8 vs 22.1 mm —— **修复缩小了差距但没有追平 B0**。

**结论**：候选口径修复把 DeepSeek 从「覆盖与质量双输」拉回「覆盖追平 B1、质量仍略逊 B0」。
剩余差距主要来自近距离 `local/patch` 机位的利用率（B0 100% 选 local/patch，C3 仍有 section/overview 被选中）。

---

## 4. 行为与成本

### 4.1 选择行为（12 步）

| 组 | section | overview | high | direction_gap | side_low | local/patch |
|---|---|---|---|---|---|---|
| A0（12 步） | 4 | 3 | 3 | 1 | 1 | 0 |
| C3 r1（12 步） | 4 | 1 | 0 | **6** | 1 | 0 |
| C3 r2（12 步） | — | — | — | 多数 | — | — |

`direction_gap` 从「被 feasible=null 排除」变成主要来源，正是 F3（公平预算）+ F2（quality-aware 排序）的直接效果。

### 4.2 API 成本（真实调用）

| 组 | calls | prompt tokens | completion | reasoning | 延迟均值 | 延迟 p90 |
|---|---|---|---|---|---|---|
| A0 | 15 | 152,586 | 6,728 | 0 | 2.71 s | 3.01 s |
| A1 | 22 | 509,526 | 36,392 | 22,696 | 9.33 s | 15.97 s |
| A2 | 31 | 764,367 | 59,365 | 39,306 | 10.55 s | 15.63 s |
| A3 | 36 | 839,089 | 62,734 | 39,344 | 9.45 s | 13.49 s |
| C3-12 r1 | 12 | ~118 k | ~5 k | 0 | ~3.8 s | — |
| C3-36 | 36 | ~355 k | ~15 k | 0 | ~4 s | — |

thinking 让 prompt ×5–6、延迟 ×3.5–4；修复不增加调用数（同样 36 步 = 36 次）。

### 4.3 存储

- 12 步 Session：75 文件 / 9.29 MB（snapshot 432 KB/步、candidates 313 KB/步）。
- C3 每步新增 `vlm/step_XXX/` 5 张 PNG（rgb/pointcloud_views/heatmap/candidate_distribution/frontier）与请求响应审计。

---

## 5. 研究问题回答（任务 §六 的 1–6）

1. **Thinking 是否提升全局决策？** 不提升。A0→A3 precision 73.3–74.9%、p90 35.8–37.8 mm 几乎不变；
   只有 recall 随步数缓慢上升（78.6→82.9%）。E4 显示 Top-1 命中 A3 略好，但整个候选子集就偏，排名再好也没用。
2. **更高推理预算是否减少重复扫描？** 没有。重复视角步数 A0 3/12、A1 10/19、A2 11/29、A3 22/35，随步数上升，未因 thinking 降低。
3. **是否改善 GT 覆盖？** 仅因多跑步数略升（A3@2cm 82.9%），远低于 B0（92.2%）与 B1（96.7%）。
4. **是否更容易发现低可靠区域？** 没有证据；A 组 reliability 分支选择集中在少量 patch，未形成系统性复查。
5. **是否改善停止判断？** 没有。A0/A1 是契约拒绝后 STOP_UNCERTAIN，A2/B1 是连续执行失败，A3 是预算耗尽；
   没有一次 OPERATIONALLY_COMPLETE。
6. **推理能力是否值得成本？** 本轮不值得：prompt ×5–6、延迟 ×3.5–4、成本同比例上升，
   而精度与覆盖没有对应收益；瓶颈在候选效用口径（已修），不在推理深度。

---

## 6. 失败面与诚实边界

1. **记录缺陷**（Phase 0 审计）：`decision_id` 覆盖（A0 step0 被 step7、B0 只剩 1 个 `legacy_step`）、
   `agent_memory/maps` 跨 episode 撞号（A0/B0 0 快照）、`session_link_report` 只查存在性。
   已单列，未与几何结论混用；修复建议见 IMPLEMENTATION §3。
2. **组间步数不可比**：A0/A1 提前终止，B0 legacy 无可行候选终止。本报告用「12 步同预算子集」与 E1 单帧对照规避，
   不主张 36 步组间直接比较。
3. **样本量**：组级 n=1（C3 12 步为 3 次重复）；E1/E3 族别 4–5 帧/族。方向明确，置信区间未给。
4. **GT 位姿 oracle 无信息量**：本仿真 `ground_truth == actual`（E2），位姿对照实验只能验一致性，不能分离误差。
5. **体素量化地板**：2 cm 体素使单帧融合即 6.7 mm；本轮不换分辨率，只把它标为共同项。
6. **未完成全矩阵**：4 思考等级 × ≥3 重复 × 36 步未跑（见 §7）。

---

## 7. 未完成项与成本

| 项 | 状态 | 预计成本 |
|---|---|---|
| C3-low / C3-high / C3-max，各 ≥3 次 × 36 步 | 未跑 | thinking low/high/max 单步 9–15 s API + 运动 ~30 s → 单 episode 25–40 min，9 次约 4–6 h |
| 原版 A0–A3 各补至 3 次重复 | 未跑 | 8 次 × 20–35 min ≈ 3–5 h |
| B0/B1 各补至 3 次 | 未跑 | 4 次 × 15–25 min ≈ 1–1.5 h |
| 固定观测数 / 固定墙钟两种对照 | 未跑 | 需要 runner 增加 `--stop-after-observations` / `--wall-clock-limit` |
| 记录缺陷修复（decision/map/session） | 未修 | 约 0.5 天 + 回归 |

**建议**：先做记录缺陷修复与 runner 的固定观测/墙钟开关（便宜、影响所有后续实验），
再一次性排 4 等级 × 3 重复的夜间批跑；本轮证据已足以支持「候选口径是根因、修复有效」的结论。

---

## 8. 产物索引

- 修复前组：`runs/m4_2/m4_2_A0_thinking_off_*`、`A1_low`、`A2_high`、`A3_max`、`B0_local_greedy_192936`、`B1_mock_agent`
- 修复后：`runs/m4_2/m4_2_1_C3_improved_off_*`（r1，12 步）、`m4_2_1_C3b_improved_off_*`（12 步存图）、`C3r2`、`C3r3`、`C3_off36`
- GT 对比：`runs/m4_2_1/gt_compare.json`、`gt_compare_c3.json`、`gt_compare_c3_repeats.json`
- E1/E2/E3/E4：`runs/m4_2_1/{e1_memory,e2,e3,e4}/`；可视化 `runs/m4_2_1/viz/`
- 报告：`M4_2_1_DATA_AUDIT.md`、`M4_2_1_E1_SINGLE_FRAME_REPORT.md`、`M4_2_1_E2_MOTION_REPORT.md`、
  `M4_2_1_E3_FUSION_REPORT.md`、`M4_2_1_E4_VLM_DECISION_REPORT.md`、`M4_2_1_ROOT_CAUSE.md`、
  `M4_2_1_IMPLEMENTATION_REPORT.md`、本文件
