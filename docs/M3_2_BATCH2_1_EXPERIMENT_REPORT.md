# M3-2 Batch 2.1 — 实验报告（候选池消融 + 双向重建评价 + 初始位姿复现）

日期：2026-11-17　基座：M3-2 Batch 2（12/24 步两策略对照）
数据目录：`runs/m3_2_batch2_1/`（第一轮）、`runs/m3_2_batch2_1_r2/`（第二轮）、`runs/m3_2_batch2_1_r3/`（初始位姿）
GT：`assets/aircraft_fuselage_s3_gt.obj` + lift 0.45 m，仅在 `scripts/evaluate_batch2_1_ablation.py` 离线读取；
在线链路（ScanContext / CandidateProvider / MockGlobalAgent / StopGuard）零 GT。

## 1. 方法

- 统一策略 `mock_global_agent`、统一 12 步预算、统一场景/相机/地图分辨率（0.02 m）、统一 MotionBackend
  （`IsaacMotionBackend` → M2-B4 冻结运动链）、统一 StopGuard 配置；唯一变动量是 `pool_share`（Legacy 视角池
  种子占比）：A=0.0、B=0.3、C=0.55、D=0.8。
- **第一轮**：Batch 2 原候选默认（standoff 含 0.75 m）、循环无失败候选抑制。
- **第二轮**：候选修复（standoff 改为 0.45/0.60 m）+ 循环开启 `suppress_failed_candidates`（同一失败候选不再重复选中），
  其余完全相同。第二轮用于把「候选是否可执行」与「循环是否反复撞同一候选」两个因素分开。
- 12 步是唯一预算（24 步已知在 Batch 2 第 13 步后被上游底盘失败截断）。
- 每步写 `decisions/round_NNN.json`（ScanContext、候选池、Decision、MotionPlan、ExecutionResult），
  `batch2_loop.json` 记录 termination 与 map_summary。

## 2. 第一轮结果（Batch 2 原默认，未抑制失败候选）

| 组 | pool_share | 步数 | 终止 | surface | GT@1cm | GT@2cm | GT@4cm | P@2cm | F1@2cm | median recon→GT | p90 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.00 | 4 | STOP_EXECUTION_FAILURE | 1031 | 0.164 | 0.419 | 0.572 | 0.998 | 0.590 | 5.3 mm | 11.2 mm |
| B | 0.30 | 6 | STOP_EXECUTION_FAILURE | 2557 | 0.342 | 0.802 | 0.936 | 0.890 | 0.844 | 6.9 mm | 21.2 mm |
| C | 0.55 | 12 | STOP_BUDGET | 4189 | 0.457 | 0.946 | 0.993 | 0.884 | 0.914 | 8.6 mm | 21.1 mm |
| D | 0.80 | 6 | STOP_ERROR | 3350 | 0.452 | 0.931 | 0.977 | 0.912 | 0.922 | 6.8 mm | 18.8 mm |

第一轮的两个事故（均为真实缺陷，已修）：

1. A/B 的失败候选集中在 **0.75 m standoff** 的几何候选上：A 第 2–4 步反复选中同一
   `gc_dir_p_14_9_6_00_075_+0.00#2`，`base_tilt_exceeded`（底盘偏差 2.45 m、倾角 90.8°）；B 步 4–6 同样。
   Round 1 全部 8 个 0.75 m 几何候选执行里 6 个失败，而 0.45/0.60 m 几何候选 6/6 成功。
2. D 第 6 步 `direction_gap` 候选让相机垂直向下，`ValueError: up vector is parallel to the view direction`
   → `STOP_ERROR`，整段 episode 丢失。

## 3. 第二轮结果（修复后 + 失败候选抑制，12 步预算）

| 组 | pool_share | 步数/成功 | 终止 | surface | GT@1cm | GT@2cm | GT@4cm | P@2cm | F1@2cm | median recon→GT | p90 | chamfer L1 | 密度 pts/m² |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.00 | 10 / 6 | STOP_NO_FEASIBLE_VIEW | 3529 | 0.423 | 0.872 | 0.929 | 0.859 | 0.865 | 8.1 mm | 22.4 mm | 12.5 mm | 1911 |
| B | 0.30 | 12 / 11 | STOP_BUDGET | 3887 | 0.460 | 0.940 | 0.993 | 0.894 | 0.917 | 7.9 mm | 20.6 mm | 10.3 mm | 2105 |
| C | 0.55 | 12 / 12 | STOP_BUDGET | 4190 | 0.457 | 0.946 | 0.993 | 0.884 | 0.914 | 8.6 mm | 21.1 mm | 10.6 mm | 2269 |
| D | 0.80 | 9 / 5 | STOP_NO_FEASIBLE_VIEW | 3350 | 0.452 | 0.931 | 0.977 | 0.912 | 0.922 | 6.8 mm | 18.8 mm | 10.2 mm | 1814 |

要点：

- **C 与第一轮完全一致**（4190 / 0.9457 / 0.9137，逐值相同）：修复项对 C 的轨迹零影响，说明第二轮只改变了
  A/B/D 的失败面，等价于一次受控对照。
- 纯证据几何（A）在 10 步内达到 GT@2cm **87.2%**（6 次成功采集），但第 7–10 步连续 4 次运动失败
  （`+x` 端上表面 patch `p_17/*`、`p_18/*`：`base_tilt_exceeded` / `base_move_incomplete`）后以
  `STOP_NO_FEASIBLE_VIEW` 结束 —— 这不是"完成"。
- B（0.3）与 C（0.55）在 12 步内 GT@2cm 94.0% vs 94.6%、F1 91.7% vs 91.4%、median 7.9 vs 8.6 mm，
  **差异小于单次运行的波动量级**（见 §5），不能据此断言 0.3 优于 0.55；能说的是 0.3 已经拿到 0.55 的绝大部分收益。
- D（0.8）只剩 5 次成功采集（9 步）：池候选占比过高时，几何候选被压缩到 84 个（A/B/C 分别为 288/300/384），
  一旦进入不可达区域，可行候选很快耗尽。

## 4. 双向指标对 Batch 2 结论的修正（12 步、同 GT 缓存）

| 策略 | 步数 | GT@1cm | GT@2cm | P@2cm | F1@2cm | median recon→GT | p90 | 法向中位角 | ≤30° 比例 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MockGlobalAgent（Batch 2） | 12 | 0.457 | **0.946** | 0.884 | 0.914 | 8.6 mm | 21.1 mm | 23.2° | 0.594 |
| LegacyGreedy（Batch 2） | 12 | 0.353 | 0.770 | **0.983** | 0.864 | **6.4 mm** | **13.9 mm** | 16.3° | 0.715 |
| 纯证据几何（A，本轮） | 10 | 0.423 | 0.872 | 0.859 | 0.865 | 8.1 mm | 22.4 mm | — | — |

结论：**Mock 的覆盖优势真实存在（+17.6 pp recall@2cm、+5.0 pp F1），但代价是精度下降（−10 pp precision@2cm、
recon→GT 中位 +2.2 mm、p90 +7.2 mm、法向一致性更差）。** "覆盖更多"与"更毛糙"同时成立，两者都必须报告。

## 5. 行为指标（第二轮）

| 组 | 生成候选（几何/池） | 选中（几何/池） | 重复视角 | patch 切换 | 访问 patch 数 | 每次成功采集新增 surface |
|---|---|---|---:|---:|---:|---:|
| A 0.00 | 288 / 0 | 10 / 0 | 0.20 | 8 | 18 | 588 |
| B 0.30 | 300 / 132 | 6 / 6 | 0.25 | 8 | 15 | 353 |
| C 0.55 | 384 / 480 | 7 / 5 | 0.25 | 10 | 12 | 349 |
| D 0.80 | 84 / 348 | 4 / 5 | 0.11 | 8 | 7 | 670 |

- 重复视角定义：两次执行位姿 ≤0.10 m 且 ≤10°（用执行位姿，不用候选位姿）。
- A 的"每次成功采集新增 surface"最高（588），因为它每次都挑预测增益最大的点；代价是很快撞上不可达区域。
- D 的重复视角最低但成功采集最少（5 次），说明"少重复"不等于"更有效"。

## 6. 初始位姿复现（≥3 初始位姿的尝试与阻塞）

`scripts/run_m3_2_batch2_episode.py` 新增 `--spawn-x/--spawn-y/--spawn-yaw-deg`，逐项实测：

| 初始位姿 | 结果 |
|---|---|
| 出厂 spawn (1.35, 0, yaw π) | 12 步完整（C 组，GT@2cm 94.6%） |
| 同位姿 yaw 90° | 8 步后 `STOP_NO_FEASIBLE_VIEW`；第 5–8 步连续 `base_tilt_exceeded`；GT@2cm 76.0%、P@2cm 98.9%、F1 86.0%（surface 2302） |
| 同位姿 yaw 0° | 复位即失败：`RuntimeError: depth frame contains no finite values` |
| (0, 1.25) / (-1.05, 0) / (-1.35, 0) | 同样的复位失败（相机无有效深度） |
| (0, -1.25) 方向 | 未测（同上，边界外） |

结论：这个 USD 场景只有**出厂初始位姿**稳健；换位置会让机器人落在工作台/墙体几何里（深度全空），换朝向会让
首帧有效但长距离行驶+大角度转向触发上游底盘翻倒（tilt 90.8°、reached z = −0.08 m）。因此本轮**只完成
1 个位置的 3 种朝向**（π 完整、90° 早停、0° 无法启动），不能给出跨位姿统计；原因是场景/运动栈约束，未改冻结区。
这本身是发现：**当前闭环对初始位姿高度敏感，跨位姿复现需要先修 spawn 合法性与底盘行驶稳定性**。

yaw 90° 的数据同时提供了"单次运行波动"的下界：同一配置 12 步 recall 94.6% → 8 步 76.0%（步数少 4 步、
surface 少 45%），说明**覆盖率主要由成功采集次数决定**，任何跨配置比较都必须同时报告步数与成功次数。

## 7. 九问答复

1. **94.58% 可信吗？含义是什么？** 数字可复现（本轮重算 Mock 12 步 GT@2cm = 94.57%，与 Batch 2 的 94.58% 一致），
   但它衡量的是"GT 表面采样点在 2 cm 内有已观测 SURFACE 体素中心"的比例。体素边长 0.02 m，体素中心到真实表面的
   距离天然 ≤ 约 1.7 cm，所以 **@2cm 是结构性饱和指标**（审计用 300k 稠密采样验证 @2cm/@4cm 的"理想重建"均为 100%），
   它说明"几乎整机都被扫到过一次"，不说明表面重建精度。
2. **曲线是否错标？** 是。原 `completeness_curve.png` 的数值一直是 `completeness_score`，纵轴却写 "GT surface coverage"；
   已改为 "Completeness Score (evidence metric, not GT)"，并新增独立的 `gt_coverage_compare.png`。另发现曲线第 12 点
   对应 map_version 12（不是最终 13），已在图注中改为"per-step"而不再暗示终态。
3. **双向评价后 Mock 是否仍优？** 覆盖维度仍优（recall@2cm 94.6% vs 77.0%，F1 91.4% vs 86.4%），精度维度更差
   （precision@2cm 88.4% vs 98.3%，recon→GT 中位 8.6 vs 6.4 mm，法向 ≤30° 比例 59% vs 72%）。结论是"更全但更毛"，
   不是全面更优。
4. **是否存在体素变厚/虚高？** 部分存在。11.6% 的重建点距 GT 真实表面 > 2 cm，@1cm 只有 56%：这既来自 2 cm 体素
   量化（下限），也来自跨视角叠加出的厚表面。用 @2cm 单一指标会系统性高估质量。
5. **纯 Evidence 能否独立生成可行视角？** 能，但不够稳。A 组 10 步内 6 次成功、GT@2cm 87.2%，单次采集效率最高
   （588 体素/次）；随后连续 4 次在 `+x` 端不可达区域失败。没有 Legacy 池位姿时，缺少"动力学已验证"的备用机位。
6. **Legacy 贡献多少？** 0.3 的池占比就把 12 步跑满并把 GT@2cm 从 87.2% 提到 94.0%（相当于 0.55 的 99.4%），
   同时精度略高（P 89.4% vs 88.4%、median 7.9 vs 8.6 mm）。0.55→0.8 没有可分辨收益，反而因几何候选被压缩而变脆。
7. **最合适 pool_share？统计证据？** 本轮证据支持 **0.3–0.55 之间**；0.3 更省、更稳、精度略好，0.55 的 surface 更多
   （4190 vs 3887）但 GT 指标无可分辨增益。**没有统计显著性证据**：每组 n=1，且 yaw 90° 的对照说明单次运行波动
   远大于 0.3 与 0.55 的差异（4 步差异就造成 18.6 pp）。下一批必须用多样本（≥5 seeds/位姿）才能定这个参数。
8. **全局候选的盲区？** ①底部/低位：72 个候选中 z<0.35 m 仅 3 个（全是 direction_gap），而项目已知底部覆盖是瓶颈；
   ②`+x` 端上表面（patch `p_17/*`、`p_18/*`）：底盘目标落到安全环外/靠墙，反复 `base_tilt_exceeded` /
   `base_move_incomplete`；③UNKNOWN 空间不生成"新表面"候选（只从已知 patch/frontier/未观测方向派生），
   所以"全局"是**证据空间全局**、不是**可执行 SE(3) 空间全局**；④候选只取 3 个 standoff × 8 方位 × 4 个眼高，
   是粗采样。
9. **下阶段优先修什么？**
   1) **候选可执行性记忆**：把运动失败（区域/机位）反馈到 Provider，形成失败区域先验，避免"同一区域连续 4 次
      失败才终止"（A/D 的直接死因）；
   2) **运动栈对接**：修 0.75 m 之外的机位可执行性判定（当前靠删默认值规避），并把 `base_tilt/move_incomplete`
      区分为可重试与不可达；
   3) **指标口径**：把 est_coverage 分母修正 + StopGuard 接入预算路径（当前预算终止时 StopGuard 从未被调用），
      主指标改用 GT@1cm + Precision + 法向一致性；
   4) **初始位姿/spawn 合法性**：当前只有出厂位姿可跑，跨位姿统计不可得；
   5) **底部覆盖**：低眼高候选 + 底盘可行域先验，针对 z<0.35 的盲区。

## 8. 产物清单

- `runs/m3_2_batch2_1/ablation_runs.json`、`b21_{a,b,c,d}_share*/{batch2_loop.json,decisions/}`、`{a,b,c,d}_surface.npz`
- `runs/m3_2_batch2_1/evaluation/{ablation_eval.json,summary_table.md,precision_recall_f1.png,distance_stats.png,candidate_provenance.png}`
- `runs/m3_2_batch2_1_r2/*`（同结构，第二轮）、`runs/m3_2_batch2_1_r2/figures/{A,B,C,D}/candidates_round_00{1,2,3}.png`
- `runs/m3_2_batch2_1_r3/b21_r3_c_s55_y090_20261117_170505/`、`c_s55_y090_surface.npz`、`evaluation_yaw90/`
- 每轮每步的 `decisions/round_NNN.json`（含 ScanContext、候选池、Decision、MotionPlan、ExecutionResult）

## 9. 局限

1. 每组 n=1（消融）与 1 个位置（复现），不能做显著性检验；所有差异都按"单次观测"报告。
2. GT@2cm/@4cm 结构性饱和，区分度主要靠 GT@1cm、Precision、距离分位与法向一致性。
3. 法向为 PCA 估计（`estimated=True`，|cos| 无向夹角），不是真值法向。
4. 24 步不可用：第 13 步后进入上游底盘失败模式（Batch 2 已记录），本轮不重复。
5. 12 步只是初步证据，不声称泛化。
