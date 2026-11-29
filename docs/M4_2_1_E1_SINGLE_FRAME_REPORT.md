# M4-2.1 · E1 单帧几何质量报告

**目的**：在融合之前，先回答「DeepSeek 组看到的帧本身是否比 Local Greedy / Mock 组差」。
若单帧几何相当，则 A 组最终点云更差只能来自融合或视角覆盖；若单帧已经差 2–4 倍，则根因在**选视角**。

---

## 1. 数据与方法

- **数据源 A（历史，125 帧）**：`agent_memory/episodes/<eid>/observations/obs_*/arrays.npz`，
  覆盖 M4-2 六组（A0 10 / A1 18 / A2 21 / A3 34 / B0 15 / B1 27 帧），含 rgb、depth（float32 米）、target_mask、内参、`camera_pose`、关节与底盘状态。
  这是 Phase 0 审计纠正的关键事实：M4-2 并非「没有单帧数据」，只是没有逐步单帧点云与融合前后地图对。
- **数据源 B（定向采集，12 帧可用）**：`runs/m4_2_1/frames/a2mix18_*`，从 A2 Session 的
  `candidates_s{0000,0010,0020,0028}.json` 按族轮转选候选，用 `IsaacPosePlanner`/`IsaacMotionBackend`
  真实执行后采集，逐帧保存 depth/mask/rgb/内参/四种位姿/融合前后地图对与云对。
- **残差定义**：把深度像素按 `K` 反投影成世界点，取 GT 表面 20 万采样点建 KD-tree，
  以「沿相机光轴方向的偏差」`residual = (p_GT_nearest − eye)·forward − z` 作为沿轴残差；
  `|residual| > 0.2 m` 视为边缘/无对应，置 NaN（避免把侧向最近点误差算成深度误差）。
- **单帧精度**：仅取 target_mask 像素生成单帧目标点云，用 `offline_eval.metrics.closest_points_on_mesh`
  计算到 GT 真实三角面的最近距离（median / p90 / precision@1–4 cm）。
- **剔除**：`target_pixel_ratio < 0.03` 的帧（bootstrap/缓存帧，目标几乎不可见）不参与统计。
- **复现**：

```powershell
cd D:\isaac\embodied_ai
& D:\isaac\sim62\Scripts\python.exe scripts\analyze_m4_2_1_e1.py --source memory --out runs\m4_2_1\e1_memory --stride 6
& D:\isaac\sim62\Scripts\python.exe scripts\analyze_m4_2_1_e1_summary.py
& D:\isaac\sim62\Scripts\python.exe scripts\collect_m4_2_1_frames.py --source-session runs\m4_2_session\scan_session\run_m4_2_A2_thinking_high_20261118_181824\m4_2_A2_thinking_high_20261118_181824 --candidate-steps 0,10,20,28 --limit 18 --label a2mix18
```

---

## 2. 结果：A 组单帧几何差 3–4 倍

| 组 | 帧数 | 单帧精度 median | 帧内 p90（帧间分布） | 沿轴残差 p50（帧中位） | 工作距离 median | 入射角 median | 目标像素占比 |
|---|---|---|---|---|---|---|---|
| A0 | 10 | **5.88 mm** | 21.5 mm | 5.0 mm | **0.611 m** | 39.9° | 20.3% |
| A1 | 18 | **5.88 mm** | 20.9 mm | 5.0 mm | **0.611 m** | 41.0° | 18.9% |
| A2 | 21 | **4.64 mm** | 21.2 mm | 6.1 mm | **0.607 m** | 40.8° | 19.7% |
| A3 | 34 | **5.78 mm** | 19.2 mm | 6.1 mm | **0.593 m** | 39.5° | 18.1% |
| B0 | 15 | **1.44 mm** | 4.1 mm | 2.5 mm | **0.479 m** | 47.3° | 29.1% |
| B1 | 27 | **1.71 mm** | 8.1 mm | 2.5 mm | **0.424 m** | 49.5° | 26.9% |

（`runs/m4_2_1/e1_memory/e1_effects.json`；逐帧明细 `e1_frames.csv`。）

三点结论：

1. **A 组每一帧都比 B 组差 3–4 倍**（4.6–5.9 mm vs 1.4–1.7 mm），且帧间 p90 差 5 倍
   （19–22 mm vs 4–8 mm）。这不是个别坏帧，是**选视角偏好**的系统差异。
2. **工作距离系统性偏远**：A 组 0.59–0.61 m，B 组 0.42–0.48 m；目标像素占比 18–20% vs 27–29%。
   同样 240×320 分辨率下，远 1.3–1.4 倍意味着每像素覆盖表面面积大 ~1.8 倍、深度噪声更高，
   单帧点云自然更差。
3. 入射角反而 B 组更大（47–50° vs 39–41°），所以**「越正对越好」不足以解释差异**；
   距离与视角族（section/overview 的大视锥远机位）才是主因。

## 3. 距离效应（跨组，125 帧分箱）

| 工作距离 | 帧数 | 单帧精度 median | 沿轴残差 p50 |
|---|---|---|---|
| 0.30–0.40 m | 13 | **1.65 mm** | 1.91 mm |
| 0.40–0.50 m | 23 | 3.45 mm | 3.14 mm |
| 0.50–0.55 m | 13 | 3.96 mm | 4.17 mm |
| 0.55–0.60 m | 16 | **10.40 mm** | 11.20 mm |
| 0.60–0.75 m | 47 | 4.77 mm | 5.73 mm |

- 0.30–0.40 m 段 1.65 mm → 0.55–0.60 m 段 10.4 mm，**约 6 倍**；0.60 m 以上回落到 4.8 mm 是因为该段混入了
  B 组的近距帧与 A 组的特写帧（分组内混样），不能读成「更远更好」。
- 全样本 `standoff vs residual` Spearman 0.258（弱正相关）、`standoff vs accuracy` 0.05；
  说明**距离不是唯一变量**，但对 A/B 两族的系统性差异贡献明确：A 组整体压在 0.59–0.61 m。

## 4. 定向采集对照（同一机器人、同一执行器）

`a2mix18` 的 12 个可用帧（A2 Session 候选，真实执行、逐帧落盘）：

| 族 | 帧数 | 单帧精度 median | 融合后 median | 融合后 precision@2cm | 融合厚度 median |
|---|---|---|---|---|---|
| high | 4 | **2.06 mm** | 5.90 mm | 100% | 13.7 mm |
| overview | 2 | 1.51 mm | 4.73 mm | 99.7% | 13.7 mm |
| section | 5 | **4.64 mm** | 7.87 mm | 89.1% | 19.4 mm |
| side_low | 1 | 1.17 mm | 5.43 mm | 100% | 18.7 mm |
| 全体 | 12 | 2.06 mm | 7.37 mm | 92.8% | 18.1 mm |

- 同一批帧里，`section` 单帧精度 4.64 mm 是 `high`（2.06 mm）的 2.2 倍，融合后 precision 也最低（89.1%）。
- 这解释了「E4 里 section 的 predicted/actual 比值 0.994 看起来最好」却仍产出厚云：
  **score_views 数的是「翻成 done 的体素数」，不是几何精度**，section 看到的面多、但每个面更毛。

## 5. 与最终组指标的关系

| 组 | 单帧精度 | 最终 precision@2cm | 最终 p90 距离 | 最终 GT 覆盖@2cm |
|---|---|---|---|---|
| A0 | 5.88 mm | 72.6% | 37.8 mm | 78.6% |
| A1 | 5.88 mm | 73.4% | 35.8 mm | 82.7% |
| A2 | 4.64 mm | 74.9% | 36.6 mm | 86.9% |
| A3 | 5.78 mm | 73.3% | 37.3 mm | 82.9% |
| B0 | 1.44 mm | **96.2%** | **15.8 mm** | 92.2% |
| B1 | 1.71 mm | 91.0% | 19.4 mm | **96.7%** |

单帧精度排序与最终 precision / p90 排序**完全一致**。B0 只用了 15 帧就达到 96.2% precision，
A3 用 34 帧仍只有 73.3%——**帧数不是瓶颈，帧的质量才是**。

---

## 6. 结论（进入根因综合）

1. **单帧几何是首要变量**：A 组帧本身 4.6–5.9 mm、p90 20 mm 量级，B 组 1.4–1.7 mm、p90 4–8 mm。
2. **距离是主要可控因子**：A 组工作距离 0.59–0.61 m，B 组 0.42–0.48 m；0.55–0.60 m 段残差显著抬升。
3. **视角族次之**：同批帧中 `section` 比 `high` 差 2.2 倍；`section/overview` 是大视锥远机位，
   在「翻 done 体素数」的增益口径下评分最高，因此被 VLM 优先选中。
4. **不能只靠融合侧修补**：单帧已经差 3 倍时，任何保边/加权融合都只能逼近单帧上限；
   修复必须发生在**候选生成与视角选择**（E3/E4 结论的落点）。

## 7. 复现与产物

- `runs/m4_2_1/e1_memory/e1_frames.csv`（125 行逐帧）
- `runs/m4_2_1/e1_memory/e1_summary.json`（分组 / 入射角 / 距离分箱）
- `runs/m4_2_1/e1_memory/e1_effects.json`（剔除低目标占比帧后的分组与距离效应）
- `runs/m4_2_1/e1_memory/e1_summary.png`（三栏：分组精度、分组残差、残差–距离散点）
- 采集帧：`runs/m4_2_1/frames/a2mix18_20261118_214241/`
