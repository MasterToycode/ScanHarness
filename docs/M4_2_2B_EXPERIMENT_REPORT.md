# M4-2.2B — 实验报告（B0–B4 shadow）

- 运行：`runs/m4_2_2b/quality/run6/`（`report.json` + `figures/`）
- 数据：`agent_memory/episodes/` 中 6 个真实 Isaac episode、共 34 帧、204 个有 GT 对应 patch、144 个候选
- 性质：**离线回放实验**（不是在线闭环），GT 仅在脚本评价段读取
- 种子：单次；下文统计结论按探索性证据看待，不作显著性声明

## 1. 变体定义（全部 shadow，不改实际选点）

| 变体 | 启用内容 | 目的 |
|---|---|---|
| B0 | 无质量层（今天的默认） | 基线 |
| B1 | sensor + geometric | 单帧质量能否区分好坏帧/patch |
| B2 | + cross-view | 多视角一致性是否提供新信息 |
| B3 | + reliability memory | 累积状态是否逼近真实几何误差 |
| B4 | + predicted quality | 候选预测能否替代"事后才知道"的收益 |

B0–B4 用**同一批帧、同一 pose、同一地图分辨率（0.02 m）**重放，只加/减质量层。

## 2. 结果

### 2.1 质量层覆盖率（204 patch）

| 指标 | 可用数 | 与离线 GT patch 误差的 Spearman |
|---|---|---|
| reliability `score` | 204/204 | **−0.181** |
| `cross_view_p90_m` | 204/204 | **+0.098** |
| 逐 patch `valid_depth_ratio` | **0/204** | 不适用（见 §3） |
| B4 预测可见已知表面 vs GT 可见比例 | 144/144 | **+0.832** |

方向解释：score 越高应误差越低（负相关是对的，但只有 0.18）；cross-view p90 越高应误差越高
（0.098 也是对的，但极弱）。**两者都不足以支撑"用质量分数驱动选点或自适应分辨率"**。

### 2.2 可靠性状态 vs 实际误差（关键否定结果）

| 状态 | patch 数 | GT 误差中位 | p90 |
|---|---|---|---|
| SUPPORTED | 119 | **7.97 mm** | 14.15 mm |
| PROVISIONAL | 53 | **6.57 mm** | 11.18 mm |
| INCONSISTENT | 32 | **8.11 mm** | 10.39 mm |

三种状态的 GT 误差几乎不可区分，INCONSISTENT 甚至与 SUPPORTED 持平。原因是 2 cm 体素量化本身
带来 ~5–8 mm 的地板误差，而 cross-view 残差主要在测"体素化差异"，不是"真实表面偏差"。
**结论：reliability memory 作为"误差预测器"未被验证通过。**

### 2.3 阈值标定

初版 `inconsistent_residual_p90_m=0.03 m` / `35°` 把 49/89 patch 判 INCONSISTENT，而这些 patch 的
GT 误差并不更差 → 阈值落在噪声地板以下。B 实验后改为 `0.06 m` / `45°`（仍是工程先验）。改后
204 patch 分布：SUPPORTED 119 / PROVISIONAL 53 / INCONSISTENT 32 / UNKNOWN 0 / STALE 0。

### 2.4 B4 候选预测

144 个合成候选（从重建 patch 派生，覆盖 0.35–0.90 m standoff、8 方位、4 眼高）：
`predicted_visible_known_surface_m2` 与离线 GT z-buffer 可见比例 **Spearman = 0.832**，
144/144 全部可用。高值端在 1.3 m² 饱和（无遮挡上界的必然结果），低值端更可靠。

这说明：**"这个候选能看见多少已知表面"是可预测的**；而"看见的表面质量多好"目前不可预测
（见 §2.2）。

### 2.5 图

| 文件 | 内容 | 读到的事实 |
|---|---|---|
| `figures/b4_prediction.png` | 预测面积 vs GT 可见比例 | 强正相关、高值端饱和 |
| `figures/score_vs_gt_error.png` | reliability score vs GT 误差，按状态着色 | 散乱；INCONSISTENT 点分布在高误差区也分布在中低误差区 |
| `figures/reliability_states.png` | 状态计数 | SUPPORTED 为主，UNKNOWN 0（34 帧已覆盖全部 patch） |
| `figures/quality_cost.png` | 每帧质量耗时 | 52.9–144.9 ms，随 patch 数增长 |

## 3. 为什么逐 patch `valid_depth_ratio` 恒不可用

无效像素（空 mask / near / far / NaN）没有 3D 坐标，无法诚实归到某个 patch；把它按"最近 patch"
硬分是伪造。因此逐 patch 该字段一律 `None` 并入 `unavailable`，帧级比率（sensor report）已足够。
这不是 bug，是有意的缺席。

## 4. 结论与下一步

**已验证可用**
1. sensor 质量：分项计数把"空 mask / near / far / NaN / 全无效"分开，能解释无效帧的原因；
2. geometric 质量：密度/入射角/平面残差在合成与真实帧上单调、可解释；
3. predicted quality（可见已知表面）：ρ=0.83，可作为候选**可见性**信号。

**未被验证**
4. reliability score 与状态**不能**预测 GT 几何误差（|ρ|=0.18，状态间不可分）；
5. cross-view 残差与 GT 误差几乎无关（ρ=0.10）——它测的是体素化一致性，不是精度；
6. 因此本阶段**不做**质量感知排序、**不做** reliability 驱动的自适应分辨率（M4-2.2C 只按几何
   复杂度/边界分配 fine 区域，不引用 reliability score）。

**下一步建议（按优先级）**
1. 先修"记录与测量"：把逐帧质量写进 Session（当前只存在内存），否则无法在在线轨迹上复算；
2. 用**真值误差标定**阈值（离线 GT 分位），而不是继续拍工程阈值；
3. 若要预测"质量"而非"可见性"，需要跨视角的真实冗余信号（多帧同 patch 的残差分布、法向变化），
   而不是体素级 p2p；
4. 在 M4-2.2C 之后，把 predicted 可见性与 multires 的 fine 分配联合评估。

## 5. 局限

- n=6 episodes / 34 帧 / 单次种子，非统计结论；
- 204 patch 中 UNKNOWN 0、STALE 0，状态机两端未被覆盖；
- GT patch 误差本身含 2 cm 体素量化偏差（这也是"地板"的来源）；
- B4 是合成候选，不是真实候选池；真实候选的可行性/遮挡与合成不同。
