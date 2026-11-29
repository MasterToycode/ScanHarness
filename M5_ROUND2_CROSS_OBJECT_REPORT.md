# M5 跨物体对照：12 格矩阵（3 物体 × 2 臂 × 2 模型）

> 目的：第一轮（`M5_ROUND1_CROSS_ARM_REPORT.md`）只有 aircraft，而 aircraft 是 H 臂的开发对象。这一轮把同一套装置搬到 H 臂**没调过**的物体上，并在每个物体上补齐两个模型，检验"harness 有用"到底成立在什么条件下。
> 协议：[docs/M5_EXPERIMENT_PROTOCOL.md](docs/M5_EXPERIMENT_PROTOCOL.md)。GT 只在离线评价里读；每格 **n = 1、p0 位姿**，是 pilot 数据，不是论文主表。
> 数据与复现：`docs/M5_DATA_INVENTORY.md`；主表 `runs/experiments/matrix_summary.csv`。

## 0. 结论

1. **没有"harness 更好"这回事；harness 的收益取决于"瓶颈是记账还是判断"**。把两臂都归到同一表示（2 cm 体素）后的终值：

   | 物体 | 尺寸 / GT 表面体素 | H / gpt-6 | H / DeepSeek | D / gpt-6 | D / DeepSeek |
   |---|---|---|---|---|---|
   | aircraft_s3 | 1.72 × 0.27 × 0.27 m / 3,319 | **0.9795** | **0.9751** | 0.6860 | 0.4314 |
   | chair | 0.46 × 0.51 × 0.56 m / 3,186 | **0.8958**† | 0.7454 | 0.7855 | 0.7722 |
   | mug | 0.37 × 0.26 × 0.30 m / 1,129 | 0.9130 | 0.9130 | 0.9022 | 0.9032 |

   † chair 的 H/gpt-6 在第 11 步被 validator 硬失败掐断，只花了 3 次调用（见 §0.4）；0.8958 是它 3 次调用时的真实覆盖，但不能当成"跑完的终值"。

2. **两个臂的"模型敏感处"正好落在不同的物体上**，这才是矩阵真正的信息量：

   | 物体 | H 的模型间差 | D 的模型间差 | 谁对模型敏感、为什么 |
   |---|---|---|---|
   | aircraft_s3 | **0.4 pp** | **25.5 pp** | D 敏感：整机装不进一帧，"退多远"是全局判断，gpt-6 每次都选 0.90 m，DeepSeek 从没超过 0.75 m |
   | chair | **15.0 pp** | 1.3 pp | H 敏感：单帧装得下，胜负取决于"在几十个近距候选里挑哪一个"，gpt-6 一次调用就把覆盖从 0.63 推到 0.87，DeepSeek 用了 16 次才到 0.74 |
   | mug | 0.0 pp | 1.1 pp | 都撞天花板，谁都没差别 |

   **一句话**：scaffold 能替代的是"记账"（哪些面还没看到、从哪个方向还能看到），替代不了"判断"（这一步该退多远、该挑哪个视角）。所以 H 在大物体上把模型差异抹平，在小物体上反而把模型差异放大——因为小物体上 H 的任务退化成了纯判断。

3. **小物体上有一个与模型、与臂都无关的天花板**。mug 四格全部落在 **0.902–0.913**，两个 H 格的 `@0 调用`那一行完全相同（0.8698 —— 同一套规则粗扫，顺带是一次免费的复现性检查）。按几何推断这 9% 来自物理不可见（底面贴基座、手柄内侧），**本轮没有做 GT 可见性逐面分类，所以这句是推断不是结论**。

4. **H 臂的决策契约会硬失败，而且没有兜底**（本轮新发现，见 §0.4）。chair 的 H/gpt-6 跑在第 11 步时，gpt-6 输出了一个不指向任何 region/patch 的 `global_goal`，validator 拒绝所有重试后整个 episode 以 `STOP_UNCERTAIN` 结束（3 次调用、576 s）。**同一物体、同一装置、D 臂不会因为模型输出不合规而中止**——它只有一个 `{move, stop}` 契约。这是 H 臂独有的脆性，也正是"模型能力"之外要付的工程代价。

5. **饱和之后系统还在烧预算**。末段增益（2 cm 体素/步）：

   | 单元 | 末段增益 | 末段净增 | 停止原因 |
   |---|---|---|---|
   | mug H / DeepSeek | `0,4,0,0,3,0,0,0,0,0,0,0` | **+7**（约 30 个决策） | `STOP_UNCERTAIN` |
   | chair H / DeepSeek | `36,0,0,0,0,3,0,0,5,2,0,0` | **+46**（约 30 个决策） | `STOP_UNCERTAIN` |
   | mug D / DeepSeek | `0,0,0,0,0,0,0`（最后 7 步） | **0** | `STOP_BUDGET` |
   | chair D / DeepSeek | `0,0,0,0,0,2,0` | **+2** | `STOP_BUDGET` |
   | aircraft D / gpt-6 | `9,6,1,2,3,6,4` | +31 | `STOP_BUDGET` |
   | aircraft D / DeepSeek | `0,0,2,0,0,0,23` | +25 | `STOP_BUDGET` |
   | aircraft H / gpt-6 | `…,495,31,42,305` | **+378**（最后 12 步） | `STOP_NO_FEASIBLE_VIEW` |
   | aircraft H / DeepSeek | `2,0,10,21,1,78,5,0,5,10,0,0` | +132（最后 12 步） | `STOP_NO_FEASIBLE_VIEW` |

   两件事同时成立：① 小物体 4 格 + 两个 aircraft D 格的后半段基本是净浪费（30 个决策换 0–46 个体素）；② **两个 aircraft H 格都不是饱和停的，是"没有可行候选了"停的**——gpt-6 最后 12 步还在涨 378 个体素。系统只有预算/失败/不确定三种停止，**没有"扫无可扫"（STOP_SATURATED）**：一件物体扫完了还在花预算，另一件物体还没扫完就因为没有候选被迫停下。两个方向都得修，理由完全不同。

6. **代价结构（两轴必须分开报）**：

   | 单元 | 调用 | prompt tokens | completion tokens | 每次调用 prompt |
   |---|---|---|---|---|
   | H / gpt-6（aircraft） | 9 | 326,824 | 9,135 | ≈36.3k（5 张派生图） |
   | H / DeepSeek（mug） | 44 | 未单独记录 | — | ≈33k |
   | D / gpt-6（mug） | 49 | 236,064 | 3,908 | ≈4.8k（1 张原图） |
   | D / DeepSeek（mug） | 43 | 37,181 | 71,291 | ≈0.86k |

   DeepSeek 的 D 臂 completion 比 prompt 还多（每步 1.2–1.7k 推理 token），gpt-6 的 H 臂 prompt 是同类 D 格的 7–40 倍。**"谁更省"取决于按哪一轴算，论文里必须两轴并列。**

7. **`recall@2 cm` 是唯一可跨臂比的主指标**。实测表示偏差（D 原始点 vs 同一点云体素化到 2 cm）：aircraft(D/gpt-6) **+3.76 pp**、aircraft(D/DeepSeek) **+2.29 pp**、chair(D/gpt-6) **+3.18 pp**、chair(D/DeepSeek) **+2.14 pp**、mug(D/gpt-6) **+1.01 pp**、mug(D/DeepSeek) **+0.75 pp**。`precision@2 cm` 在 D 上恒为 1.000（原始点贴表面），Chamfer 也偏向 D —— 都是表示差异，不是重建质量差异。

### 0.4 H 臂契约硬失败的细节（值得单独看）

```
STOP_UNCERTAIN after 11 decisions / 3 calls / 576 s
reason: policy produced no valid decision (validator rejected all attempts);
        last policy error: policy.decide attempt 0: global_goal must target at least one region or patch
```

- 模型（gpt-6）输出了语法合法、语义不满足契约的 goal（没指向任何 region/patch）。
- `DecisionValidator` 拒绝 → policy 用升温重试 → 仍然不合规 → episode 终止。
- 后果：一件只扫了 11 步、覆盖 0.8958 的椅子停在那里，**没有回落到规则规划器**。
- 这不是"模型不够强"，是**契约太硬 + 无降级路径**。修法有两种：契约层放宽（允许 goal 为空时退回 local greedy）或循环层兜底（连续 N 次 validator 拒绝后切规则策略并记录）。这一轮只记录，不改。

## 1. 单元与产物

| 物体 | 臂 | 模型 | 决策 / 调用 | 终止 | episode |
|---|---|---|---|---|---|
| aircraft_s3 | H | gpt-6-astra | 16 / 9 | `STOP_NO_FEASIBLE_VIEW` | `runs/m4_2/m5_H_gpt6_p0_free_20261127_212936` |
| aircraft_s3 | H | deepseek-flash | 44 / 38 | `STOP_BUDGET` | `runs/m4_2/m5_H_deepseek_aircraft_s3_p0_r2_20261128_025931` |
| aircraft_s3 | D | gpt-6-astra | 28 / 27 | `STOP_BUDGET` | `runs/m4_2/m5_D_gpt6_p0_free_20261127_220053` |
| aircraft_s3 | D | deepseek-flash | 38 / 37 | `STOP_BUDGET` | `runs/m4_2/m5_D_deepseek_aircraft_s3_p0_r2_20261128_033742` |
| chair | H | gpt-6-astra | 11 / 3 | `STOP_UNCERTAIN`（契约硬失败，§0.4） | `runs/m4_2/m5_H_gpt6_chair_p0_r2_20261128_151346` |
| chair | H | deepseek-flash | 61 / 51 | `STOP_UNCERTAIN`（饱和） | `runs/m4_2/m5_H_deepseek_chair_p0_r2_20261128_010627` |
| chair | D | gpt-6-astra | 41 / 40 | `STOP_BUDGET` | `runs/m4_2/m5_D_gpt6_chair_p0_r2_20261128_152306` |
| chair | D | deepseek-flash | 42 / 41 | `STOP_BUDGET` | `runs/m4_2/m5_D_deepseek_chair_p0_r2_20261128_020113` |
| mug | H | gpt-6-astra | 22 / 16 | `STOP_UNCERTAIN`（额度 429 截断） | `runs/m4_2/m5_H_gpt6_mug_p0_r2_20261127_230655` |
| mug | H | deepseek-flash | 50 / 44 | `STOP_UNCERTAIN`（饱和） | `runs/m4_2/m5_H_deepseek_mug_p0_r2_20261127_233400` |
| mug | D | gpt-6-astra | 50 / 49 | `STOP_BUDGET` | `runs/m4_2/m5_D_gpt6_mug_p0_r2_20261128_142203` |
| mug | D | deepseek-flash | 43 / 43 | `STOP_BUDGET` | `runs/m4_2/m5_D_deepseek_mug_p0_r2_20261128_001502` |

**必须写在图注里的口径**：
- chair 的 H/gpt-6 是截断轨迹（3 次调用），它的点只能读作"3 次调用时达到 0.8958"，不能读作"跑完的终值"；mug 的 H/gpt-6 同理（16 次调用，已到平台）。
- `m5_D_gpt6_p0_free`（aircraft 的 D/gpt-6）跑在 D 臂预注册指纹落地之前，`protocol_status=exploratory`；其余 D 格是 `main`。要升级只需用当前配置重跑一次。
- 曲线内部点用 60k 确定性抽样（对 D 偏低 ≤1.7 pp），**终值用全量点云另算**（`_scratch/final_recall_full.py`），所以终值可能高于曲线末点。
- `precision` / Chamfer 只有抽样版本，不能跨臂比。

**还缺的格**：
- chair 的 H/gpt-6 需要**修好契约兜底后重跑**（现在是残缺格，不是数据点）；
- 所有物体的 `p1`/`p2` 初始位姿（协议要求每格 3 个位姿才能报标准差）；
- mug 的 H/gpt-6 建议在额度充足时重跑到自然终止（现在 16 次调用截断）。

## 2. 成本-覆盖曲线（每格都是离线切片，没有为画图多跑一步）

![aircraft 两臂两模型](runs/experiments/round2/fig_aircraft_cross_arm.png)

![chair 两臂两模型](runs/experiments/round2/fig_chair_cross_arm.png)

![mug 两臂两模型](runs/experiments/round2/fig_mug_cross_arm.png)

chair 上那张图最能说明第 2 条结论：深蓝（H/gpt-6）第 1 次调用就从 0.627 跳到 0.871、第 3 次到 0.896 然后断掉；浅蓝（H/DeepSeek）爬了 51 次才到 0.745；橙红两条（D）稳稳压在 0.79。

数值（"best at or below N calls"）：

| 单元 | @0 | @3 | @8 | @16 | @32 | 终值（全量点云） |
|---|---|---|---|---|---|---|
| aircraft H / gpt-6 | 0.6062 | — | 0.9795 | 0.9795 | — | 0.9795 |
| aircraft H / DeepSeek | 0.6062 | — | 0.9361 | 0.9650 | 0.9750 | 0.9751 |
| aircraft D / gpt-6 | — | — | 0.5992 | 0.7043 | 0.7236 | 0.7236（体素化 0.6860） |
| aircraft D / DeepSeek | — | — | 0.4434 | 0.4444 | 0.4444 | 0.4542（体素化 0.4314） |
| chair H / gpt-6 † | 0.6271 | **0.8958** | — | — | — | 0.8958（截断） |
| chair H / DeepSeek | 0.6271 | 0.6805 | 0.7130 | 0.7362 | 0.7385 | 0.7454 |
| chair D / gpt-6 | — | 0.7810 | 0.7916 | 0.7976 | 0.7984 | 0.8173（体素化 0.7855） |
| chair D / DeepSeek | — | 0.6950 | 0.7462 | 0.7827 | 0.7831 | 0.7936（体素化 0.7722） |
| mug H / gpt-6 † | 0.8698 | — | 0.9130 | 0.9130 | — | 0.9130（截断） |
| mug H / DeepSeek | 0.8698 | — | 0.9083 | 0.9106 | 0.9130 | 0.9130 |
| mug D / gpt-6 | — | — | 0.9051 | 0.9104 | 0.9104 | 0.9124（体素化 0.9022） |
| mug D / DeepSeek | — | — | 0.9093 | 0.9093 | 0.9093 | 0.9107（体素化 0.9032） |

## 3. 机制

- **aircraft（1.72 m，永远装不进一帧）**：胜负由"记住哪儿还没拍、从哪个方向还能拍"决定。H 用体素覆盖 + 候选池做这件事，9–38 次调用到 0.975–0.980，且换模型几乎不掉。D 缺少这套记账，只能靠"退到最远"这一个策略性判断撑场面——gpt-6 会做（每次都 0.90 m），DeepSeek 不做（0.45–0.75 m），于是同样的 38 次调用只到 0.43–0.72。
- **chair（0.56 m，一帧装得下）**：记账不再是瓶颈，判断才是。H 的候选池把几十个近距候选摊开，选对一次就涨一大截——gpt-6 第一次调用即 0.871，DeepSeek 需要 16 次才 0.74（且 H/DeepSeek 是本物体四格里最差的一格）。D 每步默认退到 0.90 m，单帧就装下整把椅子，于是两个模型都稳定在 0.77–0.79。
- **mug（0.37 m，且存在物理不可见面）**：谁都能撞到 0.90–0.91，差异全部落在噪声里。
- **推论（本轮最想留给后续实验的假设）**：把"记账型任务"和"判断型任务"分开测量，比笼统比较"有/无 harness"更能预测在什么物体上该用哪种架构。下一轮可以刻意构造一个"装得下但表面复杂"的物体（薄壁件／多孔件）来检验这个划分。

## 4. 本轮工程改动（全部有测试，`Ran 1742 tests … OK`）

| 改动 | 位置 | 为什么 |
|---|---|---|
| 台账回填 | `scripts/backfill_registry_pair_ids.py` | H 臂两条早期行缺 `object_id/init_pose_id/condition/pair_id`，跨臂查询会漏；只补空值、冲突不覆盖 |
| D 臂预注册 | `agent_harness/direct_vlm.py::config_sha256` | 模型/图像策略/standoff/预算/提示词任一变化都改指纹 → 该 run 降回 `exploratory` |
| 任务句按对象生成 | `scripts/run_m4_2_live_scan.py::_TARGET_PHRASES` | 原来把 "scan the S3 aircraft fuselage" 写死进提示词，跑 mug/chair 会误导模型 |
| 初始位姿可覆盖 | 两个 runner 的 `--spawn-x/--spawn-y/--spawn-yaw-deg` | 协议要求每格 3 个位姿 |
| 矩阵驱动器 | `scripts/run_round2_queue.py` | 一条命令跑完整矩阵、单 Isaac 实例串行、已完成单元自动跳过 |
| 完成判据修正 | 同上 `MIN_DECISIONS_FOR_DONE=8` + `tests/test_m5_round2_queue.py` | 原规则把"有 termination 且 `max_steps==0`"当完成，额度掐死的 run（1 步 0 调用）会被静默跳过 |
| 终止原因披露 | `agent_harness/scan_loop_v2.py:3404-3416` | 429 被写成 "validator rejected"，审计看不出真因；现在附最后一条 policy error（§0.4 就是靠它定位的） |
| 主表生成器 | `scripts/make_matrix_table.py` | 三个来源（逐 episode CSV / registry / 全量终值）合成一张表；同一 episode 的多个 CSV 不混用（抽样 vs 全量差 1.7 pp） |
| 曲线出图 | `scripts/plot_budget_curves.py` | 同一调用数下多点折叠成"该预算内的最好覆盖"，避免 0 调用处画出假跳变 |
| 全量终值 | `_scratch/final_recall_full.py` | D 的 160 万点云只算 recall（GT→cloud），避免点到三角形距离把评分拖到几分钟 |

## 5. 下一步（按性价比）

1. **修 H 臂契约兜底**（§0.4）：连续 N 次 validator 拒绝后回落到规则策略并记事件，而不是终止 episode。这是唯一一个"会让整格数据作废"的缺陷，优先级最高。
2. **实现 STOP_SATURATED**：本轮 6 格后半段净浪费，属"省时间不改结论"的改动。
3. **重跑 chair H/gpt-6**（修好兜底后），把残缺格补成完整格。
4. **p1/p2 位姿**：协议要求的复现单元，`--init-pose-id p1 --spawn-x/-yaw-deg` 已支持。
5. **H 的 standoff 分布作为实验因子**：chair 上 H/DeepSeek 输给 D 的机制指向"近距候选过多"，把 H 的 standoff 扩到 0.9 m 做一组消融可直接验证。

## 6. 复现

```powershell
$env:OMNI_KIT_ACCEPT_EULA='YES'
D:\tools\magpie\magpie.exe serve          # gpt-6 走 ChatGPT 订阅：http://127.0.0.1:3425/v1
# 矩阵（单实例串行；已完成的格自动跳过；smoke 与残格不算完成）
& D:\isaac\sim62\Scripts\python.exe scripts\run_round2_queue.py --objects aircraft_s3 mug chair --arms H D --models gpt6 deepseek --poses p0
# 主表（论文用这张）
& D:\isaac\sim62\Scripts\python.exe scripts\make_matrix_table.py --markdown-out runs\experiments\matrix_summary.md
# 全量终值（D 臂）
& D:\isaac\sim62\Scripts\python.exe _scratch\final_recall_full.py "runs/m4_2/m5_D_*"
# 表示偏差 / 逐帧增益 / D 臂行为
& D:\isaac\sim62\Scripts\python.exe _scratch\voxelize_compare.py --episode runs\m4_2\<D_episode> --object-id chair
& D:\isaac\sim62\Scripts\python.exe _scratch\gain_tails.py
& D:\isaac\sim62\Scripts\python.exe _scratch\d_arm_behaviour.py runs\m4_2\<D_episode>
```
