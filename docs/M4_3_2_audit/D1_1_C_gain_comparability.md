# D1.1-C 审计：predicted gain 与 actual new surface 的统计范围差异，及 candidate-region-scoped 可比较口径

- 审计对象：M4-3.2 D1 阶段的增益预测/实测口径（`agent_harness/candidates.py`、`m2b/nbv/scoring.py`、`m2b/nbv/target_nbv.py`、`m2b/mapping/voxel_map.py`、`agent_harness/scan_loop_v2.py`、`agent_harness/viewpoint_manager.py`）。
- 证据数据：`runs/m3_2_2/d1_smokeB2_on_20261122_213442/`（3 步真实 Isaac 闭环，map v1→v4）及其 session 目录 `runs/m3_2_2/scan_session/run_d1_smokeB2_on_20261122_213442/d1_smokeB2_on_20261122_213442/`、`agent_memory/episodes/d1_smokeB2_on_20261122_213442/`。
- 审计边界：只读、不跑 Isaac、不改代码；本文件是唯一写入产物。文中所有数字均为对上述现有 run 的离线复算，复算方法见 §11。
- 复算保真度：`score_target_views` 在 3 步上分别复现 **399 / 250 / 166**（与 `candidates.json.expected_information_gain.surface_voxels` 完全一致）；把记录帧融进 `map_before` 复现 `map_after` 的 `n_surface/n_done` **逐值相同**。因此本文数字不是估计值。

---

## 0. 结论先行

1. **两侧不是同一个量。** `predicted_surface_gain` 数的是"**已发现**的 frontier 体素在一帧后能否被补满方向变成 `done`"；`new_surface_voxels` 数的是"**全图任何非 SURFACE 体素变成 SURFACE**"。前者是**补全**事件、后者是**发现**事件，二者在集合上互斥（一个体素不能既在决策时已是 frontier、又是本帧新发现的表面）。
2. **空间范围不同。** 预测侧 = 全图 frontier ∩ 候选视锥/深度窗/入射角/遮挡（`m2b/nbv/scoring.py:102-185`），**没有 region 过滤**；实测侧 = 全图（一帧融合的全部写入），**也没有 region 过滤**。两侧都持有"全图"的帽子，但可被计入的体素集合几乎不相交。
3. **时间窗口错位一步（本次实测发现，此前未记录）。** 记录里 `StepRecordV2.observation_id` 指的是**决策前那帧**（`scan_loop_v2.py:606-624` 在 `_rec_begin` 里按 snapshot 基准帧铸 id），而 `new_surface_voxels` 量的是**执行后那一帧**的融合结果（`scan_loop_v2.py:2639-2651`）。也就是说 `steps/step_N/sensor/observation.npz` 与 `steps/step_N/reconstruction/map_after.npz` **不属于同一帧窗口**；actual 的源帧被记在下一步的 sensor 块里（最后一步则只在 `agent_memory` 里）。证据见 §5。
4. **D1 的 +129 / +171 / −461 只能当历史诊断，不能进 policy。** 换成同事件类的实测（frontier→done）后，同一批步的误差是 **+39 / +14 / −12**（相对误差 9.8% / 5.6% / 7.2%）；分区（region）相关性 Spearman 0.949 / 0.926 / 0.972。原来那三个数里 −461 的符号翻转完全由"发现量"主导，不含任何预测质量信息。
5. **region 过滤不是解法。** 选中候选的 `target_region_ids` 只覆盖其预测集合的 **9.0% / 6.8% / 5.4%**；整池 62 个可算候选的覆盖率**中位数 0.0%**（p90 13.2%，最大 29.0%）。把预测裁剪到候选 region 会丢掉 91–100% 的信号。正确做法是：**同事件类 + 同观测窗口**，region 只做**归属分解**（分区向量），不做过滤。

---

## 1. 现状口径逐项对照

| 维度 | `predicted_surface_gain`（预测） | `new_surface_voxels`（实测） |
|---|---|---|
| 生成点 | `agent_harness/candidates.py:590` 调 `score_target_views`；经 `viewpoint_manager.py:417` 转成 `ViewCandidate.predicted_surface_gain` | `agent_harness/scan_loop_v2.py:2649` `max(0, surface_after - surface_before)` |
| 计数对象 | frontier 体素 = `state==SURFACE & done==0`（`m2b/mapping/voxel_map.py:204-205`） | 任意 `was_surface==False → SURFACE` 的体素（`voxel_map.py:274-280`） |
| 事件语义 | "方向补满 `min_dirs=2` 且互相 `> 35°` → `done`"（`voxel_map.py:181-202`、`scoring.py:131-141`） | "本帧深度射线首次落进该体素 → SURFACE"；**含 `FREE→SURFACE` 纠错**（不是新发现） |
| 空间范围 | 全图 frontier，再经 ①视锥 ②光轴深度 0.05–20 m ③方向补全 ④入射角 ≤75° ⑤地图遮挡；**无 region 过滤** | 全图（单帧写入的自然结果是"本帧视锥内"，但没有显式视锥/遮挡/方向判据） |
| 体素尺度 | `res_m=0.02`（loop `map_summary`）、`dims=[200,150,90]`、`lo=[-2,-1.5,-0.4]` | 同 |
| surface 定义 | `state==SURFACE` | 同 |
| 观测窗口 | 候选 `map_version`（本次 1/2/3，决策时融合前地图） | 融合 `map_version_before → after`（本次 1→2、2→3、3→4，执行后下一帧） |
| 遮挡处理 | `target_nbv.py:64-96` `env_occluders` 把 env SURFACE 临时写进 target 再恢复；本次 env v0 已含 5419 个 SURFACE 体素，**从第 0 步起就参与遮挡** | 无（融合本身不查遮挡） |
| 上限/抽样 | `max_cells=4096`（`candidates.py` `max_score_cells`）；`scoring.py:154-159` 超限时确定性抽样后**返回子集原始计数**。本次进入评分的 frontier 只有 748/662/509，**未触发** | 无 |
| 失败语义 | 候选不可行仍留着预测值（`feasible` 与 `predicted_*` 分开） | `gain_available=False` 时两侧一起置 `None`（`scan_loop_v2.py:2958-2972`） |
| 可加性 | 与实测**不可相减**（`scan_loop_v2.py:54` 的定义串只声明了"减"，没声明两侧同量） | — |

> 注：frontier 规模有两种口径。未折叠 env 遮挡时是 **760 / 670 / 513**（v1/v2/v3 的 `state==SURFACE & done==0`）；进入 `score_views` 后 env SURFACE 被临时改成 `done=1`（`target_nbv.py:90-92`），与 env 表面重合的 12/8/4 个体素被剔除，故实际评分集合是 **748 / 662 / 509**。本文引用预测侧数字时用后者。

### 1.1 预测侧的五道条件（`m2b/nbv/scoring.py`）

| # | 条件 | 代码 |
|---|---|---|
| ① 视锥 | `z>near`、`0<=u<320`、`0<=v<240`，内参由**垂直** FOV 58.7° 构造、`fx=fy`、`cx=(w-1)/2` | `scoring.py:33-38`、`113-126` |
| ② 深度窗 | `min_depth_m=0.05 … max_depth_m=20.0` | `scoring.py:118-126` |
| ③ 方向补全 | `dirs|bit` 后 `_done_from_masks` 为真且当前 `done==0` | `scoring.py:131-141` |
| ④ 入射角 | 地图 PCA 法向与 voxel→eye 的 `cos >= cos(75°)` | `scoring.py:146-152` |
| ⑤ 遮挡 | 沿射线步长 `res`、起点 `0.5*res`、步数 `clip(floor((d-1.5res)/res),0,200)`，命中任何 SURFACE 即剔除 | `scoring.py:161-183` |

**语义边界（关键）**：`score_views` 的文档（`scoring.py:60-78`）与证据层文档（`agent_harness/evidence/exploration.py:26`）都写明它数的是"**当前 frontier 中会被补齐的数量**"，**不预测 UNKNOWN→SURFACE 的新发现**。所以"预测 399 / 实测新增 270"从一开始就不是同量纲比较。

### 1.2 total gain 的合成（与误差无关但常被混读）

`candidates.py:663-667`：

```python
free_used = min(free_gain, cfg.free_gain_cap_ratio * surface_gain + cfg.free_gain_cap_floor)  # 2.0*S + 100
total_gain = surface_gain + cfg.free_unknown_weight * free_used                            # 0.05
```

本次三步的 `metadata` 复现该式：399 + 0.05×898 = 443.9；250 + 0.05×377 = 268.85；166 + 0.05×432 = 187.6。
注意**存在第二套权重**：证据旁路 `evidence/exploration.py:99` 用 `FREE_UNKNOWN_GAIN_WEIGHT = 0.5`（`exploration.py:961` 合成）。当前 policy 用的是 candidates 的 0.05，两者若混用会产生 10× 的 free 项差异——D1.1-C 不裁定权重，但任何按 region 重算的口径必须写明用的哪一套。

---

## 2. 实测侧的真实产生链

```text
executor 返回 raw_result
  → scan_loop_v2.py:2641  self.simulator.update(observation, raw)      # observation = 执行后那一帧
  → m2b/platform/isaac_sim.py:656-660  update() → _fuse_pending()
  → isaac_sim.py:860-936  quality gate 先于地图事务；894-899 target_env.update(depth, labels, actual_pose, K)
  → m2b/mapping/target_env.py:205-237  按语义标签切 target/env；target.update(...)
  → m2b/mapping/voxel_map.py:213-335   state/dirs/done/free 写入；274-280 计 n_surface_new
  → scan_loop_v2.py:2636/2647  读 harness.belief.target_map.n_surface（融合前后）
  → scan_loop_v2.py:2649       record.new_surface_voxels = max(0, after - before)
  → scan_loop_v2.py:2667-2675  _record_actual_gain(..., new_surface=record.new_surface_voxels)
  → scan_loop_v2.py:2930-2976  写 history: gain_available / actual_new_surface_voxels / prediction_error
```

三个必须知道的事实：

1. **`n_surface` 的差不是"新发现数"。** `voxel_map.py:276-280` 用 `was_surface = state == SURFACE`，所以 `FREE→SURFACE` 也计入。本次 step0 的 270 = **188 个 `UNKNOWN→SURFACE`** + **82 个 `FREE→SURFACE`**（早前被判为自由空间、本帧被表面打脸）。后者是**纠错**，不是新表面。
2. **`new_surface` 的源帧不是记录的那一帧。** 见 §5。
3. **实测没有"视锥/遮挡/方向"判据。** 它只是"本帧写入了多少新表面体素"。同一帧里，被遮挡的、超出 75° 入射的、方向没补满的体素都会算进 actual，而预测侧不会算——这是**假阴性方向**；反过来 `FREE→SURFACE` 与"已经 SURFACE 但 done 从 0→1"的事件在两侧归属不同，是**双向噪声**。

---

## 3. 三步逐候选核对（同一 run，离线复算）

数据：`steps/step_000N/reconstruction/{map_before,map_after}.npz`（`state/dirs/done/lo_m/res_m/dims`）、`decisions/attempt_00/candidates.json`、`motion/execution.json`、`sensor/observation.npz`、`environments/<episode>/environment/env_v00{0,1,2}.npz`（env v1 由 v0+`env_d000001.npz` 的 idx/val 重建）。

| step | 选中候选 | `target_patch_ids` | `target_region_ids` | 预测 `surface` | 记录 actual `new_surface` | 记录误差 | **同事件类 actual（frontier→done）** | **新误差** | 预测集合∩实际补齐 | new = UNKNOWN→S + FREE→S |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `gc_pool_m2b1_section_x+0.00_s-1` | `p_13_10_6` | `fus_x4_yn_zp` | 399 | 270 | **+129** | 360 | **+39** | 303 | 270 = 188 + 82 |
| 1 | `gc_pool_m2b1_section_x-0.55_s-1` | `p_10_10_6` | `fus_x1_yn_zp` | 250 | 79 | **+171** | 236 | **+14** | 199 | 79 = 71 + 8 |
| 2 | `gc_dir_p_13_9_6_00_060_+0.00` | `p_13_9_6`,`p_16_9_6`,`p_14_9_6`,`p_12_9_6` | `fus_x4_yn` | 166 | 627 | **−461** | 178 | **−12** | 116 | 627 = 582 + 45 |

- 预测总量三步**逐值复现**（399 / 250 / 166），复算的输入是"融合前地图 + 该候选位姿 + fov 58.7 + 320×240 + `max_cells=4096` + 同期 env 遮挡"。
- "同事件类 actual" = `|{i : map_before[i] 是 frontier 且 map_after.done[i] != 0}|`，本次每步只融合一帧，因此等价于"这一帧实际补齐了多少 frontier 体素"。
- `预测集合∩实际补齐` 是集合级精度：step0 **303/399 = 75.9%**（召回 303/360 = 84.2%）；step1 199/250 = 79.6%（199/236 = 84.3%）；step2 116/166 = 69.9%（116/178 = 65.2%）。
- 结论：**总量误差从 +32%/+68%/−278% 收敛到 +9.8%/+5.6%/−7.2%**。原来的符号翻转不是"预测离谱"，而是"数了另一件事"。

### 3.1 为什么 −461 必然是负的

step2 的候选瞄准 `fus_x4_yn`（body 中段下侧），但该帧真正"看到新东西"的地方在 **x 远端 band 5**：新增 627 个体素里 x>0.53（超出 v1 冻结 bbox）占 434，z 超上界 84；分区看是 `fus_x5_zp 158`、`fus_x5_yn_zp 143`、`fus_x5_yp_zp 124`、`fus_x5_yn 68`，而候选自己的 `fus_x4_yn` 只有 **2** 个。也就是说：**候选沿用了 legacy pool 的"哪一块 patch 欠采样"语义选位姿，实际却大幅扩边**。预测侧只数已有 frontier 的补全（166），实测侧把这场"扩边发现"（627）全记在这个候选头上。任何跨步策略只要奖励 `−prediction_error`，就会学到"选能扩边的位姿"，而不是"选预测准的位姿"。

---

## 4. region 口径：为什么不能"过滤"，只能"分解"

### 4.1 region 归属是怎么来的

- 网格：`FuselageRegionGrid` = 6 个 X 带 × 8 个 45° 方位扇区 = 48（`regions.py:193-232`），id 形如 `fus_x4_yn_zp`；`assign()` 在 `regions.py:146-159`，末尾 **`np.clip(index, 0, n-1)`** 把 bbox 外点**夹到边界 region**（不是丢弃）。
- 冻结：`belief.py:529-551` 在**第一次成功融合时**用"已观测表面点 + 本帧命中点"的包围盒冻结，本次得到 `lo=[-0.85,-0.13,0.45] hi=[0.53,0.13,0.69]`（X 带宽 0.23 m）；冻结后只读。
- 候选侧：`target_region_ids` 由 `target_patch_ids` 经 `patch_id→region_id` 映射得到（`viewpoint_manager.py:365-372, 382`）。legacy pool 候选通常只有 **1 个**锚 patch（本次 step0/1 各 1 个，step2 4 个），`patch_distance_m` 只有 0.055–0.083 m。
- **无 region 归属的候选**：`target_patch_ids` 为空（几何候选种子不足、fallback 候选、或 legacy pool 位姿离 patch 质心 > `patch_link_radius_m=0.60`）时 `target_region_ids=()`（`viewpoint_manager.py:382` 的集合推导自然为空）。本次 run 的 3 步 × 72 个候选**全部非空**（0/216），但代码路径存在：这类候选的 `predicted_candidate_region_gain.by_region` 仍可算（按预测集合自身分解），只是"候选声明的 region"这一列不存在 → 标 `SCOPE_PARTIAL`，总量仍可比（§6.4 ⑤）。
- 评分侧：预测集合是**整个视锥内的 frontier**，与那 1 个 patch 无因果关系。

### 4.2 量化

| step | 预测总量 | 预测集合覆盖的 region 数 | `target_region_ids` 上的预测值 | 占比 |
|---|---|---|---|---|
| 0 | 399 | 17 | `fus_x4_yn_zp` = 36 | **9.0%** |
| 1 | 250 | 21 | `fus_x1_yn_zp` = 17 | **6.8%** |
| 2 | 166 | 18 | `fus_x4_yn` = 9 | **5.4%** |

整池（step0，72 候选中 62 个 `|P|≥10` 可算）：`target_region_ids` 覆盖其预测集合的比例 **min 0.0%、p25 0.0%、median 0.0%、p90 13.2%、max 29.0%**。

**结论**：`target_region_ids` 的语义是"这个候选被选中是为了哪块 patch"，不是"预测增益落在哪"。把它当过滤器 = 丢弃 91–100% 的预测信号，并让"分母"变成 36 / 17 / 9（噪声量级）。region 只能用于**把两侧各自分解成 48 维向量**再逐区比较。

### 4.3 分区对照反而高度一致（证据）

| step | 分区 Spearman(P, done) | Pearson | 分区 MAE（预测 region 上） | 分区 Spearman(P, new_surface) | Pearson |
|---|---|---|---|---|---|
| 0 | **0.949** | 0.947 | 6.0 | 0.688 | 0.521 |
| 1 | **0.926** | 0.963 | 2.7 | 0.467 | 0.378 |
| 2 | **0.972** | 0.932 | 3.1 | 0.628 | 0.677 |

step0 前 8 区（`region : predicted / actual_done / new_surface`）：

```text
fus_x5_yn_zp    53 / 35 /  32
fus_x4_yn       44 / 34 /   7
fus_x5_yn       44 / 47 /   9
fus_x3_yn_zn    40 / 37 /   4
fus_x3_yn       37 / 32 /   8
fus_x4_yn_zp    36 / 22 /  23
fus_x4_yn_zn    31 / 48 /   2
fus_x3_zp       30 / 19 /   5
SUM            399 / 360 / 270
```

预测与"补齐"逐区贴合；"新增"列与预测列形状完全不同（`fus_x4_yn_zp` 预测 36 但新增 23，`fus_x5_yn_zp` 预测 53 但新增 32）。这就是"同事件类"与"跨事件类"的差别。

---

## 5. 窗口错位：本次审计的新发现（务必写进接口）

### 5.1 记录结构

- `_rec_begin`（`scan_loop_v2.py:589-640`）在**每步开头**用"决策所依据的观测"铸 id（`:606-609`、`:621-624`），并把当时的地图数组存成 `reconstruction/map_before.npz`（`:615-619`）。
- `StepRecordV2.observation_id` 在 `:695-696` 从 `_prepared_ids` 取 —— 即**决策前那帧**。
- `new_surface_voxels` 在 `:2639-2651` 用**执行后**融合的 `n_surface` 差 —— 即**另一帧**。

### 5.2 实测验证（把记录帧融回 map_before）

| 操作 | 结果 | 判定 |
|---|---|---|
| `steps/step_0000/sensor` 的 depth+`pose_actual` 融进 `map_before`(v1) | `n_surface 760 → 760`，新增 **0**，done **0** | 该帧就是**产生 v1** 的那帧 |
| `steps/step_0001/sensor` 融进 v1 | `1030 / 360`，+270 / +360 | **逐值等于 `map_after`(v2)** = step0 的实测窗口 |
| `steps/step_0002/sensor` 融进 v2 | `1109 / 596`，+79 / +236 | **逐值等于 `map_after`(v3)** = step1 的实测窗口 |
| `agent_memory/.../obs_000004` 融进 v3 | `1736 / 774`，+627 / +178 | **逐值等于 `map_after`(v4)** = step2 的实测窗口 |

补充：`agent_memory/.../obs_000002` 的 `camera_pose` 与 `steps/step_0001/sensor` 的 `pose_actual` **完全相同**（eye `[0.0895,-0.6730,0.6813]`，`max|dR|=0`），确认两处记录的是同一物理帧。

### 5.3 后果

- **`steps/step_N/sensor/` 与 `steps/step_N/reconstruction/map_after.npz` 不是同一帧窗口。** 任何"按 step 目录配对 sensor 与 map_after"的审计/训练样本都会错一帧：step0 这样配对，等于把 `step_0001` 那帧（v1→v2、+270）算到了 `step_0000` 的帧上，而那一帧实际贡献 **0** 个新表面体素（§5.2 第一行），样本标签整体错位一帧。
- **actual 的源帧 id 在记录里没有字段。** 目前只能靠"下一步 sensor 的 observation_id"推（step0 → `obs_..._s0001_f000001`；step1 → `s0002_f000002`），最后一步（step2）**在 `steps/` 下完全没有该帧**，只能去 `agent_memory` 找 `obs_000004`。
- 因此 D1.1-C 的口径必须在 `StepRecordV2` 里补 `fused_observation_id`（与 `execution_id` 并列），否则"actual 可追溯到哪一帧"这条链在最后一步是断的。

---

## 6. 新口径设计：`predicted_candidate_region_gain` / `actual_candidate_region_gain`

设计原则三条：**(a) 同事件类**（补全 vs 补全，发现量单列）；**(b) 同观测窗口**（两侧都绑定 `map_version V → V+1` 与具体 `fused_observation_id`）；**(c) region 只做归属分解**（48 维向量 + 标量汇总，不做过滤）。

### 6.1 字段契约

`predicted_candidate_region_gain`（决策时即可算，与 `predicted_surface_gain` 同源）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `total` | int | **恒等于** `predicted_surface_gain`（同一 counted set，不另算） |
| `by_region` | dict[str,int] | 48 个 region id → 计数，`sum == total` |
| `grid` | dict | `{profile, lo, hi, frozen_at_version}`；本次 `fuselage / [-0.85,-0.13,0.45] / [0.53,0.13,0.69] / 1` |
| `window` | dict | `{map_version, env_version}`（本次 1/0、2/1、3/2） |
| `sampled` | bool | frontier 数 > `max_cells=4096` 时为 True（`scoring.py:76-79` 的官方语义：**返回子集原始计数**，不可当全量） |
| `status` | enum | 见 §6.4 |

`actual_candidate_region_gain`（执行后、融合后）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `total_done` | int | `|{i ∈ frontier(V) : done(V+1)[i] != 0}|` |
| `by_region` | dict[str,int] | 同上分区，`sum == total_done` |
| `total_new_surface` | int | **独立字段**，沿用现值（`n_surface` 差），**永不与 `total_done` 相加/相减** |
| `new_surface_by_region` | dict[str,int] | 新增表面的分区分解（诊断用） |
| `new_surface_breakdown` | dict | `{unknown_to_surface, free_to_surface}`（本次 188/82、71/8、582/45） |
| `window` | dict | `{map_version_before, map_version_after, fused_observation_id, execution_id, region_grid}` |
| `frustum_observed_done` | int | `|P ∩ A|`：预测集合中真正被补齐的数量（集合级精度分子） |
| `status` | enum | 见 §6.4 |

比较量（由两个向量导出，不新增状态）：

- `gain_error_total = total_pred - total_done`
- `region_mae = mean(|pred[r] - done[r]| for r where pred[r] > 0)`
- `precision = frustum_observed_done / total_pred`、`recall = frustum_observed_done / total_done`
- `region_spearman`：48 维上的秩相关（本次 0.949 / 0.926 / 0.972）

### 6.2 算法（两份数据都不需要新跑 Isaac）

```python
# 输入：map_before(state,dirs,done,lo,res,dims)、map_after(同)、candidate(camera_pose_world_optical,
#       target_region_ids)、env_map(同期)、grid(profile,lo,hi)

# ---- 预测侧（与 score_views 完全同一套判据，只多保留"被计入的体素"）
frontier = flatnonzero(state_V == SURFACE and done_V == 0)
counted  = score_views_counted_set(frontier, pose, fov=58.7, w=320, h=240,
                                   max_cells=4096, env_occluders=env_map)   # 见下方说明
reg_of   = grid.assign(centres(counted))                    # 注意 clip：标记 bbox 外者
pred_by_region = bincount(reg_of, minlength=48)
pred_total     = len(counted)          # == candidates.json 的 surface_voxels

# ---- 实测侧（同窗口：V → V+1 的那一帧）
A_flat        = flatnonzero(state_V == SURFACE and done_V == 0 and done_V1 != 0)
act_by_region = bincount(grid.assign(centres(A_flat)), minlength=48)
new_flat      = flatnonzero(state_V != SURFACE and state_V1 == SURFACE)
new_by_region = bincount(grid.assign(centres(new_flat)), minlength=48)
```

实现说明（只提案，不在本审计中改代码）：

- `score_views` 目前只返回计数（`scoring.py:185`），但**被计入的集合在函数内部是现成的**：`target_flat = frontier[sel]`（`scoring.py:161`）+ 遮挡后的 `good`（`:182-183`）。最小侵入做法是加一个**可选**的返回或兄弟函数（`score_views_masked(..., return_indices=True)`），默认行为逐值不变（M3-2/M4-2 基线不能动）。另一条零改动路线是让调用方传入 `region_mask` 再用 48 次调用逐区算——代价是 48× 的遮挡射线开销，不推荐。
- 分区时**必须**区分"格内点"与"被 clip 的 bbox 外点"（`regions.py:158`），因为后者会被算进边界 region（`x0`/`x5`）。指标里带 `oob_fraction`。
- `done` 是单调累积的（`voxel_map.py:292-296` 只置 1），所以 `total_done` 天然 ≤ `frontier(V).size`，跨步不可比大小、但可比"每步预测 vs 该步补齐"。

### 6.3 判定为可比的最低条件

两条必须同时成立：`map_version_after == map_version_before + 1`（两步之间只融合一帧）且 `fused_observation_id` 已知；`predicted` 用的是 `map_version_before` 那张图。本次三步都满足（1→2、2→3、3→4），只是 `fused_observation_id` 需要按 §5.3 回填。

### 6.4 状态判定规则

| 状态 | 触发条件 | 本次命中 |
|---|---|---|
| `UNCOMPARABLE_SCOPE` | ① 两侧 region 网格不同 `(profile, lo, hi)`；② `grid` 未冻结或 `frozen_at_version > candidate.map_version`；③ 预测/实测用了不同的 `res` 或 `dims`；⑰ `executed_candidate_id != candidate_id`（预测与实测不是同一个候选） | 未命中（同一网格、v1 冻结、res 0.02、三步候选一致） |
| `UNCOMPARABLE_SCOPE`（region 层） | ④ `oob_fraction > 0.20`（bbox 外被 clip 的比例）；⑤ `target_region_ids` 为空（总量仍可比，region 层不可比 → 记 `SCOPE_PARTIAL`） | **step2 命中 ④**：新增表面 437/627 = **69.7%** 在 bbox 外；v4 整图 439/1736 = 25.3% 在 bbox 外。step0 仅 1.9%、step1 0% |
| `UNCOMPARABLE_WINDOW` | ⑥ `gain_available == False`（`no_fusion` / `fusion_failed`）；⑦ `fused_observation_id` 缺失；⑧ `map_version_after - before != 1`；⑨ 融合在质量闸被拒（`invalid_reason` 非空） | 本次三步均 `fused` 且 v 递增 1、候选一致；但 ⑦ 对 **step2 命中**（该帧不在 `steps/` 下，仅 `agent_memory` 有） |
| `UNAVAILABLE` | ⑩ 决策时 `frontier` 为空（预测恒 0，实测无定义）；⑪ pool 里找不到 `candidate_id`（候选被淘汰/重建）；⑫ 地图数组缺失或不可解；⑬ `grid.assign` 无 region id | 未命中（每步 frontier 760/670/513） |
| `DEGRADED`（建议新增，不算不可比） | ⑭ `sampled=True`（frontier > 4096，预测是子集计数）；⑮ `0 < oob_fraction <= 0.20`；⑯ env 版本由 delta 回放重建（本审计对 step1 就是这么做的，重建后预测仍逐值命中 250） | ⑭ 未命中（509 < 4096）；⑮ 命中 **step0（1.9%）**，step1 为 0%；⑯ 命中 **step1**（env v1 = v0 + `env_d000001`）；step0/step2 用 checkpoint 直读 |

数值阈值（0.20 / 4096）**是提案**，理由：0.20 约等于"每 5 个新体素有 1 个被错分到边界 region"；4096 来自 `candidates.py` 的 `max_score_cells`，是 `sampled` 的唯一事实来源。

---

## 7. 新口径下的数值示例（step 0，完整可复算）

**上下文**：`episode d1_smokeB2_on_20261122_213442`，step 0，候选 `gc_pool_m2b1_section_x+0.00_s-1`（`geometry_hash 3abba24baebe426c`），`map_version 1→2`，`env_version 0`，`execution_id exe_..._s0000_00`，`executed_ok`，`position_error_m 0.0199`。

1. **预测**：`P_total = 399`（复算命中 399，与 `candidates.json` 一致）；分区覆盖 17 个 region；`target_region_ids=['fus_x4_yn_zp']` 上 `P_region = 36`（9.0%）。
2. **实测（同事件类）**：`A_total_done = 360`；分区 = `fus_x5_yn_zp 35, fus_x4_yn_zn 48, fus_x5_yn 47, fus_x3_yn_zn 37, fus_x4_yn 34, fus_x3_yn 32, fus_x4_yn_zp 22, fus_x3_zp 19, …`；`A_region_done = 22`。
3. **实测（发现量，单列）**：`new_surface = 270`（`UNKNOWN→SURFACE 188` + `FREE→SURFACE 82`）；`target_region` 上只有 23 个。
4. **可比误差**：`399 − 360 = +39`（相对 9.8%）；**集合级** `P∩A = 303` → `precision 75.9%`、`recall 84.2%`；**分区** `MAE = 6.0`（预测区均值 23.5）、`Spearman 0.949`。
5. **旧口径对比**：`399 − 270 = +129`（相对 32.3%）；如果错误地按 `target_region` 过滤再比：`36 − 23 = +13`，看似更"准"，其实分子分母都换成了另一件事（补全 36 vs 发现 23），不能当校准证据。

**三步汇总**（同 §3）：匹配误差 `+39 / +14 / −12`，相对 `9.8% / 5.6% / 7.2%`；旧误差 `+129 / +171 / −461`，相对 `32.3% / 68.4% / −277.7%`。

---

## 8. 关于 D1 的 +129 / +171 / −461

- 这三个数来自 `prediction_error = predicted_surface_gain − new_surface_voxels`（`scan_loop_v2.py:2967-2972`，定义串在 `:54`：`PREDICTED_SURFACE_MINUS_ACTUAL_SURFACE_VOXELS`）。定义串本身只声称"减"，**没有声称两侧同量**。
- 由 §1、§3 可知：一是**事件类不同**（补全 vs 发现），二是**空间可计入集合几乎不相交**，三是**窗口差一帧**（§5）。−461 的符号由"扩边发现 627"决定，与预测准不准无关。
- **裁决：这三个数只能作为历史诊断写入审计，不得进入 policy 打分、阈值、奖励或 StopGuard 判据。** 若要给策略一个增益信号，用 §6 的 `gain_error_total`（本次 +39/+14/−12）或直接给 `total_done`（同事件类、同窗口）。

---

## 9. 风险清单

| # | 风险 | 证据 | 影响 | 处置建议 |
|---|---|---|---|---|
| 1 | **region 归属漂移（冻结 bbox 太小）** | grid 在 v1（760 表面体素）冻结：`x[-0.85,0.53] y[-0.13,0.13] z[0.45,0.69]`；step2 新增 437/627（69.7%）在 bbox 外；v4 整图 439/1736（25.3%）在 bbox 外；`regions.py:158` clip 到边界 | 所有 x>0.53 的新点被算进 `fus_x5_*`，分区计数被系统性抬高（step2 `fus_x5_zp` 158 里有大量是 clip 产物） | region 层结论只在 `oob_fraction <= 0.20` 时出；长期方案是"冻结用可观测工作域而非首帧 bbox"或给 grid 加版本并在越界时重冻（需另立审计，不在 D1.1-C 范围） |
| 2 | **时间窗口错位一步** | §5 四条融合复现 | actual 的源帧与 `record.observation_id` 不同；最后一步源帧不在 `steps/` 下 | `StepRecordV2` 增 `fused_observation_id`；审计脚本一律"按 map_version 配帧"，不按 step 目录配 |
| 3 | **`n_surface` 差含纠错** | step0 270 = 188 UNKNOWN→S + **82 FREE→S**（82/188 = 43.6%） | 发现量被高估 | `new_surface_breakdown` 单列 `free_to_surface`；D2 的边探索奖励若要"纯发现"应用 `unknown_to_surface` |
| 4 | **候选淘汰/池重建** | 每步 `candidates.json` 72 条、`candidate_pool_version` 1/2/3 递增；id 内嵌 anchor/standoff | 事后重算若拿错 pool，`_candidate_by_id` 找不到 → 预测值无从回填 | 已由 `geometry_hash` + `pool_version` 可校验；`UNAVAILABLE` 覆盖此情形 |
| 5 | **`max_cells` 抽样语义** | `scoring.py:76-79` 明写"返回子集原始计数" | frontier > 4096 时预测突然"变小"，会被误当能力下降 | 输出必带 `sampled`；本次 748/662/509 未触发 |
| 6 | **两套 free 权重** | candidates 0.05（`candidates.py:152,667`）vs evidence 0.5（`exploration.py:99`） | 混用时 total 差 10× | 任何新口径必须写明 source；region 口径只对 surface 项生效（free 项没有 region 语义） |
| 7 | **env 遮挡随帧变化** | env v0 已有 5419 SURFACE；v1 = v0+13038 changed | 预测是"当下地图的函数"，不是静态地形 | 预测必须带 `env_version`（现已记在 loop step 与 snapshot） |
| 8 | **`done` 单调、frontier 递减** | v1 760 → v2 670 → v3 513 | 同一候选在不同步的 `total_pred` 天然下降，跨步比较需除以 frontier 规模 | 报告里给 `pred / frontier_size`（本次 399/748=53.3%、250/662=37.8%、166/509=32.6%） |
| 9 | **回退执行会让"预测候选"≠"执行候选"** | `scan_loop_v2.py:2669` 用 `record.candidate_id`（决策命名的候选）取预测，实际动作可能落到 `executed_candidate_id`（`executor.py` 的备选重试）。本次三步两者相同（`gc_pool_*`/`gc_dir_*` 逐条一致） | 一旦触发 fallback，会把 A 的预测与 B 的实测配对，产生伪误差 | 新口径加硬判据：`executed_candidate_id != candidate_id` 直接判 `UNCOMPARABLE_SCOPE`（见 §6.4 ⑰） |

---

## 10. 结论与建议（面向 policy / D2）

1. **不要改预测函数，改实测的定义。** 预测（frontier→done，视锥+入射+遮挡）在分区层面已经与真实补齐高度一致（ρ 0.93–0.97、总量误差 ≤10%），问题 100% 出在"拿发现量当实测"。
2. **实测改成 `total_done`（同事件类）+ `fused_observation_id`（同窗口）**，`new_surface` 降级为独立诊断列（并拆 UNKNOWN/FREE）。
3. **region 用于分解、切片和归因，不用于过滤**：`target_region_ids` 覆盖率中位数 0%，过滤即丢信号；分区向量（48 维）+ `oob_fraction` 才是可用形态。
4. **+129/+171/−461 只进审计附录**；任何学习信号用 §6 的 `gain_error_total`、`precision/recall`、`region_mae`。
5. 若 D2 要与"扩边发现"挂钩（这确实是 step2 的真实收益），**另立一个 discovery 奖励**（`unknown_to_surface`、按 region 分解、按 bbox 越界比例加权），不要继续把它塞进 prediction error。

---

## 11. 复算方法（不改代码、不跑 Isaac）

```powershell
cd D:\isaac\embodied_ai
# 全部用 stdin 喂脚本（不在仓库落中间文件），例：
@'
import numpy as np, sys, json
sys.path.insert(0, r"D:\isaac\embodied_ai")
from m2b.mapping.voxel_map import VoxelMap, MapSpec
from m2b.nbv.target_nbv import score_target_views
from agent_harness.regions import region_grid_for_profile
# 1) 复现地图对象：bounds 用 map_summary 的 lo/hi，spec.pad=0（记录里 lo 已含 pad）
m = VoxelMap(MapSpec(res=0.02, pad=0.0), bounds=[[-2.0,-1.5,-0.4],[2.0,1.5,1.4]])
z = np.load(".../steps/step_0000/reconstruction/map_before.npz")
m.state[:]=z['state']; m.dirs[:]=z['dirs']; m.done[:]=z['done']; m._recount()
# 2) 复现预测：与 candidates.json 的 expected_information_gain.surface_voxels 对齐
score_target_views(m, env_map, pose[None], 58.7, 320, 240, max_cells=4096)   # -> 399
# 3) 复现 region 网格：belief._freeze_region_grid 的规则（表面点 bbox，退化轴按 1 体素膨胀）
g = region_grid_for_profile("fuselage"); g.freeze(lo, hi)                    # -> 48 个 id
# 4) 实测：frontier(V) ∩ done(V+1)，再按 g.assign 分区
'@ | & D:\isaac\sim62\Scripts\python.exe -
```

关键路径：

- 地图数组：`runs/m3_2_2/scan_session/run_d1_smokeB2_on_20261122_213442/d1_smokeB2_on_20261122_213442/steps/step_000N/reconstruction/{map_before,map_after,delta}.npz`（键 `state/dirs/done/lo_m/res_m/dims`）。
- 候选与预测原值：同目录 `steps/step_000N/decisions/attempt_00/candidates.json`（`expected_information_gain = {surface_voxels, free_unknown_voxels, total}`）。
- 执行位姿：`steps/step_000N/motion/execution.json`（`reached_camera_pose_world_optical`）或 `sensor/observation.npz` 的 `pose_actual`。
- env 遮挡：`runs/m3_2_2/d1_smokeB2_on_20261122_213442/environments/d1_smokeB2_on_20261122_213442/environment/env_v000000.npz`、`env_v000002.npz`、`env_d000001.npz`（delta：`state_idx/state_val` 等）。
- 融合源帧：`steps/step_{N+1}/sensor/observation.{json,npz}`；最后一步用 `agent_memory/episodes/<eid>/observations/obs_000004/{arrays.npz,meta.json}`（`camera_pose.matrix_to_from`、`intrinsics`）。
- 网格冻结信息：`belief.as_dict()["region_grid"]`（`belief.py:705`）/ `export_snapshot` 的 metadata（`belief.py:750-766`）；本次 loop/session 未落该字段，只能用 v1 表面 bbox 重建（已验证：`assign([0.09,-0.03,0.64]) → fus_x4_yn_zp`，与决策 JSON 一致）。

---

## 12. file:line 索引

| 主题 | 位置 |
|---|---|
| 预测入口 | `agent_harness/candidates.py:590`（`score_target_views`）、`:736`（`predicted_surface_gain=`）、`:228`（`as_dict`） |
| total gain 合成 | `agent_harness/candidates.py:663-667`；`free_unknown_weight=0.05`/`cap 2.0+100` 在 `:151-152` 附近配置 |
| env 遮挡 | `m2b/nbv/target_nbv.py:64-96`（`env_occluders`）、`:99-118`（`score_target_views`） |
| 预测五条件 | `m2b/nbv/scoring.py:41-187`；内参 `:33-38`；视锥/深度 `:113-126`；方向 `:131-141`；入射 `:146-152`；抽样 `:154-159`；遮挡 `:161-183`；返回计数 `:185` |
| frontier 定义 | `m2b/mapping/voxel_map.py:204-205`；`done` 判据 `:181-202` |
| 融合写图 | `m2b/mapping/voxel_map.py:213-335`；`n_surface_new` `:274-280`；free 采样 `:298-331`；`_recount` `:207-210` |
| env/target 切分 | `m2b/mapping/target_env.py:205-237` |
| 仿真侧融合入口 | `m2b/platform/isaac_sim.py:656-660`、`:860-936`、`:894-899` |
| 实测记账 | `agent_harness/scan_loop_v2.py:2636-2651`（`new_surface=max(0,Δ)`）、`:2667-2675`（回填调用）、`:2930-2976`（history 字段）、`:54`（误差定义串） |
| 窗口（记录基准帧） | `agent_harness/scan_loop_v2.py:589-640`（`_rec_begin`，`:606-624` 铸 id）、`:615-619`（`map_before` 数组）、`:695-696`（`record.observation_id`） |
| ledger 归属 | `agent_harness/scan_loop_v2.py:545-546`（`target_region_binding="UNMAPPED"`、`attribution_status`）、`:849`（"bbox 外点 stay unbound" 的注释口径） |
| 候选 region 字段 | `agent_harness/viewpoint_manager.py:365-372`（`_region_lookup`）、`:382`（`target_region_ids` 由 patch 映射）、`:417`（`predicted_surface_gain` 转 float） |
| region 网格 | `agent_harness/regions.py:193-232`（fuselage 6×8）、`:146-159`（`assign` + clip）、`:50-59`（扇区标签） |
| 网格冻结/摘要 | `agent_harness/belief.py:529-551`（冻结）、`:553-564`（`regions_touched`）、`:631-698`（分区状态）、`:705`/`:750-766`（导出 metadata 含 `region_grid`） |
| 证据旁路 free 权重 | `agent_harness/evidence/exploration.py:99`（0.5）、`:853-966`（`_candidate_potentials`）、`:961`（合成式）、`:26`/`:833-834`（语义与 over-count 声明） |
| MapSpec 默认 | `m2b/mapping/voxel_map.py:42-79`（本次实际 `res=0.02`，见 loop `map_summary`） |
