# D1.1-A · Provider / Evidence 两套 Patch 身份体系只读审计

| 项 | 值 |
|---|---|
| 日期 | 2026-11-22 |
| 审计范围 | `agent_harness/candidates.py`、`agent_harness/evidence/{patches,builder,exploration,contracts}.py`、`agent_harness/viewpoint_manager.py`、`agent_harness/scan_loop_v2.py`、`agent_harness/regions.py`、`agent_harness/belief.py`、`agent_harness/versioning/pool.py`、`m2b/mapping/voxel_map.py`、`m2b/platform/isaac_sim.py` |
| 核对数据 | `runs/m3_2_2/stageC_r5_2_12step_20261122_135234/`（12 步）、`runs/m3_2_2/d1_smokeB2_on_20261122_213442/`（3 步） |
| 解释器 | `D:\isaac\sim62\Scripts\python.exe`（3.12.10） |
| 边界 | 只读：未改生产代码/测试/run 数据，未启动 Isaac，未接 API；脚本全部经 stdin 执行不落盘 |
| 产出 | 本文件（唯一写盘） |

结论先行：**Evidence patch id 是可复算的（公式成立、12+3 个地图版本 100% 命中），但字符串本身不含栅格标定、实现里的浮点算法在 float32 上会漂移；Provider 的 `candidate_id` 只是一个"锚名 + 采样参数"，既不是目标身份，也不唯一（864 条候选仅 305 个不同 id）。**

---

## 0 结论与数字

1. **Evidence patch id 公式成立**：`patch_id = "p_" + floor((centre − map.lo) / 0.15)` 的三元组。stageC 12 个地图版本（v2–v13）与 d1_smokeB2 3 个版本（v2–v4）上，`patch_count == 索引 patch 数 == 重算数`，无例外；快照里出现的 24 个 patch 质心与重算值差 ≤ **1.3e-15 m**；用质心反算 cell 与 id 三元组 **命中 100%（badcell = 0）**。
2. **但 id 不可移植，有两个独立原因**：
   - 实现按 `floor((ijk + 0.5) * (res / patch_size))` 算 cell（`agent_harness/evidence/patches.py:252`），文档声称与减世界坐标"数学等价、无抵消"（同文件 247-249）。float32 的 `res` 让这条不成立：stageC v13 用 npz 里的 `0.019999999552965164` 重放得 **47** 个 patch，精确 `0.02` 得 **53** 个（11.25% 的 SURFACE 体素换了 cell）。
   - id 字符串只带 `ix_iy_iz`，**不含 lo / res / patch_size / dims**（`patches.py:98-100`）。pad 从 0.2 改 0.5（lo 平移 (−0.3,−0.3,−0.1)）后，同一批 v13 SURFACE 体素得到 **50** 个 cell，与 53 个的交集 **0**。
3. **Provider id 的"锚"与物理位置只在两类源上一致**：352 条可核对 feature 中，`rel 174/174 = 100%`、`und 2/2 = 100%`，但 `dir 8/88 = 9.1%`、`fro 23/88 = 26.1%`；合计 **145/352（41.2%）** 的 id 指向的 patch 单元并不包含自己的 `target_point_world`，因为 `direction_gap` 的点是 4 个 patch 质心的均值（`agent_harness/candidates.py:896-907`）、`frontier_expand` 的点是 frontier 质心（`candidates.py:919`）。
4. **唯一性不足**：stageC 864 条候选只有 **305** 个不同 id（feature 149 + pool 156）；`#N` 后缀是"到达顺序"而非身份（76/864 = 8.8%，B2 21/216 = 9.7%）。同一 `#N` 组 6 条共享 point / patch_ids / standoff / delta，只有 direction 与 pose 不同。
5. **Region 侧两条实际行为与注释不符**：`_region_patch_map` 把 `region_ids`（方法）当下标（`agent_harness/scan_loop_v2.py:972`），异常被 973 行吞掉 → 每个 patch 都计 unmapped（记录值 27/27、32/32、33/33，两 run 均 100%）；`grid.assign` 在 `agent_harness/regions.py:158` 硬 `np.clip`，越界点被静默绑到边界扇区（B2 **16/216 = 7.4%**），与 `scan_loop_v2.py:847-850` 宣称的"越界留 UNMAPPED、不 clip"相反。
6. **本轮零影响**：region 只在 `expand()` 的 overlap 加项被读分（`agent_harness/viewpoint_manager.py:321-326`、337-343），两个 run 的 15 个动作全是 `SELECT_VIEW`，未进 expand；`agent_harness/candidates.py` 全文 **0** 处 `region` 字样；区域注解发生在 gain / pose / feasibility 算完之后、只做 `dataclasses.replace`（`scan_loop_v2.py:1680` vs 1627）。因此 id 体系缺陷不影响 NBV 评分与运动，只影响"身份可追溯"。

---

## 1 四套 id 的定义（Provider 与 Evidence 只是其中两套）

| 体系 | 定义点 | 字符串形态 | 坐标系 / 原点 | 分辨率 | 量化 | 含栅格标定 | 跨版本稳定 |
|---|---|---|---|---|---|---|---|
| Evidence patch | `agent_harness/evidence/patches.py:98-100` | `p_<ix>_<iy>_<iz>` | 世界坐标，原点 = **`map.lo`**（`(-2.0,-1.5,-0.4)`） | 0.15 m（`DEFAULT_PATCH_SIZE_M`，`contracts.py:32`） | 体素中心 → cell（floor） | ❌ 无 lo/res/dims | 结构稳定，质心漂移（见 §4） |
| Provider candidate | `agent_harness/candidates.py:1068-1072` | `gc_<源前3字>_<anchor>_<slot>_<standoff×100>_<delta±>`, 冲突加 `#N` | 混合：锚是 patch id（map 系），点是世界坐标 | 继承 patch 0.15；方向 8 等分 | `int(round(standoff*100))`、`delta:+.2f` | ❌ | ❌ id 不含位姿（见 §4） |
| Frontier bin | `agent_harness/evidence/exploration.py:304-322,343-344` | `sf_<ix>_<iy>_<iz>` / `fu_<ix>_<iy>_<iz>` | 世界坐标，原点 = **世界零点** | 0.30 m（`exploration.py:177`） | `floor(p / bin_size)` | ❌ | ❌ 与原点半格相关 |
| Region | `agent_harness/regions.py:208-232` | `fus_x<xi>_<sector>` / `gen_x<ix>_y<iy>_z<iz>` | 世界坐标，原点 = **首帧观测表面 bbox**（`agent_harness/belief.py:529-551`） | X 向 6 段 + 方位 8 扇区（`regions.py:42,44`） | 段内 floor + `atan2` | ❌ 无 bbox 记录 | ❌ 数据相关，跨 run 不可比 |

**注意**：patch 网格与 frontier bin **原点与分辨率都不同**（map.lo vs 世界零点；0.15 vs 0.30），Region 网格原点又是第三套（首帧 bbox）。`agent_harness/scan_loop_v2.py:847-850` 的 docstring 已经承认"provider 在自己的网格上给 target patch 编号，按名字查 `SurfacePatchIndex` 不可靠"，但当前实现只能靠 `target_point_world` 点式绑定——这正是本审计要替换的临时方案。

### 1.1 Evidence patch id 的精确语义（源码级）

- cell 计算：`agent_harness/evidence/patches.py:244-252`
  ```python
  ijk = self._ijk(flat).astype(np.float64)
  return np.floor((ijk + 0.5) * (self._res / self._patch_size)).astype(np.int64)
  ```
  docstring（同文件 15-30、247-249）声明的语义是 `cell = floor((c − lo) / patch_size)`，`c = lo + (ijk+0.5)*res`（`patches.py:242`）。两者在实数域等价，浮点域不等价（§2.2）。
- id 字符串：`patches.py:95,98-100`，`PATCH_ID_PREFIX = "p_"`；**无 schema 前缀、无栅格 tag、无 patch_size**。
- 扁平索引约定：`flat = ix*dny + iy*dz + iz`（`patches.py:228-235` 的 `_ijk`，与 `m2b/mapping/voxel_map.py:127-129` 一致），轴序 X→Y→Z。
- 质心：成员 SURFACE 体素中心的算术平均（`patches.py:418-421`）；**空 patch 退化为 cell 中心**（`patches.py:423-424`）。→ `centroid` 是"数据依赖的派生量"，`PatchRecord.cell`（`patches.py:428`）才是权威 cell。
- 面积：`voxel_count * res**2`（`patches.py:431`），不是几何面积。
- 生命周期：`SurfacePatchIndex.from_map(target_map, patch_size_m=self.patch_size_m)`（`agent_harness/evidence/builder.py:150-153`），随后每帧 `update()` 增量；`_require_same_grid`（`patches.py:209-225`）拒绝 res/lo/dims 变化 → **同一次 run 内网格恒定**，跨 run 不保证。

### 1.2 Provider candidate id 的精确文法

`agent_harness/candidates.py:1068-1072`：

```python
anchor = target.patch_ids[0] if target.patch_ids else (target.frontier_ids[0] if target.frontier_ids else "fb")
candidate_id = (f"gc_{target.source[:3]}_{anchor}_{slot:02d}_"
                f"{int(round(float(standoff) * 100)):03d}_{delta:+.2f}")
```

四段语义：`slot` = 该 target 的第几个方向采样（8 方位循环）、`standoff×100` = 距离（cm）、`delta` = 相机眼高偏移（m）。**位姿不在 id 里**；重复 id 由 `#{suffix}` 去重（`candidates.py:720-726`）。legacy pool 种子是 `gc_pool_<view.candidate_id>`（`candidates.py:996`），其 `#` 链接 patch 只在 `best_distance <= patch_link_radius_m`（默认 0.60 m，`candidates.py:168,990`）时存在，且 **不进入 id**。

四种 target 的点定义（`candidates.py:840-929`）：

| source | `target_point_world` | `target_patch_ids` |
|---|---|---|
| `reliability_review` / `under_sampled_fill` | 单 patch 质心（`candidates.py:863`） | 该 patch |
| `direction_gap` | **≤4 个 patch 质心均值**（`candidates.py:896-907`） | 前 4 个 |
| `frontier_expand` | frontier 质心（`candidates.py:919`） | frontier 的 patch 列表 |
| `fallback_scan` | 环形/兜底点（`candidates.py:938`） | 空或锚 |

---

## 2 Evidence patch id 可重放性核对

### 2.1 方法与结果

用 `maps/<tag>/target/target_v*.npz` 的 checkpoint（`state/dirs/done/lo/dims/res`）+ delta（`*_idx` / `*_val`）重建地图，**res 强制取精确 `0.02`**，再走生产 `SurfacePatchIndex.from_map(...)`；与 `snapshots/*.json` 的 `target_map.patch_count` 和 `patches[]` 比对。

表 A（全量一致，无一处失配）：

| run | 地图版本 | 快照 patch_count | 重算 patch 数 | 快照 24 条质心最大误差 | cell↔id 失配 |
|---|---|---|---|---|---|
| stageC | v2 | 32 | 32 | ≤1.3e-15 m | 0 |
| stageC | v3 | 42 | 42 | ≤1.3e-15 m | 0 |
| stageC | v4 | 45 | 45 | ≤1.3e-15 m | 0 |
| stageC | v5 | 45 | 45 | ≤1.3e-15 m | 0 |
| stageC | v6 | 50 | 50 | ≤1.3e-15 m | 0 |
| stageC | v7 | 51 | 51 | ≤1.3e-15 m | 0 |
| stageC | v8–v13 | 53（×6） | 53（×6） | ≤1.3e-15 m | 0 |
| B2 | v2 / v3 / v4 | 32 / 33 / 43 | 32 / 33 / 43 | ≤1.3e-15 m | 0 |

→ **`patch_id` 的三元组就是 `floor((centroid − map.lo)/0.15)`**，`map.lo=(-2.0,-1.5,-0.4)`、`res=0.02`、`patch=0.15`（`m2b/platform/isaac_sim.py:394-396` 的 `map_res_m=0.02` + `map_bounds_lo_m=(-1.8,-1.3,-0.2)`，`isaac_sim.py:782` 的 `pad=0.2`）。step0 因 checkpoint v1 未落盘无法重放（1/12 步，已标注影响面）。

地址换算示例（lo=(-2,−1.5,−0.4)、0.15 m）：

| patch id | x 区间 | y 区间 | z 区间 |
|---|---|---|---|
| `p_13_9_6` | [−0.05, 0.10) | [−0.15, 0.00) | [0.50, 0.65) |
| `p_15_9_6` | [ 0.25, 0.40) | [−0.15, 0.00) | [0.50, 0.65) |
| `p_16_9_7` | [ 0.40, 0.55) | [−0.15, 0.00) | [0.65, 0.80) |

### 2.2 float32 陷阱（会改变 id 的部分）

| 版本 | 精确 res=0.02 | npz res=0.019999999552965164 | 差异 |
|---|---|---|---|
| stageC v13 | 53 patch | **47** patch | 少 `p_14_10_7,p_14_9_7,p_19_9_6,p_19_9_7,p_8_10_7,p_9_10_7` |
| stageC v2 | 32 | 30 | 少 `p_14_10_7,p_14_9_7` |
| stageC v6 | 50 | 45 | −5 |
| B2 v4 | 43 | 40 | −3 |

体素级：v13 SURFACE **3555** 个体素中 **400（11.25%）** 换 cell；B2 v4 **1736** 中 **228（13.1%）**。机理：cell 值 = `floor((2i+1)/15)`（Res/Patch 恰为 2:15），`(2i+1) % 15 == 0`（i ≡ 7 mod 15，约占 1/15）时体素中心正落在 cell 平面上；float32 的 res 把它压到平面下方，floor 少 1。实测 `ijk=52`（本轮已复算）：`floor(52.5 × 0.02 / 0.15) = floor(7.0) = 7`；把 `res` 换成 float32 的 `0.019999999552965164` 后得 `floor(6.99999984) = 6`；整数式 `(105×20e6)//300e6 = 7`。同一个体素，三种输入两种答案。

结论：**cell 必须用整数运算**，`(2*ijk+1)*Res_nm // (2*Patch_nm)`（Res_nm=20 000 000，Patch_nm=150 000 000）。

### 2.3 原点敏感性（为什么 id 必须带栅格 tag）

| 配置 | lo (m) | v13 cell 数 | 与 baseline 交集 |
|---|---|---|---|
| 当前（pad 0.2） | (−2.0, −1.5, −0.4) | 53 | — |
| pad 0.5 | (−2.3, −1.8, −0.5) | 50 | **0** |

x/y 各移 2 格、z 移 2–3 格，分区整体改变，id 三元组完全不可比。**lo 进入 patch 语义契约**。

---

## 3 Provider id 与物理位置的真实对照

样本：stageC 11 个有落盘地图的步 × 32 条 feature = 352 条（v1 缺失的 step0 剔除）。判定规则：把 `target_point_world` 用同一 lo/res 反算 cell，与 `candidate_id` 里的 anchor 三元组比较。

### 3.1 对照表 C1 —— id 与物理位置**一致**的两组

| # | candidate_id | target_point_world | 点所在 cell | anchor 的 cell | anchor 质心 | 距离 |
|---|---|---|---|---|---|---|
| C1-a | `gc_rel_p_13_10_6_00_045_-0.08`<br>（stageC step2, mv3） | (0.0473, 0.0455, 0.5964) | (13,10,6) | (13,10,6) | (0.0473, 0.0455, 0.5964)，n=22 | **0.0000 m** |
| C1-b | `gc_rel_p_16_10_5_00_045_-0.08`<br>（stageC step1, mv2） | (0.4740, 0.0180, 0.4900) | (16,10,5) | (16,10,5) | (0.4740, 0.0180, 0.4900)，n=5 | **0.0000 m** |

这两类（`reliability_review` / `under_sampled_fill`）的点**就是**质心，因此 id 的语义与文本完全一致：`p_13_10_6` 指 x∈[−0.05,0.10) 的那一块表面，点也落在其中。

### 3.2 对照表 C2 —— id 与物理位置**不一致**的三组

| # | candidate_id | target_point_world | 点所在 cell | anchor 的 cell | anchor 质心 / 距离 | 最近 patch / 距离 |
|---|---|---|---|---|---|---|
| C2-a | `gc_dir_p_13_9_6_00_045_+0.00`<br>（stageC step2, mv3） | (0.1339, −0.0571, 0.5747) | **(14,9,6)** | (13,9,6) | (0.0235, −0.0413, 0.5791)，n=101，**0.1117 m** | `p_14_9_6` (0.1738,−0.0557,0.5825)，0.0407 m |
| C2-b | `gc_dir_p_15_9_6_00_045_+0.00`<br>（stageC step0, mv1 未落盘） | (0.2450, −0.0709, 0.5742) | **(14,9,6)** | (15,9,6) | `p_15_9_6` 在 mv2 质心 (0.310682,−0.077727,0.582045)，n=88，**0.0665 m** | — |
| C2-c | `gc_fro_p_15_9_6_00_045_-0.08`<br>（B2 step2, mv3） | (0.4147, −0.0683, 0.6500) | **(16,9,7)** | (15,9,6) | B2 v3 同值 `p_15_9_6`，**0.1246 m** | `p_16_9_7` (0.456667,−0.073077,0.668462)，n=39，0.0461 m |

C2-a 的四个 patch 质心（`direction_gap` 取均值）分别为 `p_13_9_6` 0.1117、`p_16_9_6` (0.4664,−0.1006,0.5646) 0.3355、`p_14_9_6` 0.0407、`p_12_9_6` (−0.1280,−0.0309,0.5725) 0.2632；均值落在 `p_14_9_6` 附近，anchor 却取列表首元素 `p_13_9_6`。→ 这不是 bug，是"锚 = 代表，不是包含关系"，但 id 读起来像包含关系。

### 3.3 命中率（按源）

| source | 可核对条数 | 点 cell == anchor cell | 命中率 |
|---|---|---|---|
| `reliability_review` (rel) | 174 | 174 | **100%** |
| `under_sampled_fill` (und) | 2 | 2 | **100%** |
| `direction_gap` (dir) | 88 | 8（仅 step8） | **9.1%** |
| `frontier_expand` (fro) | 88 | 23 | **26.1%** |
| 合计 | 352 | 207 | **58.8%（145 条不一致，41.2%）** |

补充：feature 384 条 = 32/步 × 12 步；pool 480 条 = 40/步 × 12 步（**55.6%** 的候选 id 完全不含 patch），全部 864 条中 anchor 为 `p_*` 的实测量为 384（100% 的 feature），anchor 落在证据 patch 集内 100%。

---

## 4 身份稳定性：跨步与跨 run 漂移

漂移口径：同一 id 在出现过的所有版本/步骤上的**质心（或 target point）最大成对距离**，即逐轴 `max − min` 后取范数（span）。本表全部按此口径复算。

| 对象 | 样本 | 最大漂移 | 中位 / 均值 | 其他 |
|---|---|---|---|---|
| patch 质心（stageC v2–v13） | 53 个 patch（均 ≥2 版本） | **0.0958 m**（`p_14_10_6`，体素 12→154，+142） | 中位 0.0147 / 均值 0.0256 | 同 id 质心随体素增长单调外移 |
| patch 质心（B2 v2–v4） | 33 / 43 个 patch | 0.0415 m（`p_17_10_7`，5→5→84 体素） | 中位 0.0063 / 均值 0.0100 | 追加观测即跳变 |
| feature id 重复组（stageC） | 88 个 id | target point **0.3480 m** | 中位 0.0257 / 均值 0.0591 | `target_patch_ids` 变化 26/88 |
| pool id 重复组（stageC） | 85 个 id | target point **0.2245 m** | 中位 0.0587 / 均值 0.1017 | `#` 链接 patch 变化 **65/85** |
| 唯一性（stageC） | 864 行 | 305 个不同 id（149 feature + 156 pool） | — | 64.7% 的行是重复 id |
| `#N` 后缀 | stageC / B2 | 76/864 = 8.8% / 21/216 = 9.7% | — | 后缀 = 到达顺序 |
| 跨 run id 重合 | stageC ∩ B2 | 121 个 id | — | 同 id 在不同 run 指向不同几何 |

`#N` 组实测（stageC step0，`gc_dir_p_15_9_6_00_045_+0.00` 共 6 条）：

| 后缀 | base eye (m) | direction | feasible |
|---|---|---|---|
| ``（首条） | (−0.0148, −0.3307, 0.8340) | (−0.577,−0.577, 0.577) | True |
| `#2` | (−0.0732, −0.3891, 0.5742) | (−0.707,−0.707, 0) | True |
| `#3` | (−0.0732, −0.0709, 0.8924) | — | True |
| `#4` | (−0.0148, −0.3307, 0.3144) | — | True |
| `#5` | — | — | False（`camera_too_close`） |
| `#6` | — | — | False（`ik_failed`） |

六条共享 `target_point_world`、`target_patch_ids`、standoff、delta，仅 direction/pose 不同 → **id 没有编码唯一的区分量**（方向）。选中分布：stageC 12 步里 **7/12 选 pool id**（`gc_pool_m2b1_section_x+0.00_s-1`、`gc_pool_m2b1_overview_a02_d-0.12`、`gc_pool_m2b1_section_x-0.55_s-1` 等），5 选 feature；B2 3 步 2 pool + `gc_dir_p_13_9_6_00_060_+0.00`。→ 下游若以 `candidate_id` 为键（`PoolRevisionManager` 正是如此，`agent_harness/versioning/pool.py:164+`），会有 7/12 的决策挂在"不含目标身份"的 id 上。

---

## 5 RegionGrid 与 D1 绑定的实际行为

### 5.1 坐标系与冻结 bbox

- `RegionGrid.assign(points_xyz)`（`agent_harness/regions.py:146-159`）输入**世界坐标 (N,3) 米**，先 `_assign_indices` 再 `np.clip(index, 0, len-1)`（158）。
- `FuselageRegionGrid._assign_indices`（`regions.py:223-232`）：`floor((x − lo.x)/band_width)` 再 `clip`，方位 `floor((theta + sector/2)/sector) % 8`，`theta = atan2(z − cz, y − cy)`（cz/cy 用 bbox 中心）。
- 冻结来源：`agent_harness/belief.py:529-551` `_freeze_region_grid`，bbox = `min/max(hit centres ∪ 全部 surface 点)`，退化轴单侧 inflate 1 体素；冻结后换 bbox 直接 `ValueError`（`regions.py:118-121`）。
- 实测（B2）：`lo=(-0.85,-0.13,0.45)`、`hi=(0.53,0.13,0.69)`，48 region，id 形如 `fus_x0_yp`…`fus_x5_yp_zn`。→ **region 网格原点、尺度都由数据决定，跨 run 不可比，且 id 不含 bbox**。

### 5.2 `_annotate_candidate_regions`（`agent_harness/scan_loop_v2.py:844-884`）

| 情形 | 实际行为 | 是否符合 docstring（847-850） |
|---|---|---|
| 已有 `target_region_ids` | 跳过（863-867） | 是 |
| 无 point / 空 / 非有限 | 留空（UNMAPPED） | 是 |
| `grid` 未冻结 / 异常 | 留空 | 是 |
| 点越界 frozen bbox | **`grid.assign` 内部 clip → 绑到边界扇区** | ❌ 注释说"越界留 UNMAPPED、不 clip" |

实测绑定率：

| run | 已绑 / 总候选 | 点越界被 clip | 落点 region |
|---|---|---|---|
| d1_smokeB2（region_binding 开） | **216/216** | 2 / 4 / 10（合计 **16/216 = 7.4%**） | 全部 `fus_x5_yn_zp` / `fus_x5_yp_zp` |
| d1_smokeB（region_binding 开） | **0/216** | — | 全空；`scan_loop_v2.py` mtime 2026-11-22 21:34:02 落在两 run 之间（B 21:30:01，B2 21:34:42），无 VCS 无法复原旧码 |
| stageC 12 步（未开 region_binding） | 0/864 | — | 空（非 UNMAPPED） |

clip 实例（B2 step2）：`gc_pool_m2b1_section_x+0.55_s-1` 的 point (0.6400, −0.0300, 0.6400)，x 已超 hi=0.53，仍被绑到 `fus_x5_yn_zp`；其链接 patch `p_17_10_7` 质心 (0.6300, 0.0980, 0.6900)，距 0.1378 m。

### 5.3 `_region_patch_map`（`agent_harness/scan_loop_v2.py:937-979`）——缺陷与量化

第 972 行 `region_id = str(grid.region_ids[index])`：`region_ids` 是**方法**（`regions.py:129-131`），下标访问抛 `TypeError: 'method' object is not subscriptable`，973 行 `except Exception` 吞掉并 `unmapped += 1` → **每个 patch 都计为 unmapped**。

| 版本 | 记录值 `region_unmapped_patch_count / patch_count` | 修正后（调用方法） |
|---|---|---|
| B2 mv2 | 27 / 27（100%） | 31/32 映射，1 unmapped |
| B2 mv3 | 32 / 32（100%） | 32/33 映射，1 unmapped |
| B2 mv4 | 33 / 33（100%） | —（同模式） |

唯一真实 unmapped 是 `p_17_10_7`：质心 z = 0.6900000000000001 略高于 `hi.z = 0.6900000000000000` → **边界 float 伪越界**（`scan_loop_v2.py:967` 的 `<= hi` 判定）。

后果链：`region_map` 恒 `{}` → `scan_loop_v2.py:1639` `region_ids=region_map or None` 恒 `None` → `viewpoint_manager._region_lookup`（`agent_harness/viewpoint_manager.py:365-372`）空表 → `_convert`（382）`regions=()`。所以 B2 那 216 条 region id **全部来自点式注入**（且每条只有 1 个 region），"region→patch 名称查表"这条路径从未生效过。

### 5.4 region 的消费者（决定"零影响"边界）

| 位置 | 用途 | 是否读分 |
|---|---|---|
| `agent_harness/viewpoint_manager.py:321-326` | `overlap()` 的 `score += len(wanted_regions & set(candidate.target_region_ids))` | **唯一读分点**，仅 `expand()` 排序（337-343） |
| `agent_harness/decisions.py:688` | EXPAND 动作校验要求 region/frontier 非空 | 校验，非评分 |
| `agent_harness/world/snapshot.py:1261` | 序列化进 snapshot | 否 |
| `agent_harness/policies_v2.py:271,295,317,408,522` | 策略侧搬运/展示 | 否（mock 策略按 gain/score 排序） |
| `agent_harness/experience_ledger.py:427-449` | **明确丢弃**（冻结 schema `maxItems: 0`） | 否 |
| `agent_harness/versioning/pool.py:98,138` | 进入 `logical_target_key` / `payload_signature` | 仅身份键 |
| `agent_harness/candidates.py` | — | **0 处 `region` 字样** |

---

## 6 Canonical patch id 规范（建议）

### 6.1 设计目标

1. **可复算**：任何持有地图 spec 的人在不看 run 的情况下能重算 id。
2. **自描述**：id 里带栅格指纹，杜绝"同名不同格"。
3. **整数运算**：不依赖 float32/float64 的 floor 行为。
4. **向后兼容**：旧 id 降级为 `source_id` 字段，不重命名已落盘 JSON 的既有键。
5. **可诊断**：映射失败必须给原因枚举，不能静默。
6. **不改评分**：本轮只加字段与解析器，不动 gain/feasibility/pose。

### 6.2 公式（整数纳米）

```python
# 每个地图版本、每个 run 计算一次，来自"声明的 spec"，不是 npz 里的 float32
Res_nm   = round(0.02   * 1e9)  # 20_000_000
Patch_nm = round(0.15   * 1e9)  # 150_000_000
Lo_nm[a] = round(map.lo[a] * 1e9)

cell[a] = ((2 * ijk[a] + 1) * Res_nm) // (2 * Patch_nm)      # 权威式（栅格相对）
# 世界锚定变体（仅供对照，不推荐本轮采用）
# wcell[a] = (2 * Lo_nm[a] + (2 * ijk[a] + 1) * Res_nm) // (2 * Patch_nm)
```

实测：权威式与 `floor((centre − lo)/patch)` 在 v13 全部 3555 个 SURFACE 体素上 **0 失配**；世界锚定变体差 52 个体素、cell 数 53→47（分区改变），**不能**当 drop-in。

`canonical_patch_id = f"pch2_{grid_tag}_{ix}_{iy}_{iz}"`

`grid_tag` = `sha256(json.dumps(spec, sort_keys=True, separators=(",",":")))[:10]`，`spec` 固定为：

```json
{"schema":"patch-grid-1","lo_nm":[-2000000000,-1500000000,-400000000],
 "res_nm":20000000,"patch_size_nm":150000000,"dims":[200,150,90]}
```

当前两个 run 的真实 tag：**`1c860441a8`**，示例映射：

| 旧 id | 新 id |
|---|---|
| `p_13_9_6` | `pch2_1c860441a8_13_9_6` |
| `p_15_9_6` | `pch2_1c860441a8_15_9_6` |
| `p_10_10_6` | `pch2_1c860441a8_10_10_6` |
| `p_17_10_7` | `pch2_1c860441a8_17_10_7` |

性质：文件系统安全（无 `:`/`/`）、JSON 安全、可正则解析 `^pch2_([0-9a-f]{10})_(\d+)_(\d+)_(\d+)$`、长度 22–24 字符（旧 id 7–10）。ix/iy/iz 由 `ijk ≥ 0` 保证非负（`ix ≤ floor(dims[a]*res/patch) = 26/20/12`）。

### 6.3 映射 API（签名）

```python
# agent_harness/evidence/patch_ids.py（新增，纯函数，无 IO）

PATCH_ID_SCHEMA_V2 = "pch2"

@dataclass(frozen=True)
class PatchGridSpec:
    lo_nm: tuple[int, int, int]
    res_nm: int
    patch_nm: int
    dims: tuple[int, int, int]
    schema: str = "patch-grid-1"
    def tag(self) -> str: ...                      # sha256(json)[:10]

@dataclass(frozen=True)
class PatchCellRef:
    cell: tuple[int, int, int]
    grid_tag: str

@dataclass(frozen=True)
class PatchMapping:
    source_id: str                 # 旧 id，逐字保留
    canonical_id: str | None
    status: str                    # "MAPPED" | "UNMAPPED"
    grid_tag: str | None
    cell: tuple[int, int, int] | None
    reason: str | None             # UnmappedReason 之一

def canonical_patch_id(cell: Sequence[int], spec: PatchGridSpec) -> str
def canonical_cell_of_ijk(ijk: Sequence[int], spec: PatchGridSpec) -> tuple[int, int, int]
def canonical_cell_of_flat(flat: int, dims: Sequence[int], spec: PatchGridSpec) -> tuple[int, int, int]
def canonical_cell_of_point(point_world_m: Sequence[float], spec: PatchGridSpec,
                            *, boundary_tol_nm: int = 1) -> tuple[int, int, int]
def parse_canonical_patch_id(text: str) -> PatchCellRef | None
def map_legacy_patch_id(legacy_id: str, *, spec: PatchGridSpec,
                        index: "SurfacePatchIndex | None" = None) -> PatchMapping
```

`canonical_cell_of_point` 的边界策略：先在纳米域算 `q = round((p*1e9 − lo_nm)/res_nm)`，取整误差 ≤ `boundary_tol_nm` 时按"最近体素中心"落格并记 `POINT_ON_BOUNDARY`；否则 `floor`。目的是让"从 JSON 里的 double 坐标反算"与"从体素索引正算"给出同一 cell。

### 6.4 UNMAPPED 原因枚举（含当前计数）

| 枚举 | 触发条件 | 本轮实测 |
|---|---|---|
| `MALFORMED_LEGACY_ID` | 不匹配 `^p_(\d+)_(\d+)_(\d+)$` | 0（provider anchor 100% 合法） |
| `GRID_UNKNOWN` | 调用方无 spec / 无栅格记录 | 不适用（本轮 spec 从 `index.json` 可得） |
| `GRID_MISMATCH` | spec.tag() ≠ 目标 run 的 tag | 0（同 run 内网格恒定） |
| `REPLAY_RES_FLOAT32` | spec 从 npz 的 `voxel_resolution_m` 读入且非整数纳米 | **v13 6/53、v2 2/32、v6 5/50、B2 v4 3/43** |
| `RES_NOT_INTEGRAL_NM` | `round(res*1e9) != res*1e9` | 0 |
| `PATCH_SIZE_NOT_INTEGRAL_NM` | 同上（patch） | 0 |
| `CELL_OUTSIDE_DIMS` | cell 元组越出 `ceil(dims*res/patch)` | 0 |
| `PATCH_NOT_IN_EVIDENCE_INDEX` | `index.record(id) is None` | 0（重建索引全量含 53/53） |
| `PATCH_TRUNCATED_FROM_SNAPSHOT` | 快照 `target_map.patches` 只列 24 条（`world/snapshot.py:569,884`） | **stageC v13 29/53（55%）、B2 v4 19/43** |
| `AMBIGUOUS_DUPLICATE` | 同 id 多条且几何不同（`#N` 组） | **76/864（8.8%）** |
| `POINT_ON_BOUNDARY` | 仅 `canonical_cell_of_point`，需显式策略 | 约 1/15 的体素中心（i ≡ 7 mod 15） |
| `VERSION_UNSUPPORTED` | schema ≠ `pch2` | 0 |

`PATCH_TRUNCATED_FROM_SNAPSHOT` 解释了"为什么不能按名字查表"：快照只发布 24 条 patch（`patch_count=53`），名称解析最多覆盖 45%，而这个 45% 还不稳定（截断按 `patch_id` 排序取前 24，`patches.py:436`）。

### 6.5 candidate id 的同族规范（可选，建议同期做）

```text
feature: cand2_<grid_tag>_<src3>_<ix>_<iy>_<iz>_<slot>_<standoff_cm>_<delta>_<dirhash6>
pool:    pool2_<grid_tag_or_none>_<pool_view_id>_<posehash6>
dirhash6 = sha256(round(direction, 3))[:6]   # 解决 #N 组"同 id 不同方向"
```

- `dirhash6` 直接消灭 `#N` 组歧义（该组 6 条 direction 两两不同）。
- `grid_tag` 让 id 自带坐标系（跨 run 同 id 不再误配）。
- `source_id` 字段保留旧 `candidate_id` 原样，`PoolRevisionManager` 的 revision 表可先按新键写、旧键读（双写一轮）。

---

## 7 对 NBV 评分 / 运动零影响的论证

### 7.1 评分

1. `agent_harness/candidates.py` 全文无 `region` 引用（`grep -c region` = 0）；`insufficient` 时 provider 的输入是 `evidence` + `patch_index` + `target_map`，不含 region（`scan_loop_v2.py:1638-1639` 传 `region_ids` 但 provider 不读）。
2. 区域注解发生在 `_commit_pool`（`scan_loop_v2.py:1680`），而 gain / eye / feasibility 全部在 `viewpoint_manager.generate`（1627）与 provider 内部算完；注解只做 `dataclasses.replace`（878）。→ 注解不可能回改分数。
3. 唯一读 region 的评分分支是 `expand()` 的 `overlap()` 加项（`viewpoint_manager.py:321-326`），本轮 15 个动作全部 `SELECT_VIEW`（stageC 12 + B2 3），`expand()` 未被调用。
4. 决策侧 `decisions.py:688` 只是 EXPAND 动作的前置校验（要求 region/frontier 非空），不参与打分；本轮无 EXPAND。

### 7.2 运动

- `agent_harness/executor.py` / `motion_wiring.py` / `m2b/motion/astar.py` 的输入是 `CameraPoseGoal` 与 action 的 pose 字段；`grep region` 在 `m2b/` 下命中 0 处（本审计全仓 grep 结果中 region 只出现在 `agent_harness/`）。
- 即使 region id 全空/全错，`SELECT_VIEW` 的姿态推导链（target point → camera → base → IK/A*）不读 region。B2 实际 216 条 region 与 smokeB 的 0 条 region 两 run 的运动失败率无差异（0 失败步），可作旁证。

### 7.3 落盘与版本

- 新字段是**新增**（`canonical_patch_id` / `source_id` / `grid_tag`），不改 `patch_id` 键 → `world/snapshot.py`、`versions/*.json`、`decisions/*.json` 的既有消费者零改动。
- `PATCH_SCHEMA_VERSION` 从 `"patch-1"` 升到 `"patch-2"` 会影响 `SurfacePatchIndex.as_dict/from_dict` 的兼容校验（`patches.py:460,477-479`），故本轮建议**先只加字段、暂不升 schema**；等 D1.1-B 迁移时一次性升版并重放基线。
- `logical_target_key` / `payload_signature`（`versioning/pool.py:92-140`）已含 patch/region 列表：换成 canonical id 会改变这些哈希 → **必须一次性重放同一批 run 对拍**，否则 revision 表会出现"全量 collision"的假象。这条是迁移的主要成本，不是风险。

### 7.4 Experience Ledger

`agent_harness/experience_ledger.py:427-449` 在冻结 schema 下明确把 region 字段丢空（`maxItems: 0`）。因此本轮 region 缺陷既不影响 Ledger 内容，也意味着**即便修好 region 绑定，Ledger 仍然拿不到 region**——如果 D1.1 的目标是"可追溯身份"，需要同时裁定 Ledger schema 是否解冻（P1-1 遗留）。

---

## 8 风险、开放问题与建议的后续动作

| 风险 / 缺口 | 影响 | 建议动作 | 优先级 |
|---|---|---|---|
| patch id 不含栅格标定，pad/lo 改动使 id 不可比 | 跨 run/跨配置的 trace 会误配 | 落地 `pch2_<grid_tag>_...`，`grid_tag` 写入 sidecar/snapshot metadata | P0 |
| cell 用 float 除法，npz 重放少 6/53 个 patch | 离线复算与在线不一致 | 改用整数纳米式 `(2*ijk+1)*Res_nm//(2*Patch_nm)`；`voxel_resolution_m` 改存 `res_nm` 整数或声明值 | P0 |
| `_region_patch_map` 100% unmapped（方法当下标） | region→patch 索引从未生效 | 修 `scan_loop_v2.py:972` 为 `grid.region_ids()[index]`（一行） | P0（D1.1-B） |
| `grid.assign` 静默 clip | 越界候选绑错扇区且不可诊断 | 加 `clip=False` 严格模式或返回 sentinel，`_annotate_candidate_regions` 捕获并记 UNMAPPED | P1 |
| 快照只发布 24/53 patch | 名称解析最多覆盖 45% | 增加 `patch_page`/按需查询，或明确"名称解析不支持截断集" | P1 |
| `#N` 后缀是到达顺序 | 同 id 指向不同方向，revision 表碰撞 | candidate id 加 `dirhash6`（§6.5） | P1 |
| Ledger 冻结 schema 丢弃 region | 修好绑定也无法入账 | 裁定是否解冻（与 P1-1 一并） | P2 |
| step0 无 checkpoint v1 | 1/12 步无法重放 | 记录侧补首版本 checkpoint（D1.2 数据面） | P2 |

**开放问题（需人工裁定）**

1. `patch_size_m` 是否随 map `res` 变化而重标定？目前 `res=0.02` 与 `patch=0.15` 是 2:15 的有理关系（正是 float 陷阱的根源）；若未来 res 改 0.01/0.04，`grid_tag` 会随之变化，历史 id 需要保留 tag 才能解析。
2. canonical id 的权威来源：`PatchRecord.cell`（已存在）还是从 `centroid` 反算？建议**只用 `cell`**，`centroid` 仅作显示；两者在空 patch（质心=cell 中心，`patches.py:423-424`）时才会重合，用质心反算会引入"数据依赖"的歧义。
3. 是否把 region 也纳入 canonical 体系（`reg2_<bbox_tag>_<xi>_<sector>`）？region bbox 依赖首帧数据，若要跨 run 可比，必须改成固定 bbox（例如机身 GT 包围盒）而不是观测 bbox —— 这是策略语义变更，超出 D1.1 范围。

---

## 附录 A · 复现脚本（只读，stdin 执行，不落盘）

```powershell
cd D:\isaac\embodied_ai
$py = 'D:\isaac\sim62\Scripts\python.exe'
@'
import numpy as np
from types import SimpleNamespace
from pathlib import Path
from agent_harness.evidence.patches import SurfacePatchIndex

EPISODE = Path(r"runs/m3_2_2/scan_session/run_stageC_r5_2_12step_20261122_135234/"
               r"stageC_r5_2_12step_20261122_135234")
TAGDIR  = next((EPISODE / "maps").iterdir())        # maps/<tag>，tag 带 run 指纹后缀
LO, RES, DIMS = np.array([-2.0, -1.5, -0.4]), 0.02, (200, 150, 90)

def load_map(target_version):
    """checkpoint(v2/v5/v10) 全量 + 其间每版 delta，逐步对齐到 target_version。"""
    base, state, dirs, done = TAGDIR / "target", None, None, None
    for v in range(2, target_version + 1):
        d = np.load(base / f"target_v{v:06d}.npz")
        if "state" in d.files:                      # checkpoint：整份替换
            state, dirs, done = d["state"], d["dirs"], d["done"]
        else:                                       # delta：按 idx 打补丁
            state = state.copy(); state[d["state_idx"]] = d["state_val"]
            dirs  = dirs.copy();  dirs[d["dirs_idx"]]   = d["dirs_val"]
            done  = done.copy();  done[d["done_idx"]]   = d["done_val"]
    return SimpleNamespace(state=state, dirs=dirs, done=done, lo=LO, res=RES,
                           n=int(np.prod(DIMS)), dims=DIMS)

def cell_of(centroid):
    return tuple(int(v) for v in np.floor((np.asarray(centroid) - LO) / 0.15).astype(int))

idx  = SurfacePatchIndex.from_map(load_map(13))
recs = idx.records()
bad  = sum(cell_of(r.centroid_world_m) != tuple(int(v) for v in r.cell) for r in recs)
print("tag:", TAGDIR.name, "| patches:", len(recs), "| badcell:", bad)
print("first:", recs[0].patch_id, tuple(int(v) for v in recs[0].cell), recs[0].voxel_count)
# 本轮实测输出：patches: 53 | badcell: 0 | first: p_10_10_6 (10, 10, 6) 87
'@ | & $py -
```

复现注意三点（都踩过）：

1. `TAGDIR` 必须从 `maps/` 目录枚举：tag = `<label>_<8 位指纹>`，不是 episode label 本身。
2. `res` 必须显式传 `0.02`（声明值）；若从 npz 读 `res` 会拿到 float32，patch 数从 53 掉到 47（§2.2）。
3. checkpoint 只在部分版本存在（本 run 为 v2/v5/v10），delta 文件名是 `*_idx/*_val`，不能按 `state` 键取。

## 附录 B · 术语与既有文件位置速查

| 名称 | 位置 |
|---|---|
| patch 索引/记录 | `agent_harness/evidence/patches.py:103`（类）、`:406-438`（构建） |
| patch schema 常量 | `agent_harness/evidence/contracts.py:27,32` |
| 候选 id 生成 | `agent_harness/candidates.py:1068-1072`；去重 720-726；pool 996 |
| 候选 target 定义 | `agent_harness/candidates.py:840-929` |
| region 网格 | `agent_harness/regions.py:110-159`（freeze/assign）、223-232（fuselage） |
| region 冻结 bbox | `agent_harness/belief.py:529-551` |
| 候选→region 注解 | `agent_harness/scan_loop_v2.py:844-884` |
| region→patch 映射 | `agent_harness/scan_loop_v2.py:937-979`（972 行缺陷） |
| 在线闭环装配点 | `agent_harness/scan_loop_v2.py:1604-1690` |
| 身份键 | `agent_harness/versioning/pool.py:92-166` |
| 地图 spec | `m2b/mapping/voxel_map.py:120-129`；`m2b/platform/isaac_sim.py:394-396,782` |
| 配置 | `configs/m3_agent.yaml:80,98,106-107,159,164`；`_scratch/m3_2_2_on.yaml` 同 |
| D1 开关 | `scripts/run_m3_2_2_episode.py:97-98,508-509`（`--region-binding` / `--candidate-identity`） |
