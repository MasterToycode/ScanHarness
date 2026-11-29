# 一页看懂：点云、体素、质量、VLM

先记一句话：**只有内存里的彩色点云是原始测量；长期落盘的“全局地图”是体素数组；VLM 拿到的是摘要。** 三者不是同一份数据的三种叫法。

## 1. 点云是不是原始数据

是。来源与形态：

- 内存：`simulator._points` 是 `float32[N,3]` 世界坐标（米），`_colors` 是 `uint8[N,3]` RGB。每个有效目标帧把反投影点直接 `concatenate` 追加，没有降采样、没有 ICP、没有体素化。
- 真实例子（`runs/m4_2_2a/.../step_0000/sensor/observation.npz` 的第 1 个有效像素）：
  - 像素 `(u=65, v=82)`，深度 `1.3837886 m`，RGB `(218,217,217)`
  - 光学系点 `(-0.612975, -0.243244, 1.383789)`
  - 世界系点 `(-0.857761, 0.018407, 0.620067)`
- 该 3 步会话第 0 步共 **14,907 点**：xyz 178,884 B + RGB 44,721 B ≈ **218 KiB**。

落盘边界（关键）：

- 每视角 PLY：`save_views=True` 时写 `pointcloud_world_fk.ply` 和 `pointcloud_camera.ply`。
- 录制开启时：每步 `reconstruction/clouds.npz` 可含当步 `world_points` / `camera_points`。
- `PersistentMemory` 的 L2 **不保存这份全局彩色点云**；它保存体素图和 belief。所以“全局原始点云”没有作为一个长期文件存在。

## 2. 为什么还要体素地图

点云回答“哪里有一个测量点”；体素回答“这个 2 cm 格子是未知、空的、还是表面”，后者才能做下一步决策：

1. 三态 `UNKNOWN=0 / FREE=1 / SURFACE=2`：点云没有“未看过”和“看空了”的概念，体素有。
2. 每格 26 位方向掩码 + `done`：回答“这个表面是否从足够多方向看过”，不需要 GT。
3. 邻域、frontier、占据、A* 障碍查询都以格子为单位，比百万点 KD-tree 更直接。
4. 体积有上界，不随帧数无限增长。

真实尺寸：`dims=[200,150,90]` → 2,700,000 格；`state u8 + dirs u32 + done u8` = 6 B/格 ≈ **15.45 MiB**。第 0 步只有 760 个 SURFACE、1,753 个 FREE。所以它现在比 218 KiB 的点云大得多，**价值是语义和可查询，不是压缩**。代价是 2 cm 量化，格心不等于原始测量点。

### 每个格子具体存什么

三个同长一维数组，靠 `flat = ix·(ny·nz) + iy·nz + iz` 对应空间：

| 数组 | dtype | 每格含义 |
|---|---|---|
| `state` | `uint8` | `0 UNKNOWN` / `1 FREE` / `2 SURFACE` |
| `dirs` | `uint32` | 低 26 位是观测方向位集；高位不用 |
| `done` | `uint8` | `0/1`，是否已有至少 2 个夹角 >35° 的观测方向 |

真实记录（`map_after.npz`，第 0 步，点 `(-0.8578, 0.0184, 0.6201)`）：

- 格子 `ijk=[57,75,51]`，`flat=776301`，格心 `(-0.85, 0.01, 0.63)`
- `state=2`，`dirs=2097152=2²¹`，即只置了第 21 位；`done=0`
- 相机光心在 `(0.564, -0.542, 0.740)`，从格心指向相机的方向量化为 `(+1,0,0)`，正好是第 21 个方向。
- 同一张图里 1,306 个 SURFACE 格中，1,244 个只有 1 个方向（`done=0`），62 个有 2 个方向（`done=1`）。例如 `dirs=2359296=2²¹+2¹⁸`，两位分别是 `(+1,0,0)` 和 `(+1,-1,0)`，夹角 45°>35°，所以 `done=1`。

### 为什么是 26 个方向

26 = 3×3×3 邻域减掉中心。方向按 `(i,j,k)` 字典序排：`(-1,-1,-1)` 是 bit 0，`(0,0,1)` 是 bit 13，`(1,1,1)` 是 bit 25。每次 SURFACE 命中时，算“格心 → 相机光心”的单位向量，与 26 个单位方向点乘，取最大者的位。

这是**量化**：同半个空间里的两个相机可能落到同一位，所以 26 位会低估真实方向多样性。`min_dirs=2` 且夹角 >35° 是下限，不是精确视角数。

### 三态到底什么意思

- `UNKNOWN`：没有任何深度射线经过它。**不是“空”，是“没信息”**；被机身挡住的背面就是 UNKNOWN。
- `FREE`：一条有效深度射线在打到表面前穿过了它。实现上每 4 个像素取样，沿射线从 5 cm 到测距的 95% 取 10 个点，只把原本 UNKNOWN 的格子改成 FREE，不覆盖 SURFACE。
- `SURFACE`：至少一个有效深度像素反投影落到这个格子。

`VoxelMap` 里的 `frontier` 严格是 `SURFACE 且 done=0`（已发现但没看够），**不是**“挨着 UNKNOWN 的表面”。证据层另算 `free_unknown_frontier`：6 邻域里挨着 UNKNOWN 的 FREE 格。两处不要混。

## 3. 完整性怎么算，精确性怎么算

两条完全不同的路。别把在线分数叫“准确率”。

### 在线（没有 GT，只能算证据）

- `done`：一个 SURFACE 格至少被 **2 个夹角大于 35°** 的观测方向命中。
- `direction_coverage = popcount(OR(26 位方向掩码)) / 26`
- `sampling_adequacy = clip(实际样本数 / (2000 × 面积_m²), 0, 1)`；没有逐 patch 样本数时退化为 `clip(平均观测次数 / 目标次数,0,1)`，并标 `DEGRADED`。
- `boundary_fraction`：6 个面邻居中 SURFACE 少于 **4** 个的格占比。
- `completeness_score = 0.4·direction_coverage + 0.4·sampling_adequacy + 0.2·(1 − boundary_fraction)`

算例（假设值，演示算术）：方向覆盖 10/26=0.3846，采样充分度 0.5，边界比例 0.25 → `0.4×0.3846 + 0.4×0.5 + 0.2×0.75 = 0.5038`。

这不是准确率。M4-2.2B 的离线回放里，该分数与 GT patch 误差的秩相关约 **−0.18**，关联很弱；不能拿它宣称“质量评估已解决”。

### 离线（有 GT，才谈精度）

- GT 网格按面积采 **8,000** 点。
- `Recall@τ = GT 采样点到最近重建点距离 ≤ τ 的比例`。
- `Precision@τ = 重建点到最近 GT 三角面距离 ≤ τ 的比例`（是三角面，不是最近 GT 采样点）。
- `F1 = 2PR/(P+R)`；空重建时 P/R/F1 记 `None`，不填 0。
- `Chamfer L1 = ½(平均 GT→重建 + 平均重建→GT)`；L2 用距离平方，单位 m²。

真实报告（Batch 2.1 arm A，预算 12 步、运行 10 步、地图帧 8）：2 cm 下 `Recall 0.87225`、`Precision 0.85860`、`F1 0.86537`；`Chamfer L1 12.46 mm`、`L2 0.0003071 m²`。GT 与仿真 USD 同源，**不能当独立真实传感器精度**。

## 4. 到底存了什么文件

| 文件 | 实际数组/字段 |
|---|---|
| `sensor/observation.npz` | `depth f32[240,320]`、`rgb u8[240,320,3]`、`target_mask bool[240,320]`、`intrinsics f64[6]=[fx,fy,cx,cy,w,h]`、`pose_actual/pose_mapping f64[4,4]` |
| `reconstruction/map_before.npz` | `dims i32[3]`、`lo f64[3]`、`res f64[1]`、`state u8[2700000]`、`dirs u32[2700000]`、`done u8[2700000]` + belief 计数 |
| `reconstruction/delta.npz` | 变化的 flat 索引 + 每字段 before/after，不是整图复制 |
| `reconstruction/clouds.npz` | 可选：当步 `world_points f32[N,3]`、`camera_points` |
| `snapshots/snap_000_map0001.json` | 464,520 B / 14,613 行摘要，不是全图 |
| `agent_memory/maps/map_vNNNNNN/` | `summary.json` + 体素数组导出（目标图 + belief），仍不是彩色点云 |

## 5. 给 VLM 的是摘要吗

是，而且必须是有界摘要：

- 完整 snapshot：**464 KB / 14,613 行**。
- 实际序列化上下文：**40,161 B / 1,383 行**，约为完整快照的 8.6%。
- 该次请求：`prompt_tokens=22,654`（含 5 张 PNG），`completion_tokens=1,994`。
- 文本只含：四版本与 ID、预算、目标/环境计数、最差 8 个 patch、已观测/未知各 10 个 region、最多 14 个候选、6 条历史、60 个可引用证据 ID。没有 depth 数组、没有百万点。
- 另有 10 个只读工具可下钻，例如 `get_local_surface` 最多返回 400 个格心点。

为什么：模型无法直接消费百万 float；一次决策只需要 ID、聚合量和候选列表；服务器必须能按 ID 校验引用；图片补空间感。代价是模型看不到原始细节，只能靠工具补查。

**该真实样例的坑**：保存的 `pointcloud_views.png` 实际标着 `no_points`，尽管 JSON 写着 14,907 点。所以那一次调用并没有从这张图看到点云形状。摘要里“有点”不等于模型“看见了点”。

## 对应源码

- 追加点云：`m2b/platform/isaac_sim.py:646-705`
- 体素三态与方向位：`m2b/mapping/voxel_map.py:112-178`
- belief 导出：`agent_harness/belief.py:713`
- 完整度公式：`agent_harness/evidence/completeness.py:11-49`
- GT 评价：`offline_eval/metrics.py:326-354`
- VLM 上下文：`agent_harness/vlm_live.py:1062-1195`
