# M4-2.2C — Multi-resolution Reconstruction 设计

- 目标：在**不替换现有 Target Map / 融合核心**的前提下，增加一层"粗全局 + 细局部"的可选表示，
  用同一份观测支撑更大范围、更快查询，并让"哪里有细节"由证据决定而不是全图统一分辨率。
- 状态：核心模块与离线分辨率实验随本批次交付；在线闭环（策略真正按 multires 选点）**未做**。
- 冻结：`m2b/**`、`rgbd_recon/**`、RGB-D 反投影、`VoxelMap.update`、FK/IK、A*/底盘/机械臂、
  MotionBackend、`ScanDecisionV2` 与 Validator 语义，本批次均未修改。

## 1. 问题与量化边界

M4-2.1 的 E3 实验给出了清晰的下界：**同一批帧、同一 pose，只要开始体素化融合，误差就从单帧
2.06 mm 跳到 6.70 mm**（2 cm 体素），12 帧后 7.37 mm / p90 17.86 mm。体素中心与真实表面的
距离上限是半对角线 `sqrt(3)·r/2`（r=0.02 → 17.3 mm）；RMS 若假设表面在体素内均匀分布则为
`r/2`（10 mm），但这是**理论模型，不是实测误差**，报告里不得混用。

因此多分辨率不是"把 r 改小"这么简单：
1. 全图 r/2 会让体素数 ×8、内存 ×8、查询变慢；
2. 真正的收益来自**只在需要的地方细化**，并且要能证明细化区域的误差确实更低；
3. 粗层必须保留 UNKNOWN / FREE / OBSERVED 语义，不能把未知压成自由。

## 2. 架构

```
                  ┌──────────────────────────────┐
observations ───► │ MultiResolutionMap           │
 (points_world)   │  coarse layer  (r_c=0.08 m)  │──► query_global_region / unknown_frontiers
                  │  fine layer    (r_f=0.02 m)  │──► query_local_surface
                  │  reliability / unknown 视图  │──► query_reliability（转发，不重算）
                  └──────────┬───────────────────┘
                             │ allocate_fine_regions(complexity, boundary, unknown proximity)
                             ▼
                  fine region set（每条带 reason）
```

- **现有 `VoxelMap` 仍是兼容基线与对照**；multires 是并列的表示层，可单独关闭（默认 `enabled:false`）。
- 世界系与 `VoxelMap` 相同（`lo` 由 bounds 推导，`centre = lo + (ijk+0.5)·res`）；粗层与细层
  共用同一 `lo`，因此粗格 `k` 覆盖的细格范围可由索引直接算出（`k = floor(i_f · r_f / r_c)` 的整数关系
  由 `coarse_res/fine_res` 为整数比保证）。
- 不复制点云：两层都只存体素状态与计数；原始点云仍在 `VoxelMap` / 观测记录里，multires 只引用。

## 3. 数据结构（`agent_harness/multires/contracts.py`）

`MULTIRES_SCHEMA_VERSION = "m4-2.2c.multires.1"`。

| 类型 | 字段 |
|---|---|
| `CoarseRegion` | `key(ix,iy,iz)`、`bounds_world_m`、`surface_voxels`、`free_voxels`、`unknown_voxels`、`observed_fraction`、`allocation ∈ {none, coarse_only, fine}`、`reason` |
| `FineRegion` | `key`、`bounds_world_m`、`surface_voxels`、`parent_coarse_key` |
| `MultiResSummary` | `coarse_res_m`、`fine_res_m`、`coarse_cells`、`fine_cells`、`allocated_regions`、`surface/free/unknown` 计数、`memory_bytes`、`map_version`、`evidence_version` |

`UNKNOWN` 永远是独立计数；`query_global_region` 的返回值里三者互斥且相加等于格内体素总数。

## 4. 分层与分配策略

### 4.1 粗层
`r_c = 0.08 m`（默认）：低内存、可全图查询；每个 coarse cell 记录 surface/free/unknown 计数，
`observed_fraction = (surface+free)/total`。**粗层只做汇总，不替代细层精度**：粗层中心不代表
真实表面点，报告与下游都不得把 coarse cell 中心当点云用。

### 4.2 细层
`r_f = 0.02 m`（与现有 Target Map 一致），**只在被分配的区域增长**：
- `integrate_observation(points_world, *, map_version, fine_allowed=None)`：粗层总是累计；细层只接受
  `fine_allowed=True` 的点（`None` 表示全量，用于离线对照与 C0 单分辨率基线）。
- 同一 `(layer, flat)` 重复点只计数一次，保证"同一观测不重复累计"。

### 4.3 分配（`allocate_fine_regions`）
评分 = `0.5·complexity + 0.3·boundary_fraction + 0.2·unknown_proximity`，其中
`complexity` 来自该 coarse cell 内表面体素的法向方差/曲率（由 Evidence patch 统计提供，缺则用
surface 计数归一化代理）；`boundary_fraction` 是"表面体素邻接 FREE/UNKNOWN"的比例；
`unknown_proximity` 是到最近 UNKNOWN cell 的距离反比。按分数取前 `max_fine_patches` 个。

**明确不使用 reliability score**。依据：M4-2.2B 实测 `score ↔ GT patch 误差` Spearman = −0.18，
且 SUPPORTED/INCONSISTENT/PROVISIONAL 三态误差中位 7.97/8.11/6.57 mm 几乎不可分；用它分配会把
"体素化噪声"当成"低可靠区"。reliability 只作为标注随查询返回，不参与分配。

禁止固定飞机纵段/方位分区；分配只看证据，不看资产先验。

## 5. 统一接口（契约冻结）

```python
integrate_observation(points_world, *, map_version, valid=True, patch_ids=None, fine_allowed=None) -> dict
query_global_region(bounds_or_key) -> CoarseRegion
query_local_surface(bounds, max_points=...) -> np.ndarray        # (N,3) 细层表面中心
query_unknown_frontiers(limit=64) -> list[CoarseRegion]          # FREE 邻 UNKNOWN
query_reliability(patch_id=None) -> dict | None                  # 转发 B 的可靠性快照
serialize() -> dict ; restore(payload) -> None
to_npz(path) / from_npz(path)                                    # 原子写
summary() -> MultiResSummary ; memory_bytes() -> int
```

约束：
- 粗层与细层同世界系、同 `lo`；`query_global_region` 返回的 bounds 与 key 可互相推导；
- 粗图**不得**覆盖细图（两层独立数组，写入互不删除）；
- `unknown_frontiers` 只从**粗层**取（细层只在局部，用它找全局 frontier 会偏）；
- 不以"对体素中心取平均"的方式宣称提精度；细层的价值是更高的空间分辨率，误差仍受
  `sqrt(3)·r_f/2` 上限约束。

## 6. 持久化

- 复用 `EpisodeMapStore` 的目录约定，新增 kind：`coarse_map.npz`、`fine_map.npz`、
  `multires_index.json`；不改 `MAP_STORE_SCHEMA_VERSION`。
- 数组：coarse 的 `keys(ijk)` + `counts(surface,free,unknown)`；fine 的 `keys` + `counts` +
  `parent_idx`。都用 `np.savez` 的确定性 zip（记录固定时间戳，保证同内容同字节）。
- `to_npz` 原子写（`tmp + os.replace`），失败不留半文件；`from_npz` 校验 schema 与 dims。
- 与 Session 集成时，新文件必须登记进 `step.json.sections`，否则 `SessionIntegrityValidator`
  会报 `orphan_file` → INCOMPLETE（M4-2.2A 的规则）。
- 旧 Session 只读，不覆盖、不迁移。

## 7. 实验设计

### 7.1 离线分辨率扫描（A 类：固定观测）
同一批帧、同一 pose、同一 bounds，只改分辨率 `r ∈ {0.08, 0.04, 0.02, 0.01}`：
- 指标：surface 体素数、recall/precision@{1,2,4} cm、F1@2cm、中位/p90 距离、chamfer、内存、
  融合耗时；
- 目的：给出"分辨率 → 精度/成本"的真实曲线，校准后续 adaptive 的收益预期；
- 注意：不同分辨率下 surface 体素数不可直接比较（体素化表面积不同），必须用 GT 采样率指标。

### 7.2 在线组合（B 类：完整扫描，本批次只到离线）
- C0：单分辨率 `VoxelMap`（基线，0.02 m）；
- C1：coarse + fine（fine 区域固定为"有表面的 coarse cell"，不做自适应）；
- C2：coarse + fine + 自适应分配（§4.3）。
- 同机器人、同初始位姿、同预算、同策略；在线部分若未跑，报告必须写"未执行"，不得用离线结果代替。

指标：P/R/F1@1/2cm、chamfer、p90、GT coverage、内存峰值、总存储、每帧融合/查询/Snapshot 耗时、总 wall。

## 8. 与 B 的接口

- multires 的 `query_reliability` 只转发 B 的快照；不重算、不复制 patch 统计。
- Snapshot 中可以出现 `multires_summary`（可选字段，版本化），但**不改九段顶层结构**；
  VLM 只看摘要（coarse/fine 规模、分配区域数、UNKNOWN/FREE 比例），不看体素。
- 质量层与 multires 都默认关闭；关闭时 `plugins` 返回 `None`，Harness 不 import。

## 9. 非目标与风险

非目标：替换现有地图/融合、ICP/SLAM、把 coarse 当点云、飞机专用分区、用 reliability 分配细区、
用质量分数做全局停止。

风险：
1. 粗层 0.08 m 对细长结构（机身 0.27 m 直径）会丢细节 → 只用于全局查询与 frontier，不用于精度评价；
2. 细层按区域增长会导致"边界处分辨率跳变" → 查询时标注 `allocation`，评价按 region 分层统计；
3. npz 往返后 `n_frames` 等元数据不完整（沿用 M4-2.2A 的 env npz 已知限制）→ 索引文件里显式存；
4. 离线 A 类结果不能外推为在线收益 → 报告分开写。
