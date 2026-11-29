# M4-2.2B — 性能报告

- 环境：Python 3.12.10（`D:\isaac\sim62`）、NumPy 2.3.1、SciPy 1.17.0、RTX 5070 Ti 16 GB
- 数据：真实 episode 帧（`agent_memory/episodes/.../observations/*`），地图 0.02 m 体素
- 默认配置（`QualityConfig()` + `patch_size_m=0.15`、`sample_stride=4`、`max_points=6000`、`k=16`、密度半径 0.05 m）

## 1. 单帧质量耗时

### 1.1 真实 run6（6 episodes / 34 帧，含逐 patch 统计）

| episode | 帧数 | 中位 / 帧 | p90 / 帧 | patch 数 |
|---|---|---|---|---|
| b21_a_share00 | 6 | 52.9 ms | — | 47 |
| b21_b_share30 | 4 | 53.8 ms | — | 49 |
| b21_b_share30(2) | 6 | 110.9 ms | — | 51 |
| b21_c_share55 | 6 | 108.9 ms | — | 51 |
| b21_c_share55(2) | 6 | 82.2 ms | — | 51 |
| b21_d_share80 | 6 | 144.9 ms | — | 52 |
| **合计/中位** | **34** | **95.6 ms** | **153.8 ms** | 204 样本 |

### 1.2 分阶段拆解（同 episode，3 帧；`patch_index=None`）

| 阶段 | 耗时（3 帧） | 说明 |
|---|---|---|
| sensor only | 4.2 / 18.2 / 4.5 ms | 像素级分项计数 + 分位，Python 循环是主因（`sample_stride` 不作用于 sensor） |
| + geometric | 39.4 / 106.1 / 55.7 ms | KD-tree + PCA 法向 + 入射角，**主要成本** |
| + cross-view | 40.3 / 106.0 / 57.9 ms | 历史表面 3.1k 体素时只 +1–2 ms；地图越大越贵 |
| + 逐 patch 统计 | 52.9–144.9 ms（run6） | 每 patch 一次子采样 + PCA，+10–40 ms |

**结论**：成本 ~80% 在几何层（点云子采样 + PCA）。默认 `max_points=6000 / k=16 / stride=4` 下，
单帧质量约为一次 `map.update`（~15 ms）的 3–8 倍；开启质量层会把每步 wall 时间推高 ~0.1 s，
相对 Isaac 运动（每步数十秒）占比不大，但**纯离线重放**时是主要开销。

## 2. 内存

| 项 | 实测 | 备注 |
|---|---|---|
| 单帧 report（Python 对象） | ~1–3 MB（峰值，含中间点云数组） | 不落盘，只保留 `harness.last_quality` |
| reliability memory（JSON） | 12.4–16.7 KB / episode（29–39 patch） | 每 patch ~430 B，随 patch 数线性 |
| 6 episode 合计 | 86,963 B | 不含索引/元数据 |
| 子采样点数组 | `max_points=6000` → 6000×3 float64 ≈ 144 KB | 逐帧临时 |
| KD-tree（6000 点） | ~0.5 MB 峰值 | 逐帧重建，不缓存 |

无累积型内存增长：report 每帧替换，reliability 只增 patch 字典条目。

## 3. 与基线的对比

- 关闭质量层：`plugins` 返回 `None`，Harness 不 import `quality`，`_compute_quality` 不执行 →
  与 M4-2.2A 基线逐值一致（集成测试 `test_m4_2_2b_integration.py` 断言 `update.accepted`、
  `map_version`、`map_summary`、`n_surface` 完全相同）。
- 开启质量层：融合结果不变（质量层只读地图），但 `harness.last_quality` 与 reliability 有增量写。

## 4. 可优化项（按收益排序）

1. **缓存地图 KD-tree**：历史表面在同一步内不变，跨帧可复用到 `map_version` 变化为止；
   预计 cross-view 从 O(n log n) 降到 O(log n) 查询。
2. **降低 `max_points` / 增大 `stride`**：几何耗时为点数线性；`max_points=3000` 可减半，但密度/
   入射角方差变大（需重新标定阈值）。
3. **PCA 批量向量化**：当前逐点 `np.linalg.eigh(3×3)`，可用批量 `eigh` 或 `np.linalg.svd` 一次性算。
4. **逐 patch 统计改为按 patch 聚合的子采样**（现在是每 patch 再采样一次）。
5. **sensor 分项计数向量化**：把布尔掩码的多次 `np.count_nonzero` 合并为一次分类。

## 5. 压力与边界

- 2.7 M 体素地图（0.02 m）下 `map_surface` 提取 ~20–25 ms/次（审计实测），是 cross-view 的
  上界成本；本报告 run6 地图只 2.6k–3.3k surface 体素。
- 34 帧、6 episode 的批处理总质量耗时 ≈ 3.2 s（34×95.6 ms），相对实验总时长可忽略。
- 未做并发/多进程压测；未测 GPU。

## 6. 结论

质量层在**默认配置**下是"可接受的离线成本、偏高的在线成本"：单帧 ~96 ms 中位、
~154 ms p90。若要在在线闭环默认开启，建议先做 §4 的 1+3（缓存树 + 批量 PCA），
目标 <40 ms/帧；在此之前保持默认关闭。
