# M3-2 批次 1 性能报告

> 环境：Windows 11，Python `D:\isaac\sim62\Scripts\python.exe` 3.12.10，NumPy 2.3.1，单进程 CPU（**不含 Isaac Sim、不含 GPU**）。
> 数据：真实 episode 6 帧，`map_res=0.020 m`，目标地图 1247 表面体素 / 32 patches（patch_size 0.15 m）。
> 计时口径：`EvidenceBuilder.build()` 墙钟；内存为地图数组估算 + `tracemalloc` 峰值。
> 复跑：`scripts/run_m3_2_evidence_experiment.py ... --label full_run3`（E8 段），或直接读 `runs/m3_2_evidence/full_run3/perf.json`。

---

## 1. 一句话结论

**每帧 58 ms、峰值额外内存 26.6 MB、缓存命中后单版本增量 ~20–30 ms**，相对 M2-B4 每步约 25 s 的物理推进可以忽略；代价主要来自**全图遍历**（边界比例、frontier 扫描），而不是 patch 记账；`map_res` 或体素数上升时耗时大致线性增长，`patch_size` 改大并不会更快。

---

## 2. 每帧分族耗时（6 帧均值）

| 阶段 | 均值 | 占比 |
| --- | ---: | ---: |
| completeness | 16.4 ms | 28% |
| reliability | 24.0 ms | 41% |
| exploration | 12.3 ms | 21% |
| assemble（合并/截断/指纹） | 3.4 ms | 6% |
| 其它（快照构造、审计并集） | ≈2.0 ms | 3% |
| **合计** | **58.1 ms** | 100% |
| 地图融合（对照，M2-B4 `VoxelMap.update`） | 4.32 ms | — |

读法：证据层 ~58 ms vs 融合 4.3 ms，约 13 倍；但扫描每步的真实大头是 Isaac 物理推进（约 25 s/步），所以证据层占单步 <0.3%。

---

## 3. 在线冒烟（Isaac headless，1 步）

| 项 | 值 |
| --- | ---: |
| 首版 build（含索引构建） | 92.3 ms |
| 其中 completeness | 44.9 ms |
| exploration | 20.9 ms |
| reliability | 15.2 ms |
| assemble | 6.8 ms |
| 快照指标值个数 | 512 |
| 地图数组内存 | 15.45 MB |
| trace 事件 | `EVIDENCE_COMPUTED × 2` |

在线首版比离线单帧贵（92 vs 58 ms）有两个原因：patch 索引首次 `from_map` 全量构建；1 步 episode 只有一帧历史，reliability 的路径分支不同。稳太后回到 ~60 ms 量级。

---

## 4. 增量缓存的经济性

| 指标 | 值 |
| --- | ---: |
| 6 帧总 patch 查找 | 32 次/版本 |
| 缓存命中 | 11 |
| 未命中 | 21 |
| 命中率 | 0.344 |
| touched patches（末版） | 10 / 32 |
| 缓存 vs 重算不一致 | **0**（逐 patch 指标 + 聚合全等） |

- 6 帧场景每帧新增表面有限（末帧 touched 10/32），命中率 1/3 是合理的；地图越稳、命中越高。
- 命中率低不代表缓存无效：单次 build 内同一 patch 若被两族共用走同一签名，也能省重复计算。
- 缓存是**精确签名**（`voxel_count, sum(obs_count), OR(dirs), sum(done)`），不是启发式；E2 已用 fresh builder 全量重算对照，0 处不一致。
- 缓存有界（`max_patches` 规模 + LRU 驱逐），长 episode 不会无限增长；驱逐计数在 `computation_cost.cache_evictions`。

典型成本：**冷启动版本 ~58–92 ms；热版本（少量 touched）~20–30 ms**。

---

## 5. 内存

| 项 | 值 | 口径 |
| --- | ---: | --- |
| 地图数组（state/dirs/done） | 9.37 MB | `n_voxels × (1+4+1) B`，180×130×70=1.638M 体素 |
| 版式化后的 2.7M 体素地图（参考） | 16.2 MB | 同上，2.7M × 6 B |
| 体素历史 5 个 int32 数组（参考） | ~57 MB | 2.7M × 5 × 4 B；**零拷贝 view**，非证据层额外分配 |
| 单次 build 峰值 Python 分配 | **26.6 MB** | `tracemalloc`，含中间布尔掩码/索引数组 |
| sidecar 单版本 JSON（32 patch） | ~120 KB | 只存指标，不含点云 |
| sidecar 单版本 JSON（256 patch 上限） | ~1 MB 量级 | 取决于指标数量 |

要点：
- 证据层**没有**第二套点云；`voxel_history` 是 belief 缓冲区的只读视图，不复制。
- 峰值 26.6 MB 主要来自 `boundary_mask` 的 6 次平移切片、frontier 的坐标展开、以及 reliability 的当前帧反投影；这些是**瞬时**数组，build 结束即释放。
- 长 episode 若 sidecar 每版都落盘（`persist_sidecar: true`），按 256 patch × 每步一版估算：100 步 ≈ 100 MB 量级；默认 `persist_sidecar: false`，演示/审计时再开。

---

## 6. 规模与粒度

| 变量 | 观察 | 解释 |
| --- | --- | --- |
| `patch_size` 0.15 → 0.30 m | 32 → 6 patches，但总耗时 58 → 77 ms **变慢** | 耗时由全图遍历主导；patch 变少后每 patch 体素数变多，PCA/边界计算更贵 |
| s / patch | 0.00181（fine） vs 0.01284（coarse） | 单 patch 成本随体素数上升，符合预期 |
| `max_patches` 256 | 只影响快照体积与截断，不影响计算 | 截断发生在 assemble 之后 |
| `map_res` 0.02 → 更细 | 体素数 ~(1/res)³ 增长，全图遍历线性于体素数 | 预计 0.01 m 时耗时约 ×4–8（未实测，仅据体素数推算，报告不冒充实测） |
| `max_frontiers` | 只截报告列表，不影响耗时与聚合 | 聚类本身仍扫全图 |

---

## 7. 性能瓶颈定位

1. **completeness 的 boundary fraction**：对 `state==SURFACE` 做 6 方向平移切片 + 邻居计数，全图扫描，O(n_voxels)。
2. **exploration 的 frontier 聚类**：`SURFACE ∧ !done` 与 `FREE ∧ UNKNOWN 邻居` 两张全图掩码 + 世界网格 bin 化，O(n_voxels) + O(cells log cells)。
3. **reliability 的逐 patch Python 循环**：每 patch 做历史采样（≤64 点 × ≤6 帧）与当前帧反投影；向量化在 patch 内，但 patch 间是 Python 循环，32 patch 尚可，256 patch 时会线性变慢。
4. **assemble**：merge + 截断 + 指纹，很轻（3.4 ms）。

优化路线（**本批不做**，留待需要时）：
- 把 boundary/frontier 的全图扫描合并为一次掩码遍历；
- reliability 的 patch 循环用 `np.add.reduceat` 批量化；
- 缓存加"只重算 touched patch 的族"跳过策略（现在已按签名跳过，但全图聚合仍每次重算）。

---

## 8. 成本模型（给后续批次做预算）

单帧证据成本近似：

```
T(frame) ≈ c_fullmap · n_voxels          # 边界 + frontier，约 30–40 ms / 1.6M 体素
         + c_rel · P · min(S, 64) · H    # P=patch 数, S=patch 体素, H=历史帧
         + c_cache · P                   # 签名查找，微秒级
```

- 6 帧 / 32 patch / 1.6M 体素：实测 58 ms，与模型同量级。
- 24 步全流程若每步一版：24 × 58 ms ≈ 1.4 s，相对整条 24 步扫描（约 10 分钟）可忽略。
- 若 `persist_sidecar: true`，额外磁盘 ≈ 每步 0.1–1 MB，建议只在演示/审计 episode 打开。

---

## 9. 已知限制

1. **CPU-only 计时**：不含 GPU；Isaac 在线冒烟的 92 ms 含首版索引，不代表稳态。
2. **只测了单 episode 的 6 帧**：未覆盖 24 步长 episode 的缓存长期行为、未覆盖多 episode 并发。
3. **未测极端地图**：如整间房 2.7M 体素、`patch_size 0.05 m`（预计 patch 数千、快照截断频繁）。
4. **未做内存 profiler 归因**：26.6 MB 峰值是 tracemalloc 总量，未按族拆分。
5. **缓存命中率依赖场景**：6 帧 0.344，不能外推到"长期扫描一定 > 0.5"。
6. **JSON 写盘未计入 58 ms**：`persist_sidecar` 的 IO 成本单独发生，实测单版本 <10 ms（未系统测）。

---

## 10. 复现

```bat
:: E8 性能段（含 perf.json 与 tracemalloc 峰值）
D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_evidence_experiment.py ^
    --episode runs\m2b4_episodes\m2b4_demo_20261116_001803 ^
    --label full_run3 --measure-memory

:: 只看 E8
D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_evidence_experiment.py ^
    --episode runs\m2b4_episodes\m2b4_demo_20261116_001803 ^
    --label perf_only --skip E1,E2,E3,E4,E5,E6,E7,E9

:: 在线单步（Isaac）
D:\isaac\sim62\Scripts\python.exe scripts\run_m3_agent_episode.py ^
    --policy fixed --max-steps 1 --label m3_2_smoke_evidence ^
    --harness-config runs\m3_2_evidence\_scratch\evidence_on.yaml
```
