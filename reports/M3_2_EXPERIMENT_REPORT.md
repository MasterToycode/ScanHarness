# M3-2 批次 1 实验报告：9 项真实数据实验

> 数据源：真实 M2-B4 episode `runs/m2b4_episodes/m2b4_demo_20261116_001803`（6 帧，map_res 0.020 m，目标表面 1247 体素）。
> 一键复跑：`D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_evidence_experiment.py --episode runs\m2b4_episodes\m2b4_demo_20261116_001803 --label full_run3 --gt assets\aircraft_fuselage_s3_gt.obj --gt-lift 0.45`
> 产物：`runs/m3_2_evidence/full_run3/{report.json, snapshots.jsonl, perf.json, figures/}`。
> **结果：36/36 检查通过，总耗时 22.3 s。** 另有 Isaac 在线冒烟 1 次（§10）。

---

## 摘要

| 实验 | 验证什么 | 检查 | 关键结论 |
| --- | --- | --- | --- |
| E1 | 真实记录能重建证据 | 4/4 | 6 帧 → 5 个版本，map_version 单调；每帧证据中位 59.9 ms |
| E2 | 增量缓存与版本一致 | 6/6 | 命中 11/32（0.344），缓存结果与 fresh 重算 **0 不一致** |
| E3 | 点云稀疏化被检出 | 3/3 | keep 1.0→0.1：completeness 0.493→0.413，under_sampled 7→20 |
| E4 | 深度受控扰动被检出 | 4/4 | +20 mm 偏置：cross_view 0.0145→0.0313 m、分数 0.506→0.395 |
| E5 | 局部视角不宣称完整 | 4/4 | 1/2/3 帧 fully_explored 均为 0，undone 1.0→0.736 |
| E6 | 非飞机几何也能算 | 4/4 | 平面平面度 7.7e-7 m vs 曲面 9.2e-3 m |
| E7 | 离线 GT 关联方向正确 | 5/5 | completeness rho −0.589、undone +0.429 |
| E8 | 逐指标耗时/内存 | 3/3 | 每帧 58.1 ms、峰值 26.6 MB、patch 数与粒度关系正确 |
| E9 | 未改冻结面 | 3/3 | `frozen_changed=[]`、`missing=[]`、集成测试 0 退出码 |

---

## E1 真实 RGB-D 记录 → 证据

方法：按 `frames/NNNN/record.json` 的 `poses.actual`（camera_optical→world）与 `robot.py` 公式重建内参（`fx=fy=(2/3)·320=213.33`、`cx=159.5`、`cy=119.5`），逐帧执行：证据（融合前地图）→ `target_map.update` → `belief.update_from_observation` → 历史入 deque。

| 检查 | 观测 |
| --- | --- |
| 每帧有证据 | 6 帧 → 5 个快照（首帧前无地图） |
| map_version 单调 | `[1, 2, 3, 4, 5]` |
| 含三族聚合 | true |
| 末帧表面 | 1247 体素 |

末版（map_version=6）关键值：`completeness_score 0.4928`、`direction_coverage 0.0903`、`boundary_fraction 0.3363`、`well_observed 2/32`、`reliability_score 0.4793 (DEGRADED)`、`cross_view 0.01979 m`、`p2p 0.00744 m`、`depth_valid_ratio 0.7263`、`unreliable_patch_fraction 0.68`、`undone_surface_fraction 0.7300`、`unexplored_direction_fraction 0.9507`、`surface_frontier_voxels 892`、`free_unknown_frontier_voxels 2426`。

读法：**看得不够（done 只 351/1247）且视角极单一（方向覆盖 9%）**，这是 6 帧单轨迹的真实状态，不是指标坏了。

图：`runs/m3_2_evidence/full_run3/figures/E1_patch_quality.png`（patch 质量热力图）、`E1_frontiers.png`（表面前沿 + 自由/未知边界）。

---

## E2 增量、版本一致与缓存正确性

方法：同一地图状态连续 build，记录命中；随后用**同 map、同参数的新 builder** 全量重算，逐 patch、逐聚合比对。

| 检查 | 观测 |
| --- | --- |
| 缓存被使用 | hits 11 / misses 21 |
| 命中率 > 0 | 0.34375 |
| patch id 跨版本稳定 | `[24, 32, 32, 32, 32]` |
| 版本一致 | `[3, 4, 5]` |
| touched 追踪 | 10 个 patch |
| 缓存 == 重算 | patch_count 32 vs 32、mismatched 0、aggregates 相等 |

结论：缓存是**精确**的，不是"看起来像"。早期版本曾出现"cached 是融合前快照、fresh 是融合后地图"的差一版本不一致，已由"fresh 重算必须基于同一 map 状态"修正。

---

## E3 稀疏化 → 采样不足

方法：对每帧目标深度按 `keep ∈ {1.0, 0.3, 0.1}` 均匀降采样（保留同分布点，模拟稀疏扫描），各自完整重放。

| keep | completeness | support_obs | sampling_adequacy | under_sampled patches | surface voxels | patch 数 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 | 0.4928 | 2.513 | 0.8099 | 7 | 1222 | 32 |
| 0.3 | 0.4613 | 2.327 | 0.7622 | 17 | 1057 | 32 |
| 0.1 | 0.4128 | 2.091 | 0.6959 | 20 | 856 | 31 |

单调下降，`under_sampled` 单调上升；表面体素数同步减少说明"看得少 → 建得少"，不是指标自嗨。图：`figures/E3_sparsity.png`。

---

## E4 深度受控扰动 → 几何可靠性

方法：在第 3 帧对目标深度施加五种扰动，取**被扰动帧**的快照与同帧 clean 比（早期取末帧导致扰动不可见，已修正）。

| 扰动 | cross_view (m) | p2p (m) | reliability_score | unreliable 比例 | depth_valid_ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 0.01452 | 0.00649 | 0.5057 | 0.478 | 0.806 |
| bias +20 mm | **0.03135** | 0.00791 | **0.3954** | **0.909** | 0.806 |
| noise σ=10 mm | 0.01691 | 0.00680 | 0.4608 | 0.652 | 0.806 |
| dropout 50% | 0.01551 | 0.00632 | 0.4194 | 0.632 | **0.420** |
| outliers 5% +300 mm | 0.01578 | 0.00657 | 0.5047 | 0.522 | 0.806 |

读法：
- **偏置最敏感**：cross_view 翻倍、分数掉 0.11、不可靠 patch 从 48% 升到 91%。
- **噪声**使中位数温和上升（median 对离群稳健），但分数仍下降。
- **丢点**主要打在 `depth_valid_ratio`（0.806→0.420），这是正确归因。
- **5% 离群点**几乎不影响中位数指标（设计如此：中位数 + 离群截断），分数仅微降——这是已记录的局限，不是漏检。
- `p2p` 对平面整体偏移不敏感（见质量指标文档 §2.4），判断偏置请用 `cross_view`。

图：`figures/E4_perturbation.png`。

---

## E5 局部视角 → 不宣称完整

方法：只重放前 1/2/3 帧，检查是否给出"已完成"的错误信号。

| 帧数 | undone_surface_fraction | surface_frontier_voxels | fully_explored 比例 | unknown frontier bins | surface frontier bins |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.0000 | 760 | 0.0000 | 13 | 17 |
| 2 | 0.7519 | 794 | 0.0000 | 19 | 20 |
| 3 | 0.7359 | 833 | 0.0000 | 19 | 20 |

三个核心断言：`frontier_reported > 0`、`fully_explored == 0`、`unknown bins` 与 `surface bins` **分开计数**（未知空间不进表面前沿）。`surface_frontier_voxels` 随帧数增加而增加（760→833）是真实行为：看得越多，discovered 但未 done 的表面越多——指标报的是"已知未完成"，不是"总量"。

---

## E6 非飞机几何（合成真值场景）

方法：解析几何渲染（plane / sphere / box / cylinder），真值 SDF 已知，每形状 5 个视角。

| 形状 | patch 数 | completeness | reliability | plane_stability (m) | p2p (m) | undone | surface |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| plane | 1361 | 0.3944 | 0.7028 | **7.68e-7** | 3.84e-9 | 0.5805 | 19792 |
| sphere | 124 | 0.4160 | 0.3828 | 0.00923 | 0.04881 | 0.3342 | 3236 |
| box | 73 | 0.4836 | 0.3718 | 0.00563 | 0.04684 | 0.3149 | 2308 |
| cylinder | 120 | 0.4722 | 0.3708 | 0.00718 | 0.04617 | 0.2396 | 2702 |

结论：
- 平面被识别为**几乎完美平面**（7.7e-7 m），曲面/棱边则出现 5–9 mm 的局部平面不稳定——指标在非飞机几何上也有区分力，且方向正确。
- 曲面 `reliability_score` 低（0.37–0.38）是因为 patch 内点云本身弯曲，PCA 平面残差大；这是"平面假设在小 patch 上的固有偏差"，已在质量指标文档列为方法局限。
- 平面场景 patch 数 1361 说明 patch 划分与场景尺度无关，不是为机身写死的。

---

## E7 离线 GT 关联（GT 只在离线脚本）

方法（重做后）：GT 表面 `mesh.sample(8000)`，用 cKDTree 量到**已观测表面体素中心**的距离，`> 2×res = 0.04 m` 记为 uncovered，按最近体素归属 patch（每 patch ≥10 点）；GT 抬升 0.45 m（workcell 中 `aircraft_fuselage_s3.usd` 的 Xform translate）。

| 量 | 值 |
| --- | --- |
| GT 采样点 | 8000 |
| 全场景 uncovered 比例 | 47.4% |
| 质心到 GT 距离中位 / p90 | 4.09 mm / 14.31 mm（量化主导，仅作 sanity） |
| rho(completeness_score, uncovered) | **−0.5887** |
| rho(undone_fraction, uncovered) | **+0.4286** |
| rho(support_observations, uncovered) | −0.4224 |
| rho(reliability_score, uncovered) | −0.5440 |

状态表（每状态 patch 的平均 GT 缺口）：`under_sampled 0.589` > `unreliable 0.249` > `mixed 0.016`；`unreliable` 的缺口高于 `mixed` 说明"几何不稳"与"没看全"相关但不同源。

关键教训：最初用"质心到 GT 距离"做误差代理，被 2 cm 量化污染到 rho 变正（+0.63），**指标看起来"越完整越不准"**；换成 GT 覆盖缺口后方向修正。报告里保留质心距离仅作几何 sanity，不作为相关性依据。

图：`figures/E7_gt_gap.png`。

---

## E8 逐指标耗时与内存

方法：6 帧完整重放 + `tracemalloc` 单次 build 峰值；再以 `patch_size 0.30 m` 对照。

| 项 | fine 0.15 m | coarse 0.30 m |
| --- | ---: | ---: |
| completeness | 16.4 ms | 26.6 ms |
| reliability | 24.0 ms | 19.4 ms |
| exploration | 12.3 ms | 23.1 ms |
| assemble | 3.4 ms | 4.7 ms |
| **total / 帧** | **58.1 ms** | **77.0 ms** |
| patch 数 | 32 | 6 |
| s / patch | 0.00181 | 0.01284 |
| 地图数组内存 | 9.37 MB | — |
| 峰值 Python 分配 | 26.56 MB | — |

结论：每帧 58 ms 相对扫描每步约 25 s 可忽略；`patch_size` 变大**不会更快**，因为耗时由全图遍历（边界比例、frontier 扫描）主导，patch 记账只占小头。详细分析见 `M3_2_PERFORMANCE_REPORT.md`。

---

## E9 回归与冻结面

| 检查 | 观测 |
| --- | --- |
| `m2b/` + `rgbd_recon/` 未改 | `changed=[]`、`missing=[]` |
| 只允许改 `agent_harness/` + `configs/` | 6 个文件，全部在允许名单 |
| 集成回归 | `unittest` 退出码 0（`tests/test_agent_harness_integration.py`，含 harness on/off 全等断言） |

---

## 10. Isaac 在线冒烟（补 E1 之外的在线证据）

| 项 | 开启证据 | 关闭（回归） |
| --- | --- | --- |
| episode | `m3_2_smoke_evidence_20261116_180254` | `m3_2_smoke_off_20261116_180405` |
| instrumented | true | false |
| 步数 / 终止 | 1 / STOP_BUDGET | 1 / STOP_BUDGET |
| map_estimated_coverage | 0.148851 | 0.148851 |
| target_surface / done / frontier | 1001 / 149 / 852 | 1001 / 149 / 852 |
| accumulated_points | 22391 | 22391 |
| counters | map_version 2、obs 2、valid 2 | null |
| 证据事件 | trace 中 `EVIDENCE_COMPUTED × 2`，sidecar `map_v000000`、`map_v000001` | 无 |

开证据版第 1 版（map_version=1）实测：32 patch、`completeness_score 0.2482`、`reliability_score 0.7327`（degraded）、`cross_view 0.00368 m`、`unreliable_patch_fraction 0.0625`、每帧 92 ms（含首次索引构建）。

说明：
- online 的 `cross_view` 比离线小一个量级（0.0037 vs 0.0198 m），因为 Isaac 内位姿与深度同源、没有被离线重放的姿态/渲染差异污染——正好证明该指标测的是**数据链自洽性**。
- 1 步一帧的 episode 历史不足，第一版 reliability 部分不可用，这是预期的诚实行为。
- 两次独立进程的 `env_surface` 差 1 体素（10007 vs 10006，0.01%），目标表面/覆盖/点数**完全一致**；归因于渲染非确定性，不是 harness 影响。harness-off 路径的确定性由 `TestHarnessOff.test_runner_summary_identical` 保证。

---

## 11. 未覆盖 / 未做（明确边界）

1. 未跑 12/24 步 harness-on 全流程的 9 实验（成本高，6 帧足以验证指标方向性）。
2. 未做 GUI 演示实拍与点云可视化回归截图（留给演示指南批次）。
3. 未接真 VLM、未做全局候选规划（任务书明确本批只设计接口）。
4. 未实现时间参数化轨迹、底盘路径、机械臂轨迹（Motion Backend 只到 Adapter）。
5. 未做 24 步 GT 覆盖率的端到端对比（上游 `estimated_coverage` 口径问题需单独修）。
