# M4-2.2B + M4-2.2C — 最终报告

- 范围：Observation Quality Estimator（B）与 Multi-resolution Reconstruction（C），按 m06845 连续执行。
- 结论先行：B 的 sensor/geometric/predicted 三层**可用**，reliability 作为误差预测器**未通过验证**；
  C 的 coarse+fine 在**同等精度下内存减半**，但自适应分配的覆盖代价极大、在线闭环**未接**。
  以下按"已实现 / 已测试 / 已在 Isaac 运行 / 实验验证 / 未验证"逐项标注，不含推断性结论。

## 1. 交付物

### 1.1 代码

| 类别 | 文件 | 行数 | 状态 |
|---|---|---|---|
| B 契约 | `agent_harness/quality/contracts.py` | 412 | 已实现 / 已测试 |
| B sensor | `quality/sensor.py` | 205 | 已实现 / 已测试 |
| B geometric | `quality/geometric.py` | 431 | 已实现 / 已测试 |
| B cross-view | `quality/crossview.py` | 447 | 已实现 / 已测试 |
| B reliability | `quality/reliability.py` | 633 | 已实现 / 已测试 |
| B predicted | `quality/predicted.py` | 690 | 已实现 / 已测试 |
| B pipeline | `quality/pipeline.py` | 430 | 已实现 / 已测试 |
| C contracts | `agent_harness/multires/contracts.py` | 280 | 已实现 / 已测试 |
| C grid | `multires/grid.py` | 225 | 已实现 / 已测试 |
| C map | `multires/map.py` | 1133 | 已实现 / 已测试 |
| C adaptive | `multires/adaptive.py` | 262 | 已实现 / 已测试 |
| B 实验 | `scripts/run_m4_2_2b_quality_experiment.py` + `render_m4_2_2b.py` | 560 + 190 | 已跑 |
| C 分辨率 | `scripts/run_m4_2_2c_resolution_experiment.py` | 567 | 已跑 |
| C 组合 | `scripts/run_m4_2_2c_multires_experiment.py` | 430 | 已跑 |
| C 可视化 | `scripts/render_m4_2_2c.py` | 250 | 已跑 |

### 1.2 文档（9 份）

1. `M4_2_2BC_INTERFACE_AUDIT.md`（Phase 0 汇总；子审计 3 份在 `docs/M4_2_2b_audit/`）
2. `M4_2_2B_OBSERVATION_QUALITY_DESIGN.md`
3. `M4_2_2B_IMPLEMENTATION_REPORT.md`
4. `M4_2_2B_EXPERIMENT_REPORT.md`
5. `M4_2_2B_PERFORMANCE_REPORT.md`
6. `M4_2_2C_MULTIRESOLUTION_DESIGN.md`
7. `M4_2_2C_IMPLEMENTATION_REPORT.md`
8. `M4_2_2C_EXPERIMENT_REPORT.md`
9. 本文件

### 1.3 产物

- B：`runs/m4_2_2b/quality/run6/{report.json, figures/*.png}`（6 episodes / 34 帧 / 204 patch / 144 候选）
- C 分辨率：`runs/m4_2_2c/resolution/{res_run1,res_isaac3_4f}/`
- C 组合：`runs/m4_2_2c/c_run2/{report.json, multires_roundtrip.npz}`
- C 图/PLY：`runs/m4_2_2c/render/{figures/*.png, multires_coarse_fine.ply}`
- 测试：`tests/test_m4_2_2b_*.py`（6 文件 120 例）、`tests/test_m4_2_2c_*.py`（2 文件 50 例）

## 2. 四态表

| 能力 | 已实现 | 已测试 | 已在 Isaac 运行 | 实验验证 |
|---|---|---|---|---|
| Sensor quality 分项计数 | ✅ | ✅ 20 例 | ✅（B 实验用真实帧） | ✅ 能解释无效帧原因 |
| Geometric quality（密度/入射/PCA） | ✅ | ✅ 20 例 | ✅ | ✅ 与合成平面/球冠一致 |
| Cross-view residual / 独立视角 | ✅ | ✅ 30 例 | ✅ | ⚠️ 与 GT 误差 ρ=0.10，弱 |
| Reliability memory（5 态 + score） | ✅ | ✅ 37 例 | ✅ | ❌ 与 GT 误差 ρ=−0.18，三态不可分 |
| Predicted candidate quality | ✅ | ✅ 21 例 | ✅（B4 候选为合成） | ✅ 可见面积 ρ=0.83 |
| 质量层接入 Harness/Snapshot | ✅ | ✅ 2 例集成 | ✅（quality-on 与 off 融合一致） | ⚠️ 只在离线回放，未在在线策略消费 |
| 质量层默认关闭零行为变化 | ✅ | ✅ | — | ✅ 逐值相等 |
| Coarse+fine 地图 | ✅ | ✅ 34 例 | ❌（未接入在线） | ✅ 同等精度下内存 −49% |
| 自适应 fine 分配 | ✅ | ✅ | ❌ | ⚠️ 覆盖代价大（ceiling 21%） |
| C0–C2 在线对照 | ❌ | ❌ | ❌ | ❌ |
| Session/StepRecorder 持久化 multires | ❌ | ❌ | ❌ | ❌ |
| 噪声/位姿误差下 multires 稳定性 | ❌ | ❌ | ❌ | ❌ |

## 3. 关键结论（含否定结果）

1. **质量层的可信部分**：sensor 分项计数、geometric 指标、predicted 可见性（ρ=0.83）都有实证支持，
   可以进 Snapshot 供策略查看。
2. **reliability 未被验证**：score 与 GT patch 误差 |ρ|=0.18，SUPPORTED/INCONSISTENT 中位误差
   7.97 vs 8.11 mm 不可分；cross-view p90 与误差 ρ=0.10。原因：2 cm 体素量化主导，p2p 在测体素化
   一致性而非真实偏差。**因此 C 的分配不引用 reliability**。
3. **C1 的真实收益是内存**：同精度下 24.20 → 12.37 MiB（−49%），融合 8.26 → 3.40 ms/帧；代价是
   粗层不能当几何（8 cm 中心在 2 cm 容差下几乎全 miss）。
4. **C2 的失败是覆盖**：64 粗格只覆盖 21% GT → recall 0.84→0.23，precision 几乎不变。评价自适应
   策略必须同时看 `allocated_fraction` / ceiling，否则会把覆盖不足误读成质量下降。
5. **2 cm 是当前场景的信息上限附近**：分辨率 2 cm→1 cm，recall@2cm 基本不变（0.838→0.841），
   内存 ×8、耗时 ×5。M4-2.1 的"融合后 7 mm 地板"不是靠细化分辨率能解决的，瓶颈在深度噪声/视角
   覆盖/一致性。
6. **F0 三处断管已修**：候选 prior 字段、Snapshot 兼容键、quality-aware 排序被重排覆盖。修复后
   `MockGlobalAgent` 的排序不再退化为 candidate_id 字典序；M4-2 旧数据不重跑，结论以新实验为准。

## 4. 冻结与回归

- `m2b/**`、`rgbd_recon/**` 本轮修改文件数 **0**（mtime 核对）。
- 全量 `Ran 1004 tests in ~76–83 s` OK（954 基线 + 50 新）。
- 质量层与 multires 默认 `enabled:false`；关闭时 plugins 返回 None，Harness 不 import。
- 旧 Session 未改动（只读）。

## 5. 已知问题

- B 的逐帧质量 report 不落盘（只在内存）；Session 集成未做。
- reliability 的 per-patch cross-view 用帧级 p90 代理；独立视角阈值（0.10 m / 15°）是工程先验。
- predicted 的可见面积无遮挡模型，高值端饱和。
- C 的粗层中心不可当表面点；`memory_bytes()` 只算数组，不含 Python 开销。
- C0–C2 **策略级**在线实验未做；C1 已作为被动 mirror 在真实 Isaac 12 步流上跑通（中位 3.7 ms/帧、9.82 MiB、npz 115.6 KB，见 C 实验报告 §6），不参与决策。multires 持久化到 Session、噪声/位姿稳定性实验均未做。

## 6. 下一步（按优先级）

1. 把质量摘要与 multires 摘要写入 StepRecorder/Session（登记 `sections` 防 orphan），否则在线轨迹
   无法复算；
2. C1 接入在线闭环（固定 full-surface fine 预算），验证不破坏 M2-B4 运动与 StopGuard；
3. 自适应分配预算改为按 surface cell 比例，并把 `allocated_fraction` 纳入 StopGuard 证据；
4. 重新标定 reliability 阈值（用离线 GT 分位）或改用真正的冗余信号（同 patch 多帧残差分布）；
5. 再做 C0–C2 在线对照与多种子复现，在此之前不宣称自适应分辨率有效。
