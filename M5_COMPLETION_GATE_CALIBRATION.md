# M5 Completion Gate v2 — 证据、阈值与校准状态

日期：2026-11-23。模块：`agent_harness/completion_gate_v2.py`（`m5.completion.v2`）。

## 1. 结论先行

- Gate v2 已实现五类证据并接入 loop，**能正确拒绝所有当前 episode 的 COMPLETE**；没有出现“预算/失败被当完成”。
- 但**没有任何一条真实 episode 触发 COMPLETE**，因此本文件**不能**声称“COMPLETE 准确性已校准”。
  23 个阈值目前全部是工程起始值，不是 GT 标定值。
- 唯一一次接近完成的是旧飞机 Pilot `m5_c2f_live3`（GT recall@2cm 0.9546），当时旧 calibrated gate 因
  completeness 0.668 < 0.69 拒绝。v2 没有在该 episode 上回放（旧路径没有 generic band/region 语义），不能补写结论。
  这说明单指标阈值和跨轨迹 GT 不单调，但**不能因此放宽阈值**。

## 2. 五类证据与阈值

| 证据 | 字段（默认） | 作用 |
|---|---|---|
| Coverage | `min_surface_voxels=800`、`max_undone=.25`、`min_directional_coverage=.55`、`min_band_coverage=.45`、`max_high_value_unobserved=2` | 是否真的看全了 |
| Quality | `min_well_observed=.55`、`min_sampling=.75`、`max_boundary=.20`、`max_plane_stability=.03` | 局部表面是否可信 |
| Consistency | `max_cross_view_residual=.03`、`max_point_to_plane=.02`、`min_overlap_ratio=.25`、`max_pose_drift_proxy=.03`、`min_depth_valid=.55` | 多视角是否一致 |
| Residual | `max_best_gain=40`、`max_recent_growth=40`、`max_recent_failures=2` | 继续扫是否还有价值 |
| Structural | `max_unresolved_high_confidence=0`、`min_region_coverage=.85`、`high_confidence=.6` | 结构假设是否被验证 |

判定优先级：`STOP_BUDGET` → `STOP_EXECUTION_FAILURE` → 任一 UNKNOWN → 任一 FAIL
（`feasible_candidate_count==0` 时 BLOCKED，否则 INCOMPLETE）→ 步数/连续稳定 →
`COMPLETE`。`allowed=True` 只在 COMPLETE；缺指标返回 UNKNOWN，绝不当 0。

## 3. 三个真实（mock 策略）episode 的末步证据

| 对象 | 步数 | GT recall@2 / @4 | Coverage | Quality | Consistency | Residual | Structural | v2 结果 |
|---|---|---|---|---|---|---|---|---|
| aircraft | 20 | 0.9138 / 0.9895 | FAIL（undone .355，directional .301，high-value 7） | FAIL（well .451，boundary .207） | PASS（cross .0129，p2p .0101，overlap .645，pose .0259，depth .692） | FAIL（best gain 114） | FAIL（region cov .806，hypothesis 36） | INCOMPLETE |
| chair | 20 | 0.7144 / 0.8216 | FAIL（directional .240，high-value 79，band x5 .264） | PASS（well .591，sampling .983，boundary .099） | PASS（cross .0069，p2p .0063，overlap .798，pose .0263，depth .825） | FAIL（best gain 128） | FAIL（region cov .561，hypothesis 48） | INCOMPLETE |
| mug | 20 | 0.9086 / 0.9464 | FAIL（directional .403，high-value 20） | PASS（well .750，sampling .998，boundary .078） | FAIL（cross .0323） | PASS（best gain 32，growth 0） | FAIL（region cov .583，hypothesis 48） | INCOMPLETE |

注：新 run 的 consistency 在 aircraft/chair 上 PASS，mug 因 cross-view .0323 超 .03 判 FAIL。所有 GT
数字均来自离线 `evaluate_m5_scan_experiment.py`，Gate 本身不读 GT。

## 4. 为什么现在不能“校准”

- 校准需要**真阳性样本**：至少一条 episode 在 GT 离线标签（recall@2≥0.95、@4≥0.98、precision@2≥0.85）
  上达标，且 v2 在线指标完整。
- 当前三类对象的 generic mock 最长 20 步，最高 recall@2 0.9135（aircraft），没有真阳性；
  mug 追加 40 步预算消融仍是 recall@2 0.9086、region cov 0.583、high-value 20（`M5_BUDGET_ABLATION.csv`），
  证明“加预算”本身不能造出真阳性；旧飞机 live3 有真阳性，但它是旧 c2f 路径且 v2 所需
  `band_coverage`/`region_index` 语义不同，不能直接混用。
- 在零真阳性的数据上拟合阈值，只能得到“永远不完成”的退化解；把它写成“已校准”是伪造。

## 5. 下一步（需要真实数据）

1. 批准真实 API 后跑 aircraft/mug 的 generic Pilot，目标 ≥25 步，取得至少一条 GT 达标 episode。
2. 用 `evaluate_m5_scan_experiment.py` 生成逐 step GT 标签，再离线回放 v2，搜索满足零假阳性且能捕捉
   真阳性的阈值组合；若不存在，报告“v2 五类证据仍不足”，不得硬调。
3. 对 `directional_coverage` 与 `band_coverage` 的定义做一次独立审计：当前二者都来自补丁/体素代理，
   与“相机实际方向覆盖”不是同一口径；在真实 Pilot 前必须明确写进限制。

## 6. 失败模式（已实现并有测试）

- 预算耗尽 → `STOP_BUDGET`，永不 COMPLETE。
- 执行失败超限 → `STOP_EXECUTION_FAILURE`，永不 COMPLETE。
- 指标缺失 → `UNKNOWN`/`UNCERTAIN`，不当 0。
- 无可行候选但未完成 → `BLOCKED`，不是 COMPLETE。
- 单快照不能 COMPLETE：`stable_rounds=2`，需要连续两次判定。
- 高置信未验证假设（`expected_presence≥0.6` 且未观测）→ Structural FAIL。

## 7. 复现

```powershell
& D:\isaac\sim62\Scripts\python.exe -m unittest tests.test_completion_gate_v2 -v
```

结果：80 tests OK（模块独立测试）；loop 集成见 `tests/test_m5_generic_loop.py`。


