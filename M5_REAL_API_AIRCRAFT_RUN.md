# M5 Real API Aircraft Run — 2026-11-24

## 1. 结论

真实 DeepSeek（`deepseek-flash`）在 M5 通用飞机场景上跑通 **45 个决策步、43 次 API 调用**。
最终离线 GT：recall@2cm **0.9821**、recall@4cm **0.9994**、precision@2cm **0.9789**、
Chamfer L1 **8.56 mm**。

本轮**没有 COMPLETE**：终止是 `STOP_BUDGET`（墙钟 2400 s 看门狗），Completion Gate v2
仍判 `INCOMPLETE`，理由是底部 7 个高价值 cell 未观测、region coverage 0.806、best gain 68。
这是正确拒绝，不是扫描完成。

## 2. 协议

```powershell
D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_live_scan.py --headless `
  --policy generic_c2f --generic-spatial --no-tools --images --thinking off `
  --max-steps 0 --completion-v2-mode enforce --completion-v2-stable-rounds 2 `
  --completion-gate-mode shadow --completion-gate-config configs\completion_gate_calibrated.json `
  --coarse-completion-mode shadow --wall-clock-budget-s 2400 `
  --max-attitude-drift-deg 10 --max-yaw-drift-deg 20 `
  --label m5_generic_aircraft_real2 --episode-root runs\m5_generic\experiments `
  --session-root runs\m5_generic\experiments\sessions
```

- 场景：默认飞机工作单元，无 GT/STL 初始化，`generic_spatial` 未给物体类别。
- 策略：`CoarseToFinePolicy`（前 6 次真实捕获走几何粗扫）→ `GlobalReconstructionPolicy`
  （真实 VLM 每步读最新 Snapshot）。
- 模型：`deepseek-flash`，`thinking=off`，无工具，5 张图/步（RGB、点云四视图、
  completeness、candidate distribution、frontier）。
- GT：`assets/aircraft_fuselage_s3_gt.obj`，lift 0.45，**只用于离线评价**。

## 3. 结果

| 指标 | 值 |
|---|---:|
| decision steps | 45 |
| API calls | 43 |
| prompt tokens | 1,213,822 |
| completion tokens | 72,918 |
| latency mean / max | 8.99 s / 10.73 s |
| actions | SELECT_VIEW 30 / REVISIT_REGION 10 / EXPAND_CANDIDATES 3 |
| recall@1 / @2 / @4 | 0.4903 / **0.9821** / **0.9994** |
| precision@2cm | **0.9789** |
| Chamfer L1 | **8.56 mm** |
| termination | `STOP_BUDGET`（wall-clock 2400 s） |
| final v2 | `INCOMPLETE` |

GT recall@2 在第 ~24 步越过 0.95，随后在 0.98 附近平台；与之前 mock 飞机 20 步 0.9138
和旧 `live3` 18 步 0.9546 相比，本轮真实 VLM 在更多步数下取得了更高覆盖。

## 4. 失败与修复记录

- 第一轮 `m5_generic_aircraft_real1`：15 步、12 次 API，GT recall@2 0.9193；在第 16 步
  VLM 输出 `EXPAND_CANDIDATES` 但引用了已被标记 unavailable 的
  `reliability.patch_p_10_9_6.reliability_score`，validator 拒绝后循环直接
  `STOP_UNCERTAIN`。
- 修复：`invalid_evidence` / `unavailable_evidence` 与死目标一样回退到局部 NBV；
  成功决策后把 `policy_errors` 归零（改为连续计数，而非全 episode 累计）。
- 第二轮（本报告）跑到墙钟预算，45 步无提前崩溃。

## 5. Completion Gate 末步证据

| 证据类 | 结果 | 关键值 |
|---|---|---|
| Coverage | FAIL | undone 0.262、directional 0.311、high-value UNOBS 7、band x0 0.279 |
| Quality | PASS | well 0.660、sampling 0.979、boundary 0.170、plane 11.9 mm |
| Consistency | FAIL | cross-view 0.0316 m（阈值 0.03） |
| Residual | FAIL | feasible 27、best gain 68、remaining 919、recent growth 19 |
| Structural | FAIL | region coverage 0.806、7 个未解决高置信 cell |

`STOP_BUDGET` 没有被解释为完成；VLM 也没有输出 COMPLETE。

## 6. 验收判定（仅飞机真实 API）

| 能力 | 判定 | 依据 |
|---|---|---|
| Real API | **PASS** | 43 次真实调用，0 mock，5 图/步 |
| Generic region planning | **PASS** | VLM 直接选择 `gc_reg_obj_*` 与 REVISIT_REGION |
| Harness integration | **PASS** | 45 步在线闭环，无崩溃；一次真实运动失败被回退 |
| Reconstruction | **PASS（飞机）** | recall@2 0.982、precision 0.979 |
| Autonomous Stop | **FAIL** | 无 COMPLETE，最终是墙钟预算 |
| Completion Gate | **PARTIAL** | 正确拒绝，但无真阳性可校准 |

## 7. 产物

- episode：`runs/m5_generic/experiments/m5_generic_aircraft_real2_20261124_010759/`
- 评价：`runs/m5_generic/evaluation/aircraft_real2/`
  （`GT_RECONSTRUCTION_METRICS.csv`、`API_COST_AND_LATENCY.csv`、
  `VLM_DECISION_TRACE.jsonl`、`COMPLETION_DECISION_TRACE.jsonl`、7 张图）
- 最终点云图：`runs/m5_generic/evaluation/aircraft_real2/m5_final_cloud.png`
- 指标曲线：`runs/m5_generic/evaluation/aircraft_real2/m5_metrics.png`
- 汇总 CSV：`M5_REAL_API_AIRCRAFT_RESULTS.csv`

## 8. 限制

1. n=1，未做重复；不能据此宣称相对 Greedy 的统计显著优势。
2. 只跑了飞机；mug/chair 的通用真实 API 仍未跑。
3. 没有一次 COMPLETE，Autonomous Stop 不能判 PASS。
4. Gate v2 阈值仍是工程起始值，没有真阳性校准。
