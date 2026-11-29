# M4-2.3 实验报告（真实 API + Isaac 闭环）

日期：2026-11-19。模型：`deepseek-flash`，`thinking=off`，temperature=0，无图片（成本控制），工具按模式开关。
**GT 未参与任何在线路径**；本报告不含 GT 覆盖数字（本批不做重建质量结论）。

## 1. 实验 A：统一快照完整性（真实 Isaac）

命令（headless，mock 策略，避免 API 变量）：

```
python scripts/run_m3_2_2_episode.py --policy mock_vlm --max-steps 2 \
  --label m4_2_3a_snapshot2 --multires-mirror --quality --attachments \
  --record-steps --integrity --session-root runs/m4_2_3/sessions
```

结果（`runs/m4_2_3/sessions/.../m4_2_3a_snapshot2_20261119_145250`）：

| 检查 | 结果 |
|---|---|
| 快照 `snapshot_uid` | `m4_2_3a_snapshot2_20261119_145250:snap_001_map0002` |
| 四版本一致 | map=2 env=1 state=2 evidence=2；无混合 |
| Multires 可读 | `available=true`，coarse 80 / fine 875 cells，`stale=false`，`multires_map_version=2` |
| 质量可读 | `observation_quality.available=true`（sensor/geometric/cross_view + 24 patch），`reliability_memory.patches=32` |
| 环境无 GT | occupancy 只有 occupied/free/unknown 计数 |
| 附件同版本 | 8 类：rgb/depth/pointcloud_views/completeness_heatmap/reliability_heatmap/environment_topdown/candidate_distribution/frontier_distribution |
| 逐步记录 | `step.json.sections` 含 8 段（新增 quality/multires）；`integrity: COMPLETE (0 issues)` |
| 工具 | `get_world_summary` 带四版本；`get_multires_summary` 可用；`get_scan_history` 有界；`get_local_surface` 无 map 时诚实 unavailable |

结论：A 通过。图/附件与快照同版本；关闭 `--quality`/`--multires-mirror` 时旧快照字段不变（单测覆盖）。

## 2. 实验 B/C：离线 Benchmark（真实 API，12 个历史状态）

状态选择：从 `runs/m3_2_2/scan_session`、`runs/m4_2_2a/sessions`、`runs/m4_2_3/sessions` 发现快照，按 est_coverage 分层选 12 个（0.00 → 0.71，覆盖低/中/高与 attachment/mock 场景）。同一批状态配对四种模式：

- `old`：旧 `RealVLMPolicy`（旧 prompt，直接输出 ScanDecision）
- `new`：`GlobalReconstructionPolicy`（新 prompt + intent + 工具）
- `b0`：新 policy，**禁用工具**（固定快照）
- `b1`：新 policy，**允许工具**（主动查询）

调用量：4 模式 × 12 状态 = 48 次（另有 pilot/重跑，总计 96 次）。`run2` 为最终配对集（old/b0 与 new/b1 同快照）。

### 2.1 结果（`runs/m4_2_3/benchmark/run2/analysis/summary.json`）

| 模式 | 决策数 | Validator 通过 | 结构缺口 | 证据 grounding | 工具调用 | prompt tokens | 延迟均值 |
|---|---|---|---|---|---|---|---|
| old | 12/12 | **12/12** | **0** | — | 0 | 104,061 | 2.50 s |
| b0（无工具） | 11/12 | 11/12 | 66 | 0.9455 | 0 | 105,001 | 8.19 s |
| b1（工具） | 12/12 | 11/12 | 67 | 0.9466 | 41 | 353,737 | 10.82 s |
| new（工具） | 11/12 | 10/12 | 72 | 0.9423 | 38 | 339,811 | 11.12 s |

（`new` 与 `b1` 是同一配置的两次重复，用于估计波动：缺口 72 vs 67、Validator 10 vs 11、工具 38 vs 41。）

### 2.2 动作分布

| 模式 | SELECT_VIEW | EXPAND | REVISIT |
|---|---|---|---|
| old | 12 | 0 | 0 |
| b0 | 6 | 4 | 1 |
| b1 | 9 | 2 | 1 |
| new | 9 | 1 | 1 |

旧 prompt 只会选视角；新 prompt 能表达「去探索未知区域（EXPAND）」与「复查质量差区域（REVISIT）」。

### 2.3 结构缺口与 grounding

- 12 个状态中，新 prompt 平均报 **5.5–6.0 个缺口/状态**，旧 prompt **0 个**（旧契约没有该字段，不能比较准确率，只能比较「是否具备能力」）。
- 证据引用 grounding：94.2–94.7% 的 gap evidence_refs 真实存在于快照 evidence index；编译器丢弃了 9–12 条不存在的引用（`dropped_evidence_refs`），并丢弃 1–6 个快照中不存在的 patch/region id（`dropped_patches`）。**没有把不存在的证据静默接受**。
- 缺口种类以 `STRUCTURAL_MISSING` 与 `UNDER_OBSERVED` 为主，`QUALITY_CONFLICT` 较少（12 状态里只在低覆盖/attach 状态出现 1–2 个）。
- 停止：12 个状态全部给出 `CONTINUE`，**没有在未完成状态上建议完成**；由于没有状态达到 StopGuard 门槛，STOP_COMPLETE 路径本轮只在单测/Experiment D 中被验证，未在真实 API 上出现。

### 2.4 主动查询价值（B0 vs B1）

| 指标 | b0 | b1 | 差值 |
|---|---|---|---|
| 结构缺口 | 66 | 67 | +1 |
| grounding | 0.9455 | 0.9466 | +0.0011 |
| 目标区域 grounding | 全部 | 全部 | 0 |
| prompt tokens | 105,001 | 353,737 | **×3.37** |
| 延迟 | 8.19 s | 10.82 s | +2.6 s |
| 工具调用 | 0 | 41（平均 3.4/状态） | — |

**结论（否定）**：在这 12 个状态上，主动查询没有带来可测量的结构缺口发现提升或证据质量提升，却把 token 成本推到 3.4 倍。工具调用主要重复了快照已有的 summary/patch/frontier 信息。这是本批最重要的负面结果，不能宣称「主动查询有价值」；需要更强的「缺什么 → 查什么」约束或按需工具缩小结果，下一批再验证。

### 2.5 Validator 拦截

- 首次 run1 出现 3 次 `expand_targets_missing`：EXPAND 意图只带 region 目标，而 Validator 要求 region/frontier/direction 之一；已被编译器修复（EXPAND 现在同时透传 patch 目标），run2 只剩 1 次失败（模型给的目标全部被快照过滤后为空）。
- 失败均被 Validator 明确拒绝并记录，没有静默执行。

## 3. 实验 D：决策校验对抗测试

`tests/test_m4_2_3d_validation.py`（6 例，全绿）：

| 输入 | 预期 | 结果 |
|---|---|---|
| 不存在的候选 | compiler 拒绝 | `IntentCompileError` |
| 快照中标记失败的候选 | Validator 拒绝 | `candidate_known_failed` |
| 不可行候选 | compiler 拒绝 | `IntentCompileError` |
| 过期快照 | Validator 拒绝 | `stale_decision` |
| STOP_COMPLETE 无证据 | Validator 拒绝 | `stop_without_evidence`（+ reliability 警告） |
| 原始 payload 含 joint_angles | Validator 拒绝 | `control_field` |

## 4. 实验 E：Isaac 真实闭环（Global VLM，2 步）

命令：

```
python scripts/run_m4_2_live_scan.py --headless --policy global_vlm --max-steps 2 \
  --label m4_2_3e_global
```

结果（`runs/m4_2/m4_2_3e_global_20261119_151447`）：

- 2/2 `executed_ok`，真实底盘/机械臂运动，`STOP_BUDGET`（预算耗尽，**不是完成**）。
- 每步生成真实 Intent：步 0 `SELECT_VIEW`（4 个结构缺口，`gc_dir_p_15_9_6_00_045_+0.00`）、步 1 `SELECT_VIEW`（5 个缺口，`gc_dir_p_16_9_6_00_045_+0.00`）；`recommendation=CONTINUE`。
- 地图：`n_surface 1667 / done 466 / frontier 1201 / est 0.2795 / frames 3`，map_version 3。
- Session：`vlm/step_000/attempt_00/{global_intent.json,compile_report.json,decision.json,validation.json,request_log.json,response_raw.json}`；`m4_2_loop.json` 记录 stop_report（completeness 0.3295、reliability 0.5722、undone 0.7931、unexplored 0.9536）。
- 局限：仅 2 步、单次；未与 A0 Local Greedy / A3 Mock 做同条件 12 步配对；运动失败/恢复未在本轮出现。

## 5. 成本

| 项目 | 数值 |
|---|---|
| 真实 API 调用 | **108 次**（pilot 12、run1 48、run2 48） |
| 总 prompt tokens | **1,995,093** |
| 总 completion tokens | **157,545** |
| 单状态成本（新 prompt，无工具） | ≈ 8.7k prompt tokens |
| 单状态成本（工具开） | ≈ 29.5k prompt tokens（3.4×） |
| 图片 | 关闭（`--images` 未用于 benchmark） |

## 6. 本轮能/不能下的结论

**能**：
1. 旧 prompt 不具备结构缺口表达能力；新 prompt 在 12 个真实状态上稳定产出带证据的 gap（94% grounding）。
2. 新链路（intent → compiler → validator → loop）在真实 API 与真实 Isaac 上都能跑通，且能拒绝非法输入。
3. 主动查询在现有 12 状态上没有带来可测量收益，成本 ×3.4。

**不能**：
1. 不能比较「结构缺口 P/R 准确率」——缺少人工标注的 12 状态 ground truth；本批只测了「是否带证据」「是否合法」。
2. 不能说新 prompt 的重建质量更好——本批没有同条件 12 步三臂扫描的 GT 评价。
3. 不能说 STOP_COMPLETE 在真实 API 上正确——没有状态达到完成阈值。
4. n=1 配对，重复仅 `new` vs `b1` 两次，不能做显著性声明。

## 7. 产物索引

- `runs/m4_2_3/benchmark/{pilot,pilot2,pilot3,run1,run2}/`：每次调用的 request/response/intent/compile/decision 与 `{mode}.json`。
- `runs/m4_2_3/benchmark/run2/analysis/`：`summary.json`、`summary_table.md`、`figures/benchmark_compare.png`、逐状态 `analysis_{mode}.json`。
- `runs/m4_2_3/sessions/...`：Experiment A 的真实 Session（含 quality/multires/8 附件）。
- `runs/m4_2/m4_2_3e_global_20261119_151447/`：Experiment E 的真实闭环。
