# M5 Autonomous Scan Experiment Report

日期：2026-11-23。对象：`D:\isaac\embodied_ai`。
证据目录：`runs/m5_generic/experiments/`（episode）、`runs/m5_generic/evaluation/`（离线 GT）。

## 1. 结论先行

- 同一套 generic coarse-to-fine 代码已在 **aircraft / mug / chair** 三类几何上跑通 20 步真实 Isaac 扫描；
  三个对象都能从零生成 `obj_*` 区域、在 6 次捕获后自主进入 FINE、每步融合真实 RGB-D。
- **没有一条 episode 出现 COMPLETE**；三个对象最终都是 `STOP_BUDGET`，Completion Gate v2 判
  `INCOMPLETE`。因此 **Autonomous Stop 不能判 PASS**。
- 真实 API 的 generic Pilot **未运行**：任务书要求付费前报预算获批，当前只完成了真实 API 路径的复用与
  mock 接线。所有 generic 数字来自 `generic_mock`（Mock 内层策略），不是“VLM 自主扫描”的证据。
- 旧飞机专用 `coarse_to_fine` 的两次真实 API Pilot（live3/live4）仍是目前唯一真实 VLM 证据，作为
  reference 写入 §5；它们不属于 M5 generic 代码路径，不能混算。

## 2. 协议

- 场景：默认工作单元（aircraft）或 `assets/m5_generic/{mug,chair}_scene.usd`；
  相同相机、初始位姿、运动控制、0.02 m 三态地图、融合逻辑。
- 预算：`--max-steps 20`、`--wall-clock-budget-s 1500`；这是**外部保护**，不是完成条件。
- Gate：`--completion-v2-mode shadow`、`--completion-gate-mode shadow`、
  `--coarse-completion-mode shadow`；只记录，不终止，便于观察真实判定。
- GT：只在 `scripts/evaluate_m5_scan_experiment.py` 中读；loop / policy / VLM 输入无 GT。
- 无人为指定扫描顺序；coarse 候选由 region/方向/增益/距离评分选择。

## 3. 运行清单

回归：**1644 tests OK / 110.2 s**（`_scratch/m5_full7.log`，真实 API 修复后）。

| 对象 | episode | 步数 | 策略 | API 调用 | 终止 |
|---|---|---|---|---|---|
| aircraft | `m5_generic_aircraft20b_20261123_220015` | 20 | generic_mock | 0 | STOP_BUDGET |
| mug | `m5_generic_mug20c_20261123_221544` | 20 | generic_mock | 0 | STOP_BUDGET |
| chair | `m5_generic_chair20b_20261123_214853` | 20 | generic_mock | 0 | STOP_BUDGET |
| aircraft baseline | `m5_legacy_aircraft20_20261123_203339` | 20 | legacy_greedy_live | 0 | STOP_BUDGET |
| mug baseline | `m5_legacy_mug20_20261123_211717` | 20 | legacy_greedy_live | 0 | STOP_BUDGET |
| chair baseline | `m5_legacy_chair20_20261123_205935` | 20 | legacy_greedy_live | 0 | STOP_BUDGET |

## 4. Generic 结果（GT 离线）

| 对象 | recall@1 | recall@2 | recall@4 | precision@2 | Chamfer L1 | 终态 v2 |
|---|---|---|---|---|---|---|
| aircraft | 0.4178 | 0.9138 | 0.9895 | 0.9676 | 9.73 mm | INCOMPLETE |
| mug | 0.3980 | 0.9086 | 0.9464 | 0.9886 | 10.65 mm | INCOMPLETE |
| chair | 0.2850 | 0.7144 | 0.8216 | 1.0000 | 14.62 mm | INCOMPLETE |

解释：

- aircraft 与 mug 的 recall@2 都约 0.91，说明通用粗扫 + 局部 NBV 在长条与紧凑物体上都能覆盖大部分表面。
- chair 只有 0.714：细腿、座面下方、靠背背面被结构遮挡。把 coarse readiness 的高价值未观测阈值从
  0.7×cells 收紧到 0.25×cells 后，chair 的 recall@2 从 0.664 升到 0.714，说明“提前进入 FINE”确实是
  原因之一；但末态仍有 90 个 UNOBSERVED cell，mock 策略不会主动追它们。这是本轮最明确的失败点。
- precision@2 都高（0.97–1.00），说明重建点没有大量落到 GT 外；chair 的 chamfer 14.62 mm 仍大于
  aircraft 9.73 mm，与细腿采样不足一致。

### 4.1 预算消融：mug 20 步 vs 40 步（`M5_BUDGET_ABLATION.csv`）

| 步数 | recall@2 | recall@4 | precision@2 | Chamfer | direction | region cov | high-value UNOBS | v2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 20 | 0.9086 | 0.9464 | 0.9886 | 10.65 mm | 0.403 | 0.583 | 20 | INCOMPLETE |
| 40 | 0.9086 | 0.9465 | 0.9880 | 10.71 mm | 0.405 | 0.583 | 20 | INCOMPLETE |

20 步以后选择过的候选反复落在同一侧，40 步只增加 21 个体素、GT recall 完全不变。这不是“步数不够”，
而是**候选多样性/可见性饱和**：底部 20 个高价值 cell 没有可达视角，继续加预算不会产生新表面。
这也是 Gate 不能把 40 步预算结束判成 COMPLETE 的直接证据。

### 4.2 执行反馈（新增）

`scan_loop_v2._record_actual_gain` 现在累计“连续实测零新增表面”次数；`_apply_gain_feedback` 对同一
candidate 第二次零增益直接把 predicted gains 置 0，一次零增益减半。mug 20 步实测触发 3 次反馈，
但最终覆盖与未反馈一致——说明该瓶颈是**可见性/不可达区域**，不是单纯重复选同一个候选。
该机制保留（防止未来候选池重复），但不能替代“无可行候选→BLOCKED/换 Region”。

## 5. 可视化

每个对象 8 张图在 `runs/m5_generic/evaluation/<object>/figures/`：

| 文件 | 内容 |
|---|---|
| `m5_initial_observation.png` | 第 0 步融合表面点云（mock 未持久化 RGB，因此不是 RGB 帧） |
| `m5_coarse_cloud.png` | 粗扫结束点云（3 视图） |
| `m5_final_cloud.png` | 最终点云（3 视图） |
| `m5_coarse_vs_fine.png` | 粗扫→最终对照（当前取最终点云，非严格前后对比） |
| `m5_region_status.png` | 通用 Region 状态 XY/XZ |
| `m5_actions.png` | 每步动作与新增表面体素 |
| `m5_metrics.png` | 在线 completeness + 离线 GT recall |
| `m5_gt_overlay.png` | GT 橙 vs 重建蓝（XY/XZ） |

`runs/m5_generic/evaluation/M5_FINAL_CLOUDS.png` 是三对象最终点云拼图；
`runs/m5_generic/evaluation/vlm_reference/m5_vlm_targets.png` 是旧飞机真实 VLM 的目标 Region 记录（reference）；\n`runs/m5_generic/evaluation/M5_BUDGET_ABLATION.png` 是 20→40 步预算消融。

## 6. 真实 VLM reference（旧飞机路径，不属于 M5 generic）

| episode | 步数 | API | recall@2 | recall@4 | precision@2 | 终态 |
|---|---|---|---|---|---|---|
| `m5_c2f_live3_20261123_010522` | 18 | 12 | 0.9546 | 0.9900 | 0.9981 | safety stop（非 COMPLETE） |
| `m5_c2f_live4_20261123_012749` | 30 | 29 | 0.8948 | 0.9769 | 0.9743 | safety stop（非 COMPLETE） |

这两个 episode 证明真实 deepseek-flash 能读 snapshot、按 region 选目标（live3 多次选 `fus_x0_zn` 机头腹部），
但它们是**旧飞机专用 Region 表**，且最终由 safety stop 结束，不是自主 COMPLETE。M5 通用路径尚未复现该能力。

### 6.1 M5 通用飞机真实 API（2026-11-24）

`m5_generic_aircraft_real2_20261124_010759`：45 步、43 次 deepseek-flash 调用、
1.21M prompt / 72.9k completion、延迟均值 8.99 s；GT recall@1/2/4 =
0.4903/**0.9821**/**0.9994**，precision@2 **0.9789**，Chamfer **8.56 mm**。
终止 `STOP_BUDGET`（墙钟 2400 s），v2 末态 `INCOMPLETE`（底部 7 个高价值 cell 未观测、
region cov 0.806、best gain 68）。详细报告：`M5_REAL_API_AIRCRAFT_RUN.md`；
汇总：`M5_REAL_API_AIRCRAFT_RESULTS.csv`；图：`runs/m5_generic/evaluation/aircraft_real2/`。


## 7. Completion Gate 行为

- 三个 generic episode 的 v2 末态都是 INCOMPLETE；没有把 `STOP_BUDGET`、执行失败或“无可行候选”
  解释为完成。
- aircraft：coverage（undone .355、direction .301）、quality（well .451、boundary .207）、
  residual（best gain 114）、structural（region cov .806）失败。
- mug：coverage（direction .403、high-value 20）、consistency（cross .0323）、structural（region cov .583）失败；quality 与 residual 通过。
- chair：coverage（direction .240、high-value 79）、residual（best gain 128）、structural（region cov .561）
  失败；quality 与 consistency 通过。
- 结论：Gate 在“不该完成”时表现正确；但“该完成时能否完成”没有被验证（无真阳性）。

## 8. 失败与限制

1. **无 COMPLETE**：20 步内没有任何对象达到 v2 的全部条件；不能把预算耗尽写成完成。
2. **chair 遮挡**：细腿/座面下方覆盖差；需要更多低角度与侧后方向候选，或显式遮挡推理。
3. **方向覆盖是代理**：`directional_coverage` / `band_coverage` 来自体素/补丁统计，不是相机实际朝向覆盖；
   VLM 看到的“方向覆盖”可能高估或低估。
4. **底盘安全上限**：旧 Pilot 在 2.2–2.3 m 位置误差后 safety stop；generic 20 步内未触发，但长路径
   风险仍在。
5. **真实 API 未验证**：generic prompt v5 未跑过真实模型；不能把 mock 行为写成 VLM 能力。
6. **程序化资产**：mug/chair 是简化几何，不是真实物体；透明/反光/薄壁未覆盖。

## 9. 十项能力判定

| 能力 | 判定 | 依据 |
|---|---|---|
| Coarse Scan | PARTIAL | aircraft 8 次捕获后 ready；mug/chair 到 8 步 cap 仍未 ready（高价值未观测 20/59），由 cap 切 FINE |
| Global Shape | PARTIAL | ObjectFrame + OBB + 16 方向可用；但 chair 遮挡结构理解不足 |
| Map Integration | PARTIAL | 新增 `coarse_map_view.py`：从同一 0.02 m 三态图聚合 0.08 m 只读视图（SURFACE>FREE>UNKNOWN），并附到 VLM `coarse_model.coarse_map`；没有独立持久化 coarse voxel 层 |
| Region Planning | PASS | `obj_*` cell + view regions；VLM 未验证，但 region-aware 候选已执行 |
| Candidate Generation | PASS | 零 SURFACE 的 `gc_reg_*` 候选在 mug/aircraft/chair 第 1 步执行 |
| Fine Scan | PARTIAL | aircraft/mug recall@2 0.91；chair 0.714 |
| Feedback | PARTIAL | 每步记录实际增益/失败/map_version；真实 VLM 未接入 generic |
| Real API | UNVERIFIED | 未获费用批准；仅旧飞机路径有真实调用 |
| Autonomous Stop | FAIL | 无 COMPLETE；全部 STOP_BUDGET |
| Reconstruction | PARTIAL | aircraft/mug 0.91/0.95；chair 0.714；单次配对无统计 |

## 10. 下一步

1. 批准真实 API 预算，先跑 aircraft 与 mug 的 generic Pilot（12–20 次/对象），验证 prompt v5 与 region 选择。
2. 针对 chair 增加低角度/背侧 view 方向与遮挡候选；不按类别写分支，只改通用方向采样与可行性。
3. 用 GT 真阳性 episode 校准 v2 阈值；在此之前 `M5_COMPLETION_GATE_CALIBRATION.md` 保持“未校准”。
4. 用相同 20 步预算完成 `M5_BASELINE_COMPARISON.md` 的配对表。









