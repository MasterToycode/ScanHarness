# COARSE_TO_FINE_EXPERIMENT_REPORT

真实 Isaac Sim + 真实 DeepSeek API 的 coarse-to-fine 自主扫描实验报告。
所有 GT 数字均在离线脚本中读取；在线策略、Region 表、VLM 输入、Completion Gate 均不接触 GT。
日期：2026-11-23。场景：`m2b1_workcell.usd`（Eclipson Model Z 机身 + 支撑台）；相机/机器人/融合与 live2 一致。

## 1. 结论先行

1. **没有一次 episode 达到 COMPLETE。** 四次真实 Pilot 的终止码全部是 `STOP_UNCERTAIN`：live1 是长路径底盘失败，live2 是死目标 + EXPAND 契约失败，live3/live4 是底盘状态退化触发 safety stop。没有任何一次由 agent 主动宣布完成。
2. **最好重建结果**：live3（18 个执行步、12 次真实 API）GT recall@2cm **0.9546**、@4cm **0.9900**、precision@2cm **0.9981**、chamfer L1 **8.65 mm**。该结果超过既有 15 步 Local Greedy 基线（recall@2cm 0.9224），但低于 29 步 B1（0.9674）；协议不同、n=1，只能作参考，不能宣称配对优越。
3. **粗扫 + VLM 全局选区确实工作**：6 步粗扫后 `coarse_ready=1`（6 captures、4 个可达方位扇区）；VLM 在 fine 阶段主动选择从未观测的 NOSE_BELLY（`fus_x0_zn`）与侧面/底部 Region，并在 48 个 Region 上推进到 48/48 被观测（live3 step15 起 structure gate PASS）。
4. **Region-aware 候选生成确实工作**：未观测 Region 能生成 `gc_reg_*` 候选并被真实执行；live3 执行 4 个 Region probe（新增 228 个 SURFACE 体素），live4 执行 10 个（新增 549 个）。这修掉了“只在已有 SURFACE 上选视角”的死循环。
5. **Completion Gate 没有假完成，但存在假阴性。** live3 在 step12 的离线 GT 已过完成线（recall@2 .9500 / @4 .99 / precision .9997），在线 completeness 仅 0.606，最终 0.668 < 0.69，gate 拒绝 COMPLETE；live4（GT recall .895）completeness 0.684 也低于 0.69。单指标 completeness 无法同时区分这两条轨迹，按现有标定不能既零假阳性又接住 live3。
6. **共同物理上限是底盘。** live3 第 16 步、live4 第 29 步都出现约 2.2–2.3 m 的 `execution_failed`，随后 safety gate `robot_state_degraded`；这不是策略主动停止，也不能解释为扫描完成。
7. **VLM 点云视图附件存在实现缺陷。** 正式 Pilot 的首个 fine 快照中 `pointcloud_views` 三面板为 `no_points`（map 已有 2240 个 SURFACE 体素），原因是附件取值依赖 `snapshot_builder.attachments_enabled` 而 live 策略使用独立 renderer。已修复（`agent_harness/scan_loop_v2.py::_attachment_arrays`），并用 7 步 smoke `m5_c2f_cloudsmoke_20261123_015943`（1 次真实 API）验证：`vlm/step_006/attempt_00/pointcloud_views.png` 的 XY/XZ/YZ/isometric 四面板均有真实地图点。正式 Pilot 的输入完整性因此只能算 PARTIAL。

## 2. 实验设置

- 机器人/传感器/场景：与 `m5_B_vlm_live2` 相同；移动底盘 + UR10e + 腕部 RGB-D，0.02 m 目标体素地图，真实 FK 位姿融合。
- 策略：`--policy coarse_to_fine` = 前 6 步确定性粗扫（不调 API）+ 之后真实 VLM 全局规划；VLM 只输出 Region/候选级动作，不输出关节角/底盘轨迹。
- 模型：`deepseek-flash`，视觉输入，thinking off，temperature 0，`--no-tools`，5 张附件（RGB / pointcloud_views / completeness_heatmap / candidate_distribution / frontier_distribution）；key_source=`dsh-credential-store`，无 mock、无静默 fallback。
- Completion：`--completion-gate-mode enforce`（标定配置 `configs/completion_gate_calibrated.json`）+ `--coarse-completion-mode enforce`（三闸门 local/structure/saturation）；`--max-steps 0`（无步数上限），`--wall-clock-budget-s 3600`（只触发 STOP_BUDGET）。
- 漂移容差：`--max-attitude-drift-deg 10 --max-yaw-drift-deg 20`（与 `calib_yaw20` 标定一致；这是安全门容差，不是几何精度）。
- GT：`assets/aircraft_fuselage_s3_gt.obj`，lift 0.45；仅由 `scripts/evaluate_coarse_to_fine.py` 读取。**重要口径**：该 GT 的 z 范围约 0.450–0.715 m，只是机身可见上半壳，不包含支撑台以下的腹部；因此 recall@2cm 0.9546 是“GT 可观测上半壳”的覆盖率，不能当成完整机身/腹部重建完成。

## 3. Pilot 结果总表

| run | 执行步 | 真实 API | 粗扫步 | GT recall@2cm | GT recall@4cm | precision@2cm | chamfer L1 | completeness（末） | 终止 |
|---|---|---|---|---|---|---|---|---|---|
| `m5_c2f_live1_20261123_005136` | 4 | 0 | 4 | — | — | — | — | 0.437 | 底盘 4.08 m 路径失败，`robot_state_degraded` |
| `m5_c2f_live2_20261123_005722` | 8 | 3 | 6 | 0.7205 | 0.8435 | 1.0000 | — | 0.519 | 死目标 + EXPAND 后契约失败 |
| `m5_c2f_live3_20261123_010522` | 18 | 12 | 6 | **0.9546** | **0.9900** | **0.9981** | **8.65 mm** | 0.6684 | 第 16 步底盘失败 2.22 m → safety stop |
| `m5_c2f_live4_20261123_012749` | 29 | 29 | 6 | 0.8948 | 0.9769 | 0.9743 | 10.01 mm | 0.6838 | 第 29 步底盘失败 2.31 m → safety stop |

### 3.1 live3（最佳）

- 粗扫 6 步（step0–5，全 `gc_pool_*`，0 次 API）：结束时 GT recall@2 0.7236 / @4 0.8430，completeness 0.477，`coarse_ready=1`。
- Fine 12 次真实 API（step6–17），动作 5×SELECT_VIEW + 7×REVISIT_REGION；prompt 357,662 / completion 14,839 tokens；平均延迟 7.11 s（max 8.17 s），0 reasoning、0 tools。
- VLM 目标 Region 逐步变化，明确指向未观测结构：step6 `fus_x0_zn`（NOSE_BELLY）+ `fus_x0_yn*`；step10–11 `fus_x3_zn, fus_x2_zn`（belly band）；step14 `fus_x0_yn_zp`；step15 `fus_x5_zn, fus_x3_zn`；step17 `fus_x5_zp, fus_x5_yp_zp`。
- 执行了 4 个 Region probe：`gc_reg_fus_x0_yn_00_045`（step6，57 新增）、`gc_reg_fus_x5_yn_zp`（step11，132）、`gc_reg_fus_x0_yp_zn`（step14，39）、`gc_reg_fus_x1_yp_zn`（step17，0）。
- 最终：18 步、map v17、n_surface 3158；completeness 0.6684、undone 0.1859、boundary 0.1669、well_observed 0.5686；region 48/48（step15 structure PASS）。
- Gate：live3 末步 local FAIL 仅 `completeness_below_min:0.668<0.69`；structure PASS；saturation FAIL `growth_above_saturation_floor:91`。从未 allowed。
- 终止：step16 `execution_failed`、`position_error_m=2.2235`；step17 `safety_stopped`，notes `safety_gate:robot_state_degraded`。

### 3.2 live4（长跑对照）

- 为降低长路径风险，fine 菜单只保留距当前基座 ≤1.2 m 的候选（`candidate_views.near_base_filter`），回退 NBV 优先 ≤1.5 m。
- 6 粗扫步 + 29 次真实 API；动作 22×SELECT_VIEW + 7×REVISIT_REGION；prompt 824,946 / completion 36,990 tokens；平均延迟 7.28 s。
- 最终 29 步、map v28、n_surface 3350；GT recall@2 .8948 / @4 .9769 / precision .9743；completeness 0.6838、undone 0.2385、boundary 0.1645、well_observed 0.6429；region 48/48。
- Gate：structure PASS（step15 起）、saturation PASS（step17 起）、local 仅 `completeness_below_min:0.684<0.69`；calibrated gate 也只差 completeness。
- 终止：step29 `execution_failed` 2.3054 m；step30 `safety_stopped`（tilt 0.2806°）。
- 解释：更多步数没有带来更高 recall（0.895 < live3 0.955）。后段多为低增益重复视角（step23 +169 之后 step24–28 仅 +3/+2/+37/0/+4），说明 VLM 在 near-base 限制下难以找到新的高价值结构。

## 4. 粗扫与全局模型

- 6 个粗扫视角由策略按 region novelty + 短基座距离选择，不是预生成固定路线；全部走真实运动接口 + IK/安全 gate。
- 粗扫完成条件：`coarse_captures >= 6`、`azimuth_sectors_seen >= 4`、`coarse_ready=1`；是本工作单元实测可达的 4 个方位扇区，不是“执行 6 个动作即完成”。
- 粗扫后已有：PCA ObjectFrame（世界系回退可用）、OBB/轴/范围、48 Region 表（状态/覆盖率/期望假设/可见性）、coarse 模型摘要（top/side/front/iso 由真实点云渲染）。
- 粗扫结束时 GT recall@2 ≈0.72，说明“整体骨架”已建立，但腹部/侧面仍大面积缺失；这正是后续 VLM 选区要补的部分。

## 5. Region-aware Candidate Generation

- 对 UNOBSERVED/NEEDS_FINE_SCAN Region，`_region_probes` 用 Region bounds 中心 + 扇区外法向生成 probe；`GlobalCandidateProvider` 把它作为无 SURFACE 依赖的 target，生成 `gc_reg_*` 候选并走完整 feasibility/IK/safety。
- 证据：live3 4 个、live4 10 个 `gc_reg_*` 被执行（含 `fus_x0_yn` NOSE_BELLY），新增 228 / 549 个 SURFACE 体素；不是只生成不执行。
- 同一 Region 无可行候选时，`scan_loop_v2` 的 post-EXPAND / post-denial 回退会改用局部 NBV 或切换 Region；live2 的“死目标→EXPAND→终止”在修复后未再出现（live3/live4 各有 1–2 次 validator 拒绝但 episode 继续）。
- 限制：probe 只覆盖 10 个 Region、方位扇区固定；对支撑台遮挡的腹部只能生成“向下/侧下”有限视角，真实可达性仍由 IK/安全决定。

## 6. VLM 全局规划

- 输入：真实 RGB-D、点云多视图、completeness/candidate/frontier 热图、48 Region 表（含 expected_presence/coarse coverage/fine support/visibility/feasible count/status）、候选摘要、最近决策/动作/失败历史、map/snapshot 版本；无 GT。
- 输出：`GlobalPlanningIntentV1`（scan_stage/action/target_regions/objective/reason/completion_proposal），compiler 转成 `ScanDecisionV2`，validator 校验 Region/Candidate 身份与 feasibility。
- 观察到的真实行为：VLM 不是只选局部高 gain 候选；它多次把从未观测的 `fus_x0_zn`（NOSE_BELLY）列为第一目标（step6/12/14/16），并在 belly band（`fus_x2_zn/fus_x3_zn`）连续请求 REVISIT，直到 region coverage 达到 48/48。这是“按全局空间状态发现结构性遗漏”的直接证据。
- 限制：正式 Pilot 的 pointcloud_views 附件为空（见 §1.7），VLM 主要依赖 RGB + 热图 + Region 表；已修复但未重跑正式 Pilot。

## 7. Completion Gate 行为

- 两道 gate 全程 enforce：`completion_gate.py`（标定 9 条件）+ `coarse_to_fine_completion.py`（local/structure/saturation 三闸门）。
- 没有一次假 COMPLETE：live2/3/4 均未 allowed，终止码不是 STOP_COMPLETE。
- live4 是 gate 正确拒绝的案例：GT recall .895 未达完成线，completeness .684 < .69，local FAIL、structure/saturation PASS，gate 继续要求扫描。
- live3 是 gate 假阴性案例：step12 离线 GT 已达 recall@2 .9500 / @4 .99 / precision .9997，但在线 completeness 0.606；末步 0.668 < 0.69。原因是 0.69 来自 `calib_yaw20` 单条 36 步轨迹，跨轨迹 completeness 与 GT recall 不单调（live4 .684 但 GT .895）。若把阈值降到 0.66 会让 live4 假阳性。
- 结论：单指标 completeness 不足以作为跨轨迹完成判据；现有 gate 的保守性是可解释的，但“在 GT 已达标时正确宣布 COMPLETE”这一项没有通过。需要在更多 GT 轨迹上重标定，或引入与 GT recall 更单调的在线代理（如 directional coverage 与 fine support 的组合），不能手调阈值硬凑。

### 7.1 为什么不能靠调阈值修好（离线特征对照）

把两条轨迹的同名在线特征并排看，会发现 live4 在几乎所有“越大越好”的证据上都优于 live3，但 GT recall 更低：

| 轨迹/步 | GT recall@2cm | completeness | undone | boundary | well_observed | direction_coverage | patch_count | reliability_score | chamfer L1 |
|---|---|---|---|---|---|---|---|---|---|
| live3 step12 | **0.9500** | 0.606 | 0.259 | 0.1946 | 0.294 | 0.275 | 51 | 0.244 | — |
| live3 step16 | **0.9540** | 0.668 | 0.186 | 0.1669 | 0.569 | 0.329 | 51 | 0.406 | 8.65 mm |
| live4 step24 | 0.8948 | **0.681** | 0.248 | 0.168 | 0.589 | **0.327** | 56 | **0.389** | 10.01 mm |
| live4 step29 | 0.8948 | **0.684** | 0.238 | 0.164 | **0.643** | 0.327 | 56 | 0.294 | 10.01 mm |

- 若把 completeness 降到 0.66 接住 live3，live4 的 0.681/0.684 会立刻变成假阳性；若同时加 `well_observed ≥ 0.55`，live3 step12 的 0.294 又被排除，而 live3 的 GT 已经 0.95。
- 这不是阈值选得不好，而是**在线 completeness 与 GT recall 在两条轨迹上不同序**。进一步按 GT 的 x 分带拆开看（最终点云，离线）：

| 轨迹 | 全体 recall@2 | x∈[-0.8,-0.4) | x∈[-0.4,0) | x∈[0,0.4) | x∈[0.4,0.8] |
|---|---|---|---|---|---|
| live3 step16 | 0.9546 | 0.970 | 0.897 | 0.922 | **0.996** |
| live4 step29 | 0.8948 | 0.987 | 0.903 | 0.929 | **0.868** |

- live4 只在 x∈[0.4, 0.8]（约 45% 的 GT 采样点）明显掉队；这正是 near-base 过滤把远端候选从 VLM 菜单里删掉后，远端结构没有补全的结果，不是“扫得不够多”，也不是单纯的 completeness 阈值问题。
- live4 的在线 completeness 更高，是因为它把近端扫得更密（sampling/boundary 更好）；而 GT 对整段机身均匀采样，远端缺失直接压低 recall。两类口径在这里冲突。
- 因此下一轮若要让 gate 正确宣布完成，需要新增**结构分带覆盖 / 远端 Region 的观测证据**（或恢复远端候选并承担底盘风险），并在 ≥3 条 GT 轨迹上做 leave-one-out 标定；继续在 completeness 上做网格搜索属于过拟合。



## 8. 失败分析

1. **底盘长路径/累积退化（主因）**：live1 4.08 m 路径 base_error 1.654 m；live3 第 16 步 2.2235 m；live4 第 29 步 2.3054 m。均触发 `robot_state_degraded` safety stop。冻结 M2-B4 驱动栈在多次移动后不可靠，这是当前场景的硬上限。
2. **死目标 + EXPAND 契约（已修）**：live2 在 EXPAND 后仍返回 `no_feasible_candidate_for_revisit`，旧循环直接终止。修复为 post-expand/post-denial 局部 NBV 回退；live3/live4 未再因此终止。
3. **低增益重复视角**：live4 后段大量 +0~+37 的候选，说明 near-base 菜单耗尽了高价值视角；VLM 仍继续请求，直到物理失败。
4. **VLM 点云视图为空（已修，未重跑）**：附件上下文未传地图 SURFACE 点；修复后 smoke 已有点云面板。
5. **粗扫只有 4 个方位扇区**：这是工作单元可达性限制，不是策略偷懒；因此 structure gate 的 `min_sectors` 从 5 降到 4，避免永久 FAIL。

## 9. 十项验收

| # | 项目 | 结论 | 证据 / 说明 |
|---|---|---|---|
| 1 | Coarse Scan | **PASS** | 6 步、4 sectors、`coarse_ready=1`；GT@2 0.7236；真实运动，无固定路线。 |
| 2 | Global Shape | **PARTIAL** | PCA ObjectFrame/OBB/48 Region/coarse 摘要均产出，VLM 能据此选 nose/belly；但没有独立的形状精度指标，结构假设是启发式。 |
| 3 | Map Integration | **PARTIAL** | 共用同一 0.02 m 三态地图；没有独立 coarse 0.08 层，`fine_support_ratio` 是 done 点代理，不是真正的 coarse→fine 支持率。 |
| 4 | Region Planning | **PASS** | 48 个稳定 Region，状态随证据变化；VLM 主动选未观测 Region；live3/live4 均到 48/48。 |
| 5 | Candidate | **PASS** | 未观测 Region 可生成 `gc_reg_*` 并执行（live3 4 个 / live4 10 个）；无 SURFACE 依赖；feasibility 全程生效。 |
| 6 | Fine Scan | **PASS** | live3 GT recall@2 .9546 / @4 .9900 / precision .9981；live4 .8948/.9769/.9743。 |
| 7 | Feedback | **PASS** | fine 阶段每次有效观测后重新调用 API（12/29 次），目标 Region 随快照变化；不是一次调用后回退 greedy。 |
| 8 | Real API | **PASS** | `deepseek-flash` 视觉输入，真实计费调用，key 来自凭据库；无 mock、无静默切模型。 |
| 9 | Autonomous Stop | **FAIL** | 没有 COMPLETE；live3 在 GT 已达标时被 gate 拒绝（假阴性）；最终终止均为 safety stop，不是 agent 自主判定完成。 |
| 10 | Reconstruction | **PASS（单 episode，上半壳 GT）** | live3 达到预设重建线（GT recall@2 .9546、@4 .9900、precision .9981）；但 GT 只覆盖 z≈0.45–0.715 m 的上半壳，腹部不在 GT 内；n=1，未做配对重复，不能宣称统计上优于 Greedy。 |

补充：VLM 多视图输入完整性 = **PARTIAL**（pointcloud_views 正式 Pilot 为空，已修复并 smoke 验证，未重跑正式实验）。

## 10. 与既有基线对照（仅参考）

| 方法 | 步数 | GT recall@2cm | GT recall@4cm | precision@2cm |
|---|---|---|---|---|
| B0 Local Greedy | 15 | 0.9224 | 0.9851 | 0.9623 |
| B1 Mock Agent | 29 | 0.9674 | 0.9990 | 0.9101 |
| C3 off36 | 36 | 0.9604 | 0.9966 | 0.8649 |
| live2（非 c2f） | 8 | 0.8218 | 0.9615 | 0.9522 |
| **live3（c2f）** | **18** | **0.9546** | **0.9900** | **0.9981** |
| live4（c2f） | 29 | 0.8948 | 0.9769 | 0.9743 |

- live3 用 18 步超过 B0 的 15 步 recall，但步数/初始位姿/运动预算不同，不能当配对结论。
- live4 用 29 步反而低于 B1 的 29 步，说明“更多 VLM 决策”不等于更高覆盖；当前瓶颈在候选多样性与底盘可靠性，不在 API 次数。

## 11. 产物

- 实现报告：`COARSE_TO_FINE_IMPLEMENTATION_REPORT.md`
- 本报告：`COARSE_TO_FINE_EXPERIMENT_REPORT.md`
- 逐轮指标：`runs/m4_vlm_scan/evaluation/c2f_live{2,3,4}/COARSE_TO_FINE_METRICS.csv`
- 决策 trace：同目录 `COARSE_TO_FINE_DECISION_TRACE.jsonl`
- 汇总：同目录 `COARSE_TO_FINE_SUMMARY.json`
- 8 类图：同目录 `figures/`（initial / coarse cloud / final cloud / coarse-vs-fine / region status / actions / metrics / GT overlay）
- Episode：`runs/m4_vlm_scan/experiments/m5_c2f_live{1,2,3,4}_20261123_*`
- 点云附件修复冒烟：`runs/m4_vlm_scan/experiments/m5_c2f_cloudsmoke_20261123_015943`（7 步、1 次真实 API，`pointcloud_views.png` 四面板有点；STOP_BUDGET，仅验证输入渲染，不是 Pilot）

## 12. 结论

Coarse-to-fine 的四个接口（Map / Region / Candidate / VLM）已经在真实 Isaac + 真实 DeepSeek 上跑通：粗扫能建立全局骨架，VLM 能按 Region 选择从未观测的结构，Region-aware 候选能被真实执行，live3 的重建达到 recall@2cm 0.9546。  
但“自主完成”没有实现：两次长跑都死在底盘 2.2–2.3 m 退化，Completion Gate 在 GT 已达标时仍因 completeness 0.668 < 0.69 拒绝 COMPLETE。§7.1 的分带对照表明这不是调阈值能修的：live4 的 completeness/well/direction 全部高于 live3，GT recall 却更低（0.895 vs 0.955），差距集中在 x∈[0.4,0.8] 的远端（0.868 vs 0.996），是 near-base 过滤牺牲远端覆盖的结果。按任务书验收，Autonomous Stop = FAIL；下一轮必须补“结构分带/远端覆盖”类在线证据并做多轨迹 leave-one-out 标定，不能用放宽阈值或把 safety stop 写成 COMPLETE 来掩盖。
