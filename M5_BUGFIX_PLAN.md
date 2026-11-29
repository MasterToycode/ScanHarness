# M5 修复方案（Bugfix Plan）

- 日期：2026-11-27
- 范围：M5 生效主链（`agent_harness/scan_loop_v2.py`、`generic_spatial.py`、`completion_gate_v2.py`、`vlm_live.py`、`coarse_map_view.py`、`scripts/evaluate_m5_scan_experiment.py`）及 real4 产物
- 本轮不改代码、不启动 Isaac、不新增 API 调用；本文只给修复顺序、最小改法、验收标准
- 证据基准：`runs/m5_agent/experiments/agent_real4_20261124_172911/`、`runs/m5_agent/experiments/agent_real3_20261124_170624/`、`runs/m5_agent/evaluation/aircraft_real4/`

## 0. 一句话结论

**先修“完成判定、状态输入、证据导出”三类可信度问题，再谈能力优化和对比实验。**  
real4 的几何结果（recall@2cm 97.41%）成立；但“系统判定完成”的证据链目前不成立，不能直接写进论文。

## 1. 修复原则

1. **只修正确性与可追溯性，不在修复阶段调阈值。** 阈值调整是实验变量，不是 bugfix。
2. **每个修复必须带一个反例测试。** 先用合成数据/回放数据复现错误，再改代码；没有反例测试的修复不算完成。
3. **先冻结配置，再改代码。** 任何运行必须记录“实际生效配置 + 文件 hash”；配置变更与代码变更分开提交、分开验证。
4. **修复前后都要出数。** real4 用旧代码/旧配置和新代码/新配置各离线复算一次，报告两者差异；不能只报修复后。
5. **不把“未观测”修成“已观测”。** 结构门的修复方向是让未观测格子进入分母并显式失败，不是降低阈值让它通过。

## 2. P0：影响论文结论可信度（必须先做）

### P0-1 策略提出的 STOP 可以绕过 V2 完成门

**证据**

- `agent_harness/scan_loop_v2.py:3657-3687`：处理 `DecisionAction.STOP_COMPLETE` 时，如果 `self.completion_gate is not None`，走的是 `_completion_gate_report`（v1 calibrated）和 `_guard_allows`，**没有调用 `completion_v2_gate`**。
- real4 没有命中这条路径（20 次 VLM 意图全部 `CONTINUE`，没有 STOP），但未来任何策略只要输出 `STOP_COMPLETE`，就可能绕过 `--completion-v2-mode enforce`。
- 这与 M5 的卖点“独立完成门决定是否结束”直接冲突。

**影响**

- 策略可以“自己宣布完成”，V2 enforce 失效；论文里“gate decides completion”不成立。
- 如果 D 组（直接 VLM）或 H 组（VLM+harness）输出 STOP，结果不可比。

**最小修复**

- 所有成功出口统一服从当前生效的 V2 verdict：
  - `completion_v2_mode == "enforce"` 时，策略 STOP 只有在 V2 `allowed is True` 时才允许终止；
  - V2 `INCOMPLETE`/`UNKNOWN` 时，STOP 降级为 `CONTINUE`，记录 `stop_denied_by_completion_v2`，继续扫描或进入预算终止；
  - `completion_v2_mode == "shadow"` 时，STOP 仍由 v1/StopGuard 决定，但必须把 V2 verdict 写入 trace，明确标注 shadow。
- 不要保留“v1 允许即可”的分支；v1 只能作为诊断信息。

**验收**

- 新增测试 `test_stop_requires_completion_v2`：构造 v1 allowed=True、V2 allowed=False 的快照，策略输出 STOP，断言循环不终止且记录 `stop_denied_by_completion_v2`。
- 构造 V2 `UNKNOWN`（缺指标）场景，断言 STOP 不终止。
- 构造 V2 allowed=True 场景，断言 STOP 正常终止且 `termination.code=STOP_COMPLETE`。
- 回放 real4：因为没有 STOP，行为应不变；trace 中每个决策增加 V2 verdict 字段。

**工作量**：0.5–1 天。

---

### P0-2 结构门在“未观测”上自动通过

**证据**

- `agent_harness/generic_spatial.py:929-949`：未观测格子的 `hypothesis_confidence` 上限是 `0.55`（hidden）、`0.50`（visible）、`0.15`（open），**永远达不到 0.6**。
- `agent_harness/scan_loop_v2.py:1651-1679`：
  - `eligible` = `observed_surface_count > 0` **或** `hypothesis_confidence >= 0.6`；
  - `region_coverage_fraction = observed_eligible / eligible`；
  - `high_value_unobserved_count` 只统计“未观测且 confidence >= 0.6”的格子。
- 因此：未观测格子被排除出分母 → `region_coverage_fraction` 退化为 1.0；`high_value_unobserved_count` 结构性恒为 0。
- `agent_harness/completion_gate_v2.py:280-303` 的 coverage 检查只使用 `surface_voxel_count`、`undone`、`directional`、`high_value_unobserved`、`band`，**从不检查 `unobserved_region_count`**。
- real4 最终：`unobserved_region_count=11`、`region_coverage_fraction=1.0`、`high_value_unobserved=0`、结构 PASS。

**影响**

- 完成门可以在 11 个完全未观测的格子上宣布 COMPLETE；结构证据是空转的。
- 这是当前最强的“假完成”风险，也是审稿人最容易一眼看穿的问题。

**最小修复**

- 重新定义结构覆盖：
  - `eligible` 改为“目标包围盒内的全部格子”，至少包含所有与已观测表面相邻的未观测格子；
  - `region_coverage_fraction = observed_eligible / eligible_total`；
  - `high_value_unobserved_count` 统计“未观测 + 有结构先验（表面相邻/夹在已观测之间/位于支撑面附近）”的格子，不再依赖 0.6 置信度；
  - 增加 `max_unobserved_regions`（或把 `min_region_coverage` 真正用于 `unobserved_region_count`）。
- 置信度字段只作为排序/解释，不作为“是否纳入分母”的门槛。
- 不要用“把所有空格都判成缺口”来修；只纳入目标包围盒内、与表面有几何关系的格子。

**验收**

- 新增合成测试 `test_structural_gate_unobserved`：54 格中仅 1 格有表面，断言 `region_coverage_fraction ≈ 1/54`、`high_value_unobserved_count > 0`、gate 返回 FAIL。
- 用 real4 最终地图离线复算：在旧逻辑下 coverage=1.0；在新逻辑下必须显著低于 1.0，并且 `unobserved_region_count=11` 至少触发一条失败原因。
- 增加“空场景”反例：没有任何表面时，gate 必须 `UNKNOWN`/`FAIL`，不能 PASS。
- 报告必须同时给“旧口径/新口径”，不能只给新口径。

**工作量**：1–2 天（含回放脚本）。

---

### P0-3 完成门配置 provenance：saturated 配置在运行前 20 秒写入

**证据**

- `configs/completion_gate_v2_saturated.json` 的 `LastWriteTime = 2026-11-24 17:28:51`；real4 episode 目录时间戳 `17:29:11`，相差约 20 秒。
- 相对 `agent_harness/completion_gate_v2.py:142-162` 默认值，saturated 配置放宽了：
  - `min_directional_coverage 0.55 → 0.28`
  - `min_band_coverage 0.45 → 0.20`
  - `max_high_value_unobserved 2 → 8`
  - `max_best_gain 40 → 100`
  - `max_unresolved_high_confidence 0 → 8`
  - `max_cross_view_residual_m 0.03 → 0.06`
  - `max_point_to_plane_m 0.02 → 0.05`
  - `max_pose_drift_proxy_m 0.03 → 0.05`
  - `max_boundary 0.20 → 0.22`
  - `min_region_coverage 0.85 → 0.75`
  - `min_decision_steps 12 → 20`
  - `min_surface_voxels 800 → 1200`
- real4 的 `directional=0.3738`、`band x0=0.3511`、`best_gain=65`：按默认值分别会被 `0.55`、`0.45`、`40` 拒绝。
- `M5_COMPLETION_GATE_CALIBRATION.md`（2026-11-23）明确写：没有 true-positive episode、23 个阈值是工程初值、**不能声称已校准、不能因此放宽阈值**。
- `M5_AGENT_REAL4_COMPLETE.md:5` 写“Agent 自主输出 STOP_COMPLETE”，与事实不符：20 次 VLM 输出全部 `CONTINUE`，停止发生在下一轮循环开始时由 gate 触发（`scan_loop_v2.py:3114-3148`）。

**影响**

- 这是“结果出来后改配置”的典型嫌疑；即使作者没有主观调参，审稿人也会质疑。
- 目前不能把 real4 的 COMPLETE 当作“完成门已校准”的证据。

**最小修复（流程 + 文档，不是调阈值）**

- 把 `completion_gate_v2_saturated.json` 重命名为 `completion_gate_v2_exploratory_20261124.json`，并在文件头/旁边标注“exploratory，不用于论文主结果”。
- 每次运行必须记录：
  - 配置绝对路径；
  - 配置文件 sha256；
  - 全部生效字段的展开值（不是只记路径）；
  - 代码版本的 manifest hash。
- 评估器读取并打印这些字段；配置 hash 不等于预注册 hash 时，run 标记 `protocol_status=exploratory`，自动排除出主表。
- 报告口径改为：“含真实 VLM 决策的扫描系统，由独立 CompletionGateV2 自动判定结束；VLM 本身未提出停止。”
- real4 用两套配置各离线复算一次：
  - 默认配置 → 预期 `INCOMPLETE`；
  - 预注册配置（修复 P0-2 后重新定义）→ 以实际为准；
  - 两者都写进报告，不隐藏。

**验收**

- `m4_2_loop.json` 和 `demo_acceptance.json` 含 `completion_v2_config_path`、`completion_v2_config_sha256`、`completion_v2_config_values`。
- 评估 CSV 含 `protocol_status`；非预注册配置的 run 不能进入主表。
- 报告不再出现“Agent 自主输出 STOP_COMPLETE”；改为“gate 判定结束、VLM 建议 CONTINUE”。

**工作量**：0.5 天（流程/脚本）+ 0.5 天（复算/改报告）。

---

### P0-4 评估导出把 V2 enforce 写成 V1 shadow

**证据**

- `runs/m5_agent/evaluation/aircraft_real4/VLM_DECISION_TRACE.jsonl` 是 **0 字节**。
- `scripts/evaluate_m5_scan_experiment.py:164-214` 期望 `vlm/step_*/attempt_*/decision.json`；real4 的 live 产物只有 `global_intent.json`、`compile_report.json`、`run_meta.json`，`decision.json` 数量为 0。
- `scripts/evaluate_m5_scan_experiment.py:322-348` 只读 `completion_gate`（v1），完全忽略 `completion_v2_gate`。
- 结果：`GREEDY_VS_VLM_RESULTS.csv` 写 `gate_mode=shadow`、`gate_final_status=OPERATIONALLY_COMPLETE`，而实际生效的是 V2 `enforce` + `COMPLETE`。

**影响**

- 论文表格会把“实际 enforce 的 V2”写成“v1 shadow”，这是错误归因。
- VLM 决策轨迹为空，无法做“模型看到了什么/选了什么/执行了什么”的逐条分析。

**最小修复**

- 评估器改为读取：
  - `global_intent.json`（原始意图）
  - `compile_report.json`（编译后的动作/候选）
  - `run_meta.json`（执行结果、validator 状态）
  - `m4_2_loop.json`（V2 verdict、终止原因）
- 输出一张统一表：`raw_intent`、`compiled_action`、`executed_action`、`execution_status`、`v2_verdict`、`v2_allowed`、`termination_role`。
- CSV 主列改为 `completion_v2_gate`；v1 只作为 `legacy_gate_shadow` 附列。
- `gate_mode` 从运行配置读取，不允许 evaluator 自己猜。
- 对缺失字段明确写 `null` + `unavailable`，不填 0。

**验收**

- 重新导出 real4：`VLM_DECISION_TRACE.jsonl` 至少 20 行（每次调用一行），`24` 个执行步骤都有 `v2_verdict`。
- CSV 显示 `gate_mode=enforce`、`gate_final_status=COMPLETE`、`v2_allowed=true`，且 `legacy_gate_status=OPERATIONALLY_COMPLETE` 作为附列。
- 行数与 `m4_2_loop.json` 的 `decision_steps`、`vlm_calls` 对得上。
- 新增契约测试：缺 `decision.json` 时 evaluator 不能静默产出空 trace；必须报错或回退到 `global_intent.json`。

**工作量**：1 天。

---

### P0-5 运行 provenance 错标 + 候选评分配置漂移

**证据**

- `configs/m3_agent.yaml:107` 写 `free_unknown_weight: 0.5`，覆盖 `agent_harness/candidates.py:152` 的默认 `0.05`；real4 的 `harness_config` 记录的是 `0.5`。
- CLAUDE.md 明确写：候选收益已修为 `free_unknown_weight=0.05`，“不要再回到 0.5”；M4-1 的已知问题就是 free-unknown 主导、模型反复选 overview。
- real4 最后 8 步中 `gc_pool_m2b1_overview_a02_d-0.12` 被选了 4 次，新增表面分别为 55/12/5/45/1/16/7/20 量级；这与“overview 候选被 free-unknown 抬高”一致，但不能单独归因。
- real4 的 `harness_config` 还记录 `policy_type: legacy_greedy`、`region_profile: fuselage`、`fallback_policy: legacy_greedy`，而实际策略是 `generic_c2f` + DeepSeek；这是 provenance 错标，不是行为错误，但会让复现者误判。

**影响**

- real4 的候选排序不是项目声称的 0.05 配置；与旧实验不可直接比。
- provenance 错标会让审稿人/复现者无法确认实际策略。

**最小修复**

- 把 `configs/m3_agent.yaml` 的 `free_unknown_weight` 改回 `0.05`（或删除该覆盖，用默认值）；在运行配置里记录“来源：默认/文件覆盖”。
- 修正 `harness_config` 的 `policy_type`/`region_profile`/`fallback_policy`，按实际策略类名和实际区域系统写入；不要沿用 aircraft 的 fuselage 标签。
- 候选打分增加单元测试：构造 `free_unknown_voxels` 很大、`surface_voxels` 很小的候选，断言 `free_unknown_weight=0.05` 时它不会主导排序；0.5 时能复现旧行为（作为回归测试）。
- 用 real4 的候选池离线重排一次，比较 0.05 与 0.5 的 top-1/top-5 差异；只报告差异，不重跑 API。

**验收**

- 新 run 的 `harness_config.free_unknown_weight == 0.05`，且记录 `source`。
- `policy_type` 为实际策略名，`region_profile` 为 `generic`（或实际值）。
- 离线重排报告：0.05 与 0.5 的候选排序差异、被选候选的变化；若差异大，real4 需要在新配置下重跑一次再进主表。

**工作量**：0.5 天（改配置/标签）+ 0.5 天（重排/验证）。

## 3. P1：影响输入/决策正确性（P0 之后做）

| # | 问题 | 证据 | 影响 | 最小修复 | 验收 |
|---|---|---|---|---|---|
| P1-1 | VLM 环境摘要全为 null | `agent_harness/vlm_live.py:1450-1461` 读顶层 `occupied_voxels` 等；real snapshot 的实际字段在 `occupancy_summary` / `obstacles` 下；7 个投影字段全 null | 模型看不到障碍物数量、自由/未知体素、工作区边界；可能做出不可达/碰撞风险决策 | 按真实 schema 读取 `occupancy_summary.{free,occupied,unknown,unknown_fraction}`、`obstacles.count/bbox`、`bounds_*`；保留 `unavailable` 语义 | real4 快照投影后 7 个字段非 null；新增“有地图数据时提示词不得全空”的契约测试 |
| P1-2 | 附件渲染失败会重发上一帧图片 | `agent_harness/vlm_live.py:1283-1325` 渲染失败直接 `return []`，不清 `self._image_payloads`；`:1327-1344` 和 `agent_harness/global_planner/policy.py:61-75` 继续读旧缓存 | 模型可能基于过期图像决策；证据链错位 | 每轮先清空 payload，再构造消息；图片带 `map_version`/`step` 校验；失败时显式发“无图”而不是旧图 | 注入渲染失败，断言消息里 0 张图且 `images_unavailable=true`；正常路径图片版本与 step 一致 |
| P1-3 | 粗图把 UNKNOWN 当 FREE | `agent_harness/coarse_map_view.py:136-147` 注释写 `SURFACE > UNKNOWN > FREE`，代码 `SURFACE=3, FREE=2, else=1` + `np.maximum.at`，FREE 赢 UNKNOWN | 粗图摘要虚高；可能影响 coarse readiness/提示词 | 改为 `SURFACE=3, UNKNOWN=2, FREE=1`，或显式三态聚合（含 unknown 比例） | 合成 1 FREE + 63 UNKNOWN → 输出 UNKNOWN、observed_fraction 1/64；新增测试 |
| P1-4 | 物体坐标系更新后区域 ID 漂移 | `agent_harness/generic_spatial.py:430-471` `stable_update` 用新 `origin/axes` 但保留旧 `frame_id`、version+1；区域 ID 是 `obj_<frame_id>_l0_<ix>_<iy>_<iz>` | 同一 ID 可能指向移动后的世界格子；历史/假设错绑 | 方案 A：episode 内冻结轴对齐 frame；方案 B：frame 版本进入 ID，历史按版本迁移/失效；方案 C：更新时重算所有区域并标记 stale | 合成 origin 移动 0.2 m，断言旧 ID 不继承新位置；或断言 ID 带版本且历史被标记 stale |
| P1-5 | 预测收益与实际执行候选可能配错 | `agent_harness/scan_loop_v2.py:4445-4481` 用 `candidate_id`（选中）取预测，`executed_candidate_id` 可能不同；`prediction_error` 用选中候选的预测 | 反馈/学习信号错误；分析“预测准不准”时不可信 | 按 `executed_candidate_id` + 几何身份取预测；选中的预测另存；`prediction_error` 明确标注配对来源 | 构造“选中 A、执行 B”的场景，断言 `predicted_*` 来自 B、`selected_predicted_*` 来自 A；real4 回放检查配对 |
| P1-6 | band coverage 是点数均衡，不是表面覆盖 | `agent_harness/scan_loop_v2.py:1257-1275` 按 `cell[0]` 累加 `observed_surface_count`，除以 total 再乘 `n_bands` | 每段只拍顶部也能拿高分；不能证明底部/端部覆盖 | 改为“每 band 已观测表面体素 / 该 band 目标包围盒内表面体素（含未观测）”或“已观测/（已观测+未观测表面）” | 合成“每 band 只观测顶部”场景，新指标显著低于旧指标；real4 新旧口径并列报告 |
| P1-7 | 同一快照里两套 readiness 阈值 | `agent_harness/scan_loop_v2.py:1186-1197` 用 0.4/13；`agent_harness/generic_spatial.py:105-106` 默认 0.6/2；step 9 同一 payload 中 `coarse_readiness.conditions.direction_coverage=true` 而 `ready_metrics.conditions.direction_coverage=false` | 阶段切换/报告口径不一致；复现者不知道信哪个 | 只保留一个 source of truth：`generic_spatial` 的常量作为默认，`scan_loop_v2` 显式传入并记录；删除重复字段或标注 `diagnostic_only` | 同一快照只出现一套 readiness 判定；新增契约测试断言两个字段一致 |
| P1-8 | real3 的失败恢复不够 | `agent_harness/scan_loop_v2.py:3207-3218` fallback 只覆盖 6 个错误码；`:3156-3184` 不回传 validator 错误；real3 step 24 因 stale candidate 异常、step 25 因 `candidate_known_failed` 累计 3 次 → STOP_UNCERTAIN | 单次坏候选可能耗尽 `policy_errors`，导致“策略失败”而非“候选失败” | 把 `candidate_known_failed`/`candidate_not_in_snapshot` 纳入可恢复 fallback；把 validator 错误摘要回传下一轮 prompt；stale ID 先映射到当前池或丢弃 | 回放 real3：step 24/25 应恢复而不是 STOP_UNCERTAIN；新增“坏候选不增加 policy_errors”测试 |
| P1-9 | 绝对阈值不可跨物体 | `configs/completion_gate_v2_saturated.json` `min_surface_voxels=1200`；`M5_OBJECT_METRICS.csv` mug `point_count=1145` | 同一配置下 mug 永远无法通过 surface 门槛；object-agnostic 不成立 | 把绝对阈值改为“相对物体尺度/预计表面体素”的分位数或比例；保留绝对下限作为安全网；按物体报告 | mug 在新配置下可达到 COMPLETE/或明确说明“小物体需要单独配置”；报告给出每物体阈值敏感性 |
| P1-10 | provenance/测试/manifest 不齐 | `M5_SHA256_MANIFEST.txt` 10/37 文件 stale；3/1656 测试失败（2 个 prediction_error 符号 + 1 个 coarse map）；`target_mask_source` 在 run 产物中 0 次出现；无 git | 无法证明“报告对应哪版代码”；审稿人无法复现；oracle mask 未披露 | 重新生成 manifest；修 3 个测试；run 产物写入 `target_mask_source`、`pose_source`、`config_sha256`；每次主实验打 tag/hash | 全绿 1656+；manifest 37/37 匹配；run 元数据含 `target_mask_source=oracle_semantic` |

## 4. P2：结构性债务（修复后、实验前不做）

1. `agent_harness/scan_loop_v2.py` 4,280 行，`_run_impl` 2,565–4,287 约 1,722 行；14 个裸 `except Exception`。  
   **现在不要重构**：大改会改变行为，破坏与 real4 的可比性。等论文主结果冻结后，再按阶段拆函数。
2. 旧 aircraft 路径与 generic 路径并存（`agent_harness/**` 里 37 处 `fus_`/aircraft/fuselage）；`region_profile: fuselage` 仍出现在 generic run 的配置里。  
   **修复 P0-5 的标签**即可；不要在本轮删除旧路径。
3. `scripts/demo_m5.py` 用 PowerShell CIM 查询 Isaac 进程；`existing_isaac_pids` 可能误判；`runs/m5_demo/` 从未产生真实 `demo_acceptance.json`。  
   **演示验收**应在修复后真实跑一次，不要把 real4 的实验产物当 demo 验收。

## 5. 修复顺序与验收门

| 阶段 | 内容 | 预计 | 出口条件 |
|---|---|---|---|
| S0 冻结 | 配置 hash、manifest、测试基线、real4 旧口径复算 | 0.5 天 | 三个文件（config/manifest/test）可复现；real4 旧口径数字固定 |
| S1 完成门 | P0-1 + P0-2 + P0-3 | 2–3 天 | 反例测试通过；real4 默认配置复算为 INCOMPLETE/UNKNOWN；STOP 不能绕过 V2 |
| S2 导出 | P0-4 + P0-5 | 1.5 天 | trace 非空；CSV 以 V2 为主；provenance 正确 |
| S3 输入 | P1-1 ~ P1-4 | 2 天 | env 非 null；图片版本正确；粗图三态正确；frame 不漂移 |
| S4 反馈 | P1-5 ~ P1-8 | 2 天 | 预测/执行配对；band 新口径；readiness 单源；real3 回放可恢复 |
| S5 收口 | P1-9 + P1-10 + 全量测试 | 1 天 | 1656+ 全绿；manifest 37/37；阈值按物体可解释 |
| S6 复验 | 3 条真实 run（或离线回放 + 1 条真实） | 0.5–1 天 | 3/3 遵守 V2；无 bypass；报告新旧口径 |

**总计：约 6–8 个工作日**（不含排障和 Isaac 运行等待）。  
**在 S1/S2 通过前，不要启动主对比实验。** 否则实验测的是“带 bug 的系统 vs 另一个系统”，结论不可归因。

## 6. 必须新增的测试清单

- [ ] `test_stop_requires_completion_v2`
- [ ] `test_structural_gate_unobserved`（54 格仅 1 格有表面 → FAIL）
- [ ] `test_structural_gate_empty_scene`（无表面 → UNKNOWN/FAIL）
- [ ] `test_completion_v2_config_provenance`（hash/values 写入 run）
- [ ] `test_evaluator_reads_v2`（缺 `decision.json` 不静默空 trace）
- [ ] `test_env_summary_not_null`
- [ ] `test_image_cache_cleared_on_render_failure`
- [ ] `test_coarse_unknown_priority`
- [ ] `test_frame_id_no_drift`（origin 移动 0.2 m）
- [ ] `test_prediction_actual_pairing`
- [ ] `test_band_coverage_not_top_only`
- [ ] `test_single_readiness_source`
- [ ] `test_bad_candidate_recovery`（`candidate_known_failed` 不耗 `policy_errors`）
- [ ] `test_object_relative_gate_thresholds`（mug 1145 vs 1200）

## 7. 不做什么

- **不要**为了让 real4 变成 COMPLETE 而继续放宽阈值；修复方向是让未观测显式失败。
- **不要**在修复阶段同时改候选生成、提示词、运动控制；一次只改一类，保留可归因性。
- **不要**用 real4 的 COMPLETE 作为“完成门已校准”的证据；它只是“在 exploratory 配置下通过”。
- **不要**把 `target_mask_source=oracle_semantic` 隐去；论文必须写明这是 oracle 感知条件。
- **不要**在没有 pre-registration 的情况下跑 6 物体主实验；先修证据，再跑。

## 8. 开工第一步（2 分钟）

先打开 `agent_harness/scan_loop_v2.py:3657-3687` 和 `agent_harness/scan_loop_v2.py:1651-1679`，把“STOP 旁路”和“结构门空转”两段代码各复制到一个新测试文件里，先写失败断言，不改实现。  
**今天的验收：两个测试先红。** 红了再修，修完再谈优化和实验。

## 附录 A：GPT 意见核验结论（采信/修正）

**采信（已用产物复核）**

- “VLM 没有自己宣布完成，20 次建议全是 CONTINUE”：正确；停止发生在下一轮 gate 检查。
- “结构门 coverage=1、high-value=0 不能证明结构完整”：正确，且比 GPT 说的更严重——`unobserved_region_count` 根本没被检查。
- “VLM 环境摘要 7 个字段全 null”：正确；真实字段在 `occupancy_summary`/`obstacles` 下。
- “渲染失败可能重发上一帧图片”：代码路径正确；real4 未证明实际发生。
- “评估导出把 V2 enforce 写成 V1 shadow”：正确；`VLM_DECISION_TRACE.jsonl` 为 0 字节。
- “粗图 UNKNOWN/FREE 优先级反了”：正确。
- “frame 更新后同一区域 ID 可能指向不同位置”：正确。
- “预测收益与实际执行候选可能配错”：正确。
- “跨物体 GT 配对按组内顺序，不可信”：正确。
- “band coverage 是点数均衡，不是真实覆盖”：正确。
- “绝对阈值不可跨物体”：正确；mug 1145 < 1200 是现成反例。
- “Chamfer 一侧 GT 采样、一侧 GT 三角面”：正确，必须在论文里写定义。
- “oracle mask + sim FK 是理想感知”：正确；`m2b/platform/isaac_sim.py:791-823`。
- “公平性五条、G/D/D+I/H、固定预算与停止分离”：方向正确，采纳。

**修正/补充**

- **动作计数不精确**：GPT 写“24 decisions = 23 SELECT + 1 VERIFY”；实际 session 是 21 SELECT + 2 EXPAND + 1 REVISIT，step_log 是 23 SELECT + 1 REVISIT。差异来自 2 次 EXPAND 是“扩池后重问”的中间尝试，不是最终执行。不影响结论，但说明它没有逐文件对齐。
- **“18 次细扫全部新增表面”不完整**：24 个执行步骤全部 `new_surface_voxels>0`（合计 2,914），不只是 18 次细扫。
- **漏掉配置漂移**：`free_unknown_weight=0.5`、`harness_config` 错标 `legacy_greedy/fuselage`、saturated 配置 20 秒前写入、manifest 10/37 stale、3 个测试失败——这些都应进 P0/P1。
- **D+I 不是“零 harness”**：它使用 harness 产生的状态/候选，只能回答“同信息下编排的增量”，不能回答“整套 harness 的总价值”；论文里必须分开写。
- **24 次请求上限可能截断重试**：real4 用 20 次调用完成 18 个细扫决策（2 次 EXPAND 重问）；若 D 组也遇到扩池/重试，24 上限会改变预算。应按“attempt”计费并给两组同样的重试预算。
- **“6 物体 ×3 初始化”不是统计保证**：6 个物体只能支持“跨物体 pilot”，不能支持“通用性已证明”；论文措辞要降到“6 个未见物体的受控评估”。

**总评**

GPT 的审计**约 80% 可采纳**，最强的三点（VLM 未停止、结构门空转、评估导出错位）都成立；最弱的是实验设计的公平性细节和配置 provenance。它没有推翻 real4 的几何结果，但足以否定“完成门已校准/系统已自主完成”的表述。修复优先级应按本文 P0-1 → P0-2 → P0-3 → P0-4 → P0-5，而不是先跑对比实验。
