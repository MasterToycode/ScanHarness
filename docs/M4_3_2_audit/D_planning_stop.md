# D · 规划与停止语义只读审计（M4-3.2 Batch0）

- 审计对象：`agent_harness/scan_loop_v2.py`（1702 行）、`agent_harness/global_planner/{policy,compiler,contracts}.py`、`agent_harness/{executor,motion_backend,motion_wiring,stop_guard,completion,state}.py`、`scripts/run_m4_3_1_{memory_ablation,geometry_ablation,stop_consistency}.py`、`scripts/evaluate_m4_3_1_ablation.py`、`runs/m4_3_1/**`、`runs/m4_2/m431_*/`、`docs/M4_3_1_*.md`
- 方式：只读。源码用 read/grep，实验数字全部由 `runs/` 下 JSON 现算（`m4_2_loop.json`、`snap_*.json`、`candidates_s*.json`、`execution_results/*.json`、`memory_ablation.json`、`geometry_ablation.json`、`stop_consistency.json`）。文档数字只用于对照，冲突处以数据为准并单独列出（§2.3）。
- 统计口径说明：`steps_run` 是已执行步数；`decision_steps` 是"决策轮次"，含被校验器拒绝的轮次，因此 `A2_s2` 会出现 `steps_run=1 / decision_steps=3`。

---

## 0. 一句话结论

真实闭环里规划链只走通了 **SELECT_VIEW 一条路**：全部 141 条 step 记录中 SELECT_VIEW 135 条，EXPAND_CANDIDATES 1 条（且必崩），REVISIT_REGION 0 条，STOP_COMPLETE 0 条；StopGuard 在 33 次真实 loop 中 `allowed=true` 出现 0 次。A2 的 12/8/1 步不是模型能力差异，而是 **1 个签名 bug（EXPAND 必崩）+ 1 个证据有效性死锁（同一 ref 连续 3 次被拒）+ 1 次正常预算耗尽**；实际收益只以步级体素增量落盘，没有按候选或 patch 回填。

---

## 1. 调用链（真实代码路径）

```text
AgentScanLoopV2.run()                                   agent_harness/scan_loop_v2.py:776
│
├─ simulator.reset()                                    scan_loop_v2.py:785
├─ observation = simulator.observation()                scan_loop_v2.py:800
├─ remaining = max(0, max_steps - step)                 scan_loop_v2.py:824
│   └─ [预算分支] _guard_report(budget_exhausted=True)  scan_loop_v2.py:826
│       └─ 直接返回 termination STOP_BUDGET "max_steps reached; ..."   :845
│
├─ evidence = harness.build_decision_evidence(obs)      scan_loop_v2.py:854 → harness.py:513
├─ pool = viewpoint_manager.generate(...)               scan_loop_v2.py:869-883
├─ world_model.update_from_observation(...)             scan_loop_v2.py:897
├─ snapshot = snapshot_builder.build(... recent_decisions=list(self._decision_history))   :918-933
├─ _bind_live_context(live objects → RealVLMPolicy)     scan_loop_v2.py:947 → vlm_live.py:844
├─ guard_report = _guard_report(snapshot, remaining, pool, failures)   :960（包装 stop_guard.evaluate :583-604）
│   └─ 强制分支 :978-1037：STOP_BUDGET / STOP_EXECUTION_FAILURE / STOP_NO_FEASIBLE_VIEW 直接终止；
│       OPERATIONALLY_COMPLETE and allowed → STOP_COMPLETE
│
├─ chooser.decide(snapshot_dict)                        scan_loop_v2.py:1061
│   └─ GlobalReconstructionPolicy.decide                global_planner/policy.py:187
│       ├─ RealVLMPolicy.decide（prompt + tools + images）vlm_live.py:848
│       │   └─ HTTP 请求                                vlm_live.py:1356（tool 轮 :1224-1264）
│       ├─ _parse（包装解包/控制字段禁用/{intent_invalid.json}）policy.py:106 / :141 / :148-157
│       └─ compile_intent(strict=True)                  policy.py:170 → compiler.py:193
│           （snapshot 版本、候选存在/可行、patch/region 存在、STOP_COMPLETE 证据）
│
├─ validator = DecisionValidator(snapshot)              scan_loop_v2.py:1066 → decisions.py:442
│   └─ 10 项检查；失败 → errors.append("decision rejected at step ...")  :1070-1096
│       三次都失败 → policy_errors>=3 → STOP_UNCERTAIN   :1114
│
├─ EXPAND_CANDIDATES 分支                               scan_loop_v2.py:1168-1275
│   ├─ _expand(...)                                     scan_loop_v2.py:1656
│   │   └─ viewpoint_manager.expand(...)                :1679 —— 传 requested_patch_ids，
│   │      但签名是 target_patch_ids（viewpoint_manager.py:268）→ TypeError → return None :1685-1687
│   └─ None → termination STOP_NO_FEASIBLE_VIEW "EXPAND_CANDIDATES could not add feasible candidates" :1178
│
├─ executor_outcome = executor.execute(legacy_decision, context, pool, ...)   :1387 → executor.py:184
│   ├─ 版本/陈旧校验                                    executor.py:198-214
│   ├─ _resolve_candidate（候选/位姿/可行性）            executor.py:439
│   └─ plan + backend.execute                            executor.py:498-540 →
│       IsaacMotionBackend.execute                      motion_wiring.py:338
│       └─ IsaacPosePlanner.plan（standoff 试探/A*/IK/净空）motion_wiring.py:314
│       └─ HonestExecutionConfig 复核（位姿误差/臂到达/观测有效）:404-465
│
├─ [融合 + 增益] surface_before=target_map.n_surface     scan_loop_v2.py:1504-1510
│   └─ simulator.update(observation, raw)               scan_loop_v2.py:1513
│       record.new_surface_voxels = max(0, after-before) :1520
│       record.new_free_voxels  = max(0, after-before)   :1521
│
├─ session 落盘（world/snapshot/decision/execution/candidates/metrics/link）  :1430-1502
├─ 失败/无移动阶梯：failures>=3 → STOP_EXECUTION_FAILURE :1570-1572；non_moving>=4 → STOP_UNCERTAIN :1580-1588
└─ _termination(...)（含 stop_report / aggregates）      :632-678 → LoopResultV2 :1590-1619
```

### 1.1 容易搞错的两条旁路

1. **编译发生在 policy 内部，不是 loop 的独立一步**（`policy.py:170`）。所以契约违规在 `GlobalReconstructionPolicy.decide()` 里抛错或返回无效 decision，loop 只看到"无有效决策"，看不到"编译失败"。`A2_s1` 的 `intent` 编译成功、`A2_s2` 编译成功但校验失败，是两条不同的失败路径。
2. **运动后端不是由 YAML 开关决定的**。`harness_config.motion_backend.enabled=false`（见 `runs/m4_3_1/A2_s1.log` 的 harness_config）只关掉 `plugins.py` 的插件行；真实执行路径由 `scripts/run_m4_2_live_scan.py:534-535` 直接构造 `IsaacPosePlanner` + `IsaacMotionBackend(HonestExecutionConfig())`。因此"诚实执行判定"在 M4-3.1 是开着的，而 YAML 上看起来是关的。

### 1.2 各步骤配置开关（默认值 vs live 路径实际值）

| 阶段 | 开关位置 | 默认（`configs/m3_agent.yaml`） | M4-2/M4-3.1 live 实际 |
|---|---|---|---|
| 重建证据 | `plugins.reconstruction_evidence` | `enabled: false` :97 | **强制开** `scripts/run_m3_2_2_episode.py:116` |
| 候选 provider | `plugins.candidate_provider` | `false` :112 | **强制开** `:117`（max 72 / 检查 48） |
| 世界模型 | `plugins.world_model` | `false` :155 | **强制开** `:119` |
| 决策 + 校验 | `plugins.decision` | `false` :137 | **强制开** `:123`（`stop_guard_mode: enforce`） |
| session 落盘 | `plugins.session` | `false` :163 | 默认开，`--no-session` 关 `:124-127` |
| 观测质量 | `plugins.observation_quality` | `false` :175 | 仅 `--quality` 开 `:120-121` |
| 逐步录制 | `plugins.recording` | `false` :194 | 仅 `--record-steps/--integrity` `:128-135` |
| 多分辨率 | `plugins.multiresolution` | `false` :205 | 仅 `--multires-mirror` |
| StopGuard | `plugins.stop_guard` + `stop_guard:` 段 | `enabled: true` :120；`max_recent_failures: 3` :133 | 全程 `enforce`（`decision.stop_guard_mode` :181） |
| 完成控制器 | `completion_controller` | `enabled: true, allow_stop_complete: false` :67-71 | **从不被调用**（见 §6） |
| 运动后端 | `plugins.motion_backend` | `false` | 插件行关闭，但 live 脚本直接构造 honest backend |

---

## 2. M4-3.1 三个实验的真实统计

### 2.1 真实 Isaac 闭环（A 基线，12 次）

数据源：`runs/m4_2/m431_*/m4_2_loop.json` 的 `loop.termination` 与 `loop.steps`；stdout 在 `runs/m4_3_1/*.log`；session 在 `runs/m3_2_2/scan_session/run_m431_*/`。

| 组-种子 | episode_id | steps_run | 实际执行成功 | decision_steps | 终止码 | 关键佐证 |
|---|---|---|---|---|---|---|
| A0-s1i | `m431_A0_s1i_20261119_174118` | 12 | 12 | 12 | `STOP_BUDGET` | 12 步全 executed_ok；指标 completeness 0.5522 / reliability 0.3562 / frontier 1000 / best_gain 189.8 |
| A0-s2 | `m431_A0_s2_20261119_180327` | 12 | 12 | 12 | `STOP_BUDGET` | 指标与 s1i 逐值相同 |
| A0-s3 | `m431_A0_s3_20261119_181737` | 12 | 11 | 12 | `STOP_BUDGET` | 1 次 `pose_error_exceeded`（0.2124 m > 0.20），`failure_reason=null` |
| A1-s1 | `m431_A1_s1_20261119_183036` | 12 | 9 | 12 | `STOP_EXECUTION_FAILURE` | 9/10/11 步连续 `base_tilt_exceeded` |
| A1-s2 | `m431_A1_s2_20261119_183706` | 12 | 9 | 12 | `STOP_EXECUTION_FAILURE` | 同 s1，逐值相同 |
| A1-s3 | `m431_A1_s3_20261119_184408` | 12 | 9 | 12 | `STOP_EXECUTION_FAILURE` | 同 s1 |
| A2-s1 | `m431_A2_s1_20261119_162946` | 8 | 7 | 8 | `STOP_NO_FEASIBLE_VIEW` | 第 7 步被拒（`invalid_evidence`+`unavailable_evidence`）；第 8 步 EXPAND → `expand_failed` |
| A2-s2 | `m431_A2_s2_20261119_164114` | 1 | 1 | 3 | `STOP_UNCERTAIN` | 第 1/2/3 步同一 ref 连续被拒；4 次 API 调用 |
| A2-s3 | `m431_A2_s3_20261119_164957` | 12 | 12 | 12 | `STOP_BUDGET` | 无拒绝、无执行失败 |
| GT-A0 | `m431_GT_A0_20261119_185102` | 12 | 12 | 12 | `STOP_BUDGET` | — |
| GT-A1 | `m431_GT_A1_20261119_190411` | 12 | 9 | 12 | `STOP_EXECUTION_FAILURE` | 9/10/11 步 `base_tilt_exceeded` |
| GT-A2 | `m431_GT_A2_20261119_191030` | 11 | 10 | 12 | `STOP_BUDGET` | 第 9 步被拒（2 个 ref 同时无效）；第 10 步 `arm_ik_failed_at_actual_base` |

补充口径：
- `A2-diag`（`m431_A2_diag_20261119_164610`）2/2 `STOP_BUDGET`，是诊断跑，不计入基线。
- 早期 A0 调试跑：`m431_A0_s1_170902` 3 步/5 轮 `STOP_UNCERTAIN`；`s1b/s1c` 0 步/2 轮 `STOP_UNCERTAIN`；`dbg` 与 `s1d~s1g` 各 1 步/0 轮 `STOP_BLOCKED`（reason = `legacy planner pose has no matching checked candidate (nearest inf m)`，由 `scripts/run_m4_2_live_scan.py:423` 产生），payload 里 `blocked_reason` 为空。
- 全部 22 个 `m431_*` loop 中共 141 条 step 记录：SELECT_VIEW 135、STOP_BLOCKED 5、EXPAND_CANDIDATES 1；执行状态 executed_ok 121 / execution_failed 14；`validation_ok` 141/141 全 true（被拒轮次根本不进 steps 数组，只进 `errors`）。

### 2.2 三个离线消融（真实 API、无 Isaac、无执行，因此没有终止码）

| 实验 | 产物 | 组别 | 轮次（=真实 API 调用） | 结果 |
|---|---|---|---|---|
| 记忆消融 A | `runs/m4_3_1/memory/m431_mem1/memory_ablation.json` | p0_none / p1_failures / p2_recent3 / p3_recent12，6 个状态 | 6×4 = 24 | p0 6/6 合法、gaps 32、refs 43、tokens 63001；p1 5/6（`snap_007_map0007` 报 `ValueError: a structural gap must name a region_id or patch_id`）、gaps 37；p2 5/6 同错；p3 6/6、tokens 63123 |
| 记忆消融 B | `runs/m4_3_1/memory/m431_mem2/memory_ablation.json` | 同上，3 个状态 | 3×4 = 12 | 全 12 轮合法；gaps 27/15/17/12；tokens 38018/38058/38375/**38375**；动作全 SELECT_VIEW；repeat 率 0.0 |
| 几何消融 | `runs/m4_3_1/geometry/m431_geom{,2,3,4}/geometry_ablation.json` | b0_plain / b1_geometry / b2_geometry_priority | 9 + 3 + 3 + 6 = 21 | geom/geom2/geom3 三轮为 no-op（同 prompt token）；geom4（2 状态）b0 gaps 9/tokens 18775、b1 gaps 14/20736、b2 gaps 15/25745 |
| 停止一致性 | `runs/m4_3_1/stop/m431_stop/stop_consistency.json` | coverage_gap / quality_conflict / unobserved_region / satisfied / blocked / budget_exhausted（同一真实快照派生） | 6 | 6/6 `recommendation=CONTINUE`；satisfied→SELECT_VIEW（validator_ok）；blocked→`ValueError: a structural gap must name a region_id or patch_id`；其余 4 组均 SELECT_VIEW/EXPAND，**没有一次运行 StopGuard**（脚本内 grep 无 StopGuard 引用） |
| 离线 GT 评价 | `runs/m4_3_1/eval/gt1/gt_eval.json` | 3 朵点云（A0/A1/A2） | 0（纯离线） | 仅 GT 关联，不参与停止判定 |

M4-3.1 自身 API 调用合计 **63 次**（24+12+21+6）。`runs/m4_2_3/benchmark/{m431_probe,m431_recheck}` 的 18 次属于 M4-2.3 基准，不计入。

**实验设计缺陷（两条，均影响结论强度）**：
1. `stop_consistency.py` 根本没接 StopGuard（`run_variant` 只跑 policy+validator，`:174-214`），报告 §6.2 的"停止一致性"实际测的是"VLM 是否提议停止"。
2. 记忆消融的 p2/p3 在 `m431_mem2` 上 prompt token 完全相同（38375）：源快照只有 ≤3 条 `recent_decisions`，`_history_variant` 只做截断不补造（`scripts/run_m4_3_1_memory_ablation.py:46-53`），"3 vs 12"两档在构造上等价；`repeat_candidate_rate=0` 也是构造性 0（注入历史里没有候选 id，判定见 `:96-103`）。

### 2.3 文档数字 vs 数据（冲突以数据为准）

| 文档说法 | 实际数据 | 结论 |
|---|---|---|
| `docs/M4_3_1_EXPERIMENT_REPORT.md:148` A2_s2 "1 步" | `steps_run=1` 但 `decision_steps=3`、4 次 API | 口径混淆，需写"执行 1 步 / 决策 3 轮" |
| 同上 §6.5 A2_s2 原因 "连续 3 次契约拒绝（unknown_candidate/candidate_infeasible 类）" | 实际码为 `invalid_evidence` + `unavailable_evidence`，同一 ref | **错误归因** |
| 同上 A2_s1 "8 步 STOP_NO_FEASIBLE_VIEW"（暗示没有可行候选） | 实际是 `expand()` 签名 TypeError（代码 bug） | **错误归因** |
| `docs/M4_3_1_IMPLEMENTATION_REPORT.md:9` 候选新增 `target_region_ids` | 9,144/9,144 候选该字段为空；同文件 `:58` 自认"仍为空" | 内部自相矛盾 |
| 同文件 `:11/:20` "STOP_UNCERTAIN 不再立即终止、持久缺口升级 STOP_BLOCKED" | `scan_loop_v2.py:1025` 用未定义变量 `unseen` → NameError，分支不可用，从未被执行 | 未实现/未验证 |
| 同文件 `:82` "每次被拒 attempt 打印 `[m4-3.1] step N attempt M rejected`" | `runs/m4_3_1/A2_s1.log`、`A2_s2.log` 中无此行（只有 `[m3-2.2] expand failed` 与末尾 `M4_2_RESULT`） | 文档与产物不符 |
| `docs/M4_3_1_AUDIT.md:61,70` 把"增益未回灌候选"列入修复清单第 5 条 | 代码未实现（§6） | 遗留 |

---

## 3. A2 三次失败的逐步复盘

### 3.1 A2-s1（8 步终止）：EXPAND 分支签名不匹配

| step | 动作/决策 | 校验结果 | 执行 | 证据 |
|---|---|---|---|---|
| 0–6 | SELECT_VIEW ×7 | ok | executed_ok ×7（new_surface 661/246/79/282/338/469/265） | `runs/m3_2_2/scan_session/run_m431_A2_s1_20261119_162946/.../execution_results/exec_step000..006.json` |
| 7 | SELECT_VIEW（`gc_dir_p_13_9_6_00_045_+0.00#2`） | **拒绝**：`invalid_evidence` + `unavailable_evidence`，ref=`reliability.patch_p_10_10_6.reliability_score` | 未执行 | `runs/m4_2/m431_A2_s1_20261119_162946/m4_2_loop.json` 的 `loop.errors[0]` |
| 8 | EXPAND_CANDIDATES | 编译/校验通过 | **`expand_failed`**，零执行 | 同上 `loop.steps[7].notes = ["primary_rejected:invalid_evidence,unavailable_evidence","expand_failed"]`；`runs/m4_3_1/A2_s1.log:380` 打印 `GlobalViewpointManager.expand() got an unexpected keyword argument 'requested_patch_ids'` |

根因：`scan_loop_v2.py:1679` 传 `requested_patch_ids=`，而 `viewpoint_manager.py:253-273` 的形参是 `target_patch_ids`（:268）。异常被 `:1685-1687` 吞掉后返回 None，`:1175-1194` 立即判 `STOP_NO_FEASIBLE_VIEW`。**结论：任何走到 EXPAND_CANDIDATES 的 episode 必然终止，与候选是否真的可行无关。**

### 3.2 A2-s2（1 步执行 / 3 轮决策）：同一证据 ref 的有效性死锁

| step | 决策 | 校验结果（错误码） | 证据 |
|---|---|---|---|
| 0 | SELECT_VIEW `gc_pool_m2b1_section_x+0.00_s-1` | ok | `.../execution_results/exec_step000.json`（new_surface 540） |
| 1 | SELECT_VIEW `gc_pool_m2b1_section_x-0.55_s-1` | 拒绝：`invalid_evidence` + `unavailable_evidence` | `loop.errors[0]` |
| 2 | 同上（同候选） | 拒绝：同码 | `loop.errors[1]`；`runs/m4_2/m431_A2_s2_20261119_164114/vlm/step_002/attempt_00/compile_report.json` 的 `kept_evidence_refs` 明确含 `reliability.patch_p_10_10_6.reliability_score` |
| 3 | 同上 | 拒绝：同码 → `policy_errors=3` → `STOP_UNCERTAIN` | `loop.errors[2]`；`scan_loop_v2.py:1114` 终止串 |

链路拆解：
1. `map v1` 时该 patch 指标 `valid=true, availability=degraded, value=0.62248`；融合到 `map v2` 后变成 `valid=false, availability=unavailable, unavailable_reason="no_residual_metrics"`（在 `run_m431_A2_s1 snap_001_map0002` 与 `run_m431_A2_s3 snap_001_map0002` 可直接看到；A0_s2 同图仍 valid）。
2. 编译器只做"键是否存在于 evidence_index"的成员过滤：`compiler.py:215-216` `if ref in known_evidence: kept_evidence.append(ref)` → 无效 ref 原样进 decision。
3. 校验器才判有效性：`decisions.py:602-625`，`invalid_evidence`（:615）与 `unavailable_evidence`（:621）。
4. 重试是盲的：`scan_loop_v2.py:1059-1107` 对**同一快照**重跑 chooser，不回传拒绝码、不重建快照、不破缓存 → 第 2、3 轮 `prompt_tokens` 都是 36026（`runs/m4_3_1/A2_s2.log` 的 `vlm.last_record.usage`），模型输出必然相同。
5. 该缺陷**早于 M4-3.1**：`runs/m4_2/m4_2_A3_thinking_max_20261118_183811/m4_2_loop.json` 第 20 步已有同一条错误（`errors[0]`），但当时只被拒一次、后续步继续，未触发终止。

### 3.3 A2-s3（12 步）：正常跑满预算

无拒绝、无执行失败，12 步 SELECT_VIEW 全部 executed_ok，`STOP_BUDGET`（`m4_2_loop.json`）。因此"12 / 8 / 1"的真实分布是：**跑满 / EXPAND bug / 证据死锁**，与 VLM 的质量无关。

### 3.4 三次失败的共同结构性原因

- 证据引用只增不减：VLM 每次都从 `recent evidence` 里挑 ref，而 ref 有效性会随 `map_version` 变化；没有"失效 ref 反馈给模型"的通道。
- 拒绝轮次仍消耗预算（`decision_steps` 计数），且不产生任何地图增量 → 空转。
- 这三种失败路径的终止码互不相同（`NO_FEASIBLE_VIEW` / `UNCERTAIN` / `BUDGET`），但**只有 `NO_FEASIBLE_VIEW` 名不副实**（其实是代码 bug）。

---

## 4. 候选与失败记忆的实际行为

### 4.1 `target_region_ids` 全空

- 统计：`runs/m3_2_2/scan_session/run_m431_*/**/candidates_s*.json` 共 **127 个池、9,144 个候选**，`target_region_ids` 为空 **9,144/9,144（100%）**，池内 `candidate_id` 无重复。
- 单池规模：`candidate_count=72`、`feasibility_checks=48`、`feasible_count=39`、`infeasible_count=9`、`unchecked_count=24`（`run_m431_A0_s1i.../candidates_s0000.json` 的 `pool.diagnostics`）。
- 快照侧 127 个快照、6,096 行候选，`feasible=false` **2,006 行（32.9%）**，`predicted_total_gain` 最大 475.8。
- 后果：决策级 `target_region_ids` 只能来自 intent（`compiler.py:246-253` `target_region_ids=target_regions[:8]`），候选本身不带区域归属 → Batch4 无法按"候选↔区域"做归因或去重。

### 4.2 重复选择（`m4_2_loop.json` 的 `steps[].candidate_id`）

| 组 | 决策数 | 不同 id | 重复次数 | 重复明细 |
|---|---|---|---|---|
| A0-s1i / s2 / s3 / GT-A0 | 12 各 | 12 | 0 | 无（但 A0 内出现 `#2` 后缀的同位姿重发） |
| A1-s1 / s2 / s3 / GT-A1 | 12 各 | 7 | **5（41.7%）** | `gc_pool_m2b1_section_x+0.00_s-1` ×4；`gc_dir_p_16_9_6_00_045_+0.00` ×2；`gc_pool_m2b1_overview_a07_d-0.12` ×2 |
| A2-s1 | 7 | 6 | 1 | `gc_dir_p_13_9_6_00_045_+0.00` ×2（另有 2 个 `#2` 同位姿） |
| A2-s3 | 12 | 10 | 2 | `gc_dir_p_14_10_6_00_060_+0.00` ×3 |
| GT-A2 | 11 | 8 | 3 | 3 对重复 |

`#2` 后缀（`viewpoint_manager` 在 id 冲突时加后缀）意味着**同一个几何位姿被当作新候选再次选中**，用"distinct id"统计会低估重复率。

### 4.3 `candidate_known_failed` 从未触发

- 末快照 `agent_history.failed_candidates`：A0-s3=1、A1-s1/s2/s3=2、GT-A2=1，其余 0。
- A1-s1 的失败候选演进：`snap_009 [] → snap_010 [gc_pool_m2b1_section_x+0.00_s-1] → snap_011 [+gc_pool_m2b1_t0_side_low_r1.15_a09_d-0.10]`；第 10/11 步改选新 id，`errors` 为空 → 校验器的 `candidate_known_failed`（`decisions.py:542-549`）**一次都没被触发**。
- 含义：失败记忆确实写进了快照，但"失败候选仍被选中"这一情况没有发生（更准确地说：被记为失败的候选恰好没再被选中），因此该防线目前**没有正例证据**。

---

## 5. 停止语义核查

### 5.1 StopGuard 的真实调用位置

| 调用点 | 分支 | 效果 |
|---|---|---|
| `scan_loop_v2.py:826` | 预算耗尽分支（`remaining<=0`），`budget_exhausted=True` | 直接终止 `STOP_BUDGET`（`reason` 见 :845） |
| `scan_loop_v2.py:960` | 每步决策前 | `:978-1037` 按 status 强制终止或继续 |
| `scan_loop_v2.py:1279` | 策略提议 STOP_COMPLETE 时复核 | allowed → `STOP_COMPLETE`；denied → `errors.append("completion denied by StopGuard at step N")`（:1298），随后 fallback / continue / `STOP_UNCERTAIN` |
| `executor.py:382-422` | legacy `STOP_PROPOSED` 路径 | 本 loop 传 `fallback_policy=None`，legacy stop 只会 `OUTCOME_STOP_DENIED` |

`stop_guard_mode` 生效于 `:978`（`!= "shadow"` 才执行）；`LoopConfigV2` 默认 `enforce`（:70），CLI 默认 `enforce`（`scripts/run_m4_2_live_scan.py:88`）。

### 5.2 判据（阈值）逐条

`StopGuardConfig`（`agent_harness/stop_guard.py:85-141`，docstring 自认 "starting engineering value, not calibrated"）：

| 指标 | 阈值 | 行 |
|---|---|---|
| completeness_score | ≥ 0.75 | :132 |
| reliability_score | ≥ 0.60 | :133 |
| undone_surface_fraction | ≤ 0.10 | :134 |
| unexplored_direction_fraction | ≤ 0.15 | :135 |
| unreliable_patch_fraction | ≤ 0.10 | :136 |
| surface_frontier_voxels | ≤ 200 | :137 |
| free_unknown_frontier_voxels | ≤ 5000 | :138 |
| best_candidate_gain | **< 5.0 或 None**（否则视为"还有可拍的东西"） | :139 |
| recent failures | ≥ 2 即 `STOP_EXECUTION_FAILURE` | :141（YAML 覆盖为 **3**，`configs/m3_agent.yaml:133`） |

规则优先级（`evaluate`，:224-370，首个命中即返回）：

1. 预算耗尽/`remaining<=0` → `STOP_BUDGET`，`allowed=false`，`reasons=("budget_exhausted","not_completion")`，summary "This is NOT completion"（:275-288）。
2. 近 5 步失败数 ≥ 阈值 → `STOP_EXECUTION_FAILURE`（:291-308）。
3. 无可行候选 / 可行数 ≤ 0 → `STOP_NO_FEASIBLE_VIEW`（:311-325）。
4. 任一完成指标缺失或 unavailable → `STOP_UNCERTAIN`，`reasons=("missing_metric:X","not_a_completion_claim")`（:328-342）。
5. 全部阈值通过且 best gain < 5 → `OPERATIONALLY_COMPLETE`，`allowed=true`（:344-356，`_completion_failures` 在 :517-545）。
6. 否则 `CONTINUE`，`blocking_conditions` 逐条列出失败项（:359-370）。

### 5.3 五类"终止"能否区分

| 情形 | 现状 | 缺口 |
|---|---|---|
| 预算耗尽 | ✅ `STOP_BUDGET`，且明确 `not_completion` | —— |
| 运动失败 | ⚠️ 仅"连续 3 次"→`STOP_EXECUTION_FAILURE`；单次失败被吞进 `failure_streak` | 单次失败无独立码；`failure_reason=null` 的位姿超差只能从 detail 反推 |
| 无可行候选 | ✅ `STOP_NO_FEASIBLE_VIEW` | 但 `A2_s1` 把它用作"EXPAND 崩了"的出口，语义被污染；真正的"池空"从未出现过 |
| 真完成 | ❌ 从未发生；且 `best_candidate_gain<5` 与 7 阈值在真实数据上从未满足（最高 completeness 0.5636，frontier 最低 970） | 需要重新标定或改用"边际增益"判据 |
| 证据缺失 | ❌ 代码路径坏（`scan_loop_v2.py:1025` 用未定义 `unseen` → NameError；:808 声明的是 `unseen_steps`） | guard 若返回 `STOP_UNCERTAIN`，loop 会抛异常而非继续/升级 `STOP_BLOCKED` |

另：`STOP_BLOCKED` 只在"策略主动返回 STOP_BLOCKED"时产生（`:1360-1370`），StopGuard 的 6 个 `StopStatus` 里没有 BLOCKED（`stop_guard.py:164-172`）；早期 5 个 `STOP_BLOCKED` 来自 legacy planner 桥（`scripts/run_m4_2_live_scan.py:423`），不是 guard 判定。

### 5.4 STOP_COMPLETE 正例：**不存在**

- `runs/m4_3_1/**` 与 `runs/m4_2_3/**` 里没有 loop JSON（`runs/m4_2_3` 只有 `benchmark/` 与 2 个快照 session）。
- 对 `runs/**/*.json` 全文搜索 `"STOP_COMPLETE"`：**0 命中**。
- 33 个真实 loop JSON（`runs/m4_2/**/m4_2_loop.json`）的终止码分布：

| 终止码 | 次数 |
|---|---|
| `STOP_BUDGET` | 13 |
| `STOP_UNCERTAIN` | 8 |
| `STOP_EXECUTION_FAILURE` | 6 |
| `STOP_BLOCKED` | 5 |
| `STOP_NO_FEASIBLE_VIEW` | 1 |
| `STOP_COMPLETE` | **0** |

- `stop_reports[].allowed=true`：0 次；`errors` 里的 "completion denied"：0 次。
- 也就是说：`OPERATIONALLY_COMPLETE` → `STOP_COMPLETE` 这条分支**从未被执行过**，M4-3.1 报告"没有任何一组出现 STOP_COMPLETE"属实，但原因是判据在真实数据上不可达（best gain 145.8~289.9 远大于 5），而不是策略没提议。

---

## 6. 完成控制器与收益归因（问题 6 / 7）

### 6.1 `completion.py`（保守完成控制器）与重复逻辑

- 唯一构造点：`agent_harness/harness.py:99` `self.completion = build_completion_controller(config)`（import 在 :40）。
- 全仓**没有任何生产代码调用** `completion.evaluate(...)`（只有 tests）；`configs/m3_agent.yaml:67-71` 的 `completion_controller.enabled: true, allow_stop_complete: false` 因此完全无效 → **死插件**。
- 优先级问题不存在（两者从未同时生效）；但存在**语义重复**：`completion.py:119` 的 `_classify`（sensor_failure > map_complete > budget > no_feasible）与 StopGuard 的规则 1/2/3 是同一套概念的两份实现；`completion.py:23-28` 明确不用 `est_coverage`，而 StopGuard 用 completeness_score，两者口径也不同。
- 建议（Batch4 前置）：要么删除 `completion.py` 的接线，要么把它并进 StopGuard；不能两套并存。

价格注释：`docs/M4_3_1_IMPLEMENTATION_REPORT.md` 未提"completion 仍不生效"，属未披露状态。

---

### 6.2 收益归因现状（问题 7）

**只到步级，没有候选/patch 级回填。**

| 项目 | 现状 | 位置 |
|---|---|---|
| 步级增量 | `new_surface_voxels` / `new_free_voxels` = 融合前后 `target_map.n_surface/n_free` 差 | `scan_loop_v2.py:1504-1527`（写入 :1520-1521） |
| 落盘 | `StepRecordV2`（字段见 :96-148，`new_surface_voxels` :115、`new_free_voxels` :142）、`loop.steps[]` | `runs/m4_2/m431_*/m4_2_loop.json`、session `steps/step_NNNN/` |
| 步级指标文件 | `metrics/metrics_sNNNN.json` 只有 `{execution_status, moved, map_version, failures, snapshot_id}`，**不含增益** | `scan_loop_v2.py:1464-1474`（键 :1467-1473） |
| 候选侧 | 只有预测值（`expected_information_gain` / `predicted_surface_gain` / `predicted_free_unknown_gain` / `predicted_total_gain` / `quality_adjusted_gain`），执行后不回写 | `runs/.../candidates_s*.json`、`snapshots/*.json` 的 `candidate_list` |
| patch 侧 | 无任何 actual gain 字段 | 全仓无 `actual_gain`（harness 目录 0 命中；仅 M2-B 老路径 `m2b/state.py:38`、`scripts/run_m2b_scan.py:325`、`scripts/run_m2b1_scan.py:600` 有） |
| 历史通道 | `scan_context_bridge.py:171` / `vlm_contracts.py:177` 只传 `HistoryItem.new_surface_voxels`，也是步级 | —— |

可行的离线归因口径（不改代码即可用）：用相邻 `snapshots/*.json` 的 target 摘要求差得到步级增量，再和该步 `steps[].candidate_id` 连接 → **"步级实际增益" 已经可以算**；但"该候选的 target_patch_ids 里哪些 patch 真被补上"无法算（没有 patch 级 diff，且候选的 `target_region_ids` 为空）。`docs/M4_3_1_AUDIT.md:61,70` 已把该项列为待修，本轮未实现。

---

## 7. M4-3.1 遗留问题 → 代码位置 → 是否仍存在

| # | 遗留问题 | 代码位置 | 仍存在？ | 证据 |
|---|---|---|---|---|
| 1 | `expand()` 形参名不匹配，EXPAND_CANDIDATES 必崩 | `scan_loop_v2.py:1679` vs `viewpoint_manager.py:268` | **是** | `runs/m4_3_1/A2_s1.log:380` |
| 2 | 编译器只按"键存在"过滤证据，无效/不可用 ref 进决策 | `compiler.py:215-216` vs `decisions.py:602-625` | **是** | `A2_s2` 3 次拒绝；`compile_report.json.kept_evidence_refs` |
| 3 | 校验失败重试无反馈、不重建快照 | `scan_loop_v2.py:1059-1107` | **是** | 两次 `prompt_tokens=36026` |
| 4 | `unseen` 未定义 → 证据缺失分支 NameError | `scan_loop_v2.py:1025-1026` vs `:808` | **是** | 静态检查；全部 run 中 guard 从未返回 STOP_UNCERTAIN |
| 5 | 候选 `target_region_ids` 全空 | 候选 provider（未填） | **是** | 9,144/9,144 为空 |
| 6 | `completion.py` 接线但从不调用 | `harness.py:99` | **是** | 全仓 0 调用 |
| 7 | 增益未回灌候选/patch | `scan_loop_v2.py:1520-1521` | **是** | 仅步级字段；`actual_gain` 0 命中 |
| 8 | `STOP_COMPLETE` 在真实数据上不可达（best gain 判据 + 7 阈值） | `stop_guard.py:132-139` | **是** | 0 正例；best gain 145.8~289.9 |
| 9 | STOP_NO_FEASIBLE_VIEW 语义被 EXPAND bug 污染 | `scan_loop_v2.py:1178` | **是** | A2_s1 |
| 10 | 失败候选从未被再次选中 → `candidate_known_failed` 无正例 | `decisions.py:542-549` | 未验证（非缺陷） | §4.3 |
| 11 | 单次位姿超差失败无独立 `failure_reason`（为 null） | `motion_wiring.py:404-465` | **是** | A0_s3 `exec_step008.json` |
| 12 | 停止一致性实验未调用 StopGuard | `scripts/run_m4_3_1_stop_consistency.py:174-214` | **是** | 脚本 0 处 StopGuard |
| 13 | 记忆消融 p2/p3 等价、repeat 率构造性为 0 | `scripts/run_m4_3_1_memory_ablation.py:46-53,96-103` | **是** | mem2 tokens 38375=38375 |
| 14 | 拒绝日志行未落 stdout（文档声称有） | `scan_loop_v2.py:1105` `_log(...)` | **是** | A2 日志无 `[m4-3.1]` 行 |

---

## 8. 对 M4-3.2 Batch4（联合完成判定）的直接约束

1. **先修 3 个硬 bug 再谈"联合判定"**：expand 签名（#1）、证据过滤（#2）、`unseen` NameError（#4）。否则任何"完成"实验都会被 `NO_FEASIBLE_VIEW` 或 `NameError` 提前截断。
2. **拒绝反馈回路是必要条件**：重试时必须把拒绝码/失效 ref 回传给策略（或重建快照并清缓存），否则 `STOP_UNCERTAIN` 既可能是"模型不行"也可能是"证据坏了"，无法归因。
3. **完成判据需重标定**：7 个阈值在真实数据上最好只到 completeness 0.5636 / frontier 970，`best_candidate_gain<5` 在 M4-3.1 从未成立。Batch4 若沿用现阈值，`STOP_COMPLETE` 仍会是 0 正例。建议改为"边际增益 + 覆盖增量"型判据，并在离线回放里先造出正例。
4. **必须先有 STOP_COMPLETE 正例**（离线即可）：用满足阈值的合成/历史快照跑通 `OPERATIONALLY_COMPLETE → allowed=true → STOP_COMPLETE` 全链路，再进 Isaac；当前该分支从未执行过。
5. **收益回填是联合判定的输入**：Batch4 的"完成"必须能引用"哪个候选带来了多少实际增益"。需要 per-candidate / per-patch 的 `new_surface_voxels`（建议落 `execution_results/exec_*.json` 的 `actual_gain` 字段，键 `candidate_id` + `target_patch_ids`）。
6. **候选需带区域归属**：`target_region_ids` 全空会让"完成"无法定位到区域，也会让候选去重退化为位姿比较。Batch4 前必须由 provider 填（或由 compiler 反填）。
7. **终止码语义要拆开**：至少区分 `STOP_BUDGET` / `STOP_MOTION_FAILURE`（单次）/ `STOP_NO_CANDIDATE`（池真空）/ `STOP_EXPAND_FAILED`（工具失败）/ `STOP_COMPLETE` / `STOP_EVIDENCE_MISSING`。现在 `STOP_NO_FEASIBLE_VIEW` 同时表示"没候选"和"expand 崩了"，`STOP_UNCERTAIN` 同时表示"校验全拒"和"连续不走"。
8. **`stop_guard_mode` 要进 termination**：shadow 模式下不得写终止码，enforce 下才允许；当前只有 `stop_status` 字段，实验对比时分不清模式。
9. **`completion.py` 与 StopGuard 二选一**：删除死接线或合并，禁止两套完成语义并存（§6）。
10. **实验设计**：停止一致性实验必须真正调用 StopGuard（现在只测 VLM 提议）；记忆消融必须构造 ≥8 条历史，否则 p2/p3 等价。

---

### 附：本审计新增的可复核统计命令口径

- 步数与终止码：`runs/m4_2/m431_*/m4_2_loop.json` → `loop.steps` / `loop.termination` / `loop.errors`。
- 候选空区域：`runs/m3_2_2/scan_session/run_m431_*/**/candidates_s*.json` → `candidates[].target_region_ids`（127 池 / 9,144 候选）。
- 候选可行性：`snapshots/snap_*.json` → `candidate_views.candidate_list[].feasible`（6,096 行 / 2,006 不可行）。
- 重复选择：`loop.steps[].candidate_id` 去重计数。
- 失败原因：`execution_results/exec_step*.json` 的 `execution.execution.detail.failure_reason` / `honest_failures`。
