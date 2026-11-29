# M4-2.3B 实现报告

日期：2026-11-19。范围：全局推理契约、编译器、prompt、策略、主动查询审计、实验脚本。**未改** `ScanDecisionV2` 字段、Validator 核心规则、MotionBackend、API 客户端。

## 1. 新增文件

| 文件 | 行数 | 作用 |
|---|---|---|
| `agent_harness/global_planner/contracts.py` | 441 | `GlobalPlanningIntentV1` + `StructuralGap/GlobalGoal/PlanningDirective/Assessment/CompletionAssessment`；硬校验 |
| `agent_harness/global_planner/compiler.py` | 320 | `compile_intent(intent, snapshot, *, decision_id, agent_name=None, strict=True)` → `CompileResult{decision, dropped_evidence_refs, dropped_patches, notes, report}` |
| `agent_harness/global_planner/orchestrator.py` | 150 | `QueryBudget`、`summarize_tool_usage(registry, snapshot=)`、`tool_efficiency()` |
| `agent_harness/global_planner/policy.py` | 215 | `GlobalReconstructionPolicy`（继承 `RealVLMPolicy`）：文件化 prompt、intent 解析、编译、审计注入 |
| `agent_harness/global_planner/__init__.py` | 32 | 导出 |
| `agent_harness/prompts/global_reconstruction_v1.md` | 约 170 | 版本化 system prompt |
| `scripts/run_m4_2_3_benchmark.py` | 460 | 旧/新 prompt 配对 + B0/B1 工具消融，真实 API，只读快照 |
| `scripts/analyze_m4_2_3_benchmark.py` | 210 | 指标汇总 + 图（gap/grounding/cost） |
| `tests/test_m4_2_3b_intent.py` | 290 | 17 例（契约/编译/policy） |
| `tests/test_m4_2_3d_validation.py` | 150 | 6 例（Validator 对抗） |
| `scripts/run_m4_2_live_scan.py` | 修改 | 新增 `--policy global_vlm` |

## 2. 决策链

```
snapshot ──► RealVLMPolicy(_chat: HTTP + tools) ──► GlobalReconstructionPolicy._parse
                                                    │ 1 control-field screen (raw payload)
                                                    │ 2 unwrap benign wrapper
                                                    │ 3 GlobalPlanningIntentV1.from_dict
                                                    │ 4 snapshot_id equality
                                                    │ 5 compile_intent
                                                    ▼
                                              ScanDecisionV2
                                                    ▼
                                    DecisionValidator / StopGuard（未改）
                                                    ▼
                                    executor → MotionBackend → 新观测
```

- 编译器只做「意图 → 合法载荷」；任何 id 不在快照中都拒绝（`IntentCompileError`），不做「猜一个最像的」。
- 编译器过滤 evidence/patch/region 并写 `compile_report`，审计可见「丢了什么」。
- `STOP_COMPLETE` 必须 recommendation 一致 + 至少一条已索引证据；`STOP_BLOCKED` 必须有原因。
- `confidence` 必须为 null（自报概率未校准，不能当完成证明）。

## 3. 主动查询的实现方式

- 工具循环复用 `RealVLMPolicy._chat`（已验证：最多 3 轮、超限催收、被拒/超时重试）。
- `orchestrator.summarize_tool_usage` 在每步决策后汇总工具名、参数、结果字节、版本、重复 summary 调用，写入 `last_audit["tool_usage"]`，最终进 Session 的 `tools.json`。
- `QueryBudget(max_calls=6, max_result_bytes=24000, max_seconds=60)` 提供上限语义；当前 HTTP 循环的硬上限仍由 `max_tool_rounds=3` 控制。

## 4. 审计产物（每步）

`<episode>/vlm/step_NNNN/attempt_NN/`：`request_log.json`（不含 key/base64）、`response_raw.json`、`response_text.txt`、`response_reasoning.txt`、`global_intent.json`、`compile_report.json`、`decision.json`、`validation.json`；Session 侧 `tools.json` 记录工具调用。

## 5. Prompt

- 独立文件 `global_reconstruction_v1.md`，10 条证据原则、两种失败模式、主动查询准则、停止原则、完整 JSON 契约。
- 与旧 prompt 的差别：旧 prompt 只要求选一个 candidate；新 prompt 必须先描述重建状态与缺口，再给全局目标与动作。
- 版本号写入请求日志；改动必须升版本并重跑配对（本次为 v1）。

## 6. 兼容性

- 旧 `RealVLMPolicy`、旧 prompt、旧 decision 链不变；`realvlmpolicy` 测试 18 例仍通过。
- `ScanDecisionV2` 未加字段；Intent 只存在于审计/实验中。
- M4-2 live runner 新增 policy 选项，默认仍是 `deepseek`。
- 修复了一处共享兼容问题：`run_m3_2_2_episode._harness_config` 现在用 `getattr` 读取 `record_steps/no_record_steps/integrity`，使 M4-2 runner 复用该函数时不再 `AttributeError`（此前会导致 `--policy global_vlm` 启动即败）。

## 7. 验证

- 单测：`test_m4_2_3b_intent` 17 例、`test_m4_2_3d_validation` 6 例、`test_m4_2_3a_snapshot` 9 例，全绿。
- 真实 API：108 次调用；旧 prompt 12/12 合法、0 缺口；新 prompt 66–72 缺口、94% 证据 grounding；B0 vs B1 工具消融无收益（详见实验报告）。
- 真实 Isaac：`--policy global_vlm` 2 步闭环，Intent→Decision→运动→更新地图，`STOP_BUDGET`；每步 intent/compile/decision/validation 落盘。

## 8. 未做/限制

- 未做 12 步 × A0/A1/A2/A3 ×3 种子的闭环对照；Experiment E 仅 2 步单次。
- 未做「人工标注的 12 状态结构缺口 ground truth」，因此只报告缺口数量/证据 grounding，不报告 P/R。
- 未处理 candidate 级实测增益回灌（审计指出的缺口）；B 的收益仍只能到步级。
- 主动查询没有强制「先查后决」；B0/B1 的否定结果说明当前 prompt 下工具价值有限。
