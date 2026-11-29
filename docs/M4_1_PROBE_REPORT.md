# M4-1 真实 DeepSeek API 首次打通报告（路径可行性验证）

日期：2026-11-18
模型：`deepseek-flash`（`https://api.deepseek.com/chat/completions`）
密钥来源：`DEEPSEEK_API_KEY` 未设在环境里 → 回落到 DSH 凭据库 `~/.dsh/.credentials.yaml` 的 `DEEPSEEK_API_KEY`（日志只记 `key_source`，不落密钥）

**结论先说**：M3-2.2 冻结的 `ScanStateSnapshot → ScanDecisionV2 → DecisionValidator` 链路**不需要任何改动**就能接真模型。四次真实调用全部拿到合法 `ScanDecisionV2`，`DecisionValidator` 十项检查全过（`issues=[]`），请求/响应/决策/校验都已落盘。路径合理，但暴露了 4 个必须在做 10 状态重放之前处理的问题（见 §5）。

## 1. 实际调用记录（全部真实，无 Mock）

| # | 会话状态 | 图片 | 工具 | 决策 | Validator | prompt / completion tokens | 延迟 |
|---|---|---|---|---|---|---|---|
| 1 | attach3b step2 `snap_002_map0003` | 4 张 | 无 | SELECT_VIEW `gc_pool_m2b1_overview_a08_d-0.12` | **ok=True** | 14,257 / 3,274 | 17.8 s |
| 2 | 同上 | 4 张 | 5 个只读工具 | SELECT_VIEW 同 #1 | **ok=True** | 37,878 / 1,676（2 轮工具） | 2 轮 |
| 3 | mock12b step5 `snap_005_map0006` | 无 | 无 | SELECT_VIEW `gc_pool_m2b1_overview_a02_d-0.12` | **ok=True** | 13,597 / 1,457 | 8.2 s |
| 4 | mock12b step11 `snap_011_map0012` | 无 | 无 | SELECT_VIEW `gc_pool_m2b1_overview_a02_d-0.12` | **ok=True** | 13,743 / 1,783 | 10.0 s |

第一次失败是可复现的配置问题，不是 harness 问题：`max_tokens=2000` 时 `deepseek-flash` 把 2000 token 全用于 `reasoning_tokens`，`content` 为空、`finish_reason=length`。默认已改为 6000。失败日志保留在 `runs/m4_1/first_call_attach3b/`。

每个目录的产物：

```text
runs/m4_1/<label>/
  request_log.json        # 模型/端点/系统提示/结构化上下文/图片 sha256/可引用 evidence_refs（无密钥、无 base64）
  snapshot_used.json      # 被消费的冻结快照副本
  response_raw.json       # API 原始响应（含 usage、finish_reason、reasoning_content）
  response_text.txt       # content 原文（送 JSON 解析的那一段）
  response_reasoning.txt  # 思维链（deepseek-flash 是 reasoning 模型）
  decision_raw.json       # 解析出的 JSON
  decision.json           # ScanDecisionV2.as_dict()
  validation.json         # DecisionValidator 十项检查结果
  run_meta.json           # 延迟/tokens/key_source/finish_reason
  images_sent/            # 实际发送的降采样图片（768 px 长边）
  tool_calls.json, conversation_trace.json   # 仅工具版
```

## 2. 决策质量抽查（模型是否真的在读数字）

决策 #1 的 `reason` 原文：

> Completeness is only 0.3426 with direction_coverage 0.0983 and well_observed_patch_fraction 0.0, while reliability is degraded by unreliable_patch_fraction 0.8485; choose the feasible candidate with the highest predicted surface gain (270) despite its 0.6778 motion cost.

它引用的 0.3426 / 0.0983 / 0.8485 / 270 / 0.6778 全部能在快照里对上（`completeness.completeness_score.aggregate=0.342589`、`direction_coverage=0.098325`、`unreliable_patch_fraction`、候选 `predicted_surface_gain=270`、`motion_cost=0.6778`），`evidence_refs` 四条都是证据索引里真实存在且 `available=true` 的 id。这说明"结构化数字进提示 + 强制引用 evidence_refs"这套约束是有效的，模型没有编造。

与录制时 MockVLMPolicy 的对照（不是优劣结论，只是差异）：

| 状态 | MockVLMPolicy 当时的选择 | DeepSeek 的选择 |
|---|---|---|
| attach3b step2 | REVISIT_REGION `gc_pool_m2b1_section_x-0.55_s-1` | SELECT_VIEW `gc_pool_m2b1_overview_a08_d-0.12` |
| mock12b step5 | SELECT_VIEW `gc_rel_p_19_9_7_00_060_-0.08` | SELECT_VIEW `gc_pool_m2b1_overview_a02_d-0.12` |
| mock12b step11 | SELECT_VIEW `gc_pool_m2b1_t10_high_r1.45_a01_d+0.26` | SELECT_VIEW `gc_pool_m2b1_overview_a02_d-0.12` |

## 3. Function Calling / 只读工具

`agent_harness/vlm_tools.py` 新增 `SessionToolRegistry`，把 M3-1 的只读工具语义映射到**录制会话**（同一份冻结快照，不启动 Isaac）：

| 工具 | 数据来源 | 能否改状态 |
|---|---|---|
| `get_map_summary` | `snapshot.target_map / environment_map / task_state / exploration_progress` | 否 |
| `get_patch_quality(patch_id?, limit?)` | `snapshot.reconstruction_evidence.evidence_index` | 否 |
| `get_frontiers(kind?, limit?)` | `snapshot.reconstruction_evidence.frontier` | 否 |
| `get_candidate_views(limit?, source?, feasible_only?)` | `snapshot.candidate_views` | 否 |
| `get_robot_state` | `snapshot.robot_state` | 否 |

实测 #2：模型先调 `get_candidate_views(limit=40, feasible_only=True)`、再调 `get_patch_quality(limit=6)`，随后给出与 #1 相同的合法决策。工具结果通过 `role=tool` 消息回灌，注册表记录 `ToolCallRecord(name, arguments, latency_ms, ok, result_chars)`。**没有任何工具能下发运动**；模型仍只能输出 `ScanDecisionV2`。

## 4. 路径判定（哪些地方合理、哪些不合理）

合理：

1. `ScanStateSnapshot` 的九段结构足够让模型做决定：目标层数字、三族证据聚合、最差 patch、frontier、候选、机器人状态、历史决策，全部有真实值。
2. `DecisionValidator` 对真模型输出同样有效：十项检查全过，且当模型引用不存在的 candidate / 过期版本 / 控制字段时会报错（这些在 M3-2.2 单测里已覆盖）。
3. 决策 JSON 落盘 + validator 报告 + 原始响应，满足"可审计"要求；重放同一状态得到同类决策（#1 与 #2 的候选一致）。
4. 工具调用不需要改契约：`response_format=json_object` 与 `tools` 可以同时使用。

不合理 / 需要修：

1. **候选收益被 free-unknown 主导**：`predicted_total_gain = surface + 0.5·free_unknown`，overview 类候选的视锥大、free-unknown 计数可达 2483，于是 total=1511，而 surface 部分只有 270。模型 3 次都选 `overview_*`，正是被这个代理指标牵着走。这不是模型错，是**候选收益定义不适合作为 VLM 的决策依据**。
2. **录制会话缺传感器图**：mock12b（12 步主实验）的 session 里没有 RGB/depth，七类附件只在 `attach3b` 那次跑过 3 步。10 状态重放若要带图，要么重跑带 `--attachments` 的 12 步，要么在 Session 里保存 RGB/depth 引用。
3. **单次调用成本**：文本上下文约 13.5k prompt tokens；带 4 张 768 px 图约 16.3k；加一次 candidate 工具回灌可到 38k。10 状态 × 多策略重放需要先定预算（建议：默认 3 张图 + 工具结果限流，见下）。
4. **deepseek-flash 是 reasoning 模型**：`max_tokens` 必须给够（6000 起），否则 `content` 为空、`finish_reason=length`；任何封装都要把这个失败模式显式报出来。

已顺手加的护栏：`get_candidate_views` 的 `limit` 服务端 clamp 到 15（一次 40 个候选 ~14k 字符，纯浪费）；图片默认降采样到 768 px 长边并把原图/发出图的 sha256 都记进 `request_log.json`。

## 5. 下一步（按任务书优先级）

1. **P1 完成**：真实 API 首次调用已打通（4 次，全部 validator ok）。
2. **P2 完成度**：工具注册表 + 5 个只读工具已实测 2 次调用；"查询局部点云质量/候选/机器人状态"覆盖，frontier 工具尚未被模型主动调用（可接受，已可调用）。
3. **P3 待做**：10 状态重放（`mock12b` 12 步里选 10 个），逐状态比 MockGlobalAgent / Local Greedy 的行为差异；需要先决定带图方案（重跑 12 步带附件 vs 只对 3 个 attach 状态带图）。
4. **P4 待做**：Shadow Mode（Mock 执行、DeepSeek 并行出决策、不执行 VLM 指令）。

复现命令：

```powershell
# 单状态、4 张图
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_1_vlm_probe.py --session-episode runs\m3_2_2\scan_session\run_m3_2_2_attach3b_20261117_233916 --step 2 --label first_call_attach3b_v2
# 单状态、带只读工具
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_1_vlm_tools.py --session-episode runs\m3_2_2\scan_session\run_m3_2_2_attach3b_20261117_233916 --step 2 --label tools_call_attach3b
# 无图状态（12 步主实验）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_1_vlm_probe.py --session-episode runs\m3_2_2\scan_session\run_m3_2_2_mock12b_20261117_232020 --step 5 --label mock12b_step5_text --images none
```
