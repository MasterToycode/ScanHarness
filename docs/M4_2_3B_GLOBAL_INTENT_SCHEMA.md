# M4-2.3B `GlobalPlanningIntentV1` 契约

版本：`m4-2.3b.intent.1`（`INTENT_SCHEMA_VERSION`），prompt 版本 `global_reconstruction_v1`。
实现：`agent_harness/global_planner/contracts.py`；编译：`compiler.py`；校验：`DecisionValidator` + `StopGuard`。

## 1. 定位

`GlobalPlanningIntentV1` 是 VLM 的**全局推理产物**：它回答「重建到什么程度、哪里缺、下一步解哪个全局问题、凭什么证据」，但**不是**执行指令。它必须经过 `Global Plan Compiler` 变成既有 `ScanDecisionV2`，再由 Validator 与 StopGuard 决定能否落地。这样做的原因：

- `ScanDecisionV2` 是已冻结的执行契约，五个动作已被 loop/executor 验证；
- 让 VLM 直接输出决策会把「全局判断」与「执行合法性」耦合，无法单独审计；
- Intent 可独立存进 Session、与候选/证据对齐、做离线 benchmark。

## 2. 结构（10 个字段，全部必填除注明外）

```json
{
  "schema_version": "m4-2.3b.intent.1",
  "prompt_version": "global_reconstruction_v1",
  "intent_id": "<server 覆盖：intent_<decision_id>>",
  "snapshot_id": "<必须等于快照 metadata.snapshot_id>",
  "agent_name": "global_vlm",
  "assessment": {
    "reconstruction_state": "INCOMPLETE | COMPLETE | UNCERTAIN",
    "structural_gaps": [
      {
        "gap_id": "gap_<short>",
        "kind": "STRUCTURAL_MISSING | UNDER_OBSERVED | QUALITY_CONFLICT | BOUNDARY_UNKNOWN | UNREACHABLE",
        "description": "human-readable",
        "region_id": "<region id 或 null>",
        "patch_id": "<patch id 或 null>",
        "evidence_refs": ["<snapshot.evidence_index 的键>"],
        "severity": "HIGH | MEDIUM | LOW"
      }
    ],
    "uncertain_regions": ["<region id>"],
    "quality_conflicts": ["<patch id>"],
    "evidence_refs": ["<evidence index 键>"],
    "summary": "optional"
  },
  "global_goal": {
    "objective": "<一句全局目标>",
    "target_regions": ["<region id>"],
    "target_patches": ["<patch id>"],
    "priority": "HIGH | MEDIUM | LOW",
    "expected_evidence": ["<预期新增证据>"]
  },
  "planning": {
    "strategy": "EXPLORE | REVISIT | EXPAND | CONFIRM | STOP",
    "reasoning_summary": "<为什么这个全局目标优先>",
    "information_needed": ["<还缺什么>"],
    "next_action": "SELECT_VIEW | REVISIT_REGION | EXPAND_CANDIDATES | STOP_COMPLETE | STOP_BLOCKED",
    "candidate_id": "<候选 id 或 null>"
  },
  "completion_assessment": {
    "recommendation": "CONTINUE | STOP_COMPLETE | STOP_BLOCKED",
    "unresolved_requirements": ["<未满足项>"],
    "confidence": null
  }
}
```

## 3. 硬校验（构造即失败，不允许静默降级）

1. `schema_version` 必须是 `m4-2.3b.intent.1`；`snapshot_id` 非空。
2. 每个 `structural_gaps[i]` **必须**给 `region_id` 或 `patch_id`；两者都空 → `ValueError`。
3. 每个 gap **必须**有非空 `evidence_refs`；不允许「无证据的结构判断」。
4. `global_goal` 必须至少有一个 `target_regions` 或 `target_patches`。
5. 枚举封闭：state/kind/priority/strategy/action/recommendation 任一不合法即拒绝。
6. `completion_assessment.confidence` **必须为 null**：自报概率未校准，不能作为完成证明。
7. 任何控制字段（joint/wheel/velocity/torque/trajectory/waypoint/steer/twist 等片段）出现在 intent 任一字符串中 → 拒绝。检查发生在 `from_dict` 之前/构造时，避免未知键被丢弃后「洗白」。
8. `intent.snapshot_id` 与当前快照不一致 → `IntentCompileError`（或 policy 层 `StaleSnapshotError`）。

## 4. 编译规则（Intent → ScanDecisionV2）

| intent | 编译后的动作 | 额外约束 |
|---|---|---|
| `SELECT_VIEW` + `candidate_id` | `SELECT_VIEW` | 候选必须存在于快照候选表；`feasible=false` → 拒绝 |
| `REVISIT_REGION` | `REVISIT_REGION` | 目标 patch 必须来自快照 patch 集；为空 → 拒绝 |
| `EXPAND_CANDIDATES` | `EXPAND_CANDIDATES` | `expand_reason` 取 objective/reasoning |
| `STOP_COMPLETE` | `STOP_COMPLETE` + `stop_recommendation=true` | 必须 recommendation=STOP_COMPLETE 且至少一条**已索引** evidence_ref |
| `STOP_BLOCKED` | `STOP_BLOCKED` | 必须有非空 blocked_reason |

编译时对 `evidence_refs` 做**快照索引过滤**：保留存在的键，丢弃不存在的并写入 `compile_report.dropped_evidence_refs`；patch/region 同样过滤，不存在的进 `dropped_patches`。编译器不发明 id。

`ReconstructionAssessment` 的映射（供 Validator/审计读）：

- 有 `QUALITY_CONFLICT` → reliability=`unreliable`；
- 有 `UNDER_OBSERVED` → reliability=`partially_reliable`；
- 有 `STRUCTURAL_MISSING/BOUNDARY_UNKNOWN` → completeness=`insufficient`、structural=`uncertain`；
- `reconstruction_state=COMPLETE` → completeness/structural=`sufficient`、reliability=`reliable`；
- `UNREACHABLE` → exploration=`blocked`。

## 5. 与停止的关系

`STOP_COMPLETE` 只是 recommendation：

- 编译器把 `recommendation` 与动作一致性做硬校验；
- loop 收到 `STOP_COMPLETE` 后仍调用 StopGuard（预算/质量/前沿/失败历史）；
- Guard 拒绝时按 `continue_on_denied_stop` 继续扫描，或 fallback 到确定性策略；不会把预算耗尽当完成；
- `STOP_BLOCKED` 不执行运动，直接带原因终止。

## 6. 版本兼容

- 新增字段只能以 optional 形式追加，并升 `INTENT_SCHEMA_VERSION`；
- 旧 M4-2 决策链（`RealVLMPolicy` 直接输出 `ScanDecisionV2`）保持不变；
- Intent 与 Decision 同时写入 Session（`global_intent.json`/`compile_report.json`/`decision.json`），可回放对比。

## 7. 单测覆盖（`tests/test_m4_2_3b_intent.py`，17 例）

round-trip、gap 缺证据、goal 缺区域、confidence 非空、未知枚举、控制字段、SELECT_VIEW 合法/未知候选/不可行候选、stale snapshot、REVISIT 合法、STOP_COMPLETE 缺证据、STOP_BLOCKED 缺理由、assessment 映射、EXPAND 编译、policy 解析包裹体、policy 控制字段拒绝。
