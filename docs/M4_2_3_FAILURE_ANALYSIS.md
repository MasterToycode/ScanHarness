# M4-2.3 失败分析

日期：2026-11-19。范围：M4-2.3A/2.3B 的真实 API 与 Isaac 运行。所有条目来自日志/产物，不推测。

## 1. 模型输出层

### 1.1 包裹体 `{"type":"json_object","content":{...}}`
- **现象**：run1 中 2 次 `ValueError: assessment.reconstruction_state is required`；响应文本是 `{"type": "json_object", "content": {...intent...}}`。
- **原因**：模型把 `response_format` 的 schema 回显当成外层对象。
- **处理**：`GlobalReconstructionPolicy._parse` 对 `content/intent/decision/data/result` 做最多 3 层 benign unwrap；不补字段、不改语义。
- **残留风险**：若模型把 intent 拆进两个不同包裹键，仍会解析失败并走 fallback。

### 1.2 缺口缺 region/patch id
- **现象**：run1 中 1 次 `a structural gap must name a region_id or patch_id`（模型把 patch 名写进 description，字段留 null）。
- **处理**：prompt 增加硬规则「每个 gap 必须复制快照中的真实 region_id 或 patch_id；找不到就丢弃或降级到 uncertain_regions」；run2 未再出现该错误。
- **残留风险**：模型仍可能引用**不存在**的 id；编译器会过滤并在 `compile_report.dropped_patches` 记录，run2 有 1–6 个/12 状态被丢弃。

### 1.3 `confidence` 自报
- **现象**：契约要求 `confidence=null`；首次实现允许 [0,1]，与「不得用未校准概率当完成证明」冲突。
- **处理**：`CompletionAssessment.__post_init__` 在非 null 时直接 `ValueError`，并加单测。

## 2. 编译/校验层

### 2.1 `expand_targets_missing`
- **现象**：run1 中 3 次 EXPAND_CANDIDATES 被 Validator 拒绝（`EXPAND_CANDIDATES needs region, frontier or view-direction targets`）。
- **原因**：编译器只透传 `target_region_ids`；当意图只有 patch 目标（或 region 被快照过滤）时为空。
- **处理**：EXPAND 同时透传 `target_patch_ids`（去重、≤8）；run2 失败降到 1 次（目标全部被过滤后为空）。
- **残余**：如果模型给的目标全是不存在的 id，仍会被拒绝；这是期望行为，但会降低合法率（1/12）。

### 2.2 失败候选与不可行候选
- 编译器在编译期就拒绝 `feasible=false` 或快照中不存在的候选；Validator 仍会二次检查 `candidate_known_failed`（D 测试覆盖）。真实 benchmark 中未出现「已知失败候选被重选」的执行，因为 benchmark 不执行运动。

## 3. 主动查询（B0 vs B1）

- **结果**：b0 66 缺口 / 0 工具 / 105k tokens；b1 67 缺口 / 41 工具 / 354k tokens。缺口 +1、grounding +0.1 pp、成本 ×3.37、延迟 +2.6 s。
- **原因（代码级）**：工具结果把**已有快照信息再返回一遍**（map summary/patch quality/frontiers 都在 prompt 里），模型查询后大多没有改变目标；且每次工具回灌 ~2–3k tokens。
- **判断**：当前 prompt 下「主动查询」没有证明价值。不能把 B1 的执行写成成功；下批应限制工具结果大小、要求「查询必须改变假设」、或只在冲突/不确定状态开放工具。

## 4. 结构缺口评测缺口

- 12 状态没有人工标注的缺口 ground truth，本批只测「是否报缺口」「证据是否 grounding」「id 是否被过滤」，**未测 P/R**。
- 模型倾向每状态报 5–6 个缺口，存在过度报告风险；grounding 94% 只说明引用的 evidence 存在，不说明缺口判断正确。
- 旧 prompt 没有 gap 字段，无法做「旧 vs 新缺口质量」的配对比较，只能比较「有能力/无能力」。

## 5. Isaac 闭环

- Experiment E 仅 2 步、单次；`STOP_BUDGET` 触发正确（预算耗尽≠完成），但没有走到 STOP_COMPLETE 或 STOP_BLOCKED。
- 未跑 A0/A1/A2/A3 的 12 步 ×3 种子对照，因此不能声称「全局 VLM 比 Local Greedy/Mock 更好或更差」。
- 失败恢复路径（底盘/机械臂失败）在本轮未触发，无法验证「运动失败单独记录、不归因 VLM」在真实闭环中的表现。

## 6. 成本/延迟

- 新 prompt + 工具单状态 ~29.5k prompt tokens，是旧 prompt 的 3.4 倍；E 中 2 步含 5 张图（~10k tokens/步）。
- 单步延迟 8–14 s（无 thinking）；带图/工具更慢；对 36 步扫描意味着 5–8 min 纯 API 时间，不含运动。

## 7. 已知设计缺口（非 bug，本批不做）

1. candidate 级实测增益未回灌：只有每步 `new_surface_voxels`，编译器无法用「预测增益 vs 实际增益」反馈。
2. reliability score 与几何误差负相关（−0.18），prompt 已写明不可单独驱动决策，但没有校准机制。
3. `snapshot_id` 仍不含 episode tag；已用 `snapshot_uid` 弥补，但旧 id 仍可能跨 Episode 撞号。
4. 质量报告（融合前）与 reliability（融合后）共用 `evidence_version`，语义差已在文档标注。

## 8. 下批优先级

1. 为 12 状态建立人工缺口标注，测结构缺口 P/R 与目标区域准确率（当前最大空白）。
2. 工具价值实验改为「必须改变假设」的强制链，或按状态只开放 1–2 个工具，降低 token。
3. 12 步 × A0–A3 × ≥3 种子闭环，GT 离线评价；运动失败单列。
4. candidate 增益归因：把 `new_surface_voxels` 按被选 candidate 回写候选池。
5. STOP_COMPLETE 的正例构造（达到 Guard 门槛的状态）验证停止链。
