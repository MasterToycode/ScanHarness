# M4-2.3B 全局重建 Prompt 设计

文件：`agent_harness/prompts/global_reconstruction_v1.md`（`PROMPT_VERSION="global_reconstruction_v1"`）。
加载：`global_planner/policy.py::load_global_prompt()`；缺失即报错（不再用 Python 字面量硬编码）。

## 1. 为什么独立成文件

- 审计发现旧 prompt 是 `vlm_live.py:67-128` 的字面量，无法版本化、无法与实验配对；
- 本批要比较「旧 prompt vs 新 prompt」在同一快照上的差异，prompt 必须是可寻址的制品；
- 文件带版本号，请求日志记录 `prompt_version`，Session 可回放。

## 2. 结构（6 节）

1. **身份与边界**：高层规划者；不控制关节/轮速/轨迹；只决定「看哪里/解决哪个全局问题」。
2. **可做的事**：读快照；主动调用 10 个只读工具；输出 Intent。
3. **证据原则（10 条）**：已观测 ≠ 完整；UNKNOWN ≠ FREE；点多 ≠ 质量好；高覆盖 ≠ 结构完整；低质量不能因点云稠密称可靠；多视角冲突要验证不可平均；无 GT 不得声称误差界；不确定标 UNCERTAIN；每个结构判断必须引用 evidence index；reliability score 只是记账信号（与 GT 误差相关仅 −0.18）。
4. **两种失败模式**：结构缺失（从未观测/只有边界）→ EXPAND/SELECT_VIEW 看向缺口；质量问题（稀疏/噪声/跨视角冲突/视角不足）→ REVISIT_REGION；两者并存要说清并解释优先级。
5. **主动查询**：只在不确定时查；0–3 次；每次有目的；不得用工具绕过 Validator/MotionBackend。
6. **全局规划与停止**：不得只选最大预测增益；权衡结构缺口/未知前沿/几何质量/跨视角一致性/边界/多分辨率/可达性/历史；STOP_COMPLETE 只是建议，预算耗尽不是完成。

## 3. 输出契约（写进 prompt 的硬规则）

- 只返回一个 JSON（无 markdown 围栏）；
- 给完整骨架（assessment/goal/planning/completion）；
- **每个 gap 必须复制快照里的真实 `region_id` 或 `patch_id`**，两者都空会被拒绝；
- 每个 gap 必须有 `evidence_refs`；
- `SELECT_VIEW` 必须给 `candidate_id`（来自 feasible 候选）；`EXPAND` 不给候选；
- `confidence` 必须 null；
- 禁止关节角/轮速/力矩/轨迹/waypoint。

## 4. 动态上下文（`GlobalReconstructionPolicy._context_text`）

在旧上下文基础上追加：

- `multires`：完整多分辨率视图（无则 `available=false` + reason）；
- `quality_evidence`：`observation_quality` 与 `reliability_memory` 摘要 + cautious 注释；
- `output_contract`：schema 版本、`snapshot_id` 拷贝要求、禁止字段。

上下文仍是 JSON，图片为可选附件（`max_images=5`）；工具结果每次返回四版本戳。

## 5. 版本与配对实验

- 旧 prompt 仍由 `RealVLMPolicy` 使用，不修改；新 prompt 只被 `GlobalReconstructionPolicy` 读取。
- `run_m4_2_3_benchmark.py --mode old,new` 在同一批快照上配对；请求日志保存 `prompt_version`、`snapshot_id`、`messages`（图片替 digest）。
- 任何 prompt 改动必须升版本号并重新跑配对；不允许用同一版本号改内容。

## 6. 已知限制

- Prompt 里没有强制「先查询再决策」，只写「不确定时查」；B0/B1 实验就是检验这一自由度是否有价值。
- 快照中的 region id 依赖当前 48 区划分；非飞机场景用 generic 区域，prompt 不假设具体命名。
- 模型可能返回包裹体（`{"type":"json_object","content":{...}}`）；policy 已做 benign unwrap，但这不是契约的一部分。
