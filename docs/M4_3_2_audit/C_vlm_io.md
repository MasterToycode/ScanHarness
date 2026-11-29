# C 审计：VLM 的输入/输出接口（M4-3.2 Batch0，只读）

审计范围：`agent_harness/vlm_live.py`、`vlm_tools.py`、`vlm_contracts.py`、`decisions.py`、`viewpoint_manager.py`、`candidates.py`、
`agent_harness/global_planner/{contracts,compiler,policy}.py`、`agent_harness/world/snapshot.py`、
`scripts/run_m4_2_live_scan.py` 的策略装配，以及 `runs/` 里已落盘的 request_log / run_meta / snapshot JSON。

约束遵守：未改任何 `.py/.yaml/.cmd/.json`；未启动 Isaac；未发起真实 API 调用（所有"实测"都是读 `runs/` 里已落盘的 JSON 或用只读 Python 复算，
复算用的是 `GlobalReconstructionPolicy._context_text` 对**已录制快照**做纯字符串拼装，不触网）。

---

## 0. 一句话结论

真实发给 DeepSeek 的输入 = **一份 29 K 字符的有界 JSON 摘要 + 最多 5 张 768 px 图 + 10 个只读工具**；
模型能看到的候选只有 **14 条**（全部无位姿矩阵、`target_point_world` 恒为 `null`、`target_region_ids` 恒为空），
机器人段**全 null**、历史段 `recent_gains` 泄的是字典键名，区域只有 10+10 条摘要，
且 `EXPAND_CANDIDATES` 在真实闭环里**必抛 TypeError 直接终结回合**——所以"模型看得到什么"与"设计文档说要给它什么"是两套东西。

排第一的可执行动作：Batch1 契约里先把 `expand` 的调用签名对齐（否则模型一按提示词去 EXPAND 就结束实验），再修 `_context_text` 的 `robot` / `recent_gains` 两处取值。

---

## 1. prompt 结构逐段表

### 1.1 两条独立通路

| 通路 | 系统提示来源 | 用户消息生成函数 | 何时用 |
|---|---|---|---|
| `RealVLMPolicy`（M4-2 / `deepseek_vlm`） | 代码字面量 `SYSTEM_PROMPT`，`agent_harness/vlm_live.py:67-128` | `RealVLMPolicy._context_text`，`agent_harness/vlm_live.py:1062-1195` | `--policy deepseek`（`scripts/run_m4_2_live_scan.py:450-462`） |
| `GlobalReconstructionPolicy`（M4-3.x / `global_vlm`） | Markdown 文件 `agent_harness/prompts/global_reconstruction_v1.md`（143 行 / 6,742 字符），由 `load_global_prompt` 读入（`agent_harness/global_planner/policy.py:33-37`，路径常量 `policy.py:30`） | 父类 `_context_text` 结果 **再追加** 三段后重排（`agent_harness/global_planner/policy.py:77-103`） | `--policy global_vlm`（`scripts/run_m4_2_live_scan.py:463-478`） |

两路都只发两条 message：`[{"role":"system",...},{"role":"user",...}]`（`agent_harness/vlm_live.py:1037-1060`）。
`_messages` 原文（`vlm_live.py:1037-1060`）：

```python
content: list[dict[str, Any]] = [{"type": "text", "text": text}]
for payload in images:
    content.append({
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{payload['b64']}"},
    })
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": content},
]
```

### 1.2 用户消息内部 15 段（覆盖实测 16 个键，实测字符数）

实测方法：`runs/m4_3_1/sessions/scan_session/run_m431_snap_20261119_155647/m431_snap_20261119_155647/snapshots/snap_000_map0001.json`
→ `GlobalReconstructionPolicy(RealVLMConfig(enable_tools=False, enable_multimodal=False), api_key="dummy")._context_text(snap, {"step":0,"remaining":None})`。
总长 **29,153 字符**，系统提示 6,742 字符。

| # | 段名 | 生成位置 | 关键内容（实测） | 截断常量:值 |
|---|---|---|---|---|
| 1 | `snapshot` | `vlm_live.py:1062-1068` | `{"decision_step":0,"env_version":0,"evidence_version":1,"map_version":1,"remaining_budget":null,"snapshot_id":"snap_000_map0001","state_version":1}` | 无 |
| 2 | `robot` | `vlm_live.py:1066`（**取值错误，见 §7**） | 8 个键全 `null`（`base_position_m/base_yaw_rad/joint_positions_rad/camera_pose_world_optical/observation_valid/frame_age_steps/execution_status`），`unavailable` 只列 4 个 ref | 无 |
| 3 | `target_map` | `vlm_live.py:1078-1079,1119` | `est_coverage` / `region_count` 等一级标量（190 字符） | 无 |
| 4 | `candidate_counts` | `vlm_live.py:1069-1077` | `{"feasible": 40, "total": 72, "visible": 48}` | 无 |
| 5 | `candidates` | `vlm_live.py:1147-1173` | 14 条，17 字段/条（8,649 字符） | `max_candidates_in_prompt=14`（`vlm_live.py:742`），切片 `feasible[: max_candidates_in_prompt]`（`vlm_live.py:1173`） |
| 6 | `worst_patches` | `vlm_live.py:1078-1079,1119` | 按 `completeness_score` 升序前 8（2,289 字符） | `max_patches_in_prompt=8`（`vlm_live.py:743`），`worst[: ...]`（`vlm_live.py:1119`） |
| 7 | `regions_observed` | `vlm_live.py:1120` | 10 条（5,210 字符） | `max_regions_in_prompt=10`（`vlm_live.py:744`） |
| 8 | `regions_unknown` | `vlm_live.py:1121` | 10 条（5,130 字符） | 同上 |
| 9 | `evidence_aggregates` | `vlm_live.py:1080-1088` | 只有 `completeness/exploration/reliability` 三族（2,465 字符） | 无（族白名单硬编码） |
| 10 | `evidence_refs_available` | `vlm_live.py:1091` | 60 条 id（2,959 字符） | `refs = refs[:60]`（`vlm_live.py:1091`） |
| 11 | `history` | `vlm_live.py:1181-1184` | `{"failed_candidates":[],"recent_decisions":[],"recent_gains":[6 个字典键名],"stop_denials":[]}`（200 字符） | `max_history_in_prompt=6`（`vlm_live.py:745`）；`stop_denials[:3]`（`vlm_live.py:1184`） |
| 12 | `environment` | `vlm_live.py` 同段 | 占用摘要（182 字符） | 无 |
| 13 | `multires` | `agent_harness/global_planner/policy.py:77-103` | 实测 `{"available": false, "reason": "multires not enabled / not recorded in this snapshot"}` | 无 |
| 14 | `quality_evidence` | 同上 | `observation_quality` + `reliability_memory` + 告诫句（236 字符） | 无 |
| 15 | `notes` / `output_contract` | 同上 | `output_contract` 240 字符：`must_copy_snapshot_id` + `forbidden: ["joint angles","wheel speeds","trajectories","torque"]`（`policy.py:100-102`） | 无 |

串接方式（`agent_harness/global_planner/policy.py:103`）：

```python
return json.dumps(base, ensure_ascii=False, sort_keys=True, default=str)
```

### 1.3 候选条目在 prompt 里的 17 个字段（实测逐字）

```json
{"base_position_m":[0.08999999999999986,-0.98,0.3],
 "camera_position_m":[0.08999999999999986,-0.68,0.7],
 "candidate_id":"gc_pool_m2b1_section_x+0.00_s-1",
 "feasibility_reason":"ok","feasible":true,
 "geometric_quality_prior":0.6694,"motion_cost":0.7940020147826892,
 "predicted_free_unknown_gain":959,"predicted_surface_gain":399,
 "predicted_total_gain":443.9,"quality_adjusted_gain":297.147,
 "source":"reliability_review","standoff_m":0.55,
 "target_frontier_ids":[],"target_patch_ids":["p_13_10_6"],
 "target_point_world":null,"target_region_ids":[]}
```

而 snapshot 里每条候选其实有 22 个键（`agent_harness/world/snapshot.py:1182-1230`）：
**被 prompt 丢掉的 5 个是 `camera_pose_world_optical`（4×4）、`base_pose_world`（4×4）、`expected_information_gain`（分项字典）、
`motion_feasibility`（字典）、`map_version`**。模型手上只有 `camera_position_m` 的 3 个浮点数。

### 1.4 系统提示对输出的硬约束

- `agent_harness/prompts/global_reconstruction_v1.md:132-136`：每个 `structural_gap` 必须从
  `target_map.observed_regions` / `unknown_regions` / `worst_patches` 里**逐字复制** `region_id` 或 `patch_id`。
- `agent_harness/prompts/global_reconstruction_v1.md:137-138`：`SELECT_VIEW` 的 `planning.candidate_id`
  必须取自快照里的可行候选。
- `agent_harness/global_planner/policy.py:100-102`：`forbidden` 列表禁止关节角/轮速/轨迹/力矩（只读约束）。

---

## 2. Snapshot 字段可用性矩阵

三个取值：**进 prompt**（模型不用动手就能看到）/ **靠工具**（要模型主动调 function calling）/
**断链**（字段存在、prompt 里没有、工具也查不到）。

| snapshot 段 | 字段 | 进 prompt | 靠工具 | 断链 | 证据 |
|---|---|---|---|---|---|
| `metadata` | `snapshot_id/map_version/env_version/evidence_version/decision_step` | ✅ | ✅ | | `vlm_live.py:1062-1068` |
| `metadata` | `state_version` `snapshot_uid` `episode_id` `run_id` | 部分（`state_version` 在） | ✅ `get_world_summary` 给 `snapshot_uid` | `episode_id`/`run_id` | `vlm_live.py:597-633` |
| `task_state` | `remaining_budget`（实测 `null`） | ⚠️ prompt 里这个值取自 `ctx["remaining"]`（`vlm_live.py:1102`），没读 `task_state`；实测为 `null` | ✅ `get_world_summary` 给 `budget`（`vlm_live.py:630`） | — | `vlm_live.py:1102`、`630` |
| `robot_state` | `base_pose` `camera` `arm` `execution_status` `pose_uncertainty_m` | ❌（读错段，全 `null`） | ✅ `get_robot_state`（`vlm_live.py:564-579` 走对象属性而非 dict，取值正确） | | `vlm_live.py:1066` vs `564-579` |
| `sensor_state` | `current_rgb_ref` `observation_quality` `frame_age_steps` | 只进了 `unavailable` 列表 | ❌ | 质量分/帧龄数值 | 实测 `robot` 段 |
| `target_map` | `observed_regions`（14 字段/条） | ✅ 10/12 条 | ✅ `get_region_evidence`（上限 48） | | `vlm_live.py:1120`、`581-592` |
| `target_map` | `unknown_regions` | ✅ 10/12 条 | ✅ 同上 | | `vlm_live.py:1121` |
| `target_map` | `patches`（24 条，`patch_count` 27 → 截断） | 只有最差 8 | ⚠️ `get_patch_quality` 上限 20，能补一部分 | 完整 24 条一次看不到 | `vlm_live.py:1119`、`493` |
| `target_map` | `frontier_bins` | ❌ | ✅ `get_frontiers`（上限 24） | | `vlm_live.py:511` |
| `target_map` | `multires` | ⚠️ 只进 `available/reason` | ✅ `get_multires_summary` | | 实测 `multires` 段 |
| `candidate_views` | 22 字段/条 × 48 | 17 字段 × 14 条 | ✅ `get_candidate_views`（clamp 15，且**无位姿无 target_point**，`vlm_live.py:542-556`） | 位姿矩阵、`target_point_world`、`expected_information_gain` 分项 | 见 §1.3 |
| `reconstruction_evidence` | `evidence_index`（~182 条） | 只 60 条 id + 3 族聚合标量 | ❌ 无按 id 取值的工具 | `frontier/visibility/uncertainty` 三族数值 | `vlm_live.py:1080-1091` |
| `agent_history` | `recent_decisions` | ✅ 6 条 | ✅ `get_scan_history`（上限 24） | | `vlm_live.py:1181`、`652` |
| `agent_history` | `failed_candidates` | ✅ 6 条 | ✅ 同上 | | `vlm_live.py:1182` |
| `agent_history` | `exploration_progress`（字典） | ❌ 变成键名列表 | ✅ `get_map_summary` 间接 | 真实增益序列 | `vlm_live.py:1183` |
| `agent_history` | `map_changes` | ❌ | ❌ | 每步地图变化 | `agent_harness/world/snapshot.py:1298-1340` |
| `attachments` | 7 类 PNG 引用 | 附件走 image 通道 | — | — | `vlm_live.py:993-1035` |
| 顶层 | `notes` | ✅ | | | 实测 `notes` 段 518 字符 |

**统计口径**：`target_map.observed_regions` 只有 12 条（`agent_harness/world/target_layer.py:154-229`），prompt 取 10；
`patches` 在快照里先被截断成 24 条（实测 `patch_count: 27` → `patches: 24`），prompt 只给其中最差 8 条，
`get_patch_quality` 读的也是**同一份被截断的 24 条**（`vlm_live.py:495`，上限 20 `/493`）→ 剩下的 **3 条 patch 没有任何通道能看到**。

---

## 3. 附件与工具清单

### 3.1 图像附件

| 项 | 值 | 证据 |
|---|---|---|
| 种类枚举 | `("rgb","pointcloud_views","completeness_heatmap","candidate_distribution","frontier_distribution")` | `agent_harness/vlm_live.py:59-65` |
| 每步张数 | `kinds = IMAGE_KINDS[:max_images]`；`deepseek` 默认 **4** 张，`global_vlm` 强制 **5** 张 | `vlm_live.py:1006`、`737`；`agent_harness/global_planner/policy.py:222`、`scripts/run_m4_2_live_scan.py:474` |
| 生成函数 | `ScanStateSnapshot` 附件渲染器 `agent_harness/world/attachments.py`（`_MIN_DPI = 140`，`attachments.py:115`；figsize 8.6×6.2 / 12.0×5.0 / 15.0×5.2 / 12.4×5.4 / 15.6×5.2 / 9.0×7.6 / 9.4×7.8，`attachments.py:581/612/667/709/787/835/976`） | — |
| 落盘→发送路径 | `_images`（`vlm_live.py:993-1035`）渲染→写 `{kind}.png`→`_b64_image(path, side=self.config.image_side_px)` | `vlm_live.py:1029` |
| 降采样 | `image_side_px=768`；只在 `max(w,h) > side` 时等比缩放（`_b64_image`，`vlm_live.py:787-800`） | `vlm_live.py:738` |
| 实测尺寸 | 5 张全宽 768：rgb 768×553、pointcloud_views 768×266、completeness_heatmap 768×334、candidate_distribution 768×637、frontier_distribution 768×256 | `runs/m4_2/m431_A2_s1_20261119_162946/vlm/step_008/attempt_00/run_meta.json` |
| 可否关闭 | 可。`enable_multimodal=False` → `_images` 直接返回 `[]`；CLI `--no-images` | `vlm_live.py:1000-1004`、`scripts/run_m4_2_live_scan.py:98-99,471` |
| 实际是否开 | M4-3.1 主实验**关**（`images: []`），A2 闭环**开**（5 张） | `runs/m4_3_1/geometry/m431_geom/api/step_000/attempt_00/request_log.json` 对照 `runs/m4_2/m431_A2_s1_.../vlm/step_008/.../run_meta.json` |

### 3.2 只读工具

**闭环链（`LiveWorldToolRegistry`，`agent_harness/vlm_live.py:238-725`）——10 个，全部只读**

| 工具 | 参数 schema | 返回结构 | 条数 clamp | 行号 |
|---|---|---|---|---|
| `get_map_summary` | `{}` | 版本 + target 体素计数 + `est_coverage` + environment 计数（**注意：真实实现里没有区域状态计数，也没有 remaining budget**） | — | `464-489` |
| `get_patch_quality` | `patch_id?`, `limit 1..20` | 按 `completeness_score` 升序（最差优先），数据源是快照里已截断的 24 条 | 20 | `491-507`、`503` |
| `get_frontiers` | `kind ∈ {surface,free_unknown,all}`, `limit 1..24` | frontier bin + 体素数 + 质心 | 24 | `511` |
| `get_candidate_views` | `limit 1..40`, `feasible_only?` | id/gain/cost/feasible/patch/frontier/standoff（**无位姿、无 target_point**） | `min(limit, candidate_limit=15)` | `533`、`542-556` |
| `get_robot_state` | `{}` | 底盘/相机位姿、关节、执行状态、unavailable | — | `564-579` |
| `get_region_evidence` | `limit 1..48` | `observed`/`unknown` 两族 | 48 | `581-592` |
| `get_world_summary` | `{}` | target/env/multires/robot/budget/snapshot_uid | — | `597-633` |
| `get_multires_summary` | `{}` | 多分辨率摘要 | — | `635-649` |
| `get_scan_history` | `limit 1..24`, `region_id?` | decisions / failed_candidates / `region_observation_counts` | 24 | `651-675` |
| `get_local_surface` | `region_id?`, `patch_id?`, `limit 1..400` | 表面点采样 | 400 | `677-699` |

返回值统一包一层版本戳（`vlm_live.py:424-439`）：

```python
return {"versions": {"map_version":..., "env_version":..., "state_version":..., "evidence_version":...}, "data": ...}
```

**probe 链（`SessionToolRegistry`，`agent_harness/vlm_tools.py:101-343`）——5 个**：
`get_map_summary` / `get_patch_quality`（1..20，`vlm_tools.py:137`）/ `get_frontiers`（`kind ∈ {surface,unknown,both}`，1..20，`:149-150`）/
`get_candidate_views`（1..40，服务端 `limit = min(limit, 15)`，`:283-285`）/ `get_robot_state`（`:172-177`）。

**调用预算 / 防重复**：**没有接进 `_chat`**。

- `QueryBudget` 定义在 `agent_harness/global_planner/orchestrator.py:18-29`（`max_calls=6`、`max_result_bytes=24000`、`max_seconds=60.0`、`clamp()`），
  但 `vlm_live.py` **没有 import 它**，`_chat` 里也没有任何调用计数（`vlm_live.py:1198-1319`）。
- 唯一的预算 = 轮数上限 `max_tool_rounds=3`（`vlm_live.py:736`，判断在 `vlm_live.py:1235`）；
  单条工具结果另有硬截断 `body[:12000]`（`vlm_live.py:1259`）。
- 无重复调用拦截：同一 `(name, args)` 可以被反复调用；只有事后审计 `summarize_tool_usage`（`agent_harness/global_planner/policy.py:198`）。

**落盘字段**（`ToolCallRecord`，`vlm_live.py:181-197`）：

```python
def as_dict(self) -> dict[str, Any]:
    return {"name": ..., "arguments": ..., "ok": ..., "error": ..., "versions": ...}
```

`result` **不在** `as_dict()` 里 → 工具返回体从不落盘。实测 `run_meta.json` 的 `tool_calls` 只有
`[{name, arguments, ok, error, versions}]`，例如
`runs/m4_2/m431_A2_s1_20261119_162946/vlm/step_008/attempt_00/run_meta.json`：
`get_patch_quality{limit:12}`、`get_region_evidence{limit:48}`、`get_frontiers{kind:"all",limit:20}`、`get_scan_history{limit:10}`，全部 `ok:true`。

**真实调用统计**（扫 `runs/**/run_meta.json` 中 `tool_calls` 为列表的 301 份）：

| 工具 | 次数 |
|---|---|
| `get_patch_quality` | 166 |
| `get_candidate_views` | 75 |
| `get_region_evidence` | 58 |
| `get_frontiers` | 49 |
| `get_scan_history` | 48 |
| `get_map_summary` | 44 |
| `get_world_summary` | 28 |
| `get_robot_state` | **1** |
| `get_local_surface` / `get_multires_summary` | **0** |

---

## 4. 契约与校验链路

### 4.1 候选 id → 真实位姿：三段式，每段都有人守

1. **编译期（global 链专属）**：`agent_harness/global_planner/compiler.py:237-253`

```python
if action == "SELECT_VIEW":
    candidate = str(intent.planning.candidate_id or "")
    if not candidate:
        raise IntentCompileError("SELECT_VIEW requires planning.candidate_id")
    row = _candidate_row(payload, candidate)
    if row is None:
        raise IntentCompileError(f"candidate {candidate!r} is not in the snapshot")
    if row.get("feasible") is False:
        raise IntentCompileError(f"candidate {candidate!r} is marked infeasible")
    spec = DecisionActionSpec(kind=kind, candidate_id=candidate,
                              target_patch_ids=tuple(row.get("target_patch_ids") or ())[:8], ...)
```

`_candidate_row` 只在 `candidate_views.candidate_list` 里找（`compiler.py:89-95`）。

2. **契约期**：`DecisionValidator._check_candidate_exists`，`agent_harness/decisions.py:531-551`

```python
candidate = self._find_candidate(decision.action.candidate_id)
if candidate is None:
    return [ValidationIssue("unknown_candidate",
        f"candidate {decision.action.candidate_id!r} is not in the current snapshot")]
failed = _failed_candidate_ids(self.snapshot)
if decision.action.candidate_id in failed:
    return [ValidationIssue("candidate_known_failed",
        f"candidate {decision.action.candidate_id!r} already failed earlier in this episode")]
```

十个检查的调度顺序在 `decisions.py:442-451`（`format → snapshot_id → versions → candidate_exists → candidate_feasible →
no_control_fields → evidence_refs → action_payload → stop_evidence → blocked_evidence`）。

3. **执行期**：`agent_harness/executor.py:439-451`

```python
if decision.candidate_id is not None:
    for candidate in candidates:
        if getattr(candidate, "candidate_id", None) == decision.candidate_id:
            return candidate, "ok"
    return None, f"candidate {decision.candidate_id!r} not in pool"
```

位姿来源：`agent_harness/executor.py:504-512`

```python
def _resolve_pose(self, decision, candidate):
    if decision.suggested_camera_pose_world_optical is not None:
        return _pose_matrix(decision.suggested_camera_pose_world_optical)
    if candidate is None:
        return None
    pose = getattr(candidate, "camera_pose_world_optical", None)
```

> **缝合点**：`_resolve_pose` **优先用决策里自带的 4×4**。`global_vlm` 链的 `compile_intent` 从不设置它
> （`compiler.py:246-253`），所以走 pool 里那条候选的位姿，id→位姿是严格的；但 M4-2 的 `deepseek_vlm` 链
> 只要模型输出 `action.suggested_camera_pose_world_optical`（`decisions.py:158-166` 只校验是不是 4×4），
> 执行器就用模型的矩阵而不是候选的矩阵 → **这一条通路的 id 绑定不严格**。

### 4.2 被过滤的候选（`feasible=False`）还能不能被引用？

- **prompt 里看不到**：`agent_harness/vlm_live.py:1069-1077`

```python
feasible = [c for c in candidates if c.get("feasible") is not False]
```

实测 48 条候选里 `feasible` 三态为 `true 227 / false 82 / null 27`（7 份快照、336 条汇总），
单份快照是 `true 36 / false 8 / null 4` → **每步有 8 条候选被 prompt 隐藏**，但模型在 `worst_patches`/区域里仍能看到相关 patch。

- **若模型仍拼出这个 id**：`_check_candidate_exists` 会通过（它确实在快照里，因为快照保留全部 48 条），
  然后 `_check_candidate_feasible` 拒绝（`decisions.py:581-588`）：

```python
if candidate is not None and candidate.get("feasible") is False:
    return [ValidationIssue("candidate_infeasible",
        f"candidate {candidate_id!r} was rejected by feasibility: {reason}")]
```

执行器还有第二道：`executor.py:283-292`（`feasible is False` → `OUTCOME_INFEASIBLE`，不执行）。
global 链更早一步就被 `compiler.py:244-245` 的 `IntentCompileError` 挡掉。

- **`feasible=None`**：prompt **会**发给模型（`is not False`），validator 也放行（`is False` 判断），
  执行器把它交给 `backend.plan()` 决定（`executor.py:294-317`）→ **未知可行性 = 允许尝试**，这解释了 `null 27/336` 的行为差异。

### 4.3 版本校验：三层，但 VLM 链的第一层被覆盖了

| 层 | 代码 | 实际作用 |
|---|---|---|
| prompt 侧 | `agent_harness/global_planner/policy.py:100` 要求模型 `must_copy_snapshot_id`；`policy.py:159-162` 校验 `intent.snapshot_id != live` → `StaleSnapshotError` | **真实生效**（模型抄错就整步作废） |
| 决策侧 | `agent_harness/vlm_live.py:1468-1474`：`based["snapshot_id"]/["map_version"]/["evidence_version"]` 被**服务端强制覆盖**成真快照值 | 使 `decisions.py:490` 的 `snapshot_mismatch` 与 `decisions.py:505` 的 `stale_decision` 对 VLM 链**结构上永不触发** |
| 校验侧 | `decisions.py:500-521`：`map_version` 恒查，`evidence_version` 只在 `strict=True` 查 | 对 Mock/Greedy/桥接策略是有意义的 |

`decisions.py:513-520`：

```python
if self.strict and current_evidence >= 0 and decision.based_on.evidence_version != current_evidence:
    issues.append(ValidationIssue("stale_evidence",
        f"decision evidence_version={...} but snapshot evidence_version={current_evidence}"))
```

发 API 前另有一道活体守卫：`vlm_live.py:854-864` 比较 `_versions(world)` 与快照 metadata，不一致抛 `StaleSnapshotError`；
`vlm_live.py:946-956` 的 `_require_context` 再比一次绑定的 `snapshot_id`。

### 4.4 失败候选的传播（`candidate_known_failed`）

闭环把执行失败的 id 追加进 `failed_candidates`（`agent_harness/scan_loop_v2.py:1416-1428`）：

```python
failed_candidate_id = getattr(executor_outcome, "candidate_id", None)
if failed_candidate_id and executor_outcome.status in _FAILED_STATUSES:
    failed_candidates.append({"candidate_id": str(failed_candidate_id), "reason": "...", "step": step})
```

下一帧快照的 `agent_history.failed_candidates` 带上它（`agent_harness/world/snapshot.py:1298-1340`），
prompt 里最多显示 6 条（`vlm_live.py:1182`），validator 用它拒绝重选（`decisions.py:542-549`）。

---

## 5. 异常与回退

### 5.1 传输层（`vlm_live.py:1356-1425`）

```python
for attempt in range(self.config.max_retries + 1):
    ...
    if exc.code in (429, 500, 502, 503, 504) and attempt < self.config.max_retries:
        ...                                  # 退避 2*(attempt+1) 秒
```

| 情况 | 重试 | 最终行为 | 落盘 |
|---|---|---|---|
| 429/500/502/503/504 | 最多 `max_retries=2`（共 3 次） | 仍失败 → `raise` | `request_log.json` 只有 digest/roles/tool_names |
| 其它 4xx（400/401/403/404） | **不重试**，立即 `raise` | 抛给循环 | 同上 |
| 传输错误 / 超时（`timeout_s=300`） | 重试 | `raise` | 同上 |
| 循环耗尽 | — | `RuntimeError` | — |

### 5.2 解析层

- `_extract_json`（`vlm_live.py:1428-1440`）：空 content 直接 `ValueError`；剥 ```` ``` ```` 围栏；取首个 `{` 到末个 `}` 再 `json.loads`。
- 控制字段命中（`vlm_live.py:1456-1467` / `agent_harness/global_planner/policy.py:134-141`）：写 `control_field_rejected.json` 后 `ValueError`。
- Intent schema 不合法（`policy.py:148-157`）：写 `intent_invalid.json`，记录 `intent_errors`，**向上抛**让循环走回退。

### 5.3 reasoning 吃满 max_tokens

`vlm_live.py:1282-1299`：`content` 为空且 `finish_reason == "length"` → **只重试一次**，`max_tokens = min(32000, max_tokens*2)`。
思考档位预算 `THINKING_LEVELS`（`vlm_live.py:52-57`）：`off{disabled,6000}` / `low{budget 512,8000}` / `high{4096,12000}` / `max{16384,26000}`。

### 5.4 循环层（`agent_harness/scan_loop_v2.py`）

```text
policy.decide 抛异常 ──► policy_errors += 1（1062-1065）
                      └► 校验失败也走同一累加（1088-1107）
                     ──► 连续 3 次（max_policy_errors=3，scan_loop_v2.py:66）
                          → termination = STOP_UNCERTAIN（1111-1119）
EXPAND 决策 ──► _expand 抛 TypeError 被吞（1685-1687）→ None → STOP_NO_FEASIBLE_VIEW（1175-1194）
expand 之后重新决策再抛异常 ──► STOP_ERROR（1229-1238）
StopGuard 连续 3 步缺证据 ──► STOP_BLOCKED（1026-1035）
```

**关键缺口：没有确定性回退策略。** `run_m4_2_live_scan.py:462` 与 `:478` 对 `deepseek`/`global_vlm` 都返回
`(policy, None)`，而循环调执行器时又把回退写死成 `fallback_policy=None`（`scan_loop_v2.py:1391`）：

```python
executor_outcome = self.executor.execute(legacy_decision, context=context, pool=pool,
                                         fallback_policy=None, ...)
```

后果：模型给 `CONTINUE`/`UNCERTAIN` 时执行器只能 `NOT_EXECUTED`（`executor.py:217-226`），
`fallback_on_denied_stop` 分支（`scan_loop_v2.py:1299`）在真实实验里**永远进不去**。

---

## 6. 三条策略链的字段级差异

真实实验对应关系（`runs/m4_2/*/m4_2_loop.json` 的 `policy` 字段）：

| 臂 | policy 名 | 实现入口 |
|---|---|---|
| A0（LocalGreedy 基线） | `legacy_greedy_live` | `scripts/run_m4_2_live_scan.py:249-372` |
| A1（MockGlobalAgent） | `mock_agent_bridge` | `agent_harness/policies_v2.py:467-483` → `agent_harness/policies.py:550-644` |
| A2（RealVLM） | `global_vlm[off]` | `agent_harness/vlm_live.py:1062-1195` + `agent_harness/global_planner/policy.py:61-103` |

| 能力 | A0 LocalGreedy | A1 MockGlobalAgent | A2 RealVLM（global_vlm） |
|---|---|---|---|
| 候选位姿矩阵 | ✅ 快照 `camera_pose_world_optical` 直接参与匹配（`run_m4_2_live_scan.py:321,355-359`，容差 0.08 m） | ⚠️ `CandidateProposal` 对象带位姿，但决策只落 `candidate_id`（`policies.py:817`） | ❌ prompt 只有 `camera_position_m`（§1.3） |
| `target_point_world` | ❌ 不读 | ❌ 不读 | ❌ 14/14 `null` |
| region 优先级（`priority` 2/1/0） | ❌ | ❌ `region_hint` 只塞 `patch_ids/frontier_ids`（`agent_harness/scan_context_bridge.py:200`） | ⚠️ 10+10 条区域记录里有 `priority`，但候选的 `target_region_ids` 恒空 |
| 失败候选 | ❌ 只有本地 `self._used`（`run_m4_2_live_scan.py:264`） | ⚠️ 经 `agent_history.failed_candidates` 投影进 `ScanContext.observation_history` | ✅ prompt 6 条 + validator `candidate_known_failed` |
| 工具（function calling） | ❌ 无 | ❌ 无 | ✅ 10 个只读工具（§3.2） |
| 图像附件 | ❌ 无 | ❌ 无 | ✅ 4–5 张 768 px（§3.1） |
| 历史累计增益 | ❌ | ⚠️ `observation_history`（每步增益） | ❌ `recent_gains` 退化成字典键名（§7） |
| 证据三族聚合 | ❌ 不读证据 | ✅ `_aggregate(context, "completeness_score")` 等（`policies.py:588-596,630-635`） | ✅ 3 族标量（`vlm_live.py:1080-1088`） |
| 全量 patch（24 条） | ❌ | ⚠️ `_patch_defects` 用到证据里的 patch 行 | ⚠️ 8 条 + 工具 20 条 |
| 4×4 相机位姿自述 | ✅（匹配后的 id） | ❌ | ⚠️ 只有 3 维位置 |

一句话：**A0 有几何没语义，A1 有语义没感知，A2 有语义+感知但几何是残的、历史是坏的**。

---

## 7. 断链清单

### 7.1 字段存在但没人用（死字段）

| 字段 | 位置 | 事实 |
|---|---|---|
| `candidate.target_region_ids` | `agent_harness/world/snapshot.py:1182-1230` | **336/336 全为空**（7 份快照汇总，100%）。根因：`viewpoint_manager.generate` 调用时**没传 `region_ids`**（`agent_harness/scan_loop_v2.py:869-883`），`_convert` 只能得到空元组（`agent_harness/viewpoint_manager.py:356-408`），而 `agent_harness/candidates.py` 全文 **0 次**出现 "region" |
| `candidate.target_point_world` | 同上 | prompt 实测 14/14 `null`；`get_candidate_views` 也不返回它（`vlm_live.py:542-556`）→ 模型永远不知道这条候选"看哪儿" |
| `agent_history.map_changes` | `agent_harness/world/snapshot.py:1298-1340` | prompt 无、工具无 |
| `evidence` 的 `frontier/visibility/uncertainty` 三族 | `agent_harness/world/snapshot.py:853-939` | prompt 只挑 `completeness/exploration/reliability`（`vlm_live.py:1080-1088`） |
| `robot_state.*` | snapshot 里有完整 11 键 | prompt 读错段（`vlm_live.py:1066` 取 `sensor_state`）→ 全 `null`；只有调 `get_robot_state` 才拿到（实测 301 份记录里只调过 **1 次**） |
| `exploration_progress` | `agent_harness/world/snapshot.py:1310-1339`（字典） | `vlm_live.py:1183` 用 `list(dict)` → prompt 里 `recent_gains` 变成 6 个键名 `["accumulated_points","done_voxels","env_version","est_coverage","est_coverage_semantics","frontier_voxels"]` |
| `ViewpointManager.expand` | `agent_harness/viewpoint_manager.py:253-273` | 实现是超集（`tests/test_m3_2_2_viewpoint_manager.py::test_expand_is_a_superset`），但唯一生产调用方 `scan_loop_v2.py:1665-1684` 传的 kwargs 对不上 |

### 7.2 模型需要但拿不到（真断链）

1. **候选的实际几何**：只有 `camera_position_m`（3 浮点），没有朝向、没有 `target_point_world`、没有 4×4
   → 无法判断"这一步是俯看还是侧扫"，只能靠 `standoff_m` 和 patch id 猜。
2. **机器人在哪、上一帧成不成功**：prompt 里 `robot` 全 `null`，`get_robot_state` 在 301 份记录里只被调 1 次
   → 模型实际上是在"闭眼"规划，`base_position_m` 的可用性靠候选自带的位置间接恢复。
3. **扫描进展的真实增量**：`recent_gains` 是字典键名；`recent_decisions` 6 条且只含 `action/candidate_id/reason[:240]`
   → 模型无法回答"上一步到底买到了多少表面"。
4. **哪些候选已经被试过**：`failed_candidates` 只收执行失败（`scan_loop_v2.py:1416-1428`），
   **成功执行过的候选不在名单里**，prompt 也没有"已访问"标记 → 实测出现同一候选被重复选（`gc_dir_p_13_9_6_00_045_+0.00` 在 step 2 与 step 4 各选一次，见 `runs/m4_2/m431_A2_s1_20261119_162946/m4_2_loop.json` 的 `step_log`）。
5. **区域优先级 ↔ 候选的桥**：区域有 `priority`（2 UNRESOLVED / 1 UNKNOWN / 0 其它），但候选 `target_region_ids` 空
   → 模型没法按"未解决区域"筛候选，只能靠 `source` 字符串和 patch id 自己推断。

### 7.3 工具自身的两个实现 bug（影响模型能查到什么）

- `_history`（`agent_harness/vlm_live.py:651-675`）读 `regions.get("observed_regions")` / `["unknown_regions"]`，
  但 `_regions` 返回的键是 `observed` / `unknown`（`vlm_live.py:586-591`）→ `region_observation_counts` **恒为空字典**，
  且 `region_id` 过滤因此完全失效。
- `_local_surface`（`agent_harness/vlm_live.py:686-692`）：`picked = points[: len(idx)][:limit]` 忽略了 `idx` 的取值，
  patch 查询返回的是点云前 N 个点，不是该 patch 的点。

---

## 8. 对 Batch1 契约的直接约束

按优先级（每条都能落到一个文件一处改动，且都可测）：

1. **`EXPAND_CANDIDATES` 必须要么修好、要么在 prompt 里禁掉。**
   现状：模型一次 EXPAND = 一次回合终结（`m431_A2_s1` 第 8 步，`STOP_NO_FEASIBLE_VIEW`，`decision_steps: 8`）。
   约束：Batch1 若保留 EXPAND，必须让 `scan_loop_v2._expand` 的 kwargs 与 `GlobalViewpointManager.expand` 签名一致
   （`base/observation_id/target_patch_ids/target_frontier_ids/view_directions`），并且 `expand()` 返回值要能被
   `_candidate_segment` 直接吃；在此之前 prompt 应显式声明"EXPAND 不可用"。

2. **候选必须带可判定的几何。** 底线：`target_point_world` 与"相机朝向"二者至少一个进 prompt；
   否则一切"从哪个方向补扫"的决策都是猜。数据已经存在（`_candidate_view` 22 字段里的 4×4），只是没发。

3. **`target_region_ids` 要么真填、要么从 schema 里删。**
   现在 336/336 空值让"按未解决区域选题"这条设计完全落空；填它的唯一正确位置是
   `scan_loop_v2.py:869-883` 调 `generate()` 时传 `region_ids=`（`viewpoint_manager.py:363,378` 已支持）。

4. **机器人状态必须进 prompt（不是只靠工具）。** `vlm_live.py:1066` 改读 `robot_state` 即可；
   同时该字段进 Batch1 的"必填可见字段"清单，防回归（`get_robot_state` 实测 301 份只被调 1 次，不能指望模型主动查）。

5. **历史必须给增益数值，不能给键名。** `recent_gains` 改读 `exploration_progress` 的 6 个标量
   （`accumulated_points/done_voxels/frontier_voxels/est_coverage/undone_surface_fraction/unexplored_direction_fraction`），
   并补"本步新增表面/自由体素"。

6. **"已尝试候选"必须可见且可拒。** 现状只有失败候选进 `failed_candidates`；成功过的候选可被无限重选。
   契约层应新增 `attempted_candidates`（含成功），validator 加一条对应检查，或至少在 prompt 里标 `already_used`。

7. **工具预算要真接。** `QueryBudget`（`orchestrator.py:18-29`）目前只被事后统计用到；
   Batch1 若继续开工具，必须把 `max_calls/max_seconds/max_result_bytes` 接进 `_chat` 的循环（`vlm_live.py:1235`），
   并把 `ToolCallRecord.result` 落盘（现在 `as_dict()` 丢掉返回体，事后无法复现模型看到了什么）。

8. **版本校验的有效性要写清楚。** 因为 `_parse` 会覆盖 `based_on`（`vlm_live.py:1468-1474`），
   VLM 链真正起作用的版本守门只有 `policy.py:159-162` 的 `intent.snapshot_id` 比对；
   Batch1 契约里应把这一条写成显式要求（模型输出必须回抄 `snapshot_id`），不要依赖 validator 的 `stale_decision`。

9. **`suggested_camera_pose_world_optical` 的去留要定死。** 执行器优先用它（`executor.py:505-506`），
   而它一旦被模型填上，候选 id ↔ 位姿的绑定就断了。Batch1 建议：`global_vlm` 链禁止该字段（或编译器强制丢弃），
   只允许 `candidate_id` 单一路径。

10. **失败回退要有确定性兜底。** 现在 `fallback_policy=None` 写死在 `scan_loop_v2.py:1391`，
    模型连续失败 3 次直接 `STOP_UNCERTAIN`。Batch1 应显式声明"VLM 不可用时的确定性策略"
    （例如 `GreedySnapshotPolicy`，`agent_harness/policies_v2.py:492-553`），并让该策略的决策进入同一份落盘记录。

---

### 附：本审计用到的实测数据索引

| 结论 | 数据位置 |
|---|---|
| prompt 29,153 字符 / 16 段 / 14 候选 / 8 patch / 10+10 区域 / 60 refs | `runs/m4_3_1/sessions/scan_session/run_m431_snap_20261119_155647/m431_snap_20261119_155647/snapshots/snap_000_map0001.json` 的只读复算 |
| robot 段全 null、recent_gains 是键名、target_point 14/14 null | 同上复算打印 |
| 5 张 768 px 图、tool_calls 落盘字段 | `runs/m4_2/m431_A2_s1_20261119_162946/vlm/step_008/attempt_00/run_meta.json` |
| EXPAND → 回合终结 | `runs/m4_2/m431_A2_s1_20261119_162946/m4_2_loop.json`（`termination.code=STOP_NO_FEASIBLE_VIEW`） |
| 336/336 空 `target_region_ids`、48/48 截断自 72 | `runs/m4_3_1/sessions/**/snapshots/*.json`（7 份） |
| 无图无工具的真实请求形态 | `runs/m4_3_1/geometry/m431_geom/api/step_000/attempt_00/request_log.json` + `run_meta.json` |
| 工具调用 301 份统计 | `runs/**/run_meta.json` |
