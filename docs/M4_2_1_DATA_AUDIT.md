# M4-2.1 Phase 0 数据审计：六组真实 GUI 在线闭环的可复用数据边界

- 审计对象：`D:\isaac\embodied_ai` 的 M4-2 六组 run（A0/A1/A2/A3/B0/B1）
- 审计日期：2026-11-18
- 审计模式：只读。未修改任何代码、配置、run 产物或 agent memory；本文件是唯一写入。
- 结论口径：本文的「可用」指不重启 Isaac、只用磁盘上已有文件即可离线复算；「缺失」指在六组 run 目录、session 目录和 `agent_memory` 中都找不到对应数组或字段。
- 代码行号以审计时的磁盘源码为准；数据文件以审计时实际枚举为准。

## 0. 结论摘要

1. 六组 episode 的主链路都能从 session 目录重放：snapshot → decision → execution → metrics → world state 的文件引用完整，六组分别有 12/19/29/35/15/29 个执行步、139 个 snapshot、125 个融合帧。
2. 任务书里「M4-2 未落盘逐帧 depth」这一条需要修正：`agent_memory/episodes/<episode_id>/observations/obs_NNNNNN/arrays.npz` 实际保存了 **125 帧** 的 `rgb`、`depth`（米制）、`target_mask`，并配 `meta.json`。depth 不是「完全没有」，而是「不在 run/session 目录里」。
3. 「没有地图数组」也需要修正为「没有逐步地图数组，但有稀疏的全局地图快照」：`agent_memory/maps/map_vNNNNNN/belief_voxels.npz` 有 18 个版本、每个 2,700,000 体素的状态数组；但只在每 5 个融合帧和 episode 结束时落盘，且 A0、B0 因版本号被旧 episode 占用而 **一个快照都没有**。
4. 真正缺失的核心数据是：每步单帧相机系/世界系点云、每步融合前后地图数组对、环境地图数组、每步 commanded/mapping/GT 位姿、完整 VLM prompt 文本、被拒绝尝试的 validation 记录。它们分别卡住 E1 的逐帧产出核验、E3 的逐步融合审计和 E4 的候选反事实。
5. 关联键存在三类硬伤：`decision_id` 由模型/策略提供并直接当文件名，导致 A0/A1/A3 的 step0 决策文件被后续步覆盖、B0 只剩最后一条；`map_version` 在共享的 `agent_memory/maps` 里跨 episode 撞号，导致后跑的组静默丢地图；`execution.decision_step` 与文件名/外层 step 不一致。`session_link_report.json` 只检查文件存在，所以这些问题全部显示 `ok: true`。
6. 实验可复用性：**E2 运动位姿可完全复用历史数据**；**E1 单帧几何可复用 125 帧**；**E3 融合只能做部分组、稀疏版本**；**E4 候选实际收益只能算被选中候选，无法回答未选候选的反事实**。补采不需要重调 DeepSeek：用历史决策回放 + Isaac 采集即可覆盖 E1/E3/E4 的缺口。

## 1. 产物清单与体量

### 1.1 六组 run 与最终点云

| 组 | episode 目录（`runs/m4_2/`） | 最终点云（`runs/m4_2/`） | 点数 | 点云内 map_version | 执行步 | ok/失败 | 终止码 | 墙钟 s |
|---|---|---|---:|---:|---:|---:|---|---:|
| A0 | `m4_2_A0_thinking_off_20261118_175425` | `m4_2_A0_thinking_off_surface.npz` | 3443 | 10 | 12 | 9/3 | `STOP_UNCERTAIN` | 498.4 |
| A1 | `m4_2_A1_thinking_low_20261118_180243` | `m4_2_A1_thinking_low_surface.npz` | 3880 | 18 | 19 | 17/2 | `STOP_UNCERTAIN` | 941.4 |
| A2 | `m4_2_A2_thinking_high_20261118_181824` | `m4_2_A2_thinking_high_surface.npz` | 4131 | 21 | 29 | 20/9 | `STOP_EXECUTION_FAILURE` | 1186.3 |
| A3 | `m4_2_A3_thinking_max_20261118_183811` | `m4_2_A3_thinking_max_surface.npz` | 4171 | 34 | 35 | 32/3 | `STOP_BUDGET` | 1642.1 |
| B0 | `m4_2_B0_local_greedy_20261118_192936` | `m4_2_B0_local_greedy_surface.npz` | 3368 | 15 | 15 | 14/1 | `STOP_UNCERTAIN` | 1062.2 |
| B1 | `m4_2_B1_mock_agent_20261118_190534` | `m4_2_B1_mock_agent_surface.npz` | 4348 | 27 | 29 | 24/5 | `STOP_EXECUTION_FAILURE` | 1216.8 |

点云文件键只有 `points`（float64，N×3）和 `map_version`（int64，1 元素），没有颜色、法向或每点来源字段；六个文件大小 9,041–11,371 B。证据：`runs/m4_2/*_surface.npz`；A0 的 `map_summary.n_surface=3443` 与点云点数一致（`runs/m4_2/m4_2_A0_thinking_off_20261118_175425/m4_2_loop.json`）。

B0 另有 6 个早期目录：`m4_2_B0_local_greedy_20261118_173417`、`..._174336`、`..._174402`、`..._174558`、`..._174755`、`..._175038`。其中 174402 的 session 为空（652 B/1 文件），174558/174755 各只有 1 个 step，175038 只有 3 个 step；**只有 192936 是完整 run**。审计与本文统计只用 192936。

### 1.2 每组体量与文件数

| 组 | episode 总字节 | 顶层 decisions | vlm step 目录/文件/字节 | gui_shots（含 gif） | live_attachments | session 字节 | agent_memory 字节 | 全局地图快照 |
|---|---:|---:|---|---:|---:|---:|---:|---|
| A0 | 12,449,116 | 12 | 15 / 151 / 3,851,885 | 13 / 3,660,164 | 60 / 4,711,853 | 9,932,615 | 2,064,891 | 无 |
| A1 | 17,381,558 | 19 | 22 / 221 / 5,776,004 | 19 / 4,311,743 | 88 / 6,902,645 | 15,819,227 | 3,668,592 | `map_v000018` |
| A2 | 25,234,698 | 29 | 31 / 311 / 8,094,963 | 29 / 6,919,323 | 124 / 9,661,631 | 24,220,884 | 4,309,208 | `map_v000020`、`map_v000021` |
| A3 | 31,716,850 | 35 | 36 / 361 / 9,299,933 | 36 / 10,564,457 | 144 / 11,139,929 | 29,244,550 | 6,861,600 | `map_v000025`、`map_v000030`、`map_v000034` |
| B0 | 5,737,412 | 15 | 0 | 16 / 5,521,372 | 0 | 12,341,680 | 3,332,532 | 无 |
| B1 | 10,671,958 | 29 | 0 | 30 / 10,116,384 | 0 | 24,264,665 | 5,738,884 | `map_v000027` |

vlm 文件数 = step 目录 × 10 + 根 `api_log.jsonl`；live_attachments = 决策尝试数 × 4；gui_shots = 执行步数 + 1 个 `motion_preview.gif`（A0/A3/B0/B1 有 gif，A1/A2 没有）。A0 的 gui_shots 名称是 `step_000.png`…`step_011.png`；A1 的名称有缺口（0,1,2,3,5,7…20），与执行步集合一致。

`runs/m4_2` 根目录还有 `gui_growth.log`（51,043 B）和 `m4_2_error.txt`（667 B）。后者的内容是早期一次会话路径校验失败：

```text
ValueError: session.root must be a relative path inside the project:
'D:\isaac\embodied_ai\runs\m4_2_session'
```

调用链是 `scripts/run_m4_2_live_scan.py:403` → `agent_harness/config.py:294`。该错误与 B0 早期空 session 同时存在，说明早期尝试至少有一次在 session 初始化阶段失败；不能把这条 traceback 当作 192936（最终 B0）的失败记录。

### 1.3 命名规则

| 产物 | 路径/命名 | 计数规则 | 备注 |
|---|---|---|---|
| episode | `runs/m4_2/<label>_<YYYYMMDD_HHMMSS>/` | 一组一目录 | 同 label 多次运行靠时间戳区分 |
| 顶层决策 | `decisions/decision_{NNNN}_step{NNN}.json` | 每个执行步一条 | `NNNN` 是步序号 + 1，`NNN` 是 loop step；带完整 decision + plan/execution 上下文 |
| session 根 | `runs/m4_2_session/scan_session/run_<episode_id>/<episode_id>/` | 一组一个 | `run_<episode_id>` 与 `<episode_id>` 同名 |
| session 快照 | `snapshots/snap_{NNN}_map{MMMM}.json` | 每个执行步一条；重试被拒的尝试无快照 | `NNN` = loop step，`MMMM` = 融合前 map_version |
| session 决策 | `decisions/<decision_id>.json` | 理论上每尝试一条 | 文件名就是策略给的 `decision_id`，因此会撞名覆盖 |
| session 执行 | `execution_results/exec_step{NNN}.json` | 每个执行步一条 | 内含 plan、reached pose、base/arm 误差与 `record.decision` 全量副本 |
| session 候选 | `candidates/candidates_s{NNNN}.json` | 每个执行步一条 | 每文件 72 个候选，另有 `pool.diagnostics` |
| session 指标 | `metrics/metrics_s{NNNN}.json` | 每个执行步一条 | `map_version` 是融合前版本 |
| world state | `world_states/world_s{NNNN}.json` | 每个执行步一条 | 目标/环境/机器人三层摘要，不含体素数组 |
| VLM step | `vlm/step_{NNN}/` | 每个决策尝试一条 | 0..attempts-1，含被拒尝试；B0/B1 无 |
| VLM 根日志 | `vlm/api_log.jsonl` | A0–A3 各 1 个 | 一行一次 API 调用，含 token 统计 |
| GUI 截图 | `gui_shots/step_{NNN}.png` | 每个执行步一条 | 1280×720 viewport capture；路径写入 `step_log[].gui_shot` |
| 附件 | `live_attachments/<kind>_map{MMMM}_snap_{NNN}_map{MMMM}.png` | 每个尝试 4 张 | 4 类：rgb / completeness_heatmap / pointcloud_views / candidate_distribution |
| 逐帧记忆 | `agent_memory/episodes/<eid>/observations/obs_{NNNNNN}/arrays.npz` + `meta.json` | 每个融合帧一条 | **不在 run/session 目录**；125 帧 |
| 全局地图 | `agent_memory/maps/map_v{NNNNNN}/` 下 `belief_voxels.npz` + `belief_snapshot.json` + `summary.json` | 每 5 个融合帧 + episode 结束 | 跨 episode 共享，`map_version` 会撞号 |

### 1.4 已排除的目录与脏数据

- B0 早期目录（173417/174336/174402/174558/174755/175038）：分别只有 0/0/0/1/1/3 个 step；174402 的 session 是空壳（652 B）。不得混入 B0 统计。
- `m4_2_gui_smoke_20261118_172322`、`m4_2_smoke_off_20261118_172003` 是 M4-2 冒烟 run，不属于六个实验组；其 session 目录存在但本文不统计。
- `runs/m4_2_1/` 下有采集器试跑产物（`frames/a2mix12_20261118_204018` 等）和 GT 可视化产物（`viz/A0..B1`），时间戳晚于六组正式 run；它们是 M4-2.1 的预研数据，不是六组历史数据，不能用来回答 E1–E4 的历史可复用性。

## 2. 关联键：episode / step / frame

### 2.1 五套 step 语义，不能混用

| 名称 | 值域/含义 | 出现位置 | 与 loop step 的关系 |
|---|---|---|---|
| loop step `s` | 决策尝试序号，0 基，含被拒绝的尝试 | `termination.decision_steps` 是它的上界；vlm/step_NNN、live_attachments 的 `snap_NNN` 用它 | 基准 |
| 执行步 | 真正进入 execution 的 loop step | `step_log[].step`、`gui_shots/step_NNN.png`、`snapshots/`、`exec_stepNNN.json`、`candidates_sNNNN.json`、`metrics_sNNNN.json` | `s` 的子集 |
| session `decision_step` | snapshot `metadata.decision_step`；等于执行步 `s` | `snapshots/snap_NNN_mapMMMM.json` | 等于 `s` |
| 记忆帧序号 | 融合帧计数，0 基、连续；不是 loop step | `agent_memory/.../obs_NNNNNN/meta.json` 的 `index`、`simulation_frame_id` | 与 `s` 无固定换算；用 `execution.detail.captured_frame` 关联 |
| execution 内部 `decision_step` | JSON 内的字段，存在偏一位/重复 | `execution_results/exec_stepNNN.json` 的 `execution.execution.decision_step` | **不可作为关联键** |

证据：A0 `exec_step000.json` 内部 `decision_step=1`；A0 的 `exec_step007.json` 与 `exec_step008.json` 内部都写 8。A0 的 `snap_000_map0001.json` 的 `metadata.decision_step=0`、`map_version=1`，而 `metrics_s0000.json` 的 `metrics.map_version=1`、`step_log[0].map_version=2`，说明 snapshot/metrics 是融合前、step_log 是融合后。

### 2.2 可用于对齐的字段

| 字段 | 所在文件 | 能对齐到什么 |
|---|---|---|
| `episode_id` | 所有 run/session/memory 文件 | 六组 run |
| `step`（loop step） | `step_log[].step`、顶层 decision 的 `context.decision_step`、`exec_stepNNN` 文件名、`snapshots` 文件名、`gui_shots` 文件名 | 执行步 `s` |
| `snapshot_id` | snapshot `metadata.snapshot_id`、decision `based_on.snapshot_id`、`run_meta.snapshot_id` | 决策 ↔ 快照 ↔ 该步 world state |
| `decision_id` | session decision 文件名、execution `decision_id`、`run_meta.decision_id`、顶层 decision `decision.decision_id` | 决策 ↔ 执行；但可能撞名 |
| `candidate_id` | decision `action.candidate_id`、execution `plan.goal.candidate_id`、候选文件 | 决策 ↔ 计划 ↔ 候选池 |
| `map_version` | snapshot `metadata.map_version`（前）、metrics `map_version`（前）、step_log `map_version`（后）、surface npz（最终） | 版本链；不能用 memory meta 的版本 |
| `simulation_frame_id` | memory `meta.json` | 与 execution `detail.captured_frame` 相等 |
| `captured_frame` | execution `detail.captured_frame` | 关联到 memory 帧 |
| `observation_id` | memory `obs_000001`…；顶层 decision `context.observation_id`；trace | 记忆层 ↔ 决策 |
| `frame_id` | 没有显式快照字段 | 需从 execution/memory 反推 |

### 2.3 三条样例关联链

A0 第 0 执行步：

```text
step_log[0].step=0
  → gui_shots/step_000.png
  → snapshots/snap_000_map0001.json   (map_version_before=1)
  → vlm/step_000/run_meta.json        (snapshot_id=snap_000_map0001)
  → decisions/vlm_step000.json        (内容已被 step7 覆盖；见 §7)
  → execution_results/exec_step000.json (detail.captured_frame=1)
  → agent_memory/.../obs_000002/meta.json (simulation_frame_id=1)
  → 融合后 map_version=2；step_log[0].map_version=2
```

A0 第 7 步（撞名样本）：

```text
vlm/step_007/decision.json 的 decision_id = vlm_step000
  → session decisions/vlm_step000.json 被写成第 7 步内容（based_on snap_007_map0008）
  → 第 0 步决策只剩 exec_step000.json.execution.record.decision 和
     decisions/decision_0001_step000.json 两份副本
  → 该步 execution_status=infeasible；map_version 8→8；无新增表面
```

B0 第 0 步（常量 id 样本）：

```text
scripts/run_m4_2_live_scan.py:300 把 decision_id 固定为 legacy_step
  → session decisions/legacy_step.json 每步覆盖，最终只剩最后一步
  → 每步决策只在 execution_results/exec_stepNNN.json.execution.record.decision
     和顶层 decisions/decision_NNNN_stepNNN.json 中
```

## 3. 字段可用性矩阵

图例：✅ 六组都有且可直接读；◐ 部分组/部分步/需要离线复算；❌ 缺失；— 不适用。

| 字段 | 可用性 | 实际存储位置/粒度 | 证据与备注 |
|---|---|---|---|
| RGB | ◐ | `agent_memory/.../observations/obs_*/arrays.npz:rgb`，uint8 240×320×3，125 帧 | run/session 目录没有 RGB；`sensor_state.current_rgb_ref=null`（139/139） |
| 米制 Depth | ◐ | 同 `arrays.npz:depth`，float32 240×320，米 | 同上；A0 obs_000002 有效像素 38,337/76,800（49.9%），inf 38,463 |
| 内参 | ✅ | snapshot `sensor_state.camera_intrinsics`；memory `meta.intrinsics`；VLM request 的模型输入 | fx=213.33332229543683，fy=213.33332965403437，cx=159.5，cy=119.5，320×240 |
| commanded 相机位姿 | ◐ | snapshot 字段恒 null；`exec_stepNNN.json` 的 `plan.goal.pose_world_optical` 只对执行步有 | 139/139 snapshot 的 `robot_state.commanded_camera_pose_world_optical=null`；被拒尝试无执行计划 |
| actual 相机位姿 | ✅ | snapshot `robot_state.camera.pose_world_optical`；memory `camera_pose`；execution `reached_camera_pose_world_optical` | actual 来自 FK，`pose_source=sim_actual_fk` |
| mapping 相机位姿 | ❌（独立字段） | 没有单独落盘；按设计 mapping=actual | `agent_harness/world/robot_state.py:169-174` 用 `observation.camera_pose` 作为参考；未见 mapping 字段 |
| GT 相机位姿 | ❌ | 六组 run/session/memory 都没有 | `agent_harness/world/snapshot.py:696-698` 明确禁止 GT 键进入快照；GT 只在离线评价/采集脚本中 |
| 关节角（6） | ✅ | snapshot `robot_state.arm.joint_positions_rad`；memory `meta.joint_positions_rad` | 6 维；速度字段 null |
| 底盘位姿 | ✅ | snapshot `robot_state.base_pose`；memory `robot_pose`（mobile_base→world）；execution `plan.base_pose_world` | 含 4×4、yaw、速度 null |
| 相机系单帧点云 | ❌ | 没有文件 | 可由 depth+K 离线复算，但六组 run 目录无缓存 |
| 世界系单帧点云 | ❌ | 没有文件 | 可由 depth+K+actual 位姿复算；目标掩码可用 |
| 最终融合点云 | ✅ | `runs/m4_2/*_surface.npz`，points+map_version | 只有点，无颜色/法向/来源 |
| 融合前/后地图数组 | ◐ | `agent_memory/maps/map_v*/belief_voxels.npz`：state/dirs/done/obs_count/first_step/last_step/first_obs/last_obs/free_seen | 只在每 5 帧 + 收尾；A0/B0 为 0；不是每步前后对 |
| 环境地图数组 | ❌ | 没有；session `environment_map/` 0 文件 | manifest `environment_npz=0`（六组）；`latest_env_version` 仍推进到 9/16/20/32/13/26 |
| VLM 请求 | ◐ | `vlm/step_NNN/request_log.json` | 有 model/thinking/max_tokens/temperature/tool_names/message_roles/digest；**没有完整 messages 文本** |
| VLM 响应 | ✅ | `response_raw.json`、`response_text.txt`、`decision_raw.json`、`decision.json`、`run_meta.json` | 含 usage、tool_calls、latency；`decision.json` 无 validation 键 |
| 候选与评分 | ✅ | `candidates/candidates_sNNNN.json`：72 候选 + `pool.diagnostics` | 每候选含 4×4 位姿、base 位姿、gain 分项、feasibility、source、standoff |
| Motion plan / trace | ◐ | execution：`plan`（q_goal、base_pose、路径长度、clearance）、`detail`（base_plan、base_path_waypoints、arm_ik、updates、误差） | 只有航点/汇总，无逐 tick 轨迹；`trajectory_len=0` |
| GT 评价 | ✅（离线） | `runs/m4_2_ablation/evaluation/eval.json` 的 `gt` 块 | 六组 recall/precision/F1/chamfer；无 GT 位姿、无逐步 GT |
| 逐帧元数据 | ✅ | memory `meta.json`（22 键） | 含 depth_range、valid、quality、pose_source、map_version（滞后） |
| 逐步决策/执行记录 | ✅ | session decisions/executions/metrics/world/snapshots | 见 §2；被拒尝试只有 vlm/，无 session 记录 |

### 3.1 逐帧 RGB/Depth/TargetMask 的实际内容

`agent_memory/episodes/<eid>/observations/obs_000001/arrays.npz` 的键固定为 `rgb`、`depth`、`target_mask`；`meta.json` 的键固定为 `artifacts, camera_pose, decision_step, depth_range_m, depth_valid_pixels, episode_id, index, intrinsics, invalid_reason, joint_positions_rad, map_version_after, map_version_before, observation_id, observation_quality, pose_source, robot_pose, semantic_status, simulation_frame_id, target_mask_source, target_valid_pixels, timestamp, valid`。

样例（A0）：

| 文件 | depth 有效像素 | target 像素 | depth 范围 (m) | valid | pose_source |
|---|---:|---:|---|---|---|
| `obs_000001`（bootstrap） | 45,214 | 14,907 | 0.3509–3.8181 | true | sim_actual_fk |
| `obs_000002` | 38,337 | 17,469 | 0.5351–2.7781 | true | sim_actual_fk |
| `obs_000010` | 34,373 | 16,059 | 0.2360–3.3132 | true | sim_actual_fk |

`camera_pose` 的 `from_frame=camera_optical`、`to_frame=world`，4×4 矩阵；`robot_pose` 的 `from_frame=mobile_base`、`to_frame=world`。`intrinsics` 与 snapshot 的 320×240 内参一致。语义来源是 `oracle_semantic`（不是真实分割网络），`semantic_status=available`。

写入顺序：`agent_harness/harness.py:150-164` 先分配 `obs_%06d` 并 `memory.save_observation`，然后 `:167-185` 才更新 belief/map_version；`agent_harness/memory.py:294-298` 写 `arrays.npz`，`:311` 写 `meta.json`。这解释了为什么 memory 的 `map_version_after` 与 `map_version_before` 相等且滞后于 session 的版本（见 §7.5），也说明逐帧数据是「融合前快照 + 该帧数组」，不是融合后地图。

### 3.2 全局地图快照的实际内容

`agent_memory/maps/map_vNNNNNN/` 每目录 3 个文件：`belief_voxels.npz`（体素数组）、`belief_snapshot.json`（导出元数据）、`summary.json`（版本/网格/计数）。`belief_voxels.npz` 的键与 dtype：

```text
state      (2700000,) uint8   0=UNKNOWN, 1=FREE, 2=SURFACE
dirs       (2700000,) uint32
done       (2700000,) uint8
obs_count  (2700000,) int32
first_step (2700000,) int32
last_step  (2700000,) int32
first_obs  (2700000,) int32
last_obs   (2700000,) int32
free_seen  (2700000,) uint8
```

`summary.json` 含 `episode_id`、`run_id`、`map_version`、`n_surface/n_done/n_free/n_estimates`、`grid`（bounds_lo `[-2,-1.5,-0.4]`、bounds_hi `[2,1.5,1.4]`、dims `[200,150,90]`、res 0.02）、`summary.est_coverage`、`snapshot_path`。例如 `map_v000018` 属 A1，`state` 计数 {0: 2,682,965; 1: 13,155; 2: 3,880}，与 A1 的 `n_surface=3880`、`n_free=13155` 对齐。

落盘频率：`agent_harness/harness.py:249-252` 每 `snapshot_every_n_observations` 帧调用一次，配置值 5（`configs/m3_agent.yaml:33`）；`:260-264` 在 episode 结束时再写一次。因此快照是「每 5 个融合帧 + 收尾」，不是每步。

### 3.3 为什么 commanded 位姿恒 null

`agent_harness/world/snapshot.py:574-590` 的 `SnapshotBuilder.build(...)` 没有 `commanded_pose` 参数（只有 `sensor_frame`）；`agent_harness/scan_loop_v2.py:543-554` 调用时也没有传 commanded；`agent_harness/world/snapshot.py:653` 的 sensor 段从 `world.robot_sensor` 取机器人状态；`agent_harness/world/robot_state.py:279-281` 在没有 `commanded_pose` 时写 `None`。所以 139 个 snapshot 全部 null，不是某一步偶发。执行计划里的 `plan.goal.pose_world_optical` 才是 commanded 的可信来源（每个执行步一份）。

### 3.4 环境地图为什么没有数组

`agent_harness/scan_loop_v2.py:995-999` 用 `getattr(self.world_model, "env_adapter", None)` 取适配器，但 `agent_harness/world/world_state.py:73` 把适配器存成 `self.env`（构造参数名是 `env_adapter`，属性名不是）。因此 `adapter` 恒为 None，`record_environment_npz` 从未被调用，`environment_map/` 始终 0 文件；`latest_env_version` 仍随每帧推进，形成「有版本号、无数组」的假象。这是代码级缺失，不是采集失败。

### 3.5 VLM 产物到底有什么

A0 每个 `vlm/step_NNN/` 有 10 个文件：`rgb.png`、`pointcloud_views.png`、`completeness_heatmap.png`、`candidate_distribution.png`、`request_log.json`、`response_raw.json`、`response_text.txt`、`decision.json`、`decision_raw.json`、`run_meta.json`。实际发送图只有 4 类，尺寸见 `run_meta.images`（rgb 768×553、pointcloud 768×266、completeness 768×334、candidate 768×637）；`live_attachments` 是同一套图的原始尺寸（1204×868 / 1736×756 / 2100×728 / 1316×1092）。

`request_log.json` 的键是 `endpoint,key_source,max_tokens,message_roles,messages_digest,model,round,schema_version,step,temperature,thinking,thinking_level,tool_names`；**没有 `messages` 字段**，所以 system/user 的完整文本、图像在消息中的位置、工具 schema 都不可复原，只剩 digest。`decision.json` 没有 `validation` 键；`run_meta.validator_ok` 在所有 A0 目录为 null（A1–A3 同样）。`response_raw.json` 保留完整 chat completion，含 `usage`（prompt/completion/reasoning/cached）与 `tool_calls`；`decision_raw.json` 是校验前的模型输出。

API 用量（`vlm/api_log.jsonl` 求和，与 `eval.json` 的 `api` 块一致）：

| 组 | 调用 | prompt tokens | completion tokens | reasoning tokens |
|---|---:|---:|---:|---:|
| A0 | 15 | 152,586 | 6,728 | 0 |
| A1 | 22 | 509,526 | 36,392 | 22,696 |
| A2 | 31 | 764,367 | 59,365 | 39,306 |
| A3 | 36 | 839,089 | 62,734 | 39,344 |
| B0/B1 | 0 | — | — | — |

### 3.6 候选与执行字段

候选文件顶层是 `candidates,count,episode_id,map_version,pool,run_id,source_kind,step,written_utc`；`pool` 是 `{candidate_list(72), diagnostics, map_version, observation_id, schema_version}`。每个候选含 `candidate_id`、`camera_pose_world_optical`、`base_pose_world`、`expected_information_gain{surface_voxels,free_unknown_voxels,total}`、`motion_cost`、`motion_feasibility{collision_status,feasible,reason}`、`metadata{free_gain_raw,free_gain_used_in_total,patch_distance_m,pool_family,provenance,provider}`、`standoff_m`、`target_patch_ids`；`path_length_m/predicted_observation_quality/predicted_visibility_m2` 全为 null。

诊断汇总（六组所有 step 的候选合计）：

| 组 | 候选总数 | feasible | unchecked | 每步 | feasible/step |
|---|---:|---:|---:|---:|---:|
| A0 | 864 | 402 | 288 | 72 | 33.5 |
| A1 | 1368 | 645 | 456 | 72 | 33.9 |
| A2 | 2088 | 996 | 696 | 72 | 34.3 |
| A3 | 2520 | 1121 | 840 | 72 | 32.0 |
| B0 | 1080 | 539 | 360 | 72 | 35.9 |
| B1 | 2088 | 1007 | 696 | 72 | 34.7 |

候选来源合计（`reliability_review / directive / under / frontier` 四类）：A0 496/96/176/96；A1 792/152/272/152；A2 1354/232/258/244；A3 1429/280/499/312；B0 630/120/210/120；B1 1391/232/233/232。

执行记录的关键字段：`plan.goal.pose_world_optical`、`plan.feasibility_detail.q_goal_rad`、`plan.base_pose_world`、`plan.path_length_m`、`plan.clearance_m`；`execution.reached_camera_pose_world_optical`、`execution.position_error_m`、`execution.detail.base_error_m/base_tilt_deg/base_yaw_error_deg/base_path_waypoints/base_plan`、`arm_ik{ok,position_error_m,rotation_error_deg}`、`arm_reached`、`captured_frame`、`updates`、`pose_diagnostics{fk_from_measured_joints_m,fk_position_error_m,reported_vs_fk_m}`、`honest_failures`。`trajectory_len` 为 0，说明没有连续轨迹，只有航点/汇总。

## 4. 明确缺失字段及后果

### 4.1 缺失清单

| # | 缺失字段/产物 | 证据 | 直接后果 | 影响实验 |
|---|---|---|---|---|
| M1 | 每步融合前/后地图数组对 | 六组 session 无任何 `.npz`；`agent_memory/maps` 只有每 5 帧 + 收尾的版本，且没有逐步 before/after 对 | 无法逐步复核「这一帧给地图增加了什么/是否误收 free」 | E3、E4 |
| M2 | 每步单帧相机系/世界系点云 | `runs/m4_2` 无 `.ply/.npy`；session 无 `.npz`；只有最终 surface npz 与逐帧 depth | E1 逐帧产出需离线复算；E3 无法直接比对单帧贡献 | E1、E3 |
| M3 | 环境下图/占据数组 | `environment_npz=0`（六组 manifest 的 `counts`）；`latest_env_version` 9/16/20/32/13/26 但无文件；`scan_loop_v2.py:995-999` 与 `world_state.py:73` 属性名不匹配 | 无法做避障/净空/环境遮挡的离线复核 | E3、E4 |
| M4 | 每步 commanded 位姿（快照内） | 139/139 snapshot 的 `commanded_camera_pose_world_optical=null`；只有 execution plan 有 | 不能直接比较「命令 vs 实际」；需从 execution 取，被拒尝试没有 | E2 的补充分析 |
| M5 | 独立 mapping 位姿 | snapshot 只有 actual；`robot_state.py:169-174` 用 observation.camera_pose 作参考；无 `mapping` 字段 | 无法验证「反投影用的是不是 actual」 | E1、E3 |
| M6 | GT 相机位姿、逐步 GT 评价 | `snapshot.py:696-698` 禁止 GT 键；run/session/memory 无 GT 文件 | 不能做「每步 GT 增益」；只能对最终云做离线 GT | E4、E2 的绝对精度 |
| M7 | 完整 VLM prompt / 工具 schema | `request_log.json` 只有 `messages_digest` 与 `message_roles`，无 `messages` | 无法复现模型输入，只能审计输出 | VLM 行为审计 |
| M8 | 被拒尝试的 validation 结论 | 被拒尝试只有 `vlm/step_NNN/decision.json`（无 `validation` 键），无 session decision；`run_meta.validator_ok=null` | 无法区分「模型输出非法」与「validator 拒绝」 | VLM 质量分析 |
| M9 | 逐步 `frame_id` 显式字段 | snapshot/session 无 `frame_id`；只有 execution `captured_frame` 与 memory `simulation_frame_id` | 不能只靠快照关联到帧；必须三表 join | 全实验 |
| M10 | 连续运动轨迹/时间戳 | execution 只有航点、`updates` 计数、`trajectory_len=0`；无逐 tick 位姿 | 不能做运动平滑/时序分析 | E2 扩展 |
| M11 | 最终点云颜色/法向/来源 | surface npz 只有 `points`、`map_version` | 不能做颜色/法向评价；GT 法向评价 `available=false` | E1、E3 |
| M12 | B0/B1 的 VLM 产物 | B0/B1 是 local_greedy/mock_agent，`vlm/` 不存在 | 正常；但不能把 B0/B1 当 VLM 对照的输入证据 | 对照实验边界 |
| M13 | A0/B0 的全局地图快照 | A0 版本 1–10、B0 版本 1–15 全部被旧 episode 占用；map 目录无 A0/B0 的 summary | 这两组无法做地图级融合审计 | E3 |

### 4.2 对任务书「已知缺失」的核实结论

- 「未落盘逐帧 depth」：**不准确**。逐帧 depth（float32 米制）、RGB、target_mask 在 `agent_memory/episodes/<eid>/observations/` 中完整存在，六组共 125 帧，且 `meta.json` 给出 depth 范围、有效像素、质量、位姿来源。缺的是「这些数组不在 run/session 目录、且没有逐步单帧点云」。
- 「未落盘逐步点云」：**准确**。六组 run/session 无单帧点云文件；只有最终融合点云。
- 「未落盘地图数组」：**部分准确**。没有逐步前后对；但 `agent_memory/maps` 有全局状态数组（state/dirs/done 等），只是稀疏、并因版本撞号在 A0/B0 为零。

### 4.3 数据完整性缺陷（不是字段缺失，是写入逻辑）

| # | 缺陷 | 证据 | 影响 |
|---|---|---|---|
| D1 | `decision_id` 直接当 session 文件名；模型可自带 id，策略用常量 | `agent_harness/vlm_live.py:1166` 用 `setdefault`，模型给了就保留；`scripts/run_m4_2_live_scan.py:300` 固定 `legacy_step` | A0 step0 被 step7 覆盖；A1 step0 被 step14 覆盖；A3 step0 被 step33 覆盖；B0 15 步只剩 1 个文件 |
| D2 | 共享 map 目录只按 `map_version` 命名，版本号按 episode 从 0 递增 | `agent_harness/memory.py:251` 固定 `root/maps`；`:333-338` 若 `summary.json` 已存在就只 `_record_map` 并返回 | A0/B0 地图数组 0；A1/A2/A3/B1 只剩未被占用的版本 |
| D3 | `session_link_report` 只检查文件存在 | `agent_harness/world/session.py:545-590` 只看 `(root/relative).is_file()` | 全部 `ok:true`，但 D1/D2 造成的覆盖/丢图不会被发现 |
| D4 | execution 内部 `decision_step` 偏一位/重复 | `exec_step000.json` 内部=1；A0 step7/8 都写 8 | 用内部字段 join 会把步错位 |
| D5 | memory 的 `map_version_after` 不更新 | `harness.py:150-164` 先建 record，`:167-185` 才推进版本；memory meta `before==after`（A0 obs_000010: 9/9） | memory 的版本字段不能当版本键；与 session 的 1..10 相差 1 |
| D6 | A3 termination 的 `map_version` 与 `map_version_final` 不一致 | `m4_2_loop.json`：termination `map_version=33`、`map_version_final=34`；最后 snapshot `snap_035_map0033` | 以 33 做终止评价会少算最后一帧融合 |
| D7 | 绝对路径写入产物 | `vlm/step_*/run_meta.json.raw_response_path` 是绝对路径；`runs/m4_2_1/viz/*/metrics.json.surface_npz` 也是绝对路径 | 换机器/搬目录后不可复现；属路径卫生问题 |
| D8 | manifest 计数与实际文件数不一致 | A0 `counts.decisions=11`，link `steps=12`；A1 18/19；A3 34/35 | 以 manifest 计数做审计会漏掉被覆盖的决策 |

## 5. 历史可做的实验 vs 必须补采

### 5.1 实验映射

| 实验 | 问题 | 需要的字段 | 历史可行性 | 结论 |
|---|---|---|---|---|
| E1 单帧 | 每帧反投影云相对 GT 的误差、深度噪声、目标掩码质量 | depth、K、actual pose、target_mask、GT 网格 | ✅ 125 帧都能从 memory 复算；GT 仅在离线评价时读 | 历史可做，但只能覆盖「已融合帧」，不是每个 loop step；被拒尝试没有帧 |
| E2 运动位姿 | commanded vs actual/reached 的平移/旋转误差，底盘误差，臂误差 | execution plan/reached、base/arm 误差、step_log | ✅ 完全可做；`runs/m4_2_1/e2` 已产出 139 行 | 历史已做；无需补采；缺 GT 位姿，但 E2 不依赖 GT |
| E3 融合 | 每帧对地图的增量、重复覆盖、free/unknown 误收、融合前后差异 | 每步单帧云、每步 map before/after、环境数组 | ◐ 最终云+GT 六组可做；逐步融合只有 A1/A2/A3/B1 的稀疏 map 快照，A0/B0 无 | 部分可做；要回答「每一步融合是否正确」必须补采 |
| E4 候选实际收益 | 被选候选的真实新增表面、预测 vs 实际；未选候选反事实 | 每步 selected candidate、new_surface、候选池、map before/after | ◐ 被选候选有 `step_log.new_surface_voxels` + execution；未选候选无结果 | 只能算 selected 的实际收益；反事实必须定向补采 |
| VLM 审计（附加） | 决策是否合规、rejected 原因、thinking 预算使用 | 完整 prompt、validation、api usage、decision/raw | ◐ 输出/usage/图片有；prompt 文本、被拒 validation 缺失 | 部分可做；严格复现输入需补采 |

### 5.2 历史已能支撑的结论

- E2：`scripts/analyze_m4_2_1_e2.py:57-62` 用 `plan.goal.pose_world_optical` 与 `execution.reached_camera_pose_world_optical` 对比；输出 `runs/m4_2_1/e2/pose_steps.csv`（37,307 B，139 条数据行 + 1 行表头）、`pose_summary.json`（8,757 B）。平移误差中位数/p90（m）：A0 0.0708/0.1035；A1 0.0630/0.1514；A2 0.0669/0.1159；A3 0.0603/0.1501；B0 0.0649/0.1711（max 2.169）；B1 0.0926/0.5290（max 2.558）。>5 cm 步数 7/14/15/23/10/18；新增表面与误差的 Spearman 为 -0.10/-0.13/-0.02/0.27/-0.41/-0.30。
- E1：125 帧的 depth 有效像素、target 像素、深度范围都可逐帧导出；最终云 GT 指标已有（见 §5.3）。但六组 run 的 `sensor_state.current_rgb_ref/current_depth_visualization_ref` 全 null，说明 session 并没有把「这一帧用的图」引用进快照。
- E3：最终 surface 与 GT 的指标六组都可复算；`agent_memory/maps` 的稀疏快照可用于「版本级」抽查（A1 v18、A2 v20/v21、A3 v25/v30/v34、B1 v27），但不能做每步前后差分。
- E4：`step_log[].new_surface_voxels` 是融合后的表面增量（A0 合计 2683；A1 3120；A2 3371；A3 3411；B0 2608；B1 3588），可和同 step 的 `candidate_id`、`expected_information_gain` 对齐，算 selected 候选的预测-实际偏差；未选候选没有执行结果，无法算反事实。

### 5.3 既有离线 GT 评价（六组）

`runs/m4_2_ablation/evaluation/eval.json`（27,435 B）是六行列表，每行含 `api`、`gt`、`map_summary`、`termination`、`new_surface_*`、`position_error_*` 等。GT 口径：`assets/aircraft_fuselage_s3_gt.obj`，lift 0.45 m，采样 8000 点，容差 0.01/0.02/0.04 m（`scripts/evaluate_m4_2_runs.py:28-30`）。

| 组 | recall@1/2/4 cm | precision@2 cm | F1@2 cm | 点数 | chamfer L1 (m) |
|---|---|---|---|---:|---:|---:|
| A0 | 34.0 / 78.6 / 94.4 | 74.9 | 76.7 | 3443 | 0.015353 |
| A1 | 35.2 / 82.7 / 96.8 | 72.6 | 77.3 | 3880 | 0.014907 |
| A2 | 40.0 / 86.9 / 95.8 | 74.8 | 80.4 | 4131 | 0.014183 |
| A3 | 37.9 / 82.9 / 94.3 | 73.3 | 77.8 | 4171 | 0.015054 |
| B0 | 44.2 / 92.2 / 98.5 | 96.2 | 94.2 | 3368 | 0.009759 |
| B1 | 47.3 / 96.7 / 99.9 | 91.0 | 93.8 | 4348 | 0.009991 |

`gt.normals.available=false`（reason：normals not provided）；`gt` 还含双向距离分位、密度、GT 面积/采样数；`map_summary` 含 `n_surface/n_done/n_frontier/n_free/est_coverage/n_frames`。A0 的 `est_coverage=0.394133`、`n_frames=10`；六组 `est_coverage` 依次 0.3941/0.5418/0.5025/0.5689/0.6283/0.6918。注意 `est_coverage` 的分母是已发现表面，不是 GT 可见率，不能与 GT recall 混用。

## 6. 最小定向采集设计（只设计，不实现）

### 6.1 设计原则

1. **逐 step 落盘，而不是 episode 结束补写**：每一步在 fusion 前/后各写一次，避免「只有最终态」。
2. **以 `(episode_id, loop_step, frame_id)` 为唯一键**：`decision_id` 只作为内容字段，不作为文件名；`map_version` 只作为状态字段，不作为跨 episode 的目录名。
3. **融合前地图必须来自 belief 的真实数组**：`state/dirs/done/free_seen/obs_count`，而不是 summary 计数。
4. **commanded/actual/mapping/GT 四类位姿分开写**：GT 只写离线目录，决策可见目录不得出现 GT 键（沿用 `snapshot.py:696-698` 的泄漏检查）。
5. **每个数组带 dtype/shape/版本戳**：`manifest.jsonl` 一行一步，记录所有 id、版本、文件 sha256、`new_surface`、执行状态。
6. **一次性补采即可覆盖 E1/E3/E4**：用历史决策回放（replay）在 Isaac 里重放选中的候选；对 E4 的反事实再按候选池采样 grid；不需要重新调用 DeepSeek。

### 6.2 每步必须记录的数组/字段

| 类别 | 字段/数组 | dtype / shape | 写入时机 | 支撑实验 |
|---|---|---|---|---|
| 标识 | `episode_id`, `loop_step`, `frame_id`, `observation_id`, `snapshot_id`, `decision_id`, `candidate_id` | str/int | 决策时 + 采集时 | 全部 |
| 传感器 | `rgb` | uint8 (240,320,3) | capture 后 | E1 |
| 传感器 | `depth` | float32 (240,320)，米 | capture 后 | E1/E3 |
| 传感器 | `target_mask` | bool (240,320) | capture 后 | E1/E3 |
| 传感器 | `intrinsics` | fx,fy,cx,cy,w,h | capture 后 | E1/E3 |
| 位姿 | `commanded_pose_world_optical` | 4×4 float64 | 执行前 | E2/E4 |
| 位姿 | `actual_pose_world_optical` | 4×4 float64 | capture 后 | E1/E2/E3 |
| 位姿 | `mapping_pose_world_optical` | 4×4 float64 | capture 后 | E1 |
| 位姿 | `ground_truth_pose_world_optical` | 4×4 float64 | 仅离线目录 | E1 绝对精度 |
| 机器人 | `joint_positions_rad` | float64 (6,) | capture 后 | E2 |
| 机器人 | `base_pose_world` | 4×4 float64 | capture 后 | E2 |
| 点云 | `cloud_camera_xyz` | float32 (240,320,3) 或稀疏 Nx3 | capture 后 | E1 |
| 点云 | `cloud_world_xyz` + `cloud_world_rgb` | float32 Nx3 + uint8 Nx3 | capture 后 | E1/E3 |
| 点云 | `cloud_target_world_xyz` | float32 Nx3 | capture 后 | E1/E3 |
| 地图 | `map_before`：state/dirs/done/free_seen/obs_count | uint8/uint32/bool 2.7M | fusion 前 | E3/E4 |
| 地图 | `map_after`：同上 | 同上 | fusion 后 | E3/E4 |
| 地图 | `map_meta`：bounds_lo/hi, dims, res, map_version_before/after, n_surface/n_free | JSON | 每次地图写 | E3/E4 |
| 环境 | `env_before/after`：occupancy/class/state | uint8/int8 与地图同网格 | 每步 | E3/E4 |
| 候选 | 完整候选池（72 条）：id、4×4 位姿、base 位姿、gain 分项、feasibility、source、standoff | JSON | 决策时 | E4 |
| 候选 | `selected_candidate_id`、`predicted_gain_total`、`actual_new_surface`、`actual_new_free` | JSON | fusion 后 | E4 |
| 执行 | `plan`（q_goal、base_pose、路径、clearance）、`reached_pose`、base/arm 误差、`captured_frame`、`updates`、`status`、`timestamps` | JSON | 执行后 | E2/E4 |
| VLM | 完整 messages（含图像 sha256、工具 schema）、response_raw、usage、tool_calls、validator 结论 | JSON | 调用后 | VLM 审计 |
| GT | GT 位姿、GT 可见性/覆盖率、GT 点云 | 仅离线目录 | 评价时 | E1/E4 |

### 6.3 建议目录与脚本接口

建议布局（只描述，不落地）：

```text
runs/m4_2_1/recollect/<group>_<timestamp>/
  manifest.jsonl                 # 一行一个 loop step
  step_000/
    arrays.npz                   # rgb/depth/target_mask
    poses.json                   # commanded/actual/mapping (+ offline gt)
    cloud_world.npz              # xyz + rgb, target 子集
    map_before.npz               # state/dirs/done/free_seen/obs_count + meta
    map_after.npz
    env_before.npz / env_after.npz
    candidates.json              # 72 条 + diagnostics
    decision.json                # 模型原始 decision + validation
    execution.json               # plan/reached/detail
    vlm/                         # 仅 VLM 组：messages/response/images
  offline_gt/
    gt_pose.json / gt_cloud.npz  # 只允许离线读
```

建议脚本接口（不要实现）：

```python
class StepRecorder(Protocol):
    def on_decision(self, ctx) -> None: ...      # step/frame/snapshot/pool/decision
    def on_plan(self, ctx) -> None: ...          # commanded pose / q_goal / base plan
    def on_capture(self, ctx) -> None: ...       # rgb/depth/mask/K/actual/mapping
    def on_fusion(self, ctx) -> None: ...        # map_before/map_after/new_surface
    def on_end(self, ctx) -> None: ...           # execution/status/metrics

# CLI 草案
# python scripts/collect_m4_2_1_replay.py \
#   --groups A0,A1,A2,A3,B0,B1 \
#   --source-runs runs/m4_2 --out runs/m4_2_1/recollect \
#   --mode replay --save-maps --save-env --save-clouds --save-vlm \
#   --candidate-limit 72 --offline-gt-dir runs/m4_2_1/offline_gt
```

现有 `scripts/collect_m4_2_1_frames.py` 已经覆盖了大部分单帧数组：`_map_arrays()` 导出 `state/dirs/done/lo/dims/res`（`:73-81`），CLI 有 `--label/--out/--source-session/--candidate-steps/--families/--map-res/--gui/--scene-usd/--memory-root`（`:86-95`），并在 `:129` 关闭 session/world_model/scan_state/decision。它的每帧产物包括 `depth.npy/rgb.npy/target_mask.npy/intrinsics.json/poses.json/meta.json/cloud_frame_world.npz/cloud_frame_target_world.npz`，以及 `frame_XXX_map_before/after.npz`、`frame_XXX_cloud_before/after.npz`。`runs/m4_2_1/frames/a2mix12_20261118_204018/frame_000/` 的 8 个文件与 `poses.json` 的 `planned/commanded_candidate/actual/mapping/ground_truth` 可作为接口样例；但该目录只有 4 帧，且不是六组历史 run，不能替代补采。

### 6.4 每步写入顺序（防错位）

```text
1) policy 产出 decision（服务器补唯一 decision_id）
2) 执行前写 commanded pose + plan（q_goal/base_pose/path）
3) 执行 + capture：写 rgb/depth/mask/K/actual/mapping/frame_id
4) 立刻从 depth+K+actual 复算 cloud_world（与融合器同一反投影函数）
5) fusion 前写 map_before；fusion 后写 map_after + new_surface/new_free
6) 写 candidates（完整池）+ selected id + predicted vs actual
7) 写 execution/metrics；manifest.jsonl 追加一行（含所有 id 与 sha256）
8) 离线阶段才写 offline_gt/*，并再次校验决策可见目录无 GT 键
```

### 6.5 采集验收不变量

- 每个执行步恰好一个 `step_XXX/`；每个被拒尝试也有一条 decision + validation 记录（可不带 arrays）。
- `mapping_pose == actual_pose`（容差 1e-9）；`commanded_pose == plan.goal.pose_world_optical`；`frame_id` 严格递增。
- `map_version_before == 上一步 map_version_after`；`sum(new_surface_per_step) == n_surface_final - n_surface_initial`。
- `map_after.state` 的 SURFACE 数量与 `cloud_world` 的体素化结果一致；`map_after` 的 `n_surface` 与最终 surface npz 点数一致（允许分辨率误差，需给出阈值）。
- `session_link_report` 升级为内容校验：每个 `decision_id` 唯一、每个 `snapshot_id` 唯一、每条 link 的 sha256 一致。
- 决策可见目录（snapshot/candidates/policy 输入）中不得出现 `ground_truth`/`gt_` 键；沿用 `agent_harness/world/snapshot.py:696-698` 的检查。

### 6.6 设计如何覆盖 E1–E4

- E1：`rgb/depth/K/actual/target_mask/cloud_camera/cloud_world` 一步不缺，可逐帧算 GT 距离、深度噪声、掩码误差。
- E2：`commanded/actual/reached` + `q_goal/joint_positions/base_pose/base_path_waypoints`，可复算位置/旋转/底盘/臂误差，不再依赖 plan 里的单个字段。
- E3：`map_before/map_after` 每步成对，环境数组每步成对，可直接做增量、重复覆盖、free 误收、版本推进检查。
- E4：`candidates.json` 保留 72 条预测，`selected_candidate + actual_new_surface` 给真实收益；反事实用 `--mode grid` 对候选池分层采样补采，不需要重调 API。

## 7. 数据一致性抽查

### 7.1 快照/指标/版本

- 139 个 snapshot 的文件名与 `metadata.snapshot_id`、`metadata.decision_step`、`metadata.map_version` 全部一致（0 mismatch）。检查口径：逐组读取 `snapshots/*.json` 的 `metadata` 与文件名比对。
- 139 个 `metrics_sNNNN.json` 的 `metrics.map_version` 与同 step snapshot 的 `metadata.map_version` 全部一致（0 mismatch）。
- `step_log[].map_version` 是融合后版本：A0 step0 的 snapshot 是 map1、step_log 是 map2；A0 step7 是 infeasible，snapshot map8、step_log map8。用 step_log 的版本做「融合前」比较会差 1。
- memory 的版本字段滞后：A0 `obs_000001` 的 `map_version_before/after` 都是 0，`obs_000010` 都是 9；而 session 同步 step 的 map 是 1..10。`agent_harness/harness.py:150-164` 先写 record、`:167-185` 才推进版本，导致 `map_version_after` 永远是旧值。

### 7.2 步数/文件数对照

| 组 | 执行步 | gui png | snapshot | execution | metrics | candidates | vlm 尝试 | live_attachments 组 | session decisions | 顶层 decisions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | 12 | 12 | 12 | 12 | 12 | 12 | 15 | 15×4 | 11 | 12 |
| A1 | 19 | 19 | 19 | 19 | 19 | 19 | 22 | 22×4 | 18 | 19 |
| A2 | 29 | 29 | 29 | 29 | 29 | 29 | 31 | 31×4 | 29 | 29 |
| A3 | 35 | 35 | 35 | 35 | 35 | 35 | 36 | 36×4 | 34 | 35 |
| B0 | 15 | 15 | 15 | 15 | 15 | 15 | 0 | 0 | 1 | 15 |
| B1 | 29 | 29 | 29 | 29 | 29 | 29 | 0 | 0 | 29 | 29 |

A1 的 gui 文件名是执行步子集（0,1,2,3,5,7…20），不是连续 0..18；A0 是 0..11 连续；B0 是 0,2..6,8..16。`gui_shots` 的路径只在 `step_log[].gui_shot` 里，未写入 session。

### 7.3 session link 报告：ok 但不可信

六组 `session_link_report.json` 都是：

```text
ok: true, missing: [], checked: 36/57/87/105/45/87, steps: 12/19/29/35/15/29
```

但 `agent_harness/world/session.py:545-590` 只做 `is_file()` 检查，不校验 `decision_id` 唯一性或内容哈希。于是：

- A0 的 12 条 link 指向 12 个 decision 引用，但 `decisions/` 只有 11 个文件（`vlm_step000.json` 被 step7 覆盖）。
- A1 19 条 link、18 个 decision 文件；A3 35 条 link、34 个文件。
- B0 15 条 link、1 个 `legacy_step.json`。
- manifest 的 `counts.decisions` 在 A0/A1/A3/B0 分别比 link 数少 1/1/1/14；A2 与 B1 相等。manifest 只是按实际文件数计数，不报错。

### 7.4 地图命名空间撞号（严重）

`agent_harness/memory.py:251` 把地图根固定为 `agent_memory/maps`；`:333-338` 若 `map_v{version}/summary.json` 已存在，就只更新 manifest 并返回，**不覆盖、不报错**。于是版本号按 episode 从 0 递增时，后跑的组会静默丢图。

| 组 | 期望的地图版本（每 5 帧 + 收尾） | 实际归该组的 map 目录 | 说明 |
|---|---|---|---|
| A0 | 5, 10 | 无 | v5/v10 分别属 `batch2_mock12_20261116_202952`、`batch2_mock12_20261116_203600` |
| A1 | 5, 10, 15, 18 | v18 | v5/v10/v15 被旧 episode 占用；v18 是最终 |
| A2 | 5, 10, 15, 20, 21 | v20, v21 | v5/v10/v15 被占用；v20/v21 是 A2 |
| A3 | 5, 10, 15, 20, 25, 30, 34 | v25, v30, v34 | v20 属 A2；v25/30/34 是 A3 |
| B0 | 5, 10, 15 | 无 | v5/v10/v15 分别属旧 episode；B0 的写入只更新了 manifest 时间戳 |
| B1 | 5, 10, 15, 20, 25, 27 | v27 | v20 属 A2、v25 属 A3；只有 v27 是 B1 |

证据：`agent_memory/maps/*/summary.json` 的 `episode_id` 字段；`agent_memory/manifest.json` 的 `maps` 只有 version/path/written_utc，没有 episode_id，所以单看 manifest 无法发现撞号。`map_v000015` 的 summary 仍写 `batch2_mock24_20261116_205236`（written_utc 2026-11-16T13:00:52Z），而 manifest 的同一版本 written_utc 已变成 2026-11-18T11:47:01Z，正是后跑的组撞号时只更新了 manifest、没有覆盖 summary。

### 7.5 记忆帧与执行帧的 join

六组 `agent_memory` 的融合帧数：A0 10、A1 18、A2 21、A3 34、B0 15、B1 27，合计 125。每个 observation 的 `meta.json` 都有 `simulation_frame_id`（0..N-1）与 `decision_step`（0..N-1，或 B0/B1 有跳号）。`execution.detail.captured_frame` 与 `simulation_frame_id` 的对照：

| 组 | 有 captured_frame 的执行步 | 与 memory 帧 join 的编号 | 缺失 |
|---|---|---:|---|
| A0 | 9 | 1..9 | 0 |
| A1 | 17 | 1..17 | 0 |
| A2 | 20 | 1..20 | 0 |
| A3 | 33 | 1..33 | 0 |
| B0 | 14 | 1..14 | 0 |
| B1 | 26 | 1..26 | 0 |

帧 0 是 bootstrap 帧：`agent_harness/adapters.py:73-76` 在 reset 内融合后立即 `on_observation`，记成 `obs_000001`；它没有对应的 execution（不是某步动作产生），所以上表从 1 开始。A3 有 35 个执行步、33 个 captured_frame（2 个步没有新帧）；B1 有 29 步、26 个（3 个步没有新帧）。六组 125 帧 `meta.valid` 全部为 true（125/125）。

时间戳不能用来排序关联：最后一条 memory observation 与最后 snapshot 的时间差在 A1 达 -70.851 s、A3 -32.515 s、B0 -71.168 s（memory 帧可能早于该步快照创建时间）。必须用 `captured_frame`/`simulation_frame_id`，不能用 timestamp。

### 7.6 逐项异常清单

| # | 异常 | 位置 | 严重度 |
|---|---|---|---|
| X1 | A0 step0 决策文件被 step7 覆盖 | `runs/m4_2/m4_2_A0.../` 的 session `decisions/vlm_step000.json`；step0 只在 `exec_step000.json` 与顶层 `decisions/decision_0001_step000.json` | 高 |
| X2 | A1 step0 被 step14 覆盖；A3 step0 被 step33 覆盖 | 同上；A1 `vlm_step000.json` 的 `based_on.snapshot_id=snap_014_map0012`；A3 为 `snap_033_map0031` | 高 |
| X3 | B0 全部决策写入同一个 `legacy_step.json` | `scripts/run_m4_2_live_scan.py:300`；最终内容 `based_on=snap_016_map0014` | 高 |
| X4 | A0/B0 地图数组为零 | `agent_memory/maps` 无 A0/B0 summary；`memory.py:335-338` 静默返回 | 高 |
| X5 | 环境数组从未写出 | `scan_loop_v2.py:995-999` 取 `env_adapter`，`world_state.py:73` 存的是 `env` | 高 |
| X6 | execution `decision_step` 偏一位/重复 | `exec_step000` 内部=1；A0 step7/8 都=8 | 中 |
| X7 | A3 终止版本 33 vs 最终 34 | `m4_2_loop.json` termination；最后 snapshot `snap_035_map0033` | 中 |
| X8 | memory `map_version_after` 滞后 | 125/125 帧 `before==after`；A0 obs_000010 为 9/9 | 中 |
| X9 | `session_link_report` 假阳性 | `session.py:545-590` 只查存在 | 中 |
| X10 | 绝对路径写入 | `run_meta.raw_response_path`；`runs/m4_2_1/viz/*/metrics.json.surface_npz` | 低 |
| X11 | 被拒尝试无 session 记录 | A0 12/13/14、A1 4/6/21、A2 27/29、A3 20 只有 vlm 目录 | 中 |
| X12 | `decision.json` 无 validation，`run_meta.validator_ok` 全 null | 所有 vlm step | 中 |

## 8. 结论与修复优先级

### 8.1 结论

1. **主链路完整，但不是逐步完整**：139 个 snapshot、139 个 metrics、139 个 execution 能对齐；125 个融合帧有 RGB/Depth/mask；最终点云六组齐全。缺的是「每步的传感器→点云→地图」「每步的 commanded/mapping/GT」「环境数组」「完整 VLM 输入」。
2. **E2 已闭环**；E1 可复用历史 125 帧；E3 只能对 A1/A2/A3/B1 做稀疏版本抽查，A0/B0 无法做地图级融合审计；E4 只能算被选中候选，不能回答反事实。M4-2.1 若要做「单帧/融合/候选收益」的严格因果结论，必须补采，不能只靠现有 run。
3. **当前最危险的不是字段少，而是静默错误**：`decision_id` 覆盖、map 版本撞号、link 报告只查存在、execution 内部 step 偏一位。它们会让审计者误以为「139 步全齐」，实际决策/地图已经缺块。
4. **无需重跑 DeepSeek**：补采用历史决策回放 + Isaac 采集即可；VLM 侧只需补记完整 messages 和 validation，避免重复付费。

### 8.2 修复优先级

| 优先级 | 修复 | 落点 | 验收 |
|---|---|---|---|
| P0 | `decision_id` 服务器端强制唯一，禁止模型覆盖 | `agent_harness/vlm_live.py:1166` 改为无条件 `body["decision_id"]=f"vlm_step{step:03d}"`；`scripts/run_m4_2_live_scan.py:300` 改成带 step 的 id | 同名文件 0；session decisions 数 = attempts |
| P0 | map 目录按 episode 隔离，或版本号全局单调 | `agent_harness/memory.py:251,333-338`；summary 里已有 `episode_id`，写入前校验 | 六组每组都有完整 cadence 地图；撞号显式报错 |
| P0 | 每步落盘传感器/位姿/点云/地图前后/环境 | `agent_harness/scan_loop_v2.py:1023-1045` fusion 前后加 recorder；`world/session.py` 增加 step 级数组 | 每步 1 个 step 目录；§6.5 不变量全过 |
| P0 | link report 做内容校验 | `agent_harness/world/session.py:545-590` 增加 decision_id 唯一性、sha256、快照号 | 覆盖/缺失必报错 |
| P1 | 修环境数组属性名 | `agent_harness/scan_loop_v2.py:995-999` 改用 `self.world_model.env`（或统一属性名） | `environment_npz` 每步 1 个 |
| P1 | 修 execution `decision_step` 与 A3 终止版本 | execution 写入处；`termination.map_version` 用 `map_version_final` | 内部 step 与文件名一致；终止版本 = 最终版本 |
| P1 | VLM 记录完整 messages + validation（含被拒） | `vlm_live.py` 的 request_log；被拒分支也写 validation | 可从 request_log 复现输入；被拒尝试有 validator 结论 |
| P2 | 路径卫生：产物内只写相对路径 | `run_meta.raw_response_path`、viz metrics | 搬目录后仍可读 |

### 8.3 补采字段清单（最小集）

- 每步：`rgb`、`depth`(m)、`target_mask`、`intrinsics`、`frame_id`、`loop_step`、`snapshot_id`、`observation_id`。
- 每步：`commanded/actual/mapping/ground_truth` 四类 4×4 位姿（GT 只离线）、`joint_positions_rad`、`base_pose_world`。
- 每步：`cloud_camera_xyz`、`cloud_world_xyz + rgb`、`cloud_target_world_xyz`。
- 每步：`map_before/map_after`（state/dirs/done/free_seen/obs_count + grid meta）、`env_before/after`（occupancy/class）。
- 每步：完整候选池（72 条）+ selected id + predicted/actual gain；`new_surface/new_free`；execution plan/reached/误差/`captured_frame`。
- VLM 组：完整 messages（含图像 sha256、工具 schema）、response_raw、usage、tool_calls、validator 结论（含被拒）。
- 离线：GT 位姿/GT 可见性/GT 点云，单独目录，禁止进入决策可见文件。

## 附录 A：审计方法与抽样

- 只读脚本：用 `D:\isaac\sim62\Scripts\python.exe` 读取 JSON/NPZ；枚举 `runs/m4_2`、`runs/m4_2_session/scan_session`、`agent_memory/episodes`、`agent_memory/maps`；统计文件数/字节数；比对 139 个 snapshot 的 `metadata` 与文件名；比对 139 个 metrics 的 `map_version`；解析 125 个 memory `meta.json`；解析 18 个 map `summary.json` 与 `belief_voxels.npz` 的键/dtype/计数；读取 `eval.json` 与 `runs/m4_2_1/e2/pose_summary.json`。
- 代码抽样：`agent_harness/memory.py`、`harness.py`、`adapters.py`、`scan_loop_v2.py`、`world/session.py`、`world/robot_state.py`、`world/snapshot.py`、`world/world_state.py`、`vlm_live.py`、`m2b/platform/isaac_sim.py`、`scripts/run_m4_2_live_scan.py`、`scripts/evaluate_m4_2_runs.py`、`scripts/collect_m4_2_1_frames.py`、`scripts/analyze_m4_2_1_e2.py`。
- 未运行 Isaac，未修改任何文件；本文所有结论均可用上述路径复核。

## 附录 B：关键数字速查

| 项 | 值 |
|---|---|
| 六组执行步 | 12 / 19 / 29 / 35 / 15 / 29（合计 139） |
| 决策尝试（vlm 目录） | 15 / 22 / 31 / 36 / 0 / 0（合计 104） |
| snapshot / execution / metrics | 各 139 |
| 融合帧（memory） | 125 |
| 全局地图快照目录 | 18（v1–v34 的不连续集合） |
| 最终点云 | 3443 / 3880 / 4131 / 4171 / 3368 / 4348 |
| 每步候选 | 72（六组合计 10,008） |
| GT recall@2cm | 78.6 / 82.7 / 86.9 / 82.9 / 92.2 / 96.7 |
| GT F1@2cm | 76.7 / 77.3 / 80.4 / 77.8 / 94.2 / 93.8 |
| E2 平移误差中位数 | 0.0708 / 0.0630 / 0.0669 / 0.0603 / 0.0649 / 0.0926 m |

## 附录 C：本文引用的关键文件索引

- `runs/m4_2/m4_2_A0_thinking_off_20261118_175425/m4_2_loop.json`
- `runs/m4_2/m4_2_A0_thinking_off_20261118_175425/decisions/decision_0001_step000.json`
- `runs/m4_2/m4_2_A0_thinking_off_20261118_175425/vlm/step_001/request_log.json`
- `runs/m4_2/m4_2_A0_thinking_off_20261118_175425/vlm/step_001/run_meta.json`
- `runs/m4_2_session/scan_session/run_m4_2_A0_thinking_off_20261118_175425/m4_2_A0_thinking_off_20261118_175425/snapshots/snap_000_map0001.json`
- `runs/m4_2_session/scan_session/run_m4_2_A0_thinking_off_20261118_175425/m4_2_A0_thinking_off_20261118_175425/execution_results/exec_step000.json`
- `runs/m4_2_session/scan_session/run_m4_2_A0_thinking_off_20261118_175425/m4_2_A0_thinking_off_20261118_175425/candidates/candidates_s0000.json`
- `agent_memory/episodes/m4_2_A0_thinking_off_20261118_175425/observations/obs_000002/{arrays.npz,meta.json}`
- `agent_memory/maps/map_v000018/{belief_voxels.npz,belief_snapshot.json,summary.json}`
- `agent_memory/manifest.json`
- `runs/m4_2_ablation/evaluation/eval.json`
- `runs/m4_2_1/e2/pose_steps.csv`、`runs/m4_2_1/e2/pose_summary.json`
- `runs/m4_2_1/frames/a2mix12_20261118_204018/frame_000/`（采集器试跑样例，不是六组历史数据）
