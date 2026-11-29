# M4-3.2 Batch 0.1 · 关键接口修复与回归 — 实施报告

日期：2026-11-20
范围：只修数据链（4 个 P0 + 2 个字段 + 版本/缓存一致性回归）。**不新增架构、不改冻结区、不改动作/终止枚举。**
依据：`docs/M4_3_2_INTERFACE_AUDIT.md`、`docs/M4_3_2_audit/{A,B,C,D}_*.md`

## 0. 结论先行

| 验收项 | 结果 |
|---|---|
| EXPAND 是否真实运行成功 | ✅ 真跑通。真实 `GlobalViewpointManager.expand` 签名 bind 通过；闭环测试中池从 1 条扩到 3 条，新候选进入第 2 轮快照，第 2 轮决策通过 Validator。回退到旧 `current=` 会立刻让测试失败（变异验证）。 |
| RobotState 是否真实进入 Prompt | ✅ 真实录制快照：`available=true, freshness=FRESH`，底盘 `[1.3866, 0.0055, 0.2400] m`、yaw `3.1282`、6 个关节角、末端与相机 4×4 全部是数值。 |
| Historical Gain 是否进入 Prompt | ✅ `recent_gains` 从「6 个键名」变成字典；`last_step_gain` 形如 `actual=8, predicted=40, prediction_error=-32`（闭环实测）。缺失时是 `"UNKNOWN"`，不是 0。 |
| 地图版本一致性 | ⚠️ 两类缺陷确认并记录（`map_version` 语义、质量闸关闭时脱钩），两处缓存键补齐。底层地图未改。 |
| 冻结区 | ✅ 62/62 文件哈希与 E0 基线逐一相同。 |
| 单测 | ✅ **1116 tests OK / 98.1 s**（基线 1057 → +59）。 |

## 1. 前置状态

- **无 git**（项目从未初始化版本控制）。「保存当前状态」用等效手段：改前把 5 个待改文件整份备份到
  `D:\isaac\_archive\embodied_ai_b01_backup_20261120\`，并以 `git diff --no-index` 留存改动 diff。
- 单测基线：Batch 0 的 **1057**（不是 CLAUDE.md 里过期的 1009）。
- 冻结区基线：`docs/M4_3_2_audit/E0_frozen_hashes.txt`（62 个 .py 的逐文件 sha256）。

## 2. 修改清单

| 文件 | 行数变化 | 内容 |
|---|---|---|
| `agent_harness/scan_loop_v2.py` | +111 / −13 | P0-1 EXPAND、P0-2 缺失证据计数、历史增益回填 |
| `agent_harness/vlm_live.py` | +317 / −37 | P0-3 机器人块、P0-4 历史增益、`_history` 键名、`_local_surface` 索引 |
| `agent_harness/world/snapshot.py` | +22 / −12 | 快照段缓存键补 `env_version` |
| `agent_harness/evidence/builder.py` | +72 / −16 | 证据缓存签名补 `boundary_fraction` / `sample_counts_by_patch` |
| `tests/test_m3_2_2_loop.py` | +6 / −3 | 仅测试夹具：`StubViewpointManager.expand` 形参对齐真实签名（见 §7.2） |
| 新增 4 个测试文件 | 2 060 行 | 见测试报告 |
| 新增 `_scratch/{verify_frozen_hashes,probe_b01_vlm_prompt,probe_b01_gain_prompt}.py` | — | 证据脚本，非产品代码 |

**未改**：`m2b/**`、`rgbd_recon/**`（冻结）、`decisions.py`（动作枚举与字段）、`stop_guard.py`（阈值）、`executor.py`、`viewpoint_manager.py`、IK/A*/底盘。

## 3. P0-1 EXPAND_CANDIDATES 参数不匹配

**修前**（`scan_loop_v2.py` 原 `:1679-1684`）调用 `expand()` 传 `requested_patch_ids` / `requested_frontier_ids` / `requested_view_directions` / `current=pool`，而真实签名是 `target_patch_ids` / `target_frontier_ids` / `view_directions` / `base`。4 个 kwargs 全部不匹配 → `TypeError` 被 `except Exception` 吞成 `None` → 回合以 `STOP_NO_FEASIBLE_VIEW` 终止（M4-3.1 A2-s1 第 8 步的实际死因）。

**修后**（`:1699` `_expand`）：
- 4 个 kwargs 全部对齐；另补 `target_region_ids`（Validator 允许、旧代码漏转发）。
- 返回 `tuple[pool | None, _ExpandError | None]`（`_ExpandError` 在 `:62`，保留异常类型名）。
- 失败：`self._log("[m3-2.2] expand failed: <Type>: <msg>")`，step notes 追加 `expand_error:<Type>`（`:1206`），终止 reason 变为
  `EXPAND_CANDIDATES failed: <Type>: <msg>`，并记入 `errors`。**不再静默**。
- 成功：`pool = expanded` 后照旧重建快照，新候选进入下一轮决策。
- 终止码未新增（避免动枚举）：仍是 `STOP_NO_FEASIBLE_VIEW`，但 reason 里能区分「扩展异常」与「扩展无新增」。

## 4. P0-2 证据缺失分支 NameError

`:808` 声明 `unseen_steps`，`:1025/:1026` 用未定义的 `unseen` → 该分支任何一次执行都会 NameError。修法：
- `:1040` 改用 `unseen_steps.append(step)`；达到 3 次用既有 `_TERMINAL_BLOCKED` 终止，reason 保持「evidence required by StopGuard stayed missing for 3 steps」。
- **连续语义**：guard 状态不是 `STOP_UNCERTAIN` 的那一步就 `unseen_steps.clear()`（`:982`），恢复即清零。

## 5. P0-3 机器人状态进入 Prompt

**修前**：`_context_text` 读 `snapshot["sensor_state"]`。该段只含相机内参/外参，所以 `base_position_m`、`joint_positions_rad`、`camera_pose_world_optical` 恒为 `null`；301 份 M4-2 run_meta 里 `get_robot_state` 只被调 1 次。

**修后**（`vlm_live.py:1356` + `:335` `_robot_prompt_block`）：
- 读 `snapshot["robot_state"]`（= `RobotSensorState.as_dict()`，由 `world/snapshot.py:708` 写入）。
- 输出结构：`{available, source, freshness: FRESH|STALE|UNKNOWN, state_version, fields{meta,base_pose,arm,camera,execution_status,last_execution,pose_uncertainty_m,consistency}, unavailable[], reason?}`。
- 诚实性：缺失字段**不进** `fields`（不填 0、不造 null 数组），并列进 `unavailable`；整段缺失 → `available=false` + `reason`；`robot_state.meta.version < metadata.state_version` → `STALE`；版本不可比 → `UNKNOWN` + 原因。

## 6. P0-4 历史增益进入 Prompt

**修前**：`list(history["exploration_progress"])` 对 dict 取 list 得到**键名列表**，模型看到 6 个字符串。

**修后**（跨文件契约）：
- 生产侧：`scan_loop_v2.py:1759 _record_actual_gain`，在真正执行并融合后回填 `_decision_history[-1]`：
  `actual_new_surface_voxels`、`actual_new_free_voxels`（int）、`predicted_surface_gain` / `predicted_total_gain`（float|None，按 `candidate_id` 从池里取）、`gain_available`（bool）。未执行/失败的步 `gain_available=false` 且数值为 `None`。
- 消费侧：`vlm_live.py` `recent_gains` = `exploration_progress` 字典原样；`last_step_gain` = 上述 5 键 + `prediction_error`。
- `prediction_error = actual_new_surface_voxels − predicted_surface_gain`，**只在两者都有值、且 `gain_available` 为真时**计算，否则 `"UNKNOWN"`。
- prompt notes 增加：`accumulated_points growth is raw measurement, NOT coverage growth`。

## 7. 两个低风险字段修复

1. `_history` 工具（`vlm_live.py:894`）：原来读 `observed_regions` / `unknown_regions`（实际键是 `observed` / `unknown`）→ region 计数恒空。现两套键都接受。
2. `_local_surface`：原来 `points[: len(idx)][:limit]` 只是「取前 N 个点」，idx 根本没生效 → 任何 patch 查询都返回同一批点。现按 `flat = ix*dny + iy*dz + iz` 解码 patch 体素索引取世界坐标（`_flat_centres`，`:255`）；index 不存在/为空/网格不可用都返回 `available=false` + 明确 reason，并带 `patch_filter_applied`。

## 8. 地图版本与缓存一致性

### 8.1 已修复（缓存层）
- `snapshot.py:805`：段缓存键 `(map_version, candidate_ids)` → `(map_version, env_version, candidate_ids)`。env 图层在 map_version 不动时仍可能变化（如被 belief 拒绝只写 env 的帧），旧键会命中陈旧快照。
- `evidence/builder.py:422`：缓存签名补 `boundary_fraction` 与 `sample_counts_by_patch`（两者都参与 completeness 指标）。**`map_version` 明确不进键**：它编号的是「被接受的观测数」，不是内容，进键会既假命中又假失效。

### 8.2 已确认、本批不修（需 Batch 2/5 决策）
1. **`map_version` 语义 ≠ 内容版本**：同一帧重复融合（内容哈希不变、`n_surface_new=0`）版本仍 +1（`belief.py:426-427`）；target_mask 全 False 的帧也会被 accept（`hit_voxels=0`）仍 +1（`belief.py:350-365`）。
2. **质量闸关闭时版本与内容脱钩**：`isaac_sim.py:646-686` 会把 belief 拒绝的帧写进 VoxelMap，但版本不涨 → 「内容变了、版本没变」。已写成检测测试固定该缺陷。
3. **map_store 重复版本静默复用旧数据**：`map_store.py:625-629` 抛 `FileExistsError`，`scan_loop_v2.py:548-554` 静默吞掉且不打日志。

## 9. 尚未解决 / 留给后续批次

1. `map_version` 到底表示「观测计数」还是「内容版本」必须先定（Batch 2 账本前置）；否则完成判定永远拿不到可信的版本证据。
2. 候选仍无 `target_region_ids`（审计 P0 #4，`scan_loop_v2.py` 生成候选时没传 `region_ids`）——本批未动，属 Batch 2/3。
3. 候选 `target_point_world` 仍可能为 null（快照 `_candidate_view` 未填）——本批未动。
4. `prediction_error` 的口径：predicted 是候选打分（IG 体素等价量），actual 是整数体素计数，同域但**未校准**；实测 predicted 40 vs actual 8（偏乐观 5×），不能当误差模型，只能用来看趋势。
5. `get_local_surface` 的 `region_id` 仍只回显（区域→体素索引未建），只修了 patch 路径。
6. 质量闸关闭路径的双写（VoxelMap 写、belief 拒）需要 Batch 5 的持久化纪律兜底。

## 10. 复现命令

```powershell
cd D:\isaac\embodied_ai
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests            # 1116 OK / 98.1 s
& D:\isaac\sim62\Scripts\python.exe _scratch\verify_frozen_hashes.py         # FROZEN ZONE OK
& D:\isaac\sim62\Scripts\python.exe _scratch\probe_b01_vlm_prompt.py         # 真实快照 → prompt robot 块
& D:\isaac\sim62\Scripts\python.exe _scratch\probe_b01_gain_prompt.py        # 闭环 → last_step_gain 数值
```
