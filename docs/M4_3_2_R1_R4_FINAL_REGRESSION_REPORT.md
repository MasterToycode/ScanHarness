# M4-3.2 Batch 2A · R1–R4 最终闭环回归报告

日期：2026-11-21
场景：`_scratch/m3_agent_b2a.yaml`（versioning 全开，姿态监测/池过滤/gate 全开），`--policy mock_vlm`，headless
主运行：`runs/m3_2_2/b2a_r1_r4_regression12_20261121_173010`

## 一页结论

| 维度 | 结果 | 证据 |
|---|---|---|
| 安全功能（R1–R4） | **通过** | 25° 漂移被检出并丢弃采集帧；恢复性 gate 拦截 25° 基座；R4 清空翻倒基座候选；0 次危险运动 |
| 地图污染 | **无** | 丢弃帧后 `state/dirs/done` 变化均为 0；`map_version` 停在 2、`n_frames=2` |
| 版本链 | **正确** | 七版本与快照 metadata 逐值一致；内容变才涨版本 |
| Session 追溯 | **部分失败** | 安全停止步未写入 session（`session_paths={}`）；开启 StepRecorder 时完整性 `INCOMPLETE`（decision_ref） |
| 12 步运行 | **未达成（FAIL）** | 第 1 步后即安全停止（`STOP_UNCERTAIN`）；底座物理失稳未修 |
| 原系统兼容 | **通过** | 1233 单测全过；47 FROZEN/74 归档/62 冻结区零变化；`m2b/**`、`rgbd_recon/**` 零改动 |
| 终止语义 | **正确** | 安全停止 = `STOP_UNCERTAIN`，`allowed=false`，未冒充 COMPLETE/BUDGET |

**总判定：Safety Acceptance 通过（除 Session 完整性一项）；Operational Acceptance 未通过。** 不得把本批写成“12 步安全闭环完成”。

## 1. 本轮做了什么

1. **Phase 0–1**：核对 R1–R4 实现与测试；补 R3 专项闭环测试（2 例），用“临时禁用 gate”的变异验证测试真能变红，再恢复（文件哈希逐字节还原）。
2. **Phase 2**：按用户给定命令跑真实 Isaac 12 步（预算 12，安全全开，motion trace）。实际在第 1 步后安全停止，属允许的提前停止。
3. **Phase 2b（补充）**：同配置跑一次 `--record-steps --integrity --save-map`，得到逐步地图对、点云与完整性报告；另跑 1 步干净 run 做性能基线。
4. **Phase 3–5**：审查六条数据链、生成 8 张图/点云/GT 离线评价、测开销与哈希。

## 2. 主运行结果

| 项 | 值 |
|---|---|
| 预算 / 实际决策步 | 12 / **1**（`steps_run=2`，含安全停止步） |
| 终止 | `STOP_UNCERTAIN`，`safety_gate:base_attitude_drift`，`tilt_delta=24.730936°` |
| 墙钟 | 103.62 s |
| 有效采集 | 2（bootstrap + step0） |
| 地图 | `map_version=2`，`n_surface=1300`，`n_free=3301`，`n_frames=2`，`est_coverage=22.15%`（估计口径） |
| 快照 | `snap_s0000_map0001_c0000_p0001_r0001`、`snap_s0001_map0002_c0001_p0002_r0002`（唯一、ordinal 1/2） |
| 轨迹 | 4,553 tick，99.61 s，45.7 Hz，max tilt 25.0161°，>12° 共 27 tick |

逐步：

| step | action | 状态 | position error | 结果 |
|---|---|---|---|---|
| 0 | SELECT_VIEW | `executed_ok` | 0.0630 m | 融合成功，新增 540 surface / 1,548 free 体素 |
| 1 | REVISIT_REGION | `safety_stopped` | 0.2251 m | R2 检出 24.73° 漂移，丢弃采集帧，不计失败，终止 |

## 3. 六条链结论（详见数据完整性报告）

- **运动安全链**：**通过（有已知盲区）**。tick 级轨迹完整；25° 漂移被检出；但 R2 端点法漏掉臂窗口内 11.71° 瞬时峰值（距 12° 门 0.29°），见 §3.5。
- **观测质量链**：通过。丢弃帧未进入 fusion（`map_after == map_before`，差异 0）。
- **地图版本链**：通过。`map_content` 只在内容变化 +1；环境内容独立；证据/池版本语义符合契约。
- **Snapshot/Candidate 链**：通过（EXPAND 未触发，未验证）。快照唯一；候选追溯闭包 `CLOSED`。
- **Session 持久化**：**部分失败**。安全停止步无 session 记录；StepRecorder 报告 `INCOMPLETE`（1 个 decision_ref）。
- **Completion/终止语义**：通过。安全停止不是完成、不耗普通失败预算。

## 3.5 轨迹新发现：R2 端点法的盲区（已发现，未修）

对主运行 4,553 个 tick 做 >3° 分段（`_scratch/b2a_final/tilt_excursions.py`），共 6 段：

| 区间 (s) | 持续 | 峰值 tilt | 位置 |
|---|---|---|---|
| 0.640–0.921 | 0.28 s | 4.74° | 起步 |
| 48.484–48.843 | 0.36 s | 7.03° | 臂运动窗口内 |
| **48.968–49.531** | 0.56 s | **11.71°** | **臂运动窗口内，距 12° 门仅 0.29°** |
| 49.734–49.765 | 0.03 s | 3.13° | 臂运动末端 |
| 98.656–98.859 | 0.20 s | 5.16° | 第二次臂运动前 |
| 98.984–99.609 | 0.63 s | 25.02° | 最终失稳 |

含义：R2 的姿态漂移只比较机械臂动作窗口的**前后端点**（step0 记到 0.283°→1.315°，判安全），
因此 48.97–49.53 s 的 11.71° 瞬时峰值被漏掉。本次峰值未越 12°，但余量只有 **0.29°**；
若某次瞬时峰值越 12° 后回落到端点附近，当前实现既不会 abort、也不会打 `base_attitude_drift` 标记。
旧 3 步 run 的轨迹同样有 126 个 >3° 样本（首个 spike 在 sample 33，约 4.2°），说明这不是偶发。

结论：R1（逐 tick 记录）能看到这类瞬态，R2（端点法）看不到。建议下一轮把 R2 的判定输入改为
“臂窗口内逐 tick 最大 tilt + 端点变化”（可直接复用 R1 recorder 的采样），而不是只比 before/after。
本轮按“不新增算法”的边界**只记录、不实现**。

## 4. 交付物索引

- 安全验收：`docs/M4_3_2_R1_R4_SAFETY_ACCEPTANCE.md`
- 运行验收：`docs/M4_3_2_R1_R4_OPERATIONAL_ACCEPTANCE.md`
- 性能：`docs/M4_3_2_R1_R4_PERFORMANCE_REPORT.md`
- 数据完整性：`docs/M4_3_2_R1_R4_DATA_INTEGRITY_REPORT.md`
- 图表：`runs/m3_2_2/b2a_r1_r4_regression12_20261121_173010/figures/fig1..fig9`（fig9 = 臂窗口内峰值 vs 端点，见 §3.5）
- 点云：`runs/m3_2_2/b2a_r1_r4_integrity3_20261121_173229/surface_r1_r4.ply`
- GT：`runs/m3_2_2/b2a_r1_r4_regression12_20261121_173010/gt_compare.json`
- 分析原始数据：`_scratch/b2a_final/{analysis.json,artifact_validation.json,bench_overheads.json}`

## 5. 未验证 / 未做

- 12 步持续运行：未达成，被既有底盘物理失稳阻断。
- EXPAND 新池版本：本轮未触发 EXPAND。
- 真实 VLM API：未调用（本批用 MockVLM）。
- R5（底盘/运动链根因修复）：未执行。
- 3°/5° 阈值的统计标定：仍为工程初值。
- R2 窗口内瞬态检测：**未修**（本轮只记录 11.71° 峰值与端点法盲区，改判定输入属于算法变更）。

## 5.1 本轮明确不声称

- 不声称 12 步安全闭环完成。
- 不声称 R2 能拦住“臂窗口内越 12° 后回落”的情形。
- 不声称安全停止步已进入默认 Session。

## 6. 下一步建议

1. **先修 Session 完整性**（安全停止步落盘）：小改动、可直接让 `INCOMPLETE → COMPLETE`，但属生产代码变更，需批准。
2. **批准 R5 诊断/修复**（底盘在臂末端 0.25 s 内被甩到 25° 的力学根因）；在此之前 12 步 Operational 不可能通过。
3. 12 步重跑放到 R5 之后；届时再判 Operational Acceptance。
4. 若要验收 Session 完整性，建议默认配置也记录安全停止步的 `world_state/snapshot/decision/metrics`（即使不执行 motion）。

## 复现

```powershell
$env:OMNI_KIT_ACCEPT_EULA='YES'
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py `
  --policy mock_vlm --max-steps 12 --label b2a_r1_r4_regression12 `
  --config _scratch\m3_agent_b2a.yaml `
  --motion-trace-dir runs\m3_2_2\b2a_r1_r4_regression12_motion
# 补充：逐步地图对 + 完整性 + 点云
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py `
  --policy mock_vlm --max-steps 3 --label b2a_r1_r4_integrity3 `
  --config _scratch\m3_agent_b2a.yaml --record-steps --integrity `
  --save-map runs\m3_2_2\b2a_r1_r4_integrity3_surface.npz `
  --motion-trace-dir runs\m3_2_2\b2a_r1_r4_integrity3_motion
```
