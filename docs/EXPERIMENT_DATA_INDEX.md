# 实验数据索引（论文 / 复现用）

整理日期：2026-11-19。原则：**代码与实验证据分开存放**；`runs/` 只保留可复现结果，`agent_memory/` 保留在线记忆与地图，原始大资产在 `assets/`、`sources/`。

## 2026-11-25 清理补记

真实 API 测试数据及其关联会话/原始观测/地图原位保留；正式对照与负结果也保留。仅将 12 个已被后续运行替代、无报告/脚本/测试引用的非 API M5 试跑及其 12 个 session、1 个 mock 汇总目录移至 `D:\isaac\_archive\embodied_ai_20261125`（25 目录 / 651 文件 / 68.91 MiB）。其余中间文件处理、完整白名单、SHA256 核验与恢复说明见 [清理记录](CLEANUP_2026-11-25.md) 及归档中的 `MOVED_FILES.csv`。本页下方目录数量与体积是历史记录，不代表当前盘点。

## 1. 三层证据

| 层 | 位置 | 内容 | 是否可删 |
|---|---|---|---|
| L1 逐帧观测 | `agent_memory/episodes/<episode_id>/observations/` | RGB、depth、target mask、meta | 否 |
| L2 体素地图 | `agent_memory/maps/map_vNNNNNN/` | 9 数组 + belief 元数据 + summary | 否 |
| 运行产物 | `runs/<group>/<episode_id>/` | episode JSON、frames、决策、VLM 审计、评价 | 按索引 |

> `agent_memory/maps/` 的版本号跨 episode 复用，读之前先看 `summary.json` 的 `episode_id`，不要只看 `map_vNNNNNN`。

## 2. 里程碑 → 保留运行 → 报告

| 里程碑 | 保留运行（`runs/`） | 主要报告 / 图表 |
|---|---|---|
| M1-A 单帧 | `m1a_canonical_20261113_005652` | `M1A_TEST_REPORT.md` |
| M1-B0 单视角 | `m1b0_canonical_20261113_133440` | `M1B0_FINAL_REPORT.md` |
| M1-B1 14 视角 | `m1b1_canonical_20261113_145240` | `M1B1_FINAL_REPORT.md` |
| M2-A UR10e | `m2a_canonical_20261113_161629` | `M2A_FINAL_REPORT.md` |
| M2-A.2 S=3 | `m2a2_canonical_20261113_171300`、`m2a2_gui_20261113_173213` | `reports/M2A2_FINAL_REPORT.md` |
| M2-B 贪心 | `m2b_final_20261113_192001`、`m2b_fixed_20261113_192449` | `M2B_FINAL_REPORT.md` |
| M2-B.1 支撑架 | `m2b1_canonical_20261113_231016`、`m2b1_nosupport_20261113_231736` | `reports/M2B1_FINAL_REPORT.md` |
| M2-B.2 12/24 步 | `m2b2_div12_20261114_162823`、`m2b2_div24_20261114_163408`、`m2b2_audit` | `reports/M2B2_*.md`、`reports/NBV_SELECTION_AUDIT.md` |
| M2-B.3 平台层 | `m2b3_episodes/m2b3_ablation_A0..A3_*`、`m2b4_after_A0_24_*`、`m2b4_before_A0_*` | `docs/M2B3_*.md`、`docs/M2B4_*.md` |
| M2-B.4 终止/恢复 | `m2b3_episodes/m2b4_ab_A0..A3_*`、`m2b4_traces_*`、`m2b4_episodes/m2b4_demo_20261116_001803` | `docs/M2B4_TERMINATION_*`、`docs/M2B4_RECOVERY_REPORT.md` |
| M3-1 Agent Harness | `m3_agent` | `M3_1_*.md`、`M3_INTERFACE_AUDIT.md` |
| M3-2 证据层 | `m3_2_evidence` | `M3_2_QUALITY_METRICS.md`、`M3_2_DATA_CONTRACT.md` |
| M3-2 Batch2 | `m3_2_batch2` 中 `batch2_mock12*`、`batch2_legacy12*`、`batch2_mock24*`、`batch2_legacy24*`、`compare12_final` | `docs/M3_2_BATCH2_*.md` |
| M3-2 Batch2.1 | `m3_2_batch2_1_r2`、`m3_2_batch2_1_r3` | `docs/M3_2_BATCH2_1_*.md` |
| M3-2.2 世界模型 | `m3_2_2/scan_session/run_m3_2_2_mock12b_*`、`run_m3_2_2_mockagent12_*`、`run_m3_2_2_attach3b_*` | `docs/M3_2_2_*.md` |
| M4-1 VLM 探针 | `m4_1` | `docs/M4_1_PROBE_REPORT.md` |
| M4-2 在线闭环 | `m4_2/m4_2_A0..A3_*`、`m4_2_B0_local_greedy_20261118_192936`、`m4_2_B1_mock_agent_*`、`m4_2_ablation` | `docs/M4_2_LIVE_*.md`、`docs/M4_2_IMPLEMENTATION_REPORT.md` |
| M4-2.1 根因 | `m4_2_1/viz`、`m4_2_1/e4`、`m4_2_1/c3b_eval`、`m4_2/m4_2_1_C3_off36_*` | `docs/M4_2_1_*.md` |
| M4-2.2A 持久化 | `m4_2_2a/sessions` | `docs/M4_2_2A_*.md` |
| M4-2.2B 质量 | `m4_2_2b` | `docs/M4_2_2B_*.md` |
| M4-2.2C 多分辨率 | `m4_2_2c` | `docs/M4_2_2C_*.md` |
| M4-2.3 Global Plan | `m4_2_3` | `docs/M4_2_3_*.md` |
| M4-3.1 三基线 | `m4_3_1`、`m4_2/m431_GT_A0/A1/A2_*`、`m3_2_2/scan_session/run_m431_*` | `docs/M4_3_1_*.md` |

> **2026-11-20 变更**：M1-A 到 M2-B.4 的运行目录已整组归档到 `D:\isaac\_archive\embodied_ai_20261120\runs\`，按表中原相对路径取用即可（报告里的数字与结论不受影响）。唯一留在原位的是 `m1b1_canonical_20261113_145240`，因为 3 个 `demo_*.cmd` 与 2 个脚本硬引用它的 `fused/fused_pointcloud.ply`。
> 副作用：`scripts/audit_m2b2_{frames,gt,nbv}.py` 的默认 `run` 参数指向已归档的 `m2b1_canonical_*` / `m2b2_audit`，复现审计时要显式传归档路径。

## 3. 论文表格对应的最小数据

| 论文内容 | 最小数据 |
|---|---|
| 重建精度 / 覆盖率 | 对应 `runs/*_canonical_*` 的 `fused/`、`episode.json`、离线 `evaluation/` |
| 在线决策曲线 | `episode.json`、`frames/NNNN/record.json`、`decisions/` |
| 候选池与 NBV 行为 | `m3_2_batch2_1_r2/figures`、各 episode 的 `candidates/` |
| VLM 选择证据 | `runs/m4_2/<ep>/vlm/step_XXX/attempt_00/{response_text,global_intent,run_meta,request_log}.json` + 5 张图 |
| 完整性/持久化 | `runs/m4_2_2a/sessions`、`session_integrity_report.json` |
| 地图规模 | `agent_memory/maps/map_vNNNNNN/summary.json` + `belief_voxels.npz` |

## 4. 已归档的中间数据

调试、冒烟、重复截图、失败短跑、损坏注入演练在：

`D:\isaac\_archive\embodied_ai_20261119`

清单：`MOVED_FILES.csv`（相对路径 + 字节数）。恢复时按相对路径复制回项目根。**归档不等于删除**，需要旧图/旧 trace 仍可取回。

2026-11-20 第二轮（`docs/CLEANUP_2026-11-20.md`）移走调试日志、`.bak`、失败启动目录、构建缓存，并把 M1/M2 早期运行整组归档：

`D:\isaac\_archive\embodied_ai_20261120`（清单同上 `MOVED_FILES.csv`，139 项 / 4,931 文件 / 374 MB）。

`runs/` 现在只剩 19 个目录：M1-B1（演示依赖）、M3-1、M3-2 全系、M4-1、M4-2 全系、M4-2.3、M4-3.1。

## 5. 读数据时的三个坑

1. `est_coverage = n_done / n_surface`，不是 GT 覆盖率；GT 指标只在 `offline_eval/` 与离线脚本里。
2. `latest_cloud.npz` 是 target surface 体素中心，不是原始点云，也不是 env 地图。
3. `m2b3_episodes/` 里旧 M2-B3 与 M2-B4 目录混放，按目录名中的 `m2b3_`/`m2b4_` 前缀区分，不要按时间猜。
