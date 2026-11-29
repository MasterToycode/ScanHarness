# 论文与真实 API 实验资料入口

更新：2026-11-25。本目录保留真实 API 实验报告、正式对照/负结果、方法契约、指标与复现资料；开发过程的旧草案、冻结手续、重复审计、单测日志和网页 QA 截图已从本目录删除。

## 1. 先看最新真实 API 结果

最新 M5 报告在项目根，不在本目录。本次未移动它们。

| 资料 | 用途 |
|---|---|
| [M5_AGENT_REAL4_COMPLETE.md](../M5_AGENT_REAL4_COMPLETE.md) | agent_real4 真实 API 闭环、完成闸证据与离线 GT；单次 n=1，不能直接当作统计结论 |
| [M5_REAL_API_AIRCRAFT_RUN.md](../M5_REAL_API_AIRCRAFT_RUN.md) | 真实 API 飞机场景运行记录 |
| [M5_AUTONOMOUS_SCAN_EXPERIMENT_REPORT.md](../M5_AUTONOMOUS_SCAN_EXPERIMENT_REPORT.md) | 自主扫描实验汇总 |
| [M5_BASELINE_COMPARISON.md](../M5_BASELINE_COMPARISON.md) | 非 API 的正式基线对照；不能宣称 VLM 收益 |
| [M5_API_BUDGET.md](../M5_API_BUDGET.md) | API 预算与调用口径 |
| [M5_FIX_ROUND_REPORT.md](../M5_FIX_ROUND_REPORT.md) | 2026-11-27 判据修复轮：STOP 走 V2（fail-closed）、结构证据不再恒真、配置/代码溯源、评价器口径；real4 重标 exploratory |
| [M5_EXPERIMENT_READINESS.md](../M5_EXPERIMENT_READINESS.md) | 2026-11-27 实验就绪度核查：10 条判据 9 通过；修 `region_index` 可达性恒为 0、extent 抖动误触发扩容；给出边际增益曲线与 x0 段 3% 可达证据 |
| [M5_EXPERIMENT_PROTOCOL.md](M5_EXPERIMENT_PROTOCOL.md) | 跨臂对比实验协议（预注册）：2×2 模型×脚手架 + 免费 Coarse 分解条件、成本-覆盖曲线判定规则、威胁清单与复现命令 |
| [M5_ROUND1_CROSS_ARM_REPORT.md](../M5_ROUND1_CROSS_ARM_REPORT.md) | 第一轮跨臂结果：aircraft_s3/p0/gpt-6-astra，H 9 调用 R@2 0.980 vs D 28 调用 0.724；含成本两轴、表示口径与威胁 |
| [M5_ROUND2_CROSS_OBJECT_REPORT.md](../M5_ROUND2_CROSS_OBJECT_REPORT.md) | 第二轮跨物体全表：三物体 × 两臂 × 两模型；核心结论是 harness 收益随物体超帧程度变化（飞机 H+54 pp、chair D+2.7 pp、mug 打平），且 H 抹平模型差异（0.4 pp）而 D 不（25.5 pp） |
| [M5_DATA_INVENTORY.md](M5_DATA_INVENTORY.md) | 数据与产物清单：三层数据、数字的唯一来源、一条命令重建全部表/图、组会可用的现成材料 |
| [M5_GENERALISATION_FIX_REPORT.md](../M5_GENERALISATION_FIX_REPORT.md) | 2026-11-28 泛化修复轮：完成度≠发现量的测量根因、新发现量打分器、来源兑现率账本、模型契约回退；离线验证与未验证项 |
| [M5_GENERALISATION_AUDIT.md](M5_GENERALISATION_AUDIT.md) | 2026-11-28 泛化审计表：4 类探针找出的 4 条 P0 耦合（语义标签靠 /Aircraft 前缀、绝对 standoff、legacy 飞机池默认开、fuselage 48 格默认）、绝对常数的等效倍数表、S1–S6 改造顺序，以及「没有退化」的五条验收口径 |

这些报告记录的是各自日期/版本的结果；不要把旧 M4 里程碑的覆盖数字与 M5 的 GT recall 混成同一口径。

## 2. 真实 API 实验演进与失败分析

| 阶段 | 论文可用资料 |
|---|---|
| M4-1：读录制状态的 API 探针 | [探针报告](M4_1_PROBE_REPORT.md) |
| M4-2：在线闭环与思考预算 | [实验报告](M4_2_LIVE_EXPERIMENT_REPORT.md)、[失败分析](M4_2_FAILURE_ANALYSIS.md)、[架构](M4_2_LIVE_ARCHITECTURE.md) |
| M4-2.1：重建误差与候选质量 | [根因](M4_2_1_ROOT_CAUSE.md)、[实验](M4_2_1_EXPERIMENT_REPORT.md)、[VLM 决策分析](M4_2_1_E4_VLM_DECISION_REPORT.md)；E1/E2/E3 分析和数据审计也保留 |
| M4-2.3：全局意图 | [实验](M4_2_3_EXPERIMENT_REPORT.md)、[失败分析](M4_2_3_FAILURE_ANALYSIS.md)、[提示设计](M4_2_3B_PROMPT_DESIGN.md) |
| M4-3.1：三基线/记忆消融 | [实验报告](M4_3_1_EXPERIMENT_REPORT.md) |

## 3. 方法、对照与可信度

- 世界模型/快照/决策：保留 M3-2.2 世界模型与 VLM 契约、M4-2.3 快照/意图设计、M4-3.2 Batch1 契约、Schemas 与正反例。**设计文档不等于所有能力都已在线实现**。
- 观测质量/多分辨率：保留 [最终报告](M4_2_2BC_FINAL_REPORT.md)、B/C 的设计、实验与性能报告。负结果和自适应覆盖代价不删，不能把离线结果当策略级在线提升。
- 实验可追溯性：保留持久化/完整性报告、运动故障分析、R2.1/R5.2/Stage C/D1 正式回归、对照与 CSV 指标。它们用于区分策略问题与执行问题，不因未调用 API 就删除。
- 几何/NBV 基础：保留 M2/M3 正式实验、最终报告和方法设计；原根目录的 13 份 M1/M2/M3 报告已统一放入 `reports/`，见[迁移对照表](../reports/ROOT_FILE_INDEX.md)。
- [代码地图](HARNESS_CODE_MAP.md)、[实现图谱](harness_atlas/index.html)、[教学页](harness_teaching/index.html) 保留，页面内嵌图像和真实 API 样例也保留。图谱是历史版本说明，不自动代表最新 M5 实现。

## 4. 数据与复现

全项目资料管理：[保留边界与新实验规则](PROJECT_DATA_GUIDE.md)、[本轮完整整理核验](PROJECT_ORGANIZATION_2026-11-25.md)。运行数据可直接查[目录清单](../runs/RUN_CATALOG.csv)和[API 工件路径索引](../runs/API_ARTIFACT_INDEX.csv)，不需要逐个翻文件夹。

- [实验数据索引](EXPERIMENT_DATA_INDEX.md)：早期里程碑与运行目录映射，带历史归档位置。
- [运行数据说明](../runs/README.md)：真实请求/响应、会话、原始观测与地图的保留原则。
- [项目说明](../CLAUDE.md)：环境、命令、坐标系、GT 隔离、已知限制。
- [当前开发状态](../DEVELOPMENT_STATUS.md)：配合其日期阅读。

本轮先清理 `docs/`，随后整理根目录；根目录 44 → 25 文件（13 份有用报告归入 `reports/`，6 个冗余文件删除原位）。[根目录清单与备份说明](../reports/ROOT_FILE_INDEX.md)。未删除 `runs/`、`agent_memory/` 或任何代码。

## 5. 被移除的中间文档

本次 **437 → 202 文件**，删除 235 个中间文件（约 13.55 MiB）。其余 201 个保留文件逐项 SHA256 与清理前一致，仅本入口重新整理；入口链接和三份主要 HTML 的本地资源链接检查通过。只改文档，没有重新调用 API 或运行仿真。

清理前完整备份（437 文件）位于 `D:\isaac\_archive\embodied_ai_docs_20261125\docs`，逐文件 SHA256 已校验。删除明细见备份根的 `DELETED_FILES.csv`，核验见 `VERIFICATION.json`。

- 旧报告里提到的过程审计、冻结清单、QA 截图等原路径现从该备份读取；保留的历史报告不批量改写，避免篡改其原始语境。
- 旧 Batch1 冻结包的完整清单/哈希验证需要在备份副本中执行；当前精简目录不再声称满足历史 47 文件冻结闭包。
- 先前实验数据清理记录 [CLEANUP_2026-11-25.md](CLEANUP_2026-11-25.md) 保留；更早清理记录在此次完整备份中。
| [M5_PROGRESS_REPORT_20261129.md](../M5_PROGRESS_REPORT_20261129.md) | 2026-11-29 开发停止后的全量进度报告：代码规模、12 格主表、chair 回归链、12 项修复、10 项敞开问题、未来工作 |
