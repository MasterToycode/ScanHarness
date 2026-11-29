# 项目资料保留与后续实验规则

更新：2026-11-25。目标：实验能找到、证据能复现；不改核心代码，不为目录整齐搬动已被引用的数据。

## 1. 日常只用这些入口

| 要找的东西 | 入口 |
|---|---|
| 最新结果、论文可用报告 | [论文资料索引](PROJECT_INDEX.md) |
| 运行目录、体积与请求/响应文件数 | [运行目录清单](../runs/RUN_CATALOG.csv) |
| 带 API 请求或响应工件的路径 | [API 工件索引](../runs/API_ARTIFACT_INDEX.csv) |
| M1/M2/M3 的保留报告 | [报告迁移索引](../reports/ROOT_FILE_INDEX.md) |
| 旧实验与归档恢复 | [实验数据索引](EXPERIMENT_DATA_INDEX.md)、[运行目录说明](../runs/README.md) |

CSV 是盘点时的快照，不是自动更新服务。请求/响应**文件数不等于付费调用数**，也不等于有效决策数；工具调用、重试、错误响应和保存方式会改变计数。API 工件索引只做定位，不自动判定每个文件真实或合成，也不列出全部间接依赖。没有此类文件不代表没有真实调用或论文价值。

## 2. 五类内容必须保留

1. **真实 API 全链路**：请求、发送图、响应、reasoning、工具结果、失败和重试、token/费用/时延、日志，以及关联 session、候选、执行、原始帧和地图；成功与失败都保留。
2. **论文实验**：正式 baseline、消融、负结果、故障诊断、质量/性能与完整性实验。Mock/无 API 并不等于无用，不能删掉对照组只留好结果。
3. **核心与来源**：源码、测试、入口脚本、配置、资产、原始 STL、探针、坐标/契约和数据 provenance；不为清理改默认运行路径。
4. **原始观测与状态**：[agent_memory](../agent_memory/)、各 run 的 sensor/depth/mask/pose、地图 checkpoint/delta、完整性和关联记录。不能因为点云相近就认定逐帧数据重复。
5. **论文与展示材料**：可追溯报告、指标表、图及其生成脚本、引用/研究资料、正式展示页面和素材；排版 QA 截图与科学证据图分开判断。

不能仅凭文件名含 `mock`、`smoke`、`test`、`failed`、`latest`，或者文件较大，就判定可删。失败的付费请求也是实验数据。

## 3. 以后新实验的最小约定

**已有入口和产物路径照旧，禁止为套目录规范批量移动历史 run。** 新增实验入口时优先采用：

```text
runs/<阶段>/experiments/<目的>_<policy>_s<seed>_<timestamp>/
  <现有运行器生成的原始工件，保持原结构>
  EXPERIMENT_NOTE.md     # 人工/agent 补记，不覆盖运行器的 metadata
```

每个准备写进论文的新实验，结束后补一个简短说明；下列字段未知就填 `unknown`，不可猜测：

```yaml
purpose: 研究问题/对照关系
kind: real_api | baseline | ablation | diagnostic | smoke
command: 完整复现命令（不得含密钥）
code_version: 可定位的版本/源码哈希或 unknown
config_and_seed: 配置路径与 seed
api: provider/model/参数/实际token/失败重试/费用口径或 not_used
related_paths: session/agent_memory/原始帧/地图/评价/图表/报告
status: completed | interrupted | failed
limitations: 观测预算/有效采集数/GT口径/未满足条件
retention: protected_evidence | disposable_after_review
```

`disposable_after_review` 只是待复核标签，不是自动删除许可。真实 API 一律标 `protected_evidence`；不要把失败运行改名成完成。

新临时施工按 `_scratch/YYYYMMDD-topic/` 集中存放，并写明用途与可删条件；真实实验 stdout 从开始就进入对应 run，不再落在临时目录。新论文分析/画图脚本属于可复现材料，不按补丁处理。网页后续只更新一套 `qa/` 截图，输入资产与 QA 截图分开。此约定只约束新文件，现有受引用日志和方法脚本不搬动。

## 4. 仅允许清理的边界

- 可再生缓存（例如 Python 字节码），确认不含原始观测的单测合成输出。
- 已应用的一次性 patch/update 脚本、旧编译日志、重复排版 QA 图；须先核实无引用、无独有实验结论。
- 无法确认价值的内容留原位，不因为“看起来乱”直接删除；有证据可归档的，逐文件校验后移到项目外并留恢复清单。
- 不清理 API 失败、正式对照、负结果、原始帧/地图；不做近似去重，不把不同版本实验合并。
- 清理前后比较完整清单和 SHA256；报告最终只认实际完成的核验，不能把“没找到引用”等同于“绝对无用”。

## 5. 本次整理的范围

前几轮已处理冗余文档、根目录和 12 个被替代的非 API pilot；本轮以完整工程盘点和剩余中间产物复核为主，精确变更与校验见[全项目整理记录](PROJECT_ORGANIZATION_2026-11-25.md)。不新跑 API、不启动 Isaac、不改代码或配置，也不移动正式实验路径。历史图片缺失和旧归档路径仍按[历史数据索引](EXPERIMENT_DATA_INDEX.md)追溯，不伪造恢复完整性。
