# M4-3.2 Stage D1 — 基线与开关对照

日期：2026-11-22  
目的：证明 D1 的数据关联/安全门改动没有改变运动与融合行为，并量化“旧数据不可追溯”与“新数据可追溯”的差异。

## 0. 结论

- **运动不变**：A（三开关全关）与 B2（全开）的三步候选、位置误差、地图规模、覆盖估计逐值相同；B1（身份开、region 未修）仅 1 个体素差异，来自浮点/物理边界非确定性（0.06%）。
- **数据变全**：region 绑定 0/864 → 144/144；身份 0 → 144/144；observation 链接 0/12 → 3/3；prediction_error 0 → 3 条；ledger 0 → 3 条。
- **旧契约缺陷被封闭**：D0 的 12 步基线中，选中候选有 1 条 `feasible=False`、1 条 `feasible=None` 仍被接受；D1 冒烟 3/3 选中均为 `True`。
- 本对照只到 3 步开关冒烟；12 步回归未跑（任务禁止），因此**不能**把本表外推为 12 步性能或覆盖率结论。

## 1. 运行对照

| 项 | Baseline（Stage C 12 步） | D1-A（全关 3 步） | D1-B2（全开 3 步） | D1-B1（身份开、region 未修） |
|---|---|---|---|---|
| run | `runs/m3_2_2/stageC_r5_2_12step_20261122_135234` | `.../d1_smokeA_off_20261122_211204` | `.../d1_smokeB2_on_20261122_213442` | `.../d1_smokeB_on_20261122_213001` |
| 步数 / 终止 | 12 / `STOP_BUDGET` | 3 / `STOP_BUDGET` | 3 / `STOP_BUDGET` | 3 / `STOP_BUDGET` |
| 墙钟 | 670.1 s | 1046.1 s（启动异常慢，不用于比较） | 148.8 s | 148.5 s |
| 失败/安全停止 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Integrity | COMPLETE（180 文件） | COMPLETE（45） | COMPLETE（45） | COMPLETE（45） |
| map_version | 13 | 4 | 4 | 4 |
| surface / done / free | 3,555 / 2,529 / 17,053 | 1,736 / 774 / 6,080 | 1,736 / 774 / 6,080 | 1,735 / 774 / 6,080 |
| est_coverage | 0.7113924 | 0.4458525 | 0.4458525 | 0.4461095 |
| 选中候选 | 12 个 | `section_x+0.00`、`section_x-0.55`、`dir_p_13_9_6…` | 同 A | 同 A |
| pos_err（m） | 12 步 0.0141–0.0725 | 0.019924012258 / 0.020464042029 / 0.016300328246 | 与 A 逐值相同 | 与 A 逐值相同 |
| 地图新增（surface/free） | 24,505 changed 体素 | 270/1392、79/861、627/2075 | 与 A 逐值相同 | 626/2075（第 3 步 surface 少 1） |

前 3 步与 R5.2 三次运行逐值相同（Stage C 报告已证）；A/B2 的三步与 Stage C 前 3 步的候选和 pos_err 也逐值相同，但地图累计不同（Stage C 走满 12 步）。

## 2. 数据完整性对照

| 指标 | Stage C 12 步 | A（全关） | B2（全开） |
|---|---|---|---|
| 候选 views 带 region | 0 / 576 | 0 / 144 | **144 / 144** |
| `metadata.region_index` 行数 | 0 | 0 | **48** |
| `region_unmapped_patches` | 不适用 | 不适用 | 27 / 32 / 33（逐步） |
| 决策 `target_region_ids` 复制 | 0 / 12 | 0 / 3 | **3 / 3** |
| views 带 identity | 0 | 0 / 144 | **144 / 144** |
| `pool_version` | null | null | **1 / 2 / 3** |
| 选中 `feasible` | 10 true / 1 false / 1 null | 3 true | 3 true |
| execution `observation_id` | 0 / 12 | 3 / 3 | 3 / 3 |
| manifest link `observation_id` | 0 / 12 | 3 / 3 | 3 / 3 |
| `prediction_error` 条数 | 0 | 3（+129 / +171 / −461） | 3（+129 / +171 / −461） |
| ledger 条目 | 0 | 0（关闭） | 3，CLOSED，ref closure CLOSED，malformed 0 |

说明：A 的 observation 与 prediction_error 也落盘，因为 P0-3/P0-5 不是开关项；开关只控制 region/identity/ledger。B2 的 prediction 为 399/250/166，actual 为 270/79/627，因此误差 +129/+171/−461。

## 3. 可行性门的行为差异

- 旧契约（Stage C）：`feasible=None` 可执行（step1）、`feasible=False` 可执行（step10）；池中 288/864 未检查。
- D1：`None` → `feasibility_not_checked`，`False` → `candidate_infeasible`；全池不可行 → `STOP_BLOCKED/no_feasible_candidate`。
- 3 步冒烟里池内仍有 72 个 null（每步 24 个，`max_feasibility_checks=48`），但选中均为 true；拒绝/回退/全阻路径由 16 个单测 + 7 个集成用例覆盖，**未在 Isaac 中真实触发拒绝**，因此不声称“在线拒绝已验证”。

## 4. 时间与开销

- B2 148.8 s / 3 步（含启动/收尾）；A 的 1046 s 是启动异常慢，剔除。
- 数据增量：每步 48 条候选视图各加 ~4 字段、决策 identity 块、execution 两字段、ledger 一行（约 1.2 KB/步）。没有新增 physics step；总步数与候选序列不变。
- 未做 CPU/内存微基准；D1 只增加 JSON 组装与一次 hash，不作为性能结论。

## 5. 可以/不可以声称

可以：
- D1 开关不改变运动与融合结果（3 步逐值相同）。
- 新数据把 region、候选身份、观测、误差、经验串成可解析链。
- 严格门封闭了 D0 发现的 2 条“不可行仍执行”。

不可以：
- 不能说 12 步可用、覆盖率提升、VLM 决策更好。
- 不能说 region 绑定是 patch 级或可靠；它是目标点粒度且 33 个 patch UNMAPPED。
- 不能说 ledger 可用于经验排序或 region 聚合（schema 限制，P1-1 PARTIAL）。
- 不能把 A 的墙钟当性能回归（启动异常）。

## 6. 工程核验

- 全量：`Ran 1370 tests in 149.832 s — OK`（1309 基线 + 61 D1）。
- 冻结 62：`changed=1`（`m2b/platform/isaac_sim.py`，R5.1 既有例外）、`missing=0`、`added=0`；47 FROZEN 13/14（C13 预期失效）；MANIFEST `49a369dcbe9b266e81bc97e352f4585ea1ac537956106cfb81b7ff95397853c8`、74 归档未变。
- 产物哈希：A loop `2f0a96ea…15ed3`；B2 loop `8f735bcc…d7f5b`；B2 ledger `30bfc38f…9b1236`；B2 integrity 位于 `runs/m3_2_2/scan_session/run_d1_smokeB2_on_20261122_213442/…/session_integrity_report.json`（COMPLETE，0 issue）。
- 日志：`docs/stage_d1_logs/`（RED/GREEN/全量/冻结）。
