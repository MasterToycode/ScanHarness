# M5 Harness 一次性修复报告（protocol v2）

日期：2026-11-29
基线快照：`fe49b3a`（修复前）→ 本次提交 `548fde5`
验证：**1923 个单元测试全绿（123 s）**；未启动 Isaac、未调用任何模型 API、未改动 `runs/` 实验数据。

---

## 1. 结论先说

1. **审计报告的 12 条缺陷全部落地修复**，不是"调阈值"，而是分母/索引/接线/语义层面的改动；每条都有回归测试。
2. **0.9371 这个数不可复现**：`_frozen/m5_pre_generalise_20261128_171221` 里没有 `unknown_shell`/`view_blocked_by_surface`，冻结的是 r2（0.7454）的代码。不要拿 0.9371 当回归锁。
3. **增益尺度变了**（壳层从"幽灵云"变成真实壳层、遮挡变严、边缘体素改用自身朝向），所以历史标定值（`standoff_relative_k=0.30`、`discovery_weight=2.0`、`free_unknown_weight`、`SourceCalibration` 的 EWMA）现在**全部失效，需要重新标定**。这是修复的必然代价，不是回退。
4. **没有跑任何真实 episode**。所有"物理正确性"结论都只到单元测试与合成几何层；下一步必须用 1 个真机 smoke 验证。
5. 门（CompletionGateV2）现在**偏松**：它的职责是"别再拍了"，不是"重建合格"。论文口径必须写清楚，重建质量用离线 GT 指标。

---

## 2. 审计缺陷 → 修复对照

| 编号 | 问题（根因） | 改法 | 证据 / 测试 |
|---|---|---|---|
| C1 | `unknown_shell` 用 **surface 局部包围盒** 做 `ravel_multi_index`，`VoxelMap._flat/_ijk` 用 `map._dims` 解码 → 100% 壳层体素瞬移到物体外 1–2 m（−X 幽灵云），是 5–250× 增益高估的根源 | `m2b/nbv/scoring.py:211` `dims = map._dims` | 墙夹具：旧 840 个体素落在 −0.43…−0.25 m；新 880 个**与暴力真值逐值相等**（`tests/test_m5_gain_shell.py`，7 项，含 monkeypatch 旧实现的判别力验证） |
| C1b | 遮挡射线终点 `dist − 1.5·res`：跳过最后 1–1.5 个体素，1 格厚的墙挡不住射线 → 墙后壳层被算作"可见" | 半体素步进 + 终点 `dist − 0.5·res`（`scoring.py:384`） | 墙后视角：旧 880 → 新 **0** |
| C1c | 壳层体素一律用"宿主面法向"判入射角 → 边缘/棱体素的侧向面被判成 80° 掠射而全灭 | 横向相邻的壳层体素改用**自身偏移方向**当法向（`scoring.py:346`） | 棱边视角由 0 → 20（真实可发现）；`test_occluded_view_scores_zero` 仍为 0 |
| C2 | `view_blocked_by_surface` 把"视线穿过目标自身"当不安全；look-at 落在物体内部即触发（0.15 m 余量）→ 所有瞄准质心的 overview 视角被拒 | 删除该否决与 `_segment_hits_surface`；`enclosure` 变成只写 `detail["enclosure_flagged"]` 的提示，探测半径 2.0→0.6 m | `tests/test_m5_safety_semantics.py` 9 项；旧测试两项按新语义改写 |
| C2b | `camera_inside_base` 用**当前**底盘位姿判"相机在底盘内"；`CameraPoseGoal` 没有 look_at 字段，安全门只能拿光轴×standoff 猜目标 | `CameraPoseGoal.look_at_world` 打通 executor → motion_wiring → backend；底盘内判定优先用 `action.preferred_base_pose_world`；`executor.py` 从候选的 `target_patch_ids` 反推 look_at | 同上 + `motion_backend.py` 校验 3 分量/有限值 |
| C3 | `discovery_cap_ratio=2.0` + `discovery_weight=2.0`：new 超上限后 `total` 恒等于 `5.1·surface + 205` → 发现量项成常数，排序退化 | 保留钳制（它是有意的上界），但**排序加第二键**：未钳制的发现量（`candidates.py:267` `_feasibility_rank_key`，末排序同键）；metadata 同时记 capped 与 raw | `test_plateau_is_broken_by_the_uncapped_discovery_count`：两个候选 total 精确相等，raw 发现量决定顺序 |
| C4 | `vlm_live` 按 raw `predicted_total_gain` 重排，**静默抹掉** `SourceCalibration` 已排好的顺序与截断（14 选 1 的入口被改过） | 删除重排（`vlm_live.py:1777` 注释写明原因），只保留可行性与 id 过滤；顺序 = 上游校准顺序 | `tests/test_m5_vlm_io.py::test_upstream_order_is_not_resorted_by_raw_gain`（上游序 c3,c1,c2，raw gain 10/100/50） |
| C5 | 失败候选只写 `failed_candidates`，候选池不回灌；`_local_nbv_decision` 直接取 `tuple(pool.feasible)`；两个回退器都不过滤 → 同一失败 ID 连选 3 次直到 episode 提前终止 | 在**唯一入口** `_commit_pool` 做 3 步冷却过滤（`scan_loop_v2.py:229`），所有消费者（snapshot / 策略 / validator / executor / 备选列表）只看到干净池；`dead_target_codes` 加 `candidate_known_failed`；validator 先判冷却再判存在 | `tests/test_m5_failure_memory.py` 20 项（含输入池不被突变、重复失败重置窗口、旧式无 step 条目保持永久拒绝） |
| C5b | 候选池 3 步后放回，但 `scan_context_bridge` 仍**永久**剔除失败 id → 池里有、上下文里没有、validator 判 `rejected`，白白浪费一步 | bridge 改用与 validator **同一个**冷却窗口（`scan_context_bridge.py:127`，直接复用 `decisions._cooling_failed_candidate_ids`） | `tests/test_m5_bridge_cooldown.py` 7 项（窗口边界、过期回归、无 step 兼容） |
| C6 | 底盘环心写死 `workspace_center=(0,0,0.30)`（工作单元原点），不随物体走；`standoff` 只有一档 0.55 m | 环心改本轮观测 SURFACE 的 XY 质心（<8 体素才回落配置值）；视距由 `R_obs/tan(fov/2)` 推出 near/far 两档；底盘净空按全部观测点推离（`_base_xy_with_clearance`）；legacy 池 standoff 写实测距离 | `tests/test_m5_candidate_generalisation.py` 9 项 |
| C7 | `fx = 0.5·width/tan(fov/2)`，但 `fov_deg` 是**垂直** FOV → fx 虚高 320/240 = 1.333× | `_focal_lengths_px`：`fy=0.5·height/tan(fov/2)`，`fx=fy`；320×240/58.7° 时 284.4 → 213.4 | 同上 |
| C8 | 评测预算横轴按"决策步"而非物理动作；`api_calls` 取 `calls[k]`，把 0 动作帧记成 1 次调用 | `evaluate_budget_curve.py` 重写：`actions` 轴（`episode_clouds:199`），调用时钟 = Σ_{j<actions}；`--axis {actions,api_calls,wall}`；0 动作帧如实标 0 次调用 | `tests/test_m5_eval_calibration.py` 18 项 + 三个真实 run 的冒烟（D mug 50 行 / H chair 72 行 / H gfix5 20 行） |
| C8b | **两臂 cloud 语义不同**：D 臂 `step_K` = 已完成 K 次动作（动作**前**），H 臂 `step_K` = 第 K+1 次动作**后**；H 的缺口迭代不写 cloud | 按臂分别映射（`post_action`/`pre_action`），H 用"已存 cloud 序号"而非数字 K，缺 0 动作帧如实上报 | 同上；证据来自 3 个真实 run 的 `map_version` 缺口与点数守恒（7771+25378=33149） |
| C9 | `run_round2_queue` 只传 `--init-pose-id`，p0/p1/p2 实际**同姿态**（脚本内 spawn 固定 1.35,0,180°） | `POSES` + 构造期断言 + 两臂 command 都显式传 `--spawn-x/y/yaw-deg`（`run_round2_queue.py:142` `assert_spawn_flags`） | 三姿态互异 + p0 == 历史默认的单元测试；`test_m5_round2_queue` 9 项 |
| C10 | 0.9371（gfix2）**没有代码快照**；冻结目录是 r2（0.7454） | 不改历史；在报告与协议文档里明确"0.9371 不可复现，不能当回归锁"；新增 git 基线（`fe49b3a`）+ 本次 `548fde5` + 每 run 的 `code_manifest` | git log |
| C11 | 完成门三项判据分母不可达：`directional 0.55`（单侧扫描物理上限≈0.50）、`band 0.45`（测的是 X 向质量分布）、`region 0.85`（分母含 OBB 内自由空气格） | 三项降级为 `non_veto:` 诊断（`completion_gate_v2.py:232` `strict_coverage_gate=False`），仍写进 evidence；`surface_voxels / undone / high_value` 仍硬判；新增 `failure_window_steps=5` 滑窗；budget 追加读 `metadata.budget_exhausted` | `tests/test_m5_gate_semantics.py` 25 项 |
| C11b | `recent_failure_count` 读**全 episode 累计** → 一次早期小失败永久卡门 | 决策步前 5 步滑窗；步数未知时退化为总数并打 `degraded` reason | 同上（边界 16 在窗内 / 14 在外） |
| C12 | 4 套停止闸门并存，语义互相矛盾；`STOP_SATURATED` 在 v2 路径**没有接线**（只在 v1 分支，永远收不到） | 新增 `STOP_SATURATED`：v2 enforce 分支直接终止、`completed=False`、`notes=completion_v2:STOP_SATURATED`（`scan_loop_v2.py:3832`）；v1 里的死分支已删；`state.py:72` 映射为 `STOP_NO_PROGRESS`（不是 COMPLETE） | `test_m5_gate_semantics.py` + 我复核时发现并修掉的接线错误（v1/v2 分支混淆） |
| C13 | prompt 体积 27k token（直连 7.7×），大量整块重复序列化 | 去重 + 投影：region 三张表合一、coarse/object 模型投影、history 只留决策字段、JSON 单行 | 真实快照：107,998 → 58,368 字符（**54.0%**），估算 26,999 → 14,592 token；`tests/test_m5_vlm_io.py` 10 项（断言"零 ≥200 字符重复子树"） |

---

## 3. 需求侧的三个硬要求

| 要求 | 状态 |
|---|---|
| **跨物体泛化，禁止单物体特化** | legacy 飞机专用池默认关闭（`use_legacy_view_pool=False`，`pool_share=0.0`）；底盘环围绕**观测到的物体质心**而不是工作单元原点；视距由物体尺度推导；fallback 目标吸附最近 SURFACE；可行性队列纳入发现量。默认路径已不含任何 fuselage 专属假设 |
| **一次性修完，不陷入无止境修复** | 本轮一次交付 12+ 项缺陷 + 30 项集成，1923 测试全绿，未开启新的"待修"清单 |
| **修完 bug 再跑实验** | 未跑任何真实 episode / API；实验排期交给用户 |

有意**不修**的项（并写明理由）：

1. **阈值本身**（0.55 / 0.45 / 0.85 / 200 等）——阈值是实验变量，不是 bug；本次只修"分母错/口径错/恒真"。
2. `coarse_to_fine_regions.py:293` 的固定 X 轴探针——与冻结网格/region 行/probe 标签强耦合，单独改会脱钩；通用路径已由 `generic_spatial` 承担。**建议下一步直接退役 legacy fuselage 路径**，而不是继续打补丁。
3. prompt 未压到 8k token（现 14.6k）——再压只能砍活跃 region 行或证据段，属产品取舍，等真机跑过再决定。
4. `mug≈0.91` 的几何天花板、单种子 n=1——不是代码问题。

---

## 4. 必须写进论文/汇报口径的残余风险

| # | 风险 | 影响 | 缓解 |
|---|---|---|---|
| 1 | **未跑真机**：`look_at_world` 链路、新安全门语义、候选器改动都只在单元测试与合成几何上验证过 | 第一次真实 episode 可能暴露执行层问题（IK/净空/驱动） | 下一步先做 1 次真机 smoke（mug，H/D 各 1 格） |
| 2 | **增益尺度变了**：壳层真实化 + 遮挡变严 + 边缘规则，历史标定值全部失效 | `k=0.30`、`discovery_weight`、`free_unknown_weight`、SourceCalibration EWMA 都需要重标 | 用已有真实 trace 离线重标（0 API），再定主表协议 |
| 3 | **门偏松**：三项覆盖率降级后，默认门能在"浅但自洽"的重建上给 COMPLETE（surface≈250 就够） | 不能把 `STOP_COMPLETE` 当质量证明 | 门只作"停止权威"；质量用离线 GT（R@2cm / R@1%L / F1 / Chamfer）；`strict_coverage_gate=true` 可一键回硬判做审计 |
| 4 | **两臂 cloud 不是同一种对象**：H 存融合体素中心，D 存原始累积点 | 跨臂 R@2cm 不是严格同构比较 | 新增 `--snap-clouds`（两臂都吸附到同一体素格）作为敏感性列；同时如实标明"口径差异 ≠ 误差" |
| 5 | **p1/p2 姿态未真机验证**（值来自假设，z 仍固定 0.30） | 可能第一次跑就撞 `depth frame contains no finite values` 或底盘不可达 | 第一次 p1 跑之前先单格冒烟 |
| 6 | **0.9371 不可复现**（无代码快照） | 不能当回归基线 | 用 `548fde5` + protocol v2 作为新的可复现基线 |
| 7 | 报告里的所有数字仍是**单种子 n=1** | 不能做显著性结论 | 主表按多种子跑 |

---

## 5. 验证清单

```powershell
# 全量单测（不启动 Isaac）
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests
# Ran 1923 tests in 123.007s -- OK

# 统一标尺冒烟（真实云，只读）
& D:\isaac\sim62\Scripts\python.exe scripts\evaluate_clouds.py `
  --cloud runs\m4_2\m5_D_gpt6_mug_p0_r2_20261128_142203\clouds\step_000.npz `
  --object-id mug --out $env:TEMP\m5_raw.json
# R@2cm 0.4934 / P@2cm 1.0000 / F1 0.6608 / R@1%L 0.3200 / chamfer 22.28 mm
& D:\isaac\sim62\Scripts\python.exe scripts\evaluate_clouds.py ... --snap-clouds
# R@2cm 0.4990（吸附后 +0.56 pp）—— 两臂同格敏感性列
```

新增测试文件：`test_m5_gate_reachability.py`(10)、`test_m5_gain_shell.py`(7)、`test_m5_safety_semantics.py`(9)、`test_m5_failure_memory.py`(20)、`test_m5_bridge_cooldown.py`(7)、`test_m5_candidate_generalisation.py`(9)、`test_m5_gate_semantics.py`(25)、`test_m5_vlm_io.py`(10)、`test_m5_eval_calibration.py`(18)、`test_m5_cloud_snapping.py`(5)。

---

## 6. 下一步（由用户拍板，我未执行）

1. **H_geom 摸底（0 API、只需 1–2 次仿真）**：同一份代码、去掉 VLM，用几何贪心跑 mug/chair/aircraft。这是主表最关键的缺失基线——旧版 0-VLM 贪心 6 步就把 mug 刷到 0.9161。
2. **离线重标定（0 API）**：用已有真实 trace 重拟合 `k`、`discovery_weight`、`free_unknown_weight`、EWMA。
3. **真机 smoke**：mug 一格 H + 一格 D，验证 spawn/look_at/安全门在执行层真的通。
4. **12 格主表**：protocol v2 + `git_commit` 戳 + 多种子。

顺序建议 1 → 2 → 3 → 4：第 1 步决定论文叙事（几何 vs 语义的分工），第 2 步决定主表参数，第 3 步是最小真机风险，第 4 步才是正式实验。

---

## 7. 追加：第一次真实 DeepSeek episode 暴露的两个停止门缺陷（2026-11-29 晚，已修）

### 7.1 这次 episode 是什么

`runs/m5_v2/m5_H_deepseek_aircraft_full_p0_smoke2_20261129_200508`，H 臂（DeepSeek + harness）、物体 `aircraft_full`（1.6× 后 2.10×2.71×0.76 m）、`--max-steps 0`、`--max-api-calls 80`、wall 3000 s。

| 项 | 数值 |
|---|---|
| 决策步 / 执行成功 | 58 / 52（全 `executed_ok`，0 连续失败） |
| DeepSeek 调用 | 50 次，prompt 合计 1,432,642 token（中位 29,987/次） |
| 点云召回 | **R@2cm 0.9571**、P@2cm 0.8262、F1 0.8869、R@1%L 0.9855、Chamfer-L1 10.99 mm |
| 离线 GT 覆盖 | 95.8 %（12 万 GT 点最近云点 ≤2 cm） |
| 终止 | `STOP_BUDGET`（wall clock 3000 s 耗尽）——不是完成 |

即：**重建本身是好的，是门不肯说"够了"。**

### 7.2 缺陷 C14：`high_value_unobserved_count` 把不可达盲区算成未完成

两个产生点都要修，只修一个无效：

- `agent_harness/generic_spatial.py:1200 _high_value_unobserved(rows, views)`：原来统计 (区域×方向) probe 数，且不问可达性；现改为用 `feasible=True` 视图的 `target_region_ids` 建可达集合，统计去重后的**区域数**，无可达证据时回退保守计数。
- `agent_harness/scan_loop_v2.py:2326`：**这里才是发到门里的那个数**——原来直接 `sum(1 for row in unresolved if hypothesis != "unobserved_open")`，把上面那个函数的结论整个覆盖掉了。现改为同一套判定（未观测 ∧ 置信 ≥0.6 ∧ 属于可达集合），并新增 `metadata.high_value_unobserved_reachable_only` 记录当时用的是哪种语义。

实测：该 episode 有 169 个未观测区域（`visible_from_open_direction` 98 个、`hidden_adjacent_surface` 71 个），34 个可行候选只够覆盖 13 个区域 → 修后计数 **169 → 0**；翼根阴影这类任何位姿都看不到的格子不再否决完成。

### 7.3 缺陷 C15：饱和判定用的是未校准的预测增益

`agent_harness/completion_gate_v2.py:1048 _candidate_stats`：原来拿 `predicted_surface_gain` 原始值与 `max_best_gain=40` 比；同一次 run 的校准账本已把该来源压到 **0.0356**、真实每步增量只有 6–23 体素 → 原始 236 永远超阈。

修法（三处，缺一不可）：

1. `agent_harness/scan_loop_v2.py::_apply_source_calibration` 不只重排，还把 `calibration_factor` 写进每个候选的 `metadata`（无 metadata 字段的候选保持原样，不伪造结构）。
2. `agent_harness/world/snapshot.py::_candidate_row` 把该因子写成快照候选行的顶层字段 `calibration_factor`（此前行里没有 metadata，因子到不了门）。
3. `_candidate_stats` 读顶层字段（回退 metadata），`promise = predicted_surface_gain × factor`。

### 7.4 离线回放：修后这一跑会早停 16 步

`_scratch/gate_replay_all.py`（只读，不跑仿真、不调 API）把两处修法应用到该 episode 的全部 72 个快照上重跑门：

| 步 | 修前 | 修后 |
|---|---|---|
| 0–32 | INCOMPLETE | INCOMPLETE（`undone_surface_above_max` 0.432→0.268，地图确实没做完） |
| 40 | INCOMPLETE | INCOMPLETE（`surface_growth_above_max:108`） |
| **42** | INCOMPLETE（`best_gain_above_max:236`、`high_value:169`） | **STOP_SATURATED / allowed=True** |
| 43–54 | INCOMPLETE | STOP_SATURATED |
| 58 | STOP_BUDGET（wall clock） | —（42 就停了） |

即同一份证据下，门在第 42 步就该允许终止，而不是烧到 3000 s 的 wall clock。

### 7.5 这次修复的诚实边界

- 回放里每步统一用 0.0356 这个因子（实际步内 0.0331–0.0356），且可达集合来自已存快照的候选行；**真正验证只能是下一次真实 episode**。
- 步 55/57 仍出现 `awaiting_stable_rounds:1/2` 的抖动（诊断项 `cross_view_residual` 超阈把 COMPLETE 的稳定计数打回），未改——它不影响 42 步就该停的结论，但说明"稳定性"这一路还需要一次真机观察。
- 门仍然只是**停止权威**，不是完整性证明：`strict_coverage_gate=true` 可一键回到硬判（三项覆盖率重新成为否决项）。

### 7.6 测试与验证

- 新增 `tests/test_m5_gate_reachability.py`（10 项）：不可达格子不计、无可行视图时保守回退、低置信不否决、已观测不计；校准因子乘算、metadata 回退、行内因子优先、无因子保持旧行为、不可行候选不计。
- 既有 `tests/test_m3_2_2_snapshot.py` 的候选字段清单加 `calibration_factor`（真实新增字段，不是放宽断言）。
- 全量：**Ran 1946 tests in 164.668s — OK**。

