# M5 Harness 缺陷修复计划（2026-11-29，源码复核版）

> **状态：已全部落地（2026-11-29 晚）。** 执行结果见 `M5_HARNESS_FIX_REPORT_20261129.md`，代码提交 `548fde5`（基线 `fe49b3a`），1923 个单测全绿。未跑任何真实 episode / API——实验排期在用户。

> 只回答一个问题：**下一次实验之前，按什么顺序修哪些 bug，每条怎么验收。**
> 所有"已确认"结论都在本机磁盘源码上逐行复核过；未复核的推断单独标注，不当依据。

---

## 0. 复核结论

### 0.1 已确认（逐行读过源码，file:line 为当前磁盘行号）

| # | 结论 | 证据 | 后果 |
|---|---|---|---|
| C1 | `unknown_shell()` 用紧致包围盒 `dims = ijk.max(axis=0)+1` 做 `ravel_multi_index`，而 `VoxelMap._ijk()` 用 `self._dims` 解码 | `m2b/nbv/scoring.py:205-216` vs `m2b/mapping/voxel_map.py:126-128,170-174` | 壳层 flat 索引指向**别的体素** → 幽灵发现量。**这是 5–250× 高估的根因，不是"只能钳制"的固有缺陷** |
| C2 | `view_blocked_by_surface` 把"视线穿过目标实体"当安全拒绝；look-at 落在物体内部超过 0.15 m 就必然触发 | `m2b/platform/safety.py:169-195,294-302`；`segment_end_margin_m=0.15`（`safety.py:87`） | 任何瞄准质心/远端的 overview 视角（半径 > 0.15 m 的物体）必被拒。这是把"遮挡"当"碰撞"，语义错误 |
| C3 | `discovery_cap_ratio=2.0` 且 `discovery_weight=2.0`：当 `new ≥ 2·surface+100` 时 `total` 恒等于 `5.1·surface + 205` | `agent_harness/candidates.py:215-216,818-826` | 发现量项对多数候选成为常数 → 排序退化为纯 surface 贪心 |
| C4 | `vlm_live` 用原始 `predicted_total_gain` 重排候选，覆盖 loop 的 `SourceCalibration` | `agent_harness/vlm_live.py:1560-1566`；校准在 `scan_loop_v2.py:1774-1832` | 校准与 `quality_aware_ranking` 被静默抹除 |
| C5 | 失败候选只写进 `failed_candidates`，不回灌候选池；`dead_target_codes` 不含 `candidate_known_failed`；两个回退器都不过滤 | `scan_loop_v2.py:3717-3724,4778-4785,1004-1078,1080+` | 同一失败 ID 被连选 3 次 → 回退器自杀，10 融合帧提前死亡 |
| C6 | 安全校验用**当前**底盘位姿做 `camera_inside_base`；`motion_wiring` 不传 `look_at_world` | `m2b/platform/isaac_sim.py:1155`；`agent_harness/motion_wiring.py:367-373` | 校验对象错位；仿真端用假 look-at（沿光轴 0.55 m） |
| C7 | 自由空间视锥 `fx` 用 `0.5·width/tan(fov/2)`，而 `fov_deg` 被定义为**垂直** FOV | `agent_harness/candidates.py:746` vs `m2b/nbv/scoring.py:32-34` | fx 虚高 320/240 = 1.333× → free-unknown 计数偏大 |
| C8 | D 臂 `clouds/step_k.npz` 是第 k 步动作**执行前**的点云（= 已完成 k 次动作）；预算脚本把 0 调用的初始帧记成 1 次调用 | `scripts/run_direct_scan.py:252-277`；`scripts/evaluate_budget_curve.py:74-75` | "第 k 次调用"与"第 k 次动作"错位一格；H 在 @0 已有 6–7 次物理采集 |
| C9 | 多姿态队列只传 `--init-pose-id`，不传 spawn 参数；脚本内 spawn 是固定值 (1.35, 0, yaw 180°) | `scripts/run_round2_queue.py:98-145`；`scripts/run_m4_2_live_scan.py:912-920,1255` | `p0/p1/p2` 实际是同一姿态跑 3 次 |
| C10 | `_frozen/m5_pre_generalise_20261128_171221` 的 `scoring.py` **不含** `unknown_shell`/`discovery` | 本机 grep 计数 = 0；快照只有 5 个 py，缺 `safety.py`/`isaac_sim.py`/`completion_gate_v2.py` | 冻结的是 Batch A 之前的 r2，**不是 gfix2 (0.9371)**；0.9371 没有代码快照，不可复现 |
| C11 | 完成门四阈值方向/分母错误：4π 方向覆盖 0.55（单面物理上限 0.50）、band 测 X 轴质量均匀度、region 分母含 OBB 空气格、失败计数读全 episode 累计 | `agent_harness/completion_gate_v2.py:149-165,978,1011-1017` | 非立方体不透明物体上 `STOP_COMPLETE` 数学不可达 |
| C12 | 4 套停止闸门并存（StopGuard / CompletionGate v1 / CoarseToFineCompletionGate / CompletionGateV2） | `scan_loop_v2.py` 内多处；`completion_gate_v2.py` | 语义互相覆盖，无法解释某集为何停 |

### 0.2 报告里"已确认但必须重测"的（不要直接引用数字）

- **gfix2 椅子 s19 +16.38 pp 是否来自 `-X` 幽灵云**：审计用的是点云重建的近似地图，不是原始 `VoxelMap`。修 C1 后用该 episode 的会话地图重跑 `unknown_shell` 才能定论。
- **预测/实际增益比 5–250×**：修 C1 前后必须各测一次。当前数字**不能**作为"只能钳制"的设计依据。

### 0.3 复核中新增的事实

- 项目无 `.git`；本机 git 2.52 可用。这是所有"追溯/复现"问题的总根。
- 今日 16:0x 跑全量单测，**exit code 0**（绿）。修复期间的基线以这次为准。
- `runs/` 约 1 GB / 10k+ 文件，`git init` 必须配 `.gitignore`，否则仓库不可用。

---

## 1. 修复原则（先定规则，再动代码）

1. **先修污染数字的，再修杀死 episode 的，最后修决定论文叙事的。** 顺序错了会在坏标尺上调参。
2. **阈值/权重不是 bug。** `k`、`free_unknown_weight`、门限值能不改就不改；必须改时先用 dev 轨迹标定，并写进协议版本号。
3. **一条 bug 一个回归测试**，先红后绿；测试不依赖 Isaac。
4. **禁止新增单物体特化。** 每条改动在 aircraft / chair / mug 三个 dev 物体上都验证，缺一个不算完成。
5. **旧的实验变量保留**：legacy 池代码不删，只翻默认并作为消融臂；`main_v1` 行为可通过协议预设复现。

---

## 2. 修复批次

### Batch 0 — 安全网（0.5 天，无 API 成本）

**目标**：让"改了哪一版代码"从此可回答。

1. `git init` + `.gitignore`：
   - 忽略 `runs/`、`agent_memory/`、`_archive/`、`_frozen/`、`*.ply`、`*.npz`、`*.blend`、`*.png`（`gui_shots/` 等证据图不进库）。
   - 保留 `tests/`、`configs/`、`scripts/`、`docs/`、根目录 `*.md`。
2. 建立协议预设：`configs/m5_protocols.yaml`，含 `main_v1`（当前默认行为的快照）与 `main_v2`（修复后默认）。每一步 run 报告写 `protocol_id` + `git_commit` + `dirty=false`。
3. 现有树打 tag `v1_pre_fix`；冻结快照补全为**全仓代码快照**（至少含 `m2b/`、`agent_harness/`、`scripts/`、`configs/`），不再只存 5 个文件。
4. 统一评测器骨架 `scripts/evaluate_clouds.py`（Batch 4 填充实现），所有实验只准调用它。

**验收**：`git status` 干净；任一 episode 报告能反查到唯一 commit；全量单测 exit 0。

**风险**：`runs/` 大文件误入库。`.gitignore` 先写、后 `git add`，提交前 `git status --short | wc -l` 人工确认。

---

### Batch 1 — 物理与决策链 P0（1–1.5 天，纯离线）

**目标**：让"预测的增益"和"看到的画面"重新对应现实；让失败候选不能再杀死 episode。

#### 1.1 修 `unknown_shell` 索引（C1，最高优先）

- `m2b/nbv/scoring.py:206`：`dims = ijk.max(axis=0) + 1` → `dims = map._dims`（与 `_ijk` 的编码一致）。
- `m2b/nbv/scoring.py` 遮挡终点：`dist - 1.5*res` → `dist - 0.5*res`，只排除宿主体素本身。
- 先不加"FREE 邻接"过滤器。修完这两处，用三个 dev episode 的地图测：壳层体素中心是否仍在 `surface AABB + 1.5*res` 内；若仍有大量落在物体内部/外部，再加"壳层体素必须 6-邻接 FREE"作为第二道过滤（增量改动，单独提交）。

**验收断言**（新增 `tests/test_m5_discovery_gain.py` 用例）：
1. 合成地图：物体整体平移 1 m 后，`unknown_shell()` 返回的 flat 解码坐标与原位置一致（现在会错）。
2. 任取壳层体素：`||centre(shell) - centre(host)|| == res`（容差 1e-6）。
3. 壳层体素中心全部落在 `surface AABB + 1.5*res` 内（幽灵云硬断言）。
4. 三个 dev episode 重放：预测新表面 / 实际新增表面 的中位数 ≤ 3×（现在是 5–250×）。

**风险**：自由空间雕刻是稀疏的（`free_stride=4`），加 FREE 过滤可能让壳层骤减；所以先用"测量"决定是否加，不预设。

#### 1.2 安全门剥离"遮挡"语义（C2）

- `m2b/platform/safety.py:294-302`：删除 `view_blocked_by_surface` 硬拒绝。遮挡是**信息**属性，交给 NBV 评分（`score_discovery_views` 已有遮挡射线）。
- `camera_enclosed_by_surface`（`safety.py:288-293`）降级为 warning 字段，不作为拒绝理由。
- 保留的硬拒绝只剩物理项：`camera_inside_surface`、`camera_too_close`（真实间距）、`target_too_close/far`、`camera_inside_base`。
- 把 `ViewSafetyValidator` 前置到候选生成阶段（`candidates.py` 的可行性检查里调用），让物理不可行的位姿根本进不了池子。

**验收**：`tests/test_m2b4_recovery.py` 增加用例——相机在物体外 0.55 m、瞄准质心，安全检查必须 `ok=True`；相机在物体实体体素内，必须 `ok=False`。

#### 1.3 位姿传递修正（C6）

- `CameraPoseGoal` 增加 `look_at_world`；`motion_wiring.py:367-373` 传入。
- `isaac_sim.py:1155` 的 `base_pose` 改为：`action.preferred_base_pose_world`（有则用），否则当前位姿——并在 detail 里注明用了哪个。
- `isaac_sim.py:1148-1150` 的假 look-at 只在**确实没有** look-at 时保留，且 `standoff_m` 用候选真实距离，不用 0.55 常数。

**验收**：单测——给了 `look_at_world` 时，安全校验的 `target_world` 必须逐值相等；给了 `preferred_base_pose_world` 时，`camera_inside_base` 判定用目标底盘坐标。

#### 1.4 失败候选全局隔离（C5）

- 在每步组 snapshot 之前构造一个 `excluded_ids`，**同一次过滤**作用于：候选池、`candidate_views.candidate_list`、VLM 提示、validator、`_local_nbv_decision`、`_calibrated_fallback_decision`。
- `scan_loop_v2.py:3717` 的 `dead_target_codes` 加入 `"candidate_known_failed"`。
- validator 因 `candidate_known_failed` 拒绝时，重试提示里带上已失败 ID 列表与原因（现在模型看不到，只能盲选）。
- 失败记忆按 episode 生效；运动类失败（`base_move_incomplete` 等）允许"换 base 位姿后同一 look-at"重新入池，几何类失败（安全/IK/太近）永久排除。

**验收**：构造一个池：[失败#00, 失败#01, 可行#02]，两个回退器都必须选 #02；VLM 提示中 #00/#01 不得出现。

#### 1.5 排序不再被覆盖（C4）

- `vlm_live.py:1560-1566`：删除重排，**保留 loop 传入的顺序**；只做截断。loop 侧保证池子已按最终选择键排序。
- 提示里增加显式 `rank` 字段，让模型知道顺序可信。

**验收**：单测——给定已知顺序的候选列表，提示第一条 == 输入第一条；`predicted_total_gain` 乱序也不影响顺序。

#### 1.6 视锥内参修正（C7）

- `candidates.py:746`：`fx = (0.5*cfg.height)/tan(fov/2)`（与 `_intrinsics_from_fov` 的垂直 FOV 约定一致），`fy = fx`。
- 验收：320×240、58.7° → `fx = fy = 213.3`（现有实现给 284.4）。

**Batch 1 总验收**：全量单测绿；`rankfix4` 的会话快照离线重放 → `view_blocked_by_surface` 0 次、重复失败候选 0 次、回退器选中非失败 ID；候选池离线重跑 → 三个 dev 物体壳层预测/实际比 ≤3×。

---

### Batch 2 — 评测标尺（1 天，纯离线）

**目标**：在调候选器之前，先有一把可信的尺子。**顺序上必须在 Batch 3 之前。**

1. **预算轴改成物理动作数 `m`**：`clouds/step_k.npz` 本来就等于"完成 k 次动作"；评测器按 `m = k` 取云，不再按 API 调用数取。API 调用数单独作为成本轴（来自 `vlm/step_*/attempt_*` 目录，不再 `max(1, attempts)`）。
2. **D 臂 0 调用对齐**：曲线从 `m=0`（初始帧）起画；初始帧不计任何调用；`STOP` 步的重复 npz 去重。
3. **统一体素化**：`_scratch/voxelize_compare.py` 的点质心改为网格中心吸附（`ijk = round((p-origin)/res)`，再用 `origin + ijk*res`），两臂共用；误差来源消除（此前飞机上差 4.95 pp）。
4. **指标补齐**：每行同时给 `R@2cm`、`R@1%L`（`L = 物体最大边长`）、`Precision`、`F1`、`Chamfer-L1`；行内写 `L_max` 与 `m`。
5. **可复现性**：`PROVENANCE_CODE_MODULES` 换成"全仓 `.py` 的 git commit + 工作树干净标志"，不再哈希 6/402 个文件。
6. **多姿态**：`run_round2_queue.py` 补 `--spawn-x/-y/--spawn-yaw-deg`，或删掉 `p0/p1/p2` 的说法。

**验收**：拿同一次 H episode 与 D episode 的点云，用新评测器算出的结果与手算一致；同一片点云两次评测逐位相等；表里每一行都能追到 commit + protocol_id。

**风险**：历史数字会变（尤其是尺度归一化后椅子/杯子会大幅下降）。这是好事——现在不变，审稿时也会被要求变。

---

### Batch 3 — 候选生成器去特化（1.5–2 天，本项目最大工程量）

**目标**：`use_legacy_view_pool=False` 时，通用池能自己产出可行、可执行的候选，不再依赖飞机工作站先验。

按审计确认的 6 个机制逐条修，不重写：

1. **默认翻转**：`candidates.py:240` `use_legacy_view_pool=True` → `False`（`main_v2`）；legacy 保留为 `--legacy-pool` 消融臂。
2. **底盘摆放去硬编码**（`candidates.py:186-188,1208-1236`）：删掉 `workspace_center_m=(0,0,0.30)` 与 `[1.15,1.45] m` 固定环。改为**围绕观测到的目标质心**布环：半径由臂的舒适工作半径给出（0.55–0.85 m 起调），方位取候选视线方向的外侧；每个底盘位置过既有 `BaseGrid` + 路径代价 + IK。环随物体走，尺度不变。
3. **视距多档**（`candidates.py:125-149`）：`standoff_relative_k` 的单值坍缩改为两档 `d_detail / d_context`，由 `R_obs / tan(fov_v/2)` 推导（`α ∈ {0.5, 0.9}`），再夹到 `[standoff_min_m, standoff_max_m]`。`k` 保留为覆盖开关，便于 A/B。
4. **俯仰扇面**（`candidates.py:1199` 一带）：`region_probe` 不再强制 `deltas=(0.0,)`，恢复 `eye_height_deltas_m` 的 5 档俯仰。
5. **目标点去空气格**（`candidates.py:1181+`）：`region_probe` 的 OBB 格中心先吸附到最近的 SURFACE 体素中心；`1.5×cell` 内没有表面就丢弃该格。空心 OBB 的空气格不再生成候选。
6. **假 standoff**（`candidates.py:1168`）：legacy 候选的 `standoff_m` 写真实 `||eye - target||`，不再写 `cfg.standoff_m`（0.55）；`quality_prior` 随之不再白嫖 2.17×。
7. **可行性队列纳入发现量**（`candidates.py:762-769`）：48 槽检查队列的排序键加入 `new_gains`（如 `max(gains, new_gains)`），纯发现视角不再被饿成 `feasible=None`。

**验收**（全离线，用三个 dev 物体最后一步的地图重放候选生成）：
- 每个 source family 的可行率 ≥ 60%（当前 `direction_gap` 7.0%）。
- 每个源的 `median(predicted_new_surface)` > 0（当前 `region_probe` = 0）。
- 无候选的 `arm_xy > 0.85 m`（当前 0.97–1.00 m）。
- 同一物体的候选分布随物体尺度缩放（杯子与飞机的 standoff 中位数比 ≈ 尺寸比）。
- 零 legacy 候选参与。

**风险**：这是唯一可能反复的批次。允许拆成 3a（底盘+视距）/3b（俯仰+目标+排队）两次提交，每次单独验收。

---

### Batch 4 — 停止门重建（1 天，纯离线）

**目标**：让"扫完了"成为一个能算出来、能证伪的事件，而不是永远 FAIL。

1. **`directional_coverage`**：改为"已观测表面的视角覆盖率"——每个已观测 patch（法向 `n`、面积 `a`），若存在某次观测方向 `v` 使 `dot(n, -v) > cos60°` 则算覆盖；按面积加权。分母是已观测表面，不是 4π。这一条同时修掉"单面物理上限 0.50 < 阈值 0.55"的死结。
2. **`band_coverage`**：改为每条带（沿主轴 6–8 带）的"未解析前沿比例"，不再测质量均匀度。
3. **`region_coverage_fraction`**：分母剔除纯 FREE 空气格，只保留"曾出现 SURFACE 或与 SURFACE 相邻 UNKNOWN"的格。
4. **`recent_failure_count`**：滑窗最近 5 次决策，不再读全 episode 累计。
5. **`budget_exhausted`**：从 `meta` 读，不再"写了不读"。
6. **新增 `STOP_SATURATED`**：最近 3 步新增表面均 < 当前表面的 1% 且无超阈值前沿 → 以该码终止，与 `STOP_COMPLETE`、`STOP_BUDGET` 分开记账。
7. **四门合一**：只保留 `CompletionGateV2` + `StopGuard`；v1 与 `CoarseToFineCompletionGate` 转 shadow（只记录不决策），并在报告里标 `shadow_gate`。

**验收**：
- 合成"已扫完"episode → `STOP_COMPLETE`；合成"停滞"episode → `STOP_SATURATED`；预算耗尽 → `STOP_BUDGET`，三者互不混淆。
- 在 `rankfix4`、`gfix2` 的真实快照上离线算四指标：必须可计算、不再出现"数学上不可达"的 FAIL。
- 阈值只在 dev 轨迹上标定一次，写进 `main_v2` 协议，之后冻结。

---

### Batch 5 — Prompt 瘦身（1 天，可后置到主表之前）

**目标**：把 43–91k token/次 降到 ≤8k，去掉同一网格的 4 份冗余序列化。

1. `vlm_live._context_text`：删 `region_index` / `object_model` / `coarse_model` / `regions_observed/unknown` 的重复 JSON（审计实测占 61.8k 字符中的 63%），合并为一张紧凑区域表（按未解析面积取前 20）。
2. 附件从 5 张降到 2 张（RGB + 候选分布或完整度），保留降采样。
3. 目标：单轮 prompt ≤8k token；工具二轮 ≤12k。
4. 用 5 个已录快照做 A/B（约 10 次 API 调用），确认决策质量不降再替换主路径。

**验收**：同一快照的新旧 prompt 各跑一次，决策的候选族分布不出现系统性偏移；token 计数写进报告。

---

## 3. 明确不做（保留为实验变量或非 bug）

| 项 | 处理 |
|---|---|
| legacy 池代码 | 不删，翻默认 + `--legacy-pool` 消融臂 |
| `standoff_relative_k`、`free_unknown_weight`、门限阈值 | 不在 Batch 1 动；Batch 3/4 标定后写进 `main_v2` |
| `mug ≈ 0.91` 几何天花板 | 非 bug，不修 |
| 预测器高估 | C1 修好后重测；**不再用"钳制"当解释** |
| `experience_ledger.py`（1051 行） | 先花 10 分钟确认是否真的只写不读；是则列入"删除候选"，不在本轮修 |
| H 臂在 @0 已跑 COARSE | 不是 bug，是方法的一部分；Batch 2 用 `m` 轴把它算进物理成本 |

---

## 4. 完成定义（DoD）—— 未达标不开实验

1. 全量单测绿；C1–C9 每条至少一个回归测试。
2. 三个 dev episode 重放：壳层 100% 落在 `surface AABB + 1.5*res`；预测/实际增益中位数 ≤3×。
3. `rankfix4` 快照离线重放：0 次 `view_blocked_by_surface`、0 次重复失败候选、回退器选中非失败 ID。
4. 无 legacy 候选池：每个源可行率 ≥60%，`arm_xy ≤0.85 m`，`region_probe` 的 `median(new)>0`。
5. 停止门：`STOP_COMPLETE` / `STOP_SATURATED` / `STOP_BUDGET` 三者在合成与真实快照上都能区分。
6. 评测器：同一片点云两次逐位相等；H/D 共用同一段代码；每行带 commit + protocol_id。
7. **零 API 的在线 smoke**：chair 与 mug 各一次，用 `GreedySnapshotPolicy`（0 调用）跑满 12 步，无安全误拒、无死锁；确认通用池在真实仿真里能活。

第 7 条是"修复完成"的唯一在线证据，且不烧额度。

---

## 5. 修复完成后的第一件事：`H_geom` 摸底

不是主表，是一次 3 天的判据实验：

- `H_geom` = 同一 Harness（同地图/前沿/安全/粗扫/候选池），`GreedySnapshotPolicy` 按校准键 argmax，**0 次 API**。
- 对比 `H_vlm`（真实 VLM）与 `D`，在 3 个 dev 物体 × 3 初始位姿上。
- 结论只有两种，决定论文写法：
  - `H_vlm > H_geom` 显著 → 主打 Hybrid Geometric-Semantic Harness。
  - `H_vlm ≈ H_geom` → 转 Empirical Analysis & Benchmark，或让 VLM 只做"脱困 + 连续目标提议 + 终止"。

---

## 6. 需要拍板的 3 件事

1. **git**：同意在 `D:\isaac\embodied_ai` 原地 `git init`，`runs/` 与二进制资产进 `.gitignore`？（推荐：同意。否则每次修复都无法回溯）
2. **协议 v2**：同意把"legacy 池默认关闭 + 尺度自适应视距 + 新停止门"打包成 `main_v2`，`main_v1` 保留为历史默认？（推荐：同意。否则修完无法解释数字跳变）
3. **主表指标**：同意把主表从 `R@2cm` 单指标扩为 `R@2cm + R@1%L + F1 + Chamfer`，并把横轴从"API 调用"改为"物理动作 m"？（推荐：同意。现口径在椅子上会把 2 cm 说成 3.57% 尺度，审稿必被问）

---

## 附：批次依赖与工时

```
Batch 0 (0.5d) → Batch 1 (1–1.5d) → Batch 2 评测 (1d) → Batch 3 候选器 (1.5–2d) → Batch 4 停止门 (1d) → Batch 5 prompt (1d，可后置)
```

合计 5–6.5 个工作日（不含在线 smoke 的 GPU 时间），全程 **0 次付费 API**（Batch 5 的 A/B 约 10 次除外）。

诊断依据：本文件 §0 的 C1–C12，全部可在当前磁盘源码上按 file:line 复查。
