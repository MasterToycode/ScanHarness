# M5 修复轮报告（P0 判据层 + 真实 API 口径纠偏）

日期：2026-11-27
范围：审计授权后的 P0 修复轮。**未启动 Isaac、未调用任何真实 API、未改动任何阈值语义**；只改判据、记账、输入构造与评价导出。
冻结基线：`_frozen/m5_pre_fix_20261127/`（14 文件 + SHA256.txt + README.md）

---

## 0. 结论先行

1. **五类 P0 缺陷全部修完**，新增 37 个回归测试；全量单测 **1656 → 1695，OK**（修复前 3 个失败已清零）。
2. **real4 的 `STOP_COMPLETE` 在新口径下不成立**。同一份快照只换判据：
   - 默认配置：coverage 3 项不通过 + structural 1 项不通过；
   - saturated 配置：coverage 1 项不通过（`high_value_unobserved 11 > 8`），structural 通过。
   - 它当初能通过，**只因为两个恒真项**：`high_value_unobserved_count` 恒 0、`region_coverage_fraction` 恒 1.0。
3. **real4 重标 `protocol_status = exploratory`**：没有预注册配置哈希，且核心代码在 run 之后又被改过（无 git，无法 code-replay），只能 artifact-replay。
4. **real4 的几何指标不受影响**（R@2cm 0.9741、P@2cm 0.9676、Chamfer-L1 8.93 mm、3674 表面体素）：它证明"能自主扫、扫得不差"，不证明"扫完了"。
5. 本轮不产生新的在线证据：要证明修好了，必须再跑一次真实 API（见 §6）。
6. **已跑**一次修复后真实 API 验证运行（`m5_postfix24_20261127_013851`，19 步）：五项判据修复全部在线生效，gate 20/20 轮拒绝完成；同时暴露两个与修复无关的新问题（COARSE 阶段卡死、第 19 步姿态漂移触发安全停），详见 §7。

---

## 1. 修复清单

| 编号 | 文件:行 | 改了什么 | 验证 |
|---|---|---|---|
| **P0-1** STOP 绕过 V2 | `agent_harness/scan_loop_v2.py:3653-3701` | `STOP_COMPLETE` 现在必须过 `completion_v2`；`enforce` 且 V2 报告抛错时**拒绝 STOP**（fail-closed），记 `stop_denied_by_completion_v2` + 原因 `completion_v2_unavailable` | `test_v2_failure_fails_closed` 等 8 测试 |
| **P0-2** 结构证据恒真 | `agent_harness/scan_loop_v2.py:1654-1671` | `region_coverage = 已观测行/总行`；`high_value = 未观测 且 structural_hypothesis != "unobserved_open"`；`structural_hypotheses[*].supported = observed_surface_count > 0` | real4 重算 43/54、hv 11；12 测试 |
| **P0-3** 配置溯源 | `scripts/run_m4_2_live_scan.py` | 每次 run 写 `completion_v2_config_path / sha256 / values / values_source / error`、`code_manifest`（6 模块 sha256）、`protocol_status`；`PREREGISTERED_COMPLETION_V2_CONFIG_SHA256 = None` → 任何 run 都不能自称 main | `test_m5_eval_provenance` 等 8 测试 |
| **P0-4** 评价器口径 | `scripts/evaluate_m5_scan_experiment.py` | V2 为主判据，v1 降级为 `legacy_gate_shadow_*` 列；新增 `VLM_DECISION_TRACE.jsonl`；补 `protocol_status` 列 | real4 重导 20 行 trace（18 个 step 目录，step 6/9 有 attempt 0/1） |
| **P0-5** 配置漂移 | `configs/m3_agent.yaml`、`scripts/run_m4_2_live_scan.py` | `free_unknown_weight 0.5 → 0.05`；runner 记录 `runtime_overrides`（`policy_type`、`fallback_policy` 实际类名）；`region_profile` 保留但注明只决定 M3 belief grid | 配置 + 报告字段 |
| **P1-1** 环境摘要全 null | `agent_harness/vlm_live.py` | 新增 `_environment_prompt_block`：读 `occupancy_summary`（occupied/free/unknown/unknown_fraction）、`obstacles.count`、`bounds_*_m`；缺失即 `unavailable`，不再留 null | 9 测试；real4 实值 occupied 45815 / free 137548 / unknown 2516637 / fraction 0.9321 / obstacles 1898 |
| **P1-2** 图像陈旧 | `agent_harness/vlm_live.py`、`global_planner/policy.py` | `_image_payloads_for_turn` 版本门：每轮清空 payload；渲染失败不会把上一轮图像再发一次 | 9 测试 |
| **P1-3** 粗格 FREE 吞 UNKNOWN | `agent_harness/coarse_map_view.py:151-183` | 优先级改 `SURFACE=3 / UNKNOWN=2 / FREE=1`；格范围回到已观测 bbox；`observed_fraction` = 真观测细体素占比 | 反例 1 FREE + 63 UNKNOWN → UNKNOWN，frac 1/64 |
| **P1-5** 预测/执行错配对 | `agent_harness/scan_loop_v2.py` | 预测查表改用 `executed_candidate_id`，与 `_PREDICTION_ERROR_DEFINITION = "PREDICTED_SURFACE_MINUS_ACTUAL_SURFACE_VOXELS"` 一致 | 2 个 b01 断言符号修正（旧断言写反） |

整体 diff（对冻结基线）：`scan_loop_v2.py +91/-14`、`vlm_live.py +168/-18`、`coarse_map_view.py +62/-30`、`completion_gate_v2.py +13/-1`（仅文档串）、`global_planner/policy.py +3/-1`、`run_m4_2_live_scan.py +130/-1`、`evaluate_m5_scan_experiment.py +243/-58`、`m3_agent.yaml +4/-1`。

新增测试模块：`test_m5_p0_stop_and_coverage.py`(8)、`test_m5_completion_gate_v2_structural.py`(12)、`test_m5_vlm_input_contract.py`(9)、`test_m5_eval_provenance.py`(8)。

---

## 2. real4 重算（同一快照 `snap_024_map0025`，只换判据）

| 指标 | 原记录 | 重算 | 默认阈值 | saturated 阈值 | 判定 |
|---|---|---|---|---|---|
| `surface_voxel_count` | 3674 | 3674 | ≥ 800 | ≥ 1200 | pass |
| `undone_surface_fraction` | 0.2384 | 0.2384 | ≤ 0.25 | ≤ 0.30 | pass（贴边） |
| `directional_coverage` | 0.3738 | 0.3738 | ≥ 0.55 | ≥ 0.28 | **默认 fail** |
| `band x0` | 0.3511 | 0.3511 | ≥ 0.45 | ≥ 0.20 | **默认 fail** |
| `high_value_unobserved_count` | **0** | **11** | ≤ 2 | ≤ 8 | **两者都 fail** |
| `unobserved_region_count` | 11 | 11 | 不设阈值 | 不设阈值 | 记录项 |
| `region_coverage_fraction` | **1.0** | **0.7963**（43/54） | ≥ 0.85 | ≥ 0.75 | **默认 fail** |

Gate 复算（`CoverageEvidence` / `StructuralEvidence` 直调，参数取自该 run 最后一轮 V2 报告的 evidence 块）：

```
DEFAULT   coverage -> FAIL  [directional_coverage_below_min:0.374, high_value_unobserved_above_max:11, band_below_min:x0:0.351]
DEFAULT   structural-> FAIL  [region_coverage_low:0.796]
SATURATED coverage -> FAIL  [high_value_unobserved_above_max:11]
SATURATED structural-> PASS  []
```

**读法**：real4 当初通过，靠的是 hv 恒 0 与 coverage 恒 1.0 这两个恒真项；其余 5 项指标在 saturated 协议下本来就够线。也就是说——**gating 逻辑缺陷正好吃掉了唯一一项真实不达标（11 个高价值未观测区）**。修好之后，这套配置第一次会正确地说"没扫完"。

---

## 3. 测试与证据链

- 全量单测：**1695 tests, OK**（146–151 s，不启 Isaac）。修复前 1656 tests / 3 failures。
- 三个既有失败的性质：2 个是 b01 里预测误差符号写反（记录口径是 predicted − actual），1 个是粗格 bug 的快照断言（`free_cells=1, unknown_cells=1` 本就是同一个 bug）。
- CLI 冒烟：`run_m4_2_live_scan.py --help` 正常，新增 `--completion-v2-config` / `--completion-v2-stable-rounds`。
- 评价器重导（`_scratch/eval_real4_new/`）：`VLM_DECISION_TRACE.jsonl` 25914 B、`GREEDY_VS_VLM_RESULTS.csv` 显示 `gate_mode=enforce`、`gate_final_status=COMPLETE`、`gate_final_step=24`、`v2_report_count=25`、`legacy_gate_shadow_status=OPERATIONALLY_COMPLETE`、`protocol_status=unavailable`（旧 run 无该字段，诚实降级）。
- 本轮零 Isaac、零 API 调用。

---

## 4. 冻结与回滚

- `_frozen/m5_pre_fix_20261127/`：14 文件（含 `generic_spatial.py`、`global_planner/contracts.py`、`configs/completion_gate_v2_saturated.json`、`scripts/demo_m5.py`）+ `SHA256.txt` + `README.md`（时间线 + 口径声明）。
- **未冻结**：`tests/test_coarse_map_view.py`、`tests/test_m4_3_2_b01_{vlm_input,integration}.py` 的断言改动。旧值已逐行写进注释，可人工还原。
- `configs/completion_gate_v2_saturated.json` 内容未改（文件名被 `scripts/demo_m5.py` 硬引用），另加 `configs/COMPLETION_GATE_V2_SATURATED_NOTE.md` 记录 12 项放宽 / 2 项收紧。
- 回滚：把 frozen 文件复制回去即可（项目无 git）。

---

## 5. 本轮明确不做（延后项 + 理由）

| 项 | 理由 |
|---|---|
| P1-4 `stable_update` frame_id 漂移 | 需要跨 frame 身份实验；直接改会动重建语义，属研究变量 |
| P1-6 `band_coverage` 重定义 | 它是 gate 判据，重定义 = 改实验协议，必须作为消融 |
| P1-7 两处 readiness 阈值统一（0.4/13 vs 0.6/2） | 策略设计选择，不是 bug |
| P1-8 real3 失败恢复行为 | 需真实 API 复现，成本高，且未证明影响主结论 |
| P1-9 物体相关阈值 | 必须用多物体数据标定，不能先拍数字 |
| `multires/map.py:582,971` 同口径 `observed_fraction` | FREE 仅由 `mark_free` 显式写入，未证实为 bug |
| `M5_SHA256_MANIFEST.txt` 重生成 | 与 P0-3 的 `code_manifest` 重复；旧清单保留作历史证据，不覆盖 |

---

## 6. 遗留风险与下一步（按顺序）

1. **预注册哈希仍为空** → 下一轮正式运行前必须冻结 `configs/completion_gate_v2_main.json` 并填进 `PREREGISTERED_COMPLETION_V2_CONFIG_SHA256`，否则所有 run 永远只能标 `exploratory`。
2. **需要一次真实 API 验证运行**（唯一能证明"修好了"的证据）：新配置 + `--completion-v2-mode enforce` + 逐轮 V2 记账。预计 20–24 步、20–25 次调用、约 20 分钟墙钟。预期结果不是"跑满"，而是**在 hv/directional 未达标时被拒 STOP，继续扫或被预算终止**。
   - 注意副作用：`scripts/demo_m5.py:119` 的验收条件是"`STOP_COMPLETE` + 最后一轮 V2 通过"，在正确判据下这条**很可能不再满足**（real4 的 hv=11 距 saturated 上限 8 还差 3）。本轮**未改**该验收条件；若要保留演示，应改成"预算终止 + 逐轮 V2 拒绝记录齐全"这类 exploratory 口径，而不是把阈值再放宽。
3. **跨物体仍是空白**：mug / chair 只有 `generic_mock`，无真实 API。至少再跑 2 个物体才能谈泛化。
4. **汇报口径**：real4 只能当"管道跑通 + 指标不错 + 完成判定不可信"的工程证据；`M5_AGENT_REAL4_COMPLETE.md` 的标题与"Agent 自主输出 STOP_COMPLETE"表述应加勘误。

---

## 7. 修复后真实 API 验证运行（已执行）

episode：`runs/m5_agent/experiments/m5_postfix24_20261127_013851`
命令要点：`--gui --policy generic_c2f --thinking off --no-tools --images --max-steps 24 --generic-spatial --completion-v2-mode enforce --completion-v2-config configs/completion_gate_v2_main.json`（预注册哈希命中 → `protocol_status=main`，`code_manifest` 6/6 有值）
开销：11 次 `deepseek-flash` 调用，prompt 合计约 37 万 token，墙钟 1107.5 s（19 个决策步）。

> 先说明一次失败：本机 **headless 跑不通这条链路**——`--headless` 在
> `IsaacScanSimulator.reset → camera produced no RGB-D frame within 240 app updates`
> 处报错（首次尝试，未产生 episode）。改用 `--gui` 后正常。这是环境限制，与本轮改动无关。

### 7.1 判据层的在线验证（逐条）

| 修复 | 在线证据 |
|---|---|
| **P0-1** STOP 走 V2 | `completion_v2_gate.mode=enforce`，20 轮报告全部 `allowed=false`；终止码是 `STOP_UNCERTAIN`（`safety_gate:robot_state_degraded`），**没有**出现"VLM 说停就停"或"gate 恒真放行" |
| **P0-2** 结构证据不再恒真 | 第 1 轮 `high_value_unobserved=14`、`region_coverage=0.611`；序列 14→9→6→5→8→13→12→13（不再恒 0 / 恒 1.0） |
| **P0-3** 溯源 | `protocol_status=main` + `completion_v2_config_sha256=0c8d54c6…` + 6 个模块 `code_manifest` 全有值 + 展开后的阈值原样入档 |
| **P0-4** 评价器口径 | `GREEDY_VS_VLM_RESULTS.csv` 里 `gate_mode=enforce / gate_final_status=INCOMPLETE / legacy_gate_shadow_status=CONTINUE` 并列；`VLM_DECISION_TRACE.jsonl` 12 行（含 1 个失败 attempt） |
| **P1-1** 环境摘要 | 同一快照实测：旧扁平取值 7 个键**全是 None**；新块给出 `occupied 45815 / free 137548 / unknown 2516637 / unknown_fraction 0.9321 / obstacles 1898`，并标 `bounds_source=environment_map_extent` |
| **P1-2** 图像陈旧 | 图像按当前快照重建：同一快照的两次 attempt 哈希相同（`step_007` 两次均 `41c38760…`），不同快照必不同（`step_008` `6dcf5721…`、`step_018` `2c4635ea…`）→ 没有跨步复用旧 payload |
| **P1-3** 粗格 FREE 吞 UNKNOWN | 运行日志 `coarse_map cells=74 surface / 0 free / 10006 unknown`（修复前同类空图会整片变 FREE） |
| **P1-5** 预测/执行配对 | trace 中 `executed_candidate_id` 与预测侧一致（12 行 trace 逐行可查） |

### 7.2 与 real4 的对照（同场景、同 GT、同 8000 采样）

| 项 | real4（修复前，24 步） | postfix24（修复后，19 步） |
|---|---|---|
| 终止 | `STOP_COMPLETE`（gate 放行） | `STOP_UNCERTAIN`（安全停：姿态退化） |
| V2 轮次 / 放行 | 25 / 末轮放行 | 20 / **0 放行** |
| `high_value_unobserved` | 0（恒真） | 首轮 14，末轮 13 |
| `region_coverage` | 1.0（恒真） | 首轮 0.611，峰值 0.861，末轮 0.759 |
| VLM 调用 | 20（全 CONTINUE） | 11（全 CONTINUE） |
| 表面体素 | 3674 | 3135 |
| R@1 / R@2 / R@4 cm | 0.4881 / 0.9741 / 0.9990 | 0.4578 / 0.9348 / 0.9930 |
| P@2cm | 0.9676 | 0.9662 |
| Chamfer-L1 | 8.93 mm | 9.19 mm |
| 中位距离 | 6.84 mm | 6.17 mm |

读法：**判据修好了**（不再拿恒真指标宣布完成）；**扫描质量没有崩**（R@2 差 3.9 pp，P 与中位距离基本持平，调用数少了 45%）。但**不能**把这组数字当作"修复提升了扫描"的证据——步数、阶段分布、预算都不同。

### 7.3 这次运行暴露的新问题（与判据修复无关，需单独立项）

1. **COARSE 阶段卡死（最严重）**：19 个决策里 18 个是 COARSE 阶段，始终没进 FINE。readiness 卡在两处：
   - `insufficient_direction_coverage:4/12`（real4 第 6 步就 5/12 → ready）；
   - `extent_unstable:0.831/0.900`（目标 OBB 长度从 1.414 m 涨到 1.76 m，real4 全程稳定在 1.41–1.44 m）。
   后果链：不进 FINE → 全是远距离 coarse 视角 → `depth_valid_ratio` 0.19–0.40（real4 0.55–0.70）、`well_observed_patch_fraction` 0.17–0.39（real4 0.55）→ V2 的 quality/consistency 永远不过。
2. **第 19 步姿态漂移突跳** `pose_drift_proxy_m=1.653`（前一轮 0.0316）→ `safety_gate:robot_state_degraded` 终止。real4 在第 23 步遇到过同类问题并自行恢复；这次没恢复。
3. **归因未定**：本轮同时改了 `free_unknown_weight`（0.5→0.05）、prompt 环境块、coarse 图语义，所以"卡死是否由修复引入"**还不能下结论**。要定论需要一轮对照（旧代码 + saturated 配置 vs 新代码 + main 配置，同 seed、同预算）。

### 7.4 顺带修掉的一个导出缺陷

验证运行第一次导评价时就崩了：`evaluate_m5_scan_experiment.py:322` 对"只有 `request_log.json`、没有 `decision.json`/`global_intent.json`"的失败 attempt 直接 `raise`，一个 5xx 就会让整份导出失败。已改为写一行 `vlm_attempt_status=no_artifacts` 并继续，配套 2 个测试（`tests/test_m5_eval_provenance.py`，9 tests OK）。

### 7.5 验证运行后的口径

- real4：`STOP_COMPLETE` 是**判据缺陷造成的假阳性**，`protocol_status=exploratory`。
- postfix24：`protocol_status=main`，`STOP_UNCERTAIN`；它证明判据不再说谎，**不**证明自主扫描能力提升。
- 现阶段可对外说的最强表述：*"修复后主协议下，系统在同场景 19 步内拒绝宣布完成，并给出 11 项不达标原因；重建 R@2cm 0.935 / P@2cm 0.966 / Chamfer 9.19 mm，全部由离线 GT 评价。"*

## 8. COARSE 卡死定位与第二轮修复（2026-11-27）

### 8.1 先纠正上一节的判断

§7.3 写的"目标 OBB 从 1.414 涨到 1.76，real4 全程稳定 1.41–1.44"是**错的**。用两次 run 的落盘点云逐步重放 `estimate_object_frame_v2`：

| run | 序列（长轴，米） | 末值 |
|---|---|---|
| real4 | 1.417(0) → 1.414(4) → 1.737(8) → 1.758(12) → 1.758(20) | **1.758** |
| postfix24 | 1.414(初始) → 1.470(3) → 1.717(4) → 1.757(5) → 1.757(15) | **1.757** |

两个 run 收敛到同一长度（差 1 mm），说明**OBB 增长是对象的真实发现，不是抖动**。real4 只是"先凑够方向覆盖、后长满长度"（第 6 步 ready），postfix24 是"先长满长度、方向没凑够"。因此 **OBB 估计不动**（改了就是错的），`extent_stability` 阈值也不动。

### 8.2 真正的根因：分母是伪造的

`agent_harness/generic_spatial.py:853` 的 `build_view_regions` 明确写着 *"starts feasible=False: reachability is never assumed"*，但 `agent_harness/scan_loop_v2.py` 每次生成 view region 时把**所有**方向强制改成 `feasible=True`。于是 readiness 的分母恒等于 12：

```text
direction_coverage = covered / reachable = 4 / 12 = 0.33 < 0.4   → 永不 ready
```

而这 12 个 fibonacci 方向是**整球**方向，其中"从支架下方向上打""贴地"的若干方向这台底盘+UR10e 根本到不了。真实可达方向数小于 12，分母被系统性放大，`4/可达数` 本来是能过 0.4 的。这也是为什么 real4（5/12=0.417，刚过线）能过而这次过不了——**过线与否由分母里的不可达方向数决定，而不是由扫描质量决定**。

### 8.3 改了什么（只改度量口径与落盘，不改阈值、不改几何）

| 改动 | 位置 | 说明 |
|---|---|---|
| 可达方向由运动层裁决推导 | `agent_harness/scan_loop_v2.py::_reachable_direction_ids` | 上一轮候选池里 `feasible=True` 的候选，其相机位置相对物心超过 35° 锥即记该方向可达；已捕获过的方向也记可达（捕获即证明）。**无候选池时返回空集**，理由串如实写 `no_feasible_directions`，不再假装整球可达 |
| 每步 readiness 落盘 | `_generic_stage_reports` + `LoopResultV2.generic_stage_reports` | `m4_2_loop.json` 新增 `loop.generic_stage_reports`：每步 `ready / reasons / extent / extent_stability / direction_coverage / covered_direction_count / reachable_direction_count / region_coverage / captures`。上一轮"为什么没转 FINE"只能从控制台日志读，无法事后审计——这条补上 |

**没动**：`generic_spatial.py` 的 OBB 估计、`extent_stability` 阈值、`min_direction_coverage=0.4`、`MIN_EXTENT_STABILITY=0.9`、V2 判据阈值。改阈值等于把矛盾挪个位置。

### 8.4 测试

`tests/test_m5_generic_loop.py` 增 4 个用例（该文件 12 tests OK）：

- `test_no_pool_assumes_no_reachable_direction`：无候选池 → 可达 0，理由含 `no_feasible_directions`；
- `test_reachability_comes_from_motion_layer_verdict`：仅 1 个已验证相机位姿 → 可达方向 1（不是 12）；
- `test_stage_report_is_persisted_for_audit`：单步后落盘 1 条记录且字段齐全；
- `test_generic_stage_reports_reach_the_artifact_dict`：`LoopResultV2.as_dict()` 真的带出该字段。

全量：`unittest discover -s tests` → **1700 tests OK**。

### 8.5 这次修不到的地方（必须说清）

1. **历史两轮 run 无法回溯可达方向数**：决策记录里没存候选池，也没存相机位姿，所以"修完会不会 ready"目前只有机制推断，**没有实测**。要证明只能再跑一次真实 API。
2. **分母变小有反向风险**：如果某一轮只有 2 个方向可达，`1/2=0.5` 就过 0.4，ready 会偏早。所以第一次跑要盯 `reachable_direction_count` 的实测值；若长期 <4，就该讨论"方向覆盖到底该数整球还是数上半球"，那是阈值标定问题，不是这次的口径修复。
3. **姿态漂移突跳（1.653 m）没查**：属运动/状态估计层，与本轮两次修复都无关，需要单独一轮诊断。

## 9. 真实 API 验证（2026-11-27，`m5_reach_fix24_20261127_195441`）

### 9.1 运行条件

`--gui --policy generic_c2f --thinking off --no-tools --images --max-steps 24 --generic-spatial --cell 0.10 --max-cells 6 --dirs 12 --completion-v2-mode enforce --completion-v2-config configs/completion_gate_v2_main.json`；`protocol_status=main`（config sha256 `0c8d54c6…` 与预注册一致），`code_manifest` 6/6，16 次 `deepseek-flash` 调用，wall 1298 s，终止 `STOP_BUDGET`（步数用尽）。

### 9.2 阶段机修好了（`loop.generic_stage_reports` 实测）

| 步索引 | ready | 方向覆盖 | 原因 |
|---|---|---|---|
| 2–13 | False | 2/9 → 4/12 | 方向覆盖不足 / 采集不足 |
| **14–17** | **True** | **5/12 = 0.417** | 无（首次真正 ready） |
| 18–24 | False | 7/12 | `extent_unstable:0.853`（OBB 1.515 → 1.738 m，发现真实长度） |
| 25–48 | False | 8/11 … 10/11 | `coarse_budget_exhausted:n/12` |

对照：postfix24 的 19 个决策**一次都没 ready**（恒 4/12），本次第 14 条记录就 ready 并进入 FINE（策略在第 7 个决策按 coarse 步数上限接管）。分母也不再是硬编码 12：实测在 9–12 之间变化，末段 11。

### 9.3 重建质量（离线 GT，同源 8000 采样）

| 指标 | real4（修复前） | postfix24 | **reach_fix24（本轮）** |
|---|---|---|---|
| 决策步 / API 调用 | 24 / 20 | 19 / 11 | 24 / 16 |
| 表面体素 | 3674 | 3135 | 3627 |
| R@1 cm | 0.4881 | 0.4578 | **0.4903** |
| R@2 cm | 0.9741 | 0.9348 | **0.9781** |
| R@4 cm | 0.9990 | 0.9930 | **0.9991** |
| P@2 cm | 0.9676 | 0.9662 | **0.9691** |
| Chamfer-L1 | 8.93 mm | 9.19 mm | **8.85 mm** |
| 中位距离 | 6.84 mm | 6.17 mm | 6.72 mm |
| 终止 | STOP_COMPLETE（假阳性） | STOP_UNCERTAIN | STOP_BUDGET |
| 判据 | COMPLETE（错） | INCOMPLETE | INCOMPLETE |

本轮是三次运行里重建数字最好的一次，且判据仍为 INCOMPLETE——即在"不谎报完成"的前提下拿到了最好的点云。

### 9.4 判据当前卡在哪（末轮原文）

`directional_coverage 0.440 < 0.55`、`band x0 0.3425 < 0.45`、`high_value_unobserved 10 > 2`、`region_coverage 0.815 < 0.85`、`cross_view_residual 0.0364 > 0.03`。
**quality 类已经 PASS**（`well_observed 0.648 ≥ 0.55`、`sampling 0.969`、`boundary 0.148`）——这正好印证 8.2 的推断：进 FINE 之前 quality 永远过不了，进了之后第一条就过了。

### 9.5 本轮暴露的两个度量瑕疵（未改，建议下一轮处理）

1. **coarse 预算把 FINE 阶段的采集也算进去**：`captures` 是全程有效观测数，和 `max_coarse_steps=12` 比较，所以一旦总采集数超过 12，coarse 就永远显示"预算耗尽、不可 ready"（本次 25–48 号记录）。后果是 VLM 提示里的 `coarse_readiness` 后半程一直说"没准备好"，且策略只能靠"步数上限"这条兜底进 FINE。
2. **对象变长被当成不稳定**：第 18 号记录 OBB 从 1.515 长到 1.738 m（真实长度 1.758 m，real4 同样收敛到这个值），`extent_stability` 掉到 0.853，ready 从 True 退回 False，触发一次 `FINE -> EXPAND_COARSE #1`，约损失 3 个决策。

两者都是"度量语义"问题，不是判据阈值问题；改动会影响阶段机行为，应作为独立一轮并配对照实验，而不是塞进这一轮。

### 9.6 结论口径

- 可以说的：**STOP 误判、结构证据恒真、环境摘要全空、粗格语义反了、可达方向分母造假——五类缺陷已修并有在线证据；主协议下系统不再谎报完成，重建 R@2cm 0.978 / P@2cm 0.969 / Chamfer 8.85 mm（离线 GT）。**
- 不能说的：不能说"自主扫描已经能完成"——24 步预算下方向覆盖 0.44、底带 0.34、高价值未观测 10，都还差一截；也**不能**说阈值定错了，因为能力上限还没被推上去。
