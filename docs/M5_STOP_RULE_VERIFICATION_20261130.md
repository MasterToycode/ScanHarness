# M5 停止规则独立复核（CompletionGateV2，2026-11-30，修订 3）

**结论：有条件通过。**

- **gate / config 行为通过**：主三格停步 44 / 40 / 74，召回保留（aligned）**99.71% / 99.83% / 99.95%**；8 格停步 44 / 40 / 74 / 29 / 17 / None / 38 / 27 与改前完全一致；`no_progress_window` 3/4/5 = gate1b **55 / 74 / 93**（保留 **98.14% / 99.95% / 99.95%**），文档已改成 55/98.14 并把窗口 3 标为已否决；`max_frontier_shrink_fraction` 已从 0.05 改成平台中点 **0.115**，±20%（0.092/0.138）8 格停步 0 步；`chair_r2` 27 步 / 98.78% 仍在文档中如实标“不达标”，未被 gfix2 顶替；反向检查、分支审计、D 臂、loop 接线均通过。
- **剩余条件是 4 处文档 stale**，不改判据；逐条给 file:line，见 §11。

**lead 最后三项的独立复算**：

| 项 | lead 的说法 | 我的独立结果 | 判定 |
|---|---|---|---|
| 窗口 3/4/5（gate1b） | 55 / 74 / 93；3 = 98.14% 已否决 | **55 / 74 / 93**；保留 **0.981353 / 0.999476 / 0.999476**；recall@stop **0.936333 / 0.953625 / 0.953625**；final 0.954125 | 一致 |
| frontier 0.115 | 平台中点；8 格停步不变 | 8 格 **44/40/74/29/17/None/38/27**，与 0.05 时完全相同；0.092/0.138 也 0 步 | 一致 |
| chair_r2 | 保留、标不达标、不顶替 | calibration doc 第 99 行 `27 / 0.9878（不达标，如实保留）`；NOTE 第 99/104 行同样保留；无 gfix2 行覆盖 | 一致 |

---

## 0. 复核对象、方法、可复现性

| 对象 | 当前值 |
|---|---|
| git HEAD | `37962e0`（`fix(gate): take the frontier constant off the plateau edge; correct the docs`；前一条 `8828181` 是 gate 0C78 + config BE79） |
| 工作树 | 仅 `?? docs/M5_STOP_RULE_VERIFICATION_20261130.md`；生产代码/config/docs 均已提交，`git diff` 为空 |
| `agent_harness/completion_gate_v2.py` | 86,806 bytes，mtime 19:43:22，sha256 `0C78BA59541EF9B539B66BF8E8190A99C4C94767EAB31569A9EE7DB926A7CFCD` |
| `configs/completion_gate_v2_main.json` | 1,065 bytes，mtime 20:04:30，sha256 `64D3C2ABBE6FFDBE1E3E4083872E6A5D8451317216A83A5E57396C2AE1868A10` |
| `docs/M5_STOP_RULE_CALIBRATION_20261130.md` | sha256 `F3F9128D575294E43D912C31A51DE368BD3F6526DC3D7E906B6D0F900F07FF83` |
| `configs/COMPLETION_GATE_V2_MAIN_NOTE.md` | sha256 `9F4AF2B2D4B7E8275D7275BCA84F262D833E47FC514B1DD8171856B143DBDF86` |
| `docs/M5_EXPERIMENT_PROTOCOL.md` | sha256 `2BE454898B9C2B0E495090AC78E7E3572FAFF17E3A4867F34AA4087B93C5835E` |
| `scripts/run_m4_2_live_scan.py` | sha256 `4E473A1CE3A4296EE6C638048F30B877B9E92B60A189CAF8F9E822C5C7591D38` |
| `runs/m5_v2/_logs/stop_rule_calibration.json`（对方） | 103,489 bytes，mtime 20:05:56，sha256 `418593E058F206F0BBAE465BE745694EBEAAB2EFE43E394D43D538AF0A51350A` |
| `scripts/verify_stop_rule.py`（本复核） | sha256 `1069CF162CC2BF1308D2B7A73035F41790F8C6C415F17EDC8011D2B8AD72311C` |
| `tests/test_m5_no_progress_undone.py` | 3,846 bytes，sha256 `772EBD4BAAC8531918C763175508BA9EF1D3A6E2939987049568AA9E11F551C0` |
| `tests/test_m5_loop_stop_verdicts.py` | sha256 `6BA654312754509E0A09ECC2555EF9375D846A3F62FEAABC2623226660D599F9` |

**提交状态**：`8828181` 提交 gate `0C78…` + config `BE795C1D…`（17 文件）；`37962e0` 提交当前 config `64D3…`、pin `4E47…` 与 NOTE/calibration/protocol 文档（工作树已干净，`git show HEAD:configs/completion_gate_v2_main.json` = 64d3）。因此 `protocol_status=main` 记录的 64d3 可从 HEAD 复现；上一轮的“未提交 config”风险已关闭。`37962e0` 的提交信息说“correct the docs”，但 §11 指出的 4 处 stale 行仍未被改到。

**重放方式**：`load_completion_gate_v2(config)` 建配置，持久 `CompletionGateV2` 按 `metadata.decision_step` 升序逐快照 `evaluate_from_snapshot`；首个 `allowed=True` 即停。`note_step` 幂等，重复调用不污染状态。脚本用 `-B` / `PYTHONDONTWRITEBYTECODE=1`，不产生 `__pycache__`，不写任何文件。

**重放机制可信性**：同一脚本在旧门（HEAD 之前版本）上重放三格，58/58、43/43、126/126 条 verdict 与 `m4_2_loop.json` 的 `completion_v2_gate.reports` 逐条一致（mismatch=0），旧门三格 allowed 均为空。新门沿用同一适配器、同一快照顺序。

**召回步号对齐**：H 臂 `clouds/initial.npz` 是 0 动作初始图，`clouds/step_000.npz` 是**第 1 次动作之后**的图（gate1b：initial 1,348 点、step_000 2,443 点，scores 行 `step_000=2443`）。因此 gate 的 `decision_step=s` 对应 scores/curve 的 `s-1`；主表用 **aligned**（`s-1`），括号内给 label（`s`）作敏感性。旧 round2 曲线以 `step=-1` 为 initial，同样按 `s-1` 对齐。

---

## 1. lead 最后四项确认

| 项 | 结果 | 实测 |
|---|---|---|
| 1) 窗口 3/4/5 与文档 | **通过** | gate1b 55/74/93；保留 98.1353%/99.9476%/99.9476%；calibration doc §6 第 141/150-152 行已写 55/98.14（已否决）、窗口 5 = 93/99.95%；NOTE 第 105 行同步 55/98.14；与我的重放一致 |
| 2) frontier 0.115 与 8 格停步 | **通过（行为）** | config、calibration JSON `constants.max_frontier_shrink_fraction.value`、calibration doc 第 22/136 行均为 0.115；8 格 44/40/74/29/17/None/38/27，与 0.05 时完全相同；0.092/0.138 也 0 步；pin 第 78 行 = 64d3 |
| 3) chair_r2 保留 | **通过** | calibration doc 第 99 行 `27 / 0.9878（不达标，如实保留）`；NOTE 第 99/104 行同样保留“不达标，不用同物体另一格顶替”；无 gfix2 行覆盖、无删行 |
| 4) protocol 两处新写法 | **部分通过** | 第 40 行“config 不再等于默认值、64d3”正确；第 41 行 D 臂“传递导入、不构造不调用”正确；但第 122 行仍是旧口径（见 §11 条件 3） |

---

## 2. 8 格重放表（当前盘 0C78 / 64d3）

| episode | snapshots / 实际决策 | 终止（原 run） | 首 allowed | 状态 | recall@stop（aligned；label） | final recall | 保留（aligned；label） | 省下决策 |
|---|---:|---|---:|---|---:|---:|---:|---:|
| `m5_H_deepseek_aircraft_full_p0_smoke2_20261129_200508` | 58 / 58 | STOP_BUDGET | 44 | STOP_NO_PROGRESS | 0.9543125（0.9545） | 0.957125 | 99.706%（99.726%） | 14 |
| `m5_H_gpt6_aircraft_full_p0_gate1_20261129_222919` | 43 / 42 | STOP_QUOTA | 40 | STOP_SATURATED | 0.956625（0.958） | 0.95825 | 99.830%（99.974%） | 2 |
| `m5_H_gpt61sol_aircraft_full_p0_gate1b_20261130_151603` | 126 / 125 | STOP_QUOTA | 74 | STOP_NO_PROGRESS | 0.953625 | 0.954125 | 99.948% | 51 |
| `m5_H_deepseek_aircraft_s3_p0_r2_20261128_025931` | 46 / 45 | STOP_NO_FEASIBLE_VIEW | 29 | STOP_SATURATED | 0.973875（0.974） | 0.975125 | 99.872%（99.885%） | 16 |
| `m5_H_deepseek_mug_p0_r2_20261127_233400` | 53 / 52 | STOP_UNCERTAIN | 17 | STOP_SATURATED | 0.90825 | 0.913 | 99.480% | 35 |
| `m5_H_gpt6_chair_p0_r2_20261127_233043` | 4 / 3 | 无 loop | None | — | 无曲线 | — | — | — |
| `m5_H_deepseek_chair_p0_gfix2_20261128_181435` | 75 / 75 | STOP_BUDGET | 38 | STOP_NO_PROGRESS | 0.932375 | 0.937125 | 99.493% | 37 |
| `m5_H_deepseek_chair_p0_r2_20261128_010627` | 62 / 61 | STOP_UNCERTAIN | 27 | STOP_SATURATED | 0.73625 | 0.745375 | **98.776%** | 34 |
| `m5_H_gpt6_chair_p0_r2_20261128_151346` | 12 / 11 | STOP_UNCERTAIN | None | — | 无停（<12 步下限） | 0.89575 | — | — |

**停步向量顺序**：按上表（gfix2 在 chair_r2 前）是 `44/40/74/29/17/None/38/27`；脚本 `EPISODES` 顺序（chair_r2 在 gfix2 前）打印为 `44/40/74/29/17/None/27/38`。两者是同一组，不矛盾。

**状态计数（当前 0.115）**：

- smoke2 `{UNCERTAIN 2, INCOMPLETE 54, STOP_NO_PROGRESS 2}`
- gate1 `{UNCERTAIN 2, INCOMPLETE 38, STOP_SATURATED 3}`
- gate1b `{UNCERTAIN 2, INCOMPLETE 107, STOP_NO_PROGRESS 17}`
- aircraft_s3 `{UNCERTAIN 2, INCOMPLETE 31, STOP_SATURATED 12, BLOCKED 1}`
- mug `{UNCERTAIN 2, INCOMPLETE 34, STOP_SATURATED 17}`
- chair_r2 `{UNCERTAIN 2, INCOMPLETE 31, STOP_SATURATED 29}`
- gfix2 `{UNCERTAIN 3, INCOMPLETE 59, STOP_NO_PROGRESS 8, STOP_SATURATED 5}`

> 首停后 s3 / mug / chair_r2 的状态计数从 0.05 的 `{2,33,10,1}` / `{2,36,15}` / `{2,35,25}` 变成上表，是 0.115 让**首停之后**的 SATURATED 更早成立；首停步不变。这不是停步行为回归。

**主三格停步 reasons（摘录）**：

- **smoke2 44**：`best_gain_above_relative:244.0`、`gain_relative:244.0/53.6`、`gain_measured_discount:20.83`、`no_progress_streak:4>=4`、`no_progress_epsilon:16.7`、`no_progress_flat_frontier:0.009`、`no_progress_undone_left:0.240`、`no_progress_not_completion`；consistency FAIL（cross-view 0.0458、depth 0.218）。
- **gate1 40**：`saturated_high_value_unobserved:0`、`flat_frontier:0.015`、`saturated_not_completion`；consistency FAIL（cross-view 0.0480、point-to-plane 0.0273、pose drift 0.0393）。**没有** `best_gain_above_*`，说明相对增益在这步已过。
- **gate1b 74**：`best_gain_above_relative:156.2`、`gain_relative:156.2/53.6`、`gain_measured_discount:3.76`、`no_progress_streak:4>=4`、`no_progress_flat_frontier:0.009`、`no_progress_undone_left:0.240`；consistency FAIL（pose 0.0395、depth 0.313）。

**口径**：`STOP_SATURATED` / `STOP_NO_PROGRESS` 都是 `allowed=True`，但都不是 `COMPLETE`；本表按“停步 + 召回保留”验收，不按完成率。

---

## 3. 反向检查（当前盘）

| 检查 | 结果 | 实际数值 |
|---|---|---|
| `min_surface_voxels=1e9` 重放 gate1b | **通过（永不放行）** | `{UNCERTAIN 2, INCOMPLETE 124}`，allowed_count=0，allowed_statuses=[] |
| 假饱和（脚本定义：undone=0.4、frontier 常数 3000、候选增益 0、pose drift 0.05） | **通过（按 k 步停，不是单快照）** | 120–125 全 `INCOMPLETE`；126 `STOP_NO_PROGRESS`，first=126；reasons 含 `no_progress_streak:4>=4`、`epsilon:20.0`、`flat_frontier:0.000`、`undone_left:0.400` |
| 假 no-progress-only（候选增益 1000，饱和不成立） | **通过** | 120–125 `INCOMPLETE`，126 `STOP_NO_PROGRESS`；reasons 同上 |
| 假活跃（new=5000、frontier 每步 +1000、增益 1000、high_value 10、undone 0.4） | **通过** | 8 步全 `INCOMPLETE`，allowed_count=0；residual 有 `frontier_still_shrinking:-0.667…`（负值=前沿增长，按“仍在运动”处理） |
| 单快照假饱和 + 新 gate | **通过（有状态语义）** | `INCOMPLETE`，allowed=false；首样本中位数 0→ε=0，且 streak=1<4 |

**假饱和为什么是 126 而不是 SATURATED**：`_saturation_reasons` 仍要求 raw `undone <= 0.25`（`agent_harness/completion_gate_v2.py:1187-1189`）；假序列 `undone=0.4` 使 SATURATED 不成立，于是走 NO_PROGRESS（k=4）。**这不是门失效，而是两条停路的分工**：SATURATED 要求“剩余面不多且没有可达高价值”，NO_PROGRESS 只要求“产出枯竭”，不宣称完整性。

**真实 SATURATED 仍工作**：gate1（40）、aircraft_s3（29）、mug（17）、chair_r2（27）四格首停均为 `STOP_SATURATED`，不是只靠 NO_PROGRESS。

---

## 4. 四条缺陷逐条判定

### a) `best_gain` 是否还在和未校准预测比

**判定：已修（正常路径）；legacy 绝对 40 保留但已不决定停步。**

- `ResidualValueEvidence.check`（`agent_harness/completion_gate_v2.py:651-684`）：有 frontier 时，只有 `measured_gain_discount` 存在才用相对判据 `best <= rel × first` 否决；有 frontier 但无实测折扣（旧快照）只写 `gain_unmeasured_prediction:diagnostic`，不否决；无 frontier 才回退绝对 `max_best_gain`，并写 `legacy_absolute_fallback:best_gain`。
- `_saturation_reasons`（`:1203-1214`）：有实测折扣 → 相对；无 frontier → 绝对 40。正常快照（有 frontier）不读绝对 40。
- 实测不变性：用当前 `0C78` gate 独立重跑（`dataclasses.replace` 临时配置，不改盘）：`max_best_gain` 32/40/48 在 9 格上停步**完全相同**（44/40/74/29/17/None/38/27/None）；`max_recent_growth` 32/40/48 也完全相同。`max_best_gain=40` 不再决定 s3（38.0）/gate1（38.69）。
- 结论：相对判据已落地；绝对 40 作为 legacy 回退仍在代码里，但本批 8 格未触发。若验收要求“代码里不得存在绝对体素阈值”，仍需删除或改名；当前证据不支持“它还在决定停步”。

### b) `growth` 是否还是原始体素计数

**判定：主判据已改为未解析前沿收缩；raw growth 仅回退。**

- `_progress_stalled`（`:1224-1237`）：有 `frontier_window>=1` 时用 `abs(frontier_shrink_fraction) <= max_frontier_shrink_fraction` 判平；否则才用 `recent_surface_growth_voxels <= max_recent_growth`，并写 `legacy_absolute_fallback:recent_growth`。
- `_saturation_reasons` / `_no_progress_reasons` 都用 frontier；三格停步 reasons 是 `flat_frontier:0.009/0.015/0.009`，不是 raw growth 36/184/197。
- **符号语义**：`frontier_shrink_fraction=(past-current)/past`，负值=前沿增长；当前用 `abs()` 对称处理，小幅增长（≤11.5%）也记 flat。gate1b 74 步的 `flat_frontier:0.009` 是正 shrink（前沿缩小 0.9%），不是增长；旧 61 步的 `-0.052` 已不再是停步点。当前没有“前沿明显增长却被当 flat”的实例，但“增长 11.5% 以内算 flat”是设计口径，需在文档里写清。
- 结论：主判据已修；legacy 绝对 40 仍是回退，未触发。

### c) `undone` 分母是否还含不可达曲面

**判定：分母未修；本轮按“停判口径”修掉了它导致的永不停，SATURATED/COMPLETE 仍受 raw undone 限制。**

- `CoverageEvidence` 仍用 raw `undone_surface_fraction` 与 `max_undone=0.25` 比；仅当 `reachable_known and high_value_reachable==0`（`undone_is_unreachable_only`）时把 coverage 的 undone 降为 `non_veto`，并没有换分母。
- `_saturation_reasons:1187-1189` 仍要求 raw `undone<=0.25`；`COMPLETE` 前仍有 `undone_above_max_before_complete` 硬闸（`:1134` 附近）。
- `_no_progress_reasons:1250-1283` 已不再用 raw undone 否决；这是 lead 的修改，也是“永久自遮挡 >25% 不再永不停”的关键。
- 实测：gate1b 61 步 raw undone 0.2527 → SATURATED 被挡，74 步 0.2397 → NO_PROGRESS；把 undone 两处一起钉成 0.31/0.45/0.60/0.80，全部 74 步停；`COMPLETE` 在 0.31 时永不成立（`undone_above_max_before_complete:0.310>0.250`）。
- 结论：原始缺陷 c（分母含不可达）**未按分母修**；但“停不下来”的后果已被 NO_PROGRESS 口径修掉。若要求“覆盖率/完整性也用可达分母”，仍需另做；当前 gate 明确不把“停”当“完成”。

### d) 是否存在 `object_id` / 物体类别分支

**判定：未发现，非红线。**

- `grep -n "aircraft\|fuselage\|mug\|chair\|aircraft_s3\|aircraft_full" agent_harness/completion_gate_v2.py agent_harness/generic_spatial.py`：
  - `completion_gate_v2.py:248-249`：注释（800 体素按 3,319 体素 aircraft 24%、1,129 mug 71% 说明旧阈值不合理）；`:1458`：注释（2026-11-29 aircraft smoke 的 best raw 236）。
  - `generic_spatial.py:3`：注释（Replaces the aircraft-specific region table）；`:7`：注释（no aircraft vocabulary in any identifier）；`:1204`：注释（live aircraft run 的 INCOMPLETE）。
  - `object_id` 在两文件中 **0 命中**。
- 结论：没有按物体/类别改行为的条件分支；命中全是注释。`object_model` 是测量派生几何，不是类别标签。

---

## 5. 敏感性（每个新常数 ±20%，离散量取相邻档；8 格）

基线 8 格向量（顺序：smoke2 / gate1 / gate1b / s3 / mug / chair_named / gfix2 / chair_r2）：

`44 / 40 / 74 / 29 / 17 / None / 38 / 27`

| 常数 | base → down / up | 停步向量（down / up） | 最大位移 | 判定 |
|---|---|---|---:|---|
| `best_gain_relative_fraction` | 0.0765 → 0.0612 / 0.0918 | `44/41/74/29/17/None/38/27` / `44/40/74/29/17/None/38/27` | 1（gate1 40→41） | 非刀锋；±20% 只动 1 步 |
| `max_frontier_shrink_fraction` | 0.115 → 0.092 / 0.138 | 全部同基线 | 0 | 非刀锋；现取平台中点 |
| `no_progress_fraction` | 0.02 → 0.016 / 0.024 | 全部同基线 | 0 | 稳定 |
| `max_cross_view_residual_m` | 0.045 → 0.036 / 0.054 | 全部同基线 | 0 | 稳定 |
| `best_gain_baseline_window` | 3 → 2 / 4 | 全部同基线 | 0 | 稳定 |
| `growth_window_steps` | 2 → 1 / 3 | `44/40/74/29/16/None/38/27` / `44/40/74/29/18/None/38/28` | 1（mug、chair_r2） | 非刀锋 |
| **`no_progress_window`** | **4 → 3 / 5** | **`43/37/55/29/17/None/37/27`** / **`45/40/93/29/17/None/39/27`** | **19（gate1b 55↔93）** | **时间刀锋；3 时 gate1b 保留 98.14%，已书面否决** |
| `no_progress_initial_window` | 3 → 2 / 4 | 全部同基线 | 0 | 稳定 |
| `prediction_discount_window` | 5 → 4 / 6 | 全部同基线 | 0 | 稳定 |
| `prediction_discount_ratio` | 10 → 8 / 12 | 全部同基线 | 0 | 稳定，但该常数**未被使用**，见 §7 |
| `max_best_gain`（legacy） | 40 → 32 / 48 | 全部同基线 | 0 | 正常路径未触发 |
| `max_recent_growth`（legacy） | 40 → 32 / 48 | 全部同基线 | 0 | 正常路径未触发 |

**`no_progress_window` 的窗口扫描（3/4/5 为我的独立重跑）**：

| window | smoke2 | gate1 | gate1b | gate1b 保留 |
|---:|---:|---:|---:|---:|
| 2 | — | — | 51 | 98.13% |
| 3 | 43 | 37 | **55** | **98.14%** |
| 4（base） | 44 | 40 | 74 | 99.95% |
| 5 | 45 | 40 | **93** | 99.95% |
| 6 | 永不停 | — | — | — |

> 注：窗口 2/6 的数字来自对方文档与 JSON，我没有逐格重跑 2/6；3/4/5 是我独立重跑。

---

## 6. `max_frontier_shrink_fraction` 边界（已修）

- 当前 config、calibration JSON `constants.max_frontier_shrink_fraction.value`、calibration doc 第 22/136 行都是 **0.115**；`scripts/run_m4_2_live_scan.py:78` 的 pin 也是 **64d3**，与 config 一致。
- 对方文档 §5 自己写：core（排除 chair_r2）平台 = `[0.05, 0.18]`，`suggested_value_core=0.115`（第 127 行）；0.115 = (0.05+0.18)/2，是平台中点。
- 行为证据：0.05/0.08/0.12/0.18 停步完全相同；0.115 与 0.05 的 8 格向量完全相同；±20% 0.092/0.138 也 0 步。把 0.05 改成 0.115 没有行为代价。
- 判定：**P1 已关闭**。唯一残留是 calibration doc §5 第 128-129 行仍写“config 取 0.05 / 三处一致写 0.05”，与本文件第 22/136 行的 0.115 矛盾——这是 §11 条件 1。

---

## 7. 量纲审计（逐常数一句“凭什么与物体无关”）

| 常数 | 值 | 量纲/来源 | 判定 |
|---|---:|---|---|
| `best_gain_relative_fraction` | 0.0765 | 本跑首窗自身 calibrated best gain 的比例 | 无量纲（自参照）；有效带 [0.072,0.081] 窄，但 ±20% 只动 1 步 |
| `best_gain_baseline_window` | 3 | 决策步数 | 无量纲（时间窗） |
| `growth_window_steps` | 2 | 决策步数 | 无量纲（时间窗） |
| `max_frontier_shrink_fraction` | 0.115 | 前沿体素数相对变化比例 | 无量纲；平台中点 |
| `no_progress_window` | 4 | 决策步数 | 无量纲（时间窗）；刀锋（见 §5） |
| `no_progress_fraction` | 0.02 | 本跑首窗新增体素中位数的比例 | 无量纲（自参照） |
| `no_progress_initial_window` | 3 | 决策步数 | 无量纲（时间窗） |
| `prediction_discount_window` | 5 | 决策步数 | 无量纲（时间窗） |
| `prediction_discount_ratio` | 10.0 | 预测/实测比值 | 无量纲；**代码中未使用**（grep 只有定义/校验，无比较），敏感性 0 是必然；建议删除或实现 |
| `max_cross_view_residual_m` | 0.045 | 0.02 m 体素边长 + 0.025 m 实测位姿漂移地板 | 传感器/位姿尺度；形式可接受 |
| `max_best_gain` | 40.0 | 旧版绝对体素数 | **legacy only**；8 格 32/40/48 全 0 步；正常路径不触发；形式仍是绝对体素，若验收要求“零绝对阈值”需删除 |
| `max_recent_growth` | 40.0 | 旧版绝对体素数 | 同上；正常路径不触发 |
| `min_surface_voxels` | 200 | 体素数 | 平凡性守卫；低于 mug 1,129，1e9 实验证明有效；不是物体拟合 |
| `min_decision_steps` / `stable_rounds` | 12 / 2 | 步数 / 轮数 | 无量纲 |

**量纲结论**：没有发现“按 aircraft_full 绝对体素数/尺寸拟合”的新常数。`40/40` 是唯一绝对体素量，但已被证明不决定本批停步；`0.045` 是传感器尺度；`0.0765/0.02` 是自参照比例；`0.115` 是无量纲平台中点。**不因量纲判不通过。**

---

## 8. 分支、D 臂、loop 与预注册

### 分支审计

见 §4d：`object_id` 0 命中；6 处命中全是注释。**非红线。**

### D 臂回归

- `scripts/run_direct_scan.py:40-48` 从 `scripts/run_m4_2_live_scan` 导入 `_TARGET_PHRASES/_sha256_file/append_run_registry/artifacts_manifest/code_manifest/code_manifest_hash/registry_row`；`scripts/run_m4_2_live_scan.py:56` 顶层 `from agent_harness.completion_gate_v2 import ...`。因此“D 臂完全不 import gate”**字面不成立**（传递导入）。
- 但 D 臂执行路径用 `m2b.platform.runner.run_scan_episode`，不构造 `CompletionGateV2`、不调用 `evaluate_from_snapshot`；`scripts/run_direct_scan.py:432` 只有 `completion_v2_config_sha256=None`；`m2b/platform/runner.py` 无 `completion_gate` 提及。行为未变。
- 结论：D 臂未被 gate **使用**；报告里应写“传递导入存在，执行路径不调用”，不要写“完全不 import”。protocol 第 41 行已按此改，正确。

### loop 接线

- `agent_harness/scan_loop_v2.py:170` `_GATE_NO_PROGRESS_STATUS="STOP_NO_PROGRESS"`；`:173` `_GATE_STOP_VERDICTS=("STOP_SATURATED","STOP_NO_PROGRESS")`；`:3914-3936` enforce 分支消费两者并 `break`；`_gate_saturation_termination`（`:622-663`）对两者分别生成 reason、`completed=False`。
- `tests/test_m5_loop_stop_verdicts.py` 5/5 OK；两个终止码在 loop 内可区分，且都不会被当成 COMPLETE。
- 结论：上一轮“STOP_NO_PROGRESS 未接 loop”的问题已修。
- 另：`_saturation_reasons` 也加回了 `step >= min_decision_steps`（`agent_harness/completion_gate_v2.py:1201`），上一轮“低步数饱和放行”的理论风险已关闭；真实重放中最早 SATURATED 是 mug 17、s3 29，均 ≥12。

### 预注册

- `scripts/run_m4_2_live_scan.py:73-78` 的 `PREREGISTERED_COMPLETION_V2_CONFIG_SHA256` 已更新为 `64d3c2ab…`，与当前 config 一致；新 run 会标 `main`，不是 `exploratory`。
- 当前 config / pin / 文档均已由 `37962e0` 提交（`git show HEAD:configs/completion_gate_v2_main.json` = 64d3），工作树干净；provenance 可从 HEAD 复现。

---

## 9. 与 gate-recalibrate 报告的不一致（>0.3 pp 或 >5 步）

1. **窗口 3 的数字已修**：calibration doc 第 141/150-152 行已从错误的 `74→73/93` / “所有变体 ≥99.9%” 改成 `74→55/93`、`窗口 3 = 98.14%（已否决）`；与我的重放 55 / 0.981353 一致。**这一条已关闭。**
2. **frontier 的“config 取 0.05”仍 stale**：calibration doc 第 128-129 行仍写“config 取 0.05 / 三处一致写 0.05”，而同文第 22/136 行、config、JSON 都是 0.115。**这不是数值差，是文档内部矛盾**；见 §11 条件 1。
3. **`chair_r2` 停步**：对方 `limitations` 旧文写“stops at 28 with 98.78%”；我的重放是 **27** 步、98.776%；calibration doc 第 99 行已写 27。差 1 步、<0.01 pp；不影响结论。
4. **`mug` 停步**：对方旧 `limitations` 写“stops at 18, retention 99.60%”；我的重放是 **17** 步、99.480%；calibration doc 第 7 节写 17/99.48。差 1 步、0.12 pp；不影响结论。
5. **`prediction_discount_ratio`**：文档把它列为敏感性常数（“稳定”），但代码中没有比较使用；这项“稳定”没有信息量。
6. **`STOP_NO_PROGRESS` 的“立即”措辞**：任务/早期文档说“假饱和快照必须立刻放行”，当前实现是 k=4（首个零增益步后第 4 步停），不是单快照立即；这是设计，不是缺陷，但报告应写“按 k 步停”，不要写“立即”。

**没有发现数值上的其他 >0.3 pp 不一致**：主三格 44/40/74、保留（aligned）99.71/99.83/99.95 与对方 JSON/文档一致；对方文档写的是 label 口径 99.73/99.97/99.95，两种口径都在 §2 表里。s3 29/99.87、mug 17/99.48、gfix2 38/99.49 也一致。

---

## 10. 未验证 / 不可判

- **全量单测**：当前盘（gate `0C78` / config `64d3`）`Ran 2046 tests in 177.511s` → `OK`，exit 0（见文末补记）。`test_completion_gate_v2.py:265` 断言的是代码默认值 0.05，与 config 文件的 0.115 不冲突；全量绿。
- **真实 Isaac / live loop 端到端**：本轮只做离线快照重放与单测，未跑 Isaac、未调 API；因此“loop 在真实 episode 里按 NO_PROGRESS 提前结束”只有单测覆盖，没有真机证据。
- **`chair_gpt6` 4 快照格**：无 `m4_2_loop.json`、无曲线，不可判；只能记“不可信/覆盖不足”。
- **`chair_gpt6_later` 12 快照格**：末步 11 < `min_decision_steps=12`，规则上不可能停；不可判。
- **`relative_sweep` / `no_progress_sweep_top` 全网格**：我只独立跑了 ±20% 的 down/up 两档与 window 3/4/5；更大网格（window 2/6、fraction 0.005–0.10）未逐格重跑。
- **`min_surface=1e9`**：只在 gate1b 上重放；未在 8 格逐一重放。
- **`_no_progress_reasons` 钉死探针**：只在 gate1b 上做 0.31/0.45/0.60/0.80；未在其他物体上做。
- **`prediction_discount_ratio`**：确认代码中无比较使用，但未判断是“预留”还是“漏实现”；需要作者确认。

---

## 11. 最终判定与必修条件

**结论：有条件通过。**

**gate / config 行为通过**（不需要再改判据）：

- 主三格停步 44 / 40 / 74，保留 99.71% / 99.83% / 99.95%；
- 8 格停步 44 / 40 / 74 / 29 / 17 / None / 38 / 27，与改前完全一致；
- `no_progress_window` 3/4/5 = gate1b 55/74/93，保留 98.14%/99.95%/99.95%；窗口 3 已书面否决，窗口 4 是唯一同时满足“每格都停 + ≥99%”的值；这是**已披露并接受的时间刀锋**，不是隐藏缺陷；
- frontier 0.115 是平台中点，±20% 0 步；绝对 40/40 不决定停步；`chair_r2` 98.78% 保留并标不达标；
- `min_surface=1e9`、假活跃、假饱和、单快照反向检查均通过；无类别分支；D 臂不调用 gate；loop 已接 `_GATE_STOP_VERDICTS`。

**必修条件（全部是文档一致性，不改 gate 行为）**：

1. **`docs/M5_STOP_RULE_CALIBRATION_20261130.md:127-129`**：仍写“config 取 0.05”“三处（脚本、config、本文）一致写 0.05”。改为：config / JSON / 本文均 **0.115**（平台中点）；删掉“复核报告 §6 指定 0.05”的旧引用。同文第 22/136 行已经是 0.115。
2. **`configs/COMPLETION_GATE_V2_MAIN_NOTE.md:3-6,10`**：头部仍是“冻结 2026-11-29 / 当前 sha `6aab3465…`”，且第 10 行仍写“与代码默认值逐字段相同”。改为：冻结 **2026-11-30**、当前 sha **`64d3c2ab…`**；第 10 行改成“**不再**与默认值逐字节相同（默认 `max_frontier_shrink_fraction=0.05`，本 config=0.115；默认 `min_surface_voxels=200` 等）”；第 107 行已经是 64d3，可保留。
3. **`docs/M5_EXPERIMENT_PROTOCOL.md:122`**：仍写“`configs/completion_gate_v2_main.json` = 代码默认值，sha `0c8d54c6…a7e9`”。改为：**不再等于默认值**，sha **`64d3c2ab…`**（历史 `0c8d54c6…`/`6aab3465…`/`be795c1d…`），与同文第 40 行一致。
4. **`docs/M5_EXPERIMENT_PROTOCOL.md:80,84,90`**：第 5.1 节标题仍叫“物体规模与闸门绝对阈值（2026-11-27 实测）”，表头写 `min_surface_voxels=800`，结论写“`CompletionGateV2` 的绝对阈值是为飞机标定的……`min_region_coverage=0.85` 又建立在 fuselage 形状的区域网格上”。当前实际是 `min_surface_voxels=200`、绝对 40/40 仅 legacy、`generic_spatial` 已替代 aircraft-specific region table。改法二选一：把该节明确标成 **2026-11-27 历史口径**，并在开头加“2026-11-30 后：min_surface=200、绝对阈值仅 legacy、region grid 已 generic_spatial”；或直接按当前值重写。不能让它作为“当前限制”被引用。

**建议但非阻塞**：

- `M5_STOP_RULE_CALIBRATION_20261130.md:39` 的 `saved_steps` 用 `last_step - stop_step`（smoke2 13），与本报告 `decision_steps - stop_step`（14）差 1；在表注里定义清楚即可。
- `prediction_discount_ratio` 未使用：删除或实现，避免“敏感性 0”被误读为稳定。
- 若验收要求“零绝对体素阈值”，删除 `max_best_gain` / `max_recent_growth` 的 legacy 回退；当前证据表明它们不决定本批停步，但代码里仍存在绝对 40。

**条件 1–4 是文档修正；完成后可改判“通过”。提交一致性（原条件 5）已由 `37962e0` 关闭。**

---

## 12. 复现命令

```powershell
cd D:\isaac\embodied_ai
$env:PYTHONDONTWRITEBYTECODE='1'

# 8 格重放（当前盘）
& D:\isaac\sim62\Scripts\python.exe -B scripts\verify_stop_rule.py --check replay

# 反向检查（min_surface=1e9、假饱和、假 no-progress、假活跃、单快照）
& D:\isaac\sim62\Scripts\python.exe -B scripts\verify_stop_rule.py --check reverse

# 分支 + D 臂审计
& D:\isaac\sim62\Scripts\python.exe -B scripts\verify_stop_rule.py --check audit

# 本轮新增测试
& D:\isaac\sim62\Scripts\python.exe -B -m unittest tests.test_m5_no_progress_undone tests.test_m5_loop_stop_verdicts -v
```

**只读声明**：本代理只写了 `scripts/verify_stop_rule.py` 与本报告；未改生产代码、未改测试、未改 config、未 commit，未跑 Isaac，未调 API。`8828181`（gate 0C78 + config BE79）与 `37962e0`（config 64d3 + pin + 文档）都是协作方提交，不是本代理的 commit；本报告仍为 untracked。

---

## 补记：全量单测

```text
Ran 2046 tests in 177.511s

OK
```

（`D:\isaac\sim62\Scripts\python.exe -B -m unittest discover -s tests`，exit 0，2026-11-30 20:14 左右；当前盘 gate `0C78…` / config `64d3…`。）
