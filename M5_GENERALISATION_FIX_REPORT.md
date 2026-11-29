# M5 泛化修复报告（complete ≠ discovered）

日期：2026-11-28
范围：只修“为什么在 chair 上 harness 打不过直接操作”，不改实验协议、不动阈值、不跑 Isaac、不调外部 API。
冻结快照：`_frozen/m5_pre_generalise_20261128_171221/`（6 个文件 + SHA256.txt）

---

## §0 结论（先给判断，再给证据）

1. **chair 输掉不是“视角不够”造成的**。按 58.7° FoV 实算：飞机（1.76 m）在 0.45 m 处单帧覆盖 0.51 m，只占长度 29%（要 3.5 帧才能拼满）；椅子（0.82 m）在 0.43 m 处覆盖 0.48 m，占 59%；杯子（0.37 m）占 137%，一帧全含。所以椅子并不缺“每帧覆盖”。
2. **真正的根因是一个测量错误**：候选排序用的 `score_views` 数的是**完成度**（`surface_frontier_voxels`，已发现体素还差几个方向），而步后的 `new_surface_voxels` 数的是**发现量**（首次被看到的表面）。两个不同的量被并排存放，差值被叫作 `prediction_error`。在小物体上完成度长期很高、发现量早就归零 —— 椅子后段 14 步里 11 步 `new_surface_voxels = 0`，而 `surface_frontier_voxels` 一直停在 516–607。
3. **预测与实现的比例不是“偏一点”，是量级错**：飞机 42 次选择，预测中位 39.0 / 实际 24.5（**0.47×**），只有 10% 是空选；椅子 56 次，预测 **95.0** / 实际 **0.0**（**0.00×**），**63% 是空选**；杯子 36 次，23.0 / 0.5，50% 空选。椅子 25% 的表面（recall 0.7454）从来没被发现，而策略一直在“补已经发现的表面”。
4. **harness 的“自己的”物体内候选在椅子上几乎无效**：`region_on_object` 20 次选择、15 次零收益、共 80 体素（**4.0 体素/次**）；真正产出的 `legacy_m2b1_pool` 30 次、1,638 体素（54.6/次）。也就是说椅子上的覆盖率是**旧飞机工作单元候选池**挣来的，不是通用机制挣来的。
5. **视角距离是绝对常数，没有随物体缩放**：椅子（extent 0.82 m）中位 0.43 m = **0.53×**，飞机（1.76 m）0.45 m = **0.26×**。同一组数字，相对几何差 2–3 倍。
6. **H 的决策契约会整格报废**：`H_gpt6_chair` 在第 11 步因 `global_goal must target at least one region or patch` 直接 `STOP_UNCERTAIN`（3 次调用、576 s、整格作废），没有任何回退。

修复后：**完成/发现的二分被拆开并进入排序、预测、提示词和账本**；模型契约失败不再终止回合；候选池按“来源实际兑现率”在线降权。全套 1772 个单测通过。

**没有验证的**：没有任何新 Isaac 回合。修复对 chair 覆盖率的效果方向**未知**，必须靠新实验测（§5 有明确风险：在椅子上被降权的那个来源恰恰是唯一在产出的来源）。

---

## §1 触发这次修复的那条曲线

`M5_ROUND2_CROSS_OBJECT_REPORT.md` 的 12 格结果（2 cm 体素，同口径）：

| 物体 | H/gpt-6 | H/DeepSeek | D/gpt-6 | D/DeepSeek |
|---|---|---|---|---|
| aircraft_s3（开发物体） | 0.9795 | 0.9751 | 0.6860 | 0.4314 |
| chair（未调过） | 0.8958† | **0.7454** | 0.7855 | **0.7722** |
| mug（未调过） | 0.9130† | 0.9130 | 0.9022 | 0.9032 |

† 3 次调用即中断的格子，只能当趋势看。

飞机上 H 领先 29.4 pp，椅子上 **H 落后 2.7 pp**。同一套代码、同一个模型，只换了物体 —— 这是“只对飞机优化”的直接证据，也是本轮的唯一立项理由。

---

## §2 根因：两个不同的量被当成一个

| 量 | 定义 | 代码位置 | 用途 |
|---|---|---|---|
| `surface_frontier_voxels` / `expected_information_gain.surface_voxels` | 已发现体素还差几个方向的**完成度** | `m2b/nbv/scoring.py::score_views`（可见性、遮挡射线、入射角、done-direction） | 候选排序、VLM 提示词 |
| `new_surface_voxels` | 本步**首次被发现**的表面体素 | 回合内 `_record_actual_gain` | 事后记账、`prediction_error` |

在小物体上两者背离：发现量归零，完成度仍高 → 策略持续选“补完成度”的视角 → 一步不动。`_PREDICTION_ERROR_DEFINITION` 之前把这两者相减，所以它测的不是“预测准不准”，而是“两个目标差多远”。

---

## §3 五项改动（文件:行）

| # | 改动 | 位置 |
|---|---|---|
| A | 新增 `unknown_shell(map)`：UNKNOWN 且 6-邻接 SURFACE 的壳层 + 每个壳体素对应的宿主表面索引 | `m2b/nbv/scoring.py:190` |
| B | 新增 `score_discovery_views(...)`：视锥 + 深度窗 + 宿主法向入射角 + 与 `score_views` 完全一致的射线遮挡，只数“从未被观测过”的壳体素；法向未定义时**保留**而不丢弃；超上限时返回下界 | `m2b/nbv/scoring.py:231` |
| C | 候选总分改为 `discovery_weight × 新发现 + 完成度 + free_unknown_weight × free`；`discovery_weight=2.0`、`max_discovery_cells=4096` 可配 | `agent_harness/candidates.py:164,658,738` |
| D | 预测值一路打通到 VLM 与快照：`predicted_new_surface_voxels`、`expected_information_gain.new_surface_voxels`；误差改名 `discovery_error`；可行候选按 `(总增益, 新发现, 运动代价)` 排序 | `agent_harness/world/snapshot.py`、`viewpoint_manager.py`、`vlm_live.py:439,529`、`prompts/global_reconstruction_v6.md:32` |
| E | 新增按来源的兑现率账本 `SourceCalibration`（EWMA，α=0.4，先验 0.6，样本≥2 才生效，比例 <0.2 连续 4 次降权），排序时乘到 `total_gain` 上，原始预测不改 | `agent_harness/gain_calibration.py:28`、`scan_loop_v2.py:1632,1692,1726` |
| F | 校验器连续拒绝 N 次后不再买下一次模型调用，直接用池内最优可行候选执行，并记录 `fallback_used/fallback_reason`；`--validator-fallback-after`（0 = 关闭，复现旧行为） | `scan_loop_v2.py:59,3545-3600,3717`、`scripts/run_m4_2_live_scan.py` |

`step_log` 现在同时落 `predicted_new_surface_voxels / predicted_surface_gain / prediction_error / calibration_factor / source_calibration_factor / fallback_used / fallback_reason`，所以“预测准不准、有没有降权、有没有回退”都能从产物里直接读，不必看控制台。

---

## §4 离线验证（不启动 Isaac）

### 4.1 单测
`Ran 1772 tests in 121.019s … OK`。新增/改写的契约测试：

- `tests/test_m5_discovery_gain.py`（6 个）：空壳、壳=接触表面的 UNKNOWN、被遮挡视角=0、可见壳>0、**发现量≠完成度**、非地图类型报错。
- `tests/test_m3_2_batch2_candidates.py`：总分公式逐项相等。
- `tests/test_m5_gain_calibration.py`：账本的先前置、排除项（预测≤0 不进比例）、降权阈值。
- 契约改名带来的 4 处更新（`b01_vlm_input`、`b01_integration`、`d1_loop_integration`、`stageB_session`），每处都写清了“为什么这不是放宽断言”。

### 4.2 发现量打分器的成本，以及“两个目标到底有多不一样”
`_scratch/discovery_cost.py`（合成 1.72×0.27×0.27 m 盒面，2687 个表面体素、7674 个壳体素，每个表面体素已有一个观测方向，72 个环视位姿）：

| 打分器 | 耗时 | 中位 | 最大 | 为 0 的位姿 |
|---|---|---|---|---|
| `score_discovery_views`（新） | **0.96 s** | 38 | 1327 | 9 / 72 |
| `score_views`（旧，完成度） | 0.47 s | 110 | 594 | 21 / 72 |

两者的位姿排序相关性只有 **Pearson 0.118**。这是根因的独立复现：**按完成度排序几乎不能预测一个新视角能揭示多少新表面**。成本翻倍（0.96 vs 0.47 s），对每步本来就要花数秒的闭环可接受；`--max-discovery-cells` 是上限开关。

另一个只有跑这个脚本才会发现的细节：如果不给表面体素预置一个观测方向，旧打分器对全部 72 个位姿都返回 0 —— 因为“完成”要求 `min_dirs=2`，新地图上一个位素都不可能被单帧完成。这从反面确认了两个量的定义差异。

### 4.3 账本回放：它到底会不会在椅子上报警（`_scratch/ledger_replay.py`）

用历史回合的真实“选择-实际收益”顺序喂给 `SourceCalibration`：

| 回合 | 来源 | 次数 | 兑现率因子 | 降权时点 |
|---|---|---|---|---|
| chair H/DeepSeek | region_on_object | 20 | 0.050 | 第 11 次选择 |
| chair H/DeepSeek | legacy_m2b1_pool | 30 | 0.050 | 第 34 次选择 |
| chair H/DeepSeek | relative | 4 | 0.119 | 第 56 次 |
| mug H/DeepSeek | region_on_object | 23 | 0.050 | 第 30 次 |
| mug H/DeepSeek | legacy_m2b1_pool | 9 | 0.067 | 第 26 次 |
| aircraft H/DeepSeek | region_on_object | 17 | 0.488 | 不降权 |
| aircraft H/DeepSeek | legacy_m2b1_pool | 17 | 0.242 | 不降权 |
| aircraft H/DeepSeek | direction_gap | 7 | 0.379 | 不降权 |
| aircraft H/gpt-6 | region_on_object | 4 | 1.223 | 不降权 |

这张表的意义：**同一个机制在飞机上安静、在椅子/杯子上报警**，判据不是“物体类别”，而是“这个来源的预测有没有兑现”。飞机上 `legacy_m2b1_pool` 的 0.242 贴着 0.2 的门槛，说明门槛不是拍脑袋拍的极端值。

**这张表不能当效果证据**：历史回合没有存体素地图，所以回放用的是旧的完成度预测当替代。它证明“机制会响”，不证明“响了以后覆盖率会升”。

---

## §5 未验证与风险（必须写在新实验的显式威胁里）

1. **效果方向未知**。椅子上被降权的两个来源合计产出了几乎全部体素；降权后排序会落到 `direction_gap / frontier_expand / under_stand`，这些来源在椅子上的产出从未被单独测过。**可能更差**。
2. **账本只有地板 0.05，没有“全都降权”的保护**。如果全部来源都被降权，排序仍按 `factor × gain` 进行，但语义上已经不代表可信度。当前选择是“不特殊处理，交给数据”，因为任何保护逻辑都会掩盖问题。
3. **发现量只在地图内计算**，环境遮挡没有进发现项（有意为之，见 `candidates.py` 注释）。真实遮挡会让预测偏高，偏高由账本吸收 —— 但这也意味着账本会同时吸收“预测器偏乐观”和“来源本身差”，不能区分。
4. **`discovery_weight=2.0` 是新引入的一个自由参数**，没有任何标定。它决定了“新发现”相对“完成度”的权重；在飞机上这可能让前 6 步的粗扫节奏变化。它属于实验变量，不属于修 bug。
5. **契约回退改变终止语义**：`STOP_UNCERTAIN`（模型契约失败）现在会退化成“本地选点后按预算结束”。历史回合若要用旧语义复现，必须显式 `--validator-fallback-after 0`。
6. **未覆盖的消费方**：`agent_harness/vlm_tools.py:300-312`（M4-1 旧工具行）与 `agent_harness/scan_context_bridge.py:130-141`（`CandidateProposal`）仍只有完成度字段。它们不在 M5 主链路上，但读这两个接口的分析脚本会缺 `predicted_new_surface_voxels`。

---

## §6 下一轮实验的预注册契约（等用户排期，不在本轮执行）

**假设 H1**：加入发现量预测与来源账本后，H 在未调过的物体上不再显著落后 D。

- **开发集（允许调参）**：aircraft_s3、mug、chair，p0 位姿。
- **留出集（冻结后一律不调）**：至少 3 个新形状（几何类别与开发集不同：细长/薄壁/内部凹腔各一），p0 位姿先跑，p1/p2 用作稳健性。
- **主指标**：同 API 调用预算下的 `recall@2 cm`（离线 GT）；配套报告 `dead-pick rate`（空选比例）、`predicted/realised` 比例、`calibration demotion` 时点。
- **停止判定单列**：是否声明完成、声明是否正确（`STOP_COMPLETE` 且 V2 允许 = 真；其余均为未完成）。预算终止不算完成。
- **硬规则**：冻结后任何按物体改阈值/改候选几何的行为都视为调参，必须写进报告；若某个留出物体上 H 仍比 D 低 >2 pp，**写成边界，不改代码**。
- **成本口径**：H 与 D 的 prompt token 不可跨模型直接比（Codex 有 ~4.1k 固定前缀），只比调用数与 token 的**同模型**比值。

---

## §7 复现命令

```powershell
# 全套单测（不启动 Isaac）
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests

# 发现量打分器成本（合成盒子）
& D:\isaac\sim62\Scripts\python.exe -B _scratch\discovery_cost.py

# 账本回放（任意历史 H 回合）
$env:PYTHONPATH="D:\isaac\embodied_ai"
& D:\isaac\sim62\Scripts\python.exe -B _scratch\ledger_replay.py runs\m4_2\m5_H_deepseek_chair_p0_r2_20261128_010627

# 退出对照：账本/新预测的开关
#   关闭契约回退（旧终止语义）： --validator-fallback-after 0
#   降低发现量权重：            --discovery-weight 1.0
#   收紧打分成本上限：          --max-discovery-cells 2048
```

---

## §8 刻意没做

| 项 | 原因 |
|---|---|
| 按物体缩放 standoff | 它改动的是**运动原语**，两条臂必须共享同一个常数；一旦按物体缩放，H 与 D 的执行能力就不再相同，对比失效。列为实验变量。 |
| 替换 `legacy_m2b1_pool` 的几何 | 0.75 m 半径历史上触发过 `base_tilt_exceeded`；改半径是行为改动，不是修 bug。 |
| `STOP_SATURATED` | 仍触碰 4.7k 行函数里从未触发过的终止路径；风险大于收益，继续延后。 |
| 死目标恢复块里的 `UnboundLocalError` | 只在第 0 步触发时才会炸，且不在本轮因果链上；单独修。 |
| `viewpoint_manager.py:298` 的 `{0.35, 0.90}` 合并 | 属于候选几何，同上。 |

---

## §9 chair 验证实测（2026-11-28 18:14–19:19，真实 API）

两格，同命令、同 3000 s 墙钟、同物体/位姿（chair, p0），只换模型。

| 格 | 决策数 | 调用 | 终止码 | 表面体素 | R@1 | **R@2** | R@4 |
|---|---|---|---|---|---|---|---|
| 修复前 H/DeepSeek | 59 | 52 | STOP_UNCERTAIN | 3,111 | 0.3066 | **0.7454** | 0.8337 |
| 修复后 H/DeepSeek | 72 | 63 | STOP_BUDGET | 3,784 | 0.4551 | **0.9371** | 0.9974 |
| 修复后 H/GPT-6 | 14 | 9 | STOP_ERROR | 2,457 | 0.2635 | 0.6859 | 0.8075 |

同成本对照（H/DeepSeek，best-at-or-below 调用数）：

| 累计调用 | @0 | @8 | @16 | @32 | @48 | 终值 |
|---|---|---|---|---|---|---|
| 修复前 | 0.6271 | 0.7130 | 0.7362 | 0.7385 | — | 0.7454 |
| 修复后 | 0.6834 | 0.7097 | **0.9155** | **0.9324** | 0.9353 | 0.9371 |

@8 基本不变（前 8 步是规则粗扫，与模型无关），@16 起 +18～19 pp —— **增益发生在 FINE 阶段的选择上，不是单纯跑得更久**。

### 9.1 机制证据：候选来源的单位产出

| 来源 | 修复前 选择/空选/体素/每次 | 修复后 选择/空选/体素/每次 |
|---|---|---|
| `legacy_m2b1_pool` | 30 / 17 / 1,638 / **54.6** | 34 / 10 / 1,210 / 35.6 |
| `region_on_object` | 20 / 15 / 80 / **4.0** | 13 / 7 / 347 / **26.7** |
| `relative_point` | 4 / 1 / 22 / 5.5 | 8 / 7 / 337 / 42.1 |
| `under_stand` | 2 / 2 / 0 / 0.0 | 4 / 4 / 0 / 0.0 |
| 合计 | 59 / 38 / 1,740 / 29.5 | 66 / 32 / 1,952 / 29.6 |

harness 自己的物体内区域候选从 **4.0 → 26.7 体素/次**（6.7×），空选率 75% → 54%。这就是根因被修掉的直接证据：以前它按完成度挑"已发现的表面"，现在按新发现挑。

### 9.2 账本还没生效（负面结果，必须写）

发现量预测在 chair 上系统性高估 5–250 倍（例：预测 1,642 / 实际 337；预测 2,472 / 实际 10；预测 1,796 / 实际 144）。后果是 `SourceCalibration` 的兑现率全部被压到地板 0.05，从第 ~22 决策起几乎所有来源都处于 `demoted` 状态，因子趋同 → **排序事实上退化回按原始增益排**。

因此：**这 19 pp 应归因于"发现量目标"，不能归因于"来源账本"**。账本机制本身没被证伪，但它当前的输入（一个偏 1 个数量级的预测器）使它的输出无信息。修复顺序应是先校准预测器，再看账本是否有增益。

### 9.3 仍未解决

1. `H/GPT-6 chair` 在第 14 决策以 `STOP_ERROR | policy failed after EXPAND_CANDIDATES: global_goal must target at least one region or patch` 结束 —— 这是第三条终止路径：决策被接受后 **expand 阶段**报错，不经过我修的两条恢复路径。整格仍然作废（9 次调用）。
2. `under_stand` 来源在两轮里 6 次选择全部 0 收益，是纯浪费；没有任何机制把它降下来（账本虽然降权，但因子地板让它在排序里仍可能出现）。
3. 回退在整轮里各只触发 1 次（`validator_rejected_3`）—— 说明 deepseek 的契约错误不是每步都发生，触发频率远低于 gpt-6。

### 9.4 复现

```powershell
$py = "D:\isaac\sim62\Scripts\python.exe"
# H + DeepSeek（修复后）
& $py scripts\run_m4_2_live_scan.py --gui --policy generic_c2f --thinking off --no-tools --images `
  --max-steps 0 --generic-spatial --generic-cell-m 0.10 --generic-max-cells 6 --generic-direction-count 12 `
  --completion-v2-mode enforce --completion-v2-config configs\completion_gate_v2_main.json `
  --max-attitude-drift-deg 10 --max-yaw-drift-deg 20 --wall-clock-budget-s 3000 `
  --object-id chair --init-pose-id p0 --condition H_deepseek_gfix2 `
  --scene-usd assets\m5_generic\chair_scene.usd --label m5_H_deepseek_chair_p0_gfix2 `
  --api-model deepseek-flash --api-base-url https://api.deepseek.com
# 打分（全点云 GT→cloud recall）
& $py -B _scratch\final_recall_full.py runs\m4_2\m5_H_deepseek_chair_p0_gfix2_*
```

---

## §10 终止路径补齐 + 账本地板（2026-11-28 19:35，离线验证）

### 10.1 第三条终止路径（P0）

`m5_H_gpt6_chair_p0_gfix2` 在第 14 决策以 `STOP_ERROR | policy failed after EXPAND_CANDIDATES: global_goal must target at least one region or patch` 结束 —— 决策被接受、池已扩展、**扩池后重新问模型时抛异常**，而 §9 补的两条恢复路径都只在 `chooser.decide` 那一步生效，覆盖不到这里。

| 项 | 内容 |
|---|---|
| 位置 | `agent_harness/scan_loop_v2.py:3949-4004`（`except` 分支整体重写） |
| 规则 | 扩池后有可行候选 → `_calibrated_fallback_decision`（沿用已校准顺序，不重新排序）→ 记 `fallback_reason="expand_policy_error"`，清零 `policy_errors` / `validator_rejections`，继续该步 |
| 兜底 | 池里没有可行候选、或回退决策不合法 → 保持原 `_TERMINAL_ERROR`（真·死路，不掩盖） |
| 开关 | 与另两条共用 `--validator-fallback-after`；设为 0 时恢复旧行为 |
| 测试 | `tests/test_m5_p0_stop_and_coverage.py::TestExpandErrorFallback`：`test_policy_raising_after_expand_keeps_scanning`（复刻真实异常字符串）、`test_disabled_fallback_still_ends_the_episode` |

### 10.2 账本地板（P1，改的是可分辨性而不是"修 bug"）

§9.2 的负面结果不是"账本坏了"，而是**地板把坏的都压成同一个数**：`agent_harness/gain_calibration.py` 的 `floor=0.05` 会把实测 0.004（承诺 2,472 / 兑现 10）与 0.205（1,642 / 337）都压到 0.05，于是"高估 10 倍"和"高估 250 倍"在排序里无法区分。

| 项 | 内容 |
|---|---|
| 改动 | `agent_harness/gain_calibration.py:33` `_DEFAULT_FLOOR = 0.001`（原 0.05），仅作零值保护；真正移除死来源的是 `is_demoted`，不是地板 |
| 依据 | 实测比例跨度 0.004–0.2（§9.2） |
| 测试 | `tests/test_m5_gain_calibration.py::test_bad_sources_stay_distinguishable_above_the_floor`（同两条实测样本，断言两者相差 >20×） |

### 10.3 验证等级（必须如实标注）

- **离线已验证**：全套 `1777 tests OK`（124.5 s）；两条新测试直接复刻真实报错字符串与真实比例。
- **未验证**：这两处改动的**端到端效果**没有任何一次真实 run 支撑。`expand_policy_error` 只能证明"不再终止"，不能证明 GPT-6 那格能跑满；账本地板只能证明"可分辨"，不能证明排序因此变好。
- 下一步最小验证：单跑 `H_gpt6_chair_p0`（一次 Isaac + 3000 s 墙钟），看它是否越过第 14 决策、以及 `fallback_reason` 是否出现 `expand_policy_error`。

---

## §11 运动安全（相机净空）——2026-11-28 补记

### 11.1 缺陷性质：不是"检查不严"，而是"检查没接" + "未见即空"

用户在 chair 复跑截图里发现相机站在基座实体内部（eye 世界坐标 `(-0.179, 0.025, 0.129)`，基座实体 z≈0.10–0.28）。审计结论分两层：

| 层 | 事实 | 位置 |
|---|---|---|
| 接线 | 唯一那个相机净空检查存在，但 `IsaacScanConfig.safety_filter_enabled` 默认 `False`，且 **M3-2 Batch2（2026-11-16）之后的所有入口都没传它** → 自 11-16 起闸门一次没跑过 | `m2b/platform/isaac_sim.py:406`、`:1092-1095`、`:618`；四个新入口原无该参数 |
| 语义 | 即便开着，规则只是"相机到最近**已观测**表面 ≥0.12 m"。UNKNOWN 区域没有体素，于是"没看过的地方"在距离计算里等于真空 | `m2b/platform/safety.py:121-146`（原） |

量化（`_scratch/audit_camera_clearance.py`，30 个 episode / 258 个已执行视角）：正常轨迹几乎不贴物体（中位净空 0.36–0.47 m，仅 1 个视角 <0.12 m）；灾难只发生在"fallback 反复挑同一个候选 + 相机停在未观测实体里"。

### 11.2 修复（全部与物体无关，无任何 per-object 常数）

| # | 改动 | 位置 |
|---|---|---|
| 1 | 闸门默认开启；`--safety-filter/--no-safety-filter` 由共享函数注册，六个入口统一（含 D 臂） | `m2b/platform/safety.py::add_safety_filter_args`；`isaac_sim.py:406` 默认 `True`；`run_m4_2_live_scan.py`、`run_direct_scan.py`、`run_m3_2_2_episode.py`、`run_m3_2_batch2_episode.py`、`run_m2b3_episode.py`、`run_m3_agent_episode.py` |
| 2 | **封闭检测**：从相机位置向 6 个轴向各打一条射线，≥5 条在 2 m 内命中 SURFACE → `camera_enclosed_by_surface`。相机在未观测实体内部会被这条抓到（内部即使没有体素，外壳挡住了 6 个方向） | `safety.py::_ray_hits_surface` + `validate_camera(occupancy=...)` |
| 3 | 相机所在体素本身是 SURFACE → `camera_inside_surface` | 同上 |
| 4 | 注视线段（eye→look_at，走 90% 后停）穿过 SURFACE → `view_blocked_by_surface` | `safety.py::_segment_hits_surface` |
| 5 | fallback 不再重复同一候选（记忆最近 6 个），并优先选"发现量已评分 >0"的候选 | `agent_harness/scan_loop_v2.py::_calibrated_fallback_decision`、`_FALLBACK_REPEAT_WINDOW` |
| 6 | 429/quota 不再当契约错误重试：新增 `STOP_QUOTA`，只调一次模型就停，不烧 Isaac 时间 | `scan_loop_v2.py:43-75`、`:3577-3590` |

语义边界（如实写）：`unknown_clearance_m` 默认 `0.0`（不启用），因为前沿空间按定义就是未观测的；封闭检测替代了它且不需要物体知识。机械臂连杆自碰撞仍未做（robot 层只有位姿），沿用 CLAUDE.md 的既有声明。

### 11.3 为什么这版是泛化的（可检验，不是承诺）

- 唯一带量纲的常数是**相机本体尺度**（0.12 m 净空、2 m 探测长度），与物体无关；没有任何分支读 `object_id`、也没有按类别分支的 standoff 表。
- 测试在三个尺度上用**同一段代码**跑：0.30 m、0.46 m、1.80 m 空心壳（`tests/test_m5_camera_safety_occupancy.py`，7 项）。若有人把阈值调成"适合椅子"，1.8 m 那组立刻失败。
- 三个判据（体素内、封闭、遮挡）全部由在线占据栅格导出，未知量是"未观测"而不是"空"。

### 11.4 验证等级

- **离线已验证**：`1787 tests OK`（126.4 s），新增 10 项。
- **在线已验证（2026-11-28 21:00，chair + DeepSeek，12 步）**：`runs/m4_2/m5_H_deepseek_safety2_20261128_205850` —— 11 个决策全部 `executed_ok`、12 个 map version、**0 次安全拒绝**、1 次 `policy_errors_4` 回退（回退后第 10/11 步仍新增 217 / 189 个表面体素，证明没有在死视角上打转），终止码 `STOP_BUDGET`（步数上限，符合预期）。
- **第一版判据曾误拒（已修）**：同一实验的第一次尝试 `m5_H_deepseek_safety_20261128_205558` 在第 2 步被 `view_blocked_by_surface` 拒掉，随后因 `observation_valid=False` 触发 `safety_gate:robot_state_degraded` 直接终止。原因是注视线段用"走到 90%"的**相对**余量：0.45 m 的 standoff 只剩 4.5 cm，会撞上对象自身的近侧面。改为**绝对末段余量 0.15 m**（`segment_end_margin_m`，相机尺度常数）后误拒消失。这条记录保留，作为"相对余量在小 standoff 上不成立"的证据。

## §12 泛化 P0-1 / P0-2 落地（2026-11-28 22:10，离线验证）

**用户要求**：修法不能针对某个物体单独优化，必须泛化、可扩展（m04355 / m04651）；先修 bug，实验随后由用户排期（m04714）。

### §12.1 改动

| 项 | 文件 | 改动 |
|---|---|---|
| P0-1 语义角色 | `m2b/platform/isaac_sim.py` | 新增 `TARGET_SEMANTIC_LABELS = ("aircraft", "target", "object")` 与 `ENVIRONMENT_SEMANTIC_LABELS`；`class_image_from_semantics(..., target_labels=, environment_labels=)` 按**角色**判定，不再写死 `"aircraft" in name`；labeller 增加 `/Target/` 分支写 `labels="Target"` |
| P0-1 场景 | `scripts/make_m5_generic_scenes.py` | mug / chair 从 `/World/Aircraft/...` 改挂 `/World/Target/...`（`_mesh` 归一化规则同步） |
| P0-2 standoff | `agent_harness/candidates.py` | 新增 `_standoff_schedule(cfg, extent_m)` = `clamp(k · L_max, standoff_min_m, standoff_max_m)`；新增 `_observed_extent_m(target_map)` 从 target 地图 SURFACE 体素实测（<8 个体素返回 None → 退回旧表）；`_Target.extent_m` 每轮由 `generate()` 填一次；配置项 `standoff_relative_k=0.30`、`standoff_min_m=0.30`、`standoff_max_m=0.90` |
| P0-2 CLI | `scripts/run_m4_2_live_scan.py` | 新增 `--standoff-relative-k`（默认 0.30，0 = 旧口径），透传进 `CandidateGenerationConfig` |
| 配置 | `configs/m3_agent.yaml:104` | `standoff_candidates_m` 经查**从未被读取**（dead key），就地标注并保留原值 |

### §12.2 为什么这是"通用"而不是"换一组常数"

- 目标由**场景声明**（角色标签），不由类别名推断：场景写 `Target`、`Aircraft`、`Object` 都行，写 `Mug` 则明确"没有目标"。
- standoff 由**当轮观测到的尺寸**导出，唯一形状超参是 `k`；`0.30 m` / `0.90 m` 是相机工作距离（传感器属性），不是物体属性。
- 测试用 (0.30,0.30,0.30) / (1.80,0.27,0.27) / (0.46,0.51,0.56) 三种尺度参数化，任何"按物体写死"的实现都会失败。

### §12.3 验证

- 新增 `tests/test_m5_generic_semantics_and_standoff.py` 10 条：角色词表接受 `Target`/`Aircraft`、无关类别（`Mug`）不产生目标像素、词表可覆盖、相对 standoff 随物体缩放且两端夹紧、`k=0` 复现旧表、缺尺寸退回旧表、从地图实测尺寸（0.60/0.20/0.10 m 在 ±3 cm 内）。
- 全量 **1797 tests OK**（121.5 s）。
- 数值：`k=0.30` → aircraft 0.5154 m、chair 0.30 m、mug 0.30 m；旧口径 `(0.45, 0.60)`。

### §12.4 尚未验证（如实声明）

1. 两条改动**没有跑过真实 episode**；审计表要求的"三物体各 1 条 12 步、`view_safety_rejected=0`、每步新增表面 ≥ 现状"仍未做。
2. `k=0.30` 是几何推导值（0.30 让 1.7 m 机身约 3.4 帧拼完），**未标定**；标定需要 ≥3 条真实轨迹。
3. 旧 USD 资产（`assets/m5_generic/*.usd`）仍是 `Aircraft` 标签，靠 legacy 分支工作；重生成后才会切到 `Target`。
4. `viewpoint_manager.py:302` 的 expand 路径同样吃默认 `k=0.30`，但未单独验证。

## §13 chair + GPT-6 验收（2026-11-29 00:54–01:41，两次真实 API 运行）

**目的**：用户要求只测 chair、用 GPT-6，确认此前所有缺陷是否修好（额度已重置）。

| 运行 | 决策步 | API 调用 | 终止 | R@1 | R@2 | R@4 |
|---|---|---|---|---|---|---|
| `m5_H_gpt6_chair_p0_gfix4_20261129_005423` | 13 | 6 | `STOP_UNCERTAIN`（`safety_gate:robot_state_degraded`） | 0.3740 | **0.7991** | 0.8945 |
| `m5_H_gpt6_chair_p0_gfix5_20261129_011511` | 20 | 15 | `STOP_QUOTA`（step 20 起 HTTP 429） | 0.2682 | **0.6954** | 0.8063 |
| 对照：修复前 `m5_H_gpt6_chair_p0_r2_20261128_151346`（9 步 / 3 调用，被截断） | 9 | 3 | 契约错误 | — | **0.8958** | — |

### §13.1 已修好并有本次实测证据的缺陷

1. **策略异常不再终止整集**：gfix5 用了 `validator_rejected_3`（step 12）与 `expand_policy_error`（step 20）两次回退后继续扫描——这正是 gfix2 期间让整格作废的 `STOP_ERROR` 路径。
2. **额度耗尽现在是干净终止**：gfix4 期间 429 会把 episode 打成 `STOP_UNCERTAIN`；gfix5 记录为 `STOP_QUOTA | policy API quota exhausted; the episode stops instead of spending the remaining budget on local fallbacks (quota_exhausted: policy.decide attempt 0: HTTP 429 ...)`，地图与产物完整保留。
3. **安全否决不再被当成机器人降级**：gfix4 在 step 13 因 `view_blocked_by_surface`（新安全闸正确拒了一个被遮挡视角）→ `observation_valid=False` → `robot_state_degraded` 直接终止。补丁 `agent_harness/motion_safety.py::_safety_vetoed_without_motion` 把"未执行的否决"与"执行了但读数不可信"区分开；gfix5 越过该点跑到 20 步。
4. **相机净空闸已启用且工作**：gfix4 的唯一一次安全动作是 `view_blocked_by_surface`（拒绝），全程无 `camera_inside_surface` / `camera_enclosed_by_surface`；`IsaacScanConfig.safety_filter_enabled` 默认 True 已在六入口接线。
5. **发现量预测/校准链路在跑**：`source_calibration_factor` 从 1.0 收敛到 0.10–0.27，`source_calibration_demoted` 在 COARSE 后置真；`predicted_new_surface_voxels`、`prediction_error`、`fallback_*` 均已落进 `step_log`（此前全为 null）。
6. **P0-1/P0-2 已生效**：本次运行 FINE 阶段 standoff 实测 0.30/0.31 m（旧口径 0.43/0.61），即相对化生效；语义角色词表与场景 `/World/Target` 改动已由 1799 条测试覆盖。

### §13.2 没修好、且本次实测暴露的问题

**A. chair 覆盖率没有变好，反而更差**（这是硬事实，不是解释）：

```
matched cumulative API calls      @0       @1       @3       @6      @12
修复前 H_gpt6                   0.6271   0.8706   0.8958   0.8958   0.8958
gfix4 (13 步)                   0.5944   0.7452   0.7981   0.7991   0.7991
gfix5 (20 步，额度中断)          0.5946   0.5946   0.5950   0.5950   0.6675
```

**B. 机制（可测，不是猜）**：第一步的选择变了。修复前第一个决策是
`gc_pool_m2b1_t9_high_r1.45_a01_d+0.26`，实测 **+812** 个表面体素；gfix4/gfix5 第一个决策是
`gc_pool_m2b1_overview_a00_d-0.12`，实测 **+197**。两者的排序输入（step 0 候选池原文）：

| 候选 | `surface_voxels` | `free_unknown_voxels` | `total` | 实测新增 |
|---|---|---|---|---|
| `overview_a00_d-0.12` | 639 | **2623** | 3735.9 | 197 |
| `t9_high_r1.45_a01_d+0.26` | **703** | 502 | 3596.1 | 812 |

"看见更多未知空间"把远处全景顶到了第一位，而它的真实产出只有 1/4。`free_unknown_weight` 即便设为 0.05，`total` 里该分量仍是 2623 量级——**未知空间收益仍在主导排序**。同类证据：gfix5 第 8 步之后逐帧新增 `141,100,99,14,5,0,302,1,8,0,91,0,0,56`，即扫描在 8 步后已饱和却继续花额度。

**C. n=1 无法给配置排序**：同一配置（gfix4 vs gfix5 只差安全否决补丁）在 chair 上给出 0.799 / 0.695，差 10 pp；与修复前差 10–20 pp。chair 这一格的单次方差已经大于任何修复效应。

**D. 额度成本**：一次 chair 全跑要 15 次调用 ≈ 0.5–1 个 5 小时窗口；且本会话自身若走同一 Codex 账号会共享额度。

### §13.3 下一步（按证据排序）

1. **修排序，而不是修阈值**：把 `free_unknown` 从 `total` 的排序键里降级（只做 tie-breaker 或硬上限），并用"已校准的发现量"参与排序（现在校准只用于按来源降权，同源内部不重排）。
2. **chair 跑 3 次同配置**建立方差，再谈任何"提升 X pp"。
3. **额度节流**：把 `--wall-clock-budget-s` 降到 1800 或给 `--max-api-calls`（待加），避免饱和后继续烧窗口。

## §14 排序不变量修复（2026-11-29 02:20，离线验证，未跑真实 episode）

§13.2 的机制追到源码后是两个**通用**缺陷，都已修：

| 缺陷 | 证据 | 修法 | 位置 |
|---|---|---|---|
| 发现量项无上界，独占排序键 81% | chair `overview` 候选承诺 1514、实测 197（7.7×），其 `total=3735.9` 中 `2×1514=3028` 占 81%；被它压过的 `t9_high` 承诺 703、实测 812 | 发现量项套用与 free-unknown 相同的可信上界 `min(new, 2×surface+100)`，新增 `discovery_cap_ratio/floor` | `agent_harness/candidates.py`（gain 组装处） |
| 账本只按 `source` 计量，族内永远无法被降权 | chair 全部 legacy 池候选同属 `source=legacy_m2b1_pool`，`factor` 对它们一律相同 → `overview` 家族再怎么高估也不会被 demote | 账本键改为 `source|pool_family`（`_calibration_key`），记录与排序两处一致 | `agent_harness/scan_loop_v2.py::_calibration_key` + `_apply_source_calibration` |

测试：`tests/test_m5_gain_family_cap.py` 3 条（族内降权不波及兄弟族、上界不改动诚实承诺、键分离），`tests/test_m3_2_batch2_candidates.py` 公式断言同步到带上界的契约。全量 **1802 tests OK**。

**未验证**：这两条改动**尚未跑过真实 episode**；chair 上能否把第一步从 `overview` 换回高产出的视角，需要一次 A/B。

### §14.1 仍未修的缺陷（都是通用问题，不是调参）

1. `CandidatePool.best()` 用原始 `predicted_total_gain`，而池内排序用的是 `total × quality_prior`——同一套候选存在两种排序口径，`best_candidate_gain` 因此不等于策略实际看到的排序键。
2. `min_surface_voxels = 800` 是绝对值：对 1,129 体素的 mug 等于要求 71%（audit P1）。
3. `use_legacy_view_pool = True` 仍是默认（audit P0-3）：飞机工作单元时代的候选池仍是每个物体的主力，chair 上 54.6 体素/次 vs 自研区域生成 4.0。
4. `region_profile: fuselage` 仍是配置默认（audit P0-4）。
5. coarse 的 `captures` 把 FINE 阶段采集也计入 → 超过 12 后 `coarse_budget_exhausted` 永久成立，提示词持续误导。
6. 物体真实变长会翻转 `ready` 并触发一次 `FINE -> EXPAND_COARSE`（浪费约 3 步）。
7. 没有 `--max-api-calls`：饱和后仍继续烧额度（gfix5 后 8 步只换来 0.03 覆盖率，占了 1/3 窗口）。

### §14.2 明确不是缺陷的东西（避免把调参当 bug）

- 发现量预测是"视锥内未知壳层体素"的**上界**，天然高估——上界 + 账本是正确的护栏，改预测器本身属研究内容。
- `k=0.30`、`free_unknown_weight=0.05`、闸门 0.55/0.85 等阈值未标定，属实验变量。
- mug 的 ≈0.91 上限是几何事实（一帧已覆盖 137% 物体长度）。
- n=1 的单格方差大于任何修复效应。

## 15. 2026-11-29 第二批：定位清单与"已修/未修"划分

本轮（未跑 Isaac、未调 API）只动代码与测试。用户约束：**先定位、全部修复、不要陷入无止境修复**。

### 15.1 已修（7 项，含本轮新增 4 项）

| # | 缺陷 | 证据 | 改动 |
|---|---|---|---|
| 1 | 发现量项无上界，独占排序键 81% | `total = 2.0×1514 + 639 + 0.05×1378 = 3735.9`，实际只 +197 | `candidates.py`：`discovery_cap_ratio=2.0`、`discovery_cap_floor=100.0`，按 free-unknown 同款上限钳制 |
| 2 | 校准账本按 `source` 聚合，家族级误差无法降权 | `gc_pool_m2b1_*` 的 overview 家族长期高估仍被选 | `scan_loop_v2.py::_calibration_key` = `source|family`，记录与施加同键 |
| 3 | `CandidatePool.best()` 用原始 gain，池内排序用 `total×quality_prior` | 两处排序键不一致，会报一个 chooser 根本不会选的"最优" | `best()` 改用 `_ranking_value` 为主键 |
| 4 | 粗扫"采集数"把 FINE 阶段也算进 12 上限 → `coarse_budget_exhausted` 永久成立 | reach_fix24 记录 25–48 全卡死 | `_coarse_captures` 只在 COARSE 阶段自增 |
| 5 | 物体真实变大被当作"extent 不稳定"，ready 由 True 翻 False，多花一轮 | 1.515→1.738 m | 只有**收缩**才计不稳定 |
| 6 | 无模型调用预算（饱和后继续烧额度） | gfix5 后 20 步只涨 0.03 | `LoopConfigV2.max_api_calls` + `STOP_API_BUDGET` + `--max-api-calls` |
| 7 | `min_surface_voxels=800` 是绝对量，mug 需 71% 才可达 | 3,319 / 1,129 / 3,186 三个物体 | 降为 200.0（平凡性护栏），覆盖率由四项相对指标承担 |

附带：`region_profile` 默认 `fuselage` → `generic`（`agent_harness/config.py:53,80`、`configs/m3_agent.yaml:27`），去掉"物体一定是机身"的形状假设；旧 run 的 yaml 值不变，历史可复现。

### 15.2 未修（有意保留，不是遗漏）

- **`use_legacy_view_pool=True` 默认不变**：关掉它是**实验变量**，不是 bug。消融开关已存在——`--pool-share 0` 即完全关闭 legacy 种子（`candidates.py:692` `legacy_enabled = use_legacy_view_pool and share_requested > 0`）。
- standoff 的 `k=0.30`、`free_unknown_weight=0.05`、闸门阈值：**未标定**，需要真实轨迹标定，不是改代码能解决的。
- 发现量预测器上界（高估 5–250×）：结构性上无法在线消除（UNKNOWN 不透明），已用上限钳制 + 家族账本兜底。
- mug ≈0.91 天花板：几何决定（一帧已覆盖 137%），两臂同受限。
- n=1、单一位姿：实验债。

### 15.3 测试

`Ran 1803 tests in 123.9s → OK`（本轮新增 `tests/test_m5_api_budget.py` 2 例；`tests/test_m5_gain_family_cap.py` 3 例；`test_completion_gate_v2` 的 800 边界改写为 200；`test_agent_harness_integration` 的默认 profile 断言改为 generic）。

## 16. 2026-11-29 复核跑：排序修复没有把 chair 拉回来（诚实的否定结果）

四次 chair + DeepSeek 复核（每次 2400 s 墙钟、`--max-api-calls 24`，全部无 GPT-6 额度消耗）：

| run | 结局 | 步数 | API | 新增表面体素 | R@2cm |
|---|---|---|---|---|---|
| `rankfix` | `STOP_UNCERTAIN safety_gate:robot_state_degraded` | 4 | 0 | 2,090 | — |
| `rankfix2` | 同上 | 4 | 0 | 2,090 | — |
| `rankfix3` | 同上 | 4 | 0 | 2,090 | — |
| `rankfix4` | `STOP_UNCERTAIN validator rejected all attempts` | 15 | 12 | 2,671 | **0.6789** |

三次同点崩溃的根因是**两个安全门缺陷**（已修，见 16.1）；第四条能跑进 FINE 并跑满 12 次调用，但仍然**远低于 gfix2 的 0.9371**。

### 16.1 本轮修掉的两个门缺陷（都是我自己 2026-11-28 引入的）

1. **否决检测读错了键**：`_safety_vetoed_without_motion` 只读 `last_execution`，而快照契约字段是 `last_execution_result`（实测该快照 `last_execution = {}`）。修法：两个键都读，并接受 `failure_reason = "view_safety_rejected:*"` 这一路信号。
2. **一次失败动作就把 episode 判死**：一次 `view_safety_rejected` 之后四段变换自检差 0.0127 m（容差 1e-6），`consistency.ok=False` 被当成 `robot_state_degraded`。修法：新增 `_failed_action_with_small_delta`（失败动作 + 偏差 ≤ `INCONSISTENCY_AFTER_FAILURE_M = 0.05` m → 视为陈旧缓存，记 `pose_inconsistent_after_failed_action`，该帧本就不会被融合），并由 loop 传入 `last_action_failed`（快照本身不带执行记录）。>5 cm 的偏差仍然停。

测试：`tests/test_m3_2_r3_motion_safety.py` 7 例（含真实键名、纯 reason 串、loop 传标志、大偏差仍停）。全量 `Ran 1808 tests … OK`。

### 16.2 排序修复**没有**恢复 chair：否定结果

`rankfix4` 的 matched-call 曲线：@0 **0.6750** → @8 **0.6789** → @12 0.6789（final）。

含义很硬：**无模型的粗扫阶段已经拿到 0.675，FINE 阶段 12 次调用只加了 0.004**。对比 gfix2（修复前）@16 时 FINE 贡献 +19 pp。也就是说现在 FINE 阶段基本在挑无用视角，而不是排序键被高估项带偏——排序上限钳制是必要条件但**不是充分条件**。

同一次运行里还有一条直接证据：15 次动作里 **5 次 `execution_failed`，全部是 `view_safety_rejected:view_blocked_by_surface`**（步骤 3/4/10/12/14），即安全门认为这些视角被表面挡住。这与 gfix2 时"0 次安全拒绝"形成对比。

### 16.3 两个互斥假设（都指向我 2026-11-28 的改动，但需要一次 A/B 才能分离）

- **H1：standoff 相对化过头**（P0-2）。`--standoff-relative-k 0.30` 让 chair 的 standoff = `0.30×0.82 ≈ 0.25 → clamp 0.30 m`，而 gfix2 用的是绝对列表 0.45/0.60/0.75。0.30 m 在 58.7° FoV 下只覆盖 0.34 m（chair 长 0.82 m 的 41%），且极易被表面挡住 —— 与"5 次 view_blocked_by_surface"完全吻合。
- **H2：发现量上限钳得过狠**。`discovery_cap_ratio=2.0` 后，池里所有候选的排序键被压到相近区间，区别被抹平，FINE 选点趋于随机。

分离实验（各一次，约 6 分钟 / 10 次调用）：
1. `--standoff-relative-k 0`（回到绝对 standoff 列表，其余全用新代码）→ 若 R@2 回到 ~0.9，则 H1 成立。
2. 若 1 无效，再 `--discovery-weight 0`（关掉发现量项）→ 若回升，则 H2 成立。

在结论出来之前不再改代码。
