# configs/completion_gate_v2_main.json —— 预注册主协议

当前冻结时间：2026-11-30（停规则重标定轮，见文末「2026-11-30 修订：停规则重标定」）
当前 sha256：`64d3c2abbe6ffdbe1e3e4083872e6a5d8451317216a83a5e57396c2ae1868a10`
注册位置：`scripts/run_m4_2_live_scan.py` 的 `PREREGISTERED_COMPLETION_V2_CONFIG_SHA256`
历史 sha：2026-11-27 `0c8d54c6…` → 2026-11-29（min_surface_voxels 800→200）`52b8828e…` → 2026-11-29（停止门语义重建）`6aab3465…` → 2026-11-30（首版重标定）`be795c1d…` → 当前 `64d3c2ab…`。每次修订都在文末留一节，历史 run 用当时的 sha 复核，不改写。

## 这份配置是什么

2026-11-29 之前它与 `CompletionGateV2Config` 的代码默认值逐字段相同；**2026-11-30 重标定后不再相同**：config 用的是标定值（如 `max_frontier_shrink_fraction=0.115`、`best_gain_relative_fraction=0.0765`、`no_progress_window=4`），而 dataclass 默认值仍是代码里那组 a-priori 阈值（`frontier=0.05` 等）。**权威值是这份 config**，运行时以 `--completion-v2-config` 传入的为准；比较二者差异用 `load_completion_gate_v2(...).as_dict()`。

## 为什么现在才注册

修复前 `high_value_unobserved_count` 恒 0、`region_coverage_fraction` 恒 1.0，阈值形同虚设；`configs/completion_gate_v2_saturated.json` 是当时为了让 real4 通过而事后放宽的（12 项放宽 / 2 项收紧，详见 `COMPLETION_GATE_V2_SATURATED_NOTE.md`），文件名带 `saturated`，永远只能是 `exploratory`。

## 预期结果（先写下来，避免事后解读）

按修复后口径，real4 在**同一份快照**上：

- 默认（= 本文件）：`directional_coverage 0.3738 < 0.55`、`band x0 0.3511 < 0.45`、`high_value_unobserved 11 > 2`、`region_coverage 0.7963 < 0.85` → 4 项不达标；
- saturated：仅 `high_value_unobserved 11 > 8` 不达标。

因此用本配置跑 24 步，**预期不出现 `STOP_COMPLETE`**，而是逐轮 V2 拒绝 + 预算/无可行候选终止。出现 `STOP_COMPLETE` 反而是需要解释的异常（要么这次真的扫到位了，要么某处又出现了恒真判据）。

> **2026-11-29 注**：上面这段预期属于「directional/band/region 仍为硬否决」的旧语义。停止门重建后三项降级为 `non_veto:` 诊断，预期随之失效，以文末修订节为准。

## 不允许的用法

- 不许为了让某次运行出现 `STOP_COMPLETE` 而修改本文件（改了 sha256 就变成 exploratory，这是设计上的防呆）。
- 需要更松的阈值做对照，用 `--completion-v2-config configs/completion_gate_v2_saturated.json` 并如实标注 exploratory；或直接用离线重放，不要动本文件。

## 2026-11-29 修订：`min_surface_voxels` 800 → 200

- 原因：800 是按 3,319 体素的 S3 机身定的（24%），对 1,129 体素的 mug 等于要求 **71%**，小物体在完成判定上永远不可达；而这个量与覆盖率无关，只是"地图非空"的平凡性护栏。
- 覆盖率由 `max_undone` / `min_directional_coverage` / `min_band_coverage` / `min_region_coverage` 四项**相对**指标承担，不受本次改动影响。
- 200 = 机身 6% / chair 6% / mug 18%，仍是"扫到东西了"的下界。
- 伴随更新：`configs/completion_gate_v2_main.json` 已同步，`PREREGISTERED_COMPLETION_V2_CONFIG_SHA256` 改为
  `52b8828eb4b7f6d7804ec9956059e75d5c5eb4b59261ba0a3f834afdd99e4580`。此前用旧 sha 跑过的 run 仍可用旧 sha 复核（历史不改写）。

## 2026-11-29 修订：停止门语义重建（Batch 4）

触发原因：审计确认三项判据的**分母不可达**，不是「这次扫得不够好」——

- `directional_coverage 0.55`：分母含从未可见的背面方向，单侧扫描物理上限≈0.50 → 恒假；
- `min_band_coverage 0.45`：`_band_coverage` 分的是 X 向表面**质量分布**，不是完整性 → 与「扫全了没有」无关；
- `min_region_coverage 0.85`：分母含 OBB 内部的自由空气格 → 与表面覆盖率不同尺度。

同时两处口径错误：`recent_failure_count` 读全 episode 累计（一次早期小失败永久卡门）；budget 只读 task_state，不读循环写在 metadata 的 `budget_exhausted`。

改动（其余 23 项字段未动）：

1. 上述三项改为 `non_veto:*` 诊断，仍写进 evidence/reasons，但不再单独否决；`strict_coverage_gate: true` 可一键回到旧硬判（离线审计用）。
2. 仍硬判：`surface_voxel_count`、`max_undone`、`high_value_unobserved`、hypothesis/underside。
3. `failure_window_steps: 5`，只数决策步前 5 步内；步数未知时退化为总数并记 `failure_window_degraded:*`。
4. budget 追加读 `metadata.budget_exhausted`；预算耗尽永远是 `STOP_BUDGET`，不是完成。
5. 新增 `STOP_SATURATED`：有活但增益不再动时的**停止信号**，`allowed=True` 但永不等于 COMPLETE（reason 固定带 `saturated_not_completion`）；要求 `surface_voxel_count >= min_surface_voxels`（空地图没有「饱和」）。
6. 优先级：`STOP_BUDGET > STOP_EXECUTION_FAILURE > UNCERTAIN > COMPLETE > STOP_SATURATED > BLOCKED > INCOMPLETE`。

新 sha256 = `6aab3465f4eae43975aba1f1e7b1f18f84a6e8708e8c1c858490677779bc89e4`，已同步 `PREREGISTERED_COMPLETION_V2_CONFIG_SHA256`。

**必须如实写进论文口径的风险**：降级后默认门比旧门松，能在「浅但自洽」的重建上给 COMPLETE（例：surface 250 > 200、undone 低、high_value 0）。它现在是**停止权威**，不是完整性证明。真正衡量重建好坏的是离线 GT 指标（R@2cm / R@1%L / F1 / Chamfer），门的职责只是「别再拍了」。

## 2026-11-29 口径定案（用户拍板）：门 = 停止权威，不宣称完整性

原话：「这个（松口径）合理，因为实际工作中情况很复杂，你不可能所有物体 agent 都重建的很好。」

定案内容，写进实验协议与论文：

1. **门只回答「这轮还要不要继续拍」**，不回答「重建得好不好」。好不好由离线 GT 指标给（R@2cm / R@1%L / F1 / Chamfer-L1），两者不得混写。
2. 一个 episode 的结束原因是一等公民结果，必须分开报：`COMPLETE`（判为做完）、`STOP_SATURATED`（够了但未完成）、`STOP_BUDGET` / `STOP_EXECUTION_FAILURE`（外框截断，不算完成）、`BLOCKED`（无可达候选）。主表禁止只报「步数」不报结束原因。
3. 「无法对所有物体都重建到同一水准」是**预期现象**，不是失败：物体不同（薄壁、内腔、自遮挡）会有系统性不同的可达覆盖上限。因此**不允许**为了把某个物体的 COMPLETE 率拉上去而调阈值或加物体特化分支；要解释差异只能指向几何/可达性机制。
4. `strict_coverage_gate` 只作离线审计与消融开关，不进主表默认口径。
5. 报告里出现「完成」二字必须标注是哪种结束状态；`STOP_SATURATED` 的 run 不得计入「完成率」分子。

## 2026-11-30 修订：停规则重标定（绝对量退出决策路径）

**为什么改**：2026-11-29 那版仍有四条**绝对**判据，它们在 aircraft_full 上结构上不可达，门从未放行，episode 全靠 wall-clock / 额度截断。gate1b 的 126 份门报告里 `best_gain_above_max` 出现 124 次；步 70 之后 54 步只涨 +0.05 pp 召回。

**改了什么**（常数全部无量纲或来自传感器尺度，见 `docs/M5_STOP_RULE_CALIBRATION_20261130.md` §3）：

1. `best_gain` 改为**相对本跑首窗自身基线**的比例（`best_gain_relative_fraction=0.0765`, `best_gain_baseline_window=3`），绝对 `max_best_gain=40` 仅在快照缺 frontier 字段时作 legacy 回退（`reason=legacy_absolute_fallback`）。
2. `growth` 改为**未解析前沿收缩**（`max_frontier_shrink_fraction=0.115`, `growth_window_steps=2`）；绝对 `max_recent_growth=40` 同样只作回退。0.115 取自核心平台 `[0.05, 0.18]` 的中点（0.05 是平台下边界、不是中点；两者停步完全相同，取中点只为不在边界上）。
3. `cross_view_residual` 0.03 → **0.045 m** = 0.02 m 体素边长 + 0.025 m 实测位姿漂移地板（传感器尺度，非拟合）。
4. 新增 **`STOP_NO_PROGRESS`**：连续 `no_progress_window=4` 步新增 < `no_progress_fraction=0.02` × 自身首窗中位数、且前沿不收缩 → 放行。它表示「扫描器自身产出枯竭」，**永不等于完成**，也不计入完成率分子。
   - 该通道**不以** raw `undone ≤ max_undone` 为前提（2026-11-30 补修）：实测把 gate1b 的 `undone` 钉成 0.31/0.45/0.60/0.80 重放，旧实现三路全部永不停——永久自遮挡超过 25% 的物体会重新退化成「只靠外部预算截断」。现在 `undone` 只写进 reasons（`no_progress_undone_left:x.xxx`），不参与否决；`COMPLETE` 仍保留硬 `max_undone`，因为停下不等于做完。
5. `undone`：当区域表带可达性证据时，若不可达曲面是唯一未完成原因，降级为 `non_veto:undone_unreachable_only`，不再否决。
6. 预测折扣：某来源最近 `prediction_discount_window=5` 步「预测/实际 > `prediction_discount_ratio=10`」时，该来源的增益只按实测打折后参与判据（不缩增益本身，避免把有效视角误杀）。

**离线重放（首个 `allowed=True` 即停，8 格；召回保留 = 停步召回 / 最终召回）**

| episode | 步数 | 停步 | 召回保留 |
|---|---|---|---|
| aircraft_full smoke2 | 58 | 44（NO_PROGRESS） | 0.9973 |
| aircraft_full gate1 | 43 | 40（SATURATED） | 0.9997 |
| aircraft_full gate1b | 126 | 74（NO_PROGRESS） | 0.9995 |
| aircraft_s3 r2 | 46 | 29（SATURATED） | 0.9989 |
| mug r2 | 53 | 17（SATURATED） | 0.9948 |
| chair gfix2 | 75 | 38（NO_PROGRESS） | 0.9949 |
| chair r2 | 62 | 27（SATURATED） | **0.9878（不达标，如实保留）** |
| chair p0 r2（4 快照） | 4 | — | 不可判（覆盖不足） |

**已知边界（写进报告，不许隐去）**

- `chair r2` 那格停在 27 步、召回保留 98.78% < 99%：之后每步只 0–14 体素、34 次调用只买 +0.45 pp，与 99% 口径冲突。保留该行并标"不达标"，不用同物体另一格顶替。
- `no_progress_window` 是唯一对 ±20% 敏感的常数（时间轴，不是物体尺度）：窗口 4→3 时 gate1b 从 74 提前到 **55**、召回保留跌到 **98.14%**（跌破 99% 口径）；4→5 时到 93。窗口 2 是 51/98.13%，窗口 6 让 smoke2 永不停。选择 4 的理由是：它是唯一同时满足「每格都停 + ≥99%」且不延后 19 步的取值；窗口 3 被**明确否决**（不达 99%），不是没试过。该常数只用于「扫描器产出枯竭」的粗停，不用于宣称精确饱和时刻。
- `undone` 的**分母**仍是 raw；可达性只作用于"纯不可达则降级"，不改分母。这是有意的保守，避免把"没拍到"误报成"拍不到"。
- 预注册 sha 已随之更新为 `64d3c2abbe6ffdbe1e3e4083872e6a5d8451317216a83a5e57396c2ae1868a10`（前沿常数移到平台中点 0.115 后重算；更早两版为 `be795c1d…` = 首版重标定、`6aab3465…` = 2026-11-29 轮、`52b8828e…` = 更早）。旧 run 用旧 sha 复核，`protocol_status` 保持 `exploratory`。
