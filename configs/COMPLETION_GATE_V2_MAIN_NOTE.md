# configs/completion_gate_v2_main.json —— 预注册主协议

冻结时间：2026-11-27（判据修复轮之后、下一次真实 API 运行之前）
sha256：`0c8d54c6210f818769c2145719be0f9c706a99388bd64397891eecda3169a7e9`
注册位置：`scripts/run_m4_2_live_scan.py` 的 `PREREGISTERED_COMPLETION_V2_CONFIG_SHA256`

## 这份配置是什么

与 `CompletionGateV2Config` 的**代码默认值逐字段相同**（已用 `load_completion_gate_v2(...).as_dict()` 对比，差异集为空）。它不是被某个 run 调出来的，是判据写进代码时的那组 a-priori 阈值。因此任何用它的 run 记录 `protocol_status = main`。

## 为什么现在才注册

修复前 `high_value_unobserved_count` 恒 0、`region_coverage_fraction` 恒 1.0，阈值形同虚设；`configs/completion_gate_v2_saturated.json` 是当时为了让 real4 通过而事后放宽的（12 项放宽 / 2 项收紧，详见 `COMPLETION_GATE_V2_SATURATED_NOTE.md`），文件名带 `saturated`，永远只能是 `exploratory`。

## 预期结果（先写下来，避免事后解读）

按修复后口径，real4 在**同一份快照**上：

- 默认（= 本文件）：`directional_coverage 0.3738 < 0.55`、`band x0 0.3511 < 0.45`、`high_value_unobserved 11 > 2`、`region_coverage 0.7963 < 0.85` → 4 项不达标；
- saturated：仅 `high_value_unobserved 11 > 8` 不达标。

因此用本配置跑 24 步，**预期不出现 `STOP_COMPLETE`**，而是逐轮 V2 拒绝 + 预算/无可行候选终止。出现 `STOP_COMPLETE` 反而是需要解释的异常（要么这次真的扫到位了，要么某处又出现了恒真判据）。

## 不允许的用法

- 不许为了让某次运行出现 `STOP_COMPLETE` 而修改本文件（改了 sha256 就变成 exploratory，这是设计上的防呆）。
- 需要更松的阈值做对照，用 `--completion-v2-config configs/completion_gate_v2_saturated.json` 并如实标注 exploratory；或直接用离线重放，不要动本文件。

## 2026-11-29 修订：`min_surface_voxels` 800 → 200

- 原因：800 是按 3,319 体素的 S3 机身定的（24%），对 1,129 体素的 mug 等于要求 **71%**，小物体在完成判定上永远不可达；而这个量与覆盖率无关，只是"地图非空"的平凡性护栏。
- 覆盖率由 `max_undone` / `min_directional_coverage` / `min_band_coverage` / `min_region_coverage` 四项**相对**指标承担，不受本次改动影响。
- 200 = 机身 6% / chair 6% / mug 18%，仍是"扫到东西了"的下界。
- 伴随更新：`configs/completion_gate_v2_main.json` 已同步，`PREREGISTERED_COMPLETION_V2_CONFIG_SHA256` 改为
  `52b8828eb4b7f6d7804ec9956059e75d5c5eb4b59261ba0a3f834afdd99e4580`。此前用旧 sha 跑过的 run 仍可用旧 sha 复核（历史不改写）。
