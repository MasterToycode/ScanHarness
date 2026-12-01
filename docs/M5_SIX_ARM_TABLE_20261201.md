# M5 六格对照：H（DeepSeek harness）vs D（VLM 直控）

> 对象 `aircraft_full`（NASA X-57，1.6×，翼展 2.71 m，支架架空，机腹 0.45 m），初始位姿 `p0`（spawn 1.35, 0, 180°），场景/相机/运动原语/地图分辨率/GT 完全一致。
> 每格 **n = 1**。这是 pilot 表，不是论文主表；所有数字都能从 `runs/m5_v2/` 与 `runs/m5_v2/_logs/` 逐项复核。
> 评分器：`scripts/evaluate_clouds.py`，ruler `m5.eval.clouds.1`（GT 单源、seed 0、8000 采样、2 cm 与 1%L 双阈值、5 mm 体素），GT = 场景网格同一份 OBJ。

## 0. 结论

1. **H 臂在每个采集数上都更完整**：同等采集数下 R@2cm 比 D 高 5.1–11.8 pp，最终 0.9551 vs 0.9041。
2. **D 臂的局部几何更准**：Chamfer 6.22 mm vs 10.24 mm、P@2cm 0.993 vs 0.889；把 D 的原始点吸附到同一 2 cm 网格后 Chamfer 只变到 6.40 mm，说明这不是"原始点更密"的假象，而是 H 的融合体素中心本身有量化误差。
3. **D 臂的失败模式是自毁**：三格里两格以 `STOP_EXECUTION_FAILURE` 结束（第 14 步、第 52 步），最后失败原因都是 `view_safety_rejected:camera_too_close` —— 没有可行性模型，只能反复选到过近视角直到连续失败预算耗尽。
4. **门是唯一自己停下的**：H·GPT-6.1-sol 在 42 次调用后由 `STOP_NO_PROGRESS` 主动结束（修门之前同模型同场景跑到 125 决策 / 102 调用，召回只多 0.1 pp）。
5. 物理违规是**两臂都有**的：H·GPT-6 两步前臂擦入（4.8–5.5 cm），D·GPT-6 两步肩部穿入（9.1 cm），D·GPT-6.1-sol 一步前臂（4.6 cm）。不是单臂缺陷，也不能当卖点。

## 1. 主表

| 格 | 终止 | 步 | 调用 | R@2cm | P@2cm | F1 | R@1%L | Chamfer mm | 物理违规步 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H · DeepSeek | STOP_BUDGET（wall 3000 s） | 52 | 48 | 0.9571 | 0.8262 | 0.8869 | 0.9855 | 10.99 | 0 |
| H · GPT-6 | STOP_QUOTA | 33 | 27 | 0.9583 | 0.8716 | 0.9129 | 0.9856 | 10.38 | 2（前臂 4.8 / 5.5 cm） |
| H · GPT-6.1-sol | **STOP_NO_PROGRESS（门）** | 45 | 42 | 0.9551 | 0.8889 | 0.9208 | 0.9848 | 10.24 | 0 |
| D · DeepSeek | STOP_EXECUTION_FAILURE | 14 | 14 | 0.6736 | 0.9917 | 0.8023 | 0.8206 | 15.89 | 0 |
| D · GPT-6 | STOP_BUDGET（wall 3000 s） | 34 | 33 | 0.8618 | 0.9924 | 0.9225 | 0.9701 | 6.80 | 2（肩 9.06 / 9.09 cm） |
| D · GPT-6.1-sol | STOP_EXECUTION_FAILURE | 52 | 52 | 0.9041 | 0.9928 | 0.9464 | 0.9698 | 6.22 | 1（前臂 4.59 cm） |

来源：H·DeepSeek `H_deepseek_smoke2_scores.json`；H·GPT-6 `H_gpt6_gate1_scores.json`；H·GPT-6.1-sol `H_gpt61sol_gate4_cloud_scores.json`；D·DeepSeek `D_deepseek_cloud_scores.json`；D·GPT-6 `D_gpt6_cloud_scores.json`；D·GPT-6.1-sol `D_gpt61sol_final.json`。物理列来自 `runs/m5_v2/_logs/clearance_audit_20261130.json` 与各 episode 的 `physics_summary.json`（5 mm eps 口径；低于 eps 的擦碰记 0）。

## 2. 同采集数对比（H·GPT-6.1-sol vs D·GPT-6.1-sol）

| 采集序号 | 0 | 10 | 20 | 30 | 40 | 末次（H 45 / D 52） |
|---|---:|---:|---:|---:|---:|---:|
| H R@2cm | 0.2715 | 0.8039 | 0.9275 | 0.9525 | 0.9540 | **0.9551** |
| D R@2cm | 0.1534 | 0.7248 | 0.8691 | 0.8819 | 0.8985 | **0.9041** |
| 差值（H−D，pp） | +11.8 | +7.9 | +5.8 | +7.1 | +5.6 | +5.1 |

D 在 50 次采集后基本平台化（0.8985 → 0.9041），H 在 30 次采集时已到 0.9525。H 用 42 次调用拿到 0.9551；D 用 52 次调用拿到 0.9041。

## 3. 为什么 D 的 Chamfer 更好而召回更差

- H 的云是**融合体素中心**（2 cm 网格，末帧约 1.3 万点），量化误差上限约 1.7 cm，中位约 1 cm —— 这正是 H Chamfer 10.2 mm 的主要来源，不是重建偏差。
- D 的云是**未经体素化的原始累积点**（末帧 105 万点），局部精度高、但覆盖不全：`map_estimated_coverage` 0.741，最终 R@2cm 0.9041。
- 敏感性控制：把 D 的末帧点吸附到同一个 2 cm 网格（`--snap-clouds`），R 0.9041→0.9062、Chamfer 6.22→6.40 mm、P 0.9928→0.9921 —— 变化不足以解释 4 mm 的 Chamfer 差距，因此"点更密"不是唯一原因，D 确实在已观测区域更贴合 GT。

## 4. 终止语义（不能混用）

- `STOP_QUOTA` / `STOP_BUDGET`：外部截断，召回是**下界**，不是收敛。
- `STOP_NO_PROGRESS`：门判停，`allowed=true` 但 `completed=false`，只表示"继续拍没有新增表面"，不是完成。
- `STOP_EXECUTION_FAILURE`：连续失败预算耗尽，是策略自身的失败，不是预算问题。
- 只有 H·GPT-6.1-sol 这一格是策略/门自己结束的；其余五格都是外部或失败终止。

## 5. 诚实边界

1. n = 1，每格一次；模型是 2026-11-30 的快照，结论不外推到其他快照。
2. D 臂的 `--wall-clock-budget-s` 在 6.1 那一格是 15000 s 的 watchdog（3000 s 会在 ~18 步截断，等于削能力），实际 4,021 s 自己死于执行失败，未触及 watchdog。
3. D 臂 52 步时召回仍在缓升（0.8985→0.9041），若它不崩可能还会涨；H 在同一采集数是 0.955。
4. H 的 Chamfer 受融合分辨率限制，若要和 D 比精度，正确口径是"同一网格上的双向距离"，不是"谁的云更密"。
5. 物理违规步数按 5 mm eps 统计，低于该值的擦碰记 0（H·DeepSeek 有 3 步 3 mm 级擦碰）。

## 6. 复现

```powershell
# H 臂（门 + 3 张图 → 2 张图之后的版本）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_live_scan.py --gui `
  --episode-root runs/m5_v2 --policy generic_c2f --thinking off --no-tools --images `
  --max-steps 0 --generic-spatial --generic-cell-m 0.10 --generic-max-cells 6 `
  --generic-direction-count 12 --completion-v2-mode enforce `
  --completion-v2-config configs/completion_gate_v2_main.json `
  --wall-clock-budget-s 12000 --max-api-calls 120 `
  --object-id aircraft_full --init-pose-id p0 --condition H_gpt61sol `
  --scene-usd assets/aircraft_full/aircraft_full_scene.usd `
  --api-model codex/gpt-6.1-sol --api-base-url http://127.0.0.1:3425/v1 `
  --spawn-x 1.35 --spawn-y 0.0 --spawn-yaw-deg 180.0 `
  --map-bounds-lo-m -2.9 -2.5 -0.2 --map-bounds-hi-m 2.9 2.5 1.6 `
  --label m5_H_gpt61sol_aircraft_full_p0_gate4

# D 臂（无 harness）
& D:\isaac\sim62\Scripts\python.exe scripts\run_direct_scan.py `
  --label m5_D_gpt61sol_aircraft_full_p0_r2 --episode-root runs/m5_v2 `
  --max-steps 0 --wall-clock-budget-s 15000 `
  --scene-usd assets/aircraft_full/aircraft_full_scene.usd `
  --object-id aircraft_full --init-pose-id p0 --condition D_gpt61sol `
  --api-model codex/gpt-6.1-sol --api-base-url http://127.0.0.1:3425/v1 `
  --max-tokens 2000 --images `
  --spawn-x 1.35 --spawn-y 0.0 --spawn-yaw-deg 180.0 `
  --map-bounds-lo-m -2.9 -2.5 -0.2 --map-bounds-hi-m 2.9 2.5 1.6

# 评分（GT 只在这里读）
& D:\isaac\sim62\Scripts\python.exe scripts\evaluate_clouds.py `
  --episode runs/m5_v2/<episode> --object-id aircraft_full `
  --out runs/m5_v2/_logs/<name>.json
```

网关：`D:\tools\magpie\magpie.exe serve`（`codex/*` 走 ChatGPT 订阅，`http://127.0.0.1:3425/v1`）。它不在时 D 臂第一步就会以 `URLError: WinError 10061` 结束，务必先确认 `GET /v1/models` 有目标模型。

## 附：Chamfer 两方向分解（为何主表不再采用）

`Chamfer-L1 = 0.5 × (面→点 + 点→面)`，两项量纲相同但含义不同：

- **面→点**：8000 个 GT 表面采样点到最近重建点的平均距离（完整性方向，但按“最近点”计，不是覆盖率）
- **点→面**：重建点到最近 GT 三角面的平均距离（精度方向，对点云密度敏感）

| 臂 | 面→点 (mm) | 点→面 (mm) | Chamfer (mm) |
|---|---|---|---|
| H·DeepSeek | 10.90 | 11.08 | 10.99 |
| H·GPT-6 | 10.97 | 8.68 | 9.83 |
| H·GPT-6.1-sol | 10.92 | 9.61 | 10.27 |
| D·DeepSeek | 28.67 | 3.13 | 15.90 |
| D·GPT-6 | 8.73 | 4.77 | 6.75 |
| D·GPT-6.1-sol | 7.55 | 4.86 | 6.20 |

复算脚本：`_scratch/chamfer_terms.py`（GT 8000 点、seed 0；点云按 8000 点抽样后取精确三角面距离）。原始值见 `runs/m5_v2/_logs/six_arm_chamfer_terms.json`。

**结论**：直控组的 Chamfer 优势主要来自“点→面”一项（百万点密度），而它的覆盖率更低（90.4% 对 95.5%）却仍在“面→点”一项更低（7.55 对 10.92 mm），
因为该项是最近距离均值、不是覆盖率比例。故 Chamfer 不用于跨表示比较；主表使用 R@2cm / R@1%L / P@2cm / F1。
