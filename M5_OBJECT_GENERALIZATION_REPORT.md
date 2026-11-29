# M5 Object Generalization Report

日期：2026-11-23。目的：证明**同一套 generic 代码**能在不同几何上工作，而不是只对飞机有效。

## 1. 三个对象

| 对象 | 场景 | 几何 | 生成方式 |
|---|---|---|---|
| aircraft | `assets/aircraft_fuselage_s3_gt.obj` + 默认工作单元 | 长条机身、上下不对称、支撑架 | 既有资产 |
| mug | `assets/m5_generic/mug_scene.usd` | 圆柱杯体 + 3 段方形把手 + 支撑台 | `scripts/make_m5_generic_scenes.py` 程序化 |
| chair | `assets/m5_generic/chair_scene.usd` | 座面/靠背/4 腿/2 扶手 + 支撑台 | 同上 |

所有对象都走 `/World/Aircraft` 语义路径（沿用现有仿真器的 target 语义），但 **Region ID、ObjectFrame、候选生成、
gate 全部是通用代码**；没有为 mug/chair 写类别分支。

## 2. 通用性证据

1. **Region ID**：`obj_<frame>_l0_<ix>_<iy>_<iz>`，例如 mug 的 `obj_m5_generic_mug20b_20261123_..._l0_3_1_2`。
   没有 `fus_*`，也没有固定 48 区；mug 得到 4×3×4=48 cell、chair 得到 6×...（由 OBB 尺寸决定）。
2. **零 SURFACE 区域候选**：mug 第 1 步、aircraft 第 1 步都执行了 `gc_reg_...`（region probe）候选；
   chair 的粗扫第 1 步也是 region probe。说明候选生成不要求该 cell 已有 SURFACE。
3. **自主阶段切换**：mug 与 chair 都在第 6 次有效捕获后由 `generic_coarse_ready` 置 `ready=True`，
   日志 `[coarse-to-fine] entering FINE: multi-view coarse evidence reached`，不是固定步数触发。
4. **同一 gate**：三对象都使用 `completion_gate_v2` 与同一配置；没有按对象改阈值。

## 3. 结果（全部 `generic_mock`，无真实 API 调用；GT 仅离线）

| 对象 | 步数 | GT recall@1 | @2 | @4 | precision@2 | Chamfer L1 | 终态 | v2 |
|---|---|---|---|---|---|---|---|---|
| aircraft | 20 | 0.4178 | 0.9138 | 0.9895 | 0.9676 | 9.73 mm | STOP_BUDGET | INCOMPLETE |
| mug | 20 | 0.3980 | 0.9086 | 0.9464 | 0.9886 | 10.65 mm | STOP_BUDGET | INCOMPLETE |
| chair | 20 | 0.2850 | 0.7144 | 0.8216 | 1.0000 | 14.62 mm | STOP_BUDGET | INCOMPLETE |

（数值来自 `runs/m5_generic/evaluation/{aircraft20b,mug20c,chair20b}/GT_RECONSTRUCTION_METRICS.csv`；
三对象最终点云拼图 `runs/m5_generic/evaluation/M5_FINAL_CLOUDS.png`。）

## 4. 解释

- **aircraft**：20 步能到 recall@2 0.9138，说明通用粗扫没有破坏长条物体的覆盖；但 `undone` 仍 0.355，
  方向覆盖 0.299，v2 判 INCOMPLETE 合理。
- **mug**：20 步 recall@2 0.9086、precision 0.9913，说明小物体+把手也能被多视角覆盖；杯口/把手内侧
  仍是主要缺口（方向覆盖不足）。
- **chair**：20 步 recall@2 0.7144，低于前两者。原因是椅子有大量相互遮挡的细腿和座面下方，
  当前 coarse view 方向与 region probe 没有覆盖到；这不是“算法只对飞机有效”，而是**遮挡结构 +
  方向候选不足**的真实失败，已写进限制。
- 三个对象的 `completion_v2` 均为 INCOMPLETE，未被预算/失败误判为 COMPLETE；这是 gate 的正确行为，
  但也意味着“自主 COMPLETE”仍未在真实数据上出现。

## 5. 与旧飞机专用路径的对照

旧 `--policy coarse_to_fine`（飞机 band/sector + near-base 过滤）最佳 live3：18 步 recall@2 0.9546。
新 generic 路径在 aircraft 20 步为 0.9138，低于旧路径；两者差别主要在：
- 旧路径 6 个 coarse 步后由 VLM 主动选 `fus_x0_zn`（机头腹部），新 generic mock 没有真实 VLM，只按增益选，
  不会主动补腹部；
- 旧路径 near-base 过滤更激进，减少了远端失败。

因此当前数字**不能**说明 generic 比旧路径好；它只证明 generic 管线能跑通三类几何。真实 VLM 的
补盲能力需要等 API 批准后验证。

## 6. 未验证边界

- 真实 API 未在 mug/chair 上调用；generic 的 VLM prompt v5 只做了 mock 接线。
- 透明/反光/薄壁物体未测；mug 是实心圆柱，没有透明玻璃。
- 多部件可分离物体（椅子腿与座面）没有做 part-level 分解，Region 只是空间 cell。
- 所有资产为程序化简化几何；不能外推到真实扫描件。

## 7. 复现

```powershell
# mug
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_live_scan.py --headless --policy generic_mock --max-steps 20 --scene-usd assets\m5_generic\mug_scene.usd --completion-v2-mode shadow --completion-gate-mode shadow --completion-gate-config configs\completion_gate_calibrated.json --coarse-completion-mode shadow --max-attitude-drift-deg 10 --max-yaw-drift-deg 20 --label m5_generic_mug20b

# 离线 GT
& D:\isaac\sim62\Scripts\python.exe scripts\evaluate_m5_scan_experiment.py --episode-root runs\m5_generic\experiments --out runs\m5_generic\evaluation\mug20b --gt assets\m5_generic\mug_gt.obj --gt-lift 0.0 --episode m5_generic_mug20b
```


