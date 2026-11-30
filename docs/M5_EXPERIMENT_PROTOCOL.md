# M5 跨臂对比实验协议（预注册）

> 目的：把"有 harness 的 agent 扫描"与"把 VLM 直接接进 Isaac、只给一句指令"放在同一张成本-覆盖曲线上比较。
> 状态：**pilot 阶段**（每格 n=1）。本文件在跑主实验之前写定；跑完不改判定规则，只补数字。
> 相关：`M5_EXPERIMENT_READINESS.md`（就绪度）、`M5_FIX_ROUND_REPORT.md`（修复与实测）、`runs/registry.jsonl`（运行台账）。

## 1. 研究问题与假设

**RQ**：在相同的仿真场景、相机、运动原语和预算下，把"证据层 + 候选池 + 完成闸"这套 harness 加到 VLM 外面，能否用更少或相同的 API 成本换到更高的重建覆盖？

- **H1（脚手架增益）**：在匹配的累计 API 调用处，H 臂的 recall@2 cm 高于 D 臂。
- **H2（增益来源）**：H 的增益主要来自"选点质量"而不是"看得更清"——即 H 在同等视角数下覆盖更高，而不是单帧深度更准。
- **H3（可迁移）**：增益在 H 未调参的物体（mug / chair）上不反转方向。
- **零假设**：D 臂在相同成本下达不到 H 的覆盖，或两者差异落在单次运行的波动内（→ 说明"脚手架无用，模型本身够强"）。

## 2. 设计

### 2.1 条件（2×2 + 一个分解条件）

| 条件 | 模型 | 脚手架 | 说明 |
|---|---|---|---|
| `H_gpt6` | `codex/gpt-6-astra` | 有（generic c2f + evidence + candidate pool + CompletionGateV2） | 主实验左格 |
| `D_gpt6` | `codex/gpt-6-astra` | 无（原始 RGB + 一句任务，输出 look_at + standoff） | 主实验右格 |
| `H_ds` | `deepseek-flash` | 有 | 模型轴 |
| `D_ds` | `deepseek-flash` | 无 | 模型轴 |
| `C`（分解） | 无模型 | H 的 COARSE 规则段 | **不单独跑**：直接取 `H_*` 曲线 `api_calls = 0` 处的点 |

`C` 这一格是白送的：H 臂在 COARSE 阶段的决策是规则式的，**不调模型**（实测 3 步 smoke `vlm.calls = 0`），所以 `H` 曲线在 0 次调用处的覆盖就是"纯规则粗扫"的成绩。这把 H 的总增益拆成"规则粗扫"与"VLM 细扫"两段，避免把规则段的功劳记在模型头上。

### 2.2 物体与初始位姿

- 物体：`aircraft_s3`（**开发对象**，H 臂就是在这上面调的；主表必须标注 `development_object=aircraft`）、`mug`、`chair`（H 未调参，用于 H3）。
- 场景 USD：`assets/aircraft_fuselage_s3.usd`、`assets/m5_generic/mug_scene.usd`、`assets/m5_generic/chair_scene.usd`。
- GT：`assets/aircraft_fuselage_s3_gt.obj`（lift 0.45）、`assets/m5_generic/mug_gt.obj`、`assets/m5_generic/chair_gt.obj`；每格固定 8000 采样点（默认种子），同一物体所有条件共用同一份采样。
- 初始位姿：`p0` 为基线；主实验每格 3 个初始位姿（`p0/p1/p2`），**重复单位是 episode（位姿），不是帧**。

### 2.3 预算与停止

- 不设步数上限（`--max-steps 0`），wall-clock 只作 runaway watchdog（主表不按墙钟对齐，预算轴是动作数 m）；正常收口应由门给出 `COMPLETE` / `STOP_SATURATED` / `STOP_NO_PROGRESS`。
- 完成判定只在 H 臂存在：`--completion-v2-mode enforce --completion-v2-config configs/completion_gate_v2_main.json`。该 config 与 `CompletionGateV2Config` 的默认值**不再相同**（2026-11-30 重标定后新增了相对增益/前沿/产出枯竭三组字段），权威值以 config 为准，sha256 `64d3c2abbe6ffdbe1e3e4083872e6a5d8451317216a83a5e57396c2ae1868a10`（2026-11-30 轮；历史 `be795c1d…`/`6aab3465…`/`52b8828e…`），运行时会写进 `completion_v2_config_*`。
- D 臂只有"模型说 stop"和"墙钟到"两种收口；它经 `run_m4_2_live_scan` 传递导入了 gate 模块，但执行路径不构造、不调用它（`completion_v2_config_sha256=None`）。
- **停止诚实性是独立指标**，不混进覆盖：记录 `termination.code`、`reason`，以及"它宣布完成时是否真的完成"（用离线 GT 判，回看 gate/模型原话）。

### 2.4 因子切分线（必须写进论文）

- **共用**：Isaac 场景与光照、相机内参与分辨率、运动原语（同一个 `RobotAction(MOVE_TO_VIEW, look_at_world, standoff_m)`；不可达就记 `FAILED`，**绝不静默改点**）、墙钟预算、离线 GT 评测器、episode 记录器。
- **仅 H**：体素目标图、证据层（完整度/可靠性/探索）、区域表、候选池、可行性过滤、完成闸、快照渲染（5 张派生图）。
- **仅 D**：当前帧原始 RGB（768 px）+ 一句任务 + 相机位姿 + 目标包围盒 + 最近若干次 look_at 历史。

## 3. 指标

**重建质量（离线，GT 只在评测段读）**
- `recall@1/2/4 cm`、`precision@2 cm`、`chamfer-L1 (mm)`、`recon→GT median (mm)`、点数。

**成本（每步累计）**
- API 调用次数（H 只统计 `vlm/step_*/attempt_*` 目录；D 每步 1 次）、prompt/completion tokens、墙钟秒数。

**行为**
- 成功执行率、失败原因分布、`FINE/COARSE` 步数比、重复选点率、停止类型。

## 4. 分析计划（跑之前定死）

1. **主指标**：在累计 API 调用 = 0 / 8 / 16 / 32 处，各条件的 `recall@2 cm`。曲线由逐 step 云离线切片插值得到（不额外跑）。
2. **次指标**：达到 `recall@2 cm = 0.90` 所需的 API 调用数（达不到记 `> budget`）。
3. **报告**：同时给 `recall@2 cm`-vs-calls 与 `recall@2 cm`-vs-wall 两条曲线；token 数只作参考（Codex 每次调用带约 4.1 k 系统前导，跨模型不可直接比）。
4. **不做的比较**：不拿绝对 token 数做跨模型结论；不把不同物体的绝对覆盖率横比（几何难度不同），只比**同物体内的条件差**。
5. **判定 H1 成立**：至少两个物体上，H 在 16 次调用处的 `recall@2 cm` 高于 D，且差值大于同格 3 个位姿的标准差。若差值落在波动内 → 写"未观测到脚手架增益"。

## 5. 威胁与对策

| 威胁 | 对策 |
|---|---|
| aircraft 是 H 的开发对象 | 主表标 `development_object`；H3 只看 mug/chair |
| 图像输入不对等（H 5 张派生图 vs D 1 张原图） | 图像数/token 作为一等结果报告；预留 `D+`（多视角原图）格分离"表示"与"信息量" |
| H 的 COARSE 段不调模型 | 用 `api_calls=0` 的 C 点显式分解，不记在模型账上 |
| 单账号无路由组，额度耗尽会直接报错 | 报错即停，不重试到天亮；每轮前记录剩余额度 |
| `--headless` 在本机取不到帧 | 只能 `--gui`；同一时刻只允许一个 Isaac 实例 |
| 首次在某物体上跑可能场景加载失败 | 每个新物体先跑 3 步 smoke，通过才进主实验 |

### 5.1 物体规模与闸门绝对阈值（2026-11-27 历史口径，2026-11-30 已改）

> **当前口径（2026-11-30 起）**：`min_surface_voxels` 已降到 **200**；绝对 `max_best_gain=40` / `max_recent_growth=40`
> 只在快照缺 frontier 字段时作 legacy 回退，正常路径用**相对本跑首窗**的比例与**未解析前沿收缩**；
> `min_region_coverage=0.85` 不再是硬判据（`strict_coverage_gate=false` 时是 `non_veto:*` 诊断），区域网格
> 也已改为 `generic_spatial`，不再建立在 fuselage 形状上。因此下面这段「绝对阈值是为飞机标定的」只作为
> **历史记录**保留，不能当作当前限制引用。

用同一 GT 采样器把三个物体的表面按 2 cm 体素化（`sample_gt_surface` 200k 点）：

| 物体 | GT 表面体素 (2 cm) | 尺寸 (m) | `min_surface_voxels=800` 的含义 |
|---|---|---|---|
| aircraft_s3 | 3,319 | 1.72 × 0.27 × 0.27 | 需发现 24% |
| mug | 1,129 | 0.37 × 0.26 × 0.30 | 需发现 **71%** |
| chair | 3,186 | 0.46 × 0.51 × 0.56 | 需发现 25% |

结论（**2026-11-27 的历史限制**，2026-11-30 起已不成立，见本节开头注）：当时 `CompletionGateV2` 的绝对阈值是为飞机标定的；mug 的"门槛"相当于要求几乎扫完整只杯子，而 `min_region_coverage=0.85` 又建立在 fuselage 形状的区域网格上。当时因此规定：跨物体单元只报"匹配成本下的 recall@2 cm"，不报"是否宣告完成"；闸门在 mug/chair 上的拒绝是预期行为，不能读成失败。现在绝对阈值已退出正常路径、区域网格已通用化，该限制作废。

mug 场景 smoke 实测（`runs/m4_2/m5_H_gpt6_mug_smoke_20261127_230410`，3 决策 / **0 次 API 调用**）：`recall@2 cm = 0.754`、`precision@2 cm = 1.000`、Chamfer 14.69 mm —— 小物体在近距离几步就能拿到高覆盖，跨物体主实验是可行的。

## 6. 复现命令

```powershell
$py = "D:\isaac\sim62\Scripts\python.exe"
# H 臂（gpt-6 through magpie; 先 `magpie serve`，网关 http://127.0.0.1:3425/v1）
& $py scripts\run_m4_2_live_scan.py --gui --policy generic_c2f --thinking off --no-tools --images `
  --max-steps 0 --wall-clock-budget-s 3000 --generic-spatial --generic-cell-m 0.10 --generic-max-cells 6 `
  --generic-direction-count 12 --completion-v2-mode enforce --completion-v2-config configs\completion_gate_v2_main.json `
  --max-attitude-drift-deg 10 --max-yaw-drift-deg 20 `
  --label m5_H_gpt6_p0_free --object-id aircraft_s3 --init-pose-id p0 --condition H_gpt6 `
  --api-model codex/gpt-6-astra --api-base-url http://127.0.0.1:3425/v1

# D 臂（同场景、同运动原语、同预算，去掉全部脚手架）
& $py scripts\run_direct_scan.py --gui --max-steps 0 --wall-clock-budget-s 3000 --images `
  --label m5_D_gpt6_p0_free --object-id aircraft_s3 --init-pose-id p0 --condition D_gpt6 `
  --api-model codex/gpt-6-astra --api-base-url http://127.0.0.1:3425/v1

# 曲线（两条 episode 一起算，输出到同一张表）
& $py scripts\evaluate_budget_curve.py --episode runs\m4_2\<H_ep> runs\m4_2\<D_ep> --out runs\experiments\round1\budget_curve.csv

# 正式评测（逐对，GT 按 object_id 解析）
& $py scripts\evaluate_m5_scan_experiment.py --episode-root runs\m4_2 --out runs\experiments\round1\eval --object-id aircraft_s3
```

## 7. 数据落盘

- 每 episode：`m4_2_loop.json` / `direct_loop.json`、`step_log`、`clouds/step_NNN.npz`、`vlm/step_NNN/attempt_MM/{request_log,response_raw,decision,global_intent}.json`、`session/scan_session/...`（H 臂）。
- 全局台账：`runs/registry.jsonl`（`object_id / init_pose_id / condition / pair_id / code_manifest_hash / protocol_status / artifacts`），任何一条都能从台账定位到文件。
- `protocol_status`：只有预注册配置 sha256 命中时才可能非 `exploratory`。H 臂看 `completion_v2_config_sha256`（`configs/completion_gate_v2_main.json`，**已不等于代码默认值**，sha `64d3c2ab…68a10`；历史 `6aab3465…`/`be795c1d…`/`0c8d54c6…`）；D 臂看 `direct_vlm_config_sha256`（`agent_harness/direct_vlm.py::config_sha256`，登记表 `PREREGISTERED_DIRECT_CONFIG_SHA256`：`D_gpt6` = `8f02b212…9749`，`D_deepseek` = `54f7ceb8…b525`）。改动提示词、图像策略、standoff 窗口或预算都会改变指纹，从而把该 run 降回 `exploratory` —— 这是设计意图。
- 台账回填：`scripts/backfill_registry_pair_ids.py` 只补空字段（值取自 episode 自己的 loop JSON），冲突不覆盖，写 `runs/registry_backfill_log.jsonl`。台账追加后不重写其它行。

## 8. 当前进度（2026-11-27 第二轮）

- [x] H 臂自由跑（aircraft_s3, p0, `m5_H_gpt6_p0_free_20261127_212936`）：16 决策 / 9 调用 / `STOP_NO_FEASIBLE_VIEW` / R@2 0.9795
- [x] D 臂实现 + 解析器自测（`agent_harness/direct_vlm.py`、`scripts/run_direct_scan.py`，9 单测）
- [x] D 臂 3 步 smoke（`m5_D_gpt6_smoke7_20261127_215448`）：2/2 `executed_ok`，look-at→位姿链路通
- [x] D 臂自由跑（aircraft_s3, p0, `m5_D_gpt6_p0_free_20261127_220053`）：28 决策 / 27 调用 / `STOP_BUDGET` / R@2 0.7236
- [x] 两臂曲线合成一张表（`runs/experiments/round1/budget_curve_round1.csv`，报告 `M5_ROUND1_CROSS_ARM_REPORT.md`）
- [ ] mug / chair 场景 smoke → 跨物体主实验（每物体 × 两臂 × p0/p1/p2）
- [ ] DeepSeek 两臂（同代码版本），补全模型轴
- [ ] D 臂 `DirectVLMConfig` 哈希预注册（把 `protocol_status` 从 `exploratory` 升级为 `main`）
- [ ] 可选 D+ 格：多视角原图、仍无地图（分离"表示"与"信息量"）

### 第一轮已确认的结论（n=1，pilot）

| 累计调用 | 0 | 8 | 16 | 28 |
|---|---|---|---|---|
| H `recall@2 cm` | 0.606 | 0.980 | 0.980 | —（只到 9 次） |
| D `recall@2 cm` | — | 0.599 | 0.704 | 0.724 |

- 主指标只能是 `recall@2 cm`；`precision@2 cm` 与 Chamfer 受点云表示（2 cm 体素中心 vs 原始点）影响，不能跨臂直接比。
- 成本两轴分开报：H 单次调用 ≈ 36.3k prompt tokens（5 图），D ≈ 4.7k（1 图）。

