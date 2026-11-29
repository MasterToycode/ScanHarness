# M5 进度报告（截至 2026-11-29 14:00，开发已停止）

**状态：全部开发已停止。** 本报告只做审计与陈述，不含新的代码改动。最后一次全量测试：`Ran 1808 tests in 138.7s → OK`。

---

## 0. 一句话结论

harness 已经能**自主跑完一次真实扫描并产出可复现的数据**（4 条终止路径、6 类证据、逐帧落盘、离线 GT 评测全部打通），**但它现在处在功能回归状态**：同一物体（chair）+ 同一模型（DeepSeek）的 R@2cm 从 11-28 的 **0.9371** 掉到今天的 **0.6789**，归因未定（两个互斥假设，见 §6）。在此结论澄清之前，**任何主表实验都会得到不可解释的数字**。

---

## 1. 代码现状

### 1.1 规模与结构

| 区域 | 文件 | 行数 | 说明 |
|---|---|---|---|
| `agent_harness/` | 97 | 54,071 | M3–M5 全部 harness：契约、世界模型、证据层、候选池、VLM 策略、闭环 |
| `m2b/` | 37 | 7,429 | 移动底盘 + 机械臂 + 体素图 + 安全层（唯一接触 Isaac 的层） |
| `rgbd_recon/` | 25 | 4,107 | 纯 NumPy 几何/相机/IO（不 import Isaac） |
| `scripts/` | 84 | 32,190 | 入口脚本、评测、实验驱动 |
| `offline_eval/` | 2 | 467 | 只在这里读 GT |
| `tests/` | 119 | 39,906 | 1,808 单测，全部不依赖 Isaac |
| **合计** | **364** | **138,170** | 无 `.git`（见 §7.3） |

### 1.2 两个冻结点（今天改动的基线）

| 冻结目录 | 内容 | 用途 |
|---|---|---|
| `_frozen/m5_pre_fix_20261127/` | 16 文件 + SHA256 | P0 修复轮之前（real4 口径） |
| `_frozen/m5_pre_generalise_20261128_171221/` | 7 文件 + SHA256 | 泛化批之前（chair 0.9371 那一版） |

相对 `pre_generalise` 冻结点的当前增量：

| 文件 | 冻结 | 现在 | 增量 |
|---|---|---|---|
| `agent_harness/candidates.py` | 1,159 | 1,291 | **+132** |
| `agent_harness/scan_loop_v2.py` | 4,696 | 5,293 | **+597** |
| `agent_harness/vlm_live.py` | 1,990 | 2,034 | +44 |

（`completion_gate_v2.py` / `generic_spatial.py` / `coarse_map_view.py` 在冻结目录里的落盘名不同，未直接比对。）

### 1.3 今天（11-29）修掉的真实缺陷

| # | 缺陷 | 证据 | 状态 |
|---|---|---|---|
| 1 | 发现量项独占排序键 81%，高估 7.7× | `total = 2.0×1514 + 639 + 0.05×1378`，实际 +197 | 已加 `discovery_cap_ratio=2.0` / `floor=100` |
| 2 | 校准账本按 `source` 聚合，家族级高估无法降权 | `gc_pool_m2b1_*` 共用一系数 | 键改 `source|family` |
| 3 | `CandidatePool.best()` 用原始 gain，与池内排序不同键 | 两处排序键不一致 | `best()` 改用 `_ranking_value` |
| 4 | 粗扫采集数把 FINE 也算进上限 | `coarse_budget_exhausted` 永久成立 | 只在 COARSE 自增 |
| 5 | 物体真实变大被当成"不稳定" | 1.515→1.738 m 触发回退 | 只有收缩才计不稳定 |
| 6 | 无模型调用预算（饱和后继续烧额度） | gfix5 后 20 步只涨 0.03 | `--max-api-calls` + `STOP_API_BUDGET` |
| 7 | `min_surface_voxels=800` 是绝对量 | mug 需 71% 才可达 | 降为 200（平凡性护栏） |
| 8 | `region_profile` 默认 `fuselage` | 物体形状假设 | 改 `generic` |
| 9 | 安全否决检测读错键 | 快照 `last_execution={}`，真字段是 `last_execution_result` | 两键都读 + 认 `view_safety_rejected:*` |
| 10 | 一次失败动作就判死 episode | 0.0127 m 自检差 → `robot_state_degraded` | ≤5 cm 视为失败后陈旧缓存，>5 cm 仍停 |
| 11 | 相机安全闸门自 11-16 起从未生效 | `safety_filter_enabled=False` 默认，四个新入口未接线 | 默认 True + 六入口 `--safety-filter` |
| 12 | 相机可落在物体内部/未观测空间 | eye z=0.129 m 在基座实体里，离最近观测点 0.286 m | 加 `camera_inside_surface` / `enclosed` / `view_blocked` / 视野段检查 |

**这些修复都是「让系统说真话」，不是「让指标变好看」——第 12 项直接让 5 个视角被拒（§6）。**

---

## 2. 实验数据现状

### 2.1 主表（12 格，`runs/experiments/matrix_summary.csv`）

口径：`recall@2cm`（离线 GT，同源飞机/杯子 GT OBJ，8,000 采样点；D 臂点云按 2 cm 体素化后评分）。`H` = harness（体素图+证据+候选池+闸门），`D` = 直连 VLM（只给 RGB+位姿，同一运动原语）。

| 物体 | H / GPT-6 | H / DeepSeek | D / GPT-6 | D / DeepSeek |
|---|---|---|---|---|
| aircraft_s3（1.72 m） | **0.9795**（9 调用） | **0.9751**（38） | 0.7236（27） | 0.4542（37） |
| chair（0.82 m） | 0.8958 †（3 调用，被额度截断） | **0.7454**（51） | 0.8173（40） | 0.7936（41） |
| mug（0.37 m） | **0.9130**（16） | **0.9130**（44） | 0.9124（49） | 0.9108（43） |

† 3 次调用的截断格，不能当完成轨迹读（`cell_status=truncated(<8 calls)`）。

**可写进论文的三条结论：**
1. **harness 的价值随物体尺度单调下降**：飞机 +29.4～52.5 pp，椅子 −4.8～+14 pp，杯子 −0.3～+0.2 pp。
2. **成本差 7.7×**：H 每次调用约 33k–36k prompt tokens（5 张派生图），D 约 4.7k（1 张原图）。同成本下 H 仍然领先飞机、落后椅子（首轮）。
3. **模型敏感度不同**：飞机 H 只差 0.4 pp（模型几乎不重要），D 差 25.5 pp；椅子反过来 H 差 15.0 pp、D 差 1.3 pp。→ **脚手架替掉的是"记账"，替不掉"判断"**。

### 2.2 chair 回归链（这是当前最重要的一组数据）

| 阶段 | 条件 | R@2cm | 调用 | 备注 |
|---|---|---|---|---|
| 首轮 | `H_deepseek`（r2） | 0.7454 | 51 | 首轮反转：H < D(0.7936) |
| 泛化批**之前** | `H_deepseek_gfix2` | **0.9371** | 63 | 已修 `STOP_ERROR` + 校准地板；反转被关掉 |
| 泛化批之后 | `H_gpt6_gfix4` | 0.7991 | 6 | 安全否决被误判为 degraded（已修） |
| 泛化批之后 | `H_gpt6_gfix5` | 0.6954 | 15 | 额度耗尽 `STOP_QUOTA` |
| 排序修复之后 | `H_deepseek_rankfix4` | **0.6789** | 12 | 15 步后 `validator rejected all attempts` |

`rankfix4` 的 matched-call 曲线：`@0 = 0.6750` → `@8 = 0.6789` → `@12 = 0.6789`。

**这条曲线的含义是硬的**：无模型的粗扫已经拿到 0.675，FINE 阶段 12 次调用只加了 **0.4 pp**；而 gfix2 时代 FINE 阶段贡献 **+19 pp**。排序钳制没有恢复它。

### 2.3 数据资产

- `runs/m4_2/` 下 M5 episode **38 个**；逐帧点云 **1,325** 个 `*.npz`；`runs/registry.jsonl` **28 行**（`object_id / init_pose_id / condition / pair_id / retries / fallbacks` 齐全）。
- 每 episode 保留：`m4_2_loop.json`（stage report 逐步 ready/reasons）、`clouds/step_NNN.npz`、`vlm/step_NNN/attempt_MM/{request_log,response_raw,decision}.json`、`gui_shots/`、`session/`（24 份快照）。
- 图：`runs/experiments/round1/fig_aircraft_cross_arm.png`、`round2/fig_chair_cross_arm.png`、`round2/fig_mug_cross_arm.png`。

---

## 3. 已经站得住的成果

1. **闭环成立**：证据（surface/completeness/reliability/exploration）→ 全局候选池 → VLM 决策 → 校验 → 真实执行 → 融合 → 闸门，24 步真实 API 跑通，逐帧可复算。
2. **停止语义分层**：L0 墙钟/调用预算（`STOP_BUDGET` / `STOP_API_BUDGET`）、L1 模型只能"请求"停（拒绝留痕）、L2 只有 `CompletionGateV2` 能判完成、L3 池空即 `STOP_NO_FEASIBLE_VIEW`。**再没有任何一次"预算耗尽被当成完成"。**
3. **闸门说真话**：real4 那次 `COMPLETE` 是饱和配置造成的假阳性（已勘误）；按主配置复算 real4 = `INCOMPLETE`（directional 0.44 < 0.55、band x0 0.3425 < 0.45、high_value 10 > 2、region_cov 0.815 < 0.85）。新口径跑满 20/20 轮全拒。
4. **可复现性**：`protocol_status=main` + `completion_v2_config_sha256` + `code_manifest`（6 文件）+ 逐帧审计目录；不同 sha 的 run 不会混在一起。
5. **对比口径**：只有 `recall@2cm` 跨臂可比；`precision@2cm` 与 Chamfer 受表示差异污染（H 用 2 cm 体素中心、D 用原始稠密点），已量化（D 体素化后 +0.75～+3.76 pp）并在报告里显式声明。

---

## 4. 仍然敞开的问题（按影响排序）

| # | 问题 | 证据 | 性质 |
|---|---|---|---|
| A | **chair 回归未归因** | 0.9371 → 0.6789 | 阻塞主表 |
| B | FINE 阶段几乎无效 | @0 0.675 → @12 0.679 | 回归的直接表现 |
| C | 5/15 动作被安全门拒（`view_blocked_by_surface`） | rankfix4 步骤 3/4/10/12/14 | 与 B 同源（见 §6） |
| D | 模型反复挑已知失败候选 → 3 次拒绝即终止 episode | rankfix4 第 15 步 | 校验器饥饿，需把"已知失败"计入回退 |
| E | 4/6 格后半天预算花在饱和区 | mug H 44 调用后 12 步仅 +7 体素 | 缺 `STOP_SATURATED` |
| F | `use_legacy_view_pool=True` 仍是默认 | legacy 池 54.6 体素/次 vs 自研区域 4.0 体素/次 | 泛化风险（飞机工作单元专用池） |
| G | 闸门阈值从未标定 | `min_surface_voxels` 今天从 800 改 200，sha 已变 | 旧 run 的完成判定与新 run 不可混用 |
| H | 每格 n=1、单一位姿；飞机同时是开发物与测试物 | — | 实验债 |
| I | 3 个 GPT-6 格缺失/作废 | 额度事故（11-27 23:30、11-28、11-29） | 待额度恢复 |
| J | 无 `.git`；`code_manifest` 只覆盖 6 个文件 | 一天内 5 个核心模块被重写 | 追溯风险 |

---

## 5. 已被证伪/撤回的说法（避免写进论文）

- ❌ "real4 是 VLM 自主判定完成" → 20 次全部 `CONTINUE`，是系统闸门停的，且那次闸门是饱和配置（假阳性）。
- ❌ "harness 在所有物体上都优于直连" → 椅子首轮输 4.8 pp；杯子打平。
- ❌ "方向覆盖已验证" → 曾被恒真指标掩盖，现已改为真实口径（region 0.796/0.815，非 1.0）。
- ❌ "standoff 是椅子变差的原因"（我 11-28 的第一版诊断）→ 实测 58.7° FoV 下一帧覆盖椅子 59%，不是欠覆盖。
- ❌ "extent 抖动是物体估计不稳" → 回放证明是真实发现增长，估计器无辜。
- ❌ "校准账本能修好椅子" → 预测器高估 5–250×，比值钉在下限，账本无信息量；+19 pp 属于**发现量目标**本身。

---

## 6. 当前唯一待判的问题与分离实验

**假设 H1（standoff 相对化过头）**：`--standoff-relative-k 0.30` → chair standoff = `0.30×0.82 ≈ 0.30 m`（clamp 下限），而 gfix2 用绝对 0.45/0.60/0.75。0.30 m 只覆盖 0.34 m（椅子 0.82 m 的 41%），且极近距视角容易被自身表面挡住 —— 与 5 次 `view_blocked_by_surface` 吻合。

**假设 H2（发现量上限钳得过狠）**：`discovery_cap_ratio=2.0` 把所有候选压到相近区间，FINE 选点趋近随机。

**分离实验（各一次，约 6 分钟 / ~10 次调用，DeepSeek，不耗 GPT-6）：**
1. `--standoff-relative-k 0`（其余全用当前代码）→ R@2 回 ~0.9 则 H1 成立。
2. 若 1 无效，再 `--discovery-weight 0` → 回升则 H2 成立。

**在结论出来之前不改任何代码**（本轮已按要求停手）。

---

## 7. 未来工作（按依赖排序）

### 7.1 必做（阻塞任何对外数字）

1. **分离 H1/H2**（上面两条实验，约 20 分钟）。
2. **修校验器饥饿**（D）：把 `candidate_known_failed` 计入回退计数，或在 3 次拒绝后强制刷新候选池；两者都只动 `scan_loop_v2.py` 局部。
3. **补齐 3 个 GPT-6 格**（额度恢复后）：chair / mug / aircraft 各 1，约 60–90 调用。
4. **回归锁**：把 gfix2 的 chair 结果（0.9371 @63 调用）写成基准，任何后续改动必须复现到 ≥0.93 才能进主表。

### 7.2 主表（论文级）

- 规模：3 物体 × 3 位姿 × 2 臂 × 2 模型 = 36 格；其中至少 1 个物体（建议新增 1–2 个 held-out 形状）**全程不参与调参**。
- 口径：只用 `recall@2cm` 同成本曲线；同时报 `dead-pick 率`（预测>0 实际=0 的占比）、`predicted/realised 比`、`每格调用数 / token / 墙钟`。
- 预算：单格 3000 s 墙钟 + `--max-api-calls` 上限，避免额度事故重演。
- 预注册：完整写进 `docs/M5_EXPERIMENT_PROTOCOL.md`，冻结 `completion_gate_v2` 与 `direct_vlm` 的 sha。

### 7.3 工程债务（可与主表并行）

- 建 `.git`（或至少每日 `code_manifest` 全仓快照），把 `code_manifest` 从 6 个文件扩到全量 Python。
- `headless` 路径修复（当前必须 `--gui`）。
- `use_legacy_view_pool` 默认改 False + 消融（F）。
- `STOP_SATURATED`（E），带"残余证据仍显示有收益则不停"的反例测试。
- 闸门阈值标定（G）：12–20 条带标签轨迹，标定后再冻结。

---

## 8. 复现与索引

```powershell
# 全量测试
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests

# 单格实验（H 臂，chair，DeepSeek）
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_live_scan.py --gui --policy generic_c2f `
  --thinking off --tools --images --max-steps 0 --wall-clock-budget-s 2400 --max-api-calls 24 `
  --generic-spatial --generic-cell-m 0.10 --generic-max-cells 6 --generic-direction-count 12 `
  --completion-v2-mode enforce --completion-v2-config configs\completion_gate_v2_main.json `
  --scene-usd assets\m5_generic\chair_scene.usd --object-id chair --init-pose-id p0 `
  --condition H_deepseek_<tag> --label m5_H_deepseek_chair_p0_<tag>

# 预算曲线 + 同成本表
& D:\isaac\sim62\Scripts\python.exe scripts\evaluate_budget_curve.py --episode <ep> --object-id chair --match-calls 0,8,16,32

# 汇总主表
& D:\isaac\sim62\Scripts\python.exe scripts\make_matrix_table.py
```

关键文件：`M5_GENERALISATION_FIX_REPORT.md`（§0–§16，含全部修复与否定结果）、`M5_ROUND2_CROSS_OBJECT_REPORT.md`（12 格主表）、`docs/M5_GENERALISATION_AUDIT.md`（泛化审计表 P0-1..P0-4）、`M5_EXPERIMENT_READINESS.md`（就绪度 10 条判据）、`docs/M5_EXPERIMENT_PROTOCOL.md`（预注册协议）、`runs/experiments/matrix_summary.csv`（机读主表）。

---

## 9. 一句话给下学期/组会

> 这套 harness 已经是一个**能自己扫、自己停、自己留证据**的系统，且证明了一件事：**当物体长到一帧看不全时，模型自己记不住，脚手架必须替它记**（飞机 +29～52 pp）；但同一套脚手架在**小物体上会输给直连**（椅子首轮 −4.8 pp），而且我们刚刚发现，把脚手架"泛化"之后椅子从 0.94 掉到 0.68 —— 这个回归必须先解释清楚，否则任何对外数字都不成立。
