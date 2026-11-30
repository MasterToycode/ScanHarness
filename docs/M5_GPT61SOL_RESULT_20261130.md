# H 臂 · GPT-6.1-sol · 整机（有 harness）结果 — 2026-11-30

episode：`runs/m5_v2/m5_H_gpt61sol_aircraft_full_p0_gate1b_20261130_151603`
协议：`protocol_status: main`（gate config sha256 `6aab3465…` 与预注册一致），`--max-steps 0`，无步数上限。
模型：`codex/gpt-6.1-sol`（本地 codex 代理 `http://127.0.0.1:3425/v1`），thinking off，无工具，5 张图。

## 1. 结果

| 项 | 值 |
|---|---|
| 结束 | `STOP_QUOTA` — `HTTP 429 Codex: The usage limit has been reached (… not asked again before 20:21 UTC+8)` |
| 决策 / 采集 | **125 决策**，粗扫 17 步 + FINE 108 步；0 次连续失败 |
| VLM 调用 | **102 次**，prompt 约 3.0 万/次（首调 30,070，thinking off） |
| R@2cm | **0.9541** |
| P@2cm | **0.8524** |
| F1@2cm | **0.9004** |
| R@1%L（3.51 cm） | **0.9850** |
| Chamfer-L1 | **10.74 mm** |
| 点云 | 13,599 点（step_124） |
| 物理违规步 | **0 / 70 个已执行动作**（`physics.jsonl`，胶囊口径 ≥5 mm） |
| 最小净空 | **−0.46 cm**（腕部擦碰，低于 5 mm 阈值，算 graze 不算侵入） |

## 2. 规划侧净空判据在真机上确实起作用

同一跑内 `arm_link_collision` 在**每次尝试**级被触发 **978 次**（`snapshots/*.json` 的
`plan_infeasible[...]: arm_link_collision`，94/126 个快照出现过），全部被换底盘/standoff 顶替，
最终 125 个决策里 **0 个**执行出物理侵入。对比上一格 H·GPT-6（未装判据）：32 个动作里 2 步
前臂穿翼 5.5 / 4.8 cm。

反过来这也说明判据不是"空转的装饰"：整机 2.7 m 翼展 + 底盘环，按旧几何会频繁把肩柱开到翼下，
现在被逐次否掉。

## 3. 必须一起读的三条

1. **是额度截停，不是策略停。** 门在最后一步仍是 `INCOMPLETE`：`cross_view_residual 0.0468 > 0.03`、
   `best_gain 72.3 > 40`、`surface_growth 206 > 40`，所以它没有误停；但这也意味着**门不会在"已经够了"
   时停**——第 100 步 R@2cm 已经 0.9536，之后 25 步只涨 0.05 pp 却烧了约 22 次调用。这是"欠停"
   （under-stop），和之前修的"误停"是相反方向的同一个问题，尚未修，阈值一行没动。
2. **未复跑 = 未证明。** 这一格的 0 违规是"判据在位 + 70 个动作实测"的结果，不是"整机永远不穿模"的证明：
   判据只看**已观测**体素，未观测区域仍是未知；也没有连续轨迹碰撞检测（只查离散位姿）。
3. **对照仍不完整。** D 臂的 GPT-6.1-sol 格还没跑（额度），所以这条不能进主表做配对比较。

## 4. 五格现状（同物体 aircraft_full 1.6×，同 spawn p0）

| 臂 | 模型 | 结束 | 决策 | R@2cm | P@2cm | F1 | Chamfer | 物理侵入步 |
|---|---|---|---|---|---|---|---|---|
| H | DeepSeek | STOP_BUDGET(3000 s) | 58 | 0.9571 | 0.8262 | 0.8869 | 10.99 mm | 0 |
| H | GPT-6 | STOP_QUOTA | 42 | 0.9583 | 0.8716 | 0.9129 | 10.38 mm | 2（前臂 5.5/4.8 cm）† |
| H | **GPT-6.1-sol** | STOP_QUOTA | **125** | **0.9541** | 0.8524 | 0.9004 | 10.74 mm | **0** |
| D | DeepSeek | STOP_EXECUTION_FAILURE | 14 | 0.6736 | 0.9920 | 0.8020 | 15.89 mm | 3（腕 0.8 cm） |
| D | GPT-6 | STOP_BUDGET(3000 s) | 34 | 0.8618 | 0.9924 | 0.9225 | 6.80 mm | 2（肩 9.1 cm） |

† 2 步是 2026-11-30 用胶囊口径复核出来的；原"关节原点"口径漏检，见 `M5_PHYSICAL_AUDIT_20261130.md`。

**读法**：三个 H 格在同一水位（R 0.954–0.958、Chamfer 10.4–11.0 mm），差别在调用次数与精确率；
GPT-6 用 27 次调用拿到最高 F1，6.1-sol 用 102 次调用在同一召回上把精确率降了 2 pp —— 更多步数没有换来更好，
与第 3 节第 1 条（欠停）互为印证。

## 5. 复现

```powershell
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_live_scan.py `
  --headless --episode-root runs/m5_v2 `
  --policy generic_c2f --thinking off --no-tools --images --max-steps 0 `
  --generic-spatial --generic-cell-m 0.10 --generic-max-cells 6 --generic-direction-count 12 `
  --completion-v2-mode enforce --completion-v2-config configs/completion_gate_v2_main.json `
  --max-attitude-drift-deg 10 --max-yaw-drift-deg 20 `
  --wall-clock-budget-s 12000 --max-api-calls 120 `
  --object-id aircraft_full --init-pose-id p0 --condition H_gpt61sol `
  --scene-usd assets/aircraft_full/aircraft_full_scene.usd `
  --api-model codex/gpt-6.1-sol --api-base-url http://127.0.0.1:3425/v1 `
  --spawn-x 1.35 --spawn-y 0.0 --spawn-yaw-deg 180.0 `
  --map-bounds-lo-m -2.9 -2.5 -0.2 --map-bounds-hi-m 2.9 2.5 1.6 `
  --label m5_H_gpt61sol_aircraft_full_p0_gate1b

& D:\isaac\sim62\Scripts\python.exe scripts\evaluate_clouds.py `
  --episode runs/m5_v2/m5_H_gpt61sol_aircraft_full_p0_gate1b_20261130_151603 `
  --object-id aircraft_full --require-physics --out runs/m5_v2/_logs/H_gpt61sol_cloud_scores.json
```

评分器 `git_commit: 40904c2`。

---

## 附录：停止门修复后的复跑（gate4，2026-11-30 22:22）

`runs/m5_v2/m5_H_gpt61sol_aircraft_full_p0_gate4_20261130_222207`，`protocol_status: main`（gate config sha `64d3c2ab…`），命令与上节完全相同，仅 `--label` 改为 `gate4`。

**这一格是门第一次自己停下的一格**：`STOP_NO_PROGRESS`，`allowed: true`，第 55 决策步（45 次执行），5,145 s，42 次 API 调用。终止理由原样记录：`no_progress_streak:4>=4`、`no_progress_flat_frontier:0.005`、`no_progress_undone_left:0.288`（按设计只记录不否决）、`no_progress_not_completion`。墙钟与调用上限（12,000 s / 120 次）都没碰到。

| 指标 | gate1b（125 决策 / 102 调用） | gate4（55 决策 / 42 调用） |
|---|---:|---:|
| R@2cm | 0.9541 | **0.9551** |
| P@2cm | 0.8524 | **0.8889** |
| F1@2cm | 0.9004 | **0.9208** |
| R@1%L（3.51 cm） | 0.9850 | 0.9848 |
| Chamfer-L1 | 10.74 mm | **10.24 mm** |
| 物理违规步数 | 0 | 0 |

即：调用少 59%、决策少 56%，召回持平（+0.1 pp），精确率 +3.4 pp、F1 +2.0 pp、Chamfer −0.50 mm。

同轮实测的两条更正：

1. prompt 瘦身的收益远小于离线估算。`vlm/api_log.jsonl` 的 prompt_tokens 中位数从 **31,518 → 29,168（−7.5%）**，不是此前按字符数推算的 −35%；5 图→2 图只省下不到 8%，说明该 prompt 的 token 主要在文本（候选行/区域行/历史），后续要省必须删行而不是删图。
2. 两次作废跑（gate2 / gate3）暴露的是**循环把"模型不合规"当致命错误**，与门无关，已分别修掉：`infeasible` 之后缓存位姿失效被误判为 `robot_state_degraded`（`06fe5a2`）；EXPAND 之后的非法 `STOP_BLOCKED` 直接终止而非本地兜底（`5b63d23`）。

评分器 `git_commit: 5b63d23`；全量单测 2,057 OK。
