# M5 跨臂第一轮：有 harness vs 直接把 VLM 接进 Isaac

> 对象 `aircraft_s3`，初始位姿 `p0`，模型 `codex/gpt-6-astra`（ChatGPT 订阅经 magpie 本地网关 `http://127.0.0.1:3425/v1`），场景/相机/运动原语/墙钟预算完全一致。
> 每格 **n = 1**，飞机是 H 臂的开发对象。这是 pilot 数据，不是论文主表。
> 协议见 [docs/M5_EXPERIMENT_PROTOCOL.md](docs/M5_EXPERIMENT_PROTOCOL.md)（结果出来之前写死判定规则）。

## 0. 结论

1. **在匹配的模型调用次数上，带 harness 的臂大幅领先**：8 次调用时 `recall@2 cm` = **0.980 vs 0.599**；16 次时 **0.980 vs 0.704**；D 臂一路跑到 28 次调用也只到 **0.724**。
2. **更刺眼的是 0 调用那一格**：H 臂第 6 个决策时模型一次都没被调用（前 6 步是规则粗扫，第 7 步起才真正由模型决策），覆盖已经 0.606 —— 等于 D 臂花 8 次调用才拿到的水平。
3. **D 臂没有停止能力**：28 个决策全靠墙钟收口（`STOP_BUDGET`），最后一步看到的画面里目标像素为 **0**（跟丢了物体）。H 臂是自己停的（第 16 决策，没有可执行候选），但那也不是"完成"（V2 闸一直 `INCOMPLETE`）。
4. **成本要分两个轴报**：H 臂 9 次调用花 326,824 prompt tokens，D 臂 27 次花 129,950 —— H 单次贵约 **7.7×**（5 张派生图 vs 1 张原图）。按调用数 H 赢，按 token 也赢，但两个轴不能混成一句话。
5. **不能由这一轮说的事**：不能说"harness 在所有物体上都更好"（n=1，且飞机是开发对象）；不能说"GPT-6 比 DeepSeek 强"（DeepSeek 那格是不同代码版本、没有再跑）；精度/Chamfer 不能直接跨臂比（见 §5 表示差异）。

## 1. 两条 run 的身份

| | H 臂 | D 臂 |
|---|---|---|
| episode | `runs/m4_2/m5_H_gpt6_p0_free_20261127_212936` | `runs/m4_2/m5_D_gpt6_p0_free_20261127_220053` |
| 入口 | `scripts/run_m4_2_live_scan.py --policy generic_c2f` | `scripts/run_direct_scan.py`（新） |
| 决策 | 16（1 初始 + 6 COARSE + 10 FINE） | 28（每步一次） |
| 模型调用 | 9 | 27 |
| prompt / completion tokens | 326,824 / 9,135 | 129,950 / 2,222 |
| 墙钟 | 1,107.6 s | 3,101.3 s |
| 终止 | `STOP_NO_FEASIBLE_VIEW`（自停，非完成） | `STOP_BUDGET`（墙钟到） |
| 执行失败 | 1 | 2（均 `base_move_incomplete`） |
| 最终点云 | 3,646（2 cm 体素中心） | 335,642（原始点，未下采样） |
| `protocol_status` | `main`（配置 sha256 命中预注册） | `exploratory`（D 臂尚未预注册配置哈希） |

## 2. 成本-覆盖曲线（离线 GT，同一份 8000 采样、同一 `evaluate_cloud`）

| 累计调用 | 0 | 6 | 8 | 12 | 16 | 28 |
|---|---|---|---|---|---|---|
| **H** `recall@2 cm` | 0.606 | 0.974 | 0.980 | 0.980 | 0.980 | —（只跑到 9 次） |
| **D** `recall@2 cm` | — | — | 0.599 | 0.664 | 0.704 | 0.724 |

（"best at or below N calls"：同一调用数下取该臂达到过的最好覆盖；曲线由每步保存的 `clouds/step_NNN.npz` 离线切片得到，没有为了画曲线多跑。原始 CSV：`runs/experiments/round1/budget_curve_round1.csv`）

![aircraft 成本-覆盖](runs/experiments/round1/fig_aircraft_cross_arm.png)

最终点：

| | 点 | R@1 cm | R@2 cm | R@4 cm | Chamfer-L1 |
|---|---|---|---|---|---|
| H（9 次调用） | 3,646 | 0.494 | **0.980** | 0.999 | 9.07 mm |
| D（28 次调用） | 335,642 | 0.606 | **0.724** | 0.863 | 10.56 mm |

## 3. 行为差异（这是差距的机制，不是巧合）

- **H**：6 步规则粗扫拿到 0.606 与 1,887 个表面体素；进入 FINE 后 9 次调用把它推到 0.980。16 个决策里 8 个是 `REVISIT_REGION`，说明它在"已发现但没看清"的地方补拍 —— 这正是证据层和候选池在起作用。
- **D**：27 次移动 **全部**是 `MOVE_TO_VIEW`，全部自带显式方位角（`from_azimuth_elevation`），standoff 27 次都是 **0.90**（每次都被夹到上限）—— 模型只会说"站远一点看"。它每步只拿到当前帧的目标 AABB 和最近 5 个 look_at，没有地图、没有已知/未知之分，于是反复回到已经拍过的方向；第 6、9 步底盘移动没走完（`base_move_incomplete`），最后一步镜头里目标像素为 0。
- **本质差别不是"模型会不会看"，而是"它记不记得住"**：D 臂每步都在重新认识物体，H 臂每步都在一张不断更新的图上做增量决策。

## 4. 口径与威胁（写进论文前必须处理）

1. **表示差异**：H 的点云是 2 cm 体素中心，D 是原始点。`precision@2 cm` 在 D 上是 1.000（原始点都贴着表面），在 H 上是 0.932（体素中心最多偏半格 + 深度噪声）。**所以主指标只能是 `recall@2 cm`**（协议里已预注册），精度/Chamfer 只作参考并标注表示差异。
2. **图像预算不对等**：H 每步 5 张派生图（RGB / 点云三视图 / 完整度热力图 / 候选分布 / frontier），D 每步 1 张原图。这是"脚手架在替模型做视觉表征"，是要研究的自变量，但必须在表里单列，不能当成免费午餐。
3. **H 的粗扫不花模型**：0 调用那一格属于规则算法。论文里要把 H 的增益拆成"规则粗扫"与"VLM 细扫"两段，否则会把规则的功劳算在模型头上。
4. **开发对象**：飞机是 H 臂调的。主表必须标 `development_object=aircraft`，跨物体结论只能看 mug / chair。
5. **n = 1**：每格一次运行、一个初始位姿。协议要求每格 3 个位姿（`p0/p1/p2`）才能报标准差。
6. **单账号**：GPT-6 走 ChatGPT 订阅、单账号无路由组，额度耗尽会直接报错（这是好事：不会静默降级）。每轮前要记录剩余额度。
7. **headless 不可用**：`--headless` 在本机取不到 RGB-D 帧（`camera produced no RGB-D frame within 240 app updates`），只能 `--gui`；同一时刻只允许一个 Isaac 实例。

## 5. 这一轮买到了什么

- 一个**可复现的对照装置**：两臂共用场景/相机/运动原语/预算/评测器/台账（`runs/registry.jsonl` 17 字段 + `code_manifest_hash`），每条 run 都能从台账回到文件。
- 一条**可写进论文的曲线**：成本-覆盖，而不是"谁覆盖率高"这种无法比较的说法。
- 一个**明确的机制假设**：差距来自"记忆与已知/未知的区分"，不是来自模型看不懂图。下一轮可以直接验证：给 D 臂加记忆（历史 look_at + 覆盖过的方向）而不给地图，看曲线是否抬起来 —— 这能把"harness 的价值"进一步拆成"记忆"和"几何推理"两部分。

## 6. 下一步（按性价比排序）

1. **mug / chair 场景 smoke（3 步）**：确认 `assets/m5_generic/*_scene.usd` 在本机 Isaac 里能起、GT 能对上（`assets/m5_generic/*_gt.obj`，lift 0）。这是 H3 的前置。
2. **跨物体主实验**：每个物体 × 两臂 × 3 个初始位姿。按当前节奏，一条 H 约 20 分钟、一条 D 约 50 分钟。
3. **DeepSeek 两臂**：补上模型轴的对照（同一代码版本），否则"模型"这一维只有一格。
4. **D+ 格（可选）**：给 D 多视角原图（不带地图），分离"表示"与"信息量"。
5. **D 臂预注册**：已完成 —— `agent_harness/direct_vlm.py::config_sha256` 对模型/图像策略/standoff 窗口/预算/提示词做指纹，`scripts/run_direct_scan.py::PREREGISTERED_DIRECT_CONFIG_SHA256` 登记 `D_gpt6` 与 `D_deepseek` 两格；从下一轮起，sha 命中的 D 臂运行才写 `protocol_status=main`，否则仍是 `exploratory`。本轮 aircraft_s3/p0 的 D 臂跑在注册之前，**按规定保持 `exploratory`**。
6. **两条工程收尾**（不影响结论，但影响可追溯）：① `scripts/backfill_registry_pair_ids.py` 把两条 H 臂台账行缺失的 `object_id/init_pose_id/condition/pair_id` 从 episode 自身的 `m4_2_loop.json` 回填（只填空值、冲突不覆盖、写 `runs/registry_backfill_log.jsonl`）；② 两臂的任务句改为按对象生成（`_TARGET_PHRASES`），此前 H 臂把"scan the S3 aircraft fuselage"写死进了提示词 —— 跑 mug/chair 时这会直接误导模型。

## 7. 复现

```powershell
$py = "D:\isaac\sim62\Scripts\python.exe"
# 网关（ChatGPT 订阅 -> 本地 OpenAI 兼容端点）
cd D:\tools\magpie; .\magpie.exe serve          # http://127.0.0.1:3425/v1
# H 臂
& $py scripts\run_m4_2_live_scan.py --gui --policy generic_c2f --thinking off --no-tools --images --max-steps 0 `
  --wall-clock-budget-s 3000 --generic-spatial --generic-cell-m 0.10 --generic-max-cells 6 --generic-direction-count 12 `
  --completion-v2-mode enforce --completion-v2-config configs\completion_gate_v2_main.json `
  --max-attitude-drift-deg 10 --max-yaw-drift-deg 20 --label m5_H_gpt6_p0_free `
  --object-id aircraft_s3 --init-pose-id p0 --condition H_gpt6 `
  --api-model codex/gpt-6-astra --api-base-url http://127.0.0.1:3425/v1
# D 臂
& $py scripts\run_direct_scan.py --gui --max-steps 0 --wall-clock-budget-s 3000 --images --label m5_D_gpt6_p0_free `
  --object-id aircraft_s3 --init-pose-id p0 --condition D_gpt6 `
  --api-model codex/gpt-6-astra --api-base-url http://127.0.0.1:3425/v1
# 曲线
& $py scripts\evaluate_budget_curve.py --episode runs\m4_2\<H_ep> runs\m4_2\<D_ep> `
  --out runs\experiments\round1\budget_curve_round1.csv
```

产物落盘：H → `m4_2_loop.json` + `step_log` + `clouds/` + `vlm/step_*/attempt_*/` + `session/`；D → `direct_loop.json` + `step_log` + `clouds/` + `rgb/` + `vlm/step_*/attempt_*/{request_log,response_raw,decision}.json`；两臂都进 `runs/registry.jsonl`。
