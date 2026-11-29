# 开发状态（交接版）

日期：2026-11-19  
源码树：`D:\isaac\embodied_ai`  
代码快照：`D:\isaac\deliverables\embodied_ai_code_20261119`

## 0. 一页结论

- 已经打通“RGB-D 采集 → 体素地图 → 候选生成 → VLM/策略决策 → 运动执行 → 融合”的在线闭环；当前主入口是 `scripts/run_m4_2_live_scan.py`。
- 已完成 **M4-3.1**：A0/A1/A2 三基线 × 3 种子、D 记忆深度消融。A0 最稳，A2 方差最大，**三组都没有出现 STOP_COMPLETE 正例**。
- **目标未达标**：目标 GT visible 50% / 底部 60%；实测最好 32.78%（12 步）/ 37.38%（24 步），底部 22.29%。
- 当前瓶颈不是“再加预算”，而是：真实故障注入、候选/可达性联合设计、相机位姿误差与深度噪声建模。
- VLM 只做高层动作选择，不控制关节/轮速/轨迹；语义标签来自 Isaac annotator（oracle），不是真实分割网络。

## 1. 里程碑状态

| 阶段 | 状态 | 说明 |
|---|---|---|
| M1-A / M1-B0 / M1-B1 | 完成 | 单帧反投影、外部机身 STL 装配、14 视角融合 |
| M2-A / M2-A.2 | 完成 | UR10e 腕部相机、S=3 小飞机双视口 |
| M2-B / M2-B.1 | 完成 | 差速底盘、体素地图、在线贪心 NBV、Target/Env 双图 |
| M2-B.3 / M2-B.4 | 完成 | 平台层解耦、质量闸、安全 filter、终止语义重建 |
| M3-1 | 完成 | Agent 接口层：belief / memory / trace / tools |
| M3-2 | 完成 | 重建证据层、Batch2 闭环、世界模型 + VLM 契约 |
| M3-2.2 | 完成 | 三层世界模型、ScanDecisionV2 五动作、14 步在线闭环 |
| M4-1 | 完成 | 真实 DeepSeek 读快照 + 附件 + 只读工具做决策 |
| M4-2 | 完成 | 真实 GUI 在线闭环、思考等级消融、viewport 截图 |
| M4-2.1 | 完成 | 单帧几何/位姿/融合根因分析、候选质量修复 |
| M4-2.2A/B/C | 完成 | 持久化、观测质量、多分辨率；B 的 reliability 不用于选点 |
| M4-2.3 | 完成 | GlobalPlanningIntent + Global Plan Compiler + 主动查询 |
| M4-3.1 | 完成 | 三基线 × 3 种子 + D 记忆消融；见 `docs/M4_3_1_EXPERIMENT_REPORT.md` |
| M4-3.2 / M4-4 | 未开始 | — |

## 2. 当前可运行入口

所有 Isaac 运行前：

```powershell
$env:OMNI_KIT_ACCEPT_EULA='YES'
```

| 目的 | 命令 |
|---|---|
| 不启 Isaac 的自检 | `& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -v` |
| M2-B4 平台层 12 步（无 VLM） | `& D:\isaac\sim62\Scripts\python.exe scripts\run_m2b3_episode.py --policy local_greedy --max-steps 12 --headless --quality-gate --safety-filter` |
| M3-2.2 世界模型 + 契约（mock） | `& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 12 --headless` |
| M4-2 真实 DeepSeek 在线闭环 | `& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_live_scan.py --gui --policy deepseek --thinking off --max-steps 3` |
| 实时点云查看（独立进程） | `& D:\isaac\sim62\Scripts\python.exe scripts\live_cloud_viewer.py --dir runs\live_cloud` |

真实 VLM 会移动机器人并产生 API 费用；批量跑前先算调用次数。

## 3. 最新实验数据（`runs/`，未打进代码包）

| 数据 | 时间 | 内容 |
|---|---|---|
| `runs/m4_3_1/` | 2026-11-19 19:20 | A0/A1/A2 三臂点云、日志、GT 评价；当前最新闭环实验 |
| `runs/m4_3_1/eval/gt1/gt_eval.json` | 19:20 | 三臂 GT recall/precision/F1/Chamfer |
| `runs/m4_2_3/benchmark/m431_recheck/` | 15:48 | 12 状态真实 API 复测；合法 12/12，缺口 63，工具 40，prompt 367,147 tokens，平均 10.43 s |
| `runs/m4_2/` | 186 MB | A0–A3/B0/B1 的在线闭环、每步 VLM 产物与 GUI 截图 |
| `runs/m4_2_1/` | 56 MB | E1/E2/E3 根因分析、候选三视图、C3 评价 |
| `runs/m3_2_2/` | 216 MB | 世界模型/契约的 session 快照与决策 |
| `runs/m4_2_2a/` | 10 MB | 持久化/完整性校验会话 |

代码包 `runs/` 里只有 2 个测试 fixture，不是实验数据。需要数据请从源码树单独拷贝；索引见 `RUNS_README.md` 与 `docs/EXPERIMENT_DATA_INDEX.md`。

### M4-3.1 三基线（12 步协议 × 3 种子）

| 组 | 实际步数/成功执行 | 终止码 | est_coverage | GT 点数 | Recall@2cm | Precision@2cm | Chamfer L1 |
|---|---|---|---|---|---|---|---|
| A0 legacy greedy | 12/12、12/12、12/11 | STOP_BUDGET ×3 | 0.6153 / 0.6153 / 0.6045 | 2,623 | 0.831 | **0.986** | 10.4 mm |
| A1 mock_agent | 12/9 ×3 | STOP_EXECUTION_FAILURE ×3 | 0.4708 ×3 | 3,097 | 0.750 | 0.821 | 14.4 mm |
| A2 global_vlm | 8/7、1/1、12/12 | NO_FEASIBLE / UNCERTAIN / BUDGET | 0.4526 / 0.2215 / 0.4950 | 3,396 | 0.827 | 0.867 | 12.4 mm |

读法：

- A0 稳定，GT precision 最高，但 surface 最少——只覆盖它敢走的区域。
- A1 三次逐值相同，但每次固定 3 次执行失败，说明它反复选中触发底盘失败的视角。
- A2 方差最大；1 步那次是连续 3 次契约拒绝，不是模型主动停止。
- GT 每臂只有 1 条同协议 Episode，**n=1/臂，不能当统计结论**；est_coverage 分母不同，也不能跨组直接比。

## 4. 关键设计与契约

- **两套地图**：`target` 只收飞机语义像素；`env` 收支撑/地面/机器人。同一体素网格，`TargetEnvMap.update` 用 `split_depth` 分写。
- **点云**：`m2b/platform/isaac_sim.py:_fuse_pending()` 直接把新帧点拼到 `_points`，不去重、不下采样、无 ICP/TSDF；无效帧不写入。
- **持久化**：默认只全量存 target 的 9 数组；env 在 live 闭环只进快照摘要，不落全量数组。
- **VLM 输入**：11 段快照 + 最多 5 张 768 宽图 + 10 个只读工具；只能输出 `SELECT_VIEW / REVISIT_REGION / EXPAND_CANDIDATES / STOP_COMPLETE / STOP_BLOCKED`。
- **控制字段禁令**：关节角、轮速、轨迹、电机命令在解析前拒绝。
- **GT 隔离**：GT 网格/位姿/覆盖率只允许离线 `evaluate_*` 读，不能进入 mapping、policy、observation。
- **语义标签是 oracle**：`target_mask_source` 必须如实标注，不能写成真实分割网络。

## 5. 代码阅读顺序

1. `docs/HARNESS_CODE_MAP.md`：分层、目录、三条调用链、组会讲稿。
2. `agent_harness/scan_loop_v2.py`：14 步在线闭环主循环。
3. `agent_harness/vlm_live.py`：真实 VLM 策略、system prompt、图片与工具。
4. `agent_harness/decisions.py` + `executor.py` + `motion_wiring.py`：五动作、校验、执行、诚实失败判定。
5. `m2b/platform/isaac_sim.py` + `agent_harness/belief.py` + `agent_harness/candidates.py`：点云拼接、体素地图、候选生成。

## 6. 已知缺口（不要写成已完成）

- 目标 GT visible 50% / 底部 60% 未达标；当前最好 32.78%（12 步）/ 37.38%（24 步）/ 底部 22.29%。
- **没有 STOP_COMPLETE 正例**：12 步预算内 StopGuard 从未批准完成，只能证明“没有虚假完成”，不能证明“自主停止成功”。
- A2 契约拒绝 cascade 未修完；候选引用稳定性不足。
- 固定观测数、固定墙钟两种对照未做；A/B 还不能严格归因。
- env 地图默认不落盘全量数组；原始累积点云只在内存，`latest_cloud.npz` 是 surface 体素中心。
- VLM 审计只存 `messages_digest`，不存 prompt 正文；复现 prompt 需要当前代码 + 快照。
- 无相机位姿误差/深度噪声模型；无完整自碰撞与连续轨迹规划；净空校验是关节原点/粗采样近似。
- `M4-2.2B` 的 reliability 与 GT patch 误差 Spearman −0.18，三态误差不可分——**不用于选点/分配**。
- 无 `.git`；改动前自己留证据，不要依赖版本回滚。

## 7. 下一步（按优先级）

1. 修 A2 契约拒绝 cascade，复跑 A2 × 3 种子。
2. 构造 satisfied 状态，验证 STOP_COMPLETE 正例；当前 `satisfied` 仍被判 CONTINUE。
3. 补固定观测数与固定墙钟对照，确认 A0/A2 差异不是预算差异。
4. 决定 env 地图是否全量持久化；若需要，接 `EpisodeMapStore.save_environment` / `EnvironmentMapAdapter.export_npz`。
5. 加真实故障注入与相机位姿/深度噪声模型，再做 VLM/VLA 选区结论。

## 8. 文档地图

| 文档 | 用途 |
|---|---|
| `CODE_SHARE_README.md` | 收包后先读：环境、自检、入口、红线 |
| `docs/HARNESS_CODE_MAP.md` | 架构与三条核心调用链 |
| `docs/PROJECT_INDEX.md` | 当前保留的代码/报告/数据索引 |
| `docs/EXPERIMENT_DATA_INDEX.md` | 里程碑 → run → 报告 |
| `RUNS_README.md` | `runs/` 保留/归档/恢复规则 |
| `ASSETS.md` | 最小资产与缺失大资产 |
| `SECURITY.md` | 包内无 API key 的扫描结果 |
| `CLAUDE.md` | 项目记忆：坑、命令、契约；偏开发者向 |
| `docs/M4_3_1_EXPERIMENT_REPORT.md` | 最近一轮三基线/记忆消融的完整数字 |
| `docs/M4_2_3_EXPERIMENT_REPORT.md` | 全局 intent/新 prompt 的 benchmark |
| `M3_2_DATA_CONTRACT.md` | 证据/快照数据契约 |

## 9. 交接检查

- 包内测试：`1051 tests OK, 1 skipped`（约 85 s，不启动 Isaac）。
- 包内不含 `runs/` 实验数据、`agent_memory/`、大资产、`.codegraph/`、`presentation/`、`research/`。
- 包内保留本机绝对路径（`D:\isaac\...`），换机器要改路径。
- 包内不含 DeepSeek API key；密钥只从 `DEEPSEEK_API_KEY` 或本机 `~/.dsh/.credentials.yaml` 读取。
- 收到包后先核对 `MANIFEST.csv` / `MANIFEST.sha256`。
