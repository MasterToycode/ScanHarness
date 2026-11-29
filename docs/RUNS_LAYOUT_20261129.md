# runs/ 布局与数据台账（2026-11-29）

整理目标：让 `runs/` 可导航，同时**一个真实模型调用的证据都不动、不删**。
本文是布局的唯一权威说明；数字均为 2026-11-29 17:2x 实测。

## 1. 结果（前 → 后）

| 指标 | 整理前 | 整理后 |
|---|---|---|
| 顶层目录 | 39 | 32 |
| 占用 | 约 5.5 GB | 4 865.6 MB |
| `runs/m3_2_2`（M3/M4 mock 会话库） | 1 789.6 MB / 6 236 文件 | 1 248.9 MB / 3 658 文件 |
| `request_log.json`（真实调用证据） | 1 151 | 1 151（不变） |

- **归档（不删除）**：79 个目录 / 3 692 文件 / 637.8 MB → `D:\isaac\_archive\embodied_ai_runs_20261129\`，逐条清单在该目录的 `MANIFEST_20261129.json`（含 from/to/reason）。
- **删除**：249 个空目录与转换器临时目录（`.convert-*`），零数据。
- **未移动**：所有含 `request_log.json` 的目录；所有被 git 跟踪文件（代码/报告/配置）按名字引用过的目录。

## 2. 保留了哪些、为什么

| 位置 | 内容 | 为什么不能动 |
|---|---|---|
| `runs/m4_2/m5_*`（23 个） | 2026-11-27→29 的真实 API episode（H/D × deepseek/gpt6） | `M5_ROUND2_CROSS_OBJECT_REPORT.md`、`docs/M5_DATA_INVENTORY.md` 等按完整路径逐行引用；`docs/M5_DATA_INVENTORY.md` 明确写了 `runs/m4_2/m5_*/` 的产物结构 |
| `runs/m4_2/m4_2_A0..A3`、`B0/B1`、`m431_*` | M4 时代 API 与运动诊断 | `scripts/analyze_m4_2_1_e1.py`、`e2.py` 里写死名字；`docs/harness_atlas/source_manifest.json` 按路径引用 |
| `runs/m1b1_canonical_20261113_145240` | M1-B1 融合 canonical | 演示脚本硬引用 |
| `runs/m4_2_session`、`runs/m4_vlm_scan` | 会话/标定/配对实验根 | `evaluate_m4_2_runs.py`、`run_m4_2_ablation.py`、`fit_completion_gate.py`、`run_m5_paired_experiment.py` 的默认写/读根 |
| `runs/m5_agent`、`runs/m5_generic` | M5 早期 agent 与 generic 实验（含 12 / 43 次真实调用） | `tests/test_m5_vlm_io.py`、`test_m5_vlm_input_contract.py` 读取 real4 快照；generic 里有 2 个真实 API run |
| `runs/m3_2_2/scan_session/run_m5_*` | M5 generic/legacy 20 步会话镜像 | 与 `runs/m5_generic/experiments/` 配对，删了只能重跑 |

归档掉的是 M3/M4 时代的 mock 调试会话（`run_r2_1_*`、`run_r5_2_*`、`run_d1_*`、`run_stageC*`、`run_b2a_*`、`run_m4_2_1_C3*`、`run_m431_A0/A1/GT_A0/A1`）与 4 个 `m5_*_revision_20261126`（报告/PPT 重渲染产物，不是实验）。这些目录里 **0 个 `request_log.json`**，且没有任何被跟踪文件按名字引用它们。

`runs/ppt_m5` 不是实验数据，已移到 `presentation/ppt_m5_assets/`。

## 3. 新 run 落在哪里

- `scripts/run_round2_queue.py` 的两条臂现在都显式传 `--episode-root runs/m5_v2`（`EPISODE_ROOT` 常量）。新协议（protocol v2）的 episode 全部写到 `runs/m5_v2/`，不再往 `runs/m4_2/` 里混。
- 直接调入口脚本时同理：`--episode-root runs\m5_v2`（`run_m4_2_live_scan.py:344`、`run_direct_scan.py:150` 都支持）。
- 恢复检测不受影响：`runs/registry.jsonl` 是固定路径，`run_round2_queue.py` 的 `completed_pairs()` 照旧按 registry 判断。

## 4. 怎么找东西

```powershell
# 全量台账（185 行：path/epoch/files/mb/api_calls/cited_by/container）
& D:\isaac\sim62\Scripts\python.exe scripts\inventory_runs.py --top 20

# 某个 run 有没有真实模型调用（唯一可靠判据）
Get-ChildItem runs\<dir> -Recurse -File -Filter request_log.json | Measure-Object

# 注册表（每次 run 一行：label/scene/model/termination/steps/api_calls）
Get-Content runs\registry.jsonl | Select-Object -Last 5

# 归档区找回
Get-Content D:\isaac\_archive\embodied_ai_runs_20261129\MANIFEST_20261129.json
```

台账列含义：
- `api_calls`：该目录下（递归）`request_log.json` 的个数。容器行（`runs/m4_2`、`runs/m5_agent` …）是**含子目录**的合计，会与子行重复计数，不要相加。
- `cited_by`：目录名是否出现在任何被 git 跟踪的文件里（1 = 有引用，动之前先看引用）。
- `epoch`：m1…m5，取自目录名前缀。

## 5. 以后整理时的规矩

1. 先跑 `scripts/inventory_runs.py`，再决定动谁；`cited_by=1` 或 `api_calls>0` 的目录**不动**。
2. 只归档、不删除；归档目标带 `MANIFEST`（from/to/reason）。
3. 只有「零文件」或 `.convert-*` 临时目录可以直接删。
4. 新实验一律新根（`runs/m5_v2`，下一轮就是 `runs/m5_v3`），不要复用旧容器名。
