# M5 数据与产物清单（论文画图 / 组会展示用）

> 更新时间 2026-11-28。**所有 run 的原始产物只增不删**：每次运行在 `runs/m4_2/<label>_<timestamp>/` 里独立落盘，没有任何脚本会覆盖历史 run（`EpisodeRecorder` 建目录用 `exist_ok=False`，重名直接报错）。
> 本文件只描述"东西在哪、怎么重新生成"，不复制数字；数字的唯一来源是 §2 的表。

## 1. 三层数据

| 层 | 位置 | 内容 | 规模（2026-11-28） |
|---|---|---|---|
| 原始 episode | `runs/m4_2/m5_*/` | 每步 `clouds/step_NNN.npz`（融合点云）、`rgb/step_NNN.png`、`vlm/step_NNN/attempt_00/{request_log,response_raw,decision}.json`、H 臂另有 `gui_shots/`、session 快照 | 23 个 episode，590 个点云，4,163 张图，560 个 VLM 审计步，1.51 GB |
| 台账 | `runs/registry.jsonl` | 一行一个 run：label / object / pose / condition / pair_id / model / policy / termination / steps_run / api_calls / wall_s / protocol_status / 产物绝对路径 | 13 行（会继续追加） |
| 汇总表 | `runs/experiments/matrix_summary.{csv,md}` | 一行一个格（物体×臂×模型）：终值 R@1/2/4、P@2、Chamfer、matched-call @8/@16/@32、终止原因、`final_source` | 由 §3 的命令生成，不手写 |

## 2. 数字的唯一来源

| 想画什么 | 用哪个文件 | 生成命令 |
|---|---|---|
| 成本-覆盖曲线 | `runs/experiments/{round1,round2}/curve_*.csv` | `scripts/evaluate_budget_curve.py` |
| 曲线图 | `runs/experiments/round{1,2}/fig_*.png` | `scripts/plot_budget_curves.py` |
| 终值表（论文主表） | `runs/experiments/matrix_summary.csv` + `.md` | `scripts/make_matrix_table.py` |
| 全量点云终值（无抽样） | `runs/experiments/round2/final_recall_full.csv` | `_scratch/final_recall_full.py` |
| 表示偏差（D 原始点 vs 体素化） | 命令输出 | `_scratch/voxelize_compare.py` |
| 逐帧增益（饱和证据） | 命令输出 | `_scratch/gain_tails.py` |
| D 臂行为（standoff/朝向） | 命令输出 | `_scratch/d_arm_behaviour.py` |

**口径**：曲线内部点用 60k 抽样（对 D 偏低 ≤1.7 pp），终值用全量点云；`precision` / Chamfer 只有抽样版本，不能跨臂比；跨臂主指标只有 `recall@2 cm`。

## 3. 一条命令重建全部表与图

```powershell
$py = "D:\isaac\sim62\Scripts\python.exe"
# 1) 每个 episode 的曲线（已评过的可跳过）
& $py scripts\evaluate_budget_curve.py --episode runs\m4_2\<episode> --out runs\experiments\round2\curve_<name>.csv
# 2) 汇总表（论文主表）
& $py scripts\make_matrix_table.py --markdown-out runs\experiments\matrix_summary.md
# 3) 图
& $py scripts\plot_budget_curves.py --csv runs\experiments\round2\curve_aircraft_merged.csv --out runs\experiments\round2\fig_aircraft_cross_arm.png --title "..." --annotate-zero
```

## 4. 报告（结论与口径）

| 文件 | 内容 |
|---|---|
| `M5_ROUND1_CROSS_ARM_REPORT.md` | aircraft 上 H vs D 首轮（gpt-6） |
| `M5_ROUND2_CROSS_OBJECT_REPORT.md` | 三物体 × 两臂 × 两模型全表、机制、饱和证据、表示偏差 |
| `M5_FIX_ROUND_REPORT.md` | P0 修复轮（§7 在线验证、§8 可达性修复、§9 停止语义） |
| `M5_EXPERIMENT_READINESS.md` | 10 条实验就绪度判据与修复清单 |
| `docs/M5_EXPERIMENT_PROTOCOL.md` | 预注册：2×2 设计、匹配成本主指标、威胁清单 |

## 5. 组会展示可用的现成材料

- 四曲线图 `fig_aircraft_cross_arm.png`：两条蓝线（H）几乎重合、红橙（D）分叉 → scaffold 抹平模型差异。
- 三物体对照图 `fig_chair_cross_arm.png`、`fig_mug_cross_arm.png`。
- 点云可视化：`runs/m5_agent/evaluation/aircraft_real4/open3d/view_3q.png`（早期 real4）；新 run 的点云用 `scripts/view_cloud.py <ply/npz>` 现场渲染。
- 每步 RGB / 深度 / 点云：`runs/m4_2/<episode>/rgb/`、`vlm/step_NNN/attempt_00/` 里就是模型当时看到的图。

## 6. 不要做什么

- 不要改 `runs/` 下已有 run 的文件名或目录结构（报告里的路径是证据）。
- 不要用 `evaluate_m4_2_runs.py` 的旧硬编码路径（`runs/m4_2_session/...`）取新 run；用 `registry.jsonl` 的 `session_dir`。
- 不要混用 `gt_coverage` / `est_coverage` / `completeness_score` 三个覆盖率口径。
