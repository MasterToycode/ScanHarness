# M4-2.2C — 实验报告（离线分辨率扫描 + C0/C1/C2）

- 性质：**固定观测离线重建**（同一批帧、同一 pose、同一 bounds），不是在线扫描，不能外推为闭环收益。
- GT：只在评价段读取（`--gt assets/aircraft_fuselage_s3_gt.obj --gt-lift 0.45`），融合路径无 GT 入口。
- 种子/重复：单次；下表是探索性证据。

## 1. 分辨率扫描（A 类，固定观测）

### 1.1 三 episode 批次（`runs/m4_2_2c/resolution/res_run1/`，6/4/6 帧）

| r (m) | surface 体素 | recall@1/2/4cm | precision@1/2/4cm | F1@2cm | 中位/p90 (mm) | chamfer L1 (mm) | 内存 (MiB) | 融合中位 (ms) |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 173 | 0.012 / 0.087 / 0.539 | 0.312 / 0.457 / 0.720 | 0.146 | 22.9 / 53.8 | 31.9 | 0.40 | 2.80 |
| 0.04 | 743 | 0.043 / 0.402 / 0.943 | 0.341 / 0.726 / 0.973 | 0.517 | 13.7 / 29.6 | 19.1 | 3.08 | 3.39 |
| 0.02 | 3040 | 0.357 / 0.838 / 0.944 | 0.623 / 0.864 / 0.996 | 0.851 | 7.9 / 22.4 | 12.5 | 21.13 | 7.85 |
| 0.01 | 11330 | 0.658 / 0.841 / 0.941 | 0.692 / 0.911 / 0.998 | 0.875 | 5.3 / 19.1 | 10.2 | **168.73** | 40.15 |

### 1.2 单 episode（`res_isaac3_4f`，4 帧，与上表同趋势）

| r (m) | recall@2cm | precision@2cm | 中位 (mm) | 内存 (MiB) | 融合 (ms) |
|---|---|---|---|---|---|
| 0.08 | 0.0888 | 0.5195 | 17.9 | 0.30 | 2.5 |
| 0.04 | 0.3649 | 0.7382 | 13.3 | 2.30 | 2.7 |
| 0.02 | 0.7718 | 0.9573 | 6.9 | 17.95 | 7.0 |
| 0.01 | **0.7790** | 0.9975 | 5.0 | **142.28** | 34.6 |

**结论 1（关键）**：recall@2cm 在 2 cm→1 cm 之间几乎饱和（0.838→0.841；单 episode 0.7718→0.7790），
而内存 ×8、融合耗时 ×5。**继续细化分辨率买不到 recall**，只买到 precision 的轻微提升（0.864→0.911）
与更小的点间距 → 这正是 M4-2.1 E3 观察到"融合后 7 mm 地板"的来源：2 cm 体素已接近该场景的
信息上限（受深度噪声/视角/covering 限制，而不只是量化）。

**结论 2**：0.04 m 起 recall 才可用（0.40），0.08 m 基本不可用（0.09）；粗层不能当几何。

## 2. C0 / C1 / C2（`runs/m4_2_2c/c_run2/report.json`，3 episodes）

| 变体 | 可查询表面点 | recall@2cm | precision@2cm | F1@2cm | chamfer L1 | 内存 (MiB) | pass2 融合 (ms) | 序列化 |
|---|---|---|---|---|---|---|---|---|
| C0 单分辨率 0.02（VoxelMap） | 3184 | 0.840 | 0.869 | 0.847 | 12.0 mm | 24.20 | 8.26 | — |
| C1 coarse+fine（全部表面粗格） | 3185 | 0.840 | 0.869 | 0.847 | 12.0 mm | **12.37** | 3.40 | 394 KB |
| C2 自适应（64 粗格） | 628 | **0.234** | 0.828 | 0.366 | 21.0 mm | 12.37 | 4.02 | 303 KB |

补充：C1 的 `gt_allocation_ceiling_conservative` = 0.936（GT 落在 fine 分配粗格内的比例），
C2 = 0.211；C1 的 fine-only 指标与 C0 完全一致（同一 0.02 网格、同批帧）。

**结论 3（C1 的真实收益）**：在**同等精度**下，multires 内存为 24.20 → 12.37 MiB（−49%），
pass2 融合 8.26 → 3.40 ms；原因是 fine 层只存 state+count（3 B/体素），不像 `VoxelMap` 存
dirs+done（6 B/体素）。序列化后 394 KB，npz 往返状态/计数/分配逐项相等。

**结论 4（C2 的失败）**：只给 64 个粗格分配细层时，GT 覆盖率上限 21.1%，全局 recall 从 0.84
掉到 0.23；precision 几乎不变（0.828）。**降的不是质量，是覆盖**。这说明：
- 自适应分配若没有"覆盖兜底"，用全局 recall 衡量会灾难性下降；
- 评价自适应策略必须同时报告 `allocated_fraction` / ceiling，否则会把覆盖不足误读为几何变差；
- 当前 64 格上限对整机扫描太小（167–182 个表面粗格），实际部署需要按 surface cell 数动态给预算。

**结论 5**：粗层中心不能替代表面点。C2 的 `coarse_only` 区域只贡献 coarse cell 中心（8 cm 间距），
在 2 cm 容差下几乎全部 miss；这是表示能力问题，不是融合问题。

## 3. 图（`runs/m4_2_2c/render/figures/`）

| 文件 | 内容 | 读图结论 |
|---|---|---|
| `resolution_curves.png` | accuracy / distance / memory vs r | recall 在 2 cm 饱和；内存 18→142 MiB 陡增 |
| `coarse_fine_scatter.png` | 粗/细中心 XY 与 XZ | 细层在分配粗格内形成密集条带，粗层只在细格外出现 |
| `allocation_map.png` | 粗格分配（fine / coarse_only） | C1 几乎全覆盖，C2 只覆盖局部一段 |
| `memory_tradeoff.png` | C0/C1/C2 内存 vs recall | C1 在同等 recall 下内存减半；C2 在右下角（省内存但覆盖崩） |
| `multires_coarse_fine.ply` | 点云（粗灰/细橙） | 可用 Open3D/MeshLab 打开 |

## 4. 在线 C1 mirror（M4-2.2C 在线部分，本轮新增）

目的：验证 coarse+fine 层在**真实在线观测流**上可运行、不碰决策、并测出每帧开销。
实现：`agent_harness/multires/online.py::OnlineMultiresMirror` + `AgentScanLoopV2._update_multires`
（`LoopConfigV2.multires_mirror`，默认关闭）。mirror 在 `simulator.update()` 之后读**同一帧**
`sensor`，用 `poses.mapping` 反投影为世界点后调用 `integrate_observation(fine_allowed=None)`
（即 C1：全部表面粗格都开细层），**不进入 policy / StopGuard / 候选收益**。

实验（`--policy mock_agent --max-steps 12 --multires-mirror --no-session`）：
episode `runs/m3_2_2/m4_2_2c_online_c1d_20261119_025212`。

| 指标 | 数值 |
|---|---|
| 步数 / 成功执行 | 12 / 9（第 10–12 步为上游底盘执行失败，与本模块无关） |
| 终止 | `STOP_EXECUTION_FAILURE`（3 连续执行失败） |
| mirror 更新次数 | 12（最后 3 次 map_version 未变，被 `skipped_version` 去重、0 新增） |
| 有效帧 mirror 耗时 | 中位 **3.7 ms**，p90 4.3 ms，max 8.3 ms（逐帧 3.5–8.3 ms） |
| 粗层 surface cells | 173 |
| 细层 surface cells | 2969 |
| mirror 内存（数组 nbytes） | **9.82 MiB** |
| mirror npz | 115,636 B |
| loop errors | `[]` |

含义与限制：
- 3.7 ms/帧是"额外跑一套双分辨率层"的代价；离线同帧对照（C0 8.26 ms / C1 3.40 ms，
  `runs/m4_2_2c/c_run2/`）仍是内存与耗时的受控比较；在线数字只证明可承载、不改变决策。
- 这不是 C0–C2 的策略级在线对照：没有任何策略读取 multires（自适应 C2 依 B 的否定结论
  reliability 不可用，未接入）。因此"自适应分辨率能否提升在线覆盖"仍**没有答案**，报告不宣称。
- 执行失败来自冻结的 M2-B4 运动链（M4-2 同样症状），不由 mirror 引入。

## 5. 局限与未做

- **在线 C0–C2 策略对照未跑**：C1 mirror 已在真实在线流上跑通（见 §6），但没有策略会读 multires 摘要，因此"自适应分配能否提升在线覆盖"本轮没有答案。
- 单次种子、少量 episode；分辨率扫描用固定帧数（6/4/6），不同分辨率下体素数不可直接比较。
- `sqrt(3)·r/2` 只是量化上界；1 cm 档的召回提升主要来自更少的 miss（GT 采样到最近点的距离），
  不代表表面更准（precision@1cm 提升有限）。
- 内存按 numpy 数组 nbytes 实算，不含 Python 对象/索引开销；真实进程 RSS 会更高。
- C2 的分配评分只在占位意义上用了 complexity/boundary（geometry 证据有限），不是调优后的策略。

## 6. 下一步建议

1. **把 multires 接入在线闭环**（C0–C2 真实扫描），先固定 fine 预算为"全部表面粗格"（C1）验证
   端到端不影响 M2-B4 运动与 StopGuard，再开自适应；
2. 自适应预算改为"按 surface cell 数比例"而非固定 64，并把 `allocated_fraction` 喂给
   Snapshot/StopGuard，避免把覆盖不足误判为完成；
3. 若要继续追精度，应先处理深度噪声/多视角一致性（M4-2.2B 的 cross-view 与 E3 的融合策略），
   而不是把分辨率降到 1 cm；
4. 持久化：把 multires sidecar 登记进 `step.json.sections`，纳入 SessionIntegrity 校验。
