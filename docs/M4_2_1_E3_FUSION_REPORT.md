# M4-2.1 · E3 融合与逐步累积报告

**目的**：把「单帧好、最终云厚」拆开——量化**体素量化**与**多帧累积**各贡献多少，
以及**每一帧新增的体素**本身就是坏的，还是好帧被融合弄坏。

---

## 1. 方法

- 采集：`scripts/collect_m4_2_1_frames.py` 从已有 Session 的 `candidates_sNNNN.json` 选 feasible 候选
  （按族轮转），用真实 `IsaacPosePlanner` + `IsaacMotionBackend` 执行，逐帧落盘：
  depth/mask/rgb、内参、四种位姿、`cloud_frame_target_world.npz`、
  `frame_XXX_map_before.npz` / `map_after.npz`（state/dirs/done/lo/dims/res）、`frame_XXX_cloud_after.npz`。
- 分析：`scripts/analyze_m4_2_1_e3.py`
  - **A 独立**：每帧 target-only 点云直接对 GT 真实三角面求最近距离（`offline_eval.metrics`）。
  - **B 顺序融合**：按 `poses.mapping` 逐帧 `VoxelMap.update(...)`（与在线融合同一实现、同一 MapSpec），
    取 `surface_points()` 与保存的 `map_after` 对照，验证复现。
  - **C GT 位姿融合**：用 `poses.ground_truth` 替换 mapping（本仿真中二者一致，作为 sanity check）。
  - **累积曲线**：`frames[:N]`，N = 1/2/4/8/12/16/24。
  - **逐帧贡献**：`map_after.state==2 & ~map_before.state==2` 的体素中心，到 GT 最近距离；
    统计 `bad_fraction_2cm = P(d>2 cm)`、`thickness`（同 5 cm cell 内的法向散布）。
- 复现：

```powershell
cd D:\isaac\embodied_ai
& D:\isaac\sim62\Scripts\python.exe scripts\analyze_m4_2_1_e3.py --frames runs\m4_2_1\frames\a2mix18_20261118_214241
```

---

## 2. 结果：退化发生在体素化，且“坏帧”贡献坏体素

### 2.1 独立 vs 融合（12 个可用帧，A2 候选）

| 指标 | 独立单帧点云 | 顺序融合（mapping 位姿） |
|---|---|---|
| 点/体素数 | 每帧 ~3–6 k | 3,022 surface voxels |
| 精度 median | **2.06 mm** | **7.37 mm** |
| 精度 p90 | 4.51 mm | 17.86 mm |
| precision@2cm | **100%** | 92.8% |
| 厚度 median（5 cm cell） | — | 18.1 mm |

- 复现校验：重放 3,022 voxels vs 保存 3,041，`replay_to_saved` 中位/p90 = **0.0 / 0.0 m**（同一实现）。
- GT 位姿融合结果与 mapping **完全相同**（见 E2：本仿真 `ground_truth == actual`）。

### 2.2 累积曲线（同一批帧前缀）

| 帧数 | surface voxels | 精度 median | p90 | precision@2cm | 厚度 median |
|---|---|---|---|---|---|
| 1 | 875 | 6.70 mm | 17.2 mm | 93.9% | 17.1 mm |
| 2 | 1,181 | 6.84 mm | 16.1 mm | 95.5% | 18.6 mm |
| 4 | 1,530 | 6.57 mm | 14.7 mm | 96.5% | 17.9 mm |
| 8 | 2,573 | 6.40 mm | 14.9 mm | 97.2% | 16.7 mm |
| 12 | 3,022 | 7.37 mm | 17.9 mm | 92.8% | 18.1 mm |

**关键**：第 1 帧融合后精度就从 2.06 mm 掉到 6.70 mm——**量化地板占主导**。
2 cm 体素的半对角线约 1.7 cm，surface voxel 中心到真实表面的距离中位 ~7 mm 是必然的量级；
多帧只把 p90 从 17.2 → 17.9 mm 缓慢推高（新增 1–4 帧时反而略降，因为覆盖更连续）。
所以「厚度」的主因是 **voxel centre 表示**，不是「帧数太多」。

### 2.3 逐帧贡献：坏帧在哪

| 族 | 帧数 | 新增 surface voxels | 新增体素精度 median | `bad_fraction_2cm` |
|---|---|---|---|---|
| section | 5 | 982 | **13.2 mm** | **18.9%** |
| high | 3 | 791 | 6.9 mm | **0.0%** |
| overview | 3 | 441 | 9.1 mm | 2.6% |
| side_low | 1 | 67 | 8.0 mm | 0.0% |

逐帧极端案例：`frame_009`（section）新增 196 体素，中位 26.2 mm、**73% > 2 cm**；
`frame_000`（section）新增 540，中位 10.1 mm、9.8% 坏；`frame_007`（high）新增 406，中位 5.7 mm、0% 坏。

**结论**：`section` 视角不仅单帧精度差（E1：4.64 mm vs high 2.06 mm），
它**新增的体素**也最坏（13.2 mm、18.9% > 2 cm）。`high` 增量干净（6.9 mm、0% 坏）。
这把 E1 的“选视角”与最终云的“厚度/p90”直接连起来了。

### 2.4 全帧点签名偏移（D）

- 逐帧点云相对 GT 的有符号偏移：中位 |offset| 1.85 mm、p90 7.43 mm、bias +2.79 mm。
- 正 bias 说明 RGB-D 反投影整体略偏向相机一侧（约 +3 mm），与深度量化 + 视差一致；
  这是**系统性小偏置**，不是 A/B 组差异的来源。

---

## 3. 与组级结果的关系

| 组 | 单帧精度（E1） | 最终 precision@2cm | 最终 p90 | 主要视角族（E4） |
|---|---|---|---|---|
| A0/A1/A2/A3 | 4.6–5.9 mm | 72.6–74.9% | 35.8–37.8 mm | overview/section 主导（51/78） |
| B0 local | 1.44 mm | 96.2% | 15.8 mm | local/patch（8/6） |
| B1 mock | 1.71 mm | 91.0% | 19.4 mm | patch（24） |

- 量化地板（~7 mm / p90 ~15–18 mm）对所有组相同，**不能解释** A 的 p90 36–38 mm。
- A 的额外退化来自 `section/overview` 这类远、大视锥视角：单帧差 2–3 倍 + 新增体素 19% 坏，
  两者叠加正好把 p90 从 ~16 mm 推到 ~36 mm。
- B0 用更少的帧（15）却更准，因为它的 local/patch 视角近距离、单帧 ~1.4 mm，增量体素干净。

## 4. 修复方向（进入 Phase 6）

按证据，修复应落在**候选生成/排序与视角选择**，而不是删点或改融合：

1. **候选几何质量先验**：用工作距离（`standoff_m`）估计预期深度误差，作为与覆盖率增益**并列**的排序项；
   不再让大视锥远机位仅凭“翻 done 体素数”取胜。
2. **公平可行性预算**：M4-2 中 `direction_gap` 41/41 因 `feasible=null` 被跳过；应保证各族都有检查配额。
3. **Prompt 暴露质量先验**：给 VLM 每行候选的 `standoff_m`、`geometric_quality_prior`、`quality_adjusted_gain`，
   要求“增益接近时优先质量”，并明确 free-unknown 不是表面。
4. **记录缺陷**（与几何无关但影响复算）：`decision_id` 覆盖、`agent_memory/maps` 跨 episode 撞号、
   `session_link_report` 只查存在性——需单列修复并标注。

## 5. 局限

- 12 帧来自 A2 Session 的候选（含 4 族），不是全组扫描轨迹；`direction_gap`/`local` 帧未纳入本轮。
- 体素量化误差依赖 map res=0.02；本报告不主张换分辨率，只把它标为共同地板。
- 未做鲁棒融合（加权/置信度）实验：任务禁止以删离群点提 precision，且本报告已证明瓶颈在选视角。

## 6. 产物

- `runs/m4_2_1/frames/a2mix18_20261118_214241/`（12 可用帧 + manifest）
- `runs/m4_2_1/e3/e3_summary.json`（独立/融合/复现/厚度/累积/逐帧贡献/族别）
- `runs/m4_2_1/e3/` 下的重放云与日志
