# M4-2.1 · 实现报告

**范围**：M4-2.1 Root Cause Diagnosis 的代码与数据管线改动。目标不是提高某一个数字，而是让「为什么 A 组点云更厚」
可测、可复算，并把修复落在**候选生成/排序**这一层，而不是事后删点。

---

## 1. 交付清单

| 类型 | 文件 | 行数/规模 | 作用 |
|---|---|---|---|
| 采集 | `scripts/collect_m4_2_1_frames.py` | 314 → 321 | 从既有 Session 读候选，真实执行并逐帧落盘（depth/mask/rgb/内参/四种位姿/融合前后地图对/云对） |
| 采集辅助 | `scripts/prepare_m4_2_1_pose_replay.py` | 新增 176 | 把 legacy greedy 等「无候选池」的 episode 转成 pose replay 候选目录（decision 优先、world_state 兜底） |
| 分析 | `scripts/analyze_m4_2_1_e1.py` | 353 | 单帧几何：GT KD-tree 沿轴残差 + 单帧点云精度 |
| 分析 | `scripts/analyze_m4_2_1_e1_summary.py` | 新增 155 | 分组/距离/入射角效应，剔除低目标占比帧 |
| 分析 | `scripts/analyze_m4_2_1_e2.py` | 既有 | 命令 vs 到达位姿误差 |
| 分析 | `scripts/analyze_m4_2_1_e3.py` | 264 → 345 | 独立/融合/GT 位姿对照、复现校验、累积曲线、逐帧贡献质量、族别 |
| 分析 | `scripts/analyze_m4_2_1_e4.py` | 1,880（子代理） | 候选预测 vs 实际、族别校准、prompt 顺序、free/surface 行为 |
| 对比 | `scripts/compare_m4_2_1_clouds.py` | 新增 105 | 同一 GT 采样集上算 A0/A3/B0/B1/C3 的 recall/precision/F1/p90 |
| 可视化 | `scripts/render_m4_2_1.py` + `visualization/m4_2_1/` | 440 + 684（子代理） | 六组最终云、GT 叠加、双向热力图、逐步增长（62 PNG） |
| 修复 | `agent_harness/candidates.py` | 1,035 → 1,120 | 距离质量先验、quality-aware 排序、各族公平可行性预算 |
| 修复 | `agent_harness/world/snapshot.py` | 1,402 → 1,412 | 候选行新增 `geometric_quality_prior`（向后兼容，契约新增可选字段） |
| 修复 | `agent_harness/vlm_live.py` | 1,227 → 1,262 | Prompt 候选表新增 `geometric_quality_prior` / `quality_adjusted_gain` 与三条口径注释 |
| 测试 | `tests/test_m4_2_1_candidate_quality.py` | 新增 8 用例 | 先验单调性/参考点/关闭/下限；排序；默认开关；可回退 M4-2 行为 |
| 测试 | `tests/test_m3_2_2_snapshot.py` | 1 处更新 | 候选字段集合加入 `geometric_quality_prior` |

**未修改**：`m2b/**`、`rgbd_recon/**`、M3-1/M3-2.2 契约（`ScanDecisionV2`、`DecisionValidator` 语义、
`LiveWorldToolRegistry` 工具集合）、MotionBackend 接口、RGB-D 反投影/融合实现。
M4-2 原始 Session（`runs/m4_2_session/**`）只读，未覆盖。

## 2. 关键改动语义

### 2.1 距离质量先验（F1）

```python
quality_prior_for(config, standoff_m) = clip((reference_m / standoff_m) ** 2, 0.05, 1.0)
```

- `reference_m` 默认 0.45 m（E1 中 0.30–0.40 m 段单帧精度 1.65 mm、0.55–0.60 m 段 10.4 mm 的拟合拐点附近）。
- 该先验是**先验而非测量**：不写 `predicted_*_gain`，只新增 `geometric_quality_prior` 与
  `quality_adjusted_gain = predicted_total_gain × prior`，并在 prompt 注释里明确“不是测量”。
- `quality_prior_reference_m=None` 时完全退回 M4-2 行为（1.0）。

### 2.2 Quality-aware 排序（F2）

- 候选池在生成末尾按 `total_gain × prior` 降序、再按 motion cost 升序稳定排序。
- 影响的是 snapshot 的 48 条候选窗口与 prompt 的前 14 行，不改变候选集合本身、不删候选。
- 与 `pool_share` 正交：legacy pool 与几何种子各自轮转后统一参与排序。

### 2.3 公平可行性预算（F3）

- M4-2 的 48 次 `check_candidate` 按全局顺序消耗，`direction_gap` 41/41 变成 `feasible=null`，
  被 snapshot 的 feasible 过滤与 VLM 的 “unchecked” 判读排除。
- 现在按来源分配配额：`quota = max(2, max_checks // n_sources)`，源内按原顺序检查；
  超出配额的候选保持 `feasible=None`（诚实未检查），但不会挤掉其他源。

### 2.4 Prompt 口径（F4）

新增每行候选字段：`standoff_m`、`geometric_quality_prior`、`quality_adjusted_gain`；
新增注释三条：free-unknown 不是表面；prior 是距离先验不是测量；增益接近时优先质量。
未改 JSON 输出契约（仍是 `ScanDecisionV2` 无控制字段）。

## 3. 已知缺陷与处理状态

| 缺陷 | 影响 | 状态 |
|---|---|---|
| `decision` 文件名用 `decision_id` → 同 episode 覆盖（A0 step0 被 step7 覆盖等） | 逐步决策重建不全 | **未修**（需改 `vlm_live.py` 落盘命名与 session 索引，单独提） |
| `agent_memory/maps` 按 episode 从 0 递增，跨 episode 撞号 | A0/B0 地图快照为 0 | **未修**（同上，属记录层） |
| `session_link_report` 只查文件存在 | “ok:true” 不代表内容对 | **未修**（建议加 JSON 解析与字段校验） |
| A0/A1/A2 提前终止（契约拒绝/执行失败） | 组间步数不可比 | 已用「12 步同预算」子集与 E1 单帧对照规避；正式矩阵需按任务要求 ≥3 重复 |
| `--save-map` 未默认开 | 首次 C3 运行无点云 | 已用 `--save-map` 重跑（C3b） |

上述三项记录缺陷不影响几何结论（E1/E3 用独立落盘的帧与地图对），但影响“逐步 Session 回放”的完整性，
已写入 `M4_2_1_FAILURE_ANALYSIS`（见实验报告 §6）。

## 4. 验证

- 新增测试 8 例 + snapshot 字段更新 1 处：`Ran 719 tests in 67.2s OK`（原 711 + 8）。
- 修复前后 12 步同预算对照（thinking=off）：

| | precision@2cm | p90 | recall@2cm | F1@2 |
|---|---|---|---|---|
| A0（原版） | 74.9% | 37.8 mm | 78.6% | 76.7% |
| C3 修复（r1） | **93.0%** | **18.1 mm** | 83.6% | 88.0% |
| C3 修复（r2） | 93.1% | 17.9 mm | 87.9% | 90.4% |
| C3 修复（r3） | 93.0% | 18.1 mm | 83.6% | 88.0% |

- 36 步 C3：recall@2cm 96.0%、precision 86.5%、F1 91.0%、p90 22.1 mm（A3 35 步：82.9/73.3/77.8/36.1）。
- GUI 与真实 API 均为真实调用：`runs/m4_2/m4_2_1_C3*`、`runs/m4_2_1/*.log`，每步 `vlm/step_XXX/` 有请求/响应/决策/校验。

## 5. 四态表（任务要求：已实现 / 已测试 / 已接线 / 已在 Isaac 运行）

| 功能 | 已实现 | 已测试 | 已接线 | 已在 Isaac 运行 |
|---|---|---|---|---|
| 逐帧采集（depth/mask/位姿/地图对） | ✅ | ✅（采集 12 帧并复现融合） | ✅ collector | ✅ |
| E1 单帧几何 | ✅ | ✅（125 帧 + 12 帧） | 离线 | ✅（离线读 Isaac 帧） |
| E2 位姿误差 | ✅ | ✅（139 行） | 离线 | ✅ |
| E3 融合/累积/贡献 | ✅ | ✅（复现 0.0 m） | 离线 | ✅ |
| E4 候选决策分析 | ✅ | ✅（子代理 5 图） | 离线 | ✅ |
| 距离质量先验 | ✅ | ✅（8 例） | ✅ provider → snapshot → prompt | ✅（C3 三次 + 36 步） |
| 公平可行性预算 | ✅ | ✅（开关默认） | ✅ provider | ✅ |
| Quality-aware 排序 | ✅ | ✅ | ✅ provider | ✅ |
| Prompt 质量字段 | ✅ | ✅（契约字段更新） | ✅ vlm_live | ✅ |
| 记录缺陷修复 | ❌ | ❌ | ❌ | ❌（单列下批） |
| 4 思考等级 × ≥3 重复 × 36 步 | 部分（C3 off 3×12 + 1×36；A0–A3 各 1 次） | — | ✅ | 部分 |

## 6. 复现命令

```powershell
cd D:\isaac\embodied_ai
# 单帧几何（125 帧历史 + 分组/距离效应）
& D:\isaac\sim62\Scripts\python.exe scripts\analyze_m4_2_1_e1.py --source memory --out runs\m4_2_1\e1_memory --stride 6
& D:\isaac\sim62\Scripts\python.exe scripts\analyze_m4_2_1_e1_summary.py
# 位姿误差
& D:\isaac\sim62\Scripts\python.exe scripts\analyze_m4_2_1_e2.py --out runs\m4_2_1\e2
# 定向采集 + 融合/累积/贡献
& D:\isaac\sim62\Scripts\python.exe scripts\collect_m4_2_1_frames.py --source-session runs\m4_2_session\scan_session\run_m4_2_A2_thinking_high_20261118_181824\m4_2_A2_thinking_high_20261118_181824 --candidate-steps 0,10,20,28 --limit 18 --label a2mix18
& D:\isaac\sim62\Scripts\python.exe scripts\analyze_m4_2_1_e3.py --frames runs\m4_2_1\frames\a2mix18_20261118_214241
# GT 对比（含修复后）
& D:\isaac\sim62\Scripts\python.exe scripts\compare_m4_2_1_clouds.py --clouds "A0=runs/m4_2/m4_2_A0_thinking_off_surface.npz" "C3=runs/m4_2_1/C3_off36_surface.npz" "B0=runs/m4_2/m4_2_B0_local_greedy_surface.npz" --out runs/m4_2_1/gt_compare_c3.json
# 修复后真实闭环
& D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_live_scan.py --policy deepseek --thinking off --max-steps 12 --label m4_2_1_C3r1 --save-map runs\m4_2_1\C3r1_surface.npz
```
