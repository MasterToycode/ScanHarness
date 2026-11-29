# ManiSkill 具身扫描 → Isaac Sim 迁移审计与模块设计

> **一句话结论**：旧项目的**地图/前沿/打分/候选生成/运动校验/失败恢复**这套算法骨架值得整体搬到 Isaac，但**视角册子（make_schedule）不是 NBV**——39 张里 37 张由预生成册子决定、贡献 98.1% 的 GT 覆盖。迁移必须把"册子顺序"换成"在线打分 + 全局排序"，否则只是把同一段固定脚本换个仿真器重跑。
>
> 本文件只做审计与设计，**未修改任何代码**，也未写入 `D:\embodied-scanning`。

---

## 0. 审计范围与基线

| 项 | 值 |
|---|---|
| 被审项目 | `D:\embodied-scanning`（SAPIEN 3.0.1 / ManiSkill 3.0.1，Python 3.13） |
| 审计方式 | 静态阅读 + 读冻结产物 `artifacts/aircraft_p4_ac/`，未运行仿真、未改文件 |
| 代码基线 | git `HEAD = 9fddd6b`；工作区 4 个未跟踪项（`.codegraph/`、`docs/ISAAC_RGBD_RECON_NOTES.md`、`docs/RESEARCH_REVIEW_AND_PLAN_2026-11-07.md`、`wenda_pic/`），**受版本控制的代码干净** |
| 行号口径 | 全部为**当前工作区**行号（`agent.py` 1229 行、`perception.py` 1207 行、`motion_planner.py` 2129 行、`view_planner.py` 724 行、`scanmap.py` 417 行、`controller.py` 324 行、`mobile_arm.py` 1096 行） |
| 迁移目标 | `D:\isaac\embodied_ai`（Isaac Sim 6.2.0，`rgbd_recon/` 已含 M1-A/B0/B1/M2-A 能力） |
| 冻结实验 | `artifacts/aircraft_p4_ac/`：39 视角、GT 覆盖 0.560125、自估 0.565355、停机上因"③ 层连续 12 次规划失败" |

> ⚠️ 第 3 节引用的历史缺陷编号（P3-D5、P4-A1 等）来自项目自带审计文档：`docs/AUDIT_ONLINE_DECISION_2026-11-12.md`（224 行）、`docs/AUDIT_BASE_ASTAR_2026-11-12.md`（105 行）、`docs/P4_12_A1_SELFFILTER.md`、`docs/P3_01b_gain_prediction.md`。凡引用文档结论而非我直读代码的，均标注 **[据 docs]**。

---

## 1. 现状全景

### 1.1 六层架构（`run_scene.build_stack`，`run_scene.py:88-130`）

```
┌─ ① TaskPlanner  task_planner.py:22     目标/停止/模式（SURVEY / SEED / REFINE）
├─ ② ViewPlanner  view_planner.py:114    候选视角生成 + 打分（册子 + 前沿 + 侦察）
├─ ③ MotionPlanner motion_planner.py:463 升降 × 底盘 × IK × 路径 × 轨迹 的可行性
├─ ④ Controller   controller.py:91       按 Plan 逐控制步执行 + 回读实际 TCP
├─ ⑤ SimBackend   sim_backend.py:53      SAPIEN 相机 → RGBD(depth/K/pose)
└─ ⑥ Perception   perception.py:342      RGB-D → 体素地图 → 前沿/法线/打分
         └─ ScanMap  scanmap.py:131      unknown/free/surface + 26 方向观测掩码
```

装配顺序是**逆依赖**（⑥ 先建，① 最后建再由 `ScanAgent` 串起来）：`run_scene.py:98` 建 ScanMap/Perception → `:102-103` Scanner/SimBackend → `:106` ViewPlanner → `:115` Controller → `:118` MotionPlanner → `:121` TaskPlanner → `:126` ScanAgent。

### 1.2 场景契约（`types.py`，全项目唯一接口文件）

| 常量 | 值 | 影响 |
|---|---|---|
| `ScannerSpec.width/height` | 320 × 240 | 深处 4 cm 体素下每像素射线密度足够；Isaac 640×480 会翻倍点数 |
| `fovy_deg` | 65.0 | 视锥判据；Isaac M1-B0 用 focal/aperture 得 ≈39.6° HFOV，**不可照搬** |
| `standoff_min/max` | 0.45 / 0.85 m | 候选距离窗；对 0.57 m 的 Isaac 机身过大 |
| `max_incidence_deg` | 60.0 | 闸 B 与评分共用 |
| `depth_tol` | 0.006 m | GT 遮挡容差（`max(depth_tol, 2%·z)`） |
| `ScannerMount.offset_m` | 0.10 m，**TCP 局部 +X = 视线** | Isaac 是 tool +Z = optical +Z、offset 0.08（`robot/camera_mount.py:16`），**安装变换必须重写** |
| `AircraftSpec.length/radius` | 9.0 / 0.85 m | 旧工件是 9 m 机身；Isaac 机身 0.573 m，**所有长度阈值需按比例重标** |

---

## 2. 问题 1：精确调用链（函数名 + 文件:行）

主循环 `ScanAgent.run`（`agent.py:828`）每轮做一次完整的"决策 → 规划 → 执行 → 感知"闭环：

| # | 跳 | 函数（文件:行） | 关键点 |
|---|---|---|---|
| 1 | 入口 | `ScanAgent.run` `agent.py:828` | 循环体 828–1105；`while` 内先汇总状态（约 `:834`） |
| 2 | 任务决策 | `TaskPlanner.step` `task_planner.py:77` | 返回 `Goal`（`:53`），只吃自估量 |
| 3 | 换遍 | `ViewPlanner.new_pass` `view_planner.py:191` | `Goal.restart_survey` 为真时由 `agent.py:849` 调用 |
| 4 | 侦察 | `ViewPlanner.scout_view` `view_planner.py:611` | `agent.py:863`（换侧后一次） |
| 5 | 选视角 | `ViewPlanner.next_view` `view_planner.py:228` | `agent.py:871`；分派到 `survey_view:236` / `refine_view:475` |
| 6 | 册子候选 | `survey_view` `:236` → `_station_exists:325`、`_materialise_survey:339`、`_already_seen:680`、`_out_of_reach:659` | two_stage：只在 lookahead=5 窗口内取最大 |
| 7 | 前沿候选 | `refine_view` `:475` → `_cluster:523` → `Perception.local_plane` `perception.py:669` | 0.4 m 粗格 + 最远点采样 |
| 8 | 打分 | `_score` `view_planner.py:545` → `Perception.score_views` `perception.py:766` | **唯一调用点**（`:550`） |
| 9 | 运动规划 | `MotionPlanner.plan` `motion_planner.py:665` | `agent.py:891` |
| 10 | 升降阶梯 | `_lift_ladder` `:788` | 9 档 `0…0.80 m`，按"当前高度 → ｜Δz｜ → 走动"排序 |
| 11 | 单层规划 | `_plan_at_lift` `:1362` | 升降高度固定后的一层完整搜索 |
| 12 | 底盘站位 | `base_candidates` `:631` | 3 半径 × 2 侧 × 3 偏航 = 18 → 去重排序 |
| 13 | 站位预筛 | `_rank_candidates` `:830` | 依可达性/朝向筛，`max_ik_tries=4` |
| 14 | IK | `solve_ik_lifted` `:191` → `MobileArm.solve_ik` `mobile_arm.py:732` | 临时 `set_base` 求解再还原（`:1406-1414`） |
| 15 | 目标位本体碰撞 | `_body_collides` `:1925` → `_hit_mask` `:1895` → `Perception.count_surface_hits` `perception.py:639` | **只查地图 surface**，不含 GT |
| 16 | 终止净空闸 | `_terminal_clearance` `:1228`（`_plan_at_lift:1435`） | 默认 `0.0` = 整段跳过 |
| 17 | 底盘路径 | `plan_base_path` `:1628` → `_path_clear:1751` → `_astar:1984`（栅格 `_occ_grid:1935`） | 直线 → 保守 A* → 兜底 A* → blocked |
| 18 | 关节轨迹 | `_arm_path` `:2091`（收臂位 `_carry_pose:2081`）→ `_arm_collides_at` `:2115` | 收臂段 + 伸臂段 |
| 19 | 执行 | `Controller.execute` `controller.py:115` | `agent.py:966`；拒 `ok=False`/`collision=True`（`:268`） |
| 20 | 升降执行 | `_lift_step_zs` `:287` + `lift_checker`（`motion_planner.py:1219`）→ `_apply_lift` `:179` | 逐控制步，禁止瞬移 |
| 21 | 底盘执行 | `MobileArm.set_base` `mobile_arm.py:599` | 逐行 `path[1:]` 写 pose（运动学，不 step 物理） |
| 22 | 关节执行 | `MobileArm.apply` `mobile_arm.py:672` | 只写 `set_drive_target`，不 step |
| 23 | TCP 回读 | `MobileArm.tcp_pose_sapien` `mobile_arm.py:708` | 由 `self.qpos`（`:693`）正解 |
| 24 | 拍照 | `SimBackend.capture` `sim_backend.py:127` → `eye_target_from_tcp:74` → `AircraftScanner.place` `scanner.py:98` | 光心 = TCP + fwd·0.10（`:79`） |
| 25 | 观测 | `AircraftScanner.agent_observation` `scanner.py:116` | 返回 depth/K/`pose = OpenCV [R｜t]`/rgb/valid/eye |
| 26 | 建图 | `Perception.update` `perception.py:374` →（可选 `_a1_filter_depth:1171`）→ `ScanMap.update` `scanmap.py:205` | 见 §3.4 |
| 27 | 记账 | `views.note_executed` `:700`、`_GtEvaluator.frame` `agent.py:482` | GT 只写指标 |
| 28 | 台账 | `agent.py:1009-1091`（`METRIC_SEMANTICS` `:40`） | 四段/五段漏斗、`predicted_gain`、`pose_err` |

**关键事实**：`Perception.score_views` 在整个在线循环里**只有 `view_planner.py:550` 一处调用**；而 `ScanMap.score_views`（`scanmap.py:335`）**在线零调用**（据 AST 扫描 **[据 docs]**，我也在 `scanmap.py` 全文核对过：仅 `summary()` 读 `dirs`）。

---

## 3. 问题 2：核心算法逐项解剖

### 3.1 `Perception.score_views`（`perception.py:766-853`）——真正的在线 IG

**签名**：`score_views(cam_poses, fov_deg, wh, max_cells=6000) -> np.ndarray`

| 项 | 内容 |
|---|---|
| 输入 | `cam_poses = [(eye(3) 世界, R(3,3) 世界←相机)]`、`fov_deg=65`、`wh=(320,240)` |
| 内部数据 | `frontier_flat()`（`perception.py:627`）= `_discovered & ~_valid` 的体素中心（世界系）；`frontier_normals()`（`:706`）18 近邻批量 `eigh`；KDTree（`:661`） |
| 输出 | `(N,) float`：**每个候选能新覆盖的前沿体素个数**（不是面积、不是概率） |

算法六步（逐候选）：

1. **邻域检索**：以 1.35 m 半径在 frontier 点集上取候选附近子集（远区不参与，省时间）。
2. **视锥**：`fy = (H/2) / tan(fov/2)`、`cx=W/2, cy=H/2`（注意主点用 `W/2` 而非 `(W-1)/2`），把点投到像素，判 `0≤u<W, 0≤v<H`。
3. **距离窗**：`standoff_min ≤ z ≤ standoff_max`（0.45–0.85 m），逐点判。
4. **入射角**：`cos_inc = n·normalize(eye − p) ≥ cos(max_inc=60°)`。**P3-D5 修的就是这一步**：旧实现用**相机系**方向矢量点乘**世界系**法线，代码报 123、解析应为 1186，`corr = −0.023`，等于随机 **[据 docs]**。
5. **下采样**：`len > max_cells=6000` 时固定种子抽样，**抽样后的分数不回放**（`score/len*6000` 没做）→ 大视野候选被系统性低估 **[据 docs]**。
6. **遮挡**：从光心到体素做体素步进，命中地图 `SURFACE` 即判遮挡（只查已知表面，不查 GT）。

**输入输出闭环**：该分数经 `_score:556` 变成 `v.score = raw − lam_travel·travel`，再被 `refine_view:519` 取最大、被 `survey_view` 当 `n_expected` 与 `min_score=6` 比较。

**排序有效性实测（我从 `history.jsonl` 直接算的）**：

| 指标 | 值 | 解读 |
|---|---:|---|
| Spearman(`predicted_gain`, `new_gt`) | **0.752** | 排序信号**可用**——这是"应当复用该 IG"的硬证据 |
| Spearman(`predicted_gain`, `new_cells`) | 0.744 | 与自估口径一致 |
| Σ`predicted_gain` / Σ`new_cells` | 2 576 / 6 773 = **0.38×**（中位比 0.409） | **绝对标定偏小约 2.4 倍**：下采样不回放 + 仅计 frontier 数，导致只能当"相对排序"，不能当"预期新增量" |
| `predicted_gain=0` 的 4 帧的 `new_gt` 合计 | 175 | 0 分不等于 0 收益（越窗兜底帧），说明**打分之前应先过可行性/窗口闸** |

> 迁移含义：IG 用来排序是安全的；用来估"还剩多少增益"或做停机判据则必须先做尺度标定。

**三个必须一起迁的隐含契约**：
- 分数是**计数**，与 `frontier` 的体素分辨率强耦合（`MapSpec.res=0.04`）。换分辨率 = 换量纲。
- `min_score=6`（`view_planner.py:57`）是这个计数尺度的阈值，跟 `res` 绑定。
- 遮挡只对 `SURFACE` 生效；对 `UNKNOWN` 不做"未知即遮挡"的保守假设 → 会高估穿透未知区的视角收益。

### 3.2 `ScanMap.score_views`（`scanmap.py:335`）——在线零调用的死代码

它用**26 方向观测掩码**直接判"方向不兼容"（`sub_dirs & ~compat_bits[b] == 0`），不算入射角、不查深度窗，返回"可见且方向不互补的 frontier 数"。它和 3.1 是**两套不同口径**的 IG；冻结实验用的是 3.1。

**迁移结论：不要迁。** 它是"补扫方向不足"的判据，已经被 3.1 的入射角 + `_done_from_masks`（`scanmap.py:177`，`min_dirs=2` 且夹角 > 35°）覆盖。留着只会产生两套分数、两套阈值。

### 3.3 候选视角生成（三条产生器 + 两条死路）

| 产生器 | 函数 | 输入 | 输出规模 | 已知缺陷 |
|---|---|---|---|---|
| **巡检册子** | `make_schedule` `view_planner.py:158` | 工件轴线（`workspace_axis=(0,0,1.6)`）、`workspace_radius=1.0`、`sweep_stations_step=0.90`、`sweep_azimuths_deg=(0,30,−18,180,150,198)` | 第 1 遍 **90** 条（15 站 × 6 方位）；第 2 遍 **84** 条（0.45 m 错位、4 方位）；第 3 遍 0.225 m 错位 | **顺序写死**：方位在外、站位在内（先把 θ=0 的 15 个站扫完） |
| **前沿贪心** | `refine_view` `:475` + `_cluster:523` | `Perception.frontier_cells()`、`n_clusters=8` | ≤ 8 簇 × 2 符号 × 3 standoff = 48 | 只在 `n_frontier>0` 时可用；一处前沿簇只出一个视角 |
| **换侧侦察** | `scout_view` `:611` | 工艺轴线 + `radius_guess=0.6` | 24 方位 × 3 standoff = 72 | 只按"离底盘最近"再按分数；执行后 `_scout_done=True` 永久关闭 |
| ~~探索兜底~~ | `explore_view` `:562` | 前沿 + 窗口守卫 | ≤ `explore_budget=4` | `explore_fallback` 默认 **False**（`:572`），冻结集未用 |
| ~~强制视角~~ | `_forced_view` `agent.py` | 顶层兜底 | 1 | 仅在 `next_view` 返回 `None` 时 |

**`_materialise_survey`（`:339`）是"册子条目 → 具体位姿"的翻译层**：轴线点 + 方位方向 → `surface_tree.query(radius_guess=0.60)` 找最近表面 → `local_plane`（`:669`）→ `target = 0.5·(表面点 + 平面心)`、`from_map=True`、三个 standoff `(0.58, 0.68, 0.78)`。**找不到表面时走轴线兜底**：`normal = −d`、`D = workspace_radius + axis_standoff_extra = 1.00 + 0.68 = 1.68 m`（远超 0.85 m 窗口）→ **零收益**，却照样入队。冻结集里 4 张（v1/v18/v19/v29）就是这样来的。

### 3.4 未观测区域 / 前沿估计（`Perception` + `ScanMap`）

**两套集合必须分清**：

| 集合 | 定义位置 | 含义 |
|---|---|---|
| `_discovered` | `perception.py:438-442`（用**全深度**） | 相机打出首次返回的体素（不管质量） |
| `_valid` | `perception.py:444-454`（只用**过三闸**的点） | 真"量到"的体素 |
| **frontier** | `frontier_flat:627` = `_discovered & ~_valid` | 看见了但没量好 → 待补扫 |

**"扫完"（done）判定**：`ScanMap._done_from_masks`（`scanmap.py:177`）要求**至少 `min_dirs=2` 个观测方向且两两夹角 > `min_angle_deg=35°`**。方向来自 `update()` 里的 26 方向 argmax 掩码（`scanmap.py:205`）。

**几何辅助**：
- `local_plane(center, k=40, radius=0.40)`（`:669`）：两轮 2×RMS 剔除的 PCA 平面拟合，`rms_mm>20` 判不可信 —— 这是 standoff 方向的唯一来源。
- `_orient_normals_outward`（`:733`）：沿 ±1.25·res 探 FREE 多的一侧定外法线。**步长必须跨出一个体素**，否则两侧都落在 SURFACE，符号永不翻转 → 视角朝内。
- `_census`（`:556`）：按站位×方位做**面积加权**的自估覆盖率（`estimated_coverage:533`），并给出 `est_area_m2` / `est_area_total_m2`。

**已观测到的问题**：`est_coverage` **非单调**——冻结集里 v14 的自估 27.46% 到 v15 反而降到 26.85%，因为分母（新发现面积）在涨。**不能拿它当进度条**，只能用于停机判据的粗阈。

### 3.5 底盘候选站位（`base_candidates`，`motion_planner.py:631`）

```
t   ∈ {0.00, 0.35, 0.65}      # 沿"光心→目标"水平方向后退多少
sgn ∈ {+1, −1}                 # 光心在目标哪一侧
da  ∈ {0°, −35°, +35°}         # 偏航相对视线方向的偏置
bx  = eye_xy − sgn · R(da) · ĥ · t
yaw = atan2(target − bx)
```
去重后按"到当前底盘距离"排序（近的优先）。每层升降高度都重算一遍 → 与 9 档升降构成 18×9×2 的搜索空间，靠 `max_ik_tries=4` + 成本闸裁剪。

**输入**：`view.eye/target`（世界）、`robot_state.base_xy/base_yaw/arm_q`
**输出**：`[(bx, yaw)]`（已排序）+ 给 `_rank_candidates` 的筛选用信息

另有 `_out_of_reach`（`view_planner.py:659`）：只跳"**跨侧**（`eye.x·base.x<0`）且 > 1.5 m"的候选 —— 换句话说，同侧的超远候选**不会被跳**，会照样送给 IK 去失败。这是 `ik_fail=22` 的主要来源之一。

### 3.6 路径代价（真实值是"平面直线距离"，不是路径长度）

`_score`（`view_planner.py:545-560`）全文只有 16 行，代价定义在 `:555-556`：

```python
travel = ||v.eye[:2] − base_xy||          # 光心到当前底盘的平面直线距离
v.score = raw_frontier_count − lam_travel(10.0) · travel
# 另外：近 12 个已执行光心里有 < dedupe_radius(0.10 m) 的 → score −= 1e6
```

| 事实 | 含义 |
|---|---|
| `travel` 是**欧氏直线**，不含 A* 绕行 | 旧集里 A* 只多绕 0.25 m / 44.24 m，所以这层误差被掩盖了 **[据 docs]** |
| `λ=10` 的量纲是"每米折 10 个 frontier 计数" | 与 `res=0.04` 绑定；换分辨率要重标 |
| 未计升降动作、未计转角、未计时间 | 底盘候选里的 `t`/`yaw` 也不进代价 |
| 打分对"同一光心"用硬罚 1e6 | 近似"禁止重访"，但不是物理约束 |

### 3.7 IK / 碰撞过滤漏斗（五道闸，顺序即成本序）

```
候选站位 (18×9 层)
  └─① IK        solve_ik_lifted → MobileArm.solve_ik（DLS，_TOL_P=2mm, _TOL_R=0.02rad, 最多 150 iter）
       └─② 目标位本体碰撞  _body_collides(bx,yaw,q_goal) > 0 → 记录 goal_hits
            └─③ 终止净空闸（默认关）  _terminal_clearance < cfg → reject（冻结集 570 次）
                 └─④ 底盘路径  plan_base_path：直线 _path_clear → A* 两档 → blocked
                      └─⑤ 关节轨迹  _arm_path（收臂段+伸臂段）→ _arm_collides_at 逐行
```
- ② 的碰撞是**几何近似**：本体采样点 `_body_points`（`:1797`，来自 `arm_sample_points:252`）+ 地图 `SURFACE` 点，用 `clearance` 判；**不是 PhysX**。
- ② 的结果**不单独否决**：`Plan(ok=True, collision=True)`，靠 ④ 层 `Controller.execute:115` 兜底拒 —— 这是被记入缺陷清单的设计 **[据 docs §10]**。
- ⑤ 的碰撞检查在**目标站位**下做（`_plan_at_lift:1495-1496`），但收臂段是在**起点站位**执行的 → 检查位姿与实际执行位姿不符 **[据 docs §10]**。
- 返回 `reason ∈ {ok, arm_blocked, base_blocked, ik_fail, terminal_clearance}`，`agent.py:893-924` 按类计数。

### 3.8 失败恢复（四级，状态机在 `agent.py`）

| 触发 | 动作 | 代码 |
|---|---|---|
| 连续 6 次规划失败 | `defer_azimuth_block`：把**当前方位块整体**移到册子队尾 | `agent.py:929` → `view_planner.py:201` |
| 连续 12 次 | `new_pass`：换下一遍错位册子（0.45 → 0.225 m） | `agent.py:938` → `view_planner.py:191` |
| 仍有预算且 `relocate_enabled` | `_try_relocate`：先 `_carry_pose` 收臂 + 逐点查碰撞 → `plan_base_path` → `Plan(n_transit=2)` → 执行；记账 `n_relocate/relocate_ok/relocate_failed/relocate_path_m` | `agent.py:743` |
| 册子/前沿都空 | `SURVEY 耗尽 → continue`；`REFINE 空 → new_pass`；再空 → `scout_view` 一次 | `agent.py:871-887` |

**关键细节（必须保留）**：`note_executed(view, ok=False)` 只把失败光心塞进 `failed_eyes`，**不能**标记册子条目为"永久不可用"（`view_planner.py:700`）。否则 `defer_azimuth_block` 把方位块挪到队尾后，重新轮到它时会被 `_already_seen` 全部判死 → 整个方位被永久封死。

冻结集的停机原因是"③ 层连续 12 次规划失败（第 3 遍巡检册）"，**不是覆盖达标**（目标 0.90，实际 0.5601）。

---

## 4. 问题 3："37 + 1 + 1" 的证据与机制

### 4.1 证据（全部可复核）

| 结论 | 证据位置 | 数值 |
|---|---|---|
| 39 张总数 | `artifacts/aircraft_p4_ac/metrics.json` → `n_views`；`history.jsonl` 39 行 | 39 |
| 37 张由册子决定 | `docs/AUDIT_ONLINE_DECISION_2026-11-12.md` §结论 ②；`history` 里 `mode ∈ {SEED, SURVEY}` 共 37 张（其中 4 张是轴线兜底） | 37 / 39 |
| 册子贡献的 GT 覆盖 | 同上，按 `new_gt` 累加 | **13 185 / 13 443 = 98.1%** |
| 1 张在线贪心 | `history` 第 32 张（step 31）：`mode=REFINE`、`key=None`、`standoff=0.68` | GT +219（1.6%） |
| 1 张换侧侦察 | 第 39 张（step 38）：`key=(−2.95,135)`、`standoff=0.58`，与 `scout_view:611` 的 24 方位公式一致；`n_scout=1` | GT +39（0.29%） |
| 4 张零收益兜底 | step 0/17/18/28，`standoff=1.68 m`（=`workspace_radius 1.0 + axis_standoff_extra 0.68`） | `new_gt = 164(仅首张)/0/11/0`，其中 3 张近乎为零 |

### 4.2 机制：为什么"每轮重算 IG"仍然得到固定顺序

```python
# view_planner.py:158  make_schedule
for az in azimuths:          # 外层 = 方位
    for y in stations:       # 内层 = 站位
        book.append(view(y, az))       # 顺序即"方位在外、站位在内"
```
1. **`next_view` 从不排序整本册子。** `survey_view:236` 只取 `cursor` 之后 **lookahead=5** 条，在这 5 条里按 `v.score` 取最大（`_survey_view_greedy:301` 才是"逐条贪心"的消融版）。窗口外的候选**永远轮不到**。
2. **`new_pass` 只换册子，不重排。** 第 2/3 遍只是把 y 错开 0.45/0.225 m，方位集合仍是 4 个固定值。
3. **唯一的三种在线扰动**：① 窗口 argmax(5)；② `_station_exists`（`:325`）判"该站 y 附近 0.45 m 内没有表面点"→ 跳过；③ 6 连败 → 整方位块后移。
4. **结果**：θ=0 的 15 个站先被扫完（v1–v16 基本如此），然后 180°（v17–v19、v24、v28–v30），然后 150°/198°，最后一遍错位补齐（v32–v38）。**这不是 NBV，是"带少量跳过的固定巡检"。**

### 4.3 三个可直接量化的后果

| 后果 | 证据 |
|---|---|
| 顺序固定 → 中段增益塌陷 | v33/v34（0-based step 32/33）的 `new_gt` 仅 0 / 2（错位册子重扫已覆盖区），却仍消耗 2 张预算 |
| 4 张越窗兜底白跑 | 1.68 m > `standoff_max=0.85`，`_materialise_survey` 的兜底分支本应在入队前就被窗口判据拦掉 |
| 停机由规划失败触发 | `stop_reason` 是 12 连败，不是覆盖达标；`39/122 ≈ 32%` 的真实规划成功率被 `plan_success_rate` 的分母（68）掩盖 **[据 docs §10]** |

---

## 5. 问题 4：复用矩阵（原样 / 适配 / 重写 / 丢弃）

### 5.1 按模块

| 旧模块（文件） | 结论 | 理由 |
|---|---|---|
| `ScanMap` 体素 + 26 方向掩码（`scanmap.py`） | **原样复用**（换输入） | 纯 NumPy，唯一 SAPIEN 依赖是 `from_sapien_camera:75`，Isaac 可直接给 optical 位姿 → 反而少一类 bug |
| `Perception` 三闸 + `frontier_flat` + `local_plane` + `frontier_normals` + `_orient_normals_outward`（`perception.py`） | **原样复用** | 与仿真器无关；只需把 `RGBD.pose` 换成 `Transform` |
| `Perception.score_views`（`:766`） | **适配**（3 处） | ① 修下采样回放；② 主点改 `(W-1)/2`；③ `res`/`min_score`/遮挡步长随分辨率重标 |
| `ScanMap.score_views`（`:335`） | **丢弃** | 在线零调用、口径与上者冲突 |
| `make_schedule/new_pass/survey_view`（`view_planner.py`） | **重写为候选池** | 顺序写死是核心缺陷；保留"轴线 × 方位 × 站位 × 错位"的**生成**思想，删掉"顺序即决策" |
| `refine_view + _cluster`（`:475/:523`） | **原样复用** | 纯几何，且是唯一真正在线贪心的部分 |
| `scout_view`（`:611`） | **适配** | 依赖"工艺轴线"与 `radius_guess`，需按工件重标；建议改成"低成本补盲"而非一次性开关 |
| `_score`（`:545`） | **适配** | `travel` 要换成真实路径长度（A* 或栅格 BFS），`λ` 按新分辨率重标 |
| `TaskPlanner.step`（`task_planner.py:77`） | **适配** | 决策优先级可留；`n_clusters/stop_after_zero/max_views` 重标 |
| `MotionPlanner` 全层（`motion_planner.py`） | **重写**（保留结构） | 关节/底盘/升降/本体几何全换；A* + 栅格膨胀 + `_path_clear` 的思路可留 |
| `Controller`（`controller.py:115`） | **适配**（语义保留） | "先校验再执行、逐控制步、回读实际位姿"必须保留；具体写入 API 换 Isaac |
| `SimBackend` / `scanner.py` | **重写** | SAPIEN 相机 → `RtxCamera+CameraSensor`；安装变换与 roll 约定都变 |
| `_GtEvaluator`（`agent.py:441`） | **适配** | 四段漏斗逻辑可留；GT 数据源换成网格采样 + `distance_to_image_plane` |
| `METRIC_SEMANTICS`（`agent.py:40`） | **原样复用** | 纯口径注释，价值极高（避免第二次数不清分母） |

### 5.2 按"必须适配的面"（用户点名的六项）

| 面 | 旧实现 | Isaac 侧 | 结论 |
|---|---|---|---|
| **相机** | SAPIEN `Scanner` 320×240、fovy 65°、K 由 `scanning.core` | `sim/camera.py:43` `RGBDCamera`（`RtxCamera+Sensor`），640×480，focal 0.050 m / aperture 0.036 → fx≈889、HFOV≈39.6°、VFOV≈30.2° | **重写**；FOV 从 65°→≈30°，`standoff` 与候选册全部重标 |
| **深度** | 米、沿光轴、无效=0；`cy_row=(H−0.5)−cy` 行序修正（`perception.py:410`） | `distance_to_image_plane`（`ARCHITECTURE.md` §4.4）、米、无效=NaN/0 | **适配**：行序修正对应 Isaac 的 `(H−1)/2` 主点；`geometry.depth_validity_mask:90` 已做 `>0 & min≤z≤max` |
| **坐标** | `R_cv = R_m @ diag(1,−1,−1)`（`scanmap.py:75`），SAPIEN 列向量 | `usd_from_optical()` = `diag(1,−1,−1)`（`transforms.py:135`），但 Isaac 直接给 `T_world_from_camera_optical` | **适配**：同一常量、不同入口；**禁止自己 `inv()`**（旧注释 `scanner.py:14` 明确警告） |
| **关节** | Panda 7 DOF + `lift_z` prismatic（`mobile_arm.py:77`），DLS 手写 Jacobian，`_TOL_P=2mm` | UR10e 6 DOF，`scipy.least_squares` 5 初值多起点，5e-4 m / 0.05°（`robot/ik.py:65`） | **重写 IK 调用**；`solve_ik` 的接口够用，但需支持"从当前 q 起步 + 失败原因" |
| **底盘** | `MobileArm.set_base`（`:599`）直接写 chassis prim + `art.set_root_pose`（**运动学瞬移**，无动力学） | `RobotArm.set_base_pose`（`loader.py:168`）；M2-A 固定底座；M2-B 已定"只允许真实物理运动"（`docs/M2B_ARCHITECTURE.md` §6） | **不可复用瞬移语义**；只保留"底盘路径按控制步逐行校验、执行后回读实际位姿"的结构，执行换成轮速驱动 + 闭环 |
| **物理步进** | `apply()` 只写 `set_drive_target`、**不 step**；执行全程无物理推进 | `set_joint_targets` + `app.update()` 到稳态（`move_to:132`，线性插值 120 步） | **适配**：需要定义"一个控制步 = 几次 `app.update()`"，否则位姿回读与轨迹校验对不上 |
| **碰撞** | 自实现：本体采样点 vs 地图 `SURFACE`（`_hit_mask:1895`） | Isaac 有 PhysX，但 M2-A **未做任何碰撞检查**（`ARCHITECTURE.md` §13.6） | **先原样复用几何近似**（可复现旧集），PhysX 只作为独立复核，不做主判据 |

### 5.3 GT 隔离（硬约束）

旧项目有两条独立保障，必须照搬：
1. **装配开关**：`build_stack(with_gt=False)`（`run_scene.py:92`）——`ScanAgent` 拿到 `aircraft=None`，策略仍须跑完；入口是 `tools/test_gt_isolation.py`（T-01）。
2. **数据流单向**：GT 只进 `_GtEvaluator`（`agent.py:441`）→ `metrics`；候选生成/打分/可行性三层**看不到** `SurfaceSet`。

**Isaac 侧新增风险**：GT OBJ（`aircraft_local`）与 USD 同源，`gt_camera_pose.json`、`pointcloud_world_gt.ply` 都在 run 目录里——**策略代码只要读目录就能作弊**。迁移时必须用**依赖图测试**（见 §6.6）而非纪律保证。

---

## 6. 问题 5：测试/探针迁移 + 必须保留的旧坑

### 6.1 探针/测试迁移清单（`tools/` 共 99 个 .py）

| 旧文件 | 行数 | 建议 | 理由 |
|---|---:|---|---|
| `check_scanmap.py` | 344 | **改造复用** | 体素/掩码/done 判定的黄金用例；只换相机标定段 |
| `check_pipeline.py` | 309 | **改造复用** | 端到端冒烟，改装配 |
| `check_motion.py` | 341 | **重写** | 场景是 Panda+AGV，运动学全变 |
| `check_mobile_arm.py` | 193 | **重写** | 同上；但检查项清单可复用 |
| `check_lift.py` / `check_lift_planning.py` | 327/385 | **暂缓** | Isaac 无升降；除非给 UR10e 加 prismatic |
| `check_ik_speed.py` | 227 | **改造复用** | 只换 `solve_ik` 后端；用来量 Isaac 侧 IK 预算 |
| `check_roll.py` | 255 | **改造复用** | roll 自由度在 UR10e 的 joint6 上同样存在 |
| `test_coords.py` | 352 | **必须迁移** | 坐标系唯一性测试；旧集全部数值偏差都出在这 |
| `test_gt_isolation.py` | 304 | **必须迁移（升级）** | 改成 import 图断言 + 文件访问断言 |
| `calibrate_map_frame.py` / `patch_from_sapien_camera.py` | 59/25 | **丢弃** | SAPIEN `get_model_matrix` 专用 |
| `profile_ik.py` / `profile_motion.py` | 90/260 | **改造复用** | 预算表要重测 |
| `render_scene.py` / `live_view.py` | 441/103 | **改造** | Isaac 侧已有 `view_cloud.py`/`live_cloud_viewer.py` |
| `p2_planner_diag.py` | 1170 | **丢弃** | 绑死旧 Plan 字段，维护成本 > 价值 |
| `p3_reject_funnel.py` / `p3_oracle_feasibility.py` | 576/513 | **改造** | 漏斗思想留，字段换 |
| `p4_a_run.py` / `p4_a5_trace.py` / `p4_c2_precheck.py` | 1014/797/982 | **丢弃** | 一次性实验脚本，已被 `artifacts/` 固化 |
| `selftest.py` / `smoke_core.py` | 73/34 | **原样复用** | 纯 numpy |
| `probes/*`（SAPIEN API 探针） | — | **丢弃** | 已被 `probes/probe_camera_sensor.py` 等 Isaac 探针取代 |

### 6.2 必须保留的 8 个历史坑（每条都有代价可查）

| # | 坑 | 旧代码位置 | 症状 | 迁移要求 |
|---|---|---|---|---|
| P-1 | **相机矩阵约定错一个对角阵** | `scanmap.py:75` | 命中率 0%、点云整体偏 0.9 m | 用 `usd_from_optical()`，禁止手写 `inv()` |
| P-2 | **像素行序** | `perception.py:410` `cy_row=(H−0.5)−cy` | 点云上下翻，覆盖率与 GT 差 0.029 pt（修复前更大） | Isaac 主点用 `(H−1)/2`；写一条反向投影单测 |
| P-3 | **世界系/相机系混用** | `perception.py:766`（P3-D5） | 分数 123 vs 1186，`corr=−0.023`，等于随机 | 所有点乘法线前先断言同一 frame 标签 |
| P-4 | **法线符号探针步长 < 体素** | `perception.py:733`（±1.25·res） | 法线不翻转 → standoff 朝内 → IK 全失败 | 步长必须跨出 ≥1 体素；加"外法线朝向相机侧"单测 |
| P-5 | **自观测剔除** | `perception.py:1171` `_a1_filter_depth` | 不剔除时机械臂本体进 `SURFACE`：冻结集实测剔除 **177 712 像素**，其中 `panda_link5` 占 109 736（62%）；覆盖率虚高、frontier 长在臂上 | Isaac M2-A 已记录"right 视角 RGB 可见机械臂"（`ARCHITECTURE.md` §13.6）→ **Isaac 同样需要**；需为 UR10e 重建 body SDF |
| P-6 | **qpos 切片错位** | `controller.py:115-266`（回读段） | `art.get_qpos()[:7]` 取到 `[lift,j1..j6]`，残差 2.30 rad | Isaac 用 `get_dof_positions()` 后按**关节名**映射，不按位置切 |
| P-7 | **瞬移 = 非法站位** | `_plan_fast:1557` | 老 fast 模式 3/60 帧立柱插进机身，覆盖率靠作弊 | 保留"先校验后执行"，禁止 fast 进正式数据 |
| P-8 | **收臂段查错站位 / 轨迹差一帧** | `_plan_at_lift:1495-1496`；`q_tr` vs `traj[n_tr−1]` | 碰撞检查位姿 ≠ 执行位姿 | 新实现里收臂段必须用起点站位判碰撞；运输位显式取 `traj[n_transit−1]` |

附加两条"设计坑"（不是 bug，但会误导迁移）：
- **`goal_hits` 不单独否决**（`Plan(ok=True, collision=True)`）——迁移时应改成"有命中即 reject 并计数"，否则漏斗统计永远少一段。
- **下采样不放大**（`score_views` 第 5 步）——迁移必须回放比例，否则大视野候选被系统性压分，正好抵消"在线 NBV 应该更愿意选广角"的预期。

---

## 7. 问题 6：迁移模块设计

### 7.1 目标目录（**与 `docs/M2B_ARCHITECTURE.md` §3 对齐**，不动现有 `rgbd_recon`）

> 本文件起草时用的工作名是 `scanning/`；同日落地的 M2-B 设计稿（`docs/M2B_ARCHITECTURE.md`，130 行）已把目录定名为 `m2b/`。**以 M2-B 的 `m2b/` 为准**，职责映射如下，避免出现两套布局。

```
D:\isaac\embodied_ai\
├─ rgbd_recon\                     # 既有，不改（M1/M2 基线）
└─ m2b\                            # 新增：自主扫描层（M2-B 已定名）
   ├─ state.py                     # ScanState / ObservationRecord / DecisionRecord
   ├─ mapping\voxel_map.py         # ← 移植 ScanMap（本文件 §3.4）
   ├─ nbv\candidates.py            # ← 册子/错位/侦察 降级为采样器（§3.3）
   ├─ nbv\scoring.py               # ← 移植 Perception.score_views（§3.1，修 3 处）
   ├─ nbv\feasibility.py           # ← 移植 ③ 层五道闸（§3.7）
   ├─ nbv\greedy.py                # J = IG/(cost+eps)，每轮 argmax
   ├─ mobile\{base,robot}.py       # 底盘驱动 + 实际位姿读取（旧 set_base 只参考结构）
   ├─ motion\{astar,arm_motion}.py # ← 移植 _astar/_path_clear/_arm_path
   ├─ execution\{engine,recovery}.py # ← 移植 Controller 语义 + 失败恢复（§3.8）
   └─ evaluation\compare.py        # ← 移植 _GtEvaluator 四段漏斗（字段隔离）
```

| 本文件职责名 | M2-B 落地路径 | 来源（旧代码） |
|---|---|---|
| mapping | `m2b/mapping/voxel_map.py` | `scanmap.py` 全文件 |
| candidates | `m2b/nbv/candidates.py` | `view_planner.py:158/339/475/611`（**降级为采样器**） |
| information gain | `m2b/nbv/scoring.py` | `perception.py:766` |
| feasibility | `m2b/nbv/feasibility.py` | `motion_planner.py:830/1429/1925/1228` |
| motion | `m2b/motion/{astar,arm_motion}.py` | `motion_planner.py:631/1628/1984/2091/2115` |
| execution | `m2b/execution/engine.py` | `controller.py:115-266`（语义，不照抄 API） |
| recovery | `m2b/execution/recovery.py` | `agent.py:893-960` + `view_planner.py:201/700` |
| evaluation | `m2b/evaluation/compare.py` | `agent.py:441-565`（`_GtEvaluator`） |

### 7.2 八个模块的接口契约

| 模块 | 输入 | 输出 | 依赖的既有代码 |
|---|---|---|---|
| **mapping** | `RGBDFrame`（`rgbd_recon.types`）、`MapSpec(res,min_dirs,min_angle,pad,near,free_stride)` | `MapDelta`（计数/`est_coverage`/`frontier`） | `geometry.depth_to_camera_points:140`、`transform_camera_points_to_world:218`、`Transform.apply:210` |
| **candidates** | 地图、`workspace_axis/radius`、机器人 `base_xy`、`pass_index` | `View`：`eye/target/standoff/kind/key/source` | `Transform`、`look_at_rotation:117` |
| **information** | `list[View]`、地图 | `raw_gain(n,)`、`n_expected`、`visible_frontier_mask` | 纯 numpy（不 import 仿真器） |
| **feasibility** | `View`、`UrdfChain`、`RobotArm` 状态 | `{ok, q_goal, reason, clearance}` | `robot.ik.solve_ik:65`、`robot.urdf_chain.UrdfChain.fk:170`、自建 body 采样 |
| **motion** | `View`、当前 base/q、地图（障碍） | `Plan`：`base_path`、`traj`、`n_transit`、`reason` | `robot.ik`、栅格 BFS/A*（移植 `_astar:1984`） |
| **execution** | `Plan`、`RobotArm` | `ExecutionResult(ok, tcp_actual, pose_err_mm)` | `RobotArm.set_joint_targets:126`、`step:150`、`read_joint_positions:123`、`camera_pose:161`（底盘位姿只读实际 world pose，不写） |
| **recovery** | 失败计数、`pass_index`、预算 | 动作枚举（DEFER/NEW_PASS/RELOCATE/SCOUT/STOP） | 无 |
| **evaluation** | `RGBDFrame` + GT 网格 + 视角位姿 | 四段漏斗、`coverage`、`redundancy` | `evaluation.load_reference_mesh:164`、`mesh_surface_distances:181`、`visible_reference_samples:207` |

### 7.3 关键改动点（迁移时必须改，不是"可以改"）

1. **候选池代替册子**：`make_schedule` 只保留"生成"，删掉"顺序"。每轮把**所有**候选（册子未扫项 + 前沿簇 + 侦察）放进一个池，全局按 `gain − λ·真实路径代价` 排序，再取 top-1。旧集的"窗口 argmax(5)"退化为可配置的 `lookahead=∞`。
2. **代价用真实路径**：`travel` 从 `‖eye[:2]−base‖` 换成 A*/栅格 BFS 的**可通行距离**（无路则 `+∞`）。这是"39 张 98.1% 靠册子"之外，第二个让贪心失效的原因。
3. **越窗候选不得入队**：`_materialise_survey` 的轴线兜底分支（`D=1.68 m`）在入池前就要被 `standoff_min ≤ D ≤ standoff_max` 拦掉；旧集 4 张白跑。
4. **安装变换重写**：`camera_optical_from_look_at`（`robot/camera_mount.py:39`）→ 加 `roll` 参数（绕 optical +Z），并显式生成 `tool_target_from_camera_target:53`；**旧的是 TCP +X 视线、新的是 tool +Z 视线**，两者不能混。
5. **分辨率重标**：`res`、`min_score`、`max_incidence`、`standoff` 全部按工件尺度归一化。旧工件 9 m、Isaac 机身 0.573 m，**比例 15.7 倍**；`res=0.04` 直接照搬等于 7% 工件尺寸的体素。
6. **自观测剔除重做**：`_a1_body_sdf:1129` / `_a1_filter_depth:1171` 的结构可留，`_a1_geom:945` 里对 Panda+AGV 的网格采样必须换成 UR10e 的 `UrdfChain` + `arm_sample_points` 等价物；`_A1_TAU=0.020`、`_A1_NEAR=0.020`（`perception.py:897-898`）需按新尺度复核。
7. **计数器口径先定义**：`plan_success_rate` 的分母必须是"真实尝试次数"（旧集 122），不是"成功帧数+部分失败"（旧集 68）。先把 `METRIC_SEMANTICS`（`agent.py:40`）翻译成 Isaac 版再写代码。

### 7.4 与 `rgbd_recon` / `robot` 的接口关系图

```
m2b.mapping   ──uses──> rgbd_recon.types.RGBDFrame
              ──uses──> rgbd_recon.geometry.depth_to_camera_points / transform_camera_points_to_world
              ──uses──> rgbd_recon.transforms.Transform（不得自建坐标类）

m2b.nbv.candidates ─uses──> transforms.look_at_rotation / Transform
                   ─uses──> robot.camera_mount.camera_optical_from_look_at（需加 roll）

m2b.nbv.feasibility ─uses──> robot.urdf_chain.UrdfChain.fk
                    ─uses──> robot.ik.solve_ik（需支持 reason/多初值）
                    ─uses──> m2b.mapping（body 点 vs 地图 surface）

m2b.motion        ─uses──> robot.urdf_chain（FK 做本体采样）
                  ─uses──> robot.loader.RobotArm（关节读写/step）

m2b.execution     ─uses──> robot.loader.RobotArm.{set_joint_targets,step,read_joint_positions,camera_pose}
                  ─uses──> sim.camera.RGBDCamera.refresh（采集前后各一次）

m2b.evaluation    ─uses──> evaluation.{load_reference_mesh,mesh_surface_distances,visible_reference_samples}
                  ⚠ 反向依赖禁止：policy 侧不得 import evaluation
```

### 7.5 分阶段里程碑（每阶段有验收，不通过不进入下一阶段）

| 阶段 | 内容 | 验收 |
|---|---|---|
| **M3-A** 地图移植 | `voxel_map` 移植 + 三闸 + 前沿；用 M1-B1/M2-A 已有帧离线回放 | 单元测试覆盖体素/掩码/行序；同一批帧的 `coverage` 与 GT 差 < 1 pt |
| **M3-B** 打分与候选 | `information.gain` 修 3 处 + 候选池（无顺序） | 冻结集重放：能复现 37 张册子的**集合**但**顺序不同**；top-1 与旧窗口 argmax 的相对序一致 |
| **M3-C** 可行性 | UR10e IK + body 碰撞 + 净空 | 旧集 39 个视角的"可达/不可达"分类一致率 ≥ 80%（差异必须逐条解释） |
| **M3-D** 执行闭环 | 逐控制步 + 回读 TCP | `pose_err_mm` p90 < 5 mm（旧集 2.013 mm 是 320×240 尺度，需重标） |
| **M3-E** 底盘 | 物理驱动 + A* + 真实代价（与 M2B §6 一致，不写根节点） | A* 使用率 > 0（旧集只有 1/39 用到绕行）；规划路径 vs 实际行驶偏差可解释 |
| **M3-F** 回收与全流程 | 连败/换遍/搬运/侦察/停机 + GT 评价 | 60 视角预算内 `coverage` ≥ 旧集 0.5601；规划成功率可解释 |

---

### 7.6 与 `docs/M2B_ARCHITECTURE.md` 的对齐与 5 个必须处理的冲突点

**已对齐、无需改动**：地图从 `ScanMap` 移植（M2B §4）、候选池每轮重建且禁止册子驱动（不变量 4）、GT 只做离线评价（不变量 3）、失败码与恢复顺序（§7）、非阻塞状态机（§6）。

**必须处理（按严重度）**：

1. **`frontier` 定义不等价**。M2B §4 写 `frontier = SURFACE & ~done`；旧实现是 `_discovered & ~_valid`（`perception.py:627`）。两者差的就是"三闸"：`SURFACE` 由**全深度**写入（旧缺陷"地图写入不受三闸约束"），若 `min_dirs=1`（`make_scanmap:364` 的刻意选择），越窗/掠射点会进 `frontier`，重演虚高。
   **要求**：`voxel_map` 同时维护 `discovered` 与 `valid` 两个掩码，frontier 用 `discovered & ~valid`；`done` 只用于"覆盖判据"，不用于"待扫判据"。
2. **`J = IG/(cost+eps)` 的退化**。旧式是 `IG − λ·cost`（线性扣减）；比值形式在 `IG≈0` 时全部并列 0，`argmax` 变成"取第一个"，且系统性偏好"短距离微增益"。
   **要求**：先筛 `IG ≥ min_gain`（旧 `min_score=6`，需按新体素重标），再在可行集上取比值；`IG` 全 0 → 判停机，而不是继续移动。
3. **计数三元组未标定**。旧 `res=0.04 m`、`min_score=6`、`λ=10/m` 三者互相绑定。新工件 0.573 m，若 `res` 取 0.005 m，同一表面的 frontier 计数会放大 64 倍，阈值全部失效。
   **要求**：把 `(res, min_score, lambda)` 作为一个标定三元组写进 config，并配一条"给定 res 反推阈值"的单元测试。
4. **物理底盘 vs 旧运动学**。M2B §6"禁止 teleport"是对的，但旧集所有路径数字都建立在瞬移语义上（A* 只多绕 0.25 m，因为路径几乎没被真正执行）。
   **要求**：M2-B 首次闭环必须重测"规划路径 vs 实际行驶"偏差；**不得**把旧 `base_travel=44.24 m` 当基线。
5. **预测增益只能验收排序、不能验收幅度**。§3.1 实测 Spearman 0.752 但幅度 0.38×。
   **要求**：M2B §9 的验收写成"Spearman ≥ 0.6 且 |Σpred/Σactual − 1| < 0.5"，并在 `scoring.py` 里加"下采样回放"后再测一次。

---

## 8. 风险登记

| ID | 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|---|
| R1 | **尺度错配**：9 m 工件 → 0.573 m 机身，所有长度/体素/standoff 阈值照搬 | 高 | 高：候选全越窗、分数全失真 | 全部阈值以"工件特征尺寸"归一化；先做 M3-A 的离线标定 |
| R2 | **FOV/分辨率变化**：65°→39.6°、320×240→640×480 | 高 | 中：单视角覆盖面积变，册子条数需重算 | 重跑 `make_schedule` 参数扫描，不沿用 15×6 |
| R3 | **IK 语义差异**：DLS 7DOF+lift vs scipy 6DOF | 高 | 中：同一视角的成功率不可比 | M3-C 做"分类一致率"验收，不追求逐点一致 |
| R4 | **物理/运动学混用**：物理底盘与"写根节点"并存 | 中 | 高：穿透、抖动、位姿漂移 | 扫描期**唯一运动来源 = PhysX 物理驱动**；禁止 `set_root_pose` 式瞬移；运动学只用于离线复核 |
| R5 | **自观测剔除缺失**：UR10e 本体进地图 | 高 | 高：覆盖率虚高、frontier 长在臂上 | P-5 作为 M3-A 的必测项；`right` 视角是已知受害帧 |
| R6 | **GT 泄漏**：run 目录里同时有 GT 点云与位姿 | 中 | 高：实验结论作废 | `test_gt_isolation` 升级为 import 图 + 文件访问双断言 |
| R7 | **旧基线被当成目标**：0.5601 是"规划失败停机"的结果，不是覆盖目标 | 高 | 中：迁移验收标准定错 | 目标改为"60 视角内覆盖 ≥ 0.56 且成功率可解释"，不是"复现 39 张" |
| R8 | **A\* 实际未启用**：旧集绕行 0.25/44.24 m | 高 | 低 | 保留接口，但不要指望它带来收益；先量真实障碍密度 |
| R9 | **计数口径再次不自洽** | 中 | 中 | 先落 `METRIC_SEMANTICS` 再写代码；所有 rate 必须写分母定义 |
| R10 | **相机 readback 延迟/父节点 pose** | 中 | 中 | 采集前后各 `refresh()`；`rep.create.camera` 的位姿在父 Xform（旧笔记 `docs/ISAAC_RGBD_RECON_NOTES.md` §2） |
| R11 | **预测增益幅度偏小 2.4×**：只能排序、不能当预期量 | 高 | 中 | 修下采样回放；验收按 Spearman + 比值区间（§7.6-5） |
| R12 | **frontier 定义被简化**：`SURFACE & ~done` 让越窗点进待扫集 | 中 | 高 | 维护 `discovered`/`valid` 双掩码（§7.6-1） |

---

## 附录 A：行号索引（迁移时按图索骥）

| 符号 | 文件:行 |
|---|---|
| `TaskPlanner.step` / `TaskPlannerConfig` / `Goal` | `task_planner.py:77` / `:22` / `:53` |
| `make_schedule` / `new_pass` / `defer_azimuth_block` / `next_view` | `view_planner.py:158` / `:191` / `:201` / `:228` |
| `survey_view` / `_survey_view_greedy` / `_station_exists` / `_materialise_survey` | `view_planner.py:236` / `:301` / `:325` / `:339` |
| `refine_view` / `_cluster` / `_score` / `explore_view` / `scout_view` | `view_planner.py:475` / `:523` / `:545` / `:562` / `:611` |
| `_out_of_reach` / `_already_seen` / `note_executed` | `view_planner.py:659` / `:680` / `:700` |
| `ScanMap.from_sapien_camera` / `MapSpec` / `_done_from_masks` / `update` | `scanmap.py:75` / `:92` / `:177` / `:205` |
| `ScanMap.estimated_coverage` / `score_views` | `scanmap.py:294` / `:335` |
| `Perception.update` / `make_scanmap` | `perception.py:374` / `:364` |
| `frontier_flat` / `count_surface_hits` / `surface_tree` / `local_plane` | `perception.py:627` / `:639` / `:661` / `:669` |
| `frontier_normals` / `_orient_normals_outward` / `score_views` | `perception.py:706` / `:733` / `:766` |
| `_a1_filter_depth` / `_a1_body_sdf` / `_a1_geom` / `_A1_TAU/_NEAR/_SPACING` | `perception.py:1171` / `:1129` / `:945` / `:897-899` |
| `MotionPlanner.plan` / `_lift_ladder` / `_plan_at_lift` / `base_candidates` | `motion_planner.py:665` / `:788` / `:1362` / `:631` |
| `solve_ik_lifted` / `_body_collides` / `_hit_mask` / `_occ_grid` | `motion_planner.py:191` / `:1925` / `:1895` / `:1935` |
| `plan_base_path` / `_path_clear` / `_astar` / `_mk_path` / `_yaw_profile` | `motion_planner.py:1628` / `:1751` / `:1984` / `:1707` / `:1733` |
| `_arm_path` / `_arm_collides_at` / `_carry_pose` / `_terminal_clearance` / `make_lift_checker` | `motion_planner.py:2091` / `:2115` / `:2081` / `:1228` / `:1219` |
| `Controller.execute` / `_apply_lift` / `_reject` / `_lift_step_zs` | `controller.py:115` / `:179` / `:268` / `:287` |
| `SimBackend.capture` / `eye_target_from_tcp` / `pose_error` / `roll_from_tcp` | `sim_backend.py:127` / `:74` / `:108` / `:113` |
| `MobileArm.set_base` / `apply` / `qpos` / `tcp_pose` / `tcp_pose_sapien` | `mobile_arm.py:599` / `:672` / `:693` / `:697` / `:708` |
| `MobileArm.solve_ik` / `solve_ik_any_roll` / `pose_feasible` / `max_reach` | `mobile_arm.py:732` / `:788` / `:861` / `:1045` |
| `ScanAgent.run` / `_try_explore` / `_try_relocate` / `_GtEvaluator.frame` | `agent.py:828` / `:732` / `:743` / `:482` |

## 附录 B：关键常量对照

| 名称 | 旧值 | Isaac 现状 | 迁移建议 |
|---|---|---|---|
| 相机分辨率 | 320×240 | 320×240（M1） / 640×480（M1-B0、M2-A） | 统一 640×480 后重标体素 |
| 垂直 FOV | 65° | ≈39.6°（focal 0.050 / aperture 0.036） | 按需改 focal，或接受更窄视野 |
| standoff | 0.45–0.85 m | 无（M2-A 用固定 0.55/0.45） | 按工件尺寸重标（建议 1.0–2.0 × 特征半径） |
| 体素 | 0.04 m | 无 | 建议 ≤ 工件最短边的 1/50 |
| min_dirs / min_angle | 2 / 35° | 无 | 直接沿用 |
| max_incidence | 60° | 无 | 沿用，但配合新 FOV 复核 |
| 安装 offset | 0.10 m，TCP +X | 0.08 m，tool +Z | **必须重写** |
| 关节 | Panda 7 + lift 1 | UR10e 6 | 重写 IK 与可达性 |
| 底盘 | 运动学 `set_base`（瞬移） | `set_base_pose`（M2-A）；M2-B 定物理驱动 | **瞬移语义不可沿用**；改轮速驱动 + 实际位姿回读（M2B §6） |
| λ_travel | 10 /m | — | 按新 `res` 折算：λ ∝ 1/res |

## 附录 C：冻结集 39 视角逐张（`history.jsonl`）

> 列含义：`GT累计%` = `gt_valid_coverage`；`新增GT` = 该帧新覆盖的 GT 探针点数；`自估%` = `est_coverage`；`pred_gain` = `predicted_gain`（规划时估计）。
> **注意 `自估%` 非单调**（v13→v14 由 27.46 掉到 26.85），因为分母随新发现面积变化。

| # | mode | key (y, az) | standoff | GT累计% | 新增GT | 自估% | 新增体素 | pred_gain |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | SEED | (0, 0) | 1.68 ⚠ | 0.68 | 164 | 2.96 | 103 | 0 |
| 2 | SEED | (0.9, 0) | 0.68 | 4.50 | 917 | 9.23 | 434 | 183 |
| 3 | SEED | (−0.9, 30) | 0.68 | 8.54 | 968 | 15.32 | 503 | 168 |
| 4 | SURVEY | (0.9, 30) | 0.78 | 10.55 | 483 | 18.64 | 240 | 152 |
| 5 | SURVEY | (−0.9, 0) | 0.68 | 11.99 | 345 | 19.74 | 139 | 79 |
| 6 | SURVEY | (0.9, −18) | 0.68 | 13.51 | 366 | 21.68 | 154 | 135 |
| 7 | SURVEY | (−1.8, 0) | 0.78 | 15.71 | 528 | 21.80 | 255 | 65 |
| 8 | SURVEY | (−1.8, 30) | 0.68 | 17.10 | 332 | 23.30 | 192 | 127 |
| 9 | SURVEY | (−2.7, 0) | 0.68 | 18.74 | 395 | 24.06 | 201 | 78 |
| 10 | SURVEY | (−1.8, −18) | 0.68 | 19.56 | 196 | 25.07 | 97 | 96 |
| 11 | SURVEY | (−2.7, 30) | 0.68 | 20.40 | 203 | 26.13 | 99 | 39 |
| 12 | SURVEY | (−2.7, −18) | 0.68 | 21.03 | 150 | 26.39 | 75 | 34 |
| 13 | SURVEY | (1.8, −18) | 0.68 | 23.13 | 505 | 25.91 | 260 | 44 |
| 14 | SURVEY | (1.8, 30) | 0.68 | 24.97 | 441 | 27.46 | 239 | 127 |
| 15 | SURVEY | (2.7, −18) | 0.78 | 25.94 | 233 | 26.85 | 124 | 60 |
| 16 | SURVEY | (2.7, 30) | 0.68 | 27.08 | 274 | 27.91 | 139 | 72 |
| 17 | SURVEY | (2.7, 0) | 0.68 | 27.29 | 49 | 28.08 | 22 | 9 |
| 18 | SURVEY | (2.7, 180) | 1.68 ⚠ | 27.29 | 0 | 29.39 | 0 | 0 |
| 19 | SURVEY | (0.9, 180) | 1.68 ⚠ | 27.33 | 11 | 29.06 | 14 | 0 |
| 20 | SURVEY | (0.9, 150) | 0.78 | 31.58 | 1019 | 33.65 | 483 | 190 |
| 21 | SURVEY | (1.8, 150) | 0.68 | 33.87 | 549 | 36.95 | 326 | 53 |
| 22 | SURVEY | (2.7, 150) | 0.68 | 35.27 | 338 | 38.35 | 177 | 74 |
| 23 | SURVEY | (0.9, 198) | 0.68 | 38.36 | 740 | 41.09 | 339 | 157 |
| 24 | SURVEY | (0, 180) | 0.78 | 39.22 | 206 | 41.38 | 124 | 9 |
| 25 | SURVEY | (−0.9, 150) | 0.78 | 43.00 | 907 | 44.98 | 498 | 99 |
| 26 | SURVEY | (2.7, 198) | 0.68 | 44.49 | 358 | 46.44 | 194 | 89 |
| 27 | SURVEY | (1.8, 198) | 0.68 | 45.79 | 312 | 47.57 | 135 | 16 |
| 28 | SURVEY | (−1.8, 150) | 0.68 | 48.08 | 550 | 50.02 | 259 | 18 |
| 29 | SURVEY | (−2.7, 180) | 1.68 ⚠ | 48.08 | 0 | 49.52 | 0 | 0 |
| 30 | SURVEY | (−2.7, 150) | 0.68 | 50.47 | 574 | 51.41 | 320 | 117 |
| 31 | SURVEY | (−1.8, 198) | 0.68 | 53.19 | 653 | 54.20 | 294 | 41 |
| 32 | **REFINE** | None（前沿贪心） | 0.68 | 54.10 | 219 | 55.19 | 112 | 65 |
| 33 | SURVEY | (0.45, 197) | 0.78 | 54.10 | 0 | 55.19 | 1 | 49 |
| 34 | SURVEY | (−0.45, 197) | 0.78 | 54.11 | 2 | 55.23 | 5 | 19 |
| 35 | SURVEY | (−2.25, 197) | 0.58 | 54.65 | 130 | 55.64 | 67 | 38 |
| 36 | SURVEY | (−3.15, 197) | 0.78 | 55.20 | 131 | 56.13 | 60 | 24 |
| 37 | SURVEY | (3.15, 197) | 0.68 | 55.50 | 72 | 56.16 | 24 | 13 |
| 38 | SURVEY | (0.675, 197) | 0.78 | 55.85 | 84 | 56.38 | 42 | 32 |
| 39 | **REFINE/scout** | (−2.95, 135) | 0.58 | 56.01 | 39 | 56.54 | 23 | 5 |

> ⚠ 标记 4 张 `standoff=1.68 m` 为轴线兜底（`_materialise_survey:339` 找不到表面时），**结构性越窗**（> `standoff_max=0.85`），其中 3 张 `新增GT ≤ 11`。

---

## 附录 D：本文件的事实来源

| 结论 | 直接来源 |
|---|---|
| 六层装配/主循环/计数 | 直读 `run_scene.py`、`agent.py` |
| 算法细节（三闸/前沿/打分/站位/路径） | 直读 `perception.py`、`scanmap.py`、`view_planner.py`、`motion_planner.py`、`controller.py` |
| 39 张构成、98.1%、窗口 argmax、三种扰动 | `docs/AUDIT_ONLINE_DECISION_2026-11-12.md`（224 行）+ 直读 `view_planner.py:158/191/201/228/236` |
| 逐张数值 | `artifacts/aircraft_p4_ac/metrics.json`、`history.jsonl` |
| A* 使用率 | `docs/AUDIT_BASE_ASTAR_2026-11-12.md` |
| 自观测剔除量与 `panda_link5` 占比 | `metrics.json` 的 `n_self_removed_total` / `self_removed_by_part_total` |
| Isaac 侧接口/坐标/已知边界 | `D:\isaac\embodied_ai\ARCHITECTURE.md` §3–§13、`rgbd_recon/robot/camera_mount.py`、`rgbd_recon/robot/ik.py`、`rgbd_recon/robot/loader.py` |
| Isaac 采图坑（timeline/父节点/内参） | `D:\embodied-scanning\docs\ISAAC_RGBD_RECON_NOTES.md` §2 |
