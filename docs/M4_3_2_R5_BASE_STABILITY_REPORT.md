# M4-3.2 R5 · 底盘物理失稳根因与最小修复

日期：2026-11-21
结论：**PARTIAL** —— 根因已确认、修复在最小复现中验证有效；但问题代码位于冻结区 `m2b/**`，
按 R5 规则“先给出修改位置、证据与影响范围，不擅自破坏冻结边界”，**未写入生产文件**，等待授权。

## 1. 问题描述

失败现场：`runs/m3_2_2/b2a_isaac12_r2_20261121_024112`（12 步预算，实际 4 步）。
Step 0 正常；Step 1 执行 REVISIT_REGION 时，基座在机械臂动作期间由 0.285° 倾斜到 **25.016°**
（pitch 17.78° + roll 17.90°），相机位置误差 0.225 m；R2 检出 24.731° 漂移并丢弃采集帧，
系统以 `STOP_UNCERTAIN` 结束。世界状态显示基座 z 由 0.2400 m 升到 0.3214 m，**整机离地抬起 8 cm**。

## 2. 根因分析

### 2.1 已排除的假设

| 假设 | 证据 | 结论 |
|---|---|---|
| 静态质心越界（前） | step1 CoM x=-0.0113 m；轮轴 x≈-0.078；CoM 在轮轴前 0.067 m，前置 caster（+0.34，底面高 5 mm）在俯仰 0.8° 后兜底 | 排除为主因（静态稳定，但前向余量只有 6.7 cm，不是 35 cm） |
| 机械臂撞飞机 | 扫掠在 frac≈0.88 进入飞机 bbox，但 `Aircraft` 网格 `collider=False` | 排除（无碰撞体） |
| 撞支撑架/台阶 | Step1 基座 (1.385, 0.054)，离支撑架 ≥1 m；地面为 6 m 平面 | 排除 |
| 自碰撞 | 运行时 `get_enabled_self_collisions() = [false]` | 排除 |
| 轮地打滑/驱动异常 | 逐 tick 轨迹：基座驱动期间 tilt 0.23–0.28°，z 恒 0.2400 m，轮速与指令一致 | 排除 |
| 坐标变换错误 | FK 一致性 `max_abs_delta=5.55e-17`；world_s0002 四段变换自检通过 | 排除 |
| 15°+ 瞬时冲击来自底盘驱动 | `_drive_to` 每 tick 检查 tilt>12° 会中止；失败点在臂动作开始后 0.2 s | 排除 |
| 物理参数（dt/substeps） | dt=1/60；与 Batch 2A 历史运行一致，历史同场景可跑 36 步 | 排除为主因 |

### 2.2 根因：机械臂一次性阶跃指令 + 高刚度位置伺服的反作用冲量

源码（`m2b/platform/isaac_sim.py:1508-1517`）：

```python
def _drive_arm(self, q_goal: np.ndarray) -> tuple[bool, int, float]:
    self.robot.set_joint_targets(q_goal)      # 6 关节目标一次性下发
    for index in range(int(self.config.arm_max_updates)):
        self.app.update()
        ...
```

- 关节驱动：位置伺服 `Kp=1.0e4`、`Kd=1.0e3`（`m2b/mobile/robot.py:128-129`，运行时实测 6 轴一致）。
- 驱动限幅：肩部 **330 N·m**、肘 150 N·m、腕 56 N·m（运行时 `get_dof_max_efforts`）。
- Step1 目标相对 home 的最大关节变化：q2 +1.666 rad、q3 +2.128 rad、q4 **-3.956 rad**。
- 一次阶跃的力矩需求 = `1e4 × 1.5 rad ≈ 15000 N·m`，被限幅到 330 N·m，且在 0.1 s 内持续饱和。
- 330 N·m 作用于 0.62 m 高的安装点，等效在机身上施加数百牛级（≈500 N）反向推力；对后缘支点（x≈-0.354 m）
  的倾覆力矩约 300–400 N·m，与整机重力恢复力矩 `109.1 kg × 9.81 × 0.34 m ≈ 364 N·m` 同量级。
  叠加手臂前伸、关节惯性耦合与肩部水平转动产生的侧向分量，pitch 与 roll 同时被激励，
  前轮卸载、整机离地抬起 8 cm，绕后缘翻到 25°。
- 这也是为什么“静态算 CoM 很稳”却仍会翻：静态余量 0.35 m 是重量项，而故障是**动态力/力矩项**
  在 0.2 s 内超过了它。

逐 tick 证据（`runs/m3_2_2/r5_probe/r5_replay_01/ticks.csv`，完整两步回放）：

| t (s) | 状态 |
|---|---|
| 76.61 | 臂在 home，基座 (1.464, -0.046, 0.2400)，tilt 0.28°，轮速 0 |
| 76.81 | 阶跃指令下发，q0/q2 开始变化，tilt 0.49° |
| 77.02 | q1 -1.151，tilt 4.31°，z 0.2582 |
| 77.62 | q1 -0.457，tilt 17.68°，z 0.3008 |
| 78.03 | tilt **25.16°**，z 0.3218；pitch 17.88° + roll 18.01° |

同场景的 step0 臂动作只到 11.71° 并回落（基座 z 0.2814 m）；两次动作同样“阶跃 + 高刚度”，
幅度与当时的支撑状态共同决定是否越过临界点。这也解释了为何单独在 spawn 位做同一臂动作只有 5.67°：
系统处于临界稳定附近，是否翻倒取决于动作前的轮地接触/支撑状态，但**触发量始终是臂的反作用冲量**。

### 2.3 为什么 R1–R4 只能检测、不能避免

R1 逐 tick 记录、R2 臂前后漂移、R3 执行前 gate、R4 候选过滤都是**事后/事前状态检查**；
倾覆发生在 `_drive_arm` 内部 0.2–0.5 s 的瞬态里，R2 只能比较前后端点（本次端点差 24.7° 才被看到），
R3 在动作开始前基座还是水平的。要“避免”，必须在**指令层**消除冲量，而不是加检查。

## 3. 修改清单（提议，未写入生产）

文件：`m2b/platform/isaac_sim.py`

1. `IsaacScanConfig` 增加三个参数（默认值 = 已验证取值）：
   - `arm_transit_rad_per_update: float = 0.01`（≈0.6 rad/s）
   - `arm_transit_stiffness: float = 1.0e3`
   - `arm_transit_damping: float = 1.0e2`
2. `_drive_arm` 改为“软增益斜坡 → 刚度保持”：
   - 读取当前关节位置，按最大关节差 / 0.01 rad 计算插值步数；
   - 斜坡期间把 6 轴增益降到 1e3/1e2，逐 tick 下发插值目标；
   - 到达目标后恢复 1e4/1e3，进入原有 hold 循环直到误差 <0.03 rad；
   - 返回值 `updates` 计入斜坡步数，便于日志核对。
3. 可选（同批建议，非必需）：`_retract_arm` 复用同一斜坡逻辑，避免收回 home 时的同类冲量。

设计依据与 `m2b/mobile/robot.py::_ramp_home` 完全一致——初始化时作者已用“4 段 × 45 tick + 1e3/1e2”
把手臂从 UR 零位抬到 home，注释写明“so the base does not get kicked over”；但运行期 `_drive_arm`
没有沿用这个保护。

### 3.1 提议补丁（未应用）

```diff
@@ class IsaacScanConfig
+    arm_transit_rad_per_update: float = 0.01   # ~0.6 rad/s at 60 Hz
+    arm_transit_stiffness: float = 1.0e3
+    arm_transit_damping: float = 1.0e2
 
@@ def _drive_arm(self, q_goal):
-        self.robot.set_joint_targets(q_goal)
-        worst = float("inf")
-        for index in range(int(self.config.arm_max_updates)):
+        q_goal = np.asarray(q_goal, dtype=np.float64)
+        start = np.asarray(self.robot.read_joint_positions(), dtype=np.float64)
+        travel = float(np.max(np.abs(q_goal - start)))
+        steps = max(1, int(math.ceil(travel / float(self.config.arm_transit_rad_per_update))))
+        articulation = self.robot.drive.articulation
+        indices = self.robot._arm_dof_indices
+        updates = 0
+        if steps > 1:
+            articulation.set_dof_gains(
+                stiffnesses=float(self.config.arm_transit_stiffness),
+                dampings=float(self.config.arm_transit_damping),
+                dof_indices=indices,
+            )
+            for index in range(1, steps + 1):
+                self.robot.set_joint_targets(start + (index / steps) * (q_goal - start))
+                self.app.update()
+                updates += 1
+            articulation.set_dof_gains(
+                stiffnesses=float(self.robot.config.arm_stiffness),
+                dampings=float(self.robot.config.arm_damping),
+                dof_indices=indices,
+            )
+        self.robot.set_joint_targets(q_goal)
+        worst = float("inf")
+        for index in range(int(self.config.arm_max_updates)):
             self.app.update()
+            updates += 1
             current = np.asarray(self.robot.read_joint_positions(), dtype=np.float64)
             worst = float(np.max(np.abs(current - q_goal)))
             if worst < float(self.config.arm_tolerance_rad):
-                return True, index + 1, worst
-        return False, int(self.config.arm_max_updates), worst
+                return True, updates, worst
+        return False, updates, worst
```

影响面：只改 `_drive_arm` 的指令形态与耗时（最坏 3.96 rad / 0.01 ≈ 396 tick ≈ 6.6 s），
不改 IK、A*、底盘、动作语义、阈值与观测/版本链；对短小臂动作（<0.1 rad）不进入斜坡，行为不变。

## 4. 物理解释

修复前：位置伺服在 1 个 tick 内看到 1.5–4 rad 误差，力矩立即饱和到 330 N·m；肩部反作用在机身上
形成数百牛的反向推力与 300–400 N·m 的倾覆力矩，量级等于/超过整机重量恢复力矩（≈364 N·m），
且持续数十毫秒 → 底盘获得角冲量，绕后缘抬头，pitch 与水平转动反作用产生的 roll 耦合放大到 25°，
整机抬离地面 8 cm。

修复后：斜坡把单 tick 误差压到 0.01 rad，软增益使力矩需求降到约 70 N·m（< 翻倒阈值的 1/5），
同时 0.6 rad/s 的关节速度低于 UR10e 的 2.09–3.14 rad/s 限值；到达目标后恢复高刚度保持精度。
因此底盘只承受小幅、缓慢变化的反作用，tilt 峰值 1.16°，不再离开支撑面。

## 5. 实验结果（A–D）

### 5.1 Test A：只有机械臂

- 场景：spawn 位、臂从 home 直接执行 step1 目标（`r5_arm_fast_01`）。
- 结果：max tilt **5.67°**，final 0.26°，z max 0.2597 m；未翻倒、未越 12°。

### 5.2 Test B：只有底盘

- 场景：按失败序列的两个 base plan 依次 MOVE_BASE（`r5_base_only_01`）。
- 结果：max tilt **1.16°**，final 0.28°，z 0.2400 m；两次 MOVE_BASE 均 OK，无翻倒。

### 5.3 Test C：完整序列（失败序列回放）

- 回放粒度：**执行层**——用失败 run 的两个 `exec` plan（目标相机位姿 + preferred base pose）驱动
  `IsaacScanSimulator.execute(MOVE_TO_VIEW)`，不经过 policy/validator；机器人初始状态与失败 run 相同。
- 原始 run：`b2a_isaac12_r2_20261121_024112`，step1 tilt 25.016°，终止 `STOP_UNCERTAIN`。
- 回放：`r5_replay_01/02/03`，max tilt **25.2345°**，final 23.7865°，z 0.3220 m —— 3/3 复现，逐值相同。
- 修复后回放：`r5_replay_fixed_01/02/03`，max tilt **1.1577°**，final 0.2932°，z 0.2435 m —— 3/3 未翻倒。
- 对照图：`docs/figures/m4_3_2_r5_replay_vs_fixed.png`（红色为未修回放，蓝色为修复后回放）。

### 5.4 Test D：重复性

| 实验 | run | max tilt | final tilt | 与 12° 门关系 |
|---|---|---|---|---|
| base-only | r5_base_only_01 | 1.1577° | 0.2821° | 安全 |
| arm-only | r5_arm_fast_01 | 5.6716° | 0.2594° | 安全 |
| replay（未修） | r5_replay_01 | 25.2345° | 23.7865° | 超限 |
| replay（未修） | r5_replay_02 | 25.2345° | 23.7865° | 超限 |
| replay（未修） | r5_replay_03 | 25.2345° | 23.7865° | 超限 |
| replay（修复） | r5_replay_fixed_01 | 1.1577° | 0.2932° | 安全 |
| replay（修复） | r5_replay_fixed_02 | 1.1577° | 0.2932° | 安全 |
| replay（修复） | r5_replay_fixed_03 | 1.1577° | 0.2932° | 安全 |

结论：失败与修复都可确定性复现（相同输入下逐值相同，无随机性）；修复后 3/3 通过，
且峰值 1.1577° 与“只跑底盘”的基线完全一致（该峰值出现在启动后 2 s 的落地整定，不是臂动作）——
臂动作不再引入额外倾斜。

### 5.5 Test E：数据链回归

本轮**未执行完整数据链**：修复未写入生产文件，跑 episode 只能得到“未修”路径的结果。
在只读侧已确认：全量 1233 单测通过、`m2b/**`+`rgbd_recon/**` 62/62 哈希未变
（详见 §6）。完整 Test E 需在补丁批准后执行。

## 6. 回归测试

- 未修改任何生产文件（`m2b/**`、`rgbd_recon/**` 的 62 个文件逐字节一致，`changed/missing/added = 0/0/0`）。
- 全量：`Ran 1233 tests in 87.182s — OK`（日志 `_scratch/b2a_r5_probe/full_suite.log`）。
- 47 个 FROZEN 契约文件 + MANIFEST + 74 归档：`verify_frozen.py` **13/14 PASS**；
  唯一 FAIL 是 C13「287 个生产文件未变」——该不变量在 Batch 2A 已授权改生产后即失效，与 R5 无关；
  MANIFEST `49a369dc…7853c8`、47 FROZEN、归档 74（34+40）逐字节一致。
- 若批准补丁，预期需补 2 个测试：`_drive_arm` 斜坡到达、软增益恢复；以及“阶跃回放不翻倒”的集成测试。

## 6.1 复现命令

```powershell
$env:OMNI_KIT_ACCEPT_EULA='YES'
# 未修回放（预期 25.2°）
& D:\isaac\sim62\Scripts\python.exe _scratch\b2a_r5_probe.py --mode replay --label r5_replay_01
# 内存中应用提议补丁后回放（预期 1.16°）
& D:\isaac\sim62\Scripts\python.exe _scratch\b2a_r5_probe.py --mode replay_fixed --label r5_replay_fixed_01
# 只跑底盘（预期 1.16°）
& D:\isaac\sim62\Scripts\python.exe _scratch\b2a_r5_probe.py --mode base_only --label r5_base_only_01
# 只在 spawn 位跑臂（预期 5.67°）
& D:\isaac\sim62\Scripts\python.exe _scratch\b2a_r5_probe.py --mode arm_fast --q step1 --label r5_arm_fast_01
```

所有诊断产物在 `runs/m3_2_2/r5_probe/<label>/{dump.json,ticks.csv,summary.json}`。

## 7. 剩余问题

1. 补丁位于冻结区，**未写入**；本报告的“修复有效”仅限“根因 + 方案在内存中验证”，因此总判定是 PARTIAL，不是 PASS。
2. R2 端点法仍看不到臂窗口内瞬态（上一轮已记录）；建议与补丁同批改为窗口内逐 tick 峰值。
3. `_retract_arm` 仍是单步指令，未验证是否需同批处理。
4. 12 步 policy 闭环未在本轮重跑（补丁未授权）；批准后补 Test E。
5. 回放是执行层复现，不含 policy/VLM 决策；决策层的行为不受本补丁影响，但未在真实 episode 中验证。

## 8. 产物索引

| 产物 | 路径 |
|---|---|
| 本报告 | `docs/M4_3_2_R5_BASE_STABILITY_REPORT.md` |
| 对照图 | `docs/figures/m4_3_2_r5_replay_vs_fixed.png`（sha256 `650c02c1…6433`） |
| 失败 run | `runs/m3_2_2/b2a_isaac12_r2_20261121_024112/` |
| 回放/实验 | `runs/m3_2_2/r5_probe/{r5_replay_01..03,r5_replay_fixed_01..03,r5_base_only_01,r5_arm_fast_01}/` |
| 逐 tick 数据 | 上述目录的 `ticks.csv`（4k–5k 行，含 z/tilt/pitch/roll/速度/关节/effort） |
| 诊断脚本 | `_scratch/b2a_r5_{probe,trace,tail,replay_tail,replay_step1,com,link_z,sweep,usd_dump,figure}.py` |
| 测试/冻结日志 | `_scratch/b2a_r5_probe/{full_suite.log,freeze47.log}` |

## 9. 下一阶段建议（仅前置条件）

- 批准 `m2b/platform/isaac_sim.py` 的最小补丁（3 个配置项 + `_drive_arm` 斜坡）；
- 批准后执行：3 次完整 12 步 Isaac + stale/数据链回归 + 冻结区哈希审计；
- R2 改为窗口内峰值属于另一批改动，不与本次补丁混做。
