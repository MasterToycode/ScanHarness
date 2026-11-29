# M4-2.1 · E2 运动位姿误差报告

**目的**：判断「命令到达误差」是否污染几何。融合用的是实测 FK 位姿（`poses.mapping == poses.actual`），
因此位姿误差理论上只改变**实际看到什么**，不改变点云几何。本报告验证这一点，并量化误差量级。

---

## 1. 数据与方法

- 六组 M4-2 逐决策 JSON：`runs/m4_2_session/scan_session/run_*/<ep>/decisions/decision_*_step*.json`。
- `commanded` = `outcome.plan.goal.pose_world_optical`（MotionBackend 计划位姿）；
  `reached` = `outcome.execution.reached_camera_pose_world_optical`（执行后实测相机位姿）。
- 平移误差 = `‖t_reached − t_commanded‖`；旋转误差 = 两旋转矩阵的夹角；另取 `base_error_m`、`base_tilt_deg`、
  `base_yaw_error_deg`、`arm_joint_error_rad`、`plan_ik_error_m`（规划期 IK 残差）、`observation_invalid`。
- **已知缺陷**（Phase 0 审计）：`decision_id` 被当作文件名，A0 step0 被 step7 覆盖、A1 step0 被 step14、
  A3 step0 被 step33、B0 只剩 1 个 `legacy_step.json`。因此 B0 的「行数」来自 world_state 对齐补全，
  统计口径在 CSV 中标注；该缺陷属测量/记录层，不在本报告的几何结论里。
- 复现：

```powershell
cd D:\isaac\embodied_ai
& D:\isaac\sim62\Scripts\python.exe scripts\analyze_m4_2_1_e2.py --out runs\m4_2_1\e2
```

产物：`pose_steps.csv`（139 行逐决策）、`pose_summary.json`、`pose_error_box.png`、`pose_error_vs_gain.png`。

---

## 2. 结果（成功执行步的统计）

| 组 | 步数 / 成功 | 平移中位 | 平移 p90 | 平移最大 | 旋转 p90 | base 误差中位 | 底盘倾角（中位/最大） | >5 cm 步数 | 无效观测 |
|---|---|---|---|---|---|---|---|---|---|
| A0 | 12 / 9 | 70.8 mm | 103.5 mm | 104.2 mm | 13.3° | 88 mm | 0.28° / 0.29° | 7 | 0 |
| A1 | 19 / 17 | 63.0 mm | 151.4 mm | 199.6 mm | 14.8° | 74 mm | 0.28° / 0.29° | 14 | 0 |
| A2 | 29 / 20 | 66.9 mm | 115.9 mm | 149.8 mm | 12.6° | 69 mm | 0.28° / 0.29° | 15 | 0 |
| A3 | 35 / 32 | 60.3 mm | 150.1 mm | 207.5 mm | 15.6° | 74 mm | 0.28° / 0.29° | 23 | 0 |
| B0 | 15 / 14 | 64.9 mm | 171.1 mm | **2168.8 mm** | 15.7° | 69 mm | 0.28° / 0.29° | 10 | 1 |
| B1 | 29 / 24 | 92.6 mm | **529.0 mm** | **2558.1 mm** | 27.5° | 87 mm | 0.28° / 1.89° | 18 | 2 |

- 中位误差六组同量级（60–93 mm），**B1 最差**（p90 529 mm、最大 2.56 m）。
- A 组的 `base_tilt` 与 B 组相当（≤0.29°），A2/B1 的少量失败步来自底盘运动 incomplete / tilt，不是稳态偏差。
- **规划 IK 残差恒为 0**（`plan_ik_error_m`），说明失败发生在**执行期**（底盘驱动/关节伺服），
  与 M3-2.2 审计的“规划期 0.02 m、执行期 0.01 m 双阈值”一致。

## 3. 关键判断：位姿误差不解释 A 组几何退化

1. 融合使用 `poses.mapping`，而 `poses.mapping == poses.actual`（单位置融合位姿），
   即**点云几何用的是实际位姿**，命令误差不会造成“点云被摆错位置”。
2. `poses.ground_truth` 在本仿真里与 `actual` 数值一致（`m2b/platform/isaac_sim.py:584-585`：
   `gt_pose = robot.capture_camera.camera_pose`，`fk_pose = robot.camera_pose()`，二者在无动力学的
   理想关节下重合）。因此 E3 的“用 GT 位姿重融合”对照组**无信息量**——已在 E3 报告中如实标注。
3. 位姿误差的真实影响是**视角偏移**：0.06–0.09 m 的偏移在 0.6 m 工作距离上相当于 6–9° 的指向变化，
   目标会偏离画面中心、有效目标像素下降——这解释了 A 组 target_pixel_ratio 只有 18–20%，
   而 B 组 27–29%（B 组工作距离本身更近，偏移影响相对更小）。
4. 因此 E2 的结论是**排除项**：位姿误差存在但同量级、且不进入几何；E1/E3 的差异必须由
   **选了什么视角 + 该视角的深度质量**解释。

## 4. 与“增益–收益”的关系（旁证）

`pose_error_vs_gain.png`：命令–到达误差与当步新增表面体素数的 Spearman 在 A3 为 +0.27、
A0 −0.10、A1 −0.13、A2 −0.02、B0 −0.41、B1 −0.30。**误差越大并不稳定地带来更少新增表面**，
说明“预测增益失效”不是单纯由执行误差造成的（详见 E4）。

## 5. 局限

- B0 的决策文件被覆盖，位姿行主要来自 world_state 对齐；B1 含 2 个无效观测步。
- 位置误差定义在“相机光学中心”，未区分平移与朝向耦合（朝向已单列旋转误差）。
- 未注入位姿噪声做对照实验（任务要求中位姿对照以离线 oracle 为主，不给在线策略 oracle）。

## 6. 产物

- `runs/m4_2_1/e2/pose_steps.csv`（139 行）
- `runs/m4_2_1/e2/pose_summary.json`
- `runs/m4_2_1/e2/pose_error_box.png`、`pose_error_vs_gain.png`
