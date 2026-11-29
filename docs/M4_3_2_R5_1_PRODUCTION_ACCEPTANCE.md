# M4-3.2 R5.1 · 机械臂平滑运动补丁落地与生产验收

- 日期：2026-11-21
- 状态：**PASS**
- 代码：唯一生产改动 `m2b/platform/isaac_sim.py`（授权例外，见 §8）
- 测试：新增 12 个单测；全量 **1245 tests OK / 88.387 s**（改前 1233）
- Isaac：Test A/B 各 1 次、Test C（原始失败两步序列）**4/4 次**全部通过；最大底盘倾角 **1.16°**（改前 25.23°）

## 0. 一页结论

| 项目 | 改前 | 改后 |
|---|---|---|
| 原始两步序列最大倾角 | 25.234°（3/3） | **1.158°**（4/4） |
| 车体 z | 0.2399–0.3220 m（抬升 8 cm） | 0.2399–0.2435 m（基线） |
| step0 / step1 臂误差 | 0.0268 / 0.0267 rad | 0.0292 / 0.0262 rad（≤0.03） |
| step0 / step1 臂 updates | 85 / 67 | 349 / 306（含斜坡） |
| 回放墙钟 | 75.2–78.3 s | 82.1–83.7 s（+4–7 s） |
| 关节峰值速度 | 3.14 rad/s | 3.14 rad/s（未变） |
| 运动成功率（完成且底盘未倾覆） | 0/3 | **4/4** |
| 执行状态 | OK（但车体已倾覆） | **OK，车体水平** |

根因与修复机理：`_drive_arm` 原来一次性下发 6 关节目标，Kp=1e4 时肩部力矩瞬间饱和 330 N·m，反作用力矩与整机恢复力矩（≈364 N·m）同量级。补丁把大位移改为 **0.01 rad/tick 斜坡 + 1e3/1e2 软增益过渡**，到位后恢复 1e4/1e3 再做原 hold/误差检查；斜坡期间力矩随误差线性增长而不是立刻饱和，冲量被摊平。该做法与 `m2b/mobile/robot.py::_ramp_home` 的既有保护一致。

## 1. 生产代码修改前后 diff

完整 `_drive_arm` unified diff：`_scratch/b2a_r5_1/arm_drive_diff.txt`（133 行）。文件级哈希：改前 `79e9637afae9ad250ef9cbde63592ab89116c1a3821fddb41bbcb8c34a163062`（68 321 B），改后 `4e3526eac6d9b497251cf7c1e57881193a78cb4b23dd7083df60afeec8720f6a`（74 973 B）。

### 1.1 配置（`IsaacScanConfig`）

```diff
     arm_max_updates: int = 360
     arm_tolerance_rad: float = 0.03
+    # R5 arm transit softening: ramp joint targets with soft gains so the
+    # reaction torque cannot tip the mobile base (see M4_3_2_R5 report).
+    arm_transit_rad_per_update: float = 0.01
+    arm_transit_min_travel_rad: float = 0.5
+    arm_transit_stiffness: float = 1.0e3
+    arm_transit_damping: float = 1.0e2

+    def __post_init__(self) -> None:
+        for name in ("arm_transit_rad_per_update", "arm_transit_min_travel_rad",
+                     "arm_transit_stiffness", "arm_transit_damping"):
+            value = float(getattr(self, name))
+            if not math.isfinite(value) or value <= 0.0:
+                raise ValueError(f"{name} must be a positive finite number, got {value!r}")
```

`__post_init__` 拒绝 `0`、负数、`NaN`、`inf`；12 个单测中的 `TestConfigValidation` 覆盖。

### 1.2 `_drive_arm` 逻辑（改前 → 改后）

改前（9 行）：`set_joint_targets(q_goal)` → 最多 360 tick 轮询 → 误差 <0.03 返回。

改后（关键步骤）：

1. 校验目标：`reshape(-1)`、长度 6、全部有限；否则返回失败且不下发。
2. 读取当前关节位置并校验；失败返回 `(False, 0, inf)`，error 记入 `_last_arm_motion`。
3. `travel = max|q_goal - start|`；`steps = ceil(travel / arm_transit_rad_per_update)`。
4. 仅当 `steps > 1` **且** `travel > arm_transit_min_travel_rad` 时进入斜坡。
5. 斜坡：先 `set_dof_gains(1e3, 1e2, dof_indices)`，逐 tick 下发 `start + k/steps·(goal-start)` 并 `app.update()`。
6. **在 hold 之前**用 `finally` 恢复 `robot.config.arm_stiffness/damping`（1e4/1e3）——这一条是实测发现的：若放到函数末尾恢复，hold 全程仍用软增益，静态误差停在 0.06 rad。
7. 原 hold 循环（`arm_max_updates=360`、`arm_tolerance_rad=0.03`）原样保留；返回值语义不变 `(ok, updates, worst)`，`updates` 计入斜坡步数。
8. 任一步异常：先恢复增益，再返回失败；不会继续下发目标。

### 1.3 执行结果 detail 新增字段

`arm_ramp_triggered`、`arm_ramp_updates`、`arm_hold_updates`、`arm_motion_wall_time_s`、`arm_motion_error`（仅失败时）。`arm_updates` 仍为总 update 数，旧消费者不受影响。

## 2. 小幅运动阈值：最终决定

在**未打补丁**的生产代码上，从 home 沿 q_step1 方向按比例做小位移实验（每次独立 Isaac 进程）：

| 最大关节位移 | 最大倾角 | 是否与基线（1.1577°）不同 |
|---|---|---|
| 0.05 rad | 1.1577° | 否 |
| 0.10 rad | 1.1577° | 否 |
| 0.20 rad | 1.1577° | 否 |
| 0.50 rad | 1.1577° | 否 |
| 1.00 rad | 3.4475° | 是（开始增长） |
| 3.956 rad（原始失败） | 25.2345° | 是（翻倒） |

结论：增长发生在 **0.5–1.0 rad** 之间。最终配置 `arm_transit_min_travel_rad = 0.5`（观测到的增长窗口下沿；≤0.5 rad 与基线逐值相同），因此：

- 小位移（≤0.5 rad）**完全走旧路径**，行为不变；
- 大位移（>0.5 rad）必须斜坡。

R5 报告里“<0.1 rad 不进入斜坡”的表述被本实验修正为 0.5 rad；伪代码中“>0.01 rad 就斜坡”的写法也一并修正为显式阈值，不再隐含。

## 3. 增益恢复机制验证

- 单测 `test_c_gains_restored_after_ramp`：斜坡前 1e3/1e2，最终 1e4/1e3，共两次 `set_dof_gains`。
- 单测 `test_c2_hold_loop_runs_at_operating_gains`：记录每次 `app.update` 时的当前增益，前 100 次（斜坡）为 1e3/1e2，之后 360 次（hold）全部 1e4/1e3。
- 单测 `test_d_exception_still_restores_gains`：第 5 次 update 抛异常 → 增益已恢复、返回 False、后续不再下发目标。
- Isaac 侧证据：修复前 hold 用软增益时 step0/step1 误差均为 ~0.061–0.064 rad（超差）；恢复时机修正后降为 0.0292/0.0262。

## 4. 运动时间预算

- `steps = ceil(travel / 0.01)`；本次 step0 = 345 步、step1 = 301 步；理论最坏 3.956 rad → 396 步。
- hold 预算**保持原 `arm_max_updates=360` 不变**（只统计到位后的保持阶段），因此原超时语义没有被静默扩大；总预算 = 斜坡 + 360（最坏 756 tick ≈ 12.6 s）。
- 实测：step0 斜坡 345 + hold 4，臂运动墙钟 5.77 s；step1 斜坡 301 + hold 5，5.05 s；Test B 396 + 4 = 400，6.88 s。
- 整段两步回放墙钟 82.1–83.7 s，改前 75.2–78.3 s，增量 +4–7 s（斜坡约 +8 s 臂时间，被 base 驱动时间波动部分抵消）。

## 5. 三次（实为四次）Isaac 回放结果

生产代码、原始两个执行计划、原始 spawn `(1.35,0,0.30)` / yaw π、同一 USD 与机器人模型；未修改计划。

| run | 墙钟 | 最大倾角 | step0 状态/误差/updates | step1 状态/误差/updates |
|---|---|---|---|---|
| `r5_1_testC_a2` | 82.19 s | 1.1577° | OK / 0.02920 / 349 | OK / 0.02625 / 306 |
| `r5_1_testC_b` | 82.08 s | 1.1577° | 同上（逐值一致） | 同上 |
| `r5_1_testC_c` | 83.70 s | 1.1577° | 同上 | 同上 |
| `r5_1_testC_d`（扩展 detail） | 82.41 s | 1.1577° | 同上；ramp 345/hold 4，臂 5.77 s | 同上；ramp 301/hold 5，臂 5.05 s |

- 三次（四次）结果**逐值相同**：确定性；无随机失败。
- 车体 z 全程 0.2399–0.2435 m（轮底基线），未出现离地/翻倒；无异常轮地接触的可观测迹象。
- base 误差 0.0664 / 0.0900 m（<0.15 m），臂 `arm_reached=true`，采集帧 1/2 正常；执行状态 OK。
- 采集时使用的是实际 FK 位姿（`poses.actual`），映射/观测不使用 planned 或 GT 回填；状态 OK 仅在 `observation_valid` 为真时给出。
- 改前对照（`r5_replay_01..03`）：最大倾角 25.234°，z 最高 0.3220 m，step1 起步即倾覆；step0 臂单独动作曾到 11.76°。

Test A（底盘单独）：2/2 OK，最大倾角 1.1577°，与改前完全相同（无回归）。
Test B（机械臂单独，生产路径）：`ok=True`，斜坡 396 + hold 4，误差 0.02827，最大倾角 1.1577°。

## 6. 逐 tick 姿态对照

数据：`runs/m3_2_2/r5_probe/{r5_replay_01,r5_1_testC_a2}/ticks.csv`（每 tick 记录 x/y/z/yaw/tilt/pitch/roll、速度、轮速、6 关节）。摘要：

| 指标 | 改前 | 改后 |
|---|---|---|
| tick 数 | 4 232 | 4 782 |
| z 范围 | 0.2399–0.3220 | 0.2399–0.2435 |
| 最大 tilt | 25.23°（t≈78.0 s） | 1.16°（t≈2.2 s 启动整定） |
| 最大 tilt（臂窗口内） | 21.3–25.2° | ≤1.16° |
| 关节峰值速度 | 3.14 rad/s | 3.14 rad/s |

改前 step0 臂动作窗口（38.7–40.2 s）峰值 11.76°，改后同一动作不再产生 >1.16° 的峰。

## 7. 单元测试与完整测试

- 新增 `tests/test_m4_3_2_r5_1_arm_transit.py`：12 例，覆盖 A–H（大位移触发、每 tick ≤0.01、增益恢复、异常恢复、小位移不触发、误差达标、预算/超时、返回签名）+ 配置合法性 + hold 期间增益。
- 红基线：`_scratch/b2a_r5_1_red.log`（11 例，2 failures + 23 errors）；绿：`_scratch/b2a_r5_1_unit2.log`（12/12 OK）。
- 全量：`_scratch/b2a_r5_1_full_suite_final.log` → **Ran 1245 tests in 88.387 s — OK**（1233 + 12）。
- 未修改任何既有测试期望。

## 8. 冻结区唯一例外及哈希记录

- `docs/M4_3_2_audit/E0_frozen_hashes.txt` 中 `m2b/platform/isaac_sim.py`：`79e9637a…163062`（68 321 B）。
- 改后：`4e3526ea…20f6a`（74 973 B）。
- 冻结区 62 文件逐文件校验（`_scratch/verify_frozen_hashes.py`，日志 `_scratch/b2a_r5_1_frozen.log`）：**changed=1（仅本文件）、missing=0、added=0**；其余 61/61 逐字节未变。
- 47 个 FROZEN 契约对象（`verify_frozen.py`，日志 `_scratch/b2a_r5_1/freeze47.log`）：**13/14 PASS**；C1–C12、C14 全过；C13「生产代码 287/287 未变」按预期 FAIL——该断言固定的是 Batch 1 冻结时刻，Batch 2A 与 R5.1 均为人工授权改动。MANIFEST `49a369dc…7853c8`、47 FROZEN、74 归档 0 差异（C12）均未变。
- 生产 287 文件基线对比（日志 `_scratch/b2a_r5_1/prod_hashes.log`）：changed=9（其中 8 个来自此前已授权的 Batch 2A / R1–R4：`adapters.py`、`config.py`、`harness.py`、`motion_wiring.py`、`plugins.py`、`scan_loop_v2.py`、`world/snapshot.py`、`scripts/run_m3_2_2_episode.py`），本轮新增唯一冻结区例外为 `m2b/platform/isaac_sim.py`；missing=0。
- 未修改冻结校验器、MANIFEST、Attestation、归档或哈希清单。
- 机器可读例外记录：`_scratch/b2a_r5_1/frozen_exception.json`。

## 9. 剩余问题

1. **`_retract_arm` 仍是一次性阶跃**：它在执行路径中（两步回放里把臂从 step0 姿态收回 home），同样无插值。实测该窗口峰值 tilt 0.85°、dq 达 3.14 rad/s，未造成失稳；按指令只读检查、不扩大范围，建议单开 R5.2 复用斜坡逻辑。
2. **误差余量偏薄**：step0 最终误差 0.02920 rad，距 0.03 rad 容差仅 2.7%。当前通过，但若负载/位姿变化，建议把最终接近段单独纳入后续验收。
3. **关节峰值速度未降低**：3.14 rad/s 与改前相同（斜坡限制的是指令目标速率，不是伺服瞬时速度）；安全性来自力矩摊平，不应在别处宣称“关节速度已降低”。
4. **阈值 0.5 rad 是本机器人/本负载标定值**：换负载或底盘配重后需重测（实验方法见 §2）。
5. Test B 用的是固定 `Q_STEP1`；生产路径的真实目标由 IK 给出，两者姿态不同但机理相同。若 IK 目标本身不可达/超力矩，仍会以 `arm_reached=false` 暴露，而不是靠斜坡掩盖。
6. 本轮按要求**未跑** 12 步 Agent 扫描、未做 R2 逐 tick 峰值改造、未修 Session、未接新 VLM。

## 10. 交付物与复现

| 产物 | 路径 | 备注 |
|---|---|---|
| 本报告 | `docs/M4_3_2_R5_1_PRODUCTION_ACCEPTANCE.md` | |
| 生产补丁 diff | `_scratch/b2a_r5_1/arm_drive_diff.txt` | 133 行 |
| 冻结例外记录 | `_scratch/b2a_r5_1/frozen_exception.json` | 前后哈希/清单 |
| 新增单测 | `tests/test_m4_3_2_r5_1_arm_transit.py` | 12 例 |
| 红基线日志 | `_scratch/b2a_r5_1_red.log` | 2 failures + 23 errors |
| 单测绿日志 | `_scratch/b2a_r5_1_unit2.log` | 12/12 OK |
| 全量日志 | `_scratch/b2a_r5_1_full_suite_final.log` | 1245 OK / 88.387 s |
| Test A/B/C 数据 | `runs/m3_2_2/r5_probe/{r5_1_testA_base,r5_1_testB_arm_r2,r5_1_testC_a2,r5_1_testC_b,r5_1_testC_c,r5_1_testC_d}/` | 每目录含 `ticks.csv` / `summary.json` |
| 改前对照 | `runs/m3_2_2/r5_probe/r5_replay_01..03/` | 25.234° |
| 阈值实验 | `runs/m3_2_2/r5_probe/r5_delta_005..10/` | 0.05–1.0 rad |

复现命令（约 100 s/次）：

```powershell
& D:\isaac\sim62\Scripts\python.exe _scratch\b2a_r5_probe.py --mode replay --label r5_1_testC_repro
& D:\isaac\sim62\Scripts\python.exe -m unittest tests.test_m4_3_2_r5_1_arm_transit -v
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests
```
