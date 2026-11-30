# 物理合理性审计：相机 / 机械臂 / 底盘有没有穿过物体（2026-11-30）

只读审计，脚本 `scripts/audit_m5_clearance.py`，原始结果 `runs/m5_v2/_logs/clearance_audit_20261130.json`。
覆盖已跑完的四个整机 episode（D·DeepSeek 14 步、D·GPT-6 34 步、H·DeepSeek 52 步、H·GPT-6 32 步）。

## 结论先说

- **相机：全程没有碰过、穿过飞机。** 四格的最小距离分别是 5.61 / 17.24 / 12.09 / 12.79 cm，没有一步低于 2 cm。
- **底盘：没有撞过支架。** 底盘中心到最近支架轴线的水平距离最小 45.3 cm（D·DeepSeek），其余 ≥64 cm。
- **机械臂：有过一次真实的穿模。** D·GPT-6（无 harness 直控）第 28 步，机器人把底盘开到机翼下方，
  肩部回转中心离机翼下表面只有 **1.91 cm** —— 肩部外壳半径约 0.11 m，即肩部与上臂**扎进机翼约 9 cm**。
  D·DeepSeek 也有 3 步腕部进入其 4.5 cm 名义半径内（超出 0.3 cm），属临界擦碰；两个 H 臂（有 harness）**零穿透**。

## 口径：物理违规是一等结果指标（2026-11-30 定案）

**物理违规与 R@2cm / P@2cm / Chamfer 同级，是结果指标，不是脚注。** 主表每格都带两列
（`scripts/evaluate_clouds.py`）：

- `physics_violation_steps`：该 cloud 对应的动作区间内出现过违规的执行动作数（区间 = 上一个 cloud 之后到本 cloud
  为止的动作；步号轴见下一段，**不是**直接拿 cloud 的 `step_K` 标签去比）；
- `physics_max_penetration_m`：同一区间内的最大侵入（米）；
- `physics_available`：这一格有没有物理数据。episode 没有 `physics.jsonl` 时前两列是 `null`、
  此列为 `False`，**不是 0**；主表用 `--require-physics` 让缺文件直接报错退出，避免"没测"被读成"没违规"。

**检测器只有一套。** 在线 `m2b/platform/physics_audit.py::audit_step` 每步往 episode 根目录写
`physics.jsonl`（`step / camera_clear_m / link_clear_m / min_clear_m / penetration_m / violations /
n_surface_points`）与 `physics_summary.json`；离线评测读同一份 JSONL 做聚合，**不重算距离**，
所以两臂不是各测各的。半径（肩 0.11 / 肘 0.08 / 前臂 0.055 / 腕 0.045–0.05 m）与判定阈值同源，
评测结果的 `ruler.physics_detector` 固定记录
`{"wall_m": 0.0, "eps_m": 0.005, "radii_source": "m2b/platform/physics_audit.py"}`：
`wall_m = 0` 表示目标按**表面**处理（不加实体壁厚，判据就是"到表面距离 − 名义半径"），
`eps_m` 是检测器的数值容差，`radii_source` 指向在线实现，口径可复现。

**步号轴（最容易错的一处）。** `physics.jsonl` 的 `step` 不是 cloud 的 `step_K` 标签：在线监测每行都写
`step_source = "executed_action_ordinal"`，它是**已执行动作的 0 基序号**（安全拒绝走 `execute()` 里的提前
`return`，既不写日志也不递增，所以序号只数真正 dispatch 出去的动作）。离线评测用
`scripts/evaluate_budget_curve.py` 已有的 actions 轴把它接回 cloud：一个含 K 个动作的 cloud（D 臂
`step_K` 就是 K 个动作，H 臂第 K 个存盘 cloud 也是 K 个动作）拥有动作序号 `0..K-1`，于是 `step_K` 这一行
覆盖「上一个 cloud 之后、到本 cloud 为止」的动作，序号不重复也不漏。解析出的约定写进
`ruler.physics_detector.cloud_convention`（`pre_action` = D，`post_action` = H），来源写进
`cloud_convention_source`（`auto` = 由 `clouds/initial.npz` 或 `direct_loop.json` 判定，`fallback` = 手工/
诊断 episode 缺这两个标记时按 `pre_action` 处理），`step_axis` 恒为 `executed_action_ordinal`。口径不靠记忆，
靠每行 JSON/CSV 里的 ruler。

**两档阈值不是一回事。** `violations`（因而 `physics_violation_steps`）只在 `clear < -eps_m`、也就是侵入
超过 5 mm 时成立；更小的重叠只进 `penetration_m` / `physics_max_penetration_m`，不算违规步。所以
D·DeepSeek 那 3 个「腕部 0.3 cm」步在 GT 审计里算擦碰，在线口径下 `physics_violation_steps = 0`、
`physics_max_penetration_m ≈ 0.003`；其余三格两档给同一结论（H 都是 0，D·GPT-6 都是 2 步 9.1 cm）。
另外，本文件下表的步号来自 `frames/NNNN/record.json` 的 `frame` 字段（与 cloud 的 `step_K` 同轴），
它**不等于** `physics.jsonl` 的动作序号，引用审计步号时不要当成离线列的行号。

**两臂同等检测、只记录不阻断。** 监测是被动旁路：同一检测器、同一半径、同一阈值施加在 H 与 D 上，
不参与决策、不拒绝动作、不给策略任何提示，也不因违规而重跑。因此"H 零违规 / D 有违规"是**行为差异**，
不是检测差异；反过来，D 臂"0 次安全拒绝"也不能读成"没有碰撞"——安全闸只查相机，不查臂体。

## 判定方法

- GT 网格是单层壳（不 watertight，31,556 个松散体），"在物体内部"没有定义，所以用**到表面的距离**做判据：
  距离塌到 0 就是接触/穿透。
- 相机位置：直接用每步记录的 `actual_camera_pose`。
- 机械臂：用记录的 6 个关节角做正运动学，得到每个关节原点位置。URDF 里没有机械臂在底盘上的安装偏置，
  所以每格用记录相机位姿**反解**该偏置（求得 D 臂 `(0.05, 0, 0.42)` m、H 臂 `(0.058, 0, 0.404)` m，
  残差 ≤1 cm，D 臂为 0，说明与执行器自身模型一致）。
- 再用 UR10e 名义碰撞半径补齐"关节原点"到"实体表面"：肩 0.11、肘 0.08、前臂 0.055、腕 0.045/0.05 m
  （本机 Isaac 只装了 URDF，没有随包的 collision STL，所以半径取保守标称值，不是实测网格）。
- **第二版改成连杆胶囊**：球只覆盖关节，一个 5.5 cm 粗的前臂从机翼里穿过时两端关节可以都很干净。
  现按 `LINK_RADII_M`（唯一来源 `m2b/platform/physics_audit.py`）把肩球、上臂（肩→肘）、肘球、
  前臂（肘→腕1）、腕1、腕2 全部建成胶囊，每段沿轴线取 25 个采样点算到 GT 的距离再减半径。

| 臂 | 步数 | 相机最小 | 胶囊最小间隙 | 侵入（≥5 mm） | 底盘-支架最小 |
|---|---|---|---|---|---|
| D · DeepSeek | 14 | 5.61 cm | **−0.79 cm（腕2，第 0–2 步）** | 3 步 × 0.8 cm | 45.3 cm |
| D · GPT-6 | 34 | 17.24 cm | **−9.09 cm（肩，第 28 步）** | 2 步 × 9.1 cm（第 12、28 步） | 64.8 cm |
| H · DeepSeek | 52 | 12.09 cm | +2.35 cm（前臂，第 10 步） | 0 | 85.9 cm |
| H · GPT-6 | 32 | 12.79 cm | **−5.49 cm（前臂，第 26 步）** | 2 步 × 5.5 / 4.8 cm（第 26、29 步） | 69.6 cm |

第一版只查关节原点的表（`0 / 0 / +0.3 / +9.1`）**漏掉了 H · GPT-6 的两步前臂穿翼**：那两步
`forearm_link→wrist_1_link` 轴线离 GT 曲面 0.68 / 1.42 mm，而前臂半径 5.5 cm。同一份回放
（`_scratch/replay_arm_clearance_gt.json`）显示新的规划侧胶囊判据恰好推翻这两步，且对
H · DeepSeek 的 52 步一步不翻。

第 28 步几何：底盘 `(0.278, 0.864, 0.240)` m，肩回转中心 `(0.277, 0.811, 0.840)` m，
最近表面点 `(0.268, 0.810, 0.824)` m —— 肩中心比机翼下表面高 1.6 cm，即已经在翼面之间。

## 这不是"审计噪声"，是真实缺口

1. 安全闸只检查**相机**净空，从不检查机械臂本体。所以"D·GPT-6 零安全拒绝"不代表没有碰撞。
2. 底盘落点只做 2D A* + 相机净空，没有"肩部立柱上方是否被物体压住"这一条；直控臂的底盘位置由
   `derived_0.90` 从相机位反推，正好会开到机翼下面。
3. 既有文档早已承认"无完整机械臂 self-collision 与连续轨迹规划"，但没有承认"底盘开到低垂物下会穿模"这一条。

## 建议的修法（物体无关，不许按物体调参）

在候选/底盘落点处加一条**立柱净空**判据：用**在线观测到的目标体素**（不是 GT）查底盘肩柱 footprint
（半径 0.15 m）内、`base_z + 0.71 m` 以下的占据体素；命中则换下一个底盘落点。阈值 0.71 m =
安装 0.42（`m2b/mobile/robot.py::ARM_MOUNT_TRANSLATION_M`）+ 肩轴 0.18（FK 实测 shoulder_pan
z=0.1807）+ 肩壳 0.11，不含任何物体名/物体尺寸（0.62 的旧推导把已含在起点里的底盘高度又加了一次）。
再补一条臂体判据：把肩球、上臂、肘球、前臂、腕1、腕2 建成胶囊，纳入 plan 侧检查
（`agent_harness/motion_wiring.py::arm_link_collision`），半径直接 import 审计模块的 `LINK_RADII_M`。

## 边界（必须一起写进报告）

- 只审了**每步记录的位姿**，没有连续碰撞检测；步与步之间的连续轨迹仍未被验证。
- 半径是 UR10e 标称值，不是本机实测碰撞网格；结论方向不受影响（9.1 cm 远大于半径不确定度）。
- H 臂的关节位置用的是 `plan.q_goal_rad` + `plan.base_pose_world`（计划值），实际底盘误差约 7 cm；
  D 臂用的是实测值。
