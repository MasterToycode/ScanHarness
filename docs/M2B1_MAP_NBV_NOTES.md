# M2-B.1 地图 / NBV 升级设计说明

状态：**代码与单测完成，未跑 Isaac 长仿真**。全量单测 145/145 通过（新增 27 条），
`m2b/mapping/voxel_map.py`、`m2b/nbv/{candidates,scoring,feasibility,greedy}.py`、
`rgbd_recon/`、已验收脚本、`runs/m2b_final_20261113_192001` 零改动。

新增文件（本次只新增这 4 个）：

| 文件 | 作用 |
| --- | --- |
| `m2b/mapping/target_env.py` | Target / Environment 双 `VoxelMap` + 按类切帧 + 环境障碍/净空/A* 入口 |
| `m2b/nbv/view_pool.py` | 低仰角/下部/支架两侧/多高度候选池，每轮从当前目标地图重生成 |
| `m2b/nbv/target_nbv.py` | `plan_next_view`：target-only 增益 + env 遮挡 + 环境碰撞 |
| `tests/test_m2b1_map_nbv.py` | 27 条纯 NumPy 单测（含一个解析式深度渲染器） |

---

## 1. 数据契约：在线策略到底能读什么

每帧只接收 4 个量（`TargetEnvMap.update` 的签名就是这 4 个参数，单测锁定参数表）：

| 参数 | 形状 / 类型 | 来源 |
| --- | --- | --- |
| `depth_m` | `(H, W)` float，米 | `distance_to_image_plane` annotator |
| `labels` | `(H, W)` 整数类图：0 忽略 / 1 目标 / 2 环境 | Isaac 实例/语义分割（`class_ids_from_instances` 做 id→类映射） |
| `T_world_from_camera_optical` | `(4, 4)` | **只用 `camera_fk`**（FK 正解） |
| `K` | `(3, 3)` | `frame.intrinsics.K` |

再加 FK 位姿、关节角、当前底盘位姿（调度用），就是全部输入。**没有** GT 网格、
GT 点采样、GT 位姿、GT 覆盖率、预生成视角列表的通道：三个新模块的签名里不存在
`gt / truth / mesh` 参数（单测 `test_signatures_have_no_gt_channel` 断言了参数表），
模块源码里也不出现 GT 资产名（`test_no_gt_asset_and_no_heavy_imports` 用 AST 检查
禁用 `isaacsim / omni / open3d / sapien / trimesh / mujoco` 与 `.obj`）。

**为什么像素级分割标签不算 GT 泄漏。** 它描述的是"这一像素的第一次返回属于哪一类"，
是相机本可观测的属性（等价于一个完美的语义分割网络），不提供任何被遮挡处的几何、
不提供机体坐标系下的真值形状、也不提供覆盖率分母。GT 覆盖率仍然只在离线
`scripts/evaluate_m2b.py` 里算。**诚实边界**：分割标签是"感知无误差"的仿真上界，
真实部署的检测误差不会出现；所以本阶段的覆盖率提升只能读作"决策层的上界"，
不能当作端到端效果。

**当前仿真侧的缺口（需要主脚本/场景补齐，不属本次改动范围）**：

1. `rgbd_recon/sim/capture.py` 目前只挂 `rgb` 与 `distance_to_image_plane` 两个
   annotator，没有 instance/semantic segmentation → 集成分支必须先加 annotator，
   再用 `class_ids_from_instances(ids, target_ids=(fuselage_id,), env_ids=(ground, stand, robot))`。
2. `rgbd_recon/sim/scene.py` 里**没有支架 prim**（`AircraftSceneSpec` 只有 DomeLight +
   GroundPlane + 机体引用）。支架遮挡只能用合成几何验证，见第 7 节；真机场景要建模支架
   并把它的 prim id 归入 ENV。
3. `metadata.json` 同时写了 `camera_fk` 与 `camera_gt`：集成时必须传 `camera_fk`，
   永远不要读 `camera_gt`（这是已验收 run 就有的离线诊断字段）。

---

## 2. Target / Environment 分离

`TargetEnvMap` 持有两个 `VoxelMap`（`target`、`env`），**同 spec、同 bounds**，
因此 `dims/lo` 完全一致、flat 索引可直接比较、`state` 数组可以逐元素合并
（`occupancy_map()` 就是这么来的）。构造时会校验两者网格一致，不一致直接抛错。

切帧（`split_depth`）是纯可见性操作：把不属于该类的像素深度置 `inf`，
`VoxelMap.update` 本来就把 `inf` 当作"无返回"。

```python
target_depth = np.where(labels == CLASS_TARGET, depth, np.inf)   # 只允许机身写 target
env_depth    = np.where(labels == CLASS_ENV,    depth, np.inf)   # 地面/支架/机器人写 env
```

**支架遮挡为什么是结构性成立的，而不是靠阈值过滤**：被支架挡住的机身像素，
它的第一次返回是支架 → 深度是支架的、标签是 ENV → 该像素根本不在 `target_depth` 里，
既不写 target 体素，也不留下观测方向（`dirs`）。机身被挡的那一条永远不会被算作
"已观测"。这一点由单测 `test_stand_pixels_never_become_target` 用几何事实断言：
每个 target 体素的 27 个盒内采样点中至少一个从相机看**不被支架盒挡住**；
同时被挡的中央条带 `|x| < 0.08` 里没有任何 target 体素，而同一相机的无支架对照场景里有。

**统计口径**：`estimated_coverage()` = `target.n_done / target.n_surface`，只算机身；
`update()` 返回的 dict 同时给 target/env 两侧的像素数、surface/done/frontier 与
逐帧 delta（`target`、`environment` 两个子 dict），summary 里写死 `"gt_in_policy": False`。

**已知限制：free space 按类各自刻。** `VoxelMap.update` 把"表面写入"和"沿射线刻自由空间"
耦合在一次调用里，所以 target 子图只用 target 射线刻自由、env 子图只用 env 射线刻自由。
决策链只读 `SURFACE`、frontier 与 `dirs`（遮挡只看 SURFACE、增益只数 frontier），
不读 free，所以对决策无影响；彻底解耦需要改 `VoxelMap`，超出本次"不重写"的约束。

---

## 3. 环境地图的四个用途

| 用途 | 入口 | 说明 |
| --- | --- | --- |
| A* 底盘规划 | `TargetEnvMap.astar_grid()` / `plan_next_view(grid=None)` | target∪env 的高度带点云，**排除地面**（`z_lo_m=0.05`），保留机身低处（它是真实障碍） |
| 臂/底盘碰撞 | `check_candidate(map=occupancy)` | `plan_next_view` 用 `env_occluders()` 把 env 表面并进 target 的 `state` 再查 clearance |
| 相机视线遮挡 | `score_target_views` | env 表面挡住射线 → 被挡 frontier 得 0 增益 |
| 底盘净空 | `chassis_clearance(xy)` | 到最近障碍点的水平距离，可直接做安全门限 |

`obstacle_points(z_lo_m=0.05, z_hi_m=0.70)` 的高度带是显式参数：地面不是障碍，
机身腹部是障碍。`target_env.py` 直接实现了一份 band 过滤，`target_nbv.py` 另有一份
同名函数供"只拿到两个裸 `VoxelMap`"的调用方使用（两者语义一致，后者不含 TargetEnvMap）。

---

## 4. 候选池升级（`m2b/nbv/view_pool.py`）

格点：`(聚类目标, eye 高度偏差, 方位角, 底盘半径)`。默认 `LowAngleConfig`：

```
standoff_m=0.55   base_radii_m=(1.15, 1.45)   azimuths=12
eye_height_deltas_m=(-0.10, -0.04, 0.02, 0.12, 0.26)   # 相对目标体素高度，负值=相机低于机身
eye_z_min_m=0.12  eye_z_max_m=0.95  base_z_m=0.30
max_targets=6  cluster_size_m=0.18  max_candidates=60  min_cells_for_lattice=12
```

四个族（`classify_family`，方位角 θ 为底盘站位角）：

| 族 | 判据 | 含义 |
| --- | --- | --- |
| `side_low` | `abs(sin θ) >= cos 30°` 且 `Δh <= +0.02` | 机身两侧、相机不高于机身（支架挡住正下方时的主要产能） |
| `under_low` | `Δh <= -0.04` | 相机低于目标，仰视腹部/下侧 |
| `level` | 其余 | 与目标大致等高 |
| `high` | `Δh >= +0.20` | 俯视上表面 |

**每轮从当前地图重生成**：`frontier_cells()`（空则 `surface_points()`）→
`_cluster_centres(...)` 取目标簇 → 逐簇布格点。没有游标、没有册子。
单测断言：同一 map 重复调用结果完全一致（确定性）；地图更新后所有 `target_world`
与相机位置都变了（`test_pool_is_regenerated_from_current_map`，
阈值 `> 0.01 m`，实际远大于此）。

**族间轮转**：最终池按"族优先、逐 rank 轮转"填满，所以 `max_candidates` 变小
也不会塌成一族一簇（单测 `cap=5` 仍覆盖 ≥2 族）。生产默认池 60 条 = 4 族 × 15 条
（在真实帧上实测就是这个分布）。

**visited / failed 键**：`candidate_id`（`m2b1_t{ti}_{family}_r{半径}_a{方位}_d{Δh}`）
与 `group_key(candidate) = "m2b1_g{target_index}:{family}"`。后者比旧的
`ViewCandidate.group_id`（`"g{ti}:{radius}"`）更细：一次"下部视角零增益"不应该把同半径
的侧向视角一起退役。

注意过滤键**不向后兼容**：新池只匹配新 `candidate_id` 与新 `group_key`
（唯一例外是冷启动回退到旧池时，旧 id/`group_id` 照旧生效）。所以主脚本接入时
要把 `used_candidate_ids` 换成新 `candidate_id`、把 `failed_groups` 换成
`group_key(...)`，否则已访问/已失败视角会被重复选中。

**回退**：目标图 cell 数 `< min_cells_for_lattice`（冷启动）时直接返回旧
`generate_candidates` 的 bootstrap 池（`kind="bootstrap"`，id 以 `t{ti}_bootstrap_` 开头），
保证第一帧仍有 3 个起步视角。

---

## 5. 决策入口（`m2b/nbv/target_nbv.py`）

`plan_next_view(...)` 与 `greedy.select_best` **同判据**，返回同类型
`(ScoredCandidate | None, list[ScoredCandidate])`：

* `gain = score_target_views(...)`（target frontier，env 遮挡）；
* 不满足 `min_gain=1.0` 直接跳过（不计入 scored，与 greedy 一致）；
* `path = grid.plan(start_xy, c.base_xy)`；`not path.ok` 或终点误差 `> 0.10 m` → `path_unreachable`；
* `check_candidate(..., map=occupancy)` → 失败原因沿用 `ik_failed / arm_motion_too_large / arm_collision`；
* `motion = path.length_m + 0.15 * arm_cost_rad`，`score = gain / (motion + 1e-6)`；
* 可行集里取 `(score, gain)` 最大者。

`TargetNBVConfig`：`min_gain=1.0, epsilon=1e-6, arm_cost_weight=0.15,
max_gain_candidates=60, use_env_occluders=True, obstacle_z_lo_m=0.05, obstacle_z_hi_m=0.70`。
`use_env_occluders=False` 可复现 M2-B 的"只看 target 遮挡"行为，做 A/B。

**env 遮挡的实现（不改 `score_views` 的原因）**：`score_views` 与 `check_candidate`
只读 `map.state == SURFACE`（`scoring.py:181`、`feasibility.py:41`）。
`env_occluders()` 是一个上下文管理器：把 env 的 SURFACE 体素临时写进 target 的
`state`，同时 `done = 1`（所以它们**永远不会成为 frontier、不会贡献增益**），
退出时（含异常）从 `finally` 恢复原数组。好处：不复制 130 行打分逻辑、`ScoredCandidate`
类型不变、已验收行为零改动；代价是每次打分多两次数组拷贝（res 0.02 下约 0.9 MB ×2，实测可忽略）。

---

## 6. 主脚本怎么接（集成注意）

最小改动形态（在**新**脚本或新分支里做，不要改已验收的 `scripts/run_m2b_scan.py`）：

```python
from m2b.mapping.target_env import TargetEnvMap, CLASS_ENV, CLASS_TARGET  # noqa
from m2b.mapping.voxel_map import MapSpec
from m2b.nbv.target_nbv import TargetNBVConfig, plan_next_view
from m2b.nbv.view_pool import LowAngleConfig, group_key

# 1) 建图：与已验收 run 同 res / 同 bounds
state_map = TargetEnvMap(MapSpec(res=0.02, min_dirs=2, min_angle_deg=35.0, pad=0.2),
                         bounds=[[-1.6, -1.1, 0.0], [1.6, 1.1, 1.0]])

def observe(tag):
    frame, _ = capture_frame(app, camera, frame_id=tag)
    labels = class_ids_from_instances(seg_image,            # 新增的 instance annotator
                                      target_ids=(fuselage_prim_id,),
                                      env_ids=(ground_id, stand_id, robot_ids))
    fk_pose = robot.world_from_base().compose(robot.base_from_arm()).compose(robot.chain.fk(q))
    info = state_map.update(frame.depth, labels, fk_pose.matrix(), frame.intrinsics.K)

# 2) 决策
best, scored = plan_next_view(
    target_map=state_map.target, env_map=state_map.env,
    chain=robot.chain, current_q=robot.read_joint_positions(),
    current_base=robot.world_from_base(),
    pool_config=LowAngleConfig(), nbv_config=TargetNBVConfig(min_gain=1.0),
    feasibility_config=FeasibilityConfig(body_check=True, max_arm_joint_delta_rad=5.5),
    fov_deg=30.2, width=320, height=240,
    visited_keys=used_candidate_ids | {r["tag"] for r in log},
    failed_keys=failed_groups,
    grid=state_map.astar_grid(),          # 也可以不传，内部会用高度带点云自建
    base_from_arm=robot.base_from_arm(),
)

# 3) 零增益反馈：用更细的键
if gain <= 0:
    failed_groups.add(group_key(best.candidate))
```

必须注意的 5 条：

1. **位姿只用 `camera_fk`**。`metadata.json` 里 `camera_gt` 是离线诊断，不进策略。
2. **`K` 用 `frame.intrinsics.K`**。320×240 下真实 `fx = fy = 213.33`
   （`0.024/0.036*320`）；不要用打分用的 `fov_deg=30.2` 反推，那个值对应
   `fy≈222`，反投影会偏（本次冒烟就踩过：反投影与记录的 `.ply` 对不上）。
3. **res / bounds 与已验收 run 对齐**（0.02，±1.6 / ±1.1 / 0–1.0），否则
   `target`、`env` 与旧 run 的体素数不可比。
4. **零增益反馈键换成 `group_key`**（或 `candidate_id`）。旧的 `group_id`
   粒度是 `(target, radius)`，会把同一半径下的其它族一起退役。
5. **`evaluate_m2b.py` 的硬编码裁剪**（`x∈(-0.90,0.90), y∈(-0.20,0.20), z>0.003`）
   在新 run 里可以退化成"只用 target 子图产生的点云"，不再需要人肉裁剪；
   已验收 run 的评测不动。
6. **`base_from_arm` 必须传**（`robot.base_from_arm()`）。`check_candidate` 把候选相机
   目标表达成"相对底盘"再交给 `solve_ik`，而 `solve_ik` 要求 `to_frame == chain.base_frame`
   （`base_link`）；只给裸底盘位姿时帧名是 `mobile_base`，IK 会直接抛
   `ValueError: target to_frame must be 'base_link'`。端到端单测里就是按
   `ARM_MOUNT_TRANSLATION_M`（0.05, 0, 0.42，`base_link→mobile_base`）复现机器人挂载的。

---

## 7. 真实帧冒烟（不跑 Isaac，只读已冻结数据）

用 `runs/m2b_final_20261113_192001` 的 13 个 `Depth.npy` + `camera_fk` 重建，
先自检反投影：与同帧 `pointcloud_world_fk.ply` 逐点最近邻 **median = p99 = 0.0**
（完全重合），说明几何链路与已验收 run 一致。

分类标签用几何代理（`z < 0.05` → ENV，其余 → TARGET；**只是为了跑通接口**，
不是生产标签；腹部落到 0.05 以下的机身面会被误记为 ENV，所以 target 体素偏少）：

| 口径 | surface | done | coverage |
| --- | --- | --- | --- |
| union（target+env） | 22,326 | — | 0.415 |
| target | 1,854 | 661 | **0.357** |
| env | 20,472 | 8,614 | 0.421 |

union 数字与已验收 run 的 22,282 / 0.416 对齐（44 体素差来自几何代理标签），
所以这个分离是忠实的。**target 只占 union surface 的 8.3%** ——
已验收 run 的 `estimated_coverage()=41.6%` 里，绝大部分分母是地面与机器人。

另一个直接读到的事实（不依赖任何标签阈值）：**13 帧里有 8 帧整幅深度最大
world-z ≤ 0.011 m，即没有任何机身返回**，那些帧的相机高度是 0.27–0.29 m
（`init`、`iter_04`、`iter_07`、`iter_09`、`iter_11` 五帧才有机身点）。
这和 M2-B 的 12 次决策里只有 6 次正增益是同一件事的两面：单地图的 frontier/增益
被地面主导，选出的视角会对着地板。M2-B.1 的 target-only 统计 + env 遮挡正是冲这点。

性能（本机，res 0.02，320×240）：

| 步骤 | 耗时 |
| --- | --- |
| 4 帧建图（双图） | 0.09 s |
| 60 条候选池生成 | 0.14 s |
| 60 位姿 × 320×240 打分（含 env 遮挡） | 0.17 s |
| A* 1.6 m 路径 | < 0.01 s |

---

## 8. 测试

```
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -v
```

结果：**145 tests OK**（原有 118 + 新增 27，7.5 s）。新增文件
`tests/test_m2b1_map_nbv.py`，纯 NumPy，自带一个解析式渲染器
（针孔 + 轴对齐盒 slab 求交 + 地平面，`depth == 光线参数 t`）：

| 要求 | 对应测试 |
| --- | --- |
| target/env 分离 | `test_update_keeps_target_and_environment_apart`、`test_occupancy_is_union`、`test_split_depth_masks`、`test_class_ids_from_instances` |
| 支架遮挡 | `test_stand_pixels_never_become_target`（几何断言 + 无支架对照）、`test_environment_surface_blocks_information_gain`（gain 150 → 0） |
| 低角度候选 | `test_families_include_low_and_under`、`test_cameras_go_below_target_height`（elevation < 0）、`test_both_flanks_and_multiple_heights`、`test_classify_family_thresholds` |
| GT 不进策略 | `test_signatures_have_no_gt_channel`、`test_no_gt_asset_and_no_heavy_imports`、`test_labels_cannot_invent_geometry`（标签不能凭空造几何） |
| 候选非固定 | `test_pool_is_regenerated_from_current_map`（同图确定性 + 换图后 target/pose 改变）、`test_pool_cap_spans_families`、`test_visited_and_failed_filters`、`test_small_map_falls_back_to_bootstrap_pool` |
| 不破坏地图 | `test_env_occluders_restore_on_exception`（异常路径也恢复数组）、`test_zero_gain_returns_none_without_touching_maps` |
| 端到端调度 | `test_end_to_end_with_real_ur10e_chain`：真实 UR10e 链 + 合成机身图，池→增益→A*→IK/碰撞→选择全链路，6/6 候选 `reason=ok`、IK 误差 0.0，选中 `high` 族 gain 167 / A* 1.81 m / score 92.4 |

---

## 9. 明确缺口

1. **真实分割 annotator 未接**：本次不跑 Isaac，`labels` 只在合成场景与几何代理下验证过。
   支架 prim 也不存在，遮挡成立性用合成盒验证，真机场景需补支架几何。
2. **IK / 碰撞路径只在合成图上跑通**：端到端单测（真实 UR10e 链）6/6 候选 `ok`，
   但还没在 Isaac 实机（含支架/机器人自遮挡）上跑；首次接入应先跑 1–2 轮与
   `select_best` 的对照，确认 `path_unreachable / ik_failed` 比例没有异常升高。
3. **免费空间按类分离**（见第 2 节），对决策无影响但会让 `n_free` 偏小，报告中不要引用。
4. **未做 A/B 数据**：`use_env_occluders=False` 已就绪，需在真跑里出对照。
5. 几何代理标签把腹部落到 z<0.05 的机身面算进 ENV，第 7 节的 target 体素是**下界**；
   正式跑用 Isaac 分割就没有这个问题。


