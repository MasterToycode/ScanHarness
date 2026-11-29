# 地图、世界模型与持久状态：源码 / 真实样本证据

> 只读审计，2026-11-20。范围：产品源码与指定小样本；未运行 Isaac、未调用 API、未改产品代码、未扫描整个 runs。先读 CLAUDE 注意事项，使用 lead 已同步的 CodeGraph explore 定位，再逐段 read。数组示例使用 Python `np.load(path, allow_pickle=False)`；打印 dtype、shape、前三元素/行，不展开整幅图。配套机器可读数据见 [maps_state.json](<maps_state.json>)。

## 1. 先分清五种“地图”

| 对象 | 真正存什么 | 可恢复边界 | 源码 |
|---|---|---|---|
| simulator `_points` / `_colors` | 每次有效目标帧的世界坐标原始反投影点，直接 concatenate；RGB 与点逐一对应 | 运行时累积数组；不是体素图，不含 free/unknown/direction | [初始化](<../../../m2b/platform/isaac_sim.py#L332-L333>)、[追加](<../../../m2b/platform/isaac_sim.py#L646-L705>) |
| target/env `VoxelMap` | 同网格两份 dense 三态 occupancy + direction bits + done | 数组加网格/spec 才能恢复体素状态；没有 RGB/完整逐点轨迹 | [分图构造](<../../../m2b/mapping/target_env.py#L165-L185>)、[数组](<../../../m2b/mapping/voxel_map.py#L112-L140>) |
| `BeliefMap` | 只读 target，另存逐体素观测史、区域摘要、map_version | 专门的 belief snapshot 可恢复 target + belief；不恢复 env/物理仿真 | [更新](<../../../agent_harness/belief.py#L288-L310>)、[导出](<../../../agent_harness/belief.py#L713-L768>) |
| `WorldState` / `ScanStateSnapshot` | 三层摘要、版本、引用、有限 patches/frontiers/candidates/history | JSON 可反序列化摘要，但无法凭摘要重建数百万 voxel、原始点云或 Isaac 状态 | [world 明确 summary-only](<../../../agent_harness/world/types.py#L20-L21>)、[snapshot](<../../../agent_harness/world/snapshot.py#L469-L541>) |
| memory / session / map_store | 分别是跨层落盘组织、决策链路组织、checkpoint/delta 体素归档 | 三者不是同一个恢复 API；下文分别列出 | [memory](<../../../agent_harness/memory.py#L242-L254>)、[session](<../../../agent_harness/world/session.py#L197-L227>)、[map_store](<../../../agent_harness/recording/map_store.py#L603-L741>) |

## 2. 全局点与颜色：不去重的累积点 ≠ SURFACE 体素中心

- `_points`: `float32 (N,3)`，世界系、米；`_colors`: `uint8 (N,3)` RGB；初始化均 `(0,3)`。`PointCloud.__post_init__` 强制该 dtype/shape，世界变换最终 cast float32。[isaac_sim.py:332–333](<../../../m2b/platform/isaac_sim.py#L332-L333>)；[types.py:180–215](<../../../rgbd_recon/types.py#L180-L215>)；[geometry.py:218–230](<../../../rgbd_recon/geometry.py#L218-L230>)。
- 融合 pending frame 只消费一次；质量闸开启且 invalid 时不更新地图、不追加点。目标 mask 外深度设 inf；使用实际 FK 位姿反投影。先 `target_env.update`、`_map_revision += 1`，后 concatenate 点和 RGB；不是 TSDF、不是 ICP，也没有在这条 append 路径进行 voxel downsample。[isaac_sim.py:646–705](<../../../m2b/platform/isaac_sim.py#L646-L705>)。
- 原始 RGB 来自相同 valid pixel 的 `colors_from_rgb`，不能把显示用热力颜色当传感器 RGB。[geometry.py:247–268](<../../../rgbd_recon/geometry.py#L247-L268>)。
- `VoxelMap.surface_points()` 是 `state==SURFACE` 的**体素中心**，float64 `(S,3)`，没有 RGB。`--save-map` 的 surface NPZ 只写 `points float64 (S,3)` 与 `map_version int64 (1,)`，不是 `_points` 全量，也不是完整地图归档。[voxel_map.py:347–359](<../../../m2b/mapping/voxel_map.py#L347-L359>)；[run_m3_2_2_episode.py:335–342](<../../../scripts/run_m3_2_2_episode.py#L335-L342>)。
- 实时 USD 显示用 `z_gradient_colours`，从 z 映射蓝红 uint8；点宽 10 mm，径向外偏 4 mm **仅用于显示**，不改地图。不能从画面反推 RGB、真实点坐标或重建精度。[live_scan_overlay.py:15–60](<../../../visualization/live_scan_overlay.py#L15-L60>)。

## 3. target / env：数组、状态码、坐标与更新

### 数组与网格

`state uint8 (n,)`，`dirs uint32 (n,)`，`done uint8 (n,)`；`n=nx*ny*nz`。`state`: UNKNOWN=0 / FREE=1 / SURFACE=2；`done`: 0/1；`dirs` 低 26 位为离散观察方向集合，不是 RGB/normal/probability。[voxel_map.py:9–40](<../../../m2b/mapping/voxel_map.py#L9-L40>)；[voxel_map.py:112–140](<../../../m2b/mapping/voxel_map.py#L112-L140>)。

`ijk=floor((p_world-lo)/res)`；`flat=ix*(ny*nz)+iy*nz+iz`，Z 最快；中心 `lo+(ijk+0.5)*res`。构造先加 pad，再 ceil dims，再 `hi=lo+dims*res`；不是从数组 shape 猜三维轴顺序。[voxel_map.py:112–178](<../../../m2b/mapping/voxel_map.py#L112-L178>)。

MapSpec 类默认 res=0.04 m、min_dirs=2、min_angle_deg=35、pad=0.5 m、near=0.05 m、free_stride=4、n_free_samples=10、depth_min/max=0.05/20 m；Isaac 配置默认 map_res_m=0.02，建图用 pad=0.2。因此不要把类默认 4 cm 写成真实实验分辨率。[voxel_map.py:43–59](<../../../m2b/mapping/voxel_map.py#L43-L59>)；[isaac_sim.py:215](<../../../m2b/platform/isaac_sim.py#L215>)、[isaac_sim.py:566–573](<../../../m2b/platform/isaac_sim.py#L566-L573>)。

### 观测怎样改图

1. 相机光学系 X 右/Y 下/+Z 前，深度是光轴 Z 米；`p_world=R@p_camera+t`。有效深度端点投到网格，unique flat hits 写 SURFACE。世界系 Z 上，变换按 `to_from` 命名；不是 ray distance。[voxel_map.py:85–95](<../../../m2b/mapping/voxel_map.py#L85-L95>)、[voxel_map.py:266–279](<../../../m2b/mapping/voxel_map.py#L266-L279>)。
2. 体素中心指向相机的单位方向，选 26 DIR 中最大 dot 的 bin，`dirs |= bit`；done 满足方向数与角度兼容要求后置 1。默认要求至少两个相隔超过 35° 的方向；done 单调，不代表 GT 完整。[voxel_map.py:181–202](<../../../m2b/mapping/voxel_map.py#L181-L202>)、[voxel_map.py:280–296](<../../../m2b/mapping/voxel_map.py#L280-L296>)。
3. FREE carving 从 stride4 像素格采样；以 `z*||ray||` 得欧氏 range，从 near 到端点取 10 个区间中点；只将 UNKNOWN 写 FREE，绝不抹去 SURFACE。随后 recount；`est_coverage=n_done/n_surface` 只对已发现表面，空图为0；frontier=`SURFACE & done==0`。[voxel_map.py:298–359](<../../../m2b/mapping/voxel_map.py#L298-L359>)。
4. 语义 class 标签是 IGNORE=0 / TARGET=1 / ENV=2；这与 voxel 状态码是两套语义。target depth 只保留 label1，env 只保留 label2，其余 inf；两图独立 update、各自沿本类 return carve free。支撑遮挡不会凭标签“补出”后面的机身。[target_env.py:63–100](<../../../m2b/mapping/target_env.py#L63-L100>)、[target_env.py:126–159](<../../../m2b/mapping/target_env.py#L126-L159>)、[target_env.py:205–237](<../../../m2b/mapping/target_env.py#L205-L237>)。

`target_points` 仍是目标 SURFACE 中心；`occupancy_map()` 是 target|env 用于碰撞的快照，不带 dirs，不能当 NBV 观测方向图。[target_env.py:244–258](<../../../m2b/mapping/target_env.py#L244-L258>)。早期 target_env 模块关于“决策不读 free”的注释针对早期路径；当前 evidence exploration 存在 free-unknown frontier，不能把旧注释推广到整个当前 harness。

## 4. BeliefMap：观测历史与可恢复 target 快照

- 额外 dense 数组：`obs_count/first_step/last_step/first_obs/last_obs int32 (n,)`，初值分别0和-1；`free_seen uint8 (n,)` 初值0；history 为 JSON list。first/last_obs 是 history 索引，不是文件 ID。[belief.py:192–197](<../../../agent_harness/belief.py#L192-L197>)、[belief.py:370–392](<../../../agent_harness/belief.py#L370-L392>)。
- 更新不写 target；simulator 已融合，belief 重新计算 unique target hit，按自身 obs_count 判“此前未见”；每 accepted 帧对每个命中体素加1（不是每像素加1），记录首次/末次 step/history；free_seen 做一次性标记；区域按命中表面触及，free 穿过不算 observed region。[belief.py:288–310](<../../../agent_harness/belief.py#L288-L310>)、[belief.py:372–428](<../../../agent_harness/belief.py#L372-L428>)。
- accepted 更新令 `map_version=map_version_before+1`，即使重复观察也可推进；invalid 走 reject、不当新融合。此版本不是 distinct voxel 数或 `_map_revision` 的别名。[belief.py:344–358](<../../../agent_harness/belief.py#L344-L358>)、[belief.py:426–428](<../../../agent_harness/belief.py#L426-L428>)。
- 导出 schema `m3-1-belief-snapshot.1`：`belief_voxels.npz` 装 `state/dirs/done` + 上述6个 belief arrays；`belief_snapshot.json` 装网格 lo/hi/dims/res/spec、region_grid/profile、map_version、n_surface/n_done/n_free/n_frames、history、array_file/keys。[belief.py:88](<../../../agent_harness/belief.py#L88>)、[belief.py:713–768](<../../../agent_harness/belief.py#L713-L768>)。
- restore 先校验 schema、profile、fingerprint、array shape、状态/bit 范围、计数、history，再写 target/belief，重计数，恢复 map_version/history。仅该恢复路径有意写 target；它不恢复 env、原始 RGBD 累积点、动力学或执行器。[belief.py:770–886](<../../../agent_harness/belief.py#L770-L886>)。

## 5. World / Snapshot / EnvironmentAdapter：摘要和版本

### 四个版本不能合并

`map_version` 来自 belief；`env_version` 来自 adapter；`state_version` 每次 `WorldModel.update_from_observation` 加1；`evidence_version` 为 evidence 自带 map_version，缺失则回退 map_version并 notes 标注，可能与当前地图不同。[world_state.py:98–170](<../../../agent_harness/world/world_state.py#L98-L170>)；[types.py:350–388](<../../../agent_harness/world/types.py#L350-L388>)。

EnvironmentAdapter 不写活图；用 `(n_surface,n_done,n_free,n_frames)` O(1) signature 变化推进 env_version。版本是 adapter 视角的相对推进；初始版本0仍可能已有占据。正常 VoxelMap.update 增帧，即使无新 voxel也推进；外部仅 dirs 改动、不动 counters/n_frames可能漏检，不能视为内容哈希。[env_map.py:215–253](<../../../agent_harness/world/env_map.py#L215-L253>)。

### 内容与完整性

World schema `m3-2.2.world.1` 三层 target/environment/robot_sensor：target 是 bounds/dims/res/counts、limited patches/frontiers/regions、pointcloud_ref/accumulated_points；environment 是 occupied/free/unknown 与几何 obstacle band（0.05–0.70 m），unknown 独立，support_objects_identified=false（不声称恢复支架语义）；robot 是位姿矩阵/关节/内参、实际未测速度与协方差以 None + unavailable 表示。[types.py:29–38](<../../../agent_harness/world/types.py#L29-L38>)、[types.py:134–265](<../../../agent_harness/world/types.py#L134-L265>)、[types.py:269–330](<../../../agent_harness/world/types.py#L269-L330>)；[env_map.py:267–347](<../../../agent_harness/world/env_map.py#L267-L347>)。

Snapshot schema `m3-2.2.snapshot.1`；九段 metadata/task_state/robot_state/sensor_state/target_map/environment_map/reconstruction_evidence/candidate_views/agent_history，另 attachments/notes。默认上限 patches24/frontiers24/candidates48/history8；带 evidence_index 与版本戳，attachments 只保存相对路径+版本+尺寸/位姿。`from_dict` 只是重建摘要对象，不是恢复地图。[snapshot.py:103](<../../../agent_harness/world/snapshot.py#L103>)、[snapshot.py:410–541](<../../../agent_harness/world/snapshot.py#L410-L541>)、[snapshot.py:559–584](<../../../agent_harness/world/snapshot.py#L559-L584>)、[snapshot.py:690–725](<../../../agent_harness/world/snapshot.py#L690-L725>)。

EnvironmentAdapter 完整环境 NPZ 与其 JSON 摘要不同：`state uint8(n) / dirs uint32(n) / done uint8(n) / lo_m float64(3) / dims int64(3) / res_m float64 scalar / env_version int64 scalar / fingerprint string`。restore 新建 TargetEnvMap，恢复 env 数组与版本，target 为空；MapSpec 用 `res,pad=0` 重建，原始其它 spec 与 n_frames未归档，因此不是原进程原样续跑。[env_map.py:370–490](<../../../agent_harness/world/env_map.py#L370-L490>)。

## 6. Memory / Session / map_store：三种落盘协议

### PersistentMemory L1/L2/L3

- L1 `<root>/episodes/<episode>/observations/<obs>/arrays.npz + meta.json`：rgb 保留原 dtype（float64降float32），depth float32 `(H,W)` 米，target_mask bool `(H,W)`，无mask时 `(0,0)`；NPZ压缩原子替换。[memory.py:242–308](<../../../agent_harness/memory.py#L242-L308>)。
- L2 `<root>/maps/map_vNNNNNN/`：调用 belief.export_snapshot，另 summary.json 装 grid/counters/summary/snapshot_path/export_error。**路径只按版本，不按 episode 分目录**；同版本 summary 已存在则复用。summary 不能代替配套 snapshot arrays；export_error必须检查。[memory.py:329–368](<../../../agent_harness/memory.py#L329-L368>)。
- L3 `<root>/episodes/<episode>/agent_state.json` 最新 checkpoint + `agent_state_log.jsonl`，root manifest.json 索引。AgentStateManager 存 map引用、step/motion/valid-invalid计数、当前相机/机器人位姿、最后动作/执行结果、unresolved_regions、termination；不含完整地图。[memory.py:370–393](<../../../agent_harness/memory.py#L370-L393>)、[state.py:125–181](<../../../agent_harness/state.py#L125-L181>)、[state.py:240–295](<../../../agent_harness/state.py#L240-L295>)。

旧 L3 状态映射值得单独标识：STOP_BUDGET→STOP_BUDGET、STOP_LOW_GAIN/STOP_NO_FEASIBLE_VIEW→STOP_NO_PROGRESS、STOP_EXECUTION_FAILURE→STOP_SENSOR_FAILURE、STOP_POLICY→STOP_COMPLETE。这是 legacy memory 映射，不能当当前 StopGuard 的物理完成证明。[state.py:68–74](<../../../agent_harness/state.py#L68-L74>)。

### ScanSession

schema `m3-2.2.session.1`；根 `<root>/scan_session/<run>/<episode>/` 下 world_states、snapshots、decisions、execution_results、candidates、environment_map、evidence、metrics；manifest.json/.bak/.jsonl 管链路。world=`world_sNNNN.json`，snapshot 以 snapshot_id命名，decision强制 based_on snapshot 并保留不一致声明，execution关联decision，env经adapter导出 NPZ。链路可检查不等于完整恢复 simulator。[session.py:71–106](<../../../agent_harness/world/session.py#L71-L106>)、[session.py:210–227](<../../../agent_harness/world/session.py#L210-L227>)、[session.py:255–405](<../../../agent_harness/world/session.py#L255-L405>)。

### EpisodeMapStore 与逐步 recorder 不同

schema `m4-2.2a.map-store.1`；`maps/<episode_tag>/{target,environment}/<kind>_vNNNNNN.npz` + index.json。target canonical fields: state u1 / dirs little-endian u4 / done u1；environment仅 `occupancy u1`（支持三态0/1/2或bool入参），不是 EnvironmentAdapter完整 state/dirs/done。环境geometry仅dims/res，无lo；要恢复世界位置仍需外部已知原点，不能假称两套 NPZ 可互换。[map_store.py:61–99](<../../../agent_harness/recording/map_store.py#L61-L99>)、[map_store.py:418–459](<../../../agent_harness/recording/map_store.py#L418-L459>)。

首次/force/版本模5为0/链过深/parent不在tip/网格变动用 full checkpoint；否则**每字段分别**保存 `<name>_idx int64(K)` 与 `<name>_val canonical dtype(K)`，只存新值。n_changed是各字段changed voxel的并集。每份带grid、kind、version int64 scalar、checkpoint bool scalar、parent_version int64 scalar（无parent=-1）。[map_store.py:641–710](<../../../agent_harness/recording/map_store.py#L641-L710>)。

读取最近 checkpoint + 后续delta，核对 parent/grid/长度和最终 content_hash；content_hash是完整重放后 canonical voxel bytes sha256，不是压缩NPZ文件hash，也不覆盖geometry。[map_store.py:88–99](<../../../agent_harness/recording/map_store.py#L88-L99>)、[map_store.py:743–849](<../../../agent_harness/recording/map_store.py#L743-L849>)。

逐步 recorder `steps/step_NNNN/reconstruction/{map_before,map_after,delta}.npz` 的 delta 则是 changed_index并集 + 各字段 before/after；可直接对照帧前后，不等于 map_store 每字段新值delta。[step_recorder.py:249–267](<../../../agent_harness/recording/step_recorder.py#L249-L267>)、[step_recorder.py:768–784](<../../../agent_harness/recording/step_recorder.py#L768-L784>)。

## 7. 当前 quality / multires 接入：以源码为准，不能照抄旧说明

1. 配置 [m3_agent.yaml:204–219](<../../../configs/m3_agent.yaml#L204-L219>) 的 observation_quality / multiresolution 仍默认 false；plugin关闭返回None。[plugins.py:252–292](<../../../agent_harness/plugins.py#L252-L292>)。
2. 当前质量计算可在融合前地图上 sensor/geometric/cross-view assess；ReliabilityMemory另行更新，不改融合核心。[harness.py:415–475](<../../../agent_harness/harness.py#L415-L475>)。
3. **当前 v2 已向 snapshot传quality/reliability/multires**：[scan_loop_v2.py:917–934](<../../../agent_harness/scan_loop_v2.py#L917-L934>)。Snapshot写 observation_quality/reliability_memory 与 target_map.multires；quality patch_stats最多24，reliability patches最多32。[snapshot.py:670–671](<../../../agent_harness/world/snapshot.py#L670-L671>)、[snapshot.py:717–722](<../../../agent_harness/world/snapshot.py#L717-L722>)、[snapshot.py:1427–1458](<../../../agent_harness/world/snapshot.py#L1427-L1458>)。这已比 CLAUDE 的历史“未传给policy”说明新；存在摘要通路 ≠ 已证明policy实际利用或在线性能增益。
4. 在线 C1 mirror 仍是被动并列表示，target有效帧转世界点，coarse 0.08 / fine 0.02，adaptive=False；不替换 target/env，C2分配未接在线。[online.py:1–10](<../../../agent_harness/multires/online.py#L1-L10>)、[online.py:27–78](<../../../agent_harness/multires/online.py#L27-L78>)、[scan_loop_v2.py:680–731](<../../../agent_harness/scan_loop_v2.py#L680-L731>)。
5. multires每层运行时 dense `state uint8(n)` + `count uint16(n)`；NPZ只导出非UNKNOWN cells的 keys int64(K)、ijk `(K,3)`、state uint8(K)、counts uint16(K)，另config_json/versions_json/seen_versions/allocations/cell_patch映射。小摘要最多24 regions，带multires_map_version/stale；是版本级一致性，非几何一致证明。[map.py:91–100](<../../../agent_harness/multires/map.py#L91-L100>)、[map.py:822–879](<../../../agent_harness/multires/map.py#L822-L879>)、[multires_adapter.py:34–123](<../../../agent_harness/world/multires_adapter.py#L34-L123>)。

multires NPZ schema为 `m4-2.2c.multires.1`；snapshot摘要 schema另为 `m4-2.3a.multires-view.1`，不能混用。[contracts.py:26](<../../../agent_harness/multires/contracts.py#L26>)、[multires_adapter.py:14](<../../../agent_harness/world/multires_adapter.py#L14>)。其集成对每个 map_version 去重，分别向 coarse/fine 网格写 SURFACE，count按落入点数累积并在65535饱和；`versions.map`是传入版本，coarse/fine版本是各层集成计数。C1调用只传表面点、不调用 `mark_free` 射线carving，不能把mirror的unknown/free统计当主VoxelMap同义统计。[map.py:275–360](<../../../agent_harness/multires/map.py#L275-L360>)、[online.py:56–78](<../../../agent_harness/multires/online.py#L56-L78>)。

## 8. 真实小样本（来源固定，输出裁剪）

共同短episode：`runs/m4_2_2a/sessions/scan_session/run_m4_2_2a_isaac3b_20261119_011549/m4_2_2a_isaac3b_20261119_011549/`。只读其指定文件，外加一个已知 surface NPZ；不是重新运行结果。完整逐字段 metadata/first3 见配套 JSON real_samples。

### A. 完整 target checkpoint 与 step map

真实 [map_before.npz](<../../../runs/m4_2_2a/sessions/scan_session/run_m4_2_2a_isaac3b_20261119_011549/m4_2_2a_isaac3b_20261119_011549/steps/step_0000/reconstruction/map_before.npz>)：19,787 bytes；dims int32(3)=[200,150,90]，lo_m float64(3)=[-2,-1.5,-0.4]，res_m float64(1)=[0.02]；state uint8 / dirs uint32 / done uint8均 `(2700000,)`，前三元素均0。state counts UNKNOWN=2,697,487 / FREE=1,753 / SURFACE=760。

真实 [target_v000002.npz](<../../../runs/m4_2_2a/sessions/scan_session/run_m4_2_2a_isaac3b_20261119_011549/m4_2_2a_isaac3b_20261119_011549/maps/m4_2_2a_isaac3b_20261119_011549_64a4591b/target/target_v000002.npz>)：22,813 bytes；state/dirs/done同dtype/shape；lo float64(3)、dims int32(3)、res float32 scalar=0.019999999552965164；kind string scalar="target" / version int64 scalar=2 / checkpoint bool scalar=true / parent_version int64 scalar=-1。state counts UNKNOWN=2,696,098 / FREE=2,596 / SURFACE=1,306。前三个SURFACE row（裁剪）为 `{flat:776299|776300|776301,state:2,dirs:2097152,done:0}`。

独立按 canonical bytes 重算 v2 SHA256，得到 `99cf8606a785a0e112e90e2c45f0e3878b05f86760c2eae57046613963e5b932`，与真实 [index.json:9–32](<../../../runs/m4_2_2a/sessions/scan_session/run_m4_2_2a_isaac3b_20261119_011549/m4_2_2a_isaac3b_20261119_011549/maps/m4_2_2a_isaac3b_20261119_011549_64a4591b/index.json#L9-L32>) 一致。

### B. 两种 delta 的真实区别

[step delta.npz](<../../../runs/m4_2_2a/sessions/scan_session/run_m4_2_2a_isaac3b_20261119_011549/m4_2_2a_isaac3b_20261119_011549/steps/step_0000/reconstruction/delta.npz>)：5,173 bytes，changed_index int64(1463)，前三 [1073118,1086618,1140616]；对应state_before/after均 [2,2,2]，dirs_before [262144,262144,262144] → dirs_after [2359296,2359296,2359296]，done_before [0,0,0] → after [1,1,1]。**所以只看state diff会漏掉方向/完成度变化**。档案内map_version_before int64(1)=[-1]、after=[2]；-1 是此文件缺版本元数据的哨兵，不是“负地图版本”或恢复起点。

[store v3 delta.npz](<../../../runs/m4_2_2a/sessions/scan_session/run_m4_2_2a_isaac3b_20261119_011549/m4_2_2a_isaac3b_20261119_011549/maps/m4_2_2a_isaac3b_20261119_011549_64a4591b/target/target_v000003.npz>)：9,445 bytes；state_idx/val `(2020,)`，dirs_idx/val `(1090,)`，done_idx/val `(279,)`，parent_version=2，checkpoint=false；index的n_changed=2299，不能把2020+1090+279当变化体素数。

### C. surface NPZ 不是原始累积点云

真实 [C3_off36_surface.npz](<../../../runs/m4_2_1/C3_off36_surface.npz>)：12,226 bytes；points float64 `(4699,3)` / map_version int64 `(1,)`=[37]。前三行（原值裁剪）:

```json
[[-0.8699999999999999,0.030000000000000027,0.57],[-0.8499999999999999,0.010000000000000009,0.57],[-0.8499999999999999,0.010000000000000009,0.59]]
```

### D. 真实 map / world / agent-state JSON（均显式裁剪）

真实 [map index](<../../../runs/m4_2_2a/sessions/scan_session/run_m4_2_2a_isaac3b_20261119_011549/m4_2_2a_isaac3b_20261119_011549/maps/m4_2_2a_isaac3b_20261119_011549_64a4591b/index.json#L1-L89>) 的字段投影，records只保留第一条的一部分，**不是完整可恢复包**：

```json
{"schema_version":"m4-2.2a.map-store.1","coordinate_frame":"world","checkpoint_every":5,"records":[{"kind":"target","version":2,"parent_version":null,"checkpoint":true,"n_voxels":2700000,"content_hash":"99cf8606a785a0e112e90e2c45f0e3878b05f86760c2eae57046613963e5b932"}]}
```

真实 [world_s0000.json](<../../../runs/m4_2_2a/sessions/scan_session/run_m4_2_2a_isaac3b_20261119_011549/m4_2_2a_isaac3b_20261119_011549/world_states/world_s0000.json#L331-L351>) + [versions](<../../../runs/m4_2_2a/sessions/scan_session/run_m4_2_2a_isaac3b_20261119_011549/m4_2_2a_isaac3b_20261119_011549/world_states/world_s0000.json#L1218-L1223>) 字段投影，省略robot_sensor/patches/regions等：

```json
{"schema_version":"m3-2.2.world.1","decision_step":0,"versions":{"map_version":1,"env_version":0,"state_version":1,"evidence_version":1},"target":{"accumulated_points":14907,"surface_voxels":760,"done_voxels":0,"free_voxels":1753,"pointcloud_ref":null,"patches_truncated":true},"environment":{"res_m":0.02,"dims":[200,150,90],"occupancy_ref":null,"occupancy_summary":{"free_voxels":9602,"occupied_voxels":5422,"unknown_voxels":2684976,"unknown_fraction":0.9944355555555555}}}
```

同一真实状态中14907累积点 vs760表面体素；env_version0却occupied5422，不是空图；pointcloud_ref/occupancy_ref=null，不能凭JSON恢复两图。

真实 [agent_state.json](<../../../agent_memory/episodes/m4_2_2a_isaac3b_20261119_011549/agent_state.json#L121-L125>) + [计数](<../../../agent_memory/episodes/m4_2_2a_isaac3b_20261119_011549/agent_state.json#L376-L380>) 字段投影，省略4x4位姿/last_execution_result/termination详情：

```json
{"schema_version":"m3-1.0","episode_id":"m4_2_2a_isaac3b_20261119_011549","episode_status":"STOP_BUDGET","completion_status":"STOP_BUDGET","decision_step":3,"map_version":4,"motion_step":3,"observation_count":4,"valid_observation_count":4,"invalid_observation_count":0}
```

3决策步、4有效观察含初始帧；预算耗尽不是完成。此例是旧session真实产物，不声称包含之后新增的quality/multires字段。

## 9. 阅读 / 恢复时必须保留的边界

- `_points`、`surface_points`、显示偏移点、RGB与高度热力颜色不能互称；surface导出不能还原UNKNOWN/FREE/dirs/done。
- World/Snapshot/summary JSON是agent可读摘要；恢复地图要拿对应NPZ+grid/spec+history/index，恢复动力学还不在这些API职责内。
- 四版本、不同目录中的前/后时刻、map_store delta与step delta都必须逐项核对；不要把-1哨兵或float32 res表示误差解释成负版本/实际分辨率变化。
- 当前quality/multires摘要已接snapshot；默认开关仍false；mirror仍不替换核心地图。旧CLAUDE描述与当前代码存在代际差异，应按代码和样本日期分别标注。
