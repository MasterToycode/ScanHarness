# Coarse-to-Fine 自主三维扫描：实现报告

版本：m5.coarse_to_fine.1
日期：2026-11-23
范围：`agent_harness/` 的四个接口（Map / Region / Candidate / VLM）+ `scan_loop_v2.py` 集成 + `scripts/run_m4_2_live_scan.py` 入口。仅新增独立模块和必要接线，未改冻结的 M3/M4 契约、未改 M2-B4 运动栈、未重写 Session/Manifest/Ledger。

## 1. 实际数据流

```text
Initial RGB-D (bootstrap)
  -> COARSE GLOBAL SCAN (6 个固定候选族，非固定路线；真实 IK/A*/底盘)
  -> VoxelMap (0.02 m, UNKNOWN/FREE/SURFACE + done 方向计数)
  -> RegionTable (48 个既有 fuselage region，按 SURFACE/done 点构建)
  -> ObjectFrame (PCA 主轴 + 世界系回退)
  -> CoarseModel (bounds/主轴/观测 region/未观测 region/ready)
  -> REAL VLM (5 张图 + region_index + coarse_model + candidate summary)
  -> ScanDecisionV2 (SELECT_VIEW / REVISIT_REGION / EXPAND / STOP_*)
  -> DecisionValidator (candidate/region/feasible/snapshot 校验)
  -> DecisionExecutor -> ArmWindowMonitor -> Isaac 运动 -> RGB-D
  -> VoxelMap fusion -> Evidence -> RegionTable 更新 -> 下一轮
  -> 双 Completion Gate (calibrated 9 指标 + coarse-to-fine 三闸门)
```

三层规划严格分离：VLM 只输出 `target_region_ids` / 动作 / 理由，不输出关节角、底盘位姿、轨迹；局部 NBV 在目标 Region 内按 `predicted_surface_gain` 选候选；Feasibility/IK/A*/safety 全部复用既有实现。

## 2. 四个接口的实现

### 2.1 Map（粗/细共享空间记忆）

- 复用现有 `VoxelMap`（0.02 m，三态 UNKNOWN/FREE/SURFACE + 每体素 `done` 方向计数），没有另建第二套点云或第二套版本系统。
- 粗扫和细扫写同一张地图、同一世界系；`map_version` 继续单调递增，Completion/Region/GT 关联都按它对齐。
- Region 表从 `surface_points()`（state==2）和 `_done_points()`（state==2 且 done!=0）构建，`fine_surface_count` / `fine_support_ratio` 用 done 点作为“已有细扫支持”的代理。
- **实现限制（如实记录）**：没有启用独立的 0.08 m coarse 层；粗扫就是同一 0.02 m 地图的前 6 步观测。`fine_support_ratio` 是“done 点落入该 region 的比例”，不是多分辨率层间的真正关联。任务书 B 的“统一 coarse/fine 三态地图”在本实现中是**近似**，不是完整 multires 改造。

### 2.2 Region（全局探索目标）

`agent_harness/coarse_to_fine_regions.py`：

- `ObjectFrame`：PCA 主轴（`min_points=50`、`min_pca_ratio=1.15`），几何不足回退世界系并置 `source="world"`、`confidence` 降低；不使用 GT/STL。
- `RegionRow`（19 字段）：`region_id, bounds_lo/hi, center, role, observed_surface_count, observed_surface_fraction, fine_surface_count, fine_support_ratio, status, expected_presence, expected_confidence, evidence_source, visible_from, rejected_candidate_count, feasible_candidate_count, revisit_count, last_visited_map_version, blocked_reason`。
- 48 个 region 复用现有 `agent_harness/regions.py` 的 6 X-bands × 8 azimuth 划分（id 如 `fus_x3_zp`），不重新划网格。
- 状态：`UNOBSERVED / COARSE_OBSERVED / NEEDS_FINE_SCAN / WELL_RECONSTRUCTED / BLOCKED / UNCERTAIN`；判定同时看 observed 面、done 支持、frontier/failed candidates，不按“有无 SURFACE”一票判定。
- 结构假设：TOP/LEFT/RIGHT/NOSE/TAIL/BELLY 为带 `expected_presence` 和 `confidence` 的先验；BELLY 只是假设，不能生成 SURFACE 体素。
- `region_probe_specs(...)` 为未观测/未解析 region 生成观察种子（bounds 中心 + 扇区外法向，腹部优先），供候选生成器使用。
- `coarse_ready(...)`：≥6 captures、≥4 azimuth sectors、且“TOP 已观测而 BELLY 未观测”不成立；这是阶段转换条件，不是完成条件。`min_sectors` 从 5 调到 4 是因为本工作单元实际只有 4 个可达方位扇区，5 不可达会让 structure gate 永久 FAIL。

### 2.3 Candidate（Region → 可执行视角）

- `agent_harness/candidates.py`：新增 `SOURCE_REGION_PROBE="region_probe"`（priority 0.7）。`generate(..., region_probes=...)` 把 region probe 转成 target 并置于 targets 最前；不需要该 region 已有 SURFACE，也不要求已有 patch。候选保留 `candidate_id / geometry_hash / pool_version / feasible / predicted_gain / target_region_ids / region version` 等身份字段。
- `GeneratedCandidate` 新增 `target_region_ids`，`as_proposal` 透传到 `CandidateProposal`；`viewpoint_manager.generate`、`scan_context_bridge` 同步。
- **Region 优先的局部 NBV**：`DecisionExecutor._resolve_candidate` 的 `VERIFY_REGION` 分支先按 `target_region_ids` 交集筛 feasible，命中取 `max(predicted_surface_gain)`；无 region 命中才回退旧的 patch 逻辑。
- **短移动约束**：真实 pilot 暴露长路径（4.08 m / 60 waypoints）底盘不可靠，`max_base_move_m=1.2` 进入 coarse 选择；fine 阶段 VLM 候选菜单只保留距当前基座 ≤1.2 m 的候选（`_fine_snapshot.near_base_filter`），局部 NBV 回退也优先 ≤1.5 m 候选。这是运行可靠性约束，不改变 VLM 的 Region 选择权。
- 同一 Region 无可行候选：validator 返回 `no_feasible_candidate_for_revisit` / `feasibility_not_checked`，循环记录 denial，交给局部 NBV 或下一次 VLM 重选，不再以合同错误终止 episode。

### 2.4 VLM（真实全局规划器）

- Provider：DeepSeek `deepseek-flash`（`https://api.deepseek.com`），key 从 `DEEPSEEK_API_KEY` 或 `~/.dsh/.credentials.yaml` 读取；`key_source` 落审计，密钥不落盘。
- 输入（每轮最新快照）：5 张图（RGB / 点云多视角 / completeness 热图 / candidate 分布 / frontier 分布）+ `region_index`（18 字段精简表）+ `coarse_model`（ObjectFrame/bounds/ready/captures/sectors/counts）+ 候选摘要 + 最近历史 + map/snapshot 版本。GT 不在任何输入里。
- 输出 `ScanDecisionV2` 五动作；prompt v4 的扩展动作映射：
  - `SELECT_REGION` / `RESELECT_REGION` → `REVISIT_REGION`
  - `COMPLETE` → `STOP_COMPLETE`
  - `BLOCKED` → `STOP_BLOCKED`
  - `UNCERTAIN` → assessment `reconstruction_state="UNCERTAIN"`（不新增冻结枚举）
- 每轮重新调用，不允许只在开始时调用一次；API 失败即终止并记录，不 mock 兜底。
- 真实观测：live3 共 12 次调用，prompt 29–31k tokens，completion 1.1–1.4k，latency 6–8 s，thinking off，0 tools。

## 3. Loop 集成

`agent_harness/scan_loop_v2.py`：

- 每步组装快照时附加 `region_index`（region binding 时）与 `coarse_model`；`_region_probes` 从 region 表生成 probe 传给 viewpoint manager。
- `CoarseToFinePolicy`（`agent_harness/coarse_to_fine_policy.py`）包住真实 VLM：
  - COARSE：不调用 API，按 region novelty + total gain + 短基座距离选 `SELECT_VIEW`；
  - 达到 `min_coarse_captures=6` 且 region/band 证据足够，或 `max_coarse_steps=8`，切 FINE 并调用真实 VLM；
  - FINE：过滤候选菜单到短移动范围，注入 `metadata.scan_stage="FINE"`。
- 终止：calibrated CompletionGate（9 指标，标定值）与 coarse-to-fine 三闸门（local/structure/saturation）同时 enforce；`COMPLETE` 必须两者都允许；`STOP_BUDGET` 只由墙钟/步数看门狗触发，永不等于完成；`STOP_BLOCKED` 必须 `blocked_justified`。
- 拒绝恢复：重复 EXPAND、REVISIT 死目标、EXPAND 后合同无效，都有局部 NBV 回退（`nbv_after_expand` / `nbv_after_denial` / `nbv_after_expand_denial`），不把策略失误当完成或直接终止。

## 4. 修改文件清单

新增：

- `agent_harness/coarse_to_fine_regions.py`（921 行）
- `agent_harness/coarse_to_fine_completion.py`（853 行）
- `agent_harness/coarse_to_fine_policy.py`
- `agent_harness/prompts/global_reconstruction_v4.md`
- `tests/test_coarse_to_fine_regions.py`（42 tests）
- `tests/test_coarse_to_fine_completion.py`（34 tests）
- `tests/test_coarse_to_fine_policy.py`（6 tests）
- `scripts/evaluate_coarse_to_fine.py`
- `scripts/render_coarse_to_fine_report.py`

修改：

- `agent_harness/scan_loop_v2.py`：Region 表/coarse model 注入、region probe、三闸门接入、拒绝恢复、无步数上限、短移动回退。
- `agent_harness/candidates.py`：region probe 目标、`target_region_ids`。
- `agent_harness/viewpoint_manager.py`：透传 region probes、合并 region ids。
- `agent_harness/scan_context_bridge.py`：复制 `target_region_ids`。
- `agent_harness/global_planner/contracts.py` / `policy.py`：prompt v4。
- `agent_harness/vlm_live.py`：`region_index`、`scan_stage`、`coarse_model` 进 prompt。
- `agent_harness/world/attachments.py`：点云 4 面板（XY/XZ/YZ/isometric）与空点分支修复。
- `scripts/run_m4_2_live_scan.py`：`--policy coarse_to_fine`、region binding 自动开启、coarse completion 模式、短移动/漂移参数。

## 5. 测试

- `tests.test_coarse_to_fine_regions`：42 OK
- `tests.test_coarse_to_fine_completion`：34 OK
- `tests.test_coarse_to_fine_policy`：6 OK
- `tests.test_m4_3_2_b01_loop`：12 OK（含 gate wiring 与 repeated-EXPAND fallback）
- 全量测试：`Ran 1478 tests in 109.209s / OK`（`_scratch/m5c_unittest.log`）。上一轮 1477 的差异来自新增 policy/loop 用例与测试计数校正。
- 点云附件修复冒烟：`m5_c2f_cloudsmoke_20261123_015943`（7 步、1 次真实 API、STOP_BUDGET）；`vlm/step_006/attempt_00/pointcloud_views.png` 的 XY/XZ/YZ/isometric 四面板均有地图 SURFACE 点，确认修复生效。

## 6. 已知限制

1. 粗/细地图**不是**真正的 multires 双层，只是同一 0.02 m 地图的前 6 步 + Region 支持率代理。任务书 B 的要求只部分满足。
2. 粗扫候选仍来自既有 `legacy_local_pool` 的 6 个族，不是几何最优的全局覆盖；本工作单元的 4 个可达方位扇区限制了方位多样性。
3. 底盘长路径（>2 m）不可靠：live1 在 4.08 m 路径上两次 timeout，live3 在 18 步后一次 2.22 m 误差导致 `robot_state_degraded`。当前用 ≤1.2 m 菜单 + ≤1.5 m 回退规避，但这会牺牲远处 Region 的覆盖机会。
4. 真实 VLM 的 target 选择仍会命中 `feasible_candidate_count==0` 的 Region（live3 两次），靠 validator 拒绝 + 局部 NBV 恢复；下一次 prompt 已加入“可行数为 0 的 Region 不要选”的明确约束。
4b. 正式 Pilot（live2–live4）的 `pointcloud_views` 附件实际为空：`_attachment_arrays` 只在 `snapshot_builder.attachments_enabled` 时取地图 SURFACE 点，而 live 策略用独立 renderer，导致 VLM 收到 `no_points`。已改为“策略自带 renderer 时也取 `target_map.surface_points()`”，并在 `m5_c2f_cloudsmoke_20261123_015943` 的 1 次真实 API 调用中验证 4 面板均有点（XY/XZ/YZ/isometric，路径 `vlm/step_006/attempt_00/pointcloud_views.png`）。正式 Pilot 未重跑，报告按 PARTIAL 记录该输入缺口。
5. 没有训练新模型，没有引入新依赖；GT 只在 `scripts/evaluate_coarse_to_fine.py --gt` 与 `render_coarse_to_fine_report.py --gt` 里读。
6. 最终 COMPLETE 需要 calibrated gate 与三闸门同时通过；live3 结束时 completeness 0.668 < 0.69、growth 91 > 40，未达完成，终止码是 `STOP_UNCERTAIN: safety_gate:robot_state_degraded`，不是 agent 自主宣布完成。
7. 现有在线指标无法区分 live3（GT .9546）与 live4（GT .8948）：live4 的 completeness/well/direction 更高，但 x∈[0.4,0.8] 远端 recall 只有 0.868（live3 0.996），因为 near-base 菜单删掉了远端候选。实验报告 §7.1 给了逐项与分带对照；下一轮需要“结构分带/远端覆盖”类代理，而不是继续调 completeness 阈值。
