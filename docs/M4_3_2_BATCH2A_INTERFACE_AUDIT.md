# M4-3.2 Batch 2A · 世界模型一致性 · 只读接口审计（第一轮）

- 状态：`READ_ONLY_AUDIT_ROUND1`（未冻结、未改生产代码、未跑 Isaac、未调 API）
- 日期：2026-11-21
- 依据：用户 Batch 2A 主指令（会话消息 m02018）「第一轮先只读审计并提交报告，等人工确认后再改生产代码」
- 冻结基线：47 个 FROZEN 文件 + MANIFEST `49a369dc…7853c8` + Attestation + 74 归档，本轮只读
- 输入：5 份分层审计笔记（A 地图 / B 证据 / C 候选 / D Agent / E 持久化），逐条已带 `file:line`，原文见 `docs/M4_3_2_audit/B2A_*.md`
- 本文档只做汇总与判断，不重复笔记里的全部细节

---

## §0 一页结论

**Batch 2A 要解决的问题真实存在，且比"缺几个字段"更深：七个版本里 4 个有生产值但语义都不是"内容"，3 个完全没有实现；stale 保护在当前架构里不是"弱"，而是"不存在"。**

| 结论 | 证据 |
|---|---|
| 七版本运行时只有 4 个 | 快照 metadata = map / env / state / evidence（`world/snapshot.py:630-635`），`map_content_version` / `env_content_version` / `candidate_pool_version` 全仓 0 命中 |
| 现有 4 个都不是内容版本 | `map_version`=接受帧计数（`belief.py:426-427`），内容不变也涨；`env_version`=四计数器签名（`env_map.py:224-253`），`n_frames` 无条件 +1；`state_version`=调用计数（`world_state.py:119`）；`evidence_version`=`map_version` 别名（4 处 `getattr` 回落） |
| 两个方向的版本失真都已实测 | 方向一：同内容重放 → `map_version` 1→2（`tests/test_m4_3_2_b01_versions.py:203-228`）；方向二：质量闸关闭时融合已写地图、belief 拒绝 → 内容变、`map_version` 不动（`:299-321`，`isaac_sim.py:657` vs `:668`） |
| 候选池没有身份 | `CandidatePool` / `ViewCandidateSet` 均无版本字段；`candidate_id` 不含 episode/池版本/方位角总数（`candidates.py:1069-1072`）；实测 305 个 id 中 262 个跨步重复、125 个重绑到不同 patch |
| Snapshot 身份会撞 | `snap_{step:03d}_map{map:04d}` 只含 step+map（`snapshot.py:634`）；EXPAND 成功后同 step 重建 → 同 id；`ScanSession` 同 id 原地覆盖（`session.py:39-42,270-281`） |
| stale 保护不存在 | Validator 只比快照内 map+evidence（`decisions.py:500-521`）；Executor 的 `based_on_map_version` 与 context 同源自证（`executor.py:197-203` + `scan_context_bridge.py:186,452`）；`rebuild_snapshot` 回退在 loop 里 0 引用 |
| 持久化无法还原决策依据 | 每步 `versions` 只到 4/7 且**混时相**（step.json `map=after`、`evidence=before`，实测 3 vs 2）；env 内容从未落盘；三套 observation id 无法 join；干净终止步永不写 `step.json` |
| **不需要改 m2b** | 内容差分可在 `adapters.update()` 单点完成；证据版本可由 builder 已有逐 patch 签名派生；候选/快照/账本全在 `agent_harness`。需改 m2b 的只有 Batch 5 的"闸关不写地图" |

**缺陷计数（按笔记自报，不合并去重）**：P0 = 14（A2 / B3 / C2 / D3 / E4），P1 = 25（A5 / B4 / C4 / D3 / E9），P2 = 19（A3 / B3 / C5 / D3 / E5）。

**结论一句话**：Batch 2A 不是加字段，而是给"内容"建立第一等身份——内容版本、池版本、快照身份、stale 判定、可重放记录，五件事必须一起做，否则任一单独做都会被其他四个的旧语义污染。

---

## §1 审计范围与方法

| 层 | 负责人 | 笔记 | 主要对象 |
|---|---|---|---|
| A 地图 | b2a-map | `B2A_A_map.md`（119 行） | `m2b/mapping/*`、`belief.py`、`adapters.py`、`env_map.py`、`map_store.py`、multires |
| B 证据/质量 | b2a-evidence | `B2A_B_evidence.md`（105 行） | `evidence/*`、`quality/*`、证据入快照路径 |
| C 候选/EXPAND | b2a-candidates | `B2A_C_candidates.md`（129 行） | `candidates.py`、`viewpoint_manager.py`、`scan_loop_v2.py` 生成段 |
| D Agent/Snapshot | b2a-agent | `B2A_D_agent.md`（112 行） | `snapshot.py`、`decisions.py`、`vlm_live.py`、`scan_loop_v2.py` 决策段 |
| E 持久化/重放 | b2a-persist | `B2A_E_persistence.md`（114 行） | `recording/*`、`world/session.py`、`memory.py` |

方法：逐行只读源码 + 真实产物核对（如 `runs/m4_2/m431_*`、`runs/m4_2_3/sessions/*`、`agent_memory/episodes/*`）+ 冻结契约交叉核对。5 个 subagent 本轮只允许写各自笔记，未跑单测、未跑 Isaac、未调 API。

工程安全（本轮已核）：
- 基线 `docs/M4_3_2_audit/B2A_frozen_hashes_before.txt` 共 121 项（47 + 34 + 40），复核 **121/121 未变**（`B2A_round1_hash_check.log`，0 mismatched / 0 missing）。
- 冻结区 62 个 `.py`：changed 0 / missing 0 / added 0（`_scratch/verify_frozen_hashes.py`）。
- `agent_harness/`、`m2b/`、`rgbd_recon/`、`scripts/`、`tests/` 下在基线时间之后**无任何 `.py/.yaml/.json` 写入**（mtime 检查）。

---

## §2 真实调用链（决策 → 融合 → 记录）

```text
每步（scan_loop_v2.py:834-1662）
  [1] map_before = harness.map_version                    :864      # 接受帧计数
  [2] evidence = build_decision_evidence(obs)             :865      # 融合后的地图，history[:-1]
  [3] pool = viewpoint_manager.generate(map_version=map_before) :880-894
  [4] world_state = world_model.update_from_observation() :908      # env.refresh() 带副作用
  [5] snapshot = snapshot_builder.build(world, evidence, pool) :929 # 4 版本 + 候选(48/72) + 证据摘要
  [6] StopGuard → policy.decide → Validator               :971-1416
        └ EXPAND：_expand → 同 step 重建 snapshot        :1191-1258   # 同 snapshot_id
  [7] executor.execute(...)                               :1421     # 同源自证 stale 检查
  [8] session 七件套落盘                                   :1464-1536
  [9] simulator.update(obs, raw)                          :1547
        └ InstrumentedSimulator.update()
             ├ _inner.update() → isaac_sim._fuse_pending()  # 地图在此写入 adapters.py:90
             └ harness.on_observation()
                  ├ evidence = _compute_evidence(map_version=旧值)  # 内容已含本帧 harness.py:202
                  ├ sidecar write-once                    harness.py:590-600
                  └ belief.update → map_version+1         harness.py:210-218
  [10] _rec_finish → step.json + 地图 delta                :506-546
```

两个关键时点（后续所有设计都要绕开）：
1. **证据在融合之后、版本递增之前计算**：`evidence.map_version=v_k` 的 sidecar 内容已含第 `v_k+1` 帧。
2. **决策用的证据与记录用的证据不是同一份**：每步算两次全量证据（`scan_loop_v2.py:865` 与 `harness.py:202`），只有后者落 sidecar，两者版本号还不同。

---

## §3 七版本矩阵（现状）

| 版本（契约字段） | 生产者 | 语义 | 判定 | 缺口 |
|---|---|---|---|---|
| `map_version` | `belief.py:426-427` | 接受观测帧数 | IMPLEMENTED | 非内容；被拒帧融合后不涨 |
| `map_content_version` | — | 内容（逐体素差分） | **NOT_IMPLEMENTED** | 无生产者；`VoxelMap.update` 丢弃 changed indices（`voxel_map.py:252-260`） |
| `env_version` | `env_map.py:224-253` | 四计数器签名纪元 | IMPLEMENTED（语义冻结为 LEGACY_COUNT_SIGNATURE） | 非内容；`n_frames` 无条件 +1；`dirs` 不入签名 |
| `env_content_version` | — | env 内容 | **NOT_IMPLEMENTED** | env 内容也从未落盘（见 §5-E） |
| `state_version` | `world_state.py:119` | 快照调用数 | IMPLEMENTED | 被拒帧也 +1；契约枚举有 CALL_COUNT 但语义未被使用方接受 |
| `evidence_version` | `snapshot.py:760-794` | map_version 别名 | **PARTIAL（伪）** | 无独立产生器；4 处 `getattr` 回落；内容变化不触发 |
| `candidate_pool_version` | — | 池内容签名版本 | **NOT_IMPLEMENTED** | 池/视图层无版本字段；id 内容盲 |

补充：`freshness` 对象（status/method/age_steps/stale_reasons）在运行时**完全不存在**；快照 `schema_version="m3-2.2.snapshot.1"`，冻结 GA 契约是 `m4-3.2.ga.3`——两者之间没有任何映射层。

---

## §4 分层关键发现（P0 级，完整清单见笔记）

### A 地图/融合（2 P0）
- **A-P0-1 `map_version` 被当内容版本用**：内容不变也涨（重放同帧 1→2）；但 map_store 版本链、快照段缓存键、候选追溯全部继承它。
- **A-P0-2 内容变而版本不动**：质量闸默认关闭（`isaac_sim.py:222`），`observation_valid=False` 但 `depth_valid_pixels>0` 的帧仍融合（`:668`），belief 拒绝（`belief.py:344`）→ `target_env` 三数组已改、`map_version` 冻结。
- 可复用的"廉价闸门"：`isaac_sim.map_snapshot()["revision"]`（`isaac_sim.py:478`）每次真实融合 +1，已由 `adapters.py:101-110` 以 `sim_map_revision` 传出，读取不算修改。
- 融合只回 4 个计数（`voxel_map.py:252-260`），`changed/idx` 在内部算完即弃（`:274-296,324-331`）——在线内容版本只能自行差分。

### B 证据/质量（3 P0）
- **B-P0-1 `evidence_version` = `map_version` 别名**：4 处 `getattr(evidence,"map_version",…)` 回落（`world_state.py:143-147`、`target_layer.py:173-178`、`snapshot.py:760-794`、`harness.py:469`）。
- **B-P0-2 同一版本号对应两份内容（时相错位）**：融合（`adapters.py:90`）→ 证据（`harness.py:202`）→ `map_version+1`（`:210-218`）。且 completeness 读 post-fusion `state`、reliability 用 `obs_count>0` 排除本帧，两族对"本帧"边界相反（`completeness.py:263` vs `reliability.py:313-316,349-353`）。
- **B-P0-3 闸关双写**（同 A-P0-2，从证据层看）：同版本证据内容可变；sidecar write-once 只留第一份 → 落盘版本 ≠ 决策版本内容。
- 成本实测：0.092 s / 32 patch；每融合帧一次 float64 `obs_count` 副本 ≈21.6 MB；每步算两次证据。

### C 候选/EXPAND（2 P0）
- **C-P0-1 无 `candidate_pool_version`，`candidate_id` 不能唯一定位几何**：id = `gc_{source}_{anchor}_{slot:02d}_{standoff_cm}_{delta:+.2f}`，不含 episode/池版本/方位角总数；`#2/#3` 后缀由遍历顺序决定。
- **C-P0-2 EXPAND 合并"同 id 保留 base"**（`viewpoint_manager.py:310-317`）：新几何静默丢弃；`azimuths=16` 被 `max_seeds_per_target=12` 截断，实测 widened 种子 slot 全为 `{0}` → 方位扩容实际是 no-op。
- 真实会话 EXPAND 触发 0 次 → 撞名与丢几何是**代码路径成立但数据未引爆**，不得写成"已发生数据损坏"。

### D Agent/Snapshot（3 P0）
- **D-P0-1 无实时 stale 保护**：Executor 的 `based_on_map_version != context.map_version` 同源自证；Validator 只比 map+evidence，不查 env/state；RealVLM 强制覆写 based_on（`vlm_live.py:1748-1754`）→ `snapshot_mismatch` 结构上不可达。
- **D-P0-2 `snapshot_id` 同 step 重建撞名** + `ScanSession` 按 id 覆盖（`session.py:39-42,270-281`）。
- **D-P0-3 七版本缺 3 项且无 `freshness`**。
- 最小挂点：`scan_loop_v2.py:1418` 进 executor 前加纯函数 `_freshness(decision, snapshot_meta, live_versions)`；Validator 加可选 `live_versions=None`，默认不改既有单测。

### E 持久化/重放（4 P0）
- **E-P0-1 三套 ID 无法 join**：`obs_000002`（harness/候选池）vs `obs_<tag>_s0001_f000001`（EpisodeIdSpace）；快照内 0 个 `obs_*` 引用；`manifest.observation_id` 全 null。
- **E-P0-2 env 内容从未落盘**：`occupancy.file=null`、`environment_map/` 空、`counts.environment_npz=0`，但 `latest_env_version=2`。根因：`scan_loop_v2.py:1509-1514` 取 `.env_adapter`，`world_state.py:73` 实际属性名 `.env` → 恒 None。
- **E-P0-3 L2 地图快照是全局命名空间**：`agent_memory/maps/map_vNNNNNN` 无 episode 作用域（`memory.py:251,333-338`），实测 21 个版本目录跨几十个 episode 复用。
- **E-P0-4 干净终止步永不写 `step.json`**：`STOP_COMPLETE`/`STOP_BLOCKED`/不支持动作/denied-stop 四处 `break` 不 finalize（`scan_loop_v2.py:1310-1416`）→ 每次正常完成都被 integrity 判 INCOMPLETE。
- 另：step.json 版本向量混时相（map=after、evidence=before）；session link 记 map=before 与 step.json 相反（实测 2 vs 3）；`reconstruction.map_version_before=null` + `delta.npz` -1 哨兵使 integrity 的 `after==before+1` 永假。

---

## §5 跨层根因（去重后 8 条）

| # | 根因 | 涉及版本 | 关联 P0 |
|---|---|---|---|
| R1 | 版本语义混叠：4 个"版本"度量的是次数/别名，不是内容 | map/env/state/evidence | A-P0-1、B-P0-1、E-P1-1 |
| R2 | 内容变而版本不动（闸关双写） | map_content、env_content | A-P0-2、B-P0-3 |
| R3 | 证据与版本时相错位；两族"本帧"边界相反 | evidence | B-P0-2 |
| R4 | 候选池无身份；同 id 换几何被静默保留 base | pool | C-P0-1/2 |
| R5 | 快照身份只含 step+map；EXPAND 重建撞名 + 会话覆盖 | snapshot | D-P0-2、C-P2-1、E-P1-7 |
| R6 | stale 判定同源自证，实时向量不参与；无 env/state/pool 比较 | 全部 | D-P0-1、C-P1-3 |
| R7 | 持久化只到 4/7、混时相、env 不落盘、ID 无法 join、终止步缺记录 | 全部 | E-P0-1..4 |
| R8 | 缓存键内容盲：快照段 `(map_version, env_version, candidate_signature)`，候选签名只取 id 元组 | evidence/pool | B-P1-1、D-P2-1、C-P2-2 |

**R2 与 R3 是"同一件事的两面"**：只要内容版本独立于计数，R2 自动被覆盖；只要证据版本独立于 map_version，R3 的标签错位自动消失。两条都指向同一个最小实现：在 `adapters.update()` 里对三数组做差分，在 builder 签名上派生证据版本。

---

## §6 与冻结契约的对齐点

| 契约要求（FROZEN） | 运行时现状 | Batch 2A 动作 |
|---|---|---|
| GA `versions` 必填 7 项 | 4 项 | 补齐 3 项 + 保留 4 项原语义（env 标 LEGACY_COUNT_SIGNATURE） |
| `freshness`（status/method） | 无 | 快照构建时 `FRESH`，漂移时 `STALE` + `stale_reasons` |
| `version_policy.online_increment=INCREMENTAL_VOXEL_DIFF` | 无 | `adapters.update()` 单点差分 |
| `content_hash_role=CHECKPOINT_INTEGRITY_ONLY` | map_store 每版全量 SHA256 | 不改哈希实现，只在文档与字段里标明"仅检查点" |
| `reference_set` 三元组 `(snapshot_id, candidate_pool_version, candidate_ids)` | 只能填 null | 池版本 + 唯一 snapshot_id + 闭包状态 |
| 版本值单调、哈希只做检测 | 计数在涨、无内容版本 | 内容版本单调、池版本单调 |
| 错误码复用 | `stale_decision`、`snapshot_mismatch`、`stale_evidence` 已存在（`decisions.py:493-516`） | 先复用；`stale_environment` / `stale_robot_state` / `stale_candidate_pool` 需新增（契约未枚举错误码，不属于冻结对象） |

约束核对：`global_assessment.schema.json` 的 `versions.required` 是 7 项、`freshness.required` 是 `status,method`；冻结文件本轮未读改写，仅读。

---

## §7 最小改动地图（获批后执行，本轮不写代码）

| # | 改动点 | 位置 | 性质 |
|---|---|---|---|
| 1 | 地图/env 内容版本 | `agent_harness/adapters.py:89-111`（唯一 chokepoint，覆盖两条闭环）；`revision` 闸门 `:148-152` | 新增，约 40 行 + 版本字段 |
| 2 | 证据版本 | `evidence/builder.py:422-507`（已有逐 patch 六元组签名）→ `contracts.py` 加字段，4 处消费者改 1 行 | 新增，约 30 行 |
| 3 | 候选池版本 + supersede | `viewpoint_manager.py`（`ViewCandidateSet` 加 `pool_version/pool_build_ordinal/parent_pool_version/signature`；`expand()` 以 `(id, geometry_hash)` 合并） | 修改，约 80 行 |
| 4 | Snapshot 唯一 + 七版本 + freshness | `world/snapshot.py:627-640,760-794,805` | 修改，约 60 行 |
| 5 | Stale guard | `scan_loop_v2.py:1418,1273,1347` + `decisions.py:423` 可选入参 | 新增，约 60 行 |
| 6 | 版本化记录 | `scan_loop_v2.py` `_rec_begin/_rec_finish` + `recording/schema.py` 新 `versions.json`；终止分支补 finalize；`append_step_link` 补 observation_id | 修改，约 120 行 |
| 7 | 缓存键 | `snapshot.py:805`、`builder.py` 签名、`multires/map.py` 去重键（若纳入） | 修改，约 20 行 |
| 8 | env 落盘（预算待批） | `scan_loop_v2.py:1509-1514` 属性名 `.env`；`map_store.save_environment` | 小改，磁盘 +约 16.2 MB/步（或改 delta） |

不改：`m2b/**`、`rgbd_recon/**`、47 冻结文件、MANIFEST/Attestation、74 归档、`schema_version`。

---

## §8 需要人工确认的决策点（8 项，附建议）

1. **内容版本粒度**：target 与 env 各一个独立内容版本（建议）还是共用一个？两者在同一次 `TargetEnvMap.update` 内成对写入，但"谁变"必须分开记。
2. **判定口径**：`state`/`dirs`/`done` 任一变化即 +1（建议，与契约参与字段和 `step_recorder` 同口径）。
3. **实现位置与成本**：在 `adapters.update()` 单点差分，每融合帧 6 次全数组差分 + 一次约 32 MB memcpy；未融合帧零成本。是否接受？（备选是改 m2b 让融合返回 changed indices——本阶段冻结，不作为路径。）
4. **Snapshot 唯一化方案**：建议 `snap_{step:03d}_map{map:04d}_c{map_content:04d}_p{pool:04d}_r{ordinal}`（可读、确定、唯一）；代价是 4 处精确字符串断言要同步改（属"身份方案改变"，不是"改预期结果掩盖失败"）。
5. **同 id 几何变化的语义**：建议 supersede（保留 id、池版本 +1、diagnostics 记 `superseded`），不改 id 铸造规则——改 id 会切断 29 步历史数据的追溯。
6. **证据版本派生**：建议 builder 内"上一轮签名 → 内容哈希"派生独立 `evidence_version`，并让 `on_observation` 路径在 belief 更新后计算证据（版本与内容同刻）；决策路径保持 `map_before` + `history[:-1]` 不变。
7. **env 落盘预算**：每步全量 npz 约 16.2 MB；建议只在 env 内容版本变化时写 delta（首版全量），确认磁盘预算。
8. **state_version 语义与 multires**：`state_version` 按 CALL_COUNT 记录并在契约 note 里显式声明（建议）；multires 不纳入主版本向量（建议，它是被动 mirror 且当前按 map_version 去重会丢被拒帧）。

---

## §9 获批后的阶段计划（Batch 2A 第二至七阶段）

```text
M1 设计        版本管理/差分/池版本/快照身份/stale guard 的接口与文件级设计（不改代码）
M2 最小实现    8 个改动点，逐模块提交；每模块先加开关（默认关），关闭时行为回归
M3 单测        Test A 地图版本、B env 独立性、C 池版本、D 快照一致性、F 恢复
M4 集成        Test E stale 故障注入（人为改 target/env/robot/evidence/pool，旧决策全拒）
M5 Isaac       Test H：3 步 headless 冒烟 → 12 步 Mock → 12 步真实 VLM（至少一次）
M6 报告        6 份文档，逐项标注 已实现/已测试/真实 Isaac/真实 VLM/未验证
```

验收映射（12 条）：1-3 → M2/M3；4-5 → M2/M3；6-7 → M4；8 → M2/M6；9 → M3 全量回归；10 → Test G；11 → 全量 + 新增；12 → M5。任一未过记 `BLOCKED`。

---

## §10 本轮明确不做 / 不声称

- 未修改任何生产代码、配置、命令、枚举、StopGuard 阈值、IK/A*/底盘。
- 未运行单元测试（本轮为只读审计；最近一次全量 1116 单测 OK 记录在 Batch 1.2.1）。
- 未跑 Isaac，未调用真实 VLM API。
- EXPAND 撞名/丢几何是**代码路径确证、真实数据零触发**；stale 竞态是**单线程同步循环下的理论窗口**，不得描述为"已观察到过期决策被执行"。
- 本报告不构成"世界模型一致性已完成"，只说明现状与最小改动路径，等人工确认。

---

## §11 附录

- 分层笔记：`B2A_A_map.md`、`B2A_B_evidence.md`、`B2A_C_candidates.md`、`B2A_D_agent.md`、`B2A_E_persistence.md`
- 基线：`B2A_frozen_hashes_before.txt`（121 项）、复核日志 `B2A_round1_hash_check.log`
- 复现：`& D:\isaac\sim62\Scripts\python.exe _scratch\m4_3_2_batch1_contract\verify_b2a_round1.py`
- 冻结区校验：`& D:\isaac\sim62\Scripts\python.exe _scratch\verify_frozen_hashes.py`
- 关键事实的 file:line 均在各笔记内；本汇总只保留跨层结论。
