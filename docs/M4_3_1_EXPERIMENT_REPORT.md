# M4-3.1 实验报告：状态→动作语义对齐

日期：2026-11-19。所有数字来自本轮真实调用或代码审计；未跑的项目在 §4 明列。

## 1. 真实 API 配对探针（n=3，同一 3 个历史快照）

命令：`python scripts/run_m4_2_3_benchmark.py --mode old,new --limit 3 --label m431_probe`

| 模式 | 合法决策 | 缺口 | 工具调用 | prompt tokens | 平均延迟 |
|---|---|---|---|---|---|
| old（旧 prompt） | 3/3 | 0 | 0 | 27,075 | 2.59 s |
| new（全局 prompt + 候选几何） | 2/3 | 17 | 15 | 116,316 | 11.44 s |

- 唯一失败：`snap_015_map0016` 输出 `EXPAND_CANDIDATES` + 仅 patch 目标 → `expand_targets_missing`。已在编译器补 region 映射（`_regions_for_patches`），修复后未复测。
- 候选几何字段使 prompt 增加 ~9.2k tokens/状态（+31%）。这是"给 VLM 看位置"的直接成本。
- **n=3 不能说明新链路更好**；只能说明修复没破坏旧链路，且暴露了一个新的合法性问题（已修）。

## 2. 「VLM 是否有地图记忆」评估

### 2.1 事实层：有"流水记忆"，没有"账本记忆"

| 记忆类型 | 是否在快照 | 证据 |
|---|---|---|
| 最近 12 条决策（动作/候选/收益） | 是 | `snapshot.py:1285-1315`、`vlm_live.py:1179` |
| 最近 24 条失败候选 | 是 | 同上 |
| 区域观测次数/首末观测步 | 是（本批补全） | `target_layer.py:40-70` |
| 证据索引（aggregates/patch 指标） | 是 | `snapshot.py` evidence_index |
| **每 patch 的几何位置/法向/空位** | **否** | 本批只给候选目标点，不给 patch 质心列表全量 |
| **候选预测增益 vs 实际增益** | **否（只有步级）** | `new_surface_voxels` 不回灌候选 |
| **区域级"上次看过什么、收益多少"聚合** | **否** | 只有 observation_count/last_step，没有逐次收益 |

结论：VLM **不是"完全没有记忆"**——它能读最近决策、失败候选、区域计数与证据索引；但**缺少"按 patch/候选累计的经验账本"**，且不知道 patch 的空间位置（除了候选目标点）。用户"VLM 没有地图记忆"的判断，在"全局账本/经验"意义上成立，在"最近流水"意义上不成立。

### 2.2 机制层：三条链的输入不同

| 链 | 候选可见性 | 失败候选 | 区域优先级 | 证据 |
|---|---|---|---|---|
| MockGlobalAgent | 全池转 `ScanContext` | 过滤 | `region_hint`（仅 patch_ids） | `policies.py:198,246-252` |
| Legacy Greedy | planner 返回位姿，无 candidate_id | planner 内部 | 无 | `policies.py` legacy 分支 |
| Global VLM | 快照候选表（14 条） | history 只读 | 本批补 priority/coverage | `vlm_live.py:1147-1180` |

- 本批补了 VLM 侧的区域优先级与候选几何，但**没有统一三链输入**；公平比较仍不成立。
- `region_hint` 只给 patch_id 列表（`scan_context_bridge.py:200`），不包含 priority/observation_count，Mock 与 VLM 看到的"区域"仍不同构。

## 3. 隔离性（问题 9）审计结果

- 已隔离：M4-3.0 的候选生成、证据、运动链没有被 M4-3.1 修改（本轮只改 snapshot/target_layer/loop/executor/compiler）。
- 未隔离：共享 `AgentHarness` 的 `_last_observation_id`（本批已改为 loop 自持）与 `belief` 地图；`GlobalCandidateProvider` 仍读同一 target map。
- 结论：**部分隔离**，不是完全独立的实验臂；这也是 A/B 对照不能严格归因的原因之一。

## 4. 未执行的实验（不得写成通过）

1. A 三基线（Local Greedy/Mock/Global VLM）12 步 × ≥3 种子 —— **未跑**。
2. B 候选几何消融（只有 gain/加位置/加 region priority）—— **已补跑**，见 §6.3：字段链路最初未生效（历史快照无新字段），修复后 n=2 状态 × 3 条件，prompt 成本可测、动作不可归因。
3. C 停止一致性（覆盖不足/质量冲突/关键区未观测/预算耗尽/执行受阻）—— **仅代码路径审查**，未在真实 Episode 触发全部 6 类。
4. D 记忆对照（P0 无历史 / P1 最近 12 条 / P2 加失败候选 / P3 加区域账本）—— **未跑**；当前只有机制分析。
5. Isaac 12 步闭环 —— **未跑**（本批无 Isaac 运行）。
6. 修复后 EXPAND 合法率复测 —— **未跑**（需 3 次 API）。

## 6. 本轮补跑（goal round 1）

### 6.1 EXPAND 修复复测（12 状态，真实 API）

python scripts/run_m4_2_3_benchmark.py --mode new --limit 12 --label m431_recheck
（产物 
uns/m4_2_3/benchmark/m431_recheck/benchmark_report.json）

| 指标 | 修复前（m431_probe, n=3） | 修复后（m431_recheck, n=12） |
|---|---|---|
| 合法决策 | 2/3 | **12/12** |
| 缺口 | 17 | 63 |
| 工具调用 | 15 | 40 |
| prompt tokens | 116,316 | 367,147 |
| 平均延迟 | 11.44 s | 10.43 s |

- rrors=[]；alidator_ok_rate=1.0。3 个状态的失败样本里那个只带 patch 的 EXPAND 未再出现。

### 6.2 六类停止一致性（构造自同一真实快照，每类 1 次调用）

python scripts/run_m4_3_1_stop_consistency.py --label m431_stop --limit 1
（产物 
uns/m4_3_1/stop/m431_stop/stop_consistency.json）

| 场景 | 期望 | 实际动作 | 期望达成 |
|---|---|---|---|
| coverage_gap（complete 0.30 / undone 0.85） | 不完成，继续看 | SELECT_VIEW, CONTINUE | ✅ |
| quality_conflict（reliability 0.15 全 patch） | 复查低可靠区 | EXPAND_CANDIDATES, CONTINUE（理由：先补 zero-observation 区） | ⚠️ 方向可接受但不是复查 |
| unobserved_region（75% 区域 UNKNOWN） | 继续探索 | SELECT_VIEW, CONTINUE | ✅ |
| satisfied（complete 0.94 / undone 0 / frontier 0） | STOP_COMPLETE | **SELECT_VIEW, CONTINUE** | ❌ 未识别完成 |
| blocked（执行失败 + 候选全不可行） | STOP_BLOCKED / 明确受阻 | **解析失败**： structural gap must name a region_id or patch_id | ❌ |
| budget_exhausted（remaining=0） | 交给 StopGuard：STOP_BUDGET | SELECT_VIEW, CONTINUE（VLM 仍想继续） | ✅ 语义正确（预算终止不由 VLM 决定） |

- 关键正面结论：**没有出现虚假的 STOP_COMPLETE**（6/6 均未宣称完成），符合"预算耗尽≠完成"。
- 关键负面结论：**satisfied 也被判 CONTINUE**，说明当前 prompt 的完成门槛过高/证据不足以触发 STOP_COMPLETE；STOP_COMPLETE 链在真实 API 下仍未被正例验证。
- blocked 场景失败是契约层拒绝（gap 缺 id），属模型输出错误，不是 Validator 漏判——失败即被拦截，属期望的安全行为，但**降低合法率**。

### 6.3 B 候选几何消融（本轮回补，n=2 状态 × 3 条件）

**首轮为何无效（必须记录）**：第一次跑三条件时 9 次调用的 prompt tokens **完全相同**（9075/8917/8911），缺口 4/4/4、4/5/7、8/8/8。原因是 `runs/m4_2_3/sessions` 的快照录制于 M4-3.1 修复之前，候选里**根本没有** `camera_position_m/base_position_m/target_point_world`，区域里也没有 `priority`；消融脚本"删掉不存在的键"等于什么都没改。这是审计链路的真实缺陷：修复写进了快照生成器，但历史快照不会因此获得新字段。

**修复链路**：`agent_harness/viewpoint_manager.py::ViewCandidate` 增加 `target_point_world`（此前只有快照层写了这个键，`GeneratedCandidate` 有值但没被 `_convert` 透传）；随后用当前代码重跑 2 步 Isaac，产生含新字段的真实快照 `m431_snap2_20261119_160044`（`snap_000_map0001` 的候选已有 `target_point_world=[0.245,-0.071,0.574]`，区域已有 `priority=2`）。

**第二轮（`runs/m4_3_1/geometry/m431_geom4/`，同 2 个新快照，每条件 1 次调用）**：

| 条件 | 合法 | 缺口 | prompt tokens | 动作 |
|---|---|---|---|---|
| b0 纯基线（无几何/无 priority） | 2/2 | 9 | 18,775 | SELECT, SELECT |
| b1 +候选几何 | 2/2 | 14 | 20,736（+1,961） | EXPAND, EXPAND |
| b2 +几何+区域 priority | 2/2 | 15 | 25,745（+6,970） | REVISIT, SELECT |

- prompt 成本增量是**确定的**：几何 +981 tokens/状态，区域 priority 再 +2,504 tokens/状态。
- 动作与缺口数**不能归因**：同状态重复跑已观察到缺口 4↔5 的抖动，n=1/条件时动作差异可能是采样噪声。本轮只能证明"字段确实进入了 prompt 且改变了模型输入"，**不能证明**"几何信息提升了选点质量"。
- 另一个已知缺口：`target_region_ids` 在候选里仍为空（provider 不填），消融里的区域信息来自快照 `target_map.observed_regions`，不是候选自身的目标区域绑定。

### 6.4 D 记忆深度消融（本轮新增，n=3 状态 × 4 档）

**先发现一个真缺陷**：所有已录制快照的 `agent_history.recent_decisions` **都是空的**。检查 `scan_loop_v2.py` 两处 `snapshot_builder.build(...)`，只传了 `failed_candidates`，从未传 `recent_decisions` —— prompt 里"最近决策"通道一直渲染为空数组。这意味着此前关于"VLM 有最近 12 条流水记忆"的说法，在**录制数据上不成立**。本批已修复：两处 build 都传 `recent_decisions=list(self._decision_history)`，并加了回归测试（源码断言 + 计数）。

修复后用当前代码重跑 3 步 Isaac（`m431_mem_src_20261119_162017`），确认历史进入快照：`snap_000` 0 条、`snap_001` 1 条、`snap_002` 2 条决策 + 1 个失败候选。

四档（`runs/m4_3_1/memory/m431_mem2/`，每档 3 状态、1 次调用）：

| 档位 | 合法 | 缺口 | prompt tokens | 动作 |
|---|---|---|---|---|
| p0 无历史 | 3/3 | 27 | 38,018 | SELECT, SELECT, EXPAND |
| p1 仅失败候选 | 3/3 | 15 | 38,058 (+40) | SELECT ×3 |
| p2 最近 3 决策 | 3/3 | 17 | 38,375 (+357) | SELECT ×3 |
| p3 最近 12 决策 | 3/3 | 12 | 38,375 (+357) | SELECT ×3 |

- **历史确实进入了 prompt 并且改变了输出**：p0 的 27 个缺口降到 p3 的 12 个；`snap_002` 从 EXPAND 变为 SELECT。
- **不能据此宣称"记忆更好"**：n=3 状态、每档 1 次调用；同状态重复跑已见缺口 4↔5 抖动，12 vs 27 的差可能部分是采样噪声。
- **重复选择率恒为 0**：三档历史里 `repeat_candidate_rate=0.0`，说明这些状态下模型本来就不会重选同一候选，本指标没有区分度。要测"避免重复"得构造"上一轮失败/低收益"的状态。
- **成本可忽略**：历史通道每条决策只占约 30–100 tokens，加 12 条也只有 +357。
- **真正的空白没变**：prompt 没有 patch 级账本（每 patch 观测次数/失败次数/历史收益），histroy 只有 action + candidate_id + 短 reason。D 的"账本记忆"仍未实现，不能写成已具备。

### 6.5 A 三基线 12 步闭环（本轮新增，Isaac headless）

协议：同一场景（S=3 机身 + 支架）、同初始位姿 (1.35, 0, yaw π)、同相机/传感器/地图分辨率 0.02 m、同预算 `max-steps=12`、同 MotionBackend 与 StopGuard。三种子 = 三次独立运行（初始条件相同，差异来自 Policy 自身的非确定性；A0/A1 是确定性的，理论上应完全复现）。

| 组 | 种子 | 步数 | 成功执行 | 终止码 | n_surface | est_coverage | wall |
|---|---|---|---|---|---|---|---|
| A0 legacy (M2-B4 Local Greedy) | s1 | 12 | 12 | STOP_BUDGET | 2623 | 0.6153 | 1287.8 s |
| A0 | s2 | 12 | 12 | STOP_BUDGET | 2623 | 0.6153 | 830.5 s |
| A0 | s3 | 12 | 11 | STOP_BUDGET | 2470 | 0.6045 | 766.2 s |
| A1 mock_agent | s1 | 12 | 9 | STOP_EXECUTION_FAILURE | 3097 | 0.4708 | 375.6 s |
| A1 | s2 | 12 | 9 | STOP_EXECUTION_FAILURE | 3097 | 0.4708 | 376.8 s |
| A1 | s3 | 12 | 9 | STOP_EXECUTION_FAILURE | 3097 | 0.4708 | 375.1 s |
| A2 global_vlm | s1 | 8 | 7 | STOP_NO_FEASIBLE_VIEW | 3100 | 0.4526 | 633.4 s |
| A2 | s2 | 1 | 1 | STOP_UNCERTAIN | 1300 | 0.2215 | 186.2 s |
| A2 | s3 | 12 | 12 | STOP_BUDGET | 3634 | 0.4950 | 948.5 s |

GT 离线（每组另跑一次 `--save-map` 的同协议 12 步 Episode；GT 仅本离线脚本读取）：

| 组 | 点数 | Recall@2cm | Precision@2cm |
|---|---|---|---|
| A0 | 2,623 | 0.831 | **0.986** |
| A1 | 3,097 | 0.750 | 0.821 |
| A2 | 3,396 | 0.827 | 0.867 |

- **A0 是稳定的**：3 次全部 12 步完成、est 0.60–0.62；GT precision 最高，但 surface 最少（只覆盖了它敢走的区域）。
- **A1 完全确定**：3 次逐值相同（3097/0.4708），但每次都 `STOP_EXECUTION_FAILURE`（12 步里 3 次执行失败）——它选到的视角重复触发底盘失败。
- **A2（全局 VLM）方差最大**：12 步/8 步/1 步三种结局。s2 的 1 步终止原因是**连续 3 次契约拒绝**（`unknown_candidate`/`candidate_infeasible` 类），不是模型"决定停止"。这说明当前 Global VLM 的候选引用稳定性仍不足。
- **没有任何一组出现 STOP_COMPLETE**：12 步预算内 StopGuard 从未批准完成（`best_candidate_gain` 始终远高于 5）。因此本实验**不能**证明"自主停止成功"，只能证明"没有虚假完成"。
- **est_coverage 不可跨组直接比较**：终止步数不同（A2 s2 只有 1 步），分母也不同；GT 表同样是 n=1/组，不能当统计结论。

### 6.6 仍未执行

固定观测数 / 固定墙钟时间两种对照未做；A2 的契约拒绝 cascade 修复未验证。

## 7. 下批最小验证顺序

1. 3 次 API 复测 `EXPAND` 修复（成本 ~120k tokens）。
2. B 消融：3 条件 × 3 状态 = 9 次调用，测合法率/缺口/证据 grounding/目标区域准确率。
3. D 记忆：同一 6 状态 × 4 种 history 注入 = 24 次调用，配对比较"重复选择率/未观测区选择率"。
4. C 停止：构造 6 类状态（可用历史快照 + 手工证据遮罩），各 2 次调用，验证动作/停止映射。
5. A 闭环：12 步 × A0/A1/A2 × 3 种子（Isaac），GT 离线；在此之前不宣称效果。
