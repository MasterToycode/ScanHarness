# M3-2.2 Performance Report — World Model / Snapshot / Session

日期：2026-11-17 / 2026-11-18。数据来源：本机 Isaac Sim 6.2 headless 真实 12 步闭环 + 合成基准 + 真实 Session 文件测量。  
度量原则：只报告**实测**值；未埋点的组件明确标「未测量」，不用推测值填充。

## 1. 环境

| 项 | 值 |
|---|---|
| CPU / GPU | Intel64 Family 6 Model 151 / RTX 5070 Ti 16 GB（sm_120） |
| OS / Python | Windows 11 / 3.12.10（`D:\isaac\sim62\Scripts\python.exe`） |
| 依赖 | NumPy 2.3.1、SciPy 1.17.0、Matplotlib 3.10.8、trimesh |
| 仿真 | Isaac Sim 6.2.0，headless；地图 res 0.02 m，dims 200×150×90 = 2.7 M 体素 |

## 2. 单次决策链的组件成本

| 组件 | 实测 | 说明 |
|---|---|---|
| Evidence（三族，48 patch 预算） | 60–90 ms/帧（batch1 实测 59.9 ms 中位） | 含 completeness/reliability/exploration 与缓存 |
| 环境层 snapshot | 7.5 ms（2.58 M 体素，稀疏） | `EnvironmentMapAdapter.snapshot()`；export 60 ms、restore 40 ms |
| Snapshot 构建（合成 48×36） | 6.7–7.4 ms / 104 KB | `test_m3_2_2_loop.py::TestPerformance` 打印值 |
| Snapshot 构建（真实，48 候选） | **未直接埋点**；产出 432 KB/步 | 同构数据下估算 10–20 ms，不含附件渲染 |
| Snapshot JSON 解析 | 9.2 ms（432 KB，`json.loads`） | 供 VLM 侧离线/在线读取参考 |
| Snapshot JSON 序列化 | 1.7 ms（432 KB，`json.dumps`） | |
| 决策 Validator | < 1 ms | 10 项检查，纯内存 |
| 策略 decide | < 1 ms（mock_vlm）/ 数 ms（桥接 + 旧 MockGlobalAgent） | 规则策略，无网络 |
| 附件渲染（7 类） | 未逐类埋点；3 步 21 文件 1.75 MB ≈ 0.58 MB/步 | Matplotlib Agg，dpi 140 |
| Isaac 运动执行 | ≈ 41.7 s/步（12 步 / 500 s） | 物理逐帧推进；与 M2-B4 同量级 |

> 关键结论：**决策链本身（evidence+snapshot+policy+validate）在单帧几十毫秒量级，瓶颈仍是 Isaac 物理推进**；12 步 500 s 中 >95% 是运动/渲染，不是 VLM 接口成本。

## 3. 存储

### 3.1 12 步（无附件，mock_vlm）

| 目录 | 文件数 | 大小 |
|---|---|---|
| snapshots | 12 | 5,187 KB（均值 432.3 KB，min 412.6 / max 448.6 KB） |
| candidates | 12 | 3,760 KB（均值 313.4 KB） |
| world_states | 12 | 365 KB（均值 30.5 KB） |
| execution_results | 12 | 145 KB |
| decisions | 12 | 23 KB |
| metrics | 12 | 4 KB |
| episode（loop json + link report） | 3 | 25 KB |
| **合计** | **75** | **9.29 MB**（≈ 775 KB/步） |

mock_agent 同规模：75 文件 / 9.24 MB。

### 3.2 3 步（含 7 类附件）

| 项 | 值 |
|---|---|
| Session（world/snapshot/decision/execution/candidates/metrics/env npz） | 21 文件 / 2.31 MB |
| 附件 PNG（episode/attachments） | 21 文件 / 1.75 MB（≈ 584 KB/步） |
| 单图尺寸范围 | RGB 30–116 KB；depth 37–38 KB；heatmap 57–91 KB；topdown 85–86 KB |

### 3.3 增长模型与压缩位点

- 每步固定成本：snapshot 432 KB + candidates 313 KB + world 30 KB ≈ 775 KB；附件开则再 +584 KB。
- 主要体积来自**候选全量列表**与**24 patch 明细**：`max_candidates=48`、`max_patches=24` 已是截断值；若 VLM 只需摘要，可把候选降到 24、patch 降到 12，预计 snapshot 降到 ~250 KB。
- 历史条目受 `max_history=8` 限制，不会无限增长；manifest + link_report 是 O(step) 小文件。
- 真实 12 步无 OOM；2.7 M 体素地图常驻约 9.4 MB（world_state 报 `map_memory_bytes`），belief 历史数组另计（batch1 已记录 +21 B/体素）。

## 4. 测试与端到端

| 项 | 实测 |
|---|---|
| 全量单测 | 686 用例 / 64.8 s |
| M3-2.2 子集 | 184 用例 / 24.5 s（其中 snapshot 45、session 39、env 25、robot 25、loop 24、attachments 18、decisions 4、viewpoint 4） |
| 12 步闭环（mock_vlm） | 500.245 s；map_v 13；surface 3914；done 2113；est 0.5399 |
| 12 步闭环（mock_agent） | 259.971 s；map_v 12；surface 2977；done 1063；est 0.3571 |
| 3 步附件闭环 | 约 2 min；7 类附件 ×3 全部生成 |

判定：12 步未触发 OOM/超时；单步位置误差 6–165 mm（M2-B4 执行链精度，非本层引入）。

## 5. 已知性能限制

1. 证据/快照组件在真实 loop 中**未逐阶段埋点**，只能用合成基准与文件尺寸估计；下一批应在 `StepRecord.timing` 记录 evidence/snapshot/policy/validate/execute 五段耗时。
2. 附件渲染同步发生在决策循环内，7 类图约 0.2–0.5 s/步（按 3 步总 wall 与运动占比推断），开附件会拖慢闭环；生产模式应异步渲染或只在关键步渲染。
3. Snapshot JSON 432 KB/步 对本地 VLM 可接受，但若走远端 API（含 7 张图 ≈ 1.2 MB base64）需分块/压缩，本批未做。
4. `candidates` 段重复携带 48 个完整候选，和 snapshot 内 `candidate_views` 有重叠；可作为下一批的去重项（Session 侧只存摘要 + 全量文件引用）。
