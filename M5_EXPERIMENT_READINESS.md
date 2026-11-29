# M5 实验就绪度核查与第二轮修复（2026-11-27）

只读核查 + 定点修复。未启动 Isaac，未调用任何 API，未改 `_frozen/`，未改阈值默认值。

## 0 结论

| 问题 | 回答 |
|---|---|
| 现在具备开始实验的条件吗 | **对外对比：9/10（缺 D 臂执行器）；同系统内部消融：具备** |
| 唯一剩余缺口 | D 臂共享执行器（属新能力，不是 bug） |
| 本轮修了几个真问题 | 7 个，全部落地；单测 1721 项全绿 |
| 有一条旧判断被推翻 | 瓶颈不是"候选池太小"，而是 ①区域表把可达性写成 0 ②x0 段确实只有 3% 可达 |

一句话：**系统的判据已经可信，模型看到的状态一直不可信——这一轮把后者修掉了。**

## 1 本轮修复

| # | 问题 | 位置 | 证据 | 状态 |
|---|---|---|---|---|
| 1 | `region_index` 的 `feasible_candidate_count` 恒为 0，而提示词称其为 "authoritative region table" | `agent_harness/scan_loop_v2.py` `_with_region_reachability()` + `_region_index()` | 787 行未观测区域全为 0；同轮候选池有 30–40 个可行候选 | 已修 + 3 测试 |
| 2 | 对象变长被判为"抖动"，触发一次多余的 `FINE -> EXPAND_COARSE` | `agent_harness/coarse_to_fine_policy.py` `_maybe_expand()` | m5_reach_fix24 第 18–24 轮，extent 1.515→1.738 m，约 3 步 | 已修 + 2 测试 |
| 3 | 两处静默 `except Exception: pass/continue` 吞掉异常 | `agent_harness/scan_loop_v2.py` 策略上下文绑定 / `_recording_root()` | 代码 | 已修（加日志，不改控制流） |
| 4 | 产物散落三个根目录，`loop.json` 只记 session **根**（`.../runs/m3_2_2`） | `scripts/run_m4_2_live_scan.py` | `session_dir='D:\isaac\embodied_ai\runs\m3_2_2'` | 已修 + 8 测试：默认落在 `<episode>/session`，新增 `artifacts` 绝对路径块 |
| 5 | 无运行注册表，跨 run 无法追溯 | 新增 `runs/registry.jsonl`（追加写，17 字段） | 文件不存在 | 已加 |
| 6 | 评估器只有一个飞机 GT、按目录序配对 | `scripts/evaluate_m5_scan_experiment.py` | 代码 | 已修 + 9 测试：`GT_REGISTRY`、未知 `object_id` 直接拒绝（不回落飞机 GT）、同 `pair_id` 哈希不一致致命、1:2 标 `incomplete` |
| 7 | run 端不写 `object_id/init_pose_id/condition`，评估器只能靠 CLI 补 | `scripts/run_m4_2_live_scan.py` 新增三个参数并写入 `m4_2_loop.json` | 代码 | 已修（生产者侧闭环） |

单测：`Ran 1722 tests … OK`（127 s）。

## 2 新证据（比修复本身更重要）

### 2.1 边际增益：24 步时已在饱和边缘

每步新增表面体素数（`m4_2_loop.json.step_log`，无需改代码即可复算）：

| run | 前期峰值 | 末 6 步 | 形态 |
|---|---|---|---|
| real4（24 步） | 12 步 429 | 5,45,1,16,7,20 | 第 16 步后基本衰减 |
| postfix24（19 步，卡在粗扫） | 5 步 398 | 5,2,3,3,60 | 中段近乎停滞（深度有效率 0.19–0.40） |
| reach_fix24（24 步） | 14 步 292 | 42,42,6,10,15,1 | 进细扫后爆发，第 20 步后收敛 |

**口径**：继续加预算的边际收益约 10–20 体素/步，而缺口是"从未被看过的区域"（directional 0.44、band x0 0.34），不是"表面密度"。这与 mug 20 vs 40 步结果一致。

### 2.2 `region_index` 一直在骗模型

- 修复前：24 轮共 **787 行**未观测区域，`feasible_candidate_count` **全部为 0**——等于告诉模型"每个区域都没有可行视角"。
- 用实际候选池回放重算：**243 行（31%）**其实有 ≥1 个可行候选。
- 机制：`RegionRow.feasible_candidate_count` 是 dataclass 默认值 0，`build_region_rows()` 从不赋值。
- 后果：模型无法区分"够不着"与"没选"，只能反复回到已覆盖区域；本轮选择的 `chosen/best` 中位数为 **0.618**，22 轮里只有 1 轮选到当时最优可行候选。

### 2.3 可达性按分段（band）极不均匀

回放 reach_fix24 的 787 行未观测区域，按 band 统计"有 ≥1 个可行候选"的比例：

| band | x0 | x1 | x2 | x3 | x4 | x5 |
|---|---|---|---|---|---|---|
| 可达比例 | **3%** (5/194) | 40% | 44% | 52% | 34% | 34% |

band 是机身纵向分段（x ≈ −0.72 / −0.42 / −0.13 / 0.16 / 0.46 / 0.75 m）。

**含义**：O1「可达性不足」只对 **x0 那一端**成立；x1–x5 的可达性 34–52% 并不短缺，主要损失来自**选择质量**。把 O1 当成全局首要任务会做错方向。

## 3 就绪度（修复后）

| # | 判据 | 状态 |
|---|---|---|
| 1 | 完成判定唯一、失败时拒停 | ✅ |
| 2 | 每决策可追到快照/候选/意图/执行 | ✅ |
| 3 | 可复算（快照 + code/config hash + 路径登记） | ✅（本轮补 `artifacts` 与 registry） |
| 4 | 跨物体可比（GT 按物体、显式配对） | ✅（评估器 + run 端字段，本轮闭环） |
| 5 | 可重复（重复单元登记） | ✅（`init_pose_id` 即重复单元，已进 `pair_id`） |
| 6 | 测量洁净 | ✅（本轮修 3 处） |
| 7 | 数据落地完整 | ✅ |
| 8 | 停止语义可分（完成/饱和/外框） | ⚠️ 缺 `STOP_SATURATED`（有理由的延后，见 §5） |
| 9 | 故障不静默 | ✅ |
| 10 | 公平性接口（D 臂共享执行器） | ❌ 新能力，未做 |

## 4 现在能跑 / 还缺什么

**现在就能跑（不需要再改任何代码）**
1. 同系统内部消融：粗扫→细扫切换时机、候选池配置、输入消融（表格 vs 表格+图）。
2. 单物体机制验证：把 `region_index` 修复后的行为与旧行为对比（同一初始位姿）。
3. 描述性跨物体统计（每物体 n=1，只能写 case study，不能写"泛化已证"）。

跑实验时必须带上三个参数，否则事后无法配对（评估器会标 `pair_status=unavailable`）：

```powershell
--object-id aircraft_s3 --init-pose-id p0 --condition H
```

每次 run 自动追加一行到 `runs/registry.jsonl`（17 字段：配置 hash、code manifest、api 调用数、墙钟等），`m4_2_loop.json.artifacts` 记录四个产物目录的绝对路径。

**还缺**
1. D 臂共享执行器（GPT6 / DeepSeek 直连 Isaac，无结构层）——主表前置。
2. `STOP_SATURATED`：需要改 1722 行主函数的多条终止路径，风险高于收益；且本轮 `best_gain` 70–126 从未饱和，饱和停不会触发。**判定：延后**，先靠预算 + 已有安全闸。

## 5 按证据重排的优先级

| 优先级 | 事项 | 理由 |
|---|---|---|
| P0 | 用 12 步真实跑验证 region 表修复的效果 | 若 VLM 开始直奔未观测段，说明 §2.2 的机制判断成立；这是最低成本的高价值验证 |
| P1 | D 臂共享执行器 + H/D 同模型对齐 | 主表前置 |
| P2 | 只针对 x0 段做可达性（base 重定位或低角度候选） | §2.3 显示只有这一段真的够不着 |
| P3 | 选择质量：粗扫 novelty-first 与细扫 gain 排序是否该统一 | chosen/best 中位 0.618 说明还有 38% 空间 |
| 延后 | `STOP_SATURATED`、band 指标重定义、frame ID 版本化、`scan_loop_v2.py` 重构 | 不阻塞主表 |

## 6 复现方式

```powershell
# 全量单测
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests

# 两项离线分析（不启动 Isaac、不调 API、不读 GT）
& D:\isaac\sim62\Scripts\python.exe -B _scratch\analyze_pool_efficiency.py
& D:\isaac\sim62\Scripts\python.exe -B _scratch\replay_region_reachability.py
```

证据来源：`runs/m3_2_2/scan_session/run_m5_reach_fix24_20261127_195441/`（24 轮快照、候选池、决策、执行）、`runs/m4_2/m5_reach_fix24_20261127_195441/m4_2_loop.json`。
