# M4-3.2 Batch 2A · R1–R4 性能报告

日期：2026-11-21
方法：真实 Isaac 短程运行 + 离线微基准。所有数字标注“实测”或“引用”。

## 1. Episode 墙钟

| run | 步数 | 预算 | 墙钟 | 终止 |
|---|---|---|---|---|
| `b2a_r1_r4_regression12_20261121_173010` | 2（1 执行 + 1 安全停止） | 12 | **103.62 s** | `STOP_UNCERTAIN` |
| `b2a_r1_r4_perf1_20261121_173721` | 1 | 1 | **53.47 s** | `STOP_BUDGET` |

- 两次都含约 14.5 s 的 Isaac 启动（日志 `Simulation App Startup Complete`）。
- 粗略口径：约 **50 s/decision step**（含底盘物理推进与臂运动；主要耗时在物理逐帧，不是版本层）。
- 版本文件时间戳：step0 17:30:23、step1 17:31:13 → 相邻决策边界 50 s。

## 2. 各组件开销（实测 / 引用）

| 组件 | 数字 | 来源 |
|---|---|---|
| R1 录制开销 | **59.0 µs/tick**（基线 29.2 → 88.2 µs） | 离线微基准，20,000 tick |
| R1 整段总开销 | 4,553 tick × 59 µs ≈ **0.27 s**（≈墙钟 0.26%） | 推算 |
| 轨迹文件 | 403,339 B（4,553 行） | 实测 |
| Session 单步写 | 452 KB 快照 + 352 KB 候选 → **1.67 ms 中位 / 1.87 ms p90**（仅写文件，30 次） | 离线微基准 |
| 版本更新（2.70 M 体素） | 无变化 **5.37 ms**；单字段变 **16.53 ms**；六数组全变 **190.74 ms**（最坏，融合不会全变） | `docs/M4_3_2_BATCH2A_M2_PERF_LOG.txt`（M2 实测） |
| 版本更新（73,728 体素） | 无变化 0.05 ms；单点 0.32 ms；全变 4.65 ms | 同上 |
| Evidence / Pool / Guard | 0.01 / 0.63 / <0.01 ms | 同上 |

说明：R1 开销取决于 `world_from_base()` 调用成本；真实仿真里它本来每 tick 就被调用（`_drive_to`），
recorder 只是再取一次并算 tilt/yaw，因此 59 µs 是偏保守的上界。

## 3. 内存

| 项 | 值 | 口径 |
|---|---|---|
| 进程树峰值 Working Set | **5,399.7 MB**（4 个进程） | 2 Hz 采样 `python*`/`kit*`，包含 Isaac Kit 全部渲染/物理内存 |
| 版本层数组峰值 | **48.9 MB** | M2 微基准（2.70 M 体素，6 个数组副本） |
| Session 体积 | 0.86 MB（9 文件） | 实测 |
| Run 目录 | 16.37 MB（21 文件） | 实测（主要 env checkpoint 16.2 MB） |

5.4 GB 是 Isaac 本身的量级，**不能归因于 R1–R4**；版本层增量是 48.9 MB 数组拷贝（M2 已记录）。

## 4. 存储

- 主运行：`versions/` 2 个 JSON（含 changed indices；`record_indices: true`），`environments/` checkpoint + delta。
- env store：`env_v000000.npz` 16.2 MB（全量）、`env_d000001.npz` ~0.17 MB（delta）；`verify()` 无问题。
- 轨迹 0.4 MB；点云 PLY 1,300 点（约 50 KB）。

## 5. 性能结论

- R1–R4 的在线开销可接受：录制 <0.3% 墙钟；版本更新在真实 map 规模为单帧毫秒级；session 写为毫秒级。
- 主要成本仍是 Isaac 物理推进与机械臂运动（约 50 s/步），不是安全或版本层。
- 没有每帧全图 SHA256；`record_indices` 只在本实验开启（默认 false）。
- 未测：长 episode（>12 步）累计内存、并发 episode、不同 map 分辨率下的回归。 
