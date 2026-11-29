# M4-2.2A 性能报告

所有数字来自本机实测（Windows 11，RTX 5070 Ti，Python 3.12.10 / `D:\isaac\sim62\Scripts\python.exe`）。合成压力测试与真实 Isaac 会话分开列出，避免把合成数当真实数。

## 1 单步存储（真实 Isaac，3 步）

会话：`runs/m4_2_2a/drill/clean`（源 `m4_2_2a_isaac3b_20261119_011549`）

| 指标 | 值 |
|---|---|
| 每步文件数 | 14 |
| 每步字节 | 876,350 / 904,789 / 948,792 |
| 每步均值 | ≈ **910 KB** |
| 会话总字节 | 5,238,781 B（71 文件） |
| 平均文件 | 73,788.5 B |
| map store（3 npz） | 40,888 B |
| 原始 map 数组 | 16.2 MB（2.7 M 体素 × 6 字节） |

单步构成（第 3 步，字节）：

| 文件 | 字节 | 占比 |
|---|---|---|
| `reconstruction.json` | 442,259 | 46.6 % |
| `observation.npz` | 207,628 | 21.9 % |
| `candidates.json` | 155,481 | 16.4 % |
| `map_after.npz` | 21,934 | 2.3 % |
| `map_before.npz` | 19,787 | 2.1 % |
| `step.json` | 5,586 | 0.6 % |
| `plan.json` | 5,362 | 0.6 % |
| `delta.npz` | 5,173 | 0.5 % |
| `robot.json` | 4,939 | 0.5 % |
| `execution.json` | 2,945 | 0.3 % |
| `environment.json` | 1,979 | 0.2 % |
| `decision.json` | 1,573 | 0.2 % |
| `validation.json` | 282 | <0.1 % |
| `tools.json` | 36 | <0.1 % |

对比旧格式：A3 session 212 文件 27.89 MB ≈ 816 KB/步（加 episode 层 1,654 KB/步）。新格式在**信息更多**（map before/after/delta、传感器原始、机器人、plan）的前提下，约 910 KB/步，增幅主要来自 `reconstruction.json`。

## 2 写入延迟（合成压力测试）

脚本 `_scratch/probe_m4_2_2a_perf.py`；合成 180×150×100 = 2.7 M 体素、单步 320×240 传感器载荷、payload 282,556 B。

| 操作 | 耗时 |
|---|---|
| map store checkpoint（全量） | **62.38 ms** |
| map store delta（增量） | **69.17 ms** |
| StepRecorder 写一步（不含整图 npz） | **156.19 ms** |
| 5 版本 map 总字节 | 53,090 B |

delta 与 checkpoint 同量级：delta 要算 changed index 与 before/after，index 生成在 Python/NumPy 中占大头；5 版本触发一次 checkpoint，摊薄后 ≈ 61 ms/版本。

## 3 校验与加载（真实会话）

| 操作 | 耗时 |
|---|---|
| `SessionIntegrityValidator.validate`（45 文件、3 步） | **0.5411 s**（≈0.18 s/步） |
| map npz 读取（3 个 delta） | 0.0173 s |
| 状态 | COMPLETE，issues 0 |

校验是"每 episode 收尾一次"，不进每步热路径。

## 4 内存

- 地图数组原始 16.2 MB（180×150×100 的三态/方向/done 等），checkpoint 时不做全量拷贝之外的额外驻留；delta 只持有 changed index 与 before/after 值。
- StepRecorder 单步峰值未单独测（合成 payload 282 KB 量级，峰值由证明/候选 JSON 主导）。
- 真实 3 步会话总计 5.2 MB，不构成内存压力。

## 5 增长模型与已知限制

- 每步 ≈ 910 KB，其中 443 KB 是证据明细、155 KB 是候选池；12 步 ≈ 11 MB，36 步 ≈ 33 MB（线性外推，未实测长轨迹）。
- checkpoint 每 5 版本写一次全量（真实地图若 2.7 M 体素，单次 ≈60 ms / 40 KB 压缩）；episode 内版本数 ≤ 步数+1，故 checkpoint 数 ≤ ⌈(steps+1)/5⌉。
- 单步 156 ms 的 StepRecorder 开销相对每步 3–8 s 的 VLM 延迟可忽略；相对纯 mock 的 1–2 s/步仍 <10 %。
- **未测**：真实 2.7 M 体素地图的 checkpoint 实测（本轮只 3 步未触发）；36 步长轨迹的总写入；Windows 杀进程后的恢复。
- 优化方向（未做）：`reconstruction.json` 改为引用 evidence sidecar；候选池去重（旧快照 99 % 重复）；整累计点云改为引用。

## 6 复现命令

```
$env:PYTHONPATH='D:\isaac\embodied_ai'
D:\isaac\sim62\Scripts\python.exe _scratch\probe_m4_2_2a_perf.py
D:\isaac\sim62\Scripts\python.exe _scratch\probe_m4_2_2a_real.py
D:\isaac\sim62\Scripts\python.exe _scratch\drill_m4_2_2a_integrity.py
```

产物：`runs/m4_2_2a/perf_real.json`、`runs/m4_2_2a/drill/drill_results.json`。
