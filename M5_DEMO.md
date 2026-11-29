# 全新 M5 实时演示：双击即可

## 现在怎么开

1. 双击 [demo_m5_scan.cmd](demo_m5_scan.cmd)。确认费用时输入 `VLM`。
2. Open3D **先空窗就绪**，然后启动 Isaac GUI；初始化的第一张 RGB-D 融合后立即发布点云，再进行粗扫、真实 DeepSeek 细扫，直到独立闸门判停。
3. 扫描结束后 Open3D 保留本轮最终点云，`R` 重置视角，`Q` / `Esc` 关闭。

入口没有 Mock、固定历史点云或回放分支。每次建立全新运行、地图和记忆目录，不加载之前实验的地图。已有 Isaac/扫描进程时拒绝同时再开，不会强杀旧实例。

如果只是误关了点云窗口，双击 [demo_m5_open3d.cmd](demo_m5_open3d.cmd) 重开**正在扫描的本次演示**数据流；正常启动时已经自动打开，无须再双击一次。旧回放/Mock 指针、以及没有对应在运行扫描进程的旧真实 run 均会被拒绝。关闭 Open3D 本身不会停止付费扫描；要中止请在扫描控制台按 `Ctrl+C`。

## 展示内容与停止口径

- 初始化采集 → 几何粗扫 → 真实 DeepSeek API 细扫 → CompletionGateV2 连续证据判停。
- Open3D 从初始化第 1 次采集开始，之后每次融合有效 RGB-D 后更新累计点云；不是每个物理时间步或相机视频帧刷新。
- 最终窗口标题发布实际终止码。只有报告 `STOP_COMPLETE`、末次 V2 闸门为 `COMPLETE/allowed`、VLM 成功决策数大于零、初始化点云已保存，且 Open3D 有首帧渲染循环回执，启动器才报完整展示通过。`vlm.calls` 是成功解析的决策数，不是包含所有失败/重试的计费 HTTP 请求总数。
- 无动作步数上限；40 分钟是安全超时，不是完成条件。预算耗尽、执行失败、手动关窗均不算完成，也不能保证每次都会完成。
- 默认点云颜色按高度生成，不是实测 RGB 纹理。鼠标旋转、滚轮缩放；`1/2/3` 切换颜色模式，未发布的模式会显示灰色。

## 本次数据在哪里

每次新建 `runs/m5_demo/real_api_<时间戳>/`：

- `episodes/<episode>/clouds/initial.npz`：初始化首帧累计点云；`step_000.npz` 起为后续动作后的累计点云，不互相覆盖。
- `episodes/<episode>/m4_2_loop.json`：最终终止码、VLM 成功决策次数、闸门证据；同目录还有逐步状态、VLM 请求/响应与 GUI 截图。
- `sessions/`、`memory/`：本轮独立快照和观测记忆。
- `live_cloud/latest_cloud.npz`：本轮 Open3D 正在跟随的数据；`command.json` 是完整复现命令，`open3d_*.log` 是查看器日志。
- `demo_acceptance.json`：进程正常结束后生成的本轮完整展示检查结果。

`runs/m5_demo/current_live.json` 只保存本次数据流位置，不保存旧点云。新启动会创建新的独立 Open3D 窗口；之前已打开的查看器不会偷偷切换到新 run。

## 费用与耗时

预计 20–40 次真实 API 调用、20–40 分钟。按 [DeepSeek 官方价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)（2026-11-26 查询），deepseek-flash 未命中缓存输入峰/谷价为 2/1 元每百万 token，输出为 8/4 元每百万 token。参考先前相似运行的 token 量，预估约 **0.8–3.2 元**，不是承诺或硬上限；实际按本轮调用量、token、缓存和账户计费。40 分钟超时也不是费用上限。

密钥沿用已有 `DEEPSEEK_API_KEY` / DSH 凭据读取机制，启动器不会显示或保存密钥。使用当前代码及当前 `configs/completion_gate_v2_saturated.json`，不声称与历史阈值文件字节完全一致，也不承诺重复同一轨迹或指标。

## 简短命令

在项目目录 PowerShell 中：

```powershell
.\demo_m5_scan.cmd
```

只重开本次实时点云：

```powershell
.\demo_m5_open3d.cmd
```

只检查路径、参数与配置（不启动仿真/API/查看器）：

```powershell
.\demo_m5_scan.cmd --check
```

## 当前验证边界

启动器 10 项、主循环/首帧时序 26 项、点云契约 19 项，共 55 项相关测试通过。另用新生成的 3 个测试点验证了隐藏 Open3D 首帧渲染回执，不读取历史点云；这只是显示链诊断，不是 Isaac 扫描实跑。首帧回调只负责展示与落盘，未修改候选算法、融合公式或停止阈值。

全量回归中还有 3 项既有失败：粗图 UNKNOWN/FREE 聚合优先级 1 项、历史收益 prediction_error 正负预期 2 项。已在内存中载入修改前主循环重跑，三项同样失败，未将其伪报为全绿，也未趁本任务修改地图或收益算法。详细日志在 `runs/m5_demo_checks/full_regression_real_only_final_20261126.log`，基线复核在 `runs/m5_demo_checks/preexisting_failures_baseline.json`。

按你的选择，本轮只做好入口供你双击运行，**没有替你启动付费 Isaac/API 完整仿真**，因此尚不把它写成“新一轮完整运行已验收”。完整运行结束请以本轮 `demo_acceptance.json` 和 `m4_2_loop.json` 为准。
