# 三张地图，一条流水线

小白教学版：从体素数组讲到 VLM 输入/输出。**双击 `open.cmd`（或 `index.html`）用默认浏览器打开**，不需要服务器、不需要联网。

## 这页解决什么

- 三张地图分别是什么：Target、Env、原始点云。
- 2,700,000 个格子、`state/dirs/done/obs_count` 到底怎么存。
- 一帧 RGB-D 怎么变成点、再变成两张体素地图。
- 地图怎么变成 frontier、候选相机位姿、增益和可行性。
- VLM 实际收到什么、返回什么、能主动问什么、不能做什么。
- 哪些数字是真实样例，哪些地方是当前系统的真实缺口。

## 阅读顺序

1. `00 先记住三句话`：先建立脚手架。
2. `01 三张地图`：分清地图和点云。
3. `02 三个数组`：可以点 26 个方向开关，看 `dirs/done` 怎么变。
4. `03 一帧怎么进来`：像素 → 光学系 → 世界系 → 体素。
5. `04 怎么变成下一步`：frontier 与候选的区别，候选打分公式。
6. `05 VLM 收到什么`：有界 JSON、5 张真实 PNG、10 个工具。
7. `06 VLM 返回什么`：意图 → 编译器 → 决策 → 校验 → 执行。
8. `07 总复盘`：一张表 + 5 个自测题。

长 JSON 默认收起。先看表格和人话，需要查原始字段时再展开。

## 点不动怎么办

先看页面顶部“可交互”栏右侧的状态：

1. 显示 **“交互已就绪”**：脚本正常。能点的是第 02 章的 26 个方块、计算器，第 04 章的 8 个步骤标签；三张地图和流程图本身是静态图。
2. 一直显示 **“交互脚本加载中…”**：浏览器没有执行脚本。确认打开的是 `index.html`，不是 `template.html`；用 Chrome 或 Edge 直接双击打开，不要在聊天窗口、IDE 或文件管理器的 HTML 预览里点。
3. 仍不行：在本目录运行 `python -m http.server 8765`，再打开 `http://127.0.0.1:8765/`。这是排障用的本地服务器，不是页面依赖。
4. 改过页面后仍看到旧效果：按 `Ctrl+F5` 强制刷新。

顶部“可交互”栏的三个入口会直接跳到对应控件，并闪一下高亮。

## 数据来源

真实样例：`runs/m4_2/m431_GT_A2_20261119_191030/vlm/step_000/attempt_00/`

- `rgb.png`、`completeness_heatmap.png`、`candidate_distribution.png`、`pointcloud_views.png`
- `global_intent.json`：VLM 意图
- `run_meta.json`：模型、token、图片摘要
- session 侧：`runs/m3_2_2/scan_session/run_m431_GT_A2_20261119_191030/.../snapshots/snap_000_map0001.json`、`decisions/int_decision_s000.json`、`world_states/world_s0000.json`

关键数字：

| 项 | 值 |
|---|---|
| 网格 | `dims=[200,150,90]`，`lo=[-2,-1.5,-0.4]`，`res=0.02`，2,700,000 格 |
| Target | 760 SURFACE，0 done，1,753 free，27 patches，48 regions |
| Env | 5,422 occupied，9,602 free，2,684,976 unknown，580 obstacles |
| 原始点云 | 14,907 个点，`(N,3)` float32 + `(N,3)` uint8 |
| 候选 | 72 total / 48 visible / 40 feasible；选中 399 surface / 958 free |
| 质量 | completeness 0.276208；reliability 0.607159；well-observed 0/27 |
| VLM 输入 | 40,161 B / 1,383 行；5 PNG；10 只读工具 |
| VLM 输出 | Intent `INCOMPLETE/REVISIT/SELECT_VIEW`；Decision 10 项校验通过 |

## 构建与验证

```powershell
# 只依赖标准库，生成 index.html
python docs\harness_teaching\build_teaching.py

# 需要 Playwright + Chrome；检查交互、链接、7 个宽度、截图
python docs\harness_teaching\verify_teaching.py
```

说明：`build_teaching.py` 用系统 `python` 即可；`verify_teaching.py` 需要 Playwright（本机为 `D:\python\python.exe`）。Isaac 的 `sim62` Python 没有 Playwright，不要用它跑 QA。

当前 QA：**39/39 通过**，报告在 `qa_report.json`。截图在 `shots/`；MotionSites `shoot.py` 的独立结果在 `shots/motionsites/`。

## 设计与工具

- 版式：Hallmark 文档变体，Cobalt-local，Long Document / N3 侧栏 / Ft2 页脚；系统字体离线可用。
- 图：`diagram-design` 的语义图形规则，内联 SVG，不依赖远程图片。
- 完整架构：沿用已验收的 Archify 图 `../harness_atlas/architecture.html`，不重复造第二张不一致的图。
- 视觉 QA：Playwright + Chrome；MotionSites `shoot.py` 做独立截图/坏链检查。

## 边界（必须一起读）

- 本页**不改算法、不跑 Isaac、不调用 API**；只读当前代码和保存的样例。
- VLM 输入文本是当前序列化器对保存 snapshot 的**离线重建**；真实保存的是 5 张 PNG、intent、decision。`request_log.json` 只有 roles/digest，没有完整 messages。
- 样例的 `environment` 和 `robot` 在 VLM 上下文里是 null，但 `world_s0000.json` 里有 Env 计数和机器人位姿；这是快照组装缺口，不是“没有数据”。
- `history.recent_gains` 是字段名列表，疑似序列化缺陷；页面如实标注，不替系统圆过去。
- `done` 不是质量；`est_coverage` 分母是已发现表面；`completeness/reliability` 是代理，不是 GT。
- GT 只在离线评价，绝不进入在线策略。

## 文件

```text
docs/harness_teaching/
  index.html          # 生成后的教学页
  open.cmd            # 双击用默认浏览器打开 index.html
  template.html       # 可编辑模板（含 __PLACEHOLDER__）
  build_teaching.py   # 注入真实 JSON/PNG，生成 index.html
  verify_teaching.py  # Playwright 交互/布局/链接检查
  qa_report.json      # 39 项检查结果
  shots/              # 桌面/移动/宽度/深色截图
  README.md
```
