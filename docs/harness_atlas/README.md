# 打开扫描 Harness 实现图谱

**双击 [实现图谱](<index.html>)。** 不需要服务，不会启动 Isaac，也不会调用 VLM API。浏览总览约2分钟，逐节读完约20分钟；完整审计更长。

## 1. 按问题读

| 问题 | 页面入口 |
|---|---|
| 整个系统怎样闭环？ | [六步总览](<index.html#overview>)；[独立可缩放架构图](<architecture.html>) |
| 点云/全局地图究竟存什么？ | [地图与点云](<index.html#data>)，展开真实数组、体素更新与像素到世界点的样例 |
| 重建质量具体怎么算？ | [质量公式](<index.html#quality>)，展开距离算法、阈值、真实报告、评价命令与限制 |
| VLM究竟看什么、输出什么？ | [输入输出](<index.html#vlm>)，切换输入文本/模型意图/执行决策，点击原图放大 |
| 全局状态在哪，能否恢复？ | [状态落盘](<index.html#state>)，区分memory/session/recording和四个版本 |

## 2. 三个不能混淆的事实

- 累积RGB测量点、SURFACE体素格心、Snapshot摘要是三种表示。原始点云不是体素图，摘要不是全量备份。
- 在线证据分数不是GT精度或正确概率。仿真GT和USD同源，不构成独立真实传感器精度证据。
- 本页的历史输入文本是当前序列化器对保存快照的离线重建，不是完整历史网络抓包。实际保存的图片、意图、决策分开展示。该步点云图片确实为 `no_points`，未补画掩盖这一缺口。

## 3. 原始数据与审计

[像素→世界点的真实记录重算样例](<samples/sensor_point_example.json>) · [完整Snapshot](<samples/snapshot_full.json>) · [重建输入文本](<samples/vlm_context_reconstructed.json>) · [API原始响应](<samples/raw_api_response.json>) · [模型content解码对象](<samples/model_output.json>) · [解析后保存意图](<samples/global_intent.json>) · [真实执行决策](<samples/decision_v2.json>) · [执行结果](<samples/execution.json>)。

详细证据：[地图/状态](<evidence/maps_state.md>)、[质量指标](<evidence/quality.md>)、[VLM与控制边界](<evidence/vlm_architecture.md>)。本地源码链接在原工作区可直接打开；浏览器不一定支持 `#L` 跳行，链接文字保留行号供编辑器定位。将目录移到别处后，原工作区绝对链接可能失效，但页面嵌入的图文仍可阅读。

## 4. 验证范围

[QA结果](<qa_report.json>)：30项定向检查通过，含全部本地链接、87份代码/证据文件哈希、样例ID/候选一致性、交互、两主题正文对比度、7个视宽（320/375/414/768/1280/1440/1920）无页面级横向溢出。表格与长代码可以局部滚动。

[Archify回执](<architecture.finalize-summary.json>)：schema、交付、布局、浏览器四道检查通过；这不是源码语义的形式证明。[原生截图视觉复核](<VISUAL_REVIEW.md>)单独记录。

本次只新增解释与审计产物。**没有运行新的Isaac实验、付费API或全套重建回归测试**；没有更改扫描算法、既有实验数据或密钥配置。离线系统字体是刻意选择，没有远程字体请求。Archify提示3.0.1有3.2.0更新，本次未升级。

## 5. 重新生成

在项目根目录、使用已具备NumPy/Markdown/Playwright/Chrome的Python环境运行：

```powershell
python docs/harness_atlas/build_atlas.py
python docs/harness_atlas/verify_atlas.py
```

生成器会读取当前源码和指定历史样例，覆写本图谱自己的生成产物；不会发起模型请求。要重做独立架构图，需要保留此次 [Archify规格](<../../.archify/architecture-harness-atlas-20261120-135312/candidate.json>)与相应工具。设计取舍见 [构建约定](<BUILD_SPEC.md>)。
