# Harness Atlas · 构建约定

- 读者：项目本人，想把当前实现逐层打开；不是招生/营销页面。
- 阅读路径：先一张六节点闭环图，再按「数据 / 质量 / VLM / 状态」下钻。首屏只放核心区别，不把所有模块塞到一张图里。
- 宏结构：Map / Diagram + 按问题展开的参考手册；modern-minimal，Cobalt 的本地技术文档变体；N3 文本侧栏，Ft2 单行页脚。
- 视觉：冷白 OKLCH paper 98.5%/.004/250，ink 24%/.02/258，蓝色信号 48%/.19/256；一段 graphite 代码；6px 圆角，无渐变、无假浏览器/终端边框、无图库装饰。
- 字体：本地可用 Bahnschrift / Microsoft YaHei（标题），Segoe UI / Microsoft YaHei（正文），Consolas（代码）。离线打开，不请求远程字体。外文字形不足时由系统补字；不伪称已下载品牌字体。
- 比例：桌面侧栏 208px，内容最多 1120px；标题 clamp(32px,4vw,56px)；正文16px/1.75；图文使用真实输入附件；空白使用4px倍数。
- 交互：图节点点选详细职责，主题切换，章节搜索 Ctrl+K，原生 details 展开实现/公式/完整样本；所有信息不靠悬停；键盘可用。
- 响应式：<=900px 侧栏变紧凑横向导航，主图换竖向六步列表（不是把桌面小字缩到不可读）；所有代码/表格只在局部滚动；html/body overflow-x:clip。
- 动效：默认静态；仅状态切换颜色150ms，reduced-motion禁用过渡。无自动播放、无装饰性运动。
- 数据：所有真实数值标注来源；构造示例与截取真实样本分开；VLM输入由当前序列化器对已存snapshot离线重建，绝不谎称抓到了历史线上完整请求；不读取密钥，不调用API，不启动Isaac。
- 来源：项目没有.git，不能编造commit/origin。Archify以无仓库身份的示意图模式校验布局；逐条源码证据和sha256 manifest在外层页面提供。本地文件引用不是Archify的commit级验证。
- 交付：index.html（单文件，样本和PNG内嵌）、architecture.html（Archify完整交互版）、evidence审计、samples结构化样本、source_manifest.json、浏览器QA与截图。
- 验收：链接目标存在；同一VLM样例snapshot/intent/decision版本一致；真实JSON能解析；读图不拥挤；320/375/414/768/1280/1440宽无页面级溢出；主题/搜索/图节点/展开交互有效；原生read_image检查桌面与手机截图。

## Diagram token handoff

本地 profile 名：`harness-atlas-cobalt`，只用于本交付，不修改共享diagram-design安装和全局marker。内联总览SVG消费页面tokens；Archify交互版保留其原生主题，通过独立链接打开。结构与语义共享，渲染器不混装。

## 工具版本提示

Archify 3.0.1 检查提示 3.2.0 可用，本次未自动更新。布局 finalize validate/deliver/check/browser-check 已通过，不等于源码语义或主观视觉自动获证。
