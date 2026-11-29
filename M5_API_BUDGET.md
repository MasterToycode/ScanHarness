# M5 通用路径真实 API 预算估算（待批准）

日期：2026-11-23。运行器：`scripts/run_m4_2_live_scan.py --policy generic_c2f`。
模型：`deepseek-flash`（`https://api.deepseek.com`，thinking off，0 tools，key 来源 `dsh-credential-store`）。

## 1. 单对象估算

| 阶段 | 调用数 | 说明 |
|---|---|---|
| COARSE | 0 | 通用粗扫策略不调 API（只做区域/候选选择） |
| FINE 起步 | 6–12 | 首次进入 FINE 后每步一次全局决策 |
| 更长细扫 | 8–20 | 若 Gate 持续 INCOMPLETE/UNCERTAIN，继续选区域 |
| 失败重试 | 0–3 | 契约拒绝后由 harness 回退局部 NBV，不再多调 API |

按 12–20 次/对象计：

- prompt：单步 27–31k tokens（v5 region table 比 v4 略长），12–20 次 ≈ **0.33–0.62M prompt tokens/对象**。
- completion：单步 1.3–1.5k，≈ **16–30k completion tokens/对象**。
- 延迟：单次 7–10 s，20 次约 **3–4 分钟**纯 API 时间（不含 Isaac 运动）。

## 2. 三对象 Pilot 总计

| 项目 | 估算 |
|---|---|
| 调用次数 | 36–60 次（最坏 69） |
| prompt tokens | 1.0–1.9M（最坏 2.1M） |
| completion tokens | 50–90k（最坏 110k） |
| API 墙钟 | 10–12 分钟 |
| Isaac 墙钟 | 3 个对象 × 12–25 分钟 ≈ 1–1.5 小时 |

不含 Greedy 基线（零 API）与任何重跑。若某个对象 Gate 长期不结束，单对象最多再 +20 次调用。

## 3. 需要用户确认

1. 是否批准 **36–60 次** deepseek-flash 调用（最坏 69 次）。
2. 是否允许在两对象上先跑 12 步短 Pilot（约 24 次调用）验证 v5 prompt，再决定是否加长。
3. 若不允许真实 API：M5 的 Real API 一项只能标 **UNVERIFIED**，HANDOFF 里不会写成 PASS。

未获批准前，所有 generic 运行均使用 `generic_mock`（Mock 内层策略），不产生 API 费用；报告会明确区分。
