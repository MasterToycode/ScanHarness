# M5 Baseline Comparison (Local Greedy vs Generic Coarse-to-Fine)

日期：2026-11-23。预算/场景/传感器/融合相同：20 步、0.02 m 三态地图、同一初始位姿、同一 motion 栈。
两组都不调用 API（`generic_mock` 与 `legacy_greedy_live`），因此比较的是**探索策略/区域管理**，
不是 VLM 能力。GT 只离线评价。

## 1. 结果

| 对象 | 组 | episode | recall@2 | recall@4 | precision@2 | Chamfer L1 | 步数 |
|---|---|---|---|---|---|---|---|
| aircraft | A Local Greedy | `m5_legacy_aircraft20_20261123_203339` | 0.8985 | 0.9859 | 0.9349 | 10.28 mm | 20 |
| aircraft | B Generic C2F (mock) | `m5_generic_aircraft20b_20261123_220015` | **0.9138** | **0.9895** | **0.9676** | **9.73 mm** | 20 |
| mug | A Local Greedy | `m5_legacy_mug20_20261123_211717` | **0.9161** | **0.9510** | **0.9949** | **10.57 mm** | 20 |
| mug | B Generic C2F (mock) | `m5_generic_mug20c_20261123_221544` | 0.9086 | 0.9464 | 0.9886 | 10.65 mm | 20 |
| chair | A Local Greedy | `m5_legacy_chair20_20261123_205935` | 0.5785 | 0.6754 | 1.0000 | 18.91 mm | 20 |
| chair | B Generic C2F (mock) | `m5_generic_chair20b_20261123_214853` | **0.7144** | **0.8216** | 1.0000 | **14.62 mm** | 20 |

## 2. 观察

| 对象 | Δrecall@2 (B−A) | Δrecall@4 | ΔChamfer |
|---|---|---|---|
| aircraft | +1.53 pp | +0.36 pp | −0.55 mm |
| mug | −0.75 pp | −0.46 pp | +0.08 mm |
| chair | +13.59 pp | +14.63 pp | −4.29 mm |

- aircraft：generic 在 recall@2 上高 1.53 个百分点，Chamfer 低 0.55 mm；差距不大，符合“两种贪心式
  策略在同一场景都会覆盖大部分表面”的预期。
- chair：generic 的 recall@2 高 13.59 个百分点（0.7144 vs 0.5785），Chamfer 低 4.29 mm；收紧 coarse
  readiness 后的区域/方向探索对遮挡物体有明显帮助，但两者都远未完成。
- mug：greedy 在 recall@2 上高 0.75 个百分点（0.9161 vs 0.9086），Chamfer 低 0.08 mm；generic 没有优势。
  这说明小物体上多区域探索不一定胜过局部贪心，和 live2 时代的结论一致：**仅换区域管理不保证提升覆盖率**。
- 所有组都 `STOP_BUDGET`，没有一组出现 COMPLETE；因此本表**不能**用于宣称“自主完成能力”。

## 3. 未完成项

- 每格 n=1，不能给置信区间；报告里只写单次配对的方向性结果。
- 真实 VLM 组（B 的真实版本）未获 API 批准，未跑。
- 由于 B 组仍是 mock，本表只能回答“generic 区域/候选管线是否比 legacy greedy 差”，不能回答
  “真实 VLM 是否带来收益”。



