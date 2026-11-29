# 根目录报告整理索引（2026-11-25）

根目录 **44 → 25 文件**：13 份有用历史报告原样移入本目录，删除 5 份重复开发过程文档和 1 个驱动崩溃产物。**所有 M5 与 coarse-to-fine 的真实 API 报告、CSV、trace、哈希清单留在根目录，未改内容**；代码、实验目录和资产不动。

## 保留报告的位置

| 旧根目录文件 | 新位置（本目录内） |
|---|---|
| M1A_TEST_REPORT.md | [M1A_TEST_REPORT.md](M1A_TEST_REPORT.md) |
| M1B0_FINAL_REPORT.md | [M1B0_FINAL_REPORT.md](M1B0_FINAL_REPORT.md) |
| M1B1_FINAL_REPORT.md | [M1B1_FINAL_REPORT.md](M1B1_FINAL_REPORT.md) |
| M2A_FINAL_REPORT.md | [M2A_FINAL_REPORT.md](M2A_FINAL_REPORT.md) |
| M2B_FINAL_REPORT.md | [M2B_FINAL_REPORT.md](M2B_FINAL_REPORT.md) |
| M2B3_FINAL_REPORT.md | [M2B3_FINAL_REPORT.md](M2B3_FINAL_REPORT.md) |
| M3_1_ARCHITECTURE.md | [M3_1_ARCHITECTURE.md](M3_1_ARCHITECTURE.md) |
| M3_1_DEMO_GUIDE.md | [M3_1_DEMO_GUIDE.md](M3_1_DEMO_GUIDE.md) |
| M3_1_TEST_REPORT.md | [M3_1_TEST_REPORT.md](M3_1_TEST_REPORT.md) |
| M3_2_DATA_CONTRACT.md | [M3_2_DATA_CONTRACT.md](M3_2_DATA_CONTRACT.md) |
| M3_2_EXPERIMENT_REPORT.md | [M3_2_EXPERIMENT_REPORT.md](M3_2_EXPERIMENT_REPORT.md) |
| M3_2_PERFORMANCE_REPORT.md | [M3_2_PERFORMANCE_REPORT.md](M3_2_PERFORMANCE_REPORT.md) |
| M3_2_QUALITY_METRICS.md | [M3_2_QUALITY_METRICS.md](M3_2_QUALITY_METRICS.md) |

其中 10 份报告逐项 SHA256 与移动前一致；M1-A、M1-B1、M2-A 三份仅把 Markdown 链接前缀改为 `../` 以适应移动位置，逆向还原链接后正文逐值一致。部分早期运行图在此前已归档，本次不复制回项目。历史正文中的 `scripts/`、`assets/`、`runs/` 等路径仍按**项目根目录**解释。历史报告中的裸报告名按此表定位，未重写论文证据正文。

## 删除原位的文件

- `M3_INTERFACE_AUDIT.md`、`M3_2_AUDIT.md`：施工阶段的接口/状态审计；正式方法与实测结论由本目录的方法、测试和实验报告承接。
- `M3_1_IMPLEMENTATION_REPORT.md`、`M3_2_IMPLEMENTATION_REPORT.md`、`M3_2_COMPATIBILITY_REPORT.md`：重复的代码改动/兼容性流水；E9 on/off 对照、缓存、扰动、GT 关联、性能数字在保留的实验/质量/性能报告中仍可查。
- `ucode.elf`：驱动崩溃转储，不是 API 响应或重建结果。

备份位于 `D:\isaac\_archive\embodied_ai_root_20261125\root`；`BEFORE_FILES.csv` 为原始 SHA256，`ROOT_PLAN.csv` 为迁移/删除精确清单，`VERIFICATION.json` 为收尾核验。需要恢复时按原文件名复制回项目根，目标已有新文件时不要覆盖。

旧正文/历史源码注释中对已删除审计的引用可从该备份读取；它们不是当前扫描运行依赖。根目录文件数减少主要来自**归类整理而非删除研究证据**，不代表回收了同等磁盘空间。

下一步阅读：[论文与真实 API 资料入口](../docs/PROJECT_INDEX.md)。
