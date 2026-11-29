# M2-B.2 进度与未达标说明（2026-11-14）

## 1. 已完成的三份审计

| 审计 | 文件 | 核心结论 |
|---|---|---|
| 逐帧链路 | `reports/M2B2_PER_FRAME_AUDIT.md` | 331,517 个 target 点无损进入 PLY/世界系/累加；唯一丢点是 5 cm 近裁剪 64,691 像素，且这些像素反投影后 100% 落在 GT 上 |
| GT 可见性 | `reports/M2B2_GT_VISIBILITY_AUDIT.md` | GT 可见并集 19,502/50,000=39.00%（eval 口径）；geom 41.11%；61.03% 与 39% 分母不同，不矛盾；支撑架遮挡仅 0.08% |
| NBV 偏置 | `reports/NBV_SELECTION_AUDIT.md` | 12 轮候选 100% 瞄准 t0（frontier 全域质心）；机头 x>0.70 的 17.49% 面积三口径全 0；左舷只站 2 次；相机—表面净空最小 1.75 mm；iter_06 贴面拍黑 |

分析数据：`runs/m2b2_audit/per_frame_audit.json`、`gt_visibility.json`、`nbv_selection.json`、`gt_visibility.png`、`gt_missing.png`、`per_view_first_return.png`。

## 2. 已做的针对性修复

- `m2b/nbv/view_pool.py`：
  - 候选池改为 `(target, family)` 双轮转；此前只按 family 轮转，target 0 可吃满 60 槽。
  - 增加当前 target map 的 bbox 极值目标；端点目标在线生成，不读 GT。
- `m2b/nbv/feasibility.py`：新增相机到 target surface 的 `camera_clearance` 硬约束（0.12 m），拒绝贴面视角。
- `scripts/run_m2b1_scan.py`：
  - 每轮优先选择“当前使用次数最少”的 target cluster；在覆盖约束内取最高分。
  - 采集后刷新相机；保存 semantic mask、Depth.png、intrinsics、相机系点云。
- 回归：**145/145 单测 OK**（`runs/unit_tests_m2b2_fix3.log`）。

## 3. 重跑结果（均为独立 run，不覆盖历史）

| 实验 | run | 决策 | GT visible (eval) | GT covered 5 mm | 底部 visible (eval) | 底部 covered |
|---|---|---:|---:|---:|---:|---:|
| 原 M2-B.1 | `runs/m2b1_canonical_20261113_231016` | 12 | **39.00%** | — | — | — |
| 修复 12 | `runs/m2b2_div12_20261114_162823` | 12 | **38.64%** | 66.23% | 9.83% | 53.93% |
| 修复 24 | `runs/m2b2_div24_20261114_163408` | 24 | **42.75%** | 70.32% | 21.79% | 62.63% |
| 侧向配额 8 | `runs/m2b2_side8_20261114_164438` | 8 | **34.89%** | 64.85% | 12.47% | 53.43% |
| standoff 0.90 8 | `runs/m2b2_standoff8_20261114_165018` | 8 | **32.52%** | 50.45% | 11.71% | 37.13% |
| overview 8 | `runs/m2b2_overview8_20261114_170010` | 8 | **34.89%** | 64.79% | 12.47% | 53.27% |
| 强制 overview 8 | `runs/m2b2_forced8_20261114_170645` | 8 | **26.95%** | 44.63% | 3.50% | 39.18% |
| 机身分段 4 | `runs/m2b2_section4b_20261114_172953` | 4 | **未选中/不可达** | — | — | — |

- 24 决策的 visible completeness 5 mm = 97.83%；GT accuracy 尚未完成同一脚本汇总。
- **未达到 50% 总覆盖、60% 底部可见覆盖的验收目标**。不能把 `covered 5 mm` 当作 visible coverage；`covered` 里有穿墙点，审计已量化。

## 4. 根因判断（证据充分，不是猜测）

1. **NBV 瞄准集合仍太窄**：双轮转和 target 配额只让候选覆盖更多 cluster，但真正可见的表面仍集中在左侧；机头/机尾/顶部/腹面需要**绕到目标端外侧回看**，不是调 cluster 配额能解决。
2. **端点候选的相机 framing 仍会贴面**：端点 target 位于当前地图极值，standoff 0.55 m 对 S=3 的大机头仍会填满画面；iter_00 近距遮挡和 iter_06 贴面属于同一类几何问题，单靠 0.12 m 相机净空不足，必须同时约束**相机—目标距离、入射角、目标端外侧站位**。
3. **近裁剪 5 cm 仍需处理**：64,691 像素全部落在 GT 上，说明是真实近表面；但其中大量是机械臂/支架/贴面场景，不能简单把 min_depth 降到 1 cm。
4. **visible 39% 的天花板**：审计给出正面向+视锥上限 57.61%；要 50% 必须覆盖机头/机尾/两侧/腹面，现有 24 轮仍未做到，需重设计候选几何而不是继续加预算。

## 5. 下一步（未执行）

1. 把候选生成从“cluster 中心 + 固定 standoff”改成**端外侧半球扫掠**：对每个端点/侧向簇，先算相机站位必须落在目标外侧，再检查距离、入射角、遮挡和净空。
2. 给 NBV 增加**外侧站位可行性**：相机点必须在 target bbox 外侧、到表面 ≥0.25 m；把 `planned/executed` 位姿误差纳入选前检查。
3. 单独处理 near-clip：保存相机系点云后，区分“真实表面近裁剪”和“机器人/支架误标 target”；对前者降低 min_depth，对后者用语义剔除。
4. 完成 12/24 等预算 A/B、Open3D 单帧/累计/新增高亮、最终报告；当前 24 结果只能作为**未达标基线**。
