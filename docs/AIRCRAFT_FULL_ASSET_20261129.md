# 完整飞机物体（aircraft_full）：资产来源、帧契约与接入点

日期：2026-11-29
状态：资产与注册已落地，**尚未跑任何 episode**（何时开跑由用户安排）。

## 1. 为什么加这个物体

用户 2026-11-29 拍板（原话）：「加一个整个飞机的，需要你直接去下载开源的资产，这样先两个物体对比，一个飞机机身，一个完整的飞机就行」。

在此之前 M5 实验只有三类物体：

| 物体 | GT 网格 | 规模 | 问题 |
|---|---|---|---|
| `aircraft_s3` | `assets/aircraft_fuselage_s3_gt.obj` | S=3 机身，单一体 | 只有机身，没有机翼/尾翼/螺旋桨，薄壁与多部件自遮挡都测不到 |
| `mug` | `assets/m5_generic/mug_gt.obj` | 4,638 字节 | 程序化圆柱+方块，`make_m5_generic_scenes.py` 自述 "geometry is deliberately simple" |
| `chair` | `assets/m5_generic/chair_gt.obj` | 3,149 字节 | 同上，纯 AABB 拼装 |

mug/chair 的分母小、几何平凡，上面得出的差异（例如 chair 上 0.9371→0.6789）不足以支撑"harness 在真实物体上有效"的结论。完整飞机提供**薄壁 + 多部件 + 1.7 m 尺度 + 大量自遮挡与内腔视角盲区**，且 GT 是真实 CAD 曲面而非方块，正好补上这个缺口。按用户要求只增加这一个物体（两个物体对比：机身 vs 整机），不再扩大物体清单。

## 2. 资产来源与许可

- 仓库：<https://github.com/nasa/NASA-3D-Resources>（NASA 官方 3D 资源库）
- commit：`11ebb4ee043715aefbba6aeec8a61746fad67fa7`（2025-06-03）
- 取件路径：`3D Models/X-57/X-57.glb`、`3D Models/X-57/X-57.vsp3`
- 本地副本：`assets/aircraft_full/source/X-57.glb`（12.69 MB）、`assets/aircraft_full/source/X-57.vsp3`（4.47 MB）
- 取件方式（GitHub API 匿名访问会 403 限流，raw 可用）：

```powershell
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/nasa/NASA-3D-Resources.git D:\isaac\_scratch_assets\nasa3d
git -C D:\isaac\_scratch_assets\nasa3d sparse-checkout set "3D Models/X-57"
git -C D:\isaac\_scratch_assets\nasa3d checkout
```

- 许可：NASA 3D Resources 属美国政府作品，按 [NASA Media Usage Guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/) 提供，公有领域、可自由使用；该仓库根目录没有单独的 LICENSE 文件，引用时按 NASA 指南标注来源即可。文档与论文里应写明 "NASA X-57 Maxwell, NASA 3D Resources"。

X-57 Maxwell 是 NASA 的纯电动实验机（14 电机分布式推进、高展弦比机翼）。选它而不是同仓其他件的原因：整机拓扑完整、翼展/机身比例极端（薄翼尖 + 细长机身），对"候选视角覆盖薄壁"是真实压力测试；同仓 `Global Hawk.glb` 只有 37,120 面（细节不足），`3D Printing/SOFIA/*.stl` 是 8 件散装零件（含真实空腔，但需人工装配，不适合当第一版 GT）。

## 3. 三支脚本与复现命令

`assets/` 与 `*.obj/*.usd/*.glb` 都在 `.gitignore` 内，资产本身不入库；**复现只依赖下面三支被跟踪的脚本 + 上面的源文件**。

```powershell
# 1) 解 Draco、join 成单一网格，同时导出全分辨率与抽稀两份（同一坐标系）
$env:AIRCRAFT_TARGET_TRIS='600000'
& "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe" --background --factory-startup `
    --python scripts\prepare_aircraft_full_asset.py
# 产物：D:\isaac\_scratch_assets\aircraft_full_orig_raw.obj（1,369,522 tris）
#       D:\isaac\_scratch_assets\aircraft_full_dec_raw.obj（600,000 tris）

# 2) 在 trimesh 里定帧：全分辨率定 frame，抽稀版复用同一变换
& D:\isaac\sim62\Scripts\python.exe scripts\normalise_aircraft_asset.py `
    --input D:\isaac\_scratch_assets\aircraft_full_orig_raw.obj `
    --output D:\isaac\_scratch_assets\aircraft_full_orig.obj `
    --save-frame D:\isaac\_scratch_assets\aircraft_frame.json
& D:\isaac\sim62\Scripts\python.exe scripts\normalise_aircraft_asset.py `
    --input D:\isaac\_scratch_assets\aircraft_full_dec_raw.obj `
    --output assets\aircraft_full\processed\aircraft_full.obj `
    --frame-from D:\isaac\_scratch_assets\aircraft_frame.json

# 3) 生成 USD 场景（目标 + 两个支架）
& D:\isaac\sim62\Scripts\python.exe scripts\make_aircraft_full_scene.py
```

两条硬规则：

1. **帧只在 `normalise_aircraft_asset.py` 里定**。`bpy.ops.wm.obj_export` 没有 `export_up_axis` 参数（传了报 `TypeError`），其默认轴变换会把 1.70 m 翼展搬到别的轴并压成 1.546 m。Blender 只负责解 Draco 与 join，朝向/尺度/居中一律在 trimesh 里做。
2. **抽稀版必须复用全分辨率的 frame**。早期把两份网格各自归一化再比距离，得到 p50 13 mm 的"误差"，其实是两个不同坐标系的假象。

## 4. 帧契约与实测数值

`normalise_aircraft_asset.py` 的规则：最小延展轴当 +Z（上）、水平较大轴当 +Y（翼展）、按 `--span` 等比缩放、XY 居中、最低点 z=0。

| 项 | 数值 |
|---|---|
| 目标翼展 | 1.70 m |
| 全分辨率网格延展 | 1.3107 × 1.7000 × 0.4748 m |
| 提交的 600 k 网格延展 | **1.3101 × 1.6917 × 0.4748 m** |
| 网格底面 | z = 0.0000，XY 中心 (0, 0) |
| 支架 | 两个鞍座：底座 0.34 × 0.34 × 0.02 m，柱 0.09 m 见方，接触垫 0.16 × 0.16 × 0.03 m |

### 抽稀档位的选择（实测，不是拍脑袋）

| 目标面数 | 翼展（raw 432.58 →） | 损失 | 结论 |
|---|---|---|---|
| 200,000 | 393.48 | **9.0 %** | 不可用：翼尖薄壳被 collapse 吃掉 |
| 600,000 | 430.47 | 0.49 % | 采用 |

同一 frame 下的网格偏差（各采样 60,000 点，`trimesh.proximity.closest_point`）：

| 方向 | p50 | p95 | p99 | max |
|---|---|---|---|---|
| dec → orig | 0.00 mm | 0.01 mm | 0.06 mm | 0.57 mm |
| orig → dec | 0.00 mm | 0.03 mm | **1.32 mm** | 17.12 mm |

orig→dec 的尾部（17.12 mm）只落在被削掉的翼尖上，与 0.49 % 翼展损失一致。相对 20 mm 的评测容差，600 k 档的几何损失可以忽略，因此 **GT 用这份 600 k 网格**，而不是全分辨率件（后者 50 MB，每次评测都要重新加载）。

外观（四视图，点云着色渲染，非 Isaac 截图）：`docs/figures/aircraft_full_views_20261129.png`；单张立体视图 `docs/figures/aircraft_full_iso_20261129.png`。两张图由 `_scratch` 里的临时渲染脚本从 `aircraft_full.obj` 采样生成，不入库（`.gitignore` 忽略 `*.png`）。

## 5. 场景与 GT 必须是同一个网格

`assets/aircraft_full/aircraft_full_scene.usd`（4.53 MB，`upAxis=Z`，`metersPerUnit=1`）：

- `/World/Target/Aircraft`：334,095 顶点 / 1,800,000 索引（= 600,000 三角形），extent z 0.450→0.925
- `/World/SupportStands/Stand_Nose`：x = +0.52 m，接触垫顶面 z = 0.450 m（碰到机身最低蒙皮）
- `/World/SupportStands/Stand_Aft`：x = −0.36 m，接触垫顶面 z = 0.570 m（该站位机腹比机头高 12 cm）
- 无碰撞体、无纹理、无 SemanticsAPI —— 与 `aircraft_fuselage_s3.usd` / `make_m5_generic_scenes.py` 的现有约定一致。目标语义靠 prim 路径里的 `Target`/`Aircraft` 命中 `isaac_sim.TARGET_SEMANTIC_LABELS`（角色词表，不是物体类名）。净空与安全判定走体素地图，不走 PhysX 场景查询，所以缺碰撞体不改变行为。

**决策**：场景网格与离线 GT 是同一个 OBJ，GT lift = 0.45 = 机身最低蒙皮高度（与 S=3 机身同高）。早期版本用过"60 k 渲染网格 + 200 k GT"，同点云对两者的距离差到 83 mm，远超 20 mm 容差——那是"相机看 A、指标评 B"的结构性错误，不能靠调阈值掩盖。

## 6. 接入点（四处注册，缺一处 run 就不可评或不可跑）

| 文件 | 内容 |
|---|---|
| `scripts/evaluate_budget_curve.py` | `GT_REGISTRY["aircraft_full"] = ("assets/aircraft_full/processed/aircraft_full.obj", 0.45)`；`evaluate_clouds.py` 从这里 import |
| `scripts/evaluate_m5_scan_experiment.py` | `GT_REGISTRY["aircraft_full"] = {"gt": ..., "lift": 0.45}` |
| `scripts/run_m4_2_live_scan.py` | `_TARGET_PHRASES["aircraft_full"] = "the complete aircraft on the stand"`；D 臂 `run_direct_scan.py` 复用这张表 |
| `scripts/run_round2_queue.py` | `SCENES["aircraft_full"] = assets/aircraft_full/aircraft_full_scene.usd` |

D 臂入口已核对：`run_direct_scan.py` 有 `--object-id`（:163）且用 `args.scene_usd`（:205），队列显式传 `--scene-usd`，无需改动。

## 7. 验证

`tests/test_m5_aircraft_full_object.py`（8 项，2026-11-29 全绿）守四件事：

1. 资产文件存在，GT 网格 600 k 面、延展 = 上面 pinned 的数值、底面 z=0、XY 居中；
2. 场景把同一网格架在两个支架上（`/World/Target/Aircraft` extent 底面 == 0.45 == 最低那个接触垫的顶面，底座落在 z = 0），`upAxis=Z`、`metersPerUnit=1`（`pxr` 不可用时 skip）；
3. 两个 GT 注册表路径与 lift 一致，`_TARGET_PHRASES` 存在且不含 "fuselage"；
4. `queue.SCENES` 与 `budget.GT_REGISTRY` 的键集合完全相等——防止"注册了物体但队列里没有场景"或反之。

## 8. 已知限制

- **尚未跑过任何 episode**：本文只证明资产、帧、注册与测试一致；harness 在这个物体上的真实表现未知。
- 机腹离地 0.45 m、机顶 0.925 m。相机工作距离 0.45–0.90 m，看机腹时底盘与支架、地面是否冲突未真机验证；支架只占机身中线，机翼与短舱下方是空的。
- 网格是单一 joined 体，没有部件语义（机翼/机身/尾翼分不开），所以不能做"按部件覆盖率"分析；要做需要另外拆件。
- 无碰撞体：若将来把安全判定改成 PhysX 场景查询，必须同步给该网格加 collider，否则相机会穿过机身。
- `X-57.vsp3` 只作溯源保留，流水线没有用它；重建只依赖 `.glb`。
