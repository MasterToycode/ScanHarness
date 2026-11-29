# M2-B：旧 ScanMap / score_views → 新 VoxelMap / score_views 移植说明

本文件记录 `D:\embodied-scanning\aircraft_scan\scanmap.py`（下称旧 `ScanMap`）与
`perception.py::Perception.score_views`（下称旧 `P.score_views`）到
`m2b/mapping/voxel_map.py`、`m2b/nbv/scoring.py` 的公式、坐标与口径差异。
旧项目只读复用，本目录不 import 旧代码。

## 1. 位姿与坐标系

| 项目 | 旧实现 | 新实现 |
|---|---|---|
| 位姿数组 | `pose_matrix` 是 SAPIEN `get_model_matrix()` 排布：`R` 的列 = 相机轴在世界中的方向，`t` = 光心世界坐标 | `T_world_from_camera_optical = [[R, t], [0, 1]]`，语义明确为 **optical → world** |
| 相机轴 | SAPIEN 相机轴经 `from_sapien_camera()` 换成 OpenCV 口径：`R_cv = R_m @ diag(1, -1, -1)` | 不再需要换轴；`R` 直接是 optical 轴：`+X 右 / +Y 下 / +Z 前` |
| 世界点 | `p_w = R p_cam + t` | 同左 |
| 相机系点 | `p_cam = R^T (p_w - t)` | 同左；`score_views` 用 `(cells - t) @ R` |
| 像素坐标 | `u` 右、`v` 下；旧 `Perception.update` 因 SAPIEN 缓冲翻转用 `cy_row = (H - 0.5) - cy`，`scanmap.update` 本身没有翻 | 直接用 `K` 的标准 `cx/cy`；`rgbd_recon` 约定像素中心在整数坐标，`cx=(W-1)/2`、`cy=(H-1)/2`（实际相机 K 由 `camera.py` 读出） |

新代码不接收“世界→相机矩阵”。旧 `CONTRACT.md` 第 3 节文字写的是“世界→相机矩阵”，
但旧 `scanmap.py` 的实现实际接收的是相机→世界 `[R|t]`；本次按任务书和新
`rgbd_recon` 的 `camera_optical -> world` 口径实现，并在 docstring / 测试里写死。
调用方若手里是 `Transform`，传 `T.matrix()` 即可。

## 2. 深度与反投影

新深度定义：**`distance_to_image_plane`**，单位米，即光轴方向 `Z`（不是射线长度）。

```
Z = depth[v, u]
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
p_world = R @ (X, Y, Z) + t
```

旧 `scanmap.update` 的反投影公式相同；旧 `Perception.update` 的像素射线也相同，
只是多了上面提到的行翻转。新实现只对 `finite & >0 & depth_min <= Z <= depth_max`
的像素写 surface；无效像素只留下 unknown，不会生成 surface。旧 `ScanMap` 只筛
`finite & >0`，深度窗在 `Perception` 层另做；新 `MapSpec` 把窗口放进 `update`，
因此 map 本身不会把窗口外的深度写成 surface。

## 3. 自由空间采样：新实现修掉的近似

旧 `scanmap.update`：

```
ray = ((u - cx) / fx, (v - cy) / fy, 1)
dw  = R @ ray                 # 未归一化世界位移
dw /= ||dw||                  # 单位世界方向
tt  = near + (Z - near) * (k + 0.5) / N_free
pos = eye + dw * tt
```

`Z` 是光轴深度，但 `tt` 被当成沿单位方向的**欧氏距离**用，所以射线边缘像素的 free
端点会比真实表面近一截（边缘 `||ray|| > 1` 时差得最多）。新实现改为：

```
ray_len = ||ray||
range   = Z * ray_len                      # 光心到表面点的欧氏距离
dir     = R @ (ray / ray_len)              # 单位世界方向
tt      = near + (range - near) * (k + 0.5) / N_free
pos     = eye + dir * tt
```

其余不变：只把 `UNKNOWN` 升级为 `FREE`，surface 不会被 free 覆盖；`free_stride`
仍然只用于 free 采样，surface 使用全部有效像素。旧实现取 `d_img[::ss, ::ss]`
后再偏移 `ss//2` 个像素（`ss=4` 时取第 2、6、10… 列），新实现直接取
`valid[::ss, ::ss]`（第 0、4、8… 列）；两者都是 1/16 抽样，只是网格相位不同。
默认 `N_free = 10`、`near = 0.05 m`、`free_stride = 4`，与旧 `MapSpec` 一致。

## 4. 26 方向与 done / frontier

与旧 `ScanMap` 逐项相同：

- `DIR26`：`(i,j,k) ∈ {-1,0,1}^3 \ {0}` 的 26 个单位方向，字典序固定；
- 每个 surface 体素的方向计数 = `voxel_center -> 光心` 单位向量量化到 `argmax(dot(DIR))`；
- `min_dirs` 个方向、两两夹角 `> min_angle_deg` 才算 `done`；
- `frontier = SURFACE & !done`；
- `estimated_coverage = n_done / n_surface`，空图返回 `0.0`。

新实现用 `uint32` 位掩码 + 预计算 `compat_bits`，与旧实现同一套逻辑；`min_angle_deg`
小于 45° 时 26 邻域任意两个不同方向都满足阈值，走 `popcount >= min_dirs` 快路径
（旧代码同样有 `_compat_all` 快路径）。默认 `min_dirs=2`、`min_angle=35°` 走快路径，
是严格的两两夹角判定；只有把 `min_dirs` 调到 3 以上且 `min_angle_deg` 调到 45° 以上
时，才会走旧实现的慢路径——它只检查“每个已选方向周围有足够的兼容邻居”，是两两
clique 的必要条件而非充分条件，可能把 `done` 判多。该限制与旧 `ScanMap` 一致，
本移植没有擅自改变默认行为。

语义差异只有一处：旧 `ScanMap` 只写自己的 `done`，而旧 `Perception` 用私有的
`_discovered & ~_valid`（`min_dirs=1` 的 map，再按像素级工作窗改写 `done`）定义
frontier；新 `VoxelMap` 直接把“方向覆盖”作为唯一 frontier 口径，和旧
`ScanMap`/`CONTRACT.md` 第 3 节一致。如果以后要复刻 `Perception` 的
“发现 / 合格观测”双集合，应在 map 外另建位图，不要污染三态语义。

## 5. `score_views` 差异

新接口：

```python
score_views(map, camera_poses_world_optical, fov_deg, width, height, *,
            min_depth_m=0.05, max_depth_m=20.0,
            max_incidence_deg=75.0, max_cells=None, seed=0)
```

每个候选的分数 = 同时满足以下条件的 frontier 体素数：

1. **视锥**：`pc = (p_w - eye) @ R`，`z = pc[2] > near`，`u = fx x/z + cx`、
   `v = fy y/z + cy` 落在 `[0,W) × [0,H)`；
2. **深度窗**：`min_depth_m <= z <= max_depth_m`（`z` 是光轴深度，与 map 的深度定义一致）；
3. **方向信息量**：把候选方向（`voxel -> eye` 量化到 26 格）并入该体素已有的
   `dirs` 掩码，再用 `_done_from_masks` 检查是否达到 `min_dirs` 个两两夹角
   `> min_angle_deg` 的方向。只有“这一帧后确实会变成 `done`”的体素才计分，
   所以分数严格等于预测的前沿减少量。默认 `min_dirs=2` 时，它与“候选方向与
   所有已记录方向的夹角都 `> min_angle_deg`”等价；`min_dirs>2` 时不会把
   “只补了一个方向、还差一个”的体素算进去（旧 `ScanMap` 的兼容性计数在
   `min_dirs>2` 时存在这个提前计数问题）；
4. **入射角**：`cos_inc = dot(n_out, (eye - voxel)/dist) >= cos(max_incidence_deg)`；
5. **遮挡**：从 `eye` 到体素中心按 `res` 步进，只查地图已有 `SURFACE`，命中则淘汰。

与旧实现的具体差异：

| 项 | 旧 `ScanMap.score_views` | 旧 `P.score_views` | 新实现 |
|---|---|---|---|
| frontier 集合 | `SURFACE & !done` | `_discovered & ~_valid` | `SURFACE & !done` |
| 视锥 | 有 | 有 | 有 |
| 深度窗 | 无 | 有（`standoff_min/max`） | 有，参数显式传入 |
| 入射角 | 无 | 有（KDTree 局部 PCA 法线 + FREE 定向） | 有（26 邻域 PCA 法线 + 观测方向定向） |
| 遮挡 | 有 | 有 | 有，同一 `res` 步进与 `floor((dist-1.5res)/res)` 口径 |
| 主点 | `cx=W/2, cy=H/2` | 同左 | `cx=(W-1)/2, cy=(H-1)/2`（`rgbd_recon` 约定） |
| 视场 | 竖直 `fov_deg`，方形像素 `fx=fy` | 同左 | 同左；`fy=(H/2)/tan(fov/2)` |
| 预筛 | 无 | KDTree `query_ball_point(eye, 1.35 m)` | 无 1.35 m 球；对全部 frontier 做视锥/深度/方向筛选 |
| `max_cells` | 无 | 有，默认 6000 | 可选，`None` = 不抽样；抽样在入射角筛选之后、遮挡步进之前 |
| 随机性 | 无 | `rng=default_rng(0)`，每个候选依次抽样 | `rng=default_rng(seed)`，同一 seed 可复现 |

法线差异值得单独说明：

- 旧 `P.frontier_normals` 用全局 KDTree 取 18 近邻做 PCA，`_orient_normals_outward`
  再沿 ±n 各探 1.25·res 看哪侧 FREE 更多；
- 新实现只用体素 26 邻域的 `SURFACE` 中心做 PCA，符号优先用**已记录的观测方向**
  （`dirs` 位掩码里方向向量之和，指向当时相机所在的自由侧）定，只有没有观测方向时
  才退回 6 邻域 FREE 侧；邻域点太少或协方差退化时直接用定向提示作为法线。
  这样不依赖 `free_stride` 的稀疏 free 采样，也不引入 KDTree/SciPy。

遮挡步进上限仍是 `200` 步；超过 `200·res` 的射线只检查前 200 步（与旧实现一致）。
`max_cells` 抽样返回的是“抽样后子集上的原始计数”，不做按比例放大；旧
`P.score_views` 同样不放大。

## 6. 数值/默认值对照

| 参数 | 旧默认 | 新默认 |
|---|---|---|
| `res` | 0.04 m | 0.04 m |
| `min_dirs` | 2 | 2 |
| `min_angle_deg` | 35 | 35 |
| `pad` | 0.5 m | 0.5 m |
| `near` | 0.05 m | 0.05 m |
| `free_stride` | 4 | 4 |
| `N_free` | 10（契约 8~16） | 10（`MapSpec.n_free_samples`） |
| 深度窗（map 写入） | `finite & >0` | `finite & >0 & [depth_min_m, depth_max_m]`，默认 0.05–20 m |
| `score_views` 深度窗 | 无 | 默认 0.05–20 m（调用方应按实际扫描仪 standoff 传） |
| `score_views` 入射角 | 无 | 默认 75°（旧 `ScannerSpec` 为 60°，调用方应显式传） |
| 默认 bounds | 旧项目专用盒 `[-2.5,-5.5,0]..[2.5,5.5,3]` | 保留同一 fallback；**生产调用应显式传 bounds**，它不是真值，只是工作盒 |

## 7. 数据边界

`VoxelMap.update` 的入参只有 `depth_m / T_world_from_camera_optical / K`；
`score_views` 的入参只有 map、候选位姿、FOV/图像尺寸和打分窗参数。新模块没有
GT 网格、GT 探针点、真实覆盖率、实例分割或语义标签的入口；`tests/test_m2b_map.py`
用 `inspect.signature` 和 AST import 检查把这条边界钉住。
