# Isaac Sim 6.2 `RtxCamera` + `CameraSensor` 本机实测报告（2026-11-13）
产物：`probes/probe_camera_sensor.py`（可复跑）、`probe_stdout.log`、`probe_result.json`（机读全量数值）。
复跑：`$env:OMNI_KIT_ACCEPT_EULA='YES'` → `D:\isaac\sim62\Scripts\python.exe D:\isaac\embodied_ai\probes\probe_camera_sensor.py`
结果：exit=0、0 error；脚本内 DONE 21.05 s，含 Kit 启动/关闭墙钟 44.1 s（两次 44.2/44.1）；`app.close()` 后无残留 Isaac python（只剩原有 OpenViking pid 4240/21104）。
场景：`Cube(sizes=0.6, positions=(0,0,0.3))` + `DomeLight.set_intensities(900)`，无地面；eye=(1.4,-1.4,1.2)→target=(0,0,0.3)，up=+Z。
## Q1 构造与 prim 路径 —— 可行
- `CameraSensor(cam, resolution=(240,320), annotators=["rgb","distance_to_image_plane","pointcloud"])` 构造成功（0.25 s）；`cam` 直接传 `RtxCamera` 对象 OK（签名 `path: str | RtxCamera`）。
- 相机 prim = `/World/RGBD_Camera`（就是传入路径，**无 `/Replicator` 包装**）。
- render product = `/Render/OmniverseKit/HydraTextures/camera_sensor_158515744406`（带 hash，别硬编码，用 `sensor.render_product.GetPath()`）。
- `sensor.annotators` = `['distance_to_image_plane','pointcloud','rgb']`（已排序，非传入序）；`sensor.resolution` = `(240, 320)` = (h,w)。
## Q2 get_data 返回（陷阱一：返回二元组）
`sensor.get_data(name)` → **`(wp.array | None, info: dict)`**，必须解包；当裸数组用会拿到 tuple。
- rgb `(240,320,3)` uint8 cuda:0 info `{}`；distance_to_image_plane `(240,320,1)` float32 info `{}`；pointcloud `(76800,3)` float32 info 含 pointInstance/pointNormals(76800,4)/pointRgb(76800,4)/pointSemantic + `resolution:(240,320)`。
- 三者都是 `warp._src.types.array`（`isinstance(x, wp.array)` True），`.numpy()` 可用、C-contiguous（pointcloud 出来是 float64）。
- 深度 76800/76800 全 finite：min=1.684107、max=1.822984、mean=1.751284 → **单位米**，无 inf/0。pointcloud 76800 行=H×W，100% 在立方体 AABB(+2 cm) 内，bbox min=(0.1878,-0.3,0.3915) max=(0.3,-0.1878,0.5531) → **世界系**。
## Q3 play 与 warm-up
- `app_utils.play(commit=True)` 存在（`def play(*, commit: bool | None = True)`），调用后 `is_playing()=True`。
- play → 三个 annotator 全出数：**各需 3 次 `app.update()`**（同帧到齐）；`has_data()` 第 1 次更新后仍 False、第 3 次才 True。
- play 前 `get_data("rgb")` → `(None, {})`（info 是空 dict，非 None）；前 2 次 update 同样；pointcloud warm-up 返回 `(None, {pointInstance: shape=(0,)...})` 而非 None 数组 —— **判空只看 `data is None`**。
- 可靠写法：`for _ in range(30): app.update(); d,_=s.get_data(n); if d is not None: break`（官方单测也是 20 次上限轮询）。
## Q4 位姿（命令 vs 读回）
- 命令 quat wxyz=`[0.776779, 0.500168, 0.207176, 0.321752]`；`get_world_poses()` 读回 quaternion **完全相同**，position=`[1.4,-1.4,1.2]`。
- `max|R_readback-R_command|=2.3e-8`、`|Δpos|max=4.8e-8` → `set_world_poses(positions=(1,3), orientations=(1,4) wxyz)` 世界系精确生效。
- 读回 R 的前向 `R@[0,0,-1]=[-0.643721,0.643721,-0.413820]`，与 `normalize(target-eye)` 夹角 **0.000002°**。
- 实测 eye→target = **2.174856 m**（任务书 2.289 m 与这组坐标不符，按 2.1749 用）。
## Q5 内参（陷阱二，最容易踩）
- `cam.camera.get_focal_lengths()`=`[24.]`；`cam.camera.get_apertures()`=`(h=[2.0955], v=[1.571625])`；`sensor.resolution=(240,320)`。
- `fx=fl/ha*W=3664.996`、`fy=fl/va*H=3664.996`、**fx/fy=1.000000000**（`CameraSensor.__init__` 调 `enforce_square_pixels(modes="horizontal")`，va 被改写为 `ha*H/W=1.571625`）→ 方像素，fx==fy。
- `cx=(W-1)/2=159.5`、`cy=(H-1)/2=119.5`；K=`[[3664.996,0,159.5],[0,3664.996,119.5],[0,0,1]]`。
- **`set_focal_lengths(24.0)` 在本机是 5° 长焦**：HFOV=2·atan(160/3665)=**5.00°**，整幅只看到近棱 ~0.11×0.16 m 一小块。原因：wrapper 写 attr ×10，而 aperture 用 USD 默认 20.955（mm 量级），两者不同标度 → fl/ha=11.45。
- 修法（实测验证）：两者都自设、都用米 —— `set_focal_lengths(0.024)` + `set_apertures(0.036, 0.027)` → 读回 `[0.024]/(0.036,0.027)`，`fx=fy=213.333`，**HFOV=73.74°**。FOV 只由 `fl/ha` 决定，`fx=fl/ha*W`。
## Q6 中心像素深度 vs 几何
- `depth[120,160]=1.709178 m`；中心 5×5（行 118–122、列 158–162，米）：
  `1.70927 1.70875 1.70875 1.70927 1.70978 / 1.70948 1.70897 1.70897 1.70948 1.70999 / 1.70969 1.70918 1.70918 1.70969 1.71020 / 1.70990 1.70939 1.70939 1.70990 1.71042 / 1.71011 1.70960 1.70960 1.71011 1.71063`
- 几何解析（读回位姿 + K 做 ray-AABB）：中心光轴在 `(0.3,-0.3,0.4929)` 命中近棱 **1.708816 m**；离轴 ±2 px 预测块 vs 实测块 `max|Δ|=8.8e-7 m` → 深度口径 = 沿光轴的 `-z_cam`（distance_to_image_plane），米制，位姿/K/像素中心约定自洽。
- 为什么不是 2.17：2.174856 m 是到立方体**中心**的距离，表面在它前面 0.47 m（中心射线正穿近棱，属刀口，±1 px 会切到面）。
- 中心 RGB=`[143,143,143]`（非黑）；全图 rgb min=25 max=149 mean=143.73。
## Q7 8 角点投影 —— 坐标系约定硬证据
- 公式 `u=fx·X_c/(-Z_c)+cx`、`v=fy·(-Y_c)/(-Z_c)+cy`，`(X_c,Y_c,Z_c)=R^T(p-eye)`；narrow 相机（fx=3665）8 点：
  `(-.3,-.3,0)→(-516.85,554.88)` `(-.3,-.3,.6)→(-598.74,-368.59)` `(-.3,.3,0)→(159.50,252.63)` `(-.3,.3,.6)→(159.50,-555.28)`
  `(.3,-.3,0)→(159.50,979.20)` `(.3,-.3,.6)→(159.50,-95.27)` `(.3,.3,0)→(835.85,554.88)` `(.3,.3,.6)→(917.74,-368.59)`
- 8 点全在 [0,320)×[0,240) 外；投影 bbox u=[-598.74,917.74] v=[-555.28,979.19]（1516×1534 px），实测深度有效区=整幅 [0,319]×[0,239] —— 一致（5° 视场远小于物体，四边全裁）。故这组只能证明"画面全是物体"，K 另证：
- 广角（fx=213.333）同 8 点投影 bbox u=[115.4,203.6] v=[80.2,169.5]，实测深度有效 bbox u=[116,203] v=[81,169] → **误差 ≤1.4 px**（5944/76800 命中，余为背景 inf）。结论：u 向右、v 向下、cx/cy=(W-1)/2 与 (H-1)/2、深度沿 -z_cam、位姿为 USD 相机系（+X 右 +Y 上 -Z 前，前向=`R@[0,0,-1]`），角点用世界系直接喂。
## Q8 告警与耗时
- error 0 条。相关 warning：
  `Disabled post anti-aliasing for low-resolution CameraSensor render product '...' at resolution (240, 320). RTX post-AA/DLSS requires input dimensions of at least 300 pixels ...`（<300 必触发，两相机各一）
  `[omni.rtx] DLSS increasing input dimensions: Render resolution of (160, 120) is below minimal input resolution of 300.`；`[omni.syntheticdata.plugin] SdRenderVarPtr missing valid input renderVar DistanceToImagePlaneSDbuff`；`[omni.fabric.plugin] attribute deviceIds not found`
- 非相机相关：`pxr.Semantics is deprecated`、`No material configuration file`、`carb.omniclient ... rejecting empty URL`、`omni.hydratexture.plugin was already released`；stderr 仅 `Possible version incompatibility ... carb::ujitso::IFactory v0.3 against v0.2`。均不影响取数。耗时：脚本内 21.05 s 到 DONE（含 ~14 s Kit 启动），PowerShell 墙钟 44.1 s（含 shutdown）。
## 可直接复用的最小片段
```python
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})          # 之后才能 import omni/isaacsim
import numpy as np
import isaacsim.core.experimental.utils.app as app_utils
from isaacsim.core.experimental.objects import Cube, DomeLight
from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor
Cube("/World/Cube", sizes=0.6, positions=np.array([[0, 0, 0.3]]))
DomeLight("/World/Dome").set_intensities(900)
cam = RtxCamera("/World/RGBD_Camera", tick_rate=30.0)
cam.camera.set_focal_lengths(0.024)                                    # 单位=米，24mm；别写 24.0
cam.camera.set_apertures(horizontal_apertures=0.036, vertical_apertures=0.027)
cam.camera.set_clipping_ranges(0.01, 1000.0)
cam.set_world_poses(positions=np.array([[1.4, -1.4, 1.2]]),
                    orientations=np.array([[0.776779, 0.500168, 0.207176, 0.321752]]))  # wxyz
s = CameraSensor(cam, resolution=(240, 320),
                 annotators=["rgb", "distance_to_image_plane", "pointcloud"])
app_utils.play(commit=True)
H, W = s.resolution
for _ in range(30):                                # warm-up：约 3 次 update 出数
    app.update()
    rgb, _ = s.get_data("rgb")                     # (H,W,3) uint8
    dep, _ = s.get_data("distance_to_image_plane") # (H,W,1) float32, 米, 沿光轴
    if rgb is not None and dep is not None:
        break
depth = dep.numpy()[..., 0]
fl = float(cam.camera.get_focal_lengths().numpy().reshape(-1)[0])
ha, va = [float(a.numpy().reshape(-1)[0]) for a in cam.camera.get_apertures()]
fx, fy, cx, cy = fl / ha * W, fl / va * H, (W - 1) / 2, (H - 1) / 2
app.close()
```
