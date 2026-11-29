# 独立 Open3D 实时点云查看器

扫描主进程（Isaac Sim Kit 进程）按帧把点云写到 `runs/live_cloud/latest_cloud.npz`，
另一个普通 Python 进程 `scripts/live_cloud_viewer.py` 常驻 Open3D 窗口盯着这个文件并
原地重绘。窗口、键盘、截图全部在查看器进程里，Isaac 进程只负责写文件。

## 为什么独立进程

- Isaac 6.2 原生 `UsdGeom.Points` 的逐点颜色不可靠（整块色/丢色），M2-A.2 已实测。
- Open3D 需要自己的 GL 上下文，塞进 Kit 进程会抢窗口与渲染循环。
- 查看器崩溃/被关掉不影响扫描；Isaac 崩了查看器也只是停在最后一帧并显示等待提示。

## 文件契约 `latest_cloud.npz`

| 字段 | dtype / shape | 含义 |
| --- | --- | --- |
| `points` | `float32` `(N,3)` | 世界坐标，单位 m |
| `colors_rgb` | `uint8` `(N,3)` | 逐点真实 RGB，不是单一色块 |
| `colors_depth` | `uint8` `(N,3)` | 深度伪彩，由发布方生成（查看器不做映射） |
| `colors_normal` | `uint8` `(N,3)` | 法向编码 `(n*0.5+0.5)*255` |
| `frame_id` | `int64` 标量 | 单调递增帧号，仅用于展示与对账 |
| `timestamp` | `float64` 标量 | Unix 秒 |
| `view_id` | `str` 标量 | 视角名，例如 `view_000_left` |
| `mode` | `str` 标量 | 建议显示模式：`rgb` / `depth` / `normal` |

`N == 0` 合法（尚未采到点的帧），查看器只更新标题不绘制。

## 原子发布规则

发布方**永远不直接写目标文件**：

1. 写 `latest_cloud.npz.tmp`（`np.savez(文件对象, ...)`，不要让 NumPy 自己补 `.npz`）；
2. `os.replace(tmp, latest_cloud.npz)`——同卷原子替换；
3. Windows 上如果查看器恰好还开着旧文件，`os.replace` 抛 `PermissionError`，重试
   （`retries=50 × 20 ms`）即可。

查看器侧对应约束：`np.load(...)` 读数组后立刻关闭文件（`with np.load(...)` 块内取完），
否则 Windows 会一直挡住发布方的替换。`scripts/publish_live_cloud.py` 的
`write_npz_atomic()` 与 `scripts/live_cloud_viewer.py` 的 `load_live_cloud()` 就是这一对。

## 查看器用法

```powershell
# 常驻窗口（默认监听 D:\isaac\embodied_ai\runs\live_cloud）
& D:\isaac\sim62\Scripts\python.exe scripts\live_cloud_viewer.py

# 指定目录
& D:\isaac\sim62\Scripts\python.exe scripts\live_cloud_viewer.py --dir runs\live_cloud_test

# 无窗口验证：跑 3 帧后退出，输出三帧拼图
& D:\isaac\sim62\Scripts\python.exe scripts\live_cloud_viewer.py --dir runs\live_cloud_test `
    --headless --follow-mode --poll-interval 0.05 `
    --strip runs\live_cloud_viewer_test.png --screenshot runs\live_cloud_viewer_last_frame.png `
    --exit-after-frames 3 --duration 45
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--dir` | `runs/live_cloud` | 监听目录，固定读其中的 `latest_cloud.npz` |
| `--headless` | 关 | 隐藏窗口，仍需要 GL 上下文（`visible=False` 建窗） |
| `--screenshot` | 无 | 每次重绘都覆盖写这张图（最终=最后一帧） |
| `--strip` | 无 | 退出时把本次所有帧拼成带标签的横排图（需要 Pillow） |
| `--exit-after-frames` | 0 | 收到 N 帧后退出；0=不退出 |
| `--duration` | 交互 0 / headless 20 | 最长运行秒数 |
| `--poll-interval` | 0.1 | 轮询周期（秒） |
| `--follow-mode` | 关 | 每帧都采用文件里的 `mode`；默认只有第一帧采用 |
| `--point-size` | 2.0 | Open3D 点大小 |
| `--zoom` | 0.5 | 取景后的缩放，数字越小越近 |
| `--width` / `--height` | 1280×720 | 窗口/截图尺寸 |

键盘：`1` RGB、`2` Depth、`3` Normal、`R` 重置视角（回到取景+`--zoom`）、`Q`/`Esc` 退出。

## 轮询语义

- 变更检测用 `(st_mtime_ns, st_size)`，不解析文件内容；发布方原子替换保证读不到半截文件。
- 第一帧采用文件里的 `mode`；之后键盘优先。想让发布方每帧控制颜色就加 `--follow-mode`。
- 文件不存在：标题显示 `waiting for latest_cloud.npz | <目录>`，控制台提示一次，**不崩溃**。
- 坏帧（缺字段/形状不对/NaN）：控制台打印原因、保留上一帧、标题显示 `bad frame: ...`，
  同一次写坏的签名不会反复刷日志。
- 相机只在第一帧自动取景；之后保持用户视角（世界坐标扫描不该跳）。`R` 随时重新取景。

## 主进程接入（唯一需要写的 10 行）

```python
import sys
sys.path.insert(0, r"D:\isaac\embodied_ai\scripts")
from publish_live_cloud import publish_frame

publish_frame(
    r"D:\isaac\embodied_ai\runs\live_cloud",  # 目录（查看器监听同名文件）
    points_world,                             # (N,3) float32 世界坐标
    colors_rgb=colors_rgb,                    # (N,3) uint8 真实 RGB
    colors_depth=depth_colors,                # 可选，None → 灰 128
    colors_normal=normal_colors,              # 可选，None → 灰 128
    frame_id=self.frame_index,                # 单调递增
    view_id=view_name,                        # 例如 "view_000_left"
    mode="rgb",                               # 建议显示模式
)
```

节奏建议：46k 点一帧实测写 2.3 ms、读 2.6 ms、文件约 1 MB，**5–10 Hz 完全够用**；
每个视角采完推一帧即可，不必每帧图像都推。点数超过 ~20 万时先抽稀（`points[::stride]`）
再发，否则查看器每帧重传 VBO 会掉帧。

演示发布器（不依赖 Isaac）：

```powershell
& D:\isaac\sim62\Scripts\python.exe scripts\publish_live_cloud.py --interval 1.5
# 3 帧：rgb_full(46173 点) → depth_half(23087) → normal_third(15391)
# 加 --loop 可一直循环，按 Ctrl+C 结束
```

它从 `runs/m1b1_canonical_20261113_145240/fused/fused_pointcloud.ply` 读点云，
深度色=到虚拟视点的距离做 turbo 映射，法向色=Open3D `estimate_normals` 后编码。
两者都是**显示用**，不参与评价。

## 验证方式

`--headless --strip` 会把运行期间收到的每一帧并排拼起来并标注 `frame / view / mode / 点数`，
一眼能看出是逐帧刷新而不是最后一次性生成。2026-11-13 实测（机身 46173 点）：

```
[viewer] waiting for runs\live_cloud_test\latest_cloud.npz ...
[viewer] frame=0 view=rgb_full     points=46173 mode=RGB    t=10.99s
[viewer] frame=1 view=depth_half   points=23087 mode=DEPTH  t=12.47s
[viewer] frame=2 view=normal_third points=15391 mode=NORMAL t=14.02s
[viewer] applied 3 frame(s); exiting
[viewer] frame strip: runs\live_cloud_viewer_test.png (3 frames)
```

- 产物 `runs/live_cloud_viewer_test.png`：1920×388，三格分别 RGB / turbo 深度 / 法向编码，
  逐格唯一颜色数 1054 / 12187 / 11871——逐点颜色成立，不是整块色。
- 可见窗口实测（`--duration 24`）：窗口标题随帧变化并被 Win32 枚举到：
  `view=rgb_full ... mode=RGB` → `view=depth_half ... mode=DEPTH` →
  `view=normal_third ... mode=NORMAL`，点数同步为 46173 / 23087 / 15391。

## 测试

```powershell
& D:\isaac\sim62\Scripts\python.exe -m unittest tests.test_live_cloud -v   # 18 个，全过
& D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -v        # 全套 98 个，全过
```

覆盖：npz 原子写与失败清理、字段/形状/dtype/NaN 校验、标量与 bytes 归一化、未知 mode
回退、三种颜色模式取数组、点云原地更新后颜色不丢（含点数变化）、标题字段、
`frame_signature` 变更检测、空点云、深度/法向着色逐点性。测试不开窗口。

## 已知限制

1. **窗口标题更新靠 Win32**：Open3D 0.20 没有标题 API，查看器用 `FindWindowW` 缓存句柄 +
   `SetWindowTextW` 改标题（仅 Windows）。非 Windows 或句柄没找到时标题停在启动值，
   状态只剩控制台输出；日志会打印 `window handle not found`。
2. **窗口内没有文字浮层**：view/点数/模式/等待/坏帧都写在标题和控制台，没有 HUD 文字。
3. **相机不自动跟随包围盒**：换帧后视野不重算，避免世界坐标扫描时镜头乱跳；按 `R` 重新取景。
4. **只负责显示**：深度/法向颜色必须由发布方给；查看器不做深度图反投影、不打分、不写文件。
5. **`--strip` 需要 Pillow**（本机 12.3.0 已装）；只用 `--screenshot` 则无此依赖。
6. **headless 仍要 GL**：`visible=False` 的 Open3D 窗口同样需要图形上下文，纯无显卡
   容器里会在 `create_window` 失败；本机（RTX 5070 Ti / 锁屏状态）可正常离屏渲染。
7. **npz 不压缩**：46k 点约 1 MB/帧，长时间高频发布要注意磁盘写入量。

## 排障

- 一直 `waiting ...`：发布方目录与 `--dir` 不一致，或主进程还没推第一帧。
- 标题/日志出现 `ignoring bad frame: ...`：发布方字段不全、颜色不是 uint8、点里有 NaN。
- 发布方 `PermissionError`：另一个进程还开着旧 npz（例如自己写的小脚本用 `np.load` 后没关），
  直接 `python -c "import numpy as np; np.load(path)['points']"` 这种写法也会短暂占用。
- 窗口标题不刷新：看日志里有没有 `window handle not found`，此时只能靠控制台确认帧。
