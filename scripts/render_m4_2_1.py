#!/usr/bin/env python
"""Offline visualisation of the six M4-2 final surface clouds against the GT mesh.

Produces, under ``runs/m4_2_1/viz/<group>/``:

* ``cloud.ply`` -- the final surface cloud;
* ``front/back/top/bottom/isometric.png`` -- five fixed views (same bounds,
  camera, point size for every group);
* ``gt_only.png`` / ``recon_only.png`` / ``overlay.png`` -- light-grey GT mesh
  and reconstruction overlays;
* ``heatmap_gt_to_recon.png`` / ``heatmap_recon_to_gt.png`` -- the two directed
  error heatmaps (separate files, 0-0.04 m clamped colour bar);

plus ``coverage_precision_f1.png`` and ``chamfer_p90.png`` at the output root.

GT is only read here.  The online loop never imports this module, and no Isaac
process is started.

Example::

    & D:\\isaac\\sim62\\Scripts\\python.exe scripts\\render_m4_2_1.py --no-show
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visualization.m4_2_1.data import (  # noqa: E402
    DEFAULT_EVAL,
    DEFAULT_GT,
    DEFAULT_GT_LIFT_M,
    DEFAULT_OUT,
    GROUPS,
    HEATMAP_CLAMP_M,
    VIEWS,
    distance_fields,
    distance_stats,
    load_cloud,
    load_eval_rows,
    load_gt,
    select_groups,
)
from visualization.m4_2_1.plots import (  # noqa: E402
    chamfer_p90_figure,
    coverage_precision_f1_figure,
    heatmap_figure,
)
from visualization.m4_2_1.render3d import (  # noqa: E402
    VIEW_CAPTIONS,
    OffscreenViews,
    compose_caption,
    trimesh_to_open3d,
    write_cloud_ply,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"output root (default: {DEFAULT_OUT})")
    parser.add_argument("--groups", default=None,
                        help="comma-separated subset of A0,A1,A2,A3,B0,B1 (default: all)")
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT)
    parser.add_argument("--gt-lift", type=float, default=DEFAULT_GT_LIFT_M)
    parser.add_argument("--eval-json", type=Path, default=DEFAULT_EVAL,
                        help="offline evaluation JSON produced by scripts/evaluate_m4_2_runs.py")
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--point-size", type=float, default=5.0)
    parser.add_argument("--vfov-deg", type=float, default=40.0)
    parser.add_argument("--no-show", action="store_true",
                        help="兼容参数：本脚本始终用 OffscreenRenderer 离屏渲染，不会开窗口")
    return parser.parse_args()


def fixed_bounds(gt_mesh, clouds: dict) -> tuple[np.ndarray, np.ndarray]:
    """Union AABB over the lifted GT and all six clouds (fixed across groups)."""

    lo = np.asarray(gt_mesh.bounds[0], dtype=np.float64).copy()
    hi = np.asarray(gt_mesh.bounds[1], dtype=np.float64).copy()
    for points, _version, _path in clouds.values():
        lo = np.minimum(lo, points.min(axis=0))
        hi = np.maximum(hi, points.max(axis=0))
    return lo, hi


@dataclass
class SceneContext:
    """Everything a single group's renders share (fixed across all groups)."""

    views: OffscreenViews
    mesh_o3d: object
    gt_mesh: object
    gt_samples: np.ndarray
    gt_path: Path
    gt_lift_m: float
    bounds_lo: np.ndarray
    bounds_hi: np.ndarray
    point_size: float


def render_group(context: SceneContext, group, points, version, surface_path: Path,
                 out_dir: Path, gt_row: dict) -> dict:
    views = context.views
    mesh_o3d = context.mesh_o3d
    point_size = context.point_size
    bounds_lo = context.bounds_lo
    bounds_hi = context.bounds_hi
    out_dir.mkdir(parents=True, exist_ok=True)
    count = int(points.shape[0])
    caption_subtitle = (
        f"最终表面点云 {count:,} 点 · 固定视野 "
        f"{bounds_hi[0] - bounds_lo[0]:.2f} × {bounds_hi[1] - bounds_lo[1]:.2f} × "
        f"{bounds_hi[2] - bounds_lo[2]:.2f} m · 点大小 {point_size:g} px"
    )

    write_cloud_ply(out_dir / "cloud.ply", points)

    for view in VIEWS:
        image = views.render_points(points, view, point_size)
        compose_caption(
            image,
            out_dir / f"{view}.png",
            title=f"{group.label} · {VIEW_CAPTIONS[view]}",
            subtitle=caption_subtitle,
            footer="M4-2.1 离线可视化 · GT 不参与在线策略",
        )

    gt_title = f"{group.label} · GT 网格（浅灰）"
    gt_subtitle = "GT: assets/aircraft_fuselage_s3_gt.obj，z 抬升 0.45 m；仅用于离线对照"
    compose_caption(
        views.render_gt(mesh_o3d, "isometric"),
        out_dir / "gt_only.png",
        title=gt_title,
        subtitle=gt_subtitle,
        footer="Isometric（+X, −Y, +Z）· 与点云同一相机",
    )
    compose_caption(
        views.render_points(points, "isometric", point_size),
        out_dir / "recon_only.png",
        title=f"{group.label} · 重建点云（蓝色）",
        subtitle=caption_subtitle,
        footer="Isometric（+X, −Y, +Z）· 同一相机",
    )

    gt_distances, recon_distances = distance_fields(points, context.gt_mesh, context.gt_samples)
    forward = distance_stats(gt_distances)
    backward = distance_stats(recon_distances)
    overlay_subtitle = (
        f"GT 浅灰不透明 + 重建点云 · GT→recon 均值 {1000.0 * forward['mean_m']:.1f} mm · "
        f"recon→GT 均值 {1000.0 * backward['mean_m']:.1f} mm"
    )
    compose_caption(
        views.render_overlay(mesh_o3d, points, "isometric", point_size),
        out_dir / "overlay.png",
        title=f"{group.label} · GT + 重建点云叠加",
        subtitle=overlay_subtitle,
        footer="Isometric（+X, −Y, +Z）· 同一相机",
    )

    heatmap_figure(
        context.gt_samples,
        gt_distances,
        out_path=out_dir / "heatmap_gt_to_recon.png",
        title=f"{group.label} · 误差热力图 GT → 重建",
        subtitle=(
            f"8,000 个 GT 表面采样点到最近重建点的距离 · 色标 0–"
            f"{HEATMAP_CLAMP_M:.2f} m（超出按上限着色）"
        ),
        colorbar_label="到最近重建点距离 (m)",
        bounds_lo=bounds_lo,
        bounds_hi=bounds_hi,
    )
    heatmap_figure(
        points,
        recon_distances,
        out_path=out_dir / "heatmap_recon_to_gt.png",
        title=f"{group.label} · 误差热力图 重建 → GT",
        subtitle=(
            f"{count:,} 个重建点到最近 GT 三角面的距离 · 色标 0–"
            f"{HEATMAP_CLAMP_M:.2f} m（超出按上限着色）"
        ),
        colorbar_label="到最近 GT 三角面距离 (m)",
        bounds_lo=bounds_lo,
        bounds_hi=bounds_hi,
    )

    gt_block = gt_row.get("gt") or {}
    eval_forward = ((gt_block.get("distance") or {}).get("gt_to_recon") or {}).get("mean_m")
    eval_backward = ((gt_block.get("distance") or {}).get("recon_to_gt") or {}).get("mean_m")
    consistency = {
        "gt_to_recon_mean_abs_diff_m": (
            None if eval_forward is None else abs(forward["mean_m"] - float(eval_forward))
        ),
        "recon_to_gt_mean_abs_diff_m": (
            None if eval_backward is None else abs(backward["mean_m"] - float(eval_backward))
        ),
    }
    record = {
        "group": group.key,
        "label": group.label,
        "short": group.short,
        "episode_id": gt_row.get("episode_id"),
        "surface_npz": str(surface_path),
        "point_count": count,
        "map_version": version,
        "gt": {
            "path": str(context.gt_path),
            "lift_m": context.gt_lift_m,
            "sample_count": int(context.gt_samples.shape[0]),
            "recall": gt_block.get("recall"),
            "precision": gt_block.get("precision"),
            "f1": gt_block.get("f1"),
            "chamfer": gt_block.get("chamfer"),
            "distance": gt_block.get("distance"),
        },
        "recomputed_distance": {
            "gt_to_recon": forward,
            "recon_to_gt": backward,
        },
        "consistency": consistency,
        "images": {
            "views": {view: f"{view}.png" for view in VIEWS},
            "gt_overlay": ["gt_only.png", "recon_only.png", "overlay.png"],
            "heatmaps": ["heatmap_gt_to_recon.png", "heatmap_recon_to_gt.png"],
        },
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return record


def _summary_table(records: list[dict]) -> list[str]:
    lines = [
        "| 组 | 点数 | GT@1cm | GT@2cm | GT@4cm | precision@2cm | F1@2cm | Chamfer L1 (mm) | p90 GT→recon (mm) | p90 recon→GT (mm) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for record in records:
        gt_block = record["gt"]
        recall = gt_block.get("recall") or {}
        precision = gt_block.get("precision") or {}
        f1 = gt_block.get("f1") or {}

        def pct(mapping: dict, key: str) -> str:
            value = mapping.get(key)
            return "n/a" if value is None else f"{100.0 * float(value):.1f}%"

        lines.append(
            "| {group} | {points:,} | {r1} | {r2} | {r4} | {p2} | {f2} | {l1:.2f} | {p90f:.1f} | {p90b:.1f} |".format(
                group=record["group"],
                points=record["point_count"],
                r1=pct(recall, "0.01m"),
                r2=pct(recall, "0.02m"),
                r4=pct(recall, "0.04m"),
                p2=pct(precision, "0.02m"),
                f2=pct(f1, "0.02m"),
                l1=1000.0 * float((gt_block.get("chamfer") or {}).get("l1_m") or 0.0),
                p90f=1000.0
                * float(((record["recomputed_distance"]["gt_to_recon"]).get("p90_m") or 0.0)),
                p90b=1000.0
                * float(((record["recomputed_distance"]["recon_to_gt"]).get("p90_m") or 0.0)),
            )
        )
    lines.append("")
    return lines


def write_readme(out_root: Path, records: list[dict], bounds_lo, bounds_hi,
                 point_size: float, width: int, height: int, vfov: float,
                 gt_path: Path, gt_lift_m: float) -> int:
    total = sum(
        len(list((out_root / record["group"]).glob("*.png"))) for record in records
    )
    lines = [
        "# M4-2.1 六组最终点云可视化（离线，GT 对照）",
        "",
        "本目录由 `scripts/render_m4_2_1.py` 生成。GT 只在这里离线读取，在线策略从未见过它，",
        "整个过程不启动 Isaac。每组 1 个 episode；指标是双向代理指标，不是 M2-B4 的 `GT visible`。",
        "",
        f"- 组数：{len(records)}；每组 10 张 PNG + 1 个 PLY + `metrics.json`；根目录另有 2 张汇总图。",
        f"- 固定视野：x [{bounds_lo[0]:.3f}, {bounds_hi[0]:.3f}] m，y [{bounds_lo[1]:.3f}, "
        f"{bounds_hi[1]:.3f}] m，z [{bounds_lo[2]:.3f}, {bounds_hi[2]:.3f}] m（六组共用）。",
        f"- 相机：Open3D `OffscreenRenderer`，{width}×{height}，垂直视场 {vfov:g}°，每视图按 AABB 角点求最小距离；"
        f"点大小 {point_size:g} px。",
        f"- GT：`{gt_path}`，z 抬升 {gt_lift_m:g} m；浅灰 mesh（Open3D 无曝光控制，材质基色做了提亮）。",
        "",
        "## 复现命令",
        "",
        "```powershell",
        "# 1) 先有六组离线评价（GT 只在这里读；已有 eval.json 可跳过）",
        "& D:\\isaac\\sim62\\Scripts\\python.exe scripts\\evaluate_m4_2_runs.py",
        "",
        "# 2) 渲染本目录（离屏，无窗口）",
        "& D:\\isaac\\sim62\\Scripts\\python.exe scripts\\render_m4_2_1.py --no-show",
        "```",
        "",
        "## 每组图",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `cloud.ply` | 最终表面点云（蓝色，binary PLY） |",
        "| `front/back/top/bottom/isometric.png` | 五个统一视角；同一 bounds、相机、点大小 |",
        "| `gt_only.png` | 仅 GT 浅灰 mesh（同一 isometric 相机） |",
        "| `recon_only.png` | 仅重建点云（蓝色） |",
        "| `overlay.png` | GT 浅灰 mesh（不透明）+ 重建点云 |",
        "| `heatmap_gt_to_recon.png` | GT 采样点按到最近重建点距离着色 |",
        "| `heatmap_recon_to_gt.png` | 重建点按到最近 GT 三角面距离着色 |",
        "| `metrics.json` | 点数、map_version、eval.json 指标与热力图距离统计 |",
        "",
        "热力图色标均为 **0–0.04 m**：超过 0.04 m 按上限着色；色标单位在图上写为米（m）。",
        "",
        "## 六组指标",
        "",
        *_summary_table(records),
        "## 口径与已知限制",
        "",
        "- GT→重建 距离：`offline_eval.metrics.closest_distance_to_samples`（8,000 个缓存 GT 采样点，cKDTree）。",
        "- 重建→GT 距离：`offline_eval.metrics.closest_points_on_mesh`（trimesh 精确三角面最近点）。",
        "- Chamfer L1 = 0.5 ×（两个方向的均值）；L2 = 0.5 ×（两个方向的均方距离）。",
        "- `consistency` 字段核对热力图逐点均值与 `eval.json` 的均值，正常应接近 0。",
        "- 每组仅 1 个 episode，无重复；@1 cm 接近 2 cm 体素量化下限。",
        "- GT 与 Isaac USD 同源，因此这里的 accuracy 不是独立精度证据。",
        "",
    ]
    (out_root / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"total per-group PNGs: {total}")
    return total


def main() -> int:
    args = parse_args()
    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    eval_rows = load_eval_rows(args.eval_json)
    groups = select_groups(args.groups)
    gt_mesh, gt_samples, sampling_meta = load_gt(
        args.eval_json, args.gt, args.gt_lift, 8000
    )

    clouds = {}
    for group in GROUPS:
        clouds[group.key] = load_cloud(group)
    bounds_lo, bounds_hi = fixed_bounds(gt_mesh, clouds)
    print(
        "fixed bounds: "
        f"x[{bounds_lo[0]:.3f},{bounds_hi[0]:.3f}] "
        f"y[{bounds_lo[1]:.3f},{bounds_hi[1]:.3f}] "
        f"z[{bounds_lo[2]:.3f},{bounds_hi[2]:.3f}]"
    )

    mesh_o3d = trimesh_to_open3d(gt_mesh)
    views = OffscreenViews(args.width, args.height, args.vfov_deg)
    views.set_bounds(bounds_lo, bounds_hi)
    context = SceneContext(
        views=views,
        mesh_o3d=mesh_o3d,
        gt_mesh=gt_mesh,
        gt_samples=gt_samples,
        gt_path=args.gt,
        gt_lift_m=args.gt_lift,
        bounds_lo=bounds_lo,
        bounds_hi=bounds_hi,
        point_size=args.point_size,
    )

    records: list[dict] = []
    for group in groups:
        points, version, surface_path = clouds[group.key]
        print(f"[{group.key}] rendering {points.shape[0]:,} points ...", flush=True)
        record = render_group(
            context,
            group,
            points,
            version,
            surface_path,
            out_root / group.key,
            eval_rows[group.key],
        )
        records.append(record)
        consistency = record["consistency"]
        forward_diff = consistency["gt_to_recon_mean_abs_diff_m"]
        backward_diff = consistency["recon_to_gt_mean_abs_diff_m"]
        print(
            f"[{group.key}] done; consistency diff "
            f"GT->recon={forward_diff:.3e} m, recon->GT={backward_diff:.3e} m",
            flush=True,
        )

    coverage_precision_f1_figure(records, out_root / "coverage_precision_f1.png")
    chamfer_p90_figure(records, out_root / "chamfer_p90.png")
    total_pngs = write_readme(
        out_root, records, bounds_lo, bounds_hi, args.point_size,
        args.width, args.height, args.vfov_deg, args.gt, args.gt_lift,
    )

    summary = {
        "schema": "m4-2.1.viz.1",
        "gt_path": str(args.gt),
        "gt_lift_m": args.gt_lift,
        "gt_sample_count": int(gt_samples.shape[0]),
        "gt_sampling": sampling_meta,
        "eval_json": str(args.eval_json),
        "render": {
            "width": args.width,
            "height": args.height,
            "vfov_deg": args.vfov_deg,
            "point_size_px": args.point_size,
            "views": list(VIEWS),
            "heatmap_clamp_m": HEATMAP_CLAMP_M,
            "bounds_lo_m": bounds_lo.tolist(),
            "bounds_hi_m": bounds_hi.tolist(),
        },
        "groups": [record["group"] for record in records],
        "group_png_count": total_pngs,
        "consistency": {
            record["group"]: record["consistency"] for record in records
        },
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {out_root}")
    print(f"PNG count: {total_pngs + 2} (per-group {total_pngs} + summary 2)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
