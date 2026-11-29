"""Matplotlib figures: bidirectional error heatmaps and the six-group summary."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import HEATMAP_CLAMP_M, TOLERANCES_M
from .style import apply_style


def _mm(value_m: float) -> str:
    return f"{1000.0 * float(value_m):.1f}"


def heatmap_figure(
    points: np.ndarray,
    distances: np.ndarray,
    *,
    out_path: Path,
    title: str,
    subtitle: str,
    colorbar_label: str,
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    elev: float = 20.0,
    azim: float = -60.0,
) -> None:
    """One 3-D view of the points coloured by their distance, with a colour bar."""

    apply_style()
    import matplotlib.pyplot as plt
    from matplotlib import colors

    points = np.asarray(points, dtype=np.float64)
    distances = np.asarray(distances, dtype=np.float64)
    norm = colors.Normalize(vmin=0.0, vmax=HEATMAP_CLAMP_M, clip=True)
    cmap = plt.get_cmap("turbo")

    figure = plt.figure(figsize=(12.0, 9.8), dpi=100)
    axes = figure.add_axes([0.015, 0.065, 0.805, 0.845], projection="3d")
    axes.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=distances,
        cmap=cmap,
        norm=norm,
        s=3.0,
        linewidths=0.0,
        depthshade=False,
    )
    axes.view_init(elev=elev, azim=azim)
    extent = np.asarray(bounds_hi) - np.asarray(bounds_lo)
    axes.set_box_aspect(tuple(extent), zoom=1.22)
    axes.set_xlim(bounds_lo[0], bounds_hi[0])
    axes.set_ylim(bounds_lo[1], bounds_hi[1])
    axes.set_zlim(bounds_lo[2], bounds_hi[2])
    axes.set_xticks(np.linspace(bounds_lo[0], bounds_hi[0], 3))
    # The fuselage is long and thin: Y/Z tick labels crowd the 3-D box corner,
    # so they are replaced by the explicit range note in the figure footer.
    axes.set_yticks(np.linspace(bounds_lo[1], bounds_hi[1], 2))
    axes.set_zticks(np.linspace(bounds_lo[2], bounds_hi[2], 2))
    axes.set_yticklabels([])
    axes.set_zticklabels([])
    axes.tick_params(labelsize=7.5, pad=-1)
    axes.set_xlabel("X (m)", fontsize=9, labelpad=-4)
    for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        axis.pane.set_edgecolor((0.86, 0.86, 0.86, 1.0))

    color_axis = figure.add_axes([0.845, 0.20, 0.021, 0.56])
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar = figure.colorbar(mappable, cax=color_axis)
    colorbar.set_ticks([0.0, 0.01, 0.02, 0.03, 0.04])
    colorbar.set_ticklabels(["0", "0.01", "0.02", "0.03", "0.04"])
    colorbar.ax.tick_params(labelsize=9)
    colorbar.set_label(colorbar_label, fontsize=10, labelpad=10)

    figure.text(0.018, 1.0 - 12.0 / 980.0, title, ha="left", va="top",
                fontsize=17, fontweight="bold", color="#111111")
    figure.text(0.018, 1.0 - 42.0 / 980.0, subtitle, ha="left", va="top",
                fontsize=10.5, color="#555555")

    mean = float(np.mean(distances))
    median = float(np.median(distances))
    p90 = float(np.percentile(distances, 90))
    maximum = float(np.max(distances))
    above = float(np.count_nonzero(distances > HEATMAP_CLAMP_M)) / float(distances.size)
    stats = (
        f"均值 {_mm(mean)} mm · 中位 {_mm(median)} mm · p90 {_mm(p90)} mm · "
        f"最大 {_mm(maximum)} mm · >{1000.0 * HEATMAP_CLAMP_M:.0f} mm 占 {100.0 * above:.1f}%"
    )
    figure.text(0.018, 0.025, stats, ha="left", va="bottom", fontsize=10.5, color="#333333")
    bounds_note = (
        f"视野 x [{bounds_lo[0]:.3f}, {bounds_hi[0]:.3f}] · "
        f"y [{bounds_lo[1]:.3f}, {bounds_hi[1]:.3f}] · "
        f"z [{bounds_lo[2]:.3f}, {bounds_hi[2]:.3f}] m"
    )
    figure.text(0.982, 0.025, bounds_note, ha="right", va="bottom",
                fontsize=8.5, color="#777777")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=100, facecolor="white")
    plt.close(figure)


def coverage_precision_f1_figure(rows: list[dict], out_path: Path) -> None:
    """Three panels (recall / precision / F1) with one bar group per tolerance."""

    apply_style()
    import matplotlib.pyplot as plt

    groups = [str(row["group"]) for row in rows]
    short = [str(row.get("short") or row.get("label") or row["group"]) for row in rows]
    figure, axes = plt.subplots(1, 3, figsize=(15.6, 6.6), dpi=110)
    figure.subplots_adjust(left=0.055, right=0.985, bottom=0.15, top=0.79, wspace=0.22)
    panels = (
        ("recall", "GT 覆盖率 recall", "GT 采样点 → 最近重建点 的命中比例"),
        ("precision", "精度 precision", "重建点 → 最近 GT 三角面 的命中比例"),
        ("f1", "F1", "recall 与 precision 的调和平均"),
    )
    colors = ("#4c78a8", "#f58518", "#54a24b")
    x = np.arange(len(groups))
    width = 0.26
    for panel_index, (metric, panel_title, panel_note) in enumerate(panels):
        axes[panel_index].set_title(f"{panel_title}\n{panel_note}", fontsize=11.5)
        for tolerance_index, tolerance in enumerate(TOLERANCES_M):
            key = f"{tolerance:g}m"
            values = [
                float(((row.get("gt") or {}).get(metric) or {}).get(key) or 0.0) for row in rows
            ]
            axes[panel_index].bar(
                x + (tolerance_index - 1) * width,
                values,
                width,
                color=colors[tolerance_index],
                edgecolor="white",
                linewidth=0.4,
                label=f"@{int(tolerance * 100)} cm",
            )
        axes[panel_index].set_xticks(x)
        axes[panel_index].set_xticklabels(short, fontsize=8.5)
        axes[panel_index].set_ylim(0.0, 1.02)
        axes[panel_index].set_ylabel("比例", fontsize=10)
        axes[panel_index].grid(axis="y", color="#d9d9d9", linewidth=0.6)
        axes[panel_index].set_axisbelow(True)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.905),
                  ncol=3, frameon=False, fontsize=10)
    figure.suptitle("M4-2 六组最终点云离线指标：覆盖率 / 精度 / F1（GT 抬升 0.45 m）",
                    fontsize=15, fontweight="bold", y=0.985)
    figure.text(
        0.055,
        0.045,
        "每组仅 1 个 episode；@1 cm 接近 2 cm 体素量化下限；recall/precision 为双向代理指标，"
        "不是 M2-B4 的 GT visible。",
        fontsize=9,
        color="#666666",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=110, facecolor="white")
    plt.close(figure)


def chamfer_p90_figure(rows: list[dict], out_path: Path) -> None:
    """Left: Chamfer L1/L2; right: p90 of both directed distances against @1/2/4 cm."""

    apply_style()
    import matplotlib.pyplot as plt

    labels = [str(row.get("short") or row.get("label") or row["group"]) for row in rows]
    x = np.arange(len(rows))
    gt = [row.get("gt") or {} for row in rows]
    l1_mm = [1000.0 * float(((block.get("chamfer") or {}).get("l1_m") or 0.0)) for block in gt]
    l2_mm2 = [1e6 * float(((block.get("chamfer") or {}).get("l2_m2") or 0.0)) for block in gt]
    p90_forward = [
        1000.0 * float((((block.get("distance") or {}).get("gt_to_recon") or {}).get("p90_m")) or 0.0)
        for block in gt
    ]
    p90_backward = [
        1000.0 * float((((block.get("distance") or {}).get("recon_to_gt") or {}).get("p90_m")) or 0.0)
        for block in gt
    ]

    figure, (left, right) = plt.subplots(1, 2, figsize=(14.2, 6.4), dpi=110)
    figure.subplots_adjust(left=0.06, right=0.905, bottom=0.15, top=0.85, wspace=0.32)

    bars = left.bar(x, l1_mm, 0.58, color="#4c78a8", edgecolor="white", linewidth=0.5,
                    label="Chamfer L1 (mm)")
    left.bar_label(bars, fmt="%.1f", fontsize=8.5, padding=2)
    left.set_xticks(x)
    left.set_xticklabels(labels, fontsize=8.5)
    left.set_ylabel("Chamfer L1 (mm)", fontsize=10.5)
    left.set_ylim(0.0, max(l1_mm) * 1.30 if l1_mm else 1.0)
    left.grid(axis="y", color="#d9d9d9", linewidth=0.6)
    left.set_axisbelow(True)
    left.set_title("Chamfer L1（米制，越小越好）\nL1 = 0.5 ×（GT→重建均值 + 重建→GT均值）",
                   fontsize=11.5)
    twin = left.twinx()
    twin.plot(x, l2_mm2, "o-", color="#f58518", linewidth=1.6, markersize=5,
              label="Chamfer L2 (mm²)")
    twin.set_ylabel("Chamfer L2 (mm²)", fontsize=10.5, color="#f58518")
    twin.tick_params(axis="y", labelcolor="#f58518", labelsize=8.5)
    twin.set_ylim(0.0, max(l2_mm2) * 1.45 if l2_mm2 else 1.0)
    handles_left, labels_left = left.get_legend_handles_labels()
    handles_right, labels_right = twin.get_legend_handles_labels()
    left.legend(handles_left + handles_right, labels_left + labels_right, fontsize=8.5,
                frameon=False, loc="upper left")

    width = 0.38
    bars_forward = right.bar(x - width / 2, p90_forward, width, color="#4c78a8",
                             edgecolor="white", linewidth=0.5, label="GT → 重建 p90")
    bars_backward = right.bar(x + width / 2, p90_backward, width, color="#f58518",
                              edgecolor="white", linewidth=0.5, label="重建 → GT p90")
    right.bar_label(bars_forward, fmt="%.1f", fontsize=7.5, padding=2)
    right.bar_label(bars_backward, fmt="%.1f", fontsize=7.5, padding=2)
    for tolerance in TOLERANCES_M:
        right.axhline(1000.0 * tolerance, color="#999999", linestyle="--", linewidth=0.8)
        right.text(
            1.012,
            1000.0 * tolerance,
            f"@{int(tolerance * 100)} cm",
            transform=right.get_yaxis_transform(),
            fontsize=8,
            color="#666666",
            ha="left",
            va="center",
            clip_on=False,
        )
    right.set_xticks(x)
    right.set_xticklabels(labels, fontsize=8.5)
    right.set_ylabel("双向最近距离 p90 (mm)", fontsize=10.5)
    right.set_ylim(0.0, max(p90_forward + p90_backward) * 1.30 if p90_forward + p90_backward else 1.0)
    right.grid(axis="y", color="#d9d9d9", linewidth=0.6)
    right.set_axisbelow(True)
    right.legend(fontsize=8.5, frameon=False, loc="upper left")
    right.set_title("双向最近距离 p90（虚线为 @1/2/4 cm 参考）", fontsize=11.5)

    figure.suptitle("M4-2 六组最终点云：Chamfer 与双向距离 p90（GT 抬升 0.45 m）",
                    fontsize=15, fontweight="bold")
    figure.text(
        0.06,
        0.045,
        "L2 以 mm² 显示（1 m² = 1,000,000 mm²）；p90 的 GT→重建 基于 8,000 个 GT 采样点，"
        "重建→GT 基于精确三角面最近点。每组 n=1 个 episode。",
        fontsize=9,
        color="#666666",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=110, facecolor="white")
    plt.close(figure)
