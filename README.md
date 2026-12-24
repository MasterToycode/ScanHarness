<div align="center">

# ScanHarness

**Embodied metrology for autonomous active 3D scanning**

[![Research status](https://img.shields.io/badge/status-research%20preview-0F766E?style=flat-square)](docs/demo/README.md)
[![Latest preview](https://img.shields.io/badge/results-Dec%2024%2C%202026%20multi--object-0F766E?style=flat-square)](#latest-multi-object-results)
[![Demo release](https://img.shields.io/badge/release-v0.2.0--preview-0F766E?style=flat-square)](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.2.0-preview)
[![Baseline release](https://img.shields.io/badge/baseline-v0.1.0-334155?style=flat-square)](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0)
[![Platform](https://img.shields.io/badge/platform-Isaac%20Sim-475569?style=flat-square)](https://developer.nvidia.com/isaac/sim)
[![License](https://img.shields.io/badge/license-MIT-64748B?style=flat-square)](LICENSE)

[Results](#latest-multi-object-results) &nbsp;·&nbsp; [Point-cloud gallery](#point-cloud-gallery) &nbsp;·&nbsp; [Mechanism ablation](#representation-vs-reasoning-ablation) &nbsp;·&nbsp; [Demo](#simulation-demo) &nbsp;·&nbsp; [Release boundary](#source-and-release-boundary) &nbsp;·&nbsp; [Status](#project-status)

</div>

---

## Latest multi-object results

The latest evaluation (24 December 2026 snapshot) benchmarks **VLM-Harness** against **Direct-VLM** and **Geo-Harness** across three public, watertight complex CAD assets on a fixed **UR10e + single-axis turntable** metrology station with a structured-light depth sensor (`DF-XEMA-D`, 1 mm offline TSDF reconstruction, 300,000 uniform GT samples, zero online ground truth leakage).

### Macro-average summary (3 public objects, single run `n=1`)

| Method | Full-GT R@1mm ↑ | Visible-GT R@1mm ↑ | Chamfer L1 ↓ | Physical collisions |
| :--- | ---: | ---: | ---: | ---: |
| `Direct-VLM` | 53.39% | 60.17% | 5.423 mm | 0 |
| `Geo-Harness` | 60.54% | 68.16% | 4.594 mm | 0 |
| **`VLM-Harness (Ours)`** | **76.72%** | **85.43%** | **2.105 mm** | **0** |

> Over **Direct-VLM** and **Geo-Harness**, `VLM-Harness` achieves **+23.3 pp / +16.2 pp** higher macro-average Full-GT `R@1mm` and reduces bidirectional **Chamfer L1** by **61.2% / 54.2%**, with **zero physical collisions** across all evaluated runs.

<p align="center">
  <img src="docs/results_20261224/main_3obj_bars.jpg" alt="Macro and per-object Full-GT R@1mm and Chamfer L1 comparison" width="100%"/>
</p>

### Per-object breakdown

| Object | Method | Valid frames | Full-GT R@1mm ↑ | Vis-GT R@1mm ↑ | Full-GT R@2cm ↑ | Chamfer L1 ↓ | Termination behavior |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`mars2020_wheel`** | `Direct-VLM` | 71 | 56.06% | 56.52% | 79.65% | 5.03 mm | `model_stop` |
| **`mars2020_wheel`** | `Geo-Harness` | 63 | 65.00% | 65.54% | 85.54% | 3.91 mm | `STOP_NO_PROGRESS` |
| **`mars2020_wheel`** | **`VLM-Harness`** | **145** | **84.38%** | **85.08%** | **96.53%** | **1.50 mm** | `STOP_BUDGET` (52 active targets left, 4.05 h) |
| **`tless_obj08`** | `Direct-VLM` | 43 | 39.20% | 58.70% | 67.41% | 9.27 mm | `model_stop` |
| **`tless_obj08`** | `Geo-Harness` | 44 | 44.64% | 66.56% | 67.90% | 8.32 mm | `STOP_NO_PROGRESS` |
| **`tless_obj08`** | **`VLM-Harness`** | **121** | **59.88%** | **84.88%** | **85.22%** | **4.00 mm** | Autonomous stop (2.25 h) |
| **`simjeb_bracket6`** | `Direct-VLM` | 34 | 64.92% | 65.28% | 96.15% | 1.97 mm | `model_stop` |
| **`simjeb_bracket6`** | `Geo-Harness` | 42 | 71.99% | 72.38% | 97.14% | 1.55 mm | `STOP_COMPLETE` |
| **`simjeb_bracket6`** | **`VLM-Harness`** | **109** | **85.89%** | **86.33%** | **99.38%** | **0.81 mm** | Autonomous stop (2.36 h) |

Without external hard frame thresholds, `VLM-Harness` stops autonomously once target coverage clears (`tless_obj08` at 2.25 h, `simjeb_bracket6` at 2.36 h), while refusing premature termination on `mars2020_wheel` when 52 unresolved surface regions remain.

> These results are single-run (`n=1`) exploratory simulation snapshots evaluated on the same-source mesh with offline ground truth only. Multi-seed variance bars and real-hardware validation are in progress.

## Point-cloud gallery

<p align="center">
  <img src="docs/results_20261224/objects_origin.jpg" alt="Original CAD assets and Isaac Sim initial captures for the three benchmark objects" width="100%"/>
</p>
<p align="center"><sub><strong>Benchmark assets.</strong> Public watertight CAD geometries and initial simulation views: <code>mars2020_wheel</code> (NASA Science 3D Resources / JPL-Caltech, 560×560×329 mm), <code>tless_obj08</code> (BOP / T-LESS, 600×340×194 mm, visible GT upper bound 66.32%), and <code>simjeb_bracket6</code> (MIT SimJEB, 640×379×221 mm).</sub></p>

### 3D oblique error comparison (`mars2020_wheel`)

<p align="center">
  <img src="docs/results_20261224/mars2020_wheel_3d_viewer.jpg" alt="Synchronized 3D oblique point-cloud error view of mars2020_wheel across three methods" width="100%"/>
</p>
<p align="center"><sub>Synchronized 3D oblique comparison of <code>mars2020_wheel</code> rendered with the same GT-distance color scale (green ≤ 0.5 mm, cyan 0.5–1.0 mm, yellow 1–5 mm, orange 5–20 mm, red &gt; 20 mm). Deep spoked hub cavities largely cleared by <code>VLM-Harness</code> (<code>R@1mm 84.38%</code>, <code>CD 1.50 mm</code>).</sub></p>

### Full 1 mm TSDF reconstructions & GT error heatmaps

<p align="center">
  <img src="docs/results_20261224/mars2020_wheel_full.jpg" alt="mars2020_wheel 1 mm TSDF reconstruction and GT error heatmap" width="100%"/>
</p>
<p align="center"><sub><strong><code>mars2020_wheel</code> (top view).</strong> Deep wheel-hub spokes and self-occluding cavity filled by <code>VLM-Harness</code> (84.38% Full-GT <code>R@1mm</code>, 1.50 mm Chamfer L1).</sub></p>

<p align="center">
  <img src="docs/results_20261224/tless_obj08_full.jpg" alt="tless_obj08 1 mm TSDF reconstruction and GT error heatmap" width="100%"/>
</p>
<p align="center"><sub><strong><code>tless_obj08</code> (top view).</strong> Four deep blind holes and narrow cross slot (visible GT ceiling 66.32%); <code>VLM-Harness</code> reaches 59.88% Full-GT / 84.88% Visible-GT <code>R@1mm</code>.</sub></p>

<p align="center">
  <img src="docs/results_20261224/simjeb_bracket6_full.jpg" alt="simjeb_bracket6 1 mm TSDF reconstruction and GT error heatmap" width="100%"/>
</p>
<p align="center"><sub><strong><code>simjeb_bracket6</code> (low-oblique view).</strong> Cantilevered underside arch and pierced bracket faces recovered continuously by <code>VLM-Harness</code> (85.89% Full-GT <code>R@1mm</code>, 0.81 mm Chamfer L1).</sub></p>

## Representation vs. reasoning ablation

On a separate development asset (`Obj 0`, excluded from the three-object generalization table), a controlled 5-condition ablation compares spatial map resolution (`2 cm` vs. `2 mm`) against planner reasoning effort (`thinking=off` vs. `thinking=high`):

<p align="center">
  <img src="docs/results_20261224/obj0_representation_ablation.jpg" alt="Obj 0 ablation comparing 2 cm vs 2 mm representation and thinking off vs high" width="100%"/>
</p>

- With a **coarse `2 cm` map**, higher reasoning effort helps (`80.95%` vs. `73.46%`, **+7.49 pp**).
- With a **fine `2 mm` surface-quality representation**, the curve flips: **`thinking=off` reaches `86.90%` Full-GT `R@1mm`** (**+7.77 pp** over `2 mm · high` at `79.13%`, **+10.25 pp** over `Direct-VLM · high` at `76.65%`) while cutting cumulative reasoning tokens from `4,601` / `4,504` / `6,140` down to **`408` (~11×–15× lower)**.

## Simulation demo

The animation below shows the earlier **H-v3** fixed-station industrial-housing simulation replay (`175` steps, `147` valid frames, `2,413,220` points, `R@2cm 93.57%`, `R@1mm 74.09%`, `Precision@1mm 99.46%`, median backward error `0.148 mm`, `STOP_SATURATED`).

<p align="center">
  <img src="docs/demo/images/h_v3_demo_preview.gif" alt="H-v3 ScanHarness autonomous 3D scanning simulation preview" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/MasterToycode/ScanHarness/releases/download/v0.2.0-preview/ScanHarness_H-v3_demo_2026-12-17.mp4"><strong>Download Full 1080p MP4 Demo (21.8 MB)</strong></a> &nbsp;·&nbsp; <a href="https://github.com/MasterToycode/ScanHarness/releases/tag/v0.2.0-preview">v0.2.0-preview Release</a> &nbsp;·&nbsp; <a href="docs/demo/README.md">H-v3 demo notes</a>
</p>

> Simulation replay only — not a real-hardware recording, independent metrology certificate, or continuous collision-safety guarantee.

## Research scope

ScanHarness studies how an embodied robot can select informative next views, recover occluded and deep-cavity geometry, and build dense 3D reconstructions while separating online planning, physical safety checks, and offline ground-truth evaluation.

- **Active scanning** pairs online surface-quality tracking with free-viewpoint geometric coverage and targeted cavity/underside recovery.
- **No online GT leakage** — reference meshes and collision-penetration audits remain strictly write-only offline checks.
- **Robot-aware execution** validates robot, turntable, and workcell feasibility before execution.
- **Multi-object generalization** evaluates across distinct non-convex CAD families rather than tuning for a single asset.

## Source and release boundary

> **Pre-publication notice:** The paper has not been published yet, and the **latest core research implementation is not publicly released**.

- The source tree preserves the earlier [`v0.1.0`](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0) public baseline (mobile-base NASA X-57 Maxwell benchmark) and its required runtime prompt (`agent_harness/prompts/global_reconstruction_v6.md`).
- Obsolete stage notes, drafts, and internal audit markdown files have been removed from `main` to keep the repository clean ahead of publication updates.
- Latest core modules, prompts, scoring weights, experiment manifests, and raw run artifacts are withheld until the experiments are frozen and the paper is published.

## Project status

- **Completed milestone:** Three-object public CAD benchmark (`mars2020_wheel`, `tless_obj08`, `simjeb_bracket6`) + `Obj 0` representation-vs-reasoning ablation.
- **Next experiments:** Multi-seed repetitions (`n=3`) with standard-deviation bars, direct ablations on external public assets, and broader non-convex object families.
- **Hardware path:** Transfer the fixed UR10e + single-axis turntable protocol to physical hardware validation.
- **Public release:** Publish the full core implementation, frozen evaluation protocol, and paper citation once the manuscript is published.

## Citation

The paper is not yet published. Until a formal citation is available, please reference the repository URL and commit hash used in any discussion.

## License

Released under the [MIT License](LICENSE).
