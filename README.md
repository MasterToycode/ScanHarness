<div align="center">

# ScanHarness

**Embodied metrology for autonomous active 3D scanning**

[![Research status](https://img.shields.io/badge/status-research%20preview-0F766E?style=flat-square)](docs/demo/README.md)
[![Latest demo](https://img.shields.io/badge/demo-H--v3%20simulation-0F766E?style=flat-square)](docs/demo/ScanHarness_H-v3_demo_2026-12-17.mp4)
[![Baseline release](https://img.shields.io/badge/baseline-v0.1.0-334155?style=flat-square)](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0)
[![Platform](https://img.shields.io/badge/platform-Isaac%20Sim-475569?style=flat-square)](https://developer.nvidia.com/isaac/sim)
[![License](https://img.shields.io/badge/license-MIT-64748B?style=flat-square)](LICENSE)

[Demo](#latest-demo) &nbsp;·&nbsp; [Results](#current-results) &nbsp;·&nbsp; [Visual results](#visual-results) &nbsp;·&nbsp; [Research scope](#research-scope) &nbsp;·&nbsp; [Status](#project-status)

</div>

---

## Latest demo

<p align="center">
  <img src="docs/demo/images/h_v3_demo_preview.gif" alt="H-v3 ScanHarness autonomous 3D scanning simulation preview" width="100%"/>
</p>

<p align="center">
  <sub>Simulation replay of a fixed UR10e metrology station and single-axis turntable. The recording shows incremental 1 mm TSDF growth across 147 valid frames, targeted fine observations, turntable-based avoidance, and the final 2.41M-point surface.</sub><br/>
  <a href="docs/demo/ScanHarness_H-v3_demo_2026-12-17.mp4"><strong>Download Full 1080p MP4 Demo (21.8 MB)</strong></a> &nbsp;·&nbsp; <a href="docs/demo/README.md">Demo notes &amp; measurement boundary</a>
</p>

> The demo is a simulation replay, not a real-hardware recording, an independent metrology certificate, or a continuous collision-safety guarantee.

## Current results

The table below is a preliminary simulation snapshot (17 December 2026) documenting progress while experiments remain active and the paper is unpublished.

| Measure | H-v3 simulation snapshot |
| :--- | ---: |
| Decision steps | 175 |
| Valid captured frames | 147 |
| Final surface representation | 1 mm TSDF, 2,413,220 points |
| Full-GT recall at 2 cm | 93.57% |
| Full-GT recall at 1 mm | 74.09% |
| Full-GT recall at 0.5 mm | 47.52% |
| Point-cloud precision at 1 mm | 99.46% |
| Median backward error (p50) | 0.148 mm |
| Chamfer L1 | 2.735 mm |
| Discrete motion audit | 0 external / 0 self-penetration events |
| Stop state | `STOP_SATURATED` |

`STOP_SATURATED` indicates that measured gain saturated; it is not a final completion claim. The lowest-height region remains affected by fixture occlusion, and the evaluation protocol is still exploratory.

## Visual results

The figures below are selected from the same H-v3 run shown in the demo above.

<p align="center">
  <img src="docs/demo/images/h_v3_pointcloud_comparison.jpg" alt="Point-cloud comparison across Direct GPT, H-Greedy, and H-v3" width="100%"/>
</p>

<p align="center"><sub><strong>Point-cloud comparison.</strong> Direct GPT control, geometric greedy baseline (<code>H-Greedy</code>), and <code>H-v3</code> rendered from matched front- and rear-oblique views using the same GT-to-reconstruction error bands.</sub></p>

<p align="center">
  <img src="docs/demo/images/h_v3_gt_reconstruction.jpg" alt="H-v3 reconstruction compared with reference ground truth" width="100%"/>
</p>

<p align="center"><sub><strong>GT-colored surface coverage.</strong> Reference industrial-part surface colored by nearest distance to the <code>H-v3</code> reconstruction across four views (300,000 uniform GT samples). The fixture-obscured bottom region accounts for the main remaining gap.</sub></p>

<p align="center">
  <img src="docs/demo/images/h_v3_error_heatmap.jpg" alt="H-v3 four-view reconstruction error heatmap" width="100%"/>
</p>

<p align="center"><sub><strong>Four-view reconstruction error map.</strong> Exact nearest-surface distance from all 2,413,220 reconstructed TSDF points to the reference mesh (median 0.148 mm; 99.46% within 1 mm).</sub></p>

## Research scope

ScanHarness studies how an embodied robot can select the next informative observation, recover missing geometric evidence, and build a dense 3D reconstruction while keeping online planning, motion safety, and offline evaluation separate.

- **Active scanning** combines broad coverage with targeted re-observation of regions where geometric evidence remains weak.
- **Quality feedback** turns incomplete observations into actionable follow-up views without exposing offline ground truth to the online loop.
- **Robot-aware execution** checks candidate observations against the robot, turntable, and workcell before execution.
- **Reconstruction and audit** report geometric quality and physical-safety evidence as separate outputs.

The current high-precision direction uses a fixed UR10e station and a single-axis turntable to isolate metrology calibration from mobile-base localization error.

## Source and release boundary

> **Pre-publication notice:** The paper has not been published yet, and the **latest core research implementation is not publicly released**.

This public repository serves as a clean research preview:

- The source tree preserves the earlier [`v0.1.0`](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0) baseline release and its required runtime prompt configuration (`agent_harness/prompts/global_reconstruction_v6.md`).
- Obsolete stage notes, drafts, and internal audit markdown files have been removed from the default branch to keep the repository clean ahead of future publication updates.
- Latest core modules, prompts, scoring weights, experiment manifests, and raw run artifacts are withheld until the paper is published and the experiments are frozen.

Interfaces, configurations, and preliminary metrics may change before the final camera-ready code release.

## Project status

- **Current milestone:** H-v3 fixed-station simulation with fine re-observation, 1 mm dense TSDF reconstruction, and discrete motion auditing.
- **Next experiments:** Reduce fixture occlusion via a narrower fixture or a second object pose, and evaluate additional industrial parts.
- **Hardware path:** Transfer the fixed-station protocol to a physical UR10e and single-axis turntable.
- **Public release:** Publish the full core implementation, cleaned evaluation protocol, and paper citation once the manuscript is accepted/published.

## Citation

The paper is not yet published. Until a formal citation is available, please reference the repository URL and commit hash used in any discussion.

## License

Released under the [MIT License](LICENSE).
