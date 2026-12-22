<div align="center">

# ScanHarness

**Embodied metrology for autonomous active 3D scanning**

[![Research status](https://img.shields.io/badge/status-research%20preview-0F766E?style=flat-square)](docs/demo/README.md)
[![Latest demo](https://img.shields.io/badge/demo-H--v3%20simulation-0F766E?style=flat-square)](docs/demo/ScanHarness_H-v3_demo_2026-12-17.mp4)
[![Platform](https://img.shields.io/badge/platform-Isaac%20Sim-475569?style=flat-square)](https://developer.nvidia.com/isaac/sim)
[![License](https://img.shields.io/badge/license-MIT-64748B?style=flat-square)](LICENSE)

[Demo](#latest-demo) &nbsp;·&nbsp; [Results](#current-results) &nbsp;·&nbsp; [Research scope](#research-scope) &nbsp;·&nbsp; [Status](#project-status)

</div>

---

## Latest demo

<p align="center">
  <a href="docs/demo/ScanHarness_H-v3_demo_2026-12-17.mp4"><strong>Download the latest 1080p H-v3 demo</strong></a>
</p>

<p align="center">
  <sub>Simulation replay of a fixed UR10e metrology station and single-axis turntable. The recording shows the reconstruction growing during the scan, targeted fine observations, turntable-based avoidance, and the final dense surface.</sub>
</p>

<p align="center">
  <a href="docs/demo/README.md">Read the demo notes and measurement boundary</a>
</p>

The demo is a simulation replay. It is not a real-hardware recording, an
independent metrology certificate, or a continuous collision-safety guarantee.

## Current results

The table below is a preliminary snapshot from the 17 December 2026 group
meeting. It is included to document project progress while the experiments and
paper remain in progress.

| Measure | H-v3 simulation snapshot |
| :--- | ---: |
| Decision steps | 175 |
| Valid captured frames | 147 |
| Final surface representation | 1 mm, about 2.41M points |
| Full-GT recall at 2 cm | 93.57% |
| Full-GT recall at 1 mm | 74.09% |
| Median backward error | 0.148 mm |
| Discrete motion audit | 0 external / 0 self-penetration events |
| Stop state | `STOP_SATURATED` |

`STOP_SATURATED` means that measured gain saturated. It is not a final
completion claim. The lowest-height region remains affected by fixture
occlusion, and the protocol is still exploratory.

## Research scope

ScanHarness studies how a robot can choose the next useful observation, recover
missing geometric evidence, and produce a dense 3D reconstruction while keeping
motion and evaluation evidence separate.

- **Active scanning** combines broad coverage with targeted re-observation of
  regions whose geometric evidence remains weak.
- **Quality feedback** turns incomplete observations into actionable follow-up
  views without exposing offline ground truth to the online loop.
- **Robot-aware execution** checks candidate observations against the robot,
  turntable, and workcell before execution.
- **Reconstruction and audit** report geometric quality and physical-safety
  evidence as separate outputs.

The current high-precision direction uses a fixed UR10e station and a
single-axis turntable. This removes mobile-base localization from the first
metrology experiments and establishes a repeatable calibration boundary.

## Source and release boundary

The implementation remains in this repository's `main` branch. The source tree
is the project record, while this README highlights the latest public milestone
without reproducing internal prompts, scoring weights, experiment manifests, or
private raw artifacts.

The current results are not a turnkey reproducibility release. Interfaces,
configurations, and experiment outputs may change while the study continues.
A cleaned protocol and paper citation will be added after the experiments are
frozen.

## Project status

- **Current milestone**  H-v3 fixed-station simulation with fine re-observation,
  dense reconstruction, and a discrete motion audit.
- **Next experiment**  Reduce fixture occlusion with a narrower fixture or a
  second object pose.
- **Hardware path**  Transfer the fixed-station protocol to a UR10e and
  single-axis turntable.
- **Generalization**  Evaluate multiple industrial objects and document failure
  modes before the paper release.

## Course submission

The course report is submitted under
[`03-Agent-Embodied/submissions`](https://github.com/CAI-testbooks/LLM-Course/tree/main/LLM-Course-Assignments-2026/03-Agent-Embodied/submissions).
It links back to this repository, the latest demo, and the preliminary result
table.

## Citation

The paper citation will be added after submission. Until then, cite the
repository and the commit used for any discussion or comparison.

## License

Released under the [MIT License](LICENSE).
