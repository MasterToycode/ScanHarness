# ScanHarness

## Embodied metrology for autonomous 3D scanning

ScanHarness is a research and graduate-course project on high-precision autonomous
3D scanning of industrial parts. The project studies how a robot can decide where
to observe next, recover missing geometric evidence, and stop only when the scan
has reached a useful quality level.

The current research direction uses a fixed UR10e metrology station with a
single-axis turntable. This removes mobile-base localization from the first
high-precision experiments and gives the study a repeatable calibration and
motion boundary.

> **Research preview**  The experiments and paper are still in progress. This
> README is intentionally written at the system level. Core planning logic,
> prompts, experiment manifests, private data, and implementation details are
> not documented here and may change before a public release.

## What the system studies

- **Autonomous view selection**  The scanner combines broad scene coverage with
  targeted re-observation of regions whose geometric evidence is still weak.
- **Multi-scale feedback**  Coarse environmental information supports planning,
  while a finer online quality representation guides additional measurements.
- **Robot-aware execution**  Candidate observations are checked against the
  robot, the turntable, and the workcell before execution.
- **Reconstruction and audit**  Captured frames are fused into a dense surface
  representation. Reconstruction quality and physical safety are evaluated as
  separate evidence streams.
- **Vision-language supervision**  A vision-language controller receives a
  compact description of the current scan state and proposes the next allowed
  action. Actions are validated by the execution layer before they can affect
  the simulator.

The central design principle is simple. A geometric signal should correspond to
an observable failure mode and to a feasible corrective observation.

## Current progress

The following is a **preliminary simulation snapshot** from the 17 December 2026
group-meeting review. It is provided to show project progress, not as a final
paper claim.

| Item | Current snapshot |
| --- | --- |
| Configuration | Fixed UR10e and single-axis turntable |
| Decision steps | 175 |
| Valid captured frames | 147 |
| Reconstruction | 1 mm boundary-preserving TSDF, about 2.41 million points |
| Full-GT recall at 2 cm | 93.57% |
| Full-GT recall at 1 mm | 74.09% |
| Median backward error | 0.148 mm |
| Discrete motion audit | 0 external and 0 self-penetration events |
| Stop state | `STOP_SATURATED` |

The run ended because the measured gain saturated. It did not satisfy a final
completion claim. The protocol is exploratory, the ground truth is used only in
offline evaluation, and the result comes from simulation with a same-source
ground-truth model. The lowest-height region remains limited by fixture
occlusion, which is part of the next experiment rather than a result to hide.

## Demo status

The latest internal demo follows the same milestone. It shows the reconstruction
growing during the scan, targeted fine observations, turntable-based avoidance,
and the final dense surface. The footage is a simulation replay rather than a
real-hardware recording. The public preview and its interpretation notes are
available in [the demo package](docs/demo/README.md).

## What is public in this snapshot

This repository currently serves as a research record and course project.
Interfaces, scripts, configurations, and experiment outputs may be reorganized
while the study is running. A clean reproducibility release will be prepared
after the experimental protocol and paper results are frozen.

The public README therefore focuses on:

1. the research question and system boundary,
2. the evidence available in the current simulation milestone,
3. the limitations that matter when interpreting the numbers, and
4. the planned path to real-hardware validation and cross-object evaluation.

Please do not treat the current repository as a turnkey package or infer the
final method from internal module names. Some implementation material is kept
out of the public description to protect the ongoing paper work.

## Planned next steps

1. Reduce fixture occlusion with a narrower fixture or a second object pose.
2. Transfer the fixed-station protocol to a UR10e and single-axis turntable.
3. Evaluate the same workflow on multiple industrial objects and failure modes.
4. Freeze a documented protocol, then release the appropriate code, data, and
   paper citation.

## Development record

Development is tracked through commits and pull requests so that the course
submission and research milestones remain auditable. Experimental branches may
contain incomplete or non-reproducible work. Changes to the experiment code are
deliberately kept separate from this documentation update.

## Citation

The paper citation will be added after submission. Until then, please cite the
repository as **ScanHarness, MasterToycode** and include the commit used for any
discussion or comparison.

## Contact

Questions about collaboration, the eventual release, or use of the results can
be raised through the repository issue tracker after the public release policy
has been finalized.
