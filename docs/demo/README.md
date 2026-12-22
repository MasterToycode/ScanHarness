# ScanHarness H-v3 Demo

## Purpose

This page documents the latest internal group-meeting demonstration that is
included as a public research preview. The video shows an autonomous industrial
part scan in simulation with a fixed UR10e station and a single-axis turntable.

## Video

[Download the MP4 demo](ScanHarness_H-v3_demo_2026-12-17.mp4)

The recording shows the reconstruction growing during the scan, targeted fine
observations, turntable-based avoidance, and the final dense surface. It is a
simulation replay. It is not a real-hardware recording or a safety certificate.

## Milestone snapshot

The video corresponds to the 17 December 2026 group-meeting milestone.

- 175 decision steps
- 147 valid captured frames
- Approximately 2.41 million points in the final 1 mm surface reconstruction
- Full-GT recall of 93.57% at 2 cm and 74.09% at 1 mm
- Median backward error of 0.148 mm
- Zero external and zero self-penetration events in the discrete motion audit
- Termination state `STOP_SATURATED`

These numbers are preliminary simulation results. Ground truth is used only for
offline evaluation. The same-source simulation model does not establish
independent metrology accuracy or real-robot safety. The lowest-height region
remains affected by fixture occlusion.

## Public-release boundary

This document intentionally omits prompts, action schemas, scoring weights,
candidate-generation details, internal experiment manifests, and private raw
artifacts. The implementation and protocol are still changing while the paper
experiments continue. A reproducibility release will be prepared after the
experimental protocol is frozen.
