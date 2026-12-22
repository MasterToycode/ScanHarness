# ScanHarness H-v3 Demo

## Purpose

This page documents the latest simulation demonstration published as a research
preview. The video shows an autonomous industrial-part scan in simulation with
a fixed UR10e station and a single-axis turntable.

## Preview & full video

<p align="center">
  <img src="images/h_v3_demo_preview.gif" alt="H-v3 ScanHarness animated preview" width="100%"/>
</p>

<p align="center">
  <a href="ScanHarness_H-v3_demo_2026-12-17.mp4"><strong>Download full 1080p MP4 demo (21.8 MB)</strong></a>
</p>

The recording shows incremental 1 mm TSDF reconstruction during the scan,
targeted fine observations, turntable-based avoidance, and the final dense
surface. It is a simulation replay, not a real-hardware recording or a safety
certificate.

## Visual gallery

<p align="center">
  <img src="images/h_v3_demo_frame.jpg" alt="H-v3 demo keyframe" width="100%"/>
</p>

<p align="center">
  <img src="images/h_v3_pointcloud_comparison.jpg" alt="H-v3 point-cloud comparison" width="100%"/>
</p>

<p align="center">
  <img src="images/h_v3_gt_reconstruction.jpg" alt="H-v3 reconstruction and reference comparison" width="100%"/>
</p>

<p align="center">
  <img src="images/h_v3_error_heatmap.jpg" alt="H-v3 reconstruction error heatmap" width="100%"/>
</p>

## Milestone snapshot (17 December 2026)

- 175 decision steps
- 147 valid captured frames
- 2,413,220 points in the final 1 mm TSDF surface reconstruction
- Full-GT recall: 93.57% at 2 cm, 74.09% at 1 mm, 47.52% at 0.5 mm
- Point-cloud precision: 99.46% at 1 mm
- Median backward error (p50): 0.148 mm
- Chamfer L1: 2.735 mm
- Zero external and zero self-penetration events in the discrete motion audit
- Termination state: `STOP_SATURATED`

These numbers are preliminary simulation results. Ground truth is used only for
offline evaluation. The same-source simulation model does not establish
independent metrology accuracy or real-robot safety. The lowest-height region
remains affected by fixture occlusion.

## Public-release boundary

The paper has not yet been published, and the newest core implementation is
still under active experimentation and is not included in this public snapshot.
This document omits latest prompts, action schemas, scoring weights,
candidate-generation details, experiment manifests, and raw run artifacts. A
full reproducibility release will follow once the experimental protocol is
frozen and the paper is published.
