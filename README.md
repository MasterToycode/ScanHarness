# ScanHarness

**An Object-Agnostic VLM Harness for Embodied Active 3D Scanning**

[![Release](https://img.shields.io/badge/release-v0.1.0-blue.svg)](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Isaac Sim 6.2](https://img.shields.io/badge/Isaac%20Sim-6.2.0-76B900.svg)](https://developer.nvidia.com/isaac/sim)

> **Release Note (`v0.1.0`)**: This is the initial public release of **ScanHarness**, establishing the clean, reproducible M5 universal spatial harness baseline. Follow-up experiments (multi-seed ablations, nav-guard hardening, real-perception noise robustness, and 5 mm sparse TSDF integration) are actively ongoing on development branches.

---

## Overview

Autonomous 3D RGB-D scanning of large, geometrically complex objects with a mobile manipulator (differential-drive base + 6-DoF arm + wrist RGB-D camera) requires solving two tightly coupled problems: **long-horizon spatial coverage planning** and **collision-free whole-body execution**. Directly prompting Vision-Language Models (VLMs) for low-level poses or motor commands frequently collapses into execution failures, local loops, or premature termination.

**ScanHarness** decouples high-level VLM semantic reasoning from geometric perception, motion planning, and safety verification through a structured, **object-agnostic harness**:

- **Object-Agnostic Spatial Abstraction (`GenericSpatial`)**: Canonical `ObjectFrameV2` + `GenericGrid` + Fibonacci directional view sectors—zero CAD priors, zero semantic part labels, and zero hardcoded object bounding boxes during online scanning.
- **Coarse-to-Fine Active Scanning (`CoarseToFinePolicy`)**: Structured progression from geometric `COARSE` circumnavigation to VLM-guided `FINE` gap-filling with bounded `EXPAND_COARSE` fallback.
- **Strict 5-Action VLM Contract**: VLMs operate exclusively over grounded candidate pools via five typed actions (`SELECT_VIEW`, `REVISIT_REGION`, `EXPAND_CANDIDATES`, `STOP_COMPLETE`, `STOP_BLOCKED`). Direct motor, joint, or arbitrary coordinate commands are forbidden.
- **Fail-Closed Completion Verification (`CompletionGateV2`)**: Multi-pillar evidence gate combining surface coverage, directional view diversity, frontier exhaustion, reliability, and marginal gain—preventing premature VLM hallucinations of completion.
- **Strictly Isolated Offline Evaluation (`offline_eval/`)**: Ground-truth meshes never enter online mapping, candidate generation, VLM prompting, or completion gating; evaluation and whole-body clearance auditing run strictly write-only/offline.

---

## Demo & Visual Showcase

<p align="center">
  <img src="docs/assets/demo_splitscreen_hero.png" alt="ScanHarness Real-Physics Split-Screen Demo" width="100%"/>
</p>

<p align="center">
  <em>100% real-physics Isaac Sim 6.2 playback (left: Carter mobile base + UR10e arm scanning a full-scale 2.71 m NASA X-57 Maxwell) synchronized with live 5 mm sparse TSDF reconstruction and camera trajectory (right).</em><br/>
  <strong><a href="https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0">Watch / Download the Full 1080p Real-Physics Demo Video (GitHub Release v0.1.0)</a></strong>
</p>

### 5 mm Sparse TSDF Reconstruction Showcase (NASA X-57 Maxwell)

| Isometric View | Side Profile | Underside (`-Z`) Coverage |
| :---: | :---: | :---: |
| <img src="docs/assets/tsdf_iso.png" alt="Isometric 5mm TSDF" width="100%"/> | <img src="docs/assets/tsdf_side.png" alt="Side Profile 5mm TSDF" width="100%"/> | <img src="docs/assets/tsdf_bottom.png" alt="Underside 5mm TSDF" width="100%"/> |

### Harness vs. Direct VLM Control

| ScanHarness (`H`) — Complete 360° Circumnavigation | Direct VLM (`D`) — Missing Wingtips & Tail |
| :---: | :---: |
| <img src="docs/assets/compare_harness_tsdf.png" alt="Harness TSDF Reconstruction" width="100%"/> | <img src="docs/assets/compare_direct_tsdf.png" alt="Direct VLM TSDF Reconstruction" width="100%"/> |

---

## Latest Quantitative Benchmark (2026-12-05 Zero-Clipping Suite)

Evaluated on full-scale **NASA X-57 Maxwell** (`2.10 × 2.71 × 0.76 m`, `4.744 m²` surface area) with `100,000` deterministic ground-truth surface samples (`seed=0`) and a write-only `400k`-point whole-body GT clearance monitor across all physics ticks.

### 1. Main Zero-Clipping Benchmark (`lift = 0.45 m`, 0 GT Penetrations Across 39,761 Combined Physics Ticks)

| Arm / Model | Views (Calls) | Quadrants | GT Penetrations (`min_clear`) | Termination | Online 2 cm Voxel `R@2cm` / `R@4cm` | 5 mm Sparse TSDF `R@2cm` | 5 mm TSDF `P@2cm` / `F@2cm` | TSDF `Chamfer L1` / `bwd p50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H · GPT-6Astra (`v2`)** | 20 (30) | 4 / 4 | **0** (`+154.9 mm`) | `STOP_BLOCKED` | **91.67%** / **98.59%** | **90.08%** *(live)* | 92.82% / 91.42% | 8.78 mm / 6.10 mm |
| **H · GPT-6Astra (`v3 inf-fix`)** | 22 (32) | 4 / 4 | **0** (`+39.9 mm`) | `STOP_EXECUTION_FAILURE` | **86.72%** / **96.57%** | **82.53%** *(live)* | 83.76% / 83.14% | 11.97 mm / 7.52 mm |
| *H · GPT-6Astra (Mean ± SD, n=2)* | *21.0 ± 1.4* | *4 / 4 (100%)* | ***0*** | — | ***89.20% ± 3.50%*** / *97.58% ± 1.43%* | ***86.30% ± 5.33%*** | *88.29% / 87.28%* | *10.38 mm / 6.81 mm* |
| **D · GPT-6Astra (Direct, no harness)** | 1 (3) | 1 / 4 | 0 (`+165.9 mm`) | `STOP_EXECUTION_FAILURE` | 18.24% / 26.11% | 13.99% *(live)* | 99.98% / 24.55% | 157.12 mm / 1.00 mm |
| **H · DeepSeek (`floor_fix`)** | 53 (71) | 4 / 4 | **0** (`+124.9 mm`) | **`STOP_NO_PROGRESS`** | **90.38%** / **98.05%** | **92.10%** *(replay)* | **98.85%** / **95.36%** | **5.32 mm** / **2.20 mm** |

- **Harness Advantage (`H·GPT-6Astra` vs. paired `D·GPT-6Astra`)**: **+71.0 pp (4.9×)** on online 2 cm VoxelMap `R@2cm` and **+72.3 pp (6.2×)** on 5 mm Sparse TSDF `R@2cm`. Direct VLM failed 0/3 motion attempts at spawn, whereas the Harness achieved 100% 4/4-quadrant circumnavigation with zero whole-body penetrations.
- **High-Precision Autonomous Termination (`H·DeepSeek`)**: Reached `STOP_NO_PROGRESS` autonomously after 53 valid views with **0 GT penetrations** across 20,780 physics ticks (`min_clear = +124.9 mm`), yielding a `165,763`-point / `312,263`-triangle 5 mm TSDF mesh at **`R@1cm = 84.92%`**, **`R@2cm = 92.10%`**, **`F@2cm = 95.36%`**, and **`Chamfer L1 = 5.32 mm`** (`bwd p50 = 2.20 mm`).

### 2. Controlled Fixture-Height Ablation (`lift = 0.65 m`, `H · GPT-6Astra`)

| Arm / Fixture Height | Views (Calls) | Quadrants | Termination | Online Voxel `R@2cm` / `F@2cm` | Underside (`-Z`) `R@2cm` (Voxel / TSDF) | 5 mm TSDF `R@2cm` / `F@2cm` | TSDF `Chamfer L1` / `bwd p50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H · GPT-6Astra (`lift = 0.65 m`)** | 32 (49) | 4 / 4 | **`STOP_NO_PROGRESS`** | **92.42%** / **88.13%** | **92.22%** / **89.05%** | 89.91% / **92.77%** | 8.50 mm / 5.44 mm |

- Raising the target fixture from `0.45 m` to `0.65 m` improved underside (`-Z`) recall by **+14.0 pp** (reaching `92.22%` voxel / `89.05%` TSDF) and achieved the highest online voxel recall (`92.42%`) with autonomous `STOP_NO_PROGRESS`. *(Audit note: 1 early `19.9 mm` conservative elbow-sphere graze occurred during linear joint-space retract while the true elbow axis remained `+60.1 mm` outside the mesh skin.)*

---

## System Architecture

ScanHarness is organized into **5 strictly decoupled layers**:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 5. scripts/ & visualization/                                            │
│    Experiment runners, Open3D live viewer, 5mm TSDF & video pipelines   │
├─────────────────────────────────────────────────────────────────────────┤
│ 4. offline_eval/                                                        │
│    Strictly isolated GT evaluation (R@1/2/4cm, P, F1, Chamfer)          │
│    (Zero GT leakage into online mapping, candidates, VLM, or gate)      │
├─────────────────────────────────────────────────────────────────────────┤
│ 3. agent_harness/                                                       │
│    World Model · GenericSpatial · CoarseToFinePolicy · Candidate Pool   │
│    5-Action VLM Contract · CompletionGateV2 · OpenAI-compatible Client  │
├─────────────────────────────────────────────────────────────────────────┤
│ 2. m2b/                                                                 │
│    Isaac Sim 6.2 interface · Carter + UR10e physics · Dual Target/Env   │
│    3D VoxelMap · A* base planner · IK & clearance/safety filters        │
├─────────────────────────────────────────────────────────────────────────┤
│ 1. rgbd_recon/                                                          │
│    Pure-NumPy RGB-D back-projection · Camera geometry · URDF FK · I/O   │
│    (Zero Isaac Sim imports — fully testable in standard Python)         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Compute & Resource Usage

All benchmark runs were executed on a single local workstation:

| Resource | Specification / Observed Usage |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5070 Ti (16 GB VRAM) |
| **Simulator & Runtime** | NVIDIA Isaac Sim 6.2.0, Python 3.12, Windows 11 |
| **Core Libraries** | NumPy 2.3, SciPy 1.17, Open3D 0.20, Pillow, PyYAML |
| **H · GPT-6Astra (`n=2`, `lift=0.45 m`)** | 20–22 valid views · 30–32 VLM calls · 0.91–0.97M total tokens · 53.0–57.7 min wall time |
| **H · DeepSeek (`lift=0.45 m`)** | 53 valid views · 71 VLM calls · 1.93M total tokens · 113.7 min wall time |
| **H · GPT-6Astra (`lift=0.65 m`)** | 32 valid views · 49 VLM calls · 1.48M total tokens · 91.3 min wall time |

---

## Quick Start & Reproducibility

### 1. Clone & Install Core Dependencies

```bash
git clone https://github.com/MasterToycode/ScanHarness.git
cd ScanHarness
pip install -r requirements.txt
```

### 2. Run the Isaac-Free Unit Test Suite

The entire harness, geometry, world-model, candidate-pool, and completion-gate stack can be verified without Isaac Sim:

```bash
python -m unittest discover -s tests -q
```

### 3. Configure VLM API Credentials (Environment Variables)

ScanHarness never hardcodes API keys. Set your OpenAI-compatible credentials via environment variables before running live VLM experiments:

```bash
# Example (PowerShell)
$env:DEEPSEEK_API_KEY="your-api-key"
# Or for OpenAI-compatible endpoints
$env:OPENAI_API_KEY="your-api-key"
$env:OPENAI_BASE_URL="https://your-endpoint/v1"
```

### 4. Full Closed-Loop Simulation (Isaac Sim 6.2.0)

Full mobile-manipulator scanning requires **NVIDIA Isaac Sim 6.2.0** (Python 3.12) and the scene USD/mesh assets (excluded from git to keep repository clones lightweight; NASA X-57 Maxwell is public domain via NASA 3D Resources). Launch experiment scripts under `scripts/` using your Isaac Sim Python environment:

```bash
# Example using Isaac Sim 6.2 Python
<ISAAC_SIM_PYTHON> scripts/run_m4_2_live_scan.py --help
```

---

## Roadmap & Paper Series

- **`v0.1.0` (Current Public Release)**: Clean M5 object-agnostic universal spatial harness baseline (`GenericSpatial`, `CoarseToFinePolicy`, 5-action VLM contract, fail-closed `CompletionGateV2`, isolated `offline_eval`, and 1,800+ Isaac-free unit tests).
- **`v0.2.0` (In Progress on `feat/m5-nav-guard-tsdf`)**: Dynamic embodiment bounds, multi-layer navigation guard, write-only whole-body GT mesh clearance monitor, offline 5 mm `ScalableTSDFVolume` reconstruction, and 100% real-physics split-screen video pipeline (2,104+ unit tests).
- **Planned Research Milestones**: Multi-seed & multi-pose statistical benchmarks across diverse object categories, completion-gate threshold calibration, and sim-to-real perception robustness (replacing oracle segmentation with noisy RGB-D depth & open-vocabulary segmentation).

---

## License & Acknowledgements

Released under the [MIT License](LICENSE). Copyright © 2026 Junze Ye.

- Built on **NVIDIA Isaac Sim 6.2** and **Open3D**.
- Aircraft benchmark geometry uses the public-domain **NASA X-57 Maxwell** 3D model.
