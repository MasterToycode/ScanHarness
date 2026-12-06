<div align="center">

# ScanHarness

**An Object-Agnostic VLM Harness for Embodied Active 3D Scanning**

[![Release](https://img.shields.io/badge/release-v0.1.0-1B365D.svg)](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0)
[![Tests](https://img.shields.io/badge/tests-2%2C057%20passing-009E73.svg)](#quick-start--reproducibility)
[![Python 3.12](https://img.shields.io/badge/python-3.12-0072B2.svg)](https://www.python.org/)
[![Isaac Sim 6.2](https://img.shields.io/badge/Isaac%20Sim-6.2.0-76B900.svg)](https://developer.nvidia.com/isaac/sim)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B.svg)](LICENSE)

[Demo](#demo) · [Architecture](#method--system-architecture) · [Results](#latest-benchmark--3d-reconstruction-results) · [Quick Start](#quick-start--reproducibility) · [Roadmap](#repository-layout-roadmap--citation)

</div>

---

## Demo

<p align="center">
  <img src="docs/assets/demo_preview.gif" alt="ScanHarness Real-Physics Split-Screen Active 3D Scanning Demo" width="100%"/>
</p>

<p align="center">
  <em>100% real-physics Isaac Sim 6.2 playback (Carter mobile base + UR10e arm scanning a full-scale 2.71 m NASA X-57 Maxwell) synchronized with live 5 mm sparse TSDF reconstruction (53 views, 92.10% R@2cm, 0 whole-body penetrations, autonomous <code>STOP_NO_PROGRESS</code>).</em><br/>
  <strong><a href="https://github.com/MasterToycode/ScanHarness/releases/download/v0.1.0/demo_m5_floor_fix_tsdf.mp4">Download Full 1080p H.264 Video (MP4, 14.3 MB)</a></strong> · <a href="https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0">GitHub Release v0.1.0</a>
</p>

---

## Overview

Autonomous RGB-D 3D reconstruction of large, complex structures with a wheeled mobile manipulator requires jointly solving long-horizon spatial coverage and collision-free whole-body execution. Directly prompting Vision-Language Models (VLMs) for low-level poses or motor commands routinely collapses into kinematic failures, local loops, or premature completion hallucinations. **ScanHarness** decouples semantic VLM decision-making from geometry, motion planning, and safety verification through an object-agnostic harness—lifting online 2 cm Voxel `R@2cm` by **+71.0 pp (4.9×)** and 5 mm TSDF `R@2cm` by **+72.3 pp (6.2×)** over paired Direct VLM control with zero whole-body penetrations.

---

## Method & System Architecture

<p align="center">
  <img src="docs/assets/fig1_architecture.png" alt="ScanHarness Closed-Loop System Architecture" width="100%"/>
</p>

- **`GenericSpatial` (Object-Agnostic World Abstraction)**: Builds a canonical `ObjectFrameV2`, uniform `GenericGrid`, and Fibonacci directional view sectors purely from online RGB-D observations—no CAD priors, no semantic part labels, and no hardcoded bounding boxes.
- **`CoarseToFinePolicy` (Structured Active Exploration)**: Progresses deterministically from geometric `COARSE` circumnavigation to VLM-guided `FINE` gap-filling, with bounded `EXPAND_COARSE` fallback when local coverage stalls.
- **Strict 5-Action VLM Contract**: Constrains VLM outputs to five typed actions over grounded candidate pools (`SELECT_VIEW`, `REVISIT_REGION`, `EXPAND_CANDIDATES`, `STOP_COMPLETE`, `STOP_BLOCKED`); direct joint, base, or free-form coordinate commands are forbidden.
- **Fail-Closed `CompletionGateV2` & Isolated GT Evaluation**: Requires five independent evidence pillars (surface coverage, view-direction diversity, frontier exhaustion, reliability, and marginal gain) before accepting termination, while `offline_eval/` and whole-body GT clearance auditing remain strictly isolated from online loops.

---

## Latest Benchmark & 3D Reconstruction Results

> **Release Scope (`v0.1.0`)**: The figures and table below report our strictly latest **2026-12-05 zero-clipping benchmark** on full-scale **NASA X-57 Maxwell** (`2.10 × 2.71 × 0.76 m`, `4.744 m²` surface area; `100,000` deterministic GT samples, `seed=0`; write-only `400k`-pt whole-body GT clearance monitor). This is the initial `v0.1.0` public release and benchmark results will be continuously updated as multi-seed and cross-object studies complete.

<p align="center">
  <img src="docs/assets/fig2_benchmark.png" alt="2026-12-05 Zero-Clipping NASA X-57 Benchmark Results" width="100%"/>
</p>
<p align="center">
  <em><strong>Figure 2.</strong> Quantitative evaluation on full-scale NASA X-57 Maxwell (2026-12-05 zero-clipping suite): (a) Harness vs. paired Direct VLM at <code>lift = 0.45 m</code> (+71.0 pp Voxel / +72.3 pp TSDF gain, 0 GT penetrations), (b) fixture-height ablation (<code>0.45 m</code> vs. <code>0.65 m</code>, +14.0 pp underside <code>-Z</code> recall), and (c) 5 mm sparse TSDF quality profile for <code>H·DeepSeek</code>.</em>
</p>

<p align="center">
  <img src="docs/assets/fig3_pointcloud_plate.png" alt="5 mm Sparse TSDF 3D Reconstruction Visual Plate" width="100%"/>
</p>
<p align="center">
  <em><strong>Figure 3.</strong> 5 mm sparse TSDF reconstruction visual plate of NASA X-57 Maxwell: (a) isometric view, (b) side profile, (c) underside (<code>-Z</code>) belly and under-wing coverage, and (d) scale-matched comparison of ScanHarness vs. Direct VLM showing complete wingtip/tail recovery.</em>
</p>

### Quantitative Summary (NASA X-57 Zero-Clipping Benchmark, 2026-12-05)

| Arm / Configuration | Lift | Views (Calls) | Quadrants | GT Penetrations | Voxel `R@2cm` | TSDF `R@2cm` | TSDF `F@2cm` | Bottom `-Z` `R@2cm` (Vox / TSDF) | TSDF `Chamfer L1` / `bwd p50` | Termination |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **H · DeepSeek** | `0.45 m` | 53 (71) | 4 / 4 | **0** (`+124.9 mm`) | 90.38% | **92.10%** | **95.36%** | 77.15% / 82.42% | **5.32 mm** / **2.20 mm** | `STOP_NO_PROGRESS` |
| **H · GPT-6Astra (`n=2`)** | `0.45 m` | 21.0 ± 1.4 (30–32) | 4 / 4 | **0** (`+39.9` / `+154.9 mm`) | 89.20% ± 3.50% | 86.30% ± 5.33% | 87.28% | 78.26% / 74.90% | 10.38 mm / 6.81 mm | `STOP_BLOCKED` / `EXEC_FAIL` |
| **D · GPT-6Astra (Direct)** | `0.45 m` | 1 (3) | 1 / 4 | 0 (`+165.9 mm`) | 18.24% | 13.99% | 24.55% | 9.90% / 7.87% | 157.12 mm / 1.00 mm | `STOP_EXECUTION_FAILURE` |
| **H · GPT-6Astra (Ablation)** | `0.65 m` | 32 (49) | 4 / 4 | 1 graze\* (`-19.9 mm`) | **92.42%** | 89.91% | 92.77% | **92.22%** / **89.05%** | 8.50 mm / 5.44 mm | `STOP_NO_PROGRESS` |

<sub>*In the <code>lift = 0.65 m</code> ablation, 1 early <code>19.9 mm</code> conservative elbow-sphere graze occurred during linear joint-space retract while the true elbow axis stayed <code>+60.1 mm</code> outside the mesh skin. All four <code>lift = 0.45 m</code> runs recorded 0 whole-body GT penetrations across 39,761 combined physics ticks.</sub>

---

## Quick Start & Reproducibility

### 1. Isaac-Free Verification (2,057 Unit Tests)

All geometry, world-model, spatial-abstraction, candidate-pool, policy, and completion-gate modules run without Isaac Sim:

```bash
git clone https://github.com/MasterToycode/ScanHarness.git
cd ScanHarness
pip install -r requirements.txt
python -m unittest discover -s tests -q
```

### 2. Full Closed-Loop Simulation (Isaac Sim 6.2.0)

Full mobile-manipulator physics simulation requires **NVIDIA Isaac Sim 6.2.0** (Python 3.12) and the scene USD/mesh assets (excluded from git to keep clones lightweight; NASA X-57 Maxwell is public domain via NASA 3D Resources). Configure VLM credentials via environment variables (never hardcoded):

```powershell
# PowerShell — configure OpenAI-compatible VLM credentials
$env:DEEPSEEK_API_KEY="your-api-key"
# Optional custom OpenAI-compatible endpoint
$env:OPENAI_API_KEY="your-api-key"
$env:OPENAI_BASE_URL="https://your-endpoint/v1"

# Launch with Isaac Sim 6.2 Python
<ISAAC_SIM_PYTHON> scripts/run_m4_2_live_scan.py --help
```

### 3. Compute & Resource Budget

| Resource / Run | Specification / Observed Cost |
| :--- | :--- |
| **Workstation** | NVIDIA RTX 5070 Ti (16 GB VRAM) · Windows 11 · Isaac Sim 6.2.0 · Python 3.12 |
| **Core Stack** | NumPy 2.3 · SciPy 1.17 · Open3D 0.20 · Pillow · PyYAML · OpenAI Python SDK |
| **H · GPT-6Astra (`lift = 0.45 m`, `n=2`)** | 20–22 valid views · 30–32 VLM calls · 0.91–0.97M total tokens · 53.0–57.7 min |
| **H · DeepSeek (`lift = 0.45 m`)** | 53 valid views · 71 VLM calls · 1.93M total tokens · 113.7 min |
| **H · GPT-6Astra (`lift = 0.65 m`)** | 32 valid views · 49 VLM calls · 1.48M total tokens · 91.3 min |

---

## Repository Layout, Roadmap & Citation

```text
ScanHarness/
├── rgbd_recon/        # Layer 1: Pure-NumPy RGB-D back-projection, camera geometry, URDF FK, PLY/NPZ I/O
├── m2b/               # Layer 2: Isaac Sim 6.2 interface, Carter + UR10e physics, dual 3D VoxelMap, A* & IK
├── agent_harness/     # Layer 3: GenericSpatial, CoarseToFinePolicy, 5-action VLM contract, CompletionGateV2
├── offline_eval/      # Layer 4: Strictly isolated GT evaluation (R@1/2/4cm, Precision, F1, Chamfer)
├── scripts/           # Layer 5: Experiment runners, live cloud viewer, offline TSDF & demo utilities
├── visualization/     # Open3D interactive point-cloud and trajectory viewers
├── configs/           # Harness, policy, and completion-gate YAML/JSON configs
├── tests/             # 2,057 Isaac-free unit & integration tests
└── docs/assets/       # Curated publication figures and flicker-free demo preview
```

### Roadmap

- **`v0.1.0` (Current Public Release)**: Clean M5 object-agnostic universal spatial harness baseline, 2,057 Isaac-free unit tests, zero-clipping NASA X-57 benchmark, and 1080p real-physics demo release.
- **`v0.2.0` (In Progress on `feat/m5-nav-guard-tsdf`)**: Dynamic embodiment bounds, multi-layer navigation guard, write-only 400k-pt whole-body GT mesh clearance monitor, offline 5 mm `ScalableTSDFVolume` pipeline, and real-physics split-screen renderer (2,104+ unit tests).
- **`v0.3.0` (Planned)**: Multi-seed & multi-pose statistical benchmarks across diverse object categories, completion-gate threshold calibration, and sim-to-real perception robustness (noisy depth & open-vocabulary segmentation).

### Citation

```bibtex
@software{ye2026scanharness,
  author       = {Junze Ye},
  title        = {ScanHarness: An Object-Agnostic VLM Harness for Embodied Active 3D Scanning},
  year         = {2026},
  version      = {v0.1.0},
  url          = {https://github.com/MasterToycode/ScanHarness}
}
```

### Acknowledgements & License

Built on **NVIDIA Isaac Sim 6.2** and **Open3D**. Aircraft benchmark geometry uses the public-domain **NASA X-57 Maxwell** 3D model. Released under the [MIT License](LICENSE) — Copyright © 2026 Junze Ye.
