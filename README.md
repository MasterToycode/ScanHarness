<div align="center">

# ScanHarness

**An Object-Agnostic VLM Harness for Embodied Active 3D Scanning**

[![Release](https://img.shields.io/badge/release-v0.1.0-0F172A?style=flat-square)](https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0)
[![Tests](https://img.shields.io/badge/tests-2%2C057%20passing-334155?style=flat-square)](#quick-start)
[![Python](https://img.shields.io/badge/python-3.12-475569?style=flat-square)](https://www.python.org/)
[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-6.2.0-475569?style=flat-square)](https://developer.nvidia.com/isaac/sim)
[![License](https://img.shields.io/badge/license-MIT-64748B?style=flat-square)](LICENSE)

[Demo](#demo) &nbsp;·&nbsp; [Highlights](#why-scanharness) &nbsp;·&nbsp; [Architecture](#system-architecture) &nbsp;·&nbsp; [Results](#double-ablation-benchmark--3d-reconstruction) &nbsp;·&nbsp; [Quick Start](#quick-start) &nbsp;·&nbsp; [Roadmap](#project-status--next-week-plan)

</div>

---

## Demo

<p align="center">
  <img src="docs/assets/demo_preview.gif" alt="ScanHarness Real-Physics Split-Screen Active 3D Scanning Demo" width="100%"/>
</p>

<p align="center">
  <sub>100% real-physics Isaac Sim 6.2 playback (Carter mobile base + UR10e arm scanning a full-scale 2.71 m NASA X-57 Maxwell) synchronized with live 5 mm sparse TSDF reconstruction — 53 views, 92.10% R@2cm, 0 whole-body penetrations, autonomous <code>STOP_NO_PROGRESS</code>.</sub><br/>
  <a href="https://github.com/MasterToycode/ScanHarness/releases/download/v0.1.0/demo_m5_floor_fix_tsdf.mp4"><strong>Download Full 1080p H.264 MP4 (14.3 MB)</strong></a> &nbsp;·&nbsp; <a href="https://github.com/MasterToycode/ScanHarness/releases/tag/v0.1.0">GitHub Release v0.1.0</a>
</p>

<p align="center">
  <img src="docs/assets/kpi_strip.png" alt="ScanHarness Key Performance Indicators" width="100%"/>
</p>

---

## Why ScanHarness?

- **Direct VLM (`D·GPT-6Astra`) collapses at spawn**: Prompting a VLM directly for low-level poses without feasibility screening or 3-state map awareness fails `0/3` motion attempts (`18.24%` Voxel / `13.99%` TSDF `R@2cm`, 1/4 quadrant).
- **Pure Geometric Greedy (`H·Greedy`, 0 VLM) stalls in local minima**: Even with `40` valid views, rule-based greedy NBV remains trapped on the `+X` near side (`2/4` quadrants), leaving the back (`-X`) at `65.7%` and underside (`-Z`) at `67.0%`.
- **ScanHarness (`H·GPT-6Astra` / `H·DeepSeek`) closes the 4-arm double ablation**: Decoupling semantic VLM planning from geometry, motion feasibility, and safety verification delivers **+71.0 pp (4.9×)** over Direct VLM and escapes `H·Greedy`'s trap to **4/4-quadrant 360° coverage in half the views (20–22 vs. 40)**—with **0 whole-body GT penetrations across 52,165 physics ticks**.

---

## System Architecture

<p align="center">
  <img src="docs/assets/fig1_architecture.png" alt="ScanHarness Closed-Loop System Architecture" width="100%"/>
</p>

- **`GenericSpatial`**: Builds an object-agnostic `ObjectFrameV2`, uniform `GenericGrid`, and Fibonacci directional view sectors purely from online RGB-D observations—zero CAD priors or semantic part labels.
- **`CoarseToFinePolicy`**: Progresses from geometric `COARSE` circumnavigation to VLM-guided `FINE` gap-filling with bounded `EXPAND_COARSE` fallback.
- **Strict 5-Action VLM Contract**: Restricts VLM outputs to `SELECT_VIEW`, `REVISIT_REGION`, `EXPAND_CANDIDATES`, `STOP_COMPLETE`, and `STOP_BLOCKED` over grounded candidate pools; direct motor or free-form pose commands are forbidden.
- **Fail-Closed `CompletionGateV2` & Isolated Evaluation**: Requires five independent evidence pillars before termination, while `offline_eval/` and the 400k-pt whole-body GT clearance monitor remain strictly write-only with zero online GT leakage.

---

## Double-Ablation Benchmark & 3D Reconstruction

<p align="center">
  <img src="docs/assets/fig2_benchmark.png" alt="4-Arm Double-Ablation Zero-Clipping NASA X-57 Benchmark Results" width="100%"/>
</p>
<p align="center">
  <sub><strong>Figure 2.</strong> Full-scale NASA X-57 Maxwell benchmark (<code>2.10 × 2.71 × 0.76 m</code>, 100k deterministic GT samples, <code>seed=0</code>): (a) 4-arm double ablation at <code>lift = 0.45 m</code> (52,165 combined physics ticks, 0 GT penetrations), (b) fixture-height ablation (<code>0.45 m</code> → <code>0.65 m</code>, +14.0 pp underside <code>-Z</code> recall), and (c) 5 mm sparse TSDF profile comparing <code>H·Greedy</code> (0 VLM) vs. <code>H·DeepSeek</code> (VLM).</sub>
</p>

<p align="center">
  <img src="docs/assets/fig_table_card.png" alt="Booktabs Benchmark Summary Table" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/fig3_pointcloud_plate.png" alt="5 mm Sparse TSDF 3D Reconstruction Visual Plate" width="100%"/>
</p>
<p align="center">
  <sub><strong>Figure 3.</strong> 5 mm sparse TSDF reconstruction plate of NASA X-57 Maxwell: (a) isometric view, (b) side profile, (c) underside (<code>-Z</code>) coverage, and (d) scale-matched ScanHarness vs. Direct VLM comparison highlighting complete wingtip and tail recovery.</sub>
</p>

<details>
<summary><strong>View raw benchmark numbers &amp; compute footprint</strong></summary>

<br/>

#### Raw Benchmark Summary (NASA X-57 Maxwell, Zero-Clipping Suite)

| Arm | Lift | Views (Calls) | Quad. | Pen. (`min_clear`) | Voxel `R@2` | TSDF `R@2` | TSDF `F@2` | `Back(-X)` (Vox/TSDF) | `Bottom(-Z)` (Vox/TSDF) | TSDF `Chamfer` / `p50` | Stop |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `D·GPT-6Astra` | `0.45 m` | 1 (3) | 1/4 | 0 (`+165.9 mm`) | 18.24% | 13.99% | 24.55% | 13.8% / 10.2% | 9.9% / 7.9% | 157.12 / 1.00 mm | `EXEC_FAIL` |
| `H·Greedy` (0 VLM) | `0.45 m` | 40 (0) | 2/4 | 0 (`+132.2 mm`) | 82.28% | 79.62% | 86.33% | 65.7% / 62.6% | 67.0% / 65.4% | 11.86 / 5.58 mm | `NO_PROGRESS` |
| `H·GPT-6Astra (n=2)` | `0.45 m` | 21.0 (30–32) | 4/4 | 0 (`+39.9/+154.9 mm`) | 89.20 ± 3.50% | 86.30 ± 5.33% | 87.28% | 95.4% / 90.0% | 78.3% / 74.9% | 10.38 / 6.81 mm | `BLOCKED/FAIL` |
| `H·DeepSeek` | `0.45 m` | 53 (71) | 4/4 | 0 (`+124.9 mm`) | 90.38% | 92.10% | 95.36% | 99.3% / 94.7% | 77.2% / 82.4% | 5.32 / 2.20 mm | `NO_PROGRESS` |
| `H·GPT-6Astra` | `0.65 m` | 32 (49) | 4/4 | 1 graze\* (`-19.9 mm`) | 92.42% | 89.91% | 92.77% | 97.1% / 94.2% | 92.2% / 89.1% | 8.50 / 5.44 mm | `NO_PROGRESS` |

<sub>*Single early <code>19.9 mm</code> conservative elbow-sphere graze during linear joint-space retract; true elbow axis stayed <code>+60.1 mm</code> outside mesh skin.</sub>

#### Compute & Resource Footprint

- **Workstation**: NVIDIA RTX 5070 Ti (16 GB VRAM) · Windows 11 · Isaac Sim 6.2.0 · Python 3.12 · NumPy 2.3 · SciPy 1.17 · Open3D 0.20
- **`H·Greedy` (`lift=0.45 m`)**: 40 valid views · 0 VLM calls · 0 tokens · 58.8 min
- **`H·GPT-6Astra` (`lift=0.45 m`, `n=2`)**: 20–22 valid views · 30–32 VLM calls · 0.91–0.97M total tokens · 53.0–57.7 min
- **`H·DeepSeek` (`lift=0.45 m`)**: 53 valid views · 71 VLM calls · 1.93M total tokens · 113.7 min
- **`H·GPT-6Astra` (`lift=0.65 m`)**: 32 valid views · 49 VLM calls · 1.48M total tokens · 91.3 min

</details>

---

## Quick Start

### 1. Isaac-Free Verification (2,057 Unit Tests, ~2 min)

```bash
git clone https://github.com/MasterToycode/ScanHarness.git
cd ScanHarness
pip install -r requirements.txt
python -m unittest discover -s tests -q
```

### 2. Full Closed-Loop Simulation (Isaac Sim 6.2.0)

```powershell
# Configure OpenAI-compatible VLM credentials via environment variables (never hardcoded)
$env:DEEPSEEK_API_KEY="your-api-key"
# Optional custom endpoint
$env:OPENAI_API_KEY="your-api-key"
$env:OPENAI_BASE_URL="https://your-endpoint/v1"

# Run with NVIDIA Isaac Sim 6.2 Python (scene USD/mesh assets excluded from git)
<ISAAC_SIM_PYTHON> scripts/run_m4_2_live_scan.py --help
```

<details>
<summary><strong>Repository layout</strong></summary>

```text
ScanHarness/
├── rgbd_recon/        # Layer 1: Pure-NumPy RGB-D back-projection, camera geometry, URDF FK, PLY/NPZ I/O
├── m2b/               # Layer 2: Isaac Sim 6.2 interface, Carter + UR10e physics, dual 3D VoxelMap, A* & IK
├── agent_harness/     # Layer 3: GenericSpatial, CoarseToFinePolicy, 5-action VLM contract, CompletionGateV2
├── offline_eval/      # Layer 4: Strictly isolated GT evaluation (R@1/2/4cm, Precision, F1, Chamfer)
├── scripts/           # Layer 5: Experiment runners, live cloud viewer, offline TSDF & demo pipelines
├── visualization/     # Open3D interactive point-cloud and trajectory viewers
├── configs/           # Harness, policy, and completion-gate YAML/JSON configs
├── tests/             # 2,057 Isaac-free unit & integration tests
└── docs/assets/       # Curated publication figures and flicker-free demo preview
```

</details>

---

## Project Status & Next-Week Plan

- **Completed Simulation Milestones (`v0.1.0` & active `feat/m5-nav-guard-tsdf`)**:
  - End-to-end object-agnostic mobile-manipulator scanning closed loop in Isaac Sim 6.2 (`2,057` unit tests passing on `main`, `2,104+` on active dev branch).
  - Write-only 400k-pt whole-body GT clearance monitor achieving **0 penetrations across 52,165 physics ticks** and **95.36% F@2cm** (`2.20 mm` median error) on 5 mm sparse TSDF.
  - Complete **4-arm double-ablation closure** isolating both `+Harness` (`+71.0 pp` / `4.9×`) and `+VLM` (`+29.7–+33.5 pp` `Back -X`, `4/4` quadrants in `0.5×` views).
- **Next Week's Plan — Sensor/Acquisition Hardware Upgrade & Real-World Field Testing**:
  - Upgrade and replace the physical RGB-D acquisition hardware for higher depth accuracy and field robustness.
  - Complete camera-to-robot hand-eye / extrinsic calibration and perception-noise filtering for real sensor streams.
  - Deploy **ScanHarness** to physical real-world field scanning trials (Sim-to-Real transfer validation).

---

## Citation

```bibtex
@software{ye2026scanharness,
  author       = {Junze Ye},
  title        = {ScanHarness: An Object-Agnostic VLM Harness for Embodied Active 3D Scanning},
  year         = {2026},
  version      = {v0.1.0},
  url          = {https://github.com/MasterToycode/ScanHarness}
}
```

## Acknowledgements & License

Built on **NVIDIA Isaac Sim 6.2** and **Open3D**. Aircraft benchmark geometry uses the public-domain **NASA X-57 Maxwell** 3D model. Released under the [MIT License](LICENSE) — Copyright © 2026 Junze Ye.
