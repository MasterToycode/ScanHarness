# M2-B.3 平台报告汇总

本文件合并自平台架构、相机链路与局部基线三份说明。


---

## M2B3_FINAL_ARCHITECTURE.md

# M2-B.3 Final Architecture

## 1. Layering

```
IsaacSimBackend (future adapter)
      |
ObservationBundle  <--- SensorFrame / CameraPoseTriplet / RobotState
      |
   ScanPolicy (protocol)
   ├── FixedViewPolicy
   ├── LocalGreedyNBVPolicy
   └── MockVLMPolicy
      |
   RobotAction  ---> MotionController/action adapter
      |
   ActionResult
      |
   EpisodeRecorder ---> episode.json + frames/sensor.npz + record.json
```

The core loop is `m2b/platform/runner.py::run_scan_episode`.  It depends only
on duck-typed `reset/observation/execute/update/terminated/evaluate`; it does
not import Isaac, Open3D, or GT evaluation.  This is the seam for a future VLM
policy and for a future noisy-pose/SLAM backend.

## 2. Module boundaries

| Module | Owns | Must not own |
|---|---|---|
| `m2b/platform/observation.py` | typed sensor/pose/robot observation | policy decisions, simulator objects |
| `m2b/platform/action.py` | action/result contracts | kinematics |
| `m2b/platform/policy.py` | `ScanPolicy` protocol | Isaac calls, map mutation |
| `m2b/platform/policies/*` | decision logic | motion execution |
| `m2b/platform/camera_pipeline.py` | frame validation, pose provenance, validity gate | map fusion |
| `m2b/platform/episode.py` | recording/replay | evaluation/GT |
| `m2b/mapping/*` | target/env maps and frontier | policy selection |
| `m2b/mobile/*`, `m2b/motion/*` | wheel/arm/path execution | policy choice |
| `scripts/evaluate_m2b1.py` | offline GT metrics | online loop |

## 3. Camera pose contract

Four poses are never collapsed:

- `planned` — candidate pose used for IG;
- `actual` — FK pose after execution;
- `mapping` — pose used in backprojection/fusion (currently `actual`);
- `ground_truth` — simulator camera prim pose, diagnostics only.

`CameraPoseTriplet.errors()` reports planned→actual and actual→GT errors.
`build_sensor_frame()` marks the mapping pose equal to actual and rejects an
observation when valid depth < 1 or target pixels < 50 (configurable).

## 4. Mapping contract

- Target map: observed target surface, directions, done counts; no GT.
- Environment map: ground/supports/robot/free space for planning.
- Coverage state: a statistics layer, not a reconstructed mesh.
- GT `evaluate_m2b1.py` is offline-only; it may not be imported by the runner.

## 5. Policy swap

`run_scan_episode(policy=...)` accepts any object implementing
`reset/act/update`.  Fixed, Local Greedy and Mock VLM are already adapters.
Replacing a policy does not touch the simulator, mapping or motion controller.

## 6. Current integration status (factual)

- Interfaces, policies, camera pipeline, recorder and replay are implemented
  and unit-tested (166 tests total; 21 platform/adapter tests).
- `m2b/platform/isaac_sim.py` implements the real Isaac adapter; all three
  policies route through `m2b/platform/runner.py::run_scan_episode`.
- Real episodes (exit 0): fixed 2 steps
  `runs/m2b3_episodes/m2b3_fixed_smoke_20261114_232141`, mock 2 steps
  `runs/m2b3_episodes/m2b3_mock_smoke_20261114_232329`, local 1 step
  `runs/m2b3_episodes/m2b3_local_smoke_20261114_232452`.
- Each episode contains `episode.json`, `frames/0000/sensor.npz`,
  `frames/0000/record.json` and per-view RGB/Depth/semantic/cloud artifacts.
- FK is the mapping pose (`actual_to_gt_translation_m=2.2e-05`,
  `actual_to_gt_rotation_deg=0.0066°` on the mock smoke).
- `EpisodeReplay` loads all three real episodes (length, action ids, sensor
  shapes, evaluation).
- Residual: chassis yaw overshoots 2–4° after stop coast; motion has no
  per-waypoint collision re-check; MOVE_BASE/MOVE_ARM/CAPTURE_RGBD/WAIT are
  implemented but no shipped policy emits them; LocalGreedy reaches the map
  through a simulator closure (ObservationBundle does not carry the map yet).


---

## M2B3_CAMERA_PIPELINE_REPORT.md

# M2-B.3 Camera Pipeline Report

## 1. Fixed defects

- **Pose provenance**: `SensorFrame` now carries four explicitly named poses
  (`planned`, `actual`, `mapping`, `ground_truth`).  `mapping == actual`; GT is
  diagnostics only.
- **Validity gate**: `build_sensor_frame()` counts valid depth and target
  pixels, rejects zero/insufficient observations, and records
  `invalid_reason`.  `run_m2b1_scan.observe()` now raises on an invalid frame
  instead of counting it as a successful scan.
- **Near clip**: the 5 cm threshold is explicit (`min_depth_m=0.05`), and
  `depth_valid_pixels`/`target_valid_pixels` expose what the crop removed.
- **Target mask provenance**: the current run uses Isaac semantic
  segmentation, tagged `target_mask_source="oracle_semantic"`.  The provider
  interface (`TargetMaskProvider`) is ready for a perception/future mask.
- **Timestamp/frame id**: each frame records `simulation_frame_id` and
  `timestamp`; the mapping pose is the actual FK after `refresh()`.

## 2. Residual limitation (not hidden)

`capture_frame()` internally updates Kit until a sensor buffer is available;
the RGB-D buffer and the pose are read in sequence, not atomically from one
annotator timestamp.  The ideal simulation has no motion while data is
available, and all tested frames had zero capture drift, but a future
noisy/async backend must add a frame-locked sensor interface.

## 3. Actual Isaac runs

- Fixed view 3: `runs/m2b3_fixed3_20261114_225829`, 3 views, est coverage
  0.1773; GT `runs/m2b3_fixed3_eval.json`: union visible **0.14272**,
  Chamfer 0.002701 m.
- Local Greedy 12: `runs/m2b3_local12c_20261114_225939`, est coverage 0.5439;
  GT `runs/m2b3_local12c_eval.json`: union visible **0.21778**, Chamfer
  0.003239 m.
- Both runs passed the observation gate; no invalid observation was recorded.
  These are architecture/camera-pipeline tests, not coverage-improvement
  results.  The Local baseline is lower than the historical M2-B.2 best because
  the stratified candidate change was not tuned for coverage; this phase does
  not claim a coverage win.

## 4. Tests

`tests/test_platform.py` covers pose provenance, zero-target rejection,
near-clip rejection, policy contracts, episode record/replay and the runner.
Full suite: **153/153 OK** (`runs/unit_tests_m2b3_platform.log`).


---

## M2B3_LOCAL_BASELINE_REPORT.md

# M2-B.3 Local Greedy Baseline Report

## Scope

This report freezes the repaired Local Greedy path before any Global
Coverage-aware work. It does not claim a coverage improvement over M2-B.2.

## Changes

- `m2b/nbv/target_nbv.py`: replaced the global top-K gain truncation with a
  stratified `(family, target)` quota, then gain fill. Every bucket gets a
  feasibility check before the remainder is filled. This directly addresses
  the 240/240 target-0 audit finding.
- `scripts/run_m2b1_scan.py`: persists the complete evaluated candidate set
  (`candidates/iter_XX.json`), adds `--local-baseline` to disable the
  region-forcing experiments, and routes every observation through
  `build_sensor_frame` with `observation_valid` gating.
- `m2b/mapping` and `m2b/mobile` were not rewritten.

## Actual run

`runs/m2b3_local12c_20261114_225939` (12 decisions, headless, map res 0.02):

- est map coverage: **0.54394** (done/discovered; not GT)
- GT evaluator: union visible **0.21778**; Chamfer **0.003239 m**
- no invalid observation aborted the run
- 12/12 decision records written; 12 full candidate files written

Fixed-view control: `runs/m2b3_fixed3_20261114_225829` (3 views), GT visible
**0.14272**.

## Interpretation

The stratified Local baseline is a **repaired fairness baseline**, not a
better scanner. Its true visible coverage is lower than the historical
M2-B.2 24-view best (0.4275) because the 12-view budget and the new
stratification expose different views; this phase's acceptance is the
interface, camera validity and full logging, not a 50% claim.

## Gate for Global work

The baseline is stable enough to be the B condition: real motion, real RGB-D,
validity gate, full candidate logs, deterministic policy selection. The
Global policy must be compared on the same 12-view budget with the same
evaluator.
