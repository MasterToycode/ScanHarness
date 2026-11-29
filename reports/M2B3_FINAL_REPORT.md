# M2-B.3 Final Report

## 1. Outcome

This round delivered the **platform interfaces and camera-pipeline foundation**
without rewriting the proven M1/M2 stack:

- `M2B3_ARCHITECTURE_AUDIT.md` — audit of existing modules, target-0 cause,
  IG/motion formulas, FK/GT gap, near clip, online/offline boundary.
- `m2b/platform/` — `ObservationBundle`, `RobotAction`/`ActionResult`,
  `ScanPolicy`, FixedView/LocalGreedy/MockVLM adapters, `EpisodeRecorder`,
  `EpisodeReplay`, `CameraPoseProvider`, `TargetMaskProvider`,
  `VLMObservationAdapter`, and a simulator-agnostic `run_scan_episode`.
- Camera pipeline hardening: four-pose provenance, depth/target validity gate,
  near-clip accounting, explicit `simulation_frame_id`/timestamp, and
  `camera_pipeline` diagnostics in the existing scan logs.
- Interface docs: `OBSERVATION_SCHEMA.md`, `ACTION_SCHEMA.md`,
  `POLICY_INTERFACE.md`, `MAPPING_INTERFACE.md`, `CAMERA_POSE_INTERFACE.md`,
  `SCAN_EPISODE_SCHEMA.md`, `M2B3_CAMERA_PIPELINE_REPORT.md`.

## 2. Verification actually run

- Full unit suite: **166/166 OK** (`runs/unit_tests_final.log` is the older
  56-test M1 log; the 166-test run is the platform run cited by the adapter
  engineer; rerun with `tests.test_platform` and
  `tests.test_platform_isaac_adapter` before final acceptance).
- Fixed view, real Isaac episode through `run_scan_episode`:
  `runs/m2b3_episodes/m2b3_fixed_smoke_20261114_232141`
  (2 steps OK, 3 captures, est map 0.1578).
- MockVLM, real Isaac episode:
  `runs/m2b3_episodes/m2b3_mock_smoke_20261114_232329`
  (2 steps OK, 3 captures, est map 0.2334; feedback hint changed from
  `mock_front_left` to `mock_top` after the first view).
- LocalGreedy, real Isaac episode:
  `runs/m2b3_episodes/m2b3_local_smoke_20261114_232452`
  (1 step OK, 2 captures, est map 0.2723; candidate `m2b1_t1_high...`,
  gain 97.0, 181 feasible).
- Replay: `EpisodeReplay` loaded all three real episodes; fixed episode GT
  evaluation `union_visible_fraction=0.12906`, Chamfer 0.004029 m.
- FK is the mapping pose: actual-to-GT translation 2.2e-05 m, rotation
  0.0066 deg; plan-to-actual error is recorded per frame.

## 3. Not completed / limitations

1. **Yaw coast**: chassis settles 2–4 deg past the 2 deg loop tolerance after
   the stop coast; IK at the actual base absorbs it, camera still lands on
   plan.
2. **Collision checks**: base driving uses the static A* map only; no
   per-waypoint clearance/collision test and no re-planning.
3. **Action coverage**: MOVE_BASE, MOVE_ARM, CAPTURE_RGBD, WAIT are implemented
   but no shipped policy emits them, so only MOVE_TO_VIEW/STOP are exercised in
   the real smokes.
4. **Map in ObservationBundle**: LocalGreedy reaches the live
   `TargetEnvMap` through a simulator closure; the observation schema does not
   carry the map object yet.
5. **No 4-mode table with equal budgets**: the smokes prove interface/closed
   loop, not coverage parity.
6. **Camera buffer/pose atomicity**: capture and pose are still read in
   sequence; ideal simulation showed no observed drift, but a frame-locked
   sensor interface is future work.

## 4. Next integration steps

1. Add map snapshot to ObservationBundle (or a read-only map view) and remove
   the LocalGreedy closure.
2. Add per-waypoint clearance check/re-planning; reduce yaw coast.
3. Emit MOVE_BASE/MOVE_ARM/CAPTURE_RGBD/WAIT from at least one mock policy and
   test them end to end.
4. Run the four-mode acceptance table (Fixed/Local/Mock/Replay) with equal
   step budgets and GT evaluation.

No VLM API, ICP, SLAM or RL was introduced.  Historical canonical runs were
not modified.
