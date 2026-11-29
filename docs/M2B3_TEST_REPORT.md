# M2-B3 Test Report

Date: 2026-11-15  
Test command:

```powershell
D:\isaac\sim62\Scripts\python.exe -m unittest discover -s tests -v
```

Result: **180/180 OK** (`runs/unit_tests_m2b3_final3.log`, 7.15 s).

## 1. New tests (13 + 1 GT isolation)

`tests/test_m2b3_quality_safety.py`:

- `QualityTests.test_near_clip_ratio_rejects_iter06_like_frame`
- `QualityTests.test_iter06_audit_counts_trigger_gate`
- `QualityTests.test_valid_frame_passes_quality`
- `QualityTests.test_missing_or_empty_mask_is_reported`
- `QualityTests.test_invalid_depths_are_not_counted_as_near_clip`
- `CameraPipelineQualityTests.test_quality_enabled_rejects_clipped_frame`
- `CameraPipelineQualityTests.test_quality_disabled_keeps_legacy_validity`
- `InvalidFrameMapProtectionTests.test_invalid_frame_does_not_call_map_update`
- `SafetyTests.test_known_surface_too_close_rejected`
- `SafetyTests.test_sufficient_clearance_accepted`
- `SafetyTests.test_unknown_geometry_policy`
- `SafetyTests.test_target_work_distance`
- `RecoveryTests.test_consecutive_failures_terminate`

`tests/test_m2b3_gt_isolation.py` adds the static GT-isolation check.

## 2. Test A — compatibility regression (actual Isaac, 1 step, fixed policy)

Four episodes with the same fixed candidate and scene:

| Config | Flags | target surface | target done | est. coverage | accumulated points |
|---|---|---:|---:|---:|---:|
| A0 | none | 1037 | 133 | 0.12825458 | 22,062 |
| A1 | `--quality-gate` | 1037 | 133 | 0.12825458 | 22,062 |
| A2 | `--safety-filter` | 1037 | 133 | 0.12825458 | 22,062 |
| A3 | both | 1037 | 133 | 0.12825458 | 22,062 |

Episodes: `m2b3_ab_a0_20261115_024603`, `m2b3_ab_a1_20261115_024852`,
`m2b3_ab_a2_20261115_024951`, `m2b3_gate_smoke_20261115_024231`.
Summary: `runs/m2b3_ab_smoke.json`.

Result: identical target map and point count; env surface differs by one
voxel (10262 vs 10261) between runs, consistent with the existing floating
physics tolerance. This is a **one-step compatibility smoke**, not a full
12/24 coverage baseline reproduction.

A3 local-greedy smoke also completed:
`m2b3_local_gate_smoke_20261115_024426` — 1 step, target 1043, done 284,
est 0.27229, 29,513 points, safety accepted, quality valid.

## 3. Test B — iter_06 directed check

The old `m2b1_canonical` frame has no saved semantic mask, so an exact
end-to-end replay is not possible without pretending a mask exists. The
audit counts were used to reconstruct the exact target/near-clip population:

- target pixels: 60,178
- near-clipped (`0 < Z < 0.05 m`): 55,573
- near-clip ratio: **0.923477**
- valid target pixels: 4,605
- quality result: **invalid**, reason
  `near_clip_ratio_0.9235_above_0.3000`

Evidence: `runs/m2b3_iter06_gate.json`. This verifies the gate's arithmetic
and rejection rule. It does **not** prove that the original iter_06 candidate
would have been blocked at planning time, because the pre-frame map/candidate
snapshot and semantic mask were not preserved.

Map protection is verified at the unit level:
`test_invalid_frame_does_not_call_map_update` uses an invalid quality frame and
asserts the map update is never called and the accumulated point count stays 0.

## 4. Test C — GT isolation

`tests/test_m2b3_gt_isolation.py` parses the online `m2b/platform`,
`m2b/nbv`, and `m2b/mapping` modules and rejects imports of the offline
evaluator plus GT mesh terms. Passed.

Manual scope: `IsaacScanSimulator.evaluate()` returns map-only statistics and
explicitly points to the offline evaluator; no GT mesh is accepted by
`ViewSafetyValidator`, `assess_observation`, or any policy.

## 5. Test D — noise compatibility

Not executed: no depth-noise or pose-error provider exists in the current
repository. The existing `CameraPoseTriplet` has planned/actual/mapping/GT
poses only; there is no estimated pose or uncertainty field. No noise model
was invented for this task. This is an interface gap, not a passing test.

## 6. Test E — VLM compatibility

- Existing `MockVLMPolicy` tests are part of the 180 and pass.
- MockVLM emits the same `MOVE_TO_VIEW` action as LocalGreedy; the shared
  safety check is in `IsaacScanSimulator.execute`, so it cannot bypass it.
- Real VLM/VLA adapter does not exist; this is explicitly **not tested**.
- Malformed VLM output is not handled by a real adapter; no such adapter was
  added.

## 7. Test F — recovery

`test_consecutive_failures_terminate` uses a failing simulator and verifies:
two failed steps end the episode with `terminated_reason="consecutive_failures"`.
LocalGreedy's failure callback is implemented; a dedicated real-Issac
failure-injection test was not run.

## 8. What is not proven

- Full A0–A3 coverage ablation (12/24 decisions) was not run.
- No real near-clip frame was routed through the full Isaac map transaction in
  this test round.
- No real VLM, no real depth/pose noise, no full arm self-collision, no
  continuous trajectory collision proof.
- Old canonical replay is limited to the available artifacts; the old iter_06
  semantic mask is missing.
