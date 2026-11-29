# M4-2 Failure Analysis

Every failure below was observed in this milestone's own runs or probes. Numbers
are filled from the recorded episodes; anything not measured is marked
`unavailable` rather than estimated.

## 1. Failure taxonomy

| Class | Symptom | Where | Status |
|---|---|---|---|
| F1 API | empty `content`, `finish_reason=length` | reasoning model eats `max_tokens` | mitigated (auto double-and-retry once) |
| F2 API | HTTP 429/5xx during a run | network/rate limit | mitigated (≤2 retries) |
| F3 contract | decision refers to a candidate the snapshot no longer shows | `unknown_candidate` at validation | fixed (snapshot-visible filter, `candidate_known_failed`) |
| F4 contract | decision carries control fields (`joint_angles`, wheel speeds) | model JSON | rejected before parse, logged |
| F5 policy | model answers `STOP_COMPLETE` too early | StopGuard denies | denied stop recorded, scan continues |
| F6 motion | base `base_tilt_exceeded` / `base_move_incomplete` | frozen M2-B4 motion chain | not fixed (out of scope), reported as `STOP_EXECUTION_FAILURE` |
| F7 motion | arm IK solves but the arm does not reach the planned pose | upstream: detail says `arm_reached=True` while FK shows otherwise | detected by honest execution check (`position_error_m` / `pose_diagnostics`) |
| F8 observation | invalid RGB-D frame after a move | quality gate | step fused as invalid; not counted as a scan |
| F9 evidence | aggregate metric missing / unattributed | snapshot evidence index | fixed (name→family map) |
| F10 GUI | OS screenshot shows the lock screen | Windows locked | worked around (Isaac viewport capture) |
| F11 tool | `get_map_summary` crashed on `int(None)` | live registry | fixed (`_int0`) |
| F12 baseline | legacy planner repeated an already-used view | A0/B0 adapter | fixed (unused filter + greedy replacement) |

## 2. Details

### F1 / F2 — API budget and retries

`deepseek-flash` bills reasoning tokens as completion tokens. With
`max_tokens=2000` the model spent the whole budget reasoning and returned empty
content (`runs/m4_1/first_call_attach3b/`). The policy now (a) sizes
`max_tokens` per thinking level (6000–26000) and (b) doubles `max_tokens` once
when it sees `finish_reason=length` with empty content. 429/5xx are retried at
most twice; the retry count is in `run_meta.json`.

### F3 / F4 — contract rejections

A model can invent or reuse a `candidate_id`. The validator checks membership in
the *current* snapshot; the loop then feeds the rejection back and asks again
(the first live episodes show `unknown_candidate` on steps where the policy
picked a view that had just been consumed). Control fields are rejected before
`from_dict`, because `from_dict` would silently drop unknown keys — a decision
containing `joint_angles` would otherwise pass as clean.

### F5 — early stop

`StopGuard` thresholds are the Batch-2 engineering defaults, not calibrated to
this scene. In the 12-step mock runs the guard answered `CONTINUE` at every step
and the episode ended on budget (`STOP_BUDGET`, explicitly *not* completion).
A model-proposed `STOP_COMPLETE` is denied while any threshold is unmet, and the
denial is fed back into the next snapshot.

### F6 / F7 — motion chain

Both 24-step Batch-2 episodes failed at step 13 with base pose errors of
3.2–3.6 m (`base_tilt_exceeded`), and the 24-step M4-2 baseline shows the same
pattern. Plan-time feasibility passes (A* + IK), execution-time drive fails; the
honest execution check reports `status=failed` and the loop counts a motion
failure instead of a scan. This is inherited from the frozen M2-B4 motion chain
and is **not** fixed here.

F7 was measured directly during Batch-2 bring-up: a goal at
`(0.772, 0.018, 0.55)` returned an FK pose at `(0.636, 0.044, 0.462)` (17.9°
rotation difference) while `detail["arm_reached"]` was `True`. The M4-2 executor
therefore treats `position_error_m > 0.20` (or `arm_reached=False`) as failure
and `0.10–0.20` as degraded, never as clean success.

### F8 — invalid observations

The quality gate rejects near-clipped / low-depth frames; those steps are
recorded with `observation_valid=False` and the target map is not updated
(`fuse_after_execution` follows the gate). Session metrics keep the raw status
so an invalid frame cannot masquerade as a scan.

### F10 — GUI evidence under a locked desktop

The Isaac process and its window are real (`Isaac Sim Python 6.2.0`, kit args
without `--no-window`), but the Windows session was locked, so
`gui_screenshot` captured the lock screen. Evidence used instead:
`omni.kit.viewport.capture_viewport_to_file` per step
(`<episode>/gui_shots/step_NNN.png`), the in-process omni.ui status panel, the
live cloud files and `live_status.json`. This is an OS-level limitation, not a
headless fallback: the viewport capture comes from the running GUI renderer.

## 3. Round-1 termination causes (measured)

| Group | Steps | Termination | Concrete cause |
|---|---|---|---|
| A0 off | 12 | STOP_UNCERTAIN | policy kept re-proposing a candidate the validator had already marked `candidate_known_failed`; three attempts per step were rejected |
| A1 low | 19 | STOP_UNCERTAIN | `unknown_evidence`: the decision cited `exploration.direction_coverage.aggregate` / `completeness.regions...` which the snapshot evidence index did not contain |
| A2 high | 29 | STOP_EXECUTION_FAILURE | three consecutive execution failures (9 steps also had infeasible candidates) |
| A3 max | 35 | STOP_BUDGET | 32 ok / 3 failed, budget reached; StopGuard evaluated with `remaining_steps=0` |
| B0 local greedy | 15 | STOP_UNCERTAIN | one `execution_failed`, then the legacy adapter could not produce a snapshot-visible candidate |
| B1 mock agent | 29 | STOP_EXECUTION_FAILURE | five execution failures (same frozen base-drive failure mode) |

Two of these (A0's rejection loop, A1's unindexed evidence refs) were **policy /
contract plumbing**, not model errors, and were fixed after the round:

- `RealVLMPolicy._evidence_refs()` now drops refs absent from the snapshot
  evidence index and records them in `capability_notes.dropped_unindexed_evidence_refs`.
- retries on the same snapshot jitter temperature (0.35 × attempt, cap 0.9) and
  the value is written to `request_log.json`.
- `candidate_known_failed` is now fed back through `failed_candidates`, so a
  rejected candidate cannot be re-proposed by the next snapshot.

These fixes did **not** apply to the round-1 numbers above; a second round is
required before attributing the differences to thinking.

## 4. What is still unproven

- No repeated-seed variance: one episode per group. Thinking-level differences
  cannot be separated from motion-chain variance with n=1.
- `StopGuard` never granted `OPERATIONALLY_COMPLETE` on this scene, so
  "VLM proposes stop → guard accepts" is only tested in unit tests, not in a
  live run.
- Tool use is model-optional; early live steps answered without tools. A run
  where the model leans on tools is evidenced only by the probes.
