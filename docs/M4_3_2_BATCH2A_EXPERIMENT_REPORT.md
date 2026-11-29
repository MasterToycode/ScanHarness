# M4-3.2 Batch 2A — Experiment Report (M2)

Status: **partial**. The versioned world model runs end-to-end in real Isaac and
the version semantics hold on real data, but the required **12-step closed loop
was not achieved**: the episode terminates at step 4 with
`STOP_EXECUTION_FAILURE`, and a control run with versioning **off** fails at the
same step with the same errors. The failure is therefore attributed to the
frozen motion chain, not to this batch. No real VLM API was called (deferred per
the M2 plan). Coverage numbers are **not** reported here: Batch 2A is about
world-state integrity, not reconstruction quality.

## 1. Setup

| item | value |
|---|---|
| simulator | Isaac Sim 6.2, headless, `mock_vlm` policy |
| config | `_scratch/m3_agent_b2a.yaml` (copy of `configs/m3_agent.yaml` with `versioning.*` on) |
| versioning switches | map_content, evidence_version, pool_version, snapshot_identity, stale_guard, env_store, step_versions all on; `record_indices: true`; `stale_rebuild_limit: 2`; `env_checkpoint_every: 2` |
| map | 0.02 m voxels, dims 200×150×90 (2.7 M), bounds x[-2,2] y[-1.5,1.5] z[-0.4,1.4] |
| policy determinism | `MockVLMPolicy` is a deterministic state machine; runs of the same budget reproduce the same steps |

Three runs (all under `runs/m3_2_2/`):

| run | budget | steps | termination | wall |
|---|---|---|---|---|
| `b2a_isaac3_r2_20261121_023858` | 3 | 3 | `STOP_BUDGET` | 108.3 s |
| `b2a_isaac12_r2_20261121_024112` | 12 | **4** | `STOP_EXECUTION_FAILURE` (3 consecutive) | 118.3 s |
| `b2a_off12_20261121_023019` (control, versioning **off**) | 12 | **4** | `STOP_EXECUTION_FAILURE` (3 consecutive) | 116.9 s |

The two **versioned** runs were executed after the `env_version` fix described
in `TEST_REPORT` §4 and reproduce the pre-fix trajectories step for step. The
control run predates the fix; it has `versioning.enabled: false`, so no version
fields are produced and the fix cannot affect it (the same steps and errors are
the point of keeping it).

## 2. 3-step run — version semantics on real data

Per-step records (`m3_2_2_loop.json → loop.steps`):

| step | action | execution | pos err (m) | new surface | map_version | env_version | snapshot id |
|---|---|---|---|---|---|---|---|
| 0 | `SELECT_VIEW` | `executed_ok` | 0.063 | 540 | 1 → 2 | 0 | `snap_s0000_map0001_c0000_p0001_r0001` |
| 1 | `REVISIT_REGION` | `execution_failed` | 0.225 | 244 | 2 → 3 | 1 | `snap_s0001_map0002_c0001_p0002_r0002` |
| 2 | `REVISIT_REGION` | `execution_failed` | 2.139 | 0 | 3 → 3 | 2 | `snap_s0002_map0003_c0002_p0003_r0003` |

Version vector at each snapshot build (`versions/versions_step_000N.json`):

| build | map_version | map_content | env_version | env_content | state | evidence | pool |
|---|---|---|---|---|---|---|---|
| step 0 | 1 | 0 | 0 | 0 | 1 | 1 | 1 |
| step 1 | 2 | 1 | 1 | 1 | 2 | 2 | 2 |
| step 2 | 3 | 2 | 2 | 2 | 3 | 3 | 3 |

What this proves:

* **content vs count are separate.** Step 2 fused no new target content
  (`map_version` stayed 3, `map_content_version` stayed 2) while the observation
  counter and state/evidence versions advanced. In the 12-step run the same
  separation appears at step 3.
* **env is independent.** `env_version` follows the legacy environment counter
  (0→1→2) and `env_content_version` follows the env voxel diff, while target
  content follows its own diffs.
* **snapshot identities are unique and monotone**: `_r0001`, `_r0002`, `_r0003`
  with no reuse; the suffix encodes the four versions.
* **the map delta is real**: step 1 recorded target `{state: 2098, dirs: 828,
  done: 288}` and env `{state: 12245, dirs: 5170, done: 38}` changed voxels;
  step 2 recorded no new commit after the rejected frame and the delta entry is
  the last committed one (labelled by the version it produced — see limitation
  L3).

Map at step 2: `n_surface=1544`, `n_done=327`, `n_frontier=1217`, `n_frames=3`,
`est_coverage=0.2118`. StopGuard at budget end:
`completeness=0.3366`, `reliability=0.2889`, `undone=0.788`,
`unexplored=0.953`, `unreliable_patch=0.933`, `best_gain=221.7` →
`allowed=false`, reasons `budget_exhausted` + `not_completion`. The budget
termination is correctly **not** reported as completion.

### Environment persistence

`runs/m3_2_2/b2a_isaac3_r2_20261121_023858/environments/<episode>/environment/`:

| record | type | size | content |
|---|---|---|---|
| `env_v000000.npz` | checkpoint | 16 201 514 B | first fused env map |
| `env_d000001.npz` | delta | 174 871 B | 12 283 changed voxels |
| `env_v000002.npz` | checkpoint (every 2 versions) | 16 201 514 B | env after step 2 |

`index.json` records version, parent, `content_hash` (sha256 of the replayed
full arrays), dims/lo/res. Replay is covered by
`test_environment_store_roundtrip_from_real_env_map` and by the loop test that
restores from the store; no production path wrote env maps before this batch.

## 3. 12-step run — blocked at step 4

| step | action | execution | pos err (m) | map_version | env_version | snapshot id | pool |
|---|---|---|---|---|---|---|---|
| 0 | `SELECT_VIEW` | `executed_ok` | 0.063 | 1 → 2 | 0 | `..._r0001` | 1 |
| 1 | `REVISIT_REGION` | `execution_failed` | 0.225 | 2 → 3 | 1 | `..._r0002` | 2 |
| 2 | `REVISIT_REGION` | `execution_failed` | 2.139 | 3 → 3 | 2 | `..._r0003` | 3 |
| 3 | `SELECT_VIEW` | `execution_failed` | 1.631 | 3 → 3 | 2 | `snap_s0003_map0003_c0002_p0004_r0004` | 4 |

Termination: `STOP_EXECUTION_FAILURE`, `3 consecutive execution failures`,
`decision_steps=4`, `wall_time_s=118.3`, final `map_version=3`. The failure is
**not** recorded as completion (`stop_status=CONTINUE` until the terminal
guard, `completion_allowed=false` on every step). Three consecutive failures
hit the frozen loop's `max_consecutive_failures=3`, which is upstream behaviour.

Snapshots stayed unique through the failure (`_r0004` even though the map did
not move), which is the point of the ordinal allocator: identity does not
depend on content having changed.

## 4. Control run — the failure is pre-existing

`b2a_off12_20261121_023019` runs the same policy/budget with
`versioning.enabled: false` and produces the **same four steps, same candidates,
same position errors (0.063 / 0.225 / 2.139 / 1.631 m), same termination**
(`STOP_EXECUTION_FAILURE` after 3 consecutive failures, 116.9 s). Snapshot ids
fall back to the legacy `snap_000_map0001` form, as intended for the off path.

Conclusion: the 4-step stop is a property of the frozen mobile-manipulation
chain under this headless scene (base drift / IK reach failures around the
second candidate), not a cost or side effect of versioning. This matches the
known M2-B4/M3-2 behaviour where the same stack fails after repeated moves; the
difference here is that it fails earlier with this candidate sequence.

## 5. Acceptance mapping (M2 §6)

| # | requirement | verdict |
|---|---|---|
| 1 | seven versions follow the frozen contract | **PASS** (real runs + 1211 tests) |
| 2 | map/env content versions detect real changes | **PASS** (target and env diffs recorded from real fusion) |
| 3 | candidate pool version does not lose updates | **PASS** (1→2→3→4; unit + loop tests) |
| 4 | EXPAND never reuses a snapshot identity | **PASS in tests**, not exercised in these two real runs (mock policy never requested EXPAND) |
| 5 | snapshots never mix map versions | **PASS by construction** (single atomic build; build-time cache keyed by versions; integration test) |
| 6 | stale decisions are all intercepted | **PASS in injected test** (decision mutated between policy and executor → rejected, executor called 0 times); no real-VLM latency injected |
| 7 | expired decisions reach the Motion Backend 0 times | **PASS in the injected test**; not observable in real runs without a slow policy |
| 8 | session can be fully traced | **PARTIAL**: versions + env store + snapshots/decisions are written per step; `observation_id` is still null in loop records, and the legacy `map_store` quirk is out of scope |
| 9 | old policies / motion chain do not regress | **PASS**: 1116-test baseline untouched, control run identical, frozen set 47/47 and `m2b/**` 62/62 unchanged |
| 10 | performance overhead acceptable | **PASS with caveat**: 16.5 ms worst realistic single-field diff, 5.4 ms no-change at 2.7 M voxels, peak 48.9 MB (see `PERFORMANCE_REPORT`) |
| 11 | full + new tests pass | **PASS**: `Ran 1211 tests in 86.5 s — OK` |
| 12 | real Isaac 12-step closed loop | **FAIL / BLOCKED**: stops at step 4, same as the control run. Not claimed as passed. |

Because requirement 12 is not met, M2's completion statement is **partial**,
per the user's rule that any unmet item is recorded as `BLOCKED` rather than
declared complete.

## 6. What is explicitly not claimed

* Not claimed: an autonomous 12-step scan with the versioned world model. It did
  not run 12 steps.
* Not claimed: real-VLM behaviour. No API was called; the stale path was
  exercised with a deterministic fake that mutates the map synchronously.
* Not claimed: coverage/reconstruction quality. No GT was read for this report;
  `est_coverage=0.2118` is the simulator's own counter, not GT visible.
* Not claimed: EXPAND in real Isaac. It is covered by integration tests, but the
  mock policy did not trigger it in these runs.

## 7. Limitations observed

* **L1 — `env_version` was fabricated as 0.** Fixed during report writing
  (forwarded from `WorldState`, `UNAVAILABLE` when absent); both Isaac runs were
  re-executed. Details in `TEST_REPORT` §4.
* **L2 — `state_version`/`env_version` in the version file are build-time
  values.** They are read when the snapshot is built (before the step's action),
  so the per-step JSON in `m3_2_2_loop.json` (post-observation) is one ahead.
  This is consistent with the snapshot semantics, but readers must not compare
  the two tables naively.
* **L3 — `map_delta` in `versions_step_*.json` is the last *committed* delta,
  not necessarily this step's diff.** At step 3 the same delta as step 2 is
  repeated with unchanged versions (`map_content_version=2`). This is correct
  under "last delta that produced the current versions" but the key name is
  ambiguous; Batch 2B should either rename it to `last_committed_delta` or emit
  an explicit `no_change` marker.
* **L4 — observation ids are still null** in loop step records; traceability is
  by snapshot/decision/versions files, not by observation id.

## 8. Reproduce

```powershell
$env:OMNI_KIT_ACCEPT_EULA='YES'
# 3-step smoke
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 3 `
  --label b2a_isaac3_r2 --config _scratch\m3_agent_b2a.yaml
# 12-step (stops at step 4; expected until the motion chain is fixed)
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 12 `
  --label b2a_isaac12_r2 --config _scratch\m3_agent_b2a.yaml
# control with versioning off
& D:\isaac\sim62\Scripts\python.exe scripts\run_m3_2_2_episode.py --policy mock_vlm --max-steps 12 `
  --label b2a_off12 --config _scratch\m3_agent_b2a_off.yaml
```
