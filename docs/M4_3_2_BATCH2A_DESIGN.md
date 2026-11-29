# M4-3.2 Batch 2A — World Model Integrity: Design (M2)

Status: M2 implementation design, written after the M1.1 contract review.
Everything is implemented under `agent_harness/versioning/` and wired through
`agent_harness/{config,plugins,harness,adapters,scan_loop_v2,world/snapshot}.py`.
All switches default to **off**; with `versioning.enabled: false` the legacy
path is byte-identical (verified by the untouched 1116-test baseline and by
`docs/M4_3_2_BATCH1_SHA256_REPORT.md` for the frozen set).

## 1. Problem statement

The Batch 0/1 audits found that the live loop could not answer "which world
state did this decision see?":

| # | Symptom | Root cause |
|---|---|---|
| R1 | `map_version` mixes observation count with content | `belief.py:426` increments on accepted frames |
| R2 | environment has no content version | `env_map.py:224-253` only a count-signature epoch |
| R3 | candidate ids are content-blind | pool rebuilt per step, no pool version |
| R4 | EXPAND reuses a snapshot id | `snapshot.py:634` step+map only |
| R5 | stale decisions reach the executor | no runtime version check |
| R6 | caches do not track map content | cache keys omit content versions |
| R7 | the session cannot replay a decision basis | versions not persisted per step |

Batch 2A adds seven versions, a unique snapshot identity, a two-stage content
diff, an evidence version, a candidate-pool revision manager, a stale-decision
guard, and an environment store. It does **not** change `m2b/**` or
`rgbd_recon/**`; the simulator keeps the authoritative `TargetEnvMap`.

## 2. Seven versions

Persisted per step in `versions/versions_step_NNNN.json` and embedded in every
snapshot's `metadata.versions`:

| version | semantics | detection | owner |
|---|---|---|---|
| `map_version` | `ACCEPTED_OBSERVATION_COUNT` | `COUNTER` | belief (unchanged) |
| `env_version` | `LEGACY_COUNT_SIGNATURE` | `COUNTER` | `EnvironmentMapAdapter` (unchanged) |
| `state_version` | `CALL_COUNT` | `COUNTER` | harness (one per `on_observation`) |
| `evidence_version` | `EVIDENCE_STATE_VERSION` | `INCREMENTAL_EVIDENCE_DIFF` | `EvidenceVersionTracker` |
| `map_content_version` | `CONTENT_VERSION` | `INCREMENTAL_VOXEL_DIFF` | `MapContentTracker` |
| `env_content_version` | `CONTENT_VERSION` | `INCREMENTAL_VOXEL_DIFF` | `MapContentTracker` |
| `candidate_pool_version` | `POOL_SIGNATURE_VERSION` | `CONTENT_HASH` | `PoolRevisionManager` |

Rules:

* content versions increase only when the contract fields really differ
  (`state`, `dirs`, `done` for target/environment; the four counters are
  excluded and documented as `excluded_fields`);
* no change ⇒ no increment, no delta, no file;
* `map_version`/`env_version`/`state_version` keep their legacy semantics; they
  are never re-interpreted as content versions;
* every entry carries `availability` (`AVAILABLE`/`UNAVAILABLE`/`UNKNOWN`) and
  the detection method, so a reader can tell a legacy counter from a content
  diff.

## 3. Two-stage content diff (M2-A)

`MapContentTracker` never mutates the map:

```text
probe(target_env) -> StagedDelta      # read-only comparison with the baseline
commit(staged, target_env)            # copy new arrays, swap baseline, +1
```

* `probe` is pure: it compares six arrays (target/env × state/dirs/done) and,
  when `record_indices` is on, records `flatnonzero` indices per field.
* `commit` copies the new arrays first, swaps the baseline, then increments
  `map_content_version`/`env_content_version` independently. Any exception
  leaves versions, delta and baseline untouched (no partially committed frame).
* a no-change frame is a no-op: identical version, `target_changed=false`.
* checkpoint recovery re-adopts the loaded arrays as the baseline without
  incrementing (the version is restored by the session, not recomputed).

Cost (synthetic 2.7 M-voxel map, 7 reps, `_scratch/bench_b2a_runtime.py`):
no-change commit 5.4 ms, single-voxel change 16.4 ms, six-array full change
200.7 ms (worst case only; fusion changes a tiny fraction), peak tracker memory
≈ 50 MB during commit. These numbers are recorded in
`docs/M4_3_2_BATCH2A_M2_PERF_LOG.txt`.

## 4. Evidence version (M2-B)

`EvidenceVersionTracker` derives a version from a five-field input signature
plus the effective configuration:

* fields: `observation_count_by_patch`, `observed_directions`,
  `completeness_score`, `boundary_fraction`, `sample_counts_by_patch`;
* configuration: an explicit allow-list (`patch_size_m`, `max_patches`,
  `boundary_fraction_threshold`, `sample_count_target`) hashed as
  `configuration_digest`;
* cache key: `(signature, map_content_version, env_content_version, config_digest, frame_id)`.

The evidence is computed **after** the fusion commit and the belief update, and
its dependency versions are read *before and after* the computation; a drift
discards the result and recomputes with the new dependencies. A change in the
per-patch observation counts therefore bumps `evidence_version` even when the
geometry is unchanged, which is what the frozen contract requires; `state_version`
(`CALL_COUNT`) is deliberately **not** an input.

## 5. Candidate pool and snapshot identity (M2-C)

`PoolRevisionManager` keeps three hashes:

| hash | content | effect |
|---|---|---|
| `geometry_hash` | camera pose (1e-4 quantised), target point, direction, standoff | `revision` +1 only on geometry change |
| `payload_signature` | geometry + gains + feasibility + cost + bindings | payload change without geometry keeps revision |
| `pool_signature` | sorted `(candidate_id, payload_signature)` + limit | `candidate_pool_version` +1 |

Rejected/colliding candidates do not change `pool_signature` (the manager
computes it from the *accepted* identities). A same-id candidate whose logical
target changed is recorded as a collision + `DEGRADED` rather than silently
overwriting history.

`SnapshotOrdinalAllocator` lives in the session tree:

```text
<session_dir>/snapshots/_ordinal.json      # episode_id, run_id, next, committed_upto
<session_dir>/snapshots/_ordinal.lock      # O_EXCL single-writer lock
```

Ids are `snap_s{step:04d}_map{map:04d}_c{content:04d}_p{pool:04d}_r{ordinal:04d}`.
The ordinal is reserved before a build and committed after the snapshot is
written; a restart scans `_rNNNN.json` files, refuses `next <= max` (regression)
and warns on gaps. Episode/run mismatches raise `OrdinalEpisodeMismatch`.
EXPAND rebuilds a snapshot at the same step and always reserves a new ordinal.

## 6. Stale decision guard (M2-D)

At build time the snapshot stores `metadata.versions` and
`metadata.state_fingerprint` (12 hex chars: base pose, six joints in URDF order,
camera pose, observation validity, depth-valid ratio, decision step; missing
fields ⇒ `UNKNOWN`, never a default). The guard runs between the Validator and
the executor:

```text
basis (snapshot) != current snapshot / versions / fingerprint
  -> STALE   : rebuild snapshot + ask the policy again, at most 2 times
  -> UNKNOWN : fail closed (STOP_UNCERTAIN), never execute
  -> FRESH   : execute
```

Comparison covers `snapshot_id`, `map_content_version`, `env_content_version`,
`state_version`, `evidence_version`, `candidate_pool_version` and the state
fingerprint. The report keeps an external aggregate code plus the exact
per-version detail; a rejection is recorded in the attempt log and the
executor is never called with the expired decision. Robot-state changes caused
by the execution itself are outside this check (the check is "at decision
time", not "after execution").

## 7. Environment persistence (M2-E)

`EnvironmentMapStore` writes under `<session>/environments/<episode>/environment/`:

```text
index.json               # ordered records with content_hash, dims, res, lo
env_v{version:06d}.npz    # full checkpoint: state, dirs, done, dims, res, lo
env_d{version:06d}.npz    # delta: {field}_idx / {field}_val
```

Version 0 and every `env_checkpoint_every` (default 5) are checkpoints, the
rest are deltas against the previous version. `load(version)` replays from the
nearest checkpoint and verifies the replayed array hash; `verify()` reports
missing/duplicated/out-of-order records; a corrupt `index.json` is quarantined.
Repeated saves of the same `env_content_version` are no-ops (no duplicate file).
The map store (`recording/map_store.py`) is untouched.

## 8. Wiring (all default-off)

| file | change |
|---|---|
| `agent_harness/config.py` | `versioning` section; `versioning_enabled` |
| `agent_harness/plugins.py` | `build_versioning_runtime(...)`; off ⇒ `None` |
| `agent_harness/harness.py` | runtime construction; `state_version+1`; commit map content; **evidence after fusion** when on; env persistence; `live_versions()`; close on episode end |
| `agent_harness/adapters.py` | release the previous runtime's ordinal lock on reset |
| `agent_harness/world/snapshot.py` | optional `snapshot_id/versions/parent_snapshot_id/ordinal/state_fingerprint` |
| `agent_harness/scan_loop_v2.py` | pool commit + versioned ids at both builds; per-step `versions_step_NNNN.json`; guard before execute with bounded rebuild |
| `agent_harness/versioning/*` | new package (contracts, config, map_content, evidence_version, pool, snapshot_identity, state_fingerprint, stale, env_store, step_versions, runtime) |

## 9. Invariants

1. content version changes ⇔ contract field content changed;
2. no-change frame ⇒ no version, no delta, no persisted file;
3. snapshot id is unique per build; same step may have several ids;
4. a snapshot mixes only one point in time (versions and fingerprint are read
   from the same observation);
5. `UNKNOWN` is never `FRESH`; an unknown dependency blocks execution;
6. a stale decision is never executed;
7. the legacy path is untouched when the feature is off;
8. no `m2b/**`/`rgbd_recon/**` edit;
9. the seven versions are persisted per step and can be replayed offline.

## 10. What this design does **not** claim

* coverage or reconstruction quality did not change;
* `map_version`/`env_version`/`state_version` semantics are unchanged;
* real VLM API behaviour is out of scope for M2-A..E tests (mock/fake-sim and
  real Isaac with the mock policy only);
* no new world model, no second memory, no new controller.
