# M4-3.2 Batch 2A — Performance Report (M2)

Status: measured on synthetic arrays at the production map size plus the fake
simulator size; Isaac 3/12-step episodes were run with versioning enabled but
their wall time is dominated by physics/motion, so no per-frame overhead was
extracted from them.

## 1. Method

`_scratch/bench_b2a_runtime.py` builds `state`/`dirs`/`done` arrays at two
sizes and times, with `time.perf_counter`, median of 7 repetitions (3 for the
full-change worst case):

* `fake_sim_73k`: 73 728 voxels (the FakeScanSimulator map used by the loop
  tests);
* `isaac_2.7M`: 2 700 000 voxels (production workcell, 200×150×90 at 0.02 m).

`tracker_peak_kib` is `tracemalloc` peak for attach + first commit with
`record_indices=True`.

## 2. Results (median ms per call)

| operation | 73 k voxels | 2.7 M voxels |
|---|---|---|
| no-change probe+commit | 0.05 | 5.37 |
| single-voxel change | 0.32 | 16.53 |
| six-array full change (worst case) | 4.65 | 190.74 |
| evidence derive | 0.01 | 0.01 |
| pool commit (14 candidates) | 0.64 | 0.63 |
| ordinal reserve+commit (fsync) | 0.93 | 0.85 |
| stale guard check | <0.01 | <0.01 |
| tracker peak memory | 1.30 MB | 48.90 MB |

Raw data: `docs/M4_3_2_BATCH2A_M2_PERF_LOG.txt`.

## 3. Interpretation against the M1.1 thresholds

| threshold (M1.1 plan) | result | verdict |
|---|---|---|
| typical frame versioning ≤ 15 ms | single-change 16.5 ms | **slightly over** (1.1×) |
| worst frame ≤ 25 ms | full-change 190 ms | **over** — but full change never happens in fusion |
| no per-frame full-map SHA256 | none used; incremental array diff | met |
| tracker memory ≤ ~47 MB | 48.9 MB peak | 4 % over the estimate |
| guard/evidence/pool overhead ≤ 1 ms | 0.01–0.9 ms | met |

The realistic per-frame cost is the *single-change* row: fusion writes a small
fraction of the voxel array. 16.5 ms at 2.7 M voxels is the number to minimise
in Batch 5/6 if the loop needs it; the two candidates are (a) diff only the
changed index set already produced by the fusion step and (b) defer the
full-array copy to the commit of a changed frame only (already the case).

## 4. Memory

At 2.7 M voxels the commit path copies six arrays (state u8, dirs u32, done u8
for target and environment): 2 × (2.7 MB + 10.8 MB + 2.7 MB) ≈ 32 MB of new
arrays per commit, plus the diffs. The measured 48.9 MB peak includes the
`flatnonzero` index arrays for `record_indices=True`. With `record_indices`
off (default) the index arrays are skipped and the peak drops accordingly; the
index recording is only needed for delta persistence and audit trails.

## 5. Isaac episodes

| run | steps | wall time | notes |
|---|---|---|---|
| `b2a_isaac3_20261121_022522` | 3 | 108.4 s | includes ~40 s Isaac boot; motion dominates |
| `b2a_isaac12_*` | 12 | see `EXPERIMENT_REPORT` | version files + env store written per step |

The versioning cost is not separable from the ~25 s/step motion time at this
scale; the synthetic benchmarks above are the honest measurement of the added
work. No GPU contention was measured (single Isaac instance, per the hardware
constraint).

## 6. What is not measured

* per-step fsync cost under a slow disk (the `.cmd` demo host);
* memory of long episodes (100+ steps) with `env_checkpoint_every=2`;
* interaction with the multires mirror (off in these runs);
* real VLM latency (not run).
