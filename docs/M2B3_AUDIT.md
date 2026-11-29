# M2-B.3-A Audit: Local Greedy → Global Coverage-aware NBV

Date: 2026-11-14. Scope: read-only audit of the current `m2b/` stack plus the
M2-B.2 audit evidence. No historical run or asset was modified.

## 1. Executive answer

The Local Greedy policy is not short of candidates. It is short of **global
region allocation**:

1. `generate_view_pool()` builds a broad pool (clusters x 4 families x
   azimuth x 2 radii), but `plan_next_view()` immediately ranks every candidate
   by predicted frontier gain and keeps only `max_gain_candidates` (240).
2. The frontier cluster with the largest visible area (target 0, the mid-body
   centroid) wins almost every top slot. The policy then evaluates only those
   240 and logs only the top 20. Thus the logged "pool" is not the real pool,
   and the planner never sees a nose/tail/left-flank candidate that is slightly
   lower in raw gain.
3. The old 12-view run stored 240/240 top candidates on target 0. That is an
   **IG ranking** bias, not a `view_pool` truncation bias.

The M2-B.2 audits add the execution-side failure: planning uses the ideal
`c.camera_pose`, while execution uses the IK solution and actual FK pose. The
FK camera may differ by 0.02–0.16 m from the planned pose; no pre-execution FK
check compares the two. One view (`iter_06`) ended 1.75 mm from a surface,
producing a black image and a 5 cm near-clip loss of 55,573 target pixels.

## 2. Seven required questions

### 2.1 Why target 0 fills the candidate pool

- Candidate targets come from `_cluster_centres(frontier, ...)` and
  `_add_extreme_targets(...)` in `m2b/nbv/view_pool.py`.
- Every candidate stores `target_world`; multiple candidates around a target
  are generated for four families, 12 azimuths, 5 eye-height deltas and 2 base
  radii.
- `m2b/nbv/view_pool.py:340-362` interleaves the **complete pool** by
  `(family, target)`, so the pool itself is not target-0-only.
- `m2b/nbv/target_nbv.py:193-203` scores **all** candidates, then does
  `np.argsort(-gains)[:240]`. The 240 highest raw frontier counts are
  dominated by target 0 because it is the largest visible frontier cluster.
- `m2b/nbv/target_nbv.py:208-246` evaluates feasibility only for that top-240
  subset. Candidates outside the subset are never checked and never logged.
- `scripts/run_m2b1_scan.py:342` and `:577` persist only `scored[:20]`.
  The complete candidate pool, its target distribution and the discarded
  reasons are not persisted.
- The audit's 240/240 target-0 observation is therefore fully explained:
  **top-K by raw IG**, followed by a 20-item log cap.

### 2.2 Candidate generation and truncation call chain

```
run_m2b1_scan.plan_next()
  -> m2b.nbv.target_nbv.plan_next_view()
       -> view_pool.generate_view_pool(target_map, env_map, ...)
            -> _cluster_centres / _add_extreme_targets
            -> 4 families x azimuths x deltas x radii
            -> interleave (family, target)
       -> score_target_views(target_map, env_map, poses, ...)
       -> argsort(-gain)[:max_gain_candidates]     # 240: the real truncation
       -> A* path + check_candidate (IK, limits, clearance)
       -> ScoredCandidate(gain, path, feasibility, motion, score)
       -> max(score)                              # executed view
```

The truncation point that matters is `target_nbv.py:203`, not
`view_pool.py`. The log cap is `run_m2b1_scan.py:342/577`.

### 2.3 Global target vs local target centroid

There is currently **no global target**. `ViewCandidate.target_world` is a
local surface/frontier cluster centre. There is no task-level region, no
region state, no global exploration budget and no region selection. The
"target 0" in the audit is simply the first local cluster returned by the
current map, not a semantic global region.

### 2.4 IG and motion cost

IG (`m2b/nbv/scoring.py:41-187`, `score_target_views` wrapper):

- candidate pose is optical→world;
- a frontier voxel counts only if it is inside the frustum, within
  `[0.05, 20] m`, at an incidence angle <= 75 deg from the map normal, and
  unoccluded by a `SURFACE` voxel;
- with `min_dirs=2`, the voxel must become *done* after adding the candidate
  direction; the score is that count (capped at `max_cells=6000`).

Motion (`target_nbv.py:243`):

```
motion = path.length_m + 0.15 * arm_cost_rad
score  = gain / (motion + 1e-6)
```

A*: `m2b/motion/astar.py` 2-D 8-neighbour grid, resolution 0.05 m,
robot radius 0.30 m, env/target surface inflated. There is no region reward,
no global budget and no normalized cost across regions.

### 2.5 Actual FK vs planned camera pose

- Planning uses the ideal `c.camera_pose` (from `camera_optical_from_look_at`)
  to compute IG and clearance.
- Execution sends the IK `q_goal`, drives the arm, then `observe()` does:
  `capture_frame` → `capture_camera.refresh()` → `fk_pose = robot.camera_pose()`.
- `gt_pose` is the camera prim's world pose; `fk_pose` is the URDF FK pose.
- The current code does **not** compare the executed FK pose with the planned
  candidate pose before accepting the observation. M2-B.2 measured 0.02–0.16 m
  and 1.7–7.3 deg differences; the executed view can therefore have much less
  overlap with the predicted one.
- `scripts/run_m2b1_scan.py:235-236` feeds the executed `fk_pose` into the
  reconstruction, which is correct; the defect is the unverified plan→execution
  gap, not the cloud transform.

### 2.6 5 cm near clip and target-pixel statistics

- `scripts/run_m2b1_scan.py:236`:
  `reconstruct_frame(fk_frame, min_depth_m=0.05)`.
- `TargetEnvMap.update(frame.depth, labels, ...)` uses the **unclipped** depth,
  so the map can record surface closer than 5 cm.
- `M2B2_PER_FRAME_AUDIT.md` proves the only cloud loss is
  `count(0 < depth < 0.05) = 64,691` pixels; all land on the GT hull.
- `labels_target_px` is the count of pixel labels equal to the aircraft class,
  before the depth crop (`run_m2b1_scan.py:250`); it is not the number of
  reconstructed points.

### 2.7 Online map vs offline GT boundary

- Online: `TargetEnvMap` (target/env two `VoxelMap`s), fed only by RGB-D +
  semantic labels + FK pose. `estimated_coverage()` is
  `done/discovered`, not full-surface coverage.
- Offline: `scripts/evaluate_m2b1.py` / `m2b/multiview/evaluation.py` read
  `pointcloud_world_fk.ply` and the GT OBJ/S3 mesh, crop to the aircraft bbox,
  and compute accuracy/completeness/Chamfer/F-score.
- GT is never read by `plan_next_view`, `score_target_views` or `check_candidate`.
- Current canonical does not save a final fused PLY, so offline evaluation can
  only concatenate per-frame clouds; this is a logging gap, not a planning leak.

## 3. Reuse / modify / add

### Reuse unchanged

- `m2b/mapping/voxel_map.py` (three-state map, done directions).
- `m2b/mapping/target_env.py` (target/env split, occupancy/obstacle APIs).
- `m2b/motion/astar.py`, `m2b/mobile/robot.py`.
- `m2b/nbv/scoring.py` (IG kernel).
- `rgbd_recon/geometry.py`, `types.py`, `transforms.py`, `evaluation.py`.
- Open3D live viewer and S3 assets/support workcell.

### Must modify

1. `m2b/nbv/target_nbv.py`
   - replace global top-K gain truncation with stratified quota by region
     (each valid region gets a minimum number of candidates, then gain order);
   - persist the complete pool, its region/target counts and rejected reasons;
   - validate executed FK vs planned pose before accepting a view.
2. `scripts/run_m2b1_scan.py`
   - save full candidate pool / scoring log, semantic mask, Depth, K and a
     final fused PLY;
   - save post-execution `target_px`, `valid_depth_px`, camera-target distance;
   - no-success for target mask = 0.
3. `m2b/nbv/view_pool.py`
   - add section-wise candidates with base and arm reachability jointly
     checked; no fixed book.

### Add

- `m2b/coverage/global_coverage_map.py`
- `m2b/coverage/region_state.py`
- `m2b/coverage/coverage_updater.py`
- `m2b/coverage/global_region_planner.py`
- `m2b/nbv/global_coverage_aware_nbv.py`
- `scripts/run_m2b3_scan.py`
- dashboard additions to `scripts/live_cloud_viewer.py`
- tests for region state, global map, planner, quota/stratified truncation.

## 4. Known constraints carried forward

- Historical runs are immutable: `m2b1_canonical_20261113_231016`,
  `m2b2_div24_20261114_163408`, etc.
- The UR10e reach envelope and the 1.7 m fuselage cannot be covered by one
  fixed base; base station relocation is a legitimate part of the action, but
  it must be computed online from the current map, not from GT.
- Current target map has only the observed side; a global planner may choose
  a region that has no observed surface yet. The region must come from a
  configured workspace ROI + observed axis/frontier, never from GT.
- No ICP/SLAM/RL/pose noise in this phase.
- 50% / 60% remains a research target, not a guaranteed acceptance number; the
  first acceptance is the mechanism: region selection changes, candidates are
  regenerated, and the robot visits previously unobserved regions.

## 5. Immediate next gate

Before adding global modules:

1. fix the Local Greedy baseline's stratification/logging/FK validation;
2. run 12 views;
3. write `M2B3_LOCAL_BASELINE_REPORT.md`;
4. only then implement the Global Coverage Map and Global Region Planner.

This order is mandatory; a Global planner layered on the current broken
top-K/fk loop would inherit the same bugs.
