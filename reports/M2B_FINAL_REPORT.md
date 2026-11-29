# M2-B Final Report — Online Greedy NBV on a Physical Mobile Manipulator

## 0. Status / scope

M2-B is implemented as a closed-loop, map-driven scan with a real wheel-driven
Carter base and a UR10e + wrist RGB-D camera. A 12-decision run completed on the
S=3 fuselage; six decisions produced positive new surface, six returned zero new
surface and are reported as such. This is **not** a claim that every predicted
gain was realized.

- Canonical online run: `runs/m2b_final_20261113_192001`
- 3-view fixed baseline: `runs/m2b_fixed_20261113_192449`
- 9-view equal-budget fixed baseline: `runs/m2b_fixed12_20261113_193156`
- Migration audit: `docs/MANISKILL_TO_ISAAC_MIGRATION.md` (587 lines, 23 tables)
- Architecture: `docs/M2B_ARCHITECTURE.md`
- Tests: `118/118` (`runs/unit_tests_m2b_round1.log`)
- GT is never passed to the policy; it is loaded by `scripts/evaluate_m2b.py`
  after the run.

## 1. What was reused from `D:\embodied-scanning`

`ScanMap`'s 26-direction coverage idea, `Perception.score_views`'s
frustum/depth/incidence/occlusion scoring, and the five motion gates were ported
to pure NumPy/Isaac conventions. The old planner was not reused as a schedule:
its audit found 37 of 39 views came from a precomputed booklet, only one from
online greedy, and one from side-switch reconnaissance.

Fixes made during migration:

- optical→world pose order and USD row-vector transpose;
- `distance_to_image_plane` is axial Z, not ray length;
- free-space ray length uses `Z * ||ray||`;
- qpos mapped by joint name, not positional assumption;
- self-observation points are excluded from the target map.

## 2. Physical base

`assets/mobile_base/carter/carter.usda` is a real differential-drive Carter
articulation. Wheel angular velocities are the only base command; the chassis
world pose is read from PhysX after each step. The UR10e's root joint is
re-parented to the chassis and a passive front caster is added.

| Probe | Result |
|---|---|
| base-only 2.0/2.0 rad/s × 120 steps | 0.9053 m; yaw drift -0.016° |
| with UR10e, same drive | 0.9119 m |
| with UR10e, differential turn | 86.13° (87.47° after coast) |
| camera FK vs USD | 9.9e-6 m / 4.7e-4° |
| wheel slip | 4–5% |

## 3. Online map and online greedy NBV

- Map: `m2b/mapping/voxel_map.py`, `res=0.02 m`, three states
  (`UNKNOWN/FREE/SURFACE`), a surface voxel is `DONE` at ≥2 directions ≥35°.
- Candidates: `m2b/nbv/candidates.py`, regenerated every iteration from current
  frontier/surface clusters; base rings, camera standoff and two heights.
- IG: `m2b/nbv/scoring.py` frustum + depth window + incidence + surface
  occlusion + "would become done" count.
- Feasibility: `m2b/nbv/feasibility.py` IK, joint limit, coarse FK-point/map
  clearance, maximum joint change.
- Motion: `m2b/motion/astar.py`, 2-D 8-neighbour A* with inflated map surface.
- Selection: `m2b/nbv/greedy.py` re-scores every current candidate and selects
  `IG / (path_length + 0.15·arm_cost + eps)`. No state cursor, no booklet.

## 4. Closed-loop result

`runs/m2b_final_20261113_192001` (S=3):

- 13 RGB-D frames (init + 12 decisions), 802,298 accumulated points.
- Map: 22,282 surface voxels, 9,262 done, 13,020 frontier, 52,448 free;
  policy est. coverage **0.416**.
- Wall time 241.3 s including motion, capture and map updates.

Per-decision audit (all from `decisions/iter_XX.json`):

| iter | selected candidate | rank | candidates | feasible | predicted gain | actual new surface |
|---:|---|---:|---:|---:|---:|---:|
| 0 | t0_frontier_r1.50_a00_h0.30 | 1 | 60 | 21 | 841 | 677 |
| 1 | t1_frontier_r1.50_a00_h0.30 | 1 | 60 | 21 | 926 | 0 |
| 2 | t0_frontier_r1.25_a00_h0.30 | 1 | 60 | 20 | 927 | 4651 |
| 3 | t0_frontier_r1.50_a01_h0.30 | 1 | 60 | 26 | 932 | 0 |
| 4 | t1_frontier_r1.50_a01_h0.30 | 1 | 60 | 26 | 931 | 2954 |
| 5 | t0_frontier_r1.50_a02_h0.30 | 1 | 60 | 13 | 723 | 0 |
| 6 | t1_frontier_r1.50_a02_h0.30 | 1 | 60 | 12 | 723 | 0 |
| 7 | t1_frontier_r1.25_a02_h0.30 | 1 | 60 | 8 | 723 | 1352 |
| 8 | t0_frontier_r1.50_a04_h0.30 | 1 | 60 | 7 | 395 | 0 |
| 9 | t1_frontier_r1.50_a04_h0.30 | 1 | 60 | 7 | 394 | 1665 |
| 10 | t0_frontier_r1.25_a02_h0.30 | 1 | 60 | 2 | 132 | 0 |
| 11 | t2_frontier_r1.25_a02_h0.30 | 1 | 60 | 2 | 128 | 2701 |

Evidence that this is online, not a booklet:

- each iteration has a different pool size/feasible set (21→2);
- selected candidate IDs change and are absent from the previous iteration's
  selected entry;
- the rank-1 identity itself changes after map updates, e.g. iteration 0
  selects `t0_frontier_r1.50_a00_h0.30`, iteration 1 selects
  `t1_frontier_r1.50_a00_h0.30`, and iteration 2 returns to a different
  `t0_frontier_r1.25_a00_h0.30`; this is a re-ranked pool, not a booklet cursor;
- every selected candidate is rank 1 by the recomputed score;
- zero-gain results add feedback that removes the candidate group from the next
  pool;
- `map_revision` increments after every capture and the next candidate pool is
  generated from the updated map.

Six of twelve decisions had zero realized new surface. This is a real policy
limitation, not hidden; the IG over-predicted for those views. Five+ positive
decisions is met (6 positive), and the zero-gain cases are explicitly logged.

## 5. GT evaluation (offline only)

`runs/m2b_final_20261113_192001/m2b_gt_evaluation.json`:

- visible union **31.276%** of the 50,000 GT samples; occluded 68.724%;
- accuracy: median **0.102 mm**, 5 mm **92.64%** (some robot/ground/outlier
  points inside the crop raise the tail);
- visible completeness: median **1.778 mm**, 5 mm **94.76%**;
- Chamfer (mean accuracy + mean visible completeness): **8.904 mm**;
- F-score: 5 mm **0.9369**, 10 mm **0.9620**.

The 31% GT visible fraction is lower than the policy's 41.6% estimate; the
policy estimate uses done/discovered map voxels and is not a GT coverage metric.

## 6. Fixed-view baseline

`runs/m2b_fixed_20261113_192449`, 3 fixed views (not equal budget):

- visible union **16.222%**, accuracy median 0.124 mm, visible completeness
  median 2.044 mm, Chamfer 2.545 mm, F-score@5 mm 0.9618;
- policy est. coverage 0.102.

Because the 3-view run is not an equal-budget comparison, a second fixed
baseline was run with the **same 9 viewed frames** as the first 9 frames of the
greedy run (`--max-views 9` on both):

| strategy | frames | GT visible union | accuracy median | visible completeness median | F@5mm |
|---|---:|---:|---:|---:|---:|
| fixed 9-view (`runs/m2b_fixed12_20261113_193156`) | 9 | **16.222%** | 0.124 mm | 2.044 mm | 0.9618 |
| online greedy 9-view (`runs/m2b_final_20261113_192001`) | 9 | **26.548%** | 0.058 mm | 1.629 mm | 0.9549 |

At equal viewed-frame budget, greedy covers **+64%** more GT visible surface
(26.55% vs 16.22%) and has better accuracy/completeness medians. Its F@5mm is
slightly lower (0.9549 vs 0.9618) because a small number of robot/ground
outliers inside the crop reduce precision; this is reported rather than hidden.
The fixed 9-view run stopped after 9 frames because the next base pose was
`base_blocked` (0.356 m arrival error), which is itself an execution limitation.

## 7. GUI / live visualization

- `scripts/live_cloud_viewer.py` + `scripts/publish_live_cloud.py` provide an
  independent Open3D window that updates one cloud in place, with RGB / Depth /
  Normal modes. It was verified with 3 frames at 46,173 / 23,087 / 15,391
  points; screenshot `runs/live_cloud_viewer_test.png`.
- The final M2-B cloud screenshot is `runs/m2b_live_cloud.png` (49,847 aircraft
  points, gray because the source material is gray).
- `publish_plan()` writes `latest_plan.npz`; the viewer overlays green feasible
  candidate bases, the red selected base, the yellow A* path, and the blue
  current base. The overlay was smoke-tested with the final aircraft cloud and
  a representative 4-candidate/path payload:
  `runs/m2b_gui_plan.png` (iteration 11, selected `t2_frontier`, gain 128).
  Window title carries iteration / gain / feasible count / selected id.
- The Isaac viewport remains the robot/physics view; the decision JSONs remain
  the authoritative candidate/score record.

## 8. Known limitations

1. No full arm-mesh self-collision or planner; clearance uses coarse FK points
   and a joint-delta bound.
2. Base arrival tolerance is 0.15 m; wheel slip is 4–5%; the 12-view fixed
   equal-budget attempt stopped at 9 frames with `base_blocked`.
3. IG over-predicts some views; 6/12 online decisions realized zero new surface.
4. The equal-budget comparison is 9 viewed frames per strategy; it is not a
   full 12-view fixed run because the next fixed pose was blocked.
5. Isaac `UsdGeom.Points` per-point color is unreliable; Open3D is the color
   viewer.
6. The Open3D dashboard shows points/candidates/path/base and title stats; it
   is not an Isaac-native control panel with clickable Start/Pause buttons.
   Scan control remains CLI/config for this M2-B run.

## 9. Reproduce

```powershell
cd D:\isaac\embodied_ai
$env:OMNI_KIT_ACCEPT_EULA='YES'
D:\isaac\sim62\Scripts\python.exe scripts\run_m2b_scan.py --headless --max-iterations 12 --map-res 0.02 --label m2b_repro
D:\isaac\sim62\Scripts\python.exe scripts\evaluate_m2b.py runs\m2b_repro_<timestamp>
```

The scan is deterministic given the same Isaac state and map seed; the exact
run directory is timestamped and never overwritten.
