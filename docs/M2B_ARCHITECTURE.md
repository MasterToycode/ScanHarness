# M2-B Architecture — Online Greedy NBV on a Physical Mobile Manipulator

## 1. Scope

M2-B moves from the fixed-base M2-A arm to a wheel-driven mobile base that
carries the UR10e and its wrist RGB-D camera. The policy must decide every next
view from the online map, not from a precomputed schedule.

```
Isaac physics (wheels, arm, camera)
        │  RGB-D + actual joints + actual base pose
        ▼
RGBDFrame ──► VoxelMap.update ──► frontier / surface / free / unknown
        │                              │
        │                              ▼
        │                    CandidateGenerator (fresh every iteration)
        │                              │
        │                    score_views (IG) + A* + IK/clearance
        │                              │
        └──────────────► OnlineGreedyNBV.select_best
                                       │
                          base path + wheel velocities
                                       │
                          arm joint targets + capture
                                       │
                                ScanState + decision log
```

Ground truth is loaded only after a run for evaluation. No GT, mesh, or
precomputed view list enters candidate generation, scoring, IK, A*, or control.

## 2. Coordinate and control conventions

- World: Isaac stage, +Z up, metres.
- Mobile base: chassis frame; `T_world_from_mobile_base` is read from PhysX
  after every wheel step, never written.
- UR10e chain: `T_base_link_from_wrist_3_link` from pure NumPy FK.
- Camera: optical frame `+X right, +Y down, +Z forward`; actual GT pose is read
  from the camera prim for validation only.
- `T_world_from_camera = T_world_from_base @ T_base_from_arm @ T_arm_from_tool @ T_tool_from_camera`.

## 3. Physical mobile base

- Asset: `assets/mobile_base/carter/carter.usda` (Carter physics variant).
- Four Carter joints plus six UR10e joints form one PhysX articulation.
- Wheel commands are angular velocities `(left, right)` through the wheel
  joints; there is no teleport and no direct root-transform write.
- The UR10e's own `root_joint` is re-parented to the chassis; a passive front
  caster is added so the arm's mass does not tip the base.
- Measured: base-only 0.9053 m / 120 steps, yaw drift -0.016°; with UR10e
  0.9119 m / 86.13° turn; wheel slip 4–5%; camera FK vs USD 9.9e-6 m.

## 4. Online map

`m2b/mapping/voxel_map.py`:

- Voxel states: `UNKNOWN`, `FREE`, `SURFACE`.
- A surface voxel becomes `DONE` after `min_dirs >= 2` observation directions
  separated by at least `min_angle_deg = 35°`.
- `update(depth_m, T_world_from_camera_optical, K)` unprojects valid depth,
  marks surface, walks rays for free space, and updates frontier.
- `frontier_cells()` returns discovered surface voxels not yet done.
- `estimated_coverage()` is the policy-side estimate; GT coverage is separate.
- Canonical run: `res=0.02 m`, bounds `[-1.8,-1.3,-0.2]..[1.8,1.3,1.2]`.

## 5. Candidate generation

`m2b/nbv/candidates.py` — regenerated on every iteration from the current map:

1. Cluster current frontier (or surface) cells.
2. For each target, sample base stations on rings around the workspace center.
3. For each station, place the camera between base and target at a standoff
   distance and one of two camera heights.
4. Reject candidates already visited/failed in this run.

No list survives across iterations as a schedule; only the IDs of visited or
failed candidates are retained as feedback.

## 6. IG, feasibility, motion cost

- `m2b/nbv/scoring.py::score_views`: frustum + depth window + incidence angle +
  map-surface occlusion + exact "would become done" count.
- `m2b/nbv/feasibility.py`: IK from current joints, joint-limit check, coarse
  arm/map clearance, maximum joint change.
- `m2b/motion/astar.py`: 2-D 8-neighbour A* over an inflated surface map.
- `m2b/nbv/greedy.py`: every iteration re-scores the complete current pool and
  picks `argmax IG / (path_length + arm_weight * arm_cost + eps)`.

## 7. Execution

`scripts/run_m2b_scan.py`:

1. Retract the arm to home.
2. Drive the actual wheels along the A* path (proportional heading control).
3. Rotate to the candidate base yaw.
4. Move the arm to the IK joint target and wait for settling.
5. Refresh the camera, capture RGB-D, reconstruct with the FK pose, update map.
6. Write per-iteration decision JSON and the next iteration regenerates all
   candidates.

Failure classes are recorded per iteration (`base_blocked`,
`path_unreachable`, `ik_failed`, `arm_collision`, `execution_timeout`,
`zero_information_gain`).

## 8. Live visualization

- `scripts/live_cloud_viewer.py` (Open3D) listens to `latest_cloud.npz`,
  redraws one point cloud in place, and supports RGB / Depth / Normal.
- `scripts/publish_live_cloud.py` writes atomically and is called by the scan
  loop after each frame.
- Isaac viewport is used for the robot/physics view; Open3D is the color point
  cloud view because Isaac `UsdGeom.Points` per-point color was unreliable.

## 9. Known boundaries

- No full arm mesh self-collision or motion planner; feasibility uses IK,
  joint limits, and a coarse FK-point clearance check.
- Wheel slip 4–5%; base arrival tolerance is 0.15 m.
- Some predicted gains are not realized; zero-gain candidates are recorded and
  filtered by candidate group feedback.
- The 9-view fixed baseline (`runs/m2b_fixed12_20261113_193156`) is compared
  with the first 9 frames of the online run; GT visible union is 16.22% vs
  26.55% at equal frame budget.
- The Open3D viewer overlays candidates, selected base, A* path, and current
  base from `latest_plan.npz`; it is not an Isaac-native control panel.
