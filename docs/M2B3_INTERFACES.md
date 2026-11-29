# M2-B.3 接口汇总

本文件合并自六个接口说明，保留原有约定与字段。


---

## OBSERVATION_SCHEMA.md

# Observation Schema

`m2b.platform.observation.ObservationBundle` is the only object a policy may
read.  It contains:

```text
ObservationBundle
  episode_id: str
  sensor: SensorFrame
  robot: RobotState
  camera_pose: Transform          # camera_optical -> world
  accumulated_target_cloud: (N,3) float32 | None
  environment_summary: dict
  coverage_state: dict
  scan_history: tuple[dict]
  previous_action: dict | None
  previous_action_result: dict | None
  task_description: str
```

`SensorFrame`:
- `simulation_frame_id: int`
- `timestamp: float` (seconds, same sample as RGB/depth)
- `rgb: (H,W,3) uint8`
- `depth: (H,W) float32`, metres
- `intrinsics: CameraIntrinsics`
- `poses: CameraPoseTriplet(planned, actual, mapping, ground_truth)`
- `target_mask: (H,W) bool | None`
- `target_mask_source: "oracle_semantic" | "perception" | "future_real" | "none"`
- `depth_valid_pixels`, `target_valid_pixels`
- `observation_valid`, `invalid_reason`

`RobotState`:
- `base_pose: mobile_base -> world`
- `camera_pose: camera_optical -> world`
- `joint_positions_rad: (6,)`
- `base_from_arm: Transform | None`

Rules: metres, radians, quaternions wxyz, no GT mesh or GT coverage in the
observation.  `target_mask_source` is mandatory for provenance.


---

## ACTION_SCHEMA.md

# Action Schema

`m2b.platform.action.RobotAction`:

```text
action_id: str
action_type: MOVE_TO_VIEW | MOVE_BASE | MOVE_ARM | CAPTURE_RGBD | STOP | WAIT
target_camera_pose_world: camera_optical -> world | None
look_at_world: (x,y,z) | None
preferred_base_pose_world: mobile_base -> world | None
standoff_m: float | None
timeout_s: float | None
parameters: dict
```

`MOVE_TO_VIEW` requires a target camera pose; `MOVE_BASE` requires a preferred
base pose.  A policy never calls Isaac directly.

`ActionResult`:

```text
action_id: str
execution_status: OK | FAILED | INVALID_OBSERVATION | TIMEOUT
actual_camera_pose: camera_optical -> world | None
actual_base_pose: world | None
actual_arm_state_rad: tuple | None
observation_valid: bool
valid_target_pixels: int
valid_depth_pixels: int
failure_reason: str | None
detail: dict
```

`FAILED` requires a non-empty `failure_reason`.  `INVALID_OBSERVATION` is used
when the motion completed but the target mask/depth gate failed.


---

## POLICY_INTERFACE.md

# Policy Interface

```python
class ScanPolicy(Protocol):
    name: str
    def reset(self, task: dict | None = None) -> None: ...
    def act(self, observation: ObservationBundle) -> PolicyDecision: ...
    def update(self, action_result: ActionResult) -> None: ...
```

`PolicyDecision(action, reason, diagnostics)` wraps one `RobotAction`.
Policies must not import Isaac Sim, mutate the map, or read GT.

Implemented:

- `FixedViewPolicy(camera_poses, standoff_m=0.65)` — open-loop sequence.
- `LocalGreedyNBVPolicy(planner, standoff_m=0.55)` — adapter around the existing
  Local Greedy NBV; `planner(observation)` returns `(camera_pose, diagnostics)`.
- `MockVLMPolicy(views, max_replans=2)` — deterministic state-driven mock; it
  chooses a view with zero coverage if the summary says so and stops after
  repeated failures.  It is **not** a vision-language model.

Swap policy only: `run_scan_episode(simulator=..., policy=..., task=...)`.


---

## MAPPING_INTERFACE.md

# Mapping Interface

Three logical layers are kept distinct:

1. **Target Geometry Map** — `m2b.mapping.target_env.TargetEnvMap.target`
   (`VoxelMap`): observed target surface, observation directions, done counts,
   normals.  Only target-labelled depth pixels enter it.
2. **Environment Map** — `TargetEnvMap.env`: ground, supports, robot and
   obstacles; used for A*/IK/clearance, never for target coverage.
3. **Coverage State** — `estimated_coverage()`, frontier counts and per-region
   histories.  It is a statistics layer, not a mesh and not GT.

Rules:
- update needs `depth_m`, a semantic/target mask, `T_world_from_camera_optical`
  and `K`; invalid depth is not free space;
- target and env share one voxel grid;
- no GT mesh is imported by mapping or policy;
- `evaluate_m2b1.py` is the only GT consumer and runs offline.

The old `m2b/nbv/target_nbv.py` reads only these maps; a future policy can be
given a read-only snapshot without owning the map.


---

## CAMERA_POSE_INTERFACE.md

# Camera Pose Interface

```python
class CameraPoseProvider(Protocol):
    name: str
    def get_pose(self, timestamp: float) -> Transform: ...
```

`GroundTruthPoseProvider(pose_reader)` returns the simulator camera prim pose
as `camera_optical -> world`.  Future `NoisyPoseProvider`, odometry and SLAM
providers implement the same method; only `mapping` consumes their output.

Per sensor frame, four poses are recorded:

- `planned` — candidate pose from policy/IG;
- `actual` — FK pose after execution;
- `mapping` — pose actually used for backprojection/fusion (must be actual);
- `ground_truth` — oracle camera prim pose, diagnostics only.

`CameraPoseTriplet.errors()` reports translation/rotation errors.  The runner
must reject a frame when `observation_valid` is false; it must not silently
fall back to `planned` or `ground_truth`.

Future pose-noise mode must switch `mapping` to the estimated pose while
keeping GT only in the offline evaluation record.


---

## SCAN_EPISODE_SCHEMA.md

# Scan Episode Schema

`EpisodeRecorder(root, episode_id)` writes:

```text
root/<episode_id>/
  episode.json                 summary + frame index + GT evaluation
  frames/0000/sensor.npz       rgb, depth, target_mask
  frames/0000/record.json      observation/pose/robot/policy/action/result/map snapshot
```

`episode.json` frame entries include:

- `frame`, `simulation_frame_id`, `timestamp`;
- `observation_valid`, `invalid_reason`, `depth_valid_pixels`,
  `target_valid_pixels`, `target_mask_source`;
- `poses.{planned,actual,mapping,ground_truth}` and pose errors;
- `robot` base/camera/joints;
- `coverage_state`, `environment_summary`;
- `previous_action`, `previous_action_result`;
- `policy` decision, `action_result`, `map_snapshot`, `execution`.

Replay: `EpisodeReplay(episode_dir)` exposes `__len__`, `frame(i)`,
`sensor(i)`, `action(i)`, `action_result(i)`, `evaluate()`.

Oracle data (GT mesh, GT camera pose, GT coverage) must be stored separately
from the policy-visible fields; `record.json` keeps GT only under
`poses.ground_truth` for diagnostics.
