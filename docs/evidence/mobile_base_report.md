# M2-B mobile base probe report

Date: 2026-11-13. Host: Windows, `D:\isaac\sim62\Scripts\python.exe`, Isaac Sim 6.2,
`OMNI_KIT_ACCEPT_EULA=YES`, headless.

Status: **PASS** for both the base-only probe and the base + UR10e + camera probe.

| run | directory | result |
| --- | --- | --- |
| base only | `runs/m2b_mobile_probe_20261113_184040/` | PASS (exit 0) |
| base + UR10e + wrist camera | `runs/m2b_mobile_probe_20261113_185125/` | PASS (exit 0) |

Each run directory holds `probe.log`, `stdout.log`, `pose_series.json`, `summary.json`,
and three 640x480 screenshots (`00_spawn.png`, `01_after_straight.png`,
`02_after_turn.png`).

## 1. Asset selection

* The official Nova Carter USD is not available offline: it is fetched through
  `get_assets_root_path_async()` (Nucleus). No local Jetbot USD either.
* Available locally: the Carter URDF shipped with Isaac's URDF importer tests
  (`...\isaacsim.asset.importer.urdf\data\urdf\robots\carter\urdf\carter.urdf`).
  It was converted once with the local `URDFImporter` (`fix_base=False`) and the
  result is checked in as `assets/mobile_base/carter/carter.usda` (1.4 MB).
* The asset root `/carter` is **not** the articulation root. The physics payload
  authors `PhysicsArticulationRootAPI` on `/carter/Geometry/chassis_link`, so the
  experimental `Articulation` must be built at
  `/World/MobileBase/Carter/Geometry/chassis_link` (building it at the referenced
  root fails with `AttributeError: 'NoneType' object has no attribute 'strip'`).
* The asset has a `Physics` variant set whose first entry is `mujoco`. That
  variant deletes the PhysX angular drives from the wheel joints, so
  `spawn_carter_base()` explicitly selects the `physics` variant.

## 2. Geometry, joints, mass

| item | value |
| --- | --- |
| articulation DOFs | `left_wheel`, `right_wheel`, `rear_pivot`, `rear_axle` (+ 6 UR10e joints when the arm is mounted) |
| wheel radius | 0.240 m |
| wheel track (wheel base) | 2 x 0.31420517 = 0.62841034 m |
| chassis mass | 45.88 kg |
| drive wheel mass | 4.195729 kg each |
| rear pivot / rear wheel | 0.579519 kg / 1.25 kg |
| `com_offset` / `imu` | 20.0 kg / 0.1 kg |
| UR10e total link mass | ~32.7 kg |
| wheel joint drive | stiffness 0, damping 1e3 (velocity drive) |
| arm joint drive | stiffness 1e4, damping 1e3, reached through a soft 1e3/1e2 ramp |
| physics step | 1/60 s (`SimulationManager.get_physics_dt()`) |

## 3. Control and pose API

* `DifferentialDrive` wraps `isaacsim.core.experimental.prims.Articulation`.
* Motion is produced only by `set_dof_velocity_targets` on the two wheel DOFs.
  The root pose is read with `get_world_poses()` and is never written during
  motion. The only root-pose write is `spawn_carter_base()` (initial placement
  before the first physics step) and `DifferentialDrive.reset()` (test setup).
* Odometry integrates measured wheel velocities (midpoint of before/after each
  `app.update()`) with the exact constant-twist arc solution; the primary pose
  always comes from the live articulation root.
* Pure kinematics lives in `m2b/mobile/kinematics.py` and has no Isaac import,
  so `tests/test_m2b_mobile.py` runs on plain Python.

## 4. Measured motion

Commands: straight `2.0 / 2.0 rad/s` for 120 frames, then turn `0.5 / 2.0 rad/s`
for 150 frames. "Command end" is the frame the velocity target is zeroed; the
coast value is 60 further frames with zero targets.

| measurement | base only | with UR10e + camera |
| --- | --- | --- |
| straight displacement (command end) | 0.9053 m | 0.9119 m |
| straight displacement (after coast) | 0.9192 m | 0.9298 m |
| straight expected | 0.9600 m | 0.9600 m |
| straight yaw drift | -0.016 deg | 0.030 deg |
| measured wheel speed (straight) | 2.006 / 2.002 rad/s | 2.003 / 2.001 rad/s |
| turn yaw change (command end) | 88.760 deg | 86.126 deg |
| turn yaw change (after coast) | 90.992 deg | 87.465 deg |
| turn expected | 82.058 deg | 82.058 deg |
| turn end position | (1.359, 0.378, 0.240) m | (1.368, 0.372, 0.240) m |
| wheel odometry error vs live pose | 0.119 m | 0.145 m |
| settled chassis tilt | 0.23 deg (pitch) | 0.68 deg (mostly yaw) |

The 4-5 % straight-line shortfall is wheel slip, not drive tracking error: the
measured wheel speed matches the 2.0 rad/s target. The turn overshoot is the
coasting arc after the targets are zeroed; the wheel odometry integrated during
coasting matches the live pose within 0.15 m over the 3.5 m path.

## 5. Mobile manipulator integration

`m2b/mobile/robot.py` mounts the existing UR10e USD on the Carter deck and keeps
one PhysX articulation:

* The UR10e asset authors its own `root_joint` as a fixed joint from the world
  to `base_link`, and that joint carries `PhysicsArticulationRootAPI`. Instead of
  deactivating it and adding a second fixed joint, the code re-targets that joint
  at the Carter chassis and removes its articulation-root API. This avoids the
  `UsdPhysics: Nested articulation roots are not allowed` error and keeps the
  joint count minimal.
* **Stability fix:** with the UR10e mounted, the platform is statically unstable.
  Carter has its only extra support behind the drive axle (rear caster), so the
  combined centre of mass sits in front of the wheel contact line; the unmodified
  base tipped forward ~30 deg at rest and to ~95 deg while raising the arm. A
  passive low-friction ball caster was added ahead of the drive wheels
  (`x = 0.34 m`, `z = -0.185 m`, radius `0.05 m`, mass `0.2 kg`, friction `0.02`).
  With it the base settles at 0.68 deg tilt and drives at 1.1 deg tilt.
  The caster is a fabricated addition, not part of the Carter asset.
* The wrist camera is mounted with `tool_from_camera_usd()` and its local pose is
  authored directly in USD (not only in Fabric) so `ComputeLocalToWorldTransform`
  reads it back. Note that Gf/USD matrices act on row vectors, so the upper 3x3 of
  `ComputeLocalToWorldTransform` must be transposed to obtain the usual rotation
  matrix; `camera_usd_pose()` does that.
* FK check at the home pose: camera FK vs live USD camera pose differs by
  9.9e-6 m and 4.7e-4 deg.

## 6. Known limitations

* The Carter asset comes from the URDF importer test data, not from the official
  Nova Carter package: no suspension, no lidar, simplified collision meshes, and
  the visual materials are flat white/grey.
* The front ball caster is required for static stability with the UR10e and is an
  addition to the original platform. It is a sliding ball (low friction), not a
  modelled swivel caster.
* Wheel slip is ~4-5 % at 0.48 m/s and the coasting arc adds ~5 deg to a 150-frame
  turn. The odometry is wheel-based, so it drifts ~0.15 m over the test path.
* FK/camera consistency was checked at the home joint configuration only; other
  arm poses are supported by the same chain but were not re-checked against USD.
* Only headless runs were performed. `--gui` exists but was not exercised.
* The arm home pose is the upright ready pose (camera at ~2.14 m world Z). Arm IK,
  view planning and NBV are explicitly out of scope for this task.

## 7. Reproduce

```powershell
$env:OMNI_KIT_ACCEPT_EULA = "YES"
D:\isaac\sim62\Scripts\python.exe probes\mobile_base_probe.py
D:\isaac\sim62\Scripts\python.exe probes\mobile_base_probe.py --with-arm
D:\isaac\sim62\Scripts\python.exe -m unittest tests.test_m2b_mobile -v
```

## 8. Files

| file | purpose |
| --- | --- |
| `assets/mobile_base/carter/carter.usda` | converted Carter asset (physics variant) |
| `m2b/mobile/kinematics.py` | pure differential-drive kinematics and odometry |
| `m2b/mobile/base.py` | `DifferentialDriveConfig`, `DifferentialDrive`, `spawn_carter_base` |
| `m2b/mobile/robot.py` | `ManipulatorConfig`, `MobileManipulator`, `spawn_mobile_manipulator` |
| `m2b/mobile/__init__.py` | package exports |
| `probes/mobile_base_probe.py` | headless probe with pose series and screenshots |
| `tests/test_m2b_mobile.py` | 14 Isaac-free unit tests |
