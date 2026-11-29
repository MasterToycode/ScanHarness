"""M2-B.1 unit tests: target/environment split, stand occlusion, view pool.

Pure NumPy.  Depth frames are produced by a tiny analytic renderer (pinhole
ray casting against axis-aligned boxes plus a ground plane) so the tests can
state geometric facts exactly:

* ``distance_to_image_plane`` depth == the ray parameter ``t`` for a ray
  ``eye + t * R @ (x, y, 1)``, i.e. the optical-axis depth;
* a pixel labelling the stand has the stand's depth, so the fuselage behind it
  has no target pixel at all.

Nothing here imports Isaac Sim, and no test reads the GT mesh.
"""

from __future__ import annotations

import ast
import inspect
import unittest
from pathlib import Path

import numpy as np

from m2b.mapping.target_env import (
    CLASS_ENV,
    CLASS_IGNORE,
    CLASS_TARGET,
    TargetEnvMap,
    class_ids_from_instances,
    split_depth,
)
from m2b.mapping.voxel_map import SURFACE, MapSpec, VoxelMap
from m2b.nbv.target_nbv import (
    TargetNBVConfig,
    env_occluders,
    obstacle_points,
    plan_next_view,
    score_target_views,
)
from m2b.nbv.view_pool import (
    FAMILIES,
    LowAngleConfig,
    classify_family,
    generate_view_pool,
    group_key,
)
from rgbd_recon.robot.camera_mount import camera_optical_from_look_at
from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform

WIDTH, HEIGHT, FX = 56, 40, 46.0
RES = 0.02
BOUNDS = ((-0.6, -1.2, 0.0), (0.6, 0.6, 0.6))
FUSELAGE_LO = (-0.30, -0.06, 0.10)
FUSELAGE_HI = (0.30, 0.06, 0.22)
STAND_LO = (-0.02, -0.90, 0.0)
STAND_HI = (0.02, -0.88, 0.45)
FRONT_EYE = (0.0, -1.0, 0.16)
FRONT_TARGET = (0.0, 0.0, 0.16)


# --------------------------------------------------------------------- render
def _intrinsics(width=WIDTH, height=HEIGHT, fx=FX) -> np.ndarray:
    K = np.zeros((3, 3), dtype=np.float64)
    K[0, 0] = K[1, 1] = float(fx)
    K[0, 2] = (width - 1) * 0.5
    K[1, 2] = (height - 1) * 0.5
    K[2, 2] = 1.0
    return K


def _rotation_world_from_optical(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float64)
    fwd = np.asarray(target, dtype=np.float64) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, dtype=np.float64))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    return np.column_stack([right, down, fwd])


def _ray_box_t(origin, direction, lo, hi) -> np.ndarray:
    """Slab test; returns the entry ray parameter (``inf`` on a miss)."""
    origin = np.asarray(origin, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_lo = (lo - origin) / direction
        t_hi = (hi - origin) / direction
    t_min = np.max(np.minimum(t_lo, t_hi), axis=-1)
    t_max = np.min(np.maximum(t_lo, t_hi), axis=-1)
    hit = (t_max >= t_min) & (t_max > 0.0)
    t = np.where(t_min > 0.0, t_min, t_max)
    return np.where(hit, t, np.inf)


def _render(eye, target, boxes, *, ground_z=0.0, width=WIDTH, height=HEIGHT, fx=FX):
    """Render ``(depth_m, labels)`` for boxes ``(lo, hi, class_id)`` + ground."""
    eye = np.asarray(eye, dtype=np.float64)
    K = _intrinsics(width, height, fx)
    R = _rotation_world_from_optical(eye, target)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dir_cam = np.stack(
        [(u - K[0, 2]) / fx, (v - K[1, 2]) / fx, np.ones_like(u)], axis=-1
    )
    dirs = dir_cam @ R.T

    best = np.full((height, width), np.inf, dtype=np.float64)
    labels = np.zeros((height, width), dtype=np.uint8)
    for lo, hi, cls in boxes:
        t = _ray_box_t(eye, dirs, lo, hi)
        win = t < best
        best = np.where(win, t, best)
        labels = np.where(win, np.uint8(cls), labels)

    if ground_z is not None:
        dz = dirs[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (float(ground_z) - eye[2]) / dz
        win = (dz < -1e-9) & (t > 0.0) & (t < best)
        best = np.where(win, t, best)
        labels = np.where(win, np.uint8(CLASS_ENV), labels)

    depth = np.where(np.isfinite(best) & (labels > 0), best, np.inf)
    return depth, labels


def _pose(eye, target) -> Transform:
    return camera_optical_from_look_at(eye, target)


def _spec(**kwargs) -> MapSpec:
    base = dict(res=RES, min_dirs=2, min_angle_deg=35.0, pad=0.2)
    base.update(kwargs)
    return MapSpec(**base)


def _front_map(extra_boxes=(), *, spec=None) -> tuple[TargetEnvMap, np.ndarray, np.ndarray]:
    boxes = [(FUSELAGE_LO, FUSELAGE_HI, CLASS_TARGET)]
    boxes.extend(extra_boxes)
    depth, labels = _render(FRONT_EYE, FRONT_TARGET, boxes)
    m = TargetEnvMap(spec or _spec(), bounds=BOUNDS)
    m.update(depth, labels, _pose(FRONT_EYE, FRONT_TARGET).matrix(), _intrinsics())
    return m, depth, labels


def _in_box(points, lo, hi, margin) -> np.ndarray:
    lo = np.asarray(lo, dtype=np.float64) - margin
    hi = np.asarray(hi, dtype=np.float64) + margin
    return np.all((points >= lo) & (points <= hi), axis=1)


# ----------------------------------------------------------------- bulk tests
class TestTargetEnvSplit(unittest.TestCase):
    def test_split_depth_masks(self):
        depth = np.array([[1.0, 2.0], [0.5, np.inf]])
        labels = np.array(
            [[CLASS_TARGET, CLASS_ENV], [CLASS_IGNORE, CLASS_TARGET]], dtype=np.uint8
        )
        out = split_depth(depth, labels)
        np.testing.assert_array_equal(out.target_depth, [[1.0, np.inf], [np.inf, np.inf]])
        np.testing.assert_array_equal(out.env_depth, [[np.inf, 2.0], [np.inf, np.inf]])
        self.assertEqual(out.counts()["n_target_px"], 2)
        self.assertEqual(out.counts()["n_env_px"], 1)
        self.assertEqual(out.counts()["n_ignore_px"], 1)
        self.assertEqual(out.counts()["n_unknown_label_px"], 0)

    def test_split_unknown_label_is_counted_not_used(self):
        depth = np.ones((2, 2))
        labels = np.array([[7, 7], [CLASS_TARGET, CLASS_ENV]], dtype=np.uint16)
        out = split_depth(depth, labels)
        self.assertEqual(out.counts()["n_unknown_label_px"], 2)
        self.assertEqual(out.counts()["n_target_px"], 1)
        self.assertEqual(np.count_nonzero(np.isfinite(out.target_depth)), 1)

    def test_split_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            split_depth(np.ones((2, 2)), np.zeros((3, 3), dtype=np.uint8))
        with self.assertRaises(TypeError):
            split_depth(np.ones((2, 2)), np.zeros((2, 2), dtype=np.float64))
        with self.assertRaises(ValueError):
            split_depth(np.ones(4), np.zeros(4, dtype=np.uint8))

    def test_class_ids_from_instances(self):
        ids = np.array([[1, 2], [3, 9]], dtype=np.int32)
        out = class_ids_from_instances(ids, target_ids=(1,), env_ids=(2, 3))
        np.testing.assert_array_equal(
            out, [[CLASS_TARGET, CLASS_ENV], [CLASS_ENV, CLASS_IGNORE]]
        )
        with self.assertRaises(ValueError):  # id in both sets
            class_ids_from_instances(ids, target_ids=(1, 2), env_ids=(2,))
        with self.assertRaises(ValueError):  # no target id
            class_ids_from_instances(ids, target_ids=(), env_ids=(2,))
        with self.assertRaises(TypeError):
            class_ids_from_instances(ids.astype(np.float64), target_ids=(1,))

    def test_update_keeps_target_and_environment_apart(self):
        m, depth, labels = _front_map()
        pts_t = m.target.surface_points()
        pts_e = m.env.surface_points()
        self.assertGreater(m.target.n_surface, 50)
        self.assertGreater(m.env.n_surface, 50)
        # Target map: fuselage only, never the floor.
        self.assertTrue(_in_box(pts_t, FUSELAGE_LO, FUSELAGE_HI, 2.5 * RES).all())
        self.assertGreater(float(pts_t[:, 2].min()), 0.06)
        # Environment map: the floor is observed there and only there.
        self.assertLess(float(pts_e[:, 2].min()), 0.05)
        self.assertGreater(float(pts_e[:, 2].max()), 0.0)
        self.assertEqual(m.n_frames, 1)
        # Coverage is target-only and matches the target sub-map.
        self.assertAlmostEqual(m.estimated_coverage(), m.target.estimated_coverage())
        self.assertGreater(m.frontier_cells().shape[0], 0)

    def test_update_counts_pixels(self):
        m = TargetEnvMap(_spec(), bounds=BOUNDS)
        depth, labels = _render(FRONT_EYE, FRONT_TARGET, [(FUSELAGE_LO, FUSELAGE_HI, CLASS_TARGET)])
        info = m.update(depth, labels, _pose(FRONT_EYE, FRONT_TARGET).matrix(), _intrinsics())
        total = info["n_target_px"] + info["n_env_px"] + info["n_ignore_px"]
        self.assertEqual(total + info["n_unknown_label_px"], WIDTH * HEIGHT)
        self.assertEqual(info["target"]["frame"], 1)
        self.assertEqual(info["environment"]["frame"], 1)

    def test_occupancy_is_union(self):
        m, _, _ = _front_map()
        occ = m.occupancy_map()
        expected = np.count_nonzero(
            (m.target.state == SURFACE) | (m.env.state == SURFACE)
        )
        self.assertEqual(occ.n_surface, expected)
        self.assertEqual(int(np.count_nonzero(occ.state == SURFACE)), expected)

    def test_grid_mismatch_rejected(self):
        a = TargetEnvMap(_spec(), bounds=BOUNDS)
        b = TargetEnvMap(_spec(), bounds=((-2.0, -2.0, 0.0), (2.0, 2.0, 1.0)))
        with self.assertRaises(ValueError):
            with env_occluders(a.target, b.env):
                pass

    def test_summary_declares_gt_absent(self):
        m, _, _ = _front_map()
        summary = m.summary()
        self.assertFalse(summary["gt_in_policy"])
        self.assertIn("target", summary)
        self.assertIn("environment", summary)

    def test_obstacle_band_and_clearance(self):
        m, _, _ = _front_map()
        band = obstacle_points(m.target, m.env, z_lo_m=0.05, z_hi_m=0.70)
        self.assertGreater(band.shape[0], 0)
        self.assertGreaterEqual(float(band[:, 2].min()), 0.05)
        self.assertTrue(_in_box(band, FUSELAGE_LO, FUSELAGE_HI, 2.5 * RES).all())
        near_body = m.chassis_clearance((0.5, 0.0))
        far_away = m.chassis_clearance((5.0, 5.0))
        self.assertTrue(np.isfinite(near_body) and near_body > 0.0)
        self.assertGreater(far_away, near_body)
        grid = m.astar_grid()
        path = grid.plan((0.8, -0.5), (0.8, 0.5))
        self.assertTrue(path.ok)
        self.assertGreater(path.length_m, 0.5)
        with self.assertRaises(ValueError):
            m.obstacle_points(z_lo_m=0.5, z_hi_m=0.1)


class TestStandOcclusion(unittest.TestCase):
    def test_stand_pixels_never_become_target(self):
        m, _, labels = _front_map(extra_boxes=[(STAND_LO, STAND_HI, CLASS_ENV)])
        self.assertGreater(int(np.count_nonzero(labels == CLASS_ENV)), 100)
        pts = m.target.surface_points()
        self.assertGreater(pts.shape[0], 0)
        # Geometric check: every target voxel is at least partly visible from
        # the camera that produced the frame.  Voxel centres are quantized to
        # the grid, so a boundary voxel's centre can fall a fraction of a cell
        # inside the stand's shadow while the voxel itself is genuinely
        # visible; test the whole cell box (27 sample points).
        eye = np.asarray(FRONT_EYE, dtype=np.float64)
        offsets = np.stack(
            np.meshgrid(*([np.array([-1.0, 0.0, 1.0]) * 0.5 * RES] * 3)), axis=-1
        ).reshape(-1, 3)
        samples = pts[:, None, :] + offsets[None, :, :]
        t_stand = _ray_box_t(eye, samples - eye, STAND_LO, STAND_HI)  # t=1 at sample
        visible = ~np.isfinite(t_stand) | (t_stand > 1.0 + 1e-9)
        self.assertTrue(np.all(visible.any(axis=1)))
        # The strip behind the stand (|x| < 0.08) is empty; the unblocked
        # control scene does record it.
        self.assertEqual(int(np.count_nonzero(np.abs(pts[:, 0]) < 0.08)), 0)
        control, _, _ = _front_map()
        pts_c = control.target.surface_points()
        self.assertGreater(
            int(np.count_nonzero((np.abs(pts_c[:, 0]) < 0.08) & (pts_c[:, 1] < 0.0))),
            0,
        )

    def test_environment_surface_blocks_information_gain(self):
        # min_angle 20 deg so a view 32 deg off the recording view would add a
        # second direction bin and therefore complete the cells.
        m, _, _ = _front_map(spec=_spec(min_angle_deg=20.0))
        eye = (0.6, -1.0, 0.16)
        pose = _pose(eye, (0.0, 0.0, 0.16)).matrix()[None, ...]
        gain_open = score_target_views(m.target, None, pose, 30.2, WIDTH, HEIGHT)
        self.assertGreater(float(gain_open[0]), 0.0)

        # A thick environment plate between camera and fuselage blocks all rays.
        plate = [((-0.6, -0.90, 0.0), (0.6, -0.70, 0.6), CLASS_ENV)]
        depth_p, labels_p = _render(eye, (0.0, 0.0, 0.16), plate)
        env = VoxelMap(m.target.spec, bounds=BOUNDS)
        env.update(
            np.where(labels_p == CLASS_ENV, depth_p, np.inf),
            _pose(eye, (0.0, 0.0, 0.16)).matrix(),
            _intrinsics(),
        )
        self.assertGreater(env.n_surface, 20)
        state0 = m.target.state.copy()
        done0 = m.target.done.copy()
        gain_blocked = score_target_views(m.target, env, pose, 30.2, WIDTH, HEIGHT)
        self.assertEqual(float(gain_blocked[0]), 0.0)
        np.testing.assert_array_equal(m.target.state, state0)
        np.testing.assert_array_equal(m.target.done, done0)

    def test_env_occluders_restore_on_exception(self):
        m, _, _ = _front_map()
        plate = [((-0.6, -0.90, 0.0), (0.6, -0.70, 0.6), CLASS_ENV)]
        depth_p, labels_p = _render(FRONT_EYE, FRONT_TARGET, plate)
        env = VoxelMap(m.target.spec, bounds=BOUNDS)
        env.update(
            np.where(labels_p == CLASS_ENV, depth_p, np.inf),
            _pose(FRONT_EYE, FRONT_TARGET).matrix(),
            _intrinsics(),
        )
        state0 = m.target.state.copy()
        with self.assertRaises(RuntimeError):
            with env_occluders(m.target, env) as occ:
                self.assertGreater(int(np.count_nonzero(occ.state == SURFACE)), 0)
                raise RuntimeError("boom")
        np.testing.assert_array_equal(m.target.state, state0)


class TestViewPool(unittest.TestCase):
    def _pool(self, m, **kwargs):
        cfg_kwargs = dict(
            azimuths=16,
            base_radii_m=(1.0, 1.25),
            eye_height_deltas_m=(-0.10, -0.04, 0.02, 0.12, 0.26),
            eye_z_min_m=0.03,
            eye_z_max_m=0.95,
            max_candidates=200,
        )
        cfg_kwargs.update(kwargs)
        return generate_view_pool(m.target, config=LowAngleConfig(**cfg_kwargs))

    def test_families_include_low_and_under(self):
        m, _, _ = _front_map()
        pool = self._pool(m)
        self.assertGreater(len(pool), 10)
        families = {c.metadata["family"] for c in pool}
        self.assertTrue({FAMILIES[0], FAMILIES[1], FAMILIES[2], FAMILIES[3]} <= families)
        self.assertTrue(all(c.kind == c.metadata["family"] for c in pool))

    def test_cameras_go_below_target_height(self):
        m, _, _ = _front_map()
        pool = self._pool(m)
        below = [
            c
            for c in pool
            if float(c.camera_pose.translation[2]) < float(c.target_world[2]) - 1e-6
        ]
        self.assertGreater(len(below), 0)
        self.assertTrue(all(c.metadata["elevation_deg"] < 0.0 for c in below))
        self.assertLess(min(c.metadata["eye_height_delta_m"] for c in pool), 0.0)

    def test_both_flanks_and_multiple_heights(self):
        m, _, _ = _front_map()
        pool = self._pool(m)
        side = [c for c in pool if c.metadata["family"] == FAMILIES[0]]
        self.assertGreater(len(side), 0)
        offsets = np.array([c.base_xy[1] for c in side])
        self.assertTrue((offsets > 0.05).any(), "no candidate on the +y flank")
        self.assertTrue((offsets < -0.05).any(), "no candidate on the -y flank")
        heights = {
            round(float(c.camera_pose.translation[2]), 3)
            for c in pool
            if c.metadata["target_index"] == 0
        }
        self.assertGreaterEqual(len(heights), 3)
        ids = [c.candidate_id for c in pool]
        self.assertEqual(len(ids), len(set(ids)))

    def test_pool_cap_spans_families(self):
        m, _, _ = _front_map()
        pool = self._pool(m, max_candidates=5)
        self.assertEqual(len(pool), 5)
        self.assertGreaterEqual(len({c.metadata["family"] for c in pool}), 2)

    def test_visited_and_failed_filters(self):
        m, _, _ = _front_map()
        pool = self._pool(m)
        first = pool[0]
        again = generate_view_pool(
            m.target, config=LowAngleConfig(max_candidates=200, azimuths=16, eye_z_min_m=0.03),
            visited_keys={first.candidate_id},
        )
        self.assertNotIn(first.candidate_id, {c.candidate_id for c in again})
        key = group_key(first)
        pruned = generate_view_pool(
            m.target, config=LowAngleConfig(max_candidates=200, azimuths=16, eye_z_min_m=0.03),
            failed_keys={key},
        )
        self.assertNotIn(key, {group_key(c) for c in pruned})
        self.assertGreater(len(pruned), 0)

    def test_pool_is_regenerated_from_current_map(self):
        m, _, _ = _front_map()
        cfg = LowAngleConfig(max_candidates=200, azimuths=16, eye_z_min_m=0.03)
        pool_a = generate_view_pool(m.target, config=cfg)
        ids_a = {c.candidate_id for c in pool_a}
        targets_a = np.stack([c.target_world for c in pool_a])
        poses_a = np.stack([c.camera_pose.translation for c in pool_a])
        self.assertEqual(ids_a, {c.candidate_id for c in generate_view_pool(m.target, config=cfg)})

        side_eye = (0.95, 0.0, 0.18)
        depth, labels = _render(side_eye, (0.0, 0.0, 0.18), [(FUSELAGE_LO, FUSELAGE_HI, CLASS_TARGET)])
        m.update(depth, labels, _pose(side_eye, (0.0, 0.0, 0.18)).matrix(), _intrinsics())
        pool_b = generate_view_pool(m.target, config=cfg)
        targets_b = np.stack([c.target_world for c in pool_b])
        poses_b = np.stack([c.camera_pose.translation for c in pool_b])
        # The map changed, so the cluster targets that drive every candidate
        # pose changed: the pool is not a fixed booklet.
        self.assertGreater(float(np.abs(targets_a - targets_b).max()), 0.01)
        self.assertGreater(float(np.abs(poses_a - poses_b).max()), 0.01)
        self.assertNotEqual(
            {tuple(np.round(p, 3)) for p in poses_a},
            {tuple(np.round(p, 3)) for p in poses_b},
        )

    def test_small_map_falls_back_to_bootstrap_pool(self):
        single = VoxelMap(
            MapSpec(res=0.1, min_dirs=2, pad=0.2),
            bounds=[(-1.5, -1.5, 0.0), (1.5, 1.5, 2.2)],
        )
        K = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 1.0]])
        T = Transform(np.eye(3), np.zeros(3), CAMERA_OPTICAL_FRAME, WORLD_FRAME)
        single.update(np.array([[2.0]]), T.matrix(), K)
        self.assertEqual(single.n_surface, 1)
        pool = generate_view_pool(single, config=LowAngleConfig())
        self.assertGreater(len(pool), 0)
        self.assertTrue(all(c.candidate_id.startswith("t") for c in pool))
        self.assertTrue(all("m2b1" not in c.candidate_id for c in pool))
        self.assertTrue(all(c.kind == "bootstrap" for c in pool))

    def test_classify_family_thresholds(self):
        self.assertEqual(classify_family(0.0, -0.10), "under_low")
        self.assertEqual(classify_family(np.pi / 2, -0.10), "side_low")
        self.assertEqual(classify_family(np.pi / 2, 0.26), "high")
        self.assertEqual(classify_family(0.3, 0.02), "level")
        self.assertEqual(classify_family(0.3, -0.12), "under_low")


class TestGtNeverEntersPolicy(unittest.TestCase):
    MODULES = (
        "m2b/mapping/target_env.py",
        "m2b/nbv/view_pool.py",
        "m2b/nbv/target_nbv.py",
    )
    BANNED_IMPORTS = {"isaacsim", "omni", "open3d", "sapien", "trimesh", "mujoco"}

    def test_signatures_have_no_gt_channel(self):
        banned = {"gt", "truth", "gt_points", "ground_truth", "mesh", "gt_mesh"}
        checked = [
            TargetEnvMap.update,
            TargetEnvMap.split,
            generate_view_pool,
            score_target_views,
            plan_next_view,
        ]
        for func in checked:
            names = set(inspect.signature(func).parameters)
            self.assertEqual(names & banned, set(), f"{func.__name__} accepts {names & banned}")
        self.assertEqual(
            list(inspect.signature(TargetEnvMap.update).parameters),
            ["self", "depth_m", "labels", "T_world_from_camera_optical", "K"],
        )

    def test_no_gt_asset_and_no_heavy_imports(self):
        root = Path(__file__).resolve().parents[1]
        for rel in self.MODULES:
            source = (root / rel).read_text(encoding="utf-8")
            self.assertNotIn("aircraft_fuselage_s3_gt", source)
            self.assertNotIn(".obj", source)
            tree = ast.parse(source)
            roots = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    roots.add(node.module.split(".")[0])
            self.assertEqual(roots & self.BANNED_IMPORTS, set(), f"{rel} imports Isaac/heavy libs")

    def test_labels_cannot_invent_geometry(self):
        m = TargetEnvMap(_spec(), bounds=BOUNDS)
        depth = np.full((HEIGHT, WIDTH), np.inf)
        labels = np.full((HEIGHT, WIDTH), CLASS_TARGET, dtype=np.uint8)
        info = m.update(depth, labels, _pose(FRONT_EYE, FRONT_TARGET).matrix(), _intrinsics())
        self.assertEqual(m.target.n_surface, 0)
        self.assertEqual(m.env.n_surface, 0)
        self.assertEqual(info["n_target_px"], WIDTH * HEIGHT)


class TestPlanNextView(unittest.TestCase):
    def test_end_to_end_with_real_ur10e_chain(self):
        """Pool -> gain -> A* -> IK/collision -> selection, on the real chain."""
        from m2b.mobile.robot import ARM_MOUNT_TRANSLATION_M
        from m2b.nbv.feasibility import FeasibilityConfig
        from rgbd_recon.robot.urdf_chain import load_ur10e_chain

        m, _, _ = _front_map()
        chain = load_ur10e_chain()
        current_q = np.array([0.0, -1.2, 1.4, -1.2, -1.57, 0.0])
        base = Transform(
            np.eye(3), np.array([0.0, -1.1, 0.30]), "mobile_base", WORLD_FRAME
        )
        # Same mount as m2b.mobile.robot: arm base_link -> chassis mobile_base.
        base_from_arm = Transform(
            np.eye(3),
            np.asarray(ARM_MOUNT_TRANSLATION_M, dtype=np.float64),
            "base_link",
            "mobile_base",
        )
        state0 = m.target.state.copy()
        done0 = m.target.done.copy()
        best, scored = plan_next_view(
            target_map=m.target,
            env_map=m.env,
            chain=chain,
            current_q=current_q,
            current_base=base,
            nbv_config=TargetNBVConfig(max_gain_candidates=6, min_gain=0.0),
            feasibility_config=FeasibilityConfig(body_check=True, max_arm_joint_delta_rad=5.5, min_camera_clearance_m=0.0),
            fov_deg=30.2,
            width=320,
            height=240,
            grid=m.astar_grid(),
            base_from_arm=base_from_arm,
        )
        # The pipeline ran end to end: candidates cleared the gain gate, were
        # routed, and received a concrete feasibility verdict.
        self.assertGreater(len(scored), 0)
        allowed = {"ok", "path_unreachable", "ik_failed", "arm_motion_too_large", "arm_collision", "camera_too_close"}
        self.assertTrue({s.feasibility.reason for s in scored} <= allowed)
        if best is not None:
            self.assertTrue(best.feasibility.ok)
            self.assertGreaterEqual(best.gain, 0.0)
            self.assertGreaterEqual(best.score, 0.0)
            self.assertIn(best.candidate.metadata["family"], FAMILIES)
            self.assertGreaterEqual(float(best.feasibility.clearance_m), 0.0)
        np.testing.assert_array_equal(m.target.state, state0)
        np.testing.assert_array_equal(m.target.done, done0)

    def test_zero_gain_returns_none_without_touching_maps(self):
        # min_dirs=1 => the single frame completes every voxel, no frontier.
        m, _, _ = _front_map(spec=_spec(min_dirs=1))
        self.assertEqual(m.frontier_cells().shape[0], 0)
        state0 = m.target.state.copy()
        base = Transform(np.eye(3), np.array([0.6, -0.6, 0.30]), "mobile_base", WORLD_FRAME)
        best, scored = plan_next_view(
            target_map=m.target,
            env_map=m.env,
            chain=object(),
            current_q=np.zeros(6),
            current_base=base,
            nbv_config=TargetNBVConfig(min_gain=1.0),
        )
        self.assertIsNone(best)
        self.assertEqual(scored, [])
        np.testing.assert_array_equal(m.target.state, state0)

    def test_config_defaults_match_greedy_semantics(self):
        cfg = TargetNBVConfig()
        self.assertEqual(cfg.min_gain, 1.0)
        self.assertTrue(cfg.use_env_occluders)
        self.assertLess(cfg.obstacle_z_lo_m, cfg.obstacle_z_hi_m)


if __name__ == "__main__":
    unittest.main()
