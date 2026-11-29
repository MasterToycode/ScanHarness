"""Tests for ``agent_harness/world/attachments.py`` (M3-2.2 multimodal PNGs).

Covered:

* every one of the seven kinds renders from a synthetic world state: file on
  disk, > 5 KB, ``width``/``height`` matching the real PNG IHDR, relative path,
  filename stamped ``map<NNNN>_<tag>``, title carrying map/evidence versions.
* ``kinds`` as a subset, as a bare string, with duplicates, and with an unknown
  string (warned and ignored, never raised).
* graceful degradation: no sensor, no evidence, no candidate pool, no points,
  no environment points, no patches -- explicit ``unavailable`` / ``no_points``
  / ``no_candidates`` markers instead of fabricated data.
* ``snapshot_id`` empty falls back to ``step<NNN>``; explicit map/evidence
  versions override the world's.
* ``patch_scores`` fills missing PatchSummary scores from the evidence payload
  (mapping form and PatchEvidence-style object form).
* candidate pool accepted as list, ``{"candidates": ...}`` and object form, and
  a candidate without any position is skipped (not faked).
* PNG written by matplotlib is readable back by PIL; dpi >= 140 (clamped).
* source guard: no GT field, no Isaac/omni/Open3D import, Agg selected.
"""

from __future__ import annotations

import dataclasses
import os
import re
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from agent_harness.world import attachments, types as world_types

REPO_ROOT = Path(__file__).resolve().parents[1]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
FILENAME_RE = re.compile(
    r"^(?P<kind>[a-z_]+)_map(?P<version>\d{4})_(?P<tag>[A-Za-z0-9_.+-]+)\.png$"
)
MIN_FULL_PNG_BYTES = 5 * 1024
MIN_PLACEHOLDER_PNG_BYTES = 1024


# --------------------------------------------------------------------------- #
# synthetic fixtures
# --------------------------------------------------------------------------- #
def _identity() -> tuple[tuple[float, ...], ...]:
    return (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )


def _layer(layer: str, version: int) -> world_types.LayerMeta:
    return world_types.LayerMeta(layer=layer, version=version, source="unit-test")


def build_world(
    *,
    map_version: int = 7,
    evidence_version: int = 3,
    decision_step: int = 4,
) -> world_types.WorldState:
    target = world_types.TargetLayerSnapshot(
        meta=_layer(world_types.LAYER_TARGET, map_version),
        res_m=0.05,
        bounds_lo_m=(-0.9, -0.2, 0.3),
        bounds_hi_m=(0.9, 0.2, 0.7),
        dims=(36, 8, 8),
        surface_voxels=100,
        done_voxels=40,
        free_voxels=10,
        frontier_voxels=5,
        est_coverage=0.4,
        pointcloud_ref="runs/m3_2_batch2/demo_surface.npz",
        accumulated_points=1234,
        region_count=3,
        patches=(
            world_types.PatchSummary(
                "p_scored", (0.1, 0.0, 0.5), 10, "mixed", 0.75, 0.9
            ),
            world_types.PatchSummary(
                "p_missing", (-0.3, 0.05, 0.55), 8, "under_sampled", None, None
            ),
        ),
        patch_count=2,
    )
    environment = world_types.EnvironmentLayerSnapshot(
        meta=_layer(world_types.LAYER_ENVIRONMENT, map_version),
        res_m=0.05,
        bounds_lo_m=(-2.0, -2.0, 0.0),
        bounds_hi_m=(2.0, 2.0, 1.5),
        dims=(80, 80, 30),
        occupied_voxels=1234,
        free_voxels=999,
        unknown_voxels=55,
        unknown_fraction=0.02,
        obstacle_count=3,
        obstacle_z_lo_m=0.1,
        obstacle_z_hi_m=1.2,
        obstacle_bbox_lo_m=(-1.0, -1.0, 0.1),
        obstacle_bbox_hi_m=(-0.5, -0.4, 1.2),
        workspace_bounds_lo_m=(-1.8, -1.8, 0.0),
        workspace_bounds_hi_m=(1.8, 1.8, 1.4),
        robot_footprint_radius_m=0.3,
        target_clearance_m=0.55,
    )
    robot = world_types.RobotSensorState(
        meta=_layer(world_types.LAYER_ROBOT, map_version),
        base_position_m=(1.3, 0.0, 0.24),
        base_yaw_rad=3.14,
        base_pose_world=_identity(),
        base_velocity_mps=0.0,
        base_angular_velocity_radps=0.0,
        joint_positions_rad=(0.0,) * 6,
        joint_velocities_radps=None,
        joint_limit_margin_rad=0.2,
        ee_pose_world=_identity(),
        camera_pose_world_optical=_identity(),
        camera_intrinsics={"fx": 500.0, "fy": 500.0, "cx": 32.0, "cy": 24.0},
        camera_extrinsics_translation_m=(0.0, 0.0, 0.08),
        camera_timestamp_s=1.0,
        observation_valid=True,
        frame_age_steps=0,
        depth_valid_ratio=0.8,
    )
    return world_types.WorldState(
        schema_version=world_types.WORLD_SCHEMA_VERSION,
        episode_id="attach_ep",
        run_id="attach_run",
        decision_step=decision_step,
        map_version=map_version,
        env_version=map_version,
        state_version=map_version,
        evidence_version=evidence_version,
        updated_utc="2026-11-17T14:00:00Z",
        target=target,
        environment=environment,
        robot_sensor=robot,
    )


def build_sensor() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    rgb = (rng.random((48, 64, 3)) * 255.0).astype(np.uint8)
    depth = np.full((48, 64), np.nan, dtype=np.float64)
    depth[8:42, 8:56] = 0.5 + 0.1 * rng.random((34, 48))
    return {"rgb": rgb, "depth": depth}


def build_points() -> np.ndarray:
    rng = np.random.default_rng(2)
    points = rng.uniform(-0.9, 0.9, size=(4000, 3))
    points[:, 1] *= 0.2
    points[:, 2] += 0.5
    return points


def build_env_points() -> np.ndarray:
    rng = np.random.default_rng(3)
    return rng.uniform(-2.0, 2.0, size=(2500, 3))


def build_candidates() -> list[dict]:
    sources = (
        "reliability_review",
        "under_sampled_fill",
        "direction_gap",
        "frontier_expand",
    )
    candidates = []
    for index in range(6):
        candidates.append(
            {
                "candidate_id": f"cand-{index}",
                "candidate_source": sources[index % len(sources)],
                "target_point_world": [
                    0.1 * index - 0.3,
                    0.05 * (index % 3),
                    0.5,
                ],
                "feasible": (True, False, None)[index % 3],
            }
        )
    return candidates


def build_evidence() -> dict:
    return {
        "patches": [
            {
                "patch_id": "p_missing",
                "completeness": {"completeness_score": {"value": 0.42, "unit": "ratio"}},
                "reliability": {"reliability_score": {"value": 0.55, "unit": "ratio"}},
            }
        ]
    }


# --------------------------------------------------------------------------- #
# PNG helpers (no PIL needed for the assertions below)
# --------------------------------------------------------------------------- #
def png_chunks(path: Path):
    data = Path(path).read_bytes()
    if data[:8] != PNG_SIGNATURE:
        raise AssertionError(f"not a PNG file: {path}")
    offset = 8
    while offset + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[offset : offset + 8])
        yield kind.decode("ascii"), data[offset + 8 : offset + 8 + length]
        offset += 12 + length


def png_size(path: Path) -> tuple[int, int]:
    for kind, payload in png_chunks(path):
        if kind == "IHDR":
            return struct.unpack(">II", payload[:8])
    raise AssertionError(f"PNG has no IHDR: {path}")


def png_dpi(path: Path) -> float:
    for kind, payload in png_chunks(path):
        if kind == "pHYs" and len(payload) >= 9:
            ppm = struct.unpack(">I", payload[:4])[0]
            unit = payload[8]
            return 0.0 if unit != 1 else ppm * 0.0254
    return 0.0


class AttachmentRendererTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_root = Path(
            tempfile.mkdtemp(prefix="m3_2_2_attach_", dir=str(REPO_ROOT))
        )
        cls.world = build_world()
        cls.sensor = build_sensor()
        cls.evidence = build_evidence()
        cls.pool = {"candidates": build_candidates()}
        cls.decision = {"candidate_id": "cand-2"}
        cls.points_xyz = build_points()
        cls.env_points_xyz = build_env_points()

        # One full render shared by the read-only assertions (files are never
        # modified once written), so the expensive seven-kind pass runs once.
        cls.shared_dir = cls.tmp_root / "_shared_full"
        cls.shared_renderer = attachments.AttachmentRenderer(cls.shared_dir)
        cls.shared_refs = cls.shared_renderer.render(
            world=cls.world,
            sensor=cls.sensor,
            evidence=cls.evidence,
            pool=cls.pool,
            decision=cls.decision,
            snapshot_id="snap_abc",
            points_xyz=cls.points_xyz,
            env_points_xyz=cls.env_points_xyz,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    # -- helper -------------------------------------------------------------
    def render(self, kinds=attachments.DEFAULT_KINDS, subdir=None, **overrides):
        """Render into a per-test directory; returns ``(renderer, dir, refs)``."""

        kwargs = {
            "world": self.world,
            "sensor": self.sensor,
            "evidence": self.evidence,
            "pool": self.pool,
            "decision": self.decision,
            "snapshot_id": "snap_abc",
            "points_xyz": self.points_xyz,
            "env_points_xyz": self.env_points_xyz,
        }
        kwargs.update(overrides)
        out_dir = self.tmp_root / (subdir or self._testMethodName)
        renderer = attachments.AttachmentRenderer(out_dir)
        return renderer, out_dir, renderer.render(kinds=kinds, **kwargs)

    @staticmethod
    def path_of(out_dir: Path, ref) -> Path:
        return out_dir / Path(ref.path).name

    # -- 1. the happy path --------------------------------------------------
    def test_render_all_seven_kinds(self) -> None:
        renderer, out_dir, refs = (
            self.shared_renderer,
            self.shared_dir,
            self.shared_refs,
        )

        self.assertIsInstance(refs, tuple)
        self.assertEqual(len(attachments.DEFAULT_KINDS), 8)
        self.assertEqual([ref.kind for ref in refs], list(attachments.DEFAULT_KINDS))

        for ref in refs:
            path = self.path_of(out_dir, ref)
            self.assertTrue(path.is_file(), f"{ref.kind} did not produce a file")
            self.assertGreaterEqual(
                path.stat().st_size, MIN_FULL_PNG_BYTES, f"{ref.kind} PNG too small"
            )
            self.assertGreater(ref.width, 100)
            self.assertGreater(ref.height, 100)
            self.assertEqual((ref.width, ref.height), png_size(path))
            self.assertEqual(ref.map_version, 7)
            self.assertEqual(ref.evidence_version, 3)

            match = FILENAME_RE.match(path.name)
            self.assertIsNotNone(match, f"unexpected filename {path.name!r}")
            self.assertEqual(match.group("kind"), ref.kind)
            self.assertEqual(match.group("version"), "0007")
            self.assertEqual(match.group("tag"), "snap_abc")

            with Image.open(path) as image:
                self.assertEqual(image.size, (ref.width, ref.height))

        self.assertEqual(len(list(out_dir.glob("*.png"))), len(attachments.DEFAULT_KINDS))
        self.assertEqual(set(renderer.last_titles), set(attachments.DEFAULT_KINDS))
        for kind, title in renderer.last_titles.items():
            self.assertIn("map_v0007", title, kind)
            self.assertIn("evidence_v0003", title, kind)
            self.assertIn("snap_abc", title, kind)
        for kind in attachments.DEFAULT_KINDS:
            allowed: set[str] = set()
            if kind == "frontier_distribution":
                # the synthetic world carries no frontier bins; the renderer
                # must say so rather than invent markers
                allowed = {"no_frontier_bins"}
            self.assertEqual(set(renderer.last_notes[kind]) - allowed, set(), kind)

    # -- 2. kinds selection -------------------------------------------------
    def test_kinds_subset_writes_only_requested(self) -> None:
        renderer, out_dir, refs = self.render(kinds=("rgb", "depth"))

        self.assertEqual([ref.kind for ref in refs], ["rgb", "depth"])
        names = sorted(path.name for path in out_dir.glob("*.png"))
        self.assertEqual(
            names,
            ["depth_map0007_snap_abc.png", "rgb_map0007_snap_abc.png"],
        )
        self.assertEqual(set(renderer.last_notes), {"rgb", "depth"})

    def test_kinds_as_bare_string_is_one_kind(self) -> None:
        _renderer, out_dir, refs = self.render(
            kinds="depth", subdir=f"{self._testMethodName}_str"
        )
        self.assertEqual([ref.kind for ref in refs], ["depth"])
        self.assertEqual(
            [path.name for path in out_dir.glob("*.png")],
            ["depth_map0007_snap_abc.png"],
        )

    def test_unknown_kind_warns_and_is_ignored(self) -> None:
        with self.assertWarns(RuntimeWarning):
            renderer, out_dir, refs = self.render(kinds=("rgb", "thermal", "rgb"))

        self.assertEqual([ref.kind for ref in refs], ["rgb"])
        self.assertEqual(
            [path.name for path in out_dir.glob("*.png")],
            ["rgb_map0007_snap_abc.png"],
        )
        self.assertEqual(list(renderer.last_notes), ["rgb"])

    # -- 3. graceful degradation -------------------------------------------
    def test_missing_inputs_mark_placeholders(self) -> None:
        renderer, out_dir, refs = self.render(
            sensor=None,
            evidence=None,
            pool=None,
            decision=None,
            points_xyz=None,
            env_points_xyz=None,
        )

        self.assertEqual(len(refs), len(attachments.DEFAULT_KINDS))
        self.assertIn("rgb_unavailable", renderer.last_notes["rgb"])
        self.assertIn("depth_unavailable", renderer.last_notes["depth"])
        self.assertIn("no_points", renderer.last_notes["pointcloud_views"])
        self.assertIn(
            "env_points_unavailable", renderer.last_notes["environment_topdown"]
        )
        self.assertIn("no_candidates", renderer.last_notes["candidate_distribution"])
        for ref in refs:
            path = self.path_of(out_dir, ref)
            self.assertTrue(path.is_file(), ref.kind)
            self.assertGreaterEqual(path.stat().st_size, MIN_PLACEHOLDER_PNG_BYTES)
            self.assertGreater(ref.width, 100)
            self.assertGreater(ref.height, 100)

    def test_no_patches_marks_heatmaps_unavailable(self) -> None:
        world = dataclasses.replace(
            self.world,
            target=dataclasses.replace(
                self.world.target, patches=(), patch_count=0
            ),
        )
        renderer, _out_dir, refs = self.render(
            world=world,
            evidence=None,
            kinds=("completeness_heatmap", "reliability_heatmap"),
        )

        self.assertIn("unavailable", renderer.last_notes["completeness_heatmap"])
        self.assertIn("unavailable", renderer.last_notes["reliability_heatmap"])
        self.assertEqual(len(refs), 2)

    def test_world_none_still_writes_all_kinds(self) -> None:
        renderer, out_dir, refs = self.render(world=None, snapshot_id="")

        self.assertEqual(len(refs), len(attachments.DEFAULT_KINDS))
        for ref in refs:
            self.assertTrue(self.path_of(out_dir, ref).is_file(), ref.kind)
            self.assertEqual(ref.map_version, 0)
            self.assertIn("step000", Path(ref.path).name)
        self.assertIn("unavailable", renderer.last_notes["completeness_heatmap"])

    # -- 4. versions / tags -------------------------------------------------
    def test_empty_snapshot_id_falls_back_to_step(self) -> None:
        renderer, out_dir, refs = self.render(kinds=("rgb",), snapshot_id="")

        self.assertEqual(
            [path.name for path in out_dir.glob("*.png")],
            ["rgb_map0007_step004.png"],
        )
        self.assertIn("step004", renderer.last_titles["rgb"])

    def test_explicit_versions_override_world(self) -> None:
        renderer, out_dir, refs = self.render(
            map_version=9, evidence_version=2, kinds=("rgb",)
        )

        self.assertEqual({ref.map_version for ref in refs}, {9})
        self.assertEqual({ref.evidence_version for ref in refs}, {2})
        for ref in refs:
            self.assertEqual(
                Path(ref.path).name, f"{ref.kind}_map0009_snap_abc.png"
            )
        for title in renderer.last_titles.values():
            self.assertIn("map_v0009", title)
            self.assertIn("evidence_v0002", title)

    def test_title_helper_carries_versions(self) -> None:
        title = attachments.build_title("depth", 7, 3, "snap_abc")
        self.assertIn("depth", title)
        self.assertIn("map_v0007", title)
        self.assertIn("evidence_v0003", title)
        self.assertIn("snapshot=snap_abc", title)
        self.assertEqual(
            attachments.attachment_filename("depth", 7, "snap_abc"),
            "depth_map0007_snap_abc.png",
        )

    # -- 5. paths and encoding ---------------------------------------------
    def test_paths_are_relative_to_project_root(self) -> None:
        _renderer, out_dir, refs = self.shared_renderer, self.shared_dir, self.shared_refs

        for ref in refs:
            self.assertFalse(os.path.isabs(ref.path), ref.path)
            self.assertNotIn("\\", ref.path)
            self.assertNotIn(":", ref.path, "a drive letter leaked into the data")
            resolved = (attachments.PROJECT_ROOT / ref.path).resolve()
            self.assertTrue(resolved.is_file(), ref.path)
            self.assertEqual(resolved, self.path_of(out_dir, ref).resolve())

    def test_png_header_and_dpi(self) -> None:
        renderer, out_dir, refs = self.render(kinds=("rgb", "depth"))

        for ref in refs:
            path = self.path_of(out_dir, ref)
            self.assertEqual((ref.width, ref.height), png_size(path))
            dpi = png_dpi(path)
            self.assertGreaterEqual(dpi, 140.0, f"{ref.kind} dpi too low")
            self.assertLessEqual(dpi, 141.0, f"{ref.kind} dpi not 140")
            with Image.open(path) as image:
                self.assertEqual(image.format, "PNG")

        clamped = attachments.AttachmentRenderer(self.tmp_root / "dpi_clamp", dpi=72)
        self.assertGreaterEqual(clamped.dpi, 140)
        refs = clamped.render(world=self.world, kinds=("rgb",), snapshot_id="x")
        self.assertGreaterEqual(
            png_dpi(self.tmp_root / "dpi_clamp" / Path(refs[0].path).name), 140.0
        )

    # -- 6. evidence merging ------------------------------------------------
    def test_patch_scores_fill_from_evidence(self) -> None:
        rows = {
            row["patch_id"]: row
            for row in attachments.patch_scores(self.world, "completeness", self.evidence)
        }
        self.assertAlmostEqual(rows["p_scored"]["score"], 0.75)
        self.assertAlmostEqual(rows["p_missing"]["score"], 0.42)
        self.assertEqual(
            tuple(row["patch_id"] for row in attachments.patch_scores(self.world)),
            ("p_scored", "p_missing"),
        )

        without = attachments.patch_scores(self.world, "completeness", None)
        self.assertIsNone(without[1]["score"])

        reliability = attachments.patch_scores(self.world, "reliability", self.evidence)
        self.assertAlmostEqual(reliability[1]["score"], 0.55)

        object_form = SimpleNamespace(
            patches=(
                SimpleNamespace(
                    patch_id="p_missing",
                    completeness={
                        "completeness_score": SimpleNamespace(value=0.31)
                    },
                ),
            )
        )
        rows = {
            row["patch_id"]: row
            for row in attachments.patch_scores(self.world, "completeness", object_form)
        }
        self.assertAlmostEqual(rows["p_missing"]["score"], 0.31)

        with self.assertRaises(ValueError):
            attachments.patch_scores(self.world, "exploration", self.evidence)

    # -- 7. tolerant input shapes ------------------------------------------
    def test_sensor_accepts_attribute_object(self) -> None:
        sensor = SimpleNamespace(rgb=self.sensor["rgb"], depth=self.sensor["depth"])
        renderer, _out_dir, refs = self.render(sensor=sensor, kinds=("rgb", "depth"))

        self.assertEqual(len(refs), 2)
        self.assertEqual(renderer.last_notes["rgb"], ())
        self.assertEqual(renderer.last_notes["depth"], ())

    def test_candidate_pool_accepts_list_and_object(self) -> None:
        candidates = build_candidates()
        for label, pool in (
            ("list", list(candidates)),
            ("mapping", {"candidates": list(candidates)}),
            ("object", SimpleNamespace(candidates=list(candidates))),
        ):
            with self.subTest(pool=label):
                renderer, out_dir, refs = self.render(
                    pool=pool,
                    kinds=("candidate_distribution",),
                    subdir=f"{self._testMethodName}_{label}",
                )
                self.assertEqual(len(refs), 1)
                self.assertEqual(renderer.last_notes["candidate_distribution"], ())
                self.assertTrue(self.path_of(out_dir, refs[0]).is_file())

    def test_candidate_without_position_is_skipped(self) -> None:
        pool = {"candidates": [{"candidate_id": "ghost", "feasible": True}]}
        renderer, _out_dir, refs = self.render(
            pool=pool,
            decision=None,
            kinds=("candidate_distribution",),
        )

        self.assertEqual(len(refs), 1)
        self.assertIn(
            "skipped_no_position=1", renderer.last_notes["candidate_distribution"]
        )
        self.assertIn("no_candidates", renderer.last_notes["candidate_distribution"])

    # -- 8. source guards ---------------------------------------------------
    def test_module_has_no_gt_or_heavy_simulator_imports(self) -> None:
        source = Path(attachments.__file__).read_text(encoding="utf-8")

        self.assertNotIn("ground_truth", source)
        for banned in (
            "import isaacsim",
            "from isaacsim",
            "import omni",
            "from omni",
            "import open3d",
            "from open3d",
        ):
            self.assertNotIn(banned, source)
        self.assertIn('matplotlib.use("Agg")', source)

    def test_attachment_ref_contract(self) -> None:
        origin = attachments.attachment_ref_origin()
        self.assertIsInstance(origin, str)
        self.assertTrue(origin)

        fields = set(getattr(attachments.AttachmentRef, "__dataclass_fields__", {}))
        for name in (
            "kind",
            "path",
            "map_version",
            "evidence_version",
            "width",
            "height",
            "camera_pose_world_optical",
            "timestamp_utc",
        ):
            self.assertIn(name, fields)

        _renderer, _out_dir, refs = self.shared_renderer, self.shared_dir, self.shared_refs
        self.assertEqual(refs[0].timestamp_utc, "2026-11-17T14:00:00Z")
        self.assertIsNotNone(refs[0].camera_pose_world_optical)


if __name__ == "__main__":
    unittest.main()
