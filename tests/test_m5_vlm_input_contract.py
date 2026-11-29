"""M5 VLM input contract: environment flattening (P1-1) + image freshness (P1-2).

Every case hand-builds a snapshot and calls ``RealVLMPolicy._context_text`` /
``_images`` / ``_messages`` directly.  Nothing here touches the network, needs an
API key or starts Isaac: the attachment renderer is a local fake and the model
call is never reached.

The environment fixture copies the real keys of
``runs/m5_agent/experiments/sessions/scan_session/
run_agent_real4_20261124_172911/agent_real4_20261124_172911/snapshots/
snap_024_map0025.json`` (nested ``occupancy_summary`` / ``obstacles.count`` /
``bounds_*_m``; ``workspace_bounds_*`` is null in that run).
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import types
import unittest
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_harness.vlm_live import (  # noqa: E402
    LiveWorldToolRegistry,
    RealVLMConfig,
    RealVLMPolicy,
)

ENV_KEYS: tuple[str, ...] = (
    "occupied_voxels",
    "free_voxels",
    "unknown_voxels",
    "unknown_fraction",
    "obstacle_count",
    "workspace_bounds_lo_m",
    "workspace_bounds_hi_m",
)


def _policy(*, renderer: Any = None, enable_multimodal: bool = False) -> RealVLMPolicy:
    return RealVLMPolicy(
        RealVLMConfig(enable_tools=False, enable_multimodal=enable_multimodal),
        api_key="test-key-not-used",
        renderer=renderer,
        log=lambda *_args, **_kwargs: None,
    )


def _snapshot(
    *,
    environment: dict[str, Any] | None = None,
    candidates: list[dict[str, Any]] | None = None,
    map_version: int = 25,
    step: int = 24,
) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "metadata": {
            "snapshot_id": f"snap_{step:03d}_map{map_version:04d}",
            "episode_id": "ep_test",
            "run_id": "run_ep_test",
            "map_version": map_version,
            "env_version": map_version - 1,
            "state_version": map_version - 1,
            "evidence_version": map_version,
        },
        "task_state": {"remaining_budget": 16},
    }
    if environment is not None:
        snapshot["environment_map"] = environment
    if candidates is not None:
        snapshot["candidate_views"] = {
            "candidate_list": candidates,
            "total_candidates": len(candidates),
        }
    return snapshot


def _candidate_row(**overrides: Any) -> dict[str, Any]:
    """One snapshot candidate row: completion gain and discovery gain differ."""

    row: dict[str, Any] = {
        "candidate_id": "cand_complete",
        "source": "under_sampled_fill",
        "predicted_surface_gain": 95,
        "predicted_new_surface_voxels": 0,
        "predicted_free_unknown_gain": 12,
        "predicted_total_gain": 95.6,
        "motion_cost": 1.1,
        "feasible": True,
        "feasibility_reason": "ok",
        "target_patch_ids": ["p0001"],
        "target_frontier_ids": ["sf_0_0_1"],
        "target_region_ids": ["obj_a_l0_0_0_0"],
        "standoff_m": 0.45,
    }
    row.update(overrides)
    return row


def _real4_environment() -> dict[str, Any]:
    """Real ``environment_map`` keys/values from the real4 snap_024 segment."""

    return {
        "bounds_lo_m": [-2.0, -1.5, -0.4],
        "bounds_hi_m": [2.0, 1.5, 1.4],
        "dims": [200, 150, 90],
        "res_m": 0.02,
        "meta": {"layer": "global_environment", "version": 24, "status": "available"},
        "occupancy_summary": {
            "occupied_voxels": 45815,
            "free_voxels": 137548,
            "unknown_voxels": 2516637,
            "unknown_fraction": 0.9320877777777777,
        },
        "obstacles": {
            "count": 1898,
            "z_band_m": [0.05, 0.7],
            "bbox_lo_m": [-0.55, -0.17, 0.07],
            "bbox_hi_m": [0.23, 0.23, 0.61],
        },
        "workspace_bounds_lo_m": None,
        "workspace_bounds_hi_m": None,
    }


def _environment_block(snapshot: dict[str, Any], *, step: int = 24) -> tuple[dict[str, Any], str]:
    text = _policy()._context_text(snapshot, {"step": step, "remaining": 16})
    return json.loads(text)["environment"], text


class EnvironmentPromptTests(unittest.TestCase):
    def test_nested_schema_fills_all_seven_fields(self) -> None:
        env, _ = _environment_block(_snapshot(environment=_real4_environment()))
        self.assertEqual(env["occupied_voxels"], 45815)
        self.assertEqual(env["free_voxels"], 137548)
        self.assertEqual(env["unknown_voxels"], 2516637)
        self.assertAlmostEqual(env["unknown_fraction"], 0.9320877777777777, places=12)
        self.assertEqual(env["obstacle_count"], 1898)
        # workspace_bounds_* is null in the real run; the map extent is used as
        # a substitute and the block says so instead of pretending it is the
        # robot workspace.
        self.assertEqual(env["workspace_bounds_lo_m"], [-2.0, -1.5, -0.4])
        self.assertEqual(env["workspace_bounds_hi_m"], [2.0, 1.5, 1.4])
        self.assertEqual(env["bounds_source"], "environment_map_extent")
        for key in ENV_KEYS:
            self.assertIsNotNone(env[key], key)
        self.assertEqual(env["unavailable"], [])

    def test_flat_legacy_schema_top_level_wins(self) -> None:
        environment = _real4_environment()
        environment.update(
            {
                "occupied_voxels": 1,
                "free_voxels": 2,
                "unknown_voxels": 3,
                "unknown_fraction": 0.4,
                "obstacle_count": 5,
                "workspace_bounds_lo_m": [0.0, 0.0, 0.0],
                "workspace_bounds_hi_m": [1.0, 1.0, 1.0],
            }
        )
        env, _ = _environment_block(_snapshot(environment=environment))
        self.assertEqual(env["occupied_voxels"], 1)
        self.assertEqual(env["free_voxels"], 2)
        self.assertEqual(env["unknown_voxels"], 3)
        self.assertAlmostEqual(env["unknown_fraction"], 0.4, places=12)
        self.assertEqual(env["obstacle_count"], 5)
        self.assertEqual(env["workspace_bounds_lo_m"], [0.0, 0.0, 0.0])
        self.assertEqual(env["workspace_bounds_hi_m"], [1.0, 1.0, 1.0])
        self.assertEqual(env["bounds_source"], "explicit")
        self.assertEqual(env["unavailable"], [])

    def test_obstacles_list_length_is_the_count(self) -> None:
        environment = _real4_environment()
        environment["obstacles"] = [{"bbox_lo_m": [0, 0, 0]}, {"bbox_lo_m": [1, 1, 1]}]
        env, _ = _environment_block(_snapshot(environment=environment))
        self.assertEqual(env["obstacle_count"], 2)

    def test_missing_environment_is_null_and_named_unavailable(self) -> None:
        env, text = _environment_block(_snapshot(environment=None))
        for key in ENV_KEYS:
            self.assertIsNone(env[key], key)
            self.assertNotEqual(env[key], 0, key)
        self.assertEqual(env["unavailable"], list(ENV_KEYS))
        self.assertIn("unavailable", text)
        self.assertIn('"occupied_voxels": null', text)

    def test_partial_environment_only_names_the_missing_fields(self) -> None:
        environment = _real4_environment()
        del environment["obstacles"]
        environment["occupancy_summary"] = {
            "occupied_voxels": 10,
            "free_voxels": None,
            "unknown_voxels": 30,
            "unknown_fraction": 0.5,
        }
        env, _ = _environment_block(_snapshot(environment=environment))
        self.assertEqual(env["occupied_voxels"], 10)
        self.assertIsNone(env["free_voxels"])
        self.assertIsNone(env["obstacle_count"])
        self.assertEqual(env["unavailable"], ["free_voxels", "obstacle_count"])


# ------------------------------------------------- completion vs discovery
def _prompt_body(snapshot: dict[str, Any]) -> dict[str, Any]:
    return json.loads(_policy()._context_text(snapshot, {"step": 24, "remaining": 16}))


class CandidateGainPromptTests(unittest.TestCase):
    """Two objectives: already-seen surface completed vs. first-time surface."""

    def test_candidate_rows_carry_both_completion_and_discovery_gains(self) -> None:
        snapshot = _snapshot(
            candidates=[
                _candidate_row(),
                _candidate_row(
                    candidate_id="cand_discover",
                    predicted_surface_gain=4,
                    predicted_new_surface_voxels=60,
                    predicted_total_gain=4.0,
                ),
            ]
        )
        body = _prompt_body(snapshot)
        rows = {row["candidate_id"]: row for row in body["candidates"]}
        complete, discover = rows["cand_complete"], rows["cand_discover"]
        for row in (complete, discover):
            self.assertIn("predicted_surface_gain", row)
            self.assertIn("predicted_new_surface_voxels", row)
            self.assertIn("surface_voxels", row["expected_information_gain"])
            self.assertIn("new_surface_voxels", row["expected_information_gain"])
        # chair case: high completion, zero discovery
        self.assertEqual(complete["predicted_surface_gain"], 95)
        self.assertEqual(complete["predicted_new_surface_voxels"], 0)
        self.assertEqual(complete["expected_information_gain"]["surface_voxels"], 95)
        self.assertEqual(complete["expected_information_gain"]["new_surface_voxels"], 0)
        self.assertEqual(discover["predicted_new_surface_voxels"], 60)
        self.assertEqual(discover["expected_information_gain"]["new_surface_voxels"], 60)

        # the read-only tool rows expose the same two numbers
        registry = LiveWorldToolRegistry(world=object(), snapshot=snapshot)
        tool_rows = registry.call("get_candidate_views", {"limit": 10})["data"]["candidates"]
        self.assertEqual(len(tool_rows), 2)
        for row in tool_rows:
            self.assertIn("predicted_new_surface_voxels", row)
            self.assertIn("new_surface_voxels", row["expected_information_gain"])


class DiscoveryErrorTests(unittest.TestCase):
    """``last_step_gain`` scores discovery, not completion."""

    def _last(self, **overrides: Any) -> Any:
        decision: dict[str, Any] = {
            "step": 7,
            "candidate_id": "cand_0007",
            "gain_available": True,
            "actual_new_surface_voxels": 10,
            "predicted_new_surface_voxels": 12,
        }
        decision.update(overrides)
        snapshot = _snapshot()
        snapshot["agent_history"] = {"recent_decisions": [decision]}
        return _prompt_body(snapshot)["history"]["last_step_gain"]

    def test_error_is_predicted_new_minus_actual_new_and_labelled_discovery(self) -> None:
        last = self._last()
        self.assertEqual(last["discovery_error"], 2.0)
        self.assertNotIn("prediction_error", last)

    def test_error_is_unknown_without_the_new_surface_prediction(self) -> None:
        last = self._last(predicted_new_surface_voxels=None)
        self.assertEqual(last["discovery_error"], "UNKNOWN")


# ------------------------------------------------------------------ P1-2
def _write_png(path: pathlib.Path) -> pathlib.Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), (10, 20, 30)).save(path)
    return path


def _refs(
    tmp: pathlib.Path,
    *,
    map_version: int,
    kinds: tuple[str, ...] = ("rgb", "candidate_distribution"),
) -> list[Any]:
    refs = []
    for kind in kinds:
        path = _write_png(tmp / f"{kind}_map{map_version:04d}.png")
        refs.append(
            types.SimpleNamespace(
                kind=kind,
                path=str(path),
                map_version=map_version,
                evidence_version=map_version,
                width=8,
                height=6,
            )
        )
    return refs


class _FakeRenderer:
    """One queued result per ``render`` call; an Exception instance is raised."""

    def __init__(self, results: list[Any]) -> None:
        self.results = list(results)
        self.calls = 0

    def render(self, **_kwargs: Any) -> list[Any]:
        self.calls += 1
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return list(result)


def _image_count(messages: list[dict[str, Any]]) -> int:
    content = messages[-1].get("content") or []
    return sum(1 for part in content if isinstance(part, dict) and part.get("type") == "image_url")


class ImageFreshnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _fresh_policy(self, renderer: Any) -> RealVLMPolicy:
        policy = _policy(renderer=renderer, enable_multimodal=True)
        policy.audit_dir = self.tmp / "audit"
        policy.audit_dir.mkdir(parents=True, exist_ok=True)
        return policy

    def _turn(
        self,
        policy: RealVLMPolicy,
        snapshot: dict[str, Any],
        *,
        step: int,
    ) -> tuple[list[tuple[str, str, int, int]], list[dict[str, Any]]]:
        ctx = {"step": step, "remaining": 16, "world": object()}
        images = policy._images(snapshot, ctx, step)
        registry = LiveWorldToolRegistry(world=ctx["world"], snapshot=snapshot)
        messages = policy._messages(snapshot, ctx, registry, images=images)
        return images, messages

    def test_render_failure_does_not_resend_the_previous_frame(self) -> None:
        renderer = _FakeRenderer(
            [_refs(self.tmp, map_version=25), RuntimeError("renderer exploded")]
        )
        policy = self._fresh_policy(renderer)

        first_images, first_messages = self._turn(policy, _snapshot(map_version=25), step=24)
        self.assertEqual(len(first_images), 2)
        self.assertEqual(_image_count(first_messages), 2)
        self.assertFalse(policy._images_unavailable)

        second_images, second_messages = self._turn(policy, _snapshot(map_version=26, step=25), step=25)
        self.assertEqual(second_images, [])
        self.assertEqual(policy._image_payloads, [])
        self.assertTrue(policy._images_unavailable)
        self.assertEqual(_image_count(second_messages), 0)

    def test_each_turn_carries_only_its_own_images(self) -> None:
        renderer = _FakeRenderer(
            [
                _refs(self.tmp, map_version=25),
                _refs(self.tmp, map_version=26, kinds=("rgb",)),
            ]
        )
        policy = self._fresh_policy(renderer)

        first_images, first_messages = self._turn(policy, _snapshot(map_version=25), step=24)
        self.assertEqual(len(first_images), 2)
        self.assertEqual(_image_count(first_messages), 2)

        second_images, second_messages = self._turn(policy, _snapshot(map_version=26, step=25), step=25)
        self.assertEqual(len(second_images), 1)
        self.assertEqual(_image_count(second_messages), 1)
        self.assertEqual(len(policy._image_payloads), 1)
        payload = policy._image_payloads[0]
        self.assertEqual(payload["step"], 25)
        self.assertEqual(payload["map_version"], 26)
        self.assertEqual(payload["snapshot_id"], "snap_025_map0026")
        self.assertFalse(policy._images_unavailable)

    def test_render_for_another_map_version_is_not_sent(self) -> None:
        renderer = _FakeRenderer([_refs(self.tmp, map_version=25)])
        policy = self._fresh_policy(renderer)

        images, messages = self._turn(policy, _snapshot(map_version=26, step=25), step=25)
        self.assertEqual(images, [])
        self.assertEqual(policy._image_payloads, [])
        self.assertTrue(policy._images_unavailable)
        self.assertEqual(_image_count(messages), 0)

    def test_no_renderer_means_no_images_not_a_crash(self) -> None:
        policy = _policy(enable_multimodal=True)
        snapshot = _snapshot()
        ctx = {"step": 24, "remaining": 16, "world": object()}
        self.assertEqual(policy._images(snapshot, ctx, 24), [])
        self.assertEqual(policy._image_payloads, [])
        self.assertTrue(policy._images_unavailable)
        registry = LiveWorldToolRegistry(world=ctx["world"], snapshot=snapshot)
        messages = policy._messages(snapshot, ctx, registry, images=[])
        self.assertEqual(_image_count(messages), 0)


if __name__ == "__main__":
    unittest.main()

