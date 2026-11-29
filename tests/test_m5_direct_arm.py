"""The D arm (direct visuomotor prompting) must obey the same platform contract.

These tests pin the properties that make the comparison fair and the numbers
honest:

* the policy emits the *same* motion primitive the H arm uses (a look-at point
  plus a standoff), never an absolute camera pose of its own invention;
* a model that answers with prose, or with a look-at it cannot parse, is a
  recorded failure — not a silent fallback to some default view;
* every stop is attributed to exactly one cause (model, wall clock, API,
  unusable output) so "did it decide to finish" stays separable from "it ran
  out of budget";
* counters reflect real HTTP attempts, because the cost axis of the paper is
  API calls and tokens, not steps.
"""

from __future__ import annotations

import io
import json
import unittest

import numpy as np

from agent_harness.direct_vlm import DirectVLMConfig, DirectVLMPolicy, config_sha256
from m2b.platform.action import ActionType
from m2b.platform.observation import CameraPoseTriplet, ObservationBundle, RobotState, SensorFrame
from rgbd_recon.transforms import Transform
from rgbd_recon.types import CameraIntrinsics


def _pose(x: float = 1.0, y: float = 0.0, z: float = 0.6) -> Transform:
    return Transform.from_translation(np.array([x, y, z], dtype=float),
                                      from_frame="camera_optical", to_frame="world")


def _observation(*, target_pixels: int = 400, height: int = 240, width: int = 320) -> ObservationBundle:
    intrinsics = CameraIntrinsics(width=width, height=height, fx=200.0, fy=200.0,
                                  cx=width / 2.0, cy=height / 2.0)
    depth = np.full((height, width), 1.5, dtype=np.float32)
    mask = np.zeros((height, width), dtype=bool)
    mask[:20, :20] = True
    if target_pixels <= 0:
        mask[:] = False
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    pose = _pose()
    sensor = SensorFrame(
        simulation_frame_id=7,
        timestamp=1.0,
        rgb=rgb,
        depth=depth,
        intrinsics=intrinsics,
        poses=CameraPoseTriplet(planned=pose, actual=pose, mapping=pose),
        target_mask=mask,
        target_mask_source="oracle_semantic",
        depth_valid_pixels=int(depth.size),
        target_valid_pixels=int(np.count_nonzero(mask)),
        observation_valid=True,
    )
    return ObservationBundle(
        episode_id="ep_test",
        sensor=sensor,
        robot=RobotState(base_pose=pose, camera_pose=pose, joint_positions_rad=np.zeros(6)),
        camera_pose=pose,
        accumulated_target_cloud=None,
    )


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _text_of(content) -> str:
    """Flatten a chat message body (text parts + image parts) for assertions."""

    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in content or ():
        if isinstance(part, dict):
            if part.get("type") == "text":
                parts.append(str(part.get("text") or ""))
            else:
                parts.append(str(part.get("type")))
        else:
            parts.append(str(part))
    return "\n".join(parts)


def _chat(content: str, *, prompt_tokens: int = 100, completion_tokens: int = 20):
    payload = {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }
    return _FakeResponse(json.dumps(payload).encode("utf-8"))


class DirectPolicyMoveTest(unittest.TestCase):
    def test_move_request_becomes_the_shared_look_at_primitive(self) -> None:
        calls: list[dict] = []

        def fake_urlopen(request, timeout=None):
            calls.append(json.loads(request.data.decode("utf-8")))
            return _chat('{"action":"move","look_at_world":[0.1,0.2,0.3],"standoff_m":0.5,'
                         '"reason":"top of the fuselage"}')

        policy = DirectVLMPolicy(DirectVLMConfig(), api_key="k", urlopen=fake_urlopen)
        decision = policy.act(_observation())
        self.assertEqual(decision.action.action_type, ActionType.MOVE_TO_VIEW)
        np.testing.assert_allclose(decision.action.look_at_world, [0.1, 0.2, 0.3])
        self.assertAlmostEqual(decision.action.standoff_m, 0.5)
        self.assertEqual(policy.calls, 1)
        self.assertEqual(policy.prompt_tokens, 100)
        self.assertEqual(policy.completion_tokens, 20)
        self.assertEqual(len(calls), 1)

    def test_standoff_is_clamped_into_the_motion_layer_window(self) -> None:
        def fake_urlopen(request, timeout=None):
            return _chat('{"action":"move","look_at_world":[0,0,0],"standoff_m":5.0,"reason":"far"}')

        config = DirectVLMConfig(min_standoff_m=0.35, max_standoff_m=0.90)
        policy = DirectVLMPolicy(config, api_key="k", urlopen=fake_urlopen)
        decision = policy.act(_observation())
        self.assertLessEqual(decision.action.standoff_m, 0.90)

    def test_history_records_what_the_model_asked_for(self) -> None:
        def fake_urlopen(request, timeout=None):
            return _chat('{"action":"move","look_at_world":[0.4,0.0,0.5],"standoff_m":0.6,"reason":"r"}')

        policy = DirectVLMPolicy(DirectVLMConfig(), api_key="k", urlopen=fake_urlopen)
        policy.act(_observation())
        self.assertEqual(len(policy.records), 1)
        self.assertAlmostEqual(policy.records[0]["look_at_world"][0], 0.4)

    def test_second_turn_shows_the_model_its_own_history(self) -> None:
        seen: list[str] = []

        def fake_urlopen(request, timeout=None):
            body = json.loads(request.data.decode("utf-8"))
            seen.append(body["messages"][-1]["content"])
            return _chat('{"action":"move","look_at_world":[0.1,0.0,0.5],"standoff_m":0.5,"reason":"r"}')

        policy = DirectVLMPolicy(DirectVLMConfig(history_len=3), api_key="k", urlopen=fake_urlopen)
        policy.act(_observation())
        policy.act(_observation())
        self.assertNotIn("Viewpoints already used (look_at", _text_of(seen[0]))
        self.assertIn("Viewpoints already used (look_at", _text_of(seen[1]))
        self.assertIn("[0.100, 0.000, 0.500]", _text_of(seen[1]))


class DirectPolicyStopTest(unittest.TestCase):
    def test_model_stop_is_attributed_to_the_model(self) -> None:
        def fake_urlopen(request, timeout=None):
            return _chat('```json\n{"action":"stop","reason":"every side seen"}\n```')

        policy = DirectVLMPolicy(DirectVLMConfig(), api_key="k", urlopen=fake_urlopen)
        decision = policy.act(_observation())
        self.assertEqual(decision.action.action_type, ActionType.STOP)
        self.assertIn("model_stop", str(decision.reason))

    def test_wall_clock_stop_happens_before_any_http_call(self) -> None:
        calls: list[int] = []

        def fake_urlopen(request, timeout=None):
            calls.append(1)
            return _chat('{"action":"move","look_at_world":[0,0,0],"standoff_m":0.5,"reason":"r"}')

        policy = DirectVLMPolicy(DirectVLMConfig(wall_clock_budget_s=0.0), api_key="k",
                                 urlopen=fake_urlopen)
        decision = policy.act(_observation())
        self.assertEqual(decision.action.action_type, ActionType.STOP)
        self.assertIn("wall_clock_budget", str(decision.reason))
        self.assertEqual(calls, [])

    def test_prose_output_is_an_unusable_output_stop_not_a_guess(self) -> None:
        def fake_urlopen(request, timeout=None):
            return _chat("I would look at the left wing next.")

        policy = DirectVLMPolicy(DirectVLMConfig(), api_key="k", urlopen=fake_urlopen)
        decision = policy.act(_observation())
        self.assertEqual(decision.action.action_type, ActionType.STOP)
        self.assertIn("model_output_unusable", str(decision.reason))
        self.assertEqual(policy.parse_failures, 1)

    def test_api_error_is_retried_then_reported(self) -> None:
        attempts: list[int] = []

        def fake_urlopen(request, timeout=None):
            attempts.append(1)
            raise OSError("connection reset")

        policy = DirectVLMPolicy(DirectVLMConfig(max_retries=2), api_key="k", urlopen=fake_urlopen)
        decision = policy.act(_observation())
        self.assertEqual(decision.action.action_type, ActionType.STOP)
        self.assertIn("api_failure", str(decision.reason))
        self.assertEqual(len(attempts), 3)  # one attempt plus max_retries=2

    def test_no_target_visible_is_reported_to_the_model_not_hidden(self) -> None:
        seen: list[str] = []

        def fake_urlopen(request, timeout=None):
            body = json.loads(request.data.decode("utf-8"))
            seen.append(body["messages"][-1]["content"])
            return _chat('{"action":"move","look_at_world":[0,0,0.5],"standoff_m":0.5,"reason":"r"}')

        policy = DirectVLMPolicy(DirectVLMConfig(), api_key="k", urlopen=fake_urlopen)
        policy.act(_observation(target_pixels=0))
        self.assertIn("Visible target pixels: 0", _text_of(seen[0]))


class DirectConfigPreregistrationTest(unittest.TestCase):
    """The D arm's fingerprint is the only thing separating pilot from protocol."""

    def test_fingerprint_is_stable_and_sensitive_to_behaviour_knobs(self) -> None:
        base = DirectVLMConfig(model="m", base_url="http://127.0.0.1:1/v1")
        self.assertEqual(config_sha256(base), config_sha256(DirectVLMConfig(
            model="m", base_url="http://127.0.0.1:1/v1")))
        for changed in (
            DirectVLMConfig(model="m2", base_url="http://127.0.0.1:1/v1"),
            DirectVLMConfig(model="m", base_url="http://127.0.0.1:1/v1", send_images=False),
            DirectVLMConfig(model="m", base_url="http://127.0.0.1:1/v1", image_side=512),
            DirectVLMConfig(model="m", base_url="http://127.0.0.1:1/v1", history_len=9),
            DirectVLMConfig(model="m", base_url="http://127.0.0.1:1/v1", max_standoff_m=0.7),
            DirectVLMConfig(model="m", base_url="http://127.0.0.1:1/v1", wall_clock_budget_s=60.0),
        ):
            self.assertNotEqual(config_sha256(base), config_sha256(changed))

    def test_registered_hash_matches_the_published_arm_config(self) -> None:
        """Guards the published D arms against silent config drift."""

        from scripts.run_direct_scan import PREREGISTERED_DIRECT_CONFIG_SHA256

        published = {
            "D_gpt6": DirectVLMConfig(
                model="codex/gpt-6-astra",
                base_url="http://127.0.0.1:3425/v1",
                send_images=True,
                max_tokens=2000,
                wall_clock_budget_s=3000.0,
            ),
            # deepseek-flash reasons first; 2000 tokens would leave no JSON answer.
            "D_deepseek": DirectVLMConfig(
                model="deepseek-flash",
                base_url="https://api.deepseek.com",
                send_images=True,
                max_tokens=6000,
                wall_clock_budget_s=3000.0,
            ),
        }
        for condition, config in published.items():
            self.assertEqual(
                PREREGISTERED_DIRECT_CONFIG_SHA256[condition], config_sha256(config)
            )


if __name__ == "__main__":
    unittest.main()
