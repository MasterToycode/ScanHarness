"""M5 decision hygiene: advertise only satisfiable actions, classify rejections, cap the prompt.

Three fixes measured on the 2026-11-30 aircraft_full H-arm episode (125 decision
calls, 80 executed steps, 21 calls rejected by the validator):

1. ``vlm_live`` advertises only action types whose targets exist in the current
   snapshot, and carries two images instead of five.
2. ``decisions`` marks *structural* rejections (the snapshot has no such target)
   apart from retryable ones (the model expressed something wrong).
3. ``scan_loop_v2`` spends the local fallback after the second consecutive
   structural rejection instead of paying for a third identical call.

Everything here is offline: the prompt tests read recorded snapshots (read-only),
the request-log test injects a fake ``urlopen``, and the loop tests run on the
M3-2.2 fakes.  No API call, no Isaac, no network.
"""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from typing import Any

from agent_harness.decisions import (
    STRUCTURAL_REJECTION_CODES,
    DecisionValidator,
    ValidationIssue,
    make_decision,
)
from agent_harness.executor import DecisionExecutor
from agent_harness.scan_loop_v2 import AgentScanLoopV2, LoopConfigV2
from agent_harness.stop_guard import StopGuard, StopGuardConfig
from agent_harness.vlm_live import (
    IMAGE_KINDS,
    MAX_PROMPT_CHARS,
    PROMPT_IMAGE_KINDS,
    RealVLMConfig,
    RealVLMPolicy,
    SYSTEM_PROMPT,
    _trim_prompt_body,
)
from agent_harness.world.snapshot import SnapshotBuilder
from tests.test_m3_2_2_loop import FakeMotionBackend, _WorldCase
from tests.test_m5_p0_stop_and_coverage import (
    _DiscoveryViewpointManager,
    _ScriptedGate,
)
from tests.test_m5_vlm_io import _snapshot as _prompt_snapshot

ROOT = pathlib.Path(__file__).resolve().parents[1]
REAL_SNAPSHOT_DIR = (
    ROOT
    / "runs"
    / "m5_v2"
    / "m5_H_gpt61sol_aircraft_full_p0_gate1b_20261130_151603"
    / "session"
    / "scan_session"
    / "run_m5_H_gpt61sol_aircraft_full_p0_gate1b_20261130_151603"
    / "m5_H_gpt61sol_aircraft_full_p0_gate1b_20261130_151603"
    / "snapshots"
)
#: Early / middle / late snapshots of the measured episode, for the prompt table.
REAL_SNAPSHOTS = {
    "early": REAL_SNAPSHOT_DIR / "snap_000_map0001.json",
    "middle": REAL_SNAPSHOT_DIR / "snap_060_map0040.json",
    "late": REAL_SNAPSHOT_DIR / "snap_124_map0070.json",
}


def _policy(*, max_images: int | None = None, urlopen: Any = None) -> RealVLMPolicy:
    config = RealVLMConfig(enable_tools=False, enable_multimodal=False)
    if max_images is not None:
        config = RealVLMConfig(
            enable_tools=False, enable_multimodal=False, max_images=int(max_images)
        )
    return RealVLMPolicy(
        config, api_key="offline-test-key", log=lambda *_: None, urlopen=urlopen
    )


def _body(snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
    return json.loads(_policy()._context_text(snapshot or _prompt_snapshot(), {"step": 2}))


def _decision(snapshot: dict[str, Any], *, action: dict[str, Any], name: str = "hyg"):
    return make_decision(
        decision_id="hyg_d1",
        snapshot=snapshot,
        action=action,
        reason="decision hygiene test",
        agent_name=name,
    )


def _codes(result) -> set[str]:
    return {issue.code for issue in result.issues}


# --------------------------------------------------------------------------- 1
class TestStructuralRejections(unittest.TestCase):
    """The validator keeps rejecting, but says whether a retry could help."""

    def test_targetless_expand_is_structural(self) -> None:
        snapshot = _prompt_snapshot()
        decision = _decision(
            snapshot,
            action={"kind": "expand_candidates", "expand_reason": "look wider"},
        )
        result = DecisionValidator(snapshot).validate(decision)
        self.assertFalse(result.ok)
        self.assertIn("expand_targets_missing", _codes(result))
        structural = {issue.code: issue.structural for issue in result.issues}
        self.assertTrue(structural["expand_targets_missing"])
        self.assertTrue(result.structural_errors)
        payload = result.as_dict()
        self.assertTrue(
            next(i for i in payload["issues"] if i["code"] == "expand_targets_missing")[
                "structural"
            ]
        )

    def test_revisit_for_unknown_targets_is_structural(self) -> None:
        snapshot = _prompt_snapshot()
        decision = _decision(
            snapshot,
            action={
                "kind": "revisit_region",
                "target_patch_ids": ["p_not_in_snapshot"],
            },
        )
        result = DecisionValidator(snapshot).validate(decision)
        self.assertFalse(result.ok)
        codes = _codes(result)
        self.assertIn("unknown_patch", codes)
        self.assertIn("no_candidate_for_revisit", codes)
        self.assertTrue(all(issue.structural for issue in result.structural_errors))

    def test_fabricated_candidate_stays_retryable(self) -> None:
        snapshot = _prompt_snapshot()
        decision = _decision(
            snapshot, action={"kind": "select_view", "candidate_id": "cand_not_in_pool"}
        )
        result = DecisionValidator(snapshot).validate(decision)
        self.assertFalse(result.ok)
        self.assertEqual(_codes(result), {"unknown_candidate"})
        self.assertFalse(result.structural_errors)
        self.assertFalse(
            next(i for i in result.as_dict()["issues"] if i["code"] == "unknown_candidate")[
                "structural"
            ]
        )

    def test_missing_field_stays_retryable(self) -> None:
        snapshot = _prompt_snapshot()
        decision = _decision(snapshot, action={"kind": "select_view"})
        result = DecisionValidator(snapshot).validate(decision)
        self.assertIn("missing_candidate", _codes(result))
        self.assertFalse(result.structural_errors)

    def test_issue_keeps_its_three_positional_fields(self) -> None:
        issue = ValidationIssue("stale_decision", "map version moved on")
        self.assertEqual(issue.severity, "error")
        self.assertFalse(issue.structural)
        result = self._result_with(issue)
        self.assertIn("structural", result.as_dict()["issues"][0])

    def _result_with(self, issue: ValidationIssue):
        from agent_harness.decisions import ValidationResult

        return ValidationResult(ok=False, issues=(issue,), fallbacks=(), checked=())

    def test_structural_set_is_target_absence_only(self) -> None:
        self.assertIn("expand_targets_missing", STRUCTURAL_REJECTION_CODES)
        self.assertIn("no_candidate_for_revisit", STRUCTURAL_REJECTION_CODES)
        self.assertNotIn("unknown_candidate", STRUCTURAL_REJECTION_CODES)
        self.assertNotIn("candidate_known_failed", STRUCTURAL_REJECTION_CODES)
        self.assertNotIn("missing_candidate", STRUCTURAL_REJECTION_CODES)


# --------------------------------------------------------------------------- 2
class TestActionMenu(unittest.TestCase):
    """The menu lists an action only when this snapshot really has its target."""

    def test_all_actions_available_when_the_snapshot_has_targets(self) -> None:
        menu = _body()["action_menu"]
        self.assertEqual(
            menu["available"],
            ["SELECT_VIEW", "REVISIT_REGION", "EXPAND_CANDIDATES", "STOP_COMPLETE", "STOP_BLOCKED"],
        )
        self.assertEqual(menu["unavailable"], [])
        # every advertised SELECT_VIEW row is a real feasible row
        rows = _body()["candidates"]
        self.assertTrue(any(row["feasible"] is True for row in rows))

    def test_no_feasible_candidate_hides_select_and_revisit(self) -> None:
        snapshot = _prompt_snapshot()
        for row in snapshot["candidate_views"]["candidate_list"]:
            row["feasible"] = False
        menu = _body(snapshot)["action_menu"]
        self.assertNotIn("SELECT_VIEW", menu["available"])
        self.assertNotIn("REVISIT_REGION", menu["available"])
        reasons = {entry["type"]: entry["reason"] for entry in menu["unavailable"]}
        self.assertIn("SELECT_VIEW", reasons)
        self.assertIn("REVISIT_REGION", reasons)
        # EXPAND only needs ids the snapshot can offer (regions/frontiers survive)
        self.assertIn("EXPAND_CANDIDATES", menu["available"])

    def test_no_region_or_frontier_hides_expand(self) -> None:
        snapshot = _prompt_snapshot()
        snapshot["metadata"]["region_index"] = []
        target_map = snapshot["target_map"]
        target_map["observed_regions"] = []
        target_map["unknown_regions"] = []
        target_map["frontier_bins"] = []
        for row in snapshot["candidate_views"]["candidate_list"]:
            row["target_region_ids"] = []
            row["target_frontier_ids"] = []
            row["target_patch_ids"] = []
        menu = _body(snapshot)["action_menu"]
        self.assertNotIn("EXPAND_CANDIDATES", menu["available"])
        self.assertNotIn("REVISIT_REGION", menu["available"])
        reasons = {entry["type"]: entry["reason"] for entry in menu["unavailable"]}
        self.assertIn("EXPAND_CANDIDATES", reasons)
        self.assertIn("REVISIT_REGION", reasons)
        self.assertIn("SELECT_VIEW", menu["available"], "feasible rows still exist")
        self.assertEqual(
            [name for name in menu["available"] if name.startswith("STOP")],
            ["STOP_COMPLETE", "STOP_BLOCKED"],
            "STOP actions need no target and are never advertised away",
        )

    @unittest.skipUnless(
        all(path.is_file() for path in REAL_SNAPSHOTS.values()),
        "measured episode snapshots are not present",
    )
    def test_real_snapshot_menu_matches_real_targets(self) -> None:
        for label, path in REAL_SNAPSHOTS.items():
            with self.subTest(snapshot=label):
                snapshot = json.loads(path.read_text(encoding="utf-8"))
                menu = _body(snapshot)["action_menu"]
                rows = snapshot["candidate_views"]["candidate_list"]
                feasible = [row for row in rows if row.get("feasible") is True]
                has_patch = any(row.get("target_patch_ids") for row in feasible)
                has_region = any(row.get("target_region_ids") for row in feasible)
                has_frontier = any(
                    row.get("target_frontier_ids") for row in feasible
                )
                known_regions = list(snapshot["metadata"].get("region_index") or [])
                known_frontiers = list(
                    (snapshot.get("target_map") or {}).get("frontier_bins") or []
                )
                truth = {
                    "SELECT_VIEW": bool(feasible),
                    "REVISIT_REGION": bool(has_patch or has_region),
                    "EXPAND_CANDIDATES": bool(
                        has_region or has_frontier or known_regions or known_frontiers
                    ),
                    "STOP_COMPLETE": True,
                    "STOP_BLOCKED": True,
                }
                for name in ("SELECT_VIEW", "REVISIT_REGION", "EXPAND_CANDIDATES"):
                    self.assertEqual(
                        name in menu["available"],
                        truth[name],
                        f"{label}: menu and snapshot disagree about {name}",
                    )


# --------------------------------------------------------------------------- 3
class TestPromptImages(unittest.TestCase):
    def test_prompt_carries_two_images(self) -> None:
        self.assertEqual(PROMPT_IMAGE_KINDS, ("rgb", "candidate_distribution"))
        self.assertEqual(RealVLMConfig().max_images, 2)
        # the renderer vocabulary keeps all five kinds for replay/back-compat
        self.assertEqual(len(IMAGE_KINDS), 5)
        self.assertTrue(set(PROMPT_IMAGE_KINDS).issubset(set(IMAGE_KINDS)))

    def test_renderer_is_asked_for_exactly_the_two_kinds(self) -> None:
        class _Recorder:
            def __init__(self) -> None:
                self.kinds: list[str] = []

            def render(self, **kwargs):
                self.kinds = list(kwargs.get("kinds") or ())
                return []

        snapshot = _prompt_snapshot()
        for configured in (2, 5, 9):
            with self.subTest(max_images=configured):
                renderer = _Recorder()
                policy = RealVLMPolicy(
                    RealVLMConfig(
                        enable_tools=False, enable_multimodal=True, max_images=configured
                    ),
                    api_key="offline-test-key",
                    log=lambda *_: None,
                )
                policy._images(snapshot, {"renderer": renderer, "world": object()}, 0)
                self.assertEqual(renderer.kinds, list(PROMPT_IMAGE_KINDS))

    def test_default_turn_sends_exactly_two_image_parts(self) -> None:
        snapshot = _prompt_snapshot()
        meta = snapshot["metadata"]
        policy = RealVLMPolicy(
            RealVLMConfig(enable_tools=False, enable_multimodal=True),
            api_key="offline-test-key",
            log=lambda *_: None,
        )
        policy._image_payloads = [
            {
                "kind": kind,
                "digest": kind,
                "b64": "AA==",
                "step": 2,
                "map_version": meta["map_version"],
                "snapshot_id": meta["snapshot_id"],
            }
            for kind in PROMPT_IMAGE_KINDS
        ]
        messages = policy._messages(snapshot, {"step": 2}, None, images=())
        parts = messages[1]["content"]
        image_parts = [part for part in parts if part["type"] == "image_url"]
        self.assertEqual(len(image_parts), 2)
        # a payload rendered for another map version never travels with this prompt
        policy._image_payloads[0]["map_version"] = int(meta["map_version"]) + 1
        messages = policy._messages(snapshot, {"step": 2}, None, images=())
        image_parts = [part for part in messages[1]["content"] if part["type"] == "image_url"]
        self.assertEqual(len(image_parts), 1)


# --------------------------------------------------------------------------- 4
class TestPromptCap(unittest.TestCase):
    def _fixture(
        self,
        *,
        history_rows: int = 6,
        region_rows: int = 48,
        candidate_rows: int = 14,
        reason_chars: int = 400,
        region_chars: int = 120,
        candidate_chars: int = 400,
    ) -> dict[str, Any]:
        return {
            "history": {
                "recent_decisions": [
                    {"step": index, "reason": "r" * reason_chars}
                    for index in range(history_rows)
                ],
                "failed_candidates": [],
            },
            "region_index": [
                {"region_id": f"r{index}", "priority": 2, "notes": "n" * region_chars}
                for index in range(region_rows)
            ],
            "candidates": [
                {
                    "rank": index + 1,
                    "candidate_id": f"c{index}",
                    "feasible": True,
                    "predicted_surface_gain": 10.0 + index,
                    "quality_adjusted_gain": 9.5,
                    "motion_cost": 1.0,
                    "target_patch_ids": ["p1"],
                    "target_region_ids": ["r0"],
                    "padding": "x" * candidate_chars,
                }
                for index in range(candidate_rows)
            ],
        }

    def test_under_the_limit_is_serialised_untouched(self) -> None:
        body = self._fixture(history_rows=2, region_rows=3, candidate_rows=2)
        text, info = _trim_prompt_body(body, MAX_PROMPT_CHARS)
        self.assertEqual(text, json.dumps(body, ensure_ascii=False, default=str))
        self.assertEqual(info["segments"], {})
        self.assertEqual(info["before_chars"], info["after_chars"])
        self.assertEqual(MAX_PROMPT_CHARS, 60_000)

    def test_history_is_trimmed_before_regions_and_candidates(self) -> None:
        body = self._fixture()
        base = json.dumps(body, ensure_ascii=False, default=str)
        text, info = _trim_prompt_body(body, len(base) - 900)
        self.assertEqual(set(info["segments"]), {"history"})
        self.assertLess(len(body["history"]["recent_decisions"]), 6)
        self.assertEqual(len(body["region_index"]), 48)
        self.assertEqual(len(body["candidates"]), 14)
        self.assertLessEqual(len(text), len(base) - 900)

    def test_regions_trim_after_history(self) -> None:
        body = self._fixture(history_rows=2)
        base = json.dumps(body, ensure_ascii=False, default=str)
        text, info = _trim_prompt_body(body, len(base) - 1_000)
        self.assertIn("region_index", info["segments"])
        self.assertLess(len(body["region_index"]), 48)
        self.assertEqual(len(body["candidates"]), 14, "candidates are trimmed last")
        self.assertLessEqual(len(text), len(base) - 1_000)

    def test_candidates_trim_last_and_keep_every_decision_field(self) -> None:
        body = self._fixture()
        _, info = _trim_prompt_body(body, 1_200)
        self.assertIn("candidates", info["segments"])
        # candidate rows are the decision signal: the last resort keeps one row,
        # it is never reduced to an empty list.
        self.assertEqual(len(body["candidates"]), 1)
        self.assertEqual(info["segments"]["candidates"], {"before": 14, "after": 1})
        self.assertEqual(body["candidates"][0]["candidate_id"], "c0", "top row survives")
        for row in body["candidates"]:
            for key in (
                "candidate_id",
                "feasible",
                "predicted_surface_gain",
                "quality_adjusted_gain",
                "motion_cost",
                "target_patch_ids",
                "target_region_ids",
            ):
                self.assertIn(key, row, f"trim must never clip {key}")

    def test_trim_record_is_auditable(self) -> None:
        body = self._fixture()
        base = json.dumps(body, ensure_ascii=False, default=str)
        text, info = _trim_prompt_body(body, len(base) - 900)
        self.assertEqual(info["limit_chars"], len(base) - 900)
        self.assertEqual(info["before_chars"], len(base))
        self.assertEqual(info["after_chars"], len(text))
        self.assertTrue(info["segments"])

        def assert_leaf(record: dict[str, Any]) -> None:
            if "before" in record or "after" in record:
                self.assertIn("before", record)
                self.assertIn("after", record)
                return
            for nested in record.values():
                if isinstance(nested, dict):
                    assert_leaf(nested)

        for segment in info["segments"].values():
            assert_leaf(segment)


# --------------------------------------------------------------------------- 5
class TestRequestLogTrimmed(unittest.TestCase):
    def test_request_log_records_the_trim(self) -> None:
        class _Response:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def read(self) -> bytes:
                return self._payload

            def __enter__(self):
                return self

            def __exit__(self, *exc) -> bool:
                return False

        calls: list[Any] = []

        def _urlopen(request, timeout=None):
            calls.append(request)
            return _Response(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())

        cut = {
            "limit_chars": MAX_PROMPT_CHARS,
            "before_chars": 70_000,
            "after_chars": 59_000,
            "segments": {"region_index": {"before": 48, "after": 40}},
        }
        policy = _policy(urlopen=_urlopen)
        policy._last_prompt_trim = dict(cut)
        with tempfile.TemporaryDirectory() as tmp:
            policy.audit_dir = pathlib.Path(tmp)
            policy._request(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": [{"type": "text", "text": "{}"}]},
                ],
                step=0,
                round_index=0,
                level=policy.config.level(),
            )
            log = json.loads((pathlib.Path(tmp) / "request_log.json").read_text("utf-8"))
        self.assertEqual(log["trimmed"], cut)
        self.assertTrue(calls, "the fake transport must be the only one used")

    def test_apply_prompt_cap_handles_subclass_overshoot(self) -> None:
        body = TestPromptCap()._fixture(region_chars=1_200)
        oversized = json.dumps(body, ensure_ascii=False, default=str)
        self.assertGreater(len(oversized), MAX_PROMPT_CHARS)
        messages = [{"role": "user", "content": [{"type": "text", "text": oversized}]}]
        policy = _policy()
        policy._apply_prompt_cap(messages)
        trimmed_text = messages[0]["content"][0]["text"]
        self.assertLessEqual(len(trimmed_text), MAX_PROMPT_CHARS)
        self.assertTrue(policy._last_prompt_trim["segments"])
        self.assertNotEqual(policy._last_prompt_trim["before_chars"], len(trimmed_text))


# --------------------------------------------------------------------------- 6
class _TargetlessExpandPolicy:
    """Expands around nothing every call: a structural validator rejection."""

    name = "targetless_expand"

    def __init__(self) -> None:
        self.calls = 0

    def decide(self, snapshot):
        self.calls += 1
        return make_decision(
            decision_id=f"hyg_{self.calls}",
            snapshot=snapshot,
            action={"kind": "expand_candidates", "expand_reason": "widen coverage"},
            reason="expand without a target",
            agent_name=self.name,
        )


class _FabricatedCandidatePolicy:
    """Names a candidate that is not in the snapshot: a retryable rejection."""

    name = "fabricated"

    def __init__(self) -> None:
        self.calls = 0

    def decide(self, snapshot):
        self.calls += 1
        return make_decision(
            decision_id=f"hyg_{self.calls}",
            snapshot=snapshot,
            action={"kind": "select_view", "candidate_id": "cand_not_in_pool"},
            reason="pick a candidate",
            agent_name=self.name,
        )


class TestStructuralShortCircuit(_WorldCase):
    """The loop stops paying after the second structural rejection."""

    def _run_loop(self, policy, *, steps: int = 2, validator_fallback_after=None):
        root = self.root / "hygiene_episode"
        guard = StopGuard(StopGuardConfig())
        executor = DecisionExecutor(
            FakeMotionBackend(simulator=self.sim),
            decision_log_dir=root / "decisions",
            stop_guard=guard,
        )
        builder = SnapshotBuilder(
            "ep_hyg",
            "run_hyg",
            max_patches=12,
            max_frontiers=8,
            max_candidates=8,
            max_history=4,
        )
        loop_kwargs = {}
        if validator_fallback_after is not None:
            loop_kwargs["validator_fallback_after"] = int(validator_fallback_after)
        loop = AgentScanLoopV2(
            self.wrapped,
            policy=policy,
            viewpoint_manager=_DiscoveryViewpointManager(),
            executor=executor,
            stop_guard=guard,
            completion_gate=_ScriptedGate(True),
            world_model=lambda sim: self._world(),
            snapshot_builder=builder,
            session=None,
            config=LoopConfigV2(
                max_steps=steps,
                stop_guard_mode="shadow",
                safety_gate_enabled=False,
                pool_safety_enabled=False,
                **loop_kwargs,
            ),
            log=lambda *_: None,
        )
        return loop.run("m5-hygiene")

    def test_structural_rejection_short_circuits_after_two_calls(self) -> None:
        policy = _TargetlessExpandPolicy()
        result = self._run_loop(policy, steps=2)
        self.assertEqual(policy.calls, 2, "no third call for a target the snapshot lacks")
        fallback_steps = [step for step in result.steps if step.fallback_used]
        self.assertTrue(fallback_steps, "the second structural rejection must fall back")
        first = fallback_steps[0]
        self.assertEqual(first.fallback_reason, "validator_rejected_2")
        self.assertIn("expand_targets_missing", first.fallback_rejected_reasons)
        self.assertEqual(first.execution_status, "executed_ok")

    def test_retryable_rejection_still_gets_three_calls(self) -> None:
        policy = _FabricatedCandidatePolicy()
        result = self._run_loop(policy, steps=3)
        self.assertEqual(policy.calls, 3, "a model-side mistake deserves the retry")
        fallback_steps = [step for step in result.steps if step.fallback_used]
        self.assertTrue(fallback_steps)
        self.assertEqual(fallback_steps[0].fallback_reason, "validator_rejected_3")
        self.assertIn("unknown_candidate", fallback_steps[0].fallback_rejected_reasons)

    def test_structural_short_circuit_respects_the_disabled_fallback(self) -> None:
        policy = _TargetlessExpandPolicy()
        result = self._run_loop(policy, steps=2, validator_fallback_after=0)
        self.assertEqual(policy.calls, 2)
        self.assertFalse([step for step in result.steps if step.fallback_used])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
