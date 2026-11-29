"""M4-2.2B integration: quality evidence is additive, never changes the map."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from agent_harness.adapters import InstrumentedSimulator, wrap_if_enabled
from agent_harness.config import HarnessConfig
from tests.test_m3_2_2_loop import _config


def _quality_config() -> HarnessConfig:
    base = _config()
    payload = base.as_dict()
    mapping = {
        key: value
        for key, value in payload.items()
        if key not in ("sections", "unknown_keys")
    }
    for name, section in payload["sections"].items():
        mapping[name] = {"enabled": bool(section["enabled"]), **section.get("options", {})}
    mapping["observation_quality"] = {
        "enabled": True,
        "patch_size_m": 0.15,
        "sample_stride": 2,
        "max_points": 2000,
        "k_neighbors": 8,
        "cross_view": True,
        "store_reliability": True,
    }
    return HarnessConfig.from_mapping({"agent_harness": mapping})


class TestQualityIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._memory_env = os.environ.get("AGENT_HARNESS_MEMORY_ROOT")
        os.environ["AGENT_HARNESS_MEMORY_ROOT"] = str(self.root / "memory")

    def tearDown(self) -> None:
        if self._memory_env is None:
            os.environ.pop("AGENT_HARNESS_MEMORY_ROOT", None)
        else:
            os.environ["AGENT_HARNESS_MEMORY_ROOT"] = self._memory_env
        self._tmp.cleanup()

    def _one_observation(self, config: HarnessConfig, episode_id: str):
        from tests.test_m3_2_2_loop import FakeScanSimulator

        sim = FakeScanSimulator()
        wrapped = wrap_if_enabled(sim, config, episode_id=episode_id, run_id="run_test")
        assert isinstance(wrapped, InstrumentedSimulator)
        wrapped.reset()
        observation = wrapped.observation()
        update = wrapped.harness.on_observation(observation=observation)
        return wrapped, observation, update

    def test_quality_off_changes_nothing(self):
        wrapped, _, update = self._one_observation(_config(), "off")
        self.assertIsNone(wrapped.harness.quality_pipeline)
        self.assertIsNone(wrapped.harness.last_quality)
        self.assertIsNotNone(update)

    def test_quality_on_computes_evidence_without_changing_the_map(self):
        off_wrapped, off_obs, off_update = self._one_observation(_config(), "map_off")
        on_wrapped, on_obs, on_update = self._one_observation(
            _quality_config(), "map_on"
        )
        # Identical fusion result: same accepted/version/surface counters.
        self.assertEqual(off_update.accepted, on_update.accepted)
        self.assertEqual(off_update.map_version, on_update.map_version)
        off_summary = off_wrapped.harness.map_summary()
        on_summary = on_wrapped.harness.map_summary()
        self.assertEqual(off_summary, on_summary)
        self.assertEqual(
            off_wrapped.harness.belief.target_map.n_surface,
            on_wrapped.harness.belief.target_map.n_surface,
        )

        harness = on_wrapped.harness
        self.assertIsNotNone(harness.quality_pipeline)
        self.assertIsNotNone(harness.reliability_memory)
        self.assertIsNotNone(harness.last_quality)
        self.assertIsNone(harness.quality_error)
        report = harness.last_quality
        payload = report.as_dict()
        self.assertIn("sensor", payload)
        self.assertIn("cross_view", payload)
        self.assertGreaterEqual(payload["sensor"]["counts"]["target_pixels"], 0)
        reliability = harness.reliability_memory.snapshot().as_dict()
        self.assertIn("summary", reliability)
        states = {"UNKNOWN", "PROVISIONAL", "SUPPORTED", "INCONSISTENT", "STALE"}
        for item in reliability["patches"]:
            self.assertIn(item["state"], states)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
