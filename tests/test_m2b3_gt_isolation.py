"""Static GT-isolation checks for the online policy/safety code."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
ONLINE_DIRS = [ROOT / "m2b" / "platform", ROOT / "m2b" / "nbv", ROOT / "m2b" / "mapping"]


class GtIsolationTests(unittest.TestCase):
    def test_online_modules_do_not_import_offline_evaluator_or_gt_mesh(self) -> None:
        bad_terms = ("evaluate_m2b", "ground_truth_mesh", "gt_mesh")
        bad_text_terms = ("ground_truth_mesh", "gt_mesh")
        offenders = []
        for directory in ONLINE_DIRS:
            for path in directory.rglob("*.py"):
                text = path.read_text(encoding="utf-8")
                tree = ast.parse(text, filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        names = []
                        if isinstance(node, ast.Import):
                            names = [alias.name for alias in node.names]
                        else:
                            names = [node.module or ""] + [alias.name for alias in node.names]
                        for name in names:
                            if any(term in name for term in bad_terms):
                                offenders.append((str(path), name))
                for term in bad_text_terms:
                    if term in text:
                        offenders.append((str(path), term))
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
