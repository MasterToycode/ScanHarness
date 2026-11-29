"""Probe thinking-budget scaling for the M4-2 reasoning ablation.

The first probe showed `thinking={"type": "enabled", "budget_tokens": N}` is
accepted and `thinking={"type": "disabled"}` truly removes the reasoning pass,
while `reasoning_effort` is accepted but appears ignored. This probe measures
how a longer budget actually behaves, so the ablation levels can be defined by
*measured* behaviour instead of a guess.
"""

from __future__ import annotations

import json
import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.probe_deepseek_reasoning import call  # noqa: E402
from scripts.run_m4_1_vlm_probe import _credential  # noqa: E402

LEVELS = [
    ("disabled", {"thinking": {"type": "disabled"}}, 4000),
    ("budget_512", {"thinking": {"type": "enabled", "budget_tokens": 512}}, 4000),
    ("budget_2048", {"thinking": {"type": "enabled", "budget_tokens": 2048}}, 8000),
    ("budget_8192", {"thinking": {"type": "enabled", "budget_tokens": 8192}}, 16000),
    ("budget_16384", {"thinking": {"type": "enabled", "budget_tokens": 16384}}, 26000),
]

PROMPT = (
    "You are a 3D scanning agent. 12 of 48 surface patches are well observed. "
    "completeness=0.34, reliability=0.47, undone=0.72, unexplored directions=0.81, "
    "frontier=1801 voxels, remaining budget=1 step. Candidates: one overview with "
    "surface_gain=270/free_gain=2483, one patch-focused with surface_gain=310/free_gain=95. "
    "Pick exactly one and give one short justification."
)


def main() -> int:
    api_key, source = _credential()
    print(f"key_source={source}")
    rows = []
    for name, extra, max_tokens in LEVELS:
        result = call(api_key, extra, max_tokens=max_tokens, prompt=PROMPT)
        if result["ok"]:
            usage = result["body"].get("usage") or {}
            choice = (result["body"].get("choices") or [{}])[0]
            message = choice.get("message") or {}
            row = {
                "level": name,
                "extra": extra,
                "max_tokens": max_tokens,
                "accepted": True,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "finish_reason": choice.get("finish_reason"),
                "content": (message.get("content") or "")[:200],
            }
        else:
            row = {"level": name, "extra": extra, "accepted": False, **result}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    out = PROJECT_ROOT / "runs" / "m4_2_probe" / "budget_scale_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
