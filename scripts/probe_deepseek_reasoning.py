"""Probe which reasoning-control parameters deepseek-flash accepts.

We need a *real* thinking-level knob for the M4-2 ablation (disabled / low /
high / max), and we may not assume an SDK name. This script tries candidate
payload shapes against the live endpoint and reports, per shape, whether the
request was accepted and how many reasoning tokens were produced.

It never prints the API key. Usage::

    python scripts/probe_deepseek_reasoning.py
"""

from __future__ import annotations

import json
import pathlib
import sys
import urllib.error
import urllib.request
from typing import Any

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_m4_1_vlm_probe import _credential  # noqa: E402

BASE = "https://api.deepseek.com/chat/completions"
PROMPT = (
    "A robot has scanned 12 of 48 surface patches; completeness=0.34, "
    "reliability=0.47, frontier=1801 voxels, budget=1 step. "
    "In one sentence, what should it do next?"
)

SHAPES: list[tuple[str, dict[str, Any]]] = [
    ("baseline", {}),
    ("reasoning_effort_low", {"reasoning_effort": "low"}),
    ("reasoning_effort_high", {"reasoning_effort": "high"}),
    ("thinking_disabled", {"thinking": {"type": "disabled"}}),
    ("thinking_enabled", {"thinking": {"type": "enabled"}}),
    ("thinking_budget_512", {"thinking": {"type": "enabled", "budget_tokens": 512}}),
    ("thinking_budget_4096", {"thinking": {"type": "enabled", "budget_tokens": 4096}}),
    ("reasoning_max_tokens_512", {"reasoning": {"max_tokens": 512}}),
    ("reasoning_effort_minimal", {"reasoning_effort": "minimal"}),
]


def call(api_key: str, extra: dict[str, Any], *, max_tokens: int = 3000, prompt: str = PROMPT) -> dict[str, Any]:
    payload = {
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        **extra,
    }
    request = urllib.request.Request(
        BASE,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return {"ok": True, "body": json.loads(response.read())}
    except urllib.error.HTTPError as exc:
        return {"ok": False, "status": exc.code, "detail": exc.read().decode("utf-8", "replace")[:400]}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    api_key, source = _credential()
    print(f"key_source={source}")
    rows = []
    for name, extra in SHAPES:
        result = call(api_key, extra)
        if result["ok"]:
            body = result["body"]
            usage = body.get("usage") or {}
            message = (body.get("choices") or [{}])[0].get("message") or {}
            row = {
                "shape": name,
                "extra": extra,
                "accepted": True,
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "finish_reason": (body.get("choices") or [{}])[0].get("finish_reason"),
                "content_len": len(message.get("content") or ""),
                "reasoning_len": len(message.get("reasoning_content") or ""),
            }
        else:
            row = {"shape": name, "extra": extra, "accepted": False, **{k: result.get(k) for k in ("status", "detail", "error")}}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    out = PROJECT_ROOT / "runs" / "m4_2_probe" / "reasoning_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
