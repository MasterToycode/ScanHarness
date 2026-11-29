"""Render the real-VLM target-region record for the aircraft reference run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    episode = Path(args.episode).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for attempt in sorted(episode.glob("vlm/step_*/attempt_*")):
        intent_path = attempt / "global_intent.json"
        decision_path = attempt / "decision.json"
        if not intent_path.exists():
            continue
        intent = json.loads(intent_path.read_text(encoding="utf-8"))
        decision = (
            json.loads(decision_path.read_text(encoding="utf-8"))
            if decision_path.exists()
            else {}
        )
        step = int(attempt.parent.name.split("_")[-1])
        planning = intent.get("planning") or {}
        goal = intent.get("global_goal") or {}
        regions = goal.get("target_regions") or intent.get("target_region_ids") or []
        action = planning.get("next_action") or (decision.get("action") or {}).get("kind") or "?"
        rows.append(
            {
                "step": step,
                "action": action,
                "regions": ", ".join(str(item) for item in regions)[:52] or "-",
                "reason": str(goal.get("objective") or planning.get("reasoning_summary") or "")[:64],
            }
        )
    rows = rows[-14:]
    fig, ax = plt.subplots(figsize=(15, 0.42 * max(4, len(rows)) + 1.5))
    ax.axis("off")
    table = ax.table(
        cellText=[[str(r["step"]), r["action"], r["regions"], r["reason"]] for r in rows],
        colLabels=["step", "action", "VLM target_regions", "reason (truncated)"],
        loc="center",
        cellLoc="left",
        colLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1, 1.35)
    ax.set_title(
        "Real DeepSeek VLM target-region record (aircraft reference, old band/sector table)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out / "m5_vlm_targets.png", dpi=150)
    print(str(out / "m5_vlm_targets.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
