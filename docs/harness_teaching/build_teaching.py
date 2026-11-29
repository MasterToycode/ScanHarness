"""Build the standalone teaching page from the template and the real sample.

No network, no Isaac, no API. The only inputs are the checked-in template and
the saved sample files from episode m431_GT_A2_20261119_191030.
"""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "template.html"
OUTPUT = HERE / "index.html"

SAMPLE_VLM = ROOT / "runs/m4_2/m431_GT_A2_20261119_191030/vlm/step_000/attempt_00"
SAMPLE_SESSION = (
    ROOT
    / "runs/m3_2_2/scan_session/run_m431_GT_A2_20261119_191030"
    / "m431_GT_A2_20261119_191030"
)


def b64(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def bit_index(i: int, j: int, k: int) -> int:
    raw = (i + 1) * 9 + (j + 1) * 3 + (k + 1)
    return raw if raw < 13 else raw - 1


def bit_grid() -> str:
    layers = []
    for k in (-1, 0, 1):
        cells = []
        for j in (-1, 0, 1):
            for i in (-1, 0, 1):
                if (i, j, k) == (0, 0, 0):
                    cells.append('<span class="bit-cell is-empty" aria-hidden="true"></span>')
                    continue
                bit = bit_index(i, j, k)
                on = bit == 21
                cells.append(
                    '<button class="bit-cell" type="button" data-bit="{bit}" '
                    'data-dir="({i},{j},{k})" aria-pressed="{pressed}" '
                    'aria-label="bit {bit}，方向 ({i},{j},{k})" '
                    'title="bit {bit} · ({i},{j},{k})">{bit}</button>'.format(
                        bit=bit, i=i, j=j, k=k, pressed="true" if on else "false"
                    )
                )
        layers.append(
            '<div class="bit-layer"><h4>k = {k}（z 方向层）</h4>'
            '<div class="bit-grid">{cells}</div></div>'.format(
                k=k, cells="".join(cells)
            )
        )
    return (
        '<div class="bit-layers" aria-label="26 个方向位开关">'
        + "".join(layers)
        + "</div>"
    )


def code(payload: object) -> str:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    return html.escape(text)


def main() -> None:
    sample = json.loads(
        (HERE.parent / "harness_atlas/samples/vlm_context_reconstructed.json").read_text(
            encoding="utf-8"
        )
    )
    intent = json.loads((SAMPLE_VLM / "global_intent.json").read_text(encoding="utf-8"))
    decision = json.loads(
        (SAMPLE_SESSION / "decisions/int_decision_s000.json").read_text(encoding="utf-8")
    )
    assert sample["snapshot"]["snapshot_id"] == "snap_000_map0001"
    assert intent["snapshot_id"] == sample["snapshot"]["snapshot_id"]
    assert decision["based_on"]["snapshot_id"] == sample["snapshot"]["snapshot_id"]
    assert decision["decision_id"] == "int_decision_s000"
    assert decision["action"]["candidate_id"] == sample["candidates"][0]["candidate_id"]

    top = {
        "snapshot": sample["snapshot"],
        "target_map": sample["target_map"],
        "candidate_counts": sample["candidate_counts"],
        "candidates": [
            sample["candidates"][0],
            "… 其余 13 条候选省略 …",
        ],
        "evidence_aggregates": {
            "completeness": sample["evidence_aggregates"]["completeness"],
            "reliability": {
                "reliability_score": sample["evidence_aggregates"]["reliability"]["reliability_score"],
                "unreliable_patch_fraction": sample["evidence_aggregates"]["reliability"]["unreliable_patch_fraction"],
            },
            "exploration": {
                "surface_frontier_voxels": sample["evidence_aggregates"]["exploration"]["surface_frontier_voxels"],
                "free_unknown_frontier_voxels": sample["evidence_aggregates"]["exploration"]["free_unknown_frontier_voxels"],
                "undone_surface_fraction": sample["evidence_aggregates"]["exploration"]["undone_surface_fraction"],
                "unexplored_direction_fraction": sample["evidence_aggregates"]["exploration"]["unexplored_direction_fraction"],
            },
        },
        "worst_patches": [
            sample["worst_patches"][0],
            "… 其余 7 条最差 patch 省略 …",
        ],
        "regions_observed": ["… 10 条已观测区域省略 …"],
        "regions_unknown": ["… 10 条未知区域省略 …"],
        "environment": sample["environment"],
        "robot": sample["robot"],
        "quality_evidence": sample["quality_evidence"],
        "history": sample["history"],
        "multires": sample["multires"],
        "notes": sample["notes"],
        "output_contract": sample["output_contract"],
    }

    intent_excerpt = {
        "schema_version": intent["schema_version"],
        "prompt_version": intent["prompt_version"],
        "snapshot_id": intent["snapshot_id"],
        "assessment": {
            "reconstruction_state": intent["assessment"]["reconstruction_state"],
            "structural_gaps": [
                intent["assessment"]["structural_gaps"][0],
                "… 其余 3 条 gap 省略 …",
            ],
            "uncertain_regions": intent["assessment"]["uncertain_regions"],
            "quality_conflicts": intent["assessment"]["quality_conflicts"],
        },
        "global_goal": {
            "objective": intent["global_goal"]["objective"],
            "target_regions": intent["global_goal"]["target_regions"],
            "target_patches": intent["global_goal"]["target_patches"],
            "priority": intent["global_goal"]["priority"],
            "expected_evidence": intent["global_goal"]["expected_evidence"],
        },
        "planning": {
            "strategy": intent["planning"]["strategy"],
            "next_action": intent["planning"]["next_action"],
            "candidate_id": intent["planning"]["candidate_id"],
            "information_needed": intent["planning"]["information_needed"],
            "reasoning_summary": intent["planning"]["reasoning_summary"][:240] + "…",
        },
        "completion_assessment": {
            "recommendation": intent["completion_assessment"]["recommendation"],
            "unresolved_requirements": intent["completion_assessment"]["unresolved_requirements"],
            "confidence": intent["completion_assessment"]["confidence"],
        },
    }

    decision_excerpt = {
        "schema_version": decision["schema_version"],
        "decision_id": decision["decision_id"],
        "based_on": decision["based_on"],
        "action": decision["action"],
        "reconstruction_assessment": decision["reconstruction_assessment"],
        "stop_recommendation": decision["stop_recommendation"],
        "confidence": decision["confidence"],
        "validation": decision["validation"],
    }

    template = TEMPLATE.read_text(encoding="utf-8")
    replacements = {
        "__BIT_GRID__": bit_grid(),
        "__JSON_TOP__": code(top),
        "__JSON_CANDIDATE__": code(sample["candidates"][0]),
        "__JSON_COMPLETENESS__": code(sample["evidence_aggregates"]["completeness"]),
        "__JSON_WORST__": code(sample["worst_patches"][0]),
        "__JSON_INTENT__": code(intent_excerpt),
        "__JSON_DECISION__": code(decision_excerpt),
        "__IMG_RGB__": b64(SAMPLE_VLM / "rgb.png"),
        "__IMG_HEAT__": b64(SAMPLE_VLM / "completeness_heatmap.png"),
        "__IMG_CAND__": b64(SAMPLE_VLM / "candidate_distribution.png"),
        "__IMG_POINTS__": b64(SAMPLE_VLM / "pointcloud_views.png"),
    }
    for key, value in replacements.items():
        if key not in template:
            raise RuntimeError(f"template placeholder missing: {key}")
        template = template.replace(key, value)

    template = re.sub(r"\n\s*<!-- APPEND_HERE -->", "", template)
    leftover = sorted(set(re.findall(r"__[A-Z0-9_]+__", template)))
    if leftover:
        raise RuntimeError(f"unresolved placeholders: {leftover}")

    OUTPUT.write_text(template, encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": True,
                "output": str(OUTPUT),
                "bytes": OUTPUT.stat().st_size,
                "bits": 26,
                "images": 4,
                "json_blocks": 6,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
