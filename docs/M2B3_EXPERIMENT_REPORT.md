# M2-B3 Experiment Report — Observability and Safety Smoke

Date: 2026-11-15  
Status: **mechanism smoke only; no coverage-improvement claim**.

## 1. Purpose

The requested A0–A3 ablation asks whether quality gating and shared view safety
improve final GT coverage. That requires full 12/24-decision episodes on the
same map/seed. This round implemented and unit-tested the mechanisms, then ran
a one-step fixed-policy compatibility smoke for A0–A3. The full ablation was
not executed, so no conclusion about coverage improvement is made.

## 2. Actual runs

| run | flags | policy | steps | target surface | target done | est. coverage | points |
|---|---|---|---:|---:|---:|---:|---:|
| A0 | none | fixed | 1 | 1037 | 133 | 0.12825458 | 22,062 |
| A1 | quality | fixed | 1 | 1037 | 133 | 0.12825458 | 22,062 |
| A2 | safety | fixed | 1 | 1037 | 133 | 0.12825458 | 22,062 |
| A3 | quality+safety | fixed | 1 | 1037 | 133 | 0.12825458 | 22,062 |
| A3-local | quality+safety | local_greedy | 1 | 1043 | 284 | 0.27229 | 29,513 |
| A3-mock | quality+safety | mock_vlm | 1 | 1096 | 100 | 0.09124 | 23,653 |

Raw summaries:

- `runs/m2b3_ab_smoke.json`
- `runs/m2b3_ab_a0.log`
- `runs/m2b3_ab_a1.log`
- `runs/m2b3_ab_a2.log`
- `runs/m2b3_gate_smoke.log`
- `runs/m2b3_local_gate_smoke.log`
- `runs/m2b3_mock_gate_20261115_025348.log`

## 3. Interpretation

- The fixed candidate was valid and had ample clearance, so A1/A2/A3 did not
  reject it. Identical target statistics are the expected result for this
  one-step compatibility smoke.
- The local-greedy candidate also passed quality and safety; this is evidence
  that the shared gate does not reject an ordinary moving-base candidate.
- The iter_06-like gate check is separate: exact audit counts give a near-clip
  ratio of 0.9235 and the gate rejects it (`runs/m2b3_iter06_gate.json`).
- No GT coverage number is used here to claim improvement. A full A0–A3
  ablation remains future work and should use equal budgets (12 decisions
  each) and an instrumented high-near-clip candidate distribution.

## 4. Missing measurements

- GT Coverage, coverage gap, near-clip rate over complete episodes,
  invalid-observation rate, rejected-candidate count, recovery count,
  motion distance and wall time for A0–A3 are **not** measured in this round.
- A3-local is one step only; it is not a coverage experiment.
- VLM and noise ablations were not run; no real VLM or noise provider exists.

## 5. Recommended next experiment

1. Run A0–A3 with 12 decisions, fixed seed, same scene and identical candidate
   budget; store each as a separate canonical run.
2. Add a deliberate near-clip candidate family (or replay a preserved
   pre-frame map) to demonstrate the safety/quality gate rejecting a bad view
   before motion.
3. Report GT coverage, coverage gap, invalid rate, rejected count, recovery
   count, motion distance and wall time.
4. Only then test the optional soft score with `q_obs` and risk terms.


## 6. Full-budget attempt (11–12 steps, not 12 clean captures)

After the one-step smoke, A0–A3 were run with `local_greedy`, `--max-steps 12`,
quality/safety enabled as appropriate, and `--valid-only` GT evaluation. A0/A1
ended early because the base controller hit `base_move_incomplete` after two
failed g7 moves, so each produced 9 usable captures; A2/A3 had no base failure,
ran the full 12 decisions, and recorded three `camera_inside_base` safety
rejections (13 attempted captures, 9 valid).

| run | steps | captures | valid steps | failed steps | est. cov. | GT visible | bottom visible | acc. median | F5 | points |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | 11 | 9 | 8 | 2 | 0.5784 | 26.138% | 13.448% | 0.908 mm | 0.9822 | 173,256 |
| A1 | 11 | 9 | 8 | 2 | 0.5784 | 26.138% | 13.448% | 0.908 mm | 0.9822 | 173,256 |
| A2 | 12 | 13 | 9 | 3 | 0.5767 | 26.570% | 13.915% | 0.793 mm | 0.9809 | 202,850 |
| A3 | 12 | 13 | 9 | 3 | 0.5850 | 26.546% | 13.856% | 0.836 mm | 0.9788 | 200,967 |

Raw summary: `runs/m2b3_ablation_summary.json`.

The A2/A3 safety gate did fire in the real run: the log records
`camera_inside_base` rejections and the policy replanned. No quality-gate
rejection occurred in these four ordinary candidates; the quality gate is
verified by the iter_06 replay and unit tests, not by an end-to-end bad view.

Interpretation is deliberately weak: quality/safety did not reject an ordinary
candidate in A0/A1, and A2/A3 differences are dominated by `camera_inside_base`
safety rejections and a different valid-frame set. **No coverage improvement is claimed.**
The next required step is to make base motion recoverable (retry/step budget,
path re-plan) before using 12/24-step coverage as an ablation outcome.
