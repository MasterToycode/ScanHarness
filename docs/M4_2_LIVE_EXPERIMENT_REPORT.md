# M4-2 Live DeepSeek Autonomous Scanning — Experiment Report

All numbers below come from real Isaac GUI episodes with real DeepSeek API
calls. GT is read only by the offline evaluation script
(`scripts/evaluate_m4_2_runs.py`); the online loop never sees it.

## 1. Research questions

1. Does enabling thinking (and raising its budget) improve *global* view
   selection (surface coverage / new-surface gain per decision)?
2. Does a larger thinking budget reduce repeated scanning or premature stops?
3. Does thinking help discover low-reliability regions the geometry-only
   candidate generator under-weights?
4. Does the DeepSeek policy beat the frozen Local Greedy and the deterministic
   MockGlobalAgent under the same budget and execution stack?
5. What does thinking cost in latency and tokens?

## 2. Protocol

- **Scene**: `assets/m2b1_workcell.usd` with `aircraft_fuselage_s3.usd`
  (1.719 × 0.270 × 0.264 m), supports, Carter base, UR10e, wrist RGB-D
  (240×320, focal 0.024 m). Spawn `(1.35, 0.0, 0.30)`, yaw π.
- **Policy**: `RealVLMPolicy`, model `deepseek-flash`,
  `https://api.deepseek.com`, JSON decision, five images per step (RGB, point
  cloud views, completeness heatmap, candidate distribution, frontier
  distribution), six live read-only tools, temperature 0 (retry 0.35/attempt),
  retries ≤2.
- **Thinking groups**: A0 `disabled`; A1 budget 512; A2 budget 4096; A3 budget
  16384 (max_tokens 6000 / 8000 / 12000 / 26000). Baselines: B0 frozen M2-B4
  Local Greedy driven through the same executor; B1 MockGlobalAgent over the
  same snapshot contract.
- **Budget**: 36 decisions per episode; StopGuard `enforce`; candidate
  configuration 72 generated / 14 in prompt; `map_res=0.02`; same motion
  backend and observation quality gate; each group is a fresh Isaac GUI process
  (clean scene, no inherited map).
- **Recording**: per step snapshot, five images, raw response, reasoning text,
  tool calls, decision, validator result, execution plan/result, camera pose,
  new-surface voxels, map/evidence versions, tokens, latency, plus one Isaac
  viewport capture (`gui_shots/step_NNN.png`).

## 3. Results

### 3.1 Episode outcomes

| group | policy | steps | executed ok / failed | termination | GT@1 cm | GT@2 cm | GT@4 cm | precision@2 cm | F1@2 cm |
|---|---|---|---|---|---|---|---|---|---|
| A0 | deepseek / off | 12 | 9 / 3 | STOP_UNCERTAIN | 34.0% | 78.6% | 94.4% | 74.9% | 76.7% |
| A1 | deepseek / low (512) | 19 | 17 / 2 | STOP_UNCERTAIN | 35.2% | 82.7% | 96.8% | 72.6% | 77.3% |
| A2 | deepseek / high (4096) | 29 | 20 / 9 | STOP_EXECUTION_FAILURE | 40.0% | 86.9% | 95.8% | 74.8% | 80.4% |
| A3 | deepseek / max (16384) | 35 | 32 / 3 | STOP_BUDGET | 37.9% | 82.9% | 94.3% | 73.3% | 77.8% |
| B0 | local greedy | 15 | 14 / 1 | STOP_UNCERTAIN | 44.2% | 92.2% | 98.5% | 96.2% | 94.2% |
| B1 | mock global agent | 29 | 24 / 5 | STOP_EXECUTION_FAILURE | 47.3% | 96.7% | 99.9% | 91.0% | 93.8% |

### 3.2 Reconstruction quality and behaviour

| group | new surface voxels | final completeness | median recon→GT | p90 recon→GT | chamfer L1 | repeated views | base path | invalid obs |
|---|---|---|---|---|---|---|---|---|
| A0 | 2,683 | 0.480 | 10.3 mm | 37.8 mm | 15.4 mm | 3 / 12 | 9.7 m | 0 |
| A1 | 3,120 | 0.571 | 11.2 mm | 37.3 mm | 14.9 mm | 10 / 19 | 18.1 m | 0 |
| A2 | 3,371 | 0.596 | 10.4 mm | 35.8 mm | 14.2 mm | 11 / 29 | 16.7 m | 0 |
| A3 | 3,411 | 0.620 | 11.1 mm | 36.1 mm | 15.1 mm | 22 / 35 | 25.7 m | 0 |
| B0 | 2,608 | 0.621 | 7.1 mm | 15.8 mm | 9.8 mm | 0 / 15 | 18.8 m | 1 |
| B1 | 3,588 | 0.721 | 8.5 mm | 19.4 mm | 10.0 mm | 24 / 29 | 31.7 m | 2 |

DeepSeek groups add more voxels (2.7k–3.4k) yet reconstruct worse geometry:
median recon→GT 10–11 mm and p90 36–38 mm versus 7–8.5 mm / 16–19 mm for the
baselines; chamfer is 1.4–1.5× larger. The extra voxels are largely *thick or
oblique* surface returns, which is exactly why precision@2 cm drops from 91–96%
to 73–75%.

### 3.3 Reasoning and cost

| group | API calls | tool calls | reasoning tokens | completion tokens | prompt tokens | latency mean | latency p90 |
|---|---|---|---|---|---|---|---|
| A0 | 15 | 0 | 0 | 6,728 | 152,586 | 2.71 s | 3.01 s |
| A1 | 22 | 52 | 22,696 | 36,392 | 509,526 | 9.33 s | 15.97 s |
| A2 | 31 | 72 | 39,306 | 59,365 | 764,367 | 10.55 s | 15.63 s |
| A3 | 36 | 80 | 39,344 | 62,734 | 839,089 | 9.45 s | 13.49 s |

Thinking costs ~3.5–4× latency and 5–6× prompt tokens (tool round-trips) and
adds 23k–39k reasoning tokens per episode. Tool usage rises with thinking
(0 → 52 → 72 → 80 calls), i.e. the model does respond to the extra budget by
querying the live world, but the queries do not translate into better views.

## 4. Answers to the research questions

1. **Global view quality.** No. In this episode set, thinking groups covered
   *less* GT surface than both baselines. At comparable step counts: A2
   (29 steps) 86.9% vs B1 (29 steps) 96.7% @2 cm; A3 (35 steps) 82.9% vs B1
   (29 steps) 96.7%. Even the best DeepSeek group (A2) trails the frozen Local
   Greedy (92.2%) on coverage.
2. **Repetition / premature stops.** No. The DeepSeek groups repeat views more
   often (A3 22 of 35 selections reuse a view already used, versus 24/29 for
   Mock and 0/15 for Local Greedy — the Mock baseline also repeats, but its
   repeats still land on useful geometry). Two DeepSeek groups stopped early on
   contract rejections (`STOP_UNCERTAIN`: A0 at 12 steps on repeated
   `candidate_known_failed`, A1 at 19 on unindexed `evidence_ref`), i.e. thinking
   did not make the policy more contract-compliant.
3. **Low-reliability regions.** Partially: tool calls to `get_patch_quality`
   appear in the reasoning-enabled groups, but the selected views did not
   improve reliability-driven reconstruction — reliability stays a batch-level
   aggregate and no group reaches `OPERATIONALLY_COMPLETE`.
4. **DeepSeek vs baselines.** No, under this protocol. Both baselines beat every
   DeepSeek group on GT coverage and geometry precision. The one thing DeepSeek
   does better than Local Greedy is *sustained* scanning (A3 reached 35 steps and
   the budget, while B0 stopped at 15).
5. **Cost.** Thinking multiplies latency 3.5–4×, prompt tokens 5–6×, and adds
   ~0.7–1.1k reasoning tokens per decision; see 3.3.

## 5. Interpretation (and honest caveats)

- The comparison is **n = 1 per group**. Early-stop causes differ by group
  (contract rejections vs motion failure vs budget), so the coverage numbers are
  not a controlled estimate of a thinking effect; they are what happened.
- Two contract-rejection failures (A0's repeated `candidate_known_failed`, A1's
  unindexed `evidence_ref`) were fixed *after* this round (unknown evidence refs
  are now dropped and recorded; retries jitter temperature). Round 2 should be
  run with those fixes to give all four thinking groups the same code path.
- The frozen M2-B4 motion chain is the common ceiling: B0/B1 also ended early
  (`STOP_UNCERTAIN` at 15 steps, `STOP_EXECUTION_FAILURE` at 29), so "36 steps"
  is a budget, not an achieved length, for most groups.
- The dominant failure of the DeepSeek policy is not JSON or control fields
  (validator pass rate is high) but **view choice**: it prefers wide
  overview/section candidates whose depth returns are noisy and oblique, which
  raises voxel count while reducing geometric accuracy. This is visible in the
  candidate provenance and in the precision gap.
- GT coverage here is the bidirectional proxy from `offline_eval`
  (8,000 GT samples, @1/2/4 cm), not the M2-B4 `GT visible` metric; @1 cm
  approaches the 2 cm voxel quantisation floor.

## 6. What this means for the next batch

1. Fix view choice, not reasoning: rank candidates by *expected geometric
   quality* (incidence angle, standoff, depth-valid ratio) not only surface gain,
   and feed that ranking to the policy. The current gain model rewards big
   frustums, which is what the model then selects.
2. Repeat the thinking ladder with the post-round-1 contract fixes
   (evidence-ref filtering, retry jitter, `candidate_known_failed` feedback) and
   at least 3 seeds before claiming any thinking effect.
3. Treat motion failure as the primary blocker: without it, 36-step episodes are
   not comparable across policies.
