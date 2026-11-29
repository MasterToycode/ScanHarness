# M4-2 Live DeepSeek Autonomous Scanning — Implementation Report

Status legend: **implemented** (code present) / **wired** (connected to the live
loop) / **tested** (unit or integration test) / **ran in Isaac** (observed in a
real GUI episode). Nothing below is claimed beyond what its column says.

## 1. Deliverables

| Item | File | State |
|---|---|---|
| Real DeepSeek policy | `agent_harness/vlm_live.py` (`RealVLMPolicy`, `RealVLMConfig`, `THINKING_LEVELS`) | implemented, wired, tested, ran in Isaac |
| Live tool registry (6 tools) | `agent_harness/vlm_live.py` (`LiveWorldToolRegistry`) | implemented, wired, tested; model called 0–3 tools in probes, 0 in early live steps |
| Loop live hooks | `agent_harness/scan_loop_v2.py` (`on_step`, `_bind_live_context`, `continue_on_denied_stop`, denied-stop memory, `_decision_history`) | implemented, wired, tested |
| Candidate gain fix | `agent_harness/candidates.py` (`free_unknown_weight=0.05`, free gain cap `2×surface+100`, `_interleave_by_source`) | implemented, tested; live runs show surface-first candidates |
| Frontier image | `agent_harness/world/attachments.py` (`frontier_distribution`) | implemented, tested |
| GUI runner | `scripts/run_m4_2_live_scan.py` | implemented, wired, ran in Isaac GUI |
| Viewport capture | `scripts/run_m4_2_live_scan.py` (`_capture_viewport`) | implemented, ran (works while the desktop is locked) |
| Ablation driver | `scripts/run_m4_2_ablation.py` | implemented, ran |
| Offline GT evaluation | `scripts/evaluate_m4_2_runs.py` | implemented |
| Tests | `tests/test_m4_2_live_vlm.py` (13) + `tests/test_m4_2_legacy_live_policy.py` (5) | passing; full suite 711 tests / ~56 s |

## 2. Policy contract

`RealVLMPolicy` implements the same `decide(snapshot) -> ScanDecisionV2`
interface as `MockVLMPolicy`/`MockAgentBridgePolicy`; `ScanStateSnapshot` and
`ScanDecisionV2` are unchanged. Every decision carries
`based_on.{snapshot_id,map_version,evidence_version}` taken from the snapshot it
answers, so a decision can never silently apply to a newer map.

Per call the policy writes under `<episode>/vlm/step_XXX/`:

- `request_log.json` — model, endpoint, thinking request, max_tokens, tool
  names, message roles, key **source** (never the key), image sha256 + sizes;
- `response_raw.json`, `response_text.txt`, `response_reasoning.txt`;
- `decision_raw.json` (model JSON), `decision.json` (parsed decision),
  `run_meta.json` (usage incl. reasoning tokens, latency, rounds, finish reason,
  tool calls);
- the exact images sent (768 px long side).

`<episode>/vlm/api_log.jsonl` appends one line per call for cost/latency
aggregation.

## 3. Thinking-level ablation configuration

| Group | Request | max_tokens |
|---|---|---|
| A0 | `{"type": "disabled"}` | 6000 |
| A1 | `{"type": "enabled", "budget_tokens": 512}` | 8000 |
| A2 | `{"type": "enabled", "budget_tokens": 4096}` | 12000 |
| A3 | `{"type": "enabled", "budget_tokens": 16384}` | 26000 |

Control variables: same model (`deepseek-flash`), system+user prompt template,
image kinds (5), tool set (6), candidate configuration (72 candidates, 14 in
prompt), scene `m2b1_workcell.usd` with `aircraft_fuselage_s3.usd`, spawn
`(1.35, 0, 0.30)` yaw π, 240×320 RGB-D, `map_res=0.02`, `IsaacMotionBackend`,
`StopGuard` thresholds, budget 36.

Measured caveat: `budget_tokens` is advisory at the server. Delivered reasoning
tokens per call varied (probes: 512 → 732/183, 2048 → 137, 8192 → 191,
16384 → 764). The report therefore compares *requested* levels and always
publishes delivered reasoning tokens; it never claims a hard isolation between
levels.

## 4. Bug fixes made while bringing the loop up

1. `RealVLMPolicy.output_dir` was never assigned → `api_log.jsonl` writes failed.
2. Legacy baseline (`--policy legacy`) emitted the legacy `ScanDecision`
   (`rationale=`) instead of `ScanDecisionV2` (`reason=`, `DecisionActionSpec`),
   so every decision was rejected; rewritten with `make_decision`.
3. The legacy baseline tried to drive views that the snapshot no longer exposes
   (visited views are filtered): now restricted to snapshot-visible candidates and
   falls back to the best unused feasible candidate by the planner's own
   gain/motion ratio (documented deviation).
4. `on_step` referenced `args.no_gui_shots` (dest is `gui_shots`).
5. Ablation driver passed an absolute `--session-root`; the config requires a
   project-relative path.
6. `get_map_summary` tool crashed on missing values (`int(None)`) — guarded.
7. Attachment test expectations followed the literal count 7; the frontier image
   makes it 8 (tests now follow `DEFAULT_KINDS`).

## 5. Frozen modules

`m2b/motion/**`, `m2b/mobile/**`, `m2b/nbv/**`, `m2b/platform/isaac_sim.py`,
`rgbd_recon/**` were not modified (verified by mtime + the M3-2 baseline hash
manifest). The M3-2.2 contract modules keep their schema versions.

## 6. Reproduction

```bat
REM GUI live scan, 3 decisions, DeepSeek, thinking disabled
D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_live_scan.py --gui --policy deepseek --thinking off --max-steps 3 --label m4_2_gui_smoke

REM abation ladder (A0..A3, B0, B1), 36 decisions each
D:\isaac\sim62\Scripts\python.exe scripts\run_m4_2_ablation.py --groups A0,A1,A2,A3,B0,B1 --max-steps 36

REM offline GT evaluation
D:\isaac\sim62\Scripts\python.exe scripts\evaluate_m4_2_runs.py
```

Artifacts: `runs/m4_2/<episode>/` (loop JSON, live_status, vlm audit, gui_shots,
live_attachments), `runs/m4_2_session/scan_session/<run>/<episode>/` (world
states, snapshots, decisions, executions, candidates, metrics, environment npz),
`runs/m4_2_ablation/` (logs, summary, evaluation), `runs/live_cloud/`.

## 7. Known limitations

- One GUI episode per group so far; no repeated-seed variance estimate. A single
  episode cannot separate thinking level from run-to-run motion noise.
- The Windows desktop was locked during the runs, so OS-level screenshots were
  impossible; GUI evidence is the Isaac viewport capture plus the in-process
  status panel and live cloud.
- Motion failure after step ~13 (base `base_tilt_exceeded` / `base_move_incomplete`)
  is inherited from the frozen M2-B4 motion chain; the loop reports it as
  `STOP_EXECUTION_FAILURE` and never as completion.
- `StopGuard` completion thresholds are the Batch-2 engineering defaults
  (completeness 0.75, reliability 0.60, undone ≤0.10, unexplored ≤0.15), not
  calibrated to this scene; `STOP_BUDGET` is the expected honest outcome at 36.
- Tool use by the model is optional; in the initial live smoke the model answered
  without tools, so tool-call behaviour is evidenced by probes, not by every run.

## Round-1 experiment (summary)

Six GUI episodes ran with budget 36 and `stop_guard=enforce`: A0 off (12 steps),
A1 low (19), A2 high (29), A3 max (35), B0 local greedy (15), B1 mock agent (29).
GT@2 cm: 78.6 / 82.7 / 86.9 / 82.9 / 92.2 / 96.7 %; precision@2 cm: 74.9 / 72.6 /
74.8 / 73.3 / 96.2 / 91.0 %; reasoning-enabled groups spent 22.7k–39.3k reasoning
tokens and 9.3–10.6 s mean latency per decision versus 2.7 s with thinking off.
The full table, cost analysis and interpretation are in
`docs/M4_2_LIVE_EXPERIMENT_REPORT.md`.

**Post-round fixes (not in the numbers above):** unindexed `evidence_refs` are
dropped and recorded, retries jitter temperature, and `candidate_known_failed`
round-trips through `failed_candidates`. A second round should be run with these
before claiming a thinking effect.

## GUI evidence in Isaac

- `gui_shots/step_NNN.png` — one viewport capture per decision from the running
  GUI renderer (works under a locked desktop; OS screenshots do not).
- `visualization/live_scan_overlay.py` — the fused target cloud drawn inside the
  Isaac viewport as `UsdGeom.Points` under `/World/LiveScan`, refreshed every
  step. Points are offset 4 mm outward and drawn 10 mm wide **for visibility
  only**; the fused map is unchanged. Verified live: `runs/m4_2/m4_2_gui_growth_20261118_200019`
  (6 steps, cloud grows along the fuselage from step 1 to step 5).
- `gui_shots/motion_preview.gif` — stitched per-step captures (A0/A3/B0/B1).
