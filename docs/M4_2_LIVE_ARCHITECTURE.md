# M4-2 Live DeepSeek Autonomous Scanning — Architecture

Status: implemented and wired; live runs recorded under `runs/m4_2/` and
`runs/m4_2_session/`. GT is offline only. The frozen contracts
(`ScanStateSnapshot`, `ScanDecisionV2`, `DecisionValidator`, `MotionBackend`,
M2-B motion chain, RGB-D fusion) are reused, not re-implemented.

## 1. What changed versus M3-2.2

M3-2.2 already closed the loop with deterministic policies. M4-2 adds three
things and touches nothing frozen:

| Addition | File | Purpose |
|---|---|---|
| `RealVLMPolicy` | `agent_harness/vlm_live.py` | DeepSeek V4.1 Flash as the high-level policy, same `decide(snapshot)` interface as `MockGlobalAgent` |
| `LiveWorldToolRegistry` | `agent_harness/vlm_live.py` | six read-only tools over the *live* world model, version-stamped |
| live hooks | `agent_harness/scan_loop_v2.py` | `on_step` callbacks, live-context binding, denied-stop continuation, failed-candidate memory |
| GUI runner | `scripts/run_m4_2_live_scan.py` | real Isaac GUI process, status panel, live point cloud, per-step audit |
| ablation driver | `scripts/run_m4_2_ablation.py` | A0–A3 thinking ladder + B0/B1 baselines, one episode each |

The candidate gain fix from M4-1 lives in `agent_harness/candidates.py`
(`free_unknown_weight` 0.5 → 0.05, free gain capped at
`2 × surface + 100`) plus source interleaving so a single source cannot fill the
snapshot's visible candidate list.

## 2. Loop (16 steps, one decision per iteration)

```
IsaacScanSimulator                        (frozen)
  └─ InstrumentedSimulator (M3-1/Batch2 harness: VoxelMap + evidence + memory)
       └─ AgentScanLoopV2                 (M3-2.2, extended)
            1. observation = simulator.observation()          (read-only)
            2. evidence    = belmap/evidence build on the pre-fusion map
            3. pool        = GlobalViewpointManager.generate(evidence)
            4. world       = WorldModel.update_from_observation(...)
            5. snapshot    = SnapshotBuilder.build(world, evidence, pool)
            6. guard       = StopGuard.evaluate(context, remaining, ...)
            7. decision    = policy.decide(snapshot)           (DeepSeek or mock)
            8. validator   = DecisionValidator(snapshot).validate(decision)
            9. executor    = DecisionExecutor.execute(decision, ...)
           10. motion      = IsaacMotionBackend → simulator.execute(MOVE_TO_VIEW)
           11. wait        = simulator.execute is synchronous; actual FK pose is read back
           12. capture     = simulator.update() fuses the new RGB-D frame
           13. gate        = observation_valid + honest position error
           14. map         = new observation fuses into the VoxelMap only if valid
           15. versions    = map_version → env_version → state_version → evidence_version
           16. session     = world state / snapshot / decision / execution / candidates
                             / metrics written per step; next iteration reads step 1
```

`scan_loop_v2` refuses to reuse a snapshot across map versions (`stale_decision`
in the validator), and the executor never issues motion for a rejected
decision.

## 3. Live policy

`RealVLMPolicy` (`agent_harness/vlm_live.py`):

- **Endpoint** `https://api.deepseek.com/chat/completions`, model `deepseek-flash`.
  The key is read from `DEEPSEEK_API_KEY`, else from the DSH credential store
  (`~/.dsh/.credentials.yaml`); only the *source* is logged, never the key.
- **Thinking levels** (`THINKING_LEVELS`): `off` (`{"type":"disabled"}`,
  max_tokens 6000), `low` (budget 512, 8000), `high` (budget 4096, 12000),
  `max` (budget 16384, 26000). Measured behaviour: `disabled` truly disables
  reasoning; `budget_tokens` is advisory — delivered reasoning tokens are not
  monotonic (512 → 732/183, 2048 → 137, 8192 → 191, 16384 → 764 in probes), and
  `reasoning_effort` has no measurable effect. Reports therefore compare the
  *requested* level and always publish the delivered `reasoning_tokens`.
- **Prompt** carries the snapshot JSON (metadata, task state, target layer,
  environment layer, robot/sensor state, evidence aggregates, worst patches,
  frontiers, ≤14 candidates, history) and up to five images rendered from the
  same versions: `rgb`, `pointcloud_views`, `completeness_heatmap`,
  `candidate_distribution`, `frontier_distribution`.
- **Tools** (≤3 rounds, ≤3 calls/round): `get_map_summary`,
  `get_patch_quality`, `get_frontiers`, `get_candidate_views` (server clamp 15),
  `get_robot_state`, `get_region_evidence`. Each call is audited and returns a
  `versions` stamp; a stale tool result is detectable by the model and by the
  log.
- **Parsing**: JSON is parsed into `ScanDecisionV2`; `based_on` is forced to the
  snapshot being answered; control fields (`joint_angles`, wheel speeds, …) are
  rejected *before* `from_dict` (which would silently drop unknown keys); every
  request/response/reasoning/decision/validation is written under
  `<episode>/vlm/step_XXX/`.
- **Failures**: 429/5xx retried (≤2); empty content with
  `finish_reason=length` retried once with doubled `max_tokens`; a stale
  snapshot raises `StaleSnapshotError` instead of answering.

## 4. Stop handling

The policy may answer `STOP_COMPLETE`, but the loop routes it through
`StopGuard.evaluate`. Denied stops are recorded (`_stop_denials`) and fed back
into the next snapshot's history; with `continue_on_denied_stop=True` the scan
continues instead of stopping. Budget exhaustion evaluates the guard with
`remaining_steps=0` and reports `STOP_BUDGET` — never completion. `STOP_BLOCKED`
is an honest "cannot decide" outcome and is not executed.

## 5. GUI evidence

`--gui` starts a real `SimulationApp` with the viewport (no `--no-window`), the
omni.ui status panel (step / action / candidate / map version / completeness /
reliability / frontier / execution / policy), the live point cloud published to
`runs/live_cloud/latest_cloud.npz` and an Open3D viewer whose window title embeds
step, action, map version, completeness and point count. Each step also captures
the Isaac viewport to `<episode>/gui_shots/step_NNN.png` via
`omni.kit.viewport.capture_viewport_to_file`, which works while the Windows
desktop is locked (the OS-level screenshot API cannot).

## 6. Boundaries

- Frozen and untouched: `m2b/motion/**`, `m2b/mobile/**`, `m2b/nbv/**`,
  `m2b/platform/isaac_sim.py`, `rgbd_recon/**`, and the M3-2.2 contract modules.
- New code: `agent_harness/vlm_live.py`, `scripts/run_m4_2_live_scan.py`,
  `scripts/run_m4_2_ablation.py`, tests, docs.
- GT never enters the loop: `ScanContext.gt_present=False`, snapshot guard
  rejects `ground_truth`/`gt_*` keys, and the only GT reader is the offline
  evaluation script.
