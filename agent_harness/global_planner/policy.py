"""Global Reconstruction Policy (M4-2.3B).

Subclasses the verified DeepSeek adapter (`RealVLMPolicy`) and changes only three
things:

1. the system prompt comes from a versioned markdown file
   (`agent_harness/prompts/global_reconstruction_v1.md`) instead of a literal;
2. the model must return a ``GlobalPlanningIntentV1`` object (not a raw
   ScanDecision), which is compiled into a legal ``ScanDecisionV2``;
3. the audit record keeps the intent, the compile report and the tool-usage
   summary, so an episode can be replayed and inspected.

HTTP transport, retries, image rendering, tool-call loop, key handling and the
audit directory layout are inherited unchanged.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import replace
from typing import Any, Mapping, Sequence

from .compiler import CompileResult, IntentCompileError, compile_intent
from .contracts import GlobalPlanningIntentV1, INTENT_SCHEMA_VERSION, PROMPT_VERSION
from .orchestrator import summarize_tool_usage
from ..decisions import ScanDecisionV2, control_field_hits
from ..vlm_live import PROJECT_ROOT, RealVLMConfig, RealVLMPolicy, StaleSnapshotError

PROMPT_PATH = PROJECT_ROOT / "agent_harness" / "prompts" / "global_reconstruction_v6.md"


def load_global_prompt(path: pathlib.Path | None = None) -> str:
    target = pathlib.Path(path or PROMPT_PATH)
    if not target.is_file():
        raise FileNotFoundError(f"global reconstruction prompt not found: {target}")
    return target.read_text(encoding="utf-8")


class GlobalReconstructionPolicy(RealVLMPolicy):
    """VLM policy whose output is a grounded global intent, compiled to a decision."""

    def __init__(
        self,
        config: RealVLMConfig | None = None,
        *,
        prompt_path: pathlib.Path | None = None,
        strict_compile: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(config or RealVLMConfig(name="global_vlm"), **kwargs)
        self.system_prompt = load_global_prompt(prompt_path)
        self.prompt_version = PROMPT_VERSION
        self.intent_schema_version = INTENT_SCHEMA_VERSION
        self.strict_compile = bool(strict_compile)
        self.last_intent: GlobalPlanningIntentV1 | None = None
        self.last_compile: CompileResult | None = None
        self.intent_errors: list[str] = []

    # --------------------------------------------------------------- prompt
    def _messages(self, snapshot, ctx, registry, *, images) -> list[dict[str, Any]]:
        text = self._context_text(snapshot, ctx)
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        # M5 P1-2: same freshness gate as the parent.  Only images rendered for
        # this turn/snapshot may travel with this prompt.
        for item in self._image_payloads_for_turn(snapshot, ctx):
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{item['b64']}"},
                }
            )
        self._pending_tools = registry.as_openai_tools() if self.config.enable_tools else None
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": content},
        ]

    def _context_text(self, snapshot: Mapping[str, Any], ctx: Mapping[str, Any]) -> str:
        """Parent context JSON + world/multires extras + output contract reminder."""

        text = super()._context_text(snapshot, ctx)
        try:
            base = json.loads(text)
        except Exception:  # noqa: BLE001 - keep the parent text if it is not JSON
            base = {"context_text": text}
        target = snapshot.get("target_map") or {}
        evidence = snapshot.get("reconstruction_evidence") or {}
        base["multires"] = target.get("multires") or {
            "available": False,
            "reason": "multires not enabled / not recorded in this snapshot",
        }
        base["quality_evidence"] = {
            "observation_quality": (evidence.get("observation_quality") or {}),
            "reliability_memory": (evidence.get("reliability_memory") or {}),
            "caution": "reliability score is bookkeeping, not a calibrated error probability",
        }
        base["output_contract"] = {
            "type": "GlobalPlanningIntentV1",
            "schema_version": INTENT_SCHEMA_VERSION,
            "must_include_evidence_refs_for_every_gap": True,
            "must_copy_snapshot_id": (snapshot.get("metadata") or {}).get("snapshot_id"),
            "forbidden": ["joint angles", "wheel speeds", "trajectories", "torque"],
        }
        return json.dumps(base, ensure_ascii=False, sort_keys=True, default=str)

    # --------------------------------------------------------------- parsing
    def _parse(
        self,
        payload: Mapping[str, Any],
        snapshot: Mapping[str, Any],
        step: int,
        meta: Mapping[str, Any],
    ) -> ScanDecisionV2:
        body = dict(payload)
        # Models sometimes wrap the JSON in a response_format echo such as
        # {"type": "json_object", "content": {...}}. Unwrap benign wrappers
        # before the contract check; never invent fields.
        for _ in range(3):
            if isinstance(body.get("intent_id"), str) or isinstance(body.get("assessment"), Mapping):
                break
            inner = None
            for key in ("content", "intent", "decision", "data", "result"):
                candidate = body.get(key)
                if isinstance(candidate, Mapping):
                    inner = candidate
                    break
            if inner is None:
                break
            body = dict(inner)
        # Control-field screening happens on the raw payload: from_dict would
        # silently drop unknown keys and let a control command through.
        root = dict(body)
        if isinstance(root.get("intent"), Mapping):
            root = dict(root["intent"])
        hits = control_field_hits(root)
        if hits:
            if self.audit_dir is not None:
                self.audit_dir.joinpath("control_field_rejected.json").write_text(
                    json.dumps({"hits": hits, "payload": root}, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8",
                )
            raise ValueError("global intent carries forbidden control fields: " + ", ".join(hits))

        planned_id = self._planned_decision_id or f"int_decision_s{step:03d}"
        intent_payload = dict(root)
        intent_payload.setdefault("snapshot_id", str(meta.get("snapshot_id", "")))
        intent_payload["intent_id"] = f"intent_{planned_id}"
        intent_payload["agent_name"] = self.name
        try:
            intent = GlobalPlanningIntentV1.from_dict(intent_payload)
        except Exception as exc:  # noqa: BLE001 - report, then let the loop fallback
            self.intent_errors.append(f"intent_parse: {type(exc).__name__}: {exc}")
            if self.audit_dir is not None:
                self.audit_dir.joinpath("intent_invalid.json").write_text(
                    json.dumps({"error": str(exc), "payload": intent_payload}, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8",
                )
            raise

        if str(intent.snapshot_id) != str(meta.get("snapshot_id", "")):
            raise StaleSnapshotError(
                f"intent snapshot {intent.snapshot_id!r} != live {meta.get('snapshot_id')!r}"
            )

        if self.audit_dir is not None:
            self.audit_dir.joinpath("global_intent.json").write_text(
                json.dumps(intent.as_dict(), ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )

        compile_result = compile_intent(
            intent,
            snapshot,
            decision_id=planned_id,
            agent_name=self.name,
            strict=self.strict_compile,
        )
        if self.audit_dir is not None:
            self.audit_dir.joinpath("compile_report.json").write_text(
                json.dumps(compile_result.report, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
        self.last_intent = intent
        self.last_compile = compile_result
        return compile_result.decision

    # ------------------------------------------------------------------ run
    def decide(self, snapshot: Mapping[str, Any]) -> ScanDecisionV2:
        decision = super().decide(snapshot)
        if self.last_audit is not None:
            self.last_audit["global_intent"] = (
                self.last_intent.as_dict() if self.last_intent is not None else None
            )
            self.last_audit["compile"] = (
                self.last_compile.report if self.last_compile is not None else None
            )
            self.last_audit["prompt_version"] = self.prompt_version
            registry = getattr(self, "_last_registry", None)
            self.last_audit["tool_usage"] = summarize_tool_usage(registry, snapshot=snapshot)
        return decision


def make_global_policy(
    *,
    model: str = "deepseek-flash",
    base_url: str = "https://api.deepseek.com",
    thinking_level: str = "off",
    enable_tools: bool = True,
    enable_multimodal: bool = True,
    output_dir: str | None = None,
    strict_compile: bool = True,
    **kwargs: Any,
) -> GlobalReconstructionPolicy:
    config = RealVLMConfig(
        model=model,
        base_url=base_url,
        thinking_level=thinking_level,
        enable_tools=enable_tools,
        enable_multimodal=enable_multimodal,
        output_dir=output_dir,
        name="global_vlm",
        max_tool_rounds=3,
        max_images=5,
    )
    return GlobalReconstructionPolicy(config, strict_compile=strict_compile, **kwargs)


