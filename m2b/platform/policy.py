"""Policy protocol and decision envelope."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .action import RobotAction, ActionResult
from .observation import ObservationBundle


@dataclass(frozen=True)
class PolicyDecision:
    action: RobotAction
    reason: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.as_dict(),
            "reason": self.reason,
            "diagnostics": dict(self.diagnostics),
        }


@runtime_checkable
class ScanPolicy(Protocol):
    """A policy chooses one action; it never touches Isaac Sim objects."""

    name: str

    def reset(self, task: dict[str, Any] | None = None) -> None: ...

    def act(self, observation: ObservationBundle) -> PolicyDecision: ...

    def update(self, action_result: ActionResult) -> None: ...
