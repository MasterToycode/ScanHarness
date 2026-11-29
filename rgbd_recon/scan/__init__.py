"""Interactive scan control for the M2-A.2 GUI scanner.

The state machine is pure Python (no Isaac Sim imports) so the transition table
can be tested on any interpreter; ``scripts/run_s3_scan_gui.py`` supplies the
robot, camera and file output.
"""

from .state import (
    MOVING_STATES,
    PAUSABLE_STATES,
    TERMINAL_STATES,
    InvalidTransition,
    ScanState,
    ScanStateMachine,
)

__all__ = [
    "MOVING_STATES",
    "PAUSABLE_STATES",
    "TERMINAL_STATES",
    "InvalidTransition",
    "ScanState",
    "ScanStateMachine",
]
