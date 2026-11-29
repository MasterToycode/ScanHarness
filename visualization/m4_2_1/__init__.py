"""M4-2.1 offline visualisation package.

Renders the six M4-2 final surface clouds against the lifted aircraft GT mesh:
five fixed views, three GT overlays, two directed error heatmaps and the
six-group metric summaries.  GT is read here only; nothing in this package is
imported by the online stack.
"""

from .data import (
    DEFAULT_EVAL,
    DEFAULT_GT,
    DEFAULT_OUT,
    GROUPS,
    Group,
    select_groups,
)

__all__ = [
    "DEFAULT_EVAL",
    "DEFAULT_GT",
    "DEFAULT_OUT",
    "GROUPS",
    "Group",
    "select_groups",
]
