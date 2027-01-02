"""The E1 label every labelled answer carries (ENH-018, feature 028; FTDD section 5).

Kept apart from ``services/rerun_list.py`` so an answer builder can import it without the list's
dependencies (the WSP models, the merge table, the dtype gate).
"""

from __future__ import annotations

from core.thresholds import MATH_FIX_VERSION


def computed_before_label(math_fix_version: str | None) -> str | None:
    """``"computed before enh018-028"`` for a row with no label; null for a labelled row."""
    if math_fix_version is not None:
        return None
    return f"computed before {MATH_FIX_VERSION}"


__all__ = ["computed_before_label"]
