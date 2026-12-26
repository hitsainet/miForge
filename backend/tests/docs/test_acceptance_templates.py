"""FR-016.66 (WR-68): the phase-4 acceptance template carries the no-LM closed-form comparison row,
and the phase-5 template the LoRA or fine-tune comparison row (016 FTASKS 32.4).

Until FR-016.57's ``test_capability_claims.py`` (FTASKS 31.6) reads the filled records, this test
pins the templates the records are copied from. Control: remove a row (red).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
TEMPLATES = ROOT / "0xcc" / "reviews" / "templates"

ROWS = {
    "016_phase4_acceptance_template.md": "no-LM closed-form comparison",
    "016_phase5_acceptance_template.md": "LoRA or fine-tune comparison",
}


def _rows(text: str) -> set[str]:
    return {m.group(1).strip() for m in re.finditer(r"^\|\s*([^|]+?)\s*\|", text, re.M)}


@pytest.mark.parametrize(("name", "row"), sorted(ROWS.items()))
def test_the_acceptance_template_carries_the_comparison_row(name: str, row: str) -> None:
    if not (ROOT / "0xcc").is_dir():
        # The public mirror is exported without 0xcc/; only there is the whole folder absent.
        pytest.skip("0xcc/ is not part of the public mirror")
    path = TEMPLATES / name
    assert path.is_file(), f"{path} is missing"
    assert row in _rows(path.read_text(encoding="utf-8")), f"{name} has no '{row}' row"
