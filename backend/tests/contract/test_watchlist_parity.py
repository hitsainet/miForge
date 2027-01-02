"""FR-027.10 parity: miForge's watchlist scorer and the inference server's live watch kernel give
the same scores on the owner's golden-activation cases (jlens-handoff-cases.json), per position
and per window, at the suite tolerance. Cross-repo: the kernel is loaded from the sibling
checkout's file (no import of the sibling's package); absent, this skips loudly, and under a
require switch it fails (tests/support/siblings.py)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from tests.support import siblings
from training.watchlist.score import definition, score_case

REPO = Path(__file__).resolve().parents[3]
DATA = json.loads((REPO / "docs" / "schemas" / "jlens-handoff-cases.json").read_text())
CASES = DATA["scoring_cases"]
KERNEL = Path("miserver") / "services" / "jlens_watch_kernel.py"
#: The owner's tolerance, from the cases file itself.
RTOL, ATOL = float(DATA["golden_relative_tolerance"]), float(DATA["golden_absolute_floor"])


def _kernel():
    located = siblings.locate(siblings.MISERVER)
    path = located.path / KERNEL
    if not path.is_file():
        siblings.absent(f"the inference server's watch kernel is not at {path}")
    spec = importlib.util.spec_from_file_location("_sibling_watch_kernel", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCORED = list(CASES)


def test_there_are_cases_to_compare() -> None:
    assert len(SCORED) >= 2


@pytest.mark.parametrize("case", SCORED, ids=[c.get("name", str(i)) for i, c in enumerate(SCORED)])
def test_the_two_scorers_agree(case) -> None:
    kernel = _kernel()
    ours = score_case(case)
    theirs = kernel.score_case(case, definition(str(case["definition_id"])))
    torch.testing.assert_close(ours["per_position"], theirs["per_position"], rtol=RTOL, atol=ATOL)
    assert set(ours["windows"]) == set(theirs["windows"])
    for name, value in ours["windows"].items():
        other = theirs["windows"][name]
        if value is None or other is None:
            assert value is None and other is None, name
        else:
            torch.testing.assert_close(value, other, rtol=RTOL, atol=ATOL)
