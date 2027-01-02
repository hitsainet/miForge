"""FR-016.57 (WR-48, D34; 016 FTASKS 31.6): a capability claim reports at least three sessions.

Every filled phase-acceptance record (``0xcc/reviews/016_P*_acceptance*.md``,
``0xcc/reviews/016_phase*_acceptance*.md`` and ``0xcc/reviews/018_acceptance.md``) is read; each
section that starts with a ``capability:`` line must cite at least three distinct WSP run ids and
carry ``median``, ``range`` and ``selection rule`` lines. A claim with fewer is written
``anecdote:``. The checker is also run against fixtures, so it is seen to fail (the controls).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
REVIEWS = ROOT / "0xcc" / "reviews"
TEMPLATES = REVIEWS / "templates"
PATTERNS = ("016_P*_acceptance*.md", "016_phase*_acceptance*.md", "018_acceptance.md")
RUN_ID = re.compile(r"\bwsp_[0-9a-f]{12}\b")
START = re.compile(r"^\W*capability:", re.I | re.M)
END = re.compile(r"^(#{1,6} |\W*capability:|\W*anecdote:)", re.I)
NEEDS = ("median", "range", "selection rule")


def records() -> list[Path]:
    return sorted({p for pattern in PATTERNS for p in REVIEWS.glob(pattern)})


def sections(text: str) -> list[str]:
    out: list[str] = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not START.match(line):
            continue
        body = [line]
        for following in lines[i + 1 :]:
            if END.match(following):
                break
            body.append(following)
        out.append("\n".join(body))
    return out


def problems(text: str) -> list[str]:
    found: list[str] = []
    for section in sections(text):
        head = section.splitlines()[0].strip()
        runs = set(RUN_ID.findall(section))
        if len(runs) < 3:
            found.append(f"{head!r}: {len(runs)} run id(s), at least 3 needed")
        lower = section.lower()
        found += [f"{head!r}: no {need!r} line" for need in NEEDS if f"{need}:" not in lower]
    return found


@pytest.mark.parametrize("path", records(), ids=lambda p: p.name)
def test_every_capability_claim_cites_three_sessions(path: Path) -> None:
    assert problems(path.read_text(encoding="utf-8")) == []


GOOD = """## Results
capability: the editor repairs the truncated probe
- runs: wsp_0123456789ab, wsp_0123456789ac, wsp_0123456789ad
- median: +4.1 pp
- range: +2.0 to +6.3 pp
- selection rule: the median run is shown
"""


def test_a_claim_with_three_sessions_and_every_line_passes() -> None:
    assert problems(GOOD) == []


def test_a_claim_with_two_run_ids_fails() -> None:
    assert problems(GOOD.replace(", wsp_0123456789ad", "")) == [
        "'capability: the editor repairs the truncated probe': 2 run id(s), at least 3 needed"
    ]


def test_a_claim_without_its_selection_rule_fails() -> None:
    text = GOOD.replace("- selection rule: the median run is shown\n", "")
    assert problems(text) == [
        "'capability: the editor repairs the truncated probe': no 'selection rule' line"
    ]


def test_an_anecdote_is_not_a_claim() -> None:
    assert problems(GOOD.replace("capability:", "anecdote:")) == []


@pytest.mark.parametrize(
    "name", ["016_phase4_acceptance_template.md", "016_phase5_acceptance_template.md"]
)
def test_the_templates_carry_the_capability_line(name: str) -> None:
    if not (ROOT / "0xcc").is_dir():
        # The public mirror (hitsainet/miForge) is exported without 0xcc/; only there is the whole
        # folder absent. A template missing from a tree that HAS 0xcc/ still fails below.
        pytest.skip("0xcc/ is not part of the public mirror")
    text = (TEMPLATES / name).read_text(encoding="utf-8")
    assert (
        "capability:" in text and "selection rule:" in text and "test_capability_claims.py" in text
    )
