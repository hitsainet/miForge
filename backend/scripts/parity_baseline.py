"""Regenerate the UI/MCP parity baseline from the guard (ENH-014 PW0 Q-C1 a, Q-C2 a).

    PYTHONPATH=backend/src:backend python backend/scripts/parity_baseline.py          # print
    PYTHONPATH=backend/src:backend python backend/scripts/parity_baseline.py --write  # shrink
    PYTHONPATH=backend/src:backend python backend/scripts/parity_baseline.py --seal   # re-seal

The rows are every write route, field and side the guard finds missing and no exemption covers.
Each row's ``source`` comes from :data:`SOURCES` (the sweep's miForge row, or a ruling recorded in
the train's review record); a missing side with no source is refused, so nothing is baselined
silently (Q-C2 a).

``--write`` rewrites ``baseline.json`` and refuses to ADD a row the sealed origin does not hold:
a baseline only shrinks. ``--seal`` rewrites the origin too and the pinned sha256 and count in
``backend/tests/unit/parity/test_ui_mcp_parity.py``, in one visible diff (the PW0 commit, or an
operator-approved re-seal).
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

from tests.support.parity import guard
from tests.support.parity.records import EXEMPTIONS

TEST = Path(__file__).resolve().parents[1] / "tests" / "unit" / "parity" / "test_ui_mcp_parity.py"
ABOUT = (
    "ENH-014 PW0 baseline: write routes, fields and sides with a gap today. It only shrinks: "
    "regenerate with backend/scripts/parity_baseline.py --write."
)
ORIGIN_ABOUT = (
    "ENH-014 PW0 sealed origin of the baseline. Its sha256 and row count are pinned in "
    "backend/tests/unit/parity/test_ui_mcp_parity.py; the baseline must stay a subset of it."
)

#: (METHOD, path) -> source, from reviews/2026-11-29_ui-mcp-parity-sweep.md §miForge, and the
#: rulings of this train (PW4-Gn, recorded in 0xcc/reviews/train_pw4_2026-11-30.md).
SOURCES: dict[tuple[str, str], str] = {
    ("POST", "/api/v1/chains"): "sweep 6",
    ("POST", "/api/v1/chains/{}/stop"): "sweep 7",
    ("DELETE", "/api/v1/pack-drafts/{}"): "sweep 9",
    ("POST", "/api/v1/packs"): "sweep 15; PW4-G2",
    ("DELETE", "/api/v1/packs/{}/versions/{}"): "sweep 17",
    ("POST", "/api/v1/packs/{}/versions/{}/clone"): "sweep 18",
    ("POST", "/api/v1/parts/import"): "sweep 19",
    ("POST", "/api/v1/parts/validate"): "sweep 22",
    ("POST", "/api/v1/parts/{}/purge"): "sweep 24; PW4-G3",
    ("POST", "/api/v1/providers/{}/check"): "sweep 26",
    ("POST", "/api/v1/runs"): "sweep 27",
    ("POST", "/api/v1/runs/{}/cancel"): "sweep 33",
    ("POST", "/api/v1/runs/{}/checkpoints"): "sweep 34",
    ("POST", "/api/v1/runs/{}/checkpoints/{}/branch"): "sweep 35",
    ("POST", "/api/v1/runs/{}/checkpoints/{}/verify"): "sweep 36",
    ("POST", "/api/v1/runs/{}/evaluate"): "sweep 39",
    ("POST", "/api/v1/runs/{}/purge"): "sweep 40; PW4-G3",
    ("POST", "/api/v1/selectors/evaluate"): "sweep 42; PW4-G2",
    ("POST", "/api/v1/signal-sources/preflight"): "sweep 45",
    ("POST", "/api/v1/wsp/patches/stack"): "sweep 55",
    ("POST", "/api/v1/wsp/patches/verify"): "sweep 56",
    ("POST", "/api/v1/wsp/programs/{}/rerun"): "sweep 57",
    ("POST", "/api/v1/wsp/runs"): "sweep 58",
    ("POST", "/api/v1/wsp/runs/validate"): "sweep 59",
    ("POST", "/api/v1/wsp/runs/{}/cancel"): "sweep 60",
    ("POST", "/api/v1/wsp/runs/{}/replay"): "sweep 61",
    ("POST", "/api/v1/wsp/weight-ops/inspect"): "sweep 62",
}
WAVE = "PW4"


def computed_rows() -> list[guard.Row]:
    report = guard.compute(rows=[])
    exempt = {r.entry for r in EXEMPTIONS}
    rows, unsourced = [], []
    for entry in sorted(report.missing, key=str):
        method, path, field, side = entry
        if entry in exempt or (method, path, None, side) in exempt:
            continue
        source = SOURCES.get((method, path))
        if source is None:
            unsourced.append(entry)
            continue
        rows.append(guard.Row(method, path, field, side, WAVE, source))
    if unsourced:
        raise SystemExit(
            "missing sides with no source (a guard defect, a new gap since the sweep, or a sweep "
            f"error: rule on each and add it to SOURCES): {unsourced}"
        )
    return rows


def seal(text: str) -> None:
    guard.ORIGIN.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    count = len(guard.read_rows(text))
    source = TEST.read_text("utf-8")
    source = re.sub(r'ORIGIN_SHA256 = "[0-9a-f]{64}"', f'ORIGIN_SHA256 = "{digest}"', source)
    source = re.sub(r"ORIGIN_ROWS = \d+", f"ORIGIN_ROWS = {count}", source)
    TEST.write_text(source, encoding="utf-8")
    print(f"sealed {count} rows, sha256 {digest}")


def main(argv: list[str]) -> int:
    rows = computed_rows()
    text = guard.render_rows(rows, ABOUT)
    if "--seal" in argv:
        guard.BASELINE.write_text(text, encoding="utf-8")
        seal(guard.render_rows(rows, ORIGIN_ABOUT))
        return 0
    if "--write" in argv:
        origin = {r.entry for r in guard.baseline_rows(guard.ORIGIN)}
        added = [r.entry for r in rows if r.entry not in origin]
        if added:
            print(f"refused: rows the sealed origin does not hold: {added}", file=sys.stderr)
            return 1
        guard.BASELINE.write_text(text, encoding="utf-8")
        print(f"wrote {len(rows)} rows")
        return 0
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
