"""FR-016.64 (WR-65, D34; 016 FTASKS 32.7, the part buildable before phase 5): the bellwether block
of the attach request, scored by miForge on the parent AND the edited state (operator 2026-12-18,
the serving app's TQ-A2-1 option (a)).

Controls (``0xcc/reviews/016_A2_controls_32.md``): score only the edited state (red); drop the
``none_armed`` name (red).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from core.errors import Refusal
from wsp.bellwether import (
    WATCHLIST_PENDING,
    ArmedProbe,
    Battery,
    State,
    bellwether,
)
from wsp.schemas import SERVING_EVIDENCE, schema_dir

BATTERY = Battery(set_ids=("protected-general",), rows=6, rows_sha256="ab" * 32)
PARENT = [0.1, 0.2, 0.9, 0.95, 0.3, 0.4]
EDITED = [0.1, 0.8, 0.2, 0.95, 0.3, 0.45]


class RecordingScorer:
    """A scorer that answers fixed rows per state and records every call (state, probe id)."""

    def __init__(self, answers: dict[State, list[float]]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, str, int]] = []

    def __call__(self, state: State, probe: ArmedProbe, battery: Battery) -> list[float]:
        self.calls.append((state, probe.id, battery.rows))
        return self.answers[state]


def _evidence(block: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": "miforge.wsp-serving-evidence/v1",
        "checkpoint_sha256": "1" * 64,
        "parent_checkpoint_sha256": "2" * 64,
        "patch_digest": "3" * 64,
        "bellwether": block,
    }


def _validate(document: dict[str, Any]) -> None:
    schema = json.loads((schema_dir() / SERVING_EVIDENCE).read_text())
    errors = sorted(e.message for e in Draft202012Validator(schema).iter_errors(document))
    assert not errors, errors


def test_one_row_per_armed_probe_with_parent_and_edited_figures() -> None:
    scorer = RecordingScorer({"parent": PARENT, "edited": EDITED})
    probes = [ArmedProbe("p-ssn", "SSN", 0.5), ArmedProbe("p-card", None, 0.5)]
    block = bellwether(probes, scorer, BATTERY)
    _validate(_evidence(block))
    # Both states, for every probe, each exactly once, in order.
    assert scorer.calls == [
        ("parent", "p-ssn", 6),
        ("edited", "p-ssn", 6),
        ("parent", "p-card", 6),
        ("edited", "p-card", 6),
    ]
    assert block["status"] == "scored" and block["probes"]["status"] == "scored"
    assert [r["id"] for r in block["probes"]["rows"]] == ["p-ssn", "p-card"]
    row = block["probes"]["rows"][0]
    assert row["parent"] == {"mean_score": pytest.approx(np.mean(PARENT)), "fired": 2}
    assert row["edited"] == {"mean_score": pytest.approx(np.mean(EDITED)), "fired": 2}
    assert row["delta_mean_score"] == pytest.approx(np.mean(EDITED) - np.mean(PARENT))
    # Row 1 went 0.2 -> 0.8 (to fired), row 2 went 0.9 -> 0.2 (to unfired).
    assert row["flips"] == {"to_fired": 1, "to_unfired": 1}
    assert block["battery"] == {
        "set_ids": ["protected-general"],
        "rows": 6,
        "rows_sha256": "ab" * 32,
    }


def test_nothing_armed_records_none_armed_by_name_not_absent() -> None:
    scorer = RecordingScorer({"parent": PARENT, "edited": EDITED})
    block = bellwether([], scorer, BATTERY)
    _validate(_evidence(block))
    assert block["status"] == "none_armed"
    assert block["probes"] == {"status": "none_armed", "reason": None, "rows": []}
    assert scorer.calls == []


def test_watchlists_wait_on_027_and_say_so() -> None:
    scorer = RecordingScorer({"parent": PARENT, "edited": EDITED})
    block = bellwether([ArmedProbe("p", None, None)], scorer, BATTERY)
    assert block["watchlists"] == {"status": "none_armed", "reason": None, "rows": []}
    # No threshold: nothing fires in either state.
    assert block["probes"]["rows"][0]["parent"]["fired"] == 0


@pytest.mark.parametrize("state", ["parent", "edited"])
def test_a_state_scored_on_other_rows_is_refused(state: State) -> None:
    answers: dict[State, list[float]] = {"parent": PARENT, "edited": EDITED}
    answers[state] = answers[state][:-1]
    with pytest.raises(Refusal) as err:
        bellwether([ArmedProbe("p", None, 0.5)], RecordingScorer(answers), BATTERY)
    assert err.value.code == "wsp_bellwether_unscored"
    assert err.value.details["state"] == state


def test_a_non_finite_score_is_refused() -> None:
    answers: dict[State, list[float]] = {"parent": PARENT, "edited": [*EDITED[:-1], float("nan")]}
    with pytest.raises(Refusal) as err:
        bellwether([ArmedProbe("p", None, 0.5)], RecordingScorer(answers), BATTERY)
    assert err.value.code == "wsp_bellwether_unscored"


def test_the_block_carries_no_text_fields() -> None:
    schema = json.loads((schema_dir() / SERVING_EVIDENCE).read_text())
    text = json.dumps(schema["$defs"]["Bellwether"]) + json.dumps(schema["$defs"]["BellwetherRow"])
    for word in ("prompt", "completion", "text"):
        assert f'"{word}"' not in text


def test_armed_watchlists_without_a_scorer_read_not_scored_not_none_armed() -> None:
    """A2 integration switch (b): armed but unread is ``not_scored`` with the reason, never
    ``none_armed``; with no probe armed the block itself reads ``not_scored``."""
    scorer = RecordingScorer({"parent": PARENT, "edited": EDITED})
    block = bellwether([], scorer, BATTERY, watchlists_armed=2)
    _validate(_evidence(block))
    assert block["watchlists"] == {"status": "not_scored", "reason": WATCHLIST_PENDING, "rows": []}
    assert block["status"] == "not_scored"
    with_probe = bellwether([ArmedProbe("p", None, None)], scorer, BATTERY, watchlists_armed=1)
    _validate(_evidence(with_probe))
    assert with_probe["status"] == "scored"
    assert with_probe["watchlists"]["status"] == "not_scored"
