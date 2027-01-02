"""Review 034-M (2026-12-27; FR-034.5, D30): a replay, a rerun and a hand-written submission
queue a run without ``prepare_start``, so each re-checks that its bundle's kind is still open and
that one evaluation fits the held-out head budget. Before the fix all three queued a run on a kind
the operator had turned off.

Controls (recorded in ``0xcc/reviews/034M_review_2026-12-27.md``): delete each
``_derived_kind_open`` call -> that entry point's test is red; delete either check inside
``_derived_kind_open`` -> its tests are red.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa

from core.errors import Refusal, refuse
from tests.integration.wsp.test_direct_submission_and_rescore import PROGRAM, _session
from tests.integration.wsp.test_direct_submission_and_rescore import world as world
from tests.integration.wsp.test_dispatch import World
from wsp import runs


def _runs(world: World) -> int:
    with world.engine.connect() as conn:
        return int(conn.execute(sa.text("SELECT COUNT(*) FROM mf_wsp_runs")).scalar_one())


def _calls(world: World, run_id: str, sha: str, settings: Any) -> dict[str, Any]:
    return {
        "replay": lambda s: runs.create_replay(s, run_id, "operator", settings),
        "rerun": lambda s: runs.create_rerun(s, sha, "practice_train", "operator", settings),
        "submission": lambda s: runs.prepare_submission(
            s,
            {"like_run_id": run_id, "program": PROGRAM, "support_set": {"kind": "practice_train"}},
            "operator",
            "person",
            settings,
        ),
    }


ENTRIES = ("replay", "rerun", "submission")


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_closed_kind_refuses_a_derived_run(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    run_id, _ = _session(world, tmp_path, mode="program", source=PROGRAM)
    sha = str(world.run(run_id)["program_sha256"])
    seen: list[str] = []

    def closed(bundle: dict[str, Any], _settings: Any) -> None:
        seen.append(str(bundle["bundle_kind"]))
        raise refuse("wsp_phase_not_enabled", "off")

    monkeypatch.setattr(runs, "check_kind_open", closed)
    before = _runs(world)
    with world.factory() as s, pytest.raises(Refusal) as caught:
        _calls(world, run_id, sha, world.settings)[entry](s)
    assert caught.value.code == "wsp_phase_not_enabled"
    assert seen == ["linear_probe"], "the check must see the base run's bundle, once"
    assert _runs(world) == before


@pytest.mark.parametrize("entry", ENTRIES)
def test_an_over_budget_derived_run_is_refused(world: World, tmp_path: Path, entry: str) -> None:
    run_id, _ = _session(world, tmp_path, mode="program", source=PROGRAM)
    sha = str(world.run(run_id)["program_sha256"])
    tight = world.settings.model_copy(update={"wsp_score_max_heads_per_set": 1})
    before = _runs(world)
    with world.factory() as s, pytest.raises(Refusal) as caught:
        _calls(world, run_id, sha, tight)[entry](s)
    assert caught.value.code == "wsp_heldout_head_budget_exceeded"
    assert _runs(world) == before


def test_a_derived_run_whose_bundle_is_not_stored_is_refused(world: World) -> None:
    """Review 034-B R6: the re-check fails closed. A base bundle that is not stored was waved
    through (``return``), so the kind and budget checks read nothing."""
    with world.factory() as s, pytest.raises(Refusal) as caught:
        runs._derived_kind_open(s, "0" * 64, world.settings)
    assert caught.value.code == "wsp_bundle_not_found"
    assert caught.value.details["bundle_sha256"] == "0" * 64
