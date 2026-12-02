"""``GET /api/v1/wsp/runs?caller_ref=`` keeps only the runs whose start body carried it (debt plan
item 5, operator "go" 2026-11-29; miWorkbench W-5 reads it).

The runs are queued through the real start path (``runs.prepare_start`` and ``runs.create_run``,
which store the body's ``caller_ref`` beside it) and listed through the production app's route.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.integration.wsp.test_dispatch import World, build_world
from tests.integration.wsp.test_run_cause import _client
from wsp import runs
from wsp.settings import get_wsp_settings


@pytest.fixture()
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    built = build_world(tmp_path, monkeypatch)
    yield built
    built.engine.dispose()
    get_wsp_settings.cache_clear()


def _queue(world: World, caller_ref: str | None) -> str:
    body = {**world.body, "endpoint_id": "ep-local", "kind": "repair"}
    if caller_ref is not None:
        body["caller_ref"] = caller_ref
    with world.factory() as session:
        prepared = runs.prepare_start(session, body, "operator")
        run = runs.create_run(session, prepared, approval_id=None)
        session.commit()
        return str(run.run_id)


def test_the_list_keeps_only_the_runs_that_carried_the_caller_ref(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    mine = [_queue(world, "w5-batch-1"), _queue(world, "w5-batch-1")]
    other = _queue(world, "w5-batch-2")
    none = _queue(world, None)
    client = _client(world, monkeypatch)
    every = {r["run_id"] for r in client.get("/api/v1/wsp/runs").json()["runs"]}
    assert set(mine) | {other, none} <= every
    answer = client.get("/api/v1/wsp/runs", params={"caller_ref": "w5-batch-1"})
    assert answer.status_code == 200, answer.text
    rows = answer.json()["runs"]
    assert sorted(r["run_id"] for r in rows) == sorted(mine)
    assert {r["caller_ref"] for r in rows} == {"w5-batch-1"}
    assert client.get("/api/v1/wsp/runs", params={"caller_ref": "nobody"}).json()["runs"] == []


def test_an_empty_or_too_long_caller_ref_is_refused(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(world, monkeypatch)
    for bad in ("", "x" * 129):
        assert client.get("/api/v1/wsp/runs", params={"caller_ref": bad}).status_code == 422


def test_the_match_is_exact_never_a_prefix_a_substring_or_another_case(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review of train CL (2026-11-29, finding CLR-1): the test above uses caller_refs that differ
    in their tail only, so a ``contains``, prefix or case-blind filter passed it."""
    exact = _queue(world, "w5")
    for other in ("w5-batch-1", "xw5", "W5"):
        _queue(world, other)
    client = _client(world, monkeypatch)
    rows = client.get("/api/v1/wsp/runs", params={"caller_ref": "w5"}).json()["runs"]
    assert [r["run_id"] for r in rows] == [exact]
    for absent in ("w5-batch", "5"):
        assert client.get("/api/v1/wsp/runs", params={"caller_ref": absent}).json()["runs"] == []
