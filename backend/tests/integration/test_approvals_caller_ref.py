"""``GET /api/v1/approvals?caller_ref=`` keeps only the approvals whose stored request carries it
(debt plan item 5, operator "go" 2026-11-29; miWorkbench W-5 reads it).

The rows are stored by ``approval_service.create_pending``, the gate's own store, with payloads
shaped as the gate stores them (``{param: value}``, a JSON body under its parameter's name), and
listed through the production app's route.
"""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa

from models.approval import Approval
from services import approval_service
from tests.support.approval_world import World


def _store(world: World, payload: dict[str, Any]) -> str:
    with world.session() as session:
        approval = approval_service.create_pending(
            session,
            action="wsp_session",
            executor_key="api.v1.endpoints.wsp_runs.start_run",
            payload=payload,
            requested_by="agent:w5",
            summary={"route": "POST /api/v1/wsp/runs"},
        )
        return str(approval.id)


def _ids(world: World, **params: Any) -> list[str]:
    answer = world.client.get("/api/v1/approvals", params=params)
    assert answer.status_code == 200, answer.text
    return [a["approval_id"] for a in answer.json()["approvals"]]


def test_the_list_keeps_only_the_approvals_whose_request_carries_the_caller_ref(
    world: World,
) -> None:
    in_body = _store(world, {"body": {"kind": "repair", "caller_ref": "w5-batch-1"}})
    top = _store(world, {"caller_ref": "w5-batch-1"})
    other = _store(world, {"body": {"kind": "repair", "caller_ref": "w5-batch-2"}})
    none = _store(world, {"body": {"kind": "repair"}})
    assert {in_body, top, other, none} <= set(_ids(world))
    assert sorted(_ids(world, caller_ref="w5-batch-1")) == sorted([in_body, top])
    assert _ids(world, caller_ref="w5-batch-2") == [other]
    assert _ids(world, caller_ref="nobody") == []


def test_the_limit_counts_matches_newest_first(world: World) -> None:
    older = _store(world, {"body": {"caller_ref": "w5"}})
    _store(world, {"body": {"caller_ref": "elsewhere"}})
    newer = _store(world, {"body": {"caller_ref": "w5"}})
    assert _ids(world, caller_ref="w5", limit=1) == [newer]
    assert _ids(world, caller_ref="w5", limit=5) == [newer, older]


def test_the_status_filter_and_the_caller_ref_combine(world: World) -> None:
    pending = _store(world, {"body": {"caller_ref": "w5"}})
    assert _ids(world, caller_ref="w5", status="pending") == [pending]
    assert _ids(world, caller_ref="w5", status="executed") == []


def test_the_match_is_exact_never_a_prefix_a_substring_or_another_case(world: World) -> None:
    """Review of train CL (2026-11-29, finding CLR-1): every caller_ref in the tests above differs
    from the others in its tail, so a substring, prefix or case-blind match passed them all and
    would hand one caller another's approvals."""
    exact = _store(world, {"body": {"caller_ref": "w5"}})
    top = _store(world, {"caller_ref": "w5"})
    _store(world, {"body": {"caller_ref": "w5-batch-1"}})
    _store(world, {"caller_ref": "xw5"})
    _store(world, {"body": {"caller_ref": "W5"}})
    _store(world, {"body": {"nested": {"caller_ref": "w5"}}})
    assert sorted(_ids(world, caller_ref="w5")) == sorted([exact, top])
    assert _ids(world, caller_ref="w5-batch") == []
    assert _ids(world, caller_ref="5") == []


# ------------------------------------------------- the match in the query (train F-4, CLR-5)


def _carried_before_f4(payload: Any, caller_ref: str) -> bool:
    """The Python predicate ``listing`` ran over every row until train F-4 (CLR-5), kept here as
    the oracle the query must agree with."""
    if not isinstance(payload, dict):
        return False
    if payload.get("caller_ref") == caller_ref:
        return True
    return any(
        isinstance(value, dict) and value.get("caller_ref") == caller_ref
        for value in payload.values()
    )


#: Payloads a JSON match can get wrong where the predicate does not: a number, a boolean, a null,
#: an array or an object where a string is expected; an object whose text is the probe; a match
#: nested too deep or inside an array; a payload that is not an object; LIKE wildcards, quotes and
#: a backslash; another case, a trailing space, another Unicode normal form; another key.
PAYLOADS: list[Any] = [
    {"caller_ref": "w5"},
    {"body": {"caller_ref": "w5"}},
    {"caller_ref": "w5", "body": {"caller_ref": "w6"}},
    {"caller_ref": {"caller_ref": "w5"}},
    {"caller_ref": 5},
    {"body": {"caller_ref": 5}},
    {"body": {"caller_ref": True}},
    {"caller_ref": None},
    {"body": {"caller_ref": ["w5"]}},
    {"caller_ref": ["w5"]},
    {"body": {"caller_ref": {"x": 1}}},
    {"body": [{"caller_ref": "w5"}]},
    {"body": "w5"},
    {"a": {"b": {"caller_ref": "w5"}}},
    {"body": {"caller_ref": 'it\'s "q" \\ %_'}},
    {"body": {"caller_ref": "W5"}},
    {"body": {"caller_ref": "w5 "}},
    {"body": {"caller_ref": "wé5"}},
    {"body": {"Caller_ref": "w5"}},
    ["w5", {"caller_ref": "w5"}],
    "w5",
    {},
]

PROBES = [
    "w5",
    "w6",
    "5",
    "1",
    "true",
    "null",
    '{"x": 1}',
    '{"x":1}',
    '["w5"]',
    '{"caller_ref": "w5"}',
    'it\'s "q" \\ %_',
    "%",
    "_",
    "wé5",
    "wé5",
    "w5 ",
    "",
]


def test_the_query_matches_exactly_what_the_python_predicate_did(world: World) -> None:
    """Every probe against every payload, through ``listing`` on this engine (SQLite here,
    PostgreSQL under ``MIFORGE_TEST_DATABASE_URL``): the rows the query returns are exactly
    the ones the former predicate kept, newest first."""
    payloads = {_store(world, payload): payload for payload in PAYLOADS}  # type: ignore[arg-type]
    newest_first = list(reversed(payloads))
    with world.session() as session:
        for probe in PROBES:
            got = [a.id for a in approval_service.listing(session, caller_ref=probe, limit=500)]
            want = [i for i in newest_first if _carried_before_f4(payloads[i], probe)]
            assert sorted(got) == sorted(want), (probe, got, want)
    assert any(_carried_before_f4(p, "w5") for p in PAYLOADS), "the battery matches nothing"


def test_the_match_is_made_in_the_query(world: World) -> None:
    """CLR-5's point: the rows that do not carry the caller_ref are never loaded. With 40 other
    approvals stored, listing two matches loads two rows."""
    for i in range(40):
        _store(world, {"body": {"caller_ref": f"other-{i}"}})
    mine = [_store(world, {"body": {"caller_ref": "w5"}}) for _ in range(2)]
    loaded: list[str] = []

    def count(target: Any, _context: Any) -> None:
        loaded.append(str(target.id))

    sa.event.listen(Approval, "load", count)
    try:
        with world.session() as session:
            got = [a.id for a in approval_service.listing(session, caller_ref="w5", limit=10)]
    finally:
        sa.event.remove(Approval, "load", count)
    assert sorted(got) == sorted(mine)
    assert sorted(loaded) == sorted(mine), f"{len(loaded)} rows loaded for 2 matches"
