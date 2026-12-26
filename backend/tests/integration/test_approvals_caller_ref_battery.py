"""The approvals ``caller_ref`` match in the query (train F-4, CLR-5), held to the former Python
predicate by an independent battery (train F-4 review, 2026-11-30).

The builder's parity test (``test_approvals_caller_ref.py``) is the builder's own choice of
payloads. This one is the reviewer's, chosen where SQL JSON functions and Python disagree:
string escapes as the engine decodes them, non-BMP characters (stored by ``json.dumps`` as
surrogate-pair escapes), Unicode normal forms, a key stored twice (only reachable as raw text),
keys that look like JSON paths, objects nested deeper than one level, arrays, numbers and
booleans that look like the probe, ``null``, and strings whose content is JSON.

**The oracle is what the former code saw:** the former predicate applied to each row's
``payload`` as the ORM reads it back from this engine (SQLite under the default, PostgreSQL
under ``MIFORGE_TEST_DATABASE_URL``). A raw payload with a key stored twice is held apart: it is
exact on PostgreSQL and a recorded divergence on SQLite (finding F4R-1).
"""

from __future__ import annotations

import json
from typing import Any

import pytest
import sqlalchemy as sa

from models.approval import Approval
from services import approval_service
from tests.support.approval_world import World


def _carried_before_f4(payload: Any, caller_ref: str) -> bool:
    """``approval_service.carries_caller_ref`` as it stood at ``c3484a74`` (train CL), verbatim."""
    if not isinstance(payload, dict):
        return False
    if payload.get("caller_ref") == caller_ref:
        return True
    return any(
        isinstance(value, dict) and value.get("caller_ref") == caller_ref
        for value in payload.values()
    )


NFC_E = "\u00e9"
NFD_E = "e\u0301"
GRIN = "\U0001f600"  # outside the Basic Multilingual Plane: json.dumps writes \\ud83d\\ude00
FRAKTUR_U = "\U0001d518"

#: Stored through ``create_pending``, as the gate stores them.
STORED: list[Any] = [
    {"caller_ref": 'a"b'},
    {"body": {"caller_ref": "a\\b"}},
    {"caller_ref": "a/b"},
    {"caller_ref": "line\nbreak\ttab\u0001ctl"},
    {"caller_ref": GRIN},
    {"body": {"caller_ref": f"r-{FRAKTUR_U}-{GRIN}"}},
    {"caller_ref": f"caf{NFC_E}"},
    {"body": {"caller_ref": f"caf{NFD_E}"}},
    {"caller_ref": "\ud55c"},  # a precomposed Hangul syllable
    {"body": {"caller_ref": "\u1112\u1161\u11ab"}},  # the same syllable, decomposed
    {"caller_ref": "5"},
    {"caller_ref": 5},
    {"caller_ref": 5.0},
    {"body": {"caller_ref": "05"}},
    {"caller_ref": 12345678901234567890},
    {"caller_ref": None},
    {"body": {"caller_ref": None}},
    {"body": None},
    {"caller_ref": False},
    {"body": {"caller_ref": "true"}},
    {"body": '{"caller_ref": "x"}'},
    {"caller_ref": '{"caller_ref": "x"}'},
    {"a": {"b": {"c": {"caller_ref": "x"}}}},
    {"a": {"b": {"caller_ref": "x"}}},
    {"caller_ref": ["x"]},
    {"body": [["x"]]},
    {"body": {"caller_ref": [{"caller_ref": "x"}]}},
    {"body": [{"caller_ref": "x"}], "other": {"caller_ref": "y"}},
    {"a.b": {"caller_ref": "x"}},
    {"$": {"caller_ref": "x"}},
    {"": {"caller_ref": "x"}},
    {"caller_ref ": "x"},
    {'"caller_ref"': "x"},
    {"$.caller_ref": "x"},
    {"caller_ref": "x", "body": {"caller_ref": "y"}, "more": {"caller_ref": "z"}},
    {"caller_ref": "' OR '1'='1"},
    {"body": {"caller_ref": "x'); DELETE FROM mf_approvals; --"}},
    {"caller_ref": ":caller_ref"},
    {"caller_ref": ""},
    {"caller_ref": "Stra\u00dfe"},
    {"caller_ref": "\u0131"},  # dotless i
    {"caller_ref": "x" * 128},
    # Review finding F4R-3: a value differing from a probe only by case, by padding or by its
    # normal form, at the TOP level as well as in a body (a case-blind or padding-blind top-level
    # comparison passed every earlier case: mutations A4, A5, A6, A10).
    {"caller_ref": "CaseTop"},
    {"body": {"caller_ref": "CaseBody"}},
    {"caller_ref": "pad "},
    {"body": {"caller_ref": "bpad "}},
    {"caller_ref": " lead"},
    {"caller_ref": f"top{NFD_E}"},
]

#: Stored as raw JSON text (SQLite) or ``jsonb`` (PostgreSQL), bypassing ``json.dumps``: the
#: forms only another writer could produce. A key stored twice: ``json.loads`` and ``jsonb`` both
#: keep the LAST occurrence.
RAW: list[str] = [
    '{"caller_ref": "\\u0077\\u0035-escaped"}',
    '{"caller_ref": "\\ud83d\\ude00-raw"}',
    '{"caller_ref": "esc\\/solidus"}',
    '{"body": {"caller_ref": "\\"quoted\\""}}',
    '["x", {"caller_ref": "x"}]',
    '"x"',
    "5",
    "true",
    "null",
    "[]",
]

#: A key stored twice. ``json.loads`` and ``jsonb`` keep the LAST occurrence; SQLite's
#: ``json_extract`` reads the first and ``json_each`` walks both (finding F4R-1). No miForge writer
#: can store one: ``create_pending`` is the only writer of ``payload`` and stores
#: ``json.dumps`` of a dict. PostgreSQL is exact; SQLite is recorded, not matched.
RAW_DUPLICATES: list[str] = [
    '{"caller_ref": "dup-first", "caller_ref": "dup-last"}',
    '{"body": {"caller_ref": "mdup-first", "caller_ref": "mdup-last"}}',
    '{"body": {"caller_ref": "bdup-first"}, "body": {"caller_ref": "bdup-last"}}',
    '{"body": {"caller_ref": "mix"}, "body": "not an object"}',
]
DUPLICATE_PROBES = [
    "dup-first",
    "dup-last",
    "mdup-first",
    "mdup-last",
    "bdup-first",
    "bdup-last",
    "mix",
]

PROBES: list[str] = [
    'a"b',
    "a\\b",
    "a\\\\b",
    "a/b",
    "line\nbreak\ttab\u0001ctl",
    GRIN,
    "\\ud83d\\ude00",
    f"r-{FRAKTUR_U}-{GRIN}",
    f"caf{NFC_E}",
    f"caf{NFD_E}",
    "\ud55c",
    "\u1112\u1161\u11ab",
    "5",
    "5.0",
    "05",
    "12345678901234567890",
    "null",
    "None",
    "false",
    "true",
    "x",
    "y",
    "z",
    '{"caller_ref": "x"}',
    '["x"]',
    "' OR '1'='1",
    "x'); DELETE FROM mf_approvals; --",
    ":caller_ref",
    "",
    "Stra\u00dfe",
    "STRASSE",
    "\u0131",
    "i",
    "x" * 128,
    "CaseTop",
    "casetop",
    "CASETOP",
    "CaseBody",
    "casebody",
    "pad ",
    "pad",
    "bpad ",
    "bpad",
    " lead",
    "lead",
    f"top{NFD_E}",
    f"top{NFC_E}",
    "w5-escaped",
    f"{GRIN}-raw",
    "esc/solidus",
    '"quoted"',
]


def _store(world: World, payload: Any) -> str:
    with world.session() as session:
        approval = approval_service.create_pending(
            session,
            action="wsp_session",
            executor_key="api.v1.endpoints.wsp_runs.start_run",
            payload={"placeholder": True},
            requested_by="agent:review",
            summary={"route": "POST /api/v1/wsp/runs"},
        )
        approval.payload = payload
        session.commit()
        return str(approval.id)


def _store_raw(world: World, raw: str) -> str:
    approval_id = _store(world, {"placeholder": True})
    with world.engine.begin() as conn:
        if conn.dialect.name == "postgresql":
            sql = "UPDATE mf_approvals SET payload = CAST(:raw AS jsonb) WHERE id = :id"
        else:
            sql = "UPDATE mf_approvals SET payload = :raw WHERE id = :id"
        conn.execute(sa.text(sql), {"raw": raw, "id": approval_id})
    return approval_id


def _read_back(world: World, ids: list[str]) -> dict[str, Any]:
    """Each row's payload as the ORM reads it back: the value the former code tested."""
    with world.session() as session:
        rows = session.scalars(sa.select(Approval).where(Approval.id.in_(ids))).all()
        return {str(row.id): row.payload for row in rows}


@pytest.fixture
def stored(world: World) -> dict[str, Any]:
    return _read_back(
        world, [_store(world, p) for p in STORED] + [_store_raw(world, r) for r in RAW]
    )


def _agrees(world: World, stored: dict[str, Any], probe: str) -> None:
    want = sorted(i for i, v in stored.items() if _carried_before_f4(v, probe))
    with world.session() as session:
        got = sorted(
            str(a.id)
            for a in approval_service.listing(session, caller_ref=probe, limit=500)
            if str(a.id) in stored
        )
    assert got == want, (probe, [stored[i] for i in got], [stored[i] for i in want])


def test_the_battery_reaches_both_sides(stored: dict[str, Any]) -> None:
    """Not vacuous: the oracle keeps some rows for some probes and none for others, the
    non-BMP and both normal forms among the kept, and the raw escapes decoded."""
    kept = {p: [i for i, v in stored.items() if _carried_before_f4(v, p)] for p in PROBES}
    assert sum(1 for v in kept.values() if v) >= 25, kept
    assert sum(1 for v in kept.values() if not v) >= 8, kept
    assert kept[GRIN] and kept[f"caf{NFC_E}"] and kept[f"caf{NFD_E}"]
    assert kept["w5-escaped"] and kept[f"{GRIN}-raw"] and kept["esc/solidus"]
    assert len(kept[f"caf{NFC_E}"]) == len(kept[f"caf{NFD_E}"]) == 1
    for near in ("casetop", "CASETOP", "casebody", "pad", "bpad", "lead", f"top{NFC_E}"):
        assert not kept[near], near
    for exact in ("CaseTop", "CaseBody", "pad ", "bpad ", " lead", f"top{NFD_E}"):
        assert len(kept[exact]) == 1, exact


@pytest.mark.parametrize("probe", PROBES, ids=[f"p{i}" for i in range(len(PROBES))])
def test_the_query_agrees_with_the_former_predicate(
    world: World, stored: dict[str, Any], probe: str
) -> None:
    _agrees(world, stored, probe)


def test_a_key_stored_twice_counts_as_its_last_occurrence(
    world: World, request: pytest.FixtureRequest
) -> None:
    """F4R-1: exact on PostgreSQL (``jsonb`` keeps the last key, as ``json.loads`` does). On
    SQLite it is a known divergence (strict xfail, so a fix or an engine change is noticed);
    unreachable, since no miForge writer can store a key twice (see ``RAW_DUPLICATES``)."""
    if world.engine.dialect.name == "sqlite":
        request.applymarker(pytest.mark.xfail(strict=True, reason="F4R-1, SQLite reads the first"))
    stored = _read_back(world, [_store_raw(world, r) for r in RAW_DUPLICATES])
    assert sorted(json.dumps(v, sort_keys=True) for v in stored.values()) == sorted(
        json.dumps(json.loads(r), sort_keys=True) for r in RAW_DUPLICATES
    ), "the stored rows read back as json.loads reads them"
    for probe in DUPLICATE_PROBES:
        _agrees(world, stored, probe)


def test_the_caller_ref_never_changes_the_statement(world: World) -> None:
    """The value is a bound parameter: the compiled statement is the same text for every probe,
    and the value appears in it nowhere."""
    with world.session() as session:
        dialect = session.get_bind().dialect
    texts = set()
    for probe in PROBES:
        clause = approval_service.caller_ref_match(dialect.name, probe)
        compiled = clause.compile(dialect=dialect)
        assert list(compiled.params) == ["caller_ref"]
        assert compiled.params["caller_ref"] == probe
        texts.add(str(compiled))
        if len(probe) > 3:
            assert probe not in str(compiled)
    assert len(texts) == 1, texts


def test_a_hostile_caller_ref_through_the_route_matches_only_itself(world: World) -> None:
    """Through ``GET /api/v1/approvals``: SQL text as a caller_ref finds the one approval that
    carries that text and leaves the table intact."""
    hostile = "x'); DELETE FROM mf_approvals; --"
    mine = _store(world, {"body": {"caller_ref": hostile}})
    others = [_store(world, {"body": {"caller_ref": f"o-{i}"}}) for i in range(3)]
    answer = world.client.get("/api/v1/approvals", params={"caller_ref": hostile})
    assert answer.status_code == 200, answer.text
    assert [a["approval_id"] for a in answer.json()["approvals"]] == [mine]
    every = {a["approval_id"] for a in world.approvals()}
    assert {mine, *others} <= every


def test_the_stored_non_bmp_text_is_escaped(world: World) -> None:
    """The premise of the non-BMP rows on SQLite: ``json.dumps`` stores them as surrogate-pair
    escapes, so the SQL decodes the pair rather than comparing bytes it was given."""
    approval_id = _store(world, {"caller_ref": GRIN})
    with world.engine.connect() as conn:
        if conn.dialect.name != "sqlite":
            pytest.skip("PostgreSQL stores jsonb, not text; the parity rows cover it")
        raw = conn.execute(
            sa.text("SELECT payload FROM mf_approvals WHERE id = :id"), {"id": approval_id}
        ).scalar_one()
    assert "\\ud83d\\ude00" in raw and json.loads(raw) == {"caller_ref": GRIN}


@pytest.mark.parametrize("dialect", ["mysql", "mssql", "oracle", "", "SQLite"])
def test_an_engine_with_no_form_is_refused_never_matched_another_way(dialect: str) -> None:
    """Review finding F4R-4 (mutation A7 survived): the refusal of an engine with no
    ``CALLER_REF_MATCH`` form was untested, so a fallback that matched every row (a caller
    handed every approval) passed. The forms are exactly the two engines miForge runs on."""
    assert set(approval_service.CALLER_REF_MATCH) == {"postgresql", "sqlite"}
    with pytest.raises(RuntimeError, match="no caller_ref match"):
        approval_service.caller_ref_match(dialect, "w5")
