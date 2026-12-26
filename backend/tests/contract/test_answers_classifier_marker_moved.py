"""APPROVAL-MARKER-MOVED-TO-NEW-ACTION (operator, Sean McIntyre, 2026-12-25; option A).

Saving a base model (``POST /api/v1/checkpoints/save-base``, ``forge_save_base_checkpoint``) uses no
card, yet it filed ``gpu_start``. The operator chose to move it to a new action, ``base_save``,
under ``miforge-answers-v1`` with one listed classifier row (miServer carries the same row,
``miserver/api/schemas/contract_tools.py``). A route's ``x-approval-action`` moving from X to Y is
additive only when Y is new, Y's result form holds every member X's form held for the route, and
X's form keeps them (``answers_contract.FORMER_ACTIONS``), so an approval row filed under X before
still validates. Everything else about a marker change stays breaking.

The pairs here are synthetic (each negative is one side of the line) plus the real one: the
committed document against itself with the marker and the ``base_save`` forms put back.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from schemas import answers_contract
from schemas import contract_tools as tools

REPO = Path(__file__).resolve().parents[3]
CURRENT = REPO / "docs" / "schemas" / "miforge-answers-v1.json"
ROUTE = "POST /api/v1/checkpoints/save-base"
ROW = tools.MARKER_MOVED_TO_NEW_ACTION
MARKER = f"responses.{ROUTE}.x-approval-action"
APPROVAL_DEFS = ("ApprovalViewDoc", "ApproveBatchResult")
H = "#/$defs/{}__history"


def _union_form(action: str, *names: str) -> dict[str, Any]:
    members: list[Any] = [{"$ref": H.format(n)} for n in names] + [{"type": "null"}]
    return {
        "if": {"properties": {"action": {"const": action}}, "required": ["action"]},
        "then": {"properties": {"result": {"anyOf": members}}},
    }


def _doc(
    marker: str = "gpu_start",
    forms: list[Any] | None = None,
    batch: list[Any] | None = None,
) -> dict[str, Any]:
    defs: dict[str, Any] = {
        "Pending": {"type": "object", "properties": {"approval_id": {"type": "string"}}},
        "Saved": {"type": "object", "properties": {"id": {"type": "string"}}},
        "Saved__history": {"type": "object", "properties": {"id": {"type": "string"}}},
        "Run__history": {"type": "object", "properties": {"run": {"type": "string"}}},
        "PendingOrSaved": {"anyOf": [{"$ref": "#/$defs/Pending"}, {"$ref": "#/$defs/Saved"}]},
        "Read": {
            "type": "object",
            "properties": {"action": {"type": "string"}, "result": {}},
            "allOf": forms if forms is not None else [_union_form("gpu_start", "Saved", "Run")],
        },
    }
    if batch is not None:
        defs["Batch"] = {"type": "object", "properties": {"action": {}}, "allOf": batch}
    return {
        "responses": {
            "POST /save": {"202": {"$ref": "#/$defs/PendingOrSaved"}, "x-approval-action": marker}
        },
        "excluded": {},
        "$defs": defs,
    }


TAKEN_OVER = [_union_form("gpu_start", "Saved", "Run"), _union_form("base_save", "Saved")]
SYNTH = "responses.POST /save.x-approval-action"


def _rows(old: dict[str, Any], new: dict[str, Any]) -> set[tuple[str, str, bool]]:
    return {(c.path, c.row, c.breaking) for c in tools.classify(old, new)}


def test_the_row_is_additive_and_named_as_miservers() -> None:
    assert ROW == "approval marker moved to a new action"
    assert ROW in tools.ADDITIVE_ROWS


def test_a_marker_moved_to_a_new_action_that_takes_over_the_result_is_additive() -> None:
    old, new = _doc(), _doc("base_save", TAKEN_OVER)
    rows = _rows(old, new)
    assert (SYNTH, ROW, False) in rows
    assert ("$defs.Read.allOf[1]", tools.CONDITIONAL_FORM_ADDED, False) in rows
    assert not tools.breaking(tools.classify(old, new))


def test_every_approval_definition_must_take_over() -> None:
    old = _doc(batch=[_union_form("gpu_start", "Saved", "Run")])
    assert not tools.breaking(tools.classify(old, _doc("base_save", TAKEN_OVER, list(TAKEN_OVER))))
    half = _doc("base_save", TAKEN_OVER, batch=[_union_form("gpu_start", "Saved", "Run")])
    assert (SYNTH, tools.UNLISTED, True) in _rows(old, half)


def test_a_marker_moved_to_an_action_the_old_document_named_is_breaking() -> None:
    old = _doc(forms=[_union_form("gpu_start", "Saved", "Run"), _union_form("delete", "Run")])
    new = _doc(
        "delete", [_union_form("gpu_start", "Saved", "Run"), _union_form("delete", "Run", "Saved")]
    )
    assert (SYNTH, tools.UNLISTED, True) in _rows(old, new)


def test_a_marker_moved_without_the_result_takeover_is_breaking() -> None:
    other = _doc(
        "base_save", [_union_form("gpu_start", "Saved", "Run"), _union_form("base_save", "Run")]
    )
    assert (SYNTH, tools.UNLISTED, True) in _rows(_doc(), other)
    bare = _doc("base_save", [_union_form("gpu_start", "Saved", "Run")])
    assert (SYNTH, tools.UNLISTED, True) in _rows(_doc(), bare)


def test_the_old_action_losing_the_routes_member_is_breaking() -> None:
    new = _doc("base_save", [_union_form("gpu_start", "Run"), _union_form("base_save", "Saved")])
    assert (SYNTH, tools.UNLISTED, True) in _rows(_doc(), new)


def test_a_move_when_the_old_action_held_nothing_for_the_route_is_breaking() -> None:
    old = _doc(forms=[_union_form("gpu_start", "Run")])
    new = _doc("base_save", [_union_form("gpu_start", "Run"), _union_form("base_save", "Run")])
    assert (SYNTH, tools.UNLISTED, True) in _rows(old, new)


def test_a_marker_removed_stays_breaking_even_beside_a_new_form() -> None:
    new = _doc("base_save", TAKEN_OVER)
    del new["responses"]["POST /save"]["x-approval-action"]
    assert (SYNTH, tools.UNLISTED, True) in _rows(_doc(), new)


# -- the real pair: miforge-answers-v1, revision 41 ------------------------------------------------


def _current() -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(CURRENT.read_text(encoding="utf-8"))
    return doc


def _before(doc: dict[str, Any]) -> dict[str, Any]:
    """The committed document as it was before the move: the marker back on gpu_start and the
    base_save forms gone."""
    out = copy.deepcopy(doc)
    out["responses"][ROUTE]["x-approval-action"] = "gpu_start"
    for name in APPROVAL_DEFS:
        out["$defs"][name]["allOf"] = [
            m
            for m in out["$defs"][name]["allOf"]
            if m["if"]["properties"]["action"]["const"] != "base_save"
        ]
    return out


def _form_of(doc: dict[str, Any], name: str, action: str) -> list[Any]:
    for member in doc["$defs"][name]["allOf"]:
        if member["if"]["properties"]["action"]["const"] == action:
            union: list[Any] = member["then"]["properties"]["result"]["anyOf"]
            return union
    raise AssertionError(f"{name} has no {action} form")


def test_the_committed_route_files_base_save_and_both_forms_hold_its_result() -> None:
    doc = _current()
    assert doc["responses"][ROUTE]["x-approval-action"] == "base_save"
    member = {"$ref": "#/$defs/CheckpointSaveBaseAnswer__history"}
    for name in APPROVAL_DEFS:
        assert member in _form_of(doc, name, "base_save"), name
        assert member in _form_of(doc, name, "gpu_start"), name


def test_the_real_pair_is_additive_under_the_row() -> None:
    new = _current()
    old = _before(new)
    rows = {(c.path, c.row, c.breaking) for c in tools.classify(old, new)}
    assert (MARKER, ROW, False) in rows, rows
    assert not tools.breaking(tools.classify(old, new))


def test_removing_the_row_makes_the_real_pair_breaking(monkeypatch: pytest.MonkeyPatch) -> None:
    new = _current()
    old = _before(new)
    monkeypatch.setattr(tools, "ADDITIVE_ROWS", tools.ADDITIVE_ROWS - {ROW})
    assert [str(c) for c in tools.breaking(tools.classify(old, new))] == [f"{MARKER}: {ROW}"]


def test_the_writer_refuses_the_move_without_the_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "miforge-answers-v1.json"
    target.write_text(json.dumps(_before(_current())), encoding="utf-8")
    monkeypatch.setattr(tools, "ADDITIVE_ROWS", tools.ADDITIVE_ROWS - {ROW})
    with pytest.raises(answers_contract.BreakingAnswerChange, match="x-approval-action"):
        answers_contract.write(path=target)


def test_the_former_action_is_declared_for_the_route() -> None:
    assert answers_contract.FORMER_ACTIONS == {ROUTE: ("gpu_start",)}


# -- old rows: an executed gpu_start save-base approval still validates ----------------------------

SAVE_BASE_RESULT = {
    "job_id": "sbj_0123456789ab",
    "save_status": "queued",
    "queued": True,
    "deduplicated": False,
    "already_saved": False,
    "source": "/data/models/m",
    "source_kind": "local_directory",
    "param_count": 1,
}


def _result_ok(action: str, result: Any, definition: str) -> bool:
    doc = tools.strict_form(_current())
    schema = {"allOf": doc["$defs"][definition]["allOf"], "$defs": doc["$defs"]}
    return Draft202012Validator(schema).is_valid({"action": action, "result": result})


@pytest.mark.parametrize("definition", APPROVAL_DEFS)
def test_an_old_gpu_start_save_base_row_still_validates(definition: str) -> None:
    assert _result_ok("gpu_start", SAVE_BASE_RESULT, definition)
    assert _result_ok("base_save", SAVE_BASE_RESULT, definition)
    # Non-vacuity: an action whose form never held the save-base answer refuses it.
    assert not _result_ok("reindex", SAVE_BASE_RESULT, definition)
