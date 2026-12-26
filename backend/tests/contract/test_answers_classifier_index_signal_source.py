"""CHECKPOINT-INDEX-SIGNAL-SOURCE-NULLABLE (operator, Sean McIntyre, 2026-12-25; option A).

Live 2026-12-25, ``forge_list_all_checkpoints`` refused its whole answer because a saved base (024
11.2) has a null ``signal_source``. The operator admitted ONE widening as additive: in
``miforge-answers-v1.json``, ``$defs.CheckpointIndexRow.properties.signal_source`` going from
``string`` to ``anyOf[string, null]``. These tests pin that the row admits exactly that, and that
removing it makes the same change breaking again (so the writer refuses it).

The pairs are built from the committed answers document: ``old`` is it with the field put back to
its pre-change ``{title, type: string}``, so the pair is the real one, byte for byte elsewhere.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from schemas import answers_contract
from schemas import contract_tools as tools

REPO = Path(__file__).resolve().parents[3]
CURRENT = REPO / "docs" / "schemas" / "miforge-answers-v1.json"
ROW = tools.INDEX_SIGNAL_SOURCE_NULLABLE
BEFORE = {"title": "Signal Source", "type": "string"}
NULLABLE = {
    "anyOf": [{"type": "string"}, {"type": "null"}],
    "title": "Signal Source",
}


def _current() -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(CURRENT.read_text(encoding="utf-8"))
    return doc


def _with(doc: dict[str, Any], definition: str, field: str, schema: Any) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    out["$defs"][definition]["properties"][field] = copy.deepcopy(schema)
    return out


def _rows(old: dict[str, Any], new: dict[str, Any]) -> set[tuple[str, bool]]:
    return {(c.row, c.breaking) for c in tools.classify(old, new)}


def _breaking(old: dict[str, Any], new: dict[str, Any]) -> list[tools.Change]:
    return tools.breaking(tools.classify(old, new))


def test_the_committed_document_carries_the_widened_field() -> None:
    field = _current()["$defs"]["CheckpointIndexRow"]["properties"]["signal_source"]
    assert field["anyOf"] == [{"type": "string"}, {"type": "null"}]


def test_the_real_pair_is_additive_under_the_row() -> None:
    new = _current()
    old = _with(new, "CheckpointIndexRow", "signal_source", BEFORE)
    rows = _rows(old, new)
    assert (ROW, False) in rows, rows
    assert not _breaking(old, new)


def test_removing_the_row_makes_the_real_pair_breaking(monkeypatch: pytest.MonkeyPatch) -> None:
    new = _current()
    old = _with(new, "CheckpointIndexRow", "signal_source", BEFORE)
    monkeypatch.setattr(tools, "ADDITIVE_ROWS", tools.ADDITIVE_ROWS - {ROW})
    assert [str(c) for c in _breaking(old, new)] == [f"{tools.INDEX_SIGNAL_SOURCE_PATH}: {ROW}"]


def test_the_writer_refuses_the_change_without_the_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The writer itself: the pre-change document committed, the row gone, the build refused."""
    new = _current()
    old = _with(new, "CheckpointIndexRow", "signal_source", BEFORE)
    target = tmp_path / "miforge-answers-v1.json"
    target.write_text(json.dumps(old), encoding="utf-8")
    monkeypatch.setattr(tools, "ADDITIVE_ROWS", tools.ADDITIVE_ROWS - {ROW})
    with pytest.raises(answers_contract.BreakingAnswerChange, match="signal_source"):
        answers_contract.write(path=target)


@pytest.mark.parametrize(
    ("definition", "field"),
    [
        ("CheckpointIndexRow", "base_model"),
        ("CheckpointIndexRow", "domain_state"),
        ("CheckpointLineageNode", "base_model"),
    ],
)
def test_the_same_widening_on_any_other_field_is_breaking(definition: str, field: str) -> None:
    current = _current()
    if field not in current["$defs"][definition]["properties"]:
        pytest.skip(f"{definition}.{field} is not in the document")
    before = current["$defs"][definition]["properties"][field]
    if set(before) - {"title", "description"} != {"type"} or before["type"] != "string":
        pytest.skip(f"{definition}.{field} is not a plain string")
    widened = {**{k: v for k, v in before.items() if k != "type"}, **NULLABLE}
    new = _with(current, definition, field, widened)
    assert _breaking(current, new), _rows(current, new)
    assert (ROW, False) not in _rows(current, new)


@pytest.mark.parametrize(
    "shape",
    [
        {"title": "Signal Source", "type": "integer"},
        {"title": "Signal Source", "anyOf": [{"type": "string"}, {"type": "integer"}]},
        {"title": "Signal Source", "anyOf": [{"type": "null"}, {"type": "string"}]},
        {"title": "Signal Source", "anyOf": [{"type": "string", "minLength": 1}, {"type": "null"}]},
        {"title": "Signal Source", "type": ["string", "null"]},
        {"title": "Signal Source"},
    ],
    ids=["retyped", "string-or-int", "reordered", "constrained", "type-list", "untyped"],
)
def test_any_other_change_at_the_path_is_breaking(shape: dict[str, Any]) -> None:
    current = _current()
    old = _with(current, "CheckpointIndexRow", "signal_source", BEFORE)
    new = _with(current, "CheckpointIndexRow", "signal_source", shape)
    assert _breaking(old, new), _rows(old, new)
    assert (ROW, False) not in _rows(old, new)


def test_the_row_does_not_widen_a_field_that_was_already_nullable() -> None:
    """The row is for string -> string-or-null only: from int it stays breaking."""
    current = _current()
    old = _with(current, "CheckpointIndexRow", "signal_source", {"type": "integer"})
    new = _with(
        current,
        "CheckpointIndexRow",
        "signal_source",
        {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    )
    assert _breaking(old, new)


def test_the_same_widening_in_another_document_is_breaking() -> None:
    current = _current()
    other = copy.deepcopy(current)
    other["$id"] = "https://hitsai.net/schemas/miserver-answers-v1.json"
    old = _with(other, "CheckpointIndexRow", "signal_source", BEFORE)
    new = _with(other, "CheckpointIndexRow", "signal_source", NULLABLE)
    assert _breaking(old, new), _rows(old, new)
