"""The approval-gating classifier rows in miForge's copy (train PW4 review; ENH-014).

The operator accepted three rows on 2026-11-30, proposed by miServer's train PW1-S
(``miserver/api/schemas/contract_tools.py``), for every app's classifier copy, "each with a
producer test and a negative control":

- **"newly gated"** (ENH014-CLASSIFIER-GATING, about 12:30 AM ET): adding an ``x-approval-action``
  marker to a covered route is additive ONLY when its pending 202 is added in the same change;
- **"conditional form added"** (the same ruling): a new ``allOf`` member in an approval read is
  additive ONLY when it is keyed on an action value the old document never named;
- **"newly covered with its gate"** (ENH014-D10-ROW3, about 6:00 AM ET): a route moving from
  ``excluded`` to ``responses`` is additive ONLY when it arrives with its pending 202, and nothing
  else typed, in the same change.

miForge's writer names what a route answered before in its own terms (``answers_contract``): a
non-JSON media type stays a key of ``x-media-alternatives`` (miServer: ``x-variants``), and "no
body" a status under ``x-no-body``. So row 3 reads those, and its pairs live here rather than in
the shared ``answer_classifier_pairs.json``: that file is classified by miServer's ``origin/main``
too (``test_answers_contract_consumers.py``), whose classifier does not hold the rows until its
PW1 push, and whose row 3 reads ``x-variants``.

Each test pairs the row with its negative: the same change without the gate stays breaking. The
producer tests at the end build the change on miForge's own committed contract.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from api.agent_origin import APPROVAL_ACTIONS
from schemas import answers_contract
from schemas import contract_tools as tools

PENDING = {"$ref": "#/$defs/Pending"}
MOVED = "moved between responses and excluded"
GATING_ROWS = {tools.NEWLY_GATED, tools.CONDITIONAL_FORM_ADDED, tools.NEWLY_COVERED_WITH_GATE}


def _form(action: str, ref: str) -> dict[str, Any]:
    return {
        "if": {"properties": {"action": {"const": action}}, "required": ["action"]},
        "then": {"properties": {"result": {"$ref": f"#/$defs/{ref}"}}},
    }


def _doc() -> dict[str, Any]:
    return {
        "responses": {
            "DELETE /s/{}": {"200": {"$ref": "#/$defs/Deleted"}},
            "POST /m": {
                "200": {"$ref": "#/$defs/Deleted"},
                "202": PENDING,
                "x-approval-action": "gpu_start",
            },
        },
        "excluded": {
            "GET /e/{}": {"media_type": "application/octet-stream", "reason": "the bytes"},
            "POST /n/{}": {"media_type": None, "reason": "no body"},
        },
        "$defs": {
            "Deleted": {"type": "object", "properties": {"n": {"type": "integer"}}},
            "Pending": {"type": "object", "properties": {"approval_id": {"type": "string"}}},
            "Read": {
                "type": "object",
                "properties": {"action": {"type": "string"}, "result": {}},
                "allOf": [_form("gpu_start", "Deleted")],
            },
        },
    }


def _rows(old: dict[str, Any], new: dict[str, Any]) -> set[tuple[str, str, bool]]:
    return {(c.path, c.row, c.breaking) for c in tools.classify(old, new)}


def test_the_three_rows_are_additive_and_named_as_miservers() -> None:
    assert GATING_ROWS <= tools.ADDITIVE_ROWS
    assert tools.NEWLY_GATED == "newly gated"
    assert tools.CONDITIONAL_FORM_ADDED == "conditional form added"
    assert tools.NEWLY_COVERED_WITH_GATE == "newly covered with its gate"
    # The writer's own key for a no-body status (contract_tools cannot import the writer).
    assert tools.NO_BODY_KEY == answers_contract.NO_BODY


# -- row 1: newly gated ---------------------------------------------------------------------------


def test_a_route_that_becomes_gated_with_its_pending_202_is_additive() -> None:
    old, new = _doc(), _doc()
    new["responses"]["DELETE /s/{}"].update({"202": PENDING, "x-approval-action": "delete"})
    rows = _rows(old, new)
    assert rows == {
        ("responses.DELETE /s/{}.x-approval-action", "newly gated", False),
        ("responses.DELETE /s/{}.202", "new status code", False),
    }
    assert not tools.breaking(tools.classify(old, new))


@pytest.mark.parametrize(
    ("case", "entry"),
    [
        ("the marker without a 202", {"x-approval-action": "delete"}),
        ("a marker that is not a name", {"202": PENDING, "x-approval-action": ["delete"]}),
    ],
)
def test_the_marker_without_its_new_202_is_breaking(case: str, entry: dict[str, Any]) -> None:
    old, new = _doc(), _doc()
    new["responses"]["DELETE /s/{}"].update(entry)
    assert ("responses.DELETE /s/{}.x-approval-action", tools.UNLISTED, True) in _rows(old, new)


def test_the_marker_on_a_route_that_already_answered_202_is_breaking() -> None:
    """The 202 must be NEW in the same change: a route that already answered 202 (a cancel's
    accepted) and gains the marker turns that answer into a pending approval."""
    old, new = _doc(), _doc()
    old["responses"]["DELETE /s/{}"]["202"] = PENDING
    new["responses"]["DELETE /s/{}"].update({"202": PENDING, "x-approval-action": "delete"})
    assert ("responses.DELETE /s/{}.x-approval-action", tools.UNLISTED, True) in _rows(old, new)


def test_a_marker_changed_or_removed_is_breaking() -> None:
    old, new = _doc(), _doc()
    new["responses"]["POST /m"]["x-approval-action"] = "delete"
    assert ("responses.POST /m.x-approval-action", tools.UNLISTED, True) in _rows(old, new)
    gone = _doc()
    del gone["responses"]["POST /m"]["x-approval-action"]
    assert ("responses.POST /m.x-approval-action", tools.UNLISTED, True) in _rows(_doc(), gone)


# -- row 2: conditional form added ----------------------------------------------------------------


def test_a_new_actions_result_form_is_additive() -> None:
    old, new = _doc(), _doc()
    new["$defs"]["Read"]["allOf"].insert(0, _form("a_new_action", "Deleted"))
    assert _rows(old, new) == {("$defs.Read.allOf[0]", "conditional form added", False)}


def test_a_form_for_a_value_the_old_document_named_is_breaking() -> None:
    """``gpu_start`` is named in the old document (a marker): a form for it narrows results that
    could already exist."""
    old = _doc()
    old["$defs"]["Read"]["allOf"] = []
    new = copy.deepcopy(old)
    new["$defs"]["Read"]["allOf"] = [_form("gpu_start", "Deleted")]
    assert ("$defs.Read.allOf[0]", tools.UNLISTED, True) in _rows(old, new)


@pytest.mark.parametrize(
    ("case", "member"),
    [
        ("not a condition", {"required": ["result"]}),
        (
            "a condition with an else",
            {**_form("a_new_action", "Deleted"), "else": {"required": ["result"]}},
        ),
        (
            "a condition on two properties",
            {
                "if": {
                    "properties": {"action": {"const": "a_new_action"}, "n": {"const": "x"}},
                    "required": ["action", "n"],
                },
                "then": {},
            },
        ),
        (
            "a condition that does not require its property",
            {"if": {"properties": {"action": {"const": "a_new_action"}}}, "then": {}},
        ),
        # Review control CLS15: a ``required`` naming another property survived, because the
        # case above fails on the missing key first. Without its property required, the
        # condition also holds for an object that lacks it: it is no discriminator.
        (
            "a condition that requires another property",
            {
                "if": {"properties": {"action": {"const": "a_new_action"}}, "required": ["result"]},
                "then": {},
            },
        ),
        (
            "a condition on a non-string value",
            {
                "if": {"properties": {"action": {"const": 7}}, "required": ["action"]},
                "then": {},
            },
        ),
    ],
)
def test_an_added_member_of_another_shape_is_breaking(case: str, member: dict[str, Any]) -> None:
    old, new = _doc(), _doc()
    new["$defs"]["Read"]["allOf"].append(member)
    assert ("$defs.Read.allOf[1]", tools.UNLISTED, True) in _rows(old, new), case


def test_an_old_member_still_compares_and_a_dropped_one_is_breaking() -> None:
    old, new = _doc(), _doc()
    new["$defs"]["Read"]["allOf"] = [_form("gpu_start", "Pending"), _form("a_new", "Deleted")]
    rows = _rows(old, new)
    assert ("$defs.Read.allOf[0].then.properties.result.$ref", "retyped", True) in rows
    dropped = _doc()
    dropped["$defs"]["Read"]["allOf"] = [_form("x_one", "Deleted"), _form("x_two", "Deleted")]
    assert ("$defs.Read.allOf", tools.UNLISTED, True) in _rows(_doc(), dropped)


def test_an_added_form_is_followed_into_its_definitions() -> None:
    old, new = _doc(), _doc()
    new["$defs"]["Read"]["allOf"].append(_form("a_new_action", "Pending"))
    new["$defs"]["Pending"]["properties"]["approval_id"] = {"type": "integer"}
    rows = _rows(old, new)
    assert ("$defs.Read.allOf[1]", "conditional form added", False) in rows
    assert ("$defs.Pending.properties.approval_id.type", "retyped", True) in rows


# -- row 3: newly covered with its gate -----------------------------------------------------------


def _moved(key: str, entry: dict[str, Any], doc: dict[str, Any] | None = None) -> dict[str, Any]:
    new = copy.deepcopy(doc or _doc())
    del new["excluded"][key]
    new["responses"][key] = entry
    return new


def _binary_gated(**extra: Any) -> dict[str, Any]:
    """The entry miForge's writer emits for a bytes route that gains its gate: the marker, the
    pending 202, and the old media type kept as an alternative."""
    return {
        "202": PENDING,
        "x-approval-action": "delete",
        tools.MEDIA_ALTERNATIVES: {"application/octet-stream": "name = x"},
        **extra,
    }


def test_a_bytes_route_that_leaves_excluded_with_its_gate_is_additive() -> None:
    old, new = _doc(), _moved("GET /e/{}", _binary_gated())
    assert _rows(old, new) == {("responses.GET /e/{}", "newly covered with its gate", False)}


def test_a_no_body_route_that_leaves_excluded_with_its_gate_is_additive() -> None:
    entry = {"202": PENDING, "x-approval-action": "delete", tools.NO_BODY_KEY: ["204"]}
    old, new = _doc(), _moved("POST /n/{}", entry)
    assert _rows(old, new) == {("responses.POST /n/{}", "newly covered with its gate", False)}


@pytest.mark.parametrize(
    ("case", "key", "entry"),
    [
        # The negative pair the ruling names: the move WITHOUT its gate.
        (
            "no marker",
            "GET /e/{}",
            {"202": PENDING, tools.MEDIA_ALTERNATIVES: {"application/octet-stream": "r"}},
        ),
        (
            "no pending 202",
            "GET /e/{}",
            {
                "x-approval-action": "delete",
                tools.MEDIA_ALTERNATIVES: {"application/octet-stream": "r"},
            },
        ),
        # The gate with something else typed: a retyping, not a gate.
        ("a JSON 200 beside the 202", "GET /e/{}", _binary_gated(**{"200": PENDING})),
        # What the route answered before, no longer answered.
        (
            "the old media type dropped",
            "GET /e/{}",
            {"202": PENDING, "x-approval-action": "delete"},
        ),
        (
            "another media type",
            "GET /e/{}",
            {
                "202": PENDING,
                "x-approval-action": "delete",
                tools.MEDIA_ALTERNATIVES: {"text/csv": "r"},
            },
        ),
        (
            "miServer's key, not this writer's",
            "GET /e/{}",
            {
                "202": PENDING,
                "x-approval-action": "delete",
                "x-variants": {"application/octet-stream": "r"},
            },
        ),
        (
            "a no-body route with no no-body status",
            "POST /n/{}",
            {"202": PENDING, "x-approval-action": "delete"},
        ),
        (
            "a no-body route with an empty no-body list",
            "POST /n/{}",
            {"202": PENDING, "x-approval-action": "delete", tools.NO_BODY_KEY: []},
        ),
        (
            "a marker that is not a name",
            "GET /e/{}",
            _binary_gated(**{"x-approval-action": ["delete"]}),
        ),
    ],
)
def test_a_move_out_of_excluded_without_exactly_its_gate_stays_breaking(
    case: str, key: str, entry: dict[str, Any]
) -> None:
    old, new = _doc(), _moved(key, entry)
    assert (f"responses.{key}", MOVED, True) in _rows(old, new), case
    assert tools.breaking(tools.classify(old, new)), case


def test_a_json_attachment_never_arrives_with_a_gate() -> None:
    old = _doc()
    old["excluded"]["GET /e/{}"]["media_type"] = "application/json"
    new = _moved(
        "GET /e/{}", _binary_gated(**{tools.MEDIA_ALTERNATIVES: {"application/json": "r"}})
    )
    new["excluded"] = {k: v for k, v in old["excluded"].items() if k != "GET /e/{}"}
    assert ("responses.GET /e/{}", MOVED, True) in _rows(old, new)


def test_the_reverse_move_stays_breaking_even_from_a_gated_route() -> None:
    old = _moved("GET /e/{}", _binary_gated())
    assert _rows(old, _doc()) == {("excluded.GET /e/{}", MOVED, True)}


def test_the_gated_entry_is_followed_into_its_definitions() -> None:
    new = _moved("GET /e/{}", _binary_gated())
    new["$defs"]["Pending"]["properties"]["approval_id"] = {"type": "integer"}
    rows = _rows(_doc(), new)
    assert ("responses.GET /e/{}", "newly covered with its gate", False) in rows
    assert ("$defs.Pending.properties.approval_id.type", "retyped", True) in rows


# -- producer tests: miForge's own committed contract ----------------------------------------------


def _committed() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(answers_contract.CONTRACT_PATH.read_text("utf-8"))
    return loaded


def _pending(doc: dict[str, Any]) -> Any:
    """The document's own pending-approval envelope, as its gated routes answer it."""
    found = {
        json.dumps(v["202"])
        for v in doc["responses"].values()
        if v.get("202") == {"$ref": "#/$defs/ApprovalPending"}
    }
    assert found, "the committed contract has no ApprovalPending 202: this test sees nothing"
    return json.loads(found.pop())


def _approval_reads(doc: dict[str, Any]) -> list[str]:
    """The definitions whose ``allOf`` carries a history form per approval action."""
    out = [
        name
        for name, body in doc["$defs"].items()
        if isinstance(body, dict) and any(_discriminator_action(m) for m in body.get("allOf") or [])
    ]
    assert out, "the committed contract has no approval read with history forms"
    return sorted(out)


def _discriminator_action(member: Any) -> str | None:
    if not isinstance(member, dict):
        return None
    const = (((member.get("if") or {}).get("properties") or {}).get("action") or {}).get("const")
    return const if isinstance(const, str) else None


def test_the_producers_document_gating_a_covered_route_with_a_new_action_is_additive() -> None:
    """Rows 1 and 2 on the committed ``miforge-answers-v1.json``: an ungated covered route gains a
    registered action's marker and the document's own pending 202, and each approval read gains
    a history form for an action the document never named. Every change is one of the rows."""
    old = _committed()
    key = next(
        k
        for k, v in sorted(old["responses"].items())
        if "x-approval-action" not in v and "202" not in v and "200" in v
    )
    action = "pw4_review_new_action"
    assert action not in json.dumps(old) and action not in APPROVAL_ACTIONS
    new = copy.deepcopy(old)
    new["responses"][key].update(
        {"202": _pending(old), "x-approval-action": sorted(APPROVAL_ACTIONS)[0]}
    )
    reads = _approval_reads(old)
    for name in reads:
        new["$defs"][name]["allOf"].append(_form(action, "ApprovalPending"))
    rows = _rows(old, new)
    assert rows == {
        (f"responses.{key}.x-approval-action", "newly gated", False),
        (f"responses.{key}.202", "new status code", False),
        *(
            (
                f"$defs.{name}.allOf[{len(old['$defs'][name]['allOf'])}]",
                "conditional form added",
                False,
            )
            for name in reads
        ),
    }
    # The negative pair on the same document: the marker without the 202, and a second form for
    # an action the document already names.
    unpaired = copy.deepcopy(old)
    unpaired["responses"][key]["x-approval-action"] = sorted(APPROVAL_ACTIONS)[0]
    assert _rows(old, unpaired) == {(f"responses.{key}.x-approval-action", tools.UNLISTED, True)}
    named = copy.deepcopy(old)
    taken = _discriminator_action(old["$defs"][reads[0]]["allOf"][-1])
    assert taken in APPROVAL_ACTIONS
    named["$defs"][reads[0]]["allOf"].append(_form(taken, "ApprovalPending"))
    assert (
        f"$defs.{reads[0]}.allOf[{len(old['$defs'][reads[0]]['allOf'])}]",
        tools.UNLISTED,
        True,
    ) in _rows(old, named)


def test_the_producers_document_moves_an_excluded_route_under_row_3() -> None:
    """Row 3 on the committed contract: one of its own ``excluded`` routes (both are bytes reads
    with no gate today) gated the way the writer writes a gate (a registered action, the
    document's pending envelope, the old media type kept as an alternative) classifies as the row
    and nothing else; without the marker, or without the media type, it stays breaking."""
    old = _committed()
    assert old["excluded"], "the committed contract has no excluded route: this test sees nothing"
    key, row = sorted(old["excluded"].items())[0]
    new = copy.deepcopy(old)
    del new["excluded"][key]
    new["responses"][key] = {
        "202": _pending(old),
        "x-approval-action": sorted(APPROVAL_ACTIONS)[0],
        tools.MEDIA_ALTERNATIVES: {row["media_type"]: "name = file"},
    }
    assert _rows(old, new) == {(f"responses.{key}", "newly covered with its gate", False)}
    unmarked = copy.deepcopy(new)
    del unmarked["responses"][key]["x-approval-action"]
    assert _rows(old, unmarked) == {(f"responses.{key}", MOVED, True)}
    dropped = copy.deepcopy(new)
    del dropped["responses"][key][tools.MEDIA_ALTERNATIVES]
    assert _rows(old, dropped) == {(f"responses.{key}", MOVED, True)}
