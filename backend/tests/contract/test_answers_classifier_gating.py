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


# -- ENH016-APPROVAL-RESULT-UNION (suite D62, operator, 2026-12-10; miServer 047's row and cases,
# as miWorkbench 051 c2750c24d copied them). An approval action's stored-result union may GAIN a
# member; removing or changing one stays breaking.


def _union_doc(
    *members: str, defs: tuple[str, ...] = ("JLensOverride", "WatchlistArmed")
) -> dict[str, Any]:
    union: list[dict[str, Any]] = [{"$ref": f"#/$defs/{m}"} for m in members]
    union.append({"type": "null"})
    d: dict[str, Any] = {
        "responses": {"POST /a": {"200": {"$ref": "#/$defs/ApprovalRead"}}},
        "excluded": {},
        "not_covered": {},
        "$defs": {
            name: {"type": "object", "properties": {"x": {"type": "integer"}}} for name in defs
        },
    }
    d["$defs"]["ApprovalRead"] = {
        "type": "object",
        "properties": {"action": {"type": "string"}, "result": {}},
        "allOf": [
            {
                "if": {
                    "properties": {"action": {"const": "jlens_ungated_use"}},
                    "required": ["action"],
                },
                "then": {"properties": {"result": {"anyOf": union}}},
            }
        ],
    }
    return d


def test_the_d62_row_is_named_as_miserver_names_it() -> None:
    assert tools.APPROVAL_RESULT_MEMBER_ADDED == "approval result member added"
    assert tools.APPROVAL_RESULT_MEMBER_ADDED in tools.ADDITIVE_ROWS


def test_an_approval_result_union_that_gains_a_member_is_additive() -> None:
    old, new = _union_doc("JLensOverride"), _union_doc("JLensOverride", "WatchlistArmed")
    assert _rows(old, new) == {
        (
            "$defs.ApprovalRead.allOf[0].then.properties.result.anyOf[1]",
            tools.APPROVAL_RESULT_MEMBER_ADDED,
            False,
        )
    }


def test_an_approval_result_union_that_loses_a_member_is_breaking() -> None:
    old, new = _union_doc("JLensOverride", "WatchlistArmed"), _union_doc("WatchlistArmed")
    assert tools.breaking(tools.classify(old, new))


def test_a_gained_member_beside_a_removed_one_is_breaking() -> None:
    old = _union_doc("JLensOverride")
    new = _union_doc(
        "WatchlistArmed",
        "JLensOverride2",
        defs=("JLensOverride", "WatchlistArmed", "JLensOverride2"),
    )
    assert tools.breaking(tools.classify(old, new))


def test_a_kept_members_definition_that_changed_is_still_classified() -> None:
    old, new = _union_doc("JLensOverride"), _union_doc("JLensOverride", "WatchlistArmed")
    new["$defs"]["JLensOverride"]["properties"]["x"] = {"type": "string"}
    assert tools.breaking(tools.classify(old, new))


def test_an_added_members_changed_definition_is_classified() -> None:
    """The added member's own definition existed before and changed: ``follow`` must compare it."""
    old, new = _union_doc("JLensOverride"), _union_doc("JLensOverride", "WatchlistArmed")
    new["$defs"]["WatchlistArmed"]["properties"]["x"] = {"type": "string"}
    assert tools.breaking(tools.classify(old, new))


@pytest.mark.parametrize("name", ["ApprovalViewDoc", "ApproveBatchResult"])
def test_the_d62_row_covers_miforges_own_approval_documents(name: str) -> None:
    old, new = _union_doc("JLensOverride"), _union_doc("JLensOverride", "WatchlistArmed")
    for d in (old, new):
        d["$defs"][name] = d["$defs"].pop("ApprovalRead")
        d["responses"]["POST /a"]["200"] = {"$ref": f"#/$defs/{name}"}
    assert _rows(old, new) == {
        (
            f"$defs.{name}.allOf[0].then.properties.result.anyOf[1]",
            tools.APPROVAL_RESULT_MEMBER_ADDED,
            False,
        )
    }


def test_a_union_gaining_a_member_outside_an_approval_result_stays_breaking() -> None:
    old, new = _union_doc("JLensOverride"), _union_doc("JLensOverride", "WatchlistArmed")
    for d in (old, new):
        d["$defs"]["Other"] = d["$defs"].pop("ApprovalRead")
        d["responses"]["POST /a"]["200"] = {"$ref": "#/$defs/Other"}
    assert tools.breaking(tools.classify(old, new))


# --- ROLE-SET-WIDENING (operator, 2026-12-13, ET) -------------------------------------------------
# Widening a producer-declared role code set (``x-code-set`` + ``x-role-code-set: true``) is
# additive, because consumers must refuse a role they do not know (miDataworks FR-021.34). Any
# other enum widened stays breaking. The same cases are in every copy of the classifier.

ROLE_PATH = "$defs.Mark.properties.role.enum"


def _role_doc(values: list[str], **marks: object) -> dict:
    node: dict = {"type": "string", "enum": values, **marks}
    return {
        "responses": {"GET /m": {"200": {"$ref": "#/$defs/Mark"}}},
        "excluded": {},
        "$defs": {"Mark": {"type": "object", "properties": {"role": node}, "required": ["role"]}},
    }


ROLE_MARKS = {tools.CODE_SET: "x.Role", tools.ROLE_CODE_SET: True}


def test_a_role_code_set_that_gains_a_value_is_additive():
    old = _role_doc(["a", "b"], **ROLE_MARKS)
    new = _role_doc(["a", "b", "c"], **ROLE_MARKS)
    rows = _rows(old, new)
    assert (ROLE_PATH, tools.ROLE_SET_WIDENED, False) in rows
    assert not tools.breaking(tools.classify(old, new)), rows
    # the marker kept on both sides: the same
    assert not tools.breaking(tools.classify(_role_doc(["a"], **ROLE_MARKS), new))


def test_declaring_the_role_set_and_widening_it_in_one_revision_is_breaking():
    # The marker must be on BOTH sides: adding it and a value in one change is an ordinary widening.
    old = _role_doc(["a", "b"])
    new = _role_doc(["a", "b", "c"], **ROLE_MARKS)
    assert (ROLE_PATH, "enum widened", True) in _rows(old, new)
    assert tools.breaking(tools.classify(old, new))
    # the marker dropped in the same change as a widening: breaking too
    assert tools.breaking(tools.classify(_role_doc(["a"], **ROLE_MARKS), _role_doc(["a", "b"])))


@pytest.mark.parametrize(
    "marks",
    [
        {},
        {tools.CODE_SET: "x.Role"},
        {tools.ROLE_CODE_SET: True},
        {tools.CODE_SET: "x.Role", tools.ROLE_CODE_SET: "yes"},
    ],
    ids=["undeclared", "code-set-only", "role-marker-only", "marker-not-true"],
)
def test_an_ordinary_enum_widening_stays_breaking(marks):
    old, new = _role_doc(["a", "b"]), _role_doc(["a", "b", "c"], **marks)
    assert (ROLE_PATH, "enum widened", True) in _rows(old, new)
    assert tools.breaking(tools.classify(old, new))


def test_a_role_set_that_loses_a_value_is_breaking():
    old = _role_doc(["a", "b"], **ROLE_MARKS)
    for values in (["a"], ["a", "c"]):
        assert tools.breaking(tools.classify(old, _role_doc(values, **ROLE_MARKS)))


def test_the_role_marker_must_be_the_registrys():
    doc = _role_doc(["a"], **ROLE_MARKS)
    assert not tools.code_set_problems(doc, {"x.Role": {"enum": ["a"], tools.ROLE_CODE_SET: True}})
    assert tools.code_set_problems(doc, {"x.Role": {"enum": ["a"]}})
    assert tools.code_set_problems(_role_doc(["a"], **{tools.ROLE_CODE_SET: True}), {})


# -- RESPONSE-UNION-MEMBER-ADDED (operator, Sean McIntyre, 2026-12-18; ENH-018 049-C) -------------
# miServer's cases (74ba0182) plus the 049 review's F1: an answer that was X and becomes
# anyOf [X, Y], or oneOf [X, Y] where Y is a $ref to a schema whose schema_version const differs
# from X's, is additive; any other change beside it stays breaking.
ROUTE = "DELETE /s/{}"
STATUS = "200"
PATH = f"responses.{ROUTE}.{STATUS}"
ANSWER = {"$ref": "#/$defs/Deleted"}
V1 = {"$ref": "#/$defs/V1"}
V2 = {"$ref": "#/$defs/V2"}
V2_ID = "https://hitsai.net/schemas/x-v2.json"
V2_DOC = {
    "$id": V2_ID,
    "$ref": "#/$defs/XV2",
    "$defs": {"XV2": {"type": "object", "properties": {"schema_version": {"const": "2"}}}},
}


def _vdoc() -> dict:
    doc = _doc()
    for v in ("1", "2", "3"):
        doc["$defs"][f"V{v}"] = {
            "type": "object",
            "properties": {"schema_version": {"const": v}, "n": {"type": "integer"}},
        }
    doc.setdefault("external", {})
    _answer(doc, copy.deepcopy(V1))
    return doc


def _answer(doc: dict, schema: dict) -> None:
    doc["responses"][ROUTE][STATUS] = schema


def _union_rows(old: dict, new: dict, resolve=None) -> set:
    return {(c.path, c.row, c.breaking) for c in tools.classify(old, new, resolve)}


def test_the_response_union_row_is_additive_and_named_as_miservers() -> None:
    assert tools.RESPONSE_UNION_MEMBER_ADDED in tools.ADDITIVE_ROWS
    assert tools.RESPONSE_UNION_MEMBER_ADDED == "response union member added"


def test_an_any_of_member_added_is_additive() -> None:
    old, new = _doc(), _doc()
    _answer(new, {"anyOf": [copy.deepcopy(ANSWER), {"$ref": "#/$defs/Pending"}]})
    rows = _union_rows(old, new)
    assert rows == {(f"{PATH}.anyOf[1]", tools.RESPONSE_UNION_MEMBER_ADDED, False)}, rows


def test_a_one_of_member_of_another_schema_version_is_additive() -> None:
    old, new = _vdoc(), _vdoc()
    _answer(new, {"oneOf": [copy.deepcopy(V1), copy.deepcopy(V2)]})
    rows = _union_rows(old, new)
    assert rows == {(f"{PATH}.oneOf[1]", tools.RESPONSE_UNION_MEMBER_ADDED, False)}, rows


def test_a_one_of_member_in_an_external_document_is_read_through_the_resolver() -> None:
    old, new = _vdoc(), _vdoc()
    _answer(new, {"oneOf": [copy.deepcopy(V1), {"$ref": V2_ID}]})
    new.setdefault("external", {})[V2_ID] = {"file": "docs/schemas/x-v2.json", "sha256": "ab"}

    def resolve(sid: str, sha: str):
        return copy.deepcopy(V2_DOC) if (sid, sha) == (V2_ID, "ab") else None

    rows = _union_rows(old, new, resolve)
    assert (f"{PATH}.oneOf[1]", tools.RESPONSE_UNION_MEMBER_ADDED, False) in rows, rows
    assert not any(b for *_, b in rows), rows
    # Without the document its version cannot be read: fail closed.
    assert any(b for *_, b in _union_rows(old, new, None))


def test_a_one_of_widening_an_existing_union_is_additive() -> None:
    old, new = _vdoc(), _vdoc()
    _answer(old, {"oneOf": [copy.deepcopy(V1)]})
    _answer(new, {"oneOf": [copy.deepcopy(V1), copy.deepcopy(V2)]})
    rows = _union_rows(old, new)
    assert rows == {(f"{PATH}.oneOf[1]", tools.RESPONSE_UNION_MEMBER_ADDED, False)}, rows


def test_a_response_union_still_follows_its_old_member() -> None:
    """The old member's text is equal; a definition it references that changed is still seen."""
    old, new = _vdoc(), _vdoc()
    _answer(new, {"oneOf": [copy.deepcopy(V1), copy.deepcopy(V2)]})
    new["$defs"]["V1"]["properties"]["n"] = {"type": "string"}
    assert any(b for *_, b in _union_rows(old, new))


@pytest.mark.parametrize(
    "members",
    [
        [{"$ref": "#/$defs/V2"}, {"$ref": "#/$defs/Read"}],  # old member changed, one added
        [{"$ref": "#/$defs/V2"}, {"$ref": "#/$defs/V3"}],  # old member dropped, versions distinct
        [
            {"$ref": "#/$defs/V1"},
            {"$ref": "#/$defs/V2", "title": "t"},
        ],  # added member not a bare $ref
        [{"$ref": "#/$defs/V2"}],  # replaced, nothing added
        [{"$ref": "#/$defs/V1"}],  # no member added
        [{"$ref": "#/$defs/V1"}, {"$ref": "#/$defs/V1"}],  # F1: duplicate member
        [{"$ref": "#/$defs/V1"}, {}],  # F1: an added member that accepts anything
        [
            {"$ref": "#/$defs/V1"},
            {"$ref": "#/$defs/V1", "title": "t"},
        ],  # F1: the same schema retitled
        [
            {"$ref": "#/$defs/V1"},
            {"$ref": "#/$defs/V1b"},
        ],  # F1: an added member of the SAME version
        [
            {"$ref": "#/$defs/V1"},
            {"$ref": "#/$defs/Pending"},
        ],  # F1: an added member with no version
    ],
    ids=[
        "member-changed",
        "member-dropped-versioned",
        "ref-with-siblings",
        "member-replaced",
        "none-added",
        "duplicate",
        "empty-member",
        "retitled",
        "same-version",
        "no-version",
    ],
)
def test_a_one_of_that_could_match_twice_or_changes_a_member_stays_breaking(members: list) -> None:
    old, new = _vdoc(), _vdoc()
    new["$defs"]["V1b"] = copy.deepcopy(new["$defs"]["V1"])
    _answer(new, {"oneOf": members})
    assert any(b for *_, b in _union_rows(old, new))


def test_a_duplicate_any_of_member_stays_breaking() -> None:
    old, new = _doc(), _doc()
    _answer(new, {"anyOf": [copy.deepcopy(ANSWER), copy.deepcopy(ANSWER)]})
    assert any(b for *_, b in _union_rows(old, new))


def test_a_response_union_that_drops_an_old_member_stays_breaking() -> None:
    old, new = _vdoc(), _vdoc()
    _answer(old, {"anyOf": [copy.deepcopy(V1), copy.deepcopy(V2)]})
    _answer(new, {"anyOf": [copy.deepcopy(V1), {"$ref": "#/$defs/Read"}]})
    assert any(b for *_, b in _union_rows(old, new))


def test_a_union_with_other_keys_beside_it_stays_breaking() -> None:
    old, new = _vdoc(), _vdoc()
    _answer(new, {"type": "object", "oneOf": [copy.deepcopy(V1), copy.deepcopy(V2)]})
    assert any(b for *_, b in _union_rows(old, new))


def test_a_union_widened_outside_a_route_answer_stays_breaking() -> None:
    old, new = _doc(), _doc()
    new["$defs"]["Pending"] = {
        "anyOf": [copy.deepcopy(old["$defs"]["Pending"]), {"type": "string"}]
    }
    assert any(b for *_, b in _union_rows(old, new))


# F1 extension: disjointness by discriminator const (`schema_version` or `kind`); a member that is
# itself a union contributes each branch.
def _branch(**consts: str) -> dict:
    return {"type": "object", "properties": {k: {"const": v} for k, v in consts.items()}}


def _cluster_doc(old_union: list) -> dict:
    doc = _vdoc()
    doc["$defs"].update(
        {
            "CV1": _branch(schema_version="1", kind="mistudio.cluster-definition"),
            "CB1": _branch(kind="mistudio.cluster-bundle"),
            "CV2": _branch(schema_version="2", kind="mistudio.cluster-definition"),
            "CV2x": _branch(schema_version="2", kind="mistudio.cluster-definition"),
            "KA": _branch(kind="k"),
            "KB": _branch(kind="k"),
            "CU1": {"oneOf": old_union},
        }
    )
    _answer(doc, {"$ref": "#/$defs/CU1"})
    return doc


CLUSTER_V1 = [{"$ref": "#/$defs/CV1"}, {"$ref": "#/$defs/CB1"}]


def test_a_cluster_union_gaining_a_v2_of_another_kind_is_additive() -> None:
    old, new = _cluster_doc(CLUSTER_V1), _cluster_doc(CLUSTER_V1)
    _answer(new, {"oneOf": [{"$ref": "#/$defs/CU1"}, {"$ref": "#/$defs/CV2"}]})
    rows = _union_rows(old, new)
    assert rows == {(f"{PATH}.oneOf[1]", tools.RESPONSE_UNION_MEMBER_ADDED, False)}, rows


def test_the_same_kind_and_no_schema_version_stays_breaking() -> None:
    old, new = _cluster_doc(CLUSTER_V1), _cluster_doc(CLUSTER_V1)
    _answer(old, {"$ref": "#/$defs/KA"})
    _answer(new, {"oneOf": [{"$ref": "#/$defs/KA"}, {"$ref": "#/$defs/KB"}]})
    assert any(b for *_, b in _union_rows(old, new))


def test_a_nested_branch_matching_the_new_member_stays_breaking() -> None:
    nested = [{"$ref": "#/$defs/CB1"}, {"$ref": "#/$defs/CV2x"}]
    old, new = _cluster_doc(nested), _cluster_doc(nested)
    _answer(new, {"oneOf": [{"$ref": "#/$defs/CU1"}, {"$ref": "#/$defs/CV2"}]})
    assert any(b for *_, b in _union_rows(old, new))


def test_two_added_members_that_overlap_each_other_stay_breaking() -> None:
    old, new = _vdoc(), _vdoc()
    new["$defs"]["V2b"] = copy.deepcopy(new["$defs"]["V2"])
    _answer(new, {"oneOf": [copy.deepcopy(V1), copy.deepcopy(V2), {"$ref": "#/$defs/V2b"}]})
    assert any(b for *_, b in _union_rows(old, new))


# RUN-LOG-BLOCK-ADDED (operator, Sean McIntyre, 2026-12-18; miForge 027 OQ-027-1) ---------------


def _block(name: str, value: str) -> dict[str, Any]:
    return {
        "additionalProperties": False,
        "properties": {"block": {"const": value, "type": "string"}, "x": {"type": "integer"}},
        "required": ["block"],
        "type": "object",
    }


def _log_doc(
    *members: tuple[str, str],
    union: str = "StepRecordV1",
    doc_id: str = tools.RUN_LOG_DOCUMENT_ID,
) -> dict[str, Any]:
    defs: dict[str, Any] = {name: _block(name, value) for name, value in members}
    defs[union] = {
        "discriminator": {"propertyName": "block"},
        "oneOf": [{"$ref": f"#/$defs/{name}"} for name, _ in members],
    }
    return {"$id": doc_id, "$defs": defs, "responses": {}, "excluded": {}}


OLD_LOG = _log_doc(("A", "a"), ("B", "b"))


def test_a_discriminated_union_gaining_a_new_block_is_additive() -> None:
    new = _log_doc(("A", "a"), ("B", "b"), ("W", "watchlist"))
    rows = _rows(OLD_LOG, new)
    assert ("$defs.StepRecordV1.oneOf[2]", tools.RUN_LOG_BLOCK_ADDED, False) in rows
    assert not any(breaking for _, _, breaking in rows), rows


@pytest.mark.parametrize(
    "where",
    [
        {"union": "Record"},
        {"doc_id": "https://hitsai.net/schemas/miforge-answers-v1.json"},
        {"union": "Record", "doc_id": "https://hitsai.net/schemas/miforge-answers-v1.json"},
    ],
)
def test_the_same_union_change_anywhere_else_stays_breaking(where: dict[str, str]) -> None:
    """Review R1 #8: the row is StepRecordV1's in the run-log document only. The identical
    change to another definition's union, or to a StepRecordV1 in another document, is not
    covered by it and stays breaking."""
    old = _log_doc(("A", "a"), ("B", "b"), **where)
    new = _log_doc(("A", "a"), ("B", "b"), ("W", "watchlist"), **where)
    rows = _rows(old, new)
    assert not any(row == tools.RUN_LOG_BLOCK_ADDED for _, row, _ in rows), rows
    assert any(breaking for _, _, breaking in rows), rows


@pytest.mark.parametrize(
    "case",
    ["duplicate_const", "reordered", "old_member_dropped", "not_a_ref", "discriminator_changed"],
)
def test_every_other_union_change_stays_breaking(case: str) -> None:
    if case == "duplicate_const":
        new = _log_doc(("A", "a"), ("B", "b"), ("W", "a"))
    elif case == "reordered":
        new = _log_doc(("B", "b"), ("A", "a"), ("W", "w"))
    elif case == "old_member_dropped":
        new = _log_doc(("A", "a"), ("W", "w"))
    elif case == "not_a_ref":
        new = copy.deepcopy(OLD_LOG)
        new["$defs"]["StepRecordV1"]["oneOf"].append(_block("W", "w"))
    else:
        new = _log_doc(("A", "a"), ("B", "b"), ("W", "w"))
        new["$defs"]["StepRecordV1"]["discriminator"] = {"propertyName": "x"}
    assert any(breaking for _, _, breaking in _rows(OLD_LOG, new))


def test_the_committed_run_log_union_carries_the_row() -> None:
    """The committed step-record-v1 (embedded in the answer contract) gained WatchlistBlock under
    this row, and nothing about that change is breaking."""
    # The answer contract embeds step-record-v1 by digest ("external"); the writer classifies
    # the embedded document's own revision with this same classifier.
    committed = json.loads(
        (answers_contract.CONTRACT_PATH.parent / "step-record-v1.json").read_text(encoding="utf-8")
    )
    members = [m["$ref"] for m in committed["$defs"]["StepRecordV1"]["oneOf"]]
    assert members[-1] == "#/$defs/WatchlistBlock" and len(members) == 6
    old = copy.deepcopy(committed)
    old["$defs"]["StepRecordV1"]["oneOf"] = old["$defs"]["StepRecordV1"]["oneOf"][:5]
    rows = _rows(old, committed)
    assert ("$defs.StepRecordV1.oneOf[5]", tools.RUN_LOG_BLOCK_ADDED, False) in rows
    assert not any(breaking for _, _, breaking in rows), rows
