"""FR-016.61 (WR-61, D34; 016 FTASKS 32.1): ``objective`` (required) and ``scope`` in the start
body and the frozen request; ``out_of_scope`` with ``out_of_scope_moves`` in the verdict.

The verdict half on a real evaluation is ``tests/integration/wsp/test_evaluate.py``
(``test_a_move_outside_the_scope_*``). Controls: ``objective`` optional; ``out_of_scope`` reporting
only. Each recorded in ``0xcc/reviews/016_A2_controls_32.md``.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.unit.wsp.test_freeze import _refused, body, run
from tests.unit.wsp.test_freeze import bundle as bundle  # the module fixture, re-exported
from wsp.evaluate import is_acquisition, out_of_scope_moves
from wsp.schemas import validate_frozen_request


def _start(b: dict[str, Any], **over: Any) -> dict[str, Any]:
    return body(b, primary_sets=["eval"], sensitivity=b["sensitivity"]["value"], **over)


@pytest.mark.parametrize("objective", [None, "", "   "])
def test_a_start_without_objective_is_refused_naming_the_field(bundle, objective) -> None:
    b = _start(bundle)
    b.pop("objective", None)
    if objective is not None:
        b["objective"] = objective
    refusal = _refused(lambda: run(bundle, b))
    assert refusal.code == "wsp_request_invalid"
    assert refusal.message.startswith("objective:")
    assert refusal.details.get("field") == "objective"


def test_the_objective_and_default_scope_are_frozen(bundle) -> None:
    frozen = run(bundle, _start(bundle, objective="cut false alarms on everyday text"))
    assert frozen.request["objective"] == "cut false alarms on everyday text"
    # The default is the scope the change limits already state.
    assert frozen.request["scope"] == {
        "tensors": None,
        "metrics": ["auroc", "false_alarm_rate", "recall_at_bar"],
    }
    limited = run(
        bundle,
        _start(bundle, change_limits={"allowed_tensors": ["weight"]}),
    )
    assert limited.request["scope"]["tensors"] == ["weight"]
    validate_frozen_request(frozen.request)


def test_a_declared_scope_is_frozen_and_changes_the_digest(bundle) -> None:
    plain = run(bundle, _start(bundle))
    scoped = run(bundle, _start(bundle, scope={"tensors": ["weight"], "metrics": ["auroc"]}))
    assert scoped.request["scope"] == {"tensors": ["weight"], "metrics": ["auroc"]}
    assert scoped.request_sha256 != plain.request_sha256
    other = run(bundle, _start(bundle, objective="something else"))
    assert other.request_sha256 != plain.request_sha256


@pytest.mark.parametrize(
    ("scope", "field"),
    [
        ("all", "scope"),
        ({"tensors": ["weight"], "extra": 1}, "scope"),
        ({"tensors": "weight"}, "scope.tensors"),
        ({"tensors": ["w", "w"]}, "scope.tensors"),
        ({"metrics": []}, "scope.metrics"),
        ({"metrics": ["loss"]}, "scope.metrics"),
    ],
)
def test_a_malformed_scope_is_refused_naming_the_field(bundle, scope, field) -> None:
    refusal = _refused(lambda: run(bundle, _start(bundle, scope=scope)))
    assert refusal.code == "wsp_request_invalid"
    assert refusal.details.get("field") == field


def _delta(metric: str, lower: float, upper: float, against: str = "parent") -> dict[str, Any]:
    return {"metric": metric, "against": against, "lower": lower, "upper": upper}


PER_SET = [
    {
        "name": "eval",
        "deltas": [
            _delta("auroc", 0.05, 0.1),
            _delta("recall_at_bar", -0.01, 0.02),
            _delta("auroc", 0.05, 0.1, against="baseline:lda"),
        ],
    },
    {"name": "everyday", "deltas": [_delta("false_alarm_rate", -0.02, -0.01)]},
]
TENSORS = {
    "tensors": [
        {"name": "weight", "changed_entries": 3},
        {"name": "bias", "changed_entries": 1},
        {"name": "mean", "changed_entries": 0},
    ]
}


def test_moves_name_tensors_and_significant_metric_families_outside_the_scope() -> None:
    scope = {"tensors": ["weight"], "metrics": ["auroc"]}
    assert out_of_scope_moves({"scope": scope}, TENSORS, PER_SET) == [
        "tensor:bias",
        "everyday:false_alarm_rate",
    ]
    # recall_at_bar's interval spans 0: not a significant move. A baseline comparison is not a
    # guarded one. An unchanged tensor is not a move.
    every = {"tensors": None, "metrics": ["auroc", "false_alarm_rate", "recall_at_bar"]}
    assert out_of_scope_moves({"scope": every}, TENSORS, PER_SET) == []


def test_a_request_frozen_before_revision_8_is_never_checked() -> None:
    assert out_of_scope_moves({}, TENSORS, PER_SET) == []


def _scored(name: str, parent_auroc: float | None) -> dict[str, Any]:
    return {"name": name, "metrics": {"parent": {"auroc": parent_auroc}}}


@pytest.mark.parametrize(
    ("kind", "aurocs", "expected"),
    [
        ("repair", [0.51, 0.485], True),
        ("repair", [0.51, 0.53], False),  # one primary set is not at chance
        ("repair", [0.52], True),  # the band is inclusive
        ("create", [0.5], False),  # construction, never acquisition
        ("repair", [None], False),  # no parent AUROC: not at chance
    ],
)
def test_acquisition_is_a_repair_at_chance_on_every_primary_set(kind, aurocs, expected) -> None:
    names = [f"s{i}" for i in range(len(aurocs))]
    scored = [_scored(n, a) for n, a in zip(names, aurocs, strict=True)]
    # A non-primary set at any AUROC does not count either way.
    scored.append(_scored("everyday", 0.9))
    assert is_acquisition({"kind": kind}, scored, names) is expected
