"""E7's ``constructed`` reading (operator decisions 2026-11-28; E7-PREVISION 2026-12-12; 018 FTDD
addendum §2.2-2.3): ``wsp.evaluate.construction`` and the start body's ``construct_margin``.

- ``constructed`` when, on EVERY primary set, the candidate's held-out AUROC is at least the best
  practice-only refit's (the highest of the three) minus the frozen margin; the boundary counts;
- ``not_constructed`` when one set is not, or the patch changes nothing;
- ``unmeasured`` when the verdict is, or the request carries no margin;
- ``value`` is never touched: an ``improved`` verdict and a ``constructed`` reading are separate;
- the margin is frozen from the start body, only for a run that builds from zero.
"""

from __future__ import annotations

from typing import Any

import pytest

from core.errors import Refusal
from tests.unit.wsp.test_thinking import body, frozen
from wsp import evaluate
from wsp import verdict as verdict_mod
from wsp.fixture_bundle import make_bundle
from wsp.schemas import validate_frozen_request


def _set(name: str, candidate: float, lr: float, lda: float, dom: float) -> dict[str, Any]:
    metrics = {
        "candidate": {"auroc": candidate},
        "baseline:logistic_regression": {"auroc": lr},
        "baseline:lda": {"auroc": lda},
        "baseline:diff_of_means": {"auroc": dom},
    }
    return {"name": name, "role": "eval", "metrics": metrics}


def _outcome(value: str = "not_significant", deltas: list[dict[str, Any]] | None = None) -> Any:
    per_set = [{"name": "eval", "deltas": deltas or []}]
    return verdict_mod.Outcome(value, [], {"ok": True, "missing": []}, 0, per_set)


REQUEST = {"kind": "create", "mode": "session", "keep_weights": False, "construct_margin": 0.02}


def test_within_the_margin_of_the_best_refit_is_constructed() -> None:
    interval = {"metric": "auroc", "against": "baseline:lda", "lower": -0.05, "upper": 0.01}
    got = evaluate.construction(
        _outcome(deltas=[interval]), [_set("eval", 0.88, 0.85, 0.89, 0.80)], ["eval"], REQUEST
    )
    assert got["value"] == "constructed" and got["reasons"] == []
    (one,) = got["per_set"]
    assert one["best_refit"] == "baseline:lda"
    assert one["gap"] == pytest.approx(-0.01)
    assert (one["lower"], one["upper"]) == (-0.05, 0.01)
    assert got["margin"] == 0.02 and got["against"] == "best_refit"


def test_the_best_refit_not_the_weakest_is_the_bar() -> None:
    """0.86 is within 0.02 of logistic regression (0.85) but not of LDA (0.89)."""
    got = evaluate.construction(
        _outcome(), [_set("eval", 0.86, 0.85, 0.89, 0.80)], ["eval"], REQUEST
    )
    assert got["value"] == "not_constructed"
    assert got["reasons"] == ["eval:not_within_margin_of_baseline:lda"]


def test_the_boundary_counts_and_every_primary_set_must_pass() -> None:
    edge = {**REQUEST, "construct_margin": 0.25}
    sets = [_set("eval", 0.5, 0.75, 0.6, 0.6), _set("other", 0.9, 0.8, 0.8, 0.8)]
    assert (
        evaluate.construction(_outcome(), sets, ["eval", "other"], edge)["value"] == "constructed"
    )
    sets[1] = _set("other", 0.5, 0.9, 0.8, 0.8)
    got = evaluate.construction(_outcome(), sets, ["eval", "other"], edge)
    assert got["value"] == "not_constructed" and got["reasons"] == [
        "other:not_within_margin_of_baseline:logistic_regression"
    ]
    # A set that is not primary is not judged.
    assert evaluate.construction(_outcome(), sets, ["eval"], edge)["value"] == "constructed"


def test_unmeasured_no_change_and_no_margin() -> None:
    sets = [_set("eval", 0.9, 0.8, 0.8, 0.8)]
    assert evaluate.construction(_outcome("unmeasured"), sets, ["eval"], REQUEST) == {
        "value": "unmeasured",
        "margin": 0.02,
        "against": "best_refit",
        "reasons": ["verdict_unmeasured"],
        "per_set": [],
    }
    got = evaluate.construction(_outcome("no_change"), sets, ["eval"], REQUEST)
    assert (got["value"], got["reasons"]) == ("not_constructed", ["no_change"])
    bare = {k: v for k, v in REQUEST.items() if k != "construct_margin"}
    got = evaluate.construction(_outcome(), sets, ["eval"], bare)
    assert (got["value"], got["reasons"], got["margin"]) == (
        "unmeasured",
        ["construct_margin_not_set"],
        None,
    )


@pytest.mark.parametrize("value", ["improved", "not_significant", "regressed"])
def test_the_verdict_value_is_never_its_input(value: str) -> None:
    """Building can pass without passing for an improvement, and the reverse."""
    outcome = _outcome(value)
    evaluate.construction(outcome, [_set("eval", 0.9, 0.8, 0.8, 0.8)], ["eval"], REQUEST)
    assert outcome.value == value


# ----------------------------------------------------------------------------- the margin


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: Any) -> dict[str, Any]:
    return make_bundle(tmp_path_factory.mktemp("b"), rule="mean").manifest


def test_the_margin_is_frozen_only_when_set(bundle: dict[str, Any]) -> None:
    default = frozen(bundle, body(bundle, kind="create"))
    assert "construct_margin" not in default.request
    assert frozen(bundle, body(bundle, kind="create", construct_margin=None)).request_sha256 == (
        default.request_sha256
    )
    set_ = frozen(bundle, body(bundle, kind="create", construct_margin=0.03))
    assert set_.request["construct_margin"] == 0.03
    validate_frozen_request(set_.request)
    assert set_.request_sha256 != default.request_sha256


@pytest.mark.parametrize("value", [-0.01, 0.51, True, "0.1", [0.1]])
def test_a_bad_margin_is_refused(bundle: dict[str, Any], value: Any) -> None:
    with pytest.raises(Refusal) as caught:
        frozen(bundle, body(bundle, kind="create", construct_margin=value))
    assert caught.value.code == "validation_failed"


@pytest.mark.parametrize(
    "over",
    [
        {"kind": "repair"},
        {"kind": "inspect"},
        {"kind": "create", "keep_weights": True},
        {"kind": "create", "mode": "program", "keep_weights": True},
        {"kind": "repair", "mode": "program"},
    ],
)
def test_only_a_run_that_builds_from_zero_takes_a_margin(
    bundle: dict[str, Any], over: dict[str, Any]
) -> None:
    with pytest.raises(Refusal) as caught:
        frozen(bundle, body(bundle, construct_margin=0.02, **over))
    assert caught.value.code == "validation_failed"
    assert "builds from zero" in caught.value.message


def test_the_contract_bounds_the_margin() -> None:
    with pytest.raises(Refusal):
        validate_frozen_request({"construct_margin": 0.6})


def test_a_primary_set_with_no_scores_is_unmeasured_not_a_vacuous_pass() -> None:
    """2026-12-12 review: "every primary set passes" over a primary set that was never scored
    must not read ``constructed``."""
    sets = [_set("eval", 0.9, 0.8, 0.8, 0.8)]
    got = evaluate.construction(_outcome(), sets, ["eval", "missing"], REQUEST)
    assert got["value"] == "unmeasured" and got["reasons"] == ["missing:not_scored"]
    got = evaluate.construction(_outcome(), [], [], REQUEST)
    assert got["value"] == "unmeasured" and got["reasons"] == ["no_primary_set"]


# ----------------------------------------------------------------------------- E7 K1: programs


def test_a_program_create_starts_zeroed_and_takes_a_margin(bundle: dict[str, Any]) -> None:
    """K1 (operator 2026-12-17): a program create without keep_weights is frozen with
    ``start: zeroed``, reads as built from zero (``lineage.starts_zeroed``, so its verdict gets
    ``construction``), and takes ``construct_margin``."""
    from wsp import lineage

    got = frozen(bundle, body(bundle, kind="create", mode="program", construct_margin=0.05))
    assert got.request["start"] == "zeroed" and got.request["construct_margin"] == 0.05
    validate_frozen_request(got.request)
    assert lineage.starts_zeroed(got.request)
    assert lineage.start_parent(got.request, bundle)["kind"] == "bundle_zeroed"
    # A rerun copies the first run's request with mode program_rerun: still zeroed.
    assert lineage.starts_zeroed({**got.request, "mode": "program_rerun"})


@pytest.mark.parametrize(
    "over",
    [
        {"kind": "create", "mode": "session"},
        {"kind": "create", "mode": "program", "keep_weights": True},
        {"kind": "repair", "mode": "program"},
        {"kind": "inspect", "mode": "program"},
    ],
)
def test_only_a_program_create_without_keep_weights_carries_start(
    bundle: dict[str, Any], over: dict[str, Any]
) -> None:
    assert "start" not in frozen(bundle, body(bundle, **over)).request


def test_a_program_frozen_before_the_field_still_starts_from_the_bundle() -> None:
    """E6 and every program frozen before revision 7: no ``start``, so not zeroed (replays and
    reruns of them are unchanged)."""
    from wsp import lineage

    old = {"kind": "create", "mode": "program", "keep_weights": False}
    assert not lineage.starts_zeroed(old)
    assert not lineage.starts_zeroed({**old, "mode": "program_rerun"})


def test_the_contract_admits_only_zeroed_as_a_start() -> None:
    with pytest.raises(Refusal):
        validate_frozen_request({"start": "bundle"})
