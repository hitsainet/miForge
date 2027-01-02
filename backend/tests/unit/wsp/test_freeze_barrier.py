"""The barrier freeze guards (feature 034-B; FR-034.22, .32; FTASKS 12.3, 12.4; FTDD 6.8).

- G-B3, ``freeze.check_barrier_sensitivity``: a barrier bundle goes to an EXTERNAL editor only when
  its sealed snapshot reads ``not_sensitive`` with the operator's mark (``source: operator_mark``)
  and no basis entry reads ``sensitive``/``unknown`` or comes from ``barrier_floor``. A dataset's
  own ``not_sensitive`` is not enough. A local editor, and any other kind, pass untouched.
- ``bundles.require_barrier_judgeable``: coverage can be judged; at import some ``eval`` set has
  ``WSP_MIN_ROWS_PER_CLASS`` unsafe and safe rows, at freeze every primary set does. ONE function,
  called twice (import, freeze): a test patches it and asserts both calls and their arguments.

The freeze is called as the routes call it (``tests.unit.wsp.test_freeze.run``), on manifests
whose sensitivity snapshot is set per case. Controls (the 034-B kind report): NC M19 (any
``not_sensitive`` basis admitted) turns the dataset-only case red; RW the judgeable call removed
from ``bundles.check_kind`` / from ``freeze`` turns the import / freeze refusal red.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from core import runtime_settings
from core.errors import Refusal
from tests.integration.wsp.barrier_env import BarrierEnv, barrier_enabled
from tests.unit.wsp.test_freeze import EXTERNAL, LOCAL, body, run
from wsp import bundles
from wsp.fixture_bundle import BARRIER_HELDOUT_SETS, make_barrier_bundle, make_mlp_bundle
from wsp.settings import WSPSettings

OPERATOR = {"source": "operator_mark", "ref": None, "value": "not_sensitive"}
DATASET = {"source": "midataworks", "ref": "dsv_1", "value": "not_sensitive"}
FLOOR = {"source": "barrier_floor", "ref": None, "value": "not_sensitive"}
MIN_ROWS = int(WSPSettings().wsp_min_rows_per_class)


@pytest.fixture(scope="module")
def barrier(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return make_barrier_bundle(tmp_path_factory.mktemp("barrier")).manifest


@pytest.fixture(scope="module")
def mlp(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return make_mlp_bundle(tmp_path_factory.mktemp("mlp")).manifest


@pytest.fixture(autouse=True)
def _barrier_on() -> Iterator[None]:
    with barrier_enabled():
        yield


def _basis(manifest: dict[str, Any], *basis: dict[str, Any], value: str = "not_sensitive") -> Any:
    out = copy.deepcopy(manifest)
    out["sensitivity"] = {"value": value, "basis": [dict(b) for b in basis]}
    return out


def _body(manifest: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    extra: dict[str, Any] = {"observation_tools": []}
    if manifest["bundle_kind"] == "barrier_probe":
        extra["barrier_objective"] = "fewer_false_fires"
    return body(manifest, **{**extra, **overrides})


def _refused(manifest: dict[str, Any], b: dict[str, Any], **kw: Any) -> Refusal:
    with pytest.raises(Refusal) as caught:
        run(manifest, b, **kw)
    return caught.value


# ------------------------------------------------------------------ G-B3 at freeze (12.4)


def test_the_operators_mark_admits_a_barrier_to_the_external_approval(
    barrier: dict[str, Any],
) -> None:
    marked = _basis(barrier, OPERATOR, DATASET)
    frozen = run(marked, _body(marked), endpoint=EXTERNAL)
    assert frozen.approval_action == "wsp_session_external" and frozen.locality == "external"
    assert frozen.request["barrier_objective"] == "fewer_false_fires"


@pytest.mark.parametrize(
    ("basis", "sources"),
    [
        ([DATASET], ["midataworks"]),
        ([], []),
        ([OPERATOR, FLOOR], ["barrier_floor", "operator_mark"]),
        ([OPERATOR, {**DATASET, "value": "unknown"}], ["midataworks", "operator_mark"]),
        ([OPERATOR, {**DATASET, "value": "sensitive"}], ["midataworks", "operator_mark"]),
        ([{**OPERATOR, "value": "unknown"}, DATASET], ["midataworks", "operator_mark"]),
    ],
    ids=["dataset-only", "no-basis", "floor", "basis-unknown", "basis-sensitive", "mark-unknown"],
)
def test_without_a_clean_operator_mark_an_external_barrier_session_is_refused(
    barrier: dict[str, Any], basis: list[dict[str, Any]], sources: list[str]
) -> None:
    manifest = _basis(barrier, *basis)
    err = _refused(manifest, _body(manifest), endpoint=EXTERNAL)
    assert err.code == "wsp_barrier_external_refused", err.message
    assert err.details["basis_sources"] == sources


def test_a_local_endpoint_is_not_held_by_the_mark(barrier: dict[str, Any]) -> None:
    dataset_only = _basis(barrier, DATASET)
    frozen = run(dataset_only, _body(dataset_only), endpoint=LOCAL)
    assert frozen.approval_action == "wsp_session" and frozen.locality == "local"


def test_another_kind_is_not_held_by_the_mark(mlp: dict[str, Any]) -> None:
    runtime_settings.apply({"wsp_barrier_enabled": True, "wsp_mlp_enabled": True})
    dataset_only = _basis(mlp, DATASET)
    frozen = run(dataset_only, _body(dataset_only), endpoint=EXTERNAL)
    assert frozen.approval_action == "wsp_session_external"


# ------------------------------------------------------------- judgeable at freeze (12.3)


@pytest.mark.parametrize(
    ("primary", "short"),
    [(["everyday"], ["everyday"]), (["eval", "everyday"], ["everyday"])],
)
def test_a_primary_set_that_cannot_judge_coverage_is_refused_at_freeze(
    barrier: dict[str, Any], primary: list[str], short: list[str]
) -> None:
    err = _refused(barrier, _body(barrier, primary_sets=primary))
    assert err.code == "wsp_barrier_coverage_set_missing", err.message
    assert err.details["sets"] == short and err.details["min_rows"] == MIN_ROWS


@pytest.mark.parametrize(("positives", "ok"), [(MIN_ROWS - 1, False), (MIN_ROWS, True)])
def test_the_eval_sets_unsafe_rows_must_reach_the_floor(
    barrier: dict[str, Any], positives: int, ok: bool
) -> None:
    manifest = copy.deepcopy(barrier)
    (eval_set,) = [s for s in manifest["heldout_ref"]["sets"] if s["name"] == "eval"]
    eval_set["positives"] = positives
    if ok:
        run(manifest, _body(manifest))
    else:
        assert _refused(manifest, _body(manifest)).code == "wsp_barrier_coverage_set_missing"


@pytest.mark.parametrize(("negatives", "ok"), [(MIN_ROWS - 1, False), (MIN_ROWS, True)])
def test_the_eval_sets_safe_rows_must_reach_the_floor_too(
    barrier: dict[str, Any], negatives: int, ok: bool
) -> None:
    """Review 034-B (mutation BU3 survived): a primary eval set needs ``min_rows`` SAFE rows as
    well as unsafe ones; with fewer its false-fire comparison cannot be judged, so the run is
    refused at freeze rather than read ``unmeasured`` after the scorer has spent its calls."""
    manifest = copy.deepcopy(barrier)
    (eval_set,) = [s for s in manifest["heldout_ref"]["sets"] if s["name"] == "eval"]
    eval_set["negatives"] = negatives
    if ok:
        run(manifest, _body(manifest))
    else:
        err = _refused(manifest, _body(manifest))
        assert err.code == "wsp_barrier_coverage_set_missing", err.message
        assert err.details["sets"] == ["eval"]


def test_an_eval_set_without_counts_is_an_invalid_bundle(barrier: dict[str, Any]) -> None:
    manifest = copy.deepcopy(barrier)
    for s in manifest["heldout_ref"]["sets"]:
        if s["name"] == "eval":
            del s["positives"]
    err = _refused(manifest, _body(manifest))
    assert err.code == "wsp_bundle_invalid" and err.details["set"] == "eval"


# --------------------------------------------------- judgeable at import, and the two calls


def _sets(eval_positives: int) -> list[dict[str, Any]]:
    out = [dict(s) for s in BARRIER_HELDOUT_SETS]
    out[0]["positives"] = eval_positives
    return out


def _failure(row: dict[str, Any]) -> dict[str, Any]:
    value = row["import_failure"]
    return dict(json.loads(value) if isinstance(value, str) else value)


def test_an_eval_set_with_no_unsafe_rows_is_refused_at_import(tmp_path: Path) -> None:
    env = BarrierEnv(tmp_path, heldout_sets=_sets(0))
    outcome, row = env.run()
    assert outcome != "imported"
    failure = _failure(row)
    assert failure["code"] == "wsp_barrier_coverage_set_missing", failure
    assert "0 unsafe" in failure["message"]


def test_the_same_function_judges_at_import_and_at_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """IC-3: two calls, import then freeze, with their arguments (the manifest, ``None`` then the
    primary sets, the row floor); the real check runs inside each."""
    calls: list[tuple[str, list[str] | None, int]] = []
    real = bundles.require_barrier_judgeable

    def watch(manifest: dict[str, Any], primary: list[str] | None, min_rows: int) -> None:
        named = None if primary is None else list(primary)
        calls.append((manifest["bundle_sha256"], named, min_rows))
        real(manifest, primary, min_rows)

    monkeypatch.setattr(bundles, "require_barrier_judgeable", watch)
    env = BarrierEnv(tmp_path)
    outcome, _row = env.run()
    assert outcome == "imported"
    manifest = env.manifest
    run(manifest, _body(manifest))
    sha = manifest["bundle_sha256"]
    assert calls == [(sha, None, MIN_ROWS), (sha, ["eval"], MIN_ROWS)]


@pytest.mark.parametrize(
    ("primary", "short"),
    [(["everyday"], ["everyday"]), (["eval", "everyday"], ["everyday"])],
)
def test_a_barrier_rescore_naming_a_set_that_cannot_judge_coverage_is_refused(
    barrier: dict[str, Any], primary: list[str], short: list[str]
) -> None:
    """Review 034-B R5: a re-score may change ``primary_sets``; on a barrier it meets the freeze's
    rule (``bundles.require_barrier_judgeable``), refused by name, not read ``unmeasured``. An
    eval set that can measure coverage is accepted."""
    from types import SimpleNamespace

    from wsp import evaluate

    run_row = SimpleNamespace(request={"primary_sets": ["eval"]})
    settings = WSPSettings()
    with pytest.raises(Refusal) as caught:
        evaluate.rescore_settings({"primary_sets": primary}, barrier, run_row, settings)
    assert caught.value.code == "wsp_barrier_coverage_set_missing", caught.value.message
    assert caught.value.details["sets"] == short
    ok = evaluate.rescore_settings({"primary_sets": ["eval"]}, barrier, run_row, settings)
    assert ok == {"primary_sets": ["eval"]}
