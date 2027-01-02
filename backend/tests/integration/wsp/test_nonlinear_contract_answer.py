"""071's scorer answer, contract-shaped, judged end to end (034 FTASKS 7.3; ENH-019).

``test_scripted_session_nonlinear`` stands in for the nonlinear contract parts
(``provisional_part``): its bundle ids and its stub's answers are not contract-shaped. Here nothing
is stood in. The bundle carries a contract-shaped id, the scorer checks every request against the
VENDORED ``nonlinear_request`` part, and answers in the full ``nonlinear_response`` shape
(``bundle_kind``, ``device``, the nonlinear ``function`` block and, on a barrier, its figures),
itself checked against that part. The client's own validator reads the same file, then the real
``contract_problem``, metric guard, judge and store run.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest

from core import runtime_settings
from tests.integration.wsp.test_dispatch import build_world
from tests.integration.wsp.test_evaluate import _validate_verdict
from tests.integration.wsp.test_runs_lifecycle import _store
from tests.integration.wsp.test_scripted_session_nonlinear import (
    BARRIER_K,
    MLP_REFIT,
    BarrierEv,
    BarrierStub,
    K,
    MlpEv,
    barrier_heldout_sets,
    mlp_truth,
)
from tests.support.fake_miworkbench import FakeScorer, contract_errors, evaluate_heldout_sets
from wsp import evaluate
from wsp.fixture_bundle import make_barrier_bundle, make_mlp_bundle
from wsp.settings import get_wsp_settings

#: The contract's id pattern (``wsb_`` and 12 hex digits); the fixtures' default ids miss it.
BUNDLE_ID = "wsb_0123456789ab"
RESPONSE_KIND = "miworkbench.nonlinear-wsp-score-result/v1"


def _function(manifest: dict[str, Any]) -> dict[str, Any]:
    """The answer's ``function`` block, read off the bundle's manifest as 071 reads it."""
    function = manifest["function"]
    head = function.get("mlp_probe") or function["barrier"]
    pooled = function.get("mlp_probe") or {}
    out = {
        "rule": pooled.get("rule", "max"),
        "params": {},
        "layer": 12,
        "scope": "all",
        "skip_template_prefix": False,
        "architecture": "mlp" if manifest["bundle_kind"] == "mlp_probe" else "barrier_mlp",
        "activation": head["activation"],
        "widths": list(head["widths"]),
        "norm": head["norm"],
        "norm_eps": head["norm_eps"],
    }
    if manifest["bundle_kind"] == "barrier_probe":
        out["barrier"] = {
            "barriers": [f"b{k}" for k in range(BARRIER_K)],
            "kappa": head["kappa"],
            "delta": head["delta"],
            "merge": head["merge"],
            "score": "max_violation",
        }
    return out


@dataclass
class ContractScorer:
    """071 as the vendored contract describes it: a request that breaks the contract is refused,
    and an answer that breaks it fails the test (unless ``tamper`` broke it on purpose)."""

    manifest: dict[str, Any]
    score: Callable[[dict[str, Any]], dict[str, Any]]
    tamper: Callable[[dict[str, Any]], Any] | None = None
    requests: list[dict[str, Any]] = field(default_factory=list)
    answers: list[dict[str, Any]] = field(default_factory=list)

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            assert contract_errors("nonlinear_request", body) == []
            self.requests.append(body)
            answer = {
                **self.score(body),
                "kind": RESPONSE_KIND,
                "bundle_kind": body["bundle_kind"],
                "device": "cpu",
                "function": _function(self.manifest),
            }
            assert contract_errors("nonlinear_response", answer) == []
            if self.tamper is not None:
                self.tamper(answer)
            self.answers.append(answer)
            return httpx.Response(200, json=answer)

        return httpx.MockTransport(handler)


@pytest.fixture()
def contract_mlp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[MlpEv]:
    monkeypatch.setattr(runtime_settings, "_overrides", {"wsp_mlp_enabled": True})
    monkeypatch.setenv("WSP_BOOTSTRAP_B", "200")
    monkeypatch.setenv("WSP_CONTROL_DIRECTIONS", str(K))
    world = build_world(
        tmp_path,
        monkeypatch,
        maker=lambda root: make_mlp_bundle(
            root, rule="max", heldout_sets=evaluate_heldout_sets(), rows=60, bundle_id=BUNDLE_ID
        ),
    )
    yield MlpEv(world, _store(world, tmp_path), tmp_path)
    world.engine.dispose()
    get_wsp_settings.cache_clear()


def _mlp_scorer(ev: MlpEv, **options: Any) -> ContractScorer:
    return ContractScorer(
        ev.manifest, FakeScorer(ev.manifest["heldout_ref"], mlp_truth()).score, **options
    )


def _stored(ev: MlpEv, cid: str) -> list[Any]:
    import sqlalchemy as sa

    with ev.world.engine.connect() as conn:
        return list(
            conn.execute(
                sa.text("SELECT value FROM mf_wsp_verdicts WHERE candidate_id = :c"), {"c": cid}
            ).scalars()
        )


@pytest.mark.parametrize("directions", [K, 6], ids=["one_call", "split"])
def test_a_contract_shaped_mlp_answer_is_judged_and_stored(
    contract_mlp: MlpEv, directions: int
) -> None:
    """The verdict's figures are the answer's own, on every set and head; with six control
    directions the request is over 071's 16 heads and goes out as two contract-shaped calls."""
    cid, sha = contract_mlp.candidate()
    scorer = _mlp_scorer(contract_mlp)
    verdict = contract_mlp.evaluate(cid, sha, scorer, wsp_control_directions=directions)
    assert len(scorer.requests) == (1 if directions == K else 2)
    assert verdict["value"] == "improved", verdict["reasons"]
    assert verdict["completeness"] == {"ok": True, "missing": []}
    assert verdict["scorer"]["metrics_agree"] is True
    assert verdict["scorer"]["call_id"] == scorer.answers[0]["call_id"]
    _validate_verdict(verdict)
    answered: dict[tuple[str, str], float | None] = {}
    for answer in scorer.answers:
        for one in answer["sets"]:
            for label, figures in (one.get("metrics") or {}).items():
                answered[(one["name"], label)] = figures["auroc"]
    judged = {(s["name"], h["label"]): h["auroc"] for s in verdict["per_set"] for h in s["heads"]}
    assert judged == pytest.approx(answered)
    assert ("eval", MLP_REFIT) in judged
    assert _stored(contract_mlp, cid) == ["improved"]


@pytest.mark.parametrize("missing", ["device", "bundle_kind", "function"])
def test_an_mlp_answer_missing_a_nonlinear_field_is_unmeasured(
    contract_mlp: MlpEv, missing: str
) -> None:
    """The nonlinear RESPONSE part is what the client checks: each field here is one the linear
    answer lacks or shapes differently, and an answer without it is never judged."""
    cid, sha = contract_mlp.candidate()
    verdict = contract_mlp.evaluate(
        cid, sha, _mlp_scorer(contract_mlp, tamper=lambda answer: answer.pop(missing))
    )
    assert verdict["value"] == "unmeasured"
    assert verdict["reasons"][0] == "scorer_contract_invalid", verdict["reasons"]


@pytest.mark.parametrize(("directions", "cap"), [(K, 40), (12, 8)], ids=["one_call", "split"])
def test_a_contract_shaped_barrier_answer_is_judged_and_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, directions: int, cap: int
) -> None:
    """The same for a barrier bundle, whole and split: every call, with its label counts and its
    per-barrier figures, holds to the contract, and the merged answer reaches the barrier
    verdict."""
    monkeypatch.setattr(runtime_settings, "_overrides", {"wsp_barrier_enabled": True})
    monkeypatch.setenv("WSP_BOOTSTRAP_B", "200")
    monkeypatch.setenv("WSP_CONTROL_DIRECTIONS", str(K))
    world = build_world(
        tmp_path,
        monkeypatch,
        maker=lambda root: make_barrier_bundle(
            root,
            k=BARRIER_K,
            heldout_sets=barrier_heldout_sets(),
            rows=60,
            bundle_id=BUNDLE_ID,
        ),
    )
    world.body = {**world.body, "barrier_objective": "fewer_false_fires"}
    ev = BarrierEv(world, _store(world, tmp_path), tmp_path)
    try:
        cid, sha = ev.candidate()
        stub = BarrierStub(ev.manifest["heldout_ref"], "fewer_false_fires")
        scorer = ContractScorer(ev.manifest, stub.answer)
        verdict = ev.evaluate(
            cid, sha, scorer, wsp_control_directions=directions, wsp_score_max_heads_per_call=cap
        )
        assert (len(scorer.requests) > 1) == (cap == 8)
        assert all(r["kind"] == evaluate.NONLINEAR_REQUEST_KIND for r in scorer.requests)
        assert verdict["value"] == "improved", verdict["reasons"]
        assert verdict["primary_metric"] == "barrier"
        assert verdict["barrier"]["floor_failed"] == []
        _validate_verdict(verdict)
        assert _stored(ev, cid) == ["improved"]
    finally:
        world.engine.dispose()
        get_wsp_settings.cache_clear()
