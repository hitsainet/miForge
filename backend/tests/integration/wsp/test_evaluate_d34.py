"""016 A2 D34/D35 wiring in ``judge`` (FTASKS 31.1 to 31.4, 31.7): the answer's slices, the
tau_ret setting, the frozen guards, the request's min_gain_pp and eta_twin reach the stored
verdict document, and the document validates against the run contract. ``judge`` is driven with
the fake scorer's real answer (the scoring contract carries no ``slices`` yet)."""

# ruff: noqa: F811 - ``ev`` is test_evaluate's fixture, imported and used by name
from __future__ import annotations

from typing import Any

from tests.integration.wsp.test_evaluate import Ev, _validate_verdict, ev, scorer  # noqa: F401
from wsp.settings import get_wsp_settings


def _judge(
    ev: Ev,
    *,
    request: dict[str, Any] | None = None,
    slices: bool = False,
    shift: float = 0.0,
    **settings: Any,
):
    from wsp import evaluate
    from wsp.models import WspCandidate

    if not hasattr(ev, "_d34_cid"):
        ev._d34_cid = ev.candidate()[0]  # type: ignore[attr-defined]
    cid = ev._d34_cid  # type: ignore[attr-defined]
    over = {"miworkbench_api_url": "http://x", **settings}
    config = get_wsp_settings().model_copy(update=over)
    with ev.world.factory() as session:
        candidate = session.get(WspCandidate, cid)
        assert candidate is not None
        m = evaluate.material(session, config, candidate)
        if request is not None:
            m.run.request = {**m.run.request, **request}
        answer = scorer(ev).score(m.request)
        if shift:
            # The candidate's scores and bar moved by one constant: ranks and metrics unchanged,
            # eta_twin pushed towards 0 (most of the change is the constant offset).
            for one in answer["sets"]:
                if "scores" in one:
                    one["scores"]["candidate"] = [v + shift for v in one["scores"]["candidate"]]
                one["bars"]["candidate"]["threshold"] += shift
        if slices:
            for one in answer["sets"]:
                if one["name"] == "eval":
                    one["slices"] = {
                        "column": "source",
                        "ids": [f"s{i % 4}" for i in range(len(one["labels"]))],
                    }
        return evaluate.judge(answer, m, config, evaluate.utcnow()).document


def test_the_answers_slices_are_the_retention_components(ev: Ev) -> None:
    document = _judge(ev, slices=True)
    names = [c["component"] for c in document["retention"]["components"]]
    assert names == ["eval/s0", "eval/s1", "eval/s2", "eval/s3"]
    document["verdict_id"] = "wspv_000000000000"
    _validate_verdict(document)


def test_tau_ret_comes_from_the_frozen_guard_and_else_the_setting(ev: Ev) -> None:
    frozen = _judge(ev, wsp_tau_ret_pp=4.0)
    assert frozen["retention"]["tau_ret_pp"] == 2.0  # the request froze 2 pp at freeze
    assert frozen["guards"]["origin"] == "frozen"
    before = _judge(ev, request={"guards": None}, wsp_tau_ret_pp=4.0)
    assert before["retention"]["tau_ret_pp"] == 4.0
    assert before["guards"] == {"origin": "pre_registration", "evaluated": [], "unregistered": []}


def test_the_verdict_evaluates_exactly_the_frozen_guards(ev: Ev) -> None:
    only = [{"metric": "retention", "set": "*", "tolerance": 0.5, "from": "request"}]
    document = _judge(ev, request={"guards": only})
    assert document["guards"]["evaluated"] == [{**only[0], "status": "held"}]
    assert document["retention"]["tau_ret_pp"] == 0.5


def test_the_requests_min_gain_reaches_the_value(ev: Ev) -> None:
    assert _judge(ev)["value"] == "improved"
    document = _judge(ev, request={"min_gain_pp": 50.0})
    assert document["min_gain_pp"] == 50.0
    assert document["value"] == "not_significant"
    assert "eval:auroc_not_above_parent" in document["reasons"]
    cells = {(c["min_gain_pp"], c["tau_ret_pp"]): c["value"] for c in document["sensitivity_grid"]}
    assert len(cells) == 16 and cells[(0.0, 2.0)] == "improved"


def test_eta_twin_is_reported_per_primary_set_and_gates_only_when_on(ev: Ev) -> None:
    document = _judge(ev)
    assert document["twin"]["gating"] is False
    assert set(document["twin"]["eta"]) == {"eval"}
    eval_set = next(s for s in document["per_set"] if s["name"] == "eval")
    assert eval_set["eta_twin"] == document["twin"]["eta"]["eval"]
    assert "eta_twin" not in next(s for s in document["per_set"] if s["name"] == "everyday")


def test_with_the_setting_on_the_twin_gate_reaches_the_stored_value(ev: Ev) -> None:
    """A2 review 2026-12-19: ``judge`` passes WSP_TWIN_GATES to ``decide`` (hard-wiring it off
    survived every test). The candidate's scores are moved by a constant, so eta_twin < 0.5 while
    the AUROC win stands: improved with the setting off, blocked with it on."""
    off = _judge(ev, shift=100.0)
    assert off["value"] == "improved" and off["twin"]["eta"]["eval"] < 0.5
    on = _judge(ev, shift=100.0, wsp_twin_gates=True)
    assert on["twin"]["gating"] is True
    assert on["value"] != "improved"
    assert "eval:twin_constant_offset" in on["reasons"]
