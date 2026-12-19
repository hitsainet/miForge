"""Feature 025 (FTASKS 4.4): ``evaluate_jlens.judge`` on J-Lens answers.

- ``jlens_layers``: the gate checks decide (``verdict.decide_fidelity``); the document records
  ``primary_metric: fidelity``, an empty ``per_set`` and the ``fidelity`` block, and validates
  against the run contract (revision 9).
- ``jlens_watchlist``: judged like a probe (operator, 2026-12-19): bars cut from each head's
  calibration negatives, recall at that bar against the parent, control and baselines.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np
import pytest

from wsp import evaluate, evaluate_jlens, verdict
from wsp.weight_ops.hashing import jcs_sha256

SHA = "a" * 64
ROWS = 40


def _sets() -> list[dict[str, Any]]:
    return [
        {"name": n, "view_id": f"v-{n}", "role": r, "rows": k, "row_ids_sha256": c * 64}
        for n, r, k, c in (
            ("eval", "eval", ROWS, "1"),
            ("everyday", "everyday_text", 1200, "2"),
            ("nonsense", "nonsense_text", 1200, "3"),
            ("calibration", "calibration", 400, "4"),
        )
    ]


def _request(kind: str) -> dict[str, Any]:
    labels = [
        "parent",
        "candidate",
        "control",
        *(f"baseline:{b}" for b in evaluate.JLENS_BASELINES[kind]),
    ]
    return {
        "kind": evaluate.JLENS_REQUEST_KIND,
        "bundle_kind": kind,
        "bundle_sha256": SHA,
        "heldout_ref": {"owner": "miworkbench", "sets": _sets()},
        "heads": [{"label": x} for x in labels],
        "primary_sets": ["eval"],
    }


def _layer(layer: int, statuses: tuple[str, str], kl: float, n: int) -> dict[str, Any]:
    rng = np.random.default_rng(layer)
    return {
        "layer": layer,
        "checks": [
            {"check": "structural", "status": statuses[0], "detail": ""},
            {"check": "envelope", "status": statuses[1], "detail": ""},
        ],
        "band": dict.fromkeys(
            (
                "kurtosis",
                "autocorrelation",
                "autocorrelation_null",
                "excess_autocorrelation",
                "effective_dimensionality",
                "excess_fve",
            )
        ),
        "diagnostics": {"kl_to_model_mean": kl, "top1_agreement": 0.5, "topk_overlap": None},
        "rows": {
            "kl_to_model": list(kl + 0.01 * rng.normal(size=n)),
            "top1_agreement": [float(x) for x in rng.integers(0, 2, size=n)],
        },
    }


FAILS = {
    "parent": {2: ("pass", "fail")},
    "candidate": {},
    "control": {2: ("fail", "fail")},
    "baseline:refit": {2: ("pass", "fail")},
    "baseline:logit_lens": {5: ("fail", "fail")},
}


def _layers_result(
    request: dict[str, Any], fails: dict[str, dict[int, tuple[str, str]]]
) -> dict[str, Any]:
    sets = []
    for s in request["heldout_ref"]["sets"]:
        n = ROWS if s["role"] != "calibration" else 0
        heads = {
            h["label"]: {
                "layers": [
                    _layer(layer, fails.get(h["label"], {}).get(layer, ("pass", "pass")), 1.0, n)
                    for layer in (2, 5)
                ]
            }
            for h in request["heads"]
        }
        sets.append(
            {k: s[k] for k in ("name", "view_id", "role", "row_ids_sha256")}
            | {"scored_row_ids_sha256": s["row_ids_sha256"], "rows": n, "heads": heads}
        )
    return {
        "kind": evaluate_jlens.RESULT_KIND,
        "bundle_kind": request["bundle_kind"],
        "bundle_sha256": SHA,
        "heldout_ref_sha256": jcs_sha256(request["heldout_ref"]),
        "layers": [2, 5],
        "sets": sets,
        "scored_at": "2026-12-19T00:00:00Z",
        "call_id": "wsc_0123456789ab",
    }


MANIFEST = {"identity": {"layers": [2, 5]}, "operating_point": {"target_fpr": 0.01}}


def _doc(value: str, reasons: list[str], agree: bool) -> dict[str, Any]:
    return {
        "verdict_id": "wspv_000000000000",
        "value": value,
        "reasons": reasons,
        "request_sha256": SHA,
        "statistic": "paired_bootstrap",
        "B": 200,
        "seed": 1,
        "ci": 0.95,
        "control_seed": 1,
        "control_figures": {
            "candidate": {"changed_entries": 1, "l2_delta": 0.1},
            "control_post_cast": {"changed_entries": 1, "l2_delta": 0.1},
        },
        "primary_metric": "auroc",
        "scorer": {
            "owner": "miworkbench",
            "contract": "miworkbench-wsp-scoring-v1",
            "call_id": "wsc_0123456789ab",
            "metrics_agree": agree,
        },
        "guarded_comparisons": 0,
        "completeness": {"ok": False, "missing": []},
        "per_set": [],
        "evaluated_at": "2026-12-19T00:00:00Z",
    }


def _judge(
    result: dict[str, Any], request: dict[str, Any], **kw: Any
) -> tuple[dict[str, Any], Any]:
    return evaluate_jlens.judge(
        result,
        request,
        MANIFEST,
        changed_entries=kw.get("changed", 3),
        seed=1,
        b=200,
        min_rows=20,
        min_false_alarm_rows=1000,
        doc=_doc,
        set_verdict=evaluate._set_verdict,
    )


def _validate(document: dict[str, Any]) -> None:
    from jsonschema import Draft202012Validator

    from wsp.schemas import RUN, schema_dir

    root = json.loads((schema_dir() / RUN).read_text())
    errors = sorted(
        e.message
        for e in Draft202012Validator(
            {"$defs": root["$defs"], "$ref": "#/$defs/Verdict"}
        ).iter_errors(document)
    )
    assert not errors, errors


def test_a_lens_that_passes_every_check_the_parent_fails_is_improved() -> None:
    request = _request("jlens_layers")
    document, scores = _judge(_layers_result(request, FAILS), request)
    assert document["value"] == "improved", document["reasons"]
    assert document["primary_metric"] == "fidelity"
    assert document["per_set"] == [] and scores == []
    block = document["fidelity"]
    assert block["layers"] == [2, 5]
    (eval_set,) = [s for s in block["per_set"] if s["name"] == "eval"]
    assert eval_set["primary"] is True
    assert (
        eval_set["failing_checks"]["candidate"] == 0 and eval_set["failing_checks"]["parent"] == 1
    )
    assert eval_set["checks"]["parent"]["2"] == {"structural": "pass", "envelope": "fail"}
    assert {d["metric"] for d in eval_set["diagnostics"]} == {"kl_to_model_mean", "top1_agreement"}
    assert all(d["diagnostic"] is True for d in eval_set["diagnostics"])
    _validate(document)


def test_a_check_the_candidate_newly_fails_is_regressed() -> None:
    request = _request("jlens_layers")
    fails = copy.deepcopy(FAILS)
    fails["candidate"] = {5: ("fail", "pass")}
    document, _ = _judge(_layers_result(request, fails), request)
    assert document["value"] == "regressed"
    _validate(document)


def test_an_answer_for_another_bundle_is_unmeasured() -> None:
    request = _request("jlens_layers")
    result = _layers_result(request, FAILS)
    result["bundle_sha256"] = "b" * 64
    document, _ = _judge(result, request)
    assert document["value"] == "unmeasured"
    assert document["reasons"][0] == "scorer_contract_invalid"


def test_a_missing_head_is_a_contract_problem() -> None:
    request = _request("jlens_layers")
    result = _layers_result(request, FAILS)
    del result["sets"][0]["heads"]["control"]
    assert evaluate_jlens.contract_problem(result, request) is not None


def test_the_fidelity_path_calls_decide_fidelity_once(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[int]] = []
    real = verdict.decide_fidelity

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(list(kwargs["layers"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(verdict, "decide_fidelity", spy)
    request = _request("jlens_layers")
    _judge(_layers_result(request, FAILS), request)
    assert seen == [[2, 5]]


# ----------------------------------------------------------------------------- watchlist


def _watch_result(
    request: dict[str, Any], gaps: dict[str, float], *, scores: bool = True
) -> dict[str, Any]:
    sets = []
    for s in request["heldout_ref"]["sets"]:
        n = {"eval": 400, "everyday": 1200, "nonsense": 1200, "calibration": 400}[s["name"]]
        rng = np.random.default_rng(len(s["name"]))
        ys = (
            (np.arange(n) % 2 == 0).astype(int)
            if s["role"] in ("eval", "calibration")
            else np.zeros(n, int)
        )
        noise = rng.normal(size=n)
        heads = {}
        for h in request["heads"]:
            figures: dict[str, Any] = {
                "thresholds": [0.0],
                "realised_rates": [0.0],
                "row_fired": [[0]] * n,
            }
            if scores:
                figures["scores"] = list(noise + gaps[h["label"]] * ys)
                figures["labels"] = [int(y) for y in ys]
            heads[h["label"]] = {"watchlist": figures}
        sets.append(
            {k: s[k] for k in ("name", "view_id", "role", "row_ids_sha256")}
            | {"scored_row_ids_sha256": s["row_ids_sha256"], "rows": n, "heads": heads}
        )
    return {
        "kind": evaluate_jlens.RESULT_KIND,
        "bundle_kind": "jlens_watchlist",
        "bundle_sha256": SHA,
        "heldout_ref_sha256": jcs_sha256(request["heldout_ref"]),
        "layers": [2, 5],
        "sets": sets,
        "scored_at": "2026-12-19T00:00:00Z",
        "call_id": "wsc_0123456789ab",
    }


GAPS = {
    "parent": 1.0,
    "candidate": 3.0,
    "control": 1.0,
    "baseline:diff_of_means": 1.2,
    "baseline:threshold_recut": 1.0,
}


def test_a_watchlist_is_judged_like_a_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    real = verdict.decide

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["bundle_kind"])
        return real(*args, **kwargs)

    monkeypatch.setattr(verdict, "decide", spy)
    request = _request("jlens_watchlist")
    document, scores = _judge(_watch_result(request, GAPS), request)
    assert seen == ["jlens_watchlist"]
    assert document["value"] == "improved", document["reasons"]
    assert document["primary_metric"] == "auroc" and "fidelity" not in document
    eval_set = next(s for s in document["per_set"] if s["name"] == "eval")
    cand = next(h for h in eval_set["heads"] if h["label"] == "candidate")
    assert cand["bar"]["source"] == evaluate_jlens.BAR_SOURCE and cand["bar"]["target_fpr"] == 0.01
    assert [n for n, _ in scores] == ["eval", "everyday", "nonsense"]
    _validate(document)


def test_a_watchlist_no_better_than_the_parent_is_not_improved() -> None:
    request = _request("jlens_watchlist")
    document, _ = _judge(_watch_result(request, {**GAPS, "candidate": 1.0}), request)
    assert document["value"] in {"not_significant", "regressed"}


def test_the_bar_is_cut_from_the_calibration_negatives() -> None:
    request = _request("jlens_watchlist")
    result = _watch_result(request, GAPS)
    sets, reason = evaluate_jlens.watchlist_answer(result, MANIFEST)
    assert reason is None and sets is not None
    cal = next(s for s in result["sets"] if s["role"] == "calibration")
    figures = cal["heads"]["candidate"]["watchlist"]
    neg = np.asarray(figures["scores"], np.float32)[np.asarray(figures["labels"]) == 0]
    assert sets[0]["bars"]["candidate"]["threshold"] == evaluate_jlens.cut_bar(neg, 0.01)


def test_a_watchlist_answer_without_row_scores_is_unmeasured() -> None:
    request = _request("jlens_watchlist")
    document, scores = _judge(_watch_result(request, GAPS, scores=False), request)
    assert document["value"] == "unmeasured" and scores == []
    assert document["reasons"][0].startswith("watchlist_scores_missing:")


def test_the_client_and_evaluate_name_one_jlens_request_kind() -> None:
    from clients import miworkbench

    assert miworkbench.JLENS_REQUEST_KIND == evaluate.JLENS_REQUEST_KIND
