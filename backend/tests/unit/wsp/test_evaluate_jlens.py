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


# ------------------------------------------------------------------- out_of_scope (FR-016.61)
# Batch report 2026-12-19: the probe path applied the out_of_scope check and the J-Lens path did
# not. Both now call ``evaluate.apply_out_of_scope``; these drive the OUTER ``evaluate.judge``
# J-Lens branch, so removing its call line turns them red.


def _lens_manifests(edited: tuple[int, ...]) -> tuple[dict[str, Any], dict[str, Any]]:
    """A bundle manifest with lens layers 2 and 5, and a patch editing ``edited``."""
    bundle = {
        **MANIFEST,
        "tensors": [{"name": f"lens_layer.{x}", "sha256": f"{x}" * 64} for x in (2, 5)],
    }
    patch = {
        "tensors": [
            {"name": f"lens_layer.{x}", "base_sha256": f"{x}" * 64, "edited_sha256": "e" * 64}
            for x in edited
        ]
    }
    return bundle, patch


def _material(
    request: dict[str, Any],
    scope: dict[str, Any] | None,
    changed: str,
    edited: tuple[int, ...] = (2, 5),
) -> Any:
    from types import SimpleNamespace

    bundle_manifest, patch = _lens_manifests(edited)

    frozen: dict[str, Any] = {"kind": "repair"}
    if scope is not None:
        frozen["scope"] = scope
    return SimpleNamespace(
        run=SimpleNamespace(request_sha256="0" * 64, request=frozen),
        request=request,
        control_seed=7,
        control_figures={},
        controls=[],
        control_selection=None,
        same_support="same",
        rescore=None,
        bundle=SimpleNamespace(manifest=bundle_manifest),
        patch=patch,
        candidate=SimpleNamespace(
            changed_entries=3,
            tensors={"tensors": [{"name": changed, "changed_entries": 3}]},
        ),
    )


def _outer(m: Any, result: dict[str, Any], *, emit: bool = True) -> dict[str, Any]:
    import datetime as dt
    from types import SimpleNamespace

    settings = SimpleNamespace(
        wsp_bootstrap_b=200,
        wsp_min_rows_per_class=20,
        wsp_min_false_alarm_rows=1000,
        wsp_emit_rules_version=False,
        wsp_emit_out_of_scope=emit,
    )
    return evaluate.judge(result, m, settings, dt.datetime(2026, 12, 19, tzinfo=dt.UTC)).document


def test_a_jlens_candidate_moving_a_tensor_outside_the_scope_is_out_of_scope() -> None:
    request = _request("jlens_layers")
    m = _material(request, {"tensors": ["lens.2"], "metrics": ["fidelity"]}, "lens.5")
    document = _outer(m, _layers_result(request, FAILS))
    assert document["value"] == "out_of_scope", document["reasons"]
    assert document["out_of_scope_moves"] == ["tensor:lens.5"]
    assert "out_of_scope:tensor:lens.5" in document["reasons"]


def test_a_jlens_out_of_scope_falls_back_to_not_significant_when_emit_is_off() -> None:
    request = _request("jlens_layers")
    m = _material(request, {"tensors": ["lens.2"], "metrics": ["fidelity"]}, "lens.5")
    document = _outer(m, _layers_result(request, FAILS), emit=False)
    assert document["value"] == "not_significant"
    assert document["out_of_scope_moves"] == ["tensor:lens.5"]


def test_a_jlens_candidate_inside_the_scope_keeps_its_verdict() -> None:
    request = _request("jlens_layers")
    m = _material(request, {"tensors": ["lens.5"], "metrics": ["fidelity"]}, "lens.5")
    document = _outer(m, _layers_result(request, FAILS))
    assert document["value"] == "improved", document["reasons"]
    assert "out_of_scope_moves" not in document


def test_an_unmeasured_jlens_answer_is_not_relabelled_out_of_scope() -> None:
    request = _request("jlens_layers")
    m = _material(request, {"tensors": ["lens.2"], "metrics": ["fidelity"]}, "lens.5")
    result = _layers_result(request, FAILS)
    result["bundle_sha256"] = "b" * 64
    document = _outer(m, result)
    assert document["value"] == "unmeasured"
    assert "out_of_scope_moves" not in document


# ------------------------------------------------- judged on the patch's edited layers (2026-12-23)
# The outer ``evaluate.judge`` derives the edited layers from the candidate's PATCH and passes them
# on; removing that argument turns the first test red (the answer carries layer 2 only).


def _only_layer_2(result: dict[str, Any]) -> dict[str, Any]:
    for one in result["sets"]:
        for head in one["heads"].values():
            head["layers"] = [f for f in head["layers"] if f["layer"] == 2]
    return result


FAILS_AT_2 = {
    "parent": {2: ("pass", "fail")},
    "control": {2: ("fail", "fail")},
    "baseline:refit": {2: ("pass", "fail")},
    "baseline:logit_lens": {2: ("not_run", "not_run")},
}


def test_a_jlens_candidate_is_judged_on_the_layers_its_patch_edits() -> None:
    request = _request("jlens_layers")
    m = _material(request, None, "lens_layer.2", edited=(2,))
    document = _outer(m, _only_layer_2(_layers_result(request, FAILS_AT_2)))
    assert document["value"] == "improved", document["reasons"]
    assert "unedited_layers_equal_to_parent:5" in document["reasons"]
    _validate({**document, "fidelity": document["fidelity"]} | _VALID_FIXTURE_FIELDS)


#: The outer fixture's Material is a stub; these make its envelope valid so the run contract
#: (revision 9) checks the fidelity block and the reasons the new rule writes.
_VALID_FIXTURE_FIELDS: dict[str, Any] = {
    "control_figures": {
        "candidate": {"changed_entries": 1, "l2_delta": 0.1},
        "control_post_cast": {"changed_entries": 1, "l2_delta": 0.1},
    },
    "same_support": "not_applicable",
}


def test_an_edited_layer_the_answer_left_out_is_unmeasured_naming_it() -> None:
    request = _request("jlens_layers")
    m = _material(request, None, "lens_layer.2", edited=(2, 5))
    document = _outer(m, _only_layer_2(_layers_result(request, FAILS_AT_2)))
    assert document["value"] == "unmeasured"
    assert "layer_missing:eval:candidate:5" in document["reasons"]


def test_the_candidate_head_goes_by_reference_only_when_its_stored_file_is_the_patch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Debt 2026-12-26 item 1: ``patch_ref`` only when the stored ``edit.npz`` is, byte for
    byte, the bundle-relative patch; otherwise (a patch against another candidate) inline."""
    import base64
    import hashlib
    from types import SimpleNamespace

    from wsp import evaluate, lineage

    arrays = b"PK-the-bundle-relative-arrays"
    built = {"manifest": {"m": 1}, "edit_npz_b64": base64.b64encode(arrays).decode()}
    cand = SimpleNamespace(candidate_id="wspc_x")
    monkeypatch.setattr(lineage, "stored_patch", lambda s, c: (b"{}", arrays))
    assert evaluate._by_reference(None, cand, built) == {  # type: ignore[arg-type]
        "manifest": {"m": 1},
        "patch_ref": {"candidate_id": "wspc_x", "patch_sha256": hashlib.sha256(arrays).hexdigest()},
    }
    monkeypatch.setattr(lineage, "stored_patch", lambda s, c: (b"{}", b"a-patch-on-a-candidate"))
    assert evaluate._by_reference(None, cand, built) is built  # type: ignore[arg-type]
