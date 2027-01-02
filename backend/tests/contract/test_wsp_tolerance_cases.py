"""The shared WSP scoring tolerance cases (ENH-018 028, FR-028.24; FTDD §3.1; push 028-0).

``docs/schemas/wsp-scoring-tolerance-cases.json`` is miForge-owned and miWorkbench vendors it
byte-identical (``test_schema_sync.py``). This file pins three things:

1. the committed file is exactly what ``tests/support/wsp_reference.py`` builds, so its expected
   values are the float64 reference's and nobody edits them by hand;
2. miForge's own evaluator (``wsp/weight_ops/evaluator.py``) reaches every case's verdict under the
   file's rule, row by row (task 9.4 moves the rule into the parity function itself);
3. the file can tell an honest float32 implementation from a wrong one: a float32 pipeline
   passes every ``pass`` case under the relative rule, while the absolute-only rule of today's
   bundles (F-12) refuses it on the large-score regime.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from core.errors import Refusal
from tests.support import wsp_reference as ref
from wsp.weight_ops import evaluator as ev
from wsp.weight_ops.tensor import from_array

DOC = json.loads(ref.CASES_FILE.read_text(encoding="utf-8"))
CASES = DOC["cases"]


def test_the_file_is_the_reference_build() -> None:
    assert ref.CASES_FILE.read_text(encoding="utf-8") == ref.render(ref.build()), (
        "wsp-scoring-tolerance-cases.json differs from tests/support/wsp_reference.py's build; "
        "regenerate with `python -m tests.support.wsp_reference --write` from backend/"
    )


def test_the_file_states_the_rule_and_covers_every_regime() -> None:
    assert DOC["rule"] == ref.RULE_TEXT
    assert (DOC["tolerance"], DOC["relative_tolerance"]) == (1e-5, 1e-5)
    rules = {c["rule"] for c in CASES if c["verdict"] == "pass"}
    assert rules == set(ev.RULES), "every pooling rule needs a pass case"
    assert set(ref.RULES) == set(ev.RULES), "the reference and the evaluator name the same rules"
    longest = max(max(np.diff(c["offsets"])) for c in CASES)
    assert longest >= 2000
    assert {c["verdict"] for c in CASES} == {"pass", "fail"}
    assert sum(c["verdict"] == "fail" for c in CASES) >= 3
    assert any(c["head"]["std"][0] == 0.0 for c in CASES)
    assert any(c["head"]["std"][0] == pytest.approx(1e-6) for c in CASES)
    assert len(CASES) == len({c["id"] for c in CASES})


def _evaluator_scores(case: dict[str, Any]) -> list[float]:
    z = ref.decode_activations(case)
    head = case["head"]
    tensors_head = ev.LinearHead(
        np.asarray(head["weight"], dtype=np.float64),
        float(head["bias"]),
        np.asarray(head["mean"], dtype=np.float64),
        np.asarray(head["std"], dtype=np.float64),
        np.asarray(head["attention_query"], dtype=np.float64),
    )
    out = []
    for r in case["rows"]:
        seg = z[case["offsets"][r] : case["offsets"][r + 1]].astype(np.float64)
        s = tensors_head.standardise(seg)
        scores = s @ tensors_head.weight + tensors_head.bias
        logits = s @ tensors_head.attention_query if case["rule"] == "attention" else None
        value = ev.combine(
            case["rule"], scores, attention_logits=logits, tau=case["tau"], window=case["window"]
        )
        out.append(float(np.float32(value)))
    return out


def _verdict(case: dict[str, Any], got: list[float], tol: float, rtol: float) -> str:
    ok = all(ref.passes(g, case["expected_f64"][i], tol, rtol) for i, g in enumerate(got))
    return "pass" if ok else "fail"


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_the_evaluator_reaches_every_verdict(case: dict[str, Any]) -> None:
    got = _evaluator_scores(case)
    assert _verdict(case, got, DOC["tolerance"], DOC["relative_tolerance"]) == case["verdict"]


def _float32_pipeline(case: dict[str, Any]) -> list[float]:
    """Everything in float32, as a torch scorer computes it (miWorkbench's side, F-12)."""
    z = ref.decode_activations(case).astype(np.float32)
    h = {k: np.asarray(v, dtype=np.float32) for k, v in case["head"].items()}
    degenerate = np.abs(h["std"]) <= np.float32(ref.EPS)
    divisor = np.where(degenerate, np.float32(1), h["std"])
    out = []
    for r in case["rows"]:
        seg = z[case["offsets"][r] : case["offsets"][r + 1]]
        s = np.where(degenerate, np.float32(0), (seg - h["mean"]) / divisor).astype(np.float32)
        scores = (s @ h["weight"] + h["bias"]).astype(np.float32)
        rule = case["rule"]
        if rule in ("softmax", "attention"):
            logits = (
                scores / np.float32(case["tau"]) if rule == "softmax" else s @ h["attention_query"]
            )
            e = np.exp((logits - logits.max()).astype(np.float32))
            value = np.float32((e / e.sum(dtype=np.float32) * scores).sum(dtype=np.float32))
        elif rule == "mean":
            value = scores.mean(dtype=np.float32)
        elif rule == "max":
            value = scores.max()
        elif rule == "last":
            value = scores[-1]
        else:
            w = case["window"]
            if scores.size <= w:
                value = scores.mean(dtype=np.float32)
            else:
                c = np.concatenate([[np.float32(0)], np.cumsum(scores, dtype=np.float32)])
                value = ((c[w:] - c[:-w]) / np.float32(w)).max()
        out.append(float(value))
    return out


def test_an_honest_float32_scorer_passes_the_relative_rule_and_fails_the_absolute_one() -> None:
    pass_cases = [c for c in CASES if c["verdict"] == "pass"]
    for case in pass_cases:
        got = _float32_pipeline(case)
        assert _verdict(case, got, DOC["tolerance"], DOC["relative_tolerance"]) == "pass", case[
            "id"
        ]
    refused_by_absolute = [
        c["id"] for c in pass_cases if _verdict(c, _float32_pipeline(c), 1e-5, 0.0) == "fail"
    ]
    assert refused_by_absolute, "the cases do not show the absolute-only rule's false refusals"
    assert all("w1_large" in i for i in refused_by_absolute), refused_by_absolute


# ----------------------------------------------------- task 9.4: the rule lives in evaluator.parity


def _bundle_parts(
    case: dict[str, Any], scores: list[float], tolerance: float, relative_tolerance: float | None
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    """The case as a bundle's function, tensors and practice files, as ``bundles.py`` passes
    them."""
    head = case["head"]
    tensors = {
        name: from_array(np.asarray(head[name], dtype=np.float32))
        for name in ("weight", "mean", "std", "attention_query")
    }
    tensors["bias"] = from_array(np.asarray([head["bias"]], dtype=np.float32))
    parity_spec: dict[str, Any] = {"rows": case["rows"], "scores": scores, "tolerance": tolerance}
    if relative_tolerance is not None:
        parity_spec["relative_tolerance"] = relative_tolerance
    function = {
        "kind": "linear_probe/v1",
        "linear_probe": {
            "rule": case["rule"],
            "params": {"tau": case["tau"], "window": case["window"]},
        },
        "parity": parity_spec,
    }
    activations = ref.decode_activations(case)
    return function, tensors, activations, np.asarray(case["offsets"], dtype=np.int64)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_the_parity_function_reaches_every_verdict(case: dict[str, Any]) -> None:
    """``evaluator.parity`` itself, fed the file's rule, reaches each case's verdict."""
    parts = _bundle_parts(case, case["expected_f64"], DOC["tolerance"], DOC["relative_tolerance"])
    report = ev.parity(*parts)
    assert report.ok == (case["verdict"] == "pass")
    assert report.relative_tolerance == DOC["relative_tolerance"]


def test_the_long_row_softmax_case_passes_with_rtol_and_fails_without() -> None:
    """F-12: at |score| ~ 905 a float32 result is quantised at ~6e-5, so even miForge's own
    evaluator misses the float64 reference by more than the absolute 1e-5. The relative term
    admits it; 0 (also the value when the bundle omits the key) refuses it."""
    case = next(c for c in CASES if c["id"] == "softmax_w1_large")
    expected = case["expected_f64"]
    with_rtol = ev.parity(*_bundle_parts(case, expected, 1e-5, 1e-5))
    assert with_rtol.ok
    assert with_rtol.worst_bound > with_rtol.worst_abs_diff
    without = ev.parity(*_bundle_parts(case, expected, 1e-5, 0.0))
    assert not without.ok
    omitted = ev.parity(*_bundle_parts(case, expected, 1e-5, None))
    assert not omitted.ok and omitted.relative_tolerance == 0.0
    with pytest.raises(Refusal) as refused:
        ev.require_parity(without)
    assert refused.value.code == "wsp_bundle_parity_failed"


def test_the_worst_row_is_ranked_by_its_allowance_not_its_difference() -> None:
    """Row 1 (|s| ~ 905) differs more in absolute terms; row 0 is nearer its own bound."""
    case = next(c for c in CASES if c["id"] == "softmax_w1_large")
    got = ev.parity(*_bundle_parts(case, case["expected_f64"], 1e-5, 1e-5)).scores
    expected = [got[0] + 9e-6 + 1e-5 * abs(got[0]) * 0.9, got[1] + 1e-4]
    report = ev.parity(*_bundle_parts(case, expected, 1e-5, 1e-5))
    assert report.ok
    assert report.worst_row == case["rows"][0]
