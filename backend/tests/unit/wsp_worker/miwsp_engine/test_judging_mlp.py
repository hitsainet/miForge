"""Feature 034 (FTASKS 2.6): an MLP head is judged as a probe, through ``wsp_worker.kinds``.

- the judging section reaches the editor for an ``mlp_probe`` bundle;
- an affine edit of the OUTPUT layer (a shift of its bias, a positive rescale of its weight and
  bias) is answered with the fixed note once, then accepted; a hidden-layer edit is accepted at
  once (a nonlinearity sits between it and the score);
- A2's ``check`` and the submitted measure score the MLP head instead of "not applicable".

Each session runs for real through the child preamble against a scripted endpoint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.support.wsp_engine import result, tool_outputs, transcript
from tests.support.wsp_fixtures import FixtureBundle
from tests.unit.wsp_worker.miwsp_engine.test_engine_scripted import call, session
from wsp.fixture_bundle import make_mlp_bundle
from wsp_worker import equivalence, judging, submitted_measure
from wsp_worker.miwsp_engine import a2
from wsp_worker.scoring import Scorer

PRIMARY = ["eval"]
OUT_W, OUT_B = "layers.2.weight", "layers.2.bias"  # widths (6, 4): the output layer is 2


@pytest.fixture()
def fx(tmp_path: Path) -> FixtureBundle:
    return make_mlp_bundle(tmp_path / "bundle", rule="mean")


def _events(run: Path, name: str) -> list[dict[str, Any]]:
    return [e for e in transcript(run) if e.get("event") == name]


def _head(fx: FixtureBundle) -> dict[str, np.ndarray]:
    return {n: t.values64() for n, t in fx.tensors.items()}


def test_the_section_reaches_the_editor(tmp_path: Path, fx: FixtureBundle) -> None:
    expected = judging.section(
        {"kind": "repair", "primary_sets": PRIMARY}, fx.manifest, admission=True
    )
    assert expected is not None and "output layer" in expected
    ep, _, _ = session(tmp_path, fx, "repair", [call("submit", answer="x")], primary_sets=PRIMARY)
    assert expected in ep.requests[0]["body"]["messages"][1]["content"]


def test_an_output_layer_shift_is_warned_once_then_accepted(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    steps = [
        call("python", code=f"W['{OUT_B}'][0] -= 0.5"),
        call("submit", answer="first"),
        call("submit", answer="second"),
    ]
    _ep, run, _ = session(tmp_path, fx, "repair", steps)
    outputs = tool_outputs(run)
    # 034-B (closing 034-M's debt D41): the MLP warning names the OUTPUT layer, never "the
    # weight vector" a linear head has.
    assert outputs[1] == judging.AFFINE_SUBMIT_MLP.format(
        what="a uniform shift of the output layer's bias", tool="submit"
    )
    assert "Change a hidden layer, or the direction of the output layer's weight" in outputs[1]
    assert "weight vector" not in outputs[1]
    assert outputs[2].startswith("submitted")
    (event,) = _events(run, "affine_equivalent_submit")
    assert event["equivalence"] == "bias_shift"
    assert result(run)["answer"] == "second"


def test_an_output_layer_rescale_is_warned(tmp_path: Path, fx: FixtureBundle) -> None:
    code = f"W['{OUT_W}'][:] = W['{OUT_W}'] * 3.0; W['{OUT_B}'][:] = W['{OUT_B}'] * 3.0"
    steps = [call("python", code=code), call("submit", answer="a"), call("submit", answer="b")]
    _ep, run, _ = session(tmp_path, fx, "repair", steps)
    (event,) = _events(run, "affine_equivalent_submit")
    assert event["equivalence"] == "positive_rescale" and event["scale"] == pytest.approx(3.0)


@pytest.mark.parametrize("tensor", ["layers.0.bias", "layers.1.weight"])
def test_a_hidden_layer_edit_is_accepted_at_once(
    tmp_path: Path, fx: FixtureBundle, tensor: str
) -> None:
    steps = [
        call("python", code=f"W['{tensor}'][0] += 0.5"),
        call("submit", answer="hidden"),
        call("submit", answer="hidden"),
    ]
    _ep, run, _ = session(tmp_path, fx, "repair", steps)
    assert _events(run, "affine_equivalent_submit") == []
    # Never the affine warning; an edit below the parent's AUROC is told that once (step 5f,
    # 2026-12-28: layers.0.bias here), then the second submit is accepted.
    below = _events(run, "below_parent_submit")
    first = tool_outputs(run)[1]
    if below:
        (event,) = below
        assert first == judging.admission_submit(event["auroc"], event["parent_auroc"], "submit")
        assert tool_outputs(run)[2].startswith("submitted")
    else:
        assert first.startswith("submitted")


@pytest.mark.parametrize("rule", ["mean", "max", "last", "attention", "rolling_mean_max"])
def test_an_output_layer_affine_edit_is_affine_in_the_row_scores(tmp_path: Path, rule: str) -> None:
    """The equivalence's claim, measured: row scores are k * parent + c on every row."""
    fx = make_mlp_bundle(tmp_path / rule, rule=rule, window=3)
    parent = _head(fx)
    edited = {**parent, OUT_W: parent[OUT_W] * 2.5, OUT_B: parent[OUT_B] + 0.75}
    eq = equivalence.for_bundle(fx.manifest, parent, edited)
    assert eq is not None and eq.kind == equivalence.POSITIVE_RESCALE
    rows = np.arange(fx.manifest["practice"]["rows"])
    scorer = Scorer(fx.manifest["function"], fx.activations, fx.offsets)
    s0 = scorer.score(parent, rows).astype(np.float64)
    s1 = scorer.score(edited, rows).astype(np.float64)
    np.testing.assert_allclose(s1, eq.scale * s0 + eq.shift, rtol=1e-5, atol=1e-5)


def test_what_is_not_equivalent_on_an_mlp_head(fx: FixtureBundle) -> None:
    parent = _head(fx)
    for edited in (
        {**parent, OUT_W: parent[OUT_W] * -1.0},  # k < 0 reverses the ranking
        {**parent, OUT_W: parent[OUT_W] + np.eye(1, parent[OUT_W].size)},  # direction
        {**parent, "layers.0.bias": parent["layers.0.bias"] + 1.0},  # hidden
        {**parent, OUT_B: parent[OUT_B] + 1.0, "attention_query": parent["mean"]},
        dict(parent),  # no change
    ):
        assert equivalence.for_bundle(fx.manifest, parent, edited) is None
    soft = {**fx.manifest, "function": {**fx.manifest["function"]}}
    soft["function"]["mlp_probe"] = {**soft["function"]["mlp_probe"], "rule": "softmax"}
    assert equivalence.for_bundle(soft, parent, {**parent, OUT_W: parent[OUT_W] * 2}) is None
    assert equivalence.for_bundle(soft, parent, {**parent, OUT_B: parent[OUT_B] + 1}) is not None


def test_check_and_the_submitted_measure_score_an_mlp_head(fx: FixtureBundle) -> None:
    checked = a2.synthetic_check(fx.manifest, _head(fx))
    assert checked["scores"] is not None and len(checked["scores"]) == a2.CHECK_ROWS
    assert checked["scores_finite"] is True
    request = {
        "kind": "repair",
        "observation_tools": [{"name": "compare_to_parent", "version": "5", "cost": 2}],
    }
    assert submitted_measure.applies(request, fx.manifest)


def test_the_submitted_measure_measures_an_mlp_head(fx: FixtureBundle) -> None:
    from wsp_worker import observation_tools as ot

    rows = fx.manifest["practice"]["rows"]
    validation = np.zeros(rows, dtype=bool)
    validation[::2] = True
    parent = _head(fx)
    view = ot.PracticeView(
        Scorer(fx.manifest["function"], fx.activations, fx.offsets),
        fx.labels,
        validation,
        np.zeros(rows, bool),
        target_fpr=0.1,
    )
    ctx = ot.Context(view, lambda: dict(parent), parent, seed=1)
    submitted = {"layers.0.bias": (parent["layers.0.bias"] + 0.3).astype(np.float32)}
    line = submitted_measure.event(lambda: ctx, submitted, left_s=1e6, estimate_s=0.0)
    assert line["measured"] is True and line["changed"] is True
    assert line["now"]["auroc"] is not None and line["now"] != line["parent"]
