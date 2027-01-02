"""A submit the intake would refuse is told so, once (2026-12-28, run ``wsp_23a5addebab6``).

That run's editor submitted an MLP edit at practice-validation AUROC 0.996232 against the
parent's 0.996274 (``compare_to_parent``: within noise); the intake (``wsp.runs.qualify``) refused
it as ``no_change`` and nothing had told the editor the rule. Each session here runs for real
through the child preamble against a scripted endpoint; every expected figure is computed with
the INTAKE's own pieces (``wsp.weight_ops.evaluator.score_rows``, ``wsp.verdict.auroc``,
``wsp.lineage.zeroed``), never the worker's, so the warning is held to the intake's comparison:

- the first ``submit`` of weights below the parent's practice-validation AUROC is not accepted:
  the answer names both AUROCs to six places, the transcript records ``below_parent_submit``, no
  forward pass is spent, and the second submit is accepted;
- weights at or above the parent's are accepted at once; the final submit-only turn never warns;
- a ``create`` from zero compares with the zeroed head, as the intake does; ``keep_weights`` with
  the bundle's head;
- ``submit_program`` is held to the same rule;
- the judging section ends with ``judging.ADMISSION_RULE`` only under the header's ``admission``;
- a replay follows the original's header: a run recorded before replays with no warning and no
  rule line, bit for bit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.support.wsp_engine import line_for, result, run_main, tool_outputs, transcript
from tests.support.wsp_fixtures import FixtureBundle, make_bundle
from tests.unit.wsp_worker.miwsp_engine.test_engine_scripted import call, session
from wsp.fixture_bundle import make_barrier_bundle, make_mlp_bundle
from wsp.lineage import zeroed
from wsp.verdict import auroc as intake_auroc
from wsp.weight_ops.evaluator import score_rows
from wsp.weight_ops.tensor import Tensor, from_values
from wsp_worker import admission, judging
from wsp_worker.scoring import Scorer

PRIMARY = ["eval"]


@pytest.fixture()
def fx(tmp_path: Path) -> FixtureBundle:
    # The parent's practice AUROC is 1.0 (labels from its own scores), so a harmful edit is
    # provably below it.
    return make_bundle(tmp_path / "bundle", rule="mean", labels_from_scores=True)


def _validation(fx: FixtureBundle) -> np.ndarray:
    mask = np.load(fx.root / "practice_validation_mask.npy").astype(bool)
    return np.flatnonzero(mask)


def intake_practice_auroc(fx: FixtureBundle, tensors: dict[str, Tensor]) -> float | None:
    """``wsp.runs.measured_practice_auroc`` on the CPU: the intake's own scoring and AUROC."""
    rows = _validation(fx)
    scores = score_rows(fx.manifest["function"], tensors, fx.activations, fx.offsets, rows)
    return intake_auroc(scores.astype(np.float64), np.asarray(fx.labels, dtype=np.int64)[rows])


def _with(fx: FixtureBundle, **values: np.ndarray) -> dict[str, Tensor]:
    out = dict(fx.tensors)
    for name, v in values.items():
        out[name] = from_values(fx.tensors[name].dtype, np.asarray(v, dtype=np.float64))
    return out


def _w(fx: FixtureBundle) -> np.ndarray:
    return fx.tensors["weight"].values64()


def _events(run: Path, name: str = admission.EVENT) -> list[dict[str, Any]]:
    return [e for e in transcript(run) if e.get("event") == name]


def _patch(run: Path) -> dict[str, Any] | None:
    path = run / "out" / "patch" / "patch.json"
    return json.loads(path.read_text()) if path.exists() else None


NEGATE = "W['weight'][:] = -W['weight']"
BELOW = [
    call("python", code=NEGATE),
    call("submit", answer="first"),
    call("submit", answer="second"),
]


def test_the_fixture_holds_both_classes_and_the_parent_is_perfect(fx: FixtureBundle) -> None:
    labels = np.asarray(fx.labels)[_validation(fx)]
    assert 0 < labels.sum() < labels.size
    assert intake_practice_auroc(fx, dict(fx.tensors)) == 1.0


# ----------------------------------------------------------------------------- the warning


def test_a_submit_below_the_parent_is_told_once_then_accepted(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    _ep, run, _ = session(tmp_path, fx, "repair", BELOW, primary_sets=PRIMARY)
    before = intake_practice_auroc(fx, dict(fx.tensors))
    after = intake_practice_auroc(fx, _with(fx, weight=-_w(fx)))
    assert before is not None and after is not None and after < before
    outputs = tool_outputs(run)
    (event,) = _events(run)
    assert event == {
        "event": admission.EVENT,
        "turn": 2,
        "tool": "submit",
        "auroc": pytest.approx(after, abs=1e-12),
        "parent_auroc": pytest.approx(before, abs=1e-12),
    }
    assert outputs[1] == judging.admission_submit(after, before, "submit")
    assert f"{after:.6f}" in outputs[1] and f"{before:.6f}" in outputs[1]
    assert "by any amount, even within noise" in outputs[1]
    assert outputs[2].startswith("submitted")
    out = result(run)
    assert out["stop_reason"] == "submitted" and out["answer"] == "second"
    assert out["forward_used"] == 0  # the engine's own check: no forward pass spent
    assert transcript(run)[0]["admission"] == admission.VERSION
    assert _patch(run) is not None


def test_weights_at_the_parents_auroc_are_accepted_at_once(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    nudged = _w(fx).copy()
    nudged[0] += 1e-4
    assert intake_practice_auroc(fx, _with(fx, weight=nudged)) == intake_practice_auroc(
        fx, dict(fx.tensors)
    )  # the fixture's guard: equal, not below
    steps = [
        call("write_tensor", name="weight", values=nudged.tolist()),
        call("submit", answer="nudged"),
    ]
    _ep, run, _ = session(tmp_path, fx, "repair", steps)
    assert tool_outputs(run)[1].startswith("submitted")
    assert _events(run) == []
    assert _events(run, "affine_equivalent_submit") == []


def test_the_final_submit_only_turn_never_warns(tmp_path: Path, fx: FixtureBundle) -> None:
    steps = [call("python", code=NEGATE), call("submit", answer="final")]
    _ep, run, _ = session(tmp_path, fx, "repair", steps, max_steps=1)
    assert result(run)["answer"] == "final" and tool_outputs(run)[-1].startswith("submitted")
    assert _events(run) == []


def test_an_inspect_is_not_held_to_it(tmp_path: Path, fx: FixtureBundle) -> None:
    _ep, run, _ = session(tmp_path, fx, "inspect", [call("submit", answer="read")])
    assert "admission" not in transcript(run)[0]


# ----------------------------------------------------------------------------- the parent


@pytest.mark.parametrize("keep", [False, True], ids=["zeroed", "keep_weights"])
def test_a_create_compares_with_the_intakes_parent(
    tmp_path: Path, fx: FixtureBundle, keep: bool
) -> None:
    """A ``create`` session without ``keep_weights`` is compared with the zeroed head
    (``lineage.starts_zeroed``, AUROC 0.5 here: every score ties), with it with the bundle's."""
    negated = -_w(fx)
    steps = [
        call("write_tensor", name="weight", values=negated.tolist()),
        call("submit", answer="a"),
        call("submit", answer="b"),
    ]
    over: dict[str, Any] = {"request_mode": "session", "keep_weights": keep}
    _ep, run, _ = session(tmp_path, fx, "create", steps, **over)
    parent = dict(fx.tensors) if keep else zeroed(fx.manifest, dict(fx.tensors))
    before = intake_practice_auroc(fx, parent)
    after = intake_practice_auroc(fx, {**parent, "weight": _with(fx, weight=negated)["weight"]})
    assert before == (1.0 if keep else 0.5)
    assert after is not None and before is not None and after < before
    (event,) = _events(run)
    assert event["parent_auroc"] == pytest.approx(before, abs=1e-12)
    assert event["auroc"] == pytest.approx(after, abs=1e-12)


def test_a_create_from_zero_above_the_zeroed_parent_is_accepted(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    """The bundle's own weights from zero: AUROC 1.0, above the zeroed head's 0.5, though not above
    the bundle head's (a check against the wrong parent would warn here)."""
    w, b = _w(fx), fx.tensors["bias"].values64()
    steps = [
        call("write_tensor", name="weight", values=w.tolist()),
        call("write_tensor", name="bias", values=b.tolist()),
        call("submit", answer="built"),
    ]
    _ep, run, _ = session(tmp_path, fx, "create", steps, request_mode="session")
    assert tool_outputs(run)[-1].startswith("submitted")
    assert _events(run) == []


# ----------------------------------------------------------------------------- program mode

NEGATE_PROGRAM = (
    "def edit(base, support):\n"
    "    return {'weight': (-np.array(base['weight'])).astype(np.float32)}\n"
)


def test_a_program_below_the_parent_is_told_once_then_stored(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    steps = [
        call("submit_program", code=NEGATE_PROGRAM),
        call("submit_program", code=NEGATE_PROGRAM),
        call("submit", answer="programmed"),
    ]
    _ep, run, _ = session(tmp_path, fx, "repair", steps, mode="program")
    before = intake_practice_auroc(fx, dict(fx.tensors))
    after = intake_practice_auroc(fx, _with(fx, weight=-_w(fx)))
    assert before is not None and after is not None
    outputs = tool_outputs(run)
    assert outputs[0] == judging.admission_submit(after, before, "submit_program")
    assert outputs[1].startswith("program stored")
    (event,) = _events(run)
    assert event["tool"] == "submit_program" and event["turn"] == 1
    assert transcript(run)[0]["admission"] == admission.VERSION
    assert _patch(run) is not None


# ----------------------------------------------------------------------------- the rule line


def test_the_rule_line_is_in_the_section_only_with_the_flag(fx: FixtureBundle) -> None:
    request = {"kind": "repair", "primary_sets": PRIMARY}
    old = judging.section(request, fx.manifest)
    new = judging.section(request, fx.manifest, admission=True)
    assert old is not None and new is not None
    assert judging.ADMISSION_RULE not in old
    assert new == old + "\n" + judging.ADMISSION_RULE
    assert judging.section({"kind": "inspect"}, fx.manifest, admission=True) is None
    assert judging.ADMISSION_RULE in judging.FIXED_TEXTS
    # The texts recorded runs were told stay byte for byte.
    assert judging.CHOOSE_ON_VALIDATION == (
        "- Choose edits on the validation split; train is what the parent was fitted on. Count a "
        "gain only when 'auroc_against_parent' is not within_noise, and remember that each further "
        "look at validation makes a lucky gain likelier."
    )
    assert len(new) < 1800


def test_the_rule_line_reaches_the_editor(tmp_path: Path, fx: FixtureBundle) -> None:
    ep, _, _ = session(tmp_path, fx, "repair", [call("submit", answer="x")], primary_sets=PRIMARY)
    intro = ep.requests[0]["body"]["messages"][1]["content"]
    context = intro.split("## Context\n", 1)[1].split("\n\n## Weights", 1)[0]
    assert context.endswith("\n" + judging.ADMISSION_RULE)


# ----------------------------------------------------------------------------- replay


def _replay(tmp: Path, fx: FixtureBundle, transcript_path: Path) -> Path:
    run = tmp / "replay"
    line = line_for(
        run,
        fx,
        "repair",
        None,
        mode="replay",
        replay_of_mode="session",
        primary_sets=PRIMARY,
        extra=[("transcript.jsonl", "transcript", transcript_path)],
    )
    seen = run_main(run, line, mode="replay")
    assert seen["exit"] == 0, seen["stderr"][-3000:]
    return run


def test_a_warned_run_replays_its_warning_bit_for_bit(tmp_path: Path, fx: FixtureBundle) -> None:
    _ep, first, _ = session(tmp_path, fx, "repair", BELOW, primary_sets=PRIMARY)
    run = _replay(tmp_path, fx, first / "out" / "transcript.jsonl")
    assert result(run)["replay_divergence"] is None
    assert len(_events(run)) == 1 and result(run)["answer"] == "second"
    original, replayed = _patch(first), _patch(run)
    assert original is not None and replayed is not None
    assert replayed["content_sha256"] == original["content_sha256"]


def _as_before_admission(source: Path, target: Path) -> Path:
    """The same session as the engine before 2026-12-28 recorded it: no ``admission`` in the
    header, no warning (its event, its answer and the submit that drew it), no rule line."""
    lines = [json.loads(x) for x in source.read_text().splitlines()]
    header = {k: v for k, v in lines[0].items() if k != "admission"}
    kept: list[dict[str, Any]] = [header]
    rest = lines[1:]
    for i, obj in enumerate(rest):
        drew = rest[i + 1 : i + 2] and rest[i + 1].get("event") == admission.EVENT
        if obj.get("role") == "assistant" and drew:
            continue
        if obj.get("event") == admission.EVENT:
            continue
        if obj.get("role") == "tool" and str(obj.get("content", "")).startswith("Not submitted"):
            continue
        if obj.get("role") == "user" and judging.ADMISSION_RULE in str(obj.get("content", "")):
            obj = {**obj, "content": str(obj["content"]).replace("\n" + judging.ADMISSION_RULE, "")}
        kept.append(obj)
    target.write_text("".join(json.dumps(o) + "\n" for o in kept))
    return target


def test_a_run_recorded_before_replays_as_it_ran(tmp_path: Path, fx: FixtureBundle) -> None:
    """THE replay guarantee: a run recorded before the warning accepted its first submit below the
    parent, and its replay must too (no warning, no rule line, no divergence, the same patch)."""
    _ep, first, _ = session(tmp_path, fx, "repair", BELOW, primary_sets=PRIMARY)
    old = _as_before_admission(first / "out" / "transcript.jsonl", tmp_path / "old.jsonl")
    script = [json.loads(x) for x in old.read_text().splitlines()]
    assert "admission" not in script[0]
    run = _replay(tmp_path, fx, old)
    assert result(run)["replay_divergence"] is None
    assert _events(run) == []
    assert "admission" not in transcript(run)[0]
    intro = next(m for m in transcript(run) if m.get("role") == "user")
    assert judging.HEADING in intro["content"]
    assert judging.ADMISSION_RULE not in intro["content"]
    assert result(run)["answer"] == "second"  # the submit the old engine accepted
    original, replayed = _patch(first), _patch(run)
    assert original is not None and replayed is not None
    assert replayed["content_sha256"] == original["content_sha256"]


# ----------------------------------------------------------------------------- the check


def test_one_class_validation_has_no_auroc_and_never_warns(fx: FixtureBundle) -> None:
    scorer = Scorer(fx.manifest["function"], fx.activations, fx.offsets)
    head = {n: t.values64() for n, t in fx.tensors.items()}
    validation = np.zeros(len(fx.labels), dtype=bool)
    validation[_validation(fx)] = True
    one_class = np.ones(len(fx.labels), dtype=np.int64)
    check = admission.Check(scorer, one_class, validation, head)
    assert check.below({**head, "weight": -head["weight"]}) is None
    both = admission.Check(scorer, np.asarray(fx.labels), validation, head)
    below = both.below({**head, "weight": -head["weight"]})
    assert below is not None and below.auroc < below.parent_auroc


def test_it_applies_to_the_heads_the_probe_scorer_scores_only() -> None:
    for kind in ("linear_probe/v1", "mlp_probe/v1", "barrier_probe/v1"):
        assert admission.applies({"kind": kind})
    for kind in ("jlens_layers/v1", "jlens_watchlist/v1", "sae/v1"):
        assert not admission.applies({"kind": kind})


@pytest.mark.parametrize("make", ["linear", "mlp", "barrier"])
def test_the_checks_figures_are_the_intakes_on_every_scored_family(
    tmp_path: Path, make: str
) -> None:
    """The worker's scorer and AUROC give the intake's figures, parent and edited, on each family
    the check covers (a barrier too: the intake's ``qualify`` scores it by AUROC as well)."""
    root = tmp_path / "bundle"
    fx = {
        "linear": lambda: make_bundle(root, rule="mean"),
        "mlp": lambda: make_mlp_bundle(root),
        "barrier": lambda: make_barrier_bundle(root, k=3, activation="gelu", norm="layernorm"),
    }[make]()
    rng = np.random.default_rng(7)
    editable = {t["name"] for t in fx.manifest["tensors"] if t.get("editable") is True}
    edited = {
        n: (
            from_values(t.dtype, t.values64() + rng.normal(scale=0.3, size=t.values64().shape))
            if n in editable
            else t
        )
        for n, t in fx.tensors.items()
    }
    scorer = Scorer(fx.manifest["function"], fx.activations, fx.offsets)
    validation = np.zeros(len(fx.labels), dtype=bool)
    validation[_validation(fx)] = True
    head = {n: t.values64() for n, t in fx.tensors.items()}
    check = admission.Check(scorer, np.asarray(fx.labels), validation, head)
    assert check.parent_auroc() is not None  # both classes on validation: a real comparison
    assert check.parent_auroc() == pytest.approx(intake_practice_auroc(fx, dict(fx.tensors)))
    assert check.practice_auroc({n: t.values64() for n, t in edited.items()}) == pytest.approx(
        intake_practice_auroc(fx, edited)
    )
