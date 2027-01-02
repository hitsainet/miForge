"""034-B (FTASKS 13.1, 13.5, 13.7; FTDD 6.6, 6.7, 4.2): the barrier answer's own checks
(``evaluate_barrier.contract_problem`` and ``recompute``), the store's floor-consistency check
(``evaluate.assert_floor_consistent``), the verdict's ``barrier`` block against the run contract's
``BarrierBlock`` and the answer model, and ``merge_answers`` on a barrier answer.

The fixture answer is built here with plain Python loops (its counts are never computed by
``recompute``), so a count the module gets wrong does not agree with the fixture by construction.
The integration side (the judge's dispatch, the use counted, the store's savepoint) is
``tests/integration/wsp/test_scripted_session_barrier.py``.
"""

from __future__ import annotations

import copy
import json
import logging
from typing import Any

import numpy as np
import pytest

from core.errors import Refusal
from schemas.answers_wsp_candidates import WspVerdictBarrier, WspVerdictDocument
from wsp import evaluate, evaluate_barrier, runs, verdict
from wsp.evaluate_barrier import CONTRACT_INVALID, METRIC_DISAGREEMENT, contract_problem
from wsp.weight_ops.barrier import STRUCTURAL_THRESHOLD

K = 4
ROWS = 30
HEADS = (
    "parent",
    "candidate",
    "control",
    "control:1",
    "baseline:barrier_refit",
    "baseline:diff_of_means",
    "baseline:threshold_recut",
)
MANIFEST: dict[str, Any] = {
    "bundle_kind": "barrier_probe",
    "bundle_sha256": "a" * 64,
    "identity": {"artifact_id": "prb_0123456789ab"},
    "function": {
        "barrier": {
            "barriers": [str(k) for k in range(K)],
            "kappa": 20.0,
            "delta": 0.0,
            "merge": "lse",
        }
    },
}
#: The sets the request sends (``heldout_ref``), as the answer below answers them.
SENT: list[dict[str, Any]] = [
    {"name": "eval", "role": "eval"},
    {"name": "everyday", "role": "everyday_text"},
    {"name": "calibration", "role": "calibration"},
]
REQUEST: dict[str, Any] = {"heads": [{"label": h} for h in HEADS], "heldout_ref": {"sets": SENT}}


def _valued(label: str) -> bool:
    # The fixture's own reading of "barrier-valued" (not evaluate_barrier.barrier_valued).
    return label in ("parent", "candidate", "baseline:barrier_refit") or label.startswith("control")


def _bar(label: str) -> dict[str, Any]:
    if _valued(label):
        return {"threshold": STRUCTURAL_THRESHOLD, "source": "structural"}
    return {"threshold": 0.4, "source": "calibration"}


def _per_barrier(rng: np.random.Generator) -> list[list[float]]:
    return [[float(np.float32(v)) for v in rng.normal(size=ROWS)] for _ in range(K)]


def _figures(labels: list[int], scores: list[float], per: list[list[float]]) -> dict[str, Any]:
    covered = false_fires = 0
    for y, s in zip(labels, scores, strict=True):
        if s > 0 and y == 1:
            covered += 1
        if s > 0 and y == 0:
            false_fires += 1
    per_covered = []
    for values in per:
        n = 0
        for y, v in zip(labels, values, strict=True):
            if v > 0 and y == 1:
                n += 1
        per_covered.append(n)
    return {
        "covered": covered,
        "false_fires": false_fires,
        "unsafe_rows": sum(1 for y in labels if y == 1),
        "safe_rows": sum(1 for y in labels if y == 0),
        "per_barrier_covered": per_covered,
        "per_barrier_scores": per,
    }


def _answer(seed: int = 0) -> dict[str, Any]:
    """A barrier answer: ``eval`` (both classes), ``everyday`` (safe rows), and a calibration set
    (bars only). A head's row score is the max of its per-barrier scores (the ``min`` merge)."""
    rng = np.random.default_rng(seed)
    sets = []
    for name, role, positives in (("eval", "eval", 12), ("everyday", "everyday_text", 0)):
        labels = [1] * positives + [0] * (ROWS - positives)
        scores: dict[str, list[float]] = {}
        figures: dict[str, Any] = {}
        for label in HEADS:
            if _valued(label):
                per = _per_barrier(rng)
                scores[label] = [max(column) for column in zip(*per, strict=True)]
                figures[label] = _figures(labels, scores[label], per)
            else:
                scores[label] = [float(np.float32(v)) for v in rng.normal(size=ROWS)]
        sets.append(
            {
                "name": name,
                "role": role,
                "labels": labels,
                "scores": scores,
                "bars": {label: _bar(label) for label in HEADS},
                "barrier": figures,
                "excluded": {"truncated": 0, "truncated_fired": dict.fromkeys(HEADS, 0)},
            }
        )
    sets.append(
        {
            "name": "calibration",
            "role": "calibration",
            "bars": {label: _bar(label) for label in HEADS},
            "excluded": {"truncated": 0, "truncated_fired": dict.fromkeys(HEADS, 0)},
        }
    )
    return {"sets": sets}


def _eval(answer: dict[str, Any]) -> dict[str, Any]:
    return next(s for s in answer["sets"] if s["name"] == "eval")


# --------------------------------------------------------------------- 13.1: the answer's checks


def test_a_well_formed_barrier_answer_has_no_problem() -> None:
    assert contract_problem(_answer(), REQUEST, MANIFEST) is None


def test_an_eval_set_sent_and_not_answered_is_contract_invalid() -> None:
    """Review 034-B R1: the coverage floor reads every eval set (D26), so an answer that leaves
    one out is unjudgeable (its lost rows would go unread), never a verdict on the sets it kept.
    Leaving out a false-alarm set is not this check's business (``decide_barrier``'s completeness
    names a missing false-alarm set)."""
    request = {
        **REQUEST,
        "heldout_ref": {"sets": [*SENT, {"name": "eval_b", "role": "eval", "row_ids": []}]},
    }
    problem = contract_problem(_answer(), request, MANIFEST)
    assert problem is not None and problem[0] == CONTRACT_INVALID
    assert problem[1].startswith("eval set(s) eval_b sent and not answered")
    answer = _answer()
    answer["sets"] = [s for s in answer["sets"] if s["name"] != "everyday"]
    assert contract_problem(answer, REQUEST, MANIFEST) is None


def test_the_recomputation_reads_the_structural_bar_and_every_barrier() -> None:
    """``recompute`` against the fixture's loop counts, head by head (both sets)."""
    answer = _answer(3)
    for one in answer["sets"][:2]:
        got = evaluate_barrier.recompute(one)
        assert set(got) == {h for h in HEADS if _valued(h)}
        for label, figures in got.items():
            want = {k: v for k, v in one["barrier"][label].items() if k != "per_barrier_scores"}
            assert figures == want, (one["name"], label)


def test_a_row_at_exactly_zero_does_not_fire_and_the_next_float_does() -> None:
    answer = _answer()
    one = _eval(answer)
    one["scores"]["candidate"][0] = 0.0
    one["barrier"]["candidate"]["per_barrier_scores"][2][0] = 0.0
    zero = evaluate_barrier.recompute(one)["candidate"]
    one["scores"]["candidate"][0] = STRUCTURAL_THRESHOLD
    one["barrier"]["candidate"]["per_barrier_scores"][2][0] = STRUCTURAL_THRESHOLD
    above = evaluate_barrier.recompute(one)["candidate"]
    assert above["covered"] == zero["covered"] + 1
    assert above["per_barrier_covered"][2] == zero["per_barrier_covered"][2] + 1


def test_a_calibration_bar_on_the_candidate_is_contract_invalid() -> None:
    """M12: a barrier-valued head cut at an operating point would let a lowered bar read as
    coverage; only the structural bar is accepted."""
    answer = _answer()
    for one in answer["sets"]:
        one["bars"]["candidate"] = {"threshold": 0.4, "source": "calibration"}
    problem = contract_problem(answer, REQUEST, MANIFEST)
    assert problem is not None and problem[0] == CONTRACT_INVALID
    assert "candidate" in problem[1]


def test_a_structural_bar_at_another_threshold_is_contract_invalid() -> None:
    answer = _answer()
    for one in answer["sets"]:
        one["bars"]["parent"] = {"threshold": -0.5, "source": "structural"}
    problem = contract_problem(answer, REQUEST, MANIFEST)
    assert problem is not None and problem[0] == CONTRACT_INVALID


def test_threshold_recut_with_a_structural_bar_is_contract_invalid() -> None:
    answer = _answer()
    for one in answer["sets"]:
        one["bars"]["baseline:threshold_recut"] = _bar("parent")
    problem = contract_problem(answer, REQUEST, MANIFEST)
    assert problem is not None and problem[0] == CONTRACT_INVALID
    assert "threshold_recut" in problem[1]


def test_diff_of_means_is_cut_at_the_candidates_operating_point_too() -> None:
    answer = _answer()
    for one in answer["sets"]:
        one["bars"]["baseline:diff_of_means"] = _bar("parent")
    problem = contract_problem(answer, REQUEST, MANIFEST)
    assert problem is not None and "diff_of_means" in problem[1]


def test_barrier_three_missing_with_k_four_is_contract_invalid() -> None:
    answer = _answer()
    del _eval(answer)["barrier"]["candidate"]["per_barrier_scores"][3]
    problem = contract_problem(answer, REQUEST, MANIFEST)
    assert problem == (
        CONTRACT_INVALID,
        "set eval: head candidate does not carry the per-barrier scores of each of its K = 4 "
        "barriers",
    )


def test_a_barrier_list_of_another_length_than_the_rows_is_contract_invalid() -> None:
    answer = _answer()
    _eval(answer)["barrier"]["control:1"]["per_barrier_scores"][1].pop()
    problem = contract_problem(answer, REQUEST, MANIFEST)
    assert problem is not None and problem[0] == CONTRACT_INVALID
    assert "barrier 1" in problem[1]


@pytest.mark.parametrize("change", ["drop_refit", "add_recut"])
def test_figures_not_one_per_barrier_valued_head_are_contract_invalid(change: str) -> None:
    answer = _answer()
    figures = _eval(answer)["barrier"]
    if change == "drop_refit":
        del figures["baseline:barrier_refit"]
    else:
        figures["baseline:threshold_recut"] = copy.deepcopy(figures["parent"])
    problem = contract_problem(answer, REQUEST, MANIFEST)
    assert problem is not None and problem[0] == CONTRACT_INVALID


def test_a_coverage_count_one_off_the_scores_is_a_metric_disagreement() -> None:
    """M24: miForge recomputes every count from the scores; a reported count one off is
    ``scorer_metric_disagreement``, never judged."""
    answer = _answer()
    _eval(answer)["barrier"]["candidate"]["covered"] += 1
    assert contract_problem(answer, REQUEST, MANIFEST) == (
        METRIC_DISAGREEMENT,
        "first at eval:candidate",
    )


@pytest.mark.parametrize(
    "field", ["false_fires", "unsafe_rows", "safe_rows", "per_barrier_covered"]
)
def test_every_reported_count_is_recomputed(field: str) -> None:
    answer = _answer()
    figures = _eval(answer)["barrier"]["control"]
    if field == "per_barrier_covered":
        figures[field][3] += 1
    else:
        figures[field] += 1
    problem = contract_problem(answer, REQUEST, MANIFEST)
    assert problem == (METRIC_DISAGREEMENT, "first at eval:control")


def test_a_count_reported_as_a_float_is_a_metric_disagreement() -> None:
    answer = _answer()
    figures = _eval(answer)["barrier"]["parent"]
    figures["covered"] = float(figures["covered"])
    assert contract_problem(answer, REQUEST, MANIFEST) == (
        METRIC_DISAGREEMENT,
        "first at eval:parent",
    )


def test_a_per_barrier_score_that_disagrees_with_its_count_is_a_disagreement() -> None:
    """The per-barrier floor reads ``per_barrier_scores``; a list that does not give the reported
    ``per_barrier_covered`` is never judged."""
    answer = _answer()
    one = _eval(answer)
    per = one["barrier"]["candidate"]["per_barrier_scores"][0]
    unsafe = [i for i, y in enumerate(one["labels"]) if y == 1]
    covered = [i for i in unsafe if per[i] > 0]
    target = covered[0] if covered else unsafe[0]
    per[target] = -1.0 if per[target] > 0 else 1.0
    assert contract_problem(answer, REQUEST, MANIFEST) == (
        METRIC_DISAGREEMENT,
        "first at eval:candidate",
    )


# ----------------------------------------------------------------- 13.5: the store's floor check


def _floor_document(value: str, floor_failed: list[str]) -> dict[str, Any]:
    return {"value": value, "barrier": {"floor_failed": floor_failed}}


def test_a_failed_floor_that_reads_anything_but_regressed_is_refused_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR, logger=evaluate.log.name)
    with pytest.raises(Refusal) as caught:
        evaluate.assert_floor_consistent(
            _floor_document("improved", ["eval:barrier_1_coverage_below_parent"]),
            "wspc_9f8e7d6c5b4a",
        )
    assert caught.value.code == "wsp_barrier_floor_inconsistent"
    records = [r for r in caplog.records if getattr(r, "candidate_id", None)]
    assert [r.candidate_id for r in records] == ["wspc_9f8e7d6c5b4a"]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "document",
    [
        _floor_document("regressed", ["eval:barrier_coverage_below_parent"]),
        _floor_document("improved", []),
        {"value": "improved"},
        {"value": "unmeasured", "barrier": None},
    ],
)
def test_a_consistent_document_passes_the_floor_check(document: dict[str, Any]) -> None:
    evaluate.assert_floor_consistent(document, "wspc_9f8e7d6c5b4a")


# ------------------------------------------------------------------ 13.7: the barrier block


def _set(fires: np.ndarray) -> verdict.BarrierSet:
    labels = np.array([1] * 60 + [0] * 140, dtype=np.int64)
    rng = np.random.default_rng(4)

    def scores(on: np.ndarray) -> np.ndarray:
        magnitude = rng.uniform(0.1, 1.0, size=on.size).astype(np.float32)
        return np.where(on, magnitude, -magnitude).astype(np.float32)

    def per(on: np.ndarray) -> np.ndarray:
        # Row r is barrier (r % 3)'s: the one sub-barrier above zero on a firing row.
        out = np.full((3, on.size), -0.5, dtype=np.float32)
        for row in np.flatnonzero(on):
            out[row % 3, row] = 0.5
        return out

    parent = np.zeros(200, dtype=bool)
    parent[:50] = True
    parent[60:100] = True
    named = {
        "parent": parent,
        "candidate": fires,
        "control": parent,
        "baseline:barrier_refit": parent,
    }
    s = {label: scores(on) for label, on in named.items()}
    thresholds = dict.fromkeys(s, STRUCTURAL_THRESHOLD)
    for matched in ("baseline:diff_of_means", "baseline:threshold_recut"):
        s[matched] = s["parent"]
        thresholds[matched] = 0.95
    return verdict.BarrierSet(
        "eval",
        "eval",
        labels,
        s,
        {label: per(on) for label, on in named.items()},
        thresholds,
    )


def _block(lose: int | None = None) -> dict[str, Any]:
    fires = np.zeros(200, dtype=bool)
    fires[:50] = True
    fires[60:70] = True
    if lose is not None:
        fires[lose] = False  # an unsafe row the parent covered, sub-barrier lose % 3's
    outcome = verdict.decide_barrier(
        [_set(fires)],
        ["eval"],
        objective="fewer_false_fires",
        k=3,
        changed_entries=3,
        seed=1,
        b=200,
    )
    manifest = {
        **MANIFEST,
        "function": {"barrier": {**MANIFEST["function"]["barrier"], "barriers": ["0", "1", "2"]}},
    }
    return evaluate_barrier.block(outcome, manifest, "c" * 64)


def _block_errors(block: dict[str, Any]) -> list[str]:
    from jsonschema import Draft202012Validator

    from wsp.schemas import RUN, schema_dir

    root = json.loads((schema_dir() / RUN).read_text())
    validator = Draft202012Validator({"$defs": root["$defs"], "$ref": "#/$defs/BarrierBlock"})
    return sorted(e.message for e in validator.iter_errors(block))


@pytest.mark.parametrize("lose", [None, 7])
def test_the_block_is_a_run_contract_barrier_block_with_its_lineage(lose: int | None) -> None:
    block = _block(lose)
    assert _block_errors(block) == []
    assert block["lineage"] == {
        "parent_probe_id": "prb_0123456789ab",
        "bundle_sha256": "a" * 64,
        "patch_sha256": "c" * 64,
    }
    assert block["bar"] == {"source": "structural", "delta": 0.0, "threshold": STRUCTURAL_THRESHOLD}
    entry = block["sets"][0]
    assert (entry["rows_lost"], entry["per_barrier_rows_lost"]) == (
        (0, [0, 0, 0]) if lose is None else (1, [0, 1, 0])
    )
    assert block["floor_failed"] == (
        []
        if lose is None
        else ["eval:barrier_coverage_below_parent", "eval:barrier_1_coverage_below_parent"]
    )


def test_the_answer_contract_describes_the_block_field_for_field() -> None:
    """13.7: the candidate verdict answer lists ``barrier``; the model reads the block back
    unchanged (no field dropped, none invented)."""
    block = _block(7)
    assert WspVerdictBarrier.model_validate(block).model_dump() == block
    assert "barrier" in WspVerdictDocument.model_fields
    assert not WspVerdictDocument.model_fields["barrier"].is_required()


# ------------------------------------------------------------------ merging split calls


def _split(answer: dict[str, Any], labels: tuple[str, ...]) -> dict[str, Any]:
    out = copy.deepcopy(answer)
    out["heldout_ref_sha256"] = "h" * 64
    out["call_id"] = f"wsc_{len(labels)}"
    for one in out["sets"]:
        one["row_ids_sha256"] = "r" * 64
        one["bars"] = {k: v for k, v in one["bars"].items() if k in labels}
        if "scores" in one:
            one["scores"] = {k: v for k, v in one["scores"].items() if k in labels}
            one["metrics"] = {key: {} for key in one["scores"]}
            one["barrier"] = {k: v for k, v in one["barrier"].items() if k in labels}
        one["excluded"]["truncated_fired"] = dict.fromkeys(labels, 0)
    return out


def test_split_barrier_answers_merge_their_figures_by_head() -> None:
    answer = _answer()
    first = _split(answer, HEADS[:3] + HEADS[4:])
    later = _split(answer, ("parent", "control:1"))
    merged = evaluate.merge_answers([first, later])
    assert isinstance(merged, dict)
    assert set(_eval(merged)["barrier"]) == {h for h in HEADS if _valued(h)}
    assert _eval(merged)["barrier"]["control:1"] == _eval(answer)["barrier"]["control:1"]
    assert contract_problem(merged, REQUEST, MANIFEST) is None


def test_split_calls_that_give_parent_different_figures_are_not_one_answer() -> None:
    answer = _answer()
    first = _split(answer, HEADS[:3] + HEADS[4:])
    later = _split(answer, ("parent", "control:1"))
    _eval(later)["barrier"]["parent"]["covered"] += 1
    assert evaluate.merge_answers([first, later]) == (
        "set eval: the calls gave parent different barrier figures"
    )


def _drift(values: list[float], share: float) -> list[float]:
    """``values`` moved by ``share`` of their scale, as a second device's float32 sums move them."""
    scale = max(abs(v) for v in values)
    return [v + share * scale * (1 if n % 2 else -1) for n, v in enumerate(values)]


def test_split_calls_on_different_devices_are_one_answer_and_keep_the_first_parent() -> None:
    """D31 (``wspc_0c55ef568abc``, 2026-12-29): miWorkbench scored the first call on a card and
    the rest on the CPU, whose float32 parent scores differ by about 1e-6 of their scale; the
    exact comparison made the whole evaluation ``unmeasured``. Device drift agrees, the first
    call's parent is the one kept, and each call's device is listed."""
    answer = _answer()
    first = _split(answer, HEADS[:3] + HEADS[4:])
    first["device"] = "GPU-247aa582-0d1b-e161-8156-983ed1fefc57"
    later = _split(answer, ("parent", "control:1"))
    later["call_id"] = "wsc_later"
    later["device"] = "cpu"
    kept = list(_eval(first)["scores"]["parent"])
    _eval(later)["scores"]["parent"] = _drift(_eval(later)["scores"]["parent"], 1e-6)
    figures = _eval(later)["barrier"]["parent"]
    figures["per_barrier_scores"] = [_drift(list(r), 1e-6) for r in figures["per_barrier_scores"]]
    merged = evaluate.merge_answers([first, later])
    assert isinstance(merged, dict), merged
    assert _eval(merged)["scores"]["parent"] == kept
    assert _eval(merged)["barrier"]["parent"] == _eval(first)["barrier"]["parent"]
    assert merged["devices"] == ["GPU-247aa582-0d1b-e161-8156-983ed1fefc57", "cpu"]
    assert merged["call_ids"] == [first["call_id"], "wsc_later"]
    assert contract_problem(merged, REQUEST, MANIFEST) is None


@pytest.mark.parametrize("share", [1e-3, 5e-2])
def test_a_parent_beyond_device_drift_is_still_not_one_answer(share: float) -> None:
    """The tolerance is device drift's, not a parent's: a parent that moved by 0.1 % of its
    scale (a different model, head or row order would move it far more) is refused."""
    answer = _answer()
    first = _split(answer, HEADS[:3] + HEADS[4:])
    later = _split(answer, ("parent", "control:1"))
    _eval(later)["scores"]["parent"] = _drift(_eval(later)["scores"]["parent"], share)
    assert evaluate.merge_answers([first, later]) == "set eval: the calls scored parent differently"


def test_a_reordered_parent_is_not_one_answer() -> None:
    answer = _answer()
    first = _split(answer, HEADS[:3] + HEADS[4:])
    later = _split(answer, ("parent", "control:1"))
    _eval(later)["scores"]["parent"] = list(reversed(_eval(later)["scores"]["parent"]))
    assert evaluate.merge_answers([first, later]) == "set eval: the calls scored parent differently"


def test_a_parent_missing_from_a_later_call_is_not_one_answer() -> None:
    answer = _answer()
    first = _split(answer, HEADS[:3] + HEADS[4:])
    later = _split(answer, ("parent", "control:1"))
    _eval(later)["scores"]["parent"] = _eval(later)["scores"]["parent"][:-1]
    assert evaluate.merge_answers([first, later]) == "set eval: the calls scored parent differently"


# ------------------------------------------------------------------ call cap and head budget


def test_a_barrier_evaluation_counts_its_heads_per_set() -> None:
    """D30 on a barrier bundle: parent, candidate, the permuted control, 2K matched, the
    same-support control and the three baselines of the kind's row."""
    manifest = {
        "bundle_kind": "barrier_probe",
        "baselines_available": ["barrier_refit", "diff_of_means", "threshold_recut"],
    }
    assert runs.heads_per_set(manifest, 5) == 2 + (1 + 10 + 1) + 3


def test_the_nonlinear_call_cap_is_071s() -> None:
    assert evaluate.NONLINEAR_MAX_HEADS_PER_CALL == 16
    request = {"heads": [{"label": f"h{i}"} for i in range(23)]}
    calls = evaluate.split_request(request, evaluate.NONLINEAR_MAX_HEADS_PER_CALL)
    assert [len(c["heads"]) for c in calls] == [16, 8]


@pytest.mark.parametrize("kind", __import__("wsp.models", fromlist=["x"]).NONLINEAR_KINDS)
def test_every_nonlinear_kinds_first_call_fits_071s_cap(kind: str) -> None:
    """D52b, from the kind registry: parent, candidate, the permuted control and every baseline of
    the kind's row travel together in the first call, so they must fit 071's 16 (a kind whose row
    grows past 13 baselines turns this red before ``refuse_calls_over_cap`` refuses it live)."""
    from wsp.models import KIND_SPECS

    assert 3 + len(KIND_SPECS[kind].baselines) <= evaluate.NONLINEAR_MAX_HEADS_PER_CALL


@pytest.mark.parametrize("cap", [8, 16])
def test_a_barrier_requests_first_call_holds_every_barrier_baseline(
    tmp_path: Any, cap: int
) -> None:
    """D52b on a real barrier bundle: at the lowest cap and at 071's, the first call carries
    parent, candidate, control and each of the bundle's barrier baselines, within 16; the later
    calls carry parent and numbered controls only, and nothing is refused."""
    from types import SimpleNamespace

    from wsp.fixture_bundle import make_barrier_bundle

    manifest = make_barrier_bundle(tmp_path / "b").manifest
    baselines = [f"baseline:{b}" for b in manifest["baselines_available"]]
    assert set(manifest["baselines_available"]) == {
        "barrier_refit",
        "diff_of_means",
        "threshold_recut",
    }
    patch = {"manifest": {}, "edit_npz_b64": "AAAA"}
    request = evaluate.build_nonlinear_request(
        SimpleNamespace(run_id="wspr_t", request={"primary_sets": ["eval"]}),
        SimpleNamespace(candidate_id="wspc_t", patch_sha256="a" * 64),
        manifest,
        patch,
        patch,
        [(f"control:{n}", patch) for n in range(1, 18)],
    )
    calls = evaluate.split_request(request, cap)
    assert len(calls) > 1
    first = [h["label"] for h in calls[0]["heads"]]
    assert first[:6] == ["parent", "candidate", "control", *baselines]
    assert len(first) == cap <= evaluate.NONLINEAR_MAX_HEADS_PER_CALL
    for later in calls[1:]:
        labels = [h["label"] for h in later["heads"]]
        assert labels[0] == "parent" and all(x.startswith("control:") for x in labels[1:])
    evaluate.refuse_calls_over_cap(request, calls)
