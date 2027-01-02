"""The verdict (feature 016; FTASKS 14.4; FR-016.28's AC; P53, R1B-M16, R1B-M17, R1B-M18).

Synthetic held-out sets with known truth: each head's scores are ``signal * label + noise``; its
bar is cut at a 10% false-alarm rate on its own primary negatives unless a case moves it. The
full-sample metrics a test hands in are computed here, the way miWorkbench reports them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from wsp.verdict import BASELINES, CLASSIFIER_BASELINES, Head, HeldoutSet, decide

ROWS, FA_ROWS = 400, 1200


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (pos.size * neg.size))


def _head(label: str, scores: np.ndarray, labels: np.ndarray, threshold: float) -> Head:
    fired = scores >= threshold
    metrics: dict[str, Any] = {
        "auroc": _auroc(scores, labels) if 0 < labels.sum() < labels.size else None,
        "recall_at_bar": float(fired[labels == 1].mean()) if labels.any() else None,
        "false_alarms_at_bar": int(fired[labels == 0].sum()),
    }
    return Head(label, scores.astype(np.float32), threshold, metrics)


def world(
    signals: dict[str, float] | None = None,
    bars: dict[str, float] | None = None,
    *,
    rows: int = ROWS,
    positives: int | None = None,
    drop: tuple[str, ...] = (),
    drop_sets: tuple[str, ...] = (),
    seed: int = 0,
) -> list[HeldoutSet]:
    signal = {
        "parent": 1.0,
        "candidate": 2.0,
        "control": 1.0,
        **{f"baseline:{k}": 1.0 for k in BASELINES},
        **(signals or {}),
    }
    rng = np.random.default_rng(seed)
    n_pos = rows // 2 if positives is None else positives
    labels = np.zeros(rows, dtype=np.int64)
    labels[:n_pos] = 1
    noise = {h: rng.standard_normal(rows) for h in signal}
    primary_scores = {h: signal[h] * labels + noise[h] for h in signal if h not in drop}
    cut = {
        h: float(np.quantile(s[labels == 0], 0.9)) for h, s in primary_scores.items()
    }  # a 10% false-alarm bar per head
    cut.update(bars or {})
    sets = [
        HeldoutSet(
            "eval",
            "eval",
            labels,
            {h: _head(h, s, labels, cut[h]) for h, s in primary_scores.items()},
        )
    ]
    for name in ("everyday_text", "nonsense_text"):
        if name in drop_sets:
            continue
        fa = np.zeros(FA_ROWS, dtype=np.int64)
        heads = {h: _head(h, rng.standard_normal(FA_ROWS), fa, cut[h]) for h in primary_scores}
        sets.append(HeldoutSet(name, name, fa, heads))
    return sets


def verdict(sets: list[HeldoutSet], **kw: Any) -> Any:
    return decide(
        sets,
        ["eval"],
        changed_entries=kw.pop("changed", 5),
        seed=kw.pop("seed", 7),
        b=kw.pop("b", 500),
        **kw,
    )


def test_each_of_the_five_values_from_known_truth() -> None:
    assert verdict(world()).value == "improved"
    assert verdict(world({"candidate": 0.2})).value == "regressed"
    assert verdict(world({"candidate": 1.0})).value == "not_significant"
    assert verdict(world(), changed=0).value == "no_change"
    assert verdict(world(drop_sets=("nonsense_text",))).value == "unmeasured"


def test_beating_the_parent_but_not_lda_is_not_significant() -> None:
    out = verdict(world({"baseline:lda": 2.0}))
    assert out.value == "not_significant"
    assert any("auroc_not_above_baseline:lda" in r for r in out.reasons)


def test_beating_everything_on_auroc_but_losing_recall_to_the_recut_is_mixed() -> None:
    # Candidate and parent both sit at a high bar (low recall); the recut keeps the 10% bar.
    # A2 (D33, FR-016.28 as amended): this was not_significant; it is now mixed, naming the guard.
    out = verdict(world(bars={"candidate": 3.4, "parent": 2.4}))
    assert out.value == "mixed"
    assert out.mixed_guards[0] == "recall_at_bar:eval"
    assert any("recall_at_bar_worse_than_threshold_recut" in r for r in out.reasons)


def test_affine_with_higher_recall_at_a_higher_false_alarm_rate_is_still_improved() -> None:
    out = verdict(world(bars={"baseline:affine_recalibration": -1.0}))
    assert out.value == "improved", out.reasons


def test_affine_better_on_both_blocks_improved() -> None:
    out = verdict(
        world({"baseline:affine_recalibration": 4.0}, bars={"baseline:affine_recalibration": 2.4})
    )
    # A2 (D33): affine dominance is a guard, so a candidate that passes every AUROC comparison
    # but is dominated reads mixed (it was not_significant), and is still not improved.
    assert out.value in ("not_significant", "mixed")
    assert out.value != "improved"
    assert "affine_recalibration_dominates" in out.reasons


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"drop_sets": ("nonsense_text",)}, "heldout_set_missing:nonsense_text"),
        ({"positives": 19}, "heldout_set_too_small:eval"),
        ({"drop": ("baseline:lda",)}, "baseline_missing:lda"),
    ],
    ids=["no-nonsense-set", "19-positives", "no-lda"],
)
def test_completeness_failures_are_unmeasured_and_named(
    kwargs: dict[str, Any], reason: str
) -> None:
    out = verdict(world(**kwargs))
    assert out.value == "unmeasured" and reason in out.reasons
    assert out.completeness == {"ok": False, "missing": out.reasons}


def test_two_controls_losing_to_either_blocks_improved() -> None:
    sets = world({"control:1": 1.0, "control:2": 2.0})
    out = verdict(sets)
    assert out.value == "not_significant"
    assert any("auroc_not_above_control:2" in r for r in out.reasons)
    assert not any("control:1" in r for r in out.reasons)


def test_the_guarded_comparisons_are_recorded() -> None:
    out = verdict(world())
    # recall and AUROC vs parent on the one primary set, false-alarm rate vs parent on the two FA
    # sets. ENH-018 028 (T11, F-10): was 3; AUROC against the parent can produce regressed, so it
    # counts (the 016 review listed counting it as caught mutation V8; that rule is reversed).
    assert out.guarded_comparisons == 4
    deltas = {(d["metric"], d["against"]) for s in out.per_set for d in s["deltas"]}
    assert ("false_alarm_rate", "parent") in deltas and ("auroc", "control") in deltas


def test_the_resample_is_stratified_and_reproducible() -> None:
    a, b = verdict(world(), seed=11), verdict(world(), seed=11)
    assert a.per_set == b.per_set
    assert verdict(world(), seed=12).per_set != a.per_set


def test_the_estimate_is_miworkbenchs_full_sample_difference() -> None:
    sets = world()
    out = verdict(sets)
    eval_deltas = {(d["metric"], d["against"]): d for d in out.per_set[0]["deltas"]}
    heads = sets[0].heads
    expected = heads["candidate"].metrics["auroc"] - heads["parent"].metrics["auroc"]
    assert eval_deltas[("auroc", "parent")]["estimate"] == pytest.approx(expected)
    d = eval_deltas[("auroc", "parent")]
    assert d["lower"] <= d["estimate"] <= d["upper"]


def test_a_guarded_metric_alone_can_regress() -> None:
    """A better AUROC does not hide a false-alarm rate significantly worse than the parent's."""
    out = verdict(world(bars={"candidate": -1.5}))
    assert out.value == "regressed"
    assert any("false_alarm_rate_worse_than_parent" in r for r in out.reasons)


def test_every_primary_set_must_improve() -> None:
    sets = world()
    flat = world({"candidate": 1.0}, seed=5)[0]
    sets.append(HeldoutSet("eval2", "eval", flat.labels, flat.heads))
    out = decide(sets, ["eval", "eval2"], changed_entries=5, seed=7, b=500)
    assert out.value == "not_significant"
    assert all(r.startswith("eval2:") for r in out.reasons), out.reasons


def test_each_resample_keeps_the_class_counts() -> None:
    """PF-9: positives are drawn from the positives and negatives from the negatives."""
    from wsp.verdict import _counts

    labels = np.array([1] * 7 + [0] * 13)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    counts = _counts(np.random.default_rng(3), pos, neg, labels.size, 50)
    assert np.all(counts[:, pos].sum(axis=1) == 7)
    assert np.all(counts[:, neg].sum(axis=1) == 13)


# ------------------------------------------------------------------ review 016-P2 (18.4, r016p2)
#
# Each test below was written for a mutation of ``verdict.py`` that the whole WSP tree let pass
# (controls V1, V2, V3, V11, V12, V15, V17, V18 in 0xcc/reviews/016_P2_review.md).


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"positives": ROWS - 19}, "heldout_set_too_small:eval"),
        ({"drop": ("baseline:threshold_recut",)}, "baseline_missing:threshold_recut"),
        ({"drop": ("baseline:affine_recalibration",)}, "baseline_missing:affine_recalibration"),
    ],
    ids=["19-negatives", "no-threshold-recut", "no-affine"],
)
def test_the_other_completeness_failures_are_unmeasured_and_named(
    kwargs: dict[str, Any], reason: str
) -> None:
    """FR-016.28: at least 20 rows of EACH class (V1), and BOTH operating-point baselines (V3)."""
    out = verdict(world(**kwargs))
    assert out.value == "unmeasured" and reason in out.reasons


def test_the_false_alarm_floor_is_at_least_not_more_than() -> None:
    """``WSP_MIN_FALSE_ALARM_ROWS`` negatives exactly is enough; one fewer is not (V2)."""
    assert verdict(world(), min_false_alarm_rows=FA_ROWS).value == "improved"
    out = verdict(world(), min_false_alarm_rows=FA_ROWS + 1)
    assert out.value == "unmeasured" and "heldout_set_too_small:everyday_text" in out.reasons


def test_a_false_alarm_rate_worse_than_the_recut_blocks_improved() -> None:
    """The recut is compared on the false-alarm sets too (V15): candidate and parent share a
    bar so low that most negatives fire, so neither is worse than the other, but both are far
    worse than the recut's 10% bar."""
    out = verdict(world(bars={"candidate": -1.5, "parent": -1.5}))
    # A2 (D33): only guards block, so the value is mixed (was not_significant), never improved.
    assert out.value == "mixed", out.reasons
    assert out.mixed_guards[0] == "false_alarms:everyday_text"
    assert "everyday_text:false_alarm_rate_worse_than_threshold_recut" in out.reasons


def test_the_false_alarm_estimate_is_a_rate() -> None:
    """The reported estimate is ``false_alarms_at_bar / negatives`` minus the other's (V12), and
    the interval holds it."""
    sets = world(bars={"candidate": 1.0})
    out = verdict(sets)
    fa = next(s for s in out.per_set if s["name"] == "everyday_text")
    d = next(x for x in fa["deltas"] if x["against"] == "parent")
    heads = sets[1].heads
    expected = (
        heads["candidate"].metrics["false_alarms_at_bar"]
        - heads["parent"].metrics["false_alarms_at_bar"]
    ) / FA_ROWS
    assert d["metric"] == "false_alarm_rate" and d["estimate"] == pytest.approx(expected)
    assert d["lower"] <= d["estimate"] <= d["upper"]


def test_a_head_without_a_bar_never_fires_in_the_resample() -> None:
    """A ``None`` threshold fires on no row, as the metric guard reads it (V11): the recall
    interval against the parent sits around the candidate's recall of 0."""
    sets = world()
    eval_set = sets[0]
    c = eval_set.heads["candidate"]
    eval_set.heads["candidate"] = Head(
        "candidate", c.scores, None, {**c.metrics, "recall_at_bar": 0.0}
    )
    out = verdict(sets)
    d = next(
        x
        for x in out.per_set[0]["deltas"]
        if x["metric"] == "recall_at_bar" and x["against"] == "parent"
    )
    parent = eval_set.heads["parent"].metrics["recall_at_bar"]
    assert d["estimate"] == pytest.approx(-parent)
    assert d["lower"] <= d["estimate"] <= d["upper"] < 0


def test_auroc_counts_a_tie_as_half() -> None:
    """Mann-Whitney with ties counted half, in the full-sample AUROC (V17: the metric guard and
    the practice qualification use it) and in each resample's weighted AUROC (V18)."""
    from wsp.verdict import _Ranked, auroc

    scores = np.array([0.1, 0.5, 0.5, 0.5, 0.9, 0.2, 0.5, 0.9], dtype=np.float32)
    labels = np.array([0, 0, 1, 1, 1, 0, 0, 1], dtype=np.int64)
    expected = _auroc(scores.astype(np.float64), labels)
    assert expected == pytest.approx(0.875)  # 14 of 16 pairs, two of them ties, by hand
    assert auroc(scores, labels) == pytest.approx(expected, abs=1e-15)
    counts = np.ones((2, labels.size))
    counts[1, 0] = 3.0  # the second resample draws row 0 three times
    got = _Ranked(scores, labels).auroc(counts)
    repeated = np.repeat(np.arange(labels.size), counts[1].astype(int))
    assert got[0] == pytest.approx(expected, abs=1e-15)
    assert got[1] == pytest.approx(_auroc(scores[repeated].astype(np.float64), labels[repeated]))


def test_a_set_blocked_inside_a_regressed_verdict_is_not_improved() -> None:
    """R16P2-2: the false-alarm sets regress, and on the primary set the candidate does not beat
    the control. The verdict is ``regressed``; the primary set's own value must not read
    ``improved`` (it did, because a regressed outcome kept only the regressions as reasons)."""
    from wsp.evaluate import _set_value

    out = verdict(world({"control": 2.0}, bars={"candidate": -1.5}))
    assert out.value == "regressed", out.reasons
    assert any(r.startswith("eval:auroc_not_above_control") for r in out.blocked)
    values = {s["name"]: _set_value(s["name"], out, s["deltas"]) for s in out.per_set}
    assert values == {
        "eval": "not_significant",
        "everyday_text": "regressed",
        "nonsense_text": "regressed",
    }
    # And a primary set that was compared and blocked by nothing still reads improved. (Until
    # 2026-11-28 this line asserted that EVERY set did, the false-alarm sets included, whatever
    # their deltas: it pinned the lenient rule that fix 5 removes.)
    clean = verdict(world())
    assert clean.value == "improved"
    [primary] = [s for s in clean.per_set if s["primary"]]
    assert _set_value("eval", clean, primary["deltas"]) == "improved"


# ------------------------------------------------------- a false-alarm set's value (2026-11-28)
#
# The phase-2 round (2026-11-27, 21:33 ET): every candidate's everyday false-alarm set read
# ``improved`` while its deltas were 0 with interval [0, 0]. ``evaluate._set_value`` read
# ``improved`` for any compared set that nothing blocked, and a false-alarm set is blocked only
# when it is WORSE than the threshold re-cut: it guards "no worse", so an equal one was never
# blocked. Now a set reads ``improved`` only with a delta strictly better (interval excluding 0
# on the better side).


def _false_alarm_world(shift: float, recut_shift: float = 0.0) -> list[HeldoutSet]:
    """``world()`` with each false-alarm set's candidate equal to the parent's scores and bar,
    moved by ``shift`` (0: every false-alarm delta exactly 0 with interval [0, 0]; below 0: fewer
    false alarms; above 0: more). The two operating-point baselines are the parent's head too, as
    the scorer's known-truth plans have them; ``recut_shift`` moves ``threshold_recut`` alone."""
    sets = world()
    out = [sets[0]]
    for s in sets[1:]:
        parent = s.heads["parent"]
        heads = dict(s.heads)
        for label in ("baseline:threshold_recut", "baseline:affine_recalibration"):
            heads[label] = Head(label, parent.scores, parent.threshold, dict(parent.metrics))
        if recut_shift:
            heads["baseline:threshold_recut"] = _head(
                "baseline:threshold_recut",
                parent.scores.astype(np.float64) + recut_shift,
                s.labels,
                parent.threshold,
            )
        heads["candidate"] = _head(
            "candidate", parent.scores.astype(np.float64) + shift, s.labels, parent.threshold
        )
        out.append(HeldoutSet(s.name, s.role, s.labels, heads))
    return out


def _values(out: Any) -> dict[str, str]:
    from wsp.evaluate import _set_value

    return {s["name"]: _set_value(s["name"], out, s["deltas"]) for s in out.per_set}


def test_a_false_alarm_set_with_zero_deltas_is_not_significant() -> None:
    out = verdict(_false_alarm_world(0.0))
    assert out.value == "improved", out.reasons  # the primary set carries the verdict
    for s in out.per_set[1:]:
        assert s["deltas"] and all(
            (d["estimate"], d["lower"], d["upper"]) == (0.0, 0.0, 0.0) for d in s["deltas"]
        )
    assert _values(out) == {
        "eval": "improved",
        "everyday_text": "not_significant",
        "nonsense_text": "not_significant",
    }


def test_a_false_alarm_set_with_fewer_false_alarms_is_improved() -> None:
    out = verdict(_false_alarm_world(-3.0))
    assert out.value == "improved", out.reasons
    for s in out.per_set[1:]:
        against_parent = next(d for d in s["deltas"] if d["against"] == "parent")
        assert against_parent["upper"] < 0 and against_parent["worse_if"] == "higher"
    assert set(_values(out).values()) == {"improved"}


def test_a_false_alarm_set_with_more_false_alarms_is_regressed() -> None:
    out = verdict(_false_alarm_world(3.0))
    assert out.value == "regressed"
    assert _values(out) == {
        "eval": "improved",
        "everyday_text": "regressed",
        "nonsense_text": "regressed",
    }


# ------------------------------------------------------------------ each refit (2026-11-26)
#
# The operator's decision (phase-2 plan Q8; BRD-WSP-001 section 5, "beats all of them"):
# ``improved`` needs a positive AUROC interval against EACH refit baseline. Until then the verdict
# compared the candidate with the refit of highest full-sample AUROC only (WR-16 as FR-016.28 read
# it), and beating that refit's point estimate does not beat a weaker refit's interval.

REFIT_HEADS = ("baseline:logistic_regression", "baseline:lda", "baseline:diff_of_means")


def _best_beaten_weak_not() -> list[HeldoutSet]:
    """The case the change exists for. ``logistic_regression`` is the best refit by point
    estimate and closely follows the candidate (its scores are the candidate's, blurred), so the
    interval against it is narrow and above zero. ``diff_of_means`` has a LOWER AUROC but is
    independent of the candidate, so the interval against it is wide and includes zero."""
    sets = world()
    s = sets[0]
    rng = np.random.default_rng(99)
    candidate = s.heads["candidate"].scores.astype(np.float64)
    best = candidate + 0.3 * rng.standard_normal(candidate.size)
    weak = 1.7 * s.labels + rng.standard_normal(candidate.size)
    for label, scores in (("baseline:logistic_regression", best), ("baseline:diff_of_means", weak)):
        bar = float(np.quantile(scores[s.labels == 0], 0.9))
        s.heads[label] = _head(label, scores, s.labels, bar)
    return sets


def _auroc_deltas(out: Any, name: str = "eval") -> dict[str, dict[str, Any]]:
    per_set = next(p for p in out.per_set if p["name"] == name)
    return {d["against"]: d for d in per_set["deltas"] if d["metric"] == "auroc"}


def test_beating_the_best_refit_but_not_a_weaker_one_is_not_improved() -> None:
    sets = _best_beaten_weak_not()
    heads = sets[0].heads
    aurocs = {h: heads[h].metrics["auroc"] for h in REFIT_HEADS}
    # The premise: logistic_regression is the best refit, and the candidate's interval against
    # it is above zero, so the best-refit rule said `improved` for this set.
    assert max(aurocs, key=lambda h: aurocs[h]) == "baseline:logistic_regression"
    assert aurocs["baseline:diff_of_means"] < aurocs["baseline:logistic_regression"]
    out = verdict(sets)
    deltas = _auroc_deltas(out)
    assert deltas["baseline:logistic_regression"]["lower"] > 0
    assert (
        deltas["baseline:diff_of_means"]["lower"] <= 0 < deltas["baseline:diff_of_means"]["upper"]
    )
    assert deltas["baseline:diff_of_means"]["estimate"] > 0  # beaten on the point estimate too
    # Each refit is required now: the weaker one blocks it, and only that one is named.
    assert out.value == "not_significant"
    assert out.reasons == ["eval:auroc_not_above_baseline:diff_of_means"]


def test_beating_all_three_refits_is_improved_and_each_is_compared() -> None:
    out = verdict(world())
    assert out.value == "improved", out.reasons
    deltas = _auroc_deltas(out)
    assert set(REFIT_HEADS) <= set(deltas)
    assert all(deltas[h]["lower"] > 0 for h in REFIT_HEADS)
    # The false-alarm sets compare no refit, as before.
    for p in out.per_set:
        if not p["primary"]:
            assert not any(d["against"] in REFIT_HEADS for d in p["deltas"])


@pytest.mark.parametrize("refit", REFIT_HEADS)
def test_any_one_refit_not_beaten_blocks_improved(refit: str) -> None:
    out = verdict(world({refit: 2.0}))
    assert out.value == "not_significant"
    assert out.reasons == [f"eval:auroc_not_above_{refit}"]


@pytest.mark.parametrize("refit", REFIT_HEADS)
def test_a_missing_refit_is_unmeasured_and_named(refit: str) -> None:
    """A refit the bundle does not offer (or the scorer was not asked for) is not passed over:
    completeness fails by name, before any comparison."""
    out = verdict(world(drop=(refit,)))
    kind = refit.removeprefix("baseline:")
    assert out.value == "unmeasured"
    assert out.reasons == [f"baseline_missing:{kind}"] and out.per_set == []


def test_a_degenerate_refit_is_compared_like_any_other_head() -> None:
    """A refit the scorer answered but that ranks nothing (constant scores, AUROC 0.5) is not a
    missing one: it is compared, and the candidate beats it. (A refit the scorer did not answer
    is refused before the verdict, ``scorer_contract_invalid``: ``evaluate.contract_problem``.)"""
    sets = world()
    s = sets[0]
    flat = np.zeros(s.labels.size)
    s.heads["baseline:lda"] = _head("baseline:lda", flat, s.labels, 1.0)
    assert s.heads["baseline:lda"].metrics["auroc"] == pytest.approx(0.5)
    out = verdict(sets)
    assert out.value == "improved", out.reasons
    assert _auroc_deltas(out)["baseline:lda"]["lower"] > 0


def test_a_false_alarm_set_that_beats_the_recut_but_ties_the_parent_is_not_significant() -> None:
    """The operator's narrow rule (2026-11-27, about 22:15 ET, locked): only the delta against the
    ORIGINAL (the parent) counts. Here the candidate is the parent's head (delta 0, interval
    [0, 0]) and the threshold re-cut fires far more, so the delta against the re-cut is strictly
    better; the set still reads ``not_significant``."""
    out = verdict(_false_alarm_world(0.0, recut_shift=3.0))
    assert out.value == "improved", out.reasons
    for s in out.per_set[1:]:
        by = {d["against"]: d for d in s["deltas"]}
        assert (by["parent"]["lower"], by["parent"]["upper"]) == (0.0, 0.0)
        assert by["baseline:threshold_recut"]["upper"] < 0  # strictly better than the re-cut
    assert _values(out) == {
        "eval": "improved",
        "everyday_text": "not_significant",
        "nonsense_text": "not_significant",
    }


def test_reproduces_F10() -> None:
    """FR-028.17: four comparisons against the parent in the report's world, AUROC included."""
    out = verdict(world())
    parent = [
        (s["name"], d["metric"])
        for s in out.per_set
        for d in s["deltas"]
        if d["against"] == "parent"
    ]
    assert ("auroc" in {m for _, m in parent}) and out.guarded_comparisons == len(parent) == 4


# ----------------------------------------------------------------------------- A2 (D31, D33)


def test_mixed_names_every_guard_first_failing_first_and_only_guards() -> None:
    """D33: mixed only when every primary comparison passed; a primary block keeps it
    not_significant (FR-016.28 AC A2)."""
    out = verdict(world(bars={"candidate": 3.4, "parent": 2.4}))
    assert out.value == "mixed"
    assert out.mixed_guards and all(
        g.startswith(("recall_at_bar:", "false_alarms:", "affine_dominance"))
        for g in out.mixed_guards
    )
    lost = verdict(world({"baseline:lda": 2.0}, bars={"candidate": 3.4, "parent": 2.4}))
    assert lost.value == "not_significant" and lost.mixed_guards == []


#: (fixture kwargs, the value before A2): improved and regressed must not move (D33).
INVARIANT_CASES: list[tuple[dict[str, Any], str]] = [
    ({}, "improved"),
    ({"signals": {"candidate": 0.2}}, "regressed"),
    # A regression on the primary set together with a guard loss: regressed, never mixed.
    ({"signals": {"candidate": 0.2}, "bars": {"candidate": 3.4, "parent": 2.4}}, "regressed"),
    ({"bars": {"baseline:affine_recalibration": -1.0}}, "improved"),
    ({"signals": {"candidate": 3.0}}, "improved"),
]


@pytest.mark.parametrize(("kwargs", "before"), INVARIANT_CASES)
def test_mixed_never_changes_an_improved_or_regressed_outcome(
    kwargs: dict[str, Any], before: str
) -> None:
    """D33's outcome-invariance: the set of improved / regressed verdicts is what it was."""
    out = verdict(world(kwargs.get("signals"), kwargs.get("bars")))
    assert out.value == before, out.reasons


def _grouped(
    world_sets: list[HeldoutSet], size: int, spread: float, seed: int = 3
) -> list[HeldoutSet]:
    """The primary set with ``source`` groups of ``size`` rows, each group's candidate scores
    shifted by one shared draw (rows inside a group are not independent)."""
    from dataclasses import replace

    first = world_sets[0]
    rng = np.random.default_rng(seed)
    n = first.labels.size
    # Groups never mix classes: positives and negatives are grouped apart.
    order = np.argsort(first.labels, kind="stable")
    groups = np.empty(n, dtype=object)
    groups[order] = [f"g{i // size}" for i in range(n)]
    # Sorted: a bare set of strings iterates in PYTHONHASHSEED order, so the draws landed on
    # different groups per process and ~1 process in 150 drew a too-narrow world (flake).
    shift = {g: rng.normal(scale=spread) for g in sorted(set(groups))}
    cand = first.heads["candidate"]
    moved = (cand.scores + np.array([shift[g] for g in groups])).astype(np.float32)
    heads = {
        **first.heads,
        "candidate": _head("candidate", moved, first.labels, cand.threshold or 0),
    }
    grouped = replace(first, heads=heads, group_key="source", groups=groups)
    rowwise = replace(first, heads=heads)
    return [grouped, *world_sets[1:]], [rowwise, *world_sets[1:]]  # type: ignore[return-value]


def _width(out: Any) -> float:
    d = next(
        d for d in out.per_set[0]["deltas"] if d["metric"] == "auroc" and d["against"] == "parent"
    )
    return float(d["upper"] - d["lower"])


def test_the_grouped_bootstrap_is_wider_than_its_row_twin_and_records_its_unit() -> None:
    """D31 (FR-016.28 AC A2): ``source`` with 10 rows per source gives wider intervals than the
    row-resampled twin and records ``group:source``; a set with no group records ``row``."""
    grouped, rowwise = _grouped(world(), 10, 1.5)  # type: ignore[misc]
    g, r = verdict(grouped), verdict(rowwise)
    assert g.resample_units["eval"] == "group:source"
    assert r.resample_units["eval"] == "row"
    assert g.resample_units["everyday_text"] == "row"
    assert _width(g) > 1.5 * _width(r), (_width(g), _width(r))


def test_a_grouped_resample_draws_whole_groups_inside_their_stratum() -> None:
    from wsp.verdict import _group_counts

    labels = np.array([1] * 40 + [0] * 60)
    groups = np.array([f"p{i // 10}" for i in range(40)] + [f"n{i // 10}" for i in range(60)])
    counts = _group_counts(np.random.default_rng(1), labels, groups, 50)
    for g in set(groups):
        member = counts[:, groups == g]
        assert (member == member[:, :1]).all()  # every row of a group counts the same
    assert (counts[:, labels == 1].sum(axis=1) == 40).all()  # 4 positive groups of 10, kept
    assert (counts[:, labels == 0].sum(axis=1) == 60).all()


def test_the_grouped_world_is_the_same_in_every_process() -> None:
    """The grouped fixture's shifts must not depend on PYTHONHASHSEED: under a hash-ordered
    ``set`` the bootstrap-width test failed in ~1 process of 150 (mirror serial shard)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    here = Path(__file__).resolve()
    code = (
        "import sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]\n"
        "import test_verdict as t\n"
        "g, _ = t._grouped(t.world(), 10, 1.5)\n"
        "print(t.np.asarray(g[0].heads['candidate'].scores).tobytes().hex())\n"
    )
    out = set()
    for seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        run = subprocess.run(
            [sys.executable, "-c", code, str(here.parent), str(here.parents[3] / "src")],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        out.add(run.stdout)
    assert len(out) == 1


# ------------------------------------------------- feature 034: the MLP verdict (FTASKS 4.2)

MLP = "baseline:mlp_refit"


def _mlp(signals: dict[str, float] | None = None, **kw: Any) -> list[HeldoutSet]:
    return world({MLP: 1.0, **(signals or {})}, **kw)


def test_an_mlp_probe_is_judged_against_every_refit_and_the_mlp_refit() -> None:
    from wsp.models import KIND_SPECS

    refits, operating = CLASSIFIER_BASELINES["mlp_probe"]
    assert "mlp_refit" in refits
    # The verdict row and the kind table's baselines are one set (FTID 3.1).
    assert set(refits) | set(operating) == set(KIND_SPECS["mlp_probe"].baselines)


def test_an_mlp_candidate_beating_all_is_improved_and_mlp_refit_is_compared() -> None:
    out = verdict(_mlp(), bundle_kind="mlp_probe")
    assert out.value == "improved", out.reasons
    assert _auroc_deltas(out)[MLP]["lower"] > 0


def test_an_mlp_candidate_beating_all_but_the_mlp_refit_is_not_significant() -> None:
    """NC M11: drop ``mlp_refit`` from the MLP row and this reads ``improved``."""
    out = verdict(_mlp({MLP: 2.0}), bundle_kind="mlp_probe")
    assert out.value == "not_significant"
    assert out.reasons == [f"eval:auroc_not_above_{MLP}"]


def test_an_mlp_candidate_beating_only_the_control_is_not_significant() -> None:
    beaten_by = {"parent": 2.0, MLP: 2.0, **dict.fromkeys(REFIT_HEADS, 2.0)}
    out = verdict(_mlp(beaten_by), bundle_kind="mlp_probe")
    assert out.value == "not_significant"
    assert f"eval:auroc_not_above_{MLP}" in out.reasons


@pytest.mark.parametrize(("candidate", "value"), [(1.0, "not_significant"), (0.2, "regressed")])
def test_an_mlp_candidate_beating_nothing_reads_as_its_parent_comparison(
    candidate: float, value: str
) -> None:
    out = verdict(_mlp({"candidate": candidate}), bundle_kind="mlp_probe")
    assert out.value == value


def test_a_missing_mlp_refit_is_unmeasured_and_named() -> None:
    out = verdict(world(), bundle_kind="mlp_probe")  # no baseline:mlp_refit head answered
    assert out.value == "unmeasured"
    assert out.reasons == ["baseline_missing:mlp_refit"] and out.per_set == []
