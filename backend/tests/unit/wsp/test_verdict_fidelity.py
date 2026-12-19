"""Feature 025 (FR-025.11, FR-025.12; FTASKS 4.2): ``improved`` needs both the random control and
the best baseline beaten, for each kind's family. Four orderings per kind (beats both; control
only; baseline only; neither) and the missing-head case. Control M8."""

from __future__ import annotations

import numpy as np
import pytest

from wsp import verdict

ROWS = 200
ORDERINGS = {
    # (beats the control, beats the best baseline) -> value
    (True, True): "improved",
    (True, False): "not_significant",
    (False, True): "not_significant",
    (False, False): "not_significant",
}


# --------------------------------------------------------------------------- fidelity (layers)
# PD-025-7 as amended 2026-12-18: the verdict comes from the gate checks; KL and top-1 are
# diagnostics only.

LAYERS = (2, 5)


def _checks(fails: int) -> dict[int, dict[str, str]]:
    """``fails`` failing checks, filled layer by layer, check by check."""
    out: dict[int, dict[str, str]] = {}
    k = 0
    for layer in LAYERS:
        row = {}
        for check in verdict.LENS_CHECKS:
            row[check] = "fail" if k < fails else "pass"
            k += 1
        out[layer] = row
    return out


def _fid_head(label: str, fails: int, seed: int, kl: float = 1.0) -> verdict.FidelityHead:
    rng = np.random.default_rng(seed)
    return verdict.FidelityHead(
        label,
        kl + rng.normal(0.0, 0.05, ROWS),
        (rng.random(ROWS) < 0.6).astype(float),
        _checks(fails),
    )


def _fid_set(
    control: int,
    refit: int,
    logit: int,
    *,
    candidate: int = 0,
    parent: int = 2,
    candidate_kl: float = 1.0,
) -> verdict.FidelitySet:
    fails = {
        "candidate": candidate,
        "parent": parent,
        "control": control,
        "baseline:refit": refit,
        "baseline:logit_lens": logit,
    }
    heads = {
        label: _fid_head(label, v, i, candidate_kl if label == "candidate" else 2.0)
        for i, (label, v) in enumerate(fails.items())
    }
    return verdict.FidelitySet("eval", "primary", heads)


def _decide(s: verdict.FidelitySet) -> verdict.Outcome:
    return verdict.decide_fidelity([s], ["eval"], changed_entries=3, seed=1, b=200, layers=LAYERS)


@pytest.mark.parametrize(("beats_control", "beats_baseline"), list(ORDERINGS))
def test_fidelity_orderings(beats_control: bool, beats_baseline: bool) -> None:
    out = _decide(_fid_set(2 if beats_control else 0, 2 if beats_baseline else 0, 3))
    assert out.value == ORDERINGS[(beats_control, beats_baseline)], out.reasons
    if not beats_control:
        assert "eval:checks_not_better_than_control" in out.reasons
    if not beats_baseline:
        assert "eval:checks_not_better_than_baseline:refit" in out.reasons


def test_a_kl_only_improvement_is_not_improved() -> None:
    """Operator 2026-12-18 (PD-025-7 amended; PD-056-3, BR-004): the candidate's KL to the
    model is far lower than every head's, but it fails the same checks as the parent. The value
    is not improved; the KL figure is reported as a diagnostic only."""
    s = _fid_set(2, 2, 2, candidate=2, parent=2, candidate_kl=0.01)
    out = _decide(s)
    assert out.value == "not_significant", out.reasons
    [kl] = [d for d in out.per_set[0]["deltas"] if d["metric"] == "kl_to_model_mean"]
    assert kl["diagnostic"] is True and kl["upper"] < 0


def test_a_kl_regression_alone_does_not_regress() -> None:
    out = _decide(_fid_set(2, 2, 2, candidate_kl=9.0))
    assert out.value == "improved", out.reasons


def test_fidelity_compares_against_the_best_baseline_not_the_first() -> None:
    out = _decide(_fid_set(2, 3, 0))
    assert out.value == "not_significant"
    assert out.reasons == ["eval:checks_not_better_than_baseline:logit_lens"]


def test_a_check_the_parent_passes_failing_on_the_candidate_is_regressed() -> None:
    out = _decide(_fid_set(4, 4, 4, candidate=3, parent=2))
    assert out.value == "regressed"
    assert "eval:layer_5:structural_fails_where_the_parent_passes" in out.reasons


def test_a_candidate_still_failing_a_check_is_not_improved() -> None:
    out = _decide(_fid_set(4, 4, 4, candidate=1, parent=2))
    assert out.value == "not_significant"
    assert "eval:candidate_fails_1_checks" in out.reasons


@pytest.mark.parametrize("label", ["control", "baseline:refit", "baseline:logit_lens", "parent"])
def test_fidelity_missing_head_is_unmeasured_by_name(label: str) -> None:
    s = _fid_set(2, 2, 2)
    heads = {k: v for k, v in s.heads.items() if k != label}
    out = _decide(verdict.FidelitySet("eval", "primary", heads))
    assert out.value == "unmeasured"
    assert out.reasons == [f"a required head is missing: {label}"]


def test_a_check_not_run_is_unmeasured_by_name() -> None:
    s = _fid_set(2, 2, 2)
    c = s.heads["candidate"]
    checks = {**c.checks, 5: {"structural": "pass", "envelope": "not_run"}}
    heads = {**s.heads, "candidate": verdict.FidelityHead("candidate", c.kl, c.top1, checks)}
    out = _decide(verdict.FidelitySet("eval", "primary", heads))
    assert out.value == "unmeasured"
    assert out.reasons == ["check_not_run:eval:candidate:5:envelope"]


def _with(
    s: verdict.FidelitySet, label: str, checks: dict[int, dict[str, str]]
) -> verdict.FidelitySet:
    h = s.heads[label]
    heads = {**s.heads, label: verdict.FidelityHead(label, h.kl, h.top1, checks)}
    return verdict.FidelitySet("eval", "primary", heads)


def test_a_candidate_leaving_out_a_layer_is_unmeasured_naming_it() -> None:
    """Review 025 R1 finding 2: until then a candidate with no checks for layer 5 (passing the
    layer it kept, the parent failing layer 5) read ``improved``."""
    s = _fid_set(2, 2, 2)
    out = _decide(_with(s, "candidate", {2: dict.fromkeys(verdict.LENS_CHECKS, "pass")}))
    assert out.value == "unmeasured"
    assert out.reasons == ["layer_missing:eval:candidate:5"]


def test_heads_must_carry_exactly_the_bundles_layers() -> None:
    s = _fid_set(2, 2, 2)
    out = verdict.decide_fidelity([s], ["eval"], changed_entries=3, seed=1, b=200, layers=(2, 5, 7))
    assert out.value == "unmeasured"
    assert "layer_missing:eval:candidate:7" in out.reasons
    assert "layer_missing:eval:parent:7" in out.reasons
    out = verdict.decide_fidelity([s], ["eval"], changed_entries=3, seed=1, b=200, layers=(2,))
    assert out.value == "unmeasured"
    assert "layer_not_in_bundle:eval:candidate:5" in out.reasons


@pytest.mark.parametrize("label", ["control", "baseline:refit", "baseline:logit_lens"])
def test_a_control_or_baseline_without_checks_is_unmeasured(label: str) -> None:
    out = _decide(_with(_fid_set(2, 2, 2), label, {}))
    assert out.value == "unmeasured"
    assert out.reasons == [f"checks_missing:eval:{label}"]


@pytest.mark.parametrize("label", ["control", "baseline:refit", "baseline:logit_lens"])
def test_a_control_or_baseline_check_not_run_is_unmeasured(label: str) -> None:
    s = _fid_set(2, 2, 2)
    checks = {**s.heads[label].checks, 2: {"structural": "not_run", "envelope": "fail"}}
    out = _decide(_with(s, label, checks))
    assert out.value == "unmeasured"
    assert out.reasons == [f"check_not_run:eval:{label}:2:structural"]


def test_fidelity_no_change() -> None:
    s = _fid_set(2, 2, 2)
    assert (
        verdict.decide_fidelity([s], ["eval"], changed_entries=0, seed=1, layers=LAYERS).value
        == "no_change"
    )


# ------------------------------------------------------------------- classifier (watchlist)


def _clf_head(label: str, separation: float, seed: int, labels: np.ndarray) -> verdict.Head:
    rng = np.random.default_rng(seed)
    scores = (labels * separation + rng.normal(0.0, 1.0, labels.size)).astype(np.float32)
    threshold = 0.5 * separation
    fired = scores >= threshold
    negatives = labels == 0
    return verdict.Head(
        label,
        scores,
        threshold,
        {
            "auroc": verdict.auroc(scores, labels),
            "recall_at_bar": float(fired[labels == 1].mean()) if (labels == 1).any() else 0.0,
            "false_alarms_at_bar": int(fired[negatives].sum()),
        },
    )


def _watch_sets(control: float, diff_of_means: float) -> list[verdict.HeldoutSet]:
    labels = np.array([1] * (ROWS // 2) + [0] * (ROWS // 2))
    seps = {
        "candidate": 3.0,
        "parent": 1.0,
        "control": control,
        "baseline:diff_of_means": diff_of_means,
        "baseline:threshold_recut": 1.0,
    }
    primary = verdict.HeldoutSet(
        "eval",
        "primary",
        labels,
        {k: _clf_head(k, v, i, labels) for i, (k, v) in enumerate(seps.items())},
    )
    zeros = np.zeros(ROWS, dtype=np.int64)
    out = [primary]
    for j, role in enumerate(verdict.FALSE_ALARM_ROLES):
        heads = {
            k: _clf_head(k, 0.0, 10 + j, zeros)
            for k in ("candidate", "parent", "baseline:threshold_recut")
        }
        out.append(verdict.HeldoutSet(role, role, zeros, heads))
    return out


@pytest.mark.parametrize(("beats_control", "beats_baseline"), list(ORDERINGS))
def test_watchlist_orderings(beats_control: bool, beats_baseline: bool) -> None:
    sets = _watch_sets(1.0 if beats_control else 5.0, 1.0 if beats_baseline else 5.0)
    out = verdict.decide(
        sets,
        ["eval"],
        changed_entries=3,
        seed=1,
        b=400,
        min_false_alarm_rows=10,
        bundle_kind="jlens_watchlist",
    )
    assert out.value == ORDERINGS[(beats_control, beats_baseline)], out.reasons
    if not beats_control:
        assert "eval:auroc_not_above_control" in out.reasons
    if not beats_baseline:
        assert "eval:auroc_not_above_baseline:diff_of_means" in out.reasons


def test_a_watchlist_needs_only_its_own_baselines() -> None:
    """No logistic, LDA or affine head: a watchlist is still measured (FR-025.11)."""
    out = verdict.decide(
        _watch_sets(1.0, 1.0),
        ["eval"],
        changed_entries=3,
        seed=1,
        b=100,
        min_false_alarm_rows=10,
        bundle_kind="jlens_watchlist",
    )
    assert out.value != "unmeasured", out.reasons


def test_a_watchlist_missing_diff_of_means_is_unmeasured() -> None:
    sets = _watch_sets(1.0, 1.0)
    del sets[0].heads["baseline:diff_of_means"]
    out = verdict.decide(
        sets,
        ["eval"],
        changed_entries=3,
        seed=1,
        b=50,
        min_false_alarm_rows=10,
        bundle_kind="jlens_watchlist",
    )
    assert out.value == "unmeasured" and out.reasons == ["baseline_missing:diff_of_means"]


def test_a_probe_still_needs_every_refit() -> None:
    """The probe family is unchanged: the same watchlist heads are incomplete for a probe."""
    out = verdict.decide(
        _watch_sets(1.0, 1.0), ["eval"], changed_entries=3, seed=1, b=50, min_false_alarm_rows=10
    )
    assert out.value == "unmeasured"
    assert "baseline_missing:logistic_regression" in out.reasons


def test_the_fidelity_kind_is_not_judged_by_the_classifier_family() -> None:
    with pytest.raises(ValueError):
        verdict.decide(
            _watch_sets(1.0, 1.0), ["eval"], changed_entries=3, seed=1, bundle_kind="jlens_layers"
        )


def test_each_kinds_family_has_its_verdict() -> None:
    """KIND_SPECS' verdict family and verdict.py agree: every classifier kind has its baselines,
    and a fidelity kind has none there."""
    from wsp.models import KIND_SPECS

    families = {k: s.verdict_family for k, s in KIND_SPECS.items()}
    assert {k for k, f in families.items() if f == "classifier"} == set(
        verdict.CLASSIFIER_BASELINES
    )
    assert {k for k, f in families.items() if f == "fidelity"} == {"jlens_layers"}
