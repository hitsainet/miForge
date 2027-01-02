"""016 A2 D34/D35 in the verdict (FTASKS 31.1 to 31.4; FR-016.52 to .55): per-component retention,
the minimum gain and the sensitivity grid, eta_twin, and the pre-registered guards. Fixtures are
``test_verdict``'s synthetic worlds with known truth."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.unit.wsp.test_verdict import _head, verdict, world
from wsp.verdict import GRID_GAINS_PP, GRID_TAUS_PP, HeldoutSet, default_guards, eta_twin

WEAK = {f"baseline:{k}": 0.5 for k in ("logistic_regression", "lda", "diff_of_means")}


def _with(sets: list[HeldoutSet], name: str, **heads: np.ndarray) -> list[HeldoutSet]:
    """``sets`` with the primary set's named heads replaced (full-sample metrics recomputed)."""
    first = sets[0]
    new = dict(first.heads)
    for label, scores in heads.items():
        new[label] = _head(label, scores, first.labels, new[label].threshold)
    replaced = HeldoutSet(first.name, first.role, first.labels, new, **(_extra(first) | {}))
    return [replaced, *sets[1:]]


def _extra(s: HeldoutSet) -> dict[str, Any]:
    return {"slice_column": s.slice_column, "slices": s.slices}


def slice_world(loss_rows: int) -> list[HeldoutSet]:
    """1,000 rows, five slices of 100 positives; on slice s0 the parent fires exactly where the
    candidate did, and the candidate then loses ``loss_rows`` positives below its bar: a loss of
    ``loss_rows`` pp on that slice, while it wins AUROC everywhere."""
    sets = world(rows=1000)
    eval_set = sets[0]
    labels = eval_set.labels
    slices = np.array([f"s{(i % 500) // 100}" for i in range(labels.size)])
    cand = eval_set.heads["candidate"]
    parent = eval_set.heads["parent"]
    c = np.asarray(cand.scores, dtype=np.float64).copy()
    p = np.asarray(parent.scores, dtype=np.float64).copy()
    s0 = (slices == "s0") & (labels == 1)
    fired = s0 & (c >= cand.threshold)
    # The parent fires on s0 exactly where the candidate fires (its own bar).
    p[s0] = np.where(fired[s0], parent.threshold + 0.5, parent.threshold - 0.5)
    drop = np.flatnonzero(fired)[:loss_rows]
    c[drop] = cand.threshold - 1e-3
    sets = _with(sets, "eval", candidate=c, parent=p)
    first = sets[0]
    sets[0] = HeldoutSet(
        first.name, first.role, first.labels, first.heads, slice_column="source", slices=slices
    )
    return sets


# ----------------------------------------------------------------------------- 31.1 retention


def test_a_three_point_loss_on_one_slice_of_five_is_mixed_retention() -> None:
    out = verdict(slice_world(3))
    assert out.value == "mixed", out.reasons
    assert out.mixed_guards[0] == "retention:eval/s0"
    assert out.retention["component"] == "eval/s0"
    assert out.retention["l_ret_pp"] == pytest.approx(3.0)
    assert out.retention["tau_ret_pp"] == 2.0
    assert len(out.retention["components"]) == 5


def test_a_one_point_loss_is_improved_and_still_recorded() -> None:
    out = verdict(slice_world(1))
    assert out.value == "improved", out.reasons
    assert out.retention["l_ret_pp"] == pytest.approx(1.0)
    assert out.retention["component"] == "eval/s0"


def test_a_set_without_slices_is_one_component() -> None:
    out = verdict(world())
    assert [c["component"] for c in out.retention["components"]] == ["eval"]


# ----------------------------------------------------------------------------- 31.2 gain and grid


def borderline(**kw: Any) -> Any:
    """Lower bound of the AUROC gain over the parent about 0.26 pp (B = 300, seed 7)."""
    return verdict(world({"candidate": 1.08, "control": 0.5, **WEAK}, rows=4000), b=300, **kw)


def test_the_grid_has_sixteen_values_and_its_own_cell_is_the_value() -> None:
    out = borderline(min_gain_pp=0.25)
    assert len(out.grid) == 16
    assert {(c["min_gain_pp"], c["tau_ret_pp"]) for c in out.grid} == {
        (g, t) for g in GRID_GAINS_PP for t in GRID_TAUS_PP
    }
    own = next(c for c in out.grid if (c["min_gain_pp"], c["tau_ret_pp"]) == (0.25, 2.0))
    assert own["value"] == out.value == "improved"


@pytest.mark.parametrize("gain", [0.0, 0.25, 0.5, 1.0])
def test_a_lower_bound_of_about_0_3_pp_is_improved_only_below_it(gain: float) -> None:
    out = borderline(min_gain_pp=gain)
    lower = next(
        d["lower"]
        for d in out.per_set[0]["deltas"]
        if (d["metric"], d["against"]) == ("auroc", "parent")
    )
    assert 0.25 < 100 * lower < 0.5
    want = "improved" if gain < 0.5 else "not_significant"
    assert out.value == want
    assert {c["value"] for c in out.grid if c["min_gain_pp"] == gain} == {want}


@pytest.mark.parametrize("seed", [3, 5, 7, 11, 13])
@pytest.mark.parametrize("signal", [1.06, 1.07, 1.08])
def test_every_cell_at_the_requests_figures_equals_the_value(seed: int, signal: float) -> None:
    for gain in GRID_GAINS_PP:
        out = verdict(
            world({"candidate": signal, "control": 0.5, **WEAK}, rows=4000),
            b=300,
            seed=seed,
            min_gain_pp=gain,
        )
        own = next(c for c in out.grid if (c["min_gain_pp"], c["tau_ret_pp"]) == (gain, 2.0))
        assert own["value"] == out.value


# ----------------------------------------------------------------------------- 31.3 eta_twin


def test_a_constant_offset_has_eta_twin_zero_and_a_reorder_more() -> None:
    rng = np.random.default_rng(0)
    parent = rng.standard_normal(500)
    assert eta_twin(parent, parent + 0.37) == pytest.approx(0.0, abs=1e-12)
    assert eta_twin(parent, rng.permutation(parent)) > 0
    assert eta_twin(parent, parent) is None


def test_eta_twin_is_the_share_a_mean_shift_over_every_row_leaves() -> None:
    """The twin's shift is the mean over every row, not the positives': on a labelled shift the
    figure equals the independent ||delta - mean(delta)||^2 / ||delta||^2."""
    rng = np.random.default_rng(1)
    labels = np.r_[np.ones(200), np.zeros(300)]
    parent = rng.standard_normal(500)
    delta = 5.0 + 0.5 * labels
    want = float(np.sum((delta - delta.mean()) ** 2) / np.sum(delta**2))
    assert eta_twin(parent, parent + delta, labels) == pytest.approx(want, rel=1e-12)


def offset_world() -> list[HeldoutSet]:
    """The candidate is the parent shifted by a large constant plus a small label signal: it
    beats everything on AUROC, and eta_twin is far below 0.5."""
    sets = world()
    first = sets[0]
    parent = np.asarray(first.heads["parent"].scores, dtype=np.float64)
    cand = parent + 5.0 + 1.0 * first.labels
    heads = dict(first.heads)
    bar = float(np.quantile(cand[first.labels == 0], 0.9))
    heads["candidate"] = _head("candidate", cand, first.labels, bar)
    sets[0] = HeldoutSet(first.name, first.role, first.labels, heads)
    for i, s in enumerate(sets[1:], start=1):
        fa = dict(s.heads)
        fa["candidate"] = _head(
            "candidate", np.asarray(s.heads["parent"].scores) + 5.0, s.labels, bar
        )
        sets[i] = HeldoutSet(s.name, s.role, s.labels, fa)
    return sets


def test_eta_twin_is_reported_and_gates_nothing_with_the_setting_off() -> None:
    off = verdict(offset_world())
    assert off.eta_twin["eval"] is not None and off.eta_twin["eval"] < 0.5
    assert off.value == "improved", off.reasons
    on = verdict(offset_world(), twin_gates=True)
    assert on.value == "not_significant"
    assert "eval:twin_constant_offset" in on.reasons


# ----------------------------------------------------------------------------- 31.4 guards


def test_a_guard_not_in_the_frozen_list_never_decides() -> None:
    """The recut-recall fixture reads mixed under today's guards; frozen without that guard it
    is improved and the reading is reported unregistered."""
    sets = world(bars={"candidate": 3.4, "parent": 2.4})
    assert verdict(sets).value == "mixed"
    only = [{"metric": "retention", "set": "*", "tolerance": 2.0, "from": "request"}]
    out = verdict(sets, guards=only)
    assert out.value == "improved", out.reasons
    assert "unregistered:recall_at_bar:eval" in out.unregistered
    assert [g["status"] for g in out.guards] == ["held"]


def test_the_frozen_retention_tolerance_decides_not_the_setting_at_verdict_time() -> None:
    """tau_ret frozen at 2 pp in the guards: a later setting of 5 pp does not move the verdict."""
    frozen = default_guards(["eval"], ["everyday_text", "nonsense_text"], 2.0)
    out = verdict(slice_world(3), guards=frozen, tau_ret_pp=5.0)
    assert out.value == "mixed" and out.retention["tau_ret_pp"] == 2.0
    assert verdict(slice_world(3), tau_ret_pp=5.0).value == "improved"


def test_an_ancestors_improved_metric_guards_the_stacked_patch() -> None:
    """A guard from an ancestor (``from: <candidate_id>``) holds while the metric holds and fails
    when it is significantly worse than the parent."""
    g = [{"metric": "auroc", "set": "eval", "tolerance": 0.0, "from": "wspc_ancestor0001"}]
    held = verdict(world(), guards=g)
    assert [x["status"] for x in held.guards] == ["held"]
    failed = verdict(world({"candidate": 0.2}), guards=g)
    assert [x["status"] for x in failed.guards] == ["failed"]
    assert "ancestor:auroc:eval" in failed.blocked


@pytest.mark.parametrize(
    "guard",
    [
        {"metric": "recall_at_bar", "set": "*", "tolerance": 0.0, "from": "request"},
        {"metric": "recall_at_bar", "set": "eval", "tolerance": 0.0, "from": "request"},
    ],
)
def test_a_registered_recall_guard_decides_whether_it_names_its_set_or_star(
    guard: dict[str, Any],
) -> None:
    """A2 review 2026-12-19: ``freeze`` admits a guard's set as ``*`` or a set name, so both must
    register the reading (a ``*`` recall guard once registered nothing and the verdict read
    improved over a recut-recall failure)."""
    out = verdict(world(bars={"candidate": 3.4, "parent": 2.4}), guards=[guard])
    assert out.value == "mixed", out.reasons
    assert out.unregistered == []
    assert [g["status"] for g in out.guards] == ["failed"]


@pytest.mark.parametrize("where", ["*", "eval"])
def test_a_registered_retention_guard_decides_whether_it_names_its_set_or_star(where: str) -> None:
    """A retention guard naming the primary set (``freeze`` accepts it) registers the retention
    reading, as ``*`` does; naming the set once left the 3 pp loss unregistered and improved."""
    g = [{"metric": "retention", "set": where, "tolerance": 2.0, "from": "request"}]
    out = verdict(slice_world(3), guards=g)
    assert out.value == "mixed", out.reasons
    assert out.unregistered == []
    assert [x["status"] for x in out.guards] == ["failed"]
