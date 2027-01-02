"""The A2 controls (016 FTASKS 30.2, 30.3; FR-016.27 as amended; D29, D30; FTID §3.5a).

``selection_matched_controls`` and ``same_support_control`` are pure: these tests hand them a
measurement function with a known answer, so the selection rule, the budget and the count are
checked without a bundle. ``test_evaluate_a2.py`` runs them through ``evaluate``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from wsp.weight_ops.control import (
    LADDER,
    Measured,
    control_seed,
    same_support_control,
    selection_matched_controls,
)
from wsp.weight_ops.tensor import Tensor, from_values

CONTENT = "5a" * 32


def _pair(
    rows: tuple[int, ...] = (3,), seed: int = 0
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """A (12, 10) weight whose listed rows change in 4 entries each, plus a bias that moves."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((12, 10)).astype(np.float32)
    b = rng.standard_normal(4).astype(np.float32)
    ew, eb = w.copy(), b.copy()
    for r in rows:
        ew[r, [1, 4, 6, 9]] += np.array([0.5, -0.25, 0.75, -1.0], dtype=np.float32)
    eb[1] += np.float32(0.3)
    base = {"weight": from_values("float32", w), "bias": from_values("float32", b)}
    edited = {"weight": from_values("float32", ew), "bias": from_values("float32", eb)}
    return base, edited


def _changed(base: dict[str, Tensor], tensors: dict[str, Tensor]) -> dict[str, np.ndarray]:
    return {
        n: np.flatnonzero(tensors[n].values64().reshape(-1) != base[n].values64().reshape(-1))
        for n in tensors
    }


class Script:
    """A measurement: the RMS change is the delta's L2 norm (so the scale is exact), and the
    practice AUROC is ``auroc_of(|step|)`` by the step implied by that norm."""

    def __init__(self, base: dict[str, Tensor], auroc_of: Any, unit: float) -> None:
        self.base, self.auroc_of, self.unit, self.calls = base, auroc_of, unit, 0

    def __call__(self, tensors: dict[str, Tensor]) -> Measured:
        self.calls += 1
        d = [
            tensors[n].values64().reshape(-1) - self.base[n].values64().reshape(-1) for n in tensors
        ]
        norm = float(np.sqrt(sum(float((x * x).sum()) for x in d)))
        # The step's magnitude (the ladder holds |t| = 2 once, as t = +2).
        return Measured(rms_logit_change=norm, practice_auroc=self.auroc_of(norm / self.unit))


def _run(auroc_of: Any, *, k: int = 3, n_eval: int = len(LADDER), parent: float | None = 0.8):
    base, edited = _pair()
    script = Script(base, auroc_of, unit=1.0)
    out = selection_matched_controls(
        base,
        edited,
        ["weight", "bias"],
        CONTENT,
        k=k,
        measure=script,
        parent_auroc=parent,
        candidate_rms=1.0,
        n_eval=n_eval,
    )
    return base, edited, out, script


def test_k_directions_per_variant_with_their_seeds_and_the_candidates_count() -> None:
    base, edited, out, _ = _run(lambda t: 0.9, k=30)
    assert [c.n for c in out] == list(range(1, 61))
    assert [c.variant for c in out] == ["targeted"] * 30 + ["untargeted"] * 30
    assert all(c.seed == control_seed(CONTENT, c.n) for c in out)
    candidate = {n: v.size for n, v in _changed(base, edited).items()}
    for c in out:
        assert c.selection == "selected" and c.tensors is not None
        assert c.pre_cast is not None and c.pre_cast.changed_entries == sum(candidate.values())
        assert {n: v.size for n, v in _changed(base, c.tensors).items()} == candidate


def test_each_direction_gets_the_editors_budget_and_submits_its_best_qualifying_step() -> None:
    """The editor wins only by selection here: only t = 2 (the ladder's last step) clears the
    parent. With the editor's budget every direction finds it; one try would find nothing."""
    _, _, out, _ = _run(lambda t: 0.95 if abs(t - 2.0) < 1e-6 else 0.5)
    assert all(c.evaluations == len(LADDER) for c in out)
    assert all(c.selection == "selected" and c.step == 2.0 for c in out), [
        (c.selection, c.step) for c in out
    ]


def test_a_direction_no_step_of_which_qualifies_is_recorded_not_selected() -> None:
    _, _, out, _ = _run(lambda t: 0.5)
    assert len(out) == 6
    assert all(c.selection == "not_selected" and c.tensors is None for c in out)
    assert all(c.label is None and c.evaluations == len(LADDER) for c in out)


def test_the_budget_caps_the_steps_tried() -> None:
    _, _, out, _ = _run(lambda t: 0.95 if abs(t - 2.0) < 1e-6 else 0.5, n_eval=3)
    assert all(c.evaluations == 3 and c.selection == "not_selected" for c in out)


def test_targeted_stays_in_the_edited_rows_and_untargeted_does_not_have_to() -> None:
    base, _, out, _ = _run(lambda t: 0.9, k=20)
    for c in out:
        assert c.tensors is not None
        rows = set((_changed(base, c.tensors)["weight"] // 10).tolist())
        if c.variant == "targeted":
            assert rows == {3}, rows
    untargeted_rows = set()
    for c in out:
        if c.variant == "untargeted" and c.tensors is not None:
            untargeted_rows |= set((_changed(base, c.tensors)["weight"] // 10).tolist())
    assert len(untargeted_rows) > 1


def test_the_same_content_gives_the_same_controls() -> None:
    _, _, one, _ = _run(lambda t: 0.9)
    _, _, two, _ = _run(lambda t: 0.9)
    for a, b in zip(one, two, strict=True):
        assert a.tensors is not None and b.tensors is not None
        assert all(a.tensors[n].same_bits(b.tensors[n]) for n in a.tensors)


# ----------------------------------------------------------------------------- C2 (D30)


def test_the_same_support_control_changes_exactly_the_candidates_coordinates() -> None:
    base, edited = _pair(rows=(3,))
    got = same_support_control(base, edited, ["weight", "bias"], CONTENT, 7, {})
    assert got is not None
    assert {n: v.tolist() for n, v in _changed(base, got.tensors).items()} == {
        n: v.tolist() for n, v in _changed(base, edited).items()
    }
    assert got.pre_cast.changed_entries == got.candidate.changed_entries
    assert got.pre_cast.l2_delta == pytest.approx(got.candidate.l2_delta, rel=1e-12)
    # Sign balance: as many positive entries as the candidate's delta has.
    for n in got.tensors:
        cd = edited[n].values64().reshape(-1) - base[n].values64().reshape(-1)
        gd = got.tensors[n].values64().reshape(-1) - base[n].values64().reshape(-1)
        assert int((gd > 0).sum()) == int((cd > 0).sum())
    # New values, not the candidate's.
    assert not got.tensors["weight"].same_bits(edited["weight"])


def test_the_same_support_control_is_not_applicable_where_the_structure_does_not_allow() -> None:
    base, edited = _pair()
    lowrank = {"weight": {"form": "lowrank"}}
    assert same_support_control(base, edited, ["weight"], CONTENT, 7, lowrank) is None
    # A dense edit of every entry carries no support structure.
    full = {n: from_values("float32", base[n].values64() + 0.5) for n in base}
    assert same_support_control(base, full, ["weight", "bias"], CONTENT, 7, {}) is None
