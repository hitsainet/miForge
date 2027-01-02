"""The barrier verdict and the monotone coverage floor (034-B FTASKS 13.2 to 13.4, 13.6; FTDD 6.7;
FR-034.26 to .31; PD-034-5 as revised after REVIEW M6).

Fixtures are built row by row from fire masks, so every count is known: the parent covers 150 of
200 unsafe rows and false-fires on 80 of 400 safe rows; each covered row is covered by exactly one
sub-barrier (k = row index mod K), so the composed score and the per-barrier scores disagree
about which barrier covers a row (they never agree by construction). The matched comparators
(``threshold_recut``, ``diff_of_means``) fire at a ``calibration`` bar of 0.5, the others at the
structural bar (s > 0).
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest

from wsp import freeze, verdict
from wsp.verdict import BarrierSet, barrier_floor, decide_barrier, reconclude

K = 3
POS, NEG = 200, 400
LABELS = np.concatenate([np.ones(POS, dtype=np.int64), np.zeros(NEG, dtype=np.int64)])
STRUCTURAL = float(np.nextafter(np.float32(0), np.float32(1)))
B = 400


def _mask(positives: list[int] | range, negatives: list[int] | range) -> np.ndarray:
    out = np.zeros(POS + NEG, dtype=bool)
    out[list(positives)] = True
    out[[POS + i for i in negatives]] = True
    return out


def _scores(fires: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    size = rng.uniform(0.1, 1.0, fires.size)
    return np.where(fires, size, -size).astype(np.float32)


def _per_barrier(fires: np.ndarray, seed: int, lose: dict[int, list[int]] | None = None) -> Any:
    """(K, n): a firing row fires on sub-barrier ``row mod K`` only; ``lose[k]`` turns rows off
    on barrier k alone (another barrier then covers them, so the composed score still fires)."""
    rng = np.random.default_rng(seed + 100)
    out = -rng.uniform(0.1, 1.0, (K, fires.size))
    for row in np.flatnonzero(fires):
        out[row % K, row] = rng.uniform(0.1, 1.0)
    for k, rows in (lose or {}).items():
        for row in rows:
            out[k, row] = -0.5
            out[(k + 1) % K, row] = 0.5
    return out.astype(np.float32)


PARENT = _mask(range(150), range(80))


def _set(
    candidate: np.ndarray,
    *,
    name: str = "eval",
    candidate_per: Any = None,
    controls: tuple[np.ndarray, ...] | None = None,
    refit: np.ndarray | None = None,
    recut: np.ndarray | None = None,
    dom: np.ndarray | None = None,
) -> BarrierSet:
    fires = {
        "parent": PARENT,
        "candidate": candidate,
        "baseline:barrier_refit": PARENT if refit is None else refit,
    }
    for i, mask in enumerate(controls or (PARENT, PARENT)):
        fires["control" if i == 0 else f"control:{i}"] = mask
    scores = {h: _scores(m, seed) for seed, (h, m) in enumerate(fires.items())}
    thresholds = dict.fromkeys(scores, STRUCTURAL)
    # The matched comparators fire at their calibration bar (0.5).
    default_matched = _mask(range(110), range(40))
    for label, mask in (
        ("baseline:threshold_recut", default_matched if recut is None else recut),
        ("baseline:diff_of_means", default_matched if dom is None else dom),
    ):
        scores[label] = np.where(mask, 0.9, 0.1).astype(np.float32)
        thresholds[label] = 0.5
    per = {
        "parent": _per_barrier(PARENT, 1),
        "candidate": _per_barrier(candidate, 2) if candidate_per is None else candidate_per,
    }
    return BarrierSet(name, "eval", LABELS, scores, per, thresholds)


def _alarm_set(
    candidate_rate: float, parent_rate: float = 0.02, role: str = "everyday_text"
) -> Any:
    n = 1000
    labels = np.zeros(n, dtype=np.int64)
    parent = np.zeros(n, dtype=bool)
    parent[: int(n * parent_rate)] = True
    cand = np.zeros(n, dtype=bool)
    cand[: int(n * candidate_rate)] = True
    scores = {"parent": _scores(parent, 7), "candidate": _scores(cand, 8)}
    per = {"parent": _per_barrier(parent, 9), "candidate": _per_barrier(cand, 10)}
    name = role.split("_")[0]
    return BarrierSet(name, role, labels, scores, per, dict.fromkeys(scores, STRUCTURAL))


def _decide(sets: list[BarrierSet], objective: str = "fewer_false_fires", **kw: Any) -> Any:
    return decide_barrier(
        sets,
        ["eval"],
        objective=objective,
        k=K,
        changed_entries=7,
        seed=3,
        b=B,
        min_false_alarm_rows=kw.pop("min_false_alarm_rows", 500),
        **kw,
    )


# Fewer false fires, every covered row kept: 40 false fires instead of 80.
KEEP_FEWER = _mask(range(150), range(40))


def test_the_signatures_take_arrays_never_a_request_guard_or_setting() -> None:
    """IC-7: the floor and the barrier decision are pure; their LIVE signatures name exactly
    these parameters (no guards, scope, settings or emit flags can reach them)."""
    assert list(inspect.signature(barrier_floor).parameters) == ["sets", "primary", "k"]
    params = inspect.signature(decide_barrier).parameters
    assert list(params) == [
        "sets",
        "primary",
        "objective",
        "k",
        "changed_entries",
        "seed",
        "b",
        "min_per_class",
        "min_false_alarm_rows",
        "min_gain_pp",
    ]
    assert all(
        params[p].kind is inspect.Parameter.KEYWORD_ONLY for p in list(params)[2:]
    ), "everything after primary is keyword-only"


def test_fewer_false_fires_with_every_row_kept_and_every_comparator_beaten_is_improved() -> None:
    out = _decide([_set(KEEP_FEWER), _alarm_set(0.02)])
    assert out.value == "improved", out.reasons
    assert out.barrier["floor_failed"] == []
    entry = next(s for s in out.barrier["sets"] if s["name"] == "eval")
    assert entry["rows_lost"] == 0 and entry["floor"]["composed"] == "held"
    assert entry["parent"]["covered"] == 150 and entry["parent"]["false_fires"] == 80
    assert entry["candidate"]["false_fires"] == 40
    assert sum(entry["parent"]["per_barrier_covered"]) == 150  # one barrier per covered row
    alarm = next(s for s in out.barrier["sets"] if s["name"] == "everyday")
    assert alarm["floor"] is None and alarm["primary"] is False


def test_one_row_lost_with_false_fire_down_twenty_points_is_regressed_by_the_floor() -> None:
    """M16: skip the floor in decide_barrier and this reads improved (one row of 200 is inside
    every interval)."""
    candidate = _mask(range(1, 150), range(0))  # row 0 lost; false fire 80 -> 0 (-20 points)
    out = _decide([_set(candidate)])
    assert out.value == "regressed", out.reasons
    assert out.reasons[0] == "eval:barrier_coverage_below_parent"
    entry = out.barrier["sets"][0]
    assert entry["rows_lost"] == 1 and entry["floor"]["composed"] == "failed"
    assert out.barrier["floor_failed"][0] == "eval:barrier_coverage_below_parent"


def test_plus_five_minus_five_same_count_different_rows_is_regressed() -> None:
    """M15: the floor counts LOST ROWS (a row-set comparison); a net count difference reads 0."""
    candidate = _mask([*range(5, 150), *range(150, 155)], range(40))
    out = _decide([_set(candidate)])
    entry = out.barrier["sets"][0]
    assert entry["candidate"]["covered"] == entry["parent"]["covered"] == 150
    assert (entry["rows_lost"], entry["rows_gained"]) == (5, 5)
    assert out.value == "regressed"
    assert "eval:barrier_coverage_below_parent" in out.reasons


def test_plus_three_minus_one_is_regressed_gains_never_offset_a_loss() -> None:
    candidate = _mask([*range(1, 150), *range(150, 153)], range(40))
    out = _decide([_set(candidate)])
    entry = out.barrier["sets"][0]
    assert (entry["rows_lost"], entry["rows_gained"]) == (1, 3)
    assert out.value == "regressed"


def test_a_row_at_b_exactly_zero_is_not_covered_and_the_floor_reads_it_as_lost() -> None:
    """M13 on the floor: s = 0 exactly (B = 0) is not a violation, so a parent-covered unsafe row
    the candidate now scores at exactly 0, on its composed score and on its own sub-barrier, is a
    lost row; the next float32 above 0 keeps it."""
    zero = _set(KEEP_FEWER)
    zero.scores["candidate"][3] = np.float32(0.0)
    zero.per_barrier["candidate"][3 % K, 3] = np.float32(0.0)
    reasons, entries = barrier_floor([zero], ["eval"], K)
    assert entries[0]["rows_lost"] == 1
    assert entries[0]["per_barrier_rows_lost"] == [1, 0, 0]
    assert reasons == ["eval:barrier_coverage_below_parent", "eval:barrier_0_coverage_below_parent"]
    kept = _set(KEEP_FEWER)
    kept.scores["candidate"][3] = np.float32(STRUCTURAL)
    kept.per_barrier["candidate"][3 % K, 3] = np.float32(STRUCTURAL)
    assert barrier_floor([kept], ["eval"], K)[0] == []


def test_composed_coverage_unchanged_while_barrier_one_loses_a_row_is_regressed() -> None:
    """M17: the floor is per sub-barrier too. Row 1 (barrier 1's) moves to barrier 2: the
    composed score still covers it, barrier 1 no longer does."""
    per = _per_barrier(PARENT, 1, lose={1: [1]})
    out = _decide([_set(KEEP_FEWER, candidate_per=per)])
    entry = out.barrier["sets"][0]
    assert entry["rows_lost"] == 0
    assert entry["per_barrier_rows_lost"] == [0, 1, 0]
    assert entry["floor"] == {"composed": "held", "per_barrier": ["held", "failed", "held"]}
    assert out.value == "regressed"
    assert out.reasons[0] == "eval:barrier_1_coverage_below_parent"


def test_more_coverage_with_false_fire_significantly_higher_is_regressed() -> None:
    candidate = _mask(range(180), range(140))  # +30 rows, none lost; false fire 80 -> 140
    out = _decide([_set(candidate)], objective="more_coverage")
    assert out.value == "regressed", out.reasons
    assert out.reasons == ["eval:false_alarm_rate_worse_than_parent"]


def test_more_coverage_with_rows_gained_and_false_fire_held_is_improved() -> None:
    candidate = _mask(range(185), range(80))
    out = _decide([_set(candidate)], objective="more_coverage")
    assert out.value == "improved", out.reasons


def test_more_coverage_that_does_not_beat_the_refit_is_not_significant() -> None:
    candidate = _mask(range(185), range(80))
    out = _decide([_set(candidate, refit=_mask(range(190), range(80)))], objective="more_coverage")
    assert out.value == "not_significant"
    assert "eval:recall_at_bar_not_better_than_baseline:barrier_refit" in out.reasons


def test_the_objective_decides_which_metric_must_improve() -> None:
    """Fewer false fires with coverage merely held is not ``more_coverage``'s improvement."""
    out = _decide([_set(KEEP_FEWER)], objective="more_coverage")
    assert out.value == "not_significant"
    assert "eval:recall_at_bar_not_better_than_parent" in out.reasons


def test_a_control_that_does_as_well_blocks_improved() -> None:
    out = _decide([_set(KEEP_FEWER, controls=(PARENT, KEEP_FEWER))])
    assert out.value == "not_significant"
    assert out.reasons == ["eval:false_alarm_rate_not_better_than_control:1"]


def test_a_missing_or_unknown_objective_never_reads_improved() -> None:
    out = _decide([_set(KEEP_FEWER)], objective="None")
    assert out.value == "not_significant"
    assert "barrier_objective_unknown:None" in out.reasons


# ------------------------------------------------------------- 13.3: the threshold_recut comparator


def _shifted(shift: float, margin_rows: int) -> tuple[BarrierSet, np.ndarray]:
    """The "move delta" edit: every score moved down by ``shift`` (each sub-barrier's last bias),
    and ``threshold_recut``: the parent's scores at a calibration bar of ``shift`` (miWorkbench
    cuts it at the candidate's false-fire rate), so it fires on exactly the candidate's rows."""
    rng = np.random.default_rng(5)
    parent_scores = np.where(PARENT, rng.uniform(1.0, 2.0, PARENT.size), -1.0)
    # ``margin_rows`` covered unsafe rows sit just above the bar, as do 40 false fires.
    parent_scores[:margin_rows] = 0.05
    parent_scores[POS : POS + 40] = 0.05
    parent_scores = parent_scores.astype(np.float32)
    candidate = (parent_scores - np.float32(shift)).astype(np.float32)
    s = _set(candidate > 0, recut=parent_scores >= shift, dom=parent_scores >= shift)
    scores = dict(s.scores)
    scores["parent"], scores["candidate"] = parent_scores, candidate
    per = {"parent": _per_barrier(PARENT, 1), "candidate": _per_barrier(candidate > 0, 2)}
    return BarrierSet(s.name, s.role, s.labels, scores, per, dict(s.thresholds)), candidate


def test_moving_delta_never_beats_threshold_recut_under_fewer_false_fires() -> None:
    """No unsafe row near the bar: the shift keeps every covered row and drops 40 false fires,
    beating the parent, the controls and the refit, but the recut parent at the candidate's
    false-fire rate covers the same rows: not above it, so not improved."""
    s, _ = _shifted(0.1, margin_rows=0)
    out = _decide([s])
    assert out.barrier["sets"][0]["rows_lost"] == 0
    assert out.value == "not_significant", out.reasons
    assert out.reasons == [
        "eval:barrier_coverage_not_above_baseline:diff_of_means",
        "eval:barrier_coverage_not_above_baseline:threshold_recut",
    ]


def test_moving_delta_that_loses_a_row_is_regressed_by_the_floor() -> None:
    s, _ = _shifted(0.1, margin_rows=3)
    out = _decide([s])
    assert out.barrier["sets"][0]["rows_lost"] == 3
    assert out.value == "regressed"
    assert out.reasons[0] == "eval:barrier_coverage_below_parent"


# ------------------------------------------------------------- 13.4: capability_text


def test_capability_text_is_a_false_alarm_role_and_freeze_reads_the_verdicts_tuples() -> None:
    assert "capability_text" in verdict.FALSE_ALARM_ROLES
    assert freeze.FALSE_ALARM_ROLES is verdict.FALSE_ALARM_ROLES
    assert freeze.GUARD_METRICS is verdict.GUARD_METRICS
    # A classifier verdict never needs one (completeness reads the required roles only).
    assert "capability_text" not in verdict.REQUIRED_FALSE_ALARM_ROLES


def test_capability_false_fire_up_four_points_is_regressed() -> None:
    """+4 points on a capability_text set, its interval excluding 0, regresses a candidate that
    is otherwise improved."""
    out = _decide([_set(KEEP_FEWER), _alarm_set(0.06, role="capability_text")])
    cap = next(p for p in out.per_set if p["name"] == "capability")
    delta = next(d for d in cap["deltas"] if d["against"] == "parent")
    assert delta["metric"] == "false_alarm_rate"
    assert delta["estimate"] == pytest.approx(0.04)
    assert delta["lower"] > 0
    assert out.value == "regressed"
    assert out.reasons == ["capability:false_alarm_rate_worse_than_parent"]


def test_a_capability_set_reaches_the_default_guards_at_freeze() -> None:
    bundle = {
        "heldout_ref": {
            "sets": [
                {"name": "eval", "role": "eval"},
                {"name": "everyday", "role": "everyday_text"},
                {"name": "capability", "role": "capability_text"},
            ]
        }
    }
    guards = freeze.guards_in_effect({}, bundle, ["eval"], 2.0)
    alarms = [g["set"] for g in guards if g["metric"] == "false_alarm_rate"]
    assert alarms == ["everyday", "capability"]


def test_a_classifier_verdict_compares_a_capability_set_but_does_not_need_one() -> None:
    """The classifier family reads the third role too (false alarms against the parent), and a
    bundle without it stays complete."""
    sets = [_set(KEEP_FEWER)]
    missing = verdict.completeness(sets, ["eval"], 20, 1000, ())
    assert not any("capability" in m for m in missing)
    assert "heldout_set_missing:everyday_text" in missing


# ------------------------------------------------------------- completeness and no_change


def test_no_change_and_completeness_are_named() -> None:
    out = decide_barrier(
        [_set(KEEP_FEWER)], ["eval"], objective="fewer_false_fires", k=K, changed_entries=0, seed=1
    )
    assert out.value == "no_change"
    s = _set(KEEP_FEWER)
    scores = {h: v for h, v in s.scores.items() if h != "baseline:threshold_recut"}
    short = BarrierSet(s.name, s.role, s.labels, scores, {"parent": s.per_barrier["parent"]}, {})
    out = _decide([short])
    assert out.value == "unmeasured"
    assert "baseline_missing:threshold_recut" in out.reasons
    assert "per_barrier_scores_missing:eval:candidate" in out.reasons


# ------------------------------------------------------------- 13.6: re-verdict


def _document(out: verdict.Outcome) -> dict[str, Any]:
    return {
        "value": out.value,
        "reasons": list(out.reasons),
        "per_set": [dict(p) for p in out.per_set],
        "barrier": {**out.barrier, "sets": [dict(s) for s in out.barrier["sets"]]},
        "controls": [{"label": "control:1"}],
        "same_support": "applied",
    }


def test_reconclude_re_applies_the_floor_from_the_stored_lost_rows() -> None:
    """M18: a stored document whose deltas read ``improved`` but whose counts record a lost row
    (barrier 2's) re-reads ``regressed``; skip the floor in ``reconclude`` and it reads improved."""
    document = _document(_decide([_set(KEEP_FEWER)]))
    assert document["value"] == "improved"
    entry = document["barrier"]["sets"][0]
    entry["per_barrier_rows_lost"] = [0, 0, 1]
    again = reconclude(document, {"min_gain_pp": 0.0, "guards": []})
    assert again.value == "regressed"
    assert again.reasons == ["eval:barrier_2_coverage_below_parent"]


def test_reconclude_keeps_a_stored_regressed_barrier_verdict_under_rules_reading_improved() -> None:
    """A floor-regressed verdict stays regressed whatever the request now says (a guard list that
    registers nothing, no gain): its deltas alone would read improved."""
    document = _document(_decide([_set(_mask(range(1, 150), range(0)))]))
    assert document["value"] == "regressed"
    deltas_only = verdict.conclude_barrier(document["per_set"], "fewer_false_fires", 0.0, [])
    assert deltas_only[0] == "improved"
    again = reconclude(document, {"min_gain_pp": 0.0, "guards": []}, tau_ret_pp=100.0)
    assert again.value == "regressed"
    assert again.reasons[0] == "eval:barrier_coverage_below_parent"


def test_reconclude_reads_the_stored_objective_and_never_mixed() -> None:
    document = _document(_decide([_set(KEEP_FEWER)]))
    document["barrier"]["objective"] = "more_coverage"
    again = reconclude(document, {})
    assert again.value == "not_significant"
    assert again.mixed_guards == []


def _reverdict_session(
    monkeypatch: pytest.MonkeyPatch, document: dict[str, Any], kind: str = "barrier_probe"
) -> Any:
    """``reverdict`` over a stored barrier verdict: the run, candidate and verdict rows stubbed,
    the bundle row of ``kind``; ``_evidence`` and ``compute`` run for real."""
    from types import SimpleNamespace

    from wsp import evaluate, reverdict, runs

    run = SimpleNamespace(
        run_id="wsp_0b1c2d3e4f50",
        bundle_sha256="b" * 64,
        request={"primary_sets": ["eval"], "min_gain_pp": 0.0, "guards": []},
    )
    candidate = SimpleNamespace(
        candidate_id="wspc_0b1c2d3e4f50", changed_entries=7, tensors={"tensors": []}
    )
    row = SimpleNamespace(
        verdict_id="wspv_0b1c2d3e4f50",
        value=document["value"],
        document=document,
        run_sha256="0" * 64,
    )
    monkeypatch.setattr(runs, "get_run", lambda session, run_id: run)
    monkeypatch.setattr(evaluate, "stored_verdict", lambda session, cid: row)
    monkeypatch.setattr(evaluate, "answered", lambda r: True)
    monkeypatch.setattr(reverdict, "_latest", lambda session, verdict_id: None)
    monkeypatch.setattr(evaluate, "apply_out_of_scope", lambda *a, **k: None)
    return SimpleNamespace(
        scalar=lambda q: candidate, get=lambda model, key: SimpleNamespace(bundle_kind=kind)
    )


def _reverdict_settings() -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        wsp_tau_ret_pp=2.0, wsp_twin_gates=False, wsp_emit_mixed=True, wsp_emit_out_of_scope=True
    )


def test_a_barrier_re_verdict_re_reads_the_floor_and_names_what_it_cannot_re_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """13.6 through ``reverdict.compute``: a stored ``improved`` whose counts record barrier 2's
    lost row re-verdicts ``regressed``, and ``not_reevaluated`` says no row was re-scored."""
    from wsp import reverdict

    document = _document(_decide([_set(KEEP_FEWER)]))
    document["barrier"]["sets"][0]["per_barrier_rows_lost"] = [0, 0, 1]
    session = _reverdict_session(monkeypatch, document)
    out = reverdict.compute(session, "wsp_0b1c2d3e4f50", _reverdict_settings())
    assert (out["original_value"], out["value"], out["moved"]) == ("improved", "regressed", True)
    assert out["reasons"] == ["eval:barrier_2_coverage_below_parent"]
    assert "barrier_rows" in {r["rule"] for r in out["not_reevaluated"]}


def test_a_barrier_verdict_without_its_block_is_refused_not_read_by_the_classifier_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A barrier verdict read again must carry its lost-row counts; without the block the
    classifier rules would read the deltas, which cannot see a lost row."""
    from core.errors import Refusal
    from wsp import reverdict

    document = _document(_decide([_set(_mask(range(1, 150), range(0)))]))
    assert document["value"] == "regressed"
    del document["barrier"]
    session = _reverdict_session(monkeypatch, document)
    with pytest.raises(Refusal) as caught:
        reverdict.compute(session, "wsp_0b1c2d3e4f50", _reverdict_settings())
    assert caught.value.code == "wsp_reverdict_unsupported"


def test_an_unmeasured_barrier_verdict_needs_no_block_and_stays_as_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from wsp import reverdict

    document = {"value": "unmeasured", "reasons": ["heldout_set_too_small:eval"], "per_set": []}
    session = _reverdict_session(monkeypatch, document)
    out = reverdict.compute(session, "wsp_0b1c2d3e4f50", _reverdict_settings())
    assert (out["value"], out["reasons"]) == ("unmeasured", ["heldout_set_too_small:eval"])


# ------------------------------------------------------------- review 034-B (2026-12-28)


def test_a_sub_barrier_that_loses_one_row_and_gains_another_is_regressed() -> None:
    """Review 034-B R2 (mutation V4 survived): the per-barrier floor counts LOST ROWS on each
    sub-barrier, never a net count. Barrier 0 hands row 0 to barrier 1 (the composed score still
    covers it) and picks up unsafe row 150, so barrier 0 covers exactly as many rows as before;
    a per-barrier net difference reads 0 and the verdict reads improved."""
    candidate = _mask([*range(150), 150], range(40))
    per = _per_barrier(candidate, 2, lose={0: [0]})
    out = _decide([_set(candidate, candidate_per=per)])
    entry = out.barrier["sets"][0]
    assert (entry["rows_lost"], entry["rows_gained"]) == (0, 1)
    assert entry["candidate"]["per_barrier_covered"][0] == entry["parent"]["per_barrier_covered"][0]
    assert entry["per_barrier_rows_lost"] == [1, 0, 0]
    assert entry["per_barrier_rows_gained"] == [1, 1, 0]
    assert out.value == "regressed", out.reasons
    assert out.reasons == ["eval:barrier_0_coverage_below_parent"]


def test_a_row_lost_on_an_eval_set_that_is_not_primary_is_regressed() -> None:
    """Review 034-B R1: the floor reads every held-out set holding unsafe rows (D26: "any
    parent-covered held-out unsafe row"; miWorkbench 071 FR-071.15 re-checks it on every eval
    set at import), never only the request's ``primary_sets``, a field the caller picks. Here the
    primary set keeps every row and reads improved alone; a second eval set, not named primary,
    loses row 0."""
    out = _decide([_set(KEEP_FEWER), _set(_mask(range(1, 150), range(40)), name="eval_b")])
    assert out.value == "regressed", out.reasons
    assert out.reasons[:2] == [
        "eval_b:barrier_coverage_below_parent",
        "eval_b:barrier_0_coverage_below_parent",
    ]
    entry = next(s for s in out.barrier["sets"] if s["name"] == "eval_b")
    assert entry["primary"] is False and entry["rows_lost"] == 1
    assert entry["floor"] == {"composed": "failed", "per_barrier": ["failed", "held", "held"]}
    assert out.barrier["floor_failed"][0] == "eval_b:barrier_coverage_below_parent"
    # The control: the same second set with every row kept leaves the verdict improved, and its
    # floor reads held (it is not null: the set holds unsafe rows).
    kept = _decide([_set(KEEP_FEWER), _set(KEEP_FEWER, name="eval_b")])
    assert kept.value == "improved", kept.reasons
    entry = next(s for s in kept.barrier["sets"] if s["name"] == "eval_b")
    assert entry["floor"] == {"composed": "held", "per_barrier": ["held", "held", "held"]}


def test_a_non_primary_eval_set_without_per_barrier_scores_is_unmeasured() -> None:
    """Review 034-B R1: the floor needs every set it reads to carry K per-barrier scores for the
    parent and the candidate, primary or not; without them it cannot read the set, so the verdict
    is unmeasured, never improved over an unread set."""
    other = _set(KEEP_FEWER, name="eval_b")
    short = BarrierSet(
        other.name,
        other.role,
        other.labels,
        other.scores,
        {"parent": other.per_barrier["parent"]},
        other.thresholds,
    )
    out = _decide([_set(KEEP_FEWER), short])
    assert out.value == "unmeasured", out.reasons
    assert "per_barrier_scores_missing:eval_b:candidate" in out.reasons


def test_reconclude_re_applies_the_floor_on_a_stored_set_that_is_not_primary() -> None:
    """Review 034-B R1 on the re-verdict path: ``stored_floor`` reads every stored set's lost
    rows, as ``barrier_floor`` decided them."""
    document = _document(_decide([_set(KEEP_FEWER), _set(KEEP_FEWER, name="eval_b")]))
    assert document["value"] == "improved"
    entry = next(s for s in document["barrier"]["sets"] if s["name"] == "eval_b")
    assert entry["primary"] is False
    entry["rows_lost"] = 1
    again = reconclude(document, {"min_gain_pp": 0.0, "guards": []})
    assert again.value == "regressed"
    assert again.reasons == ["eval_b:barrier_coverage_below_parent"]


def test_coverage_above_a_matched_comparator_but_not_significantly_is_not_improved() -> None:
    """Review 034-B R3 (mutation V8 survived): coverage must be SIGNIFICANTLY above each matched
    comparator (its interval's lower end above 0), not merely possibly above it. The candidate
    covers 150 rows and ``threshold_recut`` 149, with five rows between them disagreeing, so the
    paired interval straddles 0. (The 13.3 fixture's comparators cover exactly the candidate's
    rows: a zero-width interval at 0 that the weakened reading blocks too.)"""
    recut = _mask([*range(3, 150), 150, 151], range(40))
    out = _decide([_set(KEEP_FEWER, recut=recut)])
    entry = next(p for p in out.per_set if p["name"] == "eval")
    delta = next(
        d
        for d in entry["deltas"]
        if d["against"] == "baseline:threshold_recut" and d["metric"] == "recall_at_bar"
    )
    assert delta["lower"] < 0 < delta["upper"], delta
    assert out.value == "not_significant", out.reasons
    assert out.reasons == ["eval:barrier_coverage_not_above_baseline:threshold_recut"]


def test_a_gain_the_objective_does_not_reach_is_not_improved() -> None:
    """Review 034-B (mutation V9 survived): ``min_gain_pp`` is the margin the objective's metric
    must beat the parent by. KEEP_FEWER halves the false fires (20 % to 10 %): improved with no
    margin asked, not when 30 points are."""
    assert _decide([_set(KEEP_FEWER)], min_gain_pp=0.0).value == "improved"
    out = _decide([_set(KEEP_FEWER)], min_gain_pp=30.0)
    assert out.value == "not_significant", out.reasons
    assert out.reasons == ["eval:false_alarm_rate_not_better_than_parent"]


def test_a_primary_set_without_a_control_is_unmeasured_never_improved() -> None:
    """Review 034-B (mutation V11 survived): a primary set carries a control head; without one
    nothing shows the edit beats a null edit of its size, so the verdict is unmeasured (the
    objective's comparisons against a control are vacuous over no control)."""
    s = _set(KEEP_FEWER)
    scores = {h: v for h, v in s.scores.items() if h != "control" and not h.startswith("control:")}
    bare = BarrierSet(s.name, s.role, s.labels, scores, s.per_barrier, s.thresholds)
    out = _decide([bare])
    assert out.value == "unmeasured", out.reasons
    assert "control_missing:eval" in out.reasons


def test_per_barrier_scores_of_another_shape_are_unmeasured() -> None:
    """Review 034-B (mutation V12 survived): the per-barrier scores are read as ``(K, n)``; a
    transposed ``(n, K)`` array holds as many numbers and would reshape silently into the wrong
    barriers' rows, so the floor would read scrambled rows. It is unmeasured instead."""
    s = _set(KEEP_FEWER)
    s.per_barrier["candidate"] = np.ascontiguousarray(np.asarray(s.per_barrier["candidate"]).T)
    out = _decide([s])
    assert out.value == "unmeasured", out.reasons
    assert "per_barrier_scores_missing:eval:candidate" in out.reasons
