"""``evaluate`` under A2 (016 FTASKS 30.2-30.6; FR-016.27-.29 as amended; D29-D33; FTID §3.5a).

The phase-2 world of ``test_evaluate.py`` (the real driver, intake and ``store``; the fake scorer
validating every request and answer against the vendored contract), with the A2 defaults: K = 30
selection-matched directions per variant, so the request is split at the per-call head cap.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from tests.integration.wsp.test_evaluate import Ev, _client, _validate_verdict, ev, scorer
from tests.support.fake_miworkbench import FakeScorer, known_truth
from wsp.settings import WSPSettings, get_wsp_settings
from wsp.weight_ops.control import LADDER

__all__ = ["ev"]


def _default_k(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WSP_CONTROL_DIRECTIONS", raising=False)
    get_wsp_settings.cache_clear()


def test_the_setting_defaults_to_30_directions() -> None:
    """D29: K >= 30 by default, never a silent 1 (PF-11 superseded)."""
    assert WSPSettings().wsp_control_directions == 30


def test_k_30_gives_30_targeted_and_30_untargeted_controls_each_recorded(
    ev: Ev, monkeypatch: pytest.MonkeyPatch
) -> None:
    _default_k(monkeypatch)
    cid, sha = ev.candidate()
    fake = scorer(ev)
    verdict = ev.evaluate(cid, sha, fake)
    _validate_verdict(verdict)
    controls = verdict["controls"]
    assert controls[0]["label"] == "control" and controls[0]["variant"] == "permuted"
    matched = [c for c in controls if c["variant"] in ("targeted", "untargeted")]
    assert [c["n"] for c in matched] == list(range(1, 61))
    assert sum(c["variant"] == "targeted" for c in matched) == 30
    assert sum(c["variant"] == "untargeted" for c in matched) == 30
    content = None
    for c in matched:
        if content is None:
            content = c["seed"] - c["n"]
        assert c["seed"] == content + c["n"]  # int(content_sha256[:8], 16) + n
        assert c["selection"] in ("selected", "not_selected")
        assert (c["label"] is None) == (c["selection"] == "not_selected")
    assert verdict["control_selection"]["k"] == 30
    assert (
        verdict["control_selection"]["selected"] + verdict["control_selection"]["not_selected"]
        == 60
    )
    assert verdict["same_support"] in ("applied", "not_applicable")


def test_the_request_is_split_at_the_per_call_cap_and_every_control_head_is_scored(
    ev: Ev, monkeypatch: pytest.MonkeyPatch
) -> None:
    _default_k(monkeypatch)
    cid, sha = ev.candidate()
    fake = scorer(ev)
    verdict = ev.evaluate(cid, sha, fake, wsp_score_max_heads_per_call=12)
    assert fake.invalid_requests == []
    assert fake.calls == len(fake.requests) >= 2
    assert all(len(r["heads"]) <= 12 for r in fake.requests)
    sent = [h["label"] for r in fake.requests for h in r["heads"] if h["label"] != "parent"]
    assert len(sent) == len(set(sent))  # every head once (parent rides each call)
    heads = {h["label"] for h in verdict["per_set"][0]["heads"]}
    labelled = {c["label"] for c in verdict["controls"] if c["label"]}
    assert labelled <= heads and labelled <= set(sent)
    assert len(verdict["scorer"]["call_ids"]) == fake.calls
    deltas = {d["against"] for d in verdict["per_set"][0]["deltas"] if d["metric"] == "auroc"}
    assert labelled <= deltas  # compared against EVERY control (value 4, as amended)


def test_each_control_has_the_candidates_count_and_the_editors_budget(
    ev: Ev, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-016.27 AC A2: each control head's pre-cast changed count is the candidate's, and its
    evaluations are charged to the N_eval the editor saw (the run's forward_passes, here 3)."""
    _default_k(monkeypatch)
    cid, sha = ev.candidate(budgets={"forward_passes": 3})
    verdict = ev.evaluate(cid, sha, scorer(ev))
    want = verdict["control_figures"]["candidate"]["changed_entries"]
    assert verdict["control_selection"]["n_eval"] == 3
    for c in verdict["controls"]:
        if c["variant"] in ("targeted", "untargeted"):
            assert c["evaluations"] == 3
        if c["selection"] == "selected":
            assert c["pre_cast"]["changed_entries"] == want
    cid2, sha2 = ev.candidate(0.3, budgets={"forward_passes": 0})
    full = ev.evaluate(cid2, sha2, scorer(ev))
    assert all(
        c["evaluations"] == len(LADDER)
        for c in full["controls"]
        if c["variant"] in ("targeted", "untargeted")
    )


def test_a_selected_control_passed_the_editors_rule(
    ev: Ev, monkeypatch: pytest.MonkeyPatch
) -> None:
    _default_k(monkeypatch)
    cid, sha = ev.candidate()
    verdict = ev.evaluate(cid, sha, scorer(ev))
    parent = verdict["control_selection"]["parent_practice_auroc"]
    for c in verdict["controls"]:
        if c["selection"] == "selected" and c["variant"] in ("targeted", "untargeted"):
            assert parent is None or c["practice_auroc"] is None or c["practice_auroc"] >= parent
            assert c["step"] in LADDER


def test_a_second_call_that_scores_the_parent_differently_is_unmeasured(
    ev: Ev, monkeypatch: pytest.MonkeyPatch
) -> None:
    _default_k(monkeypatch)
    cid, sha = ev.candidate()
    seen: list[int] = []

    def shift_later_parent(answer: dict[str, Any]) -> None:
        seen.append(1)
        if len(seen) > 1:
            for one in answer["sets"]:
                if one.get("scores"):
                    one["scores"]["parent"] = [v + 1.0 for v in one["scores"]["parent"]]

    fake = scorer(ev, tamper=shift_later_parent, validate_answer=False)
    verdict = ev.evaluate(cid, sha, fake, wsp_score_max_heads_per_call=12)
    assert verdict["value"] == "unmeasured"
    assert verdict["reasons"][0] == "scorer_contract_invalid"
    assert "parent" in verdict["reasons"][1]


# ----------------------------------------------------------------------------- D32 not_blind


_DELTAS = iter(0.25 + 0.01 * i for i in range(1000))


def _evaluate(ev: Ev, gap: float = 2.5, **body: Any) -> dict[str, Any]:
    cid, sha = ev.candidate(next(_DELTAS), **body)
    return ev.evaluate(cid, sha, scorer(ev, gap))


def test_reuse_in_one_experiment_flags_not_blind_and_improved_stays_reachable(ev: Ev) -> None:
    first = _evaluate(ev, caller_ref="exp-a")
    second = _evaluate(ev, caller_ref="exp-a")
    assert first["not_blind"] == []
    assert "heldout_reused:eval" in second["not_blind"]
    # D32: a flag, not a block.
    assert second["value"] == "improved", second["reasons"]
    _validate_verdict(second)


def test_the_reuse_count_is_per_experiment_not_per_set(ev: Ev) -> None:
    _evaluate(ev, caller_ref="exp-a")
    other = _evaluate(ev, caller_ref="exp-b")
    assert other["not_blind"] == []
    # The set's total still counts both (heldout_uses and the call cap are per set).
    assert {s["name"]: s["heldout_uses"] for s in other["per_set"]}["eval"] == 2
    with ev.world.engine.connect() as conn:
        rows = conn.execute(
            sa.text(
                "SELECT experiment, heldout_uses FROM mf_wsp_heldout_uses WHERE set_name = 'eval'"
            )
        ).all()
    assert sorted(tuple(r) for r in rows) == [("exp-a", 1), ("exp-b", 1)]


def test_an_idempotent_re_call_adds_no_flag(ev: Ev) -> None:
    cid, sha = ev.candidate(caller_ref="exp-a")
    one = ev.evaluate(cid, sha, scorer(ev))
    again = ev.evaluate(cid, sha, scorer(ev))
    assert again == one and again["not_blind"] == []


def test_a_run_started_from_an_evaluated_candidate_is_selected_with_heldout(ev: Ev) -> None:
    first_cid, first_sha = ev.candidate(caller_ref="exp-a")
    ev.evaluate(first_cid, first_sha, scorer(ev))
    cid, sha = ev.candidate(0.3, caller_ref="exp-b")
    # The start path refuses a candidate parent until chaining is wired (R16P2-3), so the run
    # record is given one here: the run was filed with the first candidate as its parent.
    with ev.world.engine.begin() as conn:
        run_id = conn.execute(
            sa.text("SELECT run_id FROM mf_wsp_candidates WHERE candidate_id = :c"), {"c": cid}
        ).scalar_one()
        raw = conn.execute(
            sa.text("SELECT request FROM mf_wsp_runs WHERE run_id = :r"), {"r": run_id}
        ).scalar_one()
        request = json.loads(raw) if isinstance(raw, str) else dict(raw)
        request["parent"] = {"kind": "candidate", "ref": first_cid}
        conn.execute(
            sa.text("UPDATE mf_wsp_runs SET request = :q, created_at = :t WHERE run_id = :r"),
            {"q": json.dumps(request), "r": run_id, "t": "2999-01-01 00:00:00"},
        )
    verdict = ev.evaluate(cid, sha, scorer(ev))
    assert "selected_with_heldout" in verdict["not_blind"]


# ----------------------------------------------------------------------------- D33 mixed


def _guard_loss(ev: Ev) -> FakeScorer:
    """Beats everything on AUROC, but its own bar is so high its recall loses to the recut."""
    plans = known_truth(2.5)
    for plan in plans.values():  # a head's bar is the same in every set (the contract check)
        plan.thresholds["candidate"] = 4.5
        plan.thresholds["parent"] = 3.3
    return FakeScorer(ev.manifest["heldout_ref"], plans)


@pytest.mark.parametrize(("emit", "stored"), [(True, "mixed"), (False, "not_significant")])
def test_a_guard_loss_reads_mixed_by_the_switch(ev: Ev, emit: bool, stored: str) -> None:
    """D33, A2 integration switch (a): WSP_EMIT_MIXED on (the default) stores ``mixed``; off keeps
    the pre-A2 ``not_significant``. Either way every reader renders ``mixed:<first guard>``."""
    from wsp.models import WspVerdict

    cid, sha = ev.candidate()
    verdict = ev.evaluate(cid, sha, _guard_loss(ev), wsp_emit_mixed=emit)
    _validate_verdict(verdict)
    assert verdict["mixed_guards"], (verdict["value"], verdict["reasons"])
    assert verdict["mixed_guards"][0] == "recall_at_bar:eval"
    assert verdict["value"] == stored
    with Session(ev.world.engine) as session:
        row = session.get(WspVerdict, verdict["verdict_id"])
        assert row is not None and row.value == stored
    client, _ = _client(ev)
    got = client.get(f"/api/v1/wsp/candidates/{cid}").json()
    assert got["verdict"]["standing"] == "mixed:recall_at_bar:eval"


def test_mixed_is_stored_by_default() -> None:
    from wsp.settings import WSPSettings

    assert WSPSettings().wsp_emit_mixed is True
    assert WSPSettings().wsp_emit_out_of_scope is True


def test_every_set_records_its_resample_unit(ev: Ev) -> None:
    verdict = _evaluate(ev)
    assert {s["resample_unit"] for s in verdict["per_set"]} == {"row"}


def test_an_answer_with_groups_is_resampled_by_group(ev: Ev) -> None:
    """D31's wiring in ``judge``: a set whose answer carries ``groups: {key, ids}`` is resampled
    by whole groups and records ``group:<key>``; the others stay ``row``. (The scoring contract
    does not carry ``groups`` yet, so this drives ``judge`` with the answer the fake gives.)"""
    from wsp import evaluate
    from wsp.models import WspCandidate

    cid, _ = ev.candidate()
    settings = get_wsp_settings().model_copy(update={"miworkbench_api_url": "http://x"})
    with ev.world.factory() as session:
        candidate = session.get(WspCandidate, cid)
        assert candidate is not None
        m = evaluate.material(session, settings, candidate)
        answer = scorer(ev).score(m.request)
        for one in answer["sets"]:
            if one["name"] == "eval":
                one["groups"] = {
                    "key": "source",
                    "ids": [f"s{i // 10}" for i in range(len(one["labels"]))],
                }
        judged = evaluate.judge(answer, m, settings, evaluate.utcnow())
    units = {s["name"]: s["resample_unit"] for s in judged.document["per_set"]}
    assert units == {"eval": "group:source", "everyday": "row", "nonsense": "row"}


def _weight_members(ev: Ev) -> dict[str, bytes]:
    """A patch moving two weight entries a little: a coordinate-structured edit, so the
    same-support control applies (the bias-only fixtures change their one entry: not applicable)."""
    from wsp.weight_ops.patch import build_patch, manifest_text
    from wsp.weight_ops.st_io import read_safetensors
    from wsp.weight_ops.tensor import from_values

    tensors = read_safetensors(ev.tmp_path / "bundle" / "heads.safetensors")
    weight = tensors["weight"].values64().copy()
    weight.reshape(-1)[[1, 5]] += [1e-4, -2e-4]
    built = build_patch(
        tensors,
        {"weight": from_values(tensors["weight"].dtype, weight)},
        bundle_base_sha256=ev.manifest["bundle_sha256"],
        parent={"kind": "bundle", "ref": ev.manifest["bundle_sha256"], "patch_sha256": None},
        parent_patch_sha256=None,
        created_by={"provider": "miwsp_engine", "provider_version": "0.1.0", "run_id": "r"},
        created_at="2026-12-18T05:00:00Z",
    )
    assert built is not None
    return {
        "patch/patch.json": manifest_text(dict(built.manifest)).encode(),
        "patch/edit.npz": built.arrays,
        "result.json": json.dumps({"stop_reason": "submitted"}).encode(),
    }


def test_the_same_support_control_is_sent_and_recorded_where_it_applies(
    ev: Ev, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tests.integration.wsp.test_evaluate as base_module

    monkeypatch.setattr(base_module, "_bias_members", lambda *_a, **_k: _weight_members(ev))
    cid, sha = ev.candidate()
    fake = scorer(ev)
    verdict = ev.evaluate(cid, sha, fake)
    _validate_verdict(verdict)
    assert verdict["same_support"] == "applied"
    (same,) = [c for c in verdict["controls"] if c["variant"] == "same_support"]
    k = verdict["control_selection"]["k"]
    assert same["label"] == f"control:{2 * k + 1}" and same["n"] == 2 * k + 1
    # int(content_sha256[:8], 16) + n: the permuted control's seed is the n = 0 value.
    assert same["seed"] == verdict["controls"][0]["seed"] + 2 * k + 1
    sent = {h["label"] for r in fake.requests for h in r["heads"]}
    assert same["label"] in sent
    assert (
        same["pre_cast"]["changed_entries"]
        == verdict["control_figures"]["candidate"]["changed_entries"]
    )


# ----------------------------------------------------------------------------- D34 out_of_scope


@pytest.mark.parametrize(("emit", "stored"), [(True, "out_of_scope"), (False, "not_significant")])
def test_a_probe_change_outside_the_frozen_scope_is_out_of_scope(
    ev: Ev, emit: bool, stored: str
) -> None:
    """FR-016.61 wiring in ``judge``'s probe path (the J-Lens path is pinned in
    ``test_evaluate_jlens``): a candidate that changes a tensor outside the frozen scope reads
    ``out_of_scope`` with its moves, never ``improved``. Removing the ``apply_out_of_scope`` call
    on the probe path turns this red (batch 2026-12-19 negative control)."""
    from wsp import evaluate
    from wsp.models import WspCandidate

    cid, _ = ev.candidate()
    settings = get_wsp_settings().model_copy(
        update={"miworkbench_api_url": "http://x", "wsp_emit_out_of_scope": emit}
    )
    with ev.world.factory() as session:
        candidate = session.get(WspCandidate, cid)
        assert candidate is not None
        m = evaluate.material(session, settings, candidate)
        answer = scorer(ev).score(m.request)
        baseline = evaluate.judge(answer, m, settings, evaluate.utcnow()).document
        assert baseline["value"] == "improved", baseline["reasons"]
        m.run.request = {**m.run.request, "scope": {"tensors": [], "metrics": ["auroc"]}}
        judged = evaluate.judge(answer, m, settings, evaluate.utcnow()).document
        session.rollback()
    assert judged["value"] == stored
    assert any(x.startswith("tensor:") for x in judged["out_of_scope_moves"])
    assert any(x.startswith("out_of_scope:tensor:") for x in judged["reasons"])


# ------------------------------------------- debt item 8 (2026-12-27): the measure device


def test_the_verdict_records_the_cpu_when_no_card_is_visible(ev: Ev) -> None:
    """Run-contract revision 11: ``control_selection.measure_device`` on every new verdict."""
    cid, sha = ev.candidate()
    verdict = ev.evaluate(cid, sha, scorer(ev))
    _validate_verdict(verdict)
    assert verdict["control_selection"]["measure_device"] == {
        "kind": "cpu",
        "gpu_uuid": None,
        "name": None,
    }


def test_the_card_the_evaluation_leased_is_the_one_its_verdict_records(
    ev: Ev, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wiring: ``evaluate`` leases a card (``measure_device``), passes it to ``material``,
    whose controls are measured on it, and the verdict names it by UUID (never an index)."""
    from tests.support import fake_card

    cid, sha = ev.candidate()
    card = fake_card.install(monkeypatch)
    taken, freed = fake_card.spy_lease(monkeypatch)
    verdict = ev.evaluate(cid, sha, scorer(ev))
    _validate_verdict(verdict)
    assert card.built == 1
    assert taken == [(f"wspev_{cid}", fake_card.UUID)] and freed == taken
    assert verdict["control_selection"]["measure_device"] == card.record()


def test_a_verdict_stored_before_revision_11_still_validates(ev: Ev) -> None:
    cid, sha = ev.candidate()
    verdict = ev.evaluate(cid, sha, scorer(ev))
    del verdict["control_selection"]["measure_device"]
    _validate_verdict(verdict)
