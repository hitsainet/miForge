"""A ``jlens_layers`` re-verdict (operator, 2026-12-23): re-read from the stored verdict's per-head
gate checks, judged on the layers the candidate's STORED PATCH edits. Nothing is resampled and no
scorer is called, so re-verdicting wspc_7a41983b15f4 (stored ``unmeasured`` for the unedited
layers 20, 24, 28) uses no new held-out set.

The fixture is the live shape: bundle layers 16, 20, 24, 28; the patch edits 16; the stored
``fidelity`` block carries layer 16 only, with the logit lens's matrix checks ``not_run``."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from core.errors import Refusal
from wsp import evaluate, lineage, reverdict, verdict

BUNDLE = (16, 20, 24, 28)


def _row(structural: str, envelope: str) -> dict[str, str]:
    return {"structural": structural, "envelope": envelope}


def _stored(row_reason: str | None = None) -> dict[str, Any]:
    checks = {
        "baseline:logit_lens": {"16": _row("not_run", "not_run")},
        "baseline:refit": {"16": _row("pass", "fail")},
        "candidate": {"16": _row("pass", "pass")},
        "control": {"16": _row("fail", "fail")},
        "parent": {"16": _row("pass", "fail")},
    }
    reasons = [f"layer_missing:eval:{h}:{x}" for h in sorted(checks) for x in (20, 24, 28)]
    if row_reason:
        reasons.append(row_reason)
    return {
        "value": "unmeasured",
        "reasons": reasons,
        "per_set": [],
        "fidelity": {
            "layers": list(BUNDLE),
            "per_set": [
                {
                    "name": "eval",
                    "role": "eval",
                    "primary": False,
                    "checks": checks,
                    "failing_checks": {},
                    "diagnostics": [],
                }
            ],
        },
    }


def _world(
    monkeypatch: pytest.MonkeyPatch, edited: tuple[int, ...], stored: dict[str, Any]
) -> None:
    patch = {
        "tensors": [
            {"name": f"lens_layer.{x}", "base_sha256": f"{x % 10}" * 64, "edited_sha256": "e" * 64}
            for x in edited
        ]
    }
    run = SimpleNamespace(
        run_id="wsp_ccfa6f205954",
        bundle_sha256="b" * 64,
        request={"primary_sets": ["eval"], "kind": "repair"},
    )
    candidate = SimpleNamespace(
        candidate_id="wspc_7a41983b15f4",
        changed_entries=5,
        tensors={"tensors": [{"name": "lens_layer.16", "changed_entries": 5}]},
    )
    row = SimpleNamespace(
        verdict_id="wspv_000000000001",
        value=stored["value"],
        document=stored,
        run_sha256="0" * 64,
    )
    monkeypatch.setattr(reverdict, "_evidence", lambda session, run_id: (run, candidate, row))
    monkeypatch.setattr(reverdict, "_latest", lambda session, verdict_id: None)
    monkeypatch.setattr(
        lineage, "stored_patch", lambda settings, c: (json.dumps(patch).encode(), b"")
    )
    monkeypatch.setattr(evaluate, "apply_out_of_scope", lambda *a, **k: None)


def _settings() -> Any:
    return SimpleNamespace(
        wsp_tau_ret_pp=2.0,
        wsp_twin_gates=False,
        wsp_emit_mixed=True,
        wsp_emit_out_of_scope=True,
    )


def _compute(
    monkeypatch: pytest.MonkeyPatch, edited: tuple[int, ...], stored: dict[str, Any]
) -> dict[str, Any]:
    _world(monkeypatch, edited, stored)
    run, _, _ = reverdict._evidence(None, "")  # type: ignore[arg-type]
    bundle = SimpleNamespace(
        bundle_kind="jlens_layers",
        manifest={
            "identity": {"layers": list(BUNDLE)},
            "tensors": [{"name": f"lens_layer.{x}", "sha256": f"{x % 10}" * 64} for x in BUNDLE],
        },
    )
    session = SimpleNamespace(get=lambda model, key: bundle)
    return reverdict.compute(session, run.run_id, _settings())  # type: ignore[arg-type]


def test_the_live_candidate_re_verdicts_improved_from_its_stored_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _compute(monkeypatch, (16,), _stored())
    assert out["original_value"] == "unmeasured"
    assert out["value"] == "improved", out["reasons"]
    assert out["moved"] is True
    assert "unedited_layers_equal_to_parent:20,24,28" in out["reasons"]
    assert out["rules"]["fidelity_rules"] == verdict.FIDELITY_RULES
    assert {r["rule"] for r in out["not_reevaluated"]} == {"fidelity_diagnostics", "row_counts"}


def test_an_edited_layer_missing_from_the_stored_checks_stays_unmeasured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _compute(monkeypatch, (16, 24), _stored())
    assert out["value"] == "unmeasured"
    assert "layer_missing:eval:candidate:24" in out["reasons"]


def test_a_stored_row_count_reason_is_carried(monkeypatch: pytest.MonkeyPatch) -> None:
    out = _compute(monkeypatch, (16,), _stored("heldout_set_too_small:eval"))
    assert out["value"] == "unmeasured"
    assert out["reasons"][0] == "heldout_set_too_small:eval"


def test_a_run_without_primary_sets_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _world(monkeypatch, (16,), _stored())
    run, candidate, row = reverdict._evidence(None, "")  # type: ignore[arg-type]
    run.request = {}
    bundle = SimpleNamespace(bundle_kind="jlens_layers", manifest={"identity": {}})
    with pytest.raises(Refusal):
        reverdict._fidelity(
            SimpleNamespace(get=lambda m, k: bundle),  # type: ignore[arg-type]
            _settings(),
            run,
            candidate,
            row.document,
        )


@pytest.mark.parametrize(
    ("kind", "has_block", "refused"),
    [("jlens_layers", True, False), ("jlens_layers", False, True), ("jlens_watchlist", True, True)],
)
def test_evidence_admits_only_a_layers_verdict_with_stored_checks(
    monkeypatch: pytest.MonkeyPatch, kind: str, has_block: bool, refused: bool
) -> None:
    from wsp import runs

    run = SimpleNamespace(run_id="r", bundle_sha256="b")
    row = SimpleNamespace(document={"fidelity": {}} if has_block else {})
    if has_block:
        row.document["fidelity"] = {"per_set": []}
    monkeypatch.setattr(runs, "get_run", lambda session, run_id: run)
    monkeypatch.setattr(evaluate, "stored_verdict", lambda session, cid: row)
    monkeypatch.setattr(evaluate, "answered", lambda r: True)
    session = SimpleNamespace(
        scalar=lambda q: SimpleNamespace(candidate_id="c"),
        get=lambda model, key: SimpleNamespace(bundle_kind=kind),
    )
    if refused:
        with pytest.raises(Refusal) as caught:
            reverdict._evidence(session, "r")  # type: ignore[arg-type]
        assert caught.value.code == "wsp_reverdict_unsupported"
    else:
        assert reverdict._evidence(session, "r")[2] is row  # type: ignore[arg-type]
