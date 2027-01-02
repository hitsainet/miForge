"""FR-026.1 to .4: the gate, the control, the lens and the identity (NC M1-M4, M6, M7).

The plan reads the gate only from miWorkbench (IC-2): these tests drive the REAL client through a
scripted miWorkbench transport whose answers validate against the vendored contract, then hand
its answer to the plan, so a body-borne gate has no path in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from clients import miworkbench
from core.errors import Refusal
from training.runtypes import fold

LENS = "a" * 64


def _gate(decision: str = "go", state: str = "go", **extra: Any) -> dict[str, Any]:
    # The shape miWorkbench really answers on GET /jlens/artifacts/{slug}/gate (answers r52+:
    # `bound` carries all four keys, as services/jlens_gate.py builds it; the gate block is
    # GateBlock.to_dict; legacy_unbound is false on a bound gate, as the live
    # llama-3.1-8b-instruct@merge-20261217 read shows).
    return {
        "model_id": "llama",
        "decision": decision,
        "rationale": "replicated",
        "blocking": decision == "no_go",
        "has_bands": True,
        "gate": {
            "applies": True,
            "slug": "llama",
            "decision": decision,
            "state": state,
            "stale_reason": None,
            "identity_check": "match",
            "lens_sha256": LENS,
            "note": None,
            "override": None,
            "warnings": [],
        },
        "decided_at": "2026-12-17T20:11:00Z",
        "decided_by": "operator",
        "approval_id": None,
        "bound": {
            "lens_sha256": LENS,
            "band_report_sha256": "b" * 64,
            "replication_report_id": "rep-1",
            "identity": {"repo_id": "meta-llama/Llama-3.1-8B-Instruct"},
        },
        "legacy_unbound": False,
        **extra,
    }


def _record(control: bool = True) -> dict[str, Any]:
    r: dict[str, Any] = {
        "lens_sha256": LENS,
        "intervened_outcome": 0.4,
        "steering_recipe": {"primitive": "projective_ablation"},
    }
    if control:
        r["control"] = {"k": 1, "seed": 7, "construction": "gaussian_unit_norm"}
        r["control_outcome"] = 0.05
    return r


def _facts(llama_dir: Path) -> fold.ModelFacts:
    from wsp.weight_ops.st_io import read_safetensors

    names = list(read_safetensors(llama_dir / "model.safetensors"))
    return fold.ModelFacts.read(llama_dir, names)


WRITE_SCOPE = fold.Scope(
    kind="write", layers=(0, 1), positions="all", primitive="projective_ablation"
)


def _plan(
    llama_dir: Path,
    *,
    gate: Any = None,
    record: Any = None,
    identity: str = "match",
    profile_lens: str = LENS,
) -> fold.FoldPlan:
    return fold.plan(
        gate=gate,
        record=record,
        record_lens_sha256=LENS,
        profile={
            "lens_sha256": profile_lens,
            "layers": [0, 1],
            "positions": "all",
            "primitive": "projective_ablation",
            "tokens": [{"token": "a", "ids": [3]}],
        },
        identity_comparison={"check": identity, "changed": ["weights_sha256"]},
        facts=_facts(llama_dir),
        scope=WRITE_SCOPE,
    )


def _codes(p: fold.FoldPlan) -> set[str]:
    return {r.code for r in p.refusals}


def test_go_with_control_lens_and_identity_folds(llama_dir: Path) -> None:
    p = _plan(llama_dir, gate=_gate(), record=_record())
    assert p.foldable, p.as_dict()


@pytest.mark.parametrize(
    "gate",
    [
        None,
        _gate("no_go", "no_go"),
        _gate("go_at_larger_scale", "go_at_larger_scale"),
        _gate("go", "stale"),
        _gate("go", "none"),
        _gate("go", legacy_unbound=True),
        _gate("go_at_larger_scale", "go"),
        _gate("no_go", "go"),
    ],
    ids=[
        "none",
        "no_go",
        "go_at_larger_scale",
        "stale",
        "state_none",
        "legacy_unbound",
        "larger_scale_decision_only",
        "no_go_decision_only",
    ],
)
def test_every_non_go_gate_refuses(llama_dir: Path, gate: Any) -> None:
    assert fold.LENS_NOT_GATED in _codes(_plan(llama_dir, gate=gate, record=_record()))


def test_an_override_on_a_no_go_gate_is_ignored(llama_dir: Path) -> None:
    gate = _gate("no_go", "no_go")
    gate["gate"]["override"] = {"approval_id": "apr_" + "0" * 32, "use_class": "fold"}
    assert fold.LENS_NOT_GATED in _codes(_plan(llama_dir, gate=gate, record=_record()))


def test_a_record_without_its_control_refuses(llama_dir: Path) -> None:
    assert _codes(_plan(llama_dir, gate=_gate(), record=_record(control=False))) == {
        fold.CONTROL_MISSING
    }


def test_a_different_lens_refuses(llama_dir: Path) -> None:
    p = _plan(llama_dir, gate=_gate(), record=_record(), profile_lens="b" * 64)
    # The record's lens differs, and the gate is bound to the record's lens, not the profile's.
    assert _codes(p) == {fold.LENS_MISMATCH, fold.LENS_NOT_GATED}


@pytest.mark.parametrize(
    ("check", "code"),
    [("stale", fold.LENS_STALE), ("not_checked", fold.LENS_IDENTITY_UNRECORDED)],
)
def test_identity_refusals(llama_dir: Path, check: str, code: str) -> None:
    assert _codes(_plan(llama_dir, gate=_gate(), record=_record(), identity=check)) == {code}


def test_every_refusal_is_reported_at_once(llama_dir: Path) -> None:
    p = _plan(
        llama_dir, gate=None, record=_record(False), identity="not_checked", profile_lens="b" * 64
    )
    assert _codes(p) == {
        fold.LENS_NOT_GATED,
        fold.CONTROL_MISSING,
        fold.LENS_MISMATCH,
        fold.LENS_IDENTITY_UNRECORDED,
    }


# ---------------------------------------------------------------- the client (IC-2)


def _serve(monkeypatch: pytest.MonkeyPatch, body: Any, status: int = 200) -> list[str]:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(status, json=body)

    monkeypatch.setattr(miworkbench, "_transport", httpx.MockTransport(handler))
    return calls


def test_the_client_reads_the_recorded_gate_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _serve(monkeypatch, _gate("no_go", "no_go"))
    gate = miworkbench.read_jlens_gate("llama", base_url="http://wb")
    assert calls == ["/api/v1/jlens/artifacts/llama/gate"]
    assert gate is not None and gate["decision"] == "no_go"


def test_a_null_answer_is_no_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, None)
    assert miworkbench.read_jlens_gate("llama", base_url="http://wb") is None


def test_an_answer_off_the_contract_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, {"decision": "go"})
    with pytest.raises(Refusal) as err:
        miworkbench.read_jlens_gate("llama", base_url="http://wb")
    assert err.value.code == miworkbench.GATE_CONTRACT_INVALID


def test_unset_refuses_by_name_with_no_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _serve(monkeypatch, _gate())
    with pytest.raises(Refusal) as err:
        miworkbench.read_jlens_gate("llama", base_url="")
    assert err.value.code == miworkbench.GATE_NOT_CONFIGURED and calls == []


def test_the_record_is_named_by_its_digest() -> None:
    a, b = _record(), _record(control=False)
    assert fold.find_record([b, a], fold.record_id(a)) == a
    assert fold.find_record([b], fold.record_id(a)) is None


# ---------------------------------------------------------------- R1 (review 2026-12-19)


def test_a_gate_with_no_state_refuses(llama_dir: Path) -> None:
    """R1 item 3: an absent ``gate.state`` is not a pass (it was fail-open)."""
    no_state = _gate()
    del no_state["gate"]["state"]
    assert fold.LENS_NOT_GATED in _codes(_plan(llama_dir, gate=no_state, record=_record()))
    no_block = _gate(gate=None)
    assert fold.LENS_NOT_GATED in _codes(_plan(llama_dir, gate=no_block, record=_record()))


@pytest.mark.parametrize(
    "bound", [None, {}, {"lens_sha256": "c" * 64}], ids=["null", "empty", "other_lens"]
)
def test_a_gate_not_bound_to_the_profiles_lens_refuses(llama_dir: Path, bound: Any) -> None:
    """R1 item 3: ``bound.lens_sha256`` must be the profile's lens."""
    p = _plan(llama_dir, gate=_gate(bound=bound), record=_record())
    assert _codes(p) == {fold.LENS_NOT_GATED}


def _profile_plan(llama_dir: Path, *, k: int, tokens: int, primitive: str) -> fold.FoldPlan:
    record = _record()
    record["control"]["k"] = k
    return fold.plan(
        gate=_gate(),
        record=record,
        record_lens_sha256=LENS,
        profile={
            "lens_sha256": LENS,
            "layers": [0, 1],
            "positions": "all",
            "primitive": primitive,
            "tokens": [{"token": str(i), "ids": [i + 1]} for i in range(tokens)],
        },
        identity_comparison={"check": "match"},
        facts=_facts(llama_dir),
        scope=fold.Scope(kind="write", layers=(0, 1), positions="all", primitive=primitive),
    )


@pytest.mark.parametrize(
    ("k", "tokens", "primitive", "refused"),
    [
        (1, 1, "projective_ablation", False),
        (2, 1, "projective_ablation", True),
        (1, 2, "projective_ablation", True),
        (2, 2, "coordinate_swap", False),
        (1, 1, "coordinate_swap", True),
        (3, 3, "coordinate_swap", True),
    ],
)
def test_the_control_is_size_matched_to_the_profile(
    llama_dir: Path, k: int, tokens: int, primitive: str, refused: bool
) -> None:
    """R1 item 4: ``k`` equals the profile's token count, and is 2 for a coordinate swap."""
    codes = _codes(_profile_plan(llama_dir, k=k, tokens=tokens, primitive=primitive))
    assert (fold.CONTROL_SIZE_MISMATCH in codes) is refused
    assert fold.CONTROL_MISSING not in codes


def test_the_client_reads_the_lens_publications_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """F7 (coordinator, 2026-12-19): the lens's Hub location is read from the publications
    answer, validated against miWorkbench's contract."""
    pub = {
        "repo": "org/lens",
        "revision": "abc",
        "path_in_repo": "",
        "files": ["llama_jacobian_lens.pt"],
        "shipped_lens_sha256": "a" * 64,
        "local_lens_sha256": "a" * 64,
        "published_at": "2026-12-18T00:00:00Z",
        "published_by": None,
    }
    calls = _serve(monkeypatch, [pub])
    assert miworkbench.read_lens_publications("llama", base_url="http://wb") == [pub]
    assert calls == ["/api/v1/jlens/artifacts/llama/publications"]
    _serve(monkeypatch, [{"repo": "org/lens"}])
    with pytest.raises(Refusal) as err:
        miworkbench.read_lens_publications("llama", base_url="http://wb")
    assert err.value.code == miworkbench.GATE_CONTRACT_INVALID
