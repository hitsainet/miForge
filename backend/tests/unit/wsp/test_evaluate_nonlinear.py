"""The scoring request for nonlinear kinds and the baselines a request may name (034 FTASKS 4.1;
FR-034.14; FTDD §6.5; FTID IC-10).

``build_request`` used to drop a baseline outside ``verdict.BASELINES`` silently (defect 0.5(c)):
it now refuses ``wsp_baseline_unknown`` before anything is sent, and so does the nonlinear request.
The nonlinear request carries every head but ``parent`` and the baselines as a patch against the
bundle's tensors, in ONE logical request, and the client checks it against the contract part its
kind names (the nonlinear pair is provisional until 034-2 re-vendors the contract).
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from clients import miworkbench
from core.errors import Refusal
from wsp import evaluate
from wsp.fixture_bundle import make_bundle, make_mlp_bundle
from wsp.models import KIND_SPECS


def _run() -> Any:
    return SimpleNamespace(
        run_id="wspr_test",
        request={"primary_sets": ["eval"], "change_limits": {"max_changed_entries": 9}},
    )


def _candidate() -> Any:
    return SimpleNamespace(candidate_id="wspc_test", patch_sha256="a" * 64)


def _patch(tag: str) -> dict[str, Any]:
    return {"manifest": {"tag": tag}, "edit_npz_b64": "AAAA"}


def _request(manifest: dict[str, Any], k: int = 2) -> dict[str, Any]:
    controls = [(f"control:{n}", _patch(f"c{n}")) for n in range(1, 2 * k + 2)]
    return evaluate.build_nonlinear_request(
        _run(), _candidate(), manifest, _patch("candidate"), _patch("control"), controls
    )


class Recorder:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            self.sent.append(json.loads(request.content))
            return httpx.Response(503, json={"detail": {"code": "scorer_busy", "message": "m"}})

        return httpx.MockTransport(handler)


def _send(request: dict[str, Any], recorder: Recorder) -> None:
    with (
        miworkbench.scorer_client(
            "http://miworkbench.test", recorder.transport(), deadline_s=5
        ) as client,
        contextlib.suppress(miworkbench.ScoreRefused),
    ):
        miworkbench.score(client, request)


def test_the_request_kinds_are_one_literal_in_both_modules() -> None:
    assert miworkbench.NONLINEAR_REQUEST_KIND == evaluate.NONLINEAR_REQUEST_KIND
    assert miworkbench.SCORING_PARTS[evaluate.NONLINEAR_REQUEST_KIND] == (
        "nonlinear_request",
        "nonlinear_response",
    )


def test_every_classifier_kind_outside_the_lens_kinds_has_a_request_builder() -> None:
    """IC-1: the request table names exactly the probe kinds ``material`` reaches (the classifier
    family's and, 034-B, the barrier family's)."""
    from wsp.models import JLENS_KINDS

    families = ("classifier", "barrier")
    want = {k for k, s in KIND_SPECS.items() if s.verdict_family in families} - set(JLENS_KINDS)
    assert set(evaluate.CLASSIFIER_REQUESTS) == want
    assert evaluate.CLASSIFIER_REQUESTS["mlp_probe"] is evaluate._patch_request
    assert evaluate.CLASSIFIER_REQUESTS["barrier_probe"] is evaluate._patch_request
    assert evaluate.CLASSIFIER_REQUESTS["linear_probe"] is evaluate._tensor_request


def test_the_nonlinear_request_carries_every_head_as_a_patch_and_each_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = make_mlp_bundle(tmp_path / "b").manifest
    request = _request(manifest, k=2)
    assert request["kind"] == "miworkbench.nonlinear-wsp-score-request/v1"
    assert request["bundle_kind"] == "mlp_probe"
    assert request["bundle_sha256"] == manifest["bundle_sha256"]
    assert request["heldout_ref"] == manifest["heldout_ref"]
    assert request["primary_sets"] == ["eval"]
    labels = [h["label"] for h in request["heads"]]
    assert labels[:3] == ["parent", "candidate", "control"]
    assert [x for x in labels if x.startswith("control:")] == [f"control:{n}" for n in range(1, 6)]
    baselines = [x.removeprefix("baseline:") for x in labels if x.startswith("baseline:")]
    assert baselines == manifest["baselines_available"]
    assert "mlp_refit" in baselines  # one per row entry, the MLP refit included
    for head in request["heads"]:
        carries = "patch" in head
        assert carries == (head["label"] not in ("parent",) and "baseline:" not in head["label"])
        assert "tensors" not in head
    # Sent as ONE call (the contract part is provisional: a stand-in validator admits it).
    monkeypatch.setattr(miworkbench, "_shape_errors", lambda part, doc: [])
    recorder = Recorder()
    _send(request, recorder)
    assert recorder.sent == [request]


def test_an_unknown_baseline_is_refused_with_zero_calls(tmp_path: Path) -> None:
    """NC M10: restore ``build_request``'s silent filter and the linear half goes green-wrong."""
    mlp = make_mlp_bundle(tmp_path / "m").manifest
    linear = make_bundle(tmp_path / "l").manifest
    mlp["baselines_available"] = [*mlp["baselines_available"], "barrier_refit"]
    linear["baselines_available"] = [*linear["baselines_available"], "mlp_refit"]
    recorder = Recorder()
    for build in (
        lambda: _request(mlp),
        lambda: evaluate.build_request(_run(), _candidate(), linear, {}, {}, []),
    ):
        with pytest.raises(Refusal) as refused:
            _send(build(), recorder)
        assert refused.value.code == "wsp_baseline_unknown"
    assert refused.value.details["baselines"] == ["mlp_refit"]
    assert recorder.sent == []


def test_a_linear_bundles_own_baselines_are_all_sent(tmp_path: Path) -> None:
    linear = make_bundle(tmp_path / "l").manifest
    request = evaluate.build_request(_run(), _candidate(), linear, {}, {}, [])
    sent = [h["label"] for h in request["heads"] if h["label"].startswith("baseline:")]
    assert sent == [f"baseline:{b}" for b in linear["baselines_available"]]


def test_a_nonlinear_request_is_never_sent_unchecked_while_the_contract_lacks_its_part(
    tmp_path: Path,
) -> None:
    """Until 034-2 the vendored contract has no nonlinear part: the client refuses
    ``scorer_contract_invalid`` and nothing goes out."""
    request = _request(make_mlp_bundle(tmp_path / "b").manifest)
    recorder = Recorder()
    with (
        miworkbench.scorer_client(
            "http://miworkbench.test", recorder.transport(), deadline_s=5
        ) as client,
        pytest.raises(miworkbench.ScoreRefused) as refused,
    ):
        miworkbench.score(client, request)
    assert refused.value.code == "scorer_contract_invalid"
    assert recorder.sent == []


def test_the_ic10_query_lists_only_bundles_outside_their_row() -> None:
    import importlib.util

    path = Path(__file__).resolve().parents[3] / "scripts" / "wsp_baselines_outside_row.py"
    spec = importlib.util.spec_from_file_location("ic10", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [
        (
            "a" * 64,
            "wsb_ok",
            "linear_probe",
            json.dumps(list(KIND_SPECS["linear_probe"].baselines)),
        ),
        ("b" * 64, "wsb_mlp", "mlp_probe", ["mlp_refit", "lda"]),
        ("c" * 64, "wsb_bad", "linear_probe", ["lda", "mlp_refit"]),
    ]
    assert module.outside_row(rows) == [
        {
            "bundle_sha256": "c" * 64,
            "bundle_id": "wsb_bad",
            "bundle_kind": "linear_probe",
            "outside": ["mlp_refit"],
        }
    ]
    assert "SELECT" in module.QUERY and "UPDATE" not in module.QUERY.upper()


# ------------------------------------------------------------- the split (D52a, D52b)


def _labels(call: dict[str, Any]) -> list[str]:
    return [str(h["label"]) for h in call["heads"]]


def _sent_once(request: dict[str, Any], calls: list[dict[str, Any]]) -> None:
    """Every head of ``request`` goes out exactly once, apart from ``parent`` (in every call)."""
    sent = [x for call in calls for x in _labels(call) if x != "parent"]
    assert sorted(sent) == sorted(x for x in _labels(request) if x != "parent")
    assert all(_labels(call)[0] == "parent" for call in calls)


@pytest.mark.parametrize("cap", [8, 9, 12, 16])
def test_the_first_call_holds_parent_candidate_control_and_every_baseline(
    tmp_path: Path, cap: int
) -> None:
    """D52b: at any cap the first call carries the nine fixed heads of an MLP request (at cap 8,
    one over the cap); ``baseline:mlp_refit`` never moves to a later call, which carries the
    parent and numbered controls only, at most ``cap`` heads."""
    manifest = make_mlp_bundle(tmp_path / "b").manifest
    request = _request(manifest, k=6)
    fixed = ["parent", "candidate", "control"] + [
        f"baseline:{b}" for b in manifest["baselines_available"]
    ]
    assert len(fixed) == 9 and "baseline:mlp_refit" in fixed
    calls = evaluate.split_request(request, cap)
    assert len(calls) > 1
    first = _labels(calls[0])
    assert first[: len(fixed)] == fixed
    assert len(first) == max(cap, len(fixed))
    for later in calls[1:]:
        labels = _labels(later)
        assert labels[0] == "parent" and len(labels) <= cap
        assert all(x.startswith("control:") for x in labels[1:]), labels
    _sent_once(request, calls)


def test_the_split_keeps_the_first_call_whole_when_controls_come_first() -> None:
    """D52b reads labels, not positions: a numbered control listed before a baseline still yields
    to it in the first call."""
    heads = [
        "parent",
        "candidate",
        "control",
        "control:1",
        "control:2",
        *(f"baseline:b{n}" for n in range(6)),
    ]
    request = {"kind": evaluate.NONLINEAR_REQUEST_KIND, "heads": [{"label": x} for x in heads]}
    calls = evaluate.split_request(request, 8)
    assert [_labels(c) for c in calls] == [
        ["parent", "candidate", "control", *(f"baseline:b{n}" for n in range(6))],
        ["parent", "control:1", "control:2"],
    ]


def test_a_mlp_request_splits_at_the_nonlinear_cap(tmp_path: Path) -> None:
    """D52a: 18 heads (K = 4) at 071's cap are two calls of at most 16."""
    request = _request(make_mlp_bundle(tmp_path / "b").manifest, k=4)
    assert len(request["heads"]) == 18
    calls = evaluate.split_request(request, evaluate.NONLINEAR_MAX_HEADS_PER_CALL)
    assert [len(c["heads"]) for c in calls] == [16, 3]
    _sent_once(request, calls)


@pytest.mark.parametrize("baselines", [13, 14])
def test_first_call_heads_over_the_nonlinear_cap_are_refused_never_split(baselines: int) -> None:
    """D52b: parent, candidate, control and 13 baselines are 16 heads, one call; 14 baselines
    would need a first call of 17, which 071 refuses, so nothing is sent: a named refusal."""
    heads = ["parent", "candidate", "control", *(f"baseline:b{n}" for n in range(baselines))]
    heads += [f"control:{n}" for n in range(1, 6)]
    request = {"kind": evaluate.NONLINEAR_REQUEST_KIND, "heads": [{"label": x} for x in heads]}
    if baselines == 13:
        calls = evaluate.split_request(request, evaluate.NONLINEAR_MAX_HEADS_PER_CALL)
        assert [len(c["heads"]) for c in calls] == [16, 6]
        evaluate.refuse_calls_over_cap(request, calls)
        return
    for cap in (8, evaluate.NONLINEAR_MAX_HEADS_PER_CALL):
        calls = evaluate.split_request(request, cap)
        assert len(calls[0]["heads"]) == 17  # the split never cuts the baselines
        with pytest.raises(Refusal) as refused:
            evaluate.refuse_calls_over_cap(request, calls)
        assert refused.value.code == "wsp_score_first_call_over_cap"
        assert refused.value.details["heads"] == 17
        assert refused.value.details["cap"] == 16
    # The linear kind's calls are not 071's: the same heads under the linear kind pass.
    linear = {**request, "kind": evaluate.REQUEST_KIND}
    evaluate.refuse_calls_over_cap(linear, evaluate.split_request(linear, 8))


def test_the_split_is_pure_for_miworkbenchs_cross_repo_test() -> None:
    """miWorkbench 071's ``test_wsp_nonlinear_split_cross_repo.py`` compiles ``split_request`` and
    ``merge_answers`` ALONE from this module's source, with only ``Any`` in scope: a call to a
    module-level helper would raise ``NameError`` there."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(evaluate))
    found = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ("split_request", "merge_answers")
    ]
    namespace: dict[str, Any] = {"Any": Any}
    exec(compile(ast.Module(body=found, type_ignores=[]), "evaluate.py", "exec"), namespace)
    request = {
        "kind": evaluate.NONLINEAR_REQUEST_KIND,
        "heads": [{"label": x} for x in ("parent", "candidate", "control", "baseline:a")]
        + [{"label": f"control:{n}"} for n in range(1, 20)],
    }
    assert namespace["split_request"](request, 16) == evaluate.split_request(request, 16)


def test_a_linear_request_keeps_its_split() -> None:
    """The linear kind's eight fixed heads fit the lowest cap (8): its calls are unchanged."""
    heads = ["parent", "candidate", "control", *(f"baseline:b{n}" for n in range(5))]
    heads += [f"control:{n}" for n in range(1, 10)]
    request = {"kind": evaluate.REQUEST_KIND, "heads": [{"label": x} for x in heads]}
    calls = evaluate.split_request(request, 8)
    assert [_labels(c) for c in calls] == [
        heads[:8],
        ["parent", *heads[8:15]],
        ["parent", *heads[15:]],
    ]
