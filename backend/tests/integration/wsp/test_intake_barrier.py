"""G-B2: no sub-barrier may be switched off (feature 034-B; FR-034.25; FTASKS 12.1; FTDD 6.8).

A sub-barrier is disabled when one of its gating weights (``barrier.<k>.layers.<i>.weight`` or
``barrier.<k>.layers.<i>.norm.weight``) is all zeros: its output no longer depends on the
activations. ``wsp.weight_ops.barrier.refuse_disabled`` refuses that ``wsp_barrier_disabled``,
naming every such ``k``, at each of the four sites that verify a patch: the intake
(``runs.verify_result_patch``), ``POST /wsp/patches/verify``, ``/stack`` and
``evaluate.material``. Each site's test also spies on the call and asserts ONE call with the
bundle's manifest and the FULL head (every tensor, the patch applied), so a call passing the base
tensors or the patch alone fails here.

The ``material`` test plants the candidate past the intake (the intake's call is removed in the
test, the run's candidate stored by the real driver) and asserts the refusal comes before any
scorer call and leaves ``mf_wsp_heldout_uses`` and the verdicts untouched (NC M14).
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from api.app import status_for
from core.errors import Refusal
from tests.integration.wsp.barrier_env import BarrierEnv
from tests.integration.wsp.barrier_env import barrier_api as barrier_api  # the fixture
from tests.integration.wsp.barrier_env import barrier_world as barrier_world  # the fixture
from tests.integration.wsp.test_dispatch import FakeWorker, World, _j, archive
from wsp import evaluate, runs
from wsp.weight_ops import barrier as barrier_ops
from wsp.weight_ops.patch import BuiltPatch, build_patch, manifest_text
from wsp.weight_ops.st_io import read_safetensors
from wsp.weight_ops.tensor import Tensor, from_array

BarrierApi = tuple[BarrierEnv, TestClient]
BarrierWorld = tuple[World, dict[str, Any]]
CODE = "wsp_barrier_disabled"
#: The first layer's weight of sub-barrier 2 (K = 3, widths (6, 4) by default).
GATE = "barrier.2.layers.0.weight"
#: One gating weight of each other form: a LayerNorm scale, and the output layer (width 1).
GATES = {
    GATE: 2,
    "barrier.1.layers.0.norm.weight": 1,
    "barrier.0.layers.1.norm.weight": 0,
    "barrier.0.layers.2.weight": 0,
}


def _values(base: dict[str, Tensor], name: str) -> np.ndarray:
    return base[name].values64().astype(np.float32)


def _zeros(base: dict[str, Tensor], name: str) -> Tensor:
    return from_array(np.zeros_like(_values(base, name)))


def _moved(base: dict[str, Tensor], name: str) -> Tensor:
    values = _values(base, name)
    values.reshape(-1)[0] += np.float32(0.5)
    return from_array(values)


def _built(
    base: dict[str, Tensor], sha: str, edits: dict[str, Tensor], parent: Any = None
) -> BuiltPatch:
    built = build_patch(
        base,
        edits,
        bundle_base_sha256=sha,
        parent=parent or {"kind": "bundle", "ref": sha, "patch_sha256": None},
        parent_patch_sha256=None if parent is None else parent["patch_sha256"],
        created_by={"provider": "miwsp_engine", "provider_version": "0.1.0", "run_id": "r"},
        created_at="2026-12-28T05:00:00Z",
    )
    assert built is not None
    return built


def _wire(built: BuiltPatch) -> dict[str, str]:
    return {
        "patch_json": manifest_text(built.manifest),
        "edit_npz_base64": base64.b64encode(built.arrays).decode(),
    }


@pytest.fixture()
def spy(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Every ``refuse_disabled`` call, ``(manifest, tensors)``; the real check still runs. Each
    site calls it through the module, so one patch here sees all four."""
    calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    real = barrier_ops.refuse_disabled

    def watch(manifest: Any, tensors: Any) -> None:
        calls.append((dict(manifest), dict(tensors)))
        real(manifest, tensors)

    monkeypatch.setattr(barrier_ops, "refuse_disabled", watch)
    yield calls


def _one_full_head(
    calls: list[tuple[dict[str, Any], dict[str, Any]]],
    manifest: dict[str, Any],
    base: dict[str, Tensor],
    zeroed: list[str],
) -> None:
    assert len(calls) == 1, [sorted(c[1]) for c in calls]
    seen, tensors = calls[0]
    assert seen["bundle_sha256"] == manifest["bundle_sha256"]
    assert barrier_ops.barrier_count(seen) == 3
    assert set(tensors) == set(base)  # the full head, not the patch's tensors
    for name in zeroed:
        assert not np.any(tensors[name].values64()), name  # the patch applied
    untouched = sorted(set(base) - set(zeroed))
    assert all(tensors[n].sha256 == base[n].sha256 for n in untouched)


def _refused(r: Any, barriers: list[int]) -> None:
    assert r.status_code == status_for(CODE), r.text
    error = r.json()["error"]
    assert error["code"] == CODE, error
    assert error["details"]["barriers"] == barriers, error


# ------------------------------------------------------------------ the two patch routes


def test_edits_that_keep_every_barrier_live_pass_both_routes(
    barrier_api: BarrierApi, spy: list[Any]
) -> None:
    """A moved gate, a zeroed bias (a bias gates nothing) and a gate zeroed in all but one
    entry each leave every sub-barrier depending on the activations."""
    env, client = barrier_api
    base, sha = env.bundle.tensors, env.manifest["bundle_sha256"]
    almost = np.zeros_like(_values(base, GATE))
    almost.reshape(-1)[-1] = np.float32(0.25)
    for edits in (
        {GATE: _moved(base, GATE)},
        {"barrier.2.layers.0.bias": _zeros(base, "barrier.2.layers.0.bias")},
        {GATE: from_array(almost)},
    ):
        wire = _wire(_built(base, sha, edits))
        r = client.post("/api/v1/wsp/patches/verify", json={"bundle_sha256": sha, "patch": wire})
        assert r.status_code == 200, r.text
        r = client.post("/api/v1/wsp/patches/stack", json={"bundle_sha256": sha, "patches": [wire]})
        assert r.status_code == 200, r.text
    assert len(spy) == 6


@pytest.mark.parametrize("name", sorted(GATES))
def test_a_zeroed_gate_is_refused_at_patches_verify(
    barrier_api: BarrierApi, spy: list[Any], name: str
) -> None:
    env, client = barrier_api
    base, sha = env.bundle.tensors, env.manifest["bundle_sha256"]
    wire = _wire(_built(base, sha, {name: _zeros(base, name)}))
    _refused(
        client.post("/api/v1/wsp/patches/verify", json={"bundle_sha256": sha, "patch": wire}),
        [GATES[name]],
    )
    _one_full_head(spy, env.manifest, base, [name])


@pytest.mark.parametrize("name", sorted(GATES))
def test_a_zeroed_gate_is_refused_at_patches_stack(
    barrier_api: BarrierApi, spy: list[Any], name: str
) -> None:
    env, client = barrier_api
    base, sha = env.bundle.tensors, env.manifest["bundle_sha256"]
    wire = _wire(_built(base, sha, {name: _zeros(base, name)}))
    _refused(
        client.post("/api/v1/wsp/patches/stack", json={"bundle_sha256": sha, "patches": [wire]}),
        [GATES[name]],
    )
    _one_full_head(spy, env.manifest, base, [name])


def test_every_disabled_barrier_is_named_once_in_order(barrier_api: BarrierApi) -> None:
    env, client = barrier_api
    base, sha = env.bundle.tensors, env.manifest["bundle_sha256"]
    names = [GATE, "barrier.2.layers.1.weight", "barrier.0.layers.0.norm.weight"]
    wire = _wire(_built(base, sha, {n: _zeros(base, n) for n in names}))
    _refused(
        client.post("/api/v1/wsp/patches/verify", json={"bundle_sha256": sha, "patch": wire}),
        [0, 2],
    )


def test_the_stack_checks_the_head_the_chain_makes_not_each_link(
    barrier_api: BarrierApi, spy: list[Any]
) -> None:
    """Two chained patches each zero half of the gate: neither alone disables barrier 2, so each
    verifies; the stacked head has it all zeros and is refused. The stack's check must read the
    composed head (not the bundle's, nor one link's)."""
    env, client = barrier_api
    base, sha = env.bundle.tensors, env.manifest["bundle_sha256"]
    half = _values(base, GATE)
    n = half.size // 2
    half.reshape(-1)[:n] = 0
    one = {**base, GATE: from_array(half)}
    first = _built(base, sha, {GATE: one[GATE]})
    parent = {"kind": "candidate", "ref": "c-1", "patch_sha256": first.manifest["patch_sha256"]}
    second = _built(one, sha, {GATE: _zeros(base, GATE)}, parent)
    body = {"bundle_sha256": sha, "patch": _wire(first)}
    r = client.post("/api/v1/wsp/patches/verify", json=body)
    assert r.status_code == 200, r.text
    spy.clear()
    _refused(
        client.post(
            "/api/v1/wsp/patches/stack",
            json={"bundle_sha256": sha, "patches": [_wire(first), _wire(second)]},
        ),
        [2],
    )
    _one_full_head(spy, env.manifest, base, [GATE])


# ------------------------------------------------------------------------- the intake


def _run_of(env: BarrierEnv) -> Any:
    sha = env.manifest["bundle_sha256"]
    return SimpleNamespace(
        bundle_sha256=sha,
        request={"kind": "repair", "change_limits": {}, "parent": {"kind": "bundle", "ref": sha}},
    )


def _intake(env: BarrierEnv, built: BuiltPatch) -> None:
    members = {
        "patch/patch.json": manifest_text(built.manifest).encode(),
        "patch/edit.npz": built.arrays,
    }
    with env.factory() as session:
        runs.verify_result_patch(session, _run_of(env), members, env.settings)


def test_a_zeroed_gate_is_refused_at_the_intake(barrier_api: BarrierApi, spy: list[Any]) -> None:
    env, _client = barrier_api
    base, sha = env.bundle.tensors, env.manifest["bundle_sha256"]
    _intake(env, _built(base, sha, {GATE: _moved(base, GATE)}))  # a live edit passes
    spy.clear()
    with pytest.raises(Refusal) as caught:
        _intake(env, _built(base, sha, {GATE: _zeros(base, GATE)}))
    assert caught.value.code == CODE
    assert caught.value.details["barriers"] == [2]
    _one_full_head(spy, env.manifest, base, [GATE])


def _result(world: World, manifest: dict[str, Any], tmp_path: Path, name: str) -> str:
    """One session through the real freeze, driver and intake, its editor writing a patch that
    zeroes ``name``; the run id."""
    base = read_safetensors(tmp_path / "bundle" / "heads.safetensors")
    built = _built(base, manifest["bundle_sha256"], {name: _zeros(base, name)})
    run_id = world.queue()
    worker = FakeWorker()
    assert world.drive(worker) == [f"pushed:{run_id}"]
    worker.state = "finished"
    worker.data = archive(
        worker.boot,
        run_id,
        **{
            "patch/patch.json": manifest_text(dict(built.manifest)).encode(),
            "patch/edit.npz": built.arrays,
            "result.json": json.dumps({"stop_reason": "submitted"}).encode(),
        },
    )
    world.drive(worker)
    return run_id


def _candidates(world: World) -> list[str]:
    with world.engine.connect() as conn:
        rows = conn.execute(sa.text("SELECT candidate_id FROM mf_wsp_candidates"))
        return [str(r[0]) for r in rows]


def test_the_driver_fails_a_run_whose_result_disables_a_barrier(
    barrier_world: BarrierWorld, tmp_path: Path, spy: list[Any]
) -> None:
    world, manifest = barrier_world
    run_id = _result(world, manifest, tmp_path, GATE)
    run = world.run(run_id)
    assert (run["status"], run["outcome"]) == ("failed", "failed")
    failure = _j(run["failure"])
    assert failure["code"] == "wsp_result_invalid"
    assert "disables sub-barrier(s) 2" in failure["message"]
    assert _candidates(world) == []
    base = read_safetensors(tmp_path / "bundle" / "heads.safetensors")
    _one_full_head(spy, manifest, base, [GATE])


# ---------------------------------------------------------------- planted past the intake


def test_material_refuses_a_disabled_candidate_before_any_scorer_call(
    barrier_world: BarrierWorld,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spy: list[Any],
) -> None:
    """NC M14. The intake's call is removed here (its module's ``barrier_ops`` answers nothing),
    so the run stores a candidate that disables barrier 2; ``evaluate`` must refuse it in
    ``material``, with nothing sent to the scorer, no held-out use counted, no verdict stored."""
    world, manifest = barrier_world
    monkeypatch.setattr(runs, "barrier_ops", SimpleNamespace(refuse_disabled=lambda *_a: None))
    run_id = _result(world, manifest, tmp_path, GATE)
    run = world.run(run_id)
    assert run["outcome"] == "candidate", (run["status"], run["failure"])
    (candidate_id,) = _candidates(world)
    assert spy == []  # the intake did not check: the plant holds

    sent: list[httpx.Request] = []

    def scorer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(500)

    def counts() -> tuple[int, int]:
        with world.engine.connect() as conn:
            uses = conn.execute(
                sa.text("SELECT COALESCE(SUM(heldout_uses), 0) FROM mf_wsp_heldout_uses")
            ).scalar_one()
            verdicts = conn.execute(sa.text("SELECT COUNT(*) FROM mf_wsp_verdicts")).scalar_one()
        return int(uses), int(verdicts)

    before = counts()
    settings = world.settings.model_copy(update={"miworkbench_api_url": "http://miworkbench.test"})
    with world.factory() as session, pytest.raises(Refusal) as caught:
        evaluate.evaluate(
            session,
            candidate_id,
            run["request_sha256"],
            settings=settings,
            transport=httpx.MockTransport(scorer),
        )
    assert caught.value.code == CODE
    assert caught.value.details["barriers"] == [2]
    assert sent == []
    assert counts() == before == (0, 0)
    base = read_safetensors(tmp_path / "bundle" / "heads.safetensors")
    _one_full_head(spy, manifest, base, [GATE])
