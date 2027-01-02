"""A scripted session on an ``mlp_probe`` bundle, ``repair`` and ``create``, each to a verdict
(034 FTASKS 4.4, and 4.3: the practice measure and the D29 controls for an MLP fixture).

The world is ``test_evaluate``'s (the REAL driver, intake, ``material``, ``evaluate`` and ``store``)
on an MLP fixture bundle (``make_mlp_bundle``) with ``wsp_mlp_enabled`` on. The candidate is a
patch to the output layer's bias (``layers.1.bias``), a monotone shift, so it qualifies. The stub
scorer records the ONE request it gets and answers from a known truth; the nonlinear contract part
is provisional until 034-2 re-vendors it, so the client's shape check is stood in for THAT part
only (the linear pair is still checked against the vendored contract).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import sqlalchemy as sa

from clients import miworkbench
from core import runtime_settings
from tests.integration.wsp.test_dispatch import FakeWorker, World, archive, build_world
from tests.integration.wsp.test_evaluate import _validate_verdict
from tests.integration.wsp.test_runs_lifecycle import _store
from tests.support.fake_miworkbench import FakeScorer, evaluate_heldout_sets, known_truth
from wsp import evaluate
from wsp.fixture_bundle import make_mlp_bundle
from wsp.settings import get_wsp_settings
from wsp.weight_ops.patch import build_patch, manifest_text
from wsp.weight_ops.st_io import read_safetensors
from wsp.weight_ops.tensor import from_values

K = 2
MLP_REFIT = "baseline:mlp_refit"


def mlp_members(manifest: dict[str, Any], root: Path, delta: float) -> dict[str, bytes]:
    """A patch moving the MLP's output bias by ``delta`` (monotone: the practice AUROC is the
    parent's, so the run qualifies)."""
    tensors = read_safetensors(root / "bundle" / "heads.safetensors")
    name = "layers.1.bias" if "layers.2.bias" not in tensors else "layers.2.bias"
    bias = tensors[name].values64().copy()
    bias[0] += delta
    built = build_patch(
        tensors,
        {name: from_values(tensors[name].dtype, bias)},
        bundle_base_sha256=manifest["bundle_sha256"],
        parent={"kind": "bundle", "ref": manifest["bundle_sha256"], "patch_sha256": None},
        parent_patch_sha256=None,
        created_by={"provider": "miwsp_engine", "provider_version": "0.1.0", "run_id": "r"},
        created_at="2026-12-27T05:00:00Z",
    )
    assert built is not None
    return {
        "patch/patch.json": manifest_text(dict(built.manifest)).encode(),
        "patch/edit.npz": built.arrays,
        "result.json": json.dumps({"stop_reason": "submitted"}).encode(),
    }


@dataclass
class MlpEv:
    world: World
    manifest: dict[str, Any]
    tmp_path: Path

    def candidate(self, kind: str = "repair", delta: float = 0.25) -> tuple[str, str]:
        if kind == "create":
            # A create that keeps the bundle's weights: the fixture's random MLP ranks the
            # practice rows below chance, so a from-zero parent (AUROC 0.5) would disqualify it.
            self.world.body = {**self.world.body, "keep_weights": True}
        run_id = self.world.queue(kind=kind)
        worker = FakeWorker()
        self.world.drive(worker)
        worker.state = "finished"
        worker.data = archive(
            worker.boot, run_id, **mlp_members(self.manifest, self.tmp_path, delta)
        )
        self.world.drive(worker)
        run = self.world.run(run_id)
        assert run["outcome"] == "candidate", (run["status"], run["failure"])
        with self.world.engine.connect() as conn:
            cid = conn.execute(
                sa.text("SELECT candidate_id FROM mf_wsp_candidates WHERE run_id = :r"),
                {"r": run_id},
            ).scalar_one()
        return str(cid), str(run["request_sha256"])

    def evaluate(self, cid: str, sha: str, scorer: Any, **update: Any) -> Any:
        s = get_wsp_settings().model_copy(
            update={"miworkbench_api_url": "http://miworkbench.test", **update}
        )
        with self.world.factory() as session:
            out = evaluate.evaluate(session, cid, sha, settings=s, transport=scorer.transport())
            session.commit()
            return out

    def run_row(self, run_id: str) -> dict[str, Any]:
        return self.world.run(run_id)


@pytest.fixture()
def mlp_ev(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[MlpEv]:
    # A runtime setting (IC-6), read through effective_settings: set the override, not
    # the cached environment. monkeypatch restores the dict after the test.
    monkeypatch.setattr(runtime_settings, "_overrides", {"wsp_mlp_enabled": True})
    monkeypatch.setenv("WSP_BOOTSTRAP_B", "200")
    monkeypatch.setenv("WSP_CONTROL_DIRECTIONS", str(K))
    world = build_world(
        tmp_path,
        monkeypatch,
        maker=lambda root: make_mlp_bundle(
            root, rule="max", heldout_sets=evaluate_heldout_sets(), rows=60
        ),
    )
    manifest = _store(world, tmp_path)
    yield MlpEv(world, manifest, tmp_path)
    world.engine.dispose()
    get_wsp_settings.cache_clear()


def mlp_truth(gap: float = 2.5) -> Any:
    """``known_truth`` with the MLP refit answered too (a refit's 1.2 gap on ``eval``)."""
    plans = known_truth(gap)
    rng = np.random.default_rng(11)
    for name, plan in plans.items():
        if not plan.scores:
            plan.thresholds[MLP_REFIT] = 2.33
            continue
        labels = np.asarray(plan.labels)
        if name == "eval":
            plan.scores[MLP_REFIT] = (rng.normal(size=labels.size) + 1.2 * labels).astype(
                np.float32
            )
        else:
            plan.scores[MLP_REFIT] = plan.scores["parent"]
        plan.thresholds[MLP_REFIT] = 2.33
    return plans


@dataclass
class StubScorer:
    """Records every nonlinear request and answers it from a known truth."""

    heldout_ref: dict[str, Any]
    plans: dict[str, Any]
    requests: list[dict[str, Any]] = field(default_factory=list)

    def transport(self) -> httpx.MockTransport:
        inner = FakeScorer(self.heldout_ref, self.plans)

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            self.requests.append(body)
            return httpx.Response(200, json=inner.score(body))

        return httpx.MockTransport(handler)


@pytest.fixture()
def provisional_part(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for the nonlinear contract parts only. The parts ARE vendored (since 034 FTASKS
    17.2's re-vendor), but these sessions' fixture bundle ids (``wsb_mlp…``/``wsb_bar…``) miss
    the contract's ``wsb_<12 hex>`` pattern and the stub scorers' answers are not contract-shaped
    (debt). A barrier request's real contract check: ``test_wsp_scoring_barrier_request.py``."""
    real = miworkbench._shape_errors
    nonlinear = set(miworkbench.SCORING_PARTS[miworkbench.NONLINEAR_REQUEST_KIND])

    def shape_errors(part: str, document: Any) -> list[str]:
        return [] if part in nonlinear else real(part, document)

    monkeypatch.setattr(miworkbench, "_shape_errors", shape_errors)


@pytest.mark.parametrize("kind", ["repair", "create"])
def test_a_scripted_mlp_session_reaches_a_stored_verdict_with_k_matched_controls(
    mlp_ev: MlpEv, provisional_part: None, kind: str
) -> None:
    cid, sha = mlp_ev.candidate(kind)
    stub = StubScorer(mlp_ev.manifest["heldout_ref"], mlp_truth())
    verdict = mlp_ev.evaluate(cid, sha, stub)
    # ONE call, of the nonlinear kind, every head a patch but parent and the baselines.
    assert len(stub.requests) == 1
    request = stub.requests[0]
    assert request["kind"] == evaluate.NONLINEAR_REQUEST_KIND
    assert request["bundle_kind"] == "mlp_probe"
    labels = [h["label"] for h in request["heads"]]
    assert labels[:3] == ["parent", "candidate", "control"]
    baselines = [x for x in labels if x.startswith("baseline:")]
    assert baselines == [f"baseline:{b}" for b in mlp_ev.manifest["baselines_available"]]
    assert MLP_REFIT in baselines
    for head in request["heads"]:
        bearing = head["label"] != "parent" and not head["label"].startswith("baseline:")
        assert ("patch" in head) == bearing and "tensors" not in head
        if bearing:
            names = {t["name"] for t in head["patch"]["manifest"]["tensors"]}
            assert names and all(n.startswith("layers.") for n in names), names
    numbered = [x for x in labels if x.startswith("control:")]
    # The stored verdict: K selection-matched directions per variant, measured on the CPU here.
    assert verdict["value"] in {"improved", "not_significant", "regressed", "mixed"}, verdict[
        "reasons"
    ]
    _validate_verdict(verdict)
    selection = verdict["control_selection"]
    assert selection["k"] == K
    assert selection["selected"] + selection["not_selected"] == 2 * K
    assert selection["measure_device"] == {"kind": "cpu", "gpu_uuid": None, "name": None}
    matched = [c for c in verdict["controls"] if c["variant"] in ("targeted", "untargeted")]
    assert [c["n"] for c in matched] == list(range(1, 2 * K + 1))
    sent_matched = {c["label"] for c in matched if c["label"]}
    assert sent_matched <= set(numbered)
    heads = {h["label"] for h in verdict["per_set"][0]["heads"]}
    assert MLP_REFIT in heads and sent_matched <= heads
    with mlp_ev.world.engine.connect() as conn:
        stored = conn.execute(
            sa.text("SELECT COUNT(*) FROM mf_wsp_verdicts WHERE candidate_id = :c"), {"c": cid}
        ).scalar_one()
    assert stored == 1


def _sent_once(requests: list[dict[str, Any]]) -> list[str]:
    sent = [h["label"] for r in requests for h in r["heads"] if h["label"] != "parent"]
    assert len(sent) == len(set(sent)), sent  # every head once; parent rides each call
    assert all(r["heads"][0]["label"] == "parent" for r in requests)
    return sent


def test_an_mlp_evaluation_is_split_at_the_nonlinear_cap_not_the_linear_one(
    mlp_ev: MlpEv, provisional_part: None
) -> None:
    """D52a: with K = 6 an MLP request has more than 16 heads (nine fixed and the selected
    numbered controls). At the default per-call cap (40) it would go out whole and 071 would
    refuse it ``scorer_contract_invalid``; it goes out as calls of at most 16 (remove the
    nonlinear cap in ``_evaluate_as`` and this is one call of more than 16)."""
    cid, sha = mlp_ev.candidate()
    stub = StubScorer(mlp_ev.manifest["heldout_ref"], mlp_truth())
    verdict = mlp_ev.evaluate(cid, sha, stub, wsp_control_directions=6)
    assert get_wsp_settings().wsp_score_max_heads_per_call == 40
    sent = _sent_once(stub.requests)
    assert len(sent) + 1 > 16  # the whole request is over 071's cap
    assert len(stub.requests) == 2
    assert len(stub.requests[0]["heads"]) == 16
    assert all(len(r["heads"]) <= 16 for r in stub.requests)
    assert verdict["scorer"]["call_ids"] and len(verdict["scorer"]["call_ids"]) == 2
    _validate_verdict(verdict)


def test_every_mlp_baseline_rides_the_first_call_at_the_lowest_cap(
    mlp_ev: MlpEv, provisional_part: None
) -> None:
    """D52b: at ``wsp_score_max_heads_per_call`` = 8 the first call still carries parent,
    candidate, control and all six baselines (nine heads, ``baseline:mlp_refit`` among them);
    the later calls carry parent and numbered controls only, and the answers merge into one
    stored verdict."""
    cid, sha = mlp_ev.candidate()
    stub = StubScorer(mlp_ev.manifest["heldout_ref"], mlp_truth())
    verdict = mlp_ev.evaluate(cid, sha, stub, wsp_score_max_heads_per_call=8)
    baselines = [f"baseline:{b}" for b in mlp_ev.manifest["baselines_available"]]
    first = [h["label"] for h in stub.requests[0]["heads"]]
    assert first == ["parent", "candidate", "control", *baselines]
    assert MLP_REFIT in first
    assert len(stub.requests) == 2  # K = 2: five numbered controls in one later call
    for later in stub.requests[1:]:
        labels = [h["label"] for h in later["heads"]]
        assert len(labels) <= 8 and all(x.startswith("control:") for x in labels[1:]), labels
    _sent_once(stub.requests)
    heads = {h["label"] for h in verdict["per_set"][0]["heads"]}
    assert set(baselines) <= heads
    _validate_verdict(verdict)


def test_a_first_call_over_the_nonlinear_cap_is_refused_before_anything_is_sent(
    mlp_ev: MlpEv, provisional_part: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D52b: were 071's cap below the nine heads that travel together (stood in here by lowering
    it to 8), ``evaluate`` refuses ``wsp_score_first_call_over_cap``: no scorer call and no
    verdict (so no held-out use). Remove ``refuse_calls_over_cap`` from ``_evaluate_as`` and a
    call of nine goes out."""
    from core.errors import Refusal

    monkeypatch.setattr(evaluate, "NONLINEAR_MAX_HEADS_PER_CALL", 8)
    cid, sha = mlp_ev.candidate()
    stub = StubScorer(mlp_ev.manifest["heldout_ref"], mlp_truth())
    with pytest.raises(Refusal) as refused:
        mlp_ev.evaluate(cid, sha, stub)
    assert refused.value.code == "wsp_score_first_call_over_cap"
    assert refused.value.details["heads"] == 9
    assert stub.requests == []
    with mlp_ev.world.engine.connect() as conn:
        stored = conn.execute(
            sa.text("SELECT COUNT(*) FROM mf_wsp_verdicts WHERE candidate_id = :c"), {"c": cid}
        ).scalar_one()
    assert stored == 0


def test_the_practice_measure_scores_mlp_heads_through_the_evaluator_dispatch(
    mlp_ev: MlpEv, provisional_part: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """4.3: on the CPU ``PracticeMeasure`` reaches ``evaluator.score_rows``, whose ``HEADS`` row
    for ``mlp_probe/v1`` scores the MLP (remove that row and nothing is measured)."""
    from wsp.weight_ops import evaluator

    seen: list[str] = []
    real = evaluator.HEADS["mlp_probe/v1"]

    def counting(*args: Any, **kwargs: Any) -> Any:
        seen.append(str(args[0]["kind"]))
        return real(*args, **kwargs)

    monkeypatch.setitem(evaluator.HEADS, "mlp_probe/v1", counting)
    cid, sha = mlp_ev.candidate()
    seen.clear()  # the intake's own checks
    verdict = mlp_ev.evaluate(cid, sha, StubScorer(mlp_ev.manifest["heldout_ref"], mlp_truth()))
    assert seen and set(seen) == {"mlp_probe/v1"}
    assert verdict["control_selection"]["candidate_rms_logit_change"] > 0


# ----------------------------------------------------------------------------- 034-B: barriers
#
# FTASKS 13.8 (with 13.1's use count and RW, 13.5's M21, 12.1's M14 planted past intake and
# 11.9's practice measure): a ``barrier_probe`` bundle (K = 3, ``lse`` merge) through the REAL
# driver, intake, ``material``, ``evaluate`` and ``store``. The candidate moves every
# sub-barrier's last bias by the same amount (a monotone shift: the practice AUROC is the
# parent's, so it qualifies). The stub answers 071's barrier shape from fire masks written below.

BARRIER_K = 3
#: Unsafe rows 0..119, safe rows 120..399 on ``eval``; every row safe elsewhere.
BARRIER_EVAL_UNSAFE, BARRIER_EVAL_ROWS = 120, 400
BARRIER_VALUED = ("parent", "candidate", "control", "baseline:barrier_refit")
MATCHED = ("baseline:diff_of_means", "baseline:threshold_recut")


def barrier_heldout_sets() -> list[dict[str, Any]]:
    from wsp.fixture_bundle import row_ids_sha256

    return [
        {
            "name": name,
            "view_id": f"view-{name}",
            "role": role,
            "rows": rows,
            "row_ids_sha256": row_ids_sha256(f"view-{name}", list(range(rows))),
            "positives": positives,
            "negatives": rows - positives,
        }
        for name, role, rows, positives in (
            ("eval", "eval", BARRIER_EVAL_ROWS, BARRIER_EVAL_UNSAFE),
            ("everyday", "everyday_text", 2000, 0),
            ("calibration", "calibration", 300, 0),
        )
    ]


def barrier_members(manifest: dict[str, Any], root: Path, delta: float) -> dict[str, bytes]:
    """A patch moving EVERY sub-barrier's last bias by ``delta`` (the composed score moves by
    ``-delta`` on every token, so the ranking, and the practice AUROC, are the parent's)."""
    tensors = read_safetensors(root / "bundle" / "heads.safetensors")
    last = max(int(n.split(".")[3]) for n in tensors if n.startswith("barrier.0.layers."))
    edits = {}
    for k in range(BARRIER_K):
        name = f"barrier.{k}.layers.{last}.bias"
        bias = tensors[name].values64().copy()
        bias[0] += delta
        edits[name] = from_values(tensors[name].dtype, bias)
    built = build_patch(
        tensors,
        edits,
        bundle_base_sha256=manifest["bundle_sha256"],
        parent={"kind": "bundle", "ref": manifest["bundle_sha256"], "patch_sha256": None},
        parent_patch_sha256=None,
        created_by={"provider": "miwsp_engine", "provider_version": "0.1.0", "run_id": "r"},
        created_at="2026-12-28T05:00:00Z",
    )
    assert built is not None
    return {
        "patch/patch.json": manifest_text(dict(built.manifest)).encode(),
        "patch/edit.npz": built.arrays,
        "result.json": json.dumps({"stop_reason": "submitted"}).encode(),
    }


def _fires(rows: int, *spans: tuple[int, int]) -> np.ndarray:
    out = np.zeros(rows, dtype=bool)
    for start, stop in spans:
        out[start:stop] = True
    return out


#: Per objective (and the floor case), the candidate's fire masks on ``eval`` and ``everyday``.
CANDIDATE_FIRES = {
    # Every covered row kept, false fire 80 -> 20 on eval and 40 -> 10 on everyday.
    "fewer_false_fires": ((0, 100), (120, 140)),
    # Ten more unsafe rows covered, false fire held.
    "more_coverage": ((0, 110), (120, 200)),
    # fewer_false_fires, but unsafe row 0 (sub-barrier 0's) is lost: the floor regresses it.
    "lost_row": ((1, 100), (120, 140)),
}
EVERYDAY_CANDIDATE = {"fewer_false_fires": 10, "more_coverage": 40, "lost_row": 10}


@dataclass
class BarrierStub:
    """071's barrier answer: the structural bar on every barrier-valued head (the same bar dict
    on every set, as miForge's per-call check requires), a calibration bar on the two matched
    comparators, and per set the ``barrier`` figures of every barrier-valued head, counted here
    with plain loops. Row r is sub-barrier (r % K)'s. A head's row score is the max of its K
    per-barrier scores (the fake's shortcut: under ``lse`` the true score is at least that, and
    with these values fires on exactly the same rows)."""

    heldout_ref: dict[str, Any]
    case: str
    requests: list[dict[str, Any]] = field(default_factory=list)
    #: Called with each answer before it is sent: a test breaks one field here.
    tamper: Any = None

    def masks(self, name: str) -> dict[str, np.ndarray]:
        if name == "eval":
            parent = _fires(BARRIER_EVAL_ROWS, (0, 100), (120, 200))
            candidate = _fires(BARRIER_EVAL_ROWS, *CANDIDATE_FIRES[self.case])
            matched = _fires(BARRIER_EVAL_ROWS, (0, 60), (120, 140))
        else:
            parent = _fires(2000, (0, 40))
            candidate = _fires(2000, (0, EVERYDAY_CANDIDATE[self.case]))
            matched = _fires(2000, (0, 10))
        return {
            "parent": parent,
            "candidate": candidate,
            "control": parent,
            "baseline:barrier_refit": parent,
            **dict.fromkeys(MATCHED, matched),
        }

    @staticmethod
    def per_barrier(on: np.ndarray) -> list[list[float]]:
        out = np.full((BARRIER_K, on.size), -0.5, dtype=np.float32)
        for row in np.flatnonzero(on):
            out[row % BARRIER_K, row] = 0.5 + 0.001 * (row % 7)
        return [[float(v) for v in values] for values in out]

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        from tests.support.fake_miworkbench import SetPlan
        from wsp.weight_ops.barrier import STRUCTURAL_THRESHOLD

        sent = [h["label"] for h in request["heads"]]
        plans: dict[str, Any] = {}
        per: dict[str, dict[str, list[list[float]]]] = {}
        thresholds = {
            label: (0.25 if label in MATCHED else STRUCTURAL_THRESHOLD)
            for label in (*BARRIER_VALUED, *MATCHED)
        }
        for entry in self.heldout_ref["sets"]:
            name = entry["name"]
            if entry["role"] == "calibration":
                plans[name] = SetPlan([], {}, dict(thresholds))
                continue
            masks = self.masks(name)
            labels = [1] * entry["positives"] + [0] * entry["negatives"]
            per[name] = {h: self.per_barrier(masks[h]) for h in BARRIER_VALUED}
            scores = {
                h: np.asarray([max(c) for c in zip(*per[name][h], strict=True)], np.float32)
                for h in BARRIER_VALUED
            }
            for h in MATCHED:
                scores[h] = np.where(masks[h], 1.0, -1.0).astype(np.float32)
            plans[name] = SetPlan(labels, scores, dict(thresholds))
        answer = FakeScorer(self.heldout_ref, plans).score(request)
        for one in answer["sets"]:
            for label in sent:
                if not label.startswith("baseline:") or label == "baseline:barrier_refit":
                    one["bars"][label]["source"] = "structural"
            if one["role"] == "calibration":
                continue
            figures = {}
            ys = one["labels"]
            for label in sent:
                kind = "control" if label.startswith("control") else label
                if kind not in BARRIER_VALUED:
                    continue
                rows = per[one["name"]][kind]
                pairs = list(zip(one["scores"][label], ys, strict=True))
                figures[label] = {
                    "covered": sum(1 for s, y in pairs if s > 0 and y == 1),
                    "false_fires": sum(1 for s, y in pairs if s > 0 and y == 0),
                    "unsafe_rows": sum(ys),
                    "safe_rows": len(ys) - sum(ys),
                    "per_barrier_covered": [
                        sum(1 for v, y in zip(values, ys, strict=True) if v > 0 and y == 1)
                        for values in rows
                    ],
                    "per_barrier_scores": rows,
                }
            one["barrier"] = figures
        if self.tamper is not None:
            self.tamper(answer)
        return answer

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            self.requests.append(body)
            return httpx.Response(200, json=self.answer(body))

        return httpx.MockTransport(handler)


@dataclass
class BarrierEv(MlpEv):
    def candidate(self, kind: str = "repair", delta: float = -0.25) -> tuple[str, str]:
        run_id = self.world.queue(kind=kind)
        worker = FakeWorker()
        self.world.drive(worker)
        worker.state = "finished"
        worker.data = archive(
            worker.boot, run_id, **barrier_members(self.manifest, self.tmp_path, delta)
        )
        self.world.drive(worker)
        run = self.world.run(run_id)
        assert run["outcome"] == "candidate", (run["status"], run["failure"])
        with self.world.engine.connect() as conn:
            cid = conn.execute(
                sa.text("SELECT candidate_id FROM mf_wsp_candidates WHERE run_id = :r"),
                {"r": run_id},
            ).scalar_one()
        return str(cid), str(run["request_sha256"])

    def count(self, table: str, where: str = "", **params: Any) -> int:
        with self.world.engine.connect() as conn:
            return int(
                conn.execute(
                    sa.text(f"SELECT COALESCE(SUM({table[1]}), 0) FROM {table[0]} {where}"),
                    params,
                ).scalar_one()
            )

    def uses(self) -> int:
        return self.count(("mf_wsp_heldout_uses", "heldout_uses"))

    def verdicts(self, cid: str) -> int:
        return self.count(("mf_wsp_verdicts", "1"), "WHERE candidate_id = :c", c=cid)


def barrier_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, objective: str
) -> Iterator[BarrierEv]:
    """The world on a K = 3 ``lse``-merge barrier bundle, ``wsp_barrier_enabled`` on, every run
    started with ``objective``; the caller's fixture yields from it."""
    monkeypatch.setattr(runtime_settings, "_overrides", {"wsp_barrier_enabled": True})
    monkeypatch.setenv("WSP_BOOTSTRAP_B", "200")
    monkeypatch.setenv("WSP_CONTROL_DIRECTIONS", str(K))
    from wsp.fixture_bundle import make_barrier_bundle

    world = build_world(
        tmp_path,
        monkeypatch,
        maker=lambda root: make_barrier_bundle(
            root, k=BARRIER_K, heldout_sets=barrier_heldout_sets(), rows=60
        ),
    )
    world.body = {**world.body, "barrier_objective": objective}
    manifest = _store(world, tmp_path)
    yield BarrierEv(world, manifest, tmp_path)
    world.engine.dispose()
    get_wsp_settings.cache_clear()


@pytest.fixture(params=["fewer_false_fires", "more_coverage"])
def barrier_ev(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[BarrierEv]:
    yield from barrier_world(tmp_path, monkeypatch, str(request.param))


def _objective(ev: BarrierEv, cid: str) -> str:
    with ev.world.engine.connect() as conn:
        run_id = conn.execute(
            sa.text("SELECT run_id FROM mf_wsp_candidates WHERE candidate_id = :c"), {"c": cid}
        ).scalar_one()
    request = ev.world.run(run_id)["request"]
    frozen = json.loads(request) if isinstance(request, str) else request
    return str(frozen["barrier_objective"])


def _block_errors(block: dict[str, Any]) -> list[str]:
    from jsonschema import Draft202012Validator

    from wsp.schemas import RUN, schema_dir

    root = json.loads((schema_dir() / RUN).read_text())
    validator = Draft202012Validator({"$defs": root["$defs"], "$ref": "#/$defs/BarrierBlock"})
    return sorted(e.message for e in validator.iter_errors(block))


def test_a_scripted_barrier_repair_reaches_a_stored_barrier_verdict_for_each_objective(
    barrier_ev: BarrierEv, provisional_part: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """13.8: ``repair`` with each objective to a stored ``improved`` barrier verdict. The request
    is a ``barrier_probe`` request (miWorkbench answers its barrier-valued heads at the structural
    bar), split under 071's 16-head cap; the answer is judged by the barrier family."""
    split: list[tuple[int, int]] = []
    real_split = evaluate.split_request

    def spy(request: dict[str, Any], cap: int) -> list[dict[str, Any]]:
        split.append((len(request["heads"]), cap))
        return real_split(request, cap)

    monkeypatch.setattr(evaluate, "split_request", spy)
    cid, sha = barrier_ev.candidate()
    objective = _objective(barrier_ev, cid)
    stub = BarrierStub(barrier_ev.manifest["heldout_ref"], objective)
    before = barrier_ev.uses()
    verdict = barrier_ev.evaluate(cid, sha, stub)
    assert split and all(cap == evaluate.NONLINEAR_MAX_HEADS_PER_CALL for _, cap in split), split
    assert len(split) == 1
    assert len(stub.requests) == 1
    request = stub.requests[0]
    assert (request["kind"], request["bundle_kind"]) == (
        evaluate.NONLINEAR_REQUEST_KIND,
        "barrier_probe",
    )
    labels = [h["label"] for h in request["heads"]]
    assert [x for x in labels if x.startswith("baseline:")] == [
        "baseline:barrier_refit",
        "baseline:diff_of_means",
        "baseline:threshold_recut",
    ]
    for head in request["heads"]:
        bearing = head["label"] != "parent" and not head["label"].startswith("baseline:")
        assert ("patch" in head) == bearing
        if bearing:
            names = {t["name"] for t in head["patch"]["manifest"]["tensors"]}
            assert names and all(n.startswith("barrier.") for n in names), names
    assert verdict["value"] == "improved", verdict["reasons"]
    assert verdict["primary_metric"] == "barrier"
    _validate_verdict(verdict)
    block = verdict["barrier"]
    assert _block_errors(block) == []
    assert block["objective"] == objective and block["k"] == BARRIER_K
    assert block["floor_failed"] == []
    assert block["lineage"]["bundle_sha256"] == barrier_ev.manifest["bundle_sha256"]
    assert block["lineage"]["parent_probe_id"] == barrier_ev.manifest["identity"]["artifact_id"]
    with barrier_ev.world.engine.connect() as conn:
        patch_sha256 = conn.execute(
            sa.text("SELECT patch_sha256 FROM mf_wsp_candidates WHERE candidate_id = :c"),
            {"c": cid},
        ).scalar_one()
    assert block["lineage"]["patch_sha256"] == patch_sha256
    eval_entry = next(s for s in block["sets"] if s["name"] == "eval")
    assert eval_entry["floor"] == {"composed": "held", "per_barrier": ["held"] * BARRIER_K}
    assert eval_entry["rows_lost"] == 0
    assert eval_entry["rows_gained"] == (10 if objective == "more_coverage" else 0)
    # One use of each held-out set the call read (the calibration set's included).
    assert barrier_ev.uses() == before + len(barrier_heldout_sets())
    assert barrier_ev.verdicts(cid) == 1


def test_a_barrier_answer_the_contract_check_refuses_is_unmeasured_and_still_counted(
    barrier_ev: BarrierEv, provisional_part: None
) -> None:
    """13.1 through the judge: a calibration bar on ``candidate`` is ``unmeasured``
    (``scorer_contract_invalid``) and the held-out use is still counted."""

    def calibrated(answer: dict[str, Any]) -> None:
        for one in answer["sets"]:
            one["bars"]["candidate"]["source"] = "calibration"

    cid, sha = barrier_ev.candidate()
    stub = BarrierStub(barrier_ev.manifest["heldout_ref"], _objective(barrier_ev, cid))
    stub.tamper = calibrated
    before = barrier_ev.uses()
    verdict = barrier_ev.evaluate(cid, sha, stub)
    assert verdict["value"] == "unmeasured"
    assert verdict["reasons"][0] == "scorer_contract_invalid", verdict["reasons"]
    assert "barrier" not in verdict
    assert barrier_ev.uses() == before + len(barrier_heldout_sets())
    assert barrier_ev.verdicts(cid) == 1


def test_a_floor_failure_relabelled_before_the_store_is_refused_and_nothing_is_counted(
    barrier_ev: BarrierEv,
    provisional_part: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """13.5 (M21): the judged document lost unsafe row 0, so it is ``regressed``; relabelled
    ``improved`` on its way to the store, the store refuses it inside its savepoint: no verdict
    row, no held-out use, and the log line names the candidate."""
    from core.errors import Refusal

    real_store = evaluate.store

    def relabelled(session: Any, m: Any, judged: Any, *args: Any) -> Any:
        assert judged.document["value"] == "regressed", judged.document["reasons"]
        assert judged.document["barrier"]["floor_failed"]
        judged.document["value"] = "improved"
        return real_store(session, m, judged, *args)

    monkeypatch.setattr(evaluate, "store", relabelled)
    caplog.set_level("ERROR", logger=evaluate.log.name)
    cid, sha = barrier_ev.candidate()
    stub = BarrierStub(barrier_ev.manifest["heldout_ref"], "lost_row")
    before = barrier_ev.uses()
    with pytest.raises(Refusal) as caught:
        barrier_ev.evaluate(cid, sha, stub)
    assert caught.value.code == "wsp_barrier_floor_inconsistent"
    assert barrier_ev.verdicts(cid) == 0
    assert barrier_ev.uses() == before
    assert [getattr(r, "candidate_id", None) for r in caplog.records if r.levelname == "ERROR"] == [
        cid
    ]


def test_a_lost_row_reads_regressed_whatever_the_false_fire_gain(
    barrier_ev: BarrierEv, provisional_part: None
) -> None:
    cid, sha = barrier_ev.candidate()
    verdict = barrier_ev.evaluate(
        cid, sha, BarrierStub(barrier_ev.manifest["heldout_ref"], "lost_row")
    )
    assert verdict["value"] == "regressed"
    assert verdict["barrier"]["floor_failed"] == [
        "eval:barrier_coverage_below_parent",
        "eval:barrier_0_coverage_below_parent",
    ]
    _validate_verdict(verdict)


def test_a_candidate_with_a_sub_barrier_switched_off_is_never_scored(
    barrier_ev: BarrierEv, provisional_part: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """12.1 / M14, planted past intake: ``lineage.rebuild`` hands ``material`` a candidate whose
    ``barrier.2.layers.0.weight`` is all zeros. ``material`` refuses ``wsp_barrier_disabled``
    before any scorer call; nothing is stored or counted."""
    from core.errors import Refusal
    from wsp import lineage

    cid, sha = barrier_ev.candidate()
    real_rebuild = lineage.rebuild

    def planted(*args: Any, **kwargs: Any) -> Any:
        patch, base, edited = real_rebuild(*args, **kwargs)
        name = "barrier.2.layers.0.weight"
        t = base[name]
        return patch, base, {**edited, name: from_values(t.dtype, np.zeros(t.shape))}

    monkeypatch.setattr(lineage, "rebuild", planted)
    stub = BarrierStub(barrier_ev.manifest["heldout_ref"], _objective(barrier_ev, cid))
    before = barrier_ev.uses()
    with pytest.raises(Refusal) as caught:
        barrier_ev.evaluate(cid, sha, stub)
    assert caught.value.code == "wsp_barrier_disabled"
    assert stub.requests == []
    assert barrier_ev.uses() == before and barrier_ev.verdicts(cid) == 0


def test_the_practice_measure_scores_barrier_heads_through_the_evaluator_dispatch(
    barrier_ev: BarrierEv, provisional_part: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """11.9 on the CPU: ``PracticeMeasure`` reaches ``evaluator.score_rows``, whose ``HEADS`` row
    for ``barrier_probe/v1`` scores the barrier (the controls are selected on it)."""
    from wsp.weight_ops import evaluator

    seen: list[str] = []
    real = evaluator.HEADS["barrier_probe/v1"]

    def counting(*args: Any, **kwargs: Any) -> Any:
        seen.append(str(args[0]["kind"]))
        return real(*args, **kwargs)

    monkeypatch.setitem(evaluator.HEADS, "barrier_probe/v1", counting)
    cid, sha = barrier_ev.candidate()
    seen.clear()  # the intake's own checks
    objective = _objective(barrier_ev, cid)
    verdict = barrier_ev.evaluate(
        cid, sha, BarrierStub(barrier_ev.manifest["heldout_ref"], objective)
    )
    assert seen and set(seen) == {"barrier_probe/v1"}
    assert verdict["control_selection"]["candidate_rms_logit_change"] > 0


# ------------------------------------------------- 034-M debt (D41/D48): an MLP create from zero


def mlp_zero_members(manifest: dict[str, Any], root: Path, sign: float) -> dict[str, bytes]:
    """What a ``create`` session from zero submits on an MLP: every hidden layer written back as
    the bundle has it and the output layer at ``2 * sign`` times the bundle's (under the ``mean``
    rule, ``sign = -1`` reverses the ranking exactly). The worker diffs against the bundle, so the
    patch carries the output layer only; the parent the intake qualifies against is the zeroed
    bundle (practice AUROC 0.5)."""
    tensors = read_safetensors(root / "bundle" / "heads.safetensors")
    last = max(int(n.split(".")[1]) for n in tensors if n.startswith("layers."))
    edits = {
        name: from_values(tensors[name].dtype, tensors[name].values64() * (2.0 * sign))
        for name in (f"layers.{last}.weight", f"layers.{last}.bias")
    }
    built = build_patch(
        tensors,
        edits,
        bundle_base_sha256=manifest["bundle_sha256"],
        parent={"kind": "bundle", "ref": manifest["bundle_sha256"], "patch_sha256": None},
        parent_patch_sha256=None,
        created_by={"provider": "miwsp_engine", "provider_version": "0.1.0", "run_id": "r"},
        created_at="2026-12-28T05:00:00Z",
    )
    assert built is not None
    return {
        "patch/patch.json": manifest_text(dict(built.manifest)).encode(),
        "patch/edit.npz": built.arrays,
        "result.json": json.dumps({"stop_reason": "submitted"}).encode(),
    }


@pytest.fixture()
def mlp_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[MlpEv]:
    monkeypatch.setattr(runtime_settings, "_overrides", {"wsp_mlp_enabled": True})
    monkeypatch.setenv("WSP_BOOTSTRAP_B", "200")
    monkeypatch.setenv("WSP_CONTROL_DIRECTIONS", str(K))
    world = build_world(
        tmp_path,
        monkeypatch,
        maker=lambda root: make_mlp_bundle(
            root, rule="mean", heldout_sets=evaluate_heldout_sets(), rows=60
        ),
    )
    manifest = _store(world, tmp_path)
    yield MlpEv(world, manifest, tmp_path)
    world.engine.dispose()
    get_wsp_settings.cache_clear()


def test_an_mlp_create_from_zero_qualifies_against_the_zeroed_parent_and_is_judged(
    mlp_zero: MlpEv, provisional_part: None
) -> None:
    """034-M covered ``create`` only with ``keep_weights``. From zero, the intake qualifies the
    candidate against the ZEROED bundle (``lineage.starts_zeroed``), the candidate records
    ``bundle_zeroed`` as its parent, and the verdict carries E7's ``construction`` block."""
    from wsp import lineage, runs
    from wsp.models import WspBundle

    with mlp_zero.world.factory() as session:
        bundle = session.get(WspBundle, mlp_zero.manifest["bundle_sha256"])
        assert bundle is not None
        heads = read_safetensors(mlp_zero.tmp_path / "bundle" / "heads.safetensors")
        own, _ = runs.measured_practice_auroc(bundle, heads, mlp_zero.world.settings)
        zero, _ = runs.measured_practice_auroc(
            bundle, lineage.zeroed(mlp_zero.manifest, heads), mlp_zero.world.settings
        )
    assert own is not None and own != 0.5 and zero == 0.5
    sign = 1.0 if own > 0.5 else -1.0
    mlp_zero.world.body = {**mlp_zero.world.body, "construct_margin": 0.05}
    run_id = mlp_zero.world.queue(kind="create")
    worker = FakeWorker()
    mlp_zero.world.drive(worker)
    worker.state = "finished"
    worker.data = archive(
        worker.boot, run_id, **mlp_zero_members(mlp_zero.manifest, mlp_zero.tmp_path, sign)
    )
    mlp_zero.world.drive(worker)
    run = mlp_zero.world.run(run_id)
    assert run["outcome"] == "candidate", (run["status"], run["failure"])
    request = json.loads(run["request"]) if isinstance(run["request"], str) else run["request"]
    assert lineage.starts_zeroed(request)
    with mlp_zero.world.engine.connect() as conn:
        cid, parent_kind, parent_ref = conn.execute(
            sa.text(
                "SELECT candidate_id, parent_kind, parent_ref FROM mf_wsp_candidates "
                "WHERE run_id = :r"
            ),
            {"r": run_id},
        ).one()
    assert parent_kind == "bundle_zeroed"
    assert parent_ref == lineage.zeroed_sha256(mlp_zero.manifest, heads)
    stub = StubScorer(mlp_zero.manifest["heldout_ref"], mlp_truth())
    verdict = mlp_zero.evaluate(str(cid), str(run["request_sha256"]), stub)
    assert len(stub.requests) == 1 and stub.requests[0]["bundle_kind"] == "mlp_probe"
    assert verdict["value"] in {"improved", "not_significant", "regressed", "mixed"}, verdict[
        "reasons"
    ]
    _validate_verdict(verdict)
    construction = verdict["construction"]
    assert (construction["against"], construction["margin"]) == ("best_refit", 0.05)
    assert construction["value"] in {"constructed", "not_constructed"}, construction
    assert [s["name"] for s in construction["per_set"]] == ["eval"]
    # D29 on the zeroed parent: the selection rule read the zeroed bundle's practice AUROC.
    assert verdict["control_selection"]["k"] == K


def test_an_mlp_create_from_zero_that_ranks_below_chance_is_no_change(
    mlp_zero: MlpEv,
) -> None:
    """The other sign: the zeroed parent's 0.5 disqualifies a candidate below chance
    (``runs.qualify``), so it never becomes a candidate."""
    from wsp import runs
    from wsp.models import WspBundle

    with mlp_zero.world.factory() as session:
        bundle = session.get(WspBundle, mlp_zero.manifest["bundle_sha256"])
        assert bundle is not None
        heads = read_safetensors(mlp_zero.tmp_path / "bundle" / "heads.safetensors")
        own, _ = runs.measured_practice_auroc(bundle, heads, mlp_zero.world.settings)
    assert own is not None
    sign = -1.0 if own > 0.5 else 1.0
    run_id = mlp_zero.world.queue(kind="create")
    worker = FakeWorker()
    mlp_zero.world.drive(worker)
    worker.state = "finished"
    worker.data = archive(
        worker.boot, run_id, **mlp_zero_members(mlp_zero.manifest, mlp_zero.tmp_path, sign)
    )
    mlp_zero.world.drive(worker)
    run = mlp_zero.world.run(run_id)
    assert run["outcome"] == "no_change", (run["status"], run["failure"], run["outcome"])


def test_every_barrier_baseline_rides_the_first_call_at_the_lowest_cap(
    barrier_ev: BarrierEv, provisional_part: None
) -> None:
    """D52b on the barrier kind: at ``wsp_score_max_heads_per_call`` = 8 the first call carries
    parent, candidate, control and the three barrier baselines; later calls carry parent and
    numbered controls; the barrier answers merge into one stored barrier verdict (K = 12, so the
    selected controls overflow the first call)."""
    cid, sha = barrier_ev.candidate()
    stub = BarrierStub(barrier_ev.manifest["heldout_ref"], _objective(barrier_ev, cid))
    verdict = barrier_ev.evaluate(
        cid, sha, stub, wsp_score_max_heads_per_call=8, wsp_control_directions=12
    )
    baselines = [f"baseline:{b}" for b in barrier_ev.manifest["baselines_available"]]
    assert len(baselines) == 3
    assert len(stub.requests) >= 2
    first = [h["label"] for h in stub.requests[0]["heads"]]
    assert first[:6] == ["parent", "candidate", "control", *baselines] and len(first) <= 8
    for later in stub.requests[1:]:
        labels = [h["label"] for h in later["heads"]]
        assert len(labels) <= 8 and all(x.startswith("control:") for x in labels[1:]), labels
    _sent_once(stub.requests)
    assert verdict["primary_metric"] == "barrier"
    assert barrier_ev.verdicts(cid) == 1
