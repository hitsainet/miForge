"""FTASKS 5.3 / 2.1: the fold routes over the mounted app (``world``: ``create_app`` on a migrated
database). Stood in: the four sibling reads (``folds_service.reads``), the Hub download
(``folds_service.lens_download``) and the enqueue (``folds_service.enqueue_fold``), each recorded.
Everything else is production: the plan, the lens fetch and digest check, the gate decorator, the
approval service and its executor.

Controls: M2 (the body cannot carry a gate), M3 (an override never folds), M14 (the request route
is gated by ``intervention_fold``), the plan's lens-check wiring, and the router mount.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from services import folds_service, weights_identity
from services.checkpoints.index import upsert_from_manifest
from services.checkpoints.paths import checkpoint_dir
from tests.support import tiny_fold_models
from tests.support.approval_world import AGENT
from tests.unit.folds.conftest import stamp_manifest
from training.runtypes import fold

torch = pytest.importorskip("torch")

RECORD = {"recipe": "r1", "control": {"k": 1, "seed": 7}, "control_outcome": {"excess": 0.0}}


class _Reads:
    def __init__(self, gate: dict[str, Any], profile: dict[str, Any], document: dict[str, Any]):
        self.gate_answer, self.profile_answer, self.document = gate, profile, document
        self.calls: list[str] = []

    def gate(self, slug: str) -> dict[str, Any]:
        self.calls.append("gate")
        return self.gate_answer

    def records(self, slug: str) -> dict[str, Any]:
        self.calls.append("records")
        return {"lens_sha256": self.profile_answer["lens_sha256"], "records": [RECORD]}

    def lens_document(self, slug: str) -> dict[str, Any]:
        self.calls.append("document")
        return self.document

    def publications(self, slug: str) -> list[dict[str, Any]]:
        """F7: the lens's Hub location comes from miWorkbench's publications, by digest."""
        self.calls.append("publications")
        sha = self.profile_answer["lens_sha256"]
        return [
            {
                "repo": "org/lens",
                "revision": "abc123",
                "path_in_repo": "",
                "files": ["lens_jacobian_lens.pt"],
                "shipped_lens_sha256": sha,
                "local_lens_sha256": sha,
                "published_at": "2026-12-18T00:00:00Z",
                "published_by": None,
            }
        ]

    def profile(self, profile_id: str) -> dict[str, Any]:
        self.calls.append("profile")
        return self.profile_answer


@pytest.fixture()
def rig(world: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    root = world.root / "checkpoints"
    base = tiny_fold_models.write(checkpoint_dir("base-run", 5, root=root), "llama")
    doc = stamp_manifest(base)
    with world.session() as session:
        upsert_from_manifest(session, base, root=root)
        session.commit()
    lens = world.root / "lens.pt"
    torch.save(
        {
            "J": {0: torch.tensor(np.random.default_rng(0).normal(size=(16, 16)))},
            "d_model": 16,
            "source_layers": [0],
        },
        str(lens),
    )
    sha = hashlib.sha256(lens.read_bytes()).hexdigest()
    profile = {
        "id": "jp_000000000001",
        "scope": "write",
        "layers": [0],
        "positions": "all",
        "primitive": "projective_ablation",
        "direction_basis": "jacobian_pullback",
        "lens_sha256": sha,
        "tokens": [{"token": "a", "ids": [3, 5], "role": "target"}],
    }
    gate = {
        "decision": "go",
        "gate": {"state": "go"},
        "bound": {"lens_sha256": sha},
        "decided_at": "2026-12-17T20:11:00Z",
    }
    document = {
        "weights_identity": weights_identity.identity_for_checkpoint(base),
    }
    reads = _Reads(gate, profile, document)
    downloads: list[Any] = []
    enqueued: list[dict[str, Any]] = []

    def download(location: Any) -> Path:
        downloads.append(location)
        return lens

    monkeypatch.setattr(folds_service, "reads", lambda: reads)
    monkeypatch.setattr(folds_service, "lens_download", download)
    monkeypatch.setattr(folds_service, "enqueue_fold", lambda body: enqueued.append(body))
    return {
        "world": world,
        "reads": reads,
        "downloads": downloads,
        "enqueued": enqueued,
        "lens": lens,
        "body": {
            "base_checkpoint": doc["name"],
            "lens_slug": "llama-lens",
            "intervention_record_id": fold.record_id(RECORD),
            "profile_id": profile["id"],
        },
    }


def _plan(rig: Any, body: dict[str, Any] | None = None) -> Any:
    return rig["world"].client.post("/api/v1/folds/plan", json=body or rig["body"])


class TestPlan:
    def test_a_foldable_plan_has_verified_the_lens_once(self, rig: Any) -> None:
        r = _plan(rig)
        assert r.status_code == 200, r.text
        plan = r.json()
        assert plan["foldable"] is True, plan["refusals"]
        assert plan["lens"]["state"] == "verified"
        assert plan["lens"]["sha256"] == rig["reads"].profile_answer["lens_sha256"]
        assert [(d.repo_id, d.filename) for d in rig["downloads"]] == [
            ("org/lens", "lens_jacobian_lens.pt")
        ]
        assert next(p["phase"] for p in plan["equivalence_plan"]) == "floor"
        assert rig["enqueued"] == []

    def test_a_lens_that_is_not_the_profiles_refuses_the_plan(self, rig: Any) -> None:
        rig["lens"].write_bytes(rig["lens"].read_bytes() + b"x")
        plan = _plan(rig).json()
        assert plan["foldable"] is False
        assert (plan["lens"]["state"], plan["lens"]["code"]) == (
            "refused",
            "fold_lens_digest_mismatch",
        )
        assert [x["code"] for x in plan["refusals"]] == ["fold_lens_digest_mismatch"]

    def test_m2_a_body_cannot_claim_the_gate(self, rig: Any) -> None:
        """A body claiming GO over a NO-GO record: refused at the door, nothing read."""
        rig["reads"].gate_answer = {**rig["reads"].gate_answer, "decision": "no_go"}
        body = {**rig["body"], "gate": {"decision": "go"}}
        r = _plan(rig, body)
        assert r.status_code == 422, r.text
        assert "gate" in r.text
        assert rig["reads"].calls == []

    def test_m3_an_approved_override_never_folds_a_no_go_lens(self, rig: Any) -> None:
        rig["reads"].gate_answer = {
            **rig["reads"].gate_answer,
            "decision": "no_go",
            "gate": {"state": "no_go"},
            "override": {"state": "approved", "approved": True, "id": "ov_1"},
        }
        plan = _plan(rig).json()
        assert plan["foldable"] is False
        assert "fold_lens_not_gated" in [x["code"] for x in plan["refusals"]]


class TestRequest:
    def test_an_agents_request_waits_for_intervention_fold(self, rig: Any) -> None:
        r = rig["world"].client.post("/api/v1/folds", json=rig["body"], headers=AGENT)
        assert r.status_code == 202, r.text
        (approval,) = rig["world"].approvals()
        assert approval["action"] == "intervention_fold"
        summary = approval["summary"]
        assert summary["route"] == "POST /api/v1/folds"
        assert summary["plan"]["foldable"] is True
        assert "jlens_impact" in summary
        assert rig["enqueued"] == []

    def test_an_approved_request_enqueues_one_fold_with_the_body(self, rig: Any) -> None:
        client = rig["world"].client
        pending = client.post("/api/v1/folds", json=rig["body"], headers=AGENT).json()
        r = client.post(f"/api/v1/approvals/{pending['approval_id']}/approve")
        assert r.status_code == 200, r.text
        assert len(rig["enqueued"]) == 1
        sent = dict(rig["enqueued"][0])
        assert sent.pop("fold_id").startswith("fold_")
        assert sent == {**rig["body"], "pack_id": None}

    def test_an_operators_request_enqueues_at_once(self, rig: Any) -> None:
        r = rig["world"].client.post("/api/v1/folds", json=rig["body"])
        assert r.status_code == 200, r.text
        assert r.json()["fold_id"] == rig["enqueued"][0]["fold_id"]
        assert len(rig["enqueued"]) == 1

    def test_an_unfoldable_request_is_refused_and_nothing_is_stored(self, rig: Any) -> None:
        rig["reads"].gate_answer = {**rig["reads"].gate_answer, "decision": "no_go"}
        r = rig["world"].client.post("/api/v1/folds", json=rig["body"], headers=AGENT)
        assert r.status_code >= 400
        assert "fold_lens_not_gated" in r.text
        assert rig["world"].approvals() == []
        assert rig["enqueued"] == []

    def test_an_operators_unfoldable_request_is_refused_before_the_enqueue(self, rig: Any) -> None:
        """W3: the operator's call is not gated, so the route's own preflight is its only check."""
        rig["reads"].gate_answer = {**rig["reads"].gate_answer, "decision": "no_go"}
        r = rig["world"].client.post("/api/v1/folds", json=rig["body"])
        assert r.status_code >= 400 and "fold_lens_not_gated" in r.text
        assert rig["enqueued"] == []


class TestReads:
    def test_list_and_read_a_fold_and_its_control(self, rig: Any) -> None:
        from services import fold_record

        row = fold_record.FoldRow(
            id="fold_aaaaaaaaaaaa",
            base_checkpoint_name=rig["body"]["base_checkpoint"],
            base_weights_sha256="a" * 64,
            intervention_record_id="r",
            profile_id="jp_000000000001",
            profile_sha256="b" * 64,
            lens_sha256="c" * 64,
            gate_decision="go",
            gate_record_digest="d" * 64,
            primitive="projective_ablation",
            layer_scope={"layers": [0]},
            role="fold",
            outcome="written",
            checkpoint_name="fold-run:0",
        )
        control = fold_record.FoldRow(
            **{
                **row.__dict__,
                "id": "fold_bbbbbbbbbbbb",
                "role": "control",
                "control_of": row.id,
                "checkpoint_name": "ctl-run:0",
            }
        )
        with rig["world"].session() as session:
            fold_record.record(session, row)
            fold_record.record(session, control)
            session.commit()
        client = rig["world"].client
        listed = client.get("/api/v1/folds").json()
        assert listed["count"] == 2
        assert {f["id"] for f in client.get("/api/v1/folds?role=fold").json()["folds"]} == {row.id}
        one = client.get(f"/api/v1/folds/{row.id}").json()
        assert one["equivalence"] == "unproven"
        assert one["control"] == {"id": control.id, "checkpoint_name": "ctl-run:0"}
        missing = client.get("/api/v1/folds/fold_000000000000")
        assert missing.status_code >= 400 and "fold_not_found" in missing.text


class TestEquivalencePhaseRoute:
    """FTASKS 4.1 over the mounted app: the phase route reads the server's state through
    ``equivalence.read_status`` (scripted, counted), then scores through ``make_scorer``."""

    def _rows(self, rig: Any) -> None:
        from services import fold_record

        row = fold_record.FoldRow(
            id="fold_aaaaaaaaaaaa",
            base_checkpoint_name=rig["body"]["base_checkpoint"],
            base_weights_sha256="a" * 64,
            intervention_record_id="r",
            profile_id="jp_000000000001",
            profile_sha256="b" * 64,
            lens_sha256="c" * 64,
            gate_decision="go",
            gate_record_digest="d" * 64,
            primitive="projective_ablation",
            layer_scope={"layers": [0]},
            role="fold",
            outcome="written",
            checkpoint_name="fold-run:0",
        )
        control = fold_record.FoldRow(
            **{
                **row.__dict__,
                "id": "fold_bbbbbbbbbbbb",
                "role": "control",
                "control_of": row.id,
                "checkpoint_name": "ctl-run:0",
            }
        )
        with rig["world"].session() as session:
            fold_record.record(session, row)
            fold_record.record(session, control)
            session.commit()

    def _seams(self, rig: Any, monkeypatch: pytest.MonkeyPatch, status: dict[str, Any]) -> Any:
        from services.folds import equivalence
        from services.folds.report import PromptScore

        seen: dict[str, list[Any]] = {"status": [], "scored": []}

        def read_status() -> dict[str, Any]:
            seen["status"].append(1)
            return status

        class Scorer:
            def score(self, prompts: Any) -> list[PromptScore]:
                seen["scored"].append([p.as_dict() for p in prompts])
                return [PromptScore({1: -1.0, 2: -2.0}, "x") for _ in prompts]

        monkeypatch.setattr(equivalence, "read_status", read_status)
        monkeypatch.setattr(equivalence, "make_scorer", lambda _status: Scorer())
        return seen

    PROMPTS: ClassVar[list[dict[str, Any]]] = [{"text": "The cat", "token_ids": [1, 2]}]

    def test_the_route_reads_the_state_then_scores_the_floor(
        self, rig: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._rows(rig)
        status = {
            "served_identity": {"weights_sha256": "a" * 64, "loaded_at": "t0"},
            "profiles": [],
        }
        seen = self._seams(rig, monkeypatch, status)
        client = rig["world"].client
        r = client.post(
            "/api/v1/folds/fold_aaaaaaaaaaaa/phases/floor",
            json={"prompts": self.PROMPTS, "dataset_version_id": "dv1"},
        )
        assert r.status_code == 200, r.text
        assert seen["status"] == [1] and seen["scored"] == [self.PROMPTS]
        assert r.json()["phases"][0] == {"phase": "floor", "state": "pending", "scorings": 1}
        one = client.get("/api/v1/folds/fold_aaaaaaaaaaaa").json()
        assert one["phases"][0]["scorings"] == 1 and one["report"] is None

    def test_a_wrong_state_is_refused_by_the_route_with_nothing_scored(
        self, rig: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._rows(rig)
        status = {
            "served_identity": {"weights_sha256": "a" * 64},
            "profiles": [{"profile_id": "jp_000000000001", "active": True}],
        }
        seen = self._seams(rig, monkeypatch, status)
        r = rig["world"].client.post(
            "/api/v1/folds/fold_aaaaaaaaaaaa/phases/floor", json={"prompts": self.PROMPTS}
        )
        assert r.status_code >= 400 and "fold_phase_state_mismatch" in r.text
        assert seen["status"] == [1] and seen["scored"] == []

    def test_a_body_field_outside_the_phase_request_is_rejected(self, rig: Any) -> None:
        self._rows(rig)
        r = rig["world"].client.post(
            "/api/v1/folds/fold_aaaaaaaaaaaa/phases/floor", json={"verdict": "proven"}
        )
        assert r.status_code == 422, r.text
