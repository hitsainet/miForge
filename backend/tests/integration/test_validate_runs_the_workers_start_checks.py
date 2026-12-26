"""Validation runs what the worker checks before its first step  (2026-12-26).

``calib-llama31-8b-act-512a`` passed ``POST /runs/validate`` and ``POST /runs/define``, was
approved, leased the 3090 and failed seconds later with ``selector_config_invalid``: its
expectation configs lacked ``config_sha256``, which ``resolve.py`` checks against
``selector-config-v1.json`` only when F4 builds its spec in the worker. Four earlier runs
failed at start the same way with ``evaluation_set_unresolvable`` (an evaluation slot or a
watchlist sample that ``load_slot`` could not read). Validation now runs the worker's own
start-up functions - the source preflight, ``spec_from_definition`` with the production
``load_slot``, and the watchlist sample - as its ``worker_start`` step.

Every case goes through the **live REST app** (``create_app``), real pack gate and real part
resolution on a migrated database; only the budget (a card) and the enqueue (a broker) are
stood in for. Each refusal is asserted on validate AND on define, operator and agent, with
the worker's own code and no approval filed.

Mutation controls (2026-12-26, restored from saved bytes, ``cmp`` clean):

* MUT-1 the ``worker_start_fn(...)`` call in ``validate`` removed -> 5 red (every refusal
  test); the valid-run test stays green.
* MUT-2 ``signal_source_service.preflight(...)`` removed -> 1 red (the preflight test).
* MUT-3 ``spec_from_definition(...)`` removed -> 2 red (selector config, evaluation set).
* MUT-4 ``watchlist_run.sample_prompts(...)`` removed -> 1 red (the watchlist test).
* MUT-5 the ``SourceSpec`` refusal turned into a silent return -> 1 red (the field test).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from core.config import reset_settings
from packs.settings import reset_pack_settings
from tests.support import pack_fixtures as fx
from tests.support.db import migrated_engine, session_for
from training.signals.settings import reset_signal_settings

LIVE = json.loads(
    (Path(__file__).parents[1] / "support" / "fixtures" / "calib_lfm25_act_1024c.json").read_text()
)
AGENT = {"X-Miforge-Agent": "agent:forge-mcp"}
TEST_SET_SHA = next(p for p in LIVE["pack"]["parts"] if p["kind"] == "test_set")["external"][
    "content_sha256"
]


class World:
    def __init__(self, engine: Any, client: TestClient, root: Path) -> None:
        self.engine = engine
        self.client = client
        self.root = root
        self.enqueued: list[str] = []

    def count(self, table: str) -> int:
        with self.engine.connect() as conn:
            return int(conn.execute(sa.text(f"SELECT COUNT(*) FROM {table}")).scalar_one())


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    from api.app import create_app
    from api.deps import session_dependency
    from core import runtime_settings
    from services import run_definition as validator
    from training import tasks

    monkeypatch.setenv("PACKS_ROOT", str(tmp_path / "packs"))
    monkeypatch.setenv("CHECKPOINT_ROOT", str(tmp_path / "checkpoints"))
    monkeypatch.setenv("PARTS_ROOT", str(tmp_path / "parts"))
    monkeypatch.setenv("TRAINER_STATE_ROOT", str(tmp_path / "trainer-state"))
    # Deployed value (k8s config); the source preflight refuses without one, as the worker does.
    monkeypatch.setenv("SIGNAL_SFT_MASKING_POLICY", "completion_only")
    reset_signal_settings()
    for name in ("MIDATAWORKS_BASE_URL", "MISERVER_BASE_URL", "MISERVER_TRAINER_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    reset_pack_settings()
    reset_settings()
    runtime_settings.reset()
    engine = migrated_engine(tmp_path / "db")
    pack = LIVE["pack"]
    with session_for(engine) as session:
        slots: dict[str, Any] = {}
        for element in pack["parts"]:
            kind, ext = element["kind"], element["external"]
            fx.import_external_part(
                session,
                parts_root=tmp_path / "parts",
                export_root=tmp_path / f"export-{kind}",
                origin=ext["source"],
                content_sha256=ext["content_sha256"],
                retrieved_at=ext["retrieved_at"],
                set_kind=kind,
            )
            slots[kind] = fx.external_slot(
                origin=ext["source"],
                content_sha256=ext["content_sha256"],
                retrieved_at=ext["retrieved_at"],
                floor=pack["retention_floor"] if kind == "retention_set" else None,
            )
        fx.commit(
            session,
            fx.definition(name=pack["pack_id"], version=pack["version"], domain=None, slots=slots),
        )
        session.commit()

    # Only the card-bound step: it reads free VRAM. No card -> no lease.
    monkeypatch.setattr(
        validator,
        "_live_budget",
        lambda definition: {
            "mode": "load",
            "param_count": 1170340608,
            "gpu_uuid": None,
            "gpu_name": None,
            "free_vram_bytes": 24 * 2**30,
            "mode_available": True,
            "optimizer_config_hash": "0" * 64,
            "tokenizer": None,
        },
    )
    app = create_app()

    def override() -> Iterator[Any]:
        with session_for(engine) as scoped:
            yield scoped

    app.dependency_overrides[session_dependency] = override
    built = World(engine, TestClient(app, raise_server_exceptions=False), tmp_path)

    class _Task:
        @staticmethod
        def delay(run_id: str) -> None:
            built.enqueued.append(run_id)

    monkeypatch.setattr(tasks, "run_step_loop", _Task)
    yield built
    engine.dispose()
    runtime_settings.reset()
    reset_pack_settings()
    reset_settings()
    monkeypatch.undo()
    reset_signal_settings()


def _body(run_id: str, scoring: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
    body = copy.deepcopy(LIVE["submitted"])
    body["run_id"] = run_id
    body["scoring"] = copy.deepcopy(LIVE["scoring_fix"] if scoring is None else scoring)
    body.update(extra)
    return body


def _refused_everywhere(world: World, body: dict[str, Any], code: str) -> dict[str, Any]:
    """Validate, operator define and agent define all refuse ``code`` at ``worker_start``;
    no run row, no approval, nothing enqueued."""
    validated = world.client.post("/api/v1/runs/validate", json=body)
    assert validated.status_code == 200, validated.text
    answer = validated.json()
    assert answer["ok"] is False, answer
    failures = [(f["step"], f["code"]) for f in answer["failures"]]
    assert ("worker_start", code) in failures, failures

    found: dict[str, Any] = {}
    for headers in ({}, AGENT):
        defined = world.client.post("/api/v1/runs/define", json=body, headers=headers)
        assert defined.status_code not in (200, 201, 202), defined.text
        error = defined.json()["error"]
        assert error["code"] == "run_definition_invalid", error
        codes = [f["code"] for f in error["details"]["failures"]]
        assert code in codes, codes
        found = next(f for f in error["details"]["failures"] if f["code"] == code)
    assert world.count("mf_runs") == 0
    assert world.count("mf_approvals") == 0
    assert world.enqueued == []
    return found


def test_the_fixed_definition_still_validates_and_defines(world: World) -> None:
    """The false-refusal direction first: a run the worker would start still submits."""
    validated = world.client.post("/api/v1/runs/validate", json=_body("calib-ok"))
    assert validated.status_code == 200, validated.text
    assert validated.json()["ok"] is True, validated.json()
    assert "worker_start" in validated.json()["steps_checked"]
    defined = world.client.post("/api/v1/runs/define", json=_body("calib-ok"))
    assert defined.status_code in (200, 201, 202), defined.text
    assert world.enqueued == ["calib-ok"]


def test_an_expectation_without_config_sha256_is_refused_with_the_workers_pointer(
    world: World,
) -> None:
    """``calib-llama31-8b-act-512a``'s exact scoring block (no ``config_sha256``)."""
    scoring = copy.deepcopy(LIVE["scoring_fix"])
    for key in ("test_expectation", "retention_expectation"):
        del scoring[key]["config"]["config_sha256"]
    failure = _refused_everywhere(world, _body("calib-no-sha", scoring), "selector_config_invalid")
    assert "config_sha256" in failure["message"]


def test_an_evaluation_set_the_worker_cannot_read_is_refused(world: World) -> None:
    """The part is indexed but its manifest is gone: ``load_slot`` refuses it at step 0."""
    from packs import external as external_parts
    from services.parts.contract_validator import MANIFEST_FILENAME
    from services.parts.tables import CONTRACT_PARTS

    with session_for(world.engine) as session:
        part_id = external_parts.lookup_by_digest(session, TEST_SET_SHA).part_id
        local_path = session.execute(
            sa.select(CONTRACT_PARTS.c.local_path).where(CONTRACT_PARTS.c.id == part_id)
        ).scalar_one()
    (Path(local_path) / MANIFEST_FILENAME).unlink()
    _refused_everywhere(world, _body("calib-no-manifest"), "evaluation_set_unresolvable")


def test_a_watchlist_sample_the_worker_cannot_read_is_refused(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned watchlist whose sample part is not imported: ``sample_prompts`` refuses."""
    from services import watchlist_source

    monkeypatch.setattr(
        watchlist_source,
        "read_entry",
        lambda block, transport=None: ({}, {"scoring": {"concepts": []}}),
    )
    monkeypatch.setattr(watchlist_source, "scope_of", lambda entry: None)
    watchlist = {
        "handoff_route": "/handoff",
        "lens_route": "/lens",
        "watchlist": "w",
        "sample": {"part_id": "part-not-imported", "size": 4, "seed": 1},
        "cadence": "test",
    }
    _refused_everywhere(
        world, _body("calib-watchlist", watchlist=watchlist), "watchlist_sample_unresolvable"
    )


def test_a_signal_source_block_the_worker_cannot_build_is_refused(world: World) -> None:
    """An unknown key on the source block: the worker's ``SourceSpec(...)`` raised unnamed."""
    body = _body("calib-bad-source")
    body["signal_source"] = {**body["signal_source"], "splits": ["train"]}
    failure = _refused_everywhere(world, body, "run_definition_fields_invalid")
    assert [f["field"] for f in failure["details"]["fields"]] == ["signal_source.splits"]


def test_a_signal_source_the_worker_cannot_preflight_is_refused(world: World) -> None:
    """The source's own preflight (``signal_source_no_part``): a pairs run with no pairs."""
    body = _body("calib-no-corpus")
    body["signal_source"] = {**body["signal_source"], "source": "preference-pairs"}
    _refused_everywhere(world, body, "signal_source_no_part")
