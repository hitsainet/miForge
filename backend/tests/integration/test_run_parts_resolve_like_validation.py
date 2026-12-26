"""A run's parts resolve the same way at validation and in the worker  (2026-12-21).

Live evidence, run ``calib-lfm25-act-1024``: an adapter run over a pack whose corpus slot
pinned an external part validated clean, then the worker refused ``signal_source_no_part``
- it read parts from the definition's ``parts`` only and never resolved the pack's slots.
The refusal reached Celery as ``UnpickleableExceptionWrapper`` and the run row stayed
``running`` until the heartbeat lapsed 951 s later. A run naming the same external part
directly in ``parts`` was refused ``part_unpinnable``.

Each class below pins one of those, against the real ingest and the real resolvers.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.errors import Refusal, refuse
from packs.errors import PackRefusal
from packs.records import PackVersionIdentity, part_reference_record
from packs.references import ContractPartRef, ExternalPartRef
from packs.slots import SlotKind
from services import run_definition
from services.parts import resolve as parts_resolve
from tests.support import pack_fixtures as fx
from tests.support.db import migrated_engine, session_for
from training import run_driver

PACK = PackVersionIdentity(pack_id="calib-synthetic-long-1024", version="2")


@pytest.fixture
def engine(tmp_path: Path) -> Any:
    return migrated_engine(tmp_path / "db")


def _external(session: Any, tmp_path: Path, *, set_kind: str = "corpus") -> tuple[str, Any]:
    return fx.import_external_part(
        session,
        parts_root=tmp_path / "parts",
        export_root=tmp_path / "export-ext",
        origin="/data/operator/long-rows.jsonl",
        content_sha256="c" * 64,
        set_kind=set_kind,
    )


def _definition(**fields: Any) -> Any:
    base = {
        "pack": None,
        "parts": [],
        "signal_source": {"source": "corpus"},
        "run_configuration": {},
    }
    base.update(fields)
    return SimpleNamespace(**base)


class TestAnExternalPartNamedDirectlyPinsByItsProvenance:
    def test_the_run_resolver_pins_it_where_the_index_lookup_calls_it_unpinnable(
        self, engine: Any, tmp_path: Path
    ) -> None:
        with session_for(engine) as session:
            part_id, _ = _external(session, tmp_path)
            assert part_id in parts_resolve.resolve_parts(session, [part_id]).unpinnable
            lookup = parts_resolve.resolve_for_run(session, [part_id])
            assert list(lookup.pinned) == [part_id] and not lookup.unpinnable
            assert parts_resolve.resolve_one_for_run(session, part_id).part_id == part_id

    def test_a_midataworks_part_with_no_reference_is_still_unpinnable(
        self, engine: Any, tmp_path: Path
    ) -> None:
        with session_for(engine) as session:
            part_id = fx.import_contract_part(
                session,
                parts_root=tmp_path / "parts",
                export_root=tmp_path / "export-c",
                reference=None,
            )
            with pytest.raises(Refusal) as caught:
                parts_resolve.resolve_one_for_run(session, part_id)
        assert caught.value.code == "part_unpinnable"

    def test_validation_step_three_accepts_it(self, engine: Any, tmp_path: Path) -> None:
        with session_for(engine) as session:
            part_id, _ = _external(session, tmp_path)
            block = run_definition._live_parts(
                session, _definition(parts=[{"part_id": part_id, "kind": "corpus"}]), None
            )
        assert [p["part_id"] for p in block["parts"]] == [part_id]

    def test_the_worker_source_reads_it(self, engine: Any, tmp_path: Path) -> None:
        """F2's ``lookup_part`` goes through the run resolver, not the bare index lookup."""
        from training.signals import ensure_registered, registry
        from training.signals.base import PartSpec, RunContext

        ensure_registered()
        with session_for(engine) as session:
            part_id, _ = _external(session, tmp_path)
            source = registry.get("corpus")(RunContext(run_id="run-1", session=session))
            payload = source.lookup_part(PartSpec(kind="corpus", part_id=part_id))
        assert payload["id"] == part_id


class TestAPackSlotReachesTheWorkerAsAPartId:
    def test_an_external_slot_carries_the_index_id_of_its_part(
        self, engine: Any, tmp_path: Path
    ) -> None:
        with session_for(engine) as session:
            part_id, provenance = _external(session, tmp_path)
            ref = ExternalPartRef(
                origin=provenance["source"],
                content_sha256=provenance["content_sha256"],
                taken_in_at=provenance["retrieved_at"],
            )
            pack = SimpleNamespace(
                part_records=lambda: [part_reference_record(SlotKind.CORPUS, ref, pack=PACK)]
            )
            block = run_definition._live_parts(session, _definition(), pack)
        assert block["source"] == "pack"
        (entry,) = block["parts"]
        assert entry["part_id"] == part_id
        assert entry["kind"] == "corpus"
        assert entry["external"]["content_sha256"] == "c" * 64
        # ...and the driver's source block now hands that part to the source.
        assert run_driver.source_block(_definition(), {"parts": block})["parts"] == [
            {"kind": "corpus", "part_id": part_id}
        ]

    def test_a_contract_slot_carries_the_index_id_of_its_part(
        self, engine: Any, tmp_path: Path
    ) -> None:
        with session_for(engine) as session:
            part_id = fx.import_contract_part(
                session, parts_root=tmp_path / "parts", export_root=tmp_path / "export-c"
            )
            ref = ContractPartRef(type="prompt-set", name="support-tickets", version="3")
            pack = SimpleNamespace(
                part_records=lambda: [part_reference_record(SlotKind.PROMPT_SET, ref, pack=PACK)]
            )
            block = run_definition._live_parts(session, _definition(), pack)
        assert [p["part_id"] for p in block["parts"]] == [part_id]

    def test_the_worker_resolves_a_pack_through_validations_function(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The recorded pack elements have no part id; the worker must re-resolve the pack
        through ``run_definition.resolve_run_parts``, once, with this session and definition.
        """
        calls: list[tuple[Any, Any]] = []

        def resolve_run_parts(session: Any, definition: Any) -> dict[str, Any]:
            calls.append((session, definition))
            return {"source": "pack", "parts": [{"kind": "corpus", "part_id": "part-adf"}]}

        monkeypatch.setattr(run_definition, "resolve_run_parts", resolve_run_parts)
        seen: list[Any] = []

        class Source:
            def preflight(self, spec: Any) -> None:
                seen.append(spec)

        from training import signals

        monkeypatch.setattr(signals.registry, "get", lambda name: lambda context: Source())
        definition = _definition(pack=SimpleNamespace(pack_id=PACK.pack_id, version="2"))
        recorded = {"parts": {"source": "pack", "parts": [{"kind": "corpus", "external": {}}]}}
        session = object()
        run_driver._resolve_source(
            definition, run_id="r", session=session, emit=None, log_root=None, resolved=recorded
        )
        assert calls == [(session, definition)]
        assert [(p.kind, p.part_id) for p in seen[0].parts] == [("corpus", "part-adf")]


class TestARefusalSurvivesCelerysPickle:
    def test_a_refusal_round_trips_with_its_code_message_and_details(self) -> None:
        original = refuse("signal_source_no_part", "Name a corpus part.", source="corpus")
        copy = pickle.loads(pickle.dumps(original))
        assert type(copy) is Refusal
        assert (copy.code, copy.message, copy.details) == (
            "signal_source_no_part",
            "Name a corpus part.",
            {"source": "corpus"},
        )
        assert str(copy) == str(original)

    def test_a_subclass_with_its_own_constructor_round_trips(self) -> None:
        original = PackRefusal("pack_incomplete", "Fill the slot.", missing_slots=["corpus"])
        copy = pickle.loads(pickle.dumps(original))
        assert type(copy) is PackRefusal
        assert copy.code == "pack_incomplete" and copy.details == original.details


class TestARefusalAtRunStartFailsTheRunAtOnce:
    def test_the_row_is_failed_with_the_refusals_own_code(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Not left ``running`` for the janitor to call ``worker_lost`` (951 s, live)."""
        import sqlalchemy as sa

        from tests.support import jobs
        from workers.run_record import RUNS

        def refusing_source(*args: Any, **kwargs: Any) -> Any:
            raise refuse("signal_source_no_part", "Source 'corpus' needs a corpus part.")

        monkeypatch.setattr(run_driver, "_resolve_source", refusing_source)
        definition = {
            "run_id": "run-start",
            "model_source": {"mode": "load", "path": "/data/checkpoints/base"},
            "run_type": "change",
            "run_configuration": {
                "learning_rate": 1e-5,
                "warmup_steps": 2,
                "batch_size": 2,
                "gradient_accumulation": 1,
            },
            "signal_source": {"source": "corpus"},
            "parts": [{"part_id": "part-1", "kind": "corpus"}],
            "cadences": {"test_every": 2, "retention_every": 1, "save_every": 10},
            "stop_conditions": [{"condition": "step_count", "config": {"total": 1}}],
            "domain": "legal",
            "gpu_request": "auto",
        }
        engine = jobs.memory_engine()
        with jobs.session_for(engine) as session:
            jobs.insert_run(
                session,
                "run-start",
                status="pending",
                definition_submitted=definition,
                definition_resolved={"domain": "legal", "seed": 1},
                definition_sha256="c" * 64,
            )
            session.commit()
            with pytest.raises(Refusal):
                run_driver.drive_recorded_run("run-start", session=session, log_root=tmp_path)
        with jobs.session_for(engine) as session:
            row = session.execute(
                sa.select(RUNS.c.status, RUNS.c.failure_code).where(RUNS.c.id == "run-start")
            ).one()
        assert tuple(row) == ("failed", "signal_source_no_part")
