"""The save-base service (024 11.2 option A): one writer, one indexer, idempotent by digest."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from core.errors import Refusal
from services.checkpoints import manifest, save_base
from services.checkpoints.paths import checkpoint_dir
from tests.support.checkpoints import TinyModel, TinyTokenizer
from tests.support.db import migrated_engine

DIGEST = "c" * 64


def _record(**over: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "source_path": "/data/checkpoints/llama-3.1-8b-instruct-base-0e9e39f2",
        "source_repo": None,
        "source_revision_resolved": None,
        "parent": None,
        "starting_weights_sha256": DIGEST,
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
    }
    values.update(over)
    return SimpleNamespace(**values)


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    from training import tasks

    calls: list[Any] = []
    holder = {"record": _record()}

    def acquire(spec: Any) -> Any:
        calls.append(spec)
        return SimpleNamespace(
            module=TinyModel(), tokenizer=TinyTokenizer(), record=holder["record"]
        )

    monkeypatch.setattr(tasks, "acquire_on_host", acquire)
    # The digest-before-load shortcut needs real shards; these cases decide from the record.
    monkeypatch.setattr(save_base, "peek_source", lambda spec: None)
    engine = migrated_engine(tmp_path / "db")
    session = Session(engine)
    yield {
        "root": tmp_path / "ck",
        "session": session,
        "engine": engine,
        "calls": calls,
        "holder": holder,
    }
    # Closed, or a session left idle in a transaction (a read after commit autobegins one)
    # holds its locks on PostgreSQL and the next test's migration reset times out (CI
    # 2026-12-25, shard 3: MigrationLockTimeoutError in every later test).
    _close(session, engine)


def _close(session: Session, engine: Any) -> None:
    session.rollback()
    session.close()
    engine.dispose()


def _save(rig: dict[str, Any], **kw: Any) -> dict[str, Any]:
    args = {"path": "/data/checkpoints/llama-3.1-8b-instruct-base-0e9e39f2", "repo": None}
    args.update(kw)
    return save_base.save(rig["session"], revision=None, root=rig["root"], **args)


def test_import_id_is_slug_plus_digest_and_fits_64() -> None:
    iid = save_base.import_id_for("/data/checkpoints/Llama-3.1-8B_Instruct/", DIGEST)
    assert iid == "import-llama-3-1-8b-instruct-cccccccccccc"
    assert len(save_base.import_id_for("/x/" + "a" * 200, DIGEST)) <= 64


@pytest.mark.parametrize(
    ("path", "repo", "revision"),
    [(None, None, None), ("/a", "o/r", None), ("/a", None, "main")],
)
def test_spec_refuses_ambiguous_sources(path: Any, repo: Any, revision: Any) -> None:
    with pytest.raises(Refusal, match="save_base_source_ambiguous"):
        save_base.spec_for(path=path, repo=repo, revision=revision)


def test_save_writes_a_root_checkpoint_recording_its_source_and_indexes_it(rig: dict) -> None:
    out = _save(rig)
    dest = checkpoint_dir(out["run_id"], 0, root=rig["root"])
    doc = manifest.read(dest)
    assert doc["parent"] is None and doc["step"] == 0 and doc["signal_source"] is None
    assert doc["imported_from"] == {
        "source_kind": "local_directory",
        "source": "/data/checkpoints/llama-3.1-8b-instruct-base-0e9e39f2",
        "revision": None,
        "source_weights_sha256": DIGEST,
    }
    assert out["already_saved"] is False and len(rig["calls"]) == 1
    with rig["engine"].connect() as conn:
        rows = conn.execute(sa.text("SELECT run_id, step, imported_from FROM mf_checkpoints")).all()
    assert [(r[0], r[1]) for r in rows] == [(out["run_id"], 0)]
    assert rows[0][2] is not None


def test_saving_the_same_bytes_twice_is_idempotent(rig: dict) -> None:
    first = _save(rig)
    second = _save(rig)
    assert second["already_saved"] is True and second["checkpoint"] == first["checkpoint"]
    with rig["engine"].connect() as conn:
        assert conn.execute(sa.text("SELECT count(*) FROM mf_checkpoints")).scalar() == 1


def test_different_bytes_from_the_same_directory_make_a_new_checkpoint(rig: dict) -> None:
    first = _save(rig)
    rig["holder"]["record"] = _record(starting_weights_sha256="d" * 64)
    second = _save(rig)
    assert second["run_id"] != first["run_id"]


def test_a_source_that_is_already_a_checkpoint_is_refused_and_nothing_written(rig: dict) -> None:
    rig["holder"]["record"] = _record(parent="run-a/step-000500")
    with pytest.raises(Refusal, match="save_base_already_a_checkpoint"):
        _save(rig)
    assert not rig["root"].exists() or not any(rig["root"].rglob("manifest.json"))


def test_a_hub_source_records_repo_and_resolved_revision(rig: dict) -> None:
    rig["holder"]["record"] = _record(
        source_path=None,
        source_repo="meta-llama/Llama-3.1-8B-Instruct",
        source_revision_resolved="0e9e39f2" * 5,
    )
    out = save_base.save(
        rig["session"],
        path=None,
        repo="meta-llama/Llama-3.1-8B-Instruct",
        revision="main",
        root=rig["root"],
    )
    doc = manifest.read(checkpoint_dir(out["run_id"], 0, root=rig["root"]))
    assert doc["imported_from"]["source_kind"] == "hub"
    assert doc["imported_from"]["revision"] == "0e9e39f2" * 5


# --------------------------------------------------------------- no card (2026-12-25, fix 1)
# Live 2026-12-25 07:38 UTC: two saves of Llama-3.1-8B-Instruct were refused
# model_placement_failed (CUDA OOM: another process held 18 GB). A save copies and hashes
# weights; it must never ask for a card. These cases run the REAL acquirers (only the
# from_pretrained call and the Hub download are doubled) and count the calls to `place`.


class _PlaceSpy:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        raise AssertionError("a save of a base must never place the model onto a card")


@pytest.fixture
def host_rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    from core.config import Settings, reset_settings
    from training.acquisition import hub, local_dir, placement, scratch

    checkpoints = tmp_path / "checkpoints"
    parts = tmp_path / "parts"
    checkpoints.mkdir()
    parts.mkdir()
    settings = Settings(_env_file=None, checkpoint_root=checkpoints, parts_root=parts)  # type: ignore[call-arg]
    monkeypatch.setattr("core.config._settings", settings)
    loads: list[Path] = []

    def load(directory: Path, dtype: str) -> Any:
        loads.append(directory)
        return TinyModel(), TinyTokenizer()

    monkeypatch.setattr(local_dir, "_load_pretrained", load)
    spies = {}
    for module in (local_dir, hub, scratch, placement):
        spy = _PlaceSpy()
        monkeypatch.setattr(module, "place", spy)
        spies[module.__name__] = spy
    engine = migrated_engine(tmp_path / "db")
    session = Session(engine)
    yield {
        "models": checkpoints,
        "root": tmp_path / "out",
        "session": session,
        "engine": engine,
        "loads": loads,
        "spies": spies,
    }
    _close(session, engine)
    reset_settings()


def _no_place(rig: dict[str, Any]) -> None:
    counts = {name: len(spy.calls) for name, spy in rig["spies"].items()}
    assert counts == dict.fromkeys(counts, 0), counts


def test_a_directory_save_loads_in_host_memory_and_never_places(host_rig: dict) -> None:
    from tests.unit.test_acquisition_local_dir import build_model_dir
    from training.acquisition.digest import weights_sha256
    from training.acquisition.local_dir import weight_files

    directory = build_model_dir(host_rig["models"], name="llama-base")
    out = save_base.save(
        host_rig["session"], path=str(directory), repo=None, revision=None, root=host_rig["root"]
    )
    _no_place(host_rig)
    assert host_rig["loads"] == [directory]
    digest = weights_sha256(weight_files(directory), relative_to=directory)
    doc = manifest.read(checkpoint_dir(out["run_id"], 0, root=host_rig["root"]))
    # The recorded meaning is unchanged: the source and the source's own combined digest.
    assert doc["imported_from"] == {
        "source_kind": "local_directory",
        "source": str(directory),
        "revision": None,
        "source_weights_sha256": digest,
    }
    assert out["run_id"] == save_base.import_id_for(str(directory), digest)

    # Again, same bytes: answered from the shards' digest, and the model is NOT loaded again.
    again = save_base.save(
        host_rig["session"], path=str(directory), repo=None, revision=None, root=host_rig["root"]
    )
    assert again["already_saved"] is True and again["checkpoint"] == out["checkpoint"]
    assert len(host_rig["loads"]) == 1
    _no_place(host_rig)


def test_a_hub_save_loads_in_host_memory_and_never_places(
    host_rig: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.test_acquisition_dtype_gate import write_safetensors
    from training.acquisition import hub

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text('{"model_type": "llama"}')
    (snapshot / "tokenizer.json").write_text("{}")
    write_safetensors(snapshot / "model.safetensors", {"w": ("F16", [8, 8])})
    commit = "0e9e39f2" * 5
    monkeypatch.setattr(hub, "resolve_revision", lambda repo, rev, **_: commit)
    monkeypatch.setattr(hub, "download_snapshot", lambda repo, c, **_: snapshot)

    out = save_base.save(
        host_rig["session"],
        path=None,
        repo="meta-llama/Llama-3.1-8B-Instruct",
        revision="main",
        root=host_rig["root"],
    )
    _no_place(host_rig)
    doc = manifest.read(checkpoint_dir(out["run_id"], 0, root=host_rig["root"]))
    assert doc["imported_from"]["source_kind"] == "hub"
    assert doc["imported_from"]["source"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert doc["imported_from"]["revision"] == commit

    # The index now answers "already saved" for that commit, before anything is queued.
    from services.checkpoints import save_base_jobs

    saved = save_base_jobs.saved_checkpoint_for(
        host_rig["session"],
        source_kind="hub",
        source="meta-llama/Llama-3.1-8B-Instruct",
        revision=commit,
    )
    assert saved is not None and saved.name == out["checkpoint"]
    assert (
        save_base_jobs.saved_checkpoint_for(
            host_rig["session"],
            source_kind="hub",
            source="meta-llama/Llama-3.1-8B-Instruct",
            revision="f" * 40,
        )
        is None
    )


def test_the_api_preflight_fetches_metadata_only_even_for_the_operator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The operator's preflight used to fetch the whole snapshot inside the HTTP request: 16 GB,
    a proxy timeout (HTTP 524), a retry, two saves (2026-12-25)."""
    from services import hub_access
    from training import acquisition

    seen: list[str] = []

    class Acquirer:
        def preflight(self, spec: Any, *, token: Any, fetch: str) -> Any:
            seen.append(fetch)
            return spec.model_copy(update={"revision_resolved": "a" * 40, "param_count": 3})

    monkeypatch.setattr(hub_access, "hub_token", lambda: None)  # the operator
    monkeypatch.setattr(acquisition, "resolve", lambda spec: Acquirer())
    out = save_base.preflight(path=None, repo="org/model", revision="main")
    assert seen == ["metadata"]
    assert out["revision_resolved"] == "a" * 40


# ---------------------------------------------- one in-flight save per source (fix 3)


def _checked(source: str = "/models/base", **over: Any) -> dict[str, Any]:
    values = {
        "source_kind": "local_directory",
        "source": source,
        "revision_requested": None,
        "revision_resolved": None,
        "param_count": 1,
        "hub_access": None,
    }
    values.update(over)
    return values


def test_a_second_request_while_one_is_in_flight_returns_the_same_job(rig: dict) -> None:
    from services.checkpoints import save_base_jobs

    sent: list[Any] = []

    def enqueue(*args: Any) -> Any:
        sent.append(args)
        return SimpleNamespace(id=f"t-{len(sent)}")

    first = save_base_jobs.request(
        rig["session"], _checked(), path="/models/base", repo=None, revision=None, enqueue=enqueue
    )
    second = save_base_jobs.request(
        rig["session"], _checked(), path="/models/base", repo=None, revision=None, enqueue=enqueue
    )
    assert first["deduplicated"] is False and second["deduplicated"] is True
    assert second["job_id"] == first["job_id"] and len(sent) == 1
    assert sent[0][-1] == first["job_id"]

    # Running is still in flight; once it ends, a new save of the source is queued.
    save_base_jobs.mark_running(rig["session"], first["job_id"])
    rig["session"].commit()
    third = save_base_jobs.request(
        rig["session"], _checked(), path="/models/base", repo=None, revision=None, enqueue=enqueue
    )
    assert third["job_id"] == first["job_id"] and len(sent) == 1
    save_base_jobs.mark_failed(rig["session"], first["job_id"], RuntimeError("boom"))
    rig["session"].commit()
    fourth = save_base_jobs.request(
        rig["session"], _checked(), path="/models/base", repo=None, revision=None, enqueue=enqueue
    )
    assert fourth["job_id"] != first["job_id"] and len(sent) == 2

    # A different source is its own save.
    other = save_base_jobs.request(
        rig["session"],
        _checked("/models/other"),
        path="/models/other",
        repo=None,
        revision=None,
        enqueue=enqueue,
    )
    assert other["deduplicated"] is False and len(sent) == 3


def test_the_in_flight_index_itself_refuses_a_second_row(rig: dict) -> None:
    """The dedupe is the database's, not a read-then-write a concurrent request can slip past."""
    from datetime import UTC, datetime

    from sqlalchemy.exc import IntegrityError

    from models.save_base_job import SaveBaseJob

    now = datetime.now(UTC)
    row = {
        "dedupe_key": "k" * 64,
        "source_kind": "hub",
        "source": "o/r",
        "status": "queued",
        "created_at": now,
        "updated_at": now,
    }
    rig["session"].add(SaveBaseJob(id="sbj_a", **row))
    rig["session"].commit()
    rig["session"].add(SaveBaseJob(id="sbj_b", **{**row, "status": "running"}))
    with pytest.raises(IntegrityError):
        rig["session"].commit()
    rig["session"].rollback()
    rig["session"].add(SaveBaseJob(id="sbj_c", **{**row, "status": "failed"}))
    rig["session"].commit()


def test_a_hub_commit_already_saved_is_answered_and_nothing_is_queued(
    rig: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    from services.checkpoints import save_base_jobs

    saved = SimpleNamespace(name="import-x-ccc/step-000000", run_id="import-x-ccc")
    monkeypatch.setattr(save_base_jobs, "saved_checkpoint_for", lambda *a, **k: saved)
    sent: list[Any] = []
    out = save_base_jobs.request(
        rig["session"],
        _checked("o/r", source_kind="hub", revision_resolved="c" * 40),
        path=None,
        repo="o/r",
        revision=None,
        enqueue=lambda *a: sent.append(a),
    )
    assert out["already_saved"] is True and out["queued"] is False and sent == []
    assert out["checkpoint"] == saved.name


def test_an_abandoned_in_flight_save_no_longer_blocks(rig: dict) -> None:
    from datetime import UTC, datetime

    from models.save_base_job import SaveBaseJob
    from services.checkpoints import save_base_jobs

    sent: list[Any] = []
    first = save_base_jobs.request(
        rig["session"],
        _checked(),
        path="/models/base",
        repo=None,
        revision=None,
        enqueue=lambda *a: sent.append(a),
    )
    job = rig["session"].get(SaveBaseJob, first["job_id"])
    job.updated_at = datetime.now(UTC) - save_base_jobs.ABANDONED_AFTER * 2
    rig["session"].commit()
    second = save_base_jobs.request(
        rig["session"],
        _checked(),
        path="/models/base",
        repo=None,
        revision=None,
        enqueue=lambda *a: sent.append(a),
    )
    assert second["job_id"] != first["job_id"] and len(sent) == 2
    rig["session"].refresh(job)
    assert job.status == "failed" and job.error_code == save_base_jobs.ABANDONED_CODE


# ------------------------------------------------- the worker records the outcome (fix 2)


def _worker_rig(rig: dict, monkeypatch: pytest.MonkeyPatch) -> Any:
    from contextlib import contextmanager

    from services.checkpoints import save_base_jobs

    @contextmanager
    def scope() -> Any:
        session = Session(rig["engine"])
        try:
            yield session
            session.commit()
        except BaseException:
            session.rollback()
            raise
        finally:
            session.close()

    monkeypatch.setattr("db.session.session_scope", scope)
    job = save_base_jobs.request(
        rig["session"],
        _checked(),
        path="/models/base",
        repo=None,
        revision=None,
        enqueue=lambda *a: SimpleNamespace(id="t-1"),
    )
    return job["job_id"]


def _status(rig: dict, job_id: str) -> Any:
    from models.save_base_job import SaveBaseJob

    with Session(rig["engine"]) as session:
        return session.get(SaveBaseJob, job_id)


def test_the_worker_records_a_failure_with_its_reason(
    rig: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core.errors import refuse
    from workers import save_base_tasks

    job_id = _worker_rig(rig, monkeypatch)

    def fails(session: Any, **kw: Any) -> Any:
        raise refuse("model_placement_failed", "CUDA out of memory; another process held 18 GB.")

    monkeypatch.setattr(save_base, "save", fails)
    with pytest.raises(Refusal):
        save_base_tasks.save_base_checkpoint.run("/models/base", None, None, None, job_id)
    row = _status(rig, job_id)
    assert row.status == "failed" and row.error_code == "model_placement_failed"
    assert "18 GB" in row.error_message


def test_the_worker_records_success_with_the_checkpoint(
    rig: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    from workers import save_base_tasks

    job_id = _worker_rig(rig, monkeypatch)
    seen: list[str] = []

    def saves(session: Any, **kw: Any) -> Any:
        seen.append(_status(rig, job_id).status)
        return {
            "checkpoint": "import-b-ccc/step-000000",
            "run_id": "import-b-ccc",
            "already_saved": False,
        }

    monkeypatch.setattr(save_base, "save", saves)
    save_base_tasks.save_base_checkpoint.run("/models/base", None, None, None, job_id)
    assert seen == ["running"]
    row = _status(rig, job_id)
    assert row.status == "succeeded" and row.checkpoint == "import-b-ccc/step-000000"
    assert row.already_saved is False
