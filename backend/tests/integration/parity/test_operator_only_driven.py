"""``OPERATOR_ONLY`` exemptions are driven, not read (ENH-014 PW0 FR-12; Q-B2 a; BR-2).

Each ``OPERATOR_ONLY`` record in ``tests/support/parity/records.py`` is sent through the live app
on a migrated database, with ``X-Miforge-Agent`` and the record's minimal body. It must answer 403
with the recorded code, never call the record's service function (a spy replaces it), and change
no row of any table (a digest of every row). The same request WITHOUT the header must reach the
spy (or, where the handler calls no service, change the database): that is what proves the spy is
on the path the route takes, so an agent's "not called" means something.
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from tests.support.parity import guard
from tests.support.parity.records import EXEMPTIONS, Exemption

AGENT = {"X-Miforge-Agent": "agent:parity-guard"}
OPERATOR_ONLY = sorted(
    (r for r in EXEMPTIONS if r.kind == "OPERATOR_ONLY"), key=lambda r: (r.path, r.method)
)


@dataclass
class World:
    client: TestClient
    engine: Any


def digest(engine: Any) -> str:
    """sha256 over every row of every table, in a stable order."""
    h = hashlib.sha256()
    with engine.connect() as conn:
        for table in sorted(sa.inspect(engine).get_table_names()):
            rows = conn.execute(sa.text(f'SELECT * FROM "{table}"')).fetchall()
            h.update(table.encode())
            for row in sorted(repr(tuple(r)) for r in rows):
                h.update(row.encode())
    return h.hexdigest()


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    from api.app import create_app
    from api.deps import session_dependency
    from tests.integration.wsp.wsp_db import NOW, insert
    from tests.support.db import migrated_engine, session_for
    from tests.support.jobs import insert_run
    from tests.support.mcp_gate_probe import WSP_LEDGER_ENDPOINT

    for name in ("CHECKPOINT_ROOT", "TRAINER_STATE_ROOT", "PARTS_ROOT", "PACKS_ROOT", "HF_HOME"):
        (tmp_path / name).mkdir()
        monkeypatch.setenv(name, str(tmp_path / name))
    engine = migrated_engine(tmp_path / "db")
    with session_for(engine) as session:
        insert_run(session, "run-archived", status="completed")
    with engine.begin() as conn:
        insert(
            conn, "mf_wsp_endpoints", **{**WSP_LEDGER_ENDPOINT, "id": "ep-parity"}, created_at=NOW
        )
    app = create_app()

    def override() -> Iterator[Any]:
        with session_for(engine) as session:
            yield session

    app.dependency_overrides[session_dependency] = override
    yield World(TestClient(app, raise_server_exceptions=False), engine)
    app.dependency_overrides.clear()
    engine.dispose()


def _url(record: Exemption) -> str:
    template = guard.served()[(record.method, record.path)]["template"]
    return template.format(**record.backing["path_values"])


def _spy(record: Exemption, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    calls: list[Any] = []
    service = record.backing["service"]
    if service is None:
        return calls
    module_name, _, attr = service.partition(":")
    module = importlib.import_module(module_name)
    assert hasattr(module, attr), f"{service} does not exist: the spy would replace nothing"

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        raise RuntimeError("parity spy: the service was reached")

    monkeypatch.setattr(module, attr, spy)
    return calls


def _send(world: World, record: Exemption, headers: dict[str, str]) -> Any:
    kwargs: dict[str, Any] = {"headers": headers}
    if record.backing["body"] is not None:
        kwargs["json"] = record.backing["body"]
    return world.client.request(record.method, _url(record), **kwargs)


def test_there_are_operator_only_records() -> None:
    # Nine since ENH014-PW4-G2G3 gated the two single-item purges instead.
    assert len(OPERATOR_ONLY) >= 9, "cannot see: fewer than nine OPERATOR_ONLY records"


@pytest.mark.parametrize("record", OPERATOR_ONLY, ids=lambda r: f"{r.method} {r.path}")
def test_an_agent_is_refused_and_nothing_runs(
    record: Exemption, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy(record, monkeypatch)
    before = digest(world.engine)
    response = _send(world, record, AGENT)
    assert response.status_code == 403, response.text
    assert response.json()["error"]["code"] == record.backing["code"], response.text
    assert calls == [], f"{record.backing['service']} ran for an agent"
    assert digest(world.engine) == before, "an agent's refused request changed a row"


@pytest.mark.parametrize("record", OPERATOR_ONLY, ids=lambda r: f"{r.method} {r.path}")
def test_the_operator_reaches_the_service(
    record: Exemption, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The positive control: the spy is on the route's own path."""
    calls = _spy(record, monkeypatch)
    before = digest(world.engine)
    response = _send(world, record, {})
    if record.backing["service"] is None:
        assert response.status_code < 300, response.text
        assert digest(world.engine) != before, "the operator's request changed nothing"
    else:
        assert len(calls) == 1, (response.status_code, response.text)
