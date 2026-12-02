"""PW0 FR-14: a ``COVERED`` record proves its twins (ENH014-PW4-G2G3; train PW4 review).

A ``COVERED`` record says the UI reaches a route's effect through twin routes, because every one
of them calls the same service function. That is a claim about wiring, so it is driven: each
route of the record (its own and each twin) is called once over the live app, with the named
function replaced by a recorder **everywhere it is bound** (a name imported into another module
is a separate binding, and patching only the defining module would record nothing while the
route still ran the original). Each route must call it **exactly once**, and the calls must agree
on the argument the record names (the definition indexed, the selector configuration resolved,
the item purged): a route that reached a different function, or the same one on other input, is
red.

Every ``COVERED`` record must have a driver for each of its routes here; a record without one is
red too, so a new record cannot pass on its reason alone.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from packs import transfer
from packs.slots import SlotKind
from providers.fakes import FakeProvider
from tests.integration.answers.test_packs_drafts_answer import RULE, _draft, provider  # noqa: F401
from tests.support import pack_fixtures as fx
from tests.support.approval_world import World, world  # noqa: F401
from tests.support.parity.records import EXEMPTIONS, Exemption

COVERED = [r for r in EXEMPTIONS if r.kind == "COVERED"]

#: A driver makes exactly one request of its route (after any setup it needs, which runs before
#: the recorder counts) and returns ``(setup, request)``: the recorder is reset between them.
Driver = Callable[[World], tuple[Callable[[], None], Callable[[], Any]]]


_DRAFTS: dict[int, str] = {}


def _shared_draft(w: World) -> str:
    """One complete draft per world: its parts are imported once (a second import of the same
    part collides), and the dry-run and the scored panel only read it."""
    if id(w) not in _DRAFTS:
        _DRAFTS[id(w)] = _draft(w)
    return _DRAFTS[id(w)]


def _create_pack(w: World) -> tuple[Callable[[], None], Callable[[], Any]]:
    body = {"name": "cov-create", "version": "1", "domain": "d", "slots": fx.valid_slots()}
    return (lambda: None), lambda: w.client.post("/api/v1/packs", json=body)


def _commit_draft(w: World) -> tuple[Callable[[], None], Callable[[], Any]]:
    held: dict[str, str] = {}

    def setup() -> None:
        held["id"] = _draft(w)

    return setup, lambda: w.client.post(f"/api/v1/pack-drafts/{held['id']}/commit")


def _import_pack(w: World) -> tuple[Callable[[], None], Callable[[], Any]]:
    import json

    document = json.loads(
        transfer.export_bytes(fx.definition(name="cov-import", slots=fx.valid_slots()))
    )
    return (lambda: None), lambda: w.client.post("/api/v1/packs/import", json=document)


def _evaluate(w: World) -> tuple[Callable[[], None], Callable[[], Any]]:
    items = [{"completion": text, "prompt": "p"} for text in ("long enough", "no")]
    body = {"config": RULE, "items": items}
    return (lambda: None), lambda: w.client.post("/api/v1/selectors/evaluate", json=body)


def _dry_run(w: World) -> tuple[Callable[[], None], Callable[[], Any]]:
    held: dict[str, str] = {}

    def setup() -> None:
        held["id"] = _shared_draft(w)

    return setup, lambda: w.client.post(
        f"/api/v1/pack-drafts/{held['id']}/dry-run", json={"config": RULE}
    )


def _score(w: World) -> tuple[Callable[[], None], Callable[[], Any]]:
    held: dict[str, str] = {}

    def setup() -> None:
        held["id"] = _shared_draft(w)

    slot = SlotKind.RETENTION_SET.value
    return setup, lambda: w.client.post(
        f"/api/v1/pack-drafts/{held['id']}/samples/{slot}/score",
        json={"config": RULE, "floor": 0.6},
    )


#: The item id each purge driver seeded, by world and route: what the call must name.
_PURGED: dict[tuple[int, str], str] = {}


def _archived_run(w: World, run_id: str) -> None:
    import sqlalchemy as sa

    from tests.support.jobs import insert_run
    from workers.run_record import RUNS

    with w.session() as session:
        insert_run(session, run_id, status="completed")
        session.execute(
            sa.update(RUNS).where(RUNS.c.id == run_id).values(archived_at=sa.func.now())
        )
        session.commit()


def _archived_part(w: World, name: str) -> str:
    from services.parts import acquire
    from tests.support import part_fixtures

    manifest, bodies = part_fixtures.miforge_set_manifest(reference=("prompt-set", name, "1"))
    directory = part_fixtures.write_export(w.root / f"export-{name}", manifest, bodies)
    with w.session() as session:
        part_id = str(acquire.from_dir(session, directory, parts_root=w.root / "parts").part_id)
    assert w.client.post(f"/api/v1/parts/{part_id}/archive").status_code == 200
    return part_id


def _purge_run_one(w: World) -> tuple[Callable[[], None], Callable[[], Any]]:
    def setup() -> None:
        _archived_run(w, "cov-one")
        _PURGED[(id(w), "run")] = "cov-one"

    return setup, lambda: w.client.post("/api/v1/runs/cov-one/purge")


def _purge_runs(w: World) -> tuple[Callable[[], None], Callable[[], Any]]:
    def setup() -> None:
        _archived_run(w, "cov-many")
        _PURGED[(id(w), "run")] = "cov-many"

    return setup, lambda: w.client.post("/api/v1/runs/purge", json={"ids": ["cov-many"]})


def _purge_part_one(w: World) -> tuple[Callable[[], None], Callable[[], Any]]:
    held: dict[str, str] = {}

    def setup() -> None:
        held["id"] = _archived_part(w, "cov-one")
        _PURGED[(id(w), "part")] = held["id"]

    return setup, lambda: w.client.post(f"/api/v1/parts/{held['id']}/purge")


def _purge_parts(w: World) -> tuple[Callable[[], None], Callable[[], Any]]:
    held: dict[str, str] = {}

    def setup() -> None:
        held["id"] = _archived_part(w, "cov-many")
        _PURGED[(id(w), "part")] = held["id"]

    return setup, lambda: w.client.post("/api/v1/parts/purge", json={"ids": [held["id"]]})


DRIVERS: dict[tuple[str, str], Driver] = {
    ("POST", "/api/v1/runs/{}/purge"): _purge_run_one,
    ("POST", "/api/v1/runs/purge"): _purge_runs,
    ("POST", "/api/v1/parts/{}/purge"): _purge_part_one,
    ("POST", "/api/v1/parts/purge"): _purge_parts,
    ("POST", "/api/v1/packs"): _create_pack,
    ("POST", "/api/v1/pack-drafts/{}/commit"): _commit_draft,
    ("POST", "/api/v1/packs/import"): _import_pack,
    ("POST", "/api/v1/selectors/evaluate"): _evaluate,
    ("POST", "/api/v1/pack-drafts/{}/dry-run"): _dry_run,
    ("POST", "/api/v1/pack-drafts/{}/samples/{}/score"): _score,
}


def _agreeing_argument(
    service: str, args: tuple[Any, ...], kwargs: dict[str, Any], w: World
) -> Any:
    """What the calls of one record must agree on, per service."""
    if service in ("services.purge.service:purge_run", "services.purge.service:purge_part"):
        kind = "run" if service.endswith("purge_run") else "part"
        item = args[1] if len(args) > 1 else kwargs.get("run_id", kwargs.get("part_id"))
        # Each route purges the item it was asked to (each driver seeds its own).
        return item == _PURGED[(id(w), kind)]
    if service == "packs.registry:index":
        definition = args[1] if len(args) > 1 else kwargs["definition"]
        # Each route indexes the pack version it made; the kind of object is what must agree
        # (a twin that indexed a row, a dict or nothing reaches a different path).
        return type(definition).__name__
    if service == "services.selectors.service:evaluate":
        resolved = args[1] if len(args) > 1 else kwargs["resolved"]
        return resolved.config_sha256  # the same RULE everywhere: the same resolved selector
    raise AssertionError(f"no agreeing argument is defined for {service}; add one")


@contextmanager
def _recorder(service: str) -> Iterator[list[tuple[tuple[Any, ...], dict[str, Any]]]]:
    """Replace ``service`` in every loaded module that binds it, recording each call."""
    import importlib

    module_name, _, name = service.partition(":")
    original = getattr(importlib.import_module(module_name), name)
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def recording(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    patched: list[tuple[Any, str]] = []
    for module in list(sys.modules.values()):
        try:
            namespace = vars(module)
        except TypeError:
            continue
        for attr, value in list(namespace.items()):
            if value is original:
                setattr(module, attr, recording)
                patched.append((module, attr))
    assert patched, f"{service} is bound nowhere: the recorder would see nothing"
    try:
        yield calls
    finally:
        for module, attr in patched:
            setattr(module, attr, original)


def _routes(record: Exemption) -> list[tuple[str, str]]:
    return [(record.method, record.path), *(tuple(t) for t in record.backing["twin"])]


def test_there_are_covered_records_and_each_route_has_a_driver() -> None:
    assert len(COVERED) >= 2, "no COVERED record: FR-14's proof sees nothing"
    missing = [
        f"{r.method} {r.path}: {route}"
        for r in COVERED
        for route in _routes(r)
        if route not in DRIVERS
    ]
    assert not missing, f"COVERED routes with no driver: {missing}"


@pytest.mark.parametrize("record", COVERED, ids=[f"{r.method} {r.path}" for r in COVERED])
def test_each_route_of_a_covered_record_calls_its_service_once_with_agreeing_input(
    record: Exemption,
    world: World,  # noqa: F811
    provider: FakeProvider,  # noqa: F811
) -> None:
    service = str(record.backing["service"])
    seen: dict[tuple[str, str], Any] = {}
    for route in _routes(record):
        setup, request = DRIVERS[route](world)
        setup()
        with _recorder(service) as calls:
            response = request()
        assert response.status_code < 300, (route, response.status_code, response.text)
        assert len(calls) == 1, f"{route} called {service} {len(calls)} times, not once"
        args, kwargs = calls[0]
        seen[route] = _agreeing_argument(service, args, kwargs, world)
    assert len(set(map(repr, seen.values()))) == 1, f"the routes disagree: {seen}"
