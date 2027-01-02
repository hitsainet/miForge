"""The re-run list (FR-028.29; FTDD sections 5 and 6; IC-5).

Rows written before feature 028 (``math_fix_version`` null) that each rule R1-R8 selects appear
with their ids, finding ids and action; a row written after (labelled) never appears, whatever it
would otherwise match. The writers are driven for real where they are cheap (the merge record,
the checkpoint index's upsert and rebuild), so skipping one writer's stamp turns this file red.
The route is read through the mounted app and the tool through the live MCP registry.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from core.thresholds import MATH_FIX_VERSION
from models.adapter import Adapter
from models.checkpoint import Checkpoint
from models.run import Run
from services import rerun_list as service
from tests.integration.wsp.wsp_db import bundle_row, candidate_row, insert, run_row
from tests.support import db as support
from training.runtypes.tables import MERGES

NOW = dt.datetime(2026, 12, 16, 12, 0, tzinfo=dt.UTC)
HEX = "b" * 64


def _definition(
    *,
    mode: str = "load",
    config: dict[str, Any] | None = None,
    warmup: int = 0,
    accumulation: int = 1,
    source: str = "reward",
    adapter: dict[str, Any] | None = None,
    parts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    model_source: dict[str, Any] = {"mode": mode}
    if config is not None:
        model_source["config"] = config
    body: dict[str, Any] = {
        "model_source": model_source,
        "run_configuration": {
            "learning_rate": 1e-5,
            "warmup_steps": warmup,
            "batch_size": 1,
            "gradient_accumulation": accumulation,
        },
        "signal_source": {"source": source},
    }
    if adapter is not None:
        body["adapter"] = adapter
    if parts is not None:
        body["parts"] = parts
    return body


def _run(
    session: Session,
    run_id: str,
    run_type: str,
    definition: dict[str, Any],
    *,
    version: str | None = None,
    stop_reason: str | None = None,
) -> None:
    session.add(
        Run(
            id=run_id,
            status="completed" if stop_reason else "pending",
            run_type=run_type,
            definition_resolved=definition,
            stop_reason=stop_reason,
            finished_at=NOW if stop_reason else None,
            math_fix_version=version,
        )
    )
    session.flush()


def _checkpoint(session: Session, name: str, run_id: str, *, version: str | None = None) -> None:
    session.add(
        Checkpoint(
            name=name,
            run_id=run_id,
            step=10,
            domain_state="asserted_null",
            signal_source="reward",
            base_model="base",
            weights_sha256=HEX,
            manifest_sha256=HEX,
            path=name,
            created_at=NOW,
            math_fix_version=version,
        )
    )
    session.flush()


def _adapter(session: Session, name: str, run_id: str, *, version: str | None = None) -> None:
    session.add(
        Adapter(
            name=name,
            run_id=run_id,
            step=10,
            base_name="base",
            weights_sha256=HEX,
            manifest_sha256=HEX,
            path=name,
            created_at=NOW,
            math_fix_version=version,
        )
    )
    session.flush()


def _merge(session: Session, base: str, *, version: str | None = None) -> int:
    result: Any = session.execute(
        sa.insert(MERGES).values(
            adapter_name="m:pre-adapter:adapter-10",
            adapter_step=10,
            adapter_manifest_sha256=HEX,
            base_checkpoint_name=base,
            result_checkpoint_name=None,
            outcome="interrupted",
            refusal_code=None,
            created_at=NOW,
            math_fix_version=version,
        )
    )
    return int(result.inserted_primary_key[0])


def _verdict(session: Session, verdict_id: str, candidate: str, version: str | None) -> None:
    insert(
        session.connection(),
        "mf_wsp_verdicts",
        verdict_id=verdict_id,
        candidate_id=candidate,
        request_sha256=verdict_id.ljust(64, "0"),
        value="improved",
        document="{}",
        snapshot=b"",
        run_sha256=HEX,
        scorer_owner="miworkbench",
        created_at=NOW,
        math_fix_version=version,
    )


@pytest.fixture()
def engine(tmp_path: Path) -> Iterator[sa.Engine]:
    engine = support.migrated_engine(tmp_path)
    yield engine
    engine.dispose()


@pytest.fixture()
def seeded(engine: sa.Engine) -> dict[str, Any]:
    """One pre-028 row per rule, and a labelled twin of each that matches every rule."""
    every_trigger = _definition(
        warmup=10, accumulation=2, source="corpus", parts=[{"columns": {"messages": "chat"}}]
    )
    ids: dict[str, Any] = {}
    with Session(engine) as session:
        # A change run carrying an adapter block with dropout: R4 reads the run type from the
        # registry and must not list it (028 CI fix control C3).
        _run(
            session,
            "pre-load",
            "change",
            {**every_trigger, "adapter": {"dropout": 0.1}},
            stop_reason="retention_floor",
        )
        _run(session, "pre-adapter", "adapter", _definition(adapter={"dropout": 0.1}))
        _run(session, "pre-create-fp32", "create", _definition(mode="create", config={}))
        _run(
            session,
            "pre-create-bf16",
            "create",
            _definition(mode="create", config={"torch_dtype": "bfloat16"}),
        )
        _run(session, "pre-quiet", "change", _definition())
        for name in ("post-load", "post-adapter"):
            _run(
                session,
                name,
                "adapter" if name == "post-adapter" else "change",
                {**every_trigger, "adapter": {"dropout": 0.1}},
                version=MATH_FIX_VERSION,
                stop_reason="retention_floor",
            )
        _checkpoint(session, "m:pre-load:10", "pre-load")
        _checkpoint(session, "m:pre-create-fp32:10", "pre-create-fp32")
        _checkpoint(session, "m:pre-create-bf16:10", "pre-create-bf16")
        _checkpoint(session, "m:post-load:10", "post-load", version=MATH_FIX_VERSION)
        _adapter(session, "m:pre-adapter:adapter-10", "pre-adapter")
        _adapter(session, "m:post-adapter:adapter-10", "post-adapter", version=MATH_FIX_VERSION)
        ids["merge"] = _merge(session, "m:pre-load:10")
        ids["merge_post"] = _merge(session, "m:pre-load:10", version=MATH_FIX_VERSION)
        conn = session.connection()
        bundle_row(conn)
        run_row(conn)
        candidate_row(conn, "wsp_000000000001", "wspc_000000000001")
        _verdict(session, "v-pre", "wspc_000000000001", None)
        _verdict(session, "v-post", "wspc_000000000001", MATH_FIX_VERSION)
        session.commit()
    return ids


def _listed(engine: sa.Engine, **kwargs: Any) -> dict[str, Any]:
    with Session(engine) as session:
        return service.rerun_list(session, **kwargs)


def _rules(answer: dict[str, Any]) -> dict[tuple[str, str], list[tuple[str, list[str], str]]]:
    return {
        (item["kind"], item["id"]): [
            (hit["rule"], hit["finding_ids"], hit["action"]) for hit in item["rules"]
        ]
        for item in answer["items"]
    }


def test_each_rule_lists_its_pre_fix_row_with_ids_and_action(
    engine: sa.Engine, seeded: dict[str, Any]
) -> None:
    answer = _listed(engine, limit=500)
    assert _rules(answer) == {
        ("run", "pre-adapter"): [("R4", ["N-09"], "rescore")],
        ("run", "pre-load"): [
            ("R2", ["N-02"], "review"),
            ("R3", ["E16"], "rerun"),
            ("R5", ["F-15"], "review"),
        ],
        ("checkpoint", "m:pre-create-bf16:10"): [("R1", ["N-01"], "rerun")],
        ("checkpoint", "m:pre-load:10"): [("R1", ["N-01"], "rerun")],
        ("adapter", "m:pre-adapter:adapter-10"): [("R8", ["F-17"], "none")],
        ("merge", str(seeded["merge"])): [("R7", ["N-10"], "review")],
        ("verdict", "v-pre"): [("R6", ["F-10"], "none")],
    }
    assert answer["counts"] == {
        "R1": 2, "R2": 1, "R3": 1, "R4": 1, "R5": 1, "R6": 1, "R7": 1, "R8": 1
    }  # fmt: skip
    assert answer["next"] is None
    assert {item["computed_before"] for item in answer["items"]} == {MATH_FIX_VERSION}


def test_no_labelled_row_ever_appears(engine: sa.Engine, seeded: dict[str, Any]) -> None:
    ids = {item["id"] for item in _listed(engine, limit=500)["items"]}
    labelled = {
        "post-load",
        "post-adapter",
        "m:post-load:10",
        "m:post-adapter:adapter-10",
        str(seeded["merge_post"]),
        "v-post",
    }
    assert ids and not ids & labelled


def test_r3_states_the_masking_policy_was_not_recorded(
    engine: sa.Engine, seeded: dict[str, Any]
) -> None:
    """T13: never assume completion_only."""
    item = next(i for i in _listed(engine, kind="run")["items"] if i["id"] == "pre-load")
    reason = next(h["reason"] for h in item["rules"] if h["rule"] == "R3")
    assert "policy not recorded" in reason
    assert "completion_only" not in reason


def test_the_kind_filter_and_the_cursor_page_the_list(
    engine: sa.Engine, seeded: dict[str, Any]
) -> None:
    first = _listed(engine, kind="checkpoint", limit=1)
    assert [i["id"] for i in first["items"]] == ["m:pre-create-bf16:10"]
    second = _listed(engine, kind="checkpoint", limit=1, cursor=first["next"])
    assert [i["id"] for i in second["items"]] == ["m:pre-load:10"]
    assert second["next"] is None
    assert first["counts"]["R8"] == 1  # counts cover every kind, whatever the filter


def test_an_unknown_kind_and_a_foreign_cursor_are_refused(engine: sa.Engine) -> None:
    from core.errors import Refusal

    with pytest.raises(Refusal) as kind:
        _listed(engine, kind="pack")
    assert kind.value.code == "rerun_kind_unknown"
    with pytest.raises(Refusal) as cursor:
        _listed(engine, cursor="not-a-cursor")
    assert cursor.value.code == "rerun_cursor_invalid"


# ----------------------------------------------------------------------------- the writers


def test_the_merge_writer_stamps_the_label(engine: sa.Engine, seeded: dict[str, Any]) -> None:
    from services import merge_record

    with Session(engine) as session:
        row_id = merge_record.record(
            session,
            merge_record.interrupted(
                adapter_name="m:pre-adapter:adapter-10",
                adapter_step=10,
                adapter_manifest_sha256=HEX,
                base_checkpoint_name="m:pre-load:10",
            ),
        )
        session.commit()
        stored = session.execute(
            sa.select(MERGES.c.math_fix_version).where(MERGES.c.id == row_id)
        ).scalar_one()
    assert stored == MATH_FIX_VERSION
    assert str(row_id) not in {i["id"] for i in _listed(engine, kind="merge")["items"]}


def test_the_checkpoint_writers_take_the_runs_label(
    engine: sa.Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The save-time upsert and the rebuild both label a post-028 run's checkpoint, and both
    leave a pre-028 run's checkpoint null (it then appears under R1)."""
    from core.config import reset_settings
    from services import reindex
    from services.checkpoints import index
    from tests.support.checkpoints import saved_checkpoint

    root = tmp_path / "checkpoints"
    root.mkdir()
    monkeypatch.setenv("CHECKPOINT_ROOT", str(root))
    reset_settings()
    with Session(engine) as session:
        _run(session, "run-post", "change", _definition(), version=MATH_FIX_VERSION)
        _run(session, "run-pre", "change", _definition())
        session.commit()
    post = saved_checkpoint(root, run_id="run-post", step=4)
    pre = saved_checkpoint(root, run_id="run-pre", step=4)
    with Session(engine) as session:
        names = [
            index.upsert_from_manifest(session, d.directory, root=root).name for d in (post, pre)
        ]
        session.commit()

    def labels() -> dict[str, str | None]:
        with Session(engine) as session:
            rows = session.execute(sa.select(Checkpoint.name, Checkpoint.math_fix_version)).all()
        return {str(name): version for name, version in rows}

    assert labels() == {names[0]: MATH_FIX_VERSION, names[1]: None}
    listed = {i["id"] for i in _listed(engine, kind="checkpoint")["items"]}
    assert listed == {names[1]}

    with Session(engine) as session:
        session.execute(sa.delete(Checkpoint))
        reindex.reindex(session, root=root)
        session.commit()
    assert labels() == {names[0]: MATH_FIX_VERSION, names[1]: None}
    reset_settings()


def test_the_adapter_rebuild_takes_the_runs_label(
    engine: sa.Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rebuild labels a post-028 run's adapter and leaves a pre-028 run's null (then R8)."""
    from core.config import reset_settings
    from services import reindex
    from tests.integration.test_runtype_api import HUB_REPO, write_adapter
    from tests.support.test_adapter_doubles import hub_record
    from training.runtypes.adapters import manifest as adapter_manifest

    root = tmp_path / "checkpoints"
    root.mkdir()
    monkeypatch.setenv("CHECKPOINT_ROOT", str(root))
    reset_settings()
    with Session(engine) as session:
        _run(session, "run-post", "adapter", _definition(), version=MATH_FIX_VERSION)
        _run(session, "run-pre", "adapter", _definition())
        session.commit()
    base = adapter_manifest.base_block(hub_record(HUB_REPO))
    write_adapter(root, base=base, run_id="run-post")
    write_adapter(root, base=base, run_id="run-pre")
    with Session(engine) as session:
        reindex.reindex(session, root=root)
        session.commit()
        rows = session.execute(sa.select(Adapter.run_id, Adapter.math_fix_version)).all()
    assert sorted((str(r), v) for r, v in rows) == [
        ("run-post", MATH_FIX_VERSION),
        ("run-pre", None),
    ]
    listed = {i["id"] for i in _listed(engine, kind="adapter")["items"]}
    assert len(listed) == 1 and ":run-pre:" in next(iter(listed))
    reset_settings()


# ----------------------------------------------------------------------------- reachability


def test_the_route_is_mounted_and_answers_the_list(
    engine: sa.Engine, seeded: dict[str, Any]
) -> None:
    from api.app import create_app
    from api.deps import session_dependency

    app = create_app()

    def one_session() -> Iterator[Session]:
        with Session(engine) as session:
            yield session

    app.dependency_overrides[session_dependency] = one_session
    try:
        response = TestClient(app).get("/api/v1/rerun-list", params={"kind": "verdict", "limit": 5})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200, response.text
    body = response.json()
    assert [(i["kind"], i["id"]) for i in body["items"]] == [("verdict", "v-pre")]
    assert body["counts"]["R1"] == 2 and body["next"] is None


def test_the_tool_is_in_the_live_registry_and_calls_the_route_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through the live server and the real client over a mock transport: removing the tool,
    its annotation or its call turns this red."""
    import json

    import httpx

    from mcp_server.config import MCPSettings
    from mcp_server.health_gate import HealthGate
    from mcp_server.server import build_server

    async def open_gate(self: Any, *_: str) -> None:
        return None

    monkeypatch.setattr(HealthGate, "unavailable", open_gate)
    mcp, client = build_server(MCPSettings(auth_token="x" * 32))
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    tool = tools["forge_list_rerun_candidates"]
    assert tool.annotations is not None and tool.annotations.read_only_hint is True
    assert tool.output_schema is not None
    off, _ = build_server(MCPSettings(auth_token="x" * 32, tool_categories="core"))
    assert "forge_list_rerun_candidates" not in {t.name for t in asyncio.run(off.list_tools())}

    answer: dict[str, Any] = {
        "items": [],
        "next": None,
        "counts": {},
        "computed_before": MATH_FIX_VERSION,
    }
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=answer)

    client._http = httpx.AsyncClient(
        base_url="http://backend/api/v1",
        transport=httpx.MockTransport(handler),
        headers={"X-Miforge-Agent": client.identity},
    )
    result: Any = asyncio.run(
        mcp.call_tool("forge_list_rerun_candidates", {"kind": "merge", "limit": 7, "cursor": "c"})
    )
    assert [(r.method, r.url.path, dict(r.url.params)) for r in seen] == [
        ("GET", "/api/v1/rerun-list", {"kind": "merge", "limit": "7", "cursor": "c"})
    ]
    assert json.loads(result.content[0].text)["computed_before"] == MATH_FIX_VERSION
