"""Live 2026-12-25: ``forge_list_all_checkpoints`` refused its whole answer because one indexed
checkpoint was a saved base (024 11.2 option A), whose ``signal_source`` is null and whose origin
is ``imported_from``. The row here is built by the real producer (``reindex._checkpoint_payload``)
from an ORM row in the live shape, served through the real tool, and validated against the
published output schema of both checkpoint-list tools.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from typing import Any

import httpx
import jsonschema
import pytest

from mcp_server.config import MCPSettings
from mcp_server.health_gate import HealthGate
from mcp_server.server import OUTPUT_SCHEMAS_PATH, build_server
from models.checkpoint import Checkpoint
from schemas.answers_checkpoints import CheckpointIndexRow
from services.reindex import _checkpoint_payload

IMPORTED = {
    "source": "meta-llama/Llama-3.1-8B-Instruct",
    "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
    "source_kind": "hub",
    "source_weights_sha256": "9" * 64,
}


@pytest.fixture(autouse=True)
def _open_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    async def unavailable(self: Any, *_: str) -> None:
        return None

    monkeypatch.setattr(HealthGate, "unavailable", unavailable)


def _saved_base_row() -> dict[str, Any]:
    row = Checkpoint(
        name="llama:base-0e9e39f2:step-0",
        run_id="base-0e9e39f2",
        step=0,
        domain=None,
        domain_state="asserted_null",
        signal_source=None,
        fold_id=None,
        imported_from=IMPORTED,
        parent=None,
        base_model="meta-llama/Llama-3.1-8B-Instruct",
        merged_adapter=None,
        weights_sha256="9" * 64,
        manifest_sha256="8" * 64,
        selector_hash=None,
        grader_hash=None,
        optimizer=None,
        test=None,
        retention=None,
        path="/data/checkpoints/llama-3.1-8b-instruct-base-0e9e39f2",
        created_at=dt.datetime(2026, 12, 24, 12, tzinfo=dt.UTC),
        math_fix_version="enh018-028",
    )
    return _checkpoint_payload(row)


def _schema(tool: str) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(OUTPUT_SCHEMAS_PATH.read_text(encoding="utf-8"))
    return dict(document["typed"][tool])


@pytest.mark.parametrize(
    ("tool", "args", "path", "answer"),
    [
        (
            "forge_list_all_checkpoints",
            {},
            "/api/v1/checkpoints",
            lambda row: {"checkpoints": [row], "count": 1, "total": 1},
        ),
        (
            "forge_list_checkpoints",
            {"run_id": "base-0e9e39f2"},
            "/api/v1/runs/base-0e9e39f2/checkpoints",
            lambda row: {
                "run_id": "base-0e9e39f2",
                "checkpoints": [row],
                "latest_step": 0,
                "steps_on_disk": [0],
                "adapters": [],
                "next_steps": [],  # the endpoint always sends it (checkpoints.py)
            },
        ),
    ],
)
def test_a_saved_base_lists_with_its_null_signal_source_and_origin(
    tool: str, args: dict[str, Any], path: str, answer: Any
) -> None:
    row = _saved_base_row()
    assert row["signal_source"] is None and row["imported_from"] == IMPORTED
    # The live answer model, not only the committed JSON: a ``str`` field here is the defect.
    assert CheckpointIndexRow.model_validate(row).signal_source is None
    body = answer(row)
    mcp, client = build_server(MCPSettings(auth_token="x" * 32))
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json=body)

    client._http = httpx.AsyncClient(
        base_url="http://backend/api/v1",
        transport=httpx.MockTransport(handler),
        headers={"X-Miforge-Agent": client.identity},
    )
    result = asyncio.run(mcp.call_tool(tool, args))
    assert seen == [path]
    assert result.structured_content == body  # nothing dropped: null and origin both served
    jsonschema.Draft202012Validator(_schema(tool)).validate(body)
