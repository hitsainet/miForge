"""026 FTASKS 5.3: the ``folds`` category through the LIVE server (``build_server``) and the real
``ForgeClient`` over an ``httpx`` mock transport - exactly one call per tool, with its payload."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from mcp_server.config import MCPSettings
from mcp_server.health_gate import HealthGate
from mcp_server.server import build_server

BODY = {
    "base_checkpoint": "base-run:5",
    "lens_slug": "llama-lens",
    "intervention_record_id": "rec-1",
    "profile_id": "jp_000000000001",
}
ROW = {
    "id": "fold_aaaaaaaaaaaa",
    "checkpoint_name": "fold-run:0",
    "base_checkpoint_name": "base-run:5",
    "base_weights_sha256": "a" * 64,
    "intervention_record_id": "rec-1",
    "profile_id": "jp_000000000001",
    "profile_sha256": "b" * 64,
    "lens_sha256": "c" * 64,
    "gate_decision": "go",
    "gate_record_digest": "d" * 64,
    "primitive": "projective_ablation",
    "layer_scope": {"layers": [0]},
    "patch_digest": None,
    "role": "fold",
    "control_of": None,
    "outcome": "written",
    "refusal_code": None,
    "equivalence": "unproven",
    "report_sha256": None,
    "pack_id": None,
    "created_at": None,
    "updated_at": None,
}
LENS = {
    "state": "not_needed",
    "code": None,
    "repo_id": None,
    "filename": None,
    "revision": None,
    "sha256": None,
}
ANSWERS = {
    ("POST", "/api/v1/folds/plan"): {
        "foldable": True,
        "refusals": [],
        "conditions": [],
        "scope": None,
        "positions": None,
        "primitive": None,
        "facts": {},
        "equivalence_plan": [],
        "lens": LENS,
        "request": {
            "base_checkpoint": "base-run:5",
            "pack_id": None,
            "lens_slug": "llama-lens",
            "intervention_record_id": "rec-1",
            "profile_id": "jp_000000000001",
        },
        "base_checkpoint": "base-run:5",
        "base_weights_sha256": "a" * 64,
        "pack_id": None,
    },
    ("POST", "/api/v1/folds"): {
        "status": "accepted",
        "fold_id": "fold_aaaaaaaaaaaa",
        "task_id": None,
        "equivalence": "unproven",
    },
    ("GET", "/api/v1/folds"): {"folds": [ROW], "count": 1},
    ("GET", "/api/v1/folds/fold_aaaaaaaaaaaa"): {
        **ROW,
        "control": None,
        "phases": [],
        "report": None,
    },
    ("POST", "/api/v1/folds/fold_aaaaaaaaaaaa/phases/floor"): {
        "fold_id": "fold_aaaaaaaaaaaa",
        "phase": "floor",
        "state_read": {},
        "scores_sha256": "e" * 64,
        "prompts": 1,
        "phases": [{"phase": "floor", "state": "pending", "scorings": 1}],
        "equivalence": "unproven",
        "report": None,
    },
    ("POST", "/api/v1/folds/fold_aaaaaaaaaaaa/phases/reference"): {
        "fold_id": "fold_aaaaaaaaaaaa",
        "phase": "reference",
        "state_read": {},
        "scores_sha256": "e" * 64,
        "prompts": 1,
        "phases": [],
        "equivalence": "unproven",
        "report": None,
    },
}
FOLD_TOOLS = {
    "forge_plan_fold",
    "forge_request_fold",
    "forge_list_folds",
    "forge_get_fold",
    "forge_fold_equivalence_phase",
}


@pytest.fixture(autouse=True)
def _open_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    async def unavailable(self: Any, *_: str) -> None:
        return None

    monkeypatch.setattr(HealthGate, "unavailable", unavailable)


def _server() -> tuple[Any, list[httpx.Request]]:
    mcp, client = build_server(MCPSettings(auth_token="x" * 32))
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=ANSWERS[(request.method, request.url.path)])

    client._http = httpx.AsyncClient(
        base_url="http://backend/api/v1",
        transport=httpx.MockTransport(handler),
        headers={"X-Miforge-Agent": client.identity},
    )
    return mcp, seen


def test_the_category_is_live_and_only_when_enabled() -> None:
    mcp, _ = build_server(MCPSettings(auth_token="x" * 32))
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    assert FOLD_TOOLS <= set(tools)
    assert tools["forge_list_folds"].annotations.read_only_hint is True
    assert tools["forge_request_fold"].annotations.read_only_hint is False
    assert "intervention_fold" in (tools["forge_request_fold"].description or "")
    off, _ = build_server(MCPSettings(auth_token="x" * 32, tool_categories="core"))
    assert not FOLD_TOOLS & {t.name for t in asyncio.run(off.list_tools())}


@pytest.mark.parametrize(
    ("tool", "path"),
    [("forge_plan_fold", "/api/v1/folds/plan"), ("forge_request_fold", "/api/v1/folds")],
)
def test_one_post_with_the_closed_body(tool: str, path: str) -> None:
    mcp, seen = _server()
    asyncio.run(mcp.call_tool(tool, dict(BODY)))
    assert [(r.method, r.url.path, r.url.query) for r in seen] == [("POST", path, b"")]
    assert json.loads(seen[0].content) == BODY


def test_list_and_get_are_one_get_each() -> None:
    mcp, seen = _server()
    asyncio.run(mcp.call_tool("forge_list_folds", {"role": "control", "limit": 7}))
    asyncio.run(mcp.call_tool("forge_get_fold", {"fold_id": "fold_aaaaaaaaaaaa"}))
    assert [(r.method, r.url.path, dict(r.url.params)) for r in seen] == [
        ("GET", "/api/v1/folds", {"role": "control", "limit": "7"}),
        ("GET", "/api/v1/folds/fold_aaaaaaaaaaaa", {}),
    ]


def test_the_phase_tool_is_one_post_with_its_payload() -> None:
    """M18: forge_fold_equivalence_phase is in the live registry; one POST per call, the first
    floor carrying the prompt set and its version, a later phase no body."""
    mcp, seen = _server()
    prompts = [{"text": "The cat", "token_ids": [1, 2]}]
    asyncio.run(
        mcp.call_tool(
            "forge_fold_equivalence_phase",
            {
                "fold_id": "fold_aaaaaaaaaaaa",
                "phase": "floor",
                "prompts": prompts,
                "dataset_version_id": "dv1",
            },
        )
    )
    asyncio.run(
        mcp.call_tool(
            "forge_fold_equivalence_phase", {"fold_id": "fold_aaaaaaaaaaaa", "phase": "reference"}
        )
    )
    assert [(r.method, r.url.path) for r in seen] == [
        ("POST", "/api/v1/folds/fold_aaaaaaaaaaaa/phases/floor"),
        ("POST", "/api/v1/folds/fold_aaaaaaaaaaaa/phases/reference"),
    ]
    assert json.loads(seen[0].content) == {"prompts": prompts, "dataset_version_id": "dv1"}
    assert seen[1].content in (b"", b"null")


@pytest.mark.parametrize(
    ("tool", "path"),
    [("forge_plan_fold", "/api/v1/folds/plan"), ("forge_request_fold", "/api/v1/folds")],
)
def test_a_pack_fold_sends_the_pack_and_no_checkpoint(tool: str, path: str) -> None:
    """D-026-P1 parity: the tools send pack_id instead of base_checkpoint."""
    mcp, seen = _server()
    args = {k: v for k, v in BODY.items() if k != "base_checkpoint"}
    asyncio.run(mcp.call_tool(tool, {**args, "pack_id": "pk_000000000001"}))
    assert [(r.method, r.url.path) for r in seen] == [("POST", path)]
    assert json.loads(seen[0].content) == {**args, "pack_id": "pk_000000000001"}


def test_the_list_filters_by_pack() -> None:
    mcp, seen = _server()
    asyncio.run(mcp.call_tool("forge_list_folds", {"pack_id": "pk_000000000001"}))
    assert [dict(r.url.params) for r in seen] == [{"pack_id": "pk_000000000001"}]


def test_each_tool_checks_its_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review 2, finding 6: the request enqueues on Celery, so it needs redis; reads do not."""
    asked: list[tuple[str, ...]] = []

    async def unavailable(self: Any, *deps: str) -> None:
        asked.append(deps)
        return None

    monkeypatch.setattr(HealthGate, "unavailable", unavailable)
    mcp, _ = _server()
    asyncio.run(mcp.call_tool("forge_plan_fold", dict(BODY)))
    asyncio.run(mcp.call_tool("forge_request_fold", dict(BODY)))
    asyncio.run(mcp.call_tool("forge_list_folds", {}))
    assert asked == [
        ("backend", "postgres"),
        ("backend", "postgres", "redis"),
        ("backend", "postgres"),
    ]
