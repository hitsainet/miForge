"""``ForgeClient``: the agent header on every request, no way to drop it, errors verbatim
(FR-012.22, FR-012.4; FTID section 3.4)."""

from __future__ import annotations

import ast
import asyncio
import inspect
from pathlib import Path
from typing import Any

import httpx
import pytest

from mcp_server import client as client_module
from mcp_server.client import AGENT_HEADER, ForgeClient, ForgeError
from mcp_server.config import AGENT_IDENTITY_PATTERN
from tests.support.mcp_harness import RecordingClient, example_response

SRC = Path(__file__).resolve().parents[3] / "src"


def _constant(path: Path, name: str) -> str:
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            assert isinstance(node.value, ast.Constant)
            return str(node.value.value)
    raise AssertionError(f"{name} not found in {path}")


def test_the_header_and_pattern_equal_the_rest_layers() -> None:
    """Compared by AST: this package must not import the backend to read them."""
    rest = SRC / "api" / "agent_origin.py"
    assert AGENT_HEADER == _constant(rest, "AGENT_HEADER") == "X-Miforge-Agent"
    assert AGENT_IDENTITY_PATTERN == _constant(rest, "AGENT_PATTERN")


def test_request_takes_no_headers_argument() -> None:
    assert "headers" not in inspect.signature(ForgeClient.request).parameters
    for name in ("get", "post", "put", "delete", "post_raw", "get_bytes"):
        assert "headers" not in inspect.signature(getattr(ForgeClient, name)).parameters


@pytest.mark.parametrize("name", ["get", "post", "put", "delete", "post_raw", "get_bytes"])
def test_the_recording_client_is_no_more_forgiving_than_the_real_one(name: str) -> None:
    assert inspect.signature(getattr(RecordingClient, name)) == inspect.signature(
        getattr(ForgeClient, name)
    )


def _client_over(handler: Any, identity: str = "agent:forge-mcp") -> ForgeClient:
    client = ForgeClient("http://backend:8000", identity)
    client._http = httpx.AsyncClient(
        base_url="http://backend:8000/api/v1",
        transport=httpx.MockTransport(handler),
        # Deliberately WITHOUT the default header: the per-request assertion must carry it.
    )
    return client


def test_every_request_carries_the_header_even_without_the_client_default() -> None:
    seen: list[tuple[str, str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.headers.get(AGENT_HEADER)))
        return example_response(request)  # 021: an answer the route can give

    client = _client_over(handler)

    async def calls() -> None:
        await client.get("/runs")
        await client.post("/runs/define", json_body={"x": 1})
        await client.put("/settings/log_level", json_body={"value": "DEBUG"})
        await client.delete("/pack-drafts/d1")
        await client.get("/api/health")

    asyncio.run(calls())
    assert [identity for _, _, identity in seen] == ["agent:forge-mcp"] * 5
    assert [path for _, path, _ in seen][-1] == "/api/health"


def test_an_envelope_is_raised_verbatim_as_a_tool_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            409,
            json={"error": {"code": "gpu_lease_held", "message": "held", "details": {"run": "r"}}},
        )

    with pytest.raises(ForgeError) as caught:
        asyncio.run(_client_over(handler).get("/runs/r"))
    assert caught.value.code == "gpu_lease_held" and caught.value.status == 409
    assert '"run": "r"' in str(caught.value)


def test_a_2xx_that_is_not_json_is_an_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>proxy</html>", headers={"content-type": "text/html"})

    with pytest.raises(ForgeError) as caught:
        asyncio.run(_client_over(handler).get("/runs"))
    assert caught.value.code == "NON_JSON_RESPONSE"


def test_a_read_timeout_warns_the_request_may_have_been_applied() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ForgeError) as caught:
        asyncio.run(_client_over(handler).post("/runs/define", json_body={}))
    assert "may already have been applied" in str(caught.value)


def test_the_module_imports_nothing_from_the_backend() -> None:
    assert "from api" not in inspect.getsource(client_module).replace("from api.", "")


# ENH-014 PW4 (FTDD 022 §4.3, §4.5): the two byte-keeping calls the WSP weight tools use.


def test_the_byte_calls_carry_the_header_and_keep_bytes_and_headers() -> None:
    import json

    from tests.support.answer_examples import example_answer

    seen: list[tuple[str, str, str | None]] = []
    # The route's own example (train PW4 review: post_raw's answer is now checked against the
    # contract, and the former fake {"a": 1} was no answer the route can give).
    report = json.dumps(example_answer("POST /api/v1/wsp/weight-ops/inspect", "200")).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.headers.get(AGENT_HEADER)))
        if request.method == "POST":
            return httpx.Response(200, content=report, headers={"x-content-sha256": "d" * 64})
        return httpx.Response(200, content=b"\x00\x01npz", headers={"content-type": "x/y"})

    client = _client_over(handler)

    async def calls() -> tuple[Any, bytes]:
        raw = await client.post_raw("/wsp/weight-ops/inspect", json_body={"bundle_sha256": "b"})
        data = await client.get_bytes("/wsp/candidates/c/patch/edit.npz", max_bytes=64)
        return raw, data

    raw, data = asyncio.run(calls())
    assert (raw.status, raw.content, raw.headers["x-content-sha256"]) == (200, report, "d" * 64)
    assert data == b"\x00\x01npz"
    assert [identity for _, _, identity in seen] == ["agent:forge-mcp"] * 2


def test_a_bytes_read_past_its_bound_is_refused_by_name() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 65)

    with pytest.raises(ForgeError) as caught:
        asyncio.run(
            _client_over(handler).get_bytes("/wsp/candidates/c/patch/edit.npz", max_bytes=64)
        )
    assert caught.value.code == "wsp_patch_too_large_for_tool"
    # At the bound exactly, it is served.
    assert (
        asyncio.run(
            _client_over(lambda r: httpx.Response(200, content=b"x" * 64)).get_bytes(
                "/p", max_bytes=64
            )
        )
        == b"x" * 64
    )


@pytest.mark.parametrize("call", ["post_raw", "get_bytes"])
def test_a_byte_call_raises_the_envelope_verbatim(call: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422, json={"error": {"code": "wsp_result_invalid", "message": "m", "details": {}}}
        )

    client = _client_over(handler)
    with pytest.raises(ForgeError) as caught:
        if call == "post_raw":
            asyncio.run(client.post_raw("/wsp/patches/verify", json_body={}))
        else:
            asyncio.run(client.get_bytes("/wsp/candidates/c/patch/patch.json", max_bytes=10))
    assert (caught.value.status, caught.value.code) == (422, "wsp_result_invalid")
