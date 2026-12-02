"""The MCP pod's origin parser and the backend's give the same answers (feature 023; contract
``origins``), and both refuse an unusable table at start: the pod cannot import the backend, so
it carries its own copy, held equal here on every shape."""

from __future__ import annotations

import json

import pytest

from mcp_server import oauth as pod
from services.mcp_auth import origins as backend

GOOD = [
    "",
    json.dumps({"https://mcp-forge.example.com": ["mcp-forge.example.com"]}),
    json.dumps({"https://a.example": ["A.example", "b.example:8443"], "http://127.0.0.1:9": ["x"]}),
]
BAD = [
    "not json",
    "[]",
    json.dumps({"http://mcp-forge.example.com": ["h"]}),
    json.dumps({"https://a.example/mcp": ["h"]}),
    json.dumps({"https://a.example/": ["h"]}),
    json.dumps({"https://a.example": []}),
    json.dumps({"https://a.example": ["h"], "https://b.example": ["H"]}),
    json.dumps({"https://a.example": [""]}),
]


@pytest.mark.parametrize("raw", GOOD)
def test_both_parsers_map_the_same_hosts(raw: str) -> None:
    assert pod.parse_origins(raw) == backend.parse(raw).by_host


@pytest.mark.parametrize("raw", BAD)
def test_both_parsers_refuse_the_same_tables(raw: str) -> None:
    with pytest.raises(pod.OriginTableError):
        pod.parse_origins(raw)
    with pytest.raises(backend.OriginTableError):
        backend.parse(raw)


def test_the_pod_refuses_to_start_on_an_http_origin() -> None:
    from mcp_server.config import MCPSettings
    from mcp_server.server import build_server

    with pytest.raises(pod.OriginTableError):
        build_server(
            MCPSettings(
                auth_token="t" * 40, oauth_origins=json.dumps({"http://lan.example": ["x"]})
            )
        )


def test_the_backend_refuses_to_start_on_an_http_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    from api.app import create_app
    from core.config import reset_settings

    monkeypatch.setenv("MCP_OAUTH_ORIGINS", json.dumps({"http://lan.example": ["x"]}))
    reset_settings()
    try:
        with pytest.raises(backend.OriginTableError):
            create_app()
    finally:
        monkeypatch.delenv("MCP_OAUTH_ORIGINS")
        reset_settings()


def test_the_resource_parameter_rule() -> None:
    origin = "https://mcp-forge.example.com"
    for ok in (
        origin,
        origin + "/",
        origin + "/mcp",
        origin + "/mcp/",
        "HTTPS://MCP-FORGE.example.com/mcp",
    ):
        assert backend.resource_matches(origin, ok), ok
    for bad in (origin + "/MCP", origin + "/mcp/x", "https://other.example/mcp", origin + "//"):
        assert not backend.resource_matches(origin, bad), bad
