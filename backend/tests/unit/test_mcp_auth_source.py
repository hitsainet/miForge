"""ENH015-F7-CFIP (operator 2026-12-02): ``CF-Connecting-IP`` is believed only from the tunnel hop.

Both callers are exercised through their real ``source_of`` (backend routes and the MCP pod's
middleware), so removing the wiring in either turns a test red.
"""

from __future__ import annotations

import pytest
from starlette.requests import Request

from api import mcp_oauth
from mcp_server import oauth as pod_oauth
from services.mcp_auth import source

TUNNEL = "192.168.244.10"
INGRESS = "10.1.0.7"
CLIENT = "203.0.113.9"
FORGED = "198.51.100.66"


def _request(peer: str, headers: dict[str, str]) -> Request:
    raw = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
    return Request({"type": "http", "headers": raw, "client": (peer, 1234), "method": "GET"})


@pytest.fixture(autouse=True)
def _peers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(source.ENV, f"{TUNNEL}/32")
    monkeypatch.setenv(source.INGRESS_ENV, "10.1.0.0/16")


@pytest.mark.parametrize("source_of", [mcp_oauth.source_of, pod_oauth.source_of])
def test_the_tunnel_hop_reports_the_cloudflare_client(source_of) -> None:
    request = _request(INGRESS, {"X-Real-IP": TUNNEL, "CF-Connecting-IP": CLIENT})
    assert source_of(request) == CLIENT


@pytest.mark.parametrize("source_of", [mcp_oauth.source_of, pod_oauth.source_of])
def test_a_forged_header_from_another_hop_is_ignored(source_of) -> None:
    lan = _request(INGRESS, {"X-Real-IP": "192.168.244.222", "CF-Connecting-IP": FORGED})
    assert source_of(lan) == "192.168.244.222"
    no_real = _request("10.1.0.99", {"CF-Connecting-IP": FORGED})
    assert source_of(no_real) == "10.1.0.99"


@pytest.mark.parametrize("source_of", [mcp_oauth.source_of, pod_oauth.source_of])
def test_no_tunnel_configured_believes_no_header(
    source_of, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(source.ENV, "")
    assert source_of(_request(INGRESS, {"X-Real-IP": TUNNEL, "CF-Connecting-IP": CLIENT})) == TUNNEL


def test_a_garbage_header_from_the_tunnel_falls_back_to_the_hop() -> None:
    request = _request(INGRESS, {"X-Real-IP": TUNNEL, "CF-Connecting-IP": "not-an-ip"})
    assert mcp_oauth.source_of(request) == TUNNEL


def test_bad_entries_are_dropped_not_trusted() -> None:
    nets = source.parse_peers("nonsense, 192.168.244.10/32")
    assert [str(n) for n in nets] == ["192.168.244.10/32"]


@pytest.mark.parametrize("source_of", [mcp_oauth.source_of, pod_oauth.source_of])
def test_headers_are_read_only_from_a_trusted_proxy(source_of) -> None:
    """Suite rule 2026-12-02: a client reaching the pod directly can forge neither header."""
    via_ingress = _request(INGRESS, {"X-Real-IP": TUNNEL, "CF-Connecting-IP": CLIENT})
    assert source_of(via_ingress) == CLIENT
    direct = _request("192.168.244.222", {"X-Real-IP": TUNNEL, "CF-Connecting-IP": FORGED})
    assert source_of(direct) == "192.168.244.222"
    direct_from_tunnel = _request(TUNNEL, {"CF-Connecting-IP": FORGED})
    assert source_of(direct_from_tunnel) == TUNNEL


def test_no_trusted_proxy_configured_believes_no_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(source.INGRESS_ENV, raising=False)
    request = _request(INGRESS, {"X-Real-IP": TUNNEL, "CF-Connecting-IP": CLIENT})
    assert mcp_oauth.source_of(request) == INGRESS
