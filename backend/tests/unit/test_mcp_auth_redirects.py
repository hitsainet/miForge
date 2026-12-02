"""The redirect address rules (feature 023; contract ``redirect_uri_rules``): what registers, and
how a presented address matches a registered one (loopback on any port; never across hosts,
paths or schemes)."""

from __future__ import annotations

import pytest

from services.mcp_auth.service import is_loopback, redirect_matches, redirect_refusal

ACCEPTED = [
    "http://127.0.0.1:53682/callback",
    "http://localhost/callback",
    "http://[::1]:4000/cb",
    "http://127.0.0.1:1455/callback/cf3a9b20",
    "https://claude.ai/api/mcp/auth_callback",
    "https://host.example:8443/cb?x=1",
]
REFUSED = [
    "http://evil.example/callback",
    "http://192.0.2.10:8080/callback",
    "com.example.app:/callback",
    "https://claude.ai/api/mcp/auth_callback#frag",
    "https://claude.ai/api/mcp/auth_callback#",
    "https://user@claude.ai/api/mcp/auth_callback",
    "https://*.example.com/callback",
    "ftp://127.0.0.1/cb",
    "http://127.0.0.1:99999/cb",
    "https:///nohost",
    "https://" + "a" * 2000 + ".example/",
    "",
]


@pytest.mark.parametrize("uri", ACCEPTED)
def test_accepted(uri: str) -> None:
    assert redirect_refusal(uri) is None


@pytest.mark.parametrize("uri", REFUSED)
def test_refused(uri: str) -> None:
    assert redirect_refusal(uri) is not None


def test_loopback_matches_any_port_never_across_hosts_paths_or_schemes() -> None:
    registered = "http://127.0.0.1:53682/callback"
    assert redirect_matches(registered, "http://127.0.0.1:61001/callback")
    assert redirect_matches(registered, "http://127.0.0.1/callback")
    for other in (
        "http://localhost:61001/callback",
        "http://[::1]:61001/callback",
        "http://127.0.0.1:61001/other",
        "https://127.0.0.1:61001/callback",
        "http://127.0.0.1:61001/callback?x=1",
    ):
        assert not redirect_matches(registered, other), other
    https = "https://claude.ai/api/mcp/auth_callback"
    assert redirect_matches(https, https)
    assert not redirect_matches(https, "https://claude.ai:444/api/mcp/auth_callback")
    assert is_loopback("http://[::1]/x") and not is_loopback("https://127.0.0.1/x")


@pytest.mark.parametrize(
    "presented",
    [
        # Review 2026-12-01 (R-1): user information after a loopback "host:port" sends the code to
        # another host, and a fragment swallows the code; neither may match a loopback address.
        "http://localhost:1@evil.example/callback",
        "http://localhost:1\\@evil.example/callback",
        "http://127.0.0.1:1@evil.example/callback",
        "http://localhost:4000/callback#x",
    ],
)
def test_a_presented_address_that_breaks_the_rules_never_matches(presented: str) -> None:
    registered = (
        "http://127.0.0.1:53682/callback"
        if "127.0.0.1" in presented
        else "http://localhost:53682/callback"
    )
    assert not redirect_matches(registered, presented)
