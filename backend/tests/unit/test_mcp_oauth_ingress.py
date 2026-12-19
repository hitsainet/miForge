"""The MCP authorization server is reachable where the contract says, and the pod's token check is
reachable nowhere from outside (feature 023; contract ``constants.paths``/``served_by``; P0 §4;
operator decision ENH015-O1: the connect flow on the public https origin only).

Read from the deployed manifests (``gitops/pilot/``), not from a list kept here:

- every ``served_by: backend`` path of the contract is routed on the public MCP host to the
  backend Service, and on no other host;
- no Ingress routes any prefix of ``/internal/mcp-auth/`` to the backend;
- the origin table the backend reads (``config.yaml``) equals the MCP pod's (``mcp.yaml``), its
  one origin is https, and its Host is a host of both Ingress objects.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[3]
PILOT = REPO / "gitops" / "pilot"
CONTRACT = REPO / "docs" / "schemas" / "mistudio-mcp-client-approval-v1.json"
PUBLIC_HOST = "mcp-forge.hitsai.net"
BACKEND = ("miforge-backend", 8000)


def _documents() -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for path in sorted(PILOT.glob("*.yaml")):
        docs += [d for d in yaml.safe_load_all(path.read_text("utf-8")) if isinstance(d, dict)]
    return docs


def _routes() -> list[tuple[str, str, str, str, int]]:
    """(host, path, pathType, service, port) for every Ingress rule in the deployed manifests."""
    out = []
    for doc in _documents():
        if doc.get("kind") != "Ingress":
            continue
        for rule in doc["spec"]["rules"]:
            for p in rule["http"]["paths"]:
                svc = p["backend"]["service"]
                out.append(
                    (rule["host"], p["path"], p["pathType"], svc["name"], svc["port"]["number"])
                )
    return out


def _backend_paths() -> dict[str, str]:
    contract = json.loads(CONTRACT.read_text("utf-8"))["constants"]
    return {
        key: path
        for key, path in contract["paths"].items()
        if contract["served_by"][key] == "backend"
    }


def _routed(host: str, path: str) -> tuple[str, int] | None:
    """The service nginx would pick for ``host`` + ``path``: Exact first, else longest Prefix."""
    best: tuple[int, tuple[str, int]] | None = None
    for h, p, kind, svc, port in _routes():
        if h != host:
            continue
        if kind == "Exact" and p == path:
            return (svc, port)
        covers = path == p or path.startswith(p.rstrip("/") + "/") or p == "/"
        if kind == "Prefix" and covers and (best is None or len(p) > best[0]):
            best = (len(p), (svc, port))
    return None if best is None else best[1]


def test_every_backend_path_reaches_the_backend_on_the_public_host() -> None:
    paths = _backend_paths()
    assert set(paths) == {
        "authorization_server_metadata",
        "authorize",
        "authorize_status",
        "authorize_continue",
        "token",
        "register",
        "revoke",
    }
    for key, path in paths.items():
        assert _routed(PUBLIC_HOST, path) == BACKEND, (key, path)
    # The pod keeps /mcp, the protected-resource metadata and /health on the same host.
    for path in ("/mcp", "/.well-known/oauth-protected-resource/mcp", "/health"):
        assert _routed(PUBLIC_HOST, path) == ("miforge-mcp", 8765), path


def test_no_other_host_serves_the_flow() -> None:
    hosts = {h for h, *_ in _routes() if h != PUBLIC_HOST}
    for host in hosts:
        for path in _backend_paths().values():
            assert _routed(host, path) != BACKEND, (host, path)


def test_the_token_check_is_on_no_ingress() -> None:
    for host in {h for h, *_ in _routes()}:
        # Review 2026-12-01: every route of the internal router, and the bare prefix.
        for path in (
            "/internal",
            "/internal/mcp-auth/introspect",
            "/internal/mcp-auth/legacy-uses",
            "/internal/mcp-auth/legacy",
        ):
            assert _routed(host, path) != BACKEND, (host, path)


def test_the_origin_tables_agree_and_name_the_public_host() -> None:
    config = next(
        d
        for d in _documents()
        if d.get("kind") == "ConfigMap" and d["metadata"]["name"] == "miforge-config"
    )
    backend_value = config["data"]["MCP_OAUTH_ORIGINS"]
    deployment = next(
        d
        for d in _documents()
        if d.get("kind") == "Deployment" and d["metadata"]["name"] == "miforge-mcp"
    )
    env = {
        e["name"]: e.get("value")
        for e in deployment["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    assert env["MCP_OAUTH_ORIGINS"] == backend_value
    assert env["MCP_TUNNEL_PEERS"] == config["data"]["MCP_TUNNEL_PEERS"] == "192.168.244.10/32"
    proxies = config["data"]["MCP_OAUTH_TRUSTED_PROXIES"]
    assert env["MCP_OAUTH_TRUSTED_PROXIES"] == proxies == "10.1.0.0/16"
    assert json.loads(backend_value) == {f"https://{PUBLIC_HOST}": [PUBLIC_HOST]}
