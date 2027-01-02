"""The client address shown on approval cards and counted by the per-source limits (ENH-015
follow-up ENH015-F7-CFIP, operator decision 2026-12-02). Standard library only: the backend and
the MCP pod (``mcp_server``) both import it.

The hop that reached the cluster is ``X-Real-IP`` (ingress-nginx sets it from the connection it
accepted) or, without it, the socket peer. ``CF-Connecting-IP`` (the Cloudflare client) is
believed ONLY when that hop is one of ``MCP_TUNNEL_PEERS`` (comma-separated IPs/CIDRs: the
cloudflared tunnel host). From any other hop the header is ignored, so a forged value changes
nothing. Display and limits only, never an authorization input.

Suite rule (2026-12-02, all three apps): both headers are read only when the socket peer is one of
``MCP_OAUTH_TRUSTED_PROXIES`` (the ingress controller's pod network). From any other peer, or with
the setting unset, the source is the socket peer and both headers are ignored, so a client reaching
the pod directly can forge neither.
"""

from __future__ import annotations

import ipaddress
import logging
import os
from collections.abc import Mapping
from functools import lru_cache

ENV = "MCP_TUNNEL_PEERS"
INGRESS_ENV = "MCP_OAUTH_TRUSTED_PROXIES"
log = logging.getLogger(__name__)

Network = ipaddress.IPv4Network | ipaddress.IPv6Network


@lru_cache(maxsize=8)
def parse_peers(text: str) -> tuple[Network, ...]:
    """The tunnel peers; an unparseable entry is logged and dropped (fails closed: ignored)."""
    out: list[Network] = []
    for part in text.replace(" ", ",").split(","):
        if not part:
            continue
        try:
            out.append(ipaddress.ip_network(part, strict=False))
        except ValueError:
            log.warning("%s entry %r is not an address or CIDR; ignored", ENV, part)
    return tuple(out)


def _ip(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(text)
    except ValueError:
        return None


def _in(text: str | None, nets: tuple[Network, ...]) -> bool:
    ip = _ip(text or "")
    return ip is not None and any(ip in net for net in nets)


def client_address(
    peer: str | None, headers: Mapping[str, str], peers: tuple[Network, ...] | None = None
) -> str:
    """The address to show and count (at most 100 characters)."""
    if peers is None:
        peers = parse_peers(os.environ.get(ENV, ""))
    believe_real = _in(peer, parse_peers(os.environ.get(INGRESS_ENV, "")))
    real = (headers.get("x-real-ip") or "").strip() if believe_real else ""
    hop = real or (peer or "unknown")
    if believe_real and _in(hop, peers):
        forwarded = (headers.get("cf-connecting-ip") or "").strip()
        if _ip(forwarded) is not None:
            return forwarded[:100]
    return hop[:100]
