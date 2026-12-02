"""The client address for approval cards and per-source limits (ENH015-F7-CFIP).

The rule lives in :mod:`mcp_server.client_source` (standard library only) so the MCP pod can use it
without importing the backend (``test_mcp_stays_on_http``); the backend re-exports it from here.
"""

from mcp_server.client_source import ENV, INGRESS_ENV, client_address, parse_peers

__all__ = ["ENV", "INGRESS_ENV", "client_address", "parse_peers"]
