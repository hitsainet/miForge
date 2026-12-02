"""The MCP client approval tables (feature 023, suite ENH-015; FTDD 023 §3; migration ``0045``).

Five record tables on their **own metadata** (foundation 4.2's boundary rule: only this package
reads or writes them). ``tests/integration/test_db_migration.py`` compares them, with every other
feature's, against the migrated database.

**No token, code, key or authorization handle is stored.** Each is stored as the SHA-256 hex
digest of its value (FPRD FR-10, §8; 023-D6); the plain value exists only in the one answer that
hands it out. The conformance case ``token-answer`` (``store_check``) searches every table, log
line, approval row and health answer for each value and its encoded forms.

- ``mf_mcp_clients``: one registered client (DCR, kind ``oauth``) or one per-client key (D8, kind
  ``key``). Never deleted once approved: a revoked client stays as the record (FPRD §5). A client
  never approved within 24 hours is pruned (FR-5).
- ``mf_mcp_auth_requests``: one ``GET /authorize``, the approval it filed, and its outcome.
- ``mf_mcp_codes``: a one-time authorization code (60 s, single use).
- ``mf_mcp_tokens``: one issued access and refresh pair (or a per-client key's single token).
- ``mf_mcp_legacy_token_uses``: the static ``MCP_AUTH_TOKEN``'s uses, per source and user agent
  (FR-18), pushed by the MCP pod; ``mf_mcp_auth_state`` holds when counting began.
"""

from __future__ import annotations

import sqlalchemy as sa

from db.base import NAMING_CONVENTION, JsonColumn

metadata = sa.MetaData(naming_convention=NAMING_CONVENTION)

CLIENT_KINDS: tuple[str, ...] = ("oauth", "key")
REQUEST_STATUSES: tuple[str, ...] = ("pending", "approved", "denied", "expired", "completed")
#: Why a client was revoked (contract ``ConnectedClientRow.revoked_reason``).
REVOKED_REASONS: tuple[str, ...] = ("operator", "refresh_token_reuse", "authorization_code_reuse")
TOKEN_KINDS: tuple[str, ...] = ("oauth", "key")

#: A SHA-256 hex digest.
HASH = sa.String(64)
AWARE = sa.DateTime(timezone=True)


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


CLIENTS = sa.Table(
    "mf_mcp_clients",
    metadata,
    #: ``mfg_cl_`` and 22 base64url characters (contract ``ClientId``): public, not a secret.
    sa.Column("id", sa.String(40), primary_key=True),
    sa.Column("kind", sa.String(8), nullable=False),
    sa.Column("client_name", sa.String(200), nullable=False),
    #: The registered redirect addresses (a JSON list of strings); empty for a key.
    sa.Column("redirect_uris", JsonColumn, nullable=False),
    sa.Column("registered_at", AWARE, nullable=False),
    sa.Column("registered_from", sa.String(100), nullable=False),
    sa.Column("user_agent", sa.String(500), nullable=True),
    sa.Column("approved_at", AWARE, nullable=True),
    sa.Column("approved_by", sa.String(64), nullable=True),
    sa.Column("approval_id", sa.String(40), nullable=True),
    #: The resource its tokens are bound to (``{origin}/mcp``); ``NULL`` for a key.
    sa.Column("resource", sa.String(300), nullable=True),
    sa.Column("last_used_at", AWARE, nullable=True),
    sa.Column("last_source", sa.String(100), nullable=True),
    sa.Column("last_user_agent", sa.String(500), nullable=True),
    sa.Column("revoked_at", AWARE, nullable=True),
    sa.Column("revoked_by", sa.String(64), nullable=True),
    sa.Column("revoked_reason", sa.String(32), nullable=True),
    sa.CheckConstraint(_in("kind", CLIENT_KINDS), name="kind_known"),
    sa.CheckConstraint(
        f"revoked_reason IS NULL OR {_in('revoked_reason', REVOKED_REASONS)}",
        name="revoked_reason_known",
    ),
    sa.Index("ix_mf_mcp_clients_registered_from_registered_at", "registered_from", "registered_at"),
)

AUTH_REQUESTS = sa.Table(
    "mf_mcp_auth_requests",
    metadata,
    sa.Column("id", sa.String(40), primary_key=True),
    sa.Column("client_id", sa.String(40), sa.ForeignKey("mf_mcp_clients.id"), nullable=False),
    sa.Column("redirect_uri", sa.String(2000), nullable=False),
    #: The PKCE challenge is not a secret (it is a hash), but no answer or approval carries it.
    sa.Column("code_challenge", sa.String(128), nullable=False),
    #: The client's ``state``, echoed in the redirect only; never in an approval or an answer.
    sa.Column("state", sa.String(500), nullable=False),
    #: The OAuth origin the request arrived on (the issuer) and the resource it is bound to.
    sa.Column("origin", sa.String(300), nullable=False),
    sa.Column("resource", sa.String(300), nullable=False),
    sa.Column("scope", sa.String(32), nullable=False),
    sa.Column("source", sa.String(100), nullable=False),
    sa.Column("user_agent", sa.String(500), nullable=True),
    #: SHA-256 of the handle the waiting page polls with (contract ``AuthorizePendingAnswer``).
    sa.Column("handle_hash", HASH, nullable=False, unique=True),
    sa.Column("approval_id", sa.String(40), nullable=True),
    sa.Column("status", sa.String(16), nullable=False),
    sa.Column("created_at", AWARE, nullable=False),
    sa.Column("expires_at", AWARE, nullable=False),
    sa.CheckConstraint(_in("status", REQUEST_STATUSES), name="status_known"),
    sa.Index("ix_mf_mcp_auth_requests_source_created_at", "source", "created_at"),
    sa.Index("ix_mf_mcp_auth_requests_approval_id", "approval_id"),
)

CODES = sa.Table(
    "mf_mcp_codes",
    metadata,
    sa.Column("code_hash", HASH, primary_key=True),
    sa.Column(
        "request_id", sa.String(40), sa.ForeignKey("mf_mcp_auth_requests.id"), nullable=False
    ),
    sa.Column("client_id", sa.String(40), sa.ForeignKey("mf_mcp_clients.id"), nullable=False),
    sa.Column("redirect_uri", sa.String(2000), nullable=False),
    sa.Column("code_challenge", sa.String(128), nullable=False),
    sa.Column("resource", sa.String(300), nullable=False),
    sa.Column("scope", sa.String(32), nullable=False),
    sa.Column("expires_at", AWARE, nullable=False),
    sa.Column("used_at", AWARE, nullable=True),
    sa.Index("ix_mf_mcp_codes_request_id", "request_id"),
)

TOKENS = sa.Table(
    "mf_mcp_tokens",
    metadata,
    sa.Column("id", sa.String(40), primary_key=True),
    sa.Column("kind", sa.String(8), nullable=False),
    sa.Column("client_id", sa.String(40), sa.ForeignKey("mf_mcp_clients.id"), nullable=False),
    #: One grant: the pair a code issued and every pair rotated from it. Revoking either token of
    #: a grant ends the whole grant (contract ``RevocationRequest``).
    sa.Column("grant_id", sa.String(40), nullable=False),
    sa.Column("access_hash", HASH, nullable=False, unique=True),
    #: ``NULL`` for a per-client key (it has no refresh).
    sa.Column("refresh_hash", HASH, nullable=True, unique=True),
    #: The code this pair came from, so a code used twice revokes what it issued (RFC 6749 4.1.2).
    sa.Column("code_hash", HASH, nullable=True),
    #: ``{origin}/mcp``; ``NULL`` for a per-client key (accepted on every origin of this app).
    sa.Column("resource", sa.String(300), nullable=True),
    sa.Column("scope", sa.String(32), nullable=False),
    sa.Column("issued_at", AWARE, nullable=False),
    #: ``NULL`` for a per-client key (no expiry; revoked from Connected clients).
    sa.Column("access_expires_at", AWARE, nullable=True),
    sa.Column("refresh_expires_at", AWARE, nullable=True),
    sa.Column("rotated_from", sa.String(40), nullable=True),
    #: Set when this pair's refresh token was used. Its refresh token is then dead; its access
    #: token lives to its own expiry (P0 finding 8). Presenting the refresh again is reuse.
    sa.Column("rotated_at", AWARE, nullable=True),
    sa.Column("revoked_at", AWARE, nullable=True),
    sa.Column("last_used_at", AWARE, nullable=True),
    sa.CheckConstraint(_in("kind", TOKEN_KINDS), name="kind_known"),
    sa.Index("ix_mf_mcp_tokens_client_id", "client_id"),
    sa.Index("ix_mf_mcp_tokens_grant_id", "grant_id"),
)

#: One row (``id`` 1): when legacy-token counting began, written by migration ``0045``.
STATE = sa.Table(
    "mf_mcp_auth_state",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=False),
    sa.Column("legacy_counting_since", AWARE, nullable=False),
)

LEGACY_USES = sa.Table(
    "mf_mcp_legacy_token_uses",
    metadata,
    sa.Column("source", sa.String(100), primary_key=True),
    sa.Column("user_agent", sa.String(500), primary_key=True),
    sa.Column("count", sa.BigInteger, nullable=False),
    sa.Column("first_used_at", AWARE, nullable=False),
    sa.Column("last_used_at", AWARE, nullable=False),
)
