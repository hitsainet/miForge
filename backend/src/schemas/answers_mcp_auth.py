"""The answers of the MCP authorization routes (feature 023; documentation models for the answer
contract). The shapes are the suite contract's
(``docs/schemas/mistudio-mcp-client-approval-v1.json`` ``$defs``);
``tests/contract/test_mcp_client_approval_contract.py`` runs its cases against the routes, so
these declarations only describe what miForge's own answer contract lists.
"""

from pydantic import BaseModel

from .answers_common import may_be_absent


class AuthorizationServerMetadataAnswer(BaseModel):
    """``api/mcp_oauth.py:authorization_server_metadata`` (contract
    ``AuthorizationServerMetadata``)."""

    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    registration_endpoint: str
    revocation_endpoint: str
    scopes_supported: list[str]
    response_types_supported: list[str]
    grant_types_supported: list[str]
    token_endpoint_auth_methods_supported: list[str]
    revocation_endpoint_auth_methods_supported: list[str]
    code_challenge_methods_supported: list[str]
    authorization_response_iss_parameter_supported: bool
    client_id_metadata_document_supported: bool


class RegistrationAnswerDoc(BaseModel):
    """``api/mcp_oauth.py:register`` (contract ``RegistrationAnswer``): never a secret."""

    client_id: str
    client_id_issued_at: int
    client_name: str
    redirect_uris: list[str]
    grant_types: list[str]
    response_types: list[str]
    token_endpoint_auth_method: str
    scope: str


class AuthorizePendingAnswerDoc(BaseModel):
    """``api/mcp_oauth.py:authorize`` with ``Accept: application/json`` (contract
    ``AuthorizePendingAnswer``). The handle is a reference, not a credential."""

    handle: str
    approval_id: str
    status: str
    expires_at: str
    decide_in: str


class AuthorizeStatusAnswerDoc(BaseModel):
    """``api/mcp_oauth.py:authorize_status`` (contract ``AuthorizeStatusAnswer``)."""

    status: str
    expires_at: str
    decide_in: str


class TokenAnswerDoc(BaseModel):
    """``api/mcp_oauth.py:token`` (contract ``TokenAnswer``): opaque tokens, shown once."""

    access_token: str
    token_type: str
    expires_in: int
    refresh_token: str
    scope: str


class IntrospectionAnswerDoc(BaseModel):
    """``api/mcp_internal.py:introspect`` (contract ``IntrospectionAnswer``): ``active`` alone when
    the token is not live."""

    active: bool
    client_id: str | None = may_be_absent(description="Sent when active.")
    kind: str | None = may_be_absent(description="access_token or client_key; sent when active.")
    resource: str | None = may_be_absent(description="Sent when active; null for a key.")
    scope: str | None = may_be_absent(description="Sent when active.")
    exp: int | None = may_be_absent(description="Sent for an active access token.")


class LegacyUse(BaseModel):
    source_address: str
    user_agent: str
    count: int
    first_used_at: str
    last_used_at: str


class LegacyMcpTokenHealthDoc(BaseModel):
    """``api/mcp_internal.py:legacy`` (contract ``LegacyMcpTokenHealth``): never the token."""

    accepted: bool
    in_use: bool
    count: int
    counting_since: str
    last_used_at: str | None
    window_ends_on: str | None
    sources: list[LegacyUse]


class LegacyUsesAnswer(BaseModel):
    """``api/mcp_internal.py:legacy_uses``: how many uses were added."""

    added: int


class ConnectedClientRowDoc(BaseModel):
    """One Connected clients row (contract ``ConnectedClientRow``): no token, key or hash."""

    client_id: str
    client_name: str
    kind: str
    redirect_uris: list[str]
    resource: str | None
    approved_by: str
    approved_at: str
    last_used_at: str | None
    last_source_address: str | None
    last_user_agent: str | None
    status: str
    revoked_at: str | None
    revoked_by: str | None
    revoked_reason: str | None


class ConnectedClientListAnswer(BaseModel):
    """``api/v1/endpoints/mcp_clients.py:list_clients``."""

    clients: list[ConnectedClientRowDoc]
    count: int


class ClientKeyIssueAnswerDoc(BaseModel):
    """``api/v1/endpoints/mcp_clients.py:issue_key`` (contract ``ClientKeyIssueAnswer``): the one
    answer that shows a per-client key, once."""

    client_id: str
    client_name: str
    kind: str
    key: str
    shown_once: bool
