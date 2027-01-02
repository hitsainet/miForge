"""Review 2026-12-01 (ENH-015 miForge train): checks the conformance cases leave unpinned.

Each test here turned a surviving mutation red (``0xcc/reviews/train_enh015_miforge_review_
2026-12-01.md`` section 3): a revoked client whose tokens were not themselves revoked, a request
approved after it expired, a continue or refresh on another origin, an agent's approve-batch, and
the pod's ``503`` when the backend cannot check a credential.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
import sqlalchemy as sa
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from core.errors import Refusal
from services.mcp_auth import service
from services.mcp_auth.tables import CLIENTS
from tests.support.approval_world import AGENT, World

ORIGIN = "https://mcp-forge.test"
OTHER = "https://mcp-forge-other.test"
REDIRECT = "http://127.0.0.1:53682/callback"


def _pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return verifier, base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _connect(world: World, origin: str = ORIGIN) -> dict[str, Any]:
    """Register, authorize, approve (operator), continue and exchange: a live grant."""
    verifier, challenge = _pkce()
    with world.session() as session:
        client = service.register(
            session, {"redirect_uris": [REDIRECT]}, source="198.51.100.1", user_agent="t"
        )
        filed = service.authorize(
            session,
            {
                "client_id": [client["client_id"]],
                "redirect_uri": [REDIRECT],
                "response_type": ["code"],
                "code_challenge": [challenge],
                "code_challenge_method": ["S256"],
                "state": ["s"],
            },
            origin=origin,
            source="198.51.100.1",
            user_agent="t",
        )
    approved = world.client.post(f"/api/v1/approvals/{filed.approval_id}/approve")
    assert approved.status_code == 200, approved.text
    with world.session() as session:
        location = service.continue_request(session, filed.handle, origin=origin)
        code = location.split("code=")[1].split("&")[0]
        tokens = service.token(
            session,
            {
                "grant_type": ["authorization_code"],
                "client_id": [client["client_id"]],
                "code": [code],
                "redirect_uri": [REDIRECT],
                "code_verifier": [verifier],
            },
            origin=origin,
        )
    return {"client_id": client["client_id"], "handle": filed.handle, **tokens}


def _revoke_only_the_client(world: World, client_id: str) -> None:
    """The client row revoked, its token rows left as they are (a revoke that half-landed)."""
    with world.session() as session:
        session.execute(
            CLIENTS.update().where(CLIENTS.c.id == client_id).values(revoked_at=service.now())
        )
        session.commit()


def test_a_revoked_clients_access_token_is_inactive(world: World) -> None:
    grant = _connect(world)
    sha = hashlib.sha256(grant["access_token"].encode()).hexdigest()
    with world.session() as session:
        live = service.introspect(
            session, sha, resource=ORIGIN + "/mcp", source=None, user_agent=None
        )
    assert live["active"] is True
    _revoke_only_the_client(world, grant["client_id"])
    with world.session() as session:
        assert service.introspect(
            session, sha, resource=ORIGIN + "/mcp", source=None, user_agent=None
        ) == {"active": False}


def test_a_revoked_client_neither_refreshes_nor_authorizes_again(world: World) -> None:
    grant = _connect(world)
    _revoke_only_the_client(world, grant["client_id"])
    with world.session() as session, pytest.raises(service.OAuthError) as refused:
        service.token(
            session,
            {
                "grant_type": ["refresh_token"],
                "client_id": [grant["client_id"]],
                "refresh_token": [grant["refresh_token"]],
            },
            origin=ORIGIN,
        )
    assert refused.value.error == "invalid_grant"
    _, challenge = _pkce()
    with world.session() as session, pytest.raises(service.OAuthError) as again:
        service.authorize(
            session,
            {
                "client_id": [grant["client_id"]],
                "redirect_uri": [REDIRECT],
                "response_type": ["code"],
                "code_challenge": [challenge],
                "code_challenge_method": ["S256"],
                "state": ["s"],
            },
            origin=ORIGIN,
            source="198.51.100.1",
            user_agent="t",
        )
    # ENH015-REVOKED-REFUSE (contract rev 2): access_denied to the proven address, nothing filed.
    assert again.value.error == "access_denied" and again.value.redirect == REDIRECT
    with world.session() as session:
        filed = session.execute(
            sa.text("SELECT count(*) FROM mf_mcp_auth_requests WHERE client_id = :c"),
            {"c": grant["client_id"]},
        ).scalar_one()
    assert filed == 1  # only the original connect's request


def test_a_refresh_on_another_origin_is_refused(world: World) -> None:
    grant = _connect(world)
    with world.session() as session, pytest.raises(service.OAuthError) as refused:
        service.token(
            session,
            {
                "grant_type": ["refresh_token"],
                "client_id": [grant["client_id"]],
                "refresh_token": [grant["refresh_token"]],
            },
            origin=OTHER,
        )
    assert refused.value.error == "invalid_grant"


def test_continue_on_another_origin_is_refused(world: World) -> None:
    _, challenge = _pkce()
    with world.session() as session:
        client = service.register(
            session, {"redirect_uris": [REDIRECT]}, source="198.51.100.1", user_agent="t"
        )
        filed = service.authorize(
            session,
            {
                "client_id": [client["client_id"]],
                "redirect_uri": [REDIRECT],
                "response_type": ["code"],
                "code_challenge": [challenge],
                "code_challenge_method": ["S256"],
                "state": ["s"],
            },
            origin=ORIGIN,
            source="198.51.100.1",
            user_agent="t",
        )
    assert world.client.post(f"/api/v1/approvals/{filed.approval_id}/approve").status_code == 200
    with world.session() as session, pytest.raises(service.OAuthError) as refused:
        service.continue_request(session, filed.handle, origin=OTHER)
    assert refused.value.error == "invalid_request"


def test_a_request_past_its_expiry_is_never_granted(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The executor's claim requires the request to be unexpired, whatever the approval says."""
    _, challenge = _pkce()
    with world.session() as session:
        client = service.register(
            session, {"redirect_uris": [REDIRECT]}, source="198.51.100.1", user_agent="t"
        )
        filed = service.authorize(
            session,
            {
                "client_id": [client["client_id"]],
                "redirect_uri": [REDIRECT],
                "response_type": ["code"],
                "code_challenge": [challenge],
                "code_challenge_method": ["S256"],
                "state": ["s"],
            },
            origin=ORIGIN,
            source="198.51.100.1",
            user_agent="t",
        )
        request_id = session.execute(
            sa.text("SELECT id FROM mf_mcp_auth_requests WHERE approval_id = :a"),
            {"a": filed.approval_id},
        ).scalar_one()
    later = service.now() + timedelta(seconds=service.APPROVAL_PENDING_SECONDS + 1)
    monkeypatch.setattr(service, "now", lambda: later)
    with world.session() as session, pytest.raises(Refusal) as refused:
        service.grant_request(request_id, session)
    assert refused.value.code == "mcp_auth_request_not_pending"


def test_an_agent_cannot_approve_a_batch(world: World) -> None:
    answer = world.client.post(
        "/api/v1/approvals/approve-batch",
        json={"approval_ids": ["apr_00000000000000000000000000000000"]},
        headers=AGENT,
    )
    assert answer.status_code == 403, answer.text
    assert answer.json()["error"]["code"] == "agent_cannot_decide"


def test_the_pod_answers_503_when_the_backend_cannot_check_a_credential() -> None:
    from mcp_server.oauth import BackendAuth, ClientAuthMiddleware

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("backend down", request=request)

    backend = BackendAuth(
        "http://backend.test", "agent:forge-mcp", transport=httpx.MockTransport(down)
    )
    app = Starlette(routes=[Route("/mcp", lambda r: PlainTextResponse("ok"), methods=["POST"])])
    app.add_middleware(
        ClientAuthMiddleware,
        legacy_token="legacy-" + "l" * 40,
        origins={"mcp-forge.test": ORIGIN},
        backend=backend,
    )
    answer = TestClient(app).post(
        "/mcp",
        headers={"Host": "mcp-forge.test", "Authorization": "Bearer mfg_at_" + "A" * 43},
    )
    assert answer.status_code == 503
    assert answer.json() == {
        "unavailable": "backend",
        "reason": "The credential could not be checked.",
    }
    assert answer.headers["retry-after"] == "5"


def test_two_racing_continues_mint_one_code(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """The claim (``status == "approved"`` in the UPDATE) is what stops a second code when two
    continues both read ``approved`` before either commits: replayed here by making the second
    one's read stale."""
    grant = _connect(world)  # the first continue minted and spent one code
    monkeypatch.setattr(service, "_settle", lambda session, row, at: "approved")
    with world.session() as session, pytest.raises(service.OAuthError) as refused:
        service.continue_request(session, grant["handle"], origin=ORIGIN)
    assert refused.value.error == "invalid_request"
    assert world.count("mf_mcp_codes") == 1


def test_a_late_continue_after_approval_mints_no_code(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ENH015-LATE-FINISH (F-9): approved in time, continued after the 10-minute window: the
    continue answers access_denied and no code row exists."""
    _, challenge = _pkce()
    with world.session() as session:
        client = service.register(
            session, {"redirect_uris": [REDIRECT]}, source="198.51.100.1", user_agent="t"
        )
        filed = service.authorize(
            session,
            {
                "client_id": [client["client_id"]],
                "redirect_uri": [REDIRECT],
                "response_type": ["code"],
                "code_challenge": [challenge],
                "code_challenge_method": ["S256"],
                "state": ["s"],
            },
            origin=ORIGIN,
            source="198.51.100.1",
            user_agent="t",
        )
    assert world.client.post(f"/api/v1/approvals/{filed.approval_id}/approve").status_code == 200
    later = service.now() + timedelta(seconds=service.APPROVAL_PENDING_SECONDS + 1)
    monkeypatch.setattr(service, "now", lambda: later)
    with world.session() as session:
        location = service.continue_request(session, filed.handle, origin=ORIGIN)
        codes = session.execute(sa.text("SELECT count(*) FROM mf_mcp_codes")).scalar_one()
        assert service.status(session, filed.handle)["status"] == "expired"
    assert location.startswith(REDIRECT) and "error=access_denied" in location
    assert "code=" not in location
    assert codes == 0


def _approved_request(world: World) -> Any:
    _, challenge = _pkce()
    with world.session() as session:
        client = service.register(
            session, {"redirect_uris": [REDIRECT]}, source="198.51.100.1", user_agent="t"
        )
        filed = service.authorize(
            session,
            {
                "client_id": [client["client_id"]],
                "redirect_uri": [REDIRECT],
                "response_type": ["code"],
                "code_challenge": [challenge],
                "code_challenge_method": ["S256"],
                "state": ["s"],
            },
            origin=ORIGIN,
            source="198.51.100.1",
            user_agent="t",
        )
    assert world.client.post(f"/api/v1/approvals/{filed.approval_id}/approve").status_code == 200
    return filed


def test_a_continue_at_the_exact_expiry_mints_no_code(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 2026-12-02: the window is half-open; at expires_at itself the approval is spent."""
    filed = _approved_request(world)
    with world.session() as session:
        expires = session.execute(
            sa.text("SELECT expires_at FROM mf_mcp_auth_requests WHERE approval_id = :a"),
            {"a": filed.approval_id},
        ).scalar_one()
    if isinstance(expires, str):
        expires = datetime.fromisoformat(expires)
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=UTC)
    monkeypatch.setattr(service, "now", lambda: expires)
    with world.session() as session:
        location = service.continue_request(session, filed.handle, origin=ORIGIN)
    assert "error=access_denied" in location and "code=" not in location
    assert world.count("mf_mcp_codes") == 0


def test_the_claim_itself_refuses_a_late_request(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 2026-12-02: the claim UPDATE carries the window on its own, so a reader that settled
    the row as approved just before expiry still cannot mint after it."""
    filed = _approved_request(world)
    later = service.now() + timedelta(seconds=service.APPROVAL_PENDING_SECONDS + 1)
    monkeypatch.setattr(service, "now", lambda: later)
    monkeypatch.setattr(service, "_settle", lambda session, row, at: "approved")
    with world.session() as session, pytest.raises(service.OAuthError):
        service.continue_request(session, filed.handle, origin=ORIGIN)
    assert world.count("mf_mcp_codes") == 0
