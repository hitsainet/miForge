"""miServer's J-Lens status, read for ``jlens_impact`` (024 FR-024.8; ADR-010, ADR-030).

**One outbound call site, one read.** ``GET /api/jlens/status`` (miServer 046 FR-046.24; 047 adds
``watchlists``, 048 ``profiles``) tells miForge which J-Lens watchlists are armed and which
intervention profiles are active, so an attach approval can say what will go stale
(:mod:`services.jlens_impact`, the only caller). It is **not** a weights operation, so it lives
here and not in ``training/hotupdate/`` (ADR-022's fence, ``test_hotupdate_fence.py``), and this
module imports nothing from that package.

* **Unset is normal** (ADR-010): with ``MISERVER_BASE_URL`` blank :func:`jlens_status` returns
  ``None`` and makes no call.
* **Refusals by name:** :data:`UNREACHABLE` (no answer), :data:`REFUSED` (a non-200, the body's own
  code in ``details``), :data:`CONTRACT_INVALID` (an answer, or the vendored contract, that does not
  hold the route's declared shape).
* **The answer is validated** against miServer's published answer contract
  (``docs/schemas/miserver-answers-v1.json``, key ``GET /api/jlens/status``). Until miServer 046
  publishes that route and miForge vendors it (024 tasks 8.1 and 9.2), the contract has no such
  key and every read refuses :data:`CONTRACT_INVALID`: the impact reads ``unknown``, which is
  honest, and the approval is still filed (D16).
"""

from __future__ import annotations

import json
import urllib.parse
from typing import Any

import httpx

from core.errors import refuse

SERVICE = "miserver"
NOT_CONFIGURED = f"{SERVICE}_not_configured"
UNREACHABLE = f"{SERVICE}_unreachable"
REFUSED = f"{SERVICE}_refused"
CONTRACT_INVALID = f"{SERVICE}_contract_invalid"

#: The vendored miServer answer contract and the route's key in its ``responses``.
CONTRACT = "miserver-answers-v1.json"
JLENS_STATUS_ROUTE = "GET /api/jlens/status"
#: The path, typed once; ``test_miserver_client.py`` pins it to :data:`JLENS_STATUS_ROUTE`.
JLENS_STATUS_PATH = "/api/jlens/status"
TIMEOUT_SECONDS = 10.0

#: The transport every read uses when none is passed (tests script miServer through it, as
#: ``training/hotupdate/attach.py`` does with its own ``_transport``). ``None`` is the network.
_transport: httpx.BaseTransport | None = None


def base_url() -> str | None:
    """``MISERVER_BASE_URL`` with runtime overrides applied, or ``None`` when blank."""
    from core.runtime_settings import effective_settings

    configured = effective_settings().millm_base_url
    if configured is None or not configured.strip():
        return None
    parsed = urllib.parse.urlsplit(configured)
    if parsed.username or parsed.password:
        # Defence in depth: ``core.config`` refuses this first. The host only, never the value.
        raise refuse(
            f"{SERVICE}_url_carries_credentials",
            f"MISERVER_BASE_URL contains a username or password; remove it. Host: "
            f"{parsed.hostname!r}.",
            service=SERVICE,
        )
    return configured


def contract() -> dict[str, Any]:
    """The vendored miServer answer contract, or :data:`CONTRACT_INVALID` when it is absent."""
    from schemas.answers_contract import schema_dir

    path = schema_dir() / CONTRACT
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise refuse(
            CONTRACT_INVALID,
            f"miServer's answer contract is not vendored at {path.name}; the J-Lens status "
            "cannot be checked, so it is not read.",
            service=SERVICE,
        ) from exc


def status_schema(document: dict[str, Any] | None = None) -> dict[str, Any]:
    """The JSON schema of the route's 200 answer, with the contract's ``$defs``."""
    document = contract() if document is None else document
    answer = (document.get("responses") or {}).get(JLENS_STATUS_ROUTE, {}).get("200")
    if not isinstance(answer, dict):
        raise refuse(
            CONTRACT_INVALID,
            f"the vendored miServer contract declares no {JLENS_STATUS_ROUTE}; miServer 046 "
            "publishes it, and miForge re-vendors it.",
            service=SERVICE,
        )
    return {"$defs": document.get("$defs", {}), **answer}


def _shape_errors(schema: dict[str, Any], body: Any) -> list[str]:
    from jsonschema import Draft202012Validator

    return sorted(e.message for e in Draft202012Validator(schema).iter_errors(body))[:5]


def jlens_status(
    *, transport: httpx.BaseTransport | None = None, timeout: float = TIMEOUT_SECONDS
) -> dict[str, Any] | None:
    """miServer's J-Lens status (the envelope's ``data``), or ``None`` when miServer is unset.

    One GET per call. Raises :class:`core.errors.Refusal` with :data:`UNREACHABLE`,
    :data:`REFUSED` or :data:`CONTRACT_INVALID`.
    """
    url = base_url()
    if url is None:
        return None
    schema = status_schema()
    try:
        with httpx.Client(
            base_url=url.rstrip("/"),
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
            transport=transport if transport is not None else _transport,
        ) as client:
            response = client.get(JLENS_STATUS_PATH)
    except httpx.HTTPError as exc:
        raise refuse(
            UNREACHABLE,
            f"miServer did not answer its J-Lens status ({type(exc).__name__}).",
            service=SERVICE,
        ) from exc
    try:
        body: Any = response.json()
    except ValueError:
        body = None
    if response.status_code != 200:
        error = body.get("error") if isinstance(body, dict) else None
        code = error.get("code") if isinstance(error, dict) else None
        raise refuse(
            REFUSED,
            f"miServer answered HTTP {response.status_code} for its J-Lens status.",
            service=SERVICE,
            status=response.status_code,
            miserver_code=str(code) if code else None,
        )
    errors = _shape_errors(schema, body)
    if errors or not isinstance(body, dict) or not isinstance(body.get("data"), dict):
        raise refuse(
            CONTRACT_INVALID,
            f"miServer's J-Lens status does not hold its published shape: {errors}",
            service=SERVICE,
        )
    return dict(body["data"])


#: Feature 026 (FR-026.4): one served profile, read for a fold plan.
JLENS_PROFILE_ROUTE = "GET /api/jlens/profiles/{profile_id}"


def jlens_profile(
    profile_id: str,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout: float = TIMEOUT_SECONDS,
) -> dict[str, Any] | None:
    """One J-Lens intervention profile (``JLensProfileDetail``), or ``None`` when miServer is
    unset. One GET. Refuses as :func:`jlens_status` does."""
    url = base_url()
    if url is None:
        return None
    document = contract()
    answer = (document.get("responses") or {}).get(JLENS_PROFILE_ROUTE, {}).get("200")
    if not isinstance(answer, dict):
        raise refuse(
            CONTRACT_INVALID,
            f"the vendored miServer contract declares no {JLENS_PROFILE_ROUTE}.",
            service=SERVICE,
        )
    schema = {"$defs": document.get("$defs", {}), **answer}
    try:
        with httpx.Client(
            base_url=url.rstrip("/"),
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
            transport=transport if transport is not None else _transport,
        ) as client:
            response = client.get(f"/api/jlens/profiles/{urllib.parse.quote(profile_id, safe='')}")
    except httpx.HTTPError as exc:
        raise refuse(
            UNREACHABLE,
            f"miServer did not answer for profile {profile_id!r} ({type(exc).__name__}).",
            service=SERVICE,
        ) from exc
    try:
        body: Any = response.json()
    except ValueError:
        body = None
    if response.status_code != 200:
        error = body.get("error") if isinstance(body, dict) else None
        code = error.get("code") if isinstance(error, dict) else None
        raise refuse(
            REFUSED,
            f"miServer answered HTTP {response.status_code} for profile {profile_id!r}.",
            service=SERVICE,
            status=response.status_code,
            miserver_code=str(code) if code else None,
        )
    errors = _shape_errors(schema, body)
    if errors or not isinstance(body, dict) or not isinstance(body.get("data"), dict):
        raise refuse(
            CONTRACT_INVALID,
            f"miServer's profile answer does not hold its published shape: {errors}",
            service=SERVICE,
        )
    return dict(body["data"])
