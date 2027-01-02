"""miWorkbench, as miForge's WSP provider reads it (feature 016; P41, P54).

Only what phase 1 needs: the bundle's LIVE sensitivity at push time
(``GET /api/v1/wsp/bundles/{bundle_id}/sensitivity``, which recomputes the most sensitive value
from miDataworks and the marks). Unset, unreachable or malformed reads as ``unknown`` - the
caller treats that as sensitive, so an outage can only refuse an external session, never admit
one. The bundle import and the scorer join this module with FTASKS 7.5 and 13.x.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

log = logging.getLogger(__name__)

SENSITIVITY_VALUES = ("sensitive", "not_sensitive", "unknown")
TIMEOUT = httpx.Timeout(10.0, connect=5.0)


def read_bundle_sensitivity(bundle_id: str, *, base_url: str | None = None) -> str:
    """The live value, or ``unknown``. Review OR3-016-5 (2026-11-16): every ``unknown`` logs WHY
    (``wsp_sensitivity_unread``: the URL unset, unreachable, an HTTP status, or a malformed answer),
    so the operator can tell an outage from a sensitive bundle. The value stays fail-closed."""
    from wsp.settings import get_wsp_settings

    url = base_url if base_url is not None else get_wsp_settings().miworkbench_api_url
    if not url:
        return _unread(bundle_id, "MIWORKBENCH_API_URL is unset")
    path = f"/api/v1/wsp/bundles/{quote(bundle_id, safe='')}/sensitivity"
    try:
        with httpx.Client(base_url=url.rstrip("/"), timeout=TIMEOUT, trust_env=False) as client:
            response = client.get(path)
    except httpx.HTTPError as exc:
        return _unread(bundle_id, f"miWorkbench is unreachable ({type(exc).__name__})")
    if response.status_code != 200:
        return _unread(bundle_id, f"miWorkbench answered HTTP {response.status_code}")
    try:
        document = response.json()
    except ValueError:
        return _unread(bundle_id, "miWorkbench's answer is not JSON")
    # A list, a string or a number is malformed too: only an object's ``value`` is read.
    value = document.get("value") if isinstance(document, dict) else None
    if value not in SENSITIVITY_VALUES:
        return _unread(bundle_id, "miWorkbench's answer has no known value")
    return str(value)


def _unread(bundle_id: str, cause: str) -> str:
    log.warning(
        "bundle sensitivity read as unknown: %s",
        cause,
        extra={"code": "wsp_sensitivity_unread", "bundle_id": bundle_id, "cause": cause},
    )
    return "unknown"


# ----------------------------------------------------------------- the bundle half (FTASKS 7.5)
#
# miForge PULLS a bundle (P29): the manifest, then each ``files[]`` entry by name, from its OWN
# configured ``MIWORKBENCH_API_URL``. No request carries a URL from a caller, and no request
# carries ``X-Miforge-Agent`` (P31): the client is built with no default headers but httpx's own.

BUNDLE_TIMEOUT = httpx.Timeout(120.0, connect=5.0)
CHUNK = 1 << 20


class FetchFailed(Exception):  # noqa: N818 - a refusal, like core.errors.Refusal
    """``wsp_bundle_fetch_failed``: an error answer, or a digest that disagrees (names the file)."""

    def __init__(self, message: str, name: str | None = None) -> None:
        self.name = name
        super().__init__(message)


def bundle_client(base_url: str, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    return httpx.Client(
        base_url=base_url.rstrip("/"),
        timeout=BUNDLE_TIMEOUT,
        trust_env=False,
        follow_redirects=False,
        transport=transport,
    )


def fetch_bundle_manifest(client: httpx.Client, bundle_id: str) -> dict[str, Any]:
    try:
        response = client.get(f"/api/v1/wsp/bundles/{quote(bundle_id, safe='')}")
    except httpx.HTTPError as exc:
        raise FetchFailed("miWorkbench did not answer the manifest request") from exc
    if response.status_code != 200:
        raise FetchFailed(f"miWorkbench answered {response.status_code} for the manifest")
    try:
        document = response.json()
    except ValueError as exc:
        raise FetchFailed("the manifest is not JSON") from exc
    if not isinstance(document, dict):
        raise FetchFailed("the manifest is not a JSON object")
    return document


def fetch_bundle_summary(client: httpx.Client, bundle_id: str) -> dict[str, Any]:
    """``GET /api/v1/wsp/bundles/{id}/summary``: the bundle's row as miWorkbench's operator sees it
    (``status``, ``bundle_sha256``; no file names). An import named by id alone reads its digest
    here (2026-12-21, the UI/MCP import gap). A 404 raises ``FetchFailed`` with
    ``name="not_found"``, so the caller can answer ``wsp_bundle_not_found``."""
    try:
        response = client.get(f"/api/v1/wsp/bundles/{quote(bundle_id, safe='')}/summary")
    except httpx.HTTPError as exc:
        raise FetchFailed("miWorkbench did not answer the bundle summary request") from exc
    if response.status_code == 404:
        raise FetchFailed(f"miWorkbench has no bundle {bundle_id}", name="not_found")
    if response.status_code != 200:
        raise FetchFailed(f"miWorkbench answered {response.status_code} for the bundle summary")
    try:
        document = response.json()
    except ValueError as exc:
        raise FetchFailed("the bundle summary is not JSON") from exc
    if not isinstance(document, dict):
        raise FetchFailed("the bundle summary is not a JSON object")
    return document


def fetch_bundle_file(
    client: httpx.Client,
    bundle_id: str,
    name: str,
    *,
    expected_sha256: str,
    expected_bytes: int,
    dest: Path,
) -> None:
    """Stream one file to ``dest``; its ``X-Content-SHA256`` must equal the manifest's digest AND
    the digest of the bytes received, and its size the manifest's (FR-016.1)."""
    import hashlib
    import hmac

    path = f"/api/v1/wsp/bundles/{quote(bundle_id, safe='')}/files/{quote(name, safe='')}"
    digest = hashlib.sha256()
    size = 0
    try:
        with client.stream("GET", path) as response:
            if response.status_code != 200:
                raise FetchFailed(f"miWorkbench answered {response.status_code} for {name}", name)
            header = response.headers.get("X-Content-SHA256", "").lower()
            if not hmac.compare_digest(header, expected_sha256):
                raise FetchFailed(f"{name}: X-Content-SHA256 disagrees with the manifest", name)
            with dest.open("xb") as out:
                for chunk in response.iter_bytes(CHUNK):
                    size += len(chunk)
                    if size > expected_bytes:
                        raise FetchFailed(f"{name}: more bytes than the manifest declares", name)
                    digest.update(chunk)
                    out.write(chunk)
    except httpx.HTTPError as exc:
        raise FetchFailed(f"miWorkbench did not answer for {name}", name) from exc
    if size != expected_bytes:
        raise FetchFailed(f"{name}: {size} bytes, the manifest declares {expected_bytes}", name)
    if not hmac.compare_digest(digest.hexdigest(), header):
        raise FetchFailed(f"{name}: the bytes disagree with X-Content-SHA256", name)


# ----------------------------------------------------------------- the scorer (FTASKS 13.5)
#
# ``POST /api/v1/wsp/score`` (FR-016.26, P29): miWorkbench scores the heads miForge proposes on
# held-out rows miForge never sees. ONE call per evaluation, to miForge's own configured base URL
# (no URL from a caller), with no ``X-Miforge-Agent`` (the scorer refuses agents; P31). The
# request is validated against the vendored contract before it is sent and the answer after it
# arrives; a refusal is dispatched on the BODY's code, so a ``scorer_busy`` body under 409 still
# reads as busy (P64, R3B-9).

SCORING_SCHEMA = "miworkbench-wsp-scoring-v1.json"
SCORE_PATH = "/api/v1/wsp/score"
#: How much longer the client waits than miWorkbench's own score deadline (fix 2026-11-22, D128
#: round 7: the two were both 600 s, so every slow score read ``scorer_unreachable`` instead of
#: miWorkbench's explicit 503 ``score_timeout``). The deadline is ``WSP_SCORER_DEADLINE_S``.
SCORE_MARGIN_S = 60.0


def score_timeout(deadline_s: float) -> httpx.Timeout:
    """The scorer client's timeout: the scorer's deadline plus :data:`SCORE_MARGIN_S`, in every
    phase but the connect, so miWorkbench answers ``score_timeout`` before the client gives up."""
    return httpx.Timeout(float(deadline_s) + SCORE_MARGIN_S, connect=5.0)


class ScoreRefused(Exception):  # noqa: N818 - a refusal, like core.errors.Refusal
    """The scorer did not give a valid answer: ``code`` is miWorkbench's refusal code, or
    ``scorer_unreachable`` / ``scorer_contract_invalid`` for a transport or shape failure."""

    def __init__(
        self, code: str, message: str, status: int | None = None, body: Any = None
    ) -> None:
        super().__init__(message)
        self.code, self.status, self.body = code, status, body


#: The J-Lens request kind (``wsp.evaluate.JLENS_REQUEST_KIND``; a test pins the two equal).
JLENS_REQUEST_KIND = "miworkbench.jlens-wsp-score-request/v1"
#: Feature 034 (``wsp.evaluate.NONLINEAR_REQUEST_KIND``; a test pins the two equal). The vendored
#: scoring contract carries miWorkbench 071's nonlinear pair (re-vendored at 034 FTASKS 17.2).
NONLINEAR_REQUEST_KIND = "miworkbench.nonlinear-wsp-score-request/v1"
#: Request kind -> the contract parts its request and its answer are checked against; any other
#: kind is the linear pair. The nonlinear part names are 071's plan, re-read at 034-2.
SCORING_PARTS: dict[str, tuple[str, str]] = {
    JLENS_REQUEST_KIND: ("jlens_request", "jlens_response"),
    NONLINEAR_REQUEST_KIND: ("nonlinear_request", "nonlinear_response"),
}
LINEAR_PARTS = ("request", "response")


def _scoring_validator(part: str) -> Any:
    import json

    from jsonschema import Draft202012Validator

    from wsp.schemas import schema_dir

    document = json.loads((schema_dir() / SCORING_SCHEMA).read_text(encoding="utf-8"))
    if part not in document:
        # A vendored contract without the part this kind names (e.g. a stale copy): a request of
        # that kind is never sent unchecked.
        raise ScoreRefused(
            "scorer_contract_invalid",
            f"the vendored scoring contract has no {part!r} part; nothing was sent",
        )
    return Draft202012Validator(document[part])


def _shape_errors(part: str, document: Any) -> list[str]:
    return sorted(e.message for e in _scoring_validator(part).iter_errors(document))[:5]


def refusal_of(body: Any) -> dict[str, Any] | None:
    """The refusal object inside an error answer: ``{"detail": {...}}`` (miWorkbench's real shape,
    FastAPI's ``HTTPException`` with a dict ``detail``), ``{"error": {...}}`` (miForge's own
    envelope) or a bare ``{"code": ...}``. Found 2026-11-19 (016-P2): the client read only the
    last two, so every real refusal - ``scorer_busy`` and the budget's 409 included - read as
    ``scorer_unreachable``; ``contract/test_scoring_metric_guard_cross_repo.py`` now feeds it the
    bodies miWorkbench's own handler writes."""
    if not isinstance(body, dict):
        return None
    for key in ("detail", "error"):
        inner = body.get(key)
        if isinstance(inner, dict) and isinstance(inner.get("code"), str):
            return inner
    return body if isinstance(body.get("code"), str) else None


def scorer_client(
    base_url: str, transport: httpx.BaseTransport | None = None, *, deadline_s: float
) -> httpx.Client:
    """The scorer's client: miForge's OWN configured base URL, no default headers (so never
    ``X-Miforge-Agent``), no redirects, no proxy from the environment, and a timeout past the
    scorer's own deadline (:func:`score_timeout`)."""
    return httpx.Client(
        base_url=base_url.rstrip("/"),
        timeout=score_timeout(deadline_s),
        trust_env=False,
        follow_redirects=False,
        transport=transport,
    )


#: The statuses that mean a proxy could not reach the scorer; any other status without a code
#: is ``http_<status>``.
UNREACHABLE_STATUSES = frozenset({502, 503, 504})


def score(client: httpx.Client, request: dict[str, Any]) -> dict[str, Any]:
    """One scoring call; the validated answer, or :class:`ScoreRefused`."""
    # Feature 025 (FR-025.11): a J-Lens call is checked against the contract's J-Lens parts;
    # feature 034: a nonlinear call against the nonlinear parts (:data:`SCORING_PARTS`).
    request_part, response_part = SCORING_PARTS.get(str(request.get("kind")), LINEAR_PARTS)
    errors = _shape_errors(request_part, request)
    if errors:
        raise ScoreRefused("scorer_contract_invalid", f"the request breaks the contract: {errors}")
    try:
        response = client.post(SCORE_PATH, json=request)
    except httpx.HTTPError as exc:
        raise ScoreRefused("scorer_unreachable", f"{type(exc).__name__}") from exc
    try:
        body = response.json()
    except ValueError:
        body = None
    if response.status_code != 200:
        error = refusal_of(body)
        code = error.get("code") if error is not None else None
        # A status with no refusal code is named by its status (2026-12-22: a 413 from the body
        # cap read ``scorer_unreachable``, which sent the diagnosis to the network); only a
        # gateway's 502/503/504 is an unreachable scorer.
        fallback = (
            "scorer_unreachable"
            if response.status_code in UNREACHABLE_STATUSES
            else f"http_{response.status_code}"
        )
        raise ScoreRefused(
            str(code or fallback),
            f"the scorer answered {response.status_code}",
            status=response.status_code,
            body=body,
        )
    if not isinstance(body, dict) or _shape_errors(response_part, body):
        raise ScoreRefused("scorer_contract_invalid", "the answer breaks the contract", 200, body)
    return body


# ----------------------------------------------------------------- the J-Lens gate (feature 026)
#
# A fold rests on miWorkbench's RECORDED gate for the lens and on the intervention record with its
# control (FR-026.1-.3; ADR-010: this module is miForge's one miWorkbench call site). Read-only
# GETs, to miForge's own configured URL, never a URL or a gate from a request (IC-2), validated
# against the vendored answer contract ``miworkbench-answers-v1.json``. Unset is a named refusal
# (the plan files nothing), never a defaulted gate.

GATE_SERVICE = "miworkbench"
GATE_NOT_CONFIGURED = "miworkbench_not_configured"
GATE_UNREACHABLE = "miworkbench_unreachable"
GATE_REFUSED = "miworkbench_refused"
GATE_CONTRACT_INVALID = "miworkbench_contract_invalid"
ANSWERS_CONTRACT = "miworkbench-answers-v1.json"
GATE_ROUTE = "GET /api/v1/jlens/artifacts/{slug}/gate"
INTERVENTIONS_ROUTE = "GET /api/v1/jlens/artifacts/{slug}/interventions"
PUBLICATIONS_ROUTE = "GET /api/v1/jlens/artifacts/{slug}/publications"
DOCUMENT_ROUTE = "GET /api/v1/jlens/artifacts/{slug}/document"

#: Tests script miWorkbench through this transport; ``None`` is the network.
_transport: httpx.BaseTransport | None = None


def _answers_contract() -> dict[str, Any]:
    import json

    from core.errors import refuse
    from schemas.answers_contract import schema_dir

    path = schema_dir() / ANSWERS_CONTRACT
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise refuse(
            GATE_CONTRACT_INVALID,
            f"miWorkbench's answer contract is not vendored at {path.name}.",
            service=GATE_SERVICE,
        ) from exc


def _route_errors(route: str, body: Any) -> list[str]:
    from jsonschema import Draft202012Validator

    from core.errors import refuse

    document = _answers_contract()
    answer = (document.get("responses") or {}).get(route, {}).get("200")
    if not isinstance(answer, dict):
        raise refuse(
            GATE_CONTRACT_INVALID,
            f"the vendored miWorkbench contract declares no {route}.",
            service=GATE_SERVICE,
        )
    schema = {"$defs": document.get("$defs", {}), **answer}
    return sorted(e.message for e in Draft202012Validator(schema).iter_errors(body))[:5]


def _get(path: str, *, route: str | None, base_url: str | None) -> Any:
    from core.errors import refuse
    from wsp.settings import get_wsp_settings

    url = base_url if base_url is not None else get_wsp_settings().miworkbench_api_url
    if not url:
        raise refuse(
            GATE_NOT_CONFIGURED,
            "MIWORKBENCH_API_URL is unset, so the lens's recorded gate cannot be read. Nothing "
            "is folded without it; set the URL in Settings.",
            service=GATE_SERVICE,
        )
    try:
        with httpx.Client(
            base_url=url.rstrip("/"),
            timeout=TIMEOUT,
            trust_env=False,
            follow_redirects=False,
            transport=_transport,
        ) as client:
            response = client.get(path)
    except httpx.HTTPError as exc:
        raise refuse(
            GATE_UNREACHABLE,
            f"miWorkbench did not answer ({type(exc).__name__}).",
            service=GATE_SERVICE,
        ) from exc
    try:
        body: Any = response.json()
    except ValueError:
        body = None
    if response.status_code != 200:
        inner = refusal_of(body)
        raise refuse(
            GATE_REFUSED,
            f"miWorkbench answered HTTP {response.status_code}.",
            service=GATE_SERVICE,
            status=response.status_code,
            miworkbench_code=str(inner["code"]) if inner else None,
        )
    if route is not None:
        errors = _route_errors(route, body)
        if errors:
            raise refuse(
                GATE_CONTRACT_INVALID,
                f"miWorkbench's answer breaks the contract for {route}: {errors}",
                service=GATE_SERVICE,
            )
    return body


def read_jlens_gate(slug: str, *, base_url: str | None = None) -> dict[str, Any] | None:
    """The lens's recorded gate (``GateResponse``), or ``None`` when none is recorded."""
    body = _get(
        f"/api/v1/jlens/artifacts/{quote(slug, safe='')}/gate",
        route=GATE_ROUTE,
        base_url=base_url,
    )
    return body if isinstance(body, dict) else None


def read_intervention_records(slug: str, *, base_url: str | None = None) -> dict[str, Any]:
    """``{slug, lens_sha256, records}``: the intervention records beside the lens."""
    body = _get(
        f"/api/v1/jlens/artifacts/{quote(slug, safe='')}/interventions",
        route=INTERVENTIONS_ROUTE,
        base_url=base_url,
    )
    return dict(body)


def read_lens_document(slug: str, *, base_url: str | None = None) -> dict[str, Any]:
    """The lens's portable document. Its schema is the external jspace contract, so only its
    object shape is checked here; the caller reads ``weights_identity`` and refuses its absence."""
    from core.errors import refuse

    body = _get(
        f"/api/v1/jlens/artifacts/{quote(slug, safe='')}/document", route=None, base_url=base_url
    )
    if not isinstance(body, dict):
        raise refuse(
            GATE_CONTRACT_INVALID, "the lens document is not an object.", service=GATE_SERVICE
        )
    return body


def read_lens_publications(slug: str, *, base_url: str | None = None) -> list[dict[str, Any]]:
    """The lens's Hub publications (``PublicationRecord`` list), validated against the contract."""
    body = _get(
        f"/api/v1/jlens/artifacts/{quote(slug, safe='')}/publications",
        route=PUBLICATIONS_ROUTE,
        base_url=base_url,
    )
    return [dict(p) for p in body] if isinstance(body, list) else []
