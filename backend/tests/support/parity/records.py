"""The parity guard's exemption records (ENH-014 PW0 Q-B1 a, Q-B2 a; FR-11 to FR-15).

One record exempts one SIDE (``ui`` or ``mcp``) of one served write route, or of one field of a
PATCH or PUT route, and it says why in a form the guard CHECKS, never only in words:

- ``OPERATOR_ONLY``: the route refuses an agent. ``backing`` holds the refusal ``code``, a minimal
  request ``body`` and the dotted ``service`` the route would call (or ``None`` where the handler
  calls none). ``tests/integration/parity/test_operator_only_driven.py`` drives the live app with
  ``X-Miforge-Agent`` and requires the 403, the code, no call of ``service`` and no row changed.
- ``INTERNAL``: another app calls the route. ``backing`` names the ``repo``, the ``module`` and the
  ``function`` that sends it, and the module that ``called_from``; the guard resolves the call by
  AST from the sibling read as data (FR-13).
- ``COVERED``: twin routes reach the same service (D13; PW0 FR-14, built by the train PW4 review
  on the operator's ruling ENH014-PW4-G2G3). ``backing`` names the ``twin`` routes and the dotted
  ``service`` every one of them must call. The guard requires each twin to have the record's side;
  ``tests/integration/parity/test_covered_driven.py`` drives the record's route and each twin with
  that function replaced, everywhere it is bound, by a recorder, and requires exactly one call
  each with equivalent arguments.
- ``DECISION``: ``backing["decision"]`` names a row of the PADR's "Parity decisions" table that
  names this route (FR-15).

``source`` is the sweep row (``sweep 46``), the BRD decision (``D5``) or a dated decision; a source
starting ``PD-`` must resolve in the PADR table too. Paths are normalised: ``/api/v1/runs/{}``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

Side = Literal["ui", "mcp"]
Kind = Literal["OPERATOR_ONLY", "INTERNAL", "COVERED", "DECISION"]
SIDES: tuple[Side, ...] = ("ui", "mcp")
KINDS: tuple[Kind, ...] = ("OPERATOR_ONLY", "INTERNAL", "COVERED", "DECISION")


@dataclass(frozen=True)
class Exemption:
    method: str
    path: str
    field: str | None
    side: Side
    kind: Kind
    backing: Mapping[str, Any] = field(hash=False, compare=False)
    reason: str = field(compare=False)
    source: str = field(compare=False)

    @property
    def entry(self) -> tuple[str, str, str | None, str]:
        return (self.method, self.path, self.field, self.side)


def _agent_refused(
    method: str,
    path: str,
    code: str,
    *,
    service: str | None,
    body: Any,
    path_values: Mapping[str, str] | None = None,
    reason: str,
    source: str,
) -> Exemption:
    return Exemption(
        method=method,
        path=path,
        field=None,
        side="mcp",
        kind="OPERATOR_ONLY",
        backing={
            "code": code,
            "service": service,
            "body": body,
            "path_values": dict(path_values or {}),
        },
        reason=reason,
        source=source,
    )


def _covered(
    method: str,
    path: str,
    twins: tuple[tuple[str, str], ...],
    service: str,
    *,
    reason: str,
    source: str,
) -> Exemption:
    return Exemption(
        method=method,
        path=path,
        field=None,
        side="ui",
        kind="COVERED",
        backing={"twin": [list(t) for t in twins], "service": service},
        reason=reason,
        source=source,
    )


_DECIDE = (
    "The operator decides an approval in miForge's Approvals view; an agent is refused "
    "403 agent_cannot_decide (FR-012.13), so a tool would always fail."
)
_PURGE = (
    "A purge is a permanent delete the operator alone may run (operator decision 2026-10-20); "
    "the purge router refuses an agent 403 purge_operator_only."
)
_CLIENTS = (
    "Connected clients are the operator's (ENH-015 FR-17, BR-10): listing, revoking and issuing "
    "keys refuse an agent 403 mcp_clients_operator_only, and no tool may mint or revoke access."
)


def _decision(method: str, path: str, side: str, decision: str, reason: str) -> Exemption:
    return Exemption(
        method=method,
        path=path,
        field=None,
        side=side,  # type: ignore[arg-type]
        kind="DECISION",
        backing={"decision": decision},
        reason=reason,
        source=decision,
    )


_AS = (
    "An OAuth protocol route of the MCP authorization server (ENH-015 D1): the MCP client calls it "
    "while it connects itself; the UI and the tools never do (BR-10)."
)
_POD = (
    "The MCP pod's own call to the backend (ENH-015 P0 §3), on a path no Ingress routes; the UI "
    "and the tools never call it."
)

_ENDPOINT = (
    "An editor endpoint's settings and its removal are the operator's (FR-016.16, FR-018.8); "
    "the operator router refuses an agent 403 wsp_endpoint_operator_only."
)

_HF_TOKEN = (
    "The Hugging Face token is the operator's secret (2026-12-24, after miServer 034; ENH-014 PW1 "
    "D1): saving and clearing it refuse an agent 403 settings_operator_only, and no tool may "
    "carry a token (test_hf_token_setting.py: test_no_tool_accepts_a_token_argument). An agent "
    "reads the status and tests the saved token (forge_get_hf_token_status, forge_test_hf_token)."
)

#: Every exemption. Order is irrelevant; the guard sorts.
EXEMPTIONS: tuple[Exemption, ...] = (
    # ---- approvals: the operator decides (sweep rows 2 to 4) ----
    _agent_refused(
        "POST",
        "/api/v1/approvals/{}/approve",
        "agent_cannot_decide",
        service="services.approval_service:approve",
        body=None,
        path_values={"approval_id": "apr_" + "0" * 32},
        reason=_DECIDE,
        source="sweep 3",
    ),
    _agent_refused(
        "POST",
        "/api/v1/approvals/{}/reject",
        "agent_cannot_decide",
        service="services.approval_service:reject",
        body={"reason": "no"},
        path_values={"approval_id": "apr_" + "0" * 32},
        reason=_DECIDE,
        source="sweep 4",
    ),
    _agent_refused(
        "POST",
        "/api/v1/approvals/approve-batch",
        "agent_cannot_decide",
        service="services.approval_service:approve_batch",
        body={"approval_ids": ["apr_" + "0" * 32]},
        reason=_DECIDE,
        source="sweep 2",
    ),
    # ---- Connected clients: the operator's (ENH-015 FR-17) ----
    _agent_refused(
        "POST",
        "/api/v1/mcp-clients/{}/revoke",
        "mcp_clients_operator_only",
        service="services.mcp_auth.service:revoke_client",
        body=None,
        path_values={"client_id": "mfg_cl_AAAAAAAAAAAAAAAAAAAAAA"},
        reason=_CLIENTS,
        source="ENH-015 FR-17",
    ),
    _agent_refused(
        "POST",
        "/api/v1/mcp-clients/keys",
        "mcp_clients_operator_only",
        service="services.mcp_auth.service:issue_key",
        body={"client_name": "agent-made"},
        reason=_CLIENTS,
        source="ENH-015 FR-17",
    ),
    # ---- the MCP authorization server's protocol routes and the pod's calls (ENH-015) ----
    *(
        _decision(method, path, side, decision, reason)
        for method, path, decision, reason in (
            ("POST", "/register", "PD-ENH015-AS", _AS),
            ("POST", "/token", "PD-ENH015-AS", _AS),
            ("POST", "/revoke", "PD-ENH015-AS", _AS),
            ("POST", "/internal/mcp-auth/introspect", "PD-ENH015-POD", _POD),
            ("POST", "/internal/mcp-auth/legacy-uses", "PD-ENH015-POD", _POD),
        )
        for side in ("ui", "mcp")
    ),
    # ---- purge: operator-only permanent deletes (sweep rows 20, 21, 24, 29, 30, 40) ----
    _agent_refused(
        "POST",
        "/api/v1/runs/purge/plan",
        "purge_operator_only",
        service="services.purge.service:plan_runs",
        body={"ids": ["run-archived"]},
        reason=_PURGE,
        source="sweep 30",
    ),
    _agent_refused(
        "POST",
        "/api/v1/runs/purge",
        "purge_operator_only",
        service="services.purge.service:purge_many",
        body={"ids": ["run-archived"], "reason": "tidy"},
        reason=_PURGE,
        source="sweep 29",
    ),
    _agent_refused(
        "POST",
        "/api/v1/parts/purge/plan",
        "purge_operator_only",
        service="services.purge.service:plan_parts",
        body={"ids": ["part-x"]},
        reason=_PURGE,
        source="sweep 21",
    ),
    _agent_refused(
        "POST",
        "/api/v1/parts/purge",
        "purge_operator_only",
        service="services.purge.service:purge_many",
        body={"ids": ["part-x"]},
        reason=_PURGE,
        source="sweep 20",
    ),
    # ---- COVERED: the UI reaches the same service through twin routes (ENH014-PW4-G2G3) ----
    _covered(
        "POST",
        "/api/v1/packs",
        (("POST", "/api/v1/pack-drafts/{}/commit"), ("POST", "/api/v1/packs/import")),
        "packs.registry:index",
        reason=(
            "The UI makes a pack version by committing a draft or importing a document; both "
            "index it through the registry as creating one from a full document does."
        ),
        source="sweep 15; ENH014-PW4-G2G3",
    ),
    _covered(
        "POST",
        "/api/v1/selectors/evaluate",
        (
            ("POST", "/api/v1/pack-drafts/{}/dry-run"),
            ("POST", "/api/v1/pack-drafts/{}/samples/{}/score"),
        ),
        "services.selectors.service:evaluate",
        reason=(
            "The UI evaluates a selector on completions through Onboard's dry-run and scored "
            "panel; both call the selector service's evaluate, as the bare route does."
        ),
        source="sweep 42; ENH014-PW4-G2G3",
    ),
    _covered(
        "POST",
        "/api/v1/runs/{}/purge",
        (("POST", "/api/v1/runs/purge"),),
        "services.purge.service:purge_run",
        reason=(
            "The UI purges archived runs through the batch route, which purges each selected run "
            "with the same service function as the single-run route (an agent's call is gated)."
        ),
        source="sweep 40; ENH014-PW4-G2G3",
    ),
    _covered(
        "POST",
        "/api/v1/parts/{}/purge",
        (("POST", "/api/v1/parts/purge"),),
        "services.purge.service:purge_part",
        reason=(
            "The UI purges archived parts through the batch route, which purges each selected "
            "part with the same service function as the single-part route."
        ),
        source="sweep 24; ENH014-PW4-G2G3",
    ),
    # ---- editor endpoints: the operator's settings (sweep rows 50 to 53) ----
    _agent_refused(
        "PATCH",
        "/api/v1/wsp/endpoints/{}",
        "wsp_endpoint_operator_only",
        service="wsp.endpoints:update_endpoint",
        body={"context_window_tokens": 4096},
        path_values={"endpoint_id": "ep-parity"},
        reason=_ENDPOINT,
        source="sweep 51, 52, 53",
    ),
    _agent_refused(
        "DELETE",
        "/api/v1/wsp/endpoints/{}",
        "wsp_endpoint_operator_only",
        # The handler soft-deletes inline (`removed_at`), so there is no service to spy on; the
        # unchanged database (the endpoint row is in the world) is the proof.
        service=None,
        body=None,
        path_values={"endpoint_id": "ep-parity"},
        reason=_ENDPOINT,
        source="sweep 50",
    ),
    # ---- the Hugging Face token: the operator's secret (2026-12-24) ----
    _agent_refused(
        "PUT",
        "/api/v1/hf-token",
        "settings_operator_only",
        service="services.hf_token:save",
        body={"token": "hf_FAKEparityTOKEN0123456789abcdefWXYZ"},
        reason=_HF_TOKEN,
        source="HF token setting 2026-12-24",
    ),
    _agent_refused(
        "DELETE",
        "/api/v1/hf-token",
        "settings_operator_only",
        service="services.hf_token:clear",
        body=None,
        reason=_HF_TOKEN,
        source="HF token setting 2026-12-24",
    ),
    _agent_refused(
        "PUT",
        "/api/v1/hf-token/test-repos",
        "settings_operator_only",
        service="services.hf_token:set_named_repos",
        body={"repos": ["org/parity-repo"]},
        reason=(
            "Which repositories an agent may test the operator's token against is the "
            "operator's decision (2026-12-24), like the token itself: an agent is refused 403 "
            "settings_operator_only and reads the list through forge_get_hf_token_status."
        ),
        source="HF token test scope 2026-12-24",
    ),
    # ---- WSP routes miWorkbench calls (sweep 46, 47; D5; FR-PW4-26) ----
    # The bundle import's INTERNAL rows (PD-PW4-26) were removed 2026-12-21: the operator can now
    # import a bundle by id, from the WSP start form and from forge_wsp_import_bundle (PD-PW4-26a).
    *(
        Exemption(
            method="POST",
            path="/api/v1/wsp/candidates/{}/evaluate",
            field=None,
            side=side,
            kind="INTERNAL",
            backing={
                "repo": "miWorkbench",
                "module": "backend/src/services/miforge_wsp_client.py",
                "function": "MiForgeWsp.evaluate",
                "called_from": "backend/src/services/wsp_experiments.py",
            },
            reason=(
                "Scoring a candidate is miWorkbench's step (its experiment Evaluate spends a "
                "held-out use); miForge calls miWorkbench as the scorer (D5)."
            ),
            source="PD-D5",
        )
        for side in SIDES
    ),
)
