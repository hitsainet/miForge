"""WSP runs: preparing a start, storing it, moving it between states (feature 016; FTDD §5.3, §7).

* ``prepare_start`` runs **the same code** for ``POST /wsp/runs/validate``, the approval gate's
  validate hook and ``POST /wsp/runs`` itself (FR-012.11's rule): the provider, the bundle, the
  endpoint row, the caller's queue, then ``wsp.freeze.freeze``.
* ``endpoint_locality`` derives an endpoint's locality from the STORED row, never a body field
  (P52, R1B-M12). It is ``external`` when either the derivation from ``base_url`` or the stored
  column says so: the stricter reading wins.
* ``endpoint_fingerprint`` is the RFC 8785 sha256 of every routing and price field plus the sha256
  of the key ciphertext (R3A-24). The 8-hex display fingerprint is never part of it.
* ``transition`` is the conditional update ``WHERE status = :from`` (the claim pattern of
  ``services/approval_service.py``): ``True`` only for the one caller that moved the row.
* ``run_document`` renders a row as ``miforge.wsp-run/v1``.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import logging
import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from sqlalchemy.orm import Session

from core.errors import Refusal, refuse
from wsp import a2 as a2_mod
from wsp import endpoints as endpoints_mod
from wsp import guards as guards_mod
from wsp import schemas
from wsp import submissions as submissions_mod
from wsp.endpoints import derive_locality
from wsp.freeze import CURRENT_OBSERVATION_TOOLS, Frozen, approval_action, check_kind_open, freeze
from wsp.models import (
    ACTION_PROTOCOLS,
    DEFAULT_ACTION_PROTOCOL,
    DEFAULT_HISTORY_MODE,
    DEFAULT_OUTPUT_CAP,
    DEFAULT_PAGING,
    DEFAULT_THINKING,
    JLENS_KINDS,
    KIND_SPECS,
    NONLINEAR_KINDS,
    STOP_REASONS,
    TERMINAL_STATUSES,
    WspBundle,
    WspEndpoint,
    WspRun,
)
from wsp.providers import registry
from wsp.result_archive import (
    STORED_MEMBERS,
    _invalid,
    check_record,
    check_transcript,
    json_object,
    read_result_archive,
)
from wsp.settings import WSPSettings, get_wsp_settings, not_configured_message
from wsp.weight_ops import barrier as barrier_ops
from wsp.weight_ops.hashing import jcs_sha256

log = logging.getLogger(__name__)

RUN_KIND = "miforge.wsp-run/v1"
#: Statuses a cancel moves to ``cancelled`` (FTDD §7). ``pushing`` is not one: the driver owns a
#: run while it pushes, and moves it out before releasing its lock.
CANCELLABLE = ("queued", "running")


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def new_run_id() -> str:
    """``wsp_`` and 12 hex digits: 16 characters, the column's width."""
    return f"wsp_{secrets.token_hex(6)}"


# ----------------------------------------------------------------------------- endpoints


def endpoint_locality(row: WspEndpoint) -> str:
    """``external`` when the base URL derives external OR the stored column says so."""
    derived = derive_locality(row.base_url)
    return "external" if "external" in (derived, row.locality) else "local"


def _price(value: Any) -> str | None:
    return None if value is None else format(value, "f")


def endpoint_fingerprint(row: WspEndpoint) -> str:
    """RFC 8785 sha256 of ``{id, kind, base_url, model, locality, serving, output_cap_field,
    price_*}`` plus the sha256 of the key ciphertext (R3A-24; FTDD §5.3).

    Feature 018 (F18-D8): ``action_protocol`` and ``context_window_tokens`` join it ONLY when away
    from their defaults (``tool_calls``, null), so an endpoint at its defaults hashes exactly as it
    did before 018 (no queued run or pending approval fails at the deploy), while the operator's
    PATCH fails a queued or approved run ``wsp_endpoint_changed``. ``thinking`` and
    ``thinking_tokens`` (2026-11-21) follow the same rule (defaults ``off``, null), and so do
    ``output_ceiling_tokens`` (feature 019, FR-019.14; default null) and ``history_mode``
    (feature 020, FR-020.1; default ``paging``)."""
    ciphertext = row.key_ciphertext
    fields: dict[str, Any] = {
        "id": row.id,
        "kind": row.kind,
        "base_url": row.base_url,
        "model": row.model,
        "locality": row.locality,
        "serving": row.serving,
        "output_cap_field": row.output_cap_field,
        "price_in_per_mtok": _price(row.price_in_per_mtok),
        "price_out_per_mtok": _price(row.price_out_per_mtok),
        "price_cache_write_per_mtok": _price(row.price_cache_write_per_mtok),
        "price_cache_read_per_mtok": _price(row.price_cache_read_per_mtok),
        "key_ciphertext_sha256": (
            None if ciphertext is None else hashlib.sha256(bytes(ciphertext)).hexdigest()
        ),
    }
    protocol = row.action_protocol or DEFAULT_ACTION_PROTOCOL
    if protocol != DEFAULT_ACTION_PROTOCOL:
        fields["action_protocol"] = protocol
    if row.context_window_tokens is not None:
        fields["context_window_tokens"] = int(row.context_window_tokens)
    thinking = row.thinking or DEFAULT_THINKING
    if thinking != DEFAULT_THINKING:
        fields["thinking"] = thinking
    if row.thinking_tokens is not None:
        fields["thinking_tokens"] = int(row.thinking_tokens)
    output_cap = row.output_cap or DEFAULT_OUTPUT_CAP
    if output_cap != DEFAULT_OUTPUT_CAP:
        fields["output_cap"] = output_cap
    paging = row.paging or DEFAULT_PAGING
    if paging != DEFAULT_PAGING:
        fields["paging"] = paging
    if row.output_ceiling_tokens is not None:
        fields["output_ceiling_tokens"] = int(row.output_ceiling_tokens)
    history_mode = row.history_mode or DEFAULT_HISTORY_MODE
    if history_mode != DEFAULT_HISTORY_MODE:
        # Feature 020 (FR-020.1): a ``paging`` row hashes as before 020.
        fields["history_mode"] = history_mode
    return jcs_sha256(fields)


def live_endpoint(session: Session, endpoint_id: Any) -> WspEndpoint | None:
    """The stored, not-removed endpoint row, or ``None``."""
    if not isinstance(endpoint_id, str) or not endpoint_id:
        return None
    row = session.get(WspEndpoint, endpoint_id)
    return None if row is None or row.removed_at is not None else row


# ----------------------------------------------------------------------------- the start


def require_configured(settings: WSPSettings) -> None:
    """R3 review fix (OR3-016-2), 2026-11-16: refuse ``wsp_not_configured`` (503) when
    ``WSP_WORKER_URL`` or ``WSP_GATEWAY_URL`` is unset. Without it a run started on an enabled
    provider was stored ``queued`` and never moved, and nothing said why; now the start (and its
    validate, the approval gate's hook, a replay or a rerun) refuses and names the setting."""
    missing = settings.missing_urls()
    if missing:
        raise refuse(
            "wsp_not_configured", not_configured_message(missing, settings), missing=missing
        )


@dataclass(frozen=True)
class Prepared:
    frozen: Frozen
    bundle: WspBundle
    endpoint: WspEndpoint
    provider_id: str
    provider_version: str
    caller: str
    #: Feature 019 P2 (F19-D25): this start is the endpoint's own protocol test, set only by
    #: ``wsp.protocol_test.prepare``; ``create_run`` writes the marker from it.
    protocol_test: bool = False
    #: 2026-12-18 (MCP gap): what the start should know before it is filed, each
    #: ``{code, message}`` (:func:`start_warnings`); the validate and start answers and the
    #: approval summary show them. Never a refusal: the run is still started.
    warnings: tuple[dict[str, str], ...] = ()

    @property
    def fingerprint(self) -> str:
        return endpoint_fingerprint(self.endpoint)


#: Feature 019 P2 (FR-019.11): a generic ``structured`` endpoint runs nothing but its protocol test
#: until it holds a current pass (409).
UNTESTED_MESSAGE = (
    "This generic endpoint's action protocol is structured, and it has no current protocol-test "
    "pass: run its protocol test (forge_wsp_test_endpoint_protocol, or Run protocol test on the "
    "Editor endpoints screen); once it passes, start the run again. A pass is cleared when the "
    "endpoint's protocol changes."
)


def check_protocol_pass(row: WspEndpoint) -> None:
    """Refuse ``wsp_endpoint_protocol_untested`` when ``row`` needs a pass it does not hold
    (F19-D8: generic ``structured`` only). Used at filing and again at push."""
    from wsp import protocol_tests

    state = protocol_tests.pass_state(row)
    if state.required and not state.current:
        raise refuse(
            "wsp_endpoint_protocol_untested",
            UNTESTED_MESSAGE,
            endpoint_id=row.id,
            protocol_test=state.result or "not_tested",
            cleared=state.cleared,
        )


def prepare_start(
    session: Session,
    body: dict[str, Any],
    caller: str,
    settings: WSPSettings | None = None,
    *,
    protocol_test: bool = False,
) -> Prepared:
    """Validate and freeze a start body. Refuses with the route's own codes; writes nothing.
    ``protocol_test`` (the protocol-test route only) skips the pass check its own run exists to
    satisfy (FR-019.11)."""
    settings = settings or get_wsp_settings()
    if not isinstance(body, dict):
        raise refuse("validation_failed", "The start body is a JSON object.")
    provider = body.get("provider")
    if provider is not None and not isinstance(provider, dict):
        raise refuse("validation_failed", 'provider is an object: {"id": <provider id>}.')
    provider_id = (provider or {}).get("id") or settings.wsp_default_provider
    if not isinstance(provider_id, str):
        raise refuse("validation_failed", "provider.id is a string.")
    descriptor = registry.get(provider_id, settings)
    require_configured(settings)
    registry.require_operation(descriptor, str(body.get("kind")), str(body.get("mode")))
    ref = body.get("bundle") or {}
    if not isinstance(ref, dict):
        raise refuse("validation_failed", "bundle is an object: {owner, bundle_id, bundle_sha256}.")
    bundle = session.scalar(
        sa.select(WspBundle).where(
            WspBundle.owner == ref.get("owner"), WspBundle.bundle_id == ref.get("bundle_id")
        )
    )
    if bundle is None:
        raise refuse("wsp_bundle_not_found", "No such bundle; import it first.")
    # Feature 025 (FR-025.4): the provider's per-kind table, before the endpoint and the freeze.
    registry.require_kind_operation(descriptor, str(body.get("kind")), bundle.bundle_kind)
    # ENH-014 PW4-D1 (FR-PW4-25): D5's premise by code. Before the endpoint and the freeze, so a
    # refused start writes nothing and the validate route answers the same refusal.
    refuse_builtin_non_inspect(bundle.owner, bundle.bundle_id, body.get("kind"))
    # 034 (D30, FR-034.16a): before freezing, so an over-budget run queues nothing.
    check_heldout_head_budget(bundle.manifest, settings)
    row = live_endpoint(session, body.get("endpoint_id"))
    if row is not None:
        # Feature 020 (FR-020.2, FR-020.3, F20-D12; TD-2): before freezing, so a refused start
        # queues nothing; the push and the endpoint list ask the same question.
        refusal = endpoints_mod.run_refusal(row)
        if refusal is not None:
            log.info(
                "wsp_run_refused",
                extra={"code": refusal[0], "endpoint_id": row.id, "at": "filing"},
            )
            raise refuse(refusal[0], refusal[1], endpoint_id=row.id)
    # ``kind``, ``serving`` and the thinking fields are for ``freeze``'s resolution of the
    # thinking in effect (2026-11-21); the frozen ``request.endpoint`` keeps only id, locality
    # and model.
    endpoint = (
        None
        if row is None
        else {
            "id": row.id,
            "locality": endpoint_locality(row),
            "model": row.model,
            "kind": row.kind,
            "serving": row.serving,
            "thinking": row.thinking or DEFAULT_THINKING,
            "thinking_tokens": row.thinking_tokens,
            "output_cap": row.output_cap or DEFAULT_OUTPUT_CAP,
            "paging": row.paging or DEFAULT_PAGING,
            "history_mode": row.history_mode or DEFAULT_HISTORY_MODE,
        }
    )
    queued = session.scalar(
        sa.select(sa.func.count())
        .select_from(WspRun)
        .where(WspRun.caller == caller, WspRun.status == "queued")
    )
    frozen = freeze(
        body,
        bundle=bundle.manifest,
        bundle_imported=bundle.import_status == "imported",
        endpoint=endpoint,
        provider_version=descriptor.version,
        queued_for_caller=int(queued or 0),
        settings=settings,
        ancestor_guards=guards_mod.ancestor_guards(session, body),
    )
    assert row is not None  # freeze refuses wsp_endpoint_unknown without one
    if not protocol_test:
        # Feature 019 P2 (FR-019.11): at filing, so an agent's start files no approval.
        check_protocol_pass(row)
    return Prepared(
        frozen=frozen,
        bundle=bundle,
        endpoint=row,
        provider_id=descriptor.id,
        provider_version=descriptor.version,
        caller=caller,
        protocol_test=protocol_test,
        warnings=(
            start_warnings(session, row, settings)
            + task_tool_warnings(frozen.request)
            + blind_editor_warnings(frozen.request)
            + unmeasurable_verdict_warnings(bundle.bundle_kind, bundle.manifest, frozen.request)
        ),
    )


def heads_per_set(manifest: dict[str, Any], k: int) -> int:
    """The heads ONE evaluation scores on each held-out set (034 D30): ``parent``, ``candidate``,
    the permuted ``control``, the 2K selection-matched ``control:<n>`` and the same-support
    ``control:<2K+1>`` (FR-034.16a's "2K+1 controls" are the numbered ones; the permuted control
    is sent too), and one ``baseline:<kind>`` per entry of ``baselines_available``
    (``mlp_refit`` included). A J-Lens kind sends no selection-matched controls."""
    baselines = len(manifest.get("baselines_available") or [])
    if manifest.get("bundle_kind") in JLENS_KINDS:
        return 3 + baselines
    return 2 + (1 + 2 * int(k) + 1) + baselines


#: Bundle kinds miWorkbench scores against its nonlinear per-row budget (071 D071-3).
NONLINEAR_BUDGET_KINDS = ("mlp_probe", "barrier_probe")


def check_heldout_head_budget(manifest: dict[str, Any], settings: WSPSettings) -> None:
    """Refuse ``wsp_heldout_head_budget_exceeded`` when one evaluation would score more heads on a
    held-out set than the scorer's per-set budget (``wsp_score_max_heads_per_set``). Option (b),
    accepting ``unmeasured`` at evaluate, was rejected (D30): it leaves no candidate able to read
    ``improved``. The evaluate-time refusal (``heldout_set_head_budget_exhausted``) stays as the
    backstop for budget spent by earlier evaluations."""
    heads = heads_per_set(manifest, settings.wsp_control_directions)
    budget = int(settings.wsp_score_max_heads_per_set)
    setting = "wsp_score_max_heads_per_set"
    if manifest.get("bundle_kind") in NONLINEAR_BUDGET_KINDS:
        # 071 D071-3: a nonlinear head's read carries more of a row, so its budget is lower.
        nonlinear = int(settings.wsp_score_max_heads_per_set_nonlinear)
        if nonlinear < budget:
            budget, setting = nonlinear, "wsp_score_max_heads_per_set_nonlinear"
    if heads <= budget:
        return
    sets = (manifest.get("heldout_ref") or {}).get("sets") or [{}]
    name = str(sets[0].get("name", ""))
    raise refuse(
        "wsp_heldout_head_budget_exceeded",
        f"One evaluation of this run would score {heads} heads on held-out set {name!r} "
        f"(parent, candidate, {2 * settings.wsp_control_directions + 2} controls and the "
        f"bundle's baselines), over the scorer's per-set budget of {budget}. Nothing was "
        f"queued; lower WSP_CONTROL_DIRECTIONS, or raise the scorer's {setting} "
        f"and {setting.upper()} with it.",
        set=name,
        heads=heads,
        budget=budget,
    )


#: The warning a start carries when its editor's window is expected to wait (2026-12-18).
EDITOR_MAY_NOT_BE_RESIDENT = "editor_may_not_be_resident"


def start_warnings(
    session: Session, row: WspEndpoint, settings: WSPSettings
) -> tuple[dict[str, str], ...]:
    """The start's warnings: ``editor_may_not_be_resident`` when the endpoint's ``window_now``
    reads ``waits`` (a miServer endpoint stating no window, with no reported read: the run waits
    queued until miServer reports a resident model, then fails ``editor_not_resident``)."""
    facts = endpoints_mod.window_facts(row, endpoints_mod.latest_run(session, row.id))
    if facts["window_now"]["source"] != endpoints_mod.WINDOW_WAITS:
        return ()
    return (
        {
            "code": EDITOR_MAY_NOT_BE_RESIDENT,
            "message": (
                f"Endpoint {row.id} states no context window and miServer has reported none for "
                f"model {row.model!r} (window_now: waits). The run waits queued until that model "
                "is resident, then fails editor_not_resident after "
                f"{settings.wsp_editor_resident_wait_s} s. Load the model on miServer "
                "(miserver_load_model) before starting, or have the operator state the window."
            ),
        },
    )


#: F1 gap 6 (2026-12-17, E7 control ``wsp_2ded5ac573e0``): the warning a start carries when its
#: task text names an observation tool the frozen request does not offer.
TASK_NAMES_ABSENT_TOOL = "task_names_absent_tool"


def task_tool_warnings(request: Mapping[str, Any]) -> tuple[dict[str, str], ...]:
    """``task_names_absent_tool`` for each catalogue observation tool the request's ``task`` text
    names (bare or as ``forward_<name>``) that its ``observation_tools`` do not hold."""
    task = str(request.get("task") or "")
    offered = {str(t.get("name")) for t in request.get("observation_tools") or []}
    missing = sorted(
        name
        for name in CURRENT_OBSERVATION_TOOLS
        if name not in offered and re.search(rf"\b(?:forward_)?{name}\b", task)
    )
    return tuple(
        {
            "code": TASK_NAMES_ABSENT_TOOL,
            "message": (
                f"The task text names the observation tool {name!r}, which this run does not "
                "offer, so the editor would be told to use a tool it lacks. Add it to "
                "observation_tools, or take it out of the task text."
            ),
        }
        for name in missing
    )


#: 2026-12-28 (run ``wsp_7ae34add859c``, filed with no observation tools and ``forward_passes`` 0,
#: without a word): the warning a ``repair`` or ``inspect`` session start carries when its editor
#: can measure nothing.
EDITOR_CANNOT_MEASURE = "editor_cannot_measure"


def blind_editor_warnings(request: Mapping[str, Any]) -> tuple[dict[str, str], ...]:
    """``editor_cannot_measure`` for a ``repair`` or ``inspect`` SESSION (a program measures
    through ``test_program``) whose frozen request offers no observation tools, or a
    ``budgets.forward_passes`` of 0: every measurement is a forward pass drawn from that budget,
    so the editor reads weights only and edits (or reads) blind. Never a refusal."""
    kind = request.get("kind")
    if request.get("mode") != "session" or kind not in ("repair", "inspect"):
        return ()
    tools = list(request.get("observation_tools") or [])
    passes = int((request.get("budgets") or {}).get("forward_passes") or 0)
    if tools and passes > 0:
        return ()
    why = " and ".join(
        part
        for part, missing in (
            ("offers no observation tools", not tools),
            ("has a forward_passes budget of 0", passes <= 0),
        )
        if missing
    )
    verb = "edit" if kind == "repair" else "inspect"
    return (
        {
            "code": EDITOR_CANNOT_MEASURE,
            "message": (
                f"This {kind} session {why}, so the editor cannot measure anything: it can read "
                f"the weights but never score them, and will {verb} blind. Name observation tools "
                "the bundle's kind admits (observation_tools) and a budgets.forward_passes above 0."
            ),
        },
    )


#: 2026-12-28 (bundle ``wsb_0f8ebccf2ece``, a 1 h editor run, then an ``unmeasured`` verdict): the
#: warning a candidate-producing start carries when its bundle's held-out sets lack a false-alarm
#: role the classifier verdict requires, so no candidate of it can ever be measured.
VERDICT_WILL_BE_UNMEASURED = "verdict_will_be_unmeasured"


def unmeasurable_verdict_warnings(
    bundle_kind: str, manifest: Mapping[str, Any], request: Mapping[str, Any]
) -> tuple[dict[str, str], ...]:
    """``verdict_will_be_unmeasured`` for a ``repair`` or ``create`` on a bundle whose verdict is
    the classifier family (``verdict.decide``) when the bundle's ``heldout_ref.sets`` hold no set
    of a role ``verdict.completeness`` requires (:data:`wsp.verdict.REQUIRED_FALSE_ALARM_ROLES`):
    every verdict of it would be ``unmeasured`` (``heldout_set_missing:<role>``). A barrier bundle
    needs no false-alarm set and a J-Lens bundle is judged on fidelity; neither is warned. Never a
    refusal."""
    from wsp.models import KIND_SPECS
    from wsp.verdict import REQUIRED_FALSE_ALARM_ROLES

    spec = KIND_SPECS.get(str(bundle_kind))
    if spec is None or spec.verdict_family != "classifier":
        return ()
    if request.get("kind") not in ("repair", "create"):
        return ()
    sets = (manifest.get("heldout_ref") or {}).get("sets") or []
    roles = {s.get("role") for s in sets if isinstance(s, Mapping)}
    missing = [r for r in REQUIRED_FALSE_ALARM_ROLES if r not in roles]
    if not missing:
        return ()
    return (
        {
            "code": VERDICT_WILL_BE_UNMEASURED,
            "message": (
                "This bundle's held-out sets have no "
                + " and no ".join(f"{r} set" for r in missing)
                + ", which every verdict needs to read false alarms, so any candidate this run "
                "makes will be judged unmeasured ("
                + ", ".join(f"heldout_set_missing:{r}" for r in missing)
                + "). Build the bundle in miWorkbench with those sets, then start the run."
            ),
        },
    )


#: ENH-014 PW4-D1: the refusal of a candidate-producing run on the built-in bundle (409).
BUILTIN_INSPECT_ONLY = "wsp_builtin_bundle_inspect_only"


def refuse_builtin_non_inspect(owner: str, bundle_id: str, kind: object) -> None:
    """Refuse any run but ``inspect`` on the built-in protocol-test bundle (ENH-014 PW4-D1).

    That bundle (``wsp.protocol_test``, owner ``miforge``) holds generated weights and held-out
    views no miWorkbench has, so a ``repair`` or ``create`` there spends an editor's budget on a
    candidate no surface can ever judge (miWorkbench records only its own bundles' runs; D5). Only
    the protocol test's ``inspect`` belongs there."""
    from wsp.protocol_test import BUILTIN_OWNER  # lazy: protocol_test imports this module

    if owner == BUILTIN_OWNER and kind != "inspect":
        raise refuse(
            BUILTIN_INSPECT_ONLY,
            f"The built-in bundle {bundle_id} is the endpoint protocol test's own: it takes only "
            f"an inspect run, not {kind!r}. A candidate made there has no verdict path (its "
            "held-out views exist nowhere). Start the run on a bundle imported from miWorkbench.",
            bundle_id=bundle_id,
            kind=kind,
        )


def create_run(session: Session, prepared: Prepared, *, approval_id: str | None) -> WspRun:
    """Store a ``queued`` session run (FR-016.19). The driver pushes it; nothing runs here."""
    frozen = prepared.frozen
    row = WspRun(
        run_id=new_run_id(),
        operation=frozen.request["kind"],
        style=frozen.request["mode"],
        status="queued",
        request=frozen.request,
        request_sha256=frozen.request_sha256,
        bundle_sha256=prepared.bundle.bundle_sha256,
        endpoint_id=prepared.endpoint.id,
        endpoint_locality=frozen.locality,
        sensitivity_effective=frozen.sensitivity_effective,
        provider_id=prepared.provider_id,
        provider_version=prepared.provider_version,
        approval_id=approval_id,
        endpoint_fingerprint=prepared.fingerprint,
        caller=prepared.caller,
        caller_ref=frozen.caller_ref,
        usage={},
        created_at=utcnow(),
        # Feature 019 P2 (F19-D25): the marker, from the flag alone, never from caller_ref.
        protocol_test_endpoint_id=prepared.endpoint.id if prepared.protocol_test else None,
    )
    session.add(row)
    session.flush()
    return row


#: Styles whose runs reach the gateway: a token is minted for these only (R3A-13). A replay and a
#: program rerun get neither a token nor a gateway in their push; a CHECK and the gateway's own
#: style predicate guard the same rule below this one (C21c, C21d, C23a).
GATEWAY_STYLES = ("session", "program")
REPLAYABLE_STYLES = ("session", "program")
SUPPORT_KINDS = ("practice", "practice_train")


def takes_gateway(style: str) -> bool:
    return style in GATEWAY_STYLES


def _queued_for(session: Session, caller: str, settings: WSPSettings) -> None:
    """R1B-M23: replays and reruns count toward the caller's queue like any run."""
    queued = session.scalar(
        sa.select(sa.func.count())
        .select_from(WspRun)
        .where(WspRun.caller == caller, WspRun.status == "queued")
    )
    if int(queued or 0) >= settings.wsp_max_queued_per_caller:
        raise refuse(
            "wsp_queue_limit_reached",
            f"This caller already has {int(queued or 0)} queued WSP runs (the limit is "
            f"{settings.wsp_max_queued_per_caller}). Wait for one of them to start, then file "
            "this request again: the limit is checked when an approved request executes too, and "
            "an approval refused here is not retried.",
        )


def _derived_run(
    session: Session,
    source: WspRun,
    *,
    style: str,
    request: dict[str, Any],
    caller: str,
    **values: Any,
) -> WspRun:
    from wsp.schemas import validate_frozen_request

    validate_frozen_request(request)
    row = WspRun(
        run_id=new_run_id(),
        operation=source.operation,
        style=style,
        status="queued",
        request=request,
        request_sha256=jcs_sha256(request),
        bundle_sha256=source.bundle_sha256,
        endpoint_id=None,
        endpoint_locality=None,
        sensitivity_effective=source.sensitivity_effective,
        provider_id=source.provider_id,
        provider_version=source.provider_version,
        approval_id=None,
        endpoint_fingerprint=None,
        caller=caller,
        caller_ref=source.caller_ref,
        usage={},
        created_at=utcnow(),
        **values,
    )
    session.add(row)
    session.flush()
    return row


def _derived_kind_open(session: Session, bundle_sha256: str, settings: WSPSettings) -> None:
    """034 FR-034.5 (review 034-M, 2026-12-27): a replay, a rerun and a hand-written submission
    queue a run on their base's bundle without ``prepare_start``, so they re-check here that the
    bundle's kind is still enabled and that one evaluation fits the held-out head budget (D30).
    Before this, turning ``wsp_mlp_enabled`` off stopped new starts but not these three. A base
    bundle that is not stored is refused, never waved through (review 034-B R6: the check
    returned without checking anything)."""
    base = session.get(WspBundle, bundle_sha256)
    if base is None:
        raise refuse(
            "wsp_bundle_not_found",
            "The run's bundle is not stored, so its kind and head budget cannot be checked.",
            bundle_sha256=bundle_sha256,
        )
    check_kind_open(base.manifest, settings)
    check_heldout_head_budget(base.manifest, settings)


def create_replay(
    session: Session, of_run_id: str, caller: str, settings: WSPSettings | None = None
) -> WspRun:
    """Queue a replay of a completed session or program run (FR-016.21; ungated, PF-13).

    The frozen request is the original's with ``mode: replay``, no endpoint and ``of_run_id``; the
    driver pushes the original transcript as a file (checked against ``transcript_sha256``) and no
    gateway, and mints no token.

    A run whose provider is no longer registered (a retired one, ``registry.RETIRED``; feature 018,
    FR-018.18, F18-D3) is refused ``replay_unavailable_provider_retired``, naming the provider: the
    worker no longer carries it, and no other provider replays in its place. Its record still reads
    in full."""
    settings = settings or get_wsp_settings()
    require_configured(settings)
    original = get_run(session, of_run_id)
    if registry.PROVIDERS.get(original.provider_id) is None:
        retired = registry.RETIRED.get(original.provider_id)
        raise refuse(
            "replay_unavailable_provider_retired",
            f"Run {of_run_id} was made by provider {original.provider_id!r}, which this miForge no "
            "longer runs"
            + (f" ({retired})" if retired else "")
            + ". Its record (document, transcript, calls and candidates) still reads in full; only "
            "the replay is unavailable, and no other provider replays in its place.",
            run_id=of_run_id,
            provider=original.provider_id,
        )
    if (
        original.style not in REPLAYABLE_STYLES
        or original.status != "completed"
        or original.transcript_sha256 is None
    ):
        raise refuse(
            "validation_failed",
            "Only a completed session or program run with a transcript can be replayed.",
            run_id=of_run_id,
            status=original.status,
            style=original.style,
        )
    _derived_kind_open(session, original.bundle_sha256, settings)
    _queued_for(session, caller, settings)
    request = {**dict(original.request), "mode": "replay", "endpoint": None}
    request["of_run_id"] = original.run_id
    return _derived_run(
        session, original, style="replay", request=request, caller=caller, replay_of=original.run_id
    )


def create_rerun(
    session: Session,
    program_sha256: str,
    support_kind: str,
    caller: str,
    settings: WSPSettings | None = None,
) -> WspRun:
    """Queue a rerun of a stored program on a named support set (FR-016.23; P21; ungated, PF-13).

    It rebuilds from the base: no LLM, no endpoint, no token, ``gateway: null``."""
    from wsp.models import WspProgram

    settings = settings or get_wsp_settings()
    require_configured(settings)
    program = session.get(WspProgram, program_sha256)
    if program is None:
        raise refuse("wsp_program_not_found", "No stored program with that sha256.")
    if support_kind not in SUPPORT_KINDS:
        raise refuse("validation_failed", f"support_set.kind is one of {list(SUPPORT_KINDS)}.")
    first = get_run(session, program.first_run_id)
    # ENH-014 PW4-D1: a rerun builds a candidate without prepare_start, so a program stored
    # before the refusal existed is refused here the same way.
    base = session.get(WspBundle, first.bundle_sha256)
    if base is not None:
        refuse_builtin_non_inspect(base.owner, base.bundle_id, first.operation)
    _derived_kind_open(session, first.bundle_sha256, settings)
    _queued_for(session, caller, settings)
    request = {**dict(first.request), "mode": "program_rerun", "endpoint": None}
    request["program_sha256"] = program_sha256
    request["support_set"] = {
        "kind": support_kind,
        "digest": jcs_sha256({"bundle_sha256": first.bundle_sha256, "kind": support_kind}),
    }
    return _derived_run(
        session,
        first,
        style="program_rerun",
        request=request,
        caller=caller,
        program_sha256=program_sha256,
    )


#: A submitted program's size cap: the worker's own (``wsp_worker.program.MAX_PROGRAM_BYTES``).
MAX_SUBMITTED_PROGRAM_BYTES = 1 << 20
AUTHOR_KINDS = ("person", "agent")
#: The styles whose frozen request a submission may be scored like (never a replay or a rerun's
#: request, whose ``mode`` and ``program_sha256`` belong to that derived run).
SUBMISSION_TEMPLATE_STYLES = ("session", "program")
SUBMISSION_KEYS = frozenset({"like_run_id", "program", "support_set"})


@dataclass(frozen=True)
class Submission:
    """A checked submission: its template run, the program's bytes and the request to freeze."""

    like: WspRun
    raw: bytes
    program_sha256: str
    request: dict[str, Any]
    caller: str


def prepare_submission(
    session: Session,
    body: Any,
    caller: str,
    author_kind: str,
    settings: WSPSettings | None = None,
) -> Submission:
    """Every refusal of a hand-written program's submission, before anything is stored (the
    approval gate's validate hook and the route run this same code).

    ``body`` is ``{like_run_id, program, support_set?: {kind}}``. The run is scored like
    ``like_run_id``: it copies that run's frozen request (bundle, kind, change limits, primary
    sets, guards), so the submitted program is checked and judged exactly as the editor's was."""
    settings = settings or get_wsp_settings()
    require_configured(settings)
    if not isinstance(body, dict) or set(body) - SUBMISSION_KEYS or "program" not in body:
        raise refuse(
            "validation_failed",
            "The body is {like_run_id, program, support_set?: {kind}}.",
            accepted=sorted(SUBMISSION_KEYS),
        )
    source = body.get("program")
    if not isinstance(source, str) or not source.strip():
        raise refuse("validation_failed", "program is the program's Python source, as text.")
    raw = source.encode("utf-8")
    if len(raw) > MAX_SUBMITTED_PROGRAM_BYTES:
        raise refuse(
            "validation_failed",
            f"program is at most {MAX_SUBMITTED_PROGRAM_BYTES} bytes (UTF-8).",
        )
    support = body.get("support_set") or {"kind": "practice_train"}
    support_kind = support.get("kind") if isinstance(support, dict) else None
    if support_kind not in SUPPORT_KINDS:
        raise refuse("validation_failed", f"support_set.kind is one of {list(SUPPORT_KINDS)}.")
    if author_kind not in AUTHOR_KINDS:  # pragma: no cover - the route passes one of the two
        raise refuse("validation_failed", "author.kind is person or agent.")
    like_run_id = body.get("like_run_id")
    if not isinstance(like_run_id, str):
        raise refuse("validation_failed", "like_run_id is a WSP run id (wsp_...).")
    like = get_run(session, like_run_id)
    if like.style not in SUBMISSION_TEMPLATE_STYLES or like.operation == "inspect":
        raise refuse(
            "validation_failed",
            "like_run_id names a session or program run that edits weights (create or repair); "
            "its frozen request sets how the submitted program is checked and scored.",
            run_id=like_run_id,
            style=like.style,
            operation=like.operation,
        )
    base = session.get(WspBundle, like.bundle_sha256)
    if base is None or base.import_status != "imported":
        raise refuse("wsp_bundle_not_found", "The run's bundle is not stored.")
    refuse_builtin_non_inspect(base.owner, base.bundle_id, like.operation)
    _derived_kind_open(session, like.bundle_sha256, settings)
    _queued_for(session, caller, settings)
    sha = hashlib.sha256(raw).hexdigest()
    request = {**dict(like.request), "mode": "program_rerun", "endpoint": None}
    request["program_sha256"] = sha
    request["support_set"] = {
        "kind": support_kind,
        "digest": jcs_sha256({"bundle_sha256": like.bundle_sha256, "kind": support_kind}),
    }
    request["author"] = {"kind": author_kind, "name": caller[:64]}
    schemas.validate_frozen_request(request)
    return Submission(like=like, raw=raw, program_sha256=sha, request=request, caller=caller)


def create_submission(
    session: Session, prepared: Submission, settings: WSPSettings | None = None
) -> WspRun:
    """Queue a HAND-WRITTEN program for a verdict (2026-12-26): no editor model, no endpoint, no
    gateway, no token. It runs as a ``program_rerun`` in the same worker sandbox (twice,
    determinism checked); its candidate is verified, qualified and evaluated by the same code as
    an editor's. ``author`` in the frozen request says who wrote it; the route is gated for
    agents as ``wsp_session`` (a WSP run's start)."""
    from wsp.models import WspProgram

    settings = settings or get_wsp_settings()
    row = _derived_run(
        session,
        prepared.like,
        style="program_rerun",
        request=prepared.request,
        caller=prepared.caller,
        program_sha256=prepared.program_sha256,
    )
    target = program_path(settings, prepared.program_sha256)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(prepared.raw)
    if session.get(WspProgram, prepared.program_sha256) is None:
        session.add(
            WspProgram(
                program_sha256=prepared.program_sha256,
                first_run_id=row.run_id,
                bytes=len(prepared.raw),
                created_at=utcnow(),
            )
        )
        session.flush()
    return row


def program_reruns(session: Session, program_sha256: str | None) -> list[str]:
    """Every ``program_rerun`` of this program, oldest first (P19)."""
    if program_sha256 is None:
        return []
    rows = session.scalars(
        sa.select(WspRun.run_id)
        .where(WspRun.style == "program_rerun", WspRun.program_sha256 == program_sha256)
        .order_by(WspRun.created_at, WspRun.run_id)
    ).all()
    return list(rows)


def transition(
    session: Session, run_id: str, frm: str | tuple[str, ...], to: str, **values: Any
) -> bool:
    """Move ``run_id`` from ``frm`` to ``to`` with one conditional UPDATE; ``True`` if it moved."""
    sources = (frm,) if isinstance(frm, str) else tuple(frm)
    if to in TERMINAL_STATUSES:
        values.setdefault("finished_at", utcnow())
    result = session.execute(
        sa.update(WspRun)
        .where(WspRun.run_id == run_id, WspRun.status.in_(sources))
        .values(status=to, **values)
        .execution_options(synchronize_session=False)
    )
    moved = int(getattr(result, "rowcount", 0) or 0) == 1
    if moved and to in TERMINAL_STATUSES:
        # FTDD §7: on every terminal transition, open reservations settle at worst case.
        from wsp.gateway_ledger import close_open_at_worst

        close_open_at_worst(session, run_id)
        store_metered_usage(session, run_id)
        # Feature 019 P2 (FR-019.12): a protocol test's result, on its endpoint, at its end.
        from wsp import protocol_tests

        protocol_tests.record(session, run_id)
    return moved


def store_metered_usage(session: Session, run_id: str) -> None:
    """The run's ``usage`` from the gateway's records, on EVERY terminal transition (fix
    2026-11-21): a run failed by the driver (``time_budget``, ``worker_lost``), cancelled or
    refused at intake kept the ``{}`` it was created with, so it reported ``requests: 0`` while
    the gateway had metered every call it served (run ``wsp_cb092cedad97``: 18)."""
    current = session.scalar(sa.select(WspRun.usage).where(WspRun.run_id == run_id))
    usage = {**dict(current or {}), **metered_usage(session, run_id)}
    session.execute(
        sa.update(WspRun)
        .where(WspRun.run_id == run_id)
        .values(usage=usage)
        .execution_options(synchronize_session=False)
    )


def get_run(session: Session, run_id: str) -> WspRun:
    row = session.get(WspRun, run_id)
    if row is None or row.deleted_at is not None:
        raise refuse("wsp_run_not_found", f"No WSP run with id {run_id!r}.", run_id=run_id)
    return row


def cancel(session: Session, run_id: str) -> WspRun:
    """``queued`` or ``running`` → ``cancelled`` (FTDD §7). A running run's worker is left to the
    driver, which treats its boot as an orphan: never pushed again, its result discarded unread
    and acked once ``finished`` (the supervisor has no kill route, by design)."""
    row = get_run(session, run_id)
    if row.status not in CANCELLABLE or not transition(
        session, run_id, CANCELLABLE, "cancelled", stop_reason="cancelled"
    ):
        session.refresh(row)
        raise refuse(
            "wsp_run_not_cancellable",
            f"A run that is {row.status} cannot be cancelled.",
            run_id=run_id,
            status=row.status,
        )
    session.refresh(row)
    return row


# ----------------------------------------------------------------------------- the document


def _iso(value: dt.datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.UTC)
    return value.astimezone(dt.UTC).isoformat().replace("+00:00", "Z")


def run_document(
    row: WspRun,
    bundle_manifest: dict[str, Any] | None = None,
    *,
    reruns: list[str] | None = None,
    candidate: Any = None,
    chain: list[str] | None = None,
    verdict: dict[str, Any] | None = None,
    run_sha256: str | None = None,
    regate: dict[str, Any] | None = None,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """``miforge.wsp-run/v1`` for one row (FTDD §3.3). ``usage`` overrides the stored one (a live
    run's meter, :func:`live_usage`). ``candidate`` is the run's
    ``WspCandidate`` row (its lineage parent and id), ``chain`` the patch sha256s from the bundle
    to it, ``verdict`` its stored verdict document and ``run_sha256`` that verdict's
    (``wsp.evaluate.document_of`` gathers them; FR-016.33a)."""
    request = dict(row.request)
    sensitivity = (bundle_manifest or {}).get("sensitivity") or {}
    usage = dict(row.usage if usage is None else usage)
    parent = request.get("parent") or {"kind": "bundle", "ref": row.bundle_sha256}
    if candidate is not None:
        parent = {"kind": candidate.parent_kind, "ref": candidate.parent_ref}
    elif bundle_manifest is not None:
        # 2026-11-28 (fix 6, run wsp_3417a18bc85d, phase-2 E7): a run with no candidate names the
        # weights it STARTED from, as its candidate would have (``lineage.lineage_parent``): a
        # zero-start create session read ``bundle`` here, the request's parent, though it edited
        # zeroed tensors. Only the live document changes: a run with no candidate has no verdict,
        # so no stored snapshot or run_sha256 holds this field.
        from wsp.lineage import start_parent

        parent = start_parent(request, bundle_manifest)
    return {
        "kind": RUN_KIND,
        "run_id": row.run_id,
        "status": row.status,
        "created_at": _iso(row.created_at),
        "request": request,
        "request_sha256": row.request_sha256,
        "caller_ref": row.caller_ref,
        "approval": (
            None
            if row.approval_id is None
            else {"action": _approval_action(row), "approval_id": row.approval_id}
        ),
        "boot_id": row.boot_id,
        "sensitivity": {
            "value": request.get("sensitivity_declared", "unknown"),
            "effective": row.sensitivity_effective,
            "source": sensitivity.get("source", "none"),
        },
        "usage": {
            "metered_by": "wsp_gateway",
            "requests": int(usage.get("requests", 0)),
            "input_tokens": int(usage.get("input_tokens", 0)),
            "output_tokens": int(usage.get("output_tokens", 0)),
            "cost_usd": float(usage.get("cost_usd", 0.0)),
            "self_reported": usage.get("self_reported"),
        },
        "forward_passes_used": row.forward_passes_used,
        "stop_reason": row.stop_reason,
        "outcome": row.outcome,
        "failure": row.failure,
        "content_sha256": row.content_sha256,
        "transcript_sha256": row.transcript_sha256,
        "result_sha256": row.result_sha256,
        "patch_sha256": row.patch_sha256,
        "program_sha256": row.program_sha256,
        "program_reruns": list(reruns or []),
        "replay": (
            None
            if row.style != "replay"
            else {
                "of_run_id": row.replay_of,
                "reproduced": bool(row.replay_reproduced),
                "patch_sha256": row.replay_patch_sha256,
                "content_sha256": row.content_sha256,
            }
        ),
        "candidate_id": None if candidate is None else candidate.candidate_id,
        "verdict": verdict,
        "run_sha256": run_sha256,
        "lineage": {
            "bundle_sha256": row.bundle_sha256,
            "chain": list(chain or []),
            "parent": {"kind": parent["kind"], "ref": parent["ref"]},
            "provider": row.provider_id,
            "provider_version": row.provider_version,
        },
        # 018 FU-2: present only when the intake stored a check (the run schema's one optional
        # top-level field), so every document from before it reads, and hashes, as it did.
        **({} if row.submitted_check is None else {"submitted_check": row.submitted_check}),
        # Feature 025 (FR-025.16): a J-Lens candidate's re-gate list; absent on every other run,
        # so their documents read, and hash, as they did.
        **({} if regate is None else {"regate": regate}),
    }


def _approval_action(row: WspRun) -> str:
    """The action this run's approval was decided under: the one the frozen request implies."""
    return approval_action(row.operation, row.endpoint_locality or "local") or "wsp_session"


def run_dir(settings: WSPSettings, run_id: str) -> Path:
    """Where the intake stores one run's result: ``<WSP_BUNDLE_ROOT>/runs/<run_id>/``."""
    if not run_id.startswith("wsp_") or not run_id[4:].isalnum():
        raise refuse("wsp_run_not_found", f"No WSP run with id {run_id!r}.", run_id=run_id)
    return Path(settings.wsp_bundle_root) / "runs" / run_id


# ----------------------------------------------------------------------------- the intake
@dataclass(frozen=True)
class Intake:
    status: str
    stop_reason: str | None
    outcome: str | None
    failure: dict[str, Any] | None
    transcript_sha256: str | None
    result_sha256: str
    patch_sha256: str | None = None
    content_sha256: str | None = None
    program_sha256: str | None = None
    replay_reproduced: bool | None = None
    replay_patch_sha256: str | None = None
    #: 2026-11-23: ``qualify``'s reason when a verified patch is kept as evidence (``no_change``).
    outcome_reason: str | None = None
    #: Debt item 9 (2026-12-27): ``{kind, gpu_uuid, name}`` where ``qualify``'s practice check
    #: ran; ``None`` when none ran.
    practice_device: dict[str, Any] | None = None
    #: Feature 018 (FR-018.11a): ``result.json``'s ``forward_used`` and ``engine`` block.
    counters: dict[str, Any] = dataclasses.field(default_factory=dict)
    #: 018 FU-2: the claimed figures beside the measured ones (:func:`submitted_check`).
    submitted_check: dict[str, Any] | None = None
    #: Gap 9 (2026-12-18): :func:`time_split_of`.
    time_split: dict[str, Any] | None = None
    #: A2 (2026-12-13): ``wsp.a2.a2_of``.
    a2: dict[str, Any] | None = None
    #: A2 (FR-018.32): the editor's notes for the experiment log row (not a column).
    log_notes: str | None = None

    def columns(self) -> dict[str, Any]:
        """The run columns this intake sets on its terminal transition."""
        values: dict[str, Any] = {
            **self.counters,
            "stop_reason": self.stop_reason,
            "outcome": self.outcome,
            "failure": self.failure,
            "transcript_sha256": self.transcript_sha256,
            "patch_sha256": self.patch_sha256,
            "content_sha256": self.content_sha256,
            "replay_reproduced": self.replay_reproduced,
            "replay_patch_sha256": self.replay_patch_sha256,
            "outcome_reason": self.outcome_reason,
            "practice_device": self.practice_device,
            "submitted_check": self.submitted_check,
            "time_split": self.time_split,
            "a2": self.a2,
        }
        if self.program_sha256 is not None:
            values["program_sha256"] = self.program_sha256
        return values


#: The ``engine`` block ``miwsp_engine`` writes in ``result.json``: EXACTLY these four keys (018-P1
#: deviation D-4: ``kernel_restarts`` is the fourth). A result with no block (a program rerun, and
#: every run of the retired ``weightspace``) leaves the four columns null.
ENGINE_KEYS = ("action_protocol", "handoffs", "refused_turns", "kernel_restarts")
ENGINE_COUNTERS = ("handoffs", "refused_turns", "kernel_restarts")
#: Keys the block MAY carry beside those four (2026-11-21): ``reasoning_turns``, the replies that
#: carried reasoning. Optional, so an engine from before it still writes a valid block.
ENGINE_OPTIONAL = (
    "reasoning_turns",
    "repeated_turns",
    # Paging (2026-11-21, migration 0034).
    "pages_out",
    "recalls",
    "ledger_rows",
    "peak_prompt_tokens",
)
#: 2026-11-28 (``miwsp_engine`` step 5d, run ``wsp_3417a18bc85d``): the output ceiling a cut-off
#: reply lowered the session to. Present only when it happened; stored as the run's
#: ``output_ceiling_tokens`` with ``output_ceiling_lowered`` true, so absent leaves the push's
#: figures as they were (it is not one of :data:`ENGINE_OPTIONAL`, whose absence writes null).
ENGINE_CEILING_LOWERED = "output_ceiling_lowered_to"
#: An INTEGER column's ceiling: a counter above it is malformed, never truncated.
MAX_COUNTER = 2**31 - 1


def _counter(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_COUNTER:
        raise _invalid(name, f"{name} is not a non-negative integer")
    return value


def result_counters(result: dict[str, Any]) -> dict[str, Any]:
    """The run columns from ``result.json`` (FR-018.11a): ``forward_used`` (both providers) into
    ``forward_passes_used``, and the ``engine`` block into its four columns. Absent means null; a
    present value of any other shape refuses the result ``wsp_result_invalid`` (FTASKS 8.6),
    naming the check, so a child cannot write a counter the run row cannot hold."""
    counters: dict[str, Any] = {
        "forward_passes_used": None,
        **dict.fromkeys(ENGINE_KEYS),
        **dict.fromkeys(ENGINE_OPTIONAL),
    }
    if result.get("forward_used") is not None:
        counters["forward_passes_used"] = _counter(result["forward_used"], "forward_used")
    if "engine" not in result:
        return counters
    engine = result["engine"]
    if (
        not isinstance(engine, dict)
        or not set(ENGINE_KEYS) <= set(engine)
        or not set(engine) <= set(ENGINE_KEYS) | set(ENGINE_OPTIONAL) | {ENGINE_CEILING_LOWERED}
    ):
        raise _invalid(
            "engine",
            f"the engine block is an object with the keys {', '.join(ENGINE_KEYS)} and "
            f"optionally {', '.join(ENGINE_OPTIONAL)}",
        )
    if engine["action_protocol"] not in ACTION_PROTOCOLS:
        raise _invalid("engine", "engine.action_protocol is not tool_calls or structured")
    counters["action_protocol"] = engine["action_protocol"]
    for name in ENGINE_COUNTERS:
        counters[name] = _counter(engine[name], f"engine.{name}")
    for name in ENGINE_OPTIONAL:
        if engine.get(name) is not None:
            counters[name] = _counter(engine[name], f"engine.{name}")
    if engine.get(ENGINE_CEILING_LOWERED) is not None:
        lowered = _counter(engine[ENGINE_CEILING_LOWERED], f"engine.{ENGINE_CEILING_LOWERED}")
        if lowered < 1:
            raise _invalid("engine", f"engine.{ENGINE_CEILING_LOWERED} is not a positive integer")
        counters["output_ceiling_tokens"] = lowered
        counters["output_ceiling_lowered"] = True
    return counters


#: Failure codes a worker's ``result.json`` may name to FAIL its own run (program mode,
#: FR-016.23), recorded with that code as given. Any other ``failure`` is recorded as the run's
#: cause (:func:`reported_failure`, a plain code or
#: :data:`UNNAMED_CAUSE`), and the stop decides the status (:data:`BUDGET_STOPS`).
WORKER_FAILURE_CODES = ("wsp_program_invalid", "wsp_program_nondeterministic")
#: Fix 2026-11-21 (live run ``wsp_c3e954d3f21f``): a session that stopped with a cause is a
#: FAILED run, whatever code the cause names (an upstream 400 read ``completed / no_change``),
#: except a stop at a budget: the budget was spent, the session ended as its budget says, and its
#: partial result is kept (FR-018.11), so it completes. A cause can only fail a run, never
#: promote one: a failed run has no candidate.
BUDGET_STOPS = ("token_budget", "cost_budget", "time_budget")
#: The coordinator's ruling (2026-11-21): a gateway refusal that ran the editor out of context is
#: budget-like, so the run completes and keeps its partial result (a valid patch is a candidate);
#: every other gateway refusal (a field refused, auth, an upstream 4xx) fails the run.
BUDGET_LIKE_CAUSES = ("editor_context_exceeded",)

#: The gateway's own refusal codes (``wsp_gateway.app.STATUS``; a test pins the two equal). A
#: session that stopped ``error`` on one of them was refused by the gateway, so its stop is
#: ``gateway_refused`` (FR-016's AC), or the budget it names (:func:`labelled_stop`).
GATEWAY_CODES = frozenset(
    {
        "wsp_gateway_token_invalid",
        "wsp_session_token_invalid",
        "wsp_session_not_active",
        "wsp_sensitive_data_external_endpoint",
        "wsp_endpoint_url_refused",
        "wsp_endpoint_key_binding_failed",
        "wsp_request_field_refused",
        "wsp_streaming_unsupported",
        "wsp_budget_exhausted",
        "wsp_daily_spend_cap_reached",
        "wsp_request_in_flight",
        "wsp_reservation_closed",
        "wsp_editor_is_edit_target",
        "wsp_gateway_ledger_unavailable",
        "wsp_gateway_upstream_failed",
        "editor_steered",
        "editor_context_exceeded",
        "editor_model_not_resident",
        "editor_model_loading",
    }
)
#: A cause whose code is not a plain code (or that names none) is recorded under this one.
UNNAMED_CAUSE = "worker_session_failed"
_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")


def reported_failure(result: dict[str, Any], stop_reason: str | None) -> dict[str, str] | None:
    """The cause a worker reported for its stop, as ``{code, message}`` (fix 2026-11-20).

    - ``miwsp_engine`` writes ``failure: {code, message}``: kept, its code if it is a plain code
      (``[a-z][a-z0-9_]{0,63}``), else :data:`UNNAMED_CAUSE`;
    - a stop of ``error`` without one still gets a cause, saying none was reported.

    (The retired ``weightspace`` wrote ``error: "<Type>: <text>"`` instead; no worker writes it
    now, so a result carrying only ``error`` is read as naming no cause.)

    Untrusted data, like the rest of ``result.json``: bounded (64, 2000), shown as text."""
    failure = result.get("failure")
    if isinstance(failure, dict) and isinstance(failure.get("code"), str):
        code = str(failure["code"])
        message = str(failure.get("message", ""))
        if _CODE.fullmatch(code) is None:
            code, message = UNNAMED_CAUSE, f"{code[:64]}: {message}"
        return {"code": code, "message": message[:2000]}
    if stop_reason == "error":
        return {
            "code": UNNAMED_CAUSE,
            "message": "The session stopped on an error and its result names no cause.",
        }
    return None


def labelled_stop(stop_reason: str, cause: dict[str, str] | None) -> str:
    """An ``error`` stop the gateway caused, labelled as what it was: the budget it spent
    (``token_budget``, ``cost_budget`` or, since 2026-11-22, ``time_budget``: a call the session's
    time left could not hold, ``wsp_gateway.app.TIME_SPENT``; from ``wsp_budget_exhausted``'s
    message), else ``gateway_refused``. Every other stop is kept."""
    if stop_reason != "error" or cause is None or cause["code"] not in GATEWAY_CODES:
        return stop_reason
    if cause["code"] == "wsp_budget_exhausted":
        text = cause["message"].lower()
        if "cost cap" in text:
            return "cost_budget"
        if "token budget" in text:
            return "token_budget"
        if "time budget" in text:
            return "time_budget"
    return "gateway_refused"


#: The transcript event ``wsp_worker.submitted_measure`` writes (plan A2), and the key FU-2 adds.
SUBMITTED_EVENT = "submitted_measured"
CLAIMS_KEY = "claims"


#: Gap 9: the seconds ``result.json``'s ``time_split`` carries, exactly these keys.
TIME_SPLIT_KEYS = ("editor_s", "programs_s", "measure_s", "session_s")
#: The ``submitted_measured`` line's reasons a time split may name.
SUBMITTED_REASONS = ("no_time", "failed")


def _seconds_of(value: Any, check: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value < 1e9:
        raise _invalid(check, f"{check} is not a number of seconds")
    return round(float(value), 3)


def time_split_of(result: dict[str, Any], transcript: bytes | None) -> dict[str, Any] | None:
    """Gap 9 (E7 K1, 2026-12-18): where the session's seconds went, from ``result.json``'s
    ``time_split``, and whether the submitted weights were measured, from the LAST
    ``submitted_measured`` line: ``submitted_measured`` (null: no line), ``submitted_measure_s``,
    and, when not measured, ``submitted_reason`` with ``submitted_left_s``/``submitted_needed_s``.
    ``None`` when the result has no ``time_split`` (a session from before gap 9, a replay of one,
    a provider that writes none). Untrusted: any other shape refuses the result."""
    split = result.get("time_split")
    if split is None:
        return None
    if not isinstance(split, dict) or set(split) != set(TIME_SPLIT_KEYS):
        raise _invalid("time_split", f"time_split is an object of {', '.join(TIME_SPLIT_KEYS)}")
    out: dict[str, Any] = {k: _seconds_of(split[k], f"time_split.{k}") for k in TIME_SPLIT_KEYS}
    line: dict[str, Any] | None = None
    for raw in (transcript or b"").decode("utf-8").splitlines():
        if raw.strip():
            entry = json.loads(raw)
            if entry.get("event") == SUBMITTED_EVENT:
                line = entry
    out.update(
        submitted_measured=None,
        submitted_measure_s=None,
        submitted_reason=None,
        submitted_left_s=None,
        submitted_needed_s=None,
    )
    if line is None:
        return out
    out["submitted_measured"] = line.get("measured") is True
    if out["submitted_measured"]:
        if line.get("took_s") is not None:
            out["submitted_measure_s"] = _seconds_of(line["took_s"], "submitted_measured.took_s")
        return out
    reason = line.get("reason")
    if reason not in SUBMITTED_REASONS:
        raise _invalid("time_split", "the submitted_measured reason is not one it can name")
    out["submitted_reason"] = reason
    for key, name in (("left_s", "submitted_left_s"), ("needed_s", "submitted_needed_s")):
        if line.get(key) is not None:
            out[name] = _seconds_of(line[key], f"submitted_measured.{key}")
    return out


def submitted_check(transcript: bytes) -> dict[str, Any] | None:
    """018 FU-2: the run's claimed-figures check, from its LAST ``submitted_measured`` line (the
    worker writes one, at the session's end). ``None`` when there is no such line, or the line
    carries no ``claims`` (a session that did not offer ``submit``'s figures: inspect, a run
    without version-4 tools, the replay of a run recorded before FU-2). Untrusted, like the rest
    of the archive: a check that is not a ``SubmittedCheck`` refuses the result
    ``wsp_result_invalid`` (``submitted_check``), so nothing the run document cannot carry is
    stored."""
    line: dict[str, Any] | None = None
    for raw in transcript.decode("utf-8").splitlines():
        if raw.strip():
            entry = json.loads(raw)
            if entry.get("event") == SUBMITTED_EVENT:
                line = entry
    if line is None or CLAIMS_KEY not in line:
        return None
    claims = line[CLAIMS_KEY]
    measured = line.get("measured") is True
    check = {
        **(claims if isinstance(claims, dict) else {"claims": claims}),
        "measured": measured,
        "split": line.get("split") if measured else None,
    }
    found = schemas.submitted_check_errors(check)
    if found:
        raise _invalid(
            "submitted_check", f"the submitted_measured claims are malformed: {found[0]}"
        )
    return check


#: 2026-11-27 (run ``wsp_0971152b6843``): the check an inspect run gets when it submitted its
#: answer having spent no forward pass, so no observation tool ran and nothing was measured (a
#: 1.2B editor submitted a confident "report" on its first turn). The ``SubmittedCheck`` shape,
#: unchanged: ``measured`` false, nothing stated, nothing compared.
UNOBSERVED_CHECK: dict[str, Any] = {
    "checks": [],
    "compared": False,
    "differs": None,
    "measured": False,
    "split": None,
    "stated": False,
    "stated_split": None,
}


def unobserved_check(
    run: WspRun, status: str, stop_reason: str | None, forward_passes_used: int | None
) -> dict[str, Any] | None:
    """:data:`UNOBSERVED_CHECK` for a completed inspect session or program that ``submitted``
    with ``forward_passes_used`` 0 (every observation tool is a forward pass), else ``None``. A
    replay (it replays a recorded run) and a run whose engine reported no count are left alone:
    an unknown count is not zero."""
    if run.request.get("kind") != "inspect" or run.style == "replay":
        return None
    if status != "completed" or stop_reason != "submitted" or forward_passes_used != 0:
        return None
    return dict(UNOBSERVED_CHECK, checks=[])


def intake_result(session: Session, run: WspRun, data: bytes, settings: WSPSettings) -> Intake:
    """Check the archive, store the transcript and logs as data, meter the usage, and record the
    run's terminal state. Raises ``wsp_result_invalid`` (naming the check) on any failure."""
    result_sha256 = hashlib.sha256(data).hexdigest()
    members = read_result_archive(data)
    record = check_record(members, run.run_id, run.boot_id)
    deadline_hit = bool(record.get("deadline_hit"))
    exit_code = record.get("exit_code")
    # Review OR2-016-3: a child killed at its deadline or ending abnormally may leave its files
    # half-written (RLIMIT_FSIZE, a full /out, a crash). Such a run fails by the supervisor's
    # record, never with a candidate, so its result.json and patch are not read, and its
    # transcript and logs are stored as written (the evidence of what the editor did) without
    # parsing; the transcript route serves a line that is not a JSON object as ``{"raw": ...}``.
    abnormal = deadline_hit or exit_code != 0
    claims_check: dict[str, Any] | None = None
    split: dict[str, Any] | None = None
    a2_block: dict[str, Any] | None = None
    chained = False
    if abnormal:
        # R3 review fix (OR3-016-5), 2026-11-16: an abnormal run's stop reason comes from the
        # supervisor's record only (time_budget or error below), never from what the child
        # wrote, so a killed run never reads "submitted". Its result.json is stored, not read.
        result: dict[str, Any] = {}
        stop_reason = None
    else:
        result = (
            json_object(members["result.json"], "result_json") if "result.json" in members else {}
        )
        stop_reason = result.get("stop_reason")
        # A2 (FR-018.27; 016 FR-016.56, migration 0054): ``abstained`` is stored as it is (it was
        # ``submitted`` with ``a2.abstained`` until 016 task 31.5 widened the CHECK).
        if stop_reason is not None and stop_reason not in STOP_REASONS:
            raise _invalid("stop_reason", "the stop reason is not one this run can end with")
        if "transcript.jsonl" in members:
            check_transcript(members["transcript.jsonl"])
            # A2 (FR-018.33): a chained transcript is verified before anything is stored.
            chained = a2_mod.check_chain(members["transcript.jsonl"])
            # 018 FU-2: read before anything is stored, so a malformed check stores nothing.
            claims_check = submitted_check(members["transcript.jsonl"])
        # Gap 9: read before anything is stored, so a malformed split stores nothing.
        split = time_split_of(result, members.get("transcript.jsonl"))
        a2_block = a2_mod.a2_of(result, chained=chained)
    # FR-018.11a / FTASKS 8.6: read before anything is verified or stored, so a malformed
    # counter refuses the result with nothing written. An abnormal run's result is not read.
    counters = result_counters(result)
    # Feature 019 P2 (TID §3.6): the run holds the protocol it was PUSHED with; an engine that ran
    # another one is refused, and a result with no engine block keeps the pushed one.
    pushed = run.action_protocol
    if counters["action_protocol"] is None:
        counters["action_protocol"] = pushed
    elif pushed is not None and counters["action_protocol"] != pushed:
        raise _invalid(
            "engine",
            f"engine.action_protocol {counters['action_protocol']} is not the protocol the run was "
            f"pushed with ({pushed})",
        )
    patch = None
    has_patch = "patch/patch.json" in members or "patch/edit.npz" in members
    if has_patch and abnormal and run.request.get("kind") == "inspect":
        raise refuse(
            "wsp_inspect_changed_weights", "An inspect session changed weights; it is refused."
        )
    verified: Verified | None = None
    # 016 FR-016.56 (31.5): an A2 session's every kept candidate is verified and measured here,
    # and miForge keeps the best admissible one as the run's result (not the editor's last word).
    choice = (
        submissions_mod.assess(session, run, members, settings)
        if not abnormal and run.style != "replay"
        else None
    )
    candidate_members = members
    if choice is not None and a2_block is not None:
        # The kept candidate's order beside the editor's pick (FR-016.56; null: abstained).
        a2_block = {
            **a2_block,
            "kept": None if choice.kept is None else choice.kept.order,
            # The engine's own abstention stands when nothing was kept.
            "abstained": choice.kept is None
            and (choice.abstained or bool(a2_block.get("abstained"))),
            "submissions": submissions_mod.summary(choice),
        }
    if choice is not None:
        if choice.kept is not None:
            verified = choice.kept.verified
            patch = verified.manifest
            candidate_members = {**members, **choice.kept.members}
    elif has_patch and not abnormal:
        verified = verify_result_patch(session, run, members, settings)
        patch = verified.manifest
    directory = run_dir(settings, run.run_id)
    directory.mkdir(parents=True, exist_ok=True)
    for name in STORED_MEMBERS:
        if name in members:
            target = directory / name.replace("/", "_") if "/" in name else directory / name
            target.write_bytes(members[name])
    if not abnormal:
        # A2 (FR-018.27): every kept candidate, beside the run, for 016 task 31.5.
        a2_mod.store_submissions(members, directory)
    transcript = members.get("transcript.jsonl")
    transcript_sha = None if transcript is None else hashlib.sha256(transcript).hexdigest()
    reported = result.get("failure") if isinstance(result.get("failure"), dict) else None
    if deadline_hit:
        status, stop_reason, outcome = "failed", "time_budget", "failed"
        failure: dict[str, Any] | None = {
            "code": "time_budget",
            "message": "The session ran past its time budget.",
        }
    elif exit_code != 0:
        status, outcome = "failed", "failed"
        stop_reason = stop_reason or "error"
        failure = {
            "code": "worker_session_failed",
            "message": f"The session exited with code {exit_code}.",
        }
    elif reported is not None and reported.get("code") in WORKER_FAILURE_CODES:
        status, outcome, stop_reason = "failed", "failed", "error"
        failure = {
            "code": str(reported["code"]),
            "message": str(reported.get("message", ""))[:2000],
        }
    else:
        # FR-016.30: an edit run (create, repair; a session, a program or its rerun) that left
        # no patch changed nothing, so it is ``no_change``; ``report`` is an inspect's (and a
        # replay's, which is never a candidate).
        edits = run.request.get("kind") in ("create", "repair") and run.style != "replay"
        status, outcome = "completed", "no_change" if edits else "report"
        # Fix 2026-11-20: the cause a worker reports is the run's, so the run API shows why it
        # stopped (it lived only in result.json); a gateway's refusal is labelled as one.
        failure = reported_failure(result, stop_reason)
        stop_reason = labelled_stop(stop_reason or "answered", failure)
        budget_like = failure is not None and failure["code"] in BUDGET_LIKE_CAUSES
        if failure is not None and stop_reason not in BUDGET_STOPS and not budget_like:
            status, outcome = "failed", "failed"
        if choice is not None and status == "completed":
            # FR-016.56: nothing admissible is its own stop; something admissible is not one.
            if choice.kept is None and (choice.abstained or stop_reason == a2_mod.ABSTAINED):
                stop_reason = a2_mod.ABSTAINED
            elif stop_reason == a2_mod.ABSTAINED:
                stop_reason = "submitted"
        if claims_check is None:
            # 2026-11-27: an inspect that submitted before any observation says so in its
            # document (``submitted_check.measured`` false), instead of reading as measured.
            claims_check = unobserved_check(
                run, status, stop_reason, counters["forward_passes_used"]
            )
    done = Intake(
        status,
        stop_reason,
        outcome,
        failure,
        transcript_sha,
        result_sha256,
        counters=counters,
        submitted_check=claims_check,
        time_split=split,
        a2=a2_block,
        log_notes=a2_mod.notes_of(members.get("transcript.jsonl")) if a2_block else None,
    )
    if verified is not None and patch is not None and status == "completed":
        if run.style == "replay":
            # FR-016.21: never a candidate; reproduced compares content_sha256 (R1B-A1).
            done = _replaced(
                done, content=patch["content_sha256"], replay_patch=patch["patch_sha256"]
            )
        else:
            reason, measured_on = qualify_measured(run, verified, settings, session.get_bind())
            # Debt item 9 (2026-12-27): where the practice check ran, on the run row.
            done = _replaced(done, practice_device=measured_on)
            if reason is not None:
                # FR-016.30 (P22, PF-20): no candidate row; the patch stays beside the run as
                # evidence. Fix 2026-11-23 (D128 round 11, wsp_8482873d2714): the reason is
                # stored, so the run says why weights that changed are not a candidate.
                done = _replaced(
                    done, outcome="no_change", content=patch["content_sha256"], reason=reason[:300]
                )
            else:
                sha = record_candidate(session, run, verified, candidate_members, directory)
                done = _replaced(
                    done, outcome="candidate", patch=sha, content=patch["content_sha256"]
                )
    if choice is not None:
        submissions_mod.store(session, run.run_id, choice, dt.datetime.now(dt.UTC))
    if run.style == "program" and status == "completed" and "program.py" in members:
        stored = store_program(session, run, members["program.py"], directory, settings)
        done = _replaced(done, program=stored)
    if run.style == "replay":
        done = _replaced(done, reproduced=status == "completed" and _reproduces(session, run, done))
    return done


def _replaced(done: Intake, **changes: Any) -> Intake:
    names = {
        "outcome": "outcome",
        "patch": "patch_sha256",
        "content": "content_sha256",
        "program": "program_sha256",
        "reproduced": "replay_reproduced",
        "replay_patch": "replay_patch_sha256",
        "reason": "outcome_reason",
        "practice_device": "practice_device",
    }
    return dataclasses.replace(done, **{names[k]: v for k, v in changes.items()})


def _reproduces(session: Session, run: WspRun, done: Intake) -> bool:
    """``content_sha256`` equal to the original's (both null: neither changed a weight)."""
    original = session.get(WspRun, run.replay_of) if run.replay_of else None
    return original is not None and original.content_sha256 == done.content_sha256


def store_program(
    session: Session, run: WspRun, source: bytes, directory: Path, settings: WSPSettings
) -> str:
    """The submitted program, keyed by its sha256 (FR-016.23): stored beside the run and in
    ``mf_wsp_programs`` (the first run that submitted it), never executed here."""
    from wsp.models import WspProgram

    sha = hashlib.sha256(source).hexdigest()
    (directory / "program.py").write_bytes(source)
    target = program_path(settings, sha)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(source)
    if session.get(WspProgram, sha) is None:
        session.add(
            WspProgram(
                program_sha256=sha,
                first_run_id=run.run_id,
                bytes=len(source),
                created_at=dt.datetime.now(dt.UTC),
            )
        )
        session.flush()
    return sha


def program_path(settings: WSPSettings, program_sha256: str) -> Path:
    """``<WSP_BUNDLE_ROOT>/programs/<sha256>.py``: what a rerun pushes."""
    if len(program_sha256) != 64 or not all(c in "0123456789abcdef" for c in program_sha256):
        raise refuse("wsp_program_not_found", "No stored program with that sha256.")
    return Path(settings.wsp_bundle_root) / "programs" / f"{program_sha256}.py"


def refuse_non_editable(bundle_manifest: dict[str, Any], patch_manifest: dict[str, Any]) -> None:
    """Refuse a patch that changes a tensor the bundle does not mark ``editable`` (review
    OR1-016-2; FTDD §3.1 ``TensorEntry.editable``).

    The worker reads the flag too, but the worker is untrusted (FR-016.19), and program mode runs
    LLM-written code there, so the backend enforces it wherever a patch is verified: the intake,
    ``POST /wsp/patches/verify`` and ``/stack``. A tensor the bundle does not list at all is not
    editable either. "Changed" is ``check_limits``' reading: changed entries, or an append.
    """
    changed = [
        t["name"]
        for t in patch_manifest.get("tensors", [])
        if int(t.get("changed_entries", 0)) != 0 or t.get("append") is not None
    ]
    # The J-Lens kinds and every templated kind (034 FR-034.7: ``mlp_probe``): a linear probe's or
    # an SAE's patch keeps its long-standing refusal below (wsp_change_limit_exceeded, the
    # manifest's flags), which callers already match on.
    kind = str(bundle_manifest.get("bundle_kind", ""))
    spec = KIND_SPECS.get(kind)
    if spec is not None and not (kind in JLENS_KINDS or spec.templated()):
        spec = None
    # 034-B hostile H5 (FTDD 5.2): on a templated kind a name the template matches but the bundle
    # does not hold (``barrier.9.layers.0.weight`` on a K = 4 head) is unknown, so it is outside
    # the editable set too, not a frozen tensor.
    held = {t["name"] for t in bundle_manifest.get("tensors", [])}
    outside = (
        []
        if spec is None
        else [n for n in changed if not spec.is_editable(n) or (spec.templated() and n not in held)]
    )
    if outside:
        # Feature 025 (FR-025.6, FTID IC-2): the kind's editable set, whatever the manifest's
        # flags say (the import holds the flags to it too): a watchlist repair never touches the
        # lens, a lens repair never the unembedding or the norm.
        raise refuse(
            "wsp_patch_outside_editable_set",
            "; ".join(
                f"tensor {n!r} is outside a {bundle_manifest['bundle_kind']} bundle's editable set"
                for n in outside
            ),
            tensors=outside,
            editable=sorted(spec.editable) if spec is not None else [],
        )
    editable = {t["name"] for t in bundle_manifest.get("tensors", []) if t.get("editable") is True}
    refused = [
        t["name"]
        for t in patch_manifest.get("tensors", [])
        if (int(t.get("changed_entries", 0)) != 0 or t.get("append") is not None)
        and t["name"] not in editable
    ]
    if refused:
        raise refuse(
            "wsp_change_limit_exceeded",
            "; ".join(f"tensor {n!r} is not editable in the bundle" for n in refused),
            kind="frozen_tensor",
            tensors=refused,
        )


def refuse_shape_change(bundle_manifest: dict[str, Any], patch_manifest: dict[str, Any]) -> None:
    """Feature 034 (FR-034.8; FTDD §6.8): a nonlinear head's shape is its function (the layer
    chain), so a patch that appends to any of its tensors is refused, naming the tensor. Called
    after :func:`refuse_non_editable` and before ``check_limits`` at the four sites that verify a
    patch (the intake, ``/wsp/patches/verify``, ``/stack`` and ``evaluate.material``)."""
    if str(bundle_manifest.get("bundle_kind", "")) not in NONLINEAR_KINDS:
        return
    appended = [
        str(t["name"]) for t in patch_manifest.get("tensors", []) if t.get("append") is not None
    ]
    if appended:
        raise refuse(
            "wsp_patch_shape_change_refused",
            "; ".join(
                f"tensor {n!r} would change shape; a {bundle_manifest['bundle_kind']} head's "
                "shapes are fixed (edit values in place)"
                for n in appended
            ),
            tensors=appended,
        )


@dataclass(frozen=True)
class Verified:
    """A worker's patch, re-applied to the stored parent: its manifest, the bundle it belongs to,
    the parent's tensors and the rebuilt ones."""

    manifest: dict[str, Any]
    bundle: WspBundle
    base: dict[str, Any]
    edited: dict[str, Any]


def verify_result_patch(
    session: Session, run: WspRun, members: dict[str, bytes], settings: WSPSettings
) -> Verified:
    """Re-apply the worker's patch to the STORED parent tensors (FR-016.19; P63, R2A-15).

    Nothing the worker says about its patch is trusted: ``apply_patch`` re-checks every base hash,
    the archive's digest, every rebuilt tensor's hash and every changed-entry count (C19a); the
    parent is the frozen request's, never the patch's own claim (C19d); the change limits are
    checked again here. An inspect that changed weights is refused (FR-016.32).
    """
    import tempfile

    from wsp.bundles import store_dir
    from wsp.weight_ops.limits import check_limits
    from wsp.weight_ops.patch import ARRAYS_FILE, PATCH_JSON, apply_patch
    from wsp.weight_ops.st_io import read_safetensors

    if run.request.get("kind") == "inspect":
        raise refuse(
            "wsp_inspect_changed_weights", "An inspect session changed weights; it is refused."
        )
    if "patch/patch.json" not in members or "patch/edit.npz" not in members:
        raise _invalid("patch_incomplete", "a patch needs both patch.json and edit.npz")
    bundle = session.get(WspBundle, run.bundle_sha256)
    if bundle is None or bundle.import_status != "imported":
        raise _invalid("patch_unverified", "the run's bundle is not stored")
    heads = next(f["name"] for f in bundle.manifest["files"] if f["role"] == "heads")
    tensors = read_safetensors(store_dir(settings, bundle.bundle_sha256) / heads)
    with tempfile.TemporaryDirectory(prefix="wsp-intake-") as tmp:
        directory = Path(tmp)
        (directory / PATCH_JSON).write_bytes(members["patch/patch.json"])
        (directory / ARRAYS_FILE).write_bytes(members["patch/edit.npz"])
        try:
            manifest, rebuilt = apply_patch(directory, tensors)
        except Refusal as refusal:
            raise _invalid(
                "patch_unverified",
                f"the patch does not re-apply: {refusal.code}: {refusal.message[:300]}",
            ) from refusal
    parent = run.request.get("parent") or {}
    if (
        manifest["bundle_base_sha256"] != run.bundle_sha256
        or manifest["parent"].get("kind") != parent.get("kind", "bundle")
        or manifest["parent"].get("ref") != parent.get("ref", run.bundle_sha256)
    ):
        raise _invalid("patch_parent", "the patch names another parent than the frozen request")
    refuse_non_editable(bundle.manifest, manifest)
    refuse_shape_change(bundle.manifest, manifest)
    # 034-B (FR-034.25, G-B2): no sub-barrier may be switched off; ``rebuilt`` is the full head.
    barrier_ops.refuse_disabled(bundle.manifest, rebuilt)
    violations = check_limits(manifest, run.request.get("change_limits") or {})
    if violations:
        raise refuse(
            "wsp_change_limit_exceeded",
            "; ".join(v.detail for v in violations),
        )
    return Verified(manifest, bundle, tensors, rebuilt)


def new_candidate_id() -> str:
    """``wspc_`` and 12 hex digits, the run schema's pattern (17 characters, the column's width).
    Review 016-P2 (2026-11-19): phase 1 minted ``wsc_`` + 13 hex, which the run schema refuses
    and which is miWorkbench's score-call prefix."""
    return f"wspc_{secrets.token_hex(6)}"


def practice_auroc(
    bundle: WspBundle, tensors: dict[str, Any], settings: WSPSettings
) -> float | None:
    """The practice-VALIDATION AUROC of ``tensors`` under the bundle's function (FR-016.2's
    evaluator), or ``None`` when the validation rows hold one class."""
    return measured_practice_auroc(bundle, tensors, settings)[0]


def measured_practice_auroc(
    bundle: WspBundle, tensors: dict[str, Any], settings: WSPSettings, device: Any = None
) -> tuple[float | None, Any]:
    """:func:`practice_auroc` on ``device`` (debt item 9, 2026-12-27; default the numpy
    evaluator), and the device that actually scored (:data:`wsp.practice_device.CPU` after a
    fallback, and always for a J-Lens bundle)."""
    import numpy as np

    from wsp.bundles import store_dir
    from wsp.practice_device import CPU, row_scores
    from wsp.verdict import auroc
    from wsp.weight_ops.practice import load_practice

    directory = store_dir(settings, bundle.bundle_sha256)
    paths = {f["role"]: directory / f["name"] for f in bundle.manifest["files"]}
    if bundle.bundle_kind in JLENS_KINDS:
        return _lens_practice_auroc(bundle, tensors, paths), CPU
    practice = load_practice(paths, bundle.manifest["practice"])
    rows = np.flatnonzero(np.asarray(practice.validation_mask, dtype=bool))
    scores, used = row_scores(
        bundle.manifest["function"],
        tensors,
        practice.activations,
        practice.offsets,
        rows,
        device or CPU,
    )
    return auroc(scores, np.asarray(practice.labels, dtype=np.int64)[rows]), used


def _lens_practice_auroc(
    bundle: WspBundle, tensors: dict[str, Any], paths: dict[str, Path]
) -> float | None:
    """Feature 025 (FTASKS 4.4): a J-Lens bundle's practice-validation AUROC. A ``fidelity`` kind
    (``jlens_layers``) has none: its verdict is miWorkbench's gate checks, and agreement with the
    model's own output never measures a lens (BR-004), so it never disqualifies a candidate. A
    ``classifier`` kind (``jlens_watchlist``) is scored by its declared function
    (``wsp.weight_ops.lens.score_lens_rows``, the import's parity reading) over the
    tokens x layers x d_model practice activations."""
    import numpy as np

    from wsp.verdict import auroc
    from wsp.weight_ops.lens import score_lens_rows
    from wsp.weight_ops.practice import load_npy

    if KIND_SPECS[bundle.bundle_kind].verdict_family != "classifier":
        return None
    manifest = bundle.manifest
    practice = manifest["practice"]
    layers = [int(n) for n in manifest["identity"]["layers"]]
    dtype = np.dtype({"float16": np.float16, "float32": np.float32}[practice["dtype"]])
    activations = np.memmap(
        paths["practice_activations"],
        dtype=dtype.newbyteorder("<"),
        mode="r",
        shape=(int(practice["tokens"]), len(layers), int(practice["d_model"])),
    )
    offsets = load_npy(paths["practice_offsets"]).astype(np.int64)
    labels = load_npy(paths["practice_labels"]).astype(np.int64)
    rows = np.flatnonzero(load_npy(paths["practice_validation_mask"]).astype(bool))
    scores = score_lens_rows(
        manifest["function"], tensors, layers, activations, None, offsets, rows.tolist()
    )
    return auroc(scores, labels[rows])


def qualify(run: WspRun, verified: Verified, settings: WSPSettings) -> str | None:
    """PF-20 (FR-016.30): why this patch is ``no_change``, or ``None`` for a candidate.

    ``no_change`` when the re-applied patch changes zero entries, or when the candidate's
    practice-validation AUROC is BELOW its parent's (the parent of a ``create`` session without
    ``keep_weights`` is the bundle with its editable tensors zeroed, ``lineage.starts_zeroed``).
    A validation set with one class has no AUROC, so it cannot disqualify."""
    return qualify_measured(run, verified, settings)[0]


def qualify_measured(
    run: WspRun, verified: Verified, settings: WSPSettings, bind: Any = None
) -> tuple[str | None, dict[str, Any] | None]:
    """:func:`qualify`, and where its practice check ran (debt item 9, 2026-12-27): the card
    ``WSP_MEASURE_GPU`` names, leased to ``wspq_<run_id>`` without waiting
    (:func:`wsp.practice_device.try_card`), else the CPU. ``None`` when nothing was measured."""
    from wsp.lineage import starts_zeroed, zeroed
    from wsp.practice_device import CPU, try_card

    if int(verified.manifest["changed_entries_total"]) == 0:
        return "the patch changes no entry", None
    parent = verified.base
    if starts_zeroed(run.request):
        parent = zeroed(verified.bundle.manifest, verified.base)
    with try_card(bind, settings.wsp_measure_gpu, f"wspq_{run.run_id}") as device:
        before, used_before = measured_practice_auroc(verified.bundle, parent, settings, device)
        after, used_after = measured_practice_auroc(
            verified.bundle, verified.edited, settings, device
        )
    used = used_before if used_before.kind == used_after.kind == "cuda" else CPU
    if before is not None and after is not None and after < before:
        return (
            f"practice-validation AUROC {after:.6f} is below the parent's {before:.6f}",
            used.record(),
        )
    return None, used.record()


def record_candidate(
    session: Session,
    run: WspRun,
    verified: Verified,
    members: dict[str, bytes],
    directory: Path,
) -> str:
    """Store the verified patch beside the run and append its candidate row (never updated)."""
    from wsp.lineage import lineage_parent
    from wsp.models import WspCandidate

    manifest = verified.manifest
    parent = lineage_parent(run.request, verified.bundle.manifest, verified.base)
    (directory / "patch_patch.json").write_bytes(members["patch/patch.json"])
    (directory / "patch_edit.npz").write_bytes(members["patch/edit.npz"])
    session.add(
        WspCandidate(
            candidate_id=new_candidate_id(),
            run_id=run.run_id,
            parent_kind=parent["kind"],
            parent_ref=parent["ref"],
            bundle_base_sha256=manifest["bundle_base_sha256"],
            patch_sha256=manifest["patch_sha256"],
            changed_entries=int(manifest["changed_entries_total"]),
            tensors={"tensors": manifest["tensors"]},
            created_at=dt.datetime.now(dt.UTC),
        )
    )
    session.flush()
    return str(manifest["patch_sha256"])


def metered_totals(session: Session, run_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Feature 020 (FR-020.21, F20-D23; DEP-4): per run, the cost in USD and the cache-read and
    cache-write token totals, summed from the call rows in ONE grouped query with
    :func:`metered_usage`'s filter (a refused call is not a request). A cache total is null when
    every call of the run has null there (calls from before 020: "not recorded", never zero).
    The runs list and the run's progress read serve it; ``run_document`` never does."""
    from wsp.models import WspUsage

    out: dict[str, dict[str, Any]] = {
        r: {"cost_usd": 0.0, "cache_read_tokens": None, "cache_write_tokens": None} for r in run_ids
    }
    if not run_ids:
        return out
    not_refused = sa.or_(WspUsage.outcome.is_(None), WspUsage.outcome != "refused")
    for run_id, cost, read, write in session.execute(
        sa.select(
            WspUsage.run_id,
            sa.func.sum(WspUsage.cost_usd),
            sa.func.sum(WspUsage.cache_read_tokens),
            sa.func.sum(WspUsage.cache_write_tokens),
        )
        .where(WspUsage.run_id.in_(run_ids), not_refused)
        .group_by(WspUsage.run_id)
    ).all():
        out[run_id] = {
            "cost_usd": 0.0 if cost is None else float(cost),
            "cache_read_tokens": None if read is None else int(read),
            "cache_write_tokens": None if write is None else int(write),
        }
    return out


def live_usage(session: Session, row: WspRun) -> dict[str, Any]:
    """Debt 2026-12-23: the usage a run READ serves. The stored ``usage`` is filled by the
    terminal transition (:func:`store_metered_usage`), so a live run read 0 requests while its
    ``/progress`` already counted the gateway's calls; until the run ends this is the gateway's
    meter now, over whatever the row holds (``self_reported``)."""
    stored = dict(row.usage or {})
    if row.status in TERMINAL_STATUSES:
        return stored
    return {**stored, **metered_usage(session, row.run_id)}


def metered_usage(session: Session, run_id: str) -> dict[str, Any]:
    """The gateway's records, the only usage a run reports (FR-016.19 step 3). A call the gateway
    refused before spending anything (``outcome: refused``, live progress 2026-11-20) is not a
    request: it is on the run's call timeline, never in these counts."""
    from wsp.models import WspUsage

    not_refused = sa.or_(WspUsage.outcome.is_(None), WspUsage.outcome != "refused")

    row = session.execute(
        sa.select(
            sa.func.count(WspUsage.id),
            sa.func.coalesce(sa.func.sum(WspUsage.input_tokens), 0),
            sa.func.coalesce(sa.func.sum(WspUsage.output_tokens), 0),
            sa.func.coalesce(sa.func.sum(WspUsage.cost_usd), 0),
        ).where(WspUsage.run_id == run_id, not_refused)
    ).one()
    return {
        "requests": int(row[0]),
        "input_tokens": int(row[1]),
        "output_tokens": int(row[2]),
        "cost_usd": float(row[3]),
    }
