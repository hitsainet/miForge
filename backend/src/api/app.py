"""The FastAPI application factory  (tasks 5.1, 5.3; ADR-013, ADR-017, ADR-021).

**Every failure leaves this process as ``{"error": {"code", "message", "details"}}``.**
Success bodies stay plain JSON - no uniform wrapper, because a wrapper makes every client
unwrap twice and tells it nothing.

That envelope is installed as **exception handlers on the application**, not applied route
by route. The difference matters: a route that forgets to catch its own
:class:`core.errors.Refusal` would otherwise return a 500 with a stack trace, and a
refusal is *half this system's behaviour* (ADR-018) rather than an error path. Handlers on
the app mean a refusal raised anywhere - a route, a dependency, a service three calls down
- arrives at the client in one shape.

The reachability test asserts the handlers are present in the **live** handler registry and
that the envelope actually comes out of the transport, not that the functions exist.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.agent_origin import AgentIdentityMiddleware, mark_gated_routes
from api.health import router as health_router
from api.mcp_internal import router as mcp_internal_router
from api.mcp_oauth import router as mcp_oauth_router
from api.v1.router import api_v1_router
from core import atomic_dir
from core.config import get_settings
from core.errors import Refusal
from core.logging import configure_logging

log = logging.getLogger(__name__)

#: Refusal code -> HTTP status. **An explicit table with a documented default**, rather
#: than a status carried on each Refusal: the code is the thing a client matches on and it
#: is stable across repos, whereas the status is this transport's rendering of it. Keeping
#: the mapping here means a code used in both an HTTP route and a worker does not have to
#: carry an HTTP concept into the worker.
#:
#: The default is **400**, not 500: a Refusal is a deliberate, named "no", and reporting it
#: as a server error would send the reader looking for a bug in miForge instead of reading
#: the message, which says what to do next.
REFUSAL_STATUS: dict[str, int] = {
    "run_not_found": 404,
    "gpu_lease_held": 409,
    "gpu_lease_lost": 409,
    "database_unavailable": 503,
    # The stop's UPDATE waited past its lock bound and recorded nothing (F11 18.5): the
    # request was fine, the run row was held - a server-side condition, retryable.
    "run_row_busy": 503,
    "millm_not_configured": 503,
    "midataworks_not_configured": 503,
    "nvidia_smi_unavailable": 503,
    "nvidia_smi_timeout": 503,
    "nvidia_smi_failed": 503,
    "no_cuda_device_visible": 503,
    # ---- F5, checkpoints (FTDD 005 section 5.4) ----
    # Mapped rather than left to the 400 default because "no such checkpoint" reported as
    # "your request was bad" sends the reader to the wrong place, exactly as the suffix rule
    # below exists to prevent for an unconfigured sibling. The three 409s are conflicts with
    # the state of an artifact on disk, not with the request.
    "checkpoint_not_found": 404,
    "save_base_job_not_found": 404,
    "save_base_conflict": 409,
    "checkpoint_manifest_invalid": 409,
    "checkpoint_hash_mismatch": 409,
    "checkpoint_step_exists": 409,
    "artifact_already_exists": 409,
    "trainer_state_incomplete": 409,
    "trainer_state_absent": 409,
    "run_not_continuable": 409,
    "save_refused_missing_field": 409,
    # A misconfigured filesystem, not a bad request: the temp directory and the destination
    # are on different filesystems, so `rename(2)` is not atomic and the whole guarantee
    # would be void while every test still passed.
    "checkpoint_root_not_atomic": 500,
    # ---- F7, domain packs (FTDD 007 section 5's taxonomy) ----
    # **The 422-vs-503 split is the load-bearing line here** and the FTDD calls it "the
    # single most likely thing to be implemented carelessly": `midataworks_not_configured`
    # (503, above and by the suffix rule) says *the service is absent*, while
    # `pack_incomplete` and `pack_part_unresolved` say *your pack is wrong*. A standalone
    # operator must never be told the second when the first is true.
    #
    # Mapped rather than left to the 400 default because a pack that is missing a slot is not
    # a bad request - the request was fine and the artifact is not - and 422 is what F9 codes
    # its validity pill against. The two 409s are conflicts with the state of a stored
    # artifact: a committed version cannot be edited, and a pack a run cites cannot be
    # deleted.
    "pack_incomplete": 422,
    "pack_part_unresolved": 422,
    "part_unpinnable": 422,
    "retention_floor_missing": 422,
    "pack_document_invalid": 422,
    "pack_version_committed": 409,
    "pack_in_use": 409,
    "pack_not_found": 404,
    "pack_draft_not_found": 404,
    # A dry-run with no provider is an absent capability, not a bad request - and the
    # authoring step still saves without it (F7 E7), so this must not read as a failure of
    # the request that would have saved it.
    "provider_not_available": 503,
    # ---- F9, the artifact forest (FTDD 009 section 5.3) ----
    # The index could not be read. 503 rather than the 400 default because the request was
    # fine and a dependency is not: the manifests on disk are the record (ADR-004) and the
    # recovery is `reindex`, so reporting "your request was bad" would send the reader
    # looking for a mistake they did not make. `invalid_filter` keeps the 400 default,
    # which is exactly right - the filter *was* bad - and `run_not_found` is already 404
    # above.
    "index_unavailable": 503,
    # ---- F6, chaining (FTDD 006 section 5) ----
    # Each of these would otherwise fall to the documented 400 default, which is wrong in
    # the way this table exists to prevent: "your request was bad" sends the reader looking
    # for a mistake they did not make.
    "chain_not_found": 404,
    "chain_stage_invalid": 422,  # a well-formed request whose stage plan does not validate
    "chain_not_stoppable": 409,  # a conflict with the chain's state, not a bad request
    # Beside `gpu_lease_lost`, which is already 409 above: the same event, named for the
    # chain that lost the card rather than the run.
    "chain_lease_lost": 409,
    # ---- F11, §5.10 ----
    # 409, matching the `409 BARRIER_UNAVAILABLE` miLLM raises for the same condition: a
    # conflict with the serving deployment's configuration, not a malformed request. The
    # 400 default would tell the operator their request was wrong when the request was fine
    # and continuous batching is on.
    "weights_barrier_unavailable": 409,
    # ---- F11, resuming an attached run (D52, FTASKS 18.0) ----
    # Conflicts with the state of an artifact or of the serving process, never a malformed
    # request: the served model is not the checkpoint, a later checkpoint exists, the run's
    # acquisition mode has no submittable continue. The operator acts on the other side.
    "resume_served_model_mismatch": 409,
    "resume_identity_unverified": 409,
    "resume_not_from_latest": 409,
    "resume_from_outside_roots": 422,
    "continue_submit_mode_unsupported": 409,
    "checkpoint_config_unreadable": 409,
    # ---- F12, the approval gate and the settings surface (FTID section 5) ----
    # An identity that does not match the pattern is a bad request; an agent trying to
    # decide is forbidden, not malformed; the four 409s are conflicts with the approval's
    # state; a non-runtime key is a well-formed request for something this API will not do.
    "invalid_agent_identity": 400,
    "agent_cannot_decide": 403,
    "approval_not_found": 404,
    "approval_not_pending": 409,
    "approval_expired": 409,
    "approval_tampered": 409,
    # ---- Feature 023 (ENH-015): Connected clients are the operator's (FR-17) ----
    "mcp_clients_operator_only": 403,
    "mcp_client_not_found": 404,
    "mcp_client_name_invalid": 422,
    # The connection request is no longer waiting when the operator approves: a conflict.
    "mcp_auth_request_not_pending": 409,
    "mcp_auth_request_missing": 409,
    "approval_executor_missing": 409,
    # ENH-006 D79: a batch naming anything but waiting settings changes conflicts with those
    # requests' state; an empty or repeated list is a malformed request.
    "approval_batch_refused": 409,
    "approval_batch_invalid": 422,
    "setting_not_runtime": 422,
    "setting_value_invalid": 422,
    "setting_not_overridden": 404,
    # 013 G3: the history filtered by a name that is not a setting.
    "setting_unknown": 422,
    # ---- Archive (operator decision 2026-10-20) ----
    # An active run is never hidden: a conflict with the run's state, like
    # `run_not_continuable`. `part_not_found` was answering the 400 default since F10 - a
    # missing part is a 404, as `run_not_found` and `pack_not_found` are.
    "run_not_archivable": 409,
    "part_not_found": 404,
    # ---- Purge (operator decision 2026-10-20) ----
    # Only an archived item can be purged, and nothing outside the purge may still need it:
    # both are conflicts with the state of the item, not malformed requests. An agent asking
    # is forbidden, not malformed. A path that is a link or escapes its root is a conflict
    # with what is on disk.
    "not_archived": 409,
    "purge_blocked": 409,
    "purge_operator_only": 403,
    # ---- The Hugging Face token setting (2026-12-24, after miServer 034) ----
    # An agent saving, clearing or submitting a token is forbidden; no key to encrypt with is
    # a conflict with the deployment; an empty or malformed token is a bad request.
    "settings_operator_only": 403,
    "hf_token_from_agent": 403,
    # An agent naming a repository neither the operator nor an approval named (2026-12-24).
    "hf_token_test_repo_not_named": 403,
    "hf_token_test_repo_malformed": 422,
    "settings_key_missing": 409,
    # Nothing to test is a conflict with the configuration, not an absent service.
    "hf_token_not_configured": 409,
    "hf_token_empty": 422,
    "hf_token_malformed": 422,
    "purge_path_unsafe": 409,
    "purge_files_unmovable": 409,
    # 2026-12-24: a reindex against an artifact root that is not mounted would empty the index.
    "checkpoint_root_absent": 409,
    "run_log_root_absent": 409,
    "parts_root_absent": 409,
    "runs_active": 409,
    # ── Feature 016 (WSP): FTDD §5.6. Pinned by test_wsp_refusal_status.py; the
    # `*_not_configured` codes (wsp, miworkbench) take the suffix rule below. ──────────
    "provider_unavailable": 503,
    "provider_unknown": 422,
    "provider_operation_unsupported": 422,
    "wsp_bundle_invalid": 422,
    "wsp_bundle_hash_mismatch": 422,
    "wsp_bundle_format_refused": 422,
    "wsp_bundle_parity_failed": 422,
    "wsp_bundle_not_found": 404,
    "wsp_bundle_fetch_failed": 502,
    "wsp_sensitivity_mismatch": 409,
    "wsp_scorer_busy": 429,
    "wsp_bundle_too_large": 413,
    # Production defect 2026-11-20: the push would not fit the worker's /work (wsp.capacity).
    "wsp_bundle_too_large_for_worker": 413,
    # Production defect 2026-12-22: the working set would not fit the worker's memory limit.
    "wsp_bundle_too_large_for_worker_memory": 413,
    # Fix 2026-11-21: time_s under half of what forward_passes need (wsp.capacity.time_refusal).
    "wsp_time_budget_too_small": 422,
    "wsp_patch_malformed": 422,
    "wsp_patch_base_mismatch": 409,
    "wsp_patch_not_chained": 409,
    "wsp_change_limit_exceeded": 422,
    "wsp_feature_renumbered": 422,
    "wsp_phase_not_enabled": 409,
    "wsp_endpoint_unknown": 422,
    "wsp_endpoint_operator_only": 403,
    # 2026-11-20: what an agent's endpoint proposal may not carry (forge_wsp_register_endpoint).
    "wsp_endpoint_agent_key_refused": 403,
    "wsp_endpoint_agent_prices_refused": 403,
    "wsp_endpoint_agent_external_refused": 403,
    "wsp_endpoint_pricing_required": 422,
    "wsp_endpoint_protocol_unsupported": 422,
    # Feature 019 P2 (FR-019.11): a generic structured endpoint with no current protocol-test pass.
    "wsp_endpoint_protocol_untested": 409,
    "wsp_pool_size_above_maximum": 422,
    "wsp_endpoint_thinking_unsupported": 422,
    # Feature 020 (FR-020.1 to FR-020.6; TD-1): registration, PATCH, filing and start refusals.
    "endpoint_window_required": 422,
    "wsp_endpoint_cache_prices_required": 422,
    "wsp_endpoint_history_mode_refused": 422,
    "wsp_history_mode_conflict": 422,
    # Feature 018-P4 (FR-018.18): a replay of a run whose provider was retired. A conflict with
    # the run's provenance, not a bad request: the run exists and reads in full.
    "replay_unavailable_provider_retired": 409,
    "wsp_sensitive_data_external_endpoint": 403,
    # Feature 025 (J-Lens kinds; FTID IC-3): refused before anything is queued.
    "wsp_operation_not_supported_for_kind": 422,
    "wsp_patch_outside_editable_set": 422,
    "wsp_jlens_split_mismatch": 422,
    "wsp_editor_is_subject": 422,
    # Feature 034 (FTDD 034 §5.2): an append on a nonlinear head, a baseline outside the kind's
    # row, and a held-out head budget a run would exceed.
    "wsp_patch_shape_change_refused": 422,
    "wsp_baseline_unknown": 422,
    # D52b (operator 2026-12-28): a nonlinear request's first-call heads exceed 071's cap of 16.
    "wsp_score_first_call_over_cap": 422,
    "wsp_heldout_head_budget_exceeded": 422,
    # Feature 034-B (FTDD 034 §5.2): a barrier bundle or run with no judgeable coverage set, a
    # barrier repair without its objective, a disabled sub-barrier, a barrier bound for an
    # external editor without the operator's not_sensitive mark, and a stored barrier verdict
    # whose floor failed while its value is not regressed (an internal error: nothing stored).
    "wsp_barrier_coverage_set_missing": 422,
    "wsp_barrier_objective_required": 422,
    "wsp_barrier_disabled": 422,
    "wsp_barrier_external_refused": 403,
    "wsp_barrier_floor_inconsistent": 500,
    # Review 025 R1: a lens candidate's evaluate waits for lens scoring (FTASKS 4.4).
    "wsp_no_change": 409,
    "wsp_activation_identity_mismatch": 409,
    "wsp_cost_cap_above_maximum": 422,
    "wsp_session_not_active": 409,
    "wsp_reservation_closed": 409,
    "wsp_verdict_not_found": 404,
    "wsp_request_in_flight": 409,
    "wsp_endpoint_changed": 409,
    "wsp_endpoint_url_refused": 422,
    "wsp_queue_limit_reached": 429,
    "wsp_bundle_not_imported": 409,
    "wsp_sensitivity_raised": 409,
    "wsp_request_field_refused": 422,
    # 016 A2 (FR-016.61): a start body field missing or out of shape (objective, scope), named.
    "wsp_request_invalid": 422,
    # 016 A2 (FR-016.64): a bellwether probe could not be scored on both states.
    "wsp_bellwether_unscored": 422,
    # 018 A2 (FR-018.29): an A2 candidate not yet rebuilt by a replay, or not rebuilt by one.
    "wsp_candidate_reproduction_pending": 409,
    "wsp_candidate_not_reproduced": 409,
    "wsp_candidate_not_replayable": 409,
    "wsp_daily_spend_cap_reached": 429,
    "wsp_endpoint_key_binding_failed": 409,
    "wsp_approval_action_stale": 409,
    "wsp_program_nondeterministic": 422,
    "worker_not_idle": 409,
    "worker_file_mismatch": 422,
    "wsp_heldout_call_cap_reached": 429,
    "wsp_launcher_refused_in_production": 409,
    "wsp_request_sha256_mismatch": 409,
    "wsp_run_not_found": 404,
    "wsp_candidate_not_found": 404,
    # 2026-12-26: a queued re-score's job, and a race with one that just ended.
    "wsp_rescore_job_not_found": 404,
    "wsp_rescore_conflict": 409,
    # 2026-12-27: a re-score that already ended cannot be cancelled.
    "wsp_rescore_not_cancellable": 409,
    # 2026-12-27: the card an evaluation measures on is held (a training run); retry later.
    "wsp_measure_gpu_busy": 409,
    "wsp_program_not_found": 404,
    "wsp_run_not_cancellable": 409,
    # 016 FTASKS 30.8: a re-verdict with nothing to re-read, or of a J-Lens run.
    "wsp_reverdict_no_verdict": 409,
    "wsp_reverdict_unsupported": 409,
    # ENH-014 PW4-D1: a candidate-producing run on the built-in protocol-test bundle.
    "wsp_builtin_bundle_inspect_only": 409,
    "wsp_result_invalid": 422,
    "wsp_inspect_changed_weights": 422,
    "wsp_program_invalid": 422,
    "wsp_session_token_invalid": 401,
    "wsp_gateway_token_invalid": 401,
    "wsp_budget_exhausted": 429,
    "wsp_streaming_unsupported": 422,
    "wsp_resource_limit": 409,
}
DEFAULT_REFUSAL_STATUS = 400


def status_for(code: str) -> int:
    """The HTTP status for a refusal code.

    ``<service>_not_configured`` is matched by **suffix** as well as by the table, because
    ADR-010 fixes that spelling for every optional sibling and a new one must not need an
    edit here to be reported as 503 rather than 400 - a missing entry would otherwise turn
    "this sibling is not configured" into "your request was bad", which sends the reader
    to the wrong place entirely.
    """
    if code in REFUSAL_STATUS:
        return REFUSAL_STATUS[code]
    if code.endswith("_not_configured"):
        return 503
    return DEFAULT_REFUSAL_STATUS


async def refusal_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Render a :class:`Refusal` as the envelope."""
    assert isinstance(exc, Refusal)
    status = status_for(exc.code)
    log.info(
        "refused",
        extra={"code": exc.code, "status": status, "details": exc.details},
    )
    return JSONResponse(status_code=status, content=exc.envelope())


async def validation_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Render a request-validation failure as the envelope.

    FastAPI's default body is a bare ``{"detail": [...]}``, which is a *second* error shape
    on the same API. One shape or none: a client that has to recognise two is a client that
    will recognise one.
    """
    assert isinstance(exc, RequestValidationError)
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "validation_failed",
                "message": "The request body or parameters did not validate. See details "
                "for the offending fields.",
                # `errors()` carries exception objects in `ctx`; `str` them so the body is
                # JSON-serialisable rather than failing while reporting a failure.
                "details": {"fields": _jsonable(exc.errors())},
            }
        },
    )


async def http_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Render Starlette's ``HTTPException`` - including a 404 for an unknown path."""
    assert isinstance(exc, StarletteHTTPException)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": f"http_{exc.status_code}",
                "message": str(exc.detail),
                "details": {},
            }
        },
    )


async def unhandled_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Last resort: an unexpected exception still leaves as the envelope.

    The message deliberately carries **no** exception text. An unhandled exception's
    message is the one place a connection string or a token can reach a client body
    (ADR-020); it is logged with its traceback instead, where the ``run_id`` binding makes
    it findable.
    """
    log.exception("unhandled exception", extra={"code": "internal_error"})
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "internal_error",
                "message": "An unexpected error occurred. Check the server logs for the "
                "correlated entry.",
                "details": {},
            }
        },
    )


def _jsonable(value: Any) -> Any:
    """Coerce pydantic's error structures to JSON-safe values."""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def create_app() -> FastAPI:
    """Build the application: handlers first, then routers.

    Handlers before routers is not cosmetic - a router whose import raised would otherwise
    leave an app with no envelope at all, and the first symptom would be a 500 with a
    stack trace in production.
    """
    settings = get_settings()
    configure_logging(settings.log_level)

    # ⚠ FR-005.5, AT STARTUP RATHER THAN AT THE FIRST SAVE. `atomic_dir` already refuses
    # `checkpoint_root_not_atomic` when it publishes, which is correct and is not enough: a
    # save point arrives hours into a run, so a misconfigured root is discovered at the
    # moment the first checkpoint would have been written and the run has nothing to show
    # for the time. The refusal was reachable and the DISCOVERY was late.
    #
    # Logged rather than raised, and that is the whole design decision here. Refusing to
    # construct the app would make an unwritable artifact root take down `/api/health`,
    # `GET /packs` and every screen that touches no artifact at all — and the operator
    # would be diagnosing a dead API rather than a misconfigured mount. The capability that
    # is actually unavailable is *saving*, and `atomic_dir` still refuses that by name with
    # both paths. So this is the early WARNING, not a second gate (ADR-013: name what
    # failed; never substitute a different behaviour for a missing one).
    try:
        atomic_dir.verify_root_is_atomic(settings.checkpoint_root)
    except Refusal as refusal:
        log.error(
            "the artifact root cannot publish atomically",
            extra={
                "code": refusal.code,
                "root": str(settings.checkpoint_root),
                "detail": refusal.message,
                "consequence": (
                    "Saves will refuse by name when they are attempted. Every other "
                    "surface is unaffected, which is why this is reported and not raised."
                ),
            },
        )

    app = FastAPI(
        title="miForge",
        version="0.5.0",
        description=(
            "miForge makes weights - creating them from scratch, changing them in place, "
            "or adding adapters that compose with them."
        ),
        # OpenAPI at a stable, versionless path for the same reason health is versionless.
        openapi_url="/api/openapi.json",
        docs_url="/api/docs",
        redoc_url=None,
    )

    app.add_exception_handler(Refusal, refusal_handler)
    app.add_exception_handler(RequestValidationError, validation_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(Exception, unhandled_handler)

    # Health sits at /api/health, outside the version prefix (ADR-013).
    app.include_router(health_router, prefix="/api")
    app.include_router(api_v1_router)
    # Feature 023 (ENH-015): the MCP authorization server at the ROOT (the Ingress routes these
    # paths of the MCP host only; contract constants.paths), and the MCP pod's token check at
    # /internal (no Ingress routes it). The origin table is checked here: an app with an unusable
    # one (an http origin that is not loopback) refuses to start (contract origins).
    from services.mcp_auth import origins as mcp_origins
    from services.mcp_auth import service as mcp_auth

    mcp_origins.parse(settings.mcp_oauth_origins)
    app.include_router(mcp_oauth_router)
    app.include_router(mcp_internal_router)
    # The client-connection approval's executor (023-D3): without it an Approve of an
    # mcp_client_connect row fails `approval_executor_missing` and no client ever connects.
    mcp_auth.register_executor()

    # F12: a malformed agent header is refused on every route (FR-012.22), and every gated
    # route publishes its approval action in the OpenAPI document - which the MCP server's
    # contract and the coverage guards read (FR-012.21).
    app.add_middleware(AgentIdentityMiddleware)
    mark_gated_routes(app)

    return app


def create_asgi_app() -> Any:
    """The application as it is actually served: FastAPI wrapped by Socket.IO.

    This is the object ``uvicorn`` is pointed at. Wrapping rather than mounting, because
    engine.io's HTTP polling transport does not survive a Starlette ``Mount`` intact.
    Separated from :func:`create_app` so the test suite can exercise the REST surface with
    ``TestClient`` without a Redis message queue being required to construct it.
    """
    from api.sockets import asgi_app

    app = create_app()
    # F12: the runtime settings overrides are read once at startup, so a restart keeps them
    # (FR-012.8). Here and not in `create_app`, because the test suite builds that hundreds of
    # times with no database behind it; this is the object uvicorn serves.
    app.router.on_startup.append(load_runtime_settings)
    app.router.on_startup.append(warn_retired_settings)
    return asgi_app(app)


def warn_retired_settings() -> None:
    """Warn at API start about a set retired DPO setting (028 review round 1)."""
    from training.signals.settings import warn_retired_dpo_settings

    warn_retired_dpo_settings()


def load_runtime_settings() -> None:
    """Fill the override cache from ``mf_settings``, then apply the log level in force.

    A failure to read is logged, never fatal. **The log level is re-applied here** (013 G1,
    ENH-003 section 3.4): ``create_app`` configured logging from the ENVIRONMENT's value, before
    any override was readable, so until 2026-10-20 a restart left the API logging at the env
    level while ``GET /settings`` reported the override in force - until the next write.
    """
    from core.logging import configure_logging
    from core.runtime_settings import effective_settings, refresh_from_database

    refresh_from_database()
    configure_logging(effective_settings().log_level)
    _record_legacy_names()


def _record_legacy_names() -> None:
    """Feature 015 (FR-015.6): warn once per old ``MILLM_*`` name in use and record it."""
    from core.config import get_settings
    from core.legacy_names import log_in_use
    from services.legacy_names import store

    resolution = get_settings()._legacy_names
    log_in_use(resolution)
    store.record(resolution, reporter=store.api_reporter())
