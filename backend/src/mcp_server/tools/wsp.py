"""Category ``wsp``: weight-space programming sessions (feature 016; FR-016.38).

Phase 1 registered ``forge_wsp_start_run``, with its gate (R3A-4, PF-58); every other 016 WSP route
carries a temporary ``ROUTE_EXEMPT`` row until FTASKS 21.1 adds its tool in phase 3. Feature 018
(FR-018.19) adds ``forge_wsp_test_endpoint_protocol``. Feature 019 P3 (TID §3.11) adds the read
``forge_wsp_get_pool``.

Feature 020 (FR-020.25): ``forge_wsp_register_endpoint`` declares ``history_mode`` (a local endpoint
may be ``append_only``), and both descriptions name the hosted path's refusals and history modes. No
tool is added.

``forge_wsp_list_endpoints`` (2026-11-25, the MCP gap of ENH-010's finish plan, track A) reads
the editor endpoints: ``GET /wsp/endpoints``'s fields for each, without the prices and the key's
fingerprint (:data:`WITHHELD`). The route never serves a key or its ciphertext.

``forge_wsp_register_endpoint`` (2026-11-20) PROPOSES a local editor endpoint with no key and no
prices: the route files it as ``wsp_endpoint_register`` and registers it once the operator
approves. The tool declares no ``api_key``, price or ``locality`` argument, so the MCP layer refuses
one by name; the route refuses them again for any agent that calls REST directly. The endpoint
PATCH and DELETE have no tool, for good: they are the operator's (``403 wsp_endpoint_operator_only``
for an agent), on miForge's Editor endpoints screen.
"""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from ..client import ForgeClient, ForgeError
from ..context import JOB, READ, WAITS, ToolContext
from ..health_gate import gated_call
from .core import ACQUISITION_BOUNDARY

#: ``wsp.endpoints.ENDPOINT_ID`` as a JSON-schema pattern (no look-ahead: Rust's regex).
ENDPOINT_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,39}$"

#: 016 FTASKS 30.8: what every re-verdict tool says about where its value comes from.
REVERDICT_TEXT = (
    "A re-verdict reads ONLY the run's stored verdict (its per-set intervals, heads, "
    "retention and eta_twin) and the run's frozen request, and concludes the value again "
    "under today's decision rules: no rows are resampled and no scorer is called. Rules "
    "that need new draws or heads (the K selection-matched controls, the same-support "
    "control, the grouped resample) are listed in not_reevaluated. A jlens_layers run is "
    "re-read from its stored per-head gate checks, judged on the layers its patch edits. "
    "Refused wsp_reverdict_no_verdict (409) for a run without an answered verdict and "
    "wsp_reverdict_unsupported (409) for a J-Lens watchlist run."
)

StartBody = Annotated[
    dict[str, Any],
    Field(
        description=(
            "The start body, as forge_validate_run's WSP twin takes it: bundle {owner, bundle_id, "
            "bundle_sha256}, kind (inspect | create | repair), mode (session | program), task, "
            "objective (required: what the run is for, in words, shown to the operator; a start "
            "without it is refused wsp_request_invalid), "
            "endpoint_id, sensitivity (the bundle's own), primary_sets, and optionally scope "
            "({tensors?: names or null, metrics?: auroc | recall_at_bar | false_alarm_rate}: what "
            "the run may change; omitted, the change limits' allowed_tensors and every guarded "
            "metric; a verdict that finds a change outside it reads out_of_scope with "
            "out_of_scope_moves, never improved), budgets, "
            "change_limits, observation_tools, provider ({id}: miwsp_engine, the default and the "
            "only one; weightspace was retired and is refused provider_unknown), caller_ref. "
            "miwsp_engine also takes thinking (off | on | default, or on an external endpoint an "
            "effort: low | medium | high; omitted, the endpoint's setting) and, with thinking on, "
            "thinking_tokens (the reasoning allowance per turn; omitted, the endpoint's, else "
            "4096). The run freezes the thinking in effect: its request shows thinking and "
            "thinking_tokens, and its list row reasoning_returned. "
            "It takes output_cap (on | off; omitted, the endpoint's): off names no "
            "per-turn output cap, so a reply may use the room the context window has left. "
            "miwsp_engine also takes paging (on | off; omitted, the endpoint's, on by default): "
            "on pages bulky tool results out of the editor's history after a few turns (the "
            "editor can recall them) and keeps an experiment ledger in every request; the run's "
            "list row shows pages_out, recalls, ledger_rows and peak_prompt_tokens. On an "
            "endpoint whose history_mode is append_only, paging is off and a body naming paging "
            "on is refused wsp_history_mode_conflict. "
            "miwsp_engine also takes python (on | off; omitted, on): off gives the editor no "
            "python tool for this run, and the request freezes python: off. "
            "A create run without keep_weights builds from zero, in mode session or program (a "
            "program create is frozen with start: zeroed, so its program's base and every tensor "
            "it does not return start at zero; its program may compute statistics of the practice "
            "support rows, never held-out ones). Either takes construct_margin (0..0.5): its "
            "verdict then carries construction, verdict constructed when the candidate's held-out "
            "AUROC is at most that margin below the best practice-only refit's; observation_tools "
            "may name class_statistics (practice rows only). observation_tools names a tool as "
            "name@version or as a bare name (its newest version). "
            "miwsp_engine also takes fitting (no_fitting | closed_form_only; omitted, "
            "no_fitting): no_fitting refuses every closed-form solve (numpy.linalg lstsq, solve, "
            "pinv, inv, tensorsolve, tensorinv) in the editor's cells and programs with "
            "wsp_fitting_refused, closed_form_only allows one per session; a post-run scan of the "
            "editor's code is recorded either way, and it cannot see a solve written out by hand "
            "elementwise (its blind spot). budgets.evaluations (omitted, 20) caps the scored "
            "practice evaluations, and action_limits {cell_time_s (20), tool_chars (the "
            "wsp_tool_chars setting, 6000 by default), "
            "malformed_retries (2)} sets the per-action limits stated to the editor. The run's "
            "record shows a2: evaluations used, candidates, editor_pick, never_evaluated, "
            "abstained, the fitting summary and whether the transcript was hash-chained. "
            "A barrier_probe repair also takes barrier_objective (fewer_false_fires | "
            "more_coverage), what its verdict judges: required on a barrier repair (missing is "
            "refused wsp_barrier_objective_required) and refused validation_failed on any other "
            "bundle kind; the run freezes it, and under either a candidate that stops covering an "
            "unsafe row the parent covered is regressed."
        )
    ),
]


#: What ``forge_wsp_list_endpoints`` leaves out of each endpoint: the four prices
#: (``wsp.endpoints.PRICE_FIELDS``, a literal here because the MCP server does not import the
#: backend) and the key's fingerprint. ``has_key`` (whether one is sealed) stays.
WITHHELD = (
    "price_in_per_mtok",
    "price_out_per_mtok",
    "price_cache_write_per_mtok",
    "price_cache_read_per_mtok",
    "key_fingerprint",
)


#: What the WSP run reads (2026-11-26) remove wherever it appears in an answer, at any depth: the
#: same keys as :data:`WITHHELD`, and ``api_key`` (no route serves one; a read never relays it).
RUN_READ_WITHHELD = (*WITHHELD, "api_key")

#: A WSP run id as ``wsp.runs.new_run_id`` makes it: ``wsp_`` and 12 characters (no slash).
WSP_RUN_ID_PATTERN = r"^wsp_[A-Za-z0-9]{1,12}$"
WspRunId = Annotated[
    str,
    Field(
        pattern=WSP_RUN_ID_PATTERN,
        description="A WSP run id (wsp_ and 12 characters), as forge_wsp_start_run returned it.",
    ),
]

#: ENH-014 PW4 (FTDD 022 §4): a sha256 as the routes take it, and a candidate id as
#: ``wsp.runs.new_candidate_id`` makes it.
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$", description="A sha256, 64 hex digits.")]
CANDIDATE_ID_PATTERN = r"^wspc_[0-9a-f]{12}$"
#: ``api.v1.endpoints.wsp_ops.MAX_STACK`` and ``MAX_PATCH_JSON_BYTES``, as literals (the MCP server
#: imports no backend module); ``test_wsp_pw4_tools.py`` pins them equal.
PATCH_MAX_STACK = 32
PATCH_JSON_BYTES_MAX = 4 << 20
#: The patch tool's whole budget of patch bytes per call, ``patch.json`` and ``edit.npz`` together,
#: inside the MCP pod's 512 MiB (``gitops/pilot/mcp.yaml``). Train PW4 review: the budget first
#: covered ``edit.npz`` only, so 32 patches with ``patch.json`` at the route's 4 MiB bound grew the
#: process by 528 MiB (measured, with 32 MiB of arrays); with one budget the measured peak growth
#: is about 150 MiB.
PATCH_TOOL_BYTES_MAX = 32 << 20
#: What the patch tool never returns: the stacked patch inline, or any part of one.
PATCH_BYTES_KEYS = ("patch", "patch_json", "edit_npz_base64")

#: The transcript tool's page bounds: entries per page, and the JSON bytes of a page's entries.
TRANSCRIPT_PAGE_DEFAULT, TRANSCRIPT_PAGE_MAX = 20, 100
TRANSCRIPT_BYTES_DEFAULT, TRANSCRIPT_BYTES_MAX = 64 * 1024, 256 * 1024


def withheld_removed(answer: Any) -> Any:
    """``answer`` with every :data:`RUN_READ_WITHHELD` key removed at any depth (a dict's keys,
    inside lists too); everything else, refusals included, as it came."""
    if isinstance(answer, dict):
        return {k: withheld_removed(v) for k, v in answer.items() if k not in RUN_READ_WITHHELD}
    if isinstance(answer, list):
        return [withheld_removed(item) for item in answer]
    return answer


def without_prices_or_key(listing: Any) -> Any:
    """``GET /wsp/endpoints``'s answer with :data:`WITHHELD` removed from every endpoint; any
    other answer (a refusal, an unexpected shape) is returned as it came."""
    if not isinstance(listing, dict) or not isinstance(listing.get("endpoints"), list):
        return listing
    return {
        **listing,
        "endpoints": [
            ({k: v for k, v in row.items() if k not in WITHHELD} if isinstance(row, dict) else row)
            for row in listing["endpoints"]
        ],
    }


def register(mcp: MCPServer, client: ForgeClient, ctx: ToolContext) -> None:
    @mcp.tool(
        description=(
            "Start a weight-space programming session: an editor LLM reads and edits the bundle's "
            "weights in an isolated worker, within the frozen token, cost and time budget. The "
            "provider is miwsp_engine (the suite's own engine: one action per turn, in the "
            "endpoint's action protocol, tool_calls or structured; run "
            "forge_wsp_test_endpoint_protocol on an endpoint first; it thinks or not as the "
            "endpoint's thinking says, unless the body's thinking overrides it). "
            "The run is queued; poll it by run_id. An inspect through a local endpoint runs at "
            "once. Runs share a pool of workers, one session each; forge_wsp_get_pool shows "
            "which are busy and why a queued run waits (one active run per editor endpoint, "
            "and per miServer server). Each endpoint keeps its history one of two ways "
            "(history_mode): paging rewrites older tool results into page stubs; append_only "
            "never changes what was sent, so a hosted model's cache serves it (an external "
            "endpoint's default, and an external Anthropic endpoint's only mode). A start on an "
            "external endpoint with no stated context window is refused endpoint_window_required "
            "(the operator sets the window), and one on an external Anthropic endpoint without "
            "both cache prices wsp_endpoint_cache_prices_required (the operator registers it "
            "again); nothing is queued. When the editor refuses the task, the session ends at "
            "once and the run fails with failure.code editor_refused, the category in its "
            "message, and keeps no candidate."
            + WAITS
            + " Action wsp_session, or wsp_session_external when the endpoint is external."
        )
    )
    async def forge_wsp_start_run(body: StartBody) -> Any:
        """Start a WSP session run."""
        return await gated_call(ctx.gate, JOB, lambda: client.post("/wsp/runs", json_body=body))

    @mcp.tool(
        description=(
            "Submit your own hand-written WSP program for a verdict, with no editor model: it is "
            "scored exactly like an editor-written candidate. The run copies like_run_id's frozen "
            "request (a session or program run that edits weights: its bundle, kind, change "
            "limits, primary sets and guards), runs the program twice in the same isolated "
            "worker sandbox on the support set (practice or practice_train; refused "
            "wsp_program_nondeterministic when the two edits differ), and its candidate is "
            "verified, qualified and evaluated by the same code. The program is Python using the "
            "program-mode API (read forge_wsp_get_program for an editor-written example), at "
            "most 1 MiB. The frozen request's author records that an agent (your name) wrote "
            "it. Returns {run_id, request_sha256, status: queued, program_sha256, author}; read "
            "it with forge_wsp_get_run, then its candidate's verdict."
            + WAITS
            + " Action wsp_session."
        )
    )
    async def forge_wsp_submit_program(
        like_run_id: WspRunId,
        program: Annotated[
            str,
            Field(min_length=1, max_length=1 << 20, description="The program's Python source."),
        ],
        support_kind: Annotated[
            Literal["practice", "practice_train"],
            Field(description="The support set the program is built on."),
        ] = "practice_train",
    ) -> Any:
        """Submit a hand-written WSP program for a verdict (gated: wsp_session)."""
        return await gated_call(
            ctx.gate,
            JOB,
            lambda: client.post(
                "/wsp/submissions",
                json_body={
                    "like_run_id": like_run_id,
                    "program": program,
                    "support_set": {"kind": support_kind},
                },
            ),
        )

    @mcp.tool(
        description=(
            "Dry-run a WSP start body: freeze it exactly as forge_wsp_start_run would, with the "
            "same checks and the same refusals (the bundle, the endpoint and its runs_refused, "
            "the protocol test, the budgets, change limits, observation tools, thinking, paging, "
            "python, sensitivity), and return what the run would store: the frozen request, its "
            "request_sha256, the approval action the start would file (null when it would run at "
            "once), the endpoint's locality, the sensitivity and the budgets. Creates no run, "
            "files no approval and calls no editor. Use it to check a body before filing a start "
            "that waits for the operator."
        )
    )
    async def forge_wsp_validate_run(body: StartBody) -> Any:
        """Validate and freeze a WSP start body without starting it."""
        return await gated_call(
            ctx.gate, READ, lambda: client.post("/wsp/runs/validate", json_body=body)
        )

    @mcp.tool(
        description=(
            "Test an editor endpoint's action protocol (tool_calls or structured, the operator's "
            "setting on the endpoint): a short inspect session of miwsp_engine on miForge's "
            "built-in test bundle, through the normal run path, the gateway and its metering. "
            "Returns {run_id, status, thinking}; the run's row in the WSP run list then shows "
            "refused_turns (0 means the editor kept to one action per turn), handoffs and, when "
            "the endpoint's thinking is on, reasoning_returned (true when the server sent the "
            "editor's reasoning back, so it honours thinking). Needs miwsp_engine "
            "enabled (provider_unavailable otherwise). A local endpoint's test runs at once. "
            "The result is stored on the endpoint when the run ends (GET /api/v1/wsp/endpoints "
            "shows protocol_test: passed or failed, the run, when, and the base URL, model and "
            "protocol tested): a pass is a completed run with zero refused turns and at least one "
            "served call. A GENERIC structured endpoint runs nothing but this test until it "
            "passes (wsp_endpoint_protocol_untested, 409), and a change of its protocol clears "
            "the pass; a miServer endpoint needs no pass."
            + WAITS
            + " Action wsp_session_external when the endpoint is external; the operator changes "
            "an endpoint's protocol, never an agent."
        )
    )
    async def forge_wsp_test_endpoint_protocol(
        endpoint_id: Annotated[str, Field(description="The editor endpoint's id.")],
        caller_ref: Annotated[
            str | None,
            Field(description="Your own reference, kept on the run (at most 64 characters)."),
        ] = None,
    ) -> Any:
        """Start an endpoint's protocol test run."""
        body = {} if caller_ref is None else {"caller_ref": caller_ref}
        return await gated_call(
            ctx.gate,
            JOB,
            lambda: client.post(f"/wsp/endpoints/{endpoint_id}/protocol-test", json_body=body),
        )

    @mcp.tool(
        description=(
            "Read the WSP worker pool: how many workers are busy, idle, restarting (its "
            "session ended and its pod is being replaced; it takes work again once a fresh pod "
            "answers) or not answering, the "
            "pool size and the provisioned maximum, runs queued per editor endpoint, and active "
            "runs that share one server. Read-only. Use it to see why a run waits."
        )
    )
    async def forge_wsp_get_pool() -> Any:
        """Read the WSP worker pool."""
        return await gated_call(ctx.gate, READ, lambda: client.get("/wsp/pool"))

    @mcp.tool(
        description=(
            "List how many times each held-out set has been scored: one row per owner, set "
            "name, row_ids_sha256 and experiment (the run's caller_ref, or empty), with "
            "heldout_uses, last_used_at and last_candidate_id. A second use in one experiment "
            "flags the next verdict not_blind (a flag, never a block). A "
            "use is counted inside a verdict's transaction, so a failed scoring never counts. "
            "Read it before and after an evaluation to see the uses it spent. Read-only."
        )
    )
    async def forge_wsp_list_heldout_uses() -> Any:
        """List each held-out set's use count."""
        return await gated_call(ctx.gate, READ, lambda: client.get("/wsp/heldout-uses"))

    @mcp.tool(
        description=(
            "List the editor endpoints WSP sessions can run on: each one's id, kind, base URL, "
            "model, locality, serving, action protocol, thinking, output cap, paging, history "
            "mode, output ceiling, whether a key is sealed, the context window (stated, read at "
            "registration, read by the latest run, what the next run expects and what a run "
            "uses when its read fails), runs_refused (why a start would be refused today) and "
            "the latest protocol test. Read-only. No key and no prices: those are the "
            "operator's, on miForge's Editor endpoints screen. Use an id in forge_wsp_start_run "
            "or forge_wsp_test_endpoint_protocol."
        )
    )
    async def forge_wsp_list_endpoints() -> Any:
        """List the WSP editor endpoints, without prices or key."""

        async def call() -> Any:
            return without_prices_or_key(await client.get("/wsp/endpoints"))

        return await gated_call(ctx.gate, READ, call)

    @mcp.tool(
        description=(
            "Propose a LOCAL editor endpoint for WSP sessions: an OpenAI-compatible or Anthropic "
            "server on a private, loopback or cluster host (for example miServer in the cluster, "
            "serving: miserver). Agents propose local endpoints only. It carries no API key and "
            "no prices: an agent cannot send either, and an external endpoint (which needs both, "
            "its window and, for Anthropic, both cache prices) is the operator's, on miForge's "
            "Editor endpoints screen. A local endpoint keeps history_mode paging unless you name "
            "append_only (nothing already sent changes). The route refuses a key, a price, or an "
            "external base_url before filing anything (wsp_endpoint_agent_key_refused, "
            "wsp_endpoint_agent_prices_refused, wsp_endpoint_agent_external_refused), and runs the "
            "registration's own checks (the host allowlist, serving: miserver for a miServer "
            "host; structured on any openai_compatible endpoint, a generic one then running only "
            "its protocol test until that passes; thinking on only on miServer). Once the "
            "operator approves, "
            "miForge registers it once and the approval's result is the endpoint (without a "
            "key). Then use its id in forge_wsp_start_run, or run "
            "forge_wsp_test_endpoint_protocol on it." + WAITS + " Action wsp_endpoint_register."
        )
    )
    async def forge_wsp_register_endpoint(
        endpoint_id: Annotated[
            str,
            Field(
                pattern=ENDPOINT_ID_PATTERN,
                description="The new endpoint's id: 1-40 characters of a-z, 0-9, _ and -. Ids "
                "are never reused.",
            ),
        ],
        kind: Annotated[
            Literal["openai_compatible", "anthropic"],
            Field(description="The wire protocol the server speaks."),
        ],
        base_url: Annotated[
            str,
            Field(
                max_length=512,
                description="http(s)://host[:port] with an empty path or exactly /v1; the host "
                "must be local and in miForge's WSP_LOCAL_HOST_ALLOWLIST.",
            ),
        ],
        model: Annotated[
            str,
            Field(min_length=1, max_length=256, description="The model name the server serves."),
        ],
        serving: Annotated[
            Literal["generic", "miserver"],
            Field(description="miserver for a miServer host (required there), else generic."),
        ] = "generic",
        action_protocol: Annotated[
            Literal["tool_calls", "structured"] | None,
            Field(
                description="How miwsp_engine asks for one action per turn: tool_calls (the "
                "default) or structured (a response_format JSON schema; any openai_compatible "
                "endpoint; a generic one needs a passing forge_wsp_test_endpoint_protocol before "
                "any other run)."
            ),
        ] = None,
        context_window_tokens: Annotated[
            int | None,
            Field(
                ge=1,
                le=10_000_000,
                description="The editor's context window; omit to use the window the server "
                "reports at each run's push (miServer's /api/health/inference, else the "
                "OpenAI-compatible /v1/models max_model_len of vLLM and SGLang, else llama.cpp's "
                "per-slot /props n_ctx), else 8192, which the run records as assumed.",
            ),
        ] = None,
        thinking: Annotated[
            Literal["off", "on", "default"] | None,
            Field(
                description="Whether miwsp_engine asks the editor to think: off (the default; "
                "sends enable_thinking false on miServer), on (enable_thinking true and a "
                "reasoning allowance per turn; an openai_compatible miServer endpoint only) or "
                "default (sends nothing; the server decides). Local values only: the effort "
                "levels are an external endpoint's, set by the operator."
            ),
        ] = None,
        thinking_tokens: Annotated[
            int | None,
            Field(
                ge=1,
                le=10_000_000,
                description="The reasoning allowance per turn with thinking on, below the "
                "context window; omit for the engine's default (4096).",
            ),
        ] = None,
        output_cap: Annotated[
            Literal["on", "off"] | None,
            Field(
                description="Whether each editor request names the per-turn output cap: on "
                "(the default) or off (no cap; the gateway sizes one to the context window)."
            ),
        ] = None,
        paging: Annotated[
            Literal["on", "off"] | None,
            Field(
                description="Whether miwsp_engine pages bulky tool results out of the editor's "
                "history and keeps its experiment ledger: on (the default) or off."
            ),
        ] = None,
        history_mode: Annotated[
            Literal["paging", "append_only"] | None,
            Field(
                description="How miwsp_engine keeps the session's conversation: paging (the "
                "default for a local endpoint; older tool results become page stubs, recalled on "
                "request) or append_only (nothing already sent changes; a long result is cut once "
                "and recalled by offset)."
            ),
        ] = None,
        output_ceiling_tokens: Annotated[
            int | None,
            Field(
                ge=256,
                le=10_000_000,
                description="Most output tokens one editor request may ask for; empty means "
                "32,000. At most the context window when known (stated here, or read from the "
                "server at registration).",
            ),
        ] = None,
        output_cap_field: Annotated[
            Literal["max_tokens", "max_completion_tokens"] | None,
            Field(
                description="The request field that caps output; omit for the kind's default "
                "(anthropic: max_tokens, else max_completion_tokens)."
            ),
        ] = None,
    ) -> Any:
        """Propose a local, keyless editor endpoint (waits for the operator)."""
        body: dict[str, Any] = {
            "id": endpoint_id,
            "kind": kind,
            "base_url": base_url,
            "model": model,
            "serving": serving,
        }
        optional = {
            "action_protocol": action_protocol,
            "context_window_tokens": context_window_tokens,
            "thinking": thinking,
            "thinking_tokens": thinking_tokens,
            "output_cap": output_cap,
            "paging": paging,
            "history_mode": history_mode,
            "output_ceiling_tokens": output_ceiling_tokens,
            "output_cap_field": output_cap_field,
        }
        body.update({k: v for k, v in optional.items() if v is not None})
        return await gated_call(
            ctx.gate, READ, lambda: client.post("/wsp/endpoints", json_body=body)
        )

    @mcp.tool(
        description=(
            "Read one WSP run (an id starting wsp_; forge_get_run reads training runs only): "
            "its row as the WSP run list shows it (status, stop reason, outcome, failure, the "
            "window and output ceiling the push used and their source, editor_wait_since (when "
            "it began waiting for its editor model; a queued run with it set is waiting now), "
            "refused, repeated and kernel-restart counts, handoffs, thinking, paging counters, "
            "usage, metered cost and "
            "cache tokens, time_split (seconds in editor requests, programs and measurements, "
            "and whether the submitted weights were measured, or the time left and needed when "
            "not), and live progress while it runs) and its miforge.wsp-run/v1 document "
            "(the frozen request, sensitivity, usage, hashes, replay, candidate, verdict and "
            "lineage; the request's objective and scope; the verdict lists its controls with their "
            "selection, each set's resample_unit, not_blind, mixed_guards, and out_of_scope_moves "
            "and the acquisition label when present; from 016 A2 also retention (the worst "
            "component's recall loss against tau_ret), the 16-cell sensitivity_grid, twin "
            "(eta_twin per primary set, reported and not gating unless the operator turns it on), "
            "guards with their origin, and the edit size in control_figures: relative_l2 against "
            "the parent, tensors and their class; the row's a2 block names the kept candidate "
            "beside the editor's pick). Read-only. No key and no prices. Then read the "
            "editor's transcript with forge_wsp_get_transcript and the gateway's rows with "
            "forge_wsp_get_run_ledger. " + ACQUISITION_BOUNDARY
        )
    )
    async def forge_wsp_get_run(run_id: WspRunId) -> Any:
        """Read one WSP run's row and document, without prices or key."""

        async def call() -> Any:
            return withheld_removed(await client.get(f"/wsp/runs/{run_id}/record"))

        return await gated_call(ctx.gate, READ, call)

    @mcp.tool(
        description=(
            "Read a page of a WSP run's transcript: the editor's turns, tool calls and tool "
            "results as the worker recorded them, served as data (never interpreted), oldest "
            "first. A page holds at most limit entries and at most max_bytes of entry JSON, but "
            "always at least one entry, so one larger entry is served alone. The answer gives "
            "offset, total (every entry), next_offset (null after the last page; pass it as "
            "offset for the next page), transcript_sha256 and partial (true when a line was cut, "
            "served as {raw}). A running run serves what it has written so far, header first: "
            "in_progress is true, transcript_sha256 null, and live_unavailable says why when "
            "the worker could not be read; read again to follow it. A live read covers at most the "
            "transcript's first 8 MiB (truncated is true when there is more); the rest comes once "
            "the run ends. A queued run has no "
            "entries. Read-only. No key and no prices."
        )
    )
    async def forge_wsp_get_transcript(
        run_id: WspRunId,
        offset: Annotated[int, Field(ge=0, description="Entries to skip (next_offset).")] = 0,
        limit: Annotated[
            int,
            Field(ge=1, le=TRANSCRIPT_PAGE_MAX, description="Most entries in the page."),
        ] = TRANSCRIPT_PAGE_DEFAULT,
        max_bytes: Annotated[
            int,
            Field(
                ge=1024,
                le=TRANSCRIPT_BYTES_MAX,
                description="Most bytes of entry JSON in the page (one larger entry is served "
                "alone).",
            ),
        ] = TRANSCRIPT_BYTES_DEFAULT,
    ) -> Any:
        """Read one bounded page of a WSP run's transcript."""

        async def call() -> Any:
            return withheld_removed(
                await client.get(
                    f"/wsp/runs/{run_id}/transcript",
                    offset=offset,
                    limit=limit,
                    max_bytes=max_bytes,
                )
            )

        return await gated_call(ctx.gate, READ, call)

    @mcp.tool(
        description=(
            "Read a WSP run's gateway ledger: each reservation (the endpoint, whether external, "
            "the worst-case tokens and USD held before an editor call, when it opened and when "
            "it settled, at what cost) and each usage row (the call's sequence number, endpoint, "
            "time, tokens in and out, cost, cache tokens, outcome, HTTP status and latency), "
            "oldest first, with totals over every row of the run and the endpoint ids that "
            "appear. Use it to check a run's spend and that its rows name only its own "
            "endpoint. Each list pages on its own cursor: pass the last id as "
            "after_reservation_id, the last seq as after_seq, while more_reservations or "
            "more_usage is true. Read-only. Counts and codes only: never a prompt, an answer, a "
            "key or a price."
        )
    )
    async def forge_wsp_get_run_ledger(
        run_id: WspRunId,
        after_seq: Annotated[
            int | None, Field(ge=-1, description="Only usage rows after this seq.")
        ] = None,
        after_reservation_id: Annotated[
            int | None, Field(ge=0, description="Only reservations after this id.")
        ] = None,
        limit: Annotated[
            int | None, Field(ge=1, le=200, description="Most rows of each list (200).")
        ] = None,
    ) -> Any:
        """Read a WSP run's reservations and usage rows."""

        async def call() -> Any:
            return withheld_removed(
                await client.get(
                    f"/wsp/runs/{run_id}/ledger",
                    after_seq=after_seq,
                    after_reservation_id=after_reservation_id,
                    limit=limit,
                )
            )

        return await gated_call(ctx.gate, READ, call)

    @mcp.tool(
        description=(
            "Replay a completed WSP session or program run from its stored transcript: a new "
            "run (style replay) that re-executes the recorded tool calls on the same bundle in a "
            "worker, with no editor LLM, no gateway, no token and no GPU, so it costs no tokens "
            "and no USD, and files no approval: it is queued and starts when a pool worker is "
            "free. It holds that worker (CPU) for its length, pushes the bundle into it, and "
            "counts toward your queued-run limit (wsp_queue_limit_reached). It is "
            "never a candidate and spends no held-out use; when it ends its document's replay "
            "says whether it reproduced the original's weights (content_sha256). Returns "
            "{run_id, request_sha256, status: queued}; read it with forge_wsp_get_run. Refused "
            "validation_failed unless the run is a completed session or program run with a "
            "transcript, and replay_unavailable_provider_retired for a retired provider's run."
        )
    )
    async def forge_wsp_replay_run(run_id: WspRunId) -> Any:
        """Replay a completed WSP run from its transcript (ungated: no LLM, no gateway)."""
        return await gated_call(ctx.gate, JOB, lambda: client.post(f"/wsp/runs/{run_id}/replay"))

    # ---- 016 FTASKS 30.8 (operator 2026-12-20): re-issue a stored verdict ---------------------

    @mcp.tool(
        description=(
            "Preview a WSP run's verdict re-issued under today's rules, storing nothing "
            "(recorded: false): value, previous_value, moved, reasons, mixed_guards and the "
            "rules it was concluded under. " + REVERDICT_TEXT
        )
    )
    async def forge_wsp_preview_reverdict(run_id: WspRunId) -> Any:
        """Preview a run's re-verdict (a read)."""
        return await gated_call(ctx.gate, READ, lambda: client.get(f"/wsp/runs/{run_id}/reverdict"))

    @mcp.tool(
        description=(
            "Record a WSP run's verdict re-issued under today's rules, as a NEW record that "
            "names the verdict it re-read (verdict_id) and the record it supersedes; the stored "
            "verdict is never changed. When the value would not move it is recorded at once; "
            "when it would move (moved: true in forge_wsp_preview_reverdict) the call waits "
            "for the operator as wsp_reverdict and miForge records it on approval. "
            + REVERDICT_TEXT
            + WAITS
        )
    )
    async def forge_wsp_record_reverdict(run_id: WspRunId) -> Any:
        """Record a run's re-verdict (append-only; gated when the value moves)."""
        return await gated_call(
            ctx.gate, READ, lambda: client.post(f"/wsp/runs/{run_id}/reverdicts")
        )

    @mcp.tool(
        description=(
            "List a WSP run's recorded re-verdicts, newest first: `items` and `count`; each item "
            "is the document forge_wsp_record_reverdict returned."
        )
    )
    async def forge_wsp_list_reverdicts(run_id: WspRunId) -> Any:
        """A run's recorded re-verdicts (a read)."""
        return await gated_call(
            ctx.gate, READ, lambda: client.get(f"/wsp/runs/{run_id}/reverdicts")
        )

    # ---- ENH-014 PW4 (FTDD 022 §4): the four tools the WSP run page's actions share ----------

    @mcp.tool(
        description=(
            "Cancel a queued or running WSP run: it becomes cancelled at once; a running run's "
            "worker result is discarded unread. Ungated (stopping is the safe direction). The id "
            "is in forge_wsp_start_run's answer, or for a running run in forge_wsp_get_pool's "
            "workers[].run_id. Refused wsp_run_not_cancellable (409) for a finished run."
        )
    )
    async def forge_wsp_cancel_run(run_id: WspRunId) -> Any:
        """Cancel a queued or running WSP run."""
        return await gated_call(ctx.gate, READ, lambda: client.post(f"/wsp/runs/{run_id}/cancel"))

    @mcp.tool(
        description=(
            "Rerun a stored WSP program (a program run's program_sha256, in forge_wsp_get_run) "
            "on a support set: practice or practice_train. A new run (style program_rerun) "
            "rebuilds the program's edit from the base in a worker: no editor LLM, no gateway, no "
            "token, no GPU, no approval. It counts toward your queued-run limit. Returns {run_id, "
            "request_sha256, status: queued}; read it with forge_wsp_get_run."
        )
    )
    async def forge_wsp_rerun_program(
        program_sha256: Sha256,
        support_kind: Annotated[
            Literal["practice", "practice_train"],
            Field(description="The support set the program is rebuilt on."),
        ],
    ) -> Any:
        """Rerun a stored WSP program on a support set (ungated: no LLM, no gateway)."""
        return await gated_call(
            ctx.gate,
            JOB,
            lambda: client.post(
                f"/wsp/programs/{program_sha256}/rerun",
                json_body={"support_set": {"kind": support_kind}},
            ),
        )

    @mcp.tool(
        description=(
            "Inspect an imported WSP bundle's weights, with no LLM: per-tensor statistics and, "
            "for the tensor names in cosine_with, their pairwise cosines. Writes nothing. The "
            "answer is the report as served plus content_sha256, the X-Content-SHA256 it was "
            "served with, which this tool checks against the bytes it received."
        )
    )
    async def forge_wsp_inspect_weights(
        bundle_sha256: Sha256,
        cosine_with: Annotated[
            list[str] | None,
            Field(max_length=64, description="Tensor names to compare by cosine; omit for none."),
        ] = None,
    ) -> Any:
        """Inspect a bundle's tensors (no LLM), carrying the served digest."""

        async def call() -> Any:
            body: dict[str, Any] = {"bundle_sha256": bundle_sha256}
            if cosine_with is not None:
                body["cosine_with"] = cosine_with
            raw = await client.post_raw("/wsp/weight-ops/inspect", json_body=body)
            served = raw.headers.get("x-content-sha256")
            if served != hashlib.sha256(raw.content).hexdigest():
                raise ForgeError(
                    0,
                    "content_digest_mismatch",
                    "The inspect report's bytes do not hash to the X-Content-SHA256 it was served "
                    "with, so it is not relayed. Call again; if it repeats, report it.",
                )
            report = json.loads(raw.content)
            return {**report, "content_sha256": served}

        return await gated_call(ctx.gate, READ, call)

    @mcp.tool(
        description=(
            "Check a WSP candidate's patch against its bundle, with no LLM; writes nothing. "
            "action verify: applies the candidate's own patch to the bundle's tensors and "
            "reports verified, the patch and content digests and each tensor's edited digest (a "
            "candidate whose parent is another candidate is refused wsp_patch_chained: use "
            "stack). action stack: composes the candidate's lineage, bundle first, into one "
            "patch and reports no_change or its digests. The patch bytes are read by miForge's "
            "MCP server and never returned (at most 32 MiB of patch files per call, else "
            "wsp_patch_too_large_for_tool: use the run page). Refused wsp_result_invalid when "
            "a stored file no longer matches its digest."
        )
    )
    async def forge_wsp_patch(
        action: Annotated[
            Literal["verify", "stack"],
            Field(description="verify one patch, or stack the lineage."),
        ],
        candidate_id: Annotated[
            str,
            Field(pattern=CANDIDATE_ID_PATTERN, description="A WSP candidate id (wspc_...)."),
        ],
    ) -> Any:
        """Verify a candidate's patch, or stack its lineage, without returning patch bytes."""

        async def call() -> Any:
            lineage = await client.get(f"/wsp/candidates/{candidate_id}/lineage")
            steps = lineage.get("steps") if isinstance(lineage, dict) else None
            bundle_sha256 = lineage.get("bundle_sha256") if isinstance(lineage, dict) else None
            if not isinstance(steps, list) or not steps or not isinstance(bundle_sha256, str):
                raise ForgeError(
                    0,
                    "wsp_lineage_unreadable",
                    f"Candidate {candidate_id}'s lineage names no bundle or no patch, so there "
                    "is nothing to check. Read it with forge_wsp_get_run on its run.",
                )
            if action == "verify":
                chosen = steps[-1:]
                if (chosen[0].get("parent") or {}).get("kind") == "candidate":
                    raise ForgeError(
                        0,
                        "wsp_patch_chained",
                        "This candidate's patch applies to its parent candidate, not to the "
                        "bundle, so verify cannot check it alone. Call action stack.",
                    )
            else:
                chosen = steps
                if len(chosen) > PATCH_MAX_STACK:
                    raise ForgeError(
                        0,
                        "wsp_stack_too_long",
                        f"The lineage has {len(chosen)} patches; a stack takes at most "
                        f"{PATCH_MAX_STACK}.",
                    )
                if len(chosen) < 2:
                    raise ForgeError(
                        0,
                        "wsp_stack_single",
                        "The lineage has one patch: there is nothing to stack. Call action verify.",
                    )
            budget = PATCH_TOOL_BYTES_MAX
            patches = []
            for step in chosen:
                cid = step["candidate_id"]
                text = await client.get_bytes(
                    f"/wsp/candidates/{cid}/patch/patch.json",
                    max_bytes=min(PATCH_JSON_BYTES_MAX, budget),
                )
                budget -= len(text)
                arrays = await client.get_bytes(
                    f"/wsp/candidates/{cid}/patch/edit.npz", max_bytes=budget
                )
                budget -= len(arrays)
                manifest = json.loads(text)
                if manifest.get("arrays_sha256") != hashlib.sha256(arrays).hexdigest():
                    raise ForgeError(
                        0,
                        "content_digest_mismatch",
                        f"Candidate {cid}'s edit.npz does not hash to its patch.json's "
                        "arrays_sha256 as received, so it is not sent. Call again; if it "
                        "repeats, report it.",
                    )
                patches.append(
                    {
                        "patch_json": text.decode("utf-8"),
                        "edit_npz_base64": base64.b64encode(arrays).decode("ascii"),
                    }
                )
            sent = [step["patch_sha256"] for step in chosen]
            if action == "verify":
                answer = await client.post(
                    "/wsp/patches/verify",
                    json_body={"bundle_sha256": bundle_sha256, "patch": patches[0]},
                )
            else:
                answer = await client.post(
                    "/wsp/patches/stack",
                    json_body={"bundle_sha256": bundle_sha256, "patches": patches},
                )
            if isinstance(answer, dict):
                answer = {k: v for k, v in answer.items() if k not in PATCH_BYTES_KEYS}
            return {
                **(answer if isinstance(answer, dict) else {"result": answer}),
                "candidate_id": candidate_id,
                "action": action,
                "patches": sent,
            }

        return await gated_call(ctx.gate, READ, call)

    register_bundles_and_reads(mcp, client, ctx)


#: miWorkbench's bundle ids and miForge's content digests, as ``wsp.bundles`` checks them.
BUNDLE_ID_PATTERN = r"^wsb_[0-9a-z]{6,40}$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"
CandidateId = Annotated[
    str, Field(pattern=CANDIDATE_ID_PATTERN, description="A WSP candidate id (wspc_...).")
]
PageLimit = Annotated[int, Field(ge=1, le=200, description="Most rows, newest first.")]


def register_bundles_and_reads(mcp: MCPServer, client: ForgeClient, ctx: ToolContext) -> None:
    """2026-12-21 (the bundle-import gap and the route audit that followed it): the bundle import,
    and every operator WSP read the web UI had and no tool reached. Each calls ONE route."""

    @mcp.tool(
        description=(
            "Import a miWorkbench WSP bundle into miForge by its id (wsb_...), so "
            "forge_wsp_start_run can name it. miForge pulls the manifest and files from its own "
            "configured miWorkbench and checks every hash and the parity before keeping it; the "
            "pull runs in the background, so the answer is the bundle row with import_status "
            "importing (or imported when it already was: a no-op) and queued. Poll "
            "forge_wsp_get_bundle with its bundle_sha256 until import_status is imported or "
            "failed (import_failure says why). bundle_sha256 is optional: left out, miForge reads "
            "it from miWorkbench (refused wsp_bundle_not_found when miWorkbench has no such "
            "bundle, wsp_bundle_fetch_failed when it is not ready or does not answer); given, it "
            "must match. A failed import is retried by calling again. No approval: an import "
            "starts no session and no GPU work."
        )
    )
    async def forge_wsp_import_bundle(
        bundle_id: Annotated[
            str, Field(pattern=BUNDLE_ID_PATTERN, description="miWorkbench's bundle id (wsb_...).")
        ],
        bundle_sha256: Annotated[
            str | None,
            Field(
                pattern=SHA256_PATTERN,
                description="The bundle's digest, when known; left out, read from miWorkbench.",
            ),
        ] = None,
    ) -> Any:
        """Import a miWorkbench bundle (pull)."""
        body: dict[str, Any] = {"owner": "miworkbench", "bundle_id": bundle_id}
        if bundle_sha256 is not None:
            body["bundle_sha256"] = bundle_sha256
        return await gated_call(
            ctx.gate, JOB, lambda: client.post("/wsp/bundles/import", json_body=body)
        )

    @mcp.tool(
        description=(
            "List the WSP bundles miForge holds, newest first: owner, bundle_id, bundle_sha256, "
            "kind, model, layer, sensitivity, import_status and import_failure. Only an "
            "imported bundle can be named by forge_wsp_start_run. Read-only."
        )
    )
    async def forge_wsp_list_bundles(limit: PageLimit = 50) -> Any:
        """List imported WSP bundles."""
        return await gated_call(ctx.gate, READ, lambda: client.get("/wsp/bundles", limit=limit))

    @mcp.tool(
        description=(
            "Read one WSP bundle by its bundle_sha256: its row and import status, and its "
            "manifest once imported (null before). Poll it after forge_wsp_import_bundle. "
            "Read-only."
        )
    )
    async def forge_wsp_get_bundle(bundle_sha256: Sha256) -> Any:
        """Read one WSP bundle."""
        return await gated_call(ctx.gate, READ, lambda: client.get(f"/wsp/bundles/{bundle_sha256}"))

    @mcp.tool(
        description=(
            "List the WSP providers this miForge offers and whether each is available. Read-only."
        )
    )
    async def forge_wsp_list_providers() -> Any:
        """List WSP providers."""
        return await gated_call(ctx.gate, READ, lambda: client.get("/wsp/providers"))

    @mcp.tool(
        description=(
            "List WSP runs, newest first (ids start wsp_; forge_list_runs lists training runs), "
            "optionally by status or caller_ref. Read one with forge_wsp_get_run. Read-only. "
            "No key and no prices."
        )
    )
    async def forge_wsp_list_runs(
        status: Annotated[str | None, Field(max_length=32, description="Only this status.")] = None,
        caller_ref: Annotated[
            str | None, Field(min_length=1, max_length=128, description="Only this caller_ref.")
        ] = None,
        limit: PageLimit = 50,
    ) -> Any:
        """List WSP runs."""

        async def call() -> Any:
            return withheld_removed(
                await client.get("/wsp/runs", status=status, caller_ref=caller_ref, limit=limit)
            )

        return await gated_call(ctx.gate, READ, call)

    @mcp.tool(
        description=(
            "Read a WSP run's live progress: its phase, each budget's spend against its cap and "
            "a queued run's place in the queue; final figures once it ends (live false). "
            "Read-only. No key and no prices."
        )
    )
    async def forge_wsp_get_run_progress(run_id: WspRunId) -> Any:
        """Read a WSP run's live progress."""

        async def call() -> Any:
            return withheld_removed(await client.get(f"/wsp/runs/{run_id}/progress"))

        return await gated_call(ctx.gate, READ, call)

    @mcp.tool(
        description=(
            "List a WSP run's editor calls: sequence number, time, tokens, cost, latency, "
            "outcome, upstream status, finish reason and refusal code; never the prompt or the "
            "answer. after_seq reads only the calls after that one, to follow a live run. "
            "Read-only. No key and no prices."
        )
    )
    async def forge_wsp_list_run_calls(
        run_id: WspRunId,
        after_seq: Annotated[
            int | None, Field(ge=-1, description="Only calls after this sequence number.")
        ] = None,
    ) -> Any:
        """List a WSP run's editor calls."""

        async def call() -> Any:
            return withheld_removed(
                await client.get(f"/wsp/runs/{run_id}/calls", after_seq=after_seq)
            )

        return await gated_call(ctx.gate, READ, call)

    @mcp.tool(
        description=(
            "List WSP candidates (the weights a run produced), newest first, with each one's run, "
            "bundle and verdict summary. Read-only."
        )
    )
    async def forge_wsp_list_candidates(limit: PageLimit = 50) -> Any:
        """List WSP candidates."""
        return await gated_call(ctx.gate, READ, lambda: client.get("/wsp/candidates", limit=limit))

    @mcp.tool(description="Read one WSP candidate and its verdict summary. Read-only.")
    async def forge_wsp_get_candidate(candidate_id: CandidateId) -> Any:
        """Read one WSP candidate."""
        return await gated_call(
            ctx.gate, READ, lambda: client.get(f"/wsp/candidates/{candidate_id}")
        )

    @mcp.tool(
        description=(
            "Read a WSP candidate's run as its miforge.wsp-run/v1 document; with verdict_id, "
            "the snapshot frozen with that verdict. Read-only. No key and no prices."
        )
    )
    async def forge_wsp_get_candidate_run_document(
        candidate_id: CandidateId,
        verdict_id: Annotated[
            str | None, Field(min_length=1, max_length=64, description="A verdict's id.")
        ] = None,
    ) -> Any:
        """Read a candidate's run document."""

        async def call() -> Any:
            return withheld_removed(
                await client.get(
                    f"/wsp/candidates/{candidate_id}/run-document", verdict_id=verdict_id
                )
            )

        return await gated_call(ctx.gate, READ, call)

    @mcp.tool(
        description=(
            "Read a WSP candidate's stored verdict (refused wsp_verdict_not_found before one "
            "is answered). Read-only."
        )
    )
    async def forge_wsp_get_candidate_verdict(candidate_id: CandidateId) -> Any:
        """Read a candidate's stored verdict."""
        return await gated_call(
            ctx.gate, READ, lambda: client.get(f"/wsp/candidates/{candidate_id}/verdict")
        )

    # ---- 2026-12-26: control re-scoring (producer side) ---------------------------------------

    @mcp.tool(
        description=(
            "Re-score a WSP candidate and its controls (the parent, the permuted and "
            "selection-matched control heads, the baselines) with new evaluation settings, "
            "without re-running the editor: the heads are rebuilt from the stored patch exactly "
            "as the first evaluation built them and sent to miWorkbench's scorer again. Settings "
            "(at least one; a key left out keeps the run's value): primary_sets (held-out set "
            "names of the bundle), min_gain_pp (0 to 50), guards ([{metric, set, tolerance}]), "
            "B (bootstrap resamples, 100 to 100000). The settings are checked now and the work "
            "is QUEUED on miForge's worker: the answer comes at once, a re-score job {job_id, "
            "state: queued, phase, progress, queued, deduplicated, next_steps}; follow it with "
            "forge_wsp_get_rescore(job_id) until state is done (verdict_id names the NEW "
            "verdict, whose rescore names the settings and the run's request_sha256) or failed "
            "(error_code, error_message). The run's verdict is never replaced. The same settings "
            "while that job is queued or running answer the same job (deduplicated: true); "
            "settings already scored answer the stored verdict document with no job and no "
            "call. Each scorer call "
            "is a held-out use (not_blind reports reuse) and counts toward the held-out call "
            "cap. A J-Lens candidate is refused validation_failed. Each set's groups (when the "
            "scorer declares a prompt group) break the result down by group."
        )
    )
    async def forge_wsp_rescore_candidate(
        candidate_id: CandidateId,
        primary_sets: Annotated[
            list[str] | None,
            Field(min_length=1, max_length=64, description="Held-out set names to judge on."),
        ] = None,
        min_gain_pp: Annotated[
            float | None, Field(ge=0, le=50, description="The AUROC gain floor, in points.")
        ] = None,
        guards: Annotated[
            list[dict[str, Any]] | None,
            Field(max_length=64, description="[{metric, set, tolerance}]; replaces the run's."),
        ] = None,
        B: Annotated[  # noqa: N803 - the run contract's own name for the resample count
            int | None, Field(ge=100, le=100_000, description="Bootstrap resamples.")
        ] = None,
    ) -> Any:
        """Re-score a candidate and its controls with new evaluation settings."""
        body: dict[str, Any] = {
            k: v
            for k, v in {
                "primary_sets": primary_sets,
                "min_gain_pp": min_gain_pp,
                "guards": guards,
                "B": B,
            }.items()
            if v is not None
        }
        return await gated_call(
            ctx.gate,
            JOB,
            lambda: client.post(f"/wsp/candidates/{candidate_id}/rescore", json_body=body),
        )

    @mcp.tool(
        description=(
            "List a WSP candidate's re-scores, newest first: `items` (each a stored re-score "
            "verdict document), `count`, and `jobs` (each re-score job: state queued, running, "
            "done or failed, phase, progress (done and total) scorer calls, verdict_id or "
            "error_code). Read-only."
        )
    )
    async def forge_wsp_list_rescores(candidate_id: CandidateId) -> Any:
        """A candidate's re-scores (a read)."""
        return await gated_call(
            ctx.gate, READ, lambda: client.get(f"/wsp/candidates/{candidate_id}/rescores")
        )

    @mcp.tool(
        description=(
            "Read one re-score job forge_wsp_rescore_candidate queued: state (queued, running, "
            "done, failed), phase (what the worker is doing, in words), progress (done and total) "
            "(scorer calls), started_at, finished_at, verdict_id and verdict_value once done, "
            "error_code and error_message once failed (wsp_rescore_interrupted: the worker was "
            "restarted mid-job; re-score again), and next_steps. Poll it until done or failed. "
            "Read-only."
        )
    )
    async def forge_wsp_get_rescore(
        job_id: Annotated[
            str,
            Field(
                min_length=1,
                max_length=40,
                pattern=r"^wsprj_[0-9a-f]{16}$",
                description="The job_id forge_wsp_rescore_candidate answered.",
            ),
        ],
    ) -> Any:
        """One re-score job and its progress (a read)."""
        return await gated_call(ctx.gate, READ, lambda: client.get(f"/wsp/rescore-jobs/{job_id}"))

    @mcp.tool(
        description=(
            "Cancel a queued or running re-score job (forge_wsp_rescore_candidate's job_id). It "
            "reads failed with error_code wsp_rescore_cancelled at once; a running worker stops "
            "at its next control or scorer call and stores no verdict. Ungated (stopping is the "
            "safe direction). Refused wsp_rescore_not_cancellable (409) for a job that already "
            "ended."
        )
    )
    async def forge_wsp_cancel_rescore(
        job_id: Annotated[
            str,
            Field(
                min_length=1,
                max_length=40,
                pattern=r"^wsprj_[0-9a-f]{16}$",
                description="The job_id forge_wsp_rescore_candidate answered.",
            ),
        ],
    ) -> Any:
        """Cancel a queued or running re-score job."""
        return await gated_call(
            ctx.gate, READ, lambda: client.post(f"/wsp/rescore-jobs/{job_id}/cancel")
        )

    @mcp.tool(
        description=(
            "Read a stored WSP program by its sha256 (a run document names it), served as data, "
            "never run. Read-only."
        )
    )
    async def forge_wsp_get_program(program_sha256: Sha256) -> Any:
        """Read a stored WSP program."""
        return await gated_call(
            ctx.gate, READ, lambda: client.get(f"/wsp/programs/{program_sha256}")
        )
