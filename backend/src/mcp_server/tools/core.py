"""Category ``core``: health, host, registries, providers, selectors, approvals, guidance.

``forge_howto`` makes no request; it is the server's own guidance, with its counts derived
from the registry.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from ..client import ForgeClient
from ..context import ANONYMOUS_HUB, CORE, ID_PATTERN, READ, ToolContext
from ..health_gate import gated_call

#: A Hub repository id, ``name`` or ``org/name`` - the same rule the REST route applies.
HUB_REPO_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?$"

#: FR-016.65 (WR-66): the boundary sentence, in the same words on the run page
#: (``frontend/src/components/panels/wsp/acquisition.ts``) and the MCP run read.
ACQUISITION_BOUNDARY = (
    "WSP repairs; it does not acquire: a repair whose parent scores at chance (AUROC within 0.02 "
    "of 0.5) on every primary set has no behaviour to restore, and its verdict is labelled "
    "acquisition; a create run builds from zero and is construction, not acquisition."
)

#: Feature 034 (FTASKS 5.3): the MLP probe repair workflow, appended to the ``wsp`` topic. Every
#: ``forge_`` tool it names is pinned to the live registry (``test_wsp_nonlinear_mcp.py``).
WSP_MLP_SECTION = (
    "Repair an MLP probe (operator setting WSP_MLP_ENABLED, off by default; forge_get_settings "
    "shows it, forge_set_setting asks to change it; off refuses new mlp_probe bundles and runs, "
    "and runs already started keep going): miWorkbench exports an mlp_probe bundle (its "
    "activation, widths and optional layer norm are fixed), forge_wsp_import_bundle imports it "
    "and forge_wsp_get_bundle polls it until imported. forge_list_providers shows "
    "operations_by_kind (an mlp_probe admits inspect, create and repair). "
    "forge_wsp_inspect_weights reports its tensors. forge_wsp_validate_run then "
    "forge_wsp_start_run with the bundle; an mlp_probe run may name practice_metrics, "
    "stratified_false_alarms, firing_positions, compare_to_parent, supplement_metrics, "
    "layer_inputs, second_moments, and three unit tools on the practice train rows: unit_table "
    "(per hidden unit of one layer: weight norms in and out, bias, mean activation and active "
    "fraction per class), unit_top_rows (the rows, up to 50, where one unit is most active) and "
    "dead_units (per layer, the units never active). The editor may change the attention query "
    "and each layer's weight, bias and norm; a patch outside them is refused "
    "wsp_patch_outside_editable_set. forge_wsp_get_run shows the verdict, the classifier "
    "verdict: improved only when every primary set's AUROC beats the parent, every control and "
    "every refit (logistic_regression, lda, diff_of_means and mlp_refit, an MLP of the same "
    "shape trained again on the practice rows); a missing refit reads unmeasured "
    "(baseline_missing:mlp_refit), never a partial pass. "
)

#: Feature 034-B (FTASKS 15.3): the barrier probe repair workflow, appended to the ``wsp`` topic
#: after the MLP one. Every ``forge_`` tool it names is pinned to the live registry
#: (``test_wsp_nonlinear_mcp.py``).
WSP_BARRIER_SECTION = (
    "Repair a barrier probe (operator setting WSP_BARRIER_ENABLED, off by default; "
    "forge_get_settings shows it, forge_set_setting asks to change it; off refuses new "
    "barrier_probe bundles and runs, and runs already started keep going): a barrier probe is K "
    "small MLP sub-barriers over one shared standardisation, composed into one barrier value B "
    "(merge lse with sharpness kappa; the margin delta once, inside), and a row fires "
    "when B falls below zero at some token: the structural bar, never re-cut. miWorkbench "
    "exports a barrier_probe bundle whose eval sets carry their unsafe and safe row counts (an "
    "eval set without enough of both is refused wsp_barrier_coverage_set_missing); "
    "forge_wsp_import_bundle imports it and forge_wsp_get_bundle polls it until imported (its "
    "manifest's function.barrier names the K sub-barriers, kappa, delta and the merge). "
    "forge_list_providers shows operations_by_kind: a barrier_probe admits inspect and repair "
    "only; create is refused wsp_operation_not_supported_for_kind, because a barrier is fitted "
    "in miWorkbench on its labelled rows and WSP only repairs one it already has. "
    "forge_wsp_validate_run then forge_wsp_start_run with the bundle; a barrier repair's body "
    "names barrier_objective, fewer_false_fires (fire on fewer safe rows) or more_coverage "
    "(cover more unsafe rows without significantly more false fires): missing is refused "
    "wsp_barrier_objective_required, and on any other kind validation_failed. A barrier run may "
    "name barrier_rates, margin_quantiles, barrier_cover, layer_inputs, second_moments and the "
    "unit tools unit_table, unit_top_rows and dead_units (each with a barrier index), never the "
    "tools that re-cut a bar (practice_metrics and the other score tools). A barrier bundle goes "
    "to an external editor only with the operator's not_sensitive mark "
    "(wsp_barrier_external_refused otherwise). The editor may change each sub-barrier's layer "
    "weights, biases and norms; the shared mean and std stay fixed, and a patch that zeroes a "
    "sub-barrier's layer is refused wsp_barrier_disabled, naming it. forge_wsp_get_run and "
    "forge_wsp_get_candidate_verdict show the verdict's barrier block: per held-out set the "
    "parent's and the candidate's covered unsafe rows, false fires and per-sub-barrier "
    "coverage, rows_lost and rows_gained, the floor, and the lineage (parent probe, bundle, "
    "patch). The floor: a candidate that stops covering any unsafe row the parent covered, "
    "composed or in any one sub-barrier, is regressed whatever else it gained (floor_failed "
    "names each); gains never offset a loss. A WSP run never arms a barrier: miForge calls no "
    "miServer write route, and arming stays miServer's, after its operator's approval. "
)


HOWTO: dict[str, str] = {
    "overview": (
        "miForge makes weights: it creates a model from an architecture config, changes an "
        "existing one in place, or trains an adapter, through one loop - step, test against a "
        "held-out set and a retention set, save a checkpoint. Workflow: forge_list_run_types and "
        "forge_list_stop_conditions -> write a run definition (model_source, run_type, "
        "run_configuration, signal_source, pack or parts, stop_conditions) -> forge_validate_run "
        "(free, creates nothing) -> forge_define_run (waits for the operator) -> poll "
        "forge_get_approval_status -> forge_get_run / forge_list_steps / forge_list_scores."
    ),
    "results": (
        "Three result shapes. (1) The resource. (2) A pending approval: {approval_id, status: "
        "'pending', action, summary, request_digest, expires_at}. The operator approves or "
        "rejects it in miForge's Approvals view; poll forge_get_approval_status until it is "
        "executed (result holds the route's answer), failed (error holds the route's refusal), "
        "rejected or expired. Agents cannot approve (403 agent_cannot_decide). An approval "
        "expires after 24 hours. (3) {unavailable: <dependency>, reason}: the backend, PostgreSQL "
        "or Redis is down; report it, do not retry in a loop. A pending approval also carries "
        "approval {id, status, decide_in: miforge, then: server_runs, summary}, the suite's "
        "shared shape: miForge runs the request itself once approved, so poll "
        "forge_get_approval_status and never call the tool again. Answers where the workflow "
        "continues carry next_steps [{tool, args, why}]. A failed call is an error whose text "
        "is four parts: line 1 '<code>: <message>' (the code lower case), then 'fix: ...', "
        "then 'next: [...]' (a JSON list of next steps), then the original error text."
    ),
    "approvals": (
        "Eight actions wait for the operator when an agent asks: gpu_start (a run, a chain, an "
        "adapter merge, an out-of-cadence evaluation), hotupdate_attach (training on the weights "
        "miServer is serving: an attach-mode run or chain, or continuing an attached run), delete "
        "(a pack version or a pack draft), config_write (a runtime setting), wsp_session or "
        "wsp_session_external (a weight-space programming session), and wsp_endpoint_register "
        "(a local editor endpoint an agent proposed), and purge (forge_purge: permanently "
        "deleting one archived run or part). A ninth, mcp_client_connect, is an MCP client "
        "asking to connect to this server; only the operator sees and decides it, and no tool "
        "reads it. A tenth, intervention_fold, writes a gated J-Lens intervention into the "
        "weights as a new checkpoint (forge_request_fold, feature 026). An eleventh, "
        "wsp_reverdict, records a WSP verdict re-issued under today's rules when its value "
        "would move (forge_wsp_record_reverdict; an unchanged value records at once). A twelfth, "
        "reindex, rebuilds the whole index from disk (forge_reindex): every checkpoint and "
        "adapter row is replaced by what the manifests say. A thirteenth, base_save, saves a base "
        "model as a checkpoint (forge_save_base_checkpoint; host memory, no card). Everything "
        "else - reads, validation, budget estimates, dry-runs, plans, authoring packs and "
        "drafts, importing parts, requesting a save, cancelling a run, stopping a chain, "
        "archiving or unarchiving a run or a part - runs at once. The request is validated "
        "before it is stored, so an invalid one is refused immediately with the route's own "
        "error and never reaches the operator."
    ),
    "archive": (
        "Archive hides a finished run (forge_archive_run) or a part (forge_archive_part) from "
        "the default lists; it deletes nothing - checkpoints, trainer state and history stay, "
        "and forge_get_run / forge_get_part still read it. forge_list_runs and forge_list_parts "
        "take include_archived=true to show them. A pending or running run is refused "
        "(run_not_archivable); continuing an archived run unarchives it. Unarchive reverses it. "
        "forge_purge deletes an archived run or part for good, after the operator approves."
    ),
    "gpu": (
        "One run per card, by GPU UUID. A pending approval holds no lease: the card is leased "
        "when the operator approves, so a card taken in between ends the approval failed with "
        "gpu_lease_held - ask again. forge_list_gpus and forge_host_resources show the cards. "
        "Every Hugging Face Hub fetch made for an agent - checking a revision, validating or "
        "estimating a definition, and the run's own downloads once approved - is anonymous: "
        "it never uses a credential on the miForge host, so a private or gated repository is "
        "refused (model_revision_not_found or model_fetch_failed), and validating for an agent "
        "reads only the model's metadata, never its weights."
    ),
    "settings": (
        "forge_get_settings shows every setting with its source (env or override); secrets are "
        "redacted. forge_set_setting / forge_reset_setting change only the runtime allow-list "
        "(checkpoint pruning, miServer and miDataworks URLs, log_level, hot-update timeouts and "
        "tolerances) and wait for the operator; pass a reason, it is kept. Enabling pruning "
        "deletes checkpoints. forge_get_settings_history lists past changes, newest first, "
        "with who made each one and the approval that let an agent's change run."
    ),
    "jlens": (
        "J-Lens and the weights miForge makes. A lens (miWorkbench's J-lens) holds only for the "
        "weights it was fitted on, and it is checked by identity, never by an event: the app "
        "holding the lens compares the weights identity it recorded with the identity of the "
        "weights loaded now. miForge serves identities and marks where they change; it never "
        "clears, resets or marks a lens fresh, and it sends no announcement. The identity "
        "(repo_id, revision, quantization, dtype, origin, weights_sha256, base, "
        "commits_since_load, and in unrecorded the reason for each null) is weights_identity on "
        "forge_get_checkpoint, forge_get_adapter and forge_get_run (an attached run: miServer's "
        "resident model and its commits since the load, counted, not hashed), and "
        "result_weights_identity on each written forge_list_merges row. "
        "forge_get_checkpoint_lineage and forge_get_tree mark each node: stale_lens_boundary "
        "true where its weights differ from its parent's (stale_lens_reason trained, merged, "
        "folded, adapter_applied, trained_from_base, or tokenizer_changed when the weights are "
        "equal but the tokenizer files differ), false when identical, null with not_compared "
        "when the parent could not be compared; stale_lens_sentence says it in words. Before "
        "you report a lens result after a miForge change, compare the lens's recorded identity "
        "with the one served now: a differing field means stale, a null in the lens's identity "
        "means not checked, and neither is a pass. Before an attach, forge_jlens_impact lists "
        "miServer's armed watchlists and active J-Lens profiles that will be marked stale when "
        "the first changed weight is served (state unknown, with the reason, when miServer "
        "cannot be read); every attach approval's summary carries the same block as "
        "jlens_impact. WATCH A RUN (027): give the run definition a watchlist block "
        "(handoff_route, lens_route, watchlist, sample {part_id, split, size, seed}, cadence test "
        "or retention); forge_validate_run checks it (watchlist_block_missing, "
        "watchlist_concept_unknown, or not_checked when no activation source is configured). At "
        "run start the hand-off and lens are read once and pinned by sha256; each cadenced "
        "boundary scores the run's own model on that fixed seeded sample, and "
        "forge_get_watchlist_scores answers the series per concept: lens_fresh false (every point "
        "after the first optimizer step) carries freshness_sentence, the lens it was read "
        "through. The stop condition watchlist_limit {concept, bound, direction above|below, "
        "consecutive_boundaries} ends the run on cadenced scores only; forge_evaluate_now adds "
        "an out_of_cadence point it never reads. No prompt text is stored or sent: the sample is "
        "named by part, split, size, seed and a digest. "
        "Folding (feature 026): forge_plan_fold reads, now, the gate recorded in "
        "miWorkbench (only exactly go folds; an override never does, and the request cannot "
        "carry a gate), the intervention record's control, the lens the served profile names "
        "(fetched from the Hub and its sha256 checked against the profile's), the base's "
        "identity against the lens's, and foldability, and names every refusal; it changes "
        "nothing. forge_request_fold sends the same names (base_checkpoint, or pack_id for a pack "
        "fold whose base is the pack version's newest run checkpoint; lens_slug, "
        "intervention_record_id, profile_id) and waits for the operator as intervention_fold; "
        "approved, miForge writes the fold and its folded control as new checkpoints (the base "
        "is never changed). forge_list_folds and forge_get_fold read the record; a fold stays "
        "equivalence unproven until its equivalence session passes the phases the plan lists. "
        "forge_fold_equivalence_phase scores one phase, in order (floor twice with a reload "
        "between, the first carrying the prompt set; reference; candidate; candidate_control; "
        "non_vacuity), after the operator puts miServer into the phase's state; a wrong state is "
        "refused fold_phase_state_mismatch with nothing scored. The last phase writes the report "
        "and sets proven or failed; an unproven or failed fold, or a control, is refused "
        "fold_not_proven as a run's base. "
        "Repairing a lens or a watchlist (operator setting WSP_JLENS_ENABLED, off by default; "
        "forge_get_settings shows it): miWorkbench exports a jlens_layers or jlens_watchlist "
        "bundle, the operator imports it, and a WSP run repairs it. "
        "forge_list_providers shows operations_by_kind: a jlens_layers bundle admits inspect "
        "and repair only (a lens is never created here); a jlens_watchlist admits all three. "
        "forge_wsp_inspect_weights answers a lens block (per layer, the distance from the "
        "identity, i.e. from the logit lens, and the condition number) or a watchlist block "
        "(cosines between concept directions per layer, and the thresholds). "
        "forge_wsp_validate_run then forge_wsp_start_run with the bundle; a lens run may name "
        "only its own kind's observation tools (lens_fidelity for jlens_layers; "
        "watchlist_rates and direction_overlap for jlens_watchlist), and a jlens_layers repair "
        "may name target_weights_identity, which must match the identity the activations were "
        "captured on (else wsp_activation_identity_mismatch, nothing queued). The editor may "
        "change only the kind's editable set (lens_layer.<n> matrices; or the watchlist's "
        "directions and thresholds): a patch outside it is refused "
        "wsp_patch_outside_editable_set. The editor endpoint may not serve the lensed model "
        "(wsp_editor_is_subject), and a real-usage split may not be practice "
        "(wsp_jlens_split_mismatch). forge_wsp_get_run shows the verdict (a lens: KL and top-1 "
        "agreement against the parent, a random edit, a refit lens and the logit lens; a "
        "watchlist: the classifier verdict against diff-of-means and a threshold re-cut) and, "
        "for a lens candidate, regate: bit_identical_layers, edited_layers and "
        "full_gate_required, which tell miWorkbench what to re-gate."
    ),
    "wsp": (
        "Weight-space programming: an editor LLM reads and edits a probe's weights in an isolated "
        "worker. A bundle comes from miWorkbench: forge_wsp_import_bundle imports one by its id "
        "(wsb_...; miForge pulls and checks it in the background), forge_wsp_get_bundle polls it "
        "until imported, and forge_wsp_list_bundles lists what miForge holds. "
        "forge_wsp_list_runs, forge_wsp_get_run_progress and forge_wsp_list_run_calls follow runs; "
        "forge_wsp_list_candidates, forge_wsp_get_candidate, forge_wsp_get_candidate_verdict, "
        "forge_wsp_get_candidate_run_document and forge_wsp_get_program read their results; "
        "forge_wsp_list_providers lists the providers. "
        "worker. forge_wsp_start_run queues a session run from a start body (an imported bundle, "
        "kind inspect, create or repair, an editor endpoint, the bundle's own sensitivity, the "
        "primary held-out sets); forge_wsp_validate_run dry-runs the same body (the same "
        "checks and refusals, the frozen request and the approval it would file; it starts "
        "nothing and files nothing), so check a body with it before a start that waits. The "
        "start waits for the operator as wsp_session, or as "
        "wsp_session_external when the endpoint is external (the practice data and weights leave "
        "this network); an inspect through a local endpoint runs at once. A sensitive or "
        "unknown-sensitivity bundle is refused for an external endpoint. The run's result is a "
        "candidate patch, never a change to the bundle itself. The provider is miwsp_engine (the "
        "suite's own engine, the default; weightspace was retired and its old runs read but do "
        "not replay). miwsp_engine takes one action per turn in the endpoint's "
        "action_protocol: tool_calls (any endpoint) or structured (any OpenAI-kind endpoint; "
        "a generic one runs nothing but forge_wsp_test_endpoint_protocol until that test passes, "
        "and a protocol change clears the pass); an endpoint may also carry "
        "context_window_tokens, else each run reads the server's window (miServer, vLLM, SGLang "
        "or llama.cpp) or assumes 8192, and output_ceiling_tokens (default 32000), and "
        "thinking (off, the default; on, a miServer OpenAI-kind "
        "endpoint only, with thinking_tokens as the reasoning allowance per turn, default "
        "4096; or default, sending nothing), output_cap (on, the default; off names no "
        "per-turn output cap) and paging (on, the default: miwsp_engine pages bulky tool "
        "results out of the history after a few turns, offers recall(page) and keeps an "
        "experiment ledger in every request; off). A start body's thinking (and "
        "thinking_tokens), output_cap and paging override the endpoint's for that run, and the "
        "run freezes the values in effect. "
        "An endpoint's history_mode is paging (a local endpoint's default) or append_only "
        "(nothing already sent changes, so a hosted model's cache serves it; an external "
        "endpoint's default, and an external Anthropic endpoint's only mode). A start on an "
        "external endpoint with no context window is refused endpoint_window_required, and one "
        "on an external Anthropic endpoint without both cache prices "
        "wsp_endpoint_cache_prices_required; an editor that refuses the task fails the run "
        "editor_refused, with no candidate. "
        "Changing any of these on an existing endpoint is the operator's, never an agent's. "
        "A create run without keep_weights builds its candidate from zero, with its own "
        "construct task text, in a session or a program (a program create is frozen with start: "
        "zeroed: its program's base, and every tensor it does not return, start at zero; the "
        "program may compute closed-form statistics of its practice support rows and never sees "
        "a held-out row). Its start body may set construct_margin (0 to 0.5, AUROC), frozen "
        "before the run, and its verdict then also carries construction: constructed when every "
        "primary held-out set scores within the margin of the best practice-only refit (improved "
        "keeps its meaning). A session's editor may call the class_statistics observation tool "
        "(practice rows only, never held-out). "
        "An A2 session (miwsp_engine) is told its budgets and limits: budgets.evaluations "
        "(scored practice evaluations, default 20), action_limits (cell_time_s 20, tool_chars "
        "from the wsp_tool_chars setting, 6000 by default, malformed_retries 2) and fitting "
        "(no_fitting by default refuses closed-form "
        "solves with wsp_fitting_refused; closed_form_only allows one). Every submission is "
        "kept as a candidate; the run's a2 record names the editor's pick and the scan's "
        "flagged solves, whose blind spot is a solve written out by hand elementwise. "
        "A candidate is evaluated only once a replay of its run rebuilt it: the first evaluate "
        "queues the replay and refuses wsp_candidate_reproduction_pending, and miForge then "
        "evaluates the candidate itself when the replay completes (read its verdict; do not "
        "call evaluate again); candidates made before A2 are gated the same way, and one whose run "
        "cannot be replayed (retired provider, no transcript) is refused "
        "wsp_candidate_not_replayable. "
        "An A2 session's result is the kept candidate miForge chose (the largest practice gain, "
        "then the smallest update), not the editor's last word; a session with nothing "
        "admissible stops abstained. The verdict reports retention against tau_ret (the "
        "wsp_tau_ret_pp setting, 2 pp by default), a 16-cell min_gain x tau_ret sensitivity "
        "grid, eta_twin (reported, not gating by default) and the guards frozen at the start. "
        "forge_wsp_register_endpoint proposes a NEW local endpoint (a private, "
        "loopback or cluster host, such as miServer in the cluster with serving: miserver) with "
        "its protocol and window: it carries no API key and no prices, and waits for the "
        "operator as wsp_endpoint_register; a key, a price or an external base_url is refused "
        "before anything is filed. External endpoints, keys, prices, changes and removals are "
        "the operator's, on miForge's Editor endpoints screen. "
        "forge_wsp_test_endpoint_protocol runs a short miwsp_engine inspect on a "
        "built-in bundle to test an endpoint's protocol: its run row shows refused_turns (0 is "
        "clean) and, with thinking on, reasoning_returned (whether the server sent reasoning); "
        "it runs at once for a local endpoint and waits as wsp_session_external for an "
        "external one. Runs share a pool of WSP workers, one session each, at most one active "
        "run per editor endpoint and one per miServer server: forge_wsp_get_pool reads the "
        "pool (busy, idle, restarting, not answering, the size and the provisioned maximum, "
        "runs queued per "
        "endpoint) "
        "and says why a queued run waits. forge_wsp_list_endpoints lists the editor endpoints "
        "(no key, no prices) with each one's window, protocol test and runs_refused. A start "
        "body's python (on | off; omitted, on) switches the editor's python tool off for that "
        "run, frozen as python: off. Read a WSP run (an id starting wsp_) with "
        "forge_wsp_get_run (its list row and its miforge.wsp-run/v1 document; forge_get_run "
        "reads training runs only), its transcript a bounded page at a time with "
        "forge_wsp_get_transcript (follow next_offset), and the gateway's reservation and usage "
        "rows with forge_wsp_get_run_ledger (endpoint, tokens, cost, times and totals). "
        "forge_wsp_replay_run replays a completed run from its transcript: no LLM, no gateway, "
        "no cost and no approval, one pool worker for its length. forge_host_resources' disk "
        "gives the checkpoint and WSP volumes' free and total bytes and each WSP worker's /work "
        "filesystem as it last reported it. forge_wsp_list_heldout_uses counts how many times "
        "each held-out set has been scored, per experiment (a run's caller_ref); read it before "
        "and after an evaluation. A verdict lists its controls (the permuted one, K random "
        "directions targeted and K untargeted, each put through the editor's own selection check "
        "and budget, not_selected when none passed, and a same-support control or "
        "same_support: not_applicable), each set's resample_unit (row or group:<key>), "
        "not_blind (a flag, never a block: heldout_reused:<set> or selected_with_heldout) and "
        "mixed_guards (read mixed:<first guard>: the main score beat everything but a guard "
        "lost); forge_wsp_get_run shows them. "
        "forge_wsp_cancel_run cancels a queued or running WSP run. forge_wsp_rerun_program "
        "rebuilds a stored program on practice or practice_train (no LLM). "
        "forge_wsp_submit_program submits your own hand-written program, scored like the "
        "editor's (same sandbox, checks and verdict; the run records you as its author; waits "
        "for the operator as wsp_session). forge_wsp_rescore_candidate re-scores a candidate and "
        "its controls with new evaluation settings (primary_sets, min_gain_pp, guards, B) as a "
        "new verdict, never replacing the run's: it queues a job and answers at once; poll "
        "forge_wsp_get_rescore for its phase and progress (each selection-matched control as it is "
        "built, on a GPU when the worker sees one: measure_device); forge_wsp_cancel_rescore "
        "cancels one; forge_wsp_list_rescores lists the re-scores and their jobs. A set's "
        "groups breaks its result down by prompt group when the scorer declares one. "
        "forge_wsp_inspect_weights reports a bundle's tensor statistics with the served digest. "
        "forge_wsp_patch verifies a candidate's patch, or stacks its lineage, on the bundle; the "
        "patch bytes never reach you. A candidate's verdict is decided in miWorkbench. "
        "Every start declares an objective (shown to the operator) and may declare a scope (the "
        "tensors and metric families it may change); a verdict that finds a change outside the "
        "scope reads out_of_scope and lists out_of_scope_moves. "
        "forge_wsp_preview_reverdict concludes a run's stored verdict again under today's rules "
        "from its stored intervals (no scorer call); forge_wsp_record_reverdict records it as a "
        "new record naming the verdict it re-read (the verdict is never changed), and "
        "forge_wsp_list_reverdicts lists them; not_reevaluated names the rules that need a "
        "scorer window. " + WSP_MLP_SECTION + WSP_BARRIER_SECTION + ACQUISITION_BOUNDARY
    ),
    "training": (
        "What a training run computes, and the numbers it depends on (the manual's Training math "
        "and thresholds page has the formulas). Preference pairs (DPO, arXiv 2305.18290 Eq. 7): "
        "signal_source.dpo.beta is required, no default (dpo_beta_absent), and the reference is "
        "frozen_copy or precomputed on the run definition. Reward runs (Dr. GRPO token sum, "
        "arXiv 2503.20783; KL as k3 from arXiv 2402.03300 Eq. 4): "
        "signal_source.grpo.kl_coefficient is required (0 turns the KL term off; no grpo block "
        "means 0), and a sampling temperature above 0 is required "
        "(generation_temperature_required). Chat corpora under completion_only train only on "
        "the assistant's turns (template_not_prefix_stable, example_no_assistant_turn). "
        "Half-precision trainable weights get FP32 master weights; weight_decay defaults to "
        "0.01; warmup is linear, the first update at lr/W; gradient_accumulation above 1 is "
        "refused. run_configuration.max_tokens bounds every row's length (rows are truncated, "
        "prompt tokens first; example_truncated_to_no_target when nothing labelled is left) "
        "and the GPU memory estimate prices activations from it (activation_basis formula); "
        "without it the estimate uses a wide weight-ratio range. forge_get_run reports the "
        "run's measured peak_memory. The loss_plateau stop fires when the optimistic "
        "one-sided 95% slope bound (z 1.645) gives a relative improvement under "
        "min_relative_improvement over a window of "
        "at least 3. Retention: scoring.retention_breach_rule is point (score under floor, the "
        "default) or upper_below_floor (the Wilson 95% upper end under the floor, pass rates "
        "only). forge_list_thresholds returns every threshold live with its value, unit, what "
        "it gates and its source; forge_list_rerun_candidates lists stored runs the December "
        "2026 math corrections affect. Merging an adapter needs its base saved as a "
        "checkpoint first: a plain model directory or Hub repository is not one, and its "
        "adapter's merge refuses merge_refused_no_unmerged_base. forge_save_base_checkpoint "
        "(base_save) saves the base as import-NAME-DIGEST at step 0 (a full copy, the "
        "source's digest recorded); train the adapter from that checkpoint's directory, then "
        "forge_merge_adapter."
    ),
}


def register(mcp: MCPServer, client: ForgeClient, ctx: ToolContext) -> None:
    @mcp.tool()
    async def forge_health() -> Any:
        """miForge's health: PostgreSQL, Redis and each optional integration (miServer,
        miDataworks, the activation source), each by name with a reason when down."""
        return await gated_call(ctx.gate, CORE, lambda: client.get("/api/health"))

    @mcp.tool()
    async def forge_howto(
        topic: Annotated[
            Literal[
                "overview",
                "results",
                "approvals",
                "archive",
                "gpu",
                "settings",
                "jlens",
                "wsp",
                "training",
            ]
            | None,
            Field(description="One topic; omit for the list of topics with the overview."),
        ] = None,
    ) -> Any:
        """Guidance for agents: the workflow, the three result shapes (resource, pending
        approval, unavailable), the seven approval actions, archiving, GPUs, settings, J-Lens
        and WSP sessions. Call this first.
        Makes no request to the backend."""
        if topic is None:
            return {"topics": sorted(HOWTO), "overview": HOWTO["overview"]}
        return {"topic": topic, "text": HOWTO[topic]}

    @mcp.tool()
    async def forge_host_resources() -> Any:
        """The host's CPU, memory and each GPU's utilisation and memory, keyed by GPU UUID, and
        disk: the checkpoint and WSP volumes' free and total bytes (volumes), each WSP worker's
        /work filesystem as its last ready check reported it (wsp_workers: free_bytes,
        total_bytes, reported_at) and the /work size limit (wsp_work_limit_bytes)."""
        return await gated_call(ctx.gate, CORE, lambda: client.get("/host/resources"))

    @mcp.tool()
    async def forge_list_gpus() -> Any:
        """The visible GPUs by UUID (never by index), with name and free memory."""
        return await gated_call(ctx.gate, CORE, lambda: client.get("/gpus"))

    @mcp.tool()
    async def forge_list_model_sources() -> Any:
        """Every acquisition mode (load, create, attach) and whether each can run here, with
        the reason when not, plus the model roots a load is confined to."""
        return await gated_call(ctx.gate, CORE, lambda: client.get("/models/sources"))

    @mcp.tool()
    async def forge_list_local_models(
        limit: Annotated[int | None, Field(ge=1, le=500, description="Page size.")] = None,
        offset: Annotated[int | None, Field(ge=0, description="Items to skip.")] = None,
        has_weights: Annotated[
            bool | None, Field(description="Only directories that hold weights.")
        ] = None,
    ) -> Any:
        """Model directories under the model roots: path, architecture, weights, tokenizer."""
        return await gated_call(
            ctx.gate,
            CORE,
            lambda: client.get(
                "/models/local", limit=limit, offset=offset, has_weights=has_weights
            ),
        )

    @mcp.tool()
    async def forge_list_local_tokenizers(
        limit: Annotated[int | None, Field(ge=1, le=500, description="Page size.")] = None,
        offset: Annotated[int | None, Field(ge=0, description="Items to skip.")] = None,
    ) -> Any:
        """Directories under the model roots with tokenizer files at their root (a tokenizer,
        model or checkpoint directory). A create run names one as its tokenizer_path."""
        return await gated_call(
            ctx.gate,
            CORE,
            lambda: client.get("/tokenizers/local", limit=limit, offset=offset),
        )

    @mcp.tool(
        description=(
            "Resolve a Hugging Face repository's revision to its commit, and say whether that "
            "commit has a tokenizer, a config and weights at its root. Downloads nothing."
            + ANONYMOUS_HUB
        )
    )
    async def forge_check_hub_revision(
        repo: Annotated[
            str,
            Field(
                min_length=1,
                max_length=200,
                pattern=HUB_REPO_PATTERN,
                description="Hub repository, such as org/name.",
            ),
        ],
        revision: Annotated[
            str | None,
            Field(
                min_length=1, max_length=200, description="Branch, tag or commit; omit for main."
            ),
        ] = None,
    ) -> Any:
        """Resolve a Hugging Face repository's revision to its commit, and say whether that
        commit has a tokenizer, a config and weights at its root. Downloads nothing."""
        return await gated_call(
            ctx.gate,
            CORE,
            lambda: client.get("/hub/revision", repo=repo, revision=revision),
        )

    @mcp.tool()
    async def forge_list_providers() -> Any:
        """The inference providers (in-process, or any OpenAI-compatible endpoint) and each
        one's availability. Every score records the provider that produced it."""
        return await gated_call(ctx.gate, CORE, lambda: client.get("/providers"))

    @mcp.tool()
    async def forge_check_provider(
        name: Annotated[str, Field(pattern=ID_PATTERN, description="Provider name.")],
        prompt: Annotated[
            str | None, Field(max_length=2000, description="A probe prompt; omit for default.")
        ] = None,
    ) -> Any:
        """Send one prompt to a provider and return its answer. Writes nothing."""
        body = {} if prompt is None else {"prompt": prompt}
        return await gated_call(
            ctx.gate, CORE, lambda: client.post(f"/providers/{name}/check", json_body=body)
        )

    @mcp.tool()
    async def forge_list_run_types() -> Any:
        """The three run types (change, create, adapter) from the live registry."""
        return await gated_call(ctx.gate, CORE, lambda: client.get("/run-types"))

    @mcp.tool()
    async def forge_list_stop_conditions() -> Any:
        """The six stop conditions, their required parameters (and closed choices) and their
        precedence."""
        return await gated_call(ctx.gate, CORE, lambda: client.get("/stop-conditions"))

    @mcp.tool()
    async def forge_list_refresh_modes() -> Any:
        """The refresh modes for a self-generation run's prompt set."""
        return await gated_call(ctx.gate, CORE, lambda: client.get("/refresh-modes"))

    @mcp.tool()
    async def forge_list_selectors() -> Any:
        """The selector and grader plugins (rule, judge model, reference match, human review,
        composite) from the live registry."""
        return await gated_call(ctx.gate, CORE, lambda: client.get("/selectors"))

    @mcp.tool()
    async def forge_evaluate_completions(
        request: Annotated[
            dict[str, Any],
            Field(description="{config, items, catalog?, source?} as POST /selectors/evaluate."),
        ],
    ) -> Any:
        """Run a selector configuration over completions and return each verdict. Persists
        nothing; a judge selector calls its provider."""
        return await gated_call(
            ctx.gate, CORE, lambda: client.post("/selectors/evaluate", json_body=request)
        )

    @mcp.tool()
    async def forge_list_approvals(
        status: Annotated[
            Literal["pending", "executing", "executed", "rejected", "expired", "failed"] | None,
            Field(description="Filter by status; omit for every approval, newest first."),
        ] = None,
        caller_ref: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=128,
                description="Only approvals whose stored request carries this caller_ref.",
            ),
        ] = None,
    ) -> Any:
        """Approval requests: action, who asked, the summary the operator decides on, status,
        expiry, and the outcome once decided."""
        return await gated_call(
            ctx.gate,
            READ,
            lambda: client.get("/approvals", status=status, caller_ref=caller_ref),
        )

    @mcp.tool()
    async def forge_list_approval_actions() -> Any:
        """The six approval actions and what each means."""
        return await gated_call(ctx.gate, CORE, lambda: client.get("/approvals/actions"))

    @mcp.tool()
    async def forge_get_approval_status(
        approval_id: Annotated[str, Field(pattern=ID_PATTERN, description="Approval id, apr_...")],
    ) -> Any:
        """One approval: pending, executing, executed (result holds the route's answer),
        failed (error holds its refusal), rejected (with reason) or expired. Poll this after a
        tool returned a pending approval."""
        return await gated_call(ctx.gate, READ, lambda: client.get(f"/approvals/{approval_id}"))
