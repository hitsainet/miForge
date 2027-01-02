"""The route ledger as data: what every MCP tool calls, its approval class, and what is exempt.

The design record is 012 FTDD section 5.2 (83 routes, 83 tools). This module is the form the
guards check against the LIVE OpenAPI document and the LIVE tool registry:

- ``EXPECTED_CALLS`` - every registered tool's one documented call: method, path, the tool's
  arguments, the exact payload it must hand the client, and its **approval class**:
  ``read`` / ``plan`` / ``write`` (no approval) or ``gpu`` / ``gpu_or_attach`` / ``attach`` /
  ``delete`` / ``config`` (the operator decides). The class column is what G9 checks against
  what the live gate DECIDES for that payload - never against a hand list inside a test.
- ``CALLER_ASSERTION_EXEMPT`` - a tool that makes no call, with the reason.
- ``ROUTE_EXEMPT`` - a SERVED route no tool calls, with the reason.
- ``NOT_IN_SCHEMA`` - served paths outside the OpenAPI document, with the reason.

The ledger lives under ``tests/`` so the public mirror keeps it (``0xcc/`` is stripped there).
"""

from __future__ import annotations

import re
from typing import Any

#: Paths here are relative to ``/api/v1`` unless they start with ``/api/``.
API = "/api/v1"

#: The approval classes; the last five wait for the operator.
CLASSES = (
    "read",
    "plan",
    "write",
    "gpu",
    "gpu_or_attach",
    "attach",
    "delete",
    "config",
    "wsp",
    "wsp_external",
    "wsp_endpoint",
    # ENH014-PW4-G2G3: an agent's permanent delete of one archived run or part.
    "purge",
    # Feature 026: a fold request.
    "fold",
    # 016 FTASKS 30.8: a re-verdict that moves a recorded value.
    "reverdict",
    # 2026-12-24: a full reindex (forge_reindex).
    "reindex",
    # 2026-12-25 (operator option A): saving a base model as a checkpoint, no card.
    "base_save",
)
GATED_CLASSES = frozenset(
    {
        "gpu",
        "gpu_or_attach",
        "attach",
        "delete",
        "config",
        "wsp",
        "wsp_external",
        "wsp_endpoint",
        "purge",
        "fold",
        "reverdict",
        "reindex",
        "base_save",
    }
)
#: class -> the action the gate must decide for the ledger's payload.
CLASS_ACTION = {
    "gpu": "gpu_start",
    "gpu_or_attach": "gpu_start",
    "attach": "hotupdate_attach",
    "delete": "delete",
    "config": "config_write",
    # Feature 016 (FR-016.37): a WSP session through a LOCAL endpoint; an external one escalates
    # to wsp_session_external (the probe stores the ledger's endpoint, mcp_gate_probe.py).
    "wsp": "wsp_session",
    # Feature 018 (FR-018.8): a call that waits only for an EXTERNAL endpoint, and then as
    # wsp_session_external (the protocol test is an inspect: a local one runs at once). Its ledger
    # row names the probe's stored external endpoint, mcp_gate_probe.WSP_LEDGER_EXTERNAL_ENDPOINT.
    "wsp_external": "wsp_session_external",
    # 2026-11-20: an agent's proposal of a local, keyless, unpriced editor endpoint.
    "wsp_endpoint": "wsp_endpoint_register",
    "purge": "purge",
    # Feature 026 (FR-026.15): a fold request.
    "fold": "intervention_fold",
    "reverdict": "wsp_reverdict",
    "reindex": "reindex",
    "base_save": "base_save",
}


def full(path: str) -> str:
    return path if path.startswith("/api/") else API + path


def normalise(template: str) -> str:
    """``/api/v1/runs/{run_id}`` -> ``/api/v1/runs/{}``."""
    return re.sub(r"\{[^}]*\}", "{}", template)


def template_matches(template: str, concrete: str) -> bool:
    """Whether ``concrete`` is a path the route ``template`` serves.

    ``{name}`` on the adapter routes is a PATH converter - an adapter trained on a Hub base is
    named ``owner/repo:run:adapter-N`` - so it matches across a slash; every other parameter
    is one segment.
    """
    regex = re.escape(template).replace(re.escape("{name}"), ".+")
    regex = re.sub(r"\\\{[^}]*\\\}", "[^/]+", regex)
    return re.match("^" + regex + "$", concrete) is not None


_DEFINITION: dict[str, Any] = {
    "run_id": "run-1",
    "model_source": {"mode": "load", "path": "/models/base"},
    "run_type": "change",
    "run_configuration": {"learning_rate": 1e-5, "warmup_steps": 0, "batch_size": 1},
    "signal_source": {"source": "corpus"},
    "parts": [{"part_id": "part-1", "kind": "corpus"}],
    "stop_conditions": [{"condition": "step_count", "config": {"total": 40}}],
}
_SUBMIT: dict[str, Any] = {
    "mode": "load",
    "path": "/models/base",
    "learning_rate": 1e-5,
    "warmup_steps": 0,
    "batch_size": 1,
}
_CHAIN: dict[str, Any] = {
    "name": "curriculum",
    "stages": [
        {
            "definition": {k: v for k, v in _DEFINITION.items() if k != "run_id"},
            "advance_on": ["step_count"],
        },
        {
            "definition": {k: v for k, v in _DEFINITION.items() if k != "run_id"},
            "advance_on": ["step_count"],
        },
    ],
}
_ADAPTER = "LiquidAI/LFM2-1.2B:run-1:adapter-40"
#: A fold request's body (feature 026): the route's closed ``FoldRequest``.
_FOLD = {
    "base_checkpoint": "base-run:5",
    "lens_slug": "llama-lens",
    "intervention_record_id": "rec-1",
    "profile_id": "jp_000000000001",
}
#: A WSP repair through the local endpoint ``ep-local`` (``mcp_gate_probe.WSP_LEDGER_ENDPOINT``).
_WSP_START: dict[str, Any] = {
    "bundle": {"owner": "miworkbench", "bundle_id": "b-1", "bundle_sha256": "0" * 64},
    "kind": "repair",
    "mode": "session",
    "task": "fewer false alarms",
    "endpoint_id": "ep-local",
    "sensitivity": "not_sensitive",
    "primary_sets": ["eval"],
    "objective": "test run",
}

#: tool -> (method, path, tool kwargs, recorded kwargs, approval class)
EXPECTED_CALLS: dict[str, tuple[str, str, dict[str, Any], dict[str, Any], str]] = {
    # ---------------------------------------------------------------- core
    "forge_health": ("GET", "/api/health", {}, {}, "read"),
    "forge_host_resources": ("GET", "/host/resources", {}, {}, "read"),
    "forge_list_gpus": ("GET", "/gpus", {}, {}, "read"),
    "forge_list_model_sources": ("GET", "/models/sources", {}, {}, "read"),
    "forge_list_local_models": (
        "GET",
        "/models/local",
        {"limit": 10, "has_weights": True},
        {"limit": 10, "offset": None, "has_weights": True},
        "read",
    ),
    "forge_list_local_tokenizers": (
        "GET",
        "/tokenizers/local",
        {"limit": 10},
        {"limit": 10, "offset": None},
        "read",
    ),
    "forge_check_hub_revision": (
        "GET",
        "/hub/revision",
        {"repo": "org/tok", "revision": "main"},
        {"repo": "org/tok", "revision": "main"},
        "read",
    ),
    "forge_list_providers": ("GET", "/providers", {}, {}, "read"),
    "forge_check_provider": (
        "POST",
        "/providers/judge/check",
        {"name": "judge", "prompt": "Say hello."},
        {"json_body": {"prompt": "Say hello."}},
        "plan",
    ),
    "forge_list_run_types": ("GET", "/run-types", {}, {}, "read"),
    "forge_list_stop_conditions": ("GET", "/stop-conditions", {}, {}, "read"),
    "forge_list_refresh_modes": ("GET", "/refresh-modes", {}, {}, "read"),
    "forge_list_selectors": ("GET", "/selectors", {}, {}, "read"),
    "forge_evaluate_completions": (
        "POST",
        "/selectors/evaluate",
        {"request": {"config": {"kind": "rule"}, "items": [{"completion": "x"}]}},
        {"json_body": {"config": {"kind": "rule"}, "items": [{"completion": "x"}]}},
        "plan",
    ),
    "forge_list_approvals": (
        "GET",
        "/approvals",
        # caller_ref: debt plan item 5 (2026-11-29), the stored request's caller_ref.
        {"status": "pending", "caller_ref": "w5-batch-1"},
        {"status": "pending", "caller_ref": "w5-batch-1"},
        "read",
    ),
    "forge_list_approval_actions": ("GET", "/approvals/actions", {}, {}, "read"),
    "forge_get_approval_status": (
        "GET",
        "/approvals/apr_1",
        {"approval_id": "apr_1"},
        {},
        "read",
    ),
    # ---------------------------------------------------------------- runs
    "forge_list_runs": (
        "GET",
        "/runs",
        {"status": "running"},
        {
            "limit": 25,
            "offset": 0,
            "status": "running",
            "run_type": None,
            "include_archived": False,
        },
        "read",
    ),
    "forge_get_run": ("GET", "/runs/run-1", {"run_id": "run-1"}, {}, "read"),
    "forge_list_steps": (
        "GET",
        "/runs/run-1/steps",
        {"run_id": "run-1", "limit": 50},
        {"limit": 50, "before_step": None},
        "read",
    ),
    "forge_get_run_definition": ("GET", "/runs/run-1/definition", {"run_id": "run-1"}, {}, "read"),
    "forge_get_run_stop_conditions": (
        "GET",
        "/runs/run-1/stop-conditions",
        {"run_id": "run-1"},
        {},
        "read",
    ),
    "forge_list_boundaries": (
        "GET",
        "/runs/run-1/boundaries",
        {"run_id": "run-1", "limit": 5},
        {"limit": 5},
        "read",
    ),
    "forge_list_batches": (
        "GET",
        "/runs/run-1/batches",
        {"run_id": "run-1"},
        {"limit": None, "before": None},
        "read",
    ),
    "forge_get_batch": (
        "GET",
        "/runs/run-1/batches/" + "a" * 64,
        {"run_id": "run-1", "batch_sha256": "a" * 64},
        {},
        "read",
    ),
    "forge_list_scores": ("GET", "/runs/run-1/scores", {"run_id": "run-1"}, {}, "read"),
    "forge_get_watchlist_scores": (
        "GET",
        "/runs/run-1/watchlist-scores",
        {"run_id": "run-1"},
        {},
        "read",
    ),
    "forge_get_scores_at_step": (
        "GET",
        "/runs/run-1/scores/40",
        {"run_id": "run-1", "step": 40},
        {},
        "read",
    ),
    "forge_get_run_review": ("GET", "/runs/run-1/review", {"run_id": "run-1"}, {}, "read"),
    "forge_validate_run": (
        "POST",
        "/runs/validate",
        {"definition": _DEFINITION},
        {"json_body": _DEFINITION},
        "plan",
    ),
    "forge_estimate_budget": (
        "POST",
        "/budget/estimate",
        {"request": {"run_type": "change", "config": {"learning_rate": 1e-5}}},
        {"json_body": {"run_type": "change", "config": {"learning_rate": 1e-5}}},
        "plan",
    ),
    "forge_preflight_signal_source": (
        "POST",
        "/signal-sources/preflight",
        {"spec": {"source": "corpus"}},
        {"json_body": {"spec": {"source": "corpus"}}},
        "plan",
    ),
    "forge_submit_run": (
        "POST",
        "/runs",
        {"request": _SUBMIT},
        {"json_body": _SUBMIT},
        "gpu_or_attach",
    ),
    "forge_define_run": (
        "POST",
        "/runs/define",
        {"definition": _DEFINITION},
        {"json_body": _DEFINITION},
        "gpu_or_attach",
    ),
    "forge_evaluate_now": (
        "POST",
        "/runs/run-1/evaluate",
        {"run_id": "run-1", "kinds": ["test"]},
        {"json_body": {"kinds": ["test"]}},
        "gpu",
    ),
    "forge_cancel_run": (
        "POST",
        "/runs/run-1/cancel",
        {"run_id": "run-1"},
        {"json_body": None},
        "write",
    ),
    # Archive (operator 2026-10-20): hide/show, deletes nothing, so ungated (D9).
    "forge_archive_run": (
        "POST",
        "/runs/run-1/archive",
        {"run_id": "run-1"},
        {"json_body": None},
        "write",
    ),
    "forge_unarchive_run": (
        "POST",
        "/runs/run-1/unarchive",
        {"run_id": "run-1"},
        {"json_body": None},
        "write",
    ),
    "forge_list_rerun_candidates": (
        "GET",
        "/rerun-list",
        {"kind": "checkpoint"},
        {"kind": "checkpoint", "limit": 50, "cursor": None},
        "read",
    ),
    # ---------------------------------------------------------------- inputs
    "forge_list_signal_sources": ("GET", "/signal-sources", {}, {}, "read"),
    "forge_list_parts": (
        "GET",
        "/parts",
        {"part_kind": "corpus", "include_archived": True},
        {"part_kind": "corpus", "include_archived": True},
        "read",
    ),
    "forge_archive_part": (
        "POST",
        "/parts/part-1/archive",
        {"part_id": "part-1"},
        {"json_body": None},
        "write",
    ),
    "forge_unarchive_part": (
        "POST",
        "/parts/part-1/unarchive",
        {"part_id": "part-1"},
        {"json_body": None},
        "write",
    ),
    "forge_get_part": ("GET", "/parts/part-1", {"part_id": "part-1"}, {}, "read"),
    "forge_validate_part": (
        "POST",
        "/parts/validate",
        {"manifest": {"schema": "midataworks.dataset-version/v1"}},
        {"json_body": {"manifest": {"schema": "midataworks.dataset-version/v1"}}},
        "plan",
    ),
    "forge_import_part": (
        "POST",
        "/parts/import",
        {"request": {"source": "directory", "locator": "/data/parts/x"}},
        {"json_body": {"source": "directory", "locator": "/data/parts/x"}},
        "write",
    ),
    "forge_midataworks_status": (
        "GET",
        "/midataworks/status",
        {"probe": True},
        {"probe": True},
        "read",
    ),
    "forge_midataworks_available_parts": (
        "GET",
        "/midataworks/available-parts",
        {},
        {"kind": None},
        "read",
    ),
    # ---------------------------------------------------------------- checkpoints
    "forge_list_all_checkpoints": (
        "GET",
        "/checkpoints",
        {"run_id": "run-1"},
        {"run_id": "run-1", "domain": None, "base_model": None, "limit": None},
        "read",
    ),
    "forge_list_checkpoints": (
        "GET",
        "/runs/run-1/checkpoints",
        {"run_id": "run-1"},
        {},
        "read",
    ),
    "forge_get_checkpoint": (
        "GET",
        "/runs/run-1/checkpoints/40",
        {"run_id": "run-1", "step": 40},
        {},
        "read",
    ),
    "forge_verify_checkpoint": (
        "POST",
        "/runs/run-1/checkpoints/40/verify",
        {"run_id": "run-1", "step": 40},
        {"json_body": None},
        "read",
    ),
    "forge_get_checkpoint_lineage": (
        "GET",
        "/runs/run-1/checkpoints/40/lineage",
        {"run_id": "run-1", "step": 40},
        {"limit": None},
        "read",
    ),
    "forge_get_tree": (
        "GET",
        "/tree",
        {"domain": "legal"},
        {"run_id": None, "domain": "legal", "kind": None, "limit": None, "offset": None},
        "read",
    ),
    "forge_jlens_impact": (
        "GET",
        "/jlens/impact",
        {},
        {},
        "read",
    ),
    "forge_request_save": (
        "POST",
        "/runs/run-1/checkpoints",
        {"run_id": "run-1"},
        {"json_body": None},
        "write",
    ),
    "forge_plan_branch": (
        "POST",
        "/runs/run-1/checkpoints/40/branch",
        {"run_id": "run-1", "step": 40, "new_run_id": "run-2"},
        {"json_body": {"run_id": "run-2", "optimizer_config_hash": None}},
        "plan",
    ),
    # ---------------------------------------------------------------- hotupdate
    "forge_plan_continue": (
        "POST",
        "/runs/run-1/continue",
        {"run_id": "run-1", "step": 100},
        {"json_body": {"step": 100, "optimizer_config_hash": None, "submit": False}},
        "plan",
    ),
    "forge_continue_run": (
        "POST",
        "/runs/run-1/continue",
        {"run_id": "run-1"},
        {"json_body": {"step": None, "optimizer_config_hash": None, "submit": True}},
        "attach",
    ),
    "forge_attachment_status": ("GET", "/attachment", {}, {}, "read"),
    # ---------------------------------------------------------------- adapters
    "forge_list_adapters": ("GET", "/adapters", {}, {"run_id": None}, "read"),
    "forge_get_adapter": ("GET", f"/adapters/{_ADAPTER}", {"name": _ADAPTER}, {}, "read"),
    "forge_list_merges": (
        "GET",
        "/merges",
        {"limit": 10},
        {"adapter_name": None, "limit": 10},
        "read",
    ),
    "forge_merge_adapter": (
        "POST",
        f"/adapters/{_ADAPTER}/merge",
        {"name": _ADAPTER, "run_id": "run-1", "step": 41},
        {"json_body": None, "run_id": "run-1", "step": 41},
        "gpu",
    ),
    # 024 11.2 option A: save a base model directory or Hub repository as a checkpoint.
    "forge_save_base_checkpoint": (
        "POST",
        "/checkpoints/save-base",
        {"path": "/data/checkpoints/base-1"},
        {"json_body": None, "path": "/data/checkpoints/base-1", "repo": None, "revision": None},
        "base_save",
    ),
    # 2026-12-25: follow a save to its outcome.
    "forge_get_save_base_job": (
        "GET",
        "/checkpoints/save-base/sbj_0123456789abcdef",
        {"job_id": "sbj_0123456789abcdef"},
        {},
        "read",
    ),
    "forge_list_save_base_jobs": (
        "GET",
        "/checkpoints/save-base",
        {"limit": 10},
        {"limit": 10},
        "read",
    ),
    # 2026-12-24 (defect 2): the full reindex, gated on reindex.
    "forge_reindex": ("POST", "/reindex", {}, {"json_body": None}, "reindex"),
    # ---------------------------------------------------------------- folds (feature 026)
    "forge_plan_fold": ("POST", "/folds/plan", _FOLD, {"json_body": _FOLD}, "plan"),
    "forge_request_fold": ("POST", "/folds", _FOLD, {"json_body": _FOLD}, "fold"),
    "forge_list_folds": (
        "GET",
        "/folds",
        {"limit": 10},
        {"role": None, "limit": 10, "pack_id": None},
        "read",
    ),
    # 026 FTASKS 4.1: one equivalence phase; scores through the inference server, no approval.
    "forge_fold_equivalence_phase": (
        "POST",
        "/folds/fold_aaaaaaaaaaaa/phases/reference",
        {"fold_id": "fold_aaaaaaaaaaaa", "phase": "reference"},
        {"json_body": None},
        "write",
    ),
    "forge_get_fold": (
        "GET",
        "/folds/fold_aaaaaaaaaaaa",
        {"fold_id": "fold_aaaaaaaaaaaa"},
        {},
        "read",
    ),
    # ---------------------------------------------------------------- packs
    "forge_list_packs": ("GET", "/packs", {}, {}, "read"),
    "forge_get_pack": (
        "GET",
        "/packs/legal/versions/1",
        {"pack_id": "legal", "version": "1"},
        {},
        "read",
    ),
    "forge_get_pack_validity": (
        "GET",
        "/packs/legal/versions/1/validity",
        {"pack_id": "legal", "version": "1"},
        {},
        "read",
    ),
    "forge_get_pack_lineage": (
        "GET",
        "/packs/legal/versions/1/lineage",
        {"pack_id": "legal", "version": "1"},
        {},
        "read",
    ),
    "forge_export_pack": (
        "GET",
        "/packs/legal/versions/1/export",
        {"pack_id": "legal", "version": "1"},
        {},
        "read",
    ),
    "forge_get_pack_part_ref": ("GET", "/pack-part-refs/part-1", {"part_id": "part-1"}, {}, "read"),
    "forge_create_pack": (
        "POST",
        "/packs",
        {"request": {"name": "legal", "slots": {}}},
        {"json_body": {"name": "legal", "slots": {}}},
        "write",
    ),
    "forge_import_pack": (
        "POST",
        "/packs/import",
        {"document": {"pack": {"name": "legal"}}},
        {"json_body": {"pack": {"name": "legal"}}},
        "write",
    ),
    "forge_clone_pack": (
        "POST",
        "/packs/legal/versions/1/clone",
        {"pack_id": "legal", "version": "1", "into": "legal-v2"},
        {"json_body": {"into": "legal-v2", "version": "1"}},
        "write",
    ),
    "forge_delete_pack": (
        "DELETE",
        "/packs/legal/versions/1",
        {"pack_id": "legal", "version": "1"},
        {},
        "delete",
    ),
    # ---------------------------------------------------------------- drafts
    "forge_list_drafts": ("GET", "/pack-drafts", {}, {}, "read"),
    "forge_get_draft": ("GET", "/pack-drafts/draft-1", {"draft_id": "draft-1"}, {}, "read"),
    "forge_review_draft": (
        "GET",
        "/pack-drafts/draft-1/validity",
        {"draft_id": "draft-1"},
        {},
        "read",
    ),
    "forge_create_draft": (
        "POST",
        "/pack-drafts",
        {"name": "legal"},
        {"json_body": {"name": "legal", "version": "1", "domain": None}},
        "write",
    ),
    "forge_commit_draft_step": (
        "PUT",
        "/pack-drafts/draft-1/steps/2",
        {"draft_id": "draft-1", "number": 2, "answers": {"domain": "legal"}},
        {"json_body": {"domain": "legal"}},
        "write",
    ),
    "forge_sample_slot": (
        "POST",
        "/pack-drafts/draft-1/samples/test_set",
        {"draft_id": "draft-1", "slot": "test_set"},
        {"json_body": None},
        "plan",
    ),
    "forge_score_sample": (
        "POST",
        "/pack-drafts/draft-1/samples/test_set/score",
        {"draft_id": "draft-1", "slot": "test_set", "request": {"config": {"kind": "rule"}}},
        {"json_body": {"config": {"kind": "rule"}}},
        "plan",
    ),
    "forge_dry_run_draft": (
        "POST",
        "/pack-drafts/draft-1/dry-run",
        {"draft_id": "draft-1", "request": {"config": {"kind": "rule"}}},
        {"json_body": {"config": {"kind": "rule"}}},
        "plan",
    ),
    "forge_commit_draft": (
        "POST",
        "/pack-drafts/draft-1/commit",
        {"draft_id": "draft-1"},
        {"json_body": None},
        "write",
    ),
    "forge_delete_draft": (
        "DELETE",
        "/pack-drafts/draft-1",
        {"draft_id": "draft-1"},
        {},
        "delete",
    ),
    # ---------------------------------------------------------------- chains
    "forge_list_chains": ("GET", "/chains", {}, {"limit": None}, "read"),
    "forge_get_chain": ("GET", "/chains/chain-1", {"chain_id": "chain-1"}, {}, "read"),
    "forge_create_chain": (
        "POST",
        "/chains",
        {"spec": _CHAIN},
        {"json_body": _CHAIN},
        "gpu_or_attach",
    ),
    "forge_stop_chain": (
        "POST",
        "/chains/chain-1/stop",
        {"chain_id": "chain-1", "requested_by": "agent review"},
        {"json_body": {"requested_by": "agent review"}},
        "write",
    ),
    # ---------------------------------------------------------------- settings
    "forge_get_settings": ("GET", "/settings", {}, {}, "read"),
    # The HF token setting (2026-12-24): read its status; test the saved token. No tool sets it.
    "forge_get_hf_token_status": ("GET", "/hf-token", {}, {}, "read"),
    "forge_test_hf_token": (
        "POST",
        "/hf-token/test",
        {"repos": ["org/gated"]},
        {"json_body": {"repos": ["org/gated"]}},
        "write",
    ),
    # 028 FR-028.20: the threshold register, no arguments.
    "forge_list_thresholds": ("GET", "/thresholds", {}, {}, "read"),
    # 013 G3: the change history, filtered and limited exactly as asked.
    "forge_get_settings_history": (
        "GET",
        "/settings/history",
        {"key": "log_level", "limit": 7},
        {"key": "log_level", "limit": 7},
        "read",
    ),
    "forge_set_setting": (
        "PUT",
        "/settings/log_level",
        {"key": "log_level", "value": "DEBUG", "reason": "chasing a slow save"},
        {"json_body": {"value": "DEBUG", "reason": "chasing a slow save"}},
        "config",
    ),
    "forge_reset_setting": (
        "DELETE",
        "/settings/log_level",
        {"key": "log_level", "reason": "done"},
        {"reason": "done"},
        "config",
    ),
    # ---------------------------------------------------------------- wsp (feature 016)
    # Phase 1 registers only the start tool, with its gate (R3A-4, PF-58).
    "forge_wsp_start_run": (
        "POST",
        "/wsp/runs",
        {"body": _WSP_START},
        {"json_body": _WSP_START},
        "wsp",
    ),
    # Feature 018 (FR-018.19): the endpoint protocol test, on the probe's external endpoint.
    "forge_wsp_test_endpoint_protocol": (
        "POST",
        "/wsp/endpoints/ep-ext/protocol-test",
        {"endpoint_id": "ep-ext", "caller_ref": "compare-modes"},
        {"json_body": {"caller_ref": "compare-modes"}},
        "wsp_external",
    ),
    # 2026-11-20: an agent PROPOSES a local editor endpoint; it carries no key and no prices,
    # and the optional fields it was not given are not sent.
    "forge_wsp_register_endpoint": (
        "POST",
        "/wsp/endpoints",
        {
            "endpoint_id": "miserver-gemma4-26b",
            "kind": "openai_compatible",
            "base_url": "http://miserver-backend.miserver.svc:8000/v1",
            "model": "gemma-4-26b",
            "serving": "miserver",
            "action_protocol": "structured",
            "output_ceiling_tokens": 4096,
            # Feature 020 (FR-020.25): a local endpoint may be append_only.
            "history_mode": "append_only",
        },
        {
            "json_body": {
                "id": "miserver-gemma4-26b",
                "kind": "openai_compatible",
                "base_url": "http://miserver-backend.miserver.svc:8000/v1",
                "model": "gemma-4-26b",
                "serving": "miserver",
                "action_protocol": "structured",
                "history_mode": "append_only",
                "output_ceiling_tokens": 4096,
            }
        },
        "wsp_endpoint",
    ),
    # Feature 019 P3 (TID §3.11): the worker pool, a read of the database only. Class "read": the
    # TID wrote "wsp", a GATED class (wsp_session), against its own "READ, no GATED_TOOLS row".
    "forge_wsp_get_pool": ("GET", "/wsp/pool", {}, {}, "read"),
    # 2026-11-27: each held-out set's use count (the phase-2 round read uses_before over REST).
    "forge_wsp_list_heldout_uses": ("GET", "/wsp/heldout-uses", {}, {}, "read"),
    # 2026-12-21 (the bundle-import gap and its route audit): the by-id import (class "write",
    # ungated: it pulls and checks files, starts no session) and every operator WSP read the web
    # UI had and no tool reached.
    "forge_wsp_import_bundle": (
        "POST",
        "/wsp/bundles/import",
        {"bundle_id": "wsb_abc123"},
        {"json_body": {"owner": "miworkbench", "bundle_id": "wsb_abc123"}},
        "write",
    ),
    "forge_wsp_list_bundles": ("GET", "/wsp/bundles", {}, {"limit": 50}, "read"),
    "forge_wsp_get_bundle": (
        "GET",
        "/wsp/bundles/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        {"bundle_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
        {},
        "read",
    ),
    "forge_wsp_list_providers": ("GET", "/wsp/providers", {}, {}, "read"),
    "forge_wsp_list_runs": (
        "GET",
        "/wsp/runs",
        {},
        {"status": None, "caller_ref": None, "limit": 50},
        "read",
    ),
    "forge_wsp_get_run_progress": (
        "GET",
        "/wsp/runs/wsp_abc123/progress",
        {"run_id": "wsp_abc123"},
        {},
        "read",
    ),
    "forge_wsp_list_run_calls": (
        "GET",
        "/wsp/runs/wsp_abc123/calls",
        {"run_id": "wsp_abc123"},
        {"after_seq": None},
        "read",
    ),
    "forge_wsp_list_candidates": ("GET", "/wsp/candidates", {}, {"limit": 50}, "read"),
    "forge_wsp_get_candidate": (
        "GET",
        "/wsp/candidates/wspc_0123456789ab",
        {"candidate_id": "wspc_0123456789ab"},
        {},
        "read",
    ),
    "forge_wsp_get_candidate_run_document": (
        "GET",
        "/wsp/candidates/wspc_0123456789ab/run-document",
        {"candidate_id": "wspc_0123456789ab"},
        {"verdict_id": None},
        "read",
    ),
    "forge_wsp_get_candidate_verdict": (
        "GET",
        "/wsp/candidates/wspc_0123456789ab/verdict",
        {"candidate_id": "wspc_0123456789ab"},
        {},
        "read",
    ),
    "forge_wsp_get_program": (
        "GET",
        "/wsp/programs/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        {"program_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
        {},
        "read",
    ),
    # 2026-11-25 (ENH-010 finish plan, track A): the editor endpoints, a read; the tool drops the
    # prices and the key's fingerprint from the answer (``tools/wsp.py::WITHHELD``).
    "forge_wsp_list_endpoints": ("GET", "/wsp/endpoints", {}, {}, "read"),
    # 2026-11-26 (the 019 P4 MCP gaps). One run's row and document: the record route, not
    # GET /wsp/runs/{id} (which serves the document alone and stays exempt below), so one call
    # answers both; the tool drops RUN_READ_WITHHELD at any depth.
    "forge_wsp_get_run": (
        "GET",
        "/wsp/runs/wsp_0123456789ab/record",
        {"run_id": "wsp_0123456789ab"},
        {},
        "read",
    ),
    # A bounded page of the transcript: the tool always sends limit and max_bytes.
    "forge_wsp_get_transcript": (
        "GET",
        "/wsp/runs/wsp_0123456789ab/transcript",
        {"run_id": "wsp_0123456789ab", "offset": 40, "limit": 10, "max_bytes": 4096},
        {"offset": 40, "limit": 10, "max_bytes": 4096},
        "read",
    ),
    # The gateway's reservation and usage rows; absent cursors are not sent.
    "forge_wsp_get_run_ledger": (
        "GET",
        "/wsp/runs/wsp_0123456789ab/ledger",
        {"run_id": "wsp_0123456789ab", "after_seq": 3, "limit": 50},
        {"after_seq": 3, "after_reservation_id": None, "limit": 50},
        "read",
    ),
    # A replay: no LLM, no gateway, no token, no GPU (PF-13), so ungated, class write.
    "forge_wsp_replay_run": (
        "POST",
        "/wsp/runs/wsp_0123456789ab/replay",
        {"run_id": "wsp_0123456789ab"},
        {"json_body": None},
        "write",
    ),
    # 016 FTASKS 30.8: the re-verdict's preview and list are reads; the record is gated
    # (wsp_reverdict) when the value moves, and the gate fails closed for a run it cannot read.
    "forge_wsp_preview_reverdict": (
        "GET",
        "/wsp/runs/wsp_0123456789ab/reverdict",
        {"run_id": "wsp_0123456789ab"},
        {},
        "read",
    ),
    "forge_wsp_list_reverdicts": (
        "GET",
        "/wsp/runs/wsp_0123456789ab/reverdicts",
        {"run_id": "wsp_0123456789ab"},
        {},
        "read",
    ),
    "forge_wsp_record_reverdict": (
        "POST",
        "/wsp/runs/wsp_0123456789ab/reverdicts",
        {"run_id": "wsp_0123456789ab"},
        {"json_body": None},
        "reverdict",
    ),
    # 2026-11-26: a dry run of forge_wsp_start_run's body (the same body, sent as it is), which
    # freezes it and files nothing: class plan, ungated; its route is in READ_ONLY_ROUTES.
    "forge_wsp_validate_run": (
        "POST",
        "/wsp/runs/validate",
        {"body": _WSP_START},
        {"json_body": _WSP_START},
        "plan",
    ),
    # ENH-014 PW4 (FTDD 022 §4.1): cancel, rerun and inspect, class 4 (no gate, PW4-D5). Cancel
    # sends no body; the rerun sends exactly {support_set: {kind}}; inspect keeps the served bytes
    # (raw) so it can carry X-Content-SHA256, and sends cosine_with only when given.
    "forge_wsp_cancel_run": (
        "POST",
        "/wsp/runs/wsp_0123456789ab/cancel",
        {"run_id": "wsp_0123456789ab"},
        {"json_body": None},
        "write",
    ),
    "forge_wsp_rerun_program": (
        "POST",
        f"/wsp/programs/{'e' * 64}/rerun",
        {"program_sha256": "e" * 64, "support_kind": "practice"},
        {"json_body": {"support_set": {"kind": "practice"}}},
        "write",
    ),
    # 2026-12-26: a hand-written program's submission is a WSP run's start (gated wsp_session);
    # the re-score stores a new verdict row (a write, ungated like evaluate); the list is a read.
    "forge_wsp_submit_program": (
        "POST",
        "/wsp/submissions",
        {"like_run_id": "wsp_0123456789ab", "program": "x = 1\n", "support_kind": "practice"},
        {
            "json_body": {
                "like_run_id": "wsp_0123456789ab",
                "program": "x = 1\n",
                "support_set": {"kind": "practice"},
            }
        },
        "wsp",
    ),
    "forge_wsp_rescore_candidate": (
        "POST",
        "/wsp/candidates/wspc_0123456789ab/rescore",
        {"candidate_id": "wspc_0123456789ab", "min_gain_pp": 1.0, "B": 500},
        {"json_body": {"min_gain_pp": 1.0, "B": 500}},
        "write",
    ),
    "forge_wsp_list_rescores": (
        "GET",
        "/wsp/candidates/wspc_0123456789ab/rescores",
        {"candidate_id": "wspc_0123456789ab"},
        {},
        "read",
    ),
    "forge_wsp_get_rescore": (
        "GET",
        "/wsp/rescore-jobs/wsprj_0123456789abcdef",
        {"job_id": "wsprj_0123456789abcdef"},
        {},
        "read",
    ),
    "forge_wsp_cancel_rescore": (
        "POST",
        "/wsp/rescore-jobs/wsprj_0123456789abcdef/cancel",
        {"job_id": "wsprj_0123456789abcdef"},
        {"json_body": None},
        "write",
    ),
    "forge_wsp_inspect_weights": (
        "POST",
        "/wsp/weight-ops/inspect",
        {"bundle_sha256": "b" * 64, "cosine_with": ["W_enc"]},
        {"json_body": {"bundle_sha256": "b" * 64, "cosine_with": ["W_enc"]}, "raw": True},
        "read",
    ),
}


# ---- ENH-014 PW4 (FTDD 022 §4.2, §4.4): a tool that makes a SEQUENCE of calls ----------------

#: Two stored patches, as the patch routes serve them: ``patch.json`` names the sha256 of its
#: ``edit.npz``, which the patch tool checks on what it received.
PATCH_NPZ = {"wspc_0000000000a1": b"npz-bytes-of-a1", "wspc_0000000000a2": b"npz-bytes-of-a2"}


def _patch_json(candidate_id: str) -> bytes:
    import hashlib
    import json

    from tests.support.answer_examples import example_answer

    # The route's own example manifest (train PW4 review: a hand-made one was off the contract,
    # and nothing checked the bytes), naming this candidate's arrays.
    manifest = dict(example_answer("GET /api/v1/wsp/candidates/{candidate_id}/patch/{name}", "200"))
    manifest["arrays_sha256"] = hashlib.sha256(PATCH_NPZ[candidate_id]).hexdigest()
    return json.dumps(manifest).encode()


def _step(candidate_id: str, parent: dict[str, Any], patch_sha256: str) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "run_id": "wsp_0123456789ab",
        "parent": parent,
        "patch_sha256": patch_sha256,
        "provider": "miwsp_engine",
        "provider_version": "1",
        "transcript_sha256": None,
        "verdict": None,
    }


def _lineage(candidate_id: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
    return {"candidate_id": candidate_id, "bundle_sha256": "b" * 64, "steps": steps}


def _sent_patch(candidate_id: str) -> dict[str, str]:
    import base64

    return {
        "patch_json": _patch_json(candidate_id).decode(),
        "edit_npz_base64": base64.b64encode(PATCH_NPZ[candidate_id]).decode(),
    }


_FIRST = _step("wspc_0000000000a1", {"kind": "bundle", "ref": "b" * 64}, "1" * 64)
_SECOND = _step("wspc_0000000000a2", {"kind": "candidate", "ref": "wspc_0000000000a1"}, "2" * 64)
_NPZ_BUDGET = 32 << 20  # mcp_server.tools.wsp.PATCH_TOOL_BYTES_MAX: both files share it
_JSON_BOUND = 4 << 20  # mcp_server.tools.wsp.PATCH_JSON_BYTES_MAX


def _files(candidate_id: str, budget: int) -> list[tuple[str, str, dict[str, Any]]]:
    """One patch's two reads with ``budget`` left: ``patch.json`` at most the route's bound and
    what is left, then ``edit.npz`` at most what is left after it (train PW4 review)."""
    base = f"/wsp/candidates/{candidate_id}/patch"
    return [
        ("GET", f"{base}/patch.json", {"max_bytes": min(_JSON_BOUND, budget)}),
        ("GET", f"{base}/edit.npz", {"max_bytes": budget - len(_patch_json(candidate_id))}),
    ]


def _held(candidate_id: str) -> int:
    """What one patch's two files take from the budget."""
    return len(_patch_json(candidate_id)) + len(PATCH_NPZ[candidate_id])


def _scripted_files(*candidate_ids: str) -> dict[tuple[str, str], Any]:
    out: dict[tuple[str, str], Any] = {}
    for cid in candidate_ids:
        out[("GET", f"/wsp/candidates/{cid}/patch/patch.json")] = _patch_json(cid)
        out[("GET", f"/wsp/candidates/{cid}/patch/edit.npz")] = PATCH_NPZ[cid]
    return out


#: ``ledger key -> (tool, arguments, scripted answers by (method, path), the EXACT calls, class)``.
#: The caller harness requires the recorded calls to equal the list: order, count and payload.
#: The POST answers are the routes' example answers (checked against the contract).
EXPECTED_SEQUENCES: dict[
    str,
    tuple[
        str,
        dict[str, Any],
        dict[tuple[str, str], Any],
        list[tuple[str, str, dict[str, Any]]],
        str,
    ],
] = {
    # Verify: the lineage, the candidate's own two files, one POST with its one patch.
    "forge_wsp_patch": (
        "forge_wsp_patch",
        {"action": "verify", "candidate_id": "wspc_0000000000a1"},
        {
            ("GET", "/wsp/candidates/wspc_0000000000a1/lineage"): _lineage(
                "wspc_0000000000a1", [_FIRST]
            ),
            **_scripted_files("wspc_0000000000a1"),
        },
        [
            ("GET", "/wsp/candidates/wspc_0000000000a1/lineage", {}),
            *_files("wspc_0000000000a1", _NPZ_BUDGET),
            (
                "POST",
                "/wsp/patches/verify",
                {
                    "json_body": {
                        "bundle_sha256": "b" * 64,
                        "patch": _sent_patch("wspc_0000000000a1"),
                    }
                },
            ),
        ],
        "read",
    ),
    # Stack: the lineage, then each patch's two files IN LINEAGE ORDER (bundle first), the npz
    # budget shrinking by what each held, and one POST with the patches in that order.
    "forge_wsp_patch#stack": (
        "forge_wsp_patch",
        {"action": "stack", "candidate_id": "wspc_0000000000a2"},
        {
            ("GET", "/wsp/candidates/wspc_0000000000a2/lineage"): _lineage(
                "wspc_0000000000a2", [_FIRST, _SECOND]
            ),
            **_scripted_files("wspc_0000000000a1", "wspc_0000000000a2"),
        },
        [
            ("GET", "/wsp/candidates/wspc_0000000000a2/lineage", {}),
            *_files("wspc_0000000000a1", _NPZ_BUDGET),
            *_files("wspc_0000000000a2", _NPZ_BUDGET - _held("wspc_0000000000a1")),
            (
                "POST",
                "/wsp/patches/stack",
                {
                    "json_body": {
                        "bundle_sha256": "b" * 64,
                        "patches": [
                            _sent_patch("wspc_0000000000a1"),
                            _sent_patch("wspc_0000000000a2"),
                        ],
                    }
                },
            ),
        ],
        "read",
    ),
    # ENH014-PW4-G2G3: one family tool for the two single-item purges (D17), gated on purge;
    # one key per route. The optional reason is the route's body.
    "forge_purge": (
        "forge_purge",
        {"kind": "run", "item_id": "run-1", "reason": "tidy"},
        {},
        [("POST", "/runs/run-1/purge", {"json_body": {"reason": "tidy"}})],
        "purge",
    ),
    "forge_purge#part": (
        "forge_purge",
        {"kind": "part", "item_id": "part-1"},
        {},
        [("POST", "/parts/part-1/purge", {"json_body": None})],
        "purge",
    ),
}


def sequence_tool(key: str) -> str:
    """The registered tool a ledger key names (``forge_wsp_patch#stack`` -> ``forge_wsp_patch``)."""
    return key.split("#", 1)[0]


def ledger_calls(tool: str) -> list[tuple[str, str, dict[str, Any]]]:
    """EVERY call the ledger documents for a registered tool: its one ``EXPECTED_CALLS`` row, or
    the calls of each of its ``EXPECTED_SEQUENCES`` rows, in order (ENH-014 PW4)."""
    if tool in EXPECTED_CALLS:
        method, path, _arguments, payload, _class = EXPECTED_CALLS[tool]
        return [(method, path, payload)]
    out: list[tuple[str, str, dict[str, Any]]] = []
    for name, _arguments, _script, calls, _class in EXPECTED_SEQUENCES.values():
        if name == tool:
            out.extend(calls)
    return out


def ledger_class(tool: str) -> str:
    """A registered tool's approval class, from either map."""
    if tool in EXPECTED_CALLS:
        return EXPECTED_CALLS[tool][4]
    classes = {row[4] for row in EXPECTED_SEQUENCES.values() if row[0] == tool}
    assert len(classes) == 1, f"{tool}: one class across its sequences, got {classes}"
    return classes.pop()


def ledger_tools() -> set[str]:
    """Every registered tool the ledger documents a call for."""
    return set(EXPECTED_CALLS) | {row[0] for row in EXPECTED_SEQUENCES.values()}


#: A registered tool that makes no backend call, with the reason.
CALLER_ASSERTION_EXEMPT: dict[str, str] = {
    "forge_howto": "Guidance served by the MCP server itself; it makes no request to the backend.",
}

#: (METHOD, normalised template) -> why no tool calls this SERVED route.
#: The exemption reason the operator gave for every purge route (2026-10-20).
PURGE_EXEMPT_REASON = "operator-only permanent delete"

ROUTE_EXEMPT: dict[tuple[str, str], str] = {
    # ENH-014 PW0 FR-19 (2026-11-30): this map holds READ routes only. Every write route's reason
    # moved to the parity guard's code-backed records (tests/support/parity/records.py: the
    # approvals, the purges and the endpoint PATCH and DELETE as OPERATOR_ONLY; bundle import
    # and the candidate evaluate as INTERNAL) or to its baseline (tests/support/parity/
    # baseline.json). The WSP cancel, rerun, inspect, verify and stack have tools since ENH-014
    # PW4.
    # tests/unit/parity/test_ui_mcp_parity.py fails if a write route comes back here.
    # Purge (operator decision 2026-10-20): the purge log is the operator's read.
    ("GET", "/api/v1/purges"): PURGE_EXEMPT_REASON,
    # Feature 023 (ENH-015 BR-10, FR-17): the MCP authorization server, which MCP clients and the
    # MCP pod call, and Connected clients, which is the operator's. No tool may reach them.
    ("GET", "/.well-known/oauth-authorization-server"): "OAuth metadata an MCP client reads",
    ("GET", "/authorize"): "an MCP client's browser asks the operator to approve it",
    ("GET", "/authorize/status"): "the waiting page's poll",
    ("GET", "/internal/mcp-auth/legacy"): "the MCP pod's /health reads the legacy-token counts",
    ("GET", "/api/v1/mcp-clients"): "Connected clients are the operator's (ENH-015 FR-17)",
    # Feature 016 (WSP): the TEMPORARY rows (R3A-4, PF-58) closed 2026-12-21, when the route audit
    # gave each read its tool. One stays, for a reason: the run document alone, which
    # forge_wsp_get_run serves inside its record (``/wsp/runs/{}/record`` = the row + this
    # document), so a second tool would answer a subset of the first.
    ("GET", "/api/v1/wsp/runs/{}"): (
        "Served whole inside forge_wsp_get_run's /wsp/runs/{}/record (the row and this document)."
    ),
    # Feature 016 phase 2: PERMANENT rows (FTDD §5.2). Binary downloads miWorkbench fetches over
    # REST (its get_patch, R1B-X8, and the P23 reload comparison); a tool would carry raw bytes.
    **dict.fromkeys(
        (
            ("GET", "/api/v1/wsp/candidates/{}/tensors"),
            ("GET", "/api/v1/wsp/candidates/{}/verdict/scores"),
        ),
        "Binary download (safetensors, float32 scores) read by miWorkbench over REST; no tool "
        "carries raw bytes (FTDD §5.2). The patch files left this list in ENH-014 PW4: "
        "forge_wsp_patch reads them inside the MCP server and never returns them.",
    ),
}

#: READ routes no mounted UI call reaches, each with its reason (2026-12-21, the route audit after
#: the bundle-import gap). The UI side of every WRITE route is the parity guard's
#: (``tests/support/parity``); ``tests/unit/parity/test_every_read_route_has_both_surfaces.py``
#: holds every served READ route to a mounted UI call or a row here, and to a deployed tool or a
#: ``ROUTE_EXEMPT`` row. Only shrinks; a row whose route gains a UI caller is stale (red).
UI_READ_EXEMPT: dict[tuple[str, str], str] = {
    ("GET", "/.well-known/oauth-authorization-server"): "OAuth metadata an MCP client reads",
    ("GET", "/authorize"): "an MCP client's browser asks the operator to approve it (server page)",
    ("GET", "/authorize/status"): "the server-rendered waiting page's poll, not the web UI's",
    ("GET", "/internal/mcp-auth/legacy"): "the MCP pod's /health reads the legacy-token counts",
    ("GET", "/api/v1/wsp/candidates/{}/tensors"): (
        "Binary safetensors miWorkbench downloads to import a candidate; the UI shows the "
        "candidate through /wsp/candidates/{} and its patch through forge_wsp_patch's routes."
    ),
    ("GET", "/api/v1/wsp/candidates/{}/verdict/scores"): (
        "Binary float32 scores miWorkbench reads for the reload comparison; the UI shows the "
        "verdict's figures through /wsp/candidates/{}/verdict."
    ),
}


#: Served paths the OpenAPI document does not list, with the reason no tool calls them.
NOT_IN_SCHEMA: dict[str, str] = {
    "/api/openapi.json": "The schema document itself; served for proxies, not a capability.",
    "/api/docs": "Swagger UI, human-facing.",
    "/docs/oauth2-redirect": "Swagger helper; FastAPI default, no capability.",
    "/socket.io": "Live push; tools poll the run record instead (ADR-007, ADR-013).",
}

#: 83 tools, as FTDD section 5.2 counts them, plus the four archive tools (operator 2026-10-20),
#: plus the two tokenizer reads and the settings history (013 G3, 2026-10-20) = 90; plus
#: forge_wsp_start_run (feature 016, phase 1) = 91; plus forge_wsp_test_endpoint_protocol (feature
#: 018, FR-018.19) = 92; plus forge_wsp_register_endpoint (2026-11-20) = 93; plus forge_wsp_get_pool
#: (feature 019 P3) = 94; plus forge_wsp_list_endpoints (2026-11-25) = 95; plus forge_wsp_get_run,
#: forge_wsp_get_transcript, forge_wsp_get_run_ledger and forge_wsp_replay_run (2026-11-26) = 99;
#: plus forge_wsp_validate_run (2026-11-26) = 100; plus forge_wsp_list_heldout_uses (2026-11-27)
#: = 101; plus forge_wsp_cancel_run, forge_wsp_rerun_program, forge_wsp_inspect_weights and
#: forge_wsp_patch (ENH-014 PW4, 2026-11-30) = 105. The total read 106 before 024; plus
#: forge_jlens_impact (024 FR-024.9) = 107; plus forge_list_rerun_candidates (028 FR-028.29) = 108;
#: plus forge_list_thresholds (028 FR-028.20) = 109; plus forge_get_watchlist_scores (027
#: FR-027.12) = 110; plus four fold tools (026 FTASKS 5.3) = 114; plus
#: forge_fold_equivalence_phase (026 FTASKS 4.1) = 115; plus the three re-verdict tools (016
#: FTASKS 30.8) = 118; plus forge_wsp_import_bundle and eleven WSP reads (the route audit,
#: 2026-12-21) = 130.
LEDGER_TOOL_TOTAL = 141  # 024 11.2: save base; 2026-12-24: forge_reindex + two HF token tools;
# 2026-12-25: forge_get_save_base_job + forge_list_save_base_jobs; 2026-12-26:
# forge_wsp_submit_program, forge_wsp_rescore_candidate, forge_wsp_list_rescores; then
# forge_wsp_get_rescore (the re-score queued as a job); 2026-12-27: forge_wsp_cancel_rescore

#: The ``POST`` routes a READ-ONLY tool calls (017 FR-017.14). A read-only tool's recorded calls
#: are ``GET`` or one of these, and each of these is proved to write nothing by
#: ``tests/integration/test_read_only_routes_write_nothing.py`` (row counts of every table, a
#: listing of every artifact root and of ``HF_HOME``, no Celery task sent). ``forge_validate_run``
#: and ``forge_estimate_budget`` are not here: a Hub source fills the Hub cache, so they are
#: writes (017-D26). A route that turns out to write moves its tool to write, recorded.
READ_ONLY_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("POST", "/api/v1/signal-sources/preflight"),  # forge_preflight_signal_source
        ("POST", "/api/v1/parts/validate"),  # forge_validate_part
        ("POST", "/api/v1/runs/{}/checkpoints/{}/branch"),  # forge_plan_branch (a plan)
        ("POST", "/api/v1/runs/{}/continue"),  # forge_plan_continue (submit: false)
        ("POST", "/api/v1/pack-drafts/{}/samples/{}"),  # forge_sample_slot
        ("POST", "/api/v1/runs/{}/checkpoints/{}/verify"),  # forge_verify_checkpoint
        ("POST", "/api/v1/wsp/runs/validate"),  # forge_wsp_validate_run (2026-11-26)
        # ENH-014 PW4-D5: the two weight tools' POSTs compute and write nothing.
        ("POST", "/api/v1/wsp/weight-ops/inspect"),  # forge_wsp_inspect_weights
        ("POST", "/api/v1/wsp/patches/verify"),  # forge_wsp_patch (verify)
        ("POST", "/api/v1/wsp/patches/stack"),  # forge_wsp_patch (stack)
    }
)
