"""G9: a tool classed gpu/attach/delete/config reaches a route that WAITS  (FR-012.21; MR-14).

G5 starts from the routes; this starts from the tools - so a new tool pointing a GPU action at
an ungated route fails here even when the route list never changed. The class comes from the
ledger's column; what the route does with the tool's call comes from the LIVE gate's own
decision function, given the payload the tool actually sends (``mcp_gate_probe``). Neither
side is a hand list inside this test.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from tests.support.mcp_gate_probe import decision, decision_for_call
from tests.support.mcp_ledger import (
    CLASS_ACTION,
    EXPECTED_CALLS,
    EXPECTED_SEQUENCES,
    GATED_CLASSES,
)

GATED = sorted(tool for tool, entry in EXPECTED_CALLS.items() if entry[4] in GATED_CLASSES)
UNGATED = sorted(tool for tool, entry in EXPECTED_CALLS.items() if entry[4] not in GATED_CLASSES)


def test_the_ledger_classes_eleven_tools_as_waiting_for_the_operator() -> None:
    # Ten, plus forge_wsp_start_run (feature 016, phase 1), plus
    # forge_wsp_test_endpoint_protocol (feature 018; it waits for an external endpoint only), plus
    # forge_wsp_register_endpoint (2026-11-20; an agent's local endpoint proposal always waits).
    # 024 11.2: plus forge_save_base_checkpoint.
    # 2026-12-24: plus forge_reindex.
    # 2026-12-26: plus forge_wsp_submit_program (wsp_session, as forge_wsp_start_run).
    assert len(GATED) == 18, GATED  # 026: plus forge_request_fold; 016 30.8: record_reverdict
    # 73 tools run at once (FTDD section 1): these 72 call a route, `forge_howto` calls none.
    # Plus the four archive tools (operator 2026-10-20): non-deleting writes, ungated (D9).
    # Plus the two tokenizer reads for a create run (2026-10-20): reads, ungated.
    # Plus forge_wsp_get_pool (feature 019 P3): a read, ungated.
    # Plus forge_wsp_list_endpoints (2026-11-25): a read, ungated.
    # Plus forge_wsp_get_run, _get_transcript, _get_run_ledger (reads) and forge_wsp_replay_run
    # (a write with no LLM, gateway or GPU, PF-13) on 2026-11-26, and forge_wsp_validate_run (a dry
    # run of a start body): ungated. Plus forge_wsp_list_heldout_uses (2026-11-27): a read.
    # Plus forge_wsp_cancel_run, forge_wsp_rerun_program and forge_wsp_inspect_weights (ENH-014
    # PW4-D5, class 4); forge_wsp_patch is a sequence (test below). Plus forge_jlens_impact
    # (024 FR-024.9): a read. Plus forge_list_rerun_candidates (028 FR-028.29): a read.
    # Plus forge_list_thresholds (028 FR-028.20): a read. Plus forge_get_watchlist_scores (027
    # FR-027.12): a read.
    # Plus forge_plan_fold, forge_list_folds, forge_get_fold (026 FTASKS 5.3).
    # Plus the two HF token tools (2026-12-24): a status read and a test; neither sets a token.
    # 2026-12-25: two save-base job reads; 016 30.8: two reads; 2026-12-21: import + 11 WSP reads
    # 2026-12-26: forge_wsp_rescore_candidate (a write) and forge_wsp_list_rescores (a read).
    # 2026-12-26: forge_wsp_get_rescore (a read of a queued re-score job).
    # 2026-12-27: forge_wsp_cancel_rescore (stopping is the safe direction, as cancel_run).
    assert len(UNGATED) == 120


@pytest.mark.parametrize("tool", GATED)
def test_a_gpu_attach_delete_or_config_tool_waits(tool: str) -> None:
    route, action = decision(tool)
    klass = EXPECTED_CALLS[tool][4]
    assert action is not None, (
        f"{tool} is classed {klass} but {sorted(route.methods)} {route.path} runs at once for "
        f"its call: an agent would start this without the operator."
    )
    assert action == CLASS_ACTION[klass], (tool, klass, action)


def _attach(recorded: dict[str, Any], tool: str) -> dict[str, Any]:
    """The same call, asking to attach to miLLM."""
    body = copy.deepcopy(recorded["json_body"])
    if tool == "forge_submit_run":
        body["mode"] = "attach"
        body.pop("path", None)
    elif tool == "forge_define_run":
        body["model_source"] = {"mode": "attach"}
    else:  # forge_create_chain: stage 0 only may attach
        body["stages"][0]["definition"]["model_source"] = {"mode": "attach"}
    return {**recorded, "json_body": body}


@pytest.mark.parametrize(
    "tool", sorted(t for t in GATED if EXPECTED_CALLS[t][4] == "gpu_or_attach")
)
def test_the_same_call_attaching_to_millm_escalates(tool: str) -> None:
    _route, action = decision(tool, recorded=_attach(EXPECTED_CALLS[tool][3], tool))
    assert action == "hotupdate_attach", (tool, action)


@pytest.mark.parametrize("tool", UNGATED)
def test_a_read_plan_or_write_tool_runs_at_once(tool: str) -> None:
    route, action = decision(tool)
    assert action is None, (
        f"{tool} is classed {EXPECTED_CALLS[tool][4]} but its call to {route.path} waits for "
        f"{action}: either the class or the gate is wrong."
    )


@pytest.mark.parametrize("key", sorted(EXPECTED_SEQUENCES))
def test_every_call_of_a_sequence_tool_waits_exactly_as_its_class_says(key: str) -> None:
    """ENH-014 PW4-D5: forge_wsp_patch is class 4, so none of its calls may wait. The train PW4
    review's forge_purge (ENH014-PW4-G2G3) is class purge, so every call of it must wait for
    exactly that action."""
    tool, _arguments, _script, calls, klass = EXPECTED_SEQUENCES[key]
    expected = CLASS_ACTION[klass] if klass in GATED_CLASSES else None
    for method, path, recorded in calls:
        route, action = decision_for_call(tool, method, path, recorded)
        assert action == expected, (key, route.path, action, expected)


def test_the_gated_sequence_tools_are_the_purge_tool() -> None:
    gated = sorted({row[0] for row in EXPECTED_SEQUENCES.values() if row[4] in GATED_CLASSES})
    assert gated == ["forge_purge"], gated


def test_a_gpu_rescore_is_ungated_by_the_operators_decision_2026_12_26() -> None:
    """Operator decision, 2026-12-26: a re-score that measures on the GPU needs NO approval (its
    card is leased like a training run's, and a held card refuses wsp_rescore_gpu_busy instead).
    So the re-score, its cancel and the evaluate route stay ungated."""
    for tool in ("forge_wsp_rescore_candidate", "forge_wsp_cancel_rescore"):
        assert EXPECTED_CALLS[tool][4] not in GATED_CLASSES, tool
        assert tool in UNGATED
