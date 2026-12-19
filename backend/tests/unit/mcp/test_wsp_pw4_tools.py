"""ENH-014 PW4 (FTDD 022 §4): the four WSP tools' behaviour beyond their one documented sequence.

The caller harness (``test_caller_harness.py``) holds each tool's exact calls; this file holds the
refusals that must send nothing, the order and bound of the patch tool's reads, what its answer
withholds, and the inspect tool's digest check. Every call runs through the registered tool on the
real server's argument validation (``build_harness`` registers every category).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from typing import Any

import pytest
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from mcp_server.client import RawAnswer
from mcp_server.tools import wsp as wsp_tools
from tests.support.mcp_harness import build_harness, call_tool
from tests.support.mcp_ledger import EXPECTED_SEQUENCES, PATCH_NPZ, _lineage, _step


def _raises(mcp: Any, tool: str, arguments: dict[str, Any]) -> str:
    with pytest.raises(ToolError) as caught:
        asyncio.run(mcp._tool_manager.call_tool(tool, arguments, Context(mcp_server=mcp)))
    return str(caught.value)


def test_the_mcp_literals_equal_the_routes_bounds() -> None:
    from api.v1.endpoints import wsp_ops

    assert wsp_tools.PATCH_MAX_STACK == wsp_ops.MAX_STACK
    assert wsp_tools.PATCH_JSON_BYTES_MAX == wsp_ops.MAX_PATCH_JSON_BYTES
    # Inside the MCP pod's 512 MiB with the base64 copy and the body (FTDD 022 §4.3): both files
    # share the budget (train PW4 review measured about 150 MiB of growth at it), and the bound
    # of one patch.json is inside it.
    assert wsp_tools.PATCH_TOOL_BYTES_MAX * 4 <= 512 << 20
    assert wsp_tools.PATCH_JSON_BYTES_MAX <= wsp_tools.PATCH_TOOL_BYTES_MAX


def test_the_candidate_pattern_is_the_id_the_backend_makes() -> None:
    import re

    from wsp.runs import new_candidate_id

    assert re.fullmatch(wsp_tools.CANDIDATE_ID_PATTERN, new_candidate_id())


# ---- forge_wsp_rerun_program -----------------------------------------------------------------


def test_a_support_kind_outside_the_two_is_refused_before_anything_is_sent() -> None:
    mcp, client = build_harness()
    text = _raises(
        mcp, "forge_wsp_rerun_program", {"program_sha256": "e" * 64, "support_kind": "eval"}
    )
    assert "support_kind" in text
    assert client.calls == []


@pytest.mark.parametrize("kind", ["practice", "practice_train"])
def test_the_rerun_sends_the_support_kind_it_was_given(kind: str) -> None:
    """Train PW4 review, control M6: the ledger's documented call names ``practice`` only, so a
    tool that hard-coded it survived. Both kinds, one POST each, with exactly that body."""
    mcp, client = build_harness()
    call_tool(mcp, "forge_wsp_rerun_program", {"program_sha256": "e" * 64, "support_kind": kind})
    assert client.calls == [
        ("POST", f"/wsp/programs/{'e' * 64}/rerun", {"json_body": {"support_set": {"kind": kind}}})
    ]


# ---- forge_wsp_inspect_weights ---------------------------------------------------------------


def test_inspect_sends_no_cosine_with_unless_given_and_carries_the_served_digest() -> None:
    mcp, client = build_harness()
    answer = call_tool(mcp, "forge_wsp_inspect_weights", {"bundle_sha256": "b" * 64})
    assert client.calls == [
        ("POST", "/wsp/weight-ops/inspect", {"json_body": {"bundle_sha256": "b" * 64}, "raw": True})
    ]
    structured = answer[1] if isinstance(answer, tuple) else answer
    assert isinstance(structured, dict) and len(structured["content_sha256"]) == 64


def test_inspect_refuses_a_report_that_does_not_hash_to_its_header() -> None:
    from tests.support.answer_examples import example_answer

    mcp, client = build_harness()
    content = json.dumps(example_answer("POST /api/v1/wsp/weight-ops/inspect", "200")).encode()
    client.script[("POST", "/wsp/weight-ops/inspect")] = RawAnswer(
        200, {"x-content-sha256": "0" * 64}, content
    )
    text = _raises(mcp, "forge_wsp_inspect_weights", {"bundle_sha256": "b" * 64})
    assert "content_digest_mismatch" in text


# ---- forge_wsp_patch -------------------------------------------------------------------------


def _patch_harness(key: str) -> tuple[Any, Any, dict[str, Any]]:
    _tool, arguments, script, _calls, _class = EXPECTED_SEQUENCES[key]
    mcp, client = build_harness()
    client.script = dict(script)
    return mcp, client, dict(arguments)


def _structured(answer: Any) -> dict[str, Any]:
    if isinstance(answer, tuple):
        answer = answer[1]
    assert isinstance(answer, dict), answer
    return answer


def test_the_stack_answer_withholds_the_patch_and_names_what_was_sent_in_order() -> None:
    mcp, client, arguments = _patch_harness("forge_wsp_patch#stack")
    answer = _structured(call_tool(mcp, "forge_wsp_patch", arguments))
    assert not set(answer) & {"patch", "patch_json", "edit_npz_base64"}
    assert answer["patches"] == ["1" * 64, "2" * 64]  # lineage order, bundle first
    assert (answer["candidate_id"], answer["action"]) == ("wspc_0000000000a2", "stack")
    sent = client.calls[-1][2]["json_body"]["patches"]
    assert [base64.b64decode(p["edit_npz_base64"]) for p in sent] == [
        PATCH_NPZ["wspc_0000000000a1"],
        PATCH_NPZ["wspc_0000000000a2"],
    ]
    assert "patch" not in json.dumps(answer).replace('"patches"', "")


def test_verify_refuses_a_chained_candidate_before_any_patch_is_read() -> None:
    mcp, client, _ = _patch_harness("forge_wsp_patch#stack")
    text = _raises(
        mcp, "forge_wsp_patch", {"action": "verify", "candidate_id": "wspc_0000000000a2"}
    )
    assert "wsp_patch_chained" in text
    assert [c[1] for c in client.calls] == ["/wsp/candidates/wspc_0000000000a2/lineage"]


def test_a_stack_of_one_patch_is_refused_before_any_patch_is_read() -> None:
    mcp, client, _ = _patch_harness("forge_wsp_patch")
    text = _raises(mcp, "forge_wsp_patch", {"action": "stack", "candidate_id": "wspc_0000000000a1"})
    assert "wsp_stack_single" in text
    assert len(client.calls) == 1


def test_a_lineage_of_33_is_refused_before_any_patch_is_read() -> None:
    mcp, client = build_harness()
    steps = [
        _step(f"wspc_{i:012x}", {"kind": "candidate" if i else "bundle", "ref": "x"}, f"{i:064x}")
        for i in range(33)
    ]
    client.script[("GET", "/wsp/candidates/wspc_000000000020/lineage")] = _lineage(
        "wspc_000000000020", steps
    )
    text = _raises(mcp, "forge_wsp_patch", {"action": "stack", "candidate_id": "wspc_000000000020"})
    assert "wsp_stack_too_long" in text
    assert len(client.calls) == 1


def test_an_npz_that_does_not_match_its_patch_json_is_never_sent() -> None:
    mcp, client, arguments = _patch_harness("forge_wsp_patch")
    client.script[("GET", "/wsp/candidates/wspc_0000000000a1/patch/edit.npz")] = b"other bytes"
    text = _raises(mcp, "forge_wsp_patch", arguments)
    assert "content_digest_mismatch" in text
    assert all(method == "GET" for method, _path, _kw in client.calls)


def test_the_budget_is_shared_by_both_files_across_the_whole_stack() -> None:
    """Each read's bound is what the reads before it left, ``patch.json`` included (train PW4
    review: the budget first covered ``edit.npz`` only), so the call can never hold more than
    PATCH_TOOL_BYTES_MAX of patch files, however the lineage is split."""
    mcp, client, arguments = _patch_harness("forge_wsp_patch#stack")
    call_tool(mcp, "forge_wsp_patch", arguments)
    bounds = [kw["max_bytes"] for _m, _path, kw in client.calls if "max_bytes" in kw]
    scripted = EXPECTED_SEQUENCES["forge_wsp_patch#stack"][2]
    sizes = [len(scripted[("GET", path)]) for _m, path, kw in client.calls if "max_bytes" in kw]
    left, expected = wsp_tools.PATCH_TOOL_BYTES_MAX, []
    for path_index, size in enumerate(sizes):
        is_json = path_index % 2 == 0
        expected.append(min(wsp_tools.PATCH_JSON_BYTES_MAX, left) if is_json else left)
        left -= size
    assert bounds == expected
    assert bounds[0] == wsp_tools.PATCH_JSON_BYTES_MAX


def test_patch_json_past_the_shared_budget_is_refused_through_the_real_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through the real ``ForgeClient`` (its streamed bound is what holds the memory): a stack
    whose ``patch.json`` files alone pass the budget is refused by name, and nothing is posted.
    Before the review fix each ``patch.json`` was bounded only by the route's 4 MiB, so 32 of
    them (128 MiB) plus 32 MiB of arrays grew the MCP process by 528 MiB, over its pod's 512."""
    import httpx
    from mcp.server.mcpserver import MCPServer

    from mcp_server.client import TOO_LARGE_FOR_TOOL, ForgeClient
    from mcp_server.config import MCPSettings
    from mcp_server.context import ToolContext
    from tests.support.mcp_harness import FakeGate

    cids = ["wspc_0000000000b1", "wspc_0000000000b2"]
    npz = {c: c.encode() for c in cids}

    def patch_json(cid: str) -> bytes:
        # The route's example manifest, padded with JSON whitespace past the budget.
        from tests.support.answer_examples import example_answer

        body = dict(example_answer("GET /api/v1/wsp/candidates/{candidate_id}/patch/{name}", "200"))
        body["arrays_sha256"] = hashlib.sha256(npz[cid]).hexdigest()
        return (json.dumps(body) + " " * 600).encode()

    # Room for the first patch's two files and half of the second's patch.json: the second
    # patch.json alone passes what is left.
    first = len(patch_json(cids[0])) + len(npz[cids[0]])
    monkeypatch.setattr(wsp_tools, "PATCH_TOOL_BYTES_MAX", first + len(patch_json(cids[1])) // 2)
    lineage = _lineage(
        cids[1],
        [
            _step(cids[0], {"kind": "bundle", "ref": "b" * 64}, "1" * 64),
            _step(cids[1], {"kind": "candidate", "ref": cids[0]}, "2" * 64),
        ],
    )
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        path = request.url.path
        if path.endswith("/lineage"):
            return httpx.Response(200, json=lineage)
        for cid in cids:
            if path.endswith(f"/{cid}/patch/patch.json"):
                return httpx.Response(200, content=patch_json(cid))
            if path.endswith(f"/{cid}/patch/edit.npz"):
                return httpx.Response(200, content=npz[cid])
        return httpx.Response(200, json={"no_change": True})

    client = ForgeClient("http://backend:8000", "agent:forge-mcp")
    client._http = httpx.AsyncClient(
        base_url="http://backend:8000/api/v1", transport=httpx.MockTransport(handler)
    )
    mcp = MCPServer("budget")
    ctx = ToolContext(settings=MCPSettings(auth_token="x" * 32), gate=FakeGate())  # type: ignore[arg-type]
    wsp_tools.register(mcp, client, ctx)
    text = _raises(mcp, "forge_wsp_patch", {"action": "stack", "candidate_id": cids[1]})
    assert TOO_LARGE_FOR_TOOL in text
    assert [m for m, _p in seen] == ["GET"] * 4  # lineage, a1's two files, b2's patch.json
    assert seen[-1][1].endswith(f"/{cids[1]}/patch/patch.json")


def test_a_file_past_the_bound_is_refused_by_name_and_nothing_is_posted() -> None:
    from mcp_server.client import TOO_LARGE_FOR_TOOL, ForgeError

    mcp, client, arguments = _patch_harness("forge_wsp_patch")
    client.script[("GET", "/wsp/candidates/wspc_0000000000a1/patch/edit.npz")] = ForgeError(
        0, TOO_LARGE_FOR_TOOL, "too large"
    )
    text = _raises(mcp, "forge_wsp_patch", arguments)
    assert TOO_LARGE_FOR_TOOL in text
    assert all(method == "GET" for method, _path, _kw in client.calls)


def test_the_npz_digest_the_tool_checks_is_the_one_patch_json_names() -> None:
    """The scripted files agree by construction; this proves the check reads arrays_sha256."""
    text = EXPECTED_SEQUENCES["forge_wsp_patch"][2][
        ("GET", "/wsp/candidates/wspc_0000000000a1/patch/patch.json")
    ]
    named = json.loads(text)["arrays_sha256"]
    assert named == hashlib.sha256(PATCH_NPZ["wspc_0000000000a1"]).hexdigest()
