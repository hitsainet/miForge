"""The UI/MCP parity guard (ENH-014 PW0; BRD-SUITE-PARITY-001 BR-1, BR-2, BR-3, BR-6).

Every write route the live app serves, and every request-body property of a PATCH or PUT route,
is reachable from a mounted UI call AND a deployed MCP tool, or a code-backed exemption
(``tests/support/parity/records.py``) or a baseline row (``baseline.json``) covers the missing side.
The computation is ``tests/support/parity/guard.py``; this file is its assertions:

- FR-20: the guard can see (each input shows known-true values first);
- FR-1: the routes equal the answers contract's, both ways;
- FR-4, D11, D15c: only tools on the DEPLOYED categories count;
- FR-5: no input is a miAssist path;
- FR-9, FR-10, FR-24: the two-side rule over routes and fields, with each failure kind named;
- FR-11, FR-15: the records are well formed and their decision sources resolve;
- FR-16, FR-18: the baseline only shrinks, and its end is asserted;
- FR-19: no write route is left in the old ``ROUTE_EXEMPT``.

The controls that BREAK the tree (a UI call deleted, a registration deleted, a refusal removed)
are recorded in the train's review record; the fixture tests below prove each failure kind fires.
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from typing import Any

import pytest

from tests.support.mcp_ledger import ROUTE_EXEMPT
from tests.support.parity import guard
from tests.support.parity.records import EXEMPTIONS, Exemption

#: The sealed origin (Q-C1 a). Changed only by ``parity_baseline.py --seal``, in one visible diff.
ORIGIN_SHA256 = "8ff6c61282cbb98e3a2dc878d37436f71e9fd1ed94528704f629e2674502f449"
ORIGIN_ROWS = 32

#: Mounted socket emits no backend handler takes. Empty, and it only shrinks. PW4-G1 (the run page
#: emitted ``join``, which nothing handles, so it never joined its run's room and polled at the
#: slower "connected" cadence) was fixed by the train PW4 review: ``useRunSocket`` emits
#: ``subscribe_run {run_id}`` and reports ``connected`` only on the server's confirmation
#: (``frontend/src/hooks/useRunSocket.test.tsx``).
KNOWN_UNHANDLED_EMITS: frozenset[str] = frozenset()

DEFINE = ("POST", "/api/v1/runs/define")


@pytest.fixture(scope="module")
def report() -> guard.Report:
    return guard.compute()


@pytest.fixture(scope="module")
def index() -> dict[str, Any]:
    return guard.ui_index()


def _fails(report: guard.Report) -> str:
    return "\n".join(report.failures())


# ----------------------------------------------------------------------------- FR-20, FR-1


def test_the_guard_can_see(index: dict[str, Any]) -> None:
    routes = guard.write_routes()
    assert len(routes) >= 50, f"cannot see: the live app serves only {len(routes)} write routes"
    assert DEFINE in routes, "cannot see: POST /api/v1/runs/define is not served"
    tools = guard.deployed_tools()
    assert "forge_define_run" in tools, "cannot see: the deployed registry has no forge_define_run"
    assert "forge_define_run" in guard.mcp_coverage().get(
        DEFINE, {}
    ), "cannot see: forge_define_run's ledger call does not reach POST /runs/define"
    ui, _ = guard.ui_coverage(index)
    assert ui.get(DEFINE), "cannot see: the UI index has no mounted call of POST /runs/define"
    assert len(index["calls"]) >= 40, "cannot see: the UI index lists fewer than 40 calls"


@pytest.mark.parametrize(
    "broken",
    [
        {"routes": set()},
        {"tools": set()},
        {"index": {"calls": [], "unresolved": [], "socket_emits": []}},
    ],
    ids=["no routes", "no registry", "no index"],
)
def test_an_empty_input_is_seen_as_empty(broken: dict[str, Any]) -> None:
    """FR-20's AC: an empty input never passes quietly (here: nothing present, or every entry a
    gap or a stale record), so the "can see" floors above are what keep the guard honest."""
    report = guard.compute(**broken)
    assert report.failures(), "an empty input produced no failure"


def test_the_write_routes_equal_the_answers_contract() -> None:
    served, contract = guard.write_routes(), guard.contract_write_routes()
    assert (
        served - contract == set()
    ), f"served write routes the contract lacks: {served - contract}"
    assert contract - served == set(), f"contract write routes nothing serves: {contract - served}"


# ----------------------------------------------------------------------------- FR-4, FR-5


def test_the_registry_is_the_deployed_one() -> None:
    from mcp_server.tools import CATEGORY_MODULES

    deployed = {c.strip() for c in guard.deployed_categories().split(",") if c.strip()}
    assert deployed <= set(CATEGORY_MODULES), deployed - set(CATEGORY_MODULES)
    from mcp_server.server import tool_names_declared

    declared = {
        name
        for category in deployed
        for module in CATEGORY_MODULES[category]
        for name in tool_names_declared(module)
    }
    assert set(guard.deployed_tools()) == declared


def test_dropping_a_category_makes_its_routes_gaps() -> None:
    """FR-4's AC (the BR-6 control, in-process): without the ``chains`` category, the routes only
    its tools covered are reported as MCP gaps."""
    from mcp_server.server import tool_names_declared
    from mcp_server.tools import CATEGORY_MODULES

    chains = {n for m in CATEGORY_MODULES["chains"] for n in tool_names_declared(m)}
    report = guard.compute(tools=set(guard.deployed_tools()) - chains)
    text = _fails(report)
    assert "gap: POST /api/v1/chains/{}/stop side mcp" in text, text[-2000:]


def test_no_input_is_a_miassist_path() -> None:
    """FR-5, D15b: miAssist never counts; the guard reads only miForge's own files."""
    for path in guard.INPUTS:
        assert guard.REPO in path.parents, path
        assert "miassist" not in str(path).lower(), path


# ----------------------------------------------------------------------------- FR-9, FR-10


def test_every_write_route_has_both_sides_or_a_covering_record(report: guard.Report) -> None:
    assert report.failures() == [], _fails(report)


def test_a_deleted_ui_call_is_a_ui_gap(index: dict[str, Any]) -> None:
    broken = copy.deepcopy(index)
    broken["calls"] = [c for c in broken["calls"] if (c["method"], c["path"]) != DEFINE]
    text = _fails(guard.compute(index=broken))
    assert "gap: POST /api/v1/runs/define side ui: no mounted UI call reaches it" in text
    assert "fix: (1) add the missing side" in text


def test_a_deleted_registration_is_an_mcp_gap() -> None:
    text = _fails(guard.compute(tools=set(guard.deployed_tools()) - {"forge_define_run"}))
    assert "gap: POST /api/v1/runs/define side mcp: no deployed tool's ledger call" in text


def test_a_new_route_with_neither_side_is_two_gaps() -> None:
    text = _fails(guard.compute(routes=guard.write_routes() | {("POST", "/api/v1/parity-dummy")}))
    assert "gap: POST /api/v1/parity-dummy side ui" in text
    assert "gap: POST /api/v1/parity-dummy side mcp" in text


def test_a_reason_only_exemption_is_refused() -> None:
    bare = Exemption("POST", "/api/v1/runs/define", None, "mcp", "INTERNAL", {}, "x" * 40, "test")
    text = _fails(guard.compute(records=[*EXEMPTIONS, bare]))
    assert "a reason alone is not an exemption" in text
    assert "contradiction: POST /api/v1/runs/define side mcp is present" in text


def test_a_record_for_a_present_side_is_a_contradiction() -> None:
    row = guard.Row("POST", "/api/v1/runs/define", None, "ui", "PW4", "test")
    text = _fails(guard.compute(rows=[*guard.baseline_rows(), row]))
    assert "contradiction: POST /api/v1/runs/define side ui is present, yet baseline row" in text


def test_a_record_for_no_route_is_stale() -> None:
    row = guard.Row("POST", "/api/v1/nowhere", None, "ui", "PW4", "test")
    text = _fails(guard.compute(rows=[*guard.baseline_rows(), row]))
    assert "stale: ('POST', '/api/v1/nowhere', None, 'ui')" in text


def test_a_ui_call_to_no_route_fails(index: dict[str, Any]) -> None:
    """FR-8 (Q-A4 a): the miServer profile-edit defect, a PUT to a PATCH-only route."""
    broken = copy.deepcopy(index)
    wrong = next(c for c in broken["calls"] if c["method"] == "PATCH")
    wrong["method"] = "PUT"
    text = _fails(guard.compute(index=broken))
    assert f"unknown_ui_call: PUT {wrong['path']} at {wrong['site']}" in text


def test_an_unresolved_call_fails(index: dict[str, Any]) -> None:
    broken = copy.deepcopy(index)
    broken["unresolved"] = [{"site": "src/x.ts:1", "reason": "apiPost: cannot evaluate p"}]
    assert "unresolved: src/x.ts:1: apiPost: cannot evaluate p" in _fails(
        guard.compute(index=broken)
    )


def test_a_field_the_ui_stops_sending_is_a_field_gap(index: dict[str, Any]) -> None:
    """FR-10: PUT /settings/{key}'s ``reason`` leaves the UI body."""
    broken = copy.deepcopy(index)
    for call in broken["calls"]:
        if call["method"] == "PUT" and call["path"] == "/api/v1/settings/{}":
            call["body_keys"] = [k for k in call["body_keys"] if k != "reason"]
    text = _fails(guard.compute(index=broken))
    assert "gap: PUT /api/v1/settings/{} field reason side ui" in text


def test_the_put_and_patch_fields_are_read_from_the_live_schema() -> None:
    assert guard.fields_of(("PUT", "/api/v1/settings/{}")) == {"value", "reason"}
    assert "slots" in guard.fields_of(("PUT", "/api/v1/pack-drafts/{}/steps/{}"))


def test_field_evidence_is_recorded_through_the_real_tool() -> None:
    """Q-D2 (a): the step tool's extra calls are RUN; their keys are what the tool sent."""
    calls = guard.recorded_field_calls()
    sent = {k for tool, _m, _p, keys in calls if tool == "forge_commit_draft_step" for k in keys}
    assert {"name", "version", "domain_given", "slots", "skip"} <= sent, sent


# ----------------------------------------------------------------------------- FR-6 sockets


def test_every_mounted_socket_emit_is_handled(index: dict[str, Any]) -> None:
    assert guard.socket_handlers() >= {"subscribe_run"}, "cannot see the socket handlers"
    assert (
        guard.unhandled_emits(index) == KNOWN_UNHANDLED_EMITS
    ), "a mounted emit names no backend handler"


# ----------------------------------------------------------------------------- FR-11, FR-15


def test_the_records_are_well_formed() -> None:
    assert guard.check_records(EXEMPTIONS) == []


@pytest.mark.parametrize(
    "bad",
    [
        Exemption("POST", "/api/v1/runs", None, "mcp", "FOREVER", {"x": 1}, "x" * 30, "s"),  # type: ignore[arg-type]
        Exemption(
            "POST", "/api/v1/runs", None, "mcp", "DECISION", {"decision": "PD-x"}, "x" * 30, ""
        ),
        Exemption(
            "POST", "/api/v1/runs", None, "both", "DECISION", {"decision": "PD-x"}, "x" * 30, "s"  # type: ignore[arg-type]
        ),
        Exemption(
            "POST", "/api/v1/runs", None, "ui", "COVERED", {"twin": 1, "service": 1}, "x" * 30, "s"
        ),
        Exemption(
            "POST",
            "/api/v1/runs",
            None,
            "ui",
            "COVERED",
            {"twin": [["GET", "/api/v1/runs"]], "service": "packs.registry:index"},
            "x" * 30,
            "s",
        ),
        Exemption(
            "POST",
            "/api/v1/runs",
            None,
            "ui",
            "COVERED",
            {"twin": [["POST", "/api/v1/runs/define"]], "service": "packs.registry:no_such"},
            "x" * 30,
            "s",
        ),
    ],
    ids=[
        "unknown kind",
        "no source",
        "unknown side",
        "COVERED with a malformed backing",
        "COVERED twin that is not a write route",
        "COVERED service that does not resolve",
    ],
)
def test_a_malformed_record_is_refused(bad: Exemption) -> None:
    assert guard.check_records([bad]), bad


def test_a_covered_twin_must_have_the_records_side() -> None:
    """PW0 FR-14 (ENH014-PW4-G2G3): a twin that lacks the side covers nothing. The run purge
    batch route has a UI caller; ``POST /api/v1/runs/{}/checkpoints/{}/verify`` has one too, but
    the selector's evaluate route has none, so naming it as a twin is refused."""
    good = Exemption(
        "POST",
        "/api/v1/packs",
        None,
        "ui",
        "COVERED",
        {"twin": [["POST", "/api/v1/packs/import"]], "service": "packs.registry:index"},
        "x" * 30,
        "s",
    )
    bad = Exemption(
        "POST",
        "/api/v1/packs",
        None,
        "ui",
        "COVERED",
        {"twin": [["POST", "/api/v1/selectors/evaluate"]], "service": "packs.registry:index"},
        "x" * 30,
        "s",
    )
    assert not [m for m in guard.compute(records=[good]).records if "COVERED twin" in m]
    text = "\n".join(guard.compute(records=[bad]).records)
    assert "its COVERED twin POST /api/v1/selectors/evaluate has no ui side" in text


def _require_padr() -> dict[str, str]:
    table = guard.padr_decisions()
    if table is None:
        if guard.require_cross_repo():
            pytest.fail("0xcc/ is absent and MIFORGE_REQUIRE_CROSS_REPO_CHECKS=1 requires it")
        pytest.skip("0xcc/ is absent (the public mirror strips it): the decision table is unread")
    return table


def test_every_decision_source_resolves_to_a_padr_row_naming_its_route() -> None:
    """FR-15: a ``DECISION`` backing, or a ``PD-`` source, names a row of the PADR's "Parity
    decisions" table, and that row names the route."""
    table = _require_padr()
    assert table, "the PADR has no Parity decisions table"
    for r in EXEMPTIONS:
        ids = [s.strip() for s in r.source.split(";") if s.strip().startswith("PD-")]
        if r.kind == "DECISION":
            ids.append(str(r.backing["decision"]))
        for pd in ids:
            assert pd in table, f"{r.entry}: {pd} is not in the PADR's Parity decisions table"
            assert r.path.replace("{}", "") in table[pd].replace(
                "{}", ""
            ), f"{pd} does not name {r.method} {r.path}"


# ----------------------------------------------------------------------------- FR-16, FR-18


def test_the_origin_is_sealed() -> None:
    text = guard.ORIGIN.read_text("utf-8")
    assert (
        hashlib.sha256(text.encode("utf-8")).hexdigest() == ORIGIN_SHA256
    ), "baseline_origin.json changed without a re-seal (parity_baseline.py --seal)"
    assert len(guard.read_rows(text)) == ORIGIN_ROWS


def test_the_baseline_is_a_subset_of_the_sealed_origin() -> None:
    origin = {r.entry for r in guard.baseline_rows(guard.ORIGIN)}
    added = sorted((r.entry for r in guard.baseline_rows() if r.entry not in origin), key=str)
    assert added == [], (
        f"baseline rows the sealed origin never held: {added}. A new gap is not baselined: add "
        "its side or a code-backed exemption (BR-3)."
    )


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=guard.REPO, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def test_the_baseline_did_not_grow_against_its_base() -> None:
    """Q-C1 (a), the history check: the rows are a subset of the rows at the merge base with
    ``origin/main`` (or, on ``main`` itself, its first parent). The public mirror is one orphan
    commit with no history, so the check skips there, loudly."""
    head = _git("rev-parse", "HEAD")
    base = _git("merge-base", "HEAD", "origin/main")
    if base is not None and base == head:
        base = _git("rev-parse", "HEAD^")
    if head is None or base is None:
        if guard.require_cross_repo():
            pytest.fail("no git history to compare the baseline with, under the require switch")
        pytest.skip("no git history (a shallow or orphan checkout): the history check is skipped")
    rel = guard.BASELINE.relative_to(guard.REPO).as_posix()
    before = _git("show", f"{base}:{rel}")
    if before is None:
        return  # the baseline is new at this base: the sealed origin bounds it
    old = {r.entry for r in guard.read_rows(before)}
    grown = sorted((r.entry for r in guard.baseline_rows() if r.entry not in old), key=str)
    assert grown == [], f"baseline rows added since {base[:12]}: {grown}"


def test_the_baseline_is_empty() -> None:
    """BR-3: miForge's baseline emptied in the train PW4 review (operator ruling
    ENH014-PW4-G2G3: rows sweep 15 and 42 became COVERED records, rows 24 and 40 a gated tool
    and COVERED records for the UI side). A new gap is a red guard, never a baseline row."""
    assert guard.baseline_rows() == []


def test_every_baseline_row_names_a_wave_and_a_source() -> None:
    for row in guard.baseline_rows():
        assert row.wave in guard.WAVES, row
        assert row.source.startswith(("sweep ", "PW4-G", "PW0-")), row


# ----------------------------------------------------------------------------- FR-19


def test_no_write_route_is_left_in_the_old_route_exemptions() -> None:
    writes = sorted(key for key in ROUTE_EXEMPT if key[0] in guard.WRITE_METHODS)
    assert writes == [], (
        f"write routes in mcp_ledger.ROUTE_EXEMPT: {writes}. A write route's reason belongs in "
        "tests/support/parity/records.py as a code-backed exemption, or in the baseline (FR-19)."
    )


def test_the_baseline_file_is_rendered_canonically() -> None:
    rows = guard.baseline_rows()
    text = guard.BASELINE.read_text("utf-8")
    assert json.loads(text)["rows"] == json.loads(guard.render_rows(rows, "x"))["rows"]


# ------------------------------------------------------------- 024 FR-024.15: a read route, too


#: Read routes whose parity a feature requires although the guard above covers writes only.
READ_PARITY = {("GET", "/api/v1/jlens/impact"): "forge_jlens_impact"}  # 024 FR-024.15


def test_the_required_read_routes_have_their_screen_and_their_tool(
    index: dict[str, Any],
) -> None:
    """FR-024.15: removing the tool's registration, or the screen's call, turns this red."""
    ui_routes, _unknown = guard.ui_coverage(index)
    tools = guard.mcp_coverage()
    for route, tool in READ_PARITY.items():
        assert ui_routes.get(route), f"{route}: no mounted UI call (frontend/parity index)"
        assert tool in tools.get(route, {}), f"{route}: {tool} is not a deployed tool calling it"
