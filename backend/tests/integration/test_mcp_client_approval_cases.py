"""The suite contract's conformance cases, run against miForge (feature 023; BRD-SUITE-MCPAUTH-001
BR-14, BR-15; ``docs/schemas/mistudio-mcp-client-approval-cases-v1.json``).

One test per case, by id. The harness (``tests/support/mcp_auth_cases.py``) drives the real
backend and the real MCP pod app; see its docstring for what it controls. A case the harness
cannot interpret fails rather than skips: a step kind or expectation key this file does not
handle is a red test, so the cases cannot silently outgrow the harness.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from tests.support import mcp_auth_cases as mc
from tests.support.approval_world import World

CASES = mc.cases_document()
HANDLED_KINDS = {
    "approval_read",
    "assert_different",
    "clock_advance",
    "compute_s256",
    "connected_clients_read",
    "http",
    "mcp_call",
    "operator_decide",
    "operator_issue_key",
    "operator_revoke",
    "registry_check",
    "repeat",
    "run_pruning",
    "save",
    "store_check",
    "use",
}
HANDLED_EXPECT = set(CASES["expect_keys"])


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def oauth_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    monkeypatch.setenv("MCP_OAUTH_ORIGINS", json.dumps(mc.ORIGINS))


@pytest.fixture
def harness(oauth_env: None, world: World, monkeypatch: pytest.MonkeyPatch) -> Iterator[mc.Harness]:
    from mcp_server.config import MCPSettings
    from mcp_server.server import build_http_app, build_server
    from services import approval_service
    from services.mcp_auth import service

    clock = mc.Clock()
    monkeypatch.setattr(approval_service, "now", clock)
    monkeypatch.setattr(service, "now", clock)
    backend = world.client.app
    settings = MCPSettings(
        auth_token=mc.LEGACY_TOKEN, oauth_origins=__import__("json").dumps(mc.ORIGINS)
    )
    monkeypatch.setenv("MIFORGE_API_URL", "http://miforge-backend:8000")
    mcp, _client = build_server(settings, auth_transport=httpx.ASGITransport(app=backend))
    pod = build_http_app(mcp, settings)
    handler = _Records()
    root = logging.getLogger()
    previous = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    built = mc.Harness(
        backend=backend,
        pod=pod,
        engine=world.engine,
        clock=clock,
        session_factory=world.session,
        log_records=handler.records,
    )
    built.values.update(
        {
            "origin": mc.ORIGIN,
            "issuer": mc.ORIGIN,
            "resource": mc.ORIGIN + "/mcp",
            "prm_url": mc.ORIGIN + "/.well-known/oauth-protected-resource/mcp",
            "other_origin": mc.OTHER_ORIGIN,
            "other_resource": mc.OTHER_ORIGIN + "/mcp",
            "unmapped_origin": mc.UNMAPPED_ORIGIN,
            "prefix": "mfg",
            "other_app_prefix": "mwb",
            "agent_header": "X-Miforge-Agent",
            "app_id": mc.APP,
            "user_agent": mc.USER_AGENT,
            "legacy_token": mc.LEGACY_TOKEN,
            "challenge": built.const("pkce.rfc7636_appendix_b.code_challenge"),
            "verifier": built.const("pkce.rfc7636_appendix_b.code_verifier"),
        }
    )
    built.pod_lifespan = pod.router.lifespan_context  # type: ignore[attr-defined]
    try:
        yield built
    finally:
        root.removeHandler(handler)
        root.setLevel(previous)


# ----------------------------------------------------------------------------- the runner


async def run_steps(h: mc.Harness, steps: list[dict[str, Any]]) -> None:
    for index, step in enumerate(steps):
        h.trace.append(f"{index}: {step.get('do')} {step.get('path_key', '')}")
        await run_step(h, step)


async def run_step(h: mc.Harness, step: dict[str, Any]) -> None:
    kind = step["do"]
    assert kind in HANDLED_KINDS, f"the harness does not handle step kind {kind!r}"
    expect = step.get("expect") or {}
    unknown = set(expect) - HANDLED_EXPECT
    assert not unknown, f"unknown expectation keys {unknown}"
    await globals()["_do_" + kind](h, step, expect)


async def _do_use(h: mc.Harness, step: dict[str, Any], _: dict[str, Any]) -> None:
    macro = CASES["macros"][step["macro"]]
    for name, default in macro["params"].items():
        if name not in (step.get("with") or {}):
            h.values[name] = h.resolve(default)
    for name, value in (step.get("with") or {}).items():
        h.values[name] = h.resolve(value)
    await run_steps(h, macro["steps"])


async def _do_save(h: mc.Harness, step: dict[str, Any], _: dict[str, Any]) -> None:
    resolved = {name: h.resolve(value) for name, value in step["values"].items()}
    h.values.update(resolved)


async def _do_assert_different(h: mc.Harness, step: dict[str, Any], _: dict[str, Any]) -> None:
    values = [h.resolve(v) for v in step["values"]]
    assert len(set(values)) == len(values), values


async def _do_clock_advance(h: mc.Harness, step: dict[str, Any], _: dict[str, Any]) -> None:
    h.clock.advance(int(h.resolve(step["seconds"])))


async def _do_compute_s256(h: mc.Harness, step: dict[str, Any], expect: dict[str, Any]) -> None:
    from services.mcp_auth import tokens

    value = tokens.s256(h.resolve(step["verifier"]))
    if "equals" in expect:
        assert value == h.resolve(expect["equals"])
    if "save_as" in step:
        h.values[step["save_as"]] = value


async def _do_repeat(h: mc.Harness, step: dict[str, Any], _: dict[str, Any]) -> None:
    for _i in range(int(h.resolve(step["times"]))):
        await run_step(h, step["step"])


def _check_body(h: mc.Harness, body: Any, expect: dict[str, Any]) -> None:
    if "schema" in expect:
        mc.validate(expect["schema"], body)
    for name, value in (expect.get("fields") or {}).items():
        assert body.get(name) == h.resolve(value), (name, body.get(name), h.resolve(value))
    for name in expect.get("not_null") or []:
        assert body.get(name) is not None, name


async def _do_http(h: mc.Harness, step: dict[str, Any], expect: dict[str, Any]) -> None:
    constants = mc.contract()["constants"]
    path = constants["paths"][step["path_key"]]
    served_by = constants["served_by"][step["path_key"]]
    origin = h.resolve(step.get("origin", "{origin}"))
    kwargs: dict[str, Any] = {"headers": h.resolve(step.get("headers") or {})}
    if "query" in step:
        kwargs["params"] = h.resolve(step["query"])
    if "form" in step:
        kwargs["data"] = h.resolve(step["form"])
    if "json" in step:
        kwargs["json"] = h.resolve(step["json"])
    approvals, clients = h.connection_approvals(), h.count("mf_mcp_clients")
    response = await h.request(served_by, origin, step["method"], path, **kwargs)
    detail = (step["method"], path, response.status_code, response.text[:400], h.trace[-3:])
    if "status" in expect:
        assert response.status_code == h.resolve(expect["status"]), detail
    if "approvals_filed" in expect:
        assert h.connection_approvals() - approvals == expect["approvals_filed"], detail
    if "clients_registered" in expect:
        assert h.count("mf_mcp_clients") - clients == expect["clients_registered"], detail
    for name, value in (expect.get("headers") or {}).items():
        assert name in response.headers, (name, detail)
        if value != "{any}":
            assert response.headers[name] == h.resolve(value), (name, detail)
    body: Any = None
    if response.headers.get("content-type", "").startswith("application/json"):
        body = response.json()
    redirect = expect.get("redirect", "absent")
    query: dict[str, str] = {}
    if redirect is None:
        assert not 300 <= response.status_code < 400, detail
        assert "location" not in response.headers, detail
    elif redirect != "absent":
        location = response.headers["location"]
        _base, query = mc.redirect_parts(location)
        assert mc.without_query(location) == mc.without_query(h.resolve(redirect["to"])), detail
        mc.validate(redirect["schema"], query)
        for name, value in (redirect.get("fields") or {}).items():
            assert query.get(name) == h.resolve(value), (name, query, detail)
        if "state" not in (redirect.get("fields") or {}):
            assert "state" not in query, query
    if any(k in expect for k in ("schema", "fields", "not_null")):
        _check_body(h, body, expect)
    for name, definition in (expect.get("json_path_schema") or {}).items():
        mc.validate(definition, mc.dotted(body, name))
    for name, value in (expect.get("json_path_fields") or {}).items():
        assert mc.dotted(body, name) == h.resolve(value), (name, mc.dotted(body, name))
    for name, fields in (expect.get("json_path_contains") or {}).items():
        wanted = h.resolve(fields)
        assert any(
            all(item.get(k) == v for k, v in wanted.items()) for item in mc.dotted(body, name)
        ), (name, mc.dotted(body, name))
    for text in expect.get("body_excludes") or []:
        for form in mc.encodings(h.resolve(text)):
            assert form not in response.text, "a body carries a value it must not"
    for name, source in (step.get("save") or {}).items():
        where, _, key = source.partition(".")
        h.values[name] = mc.dotted(body, key) if where == "body" else query[key]


async def _do_mcp_call(h: mc.Harness, step: dict[str, Any], expect: dict[str, Any]) -> None:
    origin = h.resolve(step.get("origin", "{origin}"))
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "MCP-Protocol-Version": mc.PROTOCOL,
        **h.resolve(step.get("headers") or {}),
    }
    authorization = h.resolve(step.get("authorization"))
    if authorization is not None:
        headers["Authorization"] = authorization
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    response = await h.request("mcp pod", origin, "POST", "/mcp", headers=headers, json=body)
    detail = (response.status_code, response.headers.get("www-authenticate"), h.trace[-3:])
    assert response.status_code == expect["status"], detail
    if "www_authenticate" in expect:
        assert response.headers.get("www-authenticate") == mc.www_authenticate(
            expect["www_authenticate"], origin
        ), detail


def _connection(answer: dict[str, Any]) -> dict[str, Any]:
    from services.mcp_auth.service import connection_approval

    return connection_approval(answer)


async def _approval(h: mc.Harness, approval_id: str) -> dict[str, Any]:
    response = await h.operator("GET", f"/api/v1/approvals/{approval_id}")
    assert response.status_code == 200, response.text
    return _connection(response.json())


async def _do_approval_read(h: mc.Harness, step: dict[str, Any], expect: dict[str, Any]) -> None:
    view = await _approval(h, h.resolve(step["approval"]))
    _check_body(h, view, expect)
    between = expect.get("seconds_between")
    if between:
        from datetime import datetime

        start = datetime.fromisoformat(view[between["from"]])
        end = datetime.fromisoformat(view[between["to"]])
        assert (end - start).total_seconds() == h.resolve(between["equals"]), view


async def _do_operator_decide(h: mc.Harness, step: dict[str, Any], expect: dict[str, Any]) -> None:
    approval_id = h.resolve(step["approval"])
    verb = {"approve": "approve", "deny": "reject"}[step["decision"]]
    response = await h.operator(
        "POST", f"/api/v1/approvals/{approval_id}/{verb}", agent=step["as"] == "agent"
    )
    detail = (response.status_code, response.text[:300])
    if "status" in expect:
        assert response.status_code == expect["status"], detail
    if "refused" in expect:
        assert (response.status_code >= 400) == expect["refused"], detail
    if "approval_status" in expect:
        assert (await _approval(h, approval_id))["status"] == expect["approval_status"], detail


async def _do_connected_clients_read(
    h: mc.Harness, step: dict[str, Any], expect: dict[str, Any]
) -> None:
    response = await h.operator("GET", "/api/v1/mcp-clients", agent=step.get("as") == "agent")
    if expect.get("refused"):
        assert response.status_code == expect.get("status", 403), response.text
        return
    assert response.status_code == 200, response.text
    wanted = h.resolve(expect["row_for"])
    rows = [r for r in response.json()["clients"] if r["client_id"] == wanted]
    assert len(rows) == 1, (wanted, response.json())
    _check_body(h, rows[0], expect)


async def _do_operator_revoke(h: mc.Harness, step: dict[str, Any], expect: dict[str, Any]) -> None:
    client = h.resolve(step["client"])
    response = await h.operator(
        "POST", f"/api/v1/mcp-clients/{client}/revoke", agent=step["as"] == "agent"
    )
    assert (response.status_code >= 400) == expect["refused"], response.text
    if "status" in expect:
        assert response.status_code == expect["status"], response.text


async def _do_operator_issue_key(
    h: mc.Harness, step: dict[str, Any], expect: dict[str, Any]
) -> None:
    response = await h.operator(
        "POST",
        "/api/v1/mcp-clients/keys",
        agent=step["as"] == "agent",
        json={"client_name": h.resolve(step["client_name"])},
    )
    assert (response.status_code >= 400) == expect["refused"], response.text
    if "status" in expect:
        assert response.status_code == expect["status"], response.text
    if expect["refused"]:
        return
    body = response.json()
    _check_body(h, body, expect)
    for name, source in (step.get("save") or {}).items():
        h.values[name] = mc.dotted(body, source.partition(".")[2])


#: What "touching" an action means for the live registry: a route that lists, decides, revokes or
#: issues for it. A tool whose ledger reaches one of these touches the action.
TOUCHING = {
    "mcp_client_connect": (
        ("POST", "/api/v1/approvals/{}/approve"),
        ("POST", "/api/v1/approvals/{}/reject"),
        ("POST", "/api/v1/approvals/approve-batch"),
        ("GET", "/authorize"),
        ("GET", "/authorize/status"),
        ("GET", "/authorize/continue"),
        ("POST", "/register"),
        ("POST", "/token"),
        ("POST", "/revoke"),
    ),
    "connected_clients": (
        ("GET", "/api/v1/mcp-clients"),
        ("POST", "/api/v1/mcp-clients/{}/revoke"),
        ("POST", "/api/v1/mcp-clients/keys"),
    ),
}


def live_tool_routes() -> dict[str, set[tuple[str, str]]]:
    """Every tool of the LIVE registry (the server built as deployed) and the routes its ledger
    says it reaches. A tool the ledger does not know fails: the check cannot be vacuous."""
    from mcp_server.config import MCPSettings
    from mcp_server.server import build_server
    from tests.support.mcp_ledger import ledger_calls, ledger_tools, normalise

    mcp, _ = build_server(MCPSettings(auth_token="t" * 40))
    live = {t.name for t in mcp._tool_manager.list_tools()}
    # forge_howto answers from its own text and calls no route; every other tool is in the ledger.
    assert live and live - ledger_tools() == {"forge_howto"}, sorted(live - ledger_tools())
    return {
        name: {(method.upper(), normalise(path)) for method, path, _kw in ledger_calls(name)}
        for name in live - {"forge_howto"}
    }


async def _do_registry_check(h: mc.Harness, step: dict[str, Any], expect: dict[str, Any]) -> None:
    from tests.support.mcp_ledger import normalise

    forbidden = {(m, normalise(p)) for m, p in TOUCHING[expect["action"]]}
    touching = sorted(name for name, routes in live_tool_routes().items() if routes & forbidden)
    assert len(touching) == expect["tools_touching_action"], touching


async def _do_run_pruning(h: mc.Harness, step: dict[str, Any], expect: dict[str, Any]) -> None:
    from workers import mcp_auth_tasks

    result = mcp_auth_tasks.run_prune(h.session_factory)
    assert result["clients"] == sorted(h.resolve(expect["pruned_clients"])), result


async def _do_store_check(h: mc.Harness, step: dict[str, Any], expect: dict[str, Any]) -> None:
    import sqlalchemy as sa

    texts: list[str] = []
    with h.engine.connect() as conn:
        for table in sa.inspect(conn).get_table_names():
            for row in conn.execute(sa.text(f"SELECT * FROM {table}")):
                texts.append(repr(tuple(row)))
    approvals = await h.operator("GET", "/api/v1/approvals", params={"limit": 500})
    texts.append(approvals.text)
    texts.append((await h.request("mcp pod", mc.ORIGIN, "GET", "/health")).text)
    texts.append((await h.operator("GET", "/api/health")).text)
    for record in h.log_records:
        texts.append(record.getMessage())
        texts.append(repr(record.__dict__))
    haystack = "\n".join(texts)
    assert len(texts) > 10, "the store check read nothing"
    for value in expect["plaintext_absent"]:
        resolved = h.resolve(value)
        for form in mc.encodings(resolved):
            assert form not in haystack, f"a stored value or log line carries {value} ({form[:6]}…)"


@pytest.mark.parametrize("case", CASES["cases"], ids=[c["id"] for c in CASES["cases"]])
async def test_case(harness: mc.Harness, case: dict[str, Any]) -> None:
    # The streamable-HTTP app's session manager runs once per app: one lifespan per case.
    async with harness.pod_lifespan(harness.pod):  # type: ignore[attr-defined]
        await run_steps(harness, case["steps"])


def test_every_case_is_run() -> None:
    """41 cases at revision 1; the parametrisation reads the file, so none can be dropped here."""
    assert len(CASES["cases"]) == 41
    assert set(CASES["step_kinds"]) == HANDLED_KINDS
