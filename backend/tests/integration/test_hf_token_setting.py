"""The Hugging Face token setting (2026-12-24, after miServer feature 034).

What each test protects, and the mutation that must turn it red (``0xcc/reviews`` record):

- the routes are mounted (the include line in ``api/v1/router.py``) and the two MCP tools are in
  the LIVE registry ``build_server`` builds, sending one call with the right payload;
- the saved token reaches EVERY ``huggingface_hub`` call made for the operator, through the one
  seam ``training/acquisition/hub.py:_hub`` -> ``services/hub_access.credential``; an agent's call
  (``token=False``) never gets it; with nothing saved ``None`` lets HF_TOKEN / the token file apply;
- the token never leaves: not in an API answer, an MCP answer, a log record, the database row
  (it is encrypted), the Celery arguments of a save-base, or an exception's text - each searched
  in plain and base64 forms (memory ``leak-tests-must-look-for-the-encoded-form``);
- an agent cannot save, clear, or submit a token.

The Hub is faked at the ``huggingface_hub`` MODULE (``sys.modules``), below the seam, so the seam
itself always runs. No real token is used anywhere.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.support.approval_world import AGENT, World

# Not a real token. Built in two parts so the tracked-file credential scanner
# (test_no_secrets_in_artifacts) does not read a fixture as a committed secret.
TOKEN = "hf_FAKEsentinel" + "TOKEN0123456789abcdefWXYZ"
KEY = "k" * 44
COMMIT = "c" * 40


def forms(value: str) -> list[str]:
    raw = value.encode()
    encoded = base64.b64encode(raw).decode()
    return [value, encoded, encoded.rstrip("="), base64.urlsafe_b64encode(raw).decode()]


def assert_absent(where: str, text: str) -> None:
    for form in forms(TOKEN):
        assert form not in text, f"{where} carries the token ({form[:6]}...)"


class GatedRepoError(Exception):
    """Named as the real client's; the test answer classifies by type name."""


class FakeHubModule(types.ModuleType):
    """``huggingface_hub`` as miForge calls it. Records every call's ``token`` argument."""

    def __init__(self, snapshot: Path) -> None:
        super().__init__("huggingface_hub")
        self.snapshot = snapshot
        self.calls: list[tuple[str, Any]] = []
        self.raise_with_token = False

    def _record(self, name: str, token: Any) -> None:
        self.calls.append((name, token))
        if self.raise_with_token:
            raise RuntimeError(f"401 Unauthorized for Authorization: Bearer {token}")

    def repo_info(self, repo_id: str, revision: str, token: Any) -> Any:
        self._record("repo_info", token)
        return SimpleNamespace(sha=COMMIT)

    def snapshot_download(self, repo_id: str, revision: str, token: Any, **_: Any) -> str:
        self._record("snapshot_download", token)
        return str(self.snapshot)

    def hf_hub_download(self, repo_id: str, filename: str, revision: str, token: Any) -> str:
        self._record("hf_hub_download", token)
        return str(self.snapshot / filename)

    def get_safetensors_metadata(self, repo_id: str, revision: str, token: Any) -> Any:
        self._record("get_safetensors_metadata", token)
        tensor = SimpleNamespace(dtype="F16", shape=[2, 2])
        return SimpleNamespace(
            files_metadata={"model.safetensors": SimpleNamespace(tensors={"w": tensor})}
        )

    def list_repo_files(self, repo_id: str, revision: str, token: Any) -> list[str]:
        self._record("list_repo_files", token)
        return [p.name for p in self.snapshot.iterdir()]

    def whoami(self, token: Any) -> dict[str, Any]:
        self._record("whoami", token)
        return {"name": "operator-user"}

    def auth_check(self, repo_id: str, token: Any) -> None:
        self._record("auth_check", token)
        if repo_id.endswith("/closed"):
            raise GatedRepoError(f"gated: {repo_id}")


@pytest.fixture
def hub_world(world: World, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    from services import hf_token
    from tests.support.db import session_for
    from tests.unit.test_acquisition_local_dir import build_model_dir

    monkeypatch.setenv("MIFORGE_SETTINGS_ENCRYPTION_KEY", KEY)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN_PATH", str(world.root / "no-token-file"))

    @contextmanager
    def scope() -> Iterator[Any]:
        with session_for(world.engine) as session:
            yield session

    monkeypatch.setattr(hf_token, "_session_scope", scope)
    snapshot = build_model_dir(world.root, name="snapshot")
    fake = FakeHubModule(snapshot)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    world.hub = fake  # type: ignore[attr-defined]
    hf_token.forget_cache()
    yield world
    hf_token.forget_cache()


def save(world: World) -> Any:
    response = world.client.put("/api/v1/hf-token", json={"token": TOKEN})
    assert response.status_code == 200, response.text
    return response


# ── reachability ─────────────────────────────────────────────────────────────────────────


def test_the_routes_are_mounted_in_the_live_app(hub_world: World) -> None:
    from api.app import create_app
    from api.route_table import mounted_api_routes

    mounted = {
        (method, route.path)
        for route in mounted_api_routes(create_app())
        for method in route.methods or ()
    }
    for wanted in (
        ("GET", "/api/v1/hf-token"),
        ("PUT", "/api/v1/hf-token"),
        ("DELETE", "/api/v1/hf-token"),
        ("POST", "/api/v1/hf-token/test"),
        ("PUT", "/api/v1/hf-token/test-repos"),
    ):
        assert wanted in mounted, wanted
    assert hub_world.client.get("/api/v1/hf-token").status_code == 200


def test_the_mcp_tools_are_in_the_live_registry_and_send_one_call() -> None:
    from mcp_server.config import MCPSettings
    from mcp_server.server import build_server
    from tests.support.mcp_harness import build_harness, call_tool

    live, _ = build_server(MCPSettings(auth_token="x" * 32))
    names = {tool.name for tool in asyncio.run(live.list_tools())}
    assert {"forge_test_hf_token", "forge_get_hf_token_status"} <= names
    assert not {n for n in names if "hf_token" in n and n.startswith(("forge_set", "forge_save"))}

    mcp, client = build_harness()
    call_tool(mcp, "forge_test_hf_token", {"repos": ["meta-llama/Llama-3.1-8B-Instruct"]})
    assert client.calls == [
        ("POST", "/hf-token/test", {"json_body": {"repos": ["meta-llama/Llama-3.1-8B-Instruct"]}})
    ]
    mcp, client = build_harness()
    call_tool(mcp, "forge_get_hf_token_status", {})
    assert client.calls == [("GET", "/hf-token", {})]


def test_no_tool_accepts_a_token_argument() -> None:
    from mcp_server.config import MCPSettings
    from mcp_server.server import build_server

    live, _ = build_server(MCPSettings(auth_token="x" * 32))
    for tool in asyncio.run(live.list_tools()):
        if "hf_token" in tool.name:
            assert "token" not in (tool.input_schema.get("properties") or {}), tool.name


# ── storage and status ───────────────────────────────────────────────────────────────────


def test_save_stores_it_encrypted_and_status_serves_only_the_mask(hub_world: World) -> None:
    answer = save(hub_world).json()
    assert answer["stored"] is True and answer["source"] == "settings"
    assert answer["masked"] == "hf_…WXYZ"
    assert_absent("PUT /hf-token", json.dumps(answer))
    status = hub_world.client.get("/api/v1/hf-token")
    assert_absent("GET /hf-token", status.text)
    with hub_world.engine.connect() as conn:
        rows = conn.exec_driver_sql("SELECT * FROM mf_secret_settings").fetchall()
    assert len(rows) == 1
    assert_absent("mf_secret_settings", repr(rows))
    settings = hub_world.client.get("/api/v1/settings")
    assert_absent("GET /settings", settings.text)


def test_without_the_key_the_save_is_refused_and_nothing_is_written(
    hub_world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MIFORGE_SETTINGS_ENCRYPTION_KEY")
    response = hub_world.client.put("/api/v1/hf-token", json={"token": TOKEN})
    assert response.status_code >= 400
    assert response.json()["error"]["code"] == "settings_key_missing", response.text
    assert_absent("refused PUT", response.text)
    assert hub_world.count("mf_secret_settings") == 0


def test_clear_removes_it(hub_world: World) -> None:
    save(hub_world)
    answer = hub_world.client.delete("/api/v1/hf-token").json()
    assert answer["stored"] is False and answer["source"] == "none"
    assert hub_world.count("mf_secret_settings") == 0


def test_an_agent_cannot_save_clear_or_submit_a_token(hub_world: World) -> None:
    refused = hub_world.client.put("/api/v1/hf-token", json={"token": TOKEN}, headers=AGENT)
    assert (
        refused.status_code == 403 and refused.json()["error"]["code"] == "settings_operator_only"
    )
    assert hub_world.count("mf_secret_settings") == 0
    save(hub_world)
    refused = hub_world.client.delete("/api/v1/hf-token", headers=AGENT)
    assert (
        refused.status_code == 403 and refused.json()["error"]["code"] == "settings_operator_only"
    )
    assert hub_world.count("mf_secret_settings") == 1
    refused = hub_world.client.post(
        "/api/v1/hf-token/test", json={"token": "hf_other"}, headers=AGENT
    )
    assert refused.status_code == 403 and refused.json()["error"]["code"] == "hf_token_from_agent"
    assert hub_world.hub.calls == []  # type: ignore[attr-defined]


# ── the one credential seam ──────────────────────────────────────────────────────────────


def _every_hub_path(token: Any) -> None:
    """Every function that reaches ``huggingface_hub``, called as the given requester."""
    from training.acquisition import hub
    from training.runtypes import fold_lens

    hub.resolve_revision("org/gated", "main", token=token)
    hub.download_snapshot("org/gated", COMMIT, token=token)
    hub.download_snapshot("org/gated", COMMIT, allow_patterns=["tokenizer.json"], token=token)
    hub.remote_config("org/gated", COMMIT, token=token)
    hub.remote_weights("org/gated", COMMIT, token=token)
    hub.remote_files("org/gated", COMMIT, token=token)
    if token is None:  # a fold is always the operator's credential (017-D24)
        location = SimpleNamespace(repo_id="org/lens", filename="config.json", revision=COMMIT)
        fold_lens._hub_download(location)


EVERY_CALL = [
    "repo_info",
    "snapshot_download",
    "snapshot_download",
    "hf_hub_download",
    "get_safetensors_metadata",
    "list_repo_files",
]


def test_the_operators_hub_calls_carry_the_saved_token(hub_world: World) -> None:
    save(hub_world)
    _every_hub_path(None)
    calls = hub_world.hub.calls  # type: ignore[attr-defined]
    assert [name for name, _ in calls] == [*EVERY_CALL, "hf_hub_download"]
    assert all(token == TOKEN for _, token in calls), calls


def test_an_agents_hub_calls_never_carry_it(hub_world: World) -> None:
    save(hub_world)
    _every_hub_path(False)
    calls = hub_world.hub.calls  # type: ignore[attr-defined]
    assert [name for name, _ in calls] == EVERY_CALL
    assert all(token is False for _, token in calls), calls


def test_with_nothing_saved_the_library_falls_back_to_hf_token_then_the_file(
    hub_world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _every_hub_path(None)
    assert all(token is None for _, token in hub_world.hub.calls)  # type: ignore[attr-defined]
    assert hub_world.client.get("/api/v1/hf-token").json()["source"] == "none"
    token_file = hub_world.root / "token"
    token_file.write_text("x")
    monkeypatch.setenv("HF_TOKEN_PATH", str(token_file))
    assert hub_world.client.get("/api/v1/hf-token").json()["source"] == "token_file"
    monkeypatch.setenv("HF_TOKEN", "hf_env_value_not_real")
    assert hub_world.client.get("/api/v1/hf-token").json()["source"] == "env"
    save(hub_world)
    assert hub_world.client.get("/api/v1/hf-token").json()["source"] == "settings"


def test_no_module_imports_huggingface_hub_past_the_seam() -> None:
    import ast

    src = Path(__file__).resolve().parents[2] / "src"
    sites = []
    for path in sorted(src.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            if any(n == "huggingface_hub" or n.startswith("huggingface_hub.") for n in names):
                sites.append(str(path.relative_to(src)))
    assert sorted(set(sites)) == ["training/acquisition/hub.py"], sites


def test_the_operators_save_base_uses_it_and_queues_no_credential(
    hub_world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from api.v1.endpoints import checkpoints

    sent: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        checkpoints, "enqueue_save_base", lambda *args: sent.append(args) or SimpleNamespace(id="t")
    )
    save(hub_world)
    response = hub_world.client.post(
        "/api/v1/checkpoints/save-base", params={"repo": "org/gated", "revision": "main"}
    )
    assert response.status_code == 202, response.text
    calls = hub_world.hub.calls  # type: ignore[attr-defined]
    assert calls and all(token == TOKEN for _, token in calls), calls
    assert len(sent) == 1
    # The body Celery would publish (protocol 2: [args, kwargs, embed]), and its base64 form.
    body = json.dumps([list(sent[0]), {}, {}])
    assert_absent("save-base Celery body", body)
    assert_absent("save-base answer", response.text)


# ── test ─────────────────────────────────────────────────────────────────────────────────


def test_the_test_names_the_user_and_each_repository_never_the_token(hub_world: World) -> None:
    save(hub_world)
    response = hub_world.client.post(
        "/api/v1/hf-token/test", json={"repos": ["org/open", "org/closed"]}
    )
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["ok"] is True and answer["user"] == "operator-user"
    assert answer["source"] == "settings" and answer["recorded"] is True
    assert answer["repos"] == [
        {"repo": "org/open", "accessible": True, "reason": None},
        {"repo": "org/closed", "accessible": False, "reason": "gated"},
    ]
    assert_absent("POST /hf-token/test", response.text)
    calls = hub_world.hub.calls  # type: ignore[attr-defined]
    assert [name for name, _ in calls] == ["whoami", "auth_check", "auth_check"]
    assert all(token == TOKEN for _, token in calls)
    status = hub_world.client.get("/api/v1/hf-token").json()
    assert status["user"] == "operator-user" and status["last_verified_at"]


def name_for_agents(world: World, *repos: str) -> Any:
    response = world.client.put("/api/v1/hf-token/test-repos", json={"repos": list(repos)})
    assert response.status_code == 200, response.text
    return response.json()


def test_an_agent_may_test_the_saved_token_against_a_named_repository(hub_world: World) -> None:
    save(hub_world)
    name_for_agents(hub_world, "org/open")
    response = hub_world.client.post(
        "/api/v1/hf-token/test", json={"repos": ["org/open"]}, headers=AGENT
    )
    assert response.status_code == 200, response.text
    assert response.json()["repos"] == [{"repo": "org/open", "accessible": True, "reason": None}]
    assert_absent("agent test", response.text)
    calls = hub_world.hub.calls  # type: ignore[attr-defined]
    assert [name for name, _ in calls] == ["whoami", "auth_check"]


# ── which repositories an agent may test (operator decision 2026-12-24) ──────────────────


def test_an_agent_naming_an_unnamed_repository_is_refused_before_the_hub(
    hub_world: World,
) -> None:
    save(hub_world)
    name_for_agents(hub_world, "org/open")
    response = hub_world.client.post(
        "/api/v1/hf-token/test", json={"repos": ["org/open", "org/closed"]}, headers=AGENT
    )
    assert response.status_code == 403, response.text
    error = response.json()["error"]
    assert error["code"] == "hf_token_test_repo_not_named"
    assert error["details"]["repos"] == ["org/closed"]
    assert "Settings page" in error["details"]["fix"]
    assert [step["tool"] for step in error["details"]["next_steps"]] == [
        "forge_get_hf_token_status"
    ]
    assert hub_world.hub.calls == []  # type: ignore[attr-defined]
    # Nothing named at all: every repository is refused.
    name_for_agents(hub_world)
    response = hub_world.client.post(
        "/api/v1/hf-token/test", json={"repos": ["org/open"]}, headers=AGENT
    )
    assert response.json()["error"]["code"] == "hf_token_test_repo_not_named"
    assert hub_world.hub.calls == []  # type: ignore[attr-defined]


def test_the_operators_test_is_not_limited(hub_world: World) -> None:
    save(hub_world)
    response = hub_world.client.post(
        "/api/v1/hf-token/test", json={"repos": ["org/anything", "org/closed"]}
    )
    assert response.status_code == 200, response.text
    assert [r["repo"] for r in response.json()["repos"]] == ["org/anything", "org/closed"]


def _approval(world: World, approval_id: str, status: str, payload: dict[str, Any]) -> None:
    from datetime import UTC, datetime, timedelta

    from models.approval import Approval

    now = datetime.now(UTC)
    with world.session() as session:
        session.add(
            Approval(
                id=approval_id,
                action="gpu_start",
                executor_key="api.v1.endpoints.checkpoints.save_base_checkpoint",
                summary={},
                payload=payload,
                request_digest="0" * 64,
                requested_by="agent:forge-mcp",
                status=status,
                result={"queued": True} if status == "executed" else None,
                error={"code": "x"} if status == "failed" else None,
                decided_by=None if status == "pending" else "operator",
                created_at=now,
                expires_at=now + timedelta(hours=1),
            )
        )
        session.commit()


def test_a_repository_an_approved_request_named_may_be_tested(hub_world: World) -> None:
    save(hub_world)
    _approval(hub_world, "apr_" + "1" * 32, "executed", {"repo": "org/approved", "path": None})
    _approval(hub_world, "apr_" + "2" * 32, "executing", {"payload": {"repo": "org/run-base"}})
    _approval(hub_world, "apr_" + "3" * 32, "pending", {"repo": "org/pending"})
    _approval(hub_world, "apr_" + "4" * 32, "rejected", {"repo": "org/rejected"})
    _approval(hub_world, "apr_" + "5" * 32, "failed", {"repo": "org/failed"})
    status = hub_world.client.get("/api/v1/hf-token", headers=AGENT).json()
    assert status["agent_test_repos"] == {
        "named": [],
        "approved": ["org/approved", "org/run-base"],
    }
    response = hub_world.client.post(
        "/api/v1/hf-token/test", json={"repos": ["org/approved", "org/run-base"]}, headers=AGENT
    )
    assert response.status_code == 200, response.text
    for unapproved in ("org/pending", "org/rejected", "org/failed"):
        response = hub_world.client.post(
            "/api/v1/hf-token/test", json={"repos": [unapproved]}, headers=AGENT
        )
        assert response.json()["error"]["code"] == "hf_token_test_repo_not_named", unapproved


def test_only_the_operator_sets_the_list_and_status_serves_it(hub_world: World) -> None:
    refused = hub_world.client.put(
        "/api/v1/hf-token/test-repos", json={"repos": ["org/x"]}, headers=AGENT
    )
    assert refused.status_code == 403
    assert refused.json()["error"]["code"] == "settings_operator_only"
    assert hub_world.count("mf_hf_token_test_repos") == 0
    answer = name_for_agents(hub_world, "org/b", "org/a", "org/b")
    assert answer["agent_test_repos"] == {"named": ["org/a", "org/b"], "approved": []}
    assert hub_world.count("mf_hf_token_test_repos") == 2
    malformed = hub_world.client.put("/api/v1/hf-token/test-repos", json={"repos": ["no-slash"]})
    assert malformed.status_code == 422
    assert hub_world.count("mf_hf_token_test_repos") == 2


def test_the_live_mcp_tool_goes_through_the_gate(hub_world: World) -> None:
    """Through the LIVE registry and the real route: the tool's call is the agent's, refused."""
    from tests.support import live_mcp

    save(hub_world)
    app = hub_world.client.app
    text, is_error, seen = live_mcp.call_text(app, "forge_test_hf_token", {"repos": ["org/closed"]})
    assert seen == ["POST /api/v1/hf-token/test"]
    assert is_error and "hf_token_test_repo_not_named" in text, text
    assert hub_world.hub.calls == []  # type: ignore[attr-defined]
    name_for_agents(hub_world, "org/closed")
    text, is_error, seen = live_mcp.call_text(app, "forge_test_hf_token", {"repos": ["org/closed"]})
    assert seen == ["POST /api/v1/hf-token/test"] and not is_error, text
    assert json.loads(text)["repos"] == [
        {"repo": "org/closed", "accessible": False, "reason": "gated"}
    ]
    text, is_error, seen = live_mcp.call_text(app, "forge_get_hf_token_status", {})
    assert json.loads(text)["agent_test_repos"]["named"] == ["org/closed"]


def test_nothing_configured_is_refused_by_name(hub_world: World) -> None:
    response = hub_world.client.post("/api/v1/hf-token/test", json={})
    assert response.json()["error"]["code"] == "hf_token_not_configured", response.text


# ── leaks through errors and logs ────────────────────────────────────────────────────────


def test_a_hub_error_that_echoes_the_token_is_scrubbed(hub_world: World) -> None:
    from core.errors import Refusal
    from training.acquisition import hub

    save(hub_world)
    hub_world.hub.raise_with_token = True  # type: ignore[attr-defined]
    with pytest.raises(Refusal) as caught:
        hub.resolve_revision("org/gated", "main", token=None)
    text = f"{caught.value} {caught.value.args} {caught.value.__cause__!r}"
    assert_absent("the refusal and its cause", text)
    response = hub_world.client.get("/api/v1/hub/revision", params={"repo": "org/gated"})
    assert response.status_code >= 400
    assert_absent("GET /hub/revision error", response.text)


def test_no_log_record_carries_it(hub_world: World, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG):
        save(hub_world)
        _every_hub_path(None)
        hub_world.client.post("/api/v1/hf-token/test", json={"repos": ["org/closed"]})
        hub_world.hub.raise_with_token = True  # type: ignore[attr-defined]
        hub_world.client.get("/api/v1/hub/revision", params={"repo": "org/gated"})
        hub_world.client.delete("/api/v1/hf-token")
    assert caplog.records, "the flow logged nothing: the search proves nothing"
    for record in caplog.records:
        text = f"{record.getMessage()} {record.__dict__!r}"
        if record.exc_info:
            text += repr(record.exc_info[1]) + str(record.exc_info[1])
        assert_absent(f"log record {record.name}", text)


# ── review findings 5 and 6 (2026-12-24) ─────────────────────────────────────────────────


class RepositoryNotFoundError(Exception):
    """Named as the real client's: what a private repository reads as, anonymously."""


def test_a_saved_token_this_process_cannot_open_is_named_in_the_hub_refusal(
    hub_world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker without MIFORGE_SETTINGS_ENCRYPTION_KEY went anonymous in silence."""
    from core.errors import Refusal
    from services import hf_token
    from training.acquisition import hub

    save(hub_world)
    monkeypatch.delenv("MIFORGE_SETTINGS_ENCRYPTION_KEY")
    hf_token.forget_cache()

    def private(**_: Any) -> Any:
        raise RepositoryNotFoundError("404")

    def down(**_: Any) -> Any:
        raise RuntimeError("connection reset")

    for broken, code in ((private, "model_revision_not_found"), (down, "model_fetch_failed")):
        monkeypatch.setattr(hub_world.hub, "repo_info", broken)  # type: ignore[attr-defined]
        with pytest.raises(Refusal) as caught:
            hub.resolve_revision("org/private", "main", token=None)
        assert caught.value.code == code
        message = caught.value.message
        assert (
            "a saved hugging face token exists but this process cannot decrypt it: key_missing"
            in message.lower()
        ), message
        assert "fix: give this process" in message and "MIFORGE_SETTINGS_ENCRYPTION_KEY" in message
        assert_absent("the refusal", message)
        # An agent's request never uses the saved token, so it is not told about it.
        with pytest.raises(Refusal) as agent:
            hub.resolve_revision("org/private", "main", token=False)
        assert "cannot decrypt" not in agent.value.message


def test_a_token_that_opens_adds_no_note(hub_world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    from core.errors import Refusal
    from training.acquisition import hub

    save(hub_world)

    def down(**_: Any) -> Any:
        raise RuntimeError("connection reset")

    monkeypatch.setattr(hub_world.hub, "repo_info", down)  # type: ignore[attr-defined]
    with pytest.raises(Refusal) as caught:
        hub.resolve_revision("org/x", "main", token=None)
    assert "cannot decrypt" not in caught.value.message


def test_a_save_is_visible_at_once_in_the_same_process(hub_world: World) -> None:
    """M22: removing ``forget_cache()`` after a save leaves the old read cached for 5 s.

    Through the SERVICE, not the route: the route answers ``status()``, which re-reads fresh and
    so refreshes the cache itself - a route-level test passes with the line deleted."""
    from services import hf_token
    from tests.support.db import session_for

    assert hf_token.stored_token() is None  # cached: nothing saved
    with session_for(hub_world.engine) as session:
        hf_token.save(session, TOKEN)
    assert hf_token.stored_token() == TOKEN
    assert hf_token.source() == "settings"
    with session_for(hub_world.engine) as session:
        assert hf_token.clear(session) is True
    assert hf_token.stored_token() is None


def test_a_whoami_failure_records_only_a_closed_reason_word(hub_world: World) -> None:
    """M23: a failure is recorded as a reason word, never the Hub's text (``String(32)``)."""
    from services import hf_token
    from tests.support.db import session_for

    save(hub_world)
    long_text = "Unexpected upstream failure " + "x" * 200 + f" Bearer {TOKEN}"

    def whoami(**_: Any) -> Any:
        raise RuntimeError(long_text)

    with session_for(hub_world.engine) as session:
        answer = hf_token.check(session, whoami=whoami)
    assert answer["ok"] is False and answer["reason"] == "network"
    with hub_world.engine.connect() as conn:
        (stored,) = conn.exec_driver_sql("SELECT last_check_error FROM mf_secret_settings").one()
    assert stored == "network"
    assert stored in {"invalid", "gated", "not_found", "network"} and len(stored) <= 32
