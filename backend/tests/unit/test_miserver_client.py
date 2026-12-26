"""``clients/miserver.py``: miServer's J-Lens status read (024 FR-024.8; FTID §3.3).

Unset makes no call; one GET per read, to the route the contract names; unreachable, refused and
contract-invalid are three named refusals; a base URL with a credential is refused. Control M10
(``JLENS_STATUS_PATH`` pointed at ``/api/weights/status``) turns ``test_hotupdate_fence.py`` red.
"""

from __future__ import annotations

from collections.abc import Iterator

import httpx
import pytest

from clients import miserver
from core.errors import Refusal
from tests.support.fake_miserver_jlens import (
    ScriptedMiServer,
    contract_document,
    install,
    two_armed,
)


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from core import runtime_settings
    from core.config import reset_settings

    monkeypatch.delenv("MISERVER_BASE_URL", raising=False)
    reset_settings()
    runtime_settings.reset()
    yield
    reset_settings()


@pytest.mark.parametrize("value", [None, "", "   "])
def test_unset_makes_no_call(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    """Unset, empty and blank all mean "not configured" (024 review, J7: blank was unpinned)."""
    if value is not None:
        from core.config import reset_settings

        monkeypatch.setenv("MISERVER_BASE_URL", value)
        reset_settings()
    fake = ScriptedMiServer()
    monkeypatch.setattr(miserver, "_transport", fake.transport)
    monkeypatch.setattr(miserver, "contract", contract_document)
    assert miserver.jlens_status() is None
    assert fake.requests == []


def test_one_get_per_read_to_the_contracts_route(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = install(monkeypatch)
    data = miserver.jlens_status()
    assert fake.paths() == [("GET", "/api/jlens/status")]
    assert data == two_armed()["data"]
    miserver.jlens_status()
    assert len(fake.requests) == 2


def test_the_path_is_the_contract_routes() -> None:
    method, path = miserver.JLENS_STATUS_ROUTE.split(" ", 1)
    assert (method, path) == ("GET", miserver.JLENS_STATUS_PATH)
    assert miserver.JLENS_STATUS_ROUTE in contract_document()["responses"]


def test_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, ScriptedMiServer(down=True))
    with pytest.raises(Refusal) as caught:
        miserver.jlens_status()
    assert caught.value.code == miserver.UNREACHABLE


@pytest.mark.parametrize("status", [404, 409, 503])
def test_refused_carries_the_bodys_code(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    """Every non-200 is a refusal with miServer's own code, a 4xx too (024 review, J6: a check for
    5xx alone left a 404 to fail as a shape error and lose miServer's code)."""
    body = {"success": False, "data": None, "error": {"code": "JLENS_DISABLED", "message": "x"}}
    install(monkeypatch, ScriptedMiServer(body=body, status=status))
    with pytest.raises(Refusal) as caught:
        miserver.jlens_status()
    assert caught.value.code == miserver.REFUSED
    assert caught.value.details == {
        "service": "miserver",
        "status": status,
        "miserver_code": "JLENS_DISABLED",
    }


@pytest.mark.parametrize(
    "body",
    [
        {"success": True, "error": None, "data": {"lenses": []}},  # no watchlists, no profiles
        {"success": True, "error": None, "data": None},
        ["not", "an", "object"],
    ],
)
def test_contract_invalid(monkeypatch: pytest.MonkeyPatch, body: object) -> None:
    install(monkeypatch, ScriptedMiServer(body=body, validate=False))
    with pytest.raises(Refusal) as caught:
        miserver.jlens_status()
    assert caught.value.code == miserver.CONTRACT_INVALID


def test_a_contract_without_the_route_refuses_before_any_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install(monkeypatch)
    monkeypatch.setattr(miserver, "contract", lambda: {"responses": {}, "$defs": {}})
    with pytest.raises(Refusal) as caught:
        miserver.jlens_status()
    assert caught.value.code == miserver.CONTRACT_INVALID
    assert fake.requests == []


def test_the_unvendored_contract_reads_as_contract_invalid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    monkeypatch.setenv("MIFORGE_SCHEMA_DIR", str(tmp_path))
    with pytest.raises(Refusal) as caught:
        miserver.contract()
    assert caught.value.code == miserver.CONTRACT_INVALID


def test_a_credential_in_the_url_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from core import runtime_settings

    fake = install(monkeypatch)
    real = runtime_settings.effective_settings()
    leaky = real.model_copy(update={"millm_base_url": "http://user:secret@miserver.test"})
    monkeypatch.setattr(runtime_settings, "effective_settings", lambda: leaky)
    with pytest.raises(Refusal) as caught:
        miserver.jlens_status()
    assert caught.value.code == "miserver_url_carries_credentials"
    assert "secret" not in str(caught.value)
    assert fake.requests == []


def test_no_proxy_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[httpx.Request] = []
    fake = install(monkeypatch)
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:1")
    miserver.jlens_status(
        transport=httpx.MockTransport(lambda r: (seen.append(r), fake.handle(r))[1])
    )
    assert len(seen) == 1 and seen[0].url.host == "miserver.test"
