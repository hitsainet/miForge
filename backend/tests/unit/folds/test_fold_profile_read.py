"""FTASKS 2.4: the served profile is read through ``clients/miserver.jlens_profile``.

Unset makes no call; one GET to the contract's route; unreachable, refused and off-shape answers
refuse by name.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from clients import miserver
from core.errors import Refusal


def _detail() -> dict[str, Any]:
    nulls = [
        "acknowledgement",
        "activated_at",
        "activated_by",
        "approval_id",
        "budget",
        "clamp_basis",
        "counters",  # r27 (miServer G-G): null while the profile is not active
        "created_at",
        "deactivated_at",
        "deactivated_reason",
        "direction_checked_at",
        "evidence",
        "identity_check",
        "last_served_at",
        "lens_gate",
        "mount_fact",
        "override_approval_id",
        "strength",
    ]
    return {
        **dict.fromkeys(nulls),
        "active": False,
        "budget_acknowledged": False,
        "claims": [],
        "direction_basis": "unembedding_row_mean_unit",
        "scope": "write",
        "direction_check": "pass",
        "document_sha256": "d" * 64,
        "id": "jp_0123456789ab",
        "layers": [3],
        "layers_stated": True,
        "lens_id": "jl_1",
        "lens_sha256": "a" * 64,
        "name": "p",
        "positions": "all",
        "primitive": "projective_ablation",
        "requests_served": 0,
        "tokens": [{"token": "x", "ids": [1]}],
        "ungated_override": False,
    }


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from core import runtime_settings
    from core.config import reset_settings

    monkeypatch.delenv("MISERVER_BASE_URL", raising=False)
    reset_settings()
    runtime_settings.reset()
    yield
    reset_settings()


def _serve(
    monkeypatch: pytest.MonkeyPatch, handler: Any, *, configured: bool = True
) -> list[httpx.Request]:
    from core.config import reset_settings

    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    if configured:
        monkeypatch.setenv("MISERVER_BASE_URL", "http://miserver.test")
        reset_settings()
    monkeypatch.setattr(miserver, "_transport", httpx.MockTransport(record))
    return seen


def test_unset_makes_no_call(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _serve(monkeypatch, lambda r: httpx.Response(200), configured=False)
    assert miserver.jlens_profile("jp_0123456789ab") is None
    assert seen == []


def test_one_get_to_the_profile_route(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"success": True, "data": _detail(), "error": None}
    seen = _serve(monkeypatch, lambda r: httpx.Response(200, json=body))
    assert miserver.jlens_profile("jp_0123456789ab") == _detail()
    assert [(r.method, r.url.path) for r in seen] == [
        ("GET", "/api/jlens/profiles/jp_0123456789ab")
    ]


def test_unreachable_refuses_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    _serve(monkeypatch, down)
    with pytest.raises(Refusal) as e:
        miserver.jlens_profile("jp_0123456789ab")
    assert e.value.code == miserver.UNREACHABLE


def test_a_404_refuses_with_the_servers_code(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"success": False, "data": None, "error": {"code": "profile_not_found", "message": "x"}}
    _serve(monkeypatch, lambda r: httpx.Response(404, json=body))
    with pytest.raises(Refusal) as e:
        miserver.jlens_profile("jp_0123456789ab")
    assert e.value.code == miserver.REFUSED


def test_an_off_shape_answer_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = {k: v for k, v in _detail().items() if k != "lens_sha256"}
    _serve(
        monkeypatch,
        lambda r: httpx.Response(200, json={"success": True, "data": bad, "error": None}),
    )
    with pytest.raises(Refusal) as e:
        miserver.jlens_profile("jp_0123456789ab")
    assert e.value.code == miserver.CONTRACT_INVALID
