"""The ``jlens_impact`` answer's exact shape (024 FR-024.9, FR-024.11; FTDD §8; control M16).

Ids, names, lens slugs and digests, a profile's primitive: nothing else, even when miServer sends
more (a threshold, a direction, prompt text), and never a key that claims a lens is fresh.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from services import jlens_impact
from tests.support.fake_miserver_jlens import ScriptedMiServer, install, two_armed


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from core import runtime_settings
    from core.config import reset_settings

    monkeypatch.delenv("MISERVER_BASE_URL", raising=False)
    reset_settings()
    runtime_settings.reset()
    yield
    reset_settings()


def _leaky() -> dict[str, object]:
    body = two_armed()
    for row in body["data"]["watchlists"]:
        row.update(threshold=0.7, direction="above", prompt="the user's words", fresh=True)
    for row in body["data"]["profiles"]:
        row.update(strength=4.0, vectors=[1.0], fresh=True)
    return body


def test_known_answer_has_exactly_the_public_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, ScriptedMiServer(body=_leaky()))
    answer = jlens_impact.impact()
    assert (
        set(answer)
        == jlens_impact.PUBLIC_KEYS
        == {"state", "reason", "watchlists", "profiles", "observed_at", "sentence", "next_steps"}
    )
    assert answer["state"] == "known"
    assert [set(w) for w in answer["watchlists"]] == [jlens_impact.WATCHLIST_KEYS] * 2
    assert [set(p) for p in answer["profiles"]] == [jlens_impact.PROFILE_KEYS]
    assert jlens_impact.WATCHLIST_KEYS == {"id", "name", "lens_slug", "lens_sha256"}
    assert jlens_impact.PROFILE_KEYS == {"id", "name", "primitive", "lens_slug", "lens_sha256"}
    assert "fresh" not in repr(answer) and "the user's words" not in repr(answer)


@pytest.mark.parametrize("down", [True, False])
def test_unknown_answer_has_exactly_the_public_keys(
    monkeypatch: pytest.MonkeyPatch, down: bool
) -> None:
    if down:
        install(monkeypatch, ScriptedMiServer(down=True))
    answer = jlens_impact.impact()
    assert set(answer) == jlens_impact.PUBLIC_KEYS
    assert answer["state"] == "unknown"
    assert answer["reason"] == ("miserver_unreachable" if down else "miserver_not_configured")


def test_only_armed_watchlists_and_active_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)
    answer = jlens_impact.impact()
    assert [w["id"] for w in answer["watchlists"]] == ["wl-1", "wl-2"]
    assert [p["id"] for p in answer["profiles"]] == ["pr-1"]


def test_nothing_armed_is_known_and_empty_with_no_next_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.support.fake_miserver_jlens import status_body

    install(monkeypatch, ScriptedMiServer(body=status_body()))
    answer = jlens_impact.impact()
    assert (answer["state"], answer["watchlists"], answer["profiles"]) == ("known", [], [])
    assert answer["next_steps"] == []


def test_a_refusal_names_miservers_code(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"success": False, "data": None, "error": {"code": "JLENS_DISABLED", "message": "x"}}
    install(monkeypatch, ScriptedMiServer(body=body, status=503))
    assert jlens_impact.impact()["reason"] == "miserver_refused:JLENS_DISABLED"


def test_a_programming_error_still_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    from clients import miserver

    def broken(**_: object) -> None:
        raise KeyError("a defect, not an outage")

    monkeypatch.setattr(miserver, "jlens_status", broken)
    with pytest.raises(KeyError):
        jlens_impact.impact()


@pytest.mark.parametrize("dropped", ["watchlists", "profiles"])
def test_a_status_without_a_list_is_unknown_not_nothing_armed(
    monkeypatch: pytest.MonkeyPatch, dropped: str
) -> None:
    """An answer that holds no watchlists (or profiles) list says nothing about what is armed.

    miServer's contract may declare the lists optional (046 publishes the route before 047 and
    048 add them), so the client's validation lets such an answer through. Reading it as
    ``known`` with nothing armed would tell the operator nothing goes stale (024 review, F3).
    """
    import copy

    from clients import miserver
    from tests.support.fake_miserver_jlens import contract_document

    document = copy.deepcopy(contract_document())
    status = document["$defs"]["JLensStatus"]
    status["required"] = [k for k in status["required"] if k != dropped]
    body = two_armed()
    del body["data"][dropped]
    fake = install(monkeypatch, ScriptedMiServer(body=body, validate=False))
    monkeypatch.setattr(miserver, "contract", lambda: document)
    answer = jlens_impact.impact()
    assert fake.paths() == [("GET", "/api/jlens/status")]
    assert (answer["state"], answer["reason"]) == ("unknown", jlens_impact.INCOMPLETE)
    assert answer["watchlists"] is None and answer["profiles"] is None
    assert set(answer) == jlens_impact.PUBLIC_KEYS


def test_a_refusal_the_client_does_not_name_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the three outage refusals read ``unknown``; any other refusal is a defect and raises,
    as a ``KeyError`` does (024 review, J3: catching every refusal survived)."""
    from clients import miserver
    from core.errors import Refusal, refuse

    def misconfigured(**_: object) -> None:
        raise refuse("miserver_url_carries_credentials", "a credential in the URL")

    monkeypatch.setattr(miserver, "jlens_status", misconfigured)
    with pytest.raises(Refusal) as caught:
        jlens_impact.impact()
    assert caught.value.code == "miserver_url_carries_credentials"


def test_observed_at_is_the_time_of_this_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """``observed_at`` is read now, in UTC, for both states (024 review, J12: a constant passed)."""
    from datetime import UTC, datetime

    before = datetime.now(UTC)
    unknown = jlens_impact.impact()
    install(monkeypatch)
    known = jlens_impact.impact()
    after = datetime.now(UTC)
    for answer in (unknown, known):
        observed = datetime.fromisoformat(answer["observed_at"])
        assert observed.utcoffset() is not None and observed.utcoffset().total_seconds() == 0
        assert before <= observed <= after
