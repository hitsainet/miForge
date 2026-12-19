"""A scripted miServer J-Lens status route (024 FR-024.8, .9; FTID IC-4).

Every answer it serves is **validated against the contract first** (the F11 rule: a fake is checked
against the real surface), so a test cannot pass on a body miServer would never send. The contract
is the vendored ``docs/schemas/miserver-answers-v1.json`` (024 task 9.2), the same document
``clients/miserver.py`` validates production answers against.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

BASE_URL = "http://miserver.test:8000"
SHA_A = "a" * 64
SHA_B = "b" * 64


def contract_document() -> dict[str, Any]:
    """The vendored contract, read from its file (tests patch ``miserver.contract`` with it)."""
    import json

    from clients import miserver
    from schemas.answers_contract import schema_dir

    return dict(json.loads((schema_dir() / miserver.CONTRACT).read_text(encoding="utf-8")))


def lens(lens_id: str, slug: str, sha: str) -> dict[str, Any]:
    """One ``JLensStatusLens`` with every field miServer's contract requires (unmounted)."""
    return {
        "lens_id": lens_id,
        "slug": slug,
        "lens_sha256": sha,
        "model": "meta-llama/Llama-3.1-8B",
        "mounted": False,
        "identity_check": None,
        "file_changed": False,
        "lens_gate": "go",
        "lens_gate_note": None,
        "overrides": {"watch": None, "intervene": None},
        "placed": {},
        "stale": False,
        "stale_reason": None,
        "uses": [],
        "validation": None,
        "workbench_override": None,
    }


def watchlist(watchlist_id: str, name: str, *, armed: bool, lens_id: str | None) -> dict[str, Any]:
    """One ``JLensStatusWatchlist`` with every field miServer's contract requires."""
    return {
        "watchlist_id": watchlist_id,
        "name": name,
        "armed": armed,
        "lens_id": lens_id,
        "stale": False,
        "stale_reason": None,
    }


def profile(
    profile_id: str, name: str, *, active: bool, lens_id: str, primitive: str = "coordinate_swap"
) -> dict[str, Any]:
    """One ``JLensStatusProfile`` with every field miServer's contract requires."""
    return {
        "profile_id": profile_id,
        "name": name,
        "active": active,
        "primitive": primitive,
        "lens_id": lens_id,
        "layers": [12],
        "identity_check": "match" if active else None,
        "lens_gate": "go",
        "override_approval_id": None,
        "stale": False,
        "stale_reason": None,
        "ungated_override": False,
    }


def status_body(
    *,
    watchlists: list[dict[str, Any]] | None = None,
    profiles: list[dict[str, Any]] | None = None,
    lenses: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """miServer's envelope around a J-Lens status, two lenses by default."""
    return {
        "success": True,
        "error": None,
        "data": {
            "served_identity": None,
            "weights_may_change": False,
            "lenses": (
                lenses
                if lenses is not None
                else [lens("lens-a", "llama-a", SHA_A), lens("lens-b", "llama-b", SHA_B)]
            ),
            "watchlists": watchlists or [],
            "profiles": profiles or [],
            "admission": {
                "projected": {"decode": 0.0, "prefill": 0.0},
                "budget": {"decode_ms_per_pass": 0.25, "prefill_ms_per_1k": 0.5, "headroom": 0.9},
            },
        },
    }


def two_armed() -> dict[str, Any]:
    """Two armed watchlists (one per lens), one disarmed, one active profile, one inactive."""
    return status_body(
        watchlists=[
            watchlist("wl-1", "refusals", armed=True, lens_id="lens-a"),
            watchlist("wl-2", "deception", armed=True, lens_id="lens-b"),
            watchlist("wl-3", "parked", armed=False, lens_id="lens-a"),
        ],
        profiles=[
            profile("pr-1", "swap-honesty", active=True, lens_id="lens-b"),
            profile("pr-2", "idle", active=False, lens_id="lens-a"),
        ],
    )


@dataclass
class ScriptedMiServer:
    body: Any = field(default_factory=two_armed)
    status: int = 200
    down: bool = False
    validate: bool = True
    requests: list[httpx.Request] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        if self.validate and self.status == 200:
            from jsonschema import Draft202012Validator

            from clients import miserver

            schema = miserver.status_schema(contract_document())
            errors = [e.message for e in Draft202012Validator(schema).iter_errors(self.body)]
            assert not errors, f"the scripted answer breaks miServer's contract: {errors}"
        return httpx.Response(self.status, json=self.body)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def paths(self) -> list[tuple[str, str]]:
        return [(r.method, r.url.path) for r in self.requests]


def install(
    monkeypatch: pytest.MonkeyPatch, fake: ScriptedMiServer | None = None
) -> ScriptedMiServer:
    """Configure ``MISERVER_BASE_URL``, the contract and the transport ``clients.miserver`` uses."""
    from clients import miserver
    from core.config import reset_settings

    fake = fake or ScriptedMiServer()
    monkeypatch.setenv("MISERVER_BASE_URL", BASE_URL)
    reset_settings()
    monkeypatch.setattr(miserver, "contract", contract_document)
    monkeypatch.setattr(miserver, "_transport", fake.transport)
    return fake
