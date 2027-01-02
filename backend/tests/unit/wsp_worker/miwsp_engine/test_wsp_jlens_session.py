"""Feature 025 (FTASKS 4.4): a scripted session per permitted (operation, kind) pair on a J-Lens
bundle runs through the real engine to a stored patch (repair) or a read (inspect)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.support.wsp_engine import result, tool_outputs
from tests.unit.wsp_worker.miwsp_engine.test_engine_scripted import call, session
from wsp.fixture_bundle import make_lens_bundle

EDITS = {
    "jlens_layers": "W['lens_layer.2'][0, 0] += 0.5",
    "jlens_watchlist": "W['watchlist_thresholds'][0] += 0.25",
}


def _patch(run: Path) -> dict[str, Any] | None:
    path = run / "out" / "patch" / "patch.json"
    return json.loads(path.read_text()) if path.exists() else None


@pytest.mark.parametrize("kind", ["jlens_layers", "jlens_watchlist"])
def test_a_lens_repair_session_stores_a_patch(tmp_path: Path, kind: str) -> None:
    fx = make_lens_bundle(tmp_path / "bundle", kind=kind)
    steps = [
        call("python", code=EDITS[kind]),
        call("submit", answer="done", confidence=0.7),
        call("submit", answer="done", confidence=0.7),
    ]
    _ep, run, _ = session(tmp_path, fx, "repair", steps, primary_sets=["eval"])
    out = result(run)
    assert out["stop_reason"] == "submitted", (out, tool_outputs(run))
    patch = _patch(run)
    assert patch is not None
    assert {t["name"] for t in patch["tensors"]} == {EDITS[kind].split("'")[1]}


@pytest.mark.parametrize("kind", ["jlens_layers", "jlens_watchlist"])
def test_a_lens_inspect_session_reads(tmp_path: Path, kind: str) -> None:
    fx = make_lens_bundle(tmp_path / "bundle", kind=kind)
    _ep, run, _ = session(tmp_path, fx, "inspect", [call("submit", answer="read")])
    assert result(run)["stop_reason"] == "submitted"
    assert _patch(run) is None


PROGRAMS = {
    "jlens_layers": (
        "def edit(base, support):\n"
        "    j = np.array(base['lens_layer.2'])\n"
        "    j[0, 0] += np.float32(0.5)\n"
        "    return {'lens_layer.2': j.astype(base['lens_layer.2'].dtype)}\n"
    ),
    "jlens_watchlist": (
        "def edit(base, support):\n"
        "    t = np.array(base['watchlist_thresholds'])\n"
        "    t[0] += np.float32(0.25)\n"
        "    return {'watchlist_thresholds': t.astype(base['watchlist_thresholds'].dtype)}\n"
    ),
}


@pytest.mark.parametrize("kind", ["jlens_layers", "jlens_watchlist"])
def test_a_lens_program_session_stores_a_patch(tmp_path: Path, kind: str) -> None:
    fx = make_lens_bundle(tmp_path / "bundle", kind=kind)
    code = PROGRAMS[kind]
    steps = [
        call("test_program", code=code),
        call("submit_program", code=code),
        call("submit_program", code=code),
        call("submit", answer="programmed", confidence=0.6),
    ]
    _ep, run, _ = session(tmp_path, fx, "repair", steps, primary_sets=["eval"], mode="program")
    outputs = tool_outputs(run)
    patch = _patch(run)
    assert patch is not None, (result(run), outputs)
    assert {t["name"] for t in patch["tensors"]} == {code.split("'")[1]}


def test_a_watchlist_create_session_stores_a_patch(tmp_path: Path) -> None:
    fx = make_lens_bundle(tmp_path / "bundle", kind="jlens_watchlist")
    steps = [
        call("python", code="W['watchlist_directions'][:] = R['watchlist_directions'] * 2.0"),
        call("submit", answer="built", confidence=0.6),
        call("submit", answer="built", confidence=0.6),
    ]
    _ep, run, _ = session(tmp_path, fx, "create", steps, primary_sets=["eval"])
    patch = _patch(run)
    assert patch is not None, (result(run), tool_outputs(run))
    assert "watchlist_directions" in {t["name"] for t in patch["tensors"]}
