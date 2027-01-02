"""A merge onto a saved base takes signal source and optimizer from the ADAPTER (024 11.2 A)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.errors import Refusal
from workers import merge_tasks

OPT = {"name": "adamw", "state": "fresh"}


class _Session:
    def __init__(self, run: Any) -> None:
        self.run = run
        self.asked: list[Any] = []

    def get(self, _model: Any, key: Any) -> Any:
        self.asked.append(key)
        return self.run


def _admitted(tmp_path: Path, **doc: Any) -> dict[str, Any]:
    (tmp_path / "adapter_manifest.json").write_text(json.dumps({"run_id": "run-a", **doc}))
    return {"path": str(tmp_path), "base_checkpoint": "b:import-b:step-0", "name": "ad"}


def _base(manifest: dict[str, Any]) -> merge_tasks._LoadedBase:
    return merge_tasks._LoadedBase(object(), object(), manifest)


def test_a_trained_base_keeps_its_own(tmp_path: Path) -> None:
    base = _base({"signal_source": "reward", "optimizer": OPT})
    got = merge_tasks._merged_provenance(_Session(None), _admitted(tmp_path), base)
    assert got == ("reward", OPT)


#: A real adapter run's recorded definition (2026-12-24, ``llama-adapter-027-7-2c``'s shape):
#: the SUBMITTED definition carries ``signal_source``; the RESOLVED one has no such key.
SUBMITTED = {
    "model_source": {"local_path": "/models/base"},
    "run_type": "adapter",
    "run_configuration": {
        "learning_rate": 1e-4,
        "warmup_steps": 2,
        "batch_size": 2,
        "gradient_accumulation": 1,
    },
    "signal_source": {"source": "preference-pairs"},
    "parts": [{"part_id": "part-1", "kind": "preference-pairs"}],
    "cadences": {"test_every": 2, "retention_every": 1, "save_every": 10},
    "stop_conditions": [{"condition": "step_count", "config": {"total": 20}}],
    "domain": "legal",
    "gpu_request": "auto",
}
RESOLVED = {
    k: {}
    for k in (
        "budget",
        "domain",
        "footprint",
        "loop",
        "pack",
        "parts",
        "run_type",
        "scoring",
        "seed",
        "services",
        "submission_guards",
        "submitted_sha256",
    )
}


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The run log answers with the real shape; the writer's own reader parses it."""
    from services import run_launch

    asked: list[str] = []

    def read_definition(_session: Any, run_id: str, **_: Any) -> dict[str, Any]:
        asked.append(run_id)
        return {"run_id": run_id, "submitted": dict(SUBMITTED), "resolved": dict(RESOLVED)}

    monkeypatch.setattr(run_launch, "read_definition", read_definition)
    return asked


def test_a_saved_base_takes_the_adapter_runs(tmp_path: Path, recorded: list[str]) -> None:
    assert "signal_source" not in RESOLVED
    run = SimpleNamespace(definition_resolved=RESOLVED, definition_submitted=SUBMITTED)
    session = _Session(run)
    base = _base({"signal_source": None, "optimizer": None, "imported_from": {"source": "/d"}})
    got = merge_tasks._merged_provenance(session, _admitted(tmp_path, optimizer=OPT), base)
    assert got == ("preference-pairs", OPT)
    assert session.asked == ["run-a"]
    assert recorded == ["run-a"]


def test_a_saved_base_with_no_readable_run_refuses(tmp_path: Path, recorded: list[str]) -> None:
    base = _base({"signal_source": None, "imported_from": {"source": "/d"}})
    with pytest.raises(Refusal, match="merge_refused_saved_base_provenance_unknown"):
        merge_tasks._merged_provenance(_Session(None), _admitted(tmp_path, optimizer=OPT), base)
    assert recorded == []


def test_a_saved_base_whose_definition_is_unreadable_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core.errors import refuse
    from services import run_launch

    def missing(_session: Any, run_id: str, **_: Any) -> dict[str, Any]:
        raise refuse("run_definition_missing", "none", run_id=run_id)

    monkeypatch.setattr(run_launch, "read_definition", missing)
    run = SimpleNamespace(definition_resolved=RESOLVED)
    base = _base({"signal_source": None, "imported_from": {"source": "/d"}})
    with pytest.raises(Refusal, match="merge_refused_saved_base_provenance_unknown"):
        merge_tasks._merged_provenance(_Session(run), _admitted(tmp_path, optimizer=OPT), base)


def test_a_saved_base_with_no_adapter_optimizer_refuses(
    tmp_path: Path, recorded: list[str]
) -> None:
    run = SimpleNamespace(definition_resolved=RESOLVED)
    base = _base({"signal_source": None, "imported_from": {"source": "/d"}})
    with pytest.raises(Refusal, match="merge_refused_saved_base_provenance_unknown"):
        merge_tasks._merged_provenance(_Session(run), _admitted(tmp_path), base)


def test_perform_uses_that_rule() -> None:
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(merge_tasks._perform))
    called = {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "_merged_provenance" in called
