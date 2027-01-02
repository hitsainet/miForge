"""A malformed definition is a list of failures, never a 500 (found live, 2026-11-28).

``forge_validate_run`` / ``POST /runs/validate`` answered ``500 internal_error`` when
``model_source`` was ``{}`` or ``run_configuration`` lacked its required fields. Step 5
(``_live_budget``) builds ``AcquisitionSpec`` and ``RunConfig`` from the submitted dicts, and
their pydantic ``ValidationError`` escaped, because the validator catches only ``Refusal``.
The documented answer is 200 with ``ok: false`` and every failure named. Step 5 now refuses
``run_definition_fields_invalid``, naming each field of BOTH objects in one failure, and never
echoes a submitted value (pydantic's ``input`` is left out).

The route runs for real: only the part and optional-service steps (other features' fixtures)
and the device resolution are stubbed, as in ``test_agent_hub_anonymous.py``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.support.approval_world import services_answer

ROUTE = "/api/v1/runs/validate"
ECHO_MARKER = "never-echo-this-submitted-value"


def definition(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model_source": {"mode": "load", "repo": "org/model", "revision": "main"},
        "run_type": "change",
        "run_configuration": {"learning_rate": 1e-5, "warmup_steps": 0, "batch_size": 1},
        "signal_source": {"source": "corpus"},
        "parts": [{"part_id": "part-1", "kind": "corpus"}],
        "stop_conditions": [{"condition": "step_count", "config": {"total": 4}}],
    }
    body.update(overrides)
    return body


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    from api.app import create_app
    from api.deps import session_dependency
    from core import runtime_settings
    from core.config import reset_settings
    from packs.settings import reset_pack_settings
    from services import acquisition as acquisition_service
    from services import run_definition as validator
    from tests.support.db import migrated_engine, session_for

    for name, sub in (
        ("CHECKPOINT_ROOT", "checkpoints"),
        ("TRAINER_STATE_ROOT", "trainer-state"),
        ("PARTS_ROOT", "parts"),
        ("PACKS_ROOT", "packs"),
    ):
        monkeypatch.setenv(name, str(tmp_path / sub))
    for name in ("MISERVER_BASE_URL", "MIDATAWORKS_BASE_URL", "MISERVER_TRAINER_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    reset_settings()
    reset_pack_settings()
    runtime_settings.reset()
    monkeypatch.setattr(validator, "_live_parts", lambda *a, **k: {"source": "parts", "parts": []})
    monkeypatch.setattr(validator, "_live_services", services_answer)
    monkeypatch.setattr(validator, "_live_worker_start", lambda *a, **k: None)
    monkeypatch.setattr(acquisition_service, "resolve_submit_device", lambda request: None)

    def no_hub(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a malformed definition must refuse before the Hub pre-flight")

    monkeypatch.setattr(acquisition_service, "preflight", no_hub)

    engine = migrated_engine(tmp_path / "db")
    app = create_app()

    def override() -> Iterator[Any]:
        with session_for(engine) as session:
            yield session

    app.dependency_overrides[session_dependency] = override
    yield TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides.clear()
    engine.dispose()
    runtime_settings.reset()
    reset_settings()
    reset_pack_settings()


def _budget_failure(body: dict[str, Any]) -> dict[str, Any]:
    assert body["ok"] is False, body
    failures = [f for f in body["failures"] if f["step"] == "budget"]
    assert len(failures) == 1, body["failures"]
    return failures[0]


def _fields(failure: dict[str, Any]) -> set[str]:
    return {entry["field"] for entry in failure["details"]["fields"]}


def test_an_empty_model_source_is_a_named_failure_not_a_500(client: TestClient) -> None:
    response = client.post(ROUTE, json=definition(model_source={}))
    assert response.status_code == 200, response.text
    failure = _budget_failure(response.json())
    assert failure["code"] == "run_definition_fields_invalid", failure
    assert {f for f in _fields(failure) if f.startswith("model_source")}, failure
    assert not {f for f in _fields(failure) if f.startswith("run_configuration")}, failure


def test_a_run_configuration_missing_fields_names_each_field(client: TestClient) -> None:
    response = client.post(ROUTE, json=definition(run_configuration={"learning_rate": 1e-5}))
    assert response.status_code == 200, response.text
    failure = _budget_failure(response.json())
    assert failure["code"] == "run_definition_fields_invalid", failure
    assert _fields(failure) == {
        "run_configuration.warmup_steps",
        "run_configuration.batch_size",
    }, failure


def test_both_objects_wrong_name_every_field_and_echo_no_value(client: TestClient) -> None:
    response = client.post(
        ROUTE,
        json=definition(
            model_source={"mode": "load", "repo": "org/model", "token": ECHO_MARKER},
            run_configuration={"learning_rate": ECHO_MARKER},
        ),
    )
    assert response.status_code == 200, response.text
    failure = _budget_failure(response.json())
    fields = _fields(failure)
    assert "model_source.token" in fields, failure
    assert {
        "run_configuration.learning_rate",
        "run_configuration.warmup_steps",
        "run_configuration.batch_size",
    } <= fields, failure
    assert ECHO_MARKER not in response.text, "the refusal echoed a submitted value"
