"""FR-027.8: the validator refuses a watchlist_limit without a block, or naming a concept the
watchlist does not hold, before anything is queued; unconfigured, the block is recorded as not
checked. Through ``_validate_loop``, the step the create and validate routes both run, so
removing its ``_validate_watchlist`` call turns these red (control in the review record)."""

from __future__ import annotations

from typing import Any

import pytest

from core.errors import Refusal
from schemas.run_definition import RunDefinition
from services import run_definition as validator
from services import watchlist_source
from services.scoring.settings import reset_scoring_settings
from tests.support import watchlist_fixtures as wf


def definition(*, watchlist: bool, concept: Any = None) -> RunDefinition:
    body: dict[str, Any] = {
        "model_source": {"mode": "load", "repo": "org/model", "revision": "main"},
        "run_type": "change",
        "run_configuration": {"learning_rate": 1e-5, "warmup_steps": 0, "batch_size": 1},
        "signal_source": {"source": "corpus"},
        "parts": [{"part_id": "part-1", "kind": "corpus"}],
        "stop_conditions": [{"condition": "step_count", "config": {"total": 4}}],
    }
    if concept is not None:
        body["stop_conditions"].append(
            {
                "condition": "watchlist_limit",
                "config": {
                    "concept": concept,
                    "bound": 1.0,
                    "direction": "above",
                    "consecutive_boundaries": 1,
                },
            }
        )
    if watchlist:
        body["watchlist"] = wf.block().model_dump(mode="json")
    return RunDefinition.model_validate(body)


@pytest.fixture
def source(monkeypatch):
    monkeypatch.setenv("ACTIVATION_SOURCE_BASE_URL", "http://source.invalid:9000")
    reset_scoring_settings()
    served = wf.served()
    real = watchlist_source._probe
    monkeypatch.setattr(watchlist_source, "_probe", lambda _t: real(served.transport()))
    yield served
    reset_scoring_settings()


def _concepts() -> list[str]:
    return [c["token"] for c in wf.served().document["watchlists"][0]["scoring"]["concepts"]]


def test_a_limit_without_a_block_is_refused() -> None:
    with pytest.raises(Refusal) as caught:
        validator._validate_loop(definition(watchlist=False, concept=0))
    assert caught.value.code == "watchlist_block_missing"


def test_an_unknown_concept_is_refused_naming_the_known_ones(source) -> None:
    with pytest.raises(Refusal) as caught:
        validator._validate_loop(definition(watchlist=True, concept=" not-a-concept"))
    assert caught.value.code == "watchlist_concept_unknown"
    assert caught.value.details["known"] == _concepts()


def test_a_known_concept_validates_and_records_the_digest(source) -> None:
    block = validator._validate_loop(definition(watchlist=True, concept=_concepts()[0]))[
        "watchlist"
    ]
    assert block["checked"] is True and len(block["watchlist_sha256"]) == 64


def test_unconfigured_is_recorded_not_checked(monkeypatch) -> None:
    monkeypatch.delenv("ACTIVATION_SOURCE_BASE_URL", raising=False)
    reset_scoring_settings()
    block = validator._validate_loop(definition(watchlist=True))["watchlist"]
    assert block["checked"] is False
    assert block["not_checked"] == "watchlist_scores_not_configured"
