"""Two validation gaps closed (2026-12-26, debt items 6 and 7).

**The scoring provider.** F4 pins ``scoring.provider`` (default ``in_process``) at the
worker's first score through ``providers.registry.pin``. A definition naming a provider not
configured here validated clean and refused ``inference_provider_unavailable`` in the
worker, after the lease. Validation's ``worker_start`` step now runs
``registry.require_resolvable`` - the same row lookup ``registry.get`` refuses with.

**The SFT masking policy.** It was read from ``SIGNAL_SFT_MASKING_POLICY`` at validate AND
again at launch, with nothing recorded, so one definition validated differently per
deployment and could train under a policy other than the one it validated with. Validation
now resolves it (the definition's ``signal_source.masking_policy`` when stated, else the
setting) into ``resolved["signal_source"]``, and the worker's source spec reads that record.
Neither present still refuses ``sft_masking_policy_not_configured`` (E-5, no default).

Through the live REST app, with the fixture of
``test_validate_runs_the_workers_start_checks.py``. Mutation controls in the branch report.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
import sqlalchemy as sa

from tests.integration.test_validate_runs_the_workers_start_checks import (  # noqa: F401
    World,
    _body,
    _refused_everywhere,
    world,
)
from training.signals.settings import reset_signal_settings


def _with_provider(name: str) -> dict[str, Any]:
    body = _body(f"calib-provider-{name}")
    body["scoring"] = {**copy.deepcopy(body["scoring"]), "provider": name}
    return body


# ------------------------------------------------------------------ the scoring provider


def test_an_unconfigured_scoring_provider_is_refused_with_the_workers_code(
    world: World,  # noqa: F811
) -> None:
    failure = _refused_everywhere(
        world, _with_provider("nojudge"), "inference_provider_unavailable"
    )
    assert failure["details"]["provider"] == "nojudge"


def test_a_configured_scoring_provider_validates(
    world: World,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROVIDER_JUDGE_BASE_URL", "http://judge.invalid:8000/v1")
    monkeypatch.setenv("PROVIDER_JUDGE_MODEL", "some-judge")
    answer = world.client.post("/api/v1/runs/validate", json=_with_provider("judge")).json()
    assert answer["ok"] is True, answer


def test_the_default_in_process_scoring_provider_validates(world: World) -> None:  # noqa: F811
    """Unbound outside the worker by design; bound before the first score."""
    answer = world.client.post("/api/v1/runs/validate", json=_with_provider("in_process")).json()
    assert answer["ok"] is True, answer


# ------------------------------------------------------------------ the masking policy


def _resolved_policy(built: World, run_id: str) -> Any:
    with built.engine.connect() as conn:
        resolved = conn.execute(
            sa.text("SELECT definition_resolved FROM mf_runs WHERE id = :id"), {"id": run_id}
        ).scalar_one()
    import json

    record = json.loads(resolved) if isinstance(resolved, str) else resolved
    return record["signal_source"]["masking_policy"]


def test_the_policy_is_recorded_and_launch_uses_the_record_not_the_setting(
    world: World,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defined under ``completion_only``; the setting then changes; the worker's spec,
    built by ``run_driver.source_block`` from the record, still says ``completion_only``."""
    from training.run_driver import source_block
    from training.signals.base import SourceSpec

    answer = world.client.post("/api/v1/runs/validate", json=_body("calib-policy")).json()
    assert answer["ok"] is True, answer
    assert answer["resolved"]["signal_source"] == {"masking_policy": "completion_only"}
    defined = world.client.post("/api/v1/runs/define", json=_body("calib-policy"))
    assert defined.status_code in (200, 201, 202), defined.text
    assert _resolved_policy(world, "calib-policy") == "completion_only"

    monkeypatch.setenv("SIGNAL_SFT_MASKING_POLICY", "whole_sequence")
    reset_signal_settings()
    from services.run_definition import RunDefinition

    definition = RunDefinition(**_body("calib-policy"))
    spec = SourceSpec(
        **source_block(definition, {"signal_source": {"masking_policy": "completion_only"}})
    )
    assert spec.masking_policy == "completion_only"


def test_the_source_trains_on_the_spec_policy_over_the_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training.signals.base import SourceSpec
    from training.signals.corpus import CorpusSource

    monkeypatch.setenv("SIGNAL_SFT_MASKING_POLICY", "whole_sequence")
    reset_signal_settings()
    try:
        source = CorpusSource()
        assert source.masking_policy(SourceSpec(source="corpus")) == "whole_sequence"
        spec = SourceSpec(source="corpus", masking_policy="completion_only")
        assert source.masking_policy(spec) == "completion_only"
    finally:
        monkeypatch.undo()
        reset_signal_settings()


def test_a_stated_policy_validates_on_a_deployment_without_the_setting(
    world: World,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SIGNAL_SFT_MASKING_POLICY", raising=False)
    reset_signal_settings()
    body = _body("calib-stated")
    body["signal_source"] = {**body["signal_source"], "masking_policy": "whole_sequence"}
    answer = world.client.post("/api/v1/runs/validate", json=body).json()
    assert answer["ok"] is True, answer
    assert answer["resolved"]["signal_source"] == {"masking_policy": "whole_sequence"}


def test_no_policy_anywhere_is_still_refused(
    world: World,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SIGNAL_SFT_MASKING_POLICY", raising=False)
    reset_signal_settings()
    _refused_everywhere(world, _body("calib-none"), "sft_masking_policy_not_configured")


def test_an_invalid_stated_policy_is_refused_by_field(world: World) -> None:  # noqa: F811
    body = _body("calib-bad-policy")
    body["signal_source"] = {**body["signal_source"], "masking_policy": "everything"}
    failure = _refused_everywhere(world, body, "run_definition_fields_invalid")
    assert [f["field"] for f in failure["details"]["fields"]] == ["signal_source.masking_policy"]


def test_the_corpus_batch_records_the_spec_policy_not_the_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The batch the corpus source yields names the recorded policy (its ``next`` call)."""
    from types import SimpleNamespace

    from training.signals.base import SourceSpec
    from training.signals.corpus import CorpusSource

    monkeypatch.setenv("SIGNAL_SFT_MASKING_POLICY", "whole_sequence")
    reset_signal_settings()
    try:
        source = CorpusSource()
        source.resolved = SimpleNamespace(  # type: ignore[assignment]
            spec=SourceSpec(source="corpus", batch_size=1, masking_policy="completion_only")
        )
        recorded: dict[str, Any] = {}
        monkeypatch.setattr(source, "check_cancelled", lambda: None)
        monkeypatch.setattr(source, "_row_stream", lambda: iter([("p1", {})]))
        monkeypatch.setattr(source, "_example", lambda pid, row: (object(), "tmpl"))
        monkeypatch.setattr(source, "handle_shortfall", lambda counts, requested: None)
        monkeypatch.setattr(source, "record", lambda **kw: recorded.update(kw))
        source.next()
        assert recorded["masking_policy"] == "completion_only"
    finally:
        monkeypatch.undo()
        reset_signal_settings()
