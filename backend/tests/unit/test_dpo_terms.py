"""DPO's beta and reference come from the run definition  (FR-028.1; F-03, M1, M8).

Before feature 028 the loss read ``getattr(batch, "beta", 0.1)`` and ``TrainingBatch`` had no
``beta``, so the value was always 0.1, and ``SIGNAL_DPO_BETA`` was read by nothing: setting it to
0.5 left the loss at 0.6968085 (findings F-03). The terms now travel in
``signal_source.dpo = {beta, reference}``, reach ``TrainingBatch.beta`` and the batch record, and
the two retired settings refuse ``dpo_setting_retired`` at pre-flight (T3).
"""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from core.errors import Refusal
from tests.support.enh018 import Tok, dpo_eq7, seq_lp, tiny
from training.objectives import dpo
from training.signals.base import (
    BatchCounts,
    DpoTerms,
    PreferenceExample,
    SourceSpec,
    TrainingBatch,
)
from training.signals.settings import (
    SignalSettings,
    refuse_retired_dpo_settings,
    require_dpo_terms,
)

PAIRS = (
    PreferenceExample("p1", "ab", "good", "bad"),
    PreferenceExample("p2", "xyz", "yes!", "a longer no"),
)


class _Table:
    """A reference that returns fixed (chosen, rejected) values: the reference model's."""

    realised = "precomputed"
    source = "precomputed"

    def __init__(self, values: dict[str, tuple[float, float]]) -> None:
        self.values = values

    def for_pair(self, example: PreferenceExample, tokenizer: object) -> tuple[float, float]:
        return self.values[example.prompt_id]


def _batch(beta: float | None) -> TrainingBatch:
    reference_model = tiny(1)
    values = {
        e.prompt_id: (
            float(seq_lp(reference_model, e.prompt, e.chosen)),
            float(seq_lp(reference_model, e.prompt, e.rejected)),
        )
        for e in PAIRS
    }
    return TrainingBatch(
        objective="dpo",
        record={},
        examples=PAIRS,
        counts=BatchCounts(admitted=2),
        reference_source="precomputed",
        tokenizer=Tok(),
        beta=beta,
        reference=_Table(values),
    )


def test_reproduces_F03() -> None:
    """beta 0.5 on the batch gives Eq. 7 at 0.5 (0.71666), not the old fixed 0.6968085."""
    policy = tiny(0)
    batch = _batch(0.5)
    policy_values = [
        (float(seq_lp(policy, e.prompt, e.chosen)), float(seq_lp(policy, e.prompt, e.rejected)))
        for e in PAIRS
    ]
    reference_values = [batch.reference.for_pair(e, None) for e in PAIRS]
    expected = dpo_eq7(policy_values, reference_values, 0.5)
    got = float(dpo.OBJECTIVE.loss(policy, batch))
    assert math.isclose(got, expected, abs_tol=1e-5)
    assert math.isclose(got, 0.71666, abs_tol=5e-5)
    assert not math.isclose(got, 0.6968085, abs_tol=1e-4)


def test_a_batch_with_no_beta_refuses_by_name() -> None:
    with pytest.raises(Refusal) as caught:
        dpo.OBJECTIVE.loss(tiny(0), _batch(None))
    assert caught.value.code == "dpo_beta_absent"


def test_a_batch_with_no_reference_refuses_by_name() -> None:
    from dataclasses import replace

    with pytest.raises(Refusal) as caught:
        dpo.OBJECTIVE.loss(tiny(0), replace(_batch(0.1), reference=None))
    assert caught.value.code == "dpo_reference_model_unavailable"


class TestTheTerms:
    def test_a_definition_with_no_dpo_block_refuses(self) -> None:
        with pytest.raises(Refusal) as caught:
            require_dpo_terms(SourceSpec(source="preference-pairs"))
        assert caught.value.code == "dpo_terms_missing"

    def test_the_block_is_returned(self) -> None:
        spec = SourceSpec(source="preference-pairs", dpo={"beta": 0.5, "reference": "precomputed"})
        assert require_dpo_terms(spec) == DpoTerms(beta=0.5, reference="precomputed")

    @pytest.mark.parametrize("beta", [0.0, -0.1, float("inf"), float("nan")])
    def test_beta_must_be_positive_and_finite(self, beta: float) -> None:
        with pytest.raises(ValidationError):
            DpoTerms(beta=beta, reference="frozen_copy")

    def test_both_terms_are_required(self) -> None:
        with pytest.raises(ValidationError):
            DpoTerms(beta=0.1)  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            DpoTerms(reference="frozen_copy")  # type: ignore[call-arg]

    def test_an_unknown_reference_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            DpoTerms(beta=0.1, reference="whatever")  # type: ignore[arg-type]


class TestTheRetiredSettings:
    def test_retired_setting_refuses(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """M8: a set ``SIGNAL_DPO_BETA`` is refused at pre-flight, naming the run field. A set
        setting that nothing reads is F-03 again."""
        monkeypatch.setenv("SIGNAL_DPO_BETA", "0.7")
        with pytest.raises(Refusal) as caught:
            refuse_retired_dpo_settings(SignalSettings())
        assert caught.value.code == "dpo_setting_retired"
        assert caught.value.details["setting"] == "SIGNAL_DPO_BETA"
        assert caught.value.details["run_field"] == "signal_source.dpo.beta"

    def test_retired_reference_setting_refuses(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SIGNAL_DPO_REFERENCE_SOURCE", "frozen_copy")
        with pytest.raises(Refusal) as caught:
            refuse_retired_dpo_settings(SignalSettings())
        assert caught.value.code == "dpo_setting_retired"
        assert caught.value.details["run_field"] == "signal_source.dpo.reference"

    def test_unset_or_blank_settings_pass(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("SIGNAL_DPO_BETA", raising=False)
        monkeypatch.setenv("SIGNAL_DPO_REFERENCE_SOURCE", "")
        refuse_retired_dpo_settings(SignalSettings(_env_file=None))  # type: ignore[call-arg]
