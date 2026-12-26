"""``objective_terms`` on the batch record, per objective  (FR-028.1, .2, .6, .7, .16).

Every key of the published ``$defs.ObjectiveTerms`` is present, null where unused, and the
record validates against ``batch-record-v1.json`` (the closed object refuses a dropped or an
invented key).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from core.thresholds import MATH_FIX_VERSION
from training.signals import batch_record
from training.signals.base import BatchCounts, SupervisedExample
from training.signals.common import label_rule, objective_terms

PARTS = [
    {
        "kind": "corpus",
        "contract_reference": {"type": "corpus", "name": "n", "version": "1"},
        "external": None,
    }
]
KEYS = {
    "beta",
    "convention",
    "kl_coefficient",
    "kl_estimator",
    "label_rule",
    "masking_policy",
    "math_fix_version",
    "reference_realised",
    "reference_sha256",
    "reference_source",
    "sampling_matches_policy",
}


def _validate(terms: dict[str, Any]) -> None:
    record = batch_record.assemble(
        source="corpus",
        prompt_ids=["a"],
        parts=PARTS,
        counts=BatchCounts(admitted=1),
        objective_terms=terms,
    )
    assert record["objective_terms"] == terms
    batch_record.validate(record)


def _spec(**blocks: Any) -> Any:
    from training.signals.base import SourceSpec

    return SourceSpec(source=blocks.pop("source", "corpus"), **blocks)


class _Ref:
    realised = "adapter_disabled"
    sha256 = "a" * 64


def test_dpo_terms() -> None:
    spec = _spec(source="preference-pairs", dpo={"beta": 0.5, "reference": "frozen_copy"})
    terms = objective_terms(
        "dpo", spec, reference=_Ref(), masking_policy=None, examples=(), generated=False
    )
    assert set(terms) == KEYS
    assert terms["convention"] == "dpo_eq7_sequence_sum"
    assert terms["beta"] == 0.5
    assert terms["reference_source"] == "frozen_copy"
    assert terms["reference_realised"] == "adapter_disabled"
    assert terms["reference_sha256"] == "a" * 64
    assert terms["kl_coefficient"] is None and terms["kl_estimator"] is None
    assert terms["masking_policy"] is None and terms["label_rule"] is None
    assert terms["sampling_matches_policy"] is None
    assert terms["math_fix_version"] == MATH_FIX_VERSION == "enh018-028"
    _validate(terms)


@pytest.mark.parametrize(
    ("params", "matches"),
    [({"temperature": 1.0, "top_p": 1.0}, True), ({"temperature": 0.7, "top_p": 1.0}, False)],
)
def test_grpo_terms(params: dict[str, float], matches: bool) -> None:
    spec = _spec(source="reward", params=params, grpo={"kl_coefficient": 0.0})
    terms = objective_terms(
        "grpo", spec, reference=None, masking_policy=None, examples=(), generated=True
    )
    assert terms["convention"] == "dr_grpo_token_sum"
    assert terms["kl_coefficient"] == 0.0 and terms["kl_estimator"] is None
    assert terms["sampling_matches_policy"] is matches
    assert terms["beta"] is None and terms["reference_source"] is None
    _validate(terms)


def test_grpo_with_kl_states_the_estimator() -> None:
    spec = _spec(source="reward", grpo={"kl_coefficient": 0.1, "reference": "frozen_copy"})
    ref = SimpleNamespace(realised="frozen_copy", sha256="b" * 64)
    terms = objective_terms(
        "grpo", spec, reference=ref, masking_policy=None, examples=(), generated=True
    )
    assert terms["kl_estimator"] == "k3"
    assert terms["reference_source"] == "frozen_copy"
    _validate(terms)


@pytest.mark.parametrize(
    ("policy", "rule"), [("whole_sequence", "all_tokens"), ("completion_only", "completion_tokens")]
)
def test_sft_terms(policy: str, rule: str) -> None:
    rows = (SupervisedExample("a", "p", "c"),)
    terms = objective_terms(
        "sft", _spec(), reference=None, masking_policy=policy, examples=rows, generated=False
    )
    assert terms["convention"] == "token_mean_completion"
    assert terms["masking_policy"] == policy
    assert terms["label_rule"] == rule
    assert terms["sampling_matches_policy"] is None
    _validate(terms)


def test_label_rule_for_chat_and_mixed_rows() -> None:
    chat = SupervisedExample("a", "", "", messages=({"role": "user", "content": "x"},))
    plain = SupervisedExample("b", "p", "c")
    assert label_rule("completion_only", (chat,)) == "assistant_spans"
    assert label_rule("completion_only", (chat, plain)) == "mixed"
    assert label_rule("whole_sequence", (chat, plain)) == "all_tokens"
    assert label_rule(None, (plain,)) is None


def test_a_record_without_terms_still_validates() -> None:
    """Optional on the record: an old record reads 'computed before ENH-018 fix 028'."""
    record = batch_record.assemble(
        source="corpus",
        prompt_ids=["a"],
        parts=PARTS,
        counts=BatchCounts(admitted=1),
    )
    assert "objective_terms" not in record
    batch_record.validate(record)


class TestRecordCarriesTheTermsOntoTheBatch:
    """``BaseSource.record`` is the one assembly every source goes through: the terms reach
    the record, and beta, the KL coefficient and the bound reference reach the batch the loss
    reads (a survivor of the 2026-12-16 controls: dropping ``kl_coefficient=`` went green)."""

    def _source(self, name: str, spec: Any, objective: str) -> Any:
        from training.signals import registry
        from training.signals.base import ResolvedSource, RunContext

        registry_source = registry.get(name)(RunContext())
        registry_source.resolved = ResolvedSource(source=name, spec=spec, objective=objective)
        return registry_source

    def test_grpo(self) -> None:
        from training.signals import ensure_registered

        ensure_registered()
        source = self._source(
            "reward",
            _spec(source="reward", grpo={"kl_coefficient": 0.2, "reference": "frozen_copy"}),
            "grpo",
        )
        ref = SimpleNamespace(realised="frozen_copy", sha256="c" * 64)
        source.context.reference = ref
        batch = source.record(
            examples=[SupervisedExample("a", "p", "c")], counts=BatchCounts(admitted=1)
        )
        assert batch.kl_coefficient == 0.2
        assert batch.reference is ref
        assert batch.beta is None
        assert batch.record["objective_terms"] == dict(batch.objective_terms)
        assert batch.objective_terms["reference_sha256"] == "c" * 64

    def test_dpo(self) -> None:
        from training.signals import ensure_registered

        ensure_registered()
        spec = _spec(source="preference-pairs", dpo={"beta": 0.3, "reference": "precomputed"})
        source = self._source("preference-pairs", spec, "dpo")
        batch = source.record(
            examples=[SupervisedExample("a", "p", "c")], counts=BatchCounts(admitted=1)
        )
        assert batch.beta == 0.3
        assert batch.kl_coefficient is None
        assert batch.objective_terms["reference_realised"] is None  # nothing bound

    def test_sft_writes_the_masking_policy(self) -> None:
        from training.signals import ensure_registered

        ensure_registered()
        source = self._source("corpus", _spec(), "sft")
        batch = source.record(
            examples=[SupervisedExample("a", "p", "c")],
            counts=BatchCounts(admitted=1),
            masking_policy="completion_only",
        )
        assert batch.record["objective_terms"]["masking_policy"] == "completion_only"
        assert batch.record["objective_terms"]["label_rule"] == "completion_tokens"
