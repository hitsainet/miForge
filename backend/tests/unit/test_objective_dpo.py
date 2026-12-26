"""The DPO reference source: explicit, recorded, and refused when absent  (FR-002.21, E-13).

BRD-02 §9 leaves **how** open - *"keep a frozen copy in CPU RAM ... or cache reference
logprobs per batch before the run?"* - and leaving a choice open is not leaving it absent.
**Without a reference this is not a preference objective at all**: it degenerates to
preferring the chosen continuation unconditionally, and it would still produce a falling
loss. That is why every path here refuses rather than defaulting.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import pytest

from core.errors import Refusal
from training.objectives import dpo, reference
from training.signals.base import PreferenceExample, TrainingBatch


def pair(**overrides: Any) -> PreferenceExample:
    example = PreferenceExample(prompt_id="p-1", prompt="q", chosen="good", rejected="bad")
    return replace(example, **overrides) if overrides else example


class TestTheConfiguredSource:
    """Since feature 028 the source is ``signal_source.dpo.reference`` on the run definition
    (``test_dpo_terms.py``); a frozen copy is bound by the run, never built from a name."""

    def test_an_unknown_source_is_refused_rather_than_chosen_between(self) -> None:
        with pytest.raises(Refusal) as caught:
            dpo.resolve_reference("whatever")
        assert caught.value.code == "dpo_reference_source_unknown"

    def test_frozen_copy_cannot_be_built_from_a_name(self) -> None:
        """A reference built from the *current* policy would compare the policy with
        itself, which removes the reference term while the loss keeps falling."""
        with pytest.raises(Refusal) as caught:
            dpo.resolve_reference("frozen_copy")
        assert caught.value.code == "dpo_reference_model_unavailable"

    def test_frozen_copy_without_a_frozen_model_refuses(self) -> None:
        with pytest.raises(Refusal) as caught:
            reference.FrozenCopyReference(None)
        assert caught.value.code == "dpo_reference_model_unavailable"

    def test_precomputed_without_cached_values_refuses_per_pair(self) -> None:
        with pytest.raises(Refusal) as caught:
            dpo.resolve_reference("precomputed").for_pair(pair(), tokenizer=None)
        assert caught.value.code == "dpo_reference_logprobs_missing"

    def test_precomputed_returns_the_cached_values_when_they_are_there(self) -> None:
        example = pair(reference_chosen_logp=-1.0, reference_rejected_logp=-2.0)
        assert dpo.resolve_reference("precomputed").for_pair(example, tokenizer=None) == (
            -1.0,
            -2.0,
        )

    def test_precomputed_reads_its_table_by_pair_key(self) -> None:
        table = {reference.pair_key(pair()): (-3.0, -4.0)}
        assert reference.PrecomputedReference(table).for_pair(pair(), None) == (-3.0, -4.0)

    def test_each_implementation_names_what_it_realised(self) -> None:
        """A DPO loss figure is comparable with another only when both say what they were
        measured against."""
        assert reference.PrecomputedReference().realised == "precomputed"
        assert reference.FrozenCopyReference(object()).realised == "frozen_copy"

    def test_adapter_disabled_needs_a_peft_model(self) -> None:
        with pytest.raises(Refusal) as caught:
            reference.AdapterDisabledReference(object())
        assert caught.value.code == "dpo_reference_model_unavailable"


class TestTheLoss:
    def test_a_batch_naming_no_reference_source_is_refused(self) -> None:
        batch = TrainingBatch(
            objective="dpo",
            record={},
            examples=(pair(),),
            counts=_counts(),
            reference_source=None,
        )
        with pytest.raises(Refusal) as caught:
            dpo.OBJECTIVE.loss(_Model(), batch)
        assert caught.value.code == "dpo_reference_source_absent"

    def test_material_for_another_objective_is_refused(self) -> None:
        from training.signals.base import SupervisedExample

        batch = TrainingBatch(
            objective="dpo",
            record={},
            examples=(SupervisedExample(prompt_id="p", prompt="", completion="x"),),
            counts=_counts(),
            reference_source="precomputed",
        )
        with pytest.raises(Refusal) as caught:
            dpo.OBJECTIVE.loss(_Model(), batch)
        assert caught.value.code == "batch_material_mismatch"

    def test_the_sequence_logprob_is_masked_to_the_continuation(self) -> None:
        """A preference is about the continuation: including the prompt's log-probability
        would make two pairs with the same continuations but different prompts
        incomparable. Asserted on the mask the encoder produces, which is the input the
        gather uses."""
        from training.objectives.tokenize import IGNORE_INDEX, encode_example

        _ids, labels = encode_example(_Tokenizer(), "qq", "aa", policy="completion_only")
        assert labels[:2] == [IGNORE_INDEX, IGNORE_INDEX]
        assert labels[2:] != [IGNORE_INDEX, IGNORE_INDEX]


def _counts() -> Any:
    from training.signals.base import BatchCounts

    return BatchCounts(admitted=1)


class _Tokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]


class _Model:
    def parameters(self) -> list[Any]:
        return []


class TestTheReferenceFile:
    """FR-028.2: the precomputed pass writes under a temporary name with a header; a file whose
    header stands for other starting weights is refused, never reused."""

    HEADER: ClassVar[dict[str, str]] = {
        "reference_sha256": "a" * 64,
        "tokenizer_sha256": "t" * 64,
        "pairs_part": "p",
    }

    def _write(self, tmp_path: Any) -> Any:
        from tests.support.enh018 import Tok, tiny

        path = tmp_path / reference.REFERENCE_FILE
        count = reference.reference_pass(
            tiny(1),
            Tok(),
            [pair(), pair(prompt_id="p-2", chosen="yes")],
            path=path,
            header=self.HEADER,
        )
        assert count == 2
        return path

    def test_the_file_round_trips_under_its_own_header(self, tmp_path: Any) -> None:
        import json

        path = self._write(tmp_path)
        assert not list(tmp_path.glob(".*.tmp")), "the temporary name was moved into place"
        assert json.loads(path.read_text().splitlines()[0]) == {**self.HEADER, "count": 2}
        table = reference.load_reference(path, self.HEADER)
        assert set(table) == {
            reference.pair_key(pair()),
            reference.pair_key(pair(prompt_id="p-2", chosen="yes")),
        }
        assert "good" not in path.read_text(), "no pair text is written"

    @pytest.mark.parametrize("key", ["reference_sha256", "tokenizer_sha256", "pairs_part"])
    def test_a_header_for_another_run_is_stale(self, tmp_path: Any, key: str) -> None:
        path = self._write(tmp_path)
        with pytest.raises(Refusal) as caught:
            reference.load_reference(path, {**self.HEADER, key: "other"})
        assert caught.value.code == "dpo_reference_stale"
        assert caught.value.details["mismatched"] == [key]
