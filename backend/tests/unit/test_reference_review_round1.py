"""028 review round 1 (2026-12-16): the reference and KL paths no earlier test could fail.

Each test here was written against a mutation that survived the 028-1 review
(``0xcc/reviews/028_implementation_controls_2026-12-16.md``, "Review round 1"):

- M04: ``AdapterDisabledReference.logprob`` without ``disable_adapter()``. Every adapter fixture
  had ``lora_B = 0``, so the adapter changed nothing and the policy WAS the base.
- M02 / M03: GRPO's KL term averaged instead of summed, and ``rho``'s sign flipped. Pinned by a
  known value against an independent float64 loop (FTID §5), as DPO's Eq. 7 is.
- M18 / M12: ``reference.requested`` with a ``grpo`` block, for the bound reference and for the
  Mapping form the budget step reads.
- M09 / M10: the precomputed pass without ``scoring`` and the adapter pass without
  ``disable_adapter``.
- Decision 5: a GRPO definition with no ``grpo`` block runs with KL off and records 0.
"""

from __future__ import annotations

import json
import logging
import math
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from core.errors import Refusal
from tests.support.enh018 import Tok, ids_of, seq_lp, tiny
from training import tasks
from training.objectives import grpo
from training.objectives import reference as reference_module
from training.objectives.dpo import sequence_logprob
from training.objectives.reference import AdapterDisabledReference, FrozenCopyReference
from training.signals.base import BatchCounts, PreferenceExample, SourceSpec, TrainingBatch
from training.signals.common import objective_terms
from training.signals.reward import group

GRPO_KL = {"kl_coefficient": 0.1, "reference": "frozen_copy"}


def _lora(dropout: float = 0.0, seed: int = 1) -> Any:
    """A peft model over ``tiny(seed)`` with NON-ZERO ``lora_B``, so the adapter changes the
    output and "adapter disabled" is distinguishable from "adapter on"."""
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(
        tiny(seed=seed),
        LoraConfig(r=4, lora_alpha=8, lora_dropout=dropout, target_modules=["q_proj", "v_proj"]),
    )
    torch.manual_seed(11)
    for name, param in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std=0.5)
    return model


# ------------------------------------------------------------------ M04


def test_the_disabled_adapter_reference_is_the_base_not_the_policy() -> None:
    model = _lora()
    model.eval()
    base = tiny(seed=1)
    reference = AdapterDisabledReference(model)
    got = float(reference.logprob(Tok(), "abc", "defgh"))
    policy = float(sequence_logprob(model, Tok(), "abc", "defgh"))
    expected = float(seq_lp(base, "abc", "defgh"))
    assert got == pytest.approx(expected, rel=1e-5, abs=1e-5)
    assert abs(got - policy) > 1e-3, "the fixture's adapter must change the output"


# ------------------------------------------------------------------ M02, M03


def _token_lps(model: Any, prompt: str, completion: str) -> list[float]:
    """Per-token log p(completion_t | ...), float64, a plain loop (shares no objective code)."""
    ids = ids_of(prompt + completion)
    logits = model(input_ids=torch.tensor([ids])).logits[0].double()
    return [
        float(torch.log_softmax(logits[t - 1], -1)[ids[t]])
        for t in range(max(len(prompt), 1), len(ids))
    ]


def grpo_with_kl(
    policy: Any,
    reference: Any,
    prompt: str,
    completions: list[str],
    scores: list[float],
    beta: float,
) -> float:
    """FTID §5: ``(1/N) sum_i sum_t (-A_i log pi_it + beta k3_it)``, ``k3 = e^rho - rho - 1``,
    ``rho = log pi_ref - log pi_theta``. Independent of ``training.objectives``."""
    mean = sum(scores) / len(scores)
    total = 0.0
    for completion, score in zip(completions, scores, strict=True):
        advantage = score - mean
        pol = _token_lps(policy, prompt, completion)
        ref = _token_lps(reference, prompt, completion)
        for p, r in zip(pol, ref, strict=True):
            rho = r - p
            total += -advantage * p + beta * (math.exp(rho) - rho - 1.0)
    return total / len(completions)


def _grpo_batch(g: Any, kl: float, reference: Any) -> TrainingBatch:
    return TrainingBatch(
        objective="grpo",
        record={},
        examples=(g,),
        counts=BatchCounts(admitted=1),
        tokenizer=Tok(),
        kl_coefficient=kl,
        reference=reference,
    )


def test_grpo_with_kl_matches_an_independent_loop() -> None:
    completions = ["cd", "a much longer one", "xyz"]
    scores = [0.2, 0.9, 0.4]
    policy, ref_model = tiny(0), tiny(1)
    g = group("p", "ab", completions, scores)
    loss = grpo.OBJECTIVE.loss(policy, _grpo_batch(g, 0.5, FrozenCopyReference(ref_model)))
    expected = grpo_with_kl(policy, ref_model, "ab", completions, scores, 0.5)
    assert float(loss) == pytest.approx(expected, rel=1e-5)


# ------------------------------------------------------------------ M18, M12


class _Context(SimpleNamespace):
    pass


def _source(spec: SourceSpec, pairs: list[PreferenceExample] | None = None) -> Any:
    parts = [SimpleNamespace(reference={"part_id": "p1"})]
    return SimpleNamespace(
        context=_Context(reference=None),
        resolved=SimpleNamespace(spec=spec),
        require_resolved=lambda: SimpleNamespace(parts=parts),
        reference_pairs=lambda: list(pairs or []),
    )


class TestGrpoReferenceIsRequested:
    def test_the_mapping_form(self) -> None:
        assert reference_module.requested({"source": "reward", "grpo": GRPO_KL}) == "frozen_copy"
        assert reference_module.needs_reference_copy(
            {"source": "reward", "grpo": GRPO_KL}, "change"
        )
        off = {"source": "reward", "grpo": {"kl_coefficient": 0.0}}
        assert reference_module.requested(off) is None

    def test_the_spec_form(self) -> None:
        spec = SourceSpec(source="reward", grpo=GRPO_KL)
        assert reference_module.requested(spec) == "frozen_copy"
        assert reference_module.requested(SourceSpec(source="reward")) is None

    @pytest.mark.parametrize(
        ("run_type", "cls"),
        [("change", FrozenCopyReference), ("adapter", AdapterDisabledReference)],
    )
    def test_bind_reference_binds_the_grpo_reference(
        self, tmp_path: Path, run_type: str, cls: type
    ) -> None:
        spec = SourceSpec(source="reward", grpo=GRPO_KL)
        source = _source(spec)
        module = _lora() if run_type == "adapter" else tiny(0)
        frozen = tasks.frozen_reference(source, SimpleNamespace(module=module), run_type)
        assert (frozen is not None) is (run_type == "change")
        bound = tasks.bind_reference(
            source,
            module,
            frozen,
            starting_sha256="a" * 64,
            tokenizer=Tok(),
            run_type=run_type,
            log_dir=tmp_path,
        )
        assert isinstance(bound, cls)
        assert source.context.reference is bound
        assert bound.sha256 == "a" * 64


# ------------------------------------------------------------------ M09, M10

PAIRS = [
    PreferenceExample(prompt_id="1", prompt="ab", chosen="good", rejected="bad one"),
    PreferenceExample(prompt_id="2", prompt="cd", chosen="yes", rejected="no!"),
]


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()[1:]]


def test_the_reference_pass_runs_with_dropout_off(tmp_path: Path) -> None:
    model = _lora(dropout=0.5)
    model.train()
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    reference_module.reference_pass(model, Tok(), PAIRS, path=first, header={})
    reference_module.reference_pass(model, Tok(), PAIRS, path=second, header={})
    assert _rows(first) == _rows(second)
    assert model.training is True


def test_the_adapter_precomputed_reference_is_the_base(tmp_path: Path) -> None:
    model = _lora()
    model.eval()
    base = tiny(seed=1)
    spec = SourceSpec(source="preference-pairs", dpo={"beta": 0.1, "reference": "precomputed"})
    bound = tasks.bind_reference(
        _source(spec, PAIRS),
        model,
        None,
        starting_sha256="a" * 64,
        tokenizer=Tok(),
        run_type="adapter",
        log_dir=tmp_path,
    )
    for example in PAIRS:
        chosen, rejected = bound.for_pair(example, Tok())
        assert chosen == pytest.approx(
            float(seq_lp(base, example.prompt, example.chosen)), rel=1e-5, abs=1e-5
        )
        assert rejected == pytest.approx(
            float(seq_lp(base, example.prompt, example.rejected)), rel=1e-5, abs=1e-5
        )
        assert (
            abs(chosen - float(sequence_logprob(model, Tok(), example.prompt, example.chosen)))
            > 1e-3
        )


# ------------------------------------------------------------------ decision 5


def test_a_grpo_definition_without_a_block_records_kl_zero() -> None:
    terms = objective_terms(
        "grpo",
        SourceSpec(source="reward"),
        reference=None,
        masking_policy=None,
        examples=(),
        generated=True,
    )
    assert terms["kl_coefficient"] == 0.0
    assert terms["kl_estimator"] is None
    assert terms["reference_source"] is None
    g = group("p", "ab", ["cd", "xyz"], [0.2, 0.9])
    loss = grpo.OBJECTIVE.loss(tiny(0), _grpo_batch(g, terms["kl_coefficient"], None))
    assert torch.isfinite(loss)


# ------------------------------------------------------------------ item 7


def test_a_conversation_opening_on_an_assistant_turn_is_refused() -> None:
    from training.objectives.tokenize import encode_messages

    with pytest.raises(Refusal) as caught:
        encode_messages(
            Tok(),
            [
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
            ],
            policy="completion_only",
            row="r1",
        )
    assert caught.value.code == "example_opens_with_assistant"
    assert caught.value.details["row"] == "r1"


@pytest.mark.parametrize("setting", ["SIGNAL_DPO_BETA", "SIGNAL_DPO_REFERENCE_SOURCE"])
def test_a_retired_setting_is_warned_at_startup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, setting: str
) -> None:
    from training.signals import settings as settings_module

    monkeypatch.delenv("SIGNAL_DPO_BETA", raising=False)
    monkeypatch.delenv("SIGNAL_DPO_REFERENCE_SOURCE", raising=False)
    monkeypatch.setenv(setting, "0.1")
    settings_module.reset_signal_settings()
    try:
        with caplog.at_level(logging.WARNING):
            warned = settings_module.warn_retired_dpo_settings()
    finally:
        settings_module.reset_signal_settings()
    assert warned == [setting]
    found = [r for r in caplog.records if getattr(r, "code", None) == "dpo_setting_retired"]
    assert len(found) == 1 and found[0].levelno == logging.WARNING
    assert getattr(found[0], "setting", None) == setting


def test_the_retired_setting_warning_is_wired_at_worker_start() -> None:
    from celery.signals import worker_ready

    from workers import celery_app

    live = [
        ref() if isinstance(ref, weakref.ReferenceType) else ref
        for _key, ref in worker_ready.receivers
    ]
    assert celery_app.retired_settings_worker_ready in live


def test_the_retired_setting_warning_is_wired_at_api_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api import app as app_module

    monkeypatch.setattr("api.sockets.asgi_app", lambda inner: inner)
    served = app_module.create_asgi_app()
    assert served.router.on_startup.count(app_module.warn_retired_settings) == 1


def test_the_stale_refusal_does_not_advise_recomputing_on_a_continue(tmp_path: Path) -> None:
    path = tmp_path / "ref.jsonl"
    reference_module.reference_pass(
        tiny(0), Tok(), PAIRS, path=path, header={"reference_sha256": "a"}
    )
    with pytest.raises(Refusal) as caught:
        reference_module.load_reference(path, {"reference_sha256": "b"})
    assert caught.value.code == "dpo_reference_stale"
    assert "recompute" not in str(caught.value).split("A continue cannot recompute")[0]
    assert "Delete it to recompute" not in str(caught.value)
