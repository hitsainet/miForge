"""The reference policy DPO (and GRPO's KL term) is measured against  (FR-028.2; FTDD §4.1).

Three realisations, one interface, bound on the batch by ``tasks.bind_reference`` after
``prepare`` (FTID IC-3):

| run definition | run type | realised | memory |
|---|---|---|---|
| ``precomputed`` | any | :class:`PrecomputedReference` over a file written by
  :func:`reference_pass` before step 1 | none extra |
| ``frozen_copy`` | adapter | :class:`AdapterDisabledReference`: the policy with its adapter
  disabled, which IS the base | none |
| ``frozen_copy`` | change, create | :class:`FrozenCopyReference` over a deep copy taken
  **before** ``prepare`` (T4) | one more set of weights (budget guard) |

Before feature 028 nothing in production supplied either input, so DPO could not complete one
step outside a test (findings N-03). ``FrozenCopyReference`` and ``PrecomputedReference`` moved
here from ``dpo.py`` with their refusals.

A reference built lazily from the *current* policy would be a reference to the model as it is
now, which is no reference at all; that is why every class here is handed its weights.
"""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from core.canonical import sha256_of
from core.errors import refuse
from training.objectives.base import torch_module
from training.signals.base import PreferenceExample

#: The file a ``precomputed`` reference pass writes, under ``<log_root>/<run_id>/``.
REFERENCE_FILE = "reference_logprobs.jsonl"

#: The run's ORIGINAL starting weights hash, written at the first attempt beside the reference
#: file, so a continue (same run id, weights now a checkpoint's) still measures against the
#: weights the run started from (028 review round 1).
ORIGIN_FILE = "reference_origin.json"

#: The header keys that must match for a file to stand for this run's reference.
HEADER_KEYS = ("reference_sha256", "tokenizer_sha256", "pairs_part")


@runtime_checkable
class ReferencePolicy(Protocol):
    """Where a pair's (or a completion's) reference log-probabilities come from."""

    #: ``frozen_copy`` | ``adapter_disabled`` | ``precomputed``: what the batch record states.
    realised: str
    #: The starting weights hash the reference stands for, or ``None`` when unknown.
    sha256: str | None

    def for_pair(self, example: PreferenceExample, tokenizer: Any) -> tuple[Any, Any]:
        """``(chosen logprob, rejected logprob)`` for one pair, under the reference."""
        ...


def pair_key(example: PreferenceExample) -> str:
    """A pair's identity in a reference file: sha256 of canonical {prompt_id, prompt, chosen,
    rejected}. The text is hashed, never written."""
    return sha256_of(
        {
            "prompt_id": example.prompt_id,
            "prompt": example.prompt,
            "chosen": example.chosen,
            "rejected": example.rejected,
        }
    )


@contextmanager
def scoring(module: Any) -> Iterator[None]:
    """A reference forward: ``providers.model_handle.scoring_mode`` (``eval()``, each submodule's
    ``training`` flag restored after, T9) under ``no_grad``. One mode switch for generation, in-run
    scoring and the reference (FR-028.14)."""
    from providers.model_handle import scoring_mode

    torch = torch_module()
    with scoring_mode(module), torch.no_grad():
        yield


def _logprob(model: Any, tokenizer: Any, prompt: str, completion: str, per_token: bool) -> Any:
    from training.objectives.dpo import sequence_logprob

    return sequence_logprob(model, tokenizer, prompt, completion, per_token=per_token)


class FrozenCopyReference:
    """A frozen parameter set held beside the policy: the starting weights of a change or
    create run, copied before ``prepare``.

    The copy is made **once**, by whoever holds the parameters, and handed here. This class
    does not create it.
    """

    realised = "frozen_copy"
    source = "frozen_copy"

    def __init__(self, model: Any, *, sha256: str | None = None) -> None:
        if model is None:
            raise refuse(
                "dpo_reference_model_unavailable",
                "The reference is 'frozen_copy' and no frozen parameter set was supplied. "
                "The copy is taken from the model as it was before the run and held beside "
                "it; taking it from the model as it is now would compare the policy with "
                "itself.",
            )
        self._model = model
        self.sha256 = sha256

    def logprob(
        self, tokenizer: Any, prompt: str, completion: str, *, per_token: bool = False
    ) -> Any:
        with scoring(self._model):
            return _logprob(self._model, tokenizer, prompt, completion, per_token)

    def for_pair(self, example: PreferenceExample, tokenizer: Any) -> tuple[Any, Any]:
        return (
            self.logprob(tokenizer, example.prompt, example.chosen),
            self.logprob(tokenizer, example.prompt, example.rejected),
        )


class AdapterDisabledReference:
    """The policy with its adapter disabled: exactly the base an adapter run started from,
    with no second copy of the weights. ``disable_adapter()`` exists on ``PeftModel`` only, so
    the type is checked (T5)."""

    realised = "adapter_disabled"
    source = "frozen_copy"

    def __init__(self, model: Any, *, sha256: str | None = None) -> None:
        from peft import PeftModel

        if not isinstance(model, PeftModel):
            raise refuse(
                "dpo_reference_model_unavailable",
                f"An adapter run's reference is the base with the adapter disabled, and the "
                f"module this run trains is a {type(model).__name__}, not a peft model, so "
                f"there is no adapter to disable.",
                module_type=type(model).__name__,
            )
        self._model = model
        self.sha256 = sha256

    def logprob(
        self, tokenizer: Any, prompt: str, completion: str, *, per_token: bool = False
    ) -> Any:
        with self._model.disable_adapter(), scoring(self._model):
            return _logprob(self._model, tokenizer, prompt, completion, per_token)

    def for_pair(self, example: PreferenceExample, tokenizer: Any) -> tuple[Any, Any]:
        return (
            self.logprob(tokenizer, example.prompt, example.chosen),
            self.logprob(tokenizer, example.prompt, example.rejected),
        )


class PrecomputedReference:
    """Reference log-probabilities computed **before the run** started, by
    :func:`reference_pass`, keyed by :func:`pair_key`.

    A pair arriving without them is **refused**: computing them from the policy instead would
    compare the policy with itself.
    """

    realised = "precomputed"
    source = "precomputed"

    def __init__(
        self, table: Mapping[str, tuple[float, float]] | None = None, *, sha256: str | None = None
    ) -> None:
        self._table = dict(table or {})
        self.sha256 = sha256

    def for_pair(self, example: PreferenceExample, tokenizer: Any) -> tuple[Any, Any]:
        del tokenizer
        found = self._table.get(pair_key(example))
        if found is not None:
            return found
        chosen = example.reference_chosen_logp
        rejected = example.reference_rejected_logp
        if chosen is None or rejected is None:
            raise refuse(
                "dpo_reference_logprobs_missing",
                "The reference is 'precomputed' and this pair has no reference "
                "log-probabilities in the run's reference file. Refusing rather than "
                "computing them from the policy: that would compare the policy with itself, "
                "which removes the reference term entirely while the loss keeps falling.",
                prompt_id=example.prompt_id,
            )
        return chosen, rejected


# ------------------------------------------------------------------ the precomputed pass


def reference_pass(
    model: Any,
    tokenizer: Any,
    pairs: Iterable[PreferenceExample],
    *,
    path: Path,
    header: Mapping[str, Any],
) -> int:
    """Write every pair's reference log-probabilities to ``path``; return the pair count.

    Written under a temporary name and moved into place, so a killed pass leaves no file a
    continue could mistake for a complete one. Line 1 is the header
    ``{reference_sha256, tokenizer_sha256, pairs_part, count}``; each row is
    ``{pair_key, chosen, rejected}``. No prompt or completion text is written.
    """
    rows: list[dict[str, Any]] = []
    with scoring(model):
        for example in pairs:
            chosen = _logprob(model, tokenizer, example.prompt, example.chosen, False)
            rejected = _logprob(model, tokenizer, example.prompt, example.rejected, False)
            rows.append(
                {
                    "pair_key": pair_key(example),
                    "chosen": float(chosen),
                    "rejected": float(rejected),
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({**dict(header), "count": len(rows)}, sort_keys=True) + "\n")
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return len(rows)


def load_reference(path: Path, header: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    """The table in ``path``, refusing ``dpo_reference_stale`` unless its header stands for
    this run's starting weights, tokenizer and pairs part."""
    lines = path.read_text(encoding="utf-8").splitlines()
    found = json.loads(lines[0]) if lines else {}
    mismatched = [key for key in HEADER_KEYS if found.get(key) != header.get(key)]
    if mismatched:
        raise refuse(
            "dpo_reference_stale",
            f"The reference file {path.name} was computed for other "
            f"{', '.join(mismatched)} than this run starts from, so its log-probabilities are "
            f"not this run's reference. A continue cannot recompute it: the weights it holds "
            f"are a checkpoint's, not the run's starting weights. Start a new run from the "
            f"starting weights to compute a new reference.",
            mismatched=mismatched,
        )
    table: dict[str, tuple[float, float]] = {}
    for line in lines[1:]:
        row = json.loads(line)
        table[row["pair_key"]] = (float(row["chosen"]), float(row["rejected"]))
    return table


# ------------------------------------------------------------------ the original weights


def unavailable_on_continue(reference: str, why: str) -> Any:
    """``dpo_reference_unavailable_on_continue``: a continue whose reference would have to be
    rebuilt from the checkpoint it resumes, which is the policy at step N, not the start."""
    advice = "Start a new run from the starting weights"
    if reference != "precomputed":
        advice += (
            ", defined with reference 'precomputed' if it must be continued later: a "
            "continue reuses that file"
        )
    return refuse(
        "dpo_reference_unavailable_on_continue",
        f"This continue's reference is '{reference}', which must be the run's ORIGINAL "
        f"starting weights, and {why} Refusing rather than taking the reference from the "
        f"checkpoint being resumed: that is the policy partway through, and the loss would "
        f"measure the run against itself. {advice}.",
        reference=reference,
    )


def record_origin(log_dir: Path, starting_sha256: str | None) -> None:
    """Write the run's starting weights hash at its first attempt."""
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / ORIGIN_FILE).write_text(
        json.dumps({"reference_sha256": starting_sha256}, sort_keys=True), encoding="utf-8"
    )


def read_origin(log_dir: Path, reference: str) -> str | None:
    """The starting weights hash the first attempt recorded, or refuse on a continue."""
    path = log_dir / ORIGIN_FILE
    if not path.exists():
        raise unavailable_on_continue(
            reference, "the first attempt recorded no starting weights hash for it."
        )
    value = json.loads(path.read_text(encoding="utf-8")).get("reference_sha256")
    return None if value is None else str(value)


# ------------------------------------------------------------------ binding helpers


def requested(signal_source: Mapping[str, Any] | Any) -> str | None:
    """The reference a source spec (or its definition block) asks for, or ``None``."""
    if isinstance(signal_source, Mapping):
        dpo, grpo = signal_source.get("dpo"), signal_source.get("grpo")
        if isinstance(dpo, Mapping):
            return str(dpo.get("reference")) if dpo.get("reference") else None
        if isinstance(grpo, Mapping) and grpo.get("reference") and grpo.get("kl_coefficient"):
            return str(grpo["reference"])
        return None
    dpo, grpo = getattr(signal_source, "dpo", None), getattr(signal_source, "grpo", None)
    if dpo is not None:
        return str(dpo.reference)
    if grpo is not None and grpo.reference is not None and grpo.kl_coefficient > 0:
        return str(grpo.reference)
    return None


def needs_reference_copy(signal_source: Mapping[str, Any] | Any, run_type: str) -> bool:
    """Whether the run holds a second set of weights: ``frozen_copy`` on change/create."""
    from training import runtypes

    return requested(signal_source) == "frozen_copy" and runtypes.holds_reference_copy(run_type)


def frozen_copy(module: Any) -> Any:
    """A frozen deep copy of ``module``: no gradients, ``eval()``, same device. Taken before
    ``prepare`` (T4): ``get_peft_model`` wraps in place, so a copy after it holds adapters."""
    clone = copy.deepcopy(module)
    clone.requires_grad_(False)
    clone.eval()
    return clone
