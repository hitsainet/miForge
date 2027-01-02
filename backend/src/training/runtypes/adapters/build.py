"""Wrap a module with ``peft`` so only the adapter is trainable  (FR-008.19, FR-008.22).

**Let ``peft`` own the parts ``peft`` owns.** Its saver writes ``adapter_config.json`` and
the PEFT tensor keys (``base_model.model.<module>.lora_A.weight`` / ``.lora_B.weight``) for
free, so an adapter is loadable by standard tooling and not only by this suite (FR-008.30).
Hand-rolling LoRA to satisfy a two-file layout statement is how the directory stops being
standard - which is the defect FPRD D5 reports, one layer down.

``scaling`` is **not** a ``peft`` field. ``peft``'s behaviour *is* alpha over rank; miForge
records the rule explicitly in its own manifest so a reader can refuse a future rule it does
not implement. Do not try to make ``peft`` carry it.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from core.errors import refuse
from training.runtypes.adapters.config import AdapterConfigIn
from training.runtypes.adapters.config import validate as validate_config

log = logging.getLogger(__name__)


def assert_only_adapter_requires_grad(wrapped: Any) -> list[Any]:
    """Return the trainable parameters, having asserted the base carries none.

    **A production assertion, not a test helper.** AC14's guarantee is that the base is
    byte-unchanged after an adapter run, and the cheapest place to enforce it is at
    construction: an optimizer built over a parameter whose ``requires_grad`` is set *will*
    write to it, and the hash comparison would then find out at the end of a run instead of
    at the start of one. M9 flips a ``requires_grad`` and
    ``test_adapter_requires_grad.py`` must go red.

    Raises:
        Refusal: ``adapter_base_is_trainable`` naming the offending parameters;
            ``adapter_has_no_trainable_parameters`` when nothing is trainable at all, which
            would make every step report a falling loss of zero while the model did not move.
    """
    trainable: list[Any] = []
    leaked: list[str] = []
    for name, parameter in wrapped.named_parameters():
        if not parameter.requires_grad:
            continue
        trainable.append(parameter)
        # PEFT names every adapter tensor with a `lora_` segment. A trainable parameter
        # without one is a base tensor, and an optimizer built over it would change the
        # bytes AC14 requires to be identical.
        if "lora_" not in name:
            leaked.append(name)

    if leaked:
        raise refuse(
            "adapter_base_is_trainable",
            f"{len(leaked)} base parameter(s) carry requires_grad in an adapter run, so "
            f"the optimizer would update the base and the guarantee "
            f"- the base's bytes are unchanged - would be false. Refusing at construction "
            f"rather than discovering it from a hash comparison at the end of the run.",
            parameters=leaked[:10],
            leaked_count=len(leaked),
        )
    if not trainable:
        raise refuse(
            "adapter_has_no_trainable_parameters",
            "No parameter of the wrapped model is trainable, so every step would report a "
            "falling loss of zero while the model did not change. Check that the target "
            "modules name modules this architecture actually has.",
        )
    return trainable


@dataclass(frozen=True, slots=True)
class TargetMatch:
    """Which modules each requested target name adapts, resolved before ``peft`` sees it.

    ``peft`` matches a target name as a **suffix** of a module's dotted path, so ``out_proj``
    adapts every module whose path ends ``.out_proj`` - the attention output projection and,
    on an architecture whose other blocks reuse the name, those blocks' projections too
    (2026-12-22: 34 modules adapted where 24 were meant). Nothing reported which.
    """

    #: The full module paths handed to ``peft``, in module order.
    names: tuple[str, ...]
    #: requested target -> the full paths it matched.
    by_target: Mapping[str, tuple[str, ...]]

    def report(self) -> dict[str, Any]:
        return {
            "matched_count": len(self.names),
            "by_target": {target: len(paths) for target, paths in self.by_target.items()},
        }


def _suffix_match(path: str, target: str) -> bool:
    # peft's own rule (``check_target_module_exists``): equal, or ends with ``.<target>``.
    return path == target or path.endswith("." + target)


def match_target_modules(module: Any, target_modules: Sequence[str]) -> TargetMatch:
    """Resolve every requested target to explicit module paths, or refuse by name.

    **A target that matches modules in more than one kind of block is refused**, because a
    suffix that means two things adapts both and says nothing. The kind of block is the
    parent module's class - read from the loaded module, never from a model name or a layer
    count - and the refusal names, per kind, the qualified target (``<parent>.<target>``)
    that selects it alone, which ``peft`` matches by the same suffix rule.

    Raises:
        Refusal: ``adapter_target_unmatched`` when a target matches no module;
            ``adapter_target_ambiguous`` when one matches under several parent classes.
    """
    modules = dict(module.named_modules())
    by_target: dict[str, tuple[str, ...]] = {}
    for target in target_modules:
        paths = tuple(p for p in modules if p and _suffix_match(p, target))
        if not paths:
            raise refuse(
                "adapter_target_unmatched",
                f"The adapter target {target!r} matches no module of this model, so it "
                f"would adapt nothing. Name a module this architecture has.",
                target=target,
            )
        kinds: dict[str, list[str]] = {}
        for path in paths:
            parent_path = path.rpartition(".")[0]
            parent = modules.get(parent_path, module)
            kinds.setdefault(type(parent).__name__, []).append(path)
        if len(kinds) > 1:
            choices = {
                kind: sorted(
                    {
                        f"{p.rpartition('.')[0].rpartition('.')[2]}.{p.rpartition('.')[2]}"
                        for p in members
                    }
                )
                for kind, members in sorted(kinds.items())
            }
            raise refuse(
                "adapter_target_ambiguous",
                f"The adapter target {target!r} matches {len(paths)} modules in "
                f"{len(kinds)} kinds of block ({', '.join(sorted(kinds))}), so it would "
                f"adapt all of them. Name the block: {choices}.",
                target=target,
                matched={kind: len(members) for kind, members in sorted(kinds.items())},
                qualified=choices,
            )
        by_target[target] = paths
    names = tuple(p for p in modules if any(p in paths for paths in by_target.values()))
    return TargetMatch(names=names, by_target=by_target)


def build(module: Any, config: Any) -> tuple[Any, AdapterConfigIn]:
    """Return ``(peft-wrapped module, validated config)``.

    Raises:
        Refusal: ``adapter_config_invalid`` from validation (E-7);
            ``ml_runtime_unavailable`` when ``peft`` is not installed - **refused by name**,
            never substituted with a hand-rolled implementation, because the thing ``peft``
            buys is a directory the rest of the world can load.
    """
    validated = validate_config(config)

    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise refuse(
            "ml_runtime_unavailable",
            "peft is not installed in this process, so a low-rank adapter cannot be built. "
            "Everything else in miForge runs without it, and miForge will not "
            "hand-roll LoRA instead: peft's saver is what writes adapter_config.json and "
            "the PEFT tensor keys that make the directory loadable by standard tooling.",
            detail=str(exc),
        ) from exc

    # EXPLICIT PATHS, not suffixes: what peft adapts is what was matched and reported.
    matched = match_target_modules(module, validated.target_modules)
    lora = LoraConfig(
        r=validated.rank,
        # peft annotates `lora_alpha: int`; the vendored schema allows a float and peft
        # computes the scale as alpha / r in floating point, so a float is correct here.
        lora_alpha=validated.alpha,  # type: ignore[arg-type]
        lora_dropout=validated.dropout,
        target_modules=list(matched.names),
        # FR-028.22 / M21: pinned, so only the low-rank matrices train and the merge
        # touches no bias. "all" would make the base's biases trainable.
        bias="none",
        task_type="CAUSAL_LM",
        # FR-028.22: passed explicitly (peft's default today) and recorded in the manifest
        # as ``adapter.init``: A Kaiming-uniform, B zeros, so the adapter starts as identity.
        init_lora_weights=True,
    )
    wrapped = get_peft_model(module, lora)
    trainable = assert_only_adapter_requires_grad(wrapped)

    log.info(
        "adapter built",
        extra={
            "code": "adapter_built",
            "rank": validated.rank,
            "alpha": validated.alpha,
            "dropout": validated.dropout,
            "target_modules": list(validated.target_modules),
            "trainable_parameters": len(trainable),
            "matched_modules": matched.report(),
        },
    )
    return wrapped, validated


def count_matched_modules(
    architecture_config: Mapping[str, Any], target_modules: Sequence[str]
) -> int | None:
    """How many modules ``target_modules`` resolve to in the architecture's module tree, by
    :func:`match_target_modules` (the rule :func:`build` adapts by), on the meta device: no
    weights, no card (debt 2026-12-26 item 2: the adapter budget priced
    ``len(target_modules) x layers``).

    ``None`` when the config names no architecture this ``transformers`` can build, so the
    budget keeps its every-target-on-every-layer bound. A target that matches nothing, or
    one spanning block kinds, is refused here as :func:`build` would refuse it.
    """
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM

        from training.model_loading import build_model_from_config

        data = dict(architecture_config)
        model_type = data.pop("model_type", None)
        if not isinstance(model_type, str):
            return None
        config = AutoConfig.for_model(model_type, **data)
        with torch.device("meta"):
            model = build_model_from_config(AutoModelForCausalLM, config)
    except Exception:  # any architecture we cannot build keeps the bound
        return None
    return len(match_target_modules(model, target_modules).names)
