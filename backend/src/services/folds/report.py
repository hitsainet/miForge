"""The fold report (feature 026, FR-026.12, .13; FTID IC-3): constructed, never assembled.

A :class:`FoldReport` takes its **measured floor** and its **folded control's figures
positionally** (as miWorkbench's ``InterventionResult`` takes its control), and its construction
refuses a report whose tolerance is not exactly :data:`TOLERANCE_MULTIPLE` times the floor, or the
float-noise minimum when that is larger (D-026-T1). So a
report without a floor, without its control, or with a tolerance picked by hand cannot exist, and
nothing downstream has to check for one.

The comparison (PD-026-4, D42), per prompt of the session's prompt set:

* **agreement:** the largest absolute difference between the reference's and the candidate's
  next-token log-probabilities over the prompt's compared token set (its ``k`` ids); within the
  tolerance or not;
* **greedy:** the reference's and the candidate's greedy decodes are identical;
* **non-vacuity:** the base differs from the reference by more than :data:`NON_VACUITY_MULTIPLE`
  times the tolerance somewhere in the set, so a fold that changes nothing (and a profile that
  does nothing) cannot pass by agreeing with the base.

A fold passes only when every prompt agrees, every greedy decode is identical, and the session is
non-vacuous. The control's figures are reported as the fold's effect in excess of the control's.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Any

#: The tolerance is this multiple of the measured noise floor (D42).
TOLERANCE_MULTIPLE = 10.0
#: The base must differ from the reference by more than this multiple of the tolerance.
NON_VACUITY_MULTIPLE = 3.0
#: The smallest tolerance a fold is ever given (operator ruling 2026-12-19, review 2 finding 8,
#: FTDD D-026-T1). A measured floor of 0 (two bit-identical scorings) would otherwise make the
#: tolerance 0, and any float-noise difference between the reference and the candidate would
#: fail an exact fold. The minimum is float noise: this fraction of the scale of the compared
#: log-probabilities (the largest magnitude the reference scored) ...
MIN_TOLERANCE_RELATIVE = 1e-6
#: ... and never less than this absolute value, because that scale can be 0 (every compared
#: token at probability 1). Log-probabilities are in nats, so 1e-6 nats is float32 noise.
MIN_TOLERANCE_ABSOLUTE = 1e-6
PROVEN = "proven"
FAILED = "failed"


@dataclass(frozen=True)
class PromptScore:
    """One prompt's scoring in one phase: log-probabilities by token id, and the greedy decode."""

    logprobs: Mapping[int, float]
    greedy: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "logprobs": {str(k): float(v) for k, v in sorted(self.logprobs.items())},
            "greedy": self.greedy,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PromptScore:
        return cls(
            logprobs={int(k): float(v) for k, v in dict(data["logprobs"]).items()},
            greedy=str(data["greedy"]),
        )


def max_difference(a: PromptScore, b: PromptScore) -> float:
    """The largest absolute log-probability difference over the ids BOTH sides scored.

    The two sides were scored over the same requested set (the provider refuses a partial
    answer), so the intersection is the set; an empty one is refused rather than read as 0."""
    shared = set(a.logprobs) & set(b.logprobs)
    if not shared:
        raise ValueError("two scorings share no token id: nothing was compared")
    return max(abs(float(a.logprobs[t]) - float(b.logprobs[t])) for t in shared)


def mean_difference(a: Sequence[PromptScore], b: Sequence[PromptScore]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("two phases scored different prompt sets")
    return sum(max_difference(x, y) for x, y in zip(a, b, strict=True)) / len(a)


@dataclass(frozen=True)
class Floor:
    """The noise floor: the base, no profile, scored, reloaded, scored again (FR-026.11)."""

    value: float
    first_sha256: str
    second_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.value, (int, float)) or not math.isfinite(self.value):
            raise ValueError("a fold report needs a measured, finite noise floor")
        if self.value < 0:
            raise ValueError("a noise floor is a distance: it cannot be negative")

    @classmethod
    def measure(
        cls,
        first: Sequence[PromptScore],
        second: Sequence[PromptScore],
        *,
        digests: tuple[str, str],
    ) -> Floor:
        if len(first) != len(second) or not first:
            raise ValueError("the two floor scorings cover different prompt sets")
        value = max(max_difference(a, b) for a, b in zip(first, second, strict=True))
        return cls(value=value, first_sha256=digests[0], second_sha256=digests[1])


@dataclass(frozen=True)
class ControlFigures:
    """The folded control, scored on the same prompts in ``candidate_control`` (FR-026.13)."""

    effect: float  # mean max-difference of the control from the base
    disagreement: float  # mean max-difference of the control from the reference

    def __post_init__(self) -> None:
        for value in (self.effect, self.disagreement):
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("the control's figures must be measured, finite numbers")


@dataclass(frozen=True)
class PromptAgreement:
    index: int
    max_difference: float
    within_tolerance: bool
    greedy_identical: bool
    k: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "max_difference": self.max_difference,
            "within_tolerance": self.within_tolerance,
            "greedy_identical": self.greedy_identical,
            "k": self.k,
        }


def logprob_scale(scores: Sequence[PromptScore]) -> float:
    """The largest log-probability magnitude in a phase: the scale the minimum is relative to."""
    return max((abs(float(v)) for p in scores for v in p.logprobs.values()), default=0.0)


def minimum_tolerance(scale: float) -> float:
    """The float-noise minimum for a comparison at ``scale`` (D-026-T1)."""
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("the log-probability scale must be a finite magnitude")
    return max(MIN_TOLERANCE_RELATIVE * scale, MIN_TOLERANCE_ABSOLUTE)


def tolerance_for(floor_value: float, minimum: float) -> float:
    """The tolerance: :data:`TOLERANCE_MULTIPLE` x the floor, never below ``minimum``."""
    return max(TOLERANCE_MULTIPLE * floor_value, minimum)


def compare(
    reference: Sequence[PromptScore], candidate: Sequence[PromptScore], *, tolerance: float
) -> tuple[PromptAgreement, ...]:
    """Every prompt: the log-probability agreement within ``tolerance`` and the greedy identity."""
    if len(reference) != len(candidate) or not reference:
        raise ValueError("the reference and the candidate scored different prompt sets")
    out = []
    for i, (ref, cand) in enumerate(zip(reference, candidate, strict=True)):
        diff = max_difference(ref, cand)
        out.append(
            PromptAgreement(
                index=i,
                max_difference=diff,
                within_tolerance=diff <= tolerance,
                greedy_identical=ref.greedy == cand.greedy,
                k=len(set(ref.logprobs) & set(cand.logprobs)),
            )
        )
    return tuple(out)


@dataclass(frozen=True)
class FoldReport:
    """The report. ``floor`` and ``control`` are positional and required (IC-3)."""

    floor: Floor
    control: ControlFigures
    _: KW_ONLY
    tolerance: float
    minimum_tolerance: float
    prompts: tuple[PromptAgreement, ...]
    non_vacuity: float  # the largest base-vs-reference difference over the set
    fold_effect: float  # mean max-difference of the fold from the base
    phases: tuple[Mapping[str, Any], ...] = ()
    dataset_version_id: str | None = None
    non_vacuity_multiple: float = NON_VACUITY_MULTIPLE
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.floor, Floor):
            raise ValueError("a fold report cannot be constructed without a measured floor")
        if not isinstance(self.control, ControlFigures):
            raise ValueError("a fold report cannot be constructed without its folded control")
        if not (
            isinstance(self.minimum_tolerance, (int, float))
            and math.isfinite(self.minimum_tolerance)
            and self.minimum_tolerance >= MIN_TOLERANCE_ABSOLUTE
        ):
            raise ValueError(
                f"the minimum tolerance must be at least {MIN_TOLERANCE_ABSOLUTE:g}, "
                f"not {self.minimum_tolerance!r}"
            )
        expected = tolerance_for(self.floor.value, self.minimum_tolerance)
        if self.tolerance != expected:
            raise ValueError(
                f"the tolerance must be {TOLERANCE_MULTIPLE:g} x the measured floor, never below "
                f"the minimum ({expected!r}), not {self.tolerance!r}"
            )
        if not self.prompts:
            raise ValueError("a fold report compares at least one prompt")

    @property
    def minimum_tolerance_applied(self) -> bool:
        """True when the minimum, not 10 x the floor, set the tolerance."""
        return self.minimum_tolerance > TOLERANCE_MULTIPLE * self.floor.value

    @property
    def within_tolerance(self) -> bool:
        return all(p.within_tolerance for p in self.prompts)

    @property
    def greedy_identical(self) -> bool:
        return all(p.greedy_identical for p in self.prompts)

    @property
    def non_vacuous(self) -> bool:
        return self.non_vacuity > self.non_vacuity_multiple * self.tolerance

    @property
    def control_excess(self) -> float:
        """The fold's effect in excess of the folded control's (BR-044)."""
        return self.fold_effect - self.control.effect

    @property
    def verdict(self) -> str:
        passed = self.within_tolerance and self.greedy_identical and self.non_vacuous
        return PROVEN if passed else FAILED

    def as_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "noise_floor": self.floor.value,
            "floor_scorings_sha256": [self.floor.first_sha256, self.floor.second_sha256],
            "tolerance": self.tolerance,
            "tolerance_multiple": TOLERANCE_MULTIPLE,
            "minimum_tolerance": self.minimum_tolerance,
            "minimum_tolerance_applied": self.minimum_tolerance_applied,
            "non_vacuity": self.non_vacuity,
            "non_vacuity_multiple": self.non_vacuity_multiple,
            "non_vacuous": self.non_vacuous,
            "within_tolerance": self.within_tolerance,
            "greedy_identical": self.greedy_identical,
            "fold_effect": self.fold_effect,
            "control": {
                "effect": self.control.effect,
                "disagreement": self.control.disagreement,
            },
            "control_excess": self.control_excess,
            "k": min(p.k for p in self.prompts),
            # Every position is scored over its whole requested set: the provider refuses a
            # partial answer (``provider_logprobs_incomplete``), so no union is ever narrowed.
            "positions": len(self.prompts),
            "prompts": [p.as_dict() for p in self.prompts],
            "phases": [dict(p) for p in self.phases],
            "dataset_version_id": self.dataset_version_id,
            **dict(self.extra),
        }


def conclude(
    *,
    floor: Floor,
    control: Sequence[PromptScore],
    base: Sequence[PromptScore],
    reference: Sequence[PromptScore],
    candidate: Sequence[PromptScore],
    phases: Sequence[Mapping[str, Any]] = (),
    dataset_version_id: str | None = None,
) -> FoldReport:
    """Every phase's scorings into the report (FTID ``conclude``)."""
    minimum = minimum_tolerance(logprob_scale(reference))
    tolerance = tolerance_for(floor.value, minimum)
    figures = ControlFigures(
        effect=mean_difference(base, control), disagreement=mean_difference(reference, control)
    )
    return FoldReport(
        floor,
        figures,
        tolerance=tolerance,
        minimum_tolerance=minimum,
        prompts=compare(reference, candidate, tolerance=tolerance),
        non_vacuity=max(max_difference(b, r) for b, r in zip(base, reference, strict=True)),
        fold_effect=mean_difference(base, candidate),
        phases=tuple(phases),
        dataset_version_id=dataset_version_id,
    )
