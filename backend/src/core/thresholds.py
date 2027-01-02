"""Named values that gate or label ENH-018 results (feature 028), each with its source.

``MATH_FIX_VERSION`` is the label every record computed with feature 028's corrected math carries
(E1); every E1 label is read from it, never retyped (FTID IC-5).

``REGISTER`` is the threshold register (FR-028.20, FPRD section 10): every constant that gates a
result, or that looks like a gate and is not one, with its value, unit, where it lives, what it
gates and where the value came from. ``GET /api/v1/thresholds`` and ``forge_list_thresholds``
serve it. Every live constant either reads its value from here or is asserted equal to it by
``tests/unit/test_threshold_register.py``; the WSP worker image does not ship ``core``, so its
copies are asserted equal rather than imported.

This module imports nothing from the application: the routes, the settings classes and the
tests may all import it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

#: The label every record computed with feature 028's corrected math carries (E1).
MATH_FIX_VERSION = "enh018-028"

SourceKind = Literal["paper", "operator", "convention", "measured", "to_be_measured", "not_a_gate"]
SOURCE_KINDS: tuple[SourceKind, ...] = (
    "paper",
    "operator",
    "convention",
    "measured",
    "to_be_measured",
    "not_a_gate",
)

Value = float | int | str | None


@dataclass(frozen=True)
class Source:
    """Where a value came from: its kind, a reference and the experiment that will settle it."""

    kind: SourceKind
    ref: str
    experiment: str | None = None


@dataclass(frozen=True)
class Threshold:
    """One registered value (FTDD section 5's item shape)."""

    name: str
    value: Value
    unit: str
    where: str
    gates: str
    source: Source

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "where": self.where,
            "gates": self.gates,
            "source": {
                "kind": self.source.kind,
                "ref": self.source.ref,
                "experiment": self.source.experiment,
            },
        }


REGISTER: tuple[Threshold, ...] = (
    Threshold(
        "dpo_beta",
        None,
        "coefficient",
        "run definition (preference-pairs), required",
        "the DPO loss's KL strength; no default, the operator states it",
        Source("operator", "operator states it; advice cites arXiv 2305.18290 App. B", "EXP-028-1"),
    ),
    Threshold(
        "grpo_kl_coefficient",
        None,
        "coefficient",
        "run definition (reward), required",
        "the GRPO KL penalty; no default, the operator states it",
        Source(
            "operator",
            "operator states it; advice cites arXiv 2402.03300 (0.04), 2503.20783 (0)",
            "EXP-028-1",
        ),
    ),
    Threshold(
        "reward_group_size",
        4,
        "completions per prompt",
        "training/signals/settings.py:SignalSettings.reward_group_size",
        "the GRPO group a reward advantage is normalised over",
        Source(
            "to_be_measured",
            "the threshold table of the ENH-018 training-corrections requirements",
            "EXP-028-2",
        ),
    ),
    Threshold(
        "reward_variance_epsilon",
        1e-9,
        "reward variance",
        "training/signals/settings.py:SignalSettings.reward_variance_epsilon",
        "a group whose reward variance is at or under it carries no advantage",
        Source(
            "to_be_measured",
            "the threshold table of the ENH-018 training-corrections requirements",
            "EXP-028-3",
        ),
    ),
    Threshold(
        "plateau_slope_one_sided_z",
        1.645,
        "standard normal quantile",
        "training/stop/loss_plateau.py:SLOPE_ONE_SIDED_Z",
        "slope_upper_bound's one-sided 95% confidence that the loss stopped falling",
        Source("convention", "one-sided 95%, declared"),
    ),
    Threshold(
        "retention_wilson_kappa",
        1.96,
        "standard normal quantile",
        "services/scoring/retention.py:WILSON_KAPPA",
        "the retention breach rule's Wilson 95% interval",
        Source("paper", "Brown, Cai and DasGupta 2001, Eq. 4"),
    ),
    Threshold(
        "scoring_max_prompts",
        2000,
        "prompts",
        "services/scoring/settings.py:ScoringSettings.scoring_max_prompts",
        "the most prompts one scoring pass reads",
        Source(
            "to_be_measured",
            "the threshold table of the ENH-018 training-corrections requirements",
            "EXP-028-6",
        ),
    ),
    Threshold(
        "selection_min_n_for_signals",
        5,
        "rows",
        "services/selectors/settings.py:SelectorSettings.selection_min_n_for_signals",
        "the fewest rows a selector's signals are reported over",
        Source(
            "to_be_measured",
            "the threshold table of the ENH-018 training-corrections requirements",
            "EXP-028-7",
        ),
    ),
    Threshold(
        "wsp_bootstrap_b",
        2000,
        "resamples",
        "wsp/settings.py:WSPSettings.wsp_bootstrap_b",
        "the WSP verdict's bootstrap interval",
        Source("paper", "arXiv 2612.10537, 2612.15908"),
    ),
    Threshold(
        "interval_percentile_low",
        2.5,
        "percentile",
        "wsp/verdict.py:CI_LOW; wsp_worker/practice_interval.py:CI_LOW",
        "the low end of every bootstrap interval",
        Source("convention", "95% two-sided"),
    ),
    Threshold(
        "interval_percentile_high",
        97.5,
        "percentile",
        "wsp/verdict.py:CI_HIGH; wsp_worker/practice_interval.py:CI_HIGH",
        "the high end of every bootstrap interval",
        Source("convention", "95% two-sided"),
    ),
    Threshold(
        "wsp_min_rows_per_class",
        20,
        "rows",
        "wsp/settings.py:WSPSettings.wsp_min_rows_per_class",
        "a WSP verdict needs this many held-out rows of each class",
        Source(
            "to_be_measured",
            "the threshold table of the ENH-018 training-corrections requirements "
            "(ENH-007 033 reuses it as EXP-033-3)",
            "EXP-028-9",
        ),
    ),
    Threshold(
        "wsp_min_false_alarm_rows",
        1000,
        "rows",
        "wsp/settings.py:WSPSettings.wsp_min_false_alarm_rows",
        "a WSP verdict's false-alarm rate needs this many negative rows",
        Source(
            "to_be_measured",
            "the threshold table of the ENH-018 training-corrections requirements",
            "EXP-028-10",
        ),
    ),
    Threshold(
        "wsp_scorer_max_calls_per_heldout",
        50,
        "scorer calls",
        "wsp/settings.py:WSPSettings.wsp_scorer_max_calls_per_heldout",
        "how often one held-out set may be scored (the held-out cap)",
        Source(
            "to_be_measured",
            "the threshold table of the ENH-018 training-corrections requirements",
            "EXP-028-8",
        ),
    ),
    Threshold(
        "evaluator_eps",
        1e-6,
        "score",
        "wsp/weight_ops/evaluator.py:EPS; wsp_worker/scoring.py:EPS; wsp/fixture_bundle.py:EPS",
        "the margin a score must clear a threshold by",
        Source(
            "to_be_measured",
            "the threshold table of the ENH-018 training-corrections requirements",
            "EXP-028-11",
        ),
    ),
    Threshold(
        "parity_tolerance_abs",
        1e-5,
        "score",
        "wsp/fixture_bundle.py:PARITY_TOLERANCE",
        "a bundle's parity check: the absolute term of 1e-5 + 1e-5*|s|",
        Source("measured", "findings F-12 (largest honest relative error 1.1e-6)"),
    ),
    Threshold(
        "parity_tolerance_rel",
        1e-5,
        "fraction of |score|",
        "wsp/fixture_bundle.py:PARITY_RELATIVE_TOLERANCE (applied by evaluator.parity)",
        "a bundle's parity check: the relative term of 1e-5 + 1e-5*|s|",
        Source("measured", "findings F-12 (largest honest relative error 1.1e-6)"),
    ),
    Threshold(
        "affine_rtol",
        1e-6,
        "relative norm",
        "wsp_worker/equivalence.py:RTOL",
        "two weight sets count as an affine rescaling of each other",
        Source(
            "to_be_measured",
            "the threshold table of the ENH-018 training-corrections requirements",
            "EXP-028-12",
        ),
    ),
    Threshold(
        "merge_parity_atol_fp32",
        1e-4,
        "logit",
        "tests/integration/test_merge_equivalence.py (the fp32 test)",
        "a merged model's logits equal the attached adapter's (fp32); bf16/fp16 recorded",
        Source("to_be_measured", "existing test; bf16/fp16 figures recorded", "EXP-028-13"),
    ),
    Threshold(
        "max_construct_margin",
        0.5,
        "score",
        "wsp/freeze.py:MAX_CONSTRUCT_MARGIN",
        "nothing: a sanity bound on a constructed program's margin",
        Source("not_a_gate", "sanity bound"),
    ),
    Threshold(
        "sparse_factor",
        16,
        "ratio",
        "wsp/weight_ops/patch.py:SPARSE_FACTOR; wsp_worker/patch_writer.py:SPARSE_FACTOR",
        "nothing: when a patch is stored sparse",
        Source("not_a_gate", "storage form"),
    ),
    Threshold(
        "budget_activation_low_factor",
        0.4,
        "factor",
        "training/budget_guard.py:ACTIVATION_LOW_FACTOR",
        "nothing: the low end of the activation-memory forecast",
        Source("not_a_gate", "memory forecast"),
    ),
    Threshold(
        "budget_activation_high_factor",
        1.25,
        "factor",
        "training/budget_guard.py:ACTIVATION_HIGH_FACTOR",
        "nothing: the high end of the activation-memory forecast",
        Source("not_a_gate", "memory forecast"),
    ),
    Threshold(
        "budget_safety_fraction",
        0.90,
        "fraction of device memory",
        "training/budget_guard.py:SAFETY_FRACTION",
        "nothing: the share of a card the memory forecast plans to",
        Source("not_a_gate", "memory forecast"),
    ),
)

BY_NAME: dict[str, Threshold] = {t.name: t for t in REGISTER}


def value(name: str) -> Value:
    """The registered value of ``name`` (KeyError for a name not in the register)."""
    return BY_NAME[name].value


def register_items() -> list[dict[str, object]]:
    """The register as ``GET /api/v1/thresholds`` answers it, in register order."""
    return [t.to_dict() for t in REGISTER]
