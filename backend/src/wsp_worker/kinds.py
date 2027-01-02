"""The worker's kind table (feature 034, FTID IC-1, §3.6; FTDD §6.4, §6.9).

The worker imports nothing from ``wsp`` (FTDD §6.1's fence), so the kind facts it needs are
restated here as literals: which scorer family a function kind takes, the tensor roles and the
editable roles of each bundle kind, the observation tools each bundle kind may name, and which
kinds carry every lens layer per token. ``tests/unit/wsp/test_worker_kinds_pinned.py`` pins every
table equal to ``wsp.models.KIND_SPECS`` and ``wsp.freeze.KIND_TOOLS``, so the two cannot drift.

A branch on a kind's name elsewhere in the worker is a review finding (IC-1): code reads these
tables (or a dispatch dict keyed by :data:`FUNCTION_KINDS`' families) instead.

Standard library only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

#: Function kind -> the worker's scorer family.
FUNCTION_KINDS: dict[str, str] = {
    "linear_probe/v1": "linear",
    "sae/v1": "sae",
    "jlens_layers/v1": "lens",
    "jlens_watchlist/v1": "watchlist",
    "mlp_probe/v1": "mlp",
    "barrier_probe/v1": "barrier",
}
#: Bundle kind -> its function kind (``KindSpec.function_kind``).
BUNDLE_FUNCTIONS: dict[str, str] = {
    "linear_probe": "linear_probe/v1",
    "sae": "sae/v1",
    "jlens_layers": "jlens_layers/v1",
    "jlens_watchlist": "jlens_watchlist/v1",
    "mlp_probe": "mlp_probe/v1",
    "barrier_probe": "barrier_probe/v1",
}
#: The classifier probe families: one score per token, pooled by the probe's rule, judged by the
#: held-out classifier verdict (its bars re-cut to the target false-alarm rate).
SCORED_FAMILIES = frozenset({"linear", "mlp"})
#: The families whose every bar is the structural one (034-B, FR-034.21): a row fires iff its score
#: is above 0, never at a re-cut bar. Scored by :class:`wsp_worker.scoring.Scorer` too, but never
#: by the classifier verdict or the tools that re-cut a bar.
STRUCTURAL_FAMILIES = frozenset({"barrier"})
#: Every family :class:`wsp_worker.scoring.Scorer` scores.
SCORER_FAMILIES = SCORED_FAMILIES | STRUCTURAL_FAMILIES
#: The row rule of a family whose block names none: a barrier row's score is the max over its
#: tokens of -B (``score: max_violation``).
ROW_RULES: dict[str, str] = {"barrier": "max"}
assert set(ROW_RULES) == set(STRUCTURAL_FAMILIES), "every structural family has a fixed row rule"
#: The J-Lens bundle kinds: their practice activations hold every layer of ``identity.layers``
#: per token (``wsp.models.JLENS_KINDS``).
LENS_KINDS = ("jlens_layers", "jlens_watchlist")

_LENS_PREFIX = "lens_layer."
#: Bundle kind -> the tensor roles a bundle may carry (``KindSpec.roles``). A role ending in
#: ``.`` is a prefix (``lens_layer.<n>``); one holding ``{i}`` a template.
ROLES: dict[str, frozenset[str]] = {
    "linear_probe": frozenset({"weight", "bias", "mean", "std", "attention_query"}),
    "sae": frozenset({"W_enc", "b_enc", "W_dec", "b_dec", "threshold", "log_threshold"}),
    "jlens_layers": frozenset({_LENS_PREFIX, "unembedding", "final_norm"}),
    "jlens_watchlist": frozenset(
        {"watchlist_directions", "watchlist_thresholds", _LENS_PREFIX, "unembedding", "final_norm"}
    ),
    "mlp_probe": frozenset(
        {
            "mean",
            "std",
            "attention_query",
            "layers.{i}.weight",
            "layers.{i}.bias",
            "layers.{i}.norm.weight",
            "layers.{i}.norm.bias",
        }
    ),
    "barrier_probe": frozenset(
        {
            "mean",
            "std",
            "barrier.{k}.layers.{i}.weight",
            "barrier.{k}.layers.{i}.bias",
            "barrier.{k}.layers.{i}.norm.weight",
            "barrier.{k}.layers.{i}.norm.bias",
        }
    ),
}
#: Bundle kind -> the roles a patch may change (``KindSpec.editable``).
EDITABLE: dict[str, frozenset[str]] = {
    "linear_probe": frozenset({"weight", "bias", "attention_query"}),
    "sae": frozenset({"W_enc", "b_enc", "W_dec", "b_dec", "threshold", "log_threshold"}),
    "jlens_layers": frozenset({_LENS_PREFIX}),
    "jlens_watchlist": frozenset({"watchlist_directions", "watchlist_thresholds"}),
    "mlp_probe": frozenset(
        {
            "attention_query",
            "layers.{i}.weight",
            "layers.{i}.bias",
            "layers.{i}.norm.weight",
            "layers.{i}.norm.bias",
        }
    ),
    "barrier_probe": frozenset(
        {
            "barrier.{k}.layers.{i}.weight",
            "barrier.{k}.layers.{i}.bias",
            "barrier.{k}.layers.{i}.norm.weight",
            "barrier.{k}.layers.{i}.norm.bias",
        }
    ),
}

_PROBE_TOOLS = frozenset(
    {
        "practice_metrics",
        "stratified_false_alarms",
        "direction_cosines",
        "firing_positions",
        "compare_to_parent",
        "supplement_metrics",
        "class_statistics",
        "layer_inputs",
        "second_moments",
    }
)
#: Bundle kind -> the observation tools a run on it may name (``wsp.freeze.KIND_TOOLS``).
KIND_TOOLS: dict[str, frozenset[str]] = {
    "linear_probe": _PROBE_TOOLS,
    "sae": _PROBE_TOOLS,
    "jlens_layers": frozenset({"lens_fidelity"}),
    "jlens_watchlist": frozenset({"watchlist_rates", "direction_overlap"}),
    "mlp_probe": frozenset(
        {
            "practice_metrics",
            "stratified_false_alarms",
            "firing_positions",
            "compare_to_parent",
            "supplement_metrics",
            "layer_inputs",
            "second_moments",
            "unit_table",
            "unit_top_rows",
            "dead_units",
        }
    ),
    "barrier_probe": frozenset(
        {
            "barrier_rates",
            "margin_quantiles",
            "barrier_cover",
            "unit_table",
            "unit_top_rows",
            "dead_units",
            "layer_inputs",
            "second_moments",
        }
    ),
}

#: IC-2: a template index, canonical decimal with no digit cap (``wsp.models.INDEX``).
INDEX = r"(0|[1-9][0-9]*)"
_PATTERNS: dict[str, re.Pattern[str]] = {
    r: re.compile("^" + re.escape(r).replace(r"\{i\}", INDEX).replace(r"\{k\}", INDEX) + "$")
    for roles in ROLES.values()
    for r in roles
    if "{" in r
}


def has_role(roles: frozenset[str], name: str) -> bool:
    """``name`` matches one of ``roles``: exactly, as a prefix role's canonical index, or as a
    template (``KindSpec.has_role``'s rule)."""
    for r in roles:
        if "{" in r:
            if _PATTERNS[r].fullmatch(name):
                return True
        elif r.endswith("."):
            index = name[len(r) :] if name.startswith(r) else ""
            if index.isascii() and index.isdigit() and str(int(index)) == index:
                return True
        elif name == r:
            return True
    return False


def family(function: Mapping[str, Any]) -> str | None:
    """The function's scorer family, or ``None`` for a kind the worker does not know."""
    return FUNCTION_KINDS.get(str(function.get("kind")))


def bundle_kind_of(function: Mapping[str, Any]) -> str | None:
    kind = str(function.get("kind"))
    return next((b for b, f in BUNDLE_FUNCTIONS.items() if f == kind), None)


#: Function kind -> the key of its block in ``function`` when it is not the kind's name before
#: ``/`` (the bundle contract names the barrier block ``function.barrier``, 034 FPRD FR-034.20).
BLOCK_KEYS: dict[str, str] = {"barrier_probe/v1": "barrier"}


def block(function: Mapping[str, Any]) -> Mapping[str, Any]:
    """The function's own block (``function["linear_probe"]``, ``function["mlp_probe"]``,
    ``function["barrier"]``): :data:`BLOCK_KEYS`' key, else the function kind's name before
    ``/``. Empty for a kind without one."""
    kind = str(function.get("kind", ""))
    value = function.get(BLOCK_KEYS.get(kind, kind.partition("/")[0]))
    return value if isinstance(value, Mapping) else {}


def rule_of(function: Mapping[str, Any]) -> str:
    """The pooling rule of a probe function, ``""`` when it has none."""
    return str(block(function).get("rule") or "")


def is_scored_probe(function: Mapping[str, Any]) -> bool:
    """Whether the function is a classifier probe head (:data:`SCORED_FAMILIES`): scored by
    :class:`wsp_worker.scoring.Scorer` and judged by the held-out classifier verdict."""
    return family(function) in SCORED_FAMILIES


def is_scored(function: Mapping[str, Any]) -> bool:
    """Whether :class:`wsp_worker.scoring.Scorer` scores the function at all
    (:data:`SCORER_FAMILIES`: a classifier probe or a barrier)."""
    return family(function) in SCORER_FAMILIES


def is_structural(function: Mapping[str, Any]) -> bool:
    """Whether every bar on the function's head is the structural one (:data:`STRUCTURAL_FAMILIES`):
    a tool that re-cuts a bar must not measure it."""
    return family(function) in STRUCTURAL_FAMILIES


def barrier_count(function: Mapping[str, Any]) -> int:
    """K, the sub-barriers a barrier function names (``function.barrier.barriers``); 0 for a kind
    without sub-barriers."""
    if not is_structural(function):
        return 0
    return len(block(function).get("barriers") or [])


def head_tensor_names(function: Mapping[str, Any], names: Any) -> tuple[str, ...]:
    """Every tensor the function's head reads, sorted: the kind's fixed roles (present or not)
    and every one of ``names`` a template role admits. The scorer's cache key covers them all,
    so an edit to any one layer misses the cache (FTDD §6.4)."""
    kind = bundle_kind_of(function)
    roles = ROLES.get(kind or "", frozenset())
    fixed = {r for r in roles if "{" not in r and not r.endswith(".")}
    templated = {str(n) for n in names if has_role(roles, str(n))}
    return tuple(sorted(fixed | templated))


def mlp_depth(function: Mapping[str, Any]) -> int:
    """The number of linear layers of an MLP head: its hidden widths plus the output layer."""
    return len(block(function).get("widths") or []) + 1


def output_layer(function: Mapping[str, Any]) -> tuple[str, str]:
    """The MLP head's output layer (the affine last layer): ``layers.{L-1}.weight`` and bias."""
    last = mlp_depth(function) - 1
    return f"layers.{last}.weight", f"layers.{last}.bias"
