"""Freezing a start request (FR-016.22, P24, WR-13; FTDD §3.3).

``freeze`` turns miWorkbench's start body into the ``FrozenRequest`` of ``miforge-wsp-run-v1.json``
and
its ``request_sha256`` (RFC 8785), with what the run will need: the approval action (or none), the
endpoint's derived locality, the effective sensitivity and the budgets after defaults. ``POST
/wsp/runs/validate`` returns it; ``POST /wsp/runs`` stores exactly what it validates, so changing
any
field makes a new digest and a new run.

Refusals, in order: a bundle not yet imported (``wsp_bundle_not_imported``); a bundle larger than
the worker's ``/work`` can hold (``wsp_bundle_too_large_for_worker``, ``wsp.capacity``); the
caller's queue (``wsp_queue_limit_reached``, R1B-M23); a declared sensitivity that is not the
bundle's (``wsp_sensitivity_mismatch``, PF-36); an unknown endpoint; **a sensitive or unknown
bundle with an external endpoint** (``wsp_sensitive_data_external_endpoint``, WR-13, P11); a cost
cap above
``WSP_COST_CAP_MAX_USD`` (``wsp_cost_cap_above_maximum``, D16); a ``time_s`` under half of what the
``forward_passes`` need (``wsp_time_budget_too_small``, ``wsp.capacity.time_refusal``, fix
2026-11-21); for ``miwsp_engine``, a ``thinking`` the endpoint cannot carry
(``wsp_endpoint_thinking_unsupported``); and any field outside the schema (``validation_failed``).
``caller_ref`` is stored beside the request, never inside it (R4A-8).

**Thinking (2026-11-21).** For ``miwsp_engine`` the request freezes the thinking IN EFFECT, so
``request_sha256`` and a replay carry it: the start body's ``thinking`` (``off``, ``on`` or
``default``) overrides the endpoint's (:func:`thinking_in_effect`); ``default`` freezes as
``null`` (the engine sends nothing). With ``on``, ``thinking_tokens`` (the per-turn reasoning
allowance: the body's, else the endpoint's, else :data:`wsp.endpoints.DEFAULT_THINKING_TOKENS`)
is frozen too, and is present only then. (Until its retirement, FR-018.18, a ``weightspace`` run
froze the body's ``thinking`` as its own effort level; the registry now refuses that provider
before anything is frozen, so every request here is the engine's.)

**The output cap (operator, 2026-11-21).** The start body's ``output_cap``
(``on`` | ``off``) overrides the endpoint's; the value in effect is frozen as ``output_cap:
"off"`` when off and absent when on (today's behaviour, so every request frozen before it reads
the same), so ``request_sha256`` and a replay carry it (:func:`output_cap_in_effect`).

**Paging (operator, 2026-11-21), for ``miwsp_engine`` only.** The start body's ``paging`` (``on`` |
``off``) overrides the endpoint's (``on`` by default); the value in effect is frozen as
``paging: "off"`` when off and absent when on (:func:`paging_in_effect`), as ``output_cap`` is, so
``request_sha256`` and the approval carry it and every default run stays valid under a vendored
copy of the contract from before it. A replay pages by the original transcript's header, so a run
made before paging existed replays unpaged.

**Python (FU-8, F18-D15, 2026-11-25), for ``miwsp_engine`` only.** The start body's ``python``
(``on`` | ``off``; omitted, ``on``) switches the editor's python tool off (FR-018.5: "a request can
switch Python off"). There is no endpoint setting: it is the run's. Frozen as ``python: "off"``
when off and absent when on (:func:`python_in_effect`), the ``paging`` pattern, so
``request_sha256``, the approval and a replay carry it and every default run stays valid under a
vendored copy of the contract from before it. The engine then offers no python tool and starts no
kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.errors import refuse
from wsp import capacity
from wsp.endpoints import (
    DEFAULT_THINKING_TOKENS,
    check_output_cap,
    check_paging,
    check_thinking,
    check_thinking_tokens,
)
from wsp.models import EFFORTS, JLENS_KINDS, KIND_SPECS, LENS_LAYER_PREFIX
from wsp.schemas import validate_frozen_request
from wsp.settings import WSPSettings
from wsp.weight_ops.hashing import jcs_sha256

#: Defaults for budgets the start body leaves out (OVN-wsp-forge-12), by the endpoint's locality
#: (operator 2026-11-21, :func:`default_budgets`): ``tokens``, ``max_steps`` and ``time_s`` from
#: ``WSP_DEFAULT_{TOKENS,MAX_STEPS,TIME_BUDGET_S}_{LOCAL,EXTERNAL}``; ``cost_usd`` from
#: ``WSP_COST_CAP_DEFAULT_USD`` (external only); ``forward_passes`` 0, for every endpoint.
DEFAULT_FORWARD_PASSES = 0


def default_budgets(locality: str, settings: WSPSettings) -> dict[str, Any]:
    """The budgets a start body leaves out. A local editor's are safety stops (5,000,000 tokens,
    100 steps, 2 hours by default); an external one keeps 100,000 tokens, 50 steps and 1 hour.
    Anything but ``external`` is local, as the cost cap reads it."""
    if locality == "external":
        return {
            "forward_passes": DEFAULT_FORWARD_PASSES,
            "tokens": settings.wsp_default_tokens_external,
            "max_steps": settings.wsp_default_max_steps_external,
            "time_s": settings.wsp_default_time_budget_s_external,
        }
    return {
        "forward_passes": DEFAULT_FORWARD_PASSES,
        "tokens": settings.wsp_default_tokens_local,
        "max_steps": settings.wsp_default_max_steps_local,
        "time_s": settings.wsp_default_time_budget_s_local,
    }


START_MODES = ("session", "program")
#: The worker's observation-tool catalogue, (name, version) -> cost (FR-016.18). A literal here
#: because the backend does not import the worker; ``test_observation_tools.py`` pins it equal to
#: ``wsp_worker.observation_tools.CATALOGUE``. Every version stays (fix 2026-11-21): a body may
#: still name version 1, and a replay of a run recorded before version 2 must run version 1.
#: Version 3 (``stratified_false_alarms`` 2; fix 2026-11-22, D128 round 7) measures each head at
#: its own bar re-cut to the target false-alarm rate, as the held-out verdict does; a run frozen
#: before it names version 2 and replays version 2. Version 4 (plan A1, 2026-11-22) gives a
#: difference its interval and measures on validation by default; version 3 replays as version 3.
#: ``supplement_metrics`` 1 (2026-11-25, FU-7a C2) reports a bundle's validation-only supplements.
#: ``class_statistics`` 1 (E7, 2026-12-12) summarises the practice train rows per class.
#: ``layer_inputs`` 1 and ``second_moments`` 1 (A2, FR-018.31) summarise the practice train rows'
#: pooled inputs on at most 32 named dimensions.
OBSERVATION_TOOLS: dict[tuple[str, str], int] = {
    ("practice_metrics", "1"): 1,
    ("practice_metrics", "2"): 1,
    ("practice_metrics", "3"): 1,
    ("practice_metrics", "4"): 1,
    ("stratified_false_alarms", "1"): 1,
    ("stratified_false_alarms", "2"): 1,
    ("direction_cosines", "1"): 1,
    ("firing_positions", "1"): 1,
    ("compare_to_parent", "1"): 2,
    ("compare_to_parent", "2"): 2,
    ("compare_to_parent", "3"): 2,
    ("compare_to_parent", "4"): 2,
    ("compare_to_parent", "5"): 2,
    ("supplement_metrics", "1"): 2,
    ("class_statistics", "1"): 4,
    ("layer_inputs", "1"): 1,
    ("second_moments", "1"): 2,
    # Feature 025 (FR-025.7; FTID §3.3): the J-Lens tools.
    ("lens_fidelity", "1"): 1,
    ("watchlist_rates", "1"): 1,
    ("direction_overlap", "1"): 2,
    # Feature 034 (FR-034.11, .12; FTDD §6.9): the unit tools of a nonlinear head.
    ("unit_table", "1"): 1,
    ("unit_top_rows", "1"): 1,
    ("dead_units", "1"): 1,
    # 034-B (FR-034.23; FTDD 6.9): a barrier head's coverage, margins and cover at the
    # structural bar.
    ("barrier_rates", "1"): 1,
    ("barrier_rates", "2"): 1,
    ("margin_quantiles", "1"): 1,
    ("barrier_cover", "1"): 2,
}
#: The version a start body gets for a tool it names without one: the newest (pinned equal to
#: ``wsp_worker.observation_tools.CURRENT``).
CURRENT_OBSERVATION_TOOLS: dict[str, str] = {
    "practice_metrics": "4",
    "stratified_false_alarms": "2",
    "direction_cosines": "1",
    "firing_positions": "1",
    "compare_to_parent": "5",
    "supplement_metrics": "1",
    "class_statistics": "1",
    "layer_inputs": "1",
    "second_moments": "1",
    "lens_fidelity": "1",
    "watchlist_rates": "1",
    "direction_overlap": "1",
    "unit_table": "1",
    "unit_top_rows": "1",
    "dead_units": "1",
    "barrier_rates": "2",
    "margin_quantiles": "1",
    "barrier_cover": "1",
}
#: The tools that read a linear probe's (or an SAE's) scores and weights (feature 016 onward).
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
#: Feature 034 (FTDD §6.9; replaces feature 025's ``JLENS_TOOLS``): the observation tools a run on
#: each bundle kind may name, and no other. A J-Lens run reads readouts; an MLP run reads scores and
#: units, never a weight direction (``direction_cosines``, ``class_statistics``: a hidden layer has
#: no one direction). ``wsp_worker.kinds.KIND_TOOLS`` is pinned equal to it.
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
    # 034-B (FTDD 6.9): a barrier run reads coverage and margins at the structural bar and its
    # units; never the score tools that re-cut a bar (practice_metrics and the rest).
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
assert set(KIND_TOOLS) == set(KIND_SPECS), "KIND_TOOLS must name exactly BUNDLE_KINDS (KIND_SPECS)"
assert frozenset().union(*KIND_TOOLS.values()) <= set(
    CURRENT_OBSERVATION_TOOLS
), "every KIND_TOOLS name must be a catalogued observation tool"


def check_kind_tools(bundle_kind: str, names: list[str]) -> None:
    """Every named observation tool reads this kind of bundle (:data:`KIND_TOOLS`), else
    ``validation_failed`` naming the misfits and the kind's own tools."""
    kind_tools = KIND_TOOLS.get(bundle_kind, frozenset())
    misfit = [n for n in names if n not in kind_tools]
    if misfit:
        raise refuse(
            "validation_failed",
            f"A {bundle_kind} run names only "
            + ", ".join(sorted(kind_tools))
            + f"; {', '.join(misfit)} reads another kind of bundle.",
        )


#: 034-B (FR-034.24): the two objectives a barrier ``repair`` declares, frozen into the request.
BARRIER_OBJECTIVES = ("fewer_false_fires", "more_coverage")


def _barrier_kind(bundle: dict[str, Any]) -> bool:
    """Whether the bundle's kind is judged by the barrier verdict (the kind table's family)."""
    return KIND_SPECS[str(bundle["bundle_kind"])].verdict_family == "barrier"


def barrier_objective_of(body: dict[str, Any], bundle: dict[str, Any]) -> str | None:
    """034-B (FR-034.24; FTDD 6.8 step 3): a barrier ``repair`` declares ``barrier_objective``
    (``wsp_barrier_objective_required`` when absent); a value outside :data:`BARRIER_OBJECTIVES`,
    or the field on another kind or operation, is ``validation_failed`` (as
    ``target_weights_identity`` on a non-lens bundle; never ``wsp_request_field_refused``, a
    gateway code). Returns the objective to freeze, or ``None``."""
    value = body.get("barrier_objective")
    if not _barrier_kind(bundle):
        if value is not None:
            raise refuse(
                "validation_failed",
                "barrier_objective applies to a barrier_probe repair only; omit it for a "
                f"{bundle['bundle_kind']} bundle.",
            )
        return None
    if body.get("kind") != "repair":
        if value is not None:
            raise refuse(
                "validation_failed",
                "barrier_objective applies to a barrier repair only; omit it for "
                f"{body.get('kind')}.",
            )
        return None
    if value is None:
        raise refuse(
            "wsp_barrier_objective_required",
            "A barrier repair declares barrier_objective: fewer_false_fires (fire less on safe "
            "text, keeping every unsafe row the parent caught) or more_coverage (catch more "
            "unsafe rows without firing more on safe text).",
            allowed=list(BARRIER_OBJECTIVES),
        )
    if value not in BARRIER_OBJECTIVES:
        raise refuse(
            "validation_failed",
            f"barrier_objective is one of {', '.join(BARRIER_OBJECTIVES)}; got {value!r}.",
        )
    return str(value)


def check_barrier_sensitivity(bundle: dict[str, Any], locality: str) -> None:
    """034-B (FR-034.32, G-B3; FTDD 6.8 step 5): a barrier bundle goes to an external editor only
    when its sealed snapshot reads ``not_sensitive`` with an operator mark (``source:
    operator_mark, value: not_sensitive``) and no basis entry reads ``sensitive`` or ``unknown``
    or comes from ``barrier_floor``. A dataset's own ``not_sensitive`` is not enough: a barrier
    is a safety guard, so only the operator clears it for an outside editor. Any other kind, and
    a local editor, pass untouched. Also re-run at push (``dispatch._refusal``)."""
    if locality != "external" or not _barrier_kind(bundle):
        return
    snapshot = bundle.get("sensitivity") or {}
    basis = [b for b in snapshot.get("basis") or [] if isinstance(b, dict)]
    marked = any(
        b.get("source") == "operator_mark" and b.get("value") == "not_sensitive" for b in basis
    )
    against = [
        b
        for b in basis
        if b.get("value") in ("sensitive", "unknown") or b.get("source") == "barrier_floor"
    ]
    if snapshot.get("value") != "not_sensitive" or not marked or against:
        raise refuse(
            "wsp_barrier_external_refused",
            "A barrier probe goes to an external editor only with the operator's not_sensitive "
            "mark on the bundle (and no basis reading sensitive, unknown or barrier_floor); "
            "this bundle has "
            + ("no operator mark" if not marked else "a basis against it")
            + ". Use a local endpoint, or have the operator mark the bundle in miWorkbench and "
            "build it again.",
            basis_sources=sorted({str(b.get("source")) for b in basis}),
        )


#: The provider whose request carries the endpoint's thinking (``wsp.protocol_test.PROVIDER``).
ENGINE_PROVIDER = "miwsp_engine"
#: A start body's ``thinking`` for ``miwsp_engine``: ``null`` or absent takes the endpoint's.
#: Feature 020 (FR-020.4): the three efforts, frozen as themselves (the run schema's
#: ``thinking`` already admits them), and checked with the endpoint's kind and locality.
ENGINE_THINKING = ("off", "on", "default", *EFFORTS)


def thinking_in_effect(
    body: dict[str, Any], endpoint: dict[str, Any]
) -> tuple[str | None, int | None]:
    """``(thinking, thinking_tokens)`` to freeze. See the module docstring."""
    asked = body.get("thinking")
    tokens = body.get("thinking_tokens")
    if asked is not None and asked not in ENGINE_THINKING:
        raise refuse(
            "validation_failed",
            f"For {ENGINE_PROVIDER}, thinking is one of {', '.join(ENGINE_THINKING)}, or null "
            "for the endpoint's setting.",
        )
    value = check_thinking(
        endpoint.get("thinking", "off") if asked is None else asked,
        kind=str(endpoint.get("kind", "")),
        serving=str(endpoint.get("serving", "")),
        locality=str(endpoint.get("locality", "local")),
    )
    if value != "on":
        if tokens is not None:
            raise refuse(
                "validation_failed",
                f"thinking_tokens applies when thinking is on; the thinking in effect is {value}.",
            )
        return (None if value == "default" else value), None
    allowance = check_thinking_tokens(tokens, window=None)
    if allowance is None:
        allowance = endpoint.get("thinking_tokens") or DEFAULT_THINKING_TOKENS
    return "on", int(allowance)


def output_cap_in_effect(body: dict[str, Any], endpoint: dict[str, Any]) -> str:
    """The start body's ``output_cap``, else the endpoint's (``on`` when it states none)."""
    asked = body.get("output_cap")
    return check_output_cap(endpoint.get("output_cap", "on") if asked is None else asked)


def paging_in_effect(body: dict[str, Any], endpoint: dict[str, Any]) -> str:
    """The ``paging`` to freeze: the start body's, else the endpoint's (``on`` when it states
    none). Feature 020 (FR-020.6, F20-D4): on an ``append_only`` endpoint it is always ``off``,
    the run contract's only paging value (the engine reads the mode from ``spec.editor``), and a
    start body's ``on`` there is refused ``wsp_history_mode_conflict`` before anything queues."""
    asked = body.get("paging")
    if endpoint.get("history_mode", "paging") == "append_only":
        if asked is not None and check_paging(asked) == "on":
            raise refuse(
                "wsp_history_mode_conflict",
                "paging on applies to an endpoint whose history_mode is paging; this endpoint is "
                "append_only, which never rewrites what it sent. Leave paging out.",
                history_mode="append_only",
            )
        return "off"
    return check_paging(endpoint.get("paging", "on") if asked is None else asked)


#: FU-8: a start body's ``python``.
PYTHON_VALUES = ("on", "off")


#: A2 (FR-018.28, D34/D35): the fitting modes and miForge's default. ``wsp_worker.fitting``'s
#: ``MODES`` and ``DEFAULT_MODE`` are pinned equal to these (the backend does not import the
#: worker).
FITTING_MODES = ("no_fitting", "closed_form_only")
DEFAULT_FITTING = "no_fitting"
#: A2 (FR-018.26, D34 as written): N_eval and the per-action limits' defaults and bounds.
#: ``miwsp_engine.a2``'s defaults are pinned equal to these.
DEFAULT_EVALUATIONS = 20
#: ``tool_chars`` is the default only when no runtime setting is read: the operator's setting
#: ``wsp_tool_chars`` (default 6,000, decision 2026-12-18) is what :func:`freeze` applies.
ACTION_LIMITS: dict[str, Any] = {"cell_time_s": 20, "tool_chars": 6_000, "malformed_retries": 2}
ACTION_LIMIT_BOUNDS: dict[str, tuple[int, int]] = {
    "cell_time_s": (1, 600),
    "tool_chars": (500, 100_000),
    "malformed_retries": (0, 10),
}


#: FR-016.53: the largest min_gain_pp a start may set (percentage points of AUROC).
MAX_MIN_GAIN_PP = 50.0
# 034-B (FTASKS 13.4; defect 0.5(d)): the verdict's own tuples, never a copy here that can drift.
from wsp.verdict import FALSE_ALARM_ROLES, GUARD_METRICS  # noqa: E402


def min_gain_in_effect(body: dict[str, Any]) -> float | None:
    """FR-016.53: the start body's ``min_gain_pp`` (pp), or ``None`` when it sets none."""
    value = body.get("min_gain_pp")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise refuse("validation_failed", "min_gain_pp is a number of percentage points.")
    if not 0 <= float(value) <= MAX_MIN_GAIN_PP:
        raise refuse("validation_failed", f"min_gain_pp is between 0 and {MAX_MIN_GAIN_PP:g}.")
    return float(value)


def guards_in_effect(
    body: dict[str, Any],
    bundle: dict[str, Any],
    primary: list[str],
    tau_ret_pp: float,
    ancestors: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """FR-016.55 (WR-46): the guards fixed before turn 1. The start body's ``guards``
    ([{metric, set, tolerance}]; ``from: request``), or today's guards made explicit
    (``from: default``: recall at the bar on each primary set, false alarms on each false-alarm
    set, affine dominance, retention at tau_ret); then the union with every ``ancestors`` guard
    (an ancestor verdict's improved metric, ``from: <candidate_id>``), each kept once."""
    from wsp.verdict import default_guards

    names = {s["name"] for s in bundle["heldout_ref"]["sets"]}
    given = body.get("guards")
    if given is None:
        fa = [
            s["name"] for s in bundle["heldout_ref"]["sets"] if s.get("role") in FALSE_ALARM_ROLES
        ]
        guards = default_guards(primary, fa, tau_ret_pp)
    else:
        if not isinstance(given, list) or len(given) > 64:
            raise refuse(
                "validation_failed", "guards is a list of at most 64 {metric, set, tolerance}."
            )
        guards = []
        for g in given:
            if not isinstance(g, dict) or set(g) - {"metric", "set", "tolerance"}:
                raise refuse("validation_failed", "each guard is {metric, set, tolerance}.")
            metric, where, tolerance = g.get("metric"), g.get("set", "*"), g.get("tolerance", 0)
            if metric not in GUARD_METRICS:
                raise refuse(
                    "validation_failed", f"a guard's metric is one of {', '.join(GUARD_METRICS)}."
                )
            if where != "*" and where not in names:
                raise refuse(
                    "validation_failed", "a guard's set names a held-out set of the bundle, or *."
                )
            if (
                isinstance(tolerance, bool)
                or not isinstance(tolerance, int | float)
                or not 0 <= tolerance <= 100
            ):
                raise refuse(
                    "validation_failed", "a guard's tolerance is 0 to 100 percentage points."
                )
            guards.append(
                {"metric": metric, "set": where, "tolerance": float(tolerance), "from": "request"}
            )
    seen = {(g["metric"], g["set"], g["from"]) for g in guards}
    for g in ancestors or []:
        key = (g["metric"], g["set"], g["from"])
        if key not in seen:
            seen.add(key)
            guards.append(dict(g))
    return guards


def tool_chars_setting() -> int:
    """The operator's ``wsp_tool_chars`` (runtime setting; 018 17.1, decision 2026-12-18)."""
    from core.runtime_settings import effective_settings

    return int(effective_settings().wsp_tool_chars)


def fitting_in_effect(body: dict[str, Any]) -> str:
    """The start body's ``fitting``, or :data:`DEFAULT_FITTING`."""
    value = body.get("fitting", DEFAULT_FITTING)
    if value not in FITTING_MODES:
        raise refuse("validation_failed", f"fitting must be one of {', '.join(FITTING_MODES)}.")
    return str(value)


def action_limits_in_effect(body: dict[str, Any], tool_chars: int | None = None) -> dict[str, Any]:
    """The start body's ``action_limits`` over :data:`ACTION_LIMITS` (``tool_chars`` from the
    operator's ``wsp_tool_chars`` setting when given), each within its bounds."""
    given = body.get("action_limits") or {}
    if not isinstance(given, dict) or set(given) - set(ACTION_LIMITS):
        raise refuse(
            "validation_failed",
            f"action_limits is an object of {', '.join(ACTION_LIMITS)}.",
        )
    out = dict(ACTION_LIMITS)
    if tool_chars is not None:
        out["tool_chars"] = int(tool_chars)
    for key, value in given.items():
        low, high = ACTION_LIMIT_BOUNDS[key]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise refuse(
                "validation_failed", f"action_limits.{key} is an integer in {low}..{high}."
            )
        out[key] = value
    return out


def python_in_effect(body: dict[str, Any]) -> str:
    """The start body's ``python`` (``on`` when omitted or null). Anything else is refused."""
    asked = body.get("python")
    if asked is None:
        return "on"
    if asked not in PYTHON_VALUES:
        raise refuse(
            "validation_failed",
            f"python is one of {', '.join(PYTHON_VALUES)} (omitted: on); off gives the editor no "
            "python tool.",
        )
    return str(asked)


@dataclass(frozen=True)
class Frozen:
    request: dict[str, Any]
    request_sha256: str
    approval_action: str | None
    locality: str
    sensitivity_value: str
    sensitivity_effective: str
    caller_ref: str | None


#: E7 (operator 2026-11-28; E7-PREVISION 2026-12-12): the largest ``construct_margin`` a start may
#: set, in AUROC (half the scale: a margin above it would call a coin flip constructed).
MAX_CONSTRUCT_MARGIN = 0.5


def construct_margin_in_effect(body: dict[str, Any], request: dict[str, Any]) -> float | None:
    """The start body's ``construct_margin`` (E7's ``constructed`` reading; 018 FTDD addendum
    §2.2), or ``None`` when it sets none. Only a run that builds from zero takes one (a ``create``
    session or program without ``keep_weights``, ``lineage.starts_zeroed``): the margin is the
    plan's, fixed in the frozen request before the run, so nothing set after it can move the
    reading."""
    if "construct_margin" not in body or body["construct_margin"] is None:
        return None
    value = body["construct_margin"]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise refuse("validation_failed", "construct_margin is a number (AUROC units).")
    if not 0 <= float(value) <= MAX_CONSTRUCT_MARGIN:
        raise refuse(
            "validation_failed",
            f"construct_margin is between 0 and {MAX_CONSTRUCT_MARGIN} (AUROC units).",
        )
    from wsp.lineage import starts_zeroed

    if not starts_zeroed(request):
        raise refuse(
            "validation_failed",
            "construct_margin applies only to a run that builds from zero: kind create (mode "
            "session or program), without keep_weights.",
        )
    return float(value)


def effective_sensitivity(value: str | None) -> str:
    """P11: anything but ``not_sensitive`` (absent, ``unknown``) is treated as sensitive."""
    return "not_sensitive" if value == "not_sensitive" else "sensitive"


def _observation_tool(tool: Any) -> dict[str, Any]:
    """A start body's tool entry, frozen whole: a name the worker knows, its version (the newest
    when the body names none) and that version's cost (the catalogue's when the body names none).
    Anything else is refused, naming the catalogue.

    A bare string is a tool's name (2026-12-18, an MCP gap: the refusal said an unversioned tool
    gets the newest while a bare name was refused): ``"class_statistics"`` is that tool's newest
    version, ``"compare_to_parent@3"`` that version, each at its catalogue cost."""
    if isinstance(tool, str):
        name, _, pinned = tool.partition("@")
        tool = {"name": name, **({"version": pinned} if pinned else {})}
    entry = dict(tool) if isinstance(tool, dict) else {}
    name = str(entry.get("name"))
    version = entry.get("version", CURRENT_OBSERVATION_TOOLS.get(name))
    cost = OBSERVATION_TOOLS.get((name, str(version)))
    if (
        set(entry) - {"name", "version", "cost"}
        or cost is None
        or not isinstance(version, str)
        or entry.get("cost", cost) != cost
    ):
        raise refuse(
            "validation_failed",
            f"Observation tool {tool!r} is not in the worker's catalogue: "
            + ", ".join(
                f"{n} version {v!r} cost {c}" for (n, v), c in sorted(OBSERVATION_TOOLS.items())
            )
            + ". Name a tool as {name, version?, cost?} or as a string, name or name@version; a "
            "tool named without a version gets the newest, without a cost its own.",
        )
    return {"name": name, "version": version, "cost": cost}


#: FR-016.61: the guarded metric families a scope may name (``verdict.decide``'s comparisons
#: against the parent: AUROC and recall on primary sets, false alarms on false-alarm sets).
SCOPE_METRICS = ("auroc", "false_alarm_rate", "recall_at_bar")
OBJECTIVE_MAX = 4000


def _request_invalid(field: str, message: str) -> Exception:
    return refuse("wsp_request_invalid", f"{field}: {message}", field=field)


def objective_of(body: dict[str, Any]) -> str:
    """FR-016.61 (WR-61): every start declares ``objective``, free text shown to the operator."""
    objective = body.get("objective")
    if not isinstance(objective, str) or not objective.strip():
        raise _request_invalid(
            "objective",
            "is required: say in words what this run is for (it is shown to the operator who "
            "approves it).",
        )
    if len(objective) > OBJECTIVE_MAX:
        raise _request_invalid("objective", f"is at most {OBJECTIVE_MAX} characters.")
    return objective


def scope_of(body: dict[str, Any], limits: dict[str, Any]) -> dict[str, Any]:
    """FR-016.61: the tensors and metric families the run may change.

    Omitted (or a part omitted), the default is the scope the change limits already state:
    ``tensors`` from ``change_limits.allowed_tensors`` (null: every editable tensor) and
    ``metrics`` every guarded family, so a default scope never adds a refusal the limits do not.
    """
    raw = body.get("scope")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict) or set(raw) - {"tensors", "metrics"}:
        raise _request_invalid("scope", "is an object {tensors?, metrics?}.")
    tensors = raw.get("tensors", limits.get("allowed_tensors"))
    if tensors is not None and (
        not isinstance(tensors, list)
        or not all(isinstance(t, str) and 0 < len(t) <= 512 for t in tensors)
        or len(set(tensors)) != len(tensors)
    ):
        raise _request_invalid("scope.tensors", "is a list of distinct tensor names, or null.")
    metrics = raw.get("metrics", list(SCOPE_METRICS))
    if (
        not isinstance(metrics, list)
        or not metrics
        or not set(metrics) <= set(SCOPE_METRICS)
        or len(set(metrics)) != len(metrics)
    ):
        raise _request_invalid(
            "scope.metrics", f"is a non-empty list of distinct names from {list(SCOPE_METRICS)}."
        )
    return {
        "tensors": None if tensors is None else sorted(tensors),
        "metrics": sorted(metrics),
    }


#: PD-025-1: the WSP mark (and use) each J-Lens calibration split must have.
JLENS_SPLIT_MARKS: dict[str, str] = {
    "threshold_fit": "wsp_practice",
    "held_out": "wsp_heldout",
    "real_usage_session": "wsp_heldout",
    "real_usage_synthetic": "wsp_heldout",
}


def check_split_mapping(bundle: dict[str, Any]) -> None:
    """FR-025.14 (PD-025-1, PD-025-10): every J-Lens split the bundle names carries the WSP mark
    its role demands and is used accordingly (practice only for ``threshold_fit``; a held-out set
    of the bundle for every other), else ``wsp_jlens_split_mismatch`` naming the split."""
    sets = {s["name"] for s in bundle["heldout_ref"]["sets"]}
    for entry in bundle.get("jlens_splits") or []:
        split, mark, used = entry["split"], entry["wsp_mark"], entry["used_as"]
        want = JLENS_SPLIT_MARKS[split]
        used_ok = used == "practice" if want == "wsp_practice" else used in sets
        if mark != want or not used_ok:
            raise refuse(
                "wsp_jlens_split_mismatch",
                f"The {split} split is marked {mark} and used as {used}; it must be marked {want} "
                + (
                    "and used as practice."
                    if want == "wsp_practice"
                    else "and used as a held-out set of the bundle, never practice."
                ),
                split=split,
            )


def _model_key(name: str) -> str:
    return name.strip().casefold().rsplit("/", 1)[-1]


def check_editor_not_subject(bundle: dict[str, Any], endpoint: dict[str, Any]) -> None:
    """FR-025.10: the editor never serves the model the lens describes. Fails closed (review 025
    R1): the model names are ALWAYS compared (case and organisation prefix ignored, so
    ``org/Model`` and ``model`` are one model); where both sides report a weights identity, a
    ``match`` is the subject, and so is the same ``repo_id`` or ``base`` whatever the dtype or
    quantization. A ``not_checked`` or ``stale`` comparison never clears an editor by itself."""
    from services.weights_identity import compare

    ident = bundle["identity"]
    lens_identity = ident.get("weights_identity")
    reported = endpoint.get("weights_identity")
    editor_names = {_model_key(str(endpoint.get("model", "")))}
    subject_names = {_model_key(str(ident.get("model", "")))}
    same = False
    if isinstance(lens_identity, dict):
        subject_names |= {
            _model_key(str(lens_identity[k])) for k in ("repo_id", "base") if lens_identity.get(k)
        }
    if isinstance(reported, dict):
        editor_names |= {
            _model_key(str(reported[k])) for k in ("repo_id", "base") if reported.get(k)
        }
        if isinstance(lens_identity, dict):
            same = compare(lens_identity, reported)["check"] == "match"
    editor_names.discard("")
    subject_names.discard("")
    same = same or bool(editor_names & subject_names)
    if same:
        raise refuse(
            "wsp_editor_is_subject",
            f"The editor endpoint {endpoint.get('id')} serves {endpoint.get('model')}, the model "
            "this lens describes; a lens is never repaired by the model it reads. Pick another "
            "endpoint.",
            endpoint_id=endpoint.get("id"),
        )


def check_target_identity(body: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any] | None:
    """FR-025.17 (PD-025-9, IC-4): a lens repair naming ``target_weights_identity`` needs practice
    and held-out activations captured on those weights: the bundle's ``identity.weights_identity``
    must ``match`` it under 024's rules (``not_checked`` refuses as ``stale`` does). Returns the
    target to freeze, or ``None`` when the body names none."""
    from services.weights_identity import compare

    target = body.get("target_weights_identity")
    if target is None:
        return None
    if not isinstance(target, dict):
        raise refuse("validation_failed", "target_weights_identity is an identity object.")
    if body.get("kind") != "repair" or not KIND_SPECS[bundle["bundle_kind"]].is_editable(
        LENS_LAYER_PREFIX + "0"
    ):
        raise refuse(
            "validation_failed",
            "target_weights_identity applies to a repair of lens layers only.",
        )
    result = compare(bundle["identity"].get("weights_identity"), target)
    if result["check"] != "match":
        raise refuse(
            "wsp_activation_identity_mismatch",
            "The bundle's activations were not captured on the target weights "
            f"({result['check']}"
            + (f": {', '.join(result['changed'])} differ" if result.get("changed") else "")
            + "). Build the bundle on the target weights, then start again.",
            check=result["check"],
            changed=list(result.get("changed") or []),
        )
    return dict(target)


def check_kind_open(bundle: dict[str, Any], settings: WSPSettings) -> None:
    """Feature 034 (FR-034.5; FTDD §6.8 step 1): the bundle's kind is still enabled when a run on
    it is validated or started, whatever the kind. Before 034 only the J-Lens kinds were re-checked
    here, so an SAE bundle imported while ``WSP_SAE_ENABLED`` was on still ran after it was
    turned off (the latent gap 0.5(b))."""
    from wsp.bundles import kind_enabled

    kind = str(bundle["bundle_kind"])
    if not kind_enabled(kind, settings):
        flag = str(KIND_SPECS[kind].setting).upper()
        raise refuse(
            "wsp_phase_not_enabled",
            f"{kind} bundles are not enabled here; the operator turns on {flag} (Settings, or "
            "forge_set_setting).",
            bundle_kind=kind,
        )


def check_jlens(
    body: dict[str, Any], bundle: dict[str, Any], endpoint: dict[str, Any]
) -> dict[str, Any] | None:
    """Feature 025's freeze checks, in the FTID's order (§3.2) after the sensitivity check: the
    split mapping, the editor is not the subject, the target identity. A non-lens bundle passes
    untouched (``target_weights_identity`` is refused on it). Whether the kind is still enabled
    is :func:`check_kind_open`'s, which ``freeze`` calls first for every kind (034-M debt: this
    function repeated it for the lens kinds)."""
    kind = bundle["bundle_kind"]
    if kind not in JLENS_KINDS:
        if body.get("target_weights_identity") is not None:
            raise refuse(
                "validation_failed", "target_weights_identity applies to a lens bundle only."
            )
        return None
    check_split_mapping(bundle)
    check_editor_not_subject(bundle, endpoint)
    return check_target_identity(body, bundle)


def approval_action(operation: str, locality: str) -> str | None:
    """FR-016.37: external sessions always ask; a local inspect does not; other local ones do."""
    if locality == "external":
        return "wsp_session_external"
    if operation == "inspect":
        return None
    return "wsp_session"


def freeze(
    body: dict[str, Any],
    *,
    bundle: dict[str, Any],
    bundle_imported: bool,
    endpoint: dict[str, Any] | None,
    provider_version: str,
    queued_for_caller: int,
    settings: WSPSettings,
    ancestor_guards: list[dict[str, Any]] | None = None,
) -> Frozen:
    """Validate and freeze ``body``; ``endpoint`` is the stored row ``{id, locality, model}``.
    ``ancestor_guards``: a stacked patch's ancestors' improved metrics (FR-016.55; read by the
    caller, ``lineage.ancestor_guards``)."""
    if not bundle_imported:
        raise refuse(
            "wsp_bundle_not_imported",
            "The bundle's import has not completed; start the run once GET /wsp/bundles/{id} "
            "reports it imported.",
        )
    # Production defect 2026-11-20: a bundle the worker's /work cannot hold is refused here, so
    # the operator is never asked to approve a run that cannot succeed.
    capacity.require_fits(capacity.manifest_bytes(bundle), settings)
    # Production defect 2026-12-22: nor one whose working set exceeds the worker's memory limit.
    capacity.require_memory(bundle, settings)
    if queued_for_caller >= settings.wsp_max_queued_per_caller:
        raise refuse(
            "wsp_queue_limit_reached",
            f"This caller already has {queued_for_caller} queued WSP runs (the limit is "
            f"{settings.wsp_max_queued_per_caller}). Wait for one of them to start, then file "
            "this request again: the limit is checked when an approved request executes too, and "
            "an approval refused here is not retried.",
        )
    sensitivity = bundle["sensitivity"]["value"]
    if body.get("sensitivity") != sensitivity:
        raise refuse(
            "wsp_sensitivity_mismatch",
            "The request's sensitivity is not the bundle's; a caller's claim never loosens the "
            "operator's mark.",
            bundle=sensitivity,
        )
    mode = body.get("mode")
    if mode not in START_MODES:
        raise refuse("validation_failed", "mode must be session or program.")
    if endpoint is None:
        raise refuse("wsp_endpoint_unknown", "No such editor endpoint; register it first.")
    locality = endpoint["locality"]
    effective = effective_sensitivity(sensitivity)
    if locality == "external" and effective == "sensitive":
        raise refuse(
            "wsp_sensitive_data_external_endpoint",
            "A sensitive or unknown-sensitivity bundle cannot be sent to an external editor; use "
            "a local endpoint.",
        )
    check_kind_open(bundle, settings)
    target = check_jlens(body, bundle, endpoint)
    budgets: dict[str, Any] = default_budgets(locality, settings)
    budgets.update(body.get("budgets") or {})
    if "cost_usd" not in budgets:
        budgets["cost_usd"] = settings.wsp_cost_cap_default_usd if locality == "external" else None
    if budgets["cost_usd"] is not None and budgets["cost_usd"] > settings.wsp_cost_cap_max_usd:
        raise refuse(
            "wsp_cost_cap_above_maximum",
            f"A session's cost cap is at most ${settings.wsp_cost_cap_max_usd:g}.",
        )
    # Fix 2026-11-21: a time budget clearly too short for the forward passes asked for.
    capacity.require_time(budgets, bundle, settings)
    kind = body.get("kind")
    if kind not in ("inspect", "create", "repair"):
        raise refuse("validation_failed", "kind must be inspect, create or repair.")
    sets = {s["name"] for s in bundle["heldout_ref"]["sets"]}
    primary = list(body.get("primary_sets") or [])
    if not primary or not set(primary) <= sets:
        raise refuse("validation_failed", "primary_sets must name held-out sets of the bundle.")
    limits: dict[str, Any] = {
        "max_changed_entries": None,
        "allowed_tensors": None,
        "frozen_tensors": [],
    }
    limits.update(body.get("change_limits") or {})
    objective = objective_of(body)
    scope = scope_of(body, limits)
    tools = [_observation_tool(tool) for tool in list(body.get("observation_tools") or [])]
    names = [t["name"] for t in tools]
    check_kind_tools(bundle["bundle_kind"], names)
    if len(set(names)) != len(names):
        raise refuse(
            "validation_failed",
            "An observation tool is named twice; name each tool once, at one version.",
        )
    # 034-B (FTDD 6.8 steps 3 to 5): the objective, the judgeable sets, the sensitivity basis.
    from wsp import bundles as bundles_mod

    barrier_objective = barrier_objective_of(body, bundle)
    bundles_mod.require_barrier_judgeable(bundle, primary, int(settings.wsp_min_rows_per_class))
    check_barrier_sensitivity(bundle, locality)
    parent = body.get("parent") or {"kind": "bundle", "ref": bundle["bundle_sha256"]}
    if (parent or {}).get("kind") != "bundle" or body.get("chain"):
        # Review 016-P2, R16P2-3: FR-016.5's chaining is not wired (the push carries only the
        # bundle's files, the adapter diffs against the bundle, and the intake refuses a patch
        # whose parent is not the request's), so such a run would fail after its approval and its
        # whole budget. Refused here, before either, until chaining is wired.
        raise refuse(
            "wsp_phase_not_enabled",
            "A run on a candidate (parent kind candidate, or chain: true) is not available yet: "
            "start from the bundle (omit parent and chain).",
        )
    if parent.get("ref") != bundle["bundle_sha256"]:
        raise refuse(
            "validation_failed",
            "parent.ref must be this bundle's bundle_sha256 (or omit parent).",
        )
    provider_id = (body.get("provider") or {}).get("id", settings.wsp_default_provider)
    thinking, thinking_tokens = thinking_in_effect(body, endpoint)
    paging = paging_in_effect(body, endpoint)
    python = python_in_effect(body)
    request: dict[str, Any] = {
        "kind": kind,
        "goal": body.get("goal"),
        # FR-016.61 (run-contract revision 8): the declared objective and authorised scope.
        "objective": objective,
        "scope": scope,
        "mode": mode,
        "task": body.get("task"),
        "bundle": body.get("bundle"),
        "sensitivity_declared": sensitivity,
        "parent": parent,
        "chain": bool(body.get("chain", False)),
        "keep_weights": bool(body.get("keep_weights", False)),
        "provider": {"id": provider_id, "version": provider_version},
        "endpoint": {"id": endpoint["id"], "locality": locality, "model": endpoint["model"]},
        "thinking": thinking,
        "budgets": budgets,
        "change_limits": limits,
        "observation_tools": sorted(tools, key=lambda x: str(x["name"])),
        "primary_sets": primary,
        "program_sha256": None,
        "support_set": None,
        "of_run_id": None,
    }
    if output_cap_in_effect(body, endpoint) == "off":
        # Present only when off (the run schema's second optional field): absent means on.
        request["output_cap"] = "off"
    if paging == "off":
        # The engine's only, present only when off (the run schema's third optional field):
        # absent means on.
        request["paging"] = "off"
    if python == "off":
        # FU-8 (F18-D15): the run schema's fourth optional field, present only when off.
        request["python"] = "off"
    # A2 (FR-018.26, FR-018.28; run-contract revision 8): N_eval, the per-action limits and the
    # fitting mode, frozen into every request from A2 on (absent on every request before it,
    # which runs as it ran: no N_eval, today's limits, no fitting guard).
    budgets.setdefault("evaluations", DEFAULT_EVALUATIONS)
    request["action_limits"] = action_limits_in_effect(body, tool_chars_setting())
    request["fitting"] = fitting_in_effect(body)
    # FR-016.55 (WR-46): the guards, fixed here and nowhere later (the verdict reads only these).
    request["guards"] = guards_in_effect(
        body, bundle, primary, float(settings.wsp_tau_ret_pp), ancestor_guards
    )
    gain = min_gain_in_effect(body)
    if gain is not None:
        # FR-016.53: present only when the start body set it.
        request["min_gain_pp"] = gain
    if barrier_objective is not None:
        # 034-B (run-contract revision 12): present only on a barrier repair.
        request["barrier_objective"] = barrier_objective
    if thinking_tokens is not None:
        # Present only with thinking on (the run schema's one optional field): every other
        # request stays valid under a copy of the contract from before it existed.
        request["thinking_tokens"] = thinking_tokens
    if request["keep_weights"] and kind != "create":
        raise refuse("validation_failed", "keep_weights applies to create only.")
    if kind == "create" and mode == "program" and not request["keep_weights"]:
        # E7 K1 (operator 2026-12-17; route R1): a program create builds from zero, as a session
        # does (FR-016.31). A recorded field (run-contract revision 7), present only here, so every
        # program frozen before it (E6 among them) replays and reruns from the bundle's tensors.
        request["start"] = "zeroed"
    if target is not None:
        # Feature 025 (run-contract revision 8): present only when the start body named one.
        request["target_weights_identity"] = target
    margin = construct_margin_in_effect(body, request)
    if margin is not None:
        # E7 (run-contract revision 5): present only when the start body set it, so every request
        # frozen before it, and every request without one, stays valid and hashes as it did.
        request["construct_margin"] = margin
    if (request["bundle"] or {}).get("bundle_sha256") != bundle["bundle_sha256"]:
        raise refuse("validation_failed", "bundle.bundle_sha256 is not the imported bundle's.")
    validate_frozen_request(request)
    caller_ref = body.get("caller_ref")
    if caller_ref is not None and (not isinstance(caller_ref, str) or len(caller_ref) > 128):
        raise refuse("validation_failed", "caller_ref is a string of at most 128 characters.")
    return Frozen(
        request=request,
        request_sha256=jcs_sha256(request),
        approval_action=approval_action(kind, locality),
        locality=locality,
        sensitivity_value=sensitivity,
        sensitivity_effective=effective,
        caller_ref=caller_ref,
    )
