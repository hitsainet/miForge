"""F4's read surface, plus the out-of-cadence evaluation  (FPRD §7; ADR-012, ADR-013, ADR-018).

Five routes in one module - two routers, because they are two surfaces and FastAPI prefixes
are per-router. Named ``scoring.py`` rather than ``providers.py`` + ``scores.py`` so this
feature adds **one** file to a directory several features write into concurrently.

## Every number names its scale and its sample  (ADR-012)

Every score element carries ``n`` and its provider, so **F9 cannot render a bare ``0.84``**
even by accident. That is enforced by the payload rather than by F9's diligence, and it is
why the obligation lives in this feature: *a bare* ``0.84`` *is a defect in F4's output, not
a gap in F9's rendering.*

The series also carries ``provider_discontinuity`` wherever the run's provider was re-pinned,
so F9 **breaks** the curve there rather than joining two instruments' numbers.

## The refusal is the product

``POST /providers/{name}/check`` exists to tell an operator *why* a provider cannot be used.
When it fails, the named refusal with its ``details`` **is** the useful answer - not a
degraded success.

## Never a credential, and never a response default

``ProviderIdentity`` has no credential field and :meth:`providers.settings.HttpProviderRow.redacted`
has none either, so the only way to leak one is to add it by hand. Do not. And no response
model carries a default that could stand in for a missing value (ADR-018): a
``score: float = 0.0`` default is a fabricated measurement.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any

import sqlalchemy as sa
from fastapi import APIRouter, Body

from api.agent_origin import requires_approval_when_agent
from api.deps import SessionDep
from core.errors import Refusal, refuse
from providers import registry
from providers.base import GenerationParams
from schemas.answers_common import gated_responses
from schemas.answers_runs import (
    RunWatchlistScoresAnswer,
    ScoreCheckProviderAnswer,
    ScoreEvaluateNowAnswer,
    ScoreListProvidersAnswer,
    ScoreRunScoresAnswer,
    ScoreRunScoresAtStepAnswer,
    WatchlistPin,
)
from services import approval_gates
from services.scoring import entrypoint
from services.scoring.settings import exposure_window_steps, get_scoring_settings
from services.scoring.tables import SCORE_ITEMS, SCORES

log = logging.getLogger("miforge.scoring")

providers_router = APIRouter(prefix="/providers", tags=["providers"])
scores_router = APIRouter(prefix="/runs", tags=["scores"])


# --------------------------------------------------------------------------------------
# Providers
# --------------------------------------------------------------------------------------


@providers_router.get("", responses={200: {"model": ScoreListProvidersAnswer}})
def list_providers() -> dict[str, Any]:
    """The **live** registry: every row, available or not, **named either way**.

    Computed from live settings on each call rather than cached at import, as F3's capability
    listing is, so an operator who configures an endpoint sees it without restarting this
    layer.

    An unavailable row is **listed with its reason**, never omitted: *an option missing from
    a response is indistinguishable from one that is broken* (ADR-013).
    """
    rows = registry.list_rows()
    return {
        "providers": [row.payload() for row in rows],
        # Stated on the listing because the judge path is the one place a reader could
        # reasonably expect the in-process provider to serve and it never may (R-02.11).
        "judge_eligible": [row.name for row in rows if row.judge_eligible and row.available],
        "capability_vocabulary": sorted(registry.KNOWN_CAPABILITIES),
    }


@providers_router.post("/{name}/check", responses={200: {"model": ScoreCheckProviderAnswer}})
def check_provider(name: str, prompt: Annotated[str, Body(embed=True)] = "ping") -> dict[str, Any]:
    """A one-prompt liveness and capability probe. **The refusal is the product.**

    Returns the resolved identity, the declared capabilities and the completion's length -
    never the completion text, which is untrusted data read back from a provider and has no
    reason to be echoed into an API response.
    """
    provider = registry.get(name)
    params = GenerationParams(max_tokens=16)
    completions = provider.generate([prompt], params)
    # The capabilities come from the REGISTRY ROW, not from the provider object - and that is
    # a finding rather than a preference. :class:`providers.base.InferenceProvider` declares
    # ``identity``, ``available`` and ``generate`` and **no ``capabilities``**, although
    # FR-004.6 makes capability declaration a requirement and both implementations provide
    # one. Reading it off the provider would depend on a method the gate contract does not
    # promise; the row is the authority this feature actually owns. Reported for foundation
    # task 3.8.
    row = registry.row_for(name)
    return {
        "name": name,
        "identity": provider.identity.model_dump(mode="json"),
        "capabilities": sorted(row.capabilities) if row else [],
        "available": provider.available(),
        "completion_chars": len(completions[0].text) if completions else 0,
    }


# --------------------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------------------


@scores_router.get("/{run_id}/scores", responses={200: {"model": ScoreRunScoresAnswer}})
def run_scores(run_id: str, session: SessionDep) -> dict[str, Any]:
    """One run's score series, with everything a curve needs to be honest.

    ``exposure_window_steps`` is reported as **a number** (FR-004.26, AC-004.15): with a
    retention cadence of N, up to N-1 steps of training can occur between a breach happening
    and being seen, and an operator who was not told that reads the floor as a guarantee it
    is not.
    """
    rows = session.execute(
        sa.select(SCORES).where(SCORES.c.run_id == run_id).order_by(SCORES.c.step, SCORES.c.kind)
    ).mappings()
    settings = get_scoring_settings()
    scores = [_score_payload(row) for row in rows]
    return {
        "run_id": run_id,
        "scores": scores,
        "test_every": settings.test_every,
        "retention_every": settings.retention_every,
        "exposure_window_steps": exposure_window_steps(settings.retention_every),
        # The steps at which the instrument changed. F9 breaks the curve here rather than
        # joining two providers' numbers into one line (FR-004.10).
        "provider_discontinuities": sorted(
            {int(score["step"]) for score in scores if score["provider_discontinuity"]}
        ),
    }


#: The chart legend's sentence for a hollow point (FR-027.11; never colour alone).
WATCHLIST_LEGEND = (
    "Hollow points were read through a lens fitted on other weights (after the first step, the "
    "starting weights): they show how the old lens reads the trained model, not a calibrated "
    "detector result. Points marked ad hoc were scored out of cadence and never stop a run."
)


@scores_router.get(
    "/{run_id}/watchlist-scores", responses={200: {"model": RunWatchlistScoresAnswer}}
)
def run_watchlist_scores(run_id: str, session: SessionDep) -> dict[str, Any]:
    """One run's watchlist series per concept, each point with its freshness (feature 027).

    Rows from ``mf_watchlist_scores``; the pin, the refusal and each point's sentence from the
    run log's ``watchlist`` blocks. No prompt text is in either.
    """
    from training import run_log
    from training.tasks import run_log_root
    from training.watchlist.hook import BLOCK
    from training.watchlist.tables import WATCHLIST_SCORES as T

    pin: dict[str, Any] | None = None
    refused: dict[str, Any] | None = None
    sentences: dict[tuple[int, bool], str | None] = {}
    path = run_log.run_log_path(run_log_root(None), run_id)
    for block in run_log.read_blocks(path, block=BLOCK):
        if block.get("pin") and pin is None:
            # The answer's own fields; the record's acquisition fields (the freshness base a
            # resume carries) stay in the run log.
            pin = {key: block["pin"].get(key) for key in WatchlistPin.model_fields}
        if block.get("refused") and refused is None:
            refused = dict(block["refused"])
        if block.get("scores"):
            sentences[(int(block["step"]), bool(block["out_of_cadence"]))] = block.get(
                "freshness_sentence"
            )
    series: dict[int, dict[str, Any]] = {}
    rows = session.execute(
        sa.select(T)
        .where(T.c.run_id == run_id)
        .order_by(T.c.concept_index, T.c.step, T.c.created_at)
    ).mappings()
    for row in rows:
        entry = series.setdefault(
            int(row["concept_index"]),
            {
                "concept_index": int(row["concept_index"]),
                "concept": row["concept"],
                "scale": row["scale"],
                "points": [],
            },
        )
        entry["points"].append(
            {
                "step": int(row["step"]),
                "score": float(row["score"]),
                "n": int(row["n"]),
                "lens_fresh": bool(row["lens_fresh"]),
                "lens_check": row["lens_check"],
                "out_of_cadence": bool(row["out_of_cadence"]),
                "freshness_sentence": sentences.get(
                    (int(row["step"]), bool(row["out_of_cadence"]))
                ),
            }
        )
    concepts = [series[k] for k in sorted(series)]
    return {
        "run_id": run_id,
        "pin": pin,
        "refused": refused,
        "concepts": concepts,
        "legend": WATCHLIST_LEGEND,
        # 2026-12-24 (defect 5): the run's watchlist_limit, so a chart draws the bound it stops on.
        "limit": watchlist_limit_of(path, concepts),
    }


def watchlist_limit_of(path: Any, concepts: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The run definition's ``watchlist_limit`` (concept, bound, direction, consecutive
    boundaries), from the run log's last definition block, or ``None`` when it has none.

    ``concept`` may name a token or a ``concept_index`` (``training/stop/watchlist_limit.py``);
    ``concept_index`` resolves it against the scored series, ``None`` when nothing matches yet.
    """
    from services.run_launch import DEFINITION_BLOCK
    from training import run_log
    from training.stop.watchlist_limit import NAME

    blocks = list(run_log.read_blocks(path, block=DEFINITION_BLOCK)) if path.is_file() else []
    if not blocks:
        return None
    resolved = blocks[-1].get("resolved") or {}
    for spec in resolved.get("stop_conditions") or ():
        if not isinstance(spec, dict) or spec.get("condition") != NAME:
            continue
        config = spec.get("config") or {}
        concept = config.get("concept")
        index: int | None = None
        for series in concepts:
            if str(series["concept"]) == str(concept) or str(series["concept_index"]) == str(
                concept
            ):
                index = int(series["concept_index"])
                break
        try:
            bound = float(config["bound"])
        except (KeyError, TypeError, ValueError):
            return None
        consecutive = config.get("consecutive_boundaries")
        return {
            "concept": str(concept),
            "concept_index": index,
            "bound": bound,
            "direction": str(config.get("direction")),
            "consecutive_boundaries": None if consecutive is None else int(consecutive),
        }
    return None


@scores_router.get(
    "/{run_id}/scores/{step}",
    responses={200: {"model": ScoreRunScoresAtStepAnswer}},
)
def run_scores_at_step(run_id: str, step: int, session: SessionDep) -> dict[str, Any]:
    """One step's evaluations, with per-prompt detail **where it was retained**.

    Per-prompt detail is prunable and the set score is not (FPRD OQ-6), so an empty ``items``
    list means *pruned or never retained*, not *scored nothing*. Said in the payload with
    ``items_retained`` rather than left for a reader to infer from an empty list.
    """
    rows = list(
        session.execute(
            sa.select(SCORES)
            .where(SCORES.c.run_id == run_id, SCORES.c.step == step)
            .order_by(SCORES.c.kind, SCORES.c.created_at)
        ).mappings()
    )
    if not rows:
        raise refuse(
            "score_not_found",
            f"Run {run_id!r} has no recorded evaluation at step {step}. A step with no "
            f"evaluation is normal on a cadence coarser than every step; this is not an "
            f"error about the run.",
            run_id=run_id,
            step=step,
        )
    payloads: list[dict[str, Any]] = []
    for row in rows:
        items = list(
            session.execute(
                sa.select(SCORE_ITEMS)
                .where(SCORE_ITEMS.c.score_id == row["id"])
                .order_by(SCORE_ITEMS.c.prompt_index)
            ).mappings()
        )
        payload = _score_payload(row)
        payload["items_retained"] = len(items)
        payload["items"] = [
            {
                "prompt_index": item["prompt_index"],
                "verdict": item["verdict"],
                "scalar": item["scalar"],
                "reason_code": item["reason_code"],
                "completion_excerpt": item["completion_excerpt"],
            }
            for item in items
        ]
        payloads.append(payload)
    return {"run_id": run_id, "step": step, "scores": payloads}


@scores_router.post(
    "/{run_id}/evaluate",
    responses={200: {"model": ScoreEvaluateNowAnswer}, **gated_responses()},
)
@requires_approval_when_agent(
    "gpu_start",
    validate=approval_gates.validate_evaluate,
    summary=approval_gates.summarise_evaluate,
)
def evaluate_now(
    run_id: str,
    session: SessionDep,
    kinds: Annotated[list[str] | None, Body(embed=True)] = None,
) -> dict[str, Any]:
    """Evaluate now, out of cadence, against the run's **pinned** provider.

    Recorded with ``out_of_cadence: true`` so it **never silently joins the step series** - an
    operator's ad-hoc check becoming a data point in a curve is how a curve acquires a point
    nobody can explain.
    """
    from models.run import Run

    run = session.get(Run, run_id)
    if run is None:
        raise refuse("run_not_found", f"No run with id {run_id!r}.", run_id=run_id)
    step = run.last_step if run.last_step is not None else 0
    block = entrypoint.evaluate_run(
        run_id=run_id,
        step=int(step),
        out_of_cadence=True,
        kinds=tuple(kinds) if kinds else ("test", "retention"),
        session=session,
    )
    # Feature 027 (FR-027.9): the watchlist too, out of cadence, when the run has one.
    from training import run_log
    from training.tasks import run_log_root
    from training.watchlist import wiring as watchlist_wiring

    # The API process never holds the weights (review R1 #3): the request is recorded and the
    # worker's next boundary scores it out of cadence; the answer says pending, or why not.
    watchlist = watchlist_wiring.score_now(
        session, run, log_path=run_log.run_log_path(run_log_root(None), run_id)
    )
    return {
        "run_id": run_id,
        "step": int(step),
        "out_of_cadence": True,
        "evaluation": block,
        "watchlist": watchlist,
    }


def _score_payload(row: Any) -> dict[str, Any]:
    """One ``mf_scores`` row as a response element. **``n`` and the provider are always here.**"""
    return {
        "step": row["step"],
        "kind": row["kind"],
        "set": row["set_rendered"],
        "score": row["score"],
        "n": row["n"],
        "floor": row["floor"],
        "floor_layer": row["floor_layer"],
        "breached": bool(row["breached"]),
        # FR-028.19: the Wilson 95% bounds (binary aggregations; null otherwise).
        "interval_low": row["interval_low"],
        "interval_high": row["interval_high"],
        "provider": row["provider"],
        "provider_kind": row["provider_kind"],
        "provider_model": row["provider_model"],
        "aggregation": row["aggregation"],
        "decode": row["decode"],
        "subsample_seed": row["subsample_seed"],
        "split_markers": row["split_markers"],
        "reproducible": bool(row["reproducible"]),
        "not_reproducible_reason": row["not_reproducible_reason"],
        "out_of_cadence": bool(row["out_of_cadence"]),
        "provider_discontinuity": bool(row["provider_discontinuity"]),
        "message": _message_for(row),
    }


def _message_for(row: Any) -> str:
    """The one sentence F9 renders beside the number, built **here** so it exists once.

    ADR-012: every number names its scale and sample. ADR-021: user-facing text says what to
    do next. A breach therefore names the set, the score, the floor, the sample and the step
    and states the consequence - rather than describing how the operator should feel.
    """
    base = (
        f"{row['kind'].capitalize()} {row['score']:.3f} on {row['n']} prompts via {row['provider']}"
    )
    if row["floor"] is not None:
        base = f"{base} (floor {row['floor']:.3f})"
    if row["breached"]:
        return (
            f"{base}. Below the floor: the run's stop condition reads this signal. Continue "
            f"from the last checkpoint above the floor, or lower the floor deliberately."
        )
    return f"{base}."


__all__ = ["Refusal", "providers_router", "scores_router"]
