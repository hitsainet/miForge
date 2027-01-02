"""Refit the budget guard's activation coefficient from measured run peaks.

Operator decision 2026-12-20 ("Measure, then refit"). ``training.activation_budget`` prices a
step's activations as ``C * layers * hidden * max_tokens * batch * dtype_bytes`` plus the
logits, with a PROVISIONAL ``C``. Every run now records its measured peak
(``mf_runs.peak_memory_allocated_bytes``). This script reads the finished runs that set
``max_tokens`` and have a peak, prices each run's fixed terms with the same estimator the guard
uses, and reports the ``C`` each peak implies:

    C = (peak_allocated - fixed_bytes - K_high * logits_bytes) / (layers*hidden*max_tokens*batch*2)

It changes nothing. Read its output, then set ``CHECKPOINTED_LAYER_COEFFICIENT_HIGH`` (and
``_LOW``) in ``backend/src/training/activation_budget.py`` - the recommended high is the largest
implied ``C`` times :data:`MARGIN` - and commit that with the run ids it was fitted from.

    cd backend && PYTHONPATH=.:src python scripts/refit_activation_coefficient.py [run_id ...]

It needs the database (``DATABASE_URL``) and the run's model source readable (a local
``config.json`` or the Hub), exactly as the budget preview does.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

#: Headroom on the largest implied coefficient when recommending ``C_high``.
MARGIN = 1.15


@dataclass(frozen=True)
class Implied:
    run_id: str
    coefficient: float | None
    reason: str | None = None


def implied_coefficient(
    run_id: str,
    definition: Mapping[str, Any],
    peak_allocated_bytes: int | None,
    *,
    architecture_for: Callable[[Mapping[str, Any]], Mapping[str, Any]],
) -> Implied:
    """The ``C`` one run's measured peak implies, or why it implies none."""
    from training import activation_budget
    from training.budget_guard import (
        BYTES_FP32_MASTER,
        BYTES_GRADIENTS,
        BYTES_WEIGHTS,
        OPTIMIZER_STATE_BYTES,
        parameter_count_from_config,
    )
    from training.run_config import RunConfig
    from training.runtypes import adapter_budget
    from training.runtypes.adapters.config import validate as validate_adapter

    if peak_allocated_bytes is None:
        return Implied(run_id, None, "no measured peak")
    run_configuration = dict(definition.get("run_configuration") or {})
    cfg = RunConfig(**{**run_configuration, "seed": None})
    if cfg.max_tokens is None:
        return Implied(run_id, None, "no max_tokens: the sequence length is unknown")
    source = dict(definition.get("model_source") or {})
    config = architecture_for(source)
    if definition.get("run_type") == "adapter":
        projected: Any = adapter_budget.estimate(
            cfg=cfg,
            adapter=validate_adapter(definition.get("adapter") or {}),
            architecture_config=config,
        )
        fixed = projected.fixed_bytes
    else:
        # The full-parameter fixed terms, as ``training.budget_guard.estimate`` prices them.
        params = parameter_count_from_config(config)
        state = OPTIMIZER_STATE_BYTES[cfg.optimizer_state_precision]
        fixed = params * (BYTES_WEIGHTS + BYTES_GRADIENTS + BYTES_FP32_MASTER + state)
    coefficient = activation_budget.fit_layer_coefficient(
        peak_bytes=peak_allocated_bytes,
        fixed_bytes=fixed,
        architecture_config=config,
        max_tokens=cfg.max_tokens,
        batch_size=cfg.batch_size,
        dtype_bytes=BYTES_WEIGHTS,
    )
    if coefficient is None:
        return Implied(run_id, None, "the config states no layers, hidden size or vocabulary")
    return Implied(run_id, coefficient)


def recommend(implied: Iterable[Implied]) -> float | None:
    """``max(C) * MARGIN`` over the runs that implied one, or ``None``."""
    values = [i.coefficient for i in implied if i.coefficient is not None]
    return None if not values else max(values) * MARGIN


def _architecture_from_source(source: Mapping[str, Any]) -> Mapping[str, Any]:
    from services import budget_source
    from training.acquisition.base import AcquisitionSpec

    sized = budget_source.size_of(AcquisitionSpec(**dict(source)), need_config=True)
    config = sized.architecture_config
    if config is None:
        raise RuntimeError("the model source gave no architecture config")
    return config


def main(argv: list[str]) -> int:
    import sqlalchemy as sa

    from db.session import session_scope
    from services.run_launch import read_definition
    from workers.run_record import RUNS

    results: list[Implied] = []
    with session_scope() as session:
        query = sa.select(RUNS.c.id, RUNS.c.peak_memory_allocated_bytes).where(
            RUNS.c.peak_memory_allocated_bytes.is_not(None)
        )
        if argv:
            query = query.where(RUNS.c.id.in_(argv))
        for run_id, peak in session.execute(query).all():
            try:
                definition = read_definition(session, run_id)
                results.append(
                    implied_coefficient(
                        run_id, definition, peak, architecture_for=_architecture_from_source
                    )
                )
            except Exception as exc:  # one unreadable run must not hide the others
                results.append(Implied(run_id, None, f"{type(exc).__name__}: {exc}"))
    print(
        json.dumps(
            {
                "runs": [r.__dict__ for r in results],
                "recommended_checkpointed_coefficient_high": recommend(results),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
