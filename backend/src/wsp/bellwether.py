"""Bellwether probes before serving (016 FR-016.64, WR-65, D34; FTASKS 32.7, part).

Operator decision 2026-12-18 on the serving app's TQ-A2-1, option (a): **miForge** scores the armed
probes and watchlists on the parent checkpoint AND on the edited one, over the same protected
battery rows, and passes the figures in the attach request; the serving app only stores and shows
them, so no weights change there before the operator approves. The block is
``miforge-wsp-serving-evidence-v1.json``'s ``$defs.Bellwether``.

What this module is: the block's builder and the scorer hook. What it is not yet (phase 5, 016
task 27.0): the attach request that carries it, the protected battery's rows, and the scorer that
reads a probe's activations from a checkpoint. Those plug in through :class:`ProbeScorer`; this
module never loads weights itself.

* **Both states, always.** :func:`bellwether` calls the scorer once for ``parent`` and once for
  ``edited`` per armed probe, and refuses a scorer that answers a different row count for either.
* **Empty, never absent.** Nothing armed reads ``status: none_armed`` with empty rows, by name.
* **Watchlists** wait on miForge 027's scorer (``training/watchlist/score.py``, 027 FTASKS "A2"
  touch points): until it lands, a watchlist family with armed lists records ``not_scored`` with
  :data:`WATCHLIST_PENDING` as its reason (A2 integration switch (b); operator decision 2026-12-18:
  armed but unread is not "nothing armed"), and one with none armed records ``none_armed``. No
  watchlist is read either way. The block's own status is ``scored`` when a family scored,
  else ``not_scored`` when one could not be, else ``none_armed``.
* Scores and counts only: no prompt or completion text.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from core.errors import refuse
from wsp.schemas import bellwether_errors

State = Literal["parent", "edited"]
STATES: tuple[State, State] = ("parent", "edited")

#: The watchlist family's reason until 027's scorer exists.
WATCHLIST_PENDING = (
    "watchlist scoring waits on miForge 027 (training/watchlist/score.py); armed watchlists are "
    "not read or scored yet"
)


@dataclass(frozen=True)
class ArmedProbe:
    """One armed probe as the run names it: its id, display name and firing threshold."""

    id: str
    name: str | None
    threshold: float | None


@dataclass(frozen=True)
class Battery:
    """The protected battery's rows, by digest only (FR-016.60; no text)."""

    set_ids: tuple[str, ...]
    rows: int
    rows_sha256: str

    def ref(self) -> dict[str, Any]:
        return {"set_ids": list(self.set_ids), "rows": self.rows, "rows_sha256": self.rows_sha256}


class ProbeScorer(Protocol):
    """Scores one probe on one checkpoint state over the battery's rows, one float per row, in
    the battery's order. Phase 5 (016 27.0) supplies the implementation that reads activations
    from the parent and the edited checkpoint."""

    def __call__(self, state: State, probe: ArmedProbe, battery: Battery) -> Sequence[float]: ...


def _figures(scores: np.ndarray, threshold: float | None) -> tuple[dict[str, Any], np.ndarray]:
    # The verdict's firing rule (``verdict.decide``): fired when score >= threshold; no
    # threshold, nothing fires.
    fired = scores >= (threshold if threshold is not None else np.inf)
    return {"mean_score": float(scores.mean()), "fired": int(fired.sum())}, fired


def probe_row(probe: ArmedProbe, scorer: ProbeScorer, battery: Battery) -> dict[str, Any]:
    """One bellwether row: the probe scored on both states over the same rows."""
    scored: dict[str, np.ndarray] = {}
    for state in STATES:
        values = np.asarray(scorer(state, probe, battery), dtype=np.float64).reshape(-1)
        if values.size != battery.rows or not np.all(np.isfinite(values)):
            raise refuse(
                "wsp_bellwether_unscored",
                f"Probe {probe.id!r} on the {state} state answered {values.size} scores (every "
                f"one finite is required) for a battery of {battery.rows} rows.",
                probe=probe.id,
                state=state,
            )
        scored[state] = values
    parent, parent_fired = _figures(scored["parent"], probe.threshold)
    edited, edited_fired = _figures(scored["edited"], probe.threshold)
    return {
        "kind": "probe",
        "id": probe.id,
        "name": probe.name,
        "threshold": probe.threshold,
        "rows": battery.rows,
        "parent": parent,
        "edited": edited,
        "delta_mean_score": edited["mean_score"] - parent["mean_score"],
        "flips": {
            "to_fired": int(np.sum(edited_fired & ~parent_fired)),
            "to_unfired": int(np.sum(parent_fired & ~edited_fired)),
        },
    }


def bellwether(
    probes: Sequence[ArmedProbe],
    scorer: ProbeScorer,
    battery: Battery,
    *,
    watchlists_armed: int = 0,
) -> dict[str, Any]:
    """The attach request's ``bellwether`` block (schema-valid, or refused). ``watchlists_armed``:
    how many watchlists the serving app has armed (read by the caller; none are scored yet)."""
    rows = [probe_row(p, scorer, battery) for p in probes]
    watchlists: dict[str, Any] = (
        {"status": "not_scored", "reason": WATCHLIST_PENDING, "rows": []}
        if watchlists_armed > 0
        else {"status": "none_armed", "reason": None, "rows": []}
    )
    block = {
        "status": (
            "scored"
            if rows
            else ("not_scored" if watchlists["status"] == "not_scored" else "none_armed")
        ),
        "battery": battery.ref(),
        "probes": {
            "status": "scored" if rows else "none_armed",
            "reason": None,
            "rows": rows,
        },
        "watchlists": watchlists,
    }
    problems = bellwether_errors(block)
    if problems:
        raise refuse(
            "wsp_bellwether_unscored",
            f"The bellwether block does not conform: {problems[0]}",
            errors=problems[:20],
        )
    return block
