"""FR-028.18 (F-08): the plateau rule's false-stop rates, measured, and ``slope_upper_bound``.

The findings report (``research/miForge-findings.md`` F-08) simulated ``loss_t = 2 - slope*t
+ N(0, sd)`` with a window of 50, a threshold of 1% and a true drop of 5% over the window, and
checked at every step. ``raw`` stopped a run that was still improving every time at sd 0.05.
These tests reproduce that table for ``raw`` (the rule stays as it was, by decision Q10) and
hold the new metric to the rates FR-028.18 names. Every series is seeded, so a rate here is a
fixed number, not a flaky one.
"""

from __future__ import annotations

import math
import random

import pytest

from core.errors import Refusal
from training import stop
from training.stop import loss_plateau
from training.stop.base import StopContext

RUN = "run-plateau-rates"
WINDOW = 50
THRESHOLD = 0.01
HORIZON = 300
#: A true drop of 5% of the starting loss of 2 over one window.
SLOPE = 0.05 * 2.0 / (WINDOW - 1)


def _config(metric: str, window: int = WINDOW, threshold: float = THRESHOLD) -> dict[str, object]:
    return {
        "metric": metric,
        "window": window,
        "min_relative_improvement": threshold,
        "min_steps": window,
    }


def _series(rng: random.Random, *, slope: float, sd: float) -> list[float]:
    return [2.0 - slope * t + rng.gauss(0.0, sd) for t in range(HORIZON)]


def _stops_early(losses: list[float], metric: str) -> bool:
    """Whether the condition fires at any step of the run, checked at every step."""
    condition = stop.resolve(loss_plateau.NAME)
    config = _config(metric)
    for step in range(WINDOW, len(losses) + 1):
        window = tuple(losses[step - WINDOW : step])
        ctx = StopContext(
            RUN,
            step,
            0,
            window_losses=window,
            window_steps=tuple(range(step - WINDOW, step)),
        )
        if condition.evaluate(ctx, config).triggered:
            return True
    return False


def _rate(metric: str, *, slope: float, sd: float, runs: int, seed: int) -> float:
    rng = random.Random(seed)
    return sum(_stops_early(_series(rng, slope=slope, sd=sd), metric) for _ in range(runs)) / runs


# ----------------------------------------------------------------- the report's table
def test_raw_stops_an_improving_run_early_at_sd_005() -> None:
    """The report: 300-step improving run stopped early, ``raw`` 1.00 at sd 0.05."""
    assert _rate("raw", slope=SLOPE, sd=0.05, runs=100, seed=8) >= 0.9


def test_window_mean_stops_about_half_at_sd_005() -> None:
    """The report: ``window_mean`` 0.48 at sd 0.05. Unchanged by this feature."""
    assert 0.3 <= _rate("window_mean", slope=SLOPE, sd=0.05, runs=200, seed=9) <= 0.65


# ----------------------------------------------------------------- the new metric
def test_slope_upper_bound_rarely_stops_an_improving_run() -> None:
    """FR-028.18: at most 5% of 400 seeded improving runs stop within 300 steps."""
    assert _rate("slope_upper_bound", slope=SLOPE, sd=0.05, runs=400, seed=18) <= 0.05


def test_slope_upper_bound_stops_flat_runs() -> None:
    """FR-028.18: at least 95% of flat runs stop within 300 steps."""
    assert _rate("slope_upper_bound", slope=0.0, sd=0.05, runs=400, seed=19) >= 0.95


def test_slope_upper_bound_values_carry_the_closed_form() -> None:
    """``values`` gain slope, slope_se and upper_improvement, matching FTID §6 by hand."""
    losses = (3.0, 2.9, 2.95, 2.7, 2.8)
    w = len(losses)
    tbar = (w - 1) / 2
    ybar = sum(losses) / w
    sxx = w * (w * w - 1) / 12
    beta = sum((t - tbar) * (y - ybar) for t, y in enumerate(losses)) / sxx
    rss = sum((y - (ybar + beta * (t - tbar))) ** 2 for t, y in enumerate(losses))
    se = math.sqrt(rss / (w - 2) / sxx)
    upper = -(beta - 1.645 * se) * (w - 1) / abs(ybar)
    verdict = stop.resolve(loss_plateau.NAME).evaluate(
        StopContext(RUN, 10, 0, window_losses=losses, window_steps=tuple(range(w))),
        _config("slope_upper_bound", window=w, threshold=0.0),
    )
    assert verdict.values["slope"] == pytest.approx(beta, rel=1e-12)
    assert verdict.values["slope_se"] == pytest.approx(se, rel=1e-12)
    assert verdict.values["upper_improvement"] == pytest.approx(upper, rel=1e-12)
    assert verdict.values["improvement"] == pytest.approx(upper, rel=1e-12)
    assert "slope" in verdict.detail


def test_slope_sign_matters() -> None:
    """A falling loss reads as improvement, a rising one does not (slope sign control)."""
    falling = tuple(2.0 - 0.1 * t for t in range(10))
    rising = tuple(2.0 + 0.1 * t for t in range(10))
    condition = stop.resolve(loss_plateau.NAME)
    config = _config("slope_upper_bound", window=10, threshold=0.05)
    ctx = StopContext(RUN, 10, 0, window_steps=tuple(range(10)))
    down = condition.evaluate(
        StopContext(RUN, 10, 0, window_losses=falling, window_steps=ctx.window_steps), config
    )
    up = condition.evaluate(
        StopContext(RUN, 10, 0, window_losses=rising, window_steps=ctx.window_steps), config
    )
    assert down.values["slope"] < 0 and not down.triggered
    assert up.values["slope"] > 0 and up.triggered


def test_slope_upper_bound_uses_the_optimistic_end() -> None:
    """A noisy window with a near-zero fitted slope must not fire when the optimistic end
    of the interval still clears the threshold: the bound is ``slope - z*SE``, not the
    point slope (lower-bound-for-upper control)."""
    losses = (2.0, 2.3, 1.7, 2.2, 1.8, 2.1, 1.9, 2.0)
    verdict = stop.resolve(loss_plateau.NAME).evaluate(
        StopContext(RUN, 10, 0, window_losses=losses, window_steps=tuple(range(8))),
        _config("slope_upper_bound", window=8, threshold=0.05),
    )
    assert verdict.values["upper_improvement"] > 0.05
    assert not verdict.triggered


def test_slope_upper_bound_zero_mean_gives_no_answer() -> None:
    losses = (1.0, -1.0, 1.0, -1.0)
    verdict = stop.resolve(loss_plateau.NAME).evaluate(
        StopContext(RUN, 10, 0, window_losses=losses, window_steps=tuple(range(4))),
        _config("slope_upper_bound", window=4, threshold=0.5),
    )
    assert verdict.values["upper_improvement"] is None
    assert not verdict.triggered


def test_slope_upper_bound_refuses_a_window_under_three() -> None:
    with pytest.raises(Refusal) as caught:
        stop.resolve(loss_plateau.NAME).evaluate(
            StopContext(RUN, 10, 0, window_losses=(1.0, 0.9), window_steps=(0, 1)),
            _config("slope_upper_bound", window=2, threshold=0.01),
        )
    assert caught.value.code == "stop_condition_config_incomplete"


# ----------------------------------------------------------------- pinned lines (M14, M15)
def test_equal_ratio_does_not_fire() -> None:
    """M14: STRICT. A ratio exactly at the threshold is not a plateau."""
    losses = (1.0, 0.75, 0.5)
    verdict = stop.resolve(loss_plateau.NAME).evaluate(
        StopContext(RUN, 10, 0, window_losses=losses, window_steps=(0, 1, 2)),
        _config("raw", window=3, threshold=0.5),
    )
    assert verdict.values["improvement"] == 0.5
    assert not verdict.triggered


def test_window_mean_halves() -> None:
    """M15: ``window_mean`` compares the first half's mean with the second half's."""
    losses = (2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0)
    verdict = stop.resolve(loss_plateau.NAME).evaluate(
        StopContext(RUN, 10, 0, window_losses=losses, window_steps=tuple(range(8))),
        _config("window_mean", window=8, threshold=0.1),
    )
    assert verdict.values["improvement"] == 0.5
