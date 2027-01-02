"""FR-028.19 (F-15): a Wilson 95% interval on every binary retention score, and a breach rule.

The findings report: 200 prompts, true retention 0.80, floor 0.78 - the point rule breaches on
noise about 22% of the time at one check. ``upper_below_floor`` breaches only when the Wilson
upper bound (Brown, Cai and DasGupta 2001, Eq. 4) is below the floor. ``point`` stays the
default and stays strict.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest
import sqlalchemy as sa

from core.errors import Refusal
from providers.base import GenerationParams
from providers.fakes import FakeProvider
from services.scoring import entrypoint, expectations, retention, service, sets
from services.scoring.tables import SCORES
from tests.support import scores as fixtures
from tests.support.db import migrated_engine, session_for

FLOOR = retention.ResolvedFloor(value=0.78, layer="pack_slot")
IDENTITY = FakeProvider(answers="ok").identity
RULE = {"kind": "rule", "name": "len", "config_sha256": None, "expression": '{"min_length": 3}'}


def _closed_form(x: int, n: int, k: float = 1.96) -> tuple[float, float]:
    """Brown et al. (2001) Eq. 4, written out independently of the module."""
    p = x / n
    centre = (x + k**2 / 2) / (n + k**2)
    half = (k * math.sqrt(n) / (n + k**2)) * math.sqrt(p * (1 - p) + k**2 / (4 * n))
    return centre - half, centre + half


def _breaches(score: float, *, rule: str, interval: tuple[float, float] | None) -> bool:
    signal = retention.evaluate_floor(
        score,
        FLOOR,
        run_id="run-1",
        step=1,
        n=200,
        provider=IDENTITY,
        set_ref="retention_set/general@1",
        rule=rule,
        interval=interval,
    )
    return signal is not None


def _rates(draws: int = 4000, n: int = 200, p: float = 0.80, seed: int = 15) -> tuple[float, float]:
    rng = random.Random(seed)
    point = interval_rule = 0
    for _ in range(draws):
        x = sum(1 for _ in range(n) if rng.random() < p)
        bounds = retention.wilson_interval(x, n)
        point += _breaches(x / n, rule="point", interval=bounds)
        interval_rule += _breaches(x / n, rule="upper_below_floor", interval=bounds)
    return point / draws, interval_rule / draws


def test_point_rule_breaches_on_noise_and_interval_rule_does_not() -> None:
    point, interval_rule = _rates()
    assert 0.17 <= point <= 0.27  # the report's 0.216
    assert interval_rule <= 0.03


def test_bounds_equal_the_closed_form() -> None:
    for x, n in ((0, 20), (15, 20), (160, 200), (200, 200), (1, 1)):
        low, high = retention.wilson_interval(x, n)
        want_low, want_high = _closed_form(x, n)
        assert low == pytest.approx(max(0.0, want_low), abs=1e-12)
        assert high == pytest.approx(min(1.0, want_high), abs=1e-12)
        assert low - 1e-12 <= x / n <= high + 1e-12


def test_equality_is_not_a_breach_under_either_rule() -> None:
    assert not _breaches(0.78, rule="point", interval=(0.70, 0.86))
    assert not _breaches(0.70, rule="upper_below_floor", interval=(0.62, 0.78))
    assert _breaches(0.70, rule="upper_below_floor", interval=(0.62, 0.7799))


def test_the_upper_bound_is_what_the_interval_rule_compares() -> None:
    """Lower bound used for upper is a control: (0.70, 0.86) has low < floor < high."""
    assert not _breaches(0.75, rule="upper_below_floor", interval=(0.70, 0.86))


def test_interval_rule_with_no_interval_refuses() -> None:
    with pytest.raises(Refusal) as caught:
        _breaches(0.5, rule="upper_below_floor", interval=None)
    assert caught.value.code == "retention_interval_not_defined"


@pytest.mark.parametrize("aggregation", ["mean", "median", "weighted_mean"])
def test_interval_rule_on_a_non_binary_aggregation_refuses(aggregation: str) -> None:
    with pytest.raises(Refusal) as caught:
        retention.check_breach_rule(aggregation=aggregation, rule="upper_below_floor")
    assert caught.value.code == "retention_interval_not_defined"


def test_default_rule_is_point() -> None:
    assert retention.check_breach_rule(aggregation="mean", rule=None) == "point"
    assert retention.check_breach_rule(aggregation="exact_match_rate", rule=None) == "point"


# --------------------------------------------------------------- wiring through the pass
@pytest.fixture
def session(tmp_path: Path):
    engine = migrated_engine(tmp_path / "db")
    fixtures.create_score_tables(engine)
    with session_for(engine) as session:
        yield session
    engine.dispose()


def _retention_set(passes: int, fails: int) -> sets.ResolvedSet:
    reference = sets.SetReference(
        rendered="retention_set/general@1",
        structured={"type": "retention_set", "name": "general", "version": "1"},
    )
    rows = [{"prompt": f"pass{i}", "group": "g"} for i in range(passes)]
    rows += [{"prompt": f"fail{i}", "group": "g"} for i in range(fails)]
    return sets.resolve("retention", reference, rows, markers=("evaluation_only",))


def _evaluate(session, tmp_path: Path, *, aggregation: str, rule: str):
    expectation = expectations.resolve_expectation(RULE, source="pack")
    spec = service.EvaluationSpec(
        run_id="run-1",
        provider_name="in_process",
        aggregation=aggregation,
        decode=GenerationParams(max_tokens=16, temperature=0.0),
        retention_set=_retention_set(15, 5),
        retention_expectation=expectation,
        floor=FLOOR,
        batch_bound=4,
        retention_breach_rule=rule,
    )
    provider = FakeProvider(answers=lambda prompt, index: "okay" if "pass" in prompt else "no")
    return service.evaluate(
        spec,
        3,
        session=session,
        log_path=tmp_path / "run.jsonl",
        kinds=("retention",),
        provider=provider,
    )


def _row(session):
    return session.execute(sa.select(SCORES)).mappings().one()


def test_the_pass_stores_the_bounds_for_a_binary_aggregation(session, tmp_path: Path) -> None:
    outcome = _evaluate(session, tmp_path, aggregation="exact_match_rate", rule="point")
    want = retention.wilson_interval(15, 20)
    record = outcome.records[0]
    assert record.score == 0.75
    assert (record.interval_low, record.interval_high) == want
    row = _row(session)
    assert (row["interval_low"], row["interval_high"]) == pytest.approx(want, abs=1e-12)
    # 0.75 < 0.78: the point rule breaches.
    assert row["breached"] is True and outcome.breach is not None


def test_the_pass_applies_the_interval_rule(session, tmp_path: Path) -> None:
    """15/20: upper bound about 0.89 > 0.78, so no breach under the interval rule."""
    outcome = _evaluate(session, tmp_path, aggregation="exact_match_rate", rule="upper_below_floor")
    assert outcome.breach is None
    assert _row(session)["breached"] is False


def test_a_non_binary_aggregation_stores_no_bounds(session, tmp_path: Path) -> None:
    outcome = _evaluate(session, tmp_path, aggregation="mean", rule="point")
    row = _row(session)
    assert row["interval_low"] is None and row["interval_high"] is None
    assert outcome.records[0].interval_low is None


def test_the_definition_rule_reaches_the_spec() -> None:
    def loader(slot, kind, settings):  # pragma: no cover - not reached without slots
        raise AssertionError

    spec = entrypoint.spec_from_definition(
        {
            "aggregation": "exact_match_rate",
            "retention_breach_rule": "upper_below_floor",
            "pack_retention_floor": 0.78,
        },
        run_id="run-1",
        load_rows=loader,
    )
    assert spec.retention_breach_rule == "upper_below_floor"
    default = entrypoint.spec_from_definition({}, run_id="run-1", load_rows=loader)
    assert default.retention_breach_rule == "point"
    with pytest.raises(Refusal) as caught:
        entrypoint.spec_from_definition(
            {"aggregation": "mean", "retention_breach_rule": "upper_below_floor"},
            run_id="run-1",
            load_rows=loader,
        )
    assert caught.value.code == "retention_interval_not_defined"
