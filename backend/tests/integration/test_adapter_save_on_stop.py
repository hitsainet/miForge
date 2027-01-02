"""An adapter run that STOPS between save cadence points saves, and its adapter is INDEXED.

Live evidence (2026-12-24): run ``llama-adapter-027-7-2c`` had ``save_every`` 30 and
``watchlist_limit`` fired at step 20. The worker logged ``adapter_saved`` at step 20 - the
loop's run-end save (FR-006.8) DID fire - but ``forge_list_adapters`` and the run's
checkpoints read empty, so nothing could be merged. The adapter save wrote its directory
and no ``mf_adapters`` row; only a full ``reindex`` ever indexed one.

These tests drive the real loop through the real dispatch (the rig of
``test_runtype_dispatch.py``) and assert the INDEX ROW, the payload, and the save count.

Negative controls (recorded in the commit message):
* removing ``upsert_adapter_from_manifest(...)`` from ``AdapterRunType.save`` -> the
  stop-save and cadence tests go red (no row);
* removing the run-end ``ctx.save(result.last_step)`` in ``training.loop.run`` -> the
  stop-save test goes red (no save at step 3).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from models.adapter import Adapter
from tests.integration.test_runtype_dispatch import HUB_RECORD, RUN, _drive, rig  # noqa: F401
from tests.support.jobs import session_for
from tests.support.test_adapter_doubles import adapter_config
from training.runtypes import adapter as adapter_runtype
from training.stop import watchlist_limit
from training.stop.base import Verdict

STOP_AT = 3


@pytest.fixture
def fires_at(monkeypatch: pytest.MonkeyPatch):
    """``watchlist_limit`` fires at a chosen step (the real registry entry, a stubbed reading)."""

    def arm(step: int) -> None:
        def evaluate(self: Any, ctx: Any, config: Any) -> Verdict:
            return Verdict(
                condition=watchlist_limit.NAME,
                triggered=ctx.step >= step,
                observed_at_step=ctx.step,
                detail="stubbed watchlist reading",
            )

        monkeypatch.setattr(watchlist_limit.WatchlistLimit, "evaluate", evaluate)

    return arm


@pytest.fixture
def save_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    real = adapter_runtype.AdapterRunType.save

    def spy(self: Any, ctx: Any) -> Any:
        calls.append(ctx.step)
        return real(self, ctx)

    monkeypatch.setattr(adapter_runtype.AdapterRunType, "save", spy)
    return calls


def _rows(rig) -> list[Adapter]:  # noqa: F811
    with session_for(rig["engine"]) as session:
        rows = list(session.scalars(select(Adapter).where(Adapter.run_id == RUN)))
        session.expunge_all()
        return rows


def _stop(rig, *, save_every: int, max_steps: int = 10):  # noqa: F811
    return _drive(
        rig,
        run_type="adapter",
        record=HUB_RECORD,
        adapter=adapter_config(),
        max_steps=max_steps,
        save_every=save_every,
        stop_conditions={"watchlist_limit": {}},
        run_end_save=True,
    )


class TestAStopBetweenCadencePointsSavesAndIndexes:
    def test_watchlist_limit_at_a_non_cadence_step_saves_ONE_indexed_adapter(
        self,
        rig,  # noqa: F811
        fires_at,
        save_calls,
    ) -> None:
        fires_at(STOP_AT)
        result = _stop(rig, save_every=30)

        assert result.last_step == STOP_AT
        assert save_calls == [STOP_AT], save_calls
        assert len(result.checkpoints) == 1
        rows = _rows(rig)
        assert [r.step for r in rows] == [STOP_AT], (
            "the stop saved an adapter directory but indexed no row: the run lists no "
            "adapter and nothing can be merged (llama-adapter-027-7-2c)"
        )
        row = rows[0]
        assert row.run_id == RUN
        assert row.name.endswith(f":{RUN}:adapter-{STOP_AT}"), row.name
        assert row.adapter_config["rank"] == adapter_config().rank
        assert row.weights_sha256 and len(row.weights_sha256) == 64
        assert Path(result.checkpoints[0]).name.endswith(f"{STOP_AT:06d}"), result.checkpoints

    def test_a_stop_ON_a_cadence_step_saves_once_not_twice(
        self,
        rig,  # noqa: F811
        fires_at,
        save_calls,
    ) -> None:
        fires_at(STOP_AT)
        result = _stop(rig, save_every=STOP_AT)

        assert result.last_step == STOP_AT
        assert save_calls == [STOP_AT], f"saved {len(save_calls)} times: {save_calls}"
        assert [r.step for r in _rows(rig)] == [STOP_AT]

    def test_a_failed_run_saves_nothing_new(
        self,
        rig,  # noqa: F811
        save_calls,
    ) -> None:
        def boom(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError("step failed")

        rig["objective"].loss = boom  # type: ignore[method-assign]
        with pytest.raises(BaseException):  # noqa: B017 - any failure, named or not
            _stop(rig, save_every=30)
        assert save_calls == []
        assert _rows(rig) == []
