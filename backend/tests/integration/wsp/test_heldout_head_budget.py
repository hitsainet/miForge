"""The held-out head budget at validate (034 FTASKS 4.6; D30, OQ-034-H (a); FR-034.16a).

One evaluation scores ``parent``, ``candidate``, the permuted control, 2K selection-matched
controls, the same-support control and every baseline of the bundle (``mlp_refit`` included) on
each held-out set. A run whose count exceeds the scorer's per-set budget is refused
``wsp_heldout_head_budget_exceeded`` before it is frozen, and nothing is queued; at the budget it
is accepted. (The HTTP status lives in ``api/app.py``'s map, added by the routes' builder; this
asserts the code.)
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlalchemy as sa

from core.errors import Refusal
from tests.integration.wsp.mlp_env import mlp_enabled
from tests.integration.wsp.test_dispatch import World, build_world
from tests.support.fake_miworkbench import evaluate_heldout_sets
from wsp import runs
from wsp.fixture_bundle import make_mlp_bundle
from wsp.settings import get_wsp_settings

K = 1
#: parent + candidate + (1 permuted + 2K matched + 1 same-support) + 6 baselines.
HEADS = 2 + (2 * K + 2) + 6


@pytest.fixture()
def mlp_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    # wsp_mlp_enabled is a runtime setting: an env var is ignored once an earlier test on this
    # worker built core.config's settings (review 034-M: the at-budget test was order-dependent).
    monkeypatch.setenv("WSP_CONTROL_DIRECTIONS", str(K))
    with mlp_enabled():
        world = build_world(
            tmp_path,
            monkeypatch,
            maker=lambda root: make_mlp_bundle(root, heldout_sets=evaluate_heldout_sets()),
        )
        yield world
    world.engine.dispose()
    get_wsp_settings.cache_clear()


def _budget(monkeypatch: pytest.MonkeyPatch, value: int) -> None:
    monkeypatch.setenv("WSP_SCORE_MAX_HEADS_PER_SET", str(value))
    get_wsp_settings.cache_clear()


def _queued(world: World) -> int:
    with world.engine.connect() as conn:
        return int(conn.execute(sa.text("SELECT COUNT(*) FROM mf_wsp_runs")).scalar_one())


def test_the_count_is_every_head_one_evaluation_sends(mlp_world: World) -> None:
    with mlp_world.engine.connect() as conn:
        manifest = conn.execute(sa.text("SELECT manifest FROM mf_wsp_bundles")).scalar_one()
    import json

    manifest = json.loads(manifest) if isinstance(manifest, str) else manifest
    assert "mlp_refit" in manifest["baselines_available"]
    assert runs.heads_per_set(manifest, K) == HEADS


def test_one_head_over_the_budget_is_refused_at_validate_and_nothing_is_queued(
    mlp_world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NC: delete the validate check and this run is accepted (red)."""
    _budget(monkeypatch, HEADS - 1)
    with pytest.raises(Refusal) as refused:
        mlp_world.queue()
    assert refused.value.code == "wsp_heldout_head_budget_exceeded"
    assert refused.value.details == {"set": "eval", "heads": HEADS, "budget": HEADS - 1}
    assert _queued(mlp_world) == 0


def test_a_run_exactly_at_the_budget_is_accepted(
    mlp_world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _budget(monkeypatch, HEADS)
    assert mlp_world.queue().startswith("wsp_")
    assert _queued(mlp_world) == 1


def _nonlinear_budget(monkeypatch: pytest.MonkeyPatch, value: int) -> None:
    monkeypatch.setenv("WSP_SCORE_MAX_HEADS_PER_SET_NONLINEAR", str(value))
    get_wsp_settings.cache_clear()


def test_an_mlp_run_over_the_nonlinear_budget_is_refused_naming_it(
    mlp_world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """071 D071-3: the general budget is wide open; the nonlinear budget alone refuses."""
    _budget(monkeypatch, 4096)
    _nonlinear_budget(monkeypatch, HEADS - 1)
    with pytest.raises(Refusal) as refused:
        mlp_world.queue()
    assert refused.value.code == "wsp_heldout_head_budget_exceeded"
    assert refused.value.details == {"set": "eval", "heads": HEADS, "budget": HEADS - 1}
    assert "wsp_score_max_heads_per_set_nonlinear" in refused.value.message
    assert _queued(mlp_world) == 0


def test_the_lower_of_the_two_budgets_applies_to_an_mlp_run(
    mlp_world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _budget(monkeypatch, HEADS - 1)
    _nonlinear_budget(monkeypatch, 4096)
    with pytest.raises(Refusal) as refused:
        mlp_world.queue()
    assert refused.value.details["budget"] == HEADS - 1


def test_the_nonlinear_budget_defaults_to_miworkbenchs_128() -> None:
    from wsp.settings import WSPSettings

    assert WSPSettings.model_fields["wsp_score_max_heads_per_set_nonlinear"].default == 128


def test_a_linear_run_ignores_the_nonlinear_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WSP_CONTROL_DIRECTIONS", str(K))
    _nonlinear_budget(monkeypatch, 2)
    world = build_world(tmp_path, monkeypatch)
    try:
        assert world.queue().startswith("wsp_")
    finally:
        world.engine.dispose()
        get_wsp_settings.cache_clear()
