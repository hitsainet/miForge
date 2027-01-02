"""Feature 034 (FTASKS 3.3; FTDD §6.9): ``freeze.KIND_TOOLS``, the observation tools each bundle
kind admits. The expected sets are written HERE, not read from the module: every existing kind
admits exactly what it admitted before 034, and an MLP run is refused the tools that read one
weight direction (``direction_cosines``, ``class_statistics``), by name (NC M7)."""

from __future__ import annotations

from typing import Any

import pytest

from core.errors import Refusal
from tests.unit.wsp.test_freeze import body, run
from wsp import freeze as freeze_mod
from wsp.fixture_bundle import make_mlp_bundle
from wsp.freeze import CURRENT_OBSERVATION_TOOLS, KIND_TOOLS, check_kind_tools

BEFORE_034_PROBE = {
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
EXPECTED = {
    "linear_probe": BEFORE_034_PROBE,
    "sae": BEFORE_034_PROBE,
    "jlens_layers": {"lens_fidelity"},
    "jlens_watchlist": {"watchlist_rates", "direction_overlap"},
    "mlp_probe": {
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
    },
    "barrier_probe": {
        "barrier_rates",
        "margin_quantiles",
        "barrier_cover",
        "layer_inputs",
        "second_moments",
        "unit_table",
        "unit_top_rows",
        "dead_units",
    },
}


def _admits(kind: str, tool: str) -> bool:
    try:
        check_kind_tools(kind, [tool])
    except Refusal as refused:
        assert refused.code == "validation_failed"
        assert f"; {tool} reads another kind of bundle" in refused.message
        return False
    return True


@pytest.mark.parametrize("kind", sorted(EXPECTED))
def test_each_kind_admits_exactly_its_tools(kind: str) -> None:
    assert set(KIND_TOOLS) == set(EXPECTED)
    admitted = {t for t in CURRENT_OBSERVATION_TOOLS if _admits(kind, t)}
    assert admitted == EXPECTED[kind]


@pytest.fixture(scope="module")
def mlp(tmp_path_factory) -> dict[str, Any]:
    return make_mlp_bundle(tmp_path_factory.mktemp("m")).manifest


@pytest.fixture
def kind_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """The kind's runtime flag is another check's (``check_kind_open``); open it here so the
    tool check is what decides."""
    monkeypatch.setattr(freeze_mod, "check_kind_open", lambda *a, **k: None, raising=False)


@pytest.mark.parametrize("tool", ["direction_cosines", "class_statistics"])
def test_an_mlp_run_naming_a_direction_tool_is_refused_by_name(
    mlp: dict[str, Any], kind_open: None, tool: str
) -> None:
    with pytest.raises(Refusal) as err:
        run(mlp, {**body(mlp), "observation_tools": [tool]})
    assert err.value.code == "validation_failed"
    assert f"; {tool} reads another kind of bundle" in err.value.message
    assert "unit_table" in err.value.message  # the kind's own tools are named


def test_an_mlp_run_freezes_with_its_unit_tools(mlp: dict[str, Any], kind_open: None) -> None:
    tools = ["unit_table", "unit_top_rows", "dead_units", "practice_metrics"]
    frozen = run(mlp, {**body(mlp), "observation_tools": tools})
    assert [(t["name"], t["version"], t["cost"]) for t in frozen.request["observation_tools"]] == [
        ("dead_units", "1", 1),
        ("practice_metrics", "4", 1),
        ("unit_table", "1", 1),
        ("unit_top_rows", "1", 1),
    ]
