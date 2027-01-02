"""The threshold register (028 FR-028.20; FPRD section 10, controls M16-M18).

Every registered value equals the live constant that applies it, every entry names a source, the
register is served by the mounted app at ``GET /api/v1/thresholds`` and by the live MCP registry's
``forge_list_thresholds``. The live constants are read from the classes and modules that apply
them (a settings field's declared default, a module constant), never from source text. The WSP
worker ships without ``core``, so its copies are compared here rather than imported there.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from core import thresholds
from core.config import reset_settings
from mcp_server.config import MCPSettings
from mcp_server.server import build_server, tool_names_declared
from mcp_server.tools import CATEGORY_MODULES


def _default(settings_cls: Any, field: str) -> Any:
    return settings_cls.model_fields[field].default


def _live() -> dict[str, list[Any]]:
    """Each registered name -> every live value that must equal it."""
    from services.scoring import retention
    from services.scoring.settings import ScoringSettings
    from services.selectors.settings import SelectorSettings
    from training import budget_guard
    from training.signals.settings import SignalSettings
    from training.stop import loss_plateau
    from wsp import fixture_bundle, freeze, verdict
    from wsp.settings import WSPSettings
    from wsp.weight_ops import evaluator, patch
    from wsp_worker import equivalence, patch_writer, practice_interval
    from wsp_worker import scoring as worker_scoring

    return {
        "dpo_beta": [None],
        "grpo_kl_coefficient": [None],
        "reward_group_size": [_default(SignalSettings, "reward_group_size")],
        "reward_variance_epsilon": [_default(SignalSettings, "reward_variance_epsilon")],
        "plateau_slope_one_sided_z": [loss_plateau.SLOPE_ONE_SIDED_Z],
        "retention_wilson_kappa": [retention.WILSON_KAPPA],
        "scoring_max_prompts": [_default(ScoringSettings, "scoring_max_prompts")],
        "selection_min_n_for_signals": [_default(SelectorSettings, "selection_min_n_for_signals")],
        "wsp_bootstrap_b": [_default(WSPSettings, "wsp_bootstrap_b")],
        "interval_percentile_low": [verdict.CI_LOW, practice_interval.CI_LOW],
        "interval_percentile_high": [verdict.CI_HIGH, practice_interval.CI_HIGH],
        "wsp_min_rows_per_class": [_default(WSPSettings, "wsp_min_rows_per_class")],
        "wsp_min_false_alarm_rows": [_default(WSPSettings, "wsp_min_false_alarm_rows")],
        "wsp_scorer_max_calls_per_heldout": [
            _default(WSPSettings, "wsp_scorer_max_calls_per_heldout")
        ],
        "evaluator_eps": [evaluator.EPS, worker_scoring.EPS, fixture_bundle.EPS],
        "parity_tolerance_abs": [fixture_bundle.PARITY_TOLERANCE],
        "parity_tolerance_rel": [fixture_bundle.PARITY_RELATIVE_TOLERANCE],
        "affine_rtol": [equivalence.RTOL],
        # Read by tests/integration/test_merge_equivalence.py:MERGE_ATOL from the register.
        "merge_parity_atol_fp32": [1e-4],
        "max_construct_margin": [freeze.MAX_CONSTRUCT_MARGIN],
        "sparse_factor": [patch.SPARSE_FACTOR, patch_writer.SPARSE_FACTOR],
        "budget_activation_low_factor": [budget_guard.ACTIVATION_LOW_FACTOR],
        "budget_activation_high_factor": [budget_guard.ACTIVATION_HIGH_FACTOR],
        "budget_safety_fraction": [budget_guard.SAFETY_FRACTION],
    }


def test_the_register_and_the_live_constants_name_the_same_values() -> None:
    assert set(thresholds.BY_NAME) == set(_live())
    assert len(thresholds.BY_NAME) == len(thresholds.REGISTER)


@pytest.mark.parametrize("name", sorted(thresholds.BY_NAME))
def test_each_registered_value_equals_the_live_constant(name: str) -> None:
    registered = thresholds.value(name)
    for live in _live()[name]:
        assert live == registered, f"{name}: live {live!r} != registered {registered!r}"
        assert type(live) is type(registered), name


@pytest.mark.parametrize("item", thresholds.register_items(), ids=lambda i: str(i["name"]))
def test_each_entry_has_a_source(item: dict[str, Any]) -> None:
    source = item["source"]
    assert isinstance(source, dict)
    assert source["kind"] in thresholds.SOURCE_KINDS
    assert isinstance(source["ref"], str) and source["ref"].strip()
    for key in ("unit", "where", "gates"):
        assert isinstance(item[key], str) and item[key].strip(), (item["name"], key)
    if source["kind"] == "to_be_measured":
        assert source["experiment"], item["name"]
    if source["kind"] == "not_a_gate":
        assert str(item["gates"]).startswith("nothing"), item["name"]


def test_the_section_10_pins() -> None:
    """FPRD section 10's defaults, pinned here too (M16-M18 named)."""
    assert thresholds.value("wsp_scorer_max_calls_per_heldout") == 50
    assert thresholds.value("wsp_min_rows_per_class") == 20
    assert thresholds.value("wsp_min_false_alarm_rows") == 1000


@pytest.fixture
def client() -> TestClient:
    reset_settings()
    return TestClient(create_app(), raise_server_exceptions=False)


def test_the_mounted_app_serves_the_register(client: TestClient) -> None:
    response = client.get("/api/v1/thresholds")
    assert response.status_code == 200, response.text
    assert response.json() == {"items": thresholds.register_items()}


def test_forge_list_thresholds_is_live_in_the_settings_category() -> None:
    assert "forge_list_thresholds" in {
        n for module in CATEGORY_MODULES["settings"] for n in tool_names_declared(module)
    }
    mcp, _ = build_server(MCPSettings(auth_token="x" * 32, tool_categories="settings"))
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    assert "forge_list_thresholds" in tools
    annotations = tools["forge_list_thresholds"].annotations
    assert annotations is not None and annotations.read_only_hint is True
