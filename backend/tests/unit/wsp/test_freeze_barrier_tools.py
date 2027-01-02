"""Feature 034-B (FTASKS 11.7; FTDD §6.9): a barrier run's observation tools at freeze.

- a barrier run freezes with the three barrier tools and the unit tools, each at its catalogue
  version and cost (written HERE);
- a barrier run naming ``practice_metrics`` (or any tool that re-cuts a bar) is refused BY NAME
  before anything is queued, and the refusal names the kind's own tools;
- no other kind admits a barrier tool.

(``test_freeze_nonlinear.py`` pins every kind's whole row; this file holds the barrier run's
end-to-end freeze, kept apart so the kind and verdict builders' edits there do not collide.)
"""

from __future__ import annotations

from typing import Any

import pytest

from core.errors import Refusal
from tests.unit.wsp.test_freeze import body, run
from wsp import freeze as freeze_mod
from wsp.fixture_bundle import make_barrier_bundle

BARRIER_TOOLS = [("barrier_cover", "1", 2), ("barrier_rates", "2", 1), ("margin_quantiles", "1", 1)]


@pytest.fixture(scope="module")
def barrier(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return make_barrier_bundle(tmp_path_factory.mktemp("bar")).manifest


@pytest.fixture
def kind_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """The kind's runtime flag is another check's (``check_kind_open``); open it here so the
    tool check is what decides."""
    monkeypatch.setattr(freeze_mod, "check_kind_open", lambda *a, **k: None, raising=False)


def _body(manifest: dict[str, Any], tools: list[str]) -> dict[str, Any]:
    return {**body(manifest), "barrier_objective": "fewer_false_fires", "observation_tools": tools}


def test_a_barrier_run_freezes_with_its_tools(barrier: dict[str, Any], kind_open: None) -> None:
    tools = ["barrier_rates", "margin_quantiles", "barrier_cover", "unit_table", "dead_units"]
    frozen = run(barrier, _body(barrier, tools))
    got = [(t["name"], t["version"], t["cost"]) for t in frozen.request["observation_tools"]]
    assert got == sorted([*BARRIER_TOOLS, ("dead_units", "1", 1), ("unit_table", "1", 1)])


@pytest.mark.parametrize(
    "tool",
    ["practice_metrics", "compare_to_parent", "stratified_false_alarms", "supplement_metrics"],
)
def test_a_barrier_run_naming_a_recut_tool_is_refused_by_name(
    barrier: dict[str, Any], kind_open: None, tool: str
) -> None:
    with pytest.raises(Refusal) as err:
        run(barrier, _body(barrier, ["barrier_rates", tool]))
    assert err.value.code == "validation_failed"
    assert f"; {tool} reads another kind of bundle" in err.value.message
    assert "barrier_rates" in err.value.message and "margin_quantiles" in err.value.message


@pytest.mark.parametrize("tool", ["barrier_rates", "margin_quantiles", "barrier_cover"])
def test_no_other_kind_admits_a_barrier_tool(tool: str) -> None:
    for kind in freeze_mod.KIND_TOOLS:
        if kind == "barrier_probe":
            freeze_mod.check_kind_tools(kind, [tool])
            continue
        with pytest.raises(Refusal, match=f"; {tool} reads another kind of bundle"):
            freeze_mod.check_kind_tools(kind, [tool])
