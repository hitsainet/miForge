"""F1 gap 6 (2026-12-17): ``task_tool_warnings`` names an absent observation tool only by its
whole name, bare or ``forward_``-prefixed; a word that merely contains it stays quiet."""

from __future__ import annotations

import pytest

from wsp.runs import TASK_NAMES_ABSENT_TOOL, task_tool_warnings


@pytest.mark.parametrize(
    "task",
    ["Use the statistics you can.", "Call subclass_statistics_x first.", "class_statisticsx", ""],
)
def test_near_misses_stay_quiet(task: str) -> None:
    assert task_tool_warnings({"task": task, "observation_tools": []}) == ()


@pytest.mark.parametrize("task", ["Use class_statistics.", "Call forward_class_statistics now."])
def test_the_tool_name_warns_once(task: str) -> None:
    (warning,) = task_tool_warnings({"task": task, "observation_tools": []})
    assert warning["code"] == TASK_NAMES_ABSENT_TOOL and "'class_statistics'" in warning["message"]


def test_an_offered_tool_does_not_warn() -> None:
    tools = [{"name": "class_statistics", "version": "1"}]
    assert task_tool_warnings({"task": "Use class_statistics.", "observation_tools": tools}) == ()
