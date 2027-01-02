"""The WSP worker tests' shared fixture (A2, 2026-12-13).

A2 (``miwsp_engine.a2``) is on in every live session. The tests written before it build a
``Session`` in-process and pin the texts, tool lists and transcripts of a session without it, so
here a session built in this process runs with A2 off unless the test is marked ``a2`` (or passes
``a2=True``). The production default is pinned by ``test_a2_engine.py``
(``test_the_real_entry_point_runs_a2``), through the child entry point, which takes no option.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _a2_off_unless_marked(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("a2") is not None:
        return
    try:
        from wsp_worker.miwsp_engine import session
    except ImportError:  # pragma: no cover - the worker's dependencies are absent
        return
    monkeypatch.setattr(session, "A2_LIVE", False)
