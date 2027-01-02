"""A paging session's ``recall`` answers its page verbatim (2026-12-29, step 8a).

Run ``wsp_22030d9763d7`` (A2, paging, ``tool_chars`` 6,000): a page is a tool answer as the editor
was first sent it, so a long one was already cut to ``tool_chars`` and carries the cut's note
(6,028 characters). Its ``recall`` went through the toolbox's cut again and lost 28 characters
("... [truncated 28 chars]"), so it no longer equalled its page: the transcript logged
``{event: recall, found: false}`` for a recall that found its page, and the answer was offered to
the pager as a NEW page (``p<turn>``), paged out and recalled again (pages p16 and p17 were
recalls). Now ``recall`` is ``bounded`` in a session that pages out: it answers the stored page
exactly, keeps its page's id, and logs ``found: true``. A run recorded before (no
``recall_verbatim`` in its header) replays as it ran.

In process on the engine's own session loop (``Session._loop``), as ``test_paging.py``.
"""

from __future__ import annotations

import contextlib
import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.support.wsp_engine import line_for
from tests.support.wsp_fixtures import FixtureBundle, make_bundle
from wsp_worker.miwsp_engine import paging, prompts
from wsp_worker.miwsp_engine import session as session_mod
from wsp_worker.miwsp_engine import tools as tools_mod
from wsp_worker.miwsp_engine.kernel import ExecResult
from wsp_worker.miwsp_engine.transcript import ScriptedClient, TranscriptWriter, read_script

#: Below the first answer, so that answer is cut before it is a page.
TOOL_CHARS = 1_600
#: A long answer the toolbox cuts (an A2 ``read_tensor`` sizes itself, so it is never cut).
LONG = ("python", {"code": "print('y' * 5000)"})
#: Distinct small turns on unchanged weights (the repeat guard runs each once).
SMALL = [("python", {"code": f"print({n})"}) for n in range(5)]
STEPS = [LONG, *SMALL, ("recall", {"page": "p1"}), ("submit", {"answer": "a"})]
RECALL_TURN = 7
CUT_MARK = prompts.TRUNCATED.split("{")[0]


@pytest.fixture()
def fx(tmp_path: Path) -> FixtureBundle:
    return make_bundle(tmp_path / "bundle", rule="mean", d_model=1024)


def _replies(steps: Sequence[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": f"c{i}", "name": n, "arguments": a}],
        }
        for i, (n, a) in enumerate(steps)
    ]


def _line(tmp: Path, fx: FixtureBundle, **over: Any) -> dict[str, Any]:
    return line_for(
        tmp,
        fx,
        "repair",
        None,
        forward_passes=0,
        max_steps=40,
        tokens=10_000_000,
        editor={"context_window_tokens": 32_768},
        paging="on",
        action_limits={"tool_chars": TOOL_CHARS},
        **over,
    )


class _Kernel:
    """The kernel's answer to a ``print(...)`` cell: what it prints, and no weight deltas (the
    python run itself is not under test; its answer's path through the toolbox and pager is)."""

    def exec(self, code: str) -> ExecResult:
        return ExecResult(str(eval(code.removeprefix("print"))) + "\n")

    def sync(self, names: list[str]) -> None:
        pass


def _run(s: session_mod.Session) -> list[dict[str, Any]]:
    s.kernel = _Kernel()  # type: ignore[assignment]
    s.writer = TranscriptWriter(s.out / "transcript.jsonl", s.header())
    with contextlib.redirect_stdout(io.StringIO()):
        s._loop()
    s.writer.close()
    return [json.loads(x) for x in (s.out / "transcript.jsonl").read_text().splitlines()]


def _tools(lines: list[dict[str, Any]]) -> list[str]:
    return [m["content"] for m in lines if m.get("role") == "tool"]


def _before(s: session_mod.Session) -> None:
    """The engine as it was before 2026-12-29: the toolbox cut a recall's answer again."""
    s.recall_verbatim = False
    s.toolbox.specs["recall"] = tools_mod.recall_spec(s.pager.recall)


def test_a_recall_of_a_cut_page_is_the_page_and_keeps_its_id(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    s = session_mod.Session(_line(tmp_path, fx), client=ScriptedClient(_replies(STEPS)), a2=True)
    assert s.a2 and s.paging.pages_out and s.recall_verbatim
    assert s.toolbox.specs["recall"].bounded  # the wiring, not only the flag
    lines = _run(s)
    assert lines[0]["recall_verbatim"] == session_mod.RECALL_VERBATIM_VERSION
    tools = _tools(lines)
    first = tools[0]
    # The precondition: the read was cut once at tool_chars, with one note, and is the page.
    assert first.count(CUT_MARK) == 1 and len(first) > TOOL_CHARS
    assert first[:TOOL_CHARS] + CUT_MARK in first
    assert s.pager.pages["p1"].text == first
    assert [e["pages"][0]["page"] for e in lines if e.get("event") == "page_out"][:1] == ["p1"]
    # The recall: the page exactly, one note (never a second "[truncated").
    recalled = tools[RECALL_TURN - 1]
    assert recalled == first and recalled.count(CUT_MARK) == 1
    events = [e for e in lines if e.get("event") == "recall"]
    assert events == [{"event": "recall", "turn": RECALL_TURN, "page": "p1", "found": True}]
    # No new page for the recall: its text is held under p1 and offered as p1's candidate.
    assert paging.page_id(RECALL_TURN) not in s.pager.pages
    assert [p.id for p in s.pager.pages.values() if p.turn == RECALL_TURN] == []
    assert [c.page for c in s.pager.candidates if c.turn == RECALL_TURN] == ["p1"]
    assert s.pager.recalls == 1


def test_before_the_fix_the_recall_was_cut_again_and_became_a_new_page(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    """The defect as run ``wsp_22030d9763d7`` recorded it, so the test above is known to bite."""
    s = session_mod.Session(_line(tmp_path, fx), client=ScriptedClient(_replies(STEPS)), a2=True)
    _before(s)
    lines = _run(s)
    tools = _tools(lines)
    recalled = tools[RECALL_TURN - 1]
    # Cut again at tool_chars: the page's own note (about the 3,401 characters the first cut
    # dropped) is replaced by one about its own last characters, as the live run's 28.
    first = tools[0]
    again = first[:TOOL_CHARS] + prompts.TRUNCATED.format(n=f"{len(first) - TOOL_CHARS:,}")
    assert recalled == again != first
    assert [e["found"] for e in lines if e.get("event") == "recall"] == [False]
    assert paging.page_id(RECALL_TURN) in s.pager.pages


@pytest.mark.parametrize("recorded_before", [True, False])
def test_a_replay_follows_the_header_it_was_recorded_with(
    tmp_path: Path, fx: FixtureBundle, recorded_before: bool
) -> None:
    """A run recorded before (no ``recall_verbatim``) replays its re-cut recall, ``found: false``
    and the new page; one recorded after replays the verbatim recall."""
    s = session_mod.Session(
        _line(tmp_path / "run", fx), client=ScriptedClient(_replies(STEPS)), a2=True
    )
    if recorded_before:
        _before(s)
    lines = _run(s)
    assert ("recall_verbatim" in lines[0]) is not recorded_before
    original = s.out / "transcript.jsonl"
    r = session_mod.Session(
        _line(
            tmp_path / "replay",
            fx,
            mode="replay",
            replay_of_mode="session",
            extra=[("transcript.jsonl", "transcript", original)],
        ),
        client=read_script(original),
    )
    assert r.recall_verbatim is not recorded_before
    assert r.toolbox.specs["recall"].bounded is not recorded_before
    replayed = _run(r)
    assert r.replay_divergence is None
    assert _tools(replayed) == _tools(lines)
    pick = ("page_out", "recall")
    assert [e for e in replayed if e.get("event") in pick] == [
        e for e in lines if e.get("event") in pick
    ]
    assert (paging.page_id(RECALL_TURN) in r.pager.pages) is recorded_before
    assert ("recall_verbatim" in replayed[0]) is not recorded_before


def test_a_session_that_does_not_page_out_writes_no_key(tmp_path: Path, fx: FixtureBundle) -> None:
    line = line_for(tmp_path, fx, "repair", None, python=False, paging="off")
    s = session_mod.Session(line)
    assert not s.recall_verbatim and "recall_verbatim" not in s.header()
