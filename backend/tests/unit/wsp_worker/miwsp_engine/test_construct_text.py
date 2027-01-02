"""E7 (2026-12-12; 018 FTDD addendum §2.4): a create session that builds from zero reads
``prompts.CONSTRUCT_MODE`` in place of WRITE's line, records ``construct_text`` in its header, and
its store starts zeroed only without ``keep_weights``; a repair does neither."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.support.wsp_fixtures import FixtureBundle, make_bundle
from tests.unit.wsp_worker.miwsp_engine.test_engine_scripted import call, session
from wsp_worker.miwsp_engine import prompts


@pytest.fixture()
def fx(tmp_path: Path) -> FixtureBundle:
    return make_bundle(tmp_path / "b", rule="mean")


def _intro(ep: Any) -> str:
    msgs = ep.requests[0]["body"]["messages"]
    return next(m["content"] for m in msgs if m["role"] == "user")


def _header(run: Path) -> dict[str, Any]:
    first = (run / "out" / "transcript.jsonl").read_text().splitlines()[0]
    return json.loads(first)


STATS = [{"name": "class_statistics", "version": "1", "cost": 4}]


def test_a_zero_start_create_without_the_tool_is_not_told_to_use_it(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    """F1 (E7 control ``wsp_2ded5ac573e0``): a zero-start create frozen without class_statistics
    reads the construct line that names no tool, and records construct text 2."""
    ep, run, _ = session(tmp_path, fx, "create", [call("submit", answer="a")])
    intro = _intro(ep)
    assert intro.startswith(prompts.CONSTRUCT_MODE_NO_STATISTICS)
    assert "class_statistics" not in intro
    assert prompts.MODES["write"] not in intro
    assert json.dumps(_header(run)).count('"construct_text": 2') == 1


def test_a_zero_start_create_with_the_tool_is_told_to_use_it(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    ep, run, _ = session(
        tmp_path, fx, "create", [call("submit", answer="a")], observation_tools=STATS
    )
    intro = _intro(ep)
    assert intro.startswith(prompts.CONSTRUCT_MODE)
    assert intro.count("the forward_class_statistics tool reports") == 1
    assert prompts.CONSTRUCT_MODE_NO_STATISTICS not in intro
    assert json.dumps(_header(run)).count('"construct_text": 2') == 1


def test_construct_text_1_replays_the_line_that_names_the_tool(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    """A zero-start create recorded with construct text 1 (as ``wsp_2ded5ac573e0`` was, without
    the tool) replays byte-identical: the old line, and header 1."""
    from tests.support.wsp_engine import line_for, run_main

    _, first, _ = session(tmp_path / "orig", fx, "create", [call("submit", answer="a")])
    lines = [json.loads(x) for x in (first / "out" / "transcript.jsonl").read_text().splitlines()]
    lines[0]["construct_text"] = 1
    old = tmp_path / "old.jsonl"
    old.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    run = tmp_path / "replay"
    line = line_for(
        run,
        fx,
        "create",
        None,
        mode="replay",
        replay_of_mode="session",
        extra=[("transcript.jsonl", "transcript", old)],
    )
    seen = run_main(run, line, mode="replay")
    assert seen["exit"] == 0, seen["stderr"][-3000:]
    replayed = (run / "out" / "transcript.jsonl").read_text()
    assert json.dumps(prompts.CONSTRUCT_MODE)[1:-1] in replayed
    assert json.dumps(prompts.CONSTRUCT_MODE_NO_STATISTICS)[1:-1] not in replayed
    assert json.loads(replayed.splitlines()[0])["construct_text"] == 1


def test_a_repair_keeps_its_line(tmp_path: Path, fx: FixtureBundle) -> None:
    ep, run, _ = session(tmp_path, fx, "repair", [call("submit", answer="a")])
    assert prompts.CONSTRUCT_MODE not in _intro(ep)
    assert '"construct_text"' not in json.dumps(_header(run))


def _first_python_result(ep: Any) -> str:
    """The tool result the editor saw after its first python turn."""
    msgs = ep.requests[1]["body"]["messages"]
    return json.dumps([m for m in msgs if m["role"] == "tool"][-1])


def test_keep_weights_starts_from_the_parent_and_reads_no_construct_line(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    """The keep_weights fix: a create that keeps the parent's weights starts from them (before E7
    the store zeroed every create, ignoring the flag) and is not told it builds from zero."""
    steps = [
        call("python", code="print(float(abs(W['weight']).sum()))"),
        call("submit", answer="a"),
    ]
    ep, run, _ = session(tmp_path / "kept", fx, "create", steps, keep_weights=True)
    kept = _first_python_result(ep)
    assert prompts.CONSTRUCT_MODE not in _intro(ep)
    assert '"construct_text"' not in json.dumps(_header(run))
    ep0, _, _ = session(tmp_path / "zero", fx, "create", steps)
    zeroed = _first_python_result(ep0)
    assert "0.0" in zeroed and kept != zeroed


def test_a_create_recorded_before_e7_replays_without_the_construct_line(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    """Replay gating: a transcript whose header has no ``construct_text`` replays with WRITE's line
    (the request the original's editor saw), so its replay does not diverge."""
    from tests.support.wsp_engine import line_for, run_main

    _, first, _ = session(tmp_path / "orig", fx, "create", [call("submit", answer="a")])
    lines = [json.loads(x) for x in (first / "out" / "transcript.jsonl").read_text().splitlines()]
    old = tmp_path / "old.jsonl"
    header = {k: v for k, v in lines[0].items() if k != "construct_text"}
    old.write_text("\n".join(json.dumps(x) for x in [header, *lines[1:]]) + "\n")
    run = tmp_path / "replay"
    line = line_for(
        run,
        fx,
        "create",
        None,
        mode="replay",
        replay_of_mode="session",
        extra=[("transcript.jsonl", "transcript", old)],
    )
    seen = run_main(run, line, mode="replay")
    assert seen["exit"] == 0, seen["stderr"][-3000:]
    replayed = (run / "out" / "transcript.jsonl").read_text()
    assert prompts.CONSTRUCT_MODE not in replayed
    assert '"construct_text"' not in replayed.splitlines()[0]


# ----------------------------------------------------------------------------- E7 K1: programs

#: Reports the sum of |base| and |bias seen through support.score| as the edit's weight value.
PROBE = (
    "def edit(base, support):\n"
    "    s = float(np.abs(base['weight']).sum())\n"
    "    return {'weight': (np.zeros_like(base['weight']) + np.float32(s))"
    ".astype(base['weight'].dtype)}\n"
)


def _tool_results(ep: Any) -> str:
    msgs = ep.requests[-1]["body"]["messages"]
    return json.dumps([m for m in msgs if m["role"] == "tool"])


def test_a_zero_start_program_reads_its_construct_line_and_starts_from_zero(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    """K1: a program create frozen with ``start: zeroed`` is told it builds from zero, its submitted
    program sees a zero ``base``, and its patch zeroes the untouched ``bias``. The control, the
    same run without the field, starts from the parent (``bias`` unchanged)."""
    steps = [call("submit_program", code=PROBE), call("submit", answer="a")]
    ep, run, _ = session(tmp_path / "zero", fx, "create", steps, mode="program", start="zeroed")
    assert _intro(ep).startswith(prompts.program_construct_mode(1))
    assert prompts.CONSTRUCT_MODE not in _intro(ep)
    patch = json.loads((run / "out" / "patch" / "patch.json").read_text())
    assert "bias" in {t["name"] for t in patch["tensors"]}

    # 2026-12-28 (step 5f): from the parent, PROBE is below the parent's AUROC; told once, the
    # editor submits the program again.
    again = [steps[0], *steps]
    ep0, run0, _ = session(tmp_path / "old", fx, "create", again, mode="program")
    assert prompts.program_construct_mode(1) not in _intro(ep0)
    old = json.loads((run0 / "out" / "patch" / "patch.json").read_text())
    assert "bias" not in {t["name"] for t in old["tensors"]}


def test_a_zero_start_programs_session_reads_see_zero(tmp_path: Path, fx: FixtureBundle) -> None:
    """The session's own Python reads the zeroed store in a zero-start program, never the
    parent's weights (which would hand the editor the answer it is asked to build)."""
    steps = [
        call("python", code="print(float(abs(R['weight']).sum()))"),
        call("submit", answer="a"),
    ]
    ep, _, _ = session(tmp_path / "z", fx, "create", steps, mode="program", start="zeroed")
    ep1, _, _ = session(tmp_path / "p", fx, "create", steps, mode="program")
    assert "0.0" in _first_python_result(ep)
    assert _first_python_result(ep) != _first_python_result(ep1)


def test_an_unknown_construct_text_version_replays_without_a_construct_line(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    """A header naming a version this engine does not know (3) is read as no construct text (the
    WRITE line, no header field), as a pre-E7 transcript is: never a guess at a newer text."""
    from tests.support.wsp_engine import line_for, run_main

    _, first, _ = session(tmp_path / "orig", fx, "create", [call("submit", answer="a")])
    lines = [json.loads(x) for x in (first / "out" / "transcript.jsonl").read_text().splitlines()]
    lines[0]["construct_text"] = 3
    old = tmp_path / "old.jsonl"
    old.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    run = tmp_path / "replay"
    line = line_for(
        run,
        fx,
        "create",
        None,
        mode="replay",
        replay_of_mode="session",
        extra=[("transcript.jsonl", "transcript", old)],
    )
    seen = run_main(run, line, mode="replay")
    replayed = (run / "out" / "transcript.jsonl").read_text() if seen["exit"] == 0 else ""
    assert seen["exit"] == 0, seen["stderr"][-3000:]
    assert "Task type: CONSTRUCT" not in replayed
    assert '"construct_text"' not in replayed.splitlines()[0]
