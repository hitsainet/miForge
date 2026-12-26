"""Gap 9 (E7 K1 ``wsp_85e19f679756``, review ``e7_construct_runs_2026-12-17.md``, 2026-12-18).

K1's program turns took 6 to 11 minutes; the time stop kept back only the final turn, the stored
program's rerun took the rest, and its submitted weights read ``measured: false, reason: no_time``.
With ``measure_reserve`` (header version 1) the stop also keeps back the end's own work, derived
from the run's own timings; the measured line says how long it took, or the time left and needed;
``result.json`` carries ``time_split``. A transcript without the header field replays without it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.support.wsp_engine import line_for, run_main, transcript
from tests.support.wsp_fixtures import FixtureBundle, make_bundle
from tests.unit.wsp_worker.miwsp_engine.test_engine_scripted import call, session
from tests.unit.wsp_worker.test_submitted_measure import LIE, PROGRAM, V4, _in_process
from wsp_worker import submitted_measure
from wsp_worker.miwsp_engine import session as session_mod


@pytest.fixture()
def fx(tmp_path: Path) -> FixtureBundle:
    return make_bundle(tmp_path / "bundle", rule="mean")


def _header(run: Path) -> dict[str, Any]:
    return json.loads((run / "out" / "transcript.jsonl").read_text().splitlines()[0])


def _result(run: Path) -> dict[str, Any]:
    return json.loads((run / "out" / "result.json").read_text())


def _measured(run: Path) -> dict[str, Any]:
    (line,) = [e for e in transcript(run) if e.get("event") == submitted_measure.EVENT]
    return line


def test_a_measured_session_records_the_reserve_and_the_time_split(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    steps = [call("forward_practice_metrics"), call("submit", answer=LIE)]
    _, run, _ = session(tmp_path, fx, "repair", steps, observation_tools=V4, forward_passes=5)
    assert _header(run)["measure_reserve"] == session_mod.MEASURE_RESERVE_VERSION
    split = _result(run)["time_split"]
    assert set(split) == {"editor_s", "programs_s", "measure_s", "session_s"}
    assert split["programs_s"] == 0.0
    assert split["measure_s"] > 0.0  # the forward pass was counted
    line = _measured(run)
    assert line["measured"] is True and line["took_s"] >= 0.0


def test_a_program_session_counts_its_program_runs(tmp_path: Path, fx: FixtureBundle) -> None:
    steps = [
        call("test_program", code=PROGRAM),
        call("submit_program", code=PROGRAM),
        call("submit", answer=LIE),
    ]
    _, run, _ = session(
        tmp_path, fx, "repair", steps, mode="program", observation_tools=V4, forward_passes=5
    )
    split = _result(run)["time_split"]
    assert split["programs_s"] > 0.0 and split["measure_s"] > 0.0
    assert _measured(run)["measured"] is True


def test_an_inspect_and_an_older_tool_version_get_no_reserve(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    _, run, _ = session(tmp_path, fx, "inspect", [call("submit", answer="x")], observation_tools=V4)
    assert "measure_reserve" not in _header(run) and "time_split" not in _result(run)


def test_the_end_reserve_is_the_rerun_the_measurement_and_the_margin(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    s = _in_process(tmp_path, fx)
    assert s.measure_reserve is True
    # Before any measurement: the bytes prior.
    assert s._end_reserve_s() == pytest.approx(s._forward_prior_s + submitted_measure.MARGIN_S)
    s._slowest_measure = 30.0
    assert s._end_reserve_s() == pytest.approx(
        session_mod.MEASURE_SAFETY * 30.0 + submitted_measure.MARGIN_S
    )
    base = s._longest_request + min(
        session_mod.FINAL_MARGIN_S, (1 - session_mod.BUDGET_SHARE) * s.time_s
    )
    assert s._final_reserve_s() == pytest.approx(base + s._end_reserve_s())
    s.measure_reserve = False
    assert s._end_reserve_s() == 0.0
    assert s._final_reserve_s() == pytest.approx(base)


def test_a_program_session_keeps_back_its_slowest_program_run(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    line = line_for(
        tmp_path / "run", fx, "repair", None, python=False, observation_tools=V4, mode="program"
    )
    s = session_mod.Session(line)
    assert s.programs is not None and s.measure_reserve is True
    s.programs.slowest_program_s = 400.0
    s._slowest_measure = 20.0
    assert s._end_reserve_s() == pytest.approx(
        400.0 + session_mod.MEASURE_SAFETY * 20.0 + submitted_measure.MARGIN_S
    )


def test_the_time_stop_comes_early_enough_to_measure(tmp_path: Path, fx: FixtureBundle) -> None:
    """K1's case in small: with the reserve the stop comes while the end still fits."""
    s = _in_process(tmp_path, fx)
    s.time_s = 7200.0
    s._longest_turn = 680.0
    s._longest_request = 60.0
    s._slowest_measure = 300.0
    stop = s._time_stop_s()
    s._time_left = lambda: stop - 1.0  # type: ignore[method-assign]
    assert s._over_budget() == "time_budget"
    s.measure_reserve = False
    assert s._over_budget() is None  # before gap 9 this session ran another turn


def test_without_time_the_line_says_left_and_needed(tmp_path: Path, fx: FixtureBundle) -> None:
    s = _in_process(tmp_path, fx)
    s._time_left = lambda: 1.0  # type: ignore[method-assign]
    s.run()
    line = _measured(s.out.parent)
    assert line["measured"] is False and line["reason"] == "no_time"
    assert line["left_s"] == 1.0
    assert line["needed_s"] == pytest.approx(
        s._measure_estimate_s() + submitted_measure.MARGIN_S, abs=1e-3
    )


def test_a_transcript_without_the_field_replays_without_it(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    steps = [call("submit", answer=LIE)]
    _, first, _ = session(tmp_path / "orig", fx, "repair", steps, observation_tools=V4)
    lines = [json.loads(x) for x in (first / "out" / "transcript.jsonl").read_text().splitlines()]
    old = tmp_path / "old.jsonl"
    header = {k: v for k, v in lines[0].items() if k != "measure_reserve"}
    old.write_text("\n".join(json.dumps(x) for x in [header, *lines[1:]]) + "\n")
    run = tmp_path / "replay"
    line = line_for(
        run,
        fx,
        "repair",
        None,
        mode="replay",
        replay_of_mode="session",
        observation_tools=V4,
        extra=[("transcript.jsonl", "transcript", old)],
    )
    seen = run_main(run, line, mode="replay")
    assert seen["exit"] == 0, seen["stderr"][-3000:]
    assert "measure_reserve" not in _header(run)
    assert "time_split" not in _result(run)
    replayed = _measured(run)
    assert "took_s" not in replayed and "left_s" not in replayed


# ------------------------------------------------- review 2026-12-18: the controls that survived


def _program_session(tmp_path: Path, fx: FixtureBundle) -> session_mod.Session:
    line = line_for(
        tmp_path / "run", fx, "repair", None, python=False, observation_tools=V4, mode="program"
    )
    s = session_mod.Session(line)
    assert s.programs is not None
    return s


def test_submit_program_counts_as_two_runs(
    tmp_path: Path, fx: FixtureBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control N10: ``run_checked`` runs the program twice, so the slowest RUN is half its time."""
    from wsp_worker import program, program_tools

    s = _program_session(tmp_path, fx)
    clock = iter([100.0, 110.0])
    monkeypatch.setattr(program_tools.time, "monotonic", lambda: next(clock))

    def twice(*args: Any, **kwargs: Any) -> Any:
        raise program.ProgramError("stop here")

    monkeypatch.setattr(program, "run_checked", twice)
    assert s.programs is not None
    assert s.programs.submit_program(PROGRAM).startswith("refused:")
    assert s.programs.program_s == pytest.approx(10.0)
    assert s.programs.slowest_program_s == pytest.approx(5.0)


def test_a_refused_test_program_counts_no_stale_measurement(
    tmp_path: Path, fx: FixtureBundle
) -> None:
    """Control N11: a refused ``test_program`` measured nothing, so the last measurement of an
    earlier one is not counted again."""
    s = _program_session(tmp_path, fx)
    tools = s.programs
    assert tools is not None
    assert "refused" not in tools.test_program(PROGRAM)
    assert tools.last_measure_s is not None
    refused = tools.test_program("this is not python (")
    assert "refused" in refused
    assert tools.last_measure_s is None
    s._count_measure("test_program", 999.0)
    assert s._slowest_measure is None and s._measure_s == 0.0


def test_a_replay_from_before_gap_9_estimates_from_the_slowest_forward_pass(
    tmp_path: Path, fx: FixtureBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control N15: a transcript with no ``measure_reserve`` replays the old estimate, twice the
    slowest forward pass (not the gap-9 measurement estimate), and so the old ``no_time``."""
    steps = [call("submit", answer=LIE)]
    _, first, _ = session(tmp_path / "orig", fx, "repair", steps, observation_tools=V4)
    lines = [json.loads(x) for x in (first / "out" / "transcript.jsonl").read_text().splitlines()]
    old = tmp_path / "old.jsonl"
    header = {k: v for k, v in lines[0].items() if k != "measure_reserve"}
    old.write_text("\n".join(json.dumps(x) for x in [header, *lines[1:]]) + "\n")
    line = line_for(
        tmp_path / "replay",
        fx,
        "repair",
        None,
        mode="replay",
        replay_of_mode="session",
        observation_tools=V4,
        extra=[("transcript.jsonl", "transcript", old)],
    )
    s = session_mod.Session(line)
    assert s.replaying and s.measure_reserve is False
    written: list[dict[str, Any]] = []
    s.writer = type("W", (), {"write": lambda self, x: written.append(x)})()  # type: ignore[assignment]
    s._slowest_forward = 40.0
    s._slowest_measure = 3.0  # the gap-9 estimate would be 6 s, and would measure
    s._time_left = lambda: 2 * 40.0 + submitted_measure.MARGIN_S - 1.0  # type: ignore[method-assign]
    seen: list[float] = []
    real = submitted_measure.event

    def spy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs["estimate_s"])
        return real(*args, **kwargs)

    monkeypatch.setattr(submitted_measure, "event", spy)
    s._measure_submitted()
    assert seen == [80.0]
    assert (written[-1]["measured"], written[-1]["reason"]) == (False, "no_time")
    assert "left_s" not in written[-1]  # the old line, as it was recorded
