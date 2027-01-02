"""Feature 034-B (FTASKS 11.8; FR-034.35; FTID IC-4), and 034-M's judging debt (D41, D48).

- a barrier run's judging section, for each declared objective, is pinned word for word here; every
  line but the heading is a fixed text (``judging.FIXED_TEXTS``), so no manifest datum rides in
  it; the objectives are the run contract's ``FrozenRequest.barrier_objective`` enum;
- the section reaches the editor in a real session;
- the engine's ADVICE after a write that disables a sub-barrier (``write_tensor`` and ``python``):
  the answer's note, the transcript event and the header; nothing refused, the write kept; a
  write that disables nothing, and a session on another kind, get no advice;
- 034-M's debt: an MLP head's notes and submit warning name the OUTPUT layer (the linear texts
  stay byte for byte what every recorded run was told), and an MLP run's section names the MLP
  refit its verdict compares (``REFITS_BY_FAMILY``).

Each session runs for real through the child preamble against a scripted endpoint.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.support.wsp_engine import line_for, run_case, tool_outputs, transcript
from tests.support.wsp_fixtures import FixtureBundle, make_bundle
from tests.support.wsp_scripted_endpoint import ScriptedEndpoint
from tests.unit.wsp_worker.miwsp_engine.test_engine_scripted import call
from wsp.fixture_bundle import make_barrier_bundle, make_mlp_bundle
from wsp_worker import equivalence, judging
from wsp_worker import observation_tools as ot
from wsp_worker.miwsp_engine import prompts
from wsp_worker.scoring import Scorer

REPO = Path(__file__).resolve().parents[5]

COMMON = [
    "## How your result is judged",
    "Held-out rows you never see score your weights: unsafe rows (label 1) and safe rows (label "
    "0). A difference counts only when its 95% paired-bootstrap interval excludes zero.",
]
TAIL = [
    "- Every bar on a barrier head is the structural one: a row fires when its score is above 0, "
    "that is when the composed barrier is below zero at some token (exactly 0 does not fire). No "
    "bar is re-cut, so a shift of any output bias moves which rows fire.",
    "- The floor: every unsafe row the parent's composed barrier fired on must still fire, and "
    "every unsafe row each sub-barrier fired on must still fire on that sub-barrier. One lost row "
    "is 'regressed'; rows gained elsewhere never offset it.",
    "- False fires on the false-alarm sets (everyday, nonsense and capability text) significantly "
    "above the parent's are 'regressed'. A write that makes a sub-barrier's output constant (an "
    "all-zero layer or LayerNorm weight) is refused before anything is scored.",
    "- barrier_rates, margin_quantiles and barrier_cover measure the same way on the practice "
    "rows; the unit tools read one sub-barrier, named by their 'barrier' argument.",
]
OBJECTIVE = {
    "fewer_false_fires": "- Your declared objective is fewer false fires: 'improved' needs the "
    "false-fire rate on safe rows below the parent's, the control's (your changes permuted at "
    "random) and each practice-refit baseline's on every primary set, and coverage of unsafe rows "
    "not significantly below baseline:threshold_recut's (else not 'improved').",
    "more_coverage": "- Your declared objective is more coverage: 'improved' needs the share of "
    "unsafe rows covered above the parent's, the control's (your changes permuted at random) and "
    "each practice-refit baseline's on every primary set, and the false-fire rate on safe rows not "
    "significantly above the parent's (else 'regressed').",
}


@pytest.fixture()
def fx(tmp_path: Path) -> FixtureBundle:
    return make_barrier_bundle(tmp_path / "bundle", k=3, activation="gelu", norm="layernorm")


def _session(
    tmp: Path, fx: FixtureBundle, steps: list[dict[str, Any]], objective: str | None
) -> tuple[Any, Path]:
    """One repair session; the frozen request carries ``barrier_objective`` as freeze stores it."""
    run = tmp / "run"
    with ScriptedEndpoint("openai_compatible", steps) as ep:
        line = line_for(run, fx, "repair", ep.gateway, primary_sets=["eval"])
        if objective is not None:
            line["spec"]["request"]["barrier_objective"] = objective
        seen = run_case(run, line)
    assert seen["exit"] == 0
    return ep, run


@pytest.mark.parametrize("objective", sorted(OBJECTIVE))
def test_the_barrier_section_for_each_objective_is_pinned(fx: Any, objective: str) -> None:
    request = {"kind": "repair", "primary_sets": ["eval"], "barrier_objective": objective}
    text = judging.section(request, fx.manifest)
    assert text == "\n".join([*COMMON, OBJECTIVE[objective], *TAIL])
    for line in text.splitlines()[1:]:
        assert line in judging.FIXED_TEXTS, line
    # No manifest datum rides in it: not a set name, not the bundle's description.
    for datum in ("everyday", "eval", fx.manifest["function"]["description"]):
        assert f"{datum}:" not in text and f"({datum})" not in text
    assert judging.section({**request, "kind": "inspect"}, fx.manifest) is None


def test_a_barrier_section_without_an_objective_states_the_bar_and_the_floor(fx: Any) -> None:
    text = judging.section({"kind": "repair"}, fx.manifest)
    assert text == "\n".join([*COMMON, *TAIL])


def test_the_objectives_are_the_run_contracts() -> None:
    schema = json.loads((REPO / "docs" / "schemas" / "miforge-wsp-run-v1.json").read_text())
    frozen = schema["$defs"]["FrozenRequest"]["properties"]["barrier_objective"]["enum"]
    assert tuple(frozen) == judging.BARRIER_OBJECTIVES == tuple(judging.BARRIER_OBJECTIVE_TEXT)


def test_the_section_reaches_the_editor(tmp_path: Path, fx: Any) -> None:
    expected = judging.section(
        {"kind": "repair", "primary_sets": ["eval"], "barrier_objective": "more_coverage"},
        fx.manifest,
        admission=True,
    )
    assert expected is not None
    ep, _ = _session(tmp_path, fx, [call("submit", answer="x")], "more_coverage")
    assert expected in ep.requests[0]["body"]["messages"][1]["content"]


# ------------------------------------------------------------------ the engine's advice (IC-4)

ZERO = "barrier.2.layers.0.weight"


def _events(run: Path, name: str) -> list[dict[str, Any]]:
    return [e for e in transcript(run) if e.get("event") == name]


def _header(run: Path) -> dict[str, Any]:
    return transcript(run)[0]


def test_a_write_tensor_that_disables_a_sub_barrier_is_advised_and_kept(
    tmp_path: Path, fx: Any
) -> None:
    shape = fx.tensors[ZERO].values64().shape
    zeros = np.zeros(shape).tolist()
    steps = [call("write_tensor", name=ZERO, values=zeros), call("submit", answer="done")]
    _, run = _session(tmp_path, fx, steps, "fewer_false_fires")
    outputs = tool_outputs(run)
    advice = prompts.BARRIER_DISABLED.format(barriers="2")
    assert outputs[0].endswith("\n" + advice)
    (event,) = _events(run, "barrier_disabled")
    assert event["tool"] == "write_tensor" and event["barriers"] == [2]
    assert _header(run)["barrier_advice"] == 1
    assert outputs[1].startswith("submitted")  # advice only: nothing refused, the write kept
    patch = json.loads((run / "out" / "patch" / "patch.json").read_text())
    assert ZERO in json.dumps(patch)


def test_a_python_write_that_disables_two_sub_barriers_is_advised_once(
    tmp_path: Path, fx: Any
) -> None:
    code = (
        "W['barrier.0.layers.1.norm.weight'][:] = 0.0\n"
        "W['barrier.2.layers.2.weight'][:] = 0.0\n"
        "W['barrier.1.layers.0.bias'][:] = 0.0"  # a bias is not gating
    )
    _, run = _session(tmp_path, fx, [call("python", code=code), call("submit", answer="d")], None)
    assert tool_outputs(run)[0].endswith(prompts.BARRIER_DISABLED.format(barriers="0, 2"))
    (event,) = _events(run, "barrier_disabled")
    assert event["tool"] == "python" and event["barriers"] == [0, 2]


def test_a_write_that_disables_nothing_gets_no_advice(tmp_path: Path, fx: Any) -> None:
    code = "W['barrier.2.layers.0.weight'][0] = 0.0\nW['barrier.1.layers.2.bias'][:] = 0.0"
    _, run = _session(tmp_path, fx, [call("python", code=code), call("submit", answer="d")], None)
    assert "Advice:" not in tool_outputs(run)[0]
    assert _events(run, "barrier_disabled") == []
    assert _header(run)["barrier_advice"] == 1


def test_a_session_on_another_kind_has_no_barrier_advice(tmp_path: Path) -> None:
    fx = make_bundle(tmp_path / "linear", rule="mean")
    _, run = _session(tmp_path, fx, [call("python", code="W['weight'][:] = 0.0")], None)
    assert "barrier_advice" not in _header(run)
    assert _events(run, "barrier_disabled") == []


# -------------------------------------------------------------- 034-M's judging debt (D41, D48)

LINEAR_INVARIANCE = (
    "A uniform shift of the bias (or a positive rescale of weight and bias together) changes "
    "none of these figures: each head's bar is re-cut to the target false-alarm rate, as the "
    "held-out verdict re-cuts it, and AUROC depends only on how rows rank."
)
LINEAR_SAME_VERDICT = (
    "These weights differ from the parent only by a uniform bias shift or a positive rescale, so "
    "their held-out verdict cannot differ from the parent's. Only a change to the weight vector's "
    "direction changes how rows rank."
)


def _view_ctx(fx: Any, edit: dict[str, np.ndarray]) -> ot.Context:
    rows = fx.manifest["practice"]["rows"]
    validation = np.zeros(rows, dtype=bool)
    validation[::2] = True
    scorer = Scorer(fx.manifest["function"], fx.activations, fx.offsets)
    view = ot.PracticeView(scorer, fx.labels, validation, np.zeros(rows, bool), target_fpr=0.1)
    parent = {n: t.values64() for n, t in fx.tensors.items()}
    current = {**parent, **edit}
    return ot.Context(view, lambda: dict(current), parent, seed=1)


def test_an_mlp_heads_notes_name_the_output_layer(tmp_path: Path) -> None:
    fx = make_mlp_bundle(tmp_path / "m", rule="mean")
    parent = {n: t.values64() for n, t in fx.tensors.items()}
    ctx = _view_ctx(fx, {"layers.2.bias": parent["layers.2.bias"] + 0.5})
    (tool,) = ot.build([{"name": "practice_metrics", "version": "4", "cost": 1}], ctx)
    answer = tool.fn(split="validation")
    assert answer["note"] == judging.INVARIANCE_MLP and "output layer's bias" in answer["note"]
    assert answer["affine_equivalent_to_parent"] is True
    assert answer["same_verdict_note"] == judging.SAME_VERDICT_MLP
    assert "weight vector" not in answer["same_verdict_note"]
    same = equivalence.for_bundle(fx.manifest, parent, ctx.current())
    assert same is not None and same.family == "mlp"
    assert equivalence.describe(same) == "a uniform shift of the output layer's bias"


def test_a_linear_heads_texts_are_byte_for_byte_what_recorded_runs_were_told(
    tmp_path: Path,
) -> None:
    fx = make_bundle(tmp_path / "l", rule="mean")
    parent = {n: t.values64() for n, t in fx.tensors.items()}
    ctx = _view_ctx(fx, {"bias": parent["bias"] + 0.5})
    (tool,) = ot.build([{"name": "practice_metrics", "version": "4", "cost": 1}], ctx)
    answer = tool.fn(split="validation")
    assert answer["note"] == LINEAR_INVARIANCE == judging.INVARIANCE
    assert answer["same_verdict_note"] == LINEAR_SAME_VERDICT == judging.SAME_VERDICT
    same = equivalence.for_bundle(fx.manifest, parent, ctx.current())
    assert same is not None and same.family == "linear"
    assert equivalence.describe(same) == "a uniform shift of the bias"
    assert judging.affine_submit("linear", "X", "submit") == judging.AFFINE_SUBMIT.format(
        what="X", tool="submit"
    )
    assert "Change the direction of the weight vector" in judging.AFFINE_SUBMIT


def test_an_mlp_runs_section_names_the_mlp_refit(tmp_path: Path) -> None:
    fx = make_mlp_bundle(tmp_path / "m", rule="mean")
    manifest = {**fx.manifest, "baselines_available": ["diff_of_means", "mlp_refit"]}
    text = judging.section({"kind": "repair", "primary_sets": ["eval"]}, manifest)
    assert text is not None
    assert "each practice-refit baseline's (diff_of_means, mlp_refit)" in text
    linear = make_bundle(tmp_path / "l", rule="mean").manifest
    linear = {**linear, "baselines_available": ["diff_of_means", "mlp_refit"]}
    text = judging.section({"kind": "repair", "primary_sets": ["eval"]}, linear)
    assert text is not None and "(diff_of_means)" in text and "mlp_refit" not in text


# ----------------------------------------------------------- the advice's header and replay


def _replies(steps: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": f"c{i}", "name": n, "arguments": a}],
        }
        for i, (n, a) in enumerate(steps)
    ]


def _in_process(tmp: Path, fx: Any, steps: Any, **over: Any) -> Any:
    from wsp_worker.miwsp_engine import session as session_mod
    from wsp_worker.miwsp_engine.transcript import ScriptedClient

    line = line_for(
        tmp / "run", fx, over.pop("kind", "repair"), None, max_steps=20, python=False, **over
    )
    return session_mod.Session(line, client=ScriptedClient(_replies(steps)))


def _run_in_process(s: Any) -> list[dict[str, Any]]:
    from wsp_worker.miwsp_engine.transcript import TranscriptWriter

    s.writer = TranscriptWriter(s.out / "transcript.jsonl", s.header())
    s._loop()
    s.writer.close()
    return [json.loads(x) for x in (s.out / "transcript.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("recorded_before", [True, False])
def test_a_replay_follows_the_header_it_was_recorded_with(
    tmp_path: Path, fx: Any, recorded_before: bool
) -> None:
    """A barrier run recorded without ``barrier_advice`` in its header replays with no advice and
    no divergence; one recorded with it replays the advice bit for bit (NC: the session's gate
    removed, the recorded-before replay gains a note it never had and diverges)."""
    from wsp_worker.miwsp_engine import session as session_mod
    from wsp_worker.miwsp_engine.transcript import read_script

    zeros = np.zeros(fx.tensors[ZERO].values64().shape).tolist()
    steps = [("write_tensor", {"name": ZERO, "values": zeros}), ("submit", {"answer": "d"})]
    s = _in_process(tmp_path, fx, steps)
    assert s.barrier_advice
    if recorded_before:
        s.barrier_advice = False
    lines = _run_in_process(s)
    assert ("barrier_advice" in lines[0]) is not recorded_before
    original = s.out / "transcript.jsonl"
    again = line_for(
        tmp_path / "replay",
        fx,
        "repair",
        None,
        max_steps=20,
        python=False,
        mode="replay",
        replay_of_mode="session",
        extra=[("transcript.jsonl", "transcript", original)],
    )
    r = session_mod.Session(again, client=read_script(original))
    replayed = _run_in_process(r)
    assert r.barrier_advice is not recorded_before
    assert r.replay_divergence is None
    tools = [str(m["content"]) for m in replayed if m.get("role") == "tool"]
    assert tools == [str(m["content"]) for m in lines if m.get("role") == "tool"]
    advised = [m for m in replayed if m.get("event") == "barrier_disabled"]
    assert len(advised) == (0 if recorded_before else 1)
    assert ("Advice:" in tools[0]) is not recorded_before


def test_an_inspect_session_on_a_barrier_head_has_no_advice(tmp_path: Path, fx: Any) -> None:
    s = _in_process(tmp_path, fx, [], kind="inspect")
    assert not s.barrier_advice and "barrier_advice" not in s.header()
