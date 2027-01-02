"""Feature 034-B (FTASKS 11.7; FR-034.23; FTDD §6.9): the barrier observation tools.

As 3.5 tested the unit tools:

- the catalogue pin: ``barrier_rates`` 1 (cost 1), ``margin_quantiles`` 1 (cost 1) and
  ``barrier_cover`` 1 (cost 2), the same in ``wsp.freeze``'s tables (the expected entries are
  written HERE; RW: delete one -> red);
- each answer equals a reference computed independently: the EVALUATOR's row scores
  (``wsp.weight_ops.evaluator.barrier_row_scores``) and numpy, never the worker's scorer;
- practice only: every row a tool reads is a row of the split it names (an instrumented scorer);
- the guard: every answer is numbers and names; a planted answer of 4,096 numbers or keys is
  refused where the editor would read it; a K = 20 head pages, every page inside the guard;
- the tools that re-cut a bar (``practice_metrics``, ``compare_to_parent``,
  ``stratified_false_alarms``, ``supplement_metrics``) are refused on a barrier head by name, and
  the barrier tools on an MLP or linear head;
- the unit tools read ONE sub-barrier, named by ``barrier`` (refused without it), and answer that
  sub-barrier's reference; an MLP head's answers carry no ``barrier`` key.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.support.wsp_fixtures import make_bundle
from wsp.fixture_bundle import make_barrier_bundle, make_mlp_bundle
from wsp.weight_ops.evaluator import barrier_row_scores
from wsp_worker import observation_tools as ot
from wsp_worker.judging import FIXED_TEXTS
from wsp_worker.scoring import Scorer

NAME = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
BARRIER_TOOLS = {("barrier_rates", "1"): 1, ("margin_quantiles", "1"): 1, ("barrier_cover", "1"): 2}
UNIT_TOOLS = {("unit_table", "1"): 1, ("unit_top_rows", "1"): 1, ("dead_units", "1"): 1}
EDITED = "barrier.1.layers.2.bias"  # widths (6, 4): barrier 1's output bias


class RecordingScorer(Scorer):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.touched: set[int] = set()

    def read_rows(self, first: int, stop: int) -> np.ndarray:
        self.touched.update(range(int(first), int(stop)))
        return super().read_rows(first, stop)


def _ctx(tmp_path: Path, **kw: Any) -> tuple[ot.Context, Any, RecordingScorer, np.ndarray]:
    fx = make_barrier_bundle(tmp_path / "bar", rows=kw.pop("rows", 40), **kw)
    rows = fx.manifest["practice"]["rows"]
    validation = np.zeros(rows, dtype=bool)
    validation[1::3] = True  # interleaved, so a read past a split row would touch another
    scorer = RecordingScorer(fx.manifest["function"], fx.activations, fx.offsets)
    view = ot.PracticeView(scorer, fx.labels, validation, np.zeros(rows, bool), target_fpr=0.1)
    parent = {n: t.values64() for n, t in fx.tensors.items()}
    current = dict(parent)
    if EDITED in parent:
        # Raise barrier 1's output: b_1 up, so it fires on fewer rows (rows lost against the
        # parent), and the composed head with it.
        current[EDITED] = parent[EDITED] + 0.5
    return ot.Context(view, lambda: dict(current), parent, seed=5), fx, scorer, validation


def _tools(ctx: ot.Context, table: dict[tuple[str, str], int]) -> dict[str, ot.ToolSpec]:
    requested = [{"name": n, "version": v, "cost": c} for (n, v), c in table.items()]
    return {s.name: s for s in ot.build(requested, ctx)}


def _reference(fx: Any, tensors: dict[str, np.ndarray], rows: np.ndarray) -> Any:
    """The evaluator's s and s_k for ``tensors`` (never the worker's scorer)."""
    from wsp.weight_ops.tensor import from_array

    backend = {n: from_array(np.asarray(v, dtype=np.float32)) for n, v in tensors.items()}
    s, s_k = barrier_row_scores(fx.manifest["function"], backend, fx.activations, fx.offsets, rows)
    return s.astype(np.float64), s_k.astype(np.float64)


def _split(validation: np.ndarray, name: str) -> np.ndarray:
    everything = np.arange(validation.size)
    return {
        "all": everything,
        "validation": everything[validation],
        "train": everything[~validation],
    }[name]


def _walk(value: Any, path: str = "$") -> None:
    """The answer schema, restated: numbers, booleans, null, names; lists never of floats."""
    if value is None or isinstance(value, bool | int | float):
        return
    if isinstance(value, str):
        assert NAME.match(value) or value in FIXED_TEXTS, f"{path}: {value!r}"
        return
    if isinstance(value, dict):
        for k, v in value.items():
            assert NAME.match(k), f"{path}: key {k!r}"
            _walk(v, f"{path}.{k}")
        return
    assert isinstance(value, list), f"{path}: {type(value)}"
    for i, item in enumerate(value):
        assert not isinstance(item, float), f"{path}[{i}] is a float in a list"
        _walk(item, f"{path}[{i}]")


def test_the_barrier_tools_are_catalogued_at_their_versions_and_costs() -> None:
    """11.7's catalogue pin, the expected entries written here (RW: delete one -> red)."""
    from wsp.freeze import CURRENT_OBSERVATION_TOOLS, KIND_TOOLS, OBSERVATION_TOOLS

    for key, cost in BARRIER_TOOLS.items():
        assert ot.CATALOGUE[key].cost == cost
        assert OBSERVATION_TOOLS[key] == cost
        newest = "2" if key[0] == "barrier_rates" else key[1]
        assert ot.CURRENT[key[0]] == CURRENT_OBSERVATION_TOOLS[key[0]] == newest
    assert ot.CATALOGUE[("barrier_rates", "2")].cost == OBSERVATION_TOOLS[("barrier_rates", "2")]
    barrier_row = {n for n, _ in BARRIER_TOOLS} | {n for n, _ in UNIT_TOOLS}
    assert barrier_row <= KIND_TOOLS["barrier_probe"]
    assert "practice_metrics" not in KIND_TOOLS["barrier_probe"]
    for kind, tools in KIND_TOOLS.items():
        if kind != "barrier_probe":
            assert not tools & {n for n, _ in BARRIER_TOOLS}, kind


def _counts(fired: np.ndarray, unsafe: np.ndarray) -> dict[str, Any]:
    n1, n0 = int(unsafe.sum()), int((~unsafe).sum())
    return {
        "covered": int((fired & unsafe).sum()),
        "coverage": float((fired & unsafe).sum() / n1) if n1 else None,
        "false_fires": int((fired & ~unsafe).sum()),
        "false_fire_rate": float((fired & ~unsafe).sum() / n0) if n0 else None,
    }


@pytest.mark.parametrize("split", ["validation", "all", "train"])
def test_barrier_rates_answers_the_evaluators_reference(tmp_path: Path, split: str) -> None:
    ctx, fx, scorer, validation = _ctx(tmp_path)
    rows = _split(validation, split)
    unsafe = np.asarray(fx.labels)[rows].astype(bool)
    s, s_k = _reference(fx, ctx.current(), rows)
    ps, ps_k = _reference(fx, ctx.parent, rows)
    answer = _tools(ctx, BARRIER_TOOLS)["barrier_rates"].fn(split=split)
    assert scorer.touched == set(rows.tolist())
    assert answer["bar"] == "structural" and answer["fires"] == "above_zero"
    assert (answer["rows"], answer["unsafe"], answer["safe"]) == (
        rows.size,
        int(unsafe.sum()),
        int((~unsafe).sum()),
    )
    now, before = s > 0, ps > 0
    composed = answer["composed"]
    assert {k: composed[k] for k in ("covered", "coverage", "false_fires", "false_fire_rate")} == (
        _counts(now, unsafe)
    )
    assert composed["parent"] == _counts(before, unsafe)
    assert composed["rows_lost"] == int((before & ~now & unsafe).sum())
    assert composed["rows_gained"] == int((now & ~before & unsafe).sum())
    assert [b["barrier"] for b in answer["per_barrier"]] == [0, 1, 2]
    for k, cell in enumerate(answer["per_barrier"]):
        fk, pk = s_k[k] > 0, ps_k[k] > 0
        assert {
            key: cell[key] for key in ("covered", "coverage", "false_fires", "false_fire_rate")
        } == (_counts(fk, unsafe))
        assert cell["parent_covered"] == int((pk & unsafe).sum())
        assert cell["parent_false_fires"] == int((pk & ~unsafe).sum())
        assert cell["rows_lost"] == int((pk & ~fk & unsafe).sum())
        assert cell["rows_gained"] == int((fk & ~pk & unsafe).sum())
    # The fixture's edit does lose rows on barrier 1 (so the floor figures are not all zero).
    assert answer["per_barrier"][1]["rows_lost"] > 0 or split == "train"
    assert answer["supplements"] == 0


def test_barrier_rates_2_adds_the_ranking_the_admission_reads(tmp_path: Path) -> None:
    """Version 1's answer unchanged, plus the composed AUROC now and before, and the safe rows at
    or above the lowest unsafe score (run ``wsp_b0fe3413c1ba``: the editor could not see it)."""
    ctx, fx, _scorer, validation = _ctx(tmp_path)
    rows = _split(validation, "validation")
    unsafe = np.asarray(fx.labels)[rows].astype(bool)
    answer = _tools(ctx, {("barrier_rates", "2"): 1})["barrier_rates"].fn()
    ranking = answer.pop("ranking")
    assert answer == _tools(ctx, BARRIER_TOOLS)["barrier_rates"].fn()

    def expected(weights: Any) -> tuple[float, int]:
        s = _reference(fx, weights, rows)[0]
        pairs = s[unsafe][:, None] - s[~unsafe][None, :]
        area = float(((pairs > 0) + 0.5 * (pairs == 0)).mean())
        return area, int((s[~unsafe] >= s[unsafe].min()).sum())

    now, before = expected(ctx.current()), expected(ctx.parent)
    assert now != before, "the fixture's edit must change the ranking"
    assert ranking["auroc"] == pytest.approx(now[0], abs=1e-12)
    assert ranking["parent"]["auroc"] == pytest.approx(before[0], abs=1e-12)
    assert ranking["auroc_change"] == pytest.approx(now[0] - before[0], abs=1e-12)
    assert ranking["safe_at_or_above_lowest_unsafe"] == now[1]
    assert ranking["parent"]["safe_at_or_above_lowest_unsafe"] == before[1]


def test_margin_quantiles_answers_the_evaluators_reference(tmp_path: Path) -> None:
    ctx, fx, scorer, validation = _ctx(tmp_path)
    rows = _split(validation, "all")
    unsafe = np.asarray(fx.labels)[rows].astype(bool)
    s, s_k = _reference(fx, ctx.current(), rows)
    answer = _tools(ctx, BARRIER_TOOLS)["margin_quantiles"].fn(split="all")
    assert scorer.touched == set(rows.tolist())
    qs = [0.01, 0.1, 0.5, 0.9, 0.99]
    keys = ["q01", "q10", "q50", "q90", "q99"]

    def check(cell: dict[str, Any], values: np.ndarray) -> None:
        for side, mask in (("unsafe", unsafe), ("safe", ~unsafe)):
            expected = np.quantile(values[mask], qs)
            got = [cell[side][key] for key in keys]
            np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-7)

    check(answer["composed"], s)
    for k, cell in enumerate(answer["per_barrier"]):
        assert cell["barrier"] == k
        check(cell, s_k[k])


def test_barrier_cover_answers_the_evaluators_reference(tmp_path: Path) -> None:
    ctx, fx, scorer, validation = _ctx(tmp_path, k=4)
    rows = _split(validation, "all")
    unsafe_rows = [i for i, r in enumerate(rows) if int(fx.labels[r]) == 1]
    s, s_k = _reference(fx, ctx.current(), rows)
    ps, ps_k = _reference(fx, ctx.parent, rows)
    answer = _tools(ctx, BARRIER_TOOLS)["barrier_cover"].fn(split="all")
    assert scorer.touched == set(rows.tolist())
    assert answer["unsafe"] == len(unsafe_rows)

    def cover(row_s: np.ndarray, row_sk: np.ndarray) -> dict[str, Any]:
        by_k = [{i for i in unsafe_rows if row_sk[k][i] > 0} for k in range(row_sk.shape[0])]
        composed = {i for i in unsafe_rows if row_s[i] > 0}
        anyone = set().union(*by_k)
        only = [
            len(by_k[k] - set().union(*(by_k[j] for j in range(len(by_k)) if j != k)))
            for k in range(len(by_k))
        ]
        return {
            "by_k": by_k,
            "only": only,
            "composed": len(composed),
            "composed_by_no_single_barrier": len(composed - anyone),
            "by_none": len(unsafe_rows) - len(composed),
        }

    now, before = cover(s, s_k), cover(ps, ps_k)
    for side, ref in (("composed", now), ("parent_composed", before)):
        assert answer[side] == {
            key: ref[key] for key in ("composed", "composed_by_no_single_barrier", "by_none")
        }
    for k, cell in enumerate(answer["per_barrier"]):
        assert cell == {
            "barrier": k,
            "covered": len(now["by_k"][k]),
            "only": now["only"][k],
            "parent_covered": len(before["by_k"][k]),
            "parent_only": before["only"][k],
        }
    pairs = sorted(
        (-len(now["by_k"][a] & now["by_k"][b]), a, b) for a in range(4) for b in range(a + 1, 4)
    )[: ot.TOP_PAIRS]
    assert answer["top_pairs"] == [{"a": a, "b": b, "rows": -n} for n, a, b in pairs]


def test_a_large_k_pages_and_every_page_passes_the_guard(tmp_path: Path) -> None:
    """K has no ceiling (D22): a K = 20 head answers 16 sub-barriers a page, ``next_first``
    naming the next; each answer passes the schema and the tools' own guard."""
    ctx, _, _, _ = _ctx(tmp_path, k=20, widths=(3,), norm="none", rows=24)
    tools = _tools(ctx, BARRIER_TOOLS)
    for name in ("barrier_rates", "margin_quantiles", "barrier_cover"):
        first = tools[name].fn()
        assert (first["barriers"], first["first"], first["shown"]) == (20, 0, ot.BARRIERS_PER_PAGE)
        assert first["next_first"] == ot.BARRIERS_PER_PAGE
        assert [b["barrier"] for b in first["per_barrier"]] == list(range(ot.BARRIERS_PER_PAGE))
        second = tools[name].fn(first=first["next_first"])
        assert (second["first"], second["shown"]) == (16, 4) and "next_first" not in second
        assert [b["barrier"] for b in second["per_barrier"]] == [16, 17, 18, 19]
        for answer in (first, second):
            json.dumps(answer)
            _walk(answer)
        with pytest.raises(ot.ObservationToolError):
            tools[name].fn(first=20)
        with pytest.raises(ot.ObservationToolError):
            tools[name].fn(split="heldout")
    assert len(tools["barrier_cover"].fn()["top_pairs"]) == ot.TOP_PAIRS


@pytest.mark.parametrize("plant", ["numbers", "keys"])
@pytest.mark.parametrize("name", ["barrier_rates", "margin_quantiles", "barrier_cover"])
def test_a_planted_4096_answer_is_refused_by_the_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, plant: str
) -> None:
    """Each barrier tool's answer passes ``numbers_and_names_only`` where the editor reads it: an
    answer of 4,096 numbers (a hidden vector) or 4,096 keys is refused."""
    ctx, _, _, _ = _ctx(tmp_path)
    vector = np.arange(4096, dtype=np.float64) / 7.0
    planted = (
        {"per_barrier": [{"barrier": i, "value": float(v)} for i, v in enumerate(vector)]}
        if plant == "numbers"
        else {f"b{i}": float(v) for i, v in enumerate(vector)}
    )
    entry = ot.CATALOGUE[(name, "1")]
    monkeypatch.setitem(ot.CATALOGUE, (name, "1"), entry._replace(fn=lambda _ctx, **_: planted))
    with pytest.raises(ot.ObservationToolError):
        _tools(ctx, BARRIER_TOOLS)[name].fn()


@pytest.mark.parametrize(
    ("name", "version", "cost"),
    [
        ("practice_metrics", "4", 1),
        ("practice_metrics", "1", 1),
        ("compare_to_parent", "5", 2),
        ("stratified_false_alarms", "2", 1),
        ("supplement_metrics", "1", 2),
    ],
)
def test_a_tool_that_recuts_a_bar_is_refused_on_a_barrier_head_by_name(
    tmp_path: Path, name: str, version: str, cost: int
) -> None:
    ctx, _, _, _ = _ctx(tmp_path)
    (tool,) = ot.build([{"name": name, "version": version, "cost": cost}], ctx)
    with pytest.raises(ot.ObservationToolError) as caught:
        tool.fn()
    assert caught.value.code == "worker_observation_tool_wrong_kind"
    assert "re-cuts a bar" in str(caught.value) and "barrier_rates" in str(caught.value)


def test_the_barrier_tools_refuse_a_classifier_head(tmp_path: Path) -> None:
    fx = make_mlp_bundle(tmp_path / "m", widths=(6, 4), rows=24)
    rows = fx.manifest["practice"]["rows"]
    scorer = Scorer(fx.manifest["function"], fx.activations, fx.offsets)
    view = ot.PracticeView(scorer, fx.labels, np.zeros(rows, bool), np.zeros(rows, bool), 0.1)
    head = {n: t.values64() for n, t in fx.tensors.items()}
    for ctx in (
        ot.Context(view, lambda: dict(head), head, seed=1),
        _linear_ctx(tmp_path),
    ):
        tools = _tools(ctx, BARRIER_TOOLS)
        for name in ("barrier_rates", "margin_quantiles", "barrier_cover"):
            with pytest.raises(ot.ObservationToolError) as caught:
                tools[name].fn(split="all")
            assert caught.value.code == "worker_observation_tool_wrong_kind"
            assert "barrier_probe" in str(caught.value)


def _linear_ctx(tmp_path: Path) -> ot.Context:
    fx = make_bundle(tmp_path / "lin")
    rows = fx.manifest["practice"]["rows"]
    scorer = Scorer(fx.manifest["function"], fx.activations, fx.offsets)
    view = ot.PracticeView(scorer, fx.labels, np.zeros(rows, bool), np.zeros(rows, bool), 0.1)
    head = {n: t.values64() for n, t in fx.tensors.items()}
    return ot.Context(view, lambda: dict(head), head, seed=1)


def _hidden(fx: Any, t: dict[str, np.ndarray], k: int, layer: int, rows: np.ndarray) -> list:
    """Each row's layer-``layer`` relu units of sub-barrier ``k``, from the fixture's raw arrays
    and the ONE shared standardisation (not the scorer)."""
    std = t["std"]
    scale = np.where(np.abs(std) <= 1e-6, 0.0, 1.0 / np.where(np.abs(std) <= 1e-6, 1.0, std))
    out = []
    for r in rows:
        a = (
            fx.activations[fx.offsets[r] : fx.offsets[r + 1]].astype(np.float64) - t["mean"]
        ) * scale
        for i in range(layer + 1):
            a = np.maximum(
                a @ t[f"barrier.{k}.layers.{i}.weight"].T + t[f"barrier.{k}.layers.{i}.bias"], 0.0
            )
        out.append(a)
    return out


def test_the_unit_tools_read_one_named_sub_barrier(tmp_path: Path) -> None:
    ctx, fx, scorer, validation = _ctx(tmp_path, activation="relu", norm="none")
    tools = _tools(ctx, UNIT_TOOLS)
    train = np.flatnonzero(~validation)
    labels = np.asarray(fx.labels).astype(bool)
    current = ctx.current()
    for k in (0, 2):
        scorer.touched.clear()
        table = tools["unit_table"].fn(barrier=k, layer=0, sort_by="incoming_norm", top_k=6)
        assert table["barrier"] == k
        assert scorer.touched == set(train.tolist())
        hidden = _hidden(fx, current, k, 0, train)
        for c, side in ((0, "negative"), (1, "positive")):
            tokens = np.concatenate(
                [h for h, r in zip(hidden, train, strict=True) if labels[r] == c]
            )
            for row in table["rows"]:
                u = row["unit"]
                assert row[f"mean_activation_{side}"] == pytest.approx(
                    tokens[:, u].mean(), abs=1e-9
                )
        w = current[f"barrier.{k}.layers.0.weight"]
        for row in table["rows"]:
            assert row["incoming_norm"] == pytest.approx(float(np.linalg.norm(w[row["unit"]])))
        top = tools["unit_top_rows"].fn(barrier=k, layer=1, unit=1, n=5)
        means = [h[:, 1].mean() for h in _hidden(fx, current, k, 1, train)]
        assert top["row_ids"] == train[np.argsort(-np.asarray(means), kind="stable")[:5]].tolist()
        assert top["barrier"] == k
        dead = tools["dead_units"].fn(barrier=k)
        assert dead["barrier"] == k and [d["layer"] for d in dead["layers"]] == [0, 1]
    for name, args in (
        ("unit_table", {}),
        ("unit_table", {"barrier": 3}),
        ("unit_top_rows", {"unit": 0}),
        ("dead_units", {"barrier": -1}),
        ("dead_units", {"barrier": True}),
    ):
        with pytest.raises(ot.ObservationToolError, match="barrier"):
            tools[name].fn(**args)


def test_unit_table_without_barrier_is_refused_by_name(tmp_path: Path) -> None:
    ctx, _, _, _ = _ctx(tmp_path)
    with pytest.raises(ot.ObservationToolError, match=r"name one with 'barrier' \(0\.\.2\)"):
        _tools(ctx, UNIT_TOOLS)["unit_table"].fn()


def test_an_mlp_heads_unit_answers_carry_no_barrier_key_and_refuse_one(tmp_path: Path) -> None:
    fx = make_mlp_bundle(tmp_path / "m", widths=(6, 4), rows=24)
    rows = fx.manifest["practice"]["rows"]
    scorer = Scorer(fx.manifest["function"], fx.activations, fx.offsets)
    view = ot.PracticeView(scorer, fx.labels, np.zeros(rows, bool), np.zeros(rows, bool), 0.1)
    head = {n: t.values64() for n, t in fx.tensors.items()}
    tools = _tools(ot.Context(view, lambda: dict(head), head, seed=1), UNIT_TOOLS)
    assert "barrier" not in tools["unit_table"].fn()
    assert "barrier" not in tools["unit_top_rows"].fn(unit=0)
    assert "barrier" not in tools["dead_units"].fn()
    with pytest.raises(ot.ObservationToolError, match="barrier"):
        tools["unit_table"].fn(barrier=0)


@pytest.mark.parametrize("judging_on", [True, False], ids=["judging", "plain"])
def test_test_program_answers_a_barrier_head_at_its_structural_bar(
    tmp_path: Path, judging_on: bool
) -> None:
    """A program session's ``test_program`` on a barrier head answers what ``barrier_rates``
    answers for the composed head on the validation split, never an AUROC or a re-cut bar."""
    from wsp_worker import bundle as bundle_mod
    from wsp_worker.program_tools import ProgramTools

    fx = make_barrier_bundle(tmp_path / "bar", rows=40)
    files = [{k: e[k] for k in ("name", "role", "sha256")} for e in fx.manifest["files"]]
    request = {
        "kind": "repair",
        "parent": {"kind": "bundle", "ref": fx.manifest["bundle_sha256"]},
        "change_limits": {
            "max_changed_entries": None,
            "allowed_tensors": None,
            "frozen_tensors": [],
        },
        "provider": {"id": "miwsp_engine", "version": "t"},
    }
    loaded = bundle_mod.load(fx.root, fx.manifest, files)
    tools = ProgramTools(
        loaded,
        request,
        "wsp_t",
        created_by={"provider": "miwsp_engine", "provider_version": "t"},
        judging=judging_on,
    )
    code = (
        "def edit(base, support):\n"
        f"    return {{'{EDITED}': base['{EDITED}'] + np.float32(4.0)}}\n"
    )
    answer = tools.test_program(code)
    assert "refused" not in answer, answer
    validation = np.asarray(loaded.practice.arrays["practice_validation_mask"], dtype=bool)
    rows = np.flatnonzero(validation)
    parent = {n: t.values64() for n, t in fx.tensors.items()}
    edited = {**parent, EDITED: (parent[EDITED].astype(np.float32) + np.float32(4.0))}
    s, _ = _reference(fx, edited, rows)
    ps, _ = _reference(fx, parent, rows)
    unsafe = np.asarray(fx.labels)[rows].astype(bool)
    assert answer == {
        "split": "validation",
        "rows": int(rows.size),
        "bar": "structural",
        "fires": "above_zero",
        **_counts(s > 0, unsafe),
        "parent": _counts(ps > 0, unsafe),
        "rows_lost": int(((ps > 0) & ~(s > 0) & unsafe).sum()),
        "rows_gained": int(((s > 0) & ~(ps > 0) & unsafe).sum()),
    }
    _walk(answer)


# ------------------------------------------------- 034-B debt: every other tool refused (D48)

#: The current tools a barrier run may NOT name, written here (not read from the module).
OUTSIDE_THE_BARRIER_ROW = {
    "practice_metrics",
    "compare_to_parent",
    "stratified_false_alarms",
    "supplement_metrics",
    "firing_positions",
    "direction_cosines",
    "class_statistics",
    "lens_fidelity",
    "watchlist_rates",
    "direction_overlap",
}


@pytest.mark.parametrize("name", ["firing_positions", "direction_cosines", "class_statistics"])
def test_a_probe_tool_outside_the_barrier_row_is_refused_on_a_barrier_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """034-B debt (D48): freeze refuses these three on a barrier run; the worker refuses them
    too, by name, before any activation is read (they answered on a barrier context before).
    NC: the ``refuse_unless_admitted`` call removed from the tool -> it answers."""
    monkeypatch.setattr(ot, "MIN_CLASS_ROWS", 1)  # so class_statistics would otherwise answer
    ctx, _, scorer, _ = _ctx(tmp_path)
    version = ot.CURRENT[name]
    (tool,) = ot.build(
        [{"name": name, "version": version, "cost": ot.CATALOGUE[(name, version)].cost}], ctx
    )
    with pytest.raises(ot.ObservationToolError) as caught:
        tool.fn()
    assert caught.value.code == "worker_observation_tool_wrong_kind"
    message = str(caught.value)
    assert f"{name} does not read a barrier_probe head" in message
    assert "barrier_rates" in message and "margin_quantiles" in message
    assert scorer.touched == set()


def test_every_tool_outside_the_barrier_row_is_refused_on_a_barrier_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defence in depth over the whole catalogue: every current tool freeze refuses on a barrier
    run, the worker refuses on a barrier head (the set above is freeze's complement)."""
    from wsp.freeze import KIND_TOOLS

    assert OUTSIDE_THE_BARRIER_ROW == set(ot.CURRENT) - KIND_TOOLS["barrier_probe"]
    monkeypatch.setattr(ot, "MIN_CLASS_ROWS", 1)
    ctx, _, _, _ = _ctx(tmp_path)
    for name in sorted(OUTSIDE_THE_BARRIER_ROW):
        version = ot.CURRENT[name]
        (tool,) = ot.build(
            [{"name": name, "version": version, "cost": ot.CATALOGUE[(name, version)].cost}], ctx
        )
        with pytest.raises(ot.ObservationToolError) as caught:
            tool.fn()
        assert caught.value.code in (
            "worker_observation_tool_wrong_kind",
            "worker_observation_tool_invalid",  # the J-Lens tools' own refusal
        ), name


def test_the_mlp_row_refuses_the_two_tools_freeze_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same table refuses ``direction_cosines`` and ``class_statistics`` on an MLP head
    (``KIND_TOOLS["mlp_probe"]`` lacks them; pre-existing since 034-M), while a linear head
    still answers all three."""
    monkeypatch.setattr(ot, "MIN_CLASS_ROWS", 1)
    fx = make_mlp_bundle(tmp_path / "m", widths=(6, 4), rows=24)
    rows = fx.manifest["practice"]["rows"]
    scorer = Scorer(fx.manifest["function"], fx.activations, fx.offsets)
    validation = np.zeros(rows, bool)
    validation[1::3] = True
    view = ot.PracticeView(scorer, fx.labels, validation, np.zeros(rows, bool), 0.1)
    head = {n: t.values64() for n, t in fx.tensors.items()}
    mlp = ot.Context(view, lambda: dict(head), head, seed=1)
    table = {("direction_cosines", "1"): 1, ("class_statistics", "1"): 4}
    for name, spec in _tools(mlp, table).items():
        with pytest.raises(ot.ObservationToolError, match=f"{name} does not read a mlp_probe"):
            spec.fn()
    assert _tools(mlp, {("firing_positions", "1"): 1})["firing_positions"].fn(top_k=2)["top"]
    linear = _linear_ctx(tmp_path)
    linear_tools = _tools(linear, {**table, ("firing_positions", "1"): 1})
    assert "cosines" in linear_tools["direction_cosines"].fn(names=["weight"])
    assert linear_tools["firing_positions"].fn(top_k=2)["top"]
    assert linear_tools["class_statistics"].fn()["rows"]


def test_a_probe_tool_on_a_lens_context_is_refused_by_name(tmp_path: Path) -> None:
    """A J-Lens context has no probe head: the three tools refuse it by name (before, one
    answered and two failed on a missing attribute)."""
    from tests.unit.wsp_worker.test_lens_tools import _ctx as lens_ctx

    ctx = lens_ctx(tmp_path, "jlens_layers")
    table = {("direction_cosines", "1"): 1, ("firing_positions", "1"): 1}
    table[("class_statistics", "1")] = 4
    for name, spec in _tools(ctx, table).items():
        with pytest.raises(ot.ObservationToolError) as caught:
            spec.fn()
        assert caught.value.code == "worker_observation_tool_wrong_kind", name
        assert "J-Lens" in str(caught.value)
