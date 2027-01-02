"""Feature 034-B (FTASKS 11.5's worker half, 11.7): the worker scores a ``barrier_probe`` head.

- every case of miWorkbench 070's vendored case file (``docs/schemas/barrier-probe-cases.json``)
  scores as the FILE says: the row score ``s``, each sub-barrier's ``s_k``, the token scores and
  whether the row fires (``b-zero-exact`` does not, ``b-next-float32-below-zero`` does); a
  ``min`` merge is refused (D50b: ``lse`` is the only merge);
- on fixture bundles the worker equals the evaluator (``wsp.weight_ops.evaluator
  .barrier_row_scores``) and the fixture's pure-Python reference (its parity scores), for each
  activation and norm;
- every score is read through ``Scorer.read_rows`` (the scorer's one read of the map);
- the cache: an edit to ANY head tensor misses it (and a repeat on unchanged weights reads no
  activation); each sub-barrier's ``b_k`` is cached on its own (D48), so an edit to one
  sub-barrier computes only that one, the answer is bit for bit a fresh scorer's whichever rows
  were scored before, every row is scored in its own passes, and the cache is bounded;
- the refusals name what is wrong.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wsp.fixture_bundle import make_barrier_bundle, make_mlp_bundle
from wsp.weight_ops.evaluator import barrier_row_scores, score_rows
from wsp_worker import barrier as barrier_mod
from wsp_worker import kinds, scoring
from wsp_worker.scoring import PREPARE, MlpPrepared, Scorer, ScoringError

REPO = Path(__file__).resolve().parents[4]
CASES = json.loads((REPO / "docs" / "schemas" / "barrier-probe-cases.json").read_text())["cases"]
BY_NAME = {c["name"]: c for c in CASES}


class RecordingScorer(Scorer):
    """Records every row whose activations are read (``read_rows`` is the one read)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.touched: list[int] = []

    def read_rows(self, first: int, stop: int) -> np.ndarray:
        self.touched.extend(range(int(first), int(stop)))
        return super().read_rows(first, stop)


def _case_function(case: dict[str, Any], merge: str) -> dict[str, Any]:
    p = case["params"]
    pb = p["per_barrier"]
    return {
        "kind": "barrier_probe/v1",
        "barrier": {
            "activation": pb["activation"],
            "widths": pb["hidden_widths"],
            "norm": pb["norm"],
            "norm_eps": pb["norm_eps"],
            "barriers": [str(k) for k in range(p["k"])],
            "kappa": p["kappa"],
            "delta": p["delta"],
            "merge": merge,
        },
    }


def _case_scorer(case: dict[str, Any], merge: str) -> tuple[Scorer, dict[str, np.ndarray]]:
    acts = np.asarray(case["activations"], dtype=np.float32)
    offsets = np.array([0, acts.shape[0]], dtype=np.int64)
    tensors = {n: np.asarray(v, dtype=np.float32) for n, v in case["tensors"].items()}
    return Scorer(_case_function(case, merge), acts, offsets, workers=1), tensors


def test_the_case_file_has_both_boundaries_and_a_large_k() -> None:
    """The cases this file leans on are present (a re-vendored file that dropped one would turn
    the parametrised tests below silently thinner)."""
    assert {"b-zero-exact", "b-next-float32-below-zero", "k14-gelu-layernorm"} <= set(BY_NAME)
    assert BY_NAME["b-zero-exact"]["expected"]["fires"] is False
    assert BY_NAME["b-next-float32-below-zero"]["expected"]["fires"] is True
    assert len(CASES) >= 27


@pytest.mark.parametrize("name", sorted(BY_NAME))
def test_every_case_scores_as_the_case_file_says(name: str) -> None:
    case = BY_NAME[name]
    expected = case["expected"]
    merge = case["params"]["merge_rule_default"]
    assert merge == "lse"
    scorer, tensors = _case_scorer(case, merge)
    s, s_k = scorer.barrier_scores(tensors, [0])
    assert s.dtype == np.float32 and s_k.dtype == np.float32
    assert s_k.shape == (case["params"]["k"], 1)
    assert float(s[0]) == pytest.approx(expected["row_score"], rel=1e-6, abs=1e-7)
    np.testing.assert_allclose(
        s_k[:, 0].astype(np.float64), expected["row_scores_per_barrier"], rtol=1e-6, atol=1e-7
    )
    assert bool(barrier_mod.fired(s)[0]) is expected["fires"]
    # The token score (column 0 of the scorer's table) is -B, token for token.
    np.testing.assert_allclose(
        scorer.token_scores(tensors, 0), expected["token_scores"], rtol=1e-6, atol=1e-7
    )
    # A barrier row's pooled score (``score``) is s, at the family's row rule (max).
    assert scorer.rule == "max"
    np.testing.assert_array_equal(scorer.score(tensors, [0]), s)


def test_a_min_merge_is_refused() -> None:
    """D50b (operator, 2026-12-28; review 034-B): ``lse`` is the only merge; the worker refuses
    ``min`` by name."""
    case = BY_NAME[sorted(BY_NAME)[0]]
    with pytest.raises(ScoringError, match=r"unknown barrier merge 'min'; known: lse$"):
        scorer, tensors = _case_scorer(case, "min")
        scorer.barrier_scores(tensors, [0])


CONFIGS = [
    {"k": 1, "activation": "relu", "norm": "none", "merge": "lse"},
    {"k": 3, "activation": "gelu", "norm": "layernorm", "merge": "lse"},
    {"k": 5, "activation": "silu", "norm": "none", "merge": "lse", "delta": 0.05},
    {"k": 2, "activation": "gelu_tanh", "norm": "layernorm", "merge": "lse", "kappa": 3.0},
]


def _fixture(tmp_path: Path, **kw: Any) -> tuple[Any, dict[str, np.ndarray]]:
    fx = make_barrier_bundle(tmp_path / "b", rows=30, **kw)
    return fx, {n: t.values64() for n, t in fx.tensors.items()}


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: "-".join(str(v) for v in c.values()))
def test_the_worker_equals_the_evaluator_and_the_reference(
    tmp_path: Path, config: dict[str, Any]
) -> None:
    fx, head = _fixture(tmp_path, **config)
    function = fx.manifest["function"]
    rows = np.arange(fx.manifest["practice"]["rows"])
    s, s_k = Scorer(function, fx.activations, fx.offsets).barrier_scores(head, rows)
    es, esk = barrier_row_scores(function, fx.tensors, fx.activations, fx.offsets, rows)
    np.testing.assert_allclose(s, es, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(s_k, esk, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(barrier_mod.fired(s), es > 0)
    # The evaluator's score_rows for the kind is the same s (its HEADS row for barrier_probe).
    np.testing.assert_allclose(
        s, score_rows(function, fx.tensors, fx.activations, fx.offsets, rows), rtol=1e-6
    )
    # The fixture's parity scores come from its pure-Python reference, never the evaluator.
    parity = function["parity"]
    got = Scorer(function, fx.activations, fx.offsets).barrier_scores(head, parity["rows"])[0]
    np.testing.assert_allclose(got, parity["scores"], rtol=1e-5, atol=1e-6)


def test_every_barrier_score_is_read_through_read_rows(tmp_path: Path) -> None:
    """NC: a barrier path reading the map directly leaves ``touched`` empty."""
    fx, head = _fixture(tmp_path)
    scorer = RecordingScorer(fx.manifest["function"], fx.activations, fx.offsets)
    rows = np.array([1, 4, 7, 20])
    scorer.barrier_scores(head, rows)
    assert sorted(set(scorer.touched)) == rows.tolist()
    scorer.touched.clear()
    scorer.barrier_scores(head, rows)  # unchanged weights: the cache answers, nothing is read
    assert scorer.touched == []
    scorer.touched.clear()
    scorer.score(head, [2])
    assert set(scorer.touched) == {2}


def test_an_edit_to_any_head_tensor_misses_the_cache(tmp_path: Path) -> None:
    """The cache key covers every tensor of every sub-barrier and the shared standardisation:
    each edited head scores as a FRESH scorer scores it (never the cached parent's)."""
    fx, head = _fixture(tmp_path, k=3)
    function = fx.manifest["function"]
    rows = np.arange(fx.manifest["practice"]["rows"])
    scorer = Scorer(function, fx.activations, fx.offsets)
    _, base = scorer.barrier_scores(head, rows)
    assert set(head) == set(kinds.head_tensor_names(function, head))
    for name in sorted(head):
        # One entry moved (a uniform shift of a pre-LayerNorm bias would change nothing at all).
        value = head[name].copy()
        value.reshape(-1)[0] = value.reshape(-1)[0] * 1.25 + 0.25
        edited = {**head, name: value}
        got = scorer.barrier_scores(edited, rows)
        fresh = Scorer(function, fx.activations, fx.offsets).barrier_scores(edited, rows)
        np.testing.assert_array_equal(got[0], fresh[0], err_msg=name)
        np.testing.assert_array_equal(got[1], fresh[1], err_msg=name)
        assert not np.array_equal(got[1], base), name


def _spy_logits(monkeypatch: pytest.MonkeyPatch) -> list[tuple[float, int]]:
    """Every MLP layer chain the scorer runs, as ``(its output bias, tokens)``: each sub-barrier
    of the fixtures has its own output bias, so it names the sub-barrier."""
    calls: list[tuple[float, int]] = []
    real = MlpPrepared.logits

    def spy(self: MlpPrepared, standard: np.ndarray) -> np.ndarray:
        calls.append((float(self.layers[-1][1][0]), int(standard.shape[0])))
        return real(self, standard)

    monkeypatch.setattr(MlpPrepared, "logits", spy)
    return calls


def test_an_edit_to_one_sub_barrier_computes_only_that_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D48: the other K - 1 sub-barriers' ``b_k`` come from the cache, each token once.
    NC: a cached sub-barrier recomputed (its ``done`` ignored) runs all three."""
    fx, head = _fixture(tmp_path, k=3)
    function = fx.manifest["function"]
    rows = np.arange(fx.manifest["practice"]["rows"])
    last = kinds.mlp_depth({"kind": "mlp_probe/v1", "mlp_probe": function["barrier"]}) - 1
    biases = [float(head[f"barrier.{k}.layers.{last}.bias"][0]) for k in range(3)]
    assert len(set(biases)) == 3
    scorer = Scorer(function, fx.activations, fx.offsets, workers=1)
    parent = scorer.barrier_scores(head, rows)
    calls = _spy_logits(monkeypatch)
    weight = head["barrier.1.layers.0.weight"].copy()
    weight[0, 0] = weight[0, 0] * 1.5 + 0.5
    edited = {**head, "barrier.1.layers.0.weight": weight}
    got = scorer.barrier_scores(edited, rows)
    assert {bias for bias, _ in calls} == {biases[1]}
    assert sum(n for _, n in calls) == int(fx.offsets[-1])
    assert not np.array_equal(got[1][1], parent[1][1])
    np.testing.assert_array_equal(got[1][[0, 2]], parent[1][[0, 2]])


def test_a_cached_sub_barrier_is_the_bits_a_fresh_scorer_computes(tmp_path: Path) -> None:
    """D48: after any history of row subsets on the parent, the edited head answers exactly what
    a fresh scorer answers, down to each cached float64 ``b_k`` (at this size BLAS rounds a token
    differently beside other rows, so the passes must be rows). NC: a sub-barrier's cache key
    without its own tensors, or a cached value read for a row not done, fails here."""
    fx, head = _fixture(tmp_path, k=3, d_model=64, widths=(16,))
    function = fx.manifest["function"]
    rows = np.arange(fx.manifest["practice"]["rows"])
    scorer = Scorer(function, fx.activations, fx.offsets, workers=1)
    for chosen in ([3, 7, 8, 9, 20], [0], [1, 2], rows[::3], [29, 5]):
        scorer.barrier_scores(head, chosen)
    bias = head["barrier.2.layers.1.bias"] + 0.125
    edited = {**head, "barrier.2.layers.1.bias": bias}
    got = scorer.barrier_scores(edited, rows)
    fresh = Scorer(function, fx.activations, fx.offsets, workers=1)
    want = fresh.barrier_scores(edited, rows)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])
    cached = {key: e.values for key, e in scorer._subs.items()}
    assert len(fresh._subs) == 3
    for key, entry in fresh._subs.items():
        np.testing.assert_array_equal(cached[key], entry.values, err_msg=key)


def test_each_row_is_scored_in_its_own_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An MLP head's passes are rows (at most ``MLP_SUB_TOKENS`` from the row's first token),
    never a run across rows, so a row's bits never depend on the rows asked with it.
    NC: passes across the block (``row_aligned`` ignored) cut the three rows' 23 tokens as one
    run."""
    fx = make_mlp_bundle(tmp_path / "m", rows=12)
    head = {n: t.values64() for n, t in fx.tensors.items()}
    function = fx.manifest["function"]
    calls = _spy_logits(monkeypatch)
    monkeypatch.setattr(scoring, "MLP_SUB_TOKENS", 3)  # a row longer than a pass is cut
    monkeypatch.setattr(MlpPrepared, "sub_tokens", property(lambda self: scoring.MLP_SUB_TOKENS))
    Scorer(function, fx.activations, fx.offsets, workers=1).score(head, [4, 5, 6])
    lengths = [int(n) for n in np.diff(fx.offsets)[4:7]]
    want = [min(3, n - at) for n in lengths for at in range(0, n, 3)]
    across = [min(3, sum(lengths) - at) for at in range(0, sum(lengths), 3)]
    assert want != across  # the fixture tells the two apart
    assert [n for _, n in calls] == want


def test_the_sub_barrier_cache_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``CACHE_ENTRIES`` heads' worth of sub-barriers and ``CACHE_MAX_BYTES``, never this head's
    own (with the composed scores gone, no sub-barrier runs). NC: no eviction keeps every
    edit's."""
    fx, head = _fixture(tmp_path, k=2)
    function = fx.manifest["function"]
    rows = np.arange(fx.manifest["practice"]["rows"])
    scorer = Scorer(function, fx.activations, fx.offsets, workers=1)
    for i in range(3 * scoring.CACHE_ENTRIES):
        bias = head["barrier.0.layers.0.bias"].copy()
        bias[0] += 0.25 * (i + 1)
        last = {**head, "barrier.0.layers.0.bias": bias}
        scorer.barrier_scores(last, rows)
    assert len(scorer._subs) == 2 * scoring.CACHE_ENTRIES
    monkeypatch.setattr(scoring, "CACHE_MAX_BYTES", 1)
    bias = head["barrier.1.layers.0.bias"].copy()
    bias[0] += 1.0
    edited = {**last, "barrier.1.layers.0.bias": bias}
    scorer.barrier_scores(edited, rows)
    assert len(scorer._subs) == 2  # over the byte bound: only this head's own remain
    scorer._cache.clear()  # the composed scores gone: this head's sub-barriers answer
    calls = _spy_logits(monkeypatch)
    scorer.barrier_scores(edited, rows)
    assert calls == []


def test_the_barrier_refusals_name_what_is_wrong(tmp_path: Path) -> None:
    fx, head = _fixture(tmp_path, k=3)
    function = fx.manifest["function"]
    block = function["barrier"]
    rows = [0]

    def scores(f: dict[str, Any], t: dict[str, np.ndarray]) -> Any:
        return Scorer(f, fx.activations, fx.offsets).barrier_scores(t, rows)

    missing = {n: v for n, v in head.items() if n != "barrier.1.layers.0.weight"}
    with pytest.raises(ScoringError, match=r"barrier\.1\.layers\.0\.weight"):
        scores(function, missing)
    for bad, match in (
        ({"merge": "max"}, "unknown barrier merge 'max'"),
        ({"kappa": 0.0}, "kappa"),
        ({"kappa": float("inf")}, "kappa"),
        ({"delta": float("nan")}, "delta"),
        ({"barriers": []}, "at least one barrier"),
    ):
        with pytest.raises(ScoringError, match=match):
            scores({**function, "barrier": {**block, **bad}}, head)
    with pytest.raises(ScoringError, match="barrier"):
        linear = {"kind": "linear_probe/v1", "linear_probe": {"rule": "max"}}
        Scorer(linear, fx.activations, fx.offsets).barrier_scores(
            {"weight": np.ones(8), "bias": np.zeros(1)}, rows
        )


def test_the_scorer_families_are_the_kind_tables() -> None:
    """IC-1: PREPARE covers exactly the worker's scorer families; the barrier family is the one
    structural family (every bar the structural one), with its fixed row rule."""
    assert set(PREPARE) == set(kinds.SCORER_FAMILIES) == {"linear", "mlp", "barrier"}
    assert kinds.STRUCTURAL_FAMILIES == {"barrier"}
    assert kinds.ROW_RULES == {"barrier": "max"}
    barrier = {"kind": "barrier_probe/v1", "barrier": {"barriers": ["0", "1", "2", "3"]}}
    mlp = {"kind": "mlp_probe/v1", "mlp_probe": {"widths": [4]}}
    assert kinds.is_scored(barrier) and kinds.is_structural(barrier)
    assert not kinds.is_scored_probe(barrier)  # never judged by the classifier verdict
    assert kinds.is_scored(mlp) and not kinds.is_structural(mlp)
    assert kinds.barrier_count(barrier) == 4 and kinds.barrier_count(mlp) == 0
    assert not kinds.is_scored({"kind": "sae/v1"})


def test_a2_check_scores_a_barrier_head(tmp_path: Path) -> None:
    """A2's ``check`` scores a barrier head on its synthetic inputs (the scorer's ``s``), as it
    scores a classifier probe, instead of answering "not applicable"."""
    from wsp_worker.miwsp_engine import a2

    fx, head = _fixture(tmp_path)
    checked = a2.synthetic_check(fx.manifest, head)
    assert checked["scores"] is not None and len(checked["scores"]) == a2.CHECK_ROWS
    assert checked["scores_finite"] is True


def test_barrier_scores_digests_the_head_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """034-B debt (D48): ``barrier_scores`` keys the cache with ONE digest of the head (its
    ``s`` and ``s_k`` come from the same entry), plus one per sub-barrier only when rows are
    computed. NC: ``s`` taken from ``score`` and the entry looked up again digests twice."""
    fx, head = _fixture(tmp_path, k=3)
    function = fx.manifest["function"]
    rows = np.arange(fx.manifest["practice"]["rows"])
    full = kinds.head_tensor_names(function, head)
    calls: list[tuple[str, ...]] = []
    real = scoring.head_digest

    def spy(tensors: Any, names: Any = scoring.HEAD_TENSORS) -> str:
        calls.append(tuple(names))
        return real(tensors, names)

    monkeypatch.setattr(scoring, "head_digest", spy)
    scorer = Scorer(function, fx.activations, fx.offsets, workers=1)
    s, s_k = scorer.barrier_scores(head, rows)  # cold: the head, then each sub-barrier
    assert calls.count(full) == 1 and len(calls) == 1 + 3
    calls.clear()
    warm = scorer.barrier_scores(head, rows)  # warm: every row done, one digest
    assert calls == [full]
    np.testing.assert_array_equal(warm[0], s)
    np.testing.assert_array_equal(warm[1], s_k)
    calls.clear()
    empty = scorer.barrier_scores(head, [])
    assert calls == [] and empty[0].shape == (0,) and empty[1].shape == (3, 0)
