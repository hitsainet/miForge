"""Production defect 2026-12-22 (run ``wsp_348d81458817``): a Llama-3.1-8B J-Lens repair was
OOM-killed at 6 GiB, because every lens consumer widened the whole unembedding (128,256 x 4,096)
to float64 and held ``tokens x vocab`` log-probabilities. ``kl_to_model`` (worker and backend
copies) reads the unembedding a vocabulary slice at a time from its stored dtype.

These tests hold three things:

- **equivalence**: the chunked KL, top-1 and top-k equal the full-vocabulary float64 reference
  (``readout_logprobs`` + ``kl_rows``) to 1e-10, for every stored dtype, chunk sizes 1, odd,
  vocab - 1, vocab and past it, and token blocks that do not divide the tokens;
- **every consumer** (the worker's ``LensScorer``, ``SupportSet``, ``lens_fidelity``, and the
  backend's ``score_lens_rows``) gives the reference's answer, and the fixture bundle's recorded
  parity scores still reproduce;
- **the memory bound**: with tracemalloc, no consumer allocates anything near the widened
  unembedding (each mutation that restores a whole widening turns this red).
"""

from __future__ import annotations

import tracemalloc
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wsp.fixture_bundle import LENS_EPS, make_lens_bundle
from wsp.weight_ops import lens as backend_lens
from wsp.weight_ops.tensor import Tensor, from_array, from_values
from wsp_worker import bundle as bundle_mod
from wsp_worker import lens as worker_lens
from wsp_worker import observation_tools as ot
from wsp_worker import program
from wsp_worker.lens_scoring import LensScorer, bundle_scorer
from wsp_worker.miwsp_engine import session
from wsp_worker.miwsp_engine.store import TensorStore

MODULES = {"worker": worker_lens, "backend": backend_lens}
NO_LIMITS = {"max_changed_entries": None, "allowed_tensors": None, "frozen_tensors": []}
TOL = 1e-10


def _stored(values: np.ndarray, dtype: str) -> tuple[Any, np.ndarray]:
    """``(the unembedding as passed, its exact float64 values)`` for a stored dtype."""
    if dtype == "ndarray64":
        return values, values
    t = from_values(dtype, values)
    return t, t.values64()


def _reference(
    final: np.ndarray,
    readouts: list[tuple[np.ndarray, np.ndarray | None]],
    u64: np.ndarray,
    scale: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model = backend_lens.readout_logprobs(final, None, u64, scale, LENS_EPS)
    kls, tops, hits = [], [], []
    top_model = np.argmax(model, axis=-1)
    for h, j in readouts:
        read = backend_lens.readout_logprobs(h, j, u64, scale, LENS_EPS)
        kls.append(backend_lens.kl_rows(model, read))
        tops.append(np.argmax(read, axis=-1))
        hits.append(np.any(np.argsort(-read, axis=-1)[:, :k] == top_model[:, None], axis=-1))
    return np.array(kls), top_model, np.array(tops), np.array(hits)


@pytest.fixture
def small_blocks(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Token blocks of 3 tokens (13 tokens: 3+3+3+3+1), in both copies."""
    for mod in MODULES.values():
        # streams=4, max(d, chunk) <= 40 here: 3 tokens x 4 x 40 x 8 bytes.
        monkeypatch.setattr(mod, "TOKEN_BLOCK_BYTES", 3 * 4 * 40 * 8)
    yield


@pytest.mark.parametrize("module", sorted(MODULES))
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32", "ndarray64"])
@pytest.mark.parametrize("chunk", [1, 5, 36, 37, 40, None])
@pytest.mark.parametrize("spread", [1.0, 40.0])
def test_kl_to_model_equals_the_full_vocabulary_reference(
    module: str, dtype: str, chunk: int | None, spread: float, small_blocks: None
) -> None:
    mod = MODULES[module]
    rng = np.random.default_rng(11)
    vocab, d, tokens, k = 37, 8, 13, 3
    u, u64 = _stored(rng.normal(size=(vocab, d)) * spread, dtype)
    scale = rng.uniform(0.5, 1.5, size=d)
    final = rng.normal(size=(tokens, d)).astype(np.float32)
    readouts: list[tuple[np.ndarray, np.ndarray | None]] = [
        (
            rng.normal(size=(tokens, d)).astype(np.float32),
            np.eye(d) + 0.3 * rng.normal(size=(d, d)),
        ),
        (rng.normal(size=(tokens, d)).astype(np.float32), rng.normal(size=(d, d))),
        (rng.normal(size=(tokens, d)).astype(np.float32), None),
    ]
    got = mod.kl_to_model(final, readouts, u, scale, LENS_EPS, k=k, chunk_rows=chunk)
    kl, top_model, tops, hits = _reference(final, readouts, u64, scale, k)
    assert got.kl.shape == (3, tokens)
    assert np.max(np.abs(got.kl - kl)) <= TOL * max(1.0, float(np.max(np.abs(kl))))
    np.testing.assert_array_equal(got.model_top1, top_model)
    np.testing.assert_array_equal(got.read_top1, tops)
    assert got.topk_hit is not None
    np.testing.assert_array_equal(got.topk_hit, hits)


@pytest.mark.parametrize("module", sorted(MODULES))
def test_k_past_the_vocabulary_always_hits(module: str) -> None:
    rng = np.random.default_rng(2)
    u = rng.normal(size=(4, 3))
    h = rng.normal(size=(5, 3))
    got = MODULES[module].kl_to_model(h, [(h, None)], u, np.ones(3), LENS_EPS, k=9, chunk_rows=3)
    assert got.topk_hit is not None and bool(got.topk_hit.all())
    assert np.max(np.abs(got.kl)) <= TOL  # the logit lens of the final residual is the model


def test_the_chunk_is_bounded_in_rows_and_in_bytes() -> None:
    for mod in MODULES.values():
        assert mod.vocab_chunk(4096) == mod.VOCAB_CHUNK_BYTES // (8 * 4096)
        assert mod.vocab_chunk(16) == mod.VOCAB_CHUNK_ROWS
        assert mod.vocab_chunk(16384) * 16384 * 8 <= mod.VOCAB_CHUNK_BYTES
        assert mod.vocab_chunk(10**9) == 1
        assert mod.token_block(5, 4096, 2048) * 5 * 4096 * 8 <= mod.TOKEN_BLOCK_BYTES


def test_the_two_copies_agree() -> None:
    rng = np.random.default_rng(5)
    u = from_values("bfloat16", rng.normal(size=(29, 6)))
    h, j = rng.normal(size=(7, 6)), rng.normal(size=(6, 6))
    a = worker_lens.kl_to_model(h, [(h, j)], u, np.ones(6), LENS_EPS, k=2, chunk_rows=4)
    b = backend_lens.kl_to_model(h, [(h, j)], u, np.ones(6), LENS_EPS, k=2, chunk_rows=4)
    for field in ("kl", "model_top1", "read_top1", "topk_hit"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    for name in ("VOCAB_CHUNK_ROWS", "VOCAB_CHUNK_BYTES", "TOKEN_BLOCK_BYTES"):
        assert getattr(worker_lens, name) == getattr(backend_lens, name)


# ----------------------------------------------------------------------------- consumers


def _load(tmp: Path, **kw: Any) -> bundle_mod.Bundle:
    fx = make_lens_bundle(tmp, kind="jlens_layers", **kw)
    files = [{k: e[k] for k in ("name", "role", "sha256")} for e in fx.manifest["files"]]
    return bundle_mod.load(fx.root, fx.manifest, files)


def _row_reference(b: bundle_mod.Bundle, row: int) -> float:
    """The pre-2026-12-22 per-row formula, over the whole widened unembedding."""
    t = {n: w.values().astype(np.float64) for n, w in b.tensors.items()}
    offsets = b.practice.arrays["practice_offsets"]
    lo, hi = int(offsets[row]), int(offsets[row + 1])
    h = np.asarray(b.practice.activations[lo:hi], dtype=np.float64)
    final = np.asarray(b.practice.final[lo:hi], dtype=np.float64)  # type: ignore[index]
    model = worker_lens.readout_logprobs(final, None, t["unembedding"], t["final_norm"], LENS_EPS)
    layers = b.manifest["identity"]["layers"]
    kls = [
        worker_lens.kl_rows(
            model,
            worker_lens.readout_logprobs(
                h[:, i, :], t[f"lens_layer.{n}"], t["unembedding"], t["final_norm"], LENS_EPS
            ),
        ).mean()
        for i, n in enumerate(layers)
    ]
    return -float(np.mean(kls))


def test_the_lens_scorer_equals_the_per_row_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _load(tmp_path, vocab=53, d_model=7, rows=12)
    scorer = bundle_scorer(b)
    assert isinstance(scorer, LensScorer)
    # Batches of a few tokens and 4-row vocabulary slices: rows span several batches.
    monkeypatch.setattr(worker_lens, "TOKEN_BLOCK_BYTES", 3 * 3 * 7 * 8 * 4)
    monkeypatch.setattr(worker_lens, "VOCAB_CHUNK_ROWS", 4)
    rows = [5, 0, 11, 5, 3, 7, 1, 2, 4, 6, 8, 9, 10]
    fixed = bundle_mod.widened(b)
    assert "unembedding" not in fixed
    got = scorer._layers_rows(fixed, sorted(set(rows)))
    for r in set(rows):
        assert abs(got[r] - _row_reference(b, r)) <= TOL
    scores = scorer.score(fixed, rows)
    np.testing.assert_array_equal(scores, np.asarray([got[r] for r in rows], dtype=np.float32))
    # An explicitly passed unembedding still takes precedence over the bundle's own.
    other = dict(fixed, unembedding=np.zeros((53, 7)))
    assert not np.array_equal(scorer.score(other, [0]), scores[1:2])


def test_the_support_set_scores_without_the_widened_unembedding(tmp_path: Path) -> None:
    b = _load(tmp_path, vocab=31, d_model=5, rows=8)
    support = program.SupportSet("practice", b)
    assert "unembedding" not in support._fixed
    got = support.score({}, [0, 3])
    want = np.asarray([_row_reference(b, 0), _row_reference(b, 3)], dtype=np.float32)
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_lens_fidelity_equals_the_full_vocabulary_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _load(tmp_path, vocab=41, d_model=6, rows=16)
    monkeypatch.setattr(worker_lens, "VOCAB_CHUNK_ROWS", 6)
    store = TensorStore(b, NO_LIMITS, zero_start=False)
    store.values["lens_layer.2"] = store.values["lens_layer.2"] * 0.5  # current != parent
    ctx = session.observation_context(b, store)
    assert isinstance(ctx, ot.LensContext)
    assert "unembedding" not in ctx.parent
    answer = ot.lens_fidelity(ctx, k=3, split="all")
    rows = ctx.lens.split("all")
    acts, final, _ = ctx.lens.read(rows)
    assert final is not None
    u64 = b.tensors["unembedding"].values().astype(np.float64)
    scale = ctx.parent["final_norm"]
    model = worker_lens.readout_logprobs(final, None, u64, scale, LENS_EPS)
    top = np.argmax(model, axis=-1)
    for entry in answer["layers"]:
        i = list(ctx.lens.layers).index(entry["layer"])
        for side, tensors in (("current", ctx.current()), ("parent", ctx.parent)):
            j = tensors[f"lens_layer.{entry['layer']}"]
            read = worker_lens.readout_logprobs(acts[:, i, :], j, u64, scale, LENS_EPS)
            kl = worker_lens.kl_rows(model, read)
            got = entry[side]
            assert abs(got["kl_mean"] - float(np.mean(kl))) <= TOL
            for q in (50, 90, 99):
                assert abs(got[f"kl_q{q}"] - float(np.quantile(kl, q / 100))) <= TOL
            assert got["top1_agreement"] == float(np.mean(np.argmax(read, axis=-1) == top))
            topk = np.argsort(-read, axis=-1)[:, :3]
            assert got["top3_agreement"] == float(np.mean(np.any(topk == top[:, None], axis=-1)))
    assert answer["layers"][0]["current"] != answer["layers"][0]["parent"]


@pytest.mark.parametrize("chunk", [1, 4, None])
def test_the_fixture_bundle_still_reproduces_its_parity_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chunk: int | None
) -> None:
    if chunk is not None:
        monkeypatch.setattr(backend_lens, "VOCAB_CHUNK_ROWS", chunk)
    fx = make_lens_bundle(tmp_path, kind="jlens_layers")
    function = fx.manifest["function"]
    parity = function["parity"]
    offsets = fx.offsets
    final = np.frombuffer(
        fx.paths_by_role["practice_final_residual"].read_bytes(), dtype="<f4"
    ).reshape(int(offsets[-1]), -1)
    got = backend_lens.score_lens_rows(
        function,
        fx.tensors,
        fx.manifest["identity"]["layers"],
        np.asarray(fx.activations),
        final,
        np.asarray(offsets),
        parity["rows"],
    )
    np.testing.assert_allclose(got, parity["scores"], rtol=1e-6, atol=0)


# ----------------------------------------------------------------------------- memory bound

#: The planted unembedding: 400,000 x 16 bf16 is 12.8 MB stored and 51.2 MB widened to float64.
BIG_VOCAB, BIG_D = 400_000, 16


def _peak(fn: Callable[[], Any]) -> int:
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.fixture
def big(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> bundle_mod.Bundle:
    # 256-row slices: the per-slice working arrays stay far under the bound, so the bound
    # measures whether anything vocabulary-sized is allocated.
    monkeypatch.setattr(worker_lens, "VOCAB_CHUNK_ROWS", 256)
    monkeypatch.setattr(backend_lens, "VOCAB_CHUNK_ROWS", 256)
    b = _load(tmp_path, vocab=11, d_model=BIG_D, rows=4)
    rng = np.random.default_rng(0)
    bits = from_values("bfloat16", rng.normal(size=(BIG_VOCAB, BIG_D)).astype(np.float32)).bits
    b.tensors["unembedding"] = bundle_mod.WorkerTensor("bfloat16", np.array(bits))
    return b


WIDE_BYTES = BIG_VOCAB * BIG_D * 8
#: Every consumer must stay under a quarter of one whole widening.
BOUND = WIDE_BYTES // 4


def test_the_lens_scorer_never_widens_the_unembedding(big: bundle_mod.Bundle) -> None:
    peak = _peak(lambda: bundle_scorer(big).score(bundle_mod.widened(big), [0, 1, 2, 3]))
    assert peak < BOUND, f"peak {peak} bytes; a whole widening is {WIDE_BYTES}"


def test_the_support_set_never_widens_the_unembedding(big: bundle_mod.Bundle) -> None:
    peak = _peak(lambda: program.SupportSet("practice", big).score({}, [0, 1]))
    assert peak < BOUND, f"peak {peak} bytes; a whole widening is {WIDE_BYTES}"


def test_the_session_context_and_lens_fidelity_never_widen_it(big: bundle_mod.Bundle) -> None:
    store = TensorStore(big, NO_LIMITS, zero_start=False)

    def run() -> None:
        ctx = session.observation_context(big, store)
        ot.lens_fidelity(ctx, k=5, split="all")

    peak = _peak(run)
    assert peak < BOUND, f"peak {peak} bytes; a whole widening is {WIDE_BYTES}"


def test_the_backend_parity_score_never_widens_it(big: bundle_mod.Bundle) -> None:
    w = big.tensors["unembedding"]
    tensors: dict[str, Tensor] = {
        n: from_array(t.values()) for n, t in big.tensors.items() if n != "unembedding"
    }
    tensors["unembedding"] = Tensor("bfloat16", np.array(w.bits))
    offsets = np.asarray(big.practice.arrays["practice_offsets"])
    acts = np.asarray(big.practice.activations)
    final = np.asarray(big.practice.final)
    function = big.manifest["function"]
    layers = big.manifest["identity"]["layers"]
    peak = _peak(
        lambda: backend_lens.score_lens_rows(
            function, tensors, layers, acts, final, offsets, [0, 1, 2]
        )
    )
    assert peak < BOUND, f"peak {peak} bytes; a whole widening is {WIDE_BYTES}"


def test_loading_reads_each_tensor_once(tmp_path: Path) -> None:
    """``read_heads`` holds no whole-file bytes beside the tensors (2026-12-22)."""
    rng = np.random.default_rng(1)
    from wsp.weight_ops.st_io import write_safetensors

    path = tmp_path / "heads.safetensors"
    u = from_values("bfloat16", rng.normal(size=(BIG_VOCAB, BIG_D)).astype(np.float32))
    write_safetensors(path, {"unembedding": u, "final_norm": from_array(np.ones(BIG_D, "f4"))})
    stored = BIG_VOCAB * BIG_D * 2
    out: dict[str, bundle_mod.WorkerTensor] = {}
    peak = _peak(lambda: out.update(bundle_mod.read_heads(path)))
    np.testing.assert_array_equal(out["unembedding"].bits, u.bits)
    assert peak < stored * 1.5, f"peak {peak} bytes to load {stored} stored bytes"


def test_program_tools_never_widen_it(big: bundle_mod.Bundle) -> None:
    """Review finding 1: ``ProgramTools._parent`` (a program run's parent tensors)."""
    from wsp_worker.program_tools import ProgramTools

    request = {
        "kind": "repair",
        "parent": {"kind": "bundle", "ref": big.manifest["bundle_sha256"]},
        "change_limits": NO_LIMITS,
        "provider": {"id": "miwsp_engine", "version": "t"},
    }
    created = {"provider": "p", "provider_version": "v"}
    peak = _peak(lambda: ProgramTools(big, request, "wsp_t", created_by=created))
    assert peak < BOUND, f"peak {peak} bytes; a whole widening is {WIDE_BYTES}"


def test_the_session_current_and_parent_never_widen_it(big: bundle_mod.Bundle) -> None:
    """Review finding 1: ``Session._current`` and ``Session._parent_values``."""
    from types import SimpleNamespace

    store = TensorStore(big, NO_LIMITS, zero_start=False)
    fake: Any = SimpleNamespace(bundle=big, store=store)
    fake._parent_values = lambda: session.Session._parent_values(fake)
    for fn in (session.Session._current, session.Session._parent_values):
        peak = _peak(lambda fn=fn: fn(fake))  # type: ignore[misc]
        assert peak < BOUND, f"{fn.__name__}: peak {peak} bytes; whole widening {WIDE_BYTES}"
        assert "unembedding" not in fn(fake)


@pytest.mark.parametrize("module", sorted(MODULES))
def test_a_tie_across_chunks_takes_the_first_index(module: str) -> None:
    """Review finding 3: ``np.argmax``'s first-index rule, across vocabulary slices."""
    u = np.zeros((6, 2))
    u[1] = u[4] = [1.0, 0.0]  # rows 1 and 4 tie, in different 3-row slices
    h = np.array([[1.0, 0.0]])
    got = MODULES[module].kl_to_model(h, [(h, None)], u, np.ones(2), LENS_EPS, chunk_rows=3)
    assert int(got.model_top1[0]) == 1 and int(got.read_top1[0, 0]) == 1


def test_a_truncated_heads_file_is_refused(tmp_path: Path) -> None:
    """Review finding 4: the offsets bound in ``read_heads``."""
    from wsp.weight_ops.st_io import write_safetensors

    path = tmp_path / "heads.safetensors"
    u = from_values("bfloat16", np.ones((64, 4), np.float32))
    write_safetensors(path, {"unembedding": u})
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(bundle_mod.BundleError, match="data offsets"):
        bundle_mod.read_heads(path)
