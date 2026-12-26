"""FR-016.3: inspect is deterministic, its singular values are numpy's, and it is canonical JSON."""

from __future__ import annotations

import json

import numpy as np

from tests.support.wsp_fixtures import make_bundle
from wsp.weight_ops.hashing import jcs_sha256
from wsp.weight_ops.inspect import inspect_response, inspect_tensors
from wsp.weight_ops.tensor import from_array


def test_two_calls_return_byte_identical_bodies(tmp_path) -> None:
    fx = make_bundle(tmp_path, rule="attention", seed=1)
    first = inspect_response(fx.tensors, cosine_with=["attention_query"])
    second = inspect_response(
        dict(reversed(list(fx.tensors.items()))), cosine_with=["attention_query"]
    )
    assert first == second
    body, digest = first
    assert digest == jcs_sha256(json.loads(body))


def test_singular_values_match_numpy_within_1e_6_relative() -> None:
    rng = np.random.default_rng(0)
    m = rng.normal(size=(40, 64)).astype(np.float32)
    report = inspect_tensors({"W_dec": from_array(m)}, bundle_kind="sae")
    got = np.array(report["tensors"][0]["singular_values"])
    want = np.linalg.svd(m.astype(np.float64), compute_uv=False)[:32]
    assert got.shape == (32,)
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_probe_block_effective_norm_and_cosine(tmp_path) -> None:
    fx = make_bundle(tmp_path, rule="mean", seed=2)
    report = inspect_tensors(fx.tensors, cosine_with=["weight"])
    w = fx.tensors["weight"].values64()
    std = fx.tensors["std"].values64()
    effective = np.where(np.abs(std) <= 1e-6, 0.0, w / np.where(np.abs(std) <= 1e-6, 1.0, std))
    assert np.isclose(report["probe"]["effective_norm"], np.linalg.norm(effective), rtol=1e-12)
    cos = effective @ w / (np.linalg.norm(effective) * np.linalg.norm(w))
    assert np.isclose(report["probe"]["cosine_with"]["weight"], cos, rtol=1e-12)


def test_non_finite_values_are_null_not_nan() -> None:
    report = inspect_tensors({"weight": from_array(np.array([1.0, np.nan], dtype=np.float32))})
    body = json.dumps(report)
    assert "NaN" not in body


# Debt 2026-12-23: a big tensor is never widened whole to float64 (POST /weight-ops/inspect).


def _streamed(monkeypatch) -> None:
    from wsp.weight_ops import inspect as ops

    monkeypatch.setattr(ops, "WHOLE_MAX_ENTRIES", 1000)
    monkeypatch.setattr(ops, "BLOCK_ENTRIES", 4096)


def _exact(t, monkeypatch) -> dict:
    from wsp.weight_ops import inspect as ops

    monkeypatch.setattr(ops, "WHOLE_MAX_ENTRIES", 1 << 40)
    return ops.tensor_stats("t", t)


def _close(got, want) -> None:
    if isinstance(want, dict):
        assert set(got) == set(want)
        for k in want:
            _close(got[k], want[k])
    elif isinstance(want, list):
        assert len(got) == len(want)
        for a, b in zip(got, want, strict=True):
            _close(a, b)
    elif isinstance(want, float):
        assert abs(got - want) <= 1e-6 * max(1.0, abs(want)), (got, want)
    else:
        assert got == want


def test_a_big_tensor_streams_and_agrees_with_the_exact_path(monkeypatch) -> None:
    from wsp.weight_ops import inspect as ops
    from wsp.weight_ops.tensor import from_values

    rng = np.random.default_rng(5)
    for shape, dtype in (((300, 40), "bfloat16"), ((20, 500), "float32"), ((1500,), "float16")):
        t = from_values(dtype, rng.normal(size=shape))
        want = _exact(t, monkeypatch)
        _streamed(monkeypatch)
        got = ops.tensor_stats("t", t)
        _close(got, want)


def test_a_big_tensor_is_never_widened_whole(monkeypatch) -> None:
    import tracemalloc

    from wsp.weight_ops import inspect as ops

    _streamed(monkeypatch)
    m = np.random.default_rng(6).normal(size=(3000, 200)).astype(np.float32)
    t = from_array(m)
    tracemalloc.start()
    try:
        ops.tensor_stats("t", t)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 0.75 * m.size * 8, (peak, m.size * 8)


def test_read_safetensors_round_trips_and_names_a_bad_file(tmp_path) -> None:
    import pytest

    from wsp.weight_ops.st_io import SafetensorsError, read_safetensors, write_safetensors

    t = from_array(np.arange(12, dtype=np.float32).reshape(3, 4))
    path = tmp_path / "a.safetensors"
    write_safetensors(path, {"a": t})
    assert read_safetensors(path)["a"].same_bits(t)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(SafetensorsError, match="trailing"):
        read_safetensors(path)
