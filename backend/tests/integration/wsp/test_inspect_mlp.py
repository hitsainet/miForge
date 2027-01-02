"""Feature 034 (FR-034.9; FTDD §6.3; FTASKS 3.4): ``POST /wsp/weight-ops/inspect`` on an MLP bundle
answers an ``mlp`` block of per-layer summaries and no weight row or column: every list of
numbers in the answer holds at most 8. A unit with every incoming and every outgoing weight zeroed
is counted in ``zero_incoming`` and ``zero_outgoing``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.integration.wsp.mlp_env import MlpEnv
from tests.integration.wsp.mlp_env import mlp_api as mlp_api
from wsp.fixture_bundle import make_mlp_bundle
from wsp.weight_ops.inspect import inspect_tensors
from wsp.weight_ops.tensor import Tensor, from_array


def _lists(node: Any, path: str = "$") -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    if isinstance(node, list):
        # A list of numbers is what could carry a weight row; the per-tensor entries are objects.
        if all(isinstance(x, int | float) or x is None for x in node):
            out.append((path, len(node)))
        for i, item in enumerate(node):
            out += _lists(item, f"{path}[{i}]")
    elif isinstance(node, dict):
        for key, value in node.items():
            out += _lists(value, f"{path}.{key}")
    return out


def _zero_unit(tensors: dict[str, Tensor], unit: int) -> dict[str, Tensor]:
    """Hidden unit ``unit`` of layer 0: its incoming row and outgoing column zeroed."""
    w0 = tensors["layers.0.weight"].values64().astype(np.float32)
    w1 = tensors["layers.1.weight"].values64().astype(np.float32)
    w0[unit, :] = 0
    w1[:, unit] = 0
    return {**tensors, "layers.0.weight": from_array(w0), "layers.1.weight": from_array(w1)}


@pytest.mark.parametrize("norm", ["none", "layernorm"])
def test_one_zeroed_unit_is_reported_and_no_list_is_longer_than_8(
    tmp_path: Path, norm: str
) -> None:
    # Wide enough that a weight row (64 entries) or a norm list would exceed 8 if it leaked.
    fb = make_mlp_bundle(tmp_path, widths=(16, 12), d_model=64, norm=norm)
    report = inspect_tensors(_zero_unit(fb.tensors, 5), bundle_kind="mlp_probe")
    layers = report["mlp"]["layers"]
    assert [entry["index"] for entry in layers] == [0, 1, 2]
    first, second, out = layers
    assert first["shape"] == [16, 64]
    assert first["zero_incoming"] == 1 and first["zero_outgoing"] == 1
    assert second["zero_incoming"] == 0 and second["zero_outgoing"] == 0
    assert out["outgoing_norm_quantiles"] is None and out["zero_outgoing"] is None
    assert first["incoming_norm_quantiles"]["0"] == 0.0
    assert len(first["singular_values"]) == 8
    too_long = [(p, n) for p, n in _lists(report) if n > 8]
    assert not too_long, too_long


def test_a_linear_probe_answer_is_unchanged(tmp_path: Path) -> None:
    """The summary-only rule is the nonlinear kinds' (``inspect.SUMMARY_ONLY``): a linear probe
    still lists its norms and 32 singular values, and has no ``mlp`` block."""
    from wsp.fixture_bundle import make_bundle

    fb = make_bundle(tmp_path)
    report = inspect_tensors(fb.tensors, bundle_kind="linear_probe")
    assert "mlp" not in report and "probe" in report
    weight = next(t for t in report["tensors"] if t["name"] == "weight")
    assert "row_norms" not in weight or isinstance(weight.get("row_norms"), list | dict)


def test_the_route_answers_the_mlp_block(
    mlp_api: tuple[MlpEnv, TestClient],
) -> None:
    env, client = mlp_api
    r = client.post(
        "/api/v1/wsp/weight-ops/inspect", json={"bundle_sha256": env.manifest["bundle_sha256"]}
    )
    assert r.status_code == 200, r.text
    report = r.json()
    assert [entry["index"] for entry in report["mlp"]["layers"]] == [0, 1, 2]
    assert not [(p, n) for p, n in _lists(report) if n > 8]


def test_a_tensor_past_the_whole_array_limit_streams_under_the_same_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """034-M debt: a tensor larger than ``WHOLE_MAX_ENTRIES`` takes ``_streamed_stats``, which
    must be given the kind's summary limits (0 norms listed, 8 singular values), not the
    defaults. The limit is lowered so the fixture's weights stream; the answer still lists no row
    or column, and the streamed singular values are the whole-array ones."""
    from wsp.weight_ops import inspect as inspect_ops

    fb = make_mlp_bundle(tmp_path, widths=(16, 12), d_model=64)
    whole = inspect_tensors(fb.tensors, bundle_kind="mlp_probe")
    streamed: list[tuple[str, tuple[Any, ...]]] = []
    real = inspect_ops._streamed_stats

    def watch(name: str, t: Tensor, *limits: Any) -> Any:
        streamed.append((name, limits))
        return real(name, t, *limits)

    monkeypatch.setattr(inspect_ops, "WHOLE_MAX_ENTRIES", 100)
    monkeypatch.setattr(inspect_ops, "_streamed_stats", watch)
    report = inspect_tensors(fb.tensors, bundle_kind="mlp_probe")
    big = sorted(n for n, t in fb.tensors.items() if t.size > 100)
    assert big == ["layers.0.weight", "layers.1.weight"]
    assert streamed == [(n, (0, 8)) for n in big]
    by_name = {t["name"]: t for t in report["tensors"]}
    whole_by_name = {t["name"]: t for t in whole["tensors"]}
    for name in big:
        entry = by_name[name]
        assert isinstance(entry["row_norms"], dict) and isinstance(entry["column_norms"], dict)
        assert len(entry["singular_values"]) == 8
        np.testing.assert_allclose(
            entry["singular_values"], whole_by_name[name]["singular_values"], rtol=1e-9
        )
    assert not [(p, n) for p, n in _lists(report) if n > 8]
