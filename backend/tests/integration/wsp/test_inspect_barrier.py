"""Feature 034-B (FR-034.9; FTDD 6.3): inspecting a barrier bundle answers summaries only, as an
MLP bundle does (``inspect.SUMMARY_ONLY``): no tensor's row or column norms are listed and at most
8 singular values are, so no weight row or column of any sub-barrier leaves; and the per-k
``barrier`` block of FTDD 6.3: each sub-barrier's ``mlp`` layers, named from the function block,
with the head's ``k``, ``kappa``, ``delta`` and ``merge``.

Controls: RW the ``barrier_probe`` row removed from ``SUMMARY_ONLY`` turns the summary tests red;
RW the route's ``function=`` pass-through removed turns the route test red (kappa, delta, merge
and names come back null); NC the prefix strip broken turns the block test red.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from schemas.answers_wsp_ops import WspOpsInspectWeightsAnswer
from tests.integration.wsp.barrier_env import serving
from tests.integration.wsp.test_inspect_mlp import _lists
from wsp.fixture_bundle import make_barrier_bundle
from wsp.weight_ops.inspect import inspect_tensors
from wsp.weight_ops.tensor import from_array

#: Wide enough that a leaked weight row (64 entries) or a norm list (16, 12 or 64) exceeds 8.
WIDE = {"d_model": 64, "widths": (16, 12), "k": 2}


def test_a_barrier_answer_lists_no_row_or_column(tmp_path: Path) -> None:
    fb = make_barrier_bundle(tmp_path, **WIDE)
    report = inspect_tensors(fb.tensors, bundle_kind="barrier_probe")
    assert "probe" not in report and "mlp" not in report
    assert report["barrier"]["k"] == 2
    weights = [t for t in report["tensors"] if t["name"].endswith("layers.0.weight")]
    assert [t["shape"] for t in weights] == [[16, 64], [16, 64]]
    for t in weights:
        assert isinstance(t["row_norms"], dict) and isinstance(t["column_norms"], dict)
        assert len(t["singular_values"]) == 8
    too_long = [(p, n) for p, n in _lists(report) if n > 8]
    assert not too_long, too_long


def test_the_route_answers_summaries_for_a_barrier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with serving(tmp_path, monkeypatch, **WIDE) as (env, client):
        r = client.post(
            "/api/v1/wsp/weight-ops/inspect",
            json={"bundle_sha256": env.manifest["bundle_sha256"]},
        )
    assert r.status_code == 200, r.text
    report = r.json()
    assert len(report["tensors"]) == len(env.bundle.tensors)
    assert not [(p, n) for p, n in _lists(report) if n > 8]
    block = env.manifest["function"]["barrier"]
    figures = report["barrier"]
    assert (figures["k"], figures["kappa"], figures["delta"], figures["merge"]) == (
        2,
        block["kappa"],
        block["delta"],
        block["merge"],
    )
    assert [b["name"] for b in figures["barriers"]] == block["barriers"]
    WspOpsInspectWeightsAnswer.model_validate(report)


def test_the_barrier_block_is_each_sub_barriers_mlp_block(tmp_path: Path) -> None:
    """Per k, the layers are the ``mlp`` block of that sub-barrier's own tensors (prefix taken
    off): its shapes, and a unit zeroed in sub-barrier 1 only counts in sub-barrier 1."""
    fb = make_barrier_bundle(tmp_path, **WIDE)
    tensors = dict(fb.tensors)
    w = tensors["barrier.1.layers.0.weight"].values64().copy()
    w[3, :] = 0.0
    tensors["barrier.1.layers.0.weight"] = from_array(w.astype("float32"))
    report = inspect_tensors(tensors, bundle_kind="barrier_probe", function=fb.manifest["function"])
    figures = report["barrier"]
    assert [b["index"] for b in figures["barriers"]] == [0, 1]
    for sub in figures["barriers"]:
        assert [layer["shape"] for layer in sub["layers"]] == [[16, 64], [12, 16], [1, 12]]
    zeroed = [sub["layers"][0]["zero_incoming"] for sub in figures["barriers"]]
    assert zeroed == [0, 1]
    assert figures["merge"] == fb.manifest["function"]["barrier"]["merge"]
    assert len(figures["barriers"][0]["layers"][0]["singular_values"]) == 8
    WspOpsInspectWeightsAnswer.model_validate(report)
