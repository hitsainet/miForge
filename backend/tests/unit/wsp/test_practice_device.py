"""The practice measure on a device, batched over heads (2026-12-27).

``DevicePractice`` restates the numpy evaluator (``score_rows``) as one matmul for many heads plus
segment reductions. These tests hold it to the numpy evaluator on every rule, with a mean, a std
holding degenerate channels and an attention query, on float16 and float32 rows; they run it on
torch's CPU device (the same code a card runs) and, where CUDA exists, on the card. The batched
ladder in ``selection_matched_controls`` must answer what the sequential one answers, and the
control loop must report each control it builds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from wsp.practice_device import COLUMN_WORDS, CPU, DevicePractice, MeasureDevice, folded
from wsp.weight_ops.control import Measured, selection_matched_controls, streamed_controls
from wsp.weight_ops.evaluator import LinearHead, score_rows
from wsp.weight_ops.tensor import Tensor, from_values

D = 24
RULES = ("mean", "max", "last", "softmax", "attention", "rolling_mean_max")
CPU_TORCH = MeasureDevice("cpu-torch")  # kind != "cuda": no card memory check


def _rows(dtype: Any = np.float32, n_rows: int = 40, seed: int = 0) -> tuple[Any, Any]:
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, 30, size=n_rows)
    lengths[:3] = (1, 4, 5)  # shorter than, equal to and one past the window below
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    acts = (rng.standard_normal((int(offsets[-1]), D)) * 3 + 1).astype(dtype)
    return acts, offsets


def _head(seed: int, degenerate: bool = True) -> dict[str, Tensor]:
    rng = np.random.default_rng(100 + seed)
    std = np.abs(rng.standard_normal(D)) + 0.5
    if degenerate:
        std[[2, 7]] = 0.0  # zeroed channels, never divided by a floor
    return {
        "weight": from_values("float32", rng.standard_normal(D)),
        "bias": from_values("float32", rng.standard_normal(1)),
        "mean": from_values("float32", rng.standard_normal(D)),
        "std": from_values("float32", std),
        "attention_query": from_values("float32", rng.standard_normal(D) * 0.3),
    }


def _function(rule: str) -> dict[str, Any]:
    params = {"tau": 0.7} if rule == "softmax" else {"window": 4} if "rolling" in rule else {}
    return {"kind": "linear_probe/v1", "linear_probe": {"rule": rule, "params": params}}


def _numpy(
    function: dict[str, Any], heads: list[dict[str, Tensor]], acts: Any, offsets: Any
) -> Any:
    rows = np.arange(offsets.size - 1)
    return np.stack(
        [score_rows(function, h, acts, offsets, rows).astype(np.float64) for h in heads]
    )


def _on(device: str, function: dict[str, Any], acts: Any, offsets: Any) -> DevicePractice:
    return DevicePractice(function, acts, offsets, CPU_TORCH, torch_device=torch.device(device))


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("rule", RULES)
def test_the_batched_device_scores_equal_the_numpy_evaluator(rule: str, dtype: Any) -> None:
    acts, offsets = _rows(dtype)
    heads = [_head(i) for i in range(5)]
    function = _function(rule)
    got = _on("cpu", function, acts, offsets).scores(heads)
    want = _numpy(function, heads, acts, offsets)
    assert got.shape == want.shape == (5, offsets.size - 1)
    # Both round each row to float32; the float64 sums differ only in order.
    np.testing.assert_allclose(got, want, rtol=2e-7, atol=1e-6)


def test_one_head_at_a_time_equals_all_at_once() -> None:
    acts, offsets = _rows()
    heads = [_head(i) for i in range(9)]
    on = _on("cpu", _function("rolling_mean_max"), acts, offsets)
    together = on.scores(heads)
    alone = np.stack([on.scores([h])[0] for h in heads])
    np.testing.assert_allclose(together, alone, rtol=1e-7, atol=1e-7)


def test_the_fold_keeps_a_degenerate_channel_at_zero() -> None:
    head = LinearHead.from_tensors(_head(0))
    w, shift = folded(head, head.weight)
    assert w[2] == 0.0 and w[7] == 0.0
    z = np.random.default_rng(3).standard_normal((6, D))
    np.testing.assert_allclose(z @ w - shift, head.standardise(z) @ head.weight, rtol=1e-12)


def test_an_empty_row_and_a_bad_rule_refuse_by_name() -> None:
    from core.errors import Refusal

    acts, _ = _rows()
    with pytest.raises(Refusal) as empty:
        _on("cpu", _function("mean"), acts, np.array([0, 3, 3, 10]))
    assert empty.value.code == "wsp_bundle_invalid"
    bad = {"kind": "linear_probe/v1", "linear_probe": {"rule": "median", "params": {}}}
    with pytest.raises(Refusal) as rule:
        _on("cpu", bad, acts, np.array([0, 3]))
    assert rule.value.code == "wsp_bundle_invalid"


def test_only_a_row_that_alone_cannot_fit_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """The card's free memory sizes the chunks; a set far larger than it streams, and only a
    single row too wide for the budget refuses, before anything moves."""
    from core.errors import Refusal

    acts, offsets = _rows()
    card = MeasureDevice("cuda", "GPU-00000000-0000-0000-0000-000000000000", "Test card", 0)
    on = DevicePractice(_function("mean"), acts, offsets, card, torch_device=torch.device("cpu"))
    widest = int(np.diff(offsets).max())
    one_row = widest * on.per_token_bytes(1)
    free = int((one_row + 4096) / (1 - 0.15)) + 1  # one widest row and the head matrix fit
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _i: (free, 1 << 34))
    got = on.scores([_head(0)])
    assert on.last_chunks > 10  # far more data than the "card" holds: streamed
    np.testing.assert_allclose(
        got, _numpy(_function("mean"), [_head(0)], acts, offsets), rtol=2e-7, atol=1e-6
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _i: (one_row // 2, 1 << 34))
    with pytest.raises(Refusal) as refused:
        on.scores([_head(0)])
    assert refused.value.code == "wsp_measure_device_memory_insufficient"
    assert refused.value.details["gpu_uuid"] == card.gpu_uuid


def test_no_cuda_selects_the_numpy_evaluator(monkeypatch: pytest.MonkeyPatch) -> None:
    from wsp import practice_device

    monkeypatch.setattr(practice_device, "cuda_available", lambda: False)
    assert practice_device.select("first") is CPU
    assert CPU.record() == {"kind": "cpu", "gpu_uuid": None, "name": None}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device in this process")
@pytest.mark.parametrize("rule", RULES)
def test_the_card_scores_equal_the_numpy_evaluator(rule: str) -> None:
    from wsp import practice_device

    acts, offsets = _rows(np.float16, n_rows=200)
    heads = [_head(i) for i in range(9)]
    function = _function(rule)
    card = practice_device.select("first")
    assert card.kind == "cuda" and str(card.gpu_uuid).startswith("GPU-")
    got = DevicePractice(function, acts, offsets, card).scores(heads)
    np.testing.assert_allclose(got, _numpy(function, heads, acts, offsets), rtol=2e-7, atol=1e-6)


# ---------------------------------------------------------------- the batched ladder


def _pair() -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    base = _head(0)
    w = base["weight"].values64().copy()
    w[[1, 5, 9]] += (0.4, -0.3, 0.2)
    return base, {"weight": from_values("float32", w)}


class Practice:
    """A real practice measure (numpy rows, AUROC on a fixed validation split)."""

    def __init__(self, base: dict[str, Tensor]) -> None:
        from wsp import verdict

        self.acts, self.offsets = _rows(n_rows=60)
        self.function = _function("mean")
        self.labels = np.arange(60) % 2
        self.verdict = verdict
        self.parent = _numpy(self.function, [base], self.acts, self.offsets)[0]
        self.single = 0
        self.batched: list[int] = []

    def _measured(self, scores: Any) -> Measured:
        diff = scores - self.parent
        return Measured(
            float(np.sqrt(np.mean(diff * diff))), self.verdict.auroc(scores, self.labels)
        )

    def one(self, tensors: dict[str, Tensor]) -> Measured:
        self.single += 1
        return self._measured(_numpy(self.function, [tensors], self.acts, self.offsets)[0])

    def many(self, heads: list[dict[str, Tensor]]) -> list[Measured]:
        self.batched.append(len(heads))
        on = _on("cpu", self.function, self.acts, self.offsets)
        return [self._measured(row) for row in on.scores(heads)]


def _controls(practice: Practice, batched: bool, progress: Any = None) -> list[Any]:
    base, edited = _pair()
    return selection_matched_controls(
        base,
        edited,
        ["weight"],
        "5a" * 32,
        k=3,
        measure=lambda t: practice.one({**base, **t}),
        parent_auroc=0.0,
        candidate_rms=0.05,
        n_eval=9,
        measure_many=(
            (lambda heads: practice.many([{**base, **t} for t in heads])) if batched else None
        ),
        progress=progress,
    )


def test_the_batched_ladder_selects_what_the_sequential_ladder_selects() -> None:
    sequential, batched = Practice(_pair()[0]), Practice(_pair()[0])
    one = _controls(sequential, batched=False)
    two = _controls(batched, batched=True)
    # Sequential: 6 scale probes + 6 x 9 ladder steps, one at a time.
    assert sequential.single == 6 + 54 and sequential.batched == []
    # Batched: the probes alone, then ONE call of nine strengths per direction.
    assert batched.single == 6 and batched.batched == [9] * 6
    assert [(c.n, c.selection, c.step) for c in one] == [(c.n, c.selection, c.step) for c in two]
    for a, b in zip(one, two, strict=True):
        assert a.practice_auroc == pytest.approx(b.practice_auroc, abs=1e-12)
        assert a.rms_logit_change == pytest.approx(b.rms_logit_change, rel=1e-6, abs=1e-9)


def test_the_control_loop_reports_each_control_it_builds() -> None:
    heard: list[tuple[int, int]] = []
    _controls(Practice(_pair()[0]), batched=True, progress=lambda d, t: heard.append((d, t)))
    assert heard == [(i, 6) for i in range(7)]


def test_a_progress_hook_that_raises_stops_the_build_between_controls() -> None:
    class StopError(Exception):
        pass

    practice = Practice(_pair()[0])

    def stop_after_two(done: int, _total: int) -> None:
        if done == 2:
            raise StopError

    with pytest.raises(StopError):
        _controls(practice, batched=True, progress=stop_after_two)
    assert practice.batched == [9, 9]  # nothing measured past the second control


def test_the_card_is_matched_to_torch_by_uuid_never_by_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """nvidia-smi and torch may number the cards differently; the ordinal comes from the UUID."""
    from core import gpu
    from wsp import practice_device

    a = "GPU-aaaaaaaa-0000-0000-0000-000000000000"
    b = "GPU-bbbbbbbb-0000-0000-0000-000000000000"
    listed = [gpu.Device(a, "Card A", 0), gpu.Device(b, "Card B", 1)]
    monkeypatch.setattr(practice_device, "cuda_available", lambda: True)
    monkeypatch.setattr(gpu, "list_devices", lambda: listed)
    monkeypatch.setattr(gpu, "free_memory_by_uuid", lambda: {a: 8 << 30, b: 4 << 30})
    monkeypatch.setattr(gpu, "resolve_device", lambda request: listed[1])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    # torch's ordinals run the other way round.
    monkeypatch.setattr(practice_device, "_torch_uuid", lambda i: (b, a)[i])
    first = practice_device.select("first")
    assert (first.kind, first.gpu_uuid, first.name, first.torch_index) == ("cuda", a, "Card A", 1)
    named = practice_device.select(b)
    assert (named.gpu_uuid, named.torch_index) == (b, 0)
    assert first.record() == {"kind": "cuda", "gpu_uuid": a, "name": "Card A"}
    monkeypatch.setattr(practice_device, "_torch_uuid", lambda i: "GPU-other")
    from core.errors import Refusal

    with pytest.raises(Refusal) as missing:
        practice_device.select("first")
    assert missing.value.code == "gpu_uuid_not_present"


# ---------------------------------------------------------------- streaming (2026-12-27)


@pytest.mark.parametrize("budget_tokens", [1, 7, 29, 30, 101, 10_000])
@pytest.mark.parametrize("rule", RULES)
def test_any_chunking_equals_the_whole_set(rule: str, budget_tokens: int) -> None:
    """Chunks of one row, chunks ending nowhere near a row boundary's convenience, one chunk."""
    acts, offsets = _rows()
    heads = [_head(i) for i in range(4)]
    function = _function(rule)
    whole = _on("cpu", function, acts, offsets).scores(heads)
    cols = 8 if rule == "attention" else 4
    probe = DevicePractice(function, acts, offsets, CPU_TORCH, torch_device=torch.device("cpu"))
    widest = int(np.diff(offsets).max())
    tokens = max(budget_tokens, widest)  # a row never splits; at least one row per chunk
    matrix = D * cols * 8 + 8 * cols
    budget = tokens * probe.per_token_bytes(cols) + matrix
    chunked = DevicePractice(
        function, acts, offsets, CPU_TORCH, torch_device=torch.device("cpu"), budget_bytes=budget
    )
    got = chunked.scores(heads)
    np.testing.assert_allclose(got, whole, rtol=1e-12, atol=1e-12)
    for r0, r1 in chunked.plan(cols, matrix):
        assert int(offsets[r1] - offsets[r0]) <= tokens and r1 > r0
    if budget_tokens < widest:
        assert chunked.last_chunks >= len(offsets) // 2


def test_progress_hears_every_chunk_and_can_stop_between_chunks() -> None:
    acts, offsets = _rows()
    on = DevicePractice(
        _function("max"),
        acts,
        offsets,
        CPU_TORCH,
        torch_device=torch.device("cpu"),
        budget_bytes=40 * (D * 12 + 8 * COLUMN_WORDS + 64) + 4096,
    )
    heard: list[tuple[int, int]] = []
    on.scores([_head(0)], progress=lambda d, t: heard.append((d, t)))
    total = on.last_chunks
    assert total > 3 and heard == [(i, total) for i in range(total + 1)]

    class StopError(Exception):
        pass

    def stop_at_two(done: int, _total: int) -> None:
        if done == 2:
            raise StopError

    seen: list[int] = []
    real = on._rows_on_card
    on._rows_on_card = lambda r0, r1: seen.append(r0) or real(r0, r1)  # type: ignore[method-assign]
    with pytest.raises(StopError):
        on.scores([_head(0)], progress=stop_at_two)
    assert len(seen) == 2  # nothing moved after the stop


def test_the_control_build_streams_the_rows_exactly_twice() -> None:
    """2K scale probes (with the riders) in one pass, every ladder strength in a second. A
    return to per-control passes fails here."""
    base, edited = _pair()
    practice = Practice(base)
    labels: list[str] = []

    def many(heads: list[dict[str, Tensor]], label: str) -> list[Measured]:
        labels.append(label)
        return practice.many([{**base, **t} for t in heads])

    controls, rode = streamed_controls(
        base,
        edited,
        ["weight"],
        "5a" * 32,
        k=3,
        measure_many=many,
        riders={"candidate": {**base, **edited}},
        candidate_rms_of=lambda r: 0.05,
        parent_auroc_of=lambda r: 0.0,
        n_eval=9,
    )
    assert len(labels) == 2 and practice.batched == [1 + 6, 6 * 9]
    assert practice.single == 0 and set(rode) == {"candidate"} and len(controls) == 6


def test_the_two_pass_build_selects_what_the_sequential_build_selects() -> None:
    one = _controls(Practice(_pair()[0]), batched=False)
    base, edited = _pair()
    practice = Practice(base)
    two, _ = streamed_controls(
        base,
        edited,
        ["weight"],
        "5a" * 32,
        k=3,
        measure_many=lambda heads, _label: practice.many([{**base, **t} for t in heads]),
        riders={},
        candidate_rms_of=lambda r: 0.05,
        parent_auroc_of=lambda r: 0.0,
        n_eval=9,
    )
    assert [(c.n, c.selection, c.step) for c in one] == [(c.n, c.selection, c.step) for c in two]
    for a, b in zip(one, two, strict=True):
        assert a.practice_auroc == pytest.approx(b.practice_auroc, abs=1e-12)
        assert a.rms_logit_change == pytest.approx(b.rms_logit_change, rel=1e-6, abs=1e-9)


def test_a_card_with_no_free_memory_reading_is_never_preferred(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review 034-M (D33): a card absent from the free-memory reading ranks below every card that
    has one, and an unreadable column falls back to the driver's order (control: the missing
    card's default rank raised above any reading -> red)."""
    from core import gpu
    from wsp import practice_device

    a = "GPU-aaaaaaaa-0000-0000-0000-000000000000"
    b = "GPU-bbbbbbbb-0000-0000-0000-000000000000"
    listed = [gpu.Device(a, "Card A", 0), gpu.Device(b, "Card B", 1)]
    monkeypatch.setattr(practice_device, "cuda_available", lambda: True)
    monkeypatch.setattr(gpu, "list_devices", lambda: listed)
    monkeypatch.setattr(gpu, "free_memory_by_uuid", lambda: {b: 1 << 30})
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(practice_device, "_torch_uuid", lambda i: (a, b)[i])
    assert practice_device.select("first").gpu_uuid == b

    def unreadable() -> dict[str, int]:
        raise RuntimeError("no free column")

    monkeypatch.setattr(gpu, "free_memory_by_uuid", unreadable)
    assert practice_device.select("first").gpu_uuid == a
