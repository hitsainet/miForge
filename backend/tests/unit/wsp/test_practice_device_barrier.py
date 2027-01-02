"""The practice measure on a card for barrier heads (034-B FTASKS 11.9, FR-034.21) and the card's
exact memory plan for every kind (034-M debt, D41).

CI has no CUDA, so :class:`DevicePractice` runs on torch's CPU device: the same code a card runs.
A barrier card is held to three references it shares no code with: miWorkbench 070's vendored
case file (``docs/schemas/barrier-probe-cases.json``, 27 cases, K = 1..14, every activation and
norm, the two boundary cases at B = 0), the fixture bundle's pure-Python reference
(``make_barrier_bundle``; ``lse`` and ``min``) and the numpy evaluator (``evaluator.HEADS``).

The memory plan is held to MEASURED allocation: torch's profiler on the CPU device sees every
tensor a card's ``token_scores`` allocates, and the bytes per token (the slope between two chunk
sizes, so constants cancel) must equal ``8 * (columns + hidden_words)`` to the word.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from wsp import practice_device
from wsp.fixture_bundle import make_barrier_bundle, make_bundle, make_mlp_bundle
from wsp.practice_device import DEVICE_KINDS, DevicePractice, MeasureDevice, _check_rule
from wsp.weight_ops.barrier import fired
from wsp.weight_ops.evaluator import HEADS, BarrierHead, score_rows
from wsp.weight_ops.tensor import Tensor, from_array

CASES = Path(__file__).resolve().parents[4] / "docs" / "schemas" / "barrier-probe-cases.json"
CPU_TORCH = MeasureDevice("cpu-torch")  # kind != "cuda": no card memory check


def _cases() -> list[dict[str, Any]]:
    return list(json.loads(CASES.read_text())["cases"])


def _case_head(case: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Tensor], np.ndarray]:
    params = case["params"]
    per = params["per_barrier"]
    function = {
        "kind": "barrier_probe/v1",
        "barrier": {
            "activation": per["activation"],
            "widths": list(per["hidden_widths"]),
            "norm": per["norm"],
            "norm_eps": per["norm_eps"],
            "barriers": [str(k) for k in range(params["k"])],
            "kappa": params["kappa"],
            "delta": params["delta"],
            "merge": params["merge_rule_default"],
        },
    }
    tensors = {
        name: from_array(np.asarray(values, dtype=np.float32))
        for name, values in case["tensors"].items()
    }
    return function, tensors, np.asarray(case["activations"], dtype=np.float32)


def _close(got: Any, want: Any) -> None:
    got64 = np.asarray(got, dtype=np.float64)
    want64 = np.asarray(want, dtype=np.float64)
    assert got64.shape == want64.shape
    assert np.allclose(got64, want64, rtol=2e-6, atol=2e-6), np.abs(got64 - want64).max()


def test_the_case_file_covers_what_the_card_must_answer() -> None:
    """The vendored file is the one the checks below read: 27 cases, both boundary cases."""
    cases = _cases()
    assert len(cases) == 27
    names = {c["name"] for c in cases}
    assert {"b-zero-exact", "b-next-float32-below-zero", "k14-gelu-layernorm"} <= names
    assert {c["params"]["per_barrier"]["activation"] for c in cases} == {
        "relu",
        "gelu",
        "gelu_tanh",
        "silu",
    }


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c["name"])
def test_the_evaluator_answers_every_vendored_case(case: dict[str, Any]) -> None:
    function, tensors, acts = _case_head(case)
    head = BarrierHead.from_tensors(tensors, function["barrier"])
    want = case["expected"]
    b = head.per_barrier(acts)
    _close(b.T, want["b"])
    _close(head.compose(b), want["B"])
    _close(-head.compose(b), want["token_scores"])
    _close((head.delta - b).T, want["per_barrier_token_scores"])
    row, per = head.row_scores(acts)
    assert np.float32(row) == np.float32(want["row_score"]) or np.isclose(
        row, want["row_score"], rtol=2e-6, atol=2e-6
    )
    _close(per, want["row_scores_per_barrier"])
    assert bool(fired(np.float32(row))) is want["fires"]


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c["name"])
def test_the_card_answers_every_vendored_case(case: dict[str, Any]) -> None:
    """Token scores ``-B`` from the card's in-place chain and merge, and the row score; the two
    boundary cases land on the right side of the structural bar (B = 0 does not fire, the next
    float32 below 0 does)."""
    function, tensors, acts = _case_head(case)
    rule = _check_rule(function)[0]
    assert rule == "max"  # the barrier block names no rule; the card's is max
    card = DEVICE_KINDS["barrier_probe/v1"](function, [tensors], acts.shape[1], rule)
    card.to(torch.device("cpu"))
    s, logits = card.token_scores(torch.as_tensor(acts).to(torch.float64))
    assert logits is None
    _close(s[:, 0].numpy(), case["expected"]["token_scores"])
    offsets = np.array([0, acts.shape[0]], dtype=np.int64)
    on = DevicePractice(function, acts, offsets, CPU_TORCH, torch_device=torch.device("cpu"))
    row = on.scores([tensors])[0]
    assert row.shape == (1,)
    assert row[0] == np.float32(row[0])  # rounded to float32, the owner's dtype
    want = case["expected"]["row_score"]
    assert np.float32(row[0]) == np.float32(want) or np.isclose(row[0], want, rtol=2e-6)
    assert bool(fired(row)[0]) is case["expected"]["fires"]


def _within(got: np.ndarray, want: np.ndarray, parity: dict[str, Any]) -> None:
    bound = float(parity["tolerance"]) + float(parity.get("relative_tolerance", 0.0)) * np.abs(want)
    diff = np.abs(np.asarray(got, dtype=np.float64) - np.asarray(want, dtype=np.float64))
    assert np.all(diff <= bound), (diff.max(), bound.min())


@pytest.mark.parametrize("norm", ["none", "layernorm"])
@pytest.mark.parametrize("activation", ["relu", "gelu", "gelu_tanh", "silu"])
def test_the_card_answers_the_fixture_barrier_within_parity_tolerance(
    tmp_path: Path, activation: str, norm: str
) -> None:
    """Two heads in ONE pass (the fixture's and one with a sub-barrier's first layer halved and
    every output bias moved), against the pure-Python reference on the parity rows and the
    evaluator on every row (``lse``, the only merge since D50b)."""
    fb = make_barrier_bundle(
        tmp_path / f"{activation}-{norm}",
        activation=activation,
        norm=norm,
        k=3,
        delta=0.05,
    )
    function = fb.manifest["function"]
    parity = function["parity"]
    other = dict(fb.tensors)
    other["barrier.1.layers.0.weight"] = from_array(
        (fb.tensors["barrier.1.layers.0.weight"].values64() * 0.5).astype(np.float32)
    )
    for k in range(3):  # every output moved, by its own amount: B moves
        name = f"barrier.{k}.layers.2.bias"
        other[name] = from_array((fb.tensors[name].values64() + 0.2 * (k + 1)).astype(np.float32))
    on = DevicePractice(
        function, fb.activations, fb.offsets, CPU_TORCH, torch_device=torch.device("cpu")
    )
    got = on.scores([fb.tensors, other])
    rows = np.arange(fb.offsets.size - 1)
    assert got.shape == (2, rows.size) and on.passes == 1
    _within(got[0][parity["rows"]], np.asarray(parity["scores"]), parity)
    for i, head in enumerate((fb.tensors, other)):
        want = score_rows(function, head, fb.activations, fb.offsets, rows).astype(np.float64)
        _within(got[i], want, parity)
    assert not np.allclose(got[0], got[1])  # the second head is its own, not the first again


def test_the_device_table_and_the_evaluator_table_hold_the_same_kinds() -> None:
    """IC-1: the barrier row is in both kind tables."""
    assert set(DEVICE_KINDS) == set(HEADS)
    assert "barrier_probe/v1" in DEVICE_KINDS


# ------------------------------------------------ the memory plan, measured (034-M debt, D41)


def _allocated_peak(fn: Any) -> int:
    """The peak of the bytes torch's CPU allocator holds while ``fn`` runs, from the profiler's
    allocation and release events in time order."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        fn()
    points = []
    for event in prof.events():
        if event.name == "[memory]":
            points.append((event.time_range.start, event.cpu_memory_usage))
        elif event.self_cpu_memory_usage:
            points.append((event.time_range.start, event.self_cpu_memory_usage))
    points.sort(key=lambda p: p[0])
    held = peak = 0
    for _start, delta in points:
        held += delta
        peak = max(peak, held)
    return peak


def _bytes_per_token(fb: Any, heads: list[dict[str, Tensor]]) -> tuple[float, Any]:
    function = fb.manifest["function"]
    d = int(fb.activations.shape[1])
    card = DEVICE_KINDS[function["kind"]](function, heads, d, _check_rule(function)[0])
    card.to(torch.device("cpu"))
    rng = np.random.default_rng(3)

    def peak(tokens: int) -> int:
        z64 = torch.as_tensor(rng.standard_normal((tokens, d)))
        kept: list[Any] = []
        return _allocated_peak(lambda: kept.append(card.token_scores(z64)))

    return (peak(4500) - peak(1500)) / 3000, card


def _wider(tensors: dict[str, Tensor], scale: float) -> dict[str, Tensor]:
    return {n: from_array((t.values64() * scale).astype(np.float32)) for n, t in tensors.items()}


PLANS = [
    ("linear", {"rule": "mean"}),
    ("linear", {"rule": "attention"}),
    ("mlp", {"rule": "mean", "activation": "relu", "widths": (24, 4), "norm": "none"}),
    ("mlp", {"rule": "attention", "activation": "gelu", "widths": (5, 30), "norm": "layernorm"}),
    ("mlp", {"rule": "max", "activation": "silu", "widths": (3,), "norm": "layernorm"}),
    ("barrier", {"merge": "lse", "activation": "gelu", "widths": (6, 4), "norm": "layernorm"}),
    ("barrier", {"merge": "lse", "activation": "relu", "widths": (20,), "norm": "none", "k": 5}),
    ("barrier", {"merge": "lse", "activation": "gelu_tanh", "widths": (2,), "norm": "none"}),
]


@pytest.mark.parametrize(("kind", "params"), PLANS, ids=lambda p: str(p))
def test_the_planned_bytes_per_token_are_the_measured_bytes(
    tmp_path: Path, kind: str, params: dict[str, Any]
) -> None:
    """``per_token_bytes``'s card term is exact: ``8 * (columns + hidden_words)`` is what the
    card's ``token_scores`` allocates per token, measured, for three heads in a pass. Before 034-B
    the MLP term was the widest hidden layer x heads x 4 words (an over-count that grew with the
    heads) and the standardised copy was not counted at all."""
    maker = {"linear": make_bundle, "mlp": make_mlp_bundle, "barrier": make_barrier_bundle}[kind]
    fb = maker(tmp_path / kind, d_model=16, **params)
    heads = [fb.tensors, _wider(fb.tensors, 0.5), _wider(fb.tensors, 2.0)]
    measured, card = _bytes_per_token(fb, heads)
    assert measured == 8 * (card.columns + card.hidden_words), (measured, card.hidden_words)


def test_the_plan_charges_one_head_not_every_head(tmp_path: Path) -> None:
    """The heads of a pass run one after another: three heads plan the same card words as one."""
    fb = make_mlp_bundle(tmp_path / "mlp", widths=(40, 8), d_model=16)
    one = DevicePractice(
        fb.manifest["function"],
        fb.activations,
        fb.offsets,
        CPU_TORCH,
        torch_device=torch.device("cpu"),
    )
    one.scores([fb.tensors])
    single = one.hidden_words
    one.scores([fb.tensors] * 3)
    assert one.hidden_words == single > 40


# ------------------------------------------------ many heads on one card (2026-12-31, live)


def _on(fb: Any, budget: int | None = None) -> DevicePractice:
    return DevicePractice(
        fb.manifest["function"],
        fb.activations,
        fb.offsets,
        CPU_TORCH,
        torch_device=torch.device("cpu"),
        budget_bytes=budget,
    )


def _moved(tensors: dict[str, Tensor], name: str, by: float) -> dict[str, Tensor]:
    """``tensors`` with ONE replaced: every other entry is the same object, as a control's is."""
    values = tensors[name].values64()
    noise = np.random.default_rng(zlib.crc32(f"{name}{by}".encode())).standard_normal(values.shape)
    return {**tensors, name: from_array((values + by * noise).astype(np.float32))}


@pytest.mark.parametrize("kind", ["mlp", "attention", "barrier"])
def test_heads_that_share_layers_score_as_each_does_alone(tmp_path: Path, kind: str) -> None:
    """The controls of an evaluation differ from the parent in the edited tensors only, so the
    layers before them are worked once (2026-12-31: 602 whole passes over 1.03 M tokens of a
    44.6 M-weight barrier would have taken days). Every place an edit can be, in one pass,
    against each head on its own: the same bits, whichever head comes first."""
    make = {"widths": (6, 4), "norm": "layernorm", "activation": "gelu", "d_model": 16}
    if kind == "barrier":
        fb = make_barrier_bundle(tmp_path / kind, k=3, **make)
        # A soft merge, so an edit of any sub-barrier shows in the score.
        fb.manifest["function"]["barrier"]["kappa"] = 1.0
    else:
        rule = "attention" if kind == "attention" else "max"
        fb = make_mlp_bundle(tmp_path / kind, rule=rule, **make)
    heads = [fb.tensors, dict(fb.tensors)]
    heads += [_moved(fb.tensors, name, 0.7) for name in sorted(fb.tensors) if name != "std"]
    two = _moved(_moved(fb.tensors, sorted(fb.tensors)[0], 0.4), sorted(fb.tensors)[-1], 1.0)
    heads.append(two)
    alone = np.stack([_on(fb).scores([h])[0] for h in heads])
    assert len({r.tobytes() for r in alone}) >= len(heads) - 2
    np.testing.assert_array_equal(_on(fb).scores(heads), alone)
    np.testing.assert_array_equal(_on(fb).scores(heads[::-1]), alone[::-1])


@pytest.mark.parametrize("kind", ["mlp", "barrier"])
def test_shared_layers_are_worked_once_and_planned_for(
    tmp_path: Path, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Heads that differ in the last layer run the earlier ones ONCE, hold one copy of the shared
    weights, and the plan covers what they allocate."""
    make = {"widths": (24, 12), "norm": "none", "activation": "relu", "d_model": 16}
    maker = make_barrier_bundle if kind == "barrier" else make_mlp_bundle
    fb = maker(tmp_path / kind, **make)
    prefix = "barrier.1." if kind == "barrier" else ""
    heads = [_moved(fb.tensors, f"{prefix}layers.2.bias", 0.1 * i) for i in range(40)]
    real, layers = practice_device._activation_, []
    monkeypatch.setattr(
        practice_device, "_activation_", lambda name, x: layers.append(1) or real(name, x)
    )
    on = _on(fb)
    on.scores(heads[:1])
    alone, layers[:] = len(layers), []
    on.scores(heads)
    assert len(layers) == alone  # 40 heads cost one head's hidden layers

    d = fb.activations.shape[1]
    make_card = DEVICE_KINDS[fb.manifest["function"]["kind"]]
    one = make_card(fb.manifest["function"], heads[:1], d, "max")
    many = make_card(fb.manifest["function"], heads, d, "max")
    assert many.matrix_bytes == one.matrix_bytes + 39 * 8  # each other head: its own bias
    measured, card = _bytes_per_token(fb, heads)
    assert measured <= 8 * (card.columns + card.hidden_words)


@pytest.mark.parametrize("kind", ["mlp", "barrier"])
@pytest.mark.parametrize("layer", [0, 1])
def test_the_plan_counts_the_inputs_kept_for_other_heads(
    tmp_path: Path, kind: str, layer: int
) -> None:
    """A head that starts at an early layer keeps that layer's input alive beside its own chain."""
    maker = make_barrier_bundle if kind == "barrier" else make_mlp_bundle
    fb = maker(tmp_path / kind, widths=(24, 30, 28), norm="none", activation="relu", d_model=20)
    name = f"{'barrier.0.' if kind == 'barrier' else ''}layers.{layer}.bias"
    heads = [fb.tensors, _moved(fb.tensors, name, 0.5)]
    measured, card = _bytes_per_token(fb, heads)
    assert measured <= 8 * (card.columns + card.hidden_words), (measured, card.hidden_words)


def test_heads_whose_distinct_weights_crowd_the_card_are_scored_in_groups(tmp_path: Path) -> None:
    """Weights the heads do NOT share go to the card a group at a time: the same scores, each in
    its own row, and progress over every pass."""
    fb = make_barrier_bundle(tmp_path / "many", activation="gelu", norm="layernorm", k=3)
    heads = [_wider(fb.tensors, 1.0 + 0.1 * i) for i in range(5)]
    per_head = sum(8 * t.size for t in fb.tensors.values())
    on = _on(fb, 1 << 24)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(practice_device, "HEAD_SHARE", 2.5 * per_head / (1 << 24))
        seen: list[tuple[int, int]] = []
        got = on.scores(heads, progress=lambda done, total: seen.append((done, total)))
        shared = [_moved(fb.tensors, "barrier.1.layers.2.bias", 0.1 * i) for i in range(5)]
        assert len(on.groups(shared)) == 1  # one copy of the weights, whatever the heads
    assert on.passes == 3  # 2 + 2 + 1
    whole = _on(fb, 1 << 24)
    np.testing.assert_array_equal(got, whole.scores(heads))
    assert whole.passes == 1  # heads that fit still share one read of the rows
    assert len({r.tobytes() for r in got}) == 5
    done = [d for d, _total in seen]
    assert done == list(range(len(seen))) and seen[-1][0] == seen[-1][1]


def test_the_card_budget_is_read_after_the_cache_is_handed_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """torch keeps an earlier pass's blocks, and the driver reports them as used: the second pass
    of an evaluation would plan against a card its own first pass still fills."""
    fb = make_barrier_bundle(tmp_path / "cache", k=2)
    held = {"cached": 900}
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: held.update(cached=0))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (1000 - held["cached"], 1000))
    on = DevicePractice(
        fb.manifest["function"],
        fb.activations,
        fb.offsets,
        MeasureDevice("cuda", "GPU-x", "card", 0),
        torch_device=torch.device("cpu"),
    )
    assert on._budget(0) == 850
