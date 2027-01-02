"""Feature 034 (FR-034.4; FTDD §6.4; FTASKS 2.2): ``wsp_worker.numerics``, the one numeric source
of the MLP heads. ``erf`` is fdlibm's (within 2 ulp of the C library's ``math.erf``), exact GELU is
the erf form, and LayerNorm divides by the population variance (N), as torch does.

Controls M3 (``gelu`` replaced by the tanh form) and M3b (the variance over N-1) turn these and
the parity goldens in ``test_evaluator_nonlinear.py`` red."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from wsp_worker import numerics


def test_erf_is_within_two_ulp_of_math_erf_on_a_million_points() -> None:
    rng = np.random.default_rng(34)
    x = np.concatenate(
        [
            np.linspace(-7.0, 7.0, 600_001),
            rng.normal(scale=2.0, size=300_000),
            # every branch boundary of fdlibm's erf, and both sides of it
            np.array([0.0, -0.0, 2.0**-28, 0.84375, 1.25, 1 / 0.35, 6.0]),
            rng.uniform(-1e-6, 1e-6, size=99_992),
        ]
    )
    assert x.size == 1_000_000
    got = numerics.erf(x)
    ref = np.array([math.erf(v) for v in x.tolist()])
    ulp = np.spacing(np.abs(ref))
    ulp = np.where(ref == 0, np.spacing(0.0), ulp)
    worst = np.max(np.abs(got - ref) / ulp)
    assert worst <= 2.0, worst
    assert np.all(np.signbit(got[x != 0]) == np.signbit(x[x != 0]))
    assert np.isnan(numerics.erf(np.array([np.nan]))[0])


def test_exact_gelu_is_torchs_default_and_the_tanh_form_is_torchs_tanh() -> None:
    x = np.linspace(-8.0, 8.0, 10_001)
    exact = torch.nn.functional.gelu(torch.from_numpy(x), approximate="none").numpy()
    tanh = torch.nn.functional.gelu(torch.from_numpy(x), approximate="tanh").numpy()
    assert np.max(np.abs(numerics.gelu(x) - exact)) < 1e-14
    assert np.max(np.abs(numerics.gelu_tanh(x) - tanh)) < 1e-14
    # The two forms are different functions (M3's mutation is visible at this size).
    assert np.max(np.abs(numerics.gelu(x) - numerics.gelu_tanh(x))) > 1e-4


@pytest.mark.parametrize("name", ["relu", "silu"])
def test_relu_and_silu_match_torch(name: str) -> None:
    x = np.linspace(-30.0, 30.0, 6_001)
    ref = getattr(torch.nn.functional, name)(torch.from_numpy(x)).numpy()
    assert np.max(np.abs(numerics.ACTIVATIONS[name](x) - ref)) < 1e-14


@pytest.mark.parametrize("width", [2, 4, 6, 257])
def test_layer_norm_uses_the_population_variance(width: int) -> None:
    rng = np.random.default_rng(width)
    x = rng.normal(size=(5, width)) * 3 + 1
    gamma, beta = rng.uniform(0.5, 1.5, size=width), rng.normal(size=width)
    eps = 1e-5
    mu = x.mean(axis=-1, keepdims=True)
    population = ((x - mu) ** 2).sum(axis=-1, keepdims=True) / width
    expected = (x - mu) / np.sqrt(population + eps) * gamma + beta
    got = numerics.layer_norm(x, gamma, beta, eps)
    assert np.max(np.abs(got - expected)) < 1e-12
    ref = torch.nn.functional.layer_norm(
        torch.from_numpy(x), (width,), torch.from_numpy(gamma), torch.from_numpy(beta), eps
    ).numpy()
    assert np.max(np.abs(got - ref)) < 1e-12
    sample = ((x - mu) ** 2).sum(axis=-1, keepdims=True) / (width - 1)
    wrong = (x - mu) / np.sqrt(sample + eps) * gamma + beta
    assert np.max(np.abs(got - wrong)) > 1e-3
