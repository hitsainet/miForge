"""Numerics the nonlinear heads need and numpy lacks (feature 034, FTDD §6.4; FTID §2).

numpy has no ``erf`` and the worker has no SciPy (the fence: numpy and the standard library only),
so this module holds a vectorised double-precision ``erf`` ported from fdlibm's ``s_erf.c`` (the
same rational approximations ``math.erf`` reduces to on glibc), the exact ``gelu`` built on it, the
tanh form, ``silu``, ``relu`` and a population-variance ``layer_norm``. The backend evaluator and
the worker scorer import this one module, so they compute the same function; the independent
check is the producer's torch-generated case file (FTDD §5.3) and ``math.erf`` (``test_numerics``).
"""

from __future__ import annotations

import numpy as np

# fdlibm s_erf.c coefficients (Sun Microsystems, freely redistributable).
_EFX = 1.28379167095512586316e-01
_PP = (
    1.28379167095512558561e-01,
    -3.25042107247001499370e-01,
    -2.84817495755985104766e-02,
    -5.77027029648944159157e-03,
    -2.37630166566501626084e-05,
)
_QQ = (
    3.97917223959155352819e-01,
    6.50222499887672944485e-02,
    5.08130628187576562776e-03,
    1.32494738004321644526e-04,
    -3.96022827877536812320e-06,
)
_ERX = 8.45062911510467529297e-01
_PA = (
    -2.36211856075265944077e-03,
    4.14856118683748331666e-01,
    -3.72207876035701323847e-01,
    3.18346619901161753674e-01,
    -1.10894694282396677476e-01,
    3.54783043256182359371e-02,
    -2.16637559486879084300e-03,
)
_QA = (
    1.06420880400844228286e-01,
    5.40397917702171048937e-01,
    7.18286544141962662868e-02,
    1.26171219808761642112e-01,
    1.36370839120290507362e-02,
    1.19844998467991074170e-02,
)
_RA = (
    -9.86494403484714822705e-03,
    -6.93858572707181764372e-01,
    -1.05586262253232909814e01,
    -6.23753324503260060396e01,
    -1.62396669462573470355e02,
    -1.84605092906711035994e02,
    -8.12874355063065934246e01,
    -9.81432934416914548592e00,
)
_SA = (
    1.96512716674392571292e01,
    1.37657754143519042600e02,
    4.34565877475229228821e02,
    6.45387271733267880336e02,
    4.29008140027567833386e02,
    1.08635005541779435134e02,
    6.57024977031928170135e00,
    -6.04244152148580987438e-02,
)
_RB = (
    -9.86494292470009928597e-03,
    -7.99283237680523006574e-01,
    -1.77579549177547519889e01,
    -1.60636384855821916062e02,
    -6.37566443368389627722e02,
    -1.02509513161107724954e03,
    -4.83519191608651397019e02,
)
_SB = (
    3.03380607434824582924e01,
    3.25792512996573918826e02,
    1.53672958608443695994e03,
    3.19985821950859553908e03,
    2.55305040643316442583e03,
    4.74528541206955367215e02,
    -2.24409524465858183362e01,
)


def _poly(z: np.ndarray, coeffs: tuple[float, ...]) -> np.ndarray:
    """``c0 + z*(c1 + z*(c2 + ...))`` (Horner, in fdlibm's order)."""
    out = np.full_like(z, coeffs[-1])
    for c in coeffs[-2::-1]:
        out = c + z * out
    return out


def erf(x: np.ndarray) -> np.ndarray:
    """``erf`` in float64, elementwise (fdlibm ``s_erf.c``). Each interval's formula runs on that
    interval's elements only (034 2.5's benchmark: evaluating every formula on every element made
    ``gelu`` 4x the cost of the layer's matrix product)."""
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x).reshape(-1)
    out = np.ones_like(ax)  # |x| >= 6
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        # |x| < 0.84375
        i = np.flatnonzero(ax < 0.84375)
        a = ax[i]
        z = a * a
        y = _poly(z, _PP) / (1.0 + z * _poly(z, _QQ))
        out[i] = np.where(a < 2.0**-28, a + _EFX * a, a + a * y)
        # 0.84375 <= |x| < 1.25
        i = np.flatnonzero((ax >= 0.84375) & (ax < 1.25))
        s = ax[i] - 1.0
        out[i] = _ERX + _poly(s, _PA) / (1.0 + s * _poly(s, _QA))
        # 1.25 <= |x| < 6, in fdlibm's two sub-intervals
        for low, high, ra, sa in (
            (1.25, 1.0 / 0.35, _RA, _SA),
            (1.0 / 0.35, 6.0, _RB, _SB),
        ):
            i = np.flatnonzero((ax >= low) & (ax < high))
            a = ax[i]
            s = 1.0 / (a * a)
            r = _poly(s, ra)
            big_s = 1.0 + s * _poly(s, sa)
            zz = (a.view(np.uint64) & np.uint64(0xFFFFFFFF00000000)).view(np.float64)
            rr = np.exp(-zz * zz - 0.5625) * np.exp((zz - a) * (zz + a) + r / big_s)
            out[i] = 1.0 - rr / a
        out[np.isnan(ax)] = np.nan
    result: np.ndarray = np.where(np.signbit(x), -1.0, 1.0) * out.reshape(x.shape)
    return result


_SQRT_HALF = 0.7071067811865476
_SQRT_2_OVER_PI = 0.7978845608028654


def gelu(x: np.ndarray) -> np.ndarray:
    """Exact GELU, ``0.5 x (1 + erf(x / sqrt 2))`` (torch's default ``approximate='none'``)."""
    out: np.ndarray = 0.5 * x * (1.0 + erf(x * _SQRT_HALF))
    return out


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    """GELU's tanh form (torch ``approximate='tanh'``)."""
    out: np.ndarray = 0.5 * x * (1.0 + np.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)))
    return out


def relu(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.maximum(x, 0.0)
    return out


def silu(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        out: np.ndarray = x / (1.0 + np.exp(-x))
    return out


ACTIVATIONS = {"relu": relu, "gelu": gelu, "gelu_tanh": gelu_tanh, "silu": silu}


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float) -> np.ndarray:
    """LayerNorm over the last axis with the population variance (N, not N-1), as torch."""
    mu = x.mean(axis=-1, keepdims=True)
    centred = x - mu
    var = (centred * centred).mean(axis=-1, keepdims=True)
    out: np.ndarray = centred / np.sqrt(var + eps) * gamma + beta
    return out
