"""Review 034-M (2026-12-27): both CPU MLP heads honour the head's own ``norm_eps``.

``make_mlp_bundle`` always writes the default ``norm_eps`` (1e-5), so every parity case agreed with
a head that ignored the field: replacing the read with the constant survived in both the backend
evaluator (``evaluator.MlpHead.from_tensors``) and the worker scorer (``scoring._prepare_mlp``).
A head trained by miWorkbench with another ``norm_eps`` would then be scored as a different
function. Here a LayerNorm head with ``norm_eps=0.25`` must equal torch's module with that eps and
differ from the 1e-5 answer.

Controls (``0xcc/reviews/034M_review_2026-12-27.md``): ``norm_eps=1e-5`` hard-coded in either
reader turns its test red.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from wsp.weight_ops import evaluator
from wsp.weight_ops.tensor import from_array
from wsp_worker import scoring

D, H, EPS = 6, 5, 0.25
BLOCK: dict[str, Any] = {"widths": [H], "activation": "gelu", "norm": "layernorm", "norm_eps": EPS}


def _weights() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(34)
    return {
        "layers.0.weight": rng.normal(size=(H, D)).astype(np.float32) * 0.1,
        "layers.0.bias": rng.normal(size=H).astype(np.float32) * 0.1,
        "layers.0.norm.weight": rng.normal(size=H).astype(np.float32),
        "layers.0.norm.bias": rng.normal(size=H).astype(np.float32),
        "layers.1.weight": rng.normal(size=(1, H)).astype(np.float32),
        "layers.1.bias": rng.normal(size=1).astype(np.float32),
    }


def _torch(z: np.ndarray, w: dict[str, np.ndarray], eps: float) -> np.ndarray:
    t = {k: torch.from_numpy(v.astype(np.float64)) for k, v in w.items()}
    pre = torch.from_numpy(z) @ t["layers.0.weight"].T + t["layers.0.bias"]
    pre = torch.nn.functional.layer_norm(
        pre, (H,), t["layers.0.norm.weight"], t["layers.0.norm.bias"], eps
    )
    a = torch.nn.functional.gelu(pre)
    return (a @ t["layers.1.weight"].T + t["layers.1.bias"]).reshape(-1).numpy()


def _z() -> np.ndarray:
    return np.random.default_rng(7).normal(size=(9, D))


def test_the_evaluator_uses_the_heads_norm_eps() -> None:
    w = _weights()
    head = evaluator.MlpHead.from_tensors({k: from_array(v) for k, v in w.items()}, BLOCK)
    got = head.token_logits(_z())
    np.testing.assert_allclose(got, _torch(_z(), w, EPS), rtol=0, atol=1e-6)
    assert np.abs(got - _torch(_z(), w, 1e-5)).max() > 1e-3


def test_the_worker_scorer_uses_the_heads_norm_eps() -> None:
    w = _weights()
    prepared = scoring._prepare_mlp(w, BLOCK, D)
    got = prepared.apply(_z())[:, 0]
    np.testing.assert_allclose(got, _torch(_z(), w, EPS), rtol=0, atol=1e-6)
    assert np.abs(got - _torch(_z(), w, 1e-5)).max() > 1e-3
