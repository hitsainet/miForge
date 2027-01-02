"""The worker's barrier facts (feature 034-B; FPRD FR-034.21, FR-034.25; FTID IC-4).

The worker imports nothing from ``wsp`` (FTDD §6.1's fence), so the two facts the observation
tools and the engine need are restated here, and ``tests/unit/wsp/test_worker_barrier_pinned.py``
pins each to ``wsp.weight_ops.barrier`` on the same inputs:

- the structural bar: a row **fires** iff its score ``s > 0`` (B < 0 at some token; B = 0 does not
  fire), the threshold the smallest positive float32 (``score >= it`` iff ``score > 0``);
- :func:`disabled_barriers`: every sub-barrier ``k`` some ``barrier.<k>.layers.<i>.weight`` or
  ``barrier.<k>.layers.<i>.norm.weight`` of which is all zeros, so its output no longer depends on
  the activations (G-B2).

The worker's copy is ADVICE only (IC-4): the engine tells the editor after a write that disables a
sub-barrier; the backend refuses such a candidate at intake and again before scoring
(``wsp_barrier_disabled``). Standard library and numpy only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np

from wsp_worker import kinds

#: The smallest positive float32 (``wsp.weight_ops.barrier.STRUCTURAL_THRESHOLD``).
STRUCTURAL_THRESHOLD: float = float(np.nextafter(np.float32(0), np.float32(1)))
#: The bar source of a barrier-valued head (``wsp.weight_ops.barrier.STRUCTURAL``).
STRUCTURAL = "structural"
_GATING = re.compile(r"^barrier\.(0|[1-9][0-9]*)\.layers\.(0|[1-9][0-9]*)\.(norm\.)?weight$")


def fired(scores: np.ndarray) -> np.ndarray:
    """Which rows fire at the structural bar: ``s > 0``."""
    out: np.ndarray = np.asarray(scores) > 0
    return out


def disabled_barriers(function: Mapping[str, Any], tensors: Mapping[str, Any]) -> list[int]:
    """Every sub-barrier ``k`` (``0 <= k < K``) a layer weight or LayerNorm weight of which is all
    zeros, sorted, each once; ``[]`` for a function without sub-barriers. ``tensors`` maps names
    to arrays (the session's current head)."""
    k_count = kinds.barrier_count(function)
    out: set[int] = set()
    for name, value in tensors.items():
        m = _GATING.match(str(name))
        if m is None:
            continue
        k = int(m.group(1))
        if k >= k_count or k in out:
            continue
        if not np.any(np.asarray(value) != 0):
            out.add(k)
    return sorted(out)
