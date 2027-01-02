"""Barrier probe facts (feature 034-B; FPRD FR-034.21, FR-034.25; FTDD 6.6, 6.8; FTID 3.5).

The sign convention is miWorkbench 070's and miServer 056's (D23): ``b_k >= delta`` is safe, B < 0
is violated, and a row's score is ``s = max_t(-B(h_t))``. A row **fires** iff ``s > 0``: B = 0 does
not fire, the next float32 below zero does (070's ``b-zero-exact`` and
``b-next-float32-below-zero`` cases). Every bar on a barrier-valued head is this structural bar,
never a re-cut one.

``disabled_barriers`` is G-B2's check: an edit may not make a sub-barrier's output constant
(whatever the direction), so a candidate in which any layer weight, or any LayerNorm weight, of a
sub-barrier is entirely zero is refused before anything is scored. It is pure (IC-7): a manifest
and tensors in, indices out; :func:`refuse_disabled` is the one function every intake site calls
(IC-3).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np

from core.errors import refuse
from wsp.weight_ops.tensor import Tensor

#: The smallest positive float32: ``score >= STRUCTURAL_THRESHOLD`` iff ``score > 0`` for a float32
#: score. The threshold every barrier-valued head's bar must carry (source ``structural``).
STRUCTURAL_THRESHOLD: float = float(np.nextafter(np.float32(0), np.float32(1)))
#: The bar source of a barrier-valued head.
STRUCTURAL = "structural"
#: The weights whose all-zero value makes a sub-barrier's output constant (a layer's weight, or a
#: LayerNorm's scale): ``barrier.<k>.layers.<i>.weight`` and ``barrier.<k>.layers.<i>.norm.weight``.
_GATING = re.compile(r"^barrier\.(0|[1-9][0-9]*)\.layers\.(0|[1-9][0-9]*)\.(norm\.)?weight$")


def fired(scores: np.ndarray) -> np.ndarray:
    """Which rows fire at the structural bar: ``s > 0`` (B < 0 at some token)."""
    return np.asarray(scores) > 0


def barrier_count(manifest: Mapping[str, Any]) -> int:
    """K, the number of sub-barriers the manifest's function block names."""
    block = (manifest.get("function") or {}).get("barrier") or {}
    return len(block.get("barriers") or [])


def disabled_barriers(manifest: Mapping[str, Any], tensors: Mapping[str, Tensor]) -> list[int]:
    """Every sub-barrier ``k`` whose output no longer depends on the activations: some
    ``barrier.<k>.layers.<i>.weight`` or ``barrier.<k>.layers.<i>.norm.weight`` is all zeros.
    ``tensors`` is the candidate's full head (the bundle's tensors with the patch applied).
    Sorted, each index once; ``[]`` for a kind without sub-barriers."""
    k_count = barrier_count(manifest)
    out: set[int] = set()
    for name, tensor in tensors.items():
        m = _GATING.match(name)
        if m is None:
            continue
        k = int(m.group(1))
        if k >= k_count or k in out:
            continue
        if not np.any(tensor.values64() != 0):
            out.add(k)
    return sorted(out)


def refuse_disabled(manifest: Mapping[str, Any], tensors: Mapping[str, Tensor]) -> None:
    """G-B2 (FR-034.25): refuse ``wsp_barrier_disabled`` naming every disabled sub-barrier."""
    disabled = disabled_barriers(manifest, tensors)
    if disabled:
        raise refuse(
            "wsp_barrier_disabled",
            "The candidate disables sub-barrier(s) "
            f"{', '.join(str(k) for k in disabled)}: a layer weight or LayerNorm weight is all "
            "zeros, so that barrier's output no longer depends on the activations. A barrier "
            "repair may not switch a sub-barrier off; nothing was scored.",
            barriers=disabled,
        )
