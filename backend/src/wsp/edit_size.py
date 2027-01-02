"""FR-016.58 (WR-49, D34): edit size and location in every verdict.

Per candidate and per control: L0 (``changed_entries``), the absolute ``l2_delta``, the RELATIVE
norm ``||delta||_2 / ||theta_0||_2`` over the tensors the edit touches (theta_0 is the PARENT's
values of those tensors, never the candidate's), the tensors touched with each one's class, the
changed row indices of a two-dimensional tensor, and ``token_rows``: the token ids of changed
embedding or unembedding rows (phase 5; a probe bundle has none and records ``[]``).

The class of a tensor comes from its bundle's function kind (:data:`CLASS_BY_KIND`): a
``linear_probe/v1`` bundle's tensors are ``output`` (the probe's own score is the output); an MLP
head's last layer, and each barrier sub-head's last layer, is ``output`` and every other tensor
``internal``; a kind absent from the table is ``internal``. ``both`` is the run's summary class
when it touches both. (034-B, 2026-12-28: the old read of a per-tensor ``role`` is gone; the
bundle schema's ``TensorEntry`` is closed and has no ``role``, so it never matched.)
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from wsp.weight_ops.tensor import Tensor

CLASSES = ("output", "internal")
#: At most this many row indices are recorded per tensor (the count is always recorded).
MAX_ROWS = 64


_LAYER = re.compile(r"^layers\.(0|[1-9][0-9]*)\.")


def _mlp_class(manifest: Mapping[str, Any], name: str) -> str:
    """Feature 034 (FTDD §12): an MLP head's last layer is its output; every other tensor (hidden
    layers, their norms, the attention query) is internal."""
    depth = [
        int(m.group(1))
        for t in manifest.get("tensors") or []
        if (m := _LAYER.match(str(t.get("name", ""))))
    ]
    m = _LAYER.match(name)
    return "output" if m and depth and int(m.group(1)) == max(depth) else "internal"


_BARRIER_LAYER = re.compile(r"^barrier\.(0|[1-9][0-9]*)\.layers\.(0|[1-9][0-9]*)\.")


def _barrier_class(manifest: Mapping[str, Any], name: str) -> str:
    """Feature 034-B: each sub-barrier's last layer is an output (B is composed from the K
    sub-barrier outputs); the shared ``mean`` and ``std``, the hidden layers and their norms are
    internal. The last layer is read per sub-barrier from the manifest's tensor names."""
    m = _BARRIER_LAYER.match(name)
    if m is None:
        return "internal"
    depth = [
        int(x.group(2))
        for t in manifest.get("tensors") or []
        if (x := _BARRIER_LAYER.match(str(t.get("name", "")))) and x.group(1) == m.group(1)
    ]
    return "output" if depth and int(m.group(2)) == max(depth) else "internal"


#: Function kind -> the class of one of its tensors (034 IC-1: the kind table, never a branch on
#: a kind name). A kind absent here is ``internal``.
CLASS_BY_KIND: dict[str, Callable[[Mapping[str, Any], str], str]] = {
    "linear_probe/v1": lambda _manifest, _name: "output",
    "mlp_probe/v1": _mlp_class,
    "barrier_probe/v1": _barrier_class,
}


def tensor_class(manifest: Mapping[str, Any], name: str) -> str:
    """``output`` or ``internal`` for ``name`` in ``manifest``'s bundle, by its function kind."""
    rule = CLASS_BY_KIND.get(str((manifest.get("function") or {}).get("kind")))
    return "internal" if rule is None else rule(manifest, name)


def size(
    base: Mapping[str, Tensor], after: Mapping[str, Tensor], manifest: Mapping[str, Any]
) -> dict[str, Any]:
    """The edit-size fields (``relative_l2``, ``tensors``, ``token_rows``, ``class``) of the
    edit that turns ``base`` into ``after`` (``after`` holds only the tensors the edit wrote)."""
    squares: list[float] = []
    parent: list[float] = []
    tensors: list[dict[str, Any]] = []
    for name in sorted(after):
        if name not in base:
            continue
        b = base[name].values64()
        a = after[name].values64()
        delta = a - b
        changed = delta != 0
        count = int(np.count_nonzero(changed))
        if count == 0:
            continue
        squares.append(float(np.sum(delta * delta)))
        parent.append(float(np.sum(b * b)))
        rows: list[int] = []
        if b.ndim == 2:
            rows = [int(i) for i in np.flatnonzero(changed.any(axis=1))]
        tensors.append(
            {
                "name": name,
                "class": tensor_class(manifest, name),
                "changed_entries": count,
                "rows": rows[:MAX_ROWS],
                "rows_changed": len(rows),
            }
        )
    norm = math.sqrt(math.fsum(parent))
    l2 = math.sqrt(math.fsum(squares))
    classes = {t["class"] for t in tensors}
    return {
        "relative_l2": (l2 / norm) if norm > 0 else None,
        "tensors": tensors,
        "class": "both" if len(classes) > 1 else (next(iter(classes)) if classes else None),
        "token_rows": [],
    }
