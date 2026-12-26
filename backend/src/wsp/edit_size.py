"""FR-016.58 (WR-49, D34): edit size and location in every verdict.

Per candidate and per control: L0 (``changed_entries``), the absolute ``l2_delta``, the RELATIVE
norm ``||delta||_2 / ||theta_0||_2`` over the tensors the edit touches (theta_0 is the PARENT's
values of those tensors, never the candidate's), the tensors touched with each one's class, the
changed row indices of a two-dimensional tensor, and ``token_rows``: the token ids of changed
embedding or unembedding rows (phase 5; a probe bundle has none and records ``[]``).

The class of a tensor: the bundle manifest's ``role`` for it when the manifest declares one
(``output`` or ``internal``); otherwise a ``linear_probe/v1`` bundle's tensors are ``output`` (the
probe's own score is the output). ``both`` is the run's summary class when it touches both.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from wsp.weight_ops.tensor import Tensor

CLASSES = ("output", "internal")
#: At most this many row indices are recorded per tensor (the count is always recorded).
MAX_ROWS = 64


def tensor_class(manifest: Mapping[str, Any], name: str) -> str:
    for entry in manifest.get("tensors") or []:
        if entry.get("name") == name and entry.get("role") in CLASSES:
            return str(entry["role"])
    kind = (manifest.get("function") or {}).get("kind")
    return "output" if kind == "linear_probe/v1" else "internal"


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
