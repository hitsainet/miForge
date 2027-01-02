"""Manifest shape checks for the nonlinear kinds (feature 034, FR-034.3; FTDD §6.2).

Each check reads only the manifest (the declared shapes and dtypes; the file entries are held to
them later by ``bundles.check_files``) and returns the first fault, or ``None``. ``d`` is the
activations' width from the manifest (``practice.d_model``), never a constant. A bundle is bounded
by bytes, not by depth or width (REVIEW M7): no count here has a ceiling.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

#: The dtypes a head tensor may carry: weights float32; a ``*.bias`` float32 or float64 (P30).
WEIGHT_DTYPES = frozenset({"float32"})
BIAS_DTYPES = frozenset({"float32", "float64"})
_LAYER = re.compile(r"^layers\.(0|[1-9][0-9]*)\.(norm\.)?(weight|bias)$")


@dataclass(frozen=True)
class ShapeFault:
    tensor: str | None
    message: str


def _entries(tensors: list[dict[str, Any]], prefix: str) -> dict[str, dict[str, Any]]:
    return {t["name"][len(prefix) :]: t for t in tensors if t["name"].startswith(prefix)}


def check_mlp(
    block: dict[str, Any],
    tensors: list[dict[str, Any]],
    d: int,
    *,
    prefix: str = "",
    block_name: str = "mlp_probe",
) -> ShapeFault | None:
    """The MLP rules of FTDD §6.2 over the manifest's ``tensors`` entries (name, shape, dtype,
    editable) under ``prefix`` (``""`` for an MLP probe; ``barrier.<k>.`` for a sub-barrier)."""
    by = _entries(tensors, prefix)
    indices: set[int] = set()
    for name in by:
        m = _LAYER.match(name)
        if m:
            indices.add(int(m.group(1)))
    depth = max(indices) + 1 if indices else 0
    missing = sorted(set(range(depth)) - indices)
    if missing:
        return ShapeFault(
            f"{prefix}layers.{missing[0]}.weight",
            f"Layer indices are contiguous from 0: {prefix}layers.{missing[0]} is missing.",
        )
    if depth < 2:
        return ShapeFault(
            f"{prefix}layers.0.weight",
            (
                "An mlp_probe needs at least one hidden layer and an output layer; a single "
                "layer is a linear_probe."
                if not prefix
                else f"Sub-barrier {prefix[:-1]} needs at least one hidden layer and an output "
                "layer."
            ),
        )
    widths = [int(w) for w in block.get("widths") or []]
    if (
        widths
        != [
            int(by[f"layers.{i}.weight"]["shape"][0])
            for i in range(depth - 1)
            if f"layers.{i}.weight" in by and by[f"layers.{i}.weight"]["shape"]
        ]
        or len(widths) != depth - 1
    ):
        return ShapeFault(
            None,
            f"function.{block_name}.widths {widths} does not match the hidden layers carried "
            f"under '{prefix}' ({depth - 1} of them).",
        )
    previous = d
    for i in range(depth):
        w_name, b_name = f"layers.{i}.weight", f"layers.{i}.bias"
        for name in (w_name, b_name):
            if name not in by:
                return ShapeFault(f"{prefix}{name}", f"{prefix}{name} is missing.")
        out = widths[i] if i < depth - 1 else 1
        w, b = by[w_name], by[b_name]
        if list(w["shape"]) != [out, previous]:
            return ShapeFault(
                f"{prefix}{w_name}",
                f"{prefix}{w_name} is {list(w['shape'])}; the chain needs [{out}, {previous}].",
            )
        if list(b["shape"]) != [out]:
            return ShapeFault(
                f"{prefix}{b_name}", f"{prefix}{b_name} is {list(b['shape'])}; needs [{out}]."
            )
        if w["dtype"] not in WEIGHT_DTYPES:
            return ShapeFault(f"{prefix}{w_name}", f"{prefix}{w_name} is not float32.")
        if b["dtype"] not in BIAS_DTYPES:
            return ShapeFault(f"{prefix}{b_name}", f"{prefix}{b_name} is not float32 or float64.")
        previous = out
    norm = block.get("norm", "none")
    for i in range(depth):
        for part in ("weight", "bias"):
            name = f"layers.{i}.norm.{part}"
            present = name in by
            if i == depth - 1 and present:
                return ShapeFault(
                    f"{prefix}{name}", f"The output layer carries no norm: {prefix}{name}."
                )
            if i == depth - 1:
                continue
            if norm == "layernorm" and not present:
                return ShapeFault(
                    f"{prefix}{name}", f"norm layernorm needs {prefix}{name} on hidden layer {i}."
                )
            if norm != "layernorm" and present:
                return ShapeFault(f"{prefix}{name}", f"norm {norm} carries no {prefix}{name}.")
            if present and list(by[name]["shape"]) != [widths[i]]:
                return ShapeFault(
                    f"{prefix}{name}",
                    f"{prefix}{name} is {list(by[name]['shape'])}; needs [{widths[i]}].",
                )
    if not prefix:
        mean, std = by.get("mean"), by.get("std")
        if (mean is None) != (std is None):
            return ShapeFault(
                "mean" if mean is None else "std", "mean and std come together or not at all."
            )
        for name in ("mean", "std"):
            t = by.get(name)
            if t is not None and list(t["shape"]) != [d]:
                return ShapeFault(name, f"{name} is {list(t['shape'])}; needs [{d}].")
        q = by.get("attention_query")
        attention = block.get("rule") == "attention"
        if attention and q is None:
            return ShapeFault("attention_query", "The attention rule needs attention_query.")
        if not attention and q is not None:
            return ShapeFault("attention_query", "attention_query belongs to the attention rule.")
        if q is not None and list(q["shape"]) != [d]:
            return ShapeFault(
                "attention_query", f"attention_query is {list(q['shape'])}; needs [{d}]."
            )
    return None


_BARRIER_INDEX = re.compile(r"^barrier\.(0|[1-9][0-9]*)\.")


def check_barrier(
    block: dict[str, Any], tensors: list[dict[str, Any]], d: int
) -> ShapeFault | None:
    """The barrier rules of FTDD 6.2 (034-B, FR-034.20): sub-barriers ``barrier.<k>.`` contiguous
    from 0 to K-1 with K = ``len(block["barriers"])`` (K >= 1, no ceiling, D22), each an MLP by
    :func:`check_mlp` with the block's ONE ``widths``/``norm`` (so every sub-barrier has the same
    shape); one shared ``mean``/``std`` of width ``d`` (both or neither; a per-barrier
    standardisation has no role and is refused by the role check first); ``kappa`` finite and > 0,
    ``delta`` finite, ``merge`` known, ``score`` ``max_violation``."""
    k_count = len(block.get("barriers") or [])
    if k_count < 1:
        return ShapeFault(None, "A barrier_probe needs at least one sub-barrier (barriers >= 1).")
    carried: set[int] = set()
    for t in tensors:
        m = _BARRIER_INDEX.match(t["name"])
        if m is not None:
            carried.add(int(m.group(1)))
    extra = sorted(carried - set(range(k_count)))
    if extra:
        return ShapeFault(
            f"barrier.{extra[0]}.layers.0.weight",
            f"The function names {k_count} sub-barriers (0 to {k_count - 1}); barrier.{extra[0]} "
            "is not one of them.",
        )
    for k in range(k_count):
        if k not in carried:
            return ShapeFault(
                f"barrier.{k}.layers.0.weight",
                f"Sub-barrier indices are contiguous from 0: barrier.{k} is missing.",
            )
        fault = check_mlp(block, tensors, d, prefix=f"barrier.{k}.", block_name="barrier")
        if fault is not None:
            return fault
    by = {t["name"]: t for t in tensors}
    mean, std = by.get("mean"), by.get("std")
    if (mean is None) != (std is None):
        return ShapeFault(
            "mean" if mean is None else "std", "mean and std come together or not at all."
        )
    for name in ("mean", "std"):
        entry = by.get(name)
        if entry is not None and list(entry["shape"]) != [d]:
            return ShapeFault(name, f"{name} is {list(entry['shape'])}; needs [{d}].")
    kappa, delta = block.get("kappa"), block.get("delta")
    if not isinstance(kappa, (int, float)) or not math.isfinite(kappa) or kappa <= 0:
        return ShapeFault(None, f"function.barrier.kappa must be finite and > 0, got {kappa!r}.")
    if not isinstance(delta, (int, float)) or not math.isfinite(delta):
        return ShapeFault(None, f"function.barrier.delta must be finite, got {delta!r}.")
    if block.get("merge") != "lse":  # D50b (operator, 2026-12-28; review 034-B): lse only
        return ShapeFault(None, f"function.barrier.merge {block.get('merge')!r} is not lse.")
    if block.get("score") != "max_violation":
        return ShapeFault(None, "function.barrier.score is max_violation.")
    return None


#: Function kind -> its shape check (034 IC-1). A kind absent here has no shape rules beyond the
#: role and editable checks.
CHECKS = {
    "mlp_probe/v1": lambda m: check_mlp(
        m["function"].get("mlp_probe") or {}, m["tensors"], int(m["practice"]["d_model"])
    ),
    "barrier_probe/v1": lambda m: check_barrier(
        m["function"].get("barrier") or {}, m["tensors"], int(m["practice"]["d_model"])
    ),
}


def check(manifest: dict[str, Any]) -> ShapeFault | None:
    """The kind's shape check for ``manifest`` (``None`` for kinds without one)."""
    fn = CHECKS.get(str(manifest["function"]["kind"]))
    return None if fn is None else fn(manifest)
