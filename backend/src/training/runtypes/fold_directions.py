"""The directions a fold writes, recomputed from the base and the verified lens (feature 026,
D-026-F2, finding F2).

A served profile carries each direction's token ``ids`` and its ``direction_basis``, never the
vectors. Each basis is recomputed from its own source, by the rule the inference server applies:

* ``unembedding_row_mean_unit``: ``u / |u|`` with ``u`` the mean of the base's output-embedding rows
  over the token's ids (``lm_head.weight``, or the input embedding when the head is tied);
* ``jacobian_pullback``: ``J^T u / |J^T u|`` with ``J`` the lens matrix of the profile's layer,
  read from the lens file :func:`training.runtypes.fold_lens.fetch_lens` verified by SHA-256.

Fail-closed by ``fold_directions_unavailable``: an unknown basis, a token with no ids, an id past
the vocabulary, a pull-back over more than one layer (each layer has its own direction, and one
fold carries one direction set: recorded debt), a lens without the layer's matrix.

The control fold's directions (FR-026.8) are the record's size-matched random control: ``k``
Gaussian directions from the record's ``seed``, orthonormalised.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from core.errors import refuse
from training.runtypes.fold import DIRECTIONS_UNAVAILABLE, unit_directions

BASES: tuple[str, ...] = ("unembedding_row_mean_unit", "jacobian_pullback")


def _unavailable(message: str, **details: Any) -> Exception:
    return refuse(DIRECTIONS_UNAVAILABLE, message, **details)


def output_embedding(base: Mapping[str, Any]) -> np.ndarray:
    """The base's output-embedding matrix (``vocab x d``) in float64."""
    for name in sorted(base):
        if name == "lm_head.weight" or name.endswith(".lm_head.weight"):
            return np.asarray(base[name].values64())
    for name in sorted(base):
        if name.endswith("embed_tokens.weight"):
            return np.asarray(base[name].values64())
    raise _unavailable("The base has no output embedding to recompute a direction from.")


def _token_ids(token: Mapping[str, Any], vocab: int) -> list[int]:
    ids = token.get("ids")
    if not isinstance(ids, Sequence) or isinstance(ids, str) or not ids:
        raise _unavailable("A profile token carries no ids.", token=token.get("token"))
    out = [int(i) for i in ids]
    if any(i < 0 or i >= vocab for i in out):
        raise _unavailable(
            "A profile token's id is outside the base's vocabulary.",
            token=token.get("token"),
            vocab=vocab,
        )
    return out


def load_lens_matrices(path: Path) -> dict[int, np.ndarray]:
    """``{layer: J}`` from a lens file: the wrapped ``{"J": {layer: T}}`` or the loose layout.
    Loaded ``weights_only`` (nothing in the file runs)."""
    import torch

    payload = torch.load(str(path), weights_only=True, map_location="cpu")
    if not isinstance(payload, Mapping):
        raise _unavailable("The lens file is not a mapping of layer matrices.")
    inner = payload.get("J") if "J" in payload else payload
    if not isinstance(inner, Mapping):
        raise _unavailable("The lens file's J block is not a mapping of layer matrices.")
    out: dict[int, np.ndarray] = {}
    for key, value in inner.items():
        try:
            layer = int(key)
        except (TypeError, ValueError):
            continue
        out[layer] = value.detach().to(torch.float64).numpy()
    return out


def directions_for(
    profile: Mapping[str, Any],
    base: Mapping[str, Any],
    *,
    layers: Sequence[int],
    lens_path: Path | None,
    orthonormal: bool,
    lens_matrices: Mapping[int, np.ndarray] | None = None,
) -> np.ndarray:
    """The ``d x r`` directions, one column per profile token, in the profile's order."""
    basis = profile.get("direction_basis")
    if basis not in BASES:
        raise _unavailable(f"Direction basis {basis!r} is not recomputed.", basis=basis)
    tokens = profile.get("tokens")
    if not isinstance(tokens, Sequence) or not tokens:
        raise _unavailable("The profile names no tokens.")
    emb = output_embedding(base)
    vectors: list[np.ndarray] = []
    jac: np.ndarray | None = None
    if basis == "jacobian_pullback":
        if len(layers) != 1:
            raise _unavailable(
                "A pull-back direction differs per layer; a fold over more than one layer is not "
                "built yet.",
                layers=list(layers),
            )
        matrices = (
            lens_matrices
            if lens_matrices is not None
            else (load_lens_matrices(lens_path) if lens_path is not None else {})
        )
        jac = matrices.get(int(layers[0])) if matrices else None
        if jac is None:
            raise _unavailable("The lens has no matrix for the profile's layer.", layer=layers[0])
    for token in tokens:
        if not isinstance(token, Mapping):
            raise _unavailable("A profile token is not an object.")
        u = emb[_token_ids(token, emb.shape[0])].mean(axis=0)
        v = jac.T @ u if jac is not None else u
        norm = float(np.linalg.norm(v))
        if norm == 0.0:
            raise _unavailable("A direction is zero.", token=token.get("token"))
        vectors.append(v / norm)
    if orthonormal:
        try:
            return unit_directions(vectors)
        except ValueError as exc:
            raise _unavailable("The profile's directions are linearly dependent.") from exc
    return np.stack(vectors, axis=1)


def control_directions(d: int, record: Mapping[str, Any], *, orthonormal: bool) -> np.ndarray:
    """The record's size-matched random-direction control: ``k`` directions from ``seed``."""
    control = record.get("control")
    if not isinstance(control, Mapping):
        raise _unavailable("The intervention record carries no control.")
    k = int(control["k"])
    seed = control["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        seed = int.from_bytes(hashlib.sha256(str(seed).encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    raw = [rng.standard_normal(d) for _ in range(k)]
    if orthonormal:
        return unit_directions(raw)
    return np.stack([v / np.linalg.norm(v) for v in raw], axis=1)
