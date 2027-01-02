"""The worker's bundle reader (FR-016.9; FTDD §3.1, §6.5): safetensors only, practice memory-mapped.

The supervisor has already checked every pushed file's sha256 and size against the push. This
module checks the push against the **bundle manifest** (same name, role and sha256 per file), then
reads:

- the ``heads`` file with ``safetensors.numpy.load_file``; a file holding bfloat16, which numpy
  cannot represent, is read by this module's own strict header reader as ``uint16`` bits (FTDD
  §6.5). Every tensor's dtype, shape and sha256 must equal the manifest's ``tensors[]``;
- the practice activations as a read-only ``np.memmap`` (``tokens x d_model``), and the small
  practice arrays with ``np.load(..., allow_pickle=False, mmap_mode="r")``.

A pickled format is never opened: ``.pt``, ``.pth``, ``.bin``, ``.ckpt``, ``.pkl`` and ``.pickle``
are refused by name before any read, and ``.npy`` is read with ``allow_pickle=False``.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from wsp_worker import kinds

PICKLED_SUFFIXES = (".pt", ".pth", ".bin", ".ckpt", ".pkl", ".pickle")
MAX_HEADER_BYTES = 1 << 20
BITS = {"float16": np.uint16, "bfloat16": np.uint16, "float32": np.uint32, "float64": np.uint64}
_ST = {"F16": "float16", "BF16": "bfloat16", "F32": "float32", "F64": "float64"}
_FLOAT = {"float16": np.float16, "float32": np.float32, "float64": np.float64}
#: Feature 025: the J-Lens bundle kinds (``wsp.models.JLENS_KINDS``; a test pins them equal), read
#: from the worker's kind table (feature 034, IC-1).
LENS_KINDS = kinds.LENS_KINDS
PRACTICE_ROLES = (
    "practice_offsets",
    "practice_positions",
    "practice_labels",
    "practice_validation_mask",
    "practice_truncated_mask",
)
#: ``practice.supplements``' small arrays (revision 2026-11-25, FU-7a C2); with
#: ``supplement_activations`` they are present exactly when the manifest lists a supplement.
SUPPLEMENT_ROLES = (
    "supplement_offsets",
    "supplement_positions",
    "supplement_labels",
    "supplement_truncated_mask",
)
#: Every practice-data file a session must not leave readable (``miwsp_engine.session``).
SUPPLEMENT_FILE_ROLES = ("supplement_activations", *SUPPLEMENT_ROLES)


class BundleError(ValueError):
    def __init__(self, message: str, code: str = "wsp_bundle_invalid") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class WorkerTensor:
    """A tensor as its dtype name and its raw bits (``uint16`` for bf16 and float16)."""

    dtype: str
    bits: np.ndarray

    @property
    def sha256(self) -> str:
        a = np.ascontiguousarray(self.bits).astype(self.bits.dtype.newbyteorder("<"), copy=False)
        return hashlib.sha256(a.reshape(-1).view(np.uint8).data).hexdigest()

    def values(self) -> np.ndarray:
        """float32 for bf16 (exact), the stored float dtype otherwise: what the editor sees."""
        if self.dtype == "bfloat16":
            return (self.bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return self.bits.view(_FLOAT[self.dtype])


@dataclass(frozen=True)
class Supplement:
    """The validation-only supplements: their rows concatenated, and the manifest's entries."""

    activations: np.ndarray
    arrays: dict[str, np.ndarray]
    entries: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class Practice:
    activations: np.ndarray
    arrays: dict[str, np.ndarray]
    #: ``None`` for a bundle without ``practice.supplements``.
    supplement: Supplement | None = None
    #: Feature 025: a ``jlens_layers`` bundle's final residuals (tokens x d_model), else ``None``.
    final: np.ndarray | None = None


@dataclass(frozen=True)
class Bundle:
    manifest: dict[str, Any]
    tensors: dict[str, WorkerTensor]
    practice: Practice

    def editable(self, name: str) -> bool:
        return any(t["name"] == name and t["editable"] for t in self.manifest["tensors"])


#: Tensors the worker never widens whole (production defect 2026-12-22, run wsp_348d81458817): a
#: J-Lens bundle's read-only unembedding (128,256 x 4,096 for an 8B model, 4.2 GB as float64) stays
#: in its stored bits and ``wsp_worker.lens.kl_to_model`` widens one vocabulary slice at a time.
NATIVE_ONLY = frozenset({"unembedding"})


def widened(
    bundle: Bundle, tensors: Mapping[str, WorkerTensor] | None = None
) -> dict[str, np.ndarray]:
    """``tensors`` (default the bundle's) as float64, less the :data:`NATIVE_ONLY` tensors the
    bundle does not let an editor change: the fixed half of every scorer's tensors."""
    source = bundle.tensors if tensors is None else tensors
    return {
        n: t.values().astype(np.float64)
        for n, t in source.items()
        if n not in NATIVE_ONLY or bundle.editable(n)
    }


def refuse_pickled(path: Path) -> None:
    if path.suffix.lower() in PICKLED_SUFFIXES:
        raise BundleError(
            f"{path.name} is a pickled format; the worker reads safetensors and plain .npy only",
            "wsp_bundle_format_refused",
        )


def _header(data: bytes) -> tuple[dict[str, Any], int]:
    if len(data) < 8:
        raise BundleError("a safetensors file is shorter than its header length")
    (n,) = struct.unpack("<Q", data[:8])
    if n > MAX_HEADER_BYTES or 8 + n > len(data):
        raise BundleError(f"safetensors header length {n} is out of bounds")
    try:
        header = json.loads(data[8 : 8 + n].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BundleError(f"safetensors header is not JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise BundleError("safetensors header is not an object")
    header.pop("__metadata__", None)
    return header, 8 + n


def read_heads(path: Path) -> dict[str, WorkerTensor]:
    """Every tensor of a ``heads`` safetensors file, as bits."""
    refuse_pickled(path)
    with path.open("rb") as fh:
        head = fh.read(8)
        if len(head) == 8:
            (n,) = struct.unpack("<Q", head)
            head += fh.read(min(int(n), MAX_HEADER_BYTES + 1))
    header, start = _header(head)
    size = path.stat().st_size
    dtypes: dict[str, str] = {}
    for name, entry in header.items():
        if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
            raise BundleError(f"tensor {name!r} has a malformed header entry")
        if entry["dtype"] not in _ST:
            raise BundleError(f"tensor {name!r} has dtype {entry['dtype']!r}")
        dtypes[name] = _ST[entry["dtype"]]
    if "bfloat16" not in dtypes.values():
        from safetensors.numpy import load_file

        loaded = load_file(str(path))
        return {
            n: WorkerTensor(dtypes[n], np.ascontiguousarray(a).view(BITS[dtypes[n]]))
            for n, a in loaded.items()
        }
    # Production defect 2026-12-22: each tensor is read straight from the file into its one
    # array (no whole-file bytes beside it, no second copy), so the bundle's 1 GB bf16
    # unembedding costs 1 GB while it loads, not 3.
    body = size - start
    out: dict[str, WorkerTensor] = {}
    for name, entry in header.items():
        dtype, shape = dtypes[name], entry["shape"]
        begin, end = entry["data_offsets"]
        count = int(np.prod(shape, dtype=np.int64)) if shape else 1
        width = np.dtype(BITS[dtype]).itemsize
        if not (0 <= begin <= end <= body) or end - begin != count * width:
            raise BundleError(f"tensor {name!r} has data offsets that disagree with its shape")
        bits = np.fromfile(
            path, dtype=np.dtype(BITS[dtype]).newbyteorder("<"), count=count, offset=start + begin
        )
        if bits.dtype != np.dtype(BITS[dtype]):  # a big-endian host: swap once, in place
            bits = bits.byteswap().view(np.dtype(BITS[dtype]))
        out[name] = WorkerTensor(dtype, bits.reshape(shape))
    return out


def load(work: Path, manifest: dict[str, Any], pushed: list[dict[str, Any]]) -> Bundle:
    """The bundle in ``work``, every file and tensor checked against ``manifest``."""
    by_role = {f["role"]: f for f in manifest["files"]}
    pushed_by_name = {f["name"]: f for f in pushed}
    paths: dict[str, Path] = {}
    for role, entry in by_role.items():
        got = pushed_by_name.get(entry["name"])
        if got is None or got["role"] != role or got["sha256"] != entry["sha256"]:
            raise BundleError(f"the pushed files do not carry the manifest's {role} file")
        path = work / entry["name"]
        refuse_pickled(path)
        paths[role] = path
    tensors = read_heads(paths["heads"])
    declared = {t["name"]: t for t in manifest["tensors"]}
    if set(tensors) != set(declared):
        raise BundleError(f"heads holds {sorted(tensors)}, the manifest {sorted(declared)}")
    roles = kinds.ROLES.get(str(manifest.get("bundle_kind")))
    if roles is None:
        raise BundleError(
            f"bundle kind {manifest.get('bundle_kind')!r} is not one this worker reads"
        )
    strays = sorted(n for n in tensors if not kinds.has_role(roles, n))
    if strays:
        raise BundleError(f"tensors {strays} are not roles of a {manifest['bundle_kind']} bundle")
    for name, t in tensors.items():
        d = declared[name]
        if t.dtype != d["dtype"] or list(t.bits.shape) != d["shape"] or t.sha256 != d["sha256"]:
            raise BundleError(f"tensor {name!r} differs from the manifest's dtype, shape or hash")
    p = manifest["practice"]
    dtype = np.dtype({"float16": np.float16, "float32": np.float32}[p["dtype"]]).newbyteorder("<")
    acts_path = paths["practice_activations"]
    tokens, d_model = int(p["tokens"]), int(p["d_model"])
    # Feature 025: a lens bundle's activations hold every layer of identity.layers per token.
    layers = manifest["identity"].get("layers") if manifest["bundle_kind"] in LENS_KINDS else None
    shape: tuple[int, ...] = (tokens, d_model) if layers is None else (tokens, len(layers), d_model)
    if acts_path.stat().st_size != int(np.prod(shape)) * dtype.itemsize:
        raise BundleError("practice activations' size disagrees with the manifest's shape")
    acts = np.memmap(acts_path, dtype=dtype, mode="r", shape=shape)
    arrays = {role: _plain_npy(paths[role], role) for role in PRACTICE_ROLES}
    final = None
    final_path = paths.get("practice_final_residual")
    if final_path is not None:
        if final_path.stat().st_size != tokens * d_model * dtype.itemsize:
            raise BundleError("practice final residuals' size disagrees with tokens x d_model")
        final = np.memmap(final_path, dtype=dtype, mode="r", shape=(tokens, d_model))
    return Bundle(
        manifest,
        tensors,
        Practice(acts, arrays, _supplement(manifest, paths, dtype), final),
    )


def _plain_npy(path: Path, role: str) -> np.ndarray:
    try:
        loaded = np.load(path, allow_pickle=False, mmap_mode="r")
    except (ValueError, OSError, EOFError) as exc:
        raise BundleError(f"{role} is not a plain .npy array", "wsp_bundle_format_refused") from exc
    if not isinstance(loaded, np.ndarray) or loaded.dtype == object:
        # An .npz under a .npy name loads as an NpzFile (review OR1-016-7).
        close = getattr(loaded, "close", None)
        if close is not None:
            close()
        raise BundleError(f"{role} is not a plain .npy array", "wsp_bundle_format_refused")
    return loaded


def _supplement(
    manifest: dict[str, Any], paths: dict[str, Path], dtype: np.dtype[Any]
) -> Supplement | None:
    """``practice.supplements``' files (the import checked every count, digest and parity; this
    re-checks the sizes the reads depend on), or ``None`` when the bundle has none."""
    entries = manifest["practice"].get("supplements") or []
    present = [r for r in SUPPLEMENT_FILE_ROLES if r in paths]
    if not entries:
        if present:
            raise BundleError(f"supplement files {present} without practice.supplements")
        return None
    if len(present) != len(SUPPLEMENT_FILE_ROLES):
        raise BundleError("practice.supplements without all five supplement files")
    rows = sum(int(e["rows"]) for e in entries)
    tokens = sum(int(e["tokens"]) for e in entries)
    d_model = int(manifest["practice"]["d_model"])
    path = paths["supplement_activations"]
    if path.stat().st_size != tokens * d_model * dtype.itemsize:
        raise BundleError("supplement activations' size disagrees with tokens x d_model")
    acts = np.memmap(path, dtype=dtype, mode="r", shape=(tokens, d_model))
    arrays = {role: _plain_npy(paths[role], role) for role in SUPPLEMENT_ROLES}
    offsets = arrays["supplement_offsets"]
    if offsets.shape != (rows + 1,) or int(offsets[-1]) != tokens:
        raise BundleError("supplement_offsets disagree with the supplements' rows and tokens")
    for role in SUPPLEMENT_ROLES[1:]:
        if arrays[role].shape != (rows,):
            raise BundleError(f"{role} has {arrays[role].shape} entries, not ({rows},)")
    return Supplement(acts, arrays, tuple(dict(e) for e in entries))
