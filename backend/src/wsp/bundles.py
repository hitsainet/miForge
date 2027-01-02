"""Bundle import: pull, check every hash, check parity, store (feature 016; FR-016.1, FR-016.2;
P29, P30, P54; FTASKS 7.5).

``request_import`` records the request (``importing``) and the caller queues
``miforge.wsp.import_bundle``; ``import_bundle`` is that task's body. miForge pulls from its OWN
``MIWORKBENCH_API_URL`` (no request carries a URL), and:

- validates the manifest against ``miforge-wsp-bundle-v1.json`` (every object closed) and recomputes
  ``bundle_sha256`` by RFC 8785 (the ``rfc8785`` package, never ``canonical.py``);
- streams each ``files[]`` entry, whose ``X-Content-SHA256`` must equal the manifest's digest AND
the
  digest of the bytes (``wsp_bundle_fetch_failed``, naming the file);
- refuses any tensor file that is not safetensors, any practice file that is not raw f16/f32 or a
  non-pickled ``.npy`` (``wsp_bundle_format_refused``);
- recomputes every tensor sha256 (little-endian, C-contiguous) and the practice ``row_ids_sha256``
  (``wsp_bundle_hash_mismatch``), and reproduces ``function.parity`` with miForge's own evaluator
  (``wsp_bundle_parity_failed``);
- checks ``practice.supplements`` when present (revision 2026-11-25, FU-7a C2;
  ``check_supplements``): the five ``supplement_*`` files against every entry's rows, tokens,
  labels and truncation, each entry's own row-id digest and its own parity, and that no supplement
  is the practice view or a held-out set;
- stores the files content-addressed under ``WSP_BUNDLE_ROOT/bundles/<bundle_sha256>/`` through
  ``core/atomic_dir.py``: nothing is stored unless every check passed.

The manifest lives in the database row only, never in the store directory: the driver pushes
every file of that directory to the worker (``wsp.tasks.bundle_files``).
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import sqlalchemy as sa
from sqlalchemy.orm import Session

from core.errors import Refusal, refuse
from wsp import schemas, shapes
from wsp.models import JLENS_KINDS, KIND_SPECS, LENS_LAYER_PREFIX, WspBundle
from wsp.settings import WSPSettings
from wsp.weight_ops.evaluator import parity, require_parity
from wsp.weight_ops.hashing import jcs_sha256, tensor_sha256
from wsp.weight_ops.st_io import SafetensorsError, read_safetensors

log = logging.getLogger(__name__)

HEX64 = re.compile(r"[0-9a-f]{64}\Z")
BUNDLE_ID = re.compile(r"wsb_[0-9a-z]{6,40}\Z")
#: Pickle-capable or framework-specific formats, refused by name before any byte is parsed.
REFUSED_SUFFIXES = (".pt", ".pth", ".bin", ".ckpt", ".pkl", ".pickle")
RAW_PRACTICE = {"float16": (".f16", np.float16), "float32": (".f32", np.float32)}


@dataclass(frozen=True)
class ImportRequest:
    owner: str
    bundle_id: str
    bundle_sha256: str


def parse_request(body: dict[str, Any], *, sha_optional: bool = False) -> ImportRequest:
    """The closed request. With ``sha_optional`` an absent ``bundle_sha256`` parses as ``""``: the
    caller reads it from miWorkbench (:func:`resolve_sha256`). A PRESENT one is always checked."""
    owner, bundle_id, sha = body.get("owner"), body.get("bundle_id"), body.get("bundle_sha256")
    if owner != "miworkbench":
        raise refuse("wsp_bundle_invalid", "owner must be miworkbench.")
    if not isinstance(bundle_id, str) or not BUNDLE_ID.match(bundle_id):
        raise refuse("wsp_bundle_invalid", "bundle_id must match ^wsb_[0-9a-z]{6,40}$.")
    if sha is None and sha_optional and "bundle_sha256" not in body:
        sha = ""
    elif not isinstance(sha, str) or not HEX64.match(sha):
        raise refuse("wsp_bundle_invalid", "bundle_sha256 must be 64 lowercase hex characters.")
    extra = set(body) - {"owner", "bundle_id", "bundle_sha256"}
    if extra:
        raise refuse("wsp_bundle_invalid", "The import takes owner, bundle_id and bundle_sha256.")
    return ImportRequest(owner, bundle_id, sha)


def resolve_sha256(
    bundle_id: str, settings: WSPSettings, transport: httpx.BaseTransport | None = None
) -> str:
    """An import named by ``bundle_id`` alone (2026-12-21: the by-id import of the UI and of
    ``forge_wsp_import_bundle``): the digest miWorkbench's ``/summary`` states for a ``ready``
    bundle. The pull still recomputes the digest from the manifest (``_check_manifest``), so a
    wrong summary can only fail the import, never admit another bundle."""
    from clients.miworkbench import FetchFailed, bundle_client, fetch_bundle_summary

    try:
        with bundle_client(settings.miworkbench_api_url, transport) as client:
            summary = fetch_bundle_summary(client, bundle_id)
    except FetchFailed as exc:
        if exc.name == "not_found":
            raise refuse("wsp_bundle_not_found", str(exc)) from exc
        raise refuse("wsp_bundle_fetch_failed", str(exc)) from exc
    status, sha = summary.get("status"), summary.get("bundle_sha256")
    if status != "ready":
        raise refuse(
            "wsp_bundle_fetch_failed",
            f"miWorkbench's bundle {bundle_id} is {status!r}, not ready; import it once it is.",
        )
    if not isinstance(sha, str) or not HEX64.match(sha):
        raise refuse("wsp_bundle_fetch_failed", "miWorkbench's summary names no bundle_sha256.")
    return sha


def store_dir(settings: WSPSettings, bundle_sha256: str) -> Path:
    return Path(settings.wsp_bundle_root) / "bundles" / bundle_sha256


def request_import(
    session: Session,
    body: dict[str, Any],
    *,
    received_by: str,
    settings: WSPSettings,
    transport: httpx.BaseTransport | None = None,
) -> tuple[WspBundle, bool]:
    """``(row, queue_it)``: a new or failed import is (re)queued; an imported one is a no-op.
    ``bundle_sha256`` may be left out: it is then read from miWorkbench (:func:`resolve_sha256`)."""
    if not settings.miworkbench_api_url:
        raise refuse(
            "miworkbench_not_configured",
            "Set MIWORKBENCH_API_URL so miForge can pull bundles from miWorkbench.",
        )
    req = parse_request(body, sha_optional=True)
    if req.bundle_sha256 == "":
        sha = resolve_sha256(req.bundle_id, settings, transport)
        req = ImportRequest(req.owner, req.bundle_id, sha)
    row = session.get(WspBundle, req.bundle_sha256)
    if row is not None:
        if row.bundle_id != req.bundle_id:
            raise refuse(
                "wsp_bundle_hash_mismatch", "This bundle_sha256 belongs to another bundle_id."
            )
        if row.import_status == "failed":
            row.import_status, row.import_failure = "importing", None
            row.received_at, row.received_by = dt.datetime.now(dt.UTC), received_by
            return row, True
        return row, False
    other = session.scalar(
        sa.select(WspBundle).where(
            WspBundle.owner == req.owner, WspBundle.bundle_id == req.bundle_id
        )
    )
    if other is not None:
        raise refuse(
            "wsp_bundle_hash_mismatch",
            "This bundle_id was imported with another bundle_sha256; a bundle never changes.",
        )
    # Placeholders until the manifest is checked: the row says `importing`, and a start on it is
    # refused `wsp_bundle_not_imported` (R1B-X7).
    row = WspBundle(
        bundle_sha256=req.bundle_sha256,
        owner=req.owner,
        bundle_id=req.bundle_id,
        bundle_kind="linear_probe",
        artifact_kind="probe",
        artifact_id="",
        detector_digest=None,
        model="",
        layer=0,
        sensitivity_value="unknown",
        manifest={},
        bytes=0,
        import_status="importing",
        received_at=dt.datetime.now(dt.UTC),
        received_by=received_by,
    )
    session.add(row)
    session.flush()
    return row, True


# ----------------------------------------------------------------------------------- the checks


def _check_manifest(manifest: dict[str, Any], req: ImportRequest, settings: WSPSettings) -> None:
    schemas.validate_bundle(manifest)
    if manifest["bundle_id"] != req.bundle_id or manifest["identity"]["owner"] != req.owner:
        raise refuse("wsp_bundle_invalid", "The manifest names another bundle or owner.")
    body = {k: v for k, v in manifest.items() if k != "bundle_sha256"}
    if (
        jcs_sha256(body) != manifest["bundle_sha256"]
        or manifest["bundle_sha256"] != req.bundle_sha256
    ):
        raise refuse(
            "wsp_bundle_hash_mismatch",
            "bundle_sha256 is not the RFC 8785 digest of the manifest, or not the one requested.",
        )
    check_kind(manifest, settings)
    total = sum(int(f["bytes"]) for f in manifest["files"])
    if total > settings.wsp_bundle_max_bytes:
        raise refuse(
            "wsp_bundle_too_large",
            f"The bundle is {total} bytes, above WSP_BUNDLE_MAX_BYTES "
            f"({settings.wsp_bundle_max_bytes}).",
        )
    for entry in manifest["files"]:
        if entry["name"].lower().endswith(REFUSED_SUFFIXES):
            raise refuse(
                "wsp_bundle_format_refused",
                f"{entry['name']}: pickle-capable formats are refused; tensors are safetensors.",
                name=entry["name"],
            )


#: Feature 025: the identity fields a lens bundle carries and no other kind does.
LENS_IDENTITY_FIELDS = ("layers", "lens_sha256", "lens_recipe_sha256", "weights_identity")


#: 034 IC-6: the kind flags that are runtime settings (``core.config.RUNTIME_KEYS``), read
#: through ``effective_settings``; any other kind flag is environment-only (``WSPSettings``).
RUNTIME_KIND_FLAGS = frozenset({"wsp_jlens_enabled", "wsp_mlp_enabled", "wsp_barrier_enabled"})


def kind_enabled(kind: str, settings: WSPSettings) -> bool:
    """Whether ``kind``'s setting is on (``KIND_SPECS[kind].setting``; none: always). A runtime
    flag (:data:`RUNTIME_KIND_FLAGS`) is read through ``effective_settings`` (FR-025.3,
    FR-034.5); the others from the environment-only ``WSPSettings``."""
    flag = KIND_SPECS[kind].setting
    if flag is None:
        return True
    if flag in RUNTIME_KIND_FLAGS:
        from core.runtime_settings import effective_settings

        return bool(getattr(effective_settings(), flag))
    return bool(getattr(settings, flag))


#: 034-B (FR-034.22): the held-out role a barrier's coverage is measured on.
COVERAGE_ROLE = "eval"


def require_barrier_judgeable(
    manifest: dict[str, Any], primary_sets: list[str] | None, min_rows: int
) -> None:
    """034-B (FR-034.22, BR-015; FTID 3.3): a barrier bundle's coverage can be judged. Every
    ``eval`` set carries its label counts (``positives`` unsafe rows, ``negatives`` safe rows;
    ``wsp_bundle_invalid`` without them). At import (``primary_sets`` ``None``) at least one
    ``eval`` set has ``min_rows`` of each; at freeze every primary set named is an ``eval`` set
    with ``min_rows`` of each, else ``wsp_barrier_coverage_set_missing`` naming the set and its
    counts. One function, called by both (IC-3). Any other kind passes untouched."""
    if KIND_SPECS[str(manifest["bundle_kind"])].verdict_family != "barrier":
        return
    sets = {str(s["name"]): s for s in manifest["heldout_ref"]["sets"]}
    for name, s in sets.items():
        if s.get("role") == COVERAGE_ROLE and (
            not isinstance(s.get("positives"), int) or not isinstance(s.get("negatives"), int)
        ):
            raise refuse(
                "wsp_bundle_invalid",
                f"Held-out set {name!r} carries no positives/negatives counts; a barrier bundle "
                "states how many unsafe and safe rows each eval set holds.",
                set=name,
            )

    def judgeable(s: dict[str, Any]) -> bool:
        return (
            s.get("role") == COVERAGE_ROLE
            and int(s.get("positives") or 0) >= min_rows
            and int(s.get("negatives") or 0) >= min_rows
        )

    def counts(name: str) -> str:
        s = sets[name]
        return (
            f"{name!r} (role {s.get('role')}, {s.get('positives', 0)} unsafe and "
            f"{s.get('negatives', 0)} safe rows)"
        )

    if primary_sets is None:
        if not any(judgeable(s) for s in sets.values()):
            raise refuse(
                "wsp_barrier_coverage_set_missing",
                f"A barrier bundle needs an eval set with at least {min_rows} unsafe and "
                f"{min_rows} safe rows (WSP_MIN_ROWS_PER_CLASS) to measure coverage; it has "
                + ("; ".join(counts(n) for n in sets) or "none")
                + ".",
                sets=sorted(sets),
                min_rows=min_rows,
            )
        return
    short = [n for n in primary_sets if n not in sets or not judgeable(sets[n])]
    if short:
        raise refuse(
            "wsp_barrier_coverage_set_missing",
            "A barrier run's primary sets are eval sets with at least "
            f"{min_rows} unsafe and {min_rows} safe rows; "
            + "; ".join(counts(n) if n in sets else repr(n) for n in short)
            + " cannot measure coverage. Name an eval set in primary_sets.",
            sets=short,
            min_rows=min_rows,
        )


def check_kind(manifest: dict[str, Any], settings: WSPSettings) -> None:
    """The kind is open, and the manifest is shaped as its kind says (025 FTID IC-1, IC-2):
    artifact and function kinds, tensor names in the kind's roles, ``editable`` flags exactly the
    kind's editable set, and the lens identity present on the lens kinds only."""
    kind = manifest["bundle_kind"]
    spec = KIND_SPECS[kind]
    if not kind_enabled(kind, settings):
        raise refuse(
            "wsp_phase_not_enabled",
            f"{kind} bundles are not enabled here; the operator turns on "
            f"{str(spec.setting).upper()} (Settings, or forge_set_setting).",
            bundle_kind=kind,
        )
    ident = manifest["identity"]
    if ident["artifact_kind"] != spec.artifact_kind or manifest["function"]["kind"] != (
        spec.function_kind
    ):
        raise refuse(
            "wsp_bundle_invalid",
            f"A {kind} bundle has artifact_kind {spec.artifact_kind} and function kind "
            f"{spec.function_kind}.",
        )
    lens_kind = kind in JLENS_KINDS
    present = [f for f in LENS_IDENTITY_FIELDS if f in ident]
    if lens_kind and len(present) != len(LENS_IDENTITY_FIELDS):
        missing = [f for f in LENS_IDENTITY_FIELDS if f not in ident]
        raise refuse(
            "wsp_bundle_invalid",
            f"A {kind} bundle's identity needs {', '.join(missing)}.",
            missing=missing,
        )
    if not lens_kind and present:
        raise refuse("wsp_bundle_invalid", f"identity.{present[0]} belongs to the lens kinds only.")
    for t in manifest["tensors"]:
        name = t["name"]
        if not spec.has_role(name):
            raise refuse(
                "wsp_bundle_invalid", f"A {kind} bundle carries no tensor {name}.", name=name
            )
        if bool(t["editable"] is True) != spec.is_editable(name):
            raise refuse(
                "wsp_bundle_invalid",
                f"Tensor {name} is {'not ' if spec.is_editable(name) else ''}editable in a "
                f"{kind} bundle.",
                name=name,
            )
    fault = shapes.check(manifest)
    if fault is not None:
        raise refuse("wsp_bundle_invalid", fault.message, tensor=fault.tensor)
    # 034-B (FR-034.22): the import half of the one judgeable check (freeze is the other).
    require_barrier_judgeable(manifest, None, int(settings.wsp_min_rows_per_class))
    if lens_kind:
        layers = [int(n) for n in ident["layers"]]
        carried = sorted(
            int(t["name"][len(LENS_LAYER_PREFIX) :])
            for t in manifest["tensors"]
            if t["name"].startswith(LENS_LAYER_PREFIX)
        )
        if layers != sorted(set(layers)) or carried != layers or ident["layer"] != layers[0]:
            raise refuse(
                "wsp_bundle_invalid",
                "identity.layers is ascending, names exactly the lens_layer tensors carried, and "
                "starts at identity.layer.",
            )


def _by_role(manifest: dict[str, Any], directory: Path) -> dict[str, Path]:
    return {e["role"]: directory / e["name"] for e in manifest["files"]}


def _load_npy(path: Path) -> np.ndarray:
    if path.suffix != ".npy":
        raise refuse(
            "wsp_bundle_format_refused", f"{path.name}: a practice array is .npy.", name=path.name
        )
    try:
        array = np.load(path, allow_pickle=False)
    except (ValueError, OSError, EOFError) as exc:  # an object array needs pickle: refused
        raise refuse(
            "wsp_bundle_format_refused",
            f"{path.name}: not a plain .npy (object arrays are refused).",
            name=path.name,
        ) from exc
    if not isinstance(array, np.ndarray):
        # An .npz stored under a .npy name loads as an NpzFile (review OR1-016-7).
        close = getattr(array, "close", None)
        if close is not None:
            close()
        raise refuse(
            "wsp_bundle_format_refused", f"{path.name}: not a single .npy array.", name=path.name
        )
    if array.dtype == object:
        raise refuse("wsp_bundle_format_refused", f"{path.name}: an object array.", name=path.name)
    return np.asarray(array)


def check_files(
    manifest: dict[str, Any],
    directory: Path,
    *,
    bind: Any = None,
    measure_gpu: str = "first",
) -> dict[str, Any] | None:
    """Formats, tensor hashes, the row-ids digest and parity, on the downloaded files.

    Debt item 9 (2026-12-27): the probe parity check runs on the card ``measure_gpu`` names when
    one is free (leased to ``wspimp_<bundle sha256 prefix>`` without waiting, so only with a
    session ``bind``), else on the CPU; the answer is where it ran (``{kind, gpu_uuid, name}``),
    or ``None`` for a lens bundle (its own CPU check)."""
    paths = _by_role(manifest, directory)
    heads = paths.get("heads")
    if heads is None or heads.suffix != ".safetensors":
        raise refuse("wsp_bundle_format_refused", "The heads file must be safetensors.")
    try:
        tensors = read_safetensors(heads)
    except (SafetensorsError, ValueError) as exc:
        raise refuse("wsp_bundle_format_refused", f"{heads.name}: not safetensors.") from exc
    declared = {t["name"]: t for t in manifest["tensors"]}
    if set(declared) != set(tensors):
        raise refuse(
            "wsp_bundle_hash_mismatch", "The heads file holds other tensors than the manifest."
        )
    for name, entry in declared.items():
        t = tensors[name]
        if list(t.shape) != list(entry["shape"]) or t.dtype != entry["dtype"]:
            raise refuse("wsp_bundle_hash_mismatch", f"Tensor {name}: shape or dtype differs.")
        if tensor_sha256(t.bits) != entry["sha256"]:
            raise refuse("wsp_bundle_hash_mismatch", f"Tensor {name}: sha256 differs.", name=name)
    lens_kind = manifest["bundle_kind"] in JLENS_KINDS
    practice = manifest["practice"]
    suffix, np_dtype = RAW_PRACTICE[practice["dtype"]]
    activations_path = paths.get("practice_activations")
    if activations_path is None or activations_path.suffix != suffix:
        raise refuse(
            "wsp_bundle_format_refused",
            f"The practice activations are raw {practice['dtype']} ({suffix}).",
        )
    # Feature 025: a lens bundle's activations hold every layer of identity.layers per token.
    width = len(manifest["identity"]["layers"]) if lens_kind else 1
    expected = (
        int(practice["tokens"]) * width * int(practice["d_model"]) * np.dtype(np_dtype).itemsize
    )
    if activations_path.stat().st_size != expected:
        raise refuse("wsp_bundle_format_refused", "The practice activations have the wrong size.")
    arrays = {
        role: _load_npy(p)
        for role, p in paths.items()
        if role.startswith("practice_")
        and role not in ("practice_activations", "practice_final_residual")
    }
    positions = arrays.get("practice_positions")
    offsets = arrays.get("practice_offsets")
    if positions is None or offsets is None:
        raise refuse("wsp_bundle_invalid", "The practice offsets and positions are required.")
    if positions.ndim != 1 or offsets.ndim != 1 or positions.dtype.kind not in "iu":
        raise refuse(
            "wsp_bundle_invalid", "The practice positions and offsets are 1-D integer arrays."
        )
    digest = jcs_sha256(
        {
            "algorithm": "miworkbench.row-ids/1",
            "view_id": practice["view_id"],
            "positions": [int(p) for p in positions.tolist()],
        }
    )
    if digest != practice["row_ids_sha256"]:
        raise refuse("wsp_bundle_hash_mismatch", "practice.row_ids_sha256 differs.")
    if (
        offsets.ndim != 1
        or offsets.size != int(practice["rows"]) + 1
        or int(offsets[0]) != 0
        or int(offsets[-1]) != int(practice["tokens"])
        or bool(np.any(np.diff(offsets) < 0))
    ):
        raise refuse("wsp_bundle_invalid", "The practice offsets do not describe the rows.")
    if lens_kind:
        _check_lens_practice(manifest, paths, tensors, activations_path, offsets, np_dtype)
        return None
    activations = np.memmap(
        activations_path,
        dtype=np.dtype(np_dtype).newbyteorder("<"),
        mode="r",
        shape=(int(practice["tokens"]), int(practice["d_model"])),
    )
    from wsp.practice_device import row_scores, try_card

    function = manifest["function"]
    holder = f"wspimp_{manifest.get('bundle_id', '')}"[:64]
    with try_card(bind, measure_gpu, holder) as device:
        scored, used = row_scores(
            function, tensors, activations, offsets, function["parity"]["rows"], device
        )
    require_parity(parity(function, tensors, np.asarray(activations), offsets, scored))
    check_supplements(manifest, paths, tensors)
    return used.record()


def _check_lens_practice(
    manifest: dict[str, Any],
    paths: dict[str, Path],
    tensors: Any,
    activations_path: Path,
    offsets: np.ndarray,
    np_dtype: Any,
) -> None:
    """A lens bundle's practice files and parity (feature 025, PD-025-6): the activations as
    ``tokens x layers x d_model``, the final residuals (``jlens_layers``) as ``tokens x d_model``,
    and ``function.parity`` reproduced by :mod:`wsp.weight_ops.lens`."""
    from wsp.weight_ops.evaluator import ParityReport
    from wsp.weight_ops.lens import score_lens_rows

    practice = manifest["practice"]
    tokens, d_model = int(practice["tokens"]), int(practice["d_model"])
    layers = [int(n) for n in manifest["identity"]["layers"]]
    dtype = np.dtype(np_dtype).newbyteorder("<")
    activations = np.asarray(
        np.memmap(activations_path, dtype=dtype, mode="r", shape=(tokens, len(layers), d_model))
    )
    final = None
    final_path = paths.get("practice_final_residual")
    if manifest["bundle_kind"] == "jlens_layers":
        if final_path is None or final_path.suffix != activations_path.suffix:
            raise refuse(
                "wsp_bundle_format_refused",
                "A jlens_layers bundle carries its final residuals raw, as its activations.",
            )
        if final_path.stat().st_size != tokens * d_model * dtype.itemsize:
            raise refuse("wsp_bundle_format_refused", "The final residuals have the wrong size.")
        final = np.asarray(np.memmap(final_path, dtype=dtype, mode="r", shape=(tokens, d_model)))
    spec = manifest["function"]["parity"]
    rows = list(spec["rows"])
    expected = np.asarray(spec["scores"], dtype=np.float64)
    if expected.size != len(rows) or not rows:
        raise refuse(
            "wsp_bundle_invalid", "function.parity has rows and scores of different lengths."
        )
    got = score_lens_rows(
        manifest["function"], tensors, layers, activations, final, offsets, rows
    ).astype(np.float64)
    diff = np.abs(got - expected)
    diff = np.where(np.isfinite(diff), diff, np.inf)
    tolerance = float(spec["tolerance"])
    relative = float(spec.get("relative_tolerance", 0.0))
    bound = tolerance + relative * np.abs(expected)
    worst = int(np.argmax(diff / bound))
    require_parity(
        ParityReport(
            ok=bool(np.all(diff <= bound)),
            worst_row=int(rows[worst]),
            worst_abs_diff=float(diff[worst]),
            tolerance=tolerance,
            scores=[float(x) for x in got],
            relative_tolerance=relative,
            worst_bound=float(bound[worst]),
        )
    )


def check_supplements(manifest: dict[str, Any], paths: dict[str, Path], tensors: Any) -> None:
    """``practice.supplements`` (revision 2026-11-25, FU-7a C2): the files and counts
    (``load_supplements``), each supplement's row-id digest over its own positions, and its own
    parity with miForge's evaluator (rows counted from its ``first_row``). Nothing when the bundle
    has none."""
    from wsp.weight_ops.practice import load_supplements

    data = load_supplements(paths, manifest)
    if data is None:
        return
    activations = np.asarray(data.activations)
    for index, entry in enumerate(data.entries):
        rows = data.rows_of(index)
        digest = jcs_sha256(
            {
                "algorithm": "miworkbench.row-ids/1",
                "view_id": entry["view_id"],
                "positions": [int(p) for p in data.positions[rows].tolist()],
            }
        )
        if digest != entry["row_ids_sha256"]:
            raise refuse(
                "wsp_bundle_hash_mismatch",
                f"practice.supplements[{index}].row_ids_sha256 differs.",
                view_id=entry["view_id"],
            )
        first = int(entry["first_row"])
        window = data.offsets[first : first + int(entry["rows"]) + 1]
        if any(int(r) >= int(entry["rows"]) for r in entry["parity"]["rows"]):
            raise refuse(
                "wsp_bundle_invalid",
                f"practice.supplements[{index}].parity names a row past the supplement's rows.",
            )
        function = {**manifest["function"], "parity": entry["parity"]}
        report = parity(function, tensors, activations, window)
        if not report.ok:
            raise refuse(
                "wsp_bundle_parity_failed",
                f"miForge's evaluator does not reproduce supplement {entry['view_id']}'s parity "
                f"scores: its row {report.worst_row} differs by {report.worst_abs_diff:.3g} "
                f"(allowed {report.worst_bound:.3g}: tolerance {report.tolerance:.3g} + relative "
                f"tolerance {report.relative_tolerance:.3g} x |score|).",
                view_id=entry["view_id"],
                worst_row=report.worst_row,
            )


# ------------------------------------------------------------------------------------ the task


def import_bundle(
    session: Session,
    bundle_sha256: str,
    *,
    settings: WSPSettings,
    transport: httpx.BaseTransport | None = None,
) -> str:
    """Pull, check and store one bundle; the row ends ``imported`` or ``failed`` (with its code)."""
    from clients.miworkbench import FetchFailed, bundle_client, fetch_bundle_manifest

    row = session.get(WspBundle, bundle_sha256)
    if row is None or row.import_status != "importing":
        return "skipped"
    req = ImportRequest(row.owner, row.bundle_id, row.bundle_sha256)
    dest = store_dir(settings, bundle_sha256)
    try:
        if not settings.miworkbench_api_url:
            raise refuse("miworkbench_not_configured", "Set MIWORKBENCH_API_URL.")
        with bundle_client(settings.miworkbench_api_url, transport) as client:
            try:
                manifest = fetch_bundle_manifest(client, req.bundle_id)
            except FetchFailed as exc:
                raise refuse("wsp_bundle_fetch_failed", str(exc)) from exc
            _check_manifest(manifest, req, settings)
            bind, gpu = session.get_bind(), settings.wsp_measure_gpu
            if not dest.exists():
                parity_device = _download_and_store(
                    client, manifest, req, dest, bind=bind, measure_gpu=gpu
                )
            else:  # a stored directory is content-addressed: re-check it instead of refetching
                parity_device = check_files(manifest, dest, bind=bind, measure_gpu=gpu)
    except Refusal as refusal:
        row.import_status = "failed"
        row.import_failure = {"code": refusal.code, "message": str(refusal.message)[:1000]}
        return f"failed:{refusal.code}"
    except Exception as exc:  # a hostile file must not leave the row importing
        # Review OR1-016-7: anything else a malformed file provokes ends the import ``failed``
        # instead of rolling back and leaving the row ``importing`` (a re-request is a no-op then).
        log.warning(
            "wsp bundle import raised", extra={"code": "wsp_bundle_invalid", "error": repr(exc)}
        )
        row.import_status = "failed"
        row.import_failure = {
            "code": "wsp_bundle_invalid",
            "message": f"The bundle could not be checked ({type(exc).__name__}).",
        }
        return "failed:wsp_bundle_invalid"
    ident = manifest["identity"]
    row.bundle_kind = manifest["bundle_kind"]
    row.artifact_kind = ident["artifact_kind"]
    row.artifact_id = ident["artifact_id"]
    row.detector_digest = ident["detector_digest"]
    row.model = ident["model"]
    row.layer = int(ident["layer"])
    row.sensitivity_value = manifest["sensitivity"]["value"]
    row.manifest = manifest
    row.bytes = sum(int(f["bytes"]) for f in manifest["files"])
    row.parity_device = parity_device
    row.import_status, row.import_failure = "imported", None
    return "imported"


def _download_and_store(
    client: httpx.Client,
    manifest: dict[str, Any],
    req: ImportRequest,
    dest: Path,
    *,
    bind: Any = None,
    measure_gpu: str = "first",
) -> dict[str, Any] | None:
    from clients.miworkbench import FetchFailed, fetch_bundle_file
    from core.atomic_dir import atomic_dir

    staging = Path(tempfile.mkdtemp(prefix=".import-", dir=_parent(dest)))
    try:
        for entry in manifest["files"]:
            try:
                fetch_bundle_file(
                    client,
                    req.bundle_id,
                    entry["name"],
                    expected_sha256=entry["sha256"],
                    expected_bytes=int(entry["bytes"]),
                    dest=staging / entry["name"],
                )
            except FetchFailed as exc:
                raise refuse("wsp_bundle_fetch_failed", str(exc), name=exc.name) from exc
        parity_device = check_files(manifest, staging, bind=bind, measure_gpu=measure_gpu)
        with atomic_dir(dest, latest_link=False) as tmp:
            for entry in manifest["files"]:
                os.replace(staging / entry["name"], tmp / entry["name"])
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return parity_device


def _parent(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest.parent
