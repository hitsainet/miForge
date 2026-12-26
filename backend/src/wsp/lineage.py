"""A candidate's tensors and its lineage (feature 016; FR-016.33, FR-016.35; FTDD §4).

**The bytes are the truth** (ADR-004): a candidate's tensors are never stored, they are REBUILT by
applying its stored patch to its parent's tensors, and ``apply_patch`` re-checks every base hash,
the archive's digest, every rebuilt tensor's ``edited_sha256`` and every changed-entry count. A
parent that is itself a candidate is rebuilt the same way, down to the bundle.

``bundle_zeroed`` (FR-016.31): a ``create`` run without ``keep_weights`` zeroes the editable
tensors before the editor writes. Its patch is still made against the bundle's own bits (the
worker diffs the live store against the bundle), so its tensors rebuild from the bundle; the
LINEAGE names the zeroed tensors as the parent, ``ref`` being :func:`zeroed_sha256`.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from core.errors import refuse
from wsp.models import WspBundle, WspCandidate, WspRun
from wsp.settings import WSPSettings
from wsp.weight_ops.hashing import jcs_sha256
from wsp.weight_ops.tensor import Tensor, from_values

#: The stored names of a candidate's patch in its run directory (``runs.record_candidate``).
STORED_PATCH_JSON = "patch_patch.json"
STORED_PATCH_ARRAYS = "patch_edit.npz"
#: How deep a chain may go before the walk refuses (a cycle in stored rows would never end).
MAX_DEPTH = 64


def bundle_heads(settings: WSPSettings, bundle: WspBundle) -> dict[str, Tensor]:
    """The bundle's stored ``heads`` tensors (``WSP_BUNDLE_ROOT/bundles/<sha>/``)."""
    from wsp.bundles import store_dir
    from wsp.weight_ops.st_io import read_safetensors

    name = next(f["name"] for f in bundle.manifest["files"] if f["role"] == "heads")
    return read_safetensors(store_dir(settings, bundle.bundle_sha256) / name)


def zeroed(manifest: dict[str, Any], tensors: dict[str, Tensor]) -> dict[str, Tensor]:
    """The bundle's tensors with every EDITABLE tensor zeroed, each in its own dtype."""
    editable = {t["name"] for t in manifest.get("tensors", []) if t.get("editable") is True}
    return {
        name: (from_values(t.dtype, np.zeros(t.shape)) if name in editable else t)
        for name, t in tensors.items()
    }


def zeroed_sha256(manifest: dict[str, Any], tensors: dict[str, Tensor]) -> str:
    """``bundle_zeroed``'s ``ref``: RFC 8785 sha256 of ``{name: tensor sha256}`` of the zeroed
    tensors (every tensor, so the frozen ones are named too)."""
    return jcs_sha256({name: t.sha256 for name, t in sorted(zeroed(manifest, tensors).items())})


def zeroed_sha256_of_manifest(manifest: dict[str, Any]) -> str:
    """:func:`zeroed_sha256` from the manifest alone: each editable tensor zeroed from its
    declared shape and dtype, each frozen one by its declared ``sha256`` (the import checked every
    declared hash against the heads file, ``bundles.check_files``). Equal to
    ``zeroed_sha256(manifest, bundle_heads(...))`` without reading the heads file, so a run
    document can name the zeroed start of a run that left no candidate (2026-11-28, fix 6)."""
    shas = {}
    for entry in manifest.get("tensors", []):
        name = str(entry["name"])
        if entry.get("editable") is True:
            shas[name] = from_values(str(entry["dtype"]), np.zeros(entry["shape"])).sha256
        else:
            shas[name] = str(entry["sha256"])
    return jcs_sha256(dict(sorted(shas.items())))


def start_parent(request: dict[str, Any], bundle_manifest: dict[str, Any]) -> dict[str, str]:
    """:func:`lineage_parent` from the manifest alone: the weights a run STARTED from, for the run
    document of a run with no candidate (whose lineage the candidate row cannot give)."""
    parent = request.get("parent") or {"kind": "bundle", "ref": bundle_manifest["bundle_sha256"]}
    if starts_zeroed(request):
        return {"kind": "bundle_zeroed", "ref": zeroed_sha256_of_manifest(bundle_manifest)}
    return {"kind": str(parent["kind"]), "ref": str(parent["ref"])}


def starts_zeroed(request: dict[str, Any]) -> bool:
    """A ``create`` SESSION without ``keep_weights`` edits from zeroed tensors (the adapter zeroes
    them). A program (and its rerun, which copies the request) does too when its frozen request
    carries ``start: zeroed`` (E7 K1, 2026-12-18; ``wsp_worker.program.starts_zeroed``); a program
    frozen before that field gets the bundle's own tensors as ``base``."""
    return (
        request.get("kind") == "create"
        and not request.get("keep_weights")
        and (request.get("mode") == "session" or request.get("start") == "zeroed")
    )


def lineage_parent(
    request: dict[str, Any], bundle_manifest: dict[str, Any], tensors: dict[str, Tensor]
) -> dict[str, str]:
    """The lineage parent a run's candidate records (FR-016.31)."""
    parent = request.get("parent") or {"kind": "bundle", "ref": bundle_manifest["bundle_sha256"]}
    if starts_zeroed(request):
        return {"kind": "bundle_zeroed", "ref": zeroed_sha256(bundle_manifest, tensors)}
    return {"kind": str(parent["kind"]), "ref": str(parent["ref"])}


def patch_dir(settings: WSPSettings, run_id: str) -> Path:
    from wsp.runs import run_dir

    return run_dir(settings, run_id)


def stored_patch(settings: WSPSettings, candidate: WspCandidate) -> tuple[bytes, bytes]:
    """``(patch.json bytes, edit.npz bytes)`` as the intake stored them."""
    directory = patch_dir(settings, candidate.run_id)
    try:
        return (
            (directory / STORED_PATCH_JSON).read_bytes(),
            (directory / STORED_PATCH_ARRAYS).read_bytes(),
        )
    except OSError as exc:
        raise refuse(
            "wsp_result_invalid",
            "The candidate's stored patch cannot be read under WSP_BUNDLE_ROOT/runs; restore it "
            "from a backup of WSP_BUNDLE_ROOT.",
            candidate_id=candidate.candidate_id,
        ) from exc


def parent_candidate(session: Session, candidate: WspCandidate) -> WspCandidate:
    """The candidate a chained candidate's ``parent_ref`` names (its id, or its patch sha256)."""
    import sqlalchemy as sa

    ref = candidate.parent_ref
    row = session.get(WspCandidate, ref) or session.scalar(
        sa.select(WspCandidate).where(WspCandidate.patch_sha256 == ref)
    )
    if row is None:
        raise refuse(
            "wsp_candidate_not_found",
            f"Candidate {candidate.candidate_id} names a parent candidate {ref!r} that is not "
            "stored.",
            candidate_id=candidate.candidate_id,
        )
    return row


def rebuild(
    session: Session, settings: WSPSettings, candidate: WspCandidate, _depth: int = 0
) -> tuple[dict[str, Any], dict[str, Tensor], dict[str, Tensor]]:
    """``(patch manifest, base tensors, edited tensors)`` for ``candidate``, verified."""
    from wsp.weight_ops.patch import ARRAYS_FILE, PATCH_JSON, apply_patch

    if _depth > MAX_DEPTH:
        raise refuse("wsp_patch_not_chained", "The candidate's lineage does not end at a bundle.")
    if candidate.parent_kind == "candidate":
        _, _, base = rebuild(session, settings, parent_candidate(session, candidate), _depth + 1)
    elif candidate.parent_kind in ("bundle", "bundle_zeroed"):
        run = session.get(WspRun, candidate.run_id)
        bundle = None if run is None else session.get(WspBundle, run.bundle_sha256)
        if bundle is None or bundle.import_status != "imported":
            raise refuse("wsp_bundle_not_found", "The candidate's bundle is not stored.")
        base = bundle_heads(settings, bundle)
    else:
        raise refuse(
            "wsp_phase_not_enabled",
            f"A {candidate.parent_kind} parent is rebuilt from phase 5 (checkpoint edits).",
        )
    patch_json, arrays = stored_patch(settings, candidate)
    with tempfile.TemporaryDirectory(prefix="wsp-candidate-") as tmp:
        directory = Path(tmp)
        (directory / PATCH_JSON).write_bytes(patch_json)
        (directory / ARRAYS_FILE).write_bytes(arrays)
        manifest, edited = apply_patch(directory, base)
    if manifest["patch_sha256"] != candidate.patch_sha256:
        raise refuse(
            "wsp_result_invalid",
            "The stored patch is not the candidate's (its patch_sha256 differs); it is not used.",
            candidate_id=candidate.candidate_id,
        )
    return manifest, base, edited


def walk(session: Session, candidate: WspCandidate) -> list[WspCandidate]:
    """The candidate and its ancestors, nearest first, ending at the one whose parent is not a
    candidate (a bundle, or the bundle's zeroed tensors)."""
    chain = [candidate]
    while chain[-1].parent_kind == "candidate":
        if len(chain) > MAX_DEPTH:
            raise refuse(
                "wsp_patch_not_chained", "The candidate's lineage does not end at a bundle."
            )
        chain.append(parent_candidate(session, chain[-1]))
    return chain


def chain_shas(session: Session, candidate: WspCandidate) -> list[str]:
    """``Lineage.chain``: the patch sha256s from the bundle to this candidate."""
    return [c.patch_sha256 for c in reversed(walk(session, candidate))]


#: The lens-layer tensor role (``wsp.models.LENS_LAYER_PREFIX``).
_LENS_PREFIX = "lens_layer."


def lens_layers_by_edit(
    bundle_manifest: dict[str, Any], patch_manifest: dict[str, Any]
) -> tuple[list[int], list[int]]:
    """``(bit_identical_layers, edited_layers)`` of a lens bundle under a patch, from the
    patch's hashes (see :func:`regate`). The J-Lens verdict judges exactly the edited ones."""
    parent_sha = {t["name"]: t["sha256"] for t in bundle_manifest.get("tensors", [])}
    in_patch = {t["name"]: t for t in patch_manifest.get("tensors", [])}
    identical: list[int] = []
    edited: list[int] = []
    for name in sorted(parent_sha):
        if not name.startswith(_LENS_PREFIX):
            continue
        layer = int(name[len(_LENS_PREFIX) :])
        entry = in_patch.get(name)
        if entry is None or (
            entry["base_sha256"] == parent_sha[name]
            and entry["edited_sha256"] == entry["base_sha256"]
        ):
            identical.append(layer)
        else:
            edited.append(layer)
    return identical, edited


def regate(
    bundle_manifest: dict[str, Any], patch_manifest: dict[str, Any], request: dict[str, Any]
) -> dict[str, Any]:
    """Feature 025 (FR-025.16; D17, D50; FTDD §6.3): what miWorkbench must re-gate.

    ``bit_identical_layers`` are the lens layers whose tensor the patch leaves bit-identical to the
    parent: absent from the patch, or present with ``base_sha256`` equal to the parent's recorded
    hash AND ``edited_sha256`` equal to its ``base_sha256``. The list comes from the patch's
    hashes, never from tensor names in the request. ``full_gate_required`` is true when the run
    names a target identity other than the parent's, or the parent has no recorded identity."""
    identical, edited = lens_layers_by_edit(bundle_manifest, patch_manifest)
    parent_identity = (bundle_manifest.get("identity") or {}).get("weights_identity")
    target = request.get("target_weights_identity")
    # Review 025 R1 (finding 6): compared under 024's rules, never by dict equality (a null
    # ``commits_since_load`` against 0, or FP16 against unquantized, is the same weights).
    from services.weights_identity import compare

    full = parent_identity is None or (
        target is not None and compare(parent_identity, target)["check"] != "match"
    )
    return {
        "bit_identical_layers": sorted(identical),
        "edited_layers": sorted(edited),
        "target_weights_identity": target if target is not None else parent_identity,
        "full_gate_required": bool(full),
    }
