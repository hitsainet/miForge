"""The weights identity of every artifact miForge writes  (024 FR-024.2, FR-024.4, FR-024.5).

**One serializer, from the manifest only.** A lens fitted on some weights records their
identity (miWorkbench 050, JSPACE-002 BR-107); miServer serves the identity of what it has
resident (miServer 046, MILLM-JSPACE-001 BR-021); miForge serves the identity of each
checkpoint, adapter, merge and attached run it writes (MIFORGE-JSPACE-001 BR-001, BR-005).
Three apps, one object, and the object's shape is the shared cases file
``docs/schemas/model-weights-identity-cases.json`` (vendored from miWorkbench), never this
module.

## Where each value comes from

The **manifest on disk**, read and validated by its own reader, and nothing else (ADR-004):
never the index row, never the run log, never a hash of bytes computed at read time (that is
the verify route's job). An absent manifest field is a **refusal by name**
(``weights_identity_unreadable``), never a filled value (ADR-018): an identity with a
defaulted field is a false claim about which weights these are.

* ``repo_id``: a checkpoint's ``base_model``; an adapter's base model, from its qualified
  ``name``; an attached run's resident model name.
* ``revision``: null for every miForge artifact and for an attached run, reason
  ``revision_unrecorded`` (024 FTDD §4; the weights hash, not a revision, names the bytes).
* ``quantization``: null, ``unquantized`` (miForge writes unquantized safetensors); an
  attached run's, ``quantization_unrecorded``.
* ``dtype``: a checkpoint's ``config.json`` ``dtype``/``torch_dtype``, else null with
  ``dtype_unrecorded``; adapters and attached runs, null with ``dtype_unrecorded``.
* ``origin``: ``checkpoint``; ``merge`` when the manifest carries ``merged_adapter``;
  ``adapter``; ``miserver_resident`` for an attached run.
* ``weights_sha256``: the manifest's; an attached run's is null, ``counted_not_hashed``.
* ``base``: null for a checkpoint or merge; an adapter's manifest ``base`` as
  ``{repo_id, revision, manifest_sha256}``; an attached run's resident model as loaded.
  *A merge's base is not in its own manifest* (only ``parent``, a name; the base's manifest
  hash is in the merged adapter's manifest), so it stays null (024 FTDD §4) although the
  cases file describes ``base`` as "the base of an adapter or merge": tracked debt.
* ``commits_since_load``: 0 for an artifact on disk (the artifact as written, which is what
  miServer serves right after loading it); an attached run's, miServer's
  ``steps_since_load`` at the last status read.

*A Hub base's resolved revision is recorded in no miForge manifest* (PD-024-5): an adapter on
a Hub base serves ``base.revision: null`` with the reason ``revision_unrecorded``, which
reads ``not_checked`` downstream, never a pass. The manifest gap is tracked debt.

**Field names are the cases file's** (miWorkbench FTDD 050 §4.3, staged). Until the cases
file is vendored, :data:`FIELDS` is the staged list; task 1.1 of 024_FTASKS re-reads it.

## Commits are counted, not hashed (FR-024.5)

An attached run changes miServer's resident weights one commit at a time. Nothing in miForge
hashes resident weights: the identity names the model miServer loaded and how many commits
miServer reports since that load, labelled ``counted_not_hashed``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from core.canonical import canonical_bytes
from core.errors import refuse

__all__ = [
    "FIELDS",
    "ORIGINS",
    "canonical",
    "compare",
    "identity_for_adapter",
    "identity_for_attached",
    "identity_for_checkpoint",
    "identity_from_checkpoint_manifest",
]

#: The identity object's keys, in the cases file's names (``$defs.WeightsIdentity``).
FIELDS: tuple[str, ...] = (
    "repo_id",
    "revision",
    "quantization",
    "dtype",
    "origin",
    "weights_sha256",
    "base",
    "commits_since_load",
    "unrecorded",
)

#: The fields a comparison looks at, in the cases file's order (miWorkbench FTDD 050 §4.3).
COMPARED: tuple[str, ...] = FIELDS[:-1]

ORIGIN_CHECKPOINT = "checkpoint"
ORIGIN_MERGE = "merge"
ORIGIN_ADAPTER = "adapter"
ORIGIN_RESIDENT = "miserver_resident"
ORIGINS: tuple[str, ...] = (ORIGIN_CHECKPOINT, ORIGIN_MERGE, ORIGIN_ADAPTER, ORIGIN_RESIDENT)

#: Why a field is null. A reason is the record of an absence, never a value in disguise.
REVISION_UNRECORDED = "revision_unrecorded"
UNQUANTIZED = "unquantized"
QUANTIZATION_UNRECORDED = "quantization_unrecorded"
DTYPE_UNRECORDED = "dtype_unrecorded"
COUNTED_NOT_HASHED = "counted_not_hashed"
COMMITS_NOT_RECORDED = "commits_not_recorded"

UNREADABLE = "weights_identity_unreadable"

Check = Literal["match", "stale", "not_checked"]


def _require(doc: Mapping[str, Any], key: str, *, artifact: str) -> Any:
    """``doc[key]``, refusing by name when it is absent. No default, ever (ADR-018)."""
    if key not in doc:
        raise refuse(
            UNREADABLE,
            f"The manifest of {artifact} has no {key!r}, so its weights identity cannot be "
            f"stated. miForge does not fill an identity field with a guess: a defaulted "
            f"field is a false claim about which weights these are.",
            artifact=artifact,
            field=key,
        )
    return doc[key]


def dtype_of(directory: Path) -> str | None:
    """The dtype ``config.json`` states, or ``None``. **No ``or "bfloat16"``.**"""
    config = directory / "config.json"
    if not config.is_file():
        return None
    try:
        parsed = json.loads(config.read_text("utf-8"))
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    for key in ("dtype", "torch_dtype"):
        value = parsed.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def identity_from_checkpoint_manifest(
    doc: Mapping[str, Any], *, dtype: str | None
) -> dict[str, Any]:
    """The identity of a checkpoint or merged checkpoint, from its (validated) manifest."""
    artifact = str(doc.get("name") or "a checkpoint")
    weights = _require(doc, "weights_sha256", artifact=artifact)
    base_model = _require(doc, "base_model", artifact=artifact)
    merged = _require(doc, "merged_adapter", artifact=artifact)
    unrecorded: dict[str, str] = {"revision": REVISION_UNRECORDED, "quantization": UNQUANTIZED}
    if dtype is None:
        unrecorded["dtype"] = DTYPE_UNRECORDED
    return {
        "repo_id": str(base_model),
        "revision": None,
        "quantization": None,
        "dtype": dtype,
        "origin": ORIGIN_MERGE if merged is not None else ORIGIN_CHECKPOINT,
        "weights_sha256": str(weights),
        "base": None,
        "commits_since_load": 0,
        "unrecorded": unrecorded,
    }


def identity_for_checkpoint(directory: Path) -> dict[str, Any]:
    """The identity of the checkpoint (or merge) at ``directory``, from its manifest.

    Raises:
        Refusal: ``checkpoint_not_found`` / ``checkpoint_manifest_invalid`` from the
            manifest reader; ``weights_identity_unreadable`` naming a missing field.
    """
    from services.checkpoints import manifest as manifest_module

    doc = manifest_module.read(directory)
    return identity_from_checkpoint_manifest(doc, dtype=dtype_of(directory))


def identity_from_adapter_manifest(doc: Mapping[str, Any]) -> dict[str, Any]:
    """The identity of an adapter, from its (validated) manifest."""
    from training.runtypes.adapters import paths as adapter_paths

    artifact = str(doc.get("name") or "an adapter")
    name = str(_require(doc, "name", artifact=artifact))
    weights = _require(doc, "weights_sha256", artifact=artifact)
    base = _require(doc, "base", artifact=artifact)
    if not isinstance(base, Mapping) or "name" not in base:
        raise refuse(
            UNREADABLE,
            f"The manifest of {artifact} has no base name, so the identity cannot say what "
            f"these adapter weights apply to.",
            artifact=artifact,
            field="base.name",
        )
    parsed = adapter_paths.parse_adapter_name(name)
    if parsed is None:
        raise refuse(
            UNREADABLE,
            f"{name!r} is not an adapter's qualified name, so the model it descends from "
            f"cannot be read from it.",
            artifact=artifact,
            field="name",
        )
    base_hash = base.get("manifest_sha256")
    unrecorded: dict[str, str] = {
        "revision": REVISION_UNRECORDED,
        "quantization": UNQUANTIZED,
        "dtype": DTYPE_UNRECORDED,
    }
    if base_hash is None:
        # A Hub base's resolved revision is in no manifest (PD-024-5). A checkpoint base is
        # identified by its manifest hash, which is exact: its revision does not apply.
        unrecorded["base.revision"] = REVISION_UNRECORDED
    return {
        "repo_id": parsed[0],
        "revision": None,
        "quantization": None,
        "dtype": None,
        "origin": ORIGIN_ADAPTER,
        "weights_sha256": str(weights),
        "base": {
            "repo_id": str(base["name"]),
            "revision": None,
            "manifest_sha256": base_hash if isinstance(base_hash, str) else None,
        },
        "commits_since_load": 0,
        "unrecorded": unrecorded,
    }


def identity_for_adapter(directory: Path) -> dict[str, Any]:
    """The identity of the adapter at ``directory``, from its manifest.

    Raises:
        Refusal: ``adapter_manifest_missing`` / ``adapter_manifest_invalid`` from the
            adapter reader; ``weights_identity_unreadable`` naming a missing field.
    """
    from training.runtypes.adapters import load as adapter_load
    from training.runtypes.adapters import paths as adapter_paths

    doc = adapter_load.load_manifest(directory / adapter_paths.MANIFEST_NAME)
    return identity_from_adapter_manifest(doc)


def identity_for_attached(hotupdate_status: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """An attached run's identity: miServer's resident model plus the commits it counts.

    Read from ``mf_runs.hotupdate_status`` - miServer's status as the trainer last observed
    it, one status call per record (``training/hotupdate/run_state.status_record``). ``None``
    when the run has no observation yet. **No ``weights_sha256``**: resident bytes are
    counted, not hashed (FR-024.5). A record written before 024 carries no count and no
    manifest hash; it reads ``commits_not_recorded`` rather than a guessed zero.
    """
    if not isinstance(hotupdate_status, Mapping):
        return None
    name = hotupdate_status.get("resident_model")
    if not isinstance(name, str) or not name:
        return None
    manifest_hash = hotupdate_status.get("manifest_sha256")
    steps = hotupdate_status.get("steps_since_load")
    count = steps if isinstance(steps, int) and not isinstance(steps, bool) else None
    unrecorded: dict[str, str] = {
        "revision": REVISION_UNRECORDED,
        "quantization": QUANTIZATION_UNRECORDED,
        "dtype": DTYPE_UNRECORDED,
        "weights_sha256": COUNTED_NOT_HASHED,
    }
    if count is None:
        unrecorded["commits_since_load"] = COMMITS_NOT_RECORDED
    return {
        "repo_id": name,
        "revision": None,
        "quantization": None,
        "dtype": None,
        "origin": ORIGIN_RESIDENT,
        "weights_sha256": None,
        "base": {
            "repo_id": name,
            "revision": None,
            "manifest_sha256": manifest_hash if isinstance(manifest_hash, str) else None,
        },
        "commits_since_load": count,
        "unrecorded": unrecorded,
    }


def canonical(identity: Mapping[str, Any]) -> bytes:
    """The identity's canonical JSON bytes with a trailing newline (PD-024-10)."""
    return canonical_bytes(dict(identity)) + b"\n"


#: Rule 1's tiers (the cases file's ``about``; miWorkbench ``jlens_identity.LENS_TIERS``): a lens
#: null in any of these, or in the tier that identifies its origin's weights, cannot be checked
#: (D50). ``quantization`` is not a tier: a miForge artifact records none, and a null against a
#: recorded value still compares as a difference.
LENS_TIERS: tuple[str, ...] = ("repo_id", "origin", "dtype")
#: The tier naming an origin's weights: a Hub load's revision; every other origin's weights hash.
IDENTIFYING_TIER: Mapping[str, str] = {"hub": "revision"}
INSTANTIATED = "instantiated"
#: The quantization rule (miWorkbench 050, the cases file's owner, 2026-12-09): quantization names
#: how the loader quantized, dtype names precision. A full-precision load (FP16, BF16, FP32) and
#: weights at rest (null with ``unrecorded.quantization == "unquantized"``, miForge's own stored
#: identity) are one class; Q8, Q4, Q2 compare as themselves; any other null stays null, so it is
#: stale against a recorded value.
FULL_PRECISION = frozenset({"FP16", "BF16", "FP32"})
UNQUANTIZED = "unquantized"


def quantization_class(identity: Mapping[str, Any]) -> str | None:
    """The value ``quantization`` is compared by (:data:`FULL_PRECISION`)."""
    value = identity.get("quantization")
    if value in FULL_PRECISION:
        return UNQUANTIZED
    if value is None:
        unrecorded = identity.get("unrecorded") or {}
        if isinstance(unrecorded, Mapping) and unrecorded.get("quantization") == UNQUANTIZED:
            return UNQUANTIZED
        return None
    return str(value)


def _unidentified(lens: Mapping[str, Any]) -> bool:
    """Rule 1: a lens tier is null, or the tier that identifies its origin's weights is."""
    if any(lens.get(name) is None for name in LENS_TIERS):
        return True
    return lens.get(IDENTIFYING_TIER.get(str(lens.get("origin")), "weights_sha256")) is None


def compare(lens: Mapping[str, Any] | None, current: Mapping[str, Any]) -> dict[str, Any]:
    """Compare a lens's recorded identity with the current one: the cases file's rule, in order.

    1. ``not_checked`` when the lens has no identity or a lens tier is null (D50);
    2. ``not_checked`` when the current weights were made in process
       (``unrecorded.origin == "instantiated"``): nothing identifies them (R9);
    3. ``stale`` naming every differing field, a null ``commits_since_load`` reading as 0 and
       ``quantization`` compared by :func:`quantization_class`;
    4. else ``match``.

    Never ``match`` on an absence. Features 025 and 027 call this; nothing else in miForge
    compares identities.
    """
    if lens is None or _unidentified(lens):
        return {"check": "not_checked", "changed": []}
    current_unrecorded = current.get("unrecorded") or {}
    if isinstance(current_unrecorded, Mapping) and current_unrecorded.get("origin") == INSTANTIATED:
        return {"check": "not_checked", "changed": []}
    changed = []
    for field in COMPARED:
        a, b = lens.get(field), current.get(field)
        if field == "commits_since_load":
            a, b = a or 0, b or 0
        elif field == "quantization":
            a, b = quantization_class(lens), quantization_class(current)
        if a != b:
            changed.append(field)
    if changed:
        return {"check": "stale", "changed": changed}
    return {"check": "match", "changed": []}
