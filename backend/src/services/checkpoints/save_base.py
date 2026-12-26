"""Save a base model as a miForge checkpoint (024 11.2, option A; operator 2026-12-23).

A plain Hugging Face directory (``/data/checkpoints/llama-3.1-8b-instruct-base-...``) or a Hub
repository at a revision becomes ``import-<slug>-<sha12>/step-000000``: a checkpoint with
``parent: null``, ``step: 0``, ``imported_from`` naming the source and the source's own weights
digest, written by F5's one atomic writer and indexed by the one ``upsert_from_manifest``. Its
lineage and tree show it, an adapter trained FROM it records it as the base
(``base.manifest_sha256``), and that adapter's merge is then allowed.

**A copy, not a hardlink or a reference, and that is the honest default.** The writer
re-serialises the weights into ONE ``model.safetensors`` (the manifest's ``weights_sha256`` is
defined over that file), so the bytes differ from the source's shards and a hardlink is
impossible; a reference would make the checkpoint's validity depend on a directory miForge does
not own, which changes under it without notice. The cost is one more copy of the weights
(about 16 GB for an 8B model in bfloat16). The source's combined shard digest is recorded in
``imported_from.source_weights_sha256`` (the same digest a run records as
``starting_weights_sha256``), so the checkpoint says exactly which bytes it was saved from even
after the source changes.

The save is idempotent: the id is derived from the source digest, so saving the same bytes twice
returns the existing checkpoint, and saving different bytes from the same directory makes a
new one.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from core.errors import refuse

log = logging.getLogger(__name__)

#: The id a saved base's checkpoint lives under: ``import-<slug>-<sha12>``, at most 64 chars
#: (``mf_checkpoints.run_id`` is ``String(64)``).
IMPORT_PREFIX = "import-"
_SLUG = re.compile(r"[^a-z0-9]+")
_SLUG_MAX = 64 - len(IMPORT_PREFIX) - 1 - 12


def import_id_for(source: str, source_weights_sha256: str) -> str:
    """``import-<slug of the source's last component>-<first 12 hex of its digest>``."""
    tail = source.rstrip("/").rsplit("/", 1)[-1].lower()
    slug = _SLUG.sub("-", tail).strip("-")[:_SLUG_MAX].strip("-") or "base"
    return f"{IMPORT_PREFIX}{slug}-{source_weights_sha256[:12]}"


def spec_for(*, path: str | None, repo: str | None, revision: str | None) -> Any:
    """The LOAD spec for exactly one source. Both or neither refuses by name."""
    from training.acquisition.base import AcquisitionMode, AcquisitionSpec

    if (path is None) == (repo is None):
        raise refuse(
            "save_base_source_ambiguous",
            "Name exactly one source: a model directory (path) or a Hub repository (repo, with "
            "an optional revision).",
            path=path,
            repo=repo,
        )
    if path is not None:
        if revision is not None:
            raise refuse(
                "save_base_source_ambiguous",
                "A revision applies to a Hub repository, not to a directory.",
                path=path,
            )
        return AcquisitionSpec(mode=AcquisitionMode.LOAD, path=Path(path))
    return AcquisitionSpec(mode=AcquisitionMode.LOAD, repo=repo, revision=revision)


def preflight(*, path: str | None, repo: str | None, revision: str | None) -> dict[str, Any]:
    """Everything that refuses before anything is queued: one source, inside a model root,
    complete, trainable, and not already a miForge checkpoint. Runs in the API process and
    fetches no weight file (the Hub's metadata only)."""
    from services import hub_access
    from services.acquisition import is_miforge_checkpoint
    from training import acquisition

    spec = spec_for(path=path, repo=repo, revision=revision)
    token = hub_access.hub_token()
    # ALWAYS metadata, whoever asks (2026-12-25). ``fetch_for`` answers "snapshot" for the
    # operator, which downloaded the whole repository (16 GB for an 8B model) inside this HTTP
    # request: the public proxy gave up at 100 s (HTTP 524), the operator retried, and two saves
    # were queued. The worker fetches the snapshot; the API reads config, headers and file list.
    checked = acquisition.resolve(spec).preflight(spec, token=token, fetch="metadata")
    if checked.path is not None and is_miforge_checkpoint(checked.path):
        raise refuse(
            "save_base_already_a_checkpoint",
            f"{checked.path} is already a miForge checkpoint (it carries manifest.json), so it "
            f"is indexed as one; saving it again would make a second copy with a broken lineage. "
            f"Load or branch from it directly.",
            path=str(checked.path),
        )
    return {
        "source_kind": "local_directory" if checked.path is not None else "hub",
        "source": str(checked.path) if checked.path is not None else str(checked.repo),
        "revision_requested": checked.revision,
        "revision_resolved": checked.revision_resolved,
        "param_count": checked.param_count,
        "hub_access": hub_access.access_of(token),
    }


def peek_source(spec: Any) -> tuple[str, str] | None:
    """``(source, weights digest)`` from the shards on disk, with no model loaded.

    The same ``source`` string and the same digest :func:`save` records (the acquisition
    record's ``source_path`` / ``source_repo`` and ``starting_weights_sha256``). ``None`` when
    the source cannot be read this way; :func:`save` then loads it and decides from the record.
    """
    from services import hub_access
    from training import acquisition
    from training.acquisition.digest import weights_sha256
    from training.acquisition.local_dir import weight_files

    token = hub_access.worker_hub_token()
    checked = acquisition.resolve(spec).preflight(spec, token=token, fetch="snapshot")
    if checked.path is not None:
        directory = Path(checked.path)
        source = str(directory)
    elif checked.repo is not None and checked.revision_resolved is not None:
        from training.acquisition.hub import download_snapshot

        directory = download_snapshot(checked.repo, checked.revision_resolved, token=token)
        source = str(checked.repo)
    else:
        return None
    return source, weights_sha256(weight_files(directory), relative_to=directory)


def save(
    session: Any,
    *,
    path: str | None,
    repo: str | None,
    revision: str | None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Load the source INTO HOST MEMORY, write it as ``import-.../step-000000``, index it.

    **No card.** A save copies and hashes weights; nothing in it computes. Until 2026-12-25 it
    took ``acquire_for_run``, which placed the 8B base onto the GPU and was refused
    ``model_placement_failed`` whenever another process held the card. It now takes
    :func:`training.tasks.acquire_on_host`, which never calls ``placement.place``.

    When the source's bytes are already saved (the id is derived from their digest) the answer
    comes from hashing the shards, before the model is loaded at all.

    Returns the checkpoint's name, directory, id and whether it already existed.
    """
    from services.checkpoints import manifest as manifest_module
    from services.checkpoints import writer
    from services.checkpoints.index import upsert_from_manifest
    from services.checkpoints.paths import checkpoint_dir
    from training import tasks

    spec = spec_for(path=path, repo=repo, revision=revision)
    peeked = peek_source(spec)
    if peeked is not None:
        early = checkpoint_dir(import_id_for(peeked[0], peeked[1]), 0, root=root)
        if (early / manifest_module.MANIFEST_NAME).is_file():
            doc = manifest_module.read(early)
            upsert_from_manifest(session, early, root=root)
            session.commit()
            log.info(
                "base already saved",
                extra={
                    "code": "save_base_already_saved",
                    "checkpoint": str(doc["name"]),
                    "source": peeked[0],
                    "source_weights_sha256": peeked[1],
                },
            )
            return {
                "checkpoint": str(doc["name"]),
                "run_id": import_id_for(peeked[0], peeked[1]),
                "step": 0,
                "path": str(early),
                "already_saved": True,
                "source_weights_sha256": peeked[1],
            }
    acquired = tasks.acquire_on_host(spec)
    record = acquired.record
    source_kind = "local_directory" if record.source_path else "hub"
    source = record.source_path or record.source_repo
    if not source:
        raise refuse(
            "save_base_source_unrecorded",
            "The acquisition recorded neither a directory nor a repository, so the saved base "
            "could not say where it came from. Nothing was written.",
        )
    if record.parent is not None:
        # The worker re-read the directory and found a miForge checkpoint the API's preflight
        # did not (the directory changed in between). Refused for the same reason.
        raise refuse(
            "save_base_already_a_checkpoint",
            f"{source} is a miForge checkpoint ({record.parent}); load or branch from it.",
            path=source,
        )
    digest = record.starting_weights_sha256
    import_id = import_id_for(source, digest)
    dest = checkpoint_dir(import_id, 0, root=root)
    existed = (dest / manifest_module.MANIFEST_NAME).is_file()
    if existed:
        doc = manifest_module.read(dest)
        name = str(doc["name"])
    else:
        imported_from = {
            "source_kind": source_kind,
            "source": source,
            "revision": record.source_revision_resolved,
            "source_weights_sha256": digest,
        }
        result = writer.write(
            acquired.module,
            acquired.tokenizer,
            dest=dest,
            fields=manifest_module.ManifestFields(
                run_id=import_id,
                step=0,
                domain=None,
                signal_source=None,
                base_model=record.base_model,
                parent=None,
                optimizer=None,
                imported_from=imported_from,
            ),
        )
        name = result.name
    upsert_from_manifest(session, dest, root=root)
    session.commit()
    log.info(
        "base saved as a checkpoint",
        extra={
            "code": "save_base_written" if not existed else "save_base_already_saved",
            "checkpoint": name,
            "source": source,
            "source_weights_sha256": digest,
        },
    )
    return {
        "checkpoint": name,
        "run_id": import_id,
        "step": 0,
        "path": str(dest),
        "already_saved": existed,
        "source_weights_sha256": digest,
    }
