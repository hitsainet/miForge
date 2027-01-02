"""D-026-F2: fetch the lens a profile names from its Hugging Face repo, verified by digest.

A profile names its lens by ``lens_sha256`` (the digest of the file the inference server
received). A ``jacobian_pullback`` direction basis needs the lens matrix, so miForge downloads the
lens file from the Hub publication miWorkbench records for that digest and checks its
SHA-256 against the profile's digest before anything reads it. Fail-closed by name:

* ``fold_lens_digest_missing``: the profile carries no lens digest, so nothing can be verified;
* ``fold_lens_location_unknown``: no Hub publication of that digest (with a commit, one lens
  file);
* ``fold_lens_fetch_failed``: the Hub did not serve the file;
* ``fold_lens_digest_mismatch``: the fetched bytes are not the lens the profile serves.

The Hub location comes from miWorkbench's publications answer, pinned by
``shipped_lens_sha256`` (coordinator F7 decision, 2026-12-19; the lens document's kind is frozen).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.errors import refuse

LENS_DIGEST_MISSING = "fold_lens_digest_missing"
LENS_LOCATION_UNKNOWN = "fold_lens_location_unknown"
LENS_FETCH_FAILED = "fold_lens_fetch_failed"
LENS_DIGEST_MISMATCH = "fold_lens_digest_mismatch"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CHUNK = 1 << 20


@dataclass(frozen=True)
class LensLocation:
    repo_id: str
    filename: str
    revision: str = "main"


def lens_location(
    publications: Sequence[Mapping[str, Any]], lens_sha256: Any, slug: str | None = None
) -> LensLocation:
    """The Hub location of the lens the profile names, from miWorkbench's publications answer
    (``GET /jlens/artifacts/{slug}/publications``; the lens document carries no Hub location, its
    kind is frozen by D26). Pinned by digest (the operator's "Hub by digest" ruling): the newest
    publication whose ``shipped_lens_sha256`` is the profile's lens digest, at its recorded commit;
    the file is its ``*_jacobian_lens.pt`` under ``path_in_repo``. No such publication, or one the
    Hub gave no commit, refuses :data:`LENS_LOCATION_UNKNOWN`."""
    matching = [
        p
        for p in publications
        if isinstance(p, Mapping) and lens_sha256 and p.get("shipped_lens_sha256") == lens_sha256
    ]
    if not matching:
        raise refuse(
            LENS_LOCATION_UNKNOWN,
            "miWorkbench records no Hub publication of the lens the profile names (by its "
            "SHA-256), so it cannot be fetched. Publish the lens to the Hub first.",
            slug=slug,
            lens_sha256=lens_sha256,
        )
    pub = max(matching, key=lambda p: str(p.get("published_at") or ""))
    repo, revision = pub.get("repo"), pub.get("revision")
    files = [f for f in pub.get("files") or () if str(f).endswith("_jacobian_lens.pt")]
    if not isinstance(repo, str) or not repo or not revision or len(files) != 1:
        raise refuse(
            LENS_LOCATION_UNKNOWN,
            "The lens's Hub publication names no repo, no commit, or not exactly one lens file.",
            slug=slug,
            repo=repo,
            revision=revision,
            files=list(pub.get("files") or ()),
        )
    prefix = str(pub.get("path_in_repo") or "").strip("/")
    name = str(files[0]).lstrip("/")
    filename = name if not prefix or name.startswith(prefix + "/") else f"{prefix}/{name}"
    return LensLocation(repo_id=repo, filename=filename, revision=str(revision))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _hub_download(location: LensLocation) -> Path:
    from training.acquisition.hub import _hub

    hub = _hub()
    return Path(
        hub.hf_hub_download(
            repo_id=location.repo_id,
            filename=location.filename,
            revision=location.revision,
            # 017-D24: the operator's credential (None -> the saved HF token, then HF_TOKEN, then
            # the token file; services/hub_access.credential); a fold runs only once the
            # operator approved it, and a published lens may sit in a private repo.
            token=None,
        )
    )


def fetch_lens(
    profile: Mapping[str, Any],
    location: LensLocation,
    *,
    download: Callable[[LensLocation], Path] | None = None,
) -> Path:
    """Download the lens and return its path only when its SHA-256 is the profile's digest."""
    expected = profile.get("lens_sha256")
    if not isinstance(expected, str) or not _SHA256.match(expected.lower()):
        raise refuse(
            LENS_DIGEST_MISSING,
            "The profile carries no lens SHA-256, so the lens it serves cannot be verified.",
            profile_id=profile.get("id"),
        )
    try:
        path = (download or _hub_download)(location)
    except Exception as exc:
        if getattr(exc, "code", None) == "ml_runtime_unavailable":
            raise
        raise refuse(
            LENS_FETCH_FAILED,
            f"{location.filename} could not be fetched from {location.repo_id!r} at "
            f"{location.revision}: {type(exc).__name__}. This is the Hub, not another suite app.",
            repo_id=location.repo_id,
            revision=location.revision,
        ) from exc
    actual = file_sha256(path)
    if actual != expected.lower():
        raise refuse(
            LENS_DIGEST_MISMATCH,
            "The lens fetched from the Hub is not the lens the profile serves.",
            repo_id=location.repo_id,
            revision=location.revision,
            expected_sha256=expected.lower(),
            actual_sha256=actual,
        )
    return path
