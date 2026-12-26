"""Load a model from a Hugging Face repo  (R-02.46 case 1; FR-001.4).

**The resolved revision is recorded, not only the requested one.** A branch name moves;
the commit it pointed at when the run started is what was actually trained. Dropping the
resolved value makes FR-001.4's criterion - *a second run against the same repo and
revision records an identical starting hash* - unverifiable, and it makes a moved branch a
silent change of what is being trained. That is why the revision is resolved to a commit
**first**, before anything is downloaded.

## One call site, and the Hub is not a sibling

Every outbound Hub call in miForge is in this module. ADR-010's one-outbound-call-site
discipline is written for optional *siblings*, and the Hub is not one - it is an external
dependency (BRD-02 section 2a). The discipline is borrowed anyway for two practical
reasons: the fake in the tests has one seam to replace, and **a Hub failure must be
reported as a Hub failure** (E-4). Reporting an unreachable Hub as ``millm_not_configured``
or as a generic "sibling unavailable" sends the operator to the wrong machine entirely.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from core.errors import refuse
from training.acquisition.base import (
    AcquiredModel,
    AcquisitionMode,
    AcquisitionRecord,
    AcquisitionSpec,
    Availability,
    SourceKind,
    lineage_for_first_load,
    ml_runtime_availability,
)
from training.acquisition.digest import weights_sha256
from training.acquisition.dtype_gate import assert_trainable, collect_weight_dtypes
from training.acquisition.local_dir import (
    param_count_from_headers,
    read_config,
    require_tokenizer_at_root,
    weight_files,
)
from training.acquisition.placement import host_only, place

#: The default when the operator names no revision. Recorded as the *requested* value so
#: the record never implies a precision the request did not have, while the resolved commit
#: carries the precision that matters.
DEFAULT_REVISION = "main"


def _scrub(exc: BaseException, secret: str) -> None:
    """Remove ``secret`` from ``exc`` and its chain, in place, keeping the exception's type.

    The refusals below quote ``{exc}``; a Hub error that ever echoed the credential would carry
    it into an answer, a log line and a traceback. The type is kept because the callers branch
    on its name (``RevisionNotFound``, ``GatedRepo``...).
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        current.args = tuple(
            arg.replace(secret, "<redacted>") if isinstance(arg, str) else arg
            for arg in current.args
        )
        current = current.__cause__ or current.__context__


class _Credentialed:
    """``huggingface_hub`` with every call's ``token=`` passed through the one credential helper.

    :func:`services.hub_access.credential` decides the value (the HF token setting): ``False``
    stays anonymous, ``None`` (the operator's request) becomes the token saved on the Settings
    page or falls through to ``HF_TOKEN`` and the token file. Every Hub call in miForge goes
    through :func:`_hub`, so this is the single seam - removing it makes the saved token
    unused, and ``tests/integration/test_hf_token_setting.py`` goes red.
    """

    def __init__(self, module: Any) -> None:
        self._module = module

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._module, name)
        if not callable(attr) or isinstance(attr, type):
            return attr

        def call(*args: Any, **kwargs: Any) -> Any:
            from services import hub_access

            secret: str | None = None
            if "token" in kwargs:
                kwargs["token"] = hub_access.credential(kwargs["token"])
                if isinstance(kwargs["token"], str):
                    secret = kwargs["token"]
            try:
                return attr(*args, **kwargs)
            except Exception as exc:
                if secret:
                    _scrub(exc, secret)
                raise

        return call


def _hub() -> Any:
    """Import ``huggingface_hub``, refusing by name when it is absent.

    Lazy for the same reason as torch (ADR-023): the whole non-GPU surface of this feature,
    including every refusal path, must import on a machine without the ML wheels. Answered
    wrapped in :class:`_Credentialed`, so every call carries the credential the HF token
    setting decides.
    """
    try:
        import huggingface_hub
    except ImportError as exc:
        raise refuse(
            "ml_runtime_unavailable",
            "huggingface_hub is not installed in this process, so a Hub model cannot be "
            "fetched. A local directory load and everything else in miForge work without "
            "it.",
            detail=str(exc),
        ) from exc
    return _Credentialed(huggingface_hub)


def _token_note(token: bool | str | None) -> str:
    """For the operator's request (``None``), the note that a saved token could not be opened
    here (:func:`services.hf_token.unopenable_note`); ``""`` for an agent or when it opened."""
    if token is not None:
        return ""
    try:
        from services import hf_token

        return hf_token.unopenable_note()
    except Exception:  # a refusal must never fail while explaining itself
        return ""


def whoami(*, token: bool | str | None) -> Any:
    """Who ``token`` belongs to (the HF token setting's Test). Raises the Hub's error."""
    return _hub().whoami(token=token)


def repo_access(repo: str, *, token: bool | str | None) -> None:
    """Return when ``token`` may read ``repo`` (gated repositories included); else raise."""
    _hub().auth_check(repo_id=repo, token=token)


def resolve_revision(repo: str, revision: str, *, token: bool | None) -> str:
    """Resolve a branch, tag or commit to **the commit** (FR-001.4, E-3).

    ``token`` is required (017-D24): ``False`` sends no credential (an agent's request),
    ``None`` the process's implicit one (the operator's). See ``services/hub_access.py``.

    Raises:
        Refusal: ``model_revision_not_found`` naming the repo **and** the revision asked
            for - E-3's requirement - so the operator can tell a typo'd branch from a
            typo'd repo; ``model_fetch_failed`` naming **the Hub** when it cannot be
            reached at all (E-4).
    """
    hub = _hub()
    try:
        info = hub.repo_info(repo_id=repo, revision=revision, token=token)
    except Exception as exc:  # the hub raises a family of errors; all are refusals here
        name = type(exc).__name__
        if "RevisionNotFound" in name:
            raise refuse(
                "model_revision_not_found",
                f"The repo {repo!r} exists but has no revision {revision!r}. Name a branch, "
                f"tag or commit that exists in it.",
                repo=repo,
                revision=revision,
            ) from exc
        if "RepositoryNotFound" in name or "GatedRepo" in name or "EntryNotFound" in name:
            raise refuse(
                "model_revision_not_found",
                f"The Hugging Face Hub has no accessible repo {repo!r} (asked at revision "
                f"{revision!r}). Check the repo id, and whether it needs a token."
                f"{_token_note(token)}",
                repo=repo,
                revision=revision,
            ) from exc
        raise refuse(
            "model_fetch_failed",
            f"The Hugging Face Hub could not be reached while resolving {repo!r} at "
            f"{revision!r}: {exc}. This is the Hub, not another suite app - no "
            f"miForge integration is involved and nothing in miForge is misconfigured."
            f"{_token_note(token)}",
            repo=repo,
            revision=revision,
        ) from exc

    commit = getattr(info, "sha", None)
    if not commit:
        # No default. A record whose resolved revision was fabricated from the requested
        # one would read as a pinned commit while describing a moving branch.
        raise refuse(
            "model_revision_not_found",
            f"The Hub returned no commit sha for {repo!r} at {revision!r}, so the revision "
            f"actually trained could not be recorded. Refusing rather than recording the "
            f"requested name as though it were a commit.",
            repo=repo,
            revision=revision,
        )
    return str(commit)


def download_snapshot(
    repo: str,
    commit: str,
    *,
    allow_patterns: Sequence[str] | None = None,
    token: bool | None,
) -> Path:
    """Fetch the repo at an exact commit and return the local directory.

    Pinned to the resolved commit rather than the requested branch, so a branch that moves
    between resolution and download cannot change what is trained.

    ``allow_patterns`` narrows the fetch to the files that match. A ``load`` passes none,
    because it trains the weights and needs the whole repository; a ``create`` run's
    tokenizer passes the tokenizer's own file names, so naming a model repository as the
    tokenizer source fetches a few kilobytes rather than every weight shard in it.
    """
    hub = _hub()
    try:
        if allow_patterns is None:
            local = hub.snapshot_download(repo_id=repo, revision=commit, token=token)
        else:
            local = hub.snapshot_download(
                repo_id=repo, revision=commit, allow_patterns=list(allow_patterns), token=token
            )
    except Exception as exc:
        raise refuse(
            "model_fetch_failed",
            f"Fetching {repo!r} at {commit} from the Hugging Face Hub failed: {exc}. "
            f"The Hub is an external service, not another suite app.{_token_note(token)}",
            repo=repo,
            revision=commit,
        ) from exc
    return Path(local)


def remote_weights(repo: str, commit: str, *, token: bool | None) -> tuple[int, set[str]]:
    """The parameter count and the declared dtypes of ``repo`` at ``commit``, from its
    safetensors headers, **without downloading the weights**.

    The budget preview needs a Hub model's size before anything is fetched: a start
    downloads the snapshot in pre-flight, but a preview that fetched gigabytes to answer
    "will it fit" would be the slowest button on the screen. The Hub serves each shard's
    header by range request, and those headers are the same ones a local load reads, so the
    count goes through the one counting rule, :func:`local_dir.param_count_from_shapes`.

    Raises:
        Refusal: ``model_weights_format_unsupported`` when the repository has no safetensors
            weights (a start would refuse the same files); ``model_fetch_failed`` naming the
            Hub when it cannot be read.
    """
    from training.acquisition.local_dir import param_count_from_shapes

    hub = _hub()
    try:
        metadata = hub.get_safetensors_metadata(repo_id=repo, revision=commit, token=token)
    except Exception as exc:  # the hub raises a family of errors; all are refusals here
        if "NotASafetensorsRepo" in type(exc).__name__:
            raise refuse(
                "model_weights_format_unsupported",
                f"{repo!r} at {commit} has no safetensors weights. miForge reads safetensors "
                f"only, so this repository cannot be loaded or estimated.",
                repo=repo,
                revision=commit,
            ) from exc
        raise refuse(
            "model_fetch_failed",
            f"The Hugging Face Hub could not be read for {repo!r} at {commit}: {exc}. This "
            f"is the Hub, not another suite app.{_token_note(token)}",
            repo=repo,
            revision=commit,
        ) from exc
    tensors = [
        tensor for file in metadata.files_metadata.values() for tensor in file.tensors.values()
    ]
    # The dtypes as the files spell them (``BF16``, ``F16``, ``I8``...), which is the
    # spelling the dtype gate reads from a local shard's header.
    dtypes = {str(tensor.dtype) for tensor in tensors}
    return param_count_from_shapes(tensor.shape for tensor in tensors), dtypes


def remote_config(repo: str, commit: str, *, token: bool | None) -> dict[str, Any]:
    """``config.json`` of ``repo`` at ``commit``, fetched alone (a few kilobytes).

    Raises:
        Refusal: ``model_fetch_failed`` naming the Hub; ``model_source_incomplete`` /
            ``architecture_config_invalid`` from the same reader a local load uses.
    """
    from training.acquisition.local_dir import CONFIG_FILE, read_config

    hub = _hub()
    try:
        local = hub.hf_hub_download(
            repo_id=repo, filename=CONFIG_FILE, revision=commit, token=token
        )
    except Exception as exc:
        raise refuse(
            "model_fetch_failed",
            f"{CONFIG_FILE} could not be fetched from {repo!r} at {commit}: {exc}. This is "
            f"the Hub, not another suite app.{_token_note(token)}",
            repo=repo,
            revision=commit,
        ) from exc
    return read_config(Path(local).parent)


def remote_files(repo: str, commit: str, *, token: bool | None) -> list[str]:
    """Every file path in ``repo`` at ``commit``, listed without downloading any of them.

    The New run form's "Check" button reads this to say whether a repository carries a
    tokenizer (or a config and weights) **at its root** before a run is defined against it,
    rather than after the snapshot has been fetched at the start.

    Raises:
        Refusal: ``model_fetch_failed`` naming the Hub when the listing cannot be read.
    """
    hub = _hub()
    try:
        files = hub.list_repo_files(repo_id=repo, revision=commit, token=token)
    except Exception as exc:
        raise refuse(
            "model_fetch_failed",
            f"The file list of {repo!r} at {commit} could not be read from the Hugging Face "
            f"Hub: {exc}. This is the Hub, not another suite app.{_token_note(token)}",
            repo=repo,
            revision=commit,
        ) from exc
    return [str(name) for name in files]


class HubAcquirer:
    """``load`` from a Hugging Face repo id and revision (FR-001.4)."""

    @property
    def mode(self) -> AcquisitionMode:
        return AcquisitionMode.LOAD

    def available(self) -> Availability:
        """Whether the Hub client is installed. **Does not probe the network.**

        The protocol forbids a network call here: ``GET /api/v1/models/sources`` answers
        with no run in hand and must answer instantly, and an unreachable Hub is a *run*
        failure (E-4), not a build-level unavailability.
        """
        runtime = ml_runtime_availability("load a model from a Hugging Face repo")
        if not runtime.available:
            return runtime
        try:
            import huggingface_hub  # noqa: F401
        except ImportError:
            return Availability(
                available=False,
                reason="ml_runtime_unavailable",
                message=(
                    "huggingface_hub is not installed in this process, so a model cannot "
                    "be fetched from the Hub. A local directory load is unaffected."
                ),
                unavailable_capabilities=("load from a Hugging Face repo",),
            )
        return Availability(available=True)

    def preflight(
        self, spec: AcquisitionSpec, *, token: bool | None, fetch: Literal["metadata", "snapshot"]
    ) -> AcquisitionSpec:
        """Resolve the revision, then run the local directory's whole gate.

        ``fetch`` is keyword-only with **no default** (017 FR-017.34, A42), so a caller that
        does not choose fails with a ``TypeError`` instead of downloading:

        - ``"snapshot"`` (the operator's validate and define, and the worker under its lease):
          fetch the whole snapshot, then read the config, the shards' headers and the
          tokenizer from disk. Still before the GPU lease and before any VRAM: a download is
          bytes on a disk, not an allocation.
        - ``"metadata"`` (every API-process pre-flight for an agent): read only what the budget
          path reads - ``config.json``, the safetensors header by range request, the file list
          - and run the same dtype gate and tokenizer-at-root check on them. No weight file is
          fetched whole before the operator has approved the run.
        """
        if spec.repo is None:
            raise refuse(
                "model_source_missing",
                "A Hub load needs a repo id. Refusing rather than defaulting to a repo the "
                "operator did not name.",
            )
        # The default is named explicitly rather than left blank: a blank "requested"
        # field reads as though no revision was asked for, which is a different fact.
        requested = spec.revision or DEFAULT_REVISION
        commit = resolve_revision(spec.repo, requested, token=token)
        if fetch == "metadata":
            return self._preflight_metadata(spec, commit, token=token)
        directory = download_snapshot(spec.repo, commit, token=token)

        config = read_config(directory)
        shards = weight_files(directory)
        require_tokenizer_at_root(directory)
        assert_trainable(config, collect_weight_dtypes(shards), source=f"{spec.repo}@{commit}")

        return spec.model_copy(
            update={
                # The request is left where it was; the commit lands beside it. See
                # AcquisitionSpec.revision_resolved for why these are two fields.
                "revision_resolved": commit,
                "param_count": param_count_from_headers(shards),
            }
        )

    @staticmethod
    def _preflight_metadata(
        spec: AcquisitionSpec, commit: str, *, token: bool | None
    ) -> AcquisitionSpec:
        """The same gate as the snapshot path, read from the Hub's metadata only (A42)."""
        from training.acquisition.local_dir import TOKENIZER_CANDIDATES

        assert spec.repo is not None  # the caller's check
        config = remote_config(spec.repo, commit, token=token)
        count, dtypes = remote_weights(spec.repo, commit, token=token)
        files = remote_files(spec.repo, commit, token=token)
        # The same two refusals `require_tokenizer_at_root` raises for a local directory, read
        # off the file list instead of the disk.
        if not any(name in files for name in TOKENIZER_CANDIDATES):
            nested = [f"tokenizer/{name}" for name in TOKENIZER_CANDIDATES]
            if any(name in files for name in nested):
                raise refuse(
                    "model_tokenizer_not_at_root",
                    f"{spec.repo!r} at {commit} keeps its tokenizer files in a tokenizer/ "
                    f"subdirectory. A standard Hugging Face repository carries them at the root, "
                    f"and a subdirectory layout cannot be loaded by transformers, vLLM, TGI or "
                    f"miServer's loader.",
                    repo=spec.repo,
                    revision=commit,
                )
            raise refuse(
                "model_source_incomplete",
                f"{spec.repo!r} at {commit} carries none of {list(TOKENIZER_CANDIDATES)} at its "
                f"root. miForge does not train a tokenizer; the model must come with one.",
                repo=spec.repo,
                revision=commit,
                missing=list(TOKENIZER_CANDIDATES),
            )
        assert_trainable(config, dtypes, source=f"{spec.repo}@{commit}")
        return spec.model_copy(update={"revision_resolved": commit, "param_count": count})

    def acquire(
        self, spec: AcquisitionSpec, *, token: bool | None, place_on_card: bool = True
    ) -> AcquiredModel:
        """Load the fetched snapshot into this process.

        ``spec.revision`` is the **resolved commit** by the time this runs - preflight
        replaced it - so the snapshot is addressed by commit and the record carries both
        the request and the resolution.
        """
        from training.acquisition.local_dir import _load_pretrained

        if spec.repo is None or spec.revision_resolved is None:
            raise refuse(
                "acquisition_preflight_skipped",
                "acquire() was called without a resolved commit. Call preflight() first: "
                "it is where the revision becomes a commit, and the commit is the only "
                "honest thing to record as what was trained.",
            )

        commit = spec.revision_resolved
        directory = download_snapshot(spec.repo, commit, token=token)
        config = read_config(directory)
        shards = weight_files(directory)
        dtype_name = assert_trainable(
            config, collect_weight_dtypes(shards), source=f"{spec.repo}@{commit}"
        )
        module, tokenizer = _load_pretrained(directory, dtype_name)
        # ONTO THE LEASED CARD, for the same reason as the local directory it shares
        # `_load_pretrained` with: the loader leaves every tensor in host memory.
        # ``place_on_card=False`` (a saved base, 2026-12-25): host memory, and no card is touched.
        placed = place(module, spec.gpu_request) if place_on_card else host_only()

        identity = f"hf:{spec.repo}@{commit}"
        base_model, parent = lineage_for_first_load(model_identity=identity)
        return AcquiredModel(
            module=module,
            tokenizer=tokenizer,
            record=AcquisitionRecord(
                mode=AcquisitionMode.LOAD,
                source_kind=SourceKind.HUB,
                source_repo=spec.repo,
                # Both halves. The requested name may have been a branch; the resolved
                # commit is what was trained, and only recording both makes a repeated run
                # comparable (FR-001.4, and the mutation that drops this field).
                source_revision_requested=spec.revision or DEFAULT_REVISION,
                source_revision_resolved=commit,
                starting_weights_sha256=weights_sha256(shards, relative_to=directory),
                base_model=base_model,
                parent=parent,
                param_count=spec.param_count or param_count_from_headers(shards),
                device_kind=placed.device_kind,
                device_uuid=placed.device_uuid,
                device_placement_reason=placed.reason,
            ),
            device_uuid=placed.device_uuid,
        )
