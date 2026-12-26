"""Reading and pinning a run's watchlist at run start  (feature 027, FR-027.1 to FR-027.3).

**Why this is in ``services/`` and not ``training/watchlist/``.** ``training/**`` may not import
``clients`` (AC20's ``test_F1_has_no_outbound_sibling_call_site``), so the one outbound read -
through :func:`clients.activations.resolve`, the module's first production caller - happens here,
and the trainer receives a :class:`Pinned` (or a :class:`NotPinned` refusal record) and no client.

**Read once, pinned by sha256** (PD-027-4). The handoff document and the lens file are each read
once per run start. The watchlist entry's canonical sha256 and the lens file's sha256 are written
into the run log's first ``watchlist`` block; a continued run reads again and refuses
``watchlist_changed_since_start`` on any difference (FR-027.2).

**Untrusted bytes.** The lens file comes from another service: it is read into one buffer, the
sha256 is taken of that buffer and must equal a digest the handoff names, its declared size is
bounded before any member is decompressed, and it is loaded ``weights_only=True`` from that same
buffer, so the bytes checked are the bytes loaded.

**Unconfigured is normal** (S4, FR-027.1): :func:`pin` returns :class:`NotPinned` with
``watchlist_scores_not_configured`` and the run trains on, recording the refusal once.

No prompt text is read or written here; the sample is drawn in the trainer.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from core.canonical import sha256_of
from core.errors import Refusal, refuse

#: The vendored contract (byte-identical to its producer's copy; test_schema_sync.py).
HANDOFF_SCHEMA = "miworkbench-jlens-handoff-v1.json"
CAPABILITY = "watchlist_scores"
ACTION = "reading the run's watchlist and its lens"
NOT_CONFIGURED = "watchlist_scores_not_configured"
CHANGED = "watchlist_changed_since_start"
#: The most bytes a lens export may be: generous for 1+n layers of a large model, and a bound.
MAX_LENS_BYTES = 64 * 1024**3
#: The calibration scopes this scorer implements (review R1 #4). The sample is prompts only, with
#: no chat roles and no generated text, so ``all`` and ``prompt`` are the same positions (every
#: one, as the producer's test vectors score them), and ``response`` and ``last_user`` have no
#: positions to read: they are refused at pin time, never scored over the wrong window.
SCOPES = ("all", "prompt")
SCOPE_UNSUPPORTED = "watchlist_scope_unsupported"


@dataclass(frozen=True)
class NotPinned:
    """The run has a watchlist block and no watchlist could be pinned: recorded once, never
    raised."""

    code: str
    message: str


@dataclass
class Pinned:
    """A watchlist read and pinned at run start. Tensors stay in the trainer's process."""

    watchlist: str
    handoff_id: str
    definition_id: str
    aggregation: str
    layers: tuple[int, ...]
    concepts: tuple[dict[str, Any], ...]
    control_token_ids: tuple[tuple[int, ...], ...]
    lens_slug: str
    lens_identity: Mapping[str, Any] | None
    watchlist_sha256: str
    lens_sha256: str
    lens: dict[int, Any] = field(default_factory=dict, repr=False)
    #: ``calibration.scope`` (``None`` read as ``all``); only :data:`SCOPES` are pinned.
    scope: str = "all"
    #: The first token id of each test vector's ``prompt_token_ids``: the BOS rule the producer
    #: tokenized with, which the scorer follows (``training.watchlist.hook.bos_rule``).
    vector_first_ids: tuple[int, ...] = ()

    def record(self) -> dict[str, Any]:
        """What the run log's pin records: identities and digests, never a tensor or a prompt."""
        return {
            "watchlist": self.watchlist,
            "handoff_id": self.handoff_id,
            "definition_id": self.definition_id,
            "aggregation": self.aggregation,
            "layers": list(self.layers),
            "lens_slug": self.lens_slug,
            "watchlist_sha256": self.watchlist_sha256,
            "lens_sha256": self.lens_sha256,
            "scope": self.scope,
            # FR-027.5 (review R1 #5): the weights the lens was fitted on, as the handoff names it.
            "lens_identity": None if self.lens_identity is None else dict(self.lens_identity),
        }


def _schema_dir() -> Path:
    from wsp.schemas import schema_dir

    return schema_dir()


@cache
def _contract(directory: str) -> dict[str, Any]:
    path = Path(directory) / HANDOFF_SCHEMA
    if not path.is_file():
        raise refuse(
            "schema_not_vendored",
            f"The contract {HANDOFF_SCHEMA} is not at {path}; set MIFORGE_SCHEMA_DIR.",
            schema=HANDOFF_SCHEMA,
        )
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def contract() -> dict[str, Any]:
    """The vendored handoff contract, parsed once per schema directory."""
    return _contract(str(_schema_dir()))


def handoff_errors(document: Any) -> list[str]:
    """Every error of ``document`` against the contract's ``JLensHandoff`` definition."""
    from jsonschema import Draft202012Validator

    schema = contract()
    validator = Draft202012Validator({"$ref": "#/$defs/JLensHandoff", "$defs": schema["$defs"]})
    return sorted(
        f"{'/'.join(str(p) for p in e.absolute_path) or '$'}: {e.message}"
        for e in validator.iter_errors(document)
    )


def _probe(transport: Any) -> Any:
    from clients import activations

    return activations.resolve(ACTION, CAPABILITY, transport=transport)


def read_entry(
    block: Any, *, transport: Any = None
) -> tuple[dict[str, Any], dict[str, Any]] | NotPinned:
    """The handoff document and the named watchlist entry, validated; or :class:`NotPinned`.

    Raises:
        Refusal: ``watchlist_handoff_invalid``, ``watchlist_not_in_handoff``,
            ``watchlist_definition_unknown`` and the client's own refusals.
    """
    probe = _probe(transport)
    if probe is None:
        return _not_configured()
    with probe:
        document = probe.read_json(block.handoff_route)
    return document, _entry(document, block.watchlist)


def _not_configured() -> NotPinned:
    from clients import activations

    refusal = activations.not_configured_refusal("scoring this run's watchlist", CAPABILITY)
    return NotPinned(NOT_CONFIGURED, refusal.message)


def _entry(document: Mapping[str, Any], name: str) -> dict[str, Any]:
    from training.watchlist import score

    problems = handoff_errors(document)
    if problems:
        raise refuse(
            "watchlist_handoff_invalid",
            f"The handoff document does not meet {HANDOFF_SCHEMA}: {problems[:5]}. Nothing was "
            f"pinned.",
            problems=problems[:20],
        )
    score.assert_matches_contract(contract())
    entries = [e for e in document["watchlists"] if e["document"]["name"] == name]
    if len(entries) != 1:
        raise refuse(
            "watchlist_not_in_handoff",
            f"The handoff {document['handoff_id']!r} holds "
            f"{'no' if not entries else len(entries)} watchlist named {name!r}; it holds "
            f"{sorted(e['document']['name'] for e in document['watchlists'])}.",
            watchlist=name,
            handoff_id=document["handoff_id"],
        )
    entry: dict[str, Any] = entries[0]
    score.definition(entry["scoring"]["definition_id"])
    return entry


def pin(block: Any, *, transport: Any = None) -> Pinned | NotPinned:
    """Read the watchlist and its lens once, validate both, and pin them (FR-027.2)."""
    # ONE resolve per run start (FR-027.2's call count), and both reads through it.
    probe = _probe(transport)
    if probe is None:
        return _not_configured()
    with probe:
        document = probe.read_json(block.handoff_route)
        entry = _entry(document, block.watchlist)
        buf = probe.read_bytes(block.lens_route, max_bytes=MAX_LENS_BYTES)
    scoring = entry["scoring"]
    scope = scope_of(entry)
    lens_sha256 = hashlib.sha256(buf).hexdigest()
    named = {scoring["lens"]["lens_sha256"], scoring["lens"]["shipped_lens_sha256"]}
    if lens_sha256 not in named:
        raise refuse(
            "watchlist_lens_mismatch",
            "The lens file read is not the lens the watchlist was scored through: its sha256 "
            "is neither digest the handoff names. Nothing was loaded.",
            lens_sha256=lens_sha256,
            named=sorted(named),
        )
    matrices = load_lens(buf, d_model=int(document["lens"]["artifact"]["d_model"]))
    layers = tuple(int(layer) for layer in scoring["layers"])
    missing = [layer for layer in layers if layer not in matrices]
    if missing:
        raise refuse(
            "watchlist_layer_missing",
            f"The watchlist reads layers {missing} and the lens has no matrix for them.",
            layers=missing,
        )
    concepts = tuple(
        {
            "concept_index": int(c["concept_index"]),
            "token": str(c["token"]),
            "token_ids": [int(t) for t in c["token_ids"]],
        }
        for c in sorted(scoring["concepts"], key=lambda c: int(c["concept_index"]))
    )
    return Pinned(
        watchlist=block.watchlist,
        handoff_id=str(document["handoff_id"]),
        definition_id=str(scoring["definition_id"]),
        aggregation=str(scoring["window_aggregation"]),
        layers=layers,
        concepts=concepts,
        control_token_ids=tuple(
            tuple(int(t) for t in ids) for ids in scoring["control_set"]["token_ids"]
        ),
        lens_slug=str(scoring["lens"]["slug"]),
        lens_identity=document.get("weights_identity"),
        watchlist_sha256=sha256_of(entry),
        lens_sha256=lens_sha256,
        lens={layer: matrices[layer] for layer in layers},
        scope=scope,
        vector_first_ids=tuple(
            int(v["prompt_token_ids"][0]) for v in scoring["test_vectors"]["vectors"]
        ),
    )


def scope_of(entry: Mapping[str, Any]) -> str:
    """The entry's ``calibration.scope`` if this scorer implements it, else a refusal by name."""
    raw = (entry["scoring"].get("calibration") or {}).get("scope")
    scope = "all" if raw is None else str(raw)
    if scope not in SCOPES:
        raise refuse(
            SCOPE_UNSUPPORTED,
            f"The watchlist was calibrated over the {scope!r} window, and a run's sample is "
            f"prompts only, with no roles and no generated text, so miForge cannot score that "
            f"window. Nothing was pinned. Scopes scored in a run: {list(SCOPES)}.",
            scope=scope,
            supported=list(SCOPES),
        )
    return scope


def load_lens(buf: bytes, *, d_model: int) -> dict[int, Any]:
    """``{layer: [d_model, d_model] float tensor}`` from a lens file's bytes, refusing unsafe ones.

    Accepts the wrapped layout (``{"J": {layer: T}, ...}``) and the loose ``{layer: T}``; a file
    carrying both is ambiguous and refused.
    """
    import torch

    try:
        archive = zipfile.ZipFile(io.BytesIO(buf))
    except zipfile.BadZipFile:
        raise _unsafe("legacy_pickle_format") from None
    declared = sum(info.file_size for info in archive.infolist())
    if declared > len(buf):
        raise _unsafe("expansion")
    try:
        payload = torch.load(io.BytesIO(buf), weights_only=True, map_location="cpu")
    except (pickle.UnpicklingError, RuntimeError, AttributeError, ValueError):
        raise _unsafe("weights_only_refused") from None
    if not isinstance(payload, dict):
        raise _unsafe("not_a_mapping")
    loose = {k for k in payload if not isinstance(k, str) or k.isdigit()}
    inner = payload.get("J") if "J" in payload else None
    if inner is not None and loose:
        raise _unsafe("both_J_and_loose_layers")
    source = inner if isinstance(inner, dict) else {k: payload[k] for k in loose}
    out: dict[int, Any] = {}
    for key, matrix in source.items():
        try:
            layer = int(key)
        except (TypeError, ValueError):
            raise _unsafe("layer_key") from None
        shape = tuple(getattr(matrix, "shape", ()))
        if shape != (d_model, d_model) or not bool(torch.isfinite(matrix).all()):
            raise _unsafe("shape_or_non_finite")
        out[layer] = matrix.float()
    if not out:
        raise _unsafe("no_layer_matrices")
    return out


def _unsafe(reason: str) -> Refusal:
    return refuse(
        "watchlist_lens_unsafe",
        f"The lens file was refused ({reason}); nothing in it ran and nothing was pinned.",
        reason=reason,
    )


def concept_known(entry: Mapping[str, Any], concept: Any) -> bool:
    """Whether ``concept`` (a token or a concept_index) names a concept of ``entry``."""
    return _known(entry["scoring"]["concepts"], concept)


def _known(concepts: Any, concept: Any) -> bool:
    for c in concepts:
        if isinstance(concept, int) and not isinstance(concept, bool):
            if int(c["concept_index"]) == concept:
                return True
        elif str(c["token"]) == str(concept):
            return True
    return False


def assert_concept_known(concepts: Any, concept: Any, *, watchlist: str) -> None:
    """Refuse ``watchlist_concept_unknown`` when ``concept`` names none of ``concepts``.

    Checked at validation and again when the run pins (review R1 #7): the exports may have moved
    between the two reads, and a condition naming no concept would never fire.
    """
    if _known(concepts, concept):
        return
    known = [c["token"] for c in concepts]
    raise refuse(
        "watchlist_concept_unknown",
        f"The watchlist_limit names concept {concept!r}, which watchlist {watchlist!r} does not "
        f"hold. Its concepts: {known}.",
        concept=concept,
        known=known,
    )


def assert_unchanged(first: Mapping[str, Any], now: Pinned) -> None:
    """Refuse ``watchlist_changed_since_start`` when a continued run's re-read differs
    (FR-027.2)."""
    for key in ("watchlist_sha256", "lens_sha256"):
        if first.get(key) != getattr(now, key):
            raise refuse(
                CHANGED,
                f"The watchlist this run started with has changed ({key} was "
                f"{first.get(key)!r}, now {getattr(now, key)!r}). Scores before and after would "
                f"not be comparable, so the continued run does not score against it. Start a "
                f"new run to score the changed watchlist.",
                field=key,
                pinned=first.get(key),
                now=getattr(now, key),
            )


__all__ = [
    "CAPABILITY",
    "CHANGED",
    "NOT_CONFIGURED",
    "SCOPES",
    "SCOPE_UNSUPPORTED",
    "NotPinned",
    "Pinned",
    "assert_concept_known",
    "assert_unchanged",
    "concept_known",
    "contract",
    "handoff_errors",
    "load_lens",
    "pin",
    "read_entry",
    "scope_of",
]
