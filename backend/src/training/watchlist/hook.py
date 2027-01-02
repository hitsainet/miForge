"""The boundary hook that scores a run on its watchlist  (feature 027, FR-027.4 to FR-027.6; IC-2).

:class:`WatchlistScorer` is what ``BoundaryContext.score_watchlist`` calls in the evaluation phase,
after ``ctx.evaluate`` and before the save. It runs the **fixed** sample (drawn once, here, with
the recorded seed: M10) through the run's current weights, reads the residual at the output of each
watched decoder block (a 0-based block index), applies the pinned lens and the run's **current**
unembedding (PD-027-2), and scores each concept by the watchlist's definition.

Each call writes one ``watchlist`` block to the run log (the record) and one row per concept to
``mf_watchlist_scores`` (the index ``watchlist_limit`` reads). No manifest is touched (FR-027.5).

**Freshness is by weights identity** (FR-027.6): ``lens_fresh`` is
``weights_identity.compare(lens identity, current identity)["check"] == "match"``, where the
current identity is the acquired weights' identity with ``commits_since_load`` set to the steps
taken since acquisition (a saved base of a Hub revision is identified as that Hub load:
:func:`hub_root_of`). After the first optimizer step it is ``stale`` by construction, and the
block says "read through the lens of <identity>". Never derived from a digest.

**No prompt text leaves this module** (ADR-020; FR security 2.4): the block and the rows carry the
sample's part, split, size, seed and a digest of the drawn sample, and numbers.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.errors import refuse
from training import run_log
from training.watchlist import score as scoring
from training.watchlist.tables import WATCHLIST_SCORES

BLOCK = "watchlist"
SCALE = "lens logit difference: concept minus mean control (no final norm), mean over layers"


def draw_sample(prompts: Sequence[str], *, size: int, seed: int) -> list[str]:
    """The fixed sample: ``size`` prompts drawn once with ``seed``, in a stable order (M10)."""
    if not prompts:
        raise refuse(
            "watchlist_sample_empty",
            "The watchlist sample's part resolved to zero prompts, so there is nothing to score.",
        )
    if size >= len(prompts):
        return list(prompts)
    chosen = sorted(random.Random(seed).sample(range(len(prompts)), size))
    return [prompts[i] for i in chosen]


def bos_rule(vector_first_ids: Sequence[int], bos_token_id: Any) -> str:
    """How the sample is tokenized so it matches the producer's test vectors (review R1 #4).

    The producer scores every position of each test vector's ``prompt_token_ids``, BOS included
    when its tokenizer added one. So: when every vector starts with the tokenizer's BOS id the
    sample does too (``prepend``, if the tokenizer did not add it); when none does, a leading BOS
    is dropped (``strip``); with no BOS id or no vectors the tokenizer's own output is used
    (``as_tokenized``). Vectors that disagree are refused: no rule would match them all.
    """
    if bos_token_id is None or not vector_first_ids:
        return "as_tokenized"
    starts = {int(first) == int(bos_token_id) for first in vector_first_ids}
    if starts == {True}:
        return "prepend"
    if starts == {False}:
        return "strip"
    raise refuse(
        "watchlist_bos_rule_ambiguous",
        "Some of the watchlist's test vectors start with the tokenizer's BOS token and some do "
        "not, so no one tokenization matches how the watchlist was scored. Nothing was scored.",
        bos_token_id=int(bos_token_id),
    )


def apply_bos_rule(ids: Sequence[int], rule: str, bos_token_id: Any) -> list[int]:
    """``ids`` under :func:`bos_rule`'s ``rule``; never empty."""
    out = [int(i) for i in ids]
    if rule == "prepend" and out[:1] != [int(bos_token_id)]:
        return [int(bos_token_id), *out]
    if rule == "strip" and len(out) > 1 and out[0] == int(bos_token_id):
        return out[1:]
    return out


def scope_mask(scope: str, n: int) -> list[bool]:
    """The positions ``scope`` scores in a prompt-only sample: every one, BOS included, as the
    producer's test vectors are scored. Only the pinned scopes reach here
    (``services.watchlist_source.SCOPES``); any other is refused rather than read as ``all``."""
    if scope not in ("all", "prompt"):
        raise refuse(
            "watchlist_scope_unsupported",
            f"The watchlist's {scope!r} window cannot be scored on a prompt-only sample.",
            scope=scope,
        )
    return [True] * n


def decoder_layers(module: Any) -> Any:
    """The model's decoder block list, found by its length equalling the config's layer count."""
    import torch

    config = getattr(module, "config", None)
    count = getattr(config, "num_hidden_layers", None) or getattr(config, "n_layer", None)
    for candidate in module.modules():
        if isinstance(candidate, torch.nn.ModuleList) and count and len(candidate) == int(count):
            return candidate
    raise refuse(
        "watchlist_hook_point_unsupported",
        "The run's model has no decoder block list miForge can hook, so the residual at the "
        "watchlist's layers cannot be read for this architecture.",
        architecture=type(module).__name__,
    )


def hub_root_of(record: Any) -> tuple[str, str] | None:
    """The Hub ``(repo, revision)`` a loaded checkpoint's bytes ARE, or ``None``.

    True only of a saved base (024 11.2: the one writer of ``imported_from``) saved from a Hub
    repository at a resolved 40-hex revision, with no parent, whose recorded ``weights_sha256``
    equals the digest of the bytes this run just loaded: weights no step has changed since they
    left the Hub. Any unreadable or absent field answers ``None`` (never a false match).
    """
    if str(getattr(record, "source_kind", "")) != "local_dir" or not getattr(
        record, "parent", None
    ):
        return None
    path = getattr(record, "source_path", None)
    if not path:
        return None
    try:
        from services.checkpoints import manifest as manifest_module

        doc = manifest_module.read(Path(path))
    except Exception:  # an unreadable manifest identifies nothing
        return None
    source = doc.get("imported_from")
    if not isinstance(source, Mapping) or source.get("source_kind") != "hub":
        return None
    revision, repo = source.get("revision"), source.get("source")
    if not (isinstance(revision, str) and len(revision) == 40 and isinstance(repo, str) and repo):
        return None
    if doc.get("parent") is not None:
        return None
    # The manifest hashes the one weights file; a load hashes {"weights": {name: file hash}}
    # over the shards it read (acquisition.digest). The saved base writes exactly one file, so
    # its load digest is derivable from the manifest: equal means these are its bytes.
    weights = doc.get("weights_sha256")
    if not weights:
        return None
    from core.canonical import sha256_of
    from services.checkpoints.writer import WEIGHTS_NAME

    loaded = sha256_of({"weights": {WEIGHTS_NAME: str(weights)}})
    if loaded != getattr(record, "starting_weights_sha256", None):
        return None
    return repo, revision


def identity_of(record: Any, module: Any) -> dict[str, Any]:
    """The acquired weights' identity, in the shared shape, with a reason for each unread field.

    A saved base of a Hub revision (:func:`hub_root_of`) is identified as that Hub load, so a
    lens fitted on the revision reads fresh at step 0 (and stale after the first step).
    """
    root = hub_root_of(record)
    kind = "hub" if root else str(getattr(record, "source_kind", ""))
    revision = getattr(record, "source_revision_resolved", None)
    unrecorded: dict[str, str] = {"weights_sha256": "counted_not_hashed"}
    if root:
        revision = root[1]
        unrecorded["weights_sha256"] = "hub_identified_by_revision"
    if not (isinstance(revision, str) and len(revision) == 40):
        revision = None
        unrecorded["revision"] = "revision_unrecorded"
    origin = {"hub": "hub", "local_dir": "checkpoint"}.get(kind)
    if origin is None:
        unrecorded["origin"] = "instantiated"
    dtype = None
    for parameter in getattr(module, "parameters", lambda: iter(()))():
        dtype = {
            "torch.bfloat16": "bfloat16",
            "torch.float16": "float16",
            "torch.float32": "float32",
        }.get(str(parameter.dtype))
        break
    if dtype is None:
        unrecorded["dtype"] = "dtype_unrecorded"
    unrecorded["quantization"] = "unquantized"
    return {
        "repo_id": (
            root[0]
            if root
            else str(getattr(record, "source_repo", None) or getattr(record, "base_model", ""))
        ),
        "revision": revision,
        "quantization": None,
        "dtype": dtype,
        "origin": origin,
        "weights_sha256": None,
        "base": None,
        "commits_since_load": 0,
        "unrecorded": unrecorded,
    }


def freshness(
    lens_identity: Mapping[str, Any] | None, current: Mapping[str, Any]
) -> dict[str, Any]:
    """``lens_fresh`` and its sentence, from :func:`services.weights_identity.compare`
    (FR-027.6)."""
    from services.weights_identity import compare

    check = compare(lens_identity, current)["check"]
    fresh = check == "match"
    who = (
        "unrecorded weights"
        if not lens_identity
        else (f"{lens_identity.get('repo_id')}@{lens_identity.get('revision') or 'unrecorded'}")
    )
    sentence = None if fresh else f"read through the lens of {who}"
    if check == "not_checked":
        sentence = f"read through the lens of {who}; the weights identity was not checked"
    return {"lens_check": check, "lens_fresh": fresh, "sentence": sentence}


class WatchlistScorer:
    """Scores one run's watchlist at a boundary. Built once per run; the sample is fixed here."""

    def __init__(
        self,
        pinned: Any,
        *,
        module: Any,
        tokenizer: Any,
        prompts: Sequence[str],
        sample: Mapping[str, Any],
        run_id: str,
        log_path: Path | None,
        session: Any,
        base_identity: Mapping[str, Any],
        start_step: int = 0,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.pinned = pinned
        self.module = module
        self.run_id = run_id
        self.log_path = log_path
        self.session = session
        self.base_identity = dict(base_identity)
        self.start_step = start_step
        self.now = now or (lambda: datetime.now(UTC))
        self.spec = scoring.definition(pinned.definition_id)
        drawn = draw_sample(list(prompts), size=int(sample["size"]), seed=int(sample["seed"]))
        bos_id = getattr(tokenizer, "bos_token_id", None)
        self.bos_rule = bos_rule(tuple(getattr(pinned, "vector_first_ids", ())), bos_id)
        self.scope = str(getattr(pinned, "scope", "all"))
        self.sample_record = {
            "part_id": str(sample["part_id"]),
            "split": sample.get("split"),
            "size": int(sample["size"]),
            "seed": int(sample["seed"]),
            "n": len(drawn),
            "sample_sha256": hashlib.sha256("\n\x00".join(drawn).encode("utf-8")).hexdigest(),
            "scope": self.scope,
            "bos_rule": self.bos_rule,
        }
        self.token_ids = [
            apply_bos_rule(tokenizer(text)["input_ids"], self.bos_rule, bos_id) for text in drawn
        ]
        self.layers = decoder_layers(module)
        self.calls = 0

    def current_identity(self, step: int) -> dict[str, Any]:
        return {**self.base_identity, "commits_since_load": max(0, step - self.start_step)}

    def scores(self) -> list[float]:
        """Per concept, the mean over the sample of each prompt's window score (window ``all``)."""
        import torch

        pinned = self.pinned
        w_u = self.module.get_output_embeddings().weight
        w_rows = scoring.unembedding_rows(
            w_u.detach(),
            [c["token_ids"] for c in pinned.concepts],
            pinned.control_token_ids if self.spec.uses_controls else (),
        )
        captured: dict[int, Any] = {}

        def capture(layer: int) -> Callable[..., None]:
            def hook(_module: Any, _inputs: Any, output: Any) -> None:
                hidden = output[0] if isinstance(output, tuple) else output
                captured[layer] = hidden[0].detach()

            return hook

        handles = [
            self.layers[layer].register_forward_hook(capture(layer)) for layer in pinned.layers
        ]
        totals = torch.zeros(len(pinned.concepts), dtype=torch.float32)
        was_training = bool(getattr(self.module, "training", False))
        try:
            self.module.eval()
            device = w_u.device
            with torch.no_grad():
                for ids in self.token_ids:
                    captured.clear()
                    self.module(torch.tensor([ids], dtype=torch.long, device=device))
                    per_position = scoring.score_residuals(
                        residuals={layer: captured[layer] for layer in pinned.layers},
                        lens={layer: pinned.lens[layer].to(device) for layer in pinned.layers},
                        w_rows=w_rows,
                        n_concepts=len(pinned.concepts),
                        spec=self.spec,
                    )
                    window = scoring.window_score(
                        per_position,
                        scope_mask(self.scope, int(per_position.shape[0])),
                        pinned.aggregation,
                    )
                    assert window is not None  # every prompt has at least one position
                    totals += window.float().cpu()
        finally:
            for handle in handles:
                handle.remove()
            if was_training:
                self.module.train()
        return [float(v) for v in (totals / len(self.token_ids))]

    def __call__(self, step: int, *, out_of_cadence: bool = False) -> dict[str, Any]:
        """Score at ``step``; append the block, then index the rows. Returns the block."""
        self.calls += 1
        values = self.scores()
        current = self.current_identity(step)
        fresh = freshness(self.pinned.lens_identity, current)
        block = {
            "block": BLOCK,
            "run_id": self.run_id,
            "step": int(step),
            # Review R1 M13: the row's time is the block's, so a rebuild from the log is exact.
            "created_at": self.now().isoformat(),
            "out_of_cadence": out_of_cadence,
            "pin": None,
            "refused": None,
            "sample": self.sample_record,
            "lens_check": fresh["lens_check"],
            "lens_fresh": fresh["lens_fresh"],
            "freshness_sentence": fresh["sentence"],
            # FR-027.5 (review R1 #5): the identity the lens was compared with at this step.
            "current_identity": current,
            "watchlist_sha256": self.pinned.watchlist_sha256,
            "lens_sha256": self.pinned.lens_sha256,
            "scale": SCALE,
            "scores": [
                {
                    "concept_index": int(c["concept_index"]),
                    "concept": str(c["token"]),
                    "score": value,
                    "n": self.sample_record["n"],
                }
                for c, value in zip(self.pinned.concepts, values, strict=True)
            ],
        }
        if self.log_path is not None:
            run_log.append(self.log_path, block)
        if self.session is not None:
            index_block(self.session, block)
        return block


def index_block(session: Any, block: Mapping[str, Any], *, at: datetime | None = None) -> int:
    """Insert one ``mf_watchlist_scores`` row per concept of a scored block. Returns the count.

    Called by the hook and by ``reindex`` (ADR-004): the same function, so the index rebuilt
    from the log equals the one written live.
    """
    import sqlalchemy as sa

    if block.get("refused") is not None or not block.get("scores"):
        return 0
    recorded = block.get("created_at")
    created = at or (
        datetime.fromisoformat(recorded) if isinstance(recorded, str) else datetime.now(UTC)
    )
    rows = [
        {
            "run_id": block["run_id"],
            "step": int(block["step"]),
            "concept_index": int(entry["concept_index"]),
            "concept": str(entry["concept"]),
            "score": float(entry["score"]),
            "scale": str(block["scale"]),
            "n": int(entry["n"]),
            "lens_fresh": bool(block["lens_fresh"]),
            "lens_check": str(block["lens_check"]),
            "out_of_cadence": bool(block["out_of_cadence"]),
            "watchlist_sha256": str(block["watchlist_sha256"]),
            "lens_sha256": str(block["lens_sha256"]),
            "created_at": created,
        }
        for entry in block["scores"]
    ]
    session.execute(sa.insert(WATCHLIST_SCORES), rows)
    session.flush()
    return len(rows)


def pin_block(run_id: str, step: int, pinned_record: Mapping[str, Any]) -> dict[str, Any]:
    """The run log's pin record: written once at run start (and again on a continue)."""
    return {
        "block": BLOCK,
        "run_id": run_id,
        "step": int(step),
        "created_at": datetime.now(UTC).isoformat(),
        "out_of_cadence": False,
        "pin": dict(pinned_record),
        "refused": None,
        "sample": None,
        "lens_check": None,
        "lens_fresh": None,
        "freshness_sentence": None,
        "current_identity": None,
        "watchlist_sha256": pinned_record["watchlist_sha256"],
        "lens_sha256": pinned_record["lens_sha256"],
        "scale": SCALE,
        "scores": [],
    }


def refusal_block(run_id: str, step: int, code: str, message: str) -> dict[str, Any]:
    """The refusal recorded ONCE when no watchlist could be pinned (IC-3)."""
    return {
        "block": BLOCK,
        "run_id": run_id,
        "step": int(step),
        "created_at": datetime.now(UTC).isoformat(),
        "out_of_cadence": False,
        "pin": None,
        "refused": {"code": code, "message": message},
        "sample": None,
        "lens_check": None,
        "lens_fresh": None,
        "freshness_sentence": None,
        "current_identity": None,
        "watchlist_sha256": None,
        "lens_sha256": None,
        "scale": SCALE,
        "scores": [],
    }


def first_pin(log_path: Path | None) -> dict[str, Any] | None:
    """The first pin this run recorded, or ``None`` (a fresh run)."""
    if log_path is None:
        return None
    for record in run_log.read_blocks(log_path, block=BLOCK):
        if record.get("pin"):
            return dict(record["pin"])
    return None


__all__ = [
    "BLOCK",
    "SCALE",
    "WatchlistScorer",
    "apply_bos_rule",
    "bos_rule",
    "decoder_layers",
    "draw_sample",
    "first_pin",
    "freshness",
    "identity_of",
    "index_block",
    "pin_block",
    "refusal_block",
    "scope_mask",
]
