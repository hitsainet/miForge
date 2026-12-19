"""Permanent J-Lens interventions ("folds"): the plan, its checks, the patch and the write
(feature 026, FR-026.1 to FR-026.10; FTID IC-1 to IC-4).

A fold writes a validated, gated J-Lens intervention into the weights as a NEW checkpoint, so the
model behaves as the base did with the profile on, with no hook. It is a stepless operation
(``mf_folds``, D41), never a run.

**IC-1. One refusal function per FPRD rule.** :func:`check_gate`, :func:`check_control`,
:func:`check_lens`, :func:`check_identity` and :func:`check_foldable` each return a list of
refusals; :func:`plan` runs all of them and reports every one, so the operator sees the whole
picture at once. The fold task re-runs :func:`plan` before writing: the gate may have changed
since the approval.

**IC-2. The gate comes only from miWorkbench** (``clients.miworkbench.read_jlens_gate``). No
request field carries a gate; an override anywhere is ignored (D22): the fold rule reads the
recorded decision, never a grant.

**Foldability (PD-026-1).** A linear map ``M`` folds exactly into a block's writes as
``W <- M W``. What miServer serves today (its write hooker, ``register_forward_hook`` on each
listed decoder layer) is a STREAM-level primitive at the OUTPUT of each listed block: the
stream between blocks, which no weight edit reaches without also changing what the next block
reads. Such a scope is ``stream_scope_not_from_layer_0`` by construction (the output of block
``l`` is the input of layer ``l + 1 >= 1``), so every served profile is refused by name today;
see ``0xcc/reviews/026_implementation_controls_2026-12-18.md`` finding F1 for the [OP] question
this raises (FTASKS 0.3). The write-level and from-layer-0 forms are built and tested so the
plan reads the profile's scope rather than assuming miServer's.

Post-block normalisation is read from the base's tensor names (a norm applied to a sublayer's
OUTPUT: ``post_feedforward_layernorm``, or ``post_attention_layernorm`` beside a
``pre_feedforward_layernorm``), never from a model list (D11, no model-specific tailoring).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core.canonical import canonical_bytes

#: The foldability conditions (FR-026.5), in the order they are reported.
CONDITIONS: tuple[str, ...] = (
    "position_scoped",
    "primitive_not_linear_map",
    "stream_scope_not_from_layer_0",
    "stream_swap_multi_layer",
    "post_block_normalisation",
    "tied_embeddings_touched",
    "scope_not_block_writes",
)
#: The linear primitives that fold (BR-041): an additive or clamp primitive is affine or
#: input-dependent, a dynamic top-k ablation is input-dependent.
LINEAR_PRIMITIVES: tuple[str, ...] = ("projective_ablation", "coordinate_swap")
#: The only gate decision that folds (D48): GO-AT-LARGER-SCALE, NO-GO and none refuse.
FOLDABLE_GATE = "go"
#: ``applied_patch.provider`` of a fold.
PROVIDER = "miforge-fold"
PROVIDER_VERSION = "026.1"

# Refusal codes (FTDD section 5).
LENS_NOT_GATED = "fold_lens_not_gated"
CONTROL_MISSING = "fold_control_missing"
#: R1 (review 2026-12-19): the record's control is not size-matched to the profile: ``k`` must
#: equal the profile's token count (one direction per token), and a coordinate swap is exactly 2.
CONTROL_SIZE_MISMATCH = "fold_control_size_mismatch"
LENS_MISMATCH = "fold_lens_mismatch"
LENS_STALE = "fold_lens_stale"
LENS_IDENTITY_UNRECORDED = "fold_lens_identity_unrecorded"
NOT_FOLDABLE = "fold_not_foldable"
#: Not in the FPRD's list: the profile names a direction basis miForge cannot recompute from the
#: base's own weights (``jacobian_pullback`` needs the lens matrix). Raised to the operator as
#: finding F2 in the controls record; fail-closed until answered.
DIRECTIONS_UNAVAILABLE = "fold_directions_unavailable"
#: D-026-F1: a served profile whose scope is the stream at each listed block's OUTPUT (every
#: profile the inference server serves today). Refused by this code before any other scope check.
PROFILE_SCOPE_BLOCK_OUTPUT = "fold_profile_scope_block_output"
#: The profile key and value a write-level profile carries (D-026-F1: the acceptance path).
PROFILE_SCOPE_KEY = "scope"
PROFILE_SCOPE_WRITE = "write"

#: A sublayer's write projection, by the module names Hugging Face decoders use. These are module
#: NAMES (the tensors a block writes the residual through), not a model list.
WRITE_SUFFIXES: tuple[str, ...] = (
    "self_attn.o_proj",
    "mlp.down_proj",
    "attn.out_proj",
    "mlp.fc2",
    "attention.dense",
    "mlp.dense_4h_to_h",
)
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")
#: Projections that READ the residual stream (or sit inside a block without writing it): never a
#: write. Module names, not a model list.
READ_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "qkv_proj",
    "gate_proj",
    "up_proj",
    "gate_up_proj",
    "in_proj",
    "fc1",
    "query_key_value",
    "dense_h_to_4h",
    "c_attn",
    "c_fc",
)
#: The last module name of a tensor that may write the residual stream: a ``*_proj``, a
#: ``dense*`` or an ``fc<n>``. One that is neither a known write nor a known read is unrecognised.
_PROJECTION = re.compile(r"(?:_proj|^dense(?:_\w+)?|^fc\d+|^w\d+|^c_proj)$")


def unrecognised_write(name: str) -> bool:
    """True when ``name`` (a layer tensor) may write the residual stream and the fold does not
    know how: any MoE expert (``.experts.``) or shared expert (``shared_expert``), or a projection
    that is neither a known write (:data:`WRITE_SUFFIXES`) nor a known read. Tensor names only."""
    stem = name.rsplit(".", 1)[0]
    if ".experts." in stem or "shared_expert" in stem:
        return True
    if any(stem.endswith(s) for s in WRITE_SUFFIXES):
        return False
    last = stem.rsplit(".", 1)[-1]
    if last in READ_SUFFIXES:
        return False
    return bool(_PROJECTION.search(last))


# ============================================================================ refusals


@dataclass(frozen=True)
class FoldRefusal:
    """One reason a fold is refused: a code, a plain sentence, and the facts behind it."""

    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": dict(self.details)}


# ============================================================================ the gate (FR-026.1)


def check_gate(
    gate: Mapping[str, Any] | None, *, lens_sha256: str | None = None
) -> list[FoldRefusal]:
    """``fold_lens_not_gated`` unless the RECORDED decision is exactly GO, bound to the lens, and
    the gate block says the lens is usable now (not stale, its identity checked). ``gate`` is
    :func:`clients.miworkbench.read_jlens_gate`'s answer and nothing else (IC-2); an override in
    the block is ignored (D22)."""
    if gate is None:
        return [
            FoldRefusal(
                LENS_NOT_GATED,
                "No gate is recorded for this lens. Record the Phase-0 decision in miWorkbench.",
                {"decision": None},
            )
        ]
    decision = gate.get("decision")
    block = gate.get("gate") if isinstance(gate.get("gate"), Mapping) else {}
    reasons: list[str] = []
    if decision != FOLDABLE_GATE:
        reasons.append(f"the recorded decision is {decision!r}, and only 'go' folds (D48)")
    if gate.get("legacy_unbound"):
        reasons.append("the gate was recorded before gates were bound to a lens")
    state = block.get("state") if isinstance(block, Mapping) else None
    if state != FOLDABLE_GATE:
        # R1: an absent state is not a pass (fail-closed, D50).
        reasons.append(f"the lens's gate state is {state!r} now")
    # R1: the gate must be bound to THIS lens. The contract leaves ``bound`` an open object;
    # its ``lens_sha256`` is what the recording binds (read fail-closed when absent).
    bound = gate.get("bound")
    bound_sha = bound.get("lens_sha256") if isinstance(bound, Mapping) else None
    if not bound_sha or not lens_sha256 or str(bound_sha).lower() != str(lens_sha256).lower():
        reasons.append(
            f"the gate is bound to lens {bound_sha!r}, not the profile's {lens_sha256!r}"
        )
    if not reasons:
        return []
    return [
        FoldRefusal(
            LENS_NOT_GATED,
            "The lens is not exactly GO: " + "; ".join(reasons) + ".",
            {"decision": decision, "state": state, "legacy_unbound": gate.get("legacy_unbound")},
        )
    ]


def gate_record_digest(gate: Mapping[str, Any]) -> str:
    """SHA-256 of the gate answer's canonical bytes (``applied_patch.intervention.gate``)."""
    return hashlib.sha256(canonical_bytes(dict(gate))).hexdigest()


# ============================================================================ the record (FR-026.2)


def record_id(record: Mapping[str, Any]) -> str:
    """An intervention record's id: SHA-256 of its canonical bytes. miWorkbench's records carry no
    id of their own (they are keyed by recipe); the digest names one exactly."""
    return hashlib.sha256(canonical_bytes(dict(record))).hexdigest()


def find_record(records: Sequence[Mapping[str, Any]], wanted: str) -> Mapping[str, Any] | None:
    for record in records:
        if isinstance(record, Mapping) and record_id(record) == wanted:
            return record
    return None


def check_control(
    record: Mapping[str, Any] | None, profile: Mapping[str, Any] | None = None
) -> list[FoldRefusal]:
    """``fold_control_missing`` unless the record carries its size-matched random-direction
    control (``control.k > 0`` and a ``seed``) and the control's outcome;
    ``fold_control_size_mismatch`` unless ``k`` equals the profile's token count (and is 2 for a
    coordinate swap)."""
    control = record.get("control") if isinstance(record, Mapping) else None
    ok = (
        isinstance(control, Mapping)
        and isinstance(control.get("k"), int)
        and not isinstance(control.get("k"), bool)
        and control["k"] > 0
        and control.get("seed") is not None
        and isinstance(record, Mapping)
        and record.get("control_outcome") is not None
    )
    if ok:
        assert isinstance(control, Mapping)
        k = int(control["k"])
        tokens = (profile or {}).get("tokens")
        n = len(tokens) if isinstance(tokens, Sequence) and not isinstance(tokens, str) else 0
        primitive = (profile or {}).get("primitive")
        wrong: list[str] = []
        if k != n:
            wrong.append(f"k is {k}, the profile names {n} token(s)")
        if primitive == "coordinate_swap" and k != 2:
            wrong.append(f"a coordinate swap exchanges exactly 2 directions, k is {k}")
        if not wrong:
            return []
        return [
            FoldRefusal(
                CONTROL_SIZE_MISMATCH,
                "The record's control is not size-matched to the profile: "
                + "; ".join(wrong)
                + ".",
                {"k": k, "tokens": n, "primitive": primitive},
            )
        ]
    return [
        FoldRefusal(
            CONTROL_MISSING,
            "The intervention record has no size-matched random-direction control (k and seed) "
            "with its outcome. A fold rests on an intervention measured against its control.",
            {"record_found": record is not None},
        )
    ]


# ============================================================================ the lens (FR-026.3)


def check_lens(
    *, record_lens_sha256: str | None, profile_lens_sha256: str | None
) -> list[FoldRefusal]:
    if record_lens_sha256 and record_lens_sha256 == profile_lens_sha256:
        return []
    return [
        FoldRefusal(
            LENS_MISMATCH,
            "The intervention record was measured with a different lens than the profile serves.",
            {"record_lens_sha256": record_lens_sha256, "profile_lens_sha256": profile_lens_sha256},
        )
    ]


def check_identity(comparison: Mapping[str, Any]) -> list[FoldRefusal]:
    """From :func:`services.weights_identity.compare` (lens identity vs the base's): ``match``
    passes; ``stale`` refuses ``fold_lens_stale``; ``not_checked`` refuses
    ``fold_lens_identity_unrecorded`` (D50: never a pass on an absence)."""
    check = comparison.get("check")
    if check == "match":
        return []
    if check == "stale":
        return [
            FoldRefusal(
                LENS_STALE,
                "The lens was fitted on different weights than the base.",
                {"changed": list(comparison.get("changed") or [])},
            )
        ]
    return [
        FoldRefusal(
            LENS_IDENTITY_UNRECORDED,
            "The lens's weights identity is not recorded, so its freshness on the base cannot be "
            "checked (D50).",
            {"check": check},
        )
    ]


# ============================================================================ the scope (FR-026.5)


@dataclass(frozen=True)
class Scope:
    """Where a primitive applies. ``kind`` ``write`` (each listed block's writes) or ``stream``
    (the residual stream); ``at`` for a stream: ``layer_input`` or ``block_output``."""

    kind: str
    layers: tuple[int, ...]
    positions: str
    primitive: str
    at: str = "block_output"

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "layers": list(self.layers)}


def scope_from_profile(profile: Mapping[str, Any]) -> Scope:
    """The profile's scope, read from the profile, not assumed (D-026-F1).

    A profile stating ``scope: "write"`` applies its primitive to each listed block's writes
    (the acceptance path, folded as ``W <- M W``). Any other profile has the semantics the
    inference server serves today: a stream-level primitive at the output of each listed block."""
    layers = tuple(sorted(int(n) for n in profile.get("layers") or ()))
    positions = str(profile.get("positions") or "all")
    primitive = str(profile.get("primitive") or "")
    if profile.get(PROFILE_SCOPE_KEY) == PROFILE_SCOPE_WRITE:
        return Scope(kind="write", layers=layers, positions=positions, primitive=primitive)
    return Scope(
        kind="stream", layers=layers, positions=positions, primitive=primitive, at="block_output"
    )


def check_profile_scope(scope: Scope) -> list[FoldRefusal]:
    """D-026-F1: refuse a block-output stream scope by its own name."""
    if scope.kind == "stream" and scope.at == "block_output":
        return [
            FoldRefusal(
                PROFILE_SCOPE_BLOCK_OUTPUT,
                "This profile acts on the stream at each listed block's output, which no weight "
                "edit reproduces exactly; only a write-level profile scope can be folded.",
                {"scope": scope.as_dict(), "at": scope.at},
            )
        ]
    return []


@dataclass(frozen=True)
class ModelFacts:
    """What the base's own files say: tied embeddings, post-block norms, write tensors."""

    tied_embeddings: bool
    post_block_normalisation: bool
    num_layers: int
    writes: dict[int, tuple[str, ...]]
    embedding: str | None
    #: R1: per layer, tensors that may write the residual stream and are not recognised (MoE
    #: experts, shared experts, unknown projections). A listed layer with any is not covered.
    unrecognised: dict[int, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def read(cls, base_dir: Path, tensor_names: Sequence[str]) -> ModelFacts:
        config = json.loads((Path(base_dir) / "config.json").read_text("utf-8"))
        layered: dict[int, list[str]] = {}
        unknown: dict[int, list[str]] = {}
        for name in tensor_names:
            m = _LAYER.search(name)
            if (m and name.endswith(".weight")) or (m and name.endswith(".bias")):
                stem = name.rsplit(".", 1)[0]
                if unrecognised_write(name):
                    unknown.setdefault(int(m.group(1)), []).append(name)
                elif any(stem.endswith(s) for s in WRITE_SUFFIXES):
                    layered.setdefault(int(m.group(1)), []).append(name)
        names = set(tensor_names)
        post_norm = any(n.endswith("post_feedforward_layernorm.weight") for n in names) or (
            any(n.endswith("pre_feedforward_layernorm.weight") for n in names)
            and any(n.endswith("post_attention_layernorm.weight") for n in names)
        )
        lm_head_present = any(n == "lm_head.weight" or n.endswith(".lm_head.weight") for n in names)
        tied = bool(config.get("tie_word_embeddings", False)) or not lm_head_present
        embedding = next((n for n in sorted(names) if n.endswith("embed_tokens.weight")), None)
        return cls(
            tied_embeddings=tied,
            post_block_normalisation=post_norm,
            num_layers=int(config.get("num_hidden_layers") or (max(layered) + 1 if layered else 0)),
            writes={k: tuple(sorted(v)) for k, v in layered.items()},
            embedding=embedding,
            unrecognised={k: tuple(sorted(v)) for k, v in unknown.items()},
        )


def foldability(scope: Scope, facts: ModelFacts) -> list[str]:
    """Every condition that stops ``scope`` folding exactly on ``facts``, in :data:`CONDITIONS`
    order. Computed independently, all reported."""
    found: set[str] = set()
    if scope.positions != "all":
        found.add("position_scoped")
    if scope.primitive not in LINEAR_PRIMITIVES:
        found.add("primitive_not_linear_map")
    if scope.kind == "stream":
        contiguous = scope.layers == tuple(range(len(scope.layers)))
        if scope.at != "layer_input" or not scope.layers or not contiguous:
            found.add("stream_scope_not_from_layer_0")
        if scope.primitive == "coordinate_swap" and len(scope.layers) > 1:
            found.add("stream_swap_multi_layer")
        if facts.tied_embeddings:
            found.add("tied_embeddings_touched")
    if facts.post_block_normalisation:
        found.add("post_block_normalisation")
    if (
        scope.kind not in ("write", "stream")
        or not scope.layers
        or any(not facts.writes.get(layer) for layer in scope.layers)
        or any(facts.unrecognised.get(layer) for layer in scope.layers)
    ):
        found.add("scope_not_block_writes")
    return [c for c in CONDITIONS if c in found]


def check_foldable(scope: Scope, facts: ModelFacts) -> list[FoldRefusal]:
    conditions = foldability(scope, facts)
    if not conditions:
        return []
    return [
        FoldRefusal(
            NOT_FOLDABLE,
            "This intervention cannot be written into the weights exactly: "
            + ", ".join(conditions)
            + ".",
            {"conditions": conditions, "scope": scope.as_dict(), "positions": scope.positions},
        )
    ]


# ============================================================================ directions


def unit_directions(vectors: Sequence[np.ndarray]) -> np.ndarray:
    """``d x r`` orthonormal columns spanning ``vectors`` (float64)."""
    v = np.stack([np.asarray(x, dtype=np.float64) for x in vectors], axis=1)
    q, r = np.linalg.qr(v)
    if np.min(np.abs(np.diag(r))) < 1e-12:
        raise ValueError("the directions are linearly dependent")
    return np.asarray(q)


def directions_sha256(directions: np.ndarray) -> str:
    """SHA-256 of the directions' float64 little-endian bytes, column by column."""
    arr = np.ascontiguousarray(np.asarray(directions, dtype="<f8").T)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def linear_map(primitive: str, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(A, B)`` with ``M = I + A B`` (``A`` ``d x r``, ``B`` ``r x d``).

    Projective ablation over orthonormal ``V``: ``M = I - V V^T`` -> ``A = -V``, ``B = V^T``.
    Coordinate swap (miServer's pseudoinverse exchange, two directions ``V = [a b]``):
    ``M = I + V (S - I) V^+`` -> ``A = V (S - I)``, ``B = V^+``.
    """
    v = np.asarray(directions, dtype=np.float64)
    if primitive == "projective_ablation":
        return -v, v.T.copy()
    if primitive == "coordinate_swap":
        if v.shape[1] != 2:
            raise ValueError("a coordinate swap folds exactly two directions")
        swap = np.array([[0.0, 1.0], [1.0, 0.0]])
        return v @ (swap - np.eye(2)), np.linalg.pinv(v)
    raise ValueError(f"primitive {primitive!r} is not a linear map")


def apply_map(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``M x`` for ``M = I + A B``, ``x`` of shape ``d`` or ``d x n``."""
    out: np.ndarray = x + a @ (b @ x)
    return out


# ============================================================================ the patch (FR-026.6)


def lowrank_factors_for(
    name: str, values: np.ndarray, a: np.ndarray, b: np.ndarray, *, embedding: bool
) -> tuple[np.ndarray, np.ndarray] | None:
    """The patch's ``(a, b)`` factors taking tensor ``values`` to its folded value, or ``None`` for
    a 1-D tensor (a bias, which the patch writes sparse or dense).

    A write ``W`` (``d x d_in``): ``M W = W + A (B W)``. An embedding ``E`` (``vocab x d``, rows
    are stream vectors): ``E M^T = E + (E B^T) A^T``.
    """
    if values.ndim != 2:
        return None
    if embedding:
        return values @ b.T, a.T.copy()
    return a, b @ values


def folded_values(
    values: np.ndarray, a: np.ndarray, b: np.ndarray, *, embedding: bool
) -> np.ndarray:
    """The folded tensor in float64 (the patch's own arithmetic is checked against it)."""
    if embedding:
        out: np.ndarray = values + (values @ b.T) @ a.T
        return out
    return apply_map(a, b, values)


def fold_tensors(
    tensors: Mapping[str, Any], scope: Scope, facts: ModelFacts
) -> list[tuple[str, bool]]:
    """``[(name, is_embedding)]``: every tensor the fold changes, in name order."""
    names: list[tuple[str, bool]] = []
    for layer in scope.layers:
        names.extend((n, False) for n in facts.writes.get(layer, ()))
    if scope.kind == "stream" and facts.embedding is not None:
        names.append((facts.embedding, True))
    return sorted(set(names))


def build_fold_patch(
    base: Mapping[str, Any],
    *,
    scope: Scope,
    facts: ModelFacts,
    directions: np.ndarray,
    parent: dict[str, Any],
    created_at: str,
    fold_id: str,
    base_sha256: str,
) -> Any:
    """The ``miforge.wsp-patch/v1`` low-rank patch taking ``base`` to the fold (no editor LLM).

    ``base`` maps tensor names to :class:`wsp.weight_ops.tensor.Tensor`. Each changed tensor is
    folded in float64 and cast once; the patch's low-rank factors and fix-ups reproduce those bits
    exactly (the patch code's own rule), so applying or replaying it gives the same bytes.
    """
    from wsp.weight_ops.patch import build_patch
    from wsp.weight_ops.tensor import from_values

    a, b = linear_map(scope.primitive, directions)
    edited: dict[str, Any] = {}
    factors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, embedding in fold_tensors(base, scope, facts):
        tensor = base[name]
        values = tensor.values64()
        if values.ndim == 1:
            new = apply_map(a, b, values)
        else:
            new = folded_values(values, a, b, embedding=embedding)
            pair = lowrank_factors_for(name, values, a, b, embedding=embedding)
            if pair is not None:
                factors[name] = pair
        cast = "float32" if tensor.dtype != "float64" else "float64"
        edited[name] = from_values(tensor.dtype, new.astype(cast))
    return build_patch(
        dict(base),
        edited,
        bundle_base_sha256=base_sha256,
        parent=parent,
        parent_patch_sha256=None,
        created_by={"provider": PROVIDER, "provider_version": PROVIDER_VERSION, "run_id": fold_id},
        created_at=created_at,
        lowrank_factors=factors,
    )


# ============================================================================ the plan (IC-1)


@dataclass(frozen=True)
class FoldPlan:
    """Every check's outcome. ``foldable`` only when there is no refusal at all."""

    refusals: tuple[FoldRefusal, ...]
    conditions: tuple[str, ...]
    scope: Scope | None
    facts: dict[str, Any]

    @property
    def foldable(self) -> bool:
        return not self.refusals

    def as_dict(self) -> dict[str, Any]:
        return {
            "foldable": self.foldable,
            "refusals": [r.as_dict() for r in self.refusals],
            "conditions": list(self.conditions),
            "scope": self.scope.as_dict() if self.scope else None,
            "positions": self.scope.positions if self.scope else None,
            "primitive": self.scope.primitive if self.scope else None,
            "facts": dict(self.facts),
            "equivalence_plan": EQUIVALENCE_PLAN,
        }


#: The staged comparison a written fold must pass (FR-026.11-.13, PD-026-3): the phase, the
#: miServer state it needs, and the operator's action there. Built in FTASKS 4.x.
EQUIVALENCE_PLAN: list[dict[str, str]] = [
    {
        "phase": "floor",
        "needs": "the base resident, no profile active; scored, reloaded, scored again",
        "action": (
            "Load the base in miServer with no J-Lens profile active; reload it between the "
            "two scorings."
        ),
    },
    {
        "phase": "reference",
        "needs": "the base resident, exactly the fold's profile active",
        "action": "Activate the fold's profile in miServer, and no other.",
    },
    {
        "phase": "candidate",
        "needs": "the fold resident, no profile active",
        "action": "Load the fold in miServer with no J-Lens profile active.",
    },
    {
        "phase": "candidate_control",
        "needs": "the folded control resident, no profile active",
        "action": "Load the folded control in miServer with no J-Lens profile active.",
    },
    {
        "phase": "non_vacuity",
        "needs": "the base resident, no profile active",
        "action": (
            "Load the base again with no profile active (the floor's first scoring is reused "
            "when its state matches)."
        ),
    },
]


def plan(
    *,
    gate: Mapping[str, Any] | None,
    record: Mapping[str, Any] | None,
    record_lens_sha256: str | None,
    profile: Mapping[str, Any],
    identity_comparison: Mapping[str, Any],
    facts: ModelFacts,
    scope: Scope | None = None,
) -> FoldPlan:
    """Run every check (IC-1) on facts already read. The route reads them through the clients."""
    scope = scope if scope is not None else scope_from_profile(profile)
    refusals: list[FoldRefusal] = []
    refusals += check_gate(gate, lens_sha256=profile.get("lens_sha256"))
    refusals += check_control(record, profile)
    refusals += check_lens(
        record_lens_sha256=record_lens_sha256, profile_lens_sha256=profile.get("lens_sha256")
    )
    refusals += check_identity(identity_comparison)
    refusals += check_profile_scope(scope)
    foldable = check_foldable(scope, facts)
    refusals += foldable
    conditions = tuple(foldable[0].details["conditions"]) if foldable else ()
    return FoldPlan(
        refusals=tuple(refusals),
        conditions=conditions,
        scope=scope,
        facts={
            "tied_embeddings": facts.tied_embeddings,
            "post_block_normalisation": facts.post_block_normalisation,
            "num_layers": facts.num_layers,
        },
    )


# ============================================================================ the write (FR-026.7)

#: Files copied from the base beside the folded weights (the standard HF directory's own).
COPIED = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
)


@dataclass(frozen=True)
class Intervention:
    """What ``applied_patch.intervention`` records (FR-026.7)."""

    lens_sha256: str
    gate: Mapping[str, Any]
    primitive: str
    layer_scope: Mapping[str, Any]
    intervention_record_id: str
    profile_id: str
    profile_sha256: str


@dataclass(frozen=True)
class FoldWritten:
    directory: Path
    manifest: dict[str, Any]
    patch_dir: Path
    patch_sha256: str


def applied_patch(
    *,
    patch_sha256: str,
    weights_sha256: str,
    role: str,
    intervention: Intervention,
    directions: np.ndarray,
) -> dict[str, Any]:
    """The manifest block (016's ``AppliedPatch`` plus the fold's ``role`` and ``intervention``).
    ``gate.decision`` is written from the gate read, so a fold records what it rested on (M5)."""
    gate = intervention.gate
    return {
        "patch_sha256": patch_sha256,
        "provider": PROVIDER,
        "provider_version": PROVIDER_VERSION,
        "checkpoint_sha256": weights_sha256,
        "verdict": None,
        "role": role,
        "intervention": {
            "lens_sha256": intervention.lens_sha256,
            "gate": {
                "decision": gate["decision"],
                "record_digest": gate_record_digest(gate),
                "decided_at": gate.get("decided_at"),
            },
            "primitive": intervention.primitive,
            "directions_sha256": directions_sha256(directions),
            "layer_scope": dict(intervention.layer_scope),
            "intervention_record_id": intervention.intervention_record_id,
            "profile_id": intervention.profile_id,
            "profile_sha256": intervention.profile_sha256,
        },
    }


@dataclass(frozen=True)
class PreparedFold:
    """A fold computed and validated in memory, nothing published (R1: both the fold and its
    control are prepared before either is written)."""

    base_dir: Path
    base_manifest: dict[str, Any]
    base: dict[str, Any]
    built: Any
    fold_id: str
    role: str
    directions: np.ndarray
    intervention: Intervention

    @property
    def patch_sha256(self) -> str:
        return str(self.built.manifest["patch_sha256"])


def prepare_fold(
    base_dir: Path,
    *,
    fold_id: str,
    role: str,
    scope: Scope,
    facts: ModelFacts,
    directions: np.ndarray,
    intervention: Intervention,
    created_at: str,
    base: Mapping[str, Any] | None = None,
) -> PreparedFold:
    """Build and validate the fold's patch from the base; write nothing. Refuses
    ``fold_base_unsupported`` (no single ``model.safetensors``) and ``fold_no_change``."""
    from core.errors import refuse
    from services.checkpoints import manifest as manifest_module
    from services.checkpoints.writer import WEIGHTS_NAME
    from wsp.weight_ops.st_io import read_safetensors

    base_manifest = manifest_module.read(base_dir)
    weights = Path(base_dir) / WEIGHTS_NAME
    if not weights.is_file():
        raise refuse(
            "fold_base_unsupported",
            "The base has no single model.safetensors (a sharded base is not folded yet).",
            base=str(base_dir),
        )
    tensors = dict(base) if base is not None else read_safetensors(weights)
    parent = {"kind": "checkpoint", "patch_sha256": None, "ref": str(base_manifest["name"])}
    built = build_fold_patch(
        tensors,
        scope=scope,
        facts=facts,
        directions=directions,
        parent=parent,
        created_at=created_at,
        fold_id=fold_id,
        base_sha256=str(base_manifest["weights_sha256"]),
    )
    if built is None:
        raise refuse(
            "fold_no_change", "The fold changes no tensor of the base.", base=str(base_dir)
        )
    return PreparedFold(
        Path(base_dir), base_manifest, tensors, built, fold_id, role, directions, intervention
    )


def publish_fold(
    prepared: PreparedFold, *, dest: Path, patch_dest: Path, created_at: str
) -> FoldWritten:
    """Publish a prepared fold as a NEW checkpoint at ``dest``, atomically; the base is only read.

    Order: publish the patch folder, APPLY it to the base (the replay: the bytes written are the
    patch's, not the in-memory fold's), then the HF directory with ``manifest.json`` last.
    ``dest`` is absent or complete (``atomic_dir``)."""
    import shutil

    from core.atomic_dir import atomic_dir
    from core.canonical import sha256_of_file, write_canonical
    from services.checkpoints import manifest as manifest_module
    from services.checkpoints.manifest import MANIFEST_NAME
    from services.checkpoints.writer import WEIGHTS_NAME, assert_file_set
    from wsp.weight_ops.patch import apply_patch, write_patch
    from wsp.weight_ops.st_io import write_safetensors

    base_manifest = prepared.base_manifest
    write_patch(patch_dest, prepared.built)
    _, folded = apply_patch(patch_dest, prepared.base)

    with atomic_dir(Path(dest)) as staging:
        for name in COPIED:
            source = prepared.base_dir / name
            if source.is_file():
                shutil.copyfile(source, staging / name)
        write_safetensors(staging / WEIGHTS_NAME, folded)
        sha = sha256_of_file(staging / WEIGHTS_NAME)
        doc = manifest_module.build(
            run_id=prepared.fold_id,
            step=0,
            # PD-026-10: the parent's domain (a miForge base always has the key).
            domain=base_manifest.get("domain"),
            signal_source=None,
            base_model=str(base_manifest["base_model"]),
            parent=str(base_manifest["name"]),
            optimizer=None,
            weights_sha256=sha,
            applied_patch=applied_patch(
                patch_sha256=prepared.patch_sha256,
                weights_sha256=sha,
                role=prepared.role,
                intervention=prepared.intervention,
                directions=prepared.directions,
            ),
            created_at=created_at,
        )
        write_canonical(staging / MANIFEST_NAME, doc)
        assert_file_set(staging)
    return FoldWritten(Path(dest), doc, Path(patch_dest), prepared.patch_sha256)


def write_fold(
    base_dir: Path,
    *,
    fold_id: str,
    role: str,
    scope: Scope,
    facts: ModelFacts,
    directions: np.ndarray,
    intervention: Intervention,
    dest: Path,
    patch_dest: Path,
    created_at: str,
) -> FoldWritten:
    """Prepare and publish one fold (:func:`prepare_fold` then :func:`publish_fold`)."""
    prepared = prepare_fold(
        base_dir,
        fold_id=fold_id,
        role=role,
        scope=scope,
        facts=facts,
        directions=directions,
        intervention=intervention,
        created_at=created_at,
    )
    return publish_fold(prepared, dest=dest, patch_dest=patch_dest, created_at=created_at)
