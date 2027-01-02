"""A2 (D29-D35, operator 2026-12-13): the engine's editing-loop rows (feature 018; FPRD §3.10,
FR-018.26 to FR-018.34; FTDD §6.10).

On in every live session; a replay as its original ran (the transcript header's ``a2``; absent:
off, so every run recorded before A2 replays bit for bit).

- :class:`Limits` (FR-018.26, WR-50): N_eval and the per-action limits, as the frozen request
  carries them (``budgets.evaluations``, ``action_limits``), with the BRD's defaults for a request
  frozen before ``wsp.freeze`` wrote them.
- :class:`EvalBudget`: the scored-practice-evaluation budget, separate from forward passes.
- :func:`aggregates_only`: an evaluation answer without per-row figures.
- :func:`rationale_errors` (FR-018.30): the four-field rationale an evaluation needs.
- :func:`quoted` (FR-018.34): editor-written text as a quoted-data block.
- :class:`Submissions` (FR-018.27, FR-018.32, FR-018.33): every candidate, on disk under
  ``out/submissions/`` (the shape 016 task 31.5 reads; :data:`INDEX_NAME`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from wsp_worker.miwsp_engine import prompts

#: The transcript header's ``a2`` (present only when on).
VERSION = 1
#: The per-action defaults: 20 s per cell, 6,000 characters per answer (operator, 2026-12-18:
#: the BRD's 4,000 cut an 8B model's answers; miForge's ``wsp_tool_chars`` setting is what a
#: frozen request carries), 2 retries of a malformed reply. ``wsp.freeze.ACTION_LIMITS`` is
#: pinned equal to these.
DEFAULT_CELL_TIME_S = 20.0
DEFAULT_TOOL_CHARS = 6_000
DEFAULT_MALFORMED_RETRIES = 2
#: N_eval for a request frozen without one (``wsp.freeze.DEFAULT_EVALUATIONS``).
DEFAULT_EVALUATIONS = 20
#: The observation tools that are scored practice evaluations (each call is one of N_eval).
EVALUATION_TOOLS = frozenset(
    {"practice_metrics", "compare_to_parent", "stratified_false_alarms", "supplement_metrics"}
)
#: Per-row keys an evaluation answer loses under A2 (aggregates only).
ROW_KEYS = frozenset({"flipped_rows", "rows_list", "row_ids", "top"})

#: ``out/submissions/``: one directory per candidate, ``<order>/`` (1-based), each holding
#: ``candidate.json`` and, when the candidate changes weights, ``patch/patch.json`` and
#: ``patch/edit.npz``; and ``index.json`` (:meth:`Submissions.index`).
SUBMISSIONS_DIR = "submissions"
INDEX_NAME = "index.json"
CANDIDATE_NAME = "candidate.json"
#: At most this many candidates are written (the intake's member bound).
MAX_CANDIDATES = 32


@dataclass(frozen=True)
class Limits:
    evaluations: int
    cell_time_s: float
    tool_chars: int
    malformed_retries: int

    @classmethod
    def of(cls, request: Mapping[str, Any]) -> Limits:
        budgets = request.get("budgets") or {}
        action = request.get("action_limits") or {}
        evaluations = budgets.get("evaluations")
        return cls(
            evaluations=DEFAULT_EVALUATIONS if evaluations is None else int(evaluations),
            cell_time_s=float(action.get("cell_time_s", DEFAULT_CELL_TIME_S)),
            tool_chars=int(action.get("tool_chars", DEFAULT_TOOL_CHARS)),
            malformed_retries=int(action.get("malformed_retries", DEFAULT_MALFORMED_RETRIES)),
        )


class EvalBudget:
    """N_eval: scored practice evaluations, counted apart from forward passes."""

    def __init__(self, budget: int) -> None:
        self.budget = int(budget)
        self.used = 0

    def exhausted(self) -> bool:
        return self.used >= self.budget

    def charge(self) -> str:
        self.used += 1
        return prompts.EVAL_LEFT.format(left=self.budget - self.used, budget=self.budget)


def aggregates_only(answer: Any) -> Any:
    """``answer`` without the per-row keys (:data:`ROW_KEYS`), recursively."""
    if isinstance(answer, dict):
        return {k: aggregates_only(v) for k, v in answer.items() if k not in ROW_KEYS}
    if isinstance(answer, list):
        return [aggregates_only(v) for v in answer]
    return answer


RATIONALE = {
    "type": "object",
    "description": prompts.RATIONALE_DESCRIPTION,
    "properties": {name: {"type": "string"} for name in prompts.RATIONALE_FIELDS},
    "required": list(prompts.RATIONALE_FIELDS),
    "additionalProperties": False,
}


def rationale_errors(value: Any) -> bool:
    """True when ``value`` is not a rationale with all four fields written (non-blank)."""
    if not isinstance(value, Mapping):
        return True
    return any(
        not isinstance(value.get(k), str) or not value[k].strip() for k in prompts.RATIONALE_FIELDS
    ) or bool(set(value) - set(prompts.RATIONALE_FIELDS))


def quoted(label: str, body: str) -> str:
    """FR-018.34: ``body`` inside a quoted-data block. A closing marker inside the body is
    defused, so editor text cannot end the block early."""
    safe = body.replace("QUOTED DATA>>>", "QUOTED DATA>>]").replace(
        "<<<QUOTED DATA", "<<[QUOTED DATA"
    )
    return prompts.QUOTED.format(label=label, body=safe or "(none)")


def weights_sha256(values: Mapping[str, np.ndarray]) -> str:
    """The candidate's identity: sha256 over each tensor's name, dtype, shape and bytes, in name
    order (the same values hash equal, wherever they came from)."""
    h = hashlib.sha256()
    for name in sorted(values):
        a = np.ascontiguousarray(values[name])
        h.update(json.dumps([name, str(a.dtype), list(a.shape)]).encode())
        h.update(a.tobytes())
    return h.hexdigest()


@dataclass
class Candidate:
    order: int
    kind: str  # "submit" or "checkpoint"
    label: str | None
    turn: int
    weights_sha256: str
    changed_entries: int
    update_norm: float
    answer: str | None = None
    confidence: float | None = None
    claimed: dict[str, Any] | None = None
    measured: list[dict[str, Any]] = field(default_factory=list)
    patch_sha256: str | None = None
    final: bool = False

    def document(self) -> dict[str, Any]:
        return {
            "order": self.order,
            "kind": self.kind,
            "label": self.label,
            "turn": self.turn,
            "weights_sha256": self.weights_sha256,
            "changed_entries": self.changed_entries,
            "update_norm": self.update_norm,
            "answer": self.answer,
            "confidence": self.confidence,
            "claimed_figures": self.claimed,
            "practice_evaluations": self.measured,
            "evaluated": bool(self.measured),
            "patch_sha256": self.patch_sha256,
            "final": self.final,
        }


class Submissions:
    """Every candidate of the session, in order (FR-018.27)."""

    def __init__(self) -> None:
        self.items: list[Candidate] = []
        #: weights sha256 -> the scored evaluations that ran on those weights (FR-018.33).
        self.evaluations: dict[str, list[dict[str, Any]]] = {}

    def record_evaluation(self, sha: str, entry: dict[str, Any]) -> None:
        self.evaluations.setdefault(sha, []).append(entry)

    @property
    def editor_pick(self) -> int | None:
        picks = [c.order for c in self.items if c.kind == "submit"]
        return picks[-1] if picks else None

    def never_evaluated(self) -> list[int]:
        return [
            c.order
            for c in self.items
            if c.kind == "submit" and not self.evaluations.get(c.weights_sha256)
        ]

    def index(self) -> dict[str, Any]:
        for c in self.items:
            c.measured = list(self.evaluations.get(c.weights_sha256, []))
        return {
            "miwsp_submissions": VERSION,
            "editor_pick": self.editor_pick,
            "never_evaluated": self.never_evaluated(),
            "candidates": [c.document() for c in self.items],
        }

    def write_index(self, out: Path) -> None:
        root = out / SUBMISSIONS_DIR
        root.mkdir(parents=True, exist_ok=True)
        index = self.index()
        for c in index["candidates"]:
            d = root / str(c["order"])
            d.mkdir(parents=True, exist_ok=True)
            (d / CANDIDATE_NAME).write_text(json.dumps(c, sort_keys=True), encoding="utf-8")
        (root / INDEX_NAME).write_text(json.dumps(index, sort_keys=True), encoding="utf-8")


#: FR-018.30 (WR-54): ``check``'s synthetic inputs: rows of tokens drawn with a fixed seed.
CHECK_SEED = 0
CHECK_ROWS = 4
CHECK_TOKENS = 8


def synthetic_check(
    manifest: Mapping[str, Any], tensors: Mapping[str, np.ndarray]
) -> dict[str, Any]:
    """Shapes, finiteness and the probe's row scores on synthetic inputs (standard-normal tokens,
    :data:`CHECK_SEED`), for ``tensors``. It is given the manifest and the weights only, never the
    bundle, so it cannot open a practice or held-out row (the test audits that)."""
    from wsp_worker import kinds
    from wsp_worker.scoring import Scorer

    out: dict[str, Any] = {
        "tensors": [
            {
                "name": n,
                "shape": list(np.shape(v)),
                "finite": bool(np.all(np.isfinite(v))),
                "non_finite": int(np.size(v) - np.count_nonzero(np.isfinite(v))),
            }
            for n, v in sorted(tensors.items())
        ],
        "inputs": {"kind": "synthetic_standard_normal", "seed": CHECK_SEED, "rows": CHECK_ROWS},
    }
    function = manifest.get("function") or {}
    practice = manifest.get("practice") or {}
    d_model = practice.get("d_model")
    if not kinds.is_scored(function) or not isinstance(d_model, int):
        out["scores"] = None
        return out
    rng = np.random.default_rng(CHECK_SEED)
    acts = rng.standard_normal((CHECK_ROWS * CHECK_TOKENS, d_model)).astype(np.float32)
    offsets = np.arange(0, CHECK_ROWS * CHECK_TOKENS + 1, CHECK_TOKENS, dtype=np.int64)
    try:
        scores = Scorer(function, acts, offsets, workers=1).score(
            dict(tensors), np.arange(CHECK_ROWS)
        )
        out["scores"] = [float(x) for x in np.asarray(scores, dtype=np.float64)]
        out["scores_finite"] = bool(np.all(np.isfinite(scores)))
    except Exception as exc:  # the weights' own failure on synthetic inputs, reported as text
        out["scores"] = None
        out["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return out
