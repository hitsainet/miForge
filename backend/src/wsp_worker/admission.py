"""What miForge's intake admits, told to the editor before it submits (run ``wsp_23a5addebab6``).

The intake (``wsp.runs.qualify``, FR-016.30) records a patch as ``no_change`` when the candidate's
practice-VALIDATION AUROC is below its parent's, by any amount: run ``wsp_23a5addebab6`` submitted
an MLP edit at 0.996232 against the parent's 0.996274 (``compare_to_parent`` called the difference
within noise) and ended ``no_change``, abstained, with no word to the editor. This module restates
that comparison for the worker, which imports nothing from ``wsp`` (FTDD §6.1's fence):

- the parent is the bundle's head, or, for a ``create`` that starts from zero
  (``wsp.lineage.starts_zeroed``, restated as :func:`starts_zeroed` and pinned equal to it by
  ``tests/unit/wsp/test_admission_pins.py``), the head with every editable tensor zeroed;
- both are scored on the practice validation rows by the worker's own scorer
  (:class:`wsp_worker.scoring.Scorer`), and AUROC is :func:`wsp_worker.scoring.auroc`;
- a validation set with one class has no AUROC, so it never warns (the intake never refuses it).

A J-Lens bundle is not covered: its worker row score (``lens_scoring.LensScorer``) is not the
intake's (``wsp.weight_ops.lens.score_lens_rows``), so no figure here could promise the intake's.

Nothing here spends the editor's forward passes or evaluations: it is the engine's own check, as
``submitted_measure`` is. Standard library and numpy only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from wsp_worker import kinds
from wsp_worker.scoring import Scorer, auroc

#: The transcript header's ``admission`` value while the submit warning and the section's rule
#: line are on; a replay follows the header (absent: off, as the run was recorded).
VERSION = 1
#: The transcript event the warning records.
EVENT = "below_parent_submit"


def starts_zeroed(request: Mapping[str, Any]) -> bool:
    """``wsp.lineage.starts_zeroed``, restated: a ``create`` SESSION without ``keep_weights``, or a
    program frozen with ``start: zeroed``, edits from the head's editable tensors zeroed."""
    return (
        request.get("kind") == "create"
        and not request.get("keep_weights")
        and (request.get("mode") == "session" or request.get("start") == "zeroed")
    )


def applies(function: Mapping[str, Any]) -> bool:
    """Whether the worker can make the intake's comparison for this head: a head the probe
    :class:`Scorer` scores (a classifier probe or a barrier), never a J-Lens or an SAE."""
    return kinds.is_scored(function)


def parent_of(
    head: Mapping[str, np.ndarray], editable: frozenset[str], request: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """The parent the intake compares with: ``head`` (the bundle's, as float64), or the same with
    every ``editable`` tensor zeroed when the run starts from zero (``lineage.zeroed``)."""
    if not starts_zeroed(request):
        return dict(head)
    return {n: (np.zeros_like(v) if n in editable else v) for n, v in head.items()}


@dataclass(frozen=True)
class Below:
    """The candidate's practice-validation AUROC and its parent's, the first below the second."""

    auroc: float
    parent_auroc: float


class Check:
    """The intake's comparison on one bundle: the parent's AUROC is computed once."""

    def __init__(
        self,
        scorer: Scorer,
        labels: np.ndarray,
        validation: np.ndarray,
        parent: Mapping[str, np.ndarray],
    ) -> None:
        self.scorer = scorer
        mask = np.asarray(validation, dtype=bool)
        self.rows: np.ndarray = np.flatnonzero(mask).astype(np.int64)
        self.labels = np.asarray(labels)[self.rows]
        self.parent = dict(parent)
        self._parent_auroc: list[float | None] = []

    def practice_auroc(self, tensors: Mapping[str, np.ndarray]) -> float | None:
        return auroc(self.scorer.score(tensors, self.rows), self.labels)

    def parent_auroc(self) -> float | None:
        if not self._parent_auroc:
            self._parent_auroc.append(self.practice_auroc(self.parent))
        return self._parent_auroc[0]

    def below(self, tensors: Mapping[str, np.ndarray]) -> Below | None:
        """``Below`` when ``tensors``' practice-validation AUROC is below the parent's (the
        intake's ``after < before``), else ``None`` (at or above, or no AUROC on either side)."""
        before = self.parent_auroc()
        if before is None:
            return None
        after = self.practice_auroc(tensors)
        if after is None or not after < before:
            return None
        return Below(float(after), float(before))
