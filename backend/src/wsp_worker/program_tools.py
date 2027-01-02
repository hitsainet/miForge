"""Program style's two session tools, provider-neutral (feature 018; FR-018.15; FTDD §6.6;
TD-2). Moved out of ``adapters/weightspace_adapter.py`` so both providers used one copy; the
engine is its one user since that adapter was deleted (018-P4).

- ``test_program(code)``: run a program once on the practice TRAIN split; metrics on the
  VALIDATION split. It is an observation tool: it costs :attr:`ProgramTools.COST` forward passes,
  which **the provider** charges (``miwsp_engine`` through its own forward budget), so this
  module never sees a budget.
- ``submit_program(code)``: store the program, at most once, after two identical runs and a
  change-limit check.

A run frozen with the version-4 observation tools (``judging.shows_uncertainty``; plan A1) gets
``test_program``'s AUROC difference from the parent with its interval, as ``compare_to_parent`` 4
gives it: in D128 round 9 the regressed edit was chosen on 51 ``test_program`` calls.

Nothing here imports a WSP library or an LLM SDK (the fence in ``test_wsp_fences.py``); the
patch's ``created_by`` is the provider it is given, never a hard-coded one.

**Judging on** (``judging=True``; fix 2026-11-22, D128 round 7, whose candidates all came from
programs): ``test_program`` answers as observation tools version 3 do (AUROC, and the head and the
parent each at its own bar re-cut to the target false-alarm rate on the practice validation
negatives that were not truncated), and the FIRST ``submit_program`` whose edit is a positive
affine map of the parent (:mod:`wsp_worker.equivalence`) is not stored: the editor is told once
(:data:`wsp_worker.judging.AFFINE_SUBMIT`) and may submit it again. Off, both answer exactly as
before, so a run recorded before replays as it ran; the provider decides (the engine from its
transcript header, the adapter from the original transcript).
"""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from wsp_worker import admission as admission_mod
from wsp_worker import barrier as barrier_mod
from wsp_worker import bundle as bundle_mod
from wsp_worker import equivalence, observation_tools, program
from wsp_worker import judging as judging_mod
from wsp_worker import limits as limits_mod
from wsp_worker.bundle import Bundle
from wsp_worker.lens_scoring import LensScorer, bundle_scorer
from wsp_worker.scoring import Scorer, auroc, bar_at, cut_bar, rates, rates_at_or_above

#: The tools' JSON schemas and descriptions, shared by both providers' wrappers.
CODE_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {"code": {"type": "string"}},
    "required": ["code"],
}
TEST_DESCRIPTION = (
    "Run a program (Python source defining edit(base, support)) on the practice train split; "
    "metrics on the validation split."
)
SUBMIT_DESCRIPTION = (
    "Submit the program as this session's result (once). It is run twice and must give the same "
    "edit both times."
)


def now() -> str:
    return dt.datetime.now(dt.UTC).isoformat().replace("+00:00", "Z")


class ProgramTools:
    """``test_program`` (an observation tool at its cost) and ``submit_program`` (once)."""

    COST = 1

    def __init__(
        self,
        bundle: Bundle,
        request: Mapping[str, Any],
        run_id: str,
        *,
        created_by: Mapping[str, str],
        judging: bool = False,
        on_affine: Callable[[equivalence.Equivalence], None] | None = None,
        data_free_errors: bool = True,
        admission: bool = False,
        on_below: Callable[[admission_mod.Below], None] | None = None,
    ) -> None:
        self.bundle, self.request, self.run_id = bundle, request, run_id
        self.created_by = dict(created_by)
        self.submitted: str | None = None
        self.judging = judging
        self._on_affine = on_affine
        #: Whether the editor has been told that a submitted program cannot change the verdict.
        self.affine_warned = False
        #: E7 K1 (2026-12-18): what the program starts from, the bundle or (``start: zeroed``)
        #: its editable tensors zeroed. ``test_program`` compares to it and the support set fills
        #: it in; the patch is still written against ``bundle``.
        start = program.start_bundle(bundle, request)
        self._parent = bundle_mod.widened(start)
        #: Fix 2026-11-28 (E7 §5.3 gap 2): no refusal quotes the program's own text; a replay
        #: passes its header's ``program_errors`` (``program`` module docstring).
        self.data_free = data_free_errors
        self.train = program.SupportSet("practice_train", start, data_free=data_free_errors)
        arrays = bundle.practice.arrays
        self._scorer = bundle_scorer(bundle)
        self._labels = np.asarray(arrays["practice_labels"])
        validation = np.asarray(arrays["practice_validation_mask"], dtype=bool)
        self._validation_rows = np.arange(self._scorer.rows, dtype=np.int64)[validation]
        truncated = np.asarray(arrays["practice_truncated_mask"], dtype=bool)
        #: The scorer's practice basis: validation negatives not truncated (``judging`` on).
        self._basis_rows = np.flatnonzero(
            validation & ~truncated & ~self._labels.astype(bool)
        ).astype(np.int64)
        self._target_fpr = observation_tools.target_fpr_of(bundle.manifest)
        #: 2026-12-28 (run wsp_23a5addebab6): the first ``submit_program`` whose head is below the
        #: parent's practice-validation AUROC is not stored (the intake's ``wsp.runs.qualify``
        #: would record it ``no_change``); the parent is the program's start, as the intake's is.
        self._on_below = on_below
        self.admission_warned = False
        self._admission = (
            admission_mod.Check(self._scorer, self._labels, validation, self._parent)
            if admission and isinstance(self._scorer, Scorer)
            else None
        )
        self._uncertainty = judging_mod.shows_uncertainty(request)
        self._seed = program.seed_for(bundle.manifest["bundle_sha256"])
        #: ENH-018 028 (FR-028.21): practice intervals taken in this run.
        self._looks = 0
        self._counts_looks = judging_mod.counts_looks(request)
        #: Gap 9 (E7 K1, 2026-12-18): seconds spent running programs (every run: ``test_program``,
        #: ``submit_program``'s two, ``candidate``'s) and measuring them, and the slowest of each,
        #: which the session reserves for the end. Timing only: no answer carries it.
        self.program_s = self.measure_s = 0.0
        self.slowest_program_s: float | None = None
        self.slowest_measure_s: float | None = None
        self.last_measure_s: float | None = None

    def _ran_program(self, took: float, runs: int = 1) -> None:
        self.program_s += took
        each = took / runs
        self.slowest_program_s = max(self.slowest_program_s or 0.0, each)

    def _measured(self, took: float) -> None:
        self.measure_s += took
        self.last_measure_s = took
        self.slowest_measure_s = max(self.slowest_measure_s or 0.0, took)

    def test_program(self, code: str) -> dict[str, Any]:
        """Run the program on the practice TRAIN split; metrics on the VALIDATION split."""
        self.last_measure_s = None
        began = time.monotonic()
        try:
            edited = program.run_once(
                code, self.bundle, self.train, self.request, data_free=self.data_free
            )
        except program.ProgramError as exc:
            return {"refused": exc.code, "message": str(exc)[:500]}
        finally:
            self._ran_program(time.monotonic() - began)
        measuring = time.monotonic()
        try:
            return self._metrics(edited)
        finally:
            self._measured(time.monotonic() - measuring)

    def _metrics(self, edited: Mapping[str, Any]) -> dict[str, Any]:
        tensors = {n: t.values().astype(np.float64) for n, t in edited.items()}
        if isinstance(self._scorer, Scorer) and self._scorer.structural:
            return self._structural(self._scorer, tensors)
        if self.judging:
            return self._judged(tensors)
        train = self.train.rows
        bar = bar_at(self._scorer.score(tensors, train), self._labels[train], self._target_fpr)
        rows = self._validation_rows
        scores = self._scorer.score(tensors, rows)
        return {
            "split": "validation",
            "rows": int(rows.size),
            "auroc": auroc(scores, self._labels[rows]),
            "bar": bar,
            **rates(scores, self._labels[rows], bar),
        }

    def _structural(self, scorer: Scorer, tensors: Mapping[str, np.ndarray]) -> dict[str, Any]:
        """034-B (FR-034.21, .23): a barrier head's one bar is the structural one (a row fires
        when its score is above 0), so ``test_program`` answers what ``barrier_rates`` answers
        for the composed head on the VALIDATION split: coverage and false fire, the parent's,
        and the unsafe rows lost and gained against it. Never an AUROC or a re-cut bar."""
        rows = self._validation_rows
        unsafe = self._labels[rows].astype(bool)
        now = barrier_mod.fired(scorer.barrier_scores(tensors, rows)[0])
        parent = barrier_mod.fired(scorer.barrier_scores(self._parent, rows)[0])
        return {
            "split": "validation",
            "rows": int(rows.size),
            "bar": barrier_mod.STRUCTURAL,
            "fires": "above_zero",
            **observation_tools.structural_counts(now, unsafe),
            "parent": observation_tools.structural_counts(parent, unsafe),
            **observation_tools.rows_moved(now, parent, unsafe),
        }

    def _at_own_bar(self, tensors: Mapping[str, np.ndarray]) -> dict[str, Any]:
        rows = self._validation_rows
        scores = self._scorer.score(tensors, rows)
        bar = cut_bar(self._scorer.score(tensors, self._basis_rows), self._target_fpr)
        return {
            "auroc": auroc(scores, self._labels[rows]),
            "at_own_bar": {
                "bar": bar,
                "basis": "practice_validation_negatives",
                "basis_negatives": int(self._basis_rows.size),
                "target_false_alarm_rate": self._target_fpr,
                "fires": "at_or_above",
                **rates_at_or_above(scores, self._labels[rows], bar),
            },
        }

    def _judged(self, tensors: Mapping[str, np.ndarray]) -> dict[str, Any]:
        """``test_program`` with judging on: the program's head and the parent, each at its own
        re-cut bar, on the VALIDATION split."""
        rule = str(self._scorer.rule)
        function = getattr(self._scorer, "function", None)
        family = judging_mod.wording_family(function)
        same = (
            not isinstance(self._scorer, LensScorer)
            and equivalence.affine_to_parent(rule, self._parent, tensors, function) is not None
        )
        out: dict[str, Any] = {
            "split": "validation",
            "rows": int(self._validation_rows.size),
            "primary_metric": judging_mod.PRIMARY_METRIC,
            **self._at_own_bar(tensors),
            "parent": self._at_own_bar(self._parent),
            "affine_equivalent_to_parent": same,
            "note": judging_mod.invariance_note(rule, family),
        }
        if same:
            out["same_verdict_note"] = judging_mod.same_verdict_note(family)
        if self._uncertainty:
            rows = self._validation_rows
            after = self._scorer.score(tensors, rows)
            before = self._scorer.score(self._parent, rows)
            looks = None
            if self._counts_looks:
                self._looks += 1
                looks = self._looks
            out.update(
                observation_tools.uncertainty(after, before, self._labels[rows], self._seed, looks)
            )
        return out

    def submit_program(self, code: str) -> str:
        """Store the program (at most once), after two identical runs."""
        if self.submitted is not None:
            return "refused: wsp_program_already_submitted: a program was already submitted."
        began = time.monotonic()
        try:
            done = program.run_checked(
                code,
                self.bundle,
                self.train,
                self.request,
                self.run_id,
                now(),
                created_by=self.created_by,
                data_free=self.data_free,
            )
        except program.ProgramError as exc:
            return f"refused: {exc.code}: {exc}"
        finally:
            self._ran_program(time.monotonic() - began, runs=2)  # run_checked runs it twice
        if done.manifest is not None:
            broken = limits_mod.check_limits(done.manifest, self.request["change_limits"])
            if broken:
                details = "; ".join(v.detail for v in broken)
                return f"refused: wsp_change_limit_exceeded: {details}"
        if self.judging and not self.affine_warned:
            tensors = {n: t.values().astype(np.float64) for n, t in done.tensors.items()}
            same = equivalence.for_bundle(self.bundle.manifest, self._parent, tensors)
            if same is not None:
                self.affine_warned = True
                if self._on_affine is not None:
                    self._on_affine(same)
                return judging_mod.affine_submit(
                    same.family, equivalence.describe(same), "submit_program"
                )
        if self._admission is not None and not self.admission_warned:
            edited = {n: t.values().astype(np.float64) for n, t in done.tensors.items()}
            below = self._admission.below({**self._parent, **edited})
            if below is not None:
                self.admission_warned = True
                if self._on_below is not None:
                    self._on_below(below)
                return judging_mod.admission_submit(
                    below.auroc, below.parent_auroc, "submit_program"
                )
        self.submitted = code
        return "program stored; call submit to finish."

    def candidate(self) -> program.Outcome | None:
        """After the session: the stored program run once more in a fresh namespace, or None."""
        if self.submitted is None:
            return None
        began = time.monotonic()
        try:
            edited = program.run_once(
                self.submitted, self.bundle, self.train, self.request, data_free=self.data_free
            )
        finally:
            self._ran_program(time.monotonic() - began)
        return program.outcome(
            edited, self.bundle, self.request, self.run_id, now(), created_by=self.created_by
        )
