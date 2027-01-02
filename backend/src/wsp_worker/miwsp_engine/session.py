"""The engine's session loop (feature 018; FR-018.5 to .7, .11 to .14; FTDD §6.2; FTID §3.5).

Inputs: the child line the supervisor writes (``mode, run_id, spec{request, manifest, editor},
files, gateway, paths``). Outputs, in ``/out`` only, under the names the intake knows:
``result.json``, ``transcript.jsonl``, ``patch/`` and, in program style, ``program.py``.

1. **Load** the bundle (``bundle.load``); the store holds the editable tensors (zeros in a
   ``create``); the observation tools are built (an unknown one refuses before anything runs).
2. **Isolate** (FR-018.14): ``prctl(PR_SET_DUMPABLE, 0)``, then unlink the practice and activation
   files from ``/work`` (their maps stay open here), THEN spawn the kernel grandchild.
3b. **The repeat guard** (fix 2026-11-21, runs ``wsp_7767fb91254b``, ``wsp_554d3932d108``): an
   action identical to one already run (same tool, same arguments, :data:`PURE_TOOLS` or a
   forward pass) on the same weights (the store's sha256) is not run and not charged; the editor
   is told ``prompts.REPEATED`` with the turn that ran it, and ``repeated_turns`` counts it (the
   transcript's ``{event: repeated}`` line too). After :data:`MAX_REPEATS` with no new
   measurement between them (a forward pass that ran and was charged; an edit alone is not
   progress) the session moves to the submit-only turn. A replay recomputes the same decisions
   from the same transcript, under the header's ``feedback`` (absent: the count was over the
   whole session, and the texts were the older ones).
3. **Each turn:** budgets first (90% of tokens, cost and time, as the ``weightspace`` adapter
   did); the context guard (a handoff, never an overflow); one request; exactly one action
   (``protocol.one_action``); a refused reply runs nothing and costs the turn. A reply with no
   action gets ``weightspace``'s nudge; after two, the next one ends the run ``answered``.
3c. **A lost reply** (fix 2026-11-22, D128 round 7, run ``wsp_e571f6971fd2``): a call whose
   reply never came (``client.LOST_REPLY_CODES``: the gateway unreachable or given up on, or its
   upstream call failed, as a reply past the call time limit does) no longer ends the session. It
   is recorded (``{event: lost_reply, turn, code, n}``), counted as a refused turn (it used its
   step), and the editor is told ``prompts.LOST_REPLY`` once, in the next user message; the loop
   goes on while the budgets allow. A SECOND lost reply in a row ends the session gracefully, as
   the time budget does (step 4a): stop ``time_budget`` with the cause ``editor_reply_lost``
   (:data:`LOST_STOP`, :data:`LOST_CAUSE`), the final submit-only turn offered, and the
   transcript, ledger, patch and usage kept. A reply lost in that final turn ends it with no
   answer, never with an error. A replay replays each lost reply at the turn it was lost
   (``transcript.read_script``).
4. **When the steps or a budget run out,** one last turn offers ``submit`` alone.
4a. **A graceful end before the hard kill** (fix 2026-11-21, run ``wsp_cb092cedad97``). Time is
   measured to the SUPERVISOR's deadline (``time_left_s`` in the child line, read when the
   session started; it kills the child at the budget with nothing written), and the stop comes
   early enough for one more turn: ``time_budget`` when the time left is at most the larger of
   the 10% share and the longest turn so far plus the final turn (the longest request plus
   :data:`FINAL_MARGIN_S`, at most the share). Once per budget (time, tokens, cost, forward
   passes), when 80% of the engine's share is used or two more turns of the largest so far would
   reach the stop, the editor is told ``prompts.NEARLY_UP_*``: checkpoint, then submit the best
   weights now. A forward pass that would not finish before the final turn's reserve is not run
   (``prompts.NO_TIME_FOR_FORWARD``, not charged): a tool call is the one thing that cannot be
   interrupted, and one that straddled the kill lost the whole session.
5. **``submit``** is refused while the live edit breaks a change limit (the loop goes on).
5a. **How the result is judged** (fix 2026-11-22, D128 round 7: three candidates changed only the
   bias, which the verdict cannot see). With judging on, the context carries
   ``judging.section`` (both providers get the same text), and the FIRST ``submit`` (or
   ``submit_program``) of an edit that is a positive affine map of the parent
   (``wsp_worker.equivalence``) is not accepted: the editor is told once
   (``judging.AFFINE_SUBMIT``), may submit again, and the transcript gets
   ``{event: affine_equivalent_submit, turn, tool, equivalence, scale}``. Not in the final
   submit-only turn, where the editor could not answer it. Judging is on in every session; a
   replay follows the original's transcript header (``judging``; absent: off, as it ran).
5b. **Write noise** (2026-11-26, FU-3's finding, run ``wsp_4f035a6d8a61``: the editor meant to
   scale ``weight[4]``, wrote all 8 entries back from 4-digit readings, was told "8/8 changed",
   and its answer named only ``weight[4]``). An accepted ``write_tensor``, or a ``python`` run
   that wrote ``W``, ends its answer with ``prompts.WRITE_NOISE`` when some entries it changed
   moved by no more than a reading at ``tools.DISPLAY_PRECISION`` digits rounds away
   (``store.below_display``), and the transcript gets ``{event: write_noise, turn, tool,
   precision, changed, noise, tensors: [{name, entries, indices}]}``. A flag only: the write is
   kept as it was made, nothing is refused, and the patch, ``result.json`` and the run document
   are unchanged. On in every editing session; a replay follows the header's ``write_noise``
   (absent: off, as it ran).
5c. **An edit already measured and reverted** (2026-11-28, run ``wsp_0d4a2f916c9c``, phase-2
   E1r: from turn 80 to turn 100 the editor made the same weights nine times, each followed by a
   revert, about 20 of its 100 steps, and ended at ``max_steps`` with ``no_change``). The session
   records the first measurement (a forward pass that ran and was charged) on each weights
   sha256, with its figures (``paging.numbers_of``), and the first ``revert`` or ``restore`` that
   left those weights after it. A ``python`` or ``write_tensor`` that CHANGES the weights to ones
   so measured and reverted ends its answer with ``prompts.EDIT_REPEATED`` (the measurement's
   turn, tool and figures, and the revert's turn), counts in ``repeated_turns`` (the run's one
   repeat counter, which until then counted only the actions step 3b did not run), and the
   transcript gets ``{event: edit_repeated, turn, tool, weights, measured_turn, reverted_turn,
   n}``. The edit is kept and nothing is refused; it does not count toward step 3b's stop. On in
   every editing session; a replay follows the header's ``edit_repeats`` (absent: off, so E1r and
   every run recorded before replay bit for bit).
5d. **A cut-off reply lowers the output ceiling** (2026-11-28, run ``wsp_3417a18bc85d``, phase-2
   E7: with the output cap off, four replies ran to the 32,000-token ceiling, about 870 s each,
   58 of its 95 minutes; E3 the same). In a session whose cap is off, the first reply cut off at
   the length or time limit (``proto.Refusal.cut_off``) lowers the session's own output ceiling to
   :data:`CUT_OFF_CAP_TOKENS` through the per-turn cap's rule (``context.output_cap``: at most an
   eighth of the window, never below the gateway's floor) and never above the pushed ceiling:
   every later request names that cap (``max_tokens``), as a capped session's does, and its
   thinking share is the capped one. The refusal's answer ends with ``prompts.CUT_OFF_CAPPED``,
   the transcript gets ``{event: ceiling_lowered, turn, from, to, why: cut_off}`` and
   ``result.json``'s engine block ``output_ceiling_lowered_to``, which the intake stores as the
   run's ``output_ceiling_tokens`` with ``output_ceiling_lowered`` true. A capped session already
   names its cap and is unchanged. On in every session; a replay follows the header's
   ``cut_off_cap`` (absent: off, so E7 and every run recorded before replay as they ran).
5e. **A write that disables a sub-barrier** (034-B, FR-034.25, FTID IC-4). On a barrier head, an
   accepted ``write_tensor`` or ``python`` run that leaves a layer weight or LayerNorm weight it
   wrote all zeros (``wsp_worker.barrier.disabled_barriers``: that sub-barrier's output no longer
   depends on the activations) ends its answer with ``prompts.BARRIER_DISABLED``, and the
   transcript gets ``{event: barrier_disabled, turn, tool, barriers}``. Advice only: the write is
   kept; the backend refuses such a candidate (``wsp_barrier_disabled``). On in every editing
   session on a barrier head; a replay follows the header's ``barrier_advice`` (absent: off).
5f. **A submit the intake would refuse** (2026-12-28, run ``wsp_23a5addebab6``: an edit at
   practice-validation AUROC 0.996232 against the parent's 0.996274, within noise, was recorded
   ``no_change`` by ``wsp.runs.qualify``, and no text had stated that rule). In an editing
   session (or a program's ``submit_program``) on a head the probe scorer scores, the FIRST
   ``submit`` of weights whose practice-validation AUROC is below the parent's (the intake's own
   comparison and parent, ``wsp_worker.admission``) is not accepted: the editor is told once
   (``judging.ADMISSION_SUBMIT``, both AUROCs to six places), may submit again, and the transcript
   gets ``{event: below_parent_submit, turn, tool, auroc, parent_auroc}``; the judging section
   ends with ``judging.ADMISSION_RULE``. It spends no forward pass or evaluation, and is not in the
   final submit-only turn. On in every such session; a replay follows the header's ``admission``
   (absent: off, so every run recorded before replays as it ran).
6. **At the end, whatever happened** (``try/finally``): the patch from the store against the
   bundle's bits, ``result.json`` (``stop_reason``, ``failure``, ``forward_used``, and
   ``engine{action_protocol, handoffs, refused_turns, kernel_restarts, reasoning_turns}``) and the
   transcript.
7. **Thinking** (2026-11-21): the request's frozen ``thinking`` and ``thinking_tokens``. With
   ``on`` every request asks for the action's cap plus the reasoning allowance
   (``context.thinking_allowance``, bounded by the window) and the guard counts both; the reply's
   reasoning is recorded in the transcript (``reasoning {text, source}`` on the assistant line)
   and counted (``reasoning_turns``), never parsed and never sent back. A thinking turn's time and
   tokens are what the turn measures, so the graceful end's longest-turn and largest-turn figures
   (step 4a) include them.
7a. **The room of an uncapped turn** (fix 2026-11-21, run ``wsp_855a74f820ff``). With the output
   cap off, the gateway sizes the cap. The engine predicts that cap from the gateway's own prompt
   estimate (``context.gateway_cap``) and sends the reasoning share the gateway would leave. A
   share under 256 sends the turn with thinking off (``{event: thinking_skipped, why: room}``).
   A room under one action's 256 tokens is never sent: the conversation is handed off, and a task
   that still leaves none ends ``editor_context_window_too_small``. A submit the submit-only turn
   cannot read is asked for ONCE more, with thinking off (``{event: submit_retry}``).

8. **Paging and the ledger** (operator, 2026-11-21; ``paging.py``; the frozen request's
   ``paging``): after each action that ran, its ledger row (a measurement or an edit) and its
   result offered to the pager; before a request, at most every few turns, a batched page event
   (stubs for results past the keep window, and the ledger moved to the history's end); ``recall``
   among the tools; the handoff, now the last resort, carries the ledger and the pages. Counted
   in ``engine{pages_out, recalls, ledger_rows, peak_prompt_tokens}``; the transcript gets
   ``{event: page_out | recall | ledger}`` lines and the configuration in its header.
8a. **A recall answers its page verbatim** (2026-12-29, run ``wsp_22030d9763d7``: a page is a
   tool answer as first sent, already cut to the tool-output limit with the cut's note, so it is
   longer than the limit; its ``recall`` was cut again, lost 28 characters, no longer equalled its
   page, was logged ``{event: recall, found: false}`` and offered to the pager as a NEW page, which
   was paged out and recalled again). In a session that pages out, ``recall`` is ``bounded``: its
   answer is the stored page exactly, never cut again (at most the limit and the short notes its
   first answer carried), so it keeps its page's id and logs ``found: true``. The append-only
   ``recall`` (feature 020) was already bounded and is unchanged. On in every session that pages
   out; a replay follows the header's ``recall_verbatim`` (absent: off, so every run recorded
   before replays as it ran).

The child log (stdout, drained by the supervisor) gets one line per turn, built from named fields
only, so the gateway token can never reach it.
"""

from __future__ import annotations

import ctypes
import datetime as dt
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from wsp_worker import admission as admission_mod
from wsp_worker import barrier as barrier_mod
from wsp_worker import bundle as bundle_mod
from wsp_worker import (
    equivalence,
    judging,
    observation_tools,
    patch_writer,
    program,
    submitted_measure,
    tensor_read,
)
from wsp_worker import fitting as fitting_mod
from wsp_worker import kinds as kinds_mod
from wsp_worker import lens as lens_math
from wsp_worker.bundle import Bundle
from wsp_worker.miwsp_engine import a2 as a2_mod
from wsp_worker.miwsp_engine import context, paging, prefix, prompts
from wsp_worker.miwsp_engine import protocol as proto
from wsp_worker.miwsp_engine import tools as tools_mod
from wsp_worker.miwsp_engine.client import (
    LOST_REPLY_CODES,
    ClientError,
    GatewayClient,
    ModelClient,
)
from wsp_worker.miwsp_engine.kernel import EXEC_TIMEOUT_S, Kernel, KernelError
from wsp_worker.miwsp_engine.store import Refused, TensorStore
from wsp_worker.miwsp_engine.transcript import (
    TranscriptWriter,
    read_header,
    read_script,
    read_window_event,
)
from wsp_worker.program_tools import ProgramTools
from wsp_worker.scoring import Scorer

BUDGET_SHARE = 0.9
#: The share of each of the engine's budgets at which the editor is told it is nearly used up.
NOTICE_SHARE = 0.8
#: Seconds kept beyond the final request for writing the patch, ``result.json`` and the
#: transcript (they take well under a second for a probe head).
FINAL_MARGIN_S = 10.0
#: The prior for a forward pass's time before one has been seen: the practice bytes read at
#: this rate. Benchmark 2026-11-21 (``backend/scripts/bench_wsp_scorer.py``, page cache dropped,
#: two CPUs): 1.85 GB/s of fp16 activations; this is about half, to be safe.
FORWARD_BYTES_PER_S = 1.0e9
DEFAULT_MAX_STEPS = 50
#: The repeat guard (step 3b): after this many repeats, the session moves to the submit-only turn.
MAX_REPEATS = 3
#: What the engine tells the editor about repeats and edits, recorded in the transcript's header
#: (fix 2026-11-22, D128 round 9). 2: see ``prompts.REPEAT_LIMIT_IN_A_ROW``; a read too large to
#: show is a summary (``tensor_read``); and only no-action replies in a row, with no action run
#: between, end the session ``answered``. Absent: as before.
FEEDBACK_VERSION = 2
#: 2026-11-27 (run ``wsp_ba149c57f611``): the kernel binds the reserved names (``R``, ``W``,
#: ``notes``, ``np``) back after every exec, and says so (``kernel_main.RESERVED_NOTE``). Recorded
#: in the header of every session with Python; a replay follows it, so a run recorded before
#: replays with the names left as its code bound them.
RESERVED_NAMES_VERSION = 1
#: 2026-11-27 (same run, whose answer said "No edits applied" over a 10-entry delta): an accepted
#: ``submit`` in an editing session answers how many weights differ from the bundle's
#: (``prompts.SUBMITTED_CHANGES``). Recorded in the header; a replay follows it.
SUBMIT_CHANGES_VERSION = 1
#: Write noise (2026-11-26, step 5b): a write's answer names the entries it changed by no more
#: than a reading rounds away, and the transcript gets ``{event: write_noise}``. Recorded in the
#: header; a replay follows it (absent: neither, as the run was recorded).
WRITE_NOISE_VERSION = 1
#: 2026-11-28 (step 5c, run ``wsp_0d4a2f916c9c``): an edit that recreates weights already
#: measured and then reverted says so (``prompts.EDIT_REPEATED``) and counts in
#: ``repeated_turns``. Recorded in the header of every editing session; a replay follows it.
EDIT_REPEATS_VERSION = 1
#: 2026-12-31 (run ``wsp_37e3800ee58a``): a structured session's prompt says to give every argument,
#: null for a default (``prompts.EVERY_ARGUMENT``). Recorded in the header; a replay follows it.
EVERY_ARGUMENT_VERSION = 1
#: 2026-11-28 (step 5d, run ``wsp_3417a18bc85d``): a cut-off reply in a session with the output
#: cap off lowers the session's output ceiling; recorded in the header, a replay follows it.
CUT_OFF_CAP_VERSION = 1
#: 2026-12-29 (step 8a, run ``wsp_22030d9763d7``): a paging session's ``recall`` answers its page
#: verbatim, never cut again at the tool-output limit; recorded in the header, a replay follows it.
RECALL_VERBATIM_VERSION = 1
#: 034-B (FR-034.25, FTID IC-4; step 5e): in an editing session on a barrier head, a write that
#: leaves a sub-barrier disabled (``wsp_worker.barrier.disabled_barriers`` over the tensors it
#: wrote) ends its answer with ``prompts.BARRIER_DISABLED``. Advice only. Recorded in the header
#: of such a session; a replay follows it (absent: off).
BARRIER_ADVICE_VERSION = 1
#: 2026-11-28 (E7 §5.3 gap 2): in a program session no refusal quotes the program's own text
#: (``wsp_worker.program``'s docstring). Recorded in the header of every program session; a
#: replay follows it, so a program run recorded before replays with the texts it was given.
PROGRAM_ERRORS_VERSION = 1
#: E7 (2026-12-12): a session that builds from zero gets ``prompts.CONSTRUCT_MODE`` in place of
#: WRITE's line, and its store starts zeroed only without ``keep_weights`` (before, a ``create``
#: session with ``keep_weights`` started zeroed too, while its lineage named the bundle). Recorded
#: in the header of every such session; a replay follows it, so E7 ``wsp_3417a18bc85d`` and every
#: run recorded before replay as they ran.
#: 2 (F1, 2026-12-17, E7 control ``wsp_2ded5ac573e0``): the line names ``forward_class_statistics``
#: only when the session offers it (``prompts.construct_mode``); 1 named it in every session. A
#: replay reads the version its header recorded.
CONSTRUCT_TEXT_VERSION = 2
#: A header naming any other version replays with no construct text (WRITE's line), as one
#: without the field does.
CONSTRUCT_TEXT_VERSIONS = (1, 2)
#: Gap 9 (E7 K1 ``wsp_85e19f679756``, 2026-12-18): program turns took 6 to 11 minutes, the stop
#: kept back only the final turn, and the stored program's rerun (``ProgramTools.candidate``) then
#: left no time to measure the submitted weights (``no_time``). With this on, the time stop also
#: keeps back the end's own work (:meth:`Session._end_reserve_s`): the slowest program run seen
#: (program style), then :data:`MEASURE_SAFETY` times the slowest measurement seen (the bytes
#: prior before any), then ``submitted_measure.MARGIN_S``. Every figure comes from this run's own
#: timings, never a model's. The ``submitted_measured`` line then says how long it took or, when
#: not measured, the time left and needed; ``result.json`` carries ``time_split``. Recorded in the
#: header of every session the measurement applies to; a replay follows it (absent: off).
MEASURE_RESERVE_VERSION = 1
#: The reserve's multiple of the slowest measurement seen (the measurement before gap 9 used 2).
MEASURE_SAFETY = 2.0
#: Step 5d's cap before ``context.output_cap``'s bounds: twice the capped sessions' default
#: (``context.DEFAULT_OUTPUT_CAP``, 2,048), since this session chose to run without a cap, and the
#: reasoning allowance's default (``context.DEFAULT_THINKING_TOKENS``): room for one action and
#: its short account, and an eighth of the 32,000 that four of E7's replies ran to.
CUT_OFF_CAP_TOKENS = 4_096
#: The edits step 5c watches: the two tools that write weights the editor computed.
#: ``revert`` and ``restore`` are what it watches FOR, so they are not among them.
EDIT_TOOLS = frozenset({"python", "write_tensor"})
#: The tools whose run leaves the weights they ran on reverted (step 5c).
REVERT_TOOLS = frozenset({"revert", "restore"})
#: Tools whose answer depends only on their arguments and the weights, besides every tool with a
#: forward-pass cost: a repeat of one on the same weights would answer the same. ``python`` is
#: not one (the kernel keeps state between runs), nor any tool that edits or submits.
PURE_TOOLS = frozenset({"list_tensors", "describe_tensor", "read_tensor", "diff"})
#: A paged handoff's summary keeps the full ledger while it takes at most this share of the room
#: the bare restart leaves before the next handoff; else the compact one (the newest rows), else
#: the page ids alone (step 8), so a small window is not crowded by its own summary.
HANDOFF_LEDGER_SHARE = 0.25
PR_SET_DUMPABLE = 4
#: Step 3c: lost replies in a row that end the session, its stop, and the cause it records (the
#: run completes, as at a budget: ``wsp.runs.BUDGET_STOPS``; no new stop reason, no schema change).
MAX_LOST_IN_A_ROW = 2
LOST_STOP = "time_budget"
LOST_CAUSE = "editor_reply_lost"
#: A2 (2026-12-13): on in every live session (``Session``'s ``a2`` option is for tests).
A2_LIVE = True
#: A2 (FR-018.26): the replies counted as malformed, and the cause the run ends with past the
#: stated retries.
MALFORMED_KINDS = frozenset({"unparseable", "multiple_actions"})
MALFORMED_CAUSE = "editor_malformed_replies"
#: Room kept for the closing line of an append-only ``recall`` inside the tool-output limit.
RECALL_LINE_ROOM = 200
#: A2 (FR-018.27, FR-016.56): the stop of a session that submitted nothing admissible.
ABSTAINED = "abstained"
#: The kernel's tensor files, under ``/work`` (wiped with it at the session's end).
KERNEL_DIR = "kernel"
PRACTICE_FILE_ROLES = (
    "practice_activations",
    # Feature 025: a jlens_layers bundle's final residuals are practice data too.
    "practice_final_residual",
    *bundle_mod.PRACTICE_ROLES,
    *bundle_mod.SUPPLEMENT_FILE_ROLES,
)


def provider() -> dict[str, str]:
    from wsp_worker.miwsp_engine import PROVIDER_ID, VERSION

    return {"provider": PROVIDER_ID, "provider_version": VERSION}


def set_undumpable() -> None:
    """``PR_SET_DUMPABLE 0``: a same-uid grandchild can then open none of this process's
    ``/proc/<pid>/{environ,mem,fd,map_files}`` (FR-018.14). Raises when the call fails."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise KernelError("worker_kernel_isolation_failed", "PR_SET_DUMPABLE failed")


def unlink_practice(work: Path, manifest: Mapping[str, Any]) -> list[str]:
    """Remove the practice and activation files from ``/work`` (their maps stay open here)."""
    gone = []
    for entry in manifest.get("files", []):
        if entry.get("role") in PRACTICE_FILE_ROLES:
            path = work / str(entry["name"])
            path.unlink(missing_ok=True)
            gone.append(str(path))
    return gone


def cost_of(usage: proto.Usage, prices: Mapping[str, Any]) -> float:
    """USD for one request, as the gateway prices it (``meter.metered``): an absent cache price
    is the input price."""

    def price(key: str) -> float:
        value = prices.get(key)
        return float(prices["input"] if value is None else value)

    fresh = max(usage.input_tokens - usage.cache_read - usage.cache_write, 0)
    return (
        fresh * price("input")
        + usage.cache_read * price("cache_read")
        + usage.cache_write * price("cache_write")
        + usage.output_tokens * price("output")
    ) / 1e6


def now() -> str:
    return dt.datetime.now(dt.UTC).isoformat().replace("+00:00", "Z")


def observation_context(
    bundle: Bundle, store: TensorStore
) -> observation_tools.Context | observation_tools.LensContext:
    """The practice view and the live head tensors (editable from the store, the rest fixed);
    the same context the ``weightspace`` adapter built (``observation_context``). A J-Lens bundle
    (feature 025) gets the lens tools' context instead."""
    arrays = bundle.practice.arrays
    fixed = bundle_mod.widened(bundle)

    def current() -> dict[str, np.ndarray]:
        live = {n: np.asarray(v, dtype=np.float64) for n, v in store.values.items()}
        return {**fixed, **live}

    if bundle.manifest["bundle_kind"] in bundle_mod.LENS_KINDS:
        return lens_observation_context(bundle, current, fixed)

    view = observation_tools.PracticeView(
        scorer=Scorer(
            bundle.manifest["function"], bundle.practice.activations, arrays["practice_offsets"]
        ),
        labels=np.asarray(arrays["practice_labels"]),
        validation=np.asarray(arrays["practice_validation_mask"], dtype=bool),
        truncated=np.asarray(arrays["practice_truncated_mask"], dtype=bool),
        target_fpr=observation_tools.target_fpr_of(bundle.manifest),
        shipped_bar=observation_tools.shipped_bar_of(bundle.manifest),
        supplement=supplement_view(bundle),
    )
    return observation_tools.Context(
        view, current, fixed, program.seed_for(bundle.manifest["bundle_sha256"])
    )


def lens_observation_context(
    bundle: Bundle,
    current: Callable[[], dict[str, np.ndarray]],
    fixed: dict[str, np.ndarray],
) -> observation_tools.LensContext:
    """Feature 025: a J-Lens bundle's practice view (practice files only, WR-14), its supplements
    as negatives-only views, and the live tensors."""
    arrays = bundle.practice.arrays
    manifest = bundle.manifest
    eps = (manifest["function"].get("jlens") or {}).get("eps")
    supplements: list[observation_tools.LensSupplement] = []
    supplement = bundle.practice.supplement
    if supplement is not None:
        offsets = np.asarray(supplement.arrays["supplement_offsets"], dtype=np.int64)
        first = 0
        for index, entry in enumerate(supplement.entries):
            rows = int(entry["rows"])
            window = offsets[first : first + rows + 1]
            first += rows
            supplements.append(
                observation_tools.LensSupplement(
                    str(entry.get("view_id") or f"supplement_{index}"),
                    np.asarray(supplement.activations[int(window[0]) : int(window[-1])]),
                    window - window[0],
                )
            )
    view = observation_tools.LensView(
        activations=bundle.practice.activations,
        final=bundle.practice.final,
        offsets=np.asarray(arrays["practice_offsets"], dtype=np.int64),
        labels=np.asarray(arrays["practice_labels"]),
        validation=np.asarray(arrays["practice_validation_mask"], dtype=bool),
        layers=tuple(int(n) for n in manifest["identity"]["layers"]),
        eps=lens_math.DEFAULT_EPS if eps is None else float(eps),
        supplements=tuple(supplements),
        unembedding=bundle.tensors.get("unembedding"),
    )
    return observation_tools.LensContext(
        view, current, fixed, program.seed_for(manifest["bundle_sha256"])
    )


def supplement_view(bundle: Bundle) -> observation_tools.SupplementView | None:
    """The bundle's validation-only supplements behind their own scorer, or ``None``."""
    supplement = bundle.practice.supplement
    if supplement is None:
        return None
    arrays = supplement.arrays
    return observation_tools.SupplementView(
        scorer=Scorer(
            bundle.manifest["function"], supplement.activations, arrays["supplement_offsets"]
        ),
        labels=np.asarray(arrays["supplement_labels"]),
        truncated=np.asarray(arrays["supplement_truncated_mask"], dtype=bool),
        entries=supplement.entries,
    )


def context_text(bundle: Bundle) -> str:
    """The function's description and the tensors' roles. NEVER the practice data."""
    lines = [bundle.manifest["function"]["description"], "", "Tensors:"]
    for t in bundle.manifest["tensors"]:
        role = "editable" if t["editable"] else "read-only (not given to you)"
        lines.append(f"- {t['name']} {t['dtype']} {t['shape']}: {role}")
    return "\n".join(lines)


#: Step 5b: the noisy entries a write's note names per tensor, and its event records.
NOISE_SHOWN = 16
NOISE_EVENT_INDICES = 64


def _noise_where(name: str, shape: tuple[int, ...], idx: np.ndarray) -> str:
    """``weight at 0, 1, 3`` (a vector) or ``W at (0, 3), (1, 2)``, the first :data:`NOISE_SHOWN`
    positions and how many more."""
    shown = idx[:NOISE_SHOWN].tolist()
    if len(shape) <= 1:
        parts = [str(i) for i in shown]
    else:
        parts = [
            "(" + ", ".join(str(int(p)) for p in np.unravel_index(i, shape)) + ")" for i in shown
        ]
    more = f" and {idx.size - len(shown):,} more" if idx.size > len(shown) else ""
    return f"{name} at {', '.join(parts)}{more}"


class Session:
    """One engine session (or its replay) from the child line."""

    def __init__(
        self,
        line: Mapping[str, Any],
        *,
        client: ModelClient | None = None,
        kernel_timeout_s: float | None = None,
        a2: bool | None = None,
    ) -> None:
        started = time.monotonic()
        spec, paths = line["spec"], line["paths"]
        self.line = line
        self.request: Mapping[str, Any] = spec["request"]
        self.editor: Mapping[str, Any] = spec.get("editor") or {}
        self.replaying = line["mode"] == "replay"
        self.style = str(spec.get("replay_of_mode", "session") if self.replaying else line["mode"])
        self.work, self.out, self.tmp = Path(paths["work"]), Path(paths["out"]), Path(paths["tmp"])
        self.run_id = str(line["run_id"])
        self.kind = str(self.request["kind"])
        self.bundle = bundle_mod.load(self.work, spec["manifest"], list(line["files"]))
        self.can_edit = self.style != "program" and self.kind in ("repair", "create")
        # FU-8 (F18-D15): the frozen request's ``python: "off"`` (absent: on).
        self.python_on = self.request.get("python") != "off"
        # E7 (2026-12-12): on in every new create session; a replay as its original ran (the
        # header's ``construct_text``; absent: off, and the store zeroes as it did then).
        construct_version = (
            read_header(self._pushed("transcript")).get("construct_text")
            if line["mode"] == "replay"
            else CONSTRUCT_TEXT_VERSION
        )
        creates = self.kind == "create" and self.style != "program"
        construct_header = construct_version in CONSTRUCT_TEXT_VERSIONS
        self.construct_text = creates and construct_header and not self.request.get("keep_weights")
        self.construct_version: int | None = (
            int(construct_version)
            if self.construct_text and construct_version is not None
            else None
        )
        # E7 K1 (2026-12-18): a program ``create`` frozen with ``start: zeroed`` starts from zero
        # too, so the session's own reads (inventory, forward tools, Python) see the program's
        # start, never the parent's weights. A recorded request field: a replay follows it and a
        # program run frozen before it starts as it did.
        self.program_zero = self.style == "program" and program.starts_zeroed(self.request)
        self.store = TensorStore(
            self.bundle,
            self.request["change_limits"],
            zero_start=(creates and not (construct_header and self.request.get("keep_weights")))
            or self.program_zero,
        )
        # Step 5a: on in every session; a replay as its original ran (the header's ``judging``).
        self.judging = (
            read_header(self._pushed("transcript")).get("judging") == judging.VERSION
            if self.replaying
            else True
        )
        # Step 3b: on in every session; a replay as its original ran (the header's ``feedback``).
        self.feedback = (
            read_header(self._pushed("transcript")).get("feedback") == FEEDBACK_VERSION
            if self.replaying
            else True
        )
        # FU-2 (operator, 2026-11-25): ``submit`` offers the claimed ``figures`` where the submitted
        # weights are measured afterwards; a replay as its original ran (the header's ``figures``;
        # absent: not offered, so a run recorded before FU-2 replays with its own tool list).
        self.figures = submitted_measure.applies(self.request, self.bundle.manifest) and (
            read_header(self._pushed("transcript")).get("figures")
            == submitted_measure.FIGURES_VERSION
            if self.replaying
            else True
        )
        # Step 5b (2026-11-26): on in every editing session; a replay as its original ran (the
        # header's ``write_noise``; absent: off, so a run recorded before it replays unchanged).
        self.write_noise = self.can_edit and (
            read_header(self._pushed("transcript")).get("write_noise") == WRITE_NOISE_VERSION
            if self.replaying
            else True
        )
        # 2026-11-27 (run wsp_ba149c57f611): on in every session with Python; a replay as its
        # original ran (the header's ``reserved_names``; absent: off, so the names stay as the
        # recorded code bound them and every recorded answer replays bit for bit).
        self.reserved_names = self.python_on and (
            read_header(self._pushed("transcript")).get("reserved_names") == RESERVED_NAMES_VERSION
            if self.replaying
            else True
        )
        # 2026-11-27: the accepted submit's answer counts the changed weights in an editing
        # session; a replay as its original ran (the header's ``submit_changes``).
        self.submit_changes = self.can_edit and (
            read_header(self._pushed("transcript")).get("submit_changes") == SUBMIT_CHANGES_VERSION
            if self.replaying
            else True
        )
        # Step 5c (2026-11-28, run wsp_0d4a2f916c9c): on in every editing session; a replay as
        # its original ran (the header's ``edit_repeats``; absent: off, so a run recorded before,
        # E1r's among them, replays with the answers it was given).
        self.edit_repeats = self.can_edit and (
            read_header(self._pushed("transcript")).get("edit_repeats") == EDIT_REPEATS_VERSION
            if self.replaying
            else True
        )
        # Step 5f (2026-12-28, run wsp_23a5addebab6): on in every session that can submit
        # weights (a repair or create, session or program) on a head the probe scorer scores; a
        # replay as its original ran (the header's ``admission``; absent: off).
        self.admission = (
            self.kind in ("repair", "create")
            and admission_mod.applies(self.bundle.manifest.get("function") or {})
            and (
                read_header(self._pushed("transcript")).get("admission") == admission_mod.VERSION
                if self.replaying
                else True
            )
        )
        self._admission_warned = False
        self._admission_check: admission_mod.Check | None = None
        # Step 5e (034-B, IC-4): on in every editing session on a barrier head; a replay as its
        # original ran (the header's ``barrier_advice``; absent: off).
        self.barrier_advice = (
            self.can_edit
            and kinds_mod.is_structural(self.bundle.manifest.get("function") or {})
            and (
                read_header(self._pushed("transcript")).get("barrier_advice")
                == BARRIER_ADVICE_VERSION
                if self.replaying
                else True
            )
        )
        # Step 5d (2026-11-28, run wsp_3417a18bc85d): on in every session; a replay as its
        # original ran (the header's ``cut_off_cap``; absent: off).
        self.cut_off_cap = (
            read_header(self._pushed("transcript")).get("cut_off_cap") == CUT_OFF_CAP_VERSION
            if self.replaying
            else True
        )
        # 2026-11-28 (E7 §5.3 gap 2): on in every program session; a replay as its original ran
        # (the header's ``program_errors``; absent: off).
        self.program_errors = self.style == "program" and (
            read_header(self._pushed("transcript")).get("program_errors") == PROGRAM_ERRORS_VERSION
            if self.replaying
            else True
        )
        # Gap 9 (2026-12-18): on wherever the submitted weights are measured; a replay as its
        # original ran (the header's ``measure_reserve``; absent: off).
        self.measure_reserve = submitted_measure.applies(self.request, self.bundle.manifest) and (
            read_header(self._pushed("transcript")).get("measure_reserve")
            == MEASURE_RESERVE_VERSION
            if self.replaying
            else True
        )
        # A2 (D29-D35, 2026-12-13; FR-018.26 to .34): on in every session; a replay as its
        # original ran (the header's ``a2``; absent: off, so every older run replays unchanged).
        # ``a2`` is a test option only (the child entry point passes none): ``False`` runs a
        # session as it ran before A2, for the tests written before it.
        self.a2 = (
            read_header(self._pushed("transcript")).get("a2") == a2_mod.VERSION
            if self.replaying
            else (A2_LIVE if a2 is None else bool(a2))
        )
        self.limits = a2_mod.Limits.of(self.request)
        self.evals = a2_mod.EvalBudget(self.limits.evaluations)
        self.submissions = a2_mod.Submissions()
        #: FR-018.28: the frozen fitting mode (``None`` before A2 or with A2 off: no guard).
        self.fitting = fitting_mod.mode_of(self.request) if self.a2 else None
        #: FR-018.28: every Python cell and program the editor ran, for the post-run scan.
        self._sources: list[tuple[str, str]] = []
        #: FR-018.26: malformed replies in a row.
        self._malformed = 0
        #: Step 5d: the cap a cut-off reply lowered an uncapped session to, or ``None``.
        self.lowered_cap: int | None = None
        #: The figures the accepted ``submit`` stated (FU-2), or ``None``.
        self.claimed: dict[str, Any] | None = None
        self._affine_warned = False
        self._final_turn = False
        observation = observation_tools.build(
            list(self.request.get("observation_tools") or []),
            observation_context(self.bundle, self.store),
        )
        self.programs = (
            ProgramTools(
                self.bundle,
                self.request,
                self.run_id,
                created_by=provider(),
                judging=self.judging,
                on_affine=lambda eq: self._affine_event("submit_program", eq),
                admission=self.admission,
                on_below=lambda below: self._below_event("submit_program", below),
                data_free_errors=self.program_errors,
            )
            if self.style == "program"
            else None
        )
        budgets = self.request["budgets"]
        self.forward = tools_mod.ForwardBudget(int(budgets.get("forward_passes") or 0))
        self.max_steps = int(budgets.get("max_steps") or DEFAULT_MAX_STEPS)
        self.token_budget = int(int(budgets["tokens"]) * BUDGET_SHARE)
        self.time_s = float(budgets["time_s"])
        self.time_budget = self.time_s * BUDGET_SHARE
        # The supervisor's kill (step 4a): the time it had left when it wrote the line, from now.
        left = line.get("time_left_s")
        self.time_left_s = self.time_s if left is None else max(0.0, float(left))
        self._deadline = started + self.time_left_s
        prices = self.editor.get("prices") or {}
        priced = prices.get("input") is not None and prices.get("output") is not None
        self.prices = prices if priced else None
        cap = budgets.get("cost_usd")
        self.cost_budget = None if not priced or cap is None else float(cap) * BUDGET_SHARE
        self.observation = observation
        if self.replaying:
            self.transcript_in = self._pushed("transcript")
            self.protocol = str(read_header(self.transcript_in).get("protocol") or proto.TOOL_CALLS)
        else:
            self.protocol = str(self.editor.get("action_protocol") or proto.TOOL_CALLS)
        # 2026-12-31: on in every structured session; a replay as its original ran (the header's
        # ``every_argument``; absent: off).
        self.every_argument = self.protocol == proto.STRUCTURED and (
            read_header(self._pushed("transcript")).get("every_argument") == EVERY_ARGUMENT_VERSION
            if self.replaying
            else True
        )
        self._client = client
        # FR-018.26: the frozen cell limit (a test may pass a shorter one).
        if kernel_timeout_s is None:
            kernel_timeout_s = self.limits.cell_time_s if self.a2 else EXEC_TIMEOUT_S
        self.kernel_timeout_s = kernel_timeout_s
        self.kernel: Kernel | None = None
        window = context.window_tokens(self.editor)
        # Feature 019 (FR-019.15): the output ceiling the backend resolved at push; the mirrored
        # gateway sizing (``context.gateway_cap``) and the per-turn cap never exceed it.
        self.ceiling = context.editor_ceiling(self.editor)
        if self.replaying:
            # Feature 019 P2 (12.5, operator 2026-11-24): a replay has no endpoint, so it sizes to
            # the window and the ceiling its ORIGINAL recorded (the transcript's window event);
            # 8,192 and 32,000 only for a transcript from before 019 that recorded none.
            recorded = read_window_event(self.transcript_in)
            if recorded is not None:
                window, self.ceiling = recorded["tokens"], recorded["ceiling"]
        self.window = window
        #: What the per-turn cap is sized from: the pushed editor, or a replay's recorded figures.
        self.sizing: Mapping[str, Any] = {
            **self.editor,
            "window_tokens": window,
            "output_ceiling_tokens": self.ceiling,
        }
        # The output cap (2026-11-21): off names none. The guard then reserves the largest output
        # seen so far (at least the gateway's floor) instead of a cap nothing sends.
        self.capped = context.capped(self.request)
        #: Feature 020 (TD-6): thinking fields and the output cap are keyed on kind and locality.
        self.locality = str(self.editor.get("locality", "local"))
        self.hosted_anthropic = (
            str(self.editor.get("kind", "")) == proto.ANTHROPIC and self.locality == "external"
        )
        if not self.capped:
            self.cap = 0
        elif self.hosted_anthropic:
            # Feature 020 (F20-D16): the endpoint's output ceiling, bounded by the window. Adaptive
            # thinking counts toward max_tokens on every current model (FTID §0, L4), so the
            # eighth-of-the-window cap would leave it no room; the gateway's clamp still bounds it.
            self.cap = min(self.ceiling, self.window // 2)
        else:
            self.cap = context.editor_output_cap(self.sizing)
        self._largest_output = 0
        # Thinking (step 7): the frozen value; the allowance is set in ``run`` (it can refuse).
        self.thinking = self.request.get("thinking")
        self.thinking_tokens = self.request.get("thinking_tokens")
        self.allowance = 0
        self.guard = context.Guard(window, self._reserve())
        # Paging and the ledger (step 8): the frozen request's ``paging``, or, in a replay, the
        # configuration the original recorded in its transcript header (none: off, as it ran).
        # Feature 020 (FR-020.6, TD-5): the history mode from ``spec.editor`` (live) or the
        # transcript header (a replay; absent: paging, as it ran).
        if self.replaying:
            header = read_header(self.transcript_in)
            self.paging = paging.Config.from_header(
                header.get("paging"),
                window,
                header.get("paging_off_reason"),
                header.get("history_mode"),
            )
        else:
            self.paging = paging.Config.for_request(
                self.request, window, str(self.editor.get("history_mode") or paging.PAGING_MODE)
            )
        self.append_only = self.paging.history == paging.APPEND_ONLY
        #: The last body sent in this conversation (append-only): the prefix check compares the
        #: next one with it (F20-D15); a handoff starts a new conversation and clears it.
        self._last_wire: dict[str, Any] | None = None
        #: Request starts in this conversation, for the timing events (FR-020.14).
        self._conv_started_prev: float | None = None
        self.ledger = paging.Ledger(self.paging.rows)
        self.pager = paging.Pager(self.paging)
        # Step 8a (2026-12-29, run wsp_22030d9763d7): on in every session that pages out; a
        # replay as its original ran (the header's ``recall_verbatim``; absent: off, so a run
        # recorded before replays with its recalls cut again and logged as it logged them).
        self.recall_verbatim = self.paging.pages_out and (
            read_header(self._pushed("transcript")).get("recall_verbatim")
            == RECALL_VERBATIM_VERSION
            if self.replaying
            else True
        )
        if self.a2:
            # FR-018.26: a recall is one tool answer, its closing line included.
            self.pager.chars = max(self.limits.tool_chars - RECALL_LINE_ROOM, 1)
        #: The first ledger row the transient tail shows: rows before the last handoff ride in its
        #: summary, so they are not sent twice.
        self._ledger_from = 0
        #: The ledger in the history (written at the last page event), and the rows it holds.
        self._ledger_at: paging.Attached | None = None
        self._ledger_written = 0
        self.peak_prompt_tokens = 0
        self.reasoning_turns = 0
        # The repeat guard (step 3b): (tool, arguments, weights) -> the turn that ran it.
        self.repeated_turns = 0
        self._repeats_in_a_row = 0
        self._ran: dict[tuple[str, str, str], int] = {}
        # Step 5c: weights sha256 -> (turn, tool, figures) of the first measurement that ran on
        # them; and -> the turn of the first revert or restore that left them after it.
        self._measured: dict[str, tuple[int, str, str]] = {}
        self._reverted: dict[str, int] = {}
        # Step 3c: lost replies in a row, and in all.
        self._lost_in_a_row = 0
        self.lost_replies = 0
        # Counters and the outcome.
        self.answer: tuple[str, float | None] | None = None
        self.steps = self.handoffs = self.refused_turns = 0
        self.tokens = proto.Usage()
        self.requests = 0
        self.cost_usd = 0.0
        self.stop: str | None = None
        self.failure: dict[str, str] | None = None
        self.replay_divergence: int | None = None
        self._assistant_turns = 0
        # What the turns so far took (step 4a): the longest request, the longest request plus
        # its action, the slowest forward pass, the most tokens one request used.
        self._longest_request = self._longest_turn = 0.0
        self._slowest_forward: float | None = None
        # Gap 9: seconds in editor requests and in measurements (forward-pass tools; a
        # ``test_program``'s measuring part only), and the slowest measurement.
        self._editor_s = self._measure_s = 0.0
        self._slowest_measure: float | None = None
        self._largest_turn_tokens = 0
        self._noticed: set[str] = set()
        activations = self.bundle.practice.activations
        self._forward_prior_s = float(activations.nbytes) / FORWARD_BYTES_PER_S
        self._t0 = time.monotonic()
        self.toolbox = tools_mod.Toolbox(
            self._specs(),
            self.forward,
            limit=self.limits.tool_chars if self.a2 else tools_mod.MAX_TOOL_CHARS,
        )
        self.writer: TranscriptWriter | None = None
        #: The tensors as the patch carries them, for ``submitted_measure`` (program style: the
        #: stored program's).
        self._submitted: dict[str, Any] = {}

    # ----------------------------------------------------------------------------- setup

    def _pushed(self, role: str) -> Path:
        entry = next((f for f in self.line["files"] if f["role"] == role), None)
        if entry is None:
            raise bundle_mod.BundleError(f"the push carries no {role}", "worker_spec_invalid")
        return self.work / str(entry["name"])

    def _specs(self) -> list[tools_mod.ToolSpec]:
        specs = tools_mod.read_specs(self._read_tensor, self._describe_tensor, self._list_tensors)
        if self.python_on:
            specs.append(tools_mod.python_spec(self._python, can_edit=self.can_edit))
        if self.can_edit:
            specs += tools_mod.edit_specs(
                self._write_tensor, self.store.diff, self._checkpoint, self._restore, self._revert
            )
        if self.paging.pages_out:
            specs.append(tools_mod.recall_spec(self.pager.recall, verbatim=self.recall_verbatim))
        elif self.append_only:
            # Feature 020 (FR-020.8, TD-4): the same name, read from an offset.
            specs.append(tools_mod.recall_from_spec(self.pager.recall_from))
        specs.append(
            tools_mod.submit_spec(
                self._submit, figures=self.figures, final=self.a2 and self.programs is None
            )
        )
        if self.a2:
            # FR-018.30 (WR-54): free, unlimited, synthetic inputs only.
            specs.append(tools_mod.check_spec(self._check))
            if self.can_edit:
                # FR-018.32 (WR-56): restore an earlier candidate.
                specs.append(tools_mod.checkout_spec(self._checkout))
        for s in self.observation:
            evaluation = self.a2 and s.name in a2_mod.EVALUATION_TOOLS
            fn = self._aggregated(s.fn) if evaluation else s.fn
            specs.append(
                tools_mod.forward_spec(
                    s.name, s.description, s.parameters, s.cost, fn, evaluation=evaluation
                )
            )
        if self.programs is not None:
            cost = ProgramTools.COST
            specs.append(
                tools_mod.ToolSpec(
                    "test_program",
                    f"[forward pass, costs {cost}] {program_tools_text()[0]}",
                    (
                        tools_mod.with_rationale(tools_mod.closed(program_tools_text()[2]))
                        if self.a2
                        else tools_mod.closed(program_tools_text()[2])
                    ),
                    self.programs.test_program,
                    cost,
                    evaluation=self.a2,
                )
            )
            specs.append(
                tools_mod.ToolSpec(
                    "submit_program",
                    program_tools_text()[1],
                    tools_mod.closed(program_tools_text()[2]),
                    self.programs.submit_program,
                )
            )
        return specs

    def client(self) -> ModelClient:
        if self._client is None:
            if self.replaying:
                self._client = read_script(self.transcript_in)
            else:
                gateway = self.line.get("gateway")
                if not isinstance(gateway, Mapping):
                    raise bundle_mod.BundleError(
                        "a session needs its gateway", "worker_spec_invalid"
                    )
                kind = str(self.editor["kind"])
                self._client = GatewayClient(
                    kind,
                    str(self.editor.get("model", "")),
                    gateway,
                    # Feature 020 (FR-020.12, TD-6): cache markers on kind and history mode.
                    cache=kind == proto.ANTHROPIC and self.append_only,
                )
        return self._client

    def _isolate_and_spawn(self) -> None:
        """FR-018.14, in this order: undumpable, practice files gone, THEN the grandchild."""
        set_undumpable()
        unlink_practice(self.work, self.bundle.manifest)
        if self.python_on:
            self.kernel = Kernel(
                # On disk, not in the memory-backed /tmp (256 MiB): a restore rewrites every tensor
                # while the kernel still maps the old files, so this holds twice the head (run
                # wsp_b0fe3413c1ba, 2026-12-31: a 178 MB barrier filled /tmp and nothing worked).
                self.work / KERNEL_DIR,
                lambda: self.store.values,
                edit=self.can_edit,
                timeout_s=self.kernel_timeout_s,
                rebind=self.reserved_names,
                fitting=self.fitting,
            )
            self.kernel.start()

    # ----------------------------------------------------------------------------- tools

    def _list_tensors(self, pattern: str | None = None) -> str:
        values = self.store.values
        return tools_mod.list_tensors(
            list(values), {n: v.shape for n, v in values.items()}, self.store.dtypes, pattern
        )

    def _describe_tensor(self, name: str) -> str:
        return tools_mod.describe(name, self.store.values[name], self.store.dtypes[name])

    def _read_tensor(
        self, name: str, index: str | None = None, precision: int = tools_mod.DISPLAY_PRECISION
    ) -> str:
        arr = np.asarray(self.store.values[name][tools_mod.parse_index(index)])
        if arr.size > tools_mod.READ_LIMIT:
            return (
                f"slice has {arr.size:,} values (shape {arr.shape}); limit is "
                f"{tools_mod.READ_LIMIT}. Read a smaller slice."
            )
        text = f"{name}[{index or ':'}] shape={arr.shape}\n{tools_mod.fmt_array(arr, precision)}"
        if not self.feedback:
            return text  # cut by the toolbox, as it was before 2026-11-22
        return tensor_read.fit(name, index, arr, text, self.toolbox.limit, precision)

    def _sync(self, names: list[str]) -> None:
        if self.kernel is not None:
            self.kernel.sync(names)

    def _python(self, code: str) -> str:
        assert self.kernel is not None
        if self.a2:
            self._sources.append((f"cell {self.steps}", code))
        result = self.kernel.exec(code)
        if self.a2 and result.restarted:
            result.output = prompts.CELL_TIMED_OUT.format(seconds=self.kernel.timeout_s)
        if not result.deltas:
            return result.output
        updates = {}
        for name, (idx, vals) in result.deltas.items():
            new = self.store.values[name].copy()
            flat = new.reshape(-1)
            flat[idx] = vals.astype(new.dtype)
            updates[name] = new
        before = {name: self.store.values[name].copy() for name in updates}
        applied = self.store.try_apply(updates)
        # Accepted: the files take the new values; refused: the same files are re-mapped, so W
        # reverts to the last accepted weights. Either way R and W agree again.
        self._sync(sorted(updates))
        if isinstance(applied, Refused):
            return f"{result.output}\n{applied.text} W was reset to the last accepted weights."
        noise = self._write_noise("python", before)
        return result.output + noise + self._barrier_advice("python", sorted(updates))

    def _write_tensor(self, name: str, values: Any, index: str | None = None) -> str:
        before = self.store.snapshot()
        was = {name: self.store.values[name].copy()} if name in self.store.values else {}
        applied = self.store.write(name, values, tools_mod.parse_index(index))
        if isinstance(applied, Refused):
            return applied.text
        self._sync([name])
        report = self._edit_report(f"wrote {name}[{index or ':'}]", before)
        noise = self._write_noise("write_tensor", was)
        return report + noise + self._barrier_advice("write_tensor", [name])

    def _barrier_advice(self, tool: str, written: list[str]) -> str:
        """Step 5e (034-B, FR-034.25, FTID IC-4): when an accepted write leaves a sub-barrier of a
        barrier head disabled (a layer or LayerNorm weight it wrote is all zeros), the answer ends
        with ``prompts.BARRIER_DISABLED`` and the transcript gets ``{event: barrier_disabled,
        turn, tool, barriers}``. ADVICE only: the write is kept, nothing is refused here; the
        backend refuses such a candidate (``wsp_barrier_disabled``) at intake and before scoring.
        ``""`` when nothing is disabled, or when the session (or the run a replay follows) has it
        off."""
        if not self.barrier_advice:
            return ""
        function = self.bundle.manifest.get("function") or {}
        disabled = barrier_mod.disabled_barriers(
            function, {n: self.store.values[n] for n in written if n in self.store.values}
        )
        if not disabled:
            return ""
        if self.writer is not None:
            self.writer.write(
                {
                    "event": "barrier_disabled",
                    "turn": self.steps,
                    "tool": tool,
                    "barriers": disabled,
                }
            )
        return "\n" + prompts.BARRIER_DISABLED.format(barriers=", ".join(map(str, disabled)))

    def _write_noise(self, tool: str, before: Mapping[str, np.ndarray]) -> str:
        """Step 5b: the note a write's answer ends with when entries it changed moved by no more
        than a reading at :data:`tools_mod.DISPLAY_PRECISION` digits rounds away
        (``store.below_display``), and the transcript's ``{event: write_noise}``; ``""`` when
        none did, or when the session (or the run a replay follows) has it off. Never refuses and
        never changes a weight."""
        if not self.write_noise or not before:
            return ""
        precision = tools_mod.DISPLAY_PRECISION
        changed, noise = self.store.below_display(before, precision)
        if not noise:
            return ""
        k = sum(int(idx.size) for idx in noise.values())
        if self.writer is not None:
            self.writer.write(
                {
                    "event": "write_noise",
                    "turn": self.steps,
                    "tool": tool,
                    "precision": precision,
                    "changed": changed,
                    "noise": k,
                    "tensors": [
                        {
                            "name": name,
                            "entries": int(idx.size),
                            "indices": idx[:NOISE_EVENT_INDICES].tolist(),
                        }
                        for name, idx in noise.items()
                    ],
                }
            )
        where = "; ".join(
            _noise_where(name, self.store.values[name].shape, idx) for name, idx in noise.items()
        )
        return "\n" + prompts.WRITE_NOISE.format(k=k, n=changed, precision=precision, where=where)

    def _checkpoint(self, label: str) -> str:
        self.store.checkpoint(label)
        if self.a2 and not self.store.violations():
            # FR-018.27: a labelled checkpoint is a candidate too.
            order = self._keep("checkpoint", label=label)
            if order is not None:
                return f"saved checkpoint {label!r}" + prompts.CANDIDATE_LINE.format(order=order)
        return f"saved checkpoint {label!r}"

    def _restore(self, label: str) -> str:
        before = self.store.snapshot()
        applied = self.store.restore(label)
        if isinstance(applied, Refused):
            return applied.text
        self._sync(self.store.names())
        return self._edit_report(f"restored {label!r}", before)

    def _revert(self, name: str | None = None) -> str:
        before = self.store.snapshot()
        applied = self.store.revert(name)
        if isinstance(applied, Refused):
            return applied.text
        self._sync(self.store.names())
        return self._edit_report(f"reverted {name or 'all tensors'}", before)

    def _edit_report(self, head: str, before: Mapping[str, Any]) -> str:
        """What an edit answers: what it changed, and where that leaves the weights."""
        if not self.feedback:
            return f"{head}\n{self.store.diff()}"
        return prompts.ACTION_CHANGED.format(
            head=head,
            n=self.store.changed_since(before),
            total=sum(v.size for v in self.store.values.values()),
            diff=self.store.diff(),
        )

    def _repeated(self, first: int) -> str:
        """The repeat guard's answer, with the page that holds the first result if there is one."""
        text = prompts.REPEATED.format(turn=first)
        page = paging.page_id(first)
        if self.feedback and page in self.pager.pages:
            text += prompts.REPEATED_PAGE.format(page=page)
        return text

    def _edit_repeated(self, tool: str, before: str, output: str, measured: bool) -> str:
        """Step 5c, after an action RAN on the weights whose sha256 is ``before``: a measurement
        is recorded against them, a revert or restore that left measured weights is recorded, and
        an edit that CHANGED the weights to ones measured and then reverted answers the note
        (``"\\n"`` + :data:`prompts.EDIT_REPEATED`), counts in ``repeated_turns`` and writes the
        transcript's ``{event: edit_repeated}``. ``""`` for everything else; never refuses and
        never changes a weight."""
        if measured:
            figures = " ".join(f"{k}={v}" for k, v in paging.numbers_of(output)) or "no figures"
            self._measured.setdefault(before, (self.steps, tool, figures))
            return ""
        after = self.store.sha256()
        if after == before:
            return ""  # nothing changed: a read, a refused write, a revert with nothing to undo
        if tool in REVERT_TOOLS:
            if before in self._measured:
                self._reverted.setdefault(before, self.steps)
            return ""
        if tool not in EDIT_TOOLS or after not in self._reverted:
            return ""
        turn, measured_with, figures = self._measured[after]
        reverted = self._reverted[after]
        self.repeated_turns += 1
        if self.writer is not None:
            self.writer.write(
                {
                    "event": "edit_repeated",
                    "turn": self.steps,
                    "tool": tool,
                    "weights": paging.short(after),
                    "measured_turn": turn,
                    "reverted_turn": reverted,
                    "n": self.repeated_turns,
                }
            )
        return "\n" + prompts.EDIT_REPEATED.format(
            weights=paging.short(after),
            turn=turn,
            tool=measured_with,
            figures=figures,
            reverted=reverted,
        )

    def _lower_ceiling(self) -> str:
        """Step 5d, after a reply cut off in the turn loop: in a session with the output cap off,
        the first one lowers the session's output ceiling to :data:`CUT_OFF_CAP_TOKENS` (bounded
        as the per-turn cap is, and by the pushed ceiling), writes ``{event: ceiling_lowered}``
        and answers :data:`prompts.CUT_OFF_CAPPED`; ``""`` in a capped session, or once lowered."""
        if self.capped or self.lowered_cap is not None:
            return ""
        cap = min(context.output_cap(self.window, CUT_OFF_CAP_TOKENS), self.ceiling)
        self.lowered_cap = cap
        self.guard.cap = self._reserve()
        if self.writer is not None:
            self.writer.write(
                {
                    "event": "ceiling_lowered",
                    "turn": self.steps,
                    "from": self.ceiling,
                    "to": cap,
                    "why": "cut_off",
                }
            )
        return prompts.CUT_OFF_CAPPED.format(cap=cap)

    def _repeats_out(self) -> bool:
        count = self._repeats_in_a_row if self.feedback else self.repeated_turns
        return count >= MAX_REPEATS

    def _affine_event(self, tool: str, eq: equivalence.Equivalence) -> None:
        if self.writer is not None:
            self.writer.write(
                {
                    "event": "affine_equivalent_submit",
                    "turn": self.steps,
                    "tool": tool,
                    "equivalence": eq.kind,
                    "scale": eq.scale,
                }
            )

    def _below_event(self, tool: str, below: admission_mod.Below) -> None:
        if self.writer is not None:
            self.writer.write(
                {
                    "event": admission_mod.EVENT,
                    "turn": self.steps,
                    "tool": tool,
                    "auroc": below.auroc,
                    "parent_auroc": below.parent_auroc,
                }
            )

    def _below_parent(self) -> admission_mod.Below | None:
        """Step 5f: the intake's comparison on the weights a submit would carry (the store cast
        to each tensor's dtype, as the patch carries them), against the intake's parent."""
        check = self._admission_check
        if check is None:
            arrays = self.bundle.practice.arrays
            editable = frozenset(n for n in self.bundle.tensors if self.bundle.editable(n))
            check = admission_mod.Check(
                Scorer(
                    self.bundle.manifest["function"],
                    self.bundle.practice.activations,
                    arrays["practice_offsets"],
                ),
                np.asarray(arrays["practice_labels"]),
                np.asarray(arrays["practice_validation_mask"], dtype=bool),
                admission_mod.parent_of(self._parent_values(), editable, self.request),
            )
            self._admission_check = check
        edited = {n: t.values().astype(np.float64) for n, t in self.store.edited().items()}
        return check.below({**self._parent_values(), **edited})

    def _parent_values(self) -> dict[str, np.ndarray]:
        """The bundle's head as float64, less the read-only unembedding (2026-12-22)."""
        return bundle_mod.widened(self.bundle)

    def _current(self) -> dict[str, np.ndarray]:
        fixed = bundle_mod.widened(self.bundle)
        return {**fixed, **{n: np.asarray(v, np.float64) for n, v in self.store.values.items()}}

    # ----------------------------------------------------------------------------- A2

    def _patch_for(self, edited: Mapping[str, Any]) -> tuple[dict[str, Any], bytes] | None:
        parent = self.request.get("parent") or {}
        bundle_sha = self.bundle.manifest["bundle_sha256"]
        return patch_writer.build_patch(
            self.bundle.tensors,
            dict(edited),
            bundle_base_sha256=bundle_sha,
            parent={"kind": "bundle", "ref": parent.get("ref", bundle_sha), "patch_sha256": None},
            parent_patch_sha256=None,
            created_by={**provider(), "run_id": self.run_id},
            created_at=now(),
        )

    def _keep(
        self,
        kind: str,
        *,
        label: str | None = None,
        answer: str | None = None,
        confidence: float | None = None,
        claimed: Mapping[str, Any] | None = None,
        final: bool = False,
    ) -> int | None:
        """FR-018.27: keep the current weights as the next candidate, written at once to
        ``out/submissions/<order>/patch`` (none when they change nothing); its order, or ``None``
        past :data:`a2_mod.MAX_CANDIDATES` or in program style (which keeps its stored program)."""
        items = self.submissions.items
        if self.programs is not None or len(items) >= a2_mod.MAX_CANDIDATES:
            return None
        order = len(items) + 1
        parent = self._parent_values()
        delta = [
            np.asarray(v, np.float64) - parent[n]
            for n, v in self.store.values.items()
            if n in parent
        ]
        built = self._patch_for(self.store.edited())
        candidate = a2_mod.Candidate(
            order=order,
            kind=kind,
            label=label,
            turn=self.steps,
            weights_sha256=self.store.sha256(),
            changed_entries=int(sum(self.store.changes().values())),
            update_norm=float(np.sqrt(sum(float(np.sum(d * d)) for d in delta))),
            answer=answer,
            confidence=confidence,
            claimed=None if claimed is None else dict(claimed),
            patch_sha256=None if built is None else str(built[0].get("content_sha256")),
            final=final,
        )
        # FR-018.32: the candidate's weights, for ``checkout`` (the store's own checkpoint path).
        self.store.checkpoint(f"\x00candidate:{order}")
        if built is not None:
            dest = self.out / a2_mod.SUBMISSIONS_DIR / str(order)
            dest.mkdir(parents=True, exist_ok=True)
            patch_writer.write_patch(dest / "patch", built[0], built[1])
        items.append(candidate)
        if self.writer is not None:
            self.writer.write(
                {
                    "event": "candidate",
                    "order": order,
                    "kind": kind,
                    "label": label,
                    "turn": self.steps,
                    "weights_sha256": candidate.weights_sha256,
                    "patch_sha256": candidate.patch_sha256,
                }
            )
        return order

    def _checkout(self, order: int) -> str:
        """FR-018.32 (WR-56): restore candidate ``order``'s weights exactly."""
        known = [c.order for c in self.submissions.items]
        if order not in known:
            return prompts.CHECKOUT_UNKNOWN.format(order=order, orders=known or "none")
        before = self.store.snapshot()
        applied = self.store.restore(f"\x00candidate:{order}")
        if isinstance(applied, Refused):
            return applied.text
        self._sync(self.store.names())
        return self._edit_report(f"checked out candidate {order}", before)

    def _check(self) -> dict[str, Any]:
        """FR-018.30 (WR-54): shapes, finiteness and outputs on synthetic inputs only."""
        return a2_mod.synthetic_check(self.bundle.manifest, self._current())

    def _aggregated(self, fn: Any) -> Any:
        """FR-018.26: an evaluation tool's answer, aggregates only."""

        def answer(**kw: Any) -> Any:
            return a2_mod.aggregates_only(fn(**kw))

        return answer

    def _gate(self, name: str, args: Mapping[str, Any]) -> tuple[str | None, dict[str, Any]]:
        """FR-018.26 and FR-018.30, before a scored evaluation runs: its rationale (four fields)
        and N_eval. ``(refusal, arguments without the rationale)``."""
        spec = self.toolbox.specs.get(name)
        if spec is None or not spec.evaluation:
            return None, dict(args)
        rest = {k: v for k, v in args.items() if k != "rationale"}
        rationale = args.get("rationale")
        if a2_mod.rationale_errors(rationale):
            return prompts.RATIONALE_REQUIRED, rest
        if self.evals.exhausted():
            return (
                prompts.EVAL_EXHAUSTED.format(used=self.evals.used, budget=self.evals.budget),
                rest,
            )
        if self.writer is not None:
            self.writer.write(
                {"event": "rationale", "turn": self.steps, "tool": name, "rationale": rationale}
            )
        return None, rest

    def _call(self, name: str, args: Mapping[str, Any]) -> str:
        """One tool call. With A2 a scored evaluation is gated (:meth:`_gate`), charged to N_eval
        when it ran (its forward pass was charged), and keyed to the weights it ran on."""
        if not self.a2:
            return self.toolbox.call(name, args)
        refused, rest = self._gate(name, args)
        if refused is not None:
            self.toolbox.last_full = refused
            return refused
        spec = self.toolbox.specs.get(name)
        charged = self.forward.used
        weights = self.store.sha256()
        output = self.toolbox.call(name, rest)
        if spec is not None and spec.evaluation and self.forward.used > charged:
            output += self.evals.charge()
            entry = {"turn": self.steps, "tool": name, "arguments": rest}
            self.submissions.record_evaluation(weights, entry)
            if self.writer is not None:
                self.writer.write({"event": "evaluation", "weights_sha256": weights, **entry})
        if name in ("test_program", "submit_program") and isinstance(args.get("code"), str):
            self._sources.append((f"program {self.steps}", str(args["code"])))
        return output

    def _submit(
        self,
        answer: str,
        confidence: float | None = None,
        figures: Mapping[str, Any] | None = None,
        final: bool = True,
    ) -> str:
        broken = self.store.violations()
        if broken:
            return prompts.SUBMIT_REFUSED.format(details="; ".join(broken))
        if self.judging and not self._affine_warned and not self._final_turn:
            # Step 5a. The parent is the bundle's head, whatever the store started from.
            parent = self._parent_values()
            same = equivalence.for_bundle(self.bundle.manifest, parent, self._current())
            if same is not None:
                self._affine_warned = True
                self._affine_event("submit", same)
                return judging.affine_submit(same.family, equivalence.describe(same), "submit")
        if self.admission and not self._admission_warned and not self._final_turn:
            # Step 5f: the intake refuses weights below the parent's practice-validation AUROC.
            below = self._below_parent()
            if below is not None:
                self._admission_warned = True
                self._below_event("submit", below)
                return judging.admission_submit(below.auroc, below.parent_auroc, "submit")
        conf = None if confidence is None else float(confidence)
        order = (
            self._keep(
                "submit",
                answer=str(answer),
                confidence=conf,
                claimed=figures,
                final=final or self._final_turn,
            )
            if self.a2
            else None
        )
        if self.a2 and not final and not self._final_turn:
            # FR-018.27: kept as a candidate; the session goes on.
            return prompts.SUBMITTED_KEPT.format(order=order)
        self.answer = (str(answer), conf)
        self.claimed = None if figures is None else dict(figures)
        if self.submit_changes:
            # 2026-11-27 (run wsp_ba149c57f611 answered "No edits applied" over 10 changed
            # entries): the answer states the delta the patch will carry, against the bundle.
            changed = sum(self.store.changes().values())
            return prompts.SUBMITTED_CHANGES.format(
                n=changed, total=sum(int(v.size) for v in self.store.values.values())
            )
        return "submitted"

    def _max_tokens(self, think: bool = True) -> int | None:
        """The request's cap: the action's cap plus the reasoning allowance (none for a turn sent
        with thinking off); ``None`` when the output cap is off (the gateway's window-aware
        default applies)."""
        if not self.capped:
            if self.lowered_cap is not None:  # step 5d: a cut-off reply lowered the ceiling
                return self.lowered_cap + (self.allowance if think else 0)
            return None
        return self.cap + (self.allowance if think else 0)

    def _turn_thinking(
        self, messages: list[dict[str, Any]], extra: int
    ) -> tuple[Any, int, dict[str, Any] | None]:
        """``(thinking, allowance, skipped)`` for an uncapped thinking turn (fix 2026-11-21, run
        ``wsp_855a74f820ff``: a 256-token cap left an allowance of 1 and every action was cut
        mid-JSON). The engine sizes the cap the gateway will (``context.gateway_cap`` from the
        gateway's own prompt estimate) and sends the reasoning share the gateway would leave;
        when that share is under :data:`context.MIN_REASONING_TOKENS`, the turn is sent with
        thinking off and ``skipped`` says why, for the transcript."""
        if self.thinking != proto.THINKING_ON or self.capped or self.lowered_cap is not None:
            return self.thinking, self.allowance, None
        prompt = self.guard.gateway_prompt(messages, tools_bytes=extra)
        cap = context.gateway_cap(self.window, prompt, self.ceiling)
        share = context.reasoning_share(self.allowance, cap)
        if share < context.MIN_REASONING_TOKENS:
            return proto.THINKING_OFF, 0, {"why": "room", "cap": cap, "share": share}
        return self.thinking, share, None

    def _room(self, messages: list[dict[str, Any]], extra: int) -> int:
        """What the window leaves an uncapped answer, by the gateway's own prompt estimate."""
        return self.window - self.guard.gateway_prompt(messages, tools_bytes=extra)

    def _reserve(self) -> int:
        """The answer the context guard keeps room for: the cap sent, or, with the cap off, the
        largest output observed so far (at least the gateway's floor) plus the allowance."""
        if self.capped:
            return self.cap + self.allowance
        if self.lowered_cap is not None:
            return self.lowered_cap + self.allowance
        observed = max(self._largest_output, context.MIN_OUTPUT_TOKENS)
        return observed + self.allowance

    def _set_thinking(self) -> None:
        """Step 7: refuse ``on`` for an endpoint that cannot carry it, bound the allowance by the
        window, and size the guard for the whole answer (reasoning plus action)."""
        kind, serving = str(self.editor.get("kind", "")), str(self.editor.get("serving", ""))
        proto.check_thinking_supported(self.thinking, kind, serving, self.locality)
        if self.thinking == proto.THINKING_ON:
            self.allowance = context.thinking_allowance(self.window, self.cap, self.thinking_tokens)
            self.guard = context.Guard(self.window, self._reserve())
        if self.writer is not None:
            self.writer.write(
                {
                    "event": "thinking",
                    "thinking": self.thinking,
                    "sent": proto.thinking_fields(
                        self.thinking, kind, serving, self.allowance, self.protocol, self.locality
                    ),
                    "reasoning_allowance": self.allowance,
                    "output_cap": self._max_tokens(),
                }
            )

    # ----------------------------------------------------------------------------- the loop

    def _append(self, messages: list[dict[str, Any]], message: Mapping[str, Any]) -> None:
        messages.append(dict(message))
        if self.writer is not None:
            self.writer.write(message)

    def _time_left(self) -> float:
        return self._deadline - time.monotonic()

    def _final_reserve_s(self) -> float:
        """What the final submit-only turn needs: its request, then the outputs (the margin is
        never more than the 10% share, so a tiny budget still gets its turns)."""
        return (
            self._longest_request
            + min(FINAL_MARGIN_S, (1 - BUDGET_SHARE) * self.time_s)
            + self._end_reserve_s()
        )

    def _measure_estimate_s(self) -> float:
        """Gap 9: what measuring the submitted weights should take, from this run's timings."""
        if self._slowest_measure is None:
            return self._forward_prior_s
        return MEASURE_SAFETY * self._slowest_measure

    def _end_reserve_s(self) -> float:
        """Gap 9: the time the end needs after the last turn, kept back when ``measure_reserve``
        is on: the stored program's rerun (its slowest run so far), then the measurement and its
        margin. ``0`` when off, so a session recorded before gap 9 stops where it stopped."""
        if not self.measure_reserve:
            return 0.0
        rerun = 0.0
        if self.programs is not None:
            rerun = self.programs.slowest_program_s or 0.0
        return rerun + self._measure_estimate_s() + submitted_measure.MARGIN_S

    def _time_stop_s(self) -> float:
        """Stop when this little time is left: the 10% share, or one more turn and the final."""
        return max((1 - BUDGET_SHARE) * self.time_s, self._longest_turn + self._final_reserve_s())

    def _over_budget(self) -> str | None:
        if self.tokens.total >= self.token_budget:
            return "token_budget"
        if self.cost_budget is not None and self.cost_usd >= self.cost_budget:
            return "cost_budget"
        if self._time_left() <= self._time_stop_s():
            return "time_budget"
        return None

    def _nearly_up(self) -> str | None:
        """The "nearly up" notice (step 4a), each budget at most once, or ``None``."""
        reasons: list[str] = []
        left = self._time_left()
        stop = self._time_stop_s()
        share_left = self.time_left_s - NOTICE_SHARE * self.time_budget
        if "time" not in self._noticed and (
            left <= share_left or left <= stop + 2 * self._longest_turn
        ):
            reasons.append(f"time: about {max(0, int(left))} s of {int(self.time_s)} s left")
            self._noticed.add("time")
        next_two = 2 * self._largest_turn_tokens
        used = self.tokens.total
        if "tokens" not in self._noticed and (
            used >= NOTICE_SHARE * self.token_budget or used + next_two >= self.token_budget
        ):
            reasons.append(f"tokens: {used:,} of {self.token_budget:,} used")
            self._noticed.add("tokens")
        if (
            "cost" not in self._noticed
            and self.cost_budget is not None
            and self.cost_usd >= NOTICE_SHARE * self.cost_budget
        ):
            reasons.append(f"cost: ${self.cost_usd:.2f} of ${self.cost_budget:.2f}")
            self._noticed.add("cost")
        dearest = max((s.cost for s in self.observation), default=0)
        forward_left = self.forward.budget - self.forward.used
        if (
            "forward" not in self._noticed
            and self.forward.used > 0
            and forward_left < 2 * max(dearest, 1)
        ):
            reasons.append(f"forward passes: {forward_left} of {self.forward.budget} left")
            self._noticed.add("forward")
        if not reasons:
            return None
        text = prompts.NEARLY_UP_EDIT if self.can_edit else prompts.NEARLY_UP_READ
        return text.format(details="; ".join(reasons))

    def _forward_fits(self, name: str, specs: Mapping[str, tools_mod.ToolSpec]) -> str | None:
        """``None`` when the action may run; the refusal text for a forward pass that would not
        finish before the final turn's reserve (it is not run and not charged)."""
        spec = specs.get(name)
        if spec is None or spec.cost is None:
            return None
        estimate = self._forward_prior_s if self._slowest_forward is None else self._slowest_forward
        left = self._time_left()
        if left - estimate >= self._final_reserve_s():
            return None
        return prompts.NO_TIME_FOR_FORWARD.format(left=max(0, int(left)), took=round(estimate))

    def _charge(self, usage: proto.Usage | None) -> None:
        self.requests += 1
        if usage is None:
            return
        self.tokens = proto.Usage(
            self.tokens.input_tokens + usage.input_tokens,
            self.tokens.output_tokens + usage.output_tokens,
            self.tokens.cache_read + usage.cache_read,
            self.tokens.cache_write + usage.cache_write,
            self.tokens.reasoning_tokens + usage.reasoning_tokens,
        )
        if self.prices is not None:
            self.cost_usd += cost_of(usage, self.prices)

    def _budget_text(self) -> str:
        text = (
            f"steps used {self.steps} of {self.max_steps}; tokens used {self.tokens.total:,} of "
            f"{self.token_budget:,}; forward passes used {self.forward.used} of "
            f"{self.forward.budget}"
        )
        if self.a2:
            text += prompts.A2_BUDGET_LINE.format(
                eval_used=self.evals.used,
                evaluations=self.evals.budget,
                cell_time_s=self.limits.cell_time_s,
                tool_chars=self.limits.tool_chars,
                retries=self.limits.malformed_retries,
            )
        return text

    def _a2_budgets(self) -> str:
        """FR-018.26: the opening prompt's budgets, every one enforced."""
        return prompts.A2_BUDGETS.format(
            steps=self.max_steps,
            tokens=self.token_budget,
            forward=self.forward.budget,
            evaluations=self.evals.budget,
            cell_time_s=self.limits.cell_time_s,
            tool_chars=self.limits.tool_chars,
            retries=self.limits.malformed_retries,
        )

    def _notes_text(self) -> str:
        notes = "\n".join(self.kernel.notes) if self.kernel is not None else ""
        if self.a2:
            return a2_mod.quoted("notes", notes)  # FR-018.34
        return notes or "(none)"

    def _handoff(self, messages: list[dict[str, Any]], intro: str, tools_bytes: int = 0) -> None:
        parts = {
            "notes": self._notes_text(),
            "diff": self.store.diff() if self.can_edit else "(this session reads only)",
            "budget": self._budget_text(),
        }
        if self.paging.keeps_pages:
            # Step 8: the handoff is the last resort, and it keeps the ledger and the pages. A
            # summary that would not fit the window keeps less, in this order: the newest rows
            # and pages (compact), then the page ids alone (minimal).
            def paged(level: str) -> str:
                if level == "minimal":
                    ledger = "Ledger: (left out to fit the context window)"
                else:
                    ledger = self.ledger.render(compact=level == "compact")
                    if self.a2 and ledger:
                        ledger = a2_mod.quoted("ledger", ledger)  # FR-018.34
                template = prompts.HANDOFF_PAGED_QUOTED if self.a2 else prompts.HANDOFF_PAGED
                return template.format(
                    **parts,
                    ledger=ledger or "Ledger: (no rows yet)",
                    pages=self.pager.listing(level) if self.pager.pages else "(none)",
                )

            fresh = context.Guard(self.guard.window, self.guard.cap)
            fresh.ratios = list(self.guard.ratios)

            # The richest summary whose ledger takes at most HANDOFF_LEDGER_SHARE of the room the
            # bare restart (the minimal summary) leaves before the next handoff; else minimal.
            def used(text: str) -> int:
                trial = [messages[0], {"role": "user", "content": f"{intro}\n\n{text}"}]
                return fresh.estimate(trial, tools_bytes=tools_bytes)

            bare = paged("minimal")
            room = context.HANDOFF_SHARE * self.guard.window - used(bare)
            summary = bare
            for level in ("full", "compact"):
                text = paged(level)
                if used(text) - used(bare) <= HANDOFF_LEDGER_SHARE * room:
                    summary = text
                    break
            self._ledger_from = self._ledger_written = len(self.ledger.rows)
            self._ledger_at = None
        else:
            summary = (prompts.HANDOFF_QUOTED if self.a2 else prompts.HANDOFF).format(**parts)
        restarted = [messages[0], {"role": "user", "content": f"{intro}\n\n{summary}"}]
        messages[:] = restarted
        self.handoffs += 1
        self.guard.reset()
        # Feature 020 (FR-020.10): a new conversation, the one boundary the prefix rule has.
        self._last_wire = None
        self._conv_started_prev = None
        if self.writer is not None:
            event: dict[str, Any] = {"event": "handoff", "n": self.handoffs, "messages": restarted}
            if self.append_only:
                event["conversation"] = self.handoffs + 1
            self.writer.write(event)

    def _complete(
        self,
        messages: list[dict[str, Any]],
        specs: Mapping[str, tools_mod.ToolSpec],
        intro: str,
        *,
        think: bool = True,
    ) -> proto.Reply:
        """One request. ``think=False`` sends this turn with thinking off (the submit retry)."""
        kind, serving = str(self.editor.get("kind", "")), str(self.editor.get("serving", ""))
        thinking, allowance = self.thinking, self.allowance
        skipped: dict[str, Any] | None = None
        if not think and thinking == proto.THINKING_ON:
            thinking, allowance, skipped = proto.THINKING_OFF, 0, {"why": "submit_retry"}

        def fields_for(thinking: Any, allowance: int) -> dict[str, Any]:
            return proto.request_fields(
                self.protocol,
                kind,
                serving,
                specs,
                thinking=thinking,
                allowance=allowance,
                locality=self.locality,
            )

        fields = fields_for(thinking, allowance)
        extra = len(json.dumps(fields))
        # Step 8: the batched page event, then the history with the ledger as its tail; every
        # estimate below is of what is SENT.
        self._page_if_due(messages)
        outgoing = messages
        if not self.replaying:
            if self.guard.must_hand_off(outgoing, tools_bytes=extra):
                self._handoff(messages, intro, extra)
                if self.guard.must_hand_off(outgoing, tools_bytes=extra):
                    raise ClientError(
                        0,
                        "editor_context_window_too_small",
                        f"the task does not fit {self.guard.window} tokens with a "
                        f"{self.guard.cap}-token answer",
                    )
            if not self.capped:
                # Fix 2026-11-21: an uncapped turn whose room cannot hold one action is not sent
                # (it could only be cut off): the conversation is handed off first, and a task
                # that still leaves no room ends the session by name.
                if self._room(outgoing, extra) < context.MIN_ACTION_TOKENS:
                    self._handoff(messages, intro, extra)
                    if self._room(outgoing, extra) < context.MIN_ACTION_TOKENS:
                        raise ClientError(
                            0,
                            "editor_context_window_too_small",
                            f"the conversation leaves under {context.MIN_ACTION_TOKENS} of "
                            f"{self.window} tokens for an answer",
                        )
                if skipped is None:
                    thinking, allowance, skipped = self._turn_thinking(outgoing, extra)
                    fields = fields_for(thinking, allowance)
        if skipped is not None and self.writer is not None:
            self.writer.write({"event": "thinking_skipped", "turn": self.steps, **skipped})
        self.peak_prompt_tokens = max(
            self.peak_prompt_tokens, self.guard.prompt_estimate(outgoing, tools_bytes=extra)
        )
        sent = len(outgoing)
        max_tokens = self._max_tokens(think and skipped is None)
        client = self.client()
        # Feature 020 (FR-020.7, F20-D15, F20-D21): an append-only request is checked against the
        # previous one before it is sent, and the checked body is the body sent.
        body = (
            self._checked_body(client, outgoing, fields, max_tokens) if self.append_only else None
        )
        send_body = getattr(client, "complete_body", None)
        began = time.monotonic()
        try:
            if body is not None and callable(send_body):
                reply: proto.Reply = send_body(body)
            else:
                reply = client.complete(outgoing, fields=fields, max_tokens=max_tokens)
        finally:
            took = time.monotonic() - began
            self._timing(began, took)
        self._longest_request = max(self._longest_request, took)
        if reply.thinking_skipped and self.writer is not None:
            # The gateway's own estimate left no useful reasoning share (fix 2026-11-21).
            self.writer.write({"event": "thinking_skipped", "turn": self.steps, "why": "gateway"})
        if reply.reasoning:
            self.reasoning_turns += 1
        if reply.usage is not None:
            self._largest_turn_tokens = max(self._largest_turn_tokens, reply.usage.total)
            self._largest_output = max(self._largest_output, reply.usage.output_tokens)
            self.guard.cap = self._reserve()
        self._charge(reply.usage)
        if reply.usage is not None:
            sent_bytes = context.message_bytes(outgoing) + extra
            self.guard.reported(reply.usage.input_tokens, sent, sent_bytes)
        return reply

    def _checked_body(
        self,
        client: ModelClient,
        outgoing: list[dict[str, Any]],
        fields: Mapping[str, Any],
        max_tokens: int | None,
    ) -> dict[str, Any]:
        """The append-only body to send, after :func:`prefix.check` against the previous body of
        this conversation; an edit ends the session ``editor_history_edited`` before anything is
        sent (the stdout line names the path, never the content)."""
        body = client.body(outgoing, fields=fields, max_tokens=max_tokens)
        changed = prefix.check(self._last_wire, body)
        if changed is not None:
            print(
                json.dumps({"turn": self.steps, "error": "wsp_history_edited", "path": changed}),
                flush=True,
            )
            raise ClientError(
                0, "editor_history_edited", f"the request edits {changed} of the conversation"
            )
        self._last_wire = body
        return body

    def _count_measure(self, name: str, took: float) -> None:
        """Gap 9: a forward-pass tool's measuring time (``test_program``: its measuring part,
        the program run is counted by ``ProgramTools``)."""
        if name == "test_program" and self.programs is not None:
            part = self.programs.last_measure_s
            if part is None:  # the program was refused: nothing was measured
                return
            took = part
        self._measure_s += took
        self._slowest_measure = max(self._slowest_measure or 0.0, took)

    def _time_split(self) -> dict[str, float]:
        """Gap 9: where the session's seconds went, for ``result.json``."""
        programs = 0.0 if self.programs is None else self.programs.program_s
        return {
            "editor_s": round(self._editor_s, 3),
            "programs_s": round(programs, 3),
            "measure_s": round(self._measure_s, 3),
            "session_s": round(time.monotonic() - self._t0, 3),
        }

    def _timing(self, began: float, took: float) -> None:
        """Feature 020 (FR-020.14, F20-D7): one event per request, its start-to-start gap in this
        conversation (null for a conversation's first) and its duration. A replay recomputes
        nothing from them (its script skips event lines)."""
        gap = None if self._conv_started_prev is None else round(began - self._conv_started_prev, 3)
        self._editor_s += took
        self._conv_started_prev = began
        if self.writer is not None:
            self.writer.write(
                {
                    "event": "timing",
                    "turn": self.steps + (1 if self._final_turn else 0),
                    "gap_s": gap,
                    "duration_s": round(took, 3),
                }
            )

    # ----------------------------------------------------------------------------- paging

    def _page_if_due(self, messages: list[dict[str, Any]]) -> None:
        """Step 8's batched page event, before a request: a function of the turn and the
        history's bytes only, so a replay pages the same messages at the same turns. The event
        stubs the results past the keep window and moves the ledger to the history's end (the
        only times the history is rewritten: ``paging``'s module doc)."""
        if self.append_only:
            self._append_ledger_if_due(messages)
            return
        if not self.paging.pages_out:
            return
        # A ledger is needed once something has been paged (before that every result is still
        # verbatim); from then on new rows refresh it on the batch schedule.
        stale = self.pager.pages_out > 0 and len(self.ledger.rows) > self._ledger_written
        chosen, reason = self.pager.due(
            self.steps, messages, context.byte_estimate(messages), stale=stale
        )
        if reason is None:
            return
        paging.detach(messages, self._ledger_at)
        event = self.pager.page_out(self.steps, chosen, reason)
        text = self.ledger.render(self._ledger_from)
        self._ledger_at = paging.attach(messages, text)
        self._ledger_written = len(self.ledger.rows)
        event["ledger_rows"] = self._ledger_written - self._ledger_from
        # The endpoint's last count described the history before this rewrite.
        self.guard.reset()
        if self.writer is not None:
            self.writer.write(event)

    def _append_ledger_if_due(self, messages: list[dict[str, Any]]) -> None:
        """Feature 020 (FR-020.9, F20-D2): on the paging schedule, when the ledger has rows not
        yet sent, ONE new user message with the rows since the last one, appended before the
        next request (in the Anthropic wire form it joins the not-yet-sent user turn after its
        tool results). Nothing is attached, detached or paged out."""
        if len(self.ledger.rows) <= self._ledger_written:
            return
        if self.steps - self.pager.last_event < self.paging.every:
            return
        text = self.ledger.render(self._ledger_written, heading=paging.LEDGER_APPENDED_HEADING)
        rows = len(self.ledger.rows) - self._ledger_written
        self._append(messages, {"role": "user", "content": text})
        self._ledger_written = len(self.ledger.rows)
        self.pager.last_event = self.steps
        if self.writer is not None:
            self.writer.write({"event": "ledger_appended", "turn": self.steps, "rows": rows})

    def _after_action(
        self,
        appended: list[dict[str, Any]],
        action: proto.Action,
        output: str,
        before: str,
        forward_used: int,
    ) -> None:
        """Step 8, after an action RAN: its ledger row, and its result offered to the pager. In
        an append-only session (feature 020, F20-D19) the pager is offered the FULL text
        (``Toolbox.last_full``), and a recall's answer is never a page of its own."""
        if not self.paging.keeps_pages:
            return
        change, changed = self.store.diff_summary()
        row = self.ledger.record(
            self.steps,
            action.name,
            action.arguments,
            output,
            before=before,
            after=self.store.sha256(),
            change=change,
            changed=changed,
            measured=self.forward.used > forward_used,
        )
        if row is not None and self.writer is not None:
            self.writer.write({"event": "ledger", "row": row.document()})
        recalled = None
        if action.name == paging.RECALL:
            asked = str(action.arguments.get("page", "")).strip()
            if self.append_only:
                found = asked in self.pager.pages and not output.startswith(paging.REFUSED)
            else:
                found = asked in self.pager.pages and output == self.pager.pages[asked].text
            recalled = asked if found else None
            if self.writer is not None:
                self.writer.write(
                    {"event": "recall", "turn": self.steps, "page": asked, "found": found}
                )
        holder = next(
            (
                m
                for m in appended
                if m.get("role") == "tool" and m.get("tool_call_id") == action.call_id
            ),
            appended[-1] if appended else None,
        )
        if holder is not None and not (self.append_only and action.name == paging.RECALL):
            self.pager.offer(
                self.steps,
                action.name,
                action.arguments,
                self.toolbox.last_full if self.append_only else output,
                holder,
                ledgered=row is not None and bool(row.numbers),
                recalled=recalled,
            )

    def _answer_turn(
        self,
        messages: list[dict[str, Any]],
        reply: proto.Reply,
        decision: proto.Action | proto.Refusal,
        output: str,
    ) -> list[dict[str, Any]]:
        """Append the messages that answer ``reply``; returns them as they sit in the history."""
        followups = proto.followups(self.protocol, reply, decision, output)
        for m in followups:
            self._append(messages, m)
        appended = messages[len(messages) - len(followups) :]
        if self.replaying and self.replay_divergence is None:
            script = self._client
            recorded = getattr(script, "recorded", [])
            index = self._assistant_turns - 1
            mine = [str(m.get("content", "")) for m in followups]
            if index >= len(recorded) or recorded[index][: len(mine)] != mine:
                self.replay_divergence = index + 1
        return appended

    def _ran_key(
        self, decision: proto.Action | proto.Refusal, specs: Mapping[str, tools_mod.ToolSpec]
    ) -> tuple[str, str, str] | None:
        """The repeat guard's key for an action it watches (step 3b), else ``None``."""
        if not isinstance(decision, proto.Action):
            return None
        spec = specs.get(decision.name)
        if spec is None or (spec.cost is None and decision.name not in PURE_TOOLS):
            return None
        arguments = json.dumps(decision.arguments, sort_keys=True, default=str)
        return decision.name, arguments, self.store.sha256()

    def _repeat_of(
        self, decision: proto.Action | proto.Refusal, specs: Mapping[str, tools_mod.ToolSpec]
    ) -> tuple[tuple[str, str, str], int] | None:
        """``(key, the turn that ran it)`` when this action already ran on these weights."""
        key = self._ran_key(decision, specs)
        if key is None or key not in self._ran:
            return None
        return key, self._ran[key]

    def _lost(self, exc: ClientError, turn: int) -> bool:
        """Step 3c: record one lost reply; ``True`` when the session may go on (the editor is then
        told once), ``False`` when it was the second in a row (the stop and cause are set)."""
        self._lost_in_a_row += 1
        self.lost_replies += 1
        self.refused_turns += 1
        if self.writer is not None:
            self.writer.write(
                {
                    "event": "lost_reply",
                    "turn": turn,
                    "code": exc.code,
                    "message": exc.message[:500],
                    "n": self._lost_in_a_row,
                }
            )
        print(json.dumps({"turn": turn, "lost": exc.code, "tokens": self.tokens.total}), flush=True)
        if self._lost_in_a_row >= MAX_LOST_IN_A_ROW:
            self.stop = LOST_STOP
            self.failure = {
                "code": LOST_CAUSE,
                "message": (
                    f"{self._lost_in_a_row} replies in a row were lost ({exc.code}); each ran past "
                    "the call time limit. The session ended as at its time budget."
                ),
            }
            return False
        return True

    def _final_complete(
        self,
        messages: list[dict[str, Any]],
        specs: Mapping[str, tools_mod.ToolSpec],
        intro: str,
        *,
        think: bool = True,
    ) -> proto.Reply | None:
        """A request of the final submit-only turn; ``None`` when its reply was lost (step 3c):
        the session then ends with no answer, never on an error."""
        try:
            return self._complete(messages, specs, intro, think=think)
        except ClientError as exc:
            if exc.code not in LOST_REPLY_CODES:
                raise
            self._assistant_turns += 1
            self._lost(exc, self.steps + 1)
            return None

    def _end_if_refused(self, reply: proto.Reply) -> None:
        """Feature 020 (FR-020.17, W3-D8, TD-7): a refusal ends the session at once, by name: no
        nudge and no further request. The reply is already appended (its transcript line holds
        the neutral ``refusal``); the event records the category, null when none was given."""
        refusal = reply.refusal
        if refusal is None:
            return
        category = refusal.get("category")
        if self.writer is not None:
            self.writer.write({"event": "refusal", "turn": self.steps, "category": category})
        print(json.dumps({"turn": self.steps, "info": "wsp_editor_refused", "category": category}))
        raise ClientError(
            200, "editor_refused", f"the editor refused (category: {category or 'none given'})"
        )

    def _log(self, turn: int, decision: proto.Action | proto.Refusal | None) -> None:
        line = {
            "turn": turn,
            "action": decision.name if isinstance(decision, proto.Action) else None,
            "refused": decision.kind if isinstance(decision, proto.Refusal) else None,
            "tokens": self.tokens.total,
            "forward_left": self.forward.budget - self.forward.used,
        }
        print(json.dumps(line), flush=True)

    def _loop(self) -> None:
        specs = self.toolbox.specs
        structured = (
            proto.structured_tool_list(specs) if self.protocol == proto.STRUCTURED else None
        )
        thinking = self.request.get("thinking")
        system = prompts.system(
            thinking_off=thinking is False or thinking == "off",
            structured_tools=structured,
            paging=self.paging.pages_out,
            append_only=self.append_only,
            quoted=self.a2,
            every_argument=self.every_argument,
        )
        # Fix 2026-11-21 (live round 5): the adapter's mode and task rules (a repair with a goal
        # IMPROVES, its goal after the task), and a program session's own task line.
        goal = self.request.get("goal")
        mode = prompts.mode_for(self.kind, goal)
        program_text = (
            prompts.program_mode(mode, ProgramTools.COST) if self.programs is not None else None
        )
        if self.construct_text:
            program_text = prompts.construct_mode(
                int(self.construct_version or CONSTRUCT_TEXT_VERSION),
                (s.name for s in self.observation),
            )
        elif self.program_zero:
            program_text = prompts.program_construct_mode(ProgramTools.COST)
        rows = [(n, list(v.shape), self.store.dtypes[n]) for n, v in self.store.values.items()]
        intro = prompts.intro(
            mode,
            prompts.task_text(self.kind, str(self.request.get("task") or ""), goal),
            judging.context_with_judging(
                context_text(self.bundle),
                self.request,
                self.bundle.manifest,
                on=self.judging,
                admission=self.admission,
            ),
            prompts.inventory(rows, sum(v.size for v in self.store.values.values())),
            prompts.forward_lines(
                [(s.name, s.cost, s.description) for s in self.observation], self.forward.budget
            ),
            mode_text=program_text,
        )
        if self.a2:
            intro += "\n\n" + self._a2_budgets()
            log = self.line["spec"].get("experiment_log") or []
            if log:
                # FR-018.32/.34: earlier sessions' log rows, as quoted data only.
                body = "\n".join(json.dumps(row, sort_keys=True, default=str) for row in log)
                intro += "\n\n" + prompts.EXPERIMENT_LOG.format(
                    block=a2_mod.quoted("experiment_log", body)
                )
        messages: list[dict[str, Any]] = []
        self._append(messages, {"role": "system", "content": system})
        self._append(messages, {"role": "user", "content": intro})
        nudges = 0
        while self.answer is None and self.steps < self.max_steps:
            self.stop = self._over_budget()
            if self.stop:
                break
            self.steps += 1
            turn_began = time.monotonic()
            ran_from: tuple[str, int] | None = None
            try:
                reply = self._complete(messages, specs, intro)
            except ClientError as exc:
                if exc.code not in LOST_REPLY_CODES:
                    raise
                # Step 3c: the reply was lost, not refused. Its slot is kept (a replay's script
                # has one), and the editor is told once; a second in a row ends the session.
                self._assistant_turns += 1
                if not self._lost(exc, self.steps):
                    break
                self._append(messages, {"role": "user", "content": prompts.LOST_REPLY})
                continue
            self._lost_in_a_row = 0
            self._assistant_turns += 1
            self._append(messages, reply.message)
            self._end_if_refused(reply)
            decision = proto.one_action(reply, self.protocol, specs)
            repeat = self._repeat_of(decision, specs)
            if repeat is not None:
                key, first = repeat
                self.repeated_turns += 1
                self._repeats_in_a_row += 1
                output = self._repeated(first)
                if self.writer is not None:
                    self.writer.write(
                        {
                            "event": "repeated",
                            "tool": key[0],
                            "first_turn": first,
                            "n": self.repeated_turns,
                        }
                    )
            elif isinstance(decision, proto.Action):
                late = self._forward_fits(decision.name, specs)
                if late is not None:
                    output = late
                else:
                    ran = self._ran_key(decision, specs)
                    action_began = time.monotonic()
                    weights_before = (
                        self.store.sha256()
                        if self.paging.keeps_pages or self.edit_repeats
                        else None
                    )
                    if self.paging.keeps_pages and weights_before is not None:
                        ran_from = (weights_before, self.forward.used)
                    charged = self.forward.used
                    output = self._call(decision.name, decision.arguments)
                    self._malformed = 0
                    if self.edit_repeats and weights_before is not None:
                        output += self._edit_repeated(
                            decision.name, weights_before, output, self.forward.used > charged
                        )
                    if (
                        self.append_only
                        and decision.name != paging.RECALL
                        and len(self.toolbox.last_full) > self.toolbox.limit
                    ):
                        # Feature 020 (FR-020.8): the page this result is kept under, so the
                        # editor can read on; part of the text at its first send, never after.
                        output += prompts.RECALL_HINT.format(
                            page=paging.page_id(self.steps), offset=self.toolbox.limit
                        )
                    if self.feedback:
                        nudges = 0  # an action ran: the no-action replies are not in a row
                    if self.forward.used > charged:
                        self._repeats_in_a_row = 0  # a new measurement ran
                    if ran is not None:
                        self._ran.setdefault(ran, self.steps)
                    if specs[decision.name].cost is not None:
                        took = time.monotonic() - action_began
                        self._slowest_forward = max(self._slowest_forward or 0.0, took)
                        self._count_measure(decision.name, took)
            else:
                self.refused_turns += 1
                if self.writer is not None:
                    event = {"event": "refused", "kind": decision.kind, "n": decision.n}
                    if decision.cut_off:
                        event["cut_off"] = True  # only when true: older records are unchanged
                    self.writer.write(event)
                if decision.kind == "no_action":
                    if nudges >= 2:
                        self.answer = (reply.text or "", None)
                        self.stop = "answered"
                        self._log(self.steps, decision)
                        break
                    nudges += 1
                output = decision.text()
                if decision.cut_off and self.cut_off_cap:
                    output += self._lower_ceiling()
                if self.a2 and decision.kind in MALFORMED_KINDS:
                    # FR-018.26: the stated retries of a malformed reply, then the run ends.
                    self._malformed += 1
                    if self._malformed > self.limits.malformed_retries:
                        self._answer_turn(messages, reply, decision, output)
                        self._log(self.steps, decision)
                        why = prompts.MALFORMED_LIMIT.format(
                            n=self._malformed, retries=self.limits.malformed_retries
                        )
                        if self.writer is not None:
                            self.writer.write(
                                {
                                    "event": "malformed_limit",
                                    "turn": self.steps,
                                    "n": self._malformed,
                                }
                            )
                        self.stop = "error"
                        self.failure = {"code": MALFORMED_CAUSE, "message": why}
                        self.answer = ("(no answer)", None)
                        return
            appended = self._answer_turn(messages, reply, decision, output)
            if ran_from is not None and isinstance(decision, proto.Action):
                self._after_action(appended, decision, output, *ran_from)
            self._log(self.steps, decision)
            self._longest_turn = max(self._longest_turn, time.monotonic() - turn_began)
            # Not when the loop stops anyway: the final turn's own text says to submit.
            going_on = self.answer is None and self.steps < self.max_steps
            notice = self._nearly_up() if going_on and self._over_budget() is None else None
            if notice is not None:
                self._append(messages, {"role": "user", "content": notice})
            if self._repeats_out() and self.answer is None:
                break
        repeats_out = self._repeats_out() and self.stop is None
        if self.answer is None:
            if repeats_out:
                why = (
                    prompts.REPEAT_LIMIT_IN_A_ROW.format(n=self._repeats_in_a_row)
                    if self.feedback
                    else prompts.REPEAT_LIMIT.format(n=self.repeated_turns)
                )
            elif self._lost_in_a_row >= MAX_LOST_IN_A_ROW:
                why = prompts.LOST_TWICE
            else:
                self.stop = self.stop or "max_steps"
                why = (
                    prompts.STEP_LIMIT
                    if self.stop == "max_steps"
                    else prompts.RUN_LIMIT.format(reason=self.stop.replace("_", " "))
                )
            limit = prompts.SUBMIT_NOW_EDIT if self.can_edit else prompts.SUBMIT_NOW
            self._append(messages, {"role": "user", "content": limit.format(why=why)})
            only = {"submit": specs["submit"]}
            self._final_turn = True
            # Feature 020 (FR-020.11): an append-only session keeps its tool list (a shrunken one
            # would edit the prefix), and only ``submit`` is accepted from the reply.
            offered = specs if self.append_only else only
            final = self._final_complete(messages, offered, intro)
            if final is None:
                self.answer = ("(no answer)", None)
                self.stop = self.stop or "answered"
                return
            reply = final
            self._assistant_turns += 1
            self._append(messages, reply.message)
            self._end_if_refused(reply)
            decision = proto.one_action(reply, self.protocol, only)
            if (
                self.append_only
                and isinstance(decision, proto.Refusal)
                and decision.kind == "not_offered"
            ):
                # Another tool on the final turn: not run, answered FINAL_SUBMIT_ONLY, and the
                # one retry an unreadable submit gets, with thinking as it was (FTDD §0 item 2).
                decision = replace(decision, final=True)
                self.refused_turns += 1
                if self.writer is not None:
                    self.writer.write({"event": "submit_retry", "kind": decision.kind})
                self._answer_turn(messages, reply, decision, decision.text())
                self._log(self.steps + 1, decision)
                retry = self._final_complete(messages, offered, intro)
                if retry is None:
                    self.answer = ("(no answer)", None)
                    self.stop = self.stop or "answered"
                    return
                reply = retry
                self._assistant_turns += 1
                self._append(messages, reply.message)
                self._end_if_refused(reply)
                decision = proto.one_action(reply, self.protocol, only)
            elif isinstance(decision, proto.Refusal) and decision.kind == "unparseable":
                # Fix 2026-11-21 (run wsp_855a74f820ff): a submit that cannot be read, most often
                # cut off mid-JSON, is asked for ONCE more, with thinking off so the whole answer
                # is the action. A replay recomputes the same decision from the transcript.
                self.refused_turns += 1
                if self.writer is not None:
                    self.writer.write({"event": "submit_retry", "kind": decision.kind})
                self._answer_turn(
                    messages, reply, decision, prompts.SUBMIT_CUT.format(detail=decision.detail)
                )
                self._log(self.steps + 1, decision)
                retry = self._final_complete(messages, offered, intro, think=False)
                if retry is None:
                    self.answer = ("(no answer)", None)
                    self.stop = self.stop or "answered"
                    return
                reply = retry
                self._assistant_turns += 1
                self._append(messages, reply.message)
                self._end_if_refused(reply)
                decision = proto.one_action(reply, self.protocol, only)
            if isinstance(decision, proto.Refusal) and decision.kind == "not_offered":
                decision = replace(decision, final=self.append_only)
            if isinstance(decision, proto.Action):
                output = self._call("submit", decision.arguments)
            else:
                self.refused_turns += 1
                output = decision.text()
            self._answer_turn(messages, reply, decision, output)
            self._log(self.steps + 1, decision)
            if self.answer is None:
                self.answer = (reply.text or "(no answer)", None)
                if repeats_out:
                    self.stop = "answered"
        self.stop = self.stop or "submitted"
        # FR-018.27 (FR-016.56): nothing admissible was submitted. In the engine a submit that
        # breaks a limit is refused (and a write that would is refused at the write), so an
        # admissible submission is an accepted one that changes something.
        if (
            self.a2
            and self.can_edit
            and self.stop == "submitted"
            and not any(c.kind == "submit" and c.changed_entries for c in self.submissions.items)
        ):
            self.stop = ABSTAINED

    # ----------------------------------------------------------------------------- outputs

    def _write_outputs(self) -> None:
        if self.a2 and self.programs is None:
            self.submissions.write_index(self.out)  # FR-018.27, before anything can fail
        if self.programs is not None:
            if self.programs.submitted is not None:
                (self.out / program.PROGRAM_NAME).write_text(self.programs.submitted, "utf-8")
                done = self.programs.candidate()
                if done is not None:
                    self._submitted = dict(done.tensors)
                if done is not None and done.manifest is not None and done.data is not None:
                    patch_writer.write_patch(self.out / "patch", done.manifest, done.data)
            return
        # Every kind, inspect included: an inspect that changed weights yields a patch, and the
        # intake refuses it (FR-016.32) - though here R is read-only and inspect has no W.
        # F18-D16 (operator, 2026-11-24): an edit that breaks a limit is written nowhere. Only a
        # session with no accepted submit can reach here with one (``_submit`` refuses a broken
        # edit). It used to be written as a partial patch for the intake to refuse
        # (wsp_change_limit_exceeded), failing the run; now the run ends with no patch and the
        # transcript says why. A partial edit within the limits is still written (the 2026-11-21
        # ruling: a valid patch from a run that stopped early is a candidate).
        broken = self.store.violations()
        if broken:
            self._submitted = {}
            if self.writer is not None:
                self.writer.write(
                    {
                        "event": "patch_withheld",
                        "reason": "no_accepted_submit",
                        "violations": broken,
                    }
                )
            return
        self._submitted = self.store.edited()
        built = self._patch_for(self._submitted)
        if built is not None:
            patch_writer.write_patch(self.out / "patch", built[0], built[1])

    def _probe_context(self) -> observation_tools.Context:
        """The probe context the submitted measure reads (``submitted_measure.applies`` admits
        only ``linear_probe/v1``, so a lens bundle never reaches here)."""
        ctx = observation_context(self.bundle, self.store)
        if not isinstance(ctx, observation_tools.Context):
            raise TypeError("the submitted measure reads a probe bundle only")
        return ctx

    def _measure_submitted(self) -> None:
        """Plan A2: the submitted weights' own figures, after every output is safely written."""
        if self.writer is None or self.stop == "interrupted":
            return
        if not submitted_measure.applies(self.request, self.bundle.manifest):
            return
        slowest = self._slowest_forward
        estimate = (
            self._measure_estimate_s()
            if self.measure_reserve
            else self._forward_prior_s if slowest is None else 2 * slowest
        )
        line = submitted_measure.event(
            lambda: self._probe_context(),
            {n: t.values() for n, t in self._submitted.items()},
            left_s=self._time_left(),
            estimate_s=estimate,
            claims=self.figures,
            claimed=self.claimed,
            detail=self.measure_reserve,
        )
        self.writer.write(line)

    def result(self) -> dict[str, Any]:
        answer, confidence = self.answer or ("", None)
        changed = self.store.changes()
        return {
            "mode": self.style,
            "run_id": self.run_id,
            **provider(),
            "answer": answer,
            "confidence": confidence,
            "stop_reason": self.stop,
            "failure": self.failure,
            "steps": self.steps,
            "seconds": round(time.monotonic() - self._t0, 3),
            "forward_used": self.forward.used,
            "forward_budget": self.forward.budget,
            "forward_calls": self.forward.calls,
            "tokens": {
                "input_tokens": self.tokens.input_tokens,
                "output_tokens": self.tokens.output_tokens,
                "cached_input_tokens": self.tokens.cache_read,
                "cache_write_tokens": self.tokens.cache_write,
                "reasoning_tokens": self.tokens.reasoning_tokens,
                "requests": self.requests,
                "total_tokens": self.tokens.total,
            },
            "cost_usd": round(self.cost_usd, 6) if self.prices is not None else None,
            "changed_params": sum(changed.values()),
            "total_params": int(sum(v.size for v in self.store.values.values())),
            "replay_divergence": self.replay_divergence,
            **({"a2": self._a2_result()} if self.a2 else {}),
            # Gap 9 (2026-12-18): present only with ``measure_reserve``, so older runs replay as
            # they ran.
            **({"time_split": self._time_split()} if self.measure_reserve else {}),
            # Step 8: whether this session paged, and why not when it was asked to.
            "paging": "on" if self.paging.on else "off",
            "paging_off_reason": self.paging.off_reason,
            "engine": {
                "action_protocol": self.protocol,
                "handoffs": self.handoffs,
                "refused_turns": self.refused_turns,
                "kernel_restarts": 0 if self.kernel is None else self.kernel.restarts,
                "reasoning_turns": self.reasoning_turns,
                "repeated_turns": self.repeated_turns,
                # Step 8 (2026-11-21): paging's counters, and the largest prompt estimated.
                "pages_out": self.pager.pages_out,
                "recalls": self.pager.recalls,
                "ledger_rows": len(self.ledger.rows),
                "peak_prompt_tokens": self.peak_prompt_tokens,
                # Step 5d: present only when a cut-off reply lowered the ceiling.
                **(
                    {}
                    if self.lowered_cap is None
                    else {"output_ceiling_lowered_to": self.lowered_cap}
                ),
            },
        }

    def _a2_result(self) -> dict[str, Any]:
        """``result.json``'s ``a2`` block: N_eval, the candidates and the fitting record."""
        index = self.submissions.index()
        sources = list(self._sources)
        if self.programs is not None and self.programs.submitted is not None:
            sources.append(("program", self.programs.submitted))
        kernel = self.kernel
        return {
            "evaluations_used": self.evals.used,
            "evaluations_budget": self.evals.budget,
            "limits": {
                "cell_time_s": self.limits.cell_time_s,
                "tool_chars": self.limits.tool_chars,
                "malformed_retries": self.limits.malformed_retries,
            },
            "candidates": len(index["candidates"]),
            "editor_pick": index["editor_pick"],
            "never_evaluated": index["never_evaluated"],
            "fitting": fitting_mod.summary(
                self.fitting,
                0 if kernel is None else kernel.solves,
                0 if kernel is None else kernel.fitting_refused,
                fitting_mod.scan(sources),
            ),
        }

    def header(self) -> dict[str, Any]:
        """The transcript's first line (after ``miwsp_transcript``)."""
        return {
            **provider(),
            "protocol": self.protocol,
            "kind": self.kind,
            "style": self.style,
            "thinking": self.thinking,
            "thinking_tokens": self.thinking_tokens,
            "output_cap": "on" if self.capped else "off",
            # Step 8: the paging configuration (null: not asked for; "off": switched off by the
            # engine, the reason beside it), which a replay pages by.
            "paging": self.paging.header(),
            "paging_off_reason": self.paging.off_reason,
            # Step 5a (2026-11-22): present only when on, which a replay judges by.
            **({"judging": judging.VERSION} if self.judging else {}),
            # Step 3b (2026-11-22): present only when on, which a replay follows.
            **({"feedback": FEEDBACK_VERSION} if self.feedback else {}),
            # FU-2 (2026-11-25): present only when submit offered the claimed figures, which a
            # replay offers by.
            **({"figures": submitted_measure.FIGURES_VERSION} if self.figures else {}),
            # Step 5b (2026-11-26): present only when on, which a replay follows.
            **({"write_noise": WRITE_NOISE_VERSION} if self.write_noise else {}),
            # 2026-11-27: present only when on, which a replay follows.
            **({"reserved_names": RESERVED_NAMES_VERSION} if self.reserved_names else {}),
            **({"submit_changes": SUBMIT_CHANGES_VERSION} if self.submit_changes else {}),
            # 2026-11-28 (step 5c): present only when on, which a replay follows.
            **({"edit_repeats": EDIT_REPEATS_VERSION} if self.edit_repeats else {}),
            **({"cut_off_cap": CUT_OFF_CAP_VERSION} if self.cut_off_cap else {}),
            **({"every_argument": EVERY_ARGUMENT_VERSION} if self.every_argument else {}),
            # 2026-12-29 (step 8a): present only when it pages out, which a replay follows.
            **({"recall_verbatim": RECALL_VERBATIM_VERSION} if self.recall_verbatim else {}),
            # 034-B (step 5e): present only in an editing session on a barrier head.
            **({"barrier_advice": BARRIER_ADVICE_VERSION} if self.barrier_advice else {}),
            # 2026-12-28 (step 5f): present only when on, which a replay follows.
            **({"admission": admission_mod.VERSION} if self.admission else {}),
            # 2026-11-28 (E7 §5.3 gap 2): present only in a program session, which a replay follows.
            **({"program_errors": PROGRAM_ERRORS_VERSION} if self.program_errors else {}),
            # E7 (2026-12-12): present only in a create session that builds from zero.
            **({"construct_text": self.construct_version} if self.construct_text else {}),
            # Gap 9 (2026-12-18): present only when on, which a replay follows.
            **({"measure_reserve": MEASURE_RESERVE_VERSION} if self.measure_reserve else {}),
            # A2 (2026-12-13): present only when on, which a replay follows.
            **({"a2": a2_mod.VERSION} if self.a2 else {}),
            # Feature 020 (FR-020.6, TD-5): present only when append-only, which a replay reads;
            # every older transcript reads as the paging mode.
            **({"history_mode": paging.APPEND_ONLY} if self.append_only else {}),
        }

    def window_event(self) -> dict[str, Any] | None:
        """Feature 019 (FR-019.2, DEP-3): the window and the ceiling this session runs with, as
        the backend resolved them at push (``spec.editor``), for the transcript's second line.
        ``None`` in a replay (it records nothing new) and for a push with no editor (a rerun)."""
        if self.replaying or not self.editor:
            return None
        return {
            "event": "window",
            "tokens": self.window,
            "source": self.editor.get("window_source"),
            "reported": self.editor.get("served_context_tokens"),
            "ceiling": self.ceiling,
            "ceiling_lowered": self.editor.get("output_ceiling_lowered") is True,
            "warnings": list(self.editor.get("window_warnings") or []),
        }

    def run(self) -> int:
        self.writer = TranscriptWriter(self.out / "transcript.jsonl", self.header(), chain=self.a2)
        window = self.window_event()
        if window is not None:
            self.writer.write(window)
        try:
            if not self.replaying:
                proto.check_supported(
                    self.protocol,
                    str(self.editor.get("kind", "")),
                    str(self.editor.get("serving", "")),
                )
                self._set_thinking()
            self._isolate_and_spawn()
            self._loop()
        except ClientError as exc:
            self.stop, self.failure = "error", {"code": exc.code, "message": exc.message[:2000]}
        except (
            KernelError,
            proto.ProtocolUnsupportedError,
            proto.ThinkingUnsupportedError,
            context.ThinkingDoesNotFitError,
        ) as exc:
            code = getattr(exc, "code", "worker_session_failed")
            self.stop, self.failure = "error", {"code": str(code), "message": str(exc)[:2000]}
        except KeyboardInterrupt:
            self.stop = "interrupted"
        except Exception as exc:  # recorded, never re-raised: the outputs below still get written
            self.stop = "error"
            self.failure = {
                "code": "worker_session_failed",
                "message": f"{type(exc).__name__}: {str(exc)[:1000]}",
            }
        finally:
            if self.kernel is not None:
                self.kernel.close()
            close = getattr(self._client, "close", None)
            if callable(close):
                close()
            try:
                self._write_outputs()
            except Exception as exc:  # a patch that cannot be built is a failure, not a crash
                self.stop = "error"
                self.failure = {"code": "worker_patch_failed", "message": str(exc)[:2000]}
            (self.out / "result.json").write_text(
                json.dumps(self.result(), default=str), encoding="utf-8"
            )
            self._measure_submitted()
            self.writer.close()
        return 0


def program_tools_text() -> tuple[str, str, dict[str, Any]]:
    from wsp_worker import program_tools

    return (
        program_tools.TEST_DESCRIPTION,
        program_tools.SUBMIT_DESCRIPTION,
        program_tools.CODE_PARAMETERS,
    )


def run(line: Mapping[str, Any], *, client: ModelClient | None = None, **options: Any) -> int:
    """One engine session (or its replay) from the child line; writes ``/out``; the exit code."""
    return Session(line, client=client, **options).run()
