"""A2 (D29-D35, 2026-12-13) on the backend's side of the engine rows (feature 018; FPRD §3.10).

- :func:`verify_chain` (FR-018.33, WR-57): the transcript's hash chain, checked at intake. The
  worker's ``miwsp_engine.transcript`` writes it; the backend never imports the worker, so the
  algorithm is restated here and ``test_a2_backend.py`` pins the two equal on one transcript.
- :func:`a2_of` (FR-018.26 to .28, .33): ``result.json``'s ``a2`` block, read as untrusted, into
  the run's ``a2`` column (miForge's own: the run record and list rows, never ``run_document``).
- :func:`store_submissions` (FR-018.27): ``submissions/`` stored beside the run, for 016 task
  31.5's choice of the run's candidate. Stored as data: nothing here verifies a candidate patch.
- The experiment log (FR-018.32, WR-56): :func:`append_log_row` at intake (append-only table,
  ``mf_wsp_experiment_log``), :func:`log_for_push` into a later session's spec, where the engine
  offers it as quoted data only (FR-018.34).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from core.errors import refuse
from wsp.models import WspExperimentLog, WspRun
from wsp.result_archive import SUBMISSION_NAME

CHAIN_KEY = "chain"
CHAIN_VERSION = 1
LINK_KEY = "link"
GENESIS = "0" * 64
FITTING_MODES = ("no_fitting", "closed_form_only")
#: Bounds on what an untrusted ``a2`` block may carry.
MAX_CANDIDATES = 32
MAX_FLAGGED = 200
#: The stop the engine writes for a session that submitted nothing admissible. The run row keeps
#: ``submitted`` (its CHECK predates A2; widening it rebuilds ``mf_wsp_runs`` on SQLite and is left
#: with 016 task 31.5) and ``a2.abstained`` says so.
ABSTAINED = "abstained"
#: How many earlier log rows of the experiment a push carries (newest last).
LOG_ROWS_PUSHED = 20
#: A log row's notes are cut to this many characters.
LOG_NOTES_CHARS = 2_000


def _invalid(check: str, message: str) -> Exception:
    return refuse(
        "wsp_result_invalid", f"The worker's result failed the intake: {message}", check=check
    )


def canonical(obj: dict[str, Any]) -> bytes:
    body = {k: v for k, v in obj.items() if k != LINK_KEY}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def link_of(previous: str, obj: dict[str, Any]) -> str:
    return hashlib.sha256(canonical(obj) + previous.encode("ascii")).hexdigest()


def verify_chain(transcript: bytes) -> int | None:
    """The 0-based line of the first broken link; ``None`` when the chain holds or the transcript
    is not chained (its header has no ``chain``: every run recorded before A2)."""
    lines = [json.loads(x) for x in transcript.decode("utf-8").splitlines() if x.strip()]
    if not lines or not isinstance(lines[0], dict) or lines[0].get(CHAIN_KEY) != CHAIN_VERSION:
        return None
    previous = GENESIS
    for i, line in enumerate(lines):
        if not isinstance(line, dict):
            return i
        expected = link_of(previous, line)
        if line.get(LINK_KEY) != expected:
            return i
        previous = expected
    return None


def check_chain(transcript: bytes | None) -> bool:
    """Refuse ``wsp_result_invalid`` (``transcript_chain``) naming the broken line; ``True`` when
    the transcript is chained and holds."""
    if transcript is None:
        return False
    broken = verify_chain(transcript)
    if broken is not None:
        raise _invalid(
            "transcript_chain",
            f"the transcript's hash chain breaks at line {broken + 1} (an event was changed, "
            "dropped or reordered)",
        )
    first = transcript.split(b"\n", 1)[0]
    return bool(first) and json.loads(first).get(CHAIN_KEY) == CHAIN_VERSION


def _int(value: Any, check: str, high: int = 1_000_000) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= high:
        raise _invalid(check, f"{check} is not a non-negative integer")
    return value


def _seconds(value: Any, check: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value <= 86_400:
        raise _invalid(check, f"{check} is not a number of seconds")
    return float(value)


def a2_of(result: dict[str, Any], *, chained: bool) -> dict[str, Any] | None:
    """The run's ``a2`` column from ``result.json``'s ``a2`` block; ``None`` without one (every
    run before A2, a program rerun). Any other shape refuses the result."""
    block = result.get("a2")
    if block is None:
        return None
    if not isinstance(block, dict):
        raise _invalid("a2", "a2 is an object")
    out: dict[str, Any] = {
        "evaluations_used": _int(block.get("evaluations_used"), "a2.evaluations_used"),
        "evaluations_budget": _int(block.get("evaluations_budget"), "a2.evaluations_budget"),
        "candidates": _int(block.get("candidates"), "a2.candidates", MAX_CANDIDATES),
        "abstained": result.get("stop_reason") == ABSTAINED,
        "transcript_chained": chained,
    }
    pick = block.get("editor_pick")
    out["editor_pick"] = None if pick is None else _int(pick, "a2.editor_pick", MAX_CANDIDATES)
    never = block.get("never_evaluated")
    if not isinstance(never, list) or len(never) > MAX_CANDIDATES:
        raise _invalid("a2", "a2.never_evaluated is a list of candidate orders")
    out["never_evaluated"] = [_int(x, "a2.never_evaluated", MAX_CANDIDATES) for x in never]
    limits = block.get("limits")
    if not isinstance(limits, dict):
        raise _invalid("a2", "a2.limits is an object")
    out["limits"] = {
        "cell_time_s": _seconds(limits.get("cell_time_s"), "a2.limits.cell_time_s"),
        "tool_chars": _int(limits.get("tool_chars"), "a2.limits.tool_chars"),
        "malformed_retries": _int(limits.get("malformed_retries"), "a2.limits.malformed_retries"),
    }
    fitting = block.get("fitting")
    if not isinstance(fitting, dict):
        raise _invalid("a2", "a2.fitting is an object")
    mode = fitting.get("mode")
    if mode is not None and mode not in FITTING_MODES:
        raise _invalid("a2", "a2.fitting.mode is not a fitting mode")
    scan = fitting.get("scan")
    if not isinstance(scan, dict) or not isinstance(scan.get("flagged"), list):
        raise _invalid("a2", "a2.fitting.scan is an object with a flagged list")
    flagged = []
    for hit in scan["flagged"][:MAX_FLAGGED]:
        if not isinstance(hit, dict):
            raise _invalid("a2", "a2.fitting.scan.flagged holds objects")
        flagged.append(
            {
                "where": str(hit.get("where", ""))[:32],
                "call": str(hit.get("call", ""))[:32],
                "line": _int(hit.get("line", 0), "a2.fitting.scan.line"),
            }
        )
    out["fitting"] = {
        "mode": mode,
        "solves": _int(fitting.get("solves"), "a2.fitting.solves"),
        "refused": _int(fitting.get("refused"), "a2.fitting.refused"),
        "scan": {
            "sources": _int(scan.get("sources"), "a2.fitting.scan.sources"),
            "flagged": flagged,
            "blind_spot": "elementwise_hand_written_solve",
        },
    }
    return out


def store_submissions(members: dict[str, bytes], directory: Path) -> int:
    """Write every ``submissions/`` member beside the run, under the same relative path; the
    number written. The names were checked by the archive reader (:data:`SUBMISSION_NAME`)."""
    written = 0
    for name, data in members.items():
        if not SUBMISSION_NAME.match(name):
            continue
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        written += 1
    return written


# ----------------------------------------------------------------------------- the experiment log


def log_row(run: WspRun, a2: dict[str, Any] | None, notes: str) -> dict[str, Any]:
    """One run's row: what a later session of the same experiment may read (as quoted data)."""
    return {
        "run_id": run.run_id,
        "kind": run.operation,
        "stop_reason": run.stop_reason,
        "outcome": run.outcome,
        "editor_pick": None if a2 is None else a2.get("editor_pick"),
        "candidates": None if a2 is None else a2.get("candidates"),
        "evaluations_used": None if a2 is None else a2.get("evaluations_used"),
        "notes": notes[:LOG_NOTES_CHARS],
    }


def notes_of(transcript: bytes | None) -> str:
    """The editor's notes at its last handoff, if any (the handoff event's summary text)."""
    if not transcript:
        return ""
    last = ""
    for raw in transcript.decode("utf-8", "replace").splitlines():
        if '"handoff"' not in raw:
            continue
        try:
            line = json.loads(raw)
        except ValueError:
            continue
        if isinstance(line, dict) and line.get("event") == "handoff":
            messages = line.get("messages") or []
            if len(messages) > 1 and isinstance(messages[-1], dict):
                last = str(messages[-1].get("content", ""))
    return last


def append_log_row(session: Session, run: WspRun, row: dict[str, Any]) -> WspExperimentLog | None:
    """Append one row for a run of an experiment (``caller_ref``); none without one. Rows are
    never updated (the table's triggers refuse it)."""
    if not run.caller_ref:
        return None
    seq = session.execute(
        select(func.coalesce(func.max(WspExperimentLog.seq), 0)).where(
            WspExperimentLog.experiment == run.caller_ref
        )
    ).scalar_one()
    entry = WspExperimentLog(
        experiment=run.caller_ref,
        seq=int(seq) + 1,
        run_id=run.run_id,
        row=row,
        created_at=dt.datetime.now(dt.UTC),
    )
    session.add(entry)
    return entry


def log_for_push(session: Session, run: WspRun) -> list[dict[str, Any]]:
    """The experiment's newest :data:`LOG_ROWS_PUSHED` rows (oldest first), for the push."""
    if not run.caller_ref:
        return []
    rows = (
        session.execute(
            select(WspExperimentLog)
            .where(WspExperimentLog.experiment == run.caller_ref)
            .where(WspExperimentLog.run_id != run.run_id)
            .order_by(WspExperimentLog.seq.desc())
            .limit(LOG_ROWS_PUSHED)
        )
        .scalars()
        .all()
    )
    return [{"seq": r.seq, **dict(r.row)} for r in reversed(rows)]
