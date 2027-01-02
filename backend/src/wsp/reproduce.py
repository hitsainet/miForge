"""FR-018.29 (WR-53, D34; 018 FTASKS 18.1): an A2 candidate is reproduced before it is evaluated.

A candidate's generating program is its run: the submitted ``program.py`` (program style) or the
transcript's edit sequence (session style). Before ``evaluate`` scores an A2 candidate, a REPLAY of
its run (the existing ``replay`` style: no editor model, no gateway, no token, no GPU) must have
completed and rebuilt the same weights: equal ``content_sha256``, or, when the bytes differ, every
edited tensor equal after rounding to 12 decimals (arXiv 2612.10537), so a 1e-14 float difference
passes and a 1e-6 one does not.

Switch (A2 integration 2026-12-18; operator decision 2026-12-18, "auto-queue replay", the
default): ``WSP_EVALUATE_QUEUES_REPRODUCTION`` (on). On, ``evaluate`` on an A2 candidate with no
replay queues one itself and refuses ``wsp_candidate_reproduction_pending`` naming it; the caller
calls ``evaluate`` again once it completes. Off, it refuses the same code without queuing, and the
caller queues the replay (``forge_wsp_replay_run``).

**Pre-A2 candidates** (operator decision 2026-12-18, "auto-queue replay"): a run whose frozen
request carries no ``fitting`` (frozen before A2) stays readable and is gated like any other: its
first ``evaluate`` queues its replay exactly as an A2 candidate's does. Pre-A2 candidates are not
exempt. One that CANNOT be replayed (its provider retired, no stored transcript, or a run that did
not complete) is refused ``wsp_candidate_not_replayable`` (409), naming why; its record still reads
in full.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sqlalchemy as sa
from sqlalchemy.orm import Session

from core.errors import refuse
from wsp import lineage, runs
from wsp.models import WspCandidate, WspEvaluateRequest, WspRun
from wsp.settings import WSPSettings
from wsp.weight_ops.tensor import Tensor

#: FR-018.29: the rounding the comparison uses.
DECIMALS = 12
#: Who queues the replay ``evaluate`` asks for (counted toward its own queue, R1B-M23).
CALLER = "miforge:evaluate"
PENDING_STATUSES = ("queued", "pushing", "running", "collecting")


@dataclass(frozen=True)
class Reproduction:
    """``state``: ``not_required`` (pre-A2), ``reproduced``, ``pending``, ``none`` or
    ``not_reproduced``; ``replay_run_id`` the replay read (or queued)."""

    state: str
    replay_run_id: str | None = None


def is_a2(run: WspRun) -> bool:
    """An A2 run's candidate (its frozen request carries ``fitting``, written from A2 on). Recorded
    on the refusal; it no longer decides whether the gate applies (decision 2026-12-18)."""
    return "fitting" in dict(run.request or {})


def not_replayable(run: WspRun) -> str | None:
    """Why a run cannot be replayed (the refusals of ``runs.create_replay``), or ``None``."""
    from wsp.providers import registry

    if registry.PROVIDERS.get(run.provider_id) is None:
        return f"provider_retired:{run.provider_id}"
    if run.style not in runs.REPLAYABLE_STYLES:
        return f"style:{run.style}"
    if run.status != "completed":
        return f"status:{run.status}"
    if run.transcript_sha256 is None:
        return "no_transcript"
    return None


def rounded_sha256(tensors: dict[str, Tensor]) -> str:
    """sha256 over each tensor's name, shape and float64 values rounded to :data:`DECIMALS`."""
    digest = hashlib.sha256()
    for name in sorted(tensors):
        values = np.round(tensors[name].values64(), DECIMALS) + 0.0  # -0.0 and 0.0 hash alike
        digest.update(name.encode())
        digest.update(repr(tuple(values.shape)).encode())
        digest.update(np.ascontiguousarray(values, dtype="<f8").tobytes())
    return digest.hexdigest()


def latest_replay(session: Session, run_id: str) -> WspRun | None:
    return session.scalars(
        sa.select(WspRun)
        .where(WspRun.style == "replay", WspRun.replay_of == run_id)
        .order_by(WspRun.created_at.desc(), WspRun.run_id.desc())
        .limit(1)
    ).first()


def _replay_rebuilds(
    session: Session, settings: WSPSettings, candidate: WspCandidate, replay: WspRun
) -> bool:
    """The replay's stored patch, applied to the candidate's own base, equals the candidate's
    edited tensors after rounding."""
    from wsp.models import WspSubmission
    from wsp.weight_ops.patch import ARRAYS_FILE, PATCH_JSON, apply_patch

    _, base, edited = lineage.rebuild(session, settings, candidate)
    directory = lineage.patch_dir(settings, replay.run_id)
    # FR-016.56: an A2 run's candidate is the submission miForge KEPT, which need not be the
    # editor's pick (the replay's top-level patch); the replay stores every submission under the
    # same relative path, so the kept one's own patch is compared (A2 review 2026-12-19).
    kept = session.scalar(
        sa.select(WspSubmission.candidate_order).where(
            WspSubmission.run_id == candidate.run_id, WspSubmission.kept.is_(True)
        )
    )
    if kept is None:
        files = (directory / lineage.STORED_PATCH_JSON, directory / lineage.STORED_PATCH_ARRAYS)
    else:
        own = directory / "submissions" / str(int(kept)) / "patch"
        files = (own / PATCH_JSON, own / ARRAYS_FILE)
    try:
        patch_json, arrays = files[0].read_bytes(), files[1].read_bytes()
    except OSError:
        return False
    with tempfile.TemporaryDirectory(prefix="wsp-reproduce-") as tmp:
        target = Path(tmp)
        (target / PATCH_JSON).write_bytes(patch_json)
        (target / ARRAYS_FILE).write_bytes(arrays)
        try:
            _, replayed = apply_patch(target, base)
        except Exception:
            return False
    return set(replayed) == set(edited) and rounded_sha256(replayed) == rounded_sha256(edited)


def state(session: Session, settings: WSPSettings, candidate: WspCandidate) -> Reproduction:
    run = runs.get_run(session, candidate.run_id)
    if not settings.wsp_evaluate_requires_reproduction:
        return Reproduction("not_required")
    if run.style == "program_rerun" and run.status == "completed":
        # 2026-12-26: a program rerun (a hand-written submission among them) IS its own
        # reproduction: the worker ran the program twice from the base and refused
        # ``wsp_program_nondeterministic`` unless both edits had the same ``content_sha256``
        # (``wsp_worker.program.run_checked``), which is stricter than the 12-decimal rounding.
        # It has no transcript, so a replay of it is impossible and was refused before this.
        return Reproduction("reproduced", run.run_id)
    replay = latest_replay(session, run.run_id)
    if replay is None or replay.status in ("failed", "cancelled"):
        return Reproduction("none", None if replay is None else replay.run_id)
    if replay.status in PENDING_STATUSES:
        return Reproduction("pending", replay.run_id)
    if replay.status != "completed":
        return Reproduction("none", replay.run_id)
    if replay.replay_reproduced or (
        replay.replay_patch_sha256 is not None
        and _replay_rebuilds(session, settings, candidate, replay)
    ):
        return Reproduction("reproduced", replay.run_id)
    return Reproduction("not_reproduced", replay.run_id)


def require(
    session: Session,
    settings: WSPSettings,
    candidate: WspCandidate,
    request_sha256: str | None = None,
) -> None:
    """Refuse unless the candidate is reproduced (or needs no reproduction); queue the replay when
    ``WSP_EVALUATE_QUEUES_REPRODUCTION`` is on and none is waiting. A pending refusal records
    ``request_sha256`` on the candidate, and miForge evaluates it itself once the replay settles
    (``evaluate.run_requested``), so the caller's evaluate is not spent on queuing a replay."""
    found = state(session, settings, candidate)
    if found.state in ("not_required", "reproduced"):
        return
    if found.state == "not_reproduced":
        raise refuse(
            "wsp_candidate_not_reproduced",
            f"Replay {found.replay_run_id} of this candidate's run did not rebuild its weights "
            f"(compared after rounding to {DECIMALS} decimals): the candidate is not evaluated. "
            "Read the replay's record; a new replay can be queued with forge_wsp_replay_run.",
            candidate_id=candidate.candidate_id,
            replay_run_id=found.replay_run_id,
        )
    replay_id = found.replay_run_id if found.state == "pending" else None
    run = runs.get_run(session, candidate.run_id)
    why = None if replay_id is not None else not_replayable(run)
    if why is not None:
        raise refuse(
            "wsp_candidate_not_replayable",
            f"This candidate's run {run.run_id} cannot be replayed ({why}), so it cannot be "
            "reproduced and is not evaluated (candidates made before A2 are gated too, "
            "operator decision 2026-12-18). Its record still reads in full.",
            candidate_id=candidate.candidate_id,
            run_id=run.run_id,
            reason=why,
            a2=is_a2(run),
        )
    queued = False
    if replay_id is None and settings.wsp_evaluate_queues_reproduction:
        replay_id = runs.create_replay(session, candidate.run_id, CALLER, settings).run_id
        queued = True
    if request_sha256 is not None:
        # 2026-12-28: a new evaluate starts the request over, whatever an earlier one recorded.
        session.merge(
            WspEvaluateRequest(
                candidate_id=candidate.candidate_id,
                request_sha256=request_sha256,
                requested_at=dt.datetime.now(dt.UTC),
                state="waiting",
                attempts=0,
                last_code=None,
                last_message=None,
                last_attempt_at=None,
                next_attempt_at=None,
            )
        )
    session.commit()
    raise refuse(
        "wsp_candidate_reproduction_pending",
        (
            "This candidate is evaluated once a replay of its run rebuilds it. "
            + (
                f"Replay {replay_id} is {'queued now' if queued else 'waiting'}; miForge "
                "evaluates the candidate itself when it completes (evaluates_when_reproduced): "
                "read the verdict then, do not call evaluate again."
                if replay_id is not None
                else "No replay is queued: queue one with forge_wsp_replay_run (run "
                f"{candidate.run_id}); miForge evaluates the candidate itself when it completes."
            )
        ),
        candidate_id=candidate.candidate_id,
        replay_run_id=replay_id,
        queued=queued,
        evaluates_when_reproduced=request_sha256 is not None,
    )
