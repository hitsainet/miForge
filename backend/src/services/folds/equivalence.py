"""The equivalence session (feature 026, FR-026.11 to .14; FTDD section 6.3; FTID section 3).

miForge never loads a model into the inference server nor activates a profile there (feature 011's
D52, ADR-022): the operator does each phase's action, and miForge **reads the server's J-Lens status
before scoring each phase** (:func:`clients.miserver.jlens_status`, the one status read) and refuses
``fold_phase_state_mismatch`` unless the resident identity and the active profiles are the phase's.
Nothing is scored on a refusal.

Phases, in order (:data:`PHASES`); ``floor`` is posted twice, the operator reloading the base
between, and the second scoring needs the reload proven by :data:`RELOAD_FIELD` (miServer's
``served_identity.loaded_at``, answers r26) moved past the first reading and the fold's write time:

=================== ====================== =========================
phase               resident weights       active J-Lens profiles
=================== ====================== =========================
``floor`` (x2)      the base               none
``reference``       the base               exactly the fold's profile
``candidate``       the fold               none
``candidate_control`` the folded control   none
``non_vacuity``     the base               none (reuses the floor's first scoring)
=================== ====================== =========================

A phase posted before its predecessors, or again after it was scored, is refused
``fold_phase_out_of_order``. The prompt set is fixed by the first ``floor`` call (its
``dataset_version_id`` and prompts) and every later phase scores exactly it.

The last phase concludes: :func:`services.folds.report.conclude` builds the report,
``fold_report.json`` is written in the fold's run directory (beside ``fold.json``; the checkpoint's
own file set is an allow-list, ``checkpoints.writer.ALLOWED_FILES``), and the fold's row moves
``unproven -> proven | failed`` with the report's SHA-256. The control stays ``unproven``: it is
never handed on (:mod:`services.folds.guard`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import sqlalchemy as sa

from core.errors import refuse
from services.folds import report as report_module
from services.folds.report import PromptScore
from training.runtypes.tables import FOLD_PHASE_CLAIMS, FOLDS

PHASES: tuple[str, ...] = ("floor", "reference", "candidate", "candidate_control", "non_vacuity")
#: The floor is scored twice, a reload between.
FLOOR_SCORINGS = 2
#: The reload proof read from the status's ``served_identity`` (FTDD 6.3: the load time, miServer
#: answers r26). Absent or unmoved, the floor's second scoring refuses naming it.
RELOAD_FIELD = "loaded_at"
SESSION_NAME = "equivalence_session.json"
REPORT_NAME = "fold_report.json"
#: The decode length of the greedy check.
GREEDY_TOKENS = 16
#: Scoring precision (the F11 method).
PRECISION = "float32"

MISMATCH = "fold_phase_state_mismatch"
OUT_OF_ORDER = "fold_phase_out_of_order"
PROMPTS_MISSING = "fold_phase_prompts_missing"


@dataclass(frozen=True)
class Prompt:
    text: str
    token_ids: tuple[int, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"text": self.text, "token_ids": list(self.token_ids)}


class Scorer(Protocol):
    def score(self, prompts: Sequence[Prompt]) -> list[PromptScore]: ...


@dataclass(frozen=True)
class RequiredState:
    weights_sha256: str
    profiles: frozenset[str]
    what: str


# ------------------------------------------------------------------------------- seams


def read_status() -> dict[str, Any] | None:
    """The inference server's J-Lens status (a module-level name: tests script this one seam)."""
    from clients import miserver

    return miserver.jlens_status()


class ProviderScorer:
    """Production scoring: next-token log-probabilities in float32 and a greedy decode, both
    through ``providers.openai_compatible`` against the configured inference server."""

    def __init__(self, provider: Any) -> None:
        self._provider = provider

    def score(self, prompts: Sequence[Prompt]) -> list[PromptScore]:
        from providers.base import GenerationParams

        params = GenerationParams(max_tokens=GREEDY_TOKENS, temperature=0.0)
        out = []
        for prompt in prompts:
            logprobs = self._provider.next_token_logprobs(
                prompt.text, list(prompt.token_ids), precision=PRECISION
            )
            greedy = self._provider.generate([prompt.text], params)[0].text
            out.append(PromptScore(logprobs=logprobs, greedy=greedy))
        return out


def make_scorer(status: Mapping[str, Any]) -> Scorer:
    """The production scorer for the served model (a module-level name: tests replace it)."""
    from clients import miserver
    from providers.openai_compatible import OpenAICompatibleProvider

    url = miserver.base_url()
    if url is None:
        raise refuse(
            miserver.NOT_CONFIGURED,
            "The inference server is not configured (MISERVER_BASE_URL); an equivalence phase "
            "scores through it.",
            service=miserver.SERVICE,
        )
    identity = status.get("served_identity") or {}
    model = str(identity.get("repo_id") or "served")
    return ProviderScorer(
        OpenAICompatibleProvider(
            base_url=url, model=model, connect_timeout_s=10.0, read_timeout_s=120.0
        )
    )


# ------------------------------------------------------------------------------- state


def _fold_rows(session: Any, fold_id: str) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    row = session.execute(sa.select(FOLDS).where(FOLDS.c.id == fold_id)).first()
    if row is None:
        raise refuse("fold_not_found", f"No fold {fold_id!r} is recorded.", fold_id=fold_id)
    fold = row._mapping
    if fold["role"] != "fold" or fold["outcome"] != "written":
        raise refuse(
            "fold_not_found",
            f"{fold_id!r} is not a written fold (role {fold['role']}, outcome "
            f"{fold['outcome']}); only a written fold has an equivalence session.",
            fold_id=fold_id,
        )
    control = session.execute(sa.select(FOLDS).where(FOLDS.c.control_of == fold_id)).first()
    if control is None or control._mapping["outcome"] != "written":
        raise refuse(
            "fold_control_missing",
            f"Fold {fold_id!r} has no written control; the session scores both.",
            fold_id=fold_id,
        )
    return fold, control._mapping


def _weights_of(row: Mapping[str, Any], *, root: Path | None) -> str:
    """The written checkpoint's ``weights_sha256``, from its own manifest (ADR-004: the manifest
    is authoritative; the task publishes a fold at ``<fold_id>/step-0``)."""
    from services.checkpoints import manifest
    from services.checkpoints.paths import checkpoint_dir

    return str(manifest.read(checkpoint_dir(str(row["id"]), 0, root=root))["weights_sha256"])


def required_state(
    fold: Mapping[str, Any],
    control: Mapping[str, Any],
    phase: str,
    *,
    root: Path | None = None,
) -> RequiredState:
    """The resident weights and the active profile set ``phase`` needs (FTDD 6.3)."""
    base = str(fold["base_weights_sha256"])
    if phase in ("floor", "non_vacuity"):
        return RequiredState(base, frozenset(), "the base resident, no profile active")
    if phase == "reference":
        return RequiredState(
            base,
            frozenset({str(fold["profile_id"])}),
            "the base resident, exactly the fold's profile active",
        )
    if phase == "candidate":
        return RequiredState(
            _weights_of(fold, root=root),
            frozenset(),
            "the fold resident, no profile active",
        )
    return RequiredState(
        _weights_of(control, root=root),
        frozenset(),
        "the folded control resident, no profile active",
    )


def check_state(
    phase: str, required: RequiredState, status: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Refuse :data:`MISMATCH` unless ``status`` is the phase's state; returns what was read."""
    if status is None:
        raise refuse(
            MISMATCH,
            f"Phase {phase!r} needs {required.what}, and the inference server is not configured, "
            "so its state cannot be read. Nothing was scored.",
            phase=phase,
        )
    identity = status.get("served_identity") or {}
    served = identity.get("weights_sha256") if isinstance(identity, Mapping) else None
    active = frozenset(
        str(p.get("profile_id")) for p in status.get("profiles") or () if p.get("active")
    )
    commits = identity.get("commits_since_load") if isinstance(identity, Mapping) else None
    found = {
        "weights_sha256": served,
        "active_profiles": sorted(active),
        "commits_since_load": commits,
        "reload_marker": identity.get(RELOAD_FIELD) if isinstance(identity, Mapping) else None,
    }
    wrong = []
    if served != required.weights_sha256:
        wrong.append("resident weights")
    if active != required.profiles:
        wrong.append("active profiles")
    if commits not in (None, 0):
        wrong.append("weights changed since load")
    if wrong:
        raise refuse(
            MISMATCH,
            f"Phase {phase!r} needs {required.what}; the server's state differs "
            f"({', '.join(wrong)}). Do the phase's action in the inference server, then run the "
            "phase again. Nothing was scored.",
            phase=phase,
            expected={
                "weights_sha256": required.weights_sha256,
                "active_profiles": sorted(required.profiles),
            },
            found=found,
        )
    return found


# ------------------------------------------------------------------------------- session file


def _run_dir(fold_id: str, root: Path | None) -> Path:
    from services.checkpoints.paths import run_dir

    return run_dir(fold_id, root=root)


def load_session(fold_id: str, *, root: Path | None = None) -> dict[str, Any]:
    path = _run_dir(fold_id, root) / SESSION_NAME
    if not path.is_file():
        return {"fold_id": fold_id, "phases": {}, "floor": []}
    return dict(json.loads(path.read_text("utf-8")))


def _save_session(fold_id: str, data: Mapping[str, Any], *, root: Path | None) -> None:
    from core.canonical import write_canonical

    write_canonical(_run_dir(fold_id, root) / SESSION_NAME, dict(data))


def _digest(scores: Sequence[PromptScore]) -> str:
    from core.canonical import canonical_bytes

    return hashlib.sha256(canonical_bytes([s.as_dict() for s in scores])).hexdigest()


def _scores(raw: Sequence[Mapping[str, Any]]) -> list[PromptScore]:
    return [PromptScore.from_dict(s) for s in raw]


def phase_states(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each phase's state for the read route: ``done`` or ``pending``, floor scorings counted."""
    out = []
    for phase in PHASES:
        if phase == "floor":
            count = len(data.get("floor") or ())
            out.append(
                {
                    "phase": phase,
                    "state": "done" if count >= FLOOR_SCORINGS else "pending",
                    "scorings": count,
                }
            )
        else:
            done = phase in (data.get("phases") or {})
            out.append(
                {
                    "phase": phase,
                    "state": "done" if done else "pending",
                    "scorings": 1 if done else 0,
                }
            )
    return out


def _check_order(phase: str, data: Mapping[str, Any]) -> None:
    if phase not in PHASES:
        raise refuse(
            OUT_OF_ORDER,
            f"{phase!r} is not a phase; the phases are {list(PHASES)}.",
            phase=phase,
            phases=list(PHASES),
        )
    states = {s["phase"]: s["state"] for s in phase_states(data)}
    if states[phase] == "done" or data.get("verdict"):
        raise refuse(
            OUT_OF_ORDER,
            f"Phase {phase!r} is already scored; a session is walked once (a new session on a "
            "failed fold is a new fold).",
            phase=phase,
        )
    for earlier in PHASES[: PHASES.index(phase)]:
        if states[earlier] != "done":
            raise refuse(
                OUT_OF_ORDER,
                f"Phase {phase!r} comes after {earlier!r}, which is not scored yet.",
                phase=phase,
                pending=earlier,
            )


def _prompts(body: Mapping[str, Any] | None, data: Mapping[str, Any]) -> list[Prompt]:
    if data.get("prompts"):
        return [Prompt(p["text"], tuple(p["token_ids"])) for p in data["prompts"]]
    raw = (body or {}).get("prompts")
    if not raw:
        raise refuse(
            PROMPTS_MISSING,
            "The first floor scoring fixes the session's prompt set: send the minimal pairs "
            "(each a prompt text and its compared token ids) and their dataset version id.",
        )
    return [Prompt(str(p["text"]), tuple(int(t) for t in p["token_ids"])) for p in raw]


# ------------------------------------------------------------------------------- the reload


def _instant(value: Any) -> datetime | None:
    """A UTC ISO 8601 time (miServer writes ``...Z``), or ``None`` for anything else."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return _aware(parsed)


def _written_at(row: Mapping[str, Any], *, root: Path | None) -> str:
    """When the fold was written: its manifest's ``created_at`` (ADR-004)."""
    from services.checkpoints import manifest
    from services.checkpoints.paths import checkpoint_dir

    return str(manifest.read(checkpoint_dir(str(row["id"]), 0, root=root))["created_at"])


def _require_reload(
    fold: Mapping[str, Any],
    first: Mapping[str, Any],
    found: Mapping[str, Any],
    *,
    phase: str,
    root: Path | None,
) -> None:
    """The floor's second scoring needs the base reloaded since the first (FTDD 6.3).

    miServer publishes ``served_identity.loaded_at`` (answers r26): the UTC time the served
    weights were loaded. A reload is proven when the second reading is a time past both the first
    reading and the fold's write time; a missing, unparseable or unmoved time refuses
    :data:`MISMATCH` naming the field, before anything is scored."""
    field = f"served_identity.{RELOAD_FIELD}"
    before_raw, after_raw = first.get("reload_marker"), found.get("reload_marker")
    before, after = _instant(before_raw), _instant(after_raw)
    written_raw = _written_at(fold, root=root)
    written = _instant(written_raw)
    if before is None or after is None:
        why = "is not reported as a UTC time"
    elif written is None:
        why = "cannot be compared: the fold's manifest records no write time"
    elif after <= before:
        why = "has not moved since the first scoring"
    elif after <= written:
        why = "is not past the fold's write time"
    else:
        return
    raise refuse(
        MISMATCH,
        f"The floor's second scoring needs the base reloaded since the first, proven by the "
        f"server's {field}; it {why}. Reload the base in the inference server, then run the "
        "phase again. Nothing was scored.",
        phase=phase,
        missing_field=field,
        first=before_raw,
        found=dict(found),
        written_at=written_raw,
    )


# ------------------------------------------------------------------------------- the claim

#: A claim older than this, on a phase the session file does not record, was left by a request
#: that died mid-scoring (a pod rollout); the next post takes it over instead of being refused
#: forever. A phase scores through miServer in minutes, so this is far past any live claim.
CLAIM_STALE_AFTER = timedelta(hours=2)


def _aware(value: datetime) -> datetime:
    # SQLite hands back a naive datetime for a timezone-aware column; it was written as UTC.
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _claim(session: Any, fold_id: str, phase: str, scoring: int, *, takeover: bool = True) -> None:
    """Insert and commit this scoring's claim (review 2, finding 9), or refuse.

    The primary key ``(fold_id, phase, scoring)`` is the guard: of two concurrent posts that both
    read the session before either saved it, exactly one insert commits; the other breaks the key
    and is refused here, before it reads the server or scores anything."""
    from sqlalchemy.exc import IntegrityError

    from workers.run_record import utcnow

    key = (
        (FOLD_PHASE_CLAIMS.c.fold_id == fold_id)
        & (FOLD_PHASE_CLAIMS.c.phase == phase)
        & (FOLD_PHASE_CLAIMS.c.scoring == scoring)
    )
    try:
        session.execute(
            sa.insert(FOLD_PHASE_CLAIMS).values(
                fold_id=fold_id, phase=phase, scoring=scoring, claimed_at=utcnow()
            )
        )
        session.commit()
        return
    except IntegrityError:
        session.rollback()
    held = session.execute(sa.select(FOLD_PHASE_CLAIMS.c.claimed_at).where(key)).scalar()
    if takeover and held is not None and _aware(held) < utcnow() - CLAIM_STALE_AFTER:
        session.execute(sa.delete(FOLD_PHASE_CLAIMS).where(key))
        session.commit()
        _claim(session, fold_id, phase, scoring, takeover=False)
        return
    raise refuse(
        OUT_OF_ORDER,
        f"Phase {phase!r} (scoring {scoring}) is being scored by another request; a phase is "
        "scored once. Read the fold (GET /folds/{fold_id}) and post the next pending phase.",
        phase=phase,
        scoring=scoring,
        in_progress=True,
    )


def _release(session: Any, fold_id: str, phase: str, scoring: int) -> None:
    """Drop a claim whose phase failed, so the phase can be posted again."""
    session.rollback()
    session.execute(
        sa.delete(FOLD_PHASE_CLAIMS).where(
            (FOLD_PHASE_CLAIMS.c.fold_id == fold_id)
            & (FOLD_PHASE_CLAIMS.c.phase == phase)
            & (FOLD_PHASE_CLAIMS.c.scoring == scoring)
        )
    )
    session.commit()


# ------------------------------------------------------------------------------- the phase


def run_phase(
    session: Any,
    fold_id: str,
    phase: str,
    body: Mapping[str, Any] | None = None,
    *,
    root: Path | None = None,
    status_reader: Callable[[], dict[str, Any] | None] | None = None,
    scorer_factory: Callable[[Mapping[str, Any]], Scorer] | None = None,
) -> dict[str, Any]:
    """Read the server's state, refuse or score ``phase``, and conclude after the last phase."""
    fold, control = _fold_rows(session, fold_id)
    data = load_session(fold_id, root=root)
    _check_order(phase, data)
    prompts = _prompts(body, data)
    scoring = len(data.get("floor") or ()) if phase == "floor" else 0
    _claim(session, fold_id, phase, scoring)
    try:
        return _scored_phase(
            session,
            fold_id,
            phase,
            body,
            fold=fold,
            control=control,
            data=data,
            prompts=prompts,
            root=root,
            status_reader=status_reader,
            scorer_factory=scorer_factory,
        )
    except BaseException:
        _release(session, fold_id, phase, scoring)
        raise


def _scored_phase(
    session: Any,
    fold_id: str,
    phase: str,
    body: Mapping[str, Any] | None,
    *,
    fold: Mapping[str, Any],
    control: Mapping[str, Any],
    data: dict[str, Any],
    prompts: list[Prompt],
    root: Path | None,
    status_reader: Callable[[], dict[str, Any] | None] | None,
    scorer_factory: Callable[[Mapping[str, Any]], Scorer] | None,
) -> dict[str, Any]:
    required = required_state(fold, control, phase, root=root)
    # The state read comes before any scoring (M9): a refusal here has scored nothing.
    status = (status_reader or read_status)()
    found = check_state(phase, required, status)
    record: dict[str, Any] = {"phase": phase, "state_read": found}

    if phase == "floor" and data.get("floor"):
        _require_reload(fold, data["floor"][0]["state_read"], found, phase=phase, root=root)

    if phase == "non_vacuity":
        # FR-026.11: the base with no profile; the floor's first scoring is reused, its state
        # having just been read to match.
        scores = _scores(data["floor"][0]["scores"])
        record["reused"] = "floor[0]"
    else:
        scorer = (scorer_factory or make_scorer)(status or {})
        scores = scorer.score(prompts)
        if len(scores) != len(prompts):
            raise refuse(MISMATCH, "the scorer answered a different number of prompts", phase=phase)
    record["scores"] = [s.as_dict() for s in scores]
    record["scores_sha256"] = _digest(scores)

    if not data.get("prompts"):
        data["prompts"] = [p.as_dict() for p in prompts]
        data["dataset_version_id"] = (body or {}).get("dataset_version_id")
    if phase == "floor":
        data.setdefault("floor", []).append(record)
    else:
        data.setdefault("phases", {})[phase] = record

    answer: dict[str, Any] = {
        "fold_id": fold_id,
        "phase": phase,
        "state_read": found,
        "scores_sha256": record["scores_sha256"],
        "prompts": len(prompts),
        "report": None,
    }
    if phase == PHASES[-1]:
        concluded = conclude(session, fold_id, data, root=root)
        data["verdict"] = concluded["verdict"]
        answer["report"] = concluded
    _save_session(fold_id, data, root=root)
    answer["phases"] = phase_states(data)
    answer["equivalence"] = data.get("verdict") or "unproven"
    return answer


def conclude(
    session: Any, fold_id: str, data: Mapping[str, Any], *, root: Path | None = None
) -> dict[str, Any]:
    """Build the report from every phase, write ``fold_report.json``, and publish the verdict."""
    from core.canonical import write_canonical
    from workers.run_record import utcnow

    floor_a, floor_b = data["floor"][0], data["floor"][1]
    phases = data["phases"]
    floor = report_module.Floor.measure(
        _scores(floor_a["scores"]),
        _scores(floor_b["scores"]),
        digests=(floor_a["scores_sha256"], floor_b["scores_sha256"]),
    )
    built = report_module.conclude(
        floor=floor,
        control=_scores(phases["candidate_control"]["scores"]),
        base=_scores(phases["non_vacuity"]["scores"]),
        reference=_scores(phases["reference"]["scores"]),
        candidate=_scores(phases["candidate"]["scores"]),
        phases=[
            {
                "phase": "floor",
                "state_read": floor_a["state_read"],
                "scores_sha256": floor_a["scores_sha256"],
            },
            {
                "phase": "floor",
                "state_read": floor_b["state_read"],
                "scores_sha256": floor_b["scores_sha256"],
            },
            *(
                {
                    "phase": p,
                    "state_read": phases[p]["state_read"],
                    "scores_sha256": phases[p]["scores_sha256"],
                }
                for p in PHASES[1:]
            ),
        ],
        dataset_version_id=data.get("dataset_version_id"),
    )
    document = {"fold_id": fold_id, **built.as_dict()}
    digest = write_canonical(_run_dir(fold_id, root) / REPORT_NAME, document)
    session.execute(
        sa.update(FOLDS)
        .where(FOLDS.c.id == fold_id)
        .values(equivalence=built.verdict, report_sha256=digest, updated_at=utcnow())
    )
    session.commit()
    return {**document, "report_sha256": digest}


def read_report(fold_id: str, *, root: Path | None = None) -> dict[str, Any] | None:
    path = _run_dir(fold_id, root) / REPORT_NAME
    if not path.is_file():
        return None
    return dict(json.loads(path.read_text("utf-8")))


__all__ = [
    "PHASES",
    "REPORT_NAME",
    "check_state",
    "conclude",
    "load_session",
    "phase_states",
    "read_report",
    "required_state",
    "run_phase",
]
