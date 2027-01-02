"""The re-run list: stored results computed before the ENH-018 corrections (FR-028.29; FTDD §6).

**Only rows whose ``math_fix_version`` is null are candidates** (E1). Every writer of the five
labelled tables stamps :data:`core.thresholds.MATH_FIX_VERSION` (IC-5), so a row written after
feature 028 never appears here; the null filter is applied in SQL by every rule, on an indexed
column (migration ``0046``).

Each rule R1-R8 is one function that returns its hits; :func:`rerun_list` merges them per
artifact, counts them per rule (the acceptance evidence, BRD §7) and pages the result. The
rules **state what is not recorded rather than assume it**: T13 - the masking policy was a
process setting recorded nowhere, so R3 says "policy not recorded" and never assumes
``completion_only``.

Read-only: nothing here writes, and no rule changes a row it lists.
"""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import sqlalchemy as sa
from sqlalchemy.orm import Session

from core.errors import refuse
from core.thresholds import MATH_FIX_VERSION
from models.adapter import Adapter
from models.checkpoint import Checkpoint
from models.run import Run
from services.math_fix_label import computed_before_label
from training import runtypes
from training.acquisition.dtype_gate import declared_config_dtype
from training.runtypes.tables import MERGES
from wsp.models import WspVerdict

#: The artifact kinds the list covers, in the order the list is sorted.
KINDS: tuple[str, ...] = ("run", "checkpoint", "adapter", "merge", "verdict")

#: The eight rules, in order (FTDD §6).
RULES: tuple[str, ...] = ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8")

#: The four actions a rule can name.
ACTIONS: tuple[str, ...] = ("rerun", "review", "rescore", "none")

#: Half-precision dtypes as the weight files spell them (the dtype gate's spelling).
HALF_PRECISION: frozenset[str] = frozenset({"F16", "BF16"})

#: Run types that train every parameter (R1).
FULL_PARAMETER_RUN_TYPES: tuple[str, ...] = ("change", "create")

DEFAULT_LIMIT = 50
MAX_LIMIT = 500


@dataclass(frozen=True)
class Hit:
    """One rule's finding on one artifact."""

    kind: str
    id: str
    name: str
    rule: str
    finding_ids: tuple[str, ...]
    reason: str
    action: str


@dataclass
class _Item:
    kind: str
    id: str
    name: str
    rules: list[Hit] = field(default_factory=list)


# --------------------------------------------------------------------------- reading a definition


def _definition(row: Any) -> dict[str, Any]:
    resolved = row.definition_resolved
    if isinstance(resolved, dict):
        return resolved
    submitted = row.definition_submitted
    return submitted if isinstance(submitted, dict) else {}


def _block(definition: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = definition.get(key)
    return value if isinstance(value, dict) else {}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def acquired_half_precision(definition: Mapping[str, Any]) -> tuple[bool, str]:
    """Whether a run acquired its model in F16/BF16, and why the answer is what it is.

    ``load`` (a directory or the Hub) and ``attach`` pass the dtype gate, which admits only
    F16 and BF16 weights (``training/acquisition/dtype_gate.TRAINABLE_DTYPES``); ``create``
    builds from a config, so its declared dtype decides.
    """
    source = _block(definition, "model_source")
    mode = str(source.get("mode") or "load")
    if mode == "create":
        config = source.get("config")
        declared = declared_config_dtype(config) if isinstance(config, dict) else None
        if declared in HALF_PRECISION:
            return True, f"created with a declared {declared} dtype"
        return False, "created without a half-precision dtype"
    return True, f"acquired by '{mode}', which admits only F16/BF16 weights"


# --------------------------------------------------------------------------- the rules


def _null_runs(session: Session) -> list[Run]:
    query = sa.select(Run).where(Run.math_fix_version.is_(None)).order_by(Run.id)
    return list(session.execute(query).scalars())


def rule_r1(session: Session) -> list[Hit]:
    """R1 (N-01): checkpoints of change/create runs acquired in F16/BF16 - no FP32 masters."""
    query = (
        sa.select(Checkpoint, Run)
        .join(Run, Run.id == Checkpoint.run_id)
        .where(
            Checkpoint.math_fix_version.is_(None),
            Run.run_type.in_(FULL_PARAMETER_RUN_TYPES),
        )
        .order_by(Checkpoint.name)
    )
    hits = []
    for checkpoint, run in session.execute(query).all():
        half, why = acquired_half_precision(_definition(run))
        if half:
            hits.append(
                Hit(
                    "checkpoint",
                    checkpoint.name,
                    checkpoint.name,
                    "R1",
                    ("N-01",),
                    f"a {run.run_type} run {why}, trained with no FP32 master weights",
                    "rerun",
                )
            )
    return hits


def rule_r2(session: Session) -> list[Hit]:
    """R2 (N-02): runs whose recorded warmup or accumulation was never applied."""
    hits = []
    for run in _null_runs(session):
        config = _block(_definition(run), "run_configuration")
        warmup = _number(config.get("warmup_steps"))
        accumulation = _number(config.get("gradient_accumulation"))
        said = []
        if warmup is not None and warmup > 0:
            said.append(f"warmup_steps={int(warmup)}")
        if accumulation is not None and accumulation > 1:
            said.append(f"gradient_accumulation={int(accumulation)}")
        if said:
            hits.append(
                Hit(
                    "run",
                    run.id,
                    run.id,
                    "R2",
                    ("N-02",),
                    f"the record states {' and '.join(said)}, which was never applied",
                    "review",
                )
            )
    return hits


def _binds_messages(definition: Mapping[str, Any]) -> bool:
    parts: list[Any] = []
    for holder in (definition, _block(definition, "signal_source")):
        value = holder.get("parts")
        if isinstance(value, list):
            parts.extend(value)
    for part in parts:
        columns = part.get("columns") if isinstance(part, dict) else None
        if isinstance(columns, dict) and "messages" in columns:
            return True
    return False


def rule_r3(session: Session) -> list[Hit]:
    """R3 (E16): corpus runs that may have trained on ``messages`` rows.

    The parts' column semantics are read at run time and are not recorded on the run, so a
    corpus run that names no ``messages`` binding is still listed, saying so. **The masking
    policy was never recorded (T13)**: the reason says so and never assumes ``completion_only``.
    """
    hits = []
    for run in _null_runs(session):
        definition = _definition(run)
        if _block(definition, "signal_source").get("source") != "corpus":
            continue
        semantic = (
            "binds a messages column"
            if _binds_messages(definition)
            else "may read messages rows (the parts' semantics were not recorded on the run)"
        )
        hits.append(
            Hit(
                "run",
                run.id,
                run.id,
                "R3",
                ("E16",),
                f"a corpus run that {semantic}; masking policy not recorded",
                "rerun",
            )
        )
    return hits


def rule_r4(session: Session) -> list[Hit]:
    """R4 (N-09): adapter runs with dropout > 0 - their in-run scores ran with dropout on."""
    hits = []
    for run in _null_runs(session):
        if not runtypes.trains_adapter(run.run_type):
            continue
        dropout = _number(_block(_definition(run), "adapter").get("dropout"))
        if dropout is not None and dropout > 0:
            hits.append(
                Hit(
                    "run",
                    run.id,
                    run.id,
                    "R4",
                    ("N-09",),
                    f"adapter dropout {dropout:g} stayed on during in-run scoring",
                    "rescore",
                )
            )
    return hits


def rule_r5(session: Session) -> list[Hit]:
    """R5 (F-15): runs stopped by the retention floor on a point score with no interval."""
    query = (
        sa.select(Run)
        .where(Run.math_fix_version.is_(None), Run.stop_reason == "retention_floor")
        .order_by(Run.id)
    )
    return [
        Hit(
            "run",
            run.id,
            run.id,
            "R5",
            ("F-15",),
            "stopped by retention_floor on a point score with no interval",
            "review",
        )
        for run in session.execute(query).scalars()
    ]


def rule_r6(session: Session) -> list[Hit]:
    """R6 (F-10): WSP verdicts - their quoted false-regression rate was low. A label only."""
    query = (
        sa.select(WspVerdict)
        .where(WspVerdict.math_fix_version.is_(None))
        .order_by(WspVerdict.verdict_id)
    )
    return [
        Hit(
            "verdict",
            row.verdict_id,
            row.candidate_id,
            "R6",
            ("F-10",),
            "the verdict's quoted multiple-comparison error rate was understated",
            "none",
        )
        for row in session.execute(query).scalars()
    ]


def rule_r7(session: Session) -> list[Hit]:
    """R7 (N-10): merges onto an F16/BF16 base, which no recorded figure bounds."""
    query = (
        sa.select(MERGES, Run)
        .select_from(MERGES)
        .outerjoin(Checkpoint, Checkpoint.name == MERGES.c.base_checkpoint_name)
        .outerjoin(Run, Run.id == Checkpoint.run_id)
        .where(MERGES.c.math_fix_version.is_(None))
        .order_by(MERGES.c.id)
    )
    hits = []
    for row in session.execute(query).all():
        merge = row._mapping
        run = merge[Run]
        if run is None:
            half, why = True, "base dtype not recorded (its run is not indexed)"
        else:
            half, why = acquired_half_precision(_definition(run))
        if half:
            hits.append(
                Hit(
                    "merge",
                    str(merge["id"]),
                    f"{merge['adapter_name']} onto {merge['base_checkpoint_name']}",
                    "R7",
                    ("N-10",),
                    f"merged with no recorded parity bound; the base was {why}",
                    "review",
                )
            )
    return hits


def rule_r8(session: Session) -> list[Hit]:
    """R8 (F-17): adapters - their LoRA A init was not recorded. A label only."""
    query = sa.select(Adapter).where(Adapter.math_fix_version.is_(None)).order_by(Adapter.name)
    return [
        Hit(
            "adapter",
            row.name,
            row.name,
            "R8",
            ("F-17",),
            "the adapter's initialisation was not recorded",
            "none",
        )
        for row in session.execute(query).scalars()
    ]


#: rule -> its function. The list runs every entry; a rule missing here lists nothing.
RULE_FUNCTIONS: dict[str, Callable[[Session], list[Hit]]] = {
    "R1": rule_r1,
    "R2": rule_r2,
    "R3": rule_r3,
    "R4": rule_r4,
    "R5": rule_r5,
    "R6": rule_r6,
    "R7": rule_r7,
    "R8": rule_r8,
}


# --------------------------------------------------------------------------- the list


def _encode_cursor(kind: str, ident: str) -> str:
    raw = json.dumps([kind, ident], separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(cursor: str) -> tuple[int, str]:
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        kind, ident = json.loads(base64.urlsafe_b64decode(padded.encode()))
        return KINDS.index(kind), str(ident)
    except (ValueError, TypeError, binascii.Error) as exc:
        raise refuse(
            "rerun_cursor_invalid",
            "the cursor is not one this list issued; start again without one",
            cursor=cursor,
        ) from exc


def _merge(hits: Iterable[Hit]) -> list[_Item]:
    items: dict[tuple[str, str], _Item] = {}
    for hit in hits:
        item = items.setdefault((hit.kind, hit.id), _Item(hit.kind, hit.id, hit.name))
        item.rules.append(hit)
    return sorted(items.values(), key=lambda i: (KINDS.index(i.kind), i.id))


def rerun_list(
    session: Session,
    *,
    kind: str | None = None,
    limit: int = DEFAULT_LIMIT,
    cursor: str | None = None,
) -> dict[str, Any]:
    """``{items, next, counts, computed_before}``: one page of pre-028 artifacts and their rules.

    ``counts`` is per rule over the whole list (every kind), so the acceptance evidence does not
    depend on the page or the filter.
    """
    if kind is not None and kind not in KINDS:
        raise refuse(
            "rerun_kind_unknown",
            f"kind must be one of {', '.join(KINDS)}",
            kind=kind,
            kinds=list(KINDS),
        )
    limit = max(1, min(int(limit), MAX_LIMIT))
    hits = [hit for rule in RULES for hit in RULE_FUNCTIONS[rule](session)]
    counts = dict.fromkeys(RULES, 0)
    for hit in hits:
        counts[hit.rule] += 1
    items = _merge(hit for hit in hits if kind is None or hit.kind == kind)
    if cursor:
        after = _decode_cursor(cursor)
        items = [i for i in items if (KINDS.index(i.kind), i.id) > after]
    page = items[:limit]
    more = len(items) > limit
    return {
        "items": [
            {
                "kind": item.kind,
                "id": item.id,
                "name": item.name,
                "rules": [
                    {
                        "rule": hit.rule,
                        "finding_ids": list(hit.finding_ids),
                        "reason": hit.reason,
                        "action": hit.action,
                    }
                    for hit in sorted(item.rules, key=lambda h: RULES.index(h.rule))
                ],
                "computed_before": MATH_FIX_VERSION,
            }
            for item in page
        ],
        "next": _encode_cursor(page[-1].kind, page[-1].id) if more and page else None,
        "counts": counts,
        "computed_before": MATH_FIX_VERSION,
    }


__all__ = [
    "ACTIONS",
    "KINDS",
    "RULES",
    "RULE_FUNCTIONS",
    "Hit",
    "acquired_half_precision",
    "computed_before_label",
    "rerun_list",
]
