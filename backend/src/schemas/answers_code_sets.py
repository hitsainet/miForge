"""The code sets the answer contract publishes as an ``enum`` (train CL; operator decision
CLASSIFIER-EVIDENCE-ROW, 2026-11-29; miServer FR-044.16's ``code set introduced`` row, which
FR-021.19 copies).

A field that was free may gain a set inside v1 only when the set is what miForge's own code can
send, and a test fails when the code's set grows without the contract. Three parts keep that true
(the design: miServer ``0xcc/reviews/train_cl_2026-11-29.md`` §2; the same form in every producer):

- **The declaration.** The model field renders its set and ``x-code-set: <name>`` from this
  registry through ``code_set(name)``; the values are never typed in by hand.
- **The writer** (``answers_contract.write``) refuses a body whose declarations
  ``contract_tools.code_set_problems`` finds unproven against ``registry()``.
- **The evidence test** (``tests/contract/test_answers_code_sets.py``) runs the same check on the
  committed file with each entry's authority READ LIVE: here, the ``mf_approvals`` status CHECK
  from the table metadata (and from a migrated database), and the result language's
  ``contract_status`` evaluated over that CHECK's whole domain.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import Field

from .contract_tools import CODE_SET

#: The kinds of authority the decision accepts as "what the code can send". ``format`` (the
#: operator's answer of 2026-11-29 to train CL's question 6): a minting function's id format, for
#: a ``pattern``, read by minting ids and matching them.
AUTHORITIES = ("Literal", "enum", "CHECK", "format")


@dataclass(frozen=True)
class CodeSet:
    """One published set: ``values`` is what the model renders; ``read()`` reads ``authority``
    live."""

    name: str
    values: tuple[Any, ...]
    authority: str
    read: Callable[[], frozenset[Any]]
    #: ``enum``; ``const`` or ``pattern`` hold their one value in ``values``.
    key: str = "enum"

    def constraint(self) -> dict[str, Any]:
        if self.key == "enum":
            return {"enum": list(self.values)}
        return {self.key: self.values[0]}


_IN = re.compile(r"^\s*\(?\s*(\w+)\s+IN\s*\((.*)\)\s*\)?\s*$", re.IGNORECASE | re.DOTALL)


def check_values(table: Any, constraint: str, column: str) -> frozenset[str]:
    """The quoted values of the CHECK named ``constraint`` on ``table`` (a SQLAlchemy ``Table``),
    which must read ``<column> IN ('a', 'b', ...)``. Anything else raises: a CHECK this cannot
    read proves nothing."""
    for c in table.constraints:
        if str(getattr(c, "name", None)) == constraint:
            text = str(getattr(c, "sqltext", ""))
            found = _IN.match(text)
            if not found or found.group(1) != column:
                raise ValueError(f"{table.name}.{constraint} is not `{column} IN (...)`: {text!r}")
            quoted = re.findall(r"'((?:[^']|'')*)'", found.group(2))
            return frozenset(v.replace("''", "'") for v in quoted)
    raise KeyError(f"{table.name} has no CHECK named {constraint!r}")


def _approval_statuses() -> frozenset[str]:
    from models.approval import Approval

    return check_values(Approval.__table__, "ck_mf_approvals_status_known", "status")


def _contract_statuses() -> frozenset[str]:
    """Every value ``contract_status`` can return: evaluated over the stored statuses the CHECK
    allows, each before and after its expiry."""
    from services.result_language import contract_status

    now = datetime(2026, 1, 1, tzinfo=UTC)
    out: set[str] = set()
    for stored in _approval_statuses():
        for expires in (now + timedelta(hours=1), now - timedelta(hours=1)):
            out.add(contract_status(stored, expires, now))
    return frozenset(out)


def minted_format(pattern: str, mint: Callable[[], str], samples: int = 64) -> frozenset[str]:
    """A ``format`` authority: ``pattern``, when every id ``mint`` makes matches it; otherwise the
    first id that does not, so the comparison with the published pattern fails."""
    compiled = re.compile(pattern)
    for _ in range(samples):
        made = mint()
        if not compiled.fullmatch(made):
            return frozenset({f"<minted {made!r}, not {pattern!r}>"})
    return frozenset({pattern})


def _minted_approval_ids() -> frozenset[str]:
    from models.approval import APPROVAL_ID_PATTERN
    from services import approval_service

    return minted_format(APPROVAL_ID_PATTERN, lambda: approval_service.new_id())


def _sets() -> dict[str, CodeSet]:
    from models.approval import APPROVAL_ID_PATTERN, APPROVAL_STATUSES
    from services.result_language import STATUS_MAP

    return {
        entry.name: entry
        for entry in (
            # The stored status ``as_payload`` sends (``services/approval_service.py``).
            CodeSet(
                "models.approval.APPROVAL_STATUSES",
                APPROVAL_STATUSES,
                "CHECK",
                _approval_statuses,
            ),
            # The suite approval object's status (``services/result_language.py``): the map's
            # values, and ``expired`` for an unswept pending row past its expiry.
            CodeSet(
                "services.result_language.contract_status",
                tuple(dict.fromkeys([*STATUS_MAP.values(), "expired"])),
                "CHECK",
                _contract_statuses,
            ),
            # Every approval id miForge sends is a row id ``approval_service.new_id`` minted (the
            # approval reads, the gate's 202, the suite approval object, a purge blocker's
            # waiting approval).
            CodeSet(
                "models.approval.APPROVAL_ID_PATTERN",
                (APPROVAL_ID_PATTERN,),
                "format",
                _minted_approval_ids,
                key="pattern",
            ),
        )
    }


#: name -> the set.
CODE_SETS: dict[str, CodeSet] = _sets()


def registry(sets: dict[str, CodeSet] | None = None) -> dict[str, dict[str, Any]]:
    """name -> the constraint the model renders (what ``code_set_problems`` checks against)."""
    return {
        name: entry.constraint() for name, entry in (CODE_SETS if sets is None else sets).items()
    }


def live_registry(sets: dict[str, CodeSet] | None = None) -> dict[str, dict[str, Any]]:
    """name -> the constraint as each authority reads it NOW (the evidence test's side)."""
    out: dict[str, dict[str, Any]] = {}
    for name, entry in (CODE_SETS if sets is None else sets).items():
        read = entry.read()
        if entry.key == "enum":
            out[name] = {"enum": sorted(read, key=repr)}
        else:
            out[name] = {entry.key: next(iter(read))}
    return out


def code_set(name: str, **kwargs: Any) -> Any:
    """A model field that publishes registry entry ``name`` as its set, declared beside it."""
    entry = CODE_SETS[name]
    extra = {**kwargs.pop("json_schema_extra", {}), **entry.constraint(), CODE_SET: name}
    return Field(json_schema_extra=extra, **kwargs)
