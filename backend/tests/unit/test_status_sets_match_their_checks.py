"""Each closed status set in code is exactly what its table's CHECK constraint allows (train F-3).

A stored status can only be one the database accepts, so the CHECK is what a status set in code is
worth: an answer contract that types a status by the set in code (the M-2 finding on the
approval ``status``) is true only while the two agree. ``mf_approvals``, ``mf_wsp_runs`` and
``mf_chains`` render their CHECK from the tuple, so their declarations cannot drift; ``mf_runs``
writes its CHECK as a literal (``models/run.py``, and the migrations that rebuilt the table), so a
status added to ``RUN_STATUSES`` alone would be one no row could ever hold.

Two readings, because the database is built by the migrations, not by the declarations
(``test_db_migration.py``'s autogenerate comparison does not compare CHECK constraints):

- the declared metadata, read from the live ``Table`` objects, not the source;
- a database migrated to head (SQLite here, PostgreSQL under ``MIFORGE_TEST_DATABASE_URL``),
  read back by SQLAlchemy's inspector. The train F-3 review added it: a status added to
  ``RUN_STATUSES`` and to the model's CHECK, with no migration, passed the first reading while
  production's database would refuse it (control S9).

**The subsets (train F-4, F3R-1).** Two status subsets are written into the schema too, and a
subset that drifts from the code's tuple fails quietly rather than loudly:

- the ``…terminal_iff_finished`` CHECKs of ``mf_runs`` (a literal in ``models/run.py`` and its
  migrations) and ``mf_chains`` (rendered from ``CHAIN_TERMINAL``): a status made terminal in code
  alone is one whose finished row the database refuses, and one the CHECK alone calls terminal
  lets a live row carry a finish time;
- the ``WHERE`` of ``mf_wsp_runs``' two partial unique indexes (``ACTIVE_STATES``,
  ``HOLDING_STATES``, migration ``0038``): an index whose set differs from the scheduler's lets
  two runs hold one key or one worker, or refuses a dispatch the scheduler thought free.

Each is read from the declarations and from the migrated database, as above.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlalchemy as sa

from models.approval import APPROVAL_STATUSES, Approval
from models.run import RUN_STATUSES, TERMINAL_STATUSES, Run
from services.chains.tables import CHAIN_STATUSES, CHAIN_TERMINAL, CHAINS
from tests.support import db as support
from wsp.models import ACTIVE_STATES, HOLDING_STATES, WspRun
from wsp.models import RUN_STATUSES as WSP_RUN_STATUSES
from wsp.models import TERMINAL_STATUSES as WSP_TERMINAL_STATUSES

CASES = pytest.mark.parametrize(
    ("table", "values"),
    [
        (Run.__table__, RUN_STATUSES),  # type: ignore[attr-defined]
        (Approval.__table__, APPROVAL_STATUSES),  # type: ignore[attr-defined]
        (WspRun.__table__, WSP_RUN_STATUSES),  # type: ignore[attr-defined]
        (CHAINS, CHAIN_STATUSES),
    ],
    ids=["mf_runs", "mf_approvals", "mf_wsp_runs", "mf_chains"],
)


def _allowed(table: sa.Table, column: str) -> set[str]:
    """The values the table's ``<column> IN (...)`` CHECK names (exactly one such CHECK)."""
    found = []
    for constraint in table.constraints:
        if not isinstance(constraint, sa.CheckConstraint):
            continue
        text = str(constraint.sqltext)
        match = re.fullmatch(rf"\s*{column}\s+IN\s*\((.*)\)\s*", text, flags=re.S)
        if match:
            found.append(set(re.findall(r"'([^']*)'", match.group(1))))
    assert len(found) == 1, f"{table.name}: {len(found)} CHECKs of the form `{column} IN (...)`"
    return found[0]


@CASES
def test_the_status_set_in_code_is_the_check(table: sa.Table, values: tuple[str, ...]) -> None:
    assert _allowed(table, "status") == set(values)


@pytest.fixture(scope="module")
def migrated(tmp_path_factory: pytest.TempPathFactory) -> Iterator[sa.Engine]:
    engine = support.migrated_engine(Path(tmp_path_factory.mktemp("status-checks")))
    try:
        yield engine
    finally:
        engine.dispose()


@CASES
def test_the_migrated_database_allows_exactly_the_status_set(
    migrated: sa.Engine, table: sa.Table, values: tuple[str, ...]
) -> None:
    """The CHECK named ``…status_known`` in the migrated database names exactly the set. On
    PostgreSQL the inspector returns ``status = ANY (ARRAY['a'::character varying, …])``, and on
    SQLite the text as written; both quote each value, so the values are read the same way."""
    checks = sa.inspect(migrated).get_check_constraints(table.name)
    found = [c for c in checks if str(c.get("name") or "").endswith("status_known")]
    names = [c.get("name") for c in checks]
    assert len(found) == 1, f"{table.name}: {len(found)} `…status_known` CHECKs among {names}"
    assert set(re.findall(r"'([^']*)'", found[0]["sqltext"])) == set(values)


# ------------------------------------------------------------------ the subsets (train F-4, F3R-1)

TERMINAL_CASES = pytest.mark.parametrize(
    ("table", "values"),
    [
        (Run.__table__, TERMINAL_STATUSES),  # type: ignore[attr-defined]
        (CHAINS, CHAIN_TERMINAL),
    ],
    ids=["mf_runs", "mf_chains"],
)

#: ``mf_wsp_runs``' partial unique indexes and the status tuple each one's ``WHERE`` must name.
INDEX_CASES = pytest.mark.parametrize(
    ("index", "values"),
    [
        ("uq_mf_wsp_runs_one_active_key", ACTIVE_STATES),
        ("uq_mf_wsp_runs_one_per_worker", HOLDING_STATES),
    ],
    ids=["one_active_key", "one_per_worker"],
)


def _quoted(text: str) -> set[str]:
    return set(re.findall(r"'([^']*)'", text))


def _terminal_check(table: sa.Table) -> str:
    found = [
        str(c.sqltext)
        for c in table.constraints
        if isinstance(c, sa.CheckConstraint) and str(c.name or "").endswith("terminal_iff_finished")
    ]
    assert len(found) == 1, f"{table.name}: {len(found)} `…terminal_iff_finished` CHECKs"
    return found[0]


def test_the_subsets_are_subsets() -> None:
    """Each subset is a set of real statuses, and the WSP ones nest: active, then holding, then
    live (not terminal)."""
    assert set(TERMINAL_STATUSES) < set(RUN_STATUSES)
    assert set(CHAIN_TERMINAL) < set(CHAIN_STATUSES)
    assert set(WSP_TERMINAL_STATUSES) < set(WSP_RUN_STATUSES)
    assert set(ACTIVE_STATES) < set(HOLDING_STATES)
    assert set(HOLDING_STATES) <= set(WSP_RUN_STATUSES) - set(WSP_TERMINAL_STATUSES)


@TERMINAL_CASES
def test_the_terminal_set_in_code_is_the_check(table: sa.Table, values: tuple[str, ...]) -> None:
    text = _terminal_check(table)
    assert re.fullmatch(r"\s*\(status IN \(.*\)\)\s*=\s*\(finished_at IS NOT NULL\)\s*", text), text
    assert _quoted(text) == set(values)


@TERMINAL_CASES
def test_the_migrated_database_ends_exactly_the_terminal_set(
    migrated: sa.Engine, table: sa.Table, values: tuple[str, ...]
) -> None:
    checks = sa.inspect(migrated).get_check_constraints(table.name)
    found = [c for c in checks if str(c.get("name") or "").endswith("terminal_iff_finished")]
    names = [c.get("name") for c in checks]
    assert len(found) == 1, f"{table.name}: {len(found)} `…terminal_iff_finished` CHECKs in {names}"
    assert _quoted(found[0]["sqltext"]) == set(values)


@INDEX_CASES
def test_the_index_where_in_code_is_the_status_set(index: str, values: tuple[str, ...]) -> None:
    """Both dialects' ``WHERE`` of the declared index name exactly the tuple's statuses."""
    found = [i for i in WspRun.__table__.indexes if i.name == index]  # type: ignore[attr-defined]
    assert len(found) == 1, f"mf_wsp_runs declares {len(found)} indexes named {index}"
    for dialect in ("postgresql", "sqlite"):
        where = found[0].dialect_options[dialect]["where"]
        assert where is not None, f"{index}: no {dialect} WHERE"
        assert _quoted(str(where)) == set(values), (dialect, str(where))
        # The set is the STATUS column's (review of train F-4, F4R-7: the same strings on another
        # column passed both readings).
        assert re.fullmatch(
            r"status IN \(('[a-z_]+'(, )?)+\) AND \w+ IS NOT NULL", str(where)
        ), where


@INDEX_CASES
def test_the_migrated_index_where_is_the_status_set(
    migrated: sa.Engine, index: str, values: tuple[str, ...]
) -> None:
    """The index the migrations built, read back: PostgreSQL's ``WHERE`` reflects as
    ``(status)::text = ANY (ARRAY['pushing'::character varying, …])``, SQLite's as written."""
    dialect = migrated.dialect.name
    found = [i for i in sa.inspect(migrated).get_indexes("mf_wsp_runs") if i["name"] == index]
    assert len(found) == 1, f"the migrated mf_wsp_runs has {len(found)} indexes named {index}"
    assert found[0]["unique"]
    where = found[0].get("dialect_options", {}).get(f"{dialect}_where")
    assert where is not None, f"{index}: the {dialect} inspector read no WHERE"
    assert _quoted(str(where)) == set(values), str(where)
    assert re.match(r"\(*status\b", str(where)), f"{index}: the WHERE is not on status: {where}"
