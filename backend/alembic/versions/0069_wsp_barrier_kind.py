"""WSP barrier probe kind (feature 034-B, FR-034.20; ENH-019).

Revision ID: 0069_wsp_barrier_kind
Revises: 0068_wsp_mlp_kind
Create Date: 2026-12-28

``mf_wsp_bundles.bundle_kind``'s CHECK widens to admit ``barrier_probe``
(``wsp.models.BUNDLE_KINDS``), by ``0068_wsp_mlp_kind``'s procedure (itself ``0050``'s).
``artifact_kind`` stays ``probe`` and has no CHECK.
PostgreSQL swaps the CHECK in place; SQLite rebuilds
the table by ``0039``'s procedure for a table other tables reference
(``mf_wsp_runs.bundle_sha256``):
foreign keys off around the rebuild, ``foreign_key_check`` after, then on again.

**The downgrade refuses while any ``barrier_probe`` row exists**, naming the count: narrowing the
CHECK would otherwise fail mid-rebuild or, on SQLite, drop the rows' meaning.
"""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0069_wsp_barrier_kind"
down_revision: str | None = "0068_wsp_mlp_kind"
branch_labels: str | None = None
depends_on: str | None = None

OLD_KINDS = "bundle_kind IN ('linear_probe', 'sae', 'jlens_layers', 'jlens_watchlist', 'mlp_probe')"
NEW_KINDS = (
    "bundle_kind IN ('linear_probe', 'sae', 'jlens_layers', 'jlens_watchlist', 'mlp_probe', "
    "'barrier_probe')"
)
KIND_CHECK = "ck_mf_wsp_bundles_bundle_kind_known"
_JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def _mf_wsp_bundles(kinds: str) -> sa.Table:
    """``mf_wsp_bundles`` as ``0068`` left it: ``0028``'s table plus ``0067``'s
    ``parity_device`` (for ``copy_from``)."""
    return sa.Table(
        "mf_wsp_bundles",
        sa.MetaData(),
        sa.Column("bundle_sha256", sa.String(length=64), nullable=False),
        sa.Column("owner", sa.String(length=64), nullable=False),
        sa.Column("bundle_id", sa.String(length=64), nullable=False),
        sa.Column("bundle_kind", sa.String(length=16), nullable=False),
        sa.Column("artifact_kind", sa.String(length=16), nullable=False),
        sa.Column("artifact_id", sa.String(length=128), nullable=False),
        sa.Column("detector_digest", sa.String(length=64), nullable=True),
        sa.Column("model", sa.String(length=256), nullable=False),
        sa.Column("layer", sa.Integer(), nullable=False),
        sa.Column("sensitivity_value", sa.String(length=16), nullable=False),
        sa.Column("manifest", _JSON, nullable=False),
        sa.Column("bytes", sa.BigInteger(), nullable=False),
        sa.Column("import_status", sa.String(length=16), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("received_by", sa.String(length=64), nullable=False),
        sa.Column("import_failure", _JSON, nullable=True),
        sa.Column("parity_device", _JSON, nullable=True),
        sa.CheckConstraint(kinds, name=KIND_CHECK),
        sa.CheckConstraint(
            "import_status IN ('importing', 'imported', 'failed')",
            name="ck_mf_wsp_bundles_import_status_known",
        ),
        sa.CheckConstraint(
            "sensitivity_value IN ('sensitive', 'not_sensitive', 'unknown')",
            name="ck_mf_wsp_bundles_sensitivity_known",
        ),
        sa.PrimaryKeyConstraint("bundle_sha256", name="pk_mf_wsp_bundles"),
        sa.UniqueConstraint("owner", "bundle_id", name="uq_mf_wsp_bundles_owner_bundle_id"),
    )


def _pragma(name: str) -> Any:
    return op.get_bind().exec_driver_sql(f"PRAGMA {name}").scalar()


def _rebuild(table: sa.Table) -> None:
    """SQLite: ``0039_wsp_hosted._rebuild`` for ``mf_wsp_bundles`` (see its docstring)."""
    enforced = _pragma("foreign_keys")
    op.execute("PRAGMA foreign_keys = OFF")
    if _pragma("foreign_keys"):
        raise RuntimeError(
            "0069_wsp_barrier_kind cannot rebuild mf_wsp_bundles on SQLite inside a transaction "
            "that enforces foreign keys: PRAGMA foreign_keys = OFF did not take. Run the "
            "migration on its own connection."
        )
    with op.batch_alter_table("mf_wsp_bundles", copy_from=table, recreate="always"):
        pass
    broken = op.get_bind().exec_driver_sql("PRAGMA foreign_key_check").fetchall()
    if broken:
        raise RuntimeError(f"0069_wsp_barrier_kind left broken foreign keys: {broken[:5]}")
    if enforced:
        dbapi = op.get_bind().connection.dbapi_connection
        if dbapi is not None and dbapi.in_transaction:
            dbapi.commit()
        op.execute("PRAGMA foreign_keys = ON")
        if not _pragma("foreign_keys"):
            raise RuntimeError("0069_wsp_barrier_kind could not enforce foreign keys again")


def _set_kinds(kinds: str) -> None:
    if op.get_bind().dialect.name == "sqlite":
        _rebuild(_mf_wsp_bundles(kinds))
        return
    op.drop_constraint(op.f(KIND_CHECK), "mf_wsp_bundles", type_="check")
    op.create_check_constraint(op.f(KIND_CHECK), "mf_wsp_bundles", kinds)


def upgrade() -> None:
    _set_kinds(NEW_KINDS)


def downgrade() -> None:
    count = (
        op.get_bind()
        .execute(sa.text("SELECT count(*) FROM mf_wsp_bundles WHERE bundle_kind = 'barrier_probe'"))
        .scalar()
    )
    if count:
        raise RuntimeError(
            f"0069_wsp_barrier_kind cannot downgrade: {count} barrier probe bundle row(s) "
            "exist (bundle_kind barrier_probe). Remove them first."
        )
    _set_kinds(OLD_KINDS)
