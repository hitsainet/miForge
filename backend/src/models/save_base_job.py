"""``mf_save_base_jobs`` - one row per requested save of a base model (2026-12-25).

A **record table** on F12's metadata (ADR-004): the checkpoint a save writes is indexed from its
manifest, but whether a save is queued, running or failed - and why - lives nowhere else. Found
live 2026-12-25: two saves of one Hub revision were queued (a proxy timeout, then a retry), both
failed on the worker, and the UI said "Queued" forever because nothing recorded the outcome.

``dedupe_key`` names the source (kind, directory or repository, and the revision: the resolved
commit when the Hub answered one). At most one row per key is ``queued`` or ``running``; the
partial unique index is what makes two concurrent requests collapse into one, not a read first.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, CheckConstraint, DateTime, Index, String, Text, text
from sqlalchemy.orm import Mapped, mapped_column

from models.approval import F12Base

#: The lifecycle, in order. ``queued`` and ``running`` are the in-flight pair the dedupe covers.
SAVE_BASE_STATUSES = ("queued", "running", "succeeded", "failed")
IN_FLIGHT = ("queued", "running")
_IN_FLIGHT_SQL = "status IN ('queued', 'running')"


class SaveBaseJob(F12Base):
    """One save of a base model, from request to outcome."""

    __tablename__ = "mf_save_base_jobs"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    dedupe_key: Mapped[str] = mapped_column(String(64), nullable=False)
    source_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    #: What the request named (path saves: null), then the commit the Hub resolved it to.
    revision_requested: Mapped[str | None] = mapped_column(String(256), nullable=True)
    revision_resolved: Mapped[str | None] = mapped_column(String(256), nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    task_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    checkpoint: Mapped[str | None] = mapped_column(String(200), nullable=True)
    run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    already_saved: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')", name="status_known"
        ),
        Index(
            "uq_mf_save_base_jobs_in_flight",
            "dedupe_key",
            unique=True,
            sqlite_where=text(_IN_FLIGHT_SQL),
            postgresql_where=text(_IN_FLIGHT_SQL),
        ),
        Index("ix_mf_save_base_jobs_created_at", "created_at"),
    )
