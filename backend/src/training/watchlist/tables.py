"""``mf_watchlist_scores``: the cadenced and ad-hoc watchlist scores of a run  (027 PD-027-6).

Its own table rather than ``mf_scores``: a watchlist score is a lens-logit difference on an
unbounded scale, and ``mf_scores.score`` is bounded to [0, 1] by a CHECK that the retention
floor depends on (FTDD Q-T2). An index rebuilt from the run log's ``watchlist`` blocks by
``reindex`` (ADR-004), so the run log stays the record.

**Out-of-cadence rows are kept apart** by ``out_of_cadence``: an ad-hoc score
(``forge_evaluate_now``) is charted, marked, and never read by ``watchlist_limit``.

No prompt text is stored here or anywhere in the watchlist path (ADR-020): the sample is named
by its part, split, size and seed, and the rows hold numbers.
"""

from __future__ import annotations

import sqlalchemy as sa

from db.base import NAMING_CONVENTION

#: Feature 027's own metadata, off ``Base.metadata`` like every feature-local index table.
metadata = sa.MetaData(naming_convention=NAMING_CONVENTION)

WATCHLIST_SCORES = sa.Table(
    "mf_watchlist_scores",
    metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("run_id", sa.String(64), nullable=False),
    sa.Column("step", sa.Integer, nullable=False),
    sa.Column("concept_index", sa.Integer, nullable=False),
    sa.Column("concept", sa.Text, nullable=False),
    sa.Column("score", sa.Float, nullable=False),
    #: The scale sentence (ADR-012): every number names its scale.
    sa.Column("scale", sa.Text, nullable=False),
    sa.Column("n", sa.Integer, nullable=False),
    #: ``compare(lens identity, run's current identity) == "match"`` (FR-027.6); never derived
    #: from a digest.
    sa.Column("lens_fresh", sa.Boolean, nullable=False),
    #: ``match`` | ``stale`` | ``not_checked``: why ``lens_fresh`` is what it is.
    sa.Column("lens_check", sa.String(16), nullable=False),
    sa.Column("out_of_cadence", sa.Boolean, nullable=False, server_default=sa.false()),
    sa.Column("watchlist_sha256", sa.String(64), nullable=False),
    sa.Column("lens_sha256", sa.String(64), nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.CheckConstraint("step >= 0", name="step_non_negative"),
    sa.CheckConstraint("n >= 1", name="n_at_least_one"),
    sa.CheckConstraint("lens_check IN ('match', 'stale', 'not_checked')", name="lens_check_known"),
    sa.Index(
        "uq_mf_watchlist_scores_run_step_concept_cadence_at",
        "run_id",
        "step",
        "concept_index",
        "out_of_cadence",
        "created_at",
        unique=True,
    ),
    sa.Index("ix_mf_watchlist_scores_run_concept_step", "run_id", "concept_index", "step"),
)

#: An operator's ad-hoc watchlist score, asked for and not yet served (FR-027.9; 027 review R1 #3).
#: The API process never holds the run's weights, so ``forge_evaluate_now`` records the request
#: here and the worker's boundary consumes it, as F5's save request does (ADR-007: reach a running
#: job through the database). ``run_id`` is the key, so two requests before one boundary collapse
#: into one score; ``request_count`` keeps the fact that two were asked for.
WATCHLIST_SCORE_REQUESTS = sa.Table(
    "mf_watchlist_score_requests",
    metadata,
    sa.Column("run_id", sa.String(64), primary_key=True),
    sa.Column("requested_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("request_count", sa.Integer, nullable=False, server_default="1"),
    sa.CheckConstraint("request_count >= 1", name="request_count_positive"),
)

__all__ = ["WATCHLIST_SCORES", "WATCHLIST_SCORE_REQUESTS", "metadata"]
