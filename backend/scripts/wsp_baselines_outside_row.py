"""IC-10 (feature 034, FTASKS 4.1): list stored bundles whose ``baselines_available`` names a
baseline outside its kind's row (``wsp.models.KIND_SPECS[kind].baselines``).

``evaluate.build_request`` used to drop such a baseline silently; from 034-1 it refuses
``wsp_baseline_unknown``. Run this READ-ONLY query against a database before that push: none is
expected (the bundle schema's enum and the kind rows agree), and any bundle it lists is reported
to the operator, never deleted or rewritten.

    cd backend && PYTHONPATH=src python scripts/wsp_baselines_outside_row.py [DATABASE_URL]

The URL defaults to the configured ``database_url``. The transaction is ``READ ONLY`` and is
rolled back; nothing is written. Exit 0 with ``none`` when every bundle is inside its row, 1 with
one line per offending bundle otherwise.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from typing import Any

QUERY = (
    "SELECT bundle_sha256, bundle_id, bundle_kind, manifest -> 'baselines_available' "
    "FROM mf_wsp_bundles ORDER BY received_at"
)


def outside_row(rows: Iterable[tuple[str, str, str, Any]]) -> list[dict[str, Any]]:
    """``(bundle_sha256, bundle_id, bundle_kind, baselines_available)`` rows -> the offenders."""
    from wsp.models import KIND_SPECS

    found = []
    for sha, bundle_id, kind, listed in rows:
        values = json.loads(listed) if isinstance(listed, str) else (listed or [])
        spec = KIND_SPECS.get(kind)
        row = spec.baselines if spec is not None else ()
        extra = [v for v in values if v not in row]
        if extra:
            found.append(
                {
                    "bundle_sha256": sha,
                    "bundle_id": bundle_id,
                    "bundle_kind": kind,
                    "outside": extra,
                }
            )
    return found


def main(argv: list[str]) -> int:
    import sqlalchemy as sa

    from core.config import get_settings

    url = argv[1] if len(argv) > 1 else get_settings().database_url
    engine = sa.create_engine(url)
    try:
        with engine.connect() as conn:
            conn.execute(sa.text("SET TRANSACTION READ ONLY"))
            rows = [tuple(r) for r in conn.execute(sa.text(QUERY))]
            conn.rollback()
    finally:
        engine.dispose()
    found = outside_row(rows)  # type: ignore[arg-type]
    if not found:
        print(f"none ({len(rows)} bundles read)")
        return 0
    for one in found:
        print(json.dumps(one, sort_keys=True))
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
