"""A watchlist's prompt sample read from a real external part  (2026-12-23).

``llama-adapter-027-7-2`` validated clean and refused ``evaluation_set_unresolvable`` at run
start: ``watchlist_run.sample_prompts`` handed ``load_slot`` a slot of ``local_path`` alone, and
``load_slot`` records a set's identity (contract reference or external provenance) and refuses
a slot with neither. Every earlier test stubbed ``sample_prompts``, so none ever ran it. This
one imports an external part as miForge does and calls the real reader.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from core.config import reset_settings
from packs.settings import reset_pack_settings
from schemas.run_definition import WatchlistSample
from services import watchlist_run
from tests.support import pack_fixtures as fx
from tests.support.db import migrated_engine, session_for


@pytest.fixture
def part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("PACKS_ROOT", str(tmp_path / "packs"))
    monkeypatch.setenv("PARTS_ROOT", str(tmp_path / "parts"))
    monkeypatch.delenv("MIDATAWORKS_BASE_URL", raising=False)
    reset_pack_settings()
    reset_settings()
    engine = migrated_engine(tmp_path / "db")
    with session_for(engine) as session:
        part_id, _prov = fx.import_external_part(
            session,
            parts_root=tmp_path / "parts",
            export_root=tmp_path / "export",
            origin="/data/operator/test_set.jsonl",
            content_sha256="5" * 64,
            set_kind="test_set",
        )
        session.commit()
    yield engine, part_id
    engine.dispose()
    reset_pack_settings()
    reset_settings()


def test_an_external_part_is_read_as_the_watchlist_sample(part: Any) -> None:
    engine, part_id = part
    with session_for(engine) as session:
        prompts = watchlist_run.sample_prompts(
            session, WatchlistSample(part_id=part_id, size=1, seed=7)
        )
    assert prompts and all(isinstance(p, str) and p for p in prompts)
