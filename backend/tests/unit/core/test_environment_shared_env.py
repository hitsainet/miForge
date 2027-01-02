"""Debt 6 (HANDOFF_2026-12-13): miForge and miWorkbench in one ``.env``.

Both read ``ENVIRONMENT``; miWorkbench's words (development/production/test) refused miForge's
start. ``MIFORGE_ENVIRONMENT`` wins, the plain name is the fallback, and the sibling's words map.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.config import Settings


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    for name in ("ENVIRONMENT", "MIFORGE_ENVIRONMENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # no stray .env


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("development", "dev"),
        ("production", "prod"),
        ("test", "ci"),
        ("dev", "dev"),
        ("prod", "prod"),
    ],
)
def test_a_shared_environment_value_does_not_refuse_the_start(monkeypatch, value, expected):
    monkeypatch.setenv("ENVIRONMENT", value)
    assert Settings().environment == expected


def test_the_prefixed_name_outranks_the_shared_one(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("MIFORGE_ENVIRONMENT", "ci")
    assert Settings().environment == "ci"


def test_a_shared_dotenv_file_works(tmp_path):
    (tmp_path / ".env").write_text("ENVIRONMENT=test\nMIFORGE_ENVIRONMENT=prod\n")
    assert Settings().environment == "prod"
    (tmp_path / ".env").write_text("ENVIRONMENT=development\n")
    assert Settings().environment == "dev"


def test_the_field_name_still_initialises_and_unknown_words_refuse():
    assert Settings(environment="ci").environment == "ci"
    with pytest.raises(ValidationError):
        Settings(environment="staging")
