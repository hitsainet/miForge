"""base_save (operator option A, 2026-12-25): an approval for saving a base model reads in words,
not as its raw action name."""

from __future__ import annotations

from services.result_language import ACTION_WORDS, summary_words


def test_base_save_has_its_own_words() -> None:
    assert ACTION_WORDS["base_save"] == "Save a base model as a checkpoint"
    words = summary_words("base_save", {"route": "POST /api/v1/checkpoints/save-base"})
    assert words.startswith("Save a base model as a checkpoint"), words
