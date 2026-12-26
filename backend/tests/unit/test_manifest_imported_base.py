"""A saved base's manifest: step 0, no parent, no signal, no optimizer, no patch, no merge."""

from __future__ import annotations

from typing import Any

import pytest

from core.errors import Refusal
from services.checkpoints import manifest as m

IMPORTED = {
    "source_kind": "local_directory",
    "source": "/data/checkpoints/base",
    "revision": None,
    "source_weights_sha256": "b" * 64,
}
BASE: dict[str, Any] = {
    "run_id": "import-base-abc",
    "step": 0,
    "domain": None,
    "signal_source": None,
    "base_model": "local:/data/checkpoints/base@abc",
    "parent": None,
    "optimizer": None,
    "weights_sha256": "a" * 64,
}
TRAINED = {"signal_source": "corpus", "optimizer": {"name": "adamw", "state": "fresh"}}


def test_a_saved_base_is_written_with_its_source() -> None:
    doc = m.build(**BASE, imported_from=IMPORTED)
    assert doc["imported_from"] == IMPORTED
    assert doc["signal_source"] is None and doc["optimizer"] is None


def test_no_other_manifest_gains_the_key() -> None:
    doc = m.build(**{**BASE, **TRAINED})
    assert "imported_from" not in doc


@pytest.mark.parametrize(
    "over",
    [
        {"signal_source": "corpus"},
        {"optimizer": {"name": "adamw", "state": "fresh"}},
        {"parent": "m:r:step-1"},
        {"step": 1},
        {"merged_adapter": {"name": "a"}},
    ],
)
def test_a_saved_base_claiming_training_is_refused(over: dict[str, Any]) -> None:
    with pytest.raises(Refusal, match="checkpoint_manifest_invalid"):
        m.build(**{**BASE, **over}, imported_from=IMPORTED)


def test_a_null_signal_without_an_import_is_still_refused() -> None:
    with pytest.raises(Refusal):
        m.build(**BASE)
