"""Shared fixtures for feature 026's fold tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.support import tiny_fold_models


@pytest.fixture()
def llama_dir(tmp_path: Path) -> Path:
    return tiny_fold_models.write(tmp_path / "llama", "llama")


@pytest.fixture()
def gemma_dir(tmp_path: Path) -> Path:
    return tiny_fold_models.write(tmp_path / "gemma2", "gemma2")


def stamp_manifest(directory: Path) -> dict:  # type: ignore[type-arg]
    """Make ``directory`` a miForge checkpoint: a valid manifest beside its weights."""
    from core.canonical import sha256_of_file, write_canonical
    from services.checkpoints import manifest

    doc = manifest.build(
        run_id="base-run",
        step=5,
        domain="networking",
        signal_source="corpus",
        base_model="tiny/llama",
        parent=None,
        optimizer={"name": "adamw", "state": "fresh"},
        weights_sha256=sha256_of_file(directory / "model.safetensors"),
        created_at="2026-12-18T00:00:00Z",
    )
    write_canonical(directory / "manifest.json", doc)
    return doc


@pytest.fixture()
def llama_base(llama_dir: Path) -> Path:
    stamp_manifest(llama_dir)
    return llama_dir
