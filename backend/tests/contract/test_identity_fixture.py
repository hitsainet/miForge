"""The committed weights-identity fixture is whole and conforming  (024 FR-024.13; M17).

``docs/schemas/examples/weights-identity/`` is published (the public mirror keeps
``docs/schemas/``) and read by miWorkbench's and miServer's stale-lens tests by relative path.
Its two manifests validate against miForge's own manifest schemas through miForge's own readers,
and every file's SHA-256 equals the one its README records - so a sibling reading these bytes
reads exactly what was written once by ``backend/scripts/write_weights_identity_fixture.py``.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from core.errors import Refusal

FIXTURE = Path(__file__).resolve().parents[3] / "docs/schemas/examples/weights-identity"
ROW = re.compile(r"^\| `(?P<path>[^`]+)` \| `(?P<sha>[0-9a-f]{64})` \|$")


def _recorded() -> dict[str, str]:
    text = (FIXTURE / "README.md").read_text("utf-8")
    rows = {m["path"]: m["sha"] for line in text.splitlines() if (m := ROW.match(line))}
    assert rows, "the fixture README records no SHA-256 rows"
    return rows


def test_both_manifests_validate_through_miforges_readers() -> None:
    """M17: delete ``checkpoint/manifest.json`` and this goes red."""
    from services.checkpoints import manifest as manifest_module
    from training.runtypes.adapters import load as adapter_load

    checkpoint = manifest_module.read(FIXTURE / "checkpoint")
    adapter = adapter_load.load_manifest(FIXTURE / "adapter" / "adapter_manifest.json")
    assert checkpoint["kind"] == "miforge.checkpoint-manifest"
    assert adapter["kind"] == "miforge.adapter-manifest"
    # The adapter is bound to the base the checkpoint was trained from.
    assert adapter["base"]["name"] == checkpoint["base_model"]


def test_every_file_is_recorded_and_its_sha256_matches() -> None:
    recorded = _recorded()
    on_disk = {
        str(p.relative_to(FIXTURE)): p
        for p in FIXTURE.rglob("*")
        if p.is_file() and p != FIXTURE / "README.md"
    }
    assert set(recorded) == set(on_disk), "the README and the files on disk name different sets"
    for path, digest in recorded.items():
        actual = hashlib.sha256(on_disk[path].read_bytes()).hexdigest()
        assert actual == digest, f"{path}: {actual} != README's {digest}"


def test_the_weights_hashes_are_the_files_on_disk() -> None:
    """The manifests' ``weights_sha256`` describe the committed safetensors bytes."""
    from services.checkpoints import manifest as manifest_module
    from services.checkpoints.writer import verify_weights

    doc = manifest_module.read(FIXTURE / "checkpoint")
    assert verify_weights(FIXTURE / "checkpoint", doc["weights_sha256"]) == doc["weights_sha256"]


def test_the_checkpoint_differs_from_its_base() -> None:
    """One optimizer step changed the weights: the fixture checkpoint is a real boundary."""
    base = (FIXTURE / "base" / "model.safetensors").read_bytes()
    trained = (FIXTURE / "checkpoint" / "model.safetensors").read_bytes()
    assert hashlib.sha256(base).digest() != hashlib.sha256(trained).digest()


def test_no_run_pointer_is_committed() -> None:
    assert not (FIXTURE / "latest").exists()
    with pytest.raises(Refusal):
        from services.checkpoints import manifest as manifest_module

        manifest_module.read(FIXTURE / "base")
