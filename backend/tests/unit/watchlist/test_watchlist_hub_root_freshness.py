"""A saved base of a Hub revision reads fresh at step 0 against a lens fitted on that revision.

Defect 2026-12-24 (run llama-adapter-027-7-2c): a checkpoint is identified by weights hash and a
Hub lens by revision, so step 0 could never match. :func:`hook.hub_root_of` identifies a saved
base (``imported_from`` hub at a resolved revision, no parent, the loaded bytes its own) as that
Hub load. Each test below goes red when its rule in ``hub_root_of`` is removed.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from core.canonical import sha256_of
from services.checkpoints import manifest as manifest_module
from training.watchlist import hook

REPO = "org/base-model"
REV = "0e9e39f249a16976918f6564b8830bc894c89659"
OTHER_REV = "1" * 40
FILE_SHA = "ab" * 32
LOADED = sha256_of({"weights": {"model.safetensors": FILE_SHA}})


def _lens(revision: str = REV) -> dict:
    return {
        "origin": "hub",
        "repo_id": REPO,
        "revision": revision,
        "weights_sha256": None,
        "quantization": None,
        "dtype": "bfloat16",
        "base": None,
        "commits_since_load": 0,
        "unrecorded": {
            "weights_sha256": "hub_identified_by_revision",
            "quantization": "unquantized",
        },
    }


def _saved_base(
    tmp: Path, *, source_kind: str = "hub", revision: str | None = REV, parent: str | None = None
) -> Path:
    directory = tmp / "import-base-abc" / "step-000000"
    directory.mkdir(parents=True)
    doc = manifest_module.build(
        weights_sha256=FILE_SHA,
        **manifest_module.ManifestFields(
            run_id="import-base-abc",
            step=0,
            domain=None,
            signal_source=None,
            base_model=f"local:base@{'9' * 16}",
            parent=None,
            optimizer=None,
            imported_from={
                "source_kind": source_kind,
                "source": REPO if source_kind == "hub" else "/data/checkpoints/base",
                "revision": revision,
                "source_weights_sha256": "cd" * 32,
            },
        ).as_kwargs(),
    )
    doc["parent"] = parent  # set after build: only a hand-edited manifest pairs the two
    (directory / "manifest.json").write_text(json.dumps(doc), "utf-8")
    return directory


def _record(directory: Path, *, loaded: str = LOADED) -> SimpleNamespace:
    return SimpleNamespace(
        source_kind="local_dir",
        source_path=str(directory),
        source_repo=None,
        source_revision_resolved=None,
        base_model=f"local:base@{'9' * 16}",
        parent="local:base:import-base-abc:step-0",
        starting_weights_sha256=loaded,
    )


MODULE = torch.nn.Linear(2, 2).to(torch.bfloat16)


def _check(record: SimpleNamespace, step: int, lens: dict | None = None) -> str:
    base = hook.identity_of(record, MODULE)
    current = {**base, "commits_since_load": step}
    return hook.freshness(lens or _lens(), current)["lens_check"]


def test_step_zero_of_an_untrained_hub_base_is_fresh(tmp_path: Path) -> None:
    record = _record(_saved_base(tmp_path))
    out = hook.freshness(_lens(), {**hook.identity_of(record, MODULE), "commits_since_load": 0})
    assert out == {"lens_check": "match", "lens_fresh": True, "sentence": None}


def test_a_trained_step_is_stale(tmp_path: Path) -> None:
    assert _check(_record(_saved_base(tmp_path)), 1) == "stale"


def test_a_base_of_another_revision_is_stale(tmp_path: Path) -> None:
    record = _record(_saved_base(tmp_path))
    assert _check(record, 0, _lens(OTHER_REV)) == "stale"
    assert hook.hub_root_of(_record(_saved_base(tmp_path / "o", revision=OTHER_REV))) == (
        REPO,
        OTHER_REV,
    )


def test_a_local_directory_base_is_not_a_hub_load(tmp_path: Path) -> None:
    """The live case: saved from a plain directory, no revision recorded. Stays stale."""
    record = _record(_saved_base(tmp_path, source_kind="local_directory", revision=None))
    assert hook.hub_root_of(record) is None
    assert _check(record, 0) == "stale"


def test_bytes_other_than_the_saved_base_are_not_a_hub_load(tmp_path: Path) -> None:
    record = _record(_saved_base(tmp_path), loaded="ef" * 32)
    assert hook.hub_root_of(record) is None
    assert _check(record, 0) == "stale"


def test_an_unreadable_manifest_identifies_nothing(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert hook.hub_root_of(_record(empty)) is None
    assert _check(_record(empty), 0) == "stale"


def test_a_short_revision_is_not_a_hub_load(tmp_path: Path) -> None:
    assert hook.hub_root_of(_record(_saved_base(tmp_path, revision="main"))) is None


def test_a_manifest_with_a_parent_is_not_a_hub_load(tmp_path: Path) -> None:
    """A step-0 saved base has no parent; one that names a parent descends from trained weights."""
    record = _record(_saved_base(tmp_path, parent="local:base:run:step-5"))
    assert hook.hub_root_of(record) is None


def test_a_hub_load_kind_is_required(tmp_path: Path) -> None:
    record = _record(_saved_base(tmp_path, source_kind="local_directory"))
    assert hook.hub_root_of(record) is None
