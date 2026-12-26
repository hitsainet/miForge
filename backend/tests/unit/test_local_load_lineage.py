"""A local load of a miForge checkpoint records it as the PARENT (024 11.2, option A).

Before 2026-12-23 every local load was a lineage root, so an adapter trained from a saved
checkpoint recorded a null ``base.manifest_sha256`` and its merge could never run.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import pytest

from core.errors import Refusal
from training.acquisition import local_dir


def test_a_plain_directory_is_a_root(tmp_path: Path) -> None:
    assert local_dir._lineage(tmp_path, "local:x@abc") == ("local:x@abc", None)


def test_a_miforge_checkpoint_is_the_parent_and_its_root_carries(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(
        json.dumps({"name": "local:b@1:import-b-1:step-0", "base_model": "local:b@1"})
    )
    assert local_dir._lineage(tmp_path, "local:step-000000@ff") == (
        "local:b@1",
        "local:b@1:import-b-1:step-0",
    )


def test_a_checkpoint_without_a_name_refuses(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(json.dumps({"base_model": "x"}))
    with pytest.raises(Refusal, match="checkpoint_manifest_invalid"):
        local_dir._lineage(tmp_path, "local:x@abc")


def test_acquire_takes_its_lineage_from_that_rule() -> None:
    """The CALL, by AST: a well-tested helper whose caller is untested is this project's
    most common surviving mutation."""
    tree = ast.parse(inspect.getsource(local_dir.LocalDirAcquirer.acquire).lstrip())
    called = {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "_lineage" in called
    assert "lineage_for_first_load" not in called
