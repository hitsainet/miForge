"""D-026-F1: a served block-output profile is refused by name; a write-level profile is accepted.

D-026-W1: the inference server publishes ``scope`` (answers r25, miServer ``4af0649e``); the
contract test reads the vendored copy, the vocabulary test reads miServer's own source.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from tests.support import siblings
from training.runtypes import fold

from .test_fold_gate import LENS, _facts, _gate, _record

ANSWERS = Path(__file__).resolve().parents[4] / "docs" / "schemas" / "miserver-answers-v1.json"


def _profile(**extra: Any) -> dict[str, Any]:
    return {
        "lens_sha256": LENS,
        "layers": [0, 1],
        "positions": "all",
        "primitive": "projective_ablation",
        "tokens": [{"token": "a", "ids": [3]}],
        **extra,
    }


def _plan(llama_dir: Path, profile: dict[str, Any]) -> fold.FoldPlan:
    return fold.plan(
        gate=_gate(),
        record=_record(),
        record_lens_sha256=LENS,
        profile=profile,
        identity_comparison={"check": "match"},
        facts=_facts(llama_dir),
    )


def test_a_served_profile_is_refused_by_its_own_code(llama_dir: Path) -> None:
    p = _plan(llama_dir, _profile())
    codes = [r.code for r in p.refusals]
    assert fold.PROFILE_SCOPE_BLOCK_OUTPUT in codes
    assert not p.foldable


def test_a_write_scope_profile_folds_through_plan(llama_dir: Path) -> None:
    p = _plan(llama_dir, _profile(scope="write"))
    assert p.foldable, p.as_dict()
    assert p.scope is not None and p.scope.kind == "write"


def test_an_unknown_scope_value_is_not_read_as_write(llama_dir: Path) -> None:
    p = _plan(llama_dir, _profile(scope="Write"))
    assert fold.PROFILE_SCOPE_BLOCK_OUTPUT in [r.code for r in p.refusals]


def _published_scope() -> dict[str, Any]:
    defs = json.loads(ANSWERS.read_text("utf-8"))["$defs"]
    prop: dict[str, Any] = (
        defs["JLensProfileDetail"]["properties"].get(fold.PROFILE_SCOPE_KEY) or {}
    )
    return prop


def test_the_served_profile_contract_carries_a_write_scope(llama_dir: Path) -> None:
    """D-026-W1: the inference server publishes ``scope`` (``block_output`` default, or ``write``,
    per-sublayer writes on the attention and MLP output projections; miServer answers r25)."""
    prop = _published_scope()
    assert prop, "JLensProfileDetail publishes no scope"
    assert prop.get("default") == "block_output"
    assert "`write`" in prop.get("description", "")
    assert _plan(llama_dir, _profile(scope=fold.PROFILE_SCOPE_WRITE)).foldable
    assert not _plan(llama_dir, _profile(scope=prop["default"])).foldable


def test_miforge_reads_exactly_the_servers_scope_values(llama_dir: Path) -> None:
    """The server's own vocabulary (``miserver/ml/jlens_write_points.py`` SCOPES), read from the
    sibling: ``write`` maps to a write scope, every other value to the refused block-output one."""
    located = siblings.locate(siblings.MISERVER)
    src = located.path / "miserver" / "ml" / "jlens_write_points.py"
    if not src.is_file():
        siblings.absent(
            siblings.not_checked_out(siblings.MISERVER, located, "scope values unchecked")
        )
    tree = ast.parse(src.read_text("utf-8"))
    scopes: tuple[str, ...] = ()
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "SCOPES" for t in targets):
                scopes = tuple(ast.literal_eval(node.value))  # type: ignore[arg-type]
    assert set(scopes) == {"block_output", fold.PROFILE_SCOPE_WRITE}, scopes
    kinds = {s: fold.scope_from_profile(_profile(scope=s)).kind for s in scopes}
    assert kinds == {"block_output": "stream", "write": "write"}
