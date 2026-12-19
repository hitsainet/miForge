"""The stale-lens boundary on lineage and tree nodes  (024 FR-024.6, FR-024.7; M5, M6, M7).

The forest is built through the **real writers** (F5's checkpoint writer, F8's adapter save,
the merged-checkpoint fixture) and indexed by ``reindex`` from the manifests on disk; nothing
here writes an index row except the one planted divergence of FR-024.7. Read through both
routes and both MCP tools, against the live app and the live registry.

The forest, and what each node must read:

* ``run-root:step-100`` - a root at step >= 1: ``trained_from_base`` (PD-024-3);
* ``run-root:step-200`` - trained from step-100 (different bytes): ``trained``;
* ``run-same:step-300`` - an identical re-save of step-200 (same bytes, another name):
  ``identical``, **not** a boundary (M6: comparing names would mark it);
* ``run-merged:step-900`` - an adapter merged onto step-200: ``merged``;
* the adapter - always ``adapter_applied``;
* ``run-zero:step-0`` - a step-0 root: ``not_compared``;
* ``run-truncated:step-700`` - its parent is on no disk and in no index: ``not_compared``;
* ``run-tok:step-400`` - the same bytes as step-200 under a changed tokenizer:
  ``tokenizer_changed`` (028 FR-028.25, finding F-16);
* ``run-notok:step-500`` - the same bytes as step-200 with no tokenizer files: ``not_compared``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.deps import session_dependency
from core.config import reset_settings
from models.checkpoint import Checkpoint
from services import stale_lens
from services.checkpoints.paths import checkpoint_dir
from tests.support import db as support
from tests.support import live_mcp
from tests.support import tree as forest
from tests.support.checkpoints import saved_checkpoint


def _build(root: Path) -> dict[str, Any]:
    first = forest.root_checkpoint(root, run_id="run-root", step=100)
    second = saved_checkpoint(
        root,
        run_id="run-root",
        step=200,
        payload=b"tensors-trained-200",
        parent=first.name,
        base_model=forest.BASE_MODEL,
    )
    same = saved_checkpoint(
        root,
        run_id="run-same",
        step=300,
        payload=b"tensors-trained-200",
        parent=second.name,
        base_model=forest.BASE_MODEL,
    )
    adapter_doc = forest.adapter(root, base=second, run_id="run-ad", step=50)
    merged = forest.merged_checkpoint(root, base=second, adapter_document=adapter_doc)
    zero = forest.root_checkpoint(root, run_id="run-zero", step=0)
    truncated = forest.unresolvable_parent_checkpoint(root)
    retokenized = saved_checkpoint(
        root,
        run_id="run-tok",
        step=400,
        payload=b"tensors-trained-200",
        parent=second.name,
        base_model=forest.BASE_MODEL,
    )
    _change_tokenizer(checkpoint_dir("run-tok", 400, root=root))
    untokenized = saved_checkpoint(
        root,
        run_id="run-notok",
        step=500,
        payload=b"tensors-trained-200",
        parent=second.name,
        base_model=forest.BASE_MODEL,
    )
    for name in stale_lens.TOKENIZER_FILES:
        (checkpoint_dir("run-notok", 500, root=root) / name).unlink(missing_ok=True)
    assert same.manifest["weights_sha256"] == second.manifest["weights_sha256"]
    return {
        first.name: (True, "trained_from_base"),
        second.name: (True, "trained"),
        same.name: (False, "identical"),
        merged.name: (True, "merged"),
        adapter_doc["name"]: (True, "adapter_applied"),
        zero.name: (None, "not_compared"),
        truncated.name: (None, "not_compared"),
        retokenized.name: (True, "tokenizer_changed"),
        untokenized.name: (None, "not_compared"),
    }


def _change_tokenizer(directory: Path) -> None:
    """Give a saved checkpoint a different tokenizer: one more special token, same weights."""
    config = directory / "tokenizer_config.json"
    assert config.is_file(), "the checkpoint writer saves tokenizer files at the root"
    doc = json.loads(config.read_text(encoding="utf-8"))
    doc["additional_special_tokens"] = [*doc.get("additional_special_tokens", []), "<f16>"]
    config.write_text(json.dumps(doc), encoding="utf-8")


@pytest.fixture()
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    monkeypatch.setenv("CHECKPOINT_ROOT", str(checkpoints))
    reset_settings()
    engine = support.migrated_engine(tmp_path / "db")
    expected = _build(checkpoints)
    runs = (
        "run-root",
        "run-same",
        "run-merged",
        "run-ad",
        "run-zero",
        "run-truncated",
        "run-tok",
        "run-notok",
    )
    forest.indexed(engine, checkpoints, run_ids=runs)
    app = create_app()

    def one_session():  # type: ignore[no-untyped-def]
        with support.session_for(engine) as session:
            yield session

    app.dependency_overrides[session_dependency] = one_session
    client = TestClient(app, raise_server_exceptions=False)
    try:
        yield {"client": client, "app": app, "engine": engine, "expected": expected}
    finally:
        app.dependency_overrides.clear()
        reset_settings()


def _tree_nodes(client: TestClient) -> dict[str, dict[str, Any]]:
    body = client.get("/api/v1/tree").json()
    return {node["name"]: node for node in body["nodes"]}


def _lineage_nodes(client: TestClient, run_id: str, step: int) -> dict[str, dict[str, Any]]:
    response = client.get(f"/api/v1/runs/{run_id}/checkpoints/{step}/lineage")
    assert response.status_code == 200, response.text
    return {node["name"]: node for node in response.json()["nodes"]}


def _read(node: dict[str, Any]) -> tuple[bool | None, str]:
    return node["stale_lens_boundary"], node["stale_lens_reason"]


def test_the_lineage_hashes_tokenizers_only_where_weights_are_equal(
    rig: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 028-2: the lineage reads tokenizer files only for a node whose weights equal its
    parent's (as the tree does), and still finds the tokenizer change there."""
    hashed: list[str] = []
    real = stale_lens.tokenizer_digest

    def counting(directory: Any) -> str | None:
        hashed.append(str(directory))
        return real(directory)

    monkeypatch.setattr(stale_lens, "tokenizer_digest", counting)
    client = rig["client"]
    nodes = _lineage_nodes(client, "run-tok", 400)
    assert _read(nodes[f"{forest.BASE_MODEL}:run-tok:step-400"]) == (True, "tokenizer_changed")
    # One equal-weight edge (step-400 against its parent): its two ends, nothing else.
    assert len(hashed) == 2, hashed


class TestTheRule:
    def test_every_reason_has_its_sentence(self) -> None:
        assert set(stale_lens.SENTENCES) == set(stale_lens.REASONS)

    @pytest.mark.parametrize(
        ("kind", "step", "parent", "parent_hash", "expected"),
        [
            ("adapter", 5, "b", "x", (True, "adapter_applied")),
            ("checkpoint", 1, None, None, (True, "trained_from_base")),
            ("checkpoint", 0, None, None, (None, "not_compared")),
            ("checkpoint", 2, "p", None, (None, "not_compared")),
            ("checkpoint", 2, "p", "y", (True, "trained")),
            ("checkpoint", 2, "p", "x", (None, "not_compared")),
        ],
    )
    def test_the_rule_table(
        self,
        kind: str,
        step: int,
        parent: str | None,
        parent_hash: str | None,
        expected: tuple[Any, str],
    ) -> None:
        value, reason, sentence = stale_lens.boundary(
            kind=kind,
            step=step,
            parent=parent,
            own_hash="x",
            parent_hash=parent_hash,
            merged=False,
            base_model="m",
        )
        assert (value, reason) == expected
        assert sentence and "{" not in sentence

    @pytest.mark.parametrize(
        ("own", "parent", "expected"),
        [
            ("t1", "t1", (False, "identical")),
            ("t1", "t2", (True, "tokenizer_changed")),
            (None, "t1", (None, "not_compared")),
            ("t1", None, (None, "not_compared")),
        ],
    )
    def test_the_tokenizer_leg(
        self, own: str | None, parent: str | None, expected: tuple[Any, str]
    ) -> None:
        """028 FR-028.25: the tokenizer decides only between equal weights."""
        value, reason, _ = stale_lens.boundary(
            kind="checkpoint", step=2, parent="p", own_hash="x", parent_hash="x",
            merged=False, base_model="m", own_tokenizer=own, parent_tokenizer=parent,
        )  # fmt: skip
        assert (value, reason) == expected
        trained = stale_lens.boundary(
            kind="checkpoint", step=2, parent="p", own_hash="x", parent_hash="y",
            merged=False, base_model="m", own_tokenizer=own, parent_tokenizer=parent,
        )  # fmt: skip
        assert trained[:2] == (True, "trained")

    def test_tokenizer_digest(self, tmp_path: Path) -> None:
        assert stale_lens.tokenizer_digest(tmp_path) is None
        (tmp_path / "unrelated.txt").write_text("x")
        assert stale_lens.tokenizer_digest(tmp_path) is None
        (tmp_path / "tokenizer.json").write_text("{}")
        first = stale_lens.tokenizer_digest(tmp_path)
        assert first is not None and len(first) == 64
        (tmp_path / "unrelated.txt").write_text("y")
        assert stale_lens.tokenizer_digest(tmp_path) == first
        (tmp_path / "merges.txt").write_text("a b")
        assert stale_lens.tokenizer_digest(tmp_path) != first

    def test_a_merge_is_named_merged(self) -> None:
        value, reason, _ = stale_lens.boundary(
            kind="checkpoint", step=2, parent="p", own_hash="x", parent_hash="y",
            merged=True, base_model="m",
        )  # fmt: skip
        assert (value, reason) == (True, "merged")

    def test_an_unreached_parent_is_not_compared_even_with_a_hash(self) -> None:
        _, reason, _ = stale_lens.boundary(
            kind="checkpoint", step=2, parent="p", own_hash="x", parent_hash="y",
            merged=False, base_model="m", parent_reached=False,
        )  # fmt: skip
        assert reason == "not_compared"


class TestTheFixtureForest:
    def test_fixture_tree(self, rig: dict[str, Any]) -> None:
        """M5, M6 (tree half): exactly the trained, merged and adapter nodes are marked."""
        nodes = _tree_nodes(rig["client"])
        got = {name: _read(nodes[name]) for name in rig["expected"]}
        assert got == rig["expected"]
        for name in rig["expected"]:
            assert nodes[name]["stale_lens_sentence"]

    def test_fixture_lineage(self, rig: dict[str, Any]) -> None:
        """M5, M6 (lineage half): the chain from the merge and from the identical re-save."""
        expected = rig["expected"]
        merged = _lineage_nodes(rig["client"], "run-merged", 900)
        for name, node in merged.items():
            assert _read(node) == expected[name], name
        assert len(merged) == 3  # merge -> step-200 -> step-100 (root)
        same = _lineage_nodes(rig["client"], "run-same", 300)
        for name, node in same.items():
            assert _read(node) == expected[name], name
        truncated = _lineage_nodes(rig["client"], "run-truncated", 700)
        assert [_read(n) for n in truncated.values()] == [(None, "not_compared")]

    def test_the_sentence_names_the_parent(self, rig: dict[str, Any]) -> None:
        nodes = _lineage_nodes(rig["client"], "run-root", 200)
        node = next(n for n in nodes.values() if n["step"] == 200)
        assert node["parent"] in node["stale_lens_sentence"]
        assert node["weights_sha256"]

    def test_the_tree_sentence_names_each_nodes_own_parent(self, rig: dict[str, Any]) -> None:
        """An adapter's parent is its base checkpoint (``base_name``), not the base model: a
        sentence naming the base model sends the operator to the wrong lens (024 review, MB7)."""
        nodes = _tree_nodes(rig["client"])
        adapter = next(n for n in nodes.values() if n["kind"] == "adapter")
        base = adapter["base"]["target"]
        assert base == f"{forest.BASE_MODEL}:run-root:step-200"
        assert adapter["stale_lens_sentence"] == (
            f"Lenses fitted on {base} are stale here: this adapter changes the served weights."
        )
        trained = nodes[f"{forest.BASE_MODEL}:run-root:step-200"]
        assert trained["parent"]["target"] in trained["stale_lens_sentence"]


def test_reproduces_F16(rig: dict[str, Any]) -> None:
    """028 FR-028.25, finding F-16: a checkpoint with its parent's exact weights but another
    tokenizer read ``identical`` before; through both routes it now reads ``tokenizer_changed``,
    and one with no tokenizer files reads ``not_compared`` rather than ``identical``."""
    client = rig["client"]
    tree = _tree_nodes(client)
    for run_id, step, want in (
        ("run-tok", 400, (True, "tokenizer_changed")),
        ("run-notok", 500, (None, "not_compared")),
    ):
        name = f"{forest.BASE_MODEL}:{run_id}:step-{step}"
        assert _read(tree[name]) == want
        assert _read(_lineage_nodes(client, run_id, step)[name]) == want
        assert (
            tree[name]["weights_sha256"]
            == tree[f"{forest.BASE_MODEL}:run-root:step-200"]["weights_sha256"]
        )
    assert (
        "tokenizer differs" in tree[f"{forest.BASE_MODEL}:run-tok:step-400"]["stale_lens_sentence"]
    )
    # Off-page parent: a page holding only the retokenized node still reads its parent's
    # tokenizer, not `not_compared`.
    page = client.get("/api/v1/tree", params={"run_id": "run-tok"}).json()["nodes"]
    assert [_read(n) for n in page] == [(True, "tokenizer_changed")]


class TestLineageAndTreeAgree:
    def test_lineage_and_tree_agree(self, rig: dict[str, Any]) -> None:
        """M7: every checkpoint the lineage walks reads the same boundary in the tree,
        including a parent the tree has to look up off the page."""
        client = rig["client"]
        tree = _tree_nodes(client)
        for run_id, step in (("run-merged", 900), ("run-same", 300), ("run-zero", 0)):
            for name, node in _lineage_nodes(client, run_id, step).items():
                assert _read(node) == _read(tree[name]), name
        # Off-page: a page holding only the identical re-save must still compare its
        # parent's hash (PD-024-9), not fall back to `not_compared`.
        page = client.get("/api/v1/tree", params={"run_id": "run-same"}).json()["nodes"]
        assert [_read(n) for n in page] == [(False, "identical")]

    def test_a_divergent_index_row_is_reported_and_the_tree_follows_the_manifest(
        self, rig: dict[str, Any]
    ) -> None:
        """FR-024.7: a planted ``weights_sha256`` that disagrees with the manifest is a
        divergence (``index_stale``) and the boundary is computed from the manifest's hash."""
        engine = rig["engine"]
        name = next(n for n, v in rig["expected"].items() if v == (False, "identical"))
        with support.session_for(engine) as session:
            row = session.get(Checkpoint, name)
            assert row is not None
            row.weights_sha256 = "f" * 64
            session.commit()
        node = _tree_nodes(rig["client"])[name]
        assert node["index_stale"] is True
        assert _read(node) == (False, "identical")


class TestThroughTheLiveMcpRegistry:
    """Both tools, through ``build_server`` with the network replaced by the live app."""

    def test_forge_get_checkpoint_lineage(self, rig: dict[str, Any]) -> None:
        answer, seen = live_mcp.call(
            rig["app"], "forge_get_checkpoint_lineage", {"run_id": "run-merged", "step": 900}
        )
        assert seen == ["GET /api/v1/runs/run-merged/checkpoints/900/lineage"]
        nodes = answer["nodes"]
        assert len(nodes) == 3
        assert {n["name"]: _read(n) for n in nodes} == {
            n["name"]: rig["expected"][n["name"]] for n in nodes
        }

    def test_forge_get_tree(self, rig: dict[str, Any]) -> None:
        answer, seen = live_mcp.call(rig["app"], "forge_get_tree", {})
        assert seen == ["GET /api/v1/tree"]
        nodes = {n["name"]: n for n in answer["nodes"]}
        assert {name: _read(nodes[name]) for name in rig["expected"]} == rig["expected"]
