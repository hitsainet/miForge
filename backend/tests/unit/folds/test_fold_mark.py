"""026 review 2, finding 4 (FR-026.14 AC): the unproven/failed mark shows on the checkpoint and
tree screens, and the MCP answers carry it (they proxy the same routes; parity rule).

Three seams, each fed by real folds written by the production task (``rig``):

* ``reindex.list_checkpoints`` (``GET /checkpoints``, ``forge_list_all_checkpoints``,
  ``forge_list_checkpoints``) - ``fold_equivalence`` on every row;
* ``reindex.checkpoint_tree`` (``GET /tree``, ``forge_get_tree``) - on every node;
* ``checkpoints._manifest_response`` (``GET /runs/{id}/checkpoints/{step}``,
  ``forge_get_checkpoint``) - by the very function ``fold_not_proven`` refuses with.

The mark follows the report file as the guard does: unproven, then failed, then proven; a folded
control reads ``control`` even beside a "proven" report; an ordinary checkpoint reads null."""

from __future__ import annotations

from typing import Any

import pytest

from api.v1.endpoints import checkpoints as checkpoints_endpoint
from core.canonical import write_canonical
from services import reindex
from services.checkpoints import paths
from services.checkpoints.paths import run_dir
from services.folds import equivalence
from tests.unit.folds.test_fold_task import _perform, rig  # noqa: F401 - the fixture

pytestmark = pytest.mark.usefixtures("rig")

FID = "fold_aaaaaaaaaaaa"


@pytest.fixture()
def configured_root(rig: Any, monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: F811
    """The routes read the configured checkpoint root: point it at the rig's."""
    monkeypatch.setattr(
        paths, "root_of", lambda root=None: root if root is not None else rig["root"]
    )
    return rig


def _verdict(rig: Any, fold_id: str, verdict: str) -> None:  # noqa: F811
    write_canonical(
        run_dir(fold_id, root=rig["root"]) / equivalence.REPORT_NAME,
        {"fold_id": fold_id, "verdict": verdict},
    )


def _listed(rig: Any) -> dict[str, Any]:  # noqa: F811
    return {r["run_id"]: r["fold_equivalence"] for r in reindex.list_checkpoints(rig["session"])}


def _tree(rig: Any) -> dict[str, Any]:  # noqa: F811
    nodes = reindex.checkpoint_tree(rig["session"], root=rig["root"])["nodes"]
    return {
        n["run_id"]: (n["fold_id"], n["fold_equivalence"])
        for n in nodes
        if n["kind"] == "checkpoint"
    }


def _manifest(run_id: str) -> Any:
    return checkpoints_endpoint._manifest_response(run_id, 0)["fold_equivalence"]


def test_the_mark_follows_the_report_on_every_seam(configured_root: Any) -> None:
    rig = configured_root  # noqa: F811
    out = _perform(rig)
    cid = out["control_id"]

    assert _listed(rig) == {"base-run": None, FID: "unproven", cid: "control"}
    assert _tree(rig) == {"base-run": (None, None), FID: (FID, "unproven"), cid: (cid, "control")}
    assert (_manifest(FID), _manifest(cid)) == ("unproven", "control")

    _verdict(rig, FID, "failed")
    assert _listed(rig)[FID] == "failed"
    assert _tree(rig)[FID] == (FID, "failed")
    assert _manifest(FID) == "failed"

    _verdict(rig, FID, "proven")
    _verdict(rig, cid, "proven")  # a control is never proven, whatever sits beside it
    assert _listed(rig) == {"base-run": None, FID: "proven", cid: "control"}
    assert _tree(rig)[FID] == (FID, "proven")
    assert _tree(rig)[cid] == (cid, "control")
    assert (_manifest(FID), _manifest(cid)) == ("proven", "control")


def test_an_ordinary_checkpoint_carries_no_mark(configured_root: Any) -> None:
    rig = configured_root  # noqa: F811
    rows = reindex.list_checkpoints(rig["session"])
    assert [(r["run_id"], r["fold_equivalence"]) for r in rows] == [("base-run", None)]
    assert checkpoints_endpoint._manifest_response("base-run", 5)["fold_equivalence"] is None


def test_the_answer_models_declare_the_mark() -> None:
    """The answer contract (answers r28, so the MCP output schemas) names the field."""
    from schemas.answers_checkpoints import (
        CheckpointGetCheckpointAnswer,
        CheckpointIndexRow,
        TreeForestNode,
    )
    from schemas.tree import TreeNode

    for model in (CheckpointIndexRow, CheckpointGetCheckpointAnswer, TreeForestNode, TreeNode):
        assert "fold_equivalence" in model.model_fields, model
    assert set(
        TreeNode.model_json_schema()["properties"]["fold_equivalence"]["anyOf"][0]["enum"]
    ) == {"proven", "unproven", "failed", "control"}
