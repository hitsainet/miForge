"""The evidence for every code set miForge's answer contract publishes (train CL; revision 6).

The operator's decision CLASSIFIER-EVIDENCE-ROW (2026-11-29): a free field may gain an ``enum``
inside v1 (the ``code set introduced`` row of miServer's FR-044.16, which FR-021.19 copies) only
when a test in the producer proves the set is what its own code can send, and that test fails when
the code's set grows without the contract. This is that test. Revision 6 types the approval
``status`` in four definitions (the train F-3 inventory, ``0xcc/reviews/train_f3_2026-11-29.md``
§2), from two registry entries in ``schemas/answers_code_sets.py``:

- ``models.approval.APPROVAL_STATUSES``: the stored status ``as_payload`` sends, which
  ``mf_approvals``' CHECK ``status_known`` bounds;
- ``services.result_language.contract_status``: the suite approval object's status, what that
  function returns over the CHECK's whole domain.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa

from schemas import answers_code_sets as sets
from schemas import answers_contract
from schemas import contract_tools as tools
from tests.support import db as support

APPROVAL_ID = "models.approval.APPROVAL_ID_PATTERN"
#: Revision 7 (the operator's answer to train CL's question 6): the approval id's ``pattern``.
ID_DECLARED = {
    "$defs.ApprovalPending.properties.approval_id": APPROVAL_ID,
    "$defs.ApprovalViewDoc.properties.approval_id": APPROVAL_ID,
    "$defs.ApproveBatchResult.properties.approval_id": APPROVAL_ID,
    "$defs.ApproveBatchApprovalObject.properties.id": APPROVAL_ID,
    "$defs.schemas__answers_common__ApprovalObject.properties.id": APPROVAL_ID,
    "$defs.PurgeBlocker.properties.approval_id.anyOf[0]": APPROVAL_ID,
}
#: The declared nodes, exactly (the wiring: which node, which entry, and how many).
DECLARED = {
    "$defs.ApprovalViewDoc.properties.status": "models.approval.APPROVAL_STATUSES",
    "$defs.ApproveBatchResult.properties.status": "models.approval.APPROVAL_STATUSES",
    "$defs.ApproveBatchApprovalObject.properties.status": (
        "services.result_language.contract_status"
    ),
    "$defs.schemas__answers_common__ApprovalObject.properties.status": (
        "services.result_language.contract_status"
    ),
}
#: Revision 5's file (train F-1, ``e2bba567``), the last before the sets: what consumers vendor.
REVISION_5_SHA256 = "7c424b3d7786e96de9867736fa4b1127c281fd482dafaa06775d13578841529b"
APPROVAL_STATUSES = ["pending", "executing", "executed", "rejected", "expired", "failed"]


@pytest.fixture(scope="module")
def committed() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(answers_contract.CONTRACT_PATH.read_text(encoding="utf-8"))
    return loaded


def _declared(doc: Any, path: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    if isinstance(doc, dict):
        if tools.CODE_SET in doc:
            out[path] = doc[tools.CODE_SET]
        for key, sub in doc.items():
            out.update(_declared(sub, f"{path}.{key}" if path else key))
    elif isinstance(doc, list):
        for i, item in enumerate(doc):
            out.update(_declared(item, f"{path}[{i}]"))
    return out


def _node(doc: dict[str, Any], path: str) -> dict[str, Any]:
    node: Any = doc
    for part in path.split("."):
        name, _, index = part.partition("[")
        node = node[name]
        if index:
            node = node[int(index.rstrip("]"))]
    assert isinstance(node, dict)
    return node


def test_the_committed_contract_proves_every_declaration_against_the_live_authorities(
    committed: dict[str, Any],
) -> None:
    assert tools.code_set_problems(committed, sets.live_registry()) == []


def test_the_declarations_are_the_approval_statuses_and_ids(committed: dict[str, Any]) -> None:
    assert _declared(committed) == {**DECLARED, **ID_DECLARED}
    for path in DECLARED:
        assert sorted(_node(committed, path)["enum"]) == sorted(APPROVAL_STATUSES), path
    for path in ID_DECLARED:
        assert _node(committed, path)["pattern"] == r"^apr_[0-9a-f]{32}$", path


def test_every_minted_approval_id_matches_the_published_pattern() -> None:
    from models.approval import APPROVAL_ID_PATTERN
    from services import approval_service

    assert all(re.fullmatch(APPROVAL_ID_PATTERN, approval_service.new_id()) for _ in range(200))


def test_a_minting_format_that_changes_is_red(
    committed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from services import approval_service

    monkeypatch.setattr(approval_service, "new_id", lambda: "apr_" + "0" * 24)
    found = tools.code_set_problems(committed, sets.live_registry())
    assert len(found) == len(ID_DECLARED), found
    assert all("is not the code's" in f for f in found), found


def test_each_entry_renders_what_its_authority_reads() -> None:
    assert set(sets.CODE_SETS) == set(DECLARED.values()) | {APPROVAL_ID}
    for name, entry in sets.CODE_SETS.items():
        assert entry.authority in sets.AUTHORITIES, name
        assert sets.registry()[name] == entry.constraint()
        assert (
            frozenset(entry.values) == entry.read()
        ), f"{name}: the rendered set is not the code's"
        assert len(entry.values) == len(set(entry.values)), name


def test_the_migrated_database_allows_exactly_the_published_stored_statuses(
    tmp_path: Path,
) -> None:
    """The authority is the CHECK the database enforces, not only the declaration: a status added
    to the model and not migrated would be one no row could hold (train F-3 review, S9)."""
    engine = support.migrated_engine(tmp_path)
    try:
        checks = sa.inspect(engine).get_check_constraints("mf_approvals")
    finally:
        engine.dispose()
    found = [c for c in checks if str(c.get("name") or "").endswith("status_known")]
    assert len(found) == 1, checks
    stored = set(re.findall(r"'([^']*)'", found[0]["sqltext"]))
    assert stored == set(sets.CODE_SETS["models.approval.APPROVAL_STATUSES"].values)


def test_the_approval_object_set_is_the_result_languages_without_approved() -> None:
    """miForge never emits ``approved`` (``services/result_language.py``: ``then: server_runs``);
    every other status of the suite's vocabulary it can send."""
    doc = json.loads(
        (answers_contract.SCHEMAS_DIR / "mistudio-result-language-v1.json").read_text("utf-8")
    )
    vocabulary = set(doc["$defs"]["approval_status"]["enum"])
    published = set(sets.CODE_SETS["services.result_language.contract_status"].values)
    assert vocabulary - {"approved"} == published


def _stripped(doc: dict[str, Any]) -> dict[str, Any]:
    """``doc`` with every declared node's set and declaration removed: the free field it was."""
    out = copy.deepcopy(doc)
    for path in _declared(out):
        node = _node(out, path)
        for key in (*tools.CONSTRAINTS, tools.CODE_SET):
            node.pop(key, None)
    return out


def test_revision_6_is_additive_over_the_free_fields_it_typed(committed: dict[str, Any]) -> None:
    rows = sorted(
        (c.path, c.row, c.breaking) for c in tools.classify(_stripped(committed), committed)
    )
    expected = []
    for path in DECLARED:
        expected += [(f"{path}.enum", "code set introduced", False)]
        expected += [(f"{path}.{tools.CODE_SET}", "descriptive", False)]
    for path in ID_DECLARED:
        expected += [(f"{path}.pattern", "code set introduced", False)]
        expected += [(f"{path}.{tools.CODE_SET}", "descriptive", False)]
    assert rows == sorted(expected)


def test_revision_5_to_the_committed_contract_is_additive(committed: dict[str, Any]) -> None:
    """The real revision 5, from this repository's history (the public mirror has none: a loud
    skip; the consumer test classifies miWorkbench's vendored revision 5 there too)."""
    rel = "docs/schemas/" + answers_contract.CONTRACT_FILENAME
    resolve = tools.git_resolver(answers_contract.CONTRACT_PATH.parents[2], {"r5": rel})
    old = resolve("r5", REVISION_5_SHA256)
    if old is None:
        pytest.skip("revision 5's bytes are not in this checkout's history (a mirror copy)")
    assert old["revision"] == 5
    # A referenced document revised since (the run contract, revision 5) is read from history and
    # classified on its own bytes, as the re-vendor row does.
    changes = tools.classify(
        answers_contract.body_of(old),
        answers_contract.body_of(committed),
        answers_contract.resolver(old, committed),
    )
    assert tools.breaking(changes) == []
    assert sorted(c.path for c in changes if c.row == "code set introduced") == sorted(
        [f"{p}.enum" for p in DECLARED] + [f"{p}.pattern" for p in ID_DECLARED]
    )


def test_without_the_declarations_revision_6_would_be_breaking(committed: dict[str, Any]) -> None:
    """The evidence row is what makes it additive: the same enums undeclared are narrowings."""
    undeclared = copy.deepcopy(committed)
    for path in {**DECLARED, **ID_DECLARED}:
        _node(undeclared, path).pop(tools.CODE_SET)
    bad = tools.breaking(tools.classify(_stripped(committed), undeclared))
    assert sorted(c.path for c in bad) == sorted(
        [f"{p}.enum" for p in DECLARED] + [f"{p}.pattern" for p in ID_DECLARED]
    )
    assert {c.row for c in bad} == {tools.INTRODUCED}


# -- drift and the writer ------------------------------------------------------------------------


def _table(*values: str) -> sa.Table:
    listed = ", ".join("'" + v.replace("'", "''") + "'" for v in values)
    return sa.Table(
        "mf_t",
        sa.MetaData(),
        sa.Column("status", sa.String),
        sa.CheckConstraint(f"status IN ({listed})", name="ck_mf_t_status_known"),
    )


def test_the_check_reader() -> None:
    assert sets.check_values(_table("a", "it's"), "ck_mf_t_status_known", "status") == {"a", "it's"}
    with pytest.raises(KeyError):
        sets.check_values(_table("a"), "other", "status")
    with pytest.raises(ValueError, match="is not"):
        sets.check_values(_table("a"), "ck_mf_t_status_known", "kind")


def test_the_code_set_growing_without_the_contract_is_red(
    committed: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drift: the stored CHECK gains a status the committed contract does not list. The live side
    reads it, and both entries (the object's set is computed over that domain) go red."""
    real = sets.check_values
    monkeypatch.setattr(sets, "check_values", lambda *a: real(*a) | {"paused"})
    from services import result_language

    monkeypatch.setitem(result_language.STATUS_MAP, "paused", "paused")
    found = tools.code_set_problems(committed, sets.live_registry())
    assert len(found) == 4 and all("is not the code's set" in f for f in found), found


def test_the_writer_refuses_an_unproven_declaration(tmp_path: Path) -> None:
    path = tmp_path / answers_contract.CONTRACT_FILENAME
    body = answers_contract.answers_contract()
    with pytest.raises(answers_contract.UnprovenCodeSet, match="names no registry entry"):
        answers_contract.write(body, path, code_sets={})
    short = {n: {"enum": APPROVAL_STATUSES[:-1]} for n in sets.CODE_SETS}
    with pytest.raises(answers_contract.UnprovenCodeSet, match="is not the code's set"):
        answers_contract.write(body, path, code_sets=short)
    assert not path.exists()


def test_the_writer_checks_the_live_registry_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default is ``answers_code_sets.registry()``: the wiring, not a parameter callers pass."""
    path = tmp_path / answers_contract.CONTRACT_FILENAME
    assert answers_contract.write(None, path)["revision"] == 1
    path.unlink()
    monkeypatch.setattr(sets, "registry", lambda s=None: {})
    with pytest.raises(answers_contract.UnprovenCodeSet):
        answers_contract.write(None, path)
