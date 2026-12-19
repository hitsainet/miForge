"""The vendored weights-identity cases run through miForge's comparer, and miForge's identities
conform to their schema (024 FR-024.1, FR-024.13; ENH-016 MIFORGE-JSPACE-001 BR-001, BR-005).

miWorkbench owns ``docs/schemas/model-weights-identity-cases.json`` (050 FR-050.23, generated
from its ``jlens_identity_cases.py``): the identity's ``$defs`` and the four-rule comparison
cases. miForge, miServer and miWorkbench each run every case through their own comparer, so the
three cannot disagree on what "stale" means without a red in the one that moved.

1. **Every case runs.** The runner counts the cases it ran and asserts the count equals the
   file's (control M3: delete the loop body and the count goes red, never a vacuous green).
2. **miForge's identities are the schema's.** The committed golden's checkpoint and adapter
   identities validate against ``$defs.WeightsIdentity``, and :data:`FIELDS` is its
   ``required`` list in order, so a renamed or reordered field is a red here, not a silent
   ``stale`` downstream.
3. **Pinned to the producer.** The bytes equal ``git show SOURCE_COMMIT:<path>`` in
   miWorkbench; ``SOURCE_COMMIT`` must be an ancestor of miWorkbench's ``origin/main`` before
   024-1 is pushed (suite memory ``pin-the-producers-main-commit``; 024_FTASKS 7.1). The
   working-copy byte comparison is ``test_schema_sync.py``'s, through ``OWNERSHIP``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from services import weights_identity
from tests.support import siblings

REPO = Path(__file__).resolve().parents[3]
CASES = REPO / "docs" / "schemas" / "model-weights-identity-cases.json"
GOLDEN = REPO / "docs" / "schemas" / "examples" / "weights-identity" / "expected-identity.json"
CASES_PATH_IN_PRODUCER = "docs/schemas/model-weights-identity-cases.json"
#: The miWorkbench commit this copy was taken from: 050-1's identity-cases commit on miWorkbench
#: main (2026-12-10; same bytes as ee4725448 on feat/enh016-050, which replaced 4866f7014 for the
#: quantization rule and miForge's golden as the checkpoint case). 024_FTASKS 7.1.
SOURCE_COMMIT = "78e3ad8f443d8c716f29e4ccfcb5563519d1981f"


@pytest.fixture(scope="module")
def published() -> dict[str, Any]:
    assert CASES.is_file(), f"{CASES} is missing: vendor it byte-identical from miWorkbench"
    return json.loads(CASES.read_text("utf-8"))


def _run(cases: list[dict[str, Any]]) -> tuple[int, list[str]]:
    ran, failures = 0, []
    for case in cases:
        got = weights_identity.compare(case["lens"], case["current"])
        ran += 1
        if got != case["expected"]:
            failures.append(f"{case['name']}: expected {case['expected']}, got {got}")
    return ran, failures


def test_every_case_passes_through_the_comparer(published: dict[str, Any]) -> None:
    ran, failures = _run(published["cases"])
    assert ran == len(published["cases"]) > 0
    assert failures == []


def test_the_compared_fields_are_the_schemas_order(published: dict[str, Any]) -> None:
    required = published["$defs"]["WeightsIdentity"]["required"]
    assert list(weights_identity.FIELDS) == required
    assert list(weights_identity.COMPARED) == [f for f in required if f != "unrecorded"]


@pytest.mark.parametrize("kind", ["checkpoint", "adapter"])
def test_the_golden_identities_conform_to_the_schema(published: dict[str, Any], kind: str) -> None:
    schema = {"$defs": published["$defs"], "$ref": "#/$defs/WeightsIdentity"}
    golden = json.loads(GOLDEN.read_text("utf-8"))
    jsonschema.validate(golden[kind], schema)


def test_an_attached_run_identity_conforms_to_the_schema(published: dict[str, Any]) -> None:
    schema = {"$defs": published["$defs"], "$ref": "#/$defs/WeightsIdentity"}
    identity = weights_identity.identity_for_attached(
        {"resident_model": "org/model", "manifest_sha256": "a" * 64, "steps_since_load": 2}
    )
    jsonschema.validate(identity, schema)


def _producer() -> Path:
    located = siblings.locate(siblings.MIWORKBENCH)
    if not (located.path / ".git").exists():
        siblings.absent(
            siblings.not_checked_out(
                siblings.MIWORKBENCH, located, "the cases file's pin is not checked"
            )
        )
    return located.path


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=False)


def test_the_copy_is_the_pinned_commits_bytes() -> None:
    root = _producer()
    shown = _git(root, "show", f"{SOURCE_COMMIT}:{CASES_PATH_IN_PRODUCER}")
    if shown.returncode != 0:
        siblings.absent(
            f"miWorkbench at {root} does not hold {SOURCE_COMMIT[:9]} "
            f"({shown.stderr.decode(errors='replace').strip()}); the pin is not checked"
        )
    assert CASES.read_bytes() == shown.stdout, (
        f"the vendored cases file differs from miWorkbench {SOURCE_COMMIT[:9]}: re-vendor "
        f"from miWorkbench and move SOURCE_COMMIT, never edit the copy here"
    )


def test_the_pinned_commit_is_on_the_producers_main() -> None:
    root = _producer()
    ancestor = _git(root, "merge-base", "--is-ancestor", SOURCE_COMMIT, "origin/main")
    assert ancestor.returncode == 0, f"{SOURCE_COMMIT[:9]} is not on miWorkbench origin/main"
