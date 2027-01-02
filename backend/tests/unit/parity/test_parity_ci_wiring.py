"""The UI call index's drift check runs in CI (ENH-014 PW0 FR-7, FR-21).

``frontend-tests.yml`` job ``test`` runs ``npm run parity:check`` after the unit tests, and the
script is the generator's ``--check``: removing either turns this file red, so the committed
index the backend guard reads cannot drift from the source unseen.
"""

from __future__ import annotations

import json

import pytest

from tests.support.parity import guard

yaml = pytest.importorskip("yaml")

WORKFLOW = guard.REPO / ".github" / "workflows" / "frontend-tests.yml"
PACKAGE = guard.REPO / "frontend" / "package.json"


def test_the_frontend_job_checks_the_index() -> None:
    steps = yaml.safe_load(WORKFLOW.read_text("utf-8"))["jobs"]["test"]["steps"]
    runs = [str(step.get("run", "")).strip() for step in steps]
    assert "npm run parity:check" in runs, runs


def test_the_scripts_are_the_generator() -> None:
    scripts = json.loads(PACKAGE.read_text("utf-8"))["scripts"]
    assert scripts["parity:check"] == "node scripts/parity-index.mjs --check"
    assert scripts["parity:index"] == "node scripts/parity-index.mjs --write"
    assert (guard.REPO / "frontend" / "scripts" / "parity-index.mjs").is_file()
