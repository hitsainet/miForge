"""The vendored MCP client approval contract and its cases are the suite's, byte for byte
(feature 023; BRD-SUITE-MCPAUTH-001 BR-14; suite contract ``mistudio.mcp-client-approval/v1``).

The suite repository owns both files (``docs/schemas/``). This copy is pinned three ways:

1. **offline**: each file is in its committed form and its ``content_sha256`` is the sha256 of that
   rendering without ``revision`` and ``content_sha256``; the cases name this contract's digest;
2. **against the pinned commit**: the bytes equal ``git show SOURCE_COMMIT:<path>`` in the suite
   repository, and ``SOURCE_COMMIT`` is an ancestor of the suite's ``origin/main`` (memory
   ``pin-the-producers-main-commit``: never a train branch);
3. **against the suite's ``origin/main``**: the bytes equal the file there, so a suite revision
   turns this red until it is re-vendored.

The suite repository is found by ``MISUITE_REPO`` (or the directory holding this checkout, when
that is the suite). Absent: a loud skip, a failure under any require switch.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.support.siblings import absent

REPO = Path(__file__).resolve().parents[3]
FILES = (
    "docs/schemas/mistudio-mcp-client-approval-v1.json",
    "docs/schemas/mistudio-mcp-client-approval-cases-v1.json",
)
#: The suite commit these copies were taken from (revision 2, 2026-12-02; P0 was c79955e).
SOURCE_COMMIT = "471ab2e2c64db586781a063527b7b16e32f096b0"
#: The offline digests of the pinned copies (revision 2: contract a0c044f9…, cases 7af23c07…).
CONTENT_SHA256 = {
    FILES[0]: "a0c044f99f36bb035d1dd977e63eb2a4802fb071f04d7e1ff5e3a2fe2339b97f",
    FILES[1]: "7af23c078ec3bffcd43d7ff23f80a3ae945606d9b787ecaadcc450c0f7b296a5",
}


def committed_form(document: dict[str, Any]) -> str:
    return json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def content_digest(document: dict[str, Any]) -> str:
    body = {k: v for k, v in document.items() if k not in ("revision", "content_sha256")}
    return hashlib.sha256(committed_form(body).encode("utf-8")).hexdigest()


def suite_repo() -> Path:
    for name in ("MIFORGE_MISUITE_ROOT", "MISUITE_REPO"):
        value = os.environ.get(name)
        if value:
            return Path(value).expanduser()
    return REPO.parent


def _git(suite: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", "-C", str(suite), *args], capture_output=True, check=False)


def _suite_or_skip() -> Path:
    suite = suite_repo()
    if _git(suite, "cat-file", "-e", f"{SOURCE_COMMIT}^{{commit}}").returncode != 0:
        absent(
            f"CROSS-REPO: the suite repository is not at {suite} (or lacks {SOURCE_COMMIT}); "
            "set MISUITE_REPO - the vendored MCP client approval contract is not compared"
        )
    return suite


@pytest.mark.parametrize("rel", FILES)
def test_each_file_is_in_committed_form_with_its_digest(rel: str) -> None:
    text = (REPO / rel).read_text(encoding="utf-8")
    document = json.loads(text)
    assert text == committed_form(document), f"{rel} is not in the suite's committed form"
    assert document["content_sha256"] == content_digest(document) == CONTENT_SHA256[rel]


def test_the_cases_name_this_contract() -> None:
    contract = json.loads((REPO / FILES[0]).read_text(encoding="utf-8"))
    cases = json.loads((REPO / FILES[1]).read_text(encoding="utf-8"))
    assert cases["contract"]["content_sha256"] == contract["content_sha256"]
    assert cases["contract"]["kind"] == contract["kind"] == "mistudio.mcp-client-approval/v1"
    assert contract["apps"]["miforge"]["token_prefix"] == "mfg"


@pytest.mark.parametrize("rel", FILES)
def test_the_copy_is_the_pinned_commits(rel: str) -> None:
    suite = _suite_or_skip()
    shown = _git(suite, "show", f"{SOURCE_COMMIT}:{rel}")
    assert shown.returncode == 0, shown.stderr.decode()
    assert (REPO / rel).read_bytes() == shown.stdout, f"{rel} differs from {SOURCE_COMMIT}"


def test_the_pinned_commit_is_on_the_suites_main() -> None:
    suite = _suite_or_skip()
    check = _git(suite, "merge-base", "--is-ancestor", SOURCE_COMMIT, "origin/main")
    assert (
        check.returncode == 0
    ), f"{SOURCE_COMMIT} is not an ancestor of the suite's origin/main: pin a main commit"


@pytest.mark.parametrize("rel", FILES)
def test_the_copy_equals_the_suites_main(rel: str) -> None:
    suite = _suite_or_skip()
    shown = _git(suite, "show", f"origin/main:{rel}")
    assert shown.returncode == 0, shown.stderr.decode()
    assert (
        REPO / rel
    ).read_bytes() == shown.stdout, (
        f"the suite's origin/main has another {rel}: re-vendor it byte for byte and re-pin"
    )
