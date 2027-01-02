"""miWorkbench's and miServer's stale-lens tests run on miForge's committed fixture
(024 FR-024.4, FR-024.13; ENH-016 BR-007).

miForge commits a tiny base, a checkpoint trained one step from it, an adapter on it, and
``expected-identity.json``, the identity miForge serves for each
(``docs/schemas/examples/weights-identity/``). The two siblings that state identities test their
own identity code against those files; this checks that their tests name the fixture directory
and the golden file, so a sibling that drops the fixture is a red here.

Absent sibling: a loud skip (a failure under a require switch). miWorkbench 050's test is on its
main (050-1, 2026-12-10; 024_FTASKS 7.1) and miServer 046's on its main (e8c4d917; 024_FTASKS
9.2), so both cases are plain assertions; the strict xfail for miServer came off at 024-3.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.support import siblings

FIXTURE = "examples/weights-identity"
GOLDEN = "expected-identity.json"
#: Where each sibling keeps its tests.
TEST_ROOTS = {siblings.MIWORKBENCH: "backend/tests", siblings.MISERVER: "tests"}


#: ``"examples" / "weights-identity"`` (a ``pathlib`` join) reads as ``examples/weights-identity``.
_JOIN = re.compile(r"""["']\s*/\s*["']""")


def _naming_tests(root: Path) -> list[str]:
    """The test files under ``root`` that name the fixture directory and the golden file, as one
    string or as a ``pathlib`` join of literals (miWorkbench 050 writes the join; the 024 review
    found the plain-string check blind to it, F1)."""
    named = []
    for path in sorted(root.rglob("*.py")):
        text = _JOIN.sub("/", path.read_text("utf-8", errors="replace"))
        if FIXTURE in text and GOLDEN in text:
            named.append(path.relative_to(root).as_posix())
    return named


#: Every sibling checked: miWorkbench 050 (050-1) and miServer 046 landed on their mains
#: (2026-12-10; 024_FTASKS 7.1 and 9.2), so both are plain assertions.
CHECKED = [
    pytest.param(siblings.MIWORKBENCH, id=siblings.MIWORKBENCH.name),
    pytest.param(siblings.MISERVER, id=siblings.MISERVER.name),
]


@pytest.mark.parametrize("sibling", CHECKED)
def test_the_siblings_stale_lens_tests_name_the_fixture(sibling: siblings.Sibling) -> None:
    located = siblings.locate(sibling)
    tests = located.path / TEST_ROOTS[sibling]
    if not tests.is_dir():
        siblings.absent(
            siblings.not_checked_out(sibling, located, "its stale-lens tests are not checked")
        )
    named = _naming_tests(tests)
    assert named, (
        f"no test under {sibling.name}'s {TEST_ROOTS[sibling]} names miForge's {FIXTURE}/ and "
        f"{GOLDEN}: its identity code is not tested on the identity miForge serves"
    )
