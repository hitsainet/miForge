"""miForge's serializer produces the golden identity file byte for byte  (024 FR-024.4; M4).

``docs/schemas/examples/weights-identity/expected-identity.json`` is the shared authority for the
fixture's identity: miForge serializes each artifact to it here, and miServer 046 asserts the
identity it serves after loading the same fixture equals it (no app imports another's code).
Canonical JSON (sorted keys, no whitespace, trailing newline; PD-024-10), compared as **bytes**:
a parsed comparison would not see a key-order drift.
"""

from __future__ import annotations

from pathlib import Path

from core.canonical import canonical_bytes
from services import weights_identity

FIXTURE = Path(__file__).resolve().parents[3] / "docs/schemas/examples/weights-identity"


def test_identity_golden_bytes() -> None:
    produced = {
        "checkpoint": weights_identity.identity_for_checkpoint(FIXTURE / "checkpoint"),
        "adapter": weights_identity.identity_for_adapter(FIXTURE / "adapter"),
    }
    golden = (FIXTURE / "expected-identity.json").read_bytes()
    assert canonical_bytes(produced) + b"\n" == golden


def test_each_identity_is_canonical_on_its_own() -> None:
    """``weights_identity.canonical`` is the form a single identity is compared in (M4)."""
    import json

    golden = json.loads((FIXTURE / "expected-identity.json").read_bytes())
    produced = weights_identity.identity_for_checkpoint(FIXTURE / "checkpoint")
    assert weights_identity.canonical(produced) == canonical_bytes(golden["checkpoint"]) + b"\n"
    assert weights_identity.canonical(produced).startswith(b'{"base":null,"commits_since_load":0')
