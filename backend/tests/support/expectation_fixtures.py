"""Rule expectations for a run that has test or retention sets  (2026-12-21).

A run with an evaluation set and no expectation is refused ``evaluation_expectation_missing``
at validation and at run time. A fixture that gives a run sets gives it these too.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from services.selectors.hashing import canonical_config_bytes


def rule_expectation(name: str) -> dict[str, Any]:
    """A rule selector expectation (non-empty completion), with its local config_sha256."""
    config: dict[str, Any] = {
        "name": name,
        "kind": "rule",
        "expression": json.dumps({"min_length": 1}, separators=(",", ":")),
    }
    config["config_sha256"] = hashlib.sha256(canonical_config_bytes(config)).hexdigest()
    return {"form": "selector", "source": "pack", "config": config}


#: Both kinds' expectations, to merge into a scoring block.
EXPECTATIONS: dict[str, Any] = {
    "test_expectation": rule_expectation("fixture-test-nonempty"),
    "retention_expectation": rule_expectation("fixture-retention-nonempty"),
}
