"""Every checkpoint-manifest property says who writes it  (2026-12-23).

miServer vendors ``docs/schemas/checkpoint-manifest-v1.json`` and refuses, at startup, a schema
with a property marked neither "Written by the trainer." nor the WRITER sentence
(``miserver/services/checkpoint_manifest.py``). ``imported_from`` shipped marked "Written by
miForge.", so miServer's re-vendor went red with SchemaOwnershipError. The producer checks the
same rule, so the mistake is caught here before any consumer copies it.
"""

from __future__ import annotations

import json
from pathlib import Path

SCHEMA = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "checkpoint-manifest-v1.json"
TRAINER = "Written by the trainer."
WRITER = (
    "Written by whichever process writes the checkpoint — miForge by default, "
    "miServer in the section 5.10 mode."
)
UNMARKED = {"kind", "schema_version"}


def test_every_property_names_its_writer() -> None:
    schema = json.loads(SCHEMA.read_text())
    properties = schema["$defs"]["CheckpointManifestV1"]["properties"]
    assert len(properties) > len(UNMARKED), "no properties read: has the schema's layout changed?"
    unowned = sorted(
        name
        for name, prop in properties.items()
        if name not in UNMARKED
        and not str(prop.get("description", "")).startswith(TRAINER)
        and WRITER not in str(prop.get("description", ""))
    )
    assert unowned == [], unowned
