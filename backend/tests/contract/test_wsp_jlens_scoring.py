"""Feature 025 (FR-025.11; FTASKS 4.1): the J-Lens scoring request.

``miworkbench-wsp-scoring-v1.json`` (vendored byte-identical from miWorkbench 056, ``139b18ac1``)
defines ``jlens_request``. ``evaluate.build_jlens_request`` builds one per lens kind that the
vendored part validates, naming the parent, the candidate, a control and both of the kind's
baselines. Control M7."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from wsp import evaluate

SCORING = (
    Path(__file__).resolve().parents[3] / "docs" / "schemas" / "miworkbench-wsp-scoring-v1.json"
)
PATCH = {"manifest": {"kind": "miforge.wsp-patch/v1"}, "edit_npz_b64": "UEsDBA=="}
HELDOUT = {
    "owner": "miworkbench",
    "sets": [
        {"name": "eval", "view_id": "v1", "role": "eval", "rows": 40, "row_ids_sha256": "d" * 64}
    ],
}


def _validator() -> Draft202012Validator:
    return Draft202012Validator(json.loads(SCORING.read_text())["jlens_request"])


@pytest.mark.parametrize(
    ("kind", "baselines"),
    [
        ("jlens_layers", {"baseline:refit", "baseline:logit_lens"}),
        ("jlens_watchlist", {"baseline:diff_of_means", "baseline:threshold_recut"}),
    ],
)
def test_the_request_validates_and_names_every_head(kind: str, baselines: set[str]) -> None:
    heldout = HELDOUT
    run = SimpleNamespace(run_id="wsp_abc", request={"primary_sets": ["eval"], "change_limits": {}})
    candidate = SimpleNamespace(patch_sha256="c" * 64)
    manifest = {
        "bundle_kind": kind,
        "bundle_id": "wsb_0123456789ab",
        "bundle_sha256": "b" * 64,
        "heldout_ref": heldout,
    }
    request = evaluate.build_jlens_request(run, candidate, manifest, PATCH, PATCH)  # type: ignore[arg-type]
    errors = [e.message for e in _validator().iter_errors(request)]
    assert errors == []
    labels = [h["label"] for h in request["heads"]]
    assert labels[:3] == ["parent", "candidate", "control"]
    assert set(labels[3:]) == baselines
    assert request["heads"][1]["patch"] == PATCH and "patch" not in request["heads"][0]
