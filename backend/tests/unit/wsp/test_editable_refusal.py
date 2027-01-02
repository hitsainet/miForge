"""``runs.refuse_non_editable``: the bundle's ``editable`` flags, enforced by the backend (review
OR1-016-2). The intake and the two patch routes call it; their integration tests pin the calls."""

from __future__ import annotations

from typing import Any

import pytest

from core.errors import Refusal
from wsp.runs import refuse_non_editable

BUNDLE = {
    "tensors": [
        {"name": "weight", "editable": True},
        {"name": "bias", "editable": True},
        {"name": "mean", "editable": False},
        {"name": "std", "editable": False},
    ]
}


def _patch(*tensors: dict[str, Any]) -> dict[str, Any]:
    return {"tensors": list(tensors)}


def test_editable_changes_pass() -> None:
    refuse_non_editable(BUNDLE, _patch({"name": "weight", "changed_entries": 3}))
    # An entry that changes nothing is not an edit.
    refuse_non_editable(BUNDLE, _patch({"name": "mean", "changed_entries": 0}))


@pytest.mark.parametrize(
    "tensor",
    [
        {"name": "mean", "changed_entries": 1},
        {"name": "std", "changed_entries": 0, "append": {"rows": 1}},
        {"name": "not_in_the_bundle", "changed_entries": 1},
    ],
    ids=["non-editable", "append-only", "unlisted"],
)
def test_a_change_to_a_tensor_not_marked_editable_is_refused(tensor: dict[str, Any]) -> None:
    with pytest.raises(Refusal) as caught:
        refuse_non_editable(BUNDLE, _patch({"name": "weight", "changed_entries": 1}, tensor))
    assert caught.value.code == "wsp_change_limit_exceeded"
    assert caught.value.details == {"kind": "frozen_tensor", "tensors": [tensor["name"]]}


def test_a_truthy_flag_that_is_not_true_is_not_editable() -> None:
    bundle = {"tensors": [{"name": "weight", "editable": "false"}]}
    with pytest.raises(Refusal):
        refuse_non_editable(bundle, _patch({"name": "weight", "changed_entries": 1}))


# Feature 025 (FR-025.6, FTID IC-2): the kind's editable set, whatever the manifest's flags say.
LENS = {
    "bundle_kind": "jlens_watchlist",
    "tensors": [
        {"name": "lens_layer.3", "editable": True},  # a forged flag: the kind still refuses it
        {"name": "watchlist_thresholds", "editable": True},
        {"name": "watchlist_directions", "editable": True},
    ],
}


def test_a_watchlist_repair_that_edits_the_lens_is_refused_by_name() -> None:
    with pytest.raises(Refusal) as caught:
        refuse_non_editable(
            LENS,
            _patch(
                {"name": "watchlist_thresholds", "changed_entries": 2},
                {"name": "lens_layer.3", "changed_entries": 1},
            ),
        )
    assert caught.value.code == "wsp_patch_outside_editable_set"
    assert caught.value.details["tensors"] == ["lens_layer.3"]
    assert "lens_layer.3" in caught.value.message


def test_a_watchlist_repair_of_thresholds_and_directions_passes() -> None:
    refuse_non_editable(
        LENS,
        _patch(
            {"name": "watchlist_thresholds", "changed_entries": 2},
            {"name": "watchlist_directions", "changed_entries": 8},
        ),
    )


def test_a_lens_repair_that_edits_the_unembedding_is_refused() -> None:
    bundle = {
        "bundle_kind": "jlens_layers",
        "tensors": [
            {"name": "lens_layer.3", "editable": True},
            {"name": "unembedding", "editable": True},
        ],
    }
    refuse_non_editable(bundle, _patch({"name": "lens_layer.3", "changed_entries": 4}))
    with pytest.raises(Refusal) as caught:
        refuse_non_editable(bundle, _patch({"name": "unembedding", "changed_entries": 1}))
    assert caught.value.code == "wsp_patch_outside_editable_set"
