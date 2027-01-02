"""Review 025 R1 (findings 3 and 4): the editor-is-subject check fails closed, and every half of
the J-Lens split mapping is pinned."""

from __future__ import annotations

from typing import Any

import pytest

from core.errors import Refusal
from wsp.freeze import JLENS_SPLIT_MARKS, check_editor_not_subject, check_split_mapping


def _identity(**changes: Any) -> dict[str, Any]:
    base = {
        "repo_id": "google/gemma-2-2b",
        "revision": "a" * 40,
        "quantization": None,
        "dtype": "BF16",
        "origin": "hub",
        "weights_sha256": None,
        "base": None,
        "commits_since_load": 0,
        "unrecorded": {},
    }
    return {**base, **changes}


def _bundle(identity: dict[str, Any] | None) -> dict[str, Any]:
    return {"identity": {"model": "google/gemma-2-2b", "weights_identity": identity}}


def _refused(bundle: dict[str, Any], endpoint: dict[str, Any]) -> bool:
    try:
        check_editor_not_subject(bundle, {"id": "e1", **endpoint})
    except Refusal as refused:
        assert refused.code == "wsp_editor_is_subject"
        return True
    return False


def test_a_not_checked_comparison_falls_back_to_the_model_name() -> None:
    """The lens has no revision, so compare() says not_checked; the names still match."""
    lens = _identity(revision=None)
    endpoint = {"model": "Gemma-2-2b", "weights_identity": _identity()}
    assert _refused(_bundle(lens), endpoint)


def test_a_stale_comparison_falls_back_to_the_model_name() -> None:
    endpoint = {"model": "gemma-2-2b", "weights_identity": _identity(revision="b" * 40)}
    assert _refused(_bundle(_identity()), endpoint)


@pytest.mark.parametrize(
    "changes", [{"dtype": "FP32"}, {"quantization": "Q4"}, {"dtype": "FP16", "quantization": "Q8"}]
)
def test_the_same_repo_is_the_subject_whatever_the_dtype_or_quantization(
    changes: dict[str, Any],
) -> None:
    endpoint = {"model": "my-local-alias", "weights_identity": _identity(**changes)}
    assert _refused(_bundle(_identity()), endpoint)


def test_the_same_base_is_the_subject() -> None:
    lens = _identity(base="google/gemma-2-2b")
    endpoint = {
        "model": "fine-tune",
        "weights_identity": _identity(repo_id="me/fine-tune", base="google/gemma-2-2b"),
    }
    assert _refused(_bundle(lens), endpoint)


def test_an_editor_serving_the_lensed_models_base_is_the_subject() -> None:
    """The lens describes a fine-tune; the editor serves the fine-tune's base model."""
    lens = _identity(repo_id="me/gemma-tuned", base="google/gemma-2-2b")
    bundle = {"identity": {"model": "me/gemma-tuned", "weights_identity": lens}}
    endpoint = {"model": "served", "weights_identity": _identity(dtype="FP32")}
    assert _refused(bundle, endpoint)


def test_another_model_is_not_the_subject() -> None:
    endpoint = {"model": "qwen-7b", "weights_identity": _identity(repo_id="Qwen/Qwen-7B")}
    assert not _refused(_bundle(_identity()), endpoint)


# ----------------------------------------------------------------------------- split mapping

HELD_OUT = sorted(s for s, m in JLENS_SPLIT_MARKS.items() if m == "wsp_heldout")


def _splits_bundle(split: str, mark: str, used_as: str) -> dict[str, Any]:
    return {
        "heldout_ref": {"sets": [{"name": "eval"}, {"name": "real"}]},
        "jlens_splits": [{"split": split, "wsp_mark": mark, "used_as": used_as}],
    }


@pytest.mark.parametrize("split", HELD_OUT)
def test_a_correct_mark_used_as_practice_is_refused(split: str) -> None:
    """Finding 4 (M3 survived): the mark is right but the split is used as practice."""
    with pytest.raises(Refusal) as refused:
        check_split_mapping(_splits_bundle(split, "wsp_heldout", "practice"))
    assert refused.value.code == "wsp_jlens_split_mismatch"
    assert refused.value.details is not None and refused.value.details["split"] == split


@pytest.mark.parametrize("split", HELD_OUT)
def test_a_correct_mark_used_as_a_set_the_bundle_lacks_is_refused(split: str) -> None:
    with pytest.raises(Refusal) as refused:
        check_split_mapping(_splits_bundle(split, "wsp_heldout", "no_such_set"))
    assert refused.value.code == "wsp_jlens_split_mismatch"


@pytest.mark.parametrize("split", HELD_OUT)
def test_a_correct_mark_used_as_a_held_out_set_passes(split: str) -> None:
    check_split_mapping(_splits_bundle(split, "wsp_heldout", "real"))


def test_threshold_fit_used_as_a_held_out_set_is_refused() -> None:
    with pytest.raises(Refusal) as refused:
        check_split_mapping(_splits_bundle("threshold_fit", "wsp_practice", "eval"))
    assert refused.value.code == "wsp_jlens_split_mismatch"
    assert refused.value.details is not None and refused.value.details["split"] == "threshold_fit"


def test_threshold_fit_used_as_practice_passes() -> None:
    check_split_mapping(_splits_bundle("threshold_fit", "wsp_practice", "practice"))
