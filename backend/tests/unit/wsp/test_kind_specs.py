"""Feature 025 (FR-025.1, FR-025.3, FR-025.6; FTID IC-1, IC-2): the per-kind table, the import's
per-kind manifest checks and the ``WSP_JLENS_ENABLED`` runtime setting.

Negative controls: M1 (drop ``jlens_layers`` from ``BUNDLE_KINDS``) and M14 (drop the setting check
in ``bundles.check_kind``), recorded in ``0xcc/reviews/025_implementation_controls_2026-12-18.md``.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from typing import Any

import pytest

from core import runtime_settings
from core.errors import Refusal
from core.settings_catalog import GROUP_OF, info_for
from wsp import bundles
from wsp.models import BUNDLE_KINDS, JLENS_KINDS, KIND_SPECS, LENS_LAYER_PREFIX
from wsp.settings import WSPSettings
from wsp.weight_ops import lens as lens_math

HEX = "a" * 64


@pytest.fixture()
def jlens_on() -> Iterator[None]:
    runtime_settings.apply({"wsp_jlens_enabled": True})
    yield
    runtime_settings.reset()


@pytest.fixture(autouse=True)
def _clean() -> Iterator[None]:
    runtime_settings.reset()
    yield
    runtime_settings.reset()


def manifest(kind: str) -> dict[str, Any]:
    layers = [3, 7]
    lens = [
        {"name": f"lens_layer.{n}", "editable": kind == "jlens_layers", "shape": [4, 4]}
        for n in layers
    ]
    fixed = [
        {"name": "unembedding", "editable": False, "shape": [9, 4]},
        {"name": "final_norm", "editable": False, "shape": [4]},
    ]
    watch = [
        {"name": "watchlist_directions", "editable": True, "shape": [2, 2, 4]},
        {"name": "watchlist_thresholds", "editable": True, "shape": [2]},
    ]
    spec = KIND_SPECS[kind]
    return {
        "bundle_kind": kind,
        "identity": {
            "artifact_kind": spec.artifact_kind,
            "layer": layers[0],
            "layers": layers,
            "lens_sha256": HEX,
            "lens_recipe_sha256": None,
            "weights_identity": None,
        },
        "function": {"kind": spec.function_kind},
        "tensors": lens + fixed + (watch if kind == "jlens_watchlist" else []),
    }


def test_the_table_names_exactly_the_bundle_kinds() -> None:
    assert set(KIND_SPECS) == set(BUNDLE_KINDS)
    assert set(JLENS_KINDS) == {"jlens_layers", "jlens_watchlist"} <= set(BUNDLE_KINDS)
    assert lens_math.LENS_LAYER_PREFIX == LENS_LAYER_PREFIX


def test_the_editable_sets_are_pd_025_4() -> None:
    layers, watch = KIND_SPECS["jlens_layers"], KIND_SPECS["jlens_watchlist"]
    assert layers.is_editable("lens_layer.12")
    assert not layers.is_editable("unembedding") and not layers.is_editable("final_norm")
    assert not layers.is_editable("lens_layer.") and not layers.is_editable("lens_layer.x")
    assert watch.is_editable("watchlist_thresholds") and watch.is_editable("watchlist_directions")
    assert not watch.is_editable("lens_layer.3") and not watch.is_editable("unembedding")
    assert layers.verdict_family == "fidelity" and watch.verdict_family == "classifier"


@pytest.mark.parametrize("kind", JLENS_KINDS)
def test_a_lens_kind_is_refused_while_the_setting_is_off(kind: str) -> None:
    with pytest.raises(Refusal) as caught:
        bundles.check_kind(manifest(kind), WSPSettings())
    assert caught.value.code == "wsp_phase_not_enabled"
    assert "WSP_JLENS_ENABLED" in caught.value.message


@pytest.mark.parametrize("kind", JLENS_KINDS)
def test_a_lens_kind_passes_once_the_operator_turns_it_on(kind: str, jlens_on: None) -> None:
    bundles.check_kind(manifest(kind), WSPSettings())


def test_the_setting_is_runtime_writable_and_described() -> None:
    from core.config import RUNTIME_KEYS, Settings

    assert "wsp_jlens_enabled" in RUNTIME_KEYS
    assert Settings.model_fields["wsp_jlens_enabled"].default is False
    assert info_for("wsp_jlens_enabled").effect == "now"
    assert GROUP_OF["wsp_jlens_enabled"] == "jobs"


@pytest.mark.parametrize(
    ("kind", "mutate", "word"),
    [
        ("jlens_layers", lambda m: m["identity"].pop("layers"), "layers"),
        ("jlens_layers", lambda m: m["identity"].update(artifact_kind="probe"), "artifact_kind"),
        ("jlens_layers", lambda m: m["function"].update(kind="linear_probe/v1"), "function"),
        ("jlens_layers", lambda m: m["tensors"][2].update(editable=True), "unembedding"),
        ("jlens_watchlist", lambda m: m["tensors"][0].update(editable=True), "lens_layer.3"),
        (
            "jlens_layers",
            lambda m: m["tensors"].append({"name": "weight", "editable": True}),
            "weight",
        ),
        ("jlens_layers", lambda m: m["identity"].update(layers=[3, 8]), "layers"),
        ("jlens_layers", lambda m: m["identity"].update(layer=7), "layers"),
    ],
    ids=[
        "identity-missing-layers",
        "wrong-artifact-kind",
        "wrong-function-kind",
        "unembedding-marked-editable",
        "watchlist-lens-marked-editable",
        "probe-tensor-in-a-lens",
        "layers-not-the-tensors",
        "layer-not-the-first",
    ],
)
def test_a_manifest_shaped_against_its_kind_is_refused(
    kind: str, mutate: Any, word: str, jlens_on: None
) -> None:
    m = copy.deepcopy(manifest(kind))
    mutate(m)
    with pytest.raises(Refusal) as caught:
        bundles.check_kind(m, WSPSettings())
    assert caught.value.code == "wsp_bundle_invalid"
    assert word in caught.value.message


def test_a_probe_bundle_carrying_a_lens_field_is_refused() -> None:
    m = {
        "bundle_kind": "linear_probe",
        "identity": {"artifact_kind": "probe", "layer": 3, "lens_sha256": HEX},
        "function": {"kind": "linear_probe/v1"},
        "tensors": [{"name": "weight", "editable": True}],
    }
    with pytest.raises(Refusal) as caught:
        bundles.check_kind(m, WSPSettings())
    assert "lens_sha256" in caught.value.message


# --------------------------------------------------------------------------------------
# Feature 034 (FR-034.1, FR-034.2; FTID IC-2; FTASKS 1.2): templates, baselines, the MLP row
# --------------------------------------------------------------------------------------

import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

from wsp import verdict  # noqa: E402

FIVE = ("logistic_regression", "lda", "diff_of_means", "threshold_recut", "affine_recalibration")
#: Every kind that existed before 034, transcribed here (not read from the module): a change to
#: any of them is red. ``sae`` lists the five classifier baselines because ``build_request``
#: admits them for it today (the FTID's ``()`` was wrong for the live tree; kept as five).
BEFORE_034 = {
    "linear_probe": (
        {"weight", "bias", "mean", "std", "attention_query"},
        {"weight", "bias", "attention_query"},
        FIVE,
    ),
    "sae": (
        {"W_enc", "b_enc", "W_dec", "b_dec", "threshold", "log_threshold"},
        {"W_enc", "b_enc", "W_dec", "b_dec", "threshold", "log_threshold"},
        FIVE,
    ),
    "jlens_layers": (
        {"lens_layer.", "unembedding", "final_norm"},
        {"lens_layer."},
        verdict.FIDELITY_BASELINES,
    ),
    "jlens_watchlist": (
        {
            "watchlist_directions",
            "watchlist_thresholds",
            "lens_layer.",
            "unembedding",
            "final_norm",
        },
        {"watchlist_directions", "watchlist_thresholds"},
        ("threshold_recut", "diff_of_means"),
    ),
}


@pytest.mark.parametrize("kind", sorted(BEFORE_034))
def test_every_existing_kind_is_unchanged_by_034(kind: str) -> None:
    roles, editable, baselines = BEFORE_034[kind]
    spec = KIND_SPECS[kind]
    assert spec.roles == frozenset(roles)
    assert spec.editable == frozenset(editable)
    assert tuple(spec.baselines) == tuple(baselines)
    assert not spec.templated()
    # And the verdict module's own tables say the same (classifier: refits + operating points).
    if kind in verdict.CLASSIFIER_BASELINES:
        refits, operating = verdict.CLASSIFIER_BASELINES[kind]
        assert set(spec.baselines) == set(refits) | set(operating)
    else:
        assert tuple(spec.baselines) == verdict.FIDELITY_BASELINES


def test_the_mlp_row_is_ftdd_6_2() -> None:
    spec = KIND_SPECS["mlp_probe"]
    assert spec.templated() and spec.setting == "wsp_mlp_enabled"
    assert spec.verdict_family == "classifier" and spec.function_kind == "mlp_probe/v1"
    assert "mlp_refit" in spec.baselines
    assert set(FIVE) <= set(spec.baselines)
    for read_only in ("mean", "std"):
        assert spec.has_role(read_only) and not spec.is_editable(read_only)


@pytest.mark.parametrize(
    "name",
    [
        "layers.01.weight",
        "layers.-1.weight",
        "layers.0.weights",
        "barrier.0.mean",
        "layers.0.norm.gamma",
        "layers..weight",
        "layers.0.weight.",
        "xlayers.0.weight",
        "layers.0.bias\n",
        "layers.٣.weight",  # a non-ASCII digit
    ],
)
def test_has_role_refuses_near_misses(name: str) -> None:
    assert not KIND_SPECS["mlp_probe"].has_role(name)
    assert not KIND_SPECS["mlp_probe"].is_editable(name)


@pytest.mark.parametrize(
    "name",
    ["layers.0.weight", "layers.1000.weight", "layers.7.norm.bias", "layers.12345678901.bias"],
)
def test_has_role_admits_any_layer_index_without_a_digit_cap(name: str) -> None:
    assert KIND_SPECS["mlp_probe"].has_role(name) and KIND_SPECS["mlp_probe"].is_editable(name)


def _schema_name_pattern() -> re.Pattern[str]:
    root = Path(__file__).resolve().parents[4] / "docs" / "schemas"
    schema = json.loads((root / "miforge-wsp-bundle-v1.json").read_text(encoding="utf-8"))
    patterns = [
        branch["pattern"]
        for branch in schema["$defs"]["TensorEntry"]["properties"]["name"]["anyOf"]
        if "layers" in branch.get("pattern", "")
    ]
    assert len(patterns) == 1, patterns
    return re.compile(patterns[0])


def _candidates() -> list[str]:
    suffixes = ["weight", "bias", "norm.weight", "norm.bias", "weights", "norm.gamma", "norm", ""]
    indices = ["0", "1", "9", "10", "1000", "01", "-1", "x", "", "00"]
    names = [f"layers.{i}.{s}" for i in indices for s in suffixes]
    return [*names, "weight", "layers", "layers.0", "barrier.0.layers.0.weight", "mean"]


def test_the_templates_and_the_schema_pattern_name_the_same_tensors() -> None:
    """FR-034.1: the kind table is the only place a role is spelled; the schema's name pattern
    agrees with it on every candidate (barrier and standardisation names set aside: those are
    034-B's and the exact roles')."""
    spec = KIND_SPECS["mlp_probe"]
    templates = frozenset(r for r in spec.roles if "{" in r)
    pattern = _schema_name_pattern()
    agree = 0
    for name in _candidates():
        if name.startswith("barrier."):
            continue
        by_template = spec.has_role(name, templates)
        by_schema = pattern.fullmatch(name) is not None and name not in spec.roles
        assert by_template == by_schema, name
        agree += by_template
    assert agree == 4 * 5  # four suffixes over the five canonical indices


def _mlp_manifest(tmp_path: Any) -> dict[str, Any]:
    from wsp.fixture_bundle import make_mlp_bundle

    return copy.deepcopy(make_mlp_bundle(tmp_path).manifest)


@pytest.fixture()
def mlp_on() -> Iterator[None]:
    runtime_settings.apply({"wsp_mlp_enabled": True})
    yield
    runtime_settings.reset()


def test_the_mlp_fixture_passes_check_kind(tmp_path: Any, mlp_on: None) -> None:
    bundles.check_kind(_mlp_manifest(tmp_path), WSPSettings())


def test_a_linear_bundle_carrying_a_layer_tensor_is_refused_by_name(tmp_path: Any) -> None:
    from wsp.fixture_bundle import make_bundle

    m = copy.deepcopy(make_bundle(tmp_path).manifest)
    m["tensors"].append(
        {"name": "layers.0.weight", "shape": [1, 8], "dtype": "float32", "editable": True}
    )
    with pytest.raises(Refusal) as caught:
        bundles.check_kind(m, WSPSettings())
    assert caught.value.code == "wsp_bundle_invalid"
    assert caught.value.details["name"] == "layers.0.weight"


def test_an_mlp_bundle_carrying_a_linear_weight_is_refused_by_name(
    tmp_path: Any, mlp_on: None
) -> None:
    m = _mlp_manifest(tmp_path)
    m["tensors"].append({"name": "weight", "shape": [8], "dtype": "float32", "editable": True})
    with pytest.raises(Refusal) as caught:
        bundles.check_kind(m, WSPSettings())
    assert caught.value.code == "wsp_bundle_invalid"
    assert caught.value.details["name"] == "weight"
