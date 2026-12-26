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
