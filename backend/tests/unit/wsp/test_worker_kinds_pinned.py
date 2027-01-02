"""Feature 034 (FTASKS 2.3; FTID IC-1, §3.6): the worker's kind table is the backend's, restated.

The worker imports nothing from ``wsp`` (FTDD §6.1's fence), so ``wsp_worker/kinds.py`` holds
literals. These tests pin every table to the live ``wsp.models.KIND_SPECS`` and
``wsp.freeze.KIND_TOOLS`` objects (never their source text), so a kind or role added on one side
only is red here.
"""

from __future__ import annotations

import pytest

from wsp import freeze
from wsp.models import BUNDLE_KINDS, INDEX, JLENS_KINDS, KIND_SPECS
from wsp_worker import bundle as worker_bundle
from wsp_worker import kinds


def test_the_bundle_kinds_and_function_kinds_are_the_backends() -> None:
    assert set(kinds.BUNDLE_FUNCTIONS) == set(BUNDLE_KINDS) == set(KIND_SPECS)
    for kind, spec in KIND_SPECS.items():
        assert kinds.BUNDLE_FUNCTIONS[kind] == spec.function_kind
    assert set(kinds.FUNCTION_KINDS) == {s.function_kind for s in KIND_SPECS.values()}
    assert tuple(kinds.LENS_KINDS) == tuple(JLENS_KINDS)
    assert worker_bundle.LENS_KINDS is kinds.LENS_KINDS
    assert kinds.INDEX == INDEX


@pytest.mark.parametrize("kind", sorted(KIND_SPECS))
def test_roles_and_editable_roles_are_the_backends(kind: str) -> None:
    assert kinds.ROLES[kind] == KIND_SPECS[kind].roles
    assert kinds.EDITABLE[kind] == KIND_SPECS[kind].editable


def test_the_tool_table_is_freezes() -> None:
    assert kinds.KIND_TOOLS == freeze.KIND_TOOLS


@pytest.mark.parametrize(
    "name",
    [
        "layers.0.weight",
        "layers.12.bias",
        "layers.3.norm.weight",
        "layers.01.weight",
        "layers.-1.weight",
        "layers.0.weights",
        "layers..weight",
        "mean",
        "weight",
        "lens_layer.4",
        "lens_layer.04",
        "attention_query",
    ],
)
@pytest.mark.parametrize("kind", sorted(KIND_SPECS))
def test_the_worker_matches_a_role_exactly_as_the_backend(kind: str, name: str) -> None:
    spec = KIND_SPECS[kind]
    assert kinds.has_role(kinds.ROLES[kind], name) == spec.has_role(name)
    assert kinds.has_role(kinds.EDITABLE[kind], name) == spec.is_editable(name)


def test_head_tensor_names_cover_every_layer_of_an_mlp_head() -> None:
    function = {"kind": "mlp_probe/v1", "mlp_probe": {"widths": [4, 3]}}
    present = ["layers.0.weight", "layers.2.bias", "layers.1.norm.bias", "junk", "weight"]
    assert kinds.head_tensor_names(function, present) == (
        "attention_query",
        "layers.0.weight",
        "layers.1.norm.bias",
        "layers.2.bias",
        "mean",
        "std",
    )
    assert kinds.output_layer(function) == ("layers.2.weight", "layers.2.bias")
