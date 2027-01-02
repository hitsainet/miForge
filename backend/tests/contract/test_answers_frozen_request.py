"""The frozen-request answer (``schemas.answers_wsp_ops.WspValidateFrozenRequest``) names every
field of the run contract's ``FrozenRequest`` (034-B: ``barrier_objective``; revisions 8 to 10
fields it had fallen behind on: ``objective``, ``scope``, ``guards``, ``min_gain_pp``,
``action_limits``, ``fitting``, ``author``, ``target_weights_identity``). Its nested models name
their contract objects' fields too, by their wire names (``from``, not ``from_``).

Control: a field removed from the answer model turns the first test red (recorded in the 034-B
FTASKS progress log)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from schemas.answers_wsp_ops import (
    WspValidateActionLimits,
    WspValidateAuthor,
    WspValidateFrozenRequest,
    WspValidateGuard,
    WspValidateScope,
)

RUN = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "miforge-wsp-run-v1.json"


def _defs() -> dict[str, Any]:
    return dict(json.loads(RUN.read_text(encoding="utf-8"))["$defs"])


def _wire_names(model: type[BaseModel]) -> set[str]:
    return {field.alias or name for name, field in model.model_fields.items()}


def test_the_frozen_request_answer_names_every_frozen_request_field() -> None:
    assert _wire_names(WspValidateFrozenRequest) == set(_defs()["FrozenRequest"]["properties"])


@pytest.mark.parametrize(
    ("model", "path"),
    [
        (WspValidateGuard, ("Guard",)),
        (WspValidateScope, ("Scope",)),
        (WspValidateActionLimits, ("FrozenRequest", "properties", "action_limits")),
        (WspValidateAuthor, ("FrozenRequest", "properties", "author")),
    ],
)
def test_each_nested_model_names_its_contract_objects_fields(
    model: type[BaseModel], path: tuple[str, ...]
) -> None:
    node: Any = _defs()
    for key in path:
        node = node[key]
    assert _wire_names(model) == set(node["properties"])


def test_a_guards_from_reads_by_its_wire_name() -> None:
    guard = WspValidateGuard.model_validate(
        {"metric": "auroc", "set": "eval", "tolerance": 0.0, "from": "default"}
    )
    assert guard.from_ == "default"
