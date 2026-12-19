"""FR-026.16 / FTASKS 3.5: the committed fixture fold is a valid miForge checkpoint that names its
base, carries a fold's ``applied_patch``, and holds exactly ``M W`` of the base's layer-0 writes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from core.canonical import sha256_of_file
from services import stale_lens
from services.checkpoints import manifest
from services.reindex import fold_id_of
from training.runtypes import fold
from wsp.weight_ops.st_io import read_safetensors

REPO = Path(__file__).resolve().parents[3]
FIXTURE = REPO / "docs" / "schemas" / "examples" / "fold"
BASE = REPO / "docs" / "schemas" / "examples" / "weights-identity" / "checkpoint"
sys.path.insert(0, str(REPO / "backend" / "scripts"))
import write_fold_fixture as writer  # noqa: E402


@pytest.mark.parametrize("role", ["fold", "control"])
def test_each_fixture_is_a_valid_checkpoint_naming_its_base(role: str) -> None:
    doc = manifest.read(FIXTURE / role)
    base = manifest.read(BASE)
    assert doc["parent"] == base["name"]
    assert doc["signal_source"] is None and doc["step"] == 0
    assert doc["applied_patch"]["role"] == role
    assert doc["applied_patch"]["provider"] == fold.PROVIDER
    assert fold_id_of(doc) == doc["run_id"]
    assert doc["weights_sha256"] == sha256_of_file(FIXTURE / role / "model.safetensors")
    assert doc["weights_sha256"] != base["weights_sha256"]
    value, reason, _ = stale_lens.boundary(
        kind="checkpoint",
        step=0,
        parent=doc["parent"],
        own_hash=doc["weights_sha256"],
        parent_hash=base["weights_sha256"],
        merged=False,
        folded=fold_id_of(doc) is not None,
        base_model=doc["base_model"],
    )
    assert (value, reason) == (True, "folded")


@pytest.mark.parametrize("role", ["fold", "control"])
def test_the_fixture_holds_m_times_the_bases_writes(role: str) -> None:
    d, c = writer.directions()
    directions = d if role == "fold" else c
    assert fold.directions_sha256(directions) == (
        manifest.read(FIXTURE / role)["applied_patch"]["intervention"]["directions_sha256"]
    )
    a, b = fold.linear_map("projective_ablation", directions)
    base = read_safetensors(BASE / "model.safetensors")
    folded = read_safetensors(FIXTURE / role / "model.safetensors")
    changed = {n for n in base if not np.array_equal(base[n].bits, folded[n].bits)}
    writes = {"model.layers.0.self_attn.o_proj.weight", "model.layers.0.mlp.down_proj.weight"}
    assert changed == writes
    for name in writes:
        expected = fold.apply_map(a, b, base[name].values64())
        # bfloat16 storage: one rounding of the float64 fold (cross-processor tolerance).
        np.testing.assert_allclose(folded[name].values64(), expected, rtol=1e-2, atol=1e-2)
