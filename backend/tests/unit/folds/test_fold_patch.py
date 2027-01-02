"""FR-026.6, .7, .10: the low-rank patch is exact, replays to the same bytes, and the fold is a new
checkpoint with ``applied_patch``; the parent is unchanged (NC M5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.canonical import sha256_of_file
from services.checkpoints import manifest
from training.runtypes import fold
from wsp.weight_ops.patch import apply_patch
from wsp.weight_ops.st_io import read_safetensors

GATE = {
    "model_id": "llama",
    "decision": "go",
    "rationale": "r",
    "blocking": False,
    "has_bands": True,
    "gate": {"state": "go"},
    "decided_at": "2026-12-17T20:11:00Z",
}


def _facts(d: Path) -> fold.ModelFacts:
    return fold.ModelFacts.read(d, list(read_safetensors(d / "model.safetensors")))


def _dirs(seed: int = 1, r: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return fold.unit_directions([rng.normal(size=16) for _ in range(r)])


def _intervention(scope: fold.Scope) -> fold.Intervention:
    return fold.Intervention(
        lens_sha256="a" * 64,
        gate=GATE,
        primitive=scope.primitive,
        layer_scope=scope.as_dict(),
        intervention_record_id="r" * 64,
        profile_id="jp_000000000001",
        profile_sha256="c" * 64,
    )


def _write(
    base: Path, tmp: Path, scope: fold.Scope, d: np.ndarray, name: str = "fold_aaaaaaaaaaaa"
) -> fold.FoldWritten:
    return fold.write_fold(
        base,
        fold_id=name,
        role="fold",
        scope=scope,
        facts=_facts(base),
        directions=d,
        intervention=_intervention(scope),
        dest=tmp / "ckpt" / name / "step-000000",
        patch_dest=tmp / "folds" / name / "patch",
        created_at="2026-12-18T01:00:00Z",
    )


@pytest.mark.parametrize(("primitive", "r"), [("projective_ablation", 2), ("coordinate_swap", 2)])
def test_write_outputs_equal_m_times_the_bases(
    llama_base: Path, tmp_path: Path, primitive: str, r: int
) -> None:
    scope = fold.Scope(kind="write", layers=(0, 2), positions="all", primitive=primitive)
    d = _dirs(r=r)
    written = _write(llama_base, tmp_path, scope, d)
    base = read_safetensors(llama_base / "model.safetensors")
    out = read_safetensors(written.directory / "model.safetensors")
    a, b = fold.linear_map(primitive, d)
    x = np.random.default_rng(3).normal(size=(32, 5))
    for layer in (0, 2):
        w = f"model.layers.{layer}.mlp.down_proj.weight"
        expect = fold.apply_map(a, b, base[w].values64() @ x)
        np.testing.assert_allclose(out[w].values64() @ x, expect, rtol=0, atol=1e-4)
    untouched = "model.layers.1.mlp.down_proj.weight"
    assert out[untouched].same_bits(base[untouched])


def test_ablation_removes_the_direction_from_every_write(llama_base: Path, tmp_path: Path) -> None:
    scope = fold.Scope(kind="write", layers=(1,), positions="all", primitive="projective_ablation")
    d = _dirs()
    out = read_safetensors(_write(llama_base, tmp_path, scope, d).directory / "model.safetensors")
    w = out["model.layers.1.self_attn.o_proj.weight"].values64()
    assert np.max(np.abs(d.T @ w)) < 1e-5


def test_replaying_the_patch_reproduces_the_bytes(llama_base: Path, tmp_path: Path) -> None:
    scope = fold.Scope(
        kind="stream",
        layers=(0, 1, 2),
        positions="all",
        primitive="projective_ablation",
        at="layer_input",
    )
    written = _write(llama_base, tmp_path, scope, _dirs())
    _, replayed = apply_patch(written.patch_dir, read_safetensors(llama_base / "model.safetensors"))
    out = read_safetensors(written.directory / "model.safetensors")
    assert all(replayed[n].same_bits(out[n]) for n in out)
    assert "model.embed_tokens.weight" in {
        t["name"]
        for t in __import__("json").loads((written.patch_dir / "patch.json").read_text())["tensors"]
    }


def test_the_manifest_carries_applied_patch_and_validates(llama_base: Path, tmp_path: Path) -> None:
    scope = fold.Scope(kind="write", layers=(0,), positions="all", primitive="projective_ablation")
    written = _write(llama_base, tmp_path, scope, _dirs())
    doc = manifest.read(written.directory)
    assert doc["signal_source"] is None and doc["optimizer"] is None
    assert doc["parent"] == "tiny/llama:base-run:step-5" and doc["step"] == 0
    assert doc["run_id"] == "fold_aaaaaaaaaaaa"
    patch = doc["applied_patch"]
    assert patch["provider"] == "miforge-fold" and patch["role"] == "fold"
    assert patch["intervention"]["gate"]["decision"] == "go"
    assert patch["patch_sha256"] == written.patch_sha256
    assert patch["checkpoint_sha256"] == doc["weights_sha256"]


def test_the_parent_is_unchanged(llama_base: Path, tmp_path: Path) -> None:
    before = {p.name: sha256_of_file(p) for p in llama_base.iterdir()}
    scope = fold.Scope(
        kind="write", layers=(0, 1), positions="all", primitive="projective_ablation"
    )
    _write(llama_base, tmp_path, scope, _dirs())
    assert {p.name: sha256_of_file(p) for p in llama_base.iterdir()} == before


def test_an_interrupted_write_leaves_no_directory(
    llama_base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from services.checkpoints import writer

    def boom(_: Path) -> list[str]:
        raise RuntimeError("interrupted")

    monkeypatch.setattr(writer, "assert_file_set", boom)
    scope = fold.Scope(kind="write", layers=(0,), positions="all", primitive="projective_ablation")
    with pytest.raises(RuntimeError):
        _write(llama_base, tmp_path, scope, _dirs())
    assert not (tmp_path / "ckpt" / "fold_aaaaaaaaaaaa" / "step-000000").exists()


# ---------------------------------------------------------------- R1 (review 2026-12-19)


def _reference_swap(v: np.ndarray, x: np.ndarray) -> np.ndarray:
    """An independent coordinate swap: write ``x`` in the span of ``v = [a b]`` by least squares,
    exchange the two coefficients, keep the residual (miServer's pseudo-inverse exchange)."""
    coef, *_ = np.linalg.lstsq(v, x, rcond=None)
    return x - v @ coef + v @ coef[::-1]


def test_a_swap_fold_matches_the_reference_pseudo_inverse_swap(
    llama_base: Path, tmp_path: Path
) -> None:
    """R1 item 6 (M13): the folded write equals the reference swap of the base's write, not the
    fold's own ``linear_map`` re-applied. Non-orthogonal directions, as the task passes them."""
    rng = np.random.default_rng(5)
    raw = rng.normal(size=(16, 2))
    d = raw / np.linalg.norm(raw, axis=0)
    scope = fold.Scope(kind="write", layers=(1,), positions="all", primitive="coordinate_swap")
    out = read_safetensors(_write(llama_base, tmp_path, scope, d).directory / "model.safetensors")
    base = read_safetensors(llama_base / "model.safetensors")
    for w in ("model.layers.1.self_attn.o_proj.weight", "model.layers.1.mlp.down_proj.weight"):
        expect = _reference_swap(d, base[w].values64())
        np.testing.assert_allclose(out[w].values64(), expect, rtol=0, atol=1e-4)


def _biased_base(tmp_path: Path) -> Path:
    from tests.support import tiny_fold_models
    from tests.unit.folds.conftest import stamp_manifest
    from wsp.weight_ops.st_io import write_safetensors
    from wsp.weight_ops.tensor import from_array

    directory = tiny_fold_models.write(tmp_path / "biased", "llama")
    tensors = tiny_fold_models.tensors("llama")
    rng = np.random.default_rng(11)
    for i in range(tiny_fold_models.LAYERS):
        for m in ("self_attn.o_proj", "mlp.down_proj"):
            tensors[f"model.layers.{i}.{m}.bias"] = rng.normal(size=16).astype(np.float32)
    write_safetensors(
        directory / "model.safetensors", {k: from_array(v) for k, v in tensors.items()}
    )
    stamp_manifest(directory)
    return directory


@pytest.mark.parametrize("primitive", ["projective_ablation", "coordinate_swap"])
def test_a_biased_write_folds_its_bias(tmp_path: Path, primitive: str) -> None:
    """R1 item 6 (M6): a write's bias is part of the write, so it is folded too: ``b <- M b``."""
    base_dir = _biased_base(tmp_path)
    d = _dirs(r=2)
    scope = fold.Scope(kind="write", layers=(0,), positions="all", primitive=primitive)
    out = read_safetensors(_write(base_dir, tmp_path, scope, d).directory / "model.safetensors")
    base = read_safetensors(base_dir / "model.safetensors")
    for m in ("self_attn.o_proj", "mlp.down_proj"):
        name = f"model.layers.0.{m}.bias"
        b = base[name].values64()
        if primitive == "projective_ablation":
            expect = b - d @ (d.T @ b)
        else:
            expect = _reference_swap(d, b[:, None])[:, 0]
        np.testing.assert_allclose(out[name].values64(), expect, rtol=0, atol=1e-5)
        assert not out[name].same_bits(base[name])
    untouched = "model.layers.1.mlp.down_proj.bias"
    assert out[untouched].same_bits(base[untouched])
