"""FR-026.5: every foldability condition by name, on a Llama- and a Gemma-2-shaped base (NC M8)."""

from __future__ import annotations

from pathlib import Path

import pytest

from training.runtypes import fold
from wsp.weight_ops.st_io import read_safetensors


def _facts(d: Path) -> fold.ModelFacts:
    return fold.ModelFacts.read(d, list(read_safetensors(d / "model.safetensors")))


def S(**kw: object) -> fold.Scope:
    base: dict[str, object] = {
        "kind": "write",
        "layers": (0, 1),
        "positions": "all",
        "primitive": "projective_ablation",
        "at": "layer_input",
    }
    base.update(kw)
    return fold.Scope(**base)  # type: ignore[arg-type]


def test_the_llama_shape_reads_untied_with_no_post_block_norm(llama_dir: Path) -> None:
    f = _facts(llama_dir)
    assert (f.tied_embeddings, f.post_block_normalisation) == (False, False)
    assert f.writes[0] == (
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
    )


def test_the_gemma_shape_reads_tied_with_post_block_norm(gemma_dir: Path) -> None:
    f = _facts(gemma_dir)
    assert (f.tied_embeddings, f.post_block_normalisation) == (True, True)


@pytest.mark.parametrize(
    ("scope", "condition"),
    [
        (S(positions="prompt"), "position_scoped"),
        (S(primitive="additive"), "primitive_not_linear_map"),
        (S(primitive="clamp"), "primitive_not_linear_map"),
        (S(kind="stream", layers=(1, 2)), "stream_scope_not_from_layer_0"),
        (S(kind="stream", layers=(0, 1), at="block_output"), "stream_scope_not_from_layer_0"),
        (S(kind="stream", layers=(0, 1), primitive="coordinate_swap"), "stream_swap_multi_layer"),
        (S(layers=(0, 9)), "scope_not_block_writes"),
        (S(layers=()), "scope_not_block_writes"),
    ],
)
def test_each_condition_refuses_by_name_on_llama(
    llama_dir: Path, scope: fold.Scope, condition: str
) -> None:
    refusals = fold.check_foldable(scope, _facts(llama_dir))
    assert refusals and refusals[0].code == fold.NOT_FOLDABLE
    assert condition in refusals[0].details["conditions"]


def test_post_block_norm_refuses_on_gemma(gemma_dir: Path) -> None:
    assert fold.foldability(S(), _facts(gemma_dir)) == ["post_block_normalisation"]


def test_tied_embeddings_refuse_a_stream_fold_on_gemma(gemma_dir: Path) -> None:
    got = fold.foldability(S(kind="stream", layers=(0,)), _facts(gemma_dir))
    assert "tied_embeddings_touched" in got


@pytest.mark.parametrize(
    "scope",
    [S(), S(primitive="coordinate_swap"), S(kind="stream", layers=(0, 1, 2))],
    ids=["write_ablation", "write_swap", "stream_from_0"],
)
def test_foldable_forms_pass_on_llama(llama_dir: Path, scope: fold.Scope) -> None:
    assert fold.foldability(scope, _facts(llama_dir)) == []


def test_every_served_miserver_profile_is_refused(llama_dir: Path) -> None:
    """miServer's write hooker acts on each listed block's OUTPUT, so a served profile is never a
    stream scope from layer 0 (finding F1)."""
    profile = {"layers": [0], "positions": "all", "primitive": "projective_ablation"}
    assert "stream_scope_not_from_layer_0" in fold.foldability(
        fold.scope_from_profile(profile), _facts(llama_dir)
    )


# ---------------------------------------------------------------- R1 (review 2026-12-19): MoE


MOE_NAMES = {
    "experts": [
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "model.layers.0.mlp.experts.1.down_proj.weight",
        "model.layers.0.mlp.gate.weight",
    ],
    "mixtral_experts": ["model.layers.0.block_sparse_moe.experts.0.w2.weight"],
    "shared_expert": ["model.layers.0.mlp.shared_expert.down_proj.weight"],
    "unknown_proj": ["model.layers.0.mlp.mystery_proj.weight"],
    "unknown_dense": ["model.layers.0.ffn.dense.weight"],
}


@pytest.mark.parametrize("kind", sorted(MOE_NAMES))
def test_a_layer_with_an_unrecognised_write_is_not_covered(llama_dir: Path, kind: str) -> None:
    """R1 item 2: one recognised write is not enough. Every tensor that may write the residual
    stream in a listed block must be recognised, else ``scope_not_block_writes``. Names only."""
    names = list(read_safetensors(llama_dir / "model.safetensors")) + MOE_NAMES[kind]
    facts = fold.ModelFacts.read(llama_dir, names)
    assert facts.unrecognised.get(0)
    assert "scope_not_block_writes" in fold.foldability(S(layers=(0,)), facts)
    # A layer without them is still covered.
    assert "scope_not_block_writes" not in fold.foldability(S(layers=(1,)), facts)


def test_read_projections_are_not_writes(llama_dir: Path) -> None:
    names = list(read_safetensors(llama_dir / "model.safetensors")) + [
        f"model.layers.0.{m}.weight"
        for m in ("self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj")
    ]
    facts = fold.ModelFacts.read(llama_dir, names)
    assert not facts.unrecognised
    assert "scope_not_block_writes" not in fold.foldability(S(layers=(0,)), facts)
