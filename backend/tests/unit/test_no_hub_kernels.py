"""No miForge model load runs a kernel fetched from the Hugging Face Hub (live 2026-12-25).

Run ``llama-adapter-hubbase-tf527``: after transformers 5.27.1, ``from_pretrained`` defaults
``use_kernels`` to True (the ``kernels`` package is a transformers 5.27 dependency, so it is
always installed) and model loading pulled ``kernels-community/liger-kernels``,
``kernels-community/rotary`` and ``kernels-community/activation`` into the GPU worker.
``training/model_loading.py`` is the one place a model is built; see its docstring.

Two kinds of guard:

- **behaviour**: each load path (local directory, Hub, scratch, attach) is driven and the
  arguments the REAL ``from_pretrained``/``from_config`` received are asserted, with the
  call count, by wrapping the installed transformers classmethod and calling through;
- **inventory**: every ``from_pretrained``/``from_config`` call in ``backend/src`` is either
  in ``model_loading.py`` or on an explicit list of non-model loads (tokenizers, adapters,
  migrations). A new model-load site fails here until it is routed through the helper.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any

import pytest

from tests.support.tiny_hf_model import LLAMA_TINY, write_tiny_model, write_tiny_tokenizer

SRC = Path(__file__).resolve().parents[2] / "src"
HELPER = "training/model_loading.py"


# --------------------------------------------------------------------------- behaviour


@pytest.fixture
def spied(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[dict[str, Any]]]:
    """Wrap the installed transformers model builders, record each call, call through."""
    transformers = pytest.importorskip("transformers")
    auto = transformers.AutoModelForCausalLM
    seen: dict[str, list[dict[str, Any]]] = {"from_pretrained": [], "from_config": []}
    for name in seen:
        real = getattr(auto, name).__func__

        def observed(cls, *args, _real=real, _name=name, **kwargs):  # type: ignore[no-untyped-def]
            seen[_name].append(dict(kwargs))
            return _real(cls, *args, **kwargs)

        monkeypatch.setattr(auto, name, classmethod(observed))
    # The process switch is asserted as set BY the load, not inherited from the test env.
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    return seen


def _assert_kernels_off(module: Any) -> None:
    assert os.environ.get("USE_HUB_KERNELS") == "NO", "the process-wide Hub-kernel switch"
    assert module.use_kernels is False, "transformers kernelised the module"


def test_the_installed_transformers_still_defaults_kernels_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Why the switch exists: an omitted ``use_kernels`` loads with kernels ON (5.27.1).

    If a future transformers turns the default off this test says so; the switch stays.
    """
    transformers = pytest.importorskip("transformers")
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)  # a helper call earlier set it
    directory = write_tiny_model(tmp_path / "m")
    module = transformers.AutoModelForCausalLM.from_pretrained(directory)
    assert module.use_kernels is True


def test_local_directory_load_passes_use_kernels_false(spied, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """``local_dir._load_pretrained``, the loader the local and Hub acquirers share."""
    from training.acquisition import local_dir

    directory = write_tiny_model(tmp_path / "m")
    module, _tokenizer = local_dir._load_pretrained(directory, "BF16")
    assert len(spied["from_pretrained"]) == 1, spied
    call = spied["from_pretrained"][0]
    assert call["use_kernels"] is False
    assert call["trust_remote_code"] is False
    _assert_kernels_off(module)


def test_hub_acquirer_reaches_the_switch(monkeypatch: pytest.MonkeyPatch, rooted: Path) -> None:
    """The Hub acquirer's load goes through the helper (asserted at the transformers call)."""
    from tests.unit.test_acquisition_hub import FakeHub, install
    from tests.unit.test_acquisition_local_dir import build_model_dir
    from training.acquisition import local_dir
    from training.acquisition.base import AcquisitionSpec
    from training.acquisition.hub import HubAcquirer

    calls: list[dict[str, Any]] = []

    class FakeAuto:
        @staticmethod
        def from_pretrained(path, **kwargs):  # type: ignore[no-untyped-def]
            calls.append(dict(kwargs))
            return object()

    class FakeTorch:
        float16 = "float16"
        bfloat16 = "bfloat16"

    monkeypatch.setattr(local_dir, "_ml_imports", lambda: (FakeTorch, FakeAuto, FakeAuto))
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    install(monkeypatch, FakeHub(snapshot=build_model_dir(rooted, name="snapshot")))
    acquirer = HubAcquirer()
    spec = acquirer.preflight(
        AcquisitionSpec(repo="org/model", revision="main"), token=None, fetch="snapshot"
    )
    acquirer.acquire(spec, token=None)
    model_calls = [c for c in calls if "dtype" in c]
    assert len(model_calls) == 1, calls
    assert model_calls[0]["use_kernels"] is False
    assert os.environ.get("USE_HUB_KERNELS") == "NO"


@pytest.fixture
def rooted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    from core.config import Settings, reset_settings

    checkpoints = tmp_path / "checkpoints"
    parts = tmp_path / "parts"
    checkpoints.mkdir()
    parts.mkdir()
    monkeypatch.setattr(
        "core.config._settings",
        Settings(_env_file=None, checkpoint_root=checkpoints, parts_root=parts),  # type: ignore[call-arg]
    )
    yield checkpoints
    reset_settings()


def test_scratch_create_builds_with_kernels_off(spied, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from training.acquisition import scratch
    from training.acquisition.base import AcquisitionMode, AcquisitionSpec

    tokenizer_dir = tmp_path / "tok"
    tokenizer_dir.mkdir()
    write_tiny_tokenizer(tokenizer_dir)
    parsed = scratch.parse_config(
        AcquisitionSpec(mode=AcquisitionMode.CREATE, config=dict(LLAMA_TINY))
    )
    module, _tokenizer = scratch._instantiate(parsed, 0, tokenizer_dir)
    assert len(spied["from_config"]) == 1, spied
    assert spied["from_config"][0]["trust_remote_code"] is False
    _assert_kernels_off(module)


def test_attach_rebuild_builds_with_kernels_off(spied) -> None:  # type: ignore[no-untyped-def]
    transformers = pytest.importorskip("transformers")
    from training.hotupdate import attach, rebuild

    config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    served = transformers.AutoModelForCausalLM.from_config(config)
    spied["from_config"].clear()
    os.environ.pop("USE_HUB_KERNELS", None)
    base = rebuild.RebuiltBase(
        tensors=dict(served.named_parameters(remove_duplicate=False)),
        device_uuid=None,
        read_only=False,
    )
    module = attach.build_module(
        {"config": json.loads(config.to_json_string(use_diff=False))}, base
    )
    assert len(spied["from_config"]) == 1, spied
    _assert_kernels_off(module)


def test_a_kernelised_module_is_refused() -> None:
    """The helper's last line: a module that came back kernelised is not trained on."""
    from training import model_loading

    class Kernelised:
        use_kernels = True

    class Auto:
        @staticmethod
        def from_pretrained(*_a, **_k):  # type: ignore[no-untyped-def]
            return Kernelised()

    with pytest.raises(RuntimeError, match="kernelised"):
        model_loading.load_pretrained_model(Auto, "dir")


# --------------------------------------------------------------------------- inventory

#: (file relative to backend/src, exact call text) for builders that are NOT model loads.
NOT_A_MODEL: dict[tuple[str, str], str] = {
    (
        "training/acquisition/local_dir.py",
        "auto_tokenizer.from_pretrained(directory, trust_remote_code=False)",
    ): "tokenizer",
    (
        "training/acquisition/scratch.py",
        "AutoTokenizer.from_pretrained(str(tokenizer_directory), trust_remote_code=False)",
    ): "tokenizer",
    (
        "training/hotupdate/attach.py",
        "AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)",
    ): "tokenizer",
    (
        "training/hotupdate/attach.py",
        "AutoTokenizer.from_pretrained(str(local), local_files_only=True, trust_remote_code=False)",
    ): "tokenizer",
    (
        "training/runtypes/adapters/merge.py",
        "PeftModel.from_pretrained(base_module, str(adapter_directory))",
    ): "wraps a base the helper already loaded; peft does not kernelise",
}

BUILDERS = frozenset({"from_pretrained", "from_config", "_from_config"})


def _builder_calls() -> dict[tuple[str, str], int]:
    found: dict[tuple[str, str], int] = {}
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in BUILDERS
            ):
                found[(str(path.relative_to(SRC)), ast.unparse(node))] = node.lineno
    return found


def test_every_model_build_goes_through_the_helper() -> None:
    found = _builder_calls()
    in_helper = [k for k in found if k[0] == HELPER]
    # The scan read the tree: the helper's two builders and the five non-model loads.
    assert len(in_helper) == 2, in_helper
    assert len(found) >= 7, found
    stray = sorted(
        f"{f}:{found[(f, t)]} {t}" for (f, t) in found if f != HELPER and (f, t) not in NOT_A_MODEL
    )
    assert not stray, (
        "a model built outside training/model_loading.py, where Hub kernels are not "
        "switched off. Route it through load_pretrained_model/build_model_from_config:\n"
        + "\n".join(stray)
    )
    stale = sorted(set(NOT_A_MODEL) - set(found))
    assert not stale, f"listed but no longer in the code: {stale}"
