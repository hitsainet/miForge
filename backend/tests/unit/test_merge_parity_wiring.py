"""FR-028.23 wiring: the merge path measures parity once and the record stores it.

``apply_adapter_measured`` being correct (``test_merge_equivalence.py``) is not enough: the
merge must CALL it, with the base and the fixed 4-prompt probe, and carry its figure onto the
outcome that ``merge_record.record`` writes to ``mf_merges``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from training.runtypes.adapters import load as adapter_load
from training.runtypes.adapters import merge as merge_module
from training.runtypes.adapters import paths as adapter_paths

ADAPTER = "lfm2-1.2b:run-7:adapter-40"
BASE = "lfm2-1.2b:run-base:step-40"


class _Base:
    def get_input_embeddings(self) -> Any:
        return SimpleNamespace(num_embeddings=100)


class _Tokenizer:
    def __call__(self, text: str) -> dict[str, list[int]]:
        return {"input_ids": [len(text), 250]}


def _doc() -> dict[str, Any]:
    return {
        "name": ADAPTER,
        "step": 40,
        "base": {"name": BASE, "manifest_sha256": "c" * 64},
        "adapter": {"rank": 4, "alpha": 8.0, "target_modules": ["q_proj"], "dropout": 0.0},
    }


def test_merge_measures_parity_once_and_carries_it_onto_the_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = adapter_paths.adapter_dir("run-7", 40, root=tmp_path)
    directory.mkdir(parents=True)
    (directory / adapter_paths.MANIFEST_NAME).write_text("{}")

    monkeypatch.setattr(adapter_load, "load_manifest", lambda _p: _doc())
    monkeypatch.setattr(
        merge_module,
        "resolve_base_checkpoint",
        lambda _b, root=None: merge_module.BaseCheckpoint(
            name=BASE, directory=tmp_path, manifest={"base_model": "lfm2-1.2b"}, manifest_sha256="d"
        ),
    )
    merged_sentinel = object()
    calls: list[tuple[Any, Path, list[list[int]]]] = []

    def measured(base: Any, adapter_dir: Path, probe: list[list[int]]) -> Any:
        calls.append((base, adapter_dir, probe))
        return merged_sentinel, 0.03125, "bfloat16"

    monkeypatch.setattr(merge_module, "apply_adapter_measured", measured)
    saved: list[Any] = []

    def save(model: Any, *_a: Any, **_k: Any) -> Any:
        saved.append(model)
        return SimpleNamespace(name="lfm2-1.2b:run-merge:step-41")

    monkeypatch.setattr(merge_module.checkpoint_service, "save", save)

    base = _Base()
    outcome = merge_module.merge(
        session=object(),
        adapter_name=ADAPTER,
        base_module=base,
        tokenizer=_Tokenizer(),
        run_id="run-merge",
        step=41,
        domain=None,
        signal_source="s",
        optimizer={},
        root=tmp_path,
    )

    assert len(calls) == 1
    called_base, called_dir, probe = calls[0]
    assert called_base is base
    assert called_dir == directory
    assert probe == [[len(p) % 100, 50] for p in merge_module.PARITY_PROMPTS]
    assert len(probe) == 4
    assert saved == [merged_sentinel]
    assert outcome.parity_max_abs_logit_diff == 0.03125
    assert outcome.parity_dtype == "bfloat16"
