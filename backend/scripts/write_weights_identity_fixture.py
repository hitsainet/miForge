"""Write the committed weights-identity fixture  (024 FR-024.13, PD-024-4).  RUN ONCE BY HAND.

    PYTHONPATH=backend/src:backend python backend/scripts/write_weights_identity_fixture.py \
        docs/schemas/examples/weights-identity

Writes, into an **absent** directory:

* ``base/``: a tiny Llama-shaped model (``tests/support/tiny_hf_model.LLAMA_TINY``), a standard
  Hugging Face directory with the tokenizer files at the root, written by the suite's one tiny
  model writer;
* ``checkpoint/``: the base after **one optimizer step**, taken by F1's real step
  (``training.step.run_one``, F2's ``sft`` objective, ``training.optimizer.build`` with 32-bit
  AdamW) and published by **F5's real writer** (``services.checkpoints.writer.write``) with
  its manifest;
* ``adapter/``: one **rank-1** adapter on the base, built by F8's real builder
  (``training.runtypes.adapters.build.build``) and published by **F8's real save**
  (``training.runtypes.adapters.save.save``) with its manifest;
* ``expected-identity.json``: the golden identities (FR-024.4), from
  ``services.weights_identity``, in canonical JSON, keyed by fixture path;
* ``README.md``: each file's SHA-256, the command and the date.

``--golden-only <dir>`` rewrites only ``expected-identity.json`` and ``README.md`` from the
artifacts already there (for a change of the identity's field names; the bytes stay).

**Never run in CI.** The bytes are committed and siblings read them by relative path; a
regenerated fixture on another processor would change them (FTDD §12). Nothing imports this
script. The training loop's database, queue and lease are not part of what a checkpoint *is*,
so the step is F1's ``run_one`` - the same three statements the loop calls - not the Celery
task around it.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

#: The name the fixture's base goes by in every manifest: a repository id that names this
#: fixture and no real model, so no reader can mistake it for a Hub download.
BASE_MODEL = "miforge-fixtures/tiny-llama"
RUN_ID = "weights-identity-fixture"
SEED = 20261209
CREATED_AT = "2026-12-09T00:00:00Z"


@dataclass
class _Batch:
    """One ``sft`` batch, in the shape F2's sources hand F1's step (``training.step.Batch``)."""

    examples: tuple[Any, ...]
    tokenizer: Any
    objective: str = "sft"
    masking_policy: str = "completion_only"
    record: dict[str, Any] = field(default_factory=dict)


class _OneBatch:
    def __init__(self, batch: _Batch) -> None:
        self._batch = batch

    def next(self) -> _Batch:
        return self._batch


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(out: Path) -> None:
    import torch
    from tests.support.tiny_hf_model import write_tiny_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from services.checkpoints import writer
    from services.checkpoints.manifest import ManifestFields
    from training import objectives
    from training.optimizer import build as build_optimizer
    from training.run_config import RunConfig
    from training.runtypes.adapters import manifest as adapter_manifest
    from training.runtypes.adapters import save as adapter_save
    from training.runtypes.adapters.build import build as build_adapter
    from training.runtypes.adapters.config import AdapterConfigIn
    from training.signals.base import SupervisedExample
    from training.step import run_one

    if out.exists():
        raise SystemExit(f"{out} exists; the fixture is written once, into an absent directory")
    out.mkdir(parents=True)
    torch.manual_seed(SEED)

    # ---- base: the suite's one tiny model writer (bfloat16, tokenizer at the root)
    base = write_tiny_model(out / "base")

    # ---- checkpoint: one optimizer step on the base, published by F5's writer
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    cfg = RunConfig(
        learning_rate=1e-3, warmup_steps=0, batch_size=1, optimizer_state_precision="32bit"
    )
    optimizer, identity = build_optimizer(model, cfg)
    example = SupervisedExample(prompt_id="p0", prompt="hello", completion=" world")
    batch = _Batch(examples=(example,), tokenizer=tokenizer, record={"batch_sha256": "0" * 64})
    outcome = run_one(model, optimizer, _OneBatch(batch), objectives=objectives)
    assert outcome.finite, "the fixture's one step did not produce a finite loss"
    model = model.to(torch.bfloat16)
    writer.write(
        model,
        tokenizer,
        dest=out / "checkpoint",
        fields=ManifestFields(
            run_id=RUN_ID,
            step=1,
            domain=None,
            signal_source="corpus",
            base_model=BASE_MODEL,
            parent=None,
            optimizer=identity.as_manifest_block(),
            selector_hash=None,
            grader_hash=None,
            test=None,
            retention=None,
            merged_adapter=None,
            created_at=CREATED_AT,
        ),
    )

    # ---- adapter: rank 1 on the base, built and saved by F8
    from training.acquisition.base import AcquisitionMode, AcquisitionRecord, SourceKind
    from training.runtypes.adapter import base_parameter_digest

    base_module = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    config = AdapterConfigIn.model_validate(
        {"rank": 1, "alpha": 2.0, "target_modules": ("q_proj",), "dropout": 0.0}
    )
    wrapped, _ = build_adapter(base_module, config)
    record = AcquisitionRecord(
        mode=AcquisitionMode.LOAD,
        source_kind=SourceKind.LOCAL_DIR,
        source_path=str(base),
        starting_weights_sha256=base_parameter_digest(base_module),
        base_model=BASE_MODEL,
        parent=None,
    )
    document = adapter_manifest.build(
        run_id=RUN_ID,
        step=1,
        base=adapter_manifest.base_block(record),
        adapter=config,
        optimizer={"name": "adamw-32bit", "state": "fresh", "config_hash": None},
        created_at=CREATED_AT,
    )
    adapter_save.save(wrapped, document, out / "adapter")

    # The writers keep a run-level `latest` pointer beside what they publish. The fixture is
    # three named directories, not a run, so the pointer is not part of it.
    (out / "latest").unlink(missing_ok=True)
    write_golden(out, loss=outcome.loss)


def write_golden(out: Path, *, loss: float | None = None) -> None:
    """The golden file and the README, from the artifacts already in ``out``.

    Separate so a change to the identity's field names (when the cases file is re-vendored)
    rewrites the golden file without re-taking the step: the artifacts' bytes stay as
    committed.
    """
    from core.canonical import canonical_bytes
    from services import weights_identity

    # ---- the golden identities (FR-024.4), canonical JSON, keyed by fixture path
    golden = {
        "checkpoint": weights_identity.identity_for_checkpoint(out / "checkpoint"),
        "adapter": weights_identity.identity_for_adapter(out / "adapter"),
    }
    (out / "expected-identity.json").write_bytes(canonical_bytes(golden) + b"\n")

    # ---- the README: every file's SHA-256, the command and the date
    files = sorted(p for p in out.rglob("*") if p.is_file() and p != out / "README.md")
    rows = "\n".join(f"| `{p.relative_to(out)}` | `{_sha256(p)}` |" for p in files)
    (out / "README.md").write_text(_README.format(rows=rows, date=datetime.now(UTC).date()))
    print(json.dumps({"written": str(out), "files": len(files), "loss": loss}))


_README = """# The weights-identity fixture (miForge 024, FR-024.13)

A committed, tiny, public fixture that lets miWorkbench and miServer prove the stale-lens rule
end to end on a real miForge artifact (BRD-MIFORGE-JSPACE-001 BR-007). Siblings read these bytes
by relative path; nothing imports miForge code (PD-024-4).

- `base/`: a tiny Llama-shaped model (`LLAMA_TINY`: 2 layers, hidden size 64, vocabulary 512),
  bfloat16, a standard Hugging Face directory with the tokenizer files at the root. Its name in
  every manifest is `miforge-fixtures/tiny-llama`, which names no real model.
- `checkpoint/`: the base after one optimizer step (F1's real step, F2's `sft` objective, 32-bit
  AdamW, learning rate 0.001), published by F5's real writer, with `manifest.json`.
- `adapter/`: one rank-1 LoRA (low-rank adaptation) adapter on `q_proj` of the base, built and
  saved by F8's real builder and save, with `adapter_manifest.json`.
- `expected-identity.json`: the weights identity each artifact must serialize to (FR-024.4), in
  canonical JSON (sorted keys, no whitespace, trailing newline), keyed by fixture path. miForge's
  `test_identity_golden.py` asserts its serializer produces these bytes; miServer 046 asserts the
  identity it serves after loading the same fixture equals them.

Written once, on {date}, by:

```
PYTHONPATH=backend/src:backend python backend/scripts/write_weights_identity_fixture.py \\
    docs/schemas/examples/weights-identity
```

It is never regenerated in CI: bfloat16 bytes may differ on another processor. Every file's
SHA-256 (`backend/tests/contract/test_identity_fixture.py` checks each one):

| File | SHA-256 |
|---|---|
{rows}
"""


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--golden-only":
        write_golden(Path(sys.argv[2]))
    elif len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        write(Path(sys.argv[1]))
    else:
        raise SystemExit(__doc__)
