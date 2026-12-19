# The fixture fold (miForge 026, FR-026.16)

A committed, tiny fold of 024's fixture checkpoint (`../weights-identity/checkpoint`), so the
inference server's cross-repo test can load a real fold, read its `applied_patch` in lineage, and
read a lens fitted on the base as stale. Siblings read these bytes by relative path; nothing
imports miForge code.

- `fold/`: the base with a write-level projective ablation folded into layer 0's writes
  (`self_attn.o_proj`, `mlp.down_proj`), along the `unembedding_row_mean_unit` direction of token
  ids 1 and 2. `manifest.json` carries `applied_patch` with `role: fold`, `signal_source: null`,
  `parent` naming the fixture checkpoint.
- `control/`: the same base with the record's size-matched random control folded in instead
  (`k = 1`, `seed = 7`), `role: control`.

The gate, lens and profile digests in `applied_patch.intervention` are placeholders (zeros): the
fixture proves the artifact's shape and lineage, not an equivalence session.

Written by the production writer:

```
PYTHONPATH=backend/src python backend/scripts/write_fold_fixture.py docs/schemas/examples/fold
```

It is never regenerated in CI (bfloat16 bytes may differ on another processor);
`backend/tests/contract/test_fold_fixture.py` validates it.
