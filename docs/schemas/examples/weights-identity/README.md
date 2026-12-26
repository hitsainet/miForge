# The weights-identity fixture (miForge 024, FR-024.13)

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

Written once, on 2026-12-09, by:

```
PYTHONPATH=backend/src:backend python backend/scripts/write_weights_identity_fixture.py \
    docs/schemas/examples/weights-identity
```

It is never regenerated in CI: bfloat16 bytes may differ on another processor. Every file's
SHA-256 (`backend/tests/contract/test_identity_fixture.py` checks each one):

| File | SHA-256 |
|---|---|
| `adapter/README.md` | `20448a90561573b7a1c15203d4b6acabc4614abf04f2eb5f6e34d591195c8894` |
| `adapter/adapter_config.json` | `283c1ccefe20f20cd23dfaf89eec298ebd5104ec22facbc6bce3865478ab41cf` |
| `adapter/adapter_manifest.json` | `48c67a45dd901135775a2430f0e684d964eef3c63b5518b7e94610fc7134a8e8` |
| `adapter/adapter_model.safetensors` | `328d59cb2d21bebaa46c62ce22677da53839f79e2c7168c4380953d35495a8f1` |
| `base/config.json` | `47f0116ff72bae2d2d928e61c08b8f84ef0c3436c80a373299f03d08e26fdcd5` |
| `base/generation_config.json` | `4d2c5bdfe35ccccf3a3d23c78fc8e3aed49156b5c580d4d1982ff45c940b7e93` |
| `base/model.safetensors` | `925fc56b6932da1e7e4c01e1e3363e35028907595ecb71ec4e758b4681842174` |
| `base/tokenizer.json` | `dcdd2cad7b63995f00df8ed3517f00dadb35903feb2eef5d1cb2decd762cace5` |
| `base/tokenizer_config.json` | `ad6dc6a5790d0f94170998ab79921c97d28ea54602abcdb33cba3132d13ac233` |
| `checkpoint/config.json` | `f0dbfb68277e36837cdf484e0658d83bf84d001f370ee64f392afebe61d358c4` |
| `checkpoint/generation_config.json` | `4d2c5bdfe35ccccf3a3d23c78fc8e3aed49156b5c580d4d1982ff45c940b7e93` |
| `checkpoint/manifest.json` | `db6e5e0998bf6d7e8c3f0958404a7ef0c75e910f77739c97394a000d3fe21215` |
| `checkpoint/model.safetensors` | `e9ee2cd57b0d470609ba36606184088c7df9f437b2be6d3011f0678e042ea2c1` |
| `checkpoint/tokenizer.json` | `dcdd2cad7b63995f00df8ed3517f00dadb35903feb2eef5d1cb2decd762cace5` |
| `checkpoint/tokenizer_config.json` | `3b816d006c604ab861027f10a6484ec9a51dacefa7a4492705c42593bdf0a707` |
| `expected-identity.json` | `5111579b6068ed769d68bc035411c13121d2c7acba342d76cc29c6e5925be836` |
