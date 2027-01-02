# Shared contracts

This directory holds the schemas miForge publishes. **It is the one `docs/` path the public
mirror keeps**, so everything here is a public contract — intended, but worth knowing before
you add a file.

The ownership table below is prose for a human reader. The machine-checked copy lives in
`test_schema_sync.py` under the backend's contract tests, and **a schema here with no entry
in that table fails the suite** — a shared contract nobody declared an owner for is the
drift the table exists to catch.

## Ownership

| Schema | Normative in | Vendored into | Requirement |
|---|---|---|---|
| `checkpoint-manifest-v1.json` | **miForge** | miServer | R-02.20 · BRD-01 R-01.12 |
| `adapter-manifest-v1.json` | **miForge** | miServer *(owed — R-01.28)* | R-02.44 · BRD-01 R-01.28 |
| `midataworks-dataset-version-v1.json` | miDataworks | **miForge** | R-02.37 · BRD-03 R-03.47 |
| `midataworks-calibration-ref-cases.json` | miDataworks *(027-P1)* | **miForge** *(push 027-DV-F)* | ENH-018 BR-005 · FR-028.34 — every case run through `contract_validator.failures` by `test_calibration_ref_cases.py` |
| `miworkbench-jlens-handoff-v1.json` | miWorkbench | **miForge** | 027 FR-027.2 · FR-027.10 — the hand-off a run's watchlist is pinned from; checked by `services/watchlist_source.py`, and its `x-scoring-definitions` must equal miForge's scorer registry |
| `jlens-handoff-cases.json` | miWorkbench | **miForge** | 027 FR-027.10 — the golden-activation cases; replayed by `test_watchlist_score.py` and, against miServer's live kernel, by `test_watchlist_parity.py` |
| `millm-weights-api-v1.json` | miServer *(generated from its routes)* | **miForge** | BRD-01 R-01.1/R-01.20 · suite D39 — F11's fake weights surface is validated against it |
| `millm-scoring-api-v1.json` | miServer *(generated from its `/v1/completions` route)* | **miForge** | miServer FR-25.15 · suite D61 — F11 14.3b's float32 verification; the fake scoring endpoint is validated against it |
| `miserver-answers-v1.json` | miServer *(generated from its routes)* | **miForge** | ENH-016 024 FR-024.8 · FR-024.20 — `clients/miserver.py` validates every `GET /api/jlens/status` answer against it; the scripted miServer in `tests/support/fake_miserver_jlens.py` is validated against the same copy |
| `miworkbench-wsp-scoring-v1.json` | miWorkbench *(generated from its `POST /api/v1/wsp/score` route)* | **miForge** | FR-016.26 · P29; 034 FR-034.14 — `clients/miworkbench.py` checks every score request and answer against the part its kind names (linear, J-Lens, nonlinear); a request the copy refuses is never sent (`scorer_contract_invalid`). Byte copy of miWorkbench `main` `ca6e19399` (034 FTASKS 17.2: the barrier half's `positives`/`negatives` set counts); `test_wsp_scoring_barrier_request.py` holds a barrier request to it |
| `miworkbench-answers-v1.json` | miWorkbench *(generated from its routes)* | **miForge** | ENH-016 026 FR-026.1 · .2 — `clients/miworkbench.py` validates the gate and intervention-record answers a fold plan reads. Byte copy of miWorkbench `main` `ca6e19399` |
| `miforge-wsp-bundle-v1.json` | **miForge** | miWorkbench | BRD-MIFORGE-WSP-001 WR-1 · WR-3 (feature 016, P54) |
| `miforge-wsp-patch-v1.json` | **miForge** | miWorkbench | WR-4 · WR-3 (feature 016, P54); golden patches under `examples/wsp-patch/` (sparse, lowrank at ranks 1 and 2 and with cancelling terms, dense) |
| `miforge-wsp-run-v1.json` | **miForge** | miWorkbench | WR-21 · WR-3 (feature 016, P54) |
| `miforge-wsp-serving-evidence-v1.json` | **miForge** | miServer *(043 FTASKS 12.x, pending)* | FR-016.62 to .64 (016 A2, 2026-12-18) · miServer FR-043.24, .25, .27 — the attach request's evidence block, built by `wsp/bellwether.py`; revision 1 carries `bellwether` only |
| `model-weights-identity-cases.json` | miWorkbench *(generated from its `jlens_identity_cases.py`)* | **miForge**, miServer | ENH-016 MIFORGE-JSPACE-001 BR-001 · BR-005 (feature 024) — the weights identity's `$defs` and the four-rule comparison cases; every case runs through `services/weights_identity.compare` in `test_identity_cases.py`, which also pins the copy to miWorkbench's commit and its `main` |
| `wsp-scoring-tolerance-cases.json` | **miForge** *(generated from the float64 reference `backend/tests/support/wsp_reference.py`; jointly with miWorkbench's `miworkbench-wsp-scoring-v1` rules)* | miWorkbench *(057 FR-057.46, after push 028-0)* | ENH-018 BR-005 · FR-028.24 — each app's float32 scorer must reach every case's verdict; `test_wsp_tolerance_cases.py` pins the file to the reference build |
| `batch-record-v1.json` | **miForge** | — | R-02.8 |
| `step-record-v1.json` | **miForge** | — | R-02.14 |
| `selector-config-v1.json` | **miForge** | — | R-02.9 |
| `pack-definition-v1.json` | **miForge** | — | R-02.38 |
| `miforge-answers-v1.json` | **miForge** *(generated from its routes; never edited by hand)* | miAssist, miWorkbench *(both pending: miAssist 006-4, miWorkbench ledger C.2)* | BRD-MIFORGE-SHAPES-001 BR-MF03 · FR-021.1 to FR-021.2 — every answer miForge serves; regenerate with `generate_output_schemas.py --write` |
| the suite MCP client approval contract `mistudio.mcp-client-approval/v1` and its conformance cases, `…-mcp-client-approval-v1.json` and `…-mcp-client-approval-cases-v1.json` | the suite repository | **miForge** | ENH-015 BR-14 (feature 023): pinned to the suite commit and its `main` by `test_mcp_client_approval_contract.py`; the cases run against miForge in `test_mcp_client_approval_cases.py` |
| the suite result-language contract, `…-result-language-v1.json` (full name in `backend/tests/support/result_language.py`) | miAssist | **miForge** | 017 FR-017.1 · suite CHAIN_PLAN A6, ADR-028 — every shape test reads this copy. *The full name is not spelled here until the suite's brand register lists it (the guard reads its suite-brand prefix as the old app name).* |

**Normative** means: change it here, then copy it byte-identical to every vendor. Never the
other way round. For `midataworks-dataset-version-v1.json` that direction is reversed —
miDataworks owns it, and their `docs/schemas/` copy is the normative one (their
`backend/src/schemas/data/` copy is a packaged duplicate, so do not vendor from it).

## The byte-identity test is the authority, not a recorded hash

A vendored schema must be **byte-identical** across repos — not merely semantically
equivalent, because two JSON documents that parse to the same object can still disagree on
key order and formatting, and the point is to make a drifted copy impossible to miss.

**Do not record an md5 here and check against it.** The project tried that: the figure for
`checkpoint-manifest-v1.json` moved three times inside one hour, and once a wrong value was
recorded that matched no file in either repo. A reader comparing a *correct* pair of files
against a wrong recorded value concludes the contract has been tampered with, and then
"fixes" the file that was right. `cmp` and `md5sum` are how you check your own work in the
moment; the test is what keeps it true afterwards.

## Four properties every schema here has, and why

1. **Every object sets `additionalProperties: false`.** R-02.35 says a manifest's fields
   are *exactly* the schema's. Before 2026-10-13 neither vendored schema closed its
   objects, so that rule was enforced by nothing and an invented key validated clean —
   confirmed independently by five features. The **misspelled** key is the dangerous case:
   it validates, it writes, and the field the writer meant to set is simply absent.
   **A map is the one kind of object with no declared fields** (`SetVerdict.truncated_fired`
   in `miforge-wsp-run-v1.json`, head label → count, since 2026-11-19): its keys are data, so
   it sets `additionalProperties` to the schema of every value instead of `false`, and the WSP
   contract test requires that schema, so a map can never be an untyped open door.
2. **Nullable-but-required wherever a writer could stay silent.** `null` is an *assertion*;
   an **absent key** is an *omission*. They are different facts. `domain` is the worked
   example — nullable because general pretraining has no domain, still required because
   "nobody said" must not look like "there is none".
   **Recorded exceptions (2026-11-21):** `FrozenRequest.thinking_tokens`,
   `FrozenRequest.output_cap` and `FrozenRequest.paging` in `miforge-wsp-run-v1.json` are
   optional. The first exists only with `thinking: on` (`miwsp_engine`), the second and third
   only as `"off"` (absent means on; `paging` is `miwsp_engine`'s only); as absent keys every
   request frozen before them, and every request at the defaults, stays valid under this copy and
   under a vendored copy from before them. **A fourth (2026-11-25, FU-7a C2):**
   `Practice.supplements` in `miforge-wsp-bundle-v1.json`, validation-only practice rows from
   other views. It exists only on a bundle that carries them; every bundle sealed before it stays
   valid (a bundle's `bundle_sha256` covers its manifest, so no key can be added to one), and
   absent is the only way to say "none" (`minItems: 1`). It is an additive revision within v1:
   the `kind` stays `miforge.wsp-bundle/v1`, and miWorkbench re-vendors byte-identical after
   miForge pushes. **A fifth and a sixth (2026-11-25, the run-contract revision 2):**
   `FrozenRequest.python` (018 FU-8, F18-D15), only as `"off"` (absent means on; `miwsp_engine`'s
   only), and the run document's `submitted_check` (018 FU-2: the editor's claimed figures beside
   the measured ones), only when the intake stored one, so every document taken in before it
   reads, and hashes (`run_sha256`), as it did. The contract test
   (`test_every_object_is_closed_and_requires_every_field`) names exactly these six, so a seventh
   optional field is still red. **Revision 4 (2026-11-27), descriptions only:** `submitted_check`
   is also stored, with `measured: false`, for a completed inspect that submitted having spent no
   forward pass (no observation tool ran), so its answer never reads as measured; the shape is
   unchanged and miWorkbench re-vendors byte-identical after miForge pushes. **Revision 5
   (2026-12-12, E7):** `FrozenRequest.construct_margin` (only when the start body set it) and
   `Verdict.construction` (only for a candidate built from zero, the `constructed` reading), both
   optional; miWorkbench re-vendors byte-identical after miForge pushes. **Revision 6
   (2026-12-16, ENH-018 feature 028, `ba2843e2`):** `Verdict.rules_version` (below). **Revision 7
   (2026-12-18, E7 K1):** `FrozenRequest.start` (`"zeroed"`, only on a program `create` without
   `keep_weights`, copied into its reruns: the program starts from the zeroed editable tensors,
   lineage parent `bundle_zeroed`, and may carry `construct_margin` and so
   `Verdict.construction`), optional; miWorkbench re-vendors byte-identical after miForge pushes.
   **Revision 8 (2026-12-18, A2; one revision for the three A2 lanes):** 016 D29-D33
   `Verdict.controls`, `.control_selection`, `.same_support`, `.not_blind`, `.mixed_guards`,
   `SetVerdict.resample_unit`, `Scorer.call_ids` (written on every verdict decided under A2;
   `call_ids` only for a split request); 018 `Budgets.evaluations` (N_eval),
   `FrozenRequest.action_limits`, `FrozenRequest.fitting`; 016 32.1/32.2 `FrozenRequest.objective`
   (required in every start body from now on), `FrozenRequest.scope` (always written, defaulted from
   the change limits), `Verdict.out_of_scope_moves`, `Verdict.acquisition` (`true` only on a repair
   whose parent is at chance); all optional. `Verdict.value` gains `mixed` (D33) and `out_of_scope`
   (D34), accepted under v1 by the answers classifier's VERDICT-VALUE-WIDENING row (that path and
   those two values only); stored while `WSP_EMIT_MIXED` / `WSP_EMIT_OUT_OF_SCOPE` are on (default),
   else `not_significant` with `mixed_guards` / `out_of_scope_moves`, rendered the same. miWorkbench
   re-vendors byte-identical after miForge pushes, carries the classifier row, and sends `objective`
   in its start bodies first.
   Folded into revision 8 (2026-12-19, 016 31.1-31.5, 31.7): `Verdict.retention`, `.min_gain_pp`,
   `.sensitivity_grid`, `.twin` (eta per primary set; gating off by default), `.guards` (origin
   `frozen`/`pre_registration`), `SetVerdict.eta_twin`, `FrozenRequest.guards` and `.min_gain_pp`,
   `DeltaFigures.relative_l2` / `.tensors` / `.class` / `.token_rows`, `mixed_guards` may name
   `retention:` and `ancestor:` guards; all optional. Root `stop_reason` gains `abstained`, accepted
   under v1 by the classifier's STOP-REASON-WIDENING row (that value only).
   **Revision 11 (2026-12-27, debt item 8):** `ControlSelection.measure_device` over the new
   `$defs.MeasureDevice` (`kind` cpu/cuda, `gpu_uuid`, `name`; never an index): where the practice
   measure that selected the controls ran. Optional, so every stored verdict stays valid;
   miWorkbench re-vendors byte-identical after miForge pushes.
   **ENH-018 feature 028 (2026-12-16, push
   028-0), additive in-v1 revisions, each optional so every stored document stays valid:**
   `Parity.relative_tolerance` in `miforge-wsp-bundle-v1.json` (absent means 0, the absolute rule;
   F-12) and `Verdict.rules_version` in `miforge-wsp-run-v1.json` (absent on every verdict decided
   before the corrected guarded count; F-10; the `guarded_comparisons` description is corrected);
   miWorkbench re-vendors both before miForge emits either. `AdapterConfig.init` in
   `adapter-manifest-v1.json` (absent means init not recorded; F-17): miServer validates manifests
   against its closed copy, so miForge emits it only after miServer re-vendors. `objective_terms`
   in `batch-record-v1.json` (miForge-only; absent on every record written before 028; inside it
   every key is required and nullable). An old reader refuses a new document (closed objects);
   that is why each emitter waits for its consumers.
3. **No prompt or completion text in the run log** (ADR-020). The log leaves this machine in
   exports and support bundles, so user text in it is a privacy breach. The closed objects
   make that a *validation* failure rather than a matter of discipline — a sibling shipped
   exactly this bug by flipping one `include_context` argument, with its suite staying green.
4. **One definition, referenced.** `step-record-v1.json`'s `batch` block is a relative
   `$ref` into `batch-record-v1.json` rather than a second copy of the shape. A test
   asserts the reference actually resolves, because a silently unresolved `$ref` leaves the
   payload unconstrained and every malformed record would pass.

## Adding a schema

1. Write it with `$schema` set to draft 2020-12, 2-space indent, sorted keys, and
   `additionalProperties: false` on every object.
2. Add it to the ownership table above **and** to the machine-checked table in the contract
   test — the suite fails until you do.
3. If any sibling will vendor it, say so in both places and copy it there in the same
   change.
4. Remember that it publishes.
