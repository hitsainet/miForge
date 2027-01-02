"""The run contract changes only by a recorded revision (W-9, FR-019.21; 2026-11-25).

``docs/schemas/miforge-wsp-run-v1.json`` is vendored byte-identical by miWorkbench
(``backend/tests/unit/test_vendored_wsp_schemas.py`` there), so any change to it is a contract
revision that miWorkbench must re-vendor, in the push order miForge first. This pins the file's
sha256, so an unrecorded change goes red here before it goes red in miWorkbench's cross-repo job.

History:

- ``a3fc4010...`` (read 2026-11-24 at ``32b6fa8``): the form 019 kept unchanged. 019 put its
  window and ceiling on miForge's own rows and never in ``run_document``; a run with every 019
  column set still validates (``integration/wsp/test_dispatch.py``,
  ``test_a_run_with_every_019_column_set_is_a_valid_run_document``).
- Revision 2 (2026-11-25, ``0xcc/reviews/run_contract_r2_2026-11-25.md``), additive:
  ``FrozenRequest.python`` (018 FU-8, F18-D15; present only as ``"off"``) and the document's
  ``submitted_check`` with ``SubmittedCheck`` and ``FigureCheck`` (018 FU-2; present only when
  the intake stored one). Both optional, so every earlier document and request still validates.
- Revision 3 (2026-11-26, feature 021, FR-021.9; operator's choice (b)): the root ``$id`` became
  the absolute ``https://hitsai.net/schemas/miforge-wsp-run-v1.json`` (it was the bare file name),
  so the published answer contract can reference the document by URI. No validation rule changed;
  every document and request valid before is valid after. miWorkbench re-vendors both copies.
- Revision 4 (2026-11-27, ``0xcc/reviews/wsp_window_read_not_resident_2026-11-27.md``),
  descriptions only: ``submitted_check`` is now also stored, with ``measured`` false, for a
  completed inspect that submitted with ``forward_passes_used`` 0 (run ``wsp_0971152b6843``), and
  the three descriptions that said inspect never carries one say so. No validation rule changed:
  the check uses the existing ``SubmittedCheck`` shape. miWorkbench re-vendors, miForge first.
  **Folded into revision 4 before it was pushed** (2026-11-28, the same branch, fix 8; operator
  2026-11-27 ~22:10 ET): the additive, optional ``Head.identical_to_parent`` (a ``baseline:*``
  head's flag that its ``scores_sha256`` equals the parent head's on the same set). Not
  required, so every stored verdict and snapshot still validates. Revision 4 was never pushed
  and miWorkbench never vendored its first form (``e9d33e5d...``), so one re-vendor takes both.
- Revision 5 (2026-12-12, E7-PREVISION, ``0xcc/reviews/prevision_sandbox_e7_2026-12-12.md``),
  additive: ``FrozenRequest.construct_margin`` (present only when the start body set it) and
  ``Verdict.construction`` with ``Construction`` and ``ConstructionSet`` (present only for a
  candidate built from zero). Both optional; every earlier request, document and verdict still
  validates. miWorkbench re-vendors, miForge first.
- Revision 6 (2026-12-16, ENH-018 feature 028, push 028-0,
  ``0xcc/reviews/028_implementation_controls_2026-12-16.md``), additive: ``Verdict.rules_version``
  (const ``enh018-028``, present only on a verdict decided under the corrected guarded count, F-10)
  and the corrected ``guarded_comparisons`` description. Optional, so every stored verdict still
  validates; miForge emits it only after miWorkbench re-vendors (028-2).
- Revision 7 (2026-12-18, E7 K1, operator 2026-12-17), additive: ``FrozenRequest.start``
  (``"zeroed"``, present only on a program ``create`` without ``keep_weights``, and its reruns),
  and the ``construct_margin`` / ``Verdict.construction`` descriptions widened to such a program.
  Optional, so every stored request and verdict still validates. miWorkbench re-vendors, miForge
  first.
- Revision 8 (2026-12-18, A2, ONE revision merged from the three A2 lanes at integration),
  additive: 016 D29-D33 ``Verdict.controls`` (``ControlRecord``), ``Verdict.control_selection``
  (``ControlSelection``), ``Verdict.same_support``, ``Verdict.not_blind``, ``Verdict.mixed_guards``,
  ``SetVerdict.resample_unit``, ``Scorer.call_ids``; 018 ``Budgets.evaluations`` (N_eval,
  FR-018.26), ``FrozenRequest.action_limits`` (WR-50), ``FrozenRequest.fitting`` (D35, FR-018.28);
  016 32.1/32.2 ``FrozenRequest.objective``, ``FrozenRequest.scope``,
  ``Verdict.out_of_scope_moves``, ``Verdict.acquisition``; and ``Verdict.value`` gains ``mixed``
  (D33) and ``out_of_scope`` (D34),
  accepted under v1 by the answers classifier's VERDICT-VALUE-WIDENING row (stored only while
  ``WSP_EMIT_MIXED`` / ``WSP_EMIT_OUT_OF_SCOPE`` are on, both by default). Every stored request and
  verdict still validates. miWorkbench re-vendors, miForge first.
- Revision 9 (batch 2026-12-19, ONE revision for feature 025: its branch numbered its first part
  revision 8 before A2 took 8). Additive: ``FrozenRequest.target_weights_identity`` (FR-025.17, only
  on a lens repair naming its target) and the top-level ``regate`` (FR-025.16, only on a J-Lens
  candidate's document), both over the new ``$defs.WeightsIdentity``; ``Verdict.primary_metric``
  gains ``fidelity`` (operator, Sean McIntyre, 2026-12-19: "Add 'fidelity' + row"; a
  ``jlens_layers`` verdict, decided by miWorkbench's gate checks) and the optional
  ``Verdict.fidelity`` over the new ``$defs.Fidelity``, ``FidelitySet`` and ``FidelityDiagnostic``.
  The enum widening is published additive by the classifier row WSP-VERDICT-FIDELITY-METRIC
  (``schemas/contract_tools.py``). Every stored request and verdict still validates. miWorkbench
  re-vendors, miForge first.
- Revision 10 (2026-12-26, debt round: direct program submission and candidate re-scoring).
  Additive and optional: ``FrozenRequest.author`` (a hand-written program's person or agent),
  ``Verdict.rescore`` (a re-score's provenance: what changed and of which request) and
  ``SetVerdict.groups`` (D31, the per-group breakdown) over the new ``$defs.GroupFigures``,
  ``SetGroups``, ``Rescore`` and ``RescoreSettings``. Every stored request and verdict still
  validates. miWorkbench re-vendors, miForge first.
- Revision 11 (2026-12-27, debt item 8): ``ControlSelection.measure_device`` over the new
  ``$defs.MeasureDevice`` (kind cpu/cuda, GPU UUID, card name; never an index): where the practice
  measure that selected the controls ran. Optional, so every stored verdict still validates.
  miWorkbench re-vendors, miForge first.
- Revision 12 (2026-12-28, feature 034-B, FR-034.24/.31/.34): ``FrozenRequest.barrier_objective``,
  ``Verdict.barrier`` over the new ``$defs.BarrierBlock``, ``BarrierSet``, ``BarrierCounts`` and
  ``BarrierFloor``; ``Verdict.primary_metric`` gains ``barrier`` and ``SetVerdict.role`` gains
  ``capability_text`` (the classifier row WSP-BARRIER-VERDICT-VOCABULARY, accepted: operator,
  2026-12-28, suite D49). Every
  stored request and verdict still validates. The 034-B build changed the file and left this pin
  at revision 11 (review 034-B R4, 2026-12-28: this test was red on the branch); the review's
  floor fix (R1) changed ``BarrierSet.floor``'s description before the revision was pushed, so
  one re-vendor takes both. miWorkbench re-vendors, miForge first. D50b (operator, 2026-12-28)
  then narrowed ``BarrierBlock.merge`` to ``lse`` (no producer wrote ``min``), again before the
  first push.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

SCHEMA = Path(__file__).resolve().parents[4] / "docs" / "schemas" / "miforge-wsp-run-v1.json"
PRE_019_SHA256 = "a3fc40105d095d32737e8ea3976d94b743df047790cd4d5ae6ba17218e88c358"
REVISION_2_SHA256 = "5a8870118fcdad34fbea2e59e29e6a14e41feee74bb7eb071f4b20ca08a66351"
REVISION_3_SHA256 = "476d34efeef0797e720ca893991f109c8b02fc1777ca3c62089bae1e31bcec3e"
#: Revision 4 as first built (2026-11-27), never pushed or vendored.
REVISION_4_FIRST_SHA256 = "e9d33e5d8e34de86a19944ef46c32ea1f731582ee81e116ebbb7b94c43bb68f7"
REVISION_4_SHA256 = "05fc289aa9420d1388a1646f9df3dc739a03cb1e4fd058e28636a81ab8e4a5bb"
REVISION_6_SHA256 = "9c2c202468177487f8ea6a8382b4c13b39f65c292c2a4dac643fda396e0bbb34"
REVISION_5_SHA256 = "077a970d394cdea4ac9e4fadbd4d79f1339c4ca5cead508bea756bb76b8291a8"
REVISION_7_SHA256 = "96695f5ab0770d8b66e309da6e84d44b955e8b4498362b7db6fb484b9787a243"
REVISION_8_SHA256 = "495ba7372b0cbe8d47eaf17a9935bf587d87649cea976abbabe0dd787370d6ab"
REVISION_9_SHA256 = "5b090a4b0bc8a4ec06e81cf30eb19e40f74a8894b3193b20af448e041b049da9"
REVISION_10_SHA256 = "ebd9690a262d783209d5af0cd517a03a760446a5ab157f1bd49276f86c54b8ae"
REVISION_11_SHA256 = "5fdabe641c4f7714c42314d6b16325844c58f74e757d8020a52f7c9ad0586186"
#: Revision 12 before D50b narrowed ``merge`` (never pushed).
REVISION_12_PRE_D50B_SHA256 = "adfa3405c600c1fcfa17a0e7bf888d2951fbe9d12d9f42cdfdf2f796b53ea6d9"
REVISION_12_SHA256 = "22b4d39156c830538cbcd0ddda1b3f9742e270d77a8fc9f2e525ba558ec42a63"


def test_the_run_schema_is_byte_identical_to_its_recorded_revision() -> None:
    assert hashlib.sha256(SCHEMA.read_bytes()).hexdigest() == REVISION_12_SHA256
