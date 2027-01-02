"""The WSP migration's place in miForge's Alembic chain (operator decision 2026-11-16).

miForge 017 (``0027_run_hub_access``) pushes before 016, so 016's migration is ``0028_wsp_provider``
and its parent is 017's ``0027_run_hub_access``. The chain is read from the versions directory
through Alembic's own ``ScriptDirectory`` (the authority ``upgrade head`` uses), not source text.

Until 017-P1 is on 016's base, ``0027_run_hub_access`` is absent and 0028 still descends from
``0026_legacy_name_uses``; the parent pin is then an expected failure (strict, so it cannot pass
by accident). The moment the stack is rebased onto a base carrying 017 the marker switches off:
the pin applies, and with the parent not yet changed both it and the one-head test go red, which
is the reminder to make the one-line re-parent commit (``wsp-forge`` NEEDS 11 records the steps).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory

BACKEND = Path(__file__).resolve().parents[3]
WSP = "0028_wsp_provider"
PARENT = "0027_run_hub_access"
#: Feature 018's migration, on 016's (FTID §4); the chain's head from 018-P2 to 2026-11-20.
ENGINE = "0029_wsp_engine"
#: Live progress (2026-11-20): the worker heartbeat on the run, each call's outcome.
LIVE = "0030_wsp_live_progress"
#: An agent's editor endpoint proposal (2026-11-20): the wsp_endpoint_register action.
REGISTER = "0031_wsp_endpoint_register"
#: The endpoint's thinking and the engine's reasoning count (2026-11-21).
THINKING = "0032_wsp_thinking"
#: The served calls' prompt evidence (2026-11-21).
EVIDENCE = "0033_wsp_prompt_evidence"
#: The endpoint's paging and the engine's paging counters (2026-11-21).
PAGING = "0034_wsp_paging"
#: Why a run whose patch changed weights is no_change (2026-11-23).
REASON = "0035_wsp_outcome_reason"
#: Feature 019 P1: the served window and the output ceiling (2026-11-24).
WINDOW = "0036_wsp_window_ceiling"
#: Feature 019 P2: the protocol-test pass (2026-11-25).
PASS = "0037_wsp_protocol_pass"
#: Feature 019 P3: the worker pool (2026-11-25).
POOL = "0038_wsp_pool"
#: Feature 020 P1: WSP on hosted models (2026-11-25).
HOSTED = "0039_wsp_hosted"
#: 018 FU-2: the claimed figures beside the measured ones (2026-11-25).
CHECK = "0040_wsp_submitted_check"
#: The 019 P4 disk gap: each worker's /work filesystem (2026-11-26).
DISK = "0041_wsp_worker_disk"
#: A queued run waits for its miServer model (2026-11-27, run wsp_4fbf5a18758e).
WAIT = "0042_wsp_editor_wait"
#: The ``purge`` approval action (ENH014-PW4-G2G3, 2026-11-30); the head.
PURGE = "0043_purge_action"


def _scripts() -> ScriptDirectory:
    cfg = Config()
    cfg.set_main_option("script_location", str(BACKEND / "alembic"))
    return ScriptDirectory.from_config(cfg)


def _ids() -> set[str]:
    return {r.revision for r in _scripts().walk_revisions()}


def test_the_wsp_migration_is_numbered_0028() -> None:
    ids = _ids()
    assert WSP in ids
    assert "0027_wsp_provider" not in ids
    assert (BACKEND / "alembic" / "versions" / f"{WSP}.py").is_file()


def test_the_chain_has_one_head_and_it_is_the_submissions_migration() -> None:
    """Feature 023 (review 2026-12-01): 0043 -> 0044 (F4-1 index) -> 0045 (client approval);
    feature 028 (ENH-018): 0045 -> 0046 (math-fix labels); gap 9 (2026-12-18): 0046 -> 0047;
    batch 2026-12-19 (one linear chain, in merge order; each feature branch had numbered its own
    0048 from 0047): feature 027: 0047 -> 0048 (watchlist scores); feature 026: 0048 -> 0049
    (folds); feature 025: 0049 -> 0050 (WSP J-Lens kinds); A2: 0050 -> 0051 (016 controls) -> 0052
    (018 loop) -> 0053 (016 32.1 out_of_scope) -> 0054 (016 31.5 submissions and abstained) ->
    0055 (016 30.8 re-verdicts) -> 0056 (run peak memory, 2026-12-21) -> 0057 (evaluate requested,
    debt 2026-12-23) -> 0058 (saved base, 024 11.2, 2026-12-23) -> 0059 (reindex action,
    2026-12-24) -> 0060 (encrypted secret settings: the HF token, 2026-12-24; the HF token branch
    numbered its own 0059 from 0058, renumbered at the train merge) -> 0061 (the operator's list
    of repositories an agent may test the HF token against, 2026-12-24) -> 0062 (save-base jobs:
    status and one in-flight save per source, 2026-12-25) -> 0063 (the base_save approval action,
    2026-12-25, operator option A) -> 0064 (re-score jobs: a re-score queued, followed to its
    outcome, 2026-12-26) -> 0065 (run start-up phases, 2026-12-26) -> 0066 (where a re-score's
    practice measure ran, 2026-12-27) -> 0067 (where a run's practice check and a bundle's parity
    check ran, 2026-12-27) -> 0068 (the mlp_probe bundle kind, feature 034, 2026-12-27) -> 0069
    (the barrier_probe bundle kind, feature 034-B, 2026-12-28) -> 0070 (a requested evaluation's
    refusal kept and reported, 2026-12-28).
    """
    scripts = _scripts()
    assert scripts.get_heads() == ["0070_wsp_evaluate_outcome"]
    chain = [
        ("0070_wsp_evaluate_outcome", "0069_wsp_barrier_kind"),
        ("0068_wsp_mlp_kind", "0067_wsp_measure_devices"),
        ("0069_wsp_barrier_kind", "0068_wsp_mlp_kind"),
        ("0067_wsp_measure_devices", "0066_rescore_measure_device"),
        ("0066_rescore_measure_device", "0065_run_start_phases"),
        ("0065_run_start_phases", "0064_wsp_rescore_jobs"),
        ("0064_wsp_rescore_jobs", "0063_base_save_action"),
        ("0063_base_save_action", "0062_save_base_jobs"),
        ("0062_save_base_jobs", "0061_hf_token_test_repos"),
        ("0061_hf_token_test_repos", "0060_secret_settings"),
        ("0060_secret_settings", "0059_reindex_action"),
        ("0059_reindex_action", "0058_checkpoint_imported_from"),
        ("0058_checkpoint_imported_from", "0057_wsp_evaluate_requested"),
        ("0057_wsp_evaluate_requested", "0056_run_peak_memory"),
        ("0056_run_peak_memory", "0055_wsp_reverdicts"),
        ("0055_wsp_reverdicts", "0054_wsp_submissions"),
        ("0054_wsp_submissions", "0053_wsp_verdict_out_of_scope"),
        ("0053_wsp_verdict_out_of_scope", "0052_wsp_a2_loop"),
        ("0052_wsp_a2_loop", "0051_wsp_a2_controls"),
        ("0051_wsp_a2_controls", "0050_wsp_jlens_kinds"),
        ("0050_wsp_jlens_kinds", "0049_folds"),
        ("0049_folds", "0048_watchlist_scores"),
        ("0048_watchlist_scores", "0047_wsp_time_split"),
    ]
    for revision, down in chain:
        script = scripts.get_revision(revision)
        assert script is not None and script.down_revision == down, revision
    split = scripts.get_revision("0047_wsp_time_split")
    assert split is not None and split.down_revision == "0046_enh018_math_fixes"
    labels = scripts.get_revision("0046_enh018_math_fixes")
    assert labels is not None and labels.down_revision == "0045_mcp_client_approval"
    index = scripts.get_revision("0044_approvals_caller_ref_index")
    head = scripts.get_revision("0045_mcp_client_approval")
    assert index is not None and index.down_revision == PURGE
    assert head is not None and head.down_revision == "0044_approvals_caller_ref_index"


def test_the_purge_action_migration_follows_the_editor_wait_migration() -> None:
    revision = _scripts().get_revision(PURGE)
    assert revision is not None and revision.down_revision == WAIT


def test_the_editor_wait_migration_follows_the_worker_disk_migration() -> None:
    revision = _scripts().get_revision(WAIT)
    assert revision is not None and revision.down_revision == DISK


def test_the_worker_disk_migration_follows_the_submitted_check_migration() -> None:
    revision = _scripts().get_revision(DISK)
    assert revision is not None and revision.down_revision == CHECK


def test_the_submitted_check_migration_follows_the_hosted_migration() -> None:
    revision = _scripts().get_revision(CHECK)
    assert revision is not None and revision.down_revision == HOSTED


def test_the_hosted_migration_follows_the_pool_migration() -> None:
    revision = _scripts().get_revision(HOSTED)
    assert revision is not None and revision.down_revision == POOL


def test_the_pool_migration_follows_the_protocol_pass_migration() -> None:
    revision = _scripts().get_revision(POOL)
    assert revision is not None and revision.down_revision == PASS


def test_the_protocol_pass_migration_follows_the_window_ceiling_migration() -> None:
    revision = _scripts().get_revision(PASS)
    assert revision is not None and revision.down_revision == WINDOW


def test_the_window_ceiling_migration_follows_the_outcome_reason_migration() -> None:
    revision = _scripts().get_revision(WINDOW)
    assert revision is not None and revision.down_revision == REASON


def test_the_outcome_reason_migration_follows_the_paging_migration() -> None:
    revision = _scripts().get_revision(REASON)
    assert revision is not None and revision.down_revision == PAGING


def test_the_paging_migration_follows_the_prompt_evidence_migration() -> None:
    revision = _scripts().get_revision(PAGING)
    assert revision is not None and revision.down_revision == EVIDENCE


def test_the_prompt_evidence_migration_follows_the_thinking_migration() -> None:
    revision = _scripts().get_revision(EVIDENCE)
    assert revision is not None and revision.down_revision == THINKING


def test_the_thinking_migration_follows_the_endpoint_register_migration() -> None:
    revision = _scripts().get_revision(THINKING)
    assert revision is not None and revision.down_revision == REGISTER


def test_the_endpoint_register_migration_follows_the_live_progress_migration() -> None:
    revision = _scripts().get_revision(REGISTER)
    assert revision is not None and revision.down_revision == LIVE


def test_the_live_progress_migration_follows_the_engine_migration() -> None:
    revision = _scripts().get_revision(LIVE)
    assert revision is not None and revision.down_revision == ENGINE


def test_the_engine_migration_follows_the_wsp_provider_migration() -> None:
    revision = _scripts().get_revision(ENGINE)
    assert revision is not None and revision.down_revision == WSP


@pytest.mark.xfail(
    PARENT not in _ids(),
    reason=f"017's {PARENT} is not on this base yet; the pin applies once the stack is rebased "
    "onto it",
    strict=True,
)
def test_the_wsp_migration_follows_017s_run_hub_access() -> None:
    revision = _scripts().get_revision(WSP)
    assert revision is not None and revision.down_revision == PARENT


def test_the_model_verdict_values_are_the_head_migrations_check() -> None:
    """The model's ``value_known`` CHECK (``models.VERDICT_VALUES``) and the head migration's
    (0053: ``mixed`` from 0051, ``out_of_scope`` from 0053) admit the same values: a value the
    evaluator stores (A2 switch (a)) must pass both."""
    import importlib.util
    import re

    from wsp.models import VERDICT_VALUES

    path = BACKEND / "alembic" / "versions" / "0053_wsp_verdict_out_of_scope.py"
    spec = importlib.util.spec_from_file_location("m0053", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert set(re.findall(r"'([a-z_]+)'", module.NEW_VALUES)) == set(VERDICT_VALUES)
    assert {"mixed", "out_of_scope"} <= set(VERDICT_VALUES)


def test_the_model_stop_reasons_are_the_head_migrations_check() -> None:
    """0054: the model's ``stop_reason_known`` (``models.STOP_REASONS``) and the migration's list
    admit the same values, ``abstained`` among them (016 31.5, FR-016.56)."""
    import importlib.util
    import re

    from wsp.models import STOP_REASONS

    path = BACKEND / "alembic" / "versions" / "0054_wsp_submissions.py"
    spec = importlib.util.spec_from_file_location("m0054", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert set(re.findall(r"'([a-z_]+)'", module.NEW_LIST)) == set(STOP_REASONS)
    assert "abstained" in STOP_REASONS


def test_every_revision_id_fits_alembic_version_column():
    """2026-12-29 (PR #15 CI, PostgreSQL): ``alembic_version.version_num`` is VARCHAR(32), so a
    longer revision id upgrades on SQLite and fails on PostgreSQL (StringDataRightTruncation).
    0070 shipped as ``0070_wsp_evaluate_request_outcome`` (33); only the PostgreSQL job saw it.
    """
    too_long = sorted(
        script.revision for script in _scripts().walk_revisions() if len(script.revision) > 32
    )
    assert too_long == []
