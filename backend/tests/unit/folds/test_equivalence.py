"""026 FTASKS 4.1 to 4.4: the equivalence session, the comparison, the report, the verdict.

The server's status and the scorer are scripted through ``run_phase``'s seams (``status_reader``,
``scorer_factory``), each recording its calls; the database is migrated, the session and report
files are real. Controls: M9 (state read), M10 (the comparison on the publish path), M11 (greedy),
M12 (non-vacuity), M13 (tolerance tied to the floor).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from core.errors import Refusal
from services.checkpoints.paths import run_dir
from services.folds import equivalence
from services.folds import report as report_module
from services.folds.report import ControlFigures, Floor, FoldReport, PromptScore
from tests.support.db import migrated_engine
from training.runtypes.tables import FOLDS

BASE, FOLD_W, CONTROL_W = "a" * 64, "f" * 64, "c" * 64
FID, CID, PROFILE = "fold_aaaaaaaaaaaa", "fold_cccccccccccc", "jp_000000000001"
# miServer's served_identity.loaded_at readings (answers r26) and the fold's write time.
WRITTEN = "2026-12-19T00:00:00Z"
T0, T1, T2 = "2026-12-19T01:00:00Z", "2026-12-19T02:00:00Z", "2026-12-19T03:00:00Z"
PROMPTS = [{"text": "The cat", "token_ids": [1, 2]}, {"text": "The dog", "token_ids": [3, 4]}]

# The served model's next-token log-probabilities per state (two prompts, two ids each).
BASE_LP = [{1: -1.0, 2: -2.0}, {3: -1.5, 4: -0.5}]
FLOOR_JITTER = 0.001
REF_LP = [{1: -1.6, 2: -1.4}, {3: -0.9, 4: -1.1}]  # the profile moves them


def _score(lps: Sequence[dict[int, float]], greedy: Sequence[str] = ("x", "y"), jitter=0.0):
    return [
        PromptScore({k: v + jitter for k, v in lp.items()}, g)
        for lp, g in zip(lps, greedy, strict=True)
    ]


def _row(fid: str, role: str, checkpoint: str, control_of: str | None = None) -> dict[str, Any]:
    return {
        "id": fid,
        "checkpoint_name": checkpoint,
        "base_checkpoint_name": "base:base-run:step-5",
        "base_weights_sha256": BASE,
        "intervention_record_id": "r1",
        "profile_id": PROFILE,
        "profile_sha256": "b" * 64,
        "lens_sha256": "d" * 64,
        "gate_decision": "go",
        "gate_record_digest": "e" * 64,
        "primitive": "projective_ablation",
        "layer_scope": {"layers": [0]},
        "patch_digest": "9" * 64,
        "role": role,
        "control_of": control_of,
        "outcome": "written",
        "refusal_code": None,
        "equivalence": "unproven",
        "report_sha256": None,
    }


@pytest.fixture()
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    engine = migrated_engine(tmp_path / "db")
    session = Session(engine)
    session.execute(sa.insert(FOLDS).values(**_row(FID, "fold", "fold-ckpt")))
    session.execute(sa.insert(FOLDS).values(**_row(CID, "control", "control-ckpt", FID)))
    session.commit()
    # The manifests' weights (the real read is test_fold_not_proven's, over written folds).
    weights = {FID: FOLD_W, CID: CONTROL_W}
    monkeypatch.setattr(equivalence, "_weights_of", lambda row, root: weights[row["id"]])
    # The fold's write time, as its manifest records it (the real read: test_fold_mark's rig).
    monkeypatch.setattr(equivalence, "_written_at", lambda row, root: WRITTEN)
    yield {"session": session, "root": tmp_path / "ckpt"}
    session.close()
    engine.dispose()


def _status(weights: str, active: Sequence[str] = (), marker: str | None = T0) -> dict[str, Any]:
    return {
        "served_identity": {
            "weights_sha256": weights,
            "commits_since_load": 0,
            "loaded_at": marker,
        },
        "profiles": [{"profile_id": p, "active": True} for p in active]
        + [{"profile_id": "jp_other00000001", "active": False}],
    }


class Scripted:
    """The scorer: answers per resident weights and active profile; records every call."""

    def __init__(self, table: dict[tuple[str, bool], list[PromptScore]]):
        self.table = table
        self.calls: list[tuple[str, list[dict[str, Any]]]] = []
        self.status: dict[str, Any] = {}

    def factory(self, status: Any) -> Any:
        self.status = status
        return self

    def score(self, prompts: Sequence[Any]) -> list[PromptScore]:
        weights = self.status["served_identity"]["weights_sha256"]
        active = any(p["active"] for p in self.status["profiles"])
        self.calls.append((weights, [p.as_dict() for p in prompts]))
        # The base after its reload scores a little differently (the floor is not zero), so a
        # session that reused the second floor scoring as the base would show it (W10).
        if (weights, active) == (BASE, False) and len(self.calls) == 2:
            return [
                PromptScore({k: v + FLOOR_JITTER for k, v in s.logprobs.items()}, s.greedy)
                for s in self.table[(weights, active)]
            ]
        return self.table[(weights, active)]


def _walk(world: Any, scorer: Scripted, upto: str | None = None) -> dict[str, Any]:
    states = [
        ("floor", _status(BASE, marker=T0), {"prompts": PROMPTS, "dataset_version_id": "dv1"}),
        ("floor", _status(BASE, marker=T1), None),
        ("reference", _status(BASE, [PROFILE], marker=T1), None),
        ("candidate", _status(FOLD_W), None),
        ("candidate_control", _status(CONTROL_W), None),
        ("non_vacuity", _status(BASE, marker=T2), None),
    ]
    answer: dict[str, Any] = {}
    for phase, status, body in states:
        answer = equivalence.run_phase(
            world["session"],
            FID,
            phase,
            body,
            root=world["root"],
            status_reader=lambda s=status: s,
            scorer_factory=scorer.factory,
        )
        if phase == upto:
            break
    return answer


def _table(candidate: list[PromptScore]) -> dict[tuple[str, bool], list[PromptScore]]:
    return {
        (BASE, False): _score(BASE_LP),
        (BASE, True): _score(REF_LP),
        (FOLD_W, False): candidate,
        (CONTROL_W, False): _score(BASE_LP, jitter=0.01),
    }


def _equivalence(world: Any) -> tuple[str, str | None]:
    row = (
        world["session"]
        .execute(sa.select(FOLDS.c.equivalence, FOLDS.c.report_sha256).where(FOLDS.c.id == FID))
        .one()
    )
    return row.equivalence, row.report_sha256


# ------------------------------------------------------------------ 4.1 states and order (M9)


@pytest.mark.parametrize(
    ("phase", "status"),
    [
        ("floor", _status(BASE, [PROFILE])),  # a profile active
        ("floor", _status(FOLD_W)),  # the fold resident
        ("floor", {"served_identity": None, "profiles": []}),  # nothing resident
        # Review 2, finding 3: the base resident and no profile active, but the base was written
        # into after it was loaded (a write-scope edit), so it is not the base as loaded.
        (
            "floor",
            {
                **_status(BASE),
                "served_identity": {**_status(BASE)["served_identity"], "commits_since_load": 1},
            },
        ),
    ],
)
def test_m9_a_wrong_state_refuses_the_phase_with_nothing_scored(world, phase, status) -> None:
    scorer = Scripted(_table(_score(REF_LP)))
    with pytest.raises(Refusal) as err:
        equivalence.run_phase(
            world["session"],
            FID,
            phase,
            {"prompts": PROMPTS},
            root=world["root"],
            status_reader=lambda: status,
            scorer_factory=scorer.factory,
        )
    assert err.value.code == "fold_phase_state_mismatch"
    assert err.value.details["phase"] == phase
    assert scorer.calls == []
    assert not (run_dir(FID, root=world["root"]) / equivalence.SESSION_NAME).exists()


def test_each_later_phase_in_the_wrong_state_is_refused_by_name(world) -> None:
    scorer = Scripted(_table(_score(REF_LP)))
    _walk(world, scorer, upto="floor")  # first floor only
    equivalence.run_phase(
        world["session"],
        FID,
        "floor",
        None,
        root=world["root"],
        status_reader=lambda: _status(BASE, marker=T1),
        scorer_factory=scorer.factory,
    )
    before = len(scorer.calls)
    for phase, wrong in [
        ("reference", _status(BASE)),  # profile not active
        ("reference", _status(BASE, [PROFILE, "jp_extra0000001"])),  # an extra profile
    ]:
        with pytest.raises(Refusal) as err:
            equivalence.run_phase(
                world["session"],
                FID,
                phase,
                None,
                root=world["root"],
                status_reader=lambda w=wrong: w,
                scorer_factory=scorer.factory,
            )
        assert err.value.code == "fold_phase_state_mismatch"
    assert len(scorer.calls) == before


def test_the_floor_reload_must_be_proven(world) -> None:
    """The second floor reading of ``served_identity.loaded_at`` must be a UTC time past the first
    reading and the fold's write time (miServer answers r26)."""
    scorer = Scripted(_table(_score(REF_LP)))
    _walk(world, scorer, upto="floor")  # the first reading: T0
    for marker in (
        T0,  # unmoved
        None,  # not reported
        "t1",  # not a time
        "2026-12-19T00:30:00Z",  # earlier than the first reading
    ):
        with pytest.raises(Refusal) as err:
            equivalence.run_phase(
                world["session"],
                FID,
                "floor",
                None,
                root=world["root"],
                status_reader=lambda m=marker: _status(BASE, marker=m),
                scorer_factory=scorer.factory,
            )
        assert err.value.code == "fold_phase_state_mismatch"
        assert err.value.details["missing_field"] == "served_identity.loaded_at"
    assert len(scorer.calls) == 1


def test_a_reload_before_the_fold_was_written_proves_nothing(world) -> None:
    """Moved between the two readings, but still before the fold's write time: refused; a reload
    past it is accepted (the debt "miServer publishing loaded_at for the reload proof")."""
    scorer = Scripted(_table(_score(REF_LP)))

    def floor(marker: str, body: Any = None) -> Any:
        return equivalence.run_phase(
            world["session"],
            FID,
            "floor",
            body,
            root=world["root"],
            status_reader=lambda: _status(BASE, marker=marker),
            scorer_factory=scorer.factory,
        )

    floor("2026-12-18T22:00:00Z", {"prompts": PROMPTS, "dataset_version_id": "dv1"})
    with pytest.raises(Refusal) as err:
        floor("2026-12-18T23:00:00Z")
    assert err.value.code == "fold_phase_state_mismatch"
    assert "not past the fold's write time" in err.value.message
    assert err.value.details["written_at"] == WRITTEN
    assert len(scorer.calls) == 1
    answer = floor(T1)
    assert answer["phases"][0] == {"phase": "floor", "state": "done", "scorings": 2}


def test_phases_out_of_order_are_refused(world) -> None:
    scorer = Scripted(_table(_score(REF_LP)))
    with pytest.raises(Refusal) as err:
        equivalence.run_phase(
            world["session"],
            FID,
            "reference",
            None,
            root=world["root"],
            status_reader=lambda: _status(BASE, [PROFILE]),
            scorer_factory=scorer.factory,
        )
    assert err.value.code == "fold_phase_out_of_order"
    assert err.value.details["pending"] == "floor"
    assert scorer.calls == []


def test_the_first_floor_needs_the_prompt_set(world) -> None:
    with pytest.raises(Refusal) as err:
        equivalence.run_phase(
            world["session"],
            FID,
            "floor",
            None,
            root=world["root"],
            status_reader=lambda: _status(BASE),
            scorer_factory=Scripted({}).factory,
        )
    assert err.value.code == "fold_phase_prompts_missing"


# ------------------------------------------------------------------ 4.2 to 4.4 the walk


def test_an_exact_fold_is_proven_with_its_report_written(world) -> None:
    scorer = Scripted(_table(_score(REF_LP)))
    answer = _walk(world, scorer)
    assert answer["equivalence"] == "proven"
    # Call count and payload: five scorings (floor x2, reference, candidate, control), each over
    # exactly the session's prompt set; non-vacuity reuses the floor's first.
    assert [w for w, _ in scorer.calls] == [BASE, BASE, BASE, FOLD_W, CONTROL_W]
    assert all(p == PROMPTS for _, p in scorer.calls)
    path = run_dir(FID, root=world["root"]) / equivalence.REPORT_NAME
    report = json.loads(path.read_text("utf-8"))
    assert report["verdict"] == "proven" and report["dataset_version_id"] == "dv1"
    assert report["tolerance"] == max(10 * report["noise_floor"], report["minimum_tolerance"])
    assert report["minimum_tolerance"] == pytest.approx(1.6e-6)  # 1e-6 x |-1.6|
    assert report["minimum_tolerance_applied"] is False
    assert report["control"]["effect"] == pytest.approx(0.01)
    assert _equivalence(world) == ("proven", answer["report"]["report_sha256"])
    # The control row is never published.
    control = (
        world["session"]
        .execute(sa.select(FOLDS.c.equivalence).where(FOLDS.c.id == CID))
        .scalar_one()
    )
    assert control == "unproven"
    with pytest.raises(Refusal) as err:  # a walked session is walked once
        equivalence.run_phase(
            world["session"],
            FID,
            "non_vacuity",
            None,
            root=world["root"],
            status_reader=lambda: _status(BASE),
            scorer_factory=scorer.factory,
        )
    assert err.value.code == "fold_phase_out_of_order"


def test_a_sign_flipped_fold_fails_and_keeps_its_report(world) -> None:
    flipped = [{k: 2 * BASE_LP[i][k] - v for k, v in lp.items()} for i, lp in enumerate(REF_LP)]
    answer = _walk(world, Scripted(_table(_score(flipped))))
    assert answer["equivalence"] == "failed"
    assert answer["report"]["within_tolerance"] is False
    assert _equivalence(world)[0] == "failed"
    assert (run_dir(FID, root=world["root"]) / equivalence.REPORT_NAME).is_file()


def test_m11_one_different_greedy_decode_fails_with_every_logprob_in_tolerance(world) -> None:
    answer = _walk(world, Scripted(_table(_score(REF_LP, greedy=("x", "DIFFERENT")))))
    assert answer["report"]["within_tolerance"] is True
    assert answer["report"]["greedy_identical"] is False
    assert answer["equivalence"] == "failed"


def test_m12_a_no_op_fold_of_a_no_op_profile_fails_non_vacuity(world) -> None:
    table = _table(_score(BASE_LP))
    table[(BASE, True)] = _score(BASE_LP)  # the profile changes nothing; so does the fold
    answer = _walk(world, Scripted(table))
    assert answer["report"]["within_tolerance"] is True
    assert answer["report"]["greedy_identical"] is True
    assert answer["report"]["non_vacuous"] is False
    assert answer["equivalence"] == "failed"


def test_m10_publication_goes_through_the_comparison_once_with_the_phases_scores(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    real = report_module.conclude

    def spy(**kw: Any) -> FoldReport:
        calls.append(kw)
        return real(**kw)

    monkeypatch.setattr(report_module, "conclude", spy)
    candidate = _score(REF_LP)
    _walk(world, Scripted(_table(candidate)))
    assert len(calls) == 1
    kw = calls[0]
    assert kw["reference"] == _score(REF_LP)
    assert kw["candidate"] == candidate
    assert kw["base"] == _score(BASE_LP)
    assert kw["control"] == _score(BASE_LP, jitter=0.01)
    assert kw["floor"].value == pytest.approx(FLOOR_JITTER)


# ------------------------------------------------------------------ 4.3 construction (M13)


def _prompts() -> Any:
    return report_module.compare(_score(REF_LP), _score(REF_LP), tolerance=0.1)


def test_m13_a_tolerance_not_ten_times_the_floor_is_refused() -> None:
    floor = Floor(0.01, "1" * 64, "2" * 64)
    control = ControlFigures(effect=0.0, disagreement=0.0)
    FoldReport(
        floor,
        control,
        tolerance=0.1,
        minimum_tolerance=1e-6,
        prompts=_prompts(),
        non_vacuity=1.0,
        fold_effect=1.0,
    )
    with pytest.raises(ValueError, match="10 x the measured floor"):
        FoldReport(
            floor,
            control,
            tolerance=0.2,
            minimum_tolerance=1e-6,
            prompts=_prompts(),
            non_vacuity=1.0,
            fold_effect=1.0,
        )


def test_a_report_needs_a_measured_floor_and_its_control() -> None:
    control = ControlFigures(effect=0.0, disagreement=0.0)
    with pytest.raises(ValueError, match="floor"):
        FoldReport(
            None,  # type: ignore[arg-type]
            control,
            tolerance=1e-6,
            minimum_tolerance=1e-6,
            prompts=_prompts(),
            non_vacuity=1.0,
            fold_effect=1.0,
        )
    with pytest.raises(ValueError, match="control"):
        FoldReport(
            Floor(0.0, "1" * 64, "2" * 64),
            None,  # type: ignore[arg-type]
            tolerance=1e-6,
            minimum_tolerance=1e-6,
            prompts=_prompts(),
            non_vacuity=1.0,
            fold_effect=1.0,
        )
    with pytest.raises(ValueError):
        Floor(float("nan"), "1" * 64, "2" * 64)
    with pytest.raises(TypeError):  # the control is positional and required
        FoldReport(
            Floor(0.0, "1" * 64, "2" * 64),
            tolerance=1e-6,
            minimum_tolerance=1e-6,
            prompts=_prompts(),  # type: ignore[call-arg]
            non_vacuity=1.0,
            fold_effect=1.0,
        )


def test_the_control_excess_is_the_folds_effect_less_the_controls() -> None:
    """Review 2, finding 5 (BR-044): distinct non-zero figures show a dropped subtraction."""
    floor = Floor(0.01, "1" * 64, "2" * 64)
    report = FoldReport(
        floor,
        ControlFigures(effect=0.25, disagreement=0.0),
        tolerance=0.1,
        minimum_tolerance=1e-6,
        prompts=_prompts(),
        non_vacuity=1.0,
        fold_effect=1.0,
    )
    assert report.control_excess == pytest.approx(0.75)
    assert report.as_dict()["control_excess"] == pytest.approx(0.75)


# ------------------------------------------- review 2 finding 8: the minimum tolerance (D-026-T1)


def _conclude(candidate_lp, *, floor_value: float = 0.0):
    reference = _score(REF_LP)
    return report_module.conclude(
        floor=Floor(floor_value, "1" * 64, "2" * 64),
        control=_score(BASE_LP, jitter=0.01),
        base=_score(BASE_LP),
        reference=reference,
        candidate=_score(candidate_lp),
    )


def _shifted(lps, delta: float):
    return [{k: v + delta for k, v in d.items()} for d in lps]


def test_a_zero_floor_with_a_float_noise_difference_is_proven() -> None:
    built = _conclude(_shifted(REF_LP, 3e-7))
    assert built.floor.value == 0.0
    assert built.minimum_tolerance == pytest.approx(1.6e-6)
    assert built.tolerance == built.minimum_tolerance
    assert built.verdict == "proven"
    doc = built.as_dict()
    assert doc["minimum_tolerance"] == pytest.approx(1.6e-6)
    assert doc["minimum_tolerance_applied"] is True
    assert doc["tolerance"] == doc["minimum_tolerance"]


def test_a_zero_floor_with_a_real_difference_still_fails() -> None:
    built = _conclude(_shifted(REF_LP, 1e-4))
    assert built.tolerance == pytest.approx(1.6e-6)
    assert built.within_tolerance is False and built.verdict == "failed"
    assert built.as_dict()["minimum_tolerance_applied"] is True


def test_the_minimum_has_an_absolute_floor_when_the_scale_is_zero() -> None:
    assert report_module.minimum_tolerance(0.0) == report_module.MIN_TOLERANCE_ABSOLUTE
    assert report_module.minimum_tolerance(50.0) == pytest.approx(5e-5)
    assert report_module.MIN_TOLERANCE_RELATIVE == 1e-6


def test_a_measured_floor_above_the_minimum_keeps_ten_times_the_floor() -> None:
    built = _conclude(REF_LP, floor_value=0.001)
    assert built.tolerance == pytest.approx(0.01)
    assert built.as_dict()["minimum_tolerance_applied"] is False


def test_a_report_with_a_zero_minimum_is_refused() -> None:
    with pytest.raises(ValueError, match="minimum tolerance"):
        FoldReport(
            Floor(0.0, "1" * 64, "2" * 64),
            ControlFigures(effect=0.0, disagreement=0.0),
            tolerance=0.0,
            minimum_tolerance=0.0,
            prompts=_prompts(),
            non_vacuity=1.0,
            fold_effect=1.0,
        )


def test_the_answer_model_carries_the_minimum() -> None:
    from schemas.answers_folds import FoldReport as FoldReportAnswer

    doc = {"fold_id": "f", **_conclude(_shifted(REF_LP, 3e-7)).as_dict()}
    answer = FoldReportAnswer.model_validate(doc).model_dump()
    assert answer["minimum_tolerance"] == pytest.approx(1.6e-6)
    assert answer["minimum_tolerance_applied"] is True
