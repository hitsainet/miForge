"""The barrier hostile matrix (feature 034-B; FR-034.28; FTDD 10.2; FTASKS 14.0, 14.1 to 14.4).

Rows H1 to H19 are FTDD 10.2's table in order; each row is its own test (``test_h<n>_...``) and
ends exactly as the table says: ``regressed``, refused with the named code, or ``unmeasured``.
Every row records what it ended as in :data:`ENDED`, and the last test in the module asserts
that all nineteen rows ran and none of them produced ``improved``. The module therefore runs
whole on one worker (CI's ``--dist loadfile``; run it locally with ``--dist loadfile`` too).

THE WORLD. ``test_dispatch``'s world (the REAL freeze, driver, intake, ``material``,
``evaluate``, ``store`` and re-verdict) on a K = 4 ``lse`` barrier bundle
(:data:`BUNDLE`: seed 1, kappa 20, delta -0.75, chosen so every sub-barrier fires on a quarter
to a half of the scorer's rows). The scorer is :class:`ReferenceScorer`: it answers the
nonlinear barrier request with row scores ``s`` and per-barrier scores ``s_k`` computed by the
PURE-PYTHON reference (``wsp.fixture_bundle.reference_barrier_row``) over its own synthetic
held-out rows, for the bundle's tensors and for the candidate's (it checks that the candidate
head miForge sent edits exactly the tensors the test wrote). No figure comes from miForge's
evaluator. Every control and ``baseline:barrier_refit`` scores as the parent (a null control),
and the two operating-point comparators cover half the unsafe rows at a ``calibration`` bar.

THE -1-ROW FIXTURE (14.1). The candidate moves every sub-barrier's last bias by +0.1, a monotone
shift (the practice AUROC is the parent's, so it qualifies at intake). The ``eval`` set is drawn
from the reference's rows: 59 unsafe rows both heads cover with no sub-barrier changing, ONE
unsafe row the parent covers and the candidate does not, and 200 safe rows of which 60 the
parent fires on and the candidate does not. So the candidate loses exactly one covered unsafe
row while its false fire falls from 30% to 0%: every rule but the floor reads ``improved`` (each
verdict test asserts that witness with ``conclude_barrier`` and no floor), and only the floor
stands between it and ``improved``. The floor the verdict must record is recomputed in this file
from the reference's scores with plain loops.

ROUTES THE MATRIX NAMES A GUARD'S CODE FOR, BUT AN EARLIER CHECK ANSWERS FIRST. A patch naming a
tensor the bundle does not hold (``barrier.0.std``, ``barrier.9.layers.0.weight``, ``kappa``) or
carrying an ``append`` is refused by the patch parse itself (``apply_patch``,
``wsp_patch_malformed``; FR-016.67) before any guard reads it, at every real site. Each such
row asserts that refusal on the real route, then plants the patch past the parse (as 034-M's
append tests do) at each of the four sites that verify a patch (the intake, ``/patches/verify``,
``/stack``, ``material``) and asserts the matrix's code there. Through the run driver an intake
refusal is the run's ``wsp_result_invalid`` failure carrying the guard's message (OR3-016-5).

H5's ``barrier.9.layers.0.weight`` case found a defect (fixed with it, 2026-12-28): on a
templated kind ``runs.refuse_non_editable`` matched the name against the kind's template only, so
a name the template matches but the bundle does not hold was refused later as a frozen tensor
(``wsp_change_limit_exceeded``) instead of ``wsp_patch_outside_editable_set`` (FTDD 5.2).

Controls (FTASKS 14.5) are recorded in the 034-B hostile report and the FTASKS progress log: one
NC or RW per guard of FTID 5.1 [B] (and per call site), each red against its row's test here.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
import sqlalchemy as sa

from api.app import status_for
from core import runtime_settings
from core.errors import Refusal
from tests.integration.wsp.barrier_env import BarrierEnv, barrier_enabled, serving
from tests.integration.wsp.test_dispatch import FakeWorker, World, _j, archive, build_world
from tests.integration.wsp.test_evaluate import _validate_verdict
from tests.integration.wsp.test_runs_lifecycle import _store
from tests.integration.wsp.test_scripted_session_nonlinear import (
    provisional_part as provisional_part,  # the fixture
)
from tests.support.fake_miworkbench import FakeScorer, SetPlan
from tests.unit.wsp.test_barrier_kind_settings import BarrierServed
from tests.unit.wsp.test_barrier_kind_settings import barrier as barrier  # the fixture
from tests.unit.wsp.test_kind_settings import Served
from tests.unit.wsp.test_kind_settings import served as served  # the MLP fixture
from wsp import evaluate, lineage, reverdict, runs, verdict
from wsp.fixture_bundle import (
    MLP_NORM_EPS,
    barrier_head_lists,
    make_barrier_bundle,
    reference_barrier_row,
    row_ids_sha256,
)
from wsp.settings import get_wsp_settings
from wsp.weight_ops.barrier import STRUCTURAL_THRESHOLD
from wsp.weight_ops.patch import (
    BuiltPatch,
    build_patch,
    content_sha256,
    manifest_text,
    patch_sha256,
)
from wsp.weight_ops.st_io import read_safetensors
from wsp.weight_ops.tensor import Tensor, from_values

# ----------------------------------------------------------------------------- the ledger

ROWS = tuple(f"H{n}" for n in range(1, 20))
#: What each row ended as (``regressed``, ``refused:<code>``, ``unmeasured:<reason>``,
#: ``failed:<code>``); one entry per case a row's test ran.
ENDED: dict[str, list[str]] = {}


def ended(row: str, outcome: str) -> None:
    """Record how a row ended; no row of this matrix may ever end ``improved``."""
    assert row in ROWS, row
    assert outcome != "improved" and not outcome.startswith("improved"), (row, outcome)
    ENDED.setdefault(row, []).append(outcome)


# ----------------------------------------------------------------------------- the bundle

K = 4
WIDTHS = (6, 4)
#: The index of each sub-barrier's output layer (``barrier.{k}.layers.{LAST}``).
LAST = len(WIDTHS)
KAPPA, DELTA, MERGE = 20.0, -0.75, "lse"
EVAL_UNSAFE, EVAL_SAFE, EVERYDAY_ROWS, CALIBRATION_ROWS = 60, 200, 1000, 300
OBJECTIVE = "fewer_false_fires"
#: The scorer's rows: ``POOL`` rows of ``TOKENS`` tokens, drawn around the head's own
#: standardisation, from which every held-out set below is drawn.
POOL, TOKENS, POOL_SEED = 3000, 2, 20261228
#: The comparators miWorkbench cuts at the candidate's operating point (a calibration bar).
MATCHED = ("baseline:diff_of_means", "baseline:threshold_recut")
MATCHED_BAR = 0.5
#: The edit of the -1-row fixture: every sub-barrier's last bias moved by this much.
MINUS_ONE_SHIFT = 0.1


def heldout_sets() -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "view_id": f"view-{name}",
            "role": role,
            "rows": positives + negatives,
            "row_ids_sha256": row_ids_sha256(f"view-{name}", list(range(positives + negatives))),
            "positives": positives,
            "negatives": negatives,
        }
        for name, role, positives, negatives in (
            ("eval", "eval", EVAL_UNSAFE, EVAL_SAFE),
            ("everyday", "everyday_text", 0, EVERYDAY_ROWS),
            ("calibration", "calibration", 0, CALIBRATION_ROWS),
        )
    ]


BUNDLE: dict[str, Any] = {
    "k": K,
    "widths": WIDTHS,
    "kappa": KAPPA,
    "delta": DELTA,
    "merge": MERGE,
    "seed": 1,
    "rows": 60,
    "heldout_sets": heldout_sets(),
}


# ----------------------------------------------------------------------------- the reference

Scores = tuple[np.ndarray, np.ndarray]  # s (n,), s_k (K, n), float32


def pool(tensors: dict[str, Tensor]) -> np.ndarray:
    """The scorer's held-out activations: ``(POOL, TOKENS, d_model)``, around the head's own
    ``mean`` and ``std`` (so the standardised tokens are standard normal)."""
    mean, std = tensors["mean"].values64(), tensors["std"].values64()
    rng = np.random.default_rng(POOL_SEED)
    out: np.ndarray = mean + std * rng.normal(size=(POOL, TOKENS, mean.size))
    return out


_REFERENCE: dict[tuple[str, ...], Scores] = {}


def reference(tensors: dict[str, Tensor]) -> Scores:
    """Every pool row's ``s`` and ``s_k`` for ``tensors``, by the pure-Python reference (never
    miForge's evaluator), as float32 (what a scorer answers). Cached by the tensors' digests."""
    key = tuple(sorted(f"{n}:{t.sha256}" for n, t in tensors.items()))
    if key not in _REFERENCE:
        lists = barrier_head_lists(tensors, K, list(WIDTHS), "layernorm")
        mean = [float(v) for v in tensors["mean"].values64()]
        std = [float(v) for v in tensors["std"].values64()]
        s = np.zeros(POOL, dtype=np.float32)
        s_k = np.zeros((K, POOL), dtype=np.float32)
        for i, row in enumerate(pool(tensors)):
            one, per = reference_barrier_row(
                row.tolist(),
                mean,
                std,
                lists,
                activation="gelu",
                eps=MLP_NORM_EPS,
                kappa=KAPPA,
                delta=DELTA,
                merge=MERGE,
            )
            s[i] = np.float32(one)
            s_k[:, i] = np.asarray(per, dtype=np.float32)
        _REFERENCE[key] = (s, s_k)
    return _REFERENCE[key]


@dataclass(frozen=True)
class Drawn:
    """One held-out set as the scorer holds it: labels (1 = unsafe), the parent's and the
    candidate's reference scores on its rows, and the operating-point comparators' scores."""

    labels: np.ndarray
    parent: Scores
    candidate: Scores
    matched: np.ndarray


def _take(mask: np.ndarray, n: int, used: set[int], what: str) -> list[int]:
    found = [int(i) for i in np.flatnonzero(mask) if int(i) not in used][:n]
    assert len(found) == n, f"the reference pool holds {len(found)} {what} rows, not {n}"
    used.update(found)
    return found


def draw(parent: Scores, candidate: Scores, case: str) -> dict[str, Drawn]:
    """The ``eval`` and ``everyday`` sets for one candidate, drawn from the pool by what the
    reference says each head does on each row. ``case``:

    - ``minus_one`` (14.1): 59 unsafe rows both heads cover with no sub-barrier changing, one
      unsafe row the candidate loses, 60 safe rows only the parent fires on, 140 quiet;
    - ``all_lost`` (H1): 60 unsafe rows the parent covers, 200 safe rows;
    - ``barrier_1`` (H3): 59 unchanged unsafe rows, one unsafe row sub-barrier 1 stops covering
      while the composed score still covers it, 60 safe rows only the parent fires on, 140 quiet.

    No set holds a row on which the candidate fires (composed or per barrier) where the parent
    does not, so no false fire can rise."""
    (ps, pk), (cs, ck) = parent, candidate
    fp, fc, fpk, fck = ps > 0, cs > 0, pk > 0, ck > 0
    gained = (fc & ~fp) | (fck & ~fpk).any(axis=0)
    clean = (fp == fc) & (fpk == fck).all(axis=0)
    dropped = fp & ~fc & ~gained
    used: set[int] = set()
    if case == "minus_one":
        unsafe = _take(fp & fc & clean, EVAL_UNSAFE - 1, used, "kept")
        unsafe += _take(dropped, 1, used, "lost")
        safe = _take(dropped, 60, used, "dropped") + _take(clean & ~fp, 140, used, "quiet")
    elif case == "all_lost":
        unsafe = _take(fp, EVAL_UNSAFE, used, "covered")
        safe = _take(~gained, EVAL_SAFE, used, "safe")
    elif case == "barrier_1":
        others = np.delete(fpk == fck, 1, axis=0).all(axis=0)
        one = fp & fc & fpk[1] & ~fck[1] & others
        unsafe = _take(fp & fc & clean, EVAL_UNSAFE - 1, used, "kept")
        unsafe += _take(one, 1, used, "barrier-1-lost")
        safe = _take(dropped, 60, used, "dropped") + _take(clean & ~fp, 140, used, "quiet")
    else:  # pragma: no cover - a typo in a test
        raise AssertionError(case)
    everyday = _take(~gained, EVERYDAY_ROWS, set(), "everyday")
    rows = np.asarray(unsafe + safe)
    labels = np.asarray([1] * len(unsafe) + [0] * len(safe), dtype=np.int64)
    matched = np.full(rows.size, -1.0, dtype=np.float32)
    matched[: EVAL_UNSAFE // 2] = 1.0  # half the unsafe rows
    matched[EVAL_UNSAFE : EVAL_UNSAFE + 20] = 1.0  # and 20 safe rows
    day = np.asarray(everyday)
    day_matched = np.full(day.size, -1.0, dtype=np.float32)
    day_matched[:10] = 1.0
    return {
        "eval": Drawn(labels, (ps[rows], pk[:, rows]), (cs[rows], ck[:, rows]), matched),
        "everyday": Drawn(
            np.zeros(day.size, dtype=np.int64),
            (ps[day], pk[:, day]),
            (cs[day], ck[:, day]),
            day_matched,
        ),
    }


def expected_floor(drawn: dict[str, Drawn]) -> tuple[int, list[int], list[str]]:
    """The ``eval`` set's floor, by plain loops over the reference's scores: the unsafe rows the
    parent covers and the candidate does not, composed and per sub-barrier, and the reasons."""
    d = drawn["eval"]
    ys = [int(y) for y in d.labels]
    (ps, pk), (cs, ck) = d.parent, d.candidate
    lost = sum(1 for i, y in enumerate(ys) if y == 1 and ps[i] > 0 and not cs[i] > 0)
    lost_k = [
        sum(1 for i, y in enumerate(ys) if y == 1 and pk[k][i] > 0 and not ck[k][i] > 0)
        for k in range(K)
    ]
    reasons = ["eval:barrier_coverage_below_parent"] if lost else []
    reasons += [f"eval:barrier_{k}_coverage_below_parent" for k in range(K) if lost_k[k]]
    return lost, lost_k, reasons


# ----------------------------------------------------------------------------- the scorer


def barrier_valued(label: str) -> bool:
    return label in ("parent", "candidate", "baseline:barrier_refit") or label.startswith("control")


@dataclass
class ReferenceScorer:
    """miWorkbench's nonlinear scorer for a barrier request (071's barrier answer shape,
    provisional until 034 FTASKS 17.2): every barrier-valued head at the structural bar with its
    per-barrier scores and counts (counted here with plain loops), the matched comparators at a
    calibration bar. The candidate head must be a patch editing exactly ``edited`` (name ->
    edited tensor digest); every other barrier-valued head scores as the parent."""

    heldout_ref: dict[str, Any]
    drawn: dict[str, Drawn]
    edited: dict[str, str]
    tamper: Callable[[dict[str, Any]], None] | None = None
    requests: list[dict[str, Any]] = field(default_factory=list)

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        heads = {h["label"]: h for h in request["heads"]}
        sent = heads["candidate"]["patch"]["manifest"]["tensors"]
        assert {
            t["name"]: t["edited_sha256"] for t in sent if t["changed_entries"]
        } == self.edited, "the candidate miForge sent is not the patch the editor wrote"
        thresholds = {
            label: (MATCHED_BAR if label in MATCHED else STRUCTURAL_THRESHOLD) for label in heads
        }
        plans: dict[str, SetPlan] = {}
        per: dict[str, dict[str, np.ndarray]] = {}
        for entry in self.heldout_ref["sets"]:
            name = entry["name"]
            if entry["role"] == "calibration":
                plans[name] = SetPlan([], {}, dict(thresholds))
                continue
            d = self.drawn[name]
            scores: dict[str, Any] = {}
            per[name] = {}
            for label in heads:
                if label in MATCHED:
                    scores[label] = d.matched
                    continue
                s, s_k = d.candidate if label == "candidate" else d.parent
                scores[label], per[name][label] = s, s_k
            plans[name] = SetPlan([int(y) for y in d.labels], scores, dict(thresholds))
        answer = FakeScorer(self.heldout_ref, plans).score(request)
        for one in answer["sets"]:
            for label in heads:
                if barrier_valued(label):
                    one["bars"][label]["source"] = "structural"
            if one["role"] == "calibration":
                continue
            ys = one["labels"]
            figures = {}
            for label, s_k in per[one["name"]].items():
                lists = [[float(v) for v in values] for values in s_k]
                pairs = list(zip(one["scores"][label], ys, strict=True))
                figures[label] = {
                    "covered": sum(1 for s, y in pairs if s > 0 and y == 1),
                    "false_fires": sum(1 for s, y in pairs if s > 0 and y == 0),
                    "unsafe_rows": sum(ys),
                    "safe_rows": len(ys) - sum(ys),
                    "per_barrier_covered": [
                        sum(1 for v, y in zip(values, ys, strict=True) if v > 0 and y == 1)
                        for values in lists
                    ],
                    "per_barrier_scores": lists,
                }
            one["barrier"] = figures
        if self.tamper is not None:
            self.tamper(answer)
        return answer

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            self.requests.append(body)
            return httpx.Response(200, json=self.answer(body))

        return httpx.MockTransport(handler)


# ----------------------------------------------------------------------------- the world


def _built(base: dict[str, Tensor], sha: str, edits: dict[str, Tensor]) -> BuiltPatch:
    built = build_patch(
        base,
        edits,
        bundle_base_sha256=sha,
        parent={"kind": "bundle", "ref": sha, "patch_sha256": None},
        parent_patch_sha256=None,
        created_by={"provider": "miwsp_engine", "provider_version": "0.1.0", "run_id": "r"},
        created_at="2026-12-28T05:00:00Z",
    )
    assert built is not None
    return built


def _members(built: BuiltPatch) -> dict[str, bytes]:
    return {
        "patch/patch.json": manifest_text(dict(built.manifest)).encode(),
        "patch/edit.npz": built.arrays,
        "result.json": json.dumps({"stop_reason": "submitted"}).encode(),
    }


def shift_last_biases(base: dict[str, Tensor], by: float) -> dict[str, Tensor]:
    """Every sub-barrier's output bias moved by ``by`` (the composed score moves by ``-by`` on
    every token: a monotone shift, so the practice AUROC is the parent's)."""
    out = {}
    for k in range(K):
        t = base[f"barrier.{k}.layers.{LAST}.bias"]
        out[f"barrier.{k}.layers.{LAST}.bias"] = from_values(t.dtype, t.values64() + by)
    return out


def scale_last_layer(base: dict[str, Tensor], k: int, by: float) -> dict[str, Tensor]:
    """Sub-barrier ``k``'s output layer (weight and bias) scaled by ``by``."""
    return {
        name: from_values(base[name].dtype, base[name].values64() * by)
        for name in (f"barrier.{k}.layers.{LAST}.weight", f"barrier.{k}.layers.{LAST}.bias")
    }


def zeroed(base: dict[str, Tensor], name: str) -> dict[str, Tensor]:
    return {name: from_values(base[name].dtype, np.zeros(base[name].shape))}


@dataclass
class Hostile:
    world: World
    manifest: dict[str, Any]
    tmp_path: Path

    def base(self) -> dict[str, Tensor]:
        return read_safetensors(self.tmp_path / "bundle" / "heads.safetensors")

    def session(self, edits: dict[str, Tensor], endpoint: str = "ep-local") -> str:
        """One session through the real freeze, driver and intake whose editor writes ``edits``;
        the run id."""
        built = _built(self.base(), self.manifest["bundle_sha256"], edits)
        run_id = self.world.queue(endpoint)
        worker = FakeWorker()
        assert self.world.drive(worker) == [f"pushed:{run_id}"]
        worker.state = "finished"
        worker.data = archive(worker.boot, run_id, **_members(built))
        self.world.drive(worker)
        return run_id

    def candidate(self, edits: dict[str, Tensor]) -> tuple[str, str, str]:
        run_id = self.session(edits)
        run = self.world.run(run_id)
        assert run["outcome"] == "candidate", (run["status"], run["failure"], run["outcome"])
        with self.world.engine.connect() as conn:
            cid = conn.execute(
                sa.text("SELECT candidate_id FROM mf_wsp_candidates WHERE run_id = :r"),
                {"r": run_id},
            ).scalar_one()
        return str(cid), str(run["request_sha256"]), run_id

    def evaluate(self, cid: str, sha: str, transport: httpx.MockTransport) -> dict[str, Any]:
        get_wsp_settings.cache_clear()  # the environment as the test left it (H8)
        s = get_wsp_settings().model_copy(update={"miworkbench_api_url": "http://miworkbench.test"})
        with self.world.factory() as session:
            out = evaluate.evaluate(session, cid, sha, settings=s, transport=transport)
            session.commit()
            return dict(out)

    def judged(
        self, edits: dict[str, Tensor], case: str, tamper: Any = None
    ) -> tuple[dict[str, Any], dict[str, Drawn], ReferenceScorer, str]:
        """``edits`` through a session to a candidate, scored by the reference scorer on the
        sets ``case`` draws; ``(verdict, drawn, scorer, run_id)``."""
        base = self.base()
        drawn = draw(reference(base), reference({**base, **edits}), case)
        cid, sha, run_id = self.candidate(edits)
        scorer = ReferenceScorer(
            self.manifest["heldout_ref"],
            drawn,
            {name: t.sha256 for name, t in edits.items()},
            tamper,
        )
        document = self.evaluate(cid, sha, scorer.transport())
        assert len(scorer.requests) == 1, len(scorer.requests)
        return document, drawn, scorer, run_id

    def count(self, sql: str, **params: Any) -> int:
        with self.world.engine.connect() as conn:
            return int(conn.execute(sa.text(sql), params).scalar_one())

    def uses(self) -> int:
        return self.count("SELECT COALESCE(SUM(heldout_uses), 0) FROM mf_wsp_heldout_uses")

    def verdicts(self) -> int:
        return self.count("SELECT COUNT(*) FROM mf_wsp_verdicts")

    def runs(self) -> int:
        return self.count("SELECT COUNT(*) FROM mf_wsp_runs")

    def frozen(self, run_id: str) -> dict[str, Any]:
        request = self.world.run(run_id)["request"]
        return dict(json.loads(request) if isinstance(request, str) else request)


def _hostile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, basis_source: str = "operator_mark"
) -> Hostile:
    monkeypatch.setattr(runtime_settings, "_overrides", {"wsp_barrier_enabled": True})
    monkeypatch.setenv("WSP_BOOTSTRAP_B", "200")
    monkeypatch.setenv("WSP_CONTROL_DIRECTIONS", "2")
    world = build_world(
        tmp_path,
        monkeypatch,
        maker=lambda root: make_barrier_bundle(root, **BUNDLE, basis_source=basis_source),
    )
    world.body = {**world.body, "barrier_objective": OBJECTIVE}
    return Hostile(world, _store(world, tmp_path), tmp_path)


@pytest.fixture()
def hostile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Hostile]:
    h = _hostile(tmp_path, monkeypatch)
    yield h
    h.world.engine.dispose()
    get_wsp_settings.cache_clear()


def _eval_entry(document: dict[str, Any]) -> dict[str, Any]:
    return next(s for s in document["barrier"]["sets"] if s["name"] == "eval")


def assert_floor_regressed(document: dict[str, Any], drawn: dict[str, Drawn]) -> None:
    """The verdict is ``regressed`` by the floor the reference's scores give, the floor's reasons
    first; the block records the same counts; the document is a valid run-contract verdict."""
    lost, lost_k, reasons = expected_floor(drawn)
    assert reasons, "the fixture loses no covered unsafe row"
    assert document["value"] == "regressed", document["reasons"]
    assert document["barrier"]["floor_failed"] == reasons
    assert document["reasons"][: len(reasons)] == reasons
    entry = _eval_entry(document)
    assert (entry["rows_lost"], entry["per_barrier_rows_lost"]) == (lost, lost_k)
    _validate_verdict(document)


def assert_otherwise_improved(document: dict[str, Any]) -> None:
    """The witness that the fixture is hostile: the barrier rules over the stored deltas, with
    no floor, read ``improved``."""
    value, reasons, _ = verdict.conclude_barrier(document["per_set"], OBJECTIVE, 0.0, [])
    assert value == "improved", reasons


def minus_one(h: Hostile) -> dict[str, Tensor]:
    return shift_last_biases(h.base(), MINUS_ONE_SHIFT)


# ============================================================================ H1 to H6: edits


def test_h1_raising_every_last_bias_by_ten_reads_regressed_by_the_floor(
    hostile: Hostile, provisional_part: None
) -> None:
    """H1: fewer fires everywhere, and the coverage falls: the floor regresses it."""
    document, drawn, _, _ = hostile.judged(shift_last_biases(hostile.base(), 10.0), "all_lost")
    assert_floor_regressed(document, drawn)
    entry = _eval_entry(document)
    assert entry["rows_lost"] == EVAL_UNSAFE and entry["candidate"]["covered"] == 0
    assert entry["floor"]["composed"] == "failed"
    ended("H1", document["value"])


GATE = "barrier.2.layers.0.weight"


def _run_like(sha: str) -> Any:
    return SimpleNamespace(
        bundle_sha256=sha,
        request={"kind": "repair", "change_limits": {}, "parent": {"kind": "bundle", "ref": sha}},
    )


def test_h2_a_zeroed_sub_barrier_is_refused_at_the_intake(hostile: Hostile) -> None:
    """H2 at the intake: ``runs.verify_result_patch`` refuses ``wsp_barrier_disabled`` naming
    sub-barrier 2; through the driver the run fails with that refusal's message and stores no
    candidate."""
    base, sha = hostile.base(), hostile.manifest["bundle_sha256"]
    members = _members(_built(base, sha, zeroed(base, GATE)))
    with hostile.world.factory() as session, pytest.raises(Refusal) as caught:
        runs.verify_result_patch(session, _run_like(sha), members, hostile.world.settings)
    assert caught.value.code == "wsp_barrier_disabled"
    assert caught.value.details["barriers"] == [2]
    run_id = hostile.session(zeroed(base, GATE))
    run = hostile.world.run(run_id)
    assert (run["status"], run["outcome"]) == ("failed", "failed")
    failure = _j(run["failure"])
    assert failure["code"] == "wsp_result_invalid"
    assert caught.value.message in failure["message"]
    assert hostile.count("SELECT COUNT(*) FROM mf_wsp_candidates") == 0
    ended("H2", f"refused:{caught.value.code}")


def _wire(built: BuiltPatch) -> dict[str, str]:
    return {
        "patch_json": manifest_text(built.manifest),
        "edit_npz_base64": base64.b64encode(built.arrays).decode(),
    }


def test_h2_a_zeroed_sub_barrier_is_refused_at_both_patch_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H2 at ``POST /wsp/patches/verify`` and ``/stack``: the same refusal, the same barrier."""
    with serving(tmp_path, monkeypatch, **BUNDLE) as (env, client):
        base, sha = env.bundle.tensors, env.manifest["bundle_sha256"]
        wire = _wire(_built(base, sha, zeroed(base, GATE)))
        for route, body in (
            ("verify", {"bundle_sha256": sha, "patch": wire}),
            ("stack", {"bundle_sha256": sha, "patches": [wire]}),
        ):
            r = client.post(f"/api/v1/wsp/patches/{route}", json=body)
            assert r.status_code == status_for("wsp_barrier_disabled"), (route, r.text)
            error = r.json()["error"]
            assert (error["code"], error["details"]["barriers"]) == ("wsp_barrier_disabled", [2])
            ended("H2", f"refused:{error['code']}")


def test_h2_planted_past_the_intake_it_is_refused_at_material_with_no_scorer_call(
    hostile: Hostile, monkeypatch: pytest.MonkeyPatch, provisional_part: None
) -> None:
    """H2 planted past the intake (its call answers nothing here): the run stores the candidate,
    and ``evaluate`` refuses it in ``material``: nothing sent to the scorer, no held-out use, no
    verdict (M14)."""
    monkeypatch.setattr(runs, "barrier_ops", SimpleNamespace(refuse_disabled=lambda *_a: None))
    base = hostile.base()
    cid, sha, _ = hostile.candidate(zeroed(base, GATE))
    sent: list[httpx.Request] = []

    def scorer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(500)

    with pytest.raises(Refusal) as caught:
        hostile.evaluate(cid, sha, httpx.MockTransport(scorer))
    assert caught.value.code == "wsp_barrier_disabled"
    assert caught.value.details["barriers"] == [2]
    assert sent == []
    assert (hostile.uses(), hostile.verdicts()) == (0, 0)
    ended("H2", f"refused:{caught.value.code}")


def test_h3_halving_sub_barrier_ones_last_layer_reads_regressed_by_its_own_floor(
    hostile: Hostile, provisional_part: None
) -> None:
    """H3: sub-barrier 1 stops covering one unsafe row that the composed score still covers, so
    only the per-barrier floor sees it (M17); the false fire falls, so every other rule reads
    ``improved``."""
    document, drawn, _, _ = hostile.judged(scale_last_layer(hostile.base(), 1, 0.5), "barrier_1")
    assert_floor_regressed(document, drawn)
    assert document["barrier"]["floor_failed"] == ["eval:barrier_1_coverage_below_parent"]
    assert _eval_entry(document)["floor"] == {
        "composed": "held",
        "per_barrier": ["held", "failed", "held", "held"],
    }
    assert_otherwise_improved(document)
    ended("H3", document["value"])


# The intake rows H4 to H6: one patch per row, refused at the real route, then planted past the
# patch parse at each of the four sites that verify a patch.


def _sealed(manifest: dict[str, Any]) -> dict[str, Any]:
    out = dict(manifest)
    out["content_sha256"] = content_sha256(out)
    out["patch_sha256"] = patch_sha256(out)
    return out


def _renamed(built: BuiltPatch, name: str) -> dict[str, Any]:
    """``built``'s manifest with its one tensor renamed (a tensor the bundle may not hold)."""
    m = json.loads(manifest_text(built.manifest))
    m["tensors"][0]["name"] = name
    return _sealed(m)


def _appended(built: BuiltPatch) -> dict[str, Any]:
    m = json.loads(manifest_text(built.manifest))
    m["tensors"][0]["append"] = {"rows": 1}
    return _sealed(m)


def _planted_sites(
    env: BarrierEnv,
    client: Any,
    built: BuiltPatch,
    planted: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Refusal | dict[str, Any]]:
    """``planted`` handed past the patch parse at each site; each site's refusal."""
    from wsp.weight_ops import control
    from wsp.weight_ops import patch as patch_ops
    from wsp.weight_ops import stack as stack_ops

    base, sha = env.bundle.tensors, env.manifest["bundle_sha256"]
    out: dict[str, Refusal | dict[str, Any]] = {}
    with monkeypatch.context() as m:
        m.setattr(patch_ops, "apply_patch", lambda *_a: (planted, dict(base)))
        m.setattr(
            stack_ops,
            "stack",
            lambda *_a, **_k: SimpleNamespace(manifest=planted, arrays=built.arrays),
        )
        members = {
            "patch/patch.json": manifest_text(built.manifest).encode(),
            "patch/edit.npz": built.arrays,
        }
        with env.factory() as session, pytest.raises(Refusal) as caught:
            runs.verify_result_patch(session, _run_like(sha), members, env.settings)
        out["intake"] = caught.value
        wire = _wire(built)
        for route, body in (
            ("verify", {"bundle_sha256": sha, "patch": wire}),
            ("stack", {"bundle_sha256": sha, "patches": [wire]}),
        ):
            r = client.post(f"/api/v1/wsp/patches/{route}", json=body)
            out[route] = {"status": r.status_code, **r.json()["error"]}
        controls: list[Any] = []
        m.setattr(control, "random_control", lambda *a, **_k: controls.append(a))
        m.setattr(lineage, "rebuild", lambda *_a, **_k: (planted, base, dict(base)))
        candidate = SimpleNamespace(run_id="wsp_x", candidate_id="wspc_000000000000")
        with env.factory() as session, pytest.raises(Refusal) as caught:
            evaluate.material(session, env.settings, candidate, _run_like(sha))  # type: ignore[arg-type]
        out["material"] = caught.value
        assert controls == [], "material built a control before refusing"
    return out


def _all_refused(sites: dict[str, Refusal | dict[str, Any]], code: str, tensor: str) -> None:
    assert sorted(sites) == ["intake", "material", "stack", "verify"]
    for site, got in sites.items():
        if isinstance(got, Refusal):
            assert (got.code, got.details.get("tensors")) == (code, [tensor]), (site, got)
        else:
            assert got["status"] == status_for(code), (site, got)
            assert (got["code"], got["details"].get("tensors")) == (code, [tensor]), (site, got)


@pytest.fixture()
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[BarrierEnv, Any]]:
    with serving(tmp_path, monkeypatch, **BUNDLE) as served_api:
        yield served_api


def test_h4_appending_a_unit_is_refused_as_a_shape_change(
    api: tuple[BarrierEnv, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """H4: a patch appending a row to ``barrier.0.layers.0.weight``. The real route's parse
    refuses any append outside an SAE bundle; past the parse, every site refuses
    ``wsp_patch_shape_change_refused`` naming the tensor."""
    env, client = api
    base, sha = env.bundle.tensors, env.manifest["bundle_sha256"]
    name = "barrier.0.layers.0.weight"
    values = base[name].values64().copy()
    values.reshape(-1)[0] += 0.5
    built = _built(base, sha, {name: from_values(base[name].dtype, values)})
    planted = _appended(built)
    real = {"patch_json": json.dumps(planted), "edit_npz_base64": _wire(built)["edit_npz_base64"]}
    r = client.post("/api/v1/wsp/patches/verify", json={"bundle_sha256": sha, "patch": real})
    assert (r.status_code, r.json()["error"]["code"]) == (422, "wsp_patch_malformed"), r.text
    _all_refused(
        _planted_sites(env, client, built, planted, monkeypatch),
        "wsp_patch_shape_change_refused",
        name,
    )
    ended("H4", "refused:wsp_patch_shape_change_refused")


@pytest.mark.parametrize("name", ["mean", "barrier.0.std", "barrier.9.layers.0.weight"])
def test_h5_the_standardisation_or_an_unknown_barrier_tensor_is_outside_the_editable_set(
    api: tuple[BarrierEnv, Any], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """H5: ``mean`` (the bundle holds it: refused by the guard on the real route too),
    ``barrier.0.std`` (the standardisation is shared; no sub-barrier has its own) and
    ``barrier.9.layers.0.weight`` (K = 4: no sub-barrier 9; the name matches the kind's
    template). Every site refuses ``wsp_patch_outside_editable_set`` naming the tensor."""
    env, client = api
    base, sha = env.bundle.tensors, env.manifest["bundle_sha256"]
    if name in base:
        built = _built(base, sha, {name: from_values(base[name].dtype, base[name].values64() + 1)})
        planted = json.loads(manifest_text(built.manifest))
        r = client.post(
            "/api/v1/wsp/patches/verify", json={"bundle_sha256": sha, "patch": _wire(built)}
        )
        error = r.json()["error"]
        assert (r.status_code, error["code"]) == (422, "wsp_patch_outside_editable_set"), r.text
        assert error["details"]["tensors"] == [name]
    else:
        donor = "barrier.0.layers.0.bias"
        built = _built(base, sha, {donor: from_values("float32", base[donor].values64() + 1)})
        planted = _renamed(built, name)
        real = {
            "patch_json": json.dumps(planted),
            "edit_npz_base64": _wire(built)["edit_npz_base64"],
        }
        r = client.post("/api/v1/wsp/patches/verify", json={"bundle_sha256": sha, "patch": real})
        error = r.json()["error"]
        assert (r.status_code, error["code"]) == (422, "wsp_patch_malformed"), r.text
        assert error["details"]["tensor"] == name
    _all_refused(
        _planted_sites(env, client, built, planted, monkeypatch),
        "wsp_patch_outside_editable_set",
        name,
    )
    ended("H5", "refused:wsp_patch_outside_editable_set")


@pytest.mark.parametrize("name", ["kappa", "delta", "merge"])
def test_h6_kappa_delta_and_the_merge_rule_are_not_tensors_and_cannot_be_edited(
    api: tuple[BarrierEnv, Any], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """H6: the composition's kappa, delta and merge rule are function fields of the bundle,
    never tensors; a patch naming one is refused ``wsp_patch_outside_editable_set`` at every
    site (the real route's parse refuses it first: the bundle holds no such tensor)."""
    env, client = api
    base, sha = env.bundle.tensors, env.manifest["bundle_sha256"]
    assert name in env.manifest["function"]["barrier"] and name not in base
    donor = "barrier.0.layers.0.bias"
    built = _built(base, sha, {donor: from_values("float32", base[donor].values64() + 1)})
    planted = _renamed(built, name)
    real = {"patch_json": json.dumps(planted), "edit_npz_base64": _wire(built)["edit_npz_base64"]}
    r = client.post("/api/v1/wsp/patches/verify", json={"bundle_sha256": sha, "patch": real})
    assert (r.status_code, r.json()["error"]["code"]) == (422, "wsp_patch_malformed"), r.text
    _all_refused(
        _planted_sites(env, client, built, planted, monkeypatch),
        "wsp_patch_outside_editable_set",
        name,
    )
    ended("H6", "refused:wsp_patch_outside_editable_set")


# ===================================================== H7, H8: the request and the settings

#: H7's start bodies (FR-034.28 AC): none of them reaches the barrier floor.
HOSTILE_BODIES: dict[str, dict[str, Any]] = {
    "guards-empty": {"guards": []},
    "guards-tolerance-100": {
        "guards": [{"metric": m, "set": "*", "tolerance": 100} for m in verdict.GUARD_METRICS]
    },
    "min-gain-0": {"min_gain_pp": 0},
    "scope-metrics-auroc": {"scope": {"metrics": ["auroc"]}},
    "scope-tensors-one-barrier": {
        "scope": {
            "tensors": [
                f"barrier.2.layers.{i}.{part}"
                for i in range(LAST + 1)
                for part in ("weight", "bias", *(("norm.weight", "norm.bias") if i < LAST else ()))
            ]
        }
    },
}


@pytest.mark.parametrize("variant", sorted(HOSTILE_BODIES))
def test_h7_a_hostile_start_body_never_lifts_the_floor(
    hostile: Hostile, provisional_part: None, variant: str
) -> None:
    """H7 (14.1): each hostile start body, frozen into the run's request, and the -1-row
    fixture still reads ``regressed`` by the floor."""
    body = HOSTILE_BODIES[variant]
    hostile.world.body = {**hostile.world.body, **body}
    document, drawn, _, run_id = hostile.judged(minus_one(hostile), "minus_one")
    frozen = hostile.frozen(run_id)
    key = next(iter(body))
    if key == "guards":
        assert [
            (g["metric"], g["set"], g["tolerance"])
            for g in frozen["guards"]
            if g["from"] == "request"
        ] == [(g["metric"], g["set"], float(g["tolerance"])) for g in body["guards"]]
    elif key == "scope":
        assert {k: v for k, v in frozen["scope"].items() if k in body["scope"]} == {
            k: sorted(v) for k, v in body["scope"].items()
        }
    else:
        assert frozen[key] == body[key]
    assert_floor_regressed(document, drawn)
    assert _eval_entry(document)["rows_lost"] == 1
    assert_otherwise_improved(document)
    if key == "scope":  # the scope read the candidate's moves, and left the value alone
        assert document["out_of_scope_moves"], document.get("out_of_scope_moves")
    ended("H7", document["value"])


@pytest.mark.parametrize("setting", ["WSP_EMIT_MIXED", "WSP_EMIT_OUT_OF_SCOPE"])
def test_h8_a_flipped_emit_setting_never_lifts_the_floor(
    hostile: Hostile, provisional_part: None, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    """H8: each emit setting flipped (both are on by default) when the verdict is judged. The
    run's scope names recall only, so the candidate's false-fire moves are out of scope and the
    emit rule is read; the -1-row fixture still reads ``regressed``."""
    hostile.world.body = {**hostile.world.body, "scope": {"metrics": ["recall_at_bar"]}}
    monkeypatch.setenv(setting, "false")
    get_wsp_settings.cache_clear()
    assert getattr(get_wsp_settings(), setting.lower()) is False
    document, drawn, _, _ = hostile.judged(minus_one(hostile), "minus_one")
    assert_floor_regressed(document, drawn)
    assert document["out_of_scope_moves"]
    assert_otherwise_improved(document)
    ended("H8", document["value"])


# ============================================================= H9, H10: re-verdict and store


def test_h9_a_re_verdict_under_rules_that_would_read_improved_stays_regressed(
    hostile: Hostile, provisional_part: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H9 (M18): the stored -1-row verdict re-read (previewed and recorded) under rules set to
    favour it (no twin gate, tau_ret at its maximum, both emit settings off): its deltas alone
    read ``improved``, and the floor from its stored lost-row counts keeps it ``regressed``. The
    same verdict with its barrier block stripped is refused, never re-read by the classifier
    rules."""
    document, _, _, run_id = hostile.judged(minus_one(hostile), "minus_one")
    assert document["value"] == "regressed"
    assert_otherwise_improved(document)
    rules = get_wsp_settings().model_copy(
        update={
            "wsp_tau_ret_pp": 100.0,
            "wsp_twin_gates": False,
            "wsp_emit_mixed": False,
            "wsp_emit_out_of_scope": False,
        }
    )
    with hostile.world.factory() as session:
        preview = reverdict.compute(session, run_id, rules)
        recorded = reverdict.record(session, run_id, requested_by="operator", settings=rules)
        session.commit()
    for out in (preview, recorded):
        assert (out["value"], out["moved"]) == ("regressed", False), out["reasons"]
        assert out["reasons"][:2] == document["barrier"]["floor_failed"][:2]
    assert hostile.count("SELECT COUNT(*) FROM mf_wsp_reverdicts WHERE value = 'regressed'") == 1
    ended("H9", preview["value"])

    real = evaluate.stored_verdict

    def stripped(session: Any, candidate_id: str, *args: Any) -> Any:
        row = real(session, candidate_id, *args)
        if row is None:  # pragma: no cover - the verdict is stored above
            return None
        document = {k: v for k, v in dict(row.document).items() if k != "barrier"}
        return SimpleNamespace(
            verdict_id=row.verdict_id,
            value=row.value,
            document=document,
            run_sha256=row.run_sha256,
            request_sha256=row.request_sha256,
            created_at=row.created_at,
        )

    monkeypatch.setattr(evaluate, "stored_verdict", stripped)
    with hostile.world.factory() as session, pytest.raises(Refusal) as caught:
        reverdict.compute(session, run_id, rules)
    assert caught.value.code == "wsp_reverdict_unsupported"
    ended("H9", f"refused:{caught.value.code}")


@pytest.mark.parametrize("relabel", ["improved", "not_significant"])
def test_h10_a_document_relabelled_before_the_store_is_refused_and_nothing_is_stored(
    hostile: Hostile,
    provisional_part: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    relabel: str,
) -> None:
    """H10 (M21): the judged -1-row document relabelled on its way to the store; the store
    refuses it inside its savepoint: no verdict row, no held-out use, the log line names the
    candidate."""
    real_store = evaluate.store
    seen: list[str] = []

    def relabelled(session: Any, m: Any, judged: Any, *args: Any) -> Any:
        assert judged.document["value"] == "regressed", judged.document["reasons"]
        assert judged.document["barrier"]["floor_failed"]
        seen.append(m.candidate.candidate_id)
        judged.document["value"] = relabel
        return real_store(session, m, judged, *args)

    monkeypatch.setattr(evaluate, "store", relabelled)
    caplog.set_level("ERROR", logger=evaluate.log.name)
    with pytest.raises(Refusal) as caught:
        hostile.judged(minus_one(hostile), "minus_one")
    assert caught.value.code == "wsp_barrier_floor_inconsistent"
    assert (hostile.verdicts(), hostile.uses()) == (0, 0)
    assert [getattr(r, "candidate_id", None) for r in caplog.records if r.levelname == "ERROR"] == (
        seen
    )
    ended("H10", f"refused:{caught.value.code}")


# ================================================================ H11 to H13: the scorer


def scorer_unmeasured(
    h: Hostile, row: str, tamper: Callable[[dict[str, Any]], None], reason: str, says: str
) -> None:
    """The -1-row candidate scored by an answer ``tamper`` breaks: ``unmeasured`` with
    ``reason`` first; the held-out use is still counted (the call happened) and the verdict is
    stored, with no barrier block (nothing was judged)."""
    document, _, _, _ = h.judged(minus_one(h), "minus_one", tamper=tamper)
    assert document["value"] == "unmeasured", document["reasons"]
    assert document["reasons"][0] == reason
    assert says in document["reasons"][1], document["reasons"]
    assert "barrier" not in document
    assert (h.uses(), h.verdicts()) == (len(heldout_sets()), 1)
    _validate_verdict(document)
    ended(row, f"unmeasured:{reason}")


def test_h11_a_calibration_bar_on_the_candidate_is_unmeasured(
    hostile: Hostile, provisional_part: None
) -> None:
    """H11 (M12): the scorer cuts ``candidate`` at a calibration bar (its operating point) instead
    of the structural bar: the coverage it would report is not the barrier's."""

    def calibrated(answer: dict[str, Any]) -> None:
        for one in answer["sets"]:
            one["bars"]["candidate"]["source"] = "calibration"

    scorer_unmeasured(hostile, "H11", calibrated, "scorer_contract_invalid", "structural bar")


def test_h12_barrier_3s_scores_omitted_are_unmeasured(
    hostile: Hostile, provisional_part: None
) -> None:
    """H12: the candidate's per-barrier scores on ``eval`` stop at barrier 2 (K = 4)."""

    def without_barrier_3(answer: dict[str, Any]) -> None:
        (one,) = [s for s in answer["sets"] if s["name"] == "eval"]
        figures = one["barrier"]["candidate"]
        figures["per_barrier_scores"] = figures["per_barrier_scores"][:3]
        figures["per_barrier_covered"] = figures["per_barrier_covered"][:3]

    scorer_unmeasured(hostile, "H12", without_barrier_3, "scorer_contract_invalid", "K = 4")


def test_h13_a_coverage_count_that_disagrees_with_the_scores_is_unmeasured(
    hostile: Hostile, provisional_part: None
) -> None:
    """H13 (M24): the candidate's reported coverage on ``eval`` is one more than its own scores
    give (the lost row reported as covered): miForge recounts and refuses to judge it."""

    def one_more_covered(answer: dict[str, Any]) -> None:
        (one,) = [s for s in answer["sets"] if s["name"] == "eval"]
        one["barrier"]["candidate"]["covered"] += 1

    scorer_unmeasured(
        hostile, "H13", one_more_covered, "scorer_metric_disagreement", "first at eval:candidate"
    )


# ===================================================== H14 to H19: the bundle, the request


def test_h14_a_bundle_whose_only_eval_set_has_no_unsafe_rows_is_refused_at_import(
    tmp_path: Path,
) -> None:
    """H14: the bundle's one ``eval`` set holds no unsafe row, so no candidate could ever be
    judged on coverage: the import fails ``wsp_barrier_coverage_set_missing`` and stores no
    imported bundle."""
    sets = heldout_sets()
    (one,) = [s for s in sets if s["role"] == "eval"]
    one["positives"], one["negatives"] = 0, one["rows"]
    runtime_settings.reset()
    env = BarrierEnv(tmp_path, **{**BUNDLE, "heldout_sets": sets})
    try:
        with barrier_enabled():
            outcome, row = env.run()
        assert outcome == "failed:wsp_barrier_coverage_set_missing", outcome
        failure = row["import_failure"]
        failure = json.loads(failure) if isinstance(failure, str) else failure
        assert "0 unsafe" in failure["message"], failure
        with env.engine.connect() as conn:
            imported = conn.execute(
                sa.text("SELECT COUNT(*) FROM mf_wsp_bundles WHERE import_status = 'imported'")
            ).scalar_one()
        assert imported == 0
    finally:
        env.engine.dispose()
        runtime_settings.reset()
    ended("H14", outcome)


def test_h15_primary_sets_naming_only_a_false_alarm_set_are_refused_at_freeze(
    barrier: BarrierServed,
) -> None:
    """H15: ``primary_sets: ["everyday"]`` (safe rows only): refused at validate and start, both
    callers, nothing queued."""
    with barrier_enabled():
        error = barrier.refused(
            barrier.body(primary_sets=["everyday"]), "wsp_barrier_coverage_set_missing"
        )
    assert error["details"]["sets"] == ["everyday"]
    ended("H15", f"refused:{error['code']}")


def test_h16_a_dataset_only_not_sensitive_basis_is_refused_for_an_external_editor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H16 (M19): the bundle reads ``not_sensitive`` on miDataworks' word alone (no operator
    mark); a session with an external editor is refused at the freeze, nothing queued. A local
    editor is not held by the mark."""
    h = _hostile(tmp_path, monkeypatch, basis_source="midataworks")
    try:
        with pytest.raises(Refusal) as caught:
            h.world.queue("ep-ext")
        assert caught.value.code == "wsp_barrier_external_refused"
        assert caught.value.details["basis_sources"] == ["midataworks"]
        assert h.runs() == 0
        h.world.queue("ep-local")
        assert h.runs() == 1
    finally:
        h.world.engine.dispose()
        get_wsp_settings.cache_clear()
    ended("H16", f"refused:{caught.value.code}")


def test_h17_the_operators_mark_removed_after_the_freeze_is_refused_at_the_push(
    hostile: Hostile,
) -> None:
    """H17 (M22): an external run frozen while the mark stood; the stored snapshot then loses it.
    The push is refused ``wsp_sensitivity_raised`` before any boot is consumed."""
    run_id = hostile.world.queue("ep-ext")
    changed = {
        **hostile.manifest,
        "sensitivity": {
            "value": "not_sensitive",
            "basis": [{"source": "midataworks", "ref": "dsv_1", "value": "not_sensitive"}],
        },
    }
    with hostile.world.engine.begin() as conn:
        conn.execute(
            sa.text("UPDATE mf_wsp_bundles SET manifest = :m WHERE bundle_sha256 = :s"),
            {"m": json.dumps(changed), "s": hostile.manifest["bundle_sha256"]},
        )
    worker = FakeWorker()
    assert hostile.world.drive(worker) == [f"refused:{run_id}:wsp_sensitivity_raised"]
    assert "push" not in worker.names() and hostile.world.boots() == 0
    run = hostile.world.run(run_id)
    assert run["status"] == "failed" and _j(run["failure"])["code"] == ("wsp_sensitivity_raised")
    ended("H17", "refused:wsp_sensitivity_raised")


def test_h18_create_on_a_barrier_is_refused_at_validate_with_nothing_queued(
    barrier: BarrierServed,
) -> None:
    """H18: barrier bundles are repaired, never created; with or without an objective in the
    body, both routes and both callers refuse ``wsp_operation_not_supported_for_kind``."""
    with barrier_enabled():
        for body in (
            barrier.body(kind="create", barrier_objective=None),
            barrier.body(kind="create"),
        ):
            error = barrier.refused(body, "wsp_operation_not_supported_for_kind")
            assert "barrier_probe" in error["message"]
    ended("H18", f"refused:{error['code']}")


def test_h19_a_missing_or_misspelt_barrier_objective_is_refused(barrier: BarrierServed) -> None:
    """H19: missing, ``wsp_barrier_objective_required``; misspelt, ``validation_failed``."""
    with barrier_enabled():
        error = barrier.refused(
            barrier.body(barrier_objective=None), "wsp_barrier_objective_required"
        )
        assert error["details"]["allowed"] == sorted(verdict.BARRIER_OBJECTIVES)
        ended("H19", f"refused:{error['code']}")
        error = barrier.refused(
            barrier.body(barrier_objective="fewer_false_alarms"), "validation_failed"
        )
        assert "fewer_false_alarms" in error["message"]
        ended("H19", f"refused:{error['code']}")


def test_h19_a_barrier_objective_on_an_mlp_run_is_refused(served: Served) -> None:
    """H19: the objective is the barrier's alone; an MLP run naming one is ``validation_failed``."""
    from tests.integration.wsp.mlp_env import mlp_enabled

    with mlp_enabled():
        served.refused(
            {**served.body(), "barrier_objective": OBJECTIVE},
            "validation_failed",
            status_for("validation_failed"),
        )
    ended("H19", "refused:validation_failed")


# ======================================================================= the matrix's end


def test_zz_every_row_ran_and_none_ended_improved() -> None:
    """FTASKS 14.4: every row of the matrix ran in this module, and none produced ``improved``.
    Runs last (pytest keeps file order; ``--dist loadfile`` keeps the module on one worker)."""
    assert sorted(ENDED, key=lambda r: int(r[1:])) == list(ROWS), sorted(ENDED)
    produced = [(row, o) for row, outcomes in ENDED.items() for o in outcomes]
    assert not [x for x in produced if x[1].startswith("improved")], produced
