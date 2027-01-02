"""A ``barrier_probe`` scoring request passes the VENDORED scoring contract and is sent (034 FTASKS
17.2; ENH-019).

A barrier bundle's held-out sets carry their label counts (``positives``/``negatives``,
FR-034.22), and ``evaluate.build_nonlinear_request`` sends the bundle's ``heldout_ref`` verbatim.
miWorkbench's barrier half (071, ``b231f5605``) added both fields to the contract's ``HeldoutSet``,
which is closed to unknown keys. A copy vendored before that (miWorkbench ``47faeff68``) refuses
every barrier request ``scorer_contract_invalid`` before it leaves, and nothing else showed it:
miForge's CI skips the cross-repo byte check, and the scripted barrier sessions stand in for the
nonlinear contract parts (``provisional_part``). This test reads the real vendored file through the
client's own validator, so a stale copy is red here in every environment, the public mirror
included.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from clients import miworkbench
from wsp import evaluate
from wsp.fixture_bundle import make_barrier_bundle

#: The contract's id pattern is ``wsb_`` plus 12 hex digits; the fixture's default id is not.
BUNDLE_ID = "wsb_0123456789ab"


def _request(tmp_path: Path) -> dict[str, Any]:
    manifest = make_barrier_bundle(tmp_path / "b", bundle_id=BUNDLE_ID).manifest
    patch = {"manifest": {"tag": "p"}, "edit_npz_b64": "AAAA"}
    return evaluate.build_nonlinear_request(
        SimpleNamespace(
            run_id="wspr_test",
            request={"primary_sets": ["eval"], "change_limits": {"max_changed_entries": 9}},
        ),
        SimpleNamespace(candidate_id="wspc_test", patch_sha256="a" * 64),
        manifest,
        patch,
        patch,
        [(f"control:{n}", patch) for n in range(1, 6)],
    )


def test_a_barrier_request_carries_the_label_counts(tmp_path: Path) -> None:
    """The precondition the contract check below depends on: without the counts in the request,
    the check would pass against a stale contract too."""
    sets = _request(tmp_path)["heldout_ref"]["sets"]
    assert sets and all(
        isinstance(s.get("positives"), int) and isinstance(s.get("negatives"), int) for s in sets
    )


@pytest.mark.parametrize("cap", [8, evaluate.NONLINEAR_MAX_HEADS_PER_CALL])
def test_every_call_of_a_barrier_request_passes_the_vendored_contract(
    tmp_path: Path, cap: int
) -> None:
    request = _request(tmp_path)
    assert request["bundle_kind"] == "barrier_probe"
    for call in evaluate.split_request(request, cap):
        assert miworkbench._shape_errors("nonlinear_request", call) == []


def test_a_barrier_request_is_sent_not_refused_as_contract_invalid(tmp_path: Path) -> None:
    """Through the client's real path (no stand-in validator): the request goes out, and the
    scorer's own answer (here ``scorer_busy``) is what comes back."""
    request = _request(tmp_path)
    sent: list[dict[str, Any]] = []

    def handler(r: httpx.Request) -> httpx.Response:
        sent.append(json.loads(r.content))
        return httpx.Response(503, json={"detail": {"code": "scorer_busy", "message": "m"}})

    with (
        miworkbench.scorer_client(
            "http://miworkbench.test", httpx.MockTransport(handler), deadline_s=5
        ) as client,
        pytest.raises(miworkbench.ScoreRefused) as refused,
    ):
        miworkbench.score(client, request)
    assert refused.value.code == "scorer_busy"
    assert sent == [request]
    counts = [(s["positives"], s["negatives"]) for s in sent[0]["heldout_ref"]["sets"]]
    assert counts == [(120, 280), (0, 2000)]
