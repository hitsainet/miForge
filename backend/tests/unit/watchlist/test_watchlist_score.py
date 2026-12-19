"""027 FR-027.4: the scorer, hand-computed on a tiny model, and on the contract's golden cases.

NC M9 (the control-mean sign flipped in ``position_scores``) turns the hand-computed test and the
golden-case test red. NC M10 (a new seed each boundary) turns the fixed-sample test red.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from core.errors import Refusal
from services import watchlist_source
from services.watchlist_source import Pinned
from tests.support import watchlist_fixtures as wf
from training.watchlist import hook
from training.watchlist import score as scoring

REPO = Path(__file__).resolve().parents[4]


def pinned(**overrides) -> Pinned:
    data = {
        "watchlist": "watch",
        "handoff_id": "h-1",
        "definition_id": scoring.REFERENCE_DEFINITION_ID,
        "aggregation": "mean",
        "layers": wf.LAYERS,
        "concepts": (
            {"concept_index": 0, "token": " test", "token_ids": [7]},
            {"concept_index": 1, "token": " exam", "token_ids": [9]},
        ),
        "control_token_ids": wf.CONTROL_IDS,
        "lens_slug": "example-lens",
        "lens_identity": None,
        "watchlist_sha256": "a" * 64,
        "lens_sha256": "b" * 64,
        "lens": wf.lens_tensors(),
    }
    data.update(overrides)
    return Pinned(**data)


def scorer(model, prompts=wf.PROMPTS, size=3, seed=11, **kw) -> hook.WatchlistScorer:
    return hook.WatchlistScorer(
        kw.pop("pin", None) or pinned(),
        module=model,
        tokenizer=wf.CharTokenizer(),
        prompts=prompts,
        sample={"part_id": "part-1", "split": None, "size": size, "seed": seed},
        run_id="run-w",
        log_path=None,
        session=None,
        base_identity={"repo_id": "x", "unrecorded": {"origin": "instantiated"}},
        **kw,
    )


class TestHandComputed:
    def test_the_score_equals_the_hand_computation_on_a_tiny_model(self):
        """Residual after block 0 (``hidden_states[1]``), lens, current unembedding rows, concept
        minus mean control, mean over positions, mean over the sample. Computed here without the
        scorer's code."""
        model = wf.tiny_model()
        s = scorer(model)
        got = s.scores()
        j_mat = wf.lens_tensors()[0]
        w = model.get_output_embeddings().weight.detach().float()
        expected = torch.zeros(2)
        for ids in s.token_ids:
            with torch.no_grad():
                out = model(torch.tensor([ids]), output_hidden_states=True)
            h = out.hidden_states[1][0].float()
            y = h @ j_mat.T
            concept = torch.stack([y @ w[7], y @ w[9]], dim=1)
            control = torch.stack([y @ w[14], y @ w[21]], dim=1).mean(1, keepdim=True)
            expected += (concept - control).mean(0)
        expected /= len(s.token_ids)
        assert got == pytest.approx(expected.tolist(), rel=1e-5, abs=1e-5)

    def test_the_golden_cases_reproduce_within_the_files_tolerance(self):
        """The contract's golden activations (the same cases the inference server's kernel pins)."""
        data = json.loads((REPO / "docs/schemas/jlens-handoff-cases.json").read_text())
        rel, floor = float(data["golden_relative_tolerance"]), float(data["golden_absolute_floor"])
        ran = 0
        for case in data["scoring_cases"]:
            got = scoring.score_case(case)
            for p, row in enumerate(case["expected"]["per_position"]):
                for c, value in enumerate(row):
                    assert abs(float(got["per_position"][p, c]) - value) <= max(
                        rel * abs(value), floor
                    )
            for name, values in case["expected"]["windows"].items():
                if values is None:
                    assert got["windows"][name] is None
                    continue
                for c, value in enumerate(values):
                    assert abs(float(got["windows"][name][c]) - value) <= max(
                        rel * abs(value), floor
                    )
            ran += 1
        assert ran == len(data["scoring_cases"]) >= 1


class TestTheFixedSample:
    def test_the_sample_is_drawn_once_and_reused(self):
        """M10: the same prompts at every call, chosen by the recorded seed."""
        s = scorer(wf.tiny_model())
        first = list(s.token_ids)
        s.scores()
        s.scores()
        assert s.token_ids == first
        again = scorer(wf.tiny_model())
        assert again.token_ids == first, "the same seed must draw the same sample"
        other = scorer(wf.tiny_model(), seed=12)
        assert other.token_ids != first

    def test_two_calls_on_unchanged_weights_give_one_number(self):
        s = scorer(wf.tiny_model())
        assert s.scores() == s.scores()

    def test_draw_sample_is_seeded_and_ordered(self):
        a = hook.draw_sample(wf.PROMPTS, size=3, seed=5)
        assert a == hook.draw_sample(wf.PROMPTS, size=3, seed=5)
        assert len(a) == 3 and a == sorted(a, key=wf.PROMPTS.index)


class TestTheRegistry:
    def test_the_registry_equals_the_vendored_contracts_definitions(self):
        """IC-4: the ids and their terms (no final norm, bias excluded) match the contract."""
        scoring.assert_matches_contract(watchlist_source.contract())
        assert set(scoring.DEFINITIONS) == set(watchlist_source.contract()["x-scoring-definitions"])

    def test_a_drifted_contract_is_refused(self):
        drifted = dict(watchlist_source.contract())
        drifted["x-scoring-definitions"] = {"other/1": "x"}
        with pytest.raises(Refusal) as caught:
            scoring.assert_matches_contract(drifted)
        assert caught.value.code == "watchlist_definition_registry_drift"

    def test_an_unknown_definition_is_refused_by_name(self):
        with pytest.raises(Refusal) as caught:
            scoring.definition("jlens.other/9")
        assert caught.value.code == "watchlist_definition_unknown"
        assert caught.value.details["known"] == sorted(scoring.DEFINITIONS)
