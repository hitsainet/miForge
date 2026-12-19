"""A float64 reference for the six WSP pooling rules, and the shared tolerance cases built from it.

ENH-018 feature 028, FR-028.24 (FTDD §3.1; BR-005).
``docs/schemas/wsp-scoring-tolerance-cases.json`` is owned here and run by both apps: miForge's
evaluator (``wsp/weight_ops/evaluator.py``, numpy) and miWorkbench's scorer
(``ml/probe_monitor_model.py``, float32 torch). Its ``expected_f64`` values come from THIS module,
which imports neither app's scorer: a case file computed by one of the two implementations would
agree with that implementation by construction.

The reference is the definition both apps restate, written as plainly as possible in float64:
``score_t = w . standardise(z_t) + b``; a channel with ``|std| <= 1e-6`` is zeroed; then one of
``mean``, ``max``, ``last``, ``softmax(tau)``, ``attention`` (weights
``softmax(q . standardise(z_t))``) or ``rolling_mean_max(window)`` (a row no longer than the
window is its mean).

Regenerate with ``python -m tests.support.wsp_reference --write`` from ``backend/``;
``tests/contract/test_wsp_tolerance_cases.py`` fails when the committed file differs from a fresh
build, so the file cannot drift from this module.
"""

from __future__ import annotations

import base64
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

CASES_FILE = (
    Path(__file__).resolve().parents[3] / "docs" / "schemas" / "wsp-scoring-tolerance-cases.json"
)
RULES = ("mean", "max", "last", "softmax", "attention", "rolling_mean_max")
EPS = 1e-6
TOLERANCE = 1e-5
RELATIVE_TOLERANCE = 1e-5
RULE_TEXT = "abs(got - expected) <= tolerance + relative_tolerance * abs(expected)"
D_MODEL = 8
TAU = 0.7
WINDOW = 16
#: A "fail" case moves every expected value by this many times its allowed bound.
PERTURBATION_FACTOR = 10.0


def standardise(z: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    out = np.empty_like(z)
    for c in range(z.shape[1]):
        if abs(std[c]) <= EPS:
            out[:, c] = 0.0
        else:
            out[:, c] = (z[:, c] - mean[c]) / std[c]
    return out


def softmax(x: np.ndarray) -> np.ndarray:
    m = max(float(v) for v in x)
    e = [math.exp(float(v) - m) for v in x]
    s = math.fsum(e)
    return np.array([v / s for v in e])


def row_score(rule: str, head: dict[str, Any], z: np.ndarray, tau: float, window: int) -> float:
    """One row's score in float64."""
    w = np.asarray(head["weight"], dtype=np.float64)
    std = np.asarray(head["std"], dtype=np.float64)
    mean = np.asarray(head["mean"], dtype=np.float64)
    s = standardise(np.asarray(z, dtype=np.float64), mean, std)
    scores = np.array([math.fsum(s[t] * w) + float(head["bias"]) for t in range(s.shape[0])])
    if rule == "mean":
        return math.fsum(scores) / len(scores)
    if rule == "max":
        return float(scores.max())
    if rule == "last":
        return float(scores[-1])
    if rule == "softmax":
        return math.fsum(softmax(scores / tau) * scores)
    if rule == "attention":
        q = np.asarray(head["attention_query"], dtype=np.float64)
        logits = np.array([math.fsum(s[t] * q) for t in range(s.shape[0])])
        return math.fsum(softmax(logits) * scores)
    if rule == "rolling_mean_max":
        n = len(scores)
        if n <= window:
            return math.fsum(scores) / n
        return max(math.fsum(scores[i : i + window]) / window for i in range(n - window + 1))
    raise ValueError(rule)


def decode_activations(case: dict[str, Any]) -> np.ndarray:
    raw = base64.b64decode(case["activations_f16_b64"])
    return np.frombuffer(raw, dtype="<f2").reshape(-1, case["d_model"])


def allowed(expected: float, tolerance: float, relative_tolerance: float) -> float:
    return tolerance + relative_tolerance * abs(expected)


def passes(got: float, expected: float, tolerance: float, relative_tolerance: float) -> bool:
    return abs(got - expected) <= allowed(expected, tolerance, relative_tolerance)


def _f32(a: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(a, dtype=np.float32)]


def _case(
    case_id: str,
    rule: str,
    *,
    seed: int,
    w_scale: float,
    lengths: list[int],
    std_scale: float = 1.0,
    special_std: float | None = None,
    perturb: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    weight = rng.uniform(-w_scale, w_scale, D_MODEL)
    mean = rng.normal(0.0, 0.1, D_MODEL)
    std = rng.uniform(0.5, 1.5, D_MODEL) * std_scale
    if special_std is not None:
        std[0] = special_std
    head = {
        "attention_query": _f32(rng.normal(0.0, 0.5, D_MODEL) * std_scale),
        "bias": float(np.float32(rng.normal(0.0, 0.5))),
        "mean": _f32(mean),
        "std": _f32(std),
        "weight": _f32(weight),
    }
    acts = rng.normal(0.0, 1.0, (sum(lengths), D_MODEL)).astype("<f2")
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    z = acts.astype(np.float64)
    expected = [
        row_score(rule, head, z[offsets[r] : offsets[r + 1]], TAU, WINDOW)
        for r in range(len(lengths))
    ]
    perturbation = None
    if perturb:
        perturbation = {"factor": PERTURBATION_FACTOR, "rows": "all"}
        expected = [
            e + PERTURBATION_FACTOR * allowed(e, TOLERANCE, RELATIVE_TOLERANCE) for e in expected
        ]
    return {
        "activations_f16_b64": base64.b64encode(acts.tobytes()).decode("ascii"),
        "d_model": D_MODEL,
        "expected_f64": expected,
        "head": head,
        "id": case_id,
        "offsets": offsets,
        "perturbation": perturbation,
        "rows": list(range(len(lengths))),
        "rule": rule,
        "tau": TAU,
        "verdict": "fail" if perturb else "pass",
        "window": WINDOW,
    }


def build() -> dict[str, Any]:
    """Every case, deterministic from fixed seeds."""
    regimes = [
        # (name, |w|, row lengths, std scale): |w| 0.05 short rows; |w| 0.05 2,000-token rows;
        # |w| 1.0 with small channel std, so standardised scores reach about 500.
        ("w005_short", 0.05, [5, 17, 40], 1.0),
        ("w005_long", 0.05, [2000, 64], 1.0),
        ("w1_large", 1.0, [40, 2000], 0.006),
    ]
    cases = []
    seed = 1000
    for name, w_scale, lengths, std_scale in regimes:
        for rule in RULES:
            seed += 1
            cases.append(
                _case(
                    f"{rule}_{name}",
                    rule,
                    seed=seed,
                    w_scale=w_scale,
                    lengths=lengths,
                    std_scale=std_scale,
                )
            )
    cases.append(
        _case(
            "std_zero_channel", "mean", seed=2001, w_scale=0.05, lengths=[12, 30], special_std=0.0
        )
    )
    cases.append(
        _case(
            "std_1e-6_channel", "mean", seed=2002, w_scale=0.05, lengths=[12, 30], special_std=1e-6
        )
    )
    for i, (name, w_scale, lengths, std_scale) in enumerate(regimes):
        cases.append(
            _case(
                f"fail_softmax_{name}",
                "softmax",
                seed=3001 + i,
                w_scale=w_scale,
                lengths=lengths,
                std_scale=std_scale,
                perturb=True,
            )
        )
    return {
        "cases": cases,
        "description": (
            "Shared WSP scoring tolerance cases (ENH-018, miForge feature 028, FR-028.24). Owner: "
            "miForge, jointly with miWorkbench's miworkbench-wsp-scoring-v1 rules. expected_f64 is "
            "a float64 reference (miForge backend/tests/support/wsp_reference.py), not either "
            "app's scorer. Activations are float16, little-endian, row-major [tokens, d_model]; "
            "row r is tokens offsets[r]:offsets[r+1]. Each app's float32 implementation must "
            "reach every case's verdict under 'rule' for every listed row ('pass': every row "
            "passes; 'fail': at least one row fails). A channel with |std| <= 1e-6 is zeroed."
        ),
        "relative_tolerance": RELATIVE_TOLERANCE,
        "rule": RULE_TEXT,
        "tolerance": TOLERANCE,
        "version": 1,
    }


def render(doc: dict[str, Any]) -> str:
    return json.dumps(doc, indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":  # pragma: no cover - a generator, run by hand
    text = render(build())
    if "--write" in sys.argv:
        CASES_FILE.write_text(text, encoding="utf-8")
        print(f"wrote {CASES_FILE} ({len(text)} bytes)")
    else:
        print(text[:400])
