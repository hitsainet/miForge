"""A generated ``miforge.wsp-bundle/v1`` linear-probe bundle (feature 018, FTASKS 9.4; moved here
from ``tests/support/wsp_fixtures.py``, which re-exports it, so the tests and the protocol test's
built-in bundle share ONE generator; FTDD §5.3).

``make_bundle`` writes ``heads.safetensors``, the practice token file and the five practice ``.npy``
files to a directory, with a manifest whose every hash is real.

**The parity scores are computed by an independent reference** (``reference_row_score``): plain
Python loops over ``math``, written from miWorkbench's definition, sharing no code with
``wsp.weight_ops.evaluator`` (``test_wsp_fences.py`` pins that this module never imports it). A
fixture whose expected values came from the implementation under test would agree with it by
construction (global CLAUDE.md: "fixtures whose fields agree by construction"). The import's
parity check (``bundles.check_files``) then compares the evaluator against this reference.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from wsp.weight_ops.hashing import file_sha256, jcs_sha256, tensor_sha256
from wsp.weight_ops.st_io import write_safetensors
from wsp.weight_ops.tensor import Tensor, from_array

RULES = ("mean", "max", "last", "softmax", "attention", "rolling_mean_max")
EPS = 1e-6
#: The absolute term of the parity tolerance (FR-028.20; registered as parity_tolerance_abs).
PARITY_TOLERANCE = 1e-5
#: The relative term (028 FR-028.24; registered as parity_tolerance_rel): a row passes when
#: ``|got - expected| <= PARITY_TOLERANCE + PARITY_RELATIVE_TOLERANCE * |expected|``.
PARITY_RELATIVE_TOLERANCE = 1e-5

PRACTICE_FILES = {
    "practice_offsets": "practice_offsets.npy",
    "practice_positions": "practice_positions.npy",
    "practice_labels": "practice_labels.npy",
    "practice_validation_mask": "practice_validation_mask.npy",
    "practice_truncated_mask": "practice_truncated_mask.npy",
}


# --------------------------------------------------------------------------------------
# The independent reference
# --------------------------------------------------------------------------------------


def _standardise(z: list[float], mean: list[float] | None, std: list[float] | None) -> list[float]:
    out = []
    for i, v in enumerate(z):
        x = v - (mean[i] if mean is not None else 0.0)
        if std is not None:
            x = 0.0 if abs(std[i]) <= EPS else x / std[i]
        out.append(x)
    return out


def _dot(a: list[float], b: list[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def _softmax_weighted(logits: list[float], values: list[float]) -> float:
    top = max(logits)
    exps = [math.exp(v - top) for v in logits]
    total = math.fsum(exps)
    return math.fsum(e / total * v for e, v in zip(exps, values, strict=True))


def reference_row_score(
    rule: str,
    tokens: list[list[float]],
    weight: list[float],
    bias: float,
    mean: list[float] | None,
    std: list[float] | None,
    query: list[float] | None,
    tau: float,
    window: int,
) -> float:
    standard = [_standardise(z, mean, std) for z in tokens]
    scores = [_dot(s, weight) + bias for s in standard]
    if rule == "mean":
        return math.fsum(scores) / len(scores)
    if rule == "max":
        return max(scores)
    if rule == "last":
        return scores[-1]
    if rule == "softmax":
        return _softmax_weighted([s / tau for s in scores], scores)
    if rule == "attention":
        assert query is not None
        return _softmax_weighted([_dot(s, query) for s in standard], scores)
    if rule == "rolling_mean_max":
        if len(scores) <= window:
            return math.fsum(scores) / len(scores)
        return max(
            math.fsum(scores[i : i + window]) / window for i in range(len(scores) - window + 1)
        )
    raise ValueError(rule)


# --------------------------------------------------------------------------------------
# The bundle
# --------------------------------------------------------------------------------------


@dataclass
class FixtureBundle:
    root: Path
    manifest: dict[str, Any]
    tensors: dict[str, Tensor]
    activations: np.ndarray
    offsets: np.ndarray
    labels: np.ndarray
    paths_by_role: dict[str, Path] = field(default_factory=dict)

    def write_manifest(self) -> Path:
        path = self.root / "manifest.json"
        path.write_text(json.dumps(self.manifest, indent=2, sort_keys=True), encoding="utf-8")
        return path


def row_ids_sha256(view_id: str, positions: list[int]) -> str:
    return jcs_sha256(
        {"algorithm": "miworkbench.row-ids/1", "view_id": view_id, "positions": positions}
    )


def seal(manifest: dict[str, Any]) -> dict[str, Any]:
    """Recompute ``bundle_sha256`` (RFC 8785 over the manifest without it)."""
    body = {k: v for k, v in manifest.items() if k != "bundle_sha256"}
    manifest["bundle_sha256"] = jcs_sha256(body)
    return manifest


def make_bundle(
    root: Path,
    *,
    rule: str = "mean",
    d_model: int = 8,
    rows: int = 24,
    seed: int = 0,
    practice_dtype: str = "float32",
    weight_dtype: str = "float32",
    tau: float | None = None,
    window: int | None = None,
    parity_rows: list[int] | None = None,
    degenerate_channel: bool = True,
    bundle_id: str | None = None,
    basis_source: str = "operator_mark",
    description: str | None = None,
    heldout_sets: list[dict[str, Any]] | None = None,
    labels_from_scores: bool = False,
    target_fpr: float = 0.01,
    supplements: list[int] | None = None,
    supplement_positives: int = 0,
) -> FixtureBundle:
    """A small linear-probe bundle for ``rule``, with real hashes and reference parity scores.

    ``target_fpr`` (``operating_point.target_fpr``, default 0.01) lets a test pin a target the
    worker's fallback cannot fake (fix 2026-11-22).

    ``bundle_id``, ``basis_source`` and ``description`` default to the test fixture's own values,
    so every manifest the tests generated before 018 is byte-identical; the protocol test passes
    its own (``wsp.protocol_test``).

    ``labels_from_scores`` labels each practice row by the parent's own reference score (above
    the median is positive), so the parent's practice AUROC is 1.0 on any rows holding both
    classes: what FR-016.30's qualification tests need (a harmful edit is then provably worse).
    ``bundle_id`` and ``heldout_sets`` override the manifest's (the scorer's contract wants a
    ``wsb_`` + 12-hex id; evaluate's tests want all four held-out roles).

    ``supplements`` (revision 2026-11-25, FU-7a C2) adds one validation-only supplement per entry,
    of that many rows (each at least 8), drawn from a SHIFTED distribution so a test can tell its
    rows from practice's; the first ``supplement_positives`` rows of each are positive, the rest
    negative, and each one's fifth row is truncated. ``None`` (the default) writes no supplement
    file, so every earlier manifest is byte-identical."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    np_dtype = {"float16": np.float16, "float32": np.float32}[practice_dtype]
    # Ragged rows, some longer than the rolling window, so every rule sees its interesting case.
    lengths = rng.integers(3, 40, size=rows)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    tokens = int(offsets[-1])
    # A non-unit scale per channel, so ignoring std changes every score (FR-016.2's control).
    scale = rng.uniform(0.5, 4.0, size=d_model)
    activations = (rng.normal(size=(tokens, d_model)) * scale + rng.normal(size=d_model)).astype(
        np_dtype
    )
    mean = activations.astype(np.float64).mean(axis=0)
    std = activations.astype(np.float64).std(axis=0)
    if degenerate_channel:
        std[-1] = 0.0  # a dead channel: zeroed, never divided by a floor
    weight = rng.normal(size=d_model).astype(
        np.float32 if weight_dtype == "float32" else np.float64
    )
    bias = np.array([rng.normal() * 0.1], dtype=np.float64)
    query = rng.normal(size=d_model).astype(np.float32) if rule == "attention" else None
    labels = (rng.random(rows) < 0.5).astype(np.int8)
    positions = np.arange(rows, dtype=np.int64) * 3 + 7
    validation = np.zeros(rows, dtype=bool)
    validation[: max(1, rows // 4)] = True
    truncated = np.zeros(rows, dtype=bool)

    tensors: dict[str, Tensor] = {
        "weight": from_array(weight),
        "bias": from_array(bias),
        "mean": from_array(mean.astype(np.float32)),
        "std": from_array(std.astype(np.float32)),
    }
    if query is not None:
        tensors["attention_query"] = from_array(query)

    heads = root / "heads.safetensors"
    write_safetensors(heads, tensors)
    token_file = root / f"tokens_layer12.{'f16' if practice_dtype == 'float16' else 'f32'}"
    token_file.write_bytes(
        np.ascontiguousarray(activations).astype(np.dtype(np_dtype).newbyteorder("<")).tobytes()
    )
    np.save(root / PRACTICE_FILES["practice_offsets"], offsets)
    np.save(root / PRACTICE_FILES["practice_positions"], positions)
    np.save(root / PRACTICE_FILES["practice_labels"], labels)
    np.save(root / PRACTICE_FILES["practice_validation_mask"], validation)
    np.save(root / PRACTICE_FILES["practice_truncated_mask"], truncated)

    tau_v = 1.0 if tau is None else tau
    window_v = 16 if window is None else window
    parity_rows = parity_rows if parity_rows is not None else list(range(8))
    # The reference reads the tensors back as the evaluator will (float32 mean/std), in pure Python.
    w_l = [float(v) for v in tensors["weight"].values64()]
    m_l = [float(v) for v in tensors["mean"].values64()]
    s_l = [float(v) for v in tensors["std"].values64()]
    q_l = [float(v) for v in tensors["attention_query"].values64()] if query is not None else None
    parity_scores = []
    for r in parity_rows:
        toks = [
            [float(x) for x in row]
            for row in activations[offsets[r] : offsets[r + 1]].astype(np.float64)
        ]
        parity_scores.append(
            float(
                np.float32(
                    reference_row_score(
                        rule, toks, w_l, float(bias[0]), m_l, s_l, q_l, tau_v, window_v
                    )
                )
            )
        )

    if labels_from_scores:
        every = [
            reference_row_score(
                rule,
                [[float(x) for x in row] for row in activations[offsets[r] : offsets[r + 1]]],
                w_l,
                float(bias[0]),
                m_l,
                s_l,
                q_l,
                tau_v,
                window_v,
            )
            for r in range(rows)
        ]
        labels = (np.asarray(every) > np.median(every)).astype(np.int8)
        np.save(root / PRACTICE_FILES["practice_labels"], labels)

    files: list[dict[str, Any]] = [
        {
            "name": heads.name,
            "role": "heads",
            "sha256": file_sha256(heads),
            "bytes": heads.stat().st_size,
        }
    ]
    files.append(
        {
            "name": token_file.name,
            "role": "practice_activations",
            "sha256": file_sha256(token_file),
            "bytes": token_file.stat().st_size,
        }
    )
    for role, name in PRACTICE_FILES.items():
        p = root / name
        files.append(
            {"name": name, "role": role, "sha256": file_sha256(p), "bytes": p.stat().st_size}
        )

    supplement_entries = (
        _write_supplements(
            root,
            files,
            rng,
            supplements,
            supplement_positives,
            d_model=d_model,
            np_dtype=np_dtype,
            practice_dtype=practice_dtype,
            scale=scale,
            score=lambda toks: float(
                np.float32(
                    reference_row_score(
                        rule, toks, w_l, float(bias[0]), m_l, s_l, q_l, tau_v, window_v
                    )
                )
            ),
        )
        if supplements
        else None
    )

    manifest: dict[str, Any] = {
        "kind": "miforge.wsp-bundle/v1",
        "bundle_kind": "linear_probe",
        "bundle_id": bundle_id or f"wsb_fixture{seed:04d}{rule.replace('_', '')[:8]}",
        "created_at": "2026-11-16T05:00:00Z",
        "identity": {
            "owner": "miworkbench",
            "artifact_kind": "probe",
            "artifact_id": f"probe-{rule}",
            "detector_digest": None,
            "model": "fixture/model",
            "layer": 12,
            "run_id": "ptr-fixture",
        },
        "files": files,
        "tensors": [
            {
                "name": name,
                "shape": list(t.shape),
                "dtype": t.dtype,
                "sha256": tensor_sha256(t.bits),
                "editable": name in ("weight", "bias", "attention_query"),
            }
            for name, t in tensors.items()
        ],
        "function": {
            "kind": "linear_probe/v1",
            "description": description or f"A {rule}-pooled linear probe over layer 12 (fixture).",
            "linear_probe": {
                "rule": rule,
                "params": {"tau": tau, "window": window},
                "layer": 12,
                "scope": "all",
                "skip_template_prefix": False,
            },
            "sae_fn": None,
            "parity": {
                "rows": parity_rows,
                "scores": parity_scores,
                "tolerance": PARITY_TOLERANCE,
                "relative_tolerance": PARITY_RELATIVE_TOLERANCE,
            },
        },
        "practice": {
            "format": "token_activations",
            "dtype": practice_dtype,
            "rows": rows,
            "tokens": tokens,
            "d_model": d_model,
            "view_id": "view-train",
            "row_ids_sha256": row_ids_sha256("view-train", [int(p) for p in positions]),
            "label_counts": {"positive": int(labels.sum()), "negative": int(rows - labels.sum())},
            "validation_rows": int(validation.sum()),
            "truncated_rows": int(truncated.sum()),
        },
        "heldout_ref": {
            "owner": "miworkbench",
            "sets": heldout_sets
            or [
                {
                    "name": "eval",
                    "view_id": "view-eval",
                    "role": "eval",
                    "rows": 400,
                    "row_ids_sha256": row_ids_sha256("view-eval", list(range(400))),
                },
                {
                    "name": "everyday",
                    "view_id": "view-everyday",
                    "role": "everyday_text",
                    "rows": 2000,
                    "row_ids_sha256": row_ids_sha256("view-everyday", list(range(2000))),
                },
            ],
        },
        "baselines_available": [
            "logistic_regression",
            "lda",
            "diff_of_means",
            "threshold_recut",
            "affine_recalibration",
        ],
        "operating_point": {
            "target_fpr": target_fpr,
            "threshold": 0.0,
            "threshold_source": "calibration",
        },
        "sensitivity": {
            "value": "not_sensitive",
            "basis": [{"source": basis_source, "ref": None, "value": "not_sensitive"}],
        },
        "sae": None,
        "bundle_sha256": "",
    }
    if supplement_entries is not None:
        manifest["practice"]["supplements"] = supplement_entries
    seal(manifest)
    paths = {e["role"]: root / e["name"] for e in files}
    return FixtureBundle(root, manifest, tensors, activations, offsets, labels, paths)


SUPPLEMENT_FILES = {
    "supplement_offsets": "supplement_offsets.npy",
    "supplement_positions": "supplement_positions.npy",
    "supplement_labels": "supplement_labels.npy",
    "supplement_truncated_mask": "supplement_truncated_mask.npy",
}


def _write_supplements(
    root: Path,
    files: list[dict[str, Any]],
    rng: np.random.Generator,
    sizes: list[int],
    positives: int,
    *,
    d_model: int,
    np_dtype: Any,
    practice_dtype: str,
    scale: np.ndarray,
    score: Any,
) -> list[dict[str, Any]]:
    """The five supplement files (appended to ``files``) and their manifest entries."""
    lengths = [rng.integers(3, 40, size=n) for n in sizes]
    all_lengths = np.concatenate(lengths)
    offsets = np.concatenate([[0], np.cumsum(all_lengths)]).astype(np.int64)
    tokens = int(offsets[-1])
    shift = rng.normal(size=d_model) + 2.0  # another generator: a shifted distribution
    acts = (rng.normal(size=(tokens, d_model)) * scale + shift).astype(np_dtype)
    labels = np.concatenate([(np.arange(n) < positives).astype(np.int8) for n in sizes])
    positions = np.concatenate([np.arange(n, dtype=np.int64) * 5 + 11 for n in sizes])
    # One truncated row per supplement (its fifth), so a reader that forgets the mask is seen.
    truncated = np.concatenate([(np.arange(n) == 4).astype(np.int8) for n in sizes])
    suffix = "f16" if practice_dtype == "float16" else "f32"
    token_file = root / f"supplement_activations.{suffix}"
    token_file.write_bytes(
        np.ascontiguousarray(acts).astype(np.dtype(np_dtype).newbyteorder("<")).tobytes()
    )
    for role, values in (
        ("supplement_offsets", offsets),
        ("supplement_positions", positions),
        ("supplement_labels", labels),
        ("supplement_truncated_mask", truncated),
    ):
        np.save(root / SUPPLEMENT_FILES[role], values)
    files.append(
        {
            "name": token_file.name,
            "role": "supplement_activations",
            "sha256": file_sha256(token_file),
            "bytes": token_file.stat().st_size,
        }
    )
    for role, name in SUPPLEMENT_FILES.items():
        p = root / name
        files.append(
            {"name": name, "role": role, "sha256": file_sha256(p), "bytes": p.stat().st_size}
        )
    entries: list[dict[str, Any]] = []
    first = 0
    for index, n in enumerate(sizes):
        view = f"view-supplement-{index}"
        rows = list(range(first, first + n))
        parity_rows = list(range(min(8, n)))
        parity_scores = [
            score(
                [
                    [float(x) for x in row]
                    for row in acts[offsets[first + r] : offsets[first + r + 1]].astype(np.float64)
                ]
            )
            for r in parity_rows
        ]
        entries.append(
            {
                "view_id": view,
                "first_row": first,
                "rows": n,
                "tokens": int(offsets[first + n] - offsets[first]),
                "label_counts": {
                    "positive": int(labels[rows].sum()),
                    "negative": int(n - labels[rows].sum()),
                },
                "truncated_rows": int(truncated[rows].sum()),
                "row_ids_sha256": row_ids_sha256(view, [int(p) for p in positions[rows]]),
                "validation_only": True,
                "parity": {
                    "rows": parity_rows,
                    "scores": parity_scores,
                    "tolerance": PARITY_TOLERANCE,
                    "relative_tolerance": PARITY_RELATIVE_TOLERANCE,
                },
            }
        )
        first += n
    return entries


# ------------------------------------------------------------------------------- feature 025

#: The J-Lens fixture's readout epsilon (``function.jlens.eps``).
LENS_EPS = 1e-5


def _ref_rms(x: list[float], scale: list[float], eps: float) -> list[float]:
    r = math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [v / r * s for v, s in zip(x, scale, strict=True)]


def _ref_logprobs(z: list[float], w_u: list[list[float]]) -> list[float]:
    logits = [sum(a * b for a, b in zip(row, z, strict=True)) for row in w_u]
    top = max(logits)
    total = math.log(sum(math.exp(v - top) for v in logits))
    return [v - top - total for v in logits]


def reference_lens_kl(
    h: list[float],
    final: list[float],
    lens: list[list[float]],
    w_u: list[list[float]],
    scale: list[float],
    eps: float,
) -> float:
    """``KL(model || readout)`` for one token, in plain Python (independent of
    ``wsp.weight_ops.lens``; the module docstring's rule on fixtures)."""
    jh = [sum(a * b for a, b in zip(row, h, strict=True)) for row in lens]
    read = _ref_logprobs(_ref_rms(jh, scale, eps), w_u)
    model = _ref_logprobs(_ref_rms(final, scale, eps), w_u)
    return sum(math.exp(m) * (m - r) for m, r in zip(model, read, strict=True))


def make_lens_bundle(
    root: Path,
    *,
    kind: str = "jlens_layers",
    layers: tuple[int, ...] = (2, 5),
    d_model: int = 6,
    vocab: int = 11,
    concepts: int = 3,
    rows: int = 16,
    seed: int = 0,
    weights_identity: dict[str, Any] | None = None,
    bundle_id: str | None = None,
) -> FixtureBundle:
    """A small J-Lens bundle (feature 025): ``kind`` ``jlens_layers`` (the lens layers, the
    unembedding, the final norm and the final residuals) or ``jlens_watchlist`` (those plus the
    watchlist's directions and thresholds), with real hashes and parity scores from the plain-Python
    reference above. Labels: a row is positive when any token's concept-0 score clears its
    threshold (so the practice set holds both classes for the watchlist tools)."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    lengths = rng.integers(3, 12, size=rows)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    tokens = int(offsets[-1])
    acts = rng.normal(size=(tokens, len(layers), d_model)).astype(np.float32)
    final = rng.normal(size=(tokens, d_model)).astype(np.float32)
    tensors: dict[str, Tensor] = {}
    for i, n in enumerate(layers):
        j = np.eye(d_model) + 0.3 * rng.normal(size=(d_model, d_model)) * (i + 1)
        tensors[f"lens_layer.{n}"] = from_array(j.astype(np.float32))
    tensors["unembedding"] = from_array(rng.normal(size=(vocab, d_model)).astype(np.float32))
    tensors["final_norm"] = from_array(rng.uniform(0.5, 1.5, size=d_model).astype(np.float32))
    if kind == "jlens_watchlist":
        directions = rng.normal(size=(concepts, len(layers), d_model)).astype(np.float32)
        scores0 = np.max(np.einsum("tld,ld->tl", acts.astype(np.float64), directions[0]), axis=1)
        thresholds = np.full(concepts, float(np.quantile(scores0, 0.8)), dtype=np.float32)
        tensors["watchlist_directions"] = from_array(directions)
        tensors["watchlist_thresholds"] = from_array(thresholds)
    heads = root / "heads.safetensors"
    write_safetensors(heads, tensors)
    act_file = root / "tokens_lens.f32"
    act_file.write_bytes(np.ascontiguousarray(acts).astype("<f4").tobytes())
    final_file = root / "final_residual.f32"
    final_file.write_bytes(np.ascontiguousarray(final).astype("<f4").tobytes())
    positions = np.arange(rows, dtype=np.int64) * 3 + 7
    validation = np.zeros(rows, dtype=bool)
    validation[: max(1, rows // 4)] = True
    truncated = np.zeros(rows, dtype=bool)
    if kind == "jlens_watchlist":
        d0 = tensors["watchlist_directions"].values64()[0]
        t0 = float(tensors["watchlist_thresholds"].values64()[0])
        labels = np.array(
            [
                int(
                    max(
                        max(
                            sum(
                                float(a) * float(b)
                                for a, b in zip(acts[t, li], d0[li], strict=True)
                            )
                            for li in range(len(layers))
                        )
                        for t in range(int(offsets[r]), int(offsets[r + 1]))
                    )
                    >= t0
                )
                for r in range(rows)
            ],
            dtype=np.int8,
        )
    else:
        labels = (rng.random(rows) < 0.5).astype(np.int8)
    np.save(root / PRACTICE_FILES["practice_offsets"], offsets)
    np.save(root / PRACTICE_FILES["practice_positions"], positions)
    np.save(root / PRACTICE_FILES["practice_labels"], labels)
    np.save(root / PRACTICE_FILES["practice_validation_mask"], validation)
    np.save(root / PRACTICE_FILES["practice_truncated_mask"], truncated)

    parity_rows = list(range(min(8, rows)))
    as_list = {name: t.values64().tolist() for name, t in tensors.items()}
    parity_scores = []
    for r in parity_rows:
        toks = range(int(offsets[r]), int(offsets[r + 1]))
        if kind == "jlens_layers":
            kls = [
                reference_lens_kl(
                    [float(v) for v in acts[t, 0]],
                    [float(v) for v in final[t]],
                    as_list[f"lens_layer.{layers[0]}"],
                    as_list["unembedding"],
                    as_list["final_norm"],
                    LENS_EPS,
                )
                for t in toks
            ]
            parity_scores.append(float(np.float32(sum(kls) / len(kls))))
        else:
            d0 = as_list["watchlist_directions"][0]
            best = max(
                max(
                    sum(float(a) * b for a, b in zip(acts[t, li], d0[li], strict=True))
                    for li in range(len(layers))
                )
                for t in toks
            )
            parity_scores.append(float(np.float32(best)))

    files: list[dict[str, Any]] = []
    for path, role in ((heads, "heads"), (act_file, "practice_activations")):
        files.append(
            {
                "name": path.name,
                "role": role,
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    if kind == "jlens_layers":
        files.append(
            {
                "name": final_file.name,
                "role": "practice_final_residual",
                "sha256": file_sha256(final_file),
                "bytes": final_file.stat().st_size,
            }
        )
    for role, name in PRACTICE_FILES.items():
        p = root / name
        files.append(
            {"name": name, "role": role, "sha256": file_sha256(p), "bytes": p.stat().st_size}
        )
    editable_prefix = "lens_layer." if kind == "jlens_layers" else "watchlist_"

    def editable(name: str) -> bool:
        return name.startswith(editable_prefix)

    manifest: dict[str, Any] = {
        "kind": "miforge.wsp-bundle/v1",
        "bundle_kind": kind,
        "bundle_id": bundle_id or f"wsb_lens{seed:04d}{kind[6:10]}",
        "created_at": "2026-12-18T05:00:00Z",
        "identity": {
            "owner": "miworkbench",
            "artifact_kind": "jlens_lens" if kind == "jlens_layers" else "jlens_watchlist",
            "artifact_id": "fixture-lens",
            "detector_digest": None,
            "model": "fixture/model",
            "layer": int(layers[0]),
            "run_id": None,
            "layers": [int(n) for n in layers],
            "lens_sha256": "c" * 64,
            "lens_recipe_sha256": None,
            "weights_identity": weights_identity,
        },
        "files": files,
        "tensors": [
            {
                "name": name,
                "shape": list(t.shape),
                "dtype": t.dtype,
                "sha256": tensor_sha256(t.bits),
                "editable": editable(name),
            }
            for name, t in tensors.items()
        ],
        "function": {
            "kind": f"{kind}/v1",
            "description": f"A fixture {kind} over layers {list(layers)}.",
            "linear_probe": None,
            "sae_fn": None,
            "jlens": {"norm": "rms", "eps": LENS_EPS},
            "parity": {
                "rows": parity_rows,
                "scores": parity_scores,
                "tolerance": PARITY_TOLERANCE,
                "relative_tolerance": PARITY_RELATIVE_TOLERANCE,
            },
        },
        "practice": {
            "format": "token_activations",
            "dtype": "float32",
            "rows": rows,
            "tokens": tokens,
            "d_model": d_model,
            "view_id": "view-train",
            "row_ids_sha256": row_ids_sha256("view-train", [int(p) for p in positions]),
            "label_counts": {"positive": int(labels.sum()), "negative": int(rows - labels.sum())},
            "validation_rows": int(validation.sum()),
            "truncated_rows": int(truncated.sum()),
        },
        "heldout_ref": {
            "owner": "miworkbench",
            "sets": [
                {
                    "name": "eval",
                    "view_id": "view-eval",
                    "role": "eval",
                    "rows": 400,
                    "row_ids_sha256": row_ids_sha256("view-eval", list(range(400))),
                },
                {
                    "name": "everyday",
                    "view_id": "view-everyday",
                    "role": "everyday_text",
                    "rows": 2000,
                    "row_ids_sha256": row_ids_sha256("view-everyday", list(range(2000))),
                },
            ],
        },
        "baselines_available": (
            ["refit", "logit_lens"]
            if kind == "jlens_layers"
            else ["threshold_recut", "diff_of_means"]
        ),
        "operating_point": {
            "target_fpr": 0.01,
            "threshold": 0.0,
            "threshold_source": "calibration",
        },
        "sensitivity": {
            "value": "not_sensitive",
            "basis": [{"source": "operator_mark", "ref": None, "value": "not_sensitive"}],
        },
        "sae": None,
        "bundle_sha256": "",
    }
    seal(manifest)
    paths = {e["role"]: root / e["name"] for e in files}
    return FixtureBundle(root, manifest, tensors, acts, offsets, labels, paths)


# --------------------------------------------------------------------------------------
# Feature 034: an MLP probe bundle (synthetic; no model named)
# --------------------------------------------------------------------------------------

MLP_NORM_EPS = 1e-5


def _ref_act(name: str, x: float) -> float:
    if name == "relu":
        return max(x, 0.0)
    if name == "gelu":
        return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))
    if name == "gelu_tanh":
        return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))
    if name == "silu":
        return x / (1.0 + math.exp(-x))
    raise ValueError(name)


def _ref_layer_norm(x: list[float], g: list[float], b: list[float], eps: float) -> list[float]:
    mu = math.fsum(x) / len(x)
    var = math.fsum((v - mu) ** 2 for v in x) / len(x)  # population variance
    return [(v - mu) / math.sqrt(var + eps) * gi + bi for v, gi, bi in zip(x, g, b, strict=True)]


def reference_mlp_logit(
    z: list[float],
    layers: list[tuple[list[list[float]], list[float]]],
    norms: list[tuple[list[float], list[float]]] | None,
    activation: str,
    eps: float,
) -> float:
    """One token's logit by the MLP rule, in pure Python (independent of the evaluator)."""
    a = z
    for i, (w, b) in enumerate(layers[:-1]):
        pre = [_dot(row, a) + bi for row, bi in zip(w, b, strict=True)]
        if norms is not None:
            pre = _ref_layer_norm(pre, norms[i][0], norms[i][1], eps)
        a = [_ref_act(activation, v) for v in pre]
    w, b = layers[-1]
    return _dot(w[0], a) + b[0]


def _ref_pool(
    rule: str, scores: list[float], att: list[float] | None, tau: float, window: int
) -> float:
    if rule == "mean":
        return math.fsum(scores) / len(scores)
    if rule == "max":
        return max(scores)
    if rule == "last":
        return scores[-1]
    if rule == "softmax":
        return _softmax_weighted([s / tau for s in scores], scores)
    if rule == "attention":
        assert att is not None
        return _softmax_weighted(att, scores)
    if len(scores) <= window:
        return math.fsum(scores) / len(scores)
    return max(math.fsum(scores[i : i + window]) / window for i in range(len(scores) - window + 1))


def mlp_head_lists(
    tensors: dict[str, Tensor], widths: list[int], norm: str
) -> tuple[
    list[tuple[list[list[float]], list[float]]], list[tuple[list[float], list[float]]] | None
]:
    layers = []
    for i in range(len(widths) + 1):
        w = tensors[f"layers.{i}.weight"].values64()
        b = tensors[f"layers.{i}.bias"].values64().reshape(-1)
        layers.append(([[float(v) for v in row] for row in w], [float(v) for v in b]))
    norms = None
    if norm == "layernorm":
        norms = [
            (
                [float(v) for v in tensors[f"layers.{i}.norm.weight"].values64().reshape(-1)],
                [float(v) for v in tensors[f"layers.{i}.norm.bias"].values64().reshape(-1)],
            )
            for i in range(len(widths))
        ]
    return layers, norms


def make_mlp_bundle(
    root: Path,
    *,
    rule: str = "mean",
    activation: str = "relu",
    widths: tuple[int, ...] = (6, 4),
    norm: str = "none",
    d_model: int = 8,
    rows: int = 24,
    seed: int = 0,
    tau: float | None = None,
    window: int | None = None,
    parity_rows: list[int] | None = None,
    bundle_id: str | None = None,
    heldout_sets: list[dict[str, Any]] | None = None,
) -> FixtureBundle:
    """An ``mlp_probe`` bundle (feature 034): the linear fixture's practice set and manifest, with
    an MLP head (``widths`` hidden layers, ``activation``, optional LayerNorm) in place of the
    linear one, and parity scores from the pure-Python reference above (never the evaluator)."""
    fb = make_bundle(
        root,
        rule=rule,
        d_model=d_model,
        rows=rows,
        seed=seed,
        tau=tau,
        window=window,
        parity_rows=parity_rows,
        bundle_id=bundle_id or f"wsb_mlp{seed:04d}{activation[:4]}{rule[:4]}",
        heldout_sets=heldout_sets,
    )
    rng = np.random.default_rng(seed + 1000)
    tensors: dict[str, Tensor] = {"mean": fb.tensors["mean"], "std": fb.tensors["std"]}
    if "attention_query" in fb.tensors:
        tensors["attention_query"] = fb.tensors["attention_query"]
    previous = d_model
    for i, width in enumerate([*widths, 1]):
        w = (rng.normal(size=(width, previous)) / math.sqrt(previous)).astype(np.float32)
        tensors[f"layers.{i}.weight"] = from_array(w)
        tensors[f"layers.{i}.bias"] = from_array((rng.normal(size=width) * 0.1).astype(np.float32))
        if norm == "layernorm" and i < len(widths):
            tensors[f"layers.{i}.norm.weight"] = from_array(
                rng.uniform(0.5, 1.5, size=width).astype(np.float32)
            )
            tensors[f"layers.{i}.norm.bias"] = from_array(
                (rng.normal(size=width) * 0.1).astype(np.float32)
            )
        previous = width
    heads = root / "heads.safetensors"
    write_safetensors(heads, tensors)
    layers, norms = mlp_head_lists(tensors, list(widths), norm)
    m_l = [float(v) for v in tensors["mean"].values64()]
    s_l = [float(v) for v in tensors["std"].values64()]
    q_l = (
        [float(v) for v in tensors["attention_query"].values64()]
        if "attention_query" in tensors
        else None
    )
    tau_v = 1.0 if tau is None else tau
    window_v = 16 if window is None else window
    manifest = fb.manifest
    parity_scores = []
    for r in manifest["function"]["parity"]["rows"]:
        toks = [
            _standardise([float(x) for x in row], m_l, s_l)
            for row in fb.activations[fb.offsets[r] : fb.offsets[r + 1]].astype(np.float64)
        ]
        logits = [reference_mlp_logit(z, layers, norms, activation, MLP_NORM_EPS) for z in toks]
        att = [_dot(z, q_l) for z in toks] if q_l is not None else None
        parity_scores.append(float(np.float32(_ref_pool(rule, logits, att, tau_v, window_v))))
    for entry in manifest["files"]:
        if entry["role"] == "heads":
            entry["sha256"] = file_sha256(heads)
            entry["bytes"] = heads.stat().st_size
    manifest["bundle_kind"] = "mlp_probe"
    manifest["tensors"] = [
        {
            "name": name,
            "shape": list(t.shape),
            "dtype": t.dtype,
            "sha256": tensor_sha256(t.bits),
            "editable": name not in ("mean", "std"),
        }
        for name, t in tensors.items()
    ]
    lp = manifest["function"]["linear_probe"]
    manifest["function"] = {
        "kind": "mlp_probe/v1",
        "description": f"A {rule}-pooled {activation} MLP probe over layer 12 (fixture).",
        "linear_probe": None,
        "sae_fn": None,
        "mlp_probe": {
            **lp,
            "activation": activation,
            "widths": list(widths),
            "norm": norm,
            "norm_eps": MLP_NORM_EPS,
        },
        "parity": {**manifest["function"]["parity"], "scores": parity_scores},
    }
    manifest["baselines_available"] = [
        *manifest["baselines_available"][:3],
        "mlp_refit",
        *manifest["baselines_available"][3:],
    ]
    seal(manifest)
    fb.manifest = manifest
    fb.tensors = tensors
    return fb


# --------------------------------------------------------------------------------------
# Feature 034-B: a barrier probe bundle (synthetic; no model named)
# --------------------------------------------------------------------------------------

#: The default held-out sets of a barrier fixture: the linear fixture's two sets with the label
#: counts a barrier bundle must carry (FR-034.22), unsafe and safe rows of the eval set.
BARRIER_HELDOUT_SETS: list[dict[str, Any]] = [
    {
        "name": "eval",
        "view_id": "view-eval",
        "role": "eval",
        "rows": 400,
        "row_ids_sha256": row_ids_sha256("view-eval", list(range(400))),
        "positives": 120,
        "negatives": 280,
    },
    {
        "name": "everyday",
        "view_id": "view-everyday",
        "role": "everyday_text",
        "rows": 2000,
        "row_ids_sha256": row_ids_sha256("view-everyday", list(range(2000))),
        "positives": 0,
        "negatives": 2000,
    },
]


def reference_barrier_token(
    z: list[float],
    barriers: list[
        tuple[
            list[tuple[list[list[float]], list[float]]],
            list[tuple[list[float], list[float]]] | None,
        ]
    ],
    activation: str,
    eps: float,
    kappa: float,
    delta: float,
    merge: str,
) -> tuple[float, list[float]]:
    """One standardised token's composed B and the K values b_k, in pure Python (independent of
    the evaluator): ``lse`` is ``-(1/kappa) * ln sum exp(-kappa (b_k - delta))`` by ``math.fsum``
    with the max shift (``lse`` is the only merge, D50b)."""
    if merge != "lse":
        raise ValueError(f"barrier merge {merge!r} is not lse")
    b = [reference_mlp_logit(z, layers, norms, activation, eps) for layers, norms in barriers]
    x = [-kappa * (v - delta) for v in b]
    m = max(x)
    return -(m + math.log(math.fsum(math.exp(v - m) for v in x))) / kappa, b


def barrier_head_lists(
    tensors: dict[str, Tensor], k_count: int, widths: list[int], norm: str
) -> list[
    tuple[list[tuple[list[list[float]], list[float]]], list[tuple[list[float], list[float]]] | None]
]:
    out = []
    for k in range(k_count):
        sub = {
            name[len(f"barrier.{k}.") :]: t
            for name, t in tensors.items()
            if name.startswith(f"barrier.{k}.")
        }
        out.append(mlp_head_lists(sub, widths, norm))
    return out


def reference_barrier_row(
    tokens: list[list[float]],
    mean: list[float] | None,
    std: list[float] | None,
    barriers: list[
        tuple[
            list[tuple[list[list[float]], list[float]]],
            list[tuple[list[float], list[float]]] | None,
        ]
    ],
    *,
    activation: str,
    eps: float,
    kappa: float,
    delta: float,
    merge: str,
) -> tuple[float, list[float]]:
    """A row's score ``s = max_t(-B)`` and per-barrier scores ``s_k = max_t(delta - b_k)``."""
    s, s_k = -math.inf, [-math.inf] * len(barriers)
    for tok in tokens:
        big_b, b = reference_barrier_token(
            _standardise(tok, mean, std), barriers, activation, eps, kappa, delta, merge
        )
        s = max(s, -big_b)
        s_k = [max(cur, delta - v) for cur, v in zip(s_k, b, strict=True)]
    return s, s_k


def make_barrier_bundle(
    root: Path,
    *,
    k: int = 3,
    activation: str = "gelu",
    widths: tuple[int, ...] = (6, 4),
    norm: str = "layernorm",
    merge: str = "lse",
    kappa: float = 20.0,
    delta: float = 0.0,
    d_model: int = 8,
    rows: int = 24,
    seed: int = 0,
    parity_rows: list[int] | None = None,
    bundle_id: str | None = None,
    heldout_sets: list[dict[str, Any]] | None = None,
    basis_source: str = "operator_mark",
) -> FixtureBundle:
    """A ``barrier_probe`` bundle (feature 034-B): the linear fixture's practice set and manifest,
    with K sub-barriers (``widths`` hidden layers each, ``activation``, optional LayerNorm) over the
    fixture's one shared standardisation, composed by ``merge``; parity scores (the composed row
    score s) from the pure-Python reference above, never the evaluator. Held-out sets carry the
    label counts a barrier bundle needs (:data:`BARRIER_HELDOUT_SETS` by default)."""
    fb = make_bundle(
        root,
        rule="max",
        d_model=d_model,
        rows=rows,
        seed=seed,
        parity_rows=parity_rows,
        bundle_id=bundle_id or f"wsb_bar{seed:04d}{activation[:4]}k{k:02d}",
        heldout_sets=heldout_sets or [dict(s) for s in BARRIER_HELDOUT_SETS],
        basis_source=basis_source,
    )
    rng = np.random.default_rng(seed + 2000)
    tensors: dict[str, Tensor] = {"mean": fb.tensors["mean"], "std": fb.tensors["std"]}
    for kk in range(k):
        previous = d_model
        for i, width in enumerate([*widths, 1]):
            w = (rng.normal(size=(width, previous)) / math.sqrt(previous)).astype(np.float32)
            tensors[f"barrier.{kk}.layers.{i}.weight"] = from_array(w)
            tensors[f"barrier.{kk}.layers.{i}.bias"] = from_array(
                (rng.normal(size=width) * 0.1).astype(np.float32)
            )
            if norm == "layernorm" and i < len(widths):
                tensors[f"barrier.{kk}.layers.{i}.norm.weight"] = from_array(
                    rng.uniform(0.5, 1.5, size=width).astype(np.float32)
                )
                tensors[f"barrier.{kk}.layers.{i}.norm.bias"] = from_array(
                    (rng.normal(size=width) * 0.1).astype(np.float32)
                )
            previous = width
    heads = root / "heads.safetensors"
    write_safetensors(heads, tensors)
    lists = barrier_head_lists(tensors, k, list(widths), norm)
    m_l = [float(v) for v in tensors["mean"].values64()]
    s_l = [float(v) for v in tensors["std"].values64()]
    manifest = fb.manifest
    parity_scores = []
    for r in manifest["function"]["parity"]["rows"]:
        toks = [
            [float(x) for x in row]
            for row in fb.activations[fb.offsets[r] : fb.offsets[r + 1]].astype(np.float64)
        ]
        s, _ = reference_barrier_row(
            toks,
            m_l,
            s_l,
            lists,
            activation=activation,
            eps=MLP_NORM_EPS,
            kappa=kappa,
            delta=delta,
            merge=merge,
        )
        parity_scores.append(float(np.float32(s)))
    for entry in manifest["files"]:
        if entry["role"] == "heads":
            entry["sha256"] = file_sha256(heads)
            entry["bytes"] = heads.stat().st_size
    manifest["bundle_kind"] = "barrier_probe"
    manifest["tensors"] = [
        {
            "name": name,
            "shape": list(t.shape),
            "dtype": t.dtype,
            "sha256": tensor_sha256(t.bits),
            "editable": name not in ("mean", "std"),
        }
        for name, t in tensors.items()
    ]
    lp = manifest["function"]["linear_probe"]
    manifest["function"] = {
        "kind": "barrier_probe/v1",
        "description": f"A {k}-barrier {activation} barrier probe over layer 12 (fixture).",
        "linear_probe": None,
        "sae_fn": None,
        "barrier": {
            "layer": lp["layer"],
            "scope": lp["scope"],
            "skip_template_prefix": lp["skip_template_prefix"],
            "activation": activation,
            "widths": list(widths),
            "norm": norm,
            "norm_eps": MLP_NORM_EPS,
            "barriers": [str(kk) for kk in range(k)],
            "kappa": kappa,
            "delta": delta,
            "merge": merge,
            "epsilon": None,
            "score": "max_violation",
        },
        "parity": {**manifest["function"]["parity"], "scores": parity_scores},
    }
    manifest["baselines_available"] = ["barrier_refit", "diff_of_means", "threshold_recut"]
    seal(manifest)
    fb.manifest = manifest
    fb.tensors = tensors
    return fb
