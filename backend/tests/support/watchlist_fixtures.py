"""Feature 027's fixtures: a tiny real model, a lens, a handoff that meets the vendored contract,
and a scripted activation source serving them.

The handoff is the vendored cases file's ``valid_go`` document with its watchlist pointed at the
tiny model (layers, token ids, lens digests), so it is validated by the real contract rather than
by a shape built here to agree with the reader.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import httpx

REPO = Path(__file__).resolve().parents[3]
CASES = REPO / "docs" / "schemas" / "jlens-handoff-cases.json"
HANDOFF_ROUTE = "/api/v1/jlens/handoffs/ho_0123456789abcdef/document"
LENS_ROUTE = "/api/v1/jlens/handoffs/ho_0123456789abcdef/lens"
D_MODEL = 64
LAYERS = (0,)
CONCEPT_IDS = ((7,), (9,))
CONTROL_IDS = ((14,), (21,))


def tiny_model(seed: int = 0) -> Any:
    """A float32 tiny Llama (2 blocks, d_model 64, vocab 512), deterministic per seed."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    from tests.support.tiny_hf_model import LLAMA_TINY

    torch.manual_seed(seed)
    config = AutoConfig.for_model(
        "llama", **{k: v for k, v in LLAMA_TINY.items() if k != "model_type"}
    )
    return AutoModelForCausalLM.from_config(config).float().eval()


class CharTokenizer:
    """Bytes as token ids, below the tiny vocabulary. Enough for a forward pass."""

    def __call__(self, text: str) -> dict[str, list[int]]:
        return {"input_ids": [b % 500 for b in text.encode("utf-8")] or [1]}


def lens_tensors(seed: int = 1) -> dict[int, Any]:
    import torch

    g = torch.Generator().manual_seed(seed)
    return {layer: torch.randn(D_MODEL, D_MODEL, generator=g) * 0.1 for layer in LAYERS}


def lens_bytes(matrices: dict[int, Any] | None = None) -> bytes:
    """A ``torch.save`` zip in the wrapped layout: ``{"J": {layer: T}, "d_model": ...}``."""
    import torch

    buf = io.BytesIO()
    torch.save({"J": matrices or lens_tensors(), "d_model": D_MODEL}, buf)
    return buf.getvalue()


def handoff(
    lens_sha256: str, *, name: str = "watch", definition_id: str | None = None
) -> dict[str, Any]:
    """``valid_go`` from the vendored cases, pointed at the tiny model and ``lens_sha256``."""
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    doc = copy.deepcopy(
        next(c for c in cases["handoff_cases"] if c["name"] == "valid_go")["document"]
    )
    doc["lens"]["artifact"]["d_model"] = D_MODEL
    entry = doc["watchlists"][0]
    entry["document"]["name"] = name
    scoring = entry["scoring"]
    if definition_id is not None:
        scoring["definition_id"] = definition_id
    scoring["layers"] = list(LAYERS)
    scoring["lens"]["lens_sha256"] = lens_sha256
    scoring["control_set"]["token_ids"] = [list(t) for t in CONTROL_IDS]
    for concept, ids in zip(scoring["concepts"], CONCEPT_IDS, strict=True):
        concept["token_ids"] = list(ids)
    return doc


class Source:
    """A scripted activation source: serves the handoff and the lens, and counts every request."""

    def __init__(self, document: dict[str, Any], lens: bytes) -> None:
        self.document = document
        self.lens = lens
        self.requests: list[str] = []

    def transport(self) -> httpx.MockTransport:
        def handle(request: httpx.Request) -> httpx.Response:
            self.requests.append(f"{request.method} {request.url.path}")
            if request.url.path == HANDOFF_ROUTE:
                return httpx.Response(200, json=self.document)
            if request.url.path == LENS_ROUTE:
                return httpx.Response(200, content=self.lens)
            return httpx.Response(404, json={"detail": "no such export"})

        return httpx.MockTransport(handle)


def served(**overrides: Any) -> Source:
    """A source whose handoff names the lens it serves."""
    raw = lens_bytes()
    return Source(handoff(hashlib.sha256(raw).hexdigest(), **overrides), raw)


def block(**overrides: Any) -> Any:
    from schemas.run_definition import WatchlistBlock

    data: dict[str, Any] = {
        "handoff_route": HANDOFF_ROUTE,
        "lens_route": LENS_ROUTE,
        "watchlist": "watch",
        "sample": {"part_id": "part-1", "split": None, "size": 3, "seed": 11},
        "cadence": "test",
    }
    data.update(overrides)
    return WatchlistBlock(**data)


PROMPTS = [f"prompt number {i} about the weather" for i in range(8)]

__all__ = [
    "CONCEPT_IDS",
    "CONTROL_IDS",
    "HANDOFF_ROUTE",
    "LAYERS",
    "LENS_ROUTE",
    "PROMPTS",
    "CharTokenizer",
    "Source",
    "block",
    "handoff",
    "lens_bytes",
    "lens_tensors",
    "served",
    "tiny_model",
]
