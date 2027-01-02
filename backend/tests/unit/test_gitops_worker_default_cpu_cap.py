"""worker-default carries a CPU limit and matching thread caps.

A WSP re-score on this queue rebuilds heads with numpy and torch, which start one thread per
host core. Uncapped, it took 29 of the GPU node's 32 cores on 2026-12-26 and starved the
cluster datastore on the same node. The limit (a CFS quota) and the thread variables must
both be present and agree, or the libraries over-subscribe the quota.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

yaml = pytest.importorskip("yaml")

PILOT = Path(__file__).resolve().parents[3] / "gitops" / "pilot"
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def _container(name: str) -> dict[str, Any]:
    docs = [d for d in yaml.safe_load_all((PILOT / "backend.yaml").read_text("utf-8")) if d]
    deployment = next(d for d in docs if d.get("kind") == "Deployment")
    containers = deployment["spec"]["template"]["spec"]["containers"]
    return next(c for c in containers if c["name"] == name)


def test_worker_default_has_a_cpu_limit_below_the_node() -> None:
    limit = _container("worker-default")["resources"]["limits"]["cpu"]
    assert 1 <= int(limit) <= 16


def test_worker_default_thread_caps_equal_its_cpu_limit() -> None:
    c = _container("worker-default")
    env = {e["name"]: e.get("value") for e in c.get("env", [])}
    limit = c["resources"]["limits"]["cpu"]
    for var in THREAD_VARS:
        assert env.get(var) == str(limit), f"{var} must equal the CPU limit {limit}"
