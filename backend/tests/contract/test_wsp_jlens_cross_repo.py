"""Feature 025 (FR-025.15; FTASKS 7.2): a miForge-built J-Lens patch imported by miWorkbench's
REAL import leaves the parent ``.pt`` unchanged and records ``derived_from`` equal to the
candidate's.

The miWorkbench half runs in a child process from the sibling checkout
(``tests/support/wsp_children/miworkbench_jlens_import.py``): its 056 lens fixture, its bundle
export and ``services.jlens_wsp_import.import_lens_candidate``, untouched. The patch is built
here by miForge's own ``build_patch`` over the bundle's tensors (rebuilt from their bits and
checked against miWorkbench's hashes) and the re-gate block by ``lineage.regate``; the run
document it travels in is validated against miForge's own run schema.

Skips loudly without the sibling; fails under ``MIFORGE_REQUIRE_CROSS_REPO_CHECKS=1``.
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from tests.support import siblings
from wsp import lineage
from wsp.schemas import validate_run
from wsp.weight_ops.patch import build_patch, validate_patch
from wsp.weight_ops.tensor import BITS, Tensor, from_values

CHILD = (
    Path(__file__).resolve().parents[1] / "support" / "wsp_children" / "miworkbench_jlens_import.py"
)
EDITED = "lens_layer.1"
PROVIDER = {"provider": "miwsp_engine", "provider_version": "0.1.0", "run_id": "wsp_0000000a0025"}


def _backend() -> Path:
    located = siblings.locate(siblings.MIWORKBENCH)
    backend = located.path / "backend"
    if not (backend / "src" / "services" / "jlens_wsp_import.py").is_file():
        siblings.absent(
            f"miWorkbench (with 056's J-Lens import) is not checked out at {located.path} "
            f"(tried {', '.join(located.tried)}); cannot run its real import (FR-025.15)"
        )
    return backend


def _child(case: str, payload: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    data = tmp_path / "miworkbench-data"
    env = {
        "PATH": "/usr/bin:/bin",
        "DATABASE_URL": "postgresql://unused:unused@127.0.0.1:9/unused",
        "REDIS_URL": "redis://127.0.0.1:9/0",
        "CELERY_BROKER_URL": "redis://127.0.0.1:9/0",
        "CELERY_RESULT_BACKEND": "redis://127.0.0.1:9/0",
        "SECRET_KEY": "cross-repo-test-only-not-a-secret-0000",
        "DATA_DIR": str(data),
        "HF_CACHE_DIR": str(data / "hf"),
        "HF_HOME": str(data / "hf"),
    }
    done = subprocess.run(
        [sys.executable, "-I", str(CHILD), str(_backend()), case],
        input=json.dumps(payload),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    loaded: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    return loaded


def _tensor(entry: dict[str, Any]) -> Tensor:
    raw = np.frombuffer(base64.b64decode(entry["bits_b64"]), dtype=BITS[entry["dtype"]])
    return Tensor(entry["dtype"], raw.reshape(entry["shape"]).copy())


def test_import_leaves_parent_unchanged_and_records_derived_from(tmp_path: Path) -> None:
    root = str(tmp_path / "lenses")
    world = _child("base", {"root": root}, tmp_path)
    bundle = world["bundle"]
    base = {name: _tensor(e) for name, e in world["tensors"].items()}
    # One hash definition across the seam: miForge's hash of miWorkbench's bits is its own.
    assert {n: t.sha256 for n, t in base.items()} == {
        n: e["sha256"] for n, e in world["tensors"].items()
    }
    values = base[EDITED].values64().reshape(-1).copy()
    values[[0, 5]] += 0.25
    edited = from_values(base[EDITED].dtype, values.reshape(base[EDITED].shape))
    built = build_patch(
        base,
        {EDITED: edited},
        bundle_base_sha256=bundle["bundle_sha256"],
        parent={"kind": "bundle", "ref": bundle["bundle_sha256"], "patch_sha256": None},
        parent_patch_sha256=None,
        created_by=PROVIDER,
        created_at="2026-12-23T12:00:00Z",
    )
    assert built is not None
    manifest = built.manifest
    validate_patch(manifest)
    regate = lineage.regate(bundle["manifest"], manifest, {})

    out = _child(
        "import",
        {
            "root": root,
            "bundle": bundle,
            "patch_manifest": manifest,
            "edit_npz_b64": base64.b64encode(built.arrays).decode(),
            "regate": regate,
        },
        tmp_path,
    )
    validate_run(out["run_document"])  # the document miWorkbench imported reads under OUR schema

    # FR-025.15 AC, first half: the parent .pt is byte-for-byte what it was.
    assert out["parent_after"] == out["parent_before"]
    assert out["answer"]["parent_lens_sha256"] == out["parent_before"]
    assert out["parent_still_live"] is True
    assert out["answer"]["lens_sha256"] != out["parent_before"]

    # Second half: derived_from equals the candidate's.
    run = out["run_document"]
    derived = out["derived_from_file"]
    assert out["answer"]["derived_from"] == derived
    assert derived["parent_lens_sha256"] == out["parent_before"]
    assert derived["patch_sha256"] == manifest["patch_sha256"]
    assert derived["provider"] == PROVIDER["provider"]
    assert derived["provider_version"] == PROVIDER["provider_version"]
    assert derived["verdict"] == {
        "value": run["verdict"]["value"],
        "run_sha256": run["run_sha256"],
    }
    assert derived["edited_layers"] == regate["edited_layers"] == [1]
