"""miWorkbench's REAL J-Lens import, run for miForge's cross-repo test (feature 025, FR-025.15;
FTASKS 7.2). ``python -I miworkbench_jlens_import.py <miworkbench backend> <case>`` reads one JSON
object on stdin and prints one JSON object on its last line.

The lens world (a tiny three-layer lens with a bound gate, and the bundle its export cuts) is
miWorkbench's own 056 fixture (``tests/unit/test_jlens_wsp_import.py``: ``_lens``, ``_bundle``,
``Measurer``); the import is ``services.jlens_wsp_import.import_lens_candidate``, untouched. The
patch it imports is built by miForge (the parent test), not by miWorkbench's fixture. Cases:

- ``base``: write the lens under ``root``; answer the bundle row and each ``lens_layer.<n>`` as
  ``{dtype, shape, bits_b64, sha256}`` (miWorkbench's own tensor hash);
- ``import``: rebuild the bundle row from ``base``'s answer, wrap miForge's patch in a run
  document (miWorkbench's fixture shape, with miForge's provider and re-gate block, re-hashed),
  import it, and answer the run document, the import's answer, the parent ``.pt`` sha256 before
  and after, and the stored ``wsp_derived_from.json``.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def _load(backend: Path) -> None:
    # The sibling's own test helpers import ``src.*`` and ``tests.*`` from its backend root.
    # Packages are loaded WITHOUT their ``__init__`` files (which pull in the whole application:
    # async SQLAlchemy, Celery), as ``miworkbench_real.py`` does; the modules run are untouched.
    sys.path.insert(0, str(backend))
    os.chdir(backend)
    for dotted in (
        "src",
        "src.services",
        "src.core",
        "src.schemas",
        "src.ml",
        "src.models",
        "src.utils",
        "tests",
        "tests.unit",
        "tests.support",
    ):
        module = types.ModuleType(dotted)
        module.__path__ = [str(backend.joinpath(*dotted.split(".")))]
        sys.modules[dotted] = module


def _world(root: Path) -> Any:
    from src.services.jlens_artifact_service import JLensArtifactService
    from tests.unit import test_jlens_wsp_import as fx

    service = JLensArtifactService(root)
    return fx, service, service.find(fx.REPO)


def base(payload: dict[str, Any]) -> dict[str, Any]:
    from tests.unit import test_jlens_wsp_import as fx

    service, ref = fx._lens(Path(payload["root"]))
    bundle, tensors = fx._bundle(service, ref)
    return {
        "bundle": {
            "id": bundle.id,
            "bundle_sha256": bundle.bundle_sha256,
            "status": bundle.status,
            "manifest": bundle.manifest,
            "bundle_kind": bundle.bundle_kind,
            "lens_slug": bundle.lens_slug,
        },
        "tensors": {
            name: {
                "dtype": t.dtype,
                "shape": list(t.bits.shape),
                "bits_b64": base64.b64encode(t.bits.tobytes()).decode(),
                "sha256": t.sha256,
            }
            for name, t in tensors.items()
        },
    }


def import_(payload: dict[str, Any]) -> dict[str, Any]:
    from src.services import jlens_wsp_import as imp
    from src.services.wsp_import import run_sha256_of, validate_run_document
    from tests.support.wsp_candidate import run_document

    fx, service, ref = _world(Path(payload["root"]))
    bundle = SimpleNamespace(**payload["bundle"])
    imp.lens_bundle = lambda db, r: bundle if r["bundle_id"] == bundle.id else None
    manifest = payload["patch_manifest"]
    run = run_document(bundle, manifest, run_id=manifest["created_by"]["run_id"])
    provider = manifest["created_by"]
    run["request"]["provider"] = {
        "id": provider["provider"],
        "version": provider["provider_version"],
    }
    run["lineage"]["provider"] = provider["provider"]
    run["lineage"]["provider_version"] = provider["provider_version"]
    run["regate"] = payload["regate"]
    run["run_sha256"] = None
    run["run_sha256"] = run_sha256_of(run)
    run = validate_run_document(run)
    before = imp.file_sha256(ref.lens_path)
    answer = imp.import_lens_candidate(
        None,
        service,
        run_document=run,
        patch_manifest=manifest,
        edit_npz=base64.b64decode(payload["edit_npz_b64"]),
        measurer=fx.Measurer(),
    )
    derived = service.find(answer["slug"])
    stored = json.loads((Path(derived.directory) / imp.DERIVED_FROM_FILE).read_text())
    return {
        "run_document": run,
        "answer": answer,
        "parent_before": before,
        "parent_after": imp.file_sha256(ref.lens_path),
        "parent_still_live": str(service.find(fx.REPO).lens_path) == str(ref.lens_path),
        "derived_from_file": stored,
    }


def main() -> None:
    backend, case = Path(sys.argv[1]), sys.argv[2]
    _load(backend)
    payload = json.loads(sys.stdin.read())
    out = {"base": base, "import": import_}[case](payload)
    print(json.dumps(out, default=str))


if __name__ == "__main__":
    main()
