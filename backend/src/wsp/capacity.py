"""Does a run's push fit the WSP worker's ``/work`` volume? (production defect, 2026-11-20).

The driver streams **every** file of a run's push (``dispatch.drive``'s ``files_for``: the bundle's
stored files, plus a replay's transcript or a rerun's program) into the worker's ``/work``, an
emptyDir whose ``sizeLimit`` is ``WSP_WORKER_WORK_BYTES``. On 2026-11-20 a 35 GB phase-2 bundle
was pushed into an 8 GiB ``/work``: the kubelet evicted the pod mid-push and the run failed
``worker_push_failed: POST /session: RemoteProtocolError``, after the operator had approved it.

So the size is compared here, once, and the same comparison is wired at both ends:

* **at freeze** (``wsp.freeze.freeze``: ``POST /wsp/runs``, its validate route and the approval
  gate's validate hook), from the imported bundle's manifest, so a run that cannot fit is refused
  ``wsp_bundle_too_large_for_worker`` **before an approval is filed**;
* **at dispatch** (``wsp.dispatch._refusal``), from the files the push would actually send, before
  a boot is consumed;
* and the pushed ``spec.work_max_bytes`` (the supervisor's disk watchdog) is
  :func:`watchdog_bytes`, so the watchdog kills a session ``worker_disk_limit`` before the kubelet
  evicts the pod.

The suite rule (``storage-does-not-constrain-design``): this is a requirement to provision, never
a design limit. The refusal names the setting and the manifest line to raise.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.errors import refuse

if TYPE_CHECKING:
    from wsp.settings import WSPSettings

GIB = 1024**3
#: What the session itself may write under ``/work`` beyond the pushed files: one file at the
#: child's ``RLIMIT_FSIZE`` (``wsp_worker.__main__.CHILD_FSIZE``, 4 GiB), the largest single file
#: an editor's program can create.
EDITOR_HEADROOM_BYTES = 4 * GIB
#: The disk watchdog fires this far below the volume. It polls ``/work`` once a second
#: (``wsp_worker.supervisor.DISK_POLL_S``) while the kubelet measures emptyDirs far less often, so
#: the margin is several seconds of local-disk writes: the session is killed ``worker_disk_limit``
#: (a named failure) before the pod is evicted (a lost push and an unexplained ``worker_lost``).
WATCHDOG_MARGIN_BYTES = 4 * GIB
#: The smallest ``WSP_WORKER_WORK_BYTES`` that leaves any room for a push.
MIN_WORK_BYTES = EDITOR_HEADROOM_BYTES + WATCHDOG_MARGIN_BYTES

CODE = "wsp_bundle_too_large_for_worker"
SETTING = "WSP_WORKER_WORK_BYTES"


def watchdog_bytes(settings: WSPSettings) -> int:
    """``spec.work_max_bytes`` for every push: the volume less :data:`WATCHDOG_MARGIN_BYTES`."""
    return int(settings.wsp_worker_work_bytes) - WATCHDOG_MARGIN_BYTES


def manifest_bytes(manifest: Mapping[str, Any]) -> int:
    """A bundle's push at freeze: the sum of its manifest's file sizes (what the import stored as
    ``mf_wsp_bundles.bytes`` and what ``wsp.tasks.bundle_files`` will push)."""
    return sum(int(entry["bytes"]) for entry in manifest.get("files") or [])


def files_bytes(files: Iterable[tuple[str, Path]]) -> int:
    """A push at dispatch: the on-disk size of every file it would send (a missing file counts 0;
    the source checks after this one refuse it by name)."""
    total = 0
    for _, path in files:
        try:
            total += path.stat().st_size
        except OSError:
            continue
    return total


def _gib(value: int) -> str:
    return f"{value / GIB:.1f} GiB"


def refusal(push_bytes: int, settings: WSPSettings) -> tuple[str, str] | None:
    """``(code, message)`` when ``push_bytes`` plus the editor's headroom exceeds what the session
    may use (:func:`watchdog_bytes`), else ``None``. The one comparison both ends run."""
    limit = watchdog_bytes(settings)
    if push_bytes + EDITOR_HEADROOM_BYTES <= limit:
        return None
    capacity = int(settings.wsp_worker_work_bytes)
    return (
        CODE,
        f"The run pushes {push_bytes} bytes ({_gib(push_bytes)}) to the WSP worker's /work volume "
        f"and keeps {_gib(EDITOR_HEADROOM_BYTES)} for the session's own files, but a session may "
        f"use {limit} bytes ({_gib(limit)}: {SETTING}={capacity} ({_gib(capacity)}) less the "
        f"{_gib(WATCHDOG_MARGIN_BYTES)} disk-watchdog margin). Provision more: raise {SETTING} in "
        "the miforge-config ConfigMap together with the `work` emptyDir's sizeLimit in "
        "gitops/pilot/wsp-worker.yaml (a test keeps the two equal), then restart the backend.",
    )


def require_fits(push_bytes: int, settings: WSPSettings) -> None:
    """:func:`refusal`, raised as a refusal (413, like ``wsp_bundle_too_large``)."""
    found = refusal(push_bytes, settings)
    if found is not None:
        code, message = found
        raise refuse(
            code,
            message,
            push_bytes=push_bytes,
            session_limit_bytes=watchdog_bytes(settings),
            setting=SETTING,
        )


# ----------------------------------------------------------------------------- time (2026-11-21)

TIME_CODE = "wsp_time_budget_too_small"
TIME_SETTING = "WSP_FORWARD_PASS_BYTES_PER_S"
#: Refuse only when the time budget is under this share of the estimate: a false refusal (a run
#: that could have done its work) is worse than none, and the estimate ignores the scorer's cache.
TIME_REFUSAL_SHARE = 0.5
_ITEMSIZE = {"float16": 2, "bfloat16": 2, "float32": 4}


def practice_bytes(manifest: Mapping[str, Any]) -> int:
    """The practice activations a forward pass reads: ``tokens x d_model`` at the bundle's dtype."""
    p = manifest.get("practice") or {}
    return (
        int(p.get("tokens", 0)) * int(p.get("d_model", 0)) * _ITEMSIZE.get(str(p.get("dtype")), 4)
    )


def forward_pass_s(manifest: Mapping[str, Any], settings: WSPSettings) -> float:
    """One forward pass's seconds on the worker: one uncached read of the practice set at
    ``WSP_FORWARD_PASS_BYTES_PER_S`` (``backend/scripts/bench_wsp_scorer.py``)."""
    return practice_bytes(manifest) / float(settings.wsp_forward_pass_bytes_per_s)


def time_refusal(
    budgets: Mapping[str, Any], manifest: Mapping[str, Any], settings: WSPSettings
) -> tuple[str, str, str] | None:
    """``(code, message, fix)`` when ``budgets.time_s`` is clearly too short for the requested
    ``forward_passes`` (under :data:`TIME_REFUSAL_SHARE` of the estimate), else ``None``.

    Run ``wsp_cb092cedad97`` (2026-11-20) asked for 40 passes over a 34.9 GB practice set in
    2400 s while each pass took ~3 minutes; a check before the approval says so instead of
    spending the operator's approval and the whole budget to find out."""
    passes = int(budgets.get("forward_passes") or 0)
    time_s = float(budgets.get("time_s") or 0)
    per_pass = forward_pass_s(manifest, settings)
    if passes <= 0 or per_pass <= 0:
        return None
    estimate = passes * per_pass
    if time_s >= TIME_REFUSAL_SHARE * estimate:
        return None
    rate = float(settings.wsp_forward_pass_bytes_per_s)
    fit = int(time_s // per_pass)
    message = (
        f"budgets.time_s is {time_s:g} s, under half of what {passes} forward passes need: each "
        f"reads the {_gib(practice_bytes(manifest))} practice set, about {per_pass:.0f} s at "
        f"{TIME_SETTING}={rate:g} bytes/s, so about {estimate:.0f} s in all, before any editor "
        "turn."
    )
    fix = (
        f"raise budgets.time_s to at least {int(estimate) + 1}, or lower budgets.forward_passes "
        f"to at most {fit}; if the worker is faster than {TIME_SETTING} says, the operator "
        "raises that setting"
    )
    return TIME_CODE, message, fix


def require_time(
    budgets: Mapping[str, Any], manifest: Mapping[str, Any], settings: WSPSettings
) -> None:
    """:func:`time_refusal`, raised as a refusal (422) with its ``fix``."""
    found = time_refusal(budgets, manifest, settings)
    if found is not None:
        code, message, fix = found
        raise refuse(
            code,
            message,
            fix=fix,
            forward_passes=int(budgets.get("forward_passes") or 0),
            time_s=float(budgets.get("time_s") or 0),
            forward_pass_s=round(forward_pass_s(manifest, settings), 3),
            setting=TIME_SETTING,
        )


# ----------------------------------------------------------------------------- memory (2026-12-22)
#
# Production defect 2026-12-22 (run wsp_348d81458817): a Llama-3.1-8B J-Lens repair was OOM-killed
# at the worker's 6 GiB memory limit 20 s after it started, after the operator had approved it.
# Only disk was checked. The worker's working set is now estimated from the bundle's manifest and
# compared with WSP_WORKER_MEMORY_BYTES (the container's memory limit in wsp-worker.yaml; a test
# keeps the two equal) at freeze and again at dispatch. The estimate errs high: a refusal names
# the setting to raise, an OOM kill names nothing.

MEMORY_CODE = "wsp_bundle_too_large_for_worker_memory"
MEMORY_SETTING = "WSP_WORKER_MEMORY_BYTES"
#: Tensors the worker keeps in their stored dtype and reads a vocabulary slice at a time
#: (``wsp_worker.bundle.NATIVE_ONLY``; a test pins the two equal).
NATIVE_ONLY = frozenset({"unembedding"})
#: Float64 copies of the widened tensors (all but :data:`NATIVE_ONLY`) a session may hold at once:
#: the fixed set of the observation context, the scorer's support set and the program tools'
#: parent, the store's working values, its start and checkpoint, a ``current()`` merge and a
#: candidate being measured. Counted high on purpose.
WIDENED_COPIES = 8
#: A widened tensor no editor may change lives only in the fixed and parent sets (observation
#: context, support set, program tools' parent, a ``current()`` merge): counted this many times.
FIXED_COPIES = 4
#: The streaming readout's working arrays (``wsp.weight_ops.lens``): a widened vocabulary slice
#: and its bit-widening temporaries, plus up to eight token-block arrays (inputs, logits,
#: weights, the model-readout gap, the top-k partition and temporaries; counted high) at their
#: bound: :func:`readout_bytes`.
#: The interpreter, numpy, the session's own state (transcript, ledger, editor client).
PROCESS_BYTES = 1 * GIB
_WIDTH = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}
#: The J-Lens bundle kinds (``wsp.models.JLENS_KINDS``; a test pins the two equal), whose tools
#: read a whole practice split at float64. A probe's or an SAE's scorer streams its memory-mapped
#: practice files instead (a 35 GB phase-2 probe bundle ran under the old 6 GiB limit), so their
#: practice files are not counted.
LENS_KINDS = ("jlens_layers", "jlens_watchlist")
_PRACTICE_ROLES = ("practice_activations", "practice_final_residual", "supplement_activations")


def readout_bytes() -> int:
    """The chunked readout's working set at its bounds (``kl_to_model``)."""
    from wsp.weight_ops import lens

    return 3 * lens.VOCAB_CHUNK_BYTES + 8 * lens.TOKEN_BLOCK_BYTES


def _count(shape: Any) -> int:
    n = 1
    for d in shape or []:
        n *= int(d)
    return n


def memory_estimate(manifest: Mapping[str, Any]) -> dict[str, int]:
    """The worker's working set for a bundle, by part, in bytes, and its ``total``:

    - ``heads``: every tensor in its stored dtype, as loaded;
    - ``widened``: :data:`WIDENED_COPIES` float64 copies of every editable tensor and
      :data:`FIXED_COPIES` of every other one but the read-only :data:`NATIVE_ONLY` ones;
    - ``practice`` (J-Lens kinds only, :data:`LENS_KINDS`): the practice activations, final
      residuals and supplements as a gathered copy plus its float64 widening (a lens tool that
      reads a whole split holds them so);
    - ``readout``: :func:`readout_bytes`; ``process``: :data:`PROCESS_BYTES`."""
    tensors = manifest.get("tensors") or []
    heads = widened = 0
    for t in tensors:
        n = _count(t.get("shape"))
        heads += n * _WIDTH.get(str(t.get("dtype")), 8)
        if t.get("editable"):
            widened += WIDENED_COPIES * n * 8
        elif t.get("name") not in NATIVE_ONLY:
            widened += FIXED_COPIES * n * 8
    practice = 0
    if manifest.get("bundle_kind") in LENS_KINDS:
        # A lens tool reads a whole split: a gathered copy in the stored dtype, then float64.
        stored = _WIDTH.get(str((manifest.get("practice") or {}).get("dtype")), 2)
        practice = sum(
            int(f.get("bytes") or 0) * (8 + stored) // stored
            for f in manifest.get("files") or []
            if f.get("role") in _PRACTICE_ROLES
        )
    parts = {
        "heads": heads,
        "widened": widened,
        "practice": practice,
        "readout": readout_bytes(),
        "process": PROCESS_BYTES,
    }
    parts["total"] = sum(parts.values())
    return parts


def memory_refusal(manifest: Mapping[str, Any], settings: WSPSettings) -> tuple[str, str] | None:
    """``(code, message)`` when the bundle's :func:`memory_estimate` exceeds the worker's memory
    limit (``WSP_WORKER_MEMORY_BYTES``), else ``None``. Run at freeze and at dispatch."""
    est = memory_estimate(manifest)
    limit = int(settings.wsp_worker_memory_bytes)
    if est["total"] <= limit:
        return None
    parts = ", ".join(f"{k} {_gib(v)}" for k, v in est.items() if k != "total")
    return (
        MEMORY_CODE,
        f"The WSP worker would need about {est['total']} bytes ({_gib(est['total'])}) of memory "
        f"for this bundle ({parts}), but its memory limit is {MEMORY_SETTING}={limit} "
        f"({_gib(limit)}). Provision more: raise {MEMORY_SETTING} in the miforge-config ConfigMap "
        "together with the worker container's memory limit in gitops/pilot/wsp-worker.yaml (a "
        "test keeps the two equal), then restart the backend.",
    )


def require_memory(manifest: Mapping[str, Any], settings: WSPSettings) -> None:
    """:func:`memory_refusal`, raised as a refusal (413, like the disk check) with its ``fix``."""
    found = memory_refusal(manifest, settings)
    if found is not None:
        code, message = found
        raise refuse(
            code,
            message,
            fix=(
                f"raise {MEMORY_SETTING} and the worker's memory limit together, or build a "
                "smaller bundle (fewer practice tokens or tensors)"
            ),
            estimate_bytes=memory_estimate(manifest)["total"],
            memory_limit_bytes=int(settings.wsp_worker_memory_bytes),
            setting=MEMORY_SETTING,
        )
