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

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.errors import refuse
from wsp.weight_ops.barrier import barrier_count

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


#: A bundle kind's forward pass against a linear one's, measured (operator D40, 2026-12-27: the
#: kind's minimum time budget scales by its measured cost ratio). ``mlp_probe``: 034 FTASKS 2.5's
#: bench (``backend/scripts/bench_wsp_scorer.py``; d=2048, widths=[256], gelu, 253,825 tokens,
#: 8 CPUs): warm score 3.48 s against the linear head's 0.16 s (re-run 2026-12-28 with each row
#: scored in its own passes: 2.28 s against 0.146 s, so the figure kept is the cautious one).
#: ``barrier_probe``: ONE sub-barrier's cost (:data:`KIND_COST_UNITS` multiplies by K), FTASKS
#: 11.6's bench (``--kind barrier_probe``, same set, each sub-barrier an MLP of widths=[256]):
#: warm score at K = 1, 3, 8 of 2.22, 5.85 and 15.03 s against the linear head's 0.138, 0.136
#: and 0.141 s, i.e. 16.0, 14.3 and 13.3 a sub-barrier (the shared standardisation is paid
#: once); the K = 3 figure is kept, within 10% of each. A kind absent here costs 1.
KIND_COST_RATIO: dict[str, float] = {"mlp_probe": 3.48 / 0.16, "barrier_probe": 5.85 / 0.136 / 3}
#: A kind whose forward pass grows with a count its manifest names, ``KIND_COST_RATIO`` being the
#: cost of one: a barrier head's K sub-barriers are K MLP passes (034-B).
KIND_COST_UNITS: dict[str, Callable[[Mapping[str, Any]], int]] = {"barrier_probe": barrier_count}
#: 034-B debt (D48): the head both ratios were measured with (``bench_wsp_scorer.py`` in 2.5 and
#: 11.6): d_model 2048, one gelu hidden layer of 256 units (per sub-barrier for a barrier).
BENCH_D_MODEL = 2048
BENCH_WIDTHS: tuple[int, ...] = (256,)
#: One hidden unit's bias, activation (gelu by erf) and copies, in float64 numpy, cost about as
#: much per token as this many multiply-adds of the BLAS products (fitted below).
HIDDEN_UNIT_MACS = 1500
#: A kind whose cost grows with its head's size -> (the key of its function block naming
#: ``widths``, the share of the bench head's cost that does not grow with it: the activations'
#: read and standardisation and each pass's overhead). A kind absent here (linear, sae, the
#: J-Lens kinds) keeps its ratio.
#:
#: Measured 2026-12-28 (``bench_wsp_scorer.py --rows 1983 --workers 8``, OpenBLAS 1 thread,
#: CPU only, warm score over a linear head's on the same set), the model's figure in brackets:
#: MLP d=2048 [256] 17.6 and 16.7 (the base), [512] 28.4 (27.7), [256,256] 23.0 (22.4),
#: [1024] 53.5 (48.9), d=4096 [256] 14.9 (14.9); barrier K=3 per sub-barrier [256] 13.8 (the
#: base), [512] 25.1 (25.1), [256,256] 19.0 (19.4), [1024] 48.4 (47.5). Multiply-adds alone
#: (fixed share 1/ratio) missed by up to 22% (high on wide heads, low on deep ones and on a wider
#: d_model); this model by at most 9%, low (the safe side for a refusal).
KIND_SIZE_BLOCKS: dict[str, tuple[str, float]] = {
    "mlp_probe": ("mlp_probe", 0.38),
    "barrier_probe": ("barrier", 0.19),
}


def head_work(d_model: int, widths: Sequence[int]) -> int:
    """One MLP's work per token (a whole ``mlp_probe`` head, or one sub-barrier), in
    multiply-adds: every layer's inputs times its outputs, from ``d_model`` through ``widths`` to
    the one output unit, plus :data:`HIDDEN_UNIT_MACS` per hidden unit."""
    total, previous = 0, int(d_model)
    for width in [*widths, 1]:
        total += previous * int(width)
        previous = int(width)
    return total + HIDDEN_UNIT_MACS * sum(int(w) for w in widths)


def size_scale(manifest: Mapping[str, Any]) -> float:
    """The head's :func:`head_work` per input channel over the bench head's
    (:data:`BENCH_D_MODEL`, :data:`BENCH_WIDTHS`): 1 for the bench's shape, 2 for twice its
    hidden width. Per input channel because a linear head's cost, which the ratio is relative to,
    is a read of each channel. A manifest that names no widths or d_model, or a kind not in
    :data:`KIND_SIZE_BLOCKS`, scales by 1."""
    entry = KIND_SIZE_BLOCKS.get(str(manifest.get("bundle_kind") or ""))
    if entry is None:
        return 1.0
    block = (manifest.get("function") or {}).get(entry[0]) or {}
    widths = block.get("widths")
    d_model = int((manifest.get("practice") or {}).get("d_model") or 0)
    if widths is None or d_model <= 0:
        return 1.0
    bench = head_work(BENCH_D_MODEL, BENCH_WIDTHS) / BENCH_D_MODEL
    return head_work(d_model, [int(w) for w in widths]) / d_model / bench


def cost_ratio(manifest: Mapping[str, Any]) -> float:
    """The kind's forward pass against a linear head's on the same practice set: its measured
    :data:`KIND_COST_RATIO`, the part that grows with the head (all but the kind's fixed share,
    :data:`KIND_SIZE_BLOCKS`) scaled by :func:`size_scale`, times its :data:`KIND_COST_UNITS`."""
    kind = str(manifest.get("bundle_kind") or "")
    units = KIND_COST_UNITS.get(kind)
    measured = KIND_COST_RATIO.get(kind, 1.0)
    fixed = KIND_SIZE_BLOCKS.get(kind, ("", 1.0))[1]
    # measured * (fixed + (1 - fixed) * scale), written so the bench's own shape (scale 1)
    # answers the measured figure bit for bit.
    scaled = measured + measured * (1.0 - fixed) * (size_scale(manifest) - 1.0)
    return scaled * (max(1, units(manifest)) if units else 1)


def forward_pass_s(manifest: Mapping[str, Any], settings: WSPSettings) -> float:
    """One forward pass's seconds on the worker: one uncached read of the practice set at
    ``WSP_FORWARD_PASS_BYTES_PER_S`` (``backend/scripts/bench_wsp_scorer.py``), times the bundle
    kind's cost ratio to a linear head (:func:`cost_ratio`: measured, :data:`KIND_COST_RATIO`
    (D40), and scaled to the head's size)."""
    return (
        practice_bytes(manifest)
        / float(settings.wsp_forward_pass_bytes_per_s)
        * cost_ratio(manifest)
    )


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
        f"{TIME_SETTING}={rate:g} bytes/s"
        + (
            f" times the {manifest.get('bundle_kind')} head's cost ratio "
            f"{cost_ratio(manifest):.1f}x a linear head's (measured, scaled to its widths)"
            if cost_ratio(manifest) != 1.0
            else ""
        )
        + f", so about {estimate:.0f} s in all, before any editor "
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
#: 034-B debt (D48): the worker scorer's caches (``wsp_worker.scoring.Scorer``), restated (the
#: backend imports nothing from the worker's scorer; a test pins each figure to the worker's own
#: constant and its cache's measured peak). Per scorer: the composed per-token cache keeps at most
#: ``SCORER_CACHE_ENTRIES`` heads within ``SCORER_CACHE_MAX_BYTES`` (``CACHE_ENTRIES``,
#: ``CACHE_MAX_BYTES``), never fewer than the head in use; a barrier head's per-sub-barrier ``b_k``
#: cache keeps ``SCORER_CACHE_ENTRIES`` heads' worth of sub-barriers within its own
#: ``SCORER_CACHE_MAX_BYTES``, never fewer than the head's K. Each allocates its new entries before
#: it evicts, so its peak is one lookup's entries above that.
SCORER_CACHE_ENTRIES = 4
SCORER_CACHE_MAX_BYTES = 512 * 1024 * 1024
#: The bundle kinds the worker's :class:`Scorer` scores, with its caches (its ``SCORER_FAMILIES``).
SCORED_KINDS = ("linear_probe", "mlp_probe", "barrier_probe")
#: Scorers over the practice rows a session may hold at once, each with its own caches: the
#: observation tools' view, program mode's support set and program tools, and the submitted
#: measure's context (``wsp_worker.miwsp_engine.session``). Counted high on purpose.
PRACTICE_SCORERS = 4
#: Scorers over the validation-only supplements at once (the observation view's and the
#: submitted measure's).
SUPPLEMENT_SCORERS = 2


def _lru_bytes(entry: int, most: int, kept: int, added: int) -> int:
    """The most bytes one of the scorer's caches of ``entry``-byte entries holds: at most
    ``most`` entries within :data:`SCORER_CACHE_MAX_BYTES` but never fewer than ``kept`` (the
    head in use), plus the ``added`` entries one lookup allocates before it evicts."""
    steady = max(kept, min(most, SCORER_CACHE_MAX_BYTES // max(entry, 1)))
    return (steady + added) * entry


def scorer_cache_bytes(tokens: int, rows: int, *, barriers: int = 0, query: bool = False) -> int:
    """One worker scorer's caches at their bound over ``tokens`` tokens in ``rows`` rows: the
    composed entry (float32 scores, the attention logits with a ``query``, a barrier head's
    ``(K, tokens)`` float32 per-barrier scores, each with a spare slot, and a ``done`` flag per
    row), and for a barrier head its K float64 ``b_k`` entries (``wsp_worker.scoring._Entry``,
    ``_SubEntry``)."""
    entry = 4 * (tokens + 1) * (1 + int(query) + barriers) + rows
    total = _lru_bytes(entry, SCORER_CACHE_ENTRIES, 1, 1)
    if barriers:
        sub = 8 * (tokens + 1) + rows
        total += _lru_bytes(sub, SCORER_CACHE_ENTRIES * barriers, barriers, barriers)
    return total


def _scorer_caches(manifest: Mapping[str, Any]) -> int:
    """Every scorer's caches a session may hold (:data:`PRACTICE_SCORERS`,
    :data:`SUPPLEMENT_SCORERS`), for a kind the worker's scorer scores; 0 otherwise."""
    if manifest.get("bundle_kind") not in SCORED_KINDS:
        return 0
    practice = manifest.get("practice") or {}
    k = barrier_count(manifest)
    query = any(t.get("name") == "attention_query" for t in manifest.get("tensors") or [])

    def one(tokens: int, rows: int) -> int:
        return scorer_cache_bytes(tokens, rows, barriers=k, query=query)

    total = PRACTICE_SCORERS * one(int(practice.get("tokens", 0)), int(practice.get("rows", 0)))
    supplements = practice.get("supplements") or []
    if supplements:
        tokens = sum(int(s.get("tokens", 0)) for s in supplements)
        rows = sum(int(s.get("rows", 0)) for s in supplements)
        total += SUPPLEMENT_SCORERS * one(tokens, rows)
    return total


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
    - ``scorer_cache`` (a kind in :data:`SCORED_KINDS`): every worker scorer's caches at their
      bound (:func:`scorer_cache_bytes`; a barrier head's composed and per-sub-barrier ones);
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
        "scorer_cache": _scorer_caches(manifest),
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
