"""The program sandbox, the parent's side (2026-12-12, WSP-PROGRAM-SANDBOX-PREVISION; 018 FTDD
addendum §1; closes train F-1's review finding R1-2).

Every program run (``test_program``, both runs of ``submit_program``, the session's
``candidate``, both runs of a ``program_rerun``) runs in its OWN grandchild: a fresh interpreter
(:data:`BOOT`, ``-I -B``), :data:`PROGRAM_ENV` exactly, its own session (a timeout kills its whole
process group), ``close_fds``, stderr to ``/dev/null``. Before it reads a byte it locks itself down
(:mod:`wsp_worker.program_child`): ``PR_SET_PDEATHSIG``, ``RLIMIT_CPU``, ``RLIMIT_AS``,
``RLIMIT_FSIZE 0`` and ``RLIMIT_NPROC 0``, then :func:`wsp_worker.child_seccomp.install_program`,
an allow list over a default ``EPERM`` as one stacked layer (no socket, no new process, no file
open at all, no file created, removed, renamed, linked or changed, signals only to itself: by
omission since 2026-12-13); then it writes the ready byte ``P``.
This side checks ``NoNewPrivs: 1`` and ``Seccomp_filters`` one above its own before it
sends anything (as the supervisor checks the child, and ``miwsp_engine.kernel`` the kernel).

**Its only input:** the program source, its seed, the editable tensors, the support set's row ids
and labels, and the answers to two reads it asks for, ``tokens(row)`` and ``score(tensors,
rows)``, which this side resolves through its own :class:`wsp_worker.program.SupportSet` (its
membership checks), so no object of this process crosses. **Its only output:** the edited tensors
plus one code from :data:`RESULT_CODES`; for ``raised``, a name from the builtin and numpy exception
classes recorded when ``program`` loaded, and a log text this side writes to its own stderr (the
run's stored ``logs/stderr.txt``), never to the editor. Everything it sends is untrusted: a frame's
line is at most :data:`MAX_LINE` bytes, every array's byte count is checked against its cap before
it is read, arrays load with ``allow_pickle=False``, names must be editable names, and the
parent's :func:`wsp_worker.program.validated_entries` checks shape, dtype and finiteness in order.
A wall clock (:attr:`SandboxLimits.wall_s`) bounds the whole run, writes included; the parent's
own CPU for the program's ``score`` requests has its budget (:class:`_ScoreBudget`, 2026-12-13).
The program sees ``support.labels`` only at its support rows (:func:`support_labels`).

Frames, both ways: one JSON line (``"blobs"``: the byte counts that follow), then those bytes.
"""

from __future__ import annotations

import contextlib
import ctypes
import io
import json
import os
import selectors
import signal
import subprocess
import sys
import time
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

import wsp_worker
from wsp_worker import child_seccomp

#: The grandchild's whole environment (no token, nothing inherited). Pinned by a test.
PROGRAM_ENV: dict[str, str] = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "HOME": "/tmp",
    "PYTHONNOUSERSITE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
PACKAGE_ROOT = str(Path(wsp_worker.__file__).resolve().parents[1])
BOOT = (
    "import sys, runpy; sys.path.insert(0, {root!r}); "
    "runpy.run_module('wsp_worker.program_child', run_name='__main__')"
)
READY_BYTE = b"P"
READY_TIMEOUT_S = 30.0
#: A frame's JSON line, either way.
MAX_LINE = 1 << 20
#: The codes the grandchild may answer with (``op: result``).
RESULT_CODES = (
    "ok",
    "no_edit",
    "row_not_in_support",
    "score_rows_outside",
    "not_mapping",
    "fitting_refused",
    "raised",
    "legacy",
)
PR_SET_DUMPABLE = 4

#: This side's fixed texts for a run that ended without an allowed answer (all
#: ``wsp_program_invalid``); none carries anything the program chose.
TIMED_OUT = "the program ran past its time limit ({seconds:g} s) and was stopped"
ENDED = "the program's process ended without an answer (a resource limit may have stopped it)"
NOT_ALLOWED = "the program's process sent an answer that is not allowed"
TOO_LARGE = "the program's process sent more data than its answer may hold"
UNLOCKED = "the program's sandbox could not lock itself down; the program was not run"
SCORE_BUDGET = (
    "the program's score and tokens requests used more than their CPU budget ({seconds:g} s) in "
    "the parent and it was stopped"
)
#: The parent's scoring CPU budget, sized from the run's own data (2026-12-13, the 2026-12-12
#: review's tracked debt: before, only the wall clock bounded it). The first ``score`` request
#: first times one scoring pass over the support set's own rows with the base tensors (process
#: CPU); the budget is that many passes, at least the floor and at most the grandchild's own CPU
#: limit. An honest program in the test corpus makes a handful of passes.
SCORE_PASSES = 256
SCORE_CPU_FLOOR_S = 30.0


#: Used only when neither the cgroup's memory limit nor the host's memory can be read.
FALLBACK_ADDRESS_SPACE_BYTES = 64 * 1024**3
#: cgroup v1 reports "no limit" as a page-rounded ``LONG_MAX``; anything at or above this is none.
_NO_LIMIT_AT = 1 << 60


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if not text.isdigit():
        return None  # cgroup v2's "max", or garbage
    value = int(text)
    return value if 0 < value < _NO_LIMIT_AT else None


def memory_limit_bytes(root: Path = Path("/")) -> int | None:
    """This container's memory limit: cgroup v2 ``memory.max`` (this process's own cgroup from
    ``/proc/self/cgroup`` first, then the namespace root), else v1 ``memory.limit_in_bytes``;
    ``None`` when unlimited or unreadable."""
    candidates: list[Path] = []
    try:
        for line in (root / "proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                own = line[3:].strip().strip("/")
                candidates.append(root / "sys/fs/cgroup" / own / "memory.max")
    except OSError:
        pass
    candidates += [
        root / "sys/fs/cgroup/memory.max",
        root / "sys/fs/cgroup/memory/memory.limit_in_bytes",
    ]
    for path in candidates:
        value = _read_int(path)
        if value is not None:
            return value
    return None


def host_memory_bytes(root: Path = Path("/")) -> int | None:
    """``MemTotal`` from ``/proc/meminfo``, or ``None``."""
    try:
        for line in (root / "proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def default_address_space_bytes(root: Path = Path("/")) -> int:
    """Debt 2026-12-23: the grandchild's ``RLIMIT_AS`` follows the worker's real memory, the
    container's cgroup limit (``WSP_WORKER_MEMORY_BYTES``' source), not a fixed 64 GiB that a
    24 GiB pod never reaches before the OOM killer ends the whole worker. Without a cgroup limit
    it is the host's memory; with neither readable, :data:`FALLBACK_ADDRESS_SPACE_BYTES`."""
    return memory_limit_bytes(root) or host_memory_bytes(root) or FALLBACK_ADDRESS_SPACE_BYTES


@dataclass(frozen=True)
class SandboxLimits:
    """The grandchild's bounds. Safety bounds, not design limits: the pod's memory and the run's
    time budget are the real ones, and a run on a bigger machine raises these by setting."""

    wall_s: float = 3600.0
    cpu_s: int = 3600
    #: Read at construction (late-bound, so the reading is this process's at that time).
    address_space_bytes: int = field(default_factory=lambda: default_address_space_bytes())
    #: The parent's CPU seconds for a run's ``score`` requests; ``None`` sizes it from the data
    #: (:data:`SCORE_PASSES`).
    score_cpu_s: float | None = None


class _FailureError(Exception):
    """Ends a run with one of this side's fixed texts."""


def set_undumpable() -> None:
    """``PR_SET_DUMPABLE 0`` for this process: a same-uid grandchild then opens none of its
    ``/proc/<pid>/{environ,mem,fd,map_files}``. Raises ``OSError`` when the call fails."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_DUMPABLE failed")


def npy_bytes(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(array), allow_pickle=False)
    return buf.getvalue()


def npy_load(data: bytes) -> np.ndarray:
    out: np.ndarray = np.load(io.BytesIO(data), allow_pickle=False)
    return out


#: What a program reads in ``support.labels`` at a row outside its support set (2026-12-13, the
#: 2026-12-12 review's tracked debt): the label stays in the parent.
WITHHELD_LABEL = -1


def support_labels(support: Any) -> np.ndarray:
    """``support.labels`` as the grandchild may see it: the same length and index (a program reads
    ``labels[rows]``), each support row's own label, and :data:`WITHHELD_LABEL` everywhere else.
    For ``practice_train`` that withholds the validation rows' labels, which the parent keeps for
    scoring; before 2026-12-13 every practice label crossed."""
    labels = np.asarray(support.labels)
    if not (
        np.issubdtype(labels.dtype, np.signedinteger) or np.issubdtype(labels.dtype, np.floating)
    ):
        labels = labels.astype(np.int64)
    out = np.full(labels.shape, WITHHELD_LABEL, dtype=labels.dtype)
    rows = np.asarray(support.rows, dtype=np.int64)
    out[rows] = labels[rows]
    return out


def known_kinds() -> frozenset[str]:
    from wsp_worker import program

    return frozenset(name for _, name in program._KNOWN_EXCEPTION_KINDS) | {"an exception"}


class _Pipe:
    """The grandchild's two pipes, read and written against one deadline."""

    def __init__(self, proc: subprocess.Popen[bytes], deadline: float) -> None:
        assert proc.stdin is not None and proc.stdout is not None
        self.out_fd, self.in_fd = proc.stdin.fileno(), proc.stdout.fileno()
        os.set_blocking(self.out_fd, False)
        self.deadline = deadline
        self.pending = b""

    def _wait(self, fd: int, event: int) -> None:
        left = self.deadline - time.monotonic()
        with selectors.DefaultSelector() as sel:
            sel.register(fd, event)
            if left <= 0 or not sel.select(left):
                raise TimeoutError

    def write(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            self._wait(self.out_fd, selectors.EVENT_WRITE)
            try:
                view = view[os.write(self.out_fd, view) :]
            except BlockingIOError:
                continue
            except (BrokenPipeError, OSError) as exc:
                raise _FailureError(ENDED) from exc

    def _fill(self) -> None:
        self._wait(self.in_fd, selectors.EVENT_READ)
        chunk = os.read(self.in_fd, 1 << 20)
        if not chunk:
            raise _FailureError(ENDED)
        self.pending += chunk

    def read_exact(self, n: int) -> bytes:
        parts = [self.pending[:n]]
        got = len(parts[0])
        self.pending = self.pending[n:]
        while got < n:
            self._wait(self.in_fd, selectors.EVENT_READ)
            chunk = os.read(self.in_fd, min(1 << 20, n - got))
            if not chunk:
                raise _FailureError(ENDED)
            parts.append(chunk)
            got += len(chunk)
        return b"".join(parts)

    def read_line(self) -> bytes:
        while b"\n" not in self.pending:
            if len(self.pending) > MAX_LINE:
                raise _FailureError(TOO_LARGE)
            self._fill()
        line, self.pending = self.pending.split(b"\n", 1)
        if len(line) > MAX_LINE:
            raise _FailureError(TOO_LARGE)
        return line

    def send(self, header: Mapping[str, Any], blobs: Sequence[bytes] = ()) -> None:
        body = dict(header)
        body["blobs"] = [len(b) for b in blobs]
        self.write((json.dumps(body) + "\n").encode() + b"".join(blobs))

    def receive(self, caps: Any) -> tuple[dict[str, Any], list[bytes]]:
        """One frame. ``caps(header) -> list of byte caps`` is called on the header before any
        blob is read; a count over its cap, or more blobs than caps, refuses the frame."""
        try:
            header = json.loads(self.read_line())
        except (ValueError, RecursionError) as exc:  # a deeply nested line overflows the decoder
            raise _FailureError(NOT_ALLOWED) from exc
        if not isinstance(header, dict):
            raise _FailureError(NOT_ALLOWED)
        sizes = header.get("blobs")
        if not isinstance(sizes, list) or not all(
            isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in sizes
        ):
            raise _FailureError(NOT_ALLOWED)
        limits = caps(header)
        if len(sizes) > len(limits):
            raise _FailureError(NOT_ALLOWED)
        if any(n > cap for n, cap in zip(sizes, limits, strict=False)):
            raise _FailureError(TOO_LARGE)
        return header, [self.read_exact(n) for n in sizes]


#: One support set's measured (uncached) scoring pass, kept for its life (2026-12-13 review): a
#: session reuses its ``practice_train`` support set across programs, and the scorer caches the
#: base head's scores, so a second sizing pass timed a cache hit (about 100x cheaper): the budget
#: fell to the floor and the per-request overshoot check went vacuous for every later program.
_PASS_COST: weakref.WeakKeyDictionary[Any, float] = weakref.WeakKeyDictionary()


def _pass_cost(support: Any) -> float | None:
    try:
        return _PASS_COST.get(support)
    except TypeError:  # not weak-referenceable: measured each time
        return None


def _remember_pass_cost(support: Any, seconds: float) -> None:
    with contextlib.suppress(TypeError):
        _PASS_COST[support] = seconds


class _ScoreBudget:
    """The parent's CPU for one run's ``score`` requests (:data:`SCORE_PASSES`). A request is
    refused before it runs when its estimated cost (rows times the measured cost of a row) would
    pass what is left, so one large request cannot overshoot; every request's measured CPU is
    charged after it ran. Refusing ends the run with :data:`SCORE_BUDGET`."""

    def __init__(self, limits: SandboxLimits, support: Any, base: Mapping[str, np.ndarray]) -> None:
        self.limits, self.support, self.base = limits, support, base
        self.total: float | None = limits.score_cpu_s
        self.per_row = 0.0
        self.spent = 0.0
        self.sized = False

    def _size(self) -> None:
        rows = np.asarray(self.support.rows, dtype=np.int64)
        one_pass = _pass_cost(self.support)
        if one_pass is None:
            started = time.process_time()
            with contextlib.suppress(Exception):
                self.support.score(dict(self.base), rows)
            one_pass = time.process_time() - started
            _remember_pass_cost(self.support, one_pass)
        self.per_row = one_pass / max(int(rows.size), 1)
        self.sized = True
        if self.total is None:
            sized = max(SCORE_CPU_FLOOR_S, SCORE_PASSES * one_pass)
            self.total = min(sized, float(self.limits.cpu_s))

    def admit(self, header: Mapping[str, Any], got: list[bytes]) -> None:
        if not self.sized:
            self._size()
        assert self.total is not None
        rows = int(np.asarray(self.support.rows).size)
        if header.get("rows") is True and got:
            with contextlib.suppress(ValueError):
                rows = int(npy_load(got[-1]).size)
        if self.spent + self.per_row * rows > self.total or self.spent >= self.total:
            raise _FailureError(SCORE_BUDGET.format(seconds=self.total))

    def admit_read(self) -> None:
        """A ``tokens`` request draws on the same budget (2026-12-13 review): refused once the
        budget is spent, by any request."""
        if not self.sized:
            self._size()
        assert self.total is not None
        if self.spent >= self.total:
            raise _FailureError(SCORE_BUDGET.format(seconds=self.total))

    def charge(self, seconds: float) -> None:
        self.spent += max(seconds, 0.0)


class ProgramSandbox:
    """Runs one program per call, each in a fresh grandchild (module docstring)."""

    def __init__(self, limits: SandboxLimits | None = None, *, python: str | None = None) -> None:
        self.limits = limits or SandboxLimits()
        self.python = python or sys.executable

    # ----------------------------------------------------------------------------- process

    def _spawn(self) -> subprocess.Popen[bytes]:
        argv = [
            self.python,
            "-I",
            "-B",
            "-c",
            BOOT.format(root=PACKAGE_ROOT),
            str(os.getpid()),
            str(int(self.limits.cpu_s)),
            str(int(self.limits.address_space_bytes)),
        ]
        return subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            env=dict(PROGRAM_ENV),
            cwd="/",
            start_new_session=True,
        )

    @staticmethod
    def _kill(proc: subprocess.Popen[bytes]) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(timeout=30)
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()

    @staticmethod
    def _check_locked(proc: subprocess.Popen[bytes], pipe: _Pipe) -> None:
        try:
            ready = pipe.read_exact(1)
        except (TimeoutError, _FailureError) as exc:
            raise _FailureError(UNLOCKED) from exc
        if ready != READY_BYTE:
            raise _FailureError(UNLOCKED)
        theirs = child_seccomp.status_fields(proc.pid)
        ours = child_seccomp.status_fields("self")
        want = str(int(ours.get("Seccomp_filters", "0")) + 1)
        if theirs.get("NoNewPrivs") != "1" or theirs.get("Seccomp_filters") != want:
            raise _FailureError(UNLOCKED)

    # ----------------------------------------------------------------------------- the run

    def run(
        self,
        source: str,
        base: Mapping[str, np.ndarray],
        support: Any,
        seed: int,
        *,
        tensor_names: Sequence[str],
        data_free: bool = True,
        fitting_mode: str | None = None,
    ) -> list[tuple[str, str | None, np.ndarray | None, str | None]]:
        """The program's entries (``program.execute``'s shape), or a ``ProgramError``.
        ``fitting_mode`` (A2): sent in the init frame; absent for a pre-A2 request."""
        from wsp_worker import program

        proc = self._spawn()
        try:
            started = time.monotonic()
            pipe = _Pipe(proc, started + READY_TIMEOUT_S)
            self._check_locked(proc, pipe)
            pipe.deadline = time.monotonic() + self.limits.wall_s
            return self._serve(
                pipe, source, base, support, seed, tensor_names, data_free, fitting_mode
            )
        except TimeoutError as exc:
            raise program.ProgramError(TIMED_OUT.format(seconds=self.limits.wall_s)) from exc
        except _FailureError as exc:
            raise program.ProgramError(str(exc)) from exc
        finally:
            self._kill(proc)

    def _serve(
        self,
        pipe: _Pipe,
        source: str,
        base: Mapping[str, np.ndarray],
        support: Any,
        seed: int,
        tensor_names: Sequence[str],
        data_free: bool,
        fitting_mode: str | None = None,
    ) -> list[tuple[str, str | None, np.ndarray | None, str | None]]:
        names = list(base)
        blobs = [source.encode("utf-8")]
        blobs += [npy_bytes(base[n]) for n in names]
        blobs += [npy_bytes(np.asarray(support.rows)), npy_bytes(support_labels(support))]
        pipe.send(
            {
                "op": "init",
                "seed": int(seed),
                "data_free": bool(data_free),
                "names": names,
                "tensor_names": [str(n) for n in tensor_names],
                "kind": str(support.kind),
                "d_model": int(support.d_model),
                **({"fitting": fitting_mode} if fitting_mode is not None else {}),
            },
            blobs,
        )
        biggest = max([int(np.asarray(v).size) for v in base.values()] + [support.d_model, 1])
        score_cap = 8 * biggest * 4 + (1 << 20)
        rows_cap = 8 * max(int(np.asarray(support.rows).size), 1) * 64 + (1 << 20)

        def request_caps(header: Mapping[str, Any]) -> list[int]:
            op = header.get("op")
            if op == "score":
                count = header.get("names")
                n = len(count) if isinstance(count, list) else 0
                return [score_cap] * n + [rows_cap]
            if op == "result":
                entries = header.get("entries")
                arrays = [
                    e.get("name")
                    for e in (entries if isinstance(entries, list) else [])
                    if isinstance(e, dict) and e.get("status") == "array"
                ]
                checked = [n for n in arrays if isinstance(n, str) and n in base]
                if len(checked) != len(arrays):
                    raise _FailureError(NOT_ALLOWED)
                return [2 * int(base[n].nbytes) + (1 << 20) for n in checked][: len(names) + 1]
            return []

        budget = _ScoreBudget(self.limits, support, base)
        while True:
            header, got = pipe.receive(request_caps)
            op = header.get("op")
            if op == "tokens":
                budget.admit_read()
                started = time.process_time()
                try:
                    reply = self._tokens(header, support, data_free)
                finally:
                    budget.charge(time.process_time() - started)
                pipe.send(*reply)
            elif op == "score":
                budget.admit(header, got)
                started = time.process_time()
                try:
                    reply = self._score(header, got, support, tensor_names, data_free)
                finally:
                    budget.charge(time.process_time() - started)
                pipe.send(*reply)
            elif op == "result":
                return self._result(header, got, names, data_free)
            else:
                raise _FailureError(NOT_ALLOWED)

    # ----------------------------------------------------------------------------- the reads

    @staticmethod
    def _tokens(
        header: Mapping[str, Any], support: Any, data_free: bool
    ) -> tuple[dict[str, Any], list[bytes]]:
        from wsp_worker import program

        row = header.get("row")
        if isinstance(row, bool) or not isinstance(row, int):
            raise _FailureError(NOT_ALLOWED)
        try:
            values = support.tokens(row)
        except program.ProgramError as exc:
            reply: dict[str, Any] = {"ok": False, "code": "row_not_in_support"}
            if not data_free:
                reply["message"] = str(exc)[:500]
            return reply, []
        return {"ok": True}, [npy_bytes(np.asarray(values))]

    @staticmethod
    def _score(
        header: Mapping[str, Any],
        got: list[bytes],
        support: Any,
        tensor_names: Sequence[str],
        data_free: bool,
    ) -> tuple[dict[str, Any], list[bytes]]:
        from wsp_worker import program

        names = header.get("names")
        has_rows = header.get("rows")
        if not isinstance(names, list) or not isinstance(has_rows, bool):
            raise _FailureError(NOT_ALLOWED)
        if len(got) != len(names) + (1 if has_rows else 0):
            raise _FailureError(NOT_ALLOWED)
        if not all(isinstance(n, str) and n in tensor_names for n in names):
            raise _FailureError(NOT_ALLOWED)
        try:
            tensors = {n: npy_load(b) for n, b in zip(names, got, strict=False)}
            rows = npy_load(got[-1]) if has_rows else None
        except ValueError as exc:
            raise _FailureError(NOT_ALLOWED) from exc
        try:
            scores = support.score(tensors, rows)
        except program.ProgramError:
            return {"ok": False, "code": "score_rows_outside"}, []
        except Exception as exc:  # the scorer's own refusal: its kind, never text the program chose
            reply: dict[str, Any] = {
                "ok": False,
                "code": "raised",
                "kind": program.exception_kind(exc),
            }
            if not data_free:
                reply["message"] = str(exc)[:500]
            return reply, []
        return {"ok": True}, [npy_bytes(np.asarray(scores))]

    # ----------------------------------------------------------------------------- the answer

    @staticmethod
    def _result(
        header: Mapping[str, Any], got: list[bytes], names: list[str], data_free: bool
    ) -> list[tuple[str, str | None, np.ndarray | None, str | None]]:
        from wsp_worker import program

        code = header.get("code")
        if code not in RESULT_CODES:
            raise _FailureError(NOT_ALLOWED)
        if code == "ok":
            entries = header.get("entries")
            if not isinstance(entries, list) or len(entries) > len(names) + 1:
                raise _FailureError(NOT_ALLOWED)
            out: list[tuple[str, str | None, np.ndarray | None, str | None]] = []
            arrays = iter(got)
            for entry in entries:
                if not isinstance(entry, dict):
                    raise _FailureError(NOT_ALLOWED)
                status, name = entry.get("status"), entry.get("name")
                legacy = entry.get("legacy") if not data_free else None
                legacy = str(legacy)[:2000] if isinstance(legacy, str) else None
                if status == "not_editable":
                    out.append(("not_editable", None, None, legacy))
                elif status in ("not_array", "array"):
                    if not isinstance(name, str) or name not in names:
                        raise _FailureError(NOT_ALLOWED)
                    if status == "not_array":
                        out.append(("not_array", name, None, legacy))
                    else:
                        try:
                            value = npy_load(next(arrays))
                        except (StopIteration, ValueError) as exc:
                            raise _FailureError(NOT_ALLOWED) from exc
                        out.append(("array", name, value, None))
                else:
                    raise _FailureError(NOT_ALLOWED)
            return out
        fixed = {
            "no_edit": program.NO_EDIT,
            "row_not_in_support": program.ROW_NOT_IN_SUPPORT,
            "score_rows_outside": program.SCORE_ROWS_OUTSIDE,
            "not_mapping": program.NOT_A_MAPPING,
            "fitting_refused": program.FITTING_REFUSED,
        }
        if code in fixed:
            raise program.ProgramError(fixed[str(code)])
        if code == "raised":
            kind = header.get("kind")
            if not isinstance(kind, str) or kind not in known_kinds():
                raise _FailureError(NOT_ALLOWED)
            log = header.get("log")
            if isinstance(log, str):
                program.LOG_SINK[0](log[: program.LOGGED_MESSAGE_CHARS + 200])
            raise program.ProgramError(program.PROGRAM_RAISED.format(kind=kind), kind=kind)
        # ``legacy``: a run recorded before 2026-11-28 (a replay, which has no editor).
        message = header.get("message")
        if data_free or not isinstance(message, str):
            raise _FailureError(NOT_ALLOWED)
        raise program.ProgramError(message[:2000])
