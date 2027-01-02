"""The program grandchild's main (2026-12-12, WSP-PROGRAM-SANDBOX-PREVISION; 018 FTDD addendum §1).

Started by :class:`wsp_worker.program_sandbox.ProgramSandbox` as
``python -I -B -c BOOT <parent pid> <cpu seconds> <address-space bytes>``. Its first acts, after
its own imports and **before it reads anything**:

1. restore a fresh interpreter's signal dispositions;
2. ``PR_SET_PDEATHSIG`` SIGKILL, then check its parent is still the one that started it;
3. ``RLIMIT_CPU``, ``RLIMIT_AS``, ``RLIMIT_FSIZE 0``, ``RLIMIT_NPROC 0``;
4. move the protocol pipes off fds 0 and 1 (a program's ``print`` reaches ``/dev/null``);
5. load the program allow list (:func:`wsp_worker.child_seccomp.install_program`) as one stacked
   layer; a failure exits :data:`EXIT_FILTER_FAILED` with no ready byte. Steps 3 and 4 come first
   since 2026-12-13, so the allow list needs neither ``setrlimit`` nor fd duplication;
6. write the ready byte ``P``.

Then: one ``init`` frame (the program, its seed, the editable tensors, the support set's rows and
labels), the program's run through :func:`wsp_worker.program.execute` with a :class:`RemoteSupport`
whose two reads go to the parent, and one ``result`` frame. This process is untrusted: the parent
checks everything it says.
"""

from __future__ import annotations

import ctypes
import json
import os
import resource
import signal
import sys
from collections.abc import Mapping
from typing import Any

import numpy as np

from wsp_worker import child_seccomp, program, spec
from wsp_worker.program_sandbox import READY_BYTE, npy_bytes, npy_load
from wsp_worker.scoring import HEAD_TENSORS

EXIT_FILTER_FAILED = 71
EXIT_PARENT_GONE = 72
PR_SET_PDEATHSIG = 1


class _Wire:
    def __init__(self, fd_in: int, fd_out: int) -> None:
        self.fd_in, self.fd_out = fd_in, fd_out
        self.pending = b""

    def _read_exact(self, n: int) -> bytes:
        while len(self.pending) < n:
            chunk = os.read(self.fd_in, max(1 << 16, n - len(self.pending)))
            if not chunk:
                os._exit(0)
            self.pending += chunk
        out, self.pending = self.pending[:n], self.pending[n:]
        return out

    def receive(self) -> tuple[dict[str, Any], list[bytes]]:
        while b"\n" not in self.pending:
            chunk = os.read(self.fd_in, 1 << 16)
            if not chunk:
                os._exit(0)
            self.pending += chunk
        line, self.pending = self.pending.split(b"\n", 1)
        header = json.loads(line)
        return header, [self._read_exact(int(n)) for n in header.get("blobs", [])]

    def send(self, header: Mapping[str, Any], blobs: list[bytes] | None = None) -> None:
        blobs = blobs or []
        body = dict(header)
        body["blobs"] = [len(b) for b in blobs]
        view = memoryview((json.dumps(body) + "\n").encode() + b"".join(blobs))
        while view:
            view = view[os.write(self.fd_out, view) :]


def _read_only(array: np.ndarray) -> np.ndarray:
    out = np.array(array, copy=True)
    out.flags.writeable = False
    return out


#: Builtin and numpy exception classes by the names ``program`` records them under, so a scorer
#: refusal the parent names reaches the program as the class it had in-process.
_KIND_CLASSES = {name: cls for cls, name in program._KNOWN_EXCEPTION_KINDS}


class RemoteSupport:
    """``SupportSet``'s surface for a program: ``kind``, ``rows``, ``labels``, ``d_model``,
    ``tokens(row)`` and ``score(tensors, rows)``; the two reads are answered by the parent's own
    support set, which checks membership."""

    def __init__(
        self, wire: _Wire, kind: str, rows: np.ndarray, labels: np.ndarray, d_model: int,
        tensor_names: list[str], data_free: bool,
    ) -> None:  # fmt: skip
        self._wire = wire
        self.kind = kind
        self.rows = _read_only(rows)
        self.labels = _read_only(labels)
        self.d_model = d_model
        self.data_free = data_free
        self._names = [n for n in tensor_names if n in HEAD_TENSORS]

    def tokens(self, row: int) -> np.ndarray:
        self._wire.send({"op": "tokens", "row": int(row)})
        reply, blobs = self._wire.receive()
        if not reply.get("ok"):
            raise program.ProgramError(
                program.ROW_NOT_IN_SUPPORT if self.data_free else str(reply.get("message", ""))
            )
        return npy_load(blobs[0])

    def score(self, tensors: Mapping[str, np.ndarray], rows: Any = None) -> np.ndarray:
        chosen = None if rows is None else np.asarray(rows, dtype=np.int64)
        given = dict(tensors)
        names = [n for n in self._names if n in given]
        blobs = [npy_bytes(np.asarray(given[n], dtype=np.float64)) for n in names]
        if chosen is not None:
            blobs.append(npy_bytes(chosen))
        self._wire.send({"op": "score", "names": names, "rows": chosen is not None}, blobs)
        reply, got = self._wire.receive()
        if reply.get("ok"):
            return npy_load(got[0])
        if reply.get("code") == "score_rows_outside":
            raise program.ProgramError(program.SCORE_ROWS_OUTSIDE)
        cls = _KIND_CLASSES.get(str(reply.get("kind")), ValueError)
        raise cls(str(reply.get("message", "the scorer refused these tensors")))


#: numpy's lazily loaded submodules, imported BEFORE the filter: a program may ``import numpy.fft``
#: and use ``np.random``, but once the filter is in no file can be opened (2026-12-12 review).
PREIMPORTED = (
    "numpy.fft", "numpy.random", "numpy.polynomial", "numpy.ma",
    "numpy.strings", "numpy.char", "numpy.rec", "numpy.linalg", "numpy.lib",
)  # fmt: skip


def _preamble(parent: int, cpu_s: int, address_space: int) -> tuple[int, int]:
    import importlib

    for name in PREIMPORTED:
        importlib.import_module(name)
    spec.restore_fresh_dispositions()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
        os._exit(EXIT_PARENT_GONE)
    null = os.open(os.devnull, os.O_RDONLY)  # before the filter: it refuses every open
    try:  # before the limits: finding the library may start a helper process
        library = child_seccomp._library()
    except child_seccomp.SeccompUnavailableError:
        os._exit(EXIT_FILTER_FAILED)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 5))
    resource.setrlimit(resource.RLIMIT_AS, (address_space, address_space))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    proto_in, proto_out = os.dup(0), os.dup(1)
    os.dup2(null, 0)
    os.dup2(null, 1)
    os.close(null)
    try:
        child_seccomp.install_program(os.getpid(), library)
    except child_seccomp.SeccompUnavailableError:
        os._exit(EXIT_FILTER_FAILED)
    os.write(proto_out, READY_BYTE)
    return proto_in, proto_out


#: ``program.execute``'s fixed texts -> the result codes the parent maps back.
_FIXED_CODES = {
    program.NO_EDIT: "no_edit",
    program.ROW_NOT_IN_SUPPORT: "row_not_in_support",
    program.SCORE_ROWS_OUTSIDE: "score_rows_outside",
    program.NOT_A_MAPPING: "not_mapping",
    program.FITTING_REFUSED: "fitting_refused",
}


def run(wire: _Wire) -> None:
    init, blobs = wire.receive()
    names = [str(n) for n in init["names"]]
    source = blobs[0].decode("utf-8")
    base = {
        n: _read_only(npy_load(b)) for n, b in zip(names, blobs[1 : 1 + len(names)], strict=True)
    }
    rows, labels = npy_load(blobs[1 + len(names)]), npy_load(blobs[2 + len(names)])
    data_free = bool(init["data_free"])
    support = RemoteSupport(
        wire, str(init["kind"]), rows, labels, int(init["d_model"]),
        [str(n) for n in init["tensor_names"]], data_free,
    )  # fmt: skip
    logged: list[str] = []
    program.LOG_SINK[0] = logged.append
    try:
        fitting_mode = init.get("fitting")
        entries = program.execute(
            source,
            base,
            support,
            int(init["seed"]),
            data_free=data_free,
            fitting_mode=None if fitting_mode is None else str(fitting_mode),
        )
    except program.ProgramError as exc:
        message = str(exc)
        if message in _FIXED_CODES and exc.kind is None:
            wire.send({"op": "result", "code": _FIXED_CODES[message]})
        elif exc.kind is not None:
            wire.send(
                {"op": "result", "code": "raised", "kind": exc.kind, "log": "\n".join(logged)}
            )
        else:
            wire.send({"op": "result", "code": "legacy", "message": message[:2000]})
        return
    header_entries = []
    arrays: list[bytes] = []
    for status, name, value, legacy in entries:
        item: dict[str, Any] = {"status": status, "name": name}
        if legacy is not None:
            item["legacy"] = legacy
        header_entries.append(item)
        if status == "array" and value is not None:
            arrays.append(npy_bytes(value))
    wire.send({"op": "result", "code": "ok", "entries": header_entries}, arrays)


def main(argv: list[str]) -> None:
    parent, cpu_s, address_space = int(argv[0]), int(argv[1]), int(argv[2])
    proto_in, proto_out = _preamble(parent, cpu_s, address_space)
    try:
        run(_Wire(proto_in, proto_out))
    except BaseException:
        os._exit(70)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1:])
