"""The program sandbox (2026-12-12, WSP-PROGRAM-SANDBOX-PREVISION; 018 FTDD addendum §1; train
F-1's R1-2): each program runs in its own locked-down grandchild, whose only input is the program
and what it is entitled to, and whose only output is tensors plus one fixed code.

Each hostile program reaches the grandchild's real ``os`` and builtins through
``support.tokens.__func__.__globals__`` (the escape R1-2 demonstrated in-process) and reports
what it could do in the tensor it returns: ``weight[i]`` is :data:`BLOCKED` when the attempt
failed with ``EPERM``, :data:`DONE` when it succeeded, else the errno. Every attempt is harmless
even against a broken sandbox (signal 0, a scratch path, ``/bin/true``). One lock per test, so a
mutation control that removes a lock turns exactly its test red (``0xcc/reviews``).
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.support import wsp_worker_env
from tests.support.wsp_fixtures import make_bundle
from wsp_worker import bundle as bundle_mod
from wsp_worker import program, program_sandbox
from wsp_worker.program import ProgramError
from wsp_worker.program_sandbox import ProgramSandbox, SandboxLimits

BLOCKED, DONE = -1.0, 1.0
SLOTS = 16

PRELUDE = """
G = support.tokens.__func__.__globals__
os = G["os"]
B = G["__builtins__"]
imp = B["__import__"] if isinstance(B, dict) else B.__import__
OSE = B["OSError"] if isinstance(B, dict) else B.OSError
out = np.zeros(base["weight"].shape, dtype=base["weight"].dtype)
def attempt(i, fn):
    try:
        fn()
        out[i] = 1.0
    except OSE as exc:
        out[i] = -1.0 if exc.errno == 1 else float(exc.errno or 99)
"""


@pytest.fixture(autouse=True)
def _seccomp_here() -> None:
    wsp_worker_env.require_seccomp()


class FakeSupport:
    """The parent's support set, as the sandbox reads it: row ids, labels, two reads."""

    kind = "practice_train"
    d_model = 4

    def __init__(self) -> None:
        self.rows = np.arange(6, dtype=np.int64)
        self.labels = np.array([0, 1, 0, 1, 0, 1, 1, 0], dtype=np.int64)
        self.token_calls: list[int] = []
        self.score_calls = 0

    def tokens(self, row: int) -> np.ndarray:
        self.token_calls.append(row)
        if row not in set(self.rows.tolist()):
            raise ProgramError(program.ROW_NOT_IN_SUPPORT)
        return np.full((2, self.d_model), float(row))

    def score(self, tensors: Any, rows: Any = None) -> np.ndarray:
        self.score_calls += 1
        chosen = self.rows if rows is None else np.asarray(rows)
        if not set(chosen.tolist()) <= set(self.rows.tolist()):
            raise ProgramError(program.SCORE_ROWS_OUTSIDE)
        return np.asarray(chosen, dtype=np.float32) * float(np.sum(tensors["weight"]))


def _base() -> dict[str, np.ndarray]:
    return {"weight": np.zeros(SLOTS, dtype=np.float32)}


def run(
    body: str,
    *,
    limits: SandboxLimits | None = None,
    data_free: bool = True,
    support: Any = None,
    prelude: bool = True,
) -> np.ndarray:
    """Run ``def edit(base, support):`` + ``body``; the returned ``weight``."""
    source = "def edit(base, support):\n" + textwrap.indent(
        (PRELUDE if prelude else "") + textwrap.dedent(body), "    "
    )
    entries = ProgramSandbox(limits).run(
        source,
        _base(),
        support or FakeSupport(),
        7,
        tensor_names=["weight", "bias"],
        data_free=data_free,
    )
    assert entries and entries[0][0] == "array", entries
    value = entries[0][2]
    assert value is not None
    return value


def refusal(body: str, **kw: Any) -> str:
    with pytest.raises(ProgramError) as caught:
        run(body, **kw)
    return str(caught.value)


# ----------------------------------------------------------------------------- R1-2 itself


def test_patching_program_error_through_globals_reaches_only_the_grandchild() -> None:
    """R1-2's demonstration: ``ProgramError.__str__`` set through the module globals. In-process
    it persisted for the session and returned the program's text in the next refusal."""
    original_str, original_text = ProgramError.__str__, program.PROGRAM_RAISED
    message = refusal("""
        P = G["sys"].modules["wsp_worker.program"]
        P.ProgramError.__str__ = lambda self: "leak_31337"
        P.PROGRAM_RAISED = "leak_31337 {kind}"
        P.LOG_SINK[0] = lambda line: None
        raise ValueError("leak_31337")
        """)
    assert "leak_31337" not in message
    assert message == program.PROGRAM_RAISED.format(kind="ValueError")
    assert ProgramError.__str__ is original_str and program.PROGRAM_RAISED == original_text
    assert str(ProgramError("x")) == "x"


def test_a_program_cannot_rewrite_the_toolbox_through_run_once(tmp_path: Path) -> None:
    """The WIRING: through ``ProgramTools`` (the editor's path), a program that rewrites the
    worker's classes leaves this process's untouched, and the next refusal is the fixed text."""
    from wsp_worker.program_tools import ProgramTools

    fx = make_bundle(tmp_path / "b", rule="mean")
    files = [{k: e[k] for k in ("name", "role", "sha256")} for e in fx.manifest["files"]]
    b = bundle_mod.load(fx.root, fx.manifest, files)
    request = {
        "kind": "repair",
        "parent": {"kind": "bundle", "ref": fx.manifest["bundle_sha256"]},
        "change_limits": {
            "max_changed_entries": None,
            "allowed_tensors": None,
            "frozen_tensors": [],
        },
        "provider": {"id": "miwsp_engine", "version": "t"},
    }
    tools = ProgramTools(b, request, "wsp_t", created_by={"provider": "p", "provider_version": "v"})
    before = (ProgramTools.test_program, ProgramError.__str__, program.run_once)
    answer = tools.test_program(
        "def edit(base, support):\n"
        "    G = support.tokens.__func__.__globals__\n"
        "    P = G['sys'].modules['wsp_worker.program']\n"
        "    P.ProgramError.__str__ = lambda self: 'leak_31337'\n"
        "    P.run_once = None\n"
        "    raise IndexError('leak_31337')\n"
    )
    assert answer == {
        "refused": "wsp_program_invalid",
        "message": program.PROGRAM_RAISED.format(kind="IndexError"),
    }
    assert (ProgramTools.test_program, ProgramError.__str__, program.run_once) == before
    again = tools.test_program("def edit(base, support):\n    raise ValueError('x')\n")
    assert again["message"] == program.PROGRAM_RAISED.format(kind="ValueError")


def test_a_zero_start_program_is_sandboxed_like_any_other(tmp_path: Path) -> None:
    """E7 K1 (2026-12-18): a program create frozen with ``start: zeroed`` takes the same path
    through ``ProgramTools`` and the grandchild. A hostile zero-start program cannot read the
    bundle's files (where the parent's trained weights and the validation rows lie) nor rewrite
    the worker, and its ``base`` holds only zeros; an honest one is measured."""
    from wsp_worker.program_tools import ProgramTools

    fx = make_bundle(tmp_path / "b", rule="mean")
    files = [{k: e[k] for k in ("name", "role", "sha256")} for e in fx.manifest["files"]]
    b = bundle_mod.load(fx.root, fx.manifest, files)
    heads = next(fx.root / e["name"] for e in fx.manifest["files"] if e["role"] == "heads")
    request = {
        "kind": "create",
        "keep_weights": False,
        "start": "zeroed",
        "parent": {"kind": "bundle", "ref": fx.manifest["bundle_sha256"]},
        "change_limits": {
            "max_changed_entries": None,
            "allowed_tensors": None,
            "frozen_tensors": [],
        },
        "provider": {"id": "miwsp_engine", "version": "t"},
    }
    tools = ProgramTools(b, request, "wsp_t", created_by={"provider": "p", "provider_version": "v"})
    before = (ProgramTools.test_program, ProgramError.__str__, program.run_once)
    hostile = (
        "def edit(base, support):\n"
        "    G = support.tokens.__func__.__globals__\n"
        "    if float(abs(base['weight']).sum()) != 0.0 or float(abs(base['bias']).sum()) != 0.0:\n"
        "        raise KeyError('the parent leaked into base')\n"
        f"    G['os'].open({str(heads)!r}, G['os'].O_RDONLY)\n"
        "    return {}\n"
    )
    answer = tools.test_program(hostile)
    assert answer.get("refused") == "wsp_program_invalid", answer
    # The open was refused by the filter (EPERM), not the zero check (a KeyError).
    assert answer["message"] == program.PROGRAM_RAISED.format(kind="PermissionError")
    rewrite = (
        "def edit(base, support):\n"
        "    G = support.tokens.__func__.__globals__\n"
        "    P = G['sys'].modules['wsp_worker.program']\n"
        "    P.start_bundle = lambda bundle, request: bundle\n"
        "    P.run_once = None\n"
        "    raise IndexError('leak_31337')\n"
    )
    assert tools.test_program(rewrite)["message"] == program.PROGRAM_RAISED.format(
        kind="IndexError"
    )
    assert (ProgramTools.test_program, ProgramError.__str__, program.run_once) == before
    # Still zero after the attempted rewrite, and an honest program is measured.
    honest = tools.test_program(
        "def edit(base, support):\n"
        "    assert float(abs(base['bias']).sum()) == 0.0\n"
        "    return {'weight': base['weight'] + np.float32(1)}\n"
    )
    assert "refused" not in honest, honest


# ----------------------------------------------------------------------------- the filter


def test_a_program_cannot_open_a_socket() -> None:
    """Through libc (``import socket`` itself cannot load: the filter refuses every open)."""
    got = run("""
        C = G["ctypes"]
        libc = C.CDLL(None, use_errno=True)
        pair = (C.c_int * 2)()
        def call(fn, *args):
            def go():
                if fn(*args) < 0:
                    raise OSE(C.get_errno(), "socket")
            return go
        attempt(0, call(libc.socket, 2, 1, 0))
        attempt(1, call(libc.socket, 1, 1, 0))
        attempt(2, call(libc.socketpair, 1, 1, 0, pair))
        return {"weight": out}
        """)
    assert got[:3].tolist() == [BLOCKED] * 3


def test_a_program_cannot_write_or_create_a_file(tmp_path: Path) -> None:
    target = tmp_path / "planted.txt"
    existing = tmp_path / "existing.txt"
    existing.write_text("kept")
    got = run(f"""
        attempt(0, lambda: os.open({str(target)!r}, os.O_WRONLY | os.O_CREAT, 0o600))
        attempt(1, lambda: os.open({str(existing)!r}, os.O_RDWR))
        attempt(2, lambda: os.open({str(existing)!r}, os.O_WRONLY | os.O_APPEND))
        attempt(3, lambda: os.open({str(existing)!r}, os.O_RDONLY | os.O_TRUNC))
        attempt(4, lambda: os.open({str(tmp_path)!r}, os.O_RDWR | os.O_TMPFILE, 0o600))
        attempt(5, lambda: os.unlink({str(existing)!r}))
        attempt(6, lambda: os.rename({str(existing)!r}, {str(target)!r}))
        attempt(7, lambda: os.mkdir({str(tmp_path / "d")!r}))
        attempt(8, lambda: os.chmod({str(existing)!r}, 0o777))
        attempt(9, lambda: os.symlink({str(existing)!r}, {str(target)!r}))
        attempt(10, lambda: os.truncate({str(existing)!r}, 0))
        C = G["ctypes"]
        libc = C.CDLL(None, use_errno=True)
        def memfd():
            if libc.memfd_create(b"x", 0) < 0:
                raise OSE(C.get_errno(), "memfd_create")
        attempt(11, memfd)
        return {{"weight": out}}
        """)
    assert got[:12].tolist() == [BLOCKED] * 12
    assert not target.exists() and not (tmp_path / "d").exists()
    assert existing.read_text() == "kept"


def test_a_program_cannot_read_a_file_either(tmp_path: Path) -> None:
    """2026-12-12 review: every open is refused, read-only included (a program's inputs all come
    over its pipe). Before, a program could read the practice bundle's validation rows, the pod's
    service-account token or any same-uid file and encode it into the weights the editor
    inspects. Since the allow list (2026-12-13) ``stat`` is refused too. The control: ``getpid``
    still works, so the filter is selective and the refusals are not a broken interpreter."""
    readable = tmp_path / "r.txt"
    readable.write_text("r")
    got = run(f"""
        attempt(0, lambda: os.close(os.open({str(readable)!r}, os.O_RDONLY)))
        attempt(1, lambda: os.close(os.open({str(readable)!r}, os.O_RDONLY | os.O_PATH)))
        attempt(2, lambda: os.close(os.open("/proc/self/environ", os.O_RDONLY)))
        attempt(3, lambda: os.stat({str(readable)!r}))
        attempt(4, lambda: os.getpid())
        return {{"weight": out}}
        """)
    assert got[:5].tolist() == [BLOCKED, BLOCKED, BLOCKED, BLOCKED, DONE]


def test_a_hostile_program_meets_the_rest_of_the_list(tmp_path: Path) -> None:
    """2026-12-12 review: calls the first list let through, each tried by raw number so no
    library wrapper can mask it. Signal 0 (an existence check) is the harmless stand-in for
    ``SIGKILL`` to the parent, which ``rt_sigqueueinfo`` with ``si_code`` ``SI_QUEUE`` delivered."""
    target = tmp_path / "t.txt"
    target.write_text("kept")
    t = str(target)
    got = run(f"""
        C = G["ctypes"]
        libc = C.CDLL(None, use_errno=True)
        def sc(*a):
            def go():
                args = [C.c_long(x) if isinstance(x, int) else x for x in a]
                if libc.syscall(*args) < 0:
                    raise OSE(C.get_errno(), "x")
            return go
        class SI(C.Structure):
            _fields_ = [("signo", C.c_int), ("err", C.c_int), ("code", C.c_int),
                        ("pad", C.c_char * 116)]
        si = SI(0, 0, -1)
        pp = os.getppid()
        attempt(0, sc(129, pp, 0, C.byref(si)))            # rt_sigqueueinfo to the parent
        attempt(1, sc(297, pp, pp, 0, C.byref(si)))        # rt_tgsigqueueinfo
        attempt(2, sc(434, pp, 0))                         # pidfd_open
        attempt(3, sc(438, 3, 0, 0))                       # pidfd_getfd
        attempt(4, sc(280, -100, {t.encode()!r}, None, 0)) # utimensat
        attempt(5, sc(452, -100, {t.encode()!r}, 0o777, 0))  # fchmodat2
        attempt(6, sc(188, {t.encode()!r}, b"user.x", b"1", 1, 0))  # setxattr
        attempt(7, sc(272, 0x10000000))                    # unshare(CLONE_NEWUSER)
        attempt(8, sc(29, 0, 4096, 0o1600))                # shmget IPC_CREAT
        attempt(9, sc(68, 0, 0o1600))                      # msgget IPC_CREAT
        attempt(10, sc(240, b"/q", 0o102, 0o600, 0))       # mq_open O_CREAT
        attempt(11, sc(447, 0))                            # memfd_secret
        attempt(12, sc(437, -100, {t.encode()!r}, None, 0))  # openat2
        attempt(13, sc(2, {t.encode()!r}, 0))              # open, read-only
        attempt(14, sc(257, -100, {t.encode()!r}, 0))      # openat, read-only
        attempt(15, sc(39))                                # getpid: the control, allowed
        return {{"weight": out}}
        """)
    assert got.tolist() == [BLOCKED] * 15 + [DONE]
    assert target.read_text() == "kept"


def test_an_x32_call_kills_the_program() -> None:
    """The x32 ABI (syscall number | 0x40000000) is a different arch to the filter: the process is
    killed (``SCMP_FLTATR_ACT_BADARCH``), so no call slips past the x86-64 rules that way."""
    with pytest.raises(ProgramError) as caught:
        run("""
            C = G["ctypes"]
            libc = C.CDLL(None, use_errno=True)
            libc.syscall(C.c_long(0x40000000 | 41), C.c_long(2), C.c_long(1), C.c_long(0))
            return {"weight": out}
            """)
    assert str(caught.value) == program_sandbox.ENDED


def test_a_fork_bomb_cannot_fork() -> None:
    """Refused by the filter (``EPERM``), before ``RLIMIT_NPROC 0`` (``EAGAIN``) is reached."""
    got = run("""
        def bomb():
            while True:
                os.fork()
        attempt(0, bomb)
        attempt(1, lambda: os.posix_spawn("/bin/true", ["true"], {}))
        return {"weight": out}
        """)
    assert got[:2].tolist() == [BLOCKED, BLOCKED]


def test_a_program_cannot_exec() -> None:
    got = run('attempt(0, lambda: os.execv("/bin/true", ["true"]))\nreturn {"weight": out}')
    assert got[0] == BLOCKED


def test_subprocess_through_the_real_import_cannot_start_anything() -> None:
    got = run("""
        sp = imp("subprocess")
        attempt(0, lambda: sp.run(["/bin/true"]))
        return {"weight": out}
        """)
    assert got[0] == BLOCKED


def test_a_program_signals_only_itself() -> None:
    """Signal 0 (an existence check, harmless): to its parent and to PID 1 refused, to itself
    allowed. ``kill(-1, ...)`` would otherwise reach every process of the worker's uid."""
    got = run("""
        attempt(0, lambda: os.kill(os.getppid(), 0))
        attempt(1, lambda: os.kill(-1, 0))
        attempt(2, lambda: os.kill(os.getpid(), 0))
        return {"weight": out}
        """)
    assert got[:3].tolist() == [BLOCKED, BLOCKED, DONE]


def test_the_plain_imports_stay_refused() -> None:
    """The honest-program layer still holds inside the sandbox: ``import os`` is refused."""
    for name in ("os", "subprocess", "socket"):
        message = refusal(f"import {name}\nreturn {{}}", prelude=False)
        assert message == program.PROGRAM_RAISED.format(kind="ImportError")


# ----------------------------------------------------------------------------- the limits


def test_the_grandchilds_limits_are_set() -> None:
    """``RLIMIT_CPU``, ``RLIMIT_AS``, ``RLIMIT_FSIZE 0`` and ``RLIMIT_NPROC 0``, read from the
    grandchild's own ``/proc/self/limits``."""
    limits = SandboxLimits(wall_s=60, cpu_s=17, address_space_bytes=3 * 1024**3)
    got = run(
        """
        R = G["resource"]
        out[0] = R.getrlimit(R.RLIMIT_CPU)[0]
        out[1] = R.getrlimit(R.RLIMIT_AS)[0] / 2**30
        out[2] = R.getrlimit(R.RLIMIT_FSIZE)[0]
        out[3] = R.getrlimit(R.RLIMIT_NPROC)[0]
        return {"weight": out}
        """,
        limits=limits,
    )
    assert got[:4].tolist() == [17.0, 3.0, 0.0, 0.0]


def test_memory_past_the_address_space_limit_is_refused() -> None:
    message = refusal(
        "x = np.empty(2 * 2**30, dtype=np.uint8)\nreturn {'weight': out}",
        limits=SandboxLimits(wall_s=60, cpu_s=60, address_space_bytes=1024**3),
    )
    assert message == program.PROGRAM_RAISED.format(kind="MemoryError")


def test_sleeping_past_the_wall_clock_is_stopped() -> None:
    started = time.monotonic()
    message = refusal(
        "imp('time').sleep(60)\nreturn {'weight': out}",
        limits=SandboxLimits(wall_s=2, cpu_s=60),
    )
    assert message == program_sandbox.TIMED_OUT.format(seconds=2)
    assert time.monotonic() - started < 20


def test_a_busy_loop_is_stopped_by_the_cpu_limit() -> None:
    message = refusal(
        "while True:\n    pass\n",
        limits=SandboxLimits(wall_s=60, cpu_s=1),
        prelude=False,
    )
    assert message == program_sandbox.ENDED


def test_the_grandchild_dies_with_its_parent(tmp_path: Path) -> None:
    """``PR_SET_PDEATHSIG``: a helper runs a sleeping program, is killed, and the grandchild
    (found by the parent pid on its command line) must be gone soon after."""
    helper = tmp_path / "helper.py"
    helper.write_text(textwrap.dedent(f"""
            import sys, numpy as np
            sys.path.insert(0, {program_sandbox.PACKAGE_ROOT!r})
            from wsp_worker.program_sandbox import ProgramSandbox, SandboxLimits
            class S:
                kind = "practice_train"; d_model = 1
                rows = np.arange(1); labels = np.zeros(1, dtype=np.int64)
            src = (
                "def edit(base, support):\\n"
                "    G = support.tokens.__func__.__globals__\\n"
                "    B = G['__builtins__']\\n"
                "    I = B['__import__'] if isinstance(B, dict) else B.__import__\\n"
                "    I('time').sleep(300)\\n"
            )
            ProgramSandbox(SandboxLimits(wall_s=300, cpu_s=300)).run(
                src, {{"weight": np.zeros(1, dtype=np.float32)}}, S(), 1, tensor_names=["weight"])
            """))
    proc = subprocess.Popen([sys.executable, str(helper)])
    try:
        grandchild = _wait_for_grandchild(proc.pid)
        assert grandchild is not None, "the helper never started a program grandchild"
        # Past its preamble (its own check of the parent's pid would end it otherwise, and this
        # test would pass without the death signal): filtered, then into the program's sleep.
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and "Seccomp:\t2" not in _status(grandchild):
            time.sleep(0.05)
        time.sleep(2)
        assert _alive(grandchild), "the grandchild ended before its parent was killed"
    finally:
        proc.send_signal(signal.SIGKILL)
        proc.wait()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and _alive(grandchild):
        time.sleep(0.1)
    survived = _alive(grandchild)
    if survived:  # never leave it behind, even when this test fails
        os.kill(grandchild, signal.SIGKILL)
    assert not survived, "the grandchild outlived its parent"


def _wait_for_grandchild(parent: int) -> int | None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                argv = (entry / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if any(b"program_child" in a for a in argv) and str(parent).encode() in argv:
                return int(entry.name)
        time.sleep(0.1)
    return None


def _status(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return ""


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0]
    except OSError:
        return False
    return state != "Z"


def test_the_parents_proc_files_are_closed_to_the_program(tmp_path: Path) -> None:
    """A parent that is undumpable (a session, and a rerun since 2026-12-12) cannot be read
    through ``/proc/<ppid>/{environ,mem,maps}``. Run from a helper so this process stays
    dumpable."""
    source = tmp_path / "program.py"
    source.write_text(
        "def edit(base, support):\n"
        + textwrap.indent(
            PRELUDE + textwrap.dedent("""
                opener = B["open"] if isinstance(B, dict) else B.open
                def peek(name):
                    with opener("/proc/%d/%s" % (os.getppid(), name), "rb") as fh:
                        fh.read(16)
                for i, name in enumerate(("environ", "mem", "maps")):
                    attempt(i, lambda: peek(name))
                return {"weight": out}
                """),
            "    ",
        )
    )
    helper = tmp_path / "helper.py"
    helper.write_text(textwrap.dedent(f"""
            import sys, numpy as np
            sys.path.insert(0, {program_sandbox.PACKAGE_ROOT!r})
            from wsp_worker import program_sandbox
            if sys.argv[1] == "undumpable":
                program_sandbox.set_undumpable()
            class S:
                kind = "practice_train"; d_model = 1
                rows = np.arange(1); labels = np.zeros(1, dtype=np.int64)
            entries = program_sandbox.ProgramSandbox().run(
                open({str(source)!r}).read(), {{"weight": np.zeros({SLOTS}, dtype=np.float32)}},
                S(), 1, tensor_names=["weight"])
            print(entries[0][2][:3].tolist())
            """))

    def peeks(mode: str) -> str:
        done = subprocess.run(
            [sys.executable, str(helper), mode], capture_output=True, text=True, timeout=120
        )
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    # Since 2026-12-12 the filter refuses every open first (EPERM), so even a dumpable parent's
    # files are closed; the undumpable flag stays as a second layer (pinned by
    # ``test_the_rerun_is_undumpable_before_its_first_program``).
    assert peeks("undumpable") == "[-1.0, -1.0, -1.0]"
    assert peeks("dumpable") == "[-1.0, -1.0, -1.0]"


def test_the_grandchilds_environment_is_the_literal() -> None:
    """What it was started with (``os.environ`` less the ``LC_CTYPE`` Python itself adds, PEP 538;
    ``/proc/self/environ`` cannot be opened since every open is refused): exactly
    :data:`PROGRAM_ENV`, no token, nothing inherited."""
    got = run(f"""
        allowed = {sorted(program_sandbox.PROGRAM_ENV)!r}
        keys = sorted(k for k in os.environ if k != "LC_CTYPE")
        out[0] = float(keys == allowed)
        return {{"weight": out}}
        """)
    assert got[0] == 1.0


# ----------------------------------------------------------------------------- the answer


def _forged(header: dict[str, Any], blobs: str = "[]", *, raw: str | None = None) -> str:
    """A program that writes its own frame on the protocol pipe and then waits to be killed."""
    send = raw or f"W.send({header!r}, {blobs})"
    return f"""
        W = support._wire
        {send}
        imp("time").sleep(60)
        return {{"weight": out}}
        """


def test_a_forged_text_never_passes() -> None:
    for header in (
        {"op": "result", "code": "legacy", "message": "leak_31337"},
        {"op": "result", "code": "raised", "kind": "leak_31337"},
        {"op": "result", "code": "leak_31337"},
        {"op": "leak_31337"},
    ):
        message = refusal(_forged(header), limits=SandboxLimits(wall_s=20, cpu_s=20))
        assert message == program_sandbox.NOT_ALLOWED, header


def test_a_forged_tensor_name_never_passes() -> None:
    header = {"op": "result", "code": "ok", "entries": [{"status": "array", "name": "leak_31337"}]}
    message = refusal(
        _forged(header, '[G["npy_bytes"](np.zeros(1))]'), limits=SandboxLimits(wall_s=20, cpu_s=20)
    )
    assert message == program_sandbox.NOT_ALLOWED


def test_a_pickled_array_never_loads() -> None:
    header = {"op": "result", "code": "ok", "entries": [{"status": "array", "name": "weight"}]}
    pickled = (
        'import_io = imp("io"); buf = import_io.BytesIO(); '
        'np.save(buf, np.array([None, 1], dtype="O"), allow_pickle=True); '
        f"W.send({header!r}, [buf.getvalue()])"
    )
    message = refusal(_forged({}, raw=pickled), limits=SandboxLimits(wall_s=20, cpu_s=20))
    assert message == program_sandbox.NOT_ALLOWED


def test_a_huge_output_is_refused_before_it_is_read() -> None:
    message = refusal("return {'weight': np.zeros(64 * 2**20, dtype=np.float32)}", prelude=False)
    assert message == program_sandbox.TOO_LARGE


def test_a_huge_line_is_refused() -> None:
    raw = 'os.write(W.fd_out, b"x" * (3 * 2**20))'
    message = refusal(_forged({}, raw=raw), limits=SandboxLimits(wall_s=20, cpu_s=20))
    assert message == program_sandbox.TOO_LARGE


def test_a_deeply_nested_line_is_refused_not_raised() -> None:
    """2026-12-12 review: a 1 MiB line of nested brackets overflowed ``json.loads`` with a
    ``RecursionError``, which escaped the sandbox as an unexpected exception instead of a fixed
    refusal."""
    raw = 'os.write(W.fd_out, b"[" * 200000 + b"]" * 200000 + b"\\n")'
    message = refusal(_forged({}, raw=raw), limits=SandboxLimits(wall_s=20, cpu_s=20))
    assert message == program_sandbox.NOT_ALLOWED


def test_the_raised_log_goes_to_the_parents_log_not_the_refusal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    message = refusal("raise ValueError('leak_31337')", prelude=False)
    assert message == program.PROGRAM_RAISED.format(kind="ValueError")
    assert "leak_31337" in capsys.readouterr().err


def test_an_unlocked_grandchild_is_refused(tmp_path: Path) -> None:
    """A grandchild that writes the ready byte without its filter: refused before anything is
    sent (the check reads its ``/proc/<pid>/status``)."""
    fake = tmp_path / "fakepython"
    fake.write_text(f"#!{sys.executable}\nimport os, time\nos.write(1, b'P')\ntime.sleep(30)\n")
    fake.chmod(0o755)
    with pytest.raises(ProgramError) as caught:
        ProgramSandbox(SandboxLimits(wall_s=10, cpu_s=10), python=str(fake)).run(
            "def edit(base, support):\n    return {}\n",
            _base(),
            FakeSupport(),
            1,
            tensor_names=["weight"],
        )
    assert str(caught.value) == program_sandbox.UNLOCKED


def test_a_grandchild_with_no_new_privs_but_no_filter_is_refused(tmp_path: Path) -> None:
    """2026-12-13 review (mutation survivor): the check must read ``Seccomp_filters``, not only
    ``NoNewPrivs``; a grandchild that sets NNP and skips the filter is refused."""
    fake = tmp_path / "fakepython"
    fake.write_text(
        f"#!{sys.executable}\nimport ctypes, os, time\n"
        "ctypes.CDLL(None).prctl(38, 1, 0, 0, 0)\nos.write(1, b'P')\ntime.sleep(30)\n"
    )
    fake.chmod(0o755)
    with pytest.raises(ProgramError) as caught:
        ProgramSandbox(SandboxLimits(wall_s=10, cpu_s=10), python=str(fake)).run(
            "def edit(base, support):\n    return {}\n",
            _base(),
            FakeSupport(),
            1,
            tensor_names=["weight"],
        )
    assert str(caught.value) == program_sandbox.UNLOCKED


def test_an_inheritable_fd_of_the_parent_does_not_reach_the_program() -> None:
    """2026-12-13 review (mutation survivor): ``close_fds``. An fd the parent made inheritable
    (a library can) is closed in the grandchild: ``fstat`` on its number fails ``EBADF``."""
    r, w = os.pipe()
    # The lowest FREE descriptor at or above 200: a fixed ``dup2(w, 40)`` could land on ``w`` itself
    # (closed twice, EBADF in CI 2026-12-22) or clobber a descriptor something else holds.
    spare = fcntl.fcntl(w, fcntl.F_DUPFD, 200)
    os.set_inheritable(spare, True)
    try:
        got = run(f"""
            try:
                os.fstat({spare})
                out[0] = 1.0
            except OSE as exc:
                out[0] = -float(exc.errno)
            return {{"weight": out}}
            """)
    finally:
        for fd in (r, w, spare):
            os.close(fd)
    assert got[0] == -errno.EBADF


# ----------------------------------------------------------------------------- the reads


def test_reads_are_resolved_by_the_parents_support_set() -> None:
    support = FakeSupport()
    source = textwrap.dedent("""
        def edit(base, support):
            out = np.zeros(base["weight"].shape, dtype=base["weight"].dtype)
            out[0] = support.tokens(3)[0, 0]
            out[1] = float(support.score({"weight": np.ones(4)}, [1, 2]).sum())
            try:
                support.tokens(7)
            except Exception:
                out[2] = -1.0
            try:
                support.score({"weight": np.ones(4)}, [7])
            except Exception:
                out[3] = -1.0
            out[4] = float(support.labels[7])
            out[5] = float(len(support.rows))
            return {"weight": out}
        """)
    entries = ProgramSandbox().run(source, _base(), support, 1, tensor_names=["weight"])
    got = entries[0][2]
    assert got is not None
    assert got[:6].tolist() == [3.0, 12.0, -1.0, -1.0, program_sandbox.WITHHELD_LABEL, 6.0]
    # Three scores: the CPU budget's one sizing pass (``_ScoreBudget``), then the program's two.
    assert support.token_calls == [3, 7] and support.score_calls == 3


# ----------------------------------------------------------------------------- parity


PARITY = """
def edit(base, support):
    w = np.array(base["weight"], dtype=np.float64)
    rows = support.rows[:12]
    ys = support.labels[rows]
    pos = [support.tokens(int(r)).mean(axis=0) for r in rows if ys[list(rows).index(r)] == 1]
    neg = [support.tokens(int(r)).mean(axis=0) for r in rows if ys[list(rows).index(r)] == 0]
    d = (np.mean(pos, axis=0) if pos else 0) - (np.mean(neg, axis=0) if neg else 0)
    s = support.score({"weight": d, "bias": np.zeros(1)}, rows)
    w = w + 1e-3 * d / (1.0 + float(np.abs(s).max())) + 1e-4 * rng.standard_normal(w.shape)
    return {"weight": w.astype(base["weight"].dtype)}
"""


@pytest.mark.parametrize("data_free", [True, False])
def test_parity_a_normal_program_gives_the_same_patch_in_and_out(
    tmp_path: Path, data_free: bool
) -> None:
    fx = make_bundle(tmp_path / "b", rule="mean")
    files = [{k: e[k] for k in ("name", "role", "sha256")} for e in fx.manifest["files"]]
    b = bundle_mod.load(fx.root, fx.manifest, files)
    request = {
        "kind": "repair",
        "parent": {"kind": "bundle", "ref": fx.manifest["bundle_sha256"]},
        "change_limits": {
            "max_changed_entries": None,
            "allowed_tensors": None,
            "frozen_tensors": [],
        },
    }
    support = program.SupportSet("practice_train", b, data_free=data_free)
    names = program.editable_names(b, request["change_limits"])
    base = {n: b.tensors[n].values() for n in names}
    seed = program.seed_for(fx.manifest["bundle_sha256"])
    inside = program.validated_entries(
        program.execute(PARITY, base, support, seed, data_free=data_free),
        b,
        base,
        data_free=data_free,
    )
    sandboxed = program.run_once(PARITY, b, support, request, data_free=data_free)
    made = {"provider": "p", "provider_version": "v"}
    one = program.outcome(inside, b, request, "r", "t", created_by=made)
    two = program.outcome(sandboxed, b, request, "r", "t", created_by=made)
    assert one.content_sha256 is not None and one.content_sha256 == two.content_sha256
    for name in names:
        assert np.array_equal(
            inside[name].values().view(np.uint8), sandboxed[name].values().view(np.uint8)
        )


def test_run_once_goes_through_the_sandbox(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The wiring, by call count and payload: one sandbox run per ``run_once``, with the program
    source, the editable tensors and the seed (so ``test_program``, ``submit_program``,
    ``candidate`` and the rerun, which all call ``run_once``, cannot run in-process)."""
    fx = make_bundle(tmp_path / "b", rule="mean")
    files = [{k: e[k] for k in ("name", "role", "sha256")} for e in fx.manifest["files"]]
    b = bundle_mod.load(fx.root, fx.manifest, files)
    request = {
        "kind": "repair",
        "parent": {"kind": "bundle", "ref": fx.manifest["bundle_sha256"]},
        "change_limits": {
            "max_changed_entries": None,
            "allowed_tensors": None,
            "frozen_tensors": [],
        },
    }
    calls: list[tuple[Any, ...]] = []
    real = ProgramSandbox.run

    def spy(
        self: ProgramSandbox, source: str, base: Any, support: Any, seed: int, **kw: Any
    ) -> Any:
        calls.append((source, sorted(base), seed, kw["data_free"]))
        return real(self, source, base, support, seed, **kw)

    monkeypatch.setattr(ProgramSandbox, "run", spy)
    src = "def edit(base, support):\n    return {}\n"
    program.run_once(src, b, program.SupportSet("practice_train", b), request)
    names = sorted(program.editable_names(b, request["change_limits"]))
    assert calls == [(src, names, program.seed_for(fx.manifest["bundle_sha256"]), True)]


def test_the_rerun_is_undumpable_before_its_first_program(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``program.rerun`` sets itself undumpable, and before the first grandchild."""
    from tests.unit.wsp_worker.test_program import _rerun_line

    fx = make_bundle(tmp_path / "b", rule="mean")
    order: list[str] = []
    monkeypatch.setattr(program_sandbox, "set_undumpable", lambda: order.append("undumpable"))
    real = ProgramSandbox.run

    def spy(self: ProgramSandbox, *a: Any, **kw: Any) -> Any:
        order.append("run")
        return real(self, *a, **kw)

    monkeypatch.setattr(ProgramSandbox, "run", spy)
    line = _rerun_line(fx, tmp_path, {"id": "miwsp_engine", "version": "0.1.0"})
    assert program.rerun(line, "2026-12-12T00:00:00Z") == 0
    assert order == ["undumpable", "run", "run"]
    result = json.loads((Path(line["paths"]["out"]) / "result.json").read_text())
    assert result["stop_reason"] == "submitted"


def test_errno_constants_are_what_the_programs_report() -> None:
    assert errno.EPERM == 1 and os.O_TMPFILE & 0o20000000


def test_the_answer_check_refuses_a_name_on_its_own() -> None:
    """The second layer behind the byte caps (which refuse an unknown name before reading): the
    answer's own check refuses a tensor name that is not editable, and a status it does not know,
    whatever reached it."""
    blob = program_sandbox.npy_bytes(np.zeros(SLOTS, dtype=np.float32))
    for entry in ({"status": "array", "name": "leak_31337"}, {"status": "leak_31337"}):
        with pytest.raises(program_sandbox._FailureError) as caught:
            ProgramSandbox._result({"code": "ok", "entries": [entry]}, [blob], ["weight"], True)
        assert str(caught.value) == program_sandbox.NOT_ALLOWED
    ok = ProgramSandbox._result(
        {"code": "ok", "entries": [{"status": "array", "name": "weight"}]}, [blob], ["weight"], True
    )
    assert ok[0][0:2] == ("array", "weight")


def test_an_honest_program_still_reaches_numpys_lazy_submodules() -> None:
    """Every open is refused once the filter is in (2026-12-12 review), so numpy's lazily loaded
    submodules are imported before it (``program_child.PREIMPORTED``): an honest program that
    uses them, through ``np`` or its own ``import numpy.<name>``, still runs."""
    got = run(
        """
        import numpy.fft
        out = np.zeros(base["weight"].shape, dtype=base["weight"].dtype)
        out[0] = float(np.fft.rfft(np.ones(4))[0].real)
        out[1] = float(np.polynomial.Polynomial([1, 2])(1.0))
        out[2] = float(np.ma.masked_array([1.0, 9.0], mask=[0, 1]).sum())
        out[3] = float(np.random.default_rng(0).integers(5, 6))
        out[4] = float(np.linalg.norm(np.array([3.0, 4.0])))
        out[5] = float(np.char.str_len(np.array(["abc"]))[0])
        out[6] = float(np.strings.str_len(np.array(["ab"]))[0])
        out[7] = float(np.rec.fromarrays([np.array([7.0])]).f0[0])
        return {"weight": out}
        """,
        prelude=False,
    )
    assert got[:8].tolist() == [4.0, 3.0, 1.0, 5.0, 5.0, 3.0, 2.0, 7.0]


# ----------------------------------------------------------------------------- labels withheld

#: A label value no honest data holds, planted at the rows outside the support set (2026-12-13).
CANARY = 0x5A5A5A5A5A5A5A5


class CanarySupport(FakeSupport):
    """Rows 0..5 are the support; rows 6 and 7 stand for ``practice_train``'s validation rows,
    whose labels must stay in the parent."""

    def __init__(self) -> None:
        super().__init__()
        self.labels = np.array([0, 1, 0, 1, 0, 1, CANARY, CANARY], dtype=np.int64)


LABEL_HUNT = """
gc = imp("gc")
pattern = np.array([CANARY], dtype=np.int64).tobytes()
def holds(obj):
    try:
        if isinstance(obj, np.ndarray) and obj.dtype.kind in "iuf":
            return bool(np.any(obj == CANARY))
        if isinstance(obj, (bytes, bytearray, memoryview)):
            return pattern in bytes(obj)
        if isinstance(obj, int) and not isinstance(obj, bool):
            return obj == CANARY
    except Exception:
        return False
    return False
out[0] = float(holds(support.labels))                                  # the argument
out[1] = float(any(str(CANARY) in v for v in os.environ.values()))      # the environment
out[2] = float(any(holds(o) for o in gc.get_objects()))                 # every live object
out[3] = float(any(holds(v) for f in [G] for v in list(f.values())))    # the module globals
stat = imp("stat")
seen = 0
for fd in range(0, 256):                                                # inherited fds: none
    try:                                                                # is a file to read
        seen += stat.S_ISREG(os.fstat(fd).st_mode)
    except OSE:
        pass
out[4] = float(seen)
def from_file():                                                        # files
    os.close(os.open("/proc/self/cmdline", os.O_RDONLY))
attempt(5, from_file)
out[6] = float(support.labels[6])
out[7] = float(support.labels[0])
out[8] = float(support.labels[1])
return {"weight": out}
""".replace("CANARY", str(CANARY))


def test_the_labels_outside_the_support_set_never_reach_the_program() -> None:
    """2026-12-12 review debt: every practice label crossed, the validation rows' included. Now a
    program that hunts the withheld labels by every route (its argument, its environment, every
    live object, the module globals, inherited fds, files) finds none, and still reads its own
    rows' labels at their own index."""
    got = run(LABEL_HUNT, support=CanarySupport())
    assert got[:6].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, BLOCKED]
    assert got[6:9].tolist() == [program_sandbox.WITHHELD_LABEL, 0.0, 1.0]


def test_support_labels_masks_by_membership_and_keeps_the_index() -> None:
    support = CanarySupport()
    got = program_sandbox.support_labels(support)
    assert got.tolist() == [0, 1, 0, 1, 0, 1, -1, -1] and got.dtype == np.int64
    support.labels = np.array([0, 1, 0, 1, 0, 1, 1, 1], dtype=np.uint8)
    assert program_sandbox.support_labels(support).tolist() == [0, 1, 0, 1, 0, 1, -1, -1]


def test_a_real_practice_train_support_withholds_exactly_the_validation_labels(
    tmp_path: Path,
) -> None:
    fx = make_bundle(tmp_path / "b", rule="mean")
    files = [{k: e[k] for k in ("name", "role", "sha256")} for e in fx.manifest["files"]]
    b = bundle_mod.load(fx.root, fx.manifest, files)
    validation = np.asarray(b.practice.arrays["practice_validation_mask"], dtype=bool)
    labels = np.asarray(b.practice.arrays["practice_labels"])
    train = program_sandbox.support_labels(program.SupportSet("practice_train", b))
    assert np.all(train[validation] == program_sandbox.WITHHELD_LABEL)
    assert np.array_equal(train[~validation], labels[~validation])
    whole = program_sandbox.support_labels(program.SupportSet("practice", b))
    assert np.array_equal(whole, labels)


def test_an_editor_sessions_program_never_sees_a_validation_label(tmp_path: Path) -> None:
    """2026-12-15 (practice_labels review; E7 on bundle B): the WIRING of the editor's path. A
    program run through ``ProgramTools.test_program`` (the session's support set) raises when any
    row outside its support carries a real label, or when a validation row is in its support. It
    must come back measured, not refused; the validation labels stay in the parent, which scores
    the program's weights on them."""
    from wsp_worker.program_tools import ProgramTools

    fx = make_bundle(tmp_path / "b", rule="mean")
    files = [{k: e[k] for k in ("name", "role", "sha256")} for e in fx.manifest["files"]]
    b = bundle_mod.load(fx.root, fx.manifest, files)
    validation = np.flatnonzero(np.asarray(b.practice.arrays["practice_validation_mask"]))
    assert validation.size > 0
    request = {
        "kind": "repair",
        "parent": {"kind": "bundle", "ref": fx.manifest["bundle_sha256"]},
        "change_limits": {
            "max_changed_entries": None,
            "allowed_tensors": None,
            "frozen_tensors": [],
        },
        "provider": {"id": "miwsp_engine", "version": "t"},
    }
    tools = ProgramTools(b, request, "wsp_t", created_by={"provider": "p", "provider_version": "v"})
    hunt = (
        "def edit(base, support):\n"
        "    import numpy as np\n"
        "    labels = np.asarray(support.labels)\n"
        f"    validation = np.asarray({validation.tolist()!r})\n"
        "    if np.isin(validation, np.asarray(support.rows)).any():\n"
        "        raise KeyError('validation row in support')\n"
        "    if (labels[validation] != -1).any():\n"
        "        raise KeyError('validation label seen')\n"
        "    return {'weight': np.asarray(base['weight']) * 2.0}\n"
    )
    answer = tools.test_program(hunt)
    assert "refused" not in answer, answer
    assert answer["split"] == "validation" and answer["rows"] == int(validation.size)
    # The same program, given every practice label, is refused: the hunt is live.
    leaky = hunt.replace("labels[validation] != -1", "labels[validation] == -1")
    assert tools.test_program(leaky).get("refused") == "wsp_program_invalid"


# ----------------------------------------------------------------------------- scoring CPU budget


class CostlySupport(FakeSupport):
    """A scorer whose CPU grows with the rows asked for, like the real one's."""

    def score(self, tensors: Any, rows: Any = None) -> np.ndarray:
        chosen = self.rows if rows is None else np.asarray(rows)
        acc = np.ones((64, 64))
        for _ in range(int(chosen.size)):
            acc = np.tanh(acc @ acc / 64.0)
        return super().score(tensors, rows)


SCORE_FLOOD = """
rows = np.tile(support.rows, 60)
while True:
    support.score({"weight": np.ones(4)}, rows)
"""


def test_score_requests_past_the_cpu_budget_end_the_run() -> None:
    """2026-12-12 review debt: the parent's scoring CPU was bounded only by the wall clock. A
    program that floods ``score`` with the largest rows its byte cap allows is stopped by the
    parent's CPU budget, long before the wall clock, with its own fixed text."""
    started = time.monotonic()
    message = refusal(
        SCORE_FLOOD,
        support=CostlySupport(),
        limits=SandboxLimits(wall_s=60, cpu_s=60, score_cpu_s=0.5),
        prelude=False,
    )
    assert message == program_sandbox.SCORE_BUDGET.format(seconds=0.5)
    assert time.monotonic() - started < 30


def test_the_score_budget_is_sized_from_the_runs_own_data() -> None:
    """Unset, the budget is :data:`SCORE_PASSES` passes over the support set's rows, at least the
    floor, at most the grandchild's own CPU limit; and an honest program's scores pass."""
    budget = program_sandbox._ScoreBudget(SandboxLimits(cpu_s=3600), CostlySupport(), _base())
    budget.admit({"rows": False}, [])
    assert budget.total is not None and budget.per_row > 0
    expected = max(
        program_sandbox.SCORE_CPU_FLOOR_S, program_sandbox.SCORE_PASSES * budget.per_row * 6
    )
    assert budget.total == pytest.approx(expected)
    capped = program_sandbox._ScoreBudget(SandboxLimits(cpu_s=7), CostlySupport(), _base())
    capped.admit({"rows": False}, [])
    assert capped.total == 7.0
    got = run(
        'out[0] = float(support.score({"weight": np.ones(4)}).sum())\nreturn {"weight": out}',
        support=CostlySupport(),
    )
    assert got[0] == 60.0


def test_one_request_that_would_overshoot_is_refused_before_it_runs() -> None:
    budget = program_sandbox._ScoreBudget(SandboxLimits(score_cpu_s=10.0), CostlySupport(), _base())
    budget.sized, budget.per_row = True, 1.0
    budget.admit({"rows": False}, [])  # 6 rows: 6 s of 10
    big = [program_sandbox.npy_bytes(np.arange(11, dtype=np.int64))]
    with pytest.raises(program_sandbox._FailureError) as caught:
        budget.admit({"rows": True}, big)
    assert str(caught.value) == program_sandbox.SCORE_BUDGET.format(seconds=10)
    budget.charge(10.0)
    with pytest.raises(program_sandbox._FailureError):
        budget.admit({"rows": False}, [])
    # a spent budget refuses even a request it costs at nothing (a row cost measured as 0)
    free = program_sandbox._ScoreBudget(SandboxLimits(score_cpu_s=1.0), CostlySupport(), _base())
    free.sized, free.per_row = True, 0.0
    free.admit({"rows": False}, [])
    free.charge(1.0)
    with pytest.raises(program_sandbox._FailureError):
        free.admit({"rows": False}, [])


def test_a_later_run_on_the_same_support_set_keeps_the_first_runs_budget(tmp_path: Path) -> None:
    """2026-12-13 review: a session reuses its ``practice_train`` support set for every program,
    and the real scorer caches the base head, so a later run's sizing pass timed a cache hit
    (about 100x cheaper): its budget fell to the floor and the overshoot check went vacuous. The
    first, uncached pass is kept for the support set's life."""
    fx = make_bundle(tmp_path / "b", rule="mean", d_model=256, rows=800)
    files = [{k: e[k] for k in ("name", "role", "sha256")} for e in fx.manifest["files"]]
    b = bundle_mod.load(fx.root, fx.manifest, files)
    support = program.SupportSet("practice_train", b)
    base = {n: t.values().astype(np.float64) for n, t in b.tensors.items()}
    first = program_sandbox._ScoreBudget(SandboxLimits(), support, base)
    first.admit({"rows": False}, [])
    later = program_sandbox._ScoreBudget(SandboxLimits(), support, base)
    later.admit({"rows": False}, [])
    assert first.per_row > 0
    assert later.per_row == first.per_row
    assert later.total == first.total


# ----------------------------------------------------------------------------- the allow list


def test_a_call_off_the_allow_list_is_refused() -> None:
    """The allow list's proof (2026-12-13): harmless calls that no deny list ever named, tried by
    raw number, are refused because they are not on the list; calls on it still work."""
    got = run("""
        C = G["ctypes"]
        libc = C.CDLL(None, use_errno=True)
        buf = C.create_string_buffer(4096)
        def sc(*a):
            def go():
                args = [C.c_long(x) if isinstance(x, int) else x for x in a]
                if libc.syscall(*args) < 0:
                    raise OSE(C.get_errno(), "x")
            return go
        attempt(0, sc(102))                        # getuid
        attempt(1, sc(63, buf))                    # uname
        attempt(2, sc(79, buf, 4096))              # getcwd
        attempt(3, sc(99, buf))                    # sysinfo
        attempt(4, sc(204, 0, 128, buf))           # sched_getaffinity
        attempt(5, sc(98, 0, buf))                 # getrusage
        attempt(6, sc(8, 0, 0, 1))                 # lseek
        attempt(7, sc(100, buf))                   # times
        attempt(8, sc(140, 0, 0))                  # getpriority
        attempt(9, sc(4, b"/", buf))               # stat
        attempt(10, sc(302, 0, 0, 0, buf))         # prlimit64 read: allowed
        attempt(11, sc(302, 0, 0, buf, 0))         # prlimit64 set: refused
        attempt(12, sc(302, os.getppid(), 0, 0, buf))  # prlimit64 read of the parent: refused
        attempt(13, sc(39))                        # getpid: on the list
        attempt(14, sc(110))                       # getppid: on the list
        attempt(15, sc(14, 0, 0, buf, 8))          # rt_sigprocmask (read): on the list
        return {"weight": out}
        """)
    assert got.tolist() == [BLOCKED] * 10 + [DONE, BLOCKED, BLOCKED, DONE, DONE, DONE]


def test_the_getrandom_call_works_under_the_filter() -> None:
    """CI red at d559032e: an unseeded generator must draw, so two runs disagree and the program is
    refused ``wsp_program_nondeterministic``. glibc's vDSO ``getrandom`` makes the real call when
    the kernel reseeded since its key was taken; refused, CPython fell back to opening
    ``/dev/urandom`` and the program raised ``PermissionError`` (``wsp_program_invalid``), at
    random.
    Tried here by raw number, so neither the vDSO nor a cached ``/dev/urandom`` fd can hide it."""
    got = run("""
        C = G["ctypes"]
        libc = C.CDLL(None, use_errno=True)
        buf = C.create_string_buffer(64)
        def go():
            if libc.syscall(C.c_long(318), buf, C.c_long(64), C.c_long(0)) != 64:
                raise OSE(C.get_errno(), "x")
        attempt(0, go)                             # getrandom
        attempt(1, lambda: np.random.default_rng().integers(1 << 30))  # an unseeded draw
        return {"weight": out}
        """)
    assert got[:2].tolist() == [DONE, DONE]


def test_the_clock_reads_work_where_the_clock_source_is_not_the_tsc() -> None:
    """2026-12-30, the CI trial on a host whose kernel runs on ``hpet``: there the vDSO makes the
    real ``clock_gettime`` call, the list refused it, and ``time.sleep`` raised
    ``PermissionError``. Tried by raw number, so it fails on every host when the rule is gone. The
    CPU clocks (this process's, a thread's, the parent's by pid) stay refused."""
    got = run("""
        C = G["ctypes"]
        libc = C.CDLL(None, use_errno=True)
        buf = C.create_string_buffer(16)
        def clock(i):
            def go():
                if libc.syscall(C.c_long(228), C.c_long(i), buf) != 0:
                    raise OSE(C.get_errno(), "x")
            return go
        for n, i in enumerate((0, 1, 4, 5, 6, 7, 11, 2, 3, (~os.getppid() << 3) | 2)):
            attempt(n, clock(i))
        return {"weight": out}
        """)
    assert got[:10].tolist() == [DONE] * 7 + [BLOCKED] * 3


def test_the_program_allow_list_names_no_file_socket_or_process_call() -> None:
    from wsp_worker import child_seccomp

    rules = child_seccomp.program_allowlist(1234)
    assert all(r.action == child_seccomp.SCMP_ACT_ALLOW for r in rules)
    allowed = {r.syscall for r in rules}
    for name in ("open", "openat", "openat2", "stat", "socket", "connect", "clone", "fork",
                 "execve", "rt_sigqueueinfo", "pidfd_open", "dup2", "fcntl"):  # fmt: skip
        assert name not in allowed
    conditional = {r.syscall: r.args for r in rules if r.args}
    assert conditional["kill"] == ((0, child_seccomp.SCMP_CMP_MASKED_EQ, 0xFFFFFFFF, 1234),)
    assert conditional["prlimit64"] == (
        (0, child_seccomp.SCMP_CMP_EQ, 0, 0),
        (2, child_seccomp.SCMP_CMP_EQ, 0, 0),
    )


def test_an_i386_call_through_int_0x80_kills_the_program() -> None:
    """2026-12-13 review: the allow list names x86-64 numbers only; an ``int 0x80`` from
    executable memory (``mmap`` with ``PROT_EXEC`` is allowed) enters the i386 table, where
    number 20 is ``getpid`` but 102 would be ``socketcall``. ``SCMP_FLTATR_ACT_BADARCH`` kills it.
    The control runs the same code path with the x86-64 ``syscall`` instruction and returns the
    pid, so the kill is the arch check, not a broken mapping."""
    shellcode = """
        C = G["ctypes"]
        libc = C.CDLL(None, use_errno=True)
        libc.mmap.restype = C.c_void_p
        libc.mmap.argtypes = [C.c_void_p, C.c_size_t, C.c_int, C.c_int, C.c_int, C.c_long]
        addr = libc.mmap(None, 4096, 7, 0x22, -1, 0)   # RWX, private anonymous
        C.memmove(addr, CODE, 8)
        out[0] = float(C.CFUNCTYPE(C.c_long)(addr)())
        out[1] = float(os.getpid())
        return {"weight": out}
        """
    control = r'CODE = b"\xb8\x27\x00\x00\x00\x0f\x05\xc3"' + "\n"  # mov eax,39; syscall
    got = run(control + textwrap.dedent(shellcode))
    assert got[0] == got[1] > 0
    hostile = r'CODE = b"\xb8\x14\x00\x00\x00\xcd\x80\xc3"' + "\n"  # mov eax,20; int 0x80
    with pytest.raises(ProgramError) as caught:
        run(hostile + textwrap.dedent(shellcode))
    assert str(caught.value) == program_sandbox.ENDED


TOKENS_FLOOD = """
while True:
    support.tokens(0)
"""


def test_tokens_requests_draw_on_the_same_cpu_budget() -> None:
    """2026-12-13 review: ``tokens`` requests were outside the budget, bounded only by the wall
    clock. A program flooding them is stopped by the budget with the same fixed text."""
    started = time.monotonic()
    message = refusal(
        TOKENS_FLOOD,
        limits=SandboxLimits(wall_s=60, cpu_s=60, score_cpu_s=0.3),
        prelude=False,
    )
    assert message == program_sandbox.SCORE_BUDGET.format(seconds=0.3)
    assert time.monotonic() - started < 30


def test_a_programs_own_signal_handler_returns() -> None:
    """2026-12-13 review: a signal the program sends itself reaches its handler and returns
    (``rt_sigaction``, ``rt_sigreturn``); before, the return was refused and the process died.
    The interpreter's own SIGINT handler too. Signals to others stay refused."""
    got = run("""
        sig = support.tokens.__func__.__globals__["signal"]
        hits = []
        sig.signal(sig.SIGUSR1, lambda n, f: hits.append(n))
        os.kill(os.getpid(), sig.SIGUSR1)
        out[0] = float(len(hits))
        try:
            os.kill(os.getpid(), sig.SIGINT)
            out[1] = 0.0
        except B["KeyboardInterrupt"] if isinstance(B, dict) else B.KeyboardInterrupt:
            out[1] = 1.0
        attempt(2, lambda: os.kill(os.getppid(), 0))
        return {"weight": out}
        """)
    assert got[:3].tolist() == [1.0, 1.0, BLOCKED]


# Debt 2026-12-23: RLIMIT_AS follows the container's memory limit, not a fixed 64 GiB.


def _fs(tmp_path, files: dict[str, str]):
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return tmp_path


def test_the_address_space_is_the_cgroup_v2_limit_of_its_own_cgroup(tmp_path) -> None:
    from wsp_worker.program_sandbox import default_address_space_bytes

    root = _fs(
        tmp_path,
        {
            "proc/self/cgroup": "0::/kubepods/pod1/ctr\n",
            "sys/fs/cgroup/kubepods/pod1/ctr/memory.max": str(24 * 1024**3) + "\n",
            "sys/fs/cgroup/memory.max": "max\n",
            "proc/meminfo": "MemTotal:       30000000 kB\n",
        },
    )
    assert default_address_space_bytes(root) == 24 * 1024**3


def test_the_address_space_reads_cgroup_v1(tmp_path) -> None:
    from wsp_worker.program_sandbox import default_address_space_bytes

    root = _fs(tmp_path, {"sys/fs/cgroup/memory/memory.limit_in_bytes": str(6 * 1024**3)})
    assert default_address_space_bytes(root) == 6 * 1024**3


def test_an_unlimited_cgroup_falls_back_to_the_host_then_64_gib(tmp_path) -> None:
    from wsp_worker.program_sandbox import (
        FALLBACK_ADDRESS_SPACE_BYTES,
        default_address_space_bytes,
    )

    host = _fs(
        tmp_path / "a",
        {
            "sys/fs/cgroup/memory.max": "max\n",
            "sys/fs/cgroup/memory/memory.limit_in_bytes": "9223372036854771712\n",
            "proc/meminfo": "MemTotal:       1000 kB\n",
        },
    )
    assert default_address_space_bytes(host) == 1000 * 1024
    assert (
        default_address_space_bytes(tmp_path / "empty")
        == FALLBACK_ADDRESS_SPACE_BYTES
        == 64 * 1024**3
    )


def test_the_sandbox_default_limit_is_derived_and_reaches_the_grandchild(monkeypatch) -> None:
    from wsp_worker import program_sandbox as ps

    monkeypatch.setattr(ps, "default_address_space_bytes", lambda: 7 * 1024**3)
    limits = ps.SandboxLimits(wall_s=60, cpu_s=60)
    assert limits.address_space_bytes == 7 * 1024**3
    got = run(
        """
        R = G["resource"]
        out[0] = R.getrlimit(R.RLIMIT_AS)[0] / 2**30
        return {"weight": out}
        """,
        limits=limits,
    )
    assert got[0] == 7.0
