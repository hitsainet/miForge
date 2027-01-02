"""Fitting mode, its guard and the post-run scan (feature 018 A2; FR-018.28; WR-52, D34, D35 F7).

A frozen request carries ``fitting``: :data:`NO_FITTING` (miForge's default since A2) or
:data:`CLOSED_FORM_ONLY`. A request frozen before A2 has no ``fitting`` and runs unguarded, as it
ran (its replay and its reruns reproduce).

- **The guard** (:class:`Guard`, :func:`installed`): while editor code runs (a Python cell in the
  kernel grandchild, a program's ``edit`` in the program grandchild), every closed-form solver in
  :data:`SOLVERS` on ``numpy.linalg`` is replaced by a guarded wrapper. Under ``no_fitting`` a
  call raises :class:`FittingRefusedError` (``wsp_fitting_refused``); under ``closed_form_only``
  ONE call is allowed per session (per program run) and counted, and a second is refused.
- **The scan** (:func:`scan`): after the run, an AST (abstract syntax tree) pass over every Python
  cell and every program the editor ran. It flags a call to a solver or an optimiser
  (:data:`SOLVERS`, :data:`OPTIMISERS`) by its attribute or name, whatever module it came from.

**Known blind spot** (:data:`BLIND_SPOT`, also in the run page help and the howto): a solve written
out by hand in elementwise arithmetic (Gaussian elimination in loops, an iterative update over a
loss written with plain operators) calls nothing either pass can see. It is neither refused nor
flagged; a test pins that as a known limit.
"""

from __future__ import annotations

import ast
import contextlib
from collections.abc import Callable, Iterable, Iterator
from typing import Any

NO_FITTING = "no_fitting"
CLOSED_FORM_ONLY = "closed_form_only"
MODES = (NO_FITTING, CLOSED_FORM_ONLY)
#: miForge's default (D34): what ``wsp.freeze`` writes into every request frozen since A2.
DEFAULT_MODE = NO_FITTING
REFUSED_CODE = "wsp_fitting_refused"
#: ``numpy.linalg``'s closed-form solvers: guarded at run time and flagged by the scan.
SOLVERS = ("lstsq", "solve", "pinv", "inv", "tensorsolve", "tensorinv")
#: Optimiser entry points (SciPy's and their usual names): flagged by the scan only (a program
#: may import only ``math`` and ``numpy``, so none of these can run there).
OPTIMISERS = ("minimize", "least_squares", "curve_fit", "nnls", "lsq_linear", "fmin")
REFUSED_TEXT = (
    REFUSED_CODE + ": numpy.linalg.{name} is a closed-form solve, and this run's fitting mode is "
    "{mode}. {why}"
)
WHY = {
    NO_FITTING: (
        "Under no_fitting no solve may run; edit the weights from what you read and measure."
    ),
    CLOSED_FORM_ONLY: "closed_form_only allows one solve per session, and it has been used.",
}
BLIND_SPOT = (
    "The scan reads every Python cell and program for calls to numpy.linalg's solvers (lstsq, "
    "solve, pinv, inv, tensorsolve, tensorinv) and to optimisers (minimize, least_squares, "
    "curve_fit, nnls, lsq_linear, fmin). Its known blind spot: a solve written out by hand in "
    "elementwise arithmetic (Gaussian elimination in loops, or a gradient loop over a loss written "
    "with plain operators) calls none of them, so it is neither refused nor flagged."
)


class FittingRefusedError(RuntimeError):
    code = REFUSED_CODE


def mode_of(request: Any) -> str | None:
    """The frozen request's mode; ``None`` for a request frozen before A2 (unguarded)."""
    value = request.get("fitting") if hasattr(request, "get") else None
    return str(value) if value in MODES else None


class Guard:
    """Counts solves and refuses past the mode's allowance (0, or 1 under closed_form_only)."""

    def __init__(self, mode: str, solves: int = 0) -> None:
        if mode not in MODES:
            raise ValueError(f"fitting must be one of {list(MODES)}")
        self.mode = mode
        self.solves = int(solves)
        self.refused = 0

    @property
    def allowance(self) -> int:
        return 1 if self.mode == CLOSED_FORM_ONLY else 0

    def wrap(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def guarded(*args: Any, **kwargs: Any) -> Any:
            if self.solves >= self.allowance:
                self.refused += 1
                raise FittingRefusedError(
                    REFUSED_TEXT.format(name=name, mode=self.mode, why=WHY[self.mode])
                )
            self.solves += 1
            return fn(*args, **kwargs)

        guarded.__name__ = name
        guarded.__wrapped__ = fn  # type: ignore[attr-defined]
        return guarded


def _targets() -> list[Any]:
    import numpy as np

    mods = [np.linalg]
    for inner in ("_linalg", "linalg"):
        mod = getattr(np.linalg, inner, None)
        if mod is not None and hasattr(mod, "lstsq"):
            mods.append(mod)
    return mods


def _install(guard: Guard) -> list[tuple[Any, str, Any]]:
    saved: list[tuple[Any, str, Any]] = []
    for mod in _targets():
        for name in SOLVERS:
            fn = getattr(mod, name, None)
            if fn is None:
                continue
            saved.append((mod, name, fn))
            setattr(mod, name, guard.wrap(name, getattr(fn, "__wrapped__", fn)))
    return saved


@contextlib.contextmanager
def installed(guard: Guard | None) -> Iterator[None]:
    """Replace every solver on ``numpy.linalg`` (and its implementation module) by ``guard``'s
    wrapper for the duration; restore after. ``None`` installs nothing (a pre-A2 request)."""
    if guard is None:
        yield
        return
    saved: list[tuple[Any, str, Any]] = []
    try:
        saved = _install(guard)
        yield
    finally:
        for mod, name, fn in reversed(saved):
            setattr(mod, name, fn)


def install_forever(guard: Guard) -> None:
    """The kernel grandchild's form: installed for the process's life (it runs editor code only)."""
    _install(guard)


# ----------------------------------------------------------------------------- the scan

FLAGGED = frozenset(SOLVERS) | frozenset(OPTIMISERS)


def _called_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def scan_source(source: str) -> list[dict[str, Any]]:
    """Every flagged call in ``source``: ``{"call", "line"}``; unparseable source flags nothing
    (it never ran)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _called_name(node)
            if name in FLAGGED:
                found.append({"call": name, "line": int(getattr(node, "lineno", 0))})
    return sorted(found, key=lambda f: (f["line"], f["call"]))


def scan(sources: Iterable[tuple[str, str]]) -> dict[str, Any]:
    """The post-run scan over ``(where, source)`` pairs (``cell <turn>`` or ``program``)."""
    flagged: list[dict[str, Any]] = []
    count = 0
    for where, source in sources:
        count += 1
        flagged += [{"where": where, **hit} for hit in scan_source(source)]
    return {"sources": count, "flagged": flagged, "blind_spot": "elementwise_hand_written_solve"}


def summary(mode: str | None, solves: int, refused: int, scanned: dict[str, Any]) -> dict[str, Any]:
    """``result.json``'s ``fitting`` block: the mode, the solves run and refused, the scan."""
    return {"mode": mode, "solves": int(solves), "refused": int(refused), "scan": scanned}
