"""The worker's restatement of the intake's admission parent is the intake's (2026-12-28).

``wsp_worker.admission`` cannot import ``wsp`` (FTDD §6.1's fence), so it restates
``wsp.lineage.starts_zeroed``; a drift would warn an editor against the wrong parent.
"""

from __future__ import annotations

import itertools
from typing import Any

from wsp.lineage import starts_zeroed
from wsp_worker import admission


def test_starts_zeroed_is_the_intakes_on_every_combination() -> None:
    kinds = ("repair", "create", "inspect", None)
    keeps = (None, False, True)
    modes = ("session", "program", None)
    starts = ("zeroed", "bundle", None)
    for kind, keep, mode, start in itertools.product(kinds, keeps, modes, starts):
        request: dict[str, Any] = {
            k: v
            for k, v in {"kind": kind, "keep_weights": keep, "mode": mode, "start": start}.items()
            if v is not None
        }
        assert admission.starts_zeroed(request) == starts_zeroed(request), request
