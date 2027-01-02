"""A running run's transcript, read from its worker (gap 8, E7 review, 2026-12-18).

``GET /wsp/runs/{id}/transcript`` served nothing until the intake stored the transcript, so an
operator could not follow a live run or check its header (the construct-text version). While a
run is ``running`` on a worker, the route now reads the worker's ``GET /transcript``: the lines
the session has written so far. The answer says ``in_progress: true`` and carries no sha256 (the
bytes are not final). The worker is untrusted: its answer must name this run and the boot the
run holds, and the last line is dropped while it has no newline (the child is writing it).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from wsp import scheduling
from wsp.dispatch import WorkerUnreachableError
from wsp.models import WspRun
from wsp.settings import WSPSettings

#: The statuses a worker is writing the run's transcript in.
LIVE_STATUSES = ("running",)


class TranscriptWorker(Protocol):
    def transcript(self) -> tuple[str, str, bytes, int]: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class Live:
    """What the worker served: the complete lines, or why nothing could be read."""

    data: bytes | None
    unavailable: str | None
    #: The worker's transcript is longer than the bytes one live read carries (its first
    #: ``supervisor.LIVE_TRANSCRIPT_MAX_BYTES``); the rest is served once the run ends.
    truncated: bool = False


def _default_worker(url: str) -> TranscriptWorker:
    from wsp.worker_client import HttpWorker

    return HttpWorker(url)


def applies(row: WspRun) -> bool:
    return row.transcript_sha256 is None and row.status in LIVE_STATUSES


def complete_lines(data: bytes) -> bytes:
    """``data`` up to its last newline: a line still being written is not served."""
    end = data.rfind(b"\n")
    return b"" if end < 0 else data[: end + 1]


def read(
    row: WspRun,
    settings: WSPSettings,
    worker_for: Callable[[str], TranscriptWorker] | None = None,
) -> Live:
    urls = scheduling.worker_urls(settings)
    index = 0 if row.worker_index is None else int(row.worker_index)  # null before 019: 0
    if not 0 <= index < len(urls):
        return Live(None, "the run holds no worker this backend can reach")
    worker = (worker_for or _default_worker)(urls[index])
    try:
        run_id, boot_id, data, whole = worker.transcript()
    except WorkerUnreachableError as exc:
        if _refused(exc):
            # Review 2026-12-18: the worker refused the child's file (symlink, hard link, over
            # its cap); said as such, never served as an empty transcript.
            return Live(None, f"the worker refused the transcript ({exc})"[:300])
        return Live(None, f"the worker did not answer ({exc})"[:300])
    finally:
        worker.close()
    if run_id != row.run_id or boot_id != row.boot_id:
        return Live(None, "the worker is not running this run")
    return Live(complete_lines(data), None, truncated=whole > len(data))


def _refused(exc: Exception) -> bool:
    from wsp.worker_client import TranscriptRefusedError

    return isinstance(exc, TranscriptRefusedError)


def answer_fields(live: Live) -> dict[str, Any]:
    return {
        "in_progress": True,
        "live_unavailable": live.unavailable,
        "truncated": live.truncated,
    }
