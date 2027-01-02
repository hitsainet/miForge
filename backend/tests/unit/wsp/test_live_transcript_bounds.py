"""Review 2026-12-18 of gap 8: the live transcript's bounds, on both sides.

The worker reads only the first ``limit`` bytes of the child's file and says the whole length; the
backend's client refuses an answer larger than its bound (control N6).
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from wsp import worker_client
from wsp.dispatch import WorkerUnreachableError
from wsp_worker import safe_out


def test_the_worker_reads_only_the_first_limit_bytes(tmp_path: Path) -> None:
    (tmp_path / "t.jsonl").write_bytes(b"h\n" + b"x" * 10_000)
    top = safe_out.read_top(str(tmp_path), "t.jsonl", 100)
    assert top.unsafe is None
    assert top.data == (b"h\n" + b"x" * 10_000)[:100]
    assert top.size == 10_002


def test_an_absent_file_is_empty_not_refused(tmp_path: Path) -> None:
    top = safe_out.read_top(str(tmp_path), "t.jsonl", 100)
    assert (top.data, top.size, top.unsafe) == (b"", 0, None)


def test_a_symlink_and_a_hard_link_are_refused(tmp_path: Path) -> None:
    (tmp_path / "secret").write_text("s")
    os.symlink(tmp_path / "secret", tmp_path / "t.jsonl")
    assert "symlink" in (safe_out.read_top(str(tmp_path), "t.jsonl", 100).unsafe or "")
    os.unlink(tmp_path / "t.jsonl")
    os.link(tmp_path / "secret", tmp_path / "t.jsonl")
    top = safe_out.read_top(str(tmp_path), "t.jsonl", 100)
    assert "hard link" in (top.unsafe or "") and top.data == b""


def _worker(body: bytes, status: int = 200, headers: dict[str, str] | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/transcript"
        return httpx.Response(status, content=body, headers=headers or {})

    return worker_client.HttpWorker("http://worker.test", transport=httpx.MockTransport(handler))


def test_the_client_refuses_an_answer_over_its_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """Control N6: a hostile worker cannot make the backend hold more than the bound."""
    monkeypatch.setattr(worker_client, "TRANSCRIPT_MAX_BYTES", 1000)
    worker = _worker(b"x" * 1001, headers={"X-Run-Id": "r", "X-Boot-Id": "b"})
    with pytest.raises(WorkerUnreachableError, match="larger than its bound"):
        worker.transcript()
    at = _worker(b"x" * 1000, headers={"X-Run-Id": "r", "X-Boot-Id": "b"})
    assert at.transcript() == ("r", "b", b"x" * 1000, 1000)


def test_the_client_reports_the_whole_length_and_a_refusal() -> None:
    worker = _worker(
        b"ab\n", headers={"X-Run-Id": "r", "X-Boot-Id": "b", "X-Transcript-Bytes": "9"}
    )
    assert worker.transcript() == ("r", "b", b"ab\n", 9)
    refused = _worker(
        b'{"refused": "worker_transcript_unsafe", "message": "a hard link (2 links)"}', 409
    )
    with pytest.raises(worker_client.TranscriptRefusedError, match="hard link"):
        refused.transcript()
    other = _worker(b'{"refused": "worker_no_session", "message": "x"}', 409)
    with pytest.raises(WorkerUnreachableError) as exc:
        other.transcript()
    assert not isinstance(exc.value, worker_client.TranscriptRefusedError)
