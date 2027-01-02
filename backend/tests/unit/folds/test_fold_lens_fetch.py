"""D-026-F2: the lens a profile names is fetched from its Hub repo and verified by SHA-256."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from core.errors import Refusal
from training.runtypes import fold_lens

BYTES = b"lens-bytes"
GOOD = hashlib.sha256(BYTES).hexdigest()


def _pub(sha: str = GOOD, **kw: object) -> dict[str, object]:
    return {
        "repo": "org/lens",
        "revision": "abc123",
        "path_in_repo": "",
        "files": ["x_jacobian_lens.pt", "x_document.json"],
        "shipped_lens_sha256": sha,
        "local_lens_sha256": sha,
        "published_at": "2026-12-18T00:00:00Z",
        "published_by": None,
        **kw,
    }


PUBS = [_pub()]


@pytest.fixture
def lens_file(tmp_path: Path) -> Path:
    p = tmp_path / "x_jacobian_lens.pt"
    p.write_bytes(BYTES)
    return p


def _calls(lens_file: Path) -> tuple[list[fold_lens.LensLocation], object]:
    calls: list[fold_lens.LensLocation] = []

    def download(loc: fold_lens.LensLocation) -> Path:
        calls.append(loc)
        return lens_file

    return calls, download


def test_a_matching_digest_returns_the_file_and_fetches_once(lens_file: Path) -> None:
    calls, download = _calls(lens_file)
    loc = fold_lens.lens_location(PUBS, GOOD, "x")
    assert fold_lens.fetch_lens({"lens_sha256": GOOD}, loc, download=download) == lens_file  # type: ignore[arg-type]
    assert calls == [fold_lens.LensLocation("org/lens", "x_jacobian_lens.pt", "abc123")]


def test_a_mismatched_digest_refuses_by_name(lens_file: Path) -> None:
    _, download = _calls(lens_file)
    with pytest.raises(Refusal) as e:
        fold_lens.fetch_lens(
            {"lens_sha256": "b" * 64},
            fold_lens.lens_location(PUBS, GOOD, "x"),
            download=download,  # type: ignore[arg-type]
        )
    assert e.value.code == fold_lens.LENS_DIGEST_MISMATCH


@pytest.mark.parametrize(
    "profile", [{}, {"lens_sha256": None}, {"lens_sha256": ""}, {"lens_sha256": "zz"}]
)
def test_an_absent_digest_refuses_before_any_fetch(lens_file: Path, profile: dict) -> None:  # type: ignore[type-arg]
    calls, download = _calls(lens_file)
    with pytest.raises(Refusal) as e:
        fold_lens.fetch_lens(profile, fold_lens.lens_location(PUBS, GOOD, "x"), download=download)  # type: ignore[arg-type]
    assert e.value.code == fold_lens.LENS_DIGEST_MISSING
    assert calls == []


def test_a_hub_failure_refuses_by_name() -> None:
    def download(loc: fold_lens.LensLocation) -> Path:
        raise OSError("404")

    with pytest.raises(Refusal) as e:
        fold_lens.fetch_lens(
            {"lens_sha256": GOOD}, fold_lens.lens_location(PUBS, GOOD, "x"), download=download
        )
    assert e.value.code == fold_lens.LENS_FETCH_FAILED


@pytest.mark.parametrize(
    "pubs",
    [
        [],
        [_pub(sha="c" * 64)],  # published, but another lens
        [_pub(revision=None)],  # the Hub reported no commit
        [_pub(files=["x_document.json"])],  # no lens file
        [_pub(repo="")],
    ],
)
def test_no_publication_of_the_profiles_lens_refuses(pubs: list) -> None:  # type: ignore[type-arg]
    with pytest.raises(Refusal) as e:
        fold_lens.lens_location(pubs, GOOD, "x")
    assert e.value.code == fold_lens.LENS_LOCATION_UNKNOWN


def test_the_newest_publication_of_the_digest_wins_under_its_path() -> None:
    old = _pub(revision="old", published_at="2026-12-01T00:00:00Z")
    new = _pub(revision="new", path_in_repo="lenses/x")
    other = _pub(sha="c" * 64, revision="other", published_at="2027-01-01T00:00:00Z")
    loc = fold_lens.lens_location([old, other, new], GOOD, "x")
    assert loc == fold_lens.LensLocation("org/lens", "lenses/x/x_jacobian_lens.pt", "new")
