"""Each image's detect rule picks the image for a change to anything its Dockerfile takes (train
F-4, DETECT-MF).

``docker-images.yml``'s "Detect changed images" builds an image only when a changed path matches
that image's rule. A source the Dockerfile copies and the rule misses is a change that ships in no
image until something else happens to rebuild it: the backend's rule left out the root
``constraints.txt`` and ``alembic.ini``, and the worker's ``backend/src/wsp_gateway/allowlist.py``.

So the required paths are DERIVED, never listed here:

- the images are the full rebuild's list (the workflow's own ``ALL``), and each one's context,
  Dockerfile and target come from running "Resolve image build parameters";
- each Dockerfile's sources are read from its instructions: every ``COPY``/``ADD`` source that is
  not ``--from`` another stage, and every ``RUN --mount=type=bind`` source that is not ``from=``
  one, in the **published** stage (the build's ``target``, else the last stage) and every stage it
  builds on (``FROM <stage>``, ``COPY --from=<stage>``, ``--mount=from=<stage>``). A stage the
  published image does not build on is never published, so its own inputs must pick no image of
  theirs: the worker's ``test`` stage (pytest and the gateway's allow-list) is built by the
  private CI on every push, and a worker rebuild rolls the pod and ends in-flight WSP runs (train
  PW4 review, on train F-4's review recommendation 2.2);
- a source is relative to the build context; a glob is expanded against the tree (and taken as
  its literal name too, so a file it will match once it exists is covered); a directory is probed
  with a file at its top and one three levels down;
- the Dockerfile itself and the context's ``.dockerignore`` (which decides what the context
  holds) are inputs, and so is any file the workflow puts into a subdirectory context before the
  build ("Copy LICENSE to build context", run here to see what it copies).

Then each required path is pushed through the workflow's own detect script (``_detect``, a real
git range) and the image must be picked.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest

from tests.unit.test_worker_image_target import REPO, _detect, _outputs, _resolve, _step

GLOB = re.compile(r"[*?\[]")


def _args(word: str, rest: str) -> list[str]:
    """An instruction's arguments: its ``--flags``, then the shell form split as a shell would or
    the JSON (exec) form of ``COPY``/``ADD`` (``COPY --chown=a ["src", "dst"]``)."""
    flags: list[str] = []
    body = rest
    while body.startswith("--"):
        flag, _, body = body.partition(" ")
        flags.append(flag)
        body = body.lstrip()
    if word in {"COPY", "ADD"} and body.startswith("["):
        listed = json.loads(body)
        assert isinstance(listed, list) and all(isinstance(a, str) for a in listed), body
        return flags + listed
    return flags + shlex.split(body)


def _instructions(dockerfile: Path) -> list[tuple[str, list[str]]]:
    """``(INSTRUCTION, args)`` per instruction, as BuildKit reads it: continuation lines joined
    (a comment or an empty line inside one is skipped, not an end), the instruction word split
    from its arguments on any whitespace. A heredoc ``COPY``/``ADD`` is refused, not misread."""
    out: list[tuple[str, list[str]]] = []
    pending = ""
    for raw in dockerfile.read_text("utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            pending += line[:-1] + " "
            continue
        whole = (pending + line).strip()
        pending = ""
        word, *rest = whole.split(None, 1)
        args = _args(word.upper(), rest[0] if rest else "")
        assert word.upper() not in {"COPY", "ADD"} or not any(
            a.startswith("<<") for a in args
        ), f"{dockerfile}: a heredoc {word} is not parsed here"
        out.append((word.upper(), args))
    assert not pending, f"{dockerfile}: ends inside a continued instruction"
    return out


def _stages(dockerfile: Path) -> list[tuple[str, list[tuple[str, list[str]]]]]:
    """``(name, instructions)`` per stage, ``FROM`` first. A stage with no ``AS`` is named by its
    index, as ``--from=<n>`` names it; names compare case-blind, as BuildKit's do."""
    stages: list[tuple[str, list[tuple[str, list[str]]]]] = []
    for word, args in _instructions(dockerfile):
        if word == "FROM":
            plain = [a for a in args if not a.startswith("--")]
            name = plain[2] if len(plain) >= 3 and plain[1].upper() == "AS" else str(len(stages))
            stages.append((name.lower(), [(word, args)]))
            continue
        if not stages and word == "ARG":
            continue  # a global ARG, before the first FROM
        assert stages, f"{dockerfile}: {word} before any FROM"
        stages[-1][1].append((word, args))
    assert stages, f"{dockerfile}: no FROM"
    return stages


def _stage_refs(instructions: list[tuple[str, list[str]]]) -> set[str]:
    """The stages (or images) one stage builds on: its ``FROM``, ``COPY``/``ADD --from=`` and
    ``RUN --mount=...,from=``."""
    refs: set[str] = set()
    for word, args in instructions:
        if word == "FROM":
            refs.add(next(a for a in args if not a.startswith("--")).lower())
        for arg in args:
            if word in {"COPY", "ADD"} and arg.startswith("--from="):
                refs.add(arg[len("--from=") :].lower())
            elif word == "RUN" and arg.startswith("--mount="):
                for kv in arg[len("--mount=") :].split(","):
                    if kv.startswith("from="):
                        refs.add(kv[len("from=") :].lower())
    return refs


def _published(dockerfile: Path, target: str | None) -> list[list[tuple[str, list[str]]]]:
    """The instructions of the published stage (``target``, else the last) and of every stage it
    builds on, transitively, in file order."""
    stages = _stages(dockerfile)
    names = [name for name, _ in stages]
    start = target.lower() if target else names[-1]
    assert start in names, f"{dockerfile}: no stage {target!r} (stages {names})"
    keep = {start}
    todo = [start]
    while todo:
        refs = _stage_refs(stages[names.index(todo.pop())][1])
        for ref in refs & set(names) - keep:
            keep.add(ref)
            todo.append(ref)
    return [body for name, body in stages if name in keep]


def _sources(dockerfile: Path, target: str | None = None) -> list[str]:
    """Every context path the published stage and its ancestors read, as written (relative to
    the context)."""
    found: list[str] = []
    for word, args in [i for body in _published(dockerfile, target) for i in body]:
        if word in {"COPY", "ADD"}:
            flags = [a for a in args if a.startswith("--")]
            if any(f.startswith("--from=") for f in flags):
                continue
            plain = [a for a in args if not a.startswith("--")]
            assert len(plain) >= 2, f"{dockerfile}: {word} {args}"
            found.extend(plain[:-1])
        elif word == "RUN":
            for arg in args:
                if not arg.startswith("--mount="):
                    continue
                opts = dict(
                    kv.split("=", 1) if "=" in kv else (kv, "")
                    for kv in arg[len("--mount=") :].split(",")
                )
                # ``bind`` is the default type; ``src`` is ``source``'s other spelling.
                if opts.get("type", "bind") == "bind" and "from" not in opts:
                    found.append(opts.get("source", opts.get("src", ".")))
    return found


def _tracked() -> list[str]:
    listed = subprocess.run(
        ["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout
    return listed.splitlines()


def _copied_into_context(tmp_path: Path, context: str) -> dict[str, str]:
    """What "Copy LICENSE to build context" puts into ``context``: ``{context path: root path}``,
    found by running the step in a scratch tree that holds every root-level tracked file."""
    if context in {".", "./"}:
        return {}
    work = tmp_path / "copy-step"
    ctx = work / context
    ctx.mkdir(parents=True)
    roots = [p for p in _tracked() if "/" not in p]
    for name in roots:
        (work / name).write_text("root\n")
    script = _step("build", "Copy LICENSE to build context")["run"]
    script = script.replace("${{ steps.img.outputs.context }}", context)
    assert "${{" not in script, "the step reads an expression this test does not supply"
    r = subprocess.run(
        ["bash", "-e", "-c", script], cwd=work, capture_output=True, text=True, check=False
    )
    assert r.returncode == 0, r.stdout + r.stderr
    rel = os.path.normpath(context)
    return {f"{rel}/{p.name}": p.name for p in ctx.iterdir() if p.name in roots}


def _required(tmp_path: Path, image: str) -> tuple[dict[str, str], set[str]]:
    """The image's build parameters and the repository paths a change to which must pick it."""
    r = _resolve(tmp_path, image)
    assert r.returncode == 0, r.stdout + r.stderr
    params = _outputs(tmp_path / "out")
    context = os.path.normpath(params["context"])
    dockerfile = os.path.normpath(params["dockerfile"])
    sources = _sources(REPO / dockerfile, params.get("target") or None)
    assert sources, f"{dockerfile} takes nothing from its context: the derivation read nothing"
    tracked = _tracked()
    required = {dockerfile, os.path.normpath(f"{context}/.dockerignore")}
    for source in sources:
        path = os.path.normpath(f"{context}/{source}")
        if GLOB.search(source):
            matched = [t for t in tracked if fnmatch.fnmatchcase(t, path)]
            literal = re.sub(r"\[(.)\]", r"\1", path).replace("*", "").replace("?", "")
            required.update(matched)
            required.add(literal)
        elif source.endswith("/") or source in {".", "./"} or (REPO / path).is_dir():
            top = "" if path == "." else f"{path}/"
            required.add(f"{top}f4probe.txt")
            required.add(f"{top}f4/probe/deep.txt")
        else:
            required.add(path)
    copied = _copied_into_context(tmp_path, params["context"])
    required.update(root for ctx_path, root in copied.items() if ctx_path in required)
    return params, required


def _fresh(path: Path) -> Path:
    path.mkdir(parents=True)
    return path


def _images(tmp_path: Path) -> list[str]:
    images = _detect(_fresh(tmp_path / "all"), None)
    assert images, "a full rebuild lists no image"
    return images


def test_every_image_has_a_dockerfile_whose_sources_are_read(tmp_path: Path) -> None:
    """Not vacuous: each image resolves and its Dockerfile names sources, and the backend's
    derived set holds the two paths whose absence this test was written for."""
    seen: dict[str, set[str]] = {}
    for image in _images(tmp_path):
        _, required = _required(_fresh(tmp_path / image), image)
        seen[image] = required
    assert set(seen) == {"backend", "frontend", "wsp-worker"}, sorted(seen)
    assert {"constraints.txt", "alembic.ini"} <= seen["backend"]
    # The bind mounts too (review V4: ignoring every mount passed): the lock and its check reach
    # the worker only through ``RUN --mount=type=bind``.
    assert {
        "backend/requirements-wsp-worker.txt",
        "backend/scripts/check_installed_matches_lock.py",
    } <= seen["wsp-worker"]
    # The published target only (train PW4 review): the ``test`` stage's own inputs are not the
    # published worker's, so its derived set must not hold them.
    assert (
        not {
            "backend/requirements-wsp-worker-test.txt",
            "backend/src/wsp_gateway/allowlist.py",
        }
        & seen["wsp-worker"]
    ), seen["wsp-worker"]
    # A directory source is probed three levels down too (review V6), for a rule narrower than
    # a prefix; today's rules are prefixes, so only this line holds the probe in place.
    assert {"docs/schemas/f4probe.txt", "docs/schemas/f4/probe/deep.txt"} <= seen["backend"]
    assert "LICENSE" in seen["frontend"], "the copy step's LICENSE was not derived"


@pytest.mark.parametrize("image", ["backend", "frontend", "wsp-worker"])
def test_a_change_to_any_source_of_the_image_rebuilds_it(tmp_path: Path, image: str) -> None:
    assert image in _images(tmp_path), f"{image} is not in the workflow's ALL"
    _, required = _required(_fresh(tmp_path / "resolve"), image)
    missed = []
    for i, path in enumerate(sorted(required)):
        if image not in _detect(_fresh(tmp_path / f"d{i}"), [path]):
            missed.append(path)
    assert not missed, f"{image}: detect does not pick it for a change to {missed}"


def test_the_parser_reads_every_form_buildkit_accepts(tmp_path: Path) -> None:
    """Review of train F-4 (F4R-5, mutations P1 and P2 survived): a ``--mount`` with no ``type``
    (``bind`` is BuildKit's default) and an instruction word followed by a tab both added a source
    the derivation never saw, so the test stayed green while the rule missed it. Each form here
    must yield its source; the forms that cannot be read are refused, never skipped."""
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(
        "FROM scratch AS base\n"
        "RUN --mount=source=a/mount-default.txt,target=/x true\n"
        "RUN --mount=type=bind,src=a/mount-src.txt,target=/x true\n"
        "RUN --mount=type=cache,target=/root/.cache --mount=type=bind,from=base,source=/x true\n"
        "COPY\ta/tab.txt /x/\n"
        "copy a/lower.txt /x/\n"
        'COPY --chown=1:1 ["a/json one.txt", "a/json-two.txt", "/x/"]\n'
        "COPY a/one.txt \\\n"
        "\n"
        "    # a comment inside the instruction\n"
        "    a/two.txt /x/\n"
        "COPY --from=base /x /y\n"
    )
    assert _sources(dockerfile) == [
        "a/mount-default.txt",
        "a/mount-src.txt",
        "a/tab.txt",
        "a/lower.txt",
        "a/json one.txt",
        "a/json-two.txt",
        "a/one.txt",
        "a/two.txt",
    ]
    heredoc = tmp_path / "Dockerfile.heredoc"
    heredoc.write_text("FROM scratch\nCOPY <<EOF /x\nhello\nEOF\n")
    with pytest.raises(AssertionError, match="heredoc"):
        _sources(heredoc)


def test_only_the_published_stage_and_what_it_builds_on_are_read(tmp_path: Path) -> None:
    """Train PW4 review: the rule follows the published target. The derivation reads the target
    (else the last stage) and the stages it builds on through ``FROM``, ``COPY --from`` and
    ``--mount=from``, by name or index and case-blind, and never a stage it does not build on."""
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(
        "FROM python:3.13-slim AS Base\n"
        "COPY s/base.txt /x/\n"
        "FROM scratch\n"
        "COPY s/by-index.txt /x/\n"
        "FROM scratch AS mounted\n"
        "COPY s/mounted.txt /x/\n"
        "FROM scratch AS unrelated\n"
        "COPY s/unrelated.txt /x/\n"
        "FROM base AS prod\n"
        "COPY --from=1 /x /y\n"
        "RUN --mount=type=bind,from=MOUNTED,source=/x,target=/m true\n"
        "COPY s/prod.txt /x/\n"
        "FROM prod AS test\n"
        "COPY s/test.txt /x/\n"
    )
    assert _sources(dockerfile, "prod") == [
        "s/base.txt",
        "s/by-index.txt",
        "s/mounted.txt",
        "s/prod.txt",
    ]
    assert _sources(dockerfile, "PROD") == _sources(dockerfile, "prod")
    assert _sources(dockerfile) == [*_sources(dockerfile, "prod"), "s/test.txt"]
    assert _sources(dockerfile, "unrelated") == ["s/unrelated.txt"]
    with pytest.raises(AssertionError, match="no stage"):
        _sources(dockerfile, "missing")


@pytest.mark.parametrize(
    ("path", "images"),
    [
        ("README.md", []),
        ("0xcc/f4probe.md", []),
        ("docs/f4probe.md", []),
        ("gitops/pilot/f4probe.yaml", []),
        ("frontend/src/f4probe.ts", ["frontend"]),
        ("backend/tests/f4probe.py", ["backend"]),
        ("backend/src/wsp_worker/f4probe.py", ["backend", "wsp-worker"]),
        # Train PW4 review: the worker's unpublished ``test`` stage inputs roll no worker.
        ("backend/requirements-wsp-worker-test.txt", ["backend"]),
        ("backend/src/wsp_gateway/allowlist.py", ["backend"]),
        ("backend/requirements-wsp-worker.txt", ["backend", "wsp-worker"]),
    ],
)
def test_a_change_picks_no_image_it_is_not_a_source_of(
    tmp_path: Path, path: str, images: list[str]
) -> None:
    """Review of train F-4 (mutation V2 survived): the derived test only says a rule picks
    ENOUGH, so a rule that picked an image for every change (the frontend's rule as ``true``)
    passed it, and every push would rebuild and roll that image (for the worker, ending in-flight
    WSP runs). A path no image takes picks none, and one image's path picks only that image."""
    assert sorted(_detect(_fresh(tmp_path / "d"), [path])) == images
