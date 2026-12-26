"""The Hugging Face token setting: the operator's token, stored encrypted, used by every Hub call.

Modelled on miServer feature 034 (``miserver/services/hf_token.py``), with miForge's rule kept:
**an agent never borrows the operator's credential** (suite CHAIN_PLAN A17, A28;
``services/hub_access.py``). The stored token is the OPERATOR's credential, so it replaces only
what ``token=None`` meant before - "the operator's request" - and never ``token=False``.

PRECEDENCE, for an operator's Hub call (``hub_access.credential``):

    1. the token saved on the Settings page (``mf_secret_settings``, AES-256-GCM,
       ``core.secret_box``)
    2. the ``HF_TOKEN`` environment variable
    3. the token file under ``HF_HOME`` (``huggingface_hub``'s own ``~/.cache/huggingface/token``)
    4. anonymous

2 and 3 are ``huggingface_hub``'s own lookup for ``token=None``: miForge passes ``None`` when
nothing is saved, exactly as it did before this setting. An agent's call is ``token=False`` at
every tier and sends nothing.

The API and the workers are separate processes, so the token is read from the database (never
handed through Celery: a task carries no credential) and cached for :data:`CACHE_SECONDS`; a save
or clear in this process drops the cache at once.

THE PLAINTEXT NEVER LEAVES THIS MODULE except as a Hub credential: reads serve :func:`mask`, logs
carry the source and the mask, errors carry neither, and an agent can neither set, clear nor
submit a token (``403 settings_operator_only`` / ``hf_token_from_agent``).
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core import secret_box
from core.errors import refuse

log = logging.getLogger(__name__)

#: The ``mf_secret_settings`` row name.
SETTING_KEY = "hf_token"
#: Longest token accepted on save. Hugging Face tokens are ~37 characters.
MAX_TOKEN_CHARS = 256
#: How long a process trusts its last read of the stored token.
CACHE_SECONDS = 5.0
#: The most repositories one test checks.
MAX_TEST_REPOS = 10

_lock = threading.Lock()
#: ``(read_at_monotonic, token_or_None, error_or_None)``; ``None`` means "not read yet".
_cache: tuple[float, str | None, str | None] | None = None


def _session_scope() -> AbstractContextManager[Any]:
    """A database session (the seam a test replaces with its own engine)."""
    from db.session import session_scope

    return session_scope()


# ── the value ────────────────────────────────────────────────────────────────────────────


def clean(value: Any) -> str | None:
    """``value`` as a usable token, or ``None`` when it is absent, blank or ``none``."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped or stripped.lower() == "none":
        return None
    return stripped


def mask(token: str | None) -> str | None:
    """``hf_…abcd``: enough to recognise a token, never enough to use it."""
    if not token:
        return None
    if len(token) < 12:
        return "…"
    prefix = token[:3] if token.startswith("hf_") else ""
    return f"{prefix}…{token[-4:]}"


def env_token_set() -> bool:
    return clean(os.environ.get("HF_TOKEN")) is not None


def token_file_set() -> bool:
    """Whether ``huggingface_hub``'s token file exists (its contents are never read here)."""
    explicit = os.environ.get("HF_TOKEN_PATH")
    if explicit:
        path = Path(explicit)
    else:
        home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
        path = Path(home) / "token"
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


# ── the stored token ─────────────────────────────────────────────────────────────────────


def _load() -> tuple[str | None, str | None]:
    """``(token, error)`` from the database. Never raises: a Hub call must not die of this."""
    from models.setting import SecretSetting

    try:
        with _session_scope() as session:
            row = session.get(SecretSetting, SETTING_KEY)
            envelope = None if row is None else row.envelope
    except Exception as exc:  # an unmigrated table must not stop a Hub call
        log.warning("hf token row unreadable", extra={"error_type": type(exc).__name__})
        return None, "unreadable"
    if envelope is None:
        return None, None
    try:
        return secret_box.decrypt(envelope, name=SETTING_KEY), None
    except secret_box.SecretDecryptError as exc:
        log.warning("stored hf token cannot be opened", extra={"reason": exc.reason})
        return None, exc.reason


def _read(*, fresh: bool = False) -> tuple[str | None, str | None]:
    global _cache
    with _lock:
        cached = _cache
    if not fresh and cached is not None and time.monotonic() - cached[0] < CACHE_SECONDS:
        return cached[1], cached[2]
    token, error = _load()
    with _lock:
        _cache = (time.monotonic(), token, error)
    return token, error


def forget_cache() -> None:
    """Drop this process's cached read (a save, a clear, and tests)."""
    global _cache
    with _lock:
        _cache = None


def stored_token() -> str | None:
    """The saved token, decrypted, or ``None`` (nothing saved, or it cannot be opened)."""
    return _read()[0]


#: The decrypt reasons that mean "a token IS saved, this process cannot open it"
#: (``core.secret_box``). ``unreadable`` (the table could not be read) says nothing about a
#: token, so it is not one of them.
UNOPENABLE_REASONS = frozenset({"key_missing", "key_mismatch", "corrupt"})


def stored_error() -> str | None:
    """Why a SAVED token cannot be opened here (``key_missing``...), or ``None``."""
    error = _read()[1]
    return error if error in UNOPENABLE_REASONS else None


def unopenable_note() -> str:
    """The sentence a Hub refusal for the operator carries when a saved token exists but this
    process cannot decrypt it, so the request went out without it; ``""`` otherwise.

    Without it a worker missing ``MIFORGE_SETTINGS_ENCRYPTION_KEY`` fetches anonymously and a
    private repository reads as "not found" with nothing pointing at the key (review, 2026-12-24).
    """
    error = stored_error()
    if error is None:
        return ""
    return (
        f" A saved Hugging Face token exists but this process cannot decrypt it: {error}, so "
        "this request was sent without it. fix: give this process (the API and every worker) "
        "the MIFORGE_SETTINGS_ENCRYPTION_KEY the token was saved under, or save the token "
        "again on miForge's Settings page."
    )


def source() -> str:
    """Which tier an operator's Hub call uses now: settings | env | token_file | none."""
    if stored_token() is not None:
        return "settings"
    if env_token_set():
        return "env"
    if token_file_set():
        return "token_file"
    return "none"


# ── save / clear / status ────────────────────────────────────────────────────────────────


def operator_only(actor: Any, action: str) -> None:
    """``403 settings_operator_only`` for an agent (miServer 034's rule: ENH-014 PW1, D1)."""
    if getattr(actor, "origin", None) == "agent":
        raise refuse(
            "settings_operator_only",
            f"An agent cannot {action}. The operator does it on miForge's Settings page; "
            "an agent may read whether a token is set and test the saved one.",
            agent=getattr(actor, "agent", None),
        )


def validate_new_token(raw: Any) -> str:
    token = clean(raw)
    if token is None:
        raise refuse("hf_token_empty", "Paste a Hugging Face access token; the value was empty.")
    if len(token) > MAX_TOKEN_CHARS or any(ch.isspace() for ch in token):
        raise refuse(
            "hf_token_malformed",
            f"That is not a Hugging Face access token: it has spaces or is longer than "
            f"{MAX_TOKEN_CHARS} characters. Copy the token again from huggingface.co.",
        )
    return token


def save(session: Any, raw: Any) -> None:
    """Encrypt and store ``raw``. Refuses ``settings_key_missing`` before writing anything."""
    from models.setting import SecretSetting

    token = validate_new_token(raw)
    envelope = secret_box.encrypt(token, name=SETTING_KEY)
    row = session.get(SecretSetting, SETTING_KEY)
    now = datetime.now(UTC)
    if row is None:
        row = SecretSetting(key=SETTING_KEY)
        session.add(row)
    row.envelope = envelope
    row.masked = mask(token) or "…"
    row.updated_at = now
    row.updated_by = "operator"
    row.verified_at = None
    row.verified_user = None
    row.last_check_error = None
    session.commit()
    forget_cache()
    log.info("hf token saved", extra={"masked": row.masked})


def clear(session: Any) -> bool:
    """Delete the saved token. Returns whether one existed."""
    from models.setting import SecretSetting

    row = session.get(SecretSetting, SETTING_KEY)
    if row is not None:
        session.delete(row)
        session.commit()
    forget_cache()
    log.info("hf token cleared", extra={"existed": row is not None})
    return row is not None


def _iso(moment: datetime | None) -> str | None:
    if moment is None:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.isoformat()


def status(session: Any) -> dict[str, Any]:
    """What the Settings card and ``forge_get_hf_token_status`` show. Never the token."""
    from models.setting import SecretSetting

    row = session.get(SecretSetting, SETTING_KEY)
    _token, error = _read(fresh=True)
    return {
        "stored": row is not None,
        "masked": None if row is None else row.masked,
        "stored_error": error if row is not None else None,
        "source": source(),
        "env_configured": env_token_set(),
        "token_file_present": token_file_set(),
        "encryption_available": secret_box.encryption_available(),
        "updated_at": None if row is None else _iso(row.updated_at),
        "last_verified_at": None if row is None else _iso(row.verified_at),
        "user": None if row is None else row.verified_user,
        "last_check_error": None if row is None else row.last_check_error,
        "agents_use_it": False,
        "agent_test_repos": agent_testable_repos(session),
    }


# ── test ─────────────────────────────────────────────────────────────────────────────────


def _classify(exc: BaseException) -> str:
    """``invalid`` (401/403), ``gated``, ``not_found`` or ``network``: never the Hub's text."""
    name = type(exc).__name__
    if "GatedRepo" in name:
        return "gated"
    if "RepositoryNotFound" in name or "RevisionNotFound" in name:
        return "not_found"
    status_code = getattr(getattr(exc, "response", None), "status_code", None)
    if status_code in (401, 403):
        return "invalid"
    if status_code == 404:
        return "not_found"
    return "network"


def check(
    session: Any,
    repos: Sequence[str] = (),
    *,
    typed: Any = None,
    whoami: Callable[..., Any] | None = None,
    repo_access: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Ask the Hub who the token belongs to, and whether it can read each of ``repos``.

    ``typed`` is a token the operator typed and has not saved (the route refuses it from an
    agent); otherwise the token an operator's Hub call would use now (:func:`source`). The
    answer names the source and the mask, never the token; a failure is a reason word, never
    the Hub's message. A test of the SAVED token is recorded on its row.
    """
    from models.setting import SecretSetting
    from training.acquisition import hub

    whoami = whoami or hub.whoami
    repo_access = repo_access or hub.repo_access
    candidate = clean(typed)
    if candidate is not None:
        token: str | None = candidate
        used = "typed"
    else:
        token = stored_token()
        used = source()
        if used == "none":
            raise refuse(
                "hf_token_not_configured",
                "No Hugging Face token is configured: save one on miForge's Settings page "
                "(or set HF_TOKEN on the backend).",
            )
    # None -> huggingface_hub's own env/file lookup, the same credential a Hub call would use.
    credential: str | None = token
    now = datetime.now(UTC)
    user: str | None = None
    error: str | None = None
    try:
        info = whoami(token=credential)
        user = info.get("name") if isinstance(info, dict) else None
    except Exception as exc:  # classified; never re-raised raw
        error = _classify(exc)
        if error in ("gated", "not_found"):
            error = "invalid"
    results: list[dict[str, Any]] = []
    for repo in list(repos)[:MAX_TEST_REPOS]:
        if error is not None:
            results.append({"repo": repo, "accessible": False, "reason": "token_failed"})
            continue
        try:
            repo_access(repo, token=credential)
            results.append({"repo": repo, "accessible": True, "reason": None})
        except Exception as exc:  # classified per repository
            results.append({"repo": repo, "accessible": False, "reason": _classify(exc)})
    records_saved = used == "settings" or (
        used == "typed" and token is not None and token == stored_token()
    )
    if records_saved:
        row = session.get(SecretSetting, SETTING_KEY)
        if row is not None:
            if error is None:
                row.verified_at, row.verified_user, row.last_check_error = now, user, None
            else:
                row.last_check_error = error
            session.commit()
    log.info(
        "hf token tested",
        extra={"source": used, "ok": error is None, "reason": error, "repos": len(results)},
    )
    return {
        "ok": error is None,
        "reason": error,
        "user": user,
        "source": used,
        "masked": mask(token) if token is not None else None,
        "repos": results,
        "checked_at": now.isoformat(),
        "recorded": records_saved,
    }


# ── which repositories an agent may test (operator decision 2026-12-24) ─────────────────

#: ``org/name``, as the routes and the MCP tool accept it.
REPO_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"
_REPO = re.compile(REPO_PATTERN)
#: The most repositories the operator's list holds.
MAX_NAMED_REPOS = 200
#: The approval states that mean the operator APPROVED the request (``models.approval``):
#: ``failed`` is left out, because a tampered payload fails on approve too.
_APPROVED_STATES = ("executing", "executed")
#: The payload keys an approved request names a Hub repository under (save-base's ``repo``
#: query; a run's ``payload.repo``), searched this deep into the stored payload.
_REPO_KEYS = frozenset({"repo"})
_PAYLOAD_DEPTH = 3


def named_repos(session: Any) -> list[str]:
    """The operator's list, sorted."""
    from sqlalchemy import select

    from models.setting import HfTokenTestRepo

    return sorted(session.scalars(select(HfTokenTestRepo.repo)).all())


def set_named_repos(session: Any, repos: Sequence[str]) -> list[str]:
    """Replace the operator's list (the route has refused an agent already)."""
    from sqlalchemy import delete

    from models.setting import HfTokenTestRepo

    wanted: list[str] = []
    for raw in repos:
        repo = raw.strip() if isinstance(raw, str) else ""
        if not _REPO.match(repo) or len(repo) > 200:
            raise refuse(
                "hf_token_test_repo_malformed",
                f"{raw!r} is not a Hugging Face repository id: write it as org/name.",
                repo=str(raw)[:200],
            )
        if repo not in wanted:
            wanted.append(repo)
    if len(wanted) > MAX_NAMED_REPOS:
        raise refuse(
            "hf_token_test_repo_malformed",
            f"The list holds at most {MAX_NAMED_REPOS} repositories; {len(wanted)} were given.",
        )
    now = datetime.now(UTC)
    session.execute(delete(HfTokenTestRepo))
    session.add_all(HfTokenTestRepo(repo=r, added_at=now, added_by="operator") for r in wanted)
    session.commit()
    log.info("hf token test repositories set", extra={"count": len(wanted)})
    return sorted(wanted)


def _repos_in(value: Any, depth: int, found: set[str]) -> None:
    if depth < 0 or not isinstance(value, dict):
        return
    for key, item in value.items():
        if key in _REPO_KEYS and isinstance(item, str) and _REPO.match(item):
            found.add(item)
        else:
            _repos_in(item, depth - 1, found)


def approved_repos(session: Any) -> list[str]:
    """Every Hub repository an APPROVED request named (``mf_approvals.payload``), sorted."""
    from sqlalchemy import select

    from models.approval import Approval

    found: set[str] = set()
    rows = session.scalars(select(Approval.payload).where(Approval.status.in_(_APPROVED_STATES)))
    for payload in rows:
        _repos_in(payload, _PAYLOAD_DEPTH, found)
    return sorted(found)


def agent_testable_repos(session: Any) -> dict[str, list[str]]:
    """What ``GET /hf-token`` serves as ``agent_test_repos``: the two sources, apart."""
    return {"named": named_repos(session), "approved": approved_repos(session)}


def require_named_for_agent(session: Any, repos: Sequence[str]) -> None:
    """Refuse an agent's test naming a repository neither the operator nor an approval named.

    Raised BEFORE the Hub is called: an agent learns nothing about a repository it chose
    (operator decision 2026-12-24; A17 stands, an agent's own Hub requests stay anonymous)."""
    allowed = agent_testable_repos(session)
    allowed_set = set(allowed["named"]) | set(allowed["approved"])
    unnamed = [repo for repo in repos if repo not in allowed_set]
    if not unnamed:
        return
    raise refuse(
        "hf_token_test_repo_not_named",
        f"An agent may test the saved Hugging Face token only against repositories the operator "
        f"named, or an approved request named; not {', '.join(unnamed)}. Ask the operator to add "
        "them under 'Repositories agents may test' on miForge's Settings page; a repository "
        "a request the operator approved names (a save-base, a run) is allowed too.",
        repos=unnamed,
        fix=(
            "ask the operator to add the repository to 'Repositories agents may test' on "
            "miForge's Settings page, or test only a repository forge_get_hf_token_status lists "
            "under agent_test_repos"
        ),
        next_steps=[
            {
                "tool": "forge_get_hf_token_status",
                "args": {},
                "why": "agent_test_repos lists the repositories you may test now",
            },
        ],
    )


__all__ = [
    "SETTING_KEY",
    "agent_testable_repos",
    "approved_repos",
    "check",
    "clean",
    "clear",
    "forget_cache",
    "mask",
    "named_repos",
    "operator_only",
    "require_named_for_agent",
    "save",
    "set_named_repos",
    "source",
    "status",
    "stored_error",
    "stored_token",
    "unopenable_note",
]
