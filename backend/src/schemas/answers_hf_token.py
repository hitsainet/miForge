"""The answers of the Hugging Face token routes: ``api/v1/endpoints/hf_token.py``.

Neither answer ever carries the token: ``masked`` is ``hf_…abcd`` at most.
"""

from pydantic import BaseModel


class HfTokenAgentTestRepos(BaseModel):
    """The repositories an agent may test the saved token against (operator decision 2026-12-24)."""

    #: The operator's list (``PUT /hf-token/test-repos``, operator only).
    named: list[str]
    #: Repositories a request the operator approved named.
    approved: list[str]


class HfTokenStatusAnswer(BaseModel):
    """``services/hf_token.py:status``: whether a token is set, and which tier a Hub call uses."""

    stored: bool
    masked: str | None
    stored_error: str | None
    source: str
    env_configured: bool
    token_file_present: bool
    encryption_available: bool
    updated_at: str | None
    last_verified_at: str | None
    user: str | None
    last_check_error: str | None
    agents_use_it: bool
    agent_test_repos: HfTokenAgentTestRepos


class HfTokenRepoAccess(BaseModel):
    """One repository a test checked."""

    repo: str
    accessible: bool
    reason: str | None


class HfTokenTestAnswer(BaseModel):
    """``services/hf_token.py:check``: whoami, then each named repository."""

    ok: bool
    reason: str | None
    user: str | None
    source: str
    masked: str | None
    repos: list[HfTokenRepoAccess]
    checked_at: str
    recorded: bool
