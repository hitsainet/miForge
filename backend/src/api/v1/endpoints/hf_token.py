"""The Hugging Face token setting's routes (modelled on miServer feature 034).

* ``GET /hf-token`` - whether a token is saved (``masked`` ``hf_…abcd`` at most), which tier an
  operator's Hub call uses now (``settings`` | ``env`` | ``token_file`` | ``none``) and the last
  test. Readable by an agent (``forge_get_hf_token_status``).
* ``PUT /hf-token`` / ``DELETE /hf-token`` - save (encrypted) or clear the token. **Operator
  only**, as in miServer (ENH-014 PW1, D1): an agent is refused ``403 settings_operator_only``
  before anything is stored. Not an approval: an approved request would still carry a token an
  agent had seen, so there is nothing an operator could approve.
* ``POST /hf-token/test`` - ``whoami`` plus a read check of each named repository. A body
  ``token`` (a typed, unsaved token) is the operator's only: an agent's is refused
  ``403 hf_token_from_agent``; with none it tests the token an operator's Hub call uses now.
  **An agent may name only repositories in the allowed set** (operator decision 2026-12-24):
  the operator's list below, or one an approved request named. Any other is refused
  ``403 hf_token_test_repo_not_named`` before the Hub is called. The operator's call is not
  limited.
* ``PUT /hf-token/test-repos`` - replace the operator's list of repositories an agent may test.
  **Operator only**, like the token (``403 settings_operator_only``). ``GET /hf-token`` serves
  the allowed set as ``agent_test_repos`` (``named`` and ``approved``).

Its own module and its own include line (``api/v1/router.py``), so deleting that line removes
exactly these routes, which ``test_hf_token_setting.py`` asserts against the live app.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field

from api.agent_origin import Actor, get_actor
from api.deps import SessionDep
from core.errors import refuse
from schemas.answers_hf_token import HfTokenStatusAnswer, HfTokenTestAnswer
from services import hf_token

router = APIRouter(prefix="/hf-token", tags=["settings"])

REPO_PATTERN = hf_token.REPO_PATTERN


class HfTokenSave(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: ``exclude=True``: never part of a dump of this model, so no echo can carry it.
    token: str = Field(exclude=True, max_length=4096, description="The access token to save.")


class HfTokenTest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str | None = Field(
        default=None,
        exclude=True,
        max_length=4096,
        description="A typed token to test without saving it (operator only).",
    )
    repos: list[Annotated[str, Field(pattern=REPO_PATTERN, max_length=200)]] = Field(
        default_factory=list,
        max_length=hf_token.MAX_TEST_REPOS,
        description="Repositories (gated ones included) the token must be able to read.",
    )


class HfTokenTestRepos(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repos: list[Annotated[str, Field(pattern=REPO_PATTERN, max_length=200)]] = Field(
        max_length=hf_token.MAX_NAMED_REPOS,
        description="Every repository (org/name) an agent may test the saved token against.",
    )


ActorDep = Annotated[Actor, Depends(get_actor)]


@router.get(
    "",
    summary="Whether a Hugging Face token is set, and which one a Hub call uses",
    responses={200: {"model": HfTokenStatusAnswer}},
)
def get_status(session: SessionDep) -> dict[str, Any]:
    return hf_token.status(session)


@router.put(
    "",
    summary="Save the Hugging Face token (operator only; stored encrypted)",
    responses={200: {"model": HfTokenStatusAnswer}},
)
def save_token(body: HfTokenSave, session: SessionDep, actor: ActorDep) -> dict[str, Any]:
    hf_token.operator_only(actor, "save the Hugging Face token")
    hf_token.save(session, body.token)
    return hf_token.status(session)


@router.delete(
    "",
    summary="Clear the saved Hugging Face token (operator only)",
    responses={200: {"model": HfTokenStatusAnswer}},
)
def clear_token(session: SessionDep, actor: ActorDep) -> dict[str, Any]:
    hf_token.operator_only(actor, "clear the Hugging Face token")
    hf_token.clear(session)
    return hf_token.status(session)


@router.post(
    "/test",
    summary="Test the Hugging Face token: who it belongs to and which repositories it reads",
    responses={200: {"model": HfTokenTestAnswer}},
)
def test_token(
    session: SessionDep, actor: ActorDep, body: HfTokenTest | None = None
) -> dict[str, Any]:
    body = body or HfTokenTest()
    if body.token is not None and actor.origin == "agent":
        raise refuse(
            "hf_token_from_agent",
            "An agent cannot submit a Hugging Face token. Call without one to test the token "
            "the operator saved on miForge's Settings page.",
            agent=actor.agent,
        )
    if actor.origin == "agent":
        hf_token.require_named_for_agent(session, body.repos)
    return hf_token.check(session, body.repos, typed=body.token)


@router.put(
    "/test-repos",
    summary="Set the repositories an agent may test the token against (operator only)",
    responses={200: {"model": HfTokenStatusAnswer}},
)
def set_test_repos(body: HfTokenTestRepos, session: SessionDep, actor: ActorDep) -> dict[str, Any]:
    hf_token.operator_only(actor, "change which repositories agents may test")
    hf_token.set_named_repos(session, body.repos)
    return hf_token.status(session)
