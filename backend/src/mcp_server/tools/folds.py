"""Category ``folds`` (feature 026, FTASKS 4.x, 5.3): plan, request, list and read a J-Lens fold,
and walk its equivalence session one phase at a time.

A fold writes a gated J-Lens intervention into the weights as a new checkpoint and its folded
control (``intervention_fold``). The plan reads only; the request waits for the operator.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from ..client import ForgeClient
from ..context import ID_PATTERN, JOB, READ, WAITS, ToolContext
from ..health_gate import gated_call

FoldId = Annotated[str, Field(pattern=r"^fold_[0-9a-f]{12}$", description="A fold's id.")]
BaseCheckpoint = Annotated[
    str | None,
    Field(
        min_length=1,
        max_length=512,
        description="The base checkpoint's qualified name; or give pack_id instead.",
    ),
]
PackId = Annotated[
    str | None,
    Field(
        min_length=1,
        max_length=64,
        description=(
            "A pack fold (D-026-P1): the pack version whose newest checkpoint (written by a run "
            "on that pack) is the base. Give this or base_checkpoint, not both."
        ),
    ),
]
LensSlug = Annotated[
    str, Field(pattern=ID_PATTERN, description="The J-Lens artifact's slug in miWorkbench.")
]
RecordId = Annotated[
    str,
    Field(min_length=1, max_length=128, description="The intervention record's id (its recipe)."),
]
ProfileId = Annotated[
    str, Field(pattern=ID_PATTERN, description="The served J-Lens profile's id in miServer.")
]


def _body(
    base_checkpoint: str | None,
    lens_slug: str,
    intervention_record_id: str,
    profile_id: str,
    pack_id: str | None = None,
) -> dict[str, str]:
    body = {
        "base_checkpoint": base_checkpoint,
        "pack_id": pack_id,
        "lens_slug": lens_slug,
        "intervention_record_id": intervention_record_id,
        "profile_id": profile_id,
    }
    return {k: v for k, v in body.items() if v is not None}


def register(mcp: MCPServer, client: ForgeClient, ctx: ToolContext) -> None:
    @mcp.tool()
    async def forge_plan_fold(
        lens_slug: LensSlug,
        intervention_record_id: RecordId,
        profile_id: ProfileId,
        base_checkpoint: BaseCheckpoint = None,
        pack_id: PackId = None,
    ) -> Any:
        """Plan a J-Lens fold: every refusal by name (the recorded gate must be exactly GO, the
        control on record, the lens the profile serves fetched and its SHA-256 checked, the
        base's identity, foldability), and the equivalence phases a written fold must pass.
        Reads only."""
        body = _body(base_checkpoint, lens_slug, intervention_record_id, profile_id, pack_id)
        return await gated_call(ctx.gate, READ, lambda: client.post("/folds/plan", body))

    @mcp.tool(
        description=(
            "Fold a gated J-Lens intervention into the weights: writes a new checkpoint and its "
            "folded control from the base, with no hook; the base is never changed. Refused "
            "before anything is stored when the plan refuses (call forge_plan_fold first). The "
            "fold is published only after its equivalence session proves it."
            + WAITS
            + " Action intervention_fold."
        )
    )
    async def forge_request_fold(
        lens_slug: LensSlug,
        intervention_record_id: RecordId,
        profile_id: ProfileId,
        base_checkpoint: BaseCheckpoint = None,
        pack_id: PackId = None,
    ) -> Any:
        """Request a fold."""
        body = _body(base_checkpoint, lens_slug, intervention_record_id, profile_id, pack_id)
        return await gated_call(ctx.gate, JOB, lambda: client.post("/folds", body))

    @mcp.tool()
    async def forge_list_folds(
        role: Annotated[
            Literal["fold", "control"] | None, Field(description="Filter by role.")
        ] = None,
        limit: Annotated[int | None, Field(ge=1, le=500, description="Page size.")] = None,
        pack_id: Annotated[
            str | None, Field(min_length=1, max_length=64, description="A pack version's folds.")
        ] = None,
    ) -> Any:
        """The fold record, newest first: written, refused (with its code) or interrupted, and
        each fold's equivalence (unproven, proven, failed)."""
        return await gated_call(
            ctx.gate, READ, lambda: client.get("/folds", role=role, limit=limit, pack_id=pack_id)
        )

    @mcp.tool()
    async def forge_get_fold(fold_id: FoldId) -> Any:
        """One fold: its row, its equivalence, and its control's checkpoint."""
        return await gated_call(ctx.gate, READ, lambda: client.get(f"/folds/{fold_id}"))

    @mcp.tool()
    async def forge_fold_equivalence_phase(
        fold_id: FoldId,
        phase: Annotated[
            Literal["floor", "reference", "candidate", "candidate_control", "non_vacuity"],
            Field(description="The phase to score, in order; floor is run twice."),
        ],
        prompts: Annotated[
            list[dict[str, Any]] | None,
            Field(
                description=(
                    "First floor scoring only: the minimal pairs, each {text, token_ids} "
                    "(1 to 20 compared token ids). They fix the session's prompt set."
                )
            ),
        ] = None,
        dataset_version_id: Annotated[
            str | None,
            Field(max_length=128, description="First floor scoring only: the pairs' version."),
        ] = None,
    ) -> Any:
        """Score one phase of a fold's equivalence session. The operator puts the inference
        server into the phase's state first (see forge_get_fold's phases and forge_plan_fold's
        equivalence_plan); the state is read before scoring and a wrong one is refused
        fold_phase_state_mismatch with nothing scored. The last phase (non_vacuity) writes the
        report and sets the fold proven or failed."""
        body: dict[str, Any] = {}
        if prompts is not None:
            body["prompts"] = prompts
        if dataset_version_id is not None:
            body["dataset_version_id"] = dataset_version_id
        return await gated_call(
            ctx.gate,
            READ,
            lambda: client.post(f"/folds/{fold_id}/phases/{phase}", body or None),
        )
