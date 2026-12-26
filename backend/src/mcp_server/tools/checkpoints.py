"""Category ``checkpoints``: the checkpoint index, the artifact forest, saves and branches.

``forge_request_save`` adds an artifact (D9) and ``forge_plan_branch`` returns a plan; both
run at once. ``forge_verify_checkpoint`` recomputes a hash and changes nothing.
``forge_jlens_impact`` (024 FR-024.9) reads what an attach would make stale in miServer.
``forge_save_base_checkpoint`` (024 11.2 option A) saves a base model as a checkpoint; it waits
for the operator (``base_save``). ``forge_get_save_base_job`` and ``forge_list_save_base_jobs``
(2026-12-25) follow a save to its outcome. ``forge_reindex`` (2026-12-24) rebuilds the index
from disk; it waits for the operator (``reindex``).
"""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from ..client import ForgeClient
from ..context import ID_PATTERN, JOB, READ, WAITS, RunId, Step, ToolContext
from ..health_gate import gated_call


def register(mcp: MCPServer, client: ForgeClient, ctx: ToolContext) -> None:
    @mcp.tool()
    async def forge_list_all_checkpoints(
        run_id: Annotated[str | None, Field(pattern=ID_PATTERN, description="Filter.")] = None,
        domain: Annotated[str | None, Field(max_length=200, description="Filter.")] = None,
        base_model: Annotated[str | None, Field(max_length=200, description="Filter.")] = None,
        limit: Annotated[int | None, Field(ge=1, le=1000, description="Page size.")] = None,
    ) -> Any:
        """Every indexed checkpoint across runs."""
        return await gated_call(
            ctx.gate,
            READ,
            lambda: client.get(
                "/checkpoints", run_id=run_id, domain=domain, base_model=base_model, limit=limit
            ),
        )

    @mcp.tool()
    async def forge_list_checkpoints(run_id: RunId) -> Any:
        """One run's checkpoints, by step, and its adapters (an adapter run saves adapters)."""
        return await gated_call(ctx.gate, READ, lambda: client.get(f"/runs/{run_id}/checkpoints"))

    @mcp.tool()
    async def forge_get_checkpoint(run_id: RunId, step: Step) -> Any:
        """One checkpoint's manifest: parent, base model, weights hash, scores."""
        return await gated_call(
            ctx.gate, READ, lambda: client.get(f"/runs/{run_id}/checkpoints/{step}")
        )

    @mcp.tool()
    async def forge_verify_checkpoint(run_id: RunId, step: Step) -> Any:
        """Recompute a checkpoint's weights hash against its manifest. Changes nothing."""
        return await gated_call(
            ctx.gate, READ, lambda: client.post(f"/runs/{run_id}/checkpoints/{step}/verify")
        )

    @mcp.tool()
    async def forge_get_checkpoint_lineage(
        run_id: RunId,
        step: Step,
        limit: Annotated[int | None, Field(ge=1, le=4096, description="Hops.")] = None,
    ) -> Any:
        """The parent chain, walked through manifests to the root."""
        return await gated_call(
            ctx.gate,
            READ,
            lambda: client.get(f"/runs/{run_id}/checkpoints/{step}/lineage", limit=limit),
        )

    @mcp.tool()
    async def forge_get_tree(
        run_id: Annotated[str | None, Field(pattern=ID_PATTERN, description="Filter.")] = None,
        domain: Annotated[str | None, Field(max_length=200, description="Filter.")] = None,
        kind: Annotated[str | None, Field(max_length=32, description="Node kind filter.")] = None,
        limit: Annotated[int | None, Field(ge=1, le=2000, description="Page size.")] = None,
        offset: Annotated[int | None, Field(ge=0, description="Items to skip.")] = None,
    ) -> Any:
        """The artifact forest: checkpoints joined on parent, adapters on their base."""
        return await gated_call(
            ctx.gate,
            READ,
            lambda: client.get(
                "/tree", run_id=run_id, domain=domain, kind=kind, limit=limit, offset=offset
            ),
        )

    @mcp.tool()
    async def forge_jlens_impact() -> Any:
        """miServer's armed J-Lens watchlists and active profiles an attach would make stale."""
        return await gated_call(ctx.gate, READ, lambda: client.get("/jlens/impact"))

    @mcp.tool()
    async def forge_request_save(run_id: RunId) -> Any:
        """Ask a running run to save at its next boundary. Adds a checkpoint; runs at once."""
        return await gated_call(ctx.gate, READ, lambda: client.post(f"/runs/{run_id}/checkpoints"))

    @mcp.tool()
    async def forge_plan_branch(
        run_id: RunId,
        step: Step,
        new_run_id: Annotated[str, Field(pattern=ID_PATTERN, description="The branch's run id.")],
        optimizer_config_hash: Annotated[
            str | None, Field(max_length=128, description="The new run's optimizer config hash.")
        ] = None,
    ) -> Any:
        """Plan a branch from any checkpoint: a new run id, parent = this checkpoint. Returns
        the plan; submits nothing."""
        return await gated_call(
            ctx.gate,
            READ,
            lambda: client.post(
                f"/runs/{run_id}/checkpoints/{step}/branch",
                json_body={"run_id": new_run_id, "optimizer_config_hash": optimizer_config_hash},
            ),
        )

    @mcp.tool(
        description=(
            "Save a base model (a model directory under a model root, or a Hub repository at a "
            "revision) as a miForge checkpoint import-NAME-DIGEST at step 0, with no parent, "
            "so lineage and the tree show it and an adapter trained from it can be merged. A "
            "full copy of the weights (about 16 GB for an 8B model); the source's weights digest "
            "is recorded. Give exactly one of path or repo. Refused before anything is queued "
            "when the source is outside a model root, incomplete, quantized or already a "
            "checkpoint. Runs in host memory; no card is used. A second request for a source "
            "already queued or running returns that save (deduplicated: true) and queues "
            "nothing; a Hub commit already saved answers already_saved with its checkpoint. "
            "Follow job_id with forge_get_save_base_job." + WAITS + " Action base_save."
        )
    )
    async def forge_save_base_checkpoint(
        path: Annotated[
            str | None, Field(min_length=1, max_length=4096, description="A model directory.")
        ] = None,
        repo: Annotated[
            str | None, Field(min_length=1, max_length=256, description="A Hub repository.")
        ] = None,
        revision: Annotated[
            str | None, Field(min_length=1, max_length=256, description="Hub revision.")
        ] = None,
    ) -> Any:
        """Save a base model as a miForge checkpoint."""
        return await gated_call(
            ctx.gate,
            JOB,
            lambda: client.post("/checkpoints/save-base", path=path, repo=repo, revision=revision),
        )

    @mcp.tool()
    async def forge_get_save_base_job(
        job_id: Annotated[
            str,
            Field(
                min_length=1,
                max_length=40,
                description="The job_id forge_save_base_checkpoint answered.",
            ),
        ],
    ) -> Any:
        """One save of a base model: queued, running, succeeded (with the checkpoint) or failed
        (with error_code and error_message). Poll it after forge_save_base_checkpoint."""
        return await gated_call(
            ctx.gate, READ, lambda: client.get(f"/checkpoints/save-base/{job_id}")
        )

    @mcp.tool()
    async def forge_list_save_base_jobs(
        limit: Annotated[int | None, Field(ge=1, le=500, description="Page size.")] = None,
    ) -> Any:
        """Recent saves of a base model, newest first, each with its status and outcome."""
        return await gated_call(
            ctx.gate, READ, lambda: client.get("/checkpoints/save-base", limit=limit)
        )

    @mcp.tool(
        description=(
            "Rebuild miForge's whole index from disk (the recovery path when the index "
            "disagrees with the files): every checkpoint and adapter row is deleted and "
            "re-read from its manifest under the checkpoint root, "
            "and the run-log tables (steps, batches, scores, watchlist scores, run definitions) "
            "and the parts and packs indexes are rebuilt. A row with no artifact on disk does not "
            "come back. Answers the counts indexed per table, every artifact or run refused (with "
            "its code) and every manifest indexed with an anomaly. Refused (409) before "
            "anything is filed or deleted when a root it reads is not mounted "
            "(checkpoint_root_absent, "
            "run_log_root_absent, parts_root_absent; an absent pack store is skipped, never "
            "emptied) or while work is writing (runs_active: a run pending or running, or a "
            "save-base, merge or fold in progress). A run whose log is absent keeps its rows."
            + WAITS
            + " Action reindex."
        )
    )
    async def forge_reindex() -> Any:
        """Rebuild the checkpoint, adapter and run-log index from disk."""
        return await gated_call(ctx.gate, READ, lambda: client.post("/reindex"))
