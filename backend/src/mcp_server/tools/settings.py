"""Category ``settings``: read every setting and the change history; change or clear an
allow-listed one (``config_write``). Secrets are never readable and never writable through this
surface (D5): the Hugging Face token tools read its status and test it, and cannot set it. The
history and the reasons are ENH-003's (013 G3)."""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from ..client import ForgeClient
from ..context import KEY_PATTERN, READ, WAITS, ToolContext
from ..health_gate import gated_call

HF_REPO_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"

Key = Annotated[str, Field(pattern=KEY_PATTERN, description="A setting name.")]
Reason = Annotated[
    str | None,
    Field(default=None, max_length=2000, description="Why, in a sentence. Kept in the history."),
]


def register(mcp: MCPServer, client: ForgeClient, ctx: ToolContext) -> None:
    @mcp.tool()
    async def forge_get_settings() -> Any:
        """Every setting: effective value, source (env or override) and whether it is
        runtime-writable. The trainer token, the audit label and URL passwords are redacted."""
        return await gated_call(ctx.gate, READ, lambda: client.get("/settings"))

    @mcp.tool()
    async def forge_get_settings_history(
        key: Annotated[
            str | None,
            Field(default=None, pattern=KEY_PATTERN, description="Only this setting's changes."),
        ] = None,
        limit: Annotated[
            int, Field(default=50, ge=1, le=500, description="At most this many.")
        ] = 50,
    ) -> Any:
        """The settings change history, newest first: each change's old and new value, who
        made it (the operator, or an agent with the approval that let it run) and why."""
        return await gated_call(
            ctx.gate, READ, lambda: client.get("/settings/history", key=key, limit=limit)
        )

    @mcp.tool(
        description=(
            "Set a runtime override for an allow-listed setting (checkpoint pruning, miServer and "
            "miDataworks URLs, log_level, hot-update timeouts and tolerances). Any other key is "
            "refused. Enabling pruning deletes checkpoints." + WAITS + " Action config_write."
        )
    )
    async def forge_set_setting(
        key: Key,
        value: Annotated[Any, Field(description="The new value, typed as the setting.")],
        reason: Reason = None,
    ) -> Any:
        """Set a runtime override."""
        body: dict[str, Any] = {"value": value}
        if reason is not None:
            body["reason"] = reason
        return await gated_call(
            ctx.gate, READ, lambda: client.put(f"/settings/{key}", json_body=body)
        )

    @mcp.tool(
        description=(
            "Clear a runtime override; the environment value applies again."
            + WAITS
            + " Action config_write."
        )
    )
    async def forge_reset_setting(key: Key, reason: Reason = None) -> Any:
        """Clear a runtime override."""
        return await gated_call(
            ctx.gate, READ, lambda: client.delete(f"/settings/{key}", reason=reason)
        )

    @mcp.tool()
    async def forge_get_hf_token_status() -> Any:
        """Whether the operator saved a Hugging Face token (masked, never the token), which
        credential an operator's Hub call uses now (settings, env, token_file or none) and the
        last test. Agents never use it: an agent's Hub call is anonymous. Only the operator can
        save or clear it, on miForge's Settings page. agent_test_repos lists the repositories
        forge_test_hf_token accepts from you: named (the operator's list) and approved (named
        by a request the operator approved)."""
        return await gated_call(ctx.gate, READ, lambda: client.get("/hf-token"))

    @mcp.tool()
    async def forge_test_hf_token(
        repos: Annotated[
            list[Annotated[str, Field(pattern=HF_REPO_PATTERN, max_length=200)]] | None,
            Field(
                default=None,
                max_length=10,
                description="Repositories (org/name; gated ones included) to check it can read.",
            ),
        ] = None,
    ) -> Any:
        """Test the operator's saved Hugging Face token (or HF_TOKEN when none is saved): who it
        belongs to, and whether it can read each named repository - say a gated base before a
        save-base. Only repositories forge_get_hf_token_status lists under agent_test_repos (the
        operator's list, or named by an approved request); any other is refused
        hf_token_test_repo_not_named and the Hub is not asked. Answers ok, the user, a masked
        form and per-repository access; never the token. It does not lend the token to your
        own Hub calls, which stay anonymous."""
        body = {"repos": list(repos or [])}
        return await gated_call(
            ctx.gate, READ, lambda: client.post("/hf-token/test", json_body=body)
        )

    @mcp.tool()
    async def forge_list_thresholds() -> Any:
        """The threshold register: every value that gates a result, or looks
        like a gate and is not one, with its value, unit, where it lives, what it gates and its
        source (paper, operator, convention, measured, to_be_measured or not_a_gate, with the
        reference and the experiment that will settle it). Read-only."""
        return await gated_call(ctx.gate, READ, lambda: client.get("/thresholds"))
