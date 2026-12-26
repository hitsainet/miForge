---
title: The MCP server
description: Connect an artificial intelligence (AI) agent to miForge through the Model Context Protocol (MCP), with operator approval for anything that spends the graphics card.
---

# The MCP server

To connect a client, see [Connect a client](./connect-a-client.md): the client connects itself and
you approve it with one click in miForge. The [Codex and Claude Code MCP setup guide](https://docs-miworkbench.hitsai.net/advanced/mcp-client-setup) in the miWorkbench manual covers the suite’s three MCP servers and connection checks.


miForge includes a server for the **Model Context Protocol (MCP)**, the open protocol AI agents use
to call tools. Through it an agent can do everything the admin interface can: read every run,
checkpoint, pack and host reading; validate, plan and dry-run; and **request** the actions that
spend the graphics card, attach to miServer, delete, or change a setting. Those requests wait for you
in [Approvals](../operators/approvals.md).

## What it offers

**110 tools in 11 categories**; 14 of them wait for your approval when an agent calls them. The full,
generated list is the [MCP tool reference](../reference/mcp-tools.md).

| Category | What its tools do |
|---|---|
| `core` | Health, host resources, graphics cards, model sources, providers, run types, stop conditions, selectors, approvals, and `forge_howto`. |
| `runs` | List and read runs, steps, scores, batches and stop conditions; validate, estimate and start runs; evaluate now; cancel; archive, unarchive and purge. |
| `inputs` | Signal sources, parts, part import and validation, archive and unarchive, miDataworks status and available parts. |
| `checkpoints` | Checkpoints, manifests, verification, lineage, the tree, save requests, branch plans, and `forge_jlens_impact` (what an attach would make stale). |
| `hotupdate` | Attachment state, continue plans, and continuing an attached run. |
| `adapters` | Adapters, merges, and merging an adapter. |
| `packs` | Pack versions: read, validity, lineage, export, create, import, clone and delete. |
| `drafts` | Pack drafts: the seven authoring steps, samples, dry runs, commit and delete. |
| `chains` | Chains: read, create and stop. |
| `settings` | Read settings, and set or clear a runtime override. |
| `wsp` | Weight-space programming (WSP): start, validate, read, replay, cancel and re-run sessions; editor endpoints; the worker pool; weight inspection and patches. |

An agent should call **`forge_howto`** first: it explains the workflow, the three shapes a result can
take, the approval actions, archiving, graphics cards, settings, J-Lens and WSP sessions, without calling the backend.

### The three result shapes

1. **A resource**: the route's answer, as JSON.
2. **A pending approval**: `{"approval_id", "status": "pending", "action", "summary", "expires_at", ...}`.
   The agent polls `forge_get_approval_status` until the status is `executed` (with the result),
   `rejected`, `expired` or `failed` (with the refusal).
3. **Unavailable**: `{"unavailable": "backend", "reason": ...}` when the miForge backend cannot be
   reached. The MCP server never raises on a dead backend.

## How it is built

- The MCP server is a separate process (`python -m mcp_server`) that reaches miForge **only over its
  REST API**. It has no database, no Redis, no volumes and no graphics card, so every agent call goes
  through the same API, validation and approval gate as everything else.
- It sends `X-Miforge-Agent: agent:forge-mcp` (the `MCP_AGENT_IDENTITY` setting) on every request,
  which is what marks the call as an agent's. Agents cannot change it.
- Every tool call is logged as one structured line: tool, identity, a digest of the arguments
  (secrets redacted), status and duration.

## Connecting an agent

The server speaks **streamable HTTP** on port 8765 at the path `/mcp`. Every request except
`/health` must carry the bearer token:

```text
Authorization: Bearer <MCP_AUTH_TOKEN>
```

The server **refuses to start** without a token. Generate a long random one and keep it secret:
`MCP_AUTH_TOKEN` in Compose's `.env`, or `MCP_BEARER_TOKEN` in the `miforge-secrets` Secret in
Kubernetes.

A typical MCP client configuration looks like this (the exact format depends on your client):

```json
{
  "mcpServers": {
    "miforge": {
      "type": "http",
      "url": "https://mcp-forge.example.com/mcp",
      "headers": {"Authorization": "Bearer YOUR_TOKEN"}
    }
  }
}
```

With Docker Compose on the same machine, the address is `http://127.0.0.1:8765/mcp`.

`GET /health` (no token) reports whether the MCP server can reach the backend.

## Before you report a lens result after a miForge change

A lens from miWorkbench (a Jacobian lens, J-Lens) holds only for the weights it was fitted on.
After miForge changes a model (a run, a merge, an adapter, an attached run), an agent checks, in
this order, before it reports a lens result:

1. **Where the weights changed:** `forge_get_checkpoint_lineage` (or `forge_get_tree`). Each node
   carries `stale_lens_boundary`: true where its weights differ from its parent's, with
   `stale_lens_reason` and `stale_lens_sentence`; null with `not_compared` when no comparison was
   possible, which is not a pass.
2. **Which weights these are:** `forge_get_checkpoint` (or `forge_get_adapter`, `forge_get_run`
   for an attached run) answers `weights_identity`.
3. **Whether the lens still holds:** in miServer, through miWorkbench's MCP server,
   `miserver_get_jlens_lens` or `miserver_status` shows the lens's recorded identity and whether
   it is stale for the weights served now. A differing field means stale; a field the lens never
   recorded means not checked; neither is a pass.

Before an attach, `forge_jlens_impact` lists the armed watchlists and active J-Lens profiles in
miServer that the attach will make stale; every attach approval's summary carries the same list
as `jlens_impact`. `forge_howto` with the topic `jlens` says the same in brief.

## Repair a stale lens layer with WSP

When a lens layer no longer reads the model well (its fidelity dropped after the weights changed,
or it was never good at one layer), an agent can ask for a weight-space programming (WSP) repair of
that layer instead of a refit. The operator turns it on first: the setting `wsp_jlens_enabled`
(`forge_get_settings` shows it).

1. **The bundle:** miWorkbench exports the lens as a `jlens_layers` bundle (a watchlist as a
   `jlens_watchlist` bundle) and the operator imports it in miForge.
2. **What may be done:** `forge_list_providers` lists `operations_by_kind`: a `jlens_layers`
   bundle admits `inspect` and `repair` only (miForge never creates a lens), a `jlens_watchlist`
   all three.
3. **Look first:** `forge_wsp_inspect_weights` answers, per lens layer, its distance from the
   identity (from the logit lens) and its condition number; for a watchlist, the cosines between
   concept directions per layer and the thresholds.
4. **Check the body, then start:** `forge_wsp_validate_run`, then `forge_wsp_start_run`, with the
   bundle, `kind: repair`, the editor endpoint and the held-out sets. Name the kind's observation
   tools if wanted (`lens_fidelity` for a lens; `watchlist_rates` and `direction_overlap` for a
   watchlist); a lens run naming a probe's tool, or another kind's, is refused. A `jlens_layers`
   repair may name `target_weights_identity`: it must match the identity the bundle's activations
   were captured on, or the start is refused `wsp_activation_identity_mismatch` and nothing is
   queued. The editor may not be the endpoint serving the lensed model (`wsp_editor_is_subject`).
5. **Read the result:** `forge_wsp_get_run` shows the verdict. A lens is judged on readout
   fidelity (KL against the model's output, and top-1 agreement) against the parent, a
   size-matched random edit, a refit lens and the logit lens; it is `improved` only when it beats
   the random edit and the best of the two baselines. A lens candidate's document carries
   `regate`: `bit_identical_layers`, `edited_layers` and `full_gate_required`, which tell
   miWorkbench which layers to gate again before the repaired lens is used.

A patch that changes anything outside the kind's editable set (the `lens_layer.<n>` matrices; a
watchlist's directions and thresholds) is refused `wsp_patch_outside_editable_set`.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `MIFORGE_API_URL` | `http://localhost:8000` | Where the backend is. |
| `MCP_AUTH_TOKEN` | none (required) | The bearer token. |
| `MCP_AGENT_IDENTITY` | `agent:forge-mcp` | The identity sent to the backend. |
| `MCP_PORT` | `8765` | The listening port. |
| `MCP_TOOL_CATEGORIES` | all ten | Which categories to register, comma-separated. |

## Turning agent access off

Scale the MCP server to zero replicas (or stop the `mcp` Compose service). Nothing else is affected.

## Safety, in one paragraph

An agent can read and plan freely. It cannot start graphics-card work, attach to miServer, delete, or
change a setting without you approving that exact request, once, within 24 hours. It cannot approve
its own requests. Stopping a run or a chain is never gated. Details are in
[Approvals](../operators/approvals.md).
