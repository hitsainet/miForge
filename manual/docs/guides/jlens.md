---
title: Lenses and the weights identity
description: How a lens is checked against the weights it was fitted on, the weights identity miForge shows, the lens boundary on the checkpoint tree, and what miForge never does.
---

# Lenses and the weights identity

A **lens** (a J-lens, fitted in miWorkbench) reads a model's internal states. It holds only for
the weights it was fitted on. Once miForge trains, merges or applies an adapter, the weights are
different, and a lens fitted on the old ones may no longer hold.

## What a lens is checked against

A lens is checked **by identity, not by an event**. When the lens is fitted, the app that fits it
records the identity of the weights it was fitted on. Later, the app that holds the lens
compares that recorded identity with the identity of the weights loaded now:

- **a field differs**: the lens is **stale** for these weights;
- **the lens recorded a field as unknown**: the lens is **not checked**, which is never a pass;
- **every field is equal**: the lens matches.

All three apps (miWorkbench, miServer and miForge) state the identity in the same shape and run
the same comparison over the same shared cases. Nothing waits for a message saying that weights
changed.

## Weights identity

miForge shows the weights identity of every checkpoint, adapter and merged checkpoint it writes,
and of a run attached to miServer. It is on the manifest view of the **Checkpoints** screen, on
an attached run's page, and in the answers of the agent tools that read a checkpoint, an
adapter, a merge or a run. Every value comes from the artifact's own manifest; nothing is
guessed.

| Field | What it says |
|---|---|
| `repo_id` | The model the weights belong to: a checkpoint's base model, an adapter's model, or the model miServer is serving. |
| `revision` | The Hub commit the weights were downloaded at. Not recorded for miForge's own artifacts: their weights hash names them. |
| `quantization` | The quantization the weights were loaded at. None for miForge's artifacts, which are written unquantized. |
| `dtype` | The data type the weights are stored in, from the checkpoint's `config.json`, when it states one. |
| `origin` | Where the weights came from: a miForge checkpoint, a merge, an adapter, or miServer's resident model trained in place. |
| `weights_sha256` | The SHA-256 (Secure Hash Algorithm, 256-bit) hash of the weights, from the manifest. |
| `base` | What an adapter applies to: its base model's name and, for a checkpoint base, that checkpoint's manifest hash. |
| `commits_since_load` | How many weight commits miServer has applied since it loaded the model. An attached run's are **counted, not hashed**. |
| `unrecorded` | For each field that is empty, the reason it is empty. |

**A field that is not recorded is shown with its reason, never filled in.** An adapter trained
on a Hub base model shows its base revision as not recorded, because no manifest records which
Hub commit the base was downloaded at.

## Lens boundaries on the checkpoint tree

On the **Checkpoints** screen, and in a checkpoint's lineage, each checkpoint whose weights
differ from its parent's carries a **lens boundary** mark: a lens fitted on the parent does not
hold for this checkpoint. The mark is a label with the reason in words:

| Mark | Meaning |
|---|---|
| Lens boundary: trained | Trained from its parent: the weights hashes differ. |
| Lens boundary: adapter merged | An adapter was merged into its parent's weights. |
| Lens boundary: adapter applied | An adapter: its weights apply on top of its base model. |
| Lens boundary: trained from the base model | The first saved checkpoint of a run, trained from the base model. |
| Lens boundary: not compared | The parent could not be read, or no comparison is possible (a run's starting save at step 0). Not a pass. |
| (no mark) | Saved again with identical weights: a lens that held for the parent still holds. |

The lineage and the tree compute the boundary from the same manifests, so they always agree.

## What an attach makes stale

An attached run trains the weights miServer is serving. Every lens fitted on those weights stops
holding once the first changed weight is served, so miServer marks each armed watchlist and each
active J-Lens intervention profile that uses such a lens as stale.

Before you press **Attach and start** on New run, or **Continue from the last save** on an
attached run, miForge reads that list from miServer and shows it above the button in the panel
**Lenses this attach makes stale** (marked with a microscope icon, as miServer's J-Lens screens
are): each watchlist's and profile's name, its lens and the lens's SHA-256 digest, and when it was
read. **Refresh** reads it again, and the help link beside it leads here. The same list is stored on
the approval an agent's attach request files (`jlens_impact` in its summary), so you see what the agent's attach would make stale when
you decide. An agent reads it with `forge_jlens_impact`.

### The impact answer

The panel, the approval summary and `forge_jlens_impact` all show one answer, read from miServer
by `GET /api/v1/jlens/impact`. It has a `state` of one of two values:

| `state` | Meaning |
|---|---|
| `known` | miServer answered. `watchlists` and `profiles` list what goes stale (each with `id`, `name`, `lens_slug`, `lens_sha256`; a profile also its `primitive`). Empty lists mean nothing is armed or active, so no lens result goes stale. |
| `unknown` | miForge could not read miServer. `watchlists` and `profiles` are `null`, not empty lists, and `reason` says why. |

The `reason` of an `unknown` answer is one of:

| `reason` | Why |
|---|---|
| `miserver_not_configured` | `MISERVER_BASE_URL` is not set. |
| `miserver_unreachable` | miServer did not answer. |
| `miserver_refused` | miServer refused the read; when it names its own code, the reason is `miserver_refused:<code>`. |
| `miserver_contract_invalid` | The answer does not match miServer's published contract, which miForge vendors. |
| `miserver_jlens_status_incomplete` | miServer answered without its list of watchlists or of profiles. A missing list is not an empty one. |

Every answer also carries `observed_at` (when it was read) and a `sentence` in plain words. It
copies names, lens slugs and digests only: never a threshold, a direction or prompt text, and
never a claim that a lens is fresh.

An **unknown** answer (shown in amber) is not "nothing goes stale": staleness is still enforced in miServer and miWorkbench, and the
attach can still go ahead. Nothing here clears a lens; reloading the original weights in miServer
is what makes them current again.

## Watch a run's watchlist scores

A run can score its own model on an exported J-Lens watchlist while it trains.
Add a **Watchlist** block on New run (or `watchlist` in the run definition):

| Field | What it is |
|---|---|
| Hand-off route, lens route | The exported hand-off document and the lens file it names. Read **once** at run start and pinned by sha256. |
| Watchlist | The watchlist's name in the hand-off. |
| Sample part, split, size, seed | The imported part the prompts are drawn from. The same seed draws the same prompts at every boundary. |
| Cadence | `test` or `retention`: which boundaries score the watchlist. |

The run page draws one line per concept on its own chart: the scale is a lens-logit
difference, unbounded, never the 0-to-1 test scale. A **hollow** point was read through a lens
that does not describe these weights; after the first optimizer step every point is hollow, and
the legend names the lens. A **square** is an ad-hoc score from Evaluate now, which no stop
condition reads. Evaluate now does not score the watchlist itself (the run's weights are in the
training worker): it answers `pending`, and the run scores it at its next boundary, or
`refused` with the reason (for example `watchlist_run_not_training` for a finished run).

The watchlist's calibration scope must be `all` or `prompt` (a run's sample is prompts only);
`response` and `last_user` are refused at run start with `watchlist_scope_unsupported`. Every
position is scored, the BOS token included when the watchlist's test vectors start with it.

The stop condition `watchlist_limit` takes `concept`, `bound`, `direction` (`above` or `below`)
and `consecutive_boundaries`, and ends the run when that many cadenced scores in a row are beyond
the bound (strictly; the step-0 baseline never counts). On New run, `concept` is the token as the
watchlist lists it, or `#N` for its index; through the API it is the token (a string) or the
index (a number). It is checked when the run is defined and again when the run starts. A chain
never advances on it.

If no activation source is configured, or the hand-off or lens cannot be pinned, the run
records the refusal **once**, by code, and trains on without scores. A resumed run re-reads the
exports and refuses `watchlist_changed_since_start` if they changed. No prompt text is stored:
the sample is named by part, split, size, seed and a digest. Agents read the same series with
`forge_get_watchlist_scores`.

## Folding an intervention into the weights

A **fold** writes a J-Lens intervention that miServer serves as a hook into the weights themselves:
a new checkpoint, with no hook. Beside it miForge writes a **folded control**, made the same way
from the control directions the intervention record holds. The base checkpoint is never changed.
Open **Folds** in the sidebar, or use the `folds` tools (`forge_plan_fold`, `forge_request_fold`,
`forge_list_folds`, `forge_get_fold`, `forge_fold_equivalence_phase`).

### The plan

The plan changes nothing. It reads, now, and refuses by name:

- **The gate.** Only a gate recorded in miWorkbench with the decision exactly GO (go ahead),
  bound to this lens, folds. An override never does, and a request cannot claim a gate: the
  request names only the base checkpoint, the lens, the intervention record and the served
  profile.
- **The control.** The intervention record must carry its control.
- **The lens.** miForge fetches the lens the profile names from the Hugging Face Hub and checks
  its SHA-256 digest against the profile's. A different file, or a profile with no digest,
  refuses.
- **The identity.** The lens's recorded weights identity must match the base's.
- **Foldability.** The profile must be writable as a change of existing weights; every condition
  it fails is listed.

### The request and the equivalence session

**Fold** (or `forge_request_fold`) sends the same request. An agent's request waits in Approvals
as *Fold a J-Lens intervention into new weights*; the card shows the plan and what would go stale
in miServer. A written fold is **unproven** until its equivalence session passes: the phases the
plan lists, each scored through miServer in the state it names. An unproven fold cannot be
published or used as a run's base.

Open a written fold's **Session** from the Folds list (or call `forge_fold_equivalence_phase`). The
phases run in order, and only the next one is offered:

1. **floor**, twice: the base loaded, no J-Lens profile active. The first scoring takes the prompt
   set (the minimal pairs, each a prompt and the token ids its next token is compared over, at most
   20) and its dataset version; it is fixed for the session. Reload the base in miServer before the
   second: the reload must show in miServer's served identity (`loaded_at`), or the phase refuses.
   The two scorings' largest difference is the **noise floor**; the **tolerance** is ten times it.
2. **reference**: the base with exactly the fold's profile active.
3. **candidate**: the fold loaded, no profile active.
4. **candidate_control**: the folded control loaded, no profile active.
5. **non_vacuity**: the base loaded again, no profile active (the floor's first scoring is reused).

Before each phase miForge reads miServer's status. If the loaded weights or the active profiles
are not the phase's, the phase is refused (`fold_phase_state_mismatch`) and nothing is scored; a
phase out of order is refused `fold_phase_out_of_order`. The last phase writes the **fold report**
and marks the fold **proven** only when every prompt agrees within the tolerance, every greedy
decode is identical, and the base differs from the reference by more than three times the
tolerance (so a fold that changes nothing cannot pass). The report also states the fold's effect in
excess of the folded control's. A **failed** fold keeps its report and is never handed on; a new
session is a new fold. The folded control is never handed on either.

## What miForge never does

- **It never clears, resets or refreshes a lens**, in miWorkbench or in miServer, and no miForge
  answer claims that a lens is fresh.
- **It sends no announcement** when weights change. There is nothing to subscribe to: the
  identity is the record.
- **It never loads weights into miServer on its own.** The one load it ever sends is an attached
  run restoring the checkpoint it saved before a weight commit that could not complete, and that
  run waited for the operator's approval before it started.

## Repair a lens or watchlist

miForge can repair a lens layer, or a watchlist's directions and thresholds, with a weight-space
programming (WSP) run, when the operator setting `wsp_jlens_enabled` is on. miWorkbench exports the
lens as a bundle (`jlens_layers` or `jlens_watchlist`), the operator imports it, and a WSP run
edits only what that kind allows: the lens matrices of a layers bundle; the concept directions and
thresholds of a watchlist, never its lens. A lens is repaired or inspected here, never created.

Before a lens repair starts, miForge checks that the editor endpoint is not serving the model the
lens reads, that a real-usage split is not used as practice, and, when the run names the weights
the repaired lens is for, that they are the weights its activations were captured on. A refused
start queues nothing.

The verdict compares the candidate with its parent, a random edit of the same size, a refit lens
and the logit lens (for a watchlist: a diff-of-means refit and a threshold re-cut). It is
`improved` only when the candidate beats both the random edit and the best baseline. The run page
shows each comparison as a table, and the layers the repair left bit-identical, so miWorkbench
knows which layers to gate again. The agent recipe is in
[The MCP server](../integrations/mcp-server.md#repair-a-stale-lens-layer-with-wsp).

## Before you report a lens result

After any miForge change to a model (a run, a merge, an adapter), compare the lens's recorded
weights identity with the identity of the weights now served, field by field. Report a result
only when they match. A differing field means the lens is stale for these weights; a field the
lens never recorded means the result is not checked.

The recipe for an agent, step by step, is in
[The MCP server](../integrations/mcp-server.md#before-you-report-a-lens-result-after-a-miforge-change).
