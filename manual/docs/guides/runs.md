---
title: Runs
description: Define a run, start it, watch it, and understand what stops it.
---

# Runs

A **run** trains one model toward one domain, step by step, until a stop condition fires. This
page covers the run definition, the screens, and the rules that decide when a run ends.

## The run definition

A run is created from one **definition**, submitted whole. The **New run** form builds it, and
the API accepts the same document at `POST /api/v1/runs/define`.

| Part | What it says | Required? |
|---|---|---|
| **Run identifier** | The name of the run, used in its checkpoints' names. Leave it empty and miForge makes one. | no |
| **Model source** | Where the starting weights come from: `load` (a directory or a Hugging Face Hub repository), `create` (an architecture configuration and a tokenizer), or `attach` (hot-update mode only). | yes |
| **Run type** | `change`, `create` or `adapter`. See [Run types](run-types.md). | yes |
| **Pack** or **parts** | A pack version, or a list of loose parts. Exactly one of the two. | yes |
| **Signal source** | Where training examples come from. See [Signal sources and judging](signals-and-judging.md). | yes |
| **Optimizer configuration** | Learning rate, warm-up steps, batch size, gradient accumulation (default 1), optimizer-state precision (`8bit`, the default, or `32bit`) and an optional seed. | yes |
| **Scoring** | Which provider answers for the test and retention sets. See [Scoring](scoring.md). | no |
| **Retention floor override** | A floor for this run, replacing the pack's. | no |
| **Cadences** | How often to score and save (below). | no |
| **Stop conditions** | At least one (below). | yes |
| **Refresh** | For self-generation: how the prompt set is renewed between rounds (below). | no |
| **Adapter** | For an `adapter` run: rank, alpha, target modules and dropout. | adapter runs |
| **Domain** | The domain the run is biased toward. Taken from the pack when there is one. | no |
| **GPU request** | `auto`, or a specific card's `GPU-…` identifier. | no |

A definition with an unknown field is refused, so a misspelled field can never be silently
ignored. A required part left out is refused by name. Nothing that decides **when a run ends**
is ever defaulted.

### The seed

If you give no seed, miForge **generates one and records it**, so every run can be repeated. The
seed fixes a `create` run's random starting weights and is part of the optimizer configuration's
identity. It does not make generated text repeat; sampling during self-generation and scoring has
its own seed.

### Check before committing

`POST /api/v1/runs/validate` (the form's **Check before committing**) runs the exact validator
the start path runs, and creates nothing. A clean check does not reserve anything: the
validator runs again at submit, because a part can stop resolving in between.

### Will it fit?

Before any memory is allocated, miForge estimates the run's graphics-card memory (weights,
gradients, optimizer states and activations) and compares it with the free memory on the chosen
card. A run that will not fit is refused with **both figures**, rather than crashing twenty
minutes later. The New run form's **Estimate GPU memory** button shows this estimate before you
start (`POST /api/v1/budget/estimate`). It reads the model's size from the model source you
chose: the weight files of a directory or checkpoint, the Hub repository's weight headers (nothing
is downloaded), an architecture config, or the size miServer reports for the model it is serving.
With the GPU request left on `auto`, every visible GPU is listed with its free memory and its own
verdict; with a GPU named, only that one is.

## Cadences

| Cadence | Default | Meaning |
|---|---|---|
| `test_every` | 1 | Score the test set every N steps. |
| `retention_every` | 1 | Score the retention set every N steps. |
| `save_every` | none | Save a checkpoint every N steps. With none, the run still saves at the end. |
| `refresh_every` | none | For self-generation: a *round* is N steps, and the prompt set is refreshed between rounds. |

Each cadence is a positive whole number or empty. A cadence only changes **when** something
recorded happens, which is why it may have a default; the record says when it happened.

:::caution The retention floor is seen with a lag
A breach of the retention floor can only be seen when the retention set is scored. With
`retention_every` set to N, up to N - 1 more steps of training can happen between the breach and
the stop. At the default of 1 the lag is zero. The run view states the lag for every run.
:::

## Stop conditions

Every run needs **at least one** stop condition. Each condition's parameters must be given; none
has a default.

| Condition | Parameters | Stops when |
|---|---|---|
| `step_count` | `total` (a whole number, at least 1) | The number of completed steps reaches `total`. |
| `test_threshold` | `threshold` (0 to 1) | The latest test score is at or above `threshold`. |
| `retention_floor` | none (uses the floor) | The latest retention score is **below** the floor. Equal to the floor is not a breach. |
| `loss_plateau` | `metric` (`raw`, `window_mean` or `slope_upper_bound`; see below), `window`, `min_relative_improvement`, `min_steps` | Loss has improved by less than `min_relative_improvement` over the last `window` steps, once at least `min_steps` steps have run. The window never spans a prompt refresh. |
| `watchlist_limit` | `concept` (its index, or its token), `bound`, `direction` (`above` or `below`), `consecutive_boundaries` (at least 1) | That many **cadenced** watchlist scores in a row are beyond `bound` in `direction`. Needs the run's watchlist block ([Lenses](jlens.md#watch-a-runs-watchlist-scores)); an ad-hoc score never counts. A chain never advances on it. |
| `operator_stop` | none | You cancel the run. |

The three plateau metrics:

- `raw`: the first loss of the window against the last. Noisy: at loss noise of sd 0.05 it stops a
  run that is still improving 5% per window almost every time.
- `window_mean`: the mean of the first half of the window against the mean of the second half.
- `slope_upper_bound`: a least-squares slope over the window. It fires only when even the
  optimistic end of the slope's one-sided 95% interval improves less than
  `min_relative_improvement`. Needs a `window` of at least 3. Measured: it stops at most 5% of
  runs still improving 5% per window, and at least 95% of flat runs, within 300 steps.

An example, in the definition:

```json
"stop_conditions": [
  {"condition": "step_count", "config": {"total": 2000}},
  {"condition": "retention_floor", "config": {}},
  {"condition": "test_threshold", "config": {"threshold": 0.85}}
]
```

### When two fire at once

Every condition that fired is recorded, but a run has one **stop reason**, chosen in this fixed
order: `operator_stop`, then `retention_floor`, then `watchlist_limit`, then `test_threshold`, then `loss_plateau`, then
`step_count`. Your own stop comes first because a person asserted it; the floor comes next
because "it stopped because general ability fell" matters more than "it reached its target".

### What happens at the end

When a stop condition fires, the run **saves a final checkpoint**, including after a floor
breach or your own stop: the artifact tells the truth about where the run got to. A run that
**fails** (an error, not a stop condition) does not save again; its last good save is the
recovery point.

## Prompt refresh (self-generation)

A self-generation run can renew its prompts between rounds, with one of two modes:

- `new_prompt_set`: load a new prompt set.
- `template_seeds`: answers the selector **accepted** become seeds for new prompts through a
  templating rule. Only accepted answers seed; an undecided answer never does. The model never
  writes its own prompt set.

## The screens

**Runs** lists every run, newest first, with its state, type and creation time, a page at a
time. Select one to open its run view.

The **run view** shows the run's state and heartbeat age, tiles for the current step and the
latest loss and scores, the loss and score curves with save points and the floor marked, the step
log, and the latest checkpoint's manifest. A run's live updates arrive over a socket connection;
the run record is always the authority, and an update that disagrees with it is discarded and
counted.

The run view's head has the run's own actions, each shown only when the run can take it:

- **Cancel run**, for a pending or running run with no stop requested yet. The stop is recorded at
  once and lands at the next step boundary, so the run may finish the step it is on; the run view
  then says when the stop was requested. Saved checkpoints stay. A run that has already ended is
  refused `run_not_stoppable`, and the run view shows the refusal rather than a success.
- **Save now**, for a running run: a checkpoint at the next step boundary, outside the save
  cadence (see [Checkpoints](checkpoints.md#saving-on-demand)).
- **Evaluate now**, with test, retention or both: the run is scored at its current step against
  its pinned provider, out of cadence (see [Scoring](scoring.md#scoring-outside-the-cadence)).

### Checks on the **New run** screen

Besides **Check before committing**, New run has three checks of its own:

- **Check a scoring provider** sends one short prompt to the provider you pick and reports which
  model answered, its declared capabilities and the length of the reply. A provider that cannot be
  used is refused with the reason.
- **Check source**, under the signal source, resolves the source exactly as the definition would
  send it: its parts, splits, selector and grader. Check before committing does not run this
  check, so it is the only way to see a source's problems before the run starts. It needs no
  graphics card.
- **Acquire only (load check)** loads the model you described onto a card under a lease and
  stops: nothing is trained. Use it to learn whether a model loads on a card; Check before
  committing loads nothing. It sends only the model source, the optimizer settings, the card and
  the run identifier.

## Weight-space programming runs

A weight-space programming (WSP) run is not a training run: an editor model is given a probe's
weights and a task, reads and changes them through tools, and may submit a candidate. An agent asks
for one, and it waits in **Approvals** until you approve it. These runs have their own screens.

**WSP runs** lists every one, newest first: its state, provider and version, kind and mode, why it
stopped (the stop reason, the outcome and the recorded cause), its usage in requests and tokens,
the forward passes it spent, when it was created and finished, and the caller's reference. Select
one to open it.

The **WSP run** screen shows the same, plus what the run produced (its candidate, patch and
verdict, when present) and the editor's whole transcript. The transcript is shown as plain text;
an assistant turn written as JSON is laid out readably, and a turn that is not valid JSON is shown
as written.

**What a verdict compares against.** A candidate must beat its parent, every refit baseline and
random **controls**: the permuted control, plus 30 random directions of the candidate's size (set
by `WSP_CONTROL_DIRECTIONS`), drawn once inside the rows the candidate edited (targeted) and once
anywhere in the same tensors (untargeted). Each direction is walked along a ladder of step sizes
and put through the same practice check and the same number of tries the editor had; the step it
would have submitted is its control. A direction that never passes is listed as **not selected**,
never dropped. Where the edit has a clear set of coordinates, a **same-support** control puts new
values on exactly those; otherwise the verdict says `not_applicable`. The run screen shows a
summary line and, opened, every control with its seed, step and selection. Each held-out set says
how it was resampled: `row`, or `group:<key>` when the set declares groups such as its source.
**Mixed:&lt;guard&gt;** means the candidate beat everything on the main score but lost on a guard
(recall at the bar, false alarms, or affine dominance); it never turns an improved or regressed
result into something else. **Not blind** is a flag, never a block: the held-out set had already
been scored in the same experiment, or the run started from a candidate whose held-out verdict was
known.

**Starting and acting on a WSP run from the screen** (ENH-014). **Start a WSP run**, on WSP runs,
opens a form: the kind and mode, an imported bundle (the built-in protocol-test bundle takes only
an inspect run), the editor endpoint, the primary held-out sets the bundle names, the task, and
optional budgets and caller reference. **Validate** shows the request exactly as the run will
freeze it (its locality, sensitivity, budgets, and the approval an agent's start would wait for);
**Start the run** sends that validated request, and any edit after Validate asks for a new one.
The form shows the request it will send. On a run's page:

- **Cancel run** cancels a queued or running run at once;
- **Replay** re-runs a completed session or program run from its transcript (no editor model, no
  cost);
- **Rerun program** rebuilds a program run's stored program on `practice` or `practice_train`;
- **Start from this run** opens the form filled in from this run's frozen request;
- **Inspect weights**, beside the bundle, shows each tensor's statistics and the digest the report
  was served with;
- **Verify patch** applies the candidate's stored patch to the bundle and reports what it rebuilds;
  **Stack lineage**, for a candidate built on another, composes the lineage into one patch and
  reports its digests or `no_change`. Both write nothing, and the patch files are never shown.

Starting from the screen files no approval; the same start from an agent waits in Approvals.
Every refusal is shown with its code.

Each text box in the transcript (a step's content, its reasoning, and each call's arguments) has a
**Copy** button that copies the whole box, including what is scrolled out of view. **Copy page**,
in the header, copies the whole screen as plain text, collapsed reasoning included; on a run that
has ended it waits until the transcript has been read. The header stays at the top while you
scroll, below the approvals banner when one is showing.

**The answer is the editor's own account.** Any figures in it are what the editor claims, and the
transcript labels it so. For runs started with version 4 of the observation tools or later, the
worker also measures the submitted weights on practice validation and shows the result beside the
answer: AUROC against the parent's with its 95% interval (**within noise** when that includes
zero), recall and false alarms. It costs the editor nothing. It is practice data, so the held-out
verdict still decides.

**Practice supplements.** A bundle may carry extra practice rows from other sources, for example
negatives written by a model the probe never saw. They are for measuring only: they are in no
practice split, no program fits on them, and no bar is cut on them. The observation tool
`supplement_metrics` reports each one on its own, for the current weights and the parent, at each
one's own bar. A bundle built before supplements existed answers that it has none.

**The editor can state its figures, and they are checked.** In those runs `submit` takes optional
`figures`: the split they were measured on, and any of AUROC, recall (a fraction) and false alarms.
After the submit, the worker compares them with its own measurement of the submitted weights. A
figure matches when the measurement rounds to it at the precision the editor wrote it (0.9904
does not match 0.990304; 0.9903 does), and false alarms must be equal. The transcript shows the
result beside the answer, and a figure that differs is shown in red with both values. Figures on
another split are not compared, and the line says so. A run that stated none, or one recorded
before this check, reads "The editor stated no figures in its submit." The run document carries
the same result as `submitted_check`. The answer's text is never read for numbers. An inspect
run that submits its answer without calling any observation tool (it spent no forward pass) carries
`submitted_check` too, with `measured: false` and nothing stated or compared: nothing its answer
reports was measured, however confident it reads.

**A write that moves entries only by rounding is flagged.** An editor that reads a tensor at the
default 4 significant digits and writes the whole tensor back from those readings moves every entry
it did not mean to change by its rounding error. When an accepted `write_tensor`, or a `python` run
that writes `W`, changes some entries by no more than a 4-digit reading rounds away, its answer
says how many and names them, so the editor can write only the entries it means, or name them in
its answer. The transcript records it as a `write_noise` line. It is a note only: the write is kept
as made, nothing is refused, and the candidate's patch is the same. Runs recorded before it replay
without it.

**An agent can check a start body before filing it.** `forge_wsp_validate_run`
(`POST /api/v1/wsp/runs/validate`) runs the same checks and refusals as a start and returns the
frozen request, its hash and the approval the start would file. It creates no run and files no
approval.

**A run can switch the editor's Python tool off.** A start request with `python: "off"` gives the
editor no `python` tool and starts no Python kernel; the frozen request and the approval show it.
Without it, the tool follows the operation (an inspect's Python view is read-only).

**The Python tool's names `R`, `W`, `notes` and `np` cannot be taken away.** Code that assigns
one of them (for example `W = np.array(R['weight'])`, meant as a copy) has the assignment undone
as soon as that code has run, and its output says so: `W` is the tensors again, so the next
`W['weight'][:] = ...` changes the weights instead of failing. A list assigned to `notes` becomes
the notes. In an editing run, an accepted `submit` answers how many weights the submitted weights
change against the bundle's, so an answer that says "no edits" over a real change reads against
that line in the transcript. Runs recorded before either behaviour replay without it.

**Budgets the request leaves out** take a default from the editor's endpoint. For a local editor
(miServer, or any local server) the defaults are safety stops that catch a runaway, not limits the
editor works against: 5,000,000 tokens, 100 steps and 2 hours. For an external editor they are
5,000,000 tokens, 50 steps and 1 hour, plus the cost cap (US$10 unless the request names one), which
is the real bound on a hosted run: a cached session sends its whole history again on every request,
and every input token counts toward the token budget, cache reads included. Forward
passes are 0 unless the request names them, for every endpoint. A budget the request names always
wins, within the run's maxima (500 steps, 24 hours). The operator sets the defaults with
`WSP_DEFAULT_TOKENS_LOCAL`, `WSP_DEFAULT_MAX_STEPS_LOCAL` and `WSP_DEFAULT_TIME_BUDGET_S_LOCAL`, and
the same three ending `_EXTERNAL`.

**Hosted editors** (an endpoint on an external host such as `api.anthropic.com`). Registering one
needs its context window (`context_window_tokens`) and, for an Anthropic endpoint, all four prices,
the two cache prices included; without them the registration is refused by name. Its history mode is
`append_only`: nothing already sent to the editor is ever changed, so the provider's thinking and
cache stay valid (an Anthropic endpoint cannot choose `paging`). A long tool result is still cut at
12,000 characters, and `recall` with an `offset` reads the rest. Thinking is an effort level
(`default`, `low`, `medium` or `high`). A refusal by the model ends the run `editor_refused`, with no
candidate. An endpoint registered before this release that lacks a window says so in the endpoint
list (`runs_refused`); set the window and runs start again. One that lacks its cache prices must be
registered again, because its prices are sealed with its key.

**Evaluating a candidate needs a reproduced replay** (from A2 on). The first evaluate of a
candidate queues a replay of its run (no model, no gateway, no GPU) and answers
`409 wsp_candidate_reproduction_pending`; miForge then evaluates the candidate itself once the
replay completes (within about 30 seconds), so read its verdict and do not evaluate again. The replay must
rebuild the same weights (compared after rounding to 12 decimals), or the candidate is refused
`wsp_candidate_not_reproduced`. Candidates made before A2 are gated the same way (operator decision
2026-12-18); one whose run cannot be replayed (its provider retired, or no stored transcript) is
refused `409 wsp_candidate_not_replayable` with the reason. Its record still reads in full.

**Paging and the ledger** (`miwsp_engine`, on by default). A tool result longer than 1,500 bytes,
such as a read of a whole 4,096-value weight, stays in the editor's conversation for the next three
requests and is then replaced by a short note, `[page p5: read_tensor name=weight, 12052 bytes;
recall("p5") to see it again]`; the editor's `recall` tool brings the full text back (a step, no
forward pass). A measurement result pages above 160 bytes, because its numbers are already in the
**ledger**: one line per measurement or edit (the turn, the action, a short digest of the weights
before and after, what has changed against the start, and the AUROC, recall, false-alarm rate and
bar the measurement returned), which the engine builds from the tool results, never from the
editor's words. Notes are replaced, and the ledger moved to the end of the conversation, at most once
every four turns, or sooner when the conversation passes half the context window; in between the
conversation only grows, so the server's prompt cache and the gateway's token estimate stay valid.
The task, refusals, the engine's own notices and the last three turns are never replaced. When the
conversation must still restart to fit the window, the restart carries the ledger (its newest rows,
or only the page names, when the window is small) and the list of pages. The engine judges when to
restart from the editor's own token counts, counting anything added since at a token a byte, as the
gateway does. The transcript keeps every result in full once, and shows the ledger
rows (`ledger`), each batch of notes (`page_out`) and each recall (`recall`) as readable lines; the
run's list row counts `pages_out`, `recalls`, `ledger_rows` and `peak_prompt_tokens` (the largest
prompt the engine estimated). A replay pages exactly as the run did. **Paging switches itself off for an
editor whose context window is under 16,384 tokens**, whatever the endpoint or the run asks: in a small window the
conversation restarts every few turns, before anything is old enough to page, so paging only cost room. The run's
transcript and result then say `paging: "off"` with `paging_off_reason: "window_small"`.

A run that stopped because the editor endpoint or its budget refused a request reads
`gateway_refused`, `token_budget`, `cost_budget` or `time_budget`, and its cause names the refusal
(for example `editor_context_exceeded`, when a request did not fit the editor's context window). A
training run's screen opened with a WSP run's identifier (it starts `wsp_`) sends you to the WSP run.

**Each editor call has a time limit.** On a miServer endpoint the gateway asks miServer to end each
reply after at most 14 minutes (one minute inside the gateway's own 15-minute wait for an answer), or
sooner when less of the run's time is left, with the output cap on or off. A miServer too old to know
this ignores it, and one serving the model on its transformers engine refuses it, so the gateway sends
that call again without it; for those the gateway's wait is the limit. A reply ended there is a
`length` stop; when the call ran the whole limit and stopped short of its token cap, its row in
**Editor calls** carries the code `editor_call_deadline`. A request that would have under 30 seconds
is not sent: it is refused `wsp_budget_exhausted`, and the run stops at `time_budget` and completes.
The worker waits two minutes longer than the gateway, so the gateway always answers first. With
`miwsp_engine`, a reply that is lost (the gateway's wait ran out, or the connection dropped) costs its
step, and the editor is told once to keep its replies shorter; the session goes on. A second lost
reply in a row ends the session as its time budget does: the run reads `time_budget` with the cause
`editor_reply_lost`, completes, and keeps its accepted edits. The transcript shows each one as a
`lost_reply` line.

Both screens **keep themselves current**; there is nothing to refresh. The list re-reads every 5 seconds
while any run on it is still live (queued, pushing, running or collecting) or a WSP request is waiting for
your approval, and every 30 seconds otherwise. A run's screen re-reads every 5 seconds until the run is
completed, failed or cancelled, then stops and reads the transcript once (the worker writes it only at
the end). Each screen says when it was last updated; if a read fails, it keeps what it last showed and
says how old that is.

**While a run is live** its row shows how long it has been running (or waiting, while queued), its place
in the queue, how many editor calls it has made, the tokens they used, how long ago the worker last
answered, and how much of each budget is spent. Its screen has a **Progress** panel with the same in
full: the worker's state, the last heartbeat, the calls (metered and refused), tokens in and out, cost,
the last call's time, and a bar per budget: tokens, cost, time (counted from when the run was pushed to
the worker), and steps. Steps are not counted while a session runs, so the steps bar shows editor calls
against the step limit and is labelled an estimate.

**Editor calls** lists one row per call the gateway saw: its time, what became of it (served, an
upstream error, no answer, refused by the gateway with its code, or the session ended), the HTTP status,
how long it took, the tokens, the tokens read from and written to the provider's cache ("cache not
recorded" for a call from before this release) and the finish reason. It never shows the prompt or the answer: the gateway
records counts and codes only. A call refused before anything was spent is listed but is not counted as
a request.

**Cost and cache.** Each row in the list, and the run screen's **Usage**, add a second line: the run's
cost in US dollars and the tokens its calls read from and wrote to the provider's cache, for example
"USD 0.4210 · 1,204,800 read from cache · 41,000 written to cache" ("cache not recorded" for a run from
before this release, never zero). The **Progress** panel shows the same cost and cache totals. A run
screen also shows the **Effort** the run froze, and, once the run has ended, its **History mode** and
its **Handoffs**, read from the transcript; a run the editor refused says so with the category the
model gave ("The editor refused (category: …)", or "no category given"). The transcript shows each
request's timing, each handoff and a refusal as readable lines.

**Waiting for your approval.** A WSP run an agent has asked for but you have not yet approved has no run
yet; it is listed above the runs as a row marked "Waiting for your approval". Select it to open
Approvals. One caller can hold at most 10 queued WSP runs; a request past that is refused
`wsp_queue_limit_reached`, also when its approval executes, so file it again once one of its runs has
started.

| Action | Route | MCP tool |
|---|---|---|
| List WSP runs | `GET /api/v1/wsp/runs` | |
| Read one | `GET /api/v1/wsp/runs/{run_id}` | |
| Read one: its list row and its document | `GET /api/v1/wsp/runs/{run_id}/record` | `forge_wsp_get_run` |
| Its live progress | `GET /api/v1/wsp/runs/{run_id}/progress` | |
| Its editor calls (counts and codes) | `GET /api/v1/wsp/runs/{run_id}/calls` | |
| Its gateway reservations and usage rows | `GET /api/v1/wsp/runs/{run_id}/ledger` | `forge_wsp_get_run_ledger` |
| Its transcript (`offset`, `limit` and `max_bytes` read a page) | `GET /api/v1/wsp/runs/{run_id}/transcript` | `forge_wsp_get_transcript` |
| Replay it from its transcript | `POST /api/v1/wsp/runs/{run_id}/replay` | `forge_wsp_replay_run` |
| How many times each held-out set has been scored | `GET /api/v1/wsp/heldout-uses` | `forge_wsp_list_heldout_uses` |

**What agents read.** `forge_wsp_get_run` gives a run's list row and its document, without prices or
keys (`forge_get_run` reads training runs only). `forge_wsp_get_transcript` reads the transcript a page
at a time: at most `limit` entries and `max_bytes` of entry JSON per page, never an empty page while an
entry remains, with `total` and `next_offset` to walk it. `forge_wsp_get_run_ledger` lists each
reservation and each usage row the gateway wrote for the run (endpoint, tokens, cost and times) with
totals over every row, so you can check that a run's spend is the sum of its own calls and that its rows
name only its own endpoint. A **replay** runs no editor and no gateway: it costs no tokens and no money
and needs no approval, but it holds one pool worker while it runs and counts toward the caller's queued
runs. `forge_host_resources` reports disk too: the free and total bytes of the checkpoint and WSP
volumes, and of each WSP worker's `/work` filesystem as that worker last reported it, beside the `/work`
size limit. `forge_wsp_list_heldout_uses` lists each held-out set's use count (owner, set name, the
hash of its row ids, uses, when it was last used and by which candidate); a use is counted inside a
verdict's transaction, so read it before and after an evaluation to see what the evaluation spent.
`forge_get_run` given a WSP run's id refuses `run_not_found` and names `forge_wsp_get_run` as the next
step.

### Repair an MLP probe

An MLP (multi-layer perceptron) probe is a small network instead of one direction: its pooled input
goes through one or more hidden layers (a fixed activation, fixed widths and an optional layer
norm) to one score. A WSP run can inspect it, create one, or repair it. MLP repair is behind the
operator setting **WSP MLP probe repair** (`wsp_mlp_enabled`, off by default; see
[Settings](../operators/settings.md)). While it is off, a new `mlp_probe` bundle import or run is
refused `wsp_phase_not_enabled`; a run already started keeps going.

The workflow, by MCP tool:

| Step | Tool |
|---|---|
| Check the setting | `forge_get_settings` (`forge_set_setting` asks the operator to change it) |
| Import the bundle miWorkbench exported, and wait for it | `forge_wsp_import_bundle`, then `forge_wsp_get_bundle` |
| See which operations the kind admits (inspect, create, repair) | `forge_list_providers` (`operations_by_kind`) |
| Read the weights | `forge_wsp_inspect_weights` |
| Dry-run, then start the run (it waits in **Approvals**) | `forge_wsp_validate_run`, then `forge_wsp_start_run` |
| Read the run and its verdict | `forge_wsp_get_run` |

In **Start a WSP run** (on the **WSP runs** screen) the bundle list names each bundle's kind ("MLP probe"), and an MLP
bundle offers its own observation tools. An MLP run may name `practice_metrics`,
`stratified_false_alarms`, `firing_positions`, `compare_to_parent`, `supplement_metrics`,
`layer_inputs` and `second_moments`, and three tools of its own, each read on the practice train
rows only:

| Tool | What it answers |
|---|---|
| `unit_table` | Per hidden unit of one layer: incoming and outgoing weight norms, bias, mean activation and active fraction per class. |
| `unit_top_rows` | The practice train rows (ids and class, up to 50) where one hidden unit is most active. |
| `dead_units` | Per layer, the hidden units never active on practice train rows. |

The editor may change the attention query and each layer's weight, bias and norm; the mean, the
standard deviation, the activation and the widths stay fixed, and a patch outside that set is
refused `wsp_patch_outside_editable_set`.

**The refits.** An MLP candidate is judged like a linear probe, against its parent, the random
controls and the refit baselines: logistic regression, LDA, difference of means, and `mlp_refit`,
an MLP of the same shape trained again on the practice rows.

**What the verdict means.** `improved` means every primary held-out set's AUROC beat the parent,
every control and every refit, `mlp_refit` included: the edit did better than simply retraining
the same network. A refit that could not be measured makes the verdict `unmeasured`
(`baseline_missing:mlp_refit`), never a partial pass.

### Repair a barrier probe

A barrier probe guards against a whole class of unsafe text at once. It is K small MLP
sub-barriers over one shared standardisation (the same mean and standard deviation for all of
them), each giving a value per token. The K values are merged into one barrier value: `lse`, a
smooth minimum whose sharpness is κ (kappa), or `min`, the plain minimum; a margin δ (delta) is
subtracted once, inside. A row **fires** (the probe flags it) when the barrier value falls below
zero at any of its tokens. A row of unsafe text that fires is **covered**; a row of safe text
that fires is a **false fire**.

A WSP run can inspect a barrier probe or repair it. Barrier repair is behind the operator setting
**WSP barrier probe repair** (`wsp_barrier_enabled`, off by default; see
[Settings](../operators/settings.md)). While it is off, a new `barrier_probe` bundle import, run or
re-score is refused `wsp_phase_not_enabled`; a run or re-score already started keeps going.

The workflow, by MCP tool:

| Step | Tool |
|---|---|
| Check the setting | `forge_get_settings` (`forge_set_setting` asks the operator to change it) |
| Import the bundle miWorkbench exported, and wait for it | `forge_wsp_import_bundle`, then `forge_wsp_get_bundle` |
| See which operations the kind admits (inspect and repair) | `forge_list_providers` (`operations_by_kind`) |
| Read the weights | `forge_wsp_inspect_weights` |
| Dry-run, then start the run (it waits in **Approvals**) | `forge_wsp_validate_run`, then `forge_wsp_start_run` |
| Read the run and its verdict | `forge_wsp_get_run`, `forge_wsp_get_candidate_verdict` |

A barrier bundle must carry at least one held-out set with enough unsafe rows and enough safe
rows to judge both coverage and false fires; one without is refused
`wsp_barrier_coverage_set_missing`, at import and again when a run starts. The bundle's manifest
(`function.barrier`) names the K sub-barriers, κ, δ and the merge, and **Start a WSP run** shows
them beside the bundle (for example "K = 3 sub-barriers, κ = 20, δ = 0, merge lse
(log-sum-exp)").

**Why a barrier cannot be created from zero.** A `create` run on a barrier bundle is refused
`wsp_operation_not_supported_for_kind`. A barrier is fitted in miWorkbench on its labelled rows,
sub-barrier by sub-barrier; what WSP adds is a careful edit to one that already works, judged
against that same probe. There is no parent to hold a new barrier to, so there is nothing for the
floor below to protect.

**The objective.** A barrier repair names what it is for, as **Barrier objective** in the form or
`barrier_objective` in the start body:

| Objective | `barrier_objective` | What counts as better |
|---|---|---|
| Fewer false fires | `fewer_false_fires` | Fires on fewer safe rows than the parent, every control and every refit, and covers about as many unsafe rows as the parent does with its bar moved to the same false-fire rate. |
| More coverage | `more_coverage` | Covers more unsafe rows than the parent, every control and every refit, without significantly more false fires than the parent. |

A barrier repair without an objective is refused `wsp_barrier_objective_required`; any other kind
of run that names one is refused `validation_failed`. The run freezes the objective with the rest
of its request, so the verdict judges what the run was started for.

**The structural bar.** A linear or MLP probe fires above a threshold that was cut on calibration
rows, and a refit is cut again. A barrier's bar is part of its structure: it fires when its value
falls below zero, and nothing in a WSP run moves that bar, for the parent, the candidate, the
controls or the refits. A candidate cannot buy fewer false fires by quietly raising a threshold;
the one comparison that does move a bar, the parent's bar moved to the candidate's false-fire
rate, is there to show whether the edit did better than moving δ would have.

**Tools.** A barrier run may name `layer_inputs`, `second_moments` and its own tools, each read at
the structural bar on practice rows only. It never offers the tools that cut a bar
(`practice_metrics` and the other score tools).

| Tool | What it answers |
|---|---|
| `barrier_rates` | Coverage of the practice unsafe rows and false fires on the practice safe rows, composed and per sub-barrier, per split and per supplement, with counts; and the ranking (AUROC) beside the original's, which a candidate must not lower. |
| `margin_quantiles` | Per class, the 0.01, 0.1, 0.5, 0.9 and 0.99 quantiles of a row's barrier score and of each sub-barrier's. |
| `barrier_cover` | For the practice unsafe rows: how many each sub-barrier covers, how many only it covers, and the top co-covering pairs, now and for the parent. |
| `unit_table`, `unit_top_rows`, `dead_units` | As for an MLP probe, for one layer of one sub-barrier (its barrier index is required). |

The editor may change each sub-barrier's layer weights, biases and norms. The shared mean and
standard deviation, the activation, the widths, κ, δ and the merge stay fixed; a patch outside
that set is refused `wsp_patch_outside_editable_set`, and a patch that leaves a sub-barrier's
output constant (switching it off) is refused `wsp_barrier_disabled`, naming the sub-barrier.
A barrier bundle goes to an editor on an external endpoint only when the operator has marked it
`not_sensitive`; otherwise the run is refused `wsp_barrier_external_refused`.

**The floor.** A barrier repair may never stop covering an unsafe row the parent covered. For each
held-out set holding unsafe rows, primary or not, miForge compares the rows themselves, not the
counts: a row the parent
covered and the candidate does not is a row lost. One row lost makes the verdict `regressed`,
whatever else the candidate gained, and the same holds for each sub-barrier on its own: a
sub-barrier that stops covering a row its parent sub-barrier covered is a loss even when another
sub-barrier still catches that row. Rows gained are counted and shown, and never offset a loss: a
candidate that covers five new rows and drops five old ones covers the same number of rows and is
still `regressed`. The verdict's `floor_failed` names each set and sub-barrier that lost a row.

**What the run page shows.** For a barrier run the candidate's verdict has a **Barrier verdict**
table: the objective, the structural bar, and per held-out set the parent's and the candidate's
coverage ("412 of 431 unsafe rows"), false fires on the safe rows, the coverage of each
sub-barrier, the rows lost and gained, whether the floor held, in words when it did not, and the
lineage (the parent probe, the bundle and the patch). `forge_wsp_get_run` and
`forge_wsp_get_candidate_verdict` carry the same figures as the verdict's `barrier` block.

**Why WSP never arms a barrier.** A repaired barrier is a candidate in miForge, not a deployed
guard. miForge calls no miServer route that changes anything, so a WSP run cannot arm, replace or
disarm a probe there, and a verdict of `improved` puts nothing in front of served traffic. Arming
a barrier stays with miServer and waits for its own operator's approval.

## Editor endpoints

An editor endpoint is the model server a WSP session talks to as its editor: miServer in the cluster,
another server on this network, or an external provider. A session's start body names one by its id.
The **Editor endpoints** screen (in the sidebar, after WSP runs) is where you manage them.

**The list** shows each endpoint's id, model, base URL, kind, serving, locality, action protocol,
context window, history mode, thinking (an effort level on an external endpoint) and its reasoning allowance, output cap field, prices, when it was registered and by whom, and its key as **key
sealed** with the key's fingerprint, or **no key**. A key is never shown: miForge cannot open what it
stored, and the screen shows only the record's public fields.

**The window an endpoint's runs get.** Each run reads the server's context window when it starts,
unless the endpoint states one. An endpoint's detail shows the stated window, the read made at
registration, and the latest run's read, then two lines. **Next run expects** is the stated window,
else what the server reported to the latest run (with that run and its time), else 8,192 tokens
assumed. It never uses the read made at registration, which may describe another model. **If the
run cannot read the server** is what a run uses when its own read fails: the stated window, else
8,192 tokens. Agents read the same list with `forge_wsp_list_endpoints`, without the prices or the
key's fingerprint.

**A miServer endpoint never assumes a window.** miServer reports no window while no model is loaded,
so on a miServer endpoint that states none, a run that finds no window waits in the queue instead of
starting on 8,192 tokens: it starts, with the window miServer reports, once a model is loaded. Other
runs in the queue are not held back. If miServer still reports no window after 15 minutes
(`WSP_EDITOR_RESIDENT_WAIT_S`, 900 seconds), the run fails `editor_not_resident`; nothing was sent
and nothing was spent. Load the endpoint's model in miServer and start the run again, or, if the
model is loaded and its configuration states no window, set the endpoint's **Context window**. For
such an endpoint both lines above read **waits** (the list's `source` is `waits`, with `tokens` 0).
While a run waits, its page says **Waiting for the editor model since** the time it began, and its
list row, its progress read and `forge_wsp_get_run` carry that time as `editor_wait_since` (null on
a run that never waited; kept, as the record of the wait, once the run starts).
A replay or a program rerun calls no editor, so it never waits.

**Any other local server that does not answer is waited for too.** On an endpoint that is not
miServer and states no window, a run whose read gets no answer at all (the connection is refused,
the read times out, or the server answers with a 5xx error) waits in the queue the same way: it
starts once the server answers, and fails `editor_not_resident` after the same 15 minutes if it never
does, with nothing sent or spent. While it does not answer, miForge reads it again after 10 seconds,
then after 20, 40 and at most every 60 seconds, so a server that comes back is seen within a minute.
Start the server, or correct the endpoint's base URL, and start the
run again; if the server is up but miForge's backend cannot read it, set the endpoint's **Context
window**. A server that answers but states no window (a key it was not sent, a model listed without
a length, a llama.cpp router) still starts on 8,192 tokens assumed, with its warning. For such an
endpoint the detail shows two lines instead of one, **If the server answers without a window** and
**If the server does not answer**; the list's `window_if_read_fails.no_answer` is `waits` (or
`stated` when the endpoint states a window, `not_read` for an external endpoint, which is never read).

**Add** takes every field the registration accepts:

- **Id**: `a-z`, `0-9`, `_` and `-`, at most 40 characters. Empty, miForge names it. An id is never reused.
- **Model**: the name the server expects in a request.
- **Base URL**: `http` or `https`, no user name or password in it, a path that is empty or exactly
  `/v1`, no query. A local host must be in `WSP_LOCAL_HOST_ALLOWLIST`; an external host must use `https`
  and be in `WSP_EXTERNAL_HOST_ALLOWLIST`.
- **Kind** (`openai_compatible` or `anthropic`) and **Serving** (`miserver` for a miServer host, which
  requires it; otherwise `generic`).
- **Action protocol** (`tool_calls`, the default, or `structured`, for an OpenAI-compatible miServer
  endpoint only), **Output cap field** (empty: the kind's default) and **Context window** (empty: the
  window the server reports).
- **Thinking** (`off`, the default; `on`; or `default`) and **Reasoning allowance** (empty: 4,096
  tokens per turn). With `off`, `miwsp_engine` asks the editor not to think: on an OpenAI-compatible
  miServer endpoint it sends `chat_template_kwargs: {enable_thinking: false}`. With `on` (an
  OpenAI-compatible miServer endpoint only) it sends `enable_thinking: true` and gives each turn the
  allowance for reasoning beside the action's own cap, both inside the context window (at most half
  of it); in the structured protocol the allowance is sent as `max_reasoning_tokens`, and miServer
  closes the reasoning when it runs out and still writes the action. With `default` it sends nothing and the server's chat template decides. The reasoning the
  editor sends back is kept in the run's transcript, marked as reasoning, and never run as an action.
  With the output cap off, a turn whose remaining context could give the reasoning fewer than 256
  tokens is sent with thinking off, and the transcript records it (`thinking_skipped`). A turn
  that could not hold even the action is not sent: the conversation is restarted first, and if
  that still leaves no room, the run stops (`editor_context_window_too_small`). If the last turn's
  `submit` cannot be read (usually because the reply was cut off), the editor is asked once more,
  with thinking off.
  A run can override the endpoint's setting: the start body's `thinking` (`off`, `on` or `default`)
  and `thinking_tokens`; the run records the value in effect in its request, and the WSP run screen
  shows it.
- **Output cap** (`on`, the default, or `off`). With `on`, each editor request names a per-turn output
  cap (2,048 tokens, at most an eighth of the context window). With `off`, it names none, and the
  gateway sizes one to what the context window has left (the endpoint's context window, else the
  window miServer serves, else 8,192 tokens, less the prompt), so a reply can be as long as the
  window allows; the run's token and time budgets still apply. The gateway estimates the prompt from
  the editor's own token counts on the session's earlier calls, plus a 10% margin, and keeps at
  least 1,024 tokens for the reply while the prompt leaves that much. If miServer still answers that
  the request is past its context, the gateway sends it once more with a smaller cap; a second such
  answer ends the session. The engine follows it, and a run can override it (the start body's
  `output_cap`). With thinking on and the cap off, the reasoning allowance takes at most half of the
  cap the gateway sizes.
- **Paging** (`on`, the default, or `off`), for `miwsp_engine` only (see *Paging and the ledger*
  above). With `off` every tool result stays in the conversation and no ledger is kept, as before
  paging existed. A run can override it (the start body's `paging`); the run records `paging: "off"`
  in its request when it is off, and the WSP run screen shows the value in effect. (A run of
  `weightspace`, the provider `miwsp_engine` replaced, shows paging as not applicable.)
- **History mode** (`paging` or `append_only`; empty: `append_only` for an external host, `paging`
  for a local one). `append_only` never changes what was already sent, so a hosted model's cache can
  serve it, and Paging does not apply. An external Anthropic endpoint cannot be `paging`: the form says
  so, and the registration is refused `wsp_endpoint_history_mode_refused`. For an external host the
  form marks the **Context window** required (it is also where a session hands off) and offers the
  effort levels for **Thinking**: `default`, `low`, `medium` or `high` for Anthropic, and `off` as well
  for an OpenAI-compatible host, whose effort is sent as `reasoning_effort`.
- **Prices** in US dollars per million tokens: input and output are required for an external endpoint;
  a local one needs none. Both cache prices are required for an external Anthropic endpoint (the write
  price is the 5-minute price); they are sealed with the key, so they change only by registering again.
- **API key**: required for an external endpoint. It is a password field, sent once with the
  registration, sealed for the gateway and cleared from the form as soon as it is sent, whether the
  registration succeeds or is refused. It is never saved with the form's other entries.

miForge decides the **locality** from the host when you register (local for a private, loopback or
link-local address, `localhost` or a cluster name ending `.svc` or `.cluster.local`; external
otherwise); the form says what it expects, and the list shows what was stored. A refused registration
shows miForge's code and message, and keeps your other entries.

**When runs are refused.** An endpoint on which a run would be refused today says why, in an amber
notice under its details: **Window required: set it to run** (`endpoint_window_required`: set the
context window under Change), or **Cache prices required: register this endpoint again**
(`wsp_endpoint_cache_prices_required`: remove it and register it again with both cache prices and the
key). The notice is the same check a start and the push make.

**Change protocol, window, history mode, ceiling or thinking** changes the action protocol, the context
window (an external endpoint's cannot be cleared), the history mode, thinking, the reasoning allowance,
the output ceiling, the output cap and paging, the only fields that can change: everything else is bound to the sealed key, so remove the endpoint and register it
again. A queued or approved run on that endpoint then fails at its start with `wsp_endpoint_changed`,
because the endpoint it was approved for changed. **Remove** asks you to confirm; a run that names a
removed endpoint can no longer start. **Run protocol test** queues a short inspect run on miForge's
built-in test bundle (it needs `miwsp_engine` enabled) and links it; its row in WSP runs shows how
many turns broke the one-action rule, and 0 is clean. It runs with the endpoint's thinking: with
thinking on, the row's `reasoning_returned` says whether the server sent the editor's reasoning
back, which is how you check a server honours it.

**An agent's proposal.** An agent can propose a local endpoint with `forge_wsp_register_endpoint`: no
API key, no prices, a local host. A proposal with a key, a price, or an external base URL or locality
is refused before anything is filed (`wsp_endpoint_agent_key_refused`,
`wsp_endpoint_agent_prices_refused`, `wsp_endpoint_agent_external_refused`). Otherwise it waits in
**Approvals** as *Register a local editor endpoint*, showing the id, model, base URL, protocol and the
rest of what will be registered; approving registers it once, recorded as created by that agent.
Changing or removing an endpoint stays yours: an agent is refused `wsp_endpoint_operator_only`. An agent
that wants a different protocol proposes a second endpoint.

| Action | Route | Who |
|---|---|---|
| List | `GET /api/v1/wsp/endpoints` | anyone |
| Register | `POST /api/v1/wsp/endpoints` | the operator; an agent's local, keyless proposal waits for approval |
| Change the protocol, window or thinking | `PATCH /api/v1/wsp/endpoints/{endpoint_id}` | the operator |
| Remove | `DELETE /api/v1/wsp/endpoints/{endpoint_id}` | the operator |
| Protocol test | `POST /api/v1/wsp/endpoints/{endpoint_id}/protocol-test` | anyone; an agent's on an external endpoint waits |

## Operating a run through the API

| Action | Route | MCP tool |
|---|---|---|
| Read a run | `GET /api/v1/runs/{run_id}` | `forge_get_run` |
| Its steps | `GET /api/v1/runs/{run_id}/steps` | `forge_list_steps` |
| Its stop conditions and headroom | `GET /api/v1/runs/{run_id}/stop-conditions` | `forge_get_run_stop_conditions` |
| What it was asked to do | `GET /api/v1/runs/{run_id}/definition` | `forge_get_run_definition` |
| Stop it | `POST /api/v1/runs/{run_id}/cancel` | `forge_cancel_run` |
| Save at the next step boundary | `POST /api/v1/runs/{run_id}/checkpoints` | `forge_request_save` |
| Score it now, out of cadence | `POST /api/v1/runs/{run_id}/evaluate` | `forge_evaluate_now` |

The definition endpoint returns both what you **submitted** and what it **resolved** to (for
example, the seed miForge generated or the commit a Hub revision pointed at).

## One run per card

A run takes a **lease** on its graphics card. A second run for the same card is refused while
the first holds it. If a worker dies, its heartbeat stops; after the janitor's threshold (15
minutes by default) the run is marked failed and the lease is released.

## Math corrections of December 2026 (release note)

Feature 028 (the suite's math-corrections round, ENH-018) changed how miForge trains. Three of the
changes alter what a stored run means, so runs trained before them are labelled and listed for
re-running. Nothing stored is rewritten.

**What changed, and what it means for runs you already have:**

- **Chat corpora trained on the user's turns.** Under the `completion_only` masking policy, a
  corpus row made of chat `messages` was rendered as one block of text with no prompt, so every
  token trained, the user's turns included. Now only the assistant's turns are trained on; a row
  with no assistant turn is refused (`example_no_assistant_turn`), and so is a chat template that
  rewrites earlier turns (`template_not_prefix_stable`). Each batch record now writes its
  `masking_policy` and `label_rule`. Older chat-corpus runs learned to write the user's side
  too: re-run them.
- **Half-precision full runs had no 32-bit master weights.** A `change` or `create` run on a
  model loaded in F16 or BF16 updated the half-precision weights directly, so small updates at
  small learning rates were mostly lost and the weights moved less than intended. Trainable
  half-precision weights now get FP32 masters. Older checkpoints of such runs: re-run them.
- **Warmup and gradient accumulation were recorded but not applied.** A run's `warmup_steps`
  and `gradient_accumulation` were validated and stored, but no warmup ran and every step used one
  batch. Warmup is now applied (linear from lr/W to lr over W steps, and the step record writes the
  scheduled rate); `gradient_accumulation` above 1 is refused at submit and at continue; weight
  decay is a recorded run setting (default 0.01). Older runs that named a warmup or an
  accumulation: review them, because their records describe a schedule that never ran.

**Where the re-run list is.** The **Runs** page shows a **Re-run list** panel. The same list is
`GET /api/v1/rerun-list` and the MCP tool `forge_list_rerun_candidates`. Each entry names the rule
that selected it, the finding, the reason and an action (`rerun`, `review`, `rescore` or
`none`), and the list counts entries per rule. An artifact computed before the corrections reads
"computed before enh018-028"; one written after them never appears in the list.

| Rule | Selects | Action |
|---|---|---|
| R1 | checkpoints of `change` or `create` runs on an F16 or BF16 model (no master weights) | rerun |
| R2 | runs with a warmup or an accumulation above 1 (neither was applied) | review |
| R3 | corpus runs whose parts carry chat `messages` (user turns were trained) | rerun |
| R4 | adapter runs with dropout above 0 (their in-run scores) | rescore |
| R5 | runs stopped by the retention floor | review |
| R6 | weight-space programming verdicts (label only) | none |
| R7 | merges whose base model is F16 or BF16 | review |
| R8 | adapters (label only) | none |
