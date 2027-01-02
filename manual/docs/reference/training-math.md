---
title: Training math and thresholds
description: The objectives, the optimizer schedule, the stop and retention rules, and every threshold miForge's training and weight-space programming depend on.
---

# Training math and thresholds

This page writes down what miForge computes when it trains, so a result can be checked by hand.
Each formula names the paper it follows. The math corrections of December 2026 changed several of
these; what that means for runs you already have is in
[the release note](../guides/runs.md#math-corrections-of-december-2026-release-note).

Notation: `log π(y | x)` is the summed log-probability of the completion tokens of `y` given the
prompt `x`, `Σ_t log π(y_t | x, y_<t)`. `π_θ` is the model being trained, `π_ref` the reference.
`σ` is the logistic function.

## Preference pairs (DPO)

Direct Preference Optimization (Rafailov et al. 2023, arXiv 2305.18290, Eq. 7). For a batch of
`B` pairs, each with a chosen `y_w` and a rejected `y_l`:

```text
L = -(1/B) Σ_b log σ( β · [ (log π_θ(y_w|x) - log π_θ(y_l|x)) - (log π_ref(y_w|x) - log π_ref(y_l|x)) ] )
```

- **`β` is required.** It is `signal_source.dpo.beta` on the run definition and has no default;
  a run without it refuses `dpo_beta_absent`. The old process settings for beta and the reference
  are retired: a run refuses `dpo_setting_retired` while either is set.
- **The reference** is named on the run definition: `frozen_copy` (a copy of the starting weights,
  taken before training starts) or `precomputed` (reference log-probabilities computed once, before
  the first step, from the starting weights; for an adapter run, from the base model with the
  adapter switched off). A continued run reuses the stored reference only when its starting
  weights hash matches; otherwise it refuses `dpo_reference_unavailable_on_continue`.

## Supervised examples and assistant-only labels

A corpus row is either plain text or a chat (`messages`). The masking policy
(`SIGNAL_SFT_MASKING_POLICY`) decides which tokens carry a label:

- `whole_sequence`: every token trains.
- `completion_only`: on a chat row, only the assistant's turns train. For the rendered chat `x`
  and each assistant message `i`, the trained span is `[s_i, e_i)`, where `s_i` is the token
  length of the chat rendered up to that message with the generation prompt, and `e_i` the length
  of the chat rendered through that message. Every other token gets the label `-100` (ignored).

Two refusals guard this: `template_not_prefix_stable` when the chat template rewrites an earlier
turn (so a prefix's tokens are not the start of the whole chat's tokens), and
`example_no_assistant_turn` when a chat row has no assistant turn. Each batch record writes the
`masking_policy` and `label_rule` it used.

## Reward runs (GRPO)

Group Relative Policy Optimization with the token-sum normalization of Dr. GRPO (Liu et al. 2025,
arXiv 2503.20783; the KL term from Shao et al. 2024, arXiv 2402.03300, Eq. 4). For `N` completions
`o_i` with reward `r_i`, the advantage is `A_i = r_i - mean(r)` over the prompt's group. Per token,
`ρ = log π_ref(o_t|·) - log π_θ(o_t|·)` and `k3 = exp(ρ) - ρ - 1`:

```text
L = (1/N) Σ_i Σ_t ( -A_i · log π_θ(o_i,t | q, o_i,<t)  +  β_KL · k3_i,t )
```

- **`β_KL` is required**: `signal_source.grpo.kl_coefficient`, with no default (`0` states the
  term is off; a batch without it refuses `grpo_kl_coefficient_absent`). A reward definition with
  no `grpo` block trains with `β_KL = 0`, and the batch record says `kl_coefficient: 0`. At 0 the
  reference forward pass is skipped. Above 0 the reference must be `frozen_copy`.
- **Sampling temperature is required** and must be above 0, or the run refuses
  `generation_temperature_required`. The batch record's `sampling_matches_policy` is true only
  when temperature and `top_p` are both 1, the case the objective assumes.
- The batch record names the objective `dr_grpo_token_sum` and logs `kl_mean`, the mean `k3`
  over the completion tokens.

## Optimizer, master weights and warmup

- **Master weights.** Trainable weights held in F16 or BF16 get a 32-bit (FP32) master copy. The
  optimizer updates the masters; after each step the model's weights are copied back from them,
  rounded to their own precision. Every tensor the optimizer holds is FP32.
- **Weight decay** is a run setting, `weight_decay`, default `0.01`, passed to AdamW (32-bit and
  8-bit alike).
- **Warmup** is linear: update `k` (counting from 0) uses `lr · min(1, (k + 1) / W)` for
  `W = warmup_steps`, so the first update uses `lr / W` and update `W` reaches `lr`. The step
  record writes the rate the update actually used.
- **Gradient accumulation** above 1 is refused at submit and at continue.

## Sequence bound and the GPU memory estimate

- **`max_tokens`** is a run setting (`run_configuration.max_tokens`, optional). Every row is cut to
  at most that many tokens: a prompt/completion row loses prompt tokens from the start first (one
  is kept), then the end is cut; a chat row is cut at the end. A row left with no labelled token
  is refused `example_truncated_to_no_target`. Unset, nothing is cut.
- **Activations** in the GPU memory estimate are `C · layers · hidden · max_tokens · batch · 2`
  bytes plus `K` float32 copies of the logits (`vocab · max_tokens · batch · 4`). Gradient
  checkpointing is always on, so `C` is 2–6 (17–34 without checkpointing); `K` is 2–4. The
  guard compares the high end with the card. **These coefficients are provisional** until
  refitted from measured runs. Without `max_tokens` the estimate falls back to 0.4–1.25 × the
  weight bytes per sequence and reports `activation_basis: weight_ratio`.
- **Measured peak.** Every run records the card's peak allocated and reserved memory
  (`peak_memory` on the run). `backend/scripts/refit_activation_coefficient.py` reads those peaks
  and reports the `C` each implies.

## Loss plateau

The `loss_plateau` stop condition fits a least-squares line to the last `w` raw losses
(`w ≥ 3`, or it refuses `stop_condition_config_incomplete`) and asks how much the loss could
still be improving at the optimistic end of a one-sided 95% interval on the slope:

```text
SE = sqrt( RSS / (w - 2) / Σ(t - t̄)² ),   Σ(t - t̄)² = w(w² - 1)/12
u  = -(slope - 1.645 · SE) · (w - 1) / |mean loss|
```

The run stops when the window is full, the condition is eligible, and `u` is under
`min_relative_improvement`. A mean loss of exactly 0 gives no answer and does not stop the run.

## Retention floor

A retention set scored as a pass rate (`exact_match_rate`) carries a Wilson 95% interval
(Brown, Cai and DasGupta 2001, Eq. 4), with `X` passes of `n`, `p̂ = X/n`, `q̂ = 1 - p̂` and
`κ = 1.96`:

```text
( X + κ²/2 ) / ( n + κ² )  ±  ( κ √n / ( n + κ² ) ) · sqrt( p̂ q̂ + κ² / (4n) )
```

The breach rule is `scoring.retention_breach_rule` on the run definition:

- `point` (the default): the run breaches when the score is under the floor.
- `upper_below_floor`: the run breaches only when the interval's upper end is under the floor. An
  aggregation with no interval (a mean, for example) refuses this rule at submit.

Both ends of the interval are stored whichever rule is in force.

## Records

- **Adapters** record how their weights started: `lora_A` Kaiming-uniform, `lora_B` zeros, and the
  library version.
- **Merges** run a fixed probe (four token sequences of length 16 drawn with seed 0) through the
  model with the adapter attached and again after merging, and store the largest absolute logit
  difference and the precision.
- **Weight-space programming parity** passes when every row's difference is within
  `absolute + relative · |expected|`; the report names the worst row by its share of that bound.

## Thresholds

Every number a decision above depends on is in one register. The MCP tool
`forge_list_thresholds` returns it live: each entry's value, unit, where it is read, what it gates
and where the number came from (`paper`, `convention`, `measured`, `operator`, `to_be_measured`
or `not_a_gate`). `to_be_measured` means the default is a starting value awaiting an experiment,
not a measured figure.

| Name | Value | Unit | What it gates |
|---|---|---|---|
| `dpo_beta` | none, stated per run | coefficient | DPO's KL strength |
| `grpo_kl_coefficient` | none, stated per run | coefficient | GRPO's KL penalty |
| `reward_group_size` | 4 | completions per prompt | the group a reward advantage is taken over |
| `reward_variance_epsilon` | 1e-9 | reward variance | a group at or under it carries no advantage |
| `plateau_slope_one_sided_z` | 1.645 | normal quantile | the loss plateau's one-sided 95% slope bound |
| `retention_wilson_kappa` | 1.96 | normal quantile | the retention rule's Wilson 95% interval |
| `scoring_max_prompts` | 2000 | prompts | the most prompts one scoring pass reads |
| `selection_min_n_for_signals` | 5 | rows | the fewest rows a selector reports signals over |
| `wsp_bootstrap_b` | 2000 | resamples | the weight-space verdict's bootstrap interval |
| `interval_percentile_low` | 2.5 | percentile | the low end of every bootstrap interval |
| `interval_percentile_high` | 97.5 | percentile | the high end of every bootstrap interval |
| `wsp_min_rows_per_class` | 20 | rows | held-out rows of each class a verdict needs |
| `wsp_min_false_alarm_rows` | 1000 | rows | negative rows a false-alarm rate needs |
| `wsp_scorer_max_calls_per_heldout` | 50 | scorer calls | how often one held-out set may be scored |
| `evaluator_eps` | 1e-6 | score | the margin a score must clear a threshold by |
| `parity_tolerance_abs` | 1e-5 | score | the absolute term of the parity bound |
| `parity_tolerance_rel` | 1e-5 | fraction of the score | the relative term of the parity bound |
| `affine_rtol` | 1e-6 | relative norm | two weight sets count as an affine rescaling |
| `merge_parity_atol_fp32` | 1e-4 | logit | a 32-bit merge's logits match the attached adapter |
| `max_construct_margin` | 0.5 | score | nothing: a sanity bound on a constructed margin |
| `sparse_factor` | 16 | ratio | nothing: when a patch is stored sparse |
| `budget_activation_low_factor` | 0.4 | factor | nothing: the low end of the memory forecast |
| `budget_activation_high_factor` | 1.25 | factor | nothing: the high end of the memory forecast |
| `budget_safety_fraction` | 0.9 | fraction of card memory | nothing: the share of a card the forecast plans to |

The MCP how-to topic `training` (`forge_howto(topic="training")`) summarises this page for agents.
