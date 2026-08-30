# Conservative Active-Token Write-Oracle Program

**Registration date:** 2026-08-10  
**Authorization:** received in the conversation before execution  
**Status:** executed; full-cohort confirmation failed and the branch stopped  
**Primary device:** RTX 4070 Laptop GPU; Colab T4 is a portability fallback  

## Research question

The initial active-token experiment showed that writes were causally live but
that globally forcing `WRITE` was harmful and the four-way opcode policy did
not learn. The narrower question is whether *localized* writes at particular
recurrent sites contain a repeatable advantage over a strict no-write path.

This program does not train reinforcement learning from sparse ARC rewards. It
first asks whether a learnable target exists.

## Intervention

The seed-42, 250-step active-token checkpoint is held fixed. The baseline
forces every active token to `HALT`. Each candidate intervention follows the
same deterministic evaluation trajectory but allows exactly one of four tokens
to `WRITE` at one routed-controller call and microstep; all other active-token
actions remain `HALT`.

The registered screen crosses:

- controller calls 0, 7, and 14;
- microsteps 0 and 1; and
- token slots 0, 1, 2, and 3.

This produces 24 candidate sites plus the no-write baseline. Evaluation seed
4242, batch size 8, and the first three evaluation batches are fixed for the
screen. Because the selected site recurs at each DRM denoising timestep, the
comparison is localized by recurrent site rather than to one action over the
entire denoising trajectory. Candidate and baseline states are identical until
the first selected intervention in each forward pass.

## Outcomes

For each aligned view and ARC task:

\[
G_{\mathrm{LM}} = L_{\mathrm{no\ write}} - L_{\mathrm{candidate}},
\qquad
G_{\mathrm{cell}} = A_{\mathrm{candidate}} - A_{\mathrm{no\ write}}.
\]

Positive values favor the localized write. The primary outcome is mean paired
task LM gain. Secondary outcomes are task and view coverage above the margin,
cell-accuracy gain, paired task bootstrap intervals, committed residual RMS,
and the realized oracle-write rate.

The evaluator now saves per-example cell accuracy as well as LM loss and task
identifier. This corrects the measurement limitation reported in the initial
paper.

## Screen gate

A candidate passes the screen only if all conditions hold:

1. mean LM gain is at least +0.002;
2. at least 20% of observed tasks have task-mean LM gain above +0.002;
3. mean cell-accuracy gain is nonnegative; and
4. committed active-token residual RMS is nonzero.

The margin and coverage rule were fixed before viewing screen results. Wide
bootstrap intervals are expected and are descriptive at this stage.

## Confirmation gate

If the screen passes, confirm at most the top four passing sites over the full
20-task/100-view cohort at evaluation seeds 4242 and 4243. A site advances only
if it independently satisfies the screen criteria at both evaluation seeds.
The confirmation comparison includes a separately evaluated no-write baseline
for each seed.

For the runner, `--max-eval-batches 0` denotes the complete cohort.

If no site confirms, stop the write-policy branch. Do not tune the screen
margin, site set, or checkpoint using these results.

## Conditional imitation stage

Only a confirmed site authorizes implementation of a binary `NO_WRITE/WRITE`
gate. It will be initialized with a strong no-write bias and trained first by
advantage-weighted behavior cloning from counterfactual labels. Write content
and the binary gate remain separately observable. Promotion to reinforcement
learning requires, across training seeds 42, 43, and 44:

- at least two seeds improve paired task LM loss over OptionLoop;
- no material aggregate cell-accuracy regression;
- the learned gate recovers confirmed positive-margin writes above chance; and
- write frequency remains selective rather than collapsing to always-write.

RL is not authorized if the oracle screen or confirmation fails.

## Reproducibility

The run manifest records checkpoint, data, selected sites, evaluation budget,
and SHA-256 hashes of the checkpoint and relevant source/protocol files. The
runner requires `--authorized`, reuses complete evaluations, and rejects a
different manifest in an existing output root. The analyzer requires aligned
puzzle identifiers and paired per-example outputs.

Primary commands from `drm/DenoisingRecursionModels`:

```powershell
..\..\.venv\Scripts\python.exe scripts\run_active_token_write_oracle.py `
  --checkpoint results\active_token_router_local_20260809_v2\pilot\seed42\active_token\step_250 `
  --data-path data\arc1_smallest20_aug4 `
  --output-root results\active_token_write_oracle_20260810_screen `
  --authorized

..\..\.venv\Scripts\python.exe scripts\analyze_active_token_write_oracle.py `
  --root results\active_token_write_oracle_20260810_screen
```

All failed, neutral, and adverse candidates remain in the result ledger.

## Execution record (2026-08-10)

The one-batch mechanics smoke completed with aligned per-example LM loss, cell
accuracy, and task identifiers. The registered 24-site screen then completed
without CUDA failures, NaNs, missing candidates, or alignment errors.

Two sites passed all four screen criteria:

- `write_c7_m1_t3`: LM gain +0.014993, cell-accuracy gain +0.008277,
  and 29.2% of screen tasks above the +0.002 margin;
- `write_c0_m0_t3`: LM gain +0.014235, cell-accuracy gain +0.000477,
  and 41.7% of screen tasks above the margin.

Several sites had larger LM gains but were correctly excluded because cell
accuracy regressed. Every call-14 intervention was exactly neutral, consistent
with a write occurring too late to affect the decoded outcome.

Both passing sites were evaluated over the full 20-task/100-view cohort at the
first registered confirmation seed, 4242. Neither retained a positive LM gain:

- `write_c0_m0_t3`: LM gain -0.001181, cell-accuracy gain +0.000949;
- `write_c7_m1_t3`: LM gain -0.013351, cell-accuracy gain -0.003309.

No site passed the first confirmation. Therefore no site could satisfy the
required pass-at-both-seeds criterion, and the program stopped for sequential
futility without running seed 4243. Imitation and reinforcement learning were
not authorized. This early stop is a deterministic consequence of the
registered conjunction, not an outcome-dependent change to its thresholds.

The final decision ledger is
`results/active_token_write_oracle_program_20260810.{json,md}`. The result
rejects the hypothesis that the existing checkpoint contains a robust,
site-local write advantage recoverable by a simple conservative gate.
