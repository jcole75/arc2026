# ARC-AGI-2 solve-per-hour goal: training-proxy triage and cheap direct code

**Status:** superseded by [program-search and repair goal](arc2_program_search_repair_goal_20260919.md); retained as historical evidence  
**Primary metric:** official top-2 correct test outputs per startup-to-cleanup charged hour  
**Competition constraint:** improve a runnable L4x4 policy, not GH200 score in isolation

## Objective

Build and validate a competition-legal allocation policy that spends expensive
Qwen-27B OpenCode time on tasks with the highest expected new correct outputs
per incremental minute. Use cheap, training-only generalization probes to rank
and promote tasks, while retaining enough randomized exploration to measure
false negatives and preserve coverage. Keep the strongest reproducible
multi-test-first OpenCode policy as the control.

## Historical experiments (superseded where noted below)

1. The first-candidate repair ON/OFF development16 pair is complete. Repair ON
   won both score and throughput: 13/17 in 38.5 minutes (20.26 outputs/hour)
   versus 6/17 in 22.3 minutes (16.15 outputs/hour). Advance repair ON to a
   replication, while treating the single paired seed as provisional.
2. The public30 development screen with the same 27B NVFP4 model is complete:
   thinking disabled, one direct raw `transform(grid)` candidate per task,
   4,096 output-token ceiling, concurrency 15.
3. For each task, choose one training pair deterministically from the task ID,
   omit its output from the model prompt, and verify generated code in the
   pinned sandbox against:
   - the visible training pairs;
   - the held-out training pair;
   - all training pairs as a combined promotion check.
4. Measure whether held-out-pair pass and all-training pass predict solve in
   the two already frozen one-hour OpenCode seeds. Report complete denominators,
   exact task-level permutation/Fisher tests, generation wall time, tokens,
   syntax/contract validity, and per-task outcomes.
5. Exact pass routing failed in the public30 calibration: no candidate passed
   even one visible training pair or the held-out pair. Continuous held-out
   pixel accuracy was weak but potentially useful (AUC 0.60, exact p=0.103),
   and the natural `> 0` cutoff selected 2/2 historical OpenCode-solvable tasks
   versus 8/28 below it. The identical dev16 screen is now active with that
   cutoff frozen before generation. The task-disjoint dev16 confirmation is now
   terminal and rejected the one-shot proxy: it selected 1/1 repair-ON solve
   but rejected 11/15, with Fisher p=0.75. Do not retune the cutoff on dev16 or
   launch another expensive OpenCode arm merely to rescue the failed policy.
6. The first cheap replacement-code pass repaired none of the 15 first-pass
   failures: zero passed any visible pair or the withheld pair. It took 46.3
   seconds and 22,205 completion tokens. That receipt contained only exact and
   pixel scores, so one final bounded variant is active with concrete candidate
   outputs/errors for visible training pairs. It still receives no held-out
   label and returns only complete replacement code with thinking disabled.
   The richer-feedback variant also repaired 0/15, despite concrete visible
   expected-versus-actual boards. Stop the no-thinking repair branch.
7. The one-shot reasoning-enabled direct-code screen is rejected. Strict
   post-hoc extraction corrected the original scorer, but 15/16 responses hit
   the 8,192-token ceiling before a final answer. Only one response produced a
   syntactically valid `transform`; it then failed execution and no candidate
   passed any visible or held-out training pair. The run consumed 124,451
   completion tokens. Do not increase this branch's token ceiling: its sparse
   coverage cannot repay screening cost.
8. The direct-grid LOO successor produced the first useful cheap routing signal.
   It removes code syntax/execution as a confounder: the model sees all remaining
   training pairs plus one held-out training input and returns only the predicted
   grid. Held-out pixel accuracy reached AUC 0.73 (p=0.019) on public30 and 0.75
   (p=0.079) on task-disjoint dev16. A different-seed public30 replication
   embedded in the full120 run retained AUC 0.68 (p=0.049); averaging the two
   samples gave AUC 0.735 (p=0.018). The first full120 screen completed in 131.2
   generation seconds with 111,877 completion tokens and 3/120 exact held-out
   training grids. A second full120 sample is active to produce a stable ranking.
   Advance only to a prospective priority-router comparison; retain at least 20%
   below-cutoff exploration and charge screening to the full clock.
9. In parallel, use the otherwise idle local RTX 3090 to finish the bounded
   NVARC Qwen-4B augmentation frontier on ARC-1.5 dev10. The completed train16
   arm is the current throughput leader at 8/10 in 38.7 minutes (12.39
   outputs/hour); train64 is rejected. Run train8 once, choose train8 versus
   train16 by full-clock official-equivalent top-2 outputs/hour, and only then
   spend an ARC-2 holdout confirmation. Train8 was rejected at 4/10 in 24.4
   minutes (9.85 outputs/hour), so train16 advanced. The first ARC-2 confirmation
   attempt accidentally overlapped a leftover ARC-1.5 sweep and both logged
   CUDA OOMs; those logs are marked invalid. The lower-priority sweep is stopped
   and the train16 ARC-2 confirmation has restarted alone.

## Historical LOO routing policy (not the current solver policy)

- **Direct candidate lane:** if code passes all training pairs, execute it on
  the task's test inputs and preserve its outputs as a cheap candidate. It may
  fill an attempt slot only under a frozen merge policy.
- **Priority OpenCode lane:** if code passes the genuinely held-out training
  pair, prioritize the task and give OpenCode the candidate source as an
  explicit starting hypothesis in a separately measured treatment.
- **Ordinary lane:** tasks without a held-out pass remain eligible for the
  normal multi-test-first / visible-size schedule.
- **Exploration lane:** reserve at least 20% of expensive admissions for tasks
  below the proxy cutoff, selected by a frozen random seed. This measures false
  negatives and prevents the router from permanently discarding solvable tasks.

Passing a pair shown in the prompt is not a promotion signal. A program must
pass an output that was withheld from the model to count as LOO evidence.

## Evidence gates

The public30 screen is development calibration, not confirmation. It may select
a feature transformation and one cutoff. Before promotion:

1. Freeze prompt, model revision, sampling settings, held-out-pair rule,
   verifier, cutoff, exploration share, task order, concurrency, and wall-clock
   budget.
2. Run a task-disjoint shadow confirmation first. The screen must retain a
   useful AUC/rank signal and acceptable false-negative rate.
3. Run a prospective equal-clock routing pair. Charge model startup, screening,
   verification, queueing, OpenCode, persistence, and cleanup. The treatment
   must improve official top-2 outputs/hour over the current multi-test-first
   control; retrospective reordering alone cannot promote it.
4. Confirm once more on a disjoint panel or seed before changing the Kaggle
   notebook.

## Historical evidence and limits

- The terminal repair dev16 pair makes ordinary training verification the
  strongest current legal routing feature. In repair OFF, 6/6 verified solvers
  solved their test task and 0/10 unverified solvers did (one-sided Fisher
  p=0.000125). In repair ON, 12/15 verified solvers solved and the single
  unverified solver did not. This supports prioritizing paths that reach
  training verification quickly; it does not yet tell us which tasks will do
  so before spending OpenCode time.
- Retrospective query-label pixel accuracy contains a possible signal: on the
  12-task overlap with two matched OpenCode seeds, a 5% cutoff selected tasks
  that solved 5/10 seed-exposures versus 2/14 below it. The task-level result is
  not significant enough to deploy (one-sided Fisher p=0.152).
- Query-answer pixel accuracy is host-only and unavailable in competition. It
  is a mechanism diagnostic, never a routing input.
- Label-free three-view AIRV agreement was weak in the same overlap.
- The earlier stateful reveal protocol is rejected: it generated 60,230 output
  tokens on four tasks, predicted 0/6 hidden training outputs, and produced no
  early stop. The new screen is one short direct-code response without tools,
  iterative revision, or OpenCode system-prompt overhead.
- One low historical pixel task (`62593bfd`) solved in both OpenCode seeds. The
  exploration lane is therefore mandatory until a much larger confirmation
  supports safe rejection.

## Resource policy

- Keep the GH200 supplied with one active bounded experiment and one prepared
  successor. Never overlap a screen with an active score run on the same GPU.
- Treat the repair pair's `BUDGET_RESULT.actual_elapsed_seconds` as the full
  charged clock: its marker starts before model-server startup. Report correct
  test outputs and correct outputs/hour as primary metrics; keep per-task macro
  sums explicitly labeled as diagnostics.
- Keep Vast paused.
- Use the local RTX 3090 for CPU-side analysis, verifier work, and small model
  experiments when it will not disturb an owned workload.
- Use no more than the authorized two hours of physical Kaggle L4x4 time per
  America/Chicago day. Spend Kaggle only on frozen finalists that cannot be
  resolved by GH200/L4 emulation.
- Preserve exact prompts, code, hashes, per-task traces, score-time curves,
  token counts, and visible-versus-hidden Kaggle semantics.

## RLVR position

Keep the existing two-update RLVR checkpoint frozen and unpromoted: its matched
development result did not beat base. Do not start another broad RLVR run until
the reward pipeline has a stronger supply of valid contrastive trajectories or
the cheap direct-code/LOO work provides a better curriculum and promotion
signal. RLVR remains a secondary path; the immediate allocation experiment has
lower cost and a clearer route to improved competition outputs/hour.

## Current full-training program-search revision · 2026-09-19

The LOO direct-grid score remains a cheap experimental routing feature, but an
actual solver-generation policy should not hide one of the official training
pairs. The first 4-sample LOO search was stopped before any response completed
and marked unusable after this correction.

The active successor is a Greenblatt-style verifier-guided search on dev16:

1. Show every official training input/output pair and the query input.
2. Generate four diverse no-thinking programs per task in one request at
   temperature 0.8, with c15 and up to 60 active sequences.
3. Execute every candidate on every original training pair. Rank original exact
   fits first; use D4 augmented-pair performance only as a secondary robustness
   signal.
4. Retain any sampled program that passes every original training pair. For the
   strongest executable near-miss per remaining task, run one full-reasoning
   repair with all original expected/actual outputs and errors. Unproven D4
   equivariance must not be supplied as required repair targets.
5. Keep query outputs host-side until all search or repair responses for that
   phase are durable. Score every query output in the denominator and report
   incremental solves/hour and token cost.

Anti-cheat remains structural: no task IDs, file/network access, query labels,
or whole-example lookup tables; code must pass the pinned AST contract and
isolated executor. The prepared direct-grid task-order pair is held while this
higher-upside mechanism test runs.

## Stop or pivot rules

- Reject direct-code LOO routing if the development association is absent or a
  task-disjoint shadow confirmation is at or below chance.
- Reject it as an allocation policy if screening cost plus routing does not
  improve prospective full-clock outputs/hour.
- Retain all-training-pass code generation as a cheap additive candidate lane
  even if its ranking signal fails, but only if it produces independently
  verified new outputs at positive marginal solves/hour.
- Return compute to prompt/harness repair, verified-candidate capture, or a
  better training objective rather than repeating seed runs without a stated
  uncertainty or decision boundary.

## Latest audited state

The first full-training k4 search selected programs yielding 3/17 development query outputs. Ten reasoning repairs all hit their 16,384-token ceiling without final code and added no solves. Full observed cleanup clock: 788 seconds, 13.71 outputs/hour; 260,891 completion tokens. Do not promote this repair setting.

The active contract-corrected k4 successor explicitly describes NumPy input/output types. Repair eligibility distinguishes exact diagnostic normalization from accepted execution output. A reasoning call ending at length gets one bounded 4,096-token no-thinking code-finalization call; retain and charge both calls. Search is a matched prompt-contract comparison; repair is a separately amended treatment.

AST sandboxing restricts execution but does not prove absence of memorization; inspect selected training-perfect source before promotion. The current panel mixes training/evaluation tasks and cannot establish ARC2 public-eval performance.

Physical L4 v12 visible-run audit: 5/172 correct query outputs in 3,257.7669 seconds (5.53 outputs/hour), 806.8329 seconds before solver admission; 11 tasks admitted, 3 finished normally, 8 deadline-censored. These artifacts do not describe the hidden competition rerun. The mixed dev16 GH200 result is not matched evidence and must not be used to derive an L4 conversion factor.

### Contract-corrected result
The v2 full-training search plus reasoning/code-finalization policy completed at 10/17 outputs, 849 seconds startup-to-cleanup, 42.40 outputs/hour, and 322,214 completion tokens. Search alone selected 6/17. Keep as promising development evidence, not public-eval promotion. K16 search-only successor is active to measure the cheaper sampling frontier.
