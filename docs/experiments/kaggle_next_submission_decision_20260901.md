# ARC-AGI-2 Kaggle submission decision for 2026-09-01

## Hard constraints

- Earliest submission time: after 19:00 America/Chicago on 2026-09-01.
- Remaining interactive Kaggle GPU quota at the 15:09 CDT snapshot was
  `7.9522162558` GPU-hours.  A separately owned ARC-AGI-3 RTX Pro 6000 kernel,
  `jcole75/tufa-q38fn-v14-rp-p25-10m-20260901lg`, was still RUNNING and
  consuming quota; it was inspected read-only and not interrupted. Four L4s
  consume about four quota-hours per wall hour, so no further ARC-2 Kaggle GPU
  experiments are authorized before submission.
- A competition submission rerun itself does not debit this quota, but Kaggle
  will refuse a submission if the quota is exhausted. Preserve a positive
  balance until the submission starts.
- Push and submit at most one new notebook version after the gate. Never reuse
  or resubmit the rejected Qwen3.8 v23 smoke.

## Default

The fallback decision is the exact Qwen3-4B/NVARC 93k recipe that previously
scored 29.03. Its decoded candidates must remain authoritative. No secondary
model may overwrite a valid NVARC slot.

The authoritative submission history also contains higher one-off standalone
NVARC outcomes: `30.28` on 2026-07-15 and `30.14` on 2026-08-02. Those exact
historical sources are not available through the current versioned-kernel API,
and their titles do not bind enough settings to reconstruct them safely. The
`29.03` configuration is therefore the reproducible fallback, not a claim that
29.03 is the historical peak. Do not synthesize a nominally higher-scoring
recipe from titles alone.

## LLaDA challenger

LLaDA is eligible only as a label-safe hole filler. The notebook must:

1. Run the unchanged NVARC primary and atomically publish its submission.
2. Classify slots without solutions. Only `invalid`, `placeholder`, and
   `copy_input` slots are replaceable; `low_occurrence` candidates remain
   untouched.
3. Schedule only tasks with at least one replaceable slot, ordered using visible
   challenge geometry and distributed deterministically across available L4s.
4. Train each task only on its visible training pairs. No solution path or test
   output may be accepted by the coordinator or runner.
5. Preserve every noneligible NVARC candidate byte-for-byte and atomically
   update `submission.json` after each completed LLaDA task.
6. Stop early enough to leave a valid submission and receipt before Kaggle's
   notebook deadline.

The challenger is promoted only if all of the following are available before
the build is frozen:

- immutable full30 fixed-policy audit with no lost primary hits;
- a selected TTT horizon with measured wall time and no errors;
- the exact private LLaDA model, step16 adapter, and runtime package uploaded;
- L4 memory risk is bounded conservatively (reduce inference batch size if the
  24 GB margin is too narrow);
- projected total solves and solves/hour exceed the four-worker NVARC-only use
  of the same 12-hour wall clock.

If the last condition is not supported, submit NVARC-only. A complementary
source is not useful if deploying it reduces total expected solves.

## Current quality evidence

The immutable full30 fixed merge is positive but development-only. Against the
frozen Qwen3.8 primary, step16 added `1.333333/30` official task-macro points
and step64 added `2.0/30`; neither lost a primary query. The dense hard8 run is
terminal and independently hash-verified. On the repeat, fixed
production-1/LLaDA-1 deltas were step16 `+1.333333/8`, steps24/32/64
`+1.0/8`, and step48 `+0.0/8`, all with zero losses. Step16 is therefore the
selected deployment horizon. Peak reserved CUDA memory was `21,854,420,992`
bytes, below the `24,696,061,952`-byte L4 gate. Timing from a mixed RTX3090/GH200
campaign is still not an actual four-L4 wall-time measurement, so the reserve
must include conservative scaling and setup allowance. The quality evidence is
behind Qwen3.8, not NVARC 4B; NVARC-specific complementary coverage remains a
promotion requirement.

The attempted local NVARC-specific positive-task gate did **not** satisfy that
requirement. Three immutable infrastructure-invalid attempts are preserved:
the local TRL stack first rejected `half_precision_backend`, then `no_cuda`,
and after removing only those deprecated compatibility keys, training reported
non-finite loss and decoded only one of five required query outputs. The
fail-closed runner rejected the incomplete run. An earlier audit that compared
LLaDA against an empty NVARC result is explicitly invalid and must never be
used as promotion evidence. The corrected runner now exits nonzero on any
group exception or incomplete decoded/result-key coverage, and the independent
audit requires an exact, error-free source panel.

That missing NVARC-specific evidence is now terminal. The exact notebook
runtime evaluated NVARC93k on ARC-1.5 hard tasks 51--80, which were selected to
avoid the known ARC-2 holdout contamination concern. NVARC scored `25.0/30`
official top-2 (`25` exact tasks, `25/30` query hits) and `23.0/30` top-1 in
`6693.55` seconds on the local RTX 3090. Twenty-eight tasks produced decoded
candidates; tasks 57 and 80 produced no valid candidate and received the exact
notebook `[[0]]` fallback. The full submission, all 30 finite training losses,
the two fallback keys, and the absence of test-label access were independently
audited. Its immutable `SHA256SUMS` hash is
`5a59bfedb052973382d68390a3786cba6fcd61e87f8ac15ddba0d9f77d2ab2aa`.

The matched selected LLaDA step-16 source scored `15.0/30`. All 15 exact LLaDA
tasks were already exact NVARC tasks: NVARC-only `10`, LLaDA-only `0`, both
`15`, neither `5`, union `25`. The same zero-complement result held on the
untouched confirmation 20: NVARC solved `16/20`, LLaDA solved `11/20`, their
union remained `16/20`, and LLaDA-only coverage was zero. The corrected scoped
audit is
`eval_out/nvarc93k_llada_arc15_confirm20_overlap_20260901/report.json`
(`a196b985e235644b677228cb0bb4d303aaef1721986d623ce6ff9a431919c4d2`).
Hard-missing routing gained nothing, while replacing
NVARC's second slot with either LLaDA candidate reduced `25.0/30` to `23.0/30`
by losing tasks 53 and 75. The overlap audit's exact two-sided sign-test value
is `p=0.001953125`; its immutable `SHA256SUMS` hash is
`f32f7e71a9f2666e305210e23ddecc50a73462534c3caec6f10a5b49b1893ba6`.

That zero-complement conclusion applies to the older selected step-16 lineage
and the hard51--80/hard61--80 panels; it is not a global rejection of LLaDA.
The disjoint hard81--100 panel subsequently found real complementarity from the
newer seed-20260901 global-step8 plus per-task-TTT16 policy: NVARC scored
`17/20`, LLaDA scored `11/20`, and their union scored `19/20`. The two
LLaDA-only exact tasks were 96 and 100. Across the combined hard61--100 forty
tasks, NVARC solved `33`, LLaDA solved `22`, and the union solved `35`.
Therefore LLaDA is again eligible as a *bounded secondary*, but only if an
actual-L4 runtime gate and a primary-preserving replacement rule show positive
expected points per GPU-second. It is not eligible as an unconditional full
second pass. The rebuilt-NVARC-v2 global step-50 LLaDA adapter still failed its
paired hard8 gate: step0 and step50 both scored `0.0/8` at checkpoint zero and
after one exploratory per-task TTT step, so that distinct lineage remains
terminally rejected.

## Label-free ordering and routing evidence

The 30-task retrospective visible-feature audit supports shortest-job-first
ordering, not correctness routing:

- compact serialized task size correlated with Qwen3.8 task seconds at
  Spearman `rho=0.56485`, `p=0.00115`;
- visible cells correlated with task seconds at `rho=0.54734`, `p=0.00175`;
- neither serialized size nor visible cells correlated materially with official
  points or exact solves;
- a dev15-selected single-feature correctness ordering scored only `0.46383`
  ordering utility on confirm15;
- a standardized ridge model trained on all visible features scored `0.46241`
  on confirm15, below plain visible-size SJF at `0.57589`.

Therefore tomorrow's notebook retains visible SJF. A learned future router
must predict *marginal official points per GPU-second* for each secondary
solver on a substantially larger matched outcome matrix. It must be confirmed
on disjoint task families and may not use holdout labels or task IDs as
features. Dynamic primary signals such as validity, copy-input status,
occurrence count, training verification, and rollout agreement are preferable
to geometry-only correctness prediction.

A second retrospective audit simulated c8 list scheduling over the three
frozen full30 OpenCode runs (90 task observations). At a 3,600-second GH200
budget, ascending visible cells averaged `5.7222` official points and ascending
prompt tokens `5.5556`, versus `3.5556` for the median of 1,000 random orders.
At 7,200 seconds, the same policies averaged `9.2222` and `8.8889` versus
`7.4444` random. Single-query-first was weaker (`5.1111` and `8.5556`), and a
runtime ridge trained only on the other two runs was unstable: `4.3889` at one
hour but `10.3889` at two hours. This confirms that cheap visible-size SJF is
the robust deployment rule; it does not justify a learned correctness router
or single-query hard routing. Absolute times are GH200-only and cannot be used
as L4 projections. The reproducible result is
`eval_out/qwen38_opencode_schedule_policy_stats_20260901/result.json`.

The same 90 observations explain why the single-query result must not be
overgeneralized. In the old fixed30 panel, single-query tasks were faster
(`2816s` pooled mean versus `4554s`) and more often exact (`0.50` versus
`0.315`). But this was a panel association, not a causal routing rule. In the
new prospective shortest120 experiment, the shortest-overall arm scored
`13.5/30` with 12 exact tasks in `3902.81s`, while the shortest-single-query
arm scored only `8.0/30` with eight exact tasks in `4125.41s`. The latter was
`1.057x` slower wall-clock and lost `5.5` official points. Keep task size for
scheduling; do not discard multi-query tasks merely because they have more
queries.

The exact NVARC93k ARC-1.5 hard30 run gives a different scheduling answer for
the primary. Visible cells correlate extremely strongly with NVARC runtime
(`rho=0.9029`) and negligibly with correctness (`rho=-0.1085`). Simulating the
same 30 observed task durations on four workers, ascending size maximized early
partial points but increased the all-task tail to `1927.5s`; descending visible
size balanced the workers and completed all tasks in `1664.4s`, versus
`1807.2s` in natural order. Because the intended notebook should finish every
NVARC primary task and use the remaining wall clock for a complementary
secondary, the prepared candidate uses descending visible-size LPT. It changes
only queue order, not NVARC inference, TTT, candidates, or scoring. The frozen
candidate is recorded in
`docs/experiments/nvarc93k_visible_lpt_candidate_freeze_20260901.json` and has
not been pushed.

The additional disjoint local RTX 3090 comparison is terminal and immutable.
On ARC-1.5 hard tasks 81--100, unchanged Kaggle-runtime NVARC93k scored
`17.0/20`, the frozen LLaDA source scored `11.0/20`, and their union scored
`19.0/20`: nine shared exact tasks, eight NVARC-only, two LLaDA-only (96 and
100), and one solved by neither. This panel was not selected using solution
labels and supplies clean complementary evidence, but it is not an actual-L4
runtime gate. Its source root is
`/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_arc15_hard81_100_local3090_20260901`.

NVARC's own label-free occurrence metadata is more promising than visible
geometry for deciding where a secondary may be useful. A threshold selected
on hard51--80 (`attempt_2` occurrence count at most two, valid and
non-placeholder) exposed 12 wrong slots and zero correct slots with no task-
macro loss. Applied once to hard81--100, it exposed eight wrong slots and zero
correct slots, again with no loss. LLaDA-only task 100 was exposed; LLaDA-only
task 96 was not. This is a safe *soft-hole signal*, not permission to erase the
candidate: preserve the original grid until the replacement is validated, and
combine occurrence with explicit invalid/copy-input detection rather than a
geometry-trained correctness model.

That replacement validation is now positive for the externally preselected
LLaDA candidate 2. Candidate 2 was frozen by the earlier matched eight-task
gate, not reselected on ARC-1.5. On hard51--80, replacing only occurrence<=2
NVARC attempt-2 slots changed `25/30` to `25/30` with zero gained or lost
queries. Applied once to hard81--100, the same fixed policy changed `17/20` to
`18/20`, gaining task 100 and losing no query. The immutable audit is
`/media/jcole75/8T/arc2026-runs/nvarc_occurrence_llada_candidate2_merge_dev_confirm_20260901`
with SHA256SUMS SHA
`b54b5a939de8725b42d8cdb298fd2840a6bd80d77f506c6aafdb52c477b99bed`.
This promotes the merge mechanism, but not yet the Kaggle lane: one actual L4
must still reproduce task 100 and demonstrate acceptable memory and routed-
task throughput.

A broader retrospective quality/speed frontier now covers 48 terminal
15-task OpenCode dashboards across three exact task-ID panels. On the main
confirm15 panel, the highest-total single run reached `9.0` official points
and seven exact tasks at `1.606` exact tasks/hour, while the fastest useful
bounded run reached five exact tasks at `4.991` exact tasks/hour. The
complementary two-run Pareto frontier ranged from nine union-exact tasks at
`1.651`/hour to eight at `2.850`/hour and seven at `3.264`/hour. Each pair was
required to contribute a unique exact task from both runs. This establishes a
real quality/speed tradeoff and supports an unresolved-only second stage; it
does not justify serially running two complete arms, because the historical
pair wall is their full summed wall. The reproducible result is
`eval_out/qwen38_opencode_quality_speed_frontier_20260901/result.json`.

The local ensemble candidate has now been regenerated from the visible-LPT
NVARC source rather than the stale natural-order source. It continuously
refreshes `submission.json` as NVARC outputs change, preserves every valid
NVARC grid, and queues OpenCode only for explicit unresolved slots. The former
medium-first 900+900-second path and 14,400-second unbounded task ceiling were
removed. The terminal full120 timing experiment materially strengthened the
deployment evidence. The 30 shortest tasks scored `13.5/30` official top-2,
12 exact tasks, and `20/43` query hits in `3902.81s` wall (`12.45` official
points/hour) using the exact 1,200-second code-only Phase-2 protocol. Its 19
single-query tasks scored eight exact; its 11 multi-query tasks scored four
exact and `5.5/11` task-macro points. The paired 30-shortest-single-query arm
scored `8.0/30`, eight exact, and `8/30` hits in `4125.41s` (`6.98`
points/hour). This confirms shortest-overall scheduling and rejects a hard
single-query filter.

The deployment audit then caught a silent settings mismatch before push: the
notebook comments described code-only operation, but the booleans controlling
`--single-code-only`, `--code-only-phase2-prompt`, and
`--prompt-only-test-inputs` had not been defined. The candidate now binds those
flags explicitly and matches the successful live arm: xhigh, 8K reasoning,
32K response allowance, 1,200-second stage cap, six-turn unchanged-stub cutoff,
600-second/8-turn no-write rescue, visible-SJF ordering, and four independent
L4 workers. The focused ensemble suite passes 71 tests. A private/offline
NvidiaL4 export preflight verified the exact runtime/GGUF/model/kernel sources
and pinned Kaggle image without pushing. The frozen candidate SHA is recorded in
`docs/experiments/nvarc93k_opencode_lpt_bounded_candidate_freeze_20260901.json`;
it remains unpushed pending the live timing and complement gates.

## 15:10 CDT final stage decision

The matched local AIRV-count gate is terminal, independently scored, and
archived.  With the exact seed-20260901 step-8 adapter and per-task TTT16,
AIRV8 preserved the additive positive control (`task_100`) and kept the
negative control (`task_82`) unsolved: `1/2` official top-2 in `549.389s`.
AIRV4 reduced wall time to `409.027s` (a `1.343x` speedup) but lost
`task_100`, scoring `0/2`.  Peak reserved CUDA memory was identical at
`18,100,518,912` bytes.  AIRV4 therefore fails its preregistered promotion
gate; fewer rollouts are not an acceptable compute shortcut for this lane.

The 2026-09-01 submission candidate is consequently the conservative
two-stage notebook: NVARC93K visible-LPT followed by explicit-holes-only
Qwen3.8 OpenCode visible-SJF.  LLaDA remains research evidence and is excluded
from this submission.  This avoids a 75-minute allocation, a 14 GB private
dataset upload, and a second inference/training runtime whose cheaper mode lost
the only measured additive solve.  The selected notebook SHA256 is
`a5b218b3092ba6622cfac9f3624c019db59c50af6f74e3e6bf9ef2d2c4953ae5`;
its focused suite reports `119 passed, 1 skipped`.  The fresh version-1 Kaggle
slug is `jcole75/nvarc93k-opencode-sjf-l4x4-20260901`; it has not been pushed.
The fail-closed deployment preflight is
`scripts/deploy_nvarc93k_opencode_sjf_kaggle_20260901.py` and refuses external
writes before 19:00 America/Chicago or without `--execute`.

The prior actual-L4 v23 smoke does **not** validate the corrected protocol, but
it is an important negative control. Its four 1,200-second tasks all timed out
with untouched `NotImplementedError` stubs and scored `0.0/4`. Inspection of
the pulled records shows that v23 had `single_code_only=false`, did not bind
prompt-only test inputs, had no unchanged-stub cutoff, and had no no-write
rescue. The corrected candidate therefore addresses the observed failure mode
rather than merely rerunning it. Nevertheless, the successful GH200 timing arm
is not an actual-L4 runtime proof: the candidate's worst-case per-task cost is
up to 1,200 seconds for the main stage plus a conditional 600-second rescue.
This uncertainty must remain explicit in the final deployment decision and the
post-run notebook must report main-stage versus rescue usage separately.

## September 2 token-efficiency research update

The natural-program correctness DPO sweep, an independent correct-program
brevity corpus, and a verified compact SFT warm-start corpus are documented in
`docs/experiments/qwen38_natural_rl_token_efficiency_status_20260902.md`.
They remain research challengers and do not change the frozen submission until
a task-disjoint executable-generation gate and a matched OpenCode/tool-harness
gate retain coverage while improving solves per hour.

The strategy review adds a specific OpenCode implementation direction:
introduce host-owned verified-solver escrow and a compact state/action journal,
then evaluate same-state commit/repair actions. A passing training solver must
be frozen immediately and executed on the test input only by the isolated host
runner. Candidate quality is ranked before brevity; token or wall savings are
tie-breakers, never a reason to accept lower verified coverage. The first code
change should only record and audit current behavior, because prompt/tool-loop
changes would otherwise confound the comparison.

As of 21:36 CDT, the correctness DPO beta-0.30 arm is terminal and the 1e-6
learning-rate arm is live. Pair-level preference metrics remain diagnostics;
the queued disjoint24 executable-generation gate is the first decision point.
Neither DPO nor compact SFT is eligible for Kaggle integration yet.

The frozen notebook settings were independently re-read from the generated
notebook: four L4 workers, visible-SJF, 65K/32K, xhigh, stage 1,200 seconds,
unchanged-stub cutoff six, no-write rescue 600 seconds/eight steps, prompt-only
test inputs, and final buffer 600 seconds. `STOP_ON_TRAINING_PASS` is false.
A host-only replay of the full shortest-30 arm shows that enabling the
training-verified handoff would have retained 13.5/30 and all 12 exact tasks,
while conservatively saving 38,349 output tokens and projecting a 2.07% c8 wall
reduction. Treat this as a small mechanism candidate for the next notebook,
subject to a live quality-preservation gate; do not claim a larger throughput
gain from it.

A four-task biased mechanism regression is queued behind the ARC-1.5
complement run to test an L4-aware one-turn unchanged-stub cutoff against the
frozen six-turn control. The selected tasks deliberately include rescue and
non-rescue cases; the control scored `2.5/4` with two exact tasks. Promotion
requires at least `2.0/4`, at least one exact task, clean protocol, and lower
generated-token or wall cost. This is a quality-preservation/runtime gate, not
a leaderboard estimate.

## Current implementation evidence

### Rejected paired experiment: successive reveal

The label-safe successive-reveal protocol frozen in
`docs/experiments/qwen38_counterexample_reveal_protocol_20260901.md`: begin with
one complete training pair and the input-only board of the next pair; ask for
that output and executable code; privately verify the code against every
training pair; early-stop if it passes all, otherwise reveal the correct next
training output and continue. The bounded hard4/K2 gate is terminal and
independently audited. Full context and successive reveal both scored `0.0/4`
official top-1/top-2, with zero exact tasks and `0/6` query hits. Successive
reveal made 20 requests versus 8, generated 84,419 output tokens versus
13,305 (`6.34x`), consumed 582.13 aggregate request seconds versus 109.00
(`5.34x`), made zero correct next-pair predictions out of 12, and never early
stopped. The audit rejected promotion. Do not place successive reveal in the
September 1 notebook or broaden it unchanged. Counterexample-selected reveal
remains a distinct unproven mechanism and must not inherit the successive
arm's score.

The stronger stateful-chat continuation was also terminally rejected on a
separate dev4/K1 gate. It retained the model's prior prediction, explanation,
and code across reveal rounds, but still scored `0.0/4`, predicted `0/6` held
training outputs, and achieved zero early stops. It generated 60,230 output
tokens in 436.05 request-seconds versus the matched full-context arm's 5,925
tokens in 46.28 seconds. The smaller initial prompt therefore produced roughly
ten times the output and nine times the server time without added coverage.

- `scripts/build_llada_eligible_slots_from_nvarc.py` freezes the exact hard-hole
  eligibility map without accepting solutions.
- `scripts/run_architects_llada_kaggle_parallel.py` runs independent per-GPU
  shards, preserves the primary, and checkpoints the scored submission after
  every completed task. It greedily balances total visible cells across GPUs
  and then uses visible SJF within each GPU. Replaying the observed step16
  full30 task times reduced the slowest static shard from 1,827.42 to 1,449.77
  seconds (20.7%). Both schedules completed 20 tasks by 900 seconds, while the
  balanced schedule completed all 30 by 1,800 seconds versus 29 for the earlier
  SJF round-robin schedule. This is retrospective scheduling evidence, not an
  L4 speed measurement.
- Their focused unit/integration suite plus notebook builder and reveal safety
  core remains covered by the focused test suite. The generated LLaDA phase starts a separate process group,
  sends `SIGTERM` at the hard deadline, escalates only after a grace period,
  and leaves the last atomically published NVARC-plus-LLaDA submission intact.
- `scripts/push_nvarc93k_only_kernel.py` freezes the exact private/offline/L4
  fallback without changing the source notebook and refuses a real push before
  the September 1 submission window.

### Promoted actual-L4 occurrence-routed LLaDA lane

The real one-L4 deployment gate is terminal, independently host-scored,
immutable, and approved at
`/media/jcole75/8T/arc2026-runs/vast_llada_step8_ttt16_occurrence2_runtime2_20260901`.
Using the public exact LLaDA base, rebuilt-balanced-NVARC-v2 persistent step-8
adapter, per-task TTT16, and frozen candidate 2, task 100 reproduced the
additive exact solve while task 82 remained the intended negative control.
The two tasks took `624.695s` total (`312.348s/task`); peak CUDA reservation was
`18,100,518,912` bytes with `6,052,380,672` bytes headroom on one L4. Generation
had no solution-like file or query label. The rental was destroyed after
`$0.216`, and the post-destroy account receipt reports no active instances.

The bounded deployment policy is therefore promoted: preserve every NVARC
attempt 1; classify NVARC attempt 2 as eligible only when its occurrence count
is at most two; generate LLaDA only for eligible tasks; and use the externally
preselected LLaDA candidate 2. The generator, eligibility builder, and
coordinator now expose this exact `occurrence-second-llada2` policy, and focused
tests verify attempt-1 immutability, attempt-2-only routing, candidate-2 use,
atomic updates, and label-free challenge handling.

The prepared combined notebook is
`notebooks/arc2026-nvarc-llada-opencode-l4x4-kaggle.ipynb`. It is not pushed.
Its hidden-rerun schedule preserves the existing NVARC `6h15m` primary window,
then gives four independent LLaDA workers at most `1h15m`, followed by four
independent OpenCode workers with at least `4h30m` before the final buffer.
Visible diagnostic runs skip LLaDA so public smokes do not consume the weekly
quota on a misleading partial ensemble. Promotion to an external Kaggle push
still requires the terminal OpenCode complement and early-handoff audits and
explicit user authorization.

### September 1 routing follow-up

The four-task L4-aware early-handoff regression is now terminal and rejected.
The one-edit cutoff scored `0.5/4` official top-2 with zero exact tasks, one of
six query hits, and two error queries. The frozen standard control scored
`2.5/4`, two exact tasks, four of six hits, and no errors. Although aggregate
task time fell from `3286.57s` to `2748.14s`, output tokens increased from
`270,895` to `300,213`. Therefore `max_unmodified_solver_steps=1` is neither a
quality-preserving nor token-saving L4 policy. The immutable audit is
`/media/jcole75/8T/arc2026-runs/qwen38_opencode_l4_early_handoff4_c4_gh200b_20260901`.

An offline LLaDA confidence audit over the disjoint hard61--80 and hard81--100
panels found that frozen candidate 2 was exact on `10/14` queries when the two
LLaDA candidates agreed, versus `3/26` when they disagreed. Candidate-2
stability from step 0 was also directionally useful (`7/13` versus `6/27`).
These are useful priority signals, but not safe hard filters: the additive
task-100 candidate was one of the disagreeing, changed-after-TTT outputs. The
exact report is `eval_out/llada_confidence_routing_stats_20260901/report.json`;
labels were used only by this post-hoc scorer.

The disjoint OpenCode occurrence confirmation is terminal and rejects the
soft-replacement hypothesis. It selected the exact eight label-free
low-occurrence hard81--100 tasks and used the standard c8, 65K/32K, xhigh,
six-unmodified-step policy. Replacing all eight eligible NVARC attempt-2 slots
changed neither score nor coverage: baseline and routed submissions were both
`6.0/8`, six exact tasks, and six query hits, with zero gained and zero lost
slots. Protocol checks passed. Therefore OpenCode remains explicit-holes-only;
it must not replace a valid low-occurrence NVARC candidate. The immutable
archive is
`/media/jcole75/8T/arc2026-runs/qwen38_opencode_arc15_occurrence2_confirm8_c8_gh200b_20260901`,
whose `SHA256SUMS` hash is
`5a87996ad89e059caf7f25283bc2d534c0b7551079d0a17ea3526ae1dd24b73f`.

The label-free LLaDA zero-shot-agreement shortcut has now passed a same-host
timing control. On task 85, all valid zero-shot candidates agreed; reusing that
prediction at checkpoint 16 preserved the exact frozen answer and reduced the
local RTX 3090 task wall from `198.909s` to `80.503s`, saving `118.406s`
(`59.53%`). On task 100, the zero-shot candidates disagreed, so the runner
executed all 16 frozen TTT steps and reproduced the exact post-TTT solve. This
is promoted only as a compute shortcut: agreement is not correctness evidence,
and every disagreement retains the full TTT path. The immutable audit is
`/media/jcole75/8T/arc2026-runs/architects_llada_zero_agreement_earlystop2_local3090_20260901`,
whose `SHA256SUMS` hash is
`5e20b752a6471e327b2aad225b5617382feacd4b8bc5350063a86557d28cdfca`.

The broader same-GH200 hard81--100 confirmation established the practical
rate. Seven of 20 tasks (`35%`) had unanimous zero-shot candidates and skipped
training; all 13 disagreements executed the complete TTT16 schedule. Official
top-2 remained `11.0/20` with the identical 11 exact task IDs and zero gained or
lost solves. Wall time fell from `573.161s` to `457.404s`, saving `115.758s`
(`20.20%`) for a `1.253x` speedup. The preregistered all-prediction identity
gate did not pass: several unsolved outputs changed under nondeterministic TTT,
although step-0 predictions, official score, and the exact solved-task set were
preserved. Therefore retain the shortcut in the staged notebook as a
score-preserving compute policy, but record the strict promotion result as
failed rather than claiming deterministic output equivalence. The immutable
archive is
`/media/jcole75/8T/arc2026-runs/architects_llada_arc15_hard81_100_confirm20_earlystop_r4_a8_b2_step16_gh200b_20260901`,
whose `SHA256SUMS` hash is
`5d04d9f74ddf50641cc72c54151203120f48fe8af90ee1252866897a1cf0cc30`.

The expanded historical analysis also rejects a visible-feature correctness
router. Across the available cross-panel records, its out-of-fold Spearman
correlation was `-0.0922` and its MAE (`0.3809`) was worse than the mean-only
baseline (`0.3713`). Prompt tokens, visible cells, query count, colors, and
board geometry may still order work by expected duration, but must not be used
to skip tasks. Matched context contrasts were non-monotonic: two larger-context
arms won quality and two lost, while the newer `30K -> 32K` contrast gained
`1.5/15` official points and one exact task for `463.86s` additional wall.
Retain 32K as the current default, but do not infer that every intermediate
context increase improves quality.

A disjoint LLaDA runtime-ordering check reaches the same deployment decision.
A Ridge model fit on hard61--80 virtual early-stop durations generalized to
hard81--100 with only `rho=0.3031`, below serialized JSON size (`0.5924`) and
visible cells (`0.5728`). Its MAE (`7.256s`) also failed to beat the train-mean
baseline (`6.806s`). Under a four-worker replay, learned ordering completed five
exact tasks by 60 seconds versus six for JSON-size ordering and five for visible
cells; by 90 seconds all three had ten. Retain the cheap visible-size scheduler
rather than add a trained runtime router. The reproducible report is
`eval_out/architects_llada_runtime_ordering_devconfirm_20260901/report.json`.

The OpenCode evidence now answers three consecutive breadth bands.
Visible-size ranks 1--30 produced `13.5/30` official,
12 exact solves, and `12.45` points/hour; ranks 31--60 produced `11.5/30`, 11
exact solves, and `8.94` points/hour with the identical c8/65K/32K/xhigh
protocol. Ranks 61--90 produced `3.5/30`, three exact tasks, and `5/44` query
hits in `4268.03s`, or `2.952` points/hour. That is only `23.7%` of the first
band's yield and `33.0%` of the second band's yield. Selecting the shortest
single-query tasks instead was both slower and much worse. The result confirms
that visible-SJF breadth remains nonzero but decays sharply; spend the bounded
OpenCode window in that order and do not displace early breadth with rerolls.
The protocol-clean immutable archive is
`/media/jcole75/8T/arc2026-runs/qwen38_opencode_prompt_ranks61_90_c8_gh200b_20260901`,
with independent-audit SHA256
`8e122a1bb930cc4dc5c3d0c54900f13a42b8ae6dc1c6d65427aea569199e9ee7`.

### Disjoint ARC-2 LLaDA deployment decision

The final disjoint ARC-2 gate is terminal, independently scored, immutable,
and rejects allocating Kaggle time to LLaDA. The panel contained the eight
smallest visible-cell tasks remaining after excluding every task in the prior
documented LLaDA ARC-2 panels and every ARC-2 task found in the exact first 32
examples used by the persistent step-8 adapter. It therefore measured a new
slice rather than replaying the favorable ARC-1.5 tasks.

The step-8 adapter scored `0.0/8` official top-2 at checkpoint zero and
`0.0/8` after per-task TTT16, with zero exact tasks and `0/11` query hits in
both lanes. TTT changed no official point. The run was protocol-clean, opened
no query labels during generation or training, completed all eight tasks in
`858.974s`, and reserved `16,989,028,352` CUDA bytes. The immutable archive is
`/media/jcole75/8T/arc2026-runs/architects_llada_step8_ttt16_arc2_sjf_disjoint8_local3090_retry2_20260901`;
its `SHA256SUMS` verifies in place.

The earlier actual-L4 task-100 reproduction remains valid but was too narrow
and favorable to justify the `1h15m` deployment allocation. The combined
NVARC+LLaDA+OpenCode notebook remains a reproducible research artifact, not the
submission candidate. The deployable decision is NVARC93K visible-LPT plus
explicit-holes-only Qwen3.8 OpenCode visible-SJF. The terminal ranks61--90 arm
strengthens the ordering decision but does not promote LLaDA or any reroll
stage into this notebook.

## September 2 research follow-up

The selected NVARC93K plus OpenCode visible-SJF notebook was submitted exactly
once as Kaggle reference `55950598` with description
`NVARC93K_OPENCODE_SJF_L4X4_20260901`. It is terminal
`SubmissionStatus.COMPLETE` with public score `20.28` and no returned private
score. The deployment is rejected. It cut the primary's safety-adjusted work
window from at most about 11h50m in the scored 28.61 standalone NVARC93K
submission to about 6h05m, reduced kgmon rescoring from 16 prompts to 8, and
changed its lexicographic order to descending visible-size LPT. Those were
three unvalidated changes to the primary, not merely a replacement of an old
secondary reserve. Hidden rerun logs are unavailable, so OpenCode's exact
contribution cannot be isolated, but the deployment did not repay the primary
quality and coverage it sacrificed. See
`docs/experiments/kaggle_submission_55950598_postmortem_20260902.md`. Never
resubmit this reference or reuse this time split; do not push another notebook
version without explicit authorization.

The corrected local candidate starts from the exact ref-55728713 v3 source,
normalizes its contradictory settings into one scored-equivalent block, and
keeps the other nine historical cells byte-for-byte. NVARC again owns the full
shared deadline and historical lexicographic order. OpenCode can start only
after NVARC returns naturally, only for explicit placeholder slots, and only
when at least 70 minutes remain. It is prepared against the exact user clone
slug but remains unpushed pending independent audit and authorization.

Research for a later notebook is deliberately outside the frozen submission:

- the natural-program correctness-DPO sweep and its frozen task-disjoint
  generation gate are terminal. None of the three adapters preserved the
  base's 6.5/24 official solve@4 score, so the result is
  `NO_GENERATION_PROMOTION`;
- compact exact-program SFT and verifier-weighted OpenCode behavior cloning are
  prepared but unpromoted; the SFT target corpus was rebuilt from the shortest
  reverified canonical program on each of 29 public-training tasks, reducing
  assistant code from 35,798 to 6,259 tokens (82.5%) without losing an exact
  task; standalone brevity preference training is now
  rejected because its median exact-vs-exact token gap fell from 46.30% to
  2.27% after safe canonicalization, with 14/29 pair directions reversing; a
  redesign over all 82 exact candidates found only seven tasks with a robust
  >=25% canonical gap, too few for a task-disjoint preference pilot;
- the current OpenCode journal shows that 1,624,358/2,005,908 output tokens
  (`80.98%`) were generated before the first solver mutation or on tasks that
  never wrote a solver, whereas only `1.91%` followed the first complete
  training pass;
- therefore the next high-upside harness gate is an earlier **commit-now
  rescue**, not a shorter unconditional timeout. A blind turn-6 abort would
  have discarded three eventual training-pass tasks.

The label-safe analysis and exact artifacts are documented in
`docs/experiments/qwen38_natural_rl_token_efficiency_status_20260902.md`.
Nothing in this follow-up changes the submitted notebook until a fresh
generation gate and matched OpenCode official-score/solves-per-hour gate pass.

The first generation-gate launch failed closed before model handoff because a
successor waiter violated the single-owner preflight. It produced no model
quality evidence and did not stop the production server. That failed preflight
and the waiter's corresponding failed dependency are separately archived. The
exact generation plan was relaunched after removing the ownership conflict and
all four arms completed 96/96 requests with zero errors. Independent host-side
scoring found base at 6.5/24 official solve@4, six exact tasks, and 8 query
hits. The ordinary step-8 adapter scored 6.0/24 with the same six exact tasks
and eight hits while saving 9.78% tokens. The high-learning-rate step-8 adapter
also scored 6.0/24 with six exact tasks and eight hits while saving 20.70%
tokens. Step 32 scored 5.0/24, five exact tasks, and six hits while saving
10.38% tokens. The final decision is `NO_GENERATION_PROMOTION`: even the most
efficient adapter lost 0.5 official solve@4 point. The immutable archive is
`/media/jcole75/8T/arc2026-runs/qwen38_natural_dpo_generation_gate24_gh200b_20260901`,
and its `SHA256SUMS` verifies in place.

The controller audit then released the equal-budget commit-now rescue gate.
It is terminal and independently audited. Turn 6 plus eight rescue turns scored
2.0/8 official top-2, two exact tasks, 3/10 query hits, three error queries,
605,532 output tokens, and 1,388.08 seconds c8 wall. Turn 4 plus ten rescue
turns scored the same 2.0/8 and two exact tasks, with 4/10 query hits, five
error queries, 557,955 output tokens, and 1,346.00 seconds wall. The candidate
saved only 7.86% tokens and 3.03% wall while increasing errors, so it failed
the preregistered quality and 20% efficiency gates. Decision:
`NO_COMMIT_RESCUE_PROMOTION`. The archive is
`/media/jcole75/8T/arc2026-runs/qwen38_opencode_commit_rescue_gate8_c8_gh200b_20260902`
with `SHA256SUMS` SHA256
`0aaf672ec5e08f528a04aba2066a12e3e9c87a1ec39d8c98823c4ee3f83ddd95`.

The compact-SFT training sweep passed its repeated CPU/tokenizer preflights and
started on GH200B at 05:39:37 UTC after the commit-rescue audit. The first
`sft_lr5e6` arm completed all 32 optimizer updates at 05:50:50 UTC; the
`sft_lr1e5` arm then passed the same preflight and started training. The exact
production vLLM container was stopped only after zero-request and ownership
checks and remains protected by the restore trap. Its first
checkpoint-selection preregistration is retained immutably and superseded for
future decisions by
`docs/experiments/qwen38_canonical_sft_checkpoint_selection_plan_v2_20260902.json`
(SHA256
`ac5f7d4060bebcd25036d874bd87ca5800dc50d58fb66a2757d875a31a29f9fa`).
The revised process uses two seeds for all checkpoints, selects one checkpoint
within each learning-rate family, confirms the winners with two new seeds, and
then requires a new disjoint matched OpenCode gate plus a new untouched
24-task confirmation. The current SFT target is compact raw Python rather than
the exact OpenCode write/edit tool-call format, so it is only a capability warm
start. It cannot be promoted without improving the actual production action
loop and NVARC-union points per L4-hour.
The deterministic version-2 selector is implemented and its focused suite
passes four tests, including fail-closed base coverage and rejection of a
shorter candidate with lower official quality.

The 13-arm, two-seed Round-A generation screen is checksum-staged and waiting
inside its successor service behind the SFT audit; it has no generation or
model-server process. A metadata-only failed queue attempt is preserved
separately after an orchestration correction, and the live queue plus its
controller collector were restarted without touching SFT. It uses only the six
frozen public-training validation tasks and will issue 156 label-blind requests.
Its plan is
`docs/experiments/qwen38_canonical_sft_round_a_dev6_k2_plan_20260902.json`
(SHA256
`40a3f32f3af3474fe44108ebdf43c80ba925d9312fa0bc5aa201b46b9ff7113d`).
This prevents an idle gap after training but changes no submitted notebook and
does not authorize Round-B, L4, or Kaggle promotion.
Neither event authorizes a new Kaggle push or submission.

The prepared verifier-AWBC v1 corpus remains unqueued because its target is a
custom `commit_solver` JSON envelope, not the production OpenCode `write`/`edit`
tool-call serialization. It is label-safe mechanism material, but it is not yet
action-aligned training. A v2 successor corpus now serializes 18 improving
historical `write` actions with the actual OpenCode 1.18.21 `content` and
`filePath` arguments and a task-disjoint 14/4 split. It is checksum-verified at
`eval_out/qwen38_opencode_write_tool_awbc_shortest30_v2_20260902` (manifest
SHA256 `815bb620de74fc11aeb1b0ae7092613024443500bb868181e263630f5c4bb267`).
The v2 prompt state is reconstructed from the verifier journal, however, so it
matches assistant tool-call serialization rather than the complete original
OpenCode transcript. It remains unqueued until its trainer renders the exact
pinned Qwen tool template and it passes task-disjoint generation and the
matched production OpenCode loop. Neither corpus changes the current notebook
decision.

## Post-holdout compact-SFT decision and AWBC transition

The compact-SFT holdout15 retry is now terminal and independently audited. Both
candidate and control completed 15 tasks and 25 queries with clean protocol,
but both scored only `1.0/15` official top-1/top-2, one exact task and one
query hit, with 24 error queries. The sole exact task (`8f215267`) was shared;
there was no candidate-only exact task or query hit. Candidate versus control
used `507,526` versus `486,130` output tokens, `19,657.35` versus `12,871.94`
summed task-seconds, and `3,574.21` versus `1,981.60` c8 wall-seconds. Points
per wall-hour were `1.007` versus `1.817`. The audited decision is
`DO_NOT_PROMOTE_COMPACT_SFT`; the candidate was slower and used more tokens
without adding coverage. The immutable archive is
`/media/jcole75/8T/arc2026-runs/qwen38_canonical_sft_holdout15_confirm_retry1_c8_gh200b_20260902`,
with `AUDIT_COMPLETE` and `SHA256SUMS` file SHA256
`3380611e100ec11a563ae3ed17170e1b0e585d267f203d0b74a53ac39a2f0020`.

This terminal audit released the pre-registered native OpenCode write-tool
AWBC v2 successor via
`docs/experiments/qwen38_opencode_write_tool_awbc_v2_after_holdout15_retry1_queue_receipt_20260902.json`.
The sweep is live on GH200B under
`arc-gh200b-qwen38-write-tool-awbc-v2-sweep-20260902.service` at remote root
`/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_write_tool_awbc_v2_sweep_gh200b_20260902`.
It passed CPU/tokenizer preflights and began the `write_awbc_lr1e6` arm, with
the preregistered `1e-6`, `5e-6`, and `2e-5` learning rates and checkpoints
`4/8/16/32`. It is training evidence only; a task-disjoint generation gate
and matched production OpenCode gate are still required. No Kaggle push or
submission follows from this transition.
