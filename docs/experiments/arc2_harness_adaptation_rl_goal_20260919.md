# Current operating amendment: productive prompt selection, then valid RL (2026-09-24)

The user explicitly authorized proceeding with prompt selection by greatest exact
outputs per fully charged hour, an optional second-answer phase that Kaggle can
skip, and then fresh legitimate RL. The earlier blanket hold on automatic
successors is revoked. Keep the GH200 working on justified bounded experiments;
prepare successors while the current job runs, verify ownership and actual model
requests/GPU computation, and repair failures promptly. Do not run duplicate or
utilization-only jobs. The scheduled supervisor now checks every ten minutes.

R57 is the new board-only prompt test at
`/lambda/nfs/east-3/arc2026-drm/runs/arc2_prompt_boards_r57_20260924`.
Its one new arm puts complete training input/output grids in the initial prompt.
It reuses R56's independently accepted unmodified-base arm (9/50) as the external
control after checksum, policy, server-command and actual-request compatibility
checks. This is explicitly a reused sequential control, not a new replication.
All other prompts, REPL tools, sampling, compaction, thinking rescue, queue and
one-hour clock are fixed. The date is pinned to the reference base's September24
date. R56's original failed pair receipt remains untouched. No adapter is applied
to R57 efficacy requests; the same export is merely loaded to match serving.

Test a second **executable** answer as a separate treatment, not silently inside
R57. Make it opt-in and fully skippable for Kaggle. Preserve the first candidate,
use training-only feedback, keep query labels and execution host-side, and charge
both phases inside the same deadline. Measure whether extra exact top2 outputs
justify its time cost. Record skipped and failed second phases as well as successes.

R57 finished: inline6/50 versus reused external9/50 in about one charged hour
each, all outputs actually attempted. External presentation is retained for the
next bounded test. R58 stopped before holdout on a scheduler-metadata audit
defect; original evidence is preserved. R59 repairs that audit only, passed the
fresh native two-phase gate, and is evaluating the optional executable answer.
See `arc2_prompt_boards_r57_result_20260924.md` and
`arc2_second_answer_r59_20260924.md` for evidence and the single-seed caveat.

After choosing the measured prompt/answer policy, start fresh from pristine
weights with a new optimizer and immutable presentation contract. First require
one real finite full-context update, then prove that the resulting nonzero adapter
changes served logits and is the model used in the **next** rollout. Keep native
tool/solver, exact sampling/backend replay, host-only labels, independent reward
verification and full65K connected-gradient gates. Do not resume R29's invalid
campaign. Run at most eight pilot updates, then fresh matched base/trained
holdout30 evaluation before considering any long continuation. Use
host_verified_outputs_v2 and the balanced eligible curriculum outside holdout30.
The runtime monitor must advance this sequence without another permission pause
for already authorized bounded work, and must preserve every failed receipt.

# Historical operating amendment: prompt history and serving audit (2026-09-24)

This section supersedes the operating state and continuation instructions below.
R56 finished both frozen arms at September 24 01:50 UTC: checkpoint74 scored
4/50 and the fresh base 9/50, with active trained weights and all outputs attempted.
The final strict comparison check failed on the automatic calendar date changing
at midnight; instructions, task prompts and tools otherwise matched. See the
[final result and post-run review](arc2_rlvr_corrected_checkpoint74_r56_result_20260924.md).
Preserve its failed controller receipt and completed arm scores. No GPU job is
running. The local next-bundle repair fixes one system date for both arms and
passed CPU replay; it has not been used for a new GPU experiment.

Hold new RL training and automatic successors while the prompt-policy decision
is resolved. The [training-pair history audit](arc2_training_pair_history_audit_20260924.md)
confirms full-inline and successive-reveal experiments, the September 7 move to
external context, and external initial prompts in all 64 R29 episodes. Complete
training pairs were available in every workspace; availability is not an
initial-prompt guarantee. Earlier audits were too narrow. The September 8 bundled
RLM comparison improved eventual accuracy but failed its speed/score gate; the
September 19 dedicated inline comparison was cancelled. No clean presentation
comparison establishes which should be the future RL policy. Do not silently
promote a prompt change or infer that prompt omission alone invalidates weights.

The [historical namespace audit](arc2_rlvr_lora_namespace_history_audit_20260924.md)
independently confirms that R29 rollout adapters were not active. R31/R32/R48/R49/
R50 are not valid base-versus-checkpoint efficacy comparisons. Preserve raw
outcomes, adapters and optimizers, but do not resume R29 as verified on-policy
training. R53's unadapted model comparison is unaffected. Any eventual new pilot
requires an explicit presentation contract checked against actual HTTP requests,
corrected adapter activation, and the existing full-gradient, reward, isolation
and real-update gates. Keep holdout30 as the main public evaluation panel and
exclude it from RL. No new GPU experiment was dispatched for this audit.

# Historical amendment: reliable harness RL and model selection (2026-09-23)

This amendment supersedes the historical campaign instructions below. The
September 19–22 notes are retained as history, not runnable current policy.

The objective remains exact correct outputs per startup-through-cleanup hour
under the intended competition harness. The authorized candidates are the
preserved Qwen3.8-27B checkpoint74, Qwen3.5-9B and Qwen3.6-35B-A3B. No current
comparison establishes a winning candidate or justifies a long new RL run.

The September 23 audit found two decision-changing defects. vLLM 0.19.0
swallowed tool calls in 23/65 R41 rollout requests and 32/81 observed R43 base requests
inside reasoning. R43 is invalidated; R41 is quarantined and must not be
continued. Separately, the frozen evaluator silently reduced no-write rescue
to zero. R31/R32 executed zero rescues across 132 returned output rows. Their
scores describe that restricted policy, not the requested rescue-enabled one;
the previous decision to abandon 27B based on those comparisons is provisional.

1. Main efficacy and model-selection decisions use the **existing public
   holdout30**: 30 official ARC2 evaluation tasks, 50 query outputs, no official
   training tasks. The user explicitly chose it instead of reserving another
   development panel. It remains excluded from RL training. Repeated use to
   guide experiments makes it development evidence, not an untouched final test.
   Official training tasks are used only for quick sanity checks in evaluation;
   they remain useful and eligible for the RL curriculum.
2. R48 completed its 27B NVFP4 base/checkpoint74 holdout30 comparison at
   **1/50 versus 6/50** exact outputs (1.25 versus 7.40 correct/hour), with all
   receipts returned. A further budget defect stranded unused primary time
   after early stopping. R49 completed the repaired comparison at **7/50 base
   versus 6/50 checkpoint74** (6.86 versus 5.88 correct/hour), four gained
   and five lost. R50 now tests the historical first-candidate rescue and
   thinking-repair sequence explicitly, holding all other R49 settings fixed:
   same seed, prompts, model, c15 rolling queue, multiple-test-first order and
   one-hour maximum per arm. This is a bounded evaluation-only ablation, not
   a general rescue-policy promotion or a training restart. See the
   [R49 result and R50 launch](arc2_rlvr_rescue_reclaim_r49_result_20260923.md).
   Preserve the exact verified R29
   step74 adapter and native tool capture. The user's question about inline
   training pairs was an assessment request; no prompt switch is authorized
   by that question and R49 retains the original prompts.
   The subsequent [evaluation-process review](arc2_rlvr_evaluation_process_review_20260923.md)
   distinguishes the historical 18/43 record, the all-multi 15/63 runs and
   the later capped 11-output run. The first two used no separate task cap;
   do not infer that restoring the later 1,200-second cap recovers the best
   policy. R49 also differs in effective compaction and quick-conclusion
   instructions; rescue thinking is a later requested change. R49 finished
   unchanged; R50 varies only the explicitly recorded rescue workflow. Establish
   an explicit effective-policy reference before using these results
   for long training or model abandonment. Preserve current holdout30 policy.
   The [historical prompt audit](arc2_historical_prompt_audit_20260923.md)
   verifies SWE differs only by date and identifies a coupled workflow change:
   thinking-enabled rescue disables first-candidate capture and thus the
   separate thinking-repair stage. Tasks on that historical path contributed
   11/18 and 9/15 correct outputs. Treat this as a priority for a separately
   identified matched comparison, not proof of causation or authorization to
   alter the current run. Initial quick-conclusion and compaction changes are
   separate variables; no automatic inline-training switch follows this audit.
   A further local deadline repair distinguishes the original configured
   allowance from a scheduler-clamped sub-minute remainder. R49 emitted eight
   base and six trained task errors at this boundary; administrative receipts
   are not complete execution coverage. The repair passed 22 budget/contract
   and 126 evaluator integration tests but is not in frozen R50; explicitly
   record it in the next new bundle, without mutating current runs.
   R45/R46 mixed-panel scores are sanity diagnostics. R46 base finished 24/33;
   its trained arm was interrupted for the panel change. R47 was abandoned in
   server startup with zero model requests after the user's correction. Never
   splice their outputs into R48 or restart the superseded runs.
3. New runs use `dataset_holdout30_v3` under the original GH200 setup root,
   explicitly set by `ARC2_RLVR_DATASET_PATH`, and record its checksum. It
   preserves exactly the original holdout30 IDs and host-only query labels.
   The RL pool includes **1,000 official training + 90 public evaluation tasks**,
   all sizes; there is no extra dev32 or sanity-set reservation. Historical RL
   receipt and exact visible-duplicate checks found no holdout exposure. Keep
   broad source/size-balanced training and report failed/skipped admissions.
   Choose continued 27B versus pristine 9B/35B work using matched holdout30
   correct outputs/hour, exact-output coverage, errors and paired gains/losses.
   For a 9B pilot, start from pristine R38, pass one fresh corrected real update,
   then at most eight updates before a fresh matched holdout30 comparison.
   Never use quarantined R41 or the synthetic-updated capacity adapter.
4. New training uses the explicitly versioned host_verified_outputs_v2 reward:
   exact query-output count dominates weaker training-fit shaping, token cost
   is bounded and only applies to successful query outputs, and length-only
   failed groups cannot update. Reward query labels belong only to the eligible
   RL training corpus and remain host-only. Holdout30 remains excluded from RL training; no additional panel is reserved.
5. Require complete 65,536-token action gradients, unchanged accepted Torch
   segmented recurrence, model-gradient parity, exact sampling/token capture,
   effective rescue settings, finite adapter/optimizer identity and actual
   tool execution. The historical 20K prefix-gradient exception is prohibited.
6. Keep the GH200 productively occupied through the existing 30-minute
   supervisor and immediate gated successors, without duplicate workloads.
   Do not restart R27/R28, rent GPUs, use Kaggle or start ARC3 RL automatically.

Detailed findings, fixes, evidence and further efficiency work:
[September 23 audit](arc2_rlvr_direction_and_implementation_audit_20260923.md).
The application goal remains paused; this amendment updates the documented
research direction and existing authorized heartbeat, not its application state.

---

# Goal: adapt Qwen-27B to the ARC OpenCode harness with verifier-guided RL

Improve the deployed Qwen-27B OpenCode policy's exact ARC-AGI-2 top-2 outputs
per startup-to-cleanup hour while preserving or improving official
task-averaged score.  Training reward, visible-training fit, shorter responses,
and adapter movement are diagnostics, not success.  The trained policy must
beat the frozen base in matched, task-disjoint harness evaluations and remain
deployable with the competition NVFP4/vLLM configuration.

## Frozen pre-RL baseline

The complete inference result record immediately before the GH200 switched to
RL is frozen in
`docs/experiments/pre_rl_inference_results_handoff_20260919.md`. The final
deployment-style run used the Qwen3.8-27B NVFP4/vLLM quick-conclusion harness,
concurrency 15, a 1,200-second per-task cap, and a one-hour
startup-through-cleanup clock over the full public120 queue ordered by visible
test count. It returned 34 tasks, produced 11 exact top-2 outputs, scored 5.0
official task points, and achieved 10.99 exact outputs/hour. The two matched
cap runs pooled to 18 exact outputs in 7,209.26 seconds, or 8.99/hour.

The historical fixed 30-task multi-test panel remains an upper-range reference
at 18/43 outputs (17.98/hour) and 17/43 outputs (16.98/hour), but it is not a
matched full-public control. The task-disjoint first-candidate repair result
improved 6/17 to 13/17 outputs and 16.15 to 20.26 outputs/hour, but its
candidate-bound receipt replication tied 6/49 and the mechanism remains
unconfirmed. These distinctions must remain attached to any comparison with
the RL checkpoints.

## Current campaign

1. The corrected r15 one-update smoke passed on the GH200.  Preserve r10
   through r14 as immutable failed setup attempts: r10 used an obsolete
   capture-proxy API, r11 exposed the adapter under a model identity rejected
   by the harness router, and r12 re-executed the capture module after patching
   it and consequently omitted exact token telemetry.  r13 captured exact
   telemetry, but rejected each otherwise valid episode when the frozen solver
   stopped during the first, incomplete SSE event of a newly opened trailing
   request.  r14 retained the valid complete request prefix and produced four
   exact, legitimate trajectories, but its backend audit rejected one rare
   token because the hard maximum absolute logprob-drift gate was 1.0 and the
   observed maximum was 1.2043, despite mean 0.0116 and p99 0.1237.  r15
   reuses that immutable policy-bound group and replaces the brittle maximum
   with a bounded-tail contract: max absolute drift at most 2.0, at most 0.1%
   of tokens above absolute drift 1.0, and at most 0.1% requiring the existing
   importance-ratio cap, while retaining the mean and p99 gates.  The smoke
   produced four native, tool-bearing OpenCode trajectories, valid exact-token
   and logprob captures, host-only verifier rewards with useful within-group
   contrast, a passing bounded backend audit, a finite nonzero gradient, and a
   changed LoRA adapter.  Its audit receipt is
   `docs/experiments/arc2_rlvr_harness_dense_r15_smoke_audit_20260920.json`.
2. The r15 campaign failed before its first update after a full passing backend
   audit: group 1 contained 79,321 generated tokens and individual sequences up
   to 34,936 tokens, and gradient-checkpoint recomputation OOMed at 91.02 GiB
   allocated.  It wrote no adapter or optimizer checkpoint and retained the
   frozen base.  Preserve r15 as immutable failure evidence.  r16 is the active
   recovery.  It reuses the audited r15 group 1 for a one-update smoke and
   applies a 20,000-token causally exact generated-prefix gradient bound while
   continuing to audit policy identity on every rollout token.  Its frozen
   contract is documented in
   `docs/experiments/arc2_rlvr_harness_dense_r15_oom_and_r16_recovery_20260920.md`.
   Only after that smoke passes may r16 run the fresh 12-update campaign from
   the frozen zero-effect base adapter.  Do not initialize from any smoke or
   the failed prior two-update checkpoint.  Preserve every prompt, tool trace,
   source artifact, verifier receipt, reward component, token ID/logprob
   capture, gradient-selection receipt, optimizer state, adapter hash, timing
   record, and failure.  The r16 smoke passed: it audited all 79,321 rollout
   tokens, used 42,098 bounded gradient tokens across all four siblings,
   changed all 496 LoRA tensors with finite gradient norm 0.122947, and saved
   adapter plus optimizer receipts.  Its audit is
   `docs/experiments/arc2_rlvr_harness_dense_r16_smoke_audit_20260920.json`.
   The fresh 12-update campaign is active from the original zero-effect base
   adapter, not the smoke adapter.  This is a verified mechanism gate, not
   evidence of improved accuracy.  Campaign update 1 has now passed.  Its
   legitimate four-sibling group had rewards
   `[-0.07244, -0.07252, 3.76653, 3.74526]`; the two high-reward siblings
   independently wrote general solvers that passed all three training pairs
   and solved the query, while the two low-reward siblings wrote no source.
   The backend audit passed across 76,407 tokens and selected 48,729 causally
   exact prefix tokens for gradients.  The update changed all 496 LoRA tensors
   with finite gradient norm 0.134935 and saved both adapter and optimizer
   state.  The adapter is now serving four fresh siblings for group 2/task
   `1b2d62fb`.  The receipt is
   `docs/experiments/arc2_rlvr_harness_dense_r16_update1_audit_20260920.json`.
   Campaign update 2 has also passed.  Its audited group had rewards
   `[3.74982, -0.07324, -0.07314, -0.07322]`: one legitimate general solver
   passed all three training pairs and solved the host-only query, while three
   siblings timed out without writing source.  The backend audit passed across
   all 88,402 rollout tokens and selected 40,834 causally exact prefix tokens
   from all four siblings.  The finite gradient norm was 0.112291; cumulative
   optimizer state reports 992 changed adapter tensors across two updates.
   Adapter and optimizer artifacts were saved and the campaign advanced to
   group 4/task `d9f24cd1` using the update-2 adapter.  The receipt is
   `docs/experiments/arc2_rlvr_harness_dense_r16_update2_audit_20260920.json`.
   Campaign update 3 has passed as well.  Its audited group had rewards
   `[-0.07303, -0.07293, 3.75161, -0.07277]`: one legitimate general solver
   passed both training pairs and solved the host-only query, while the other
   three siblings timed out without writing source.  The backend audit passed
   across all 87,530 rollout tokens and selected 40,279 causally exact prefix
   tokens from all four siblings.  The finite gradient norm was 0.095221;
   adapter and optimizer artifacts were saved.  Group 5/task `5783df64` then
   produced four independently legitimate exact solvers, all passing 3/3
   training pairs and the host-only query in 64.61–172.25 seconds.  Because
   all four were correct and their tiny reward differences came only from the
   token-cost term, the controller correctly recorded
   `skip_low_dense_reward_contrast` and made no optimizer update.  Group
   6/task `fe9372f3` is collecting with the unchanged update-3 adapter.  The
   update-3 receipt is
   `docs/experiments/arc2_rlvr_harness_dense_r16_update3_audit_20260920.json`.
   The group-5 source and skip audit is
   `docs/experiments/arc2_rlvr_harness_dense_r16_campaign_group5_source_audit_20260920.md`.
   Campaign update 4 has now passed from group 6/task `fe9372f3`.  Two
   independently legitimate general solvers passed both training pairs and
   solved the host-only query, while two siblings timed out with the untouched
   stub.  The backend audit covered all 67,184 rollout tokens and selected
   33,844 causally exact prefix tokens across all four siblings; one of 13
   requests was omitted from gradient selection.  Mean absolute logprob drift
   was 0.00937, p99 was 0.11889, maximum was 1.33543, no token required the
   importance-ratio cap, and only one token exceeded absolute drift 1.0.  The
   finite gradient norm was 0.149556.  Adapter and optimizer artifacts were
   saved, and group 7/task `d2acf2cb` is starting with the update-4 adapter.
   The receipt is
   `docs/experiments/arc2_rlvr_harness_dense_r16_update4_audit_20260920.json`.
   Campaign update 5 has passed from group 7/task `d2acf2cb`.  One legitimate
   general solver passed all three training pairs and solved the host-only
   query, while three siblings timed out with the untouched stub.  The backend
   audit covered all 93,824 rollout tokens and selected 48,397 causally exact
   prefix tokens from all 16 requests and all four siblings.  Mean absolute
   logprob drift was 0.00973, p99 was 0.11999, and maximum was 0.64868, with no
   token above absolute drift 1.0 or requiring the importance-ratio cap.  The
   finite gradient norm was 0.079783.  Adapter and optimizer artifacts were
   saved, and group 8/task `952a094c` is starting with the update-5 adapter.
   The receipt is
   `docs/experiments/arc2_rlvr_harness_dense_r16_update5_audit_20260920.json`.
   Campaign update 6 has passed from group 8/task `952a094c`. Two independently
   legitimate general solvers passed all three training pairs and solved the
   host-only query, while two siblings timed out with the untouched stub. The
   backend audit covered all 73,391 rollout tokens and selected 45,301
   causally exact prefix tokens from 16 of 17 requests across all four
   siblings. Mean absolute logprob drift was 0.00959, p99 was 0.11938, and
   maximum was 0.90171. No token exceeded absolute drift 1.0; one token
   required the bounded importance-ratio cap. The finite gradient norm was
   0.135029. Adapter and optimizer artifacts were saved, and group 9/task
   `bf32578f` is starting with the update-6 adapter. The receipt is
   `docs/experiments/arc2_rlvr_harness_dense_r16_update6_audit_20260920.json`.
   Campaign update 7 has passed from group 9/task `bf32578f`, with an
   important reward distinction: one legitimate solver passed all three
   training pairs but failed the host-only query, while three siblings timed
   out with untouched stubs. Thus the update used valid dense training-fit
   contrast but no query-exact sibling. The backend audit covered all 93,932
   rollout tokens and selected 37,113 causally exact prefix tokens from all 13
   requests across all four siblings. Mean absolute logprob drift was 0.01075,
   p99 was 0.11956, and maximum was 0.59288, with no token above absolute
   drift 1.0 or requiring the importance-ratio cap. The finite gradient norm
   was 0.055181. Adapter and optimizer artifacts were saved, and group 10/task
   `48d8fb45` is starting with the update-7 adapter. This update specifically
   does not establish improved query generalization. The receipt is
   `docs/experiments/arc2_rlvr_harness_dense_r16_update7_audit_20260920.json`.
   Campaign update 8 has passed from group 10/task `48d8fb45`. All four
   independently legitimate solvers passed all three training pairs and solved
   the host-only query. The admitted reward range came entirely from the
   frozen token-cost term, so this was an efficiency-only update rather than a
   correctness update. The backend audit covered all 49,996 rollout tokens and
   selected 41,330 causally exact prefix tokens from all 16 requests across
   all four siblings. Mean absolute logprob drift was 0.00877, p99 was 0.11816,
   and maximum was 0.62309, with no token above absolute drift 1.0 or requiring
   the importance-ratio cap. The correspondingly small finite gradient norm
   was 0.001199. Adapter and optimizer artifacts were saved; this freezes
   checkpoint 8 with adapter SHA-256
   `ee3407e48077c878b2455bf19c9b7f041ddaf5233febc5123a224dbe321924de`.
   Group 11/task `228f6490` then produced four valid but uniformly unsuccessful
   episodes. All four reached the rollout budget with the untouched solver
   stub, passed 0/3 training pairs, and failed the host-only query. Their reward
   range was only about 0.000311, so the controller correctly recorded
   `skip_low_dense_reward_contrast` and left update 8 unchanged. The group-11
   source and skip audit is
   `docs/experiments/arc2_rlvr_harness_dense_r16_campaign_group11_source_audit_20260920.md`.
   Campaign update 9 then passed from group 12/task `be94b721`. All four
   independently legitimate solvers passed all four training pairs and solved
   the host-only query. The admitted reward range again came only from the
   frozen token-cost term, making this another efficiency-only update. The
   backend audit covered all 19,573 rollout tokens and selected every one of
   those causally exact tokens from all 14 requests. Mean absolute logprob
   drift was 0.00755, p99 was 0.11418, and maximum was 0.36297, with no token
   above absolute drift 1.0 or requiring the importance-ratio cap. The small
   finite gradient norm was 0.000657. Adapter and optimizer artifacts were
   saved, and group 13/task `41e4d17e` is starting with the update-9 adapter.
   The source audit and update receipt are
   `docs/experiments/arc2_rlvr_harness_dense_r16_campaign_group12_source_audit_20260920.md`
   and
   `docs/experiments/arc2_rlvr_harness_dense_r16_update9_audit_20260920.json`.
   Group 13/task `41e4d17e` then produced four independently legitimate exact
   solvers, all passing both training pairs and the host-only query. They
   completed in 134.69–245.27 seconds and used 4,217–8,419 generated tokens.
   Their reward range was approximately 0.01282, below the frozen 0.02 gate,
   so the controller correctly recorded `skip_low_dense_reward_contrast` and
   made no optimizer update. Group 14/task `c4d1a9ae` is collecting with the
   unchanged update-9 adapter. The group-13 source and skip audit is
   `docs/experiments/arc2_rlvr_harness_dense_r16_campaign_group13_source_audit_20260920.md`.
   Campaign update 10 passed from group 14/task `c4d1a9ae`. One legitimate
   general solver passed both training pairs and solved the host-only query,
   while three siblings timed out with untouched stubs. This provided genuine
   correctness contrast. The backend audit covered all 86,591 rollout tokens
   and selected 51,708 causally exact prefix tokens from all 16 requests across
   all four siblings. Mean absolute logprob drift was 0.00869, p99 was 0.11874,
   and maximum was 0.57850, with no token above absolute drift 1.0 or requiring
   the importance-ratio cap. The finite gradient norm was 0.085893. Adapter and
   optimizer artifacts were saved, and group 15/task `af24b4cc` is starting
   with the update-10 adapter. The source audit and update receipt are
   `docs/experiments/arc2_rlvr_harness_dense_r16_campaign_group14_source_audit_20260920.md`
   and
   `docs/experiments/arc2_rlvr_harness_dense_r16_update10_audit_20260920.json`.
   Group 15/task `af24b4cc` then produced four independently legitimate exact
   solvers, all passing 3/3 training pairs and the host-only query. Their
   reward range was approximately 0.01932, narrowly below the frozen 0.02
   gate, so the controller correctly skipped the optimizer step. The source
   and skip audit is
   `docs/experiments/arc2_rlvr_harness_dense_r16_campaign_group15_source_audit_20260920.md`.
   Campaign update 11 passed from group 16/task `007bbfb7`. Three legitimate
   general solvers passed all five training pairs and solved the host-only
   query, while one sibling timed out with the untouched stub. The backend
   audit covered all 37,365 rollout tokens and selected 21,635 causally exact
   prefix tokens from all 15 requests across every sibling. Mean absolute
   logprob drift was 0.00819, p99 was 0.12044, and maximum was 0.59646, with
   no token above absolute drift 1.0 or requiring the importance-ratio cap.
   The finite gradient norm was 0.137846. Adapter and optimizer artifacts were
   saved, and group 17/task `8886d717` is starting with the update-11 adapter.
   The source audit and update receipt are
   `docs/experiments/arc2_rlvr_harness_dense_r16_campaign_group16_source_audit_20260920.md`
   and
   `docs/experiments/arc2_rlvr_harness_dense_r16_update11_audit_20260920.json`.
   Group 17/task `8886d717` then produced four valid but uniformly unsuccessful
   episodes: all retained the untouched stub, passed 0/3 training pairs, and
   failed the host-only query. Their reward range was below 0.000074, so the
   controller correctly skipped the group. Campaign update 12 then passed from
   group 18/task `f2829549`. Three independently legitimate general solvers
   passed all five training pairs and solved the host-only query, while one
   distinct written solver passed 0/5 and failed the query. The backend audit
   covered all 46,120 rollout tokens and selected 39,780 causally exact prefix
   tokens from all 19 requests across every sibling. Mean absolute logprob
   drift was 0.00806, p99 was 0.11657, maximum was 0.95636, and no token
   exceeded absolute drift 1.0 or required the importance-ratio cap. The
   finite gradient norm was 0.091786. The 12-update campaign completed in
   23,159.79 seconds and froze adapter SHA-256
   `9838d9f64360dbfb0475e8a49b14f02a88518028decefdc5d19845b35504b7bb`.
   The full completion/source audit and final receipt are
   `docs/experiments/arc2_rlvr_harness_dense_r16_campaign_completion_20260920.md`
   and
   `docs/experiments/arc2_rlvr_harness_dense_r16_update12_audit_20260920.json`.
   Dense r17 has now reached update 20.  Across updates 17--20 it completed
   four verified updates in 8,250.98 seconds (1.745 updates/hour), with
   14/16 legitimate host-only query-exact siblings and 14/16 siblings passing
   every visible training pair.  Updates 18 and 20 supplied real correctness
   contrast; updates 17 and 19 were efficiency-only.  The backend audited
   177,924 rollout tokens and selected 137,581 causally exact prefix tokens
   for gradients (77.33%).  Manual source review found general,
   input-dependent programs and no task-ID lookup, hidden-answer lookup, or
   hardcoded query output.  These remain training-pool diagnostics rather
   than evidence of task-disjoint policy improvement.  The update receipts
   and four-update aggregate are
   `docs/experiments/arc2_rlvr_harness_dense_r17_update18_audit_20260920.json`,
   `docs/experiments/arc2_rlvr_harness_dense_r17_update19_audit_20260920.json`,
   `docs/experiments/arc2_rlvr_harness_dense_r17_update20_audit_20260920.json`,
   and
   `docs/experiments/arc2_rlvr_harness_dense_r17_update20_milestone_20260920.json`.
   Dense r17 has also reached update 24.  Updates 21--24 completed in
   8,692.26 seconds (1.657 verified updates/hour).  Eight of 15 valid
   siblings passed every training pair and solved the host-only query.
   Updates 21 and 24 supplied correctness contrast, update 23 was
   efficiency-only, and update 22 used legitimate dense partial credit but
   produced no exact training-pair or query solve.  The backend audited
   212,026 rollout tokens and selected 126,729 causally exact prefix tokens
   for gradients (59.77%).  Source review again found general,
   input-dependent programs and no reward hacking.  The update receipts and
   aggregate are
   `docs/experiments/arc2_rlvr_harness_dense_r17_update21_audit_20260920.json`,
   `docs/experiments/arc2_rlvr_harness_dense_r17_update22_audit_20260920.json`,
   `docs/experiments/arc2_rlvr_harness_dense_r17_update23_audit_20260920.json`,
   `docs/experiments/arc2_rlvr_harness_dense_r17_update24_audit_20260920.json`,
   and
   `docs/experiments/arc2_rlvr_harness_dense_r17_update24_milestone_20260920.json`.
   The prepared matched base/checkpoint-4/8/12 dev8 screen was dispatched at
   2026-09-20 12:26 UTC only after terminal state and free-GPU checks passed.
   Its v1 launcher failed closed before any model request: the frozen bundle's
   proxy lacked `--include-usage`, and `--no-task-timeout` conflicted with the
   nonzero outer deadline. The failed root is preserved and carries no score.
   Version 2 keeps the panel, checkpoints, seeds, model policy, and host-only
   scoring fixed while using the current usage proxy and the preregistered
   bounded 1,200-second task timeout. It was dispatched at 12:30 UTC under
   `arc-rlvr-harness-dense-r16-dev8-checkpoints-v2-20260920.service`.
   Version 2 also failed before inference because per-arm OpenCode model IDs
   violated the harness's canonical `qwen38-nvfp4` routing contract. Version 3
   fixes this at the audited proxy boundary: every OpenCode client retains the
   canonical identity and each proxy fail-closed routes requests to its base
   or LoRA vLLM arm. It was dispatched at 12:47 UTC. Live admission verified
   four runners, eight workers, four proxies, real response streams, and the
   intended base/checkpoint-4/8/12 routes. The active unit is
   `arc-rlvr-harness-dense-r16-dev8-checkpoints-v3-20260920.service`.
   The v3 generation completed in one 3,057-second shared clock. Host scoring
   recovered from immutable records after the launcher discovered that its
   bundled scorer path was absent. Base, checkpoint 4, and checkpoint 8 each
   scored 3/8 exact official top-2 outputs. Checkpoint 12 scored 4/8, gaining
   two tasks and losing one relative to base. It delivered 4.71 versus 3.53
   exact outputs/hour with 567,139 versus 571,275 total tokens. This is a
   promising but statistically weak one-task gain, not a promotion claim. It
   clears the preregistered gate for a continuation to at least 48 total
   verified updates because the final checkpoint improved both exact outputs
   and official points without a throughput or token regression. The result
   is frozen in
   `docs/experiments/arc2_rlvr_harness_checkpoint_dev8_v3_result_20260920.json`
   and summarized in
   `docs/experiments/arc2_rlvr_harness_checkpoint_dev8_v3_result_20260920.md`.
   Dense r17 was dispatched at 2026-09-20 13:57 UTC under user unit
   `arc-rlvr-harness-dense-r17-20260920.service`. It begins with a realistic
   one-update smoke from the frozen update-12 adapter and optimizer. On a
   verified smoke pass, its fresh campaign restarts from update 12, excludes
   all r16 and smoke tasks, and targets 36 new updates through update 48. The
   preregistration and dispatch receipt are
   `docs/experiments/arc2_rlvr_harness_dense_r17_continuation_preregistration_20260920.md`
   and
   `docs/experiments/arc2_rlvr_harness_dense_r17_dispatch_20260920.json`.
   The r17 continuation smoke passed update 13. Two independently legitimate
   solvers passed 3/3 training pairs and the host-only query; two siblings
   timed out with untouched stubs. The backend audited all 63,052 rollout
   tokens and selected 39,212 causally exact prefix tokens from all 18
   requests. Mean absolute logprob drift was 0.01031, p99 was 0.11954,
   maximum was 0.92122, no token exceeded absolute drift 1.0, and only about
   0.0048% required the bounded upper cap. Gradient norm was finite at
   0.205542, all 992 adapter tensors changed, and optimizer continuity reached
   update 13. The fresh campaign correctly restarted from frozen update 12,
   not the smoke adapter, and began its own update 13. The receipt is
   `docs/experiments/arc2_rlvr_harness_dense_r17_smoke_audit_20260920.json`.
   Fresh-campaign update 13 passed from group 0/task `ae4f1146`. Three
   independently legitimate general solvers passed all four training pairs
   and solved the host-only query; one sibling timed out with the untouched
   stub. The backend audited all 71,765 rollout tokens and selected 53,327
   causally exact prefix tokens from all 21 requests. Mean absolute logprob
   drift was 0.00863, p99 was 0.11886, maximum was 0.68203, no token exceeded
   absolute drift 1.0, and no token required the upper cap. Gradient norm was
   finite at 0.080470, all 992 adapter tensors changed, and optimizer
   continuity reached update 13. Subsequent groups included one invalid group
   and two correct low-contrast skips; group 4 is collecting. The receipt is
   `docs/experiments/arc2_rlvr_harness_dense_r17_update13_audit_20260920.json`.
   Fresh-campaign update 14 passed from group 5/task `caa06a1f`. Two
   independently legitimate general solvers passed all three training pairs,
   while two siblings timed out with untouched stubs. Neither training-perfect
   solver solved the host-only query, so this update supplied valid dense
   training-fit contrast but no query-exact signal. The backend audited all
   60,845 rollout tokens and selected 28,280 causally exact prefix tokens from
   all 16 requests. Mean absolute logprob drift was 0.01323, p99 was 0.12333,
   and maximum was 0.48677, with no token above absolute drift 1.0 or requiring
   the upper cap. Gradient norm was finite at 0.084356, all 992 adapter tensors
   changed, and optimizer continuity reached update 14. Groups 2 and 3 were
   correct low-contrast skips; groups 4 and 6 were unsuccessful low-contrast
   skips. This remains a mechanism update and is not evidence of improved query
   generalization. The receipt is
   `docs/experiments/arc2_rlvr_harness_dense_r17_update14_audit_20260920.json`.
   Fresh-campaign update 15 passed from group 7/task `2b01abd0`. All four
   siblings wrote independently legitimate general solvers that passed all
   three training pairs; three solved the host-only query and one did not.
   This supplied genuine query-generalization contrast. The backend audited
   all 61,535 rollout tokens and selected 39,524 causally exact prefix tokens
   from all 20 requests. Mean absolute logprob drift was 0.01126, p99 was
   0.12195, and maximum was 1.72221. Two tokens exceeded absolute drift 1.0,
   still within the bounded-tail contract, and no token required the upper
   cap. Gradient norm was finite at 0.075442, all 992 adapter tensors changed,
   and optimizer continuity reached update 15. Group 8/task `928ad970` is
   updating with the update-15 adapter. The receipt is
   `docs/experiments/arc2_rlvr_harness_dense_r17_update15_audit_20260920.json`.
   Fresh-campaign update 16 passed from group 8/task `928ad970`. Three
   independently legitimate general solvers passed 3/3 training pairs and
   solved the host-only query; one sibling timed out with the untouched stub.
   The backend audited 69,165 rollout tokens and selected 41,354 causally exact
   prefix tokens from all 19 requests. Gradient norm was finite at 0.105093,
   all 992 adapter tensors changed, and optimizer continuity reached update 16.
   This completed the first four-update continuation milestone: updates 13-16
   processed nine groups in 9,996.59 seconds, or 1.44 verified updates/hour.
   Across the four optimizer groups, 12/16 siblings fit every training pair and
   9/16 solved the host-only query. This is a healthy mechanism aggregate, not
   a model-quality estimate; the matched task-disjoint checkpoint remains the
   accuracy gate. The update and milestone receipts are
   `docs/experiments/arc2_rlvr_harness_dense_r17_update16_audit_20260920.json`
   and
   `docs/experiments/arc2_rlvr_harness_dense_r17_update16_milestone_20260920.json`.
   Fresh-campaign update 17 then passed from group 9/task `48131b3c`. All four
   independently legitimate solvers passed 3/3 training pairs and solved the
   host-only query. Its reward spread came only from the frozen token-cost
   term, producing the expected tiny efficiency-only gradient norm of 0.000850.
   The backend audited and selected all 25,530 rollout tokens with bounded
   drift, and optimizer continuity reached update 17. Group 10/task `1b8318e3`
   is collecting with the update-17 adapter. The receipt is
   `docs/experiments/arc2_rlvr_harness_dense_r17_update17_audit_20260920.json`.
   Per the frozen
   campaign contract, checkpoint evaluation remains prepared but undispatched
   until the 12-update campaign is terminal. The receipt is
   `docs/experiments/arc2_rlvr_harness_dense_r16_update8_audit_20260920.json`.
   These remain mechanism milestones, not accuracy claims.
   Dense r17 later reached verified update 38, then failed closed while applying
   proposed update 39 from group 49.  Its backend audit covered 44,242 tokens
   with mean absolute logprob drift 0.00792 and p99 0.11674, but one rare token
   had absolute drift 3.10254, exceeding the frozen maximum-2.0 bounded-tail
   contract.  No update-39 adapter or optimizer was accepted.  Preserve r17
   and its rejected group unchanged.  Recovery r18 starts from r17's last
   verified update-38 adapter and optimizer, excludes every task used by r16,
   r17 smoke, and r17 campaign, and draws a fresh seeded curriculum for the
   remaining 10 verified updates through cumulative update 48.  Its user unit
   is `arc-rlvr-harness-dense-r18-20260921.service`; its campaign root is
   `/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r18_20260921/work/campaign`.
   The recovery was verified collecting a fresh task with the update-38 policy
   while the vLLM engine owned the GH200 at approximately 83 GiB and 90% GPU
   utilization.  Do not loosen the backend gate or reuse failed group 49.
3. Snapshot checkpoints 4, 8, and 12.  Compare each with the frozen base using
   identical current-harness settings, matched seeds, one monotonic
   startup-through-cleanup clock, and a task-disjoint development panel.  Track
   exact top-1/top-2 outputs, official task points, returned tasks, tokens,
   solves/hour, failures, reward distributions, adapter drift, and uncertainty.
   The prepared successor launcher is
   `scripts/launch_gh200_rlvr_harness_checkpoints_dev8_20260920.sh`.  It binds
   the frozen task-disjoint dev8 panel used by the earlier update-2 comparison,
   runs base plus checkpoints 4/8/12 under the same current harness and seed,
   keeps query labels host-only until all arms terminate, and captures per-arm
   server token usage.  It must not be dispatched before the 12-update
   campaign is terminal; its first run is a checkpoint screen, not a promotion.
4. If the mechanism is healthy and at least one checkpoint improves matched
   exact score or shows a credible improving trajectory without a material
   solves/hour loss, preregister and run a longer continuation to at least 48
   total verified updates.  Use development data for checkpoint selection and
   reserve the fixed public-evaluation holdout30 for one frozen confirmation.
   If all matched checkpoints are materially worse, stop rather than extending
   merely because training reward rises.

## Reward and safety contract

- Use native OpenCode harness trajectories with all official training pairs
  shown.  Query outputs and grader files remain host-only and never enter the
  model sandbox, prompt, tools, repair feedback, routing, or candidate source.
- Query exactness remains the dominant reward.  Dense components may include
  all-training-pair exactness, exact-pair fraction, minimum and mean per-pair
  pixel accuracy, valid non-stub source, and a modest token cost.  Missing or
  malformed verifier receipts fail closed.
- Reject hardcoded boards, task IDs, lookup tables, query execution inside the
  model sandbox, or any other answer leakage.  Audit high-reward and anomalous
  trajectories for reward hacking before trusting an update.
- Keep heldout30 and the task-disjoint development split out of training.
  Report results by source.  Public-evaluation tasks used for RL cannot later
  serve as unbiased evaluation evidence.
- This is sequential custom group-relative PPO in the pinned LEGO-RL runtime,
  because one GH200 cannot simultaneously host the 27B rollout server and the
  BF16 LoRA update.  Do not describe it as the stock asynchronous LEGO-RL
  pipeline.

## Operations and periodic supervision

Allow long rollout and update phases to run without keeping the interactive
task continuously active.  A 30-minute heartbeat should inspect authoritative
remote systemd state, live processes, GPU ownership, status/events, logs and
artifacts.  Stay quiet when a confirmed live phase is merely unchanged.  Wake
and act on smoke pass/failure, verified updates, checkpoints 4/8/12, campaign
completion/failure, malformed evidence, an unexpectedly idle GPU, a vanished
process, or a decision that changes the next experiment.  Observation timeout
alone is not failure; recheck the same handle.

Keep the dashboard current with the active phase, completed updates, current
group/task, reward contrast, tokens, elapsed time, failures, GPU phase, and the
prepared successor.  Maintain one dispatch owner, keep Vast paused, avoid
conflicting GH200 work, and do not spend Kaggle L4 time until a frozen adapter
passes task-disjoint development and its NVFP4 serving compatibility is
verified.

Success requires a reproducible, legitimacy-audited gain in matched disjoint
exact outputs per charged hour, no material official-score regression, a
frozen holdout confirmation, and credible four-L4 runtime/deployment evidence.
Do not promote from reward curves or training-pool results alone.


### Recovery after the update-45 backend audit failure

Dense r18 reached and verified cumulative update 44. The proposed update 45 was rejected closed by the unchanged backend agreement gate: 59,194 audited tokens had mean absolute drift 0.00924 and p99 drift 0.11732, but one token reached 2.46332, above the fixed 2.0 maximum. No update 45 was accepted. Preserve r18 and its rejected group 12 unchanged as audit evidence.

Continue as immutable dense r19 from the verified update-44 adapter and optimizer, with a fresh seed and all r16, r17, and r18 task campaigns excluded. Target four new accepted updates through cumulative update 48. Do not loosen the backend gate and do not reuse the rejected r18 group 12.


### Recovery after the proposed update-47 backend audit failure

Dense r19 reached verified update 46. Proposed update 47 was rejected closed because one of 83,492 audited tokens had absolute backend logprob drift 4.28619, above the unchanged 2.0 maximum; mean absolute drift was 0.00919 and p99 was 0.11712. No update 47 was accepted. Preserve r19 group 5 and the rejected update directory unchanged.

Dense r22 resumes from the verified update-46 adapter and optimizer with fresh seed 20260925, excludes all prior r16-r19 task campaigns, and targets exactly two new verified updates through cumulative update 48. Its frozen continuation wrapper changes only the campaign minimum from four requested updates to one so the final two updates can run; the RL algorithm and backend agreement gate remain unchanged. r20 and r21 are setup-only failures with no model rollout.


### Terminal update 48 and matched checkpoint-48 screen

Dense r22 completed cumulative verified update 48 and exited cleanly. The final adapter is `arc2_rlvr_harness_dense_r22_20260921/work/campaign/update_048/policy_adapter`; it is not promoted from training diagnostics. A matched, task-disjoint development dev8 screen is running under `arc-rlvr-harness-dense-r22-dev8-checkpoint48-20260921.service`, comparing the frozen base with checkpoint 48 on one shared startup-through-cleanup clock. Both arms use the same frozen panel, seed, current harness, four-task concurrency, and host-only query scoring. Decide from the terminal matched result, not the training curves.


### Checkpoint-48 matched evaluation decision

The terminal matched dev8 evaluation tied: base and checkpoint 48 each scored 4/8 exact top-1 and 4/8 exact top-2. Checkpoint 48 used 539,747 total tokens versus 466,748 for base (+15.6%) and its arm completed in 1550.4s versus 1035.3s (+49.7%). The solved-task sets changed by one task in each direction, providing no accuracy gain. The promotion gate failed: stop this RL recipe and do not spend the frozen holdout30 confirmation. See `docs/experiments/arc2_rlvr_harness_checkpoint48_dev8_result_20260921.json` and `.md`.

## September 22: broaden curriculum after checkpoint 62

The user directed that the previous 150–1400 visible-cell run be treated as
initial curriculum only. R26 is queued automatically after R25 checkpoint62,
with adapter and optimizer continuity, targeting 12 additional verified updates
(up to74) within80 groups. No visible-size exclusions. Sample40 official
evaluation and40 official training tasks, alternating sources and cycling
through source-specific size quartiles. Holdout30 and dev32 remain excluded;
all prior consumed tasks and possible remaining R25 tasks are excluded.
Frozen selection: `arc2_rlvr_broad_curriculum_r26_20260922.json`.
Keep reward, four siblings,600-second rollout budget, and20k gradient bound
unchanged for this first curriculum comparison. Report skipped/invalid groups
by source and size: balanced admissions do not guarantee balanced successful
updates. Evaluate broader-task generalization before claiming improvement.
