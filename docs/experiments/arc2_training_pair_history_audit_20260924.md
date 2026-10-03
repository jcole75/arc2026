# Training-pair presentation: reconstructed history, September 24

The user was correct: full training pairs were previously placed in the initial
prompt, and successive-reveal experiments really ran. The September 23 audits
looked too narrowly at September 15 and a cancelled September 19 comparison.
They did not justify a general statement that we had not used inline boards or
progressive revelation. This audit corrects that omission using actual HTTP
requests, native session messages, frozen records and terminal receipts.

R56 remains unchanged and running. Its separately exported checkpoint74 tensors
are byte-identical to the preserved weights, and its live adapter-effect and
native solver gates passed. No new training or GPU experiment was launched for
this investigation. The watcher now holds new training and automatic successors
while the prompt-policy question is resolved.

## What actually ran

| Date and experiment | Demonstrations presented to the model | Result and evidence limit |
| --- | --- | --- |
| September 1, stateful successive-reveal direct-code screen | One training pair, then additional training evidence while retaining the conversation; full-context control received all pairs | Both arms 0/6 query outputs on four tasks. Stateful reveal used 60,230 output tokens and 436.05 summed request seconds versus 5,925 and 46.28. These are small mechanism-screen results, not a claim that all progressive policies fail. |
| September 1, recovered native OpenCode two-pair reveal | Two complete pairs in the initial user message; later controller messages reveal another training output and update the training files in the same session | Full-context control 1/6 outputs; reveal 0/6, with no reveal task passing all training pairs. The reconstructed comparison has a declared protocol deviation: the old control also exposed unlabeled test inputs in a workspace file. No query labels were exposed, but it is diagnostic evidence, not a clean promotion test. |
| September 7, persistent-REPL training15 | All training boards inline, plus a REPL for computation | 12/15 on the official-training sanity panel in 982.86 seconds. The original native control was 13/15 in 982.25 seconds. |
| September 7, new external-context RLM training15 | Training boards removed from the initial prompt and README, supplied through the persistent REPL; helper calls also added | 15/15 in 1,104.30 seconds. It failed the predeclared 982.25-second speed gate. A separately identified exploratory public run followed; the training result was not a public-evaluation win. |
| September 8, original versus external RLM random15 | Original: all training pairs inline. RLM: external pairs plus different workflow/time settings | Original 3/23 exact outputs, 3/15 task points, 2,100.53 seconds. RLM 9/23 outputs, 7.5/15 task points, 7,837.53 seconds. RLM improved eventual accuracy but took 3.73 times as long; task points/hour fell from 5.14 to 3.44. The combined speed/score gate failed. |
| September 15, the 18-output record and all-multi reference | External training pairs; all query inputs in the initial prompt | The recorded 18/43 and 15/63 results did use external context. They were different panels/policies from today's holdout comparison, not an inline-versus-external ablation. |
| September 19, dedicated inline-training comparison | Intended external control versus inline treatment | Both have `CANCELLED.json`, `score_eligible=false`, and no final records file. This experiment established neither a win nor a loss. |

The September 7 externalization was an intentional RLM treatment, not a recent
accidental deletion. It then became the reference for subsequent RLM work. The
evidence located here supports continued investigation of that combined system;
it does **not** establish that omitting the boards itself was beneficial or that
external-only presentation won the stated score-throughput objective.

## Direct prompt verification

For September 7's inline REPL and September 8's original control, all 30 unique
task prompts contain every complete training input and output from the archived
fixtures. All 30 match their initial HTTP user messages. September 7's external
RLM and September 8's RLM also each have 15/15 initial HTTP matches, with zero
inline training boards and explicit external-context instructions.

The recovered native reveal sessions preserve the actual user messages, including
two `Example ... input/output` pairs at the start. For task `2d0172a1`, the saved
round receipts reveal indices `[1,2]`, then `[1,2,3]`. The later message says:

> Continue the same OpenCode session and preserve useful work. The controller revealed the fixed next training output...

It includes `REVEAL_DELTA_JSON` with `revealed_training_index: 3` and the true
**training** output. The input and complete pair are available in the updated
README/data file. This is direct evidence of the experiment the user remembered,
not confusion with AIRV's progressive view scheduling or later verifier-feedback
injection. All four recovered tasks have native session evidence. The separate
balanced4 retries were infrastructure-invalid; confirm8 was staged, and no
completed confirmation result was located. They must not be counted as successes.

I re-read the exact initial HTTP requests from the September 15 record and
all-multi run. They explicitly externalize the training pairs. All 17 and 12
completed task records respectively have the same presentation. This narrower
finding from the previous audit remains correct; it never established the
presentation used throughout the earlier research history.

The older August 26 best44 archive illustrates why template fields alone are
insufficient: its record `prompt` fields contain generic instruction templates,
not complete task-specific user messages. The absence of board headings in
those fields is **unknown presentation**, not proof of externalization. That
archive's 21/50 score also took six hours and is not a one-hour comparator.

## What the RL campaign received

Every one of **64 R29 episodes across ten groups** was checked against its saved
initial HTTP request:

- 64/64 start with external-context instructions and **zero inline training
  pairs**. All initial requests include the expected number of query inputs.
- 64/64 workspace `arc_data.json` files contain exactly the challenge's complete
  training pairs and no test entries. Thus this was retrieval-based access to
  demonstrations, not training with demonstrations removed from the environment.
- The first and last saved episodes from twelve discovered dense campaigns,
  R15 through R29 where those campaign paths exist, give 24/24 additional sampled
  external-context records. This is a sample of the older lineage, not an
  exhaustive HTTP audit of every earlier rollout.
- A cumulative literal-grid scan of captured tool replies finds all training
  boards in 50/64 R29 trajectories and at least one in 62/64. This is a heuristic
  data-access diagnostic: small/common grids can match incidentally, alternate
  encodings or derived summaries may not match, and cumulative appearances do
  not prove simultaneous retention after compaction. Missing matches are not
  proof that the model lacked useful training information. The initial-request
  finding above does not depend on this heuristic.

The old goal text says "all official training pairs shown" without defining
initial prompt versus retrievable files. The implementation did not enforce an
initial-prompt guarantee. That ambiguity should have been resolved and bound to
actual prompt receipts before treating the policy as settled.

Changing future inference to inline pairs changes the rollout distribution.
Checkpoint74 has no established efficacy for that changed presentation. However,
the absence of inline boards alone does not make every saved gradient or weight
invalid: demonstrations were available through tools, and R56 evaluates the same
external presentation. Finishing R56 is useful for that policy-specific question.

There is a **separate confirmed training defect**: the historical loader audit
found that R29 rollout serving did not activate its changing adapters. Real
optimizer updates and captured-logprob correction remain preserved, but this is
not verified on-policy training. See the
[namespace audit](arc2_rlvr_lora_namespace_history_audit_20260924.md). Do not resume
R29's optimizer as a validated campaign. R56's corrected serving export fixes
activation for this evaluation; it cannot retroactively fix earlier rollouts.

## Conclusion and next controlled question

The current evidence does not identify board omission as the cause of all low
scores. It also does not justify dismissing the user's concern. We changed the
input presentation, bundled it with other workflow changes, and never completed
the clean presentation comparison needed to resolve its score-throughput value.
Later evaluator and adapter-serving bugs further compromised the RL conclusions.

The next useful prompt experiment is a fresh unmodified-base comparison on the
existing holdout30, with the R56 evaluator, stack, seed, queue, time accounting,
SWE prompt, compaction and rescue held fixed. Vary only whether all complete
training pairs are appended to the initial prompt. Retain the REPL and tools in
both arms. Check the actual outgoing prompts against every training fixture;
score the full 50-output denominator and fully charged hour, and report data
retrieval, first solver-write time and coverage alongside accuracy. This is a
proposed bounded comparison, **not dispatched or promoted by this audit**.

The existing `--rlm-inline-training-prompt` flag also adds an instruction not to
spend an initial turn listing the workspace or re-reading `arc_data.json`.
Reusing it unchanged would therefore test a presentation-and-workflow package,
not a strictly board-only change. A board-only comparison must preserve that
instruction text identically across arms. No running bundle was modified.

R56 continues with correctly applied weights. New training waits for an explicit
prompt-policy decision and fresh corrected-serving/real-update acceptance.

## Reproducible evidence

- [Historical prompts and request hashes](arc2_training_pair_history_audit_20260924/HISTORICAL_PROMPTS.json)
- [Complete inline-pair checks](arc2_training_pair_history_audit_20260924/INLINE_COMPLETENESS.json)
- [All R29 initial request checks](arc2_training_pair_history_audit_20260924/R29_PROMPTS.json)
- [Older campaign samples](arc2_training_pair_history_audit_20260924/PRIOR_CAMPAIGN_SAMPLES.json)
- [R29 literal data-access diagnostic](arc2_training_pair_history_audit_20260924/R29_TRAINING_DATA_ACCESS.json)
- [Rechecked September 15 requests](arc2_training_pair_history_audit_20260924/SEPT15_RECHECK.json)
- [Successive-reveal terminal summary](arc2_training_pair_history_audit_20260924/SUCCESSIVE_V2_SUMMARY.json)
- [September 19 cancellation receipts](arc2_training_pair_history_audit_20260924/SEPT19_CANCELLED.json)
- Local prompt extraction tool: `scripts/audit_arc2_training_pair_history_20260924.py`.
  Full extracted prompts and copies of reveal session databases/WAL files are
  under `/media/jcole75/8T/arc2026-runs/arc2_training_pair_history_audit_20260924`.
  Original archives and their checksums were not changed.
- Remote supplemental receipts are under
  `/lambda/nfs/east-3/arc2026-drm/runs/arc2_training_pair_history_audit_20260924`.
- Historical result details: [successive reveal](qwen38_counterexample_reveal_protocol_20260901.md),
  [September 7 RLM switch](opencode_rlm_training15_20260907.md),
  [September 8 comparison](opencode_matched_random15_final_comparison_20260908.md).
