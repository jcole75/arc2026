# Historical prompt and rescue-workflow audit

**Scope correction, September 24:** this audit covered two September 15 runs,
not the full prompt history. Earlier runs did include all training pairs in the
initial prompt, and September 1 successive-reveal runs have saved native session
evidence. The [expanded training-pair history audit](arc2_training_pair_history_audit_20260924.md)
reconstructs those experiments, the September 7 externalization decision and
R29's actual prompts. The September 15 findings below remain valid within their
stated scope; they cannot establish that inline/reveal experiments never occurred
or that external-only presentation won a clean comparison.

The audit compares saved model requests, task records and effective workspace
configuration from the September 15 **18/43** record, the **15/63** all-multi
run, and the completed R49 base arm. It does not change R49 or its prompts.
The trained checkpoint74 arm was still generating at 17:10 UTC on September 23.

## What actually changed

| Component | Historical record18 / all-multi15 | R49 |
| --- | --- | --- |
| Main system prompt | Original SWE prompt, 9,876 characters | Identical except the environment date |
| Task prompt | Identical for the same task in both historical runs | Adds the quick-conclusion paragraph and a helper-deadline clarification |
| Training boards | External persistent REPL; empty inline training heading | Same presentation |
| Query boards | All query inputs once in the shared task prompt | Same presentation |
| Tools and autonomous-artifact instructions | Same schema and artifact contract | Unchanged |
| Rescue prompt text | Commit best hypothesis, write solver immediately, run training tests | Exactly unchanged |
| Rescue execution | Thinking disabled until the first nonstub candidate is captured | Thinking enabled; first-candidate capture disabled |
| Separate candidate repair | Restore normal thinking and explicitly request training-feedback repair | This branch is not entered |
| Compaction system prompt | Same generic summarization text | Unchanged text |
| Compaction request setting | No thinking override | Explicit `enable_thinking=false` |
| Post-compaction continuation | Generic continue-or-ask-for-clarification message | Exactly unchanged |

For shared task `247ef758`, the two historical user prompts are byte-identical:
3,352 characters, SHA256
`1e4fae9d055dc34f9f18538521c77732664b5a1a8c19311a4c2432c0d00bd73b`.
R49's prompt is 3,651 characters. Removing only the following paragraph and
the helper phrase `, within your existing task deadline` reproduces that
historical task prompt exactly:

> Work under a small time budget. Form one concrete rule quickly, write a rough runnable solver early, and test it against every training pair. Reject a rule as soon as a training pair contradicts it. Avoid enumerating alternatives unless the current solver fails.

Main system hashes are `b6806e4d191f9fa22d951dda19d1c018b2e6eaf62681675fbb52df57625a60a1`
historically and `125f0621c3fdd7e021408eb9a065b2f84b2ed68ecfa1c69a498423cc5bf3e9df`
for R49. Their full diff is one date line. Native tool schemas and the
262-character autonomous artifact contract are identical. Both old and new
wire requests wrap the task text in literal quotes; this packaging is also
historical, not a new explanation for the score difference.

## The important behavior hidden behind the thinking switch

The historical rescue sequence was:

1. Explore with normal thinking until the main stage stops.
2. Ask the model to commit its current hypothesis with thinking disabled.
3. Stop that rescue as soon as a nonstub solver is captured and checked on the
   training pairs by the host.
4. If the training check fails, restore normal thinking and send this message
   in the same session:

> Your candidate is saved in solver.py. The host training-only verifier did not pass. Run the unchanged tests.py, inspect the training feedback, and repair or replace the transformation. Continue until the general solver passes the training examples.

The frozen R49 evaluator couples `stop_after_first_nonstub` to
`no_write_rescue_disable_thinking`. Setting rescue thinking on therefore
changes both generation mode and stage transitions. `first_candidate_stop`
is no longer enabled, so the separate `first_candidate_thinking_repair`
condition cannot be satisfied. The thinking-enabled rescue can still write
and repair code within its own stage; the difference is the forced first
artifact, verifier checkpoint, explicit repair message, and separate repair
stage with its own remaining-budget/step policy.

This was an effective-policy change, not merely a different reasoning flag.
The user's later request to enable rescue thinking did not establish that
the coupled workflow change was beneficial.

| Observed saved task path | Record18 | All-multi15 | R49 base |
| --- | ---: | ---: | ---: |
| Tasks with recorded stages | 17 | 12 | 22 |
| Tasks reaching separate thinking repair | 10 | 8 | 0 |
| Final correct outputs from tasks on that repair path | 11 of 18 | 9 of 15 | Not applicable |

Historical records contain completed task trajectories; other scheduled
tasks were censored by the shared run cutoff. R49 has 30 task receipts but
only 22 with stage traces. These stage counts are not all-attempt or
all-scheduled-task success rates. The score association does not establish
the causal gain from repair: there are different panels, seeds, trajectories
and other settings. It does establish that the separate repair path was
material in the historical successful runs.

The actual capture contains the identical rescue text in all three runs;
both historical runs also contain the quoted repair message. R49 has no
such repair message. All 104/87 captured historical compaction requests
use the default thinking setting; all 81 R49 base compaction requests
explicitly disable thinking. These are capture counts, including retries,
not counts of completed compactions.

## Interpretation and next comparison

SWE was not replaced, and removing inline training boards was not a new
regression: the stronger historical experiments also used external boards.
The prior shorter-system-prompt result (7/49 versus SWE 9/49) supports keeping
SWE as the control, but does not identify the cause of the present gap.

The strongest newly identified discrepancy is the lost forced-candidate
then thinking-repair sequence. A clean follow-up should hold the panel,
clock, model, sampling and initial prompts fixed while testing that sequence
explicitly. The quick-conclusion addition and compaction thinking setting
are separate changes; do not combine them with an inline-training treatment
and call it a prompt-only comparison. Current R49 checkpoint74 continues
unchanged, as requested. No new GPU experiment is dispatched by this audit.

## Evidence

- [Exact task-prompt diff](arc2_historical_prompt_audit_20260923/247ef758_user.txt.diff)
- [Exact SWE diff](arc2_historical_prompt_audit_20260923/system.txt.diff)
- [Saved rescue prompt](arc2_historical_prompt_audit_20260923/rescue_prompt.txt)
- [Saved thinking-repair prompt](arc2_historical_prompt_audit_20260923/thinking_repair_prompt.txt)
- [Capture evidence and request paths](arc2_historical_prompt_audit_20260923/capture_evidence.json)
- [Machine-readable comparison](arc2_historical_prompt_audit_20260923/SUMMARY.json)
- [Broader evaluation-process review](arc2_rlvr_evaluation_process_review_20260923.md)

Run identifiers:

- `opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1`
- `opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1`
- `arc2_rlvr_rescue_reclaim_r49_20260923` (base arm)
