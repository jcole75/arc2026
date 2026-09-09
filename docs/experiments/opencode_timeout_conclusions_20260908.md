# Timeout audit: what the previous results establish

The recent poor OpenCode public-evaluation results do not establish that the underlying solver cannot solve the tasks. Most original/inspection/RLM tasks were interrupted during solving. Their scores remain measurements of the particular fixed-budget harness; they are not uncapped accuracy ceilings. Correctly scored completed predictions remain valid.

This review preserves the existing run artifacts and scores. The audit is read-only with respect to generation: no held-out answers, score feedback, prompt changes, or restarts were sent to the active uncapped runs.

## Recent matched random15 panel

All four rows below use the same fixed ARC-AGI-2 public-evaluation panel of 15 tasks and 23 query inputs. Official-equivalent scoring averages queries within each task and divides by all 15 tasks. A completed record with empty predictions contributes zero; a successful wrapper exit does not mean its model stages completed normally.

| Run | Official top-2 | Wall time including startup | Stopping evidence | What remains established |
|---|---:|---:|---|---|
| Original OpenCode control | 1/15 | 1,084.28 s | 14/15 solver stages hit approximately 830 s; all 14 direct delivery fallbacks failed to extract executable source | 1/15 under that harness and budget; not original solver's uncapped ceiling |
| Training-inspection control | 2/15 | 1,068.62 s | 13/15 solver timeouts; one of 13 direct delivery fallbacks yielded source, which failed training verification | 2/15 under that harness and budget; no supported claim that inspection intrinsically adds exactly one solve |
| RLM external-context run | 2/15 | 1,275.79 s | 13/15 solver stages hit approximately 830 s, then their native delivery continuations hit approximately 360 s; all 13 lacked predictions | Heavily deadline-limited outcome; clean outer exit was not evidence of normal task completion |
| Visual pseudocode-to-code | 1/15 | 835.16 s | No explicit wall-clock timeout in saved stage receipts; two pseudocode stages ended at output-token length limit | The root-timeout explanation does not account for all visual failures; output limits and incorrect hypotheses still matter |

There is an additional comparison confound: original and inspection used a direct no-tools delivery call with thinking disabled and an 8,192-token output allowance after the analysis cutoff. The later RLM run used a native OpenCode session continuation. These are different delivery policies. They should not be presented as an isolated experiment measuring only RLM or inspection.

The visual token-limit tasks were `981571dc` and `dd6b8c4b`. A token-limit event does not prove that a correct answer would have followed with more tokens.

## Older controls and GRPO: separate causes

The historical review found that the full-concurrency original control's eight timeout-flagged tasks had **no solver-stage timeout**: the flags came from one-second recovery/final-candidate stages, while eight solvers hit an unchanged-step cap. Its 3/15 result is valid for that configured policy and is not explained by the same 830-second root cutoff as the recent random15 controls.

The paired original/v3 runs also show a distinct issue: v3 exhausted the pseudocode output limit on five unique tasks in each of two seeds, and its extra stages left different amounts of shared wall time for solving. The numerical score/time observations remain valid; a claim about pseudocode's intrinsic efficiency is not isolated by that comparison. See the [historical addendum](opencode_historical_timeout_addendum_20260908.md) for exact arms, gates, and provenance.

The GRPO/distillation review identifies an outer-budget issue. Six hard support-fold15 arms had explicit 600-second startup-inclusive caps and exit 137 after the approximately 30-second termination allowance. Their final candidate records covered only 1–2/15 tasks, despite 22–31 completed AIRV attempts. The 27B GRPO validation arms similarly stopped after 900-second caps with 11/16 and 9/16 final task records; 9B comparisons used 462 seconds. These are real fixed-budget outcomes. AIRV intentionally retains verified candidate rows, so missing rows alone do not prove a publication bug or loss of successful candidates. The evidence limits any claim about unconstrained model quality; it does not establish that GRPO would beat the base model with more time. See the [GRPO/distillation addendum](opencode_grpo_timeout_addendum_20260908.md) for the arm-by-arm receipts, controls, and explicitly unconfirmed cutoffs.

The current [uncapped RLM addendum](opencode_rlm_uncapped_audit_20260908.md) records an interim 6.5/15 official-equivalent top-1/top-2 points with 13 tasks complete, later advancing to 14/15 complete with the same points, compared with the old 2/15. This is a fresh run, not continuation of the old stopped streams, so individual gains cannot all be attributed causally to extra seconds. It demonstrates greater attainable score under the revised uncapped policy, at much higher elapsed time. The later snapshot has one active task, `7b3084d4`; the full120 is queued.

## Why the first audit needed expansion

The initial Sept7 scan looked primarily at final task rows. Outer AIRV frequently publishes only training-verified candidates there; failed samples are stored in `metadata.outer_airv_attempts[].raw_records`. Some runs have zero final rows despite many attempts. Version 2 reads both locations, retains zero-final-row runs, checks planned task counts, separates token and step limits, and collects adjacent exit/budget receipts.

The inventory consists of artifact snapshots, sometimes several arms or checkpoints of one experiment. Its counts must not be described as counts of independent experiments. Missing final rows do not imply the tasks were never attempted. Active workers at the final saved checkpoint do not by themselves prove an outer timeout; the terminal receipts and execution settings are necessary.

## Token-accounting correction

The public RLM observer previously derived its `exact` flag only from helper-call completeness. The bounded root stages explicitly record `scope=completed_steps_only` and `interrupted_generation_tokens_included=false`, so reported tokens cannot be treated as exact. The old bounded status also still summed the same task stages once per query: 5,314,267 tokens across 23 copied query rows. Task deduplication yields **3,495,459** reported tokens (2,853,756 prompt + 641,703 completion), still a lower bound. The bounded status was regenerated with this existing deduplication fix. The observer now also checks interrupted root stages and unfinished task coverage before marking totals exact. Helper availability remains a separate field. Only the local observers were restarted; remote inference was untouched.

## How to use the evidence going forward

1. Preserve official scores against the full scheduled denominator. Publish coverage and stop reason alongside each score: verified, normal model stop, task deadline, global interruption, token limit, step limit, execution failure, or still running.
2. Report successful process exit separately from successful task completion. Distinguish a timeout followed by recovery from a timeout that left no prediction. Do not count shared task stages repeatedly across query rows.
3. Keep the current uncapped 15 and 120 runs as capability-and-runtime diagnostics. Removing deadlines does not itself satisfy the competition speed target. Retained helper/code-execution guards and output-token ceilings must remain visible.
4. Compare policies on the same panel, server settings, concurrency, seed schedule, and startup-inclusive wall budget. Keep a separately named uncapped reference. Changing delivery format, thinking mode, or step caps is an additional experimental factor.
5. Save immutable prediction checkpoints and provider usage during the run. Score those checkpoints afterward on the host to build official top-2 points versus elapsed time and tokens. Do not backdate a final solve to an earlier reasoning event. Interrupted usage that was not reported is a lower bound, not zero.
6. Choose production stopping rules from training-verifier behavior and matched solve-rate experiments. Test answers may be used only for host-side evaluation, never to choose whether a running task should receive more effort. Test the selected policy on a separate panel before broad claims.

## Reproduction and evidence

Run `PYTHONPATH=src:scripts python3 -m pytest -q tests/test_opencode_timeout_censoring.py`, then `python3 scripts/audit_opencode_timeout_censoring.py`. Ten focused audit/observer tests pass. The tests cover query deduplication, recovery after a timeout, failed AIRV attempts with no final rows, token/step limits, malformed prediction containers, and rejection of model-authored text as execution evidence.

The [expanded inventory](opencode_timeout_censoring_audit_20260908.md) and [machine-readable evidence](opencode_timeout_censoring_audit_20260908.json) contain exact source paths, SHA256 hashes, per-task evidence, planned coverage, and adjacent exit receipts. Live uncapped record inputs are copied to immutable SHA256-named audit snapshots on the 8T archive so ongoing generation cannot overwrite the evidence. The previous [Sept7 scan](opencode_timeout_censoring_audit_20260907.md) is retained and marked superseded.
