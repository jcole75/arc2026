## Decision

**Deprioritize inline feedback for now; do not allocate the next matched seed to it automatically. Proceed with the already-frozen native-compaction-continuation pair, subject to verifying its first real eligible request transformation.**

The feedback experiment established that diagnostics reached the endpoint. It did **not** establish improved correct-output throughput or a feedback-mediated gain. One small chronological check of existing logs could justify reconsidering replication; another full trajectory review is not necessary first.

All new-run measurements below come from your supplied summary. The new trace packet is not attached, and I have not reviewed its individual trajectories.

## 1. What is established—and what remains possible

### The primary result is a tie at effectively equal occupation

| Measure                                            |   Control | Inline feedback |
| -------------------------------------------------- | --------: | --------------: |
| Top-1 correct outputs                              |      8/43 |            8/43 |
| Top-2 correct outputs                              |      8/43 |            8/43 |
| Tasks returned                                     |     11/30 |           13/30 |
| Fully solved tasks                                 |         6 |               5 |
| Charged seconds                                    | 3,604.429 |       3,603.893 |
| Top-2 correct outputs per charged hour, calculated |    7.9902 |          7.9914 |

The treatment’s **0.536-second shorter occupation** gives an arithmetical rate advantage of approximately **0.015%**, not a substantive performance signal. The result should be described as **zero correct-output improvement at essentially equal charged cost**, rather than a throughput win.

Two more returned tasks did not increase correct outputs; one fewer fully solved task is also not the primary objective. Neither secondary measure establishes a reliable benefit or harm. Top-1 equaling top-2 means the second attempts added no correct outputs beyond the first attempts in either arm—not that second slots were necessarily empty or duplicates.

The stable terminal submission/records hashes and agreement with host scoring support the integrity of this endpoint comparison: the reported tie is not explained by scoring a different pre-/post-stop artifact. Matched initial payloads support treatment isolation at initialization. Neither establishes identical subsequent trajectories or attributes their divergence to diagnostic content.

### There was substantial outcome turnover, not identical performance task by task

At the same 43-output top-2 definition, eight correct in each arm and four control-only correct outputs imply:

* Four outputs correct in both arms.
* Four treatment-only correct outputs.
* Four control-only correct outputs.

The +2 treatment-only task accounts for **half of the treatment-only gains**. This is a mixture of gains and losses that sums to zero, not evidence of equivalence between the policies. It is also not evidence that feedback caused either side of that turnover.

Keep every output in the official comparison. A favorable selected task cannot outweigh the whole-panel tie by narrative attribution.

### Endpoint exposure is established; behavioral use is not

The reported evidence supports several distinct stages:

| Stage                                        | Evidence established                                                                                       |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Verification occurred                        | 25 distinct events across 13 task groups: 14 fail and 11 pass                                              |
| Failure diagnostics reached the endpoint     | Nine distinct failure diagnostics in completed upstream HTTP-200 requests, linked to eligible writes/edits |
| Some exposures have downstream trace linkage | Six linked exposures across three task groups                                                              |
| Incomplete linkage remains                   | Three exposures unmatched because unreturned groups lack records                                           |
| Repeated context inclusion occurred          | Diagnostics recur 32 times in forwarded contexts                                                           |

These counts are not interchangeable. The 25 events are not 25 task successes; the 32 context appearances are not 32 independent interventions or demonstrations of model use. The summary does not establish forwarded exposure for all 11 pass events or explain the delivery status of every failure event.

**No treatment-only correct output is reported among the six trace-linked exposures.** That limits the presently supported positive mechanism story. It does not prove the model ignored the diagnostics, nor that feedback provided no benefit anywhere. The audit is incomplete precisely where unreturned groups lack records, so restricting conclusions to linked, returned groups would introduce completion-based selection.

This also differs from the passive-capture result. An empty final overlay allowed a direct calculation of zero incremental submission contribution on the realized trajectory. Feedback changes subsequent computation; there is no equivalent ordinary-only counterfactual that can be reconstructed simply by deleting the diagnostics afterward.

### The measured verifier cost is small, but total intervention cost is unresolved

The **2.828 aggregate verifier seconds** document the checking work measured by that timer. They do not measure the total incremental GPU occupation or the amount of useful work displaced inside the one-hour window.

The **10,547 feedback characters** are a pre-tokenization serialization measure, not a token count. Repeated inclusion establishes additional context residency, but does not quantify tokenized input cost, cached processing, compaction effects, or downstream generation. Do not multiply the character total by 32 or treat provider usage as zero.

Plausible but unestablished explanations for the result include useful repairs offset by losses elsewhere; pass feedback enabling earlier completion without improving final correctness; redundant or historical feedback consuming context; longer repair attempts displacing later admissions; and ordinary stochastic or timing-sensitive trajectory variation. **The supplied summary identifies none of these as the actual explanation.**

## 2. Should feedback receive another matched seed now?

**Not as the next use of GH200 time.**

The current implementation passed an important feasibility hurdle: at least some relevant diagnostics demonstrably reached the endpoint. Thus this is not merely a null result from a completely inactive hook. Yet it produced no substantive primary-endpoint improvement, and the available linkage supplies no treatment-only correctness gain following the audited failure exposures.

Cheap validation and two additional task returns are insufficient reasons to buy another full pair. The larger opportunity cost is spending the next two one-hour arm runs on a treatment without a demonstrated benefit while another narrowly specified treatment is already frozen.

This is a **deprioritization decision, not a finding of equivalence, futility, or harm**. A single stochastic pair cannot settle the expected effect. But “one seed is inconclusive” is not, by itself, a reason to replicate every neutral treatment. The three-paired-seed requirement is a promotion gate for promising changes, not an obligation to continue every screening experiment.

Retain the frozen implementation and result. Do not modify its feedback format, mutation eligibility, or limits and then describe the next run as a replication of this treatment.

## 3. The smallest trace check that could change that decision

Request **one compact chronological join for the task groups containing the discordant outputs**, using existing request logs and persisted state—not another generation run or a full semantic trajectory review.

The important addition is to include the **pass-feedback path**, which the reported failure-exposure audit does not cover. Pass feedback could affect completion and admission even when failure feedback produces no incremental correct output.

For each relevant group, the join needs only:

| Field                                                                                              | Question answered                                                                                         |
| -------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| Diagnostic identity, checked source hash, result and completion time                               | What exact source version was evaluated?                                                                  |
| First forwarded request containing that receipt, with the source then current and remaining budget | Was the information available before an actionable decision, rather than merely present later in history? |
| First arm divergence and next genuinely subsequent action/source hash                              | Did useful behavior follow exposure, or had the trajectories already diverged?                            |
| Verification, final artifact eligibility, task completion and slot-release times                   | Did any apparent progress reach the objective or free capacity for a later correct output?                |

Compare with the control’s existing verification information at the corresponding stage. An inline receipt that merely repeats an already-delivered result is different from materially earlier feedback.

Start with the +2 task because it accounts for half the treatment-only gains, **but include the control-only losses in the same bounded check**. Otherwise the exercise becomes a selected-winner explanation. Where a treatment group did not return, use upstream/session evidence rather than requiring a final task record; the absence of that record should remain a linkage limitation, not turn into “no exposure.”

### What would reopen replication?

A coherent chain such as:

> Source-matched diagnostic reaches a request → a subsequent relevant repair produces a verified source → an eligible treatment-only correct output survives publication.

Or:

> Source-matched pass receipt reaches a request → earlier valid completion releases a slot → the newly admitted task supplies an eligible treatment-only correct output.

Either would be **mechanism-consistent evidence**, not proof that the diagnostic caused the behavior. A credible chain on the gains, examined alongside the losses and its timing costs, could make one more frozen matched seed worthwhile despite the aggregate tie.

If the join shows only repeated diagnostics, exposure after the relevant source was superseded, or wins arising before exposure with no documented scheduling connection, leave feedback deprioritized. If it reveals stale or misbound diagnostics, correcting that defect creates a revised treatment; it does not validate this one.

There is no need to recover every reasoning token to make this allocation decision.

## 4. Is the queued continuation pair a sound next comparison?

**Yes—as a screening comparison of the frozen hook, not because continuation has already demonstrated a greater expected gain.**

Its design is narrow: the same panel, horizon and c15 admission, with only the existing content-hashed continuation hook enabled in treatment. The local and remote OpenCode 1.18.23 smoke tests establish that the hook can replace the marked continuation in a subsequent fake-provider request. They do not establish activation in a real eligible compaction, a real model’s response to the replacement, or an outcome benefit.

### Verify the first real intervention at the request boundary

At the first eligible treatment compaction before the cutoff, preserve the event/session linkage, active hook hash, marked original continuation, and exact forwarded replacement. Demonstrate that **the pre-hook and post-hook representations of that same request differ only as intended**. Independently verify that control retains its intended continuation behavior.

This within-request check matters: entire post-compaction requests from different stochastic arm trajectories need not be identical. Their histories may already differ. The manipulation check should not mistake ordinary history divergence for the intended text replacement.

Also confirm that initial task-facing payloads and all other frozen settings remain matched. Keep feedback and capture settings identical across arms; do not add changes to this queued pair.

If there is no eligible real compaction, the hook never fires, or it fires only after useful budget is exhausted, the result is uninformative about the proposed continuation behavior. A score difference in that situation must not be attributed to successful action-faithful continuation.

### Distinguish continued activity from useful continuation

After confirmed replacement, the relevant intermediate evidence is whether the next completed response carries forward the unfinished task rather than merely returning a status summary—and whether subsequent work reaches a verified, eligible artifact or improves slot-release timing.

Do not equate “another tool call occurred” with improvement. Further reasoning can be productive; additional actions can also prolong an unsuccessful task. The continuation hook may reduce premature stopping while keeping slots occupied longer and displacing later tasks. That is the principal cost tradeoff to measure.

Judge the sealed result on **all 43 outputs per actual startup-through-cleanup occupation**, including skipped and censored outputs. Count eligible compactions and actual replacements across all task groups, not just returned groups.

A positive primary result with verified real activation and compatible downstream evidence would warrant paired-seed replication. Fewer status-only replies or more returned tasks with unchanged correctness and occupation would remain intermediate findings—just as they do for feedback. No one-seed result should be promoted as an established causal gain or independent confirmation.

**Allocation:** pause feedback replication, permit the small existing-log chronology check, and use the queued continuation pair as the next controlled screen. The feedback result has established delivery; it has not yet earned another GH200 pair on performance evidence.
