## Adjudication

**The capture arm won this pair by three correct outputs, but the proposed capture-to-submission mechanism contributed zero final attempts. Those are compatible findings, not evidence that capture caused the gain.**

I would **reject the claimed salvage explanation for this run, withhold promotion, and permit at most one additional, mechanism-focused seed**—not start a replication campaign merely because 14 exceeded 11. The already-frozen inline-feedback pair has a more direct behavioral hypothesis and should remain unchanged.

The new outcomes below are your reported sealed measurements; I have not independently re-scored these runs.

## 1. Passive capture: what is established

| Measurement                                  |   Control | Capture treatment |
| -------------------------------------------- | --------: | ----------------: |
| Official-equivalent top-2 correct outputs    |     11/43 |             14/43 |
| Tasks returned                               |     12/30 |             17/30 |
| Actual charged seconds                       | 3,604.097 |         3,603.463 |
| Correct outputs per charged hour, calculated |    10.987 |            13.987 |

The descriptive difference is **+3 outputs at essentially equal occupation**. The 0.634-second charging difference is not a meaningful explanation for the score difference. The five additional task returns are an operational observation, not five additional correct outputs.

The capture pipeline also demonstrated prospective execution: **18 complete fences observed, 10 training-verified, eight rejected**. But these are fence/event counts, not necessarily distinct tasks, distinct programs, or correct test outputs. Most importantly:

* The deterministic overlay filled **zero final slots**.
* All ten verified bank events generated grids identical to their tasks’ eventual ordinary attempt 1.

Consequently, on the treatment’s realized trajectory, let \(O_T\) denote the ordinary submission and \(B_T\) its eligible capture bank. Then:

$$
\operatorname{score}(O_T \oplus B_T)
-\operatorname{score}(O_T)=0.
$$

The treatment’s ordinary path already accounts for its 14 correct outputs. **The observed between-arm +3 is not three outputs rescued by the bank.**

This is a stronger conclusion than “the mechanism is uncertain”: its **direct final-overlay contribution in this run is measured as zero**. It does not establish that capture could never help another trajectory or protect an earlier checkpoint against an interruption. Neither possibility contributed to the reported endpoint here.

### What the pair does not establish

It does not establish an expected +3 treatment effect, faster reasoning, fewer generated tokens, improved token efficiency, or a reliably higher return rate. Provider token usage remains **unavailable**, and should remain unavailable in the report.

Identical task-matched initial forwarded payloads eliminate an important initial-prompt confound. They do not establish identical subsequent requests, outputs, server execution, or resource scheduling.

The remaining explanations include:

**Trajectory variation.** The runs may have taken different productive and unproductive branches despite matched initial requests and seed.

**Capture-induced timing or contention.** Observer reads, validation, sandbox execution, and I/O may have changed request timing or shared-server scheduling. That could constitute a real indirect treatment effect, but it is a different mechanism from preserving otherwise-lost candidates. Its sign and reproducibility are unestablished.

**An unintended interaction.** Capture status, filesystem changes, caching, stopping decisions, or publication state might have influenced ordinary execution. This must be checked rather than assumed absent. The previously reviewed observer interface explicitly separates publication evidence from model stopping and feedback; the new frozen implementation needs to preserve that separation. 

**Run-condition differences.** Startup, concurrent host work, request latency, or cleanup behavior could differ without changing initial payloads. These are alternatives to investigate, not established confounds in this particular pair.

The largest positive task supplies **two-thirds of the net gain**. Removing it leaves +1, which means the result is not entirely attributable to that task, but does not make it replicated or statistically robust. Retain that task in the official result; use the exclusion only as sensitivity analysis. Obtain the complete task-level gains-and-losses table before making stronger claims. Multiple outputs from one task and tasks sharing the c15 schedule should not be treated as independent experimental replications.

## 2. Capture decision and the smallest further experiment

### Decision: no promotion; one bounded opportunity test is defensible

The earlier A reproduction established a genuine selected-case opportunity. This new run establishes that the same kind of opportunity did **not** produce additional final attempts here. Together, they justify testing opportunity frequency once more, but not treating an unexplained arm-level win as validation of salvage.

First perform the inexpensive check on existing artifacts: reconstruct the ordinary-only and overlaid submissions at the **same frozen eligibility boundary**, compare canonical attempt grids, and confirm the reported equality. This requires no model calls. Also check that bank events did not alter ordinary stopping, repair, fallback generation, or slot release.

Provided that separation holds, the smallest useful additional experiment is **one full-panel online rollout at the next preregistered seed**, with the unchanged capture implementation and two sealed output views:

| View                  | Contents                                                                                        |
| --------------------- | ----------------------------------------------------------------------------------------------- |
| Ordinary-only         | The attempts that the normal path made eligible by the boundary                                 |
| Ordinary plus capture | The exact frozen overlay applied to those ordinary attempts and the prospectively eligible bank |

Both views come from the **same online trajectory**. Neither view may influence model execution. Do not add this observer to the already-frozen feedback pair; that would change its treatment composition.

This is deliberately **not** a total-effect comparison of running with versus without the observer. It isolates the bank’s incremental submission contribution without spending a second rollout on another stochastic trajectory.

Keep the 30 tasks, 43 outputs, c15, admission order, budget, candidate selection, verifier limits, and merge precedence unchanged. Do not shorten the horizon or select tasks to manufacture a rescue. Record observer/worker overhead and charge all actual occupation.

Preregister two outcomes:

$$
M=\text{number of distinct final slots actually filled by capture},
$$

$$
D=\operatorname{score}(\text{ordinary+capture})
-\operatorname{score}(\text{ordinary-only}).
$$

**Stopping rule:** if \(M=0\) again, shelve the current capture policy for now, regardless of whether that run’s ordinary score is high. This would be a practical resource-allocation decision, not proof that salvage is impossible.

If \(M>0\) but \(D=0\), publication feasibility has been demonstrated, but not the target correctness benefit. Do not promote on slot filling alone.

If \(D>0\), with no ordinary-candidate displacement or eligibility violation, the intended mechanism has finally contributed prospectively. That would justify the required paired-seed evaluation of **total correctness per actual occupied hour**. The same-trajectory comparison cannot subtract the observer’s effect on computation or scheduling.

A second ordinary-score win with another empty overlay would instead strengthen the need to investigate timing or unintended interactions. It would not validate salvage.

## 3. Inline feedback is a materially better-isolated treatment than the earlier mutation path

Your new hook addresses my previous objection: it appends source-bound training diagnostics to an **existing successful mutation-tool response**, without deliberately interrupting inference or changing final host verification and repair policy.

That is narrower than the previously reviewed `validate_native_mutation` path, which explicitly stops after a new mutation and prepares feedback. My objection to that stop/resume bundle should **not** be carried over unchanged to this inline hook. 

However, the new treatment still combines **verification latency/computation with delivery of information**. A clean paired result estimates that package. It does not, by itself, separate semantic feedback benefits from timing effects.

The control’s 15 matched initial requests are a useful preflight result. They establish neither that the queued treatment’s requests match nor that feedback subsequently reaches a model request. Verify treatment-side matching when it runs, without altering the frozen experiment.

### The reference counts establish eligibility, not exposure or use

Among the reference’s 12 returned tasks, 11 used a hook-eligible mutation tool and seven had a later tool event or stage. Neither count measures feedback consumption.

A later event could be another tool call already emitted in the same assistant message, a host-only stage, or a continuation whose forwarded context omits the diagnostic. A hook can also check unchanged source after a mutation to another file.

Moreover, those 12 returned tasks are a completion-selected subset. Analyze coverage across **all 30 tasks**, including censored tasks, and retain all 43 outputs in outcome accounting.

## 4. The chronological evidence needed for feedback attribution

The essential record is a linked sequence from **mutation → exact checked source → diagnostic-bearing request → subsequent action → eligible final artifact**.

| Boundary                       | Evidence required                                                                                                                  | What it rules out                                                                                                                 |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| **Mutation completed**         | Run/task/session, tool-call and message IDs, tool name, success status, completion time, source hashes before/after                | Counting eligible tool names as actual source changes; attributing feedback to failed mutations                                   |
| **Training check executed**    | Immutable source snapshot, source/fixture/verifier identities, start/end times, pass/fail/unavailable result, timeout/error reason | Testing stale imported code, a different source version, or altered fixtures; treating infrastructure failure as training failure |
| **Tool response delivered**    | Exact original response and appended diagnostic, call-ID linkage, timestamp, diagnostic source hash                                | A hook log that never became model-facing feedback; accidental replacement or loss of normal tool output                          |
| **Model request forwarded**    | Actual forwarded request containing that tool response, request ID/time, remaining budget, source hash current at the boundary     | Feedback being truncated, omitted, compacted away, or attached only after the relevant decision                                   |
| **Subsequent action occurred** | Completed model response and tool actions after that request, subsequent source hashes and verification receipts                   | Calling a pre-issued tool action a reaction to feedback; confusing status acknowledgment with useful action                       |
| **Final artifact survived**    | Exact ordinary source/grid provenance, final host verification, publication eligibility, top-2 inclusion and offline correctness   | Treating a training pass, intermediate repair, or late artifact as an official gain                                               |

Hashing `solver.py` is necessary but not sufficient: the verification must execute **those exact bytes**. If another mutation occurs while checking, the receipt must remain explicitly attached to the historical source rather than falsely describing the latest file.

For each task, identify both the **first actual diagnostic exposure** and the **first control/treatment divergence**. Where task histories diverged before that task received feedback, its later win is not clean evidence of a local feedback-induced repair. Keep it in the whole-run result, but classify the mechanism as unresolved or indirect.

### What would count as plausible use?

A fail receipt followed by an appropriate repair, then a source-bound training improvement and an eligible correct final output is a stronger chain than merely observing another edit. A pass receipt followed by stable preservation of that source and earlier completion can also support the mechanism. An unavailable receipt should not be credited as verification.

Do not require the model to say “I used the feedback”; such prose is weaker than the action chronology. Conversely, a repair after feedback remains **consistent with**, not proof of, feedback causation—the model might already have planned it.

Compare the diagnostic with information already available from ordinary `tests.py` calls. The useful distinction is whether feedback was **earlier, newly available, or otherwise materially different**, rather than a duplicate appended after the same information was already present.

Maintain separate counts for successful eligible mutations, unique source versions checked, diagnostics generated, diagnostics actually included in subsequent forwarded requests, and requests followed by mechanism-consistent actions. Report pass, fail, and unavailable separately. These counters expose where the hypothesized effect did or did not have an opportunity to operate.

### Include the scheduling chain

A legitimate feedback gain need not occur on a task that itself consumed feedback. For example, earlier completion of one task could free a slot for another task that then produces a correct output before cutoff.

To support that explanation, link the exposed task’s completion and slot release to the subsequent admission, execution, and publication. Otherwise “more returned tasks” remains an unexplained difference.

The reviewed shared-slot caller publishes returned records, but the dispatcher is imported; its timing cannot be inferred merely from that caller. Use the actual acquire/release and dispatch records. 

## 5. What feedback result would deserve replication?

**No one-seed score pattern can establish “not stochastic.”** The decision is whether implementation integrity, exposure, plausible behavior, and the primary endpoint together justify spending replication budget.

### Worth completing the paired-seed replication

I would prioritize replication when the sealed pair shows:

**A positive primary result:** more official-equivalent correct outputs per actual startup-through-cleanup hour, with all 43 outputs retained and no late-artifact credit. At a fixed one-hour horizon, additional correct outputs matter much more than a subsecond cleanup difference.

**A functioning information-delivery mechanism:** useful diagnostics demonstrably appeared in forwarded requests while the relevant source was still actionable, followed by plausible repairs or earlier valid completion. At least some of the improvement should have a chronology compatible with that mechanism, either locally or through slot refill.

**Acceptable displacement cost:** verification delays and longer responses did not erase the benefit through fewer useful later admissions, deadline misses, or extended occupation. Record check latency, tool-response delay, timeout/unavailable rates, duplicated verification, and any context/compaction changes. Equal final wall time under a hard cap does not imply these costs were zero; they can displace work inside the cap.

**Transparent sensitivity:** show task-level wins and losses, output counts, and leave-one-task-out sensitivity. A gain distributed across several tasks is more persuasive than one multi-output winner, but concentration is a caution—not a reason to delete a legitimate task from the score.

That would justify replication of the frozen package, not promotion. Complete at least three paired exposed-development seeds before considering the unexposed confirmation30, without changing the hook between seeds.

### Not enough to claim the feedback mechanism

| Sealed pattern                                                                                    | Adjudication                                                                                               |
| ------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Score improves, but no diagnostic reaches a subsequent model request                              | No evidence of an information-delivery benefit; investigate execution/timing or implementation differences |
| Score improves, but all gains predate exposure and no slot-refill chain is documented             | Unexplained arm-level win, not demonstrated feedback-mediated improvement                                  |
| More training passes or returned tasks, unchanged correct outputs at essentially equal occupation | Intermediate improvement only; no measured gain on the stated objective                                    |
| Repairs occur after feedback, but rate falls because validation delays displace later work        | The mechanism may operate, but this implementation has not earned promotion                                |
| Correctness and rate improve with verified exposure and compatible downstream actions             | Worth replication; still a one-seed result                                                                 |

A single large winning task is not automatically disqualifying. But when the residual gain is small, the appropriate conclusion is “promising enough to test again,” not “robust improvement.”

### Alternative explanations to retain even after a positive result

The hook may act as a generic prompt to verify or stop rather than supplying diagnostically useful information. Its latency may change shared scheduling. Added response text may change context pressure or compaction. The model may have performed the same repair without the receipt. Some apparent beneficiaries may simply have diverged before exposure.

The requested chronology can distinguish many of these possibilities, but not eliminate all of them. Replication estimates whether the **whole frozen inline-feedback package** reliably improves the objective. A more specific claim about why it works requires correspondingly stronger evidence.

## Bottom line

**Capture:** record the 14/43 result, but assign **zero direct final-overlay benefit**. Do not label the +3 a salvage gain. One additional prospective, same-trajectory overlay test is defensible; another zero-fill result should end the current capture campaign for now.

**Feedback:** the new inline design resolves the earlier stop/resume confound and deserves adjudication on its own terms. The decisive missing evidence is not “a later event happened,” but **the exact diagnostic reached a subsequent model request, remained source-relevant, and preceded useful behavior or a documented slot-refill benefit**. A positive charged score together with that chain would justify replication—not establish causality from one seed.
