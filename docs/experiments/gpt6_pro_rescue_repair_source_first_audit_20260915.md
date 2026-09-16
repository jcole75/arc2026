# GPT-6 Pro rescue and repair source-first audit

- Submitted UTC: 2026-09-15T06:25:32.006348+00:00
- Website conversation: https://chatgpt.com/c/6aa8b7a4-8d08-83e9-8b41-e49451c9db1a
- Displayed model selector at submission: `6Pro`
- Current OFF/ON scores withheld: yes
- Status: complete

## Evidence supplied

The matched frozen comparison differs only in no-write rescue timeout: OFF uses 0; ON uses infinity. The ON mechanism resumes the same session without thinking until the first non-stub candidate. A failed training-only candidate then resumes the same session with xhigh reasoning, infinite stage timeout, no step cap, and stops on training pass or global budget exhaustion. Query labels remain host-only.

Label-free historical returned-group census: 19 completed groups; 17 entered rescue; 17/17 returned with non-stub training-passing source; rescue used 2,157.50 summed task-slot seconds (median 30.09); 15/17 entered repair; repair used 17,043.67 summed task-slot seconds (median 1,137.88). Prior evidence included one correct task requiring repair and an earlier commit-only experiment with eight repairs that did not reach training pass.

## Questions

Assess whether the active bundled OFF/ON pair answers the practical policy question; whether a rescue-on/repair-off isolation is justified if consequential; the smallest general candidate-preserving bound; and evidence required from the preregistered trace sample. Findings must separate facts from hypotheses and include denominators, alternatives, intervention, falsifier and charged-time implications.

## Response

A. Keep the frozen OFF/ON comparison: it answers the practical question of whether the existing fallback package earns its cost. It does not isolate no-write rescue from conditional repair.

B. Yes—the source and historical exposure justify rescue-enabled/repair-disabled as a follow-up attribution experiment if the terminal result affects a deployment decision. They do not justify assuming repair is dispensable.

C. The smallest intermediate policy is a candidate-preserving, fixed wall-time allowance for conditional repair—not merely a shorter rescue timeout.

D. Extract stage-attributed timelines, candidate lineage, verification transitions, and actual slot release from the preregistered sample. Keep that extraction separate from query-quality adjudication.

A. The current pair is a valid package test, not a component test
Finding 1 — One command difference activates a two-stage conditional policy

Evidence and denominator. The authoritative pseudocode defines three relevant policies:

Policy	Rescue after main stage leaves a stub	Conditional thinking repair after captured candidate fails training
OFF: current arm	Disabled	Unreachable through this branch
Rescue-only: missing isolation	Enabled, unchanged	Disabled
ON: current arm	Enabled	Enabled, with no local time or step ceiling

The current experiment assigns the package at the run level across the full 30-task panel. Its current rescue exposure and results are unknown here. The historical 19 returned groups are a separate denominator.

Observed fact versus hypothesis. The source establishes that OFF removes both candidate acquisition and the subsequent repair opportunity. Consequently, the pair can estimate the total operational effect of the current rescue-plus-repair package, including changed scheduling and contention.

It cannot establish whether any eventual difference comes from producing the first candidate, repairing it, changing reasoning mode, or displacing work on other tasks. “One-factor configuration contrast” and “multiple internal mechanisms” are compatible descriptions.

Plausible alternatives. Candidate acquisition could be valuable while prolonged repair is costly. Repair could supply most of the package’s value. Both could help particular tasks while occupying capacity that would be more valuable elsewhere. These explanations can produce the same aggregate package result.

Smallest intervention. Leave the current frozen pair unchanged. Interpret it as existing fallback package versus no fallback, rather than relabeling it as a test of nonthinking candidate generation alone.

Falsifier. A mechanical audit showing rescue or this conditional repair executing in OFF, or unrelated main-stage configuration changing with the flag, would invalidate that intended contrast. Otherwise, different downstream trajectories are expected treatment effects—not automatically confounds.

Charged-time implication. The practical endpoint belongs to the entire fixed panel, including work never started or never completed. Do not evaluate the policy only among tasks that entered rescue or returned. Retain timely eligible predictions according to the frozen exporter; absent eligible predictions contribute zero. Charge startup through verified cleanup.

Answer to A: this is the right first experiment for the binary decision “retain or remove the deployed package.” It is too bundled only for claims about which component should be retained.

B. The census supports isolating repair, not declaring it waste
Finding 2 — Repair dominates the reported fallback occupancy, but the census conditions on return

Evidence and denominator. The following arithmetic uses only your historical, label-free census:

Historical measure	Value	Denominator
Entered rescue	17/19, or 89.5%	Returned task groups
Entered conditional repair	15/17, or 88.2%	Rescued returned groups
Eventually returned non-stub with training pass	17/17	Rescued returned groups
Rescue slot time	2,157.50 seconds	17 recorded rescue stages
Repair slot time	17,043.67 seconds	15 recorded repair stages
Repair share of these two stages’ summed time	88.76%	19,201.17 recorded slot-seconds

Rescue’s mean is 126.91 seconds, despite its 30.09-second median. Repair’s mean is 1,136.24 seconds, with a 1,137.88-second median. Thus, even “rescue is a 30-second operation” would overstate what the median supports.

Observed fact versus hypothesis. The observed fact is that conditional repair is the dominant recorded fallback-occupancy component in this returned-group census. The hypothesis is that some of this occupancy could be better allocated elsewhere.

Neither the 17 training passes nor the 15 repair entries establishes query benefit, overfitting, or wasted computation. Return is itself affected by stage duration and stopping rules. Excluded nonreturned groups prevent treating these proportions or duration summaries as an all-panel repair-success distribution.

Plausible alternatives. Long repairs may be productive reasoning, repeated failed edits, necessary completion of a prematurely captured partial program, or mostly waiting for shared inference service. Training pass can mark successful implementation of the intended rule or successful fitting of an incorrect rule.

Your prior evidence constrains both extremes: at least one inspected correct task required repair after a failed first candidate, while eight repair attempts in another commit-only experiment never reached training pass. The first establishes a capability, not a frequency; the second concerns eight attempts under another intervention, not an exchangeable estimate for these 15 repairs.

Smallest intervention. Use the census to nominate repair as the component to isolate. Do not infer a stopping threshold or a query-quality ranking from its frequency, duration, or training outcomes.

Falsifier. The occupancy-displacement hypothesis would be weakened if stage-resolved traces showed little relevant exposure in the new run, or that released capacity would neither admit pending work nor materially help active competitors before cutoff. It would also fail as an optimization hypothesis if removing repair reduced occupancy but did not improve the primary endpoint in a subsequent test.

Charged-time implication. The 17,043.67 seconds are approximately 4.73 task-slot hours, not 4.73 GPU-hours or elapsed run hours. They overlap across concurrent tasks. Neither subtracting that total from charged time nor dividing it by 15 gives a valid predicted wall-time saving. At a fixed one-hour horizon, the principal opportunity is different work within the hour.

Finding 3 — Rescue-only is the missing policy needed to identify repair’s incremental value

Evidence and denominator. Conditional repair has an explicit entry boundary: a captured first candidate with a failed training verification. It was exercised in 15 of 17 rescued returned groups in the historical census. The source therefore identifies a concrete, substantially exposed component—not a speculative feature with no observed use.

Observed fact versus hypothesis. The proposed contrast is:

Current ON versus rescue enabled identically, but the conditional repair call skipped.

That estimates the incremental full-system value of the conditional repair policy with rescue available. It does not isolate xhigh reasoning from the additional repair time, feedback, and edits; those remain components of the repair policy.

Plausible alternatives. An eventual ON advantage could depend on repair, or arise largely from inexpensive candidate acquisition despite expensive repair. An eventual OFF advantage could mean the whole fallback package is unproductive, or that repair obscures a valuable rescue-only policy. A negligible package difference could conceal offsetting effects. The package result alone cannot distinguish these cases.

Smallest intervention. Gate only entry to first_candidate_thinking_repair. Preserve rescue eligibility, same-session execution, rescue variant, thinking setting, first-nonstub stop, verifier, export rules, and scheduler. Compare against full ON—not only against OFF.

First use a deterministic fixture to establish that both versions reach and capture the same first candidate, and differ only after the failed-verification boundary. In the live concurrent run, later trajectories may diverge legitimately as capacity is released.

Falsifier. If disabling repair also changes candidate capture, verification, or output eligibility, the isolation is not clean. If a clean rescue-only treatment saves work but loses enough eligible correct outputs to negate those savings, the practical hypothesis that repair should be removed fails.

Charged-time implication. Disabling repair releases the task through the existing finalization path; it does not make finalization, inference already in flight, or prediction export free. Cancellation and actual slot-release timestamps matter.

A critical boundary is unspecified in the supplied behavior: whether a training-failing first candidate remains exportable. Do not silently change that rule during the isolation. If the frozen exporter rejects it, rescue-only tests removal of the recovery opportunity after rejection; adding a new fallback-export rule would be a separate intervention.

Answer to B: yes, this is justified as an attribution experiment if the result is consequential. It is not automatically justified as a deployment change, and it need not be run merely because repair is frequent.

C. A smaller behavioral change: give repair a finite allowance while retaining the incumbent
Finding 4 — A fixed repair wall-time limit targets occupancy more directly than a step or source-change limit

Evidence and denominator. The frozen repair stage has timeout infinity, no agent-step cap, and no unchanged-source-step cap. It remains bounded by the global deadline, so it is locally uncapped, not literally unlimited. Its historical exposure is the 15 repair stages described above.

Crucially, changing rescue_timeout from infinity to a small positive number does not bound the repair stage: the subsequent call still receives timeout_s=inf.

Observed fact versus hypothesis. A separate finite repair allowance would limit how long an eligible task can occupy its slot in this stage. The hypothesis is that retaining some repair opportunity, rather than eliminating it entirely, could preserve useful early repairs while reducing expensive later occupancy.

The current evidence does not identify an optimal allowance or establish that early repair is more valuable than late repair.

Plausible alternatives. A fixed cap could interrupt necessary long reasoning immediately before a useful edit. A token or step limit could better track inference work in some circumstances. But a step limit can permit a very long generation, while an unchanged-source limit can interrupt useful analysis or be reset by inconsequential edits. Neither guarantees a slot-time bound.

Smallest intervention. Introduce one fixed, preregistered repair allowance B:

D
repair
	​

=min(D
global
	​

,t
repair start
	​

+B),

subject to the existing common finalization reserve.

Keep the current training-pass stop and reasoning settings. Count queue time, generation, tools, compaction, and verification against the allowance. Do not reset it after source edits or compaction. Apply it uniformly at repair entry, without prioritizing task IDs, training scores, or purported query promise.

The supplied medians do not support a particular numerical B. Choose it as an explicit resource-allocation budget before outcome inspection, not as a threshold claimed to separate useful from useless repair.

Falsifier. A deadline that leaves generation or tools running and the slot occupied fails mechanically. A correctly enforced cap that reduces time but fails to improve the primary endpoint fails as an optimization. Successful training-only checkpoints would not override that failure.

Charged-time implication. The cap creates an enforceable local occupancy bound, including bounded cancellation/finalization overhead. It does not guarantee that the entire run finishes earlier or that released capacity produces additional correct outputs.

Finding 5 — Preserving a candidate is an artifact contract, not a correctness guarantee

Evidence and denominator. first_candidate.captured identifies a capture event. The supplied pseudocode does not establish durable snapshots, dependency completeness, prediction materialization, or fallback-export behavior. A non-stub source is not necessarily executable or useful. The earlier source packet likewise distinguishes conversation, durable files, and executable state rather than treating them as interchangeable. 

Pasted markdown

Observed fact versus hypothesis. The known correct-after-repair example means that a first candidate can be insufficient and repair can create value. It does not show whether the first candidate already contained any correct query predictions. Conversely, passing all training examples at the end does not prove query correctness.

A cap can preserve an already materialized candidate. It cannot guarantee preservation of a useful solution that would only be generated later.

Plausible alternatives. Capture may already preserve everything needed. It may save only a source string whose helpers remain mutable. The first non-stub write may be a deliberate skeleton or intermediate file, so part of “repair” may actually be completion rather than correction.

Smallest intervention. Use the existing first-candidate capture as an immutable incumbent, provided it can be restored and executed. Retain its exact source identity and necessary dependencies independently of the working file being edited during repair. Do not require a training pass merely to preserve the artifact.

For a cap experiment, keep the existing export/selection rule unchanged. If a new fallback rule is necessary, make it explicit and chronology-based—such as retaining the captured incumbent—not “choose whichever historical candidate scores best.” Do not combine a new candidate-ranking strategy with the repair-budget ablation and call that one change.

Falsifier. Inject termination during a repair write and verify that the captured artifact survives, is associated with the correct verification receipt, and can pass through the intended export path. A missing, overwritten, nonreconstructible, or export-ineligible incumbent falsifies the preservation claim.

Charged-time implication. Snapshotting, reconstruction, verification, and generating predictions consume real time. Source recovered after cutoff is not automatically a timely submitted prediction. Preservation must operate within the frozen eligibility and accounting rules.

Answer to C: a finite, candidate-preserving repair allowance is the smallest intermediate policy relative to full ON. Rescue-only remains the cleaner attribution test. They are alternatives for a subsequent experiment, not changes to bundle together.

D. What to extract from the preregistered bounded trace sample
Finding 6 — Stage provenance and candidate lineage are needed before assigning a mechanism

Evidence and denominator. The source has two same-session transitions, an early candidate stop, a training-dependent repair gate, and different reasoning policies by stage. Your previous correction demonstrated why surviving prompt text is not reliable stage identity after compaction. Current trace-sample contents and exposure counts are not supplied.

Observed fact versus hypothesis. The historical census establishes that these paths occur. The bounded sample can distinguish candidate-production delay, partial-candidate handoff, productive correction, repetitive work, and waiting. It cannot estimate query quality from those categories.

Plausible alternatives. A long repair could contain substantial hypothesis revision or mainly repeated tests. An unchanged solver.py could coexist with useful analysis or helper-file edits. A new source hash could represent only comments. A missing trace may reflect capture failure rather than absence of work.

Smallest intervention. Extract the following records from the already-preregistered sample, without changing its membership after outcomes:

Evidence to extract	Required denominator or linkage	What it can establish
Sampling and completeness	Selected, readable, missing, returned, and censored task traces per arm; original selection rule	The sample’s coverage and limits. Do not substitute another task for an inconvenient or missing case.
Authoritative stage timeline	Task/session/stage IDs; main exit; rescue entry; candidate capture; verification; repair entry/exit; remaining global time	Which stage actually occupied the slot and why transitions occurred. Attribute requests using host-stage provenance, not residual prompt strings.
First-candidate lineage	Captured source hash, relevant dependency hashes, tool-write boundary, verifier’s exact evaluated hash	Whether the first non-stub was a complete implementation, a partial write, or a dependency-incomplete artifact.
Training-only failure transitions	Every captured candidate and each sampled verified revision; separate syntax/import/runtime/timeout failures from training mismatches	Whether repair completes infrastructure/code, revises a hypothesis, or repeats the same failure. Record per-example results as diagnostics, not query-quality estimates.
Repair activity and request accounting	Requests and completed usage by stage; missing-usage counts; generation/tool/queue times where available; source and helper changes	How much occupancy reflects inference, tools, waiting, repeated verification, or substantive edits. Raw token totals are not automatically GPU-time totals.
Capacity and finalization	Pending-task count, active work, next admission after release, in-flight requests at cancellation, artifact/export timestamps	Whether ending the stage could make capacity available in time, and whether cancellation actually releases it.
Deadline artifact integrity	Incumbent/final candidate IDs, existing export eligibility, prediction-manifest hashes and timestamps	What was available before cutoff, without examining query grids or claiming correctness.

For any manual classification, record a short supporting interval and retain an “uncertain” category. Do not label an interval “wasted” merely because no source write or training pass occurs.

Falsifier. If the hypothesized repetitive or blocking behavior is absent from the preregistered sample, do not expand the sample until it appears. If stage/candidate linkage is ambiguous, retain that ambiguity rather than reconstructing it from prompt wording. Missing coverage limits the conclusion; it is not evidence for either policy.

Charged-time implication. After termination, extracting existing logs requires no new solver inference. If additional replay or prediction generation is performed, label it diagnostic and account for it separately—it cannot retroactively create timely outputs.

Two further limits matter. First, a trace can show that repair occupied a slot while another task waited, but it cannot show what that other task would have solved with earlier admission. Second, truncating an ON trace at a hypothetical repair cap does not reproduce a live capped run: request competition, batching, and later task progress would change. Such replay can identify exposure and artifact-survival risks, not establish the counterfactual score.

Recommendation

Finish and interpret the current pair unchanged as a package-level screen. If a follow-up is warranted, the clean attribution contrast is full ON versus identical rescue with conditional repair disabled.

A fixed repair allowance with incumbent preservation is a plausible narrower optimization, but its duration and preservation contract need to be explicit. Neither 17/17 training passes nor repair’s 88.8% share of recorded fallback slot time selects the winner. The unresolved practical question is whether additional repair-generated correct outputs compensate for the eligible work that repair displaces elsewhere.
