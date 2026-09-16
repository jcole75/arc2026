Results adjudication
The compaction pair is a negative screen of the combined nonthinking route—not evidence that nonthinking summaries themselves are harmful. Arcgentica demonstrates basic REPL execution, but fails the tested end-to-end solving contract: all six tasks terminate with a 16,384-token error before producing a final solution. The first conclusion follows from the effective-payload audit; the second from the six attempt records and their logs. Neither warrants promoting a solver or policy. Pasted markdown +1 
My recommendation is to isolate the compactor/root routing boundary before another compaction score experiment, and diagnose one Arcgentica terminal token-limit failure before another scored Arcgentica pilot. There is currently no observed basis for spending the next experiment on additional agents, alternative-candidate retention, or connected-component prompt changes.
I recalculated the paired-task aggregates and summed the usage entries in all six supplied agent logs; those calculations reconcile with the reported totals. The conclusions below rely on the supplied receipts, not independently verified remote execution or hashes.
1. What the compaction result establishes
1.1 The observed correct-output throughput difference is 44.4%, not 53.8%
The sealed comparison reports:
Fixed-panel measureDefaultMatchedTasks in denominator3030Query outputs in denominator4343Returned tasks1914Censored tasks1116Top-2 correct outputs139Task-weighted official top-2 points10.06.5Charged seconds through cleanup3,604.0513,603.335Top-2 correct outputs per charged hour12.98548.9917Task-weighted official points per charged hour9.98886.4940
The observed default-minus-matched difference is 3.9937 correct outputs per charged hour, or 44.42% relative to matched. The approximately 53.82% difference belongs to the task-weighted points-per-hour measure. These are distinct endpoints because tasks have different numbers of queries. Pasted markdown +2  
Evidence and denominator. This is one paired seed, one exposed 30-task/43-query panel, and approximately one charged hour per arm. All unreturned tasks remain in the fixed-panel denominator. Top-1 and top-2 hit counts coincide in both arms, so the observed difference is not an incremental second-slot success effect. That does not establish whether distinct second candidates existed. Pasted markdown +1 
Uncertainty and alternatives. This is a descriptive result, not an estimate of a reliably positive expected seed effect. The run order was default then matched; shared-server scheduling, startup conditions, and trajectory variation remain alternatives. Thirty task rows and 43 queries do not supply independent replications of the whole concurrent run. The record does not support a seed-level confidence interval for expected improvement.
Falsifier. A preregistered, counterbalanced replication of the same effective combined-route comparison could reverse or eliminate the observed advantage. However, that replication would still not answer the summary-only question.
Charged-time implication. The approximately 0.716-second denominator difference is negligible relative to the four-output difference. The observed throughput separation is driven by the numerator, not materially different charged durations. Preserve default as a comparator; do not treat this result as a newly validated production winner.
1.2 The summary-only interpretation is contradicted by the payload audit
The terminal audit reports:
Forwarded-request classificationDefaultMatchedCompactor-classified requests76105Compactor kwargsAll nullAll enable_thinking=falseResumed-root-classified requests245923Resumed-root requests explicitly disabling thinking59/245, 24.1%763/923, 82.7%Resumed-root requests without a rescue marker explicitly disabling thinking6/147, 4.1%502/637, 78.8%
Thus, the effective contrast reaches resumed-root requests even outside the audit’s rescue-marked category. It cannot be explained merely by matched having more rescue-marked requests. Pasted markdown
Evidence and denominator. These are counts of classified requests, not independent tasks or distinct compaction events. The audit defines “resumed” by the first user message and “rescue” by the presence of an instruction in the conversation. Multiple requests can therefore belong to the same resumed conversation. Pasted markdown
Uncertainty and alternatives. The audit establishes a broader transmitted-policy contrast; it does not establish which component caused the score difference. Nor should null be silently interpreted as an explicit enable_thinking=true. Default itself has intentional or otherwise existing nonthinking root requests.
The competing explanations are now:


Different summary generation affects what the solver knows.


Different resumed-root decoding affects how it uses that information.


Their interaction changes request frequency, recovery behavior, or scheduling.


Run-level variation accounts for some or all of the outcome difference.


These remain separable hypotheses. The wire-level finding is not itself evidence of summary information loss.
Falsifier. The summary-only interpretation is already contradicted by the reported payload counts. To falsify the narrower hypothesis that an inherited compaction setting changes the root route, an end-to-end native-continuation test would need to show that the changed root settings arise entirely from a separate, correctly preserved root policy rather than compaction inheritance.
Charged-time implication. Replicating the current pair can estimate the combined route’s operational effect, but cannot identify a summary-only benefit. The smallest useful intervention is role-scoped compaction options with the default root policy preserved, including its existing rescue behavior—not indiscriminately setting every root request to thinking-enabled.
1.3 The result is not explained solely by returning five additional tasks
Reaggregating the paired rows gives:
Return-status groupTasksQueriesDefault hitsMatched hitsOfficial-point differenceReturned in both arms1420119+2.0Returned only in default5820+1.5Returned in neither1115000Returned only in matched00000
Across all 30 task rows, official-point differences are positive on five tasks, negative on one, and tied on 24. Pasted markdown
Evidence and denominator. Two of the four additional correct outputs occur among tasks returned in both arms; two occur among the five default-only returns.
Uncertainty and alternatives. This is an accounting decomposition, not a causal division into “accuracy” and “speed.” Return status is affected by the treatment. Even within the common-return group, differences in time allocation, reasoning, summary quality, or scheduling could change the final candidate. Conditioning on completion cannot isolate intrinsic solver quality.
Conversely, a censored task’s zero contribution is an operational result at the cutoff—not evidence that it would never be solved.
Falsifier. The explanation “default’s entire advantage comes from five additional task completions” is inconsistent with the supplied rows. A stronger mechanism claim about improved candidate quality would require timing and validation evidence showing how the common-return candidates diverged.
Charged-time implication. A treatment that merely increases returned-task count could still lose on the requested endpoint. The next screen should retain timely correct outputs divided by complete charged time as primary, with returned tasks and validation progress as diagnostics.
1.4 The token evidence supports investigating excess request activity, not claiming a known compute multiplier
The completed-response receipts show:
Captured measureDefaultMatchedMatched/defaultResponses with complete usage4811,1652.42×Input tokens10,199,48826,450,3302.59×Output tokens2,121,8502,064,9770.973×Total reported tokens12,321,33828,515,3072.31×Records without complete usage7069—
Matched produces slightly fewer recorded output tokens, but substantially more requests and input-token exposure. Pasted markdown +3   
The payload audit contains 684 additional matched requests, of which the net increase in resumed-root-classified requests is 678. That localizes the request-count difference; it does not prove repetitive or useless work. Pasted markdown
Uncertainty and alternatives.
The totals exclude records without complete usage, and neither arm has per-task token attribution. Repeated input tokens are not equivalent to repeated uncached prefill computation. Shorter generations can also generate more rounds without necessarily improving useful progress.
The reported “tokens per returned task” is particularly easy to misread: it divides whole-run tokens, including work on censored tasks, by surviving returns. It is not the measured average cost of solving a returned task.
There is also a small inventory distinction to reconcile: default has 481 complete-usage plus 70 incomplete-usage records, versus 550 classified requests. Its incomplete list includes a GET record, so differing inventory filters are a plausible explanation—not evidence by itself of missing model traffic. Pasted markdown +2  
Falsifier. Excess-request waste would be weakened if those additional resumed-root requests advance distinct hypotheses or validation work, and their processing is inexpensive because of caching. It would be strengthened by temporally linked repeated recovery, rereading, or repair without candidate improvement.
Charged-time implication. The evidence rejects “fewer generated tokens is sufficient evidence of efficiency.” It does not justify “matched used 2.59× the GPU compute.” The next experiment should preserve the ability to attribute requests to task, role, and candidate progress.
2. What the Arcgentica pilot establishes
2.1 Basic execution works; the bounded solving pipeline does not complete
All six attempt records contain empty training and test results, one agent used, and the same maximum-token error. The host reports zero correct outputs across seven queries. Pasted markdown +1 
Reading the six unique logs yields 11 logged agent messages, of which 10 contain code that is executed. All six tasks execute inspection code. The remaining message asks for prior code output and receives a “No code executed” correction. A separate response contains an extra empty code block; the runtime executes the first block and issues a warning. Pasted markdown +5     
Evidence and denominator. This is one six-task development pilot, selected before outcomes, with seven queries. “Complete tasks: 6” means six terminal attempt records—not six successfully completed solving workflows. Likewise, training_all_pass=false reflects empty evaluation results here; it is not six observed failures of returned transformations on training examples.
Uncertainty and alternatives. These observations support partial interface compatibility: typed resources can be inspected and Python executed. They do not demonstrate successful FinalSolution return, source validation, recursive delegation, or useful candidate export.
The observed failure could be genuine per-round generation exhaustion, a budget-accounting problem, a response-processing problem, or an interaction among them. It is not a clean measure of ARC generalization quality.
Falsifier. A valid typed final return followed by fresh-source validation under the same limits would falsify a claim of categorical end-to-end incompatibility. It would not, alone, establish competitive throughput.
Charged-time implication. The tested configuration delivered 0/7 correct outputs in 490 charged seconds. That is a real negative feasibility result for this execution, but not grounds to rank architectures against the differently sized and configured compaction panel. Pasted markdown
2.2 The 16,384-token termination is the decision-relevant unresolved mechanism
The recorded usage at termination is:
TaskLogged agent responsesRecorded output tokensTerminal error45a5af552218Maximum 16,384 tokens80a900e01229Maximum 16,384 tokensda5153292203Maximum 16,384 tokens4c3d4a41213,924Maximum 16,384 tokens31f7f899215,129Maximum 16,384 tokens6ffbe58921,350Maximum 16,384 tokens
The attempt totals exactly equal the usage summed from the 11 logged messages. The terminal failure is not represented by an additional logged response with its own usage. This does not prove the terminal request consumed no tokens—or that it consumed a full 16,384. Pasted markdown
Two messages account for 28,749/31,053, or 92.6%, of the recorded output tokens: 13,765 for an inspection block and 14,984 for another. Their rendered logs are comparatively short, and both usage records report zero reasoning tokens. That combination warrants auditing channel and usage handling; it does not establish that thinking was disabled or identify a specific adapter bug. Pasted markdown +1 
Uncertainty and alternatives. Several explanations fit:
A failing generation may have reached the cap and been discarded before logging. Generated reasoning may be absent from rendered logs or incompletely categorized. Alternatively, the framework could be rejecting a request using budget semantics that differ from the intended generated-token allowance. The error could occur before a new provider response exists.
The packet does not distinguish these cases. Consequently, “increase the per-round cap” and “disable thinking” are premature interventions, not established repairs.
Falsifier. Trace one failing continuation through the raw provider request, response or stream termination, framework budget check, and attempt serialization. A provider length finish after actual capped generation would support genuine cap exhaustion. A framework-side rejection without equivalent generated usage would support a different accounting or contract problem.
Charged-time implication. Raising caps before resolving this distinction could buy useful reasoning—or merely extend unproductive generation. The smallest useful diagnostic is one terminal continuation, not another six-task score run.
2.3 Several prior source concerns were not exposed as outcome-driving failures
Previously proposed concernExposure in this pilotCurrent adjudicationTwo-child prompt versus one-child availabilitySix roots; one agent recorded per task; no logged call_agent executionStatic mismatch remains, but no observed delegation failure explains these outcomes.Mandatory connected-component analysisOne of six task logs executes ndimage.labelNo evidence that removing the requirement would prevent the common terminal failure.Discarded alternative candidatesNo logged transform definition or FinalSolution construction in the 11 messagesCandidate-retention intervention lacks demonstrated candidates to retain.REPL-to-source dependency lossFresh subprocess validation exists, but all six attempts have empty evaluation resultsThe boundary was not reached; serialization is not an observed cause here.Cancellation suppression and non-atomic persistenceSource defects remain; all six attempt files are presentRepair as correctness safeguards, not as demonstrated score improvements.
The reconciliation confirms the validation and persistence contracts; the supplied logs and attempts establish the exposure limits. Pasted markdown +3   
Uncertainty and alternatives. Unlogged content from a failed generation could contain useful analysis or unfinished code, but that is not evidence of an executable, materialized candidate. Similarly, early termination could conceal delegation problems that would emerge later.
Falsifier. A pre-termination executable candidate, an actual rejected delegation call, or a validated source-dependency failure would change the corresponding intervention’s priority. None is supplied.
Charged-time implication. These mechanisms should not consume the next GPU screen. Cancellation injection, atomic-write tests, and canonical-output tests can be performed without model inference. They should be common infrastructure in any subsequent comparison and not credited as solver gains without exposure evidence.
2.4 The v4 lifecycle correction must supersede the earlier v3 finding
The packet reports that v3 failed before any model request because of the hashing dependency. V4 pins the compatible dependency and writes lifecycle state after container/network release. Its terminal receipt records 490 seconds, or 8 minutes 10 seconds, with the unit inactive. Pasted markdown +1 
Evidence and denominator. V3 contributes zero model requests, not another six-task solver result. V4 is the single inference-bearing pilot considered here. Its approximate runner interval is 251.9 seconds; approximately 238.1 seconds—48.6% of charged time—lies outside that reported interval. The packet does not support dividing that remainder precisely among build, startup, copying, supervision, and cleanup. Pasted markdown
Uncertainty and alternatives. The earlier receipt defect should not be repeated as an uncorrected v4 failure. Conversely, v3’s omitted charged duration means 490 seconds is not the complete cost of the investigation. Keep failed infrastructure expenditure in the research-cost ledger, separately from v4’s execution rate.
Falsifier. A conflicting host release receipt would require revising v4’s denominator. The supplied provenance instead supports using the corrected 490-second interval.
Charged-time implication. Do not divide by approximately 252 seconds or sum concurrent task durations. Small pilots carry substantial non-solver overhead here, so diagnostics should preferably reuse saved responses or share a single bounded server startup without excluding that startup from accounting.
3. The smallest next experiments
Compaction: first test routing, then one genuinely isolated scored pair
The immediate experiment should be a model-free native-continuation routing test.
Run native OpenCode against a deterministic stub endpoint that drives a compaction and subsequent continuation. Exercise the initial root, compactor, first and later resumed-root requests, rescue behavior, and another compaction. Observe the final provider-bound payload—not just the configuration object.
The pass condition is:

Compaction-specific generation settings affect only compactor requests; every root request retains the corresponding default root policy, including deliberate rescue overrides.

Use actual request provenance to enforce the boundary, not the text “What did we do so far?” as a routing rule. The latter is useful for auditing this packet but is not sufficient role identity.
Evidence and denominator: the current discrepancy spans 763/923 matched resumed-root requests, while the earlier synthetic probe did not exercise a native post-compaction continuation. Uncertainty: the exact inheritance path is not shown here. Falsifier: correct default root payloads throughout the end-to-end test would show that the proposed repair has isolated the route. Charged time: this contract test requires no model inference. Pasted markdown +1 
Once that test passes, my nominated next scored compaction experiment is:
ArmCompactor policyRoot policyADefaultDefaultCExplicit nonthinking, otherwise matchedIdentical to A’s root policy
Keep the public30 order, concurrency 15, weights/server, context/output settings, prompts, rescue rules, and startup-inclusive cutoff unchanged. Introduce neither the optional state ledger nor a native REPL intervention. Use a fresh preregistered paired seed and randomized arm order; retain actual cleanup time in the denominator.
This is the smallest full-system pair that answers the original compactor-mode question. It is not another replication of the contaminated combined-route comparison.
The primary result remains all-43 timely top-2 correct outputs per charged hour, with all 30 tasks retained. Report task-weighted points separately. Stop interpretation if payload isolation fails. A positive one-pair result remains a screen; do not pool the old combined-route pair as replication of this new treatment.
The previous pair consumed approximately 2.002 charged hours in total. A successor needs two comparable startup-inclusive windows plus measured cleanup—not merely two periods of active solving. It tests whether isolated nonthinking compaction helps; it does not retroactively prove that root-policy spillover caused all four lost outputs in the old matched arm.
Arcgentica: one terminal-round contract diagnostic, not another scored pilot
The single targeted trace that could change the next decision is:

The failing continuation for 80a900e0 immediately after its first grid inspection: final provider request, effective token/template settings, raw response or stream termination, usage, and the framework location that raises the 16,384-token error.

This task is useful diagnostically because its only logged response reports 229 output tokens before the terminal error. Its selection for diagnosis is post hoc; it must not become an outcome-selected efficacy panel. Pasted markdown +1 
Replay saved raw responses through the budget/accounting path if available. If the terminal response was not captured, the smallest new model experiment is one bounded reproduction of that continuation with unchanged caps and complete boundary capture. Do not simultaneously alter thinking, prompts, number of agents, or candidate handling.
The result determines the next intervention:
If actual capped generation is confirmed, a generation-policy or cap experiment becomes justified—but its cost and final-return success must be measured. If accounting or response handling is wrong, repair that contract and demonstrate it with deterministic tests before evaluating a solver change.
The diagnostic’s success criterion is explained termination and reconciled usage, not a solved ARC query. A later pilot should first demonstrate reliable typed final returns and fresh-source validation within the existing bounds before testing whether recursion or prompt changes improve score.
Decision
Do not promote either mechanism from this packet. Retain the compaction result as a negative screen of the combined nonthinking route and a positive finding about routing scope. Retain Arcgentica v4 as a failed bounded end-to-end pilot with working initial REPL execution—not as evidence against recursive agents generally.
The next useful work is narrow: isolate compactor options from root decoding, and explain one terminal 16,384-token failure. Those tests can determine what a subsequent score experiment actually measures; more unisolated runs cannot.
