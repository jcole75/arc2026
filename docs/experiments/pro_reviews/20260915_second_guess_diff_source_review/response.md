## Verdict

**The mechanism is coherent and label-safe in principle. It is suitable for a bounded feasibility pilot, but preserving `solver.py` alone does not establish that it preserves primary results, and a positive top-2 increment within the pilot does not establish a throughput improvement.**

The main blockers would be failures of execution isolation, primary publication, deadline enforcement, or accounting—not the use of a same-session alternative or a small patch.

**Source scope:** In the accessible `arc2026` snapshot, `3730ca8`, I verified an existing compact-policy path that rejects unexpected tool calls, creates training-only workspaces, and invokes isolated verification. I did not locate the proposed `NO_ALTERNATIVE` stage. Consequently, the implementation checks below are proof obligations, not allegations that the new stage contains these defects. The existing path is useful precedent, not proof that the new stage inherits its protections.

## 1. Blockers and the smallest fixes

### A. Preserve the primary **artifact and outputs**, not merely its eventual source bytes

The dangerous implementation is:

> Save primary source → request alternative → verify alternative → restore primary → finally generate or publish both attempts.

An alternative-stage timeout, exception, or global cancellation could then lose an already earned primary result. Exact restoration afterward is insufficient, particularly when execution is killed before cleanup runs.

**Minimum fix:** At the baseline’s normal primary-finalization point, freeze the source, its training-verification receipt, and its query predictions. Commit attempt 1 durably **before** requesting the alternative. The optional stage must only add an attempt-2 record; rejection or interruption must leave the already committed attempt 1 intact.

Bind the verification receipt to the exact primary source hash. Do not trigger on a stale training pass or an intermediate passing source that the unchanged baseline would subsequently revise.

The alternative should execute in an independently writable workspace—not a hard-linked copy—with no writable access to primary artifacts. A byte-for-byte primary hash check remains useful, but is secondary to never exposing the primary to mutation.

**Classification:** A changed, lost, or delayed primary publication is a blocker to the claimed primary-preserving design. Different primary outcomes between separate control and treatment runs are not automatically violations: shared inference contention is part of the treatment’s possible effect.

### B. “Reject any tool call” must mean rejection **before execution**

A post-response scan is too late if OpenCode already executed an emitted tool call. Likewise, one host request or one configured agent step does not, by itself, demonstrate one actual provider generation.

OpenCode exposes explicit permission controls and a session-abort operation. Its documented structured-output facility also uses a tool and can retry validation, making it inappropriate as an unnoticed wrapper around this literal no-tools, one-request contract. ([OpenCode][1])

**Minimum fix:** Enforce stage-local tool denial before dispatch, and retain the complete structured response/event stream. Any attempted tool call rejects the candidate. Count actual provider requests, including retries, auxiliary generations, and compaction calls—not just calls to the session API.

If the contract literally allows one model generation, an automatic extra generation violates it. Skip the optional stage when it cannot satisfy that constraint; do not globally change baseline compaction or introduce a replacement generation path.

Also verify that stage-local settings do not leak into other concurrent primary sessions.

**Classification:** A denied tool attempt is an ordinary feasibility rejection. An executed tool, hidden repair turn, or unreported additional generation is a protocol blocker.

### C. The 120 seconds must have an explicit, enforceable boundary

“120 seconds” is ambiguous unless its start and end are defined. A model-request timeout can exclude queueing before dispatch, patch application, verification, query execution, publication, and cleanup.

Cancellation also needs proof. For example, Python explicitly documents that a `Popen.communicate()` timeout does not kill the child process. A timeout exception is therefore not evidence that charged work stopped. ([Python documentation][2])

**Minimum fix:** Define the optional stage’s wall budget from admission through its terminal handling, with every phase bounded by both the remaining stage budget and the remaining external budget. Reserve cleanup time inside the external clock. On timeout, cancel generation and terminate/reap candidate execution; verify that no outstanding stage request continues consuming resources.

If the intended 120 seconds covers only model generation, say so and add a separately bounded, charged host-processing allowance. Do not report that as a 120-second end-to-end stage.

An alternative counts only when its valid submission record is committed by the frozen publication cutoff. A later successful replay can verify an artifact, but cannot retroactively earn pilot credit.

**Classification:** Unbounded execution, post-deadline credit, or cleanup excluded from the charged interval blocks interpretation against the stated objective.

### D. Patch application must be exact and transactional

The stated target-file checks are good. The remaining question is whether they are enforced on the parsed patch structure and actual filesystem effects, rather than through substring checks.

**Minimum fix:** Bind the patch to the frozen primary source hash and apply it only to a fresh candidate copy. Accept one modification of the permitted `solver.py` path, with predefined handling of conventional `a/` and `b/` prefixes. Reject traversal, absolute paths, file creation/deletion, renames, mode changes, symlinks, binary patches, and extra file sections.

Do not repair malformed patches, partially apply them, or resolve them through a three-way merge. Git’s documentation distinguishes default all-or-nothing application from `--reject`, which permits partial application, and `--3way`, which can merge against other content. Those would change what candidate is being evaluated. ([Git][3])

Freeze the response grammar as well: length measurement, terminal-response requirement, whitespace handling around `NO_ALTERNATIVE`, and whether code fences are rejected. Do not develop increasingly permissive extraction rules after seeing which candidates succeed.

**Classification:** A correctly rejected malformed patch is ordinary attrition. Applying a different or partially reconstructed candidate is a blocker.

### E. Verification and prediction must refer to the same candidate

A separate source file does not by itself prove that the verifier imported it. Cached modules, an incorrect working directory, reused result files, or a receipt from the primary could produce a false acceptance.

**Minimum fix:** Reuse the existing protected verifier without weakening it, but prove the integration binds:

> candidate source hash → actual training execution → complete training-pass receipt → query execution → published attempt-2 predictions.

Use fresh execution state, independent input copies, and explicit candidate paths. Check that execution has not changed the candidate source before publication. Training results must come from the protected verification channel, not a success string emitted by generated code.

Validate every published grid and its query index. ARC’s documented output contract requires exact rectangular integer grids; passing the training examples does not establish that query execution returns a valid grid. ([GitHub][4])

**Classification:** Stale verification, wrong-module execution, malformed publication, or mismatched query indices are blockers. A genuine training failure or query-runtime error is an ordinary rejection under the frozen policy.

## 2. Leakage: what is permissible, and what still needs evidence

**Comparing alternative predictions with primary predictions is not query-answer leakage.** Both predictions are generated without the answer. Rejecting duplicates is a label-free publication rule.

Similarly, conditioning eligibility on a complete visible-training pass is legitimate. The important condition is that eligibility, patch acceptance, and attempt assignment never depend on retrospective query correctness.

The minimum evidence is a visibility audit showing that query answers are absent from the model request, session history, candidate workspace, accessible files, and tool results. The retrospective scorer should operate on sealed prediction artifacts without returning correctness information to a still-running solver.

That distinction matters for two superficially similar failures:

* **Hard-coding visible training examples** is overfitting, not hidden-answer leakage.
* **Reading query answers or host scoring results** is leakage and invalidates the affected evidence.

The existing protected verifier should not be replaced with a new verification system merely for this experiment. Verify that the new call path preserves its boundaries.

After the pilot, aggregate correctness can legitimately determine whether to fund another development experiment. It must not become a task-specific live rule, a lookup table, or a prompt adjustment aimed at the rescued query cases.

## 3. Ordinary limitations—not reasons to block a sound pilot

### “Materially different” is not established by AST inequality

Ignoring location attributes is appropriate for detecting structurally identical ASTs; Python documents that these attributes include line numbers and column offsets. But the converse does not hold: different ASTs need not implement different transformations. ([Python documentation][5])

An unused function, renamed variable, dead branch, or added docstring may change the AST without changing predictions. Your query-prediction difference check removes some such cases, but still cannot establish that the candidate expresses a different *general hypothesis* rather than a narrow exception.

**Keep the inexpensive checks. Do not add a semantic judge, another model request, or a broad new verifier.** Treat “materially different general transformation” as the intended mechanism, and “training-consistent candidate with distinct query predictions” as the operational acceptance criterion.

### Same-session anchoring is a hypothesis, not a defect

The session may help by retaining task analysis, or hurt by anchoring the model to the primary. “Second-best” is not a calibrated probability ranking. These are questions the experiment can investigate, not source-level blockers.

A practical issue is whether the model actually has the exact frozen source available after prior edits or compaction. Ensure that it does; otherwise include that source in the single request and charge the added prompt tokens.

### A small diff does not imply cheap inference

The character cap bounds the returned patch, not the session context or internal reasoning. A short patch can follow a large prefill and substantial generation. Log the effective request’s full token usage, including reasoning tokens where available—not just the added instruction and visible diff.

### Multi-query semantics need one clarification

For a task with several test inputs, **at least one query prediction differing from the primary** should establish candidate-level novelty; requiring every query to differ would unnecessarily reject potentially useful alternatives.

Count distinctness per query identity, not by globally deduplicating grid contents. Freeze the handling of invalid or missing query outputs before scoring; never introduce outcome-driven partial salvage afterward.

### Training-pass rate needs a meaningful denominator

Accepted alternatives necessarily have a 100% training-pass rate under this contract. Report training-pass rate among candidates actually submitted to verification, alongside acceptance per request. Otherwise this metric is largely tautological.

## 4. The central accounting and inference trap

Let \(P_T\) be the number of query outputs correctly solved by the treatment’s committed primary attempts, and let

$$
G_T=\sum_q
\mathbf{1}\{\text{primary}_q\ne y_q
\ \land\ 
\text{published alternative}_q=y_q\}.
$$

Then, assuming primary preservation,

$$
Q_T^{(2)}=P_T+G_T,\qquad G_T\ge 0.
$$

That nonnegativity is structural. **The pilot’s top-2 score cannot be lower than its retained top-1 score when attempt 1 is truly preserved.** A positive \(G_T\) demonstrates complementary correctness on the realized treatment trajectories. It does not demonstrate that requesting alternatives was a good use of the clock.

For equal charged durations, the matched comparison decomposes as

$$
Q_T^{(2)}-Q_C^{(2)}
=
(P_T-P_C)+(G_T-G_C).
$$

If control merely duplicates its primary into attempt 2, \(G_C=0\). Treatment wins only when its rescues outweigh any lost primary coverage. If control already has a meaningful attempt 2, its contribution must remain in the comparator; gains over top-1 alone are insufficient.

For potentially unequal charged durations, use

$$
\Delta R=
3600\left[
\frac{Q_T^{(2)}}{T_T}
-
\frac{Q_C^{(2)}}{T_C}
\right],
$$

where each \(T\) covers startup through completed cleanup.

Three accounting consequences follow.

**First, summed stage wall time is not incremental run wall time or GPU time.** At concurrency 15, stages overlap, wait in queues, and contend with primary inference. Report stage times diagnostically, but do not convert \(G_T/\sum t_{\text{alternative}}\) into a net throughput claim.

**Second, the treatment’s “shadow top-1” is not a control.** It has already experienced the scheduling and inference consequences of alternative requests.

**Third, censored and unstarted work is not observed failure.** Such work contributes no delivered correct output by the deadline, which matters for yield, but it must remain separately classified. Do not manufacture incorrect predictions for it or include it in conditional accuracy denominators.

Finally, bind “official” to a frozen scorer implementation and aggregation rule. Report the requested per-query count and the official aggregate separately if their weighting differs. Do not substitute fully solved tasks for the stated output-yield objective.

## 5. Minimum evidence packet before interpreting the pilot

The proposed telemetry is a good start. The following additions are sufficient; no larger mechanism is needed.

| Evidence                     | Minimum contents                                                                                                                                                                 |
| ---------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Frozen identity**          | Implementation commit, prompt/parser/verifier/scorer hashes, model and serving settings, task/query manifest, seed policy, concurrency, admission policy, and clock definitions. |
| **Eligibility and exposure** | Primary finalized; eligible; requested; skipped for budget; declined; rejected; accepted; published; censored. Preserve both task counts and associated query counts.            |
| **Primary preservation**     | Primary source hash, verification hash, prediction hash, and durable publication timestamp before the alternative request; final equality checks.                                |
| **Actual execution**         | Effective forwarded request, provider-generation count, complete response/events, attempted versus executed tools, finish reason, and cancellation acknowledgment.               |
| **Candidate provenance**     | Patch and candidate hashes, rejection reason, training-verifier receipt, query predictions, distinctness mask, and attempt-2 publication timestamp.                              |
| **Charged costs**            | Full prompt/output usage; queue, generation, verification, prediction, and terminal-handling times; startup and cleanup; outstanding work at termination.                        |
| **Scheduling exposure**      | Whether alternatives retain task slots, when replacements are admitted, and when the primary-task queue becomes empty.                                                           |

Use an exclusive terminal-status field so the accounting reconciles. Additional diagnostic flags can overlap, but should not silently double-count terminal outcomes.

Before using query scores, run **CPU-only fixtures with fake responses and a controllable clock**. They should demonstrate successful publication, every rejection family, timeouts at each stage, wrong-path and partial patches, stale verifier receipts, candidate side effects, and concurrent publication. Every case must preserve the already committed primary. These tests should not need real query answers.

A useful run-level invariant is:

> Every published alternative has exactly one permitted generation, an exact candidate-bound training pass, valid query alignment, and an on-time publication receipt; every primary survives all optional-stage outcomes.

## 6. Exact gate for a matched follow-up

I would freeze the following decision rule before unblinding.

### Recommend one fresh matched screening comparison only when all of these hold

**Protocol validity:** No unresolved blocker above. The run is terminal, costs reconcile, cleanup is verified, and no late artifact received credit.

**A genuine benefit witness:** At least **one query output on at least one task** is correctly solved only by a valid, on-time alternative. Its frozen artifact must reproduce the recorded prediction in an integrity check, without revising the original deadline status. Where an incumbent attempt 2 exists, establish that this is genuinely new coverage rather than coverage already supplied by that incumbent.

**Auditable cost:** All requests—including `NO_ALTERNATIVE`, rejected patches, and timed-out requests—have accounted costs. A favorable report restricted to accepted candidates does not qualify.

**A comparison capable of testing displacement:** The matched workload must contain sufficient queued primary work during the relevant period. If the 30-task panel drains early, a favorable tail-stage rescue may establish spare-capacity usefulness but does not test the intended backlog-limited throughput tradeoff. Predeclare a suitable queue rather than extrapolating that result.

One verified rescue is a **minimum feasibility witness**, not a significance threshold or a promotion criterion. I would not require the unpaired pilot to prove positive net benefit: it cannot identify that quantity.

### Do not recommend the matched efficacy follow-up from this pilot alone when

| Pilot evidence                                                                      | Decision and interpretation                                                                                           |
| ----------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| A blocker, missing provenance, unexplained extra calls, or invalid clock accounting | **Hold interpretation.** Repair and revalidate; do not classify the result as mechanism efficacy.                     |
| No accepted, valid, distinct alternative                                            | **Do not advance the exact implementation.** It has not demonstrated operational feasibility.                         |
| Valid distinct alternatives, but \(G_T=0\)                                          | **Do not advance on this evidence alone.** It has demonstrated diversity, not useful complementary correctness.       |
| Little or no eligible exposure, or essentially no incorrect-primary opportunities   | **Inconclusive exposure**, not evidence that alternatives cannot help. Do not relabel this as a well-tested negative. |

High acceptance, low token cost, or many distinct outputs cannot substitute for the benefit witness. Conversely, a valid positive witness should not be advertised as an hourly improvement.

## 7. What the matched comparison must resolve

Keep the existing primary policy frozen. Control and treatment should differ only in whether this optional stage executes, with the same task order, seed policy, model, serving setup, concurrency, primary limits, startup accounting, and cleanup boundary. Control must release resources normally; adding dummy waits would erase the opportunity cost being tested.

Use fresh runs and clean runtime state. Do not co-run the arms on the same constrained server. Audit primary forwarded requests for unintended changes, while recognizing that later scheduling and realized primary outcomes can legitimately diverge.

The endpoint is **net official top-2 correct-output yield per charged hour across the complete workload**, not accepted-alternative accuracy or within-treatment rescues. Report \(P_T-P_C\) and \(G_T-G_C\) alongside the net result so the tradeoff is visible.

A fresh paired screen can establish whether the rescue contribution survives its first direct throughput test. It is still development evidence; fresh seeds on the same exposed tasks do not make those tasks held out.

**Bottom line:** Keep the one-patch, no-fallback mechanism. Prove early primary publication, pre-execution tool blocking, candidate-bound verification, and complete clock accounting. Advance only on a valid, on-time complementary-correctness witness, then let the matched experiment determine whether the gain survives displaced primary work. The exact proposed stage was not located in the accessible source, so these guarantees remain to be certified against its implementation and execution receipts.

[1]: https://opencode.ai/docs/permissions/ "Permissions | OpenCode"
[2]: https://docs.python.org/3/library/subprocess.html "subprocess — Subprocess management — Python 3.14.7 documentation"
[3]: https://git-scm.com/docs/git-apply "Git - git-apply Documentation"
[4]: https://github.com/arcprize/ARC-AGI-2 "GitHub - arcprize/ARC-AGI-2 · GitHub"
[5]: https://docs.python.org/3/library/ast.html "ast — Abstract syntax trees — Python 3.14.7 documentation"
