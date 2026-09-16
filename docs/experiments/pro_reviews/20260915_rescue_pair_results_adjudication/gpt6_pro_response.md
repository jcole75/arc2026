## Decision

**Accept full ON as a strong positive package-level development result, not as a promoted policy. The already-prepared rescue-enabled/repair-disabled arm is now the highest-value next development experiment, compared against full ON. A finite repair allowance should wait for that clean isolation.**

The package earned its additional charged time on this seed. What remains unresolved is whether conditional repair contributed enough value to justify its occupancy—or whether rescue alone would retain sufficient value while freeing capacity elsewhere.

## 1. Source-first findings after disclosure

### The package result is positive on the intended full-panel endpoint

All differences below are **ON minus OFF**, reversing the sign convention in the supplied comparison.

| Measure                                     |       OFF |   Full ON |    ON − OFF |
| ------------------------------------------- | --------: | --------: | ----------: |
| Official-equivalent top-2 points            |  3.000/30 | 10.500/30 |  **+7.500** |
| Top-2 correct query outputs                 |      3/43 |     15/43 |     **+12** |
| Completed tasks                             |     30/30 |     16/30 |         −14 |
| Charged seconds                             | 1,717.867 | 3,604.097 |  +1,886.230 |
| Official-equivalent points per charged hour |    6.2869 |   10.4881 | **+4.2012** |
| Correct outputs per charged hour            |    6.2869 |   14.9829 | **+8.6961** |

Thus, the package increased normalized task-weighted score from **10% to 35%**, while also increasing official-equivalent points per charged hour by approximately **66.8%**. These are distinct from the query-output count and its hourly rate. The 14 unfinished ON tasks remain in the denominator.   

The gain is distributed across **eight positive task contributions, zero negative contributions, and 22 ties**; the largest individual contribution is one official-equivalent point. That makes this more than a single-task anecdote, but those eight tasks are **not eight independent seed replications**.  

The score curve also qualifies the explanation that ON won *only* because it ran longer: ON had already recorded **3.5 points at approximately 1,472.9 seconds**, exceeding OFF’s terminal 3.0. Nevertheless, these are approximate checkpoint clocks, not a separately tested shorter-budget policy or a replacement for charged-time accounting.  

### Adjudication of the original findings

| Original source-first finding                                                             | Adjudication after outcomes                                                                                                                                                   |
| ----------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. OFF/ON is a valid package test, not a component test.**                              | **Accepted.** The observed package effect is strongly positive on this seed. Rescue acquisition, repair, and downstream scheduling effects remain bundled.                    |
| **2. Repair dominates recorded fallback occupancy, but the census conditions on return.** | **Accepted with qualification.** The new census reinforces the occupancy observation, not the conclusion that repair is wasteful.                                             |
| **3. Rescue-only is the missing isolation.**                                              | **Accepted; now consequential.** A valuable package with substantial repair exposure is precisely where deciding which component to retain matters.                           |
| **4. A fixed repair wall-time allowance is the smallest intermediate budget policy.**     | **Qualified, not rejected.** It remains a plausible later optimization, but no allowance is selected by these results, and it should not precede the clean isolation.         |
| **5. Candidate preservation is an artifact contract, not a correctness guarantee.**       | **Accepted and reinforced.** The traces distinguish captured first candidates from later verified artifacts; top-level names can obscure that distinction.                    |
| **6. Stage provenance, lineage, and capacity evidence are required.**                     | **Accepted, only partially satisfied.** Candidate lineage is informative in the four supplied cases; live capacity displacement and censored-case behavior remain unresolved. |

These preserve the original audit’s separation between package effectiveness, component attribution, and artifact integrity.   

**Fact versus mechanism hypothesis.** The fact is a positive full-system package result. The mechanism could be valuable candidate acquisition, valuable repair, improved behavior on other tasks through changed serving trajectories, or a mixture.

An important alternative to purely direct rescue attribution is already visible: **two of the eight positive task differences—`38007db0` and `58f5dbd5`—are absent from the returned ON rescue-stage task list.** Their gains therefore cannot simply be labeled “correct outputs produced by rescue.” Changed shared execution is a plausible explanation, not an established mediator.  

**Rejected interpretations:** faster completion establishes that OFF is better; the ON victory proves repair’s incremental benefit; or training pass establishes query correctness. None follows.

**Smallest intervention and falsifier.** Keep full ON as the development reference and isolate repair. Separately, failure to reproduce the package advantage on fresh matched seeds would undermine its generalization beyond this observed run.

**Charged-time implication.** ON’s additional time is not excused by its higher score—it is charged, and the observed advantage survives that accounting. The recorded token total is approximately 3.35 times OFF’s, but **both arms explicitly mark token usage incomplete**. That ratio is not an exact inference-work or GPU-cost ratio.  

## 2. Is full ON versus identical rescue with repair disabled warranted now?

**Yes—as the next development experiment, not as a deployment change or a replication.**

### Why this is now the highest-value contrast

**Fact.** Among the **16 returned ON task groups**, the census records rescue in **14/16** and repair in **10/14 rescued returned groups**. Those recorded stages consume:

| Recorded stage     | Returned-group stage count | Summed task-slot seconds |
| ------------------ | -------------------------: | -----------------------: |
| Rescue             |                         14 |                 1,155.98 |
| Conditional repair |                         10 |                11,135.84 |

Repair therefore accounts for **90.60% of these two stages’ recorded fallback slot-time**. This is not a census of all activity in the 14 censored tasks. In particular, `stage_census.on.stages.solver.task_count = 16` must not be interpreted as “only 16 tasks were admitted.” The enclosing denominator is returned groups. 

**Mechanism hypothesis.** Removing repair could release task slots and shared inference capacity early enough that other eligible work contributes more points than the removed repair would have contributed.

**Alternatives.** Repair may provide much of the package’s useful output; released capacity may have little productive opportunity; or rescue-only may change candidate quality directly rather than help through occupancy. The positive package result does not distinguish these possibilities.

The prepared arm substantially reduces the cost of answering this question. The supplied local contract audit records an unchanged candidate in the boundary fixture, repair entered only by control, unchanged capture and exporter behavior, and the sole generated-command difference:

```text
--disable-first-candidate-thinking-repair
```

It also explicitly limits its status to local verification: live batching, capture identity, slot release, scoring, and replication remain unobserved. That is sufficient to nominate the arm, not to declare the live isolation already successful.  

### Smallest intervention

Disable only entry to `first_candidate_thinking_repair`. Preserve rescue eligibility, same-session continuation, nonthinking rescue, its first-nonstub stopping rule, verifier, exporter, scheduler, main-stage behavior, and deadline accounting.

Do **not** combine this with a repair cap, compaction change, new candidate fallback rule, or candidate ranking.

The existing exporter’s treatment of a training-failing first candidate must remain unchanged. Rejection under an unchanged exporter is a legitimate consequence of removing the recovery opportunity; introducing more permissive export would instead be a second intervention. The prior audit explicitly identified this boundary. 

The deterministic fixture should establish identical behavior at the isolated boundary. It should **not** create an expectation that every live task has an identical first candidate: once one task releases capacity earlier, subsequent concurrent trajectories may legitimately diverge.

### What would falsify occupancy-displacement?

Separate the **physical claim**—repair consumes capacity—from the **optimization claim**—removing it produces a net score gain.

For the prepared same-seed screen, the primary comparison is:

$$
\Delta_{\mathrm{R0-ON}}
=
\sum_{i=1}^{30}
\left(
\frac{h_{i,\mathrm{R0}}}{q_i}
-
\frac{h_{i,\mathrm{ON}}}{q_i}
\right),
$$

using the frozen eligibility rules and zeros for unfinished tasks. Here, full ON’s reference is **10.5/30 official-equivalent points**, not its completion count.

| Observed result in the clean isolation                                                              | Interpretation                                                                                                                                                                                  |
| --------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Repair is absent, capacity is demonstrably released earlier, and rescue-only scores **above 10.5**  | Supports repair removal as a development candidate. Evidence of earlier admission or improved competing-task progress strengthens the occupancy explanation, but does not uniquely identify it. |
| Capacity is released and other work receives the opportunity, but rescue-only scores **below 10.5** | **Falsifies the net score-improvement version of repair removal for this run:** recovered work did not compensate for the loss. Replication is needed before general rejection.                 |
| Rescue-only scores **exactly 10.5**, with lower charged time                                        | No score improvement; potentially an efficiency candidate. That is a different claim from increasing fixed-budget points.                                                                       |
| Repair is nominally disabled, but finalization or in-flight work prevents meaningful release        | A failed mechanical isolation of the proposed capacity benefit—not persuasive evidence that useful released capacity would have been unproductive.                                              |
| Score improves without evidence of capacity-mediated progress                                       | Supports the policy result, but leaves alternatives such as avoiding harmful revisions unresolved.                                                                                              |

More completed tasks or a better hourly query-output rate cannot override a loss on the stipulated full-panel point endpoint.

**Charged-time implication.** The 11,135.84 seconds are overlapping **task-slot seconds**, not removable charged wall time. Neither subtracting them from the run duration nor dividing by concurrency predicts a valid saving. Measure actual release, remaining active/pending work, subsequent progress, and cleanup. The original audit correctly distinguished exposure from the counterfactual value of released capacity.  

## 3. Should a finite repair allowance wait?

**Yes.**

**Fact.** The source-first audit established that shortening rescue timeout does not bound the separately invoked repair stage. It also established no empirically justified numerical repair allowance. Those findings are unchanged. 

**Mechanism hypothesis.** A finite allowance might retain valuable repair while eliminating less valuable later occupancy.

**Alternatives.** Useful revisions may arrive late; time may be spent reasoning before a single substantive edit; or a cap may terminate necessary work without producing an eligible fallback. Case A materially supports taking those alternatives seriously.

**Smallest intervention.** Complete the zero-versus-current-repair isolation first. A later cap should be one separately frozen resource-budget change, with existing candidate/export rules preserved and cancellation behavior verified. Do not select its duration from these exposed query outcomes or from a retrospective “best cutoff.”

**Falsifier.** A cap that releases capacity but loses enough eligible score fails as an optimization. A cap that leaves work occupying the slot fails mechanically.

**Charged-time implication.** Count queueing, generation, tools, verification, cancellation, and finalization. A preserved source file is not automatically a timely prediction.

A rescue-only loss would **not** establish that the current locally uncapped allowance is optimal. It would establish that completely removing repair failed that comparison; an intermediate allowance could remain a separate hypothesis.

## 4. Selected trace observations that materially affect the decision

All array indices below are **zero-based**. I checked that all four extracted case files match the SHA-256 values in the preregistered manifest.

### Coverage and denominators

There are **four selected cases and four readable case files**, against a **six-case target**. They cover **4/14 returned rescued ON groups** and **2/10 returned repair groups**.

The two gaps remain gaps:

* `trace_manifest.selection_gaps[0]`: no eligible unused returned case for the source-mutation/no-training-pass category.
* `trace_manifest.selection_gaps[1]`: hash-drawn `c4d067a0` lacks a returned ON trace; its sealed task row is incomplete.

The missing category does not establish absence of unsuccessful repair among censored tasks. No substitution is warranted.  

The attached cases are ON traces. The manifest names `matched_off_stage_linkage_path`, but that linkage file’s contents are not supplied here; I therefore make no matched OFF chronological claims from it. 

### Stage summary

The time columns are the corresponding `stages[i].seconds`, not inferred charged wall-time savings.

| Case                                                                         | Main solver |  Rescue |         Repair | Captured first candidate’s training result |
| ---------------------------------------------------------------------------- | ----------: | ------: | -------------: | ------------------------------------------ |
| [A — `62593bfd`](sandbox:/mnt/data/rescue_audit_traces/case_A_62593bfd.json) |    317.88 s | 40.23 s | **2,540.04 s** | Failed                                     |
| [B — `7b5033c1`](sandbox:/mnt/data/rescue_audit_traces/case_B_7b5033c1.json) |    645.06 s | 83.34 s |           None | Passed                                     |
| [C — `135a2760`](sandbox:/mnt/data/rescue_audit_traces/case_C_135a2760.json) |    932.52 s | 39.03 s |   **810.16 s** | Failed                                     |
| [D — `247ef758`](sandbox:/mnt/data/rescue_audit_traces/case_D_247ef758.json) |  1,073.07 s | 20.02 s |           None | Passed                                     |

In **4/4 selected cases**, `stages[0].model_result.stop_reason` is `unmodified_step_cap`, with six observed steps at stop. These are not four main-stage timeouts. Also, B was selected for the smallest recorded **task** time, not the smallest rescue duration.

### A: Long repair contains a substantive hypothesis revision

**Exact lineage.** In [Case A](sandbox:/mnt/data/rescue_audit_traces/case_A_62593bfd.json):

`stages[1].tool_trace[1].arguments.content` hashes to `68906745…`, matching both `stages[1].model_result.first_candidate_stop.source_sha256` and the failed receipt in `stages[1].model_result.training_snapshot_journal[0]`.

Repair’s `candidate_source_sha256` and its first training receipt retain that same identity. `stages[2].tool_trace[0].output` records mismatches on **both training examples**, not a syntax/import failure.

The eventual write, `stages[2].tool_trace[12].arguments.content`, changes the rule from top-versus-bottom row width to grouping by repeated object size, with monochromatic component extraction. It hashes to `40644fb8…`; `stages[2].model_result.training_snapshot_journal[1]` records its pass at **2,539.854 repair-stage seconds**.

There is **one persisted solver rewrite among 13 repair tool calls**, with substantive inspection before it—not a demonstrated cycle of repeated failed solver rewrites.

**Separate outcome fact.** The sealed final submission gets **2/2 query outputs correct**, worth **1.0 official-equivalent point**. That is host-scored final-output evidence, not an inference from training pass. 

**Decision effect.** This is evidence against dismissing long, source-unchanged intervals as necessarily empty work. It supports the possibility of useful late repair and the risk of a prematurely chosen cap.

**Limit and falsifier.** It does **not** establish that the captured first candidate’s query predictions were wrong, or how much query benefit repair added. The live repair-off contrast—not scoring alternative historical candidates—is the smallest relevant test. Its released capacity must compensate for any lost final-output value.

### C: Repair corrects training behavior without delivering a correct final query

In [Case C](sandbox:/mnt/data/rescue_audit_traces/case_C_135a2760.json), the first write is `stages[1].tool_trace[3].arguments.content`, hash `12101467…`. Capture and the failed training receipt agree on that identity.

`stages[2].tool_trace[0].output` reports mismatches on **both training examples**. The final write, `stages[2].tool_trace[2].arguments.content`, revises segmentation, border/ring handling, and periodic-pattern restoration. Its hash is `f7d3eb10…`; repair’s `training_snapshot_journal[1]` records a pass at **809.462 seconds**.

Again, this is **one persisted solver rewrite**, here among **three repair tool calls**, rather than an observed repeated-edit failure loop.

**Separate outcome fact.** The final host-scored result is **0/1 correct query outputs**. 

**Decision effect.** Training improvement is demonstrably insufficient to establish query benefit. This case is consistent with costly repair that does not produce the desired final outcome, but it cannot establish that its occupied capacity would have produced points elsewhere.

**Smallest intervention, falsifier, and time implication.** Test the uniform repair gate, not a C-specific exception. Earlier release without compensating full-panel score would refute the optimization claim for that run; the observed 810.16 slot-seconds alone cannot establish a recoverable wall-time saving.

### B and D: The no-repair branch exists, but first-candidate training pass is not a quality selector

In [B](sandbox:/mnt/data/rescue_audit_traces/case_B_7b5033c1.json) and [D](sandbox:/mnt/data/rescue_audit_traces/case_D_247ef758.json), `stages[1].model_result.first_candidate_stop.training_passed` is true, and neither contains a repair stage.

For both, `stages[1].tool_trace[0].arguments.content`, the captured-source hash, the first training receipt, and `solver_source_final` agree. The respective first verification times are **83.099** and **19.840 seconds**, under `stages[1].model_result.training_snapshot_journal[0].elapsed_seconds`.

**Separate outcome facts.** B finishes with **0/1** correct query outputs; D with **1/2**, worth **0.5 official-equivalent point**.  

**Decision effect.** Rescue can reach the existing finalization path without repair, and such a final candidate can contribute query credit. But these **two selected no-repair cases** support neither universal sufficiency of rescue nor a training-pass-based quality ranking.

The smallest intervention remains the uniform repair-off arm. No task-specific selector follows from the different final outcomes.

### Two provenance issues materially change how these cases must be read

**First, top-level “immediate” success is not first-candidate success in these packets.**

In **A and C—2/4 selected cases, and 2/2 selected repair cases**—the top-level `no_write_rescue_training_ok_immediate` is true, while the stage-specific first-candidate receipt is false. Their top-level `no_write_rescue_source_sha256` identifies the **post-repair** source, and `solver_source_initial` equals `solver_source_final`, despite the earlier captured source having a different hash.

Thus, these top-level fields cannot support “all four first candidates passed immediately” or “repair made no source change.” The exact assignment semantics are not established by the attached implementation-source paths; the hash-linked stage receipts resolve the relevant chronology without inventing those semantics.

**Second, surviving text is not stage identity.**

Case C’s `stages[2].content` includes a summary calling `solver.py` a current stub even though the stage has already tested the non-stub first candidate. A and C also retain rescue-related wording in repair content. Their recovered reasoning contains earlier session material.

Use `stages[i].name`, session identity, config-restoration receipts, tool writes, and verifier hashes—not residual wording—to attribute activity. In **4/4 cases**, same-session reuse and `restoration_exact = true` are recorded. Those facts do not establish that stale summary text caused the score outcome.

### What the traces still cannot establish

All four cases’ `evidence_gaps[0]` exclude raw HTTP chunk boundaries and live queue telemetry. Their stage usage accounting covers completed steps and excludes interrupted-generation tokens.

Consequently, the packet does not establish an actual pending-task/admission timeline after a hypothetical earlier release, the generation-versus-queue partition of repair occupancy, or the counterfactual score of displaced work. The final verified escrow records also do not by themselves prove preservation and export behavior when a **failed first candidate** is interrupted during a future capped repair.

These limits leave occupancy displacement **plausible and testable**, not already demonstrated.

## 5. Replication decision

**No promotion from this seed.** The appropriate current status is: **positive package development result; component isolation warranted; confirmation outstanding.** The sealed result itself explicitly limits inference to one paired seed on an exposed development panel. 

My recommended sequence is:

**Next development screen:** run the already-prepared rescue-only arm against the retained full-ON reference, provided the frozen runtime and accounting contract remain unchanged. This completes the missing contrast at the cost of one additional arm. It does **not** count as a fresh-seed replication.

**Then freeze the policy under consideration and replicate the consequential comparison.** A sensible initial confirmation block is **two fresh matched pairs**, committed before their outcomes are inspected. A rescue-only advantage calls for fresh rescue-only versus full-ON pairs. A rescue-only loss leaves full ON as the package candidate and calls for fresh full-ON versus OFF confirmation before promotion. A tie with faster completion is an efficiency hypothesis requiring its own stated decision criterion.

The experimental replication unit is the **matched run/seed pair**, not the 43 queries or 30 tasks. Report every paired full-panel delta. Two fresh pairs provide replication evidence, not automatically a precise uncertainty estimate; discordant results should prevent promotion rather than trigger selection of the best seed.

Repeated seeds on this exposed panel address seed sensitivity, not task generalization. A broader policy claim should additionally survive a frozen, unexposed task panel. Every confirmation arm remains charged from startup through cleanup; neither historical slot-time sums nor early completion justify claiming unmeasured savings.

**Bottom line:** retain full ON as the reference because it won the observed package comparison; test repair removal because its incremental value remains consequential and unidentified; postpone cap tuning; and replicate the resulting policy claim rather than promoting this seed or selecting tasks from their query outcomes.
