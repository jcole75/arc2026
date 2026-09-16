# Direct RLM half-budget: paired seeds miss the score target

Two repeated measurements on the **same exposed public random15 panel (23 queries)** returned:

| Sampling seed | Official top1/top2 | Returned tasks | Whole run seconds | Top2 points/hour |
|---|---:|---:|---:|---:|
|20260910|2/15 (13.33%)|2/15|993.7578|7.2452|
|20260909|1/15 (6.67%)|1/15|993.4523|3.6237|

Both runs met the 1049.0468-second half-baseline timing bound but missed the required6/15. Mean score is1.5/15, **not3/30 independent tasks**. Do not promote this unchanged configuration to confirmation or actualL4 testing. These censored scores do not show that unfinished tasks are inherently unsolvable.

The prior original-policy seeds scored6/15 and1/15 in2098.09s and2102.09s respectively. Across these two seeds the half-budget protocol produces fewer mean points/hour (about5.43 vs6.00), although this tiny repeated panel does not support a strong statistical claim about the broader population. Comparing only the strongest original to the weakest treatment would overstate the evidence. The explicit40% target remains unmet in both new runs.

The seed09 actual dispatch-to-supervisor-terminal lifecycle is about994.54s, including its startup and cleanup. Its finalized pre/post-cutoff records/submission hashes are identical. One task and one query returned;14tasks/22queries remain unreturned. Recorded response usage is at least2,482,651tokens:2,026,525prompt+456,126completion;100of115requests had finalusage and15were interrupted. Seed10 similarly records at least2,865,480tokens. Token totals are lower bounds.

Two preparation failures remain separately classified: seed10's original import mismatch consumed298s of startup but no task inference; seed09's first validation attempt rejected the seed before model startup. Neither is a valid zero-score model experiment, nor is either hidden inside a successful latency claim.

The next frozen experiment is `opencode_rlm27_nowrite6_resume_halfbudget_random15_20260910`. It preserves seed10, model/hardware, panel, c15,262144context,32768output,solver-tool-first and990-second global cutoff. After six completed model steps with an unchanged solver, existing harness logic resumes the same session with its no-write coding prompt; the rescue has no separate time or step limit beyond the global cutoff. This replaces terminal-only recovery. It does not discard a task based on query labels, confidence or elapsed time.

Training-only artifact audit found13/15solverstubs at seed10 cutoff; both nonstubsolvers were promptly training-verified. Eleven tasks had reached six completed modelsteps. The two eventual successes also wrote afterstep6, so forcing an earlier transition could reduce quality. The pilot measures that tradeoff instead of assuming improvement.

The new run dispatched at1789013292.2019787, rootSTARTED1789013292.8681371, after prior rootTERMINAL1789013280.7727892. Actual handoff was11.43s. It is staged behind a distinct frozen manifest and keeps the old run artifacts unchanged. It is GH200 research, not proof of L4x4 throughput or a Kaggle score.

Receipts reside under each run's `eval_out/<run_id>/HOST_FINAL_SCORE.json`, `HOST_SCORE_CURVE.json`, `TOKEN_CAPTURE_AUDIT.json`, and the8Tarchive's `BUDGET_RESULT.json`. No query answers were deployed to the solver.
