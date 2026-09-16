# Six-step coding transition: paired half-budget results

Both runs finished at the fixed startup-inclusive 990-second cutoff, with cleanup completing in about 994 seconds. Exact saved submissions were scored host-side; before/after-cutoff prediction hashes matched. No query labels were deployed.

| Setting | Seed10 top-2 | Seed09 top-2 | Mean points per 15 tasks | Approx. points/hour |
|---|---:|---:|---:|---:|
| Terminal-only recovery control | 2 | 1 | 1.5 | 5.43 |
| Six-step no-write transition | 2 | 2 | 2.0 | 7.25 |

These are two repeated measurements on the same exposed 15-task, 23-query panel, not 30 independent tasks. The additional point on seed09 is encouraging but does not establish a reliable effect. Neither run reached the six-point score target. Each returned two tasks/two queries, with thirteen unfinished tasks retained in the denominator.

Seed10 elapsed: 993.583 seconds; seed09: 993.635 seconds. Recorded token lower bounds: 2,176,749 and 2,314,659 respectively. Both have 18 captured requests without final usage, so exact token-saving claims are unsupported.

The training-only seed10 trace audit found thirteen final seeded stubs. The two delivered programs came from the initial solver stage, not rescue. Five rescued stubs continued through successful inspection tools without writing a solver; their first resumed calls lasted about 38 to 211 seconds. Four other rescue starts had no finished step before cutoff. This motivates disabling thinking only during same-session code delivery while preserving the initial six-step reasoning, output allowance, training verifier, model, panel, seed and global budget.

No four-L4 gain or clean confirmation result is claimed. Next pilot: opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_random15_20260910.
