# Arcgentica Qwen3.8 v8 nonthinking diagnostic

This was an exposed post-hoc interface diagnostic on `80a900e0`; it is excluded from efficacy estimates.

| Metric | Result |
|---|---:|
| Charged time | 301 s |
| Solver time | 52.1 s |
| Provider rounds | 12 |
| Recorded tokens | 120,030 |
| Valid outputs | 0 |
| Official top-2 points | 0.0 |

Explicit nonthinking prevented the reasoning-only token-cap failure, and all 12 provider calls stopped normally. The agent nevertheless spent twelve serial REPL turns re-reading one training task, used 120,030 recorded tokens, and reached neither executable validation nor FinalSolution. Increasing the round limit from eight to twelve moved the trace from a buggy accuracy call into continued manual inspection, not a bounded return contract.

Decision: `stop_arcgentica_gpu_branch_do_not_promote_or_raise_round_cap_again`.

The useful result is mechanistic: `enable_thinking=false` fixed the provider-side reasoning loop, but the Arcgentica prompt/REPL policy remains far too token-intensive for our solves-per-hour objective.
