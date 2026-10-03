# Prepared public-evaluation transfer panel

Frozen existing dev15 panel: 15 tasks, 25 query outputs, all public-evaluation source and disjoint from the mixed dev16 experiment. All official training pairs are shown. Query labels are host-side only. Panel: docs/experiments/qwen27_greenblatt_public_dev15_20260919.

Motivation: v2 mixed dev16 scored 9/10 training outputs but only 1/7 eval outputs. Do not promote aggregate 10/17 as competition evidence. After k16 search completes, select one frozen method using development evidence and run this panel with full denominators and startup-to-cleanup cost. Keep selection and repair policy fixed before dispatch; do not tune from these query labels.

## Frozen treatment before dispatch
Use the v2 k4 search plus finalized reasoning-repair policy unchanged: c15, temperature 0.8 search, 4096 search tokens, original training pair feedback, 16384 reasoning tokens and 4096 no-thinking finalization on length. Same seed values. One selected base plus one repair per task; training-perfect base retained. Rank by the existing original-plus-D4 selector for comparability; do not supply unproven augmented targets to repair. Primary endpoint: full-denominator 25-query top-2 outputs per startup-through-confirmed-cleanup hour. Secondary: search-only selected outputs and repair incremental outputs. This is public-eval development transfer, not untouched final confirmation. No public-eval result changes the policy mid-run.

Prepared scripts: run_qwen27_greenblatt_public_dev15_20260919_v1.sh, serve_gh200_qwen27_greenblatt_public_dev15_20260919_v1.sh, continue_qwen27_greenblatt_public_dev15_repair_20260919_v1.sh. Queued via arc-greenblatt-public-dev15-dispatch-20260919.service; actual launch requires k16 completion and remote cleanup.

Execution-only amendment: selector uses four workers after a frozen four-candidate equivalence check returned identical diagnostics/selections, 18.46s serial versus 5.62s parallel. Evidence: eval_out/greenblatt_verifier_parallel_check_20260919/RESULT.json. Candidate timeouts, ranking and labels are unchanged; full-run equivalence under load remains to be monitored.

Admission update: after all 256 k16 generations were durable and server reported zero active requests, release its GPU server and admit public-dev15 while k16 host scoring continues. GPU execution does not overlap; local CPU scoring does. Preserve k16 GPU release timestamp and distinguish occupancy from end-to-end latency; do not add overlapping latencies as exclusive GPU cost.
