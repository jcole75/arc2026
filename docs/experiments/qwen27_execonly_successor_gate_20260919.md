# Prepared successor gate: executable-only search to diagnostic repair

The active executable-only public-development run is a prompt-mechanism test. Its successor is one code-only diagnostic repair of the strongest training-ranked candidate per unsolved task, using all original training expected/actual outputs and errors. The successor must use a separate run directory and report inherited search cost; it is not fresh-run leaderboard evidence.

Launch the successor only if the executable-only arm satisfies at least one training-only gate relative to the existing same-panel baseline search:

- at least one sampled program passes an entire training task; or
- at least two sampled programs pass at least one exact training pair; or
- syntax-valid and contract-valid rates each improve by at least 10 percentage points while completion tokens fall by at least 25%.

Do not use query correctness, query pixel accuracy, or host-side test scores in the launch decision. If the gate fails, stop this branch and prepare a different program-construction mechanism instead of another seed or larger sample count.

For a launched successor, select candidates using original-training exact pairs, mean per-pair pixel accuracy, shape agreement, execution validity and source diversity. Show the candidate source and concrete diagnostics for every original training pair. Request only complete executable Python, no comments, prose, markdown or hidden analysis, with a 4,096-token ceiling. Verify on all original training pairs. Record incremental startup, generation, verification and cleanup time, prompt/completion tokens, syntax/contract status, exact training pairs, training-perfect tasks and full-denominator development score. Promotion requires a replicated fresh end-to-end pipeline on a separate development panel before any confirmation or L4 run.
