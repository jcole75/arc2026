# Training verification as a scheduling signal

Retrospective host-only checks of the two xhigh first-candidate runs and the first medium run found 5, 2, and 2 completed tasks respectively. Every returned task was training-verified, protocol-clean, and correct on all its public queries. No completed unverified tasks were available in these three runs. The remaining 10, 13, and 13 tasks were censored by the global budget; their eventual solve probabilities are unknown.

This supports testing whether spare worker slots are better spent on still-unverified tasks than drawing another sample for an already-verified task. It does not establish the eventual yield of those extra samples or prove training fit is reliable on other panels. These are repeated measurements of the same exposed 15 tasks, not 45 independent tasks.

The next outer-AIRV pilot uses only current-run training verification to prioritize work, with deterministic selection and at most two independent transformed samples per task. It receives no query scores, labels, or prior candidates. The scheduler pilot will preserve the same global 990-second startup-inclusive cutoff and total concurrency 15.

Evidence: `eval_out/opencode_training_verification_calibration_20260910/RESULTS.json`, including exact source-record SHA256 values. This analysis is retrospective and stays outside all solver bundles.
