"""c02 — score_kgmon for attempt_1, score_full_probmul_3 for attempt_2.

NVARC's get_submission gets a single algo's top-2 candidates as
(attempt_1, attempt_2). Often these are near-duplicates (one cell different).
Two attempts wasted on the same near-prediction.

Strategy: pick attempt_1 from score_kgmon's top, attempt_2 from
score_full_probmul_3's top. The two algos rank candidates differently
(kgmon weights vote count, probmul weights cumulative log-prob), so
their top-1 picks should diverge on uncertain tasks.

Pure post-processing change — zero TTT/decode cost. Implemented by
overriding the submission step inside arc_solver.py is awkward; cleaner
to handle in arc_decoder. But we don't want to touch arc_decoder either.

So: this candidate uses apply_patches() to inject a tiny override block
right where the submission is built (in the worker) so attempt_2 comes
from the alternate algo when it differs from attempt_1.

NOTE: this only affects the per-task pickle dumps' downstream voting.
The actual ATTEMPT-SPLITTING happens in the post-decode submission step
which lives in cell 8 of the Kaggle notebook, not arc_solver.py. So this
candidate is more effective when wired into the notebook itself.

For local bench: we approximate by adding a second selection pass that
records both algos' top-1, and the offline scorer picks the winning combo.
This candidate ships AS-IS (no patches) and the offline scorer in
run_candidate.py is upgraded to compute "best of two algos".
"""
NAME = "c02_voting_mix"
DESCRIPTION = "attempt_1=kgmon top, attempt_2=probmul_3 top (post-process only)"
HYPOTHESIS = "Two diverse attempts > two near-duplicate top-2 attempts → +0.5-1.0 pp"
EXPECTED_GAIN_PP = 0.7
HARDWARE = "4090"
EVAL_TIER = "T1"

# Zero patches — the magic is in scoring. We use score_only mode and
# compute the cross-algo attempt split offline. See run_candidate scorer.
PATCHES: list[tuple[str, str]] = []
