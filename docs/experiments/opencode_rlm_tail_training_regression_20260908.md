# Last-task training revisions in the matched random15 reference

A read-only query of the live native database for `faa9f03d` inspected the last
eight bash tool records whose command invoked `tests.py`. These tools use only
supplied training pairs. The audit executed no solver command and read no query
answer. Commands, timestamps, output hashes, parsed training counts and the
reproduction query are preserved in
`eval_out/opencode_rlm_matched_public_pairs_20260908/random15/TAIL_TRAINING_VERIFICATION_SNAPSHOT.json`.

The 17:04:44 UTC verification matched 143/144, 134/144 and 134/144 cells across
the three demonstrations: 411/432 combined. The 17:08:50 revision fell to
358/432, and the 17:12:50 revision fell to 356/432. None passed all training
pairs. Earlier checks also failed; some debug invocations repeated the same
training outcome. These are cell counts on demonstrations, not official scores.

The tail therefore includes continued unsuccessful revisions with regressions,
not merely a long model request or idle process. The native metadata audit
separately measured repeated compaction and substantial build activity. It is
not justified to infer that every edit was useless or that a partially fitting
program would solve the query.

For future experiments, retain earlier candidate programs with their training
verification receipts instead of depending solely on the latest file. The
existing immutable candidate machinery is suitable for measuring this; it must
remain label-safe. Do not add a task-specific rule, use the withheld answer to
choose a candidate, or change this frozen reference. The local 9B early-source
prompt comparison did not improve final score, so this finding does not justify
promoting that prompt by itself.
