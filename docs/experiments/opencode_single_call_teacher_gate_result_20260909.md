# Single-call teacher: full-panel handoff gate failed

The frozen 27B teacher run `opencode_single_call_teacher_coders_random15_20260909_importfix2` ended at Unix1788994347.830 with one valid naturally completed handoff out of15. The teacher's startup-inclusive stage cost was approximately771.32seconds. Its output limit was32768 tokens with reasoning enabled and no smaller thinking-token budget. The strict full-panel handoff gate therefore stopped the planned27B/9B coder stages before either started.

No solve score is assigned to pseudocode. Using only the one valid handoff would cap a coder's possible score at1/15 while still charging the full teacher cost. The prepared strict-subset recovery was consequently not dispatched. All teacher outputs, including unfinished or invalid responses, remain archived for analysis; they were not relabeled as valid pseudocode.

The next useful experiment is a second-seed original-policy replication on the same15-task/23-query panel. Its first pre-inference attempt was rejected by the original command builder's hardcoded seed10 validation. The separately frozen `opencode_original_current_source_random15_seed09_20260909_seedfix1` changes that validator literal toseed09 and retains all generation functions, models, panel, limits and concurrency. Its command was rebuilt and matched to the frozen COMMANDS receipt before launch. Remote controllerPID1348185 launched at Unix1788994749.755 and was confirmed generating15 simultaneous requests with zero waiting at23:06UTC.

The replacement host observer is `arc-original-seed09fix1-live-score-20260909.service`; it records immutable score checkpoints for the dashboard chart. The rejected first attempt remains a distinct infrastructure/pre-inference failure and is excluded from solver comparisons. This replication tests seed variability; it is not independent task-panel confirmation.

Evidence roots: `/media/jcole75/8T/arc2026-runs/opencode_single_call_teacher_coders_random15_20260909_importfix2/` and `/media/jcole75/8T/arc2026-runs/opencode_original_current_source_random15_seed09_20260909_seedfix1/`.

## Raw-response follow-up

A label-free inspection of all15 raw teacher responses found that each of the14 empty-final-content failures retained substantial reasoning:63,029–100,568characters, all terminating with `finish_reason=length` at32,768tokens. The current extractor validates final content before retaining structured reasoning/usage metadata, so these drafts are available in `response.raw.json` even though rejected records expose empty fields. Total raw usage was486,463 completion tokens and582,720 prompt-plus-completion tokens for all15 requests.

These are unfinished analysis notes, not completed pseudocode. They contain task-specific object/color/coordinate hypotheses and some repeated reasoning, but no complete fenced transform implementation among the14. A later separate coding experiment can legitimately consume those unscored notes as fallible analysis, retain the full teacher charge and all15 denominator, and verify solely on training pairs. That would be a new protocol rather than a recovery that claims the old natural-stop pseudocode gate passed. The next dispatched pilot remains earlier existing no-write rescue; no coder was launched by this audit.
