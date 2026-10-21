# ARC-2 board and program turns

The implemented prototype keeps the board game and adds an optional shared program
checked against the visible demonstrations. The completed second-panel test did
not support promoting it: Luna board-only solved 6/26 queries, while Luna hybrid
and both native Qwen variants solved 0/26. All four cohorts froze before host
scoring. The next trial returns to board-only interaction, shorter native turns
and explicit object inspection on a disjoint reserved panel. Full metrics and
costs are in the run root's `RESULTS.md` and `RESULTS_SUMMARY.json`.

The first 15 ARC-AGI-2 evaluation tasks gave Luna 6/24 exact query grids using
board actions, versus 4/24 using programs. A fixed portfolio of those separately
generated answers gave 8/24, but required both cohorts' generation. Qwen got
0/24 in each mode, including 0/16 board queries on the fixed subset unaffected
by GPU interruptions. A new strategy is needed for the native model.

One fresh turn receives the demonstrations and query inputs once, editable
boards, concise saved hypotheses, and the current program with training
feedback. Its reply can edit boards, change or test the shared program, and
save short notes. Earlier private reasoning stays outside the next prompt.

```mermaid
flowchart LR
    S["Saved boards, program, notes and remaining budget"] --> M["Fresh model turn"]
    M --> B["Board action batch"]
    M --> P["Optional program action batch"]
    B --> J["Persistent board journal"]
    P --> V["Demonstration-only sandbox verifier"]
    V --> K["Persistent program journal and feedback"]
    J --> S
    K --> S
    J --> F["Freeze board answer"]
    K --> T["Explicitly pin one passing program"]
    F --> H["After every cohort stops: sealed host evaluation"]
    T --> H
```

The two action channels commit independently and atomically. An invalid board
batch leaves its board state unchanged; it does not discard a valid program
batch from the same paid turn. A durable response receipt precedes either
commit. Tagged journal events let a restarted runner complete settlement without
generating again or applying an accepted channel twice.

A training pass does not end the episode. The actor may inspect ambiguity,
continue board editing and explicitly select a program. Selecting that program
freezes only the program answer. The shared episode ends on an explicit outer
finish or its turn/token limit. The frozen candidate order is board first,
then at most one explicitly selected program that passes all demonstrations.
There is one generation-cost row per task, regardless of candidate count.

Python verification receives only demonstration inputs in Bubblewrap. Query
inputs remain prompt-only for the program channel until all generation stops
and the terminal host scorer validates the study seal. Direct board actions
can use those query inputs without correctness feedback. The host evaluates
the frozen board and program independently and reports their fixed any-of-two
coverage, with pixel accuracy from the first candidate only.

The native limits remain 16,384 total generated tokens per turn, 65,536 charged
tokens per task, 16 turns, a 16,384-token prompt, and a 32,768-token context per
slot. Program source and feedback are bounded; exact rendered-prompt counting
must still reject evidence that exceeds the cap. Complete grids are preserved.
An interrupted generation retains its full reservation with actual usage
unknown. The external Luna bridge makes no claim to enforce native token caps.

Three concurrent requests are the best tested 3090 setting for the existing
full-prompt/1K-output benchmark: 54.20 tokens/s, versus 40.26 for two and 36.35
for one. Longer hybrid turns require their own observed timing.

The new fixed panel is the second half of the preselected holdout30: 15 disjoint
ARC-AGI-2 evaluation tasks with 26 queries. The registered cohorts are Luna
board control, Luna hybrid, native Qwen game/program v2, and the type-clarified
native v3 comparison. Each cohort freezes its
implementation and runtime settings before its first dispatch. Every cohort
must stop and freeze before the new study's query gate opens. The first panel's
scored answers are terminal and receive no further solver actions.

Both panels were checked against `data/arc-agi-2_evaluation_challenges.json`:
all training pairs and query inputs match the canonical evaluation challenges,
all query rows contain inputs only, and the panels share no tasks. The source
hash and panel hashes are saved in `EVALUATION_DATASET_VERIFIED.json` under the
new run root. The studies already use the harder ARC-AGI-2 evaluation split.

The original native hybrid was withdrawn after poor action delivery: its first
three tasks committed no programs; across six started tasks it spent 233,014
known output tokens and committed one program. Three interrupted calls retain
49,152 tokens of unknown-usage reservations. This partial trial is preserved,
will not be reported as a complete 15-task quality result, and will not resume.

The replacement native interface in `standalone/arc2_game_program_v2.py` uses
one `actions` list. It retains the board editor and adds `test_program` and
`pin_program`; a single board `finish` also ends the episode. It preserves
independent atomic channels, training-only verification, candidate priorities
and native budgets. Five additional synthetic tests cover its actual engine,
export, freeze, seal and scoring paths. Thirty-eight existing pipeline tests
cover the unchanged hybrid and external study contracts.

This replacement is an observed-action-driven engineering amendment, not an
originally preregistered statistical comparison. The original roster and gate
were archived before amendment; both Luna cohorts, panel and selection policy
stay unchanged. The v2 sources and settings are frozen. Its live single-list
canary passed and all fifteen complete initial prompts fit, from 3,439 to 9,779
tokens, leaving the full 16K reply cap. The first three actual requests match
those counted prompts. V2 then completed all 15 tasks in 38 turns, using exactly
464,968 output tokens. Every saved counter check passed; the largest reply was
14,266 tokens. Its 5,135.10-second runner elapsed time includes scheduling and
excludes admission/model loading. No GPU overlap or guard trip was recorded.
All owned v2 processes stopped, and its full cohort was frozen before v3
generated task answers.
The completed host score for v2 is 0/26 exact queries.

Supplemental serving accounting records 228,703 API prompt tokens and 464,968
generated tokens for v2's 38 solver calls, or 693,671 total API tokens. Server
timings separately record 183,448 in `prompt_n` and 45,255 in `cache_n`. The
native client leaves `cache_prompt` unspecified; the controlled concurrency
sweep explicitly disabled caching. Its throughput figures therefore remain
scoped to that sweep. Returned-call receipts and live v3 subtotals are saved in
`NATIVE_SERVING_USAGE_LIVE_CHECKPOINT.json`; overlapping snapshots must not be
added together. Synthetic canaries and tokenizer preflights are excluded from
these solver-call totals.

A separate synthetic serving check is staged in
`standalone/arc2_serving_canary.py`. It supplies each target grid literally and
requires an exact request-specific saved note, a correct board and an explicit
finish. Its fixed 64 calls compare concurrency one and three with prompt caching
unspecified or disabled, in two balanced repetitions. Calls have a 1,024-token
total output cap and a requested 128-token reasoning budget. Raw responses are
saved before counter validation and real editor execution. Seventeen synthetic
checks passed, including editor rollback, request-note contamination, source
pins, the real native template encoding and fatal counter failures. This
diagnostic opens no ARC dataset and does not measure ARC reasoning accuracy.
Its initial source/configuration freeze is in
`SYNTHETIC_SERVING_CANARY_STAGING.json`. Two failed launches produced no model
responses; the absolute-path and native-template corrections are preserved in
separate receipts before the new benchmark phase. The corrected phase uses
`SYNTHETIC_SERVING_CANARY_PHASE_CONFIGURATION_V3.json` and may run only after
native v3 has stopped, under the existing GPU and host-memory guards.

The corrected diagnostic completed all 64 calls with exact boards, exact
request-specific notes and explicit finishes. Its 16,939 generated tokens and
827,951 API prompt tokens are diagnostic costs, separate from ARC solver costs;
the largest reply used 296 tokens. Both repetitions passed all four conditions.
Concurrency three produced 56.11 output tokens/s with default caching versus
35.09 for one; with caching disabled, the respective figures were 15.55 and
13.52. These are variable-length literal-command timings, not the fixed-1K ARC
throughput benchmark. No guard trip or GPU overlap occurred. The server child
required the same exact-identity cleanup as native v3; all nine process
identities across the failed and successful launches were then verified stopped.
`SYNTHETIC_SERVING_CANARY_COMPLETE.json` binds every response, counter check,
board journal, condition aggregate and final process check. This supports the
current three-slot serving choice and does not establish ARC reasoning quality.

Run root:
`/media/jcole75/8T/arc2026-runs/arc2_board_hybrid_eval15_20261021T024709Z`.
The read-only [second-panel replay](http://127.0.0.1:7885/) shows Qwen v2,
Qwen v3, Luna board control and Luna hybrid, with saved boards, notes and a
history slider. All 60 state routes were checked after adding v3; cohort/task
selection was also checked in the browser before that addition. Query answer
labels are absent. A pinned program is marked in the trajectory status.
The initial design and API map are preserved in
`/media/jcole75/8T/arc2026-runs/arc2_turn_holdout15_20261020T165728Z/staged_board_program_hybrid_v1/DESIGN.md`.

Host accounting for the second study uses
`standalone/arc2_hybrid_actor_usage.py`. It verifies the primary study seal before
joining each journaled external turn to its actual actor's recovered provider
record. Output includes reasoning; missing exact usage stays null with a known
floor. Twelve synthetic checks cover real board/hybrid journals, complete and
incomplete accounting, receipt tampering, repeated actors, and actual primary
seals. This accounting adds no candidates or generation turns.

The label-blind efficiency analysis was specified before second-panel scoring.
It compares the original terminal answers with stopping after three or four
consecutive settled turns without changes to editable boards, program sources,
or explicit program selection. Notes and selections alone do not reset that
streak. Both cutoff candidate sets and their cumulative usage must freeze after
every generator stops and before primary scoring starts. It is a counterfactual
replay; any useful cutoff still needs a prospective run.

Early v2 training diagnostics also expose a possible prompt improvement for a
future trial: explicitly distinguish the lossless digit-string observation
format from the Python function's nested-integer input and output format.
Recorded errors include string-join type errors, invalid cell values, and
out-of-range indexing. These are program validity failures, with no evidence of
a sandbox outage. The active v2 prompt and sources remain frozen; no type-format
repair has been applied to its trajectory.

The independent v3 module now stages that type clarification with a generic
identity example. Its action schema and budget type equal v2's, and six
synthetic checks pass, including recovery from a string-operation type error
using an actual integer-grid training verifier. All 15 complete initial prompts
were counted against the live server: 3,559–9,899 tokens, exactly 120 tokens more
than v2, leaving the full 16,384-token reply allowance. After v2 stopped, v3 was
registered and its sources/configurations frozen before dispatch. The original
roster and gate were archived before this engineering amendment. Its separate
controller uses the same GPU-idle and host-memory admission checks; v2's complete
results and generation costs are retained. V3 completed all 15 tasks in 57 turns,
using 657,675 output tokens and 379,188 API prompt tokens, or 1,036,863 total API
tokens. Every saved counter check passed; the largest response used 16,384
tokens. Its runner elapsed time was 7,218.48 seconds. No GPU overlap or guard
trip was recorded. The normal cleanup left the exact model-server child alive;
an identity-checked, pidfd-bound SIGTERM stopped it before the full cohort was
frozen. The cleanup and final usage receipts preserve that distinction. Neither
Qwen variant pinned a training-passing program; both completed at 0/26 exact
queries after all cohorts froze. The replay offers both Qwen variants.

The external actor wrapper also received a recorded engineering clarification:
future actors are explicitly told to keep every saved note within 300
characters. This follows ten board-channel rejections for exceeding the
existing 500-character storage limit. Prepared prompts, engine semantics and
budgets are unchanged; every failed turn remains in the trajectory and cost.
The boundary and first affected actors are recorded in
`EXTERNAL_ACTOR_NOTE_LIMIT_CLARIFICATION.json` under the run root. This is an
adaptive engineering study. Query labels remained unopened until every cohort
stopped and froze; terminal host results are now saved.

A separate perception prototype is staged in
`standalone/arc2_board_inspector.py`. `inspect_grid` reports a bounded page of
connected components with exact positions, palette counts, bounding rectangles
and occupied-cell symmetries. Connectivity and background are explicit; color
zero is ordinary unless selected as background. Optional cell detail preserves
every selected component cell. `object_cells` resolves a component to the
editor's selection coordinates and rejects stale grid/grouping handles.
Twenty-four synthetic checks include all 900 one-cell components, complete
paging, input immutability and a real editor copy/paste followed by resumption.
No registered cohort uses this prototype, and no model accuracy benefit has
been measured. It is a candidate tool for a separate prospective game-interface
pilot, motivated by recorded coordinate failures. Any such pilot still needs
frozen actions, observations and budgets before dispatch.
