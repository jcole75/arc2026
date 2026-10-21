# ARC-2 as a persistent board game

October 21, 2026. The first 15-task study is complete, sealed and host-scored.
Luna's board answers solve 6/24 query grids (2/15 complete tasks), versus 4/24
(2/15) for its program-only pass. The preregistered board-plus-program top-two
policy solves 8/24 queries (3/15 complete tasks). Qwen's board and program
cohorts each solve 0/24. These are local held-out evaluation results.

Luna board generation used 626,587 recovered output tokens, 51.1% fewer than
the primary program pass's 1,281,551. The board-plus-program portfolio includes
the cumulative continuation's generation as well; its exact total cost is
incomplete and must not be attributed to the board pass alone. Qwen's clean
ten-task subset also solves 0/16 queries, so GPU interruptions do not explain
its failure. Board interaction has a useful Luna signal; native quality remains
unproven. The next prototype combines board editing and training-only program
verification within one shared trajectory and generation budget.
The read-only [live replay](http://127.0.0.1:7884/) displays current outputs,
demonstrations, saved notes and a move-history slider for either model.
The [run and resume guide](../guides/arc2_board_game_workflow.md) gives the native
client command, fresh-actor API and export contract.

The current panel already consists of **ARC-AGI-2 evaluation** tasks: its 15
tasks and 24 query inputs match `data/arc-agi-2_evaluation_challenges.json`.
`ARC2_EVAL_PANEL_SOURCE_VERIFIED.json` records the input/demo equality and source
hashes without opening solutions at that checkpoint. The remaining 15 tasks of
the selected holdout30 (26 queries) are now frozen as a disjoint additional
evaluation panel in `arc2_board_hybrid_eval15_20261021T024709Z`. The Luna board
control and hybrid have started with their source and settings frozen. Qwen's
original hybrid was withdrawn for poor action delivery, preserving 233,014
known output tokens and three interrupted reservations. Its replacement uses
one action list and one finish action, with unchanged native budgets and three
concurrent tasks. This is a documented label-blind engineering amendment;
the original roster and gate are archived. The new study's query gate remains
closed; no new quality result is available. See the
[hybrid design](arc2_board_program_hybrid_20261021.md) for the current protocol.

The user clarified that the intended interaction is the human ARC editor:
observe demonstrations, manipulate an output board, see the new board, and
continue on another turn. The earlier program-synthesis work remains a separate
baseline. The [Human ARC assessment](https://arc.markbarney.net/human-arc/)
was opened through “Compare Yourself to AI” to inspect its actual controls.
The [ARCLE environment](https://github.com/ConfeitoHS/arcle) is another relevant
action-based interface; this implementation uses a small independent engine.

`standalone/arc2_board_game.py` supplies immutable demonstration pairs and query
inputs, editable practice and query boards, a selection, clipboard, checkpoints,
and short notes. Actions include resizing, copying the input, clearing, painting,
lines and rectangles, flood fill, selecting/copying/pasting, moving a selection,
rotating/reflection, cropping, remembering, and finishing. Up to 64 actions can
be batched; invalid batches roll back atomically. Coordinates are zero-based.

Every accepted batch saves a hash-chained journal. The next turn receives the
complete boards and concise notes, its remaining allowance, and any previous
action error. Earlier hidden reasoning stays outside the next prompt. Finishing
freezes the query boards; reaching the planned budget freezes the current boards
with an explicit host-finalization receipt.

```mermaid
flowchart LR
    O["Boards, demonstrations, notes, remaining allowance"] --> M["Fresh model turn"]
    M --> A["Batch of board actions"]
    A --> E["Board engine"]
    E --> O
    E --> J["Saved journal and checkpoints"]
    E --> F["Finish or budget stop: frozen answer"]
F --> H["Host scoring after all generation stops"]
```

The final native audit re-executed all 30 committed journal events in disposable
directories, checked each intermediate event and final board, and verified all
46 saved request observations against the state that preceded that turn. It
also reproduced all six real board-legality failures and confirmed atomic
rollback. No original episode file changed. All generated replies and task
charges stayed within the planned caps. Thirty-seven calls have 440,452 known
output tokens; nine earlier interrupted calls retain 147,456 unknown-usage
reservations, giving 587,908 charged tokens. Native warm wall time totals
6,595.25 seconds across interrupted and final phases, excluding admission and
loading; it is not an isolated serving measurement. One episode was finalized
by the host at its task budget; the other 14 ended with model-issued finishes.
`NATIVE_ACTION_REEXECUTION_FINAL_AUDIT.json` records the complete audit.

Legality failures consumed 66,424 known output tokens and truncated responses
another 16,558: 18.84% of known generation could not be applied. Isolated v2/v3
staging adds action/board/bounds error context and a bounded recovery view that
retains proposed notes as uncommitted intent. Its synthetic checks pass, but it
has not changed this trial or demonstrated any model-quality or efficiency gain.

Practice feedback compares a practice board with its visible demonstration
output. It measures reproduction, not a verified shared transformation. Query
boards receive no correctness feedback, size hints, or answer labels.

| Native Qwen limit | Value |
| --- | --- |
| Total generated thought and actions per turn | 16,384 tokens |
| Action reservation within a full turn | 4,096 tokens |
| Total generated tokens per puzzle | 65,536 |
| Maximum turns per puzzle | 16 |
| Complete prompt allowance | 16,384 tokens |
| Context per server slot | 32,768 tokens |
| Current admitted concurrency | 3 |

Four 32K slots failed CUDA allocation before generation. Three loaded and
passed a synthetic action/usage canary. The complete isolated serving sweep
then selected three concurrent requests: 54.20 output tokens/s, versus 40.26
with two and 36.35 with one. Each setting used all 15 full initial prompts,
1,024 output tokens per request, and two balanced repetitions with prompt
caching disabled. This establishes the best tested setting for that workload;
longer hybrid replies still need measurement. The earlier 16K-slot experiment
found concurrency five fastest among its tested settings at 93.13 tokens/s.

The native adapter serializes every row as a lossless digit string, retaining
shape and zero-based row indices. Initial real prompts range from 4,346 to
10,917 tokens. Luna currently receives numeric cell lists. Both use the same
boards, actions, and feedback, but these are different model interfaces rather
than an identical-prompt model comparison. Each Luna turn uses a fresh
`gpt-6-luna` actor at max effort. The dispatch interface provides no usage or
enforced generation cap. Local provider accounting records subsequently recovered
626,587 output tokens across all 47 board turns, including 587,435 reasoning
tokens as a subset. These totals are separate, hash-linked cost sidecars; the
original frozen quality records retain their unknown bridge usage. Fourteen
logical turns exceeded 16,384 output tokens, and the largest provider reasoning
stream was 26,610 tokens. Luna therefore does not establish the native 16K cap.

Qwen uses the existing Qwen3.8-27B UD-Q4_K_XL weights, MTP-2, q8 K/V caches,
and the 3090. Guarded loading uses mmap from NVMe, excludes unrelated GPU jobs,
and monitors host RAM during loading and generation. The prior four-request
code run was interrupted by a host OOM and is preserved as incomplete.

All generation studies must stop and freeze before the separate host evaluator
opens query solutions. Individual code and board cohorts remain separately
scored. Fixed top-two priorities also allow a board response to be combined with
a training-verified program, or the two independently generated model boards,
without selecting against hidden answers.

Artifacts:
`/media/jcole75/8T/arc2026-runs/arc2_turn_holdout15_20261020T165728Z/game_board_20261020_v1`.
The game engine/runner have 25 focused passing tests. The board export and
shared terminal scorer have 18 passing checks, including rejection of an
unsettled call or changed answer before solution access. Two serving benchmark
checks verify identical request payloads and fail closed on token-counter
disagreement. The staged benchmark passed a separate read-only review. Fourteen
accounting checks cover recovered actor usage and cohort attribution. Twelve
terminal cost-comparison checks cover the sealed quality/cost join, incomplete
usage, changed evidence and the fixed secondary subset; the join preserves the
original quality artifacts. Fourteen synthetic handoff checks also cover the
automatic serving-to-scoring transition, including queue-exit races and failure
status after solution access may have begun.

At the 23:26 UTC checkpoint, Qwen had finalized its first three puzzles in two
turns each, using 25,510, 26,348 and 27,915 generated tokens. These are completed
answers, not correctness results. A new foreign CUDA process triggered the
isolation guard at 23:13:51; only the owned Qwen server and client stopped.
Three in-flight calls retain their full 16,384-token reservations and unknown
usage. The first guarded resumes waited for 600 seconds of GPU/RAM admission and preserved
all earlier boards, receipts, turns and budget charges. Complete cohort token
efficiency will remain unknown because those interrupted calls lack usage.
At 00:13:36 UTC on October 21 a third foreign CUDA process stopped the next
resumed phase. Five completed answers are preserved, and nine interrupted calls
across three phases retain 147,456 tokens of reservations with unknown usage.
Known returned completion usage is 118,712 tokens; total charged usage so far is
266,168 at that interruption. No RAM guard tripped. All owned process groups
were verified empty. The user subsequently confirmed that the GPU was available.
The recovery launched at 00:35:57 UTC, passed a 120-second joint GPU/RAM admission
window and resumed from saved state. The shorter admission window is recorded
in a configuration amendment; runtime isolation and memory guards remain active.
The recovery preserves the original solver sources, limits, boards and charges;
no token reservations are refunded.
Repeated infrastructure interruptions impair this trial's quality/cost
comparison, so it cannot establish uninterrupted native token efficiency.
Before opening query solutions, a secondary common subset was fixed to the ten
tasks (16 queries) without an interrupted native call. Every cohort is reported
on those same tasks, with no further filtering by scores or costs. Full-panel
quality remains primary; incomplete costs on either panel remain unknown.
The separate serving concurrency
sweep must run in isolation: two balanced repetitions of widths one, two and
three, with 15 fixed input-only prompts and 1,024 generated tokens per request.

Luna finished all 15 episodes in 47 logical turns. One malformed action response
consumed a turn and rolled back; later turns received the error. All final boards
and journals are frozen. Completion is distinct from held-out correctness.
