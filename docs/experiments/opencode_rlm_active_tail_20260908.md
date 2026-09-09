# Active RLM tail: delayed candidate delivery and missing live token costs

Later result: the proposed early-source instruction was subsequently tested
on the local 9B public-training15 pair. Both arms scored 6/15; treatment
generation was 7.35% slower. The prompt was not promoted. See
[the completed comparison](opencode_local9b_early_source_final_20260908.md).
The full120 run described below was intentionally stopped later; this audit
is a historical live snapshot, not its current status.

Read-only snapshot: 2026-09-08T12:01:50.938699+00:00. These five tasks were selected solely because runtime status still listed them as unfinished. No query labels, scores, predictions or reasoning text were used in this audit. The input is each exact task's native stdout event stream plus solver/file metadata. Remote generation was not changed.

| Task | Observed native event span | Tool calls | Repeated/eligible reads | Reported native tokens | Solver still initial stub? |
|---|---:|---:|---:|---:|---|
| 3a25b0d8 | 8.24 h | 268 | 41/79 | 8.80 M | No |
| 8b7bacbf | 5.77 h | 195 | 28/62 | 6.31 M | Yes |
| b6f77b65 | 4.43 h | 101 | 24/33 | 3.34 M | Yes |
| b9e38dc0 | 4.20 h | 119 | 26/32 | 3.61 M | Yes |
| e12f9a14 | 2.80 h | 86 | 21/28 | 2.71 M | Yes |

The event span is from first to last retained event; it excludes startup and any first-request delay. Token fields count finished native steps and omit unfinished generations; they are lower bounds, not exact server totals. A zero in the raw separate reasoning field does not imply that thinking was disabled; this runtime reports those generated tokens within output usage. Read repeats mean identical output hashes for the same task/path among completed, nonempty reads. They do not establish that each repeat was avoidable.

Four tasks still had the byte-identical original212-byte solver. The fifth,3a25b0d8, changed its solver during the audit and subsequently completed naturally. An earlier directory inspection had still shown its stub; this is evidence of late delivery, not a claim that its model was deadlocked. Native activity continued in all five streams. Across these tasks,140 of234 eligible reads repeated prior content, while769 tool calls were observed. Auxiliary Python scripts and late REPL use vary substantially: a persistent state inventory may help some tasks, but lack of REPL persistence cannot explain every tail.

## Implication for the next treatment

The existing source-checkpoint machinery cannot preserve a useful solver while the model leaves solver.py as the initial stub. A prompt-only request to keep the current plausible candidate in solver.py and refine it from training-only checks is a more direct candidate-delivery experiment than an arbitrary wall or token cutoff. No benefit is established yet, and forcing a weak hypothesis too early could hurt accuracy. Do not revive the old six-tool-call or tiny-token restrictions. Compare the default and permissive early-candidate instruction with all other settings fixed, and record first source publication, training validation and official host score versus time separately.

The queued vision, summary, pseudocode/coder and all-9B comparisons retain priority; none were altered by this audit. A candidate-delivery treatment must get its own frozen comparison.

## Dashboard accounting finding

At12:02 UTC, the116 completed task records contributed95,750,683 reported tokens. The four still-active tasks above displayed zero root tokens despite having15,962,727 finished-step tokens in this independent snapshot. Adding only those four disjoint tasks yields at least111,713,410 observed tokens across mixed observation times. Do not add3a25b0d8 again: its8,801,018 tokens already appear in the completed records. This shows that the prior completed-only lower bound omitted a material active-work cost, not merely tokens from one unfinished generation.

The live accounting fix should read only bounded step-finish metadata for exact active task IDs, deduplicate native steps, prefer completed-record usage once a task completes, and retain missing/stale/incomplete markers. No prompts or model responses need to be copied for this purpose. The observer remains separate from generation and scheduling.

The machine-readable snapshot binds each read event file by SHA256. Reproduction: `scripts/audit_rlm_active_tail.py` with the explicit task list and initial-stub hash from the frozen runner. Raw event files are live and may have grown since this snapshot; do not claim byte-identical later replay unless the corresponding raw bytes were retained.


Proposed prompt-only treatment text (default off):

> Keep a runnable version of your current transformation hypothesis in solver.py during exploration, even while some training examples fail. Check and refine it with python3 tests.py, updating solver.py as your hypothesis improves.

Capture the same stable sources in both arms using the existing source queue, and change only this addendum. Bind the flag and exact prompt hash into resume identity. This does not require a first draft by a fixed tool count, prevent additional analysis scripts, or cap reasoning. It is being prepared in the working harness; no frozen GPU run receives it.


## Implemented follow-up

The existing full120 observer now collects numeric finished-step usage for incomplete task IDs and reconciles it with task records. Completed records win; overlapping partial records and native streams use the larger whole view as a conservative lower bound rather than being added. Missing observations remain unavailable. Completed-task averages use only completed-task usage; a separate per-admitted-task lower bound includes active work. No solver or frozen bundle changed.

At12:15 UTC, the live API reported116 completed tasks,95,750,683 completed-task tokens plus17,593,845 active-task tokens =113,344,528 total reported tokens. The per-completed-task value remained825,436.92. The observer and dashboard suite passed74 tests; activation receipt: `eval_out/opencode_rlm_public_eval120_uncapped_20260907/ACTIVE_TAIL_ACCOUNTING_ACTIVATION.json`.

The exact early-candidate instruction above is now implemented as default-off `--early-source-prompt`, requiring single-code mode and the existing source queue. Its flag and prompt hash are bound into resume/task/queue metadata; no reasoning allowance, stopping rule, worker or scorer changes. Ninety-nine focused source-capture and RLM integration tests passed. Implementation receipt: `eval_out/opencode_rlm_early_source_prompt_20260908/IMPLEMENTATION.json`. It is not dispatched and has no model-performance result.
