# OpenCode Kaggle execution audit — 2026-09-07

This is a read-only audit of the captured v23 actual-L4 smoke run and the v24 visible-cap kernel output. It does not modify either notebook and does not make any claim about hidden competition coverage.

## Finding

The v24 visible run did not spend 24 minutes starting the four model servers. All four servers were healthy at 257.802 seconds. The long wall time came from the visible scheduler reserving a fixed 3,600 seconds for retries even though the visible run had only 1,500 seconds total. That reduced the first-pass worker timeout to one second, after which the retry pass consumed the remaining visible clock without completing a record.

The v23 four-task smoke trace separately shows the model-side failure mode. The OpenCode solver stage ran to its 1,200 second ceiling, used successful bash reads and analysis calls, made no edit/write call, and left the initial NotImplementedError stub unchanged. This supports an agent/tool-loop stall. It does not prove that an edit tool would have failed, because no edit was attempted.

## v24 visible timing evidence

The primary log is:

    eval_out/opencode_v23_kaggle_submission_20260906/kernel_output/opencode-qwen3-8-l4x4-v24-visible-cap.log

The line references below are in that captured log.

- Lines 25–32 show the four endpoints returning connection refused/503 while loading.
- Lines 33–37 show all four endpoints healthy at 257.6018–257.6068 seconds and the OpenCode server set ready at 257.8022 seconds.
- Line 40 shows the fallback launched with --deadline-seconds 61 and --final-buffer-seconds 60.
- Line 45 says the first pass reached its hard cutoff after 1 second.
- Line 46 starts the retry with remaining_seconds: 1222 and retry_timeout_seconds: 1102.
- Line 51 says the retry reached the final cutoff and preserved the last checkpoint.
- Lines 52–53 show a structurally valid 120-task submission but zero completed OpenCode records and zero solves/hour.

The per-server logs corroborate successful startup and later cleanup rather than a startup crash:

- eval_out/opencode_v23_kaggle_submission_20260906/kernel_output/llama-server-gpu0.log:7,11-12
- eval_out/opencode_v23_kaggle_submission_20260906/kernel_output/llama-server-gpu1.log:7,11-12
- eval_out/opencode_v23_kaggle_submission_20260906/kernel_output/llama-server-gpu2.log:7,11-12
- eval_out/opencode_v23_kaggle_submission_20260906/kernel_output/llama-server-gpu3.log:7,11-12

Each reports model loading, model loaded, and listening on ports 8085–8088. The measured throughput artifact

    eval_out/opencode_v23_kaggle_submission_20260906/kernel_output/opencode_visible_throughput.json:3-17

reports 1413.325076341629 seconds including startup, zero completed tasks, and zero top-1/top-2 points. This is a visible-run execution result, not a hidden-score estimate.

## Visible-cap arithmetic

The captured v24 source is:

    eval_out/opencode_v23_kaggle_submission_20260906/remote_source/opencode-qwen3-8-l4x4-v24-visible-cap.ipynb

The source line references refer to logical source lines of the notebook cell, since the .ipynb is stored as JSON.

Cell 1, source lines 23–26, defines:

    VISIBLE_RUN_SECONDS = 25 * 60
    TOTAL_RUN_SECONDS = 12 * 3600 if _VISIBLE_SETTINGS_RERUN else VISIBLE_RUN_SECONDS
    FINAL_BUFFER_SECONDS = 10 * 60 if _VISIBLE_SETTINGS_RERUN else 2 * 60

Cell 1, source line 66, sets ENSEMBLE_OPENCODE_RETRY_RESERVE_SECONDS = 3600.

Cell 4, source lines 785–793, computes the first pass:

    fallback_timeout_seconds = max(1, remaining_seconds - final_buffer_seconds)
    retry_reserve_seconds = max(0, int(CFG.ENSEMBLE_OPENCODE_RETRY_RESERVE_SECONDS))
    first_pass_process_timeout = max(1, fallback_timeout_seconds - retry_reserve_seconds)
    first_pass_internal_buffer = 60
    first_pass_deadline_seconds = first_pass_process_timeout + first_pass_internal_buffer

At the v24 fallback launch, the observed startup time was approximately 258.14 seconds, so:

    remaining                  ~= 1500 - 258.14 = 1241.86s
    fallback_timeout           ~= 1241 - 120   = 1121s
    configured_retry_reserve   = 3600s
    first_pass_process_timeout = max(1, 1121 - 3600) = 1s
    first_pass_deadline        = 1 + 60 = 61s

This exactly matches the --deadline-seconds 61 command and the one-second cutoff in log lines 40 and 45. At retry start, the log reports 1222 seconds remaining, so the retry timeout is 1222 - 120 = 1102s, matching line 46.

## Visible versus hidden branch

This is a visible-only reserve-budget bug. The same source branch gives a competition rerun TOTAL_RUN_SECONDS = 12 * 3600 and FINAL_BUFFER_SECONDS = 600 (cell 1, source lines 23–26). With approximately 12 hours available, subtracting a 3,600-second retry reserve does not collapse the first pass to one second. The source therefore does not establish that the hidden branch had the v24 visible-cap timing failure.

The visible artifacts do not establish how many hidden tasks completed, what hidden task IDs were processed, or whether the public score came from a full 120-task rerun. Those questions require scored-rerun evidence and must remain separate from this visible execution audit.

## Four-task smoke: model/tool-write diagnosis

The smoke records are in:

    eval_out/qwen38_kaggle_v23_visible_l4_smoke_20260831/visible_output/opencode_fallback_records.json

For the first task, relevant fields are approximately lines 500–543 (solver_source_initial, solver_source_final, valid_code_before_reconcile, training_ok_final, and code_candidate_final), lines 543–925 (tool_trace and stages), with corresponding repeated blocks for the other three tasks.

The trace shows:

- solver_source_initial and solver_source_final are the same stub raising NotImplementedError("implement transform(grid)").
- code_candidate_final is null; valid_code_before_reconcile and training_ok_final are false.
- The solver stage lasts about 1200.1s and ends with opencode timed out after 1200.0s.
- bash calls complete and display the workspace. The read calls fail on /workspace/... paths, after which the model explicitly falls back to bash.
- No edit, write, or file-replacement call appears in any of the four task traces. The opencode.json permission configuration shown in the successful bash output allows bash and edit.

The outer log gives the same endpoint-level result at:

    eval_out/qwen38_kaggle_v23_visible_l4_smoke_20260831/combined_kernel_logs.txt:3878-3892

All four tasks run for 1204.49–1204.52s, fail with ERROR implement transform(grid), and merge with records_used: 0 and remaining_empty_slots: 344.

The supported diagnosis is therefore “the agent remained in an analysis/tool exploration loop and never attempted to write code.” A broken write mechanism is not demonstrated; it remains an untested alternative because no write was requested. This is also not evidence of incorrect valid solutions: no valid candidate reached training verification.

## Follow-on timeout formula

The first-pass reserve must be bounded by the time actually available after the finalization and process buffers. A safe follow-on calculation is:

    internal_buffer = 60
    available = max(0, remaining_seconds - final_buffer_seconds - internal_buffer)
    minimum_first_pass = min(configured_stage_timeout, available)
    retry_reserve = min(
        configured_retry_reserve,
        max(0, available - minimum_first_pass),
    )
    first_pass_process_timeout = available - retry_reserve
    first_pass_deadline_seconds = first_pass_process_timeout + internal_buffer

For a visible run with only about 1,242 seconds remaining, this yields a meaningful first pass and a zero retry reserve when the configured 1,200-second stage cannot fit alongside the final buffer. For a 12-hour competition rerun, it preserves the configured 3,600-second retry reserve after allocating a full stage budget. The visible branch should also log the computed values and refuse to launch a one-second first pass unless that is an explicit test setting.

## Follow-on implementation and executable probe

The v24 builder now bounds the retry reserve using the available first-pass
time. Tests execute the emitted notebook assignments for visible and 12-hour
budgets, including the reserve boundary. This is a local implementation fix,
not a newly measured Kaggle result.

A CPU-only reproduction using the exact frozen OpenCode 1.18.21 and PRoot 5.1.0
binaries verifies a functioning mutation path: Bash reads an existing solver,
then native `write` replaces it successfully. The replacement program compiles.
The archived smoke contains eight native read errors; the replacement policy
disables that native read tool and directs reads through Bash. Native `edit`
permission must remain allowed because this OpenCode version also gates the
working `write` tool through it. The prompt avoids native edit; that instruction
is a compatibility workaround, not a security boundary. An intermediate
read-and-edit-deny patch was rejected after this executable probe exposed that
it removed the write tool too.

The probe uses a deterministic local fake model endpoint. It establishes tool
compatibility, not that Qwen will choose the tools correctly or solve a task.
A real model run on L4 is still required before promotion. No new Kaggle push
or submission was performed.

Evidence: [reproducible probe](/home/jcole75/arc2026/scripts/probe_opencode_proot_native_tools.py),
[versioned binary hashes and mutation receipt](/home/jcole75/arc2026/eval_out/opencode_proot_native_tools_probe_20260907.json).
