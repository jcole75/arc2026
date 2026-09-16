# Generic DSL index: preregistered discovery gate

This was preregistered as a **mechanism pilot**, not a public30 score
comparison. It was dispatched after the native-continuation pair sealed;
the dispatch receipt is `opencode_dsl_index_six_dispatch_20260914.json`.
Its bundle and frozen content receipt are in
`opencode_dsl_index_pilot_preparation_20260914.json`; the derived
[six-task command receipt](opencode_dsl_index_six_preparation_20260914.json)
binds the exact `--allowed-task-ids` filter and changes no other generation
arguments beyond run paths. It follows the sealed
native-continuation decision if that result does not warrant immediate
replication. It does not interrupt the current GH200 run.

Use the exact Qwen3.8-27B NVFP4/vLLM OpenCode harness and pinned generic DSL
source from the previous generic-DSL run. The only model-facing change
relative to that run is replacing the optional 265-character library hint
with the 1,391-character primitive index. Keep the same 30-task challenge
file and train-only, query-label-free solver boundary. Limit **this pilot's
admitted tasks** to six selected by the lowest SHA-256 ranks of
`dsl-index-pilot-20260914:<task_id>` over the frozen public30 task IDs:
`38007db0`, `446ef5d2`, `cbebaa4b`, `80a900e0`, `7b0280bc`, `58f5dbd5`.
Use `--allowed-task-ids` with precisely these IDs, preserve their challenge
order, and report actual admitted/returned/censored counts. Six available
tasks imply at most six simultaneously active tasks, even though the frozen
server policy allows c15. Do not compare this pilot's elapsed time to a c15
full30 run as if concurrency were equal.

The pilot's primary questions are observable interface checks:

1. Did the exact index text reach each task's first completed model request?
   Record its added token count using the model tokenizer, including the
   actual chat template. A file staged in the workspace is not exposure.
2. Which tasks opened the quickstart or DSL source, imported `dsl` or the
   bridge, saved DSL-using `transform(grid)` source, and got a training pass?
   Count each transition separately; inspect the full relevant tool arguments
   and source, not just a substring in logs.
3. What were startup, execution, verification and cleanup costs, completed
   prompt/output tokens, and unavailable token gaps? Charge all pilot GPU
   occupation. Host-only query scoring is optional diagnostic evidence and
   must never steer this pilot or be reported as a 30-task result.

Before dispatch, verify the current GH200 owner is terminal and the GPU is
free, stage and hash-check the exact bundle, bind a new startup-through-cleanup
clock and observer, and show the pilot clearly as a six-task discovery test
on the dashboard. Do not run it solely for utilization. An exact prompt
exposure failure stops the test as an implementation failure. If exposure
works but no task even reads or imports the library, inspect task suitability
and censored tails before deciding whether another interface change is worth
cost. A training-verified use establishes usability, not a score gain; only
a later frozen paired c15 public30 comparison can test solves per hour.
