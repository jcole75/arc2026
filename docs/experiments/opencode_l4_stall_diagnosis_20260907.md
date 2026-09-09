# Why the L4 run produced no solver

This supersedes the abbreviated L4 interpretation in the paired-results report.
The execution path was active, but the agent spent its budget on repeated long
analysis and inspection without delivering a program. This is an observed
failure of the deployed policy/runtime combination, not proof that the model
cannot solve the tasks or that all L4 approaches are too slow.

## Evidence recovered from the archive

Source: `/media/jcole75/8T/arc2026-runs/opencode-v25-vast-l4x4-smoke-retry4-20260907`.
The ordinary event log omitted reasoning text. OpenCode's SQLite database **and
its WAL** retained it. The audit copies these files before opening SQLite, so
the archived database is not checkpointed or modified. It reads no query
solutions. Each task has two query records; task-group deduplication prevents
double-counting latency and usage.

| Task | Shell calls | Completed output tokens | Recovered reasoning characters | Time in two long turns |
|---|---:|---:|---:|---:|
| 16de56c4 | 4 | 16,776 | 35,170 | 838.28 s |
| 221dfab4 | 8 | 20,086 | 32,743 | 771.59 s |
| 247ef758 | 5 | 17,984 | 34,208 | 759.04 s |
| 4a21e3da | 8 | 18,466 | 38,437 | 867.44 s |

All 25 recorded calls were bash reads or inline Python analysis. None attempted
native write, a shell file write, or the training verifier. Every final solver
was identical to the initial stub. Some `/workspace` directory listings gave
misleading missing-file errors, but subsequent `cat` and Python opens succeeded.
No attempted write failed in this run. The earlier model-free native-write
probe also succeeded; it establishes tool capability, not model willingness.

Each task completed two turns with at least 8192 output tokens. Together they
consumed **3236.34 seconds / 4800 task-seconds = 67.4%** of the nominal budget.
The configured reasoning allowance was 8192 **per request**, not per task.
Individual long turns took 346–480 seconds. Their final actions were additional
inspection commands, not program delivery. Completed-request output totals
exclude the last interrupted request on each GPU; they are lower bounds on
generated tokens. Reasoning characters must not be reported as token counts.

Server timing totals independently show 3461.02 seconds of completed decoding
versus 224.53 seconds of completed prompt evaluation across four GPUs. Weighted
completed-request decode rates were 20.40, 22.41, 19.65, and 22.41 tokens/second
for GPUs 0–3. These exclude interrupted requests and are not a full benchmark.
MTP draft acceptance was logged, so the server was not simply stuck loading or
running without generation. More prompt compression would address a small
fraction of the observed time. These four independent replicas provide
throughput across tasks; they do not combine to accelerate one reasoning turn.

## What the model was doing

The traces show substantive but inefficient reasoning, not just a broken tool
retry loop. On 16de56c4, the model transcribed grids, entertained periodicity
rules, and then restarted another long analysis before extracting coordinates
with Python. It incorrectly transcribed the row-1 pixel at column 0 as column 1
in a later reasoning passage. The eventual programmatic listing corrected it.
On 4a21e3da, handwritten bounding-box estimates disagreed with the subsequent
Python result. Later diagnostic code also constructed malformed subgrids; the
model recognized and fixed that helper, but still never implemented transform.
On 221dfab4, analysis progressed through changed-cell statistics and connected
components, then entered an automatic compaction request at the time limit.
On 247ef758, even the first workspace inspection followed a roughly six-minute
reasoning turn. These observations support moving measurement and executable
hypothesis testing earlier, rather than assuming more unstructured reasoning
will eventually finish within the L4 deadline.

There is no basis to claim `--no-reasoning-preserve` caused amnesia here. The
archived template preserves assistant reasoning after the latest user message
even when `preserve_thinking=False`. A synthetic template render confirmed this.
The archive does not contain all raw outbound HTTP requests, so exact provider
serialization still needs capture in the next run. Repeated analysis alone
does not prove that prior reasoning was absent from the model context.

## Additional implementation weaknesses

1. The harness reports zero reasoning tokens despite storing over 140,000
   reasoning characters across the completed turns. They are included in the
   provider's output count. Zero must be presented as unavailable accounting,
   not as evidence of no reasoning. Interrupted generations are also absent
   from completed-step usage.
2. The runtime-recovery stage received one second. All four attempts timed out;
   they were not meaningful repair trials. Precommit and post-code direct
   requests also had one-second budgets. Stage disabling should be explicit,
   or a real code-delivery allocation must be reserved before the deadline.
3. The actual solver prompt still discusses unavailable frozen manual answers
   although the one-token precommit phase produced none. The record concatenates
   multiple phase prompts; the SQLite user message confirms the solver did not
   receive the precommit's instruction to avoid code. Therefore the combined
   record must not be mistaken for a single contradictory model prompt.
4. File-tool workarounds do not provide a time-to-first-program policy. The
   model can legally keep inspecting until killed, losing all semantic work.

## Next controlled test

Do not repeat this unchanged recipe or advertise its zero as a model-quality
score. First add raw request/response capture and record first solver write,
first verifier call, first training pass, and interrupted generated tokens.
Use the recovered SQLite traces for postmortems instead of only flattened text.

The next L4 ablation should keep model, four tasks, startup-inclusive deadline,
and concurrency fixed. Compare the existing agent with one that receives a
real code-delivery interval before the cutoff: retain substantial initial
reasoning, then hand the visible reasoning and training evidence to an explicit
code-generation request and execute that program on training pairs. Remove the
unused manual-answer phase. A modest per-tool reasoning allowance is a separate
ablation; it must not silently replace the baseline or disable reasoning.

This is a hypothesis to test, not a demonstrated fix. The GH200 handoff on a
different failure-selected cohort recovered syntax but no training-perfect
programs, so code delivery alone cannot be assumed to improve score. Measure
both delivery and correctness. Start with a small training-only tool/solver
canary before a paid ARC run; freeze all policies before scoring queries.
Do not route against these tasks' query answers. The current GH200 paired seed
continues independently; no active run was modified by this audit.

## Reproduction

`scripts/analyze_opencode_l4_stall.py` reads final records, copied SQLite/WAL
files, and server logs. The source-hash receipt and per-message accounting are
in `eval_out/opencode_l4_stall_audit_20260907.json`. Completed-step output totals
match the corresponding server decode totals exactly (73,312 tokens in total).
The four-task assertions, template preservation check, and Python compilation
passed. The report is an archive diagnosis, not a new GPU experiment.


## Implemented corrections (18:16 UTC)

The opt-in `scripts/run_opencode_reserved_delivery.sh` profile now uses the
single-code-only path, a 1200-second total per-task stage envelope, 360 seconds
reserved for code delivery, and 10 seconds reserved for final execution and
publication. The normal agent receives 830 seconds with its existing reasoning
settings. If a program was already written, delivery is skipped; otherwise a
separate code request receives persisted reasoning, visible response, and
training inspection results. No query labels are used. The profile explicitly
disables runtime recovery and post-code direct candidates; it does not launch
one-second placeholders or refer to nonexistent manual answers. Under a smaller
scheduler window the reserve is reduced proportionally, and less than 30 seconds
is rejected rather than represented as a meaningful solver attempt.

The harness recovers reasoning from the current OpenCode session's SQLite/WAL
and carries it into stage records. Usage metadata labels completed-step scope,
unavailable separate reasoning counts, and exclusion of interrupted generation.
The dashboard now reads nested stage usage, counts a shared multi-query task once
for tokens and time, and recognizes finished failed tasks as completed work.
Historical-study notices no longer say that the live GH200 is idle. Completed
rows show PASS / PARTIAL / FAIL; unfinished rows have no score displayed.

Validation: 165 tests passed, one environment-dependent test skipped across the
runner/protocol/dashboard set; 10 Vast adapter tests passed separately. New tests
cover WAL recovery isolated to the current session and stalled-agent delivery
with retained analysis, no query inputs in the direct delivery prompt, explicit
stage disabling, and preserved host query boundaries. Archived completed tokens
match server logs at 73,312; the dashboard shows 180,563 input-plus-output tokens
and approximately 1205 seconds per task. These are recorded counts, not a claim
that interrupted tokens are included. The new profile is implemented locally;
it has not yet been GPU-validated or substituted into the frozen evaluation or
Kaggle submission. That validation remains required before promotion.

### GH200 training canary queued, 18:26 UTC

The reserved-delivery path passed a synthetic model-response smoke through the real Bubblewrap verifier and host query execution. This checks execution wiring, not model quality. An immutable 15-task public-training canary is queued behind the seed-20260908 evaluation pair. Selection uses salted task-ID hashes and excludes evaluation task IDs and exact shared support pairs; query outputs are stripped before deployment. It runs concurrency 15, with 830 seconds of agent time, a conditional 360-second code-delivery reserve, and 10 seconds reserved for host verification, inside a 1,380-second startup-inclusive cap. There are no direct-grid fallback or repair calls. The existing GH200 service is used; this is not an L4 speed measurement.

The bundle, source hashes, selection plan, CPU smoke receipt, and launch receipt are under `eval_out/opencode_reserved_delivery_canary_20260907/`. The dashboard now places its queued/live task table above the paired public-evaluation run, with training-data provenance, separate training verification and host-scored task points, tokens, elapsed time, and code-delivery status. A finite read-only observer archives results to the 8T volume. No accuracy improvement is claimed before results.

### Reserved-delivery canary finished, 18:45 UTC

The 15-task public-training canary completed at **13/15 official-equivalent top-1/top-2 (86.67%) in 982.25 startup-inclusive seconds**. All 13 passing tasks wrote code before the reserve. Both reserve-dependent tasks failed to deliver any code: `42a15761` used 71,666 handoff prompt tokens and returned a short workspace-inspection announcement; `a04b2602` used 104,516 prompt tokens and returned more rule discussion. These were successful HTTP responses ending with `stop`, not timeout or parser failures on valid code. The entire prior analysis was 141,397 and 137,218 characters respectively, plus tool history. The fix captured real reasoning and enforced the time split, but did **not** demonstrate a useful code-delivery rescue (0/2).

Do not promote this as a competition score or credit the reserved stage for the 13 solves. The GPU/hardware and task distribution differ from the failed L4 test. Next diagnostic: distinguish continuing an unstructured exploratory transcript from coding a dedicated pseudocode response, and validate explicit code delivery before scaling it. The four queued modality arms already use the latter pipeline and are frozen independently. Hash-pinned result audit: `eval_out/opencode_reserved_delivery_canary_20260907/RESULTS_AUDIT.json`.

The new dashboard tables now expose clickable task boards, predictions with mismatches highlighted, prompts, reasoning, source and verifier errors. A completed task's exact-match view was verified in the browser.
