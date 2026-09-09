# Design: preterminal host-only answer checkpoints for OpenCode ARC

**Date:** 2026-09-08
**Status:** implemented behind an opt-in source-capture flag; native CPU-only end-to-end smoke passed. Not deployed to the frozen reference runs. No solver score/runtime gain established yet.

## Decision

Add the early-answer hook at the evaluator's stable nonstub-source boundary,
then hand work to a separate local host worker. The worker should execute the
exact immutable source on the prompt-provided test inputs and publish an
immutable candidate. A full training pass is useful, but it is not a gate:
stable executable sources with partial training fit must also be captured,
with their training metrics recorded. The worker must never send a test
output, score, hidden solution, or execution result back to the OpenCode
session. It is an evidence and publication path, not another model phase.

This is the smallest insertion that can produce useful answers before the
task's final records exist. The remote source collector remains useful for
preserving source evidence, but it cannot create an answer because it
deliberately does not read or execute test inputs.

## What the current implementation proves

The existing interfaces establish the following boundaries:

* `run_stage` creates `training_snapshot_journal` and, after the frozen
  training-only verifier passes, writes an immutable `verified-*-solver.py`
  escrow. The journal currently records a source hash and verifier result, but
  no query candidate (`scripts/eval_opencode_precommit_reconcile_arc2.py`,
  roughly lines 1498-1569). The early path must add a separate stable-source
  event before this pass-only stop condition, and attach training-fit counts
  even when the verifier has not passed.
* The stable-file watcher calls the validator while the OpenCode process is
  still alive and can stop the process after a validated snapshot. This is the
  authoritative place to observe that a source was available before the stage
  ended (`src/modules/opencode_arc_runner.py`, roughly lines 2070-2257).
* `execute_task_solver` first runs the training verifier and only then applies
  `transform` to the test inputs. Its result is currently consumed after the
  model stage, so it cannot provide a preterminal artifact by itself
  (`scripts/eval_opencode_precommit_reconcile_arc2.py`, roughly lines
  2517-2648).
* `_task_query_records` creates the per-query records during finalization. It
  is therefore not a source of early coverage and must not be inferred from a
  partially synchronized `records.json` (`scripts/eval_opencode_precommit_reconcile_arc2.py`,
  roughly lines 2942-2995).
* `opencode_prediction_checkpoints.py` is a host-only final-candidate reader:
  it requires an exact persisted submission/records pair, scores with a full
  denominator, and publishes hash-addressed receipts. Its final candidate
  contract should remain separate from the new preterminal candidate contract.
* `capture_opencode_rlm_early_sources.py` intentionally captures source only;
  its module contract says it never reads test inputs, executes a query, or
  scores a candidate. Its timing receipts cannot be promoted to answer
  timing without an evaluator lifecycle event.

The consequence is precise: a `training_snapshot_journal` pass currently means
“this source passed the training verifier,” not “a test answer exists,” and a
source-only receipt is not an answer checkpoint. The new event must cover both
the pass case and the earlier stable nonstub case. A partial-training source
may be selected when it produces a valid candidate; query correctness and
hidden labels are never a selection gate.

## Proposed lifecycle

### 1. Record an authoritative stable-source event

Extend the evaluator's `run_stage` interface with an optional callback such as
`on_stable_source(snapshot)`. Invoke it after the watcher has observed a
nonstub `solver.py` at a stable hash, before requiring a full training pass.
The callback should enqueue a small, fsynced local event and return; it must
not run test code synchronously inside the model loop. The event must include
the source bytes in an immutable escrow, even when the training verifier later
fails. A separate host-only training-metric pass records exact-pair and cell
counts over the frozen training pairs; it never executes a test input.

The event should contain only provenance and routing data:

```json
{
  "schema_version": "opencode-early-answer-request-v1",
  "run_id": "...",
  "task_id": "...",
  "stage": "solver",
  "snapshot_index": 3,
  "source_sha256": "...",
  "source_escrow_path": "...",
  "training_verifier_sha256": "...",
  "training_metrics": {
    "exact_pairs": 1,
    "pair_count": 3,
    "cell_correct": 42,
    "cell_count": 57
  },
  "challenge_manifest_sha256": "...",
  "query_indices": [0, 1],
  "source_observed_unix": 0.0,
  "task_terminal_at_enqueue": false,
  "lifecycle_evidence": "in_process_evaluator_event"
}
```

The callback must be called before the watcher requests `SIGTERM` for
`validated_watch`, so a stage configured to stop immediately still leaves an
early-answer request. It must also fire for a stable source that has only
partial training fit; otherwise a fast source can be lost within the short
interval after its first pass. Repeated observations are deduped by
`run_id + task_id + source_sha256 + challenge_manifest_sha256`; a changed
source gets a new request. Event replay after a worker restart is required.

The evaluator knows the task lifecycle at this point. A dashboard observer or
remote SSH scan does not. Do not use file mtimes, remote session timestamps,
or lagging local records to assert that a candidate was preterminal.

### 2. Run the candidate in a fresh host-only fixture

The worker consumes the event and revalidates every binding before execution:

1. Read the escrow only if its resolved path is inside the expected host
   fixture, is not a symlink, and hashes to `source_sha256`.
2. Require the corresponding stable-source journal row, source hash, and
   recorded training metrics. A full verifier pass is recorded when present,
   but is not required to execute a candidate.
3. Load the frozen challenge manifest and explicit query specifications from
   the local run bundle. Use test inputs only; do not load a solution file or
   final `records.json`.
4. Create a new temporary execution directory containing a read-only
   `solver.py` and a label-free `test_inputs.json`. Do not reuse the model's
   writable workspace, remote scratch directory, `.home`, `.cache`, or the
   final submission directory.
5. Execute one shared `transform(grid)` against every explicit test index in
   an isolated bubblewrap (or equivalent) process. Reuse the existing
   networkless, capability-dropped sandbox policy. Apply a per-task timeout,
   CPU/address-space/file/no-file limits, and kill the complete process group
   on timeout.
6. Keep the worker's stdout, stderr, and errors local to the candidate
   receipt. They are never appended to the next model prompt or sent to the
   remote model server.

The training verifier remains a separate training-only check. The candidate
worker's execution of test inputs is explicitly recorded as host-only
`test_inputs_executed=true`; it must never be represented as a training
verifier result. No hidden solution needs to be present in the execution
fixture. The worker may reject malformed or non-rectangular outputs using the
existing structural grid validator, but any input-copy policy must be the
frozen label-free policy and must not compare against solutions.

### 3. Publish a distinct immutable early candidate

Write the candidate under a directory such as
`early_prediction_checkpoints/`, never to `pilot/submission.json` or
`pilot/records.json`. Use the existing fsynced temporary-file plus atomic
hard-link pattern, or an equivalent atomic publication primitive. A failed
write must leave no visible final file and must be retryable.

The candidate can use the familiar per-task submission shape, with one
`attempt_1` slot per explicit test index and `None` for a failed slot. It must
also have an immutable receipt carrying at least:

```json
{
  "schema_version": "opencode-early-answer-candidate-v1",
  "candidate_kind": "preterminal_host_prediction",
  "candidate_id": "hash of source, challenge, execution policy, and outputs",
  "run_id": "...",
  "task_id": "...",
  "source_sha256": "...",
  "training_metrics": {
    "exact_pairs": 1,
    "pair_count": 3,
    "cell_correct": 42,
    "cell_count": 57
  },
  "training_verifier_sha256": "...",
  "challenge_manifest_sha256": "...",
  "snapshot_index": 3,
  "query_indices": [0, 1],
  "submission_sha256": "...",
  "source_observed_unix": 0.0,
  "execution_started_unix": 0.0,
  "execution_finished_unix": 0.0,
  "status": "published",
  "test_inputs_executed_by_host": true,
  "model_feedback_sent": false,
  "task_terminal_at_source_observation": false,
  "task_terminal_at_execution_finish": "unknown",
  "source_observed_before_task_terminal": true,
  "prediction_published_before_task_terminal": "unknown"
}
```

`source_observed_before_task_terminal` is provable at enqueue time only when
the in-process lifecycle event is present. `prediction_published_before_task_terminal`
is not established by putting a future deadline in the worker request. The
worker accepts a terminal timestamp only after it has been observed and rejects
future values. If the task terminates after the candidate is published, the
evaluator must append a separate immutable lifecycle annotation after observing
that event; it must not rewrite the candidate receipt. If the worker receives
an already observed terminal event first, the candidate remains useful but is
labeled postterminal. If lifecycle ordering is unavailable, use `unknown`;
never infer it from synchronization lag.

The candidate identity must include the source and challenge bindings even
when two sources produce identical pixels. This preserves the distinction
between “the early source produced this answer” and a later final submission.
The final checkpoint path should still publish its own receipt when final
records arrive, including when its pixels match an early candidate.

### 4. Select and score without changing the model

Add a fail-closed early-candidate reader rather than making the final
`coherent_candidate` reader accept a new partial format. It should verify the
receipt, candidate hash, source escrow hash, challenge hash, query-index set,
and execution-policy hash before displaying anything. The pure selector in
`scripts/opencode_early_candidate_selection.py` defines the frozen ranking:

1. training exact-pair rate, descending;
2. training cell accuracy, descending;
3. snapshot ordinal, ascending (the first equal-fit source wins);
4. source SHA-256, then candidate ID, lexicographically.

It rejects unknown fields, so query correctness, hidden labels, gold grids,
and scores cannot enter the selection input. A candidate is one source for the
whole task; the selector never merges query slots from different source
hashes. Complete candidates are preferred, but selection does not discard a
useful partial source when that would leave the second answer slot empty: after
selecting the highest-ranked complete candidate, fill any vacant slot with the
highest-ranked distinct source candidate that has at least one valid grid. If
there is no complete candidate, retain the top two valid partial candidates as
an honest partial fallback. Candidates with out-of-panel query indices or no
valid grids are rejected, and the selector never mixes query slots across
sources.

The top two are distinct ordered grid sets. Repeated pixels from different
source versions are deduplicated by their explicit query-index fingerprint,
but the winning receipt still retains source and training provenance. Final
candidates enter this same pool. They can supersede an early candidate by the
same training-fit rule, with no final-special case and no oracle best-of.

For training panels, a host observer may calculate a diagnostic top-1/top-2
curve against training solutions. For public-evaluation panels, any solution
comparison remains host-only and must be kept out of the model process. Score
publication and candidate selection are separate operations. Every observed
candidate checkpoint should retain numeric full-denominator
`official_equivalent_top1` and `official_equivalent_top2` values when the
host-only scorer has the solutions: incomplete tasks contribute zero and
failed query slots remain visible. The score status says `interim` until the
panel is complete, but the numeric time curve is not blanked. These are
official-equivalent calculations, not an external competition score.

The dashboard should show separate fields for:

* source verified time and source hash;
* candidate execution and publication time;
* task/query coverage and failed slots;
* `preterminal_source_proven` and
  `preterminal_prediction_proven`;
* frozen selected candidate IDs, source hashes, and the two distinct grid
  sets;
* host-only score status;
* the final candidate/checkpoint, when it exists.

The early candidate must not be used as model feedback, used to decide a
repair, or used to terminate a stage. Final submission assembly may carry an
early candidate forward when the frozen selector chooses it; that submission
remains separate from the immutable task records and is auditable by source
hash and ordinal.

## Multi-query and two-answer semantics

The solver is task-level and shared across all test inputs. Use the frozen
`query_specs` and their explicit `test_index` values. Never infer query count
from the length or height of a grid, and never treat a missing `attempt_1` as
missing task coverage when a terminal candidate record exists.

For a preterminal checkpoint, one nonstub source naturally supplies one grid
set (`attempt_1`). The selector retains up to two distinct grid sets from
separate source candidates; do not manufacture a second slot by duplicating
the first grid or by combining different sources query-by-query. The same
selector is rerun when final candidates arrive, so a stopped run can preserve
its best available answers and a later final candidate can replace them only
under the frozen training-only rule.

## Failure, interruption, and restart rules

* A source that is not stable, nonstub, executable, or metric-bound produces
  no execution request. A partial training result remains eligible; a full
  pass is not required.
* A hash mismatch, escaped/symlinked path, missing query index, malformed grid,
  timeout, or sandbox failure produces a visible failed receipt and no
  `published` candidate.
* The worker is idempotent. Replaying an event returns the existing receipt
  when every binding matches; a changed source, challenge, or execution policy
  gets a new candidate identity.
* Temporary files are fsynced and removed after atomic publication. A crash
  cannot leave a partial file at a final hash pathname or prevent a retry.
* A worker interruption must not mark a candidate complete. The receipt keeps
  `execution_status=interrupted` and the next worker may retry from the same
  immutable escrow.
* Final task records and final checkpoints remain independent evidence. A
  carry-forward selection may use an early candidate when the frozen ranking
  chooses it, while the score layer still reports the true full denominator
  and `interim` status until coverage is complete; it never silently upgrades
  that status to an external official result.

## Required tests before implementation is promoted

1. **Stable-source ordering:** a fake stable nonstub source with partial
   training metrics is escrowed and queued before a simulated
   `validated_watch` stop; a full-pass source follows the same path.
2. **Training metrics gate:** a missing metric set, missing escrow, or escrow
   hash mismatch must execute zero test inputs and publish zero candidates;
   a valid partial metric set must not be rejected merely because it did not
   pass every training pair.
3. **Immutable source:** mutate `solver.py` after enqueue; the worker must use
   the hash-checked escrow bytes and retain the original source hash.
4. **Label-free fixture:** expose a fake solutions file and final records
   outside the fixture; assert the candidate subprocess cannot read either and
   that the fixture contains only source and test inputs.
5. **No model feedback:** spy on the continuation prompt/event stream; test
   grids, errors, scores, and candidate receipt contents must never appear in
   model-facing messages.
6. **Multi-query mapping:** use nonconsecutive explicit indices and one
   failing transform; assert ordered slots, visible `None`, exact index
   coverage, and no shape-based query-count inference.
7. **Output validation:** reject malformed, ragged, non-integer, oversized,
   and partial output containers; retain a bounded error receipt.
8. **Sandbox and timeout:** assert network isolation, read-only source,
   process-group cleanup, and no lingering child after a timeout.
9. **Terminality evidence:** simulate source enqueue before terminal and worker
   publication after terminal; assert the two preterminal fields are distinct
   and conservative. A filesystem mtime or stale local-record timestamp must
   never prove ordering.
10. **Atomic publication:** inject a failure during write or hard-link;
    assert no partial final path, then assert an identical retry succeeds.
11. **Deduplication:** replay the same source event once, change only the
   source hash once, and produce identical pixels from both; assert one
   receipt for the replay and two source-bound candidates for the distinct
   sources.
12. **Frozen selection:** feed partial-fit early candidates and a later final
    candidate to the pure selector; assert training-fit ranking, fixed
    ordinal/hash ties, complete-candidate preference, partial fallback for a
    vacant second slot, rejection of all-null/out-of-panel candidates, and two
    distinct grid sets with no query-by-query source mixing.
13. **Score/selection separation:** assert the selector output contains no
    score or correctness fields, while the host scorer retains numeric
    full-denominator top-1/top-2 values for an incomplete checkpoint.
14. **Final coexistence:** publish an early candidate, then a final candidate
    with identical grids and complete records; assert both receipts remain,
    final assembly may carry the frozen selected early candidate, and final
    reader logic never reconstructs a missing submission from records.
15. **Restart recovery:** kill the worker after execution but before receipt
   publication; assert the event is replayed and the eventual receipt records
   the actual observed times without backdating.
16. **Protocol audit:** assert no candidate worker imports solution data, no
   candidate result is placed in the OpenCode workspace, and active solver
   settings, prompts, and GPU scheduling are byte-for-byte unchanged.

## Acceptance criteria and limits

The first useful implementation is accepted only when one local receipt shows
all of the following: a stable nonstub source escrow, recorded partial or
complete training metrics, exact source/challenge hashes, host-only execution
over every explicit query index, immutable candidate publication, and a
truthful terminality classification. The dashboard may display the candidate
and numeric host-only full-denominator top-1/top-2 values immediately. The
frozen selector, rather than an oracle score, determines whether that early
candidate is carried into final output.

This design can establish that an answer was available early. It cannot by
itself establish that early execution improves competition score, because the
model may continue to revise the source and an asynchronous worker may finish
after the task terminal event. That causal comparison requires a matched run
with the early-answer policy enabled and disabled, keeping prompts, model
settings, task order, and final selection policy fixed.


## Implemented source hook (future harness only)

`run_stage` now accepts an optional `source_snapshot_sink(source_bytes, event)`.
The existing stable-source watcher invokes it before its usual training-pass
or native-mutation stopping decision. The hook therefore observes partial
sources as well as sources that pass training; it never gates observation on
a full pass. The sink must enqueue immutable evidence and return promptly.
Execution and scoring belong to a separate host worker.

Events bind the exact source SHA256/size, stage, stage-local snapshot index,
wall-clock observation time and elapsed stage time. They state only that the
stage had not returned at observation. They do not infer that a prediction
already existed, that the model was still decoding, or that publication
preceded task completion. A later task-level producer must assign the durable
task ordinal and persist the source and event before enqueueing execution.

Sink return values are discarded. Exceptions produce a host-only failed
capture entry with the error type, preserving the existing solver stopping
behavior. No sink content, error, prediction or score is fed into model
messages. The implementation is optional;
active and queued frozen bundles retain their prior evaluator snapshots.

Four new parametrized tests cover capture of partial and passing sources,
unchanged stop-on-pass behavior, ignored sink return values, and failed
publication handling. Together with native mutation and RLM integration,
23 tests passed at the hook-only milestone. Subsequent integration is described below.

## Native end-to-end publication milestone (2026-09-08 05:30 UTC)

The future code-only evaluator accepts `--early-source-queue` through the
fallback runner, with optional `--early-source-run-id` and
`--early-source-provenance`. Each task uses a copied argument namespace and a
durable task-specific producer across code/repair stages; shared concurrent
arguments are not modified. The opt-in prompt accurately permits independent
host application of saved candidates while keeping test execution out of the
agent tools. The default prompt and all active/queued frozen bundles remain
unchanged.

The independent `opencode_early_answer_consumer.py` uses a bounded worker pool,
records request attempts and terminal failures, and optionally publishes after
each completed candidate. `opencode_early_submission.py` checks completed
worker artifacts against their hashes, run identity, challenge hash, and exact
query-input projection, then applies the frozen training-fit selector. It
persists a full-panel two-attempt submission, including empty slots, plus the
selection/source evidence. Observation and durable-submission timestamps are
measured locally; source timestamps are never substituted for answer times.
Retries of the same observed state retain the original immutable checkpoint.

`score_opencode_early_submission.py` is a separate host-only process that
opens solutions only after submission selection is frozen. It scores all
tasks and queries with task-macro top-1/top-2, treating unavailable slots as
zero, and leaves the submission unchanged. These are interim
official-equivalent scores, never an external Kaggle score or evidence that
the underlying solver tasks have terminated. It also reports score points per
hour using the supplied startup-inclusive run timestamp.

The real native smoke is runnable with:

```bash
python3 -m scripts.smoke_opencode_early_submission \
  --output-root /tmp/unique-native-early-smoke \
  --opencode-bin /home/jcole75/.local/bin/opencode
```

Its fake upstream asks native OpenCode to write a provisional `solver.py`,
then holds its final response until the independent consumer publishes. The
real stable-source watcher, producer, isolated query worker and publisher all
run. There are no GPU calls or query solutions. The seeded stub is rejected;
the provisional source passes **1/2 training pairs** and still publishes its
single query prediction. The submission is durable **3.5068 seconds** after
smoke start and **0.3037 seconds before** the explicit stage-return timestamp.
Two native model requests were observed. This demonstrates ordering in a
deliberately controlled synthetic run, not a natural-task speedup.

The 38-file allowlisted archive is at
`/media/jcole75/8T/arc2026-runs/opencode_native_early_publication_smoke_20260908/`.
It preserves model request payloads, stage result, queue, worker artifacts and
checkpoints, excluding native caches/authentication stores. `SHA256.json`
binds the files; `SMOKE_RECEIPT.json` has SHA256
`30c085c4f1ecef58dc7a55c18cfff839c14ba2dc310b16aa0739f429b386a26c`.
The archived payloads retain their original absolute paths for provenance.

Publisher/selector tests passed 28 cases, publisher/scorer tests passed 10
cases, and the updated RLM integration passed 27 cases at this milestone.
These overlap and must not be added as independent test totals. Consumer and
worker audits are separate. Remaining work includes experimental deployment,
dashboard integration for this new candidate type, and matched natural-task
score-versus-time curves. No frozen reference was restarted or modified.

The subsequent combined run of the eight early-pipeline, source-hook and RLM
integration test files passed **107 tests in 5.08 seconds**. Direct-script CLI
imports were then checked for the publisher, scorer and native smoke; module
invocation remains supported. The worker's separate synthetic terminal-proof
receipt was flagged for review because a future timestamp is not an observed
terminal event. Use the actual native stage-return receipt above for the
current end-to-end ordering evidence.
