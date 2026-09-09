# Early answer worker audit

**Date:** 2026-09-08
**Scope:** `scripts/opencode_early_answer_worker.py`, its queue adapter, and the
label-safe candidate contract. No live GPU or evaluator run was changed.

The end-to-end worker path now has these publication and retry guarantees:

* The queue consumer revalidates the producer request, complete marker, source
  escrow, sanitized task fixture, and all hashes before execution. The test
  fixture contains `input` only; training `output` values are used only to
  recompute training metrics in the worker.
* Training metrics are cached under a request/source/task/policy binding. An
  advisory host lock closes the concurrent cache-miss race. A simulated
  interruption after metric publication was retried without executing the
  training pair again; only the two test inputs ran on the retry.
* Publication is ordered as durable candidate hard-link, receipt, `COMPLETE`
  marker, and completed-request index. `candidate_published_unix` is taken
  after the candidate hard-link/fsync, and the marker has its own later
  `published_unix`; neither timestamp is backdated from source observation.
  A terminal timestamp supplied to the worker must be an already observed past
  event; future deadlines are rejected. Such a timestamp therefore records a
  postterminal worker result. A terminal event that occurs after publication
  must be written as a separate immutable lifecycle annotation, without
  rewriting the candidate receipt. Without either event, the ordering remains
  `unknown`.
* Lost completed-request index files are recovered from the candidate, receipt,
  and marker without rerunning the solver. A receipt/marker interruption is
  also repaired without rewriting the immutable receipt timings. A crash
  before any receipt exists can still require test-query replay; the training
  cache prevents the more expensive training replay.
* Worker candidates parse directly under
  `scripts/opencode_early_candidate_selection.py`. The generated candidate has
  the exact closed schema, explicit test indices, and null slots for failed
  queries. The selector remains a pure label-safe ranker; its caller must
  authenticate candidate files against their receipt and marker before adding
  them to the selection pool.
* A solver cannot promote a printed result marker. The driver uses a per-query
  nonce, rejects nonzero exits and unsupported statuses, and now rejects
  multiple valid nonce markers. A synthetic solver that read the nonce and
  printed a forged marker from `atexit` was rejected.
* The sandbox remains networkless and capability-dropped, uses a fresh fixture
  per query, read-only source/input mounts, bounded file capture, CPU/address
  space/file/no-file limits, and one-thread NumPy/SciPy environment settings.
  The numeric smoke passed with the real installed NumPy/SciPy stack.

New failure receipts carry a closed `failure_kind` taxonomy. An invalid or
stub solver, solver exception, timeout, input mutation, or invalid output is
`candidate_rejection` and is the only kind the queue consumer may treat as an
expected candidate miss. Sandbox startup/unavailability and partial execution
with a sandbox error are `infrastructure_error`; source, queue, provenance,
policy, and immutable-artifact hash failures are `integrity_error`. Any
untyped or unfamiliar failure is explicitly `unknown_error` and remains a
permanent failure. Existing receipts without this field are preserved and are
also fail-closed by the consumer. A corrupt completed artifact is surfaced as
an integrity failure rather than silently replayed.
Training-only recomputation applies the same guard before writing its cache:
any `sandbox_error` rejects the request as `infrastructure_error`, and an
unfamiliar training status is fail-closed. A host problem therefore cannot be
converted into zero training fit followed by acceptance of a successful test
candidate.

The earlier synthetic proof at
[`PROOF.json`](../../eval_out/opencode_early_answer_worker_terminal_proof_20260908_v2/PROOF.json)
is **superseded**: its “later terminal” was created with `time.time() + 30`,
so it was a deadline rather than an observed lifecycle event. The immutable
artifact is retained for audit history and must not be used as preterminal
evidence; its supersession is recorded in the adjacent `SUPERSEDED.json`.
The generated candidate was accepted by the candidate selector parser. The
valid upstream-to-worker preterminal smoke is the native run archived by the
root task at `/tmp/opencode-native-early-smoke-20260908-v1/SMOKE_RECEIPT.json`.

Validation completed after the final changes:

* `ruff check scripts/opencode_early_answer_worker.py tests/test_opencode_early_answer_worker.py`
* `python3 -m py_compile` on the worker and focused tests
* 59 focused early-pipeline tests passed
* CLI pure-Python smoke passed
* CLI NumPy/SciPy smoke passed
