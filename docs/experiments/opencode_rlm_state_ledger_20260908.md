# Optional live REPL state inventory

Status: implemented and CPU-tested; no model experiment dispatched. The current
full120 reference and queued vision/compaction bundles are unchanged. Their
local manifests re-verified after implementation (17, 19 and 21 files).

The retained `7b3084d4` trajectory audit identified reconstruction after
compaction: the model made training-schema mistakes, rebuilt intermediate
analysis, and left the seeded solver unchanged until tool call 106 of 107.
The existing REPL already persists variables. The missing capability was a
compact way to discover that live state without printing the underlying arrays
or relying on a prose summary's recollection.

`--rlm-state-ledger` adds an explicit, default-off treatment to the single-code
RLM runner. `python3 arc_training_repl.py --state` queries the live REPL server
and refreshes `REPL_STATE.json` with:

- up to 64 variable names, types and built-in collection lengths, with an
  omitted-variable count; no variable values, custom repr or custom len calls;
- the immutable training-source hash/count loaded at server startup, dictionary
  schema and a separately labeled current in-memory train length;
- the current regular solver file's hash when at most 1 MiB; verification is
  always marked unknown, never inferred from a print statement or file name;
- the last executed cell's code hash, error type and output character count;
- a process-session identity and completed-cell count, so a restarted REPL
  cannot silently claim to retain a previous process's namespace.

Each executed cell refreshes the inventory atomically and returns its path.
Inventory requests do not execute a cell, invoke a model, or add a synthetic
cell to the journal. The initial prompt and README explain the retrieval
command. The on-disk inventory is a last observation; `--state` refreshes it.
This is mutable agent-workspace metadata, not host-side verification or score
evidence. It reads no query labels, host scores or query predictions. Query
inputs remain subject to the existing prompt-only execution boundary.

Validation: 79 focused REPL/helper/evaluator integration tests pass. The real
subprocess smoke verifies variable persistence across successful and failed
cells, no additional helper requests, solver-hash refresh, and a new empty
namespace/session after restarting the REPL. It also verifies that corrupting
the on-disk task file does not change the running namespace's source identity,
and that inventory publication failure preserves live variables while returning
an explicit metadata error. Integration checks cover flag
propagation, prompts, configuration and protected fixtures. Existing default
behavior creates no inventory file. The opt-in flag is bound into resume
identity so enabling it cannot silently reuse a control's checkpoint. Malformed
helper journal metadata now produces a visible incomplete audit stage instead
of aborting result collection or counting as a successful helper call.
This demonstrates implementation behavior,
not a token, score or runtime improvement.

For the eventual inference comparison, reuse the fixed training15 panel and
change only this flag between arms, keeping the model, hardware, context,
output allowance, helpers, seed, concurrency and startup measurement matched.
Do not add the feature to the already frozen nonthinking-compaction treatment.
Measure inventory use, repeated inspection work, first durable candidate time,
compaction and total tokens, training verification, and host-only score/time
curves. Any improvement still requires the reserved public-evaluation panels
and an actual matched L4 baseline. The cheaper-coder experiment remains ahead
of this optional follow-up in the research priority order.
