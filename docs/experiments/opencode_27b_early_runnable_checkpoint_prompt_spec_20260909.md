# 27B early runnable-hypothesis checkpoint prompt spec

This is a preparation-only, label-safe prompt ablation. It targets the delay
between a model having a concrete transformation hypothesis and leaving a
runnable `solver.py`. It does not change a solver, queue, GPU run, model
budget, verifier, or scorer.

## Evidence for the treatment

The immutable completed-task audit covered seven task groups. Its embedded
records receipt is
`844428fc9a7dda98d039a106d71173bf05c05bf89cfcd5c6127b8d449aab3360` and its
audit file is
`/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_autonomous_random15_20260908/ROOT_EARLY_ARTIFACT_AUDIT_20260909.json`.
No query answers, host solutions, or scores were read. Every first observed
source change in this completed selection passed the training verifier, but it
arrived at 0.997604–0.999736 of the task elapsed time:

| task | elapsed seconds | first observed source change | tool calls | output tokens |
| --- | ---: | ---: | ---: | ---: |
| `4c7dc4dd` | 1,956.03 | 1,954.503 | 27 | 111,633 |
| `8e5c0c38` | 3,124.34 | 3,123.515 | 34 | 184,470 |
| `981571dc` | 2,662.58 | 2,661.339 | 55 | 154,908 |

The same pattern appears in all seven audit rows. The current mutable
`records.json` later contains additional source-written tasks, while
`16b78196` remains a source-missing record; those later and unfinished rows are
not used to extend the timing claim. The audit is therefore evidence for a
delivery prompt, not a profile of the unfinished tail. The watcher may also
miss edits between snapshots, so the follow-up must use the existing immutable
source capture rather than infer timing from final records alone.

The current treatment contract says to implement and save an artifact, but it
does not require a checkpoint before extended analysis. The proposed change is
to make that first checkpoint explicit:

> As soon as you have a concrete transformation hypothesis, implement it in
> `solver.py` and check it with `python3 tests.py`. Use the training-pair
> feedback to refine the hypothesis and keep `solver.py` updated as you work.

This encourages an executable checkpoint without ordering the model to guess
before it has a hypothesis or imposing a time, token, or tool-count ceiling.
The training verifier uses only the supplied training pairs. Normal prediction
on query inputs remains allowed; query outputs remain host-only.


## Frozen comparison

Register two fresh run IDs from the current immutable plan
`/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_autonomous_random15_20260908/bundle/PLAN.json`
(SHA-256
`64b1c9681d3120de0b9766be9de7bb2430575901ed9294eac9107e18a76dab89`):

- **Control:** the existing `opencode-autonomous-artifact-contract-v1` only.
- **Treatment:** that same contract plus the exact addendum above, bound by a
  new prompt/schema hash.

Both arms must bind the same challenge SHA
`d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0`, task
IDs, seed `20260910`, Qwen3.8-27B NVFP4 model, Qwen nonthinking-compaction
policy `qwen27_nonthinking_matched`, concurrency 15, root context 65,536,
root output 32,768, server context 262,144, and no task timeout. Use the same
immutable source snapshot, sandbox, source-capture queue/callback, training
verifier, and host observer. Do not combine native REPL, helper-budget,
state-ledger, vision, pseudocode, or token/step-cap treatments.

The two arms need separate output roots and receipts, with the prompt hash and
treatment identity included in resume, task, and queue provenance. Keep the
full uncapped stage and existing training-pass stop policy. A source snapshot
may be captured while training fails, but only the host verifier can mark a
candidate usable; no source or score is fed back to the model or scheduler.

## Measurements and decision rule

Record, per task and arm, the first stable source-capture time and sequence,
first verifier start/pass, durable candidate publication time, final training
pass, source snapshot count, tool calls, and provider token lower bounds. The
primary outcome is official score points available by 1,050.266 seconds and
startup-inclusive completion time, with first runnable-source timing as a
mechanism diagnostic. Preserve matched training-pass and protocol-clean coverage. Host-side public scoring updates immutable prediction checkpoints during the
run so official top-1/top-2 versus startup-inclusive wall time can be measured.
Those scores are never returned to the solver or used for within-run task
selection, candidate selection or scheduling. This random15 panel has already
informed research choices; disclose that reuse and require confirmation on the
separate untouched panel before promotion.

The treatment is not a quality or speed claim unless a new frozen run shows
the delivery improvement without a final training/protocol regression. The
completed-only audit remains historical evidence; it does not authorize exposing
query labels or host-side score feedback to generation at any point.


## Implementation boundary

Implemented as opt-in `--early-runnable-hypothesis`, requiring
`--autonomous-artifact-contract`, with matching plan field
`early_runnable_hypothesis`. The safe additive instruction path preserves the
provider system prompt. Resume/task provenance binds the treatment schema,
addendum hash and full effective contract hash. The default remains off.

Root reviewed configuration staging, resume settings and driver propagation;
49 targeted tests passed with `PYTHONPATH=scripts:.`. No frozen bundle, remote
controller or queued run was modified. A newly frozen matched pair still needs
preparation and dispatch; this is implemented, not running.

- Addendum SHA256: `1422f22a1f4ba54a45f7179045b242ed8f1d11066ae24d516db8c3cbd5556919`.
- Effective contract SHA256: `19acbb64d189a868500fe7df00916188e370ccce492a9d69bcc1d5566bc61233`.

## Dispatched comparison

Root reviewed and queued the fresh control and treatment on September 9.
They derive from the corrected metadata-v3 native control source, with native
continuation disabled in both; this supersedes the original proposed source
ancestry above. Only the early-hypothesis flag differs in normalized generation
argv. Input files and frozen source files are identical between the two arms.

Control `opencode_rlm_27b_early_hypothesis_control_random15_20260909` is controller
PID 471054, waiting for the existing native-continuation treatment. Treatment
`opencode_rlm_27b_early_hypothesis_random15_20260909` is PID 471074, waiting for
the new control. Root verified both live controllers, their QUEUED markers,
absence of STARTED markers, source image/mount/command identity, and all frozen
manifest entries. The existing execution chain was not reordered.

The seed reaches generation through `ARC_OPENCODE_SAMPLING_SEED=20260910`, not a
fallback CLI flag or model-server seed argument. Query outputs are absent from
both bundles. Host observers are registered for both arms.

The frozen single-arm driver uses its existing training-pass watcher and
per-task prediction checkpoints. It does not enable the separate
`early_source_capture` queue/consumer pipeline, so the richer source-publication
measurements proposed above must not be claimed unless the actual artifacts
provide them. The primary score-versus-time comparison remains available from
immutable host score checkpoints.

Receipts are in
`/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_early_hypothesis_pair_20260909/`:
`ROOT_PREPARATION_REVIEW.json` and `ROOT_DISPATCH_RECEIPTS.json`. Current state is
queued, not running and not a performance result. The later working-tree
temporary-path guidance is excluded from both frozen arms.
