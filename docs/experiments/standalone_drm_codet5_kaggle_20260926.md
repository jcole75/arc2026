# Standalone DRM W1280/W2048 + CodeT5-large Kaggle notebook

Status: private version 2 COMPLETE. All three model cohorts passed the
eight-task/eight-output wiring smoke with independently verified artifacts.
No quality score or full-budget validation; monitoring paused.

Notebook: https://www.kaggle.com/code/jcole75/drm1280-2048-codet5-standalone

Source: `standalone/drm_codet5/`; generated artifact:
`standalone/drm_codet5/drm_codet5_ensemble.ipynb` (20 cells, 202,788 bytes).
Every custom module is inline as readable Python. No repository checkout,
external solution-code dataset, or archive extraction is required. The three
attached datasets contain model assets only. The remote pull verified private,
offline, machine_shape NvidiaL4 and notebook accelerator nvidiaL4 (L4x4),
exact attachments, and source equivalence through the repository push wrapper.

## Recipe and evidence

Full settings are visible in the notebook Settings cell. W1280 ordinary 1.6M
uses group30, 3,500 updates, logical batch32 (microbatch8/GA4), warmup500,
EMA .999 and AIRV128. W2048 ordinary 1.8M uses the same adaptation budgets
and AIRV32, with the source anchored elastic TTT depth schedule. W1280 stays
at C4; both infer at C4 and detach halt loss from the backbone. Both retain
aug300 plus fresh online augmentation. CodeT5-large uses group30, 11,250 TTT
items, one epoch, microbatch1/GA16, and 3,000 inference prompts at batch8,
with two beams. All three models are enabled; model ranks choose two guesses.

The visible smoke is at most eight tasks, eight DRM updates/AIRV2, and CodeT5
64 TTT/32 inference items, with a 30-minute runtime budget. The actual task
count depends on the visible competition file. Hidden reruns use full budgets
and all test inputs. The smoke checks wiring, not quality. No competition
submission or public publication was performed.

The historical 10/50 ensemble is a saved two-model replay only. This extraction
changes physical batching and RNG/view generation, and its three-model fusion
has no measured quality result. The Kaggle CodeT5 checkpoint also differs from
the failed local holdout30 checkpoint; both hashes are documented in README.

## Validation before upload

The integrated CPU suite passed 64 of 65 checks initially; the remaining failure
was a missing optional JIT decorator in the reference-function test harness.
After stripping decorators from the extracted pure function, the affected data
and configuration/runtime suite passed all 36 tests. Thus every one of the 65
checks passed across these invocations. No local GPU workload was launched.

Checks include strict loading of real W1280/W2048 weights; native-versus-port
training loss and nonzero-head gradients, including both halt-backprop modes;
elastic depth behavior; all 16 inference boundaries; W2048 edit-prior forward
and gradients in FP32/BF16; ARC encoding, augmentation and native prediction
cropping; native CodeT5 prompt/focal loss and actual tiny-T5 batched generation;
label isolation, hidden/full budgets, deadline cleanup, and candidate coverage.
Notebook schema, Python syntax, and embedded source hashes also passed.

The checkpoint-compatible port preserves support conditioning, persistent
scratch state, ACT loss, native inference remasking, and halt scores. Invalid
views are dropped; fallbacks are explicitly counted. Workers fail if CUDA is
unavailable and never silently lower requested batches or run training on CPU.
Only predictions and small reports are saved, avoiding intermediate checkpoint
accumulation. Future GPU runtime validation remains required.

## Follow-up

Heartbeat `watch-standalone-drm-codet5-kaggle-smoke` checks every 15 minutes,
staying quiet while queued/healthy. It will preserve versioned output, verify
all model cohorts and actual predictions, repair routine packaging/runtime
failures within the same small smoke, and pause after completion. It must not
submit, publish, launch full-budget work, or restart the crashed local run.

The local CodeT5 run remains failed/paused after Xid79 at 35/704 updates.
See `codet5_large_holdout30_11250_3000_20260925.md` for evidence and the repaired
error-classification/CPU-fallback bug. The cause of the initial GPU bus loss is
not established by those software repairs.

## Version 1 result and version 2 repair (18:44 UTC)

Version 1 ended ERROR because CodeT5 failed before TTT. Both DRM cohorts
completed their exact eight updates at microbatch8/GA4, zero warmup, AIRV2,
and produced valid candidates for all eight tasks/eight outputs. The merged
submission has no fallback grids. Host inspection independently verified the
challenge-only jobs, candidate grids/counts, and metadata against the requested
settings; all three checkpoint hashes match. Runtime was 82.15 seconds overall.
W1280 TTT/AIRV took 25.11/11.12 seconds, peak allocated GPU memory 5.42 GiB;
W2048 took 46.28/25.76 seconds, peak 12.60 GiB. These are small wiring results,
not quality scores or evidence for full-budget throughput.

Kaggle used torch 2.10.0+cu128, transformers 5.0.0, tokenizers 0.22.2, and
numpy 2.0.2. Transformers T5Config changed the serialized untied-head setting
to true. The preflight raw-JSON check passed correctly, but the engine rejected
the mutated parsed config. This reproduced locally under Transformers 5.5.0.
The fix validates the serialized false flag, explicitly restores it before
model construction, and keeps decoder-output scaling disabled as required by
the original untied model. Post-load distinct-head checks remain enabled.

All 13 focused CodeT5 CPU tests pass, including a real tiny .bin round trip
with exact shared/head weights and forward logits, plus rejecting tied or
missing serialized flags. Version 2 retains every model and the same batches,
smoke task limit, and step/item budgets. Original outputs are preserved at
`/home/jcole75/arc2026-local-runs/standalone_drm_codet5_kaggle_20260926/v1`.
The heartbeat continues to watch the replacement smoke. CodeT5 GPU validation
is still outstanding; there is no competition score.

Version 2 push verified private/offline L4x4 and the same three model-only
attachments, with exact remote source equivalence. Notebook: 203,999 bytes.

## Version 2 verified complete (September 26, 19:29 UTC)

All three cohorts completed successfully, each producing valid candidates for
8/8 queries. Both DRM models performed exactly 8 optimizer updates at m8/GA4,
logical batch32, warmup0 and AIRV2. CodeT5 retained and trained all 64 items
in exactly 4 updates at m1/GA16, then processed all 32 inference prompts at
batch8. No filtered items, interrupted training, worker errors, unstarted
jobs, input-grid fallbacks, or copied siblings occurred. The saved submission
was reproduced from the saved candidates and configured fusion rule.

| Engine | TTT seconds | AIRV seconds | Peak allocated GiB |
|---|---:|---:|---:|
| DRM W1280 | 23.80 | 11.41 | 5.42 |
| DRM W2048 | 46.26 | 25.83 | 12.60 |
| CodeT5-large | Combined worker: 78.33 | Included at left | 12.85 |

Concurrent scheduler runtime was 83.16 seconds. The notebook's last log event
was at 164.86 seconds including initialization and output conversion, excluding
queue time. DRM AIRV throughput was 1.40 views/s (W1280) and 0.62 views/s
(W2048); these tiny-view timings are not full-budget throughput estimates.

Fresh remote metadata confirms private/offline L4x4 and only the three expected
weight datasets. The executed source files match the remote notebook source
hashes. All checkpoint hashes and challenge hashes match, four devices were
visible, and every job explicitly has query_labels_available=false with only
test inputs. No solutions were read during host verification and no exact or
pixel accuracy score was computed.

Artifacts: `/home/jcole75/arc2026-local-runs/standalone_drm_codet5_kaggle_20260926/v2`.
Independent verification receipt: `v2/host_verification.json`. Version 1 remains
preserved separately. The heartbeat is paused after this successful check.
The next validation gate is full-budget runtime and quality evaluation, not an
automatic competition submission. The local crashed 3090 job remains stopped.
