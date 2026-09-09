# Giotto implementation, recipe, and throughput audit

## Assessment

There is a concrete implementation gap between our reconstructed solver and
the optimized competition pipeline. Our model and tokenizer come from the
official Zenodo release; missing offline training or a different backbone is
not established as an explanation. The stronger findings concern attention,
repeated encoder work, a silent training-batch cap, model lifecycle, and a
confirmed snake-format defect.

This audit read the official repository at commit
`f07556f77d8ef3b9fc2390758cc946c56ce80edb`, its paper, our source, and the recorded
experiments. No GPU experiment or new Kaggle version was launched in this turn.
The previously published cleanup-only fork continues its separate validation.

**Follow-up:** that fork's smoke subsequently completed, but all 19 durable
snapshot checks failed because the guard accepted only the consensus writer's
tuple contract and rejected the normal writer's dictionary. This blocked
progressive submission replacement and task cleanup. Correct and revalidate
that storage defect before using the version as a hidden baseline; see the
[completed smoke inspection](giotto_fork_storage_fix_20260908.md#completed-smoke-inspection).
The corrected V2 subsequently passed an eight-task smoke with all 13 test
items saved and cleaned up, and was submitted as competition entry 56110487;
its hidden result is pending. See the same deployment report for receipts.

## What the original release establishes

The [paper](https://arxiv.org/html/2603.06590v1), sections 5.4–5.6 and Appendix A.4,
describes custom encoder FlashAttention supporting relative-position bias.
Its 38-task benchmark reduced online training from 1.24 h to 0.78 h; Liger
normalization reduced that to 0.75 h. The decoder retained standard attention.
The appendix enables encoder FlashAttention for TTT/scoring. The attempted
fused relative-bias implementation was slower and discarded. The report also
describes a 1.598× speculative-decoding experiment. Neither `xformers` nor
`torch.compile` is documented as the explanation for the final result.

The [public loader](https://github.com/giotto-ai/giotto-arc-agi-model/blob/f07556f77d8ef3b9fc2390758cc946c56ce80edb/src/giotto_arc_agi_model/load.py)
uses standard Hugging Face model loading. The released package is an inference
example, not the complete competition implementation: it does not include the
custom attention kernel, full TTT pipeline, or speculative decoder. Its model
metadata has the custom Flash/Triton options disabled. Merely installing
`flash-attn` cannot make stock LongT5 call the missing implementation.

Our settings disable compilation and do not select an alternative attention
backend. Ordinary autoregressive KV caching is already enabled for generation.
The inference loader can honor the compile option, but the training worker
does not accept the corresponding command-line flag. Enabling that setting
alone is therefore not a working training optimization.

## The recipe departures had experimental support

The [writeup](../RESULTS_2026_WRITEUP.md) records these completed results:

| Panel | Recipe | Top-2 | Time |
| --- | --- | --- | --- |
| Hard10 | Full FT, support cap 1 | 9/10 | 1,331 s |
| Hard10 | LoRA, support cap 1 | 9/10 | 1,547 s |
| Hard100 | Full FT, individual support cap 1 | 64/100 | 4h08m |
| Hard100 | LoRA, all TTT, one epoch | 63/100 | 5h36m |
| Hard11 paper-style | 8 epochs, 12 views × 5 beams | 0/11 | 95.2m |
| Hard11 paper-style | 20 epochs, 12 views × 5 beams | 1/11 | 191.4m |

The closest 35-epoch/18×10 Hard11 run was stopped after two tasks. It is not a
completed comparison. These panels supported the cheaper full-FT direction,
but they did not establish that the full original recipe would fail after the
runtime gaps were addressed. CodeT5 occurrence-first ranking gains also cannot
be transferred directly to LongT5.

## The 14.58 entry

Submission `55469745`, script version `342035451`, scored **14.58**. Its
description records “11 hr 50 mins + -> timeout likely.” The rendered saved
source was recovered from the authenticated historical page, rather than using
the current version-2 source.

| Setting | 14.58 version 1 | Current repaired fork |
| --- | --- | --- |
| Adaptation | LoRA, 8 epochs | Full FT, 1 epoch |
| Input cap | 6,144 tokens | 4,096 tokens |
| Requested batch / accumulation | 4 / 1 | 4 / 2 |
| Generation | 18 views × 10 beams | 40 views × 2 beams |
| TTT item cap | 48 | All generated items |
| Scoring candidate cap | 180 | All candidates |
| Traversal / support cap | Row-by-row / 1 | Row-by-row / 1 |
| Hidden final buffer | 10 minutes | 10 minutes |

Twelve hours minus ten minutes equals 11h50m: the recorded duration is
consistent with reaching the application deadline. It does not prove a Kaggle
crash, disk exhaustion, or unfinished task count. The historical visible version
was canceled during setup; its visible log stops at about 9.1 seconds and cannot
explain the scored hidden run. Historical runtime dependency metadata was not
independently recoverable from its canceled Input tab.

The later 9.58 version changed epochs, TTT item count, beam allocation, candidate
cap, and buffer together. It is not a clean speed-only experiment.

## Requested and effective training batches differ

`src/modules/config/model_configs/giotto_longt5_submission_best.py:21-27`
defaults `GIOTTO_MAX_TRAIN_BATCH_SIZE` to 2 on Kaggle. A notebook requesting
`GIOTTO_TRAIN_BATCH_SIZE=4` silently resolves to microbatch 2, without increasing
gradient accumulation to compensate. The repaired fork requests batch 4 and
accumulation 2 but does not override this cap.

A local config import under the Kaggle environment resolves batch 2 and
accumulation 2. The current fork's live log independently matches that result:
128 TTT examples produce an estimate of 32 optimizer steps, and 384 examples
produce 96. Requested batch 4 with accumulation 2 would instead produce 16 and
48. Thus the effective logical batch is 4 rather than the requested 8. This
doubles the planned update count for these examples; it does not establish a
twofold wall-time difference or a predictable score effect.

The fresh current-run evidence is saved in
`eval_out/giotto_implementation_audit_20260908/current_validation_runtime_ax.txt`.
It establishes the cap in the current code-dataset-v222 fork. The exact
historical code-dataset pin for the 14.58 run remains unverified, so this is not
proof of its effective batch or the cause of that score.

For a controlled next run, explicitly setting `GIOTTO_MAX_TRAIN_BATCH_SIZE=4`
would test the requested batch. Existing OOM recovery in
`pipeline_orchestrator.py` halves the microbatch and doubles accumulation,
preserving logical batch for that retry. This should be treated as a training
recipe change, with resolved batch and actual update counts recorded, rather
than silently folded into a runtime-only comparison. No batch setting was
changed in the running notebook during this audit.

## Repeated scoring work

`score_candidates()` creates one full prompt/target record per candidate,
symmetry, and traversal. `teacher_forced_loglikelihood_batch()` passes those
full prompts through the complete encoder-decoder model. No encoder-output
reuse occurs between candidates sharing identical prompts. Scoring defaults to
batch size 1, despite generation already using batching.

A synthetic CPU probe with 180 distinct candidate grids and D4 scoring created
**1,440 records but only eight unique prompt strings**, each repeated 180 times.
The receipt is
`eval_out/giotto_implementation_audit_20260908/scoring_encoder_repetition.json`.
This is an operation-count observation, not a measured 180× speedup. Decoding,
cross-attention, training, and other work still remain.

A safe optimization should group exact tokenized encoder inputs and masks,
compute encoder outputs once per distinct group, then batch target scoring
while preserving candidate scores and ranking. Tests must compare scores and
selected grids before a Kaggle timing run. It should not depend on matching
prompt text alone if tokenization or truncation differs.

Normal task adaptation also serializes a prepared dataset, starts a fresh
training subprocess, loads the base model, and saves task weights/adapters.
Inference then starts another subprocess and reloads the model. This Giotto
path does not use the existing resident LoRA training session. Those repeated
costs are additional optimization candidates; their contribution to total
runtime has not yet been profiled. A resident implementation must reliably
restore the original model state between tasks, including full-FT runs.

## Confirmed snake compatibility bug: fixed locally

The [official formatter](https://github.com/giotto-ai/giotto-arc-agi-model/blob/f07556f77d8ef3b9fc2390758cc946c56ce80edb/src/giotto_arc_agi_model/grid_formatter.py)
reverses both cells and row-boundary markers on alternate snake rows. Our
serializer reversed only cells, and our parser rejected an official snake
output. The old round-trip test missed this because both local functions used
the same incorrect convention.

The local fix in `src/modules/giotto.py` emits the official alternating markers.
The parser accepts those markers and earlier local fixed-marker outputs.
Independent fixtures from the upstream formatter now check compatibility.
Direct upstream/local comparisons passed for 2-, 3-, and 4-row grids, including
prompt encoding and both directions of output decoding. The full Giotto and
submission-scoring suites passed **95 tests**.

The 14.58 and 18.47 configurations use row-by-row only, so this defect does not
explain those scores. It does undermine previous negative snake experiments.
The correction is local only; the running row-only Kaggle fork is unchanged.

## Recommended order of work

1. Keep the best tested recipe fixed while measuring completed tasks/queries,
   per-stage time, actual batch sizes/update counts, candidate counts, and peak
   disk use. Explicitly record the current batch cap; test its removal as a
   separate recipe change.
2. Remove repeated encoder work from scoring, checking numerical/ranking parity.
3. Reduce per-task subprocess startup and model serialization/loading overhead
   with task-isolated adaptation in resident workers.
4. Benchmark a bias-compatible encoder attention implementation on L4, including
   gradients, padding, dtype, and scoring parity. Do not assume an attention flag
   or general compilation is sufficient.
5. Revisit the expensive paper-style adaptation and corrected snake variants
   one change at a time on a fixed broader panel.

The evidence supports a throughput investigation. It does not yet quantify how
much of the hidden-score gap any single optimization will recover.
