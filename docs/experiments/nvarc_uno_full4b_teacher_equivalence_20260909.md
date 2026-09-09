# Full 4B NVARC teacher-equivalence gate

The original prepared root is:

`/media/jcole75/8T/arc2026-runs/nvarc_uno_full4b_teacher_equivalence_aa4ec2a5_20260909`

That first GPU attempt is preserved as a failed diagnostic.  It loaded the
model but stopped before the Uno comparison because the direct harness gave a
2600-token prompt 16 block-table columns while the frozen workspace exposed
15 columns (`max_model_len=3640`).  This was a harness admission error, not a
teacher or adapter result.  The corrected fresh root is:

`/media/jcole75/8T/arc2026-runs/nvarc_uno_full4b_teacher_equivalence_aa4ec2a5_20260909_r2`

It consumes the completed train-only TTT export at:

`/media/jcole75/8T/arc2026-runs/nvarc_uno_teacher_export_aa4ec2a5_20260909_shortipc/adapter`

The gate uses three fixed prompts built from task `aa4ec2a5` support pairs and
the held-out input.  No held-out/query output is copied or read.  It validates
the frozen Uno source manifest and adapter receipt before launch, then compares:

1. BF16 HF base against Uno base prefill logits;
2. a BF16 additive HF teacher against Uno with the authentic teacher adapter;
3. greedy teacher completions up to 1024 tokens;
4. an FP32-adapter HF control, with its difference from the BF16-cast reference
   recorded separately.

The export is FP32, while the Uno loader casts adapter matrices to the model’s
BF16 activation dtype.  Therefore BF16-cast HF arithmetic is the equality
reference.  The FP32 control is a precision diagnostic and is not silently
treated as the Uno implementation.

HF references and Uno runners are loaded sequentially to fit a 24 GB 3090.
The direct sequence helper now reserves exactly
`ceil((prompt_tokens + max_new_tokens + 4) / 256)` pages and asserts that this
does not exceed the frozen workspace capacity.  After each HF phase, the
CPU-only logits/tokens are written atomically to `HF_PHASE_RECEIPT.json`,
The built-in cache binding includes model configuration, adapter hashes, prompt names and token lengths, EOS, and cap; it does not bind exact token contents or model weight bytes. Reuse requires the additional `ROOT_REFERENCE_PROVENANCE.json` exact-token, model and reference-code checks. Length equality alone is insufficient.
The run uses eager FA2, one sequence, a bounded KV cache, and no proposal
adapter or throughput measurement.  A completion that reaches the 1024-token
cap is recorded as a prefix diagnostic and cannot pass the full-sequence gate.

CPU validation passes with:

```bash
/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python \
  scripts/run_nvarc_uno_full4b_teacher_equivalence_20260909.py \
  --validate-only \
  --prepared-root /media/jcole75/8T/arc2026-runs/nvarc_uno_full4b_teacher_equivalence_aa4ec2a5_20260909_r2
```

Root owns the GPU launch; the exact command is in `LAUNCH_COMMAND.txt`.


## Retry 2 completed comparison

The worker finished on 2026-09-09 at 07:18:05 UTC after 328.4 seconds. It exited 2 because the frozen numerical gate failed, not because inference crashed. All 252 expected teacher projection slices loaded.

| Support context | Prompt tokens | Base logit max error | Teacher BF16 logit max error | Full sequence vs both references |
|---|---:|---:|---:|---|
| Pairs 0 and 1 | 2600 | 0.125 | 0.125 | 598 tokens, exact, EOS |
| Pair 0 | 1954 | 0.125 | 0.125 | 598 tokens, exact, EOS |
| Pair 1 | 1250 | 0.250 | 0.125 | 598 tokens, exact, EOS |

The frozen absolute tolerance is 0.05 and remains unchanged. Both base and adapted prefill checks failed it. The adapted complete sequences matched the BF16-cast and FP32-adapter HF controls. Teacher effects were 3.75–4.4375 in maximum absolute logit difference, so this was not a zero-adapter test.

This is narrow transfer evidence: three context variants from one task, the same held-out input, no proposal adapter, and no ARC score or speed measurement. HF uses additive hooks, not the actual Unsloth inference path. Next isolate attention/backend and accumulation differences before broader teacher/proposal testing. Root independently checked the full token arrays and persisted `ROOT_RESULT_REVIEW.json` with result and HF-reference hashes.


### Next numerical hypothesis from implementation review

The frozen Uno `RMSNorm.add_rms_forward` converts both residual branches to FP32, sums them, saves a BF16 copy as residual, and normalizes the still-unrounded FP32 sum. Installed HF Qwen3 first adds residual branches in BF16 and then its RMSNorm upcasts the rounded result. These are different finite-precision computations even before a teacher adapter is loaded. A next prefill-only diagnostic will compare original Uno against a variant that rounds the residual sum before normalization, alongside HF attention-backend controls. This is a source-derived hypothesis, not yet a measured explanation. The archived gate and production source remain unchanged.
