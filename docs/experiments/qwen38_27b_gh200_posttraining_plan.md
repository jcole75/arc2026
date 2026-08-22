# Qwen3.5-27B GH200 post-training experiments

Status: both bounded public-data SFT/LoRA pilots completed on the GH200. The
independent DRM comparison used the local RTX 3090; this experiment queue did
not launch, stop, or modify any local GPU process.

## Final execution results (2026-08-20 UTC)

The matched rank-16 and rank-32 pilots completed at:

```text
/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/runs/arc2_train_plus_eval90_sft_lora_r16_u64_recovery_20260820
/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/runs/arc2_train_plus_eval90_sft_lora_r32_u64_recovery_20260820
```

The invocation, GPU identity, script/data/model-index hashes, and
data-separation audit are saved as `PROVENANCE.txt` and
`DATA_SEPARATION_AUDIT.json`. The audit passed: the 30 holdout IDs exactly
equal the exclusion list and overlap neither the 1,000 ARC2 training tasks nor
the 90 additional train-eligible ARC2 evaluation tasks. Minute-level GPU,
speed, stage, and ETA samples are retained under
`/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/runs/gh200_monitor_20260820`.

The controlled rank ablation changed only LoRA rank/alpha from 16/32 to 32/64.
Split seed, optimizer, learning rate, augmentation views, accumulation,
64-update training dose,
generation cap, and datasets remain matched. Rank 32 reuses the frozen base
aggregate recovered from the completed predecessor evaluation. Aggregate-only
reuse is explicitly marked and disables unavailable row-level baseline
comparisons.

Rank 16 completed at 2026-08-20 10:33 UTC. On the task-disjoint development
split it produced 16/157 exact queries and 14/149 exact tasks, versus 7/157
queries and 7/150 tasks for the frozen base. It parsed 153/157 responses,
matched 130/157 output shapes, and reached 71.9390% cell accuracy. Development
generation took 8,361.4 seconds at 7.61 generated tokens/second; two queries
reached the 2,048-token cap.

On locked holdout30, rank 16 produced 0/50 exact queries and 0/30 exact tasks,
the same exact score as the frozen base. It parsed 47/50 responses, matched
39/50 output shapes, and reached 70.3375% cell accuracy. Holdout generation
took 4,238.3 seconds at 9.67 generated tokens/second, with no capped queries.
These holdout metrics are final reporting evidence only and did not change the
matched rank-32 arm. Training itself took 4,427.8 seconds for 64
optimizer updates. The adapter, complete row-level `run.json`, score reports,
provenance, and root `COMPLETE` marker are retained in the rank-16 run root.

Rank 32 completed 64 optimizer updates in 4,519.3 seconds. On task-disjoint
development it produced 20/157 exact queries and 18/149 exact tasks. It parsed
147/157 responses, matched 130/157 shapes, and reached 68.9284% cell accuracy;
generation took 9,023.4 seconds at 7.60 generated tokens/second and six queries
reached the 2,048-token cap. Relative to rank 16 it gained four exact queries
and four exact tasks, while losing 3.01 cell-accuracy points and six parsed
responses. Paired query transitions were two rank-16-only, 14 shared, and six
rank-32-only.

On locked holdout30, rank 32 also produced 0/50 exact queries and 0/30 exact
tasks. It parsed 46/50 responses, matched 38/50 shapes, and reached 66.1582%
cell accuracy. Holdout generation took 4,094.2 seconds at 9.72 generated
tokens/second. Rank 32 changed 26/50 holdout predictions relative to rank 16
without making any exact. The bounded public-data SFT improved development
exactness but did not transfer one exact output to holdout30.

Rank 32 reused only the validated aggregate frozen-base cache, selected
inference batch 2 at a 57,418.3 MiB peak, and selected training microbatch 1 at
an 84,709.6 MiB probe peak. The training probe included a zero-learning-rate
AdamW step and remained below the 98% allocation threshold. Rank 32 has
233,455,616 trainable LoRA parameters; all other dose, split, optimizer, and
evaluation settings remained matched to rank 16.

## Eight-hour campaign audit

The requested window ended at 2026-08-20 11:03:17 UTC. The independent
monitor reached its deadline and its atomic audit completed. From 03:31:05
through 11:02:25 UTC it recorded 452 one-minute samples: 442 had an active GPU
PID, all 452 had nonzero allocated memory and power, and 439 had nonzero
instantaneous utilization. Ten PID-free samples occurred during bounded model
handoffs; two transitions lasted long enough to trigger the monitor's
two-sample idle alert. The maximum telemetry gap was 61 seconds. The first 28
minutes of the requested window preceded monitor startup but belonged to the
already-running frozen-base evaluation that remained active when monitoring
began. Holdout30 separation audits for both bounded rank arms have identical
SHA-256 `8dee0aeeb316c107c1d0bf8918b954b73e15fef6b5568dbba09bb8dbf13cc5c8`.

At the deadline, rank 32 was training normally and continued after the audit;
it had passed both batch probes, held approximately 89 GiB, and had no OOM,
NaN, or traceback. The monitor and campaign audit are retained at:

```text
/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/runs/gh200_monitor_20260820/status.tsv
/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/runs/gh200_monitor_20260820/events.log
/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/runs/gh200_monitor_20260820/campaign_audit.json
```

## Runtime recovery and bounded dose

The original rank-16 run completed its frozen-base evaluation (7/157 exact dev
queries and 0/50 exact holdout30 queries) but its batch probe rejected a
successful batch-1 backward pass because 84,237 MiB exceeded the original 85%
headroom threshold. This was a conservative-threshold rejection, not a CUDA
OOM. The recovery accepts the repeatedly measured batch-1 peak under a 90%
threshold. Live telemetry after the first AdamW update reached 94,200 MiB,
revealing that the initial backward-only probe omitted lazily allocated Adam
moment tensors. Rank 16 remained stable, but the probe was corrected before
rank 32: it now performs a zero-learning-rate optimizer step and measures the
complete steady-state training allocation. The bounded single-GPU arm accepts
only a successful probe below 98% of physical VRAM.

An initial uncapped recovery then measured 30 training microbatches in 236.7
seconds (0.127 batches/s, 199.5 tokens/s), projecting 64,593.6 seconds for the
8,216-microbatch epoch. It was intentionally superseded before spending the
monitoring window without a post-training result. The active protocol caps
both rank arms at 64 optimizer updates with gradient accumulation 8, or 512
microbatches. The uncapped log and `SUPERSEDED.json` are retained at:

```text
/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/runs/arc2_train_plus_eval90_sft_lora_r16_batch1_recovery_20260820
```

The trainer records the full-epoch update count, planned microbatch count,
actual update count, loss trace, and measured runtime. It also releases
optimizer and scheduler state before post-training generation so evaluation
does not inherit training-only VRAM pressure. Beginning with the rank-32 arm,
it saves the adapter, tokenizer metadata, and an atomic
`training_checkpoint.json` immediately after training and before generation.
Thus a later evaluation interruption cannot discard a completed training arm.

## Data contract

The first arm trains on:

- `data/arc-agi-2_training_challenges.json`
- `data/arc-agi-2_training_solutions.json`
- `data/arc-agi-2_evaluation_challenges.json` and
  `data/arc-agi-2_evaluation_solutions.json`, excluding the exact holdout30
  task IDs in `data/arc2_holdout30_task_ids.json`.

The 1,000 ARC-AGI-2 training tasks are split by whole task id into train and
development sets. The non-holdout ARC2 evaluation tasks are additional train
tasks, not evaluation data. Eight dihedral views are used only for train
tasks. No ARC-AGI-2 holdout30 challenge or solution file is included in the
training source. The holdout30 source is used only after training for the
locked evaluation report.

The implementation is
[`scripts/train_qwen35_arc_text_lora.py`](../../scripts/train_qwen35_arc_text_lora.py).
It uses a standard Transformers + PEFT path: BF16 frozen base weights and a
LoRA adapter. This is deliberate because the GH200 host is ARM64 and the
current Q4 GGUF is an inference artifact, not a reliable trainable LoRA
checkpoint.

Before any scoring or optimizer step, the launcher sizes both batch paths on
the actual GH200. Inference probes the longest prompts at batch 1/2 with a
short decode; training probes the longest examples with BF16 + LoRA + backward
and uses microbatch 1. The corrected probe includes forward, backward, and a
zero-learning-rate AdamW step under a 98% allocation threshold. The
run log reports training batches, optimizer updates, tokens/sec and ETA, then
query progress, generated tokens/sec, seconds/query, exact count, and ETA. The
final generation cap is 2,048 tokens; the observed maximum holdout target is
1,802 tokens.

## Executed and proposed experiment order

1. **Completed:** BF16 LoRA/SFT pilot on the combined public ARC2 training
   pool, with
   task-disjoint dev exact-match, parse rate, and loss.
2. **Completed:** matched rank-32 capacity ablation. Compare and select on the clean,
   task-disjoint development set only; one result is not repeatability
   evidence.
3. **Not run:** add an OPSD arm. The student samples an on-policy answer while a privileged
   teacher sees the verified training output; the loss is applied to the
   student trajectory. This requires HF forward logits and is not available
   through the current llama.cpp server.
4. **Not run:** consider generalized token-policy RL only after exact verifier rewards,
   token log-probability capture, and a task-disjoint validation gate are in
   place. The existing generalized RL/dOPSD code is for the DRM diffusion
   model, not a drop-in objective for this autoregressive Qwen checkpoint.

## Acceptance criteria

Report exact task and query rates separately from cell accuracy. The post-run
reporter also records parse rate, shape accuracy, generated-token throughput,
per-query token-cap incidence, and per-stage runtime. The holdout30 score is a
final evaluation of each frozen
arm, not a tuning signal. Do not promote a later adapter based on holdout30;
use the task-disjoint public ARC2 dev split for selection. Treat one arm as a
pilot result, not evidence of repeatability.
