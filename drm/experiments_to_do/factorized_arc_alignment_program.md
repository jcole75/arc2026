# Factorized Workspace ARC Alignment and Transfer

**Registration date:** 2026-08-10  
**Authorization:** conditional branch authorized by the user's `Go`  
**Eligibility:** synthetic gate passed 3/3 seeds before this registration  
**Status:** completed; transfer gate failed (1/3 seeds), so RL and retuning stopped  

## Question

Can adapter-only alignment connect a frozen, synthetically pretrained
factorized typed workspace to the support-conditioned ARC DRM without harming
the existing no-write trajectory?

## Frozen inputs

- generator checkpoint: seed-42 A2 at
  `results/active_token_router_local_20260809_v2/pilot/seed42/active_token/step_250`;
- synthetic workspaces: seeds 52, 53, and 54 from
  `results/factorized_typed_workspace_20260810_v1`;
- alignment dataset: `data/arc1_easy_disjoint20_aug4`;
- evaluation dataset: `data/arc1_smallest20_aug4`; and
- evaluation seed: 4242.

The alignment cohort contains 20 ARC-AGI-1 training tasks selected without
query solutions and explicitly excludes the original smallest20, smallest20b,
and smallest20c cohorts. The original smallest20 cohort is evaluation-only in
this stage. Task-ID disjointness must be checked before training.

## Adapter architecture

Replace only the old coupled active-token workspace in the A2 checkpoint with
an ARC wrapper around each frozen synthetic workspace. The wrapper keeps the
synthetic opcode policy, position keys/queries, categorical value classifier,
equality operator, and value decoder frozen. Trainable adapters map:

- DRM cell latents to the 64-dimensional synthetic position channel;
- DRM cell latents plus the support-conditioned task vector to the
  64-dimensional value channel;
- the task vector to synthetic control, source-position, and target-position
  interfaces; and
- the synthetic 64-dimensional write residual back to the DRM's 256 channels.

The output adapter is zero initialized. The packed active-token state retains
the frozen 128-dimensional control and eight categorical value logits. All A2
generator, macro-router, support-encoder, and synthetic-core parameters remain
frozen. Only parameter names containing `alignment_` may receive gradients.

## Frozen alignment run

For synthetic seeds 52, 53, and 54:

- adapter-training seeds: 6052, 6053, 6054 respectively;
- optimizer steps: 250;
- global batch size: 8;
- optimizer and learning rate: inherited Adam-atan2 at 0.0003 from A2;
- EMA rate: 0.99 for the short adapter screen;
- gradient clipping and DRM diffusion schedule: inherited unchanged;
- alignment data only: `arc1_easy_disjoint20_aug4`; and
- trainable substring: exactly `alignment_`.

A five-step seed-52 smoke may test strict checkpoint conversion, selective
trainability, finite gradients, and output artifacts. It cannot change the
full settings.

## Evaluation arms

Evaluate every final EMA adapter checkpoint on the complete original
`arc1_smallest20_aug4` cohort with seed 4242:

1. learned aligned factorized workspace;
2. the same checkpoint with every active-token opcode forced to `HALT`;
3. the previously frozen original A2 result, reported descriptively.

The primary paired comparison is learned aligned candidate minus its own
all-HALT control. Save aggregate and per-task LM loss and cell accuracy, opcode
load/write rate, and residual RMS. Positive cell delta and negative LM-loss
delta favor the learned candidate.

## Promotion and stop rule

A synthetic seed transfers successfully only if all conditions hold:

1. candidate LM loss is no greater than its all-HALT control;
2. candidate cell accuracy is no lower than its all-HALT control;
3. residual RMS is greater than `1e-8`;
4. write rate is greater than zero and less than 0.95; and
5. the adapter checkpoint contains no changed non-`alignment_` tensors except
   the preregistered replacement of the old workspace by the frozen synthetic
   core.

The transfer program is promising only if at least two of three synthetic
seeds pass the complete conjunction. Otherwise stop before reinforcement
learning, full-model fine-tuning, or any retuning on the evaluation cohort.
Exact solves and confidence intervals are descriptive at this screen size and
cannot rescue failed smooth-metric conditions.

## Execution record

All three 250-step adapter runs completed on the local GPU. Task-ID validation
found zero overlap between the 20-task alignment cohort and the 20-task
evaluation cohort. Each checkpoint exposed only `alignment_` parameters to the
optimizer, and the post-run tensor audit verified exact equality for every
frozen A2 and synthetic-core tensor.

| Synthetic seed | Candidate LM | HALT LM | Candidate cell | HALT cell | Write rate | Residual RMS | Gate |
|---:|---:|---:|---:|---:|---:|---:|---|
| 52 | 1.946074 | 1.942444 | 0.626281 | 0.627891 | 0.03125 | 0.00026007 | fail |
| 53 | 1.940191 | 1.942444 | 0.628726 | 0.627891 | 0.33875 | 0.00213827 | PASS |
| 54 | 1.960427 | 1.942444 | 0.622058 | 0.627891 | 0.15625 | 0.00290277 | fail |

Only seed 53 improved both primary smooth metrics. The 1/3 outcome failed the
2/3 promotion rule; no reinforcement learning, full-model fine-tuning, or
evaluation-cohort retuning was performed. The six evaluation arms were replayed
once with unchanged checkpoints, seed, and cohort solely to persist the
per-example outputs omitted by the original evaluation configuration. Their
aggregate values were identical to the registered evaluations.

## Reproducibility

The orchestration runner created an immutable manifest before training,
including resolved task IDs, arguments, and SHA-256 hashes of both datasets,
the A2 checkpoint, all three synthetic checkpoints, the adapter code, relevant
model/config files, and this protocol. Existing outputs may be reused only when
the manifest matches.
