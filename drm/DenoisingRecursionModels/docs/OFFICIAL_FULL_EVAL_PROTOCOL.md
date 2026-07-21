# Official DRM Full ARC Evaluation Protocol

This note pins the evaluation protocol to the DRM paper and official repository at upstream commit
`e65d15dc41551b4bf9ae3365c7ec20842c8f06e2`. It distinguishes the paper-reported procedure from
the corrected, refactored GitHub implementation that should be used with this repository's current
checkpoints.

Primary sources:

- DRM paper: <https://arxiv.org/abs/2604.18839>, especially Section 4.6 and Appendix E.
- Official DRM repository: <https://github.com/wwwwwwwwz/DenoisingRecursionModels/tree/e65d15dc41551b4bf9ae3365c7ec20842c8f06e2>
- Official TRM repository whose ARC protocol DRM follows: <https://github.com/SamsungSAILMontreal/TinyRecursiveModels/tree/c01103738605ba39d1430519b1ee0c62f4c707f8>

## What "full evaluation" means

The paper protocol is not a short, embedding-only adaptation. It consists of:

1. Load the pretrained model into a target ARC dataset whose training split contains the available
   demonstration pairs and whose test split contains untouched query pairs.
2. If the puzzle-embedding table shape changes, initialize **every target embedding row** to the mean
   of the complete pretrained embedding table. The upstream code includes the blank row in this mean.
3. Jointly fine-tune the model trunk and puzzle embeddings for 300,000 dataset epochs. This is one
   transductive run over the target suite, not one independently reset model per task.
4. Every 10,000 epochs, evaluate all test-time augmented views with the EMA model and save that
   snapshot. This produces 30 evaluation snapshots.
5. Inverse-transform predictions, pool identical grids across every view and every snapshot, rank by
   vote count with mean predicted `q` as the tie-breaker, and return the two highest-ranked distinct
   grids. The reported metric is top-2 exact match (`pass@2` in this codebase).

The official repository already implements step 5 in `evaluate_checkpoint_ensemble.py`. It loads a
chronological checkpoint list while reusing the same `ARC` evaluator, whose default
`aggregated_voting=True` preserves the candidate pool between snapshots. It does not run the
preceding 300,000-epoch fine-tune for the user.

## Paper hyperparameters

Use the architecture that exactly matches the pretrained checkpoint. For the adaptation stage, the
paper specifies:

| Setting | Value |
|---|---:|
| Dataset epochs | 300,000 |
| Evaluation interval | 10,000 epochs |
| Global batch size | 768 |
| Trunk learning rate | `1e-4` |
| Puzzle-embedding learning rate | `1e-2` |
| LR warm-up | 2,000 optimizer steps |
| LR annealing | none (`lr_min_ratio=1.0`) |
| Weight decay | `0.1` |
| EMA | enabled, rate `0.999` in the repository config |
| Fine-tuned parameters | trunk and puzzle embeddings (`freeze_weights=False`) |
| Seed | training `0`; dataset construction `42` |

Repository defaults additionally set `beta1=0.9`, `beta2=0.95`, and
`puzzle_emb_weight_decay=0.1`. The 14M paper architecture uses two layers, hidden size 768, 12 heads,
six gradient cycles, `H_cycles=3`, and 16 DRM inference steps. A custom width-1024 checkpoint must
retain its own matching architecture instead of switching to `drm_14m`.

Conceptually, the adaptation overrides are:

```text
epochs=300000
eval_interval=10000
checkpoint_every_eval=True
global_batch_size=768
lr=1e-4
puzzle_emb_lr=1e-2
lr_warmup_steps=2000
lr_min_ratio=1.0
weight_decay=0.1
puzzle_emb_weight_decay=0.1
beta1=0.9
beta2=0.95
ema=True
ema_rate=0.999
freeze_weights=False
seed=0
eval_trajectory_mode=off
```

In this codebase, an "epoch" is one sampled augmentation per ARC task group, not one optimizer
step. Checkpoint filenames contain optimizer steps, so snapshots produced every 10,000 epochs will
not generally be named `step_10000`, `step_20000`, and so on.

## Official augmentation and AIRV semantics

The dataset builder defaults to `num_aug=1000`, keeps the unaugmented puzzle, and then attempts to
add 1,000 unique variants. Therefore the code produces at most **1,001 views per task**, despite the
paper referring to 1,000 augmentations. Symmetric or low-colour tasks may have fewer unique views.

For each augmented identifier, the code:

- keeps colour 0 (black) fixed and permutes colours 1 through 9;
- chooses one of the eight D4 rotations/reflections;
- gives every transformed variant a distinct learned puzzle embedding;
- applies random translation only to training examples, with one demonstration pair per variant left
  untranslated; and
- does not translate test/query views.

At evaluation, the ARC evaluator crops at EOS, reverses the D4 transform and colour permutation,
groups exact output-grid hashes for each original query, and accumulates `[vote_count, mean_q]`.
Candidates are sorted lexicographically by those values, so count is primary and mean
`sigmoid(q_halt_logits)` breaks ties. Default reported ranks are 1, 2, 5, 10, 100, and 1,000; the
submission contains the top two distinct grids.

For DRM decoding, current upstream code starts from a fully masked output and performs 16
generate-and-remask steps. Confidence-based masking is disabled; remasking is uniform random.
Current refactored evaluation uses seed `training_seed + checkpoint_step + rank * 100003`, making a
given checkpoint/rank reproducible.

## Full ARC2 scale

The official included ARC2 public evaluation set has 120 tasks, 358 support pairs, and 172 query
pairs. At the maximum 1,001 views, one snapshot generates up to:

```text
172 queries * 1,001 views = 172,172 candidate occurrences
```

Thirty snapshots generate up to 5,165,160 candidate occurrences, or 82,642,560 candidate-step
forward examples at 16 DRM denoising steps. Duplicate-augmentation rejection can reduce this.

Using the official README dataset build (`training2`, `evaluation2`, and `concept`), the resulting
training split contains 1,280 task groups and 5,573 available pairs. The trainer's step estimate is:

```text
floor(300,000 epochs * 5,573 examples / 768) = 2,176,953 optimizer steps
```

For another scale reference, the official TRM README reports about three days on four H100s for its
100,000-epoch ARC run. The DRM paper itself gives neither GPU type nor wall-clock runtime for its
300,000-epoch adaptation. On the local RTX 3090, an exact width-1024 16-step batch of 64 views took
27.80 seconds eager (2.30 trajectories/s) and 19.36 seconds after compilation (3.31
trajectories/s). At the latter rate, this 149,725-query holdout30+hard100 suite is about 12.6 hours
per snapshot before evaluator overhead; the public ARC2 maximum of 172,172 queries is about 14.5
hours. Thirty snapshots are therefore roughly 18 local GPU-days of inference alone, before the
fine-tune. These remain order-of-magnitude estimates because thermal state, compiler cache, and
duplicate-view shortfalls change realized runtime.

## Paper versus released-code deviations

Use the current refactored GitHub path for new checkpoints and label its results as the **GitHub
protocol**, rather than claiming bit-exact reproduction of Table 1.

- The paper says 1,000 augmentations; the builder's default is original plus up to 1,000 variants.
- The paper describes translation for each augmentation; code translates only training pairs and
  leaves query views untranslated.
- The paper describes uniformly sampled/sorted inference timesteps and cosine remasking. Released
  code uses a fixed quadratic 16-step sequence and applies the raw `t / 1000` value as the remask
  fraction.
- Appendix E lists AdamW and CE. Released code uses `AdamATan2` for ordinary model parameters,
  sparse sign-SGD for puzzle embeddings, and stablemax cross-entropy plus the Q-head loss.
- The paper's 14M table says 12 heads. The legacy `trm_drm` config says 8; current `drm_14m`
  correctly says 12.
- The README identifies `legacy/` as the paper experiment path. Upstream commit `9b96078` later
  fixed missing scaling of intermediate label embeddings during DRM inference and says this gives a
  few-percent improvement. Current checkpoints should use that corrected refactored path.
- Legacy evaluation inherits the process RNG stream. Current refactored evaluation explicitly seeds
  each checkpoint as described above.

## Running the snapshot vote

`finetune_checkpoint.py` provides the fresh-stage adaptation wrapper missing upstream. It ignores
the source optimizer/step, maintains EMA, and writes atomic model-only snapshots at completed
10,000-epoch boundaries without mutating the live training weights. After it has produced the EMA
snapshots, pass all checkpoint files in chronological order to the upstream ensemble entry point:

```bash
python evaluate_checkpoint_ensemble.py \
  --config-name <matching-full-eval-config> \
  --checkpoint-list <step-a> <step-b> ... <step-final> \
  --output-dir <results-dir>
```

The last reported metrics and submission contain the cumulative vote over all supplied snapshots.
Running each checkpoint in a separate process does **not** preserve the candidate accumulator.
The new adaptation snapshots intentionally contain model weights only, so they are safe evaluator
artifacts but are not exact optimizer/RNG resume points for an interrupted 300,000-epoch run.

The official GitHub repository contains no published weight artifact, GitHub release, or linked model
card. A full local run therefore needs a checkpoint copied from the project's own training host.
