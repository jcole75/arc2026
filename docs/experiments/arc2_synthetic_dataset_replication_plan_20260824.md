# ARC-AGI-2 synthetic dataset replication plan — 2026-08-24

## What the public releases actually establish

The `v1` suffix in NVIDIA's `Nemotron-SFT-ARC-AGI-v1` and
`Nemotron-RL-ARC-AGI-v1` is a dataset version, not an indication that the rows
come only from ARC-AGI-1.  NVIDIA's data cards explicitly identify ARC-AGI-2,
NVARC Augmented Puzzles, and the community ARC dataset collection as seed
sources.  The RL validation split contains the deduplicated ARC-AGI-1 and
ARC-AGI-2 evaluation sets, and their task IDs are blacklisted from the 10,000
training problems.

This means an "ARC-AGI-2 equivalent" is not a new conceptual format.  The
replication problem is to produce more clean ARC-2-style puzzles and successful
teacher trajectories while keeping evaluation tasks and semantic variants out
of training.

## Recovered NVARC generation pipeline

The public NVARC repository was pinned locally at commit
`846d0198efa752534594e321fc3289fc0a06c657` under
`/media/jcole75/8T/arc2026-research/NVARC`.  Its paper, prompts, and scripts
describe this executable sequence:

1. Collect natural-language solution descriptions from H-ARC and BARC.
2. Normalize each described puzzle into five sections: rule summary, input
   generation, solution steps, key insight, and puzzle concepts.
3. Mix two summaries, using one as the base and the other as a compositional
   complication.
4. Ask a code model for an input-grid generator plus unit tests.
5. Retain programs that generate at least 30 unique valid grids, all passing
   their tests.
6. Ask for multiple output-transform programs conditioned on the summary and
   input generator.
7. Execute every proposed transform over the same generated inputs.
8. Retain a puzzle only when independent programs agree: the released filter
   defaults require majority at least 8 for at least 12 pairs and at least four
   program IDs that agree across all retained inputs.
9. Reject constant, duplicated, invalid, or non-diverse input/output sets.
10. Create 5–7-pair chat samples and apply one task-consistent D4 transform,
    one color permutation, and pair-order shuffling.

NVARC reports 126,901 accepted input programs, 103,253 consensus-filtered
puzzles, about 30 pairs per puzzle, and 3,255,481 augmented training samples.
Their ARC-AGI-2 training-only component is 609 unique puzzles × 256
augmentations = 155,904 samples; evaluation-derived summaries were also used in
the historical `NVARC full` corpus and must not be copied into a clean current
holdout protocol.

## Reproducible baseline being materialized

The public `arc2_training` subset of `sorokin/nvarc-augmented-puzzles` is being
downloaded and converted on the 8T disk with the repository's existing
streaming converter:

```bash
.venv/bin/python scripts/build_nvarc_pretraining.py \
  --download-via-kaggle \
  --kaggle-dataset sorokin/nvarc-augmented-puzzles \
  --raw-cache-root /media/jcole75/8T/arc2026-datasets/nvarc/augmented_raw \
  --output-dir /media/jcole75/8T/arc2026-datasets/nvarc/arc2_training_nvarc_chat \
  --subsets arc2_training \
  --prompt-format nvarc_chat \
  --holdout-mode last \
  --compression gzip
```

The source Arrow shard is 300,320,304 bytes.  This is an augmentation baseline,
not novel puzzle generation.  It is useful for a matched control because it
isolates the value of more views/orderings of ARC-2 training puzzles from the
value of genuinely new concepts.

## Proposed novel-puzzle pilot

Run a bounded pilot before scaling:

| Stage | Pilot size | Gate |
| --- | ---: | --- |
| ARC-2 training seed summaries | 50 seed tasks × 2 teachers | Required five-section schema; no evaluation IDs |
| Compositional summary mixing | 200 mixed summaries | Human-readable, uses both concepts, ≤30×30 constraints |
| Input programs | 4 attempts per summary | ≥30 unique grids; all unit tests pass; valid colors/shapes |
| Output programs | 20 attempts per accepted input program | Deterministic sandbox; no I/O/network; bounded runtime |
| Consensus | all 30 grids | majority ≥8 per grid; ≥4 program IDs agree globally; ≥12 retained pairs |
| Canonical dedupe | every accepted puzzle | no literal, pair-level D4/color, or task-level canonical overlap with holdouts or earlier corpus |
| Packaging | 24 variants per novel puzzle | 5–7 pairs, fixed per-sample D4/color mapping, shuffled pair order, full lineage |

The teacher comparison should use Qwen3.6-35B-A3B and Nemotron Lightning only
as generators; the generated programs, not teacher prose, define the labels.
Consensus and execution are the oracle.  For each row retain teacher/model
revision, prompt SHA-256, source summary IDs, input/output program SHA-256,
sandbox result, consensus counts, augmentation parameters, and canonical task
hash.

## Executed overnight micro-pilot

The first 20 ARC-2 training tasks were summarized by both teachers.  Qwen
produced 19/20 schema-valid summaries and Lightning 14/20.  The executable
same-concept gate accepted 4/20 Qwen-summary/Qwen-program tasks (120 pairs) and
2/20 Qwen-summary/Lightning-program tasks (60 pairs).  This isolates summary
quality from code-generation quality better than prose review alone.

Four compositions of the four accepted Qwen summaries were then evaluated
without original-demo labels.  Under the released NVARC thresholds—majority
at least 8, at least 12 accepted inputs, and at least four globally consistent
programs—3/4 mixes passed and produced 77 raw pairs.  Exact plus joint-D4/color
audits found no pair collision with all 4,308 ARC-2 training pairs, the 144
fixed holdout-30 pairs, or the 180 accepted same-concept pairs.  One mixed
puzzle nevertheless contained 10 internally canonical-equivalent pairs;
canonical packaging removed them and retained 67 unique candidates.

The pilot therefore validates the executable path but does not meet the
promotion threshold of 100 canonical-unique *puzzles*.  Its output is a small
candidate-pair corpus, not a production dataset.  The failed mix had only five
runnable output programs from 12 attempts, motivating a matched 20-program
follow-up before changing consensus thresholds.

That follow-up was executed across all six unordered pairs of the four
surviving summaries.  With 20 output-program attempts, 5/6 compositions passed
and retained 150 raw pairs.  Canonical packaging removed 44 within-batch
D4/color duplicates and retained 106 uniques.  Five canonical hashes had
already appeared only in the 12-program mixed pilot, so the follow-up adds 101
canonical candidates relative to the entire earlier reference set.  There
were zero collisions with ARC-2 training, the fixed holdout-30, or the 180
same-concept generated pairs.  This supports keeping the public 20-program
budget; it does not relax the requirement for 100 unique *puzzles* or a
task-disjoint downstream generalization gain.

A cross-teacher repeat then held the six Qwen mixed summaries fixed and used
Lightning for all program proposals at the same 4-input/20-output budget.  It
accepted 6/6 concepts and 180 raw pairs from 8/24 valid input programs and
104/120 runnable, demonstration-consistent output programs.  The raw yield was
more redundant: 96 internal D4/color duplicates left 84 canonical uniques.
Ten of those canonical hashes already existed in the Qwen mixed families,
leaving 74 incremental candidates.  There were no exact collisions with any
prior family and no exact or canonical collisions with ARC-2 training or the
fixed holdout-30.  This supports teacher ensembles for diversity, but also
shows why canonical-unique yield rather than accepted-concept count must drive
promotion.

Artifacts:

- `/media/jcole75/8T/arc2026-runs/sdg_programs_20260824/qwen36_mix4_aggregate_20260824.json`
- `/media/jcole75/8T/arc2026-datasets/sdg/qwen36_mix4_20260824/pairs.canonical_unique.jsonl`
- `docs/experiments/qwen36_sdg_mix4_package_manifest_20260824.json`
- `docs/experiments/qwen36_sdg_mix4_training_sameconcept_collision_audit_20260824.json`
- `/media/jcole75/8T/arc2026-runs/sdg_programs_20260824/qwen36_mix20_all6_aggregate_20260824.json`
- `/media/jcole75/8T/arc2026-datasets/sdg/qwen36_mix20_all6_20260824/pairs.canonical_unique.jsonl`
- `docs/experiments/qwen36_sdg_mix20_all6_package_manifest_20260824.json`
- `docs/experiments/qwen36_sdg_mix20_all6_training_sameconcept_mix12_collision_audit_20260824.json`
- `docs/experiments/qwen36_sdg_mix20_all6_holdout30_collision_audit_20260824.json`
- `/media/jcole75/8T/arc2026-datasets/sdg/qwen36_mix20_all6_20260824/qwen_nvarc_chat_demo2.jsonl.gz`
- `docs/experiments/qwen36_sdg_mix20_all6_qwen_chat_manifest_20260824.json`
- `/media/jcole75/8T/arc2026-datasets/sdg/qwen36_mix20_all6_20260824/qwen_nvarc_chat_demo2_aug24.jsonl.gz`
- `docs/experiments/qwen36_sdg_mix20_all6_qwen_chat_aug24_manifest_20260824.json`
- `/media/jcole75/8T/arc2026-runs/sdg_programs_20260824/nemotron35_from_qwen_mix20_all6/nemotron35_from_qwen_mix20_all6_aggregate_20260824.json`
- `/media/jcole75/8T/arc2026-datasets/sdg/nemotron35_from_qwen_mix20_all6_20260824/pairs.canonical_unique.jsonl`
- `docs/experiments/nemotron35_from_qwen_mix20_all6_package_manifest_20260824.json`
- `docs/experiments/nemotron35_from_qwen_mix20_all6_holdout30_collision_audit_20260824.json`
- `docs/experiments/nemotron35_from_qwen_mix20_all6_training_prior_sdg_collision_audit_20260824.json`
- `/media/jcole75/8T/arc2026-datasets/sdg/nemotron35_from_qwen_mix20_all6_20260824/qwen_nvarc_chat_demo2_aug24.jsonl.gz`
- `docs/experiments/nemotron35_from_qwen_mix20_all6_qwen_chat_aug24_manifest_20260824.json`

The Qwen-generated package contains a deterministic 105-row demo-two chat
shard and a 2,520-row version with 24 joint puzzle-level D4/color transforms;
the Lightning-program package contains 82 and 1,968 rows respectively.  Each
target uses only demonstrations from the same generated program.  Sources with
fewer than three canonical pairs are excluded.  The augmented shards have
equal representation of all eight views, but remain augmentation over the
same 105/82 targets rather than an increase in canonical puzzle count.

## Matched downstream SFT check

A teacher-source ablation was launched on GH1 only after a one-row
Transformers/PEFT continuation preflight successfully loaded all 256 retained
LoRA tensors, took a finite optimizer step, and verified finite trainable
weights.  Both arms independently start from the same known-good
Qwen3.5-4B public-augmentation adapter and use:

- 512 reservoir-sampled rows from the corresponding 24-view shard;
- rank-16 / alpha-32 LoRA, assistant-only loss, batch size one;
- a 2,048-token ceiling, `5e-6` cosine learning rate, and seed `20260824`;
- the same fixed first-three holdout evaluation after training.

Qwen-program rows run first, followed by Lightning-program rows.  This is a
small training-feasibility and teacher-source comparison, not RL and not a
claim that 512 augmented rows can establish generalization.  The reproducible
driver is `scripts/run_gh200_qwen35_sdg_teacher_ablation_20260824.sh`; retained
artifacts are under shared NFS at
`overnight_20260823/runs/qwen35_4b_sft_gh200/sdg_teacher_ablation_512_20260824`.

The Qwen-program arm completed 512 steps / 325,638 tokens and scored 0/5
exact, 3/5 shape matches, and 0.748936 mean dense on the fixed first three.
The unchanged starting adapter was also 0/5 exact but had 4/5 shape matches
and 0.764585 dense, so this arm regressed by 0.015649 dense and is not
promotable.  The matched Lightning-program arm ran independently from the same
starting adapter.  It completed 512 steps / 298,866 tokens and scored
0/5 exact, 5/5 shape matches, and 0.754182 dense.  This was 0.005247 denser
than the Qwen-program arm but still 0.010403 below the starting adapter, so it
is not promotable either.  A second matched Qwen/Lightning pair at `1e-6` was
then queued behind it.  Those arms also started independently from the unchanged
public-augmentation adapter; this distinguishes a teacher-data effect from a
too-large continuation learning rate without compounding either regressed
arm.

The `1e-6` Qwen-program arm completed 512 steps / 325,638 tokens and scored
0/5 exact, 4/5 shape matches, and 0.753824 dense.  That recovered 0.004888
dense and one shape match relative to its `5e-6` counterpart, but remained
0.010761 below the unchanged start with no exact solve.  The matched low-rate
Lightning arm ran from that same unchanged start and completed 512 steps /
298,866 tokens.  It scored 0/5 exact, 4/5 shape matches, and 0.752766 dense:
0.001417 worse than its `5e-6` counterpart and 0.011819 below the start.  None
of the four arms beats the starting adapter or produces an exact solve, so the
current 101/74-canonical-puzzle synthetic shards do not pass the promotion
gate.

## Leakage controls

1. Seed only from ARC-AGI-2 training tasks and public non-evaluation sources.
2. Maintain an ID blacklist containing all official ARC-AGI-1/2 evaluation IDs
   and the fixed local holdout-30 IDs.
3. Hash exact serialized tasks and individual solved pairs.
4. Canonicalize under joint D4 and black-preserving color relabeling; reject
   pair and whole-task collisions.
5. Keep a coarse semantic signature index (pair counts, input/output shape
   multisets, palette cardinality) to route suspicious near matches to deeper
   checks.
6. Quarantine any puzzle derived from an evaluation description, even when its
   grids differ.
7. Split by generator-program lineage before augmentation so variants of one
   program cannot cross train/validation.
8. Score the final corpus against the holdout only after materialization; never
   use holdout results to select individual generated puzzles.

## Decision gates

The augmentation baseline and novel-puzzle corpus answer different questions
and should remain separate arms.  Promote the novel pipeline only if it yields
at least 100 canonical-unique puzzles with no holdout collisions, high
cross-program agreement, and a held-out exact improvement over the
augmentation-only baseline under the same model, steps, and TTT budget.
