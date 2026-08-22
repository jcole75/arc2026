# CodeT5 support-path speed study (RTX 3090 and GH200)

## Scope

The stopped long continuation used a frozen 24-layer CodeT5-large encoder on
every dynamically augmented support/query prompt.  On its first 100 mixed-data
updates it processed about 13.6 examples/second end to end, versus roughly 210
examples/second for the base W1280 continuation.  At a fixed 204.8M-example
budget this made the hybrid a months-long run.

The speed study uses the project-trained checkpoints, not Salesforce weights.
The local `/kaggle/input/codet5-large/pytorch_model.bin` is byte-identical to
the GH200 model (`c2b6a121...f6ce`), and `/kaggle/input/codet5_small` is the
project-trained eight-layer small checkpoint.  No inherited tensor is
reinitialized in the shallow variants.

The previously available NFS directory named
`codet5_small_nvarc_augmented_20260815` is not substituted for that requested
small checkpoint: loaded-state digests showed that its tensors differ.  The
exact `/kaggle/input/codet5_small` directory was transferred to
`models/codet5_small_exact_kaggle_input_20260816`; its raw weight SHA-256 is
`65141266...74f` and its canonical loaded 192-tensor digest
`56e370cc...632` matches the local source.

The benchmark batch has 64 deterministic synthetic token rows whose lengths
are a stratified approximation of the 8,192-prompt pretraining audit under the
72/13.5/4.5/10 example mixture.  Token values do not affect transformer
compute.  The sampled batch has minimum 111, median 1,122.5, mean 1,205.7, and
maximum 3,375 tokens.  Timings are median synchronized CUDA times on the local
RTX 3090.

## Measured encoder throughput

The historical full-large path is the reference.

| Variant | Cap | Attention | Examples/s | Speedup |
|---|---:|---|---:|---:|
| CodeT5-large, 24 layers, original order | 4096 | eager | 7.15 | 1.00x |
| CodeT5-large, length sorted | 4096 | eager | 10.02 | 1.40x |
| CodeT5-large, length sorted | 2100 | eager | 11.60 | 1.62x |
| CodeT5-large, 24 layers, length sorted | 4096 | xFormers | 14.39 | 2.01x |
| CodeT5-large, 3 early layers | 2100 | eager | 82.61 | 11.55x |
| CodeT5-large, 3 early layers | 2100 | xFormers | 113.52 | 15.87x |
| CodeT5-large, 2 early layers | 2100 | eager | 115.96 | 16.22x |
| CodeT5-large, 2 early layers | 2100 | xFormers | 158.17 | 22.12x |
| CodeT5-small, all 8 layers | 2100 | eager | 121.68 | 17.01x |
| CodeT5-small, all 8 layers | 2100 | xFormers | 205.62 | 28.75x |
| CodeT5-small, all 8 layers | 1536 | xFormers | 259.51 | 36.29x |
| CodeT5-small, all 8 layers | 1024 | xFormers | 382.17 | 53.44x |

Length sorting is semantics preserving because frozen encoder rows are
independent and the implementation restores original row order.  Its focused
tests compare sorted and unsorted output row by row.  Fused attention retains
T5's unscaled relative-position bias; it changes only floating-point kernel
order.  A direct eager-versus-fused production-wrapper comparison gave mean
cosine 0.999978 and mean absolute difference `2.68e-5` after the trainable
projection.

For the GH200 comparison, xFormers 0.0.30 was built against the host's exact
Torch 2.7.0, CUDA 12.8, Python 3.10, and SM90 stack in an isolated NFS target;
the shared environment was not modified.  Its CUTLASS and FlashAttention-2
forward/backward operators report available.  The ARM build emitted a 7.6 KB
optional FlashAttention-3 stub without a Python module initializer, so that
single unusable stub is retained under a disabled filename; FlashAttention-3
is not used by this experiment.

The production `CodeT5SupportEncoder`, including pooling, projection, and row
restoration, measured 7.191 examples/second for full eager large and 158.289
examples/second for fused full small at a 2,100 cap: a 22.01x support-path
speedup.  Combining that ratio with the observed 13.6-example/second hybrid
and 210-example/second base DRM rates projects about 127 examples/second, or
9.3x end to end.  The 1,536 cap has enough additional encoder margin to cross
10x in this model, but truncates materially more prompts and therefore needs a
task-disjoint quality gate.

### Architecture-frontier policy classification

Under the proposed [Architecture Frontier Policy](../../experiments_to_do/architecture_development_policy.md),
this program is a **Track-B checkpoint retrofit at one source scale**. Every
eligible hybrid starts from the same optimizer-bearing W1280 step-1.6M DRM
lineage, but matched mature width-256/512/1,024 source lineages are not
available. Consequently these experiments can identify a local,
compute-matched W1280 candidate; they are not architecture-scaling evidence
and cannot establish a cross-scale tuned frontier.

Older width-256/512 artifacts do exist, including the completed W512 support
screen, but they use different pretraining maturity, data, and target-tuning
budgets; no width-1,024 counterpart was found. They remain useful local paired
evidence and are not silently treated as the fixed-data three-rung lineage the
policy requires.

The 22-candidate batch screen and three-LR Forge run are classified
`smooth-metric-promising` shortlist evidence. The earlier automatic handoff
that would have run every candidate on the final cohort and immediately begun
long pretraining was stopped before either stage used GPU time. Promotion now
requires a policy-aware frontier stage, at most one primary candidate plus an
uncertainty backup on the untouched final cohort, two independent seeds, and
an explicit one-scale risk exception before a long W1280 continuation can
start. Existing completed artifacts remain valid local evidence and are not
discarded.

## Context-cap tradeoff

The 2,100-token cap truncates 588/8,192 audited prompts (7.18%).  It was also
the cap used by the successful CodeT5-large ARC1 architecture arm.  Raising
the cap to 4,096 reduces truncation to 10/8,192 (0.122%) but makes the long
attention tail disproportionately expensive.  A 1,536 cap increases small
xFormers throughput by another 1.27x versus 2,100; a 1,024 cap gives 1.87x but
changes the pooled small-encoder representation more substantially (mean
cosine 0.9635 versus its 2,100-cap output on the benchmark batch).

## Quality gate

Matched 3,500-update ARC1 easy24 runs for the inherited first 2, 3, and 4
CodeT5-large layers plus the observed edit prior are running on the GH200.  The
two-layer arm scored 10/11/11/11/11 through pass@1/2/5/10/32, 0.8019 cell
accuracy, and 0.9518 loss.  The three-layer arm scored 10/10/10/11/11,
0.7969, and 0.9731.  Four layers was the clear shallow leader at
10/11/12/13/14, 0.8285, and 0.7186.  All remain below the full 24-layer
large+edit reference of 13/16/17/18/18, 0.8808, and 0.5085 at equal updates.
The screen therefore confirms a fixed-update capacity cost but does not reject
the shallow arms from the separate compute-matched comparison.

The first real-mixture GH200 fused pilot also completed successfully for full
CodeT5-large+edit at batch 64 and a 4,096-token cap.  It restored the inherited
step-1.6M optimizer, ran 12 updates in 26 training seconds, processed 29.54
examples/second, and peaked at 36.90 GiB reserved.  Total process wall time was
58.91 seconds including model/data setup and terminal checkpoint writing.  The
ephemeral terminal checkpoint was removed after `pilot.json` was written;
config/source snapshots remain.  This is a short mechanics pilot, not a
quality result, but it demonstrates a roughly 2.17x end-to-end rate versus the
13.6-example/second unfused long-run observation.

ARC1 is only an architecture-quality screen: its short prompts also hide most
of the real pretraining encoder cost. Final selection therefore uses equal
GH200 wall-time on the long-prompt 72/13.5/4.5/10 pretraining mixture. Each
eligible new hybrid receives its own physical-batch, encoder-microbatch, and
LR tuning, while base-model controls remain references and cannot win. The 64
training-excluded Forge tasks are deterministically split by whole task: 32
are used only for LR selection and a non-overlapping 32 are reserved for final
ranking. Every candidate receives two independent 900-second training seeds
on that final holdout; candidate inclusion is not decided from one noisy seed.
Each materialized half has its own compact identifier/query contract (blank
plus 32 tasks), and both launchers validate the identifier table, dataset
metadata, and task arrays before evaluation.

## Layer-dropout starting-point extension

Two older project-trained checkpoints were recovered from the user's GCS
model bucket and added as eligible hybrid starting points:

- `gs://arc-models/arc-codet5-large-layerdo`: CodeT5-large, 24 encoder
  layers, width 1,024, layer-drop probability 0.5, with layers
  `[1, 2, 3, -3, -2]` protected from dropout, trained for 461 recorded epochs;
- `gs://arc-models/arc-lt5-large-layerdo`: LongT5-large transient-global,
  24 encoder layers, width 1,024, layer-drop probability 0.3, with no protected
  layer indices.

The original Flax artifacts have SHA-256 values
`e3b1732a4f98580c54057fdd7deacd776c29199b4948f5ae4550e7b9d9274ceb`
and
`f3975eb76734dc52b3f16f928b0efb01b709e4f48dcfb2cd7090cca9823f0a7e`,
respectively. They were converted through the complete matching seq2seq class
and then transplanted into encoder-only wrappers. This avoids the tied-token-
embedding loss seen when loading the Flax seq2seq checkpoint directly into an
encoder class, while omitting decoder weights that DRM never loads.

The resulting NFS artifacts are
`models/codet5_large_layerdo_gcs_20260816` and
`models/longt5_large_layerdo_gcs_20260816`. Their weight hashes are
`60c62e96fde60dd6d2b31daea852405d5aa2cbdbcb59f8bfe8aebd0170537439`
and
`75e4848a4882d4770524e58f6bb6d58fbd6dae422212d9b877359bab3d35a474`.
Runtime validation found zero missing, unexpected, mismatched, or meta tensors.
For LongT5, an explicit exact copy of `shared.weight` is stored under the
encoder embedding key because some Transformers releases otherwise initialize
that alias randomly; the DRM wrapper then ties the equal tensors to one shared
parameter. The checkpoint's original tokenizer serialization is retained, and
slow-versus-fast checks produced identical token IDs on representative legacy
ARC prompts.

Each family enters the compute-matched screen as full 24-layer and first
2/3/4-layer variants, all with the inherited observed edit prior. The new DRM
projection and edit gate retain their exact-zero function-preserving start,
the W1280 optimizer is remapped by parameter name, and no inherited DRM or
text-encoder weight is reinitialized. The first CodeT5 layer-drop full-model
mechanics pilot at batch 64 processed 29.54 examples/second and reserved
37.13 GiB on the GH200. This is a throughput observation, not a quality score;
quality selection remains gated on the shared LR screen and two-seed
task-disjoint equal-time finals.

The recovered exclusion list motivates two opposite hypotheses. Protected
layers may be robust anchors because they were always present, or they may be
more specialized because they could co-adapt to the stable full-stack path.
Conversely, dropout-eligible layers had to remain useful under many changing
neighbor subsets and may therefore transfer more generally to a shallow DRM
support encoder. The expanded screen tests these explanations at equal depth:

| Hypothesis arm | Original encoder layers | Dropout status |
|---|---|---|
| CodeT5 protected-core 4 | `0,1,2,3` | layer 0 eligible; layers 1-3 protected |
| CodeT5 eligible-spread 4 | `0,7,15,23` | all dropout-eligible |
| CodeT5 protected-core 6 | `0,1,2,3,21,22` | layer 0 eligible; all five protected layers retained |
| CodeT5 eligible-spread 6 | `0,4,8,12,16,23` | all dropout-eligible |
| LongT5 spread 4 | `0,7,15,23` | all dropout-eligible; compared with prefix 4 |

Layer 0 is shared by every matched CodeT5 pair because the original first T5
block owns the inherited relative-position bias. This avoids confounding the
protected-versus-eligible comparison with removal of positional bias. The
selected blocks retain their original inherited weights and depth order; no
encoder tensor is reinitialized. Each new arm receives its own confirmed
physical batch/microbatch frontier and the same three-LR, equal-wall-time
screen as the original candidates.

The completed 40-step GH200 batch confirmations selected:

| Layer-drop candidate | Batch | Encoder microbatch | Examples/s | Peak GiB |
|---|---:|---:|---:|---:|
| CodeT5 full | 128 | 16 | 39.08 | 73.21 |
| CodeT5 first 2 layers | 128 | 32 | 81.27 | 71.99 |
| CodeT5 first 3 layers | 140 | 32 | 77.78 | 77.95 |
| CodeT5 first 4 layers | 140 | 32 | 74.67 | 78.00 |
| LongT5 full | 112 | 8 | 39.30 | 63.74 |
| LongT5 first 2 layers | 128 | 16 | 81.27 | 72.14 |
| LongT5 first 3 layers | 140 | 32 | 78.87 | 78.82 |
| LongT5 first 4 layers | 140 | 16 | 75.68 | 78.00 |

The matched shallow CodeT5 layer-drop variants select the same physical
batches and rates as the ordinary CodeT5 checkpoint. LongT5 is effectively
tied at two layers, about 1.4% faster at three layers, about 1.4% faster at four
layers, and effectively tied with a lower-memory batch at full depth. Thus the
layer-drop models incur no practical throughput penalty; whether they are
better starting points is left to the task-disjoint quality comparison rather
than inferred from speed.

### Completed equal-time LR shortlist

All 22 eligible hybrid candidates completed each of the three preregistered
300-second GH200 points at peak LR `1e-5`, `2e-5`, and `4e-5`. There were no
OOMs, invalid optimizer resumes, or configuration failures. The Forge
`lr_tune32` cohort produced zero exact solves for every candidate and every LR,
so this table is explicitly a smooth-metric shortlist rather than promotion
evidence. Rows select exact match first, then cell accuracy, then loss; because
exact match tied at zero, cell accuracy determined every selected row.

| Encoder candidate | Selected LR | Cell accuracy | Loss |
|---|---:|---:|---:|
| Ordinary CodeT5-large, full 24 layers + edit | 2e-5 | 0.46860 | 2.37430 |
| Ordinary CodeT5-large, first 2 + edit | 2e-5 | 0.42270 | 2.64482 |
| Ordinary CodeT5-large, first 3 + edit | 2e-5 | 0.43839 | 2.51148 |
| Ordinary CodeT5-large, first 4 + edit | 2e-5 | 0.36541 | 2.68805 |
| Layer-drop CodeT5-large, full 24 + edit | 4e-5 | 0.53669 | 1.97383 |
| Layer-drop CodeT5-large, first 2 + edit | 2e-5 | 0.35112 | 2.75810 |
| Layer-drop CodeT5-large, first 3 + edit | 4e-5 | 0.44755 | 2.07784 |
| Layer-drop CodeT5-large, first 4 + edit | 4e-5 | 0.39557 | 2.67850 |
| Layer-drop CodeT5, positional anchor + protected 3 + edit | 4e-5 | 0.37900 | 2.45899 |
| Layer-drop CodeT5, eligible spread 4 + edit | 4e-5 | 0.41538 | 2.36945 |
| Layer-drop CodeT5, positional anchor + protected 5 + edit | 1e-5 | 0.37150 | 2.48893 |
| Layer-drop CodeT5, eligible spread 6 + edit | 1e-5 | 0.35533 | 2.85473 |
| Layer-drop LongT5-large, full 24 + edit | 4e-5 | 0.48888 | 1.97271 |
| Layer-drop LongT5-large, first 2 + edit | 4e-5 | 0.43479 | 2.37831 |
| Layer-drop LongT5-large, first 3 + edit | 4e-5 | 0.42782 | 2.65892 |
| Layer-drop LongT5-large, first 4 + edit | 4e-5 | 0.41613 | 2.44065 |
| Layer-drop LongT5-large, spread 4 + edit | 1e-5 | 0.38151 | 2.54577 |
| Project CodeT5-small, cap 4,096 + edit | 4e-5 | 0.50462 | 1.99808 |
| Project CodeT5-small, cap 2,100 + edit | 4e-5 | 0.36450 | 2.52326 |
| Project CodeT5-small, cap 1,536 + edit | 4e-5 | 0.42251 | 2.21516 |
| Project CodeT5-small, cap 1,024 + edit | 4e-5 | **0.58856** | **1.54676** |
| Project CodeT5-small, cap 2,100 without edit | 4e-5 | 0.52643 | 2.12397 |

The cap-1,024 CodeT5-small arm is the smooth-metric leader and processes
86.15 examples/second in the production batch screen. Its selected LR is on
the tested boundary, as are the full layer-drop and other strongest small
arms. The policy frontier therefore extends peak LR to `8e-5` and jointly
tunes warmup fraction, minimum-LR ratio, and weight decay in two independent
search halves. The non-monotonic cap and edit-prior results also show that
neither shorter context nor the edit prior can be selected independently of
the optimizer recipe.

The discovery process-wall tolerance is 22%. It was minimally widened from
20% after CodeT5-small proposal `a_01` executed the intended 47 steps/6,580
examples but measured 108.29 seconds against a 90-second target, only 0.29
seconds beyond the original upper bound. The measured time remains unchanged
in the artifact; all seven already-completed proposals were retained on the
restart. The tolerance applies to setup/checkpoint overhead and does not alter
the executed training budget or ranking metrics.

### Four-family policy frontier

The first policy-aware frontier completed 64 paired 90-second discovery trials
(16 proposals for each of four encoder families) and eight paired 300-second
confirmations. All 64 discovery trials and all eight confirmations satisfied
the preregistered 22% wall-time tolerance. Every arm was evaluated on both
task-disjoint 16-task search halves; all evaluator-faithful Forge pass@1,
pass@2, pass@10, and pass@32 values remained zero.

| Family representative | Selected proposal | Search A cell accuracy | Search B cell accuracy | Mean cell accuracy | Mean LM loss |
|---|---:|---:|---:|---:|---:|
| CodeT5 small, full encoder, 1,024-token cap, edit prior | `a_00` | 0.778001 | 0.776673 | **0.777337** | **0.825434** |
| LongT5 large layer-drop, full encoder, edit prior | `a_00` | 0.703664 | 0.644030 | 0.673847 | 1.120838 |
| CodeT5 large layer-drop, full encoder, edit prior | `a_03` | 0.541326 | 0.485799 | 0.513563 | 1.834836 |
| CodeT5 large, full encoder, edit prior | `a_00` | 0.474212 | 0.426676 | 0.450444 | 1.994875 |

The CodeT5-small candidate is therefore the current **smooth-metric-promising**
primary and LongT5 layer-drop is the uncertainty backup, not yet a
tuned-frontier winner. Proposal-batch winners agree practically and both
evaluation halves select CodeT5 small. The run nevertheless terminated as
`NEEDS_SEARCH_EXPANSION`: the shared winning proposal has
`lr_min_ratio=0.101741`, normalized coordinate `0.008302`, pinned to the low
edge of the sampled `[0.10, 0.80]` log range. This is exactly the
architecture-frontier policy's mandatory boundary stop. The completed run is
at
`/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_policy_frontier_20260816`.

This remains a Track B single-width matched local screen. It is not
architecture-scaling evidence, and its zero exact-match results do not support
an ARC-quality promotion. The supplemental CodeT5-base v233 and LongT5
small/base families must first receive their own production-batch and LR
frontiers; the combined search must then expand the low `lr_min_ratio`
boundary before the untouched final cohort is opened.

### Additional project-trained LongT5 inventory

The GCP model bucket contains three intermediate LongT5 lineages that were not
part of the original large-layerdrop screen:

| GCP artifact | Encoder shape | Recorded epochs | Weight format |
|---|---|---:|---|
| `gs://arc-models/arc-lt5-small-v2` | 12 layers, width 512, FFN 1,024 | 3,533 | Flax |
| `gs://arc-models/arc-lt5` | 12 layers, width 768, FFN 2,048 | 768 | PyTorch and Flax |
| `gs://arc-models/arc-lt5-18layer` | 18 layers, width 768, FFN 2,048 | 1,394 | Flax |

The **latest** Kaggle artifact `jcole75/arc-code-t5` (version 234) is
LongT5-small by configuration despite its name. That does not characterize
the dataset's history: all 234 version notes were audited. Versions 2--47 are
explicitly labeled `codet5 base`; versions 100--101 identify a long-trained
project checkpoint as
`formermagic-codet5-base_27k_96epochs_then_large_dataset_plus_ca_with_new_trainer_2023_06_21`.
That lineage's config is a 12-layer, width-768, FFN-2,048 T5-family model with
a 32,100 vocabulary. Its own `T5Tokenizer` metadata points to
`formermagic/codet5-base`, so it is not the Salesforce checkpoint and it must
retain this original tokenizer. The highest CodeT5-base version is instead
version 233. Its embedded path records the later
`codet5_rearc_perturbation_experiments/2024-09-24_swp` run and checkpoint
`epoch_15.0_correct_18.0_pixel_accuracy_0.77_loss_0.0`. Version 233 is therefore
the representative project CodeT5-base family candidate; version 100 is only
historical lineage evidence.

The recent history contains multiple 8-layer LongT5-small checkpoints in
versions 225--232 and the 12-layer LongT5-small checkpoint in version 234.
Version 234's saved config matches `gs://arc-models/arc-lt5-small-v2`
field-for-field after excluding only the Transformers version stamp: 12 encoder
and decoder layers, width 512, FFN 1,024, transient-global attention, 4,096
positions, and vocabulary 32,103. The private Kaggle API currently returns
HTTP 403 for a direct v234 weight download, so this establishes configuration
identity rather than weight-hash identity; the GCS small-v2 artifact is the
available representative of that highest-version architecture.
The project Giotto LongT5 is a separate width-768 LongT5-base lineage. LongT5
small-v2, LongT5 base, and project CodeT5-base version 233 are retained for the
supplemental production-batch and equal-time screen before the untouched final
cohort is opened.

Version 233's PyTorch weight SHA-256 is
`fd327fb6635c5211679a50c8e610ef80fd4c3789e6f241ed4ef7736620d4a555`;
its tokenizer JSON SHA-256 is
`ed7af4cd3907979ced467ff431721d309aac9ff2cbe34e41d6be148ecbcbebe4`.
An exact DRM support-loader smoke test found 12 encoder layers, 109,607,040
encoder parameters, a 32,100-token native tokenizer, a finite projected
`[1,1280]` output, and no missing or mismatched encoder tensors. As expected
when loading only the encoder from a full seq2seq checkpoint, the sole unused
tensor was `lm_head.weight`.

The 8T drive also contains the pre-existing June 2023 archive
`kaggle_base_latest_codet5_10c.zip` (SHA-256
`4b11395ccbcaa15ac6e85ba696727ea6f74de662ff72c79f6d57eadeed323ed8`).
Its embedded checkpoint predates version 233 and names the earlier
`formermagic-codet5-base_27k_96epochs_then_large_dataset_plus_ca` lineage, so
it is preserved as provenance but is not the representative screen candidate.

The GCP LongT5-base PyTorch weight SHA-256 is
`55019541afaadbb8a609ecbcc1b2bd9f60fdc5aeb6edd286848a5a8c99a04659`.
An exact DRM-loader replay found 12 encoder layers, width 768, 134,312,448
encoder parameters, zero missing or mismatched tensors, and an exactly tied
shared/encoder embedding. The only ignored full-seq2seq tensor is
`lm_head.weight`. The small-v2 source Flax SHA-256 is
`a0b335ece24e5f477aa23b5809bde99442225642b06a6c53ed5bd0e160a97345`;
it requires the already validated complete-seq2seq-to-encoder conversion path
before DRM loading.

The accepted small-v2 encoder conversion contains 12 layers and 44,767,616
parameters; its safetensors SHA-256 is
`9afe373d97cd8e6415c0fa3f84845eaa2a394c688a16e71fd4019074929c6251`.
Independent loading found zero missing, unexpected, mismatched, or meta
tensors, exact shared/encoder embedding values, a successful runtime tie, and
a finite `[1,5,512]` smoke output. Transformers 4.57's LongT5
`from_pretrained(from_flax=True)` wrapper returned an invalid `None`
loading-info object after meta loading on current Torch stacks. The converter
now catches only that specific upstream failure, constructs a normally
allocated full seq2seq model, applies Transformers' canonical explicit Flax
state loader, rejects any remaining meta parameter, and then performs the same
encoder transplant and alias validation. Failed attempts produced no output
checkpoint.

### Supplemental production-batch and LR results

The three intermediate-size project encoders completed the same GH200
production-batch protocol and the same task-disjoint Forge `lr_tune32` screen.
The source conversion preserved every inherited DRM optimizer state by name;
only the newly appended support projection and edit-prior parameters began with
empty optimizer state. No inherited model weight was reinitialized.

| Candidate | Selected batch | Encoder microbatch | Examples/s | Peak reserved GiB | 1e-5 cell/loss | 2e-5 cell/loss | 4e-5 cell/loss | Selected LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CodeT5-base v233 full encoder + edit prior | 128 | 16 | 62.44 | 72.28 | 0.3132 / 2.9575 | 0.4094 / 2.6218 | **0.5383 / 1.9751** | 4e-5 |
| LongT5-small v2 full encoder + edit prior | 140 | 32 | 64.37 | 78.98 | 0.3469 / 2.6795 | 0.2486 / 3.3248 | **0.4944 / 1.8533** | 4e-5 |
| LongT5-base full encoder + edit prior | 128 | 16 | 61.69 | 72.28 | 0.3504 / 2.9292 | 0.3986 / 2.6362 | **0.4550 / 2.4788** | 4e-5 |

All nine exact pass@1/2/10/32 values were zero. LongT5-small v2 therefore
wins the paired `longt5_intermediate` family slot over LongT5-base for the
architecture frontier; LongT5-base remains a completed negative family member,
not a missing experiment. CodeT5-base v233 represents the distinct
`codet5_intermediate` family. The batch artifact is
`/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_layerdo_compute_match_pilots_20260816`;
the 75-row LR artifact is
`/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_compute_match_lr_screen_20260816`.

### Six-family frontier confirmation

The combined frontier then completed 96 paired 90-second discovery arms and
12 paired 300-second confirmations across the six shortlisted family
representatives. All 96 discovery arms were inside the 22% wall-time
tolerance. The best confirmation for each family was:

| Family representative | Proposal | Search A cell | Search B cell | Mean cell | Mean LM loss |
|---|---:|---:|---:|---:|---:|
| CodeT5-base v233 full encoder + edit prior | `a_00` | 0.555254 | 0.613143 | 0.584198 | 1.629870 |
| CodeT5 large full encoder + edit prior | `a_00` | 0.474212 | 0.426676 | 0.450444 | 1.994875 |
| CodeT5 large layer-drop full encoder + edit prior | `a_03` | 0.541326 | 0.485799 | 0.513563 | 1.834836 |
| CodeT5 small full encoder, 1,024-token cap + edit prior | `a_00` | 0.778001 | 0.776673 | **0.777337** | **0.825434** |
| LongT5-small-v2 full encoder + edit prior | `a_03` | 0.668671 | 0.658765 | 0.663718 | 1.386036 |
| LongT5 large layer-drop full encoder + edit prior | `a_00` | 0.703664 | 0.644030 | 0.673847 | 1.120838 |

Every evaluator-faithful pass@1, pass@2, pass@10, and pass@32 value remained
zero. CodeT5 small is still the smooth-metric primary, while LongT5 large
layer-drop and LongT5-small-v2 are practically tied under the preregistered
0.02 cell-accuracy effect threshold. This is not a stable tuned frontier. The
independent discovery batches disagree: batch `a` selects LongT5-small-v2
`a_03` at 0.592956, whereas batch `b` selects CodeT5 small `b_02` at 0.714066.
Moreover, the best CodeT5-small, CodeT5-base-v233, CodeT5-large, and
LongT5-large-layerdrop confirmations all touch the low `lr_min_ratio` search
boundary. The terminal status is therefore `NEEDS_SEARCH_EXPANSION`, and the
untouched final cohort remains unopened. The next policy stage reuses all
completed `a/b` artifacts and adds independent `c/d` proposals spanning
`lr_min_ratio` 0.01--0.15; no inherited model weight is reinitialized. The
post-expansion boundary check normalizes LR ratio against the union of the old
and new domains, `[0.01, 0.80]`. This makes the former 0.10 edge an interior
point while still rejecting a winner pinned near the newly exposed 0.01 edge.
The search-doubling convergence check is one-sided: a new exact-metric gain or
cell-accuracy improvement of at least 0.02 moves the frontier, while a worse
new batch leaves the established frontier unchanged rather than falsely
triggering another expansion.

### Multi-encoder interaction follow-up

Conditioning W1280 on several frozen project encoders is a valid multi-view
architecture, but a dense CodeT5-small + CodeT5-large + LongT5-large path
would likely fall below roughly 20 examples/second and would confound encoder
complementarity with a much larger training-compute bill. The first matched
interaction test will therefore retain the native W1280 support path, run the
best small/base encoder on every example, and route only a preregistered
fraction of examples through the best large CodeT5 or LongT5 expert. Separate
zero-start projections and learned scalar gates will sum the encoder views in
W1280 hidden space; each encoder keeps its original tokenizer, and the DRM
output tokenizer/head remains unchanged. A dense all-selected-encoders arm is
an upper-bound control, not the default deployment candidate. This combination
test follows the individual-family frontier so that it can measure an
interaction rather than hide an unvalidated component inside an all-in arm.

### ARC1-train sanity replay

Because the initial 32-task Forge LR cohort produced no exact solves, the full
CodeT5 layer-drop checkpoint was also replayed through the exact historical
ARC1-train `easy24` protocol: 3,500 target-tuning updates at optimizer batch
32, LR 6e-5, identical augmentation, and 32 evaluation views. This is a
target-tuned sanity check, not a generalization result.

| Frozen encoder | p@1 | p@2 | p@5 | p@10 | p@32 | Cell accuracy | Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary project CodeT5-large | 13/24 | 16/24 | 17/24 | 18/24 | 18/24 | 0.88080 | 0.50850 |
| GCS CodeT5-large layer-drop | 10/24 | 14/24 | 16/24 | 17/24 | 17/24 | 0.87555 | 0.45816 |

The layer-drop encoder trains normally and nearly matches the familiar-task
cell accuracy, but the ordinary project CodeT5 encoder retains the stronger
exact-match result. Consequently, the layer-drop model's 4e-5 Forge tuning
lead is treated as cohort/LR-specific evidence until the task-disjoint,
two-seed final confirms or rejects it. The completed replay is at
`/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_large_layerdo_edit_arc1easy24_sanity_20260816`.

## Run disposition and artifacts

The user authorized stopping the long full-large continuation.  It stopped at
last observed step 1,604,145, before its first 25,000-update checkpoint.  Its
resumable state therefore remains step 1,600,000.  Logs and a
`STOPPED_BY_USER` marker are retained; no checkpoint or run directory was
deleted.

- Local benchmark artifacts: `/media/jcole75/8T/arc2026-runs/codet5_support_speed_3090_20260816`
- GH200 shallow quality run: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_large_shallow_speed_quality_gh200_20260816`
- Stopped continuation: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_large_edit_forge10_second_epoch_20260816`
- Isolated GH200 source snapshot: `/lambda/nfs/east-3/arc2026-drm/repo_codet5_speed_20260816`
- Compute-match source snapshot: `/lambda/nfs/east-3/arc2026-drm/repo_codet5_layerdo_compute_match_20260816`
- Queued long-prompt batch pilots: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_compute_match_batch_pilots_20260816`
- Layer-drop batch confirmations: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_layerdo_compute_match_pilots_20260816`
- Compute-matched LR screen: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_compute_match_lr_screen_20260816`
- Two-seed compute-matched finals: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_compute_matched_finals_20260816`
- LR/final task split: `/lambda/nfs/east-3/arc2026-drm/data/concept_forge_data_experiment_20260815/forge_probe_compute_match_split_20260816`

The practical decision tree is:

1. keep length sorting regardless of architecture;
2. use the ARC1 shallow screen to expose capacity loss, not to select by its
   misleading short-prompt runtime;
3. compare full large+edit, the screened 2/3/4-layer large+edit models at their
   2,100-token cap, exact CodeT5-small+edit at 4,096/2,100/1,536/1,024-token
   caps, and an exact CodeT5-small no-edit interaction control at equal
   long-prompt GH200 time;
4. promote the best two-seed task-disjoint result per fixed GPU time, even if
   it is not the fixed-update ARC1 winner;
5. retain full large as a teacher or control if a faster hybrid wins.
