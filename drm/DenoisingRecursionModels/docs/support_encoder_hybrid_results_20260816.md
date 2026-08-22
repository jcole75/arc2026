# DRM support-encoder and hybrid continuation study (2026-08-15/16)

## Scope and validity

This study compares new support-conditioning mechanisms on the fixed ARC-1
easy24 target-tuning protocol (3,500 optimizer updates, optimizer batch 32,
AIRV-32). These scores measure target-tuning behavior, not untouched ARC
generalization. Original CodeT5 encoder-decoder controls have already seen ARC
training data and are reported only as implementation controls; they are not
eligible for model selection.

Inherited DRM and language-model weights are never reinitialized. The new text
projection is initialized as a new module, but its final linear layer and
no-support vector start at exact zero; the optional edit-prior gate also starts
at exact zero. Consequently both new paths initially contribute exactly zero
and conversion is function preserving. Long pretraining resumes the W1280
step-1.6M Adam-atan2 optimizer state by parameter name.

## Completed ARC-1 easy24 results

All pass counts below use 24 queries.

| Model | p@1 | p@2 | p@5 | p@10 | p@32 | Cell accuracy | Loss | Train seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W1280 control | 9 | 11 | 12 | 12 | 12 | 0.7852 | 1.0491 | -- |
| W1280 + CodeT5-small | 9 | 12 | 14 | 15 | 15 | 0.8223 | 0.7879 | -- |
| W1280 + edit prior | 11 | 11 | 13 | 14 | 14 | 0.8023 | 0.9361 | -- |
| W1280 + edit + CodeT5-small | 11 | 12 | 14 | 14 | 14 | 0.8648 | 0.6026 | -- |
| W1280 + CodeT5-large | **12** | **14** | **16** | **17** | **17** | **0.8594** | **0.6290** | 1145.7 |
| W1280 + edit + CodeT5-large | **13** | **16** | **17** | **18** | **18** | **0.8808** | **0.5085** | 1162.1 |
| W1280 + Giotto LongT5 | 10 | 13 | 14 | 14 | 15 | 0.8354 | 0.7231 | 2105.4 |
| W1280 + T5Gemma2 1B encoder | 11 | 13 | 15 | 17 | 17 | 0.8377 | 0.7204 | 1251.6 |
| W1280 + NVARC Qwen4B encoder | 9 | 12 | 14 | 14 | 14 | 0.8055 | 1.0353 | 1618.2 |

CodeT5-large is the eligible encoder leader, and adding the inherited observed
edit prior improves every selection tier. CodeT5-large + edit is therefore the
selected architecture by the prespecified ordering `(pass@2, pass@10, pass@1,
cell accuracy, -loss)`. CodeT5-large also uses materially fewer frozen encoder
parameters than T5Gemma2 or Qwen4B.

The paired W512 screen produced:

| Model | p@1 | p@2 | p@5 | p@10 | p@32 | Cell accuracy | Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| W512 control | 7 | 8 | 8 | 8 | 10 | 0.6961 | 1.7889 |
| W512 support encoder width 128 | 6 | 7 | 8 | 9 | 9 | 0.6982 | 1.7936 |
| W512 + frozen CodeT5-small | 6 | 8 | 9 | 10 | 10 | 0.7730 | 1.3554 |

A separate matched 12,000-update laptop replication strengthened that result:

| W512 model (12k, AIRV-32) | p@1 | p@2 | p@5 | p@10 | p@32 | Cell accuracy | Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control | 6 | 6 | 8 | 9 | 10 | 0.7136 | 1.7168 |
| Frozen CodeT5-small | **8** | **10** | **12** | **14** | **17** | **0.7903** | **1.2940** |

These laptop arms share the same source family, training budget, and saved
evaluation protocol. They are an independent longer-budget comparison, not a
replacement for the GH200 W1280 architecture selection.

The native CodeT5-small encoder-decoder control scored 7/24 canonical and
17/24 any-view before target tuning, then 24/24 canonical after target tuning.
Two-layer and three-layer looped-decoder variants scored 14/24 and 15/24
canonical respectively (both 24/24 any-view). These controls use CodeT5's
original tokenizer for both input and output and are excluded from hybrid
selection because their source model already contains ARC training exposure.

## Larger-encoder implementation

Each hybrid keeps the full pretrained W1280 DRM, including its convolutional
support encoder. A frozen text encoder tokenizes the original support prompt
with its own tokenizer, mean-pools its contextual states over non-padding
tokens, and projects that vector to width 1,280. In the `conv_codet5` variant,
this vector is added to the convolutional support vector and the sum becomes
the first DRM prefix token; the remaining configured prefix slots are zero.
Prompt truncation is from the left so the query suffix is retained. At a
4,096-token cap, only 10/8,192 audited pretraining prompts (0.122%) were
truncated in equal-family sampling.

The screened LongT5-small, LongT5-base, and LongT5 layer-dropout checkpoints
carry standard T5 tokenizers with no Giotto ARC special tokens. Their native
contract is therefore the repository's legacy text serialization, using each
checkpoint's own tokenizer. Feeding Giotto `<|start_example|>`/color tokens to
these checkpoints would not be native encoding and is not used in the screen.

The edit prior is a separate output-side residual. It counts aligned
input-color to output-color transitions in the support pairs, row-normalizes
the resulting 10-by-10 table, and uses identity/copy rows for source colors not
observed in valid aligned supports. A zero-initialized hidden-state gate scales
the centered log-probability adjustment before it is added to the DRM logits.
It is therefore exactly inactive at conversion but can learn immediately.

The CodeT5-large arm has 341,202,432 frozen encoder parameters, a 2,955,008
parameter projection, 385,283,938 total parameters, and 44,081,506 trainable
parameters. Frozen-encoder microbatching bounds activation memory without
changing the optimizer batch.

### Multiple frozen encoders

Multi-encoder conditioning is not structurally silly, but it is not free
evidence of complementarity. Every `conv_codet5` candidate already combines
the inherited W1280 convolutional support encoder with one frozen text
encoder. Adding CodeT5-small, CodeT5-large, and LongT5 simultaneously would
add their encoder costs, require a separate native token stream for each
tokenizer family, and reduce the number of joint-training examples available
under an equal-wall-time comparison. Reusing CodeT5 token IDs for LongT5 would
be invalid.

The current screen therefore establishes tuned, compute-matched individual
frontiers first. A defensible multi-encoder follow-up is the best individual
encoder plus the best complementary tokenizer family, with independently
zero-started projections and the same GH200 wall budget. It must beat the
individual winner on the disjoint final set before it can replace that winner;
no untested three-encoder combination is treated as selected.

## Pretraining data and continuation protocol

The Concept Forge pool contains 671,680 training tasks, 2,686,720 support
pairs, 1,312 families, and 545 concepts. Sixty-four entire probe tasks are
excluded by identifier; query labels are excluded and quarantine flags are
false. The holdout manifest SHA-256 is
`00f8a03e1dd6808199c5d9a5ca89d06a0201728d01f76c8de7dc852e191e4ed0`.

The candidate continuation uses example-level mixture weights
`[0.72, 0.135, 0.045, 0.10]` for NVARC-v2, ARC Mega, ARCGen-v2, and Concept
Forge. This is an intentional improvement over historical family-weight
semantics: the values describe actual example exposure. The three existing
pools contain 61,218,514 serialized examples, while Forge contributes 671,680
training tasks (about 1.09% of the combined raw item count). A 10% exposure
share therefore oversamples Forge by roughly ninefold in exchange for its
1,312 families and 545 curated concepts, while scaling the old 80/15/5 mixture
uniformly to 72/13.5/4.5 rather than changing its internal balance.

The first data ablation suggested using Forge as a minority source rather than
replacing the existing mix. Its ARC-2 holdout30 endpoint is now classified as
diagnostic, not task-disjoint, because the shared frozen archived CodeT5
encoder had seen generated descendants of three evaluation parents. On that
endpoint, the unmodified
W1280 + CodeT5-small source had 0/30 exact through pass@32, 0.2707 cell
accuracy, and 3.0544 loss. After 3,500 Forge-only updates it remained 0/30
exact, but cell accuracy increased to 0.7445 and loss fell to 1.0124. The
matched NVARC-only arm also remained 0/30 exact, with stronger dense metrics of
0.7862 cell accuracy and 0.6946 loss. These dense values originally favored
retaining NVARC as the dominant source, but they are not clean generalization
evidence. The conservative mixture is retained pending the parent-clean
comparison because NVARC is the established pretraining source and Forge adds
independently documented family diversity.

The GH200 50/50 Forge/NVARC arm completed the same 3,500-update,
batch-32 optimizer protocol. It remained 0/30 exact on ARC-2 holdout30 and
scored 0.7855 cell accuracy with 0.6959 loss. Those dense measures are within
0.0008 cell accuracy and 0.0014 loss of NVARC-only, so adding Forge at 50%
did not materially change the diagnostic endpoint. Its separate 16-task
mixed-source probe scored 1/16 exact, 0.9185 cell accuracy, and 0.2211 loss.
Together with the Forge-only capability result, this supports retaining the
conservative 10% Forge exposure as a provisional diversity allocation rather
than claiming a 50% replacement benefit. Query labels were not used for
training or mixture selection.

The NVARC-only arm completed its 3,500 updates and scored 1/16 exact, 0.7749
cell accuracy, and 0.6570 loss on its task-disjoint NVARC probe. This probe is
an in-source capability check and is not directly comparable to the 64-task
Forge probe (17/64 exact, 0.9233 cell accuracy, 0.1844 loss) because the task
sets differ. The matched ARC-2 values are reproducibility diagnostics only;
the parent-clean 27-task endpoint is the valid cross-arm follow-up.

### Original NVARC preservation follow-up

A local matched data study preserved the historical original-NVARC rows,
including their old augmentation behavior, and compared them with rebuilt
NVARC v2 and a Forge10/NVARC45/Mega45 mixture. All arms used 32,768 support
pairs, 3,500 optimizer updates, logical batch 32, and the same frozen archived
CodeT5-small residual. The original-NVARC subset contains 7,274 tasks from
11,284 available rows; its audit found zero canonical and zero coarse
ARC-2-holdout30 candidates.

| Data arm | Holdout30 cell accuracy | LM loss | Exact through pass@300 |
|---|---:|---:|---:|
| Original NVARC, parent-lineage contaminated (diagnostic only) | **0.796862** | **0.630477** | 0/30 |
| NVARC v2, prior | 0.786213 | 0.694591 | 0/30 |
| NVARC v2, matched rerun | 0.773098 | 0.715404 | 0/30 |
| Forge10/NVARC45/Mega45, prior | 0.789297 | 0.673092 | 0/30 |
| Forge10/NVARC45/Mega45, matched rerun | 0.784728 | 0.696145 | 0/30 |

The original arm's numerical lead is not evidence for preserving it in the
mixture. A stricter identifier-lineage audit found that 1,097 of its 7,274
selected rows name all 30 ARC-2 holdout tasks as parent IDs. Grid-level
canonical overlap was zero, but that does not make target-derived generated
rows task-independent. The v2 and Forge/NVARC/Mega arms had zero such parent-ID
matches. The original result is therefore diagnostic only and receives zero
pretraining weight unless a parent-clean rerun independently confirms a gain.

The reruns also retained training seed 0; `20260817` was the
dataset/evaluation seed, so they are not independent training-seed
replications. A seed-1 run on the contaminated original subset was stopped and
marked failed as soon as the lineage issue was found. The replacement matched
pool excludes 1,695 parent-derived rows and contains 7,281 tasks with exactly
32,768 support pairs. It has zero remaining parent-ID, canonical, and coarse
holdout matches. The true seed-1 v2 control is running locally and the clean
original arm is queued behind it.

The promotion rule was fixed before reading either clean endpoint. The
historical pool must improve the exact-metric rank on both seeds, or preserve
exact rank while gaining at least 0.01 cell accuracy per seed and 0.015 on
average with no loss regression above 0.02. If it passes, its example-level
weight is `0.001726` and v2 receives `0.718274`, proportional to 9,589 clean
historical examples versus 3,989,387 v2 examples within the existing 0.72
NVARC allocation. If it fails, original NVARC remains at zero weight.

The archived CodeT5-small encoder shared by every arm in this data study also
fails full-suite lineage independence. Its deterministic seed-42, 250,000-row
pretraining sample consists of all 40,960 Concept rows, all 37,632 Mini rows,
and the first 171,408 NVARC-full rows. That last slice contains 27,129 generated
rows derived from three ARC-2-holdout parents (`16b78196`, `221dfab4`, and
`247ef758`). Therefore every 30-task absolute score in the table is diagnostic.
The clean comparison uses an AIRV-32 subset of the other 27 tasks, plus the
parent-clean original training pool; the v2 checkpoint is rescored on the same
27 tasks. This issue does not affect the active architecture frontier, which
uses the explicitly requested encoder checkpoints and task-disjoint Concept
Forge search/final splits rather than this archived NVARC-small encoder and
ARC-2 score.

As a cross-check, the complete pretraining identifier files for NVARC v2, ARC
Mega, ARCGen v2, and the safe Concept Forge pool were scanned for all 30 exact
ARC-2-holdout task IDs. Each returned zero matches. This is an identifier-level
lineage check, not a proof against every possible semantic transformation, but
it confirms that the newly discovered explicit parent-ID failure is isolated
to the historical original-NVARC archive among the proposed mixture sources.

The long schedule mirrors the currently running base-W1280 second pass, not
the abandoned W2048 experiment:

- source: optimizer-bearing W1280 step 1,600,000;
- optimizer: Adam-atan2, state preserved by parameter name;
- weight decay: 0.1;
- local LR schedule: 6e-6 to the selected peak, then cosine to 6e-6;
- reference warmup: 1,000 updates at batch 128 (128,000 examples);
- total second-pass budget: 204.8M examples;
- optimizer-bearing checkpoint every 25,000 updates.

The live reference run is
`drm_w1280_second_epoch_lr1e5_from1600k_to3200k_20260815`. At the last
pre-launch check it was healthy at step 1,642,995/3,200,000 on its separate
GH200, using batch 128, the preserved step-1.6M optimizer state, and the
6e-6 -> 1e-5 -> 6e-6 continuation-local schedule. The hybrid continuation is
not derived from W2048 configuration or checkpoints.

A GH200 sweep first benchmarks physical batches 64, 80, 96, 112, and 128, then
tests peak learning rates 6e-6, 1e-5, 1.5e-5, and 2e-5. Long pretraining has an
explicit research-completion gate and could not start until the edit
interaction, then-available data comparison, and sweep selection completed.
The later lineage audit supersedes that comparison's generalization claim.

The measured batch screen was refined after observing the actual frozen-encoder
cost. Batches 64, 80, 96, 112, and 128 achieved 7.64, 7.38, 8.22, 7.70, and
7.86 examples/second respectively. Peak reserved memory was 75.32, 85.14,
81.14, 93.00, and 92.06 GiB. An initial 6 GiB headroom rule would have
selected batch 96, but a longer streamed arm exposed a CUDA allocator stall on
a tail prompt at roughly 88--90 GiB. The robust cap is therefore 80 GiB
reserved (16 GiB headroom), which selects batch 64. It gives up about 7%
measured throughput for materially safer prompt-length-tail behavior.

A longer batch-64 arm then showed that physical batch alone does not bound the
tail: the frozen CodeT5 attention microbatch was still 32 and could approach
92 GiB on a long-prompt cohort. The robust sweep therefore uses encoder
microbatch 16 and reruns the physical-batch screen; optimizer batch and model
semantics are unchanged.

With encoder microbatch 16, physical batches 64, 80, 96, 112, and 128 measured
8.95, 7.94, 8.78, 9.30, and 9.18 examples/second, with 36.90, 46.08, 54.83,
63.88, and 73.39 GiB reserved. Batch 112 is the final throughput winner and
retains more than 32 GiB of device headroom.

The matched 100-update LR screen at physical batch 112 produced the following
task-disjoint Forge-probe endpoints. No arm solved a complete query at this
short horizon, so the prespecified ordering falls through to cell accuracy and
then loss.

| Peak LR | p@1 | p@2 | p@10 | Cell accuracy | Loss |
|---:|---:|---:|---:|---:|---:|
| 6e-6 | 0/64 | 0/64 | 0/64 | 0.3050 | 3.0430 |
| 1e-5 | 0/64 | 0/64 | 0/64 | 0.3063 | 2.8585 |
| 1.5e-5 | 0/64 | 0/64 | 0/64 | 0.3374 | 2.8128 |
| **2e-5** | **0/64** | **0/64** | **0/64** | **0.4193** | **2.2715** |

The untouched zero-coupling source scored 0.3227 cell accuracy and 3.0821
loss. Thus 2e-5 is the only swept peak that clearly improves both dense
measures and is selected for the fixed-example batch confirmation.

At the selected 2e-5 peak, the fixed-example batch confirmation produced:

| Physical batch | Updates | Examples | p@2 | Cell accuracy | Loss |
|---:|---:|---:|---:|---:|---:|
| 112 | 86 | 9,632 | 0/64 | 0.3815 | **2.4549** |
| 128 | 75 | 9,600 | 0/64 | 0.3771 | 2.6862 |
| **64** | **150** | **9,600** | **0/64** | **0.4475** | 2.5903 |

All exact counts tie, so the declared cell-accuracy-first fallback selects
batch 64 despite batch 112 having the lower loss. Preserving the base W1280
second pass's 204.8M-example budget therefore yields 3,200,000 continuation
updates, target step 4,800,000, and a 2,000-update (128,000-example) warmup.

This architecture is substantially more expensive than the base W1280. The
selected batch-64 benchmark processed 8.95 examples/second, compared with
about 210 examples/second (1.64 updates/second at batch 128) in the live base
continuation. Holding the 204.8M-example budget fixed therefore projects about
265 GH200 days for the hybrid versus roughly 11 days for the base run. This is
a benchmark-derived projection, not a promised completion time; it is recorded
so that starting the requested continuation is not mistaken for a several-day
job. Frozen-encoder reuse or distillation would be a separate optimization
experiment and is not silently substituted into this run.

## Artifact roots

- W1280 control/CodeT5-small/edit factorial: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_edit_factorial_arc1easy24_20260815`
- W512 authoritative batch-64 screen: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w512_support_codet5_arc1easy24_12k_b64_20260815`
- Native CodeT5-small control and looped decoders: `/lambda/nfs/east-3/arc2026-drm/runs/codet5_native_looped_arc1easy24_20260815`
- Laptop W512 12k comparison: `/mnt/d/arc2026-runs/local_arc1_easy_support_codet5_ttt12k_airv32_seed42`
- Larger encoder comparison: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_large_support_encoders_arc1easy24_20260815`
- CodeT5-large + edit: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_large_edit_arc1easy24_20260816`
- Hyperparameter sweep: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_hybrid_forge_pretrain_sweep_20260816`
- Local data comparison: `/media/jcole75/8T/arc2026-runs/drm_w1280_codet5_nvarc_comparison_20260817`
- GH200 50/50 replication: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_small_forge_nvarc_50_50_gh200_20260816`
- User-stopped long hybrid continuation: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_large_edit_forge10_second_epoch_20260816`

The earlier `/lambda/nfs/east-3/arc2026-drm/runs/drm_w512_support_codet5_arc1easy24_12k_20260815`
attempt has a `FAILED` marker and a one-row running summary. It is retained for
failure provenance and is not the source of the reported W512 table; the
batch-64 root above has `COMPLETE`, a complete three-row summary, and all three
metrics artifacts.

The historical interaction and speed sweeps are complete. The broader
compute-matched six-family architecture frontier and the parent-clean data
comparison are active; no winner is declared from the target-tuned ARC-1 base
controls or the encoder-exposed ARC-2 diagnostics.

## Long continuation launch

The gated continuation started on the GH200 at 2026-08-16 07:50 UTC. Its
protocol artifact names the W1280-derived CodeT5-large+edit source at step
1,600,000, batch 64, peak LR 2e-5, 10% Forge example exposure, and target step
4,800,000. Startup explicitly reported `Restored 1 optimizer state(s) at step
1600000`; W&B initialized successfully; the process passed step 1,600,004 with
the GPU at 100% utilization and no `FAILED` marker. No inherited tensor was
reinitialized during conversion or launch.

The first 100 live mixed-data updates completed in 471 seconds, or about 13.6
examples/second, with 70.5 GiB in use. If that early rate persisted, the full
example budget would take about 174 days. The more conservative Forge-heavy
benchmark projection remains 265 days; both estimates make clear that encoder
reuse or distillation is the next practical speed experiment rather than a
hidden change to this baseline.

The user stopped this run on 2026-08-16 to release the GH200 for encoder-speed
work.  The last observed progress was step 1,604,145.  This was before the
first 25,000-update checkpoint, so the only resumable optimizer-bearing state
remains the original step 1,600,000 source.  The run directory and logs were
preserved, a `STOPPED_BY_USER` marker records the disposition, and no
checkpoint was deleted.  Subsequent speed results are documented in
`docs/codet5_support_speed_study_20260816.md`.

- Run: `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_codet5_large_edit_forge10_second_epoch_20260816`
- W&B: `https://wandb.ai/mindware/arc2026-drm-pretrain-w1280-hybrid-forge/runs/drm_w1280_codet5_large_edit_forge10_second_epoch_20260816`

## Independent 50/50 replication

The original RTX-3090 materialization completed independently with the same
immutable source snapshot, data trees, optimizer batch 32, 3,500 updates,
training seed 0, and evaluation seed 20260815 used by the GH200 replication.
The encoder-exposed ARC-2 rows below are diagnostic endpoints:

| Endpoint | Local RTX-3090 | GH200 | Local minus GH200 |
|---|---:|---:|---:|
| ARC-2 holdout30 exact through p@32 | 0/30 | 0/30 | 0 |
| ARC-2 holdout30 cell accuracy | 0.78478 | 0.78545 | -0.00067 |
| ARC-2 holdout30 loss | 0.69087 | 0.69591 | -0.00504 |
| Mixed-source probe p@1 | 1/16 | 1/16 | 0 |
| Mixed-source probe cell accuracy | 0.91975 | 0.91847 | +0.00129 |
| Mixed-source probe loss | 0.22101 | 0.22105 | -0.00004 |

This is an independent same-seed, cross-hardware materialization rather than a
new stochastic-seed replication. It shows that the 50/50 dense endpoint and
exact counts are reproducible across those two hardware materializations; it
does not turn the encoder-exposed endpoint into generalization evidence. The
local training loop took 7,179.9 seconds. Its final metrics were already saved
when the still-running shell read a concurrently updated reporting script and
encountered a syntax error during summary generation; rerunning the valid
restart-safe wrapper skipped all completed training/evaluation work, rebuilt
the summary from the saved metrics, and wrote `COMPLETE` atomically.

## Completion audit

The authoritative W1280 factorial, W512 batch-64 screen, native CodeT5-small
controls, four-arm larger-encoder comparison, CodeT5-large+edit follow-up,
hyperparameter sweep, GH200 50/50 replication, and local 50/50 replication all
have complete saved summaries and completion markers. The native control
summary explicitly records `original_codet5_input_and_output`; the larger arm
summary contains CodeT5-large, Giotto LongT5, T5Gemma2 1B, and NVARC Qwen4B.

The long-run conversion manifest verifies byte-preserved inherited tensors,
optimizer-state remapping by parameter name, and exactly zero initial residual
and edit-prior contributions. The stopped protocol records source step
1,600,000, target step 4,800,000, no inherited-weight reinitialization, and its
historical selected batch/LR/mix. Its last live state is not presented as
current: it was stopped by the user before an optimizer-bearing continuation
checkpoint was produced.

Validation covered 36 focused DRM continuation/support tests and 10 native
CodeT5 dataset/evaluation/looped-decoder tests. All 46 passed. Repository diff
whitespace validation and shell syntax validation also passed.
