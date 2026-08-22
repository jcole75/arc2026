# Conjoint Input/Output Denoising for DRM

**Status:** Complete. Both corrected width-2048 50,000-update continuations—
CJ-DRM-lite and its ordinary matched control—are endpoint-audited. Corrected
full-suite evaluation uses ARC-1.5 hard100 plus ARC-AGI-2 full120 with matched
TTT support lineage (220 tasks, 272 query outputs). AIRV-32 and AIRV-128 are
complete for every prespecified post-TTT arm, including the continued-input-
auxiliary negative control.

**Terminal conclusion:** CJ-DRM-lite is not a uniformly better single-model
pretraining continuation. Annealing its input corruption and auxiliary away
before clean inference shifts capability toward ARC-2 and gives the best
AIRV-32 combined pass@2 among the matched +50k arms (`16.3636%` versus
`15.3788%` for ordinary +50k), but the earlier step-1.6M source remains
essentially tied at `16.2879%` and has greater AIRV-32 oracle coverage. At
AIRV-128, ordinary +50k beats annealed conjoint at pass@2
(`18.3333%` versus `17.2727%`) while both end at `23.1061%` oracle coverage.
The useful finding is capability redistribution and ensemble diversity, not a
replacement checkpoint: a fixed label-blind materialized top-two ensemble of
ordinary, clean-conjoint, and annealed-conjoint reaches `18.8636%` pass@2.

## Question

Does adding a target-independent masked-input reconstruction objective during
ordinary output-denoising pretraining improve the task representation and ARC
generalization, beyond the gain from the same amount of ordinary continued
pretraining?

## What the first treatment actually is

The first experiment is **CJ-DRM-lite**, not a fully coupled two-state
denoiser. Ordinary DRM output denoising remains unchanged. In parallel, a
small two-dimensional adapter reconstructs mildly masked cells from the query
input, conditioned on the support-derived task vector.

- Half of examples keep the query input clean.
- The other half use a mask rate sampled from `0.10` or `0.25`.
- Reconstruction loss is evaluated only on actually masked, valid color cells.
- The adapter cannot read target labels, target recurrent state, or
  `decode_latent`.
- Its reconstruction loss has weight `0.03`.
- `input_denoising_feedback=false`: reconstructed features are not injected
  into the output recurrence in this first experiment.

Consequently, useful transfer into output solving can occur through gradients
to the shared support/task representation, while the adapter itself is unused
at evaluation. A null result would reject this lightweight auxiliary route; it
would not reject a later model that explicitly loops information between input
and output denoising states.

## Matched 50k protocol

Both arms continue the exact width-2048 step-1,600,000 checkpoint to step
1,650,000. The source checkpoint is 1,240,701,479 bytes with SHA-256
`760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81`;
its source `all_config.yaml` hash is
`c2d331f8a6cece8a9f5c469b422d4cdb27c86d4c1c99fa4ca6aef4141927e62b`.
Resolved-config comparison confirms that the only architecture differences are
the nine intended `input_denoising*` controls below:

| Property | Matched control | CJ-DRM-lite |
| --- | --- | --- |
| Output denoising | unchanged DRM objective | unchanged DRM objective |
| Input reconstruction | none | masked-input adapter, weight `0.03` |
| Feedback to output recurrence | none | disabled |
| Optimizer | Adam-atan2, resumed source state | same, with empty state only for appended adapter parameters |
| Learning rate | resumed schedule: `3e-5` base, `0.2` floor | identical |
| Global batch | 64 | 64 |
| Steps | 50,000 | 50,000 |
| Data | NVARC v2 / ARC Mega / ARC Gen 2 | identical |
| Sampling weights | 80% / 15% / 5% by **example** | identical |
| Realized batch-64 quota | 51 / 10 / 3 examples (79.69% / 15.63% / 4.69%) | identical |
| Augmentation | fresh online D4, color, and translation | identical |
| Seed | 42 | 42 |
| Checkpoints | every 5,000 steps | every 5,000 steps |

The treatment runs first so its requested 50k checkpoint exists as early as
possible. The matched control is necessary because ordinary extra pretraining
is a strong alternative explanation for any gain.

The comparison also preserves the shared stochastic training trajectory as
far as the architecture permits. Optional continuation modules are initialized
inside `torch.random.fork_rng`, which restores both CPU and active-device RNG
state before training. Query-input corruption is drawn from a separate
optimizer-step/rank-keyed generator. Consequently, attaching CJ-DRM-lite does
not advance the global stream used by output diffusion masks or halt
exploration; the matched control sees the same data stream and shared DRM RNG
stream for a given absolute optimizer step. The regression test
`test_optional_input_denoiser_initialization_preserves_global_rng` locks this
invariant down. Floating-point trajectories can still diverge after updates
because the treatment optimizes an additional loss, which is the intended
intervention.

The coupling path is also covered by a direct backward test. Starting from
support input/output pairs, `encode_task` produces the task prefix consumed by
the input denoiser; backpropagating **only** the masked-input auxiliary loss
produces finite, nonzero gradients in `support_encoder`. This rules out the
failure mode where the improving reconstruction metric trains only the
evaluation-discarded adapter. The regression test is
`test_input_denoising_auxiliary_reaches_shared_support_encoder`.

The scheduler is intentionally resumed rather than restarted. The first W&B
telemetry after restoration reports an effective LR of approximately
`6.054e-6`, consistent with the source schedule's `0.2 * 3e-5` floor. Thus
this is a low-LR continuation from the actual step-1.6M training state, not a
fresh constant-`3e-5` post-training stage. Both arms share this behavior. The
CJ-DRM-lite arm also logs the reconstruction coefficient (`0.03`), raw and
weighted reconstruction losses, masked-cell count, reconstruction accuracy,
and zero feedback RMS so auxiliary learning and the no-feedback contract can
be audited directly.

A scheduler regression now evaluates the exact resumed curve: the effective
LR is `6.0544688e-6` at step 1,600,000, `6.0005451e-6` at the 45k checkpoint,
and exactly `6e-6` at step 1,650,000. This prevents a future refactor from
silently relabeling the experiment as a fresh constant-`3e-5` intervention.

Launcher:
`DenoisingRecursionModels/scripts/run_gh200_w2048_conjoint_input_output_50k.sh`.

### Sampling-semantics correction and clean restart

The first launch was stopped and quarantined at absolute step `1,612,892`.
The legacy weighted sampler interpreted `[0.80, 0.15, 0.05]` as source-family
draw weights and multiplied them by each source's mean examples per puzzle.
At batch 64 this silently produced `53 / 9 / 2` examples, or
`82.81% / 14.06% / 3.13%`, rather than the requested example mixture. Those
checkpoints and their W&B trajectory are retained under the suffix
`invalid_family_weighted_20260809T115458`, but they are excluded from every
downstream comparison.

The sampler now has a backward-compatible `data_sampling_weight_unit` switch:
historical configurations retain `family`, while this experiment explicitly
uses `example`. Allocation and unequal-source-size regression tests verify the
`51 / 10 / 3` quota. The corrected treatment restarted from the clean,
SHA-verified step-1.6M source with a distinct W&B run ID; it does not resume
optimizer or model state from the invalid partial continuation. Its manifest
records both requested weights and realized per-batch fractions. The matched
control uses the same corrected mode.

### Corrected-run early training diagnostic (not an evaluation result)

The corrected exact-example run logged 60 W&B points through absolute step
`1,603,000`. Comparing the first ten with the last ten points, masked-input
reconstruction accuracy rose from `10.50%` to `73.94%` (latest `79.94%`), raw
reconstruction loss fell from `1.263` to `0.540`, and the weighted auxiliary
term fell from `0.03789` to `0.01621`. The shared solver has not collapsed:
batch exact accuracy averaged `42.50% -> 44.69%`, while halt accuracy moved
`73.91% -> 76.56%`. Main valid-cell token accuracy was slightly lower
(`95.24% -> 94.48%`) and LM loss slightly higher (`0.1488 -> 0.1619`), so this
early window is not evidence of downstream improvement. Shape accuracy remains
too sparse to interpret (`0.78% -> 1.41%`). The effective LR stayed at the
resumed floor near `6.05e-6`. These numbers establish that the corrected
intervention is active and numerically healthy; the matched control and ARC
evaluation remain necessary for any scientific conclusion.

### Corrected first recovery checkpoint

The corrected exact-example treatment wrote its first atomic recovery
checkpoint at absolute step `1,605,000` (5,000 valid continuation updates).
It is `1,244,159,991` bytes with SHA-256
`e4c86ab9ff959b0837ed1619ec86c413cab34fe801f89d1a14ddc776034fcc8b`.
A standalone fail-closed audit deserialized it on CPU and verified checkpoint
format 2, embedded step `1,605,000`, target step `1,650,000`, 57 model tensors,
all 28 expected `input_denoiser` tensors, one optimizer, and 55 populated
optimizer-state entries. The authoritative artifact is
`input_denoising_lite/checkpoint_audits/step_1605000.json` under the corrected
pretraining run. Training continued at full GPU utilization after the audit.

Across 95 W&B batches through approximately step `1,604,750`, the first 20
versus last 20 batches changed as follows: input-reconstruction accuracy
`17.59% -> 77.95%`, reconstruction loss `1.165 -> 0.477`, weighted auxiliary
loss `0.03495 -> 0.01432`, and halt accuracy `72.50% -> 76.48%`. Main batch
exact accuracy was essentially flat (`43.28% -> 43.20%`) while LM loss moved
`0.1467 -> 0.1555`; shape accuracy remained sparse and fell
`1.41% -> 0.23%`. This proves the corrected auxiliary and recovery path are
working, but still provides no downstream ARC evidence.

At 8,000 valid continuation updates, a reproducible fixed-window analysis was
added rather than continuing to quote hand-selected W&B endpoints. Over the
first versus most recent 1,000-update windows, reconstruction accuracy changed
from `17.59%` to `78.29%` and reconstruction loss from `1.1651` to `0.4501`.
The independently measured main objective was also healthy in this snapshot:
batch exact accuracy changed from `43.28%` to `49.45%`, valid-cell accuracy
from `95.39%` to `95.70%`, LM loss from `0.1467` to `0.1298`, and halt
accuracy from `72.50%` to `77.19%`. Shape accuracy remained sparse and nearly
flat (`1.41%` to `1.25%`). The complete first 5,000-update block averaged
`59.29%` reconstruction accuracy, `44.95%` exact accuracy, and `95.00%`
valid-cell accuracy. These are training-health statistics, not generalization
results, and the matched control is still required before attributing the main
objective changes to conjoint denoising.

The fixed 5,000-update report is generated by
`scripts/summarize_conjoint_training_history.py`. The live treatment artifact
is `analysis/input_denoising_lite_training_health.json` under the remote run
root. Incomplete blocks are explicitly marked `complete: false`, preventing a
partial window from being presented as a checkpoint result. The same tool will
be run on the matched control so the treatment/control learning curves use
identical boundaries and metrics.

### Corrected ten-thousand-update checkpoint

The corrected treatment's absolute step-`1,610,000` checkpoint is
`1,244,159,991` bytes. The independent milestone audit passed: embedded step
`1,610,000`, target step `1,650,000`, all 28 required `input_denoiser`
tensors, and 55 populated optimizer-state entries. Training continued at full
GH200 utilization after both checkpoint serialization and audit.

The first and second complete 5,000-update blocks contain 100 identically
spaced W&B points each. Reconstruction accuracy improved from `59.29%` to
`79.69%`, raw reconstruction loss fell from `0.7166` to `0.4292`, and the
weighted auxiliary contribution fell from `0.02150` to `0.01287`. Main
valid-cell accuracy changed from `94.93%` to `95.30%`, exact accuracy from
`44.95%` to `48.33%`, and LM loss from `0.1553` to `0.1433`. Halt accuracy was
essentially flat/slightly lower (`75.06%` to `74.66%`); sparse shape accuracy
was `1.13%` versus `1.52%`. The fixed first-versus-last 1,000-update windows
similarly show reconstruction accuracy `17.59% -> 80.05%` and exact accuracy
`43.28% -> 49.22%`, while valid-cell accuracy is essentially flat
(`95.39% -> 95.33%`). This is healthy continuation with no training-objective
collapse, but the exact-accuracy rise cannot be attributed to the auxiliary
until the matched ordinary continuation reaches the same windows.

Authoritative telemetry artifact:
`analysis/input_denoising_lite_step1610000_training_health.json` under the
remote run root.

### Corrected fifteen-thousand-update checkpoint

The corrected treatment's absolute step-`1,615,000` checkpoint is also
`1,244,159,991` bytes. Its independent audit passed with checkpoint format 2,
embedded step `1,615,000` of target `1,650,000`, 57 model tensors including
all 28 required `input_denoiser` tensors, one optimizer, and 55 populated
optimizer-state entries.

The third complete 5,000-update W&B block contains the same 100-point sampling
as the first two. Relative to the second block, reconstruction accuracy was
largely saturated (`79.69% -> 80.09%`), while reconstruction loss continued to
fall (`0.4292 -> 0.3862`) and its weighted contribution fell
(`0.01287 -> 0.01159`). Main valid-cell accuracy rose
`95.30% -> 95.55%`, exact accuracy `48.33% -> 49.47%`, and shape accuracy
`1.52% -> 2.14%`; LM loss fell `0.1433 -> 0.1354`, and halt accuracy rose
`74.66% -> 76.64%`. The final 1,000-update window reached `49.14%` exact,
`96.00%` valid-cell, `2.80%` shape, and `78.90%` input-reconstruction
accuracy at reconstruction loss `0.3844`. These remain training diagnostics,
not ARC generalization scores. They show continued healthy shared-objective
optimization without evidence of auxiliary collapse; causal attribution still
requires the matched ordinary continuation and downstream evaluation.

Authoritative artifacts under the remote run root are
`input_denoising_lite/checkpoint_audits/step_1615000.json` and
`analysis/input_denoising_lite_step1615000_training_health.json`.

### Corrected twenty-thousand-update checkpoint

The fourth atomic treatment checkpoint was written at absolute step
`1,620,000`, again at `1,244,159,991` bytes. Its independent audit passed:
checkpoint format 2, embedded step `1,620,000` of target `1,650,000`, 57
model tensors including all 28 required `input_denoiser` tensors, one
optimizer, and 55 populated optimizer-state entries. Training remained the
sole GPU process and continued immediately after serialization.

The fourth complete 5,000-update block contains 100 W&B points. Relative to
the third block, reconstruction accuracy improved `80.09% -> 82.10%`, raw
reconstruction loss fell `0.3862 -> 0.3541`, and the weighted auxiliary term
fell `0.01159 -> 0.01062`. Main valid-cell accuracy rose
`95.55% -> 95.67%`, exact accuracy `49.47% -> 50.45%`, LM loss fell
`0.1354 -> 0.1330`, and halt accuracy was stable/slightly higher
(`76.64% -> 76.77%`). Shape accuracy fell `2.14% -> 1.36%`, reinforcing that
this sparse training statistic is noisy and is not being solved by the input
auxiliary. In the final 1,000-update window, reconstruction accuracy reached
`84.12%` at loss `0.3183`; exact accuracy was `50.23%`, valid-cell accuracy
`95.81%`, shape accuracy `2.11%`, and LM loss `0.1302`. The treatment remains
healthy and continues improving both reconstruction and main training losses,
but none of these numbers substitutes for the matched-control or ARC-suite
comparison.

Authoritative artifacts under the remote run root are
`input_denoising_lite/checkpoint_audits/step_1620000.json` and
`analysis/input_denoising_lite_step1620000_training_health.json`.

### Corrected twenty-five-thousand-update checkpoint

The fifth atomic treatment checkpoint was written at absolute step
`1,625,000`, again at `1,244,159,991` bytes. Its independent audit passed:
checkpoint format 2, embedded step `1,625,000` of target `1,650,000`, 57
model tensors including all 28 required `input_denoiser` tensors, one
optimizer, and 55 populated optimizer-state entries. Training remained the
sole GPU process and continued immediately after serialization.

The fifth complete 5,000-update block contains 100 W&B points. The auxiliary
continued to improve relative to the fourth block: reconstruction accuracy
rose `82.10% -> 82.78%`, raw reconstruction loss fell `0.3541 -> 0.3427`,
and the weighted auxiliary term fell `0.01062 -> 0.01028`. The main objective
did not improve monotonically across this boundary. Valid-cell accuracy moved
`95.67% -> 95.44%`, exact accuracy `50.45% -> 49.09%`, LM loss
`0.1330 -> 0.1369`, and halt accuracy `76.77% -> 76.44%`; sparse shape
accuracy was `1.36% -> 1.53%`. These fifth-block main metrics remain better
than the first 5,000-update block (`94.93%` valid-cell, `44.95%` exact, and
`0.1553` LM loss), so this is fixed-window variation rather than evidence of
training collapse. It does show that the strong fourth block should not be
treated as a monotonic trend or as evidence that conjoint denoising caused the
gain.

The final 1,000-update window was weaker than the whole fifth block: `47.73%`
exact, `95.25%` valid-cell, `1.56%` shape, `74.92%` halt accuracy, and
`0.1415` LM loss. Reconstruction accuracy was `82.26%` at raw loss `0.3686`
and weighted auxiliary `0.01106`. No intervention is justified from one noisy
trailing window while the loss remains finite and the long-window objective
remains well above its initial block. The matched ordinary continuation will
show how much of this motion is shared stochastic/data-mixture variation; the
full ARC-1.5/ARC-2 evaluation remains the only downstream decision criterion.

Authoritative artifacts under the remote run root are
`input_denoising_lite/checkpoint_audits/step_1625000.json` and
`analysis/input_denoising_lite_step1625000_training_health.json`.

### Corrected thirty-thousand-update checkpoint

The sixth atomic treatment checkpoint was written at absolute step
`1,630,000` (`30,000 / 50,000` continuation updates) and independently
validated at `1,244,159,991` bytes. The audit confirms checkpoint format 2,
embedded step `1,630,000` of target `1,650,000`, 57 model tensors including
all 28 required `input_denoiser` tensors, one optimizer, and 55 populated
optimizer-state entries. Training continued as the sole GPU process after the
save.

Across the sixth complete 5,000-update block, reconstruction is beginning to
plateau rather than collapse. Relative to the fifth block, reconstruction
accuracy rose `82.78% -> 83.31%`, raw loss edged `0.3427 -> 0.3412`, and the
weighted auxiliary contribution moved `0.01028 -> 0.01024`. Main exact
accuracy was essentially flat (`49.09% -> 49.20%`), while valid-cell accuracy
fell `95.44% -> 95.25%`, LM loss increased `0.1369 -> 0.1445`, halt accuracy
moved `76.44% -> 76.13%`, and sparse shape accuracy moved
`1.53% -> 1.13%`. The final 1,000-update window was `47.50%` exact,
`95.22%` valid-cell, `75.55%` halt, `1.48%` shape, and `0.1443` LM loss,
with `83.08%` input reconstruction accuracy at raw loss `0.3385`.

The fixed-window evidence therefore remains mixed: the requested auxiliary
continues learning and the solver is numerically stable, but the sixth block
does not extend the fourth block's main-loss improvement. This strengthens the
need for both the matched ordinary continuation and the full downstream suite;
it is not a reason to stop the prespecified 50k treatment or select this
checkpoint post hoc.

Authoritative artifacts under the remote run root are
`input_denoising_lite/checkpoint_audits/step_1630000.json` and
`analysis/input_denoising_lite_step1630000_training_health.json`.

### Corrected thirty-five-thousand-update checkpoint

The seventh atomic treatment checkpoint was written at absolute step
`1,635,000` (`35,000 / 50,000` continuation updates) and independently
validated at `1,244,159,991` bytes. The audit confirms checkpoint format 2,
embedded step `1,635,000` of target `1,650,000`, 57 model tensors including
all 28 required `input_denoiser` tensors, one optimizer, and 55 populated
optimizer-state entries. Training continued as the sole GPU process after the
save.

Across the seventh complete 5,000-update block, reconstruction remained on a
stable plateau: accuracy was `83.27%` versus `83.31%` in the sixth block, raw
loss improved `0.3412 -> 0.3324`, and the weighted auxiliary contribution
improved `0.01024 -> 0.00997`. Main-task metrics remained noisy rather than
showing numerical instability. Exact accuracy moved `49.20% -> 48.13%`,
valid-cell accuracy `95.25% -> 95.42%`, LM loss `0.1445 -> 0.1398`, halt
accuracy `76.13% -> 76.50%`, and sparse shape accuracy `1.13% -> 1.41%`.
The final 1,000-update window was stronger than the block average at `49.84%`
exact, `96.43%` valid-cell, `77.50%` halt, `2.19%` shape, and `0.1134` LM
loss, with `84.45%` input reconstruction accuracy at raw loss `0.3348`.

This checkpoint reinforces the same conclusion as 30k: the conjoint branch is
learning its intended reconstruction objective without collapse, but
pretraining-batch exact accuracy alone cannot establish downstream value. The
prespecified matched continuation and full ARC-1.5/ARC-2 evaluation remain the
decision evidence; no checkpoint is selected post hoc from training noise.

Authoritative artifacts under the remote run root are
`input_denoising_lite/checkpoint_audits/step_1635000.json` and
`analysis/input_denoising_lite_step1635000_training_health.json`.

### Corrected treatment at 40,000 updates

The eighth atomic corrected-treatment checkpoint was written at absolute step
`1,640,000` (`40,000 / 50,000` continuation updates) and independently
validated at `1,244,159,991` bytes. The audit confirms checkpoint format 2,
embedded step `1,640,000` of target `1,650,000`, 57 model tensors including
all 28 required `input_denoiser` tensors, one optimizer, and 55 populated
optimizer-state entries. Training continued as the sole GPU process.

Across updates 35k--40k, masked-input reconstruction accuracy was `83.39%`,
raw reconstruction loss `0.3494`, and weighted auxiliary loss `0.01048`.
Training exact accuracy rebounded from `48.13%` in the preceding 5k block to
`49.66%`; valid-cell accuracy was `95.40%`, LM loss `0.1406`, halt accuracy
`76.28%`, and sparse shape accuracy `1.39%`. The final 1,000-update window was
similar at `48.91%` exact, `95.01%` valid-cell, `78.05%` halt, `1.33%` shape,
and `0.1500` LM loss, with `84.84%` reconstruction accuracy at raw loss
`0.3310`. These fluctuations continue to show a healthy but noisy main
objective and a stable learned reconstruction auxiliary; they do not select a
checkpoint or substitute for the paired downstream evaluation.

Authoritative artifacts are
`input_denoising_lite/checkpoint_audits/step_1640000.json` and
`analysis/input_denoising_lite_step1640000_training_health.json` under the
remote run root.

### Corrected treatment at 45,000 updates

The ninth corrected-treatment checkpoint was atomically written at absolute
step `1,645,000` (`45,000 / 50,000` continuation updates) and independently
audited at `1,244,159,991` bytes. It is checkpoint format 2 with embedded step
`1,645,000` of target `1,650,000`, 57 model tensors including all 28 required
`input_denoiser` tensors, one optimizer, and 55 populated optimizer-state
entries. The GH200 continued training after the save.

Across updates 40k--45k, valid-cell accuracy was `95.51%`, exact accuracy was
`49.69%`, and LM loss was `0.1362`. The input reconstruction branch reached
`84.17%` accuracy at raw loss `0.3277` and weighted auxiliary loss `0.00983`;
halt accuracy was `75.80%`, while shape accuracy remained only `1.38%`. The
trailing 1,000-update window was consistent: `95.62%` valid-cell, `49.84%`
exact, `0.1350` LM loss, `84.22%` input reconstruction accuracy, `0.3244` raw
reconstruction loss, and `0.00973` weighted auxiliary loss. Relative to the
first 1,000 updates, reconstruction accuracy changed `17.59% -> 84.22%`, LM
loss `0.1467 -> 0.1350`, valid-cell accuracy `95.39% -> 95.62%`, and exact
accuracy `43.28% -> 49.84%`. Shape accuracy was identical at `1.41%` in those
two windows. Thus the auxiliary continues to learn without visible main-loss
collapse, but it has not repaired output-boundary prediction; only the
prespecified downstream evaluation can establish useful transfer.

Authoritative artifacts are
`input_denoising_lite/checkpoint_audits/step_1645000.json` and
`analysis/input_denoising_lite_step1645000_training_health.json` under the
remote run root.

### Corrected treatment endpoint at 50,000 updates

The treatment completed at absolute step `1,650,000` on 2026-08-09 at
21:19:25 UTC. Its finalized checkpoint is `1,244,159,991` bytes with SHA-256
`d570137509681c32a8b3a61088903585c47f36cd3cf2745c9d23f25a4e723780`.
The independent endpoint audit passes at embedded step/target step
`1,650,000`, checkpoint format 2, 57 model tensors including all 28 required
`input_denoiser` tensors, one optimizer, and 55 populated optimizer-state
entries. The finalized manifest reconfirms the exact source checkpoint hash,
the example-weighted `51/10/3` batch quota, global batch 64, Adam-atan2,
resumed optimizer state, and dynamic online D4/color/translation augmentation.

The same persistent launcher immediately handed the GH200 to the matched
ordinary continuation from the original step-1.6M source; it did not continue
from the treatment endpoint. The live control command independently shows the
ordinary architecture config, the same three datasets and example-weighted
mixture, seed 42, batch 64, resumed source optimizer, and the same
1.6M-to-1.65M horizon. GPU utilization remained near 100% through the handoff.
The treatment endpoint is concurrently being SHA-verified and prefetched to
the external 8 TB volume for the local full-suite TTT=0 comparison. The
fixed-window 50k W&B health summary is complete. Across the final 5,000
updates, valid-cell accuracy was `95.51%`, exact accuracy `48.70%`, LM loss
`0.1356`, halt accuracy `76.27%`, and sparse shape accuracy `1.33%`. Input
reconstruction reached `84.34%` at raw loss `0.3141` and weighted auxiliary
loss `0.00942`. The trailing 1,000 updates measured `95.76%` valid-cell,
`49.92%` exact, `0.1306` LM loss, `76.25%` halt, `0.39%` shape, and `84.13%`
input reconstruction at raw loss `0.3367`.

The main objective was noisy rather than monotonic: fixed 5,000-update exact
accuracy peaked at `50.45%` in the 15k--20k block and ended at `48.70%`. The
auxiliary learned decisively: early-to-late 1,000-step reconstruction accuracy
changed `17.59% -> 84.13%` and raw loss `1.1651 -> 0.3367`. Over the same
windows, valid-cell accuracy changed `95.39% -> 95.76%`, exact accuracy
`43.28% -> 49.92%`, and LM loss `0.1467 -> 0.1306`; shape accuracy fell from
`1.41%` to `0.39%`. This proves healthy execution and auxiliary learning, not
ARC generalization. The matched control and full-suite downstream metrics
remain the decision evidence.

Authoritative artifacts are
`input_denoising_lite/run_manifest.json`,
`input_denoising_lite/PRETRAIN_COMPLETE`, and
`input_denoising_lite/checkpoint_audits/step_1650000.json`, plus
`analysis/input_denoising_lite_step1650000_training_health.json`, under the
remote run root.

### Historical late-pretraining comparison (non-paired)

For context only, the original source lineage's final 50k W&B history was
exported from
`mindware/arc2026-drm-headtohead/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801`.
Comparing its final 5k block (steps 1.595M--1.600M) with the conjoint
treatment's 40k--45k block gives treatment-minus-history differences of
`-0.20` valid-cell accuracy points, `-6.38` exact-accuracy points, `+0.00672`
LM loss, `-2.67` halt-accuracy points, `+0.0370` halt loss, and `+0.16`
shape-accuracy points. Effective LR is essentially identical
(`6.0013e-6` versus `6.0002e-6`), so LR does not explain that descriptive
gap. The trailing 1k comparison is even noisier and less favorable to the
treatment (`49.84%` versus `59.90%` exact; `0.1350` versus `0.1034` LM loss).

This is intentionally labeled **non-paired and non-causal**. The historical
source predates the corrected example-weighted sampler and used the legacy
family-weighted mixture, has different absolute steps/data draws and a
different augmentation RNG trajectory, and of course lacks the appended
adapter/auxiliary objective. It cannot estimate the conjoint effect. Its value
is narrower: although treatment metrics improved relative to the treatment's
own early window, that internal trend is not unusually strong compared with
normal late-pretraining variation and must not be presented as downstream
evidence. The forthcoming exact-example matched continuation remains the only
valid training-health counterfactual.

Artifacts under the remote `analysis/` directory are
`historical_source_tail_history.json`,
`historical_source_tail1550k_1600k_training_health.json`, and
`historical_source_vs_conjoint45k_nonpaired.json`.

### Quarantined-run training diagnostic (not an evaluation result)

The diagnostics below came from the invalid family-weighted partial run. They
remain useful only for showing that the auxiliary path executes and learns;
they cannot support the matched 80/15/5 scientific comparison.

At optimizer step 1,602,950, W&B contained 59 logged continuation batches.
The mean masked-input reconstruction accuracy rose from `18.15%` over the
first third to `69.41%` over the last third, while raw reconstruction loss
fell from `1.159` to `0.600` and the weighted auxiliary contribution fell from
`0.03477` to `0.01799`. The latest individual batch reached `68.51%`
reconstruction accuracy at loss `0.764`; individual batches are noisy because
their mask rate and task mixture vary. This proves that the appended branch is
learning its intended target-independent auxiliary task and, together with
the gradient test above, can update a representation used by the DRM solver.
It does **not** yet show improved ARC solving: output exact accuracy remains
highly batch-dependent, and the matched ordinary-continuation arm has not run.

### Quarantined first recovery checkpoint

The treatment's first atomic recovery checkpoint was written at absolute step
1,605,000 (5,000 continuation updates). It is 1,244,159,991 bytes with
SHA-256
`feed8b673fc45a3be331fa07b5c418797498f4ee343608271413770173c514b1`.
Direct deserialization verifies checkpoint format 2, embedded step 1,605,000,
target step 1,650,000, 57 model tensors including all 28 input-denoiser
tensors, and one optimizer with 55 populated state entries. The atomically
updated `latest_checkpoint.json` points to the same step. Training continued
at full GPU utilization after this read-only validation, so the watchdog now
has a proven resumable milestone without changing the 50k trajectory.

Across the 100 W&B batches logged through this checkpoint, first-quarter to
last-quarter masked-input reconstruction accuracy changed from `22.49%` to
`76.94%`, raw reconstruction loss from `1.137` to `0.487`, and the weighted
auxiliary term from `0.03410` to `0.01462`. On the independently sampled main
training batches, token accuracy was essentially flat (`95.00%` to `95.27%`)
and exact accuracy changed from `43.00%` to `44.13%`; shape accuracy is too
sparse and noisy (`2.00%` to `0.56%`) to interpret. This is a useful no-collapse
check, not a paired downstream evaluation.

### Quarantined ten-thousand-update checkpoint and shape diagnostic

The next atomic checkpoint was written at absolute step 1,610,000. It is
1,244,159,991 bytes with SHA-256
`f9a126aa22df307a86fb1fd16a7b04a71aef33a7d6b2086fdadb4e4c94303ccb`,
and `latest_checkpoint.json` points to that exact step. Training continued at
full utilization after validation.

Across 206 W&B points through step 1,610,300, the first 40 logged batches
(steps 1,600,050--1,602,000) versus the last 40 (1,608,350--1,610,300) changed
as follows: LM loss `0.1530 -> 0.1373`, valid-cell token accuracy
`94.95% -> 95.58%`, valid-cell exact accuracy `43.36% -> 46.68%`, input-
reconstruction accuracy `35.92% -> 81.07%`, and weighted input auxiliary loss
`0.02994 -> 0.01201`. This is healthy optimization and strong evidence that
the new reconstruction branch continues learning without degrading the main
training objective. It remains training telemetry, not ARC evaluation.

Shape accuracy did **not** improve (`1.88% -> 1.60%`). This is not
mathematically inconsistent with the much higher training exact accuracy:
`exact_accuracy` ignores every `IGNORE_LABEL_ID` cell outside the labeled
output region, whereas `shape_accuracy` checks the predicted non-padding
bounding box. This lineage has `pad_loss_weight=0`, so hallucinated cells
outside an otherwise exact valid region are not penalized by the main token
loss. The current CJ-DRM-lite intervention reconstructs masked query inputs
and deliberately does not change that output-boundary objective. Consequently
the 50k matched experiment remains valid, but a downstream improvement should
not be expected merely from these training shape numbers. The full TTT=0
diagnostic and post-TTT evaluations must decide whether support representation transfer
helps despite the unchanged boundary objective. A later matched boundary-
supervision ablation is justified if shape accuracy remains the dominant
evaluation failure. Existing matched width-1,280 evidence determines the
order: EOS-token loss weight `4` improved pre-TTT macro content accuracy
from `27.58%` to `45.91%` and shape accuracy from `12.00%` to `28.67%`, while
combining EOS `4` with padding-loss weight `0.05` was worse (`35.94%` content,
`23.33%` shape). Therefore the first conditional width-2,048 follow-up should
be EOS `4`, not padding reconstruction or a new height/width head. Keep it out
of the current matched conjoint/control experiment and launch it only if the
full evaluation confirms that output boundaries remain limiting after TTT.

## Full-suite evaluation

The fixed suite contains:

- all 100 ARC-1.5 hard evaluation tasks (100 query outputs); and
- all 120 ARC-AGI-2 evaluation tasks (172 query outputs).

A fail-closed materialized-suite audit confirms 758 official support rows in
the `train` split and 272 official query rows in the `test` split, each using
the same 220 task identifiers and 900-cell encoding. TTT opens only `train`;
query labels are available only to the later evaluator. The audit also pins
the augmentation-suite manifests: aug-0
`b4d564937d72949ce6845062e1901fb30f0e941ca0ac2a74dc36071fb7788aaa`,
AIRV-32
`229cc4b8dcdd0d3191bf693646745552ffceb44b900820dd6e3a7ada56547b5e`,
and AIRV-128
`f7710d43ebf560e4cd1ed57f431841dcd8ef3ea55c39ea4b74ac68ef8084f045`.
The authoritative artifacts are `suite_audit.json` and
`ttt_data_separation_audit.json` in the full-evaluation run. Verified local
copies are under
`/media/jcole75/8T/arc2026-runs/drm_w2048_conjoint50k_full_eval_20260808/`,
with SHA-256 values
`c276fc66e6ff1d813bb3212a01c750bd9505d78fcaf3f6ad990384b3482084bc`
and `a06ae84fe760a1f8e741617d238c318d52171961e8f9d8055879afb2318cca25`
respectively.

The augmentation modes are deliberately different and must not be conflated.
TTT uses fresh online D4, color permutation, and shared-fit translation on the
758 canonical support rows, so no finite stored-view replay drives optimizer
updates. AIRV is inference only and uses deterministic materialized views.
That is not training-data duplication: each augmented task name encodes an
inverse transform, and `evaluators/arc.py` canonicalizes every input and
prediction through `inverse_aug` before hashing, ranking, and voting. The
current `augment_arc_batch` API returns only transformed input/label arrays;
it does not return the inverse-transform identity or rewrite task metadata.
Applying it naively inside evaluation would therefore combine candidates in
different color/spatial frames and invalidate pass@K. A future streamed AIRV
implementation is reasonable for disk efficiency, but it must emit equivalent
per-view inverse metadata and first demonstrate bit-identical rankings against
the fixed suite. The current matched study keeps the established deterministic
AIRV protocol while satisfying the important no-replay requirement for TTT.

An older artifact named
`drm_w2048_step1600k_ttt5k_rl_adamw_full_eval_20260808` is explicitly excluded
from the TTT=0 baseline. Its `full_control` checkpoint is
`selected_ttt10000/checkpoints/step_5000`, produced by full-model TTT on
`arc2_holdout30_aug0_seed626262` at batch 16 and constant `3e-5`; it is not the
untouched step-1.6M source and it never adapted on ARC-1.5 support. Evaluating
that ARC-2-specialized checkpoint on the combined AIRV-32 suite produced zero
for every ARC-1.5 pass@K and ARC-2 pass@1/pass@2 of `3.06%/4.58%`. Those values
remain a cross-domain TTT diagnostic only. They cannot replace or be pooled
with the currently running clean source baseline, which loads the exact
SHA-verified step-1.6M pretraining checkpoint directly and performs no TTT.

Before TTT, a second fail-closed audit recomputes SHA-256 for the source and
both final step-1.65M checkpoints, matches those hashes to the per-arm
pretraining manifests, and requires distinct treatment/control identities. It
also proves that both arms share the exact source checkpoint/config, seed,
Adam-atan2 schedule, dynamic augmentations, code/data-manifest hashes, and
example-weighted `[51,10,3]` batch quota; only the treatment may enable input
denoising. The resulting `checkpoint_audit.json` is required by the final
consolidator, so stale, mixed-lineage, or family-weighted checkpoints cannot
silently enter the table.

The audit also requires `resume_step == start_step` and
`resume_checkpoint == source_checkpoint` for both arms. This matters because
the weighted dataloader's RNG is initialized per invocation: manually
relaunching one arm from an intermediate checkpoint would not reconstruct the
same uninterrupted batch sequence as the other arm. A recovered checkpoint
could still be scientifically useful as an independent continuation, but it
must not be labeled the strict paired stochastic-trajectory comparison. The
current treatment has run uninterrupted from step 1.6M; the same condition is
now a fail-closed requirement for the forthcoming control. The evaluator was
restarted on the strengthened launcher after 25 focused remote tests passed.

A separate persistent milestone monitor now memory-maps every 5,000-update
checkpoint before evaluation. Treatment checkpoints must contain exactly all
28 `input_denoiser` tensors; matched-control checkpoints must contain none;
both must preserve populated optimizer state and the embedded step/1.65M
target. Intermediate checks skip a full 1.2 GB SHA pass to avoid competing with
training I/O, while the pretraining manifest and final evaluation audit still
compute endpoint SHA-256. The evaluator now waits for
`CHECKPOINT_AUDITS_COMPLETE`, so final hash/config agreement cannot substitute
for the tensor-level treatment/control distinction. Launcher:
`scripts/monitor_gh200_w2048_conjoint_checkpoints.sh`.

A second non-GPU monitor waits for each successful tensor audit and exports an
exact W&B slice ending at that checkpoint. It writes one immutable 5,000-step
training-health report per arm/checkpoint plus an atomic `latest` symlink, then
waits for the next audit. The explicit `--end-step` bound prevents telemetry
uploaded after a checkpoint from leaking into its window. After both 50k arms
`compare_conjoint_training_health.py` joins only identical complete windows,
reports treatment, control, and treatment-minus-control for every shared main
metric, and writes `analysis/matched_training_health_comparison.json`. The
monitor then writes `TRAINING_HEALTH_REPORTS_COMPLETE`. Launcher:
`scripts/monitor_gh200_w2048_conjoint_training_health.sh`.

First evaluate the step-1.6M source, continued-pretraining control, and
CJ-DRM-lite checkpoint at TTT=0 with random AIRV-32. Then adapt every arm on
support pairs from the complete suite using exactly 100,000 dynamically
augmented TTT examples: 6,250 optimizer steps at batch 16, Adam-atan2,
constant `3e-5`, and 400 warmup steps. Evaluate each adapted checkpoint with
the same seed, AIRV views, batch size, remasking policy, and aggregation.

The first authoritative full-suite artifact is the untouched step-1.6M source
TTT=0 AIRV-32 baseline. It scored `0.0000%` on ARC-1.5 hard100 at
pass@1/2/5/10/32 and `0.8333%` (`1/120` tasks) on ARC-AGI-2 full120 at every
cutoff. Aggregate cell accuracy was `30.4075%` and shape accuracy `8.7010%`.
The equal ARC-2 cutoffs mean AIRV diversity did not add another solved task;
the sole success was already rank one. Coverage is exact at 100/100 ARC-1.5
tasks/queries and 120 ARC-2 tasks with 172 queries. The source checkpoint audit
passed at step 1,600,000 with SHA-256
`760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81`.
Authoritative artifacts are `source_result.json` and
`evals/zero_shot/source/airv32/step_1600000/metrics.json` under the local early
evaluation run. This row is not a conjoint result; at this historical point
treatment TTT=0 and the matched post-TTT comparison were still outstanding.
Those cells subsequently completed and are summarized in the terminal status
and tables below.

The support/query separation is now independently code-audited rather than
inferred only from filenames. `scripts/audit_ttt_data_separation.py` parses the
exact `finetune_checkpoint.py` used by the waiting evaluator and requires its
single adaptation dataloader call to specify `split="train"` and
`test_set_mode=False`. It separately hashes all train/test arrays and metadata.
The remote audit passed against finetune source SHA-256
`fcf87bf4c8963ac1dbd167727613cb13b098d067036181cc348bf24bcd90733d`:
758 support rows enter TTT, while the 272 query rows and their labels remain in
the test split. The artifact is `ttt_data_separation_audit.json` under the full
evaluation run, and its completion marker is required before the waiting
launcher proceeds. Thirty-two focused remote evaluator/provenance tests pass.

The CJ-DRM-lite checkpoint has three post-TTT branches. The prespecified
causal branch retains the adapter parameters but sets
`input_denoising_aux_weight=0` **and**
`input_denoising_clean_probability=1`, so its TTT inputs and gradient objective
match ordinary output-denoising while retaining the appended module only for
strict checkpoint compatibility. This second override is essential: weight
zero alone would still mask half of query inputs before the shared DRM
forward. The corrected primary branch therefore isolates transfer from the
requested 50k pretraining.

The practical co-primary begins with the trained `0.03` reconstruction weight
and `0.50` clean probability. It holds both regimes fixed through the first
half of the 6,250-step TTT stage, linearly anneals the auxiliary scale to zero
from 50% through 90%, then holds the final 10% on clean inputs with no input
auxiliary. The effective clean probability simultaneously rises to `1.0`, so
the last 625 optimizer updates see clean query inputs and an ordinary output-
denoising objective. This preserves possible early adaptation benefit while
ending with a substantive consolidation phase in the exact inference input
regime. The schedule is a deterministic
function of local optimizer step and total stage steps, so checkpoint resume
does not restart the anneal. W&B records both the auxiliary scale and effective
clean probability. A third control keeps the `0.03` auxiliary and `0.50` clean
probability fixed throughout TTT, explicitly measuring the remaining endpoint
train/inference mismatch. Inference itself never corrupts query inputs or uses
the reconstruction auxiliary in any branch.

This annealed branch is the main practical conjoint-TTT hypothesis, not merely
a bookkeeping ablation. Input corruption can regularize the early support-set
updates and teach the model to recover task-relevant structure, but leaving it
on through the endpoint asks the adapted model to optimize a different input
distribution from the one used by AIRV. Annealing both corruption and its
auxiliary loss to zero gives the optimizer a clean-input consolidation phase;
clean AIRV then evaluates the same regime reached by the final TTT updates.
The matched fixed-input-denoising branch measures whether retaining the
regularizer is actually preferable despite that mismatch, while the clean
no-auxiliary branch isolates transfer from conjoint pretraining itself.

The waiting evaluator now verifies the realized endpoint rather than trusting
only those schedule settings. After the annealed arm finishes,
`scripts/audit_finetune_input_denoising_endpoint.py` reads
`finetune_report.json` and requires optimizer step `6,250`, anneal scale `0`,
effective clean probability `1`, masked-cell fraction `0`, reconstruction
weight `0`, and weighted auxiliary loss `0`. It atomically writes
`input_denoising_endpoint_audit.json`; any missing or nonzero residual aborts
the launcher before AIRV. Seven direct endpoint tests and the expanded remote
evaluator/provenance suite pass (`61 passed`). The final combined JSON and
Markdown summarizer also requires this passing endpoint artifact, validates
its five realized zero-denoising metrics and exact step, and refuses to emit
tables if the proof is absent or inconsistent. It likewise requires the
independent `ttt_data_separation_audit.json`, including its parsed single
`split="train"`, `test_set_mode=False` dataloader contract, explicit proof
that query labels were not loaded, exact 758/272 support/query row counts, and
SHA-256 identities for the finetune source and all six train/test artifacts.
The rendered full table retains ARC-1.5 and ARC-2 `pass@1`, `pass@2`,
`pass@5`, `pass@10`, and `pass@max` separately, plus cell/shape accuracy and
the corresponding treatment-minus-control table; it does not hide `pass@10`
inside the maximum-view column.

A 2026-08-10 preflight found that the live waiting evaluator had the current
launcher and summarizer but its original worktree still contained the
pre-annealing `pretrain.py`, recurrent-model, and loss code. Left alone, that
would have mislabeled fixed input corruption as the annealed arm. The running
matched-control trainer was not restarted: its Python process had already
loaded its training modules and continued normally. Before updating the
waiting evaluator's on-disk code, the exact training source was archived as
`training_source_before_ttt_anneal_sync_20260810.tar.gz` (SHA-256
`2053c386db3ef78bdaa891a8ee6e2580d86fcf0463fdd84a9e27b560308711e6`).
The evaluator now writes `evaluator_code_audit.json` and refuses to proceed
unless the executable schedule produces scales `1.0`, `0.5`, and `0.0` at the
prespecified early/middle/clean-tail points, the model consumes the auxiliary
scale, and inference input denoising is false. Its current audit passes
(SHA-256 `2ccec97ae02e8a249ffb9954792b86c67e5e84f1a49ebbabd41b0a011d5ddc71`),
and 22 focused remote tests plus the live audit passed before the evaluator
returned to its checkpoint wait. Both provenance artifacts are mirrored under
`/media/jcole75/8T/arc2026-runs/drm_w2048_conjoint50k_training_comparison_20260809/`.

The Markdown also prints the prespecified AIRV-128 criterion and exact list of
qualifying treatments. The consolidator recomputes that list from validated
AIRV-32 rows and rejects either a mismatched boolean decision or a selectively
edited qualifying-arm list.
To isolate what the 50k continuation itself changed before TTT, the report now
adds three explicit TTT=0 delta rows: matched control minus the step-1.6M
source, conjoint treatment minus source, and conjoint treatment minus matched
control. Each retains the complete per-suite pass/cell/shape columns. This
separates ordinary additional-pretraining gains from the incremental effect of
the input-denoising objective instead of relying on visual subtraction across
raw rows.

A static handoff regression additionally requires 5,000-step checkpointing
with retention 12 (enough for all ten milestones per arm), treatment before
matched control, the overall completion marker only after both arms, and the
evaluator's pretraining-complete plus all-checkpoints-audited waits before its
first TTT=0 call. It also pins the monitor's exact ten checkpoint steps.

A subsequent runtime-path audit caught and corrected a late summary-stage path
bug before evaluation began. The launcher's duplicated inline parser indexed
`step_<n>` as though it were the `airv<n>` directory, so it would have run every
expensive arm and then failed while constructing the AIRV-128 decision. Both
summary passes now reuse `summarize_conjoint_full_eval._row`, the same validated
parser that checks candidate diagnostics and the real
`evals/<stage>/<arm>/airv<n>/step_<n>/metrics.json` shape. A regression requires
all three launcher imports/calls to stay on that parser and forbids the old
negative path offset. The focused checkpoint/evaluator plus full-summary suite
passes remotely (`35 passed`), local and remote launcher hashes match, and the
still-waiting evaluator session was restarted so its shell must read the
corrected file before any GPU evaluation starts.

AIRV-128 confirmation runs if either the causal no-auxiliary branch or the
annealed practical branch lexicographically beats the matched control at
AIRV-32. The fixed-auxiliary branch is reported but cannot independently
trigger confirmation.

These TTT settings are empirical rather than inherited defaults. On the same
step-1.6M width-2048 lineage, the matched screen selected Adam-atan2 `3e-5`
over Adam-atan2 `6e-5`, Adam-atan2 `1e-4`, and three Muon points; a separate
screen selected batch 16 over 12, 20, and 24. The full launcher preserves the
selected 400-step warmup and then holds `3e-5` constant. The 6,250-step horizon
changes only the exposure budget to the requested 100,000 examples.

AIRV-128 is a confirmation stage for the matched treatment/control comparison
and runs only if the prespecified AIRV-32 ordering favors either causal or
annealed CJ-DRM-lite. Report ARC 1.5 and ARC-2 pass@1/2/5/10/max separately,
plus cell and shape accuracy.

To avoid making the first treatment result wait behind the second 50k
pretraining arm, an independent local watcher stages the exact audited full
suite on the external 8 TB volume. As soon as the treatment-specific
`PRETRAIN_COMPLETE` marker exists, it transfers the step-1.65M checkpoint with
resumable SHA-verified rsync, verifies its embedded step, optimizer state, and
all 28 input-denoiser tensors, and checks the local AIRV-32 manifest against
the remote suite audit. It then waits for an idle local CUDA device and runs
the clean-input, pre-TTT AIRV-32 evaluation at batch 128. This does not occupy
or delay the GH200: the remote launcher proceeds immediately into the matched
ordinary continuation. The local evaluator is
`DenoisingRecursionModels/scripts/run_local_w2048_conjoint_treatment_early_full_eval.sh`;
its immutable outputs live under
`/media/jcole75/8T/arc2026-runs/drm_w2048_conjoint50k_treatment_early_full_eval_20260809/`.
The endpoint also emits
`source_vs_treatment_candidate_ranks.json`, which decomposes every pass@K
change into exact query gains/losses and reports correct-answer rank, votes,
scores, and candidate diversity. A separate live waiter guarantees this
artifact is generated for the already-running evaluator even though its shell
started before the postprocessor was added.
All aug0/aug32/aug128 staged directory contents were checksum-compared with
the remote source and are byte-identical; the realized row counts are
`758/272`, `25,014/8,976`, and `97,611/35,031` train/test rows respectively.
The aug32 checkpoint watcher is live in tmux session
`drm_w2048_conjoint_treatment_early_eval_20260809` behind a restart loop.
ShellCheck and `bash -n` pass, as do the 17 focused checkpoint/full-summary
tests. After adding a launcher regression that proves the source and treatment
share their batch, suite, seed, remasking, and pass@K settings, the broader
checkpoint/evaluator/full-summary selection passes (`45 passed`). The
validator explicitly treats `num_aug=32` as 32 requested
augmentations plus the canonical stored view, avoiding an off-by-one row-count
assumption while preserving the established AIRV-32 evaluator protocol.
The same watcher first runs the exact step-1.6M source checkpoint as an early
matched baseline rather than leaving the local GPU idle. The local source is
1,240,701,479 bytes with SHA-256
`760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81`,
identical to the pretraining launcher's prespecified source. Its tensor audit
passes at embedded step/total-step 1,600,000 with 29 model tensors, no
input-denoiser keys, and one optimizer containing 27 populated state entries.
The source AIRV-32 full evaluation began at 2026-08-09 15:18 CDT on the local
RTX 3090: 8,976 test rows in 71 batches of 128, clean inputs, random remasking,
and pass@1/2/5/10/32. The treatment uses the identical evaluator settings after
its checkpoint transfer and adapter audit.

A separate non-GPU prefetch watcher removes the remaining serialized network
delay. It waits only for the treatment arm's `PRETRAIN_COMPLETE`, downloads
step 1.65M under a hidden temporary filename, verifies its SHA-256 against the
finalized remote run manifest, and atomically renames it into the evaluator's
model directory. If the main evaluator reaches the endpoint concurrently, the
two downloads use different paths and the prefetch promotes only after proving
the existing final file is identical. Its launcher is
`scripts/prefetch_local_w2048_conjoint_treatment_endpoint.sh`; completion is
`TREATMENT_ENDPOINT_PREFETCH_COMPLETE` under the local early-evaluation run.
The transfer completed at 2026-08-09 16:38 CDT: 1,244,159,991 bytes were
atomically promoted only after reproducing treatment SHA-256
`d570137509681c32a8b3a61088903585c47f36cd3cf2745c9d23f25a4e723780`.
At the 21:53 UTC audit, the source AIRV-32 evaluation had completed 42 of 71
batches (5,376 of 8,976 views) with the RTX 3090 fully utilized; no metrics
file existed yet, so this is progress evidence only, not a result.

That source evaluation completed at 22:58 UTC with all 220 tasks and 272 query
outputs present in the candidate diagnostics. At clean-input TTT=0 AIRV-32,
the step-1.6M source scored `0.00%` pass@1/2/5/10/32 on ARC-1.5 hard100 and
`0.83%` on every corresponding ARC-2 full120 metric. The sole correct query was
`arc2_full120::981571dc`, already ranked first; AIRV therefore added no further
coverage. Overall valid-cell accuracy was `30.41%` and shape accuracy `8.70%`.
The parsed artifact is `source_result.json` under the local early-evaluation
run, backed by `metrics.json` and 272 independently checked candidate rows.
This is the requested pre-TTT floor, not the practical post-TTT result and not
yet evidence of held-out zero-shot generalization.

A follow-up pretraining-overlap audit found that this benchmark is not cleanly
held out from the source corpus. The NVARC-v2 `identifiers.json` contains
`13,414` task families whose identifier includes `981571dc`: `12,390` are
`nvarc_full` and `1,024` are explicitly `re_arc_eval`. It also contains
`18,060` `nvarc_full` families whose identifier includes `3a25b0d8`, plus the
manifested `178,442` `arc_one_point_five` families. These identifiers prove
benchmark task-family/template derivation but do not by themselves prove that
an exact official query/output pair occurred in training. They are sufficient,
however, to prohibit calling either ARC-2 exact candidate or the ARC-1.5 rows a
clean pretraining-held-out zero-shot solve. Use `TTT=0` or `pre-TTT` for these
tables. Of 120 ARC-2 evaluation ids, 90 occur directly in the NVARC-v2 family
inventory. The remaining 30 ids cover 50 official queries; a post-hoc slice of
the existing candidate diagnostics scores exactly `0.00%` pass@1/2/5/10/32
for both the source and treatment. Historically, DRM had never produced a
demonstrated held-out pre-TTT exact solve. The new full-suite exact answers are
the first TTT=0 AIRV observations, but none survives even this
identifier-absent slice. This is an id-level audit only: a genuinely held-out
evaluation must use task families
excluded by construction from all three pretraining pools, with canonical
transformation-aware deduplication rather than id matching alone.
The complete machine-readable audit is
`/media/jcole75/8T/arc2026-runs/drm_w2048_conjoint50k_treatment_early_full_eval_20260809/pretraining_eval_id_overlap.json`
(SHA-256
`3ba37a0e44876b42ef34f84ce6f116deaffcfeea6b5862b9d7c5a322c3ad62e2`).
It is generated by `scripts/analyze_pretraining_eval_overlap.py`, which
requires exact delimited identifier tokens, reports component counts, and
recomputes task-macro pass metrics for any number of candidate-diagnostic arms.

A direct submission-versus-gold shape audit explains much of that floor. On
ARC-1.5, attempt 1 and attempt 2 match the target dimensions on only `21/100`
queries each. None of the gold outputs is 30x30, yet the model emits 30x30 on
`36/100` first attempts and `27/100` second attempts. On ARC-2, the respective
shape-match counts are `48/172` and `47/172`; only `21/172` gold outputs are
30x30, while `59/172` and `53/172` predictions use that full-canvas shape.
Thus the pre-TTT model has both a severe transformation failure and a strong
full-canvas shape bias. Outcome RL cannot repair this particular source pool:
271 of 272 queries contain no correct candidate anywhere in AIRV-32. The
causally sensible sequence remains TTT to create candidate coverage, followed
by RL to improve ranking or robustness.

This audit is now reproducible rather than an ad hoc calculation.
`scripts/analyze_arc_submission.py` accepts both standard solution lists and
the namespaced full-suite `test_puzzles.json`, reports each group separately,
and measures top-2 shape coverage, best cell accuracy conditional on a matching
shape, and target-versus-predicted full-canvas rates. The source artifact is
`source_shape_diagnostic.json` under the local early-evaluation run: overall
top-2 shape coverage is `34.19%`, while mean best shape-aligned cell accuracy is
only `23.60%`. Both local and remote full-evaluation launchers now create the
same report for every arm even when reusing cached metrics, so the final tables
can be supplemented with a matched distinction between dimension recovery and
transformation recovery. The complete
local suite passes `821` tests and the deployed remote focused suite passes
`32`; launcher and diagnostic-script SHA-256 values match across machines.

The local treatment endpoint was then re-audited at embedded step 1,650,000,
reproducing SHA-256
`d570137509681c32a8b3a61088903585c47f36cd3cf2745c9d23f25a4e723780`, all
28 input-denoiser tensors, and 55 populated optimizer-state entries. Its
identical clean-input TTT=0 evaluation completed at 2026-08-10 03:25 UTC
with all 220 tasks, 272 queries, and 8,976 AIRV-32 views present. Its provenance
explicitly records that input denoising is disabled at inference.

| Historical local source-vs-treatment screen (confounded) | ARC-1.5 p1 | p2 | p5 | p10/p32 | ARC-2 p1 | p2 | p5 | p10/p32 | Cell acc. | Internal shape acc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Step-1.6M source | 0.00% | 0.00% | 0.00% | 0.00% | 0.833% | 0.833% | 0.833% | 0.833% | 30.407% | 8.701% |
| Conjoint treatment | **1.00%** | **1.00%** | **2.00%** | **2.00%** | 0.833% | 0.833% | 0.833% | **1.250%** | **63.665%** | 8.723% |

The paired candidate report shows no lost exact query. The source solution
`arc2_full120::981571dc` remains rank one. The treatment adds
`arc15_hard100::task_30` at rank one, `arc15_hard100::task_7` at rank three,
and query one of `arc2_full120::3a25b0d8` at rank ten. Oracle-covered queries
therefore rise `1 -> 4`; mean unique candidates move `32.48 -> 28.03`. Direct
submission scoring also shows ranked top-two shape coverage `34.19% -> 72.79%`
and mean best shape-aligned cell accuracy `23.60% -> 57.12%`. The evaluator's
internal per-view shape metric remains nearly flat (`8.701% -> 8.723%`), so the
large top-two shape gain reflects candidate generation and ranking rather than
a comparable change in that internal training-style diagnostic.

The exact-candidate vote counts further separate robust modes from exploratory
coverage. Each AIRV-32 query has 33 identity-plus-augmentation outputs. The
shared `981571dc` answer receives `30` source votes and `16` treatment votes,
while the treatment-only `task_30`, `task_7`, and `3a25b0d8` answers receive
`18`, `4`, and `1` votes respectively. Thus conjoint produces one additional
dominant exact mode, one weaker repeated mode, and one singleton; “four exact
candidates” must not be read as four equally stable pre-TTT capabilities. The
durable rank/vote comparison SHA-256 is
`986260d159c22a70e6e06a22889d618f3f3627bf4adcdb221d0ac88626a3570f`.

These are the first exact DRM candidates observed without per-task TTT in this
project, resolving the apparent contradiction with earlier zero-solve runs.
Because their task families are represented in the pretraining corpus, the
claim is capability recovery under TTT=0 AIRV, not novel held-out ARC
generalization. The matched ordinary continuation is still the causal control
for whether conjoint denoising caused the `1 -> 4` coverage change.

The paired result is robust to ARC task clustering. The reproducible
`source_vs_treatment_shape_paired.json` diagnostic bootstraps whole tasks
(`20,000` draws, seed `20260810`) and labels itself post-hoc rather than a
selection rule. Across all 220 tasks and 272 queries, top-two shape coverage
gains on 112 queries, loses on 7, remains wrong on 67, and remains correct on
86. The coverage delta is `+38.60` points with a whole-task 95% bootstrap
interval of `[+31.80,+45.38]`; best shape-aligned cell accuracy improves
`+33.52` points with interval `[+27.99,+39.01]`. Both groups agree: the cell
delta is `+32.16` points on ARC-1.5 and `+34.31` on ARC-2. Full-canvas attempt
frequency simultaneously falls `32.17% -> 8.82%`. This strengthens the claim
that the endpoint learned useful clean-input geometry, while the unmatched
extra-50k-update confound still prevents attributing that gain specifically to
the conjoint objective.

The label-blind source+treatment ensemble is diagnostic rather than beneficial.
The observed candidate sets have only `0.1875` shared predictions per query on
average (`0.00472` mean Jaccard) and the same top-one prediction on `5.15%` of
queries, confirming a large distributional change. But every correct source
candidate is also present in the treatment and all three new correct candidates
are treatment-only. Equal-source voting exactly matches the treatment pass
curve, while RRF60 lowers p1 and p5. Do not deploy the source+treatment ensemble;
retain it only as evidence that the treatment changed the candidate pool. Full,
ARC-1.5, and ARC-2 artifacts are the three
`source_treatment_label_blind_ensemble_*.json` files under the local evaluation
run.

These results reject the strongest failure hypothesis: the 50k endpoint is not
merely learning its side reconstruction head while leaving clean pre-TTT ARC
behavior unchanged. They do **not** identify the cause as conjoint denoising,
because the treatment also received 50k additional pretraining updates. The
ordinary step-1.65M continuation is still required for the causal comparison,
and post-TTT metrics remain the practical decision endpoint.

The matched-control continuation wrote and independently audited its first
step-1,605,000 checkpoint while continuing on the GH200. Its fixed 5,000-step
W&B window contains the same 100 logged batches as the treatment. The ordinary
control averaged `95.63%` valid-cell accuracy, `55.23%` exact accuracy,
`1.16%` shape accuracy, and `0.1339` LM loss, versus `94.93%`, `44.95%`,
`1.13%`, and `0.1553` for the conjoint arm. This is expected to favor the
control on its own clean-input training objective because the treatment masks
query inputs and pays an additional reconstruction loss; it is a health
comparison, not evidence that the treatment hurts clean ARC generalization.
The treatment simultaneously learned its distinct auxiliary, reaching
`78.17%` mean masked-input reconstruction accuracy in the final 1,000 updates
of that block with weighted auxiliary loss `0.01437`.

The first control report exposed a monitor-only W&B projection bug: asking the
API for treatment-specific input-denoising fields caused the control history
query to return no rows even though its absolute-step telemetry was current.
The reader now retries without an explicit field projection and lets the
existing aggregator ignore absent arm-specific metrics. A focused local and
remote regression passes (`5 passed`), the repaired monitor emitted the exact
step-1,605,000 report, and the trainer was never restarted or modified. The
complete local DRM suite passes (`821 passed`).

The matched control then reached absolute step `1,610,000` without an
interruption. Its second atomic checkpoint is `1,240,701,479` bytes and passed
independent deserialization at embedded step `1,610,000` of target
`1,650,000`, with 29 model tensors, no input-denoiser keys, one optimizer, and
27 populated optimizer-state entries. The repaired monitor automatically
emitted the corresponding 10k health report. Across the second 5,000-update
block, control versus conjoint means were `95.88%` versus `95.30%` valid-cell,
`57.53%` versus `48.33%` exact, `1.53%` versus `1.52%` shape, and `0.1255`
versus `0.1433` LM loss. The treatment simultaneously averaged `79.69%`
masked-input reconstruction accuracy and `0.01287` weighted auxiliary loss.
As at 5k, the clean control's advantage on its own training objective is an
expected health observation; only matched clean TTT=0 diagnostics and post-TTT
ARC metrics can decide the downstream effect. TTT=0 is not a held-out
zero-shot claim because benchmark-derived task families occur in pretraining.

The next matched audit joins all seven complete 5,000-step windows through
absolute step `1,635,000`. Treatment-minus-control exact-accuracy deltas were
`-10.28`, `-9.20`, `-7.97`, `-6.70`, `-7.67`, `-7.27`, and `-8.00`
percentage points; LM-loss deltas were `+0.02136`, `+0.01783`, `+0.01258`,
`+0.01335`, `+0.01381`, `+0.01478`, and `+0.01369`. Thus the initial
main-task gap narrowed substantially but had not closed by 35k updates, and
the improvement was not monotonic. In the matched final 1,000-update window
ending at 1.635M, the treatment remained `9.375` points lower on training
exact accuracy and `0.00738` higher on LM loss; valid-cell accuracy was only
`0.136` point lower. These are 100-log-point windows per 5k block, not
individual checkpoint evaluations.

The step-`1,640,000` audit adds an eighth matched 5,000-update block. Its
treatment-minus-control deltas are `-7.30` percentage points in exact accuracy,
`-0.39` point in valid-cell accuracy, `+0.01326` LM loss, and `-0.016` point in
shape accuracy (effectively tied at this logging resolution). In the trailing
1,000-update window, the exact-accuracy gap is smaller at `-5.70` points and
the halt-accuracy gap has narrowed to `-0.78` point, but LM loss remains
`+0.01397` higher. This remains optimization-health evidence on different
training objectives, not a downstream verdict: the conjoint arm is asked to
reconstruct masked inputs and the ordinary control is not. The durable paired
artifact is
`/media/jcole75/8T/arc2026-runs/drm_w2048_conjoint50k_training_comparison_20260809/common_to1640000_comparison.json`
(SHA-256 `6918b075fe0c400f493cb5257990dc502c1fdd964e18ea4fb27cecbfc42ac9bc`).
The live health monitor now processes treatment and control together at every
shared 5,000-step milestone, atomically emits `common_to<step>_comparison.json`,
and advances a validated latest-comparison symlink. Thus the 1.645M and 1.65M
paired reports no longer require a manual post-hoc comparison.

The ninth matched checkpoint at `1,645,000` passed the same embedded-step,
tensor-key, and optimizer-state audit while the trainer continued into its
final block. In the 40k--45k window, conjoint minus control is `-6.38`
percentage points exact accuracy, `-0.334` point valid-cell accuracy,
`+0.00890` LM loss, `-2.52` points halt accuracy, and `+0.031` point shape
accuracy. The trailing 1,000-update differences are `-6.02` points exact,
`-0.318` point valid-cell, `+0.00901` LM loss, and `-2.19` points halt
accuracy. The auxiliary itself continues improving: reconstruction accuracy
is `84.17%` over the full 5k block and `84.22%` over its trailing 1k, with
weighted loss `0.00983` and `0.00973`. This is the smallest full-block
main-output exact/loss deficit so far, but the advantage remains with the clean
control on its own objective; downstream clean TTT/AIRV remains the causal
decision. The mirrored artifact is
`/media/jcole75/8T/arc2026-runs/drm_w2048_conjoint50k_training_comparison_20260809/common_to1645000_comparison.json`
(SHA-256 `f492f5a29176b88ad0ba8d9c6358b75e991b09d49d2b0312c884f0f6e1c8fbe5`).

| 5k window endpoint | Control exact | Conjoint exact | Exact delta | Control LM | Conjoint LM | LM delta | Input reconstruction |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.605M | 55.23% | 44.95% | -10.28 pp | 0.13390 | 0.15525 | +0.02136 | 59.29% |
| 1.610M | 57.53% | 48.33% | -9.20 pp | 0.12550 | 0.14333 | +0.01783 | 79.69% |
| 1.615M | 57.44% | 49.47% | -7.97 pp | 0.12281 | 0.13539 | +0.01258 | 80.09% |
| 1.620M | 57.16% | 50.45% | -6.70 pp | 0.11966 | 0.13301 | +0.01335 | 82.10% |
| 1.625M | 56.77% | 49.09% | -7.67 pp | 0.12314 | 0.13695 | +0.01381 | 82.78% |
| 1.630M | 56.47% | 49.20% | -7.27 pp | 0.12971 | 0.14449 | +0.01478 | 83.31% |
| 1.635M | 56.13% | 48.13% | -8.00 pp | 0.12606 | 0.13975 | +0.01369 | 83.27% |
| 1.640M | 56.95% | 49.66% | -7.30 pp | 0.12734 | 0.14060 | +0.01326 | 83.39% |
| 1.645M | 56.06% | 49.69% | -6.38 pp | 0.12729 | 0.13620 | +0.00890 | 84.17% |
| 1.650M | 55.14% | 48.70% | -6.44 pp | 0.12055 | 0.13559 | +0.01505 | 84.34% |

The endpoint confirms that the clean-objective gap did not close during the
last block. Across updates 45k--50k, conjoint minus control is `-6.44`
percentage points exact accuracy, `-0.489` point valid-cell accuracy,
`+0.01505` LM loss, `-2.00` points halt accuracy, and `-0.03` point sparse
shape accuracy. In the trailing 1,000 updates the exact gap is `-6.41` points,
valid-cell gap `-0.312` point, and LM gap `+0.01293`. Input reconstruction is
still healthy at `84.34%` over the final 5k block. The complete paired history
is `analysis/matched_training_health_comparison.json` under the remote run
root, SHA-256
`6b0dca1be7723df16d3a2958d66ef2ee83465691b623f0f77b847bccccc4b48a`.
These training metrics favor the ordinary control on its own denoising
objective; only the matched clean TTT/AIRV evaluation can determine whether
the auxiliary's geometry benefit compensates downstream.

The difference is not a logging artifact from adding the auxiliary to
`train/lm_loss`: the loss head records main output-denoising LM loss before
separately adding the already-weighted input-reconstruction term to the total
optimization loss. Input corruption also uses a dedicated step/rank-seeded
generator, so it does not shift the ordinary diffusion RNG stream. The
remaining interpretation is the intended objective tradeoff: half of the
treatment examples contain corrupted query inputs and the adapter competes
for shared capacity. Its auxiliary did learn—mean reconstruction accuracy in
the seven blocks rose from `59.29%` to `79.69%`, `80.09%`, `82.10%`,
`82.78%`, `83.31%`, and `83.27%`, while weighted auxiliary loss fell from
`0.02150` to `0.01287`, `0.01159`, `0.01062`, `0.01028`, `0.01024`, and
`0.00997`. The clean full-suite evaluation must determine whether that
robustness transfers; if it does not, increasing the fixed auxiliary weight is
not supported by these curves.

The reproducible common-window artifact is
`/media/jcole75/8T/arc2026-runs/drm_w2048_conjoint50k_training_comparison_20260809/common_to1635000_comparison.json`
(SHA-256 `0a36938a9e8577e558a928fd931d4840383690c3ae79167afe84877cb44b55b8`).
The treatment's complete 50k history and the control's refreshed partial
history are stored beside it. The comparison deliberately stops at 1.635M;
later treatment-only windows are not presented as matched evidence while the
control is still training.

A tensor-level matched update-geometry audit at the same 1.620M boundary adds
an important qualification. Over the 103,392,099 parameters shared by source,
treatment, and control, treatment and control moved almost the same L2 distance
from the 1.6M source (`6.9015` versus `6.7923`, norm ratio `1.016`). They did
not, however, take the same path: global update cosine is only `0.5687`, the
treatment-minus-control distance is `93.63%` of the control update norm, and
only `66.42%` of parameters changed in the same sign among the nonzero union.

This divergence is overwhelmingly in the two recurrent blocks. They account
for `84.47%` of treatment update energy, `83.03%` of control update energy, and
`99.72%` of the squared treatment-control difference. Their update cosines are
`0.4620` and `0.5107`. By contrast, the LM-head update remains almost collinear
(`0.9957` cosine), while the query-input embedding is the most directionally
different smaller component (`0.3298` cosine and `1.97x` treatment/control
update norm). Support-encoder groups are intermediate (`0.72`--`0.82`
cosine) apart from its tiny token embedding (`0.9844`). The treatment also
contains exactly the expected 28 appended
input-denoiser tensors and no unexpected shared-architecture mismatch.

Therefore the conjoint treatment is not merely learning a side head while the
ordinary solver follows the control trajectory. Corrupted inputs and the
shared auxiliary signal redirect the recurrent computation broadly even with
explicit feedback disabled. This is descriptive parameter geometry, not a
generalization result; only the matched clean evaluation can say whether that
redirected path is useful. It does argue against interpreting a failed result
as “the adapter never coupled,” and against increasing its weight before the
current downstream evidence is known.

The reusable implementation is
`scripts/compare_checkpoint_update_geometry.py`; the preserved local artifact
is
`/media/jcole75/8T/arc2026-runs/drm_w2048_conjoint50k_training_comparison_20260809/update_geometry_step1620000.json`.
It uses memory-mapped CPU tensors, validates matched embedded steps and allowed
appended keys, and never loads CUDA. Four focused synthetic tests cover the
known geometry, control-architecture identity, treatment append allowlist, and
shape consistency. The live GH200 remained at 100% utilization during the
completed low-priority four-core audit.

The same audit is queued at the true 50k endpoint in persistent session
`drm_w2048_conjoint_update_geometry_1650k_20260809`. The launcher
`scripts/run_gh200_w2048_conjoint_update_geometry.sh` waits for the matched
pretraining completion marker, requires both embedded step-1,650,000
checkpoints, and writes `common_step1650000.json` plus a terminal marker. It is
CPU-only, constrained with `nice -n 15`, `taskset -c 0-3`, and four BLAS
threads; the live GH200 remained at 100% utilization after launch. The 20k
geometry remains an interim matched snapshot until this endpoint artifact is
available.

Launcher:
`DenoisingRecursionModels/scripts/run_gh200_w2048_conjoint50k_full_eval.sh`.
Before writing the completion marker, the launcher now runs a fail-closed
consolidator that requires every TTT=0 and post-TTT AIRV-32 arm, requires
all four AIRV-128 arms exactly when the prespecified confirmation gate fires,
and recomputes that gate from the primary treatment/control metrics. For every
arm it also requires the evaluator's candidate diagnostics, proves exact
coverage of 100 ARC-1.5 tasks/100 queries and 120 ARC-2 tasks/172 queries, and
independently reproduces every reported pass@K. These metrics follow the
evaluator's standard **task average**: each task contributes its fraction of
correct test queries, and then the task scores are averaged. ARC-2 is therefore
not treated as a flat average over its 172 queries. The consolidator writes
`combined_summary.json` and a human-readable `combined_summary.md` containing
separate ARC-1.5/ARC-2 tables plus primary-treatment-minus-control deltas.
Every TTT=0 and post-TTT delta now also carries paired task-level
win/tie/loss counts and deterministic 95% percentile intervals from 10,000
paired bootstrap resamples for pass@1/2/5/10/max. Pairing is by the exact
namespaced task identity, and the consolidator aborts if treatment/control task
sets differ or if the paired mean fails to reproduce the task-averaged metric
delta. The Markdown keeps the main tables compact by rendering the paired
analysis for pass@1 and pass@2; the JSON retains all pass metrics. These
intervals are descriptive and do not modify the prespecified AIRV-128 trigger.
Eleven focused local and remote report/provenance tests pass; the complete
local DRM suite passes (`821 passed`).

## Self-correcting transition pretraining after the matched 50k study

[Generalized Discrete Diffusion with Self-Correction
(SCDD)](https://arxiv.org/abs/2603.02230) highlights a limitation shared by
ordinary DRM output denoising and the current conjoint treatment: an absorbing
MASK objective teaches how to fill unknown cells but does not directly train
the model to replace a visible, plausible, wrong token. SCDD adds a separately
controlled uniform transition over non-MASK tokens during pretraining. Its
uniform-noise marginal is zero at the clean and fully masked endpoints, peaks
midway through diffusion, and the paper tests peak ratios `0.1` and `0.2`.
The full method also derives a different closed-form backward process that can
correct tokens without remasking, so merely adding random token replacement to
DRM must be called an **SCDD-inspired corruption ablation**, not SCDD.

This direction is complementary to conjoint input/output denoising. Conjoint
training asks whether recovering corrupted *inputs* improves task induction;
uniform output transitions ask whether the solver can directly revise a
visible wrong *answer* cell. The current 50k treatment does not test that
hypothesis and should finish unchanged. A later bounded screen should resume
the same source checkpoint for 10k steps under the exact 80/15/5 data mixture
and compare:

1. the ordinary absorbing-MASK continuation,
2. mixed MASK plus symmetric uniform output corruption with peak `0.1`, and
3. the same mixed corruption with peak `0.2`.

All three arms must match examples, optimizer, batch, augmentation, LR, and
checkpoint schedule. The mixed marginal should preserve the ordinary mask
probability and allocate an additional
`p_uniform(t) = p_peak * 4 * t * (1 - t)` probability to a uniformly sampled
non-MASK vocabulary token, failing closed if mask plus uniform mass exceeds
one. Track visible-wrong-token recovery separately from masked-cell recovery.
Evaluate every checkpoint under both ordinary remasking and the new
draft--refine decoder at matched NFE on ARC-1.5 hard100 and full ARC-2.

The training-side corruption mechanics are now implemented, default-off, as
`diffusion_uniform_transition_peak`. Zero follows the historical MASK path
without an extra random draw. A positive peak partitions one shared uniform
draw into MASK, visible-uniform, and clean states, samples the visible token
only from the non-MASK vocabulary, and aborts if the combined transition mass
exceeds one. Training metrics separately report uniform-transition exposure
and the fraction that actually changed token value. Configuration bounds and
real DRM-state tests cover the `0.2` arm; the expanded complete suite passes
895 tests.
No pretraining run or accuracy result exists yet, because the self-generated-
error TTT gate should decide whether this larger screen deserves GPU time.

This is only a continuation probe: the SCDD paper's relevant ablation trained
for 100k steps and its deployed sampler follows its derived backward kernel.
Promote to a longer pretraining run only if the mixed transition improves
held-out exact accuracy or the accuracy/NFE frontier without lowering
pass@max. The queued self-generated-error TTT is the cheaper first test of the
same broad principle using the model's own errors rather than uniform errors;
its result should determine whether this pretraining screen is worth GPU time.

## Explorative-pretraining follow-up

[Explorative Modeling](https://arxiv.org/abs/2607.27372) is relevant to
diffusion pretraining but does not justify changing the active matched 50k
study. Its Forward-XM objective draws `K` latent-conditioned predictions for
one target and backpropagates only through the closest candidate; the reported
masked-language variant learns `K` discrete latent embeddings and selects the
best latent-conditioned prediction. That mechanism addresses multimodal
targets. ARC supervision is nearly the opposite setting: once the support
pairs and query input are fixed, the target grid is deterministic. A naive
best-of-`K` DRM corruption-path loss could therefore cherry-pick an easy noise
draw rather than teach a genuinely broader solver, and would change both the
architecture and FLOP budget of the current treatment/control comparison.

If explored later, use a separate matched-compute pretraining screen rather
than retrofitting this run: `K in {1,2,4}`, identical examples and optimizer,
learned path/latent embeddings rather than selecting among mask severities,
and a control given the same extra forward-pass FLOPs. Report exact ARC
generalization and candidate coverage, not only training loss. Continue only
if `K>1` improves held-out exact accuracy at equal FLOPs; otherwise the paper's
multimodal-data premise does not transfer to deterministic ARC mappings.

## Interpretation gates

1. Compare CJ-DRM-lite primarily with the matched 50k control, not only with
   the step-1.6M source.
2. Prefer exact pass@1/pass@2; use cell accuracy only as a tie-breaker.
3. Require any small AIRV-32 gain to persist at AIRV-128 before calling it
   robust.
4. Separate TTT=0 diagnostics from post-TTT effects. The practical DRM target
   is post-TTT performance, even if the auxiliary objective mostly alters the
   support representation.
5. If reconstruction accuracy rises but downstream exact accuracy does not,
   the adapter learned its auxiliary task without useful coupling. The next
   test should add controlled low-rank feedback or support-context consistency,
   not merely increase the auxiliary coefficient.

## Authoritative artifact locations

- checkpoints:
  `checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808/`;
- pretraining run:
  `runs/drm_w2048_step1600k_conjoint_input_output_50k_20260808/`;
- full evaluation:
  `runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808/`.

## Matched-control endpoint and full-suite launch

The matched ordinary continuation completed at absolute step `1,650,000` on
2026-08-10 at 06:33 UTC. Its checkpoint is `1,240,701,479` bytes with SHA-256
`d58ef9d5dfb246958acb6fc7a43730f94d6e31772b29b015cdbfbfe41c946da9`.
The independent tensor audit passes checkpoint format 2, embedded step and
target step `1,650,000`, 29 model tensors, no `input_denoiser` tensor, one
optimizer, and 27 populated optimizer-state entries. The matched-lineage audit
also proves that treatment and control independently resumed the same step-
1.6M source, retained the same optimizer and seed, and used the same online
augmentation and example-weighted `51/10/3` mixture.

At 06:34 UTC the full evaluator passed its checkpoint/config/SHA audit and
acquired the GH200. Its first active stage is the step-1.6M source pre-TTT
AIRV-32 control over all `8,976` views, covering all 100 ARC-1.5 hard tasks
and all 120 ARC-2 tasks (`272` official query outputs). The run uses batch
`192`, random remasking, seed `20260808`, and pass@1/2/5/10/32. This is a
verified launch and GPU handoff, not a completed evaluation result.

The first source AIRV-32 pass completed all 47 model-inference batches, but no
metric was accepted: the historical source config omits the optional
`diffusion_inference_iddm` report field, and the evaluator raised
`AttributeError` while building post-evaluation metadata before writing
`metrics.json`. The model predictions were not interpreted as a result. The
report writer now uses the recurrent model's exact defaults for omitted IDDM,
running-confidence, stability-weighted, and TAPS keys. The original evaluator
was archived with SHA-256
`00bcdaa964f5c65bfdedb652d269be6a8dedf7b49ccb171d3ac735f3860cdd41`;
the corrected file is
`e207bcc7e8004e2043d5ec56051853e7f4c121ff594e5717443473c174f3182c`.
Remote syntax and default-value audits passed, and the full session was
relaunched in place with append-only logging. This is a failed reporting pass
and clean rerun, not a source accuracy result.

The launcher's mandatory code audit now executes the same historical-config
metadata helper on an architecture object with every new inference switch
absent, asserts the recurrent model defaults, and performs strict JSON
serialization before any GPU evaluation begins. Focused local and remote
regressions both pass (`3 passed`), and the deployed launcher SHA-256 is
`26d4b62886f1ddf698dfb8f1ad0d698908fb4617eabc0049a05a4aef356de489`.
This guard will run on later launches; the already-running corrected evaluator
was not restarted merely to repeat it.

The corrected source rerun then completed and wrote valid metrics across all
220 tasks and 272 query outputs. It exactly reproduced the pre-crash candidate
diagnostic SHA-256
`c575de98ce82d881c13f209ad4b8a5e9f7473e9754fe40acc9daae2705842207`:
ARC-1.5 hard100 remains `0.00%` at pass@1/2/5/10/32, while ARC-2 full120 is
`0.8333%` at every cutoff from the same `981571dc` query-zero answer at rank
one with 30 votes. Valid-cell accuracy is `30.2991%`, internal per-view shape
accuracy `8.6564%`, ranked top-two shape coverage `34.1912%`, and mean best
shape-aligned cell accuracy `23.3135%`. These small dense-metric differences
from the independent local batch-128 pass are expected sampling/batching
variation; exact coverage and the dominant solved mode agree.

This local table is retained as provenance, not as the causal result. It lacks
the ordinary 50k continuation and its AIRV sample differs from the later
uninterrupted remote sequence. The matched remote comparison below supersedes
it for objective attribution.

After metrics serialization, the launcher exposed a second stale-code issue in
the optional shape postprocessor: its older checkout treated a namespaced
`test_puzzles.json` task dictionary as a direct list of output grids. No model
inference or metric was lost. The current analyzer resolves prefixed keys,
extracts `test[*].output`, and reports the two task groups separately; three
direct regressions pass locally and remotely. The mandatory preflight now runs
an end-to-end namespaced-puzzle shape smoke and hashes the analyzer itself, so
this mismatch also fails before GPU acquisition. The accepted source row was
reused, the full session relaunched, and the GH200 advanced immediately to the
matched-control step-1.65M AIRV-32 evaluation.

That matched ordinary-control pass is now complete with exact 220-task/272-
query coverage. ARC-1.5 reaches pass@1 `1.00%`, pass@2 `2.00%`, and
pass@5/10/32 `3.00%`; ARC-2 remains `0.8333%` at every cutoff. The control
retains `981571dc` query zero at rank one with 31 votes and adds ARC-1.5
`task_30` at rank one with 16 votes, `task_50` at rank two with two votes, and
`task_7` at rank four with three votes. Valid-cell accuracy is `60.7641%`,
ranked top-two shape coverage `73.5294%`, and mean best shape-aligned cell
accuracy `55.6249%`; internal per-view shape accuracy is `8.9906%`. Metrics
and candidate diagnostics are SHA-256
`078eb447eef5e89e80cecd227967c4c08fe8ebef126b5850a760c47b77534d45`
and
`989688f6491332cce375500ef6f951dabc008551175e9a433868b82253dfb115`.

This is a decisive causal correction. The large source-to-conjoint pre-TTT
gain observed in the earlier local screen is already largely reproduced by
50,000 ordinary pretraining updates, and the ordinary control has stronger
ARC-1.5 top-two/top-five exact coverage than that local conjoint pass. The
authoritative remote conjoint treatment is now complete on the same sequence.
It reaches ARC-1.5 pass@1/2/5/10/32
`1%/1%/2%/2%/2%` and ARC-2 `0.8333%` at every cutoff, versus control
`1%/2%/3%/3%/3%` and `0.8333%`. Combined pass@1 is tied at `2/220`; conjoint
falls from `3/220` to `2/220` at pass@2 and from `4/220` to `3/220` at
pass@5/10/32.

The exact candidate comparison explains the loss. Conjoint retains
`981571dc` rank one with 13 votes and `task_30` rank one with 21 votes, moves
`task_7` from control rank four/three votes to rank three/four votes, but loses
the control's rank-two `task_50` candidate. It adds no exact candidate outside
the control set. Nevertheless valid-cell accuracy rises
`60.7641% -> 63.5862%` and best shape-aligned cell accuracy rises
`55.6249% -> 56.7302%`; internal shape accuracy falls
`8.9906% -> 8.7455%` and ranked top-two shape coverage falls
`73.5294% -> 71.6912%`. Conjoint therefore gives a causal dense-fidelity gain
with a small exact/shape/rank tradeoff before TTT, not a pre-TTT solving gain.
Treatment metric and candidate SHA-256 values are
`250544b851265f27dbcf7917164de5905ab8b42fe8c42aea5fa400e3e28e9a4f`
and `9a8e97bac50ddf729d5b83765ef3ef1eb99a71dd74a6d7094f4f55881e0f8c53`.

The prespecified equal-source hash ensemble also fails to improve the
deployable top two: it scores `2/220` at pass@1/pass@2 and `4/220` at
pass@5/10/32, versus the control's `2/220`, `3/220`, and `4/220`. The oracle
union is only four tasks because treatment adds no correct candidate. The full
session advanced directly to matched-control dynamic-online TTT: 6,250
Adam-atan2 updates at batch 16, exactly 100,000 support examples, with W&B
online. Its accepted post-TTT result is reported below; the conjoint-transfer
arms remain pending.

Resume validation is now equally strict: a cached metric is reusable only when
candidate diagnostics prove exactly 272 queries, 100/100 ARC-1.5 tasks/queries,
120 ARC-2 tasks with 172 queries, pass cutoffs matching the requested AIRV
budget, and a 220-task submission whose names exactly equal the diagnostic task
set. Thus neither a valid-looking scalar file nor a truncated candidate pool
can silently advance the experiment.

## Final training-health handoff

The full evaluator requires `TRAINING_HEALTH_REPORTS_COMPLETE` before final
reporting, but not before GPU evaluation. This lets the TTT=0 AIRV evaluation begin
as soon as pretraining and tensor checkpoint audits finish instead of leaving
the GH200 idle while final W&B telemetry catches up. After GPU work, it copies
`analysis/matched_training_health_comparison.json` into the evaluation root;
the final summarizer validates schema version 1, treatment/control arm names,
the exact `1,600,000 -> 1,650,000` window, finite early/late metrics, and every
reported treatment-minus-control delta. It additionally requires all ten
contiguous 5k milestone windows. The validated payload is embedded as
`provenance.matched_training_health` in `combined_summary.json`. This keeps
optimization health available beside the ARC results while explicitly
treating it as a diagnostic rather than an evaluation score.

The endpoint checkpoint audit also handles the historical control config
correctly: omission of the optional `arch.input_denoising` field is interpreted
as its default `false`, rather than indexed as a required key. The treatment
must explicitly prove reconstruction weight `0.03`, no residual feedback,
clean probability `0.5`, mask rates `[0.1, 0.25]`, 64 adapter channels, two
blocks, and zero support-context consistency weight. These assertions pass
against the live treatment/control YAMLs.

The checkpoint monitor now writes each tensor/optimizer audit to a temporary
file and atomically promotes it only after a successful load. It retries a
newly stable-sized NFS checkpoint up to five times before failing, preventing
a transient partial read from killing the sole handoff monitor and leaving the
full evaluator waiting forever. The monitor was relaunched in place; existing
1.605M--1.635M reports were reused rather than recomputed.

Final reporting now also waits for the CPU-only endpoint update-geometry
worker and embeds `matched_update_geometry.json` in result provenance. The
summarizer requires the source at 1.600M, both treatment and control at
1.650M, exactly 28 treatment-only adapter tensors, zero control-only tensors,
no source tensors missing from either arm, and SHA-256 identities. This report
is explicitly descriptive and cannot select an evaluation arm, but it makes
the shared-parameter deviation available beside the causal ARC comparison.
The generated Markdown reports update cosine, treatment/control norm ratio,
and difference/control norm ratio directly, while the JSON retains all
per-parameter-group details.

The full evaluator now also produces paired candidate-rank diagnostics over
the same 272 official queries. At AIRV-32 it compares source, matched control,
and the treatment at TTT=0, then each clean/no-aux, annealed, and continued-aux
TTT treatment against the matched control. If AIRV-128 is triggered, the three
post-TTT comparisons repeat there. The combined JSON embeds oracle coverage,
correct-rank transitions, mean correct rank both covered-only and with missing
candidates assigned max-K plus one, correct vote counts, and per-query changes.
The Markdown renders the coverage/rank/vote summary. These diagnostics explain
whether a treatment creates candidates or merely moves existing ones upward;
they do not affect the prespecified AIRV-128 decision.

## Immediate conjoint-by-RL handoff

After the full evaluation completes, a six-batch strict identity-only audit
runs before the prespecified
`{matched control, annealed conjoint} x {no RL, identical RL}` interaction—not
an unrelated policy-objective screen. Both sources always receive the same
AdamW-125 generalized-GRPO recipe and full AIRV-32 evaluation; query accuracy
never selects one source. The VideoRLVR-inspired early/late-half
credit-location ablation is now the factorial's sole GPU-producing successor;
denoising-progress waits for `EARLY_STEP_FOCUS_RL_COMPLETE`, after which the
original RL chain continues. This prevents two idle waiters from waking on the
same marker. Focused tests pass locally and in the isolated remote checkout,
and live tmux inspection shows one frontier: the strict audit waits for the
full conjoint evaluation, the factorial waits for its terminal marker,
early-focus waits for factorial, and denoising-progress
waits first for factorial and then early-focus. This is a queue-priority
change, not an accuracy result.

The strict audit uses the already validated full ARC-1.5 hard100 plus ARC-2
full120 `num_aug=0` dataset: one identity-view sample for each of 272 official
queries, no TTT, and no AIRV augmentation. It evaluates the step-1.6M source,
ordinary step-1.65M control, and conjoint step-1.65M checkpoint, saves raw view
provenance, and rejects anything other than exactly 220 tasks, 272 queries,
one candidate, one vote, and one view record per query. This is the proper test
of ordinary pre-TTT decoding; it was added after the historical terminology
correction and cannot alter any conjoint arm or selection rule.

The subsequent factorial report records all four no-RL/RL cell values,
within-source deltas, and the interaction of deltas at every pass cutoff. It
does so for combined 220-task macro accuracy as well as ARC-1.5 and ARC-2
separately, while retaining correct-rank, vote, discovery, and loss
diagnostics. Query labels remain evaluation-only and never select a source.

Historically, ordinary single-view DRM decoding produced no exact solves
without per-task TTT. The existing `TTT=0 AIRV-32` exact candidates do not
change that fact: they were recovered by 32-view stochastic search. Until this
strict audit reports otherwise, they must be called **search-assisted pre-TTT
candidates**, not zero-shot solves.

## First accepted full-suite post-TTT control result

The matched ordinary-pretraining control has now completed its 100,000-example
dynamic-online TTT and full AIRV-32 evaluation. Finetuning used 6,250
Adam-atan2 updates at batch 16, a 400-step warmup to constant `3e-5`, EMA
`0.99`, all 758 official support pairs, and complete online
D4/color/translation augmentation. The finetune report proves 6,250 consumed
dataloader batches/optimizer updates and no resumed or skipped data position.
Evaluation covers exactly 100 ARC-1.5 hard tasks/queries and 120 ARC-2 tasks
with 172 queries: 220 tasks and 272 outputs total.

| Matched control | Combined p1 | p2 | p5 | p10 | p32 | Cell acc. | Ranked top-2 shape | Ranked top-2 exact queries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TTT=0 AIRV-32 | 0.9091% | 1.3636% | 1.8182% | 1.8182% | 1.8182% | 60.7641% | 73.5294% | 3/272 |
| TTT=100k examples AIRV-32 | **13.8636%** | **15.3788%** | **15.6061%** | **16.0606%** | **17.6515%** | **79.3986%** | **85.2941%** | **35/272** |

ARC-1.5 is `26%/29%/29%/30%/32%` at pass@1/2/5/10/32. ARC-2
is `3.7500%/4.0278%/4.4444%/4.4444%/5.6944%` under the evaluator's
task-macro mean of per-query correctness. In raw ARC-2 coverage this is
5/6/7/7/9 correct query outputs from 172; 4/4/4/4/5 of the 120 tasks have
every test query correct at the same cutoffs. Thus the large improvement is
not a denominator artifact. Valid-cell accuracy rises 18.63 points, mean best
shape-aligned cell accuracy rises `55.6249% -> 73.9581%`, and ranked top-two
shape coverage rises 11.76 points.

This is the requested complete benchmark comparison, not clean held-out
generalization: all named ARC-1.5 families and identifier-matched families for
90/120 ARC-2 evaluation tasks occur in the audited pretraining corpus. The
selected-family pair audit found no direct official-pair match under its
canonicalization, but related transformation exposure remains possible.
Control-versus-conjoint causality is still valid because exposure, data,
support budget, seed, optimizer, and evaluator are matched.

Accepted SHA-256 provenance is: metrics
`0bf2e1cc41dbffe8d928f6941e8b41fc65e97936916d1d23da005a17adeccbe3`,
candidate diagnostics
`dbb602f720c8d1305cc12344d09d162f5b228aa58ed51cd02ac17b9b752ab758`,
submission
`865fdb6d7cdd28b32175b812c251e761e870dd54abb4ff34cb1652ee4ad628a0`,
and shape diagnostics
`99adf5dc27a341c3e8fde550d4cdb6ce1b70f86f8ee9bf1fd3d62e8ed98cf3be`.
This establishes the matched TTT control only. The GPU immediately advanced
to `input_denoising_lite_no_aux`, the causal test of whether 50k-step conjoint
pretraining transfers better when TTT itself returns to clean inputs. It uses
the same 100,000-example budget and will receive the identical full-suite
AIRV-32 evaluation before any causal conclusion is drawn.

That causal arm has now completed adaptation and passed its endpoint contract.
It consumed exactly 6,250 optimizer/dataloader steps at batch 16—100,000
dynamically augmented support examples—with Adam-atan2, 400-step warmup to
flat `3e-5`, EMA `0.99`, and no resumed or skipped dataloader position. All
D4/color/translation switches are true. The treatment module remains present
for checkpoint compatibility, but effective input clean probability is `1.0`,
masked-input cells per example are `0`, and input-reconstruction auxiliary
weight/loss are both `0`; this is clean-input output-denoising TTT, not a
second conjoint-training stage. The measured training window was 1,850.18 s
at 54.05 examples/s with 23.30 GiB peak allocation. The finetune report and
EMA checkpoint SHA-256 values are respectively
`4fbe5340c592d4344a3ef4abb09d5d5262609522fb3fc25f52355b47a22ca49b`
and `4f2c5c494828429d8a765afad52aab6716b7afa87ca66d6fc97bceb1739cc68a`.
The 47-batch, 8,976-view AIRV-32 evaluation subsequently completed with all
220 tasks and 272 query outputs.

| Post-TTT AIRV-32 arm | Combined p1 | p2 | p5 | p10 | p32 | Cell acc. | Ranked top-2 shape | Oracle coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Matched ordinary control | 13.8636% | **15.3788%** | 15.6061% | 16.0606% | 17.6515% | **79.3986%** | **85.2941%** | 41/272 |
| Conjoint 50k, clean/no-aux TTT | **14.0909%** | 14.6970% | **15.8333%** | **16.7424%** | **18.1061%** | 78.5312% | 83.8235% | **43/272** |

The causal treatment is a suite tradeoff, not a uniform win. ARC-1.5 is
`26/27/28/30/32%`, versus control `26/29/29/30/32%`; ARC-2 improves at every
cutoff from `3.7500/4.0278/4.4444/4.4444/5.6944%` to
`4.1667/4.4444/5.6944/5.6944/6.5278%`. Raw ARC-2 correct outputs move
`5/6/7/7/9 -> 7/8/10/10/11`, and fully solved tasks move
`4/4/4/4/5 -> 4/4/5/5/6`. Combined p2 remains 35/272 exact outputs but has
nine gains and nine losses. Oracle coverage rises `41 -> 43`; mean covered
correct rank improves `3.10 -> 2.88`, while mean correct votes fall
`14.17 -> 12.37` and singleton correct candidates rise `6 -> 9`.

Dense/shape evidence favors the control: cell accuracy falls `0.8674` point,
ranked top-two shape coverage `1.4706` points, and mean best aligned cell
accuracy `1.5598` points. The causal arm nevertheless currently clears the
preregistered AIRV-128 gate on its first lexicographic key because ARC-2 p2
rises `4.0278% -> 4.4444%`; that decision remains provisional until annealed
and continued-aux arms complete. The GH200 immediately advanced into the
annealed arm.

Metrics, candidate diagnostics, paired rank comparison, and paired shape
comparison SHA-256 values are respectively
`8048d5d1e54af9e1700c873b3cf65501d9293a3f042c3cbffdd07d9b7ea5867d`,
`81b7852fa440892e4508d7a17e23404fdf8fbc4cefdf7319f1996ff5579c1d5c`,
`c1811d81c1101a6b7fca8be0a1d87fa58c23cf4eacb58cfc0a81b3560138f566`,
and `92bce862222f5bbfa149cea8f77e3eddce2b77eea6164bfaa3d5f0081ee466c5`.

The practical annealed arm has now completed all 6,250 TTT optimizer updates.
It consumed exactly 100,000 dynamically augmented examples at batch 16 with
Adam-atan2, 400-step warmup to constant `3e-5`, and EMA `0.99`. The first half
kept input denoising fixed, steps 3,125--5,625 annealed it away, and the final
625 updates used clean inputs and zero reconstruction auxiliary. The measured
training window was 1,855.00 seconds at 3.3693 updates/s and 53.9084 examples/s;
peak CUDA allocation was 23.30 GiB.

The fail-closed endpoint audit initially stopped the pipeline before AIRV for
a telemetry-schema mismatch. It required the locally derived W&B key
`train/input_denoising_weighted_aux_loss`, while `finetune_report.json`
correctly stores the same already-weighted quantity under the canonical loss
key `train/input_denoising_aux_loss`. The audit now accepts either key, records
the exact selected key, and still requires a finite zero. Sixty-three focused
TTT/evaluator/summarizer tests pass. The saved report proves optimizer and
target step 6,250, anneal scale `0`, effective clean probability `1`, masked-
cell fraction `0`, reconstruction weight `0`, and weighted auxiliary loss
`0`. No TTT update was repeated.

The endpoint checkpoint, finetune report, and audit SHA-256 values are
respectively
`9c871f6d410ec623ffb8d8ffafa573e0d3e82258d40aae2635409b25b00c68d9`,
`c12aa94db8404c53fe08cb4f6bc10070ec739281556ac1b83a85387524210df8`,
and `5e33e8070a46f794247d000af631a6531b09064c709c2a7ded429c288480ceb5`.
The resumed evaluator then completed the full matched AIRV-32 suite: 100
ARC-1.5 hard tasks plus all 120 ARC-2 tasks, 272 query outputs, 47 batches, and
8,976 views. Candidate diagnostics independently reproduce every task-macro
pass metric at exact coverage.

| Post-TTT AIRV-32 arm | Combined p1 | p2 | p5 | p10 | p32 | ARC-2 p2 | ARC-2 p32 | Cell acc. | Oracle queries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Matched ordinary control | 13.8636% | 15.3788% | 15.6061% | 16.0606% | 17.6515% | 4.0278% | 5.6944% | **79.3986%** | 41/272 |
| Conjoint 50k, clean/no-aux TTT | 14.0909% | 14.6970% | 15.8333% | 16.7424% | 18.1061% | 4.4444% | 6.5278% | 78.5312% | 43/272 |
| Conjoint 50k, annealed conjoint TTT | **14.7727%** | **16.3636%** | **16.9697%** | **17.4242%** | **18.5606%** | **5.8333%** | **9.0278%** | 76.9734% | **45/272** |
| Conjoint 50k, continued input-denoising auxiliary | 12.5000% | 15.3788% | 16.7424% | 16.9697% | 17.6515% | 4.0278% | 5.6944% | 78.6515% | 41/272 |

The annealed arm is the first treatment to improve combined pass@1, pass@2,
and pass@max together. Relative to matched control, combined pass@2 gains
`0.9848` point and ARC-2 pass@2 gains `1.8056` points. ARC-2 improves at every
cutoff from `3.7500/4.0278/4.4444/4.4444/5.6944%` to
`4.5833/5.8333/6.1111/6.9444/9.0278%`. Raw full-suite exact queries at
pass@1/2/5/10/32 change `31/35/36/37/41 -> 34/38/40/42/45`.

That statement is specifically **relative to the matched extra-50k ordinary
continuation**, not relative to stopping pretraining at the original 1.6M
source. Under the same post-TTT AIRV-32 protocol, the no-extra-50k source
scores combined `15.8333/16.2879/18.1061/18.7879/20.3788%` at
pass@1/2/5/10/32 with `78.3415%` cell accuracy. The annealed conjoint arm
scores `14.7727/16.3636/16.9697/17.4242/18.5606%` with `76.9734%` cell
accuracy. Thus annealed conjoint is only `+0.0757` point at pass@2 and is
lower at the other combined cutoffs. It shifts capacity toward ARC-2—its
ARC-2 pass@32 is `9.0278%` versus source `6.5278%`—while ARC-1.5 pass@32
falls `37% -> 30%`. The ordinary extra-50k continuation raises dense cell
accuracy to `79.3986%` but is also below the original source at every combined
exact cutoff. The honest current conclusion is therefore that 50k continuation
changes the suite tradeoff; annealed conjoint improves over its matched 50k
control but has not established a net benefit over spending zero additional
pretraining steps.

This is still a tradeoff rather than a uniform dominance result. ARC-1.5 is
`27/29/30/30/30%`, so its pass@32 falls two points from the control's `32%`.
Valid-cell accuracy falls `79.3986% -> 76.9734%`, and best shape-aligned cell
accuracy falls `73.9581% -> 72.3967%`. Conversely, ranked shape coverage rises
`85.2941% -> 86.7647%`, with seven query-level shape gains and three losses.
AIRV candidate diversity rises from `28.379` to `29.217` unique outputs per
query. Oracle coverage gains four queries; mean rank on the differently sized
covered sets is essentially flat (`3.10 -> 3.13`), while missing-as-rank-33
improves `28.49 -> 28.06`. At pass@2 there are 11 query gains and eight losses,
so the top-two increase is not produced by one anomalous task.

The fixed/continued auxiliary control is now also complete. Its raw
pass@1/2/5/10/32 exact-query curve is `28/35/38/39/41`: it ties the ordinary
control at pass@2 and pass@32 but loses three pass@1 queries, with six gains
and six losses inside the pass@2 tie. Relative to annealed TTT it loses
`6/3/2/3/4` raw queries and returns ARC-2 pass@32 to `5.6944%`. Permanent
input corruption therefore does not explain the annealed result; a clean,
zero-auxiliary endpoint is part of the promoted mechanism.

A new 100,000-sample paired task-cluster analysis shows that this control is
rank reshuffling, not increased AIRV-32 coverage. Both the ordinary and fixed
arms cover exactly 41/272 oracle queries. Fixed input denoising changes
pass@1/2/5/10/32 by `-1.3636/0/+1.1364/+0.9091/0` points, with gain/loss
counts `4/7`, `6/6`, `8/6`, `9/7`, and `10/10`. The corresponding bootstrap
95% intervals are `[-4.0909,+1.3636]`, `[-2.9545,+2.9545]`,
`[-1.8182,+4.3182]`, `[-2.2727,+4.0909]`, and
`[-3.4091,+3.4091]`; no paired sign-flip p-value is below `0.42`. Mean rank
among covered answers improves `3.10 -> 2.10`, but mean correct votes fall
`14.17 -> 13.51`, so the apparent deeper-cutoff improvement is unstable and
does not reflect a larger solvable pool. The artifact is
`analysis/paired_ranks/post_ttt_input_denoising_lite_continued_aux_minus_matched_control_airv32_paired100k.json`
under the full-evaluation run root.

The annealed arm clears the preregistered AIRV-128 gate on its primary ARC-2
pass@2 key. The source, ordinary, clean/no-aux, and annealed AIRV-128 rows are
complete. The full experiment remains in progress only because the GH200 is
evaluating the final fixed/continued-input-auxiliary AIRV-128 negative-control
cell before writing the terminal summary. Metrics, candidate,
submission, shape, paired-rank, and paired-shape SHA-256 values are
`cc2a0e6e17950ea3b7b6a7b2141e29d2ac40263a38e24143610fde87c69757cf`,
`e0e76d29687de63929b51a6f9a3ae7272f057971df0af3ac468cf07a13e90f06`,
`29135b952a0c5006899db31e477054580d63d941db7b4976b37e5fa363d4b60b`,
`2d0c93404e69546d94eaae7d8a7ef6ec9c4f093bf4115b9da91a5d98efaed0fe`,
`062336e22d7f28ece86650ea13899c52e287a71625b79faccee5348706737933`,
and `10f7983c9409fee49266947916e231c70783c86fb31348b435f5225b3a8d92a5`.

The first AIRV-128 confirmation attempt was invalidated operationally before
any metric was accepted. Its isolated evaluator checkout predates the optional
`save_view_diagnostics` constructor keyword; the legacy evaluator factory
warned and continued without instantiating ARC, so a full run could not have
produced pass metrics. The invalid process was stopped. The launcher now
feature-detects raw-view support, always requires the authoritative ARC
submission and candidate artifacts, and skips only the secondary prefix-replay
artifact on older checkouts. The matched-control arm was restarted from batch
one with identical checkpoint, seed, AIRV-128 data, batch 192, and decoder.

The single-seed uncertainty is now quantified at the correct ARC task-cluster
level. A deterministic 50,000-replicate analysis resamples complete tasks
within suite and separately performs paired task-level sign flips. Versus the
matched control, combined pass@2 is `+0.9848` point with bootstrap 95% interval
`[-2.5758, +4.6212]`, probability-positive `0.7027`, and two-sided sign-flip
`p=0.6300`. ARC-2 pass@32 is the strongest directional comparison at
`+3.3333` points, interval `[0, +7.0833]`, probability-positive `0.9706`, and
`p=0.1160`. Versus clean/no-aux conjoint TTT, combined pass@2 is `+1.6667`
points, interval `[-1.1364, +4.6212]`, probability-positive `0.8725`, and
`p=0.2876`. Thus the exact gains justify the gated confirmation but do not yet
establish a repeatable causal effect. Do not count the 272 query outputs as
independent or call the result statistically settled.

The comparison code now supports suite-stratified task-cluster bootstrap and
task-level sign-flip inference, with 19 focused tests passing. The external
control-versus-annealed and clean-versus-annealed artifacts are
`control_vs_annealed.json` (SHA-256
`c1dae785be474830fc11173c1942db0e6ba448fd4870ffb0c9f95d6ca09e8c47`)
and `clean_vs_annealed.json` (SHA-256
`9854a9947509f8e6d180231b8e492e99d2038fdbd0afc150e30bc0c8437a8c1c`)
under
`/media/jcole75/8T/arc2026-runs/drm_w2048_conjoint50k_paired_inference_20260810/`.

The locked equal-source-vote ensemble rule was also replayed over the control,
clean/no-aux, and annealed post-TTT candidate pools. Because this rule was the
prespecified primary in the earlier pre-TTT ensemble, its result is label-
blind rather than a query-label-selected reranker. The complete hash-only
AIRV-32 pool reaches combined pass@1/2/5/10/32
`16.8182/19.4697/21.2879/21.2879/21.9697%`; ARC-1.5 is
`29/33/35/35/36%`, and ARC-2 is
`6.6667/8.1944/9.8611/9.8611/10.2778%`. The deep historical candidates lack
saved grids, so this is exact ranking evidence but not a materialized
submission.

A second replay uses only each source's saved top two and is materializable.
The implementation verifies every grid against its diagnostic hash, removes
canonical empty `0x0` predictions without labels, and emits two nonempty grids
for every one of 272 queries. It preserves internal benchmark-scoped task
identifiers and is not a directly uploadable Kaggle submission. This
grid-valid three-arm ensemble scores
combined pass@1/pass@2 `16.1364/18.8636%`, ARC-1.5 `27/33%`, and ARC-2
`7.0833/7.0833%`. Its pass@2 advantage over the annealed arm is `+2.50`
points. Raw top-two coverage moves `38 -> 44` queries through seven gains and
one loss; four gains are ARC-1.5, while ARC-2 contributes three gains and one
loss. The rule recovers 44 of the 48 exact queries present anywhere in the
three retained top-two pools. Its task-cluster bootstrap interval is
`[+0.2273,+5.0000]`,
probability-positive `0.9865`, and paired sign-flip `p=0.0711` from 50,000
replicates. This is promising complementary coverage, not a free single-model
gain: it consumes three separately generated AIRV pools, and the randomization
test remains just above `0.05`.

Full-pool analysis, top-two replay, grid-valid benchmark artifact,
materialization report,
and paired comparison SHA-256 values are
`30f7b13782d425a817626d0f739904f25db3d1475c27310c8ac3de7cecf44ced`,
`6f7b9a585737ecf65aba119c1cb97d35453a9f85c8b4367d53182dd7ec334b7f`,
`91317e6a947554c50c023cd5fa007111c9ae19571ffb67135a43610d1ebf90af`,
`32852e8664ef2b88f2049b394001fca5e1df6317e3df90f0b5b8fd39b27bf186`,
and `de79ea4edb5aebf0b6f7d0a79bdcdf1a34b28aaee1a6ced5d17e61857c51c242`,
under
`/media/jcole75/8T/arc2026-runs/drm_w2048_conjoint50k_post_ttt_self_ensemble_20260810/`.

## AIRV-128 causal arm and clean-tail interpretation

The full AIRV-128 clean/no-aux confirmation is complete on the same 100
ARC-1.5 hard tasks and all 120 ARC-2 tasks. It does **not** preserve the
small AIRV-32 advantage over the matched ordinary control:

| Post-TTT AIRV-128 arm | Combined p1 | p2 | p5 | p10 | p128 | ARC-1.5 p2 | ARC-2 p2 | ARC-2 p128 | Cell acc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Matched ordinary control | 14.7727% | **18.3333%** | **20.1515%** | 21.0606% | **23.1061%** | **33.0000%** | **6.1111%** | 9.0278% | **79.4551%** |
| Conjoint 50k, clean/no-aux TTT | 13.6364% | 15.3788% | 17.1970% | 18.1061% | 20.1515% | 28.0000% | 4.8611% | 6.9444% | 78.5696% |
| Conjoint 50k, annealed conjoint TTT | **15.4545%** | 17.2727% | 19.5455% | **21.5152%** | **23.1061%** | 31.0000% | 5.8333% | **10.6944%** | 76.8584% |

The clean/no-aux arm is therefore a useful negative control rather than a
promoted method. ARC-2 pass@1 rises narrowly from `3.7500%` to `4.1667%`, but
every deeper ARC-2 cutoff and every combined cutoff is lower. Removing input
corruption for the entire adaptation is too blunt.

The annealed AIRV-128 row also fails to turn the AIRV-32 signal into uniform
dominance. Relative to the matched control it gains `+0.6818` point at pass@1,
loses `1.0606` points at pass@2 and `0.6061` at pass@5, gains `0.4545` at
pass@10, and ties pass@128. ARC-2 deep coverage improves by `+1.6666` points,
but ARC-1.5 pass@2 loses two points and dense cell accuracy loses `2.5967`
points. This is consistent with a diversity/suite-specialization effect, not a
general exact-solving improvement. The continued-auxiliary AIRV-128 cell and
terminal consolidated summary have now validated, closing the last
prespecified cell and supporting the completed status above.

The active final cell has now passed two independent provenance gates before
completion. Its TTT report points to the aug0 support suite and its AIRV input
to the aug128 suite with the identical cohort fingerprint
`328959685087a598b3576ff97a623a40e0128743ba1ae07fbb164f960ea29140`:
100 ARC-1.5 tasks/400 support pairs/100 queries plus 120 ARC-2 tasks/358
support pairs/172 queries. A separate source-and-data audit proves that the
adaptation loader makes exactly one `split=train`, `test_set_mode=false`
loader call over 758 support rows and never loads the 272 query-label rows.
The durable artifacts are `analysis/continued_aux_airv128_ttt_eval_lineage.json`
and `analysis/continued_aux_ttt_data_separation.json` under the full-evaluation
run root.

The practical treatment already implements the more targeted clean-tail
hypothesis: input denoising stays fixed through 50% of TTT, its corruption
and reconstruction weight anneal to zero by 90%, the final 10% is clean-input
consolidation, and AIRV inference bypasses the input-denoising adapter. This
aligns the endpoint training distribution with inference while retaining
early denoising regularization. Its AIRV-128 confirmation was restored behind
the short inference-batch capacity screen after an older one-shot monitor had
intentionally retired the remaining full-suite sequence. No duplicate arm is
needed. If the confirmation is positive, the next isolated ablation should
hold the early schedule fixed and compare clean-tail fractions `{0, 0.05,
0.10, 0.20}`; this separates the clean endpoint itself from average
corruption exposure.

That isolated follow-up is now implemented in
`scripts/run_gh200_w2048_conjoint_clean_tail_screen.sh`. It fixes the anneal
start at 50% and compares endpoints `{0.80, 0.90, 0.95, 1.00}`, corresponding
to exact clean tails of `{20%, 10%, 5%, 0%}`. Every cell uses the same
step-1.65M conjoint source, Adam-atan2, flat `3e-5` after 400 warmup updates,
batch 16, 6,250 updates, and exactly 100,000 dynamically augmented support
examples. All four receive ARC-1.5 hard100 plus ARC-2 full120 AIRV-32; there
is no query-label arm selection. The completed 10% arm is reused byte-for-byte
rather than repeated with a different online augmentation stream. Endpoint
audits require clean probability one, zero masked-cell fraction, zero
reconstruction weight, and zero weighted input auxiliary at update 6,250.

The launcher and schedule/input-denoising validation slice passes `74` tests
locally. It is staged in the existing conjoint checkout with SHA-256
`f451afa7b280548ad72dc6b1aaa8841ce88a872bb3273e3f7256525af99dca5c`,
but is not allowed to race the active full evaluation or its immediate RL
successor. This is executable prepared work, not a result.

## Future: complementary transformation-density masking

[Mask Is What DLLM Needs](https://arxiv.org/abs/2603.15803) reports that a
soft information-density prior plus a complementary view improves diffusion
SFT, whereas deterministic hard priority masks can cause contextual collapse.
ARC supplies a verifier-derived density signal without an external annotator:
for each **support** pair only, mark valid output cells whose aligned input
color differs, output-only cells created by a shape change, and the output
boundary/EOS positions. The input/output pair already shares its dynamic
augmentation transform and canvas translation, so this indicator remains
geometrically meaningful. Query outputs are never consulted.

The first defensible test is a matched post-pretraining TTT ablation, not a
new full pretraining run:

- control: the current uniform output-mask scheduler;
- treatment: duplicate each dynamically generated leave-one-out support row
  in memory and draw two equal-count, timestep-matched masks, one with soft
  weight `w=2` on transformation-dense cells and the other with reciprocal
  weight `1/w`;
- use antithetic cell noise for the pair, but do not require literal bitwise
  complements when the sampled timestep is not 50% masked;
- keep optimizer, update count, distinct online examples, effective examples,
  and total forward-pass compute matched by duplicating the uniform control in
  the same way;
- retain the existing clean tail and perform AIRV inference with ordinary
  random remasking—this changes training masks, not the deployed decoder;
- screen only on ARC-1.5 hard20 plus ARC-2 holdout30 at AIRV8, promoting a
  prespecified arm to AIRV32. Full ARC-1.5 hard100 plus ARC-2 full120 is reserved
  for a final confirmation, not routine tuning.

Required tests should prove exact valid-cell mask counts, no PAD masking,
reciprocal treatment of dense/non-dense regions, task-shared augmentation
coherence, true leave-one-out support context, no stored augmented replay, and
zero query-label access. Log dense-region coverage separately for both views;
an extreme mask that loses all visible anchors should fail closed. This is
currently a documented follow-up, not a queued result.
