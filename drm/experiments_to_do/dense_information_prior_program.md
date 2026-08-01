# Dense Information-Prior Program

**Working date:** 2026-07-28

**Status:** dense information-flow audit, implementation, checkpoint-conversion
tests, two inference-evidence screens, grid-prior strength/causal
disambiguation, grid-agreement exponent selection, amplitude/fusion throughput,
matched 250/1,000-step training, edit-prior causal controls, and fusion
equal-compute comparison completed; batch-384 1,000/4,000-step confirmation is
the active stage, with a throughput-gated spatial/shape screen queued behind it

**Primary suite:** `arc1_easy24_aug32`, with
`arc1_easy_next24_aug32` reserved for disjoint confirmation

**Source:** width-512, two-cycle support-conditioned dense DRM step 20,000

**TTT optimizer:** Muon LR `0.002`, auxiliary Adam LR `0.0001`, EMA `0.999`

## Program Thesis

The strongest current control is the dense recurrent model. The next
architecture program therefore does not make that path sparse or ask a router
to replace it. It keeps every dense block evaluation and adds priors that the
existing computation does not express cleanly:

1. retain distributional evidence across outer denoising calls;
2. suppress positional frequency components where the trained flattened
   one-dimensional phase disagrees with separable row/column geometry;
3. expose support-derived color edits directly at the output logits; and
4. preserve the identities of hidden, injected, immutable-input, and task
   sources before the dense pre-block sum;
5. expose true 2-D neighbor contrast without replacing global attention; and
6. retain immutable input canvas boundaries at the output without copying
   input colors.

This tests a sharper hypothesis than another expert bank: dense should remain
the best capacity control unless an added mechanism contributes new
information, a new inductive bias, or a less lossy representation of
information the model already receives.

No arm skips tokens, experts, or recurrent calls. Efficiency is still measured
because a slower prior must beat the amount of additional dense training that
the same wall-clock budget buys.

## Dense Information-Flow Audit

The width-512/c2 model executes nine calls to the tied recurrent transformer:
three outer `H` cycles, each containing two `THINK` calls and one `WRITE` call.
The audit identified four concrete compression points.

- Before a dense block, recurrent state, decode/input injection, immutable
  input, and task information are added and normalized. The trunk can use
  their sum, but it cannot directly tell which source contributed a feature.
- Only the last `WRITE` state is decoded. Potentially useful intermediate
  hypotheses from earlier recurrent calls are not separately visible to the
  output head.
- Across the outer denoising trajectory, argmax decoding and remasking discard
  the earlier full logit distributions. A later uncertain call cannot consult
  a confident earlier distribution unless that information survived through
  the discrete carry.
- Standard one-dimensional RoPE sees the padded 30-by-30 grid as a flattened
  token string. It does not encode row and column displacement as separate
  geometric coordinates.

The failed attention-residual and predictive-coding experiments sharpen this
design. A generic router over heterogeneous recurrent deltas was both
expensive and diffuse, while a free-form predictive correction learned a
substantial correction without reducing prediction error or improving the ARC
objective. The new arms constrain each extra path to one interpretable source
of information.

## Implemented Mechanisms

### A. Cross-denoising logit evidence

This is an inference-only prior with no new parameters. Over the last \(L\)
outer denoising calls, it accumulates centered log probabilities with
configurable decay and weight. The normalized accumulator is a
product-of-experts-style consensus over full distributions rather than a vote
over discarded argmax tokens.

Two modes isolate where retained evidence matters:

- **readout:** accumulated logits determine the reported prediction, while the
  ordinary current-step prediction still updates the denoising carry;
- **feedback:** accumulated logits determine both the reported prediction and
  the prediction passed into remasking for the next denoising call.

The controls are:

- `eval_drm_evidence_last_steps`;
- `eval_drm_evidence_decay`;
- `eval_drm_evidence_weight`; and
- `eval_drm_evidence_feedback`.

A zero evidence weight is the historical evaluation path. Because the
mechanism changes only evaluation, every arm loads the identical checkpoint
and can be compared with the same AIRV examples, seed, batch, and elapsed
evaluation time.

### B. Fixed grid-agreement attenuation

The promoted grid arm keeps ordinary prefix-token RoPE and the trained
flattened one-dimensional phase on the 30-by-30 grid suffix. It also constructs
a separable row/column phasor, but uses only the magnitude of the chord between
the 1-D and 2-D phasors as a fixed multiplicative mask on the original 1-D
phasor:

`dense_grid_rope_fixed_mix: 0.5`

`dense_grid_rope_fixed_mode: amplitude_1d`

`dense_grid_rope_fixed_amplitude_power: 0.25`

For phase difference \(\Delta\) and mix \(m\), the raw chord magnitude is

\[
\sqrt{1 - 2m(1-m)(1-\cos\Delta)}.
\]

At \(m=0.5\), this becomes \(|\cos(\Delta/2)|\). The selected exponent applies
the mask as \(|\cos(\Delta/2)|^{0.25}\) to both Q and K, so attention scores
are attenuated at
position/frequency components where flattened order and row/column geometry
disagree. On the actual 30-by-30, head-dimension-64 cache, the mix-0.5 mask had
mean magnitude `0.760`, RMS `0.816`, and minimum approximately `1.5e-5`;
`10.1%`, `21.1%`, and `34.9%` of entries were below `0.25`, `0.50`, and
`0.75`, respectively. This is a substantial grid-agreement spectral filter,
not a small positional interpolation.

The initial raw interpolation combined phase and amplitude and was therefore
causally ambiguous. The completed three-way control separated:

- `raw`: chord phase plus chord amplitude;
- `unit`: the normalized chord, which changes phase while retaining unit
  magnitude; and
- `amplitude_1d`: original 1-D phase multiplied by chord magnitude.

The amplitude-only control reproduced the raw gain while pure 2-D phase did
not. The architecture is therefore named and interpreted as a
**grid-agreement attenuation prior**, not fixed 2-D RoPE.

The mask is precomputed, adds no parameters, and still requires only one Q/K
rotation. It is **not function-identical at conversion** because it changes
Q/K norms and attention scores at step zero. That immediate spectral prior is
the mechanism being tested.

A learned per-head residual interpolation remains implemented as an
exact-conversion control. Its zero gate reproduces one-dimensional RoPE
exactly, but its first GH200 batch-256 measurement was approximately `346`
examples/s versus roughly `500` for dense. Backpropagating the per-head
interpolation through every recurrent attention call remained
memory-bandwidth-heavy even after fusing the caches into one Q/K rotation. It
is not the primary arm.

### C. Support-conditioned edit-logit prior

For each example, aligned support input/output cells build an empirical
10-by-10 color-transition table. A query cell selects the table row
corresponding to its input color, and centered log probabilities from that row
form an additive residual over the ten color logits.

The primary prior is conservative:

- only valid color-to-color support positions are counted;
- the support input and output must occupy the same valid canvas, so resized
  tasks do not create accidental top-left edit statistics;
- an unseen source-color row falls back to copying that color; and
- PAD, EOS, MASK, and non-color vocabulary entries receive no edit delta.

A hidden-state-conditioned `tanh` gate is initialized to zero. Existing dense
checkpoints therefore convert exactly, while gradients can immediately reach
the gate. The one-dimensional gate weight and scalar bias use the auxiliary
Adam group rather than Muon.

Two parameter-identical controls now disambiguate the support-derived edits
from the copy prior:

- `observed_only_neutral` retains empirical rows for source colors observed in
  aligned supports, but makes every unseen row uniform before centering and
  therefore exactly zero at the logits; and
- `identity_copy_only` ignores support edits and supplies only the gated
  identity/copy table.

The primary `support_with_copy_fallback` arm must beat both controls to claim
that support-derived transitions, rather than a generic learned copy bias,
caused a gain.

### D. Role-separated dense source fusion

This zero-start low-rank residual sees four inputs before their usual
information-losing sum:

1. recurrent hidden state;
2. current input/decode injection;
3. immutable input embedding; and
4. support-derived task vector.

It also receives explicit loop-clock features. In the primary
`role_separated` mode, a shared rank-32 projection is applied to each role and
the four ordered codes are mixed before a zero-initialized up projection adds
the residual to the normal dense injection. The original dense state,
injection, and transformer call are retained.

The `summed_state` arm is parameter- and tensor-shape-matched. It has the same
projection and mixer shapes but sums the four roles before projection and
repeats the resulting code. Because those repeated slots are algebraically
redundant, this is a nominal-parameter control rather than proof of equal
effective rank. Role-separated fusion must nevertheless beat this control,
not merely dense, before a source-provenance claim is credible.

### E. Dense local-contrast residual

After every unchanged dense recurrent block, the query suffix is reshaped to
30-by-30 and a fixed valid-neighbor mean is computed. The residual is
`gate(hidden) * (neighbor_mean - hidden)`. A signed, cell-conditioned scalar
gate can learn either smoothing or sharpening. Its width-sized weight vector
and scalar bias start at zero, making checkpoint conversion exact while
allowing both tensors to receive gradients on the first update. Prefix memory,
global attention, dense FFNs, and every recurrent call are retained.

The `permuted_grid` control applies the same operator and parameters after a
fixed cell permutation and then restores row-major order. The `flat_1d`
control uses predecessor/successor neighbors. True-grid locality must beat
both controls before this is attributed to the 2-D prior.

### F. Immutable input-shape logit prior

The ARC representation assigns different vocabulary categories to interior
colors, EOS boundary cells, and PAD exterior cells. The full shape prior
constructs this category template from the immutable query input and adds it
to the final logits through a zero-start hidden-state-conditioned gate. All
ten color logits receive the same prior inside the canvas, so the path cannot
copy the input's colors or solve the transformation itself.

This is especially well matched to `arc1_easy24_aug32`: a source-JSON audit
found that all 24/24 held-out queries preserve their input dimensions, and
every task's demonstrations unanimously establish the same rule. `eos_only`
and `interior_only` modes have identical trainable parameters and isolate
explicit boundary retention from merely favoring color tokens inside the
input canvas. This suite can test same-shape retention, but cannot support a
claim about resize-rule generalization; that requires a later disjoint suite
containing output-size changes.

## Checkpoint-Compatibility Contract

| Mechanism | Existing checkpoint loads | Step-zero function | New trainable state |
| --- | --- | --- | --- |
| Logit evidence | yes, unchanged | unchanged when disabled; evaluation changes when enabled | none |
| Fixed grid-agreement attenuation | yes, no new tensors | intentionally applies a position/frequency Q/K amplitude mask | none |
| Learned gated 2-D RoPE | strict all-or-none upgrade | exactly dense at zero gate | per-head gates |
| Support edit-logit prior | strict all-or-none upgrade | exactly dense at zero gate | gate weight and bias |
| Role-separated or summed fusion | strict all-or-none upgrade | exactly dense at zero up projection | shared low-rank fusion |
| Local 2-D contrast residual | strict all-or-none upgrade | exactly dense at zero gate | cell-conditioned gate weight and bias |
| Input-shape logit prior | strict all-or-none upgrade | exactly dense at zero gate | cell-conditioned gate weight and bias |

For parameterized modules, conversion initializes a complete missing family
from the target model. A partially present family is not silently repaired:
strict loading must fail, exposing a stale or corrupt checkpoint. Optional
module construction preserves the base RNG stream so source-matched dense
parameters remain identical.

Strict tensor loading cannot distinguish behavior-only modes that have the
same state keys and shapes, including raw/unit/amplitude fixed-grid modes,
support-edit controls, and role-separated/summed fusion. Every experiment and
evaluation must therefore bind the checkpoint SHA-256 to the canonical
composed-config SHA-256 in an immutable protocol; strict tensor loading alone
is not sufficient provenance for these comparisons.

The implemented architecture configs are:

- `configs/arch/drm_support_w512_c2_dense_grid_rope.yaml`;
- `configs/arch/drm_support_w512_c2_dense_edit_logit_prior.yaml`;
- `configs/arch/drm_support_w512_c2_dense_edit_observed_only_control.yaml`;
- `configs/arch/drm_support_w512_c2_dense_edit_identity_copy_control.yaml`;
- `configs/arch/drm_support_w512_c2_dense_source_fusion.yaml`;
- `configs/arch/drm_support_w512_c2_dense_source_fusion_control.yaml`;
- `configs/arch/drm_support_w512_c2_dense_local_contrast.yaml`;
- `configs/arch/drm_support_w512_c2_dense_local_contrast_permuted_control.yaml`;
- `configs/arch/drm_support_w512_c2_dense_local_contrast_flat_control.yaml`;
- `configs/arch/drm_support_w512_c2_dense_input_shape_prior.yaml`;
- `configs/arch/drm_support_w512_c2_dense_input_shape_eos_control.yaml`; and
- `configs/arch/drm_support_w512_c2_dense_input_shape_interior_control.yaml`.

Their local evaluation configs use the corresponding
`cfg_local_arc1_easy_support_w512_c2_*_eval.yaml` files.

## Confirmed Inference-Evidence Screens

### Step-1,000 discovery

The first completed screen used the dense step-1,000 checkpoint from the
matched ClockFiLM-memory experiment, the `arc1_easy24_aug32` suite, identical
AIRV views, AIRV batch 256, and evaluation seed 1,000. Mean cell accuracy below
is recomputed from the saved, non-padding views. Pass entries are counts for
pass@1/pass@2/pass@32 over 24 tasks.

| Arm | Evidence use | Mean cell accuracy | Pass@1/2/32 | Evaluation time |
| --- | --- | ---: | --- | ---: |
| historical dense | none | 0.631216 | 0/3/3 | approximately 18.8-18.9s |
| last 8, decay 1.0, weight 1.0 | readout only | 0.634599 | 0/3/3 | approximately 18.8-18.9s |
| last 8, decay 1.0, weight 1.0 | feedback | 0.644113 | 1/4/4 | approximately 18.8-18.9s |
| last 16, decay 1.0, weight 0.5 | feedback | **0.649072** | 1/3/3 | approximately 18.8-18.9s |

Readout-only accumulation gave a small smooth-metric gain without changing
the exact-task counts. Feedback was more promising: last-8/weight-1.0 improved
mean cell accuracy by `0.012897` and recovered one additional task at each of
pass@1, pass@2, and pass@32. Last-16/weight-0.5 had the best mean accuracy
(`+0.017856`) but did not retain the pass@2/pass@32 improvement. Evaluation
cost was effectively unchanged at this resolution.

The authoritative GH200 artifacts are under
`/lambda/nfs/east-3/arc2026-drm/runs/dense_evidence_screen_20260728` for
readout-only arms and
`/lambda/nfs/east-3/arc2026-drm/runs/dense_evidence_feedback_screen_20260728_v2`
for feedback arms.

### Step-1,487 confirmation

A second feedback screen used a later dense step-1,487 checkpoint on the same
24-task AIRV suite.

| Arm | Mean cell accuracy | Delta vs historical | Pass@1/2/32 |
| --- | ---: | ---: | --- |
| historical dense | 0.713972 | — | 4/5/6 |
| last 8, decay 1.0, weight 1.0 | 0.719338 | +0.005366 | 4/5/7 |
| last 12, decay 1.0, weight 0.5 | 0.719671 | +0.005699 | 4/5/7 |
| last 16, decay 1.0, weight 0.5 | **0.724901** | **+0.010929** | 4/5/7 |

The last-16 arm again led mean accuracy, now by `1.0929` percentage points,
and all three evidence arms added one pass@32 solve. None changed pass@1 or
pass@2. This is directionally consistent with retained evidence helping the
smooth metric and the wide candidate pool, but it is not an independent
holdout: the evidence window/weight choices were selected on the same 24
tasks, this is one evaluation seed, and the historical zero-weight baseline
was not emitted by the same immutable runner namespace. Before promotion,
rerun weight zero and the selected arm together under one frozen protocol and
replicate the evaluation seed. The independently co-run grid screen at the
same nominal step reports pass@32 `7` for its baseline rather than the
historical evidence baseline's `6`, which is a concrete warning against
treating reused historical outputs as interchangeable.

Both evidence screens are inference comparisons on already-trained dense
checkpoints, not architecture-training results.

## Confirmed Grid-Prior Screens

### Raw interpolation strength

The first inference-only strength sweep used the same dense step-1,000
checkpoint, `arc1_easy24_aug32` AIRV views, batch 256, and evaluation seed
1,000. `raw` linearly interpolates the 1-D and separable 2-D cos/sin caches, so
intermediate mixes change both phase and amplitude.

| Raw mix | Mean cell accuracy | LM loss | Pass@1/2/32 |
| ---: | ---: | ---: | --- |
| 0.00 | 0.631216 | 2.211881 | 0/3/3 |
| 0.10 | 0.656139 | 2.018070 | 0/3/3 |
| 0.25 | 0.674627 | 1.884095 | 1/3/4 |
| 0.50 | **0.678329** | **1.849107** | 0/4/4 |
| 0.75 | 0.662838 | 1.947359 | 0/3/4 |
| 1.00 | 0.586097 | 2.476542 | 0/0/4 |

Raw mix 0.5 improved mean accuracy by `4.7113` percentage points and reduced
LM loss by `0.362774` versus the exact 1-D path. Full 2-D phase was much worse
on mean accuracy and loss. The non-monotonic curve already argued against a
simple “more 2-D is better” interpretation.

### Phase-versus-amplitude causal disambiguation

The exact mix-0 baseline and raw mix-0.5 arm were rerun alongside normalized
phase-only and amplitude-only controls:

| Control | Phase used on grid | Amplitude | Mean cell accuracy | LM loss | Pass@1/2/32 |
| --- | --- | --- | ---: | ---: | --- |
| baseline mix 0 | 1-D | unit | 0.631217 | 2.211881 | 0/3/3 |
| raw | chord phase | chord magnitude | **0.678329** | 1.849107 | 0/4/4 |
| unit | normalized chord phase | unit | 0.617808 | 2.306113 | 0/2/3 |
| `amplitude_1d` | 1-D | chord magnitude | 0.676743 | **1.840088** | **1/4/5** |

The pure phase arm underperformed the exact 1-D baseline, while
`amplitude_1d` nearly reproduced raw mean accuracy, achieved the lowest loss,
and improved all three pass counts over baseline. This isolates attenuation at
frequencies where 1-D and grid phasors disagree as the useful prior. The
amplitude family, rather than a phase replacement, was therefore promoted to
a clean exponent screen; no positive claim about replacing flattened RoPE
with 2-D geometry is supported.

### Later-checkpoint grid confirmation

The initial full-strength amplitude prior was also tested on dense step 1,487
using the same checkpoint and AIRV views for both arms with evaluation seed
1,000.

| Arm | Mean cell accuracy | LM loss | Pass@1/2/32 |
| --- | ---: | ---: | --- |
| exact 1-D baseline | 0.713968 | 1.659772 | 4/5/7 |
| mix-0.5 `amplitude_1d` | **0.718936** | **1.575930** | 5/5/5 |

The prior retained a positive smooth signal: `+0.4968` percentage points mean
accuracy and `-0.083842` LM loss, while pass@1 gained one and pass@2 was flat.
However pass@32 lost two solves. This is promising but mixed rather than a
clean replication; the 250/1,000-step training screen must report all pass
budgets and must not promote solely on mean accuracy or loss. The
authoritative artifacts are under
`/lambda/nfs/east-3/arc2026-drm/runs/dense_grid_agreement_step1487_seed1000_20260729`.

### Agreement-mask exponent selection

A subsequent screen held the midpoint geometry fixed and varied only the
amplitude exponent. Power zero uses an exact unit mask and is
bitwise-equivalent to ordinary 1-D RoPE; unlike recomputing
`sqrt(cos² + sin²)` at a nominal unit endpoint, it cannot introduce
floating-point-scale Q/K attenuation. The step-1,487 exact baseline therefore
differs slightly from the preliminary nominal mix-zero row above.

| Power | Step-1,000 mean/loss | Step-1,000 pass@1/2/32 | Step-1,487 mean/loss | Step-1,487 pass@1/2/32 |
| ---: | --- | --- | --- | --- |
| 0.00 | 0.631217 / 2.211881 | 0/3/3 | 0.714074 / 1.656687 | 4/5/7 |
| 0.25 | **0.660364 / 1.976910** | 0/3/3 | **0.718931 / 1.600108** | **5/5/7** |
| 0.50 | 0.673302 / 1.877130 | 1/4/5 | 0.716587 / 1.602458 | 5/5/6 |
| 0.75 | 0.679498 / 1.843603 | 1/4/5 | 0.715757 / 1.593894 | 5/5/6 |
| 1.00 | 0.676743 / 1.840088 | 1/4/5 | 0.718936 / 1.575930 | 5/5/5 |
| 1.50 | 0.681651 / 1.794964 | 0/4/5 | 0.721047 / 1.550891 | 4/4/5 |
| 2.00 | 0.680466 / 1.798703 | 1/4/5 | 0.722014 / 1.539423 | 4/4/5 |

Stronger powers optimize the smooth metrics more aggressively but trade away
later pass@2 and pass@32. Power `0.25` is the pre-registered training choice:
it improves mean accuracy and loss at both checkpoints, gains one pass@1 at
step 1,487, and does not reduce pass@1, pass@2, or pass@32 at either
checkpoint. The authoritative roots are
`/lambda/nfs/east-3/arc2026-drm/runs/dense_grid_agreement_power_step1000_20260729`
and
`/lambda/nfs/east-3/arc2026-drm/runs/dense_grid_agreement_power_step1487_20260729`.

## Confirmed GH200 Throughput

### Grid-agreement amplitude prior

The fixed mix-0.5 `amplitude_1d` implementation retains dense-like throughput.
The measurement used exponent 1.0, but the selected 0.25 exponent changes only
the precomputed cache values and executes the identical runtime operations:

| Global batch | Examples/s |
| ---: | ---: |
| 256 | 497.986 |
| 384 | 500.246 |
| 448 | 501.905 |
| 512 | **502.650** |

Batch 512 is the safe choice, with `15.07%` memory headroom and throughput at
the measured peak. This arm is within the 3% dense-parity threshold and does
not require an equal-time dense continuation solely for speed.

### Fair source-fusion comparison

The fair `gh200_fusion_fair_v4` sweep used the corrected, identical projection
and mixer shapes for summed-state and role-separated fusion:

| Global batch | Summed-state ex/s | Role-separated ex/s |
| ---: | ---: | ---: |
| 128 | 384.476 | 387.892 |
| 192 | 389.411 | 392.289 |
| 256 | 391.928 | 395.219 |
| 320 | 393.493 | 396.791 |
| 384 | **393.755** | **397.489** |
| 448 | 394.347 | 397.824 |
| 512 | 395.367 | 398.742 |

Batch 384 is the safe point for both arms: summed-state retained `11.72%`
memory headroom and role-separated retained `11.01%`. Role-separated is only
about `0.95%` faster at that same batch, so speed does not explain a future
quality difference between the two fusion modes. Both deliver only about
`79%` of dense throughput, however, so any fusion promotion requires an
equal-compute dense continuation. The authoritative summary is
`/lambda/nfs/east-3/arc2026-drm/runs/dense_prior_architecture_screen_20260728/speed/gh200_fusion_fair_v4/summary.tsv`.

### Promoted-arm common-batch sweep

The final pre-run sweep measured the dense control and both grid-plus-edit
combinations using the exact production code and 10 warm-up plus 25 measured
Muon updates:

| Arm | Batch 384 ex/s | Batch 448 ex/s | Batch 512 ex/s | Batch-384 reserved/headroom |
| --- | ---: | ---: | ---: | ---: |
| dense | 501.569 | 502.511 | 503.540 | 60.299 GiB / 36.19% |
| grid + support/copy | 498.186 | 498.730 | 500.869 | 60.303 GiB / 36.19% |
| grid + observed-only edits | 497.949 | 499.181 | 500.828 | 60.303 GiB / 36.19% |

All promoted arms are within `0.73%` of dense at batch 384 and within the
pre-registered 3% dense-parity band. Batch 512 improves examples/s by only
`0.39%` for dense, `0.54%` for grid plus support/copy, and `0.58%` for grid
plus observed-only edits relative to batch 384. The throughput curve has
therefore already saturated at 384. For the same 1.536 million examples,
batch 384 permits 4,000 optimizer updates while batch 512 permits only 3,000,
and retains approximately 34 GiB rather than 14 GiB of memory headroom.
Batch 384 is the selected learning operating point; this is an
example-compute-matched update-frequency choice, not a claim that its raw
throughput is higher. The authoritative summary is
`/lambda/nfs/east-3/arc2026-drm/runs/dense_prior_highbatch_speed_20260729/speed/gh200_combo_v1/summary.tsv`.

## Exact Small-ARC-1 Training Protocol

Architecture comparisons use the same protocol as the completed dense,
LoopAttnRes, and ClockFiLM memory comparison:

- dataset: `data/arc1_easy24_aug32`;
- source: the exact dense width-512/c2 step-20,000 model checkpoint;
- global training batch: 88;
- seed: 0;
- trunk optimizer: Muon, LR `0.002`;
- auxiliary Adam LR: `0.0001`;
- EMA: `0.999`;
- identical example order and dataloader state across arms;
- first checkpoint/evaluation: step 250;
- resumed checkpoint/evaluation: step 1,000; and
- AIRV evaluation batch: 256, reporting mean cell accuracy, LM loss, and
  pass@1/pass@2/pass@32.

Each arm constructs the same fresh optimizer from its converted source model.
The 250-to-1,000 continuation then resumes that arm's exact optimizer, EMA,
RNG, and dataloader state.

The throughput sweep uses 10 warm-up and 25 measured GH200 Muon updates per
batch point. A safe batch must be within 3% of the arm's measured peak while
retaining at least 10% memory headroom. Speed is reported both at each arm's
safe batch and at the same batch as dense.

Compute-matched continuation uses a frozen timing definition in the
provenance-complete schema-3 planner. For each arm it sums the synchronized
`timing_window.seconds` from stages
0-to-250 and 250-to-1,000, then subtracts `save_seconds` only for recovery
snapshots strictly inside each measured optimizer-step interval. The timing
therefore includes dataloader wait and ordinary training-loop wall time but
does not charge a model for intermediate recovery serialization; the final
recovery save occurs after the synchronized timing boundary. The dense target
is the nearest whole step under half-up rounding,

\[
\max\left(1000,\;
\operatorname{round}_{\mathrm{half\ up}}
\left(\frac{t_{\mathrm{candidate}}}
{t_{\mathrm{dense},1000}/1000}\right)\right).
\]

The continuation resumes the exact dense step-1,000 optimizer, EMA, RNG, and
dataloader state at batch 88. Its AIRV evaluation uses seed 1,000 regardless of
the resulting target step. Protocol reports retain the projected and realized
time mismatch. A synthetic validation changes only intermediate recovery-save
duration and confirms that the target step is invariant.

The first training matrix is intentionally isolated:

| Arm | Question |
| --- | --- |
| dense | unchanged capacity and speed control |
| grid-agreement amplitude, power 0.25 | does conservatively suppressing 1-D/grid-disagreement frequencies improve dense attention after training? |
| support edits plus copy fallback | does the combined explicit transformation/copy prior help? |
| observed-only edit control | do support-observed transitions help without an unseen-row copy prior? |
| identity-copy-only control | does a learned copy prior explain the edit arm without support transitions? |
| summed-state fusion | does nominally matched low-rank capacity help after role information is collapsed? |
| role-separated fusion | does preserving source identity beat the parameter/shape-matched sum? |

Cross-denoising feedback is evaluated on every saved checkpoint but is not
silently substituted for historical evaluation. Reports must show both
ordinary and pre-registered evidence-feedback readouts.

The official checkpoints use EMA `0.999`, preserving equivalence with the
historical dense 4/5/6 protocol. This decay is an important short-screen
diagnostic: even an instantaneous parameter change contributes only
`1 - 0.999^250 = 22.1%` and `1 - 0.999^1000 = 63.2%` to the EMA checkpoint,
and gradually learned zero-start paths contribute less. Fixed
grid-agreement attenuation has its full effect immediately. Therefore save or
evaluate a live-weight diagnostic beside the official EMA result before
declaring a trainable zero-start prior dead; do not replace the historical EMA
result with that diagnostic.

## Matched Batch-88 Training Results

The complete immutable 250-to-1,000-step run is stored under
`/lambda/nfs/east-3/arc2026-drm/runs/dense_prior_architecture_screen_20260728/mechanics/arc1easy24_b88_seed0_dense_prior_v1`.
The source checkpoint SHA-256 is
`ac08ee1195a2e5c2bc58a8afb8adeb2fb78d5d23e5a66e886a6a70ed14ff8155`.
All pass entries below are task counts out of 24.

The step-250 live-weight diagnostic identified the useful branches while the
EMA was still dominated by the source checkpoint:

| Arm | Mean accuracy | LM loss | Pass@1/2/32 |
| --- | ---: | ---: | --- |
| dense | 0.452526 | 3.405319 | 2/2/4 |
| grid agreement | 0.552861 | 2.651293 | 0/1/3 |
| support edits plus copy | 0.564805 | 2.513015 | 4/5/5 |
| observed transitions only | 0.597885 | 2.301699 | 3/3/4 |
| identity copy only | 0.568831 | 2.575535 | 2/2/2 |
| summed-state fusion control | 0.606810 | 2.307711 | 1/3/4 |
| role-separated fusion | 0.484543 | 3.207874 | 1/1/2 |

At step 1,000 the promoted grid and edit signals persisted in both live and
EMA weights:

| Arm | Live mean/loss | Live pass@1/2/32 | EMA mean/loss | EMA pass@1/2/32 | Incremental 250-to-1,000 compute |
| --- | --- | --- | --- | --- | ---: |
| dense | 0.672546 / 1.957914 | 4/6/6 | 0.465982 / 3.345865 | 0/3/3 | 139.497s |
| grid agreement | 0.691796 / 1.849517 | 5/5/8 | **0.591350 / 2.443526** | 0/1/3 | 141.534s |
| support edits plus copy | 0.690306 / 1.823407 | **6/6/9** | 0.576500 / 2.607662 | **2/3/3** | 139.959s |
| observed transitions only | **0.734338 / 1.548264** | 5/6/6 | 0.521564 / 2.954023 | 3/3/3 | 140.387s |
| identity copy only | 0.686003 / 1.936842 | 4/6/9 | 0.511548 / 3.042984 | 0/3/3 | 140.304s |
| summed-state fusion control | 0.679120 / 1.982233 | 6/7/7 | 0.475212 / 3.266062 | 0/2/2 | 177.762s |
| role-separated fusion | 0.674023 / 2.007783 | 4/4/7 | 0.387771 / 3.863930 | 0/1/2 | 175.911s |

The edit controls give a coherent causal decomposition. Support-observed
transitions produce the large smooth-metric gain. The identity/copy component
retains three extra live pass@32 tasks relative to observed-only. Combining
them produces the best live pass@1 and ties the best pass@32 while still
beating identity-only on mean accuracy and loss. Role-separated fusion fails
its parameter/shape-matched summed-state control in every reported live
metric. Summed-state fusion is not promoted from this table because it is
approximately 27% slower over the incremental interval; its equal-compute
dense comparison rejects it. Matching the summed control's cumulative
`237.867s` led to a dense target of step 1,274. The realized dense time was
`241.912s` (1.70% high), and dense scored `0.646283 / 2.156785 / 3/3/6`
against summed fusion's `0.475212 / 3.266062 / 0/2/2` using the official EMA
weights. The role-separated arm similarly lost to dense step 1,261 on every
reported metric. The authoritative compute-match summary is
`/lambda/nfs/east-3/arc2026-drm/runs/dense_prior_architecture_screen_20260728/compute_matched/arc1easy24_b88_seed0_dense_prior_v1_compute_v1/summary.tsv`.

## Decision Rules

1. Do not combine mechanisms before isolated 250- and 1,000-step results are
   complete.
2. Treat pass@1, pass@2, and pass@32 as required outcomes, but do not select on
   one noisy pass count alone. Mean cell accuracy and LM loss must show a
   persistent, directionally coherent signal from 250 to 1,000 steps.
3. A trainable zero-start branch must show finite, nonzero diagnostics without
   growing to dominate the dense injection or logits. A dead branch is an
   implementation/optimization result, not evidence against its prior. Inspect
   both live and EMA weights because EMA `0.999` strongly attenuates a new path
   in a 250/1,000-step screen.
4. If an architecture is more than 3% slower than dense, resume the exact
   faster dense parent from step 1,000 to the nearest whole step matching the
   candidate's cumulative synchronized update time after strictly intermediate
   recovery-save overhead is removed. Report both projected and realized time
   mismatch.
5. Grid-agreement `amplitude_1d` should be compared at equal steps and
   throughput. Its completed safe-batch sweep is within the 3% dense threshold,
   so no speed continuation is required unless the matched training run
   materially changes that result.
6. Role-separated fusion promotes only if it beats both dense and the
   parameter/shape-matched summed-state control. Both fusion modes are about
   21% slower than dense and therefore require equal-compute dense
   continuations.
7. An isolated arm promotes to combination/disjoint confirmation only if its
   gain survives step 1,000, does not materially damage pass@1/2/32, and
   survives any required equal-time dense comparison.
8. A promoted arm is then confirmed on `arc1_easy_next24_aug32` before broad
   pretraining. The first combination should contain only independently
   positive mechanisms; no all-at-once model is pre-registered.
9. The primary edit arm must beat both `observed_only_neutral` and
   `identity_copy_only`; otherwise attribute the result to the surviving
   component rather than to support-derived edits plus copy fallback.
10. Evidence feedback promotes only after a zero-weight baseline is co-run in
    the same immutable namespace and the selected setting is replicated. Its
    current step-1,487 result is same-suite confirmation, not a holdout.

The leading contingent combination is grid-agreement attenuation plus the best
support/fusion arm, with evidence feedback retained as a separately reported
inference option. This is a plan, not a result.

## Higher-Batch Confirmation and Next Dense Priors

The batch-88 run is retained only as an exact bridge to the historical
comparison. It is not the intended final screening budget. After the
step-1,000 causal results are available, promote only credible isolated arms
into a fresh common-batch run:

- dataset: the same `arc1_easy24_aug32`;
- common global batch: 384, the largest point already shown safe for every
  current arm;
- fresh source: the same immutable width-512/c2 step-20,000 checkpoint;
- checkpoints: steps 1,000 and 4,000, with exact optimizer/EMA/RNG/dataloader
  resume between them;
- official EMA and diagnostic live-weight evaluation at both checkpoints;
- identical seed, data order, Muon/Adam learning rates, and AIRV views; and
- dense included in the same namespace, with an additional equal-wall-clock
  dense continuation for any arm outside the 3% throughput band.

At batch 384, step 4,000 processes 1.536 million training examples per arm,
about 17.5 times the examples in the batch-88 step-1,000 screen. This is large
enough for EMA 0.999 to retain about 98.2% of an instantaneous change while
remaining a short, same-suite architecture screen rather than broad
pretraining.

The first batch-384 checkpoint confirms that the larger training exposure is
useful rather than merely filling memory. Dense step 1,000 processes 384,000
examples versus 88,000 in the historical bridge:

| Dense step 1,000 | Mean accuracy | LM loss | Pass@1/2/32 |
| --- | ---: | ---: | --- |
| batch 88 live | 0.672546 | 1.957914 | 4/6/6 |
| batch 384 live | **0.746259** | **1.601124** | **10/10/12** |
| batch 88 EMA | 0.465982 | 3.345865 | 0/3/3 |
| batch 384 EMA | **0.534503** | **2.923901** | **2/3/3** |

The live batch-384 control gains `+7.3713` percentage points mean accuracy,
reduces loss by `0.356790`, and gains 6/4/6 tasks at pass@1/2/32. Its measured
0-to-1,000 synchronized window is `771.018s`, or `498.043` examples/s,
consistent with the short throughput sweep. Remaining arms are still running,
so this is evidence for the larger screen budget, not yet an architecture
comparison.

The grid-agreement arm has also completed step 1,000:

| Batch-384 step 1,000 | Mean accuracy | LM loss | Pass@1/2/32 |
| --- | ---: | ---: | --- |
| dense live | 0.746259 | 1.601124 | 10/10/12 |
| grid agreement live | **0.752981** | **1.543129** | **11/12/12** |
| dense EMA | 0.534503 | 2.923901 | 2/3/3 |
| grid agreement EMA | **0.626486** | **2.352978** | **2/3/4** |

Grid agreement is only `0.27%` slower in synchronized step time and improves
both smooth metrics in live and EMA views. It gains 1/2/0 live tasks and
0/0/1 EMA tasks at pass@1/2/32. This is a credible promotion signal, with the
pre-registered step-4,000 result still required.

The full support-edit-plus-copy arm is stronger still:

| Batch-384 step 1,000 | Mean accuracy | LM loss | Pass@1/2/32 |
| --- | ---: | ---: | --- |
| dense live | 0.746259 | 1.601124 | 10/10/12 |
| support edits + copy live | **0.798607** | **1.247929** | **12/13/15** |
| dense EMA | 0.534503 | 2.923901 | 2/3/3 |
| support edits + copy EMA | **0.622576** | **2.394651** | **3/3/4** |

Relative to dense live, the arm gains `+5.2348` percentage points mean
accuracy, reduces loss by `0.353195`, and gains 2/3/3 net tasks at
pass@1/2/32 with only `0.45%` additional synchronized step time. It loses no
dense pass@1 or pass@2 tasks. At pass@32 it gains four tasks and loses one,
for the reported net gain of three. The observed-only and identity-copy
controls remain necessary before attributing this to support-derived edits
rather than the copy fallback.

The observed-transition-only causal control has now completed:

| Batch-384 step 1,000 | Mean accuracy | LM loss | Pass@1/2/32 |
| --- | ---: | ---: | --- |
| dense live | 0.746259 | 1.601124 | 10/10/12 |
| support edits, observed only, live | **0.804439** | **1.200284** | **13/13/16** |
| dense EMA | 0.534503 | 2.923901 | 2/3/3 |
| support edits, observed only, EMA | **0.621970** | **2.379002** | **4/4/4** |

Relative to dense live, observed-only gains `+5.8180` percentage points mean
accuracy, reduces loss by `0.400840`, and gains 3/3/4 tasks at
pass@1/2/32. Relative to the full support-edit-plus-copy arm, it gains
`+0.5832` percentage points mean accuracy, reduces loss by `0.047646`, and
gains 1/0/1 tasks. EMA smooth accuracy is essentially tied with the full arm
(`-0.0606` percentage points), while EMA loss and all three EMA pass counts
also favor observed-only. Its synchronized 0-to-1,000 compute is `774.195s`,
within `0.41%` of dense. At this larger batch and exposure, the generic copy
fallback is therefore not responsible for the gain and is slightly harmful;
the support-observed transition prior is the principal promoted mechanism.

The final identity/copy-only negative control has also completed:

| Batch-384 step 1,000 | Mean accuracy | LM loss | Pass@1/2/32 |
| --- | ---: | ---: | --- |
| dense live | **0.746259** | **1.601124** | **10/10/12** |
| identity/copy only, live | 0.737412 | 1.682670 | 9/10/14 |
| dense EMA | 0.534503 | 2.923901 | 2/3/3 |
| identity/copy only, EMA | **0.613183** | **2.451142** | 2/3/3 |

Copy-only trails dense live by `0.8847` percentage points mean accuracy,
increases loss by `0.081546`, and changes pass counts by -1/0/+2. It does
improve EMA smooth accuracy and loss, but does not improve any EMA pass count.
Most importantly, observed-only support edits beat copy-only by `+6.7027`
percentage points live mean accuracy, reduce live loss by `0.482386`, and gain
4/3/2 tasks at pass@1/2/32; EMA also favors observed-only by 2/1/1 tasks.
Thus the generic identity/copy prior may provide some early smoothing or
candidate diversity, but cannot explain the strong live result. The
support-derived transition table is the operative new prior.

The two grid-plus-edit combinations complete the batch-384 step-1,000 matrix:

| Batch-384 step 1,000 | Mean accuracy | LM loss | Pass@1/2/32 |
| --- | ---: | ---: | --- |
| grid + support/copy, live | 0.779489 | 1.315066 | 9/11/15 |
| grid + observed-only, live | 0.779576 | 1.392247 | 10/12/15 |
| grid + support/copy, EMA | 0.578722 | 2.628173 | 1/3/4 |
| grid + observed-only, EMA | 0.516220 | 3.047228 | 3/3/4 |

Both combinations are within `0.76%` of dense synchronized runtime, but neither
improves on the corresponding edit-only arm. Observed-only edit remains the
step-1,000 winner at `0.804439/1.200284/pass 13/13/16`; adding grid agreement
reduces it by `2.4864` percentage points mean accuracy, increases loss by
`0.191963`, and loses 3/1/1 tasks. The two useful priors are therefore not
additive in this direct logit-residual composition.

The task-level change contains no regressions in the previously solved sets:
batch 384 adds six pass@1 tasks, four pass@2 tasks, and six pass@32 tasks.
Mean unique candidates per task falls slightly from `26.5` to `25.58`, while
the winning candidate's mean vote rises from `5.25` to `7.0`, consistent with
better hypothesis consolidation rather than gains from indiscriminate
diversity. A direct application of the evaluator's EOS crop to the 792 real
AIRV views shows correct output dimensions on `761/792` (`96.09%`) batch-88
predictions and `792/792` batch-384 predictions. Input/output dimensions are
identical on all of these views. Thus boundary retention is already saturated
for the larger dense control; the input-shape arms primarily test whether the
prior accelerates or regularizes learning, not whether dense step 1,000 still
lacks the correct cropped shape.

Two additional dense-preserving priors were selected from the literature
review:

1. **Self-conditioned belief feedback (implemented and screened).** At every
   cell that remains masked, replace the information-free MASK-only carry by a
   weighted expected vocabulary embedding under the previous denoising
   logits. Unmasked cells retain the historical discrete carry. This
   parameter-free form adds no denoiser calls and weight zero executes the
   historical path exactly. It preserves the soft belief that ordinary
   remasking discards. The mechanism is motivated by self-conditioning in
   discrete diffusion
   ([Chen, Zhang, and Hinton, 2022](https://arxiv.org/abs/2208.04202)) and by
   the more directly matched observation that a still-masked discrete position
   otherwise discards its previous clean-state estimate
   ([Cardei, Ta, and Fioretto, 2026](https://arxiv.org/abs/2604.26985)).
2. **Zero-gated 2-D local contrast (implemented; validation passed).** After
   every unchanged dense recurrent block, compute the fixed eight-neighbor
   mean on the 30-by-30 suffix and form `neighbor_mean - center`. A
   hidden-state-conditioned signed scalar gate multiplies this contrast before
   it is added to the dense state. Its weight vector and bias start at zero,
   so existing checkpoints convert exactly. This is deliberately lighter than
   the initially proposed learned depthwise convolution plus channel mixer:
   it supplies the same explicit row/column adjacency prior with only 513
   parameters at width 512 and avoids a new large activation/matrix path at
   batch 384. The signed gate can learn either local smoothing or local
   sharpening on each cell. A fixed-permutation control executes the same
   operator and parameters on false neighborhoods; a flattened
   predecessor/successor control tests generic sequence locality. This is
   motivated by ARC evidence that explicit 2-D representation and
   spatial/object biases matter
   ([Li et al., 2024](https://arxiv.org/abs/2410.06405)).
3. **Immutable input-shape logits (implemented; validation passed).** Preserve
   the input canvas's PAD/EOS/interior categories through a gated output-logit
   path that is agnostic among all ten interior colors. This is a direct
   information-retention prior, not an extra solver. On the selected 24-task
   suite, every output retains the query input dimensions and every support
   set unanimously exhibits that rule. The full, EOS-only, and interior-only
   arms isolate which part matters. Any resize-generalization claim remains
   explicitly out of scope for this suite.

The first self-conditioning screen used the step-1,000 live dense weights and
fixed AIRV seed 1,000:

| Weight / temperature | Mean accuracy | LM loss | Pass@1/2/32 | Eval time |
| --- | ---: | ---: | --- | ---: |
| 0 / 1.0 control | 0.672546 | 1.957914 | 4/6/6 | 19.070s |
| 0.125 / 1.0 | 0.673873 | 1.955676 | 5/5/6 | 19.144s |
| 0.5 / 1.0 | 0.681167 | 1.927105 | 4/5/5 | 19.050s |
| 1.0 / 1.0 | **0.711767** | **1.765450** | 4/4/7 | 19.084s |

Full feedback gives a large smooth-metric gain and one pass@32, but loses two
pass@2 tasks; the conservative weight gains one pass@1 with a one-task
pass@2 tradeoff. Both are retained for confirmation on later EMA/high-batch
checkpoints. The authoritative artifact is
`/lambda/nfs/east-3/arc2026-drm/runs/dense_self_conditioning_live_step1000_20260729/summary.tsv`.

A replication began immediately after the high-batch matrix. The completed
step-1,000 EMA block is:

| Weight / temperature | Mean accuracy | LM loss | Pass@1/2/32 |
| --- | ---: | ---: | --- |
| 0 / 1.0 | 0.534503 | 2.923901 | 2/3/3 |
| 0.125 / 1.0 | 0.553492 | 2.805388 | 2/3/4 |
| 1.0 / 1.0 | **0.642263** | **2.283280** | 1/3/3 |

The conservative weight improves both smooth metrics and pass@32 without
losing pass@1 or pass@2. Full feedback gives the strongest smooth result but
loses one pass@1 task. The live and step-4,000 blocks did not run because the
failed continuation pruned the direct step-1,000 live recovery state before
the queued ablation consumed it. The artifact root is
`/lambda/nfs/east-3/arc2026-drm/runs/dense_selfcond_b384_confirm_20260729`.
The runner now preserves evaluated live states under `milestones/`, outside
recovery rotation, and the queue prefers that durable copy.

The 2-D local residual remains second: it is cheap and supplies a genuinely
new spatial prior, but must beat both false-neighborhood controls and then
fixed grid-agreement attenuation rather than merely duplicate it. Its first
screen is pre-registered as dense/grid/permuted-grid/flat-1D at common batch
384, together with full/EOS-only/interior-only input-shape arms, at steps 1,000
and 4,000, Muon `0.002`, auxiliary Adam `0.0001`, and the same
source/data/EMA/AIRV protocol. The queued runner first executes a 384/448/512
speed sweep and starts training only if all seven arms are within 3% of dense
at batch 384 and retain at least 10% memory headroom; otherwise it stops for an
equal-time redesign. The immutable code root is
`/lambda/nfs/east-3/arc2026-drm/repo_dense_spatial_shape_20260729`, the speed
root is
`/lambda/nfs/east-3/arc2026-drm/runs/dense_spatial_shape_speed_20260729`, and
the gated training root is
`/lambda/nfs/east-3/arc2026-drm/runs/dense_spatial_shape_b384_4k_20260729`.
The GH200 speed sweep completed before the gate:

| Batch-384 arm | Examples/s | Difference from dense | Headroom |
| --- | ---: | ---: | ---: |
| dense | 502.237 | — | 34.20 GiB |
| true 2-D local contrast | 412.618 | -17.84% | 32.18 GiB |
| permuted neighborhoods | 397.862 | -20.78% | 31.19 GiB |
| flat-1D neighborhoods | 431.493 | -14.08% | 30.21 GiB |
| full input shape | 495.504 | -1.34% | 31.56 GiB |
| EOS-only input shape | 495.180 | -1.41% | 31.56 GiB |
| interior-only input shape | 495.408 | -1.36% | 31.56 GiB |

All three local-contrast variants fail the pre-registered 3% throughput gate,
whereas all three input-shape arms pass. The all-arm quality screen therefore
should not run as registered. The gate script also encountered a nonportable
`awk` variable-name error after writing the complete summary; this did not
change the scientific decision. The variable has been corrected locally.
An input-shape-only quality run remains justified at the next safe compute
handoff; local contrast requires a cheaper implementation first.
Attention-map
residuals are deferred because storing or recomputing full
`batch x heads x tokens x tokens` maps is incompatible with the desired
batch-384 screen; a future version should use a low-rank landmark summary
rather than a full attention matrix.

### Downstream width-1280 handoff

The original width-1280/c4 pretraining lineage is durably queued after the
complete dense-program chain. Tmux session
`w1280_resume_after_dense_program` waits for
`dense_spatial_shape_queue`, then resumes the optimizer-bearing checkpoint
from step 500,000 through the original 1,600,000-step schedule at batch 128.
It uses the unchanged halt-detached configuration and original 80/15/5
NVARC-v2/ARC-Mega/ARC-Gen-v2 pools.

Preflight confirmed:

- step-500,000 checkpoint SHA-256
  `56da6cc882f1acbde13369151e54fe8268ccfcc102440f8a6b1342db8cefd402`;
- checkpoint `step=500000`, `total_steps=1600000`, and nonempty optimizer
  state;
- training `rm.py` and `losses.py` exactly match their checkpoint snapshots;
  and
- all three pool-manifest hashes match the original immutable protocol.

The handoff script is
`scripts/queue_w1280_resume_after_dense_program_gh200.sh`; its run root is
`/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_eos1_switchback_from400000/queued_from500000_to1600000`.
It checkpoints every 25,000 steps and retries from the newest valid optimizer
checkpoint after transient exits. The active two-hour thread heartbeat
`gh200-training-health-check` verifies queue order, single-process GPU
ownership, progress/log freshness, checkpoint advancement, thermals, disk,
and failure signatures.

## Diagnostics

Training reports must retain the usual loss, dense accuracy, exact accuracy,
elapsed time, throughput, peak memory, and pass@1/2/32, plus mechanism-specific
scalars:

- source fusion residual RMS:
  `dense_source_fusion_residual_rms`;
- fusion-to-base injection RMS ratio:
  `dense_source_fusion_injection_rms_ratio`;
- learned interpolation or fixed agreement-mask mix and magnitude:
  `dense_grid_rope_gate` and `dense_grid_rope_gate_abs`;
- edit-prior mean absolute gate:
  `dense_edit_prior_gate_abs`;
- edit-prior output RMS:
  `dense_edit_prior_prior_rms`; and
- fraction of support transition rows observed:
  `dense_edit_prior_seen_row_fraction`;
- fraction of actual query color cells whose source row was observed in the
  aligned supports:
  `dense_edit_prior_query_seen_transition_fraction`; and
- fraction of actual query color cells receiving the primary arm's unseen-row
  copy fallback:
  `dense_edit_prior_query_copy_fallback_fraction`; and
- local-contrast signed/absolute gate, ungated contrast RMS, residual RMS, and
  residual-to-dense RMS ratio:
  `dense_local_contrast_gate`, `dense_local_contrast_gate_abs`,
  `dense_local_contrast_contrast_rms`, `dense_local_contrast_residual_rms`,
  and `dense_local_contrast_residual_rms_ratio`; and
- input-shape signed/absolute gate, output prior RMS, and immutable input EOS
  and interior fractions:
  `dense_input_shape_prior_gate`, `dense_input_shape_prior_gate_abs`,
  `dense_input_shape_prior_prior_rms`,
  `dense_input_shape_prior_input_eos_fraction`, and
  `dense_input_shape_prior_input_interior_fraction`.

Evidence evaluation reports the last-step window, decay, weight, feedback
mode, mean cell accuracy from saved valid views, evidence-consistent LM loss,
pass@1/2/32, and evaluation seconds. Standard `all/accuracy`, `all/lm_loss`,
and saved predictions must describe the evidence-modified final readout;
`pre_evidence_*` fields preserve the raw last-step metrics and per-example
loss. It must use the same checkpoint, AIRV views, batch, and evaluation seed
as a co-run zero-weight control.

## Result Ledger

| Stage | Status | Confirmed result |
| --- | --- | --- |
| Dense information-flow audit | complete | four explicit compression/prior targets identified |
| Evidence step-1,000 discovery | complete | feedback improved mean accuracy and selected pass counts at effectively unchanged eval time |
| Evidence step-1,487 same-suite confirmation | complete | best arm +1.0929pp mean and +1 pass@32; pass@1/@2 flat; co-run zero baseline still required |
| Raw grid strength screen | complete | mix 0.5 +4.7113pp mean, -0.362774 loss, pass 0/4/4 versus 0/3/3 |
| Grid phase/amplitude disambiguation | complete | amplitude-only 0.676743/1.840088/pass 1/4/5; normalized phase-only lost to baseline |
| Grid step-1,487 full-strength confirmation | complete, mixed | +0.4968pp mean, -0.083842 loss, pass 5/5/5 versus nominal-endpoint 4/5/7 |
| Grid exponent selection | complete | power 0.25 improves mean/loss at steps 1,000 and 1,487 without reducing any measured pass budget |
| Grid-amplitude safe-batch throughput | complete | batch 512, 502.650 ex/s, 15.07% headroom; dense-parity class |
| Fair summed/role fusion throughput | complete | safe batch 384; 393.755/397.489 ex/s; both about 79% of dense |
| Edit-prior causal controls | implemented and tested | support+copy, observed-only-neutral, and identity-copy-only arms plus query-applicability diagnostics |
| Full safe-batch throughput: promoted combinations | complete | all arms approximately 498-502 ex/s at batch 384; less than 0.73% below dense |
| Batch-88 step-250 quality | complete | live diagnostics promote grid and edit priors; role fusion already loses its summed control |
| Batch-88 step-1,000 quality | complete | grid and edit gains persist; observed transitions drive smooth gain, copy fallback drives pass@32 |
| Batch-384 step-1,000 quality | complete | observed-only edit wins 0.804439/1.200284/pass 13/13/16; both grid-plus-edit combinations are non-additive |
| Batch-384 step-4,000 quality | interrupted, artifacts preserved | dense continuation reached step 3,192, then exhausted the 15,000-epoch stream before target; no step-4,000 result exists |
| Dense local-contrast prior | implemented and locally tested | exact conversion plus true-grid, permuted-grid, and flat-1D parameter-identical modes; included in 85-test focused suite |
| Dense input-shape logit prior | implemented and locally tested | 24/24 suite shape-identity audit; full, EOS-only, and interior-only modes; combined focused suite now 85 tests |
| Spatial/shape GH200 screen | speed complete; quality gated off | local contrast is 14-21% slower than dense; input-shape arms are only 1.3-1.4% slower and merit a separate later screen |
| High-batch self-conditioning replication | partial | step-1,000 EMA complete; 0.125 improves smooth metrics and pass@32; remaining live/4k blocks require rerun |
| Width-1280 long-pretraining resume | **running** | optimizer state restored exactly at step 500,000 toward 1,600,000; batch 128, W&B online, approximately 1.63 steps/s at launch |
| Schema-3 compute-match planner | complete | runtime-fingerprinted synchronized update window minus strictly intermediate recovery saves; target invariant to synthetic save delay |
| Equal-time dense continuations | complete for fusion | dense step 1,274 decisively beats summed fusion; both fusion modes eliminated |
| Disjoint `easy_next24` confirmation | **pending** | contingent on promotion |
| Broad pretraining | **pending** | contingent on isolated and disjoint wins |

Pending cells must not be inferred from the completed inference screens or
throughput benchmarks.

The July 29 queue incident exposed three orchestration defects without
corrupting any completed result: insufficient adaptation epochs for the 4,000
target, recovery pruning of evaluated live milestones, and use of `index` as
an `awk` array-loop variable. The local runners now derive at least 20,000
epochs for a 4,000-step target, preserve milestone training states, and use a
portable gate loop. The focused harness and compute-planner suite passes
`15/15` tests after these corrections. These fixes have not been injected
into or used to interrupt the healthy width-1280 pretraining process.

## Replay and Validation

The inference screen is driven by
[`run_dense_evidence_screen_gh200.sh`](../DenoisingRecursionModels/scripts/run_dense_evidence_screen_gh200.sh).
The grid strength and phase/amplitude diagnostics are driven by
[`run_dense_grid_rope_mix_screen_gh200.sh`](../DenoisingRecursionModels/scripts/run_dense_grid_rope_mix_screen_gh200.sh).
The clean agreement-mask exponent screen is driven by
[`run_dense_grid_agreement_power_screen_gh200.sh`](../DenoisingRecursionModels/scripts/run_dense_grid_agreement_power_screen_gh200.sh).
The architecture screen wrapper is
[`run_dense_prior_architecture_screen.sh`](../DenoisingRecursionModels/scripts/run_dense_prior_architecture_screen.sh).
The parameter-free belief-feedback screen is
[`run_dense_self_conditioning_screen_gh200.sh`](../DenoisingRecursionModels/scripts/run_dense_self_conditioning_screen_gh200.sh).
The throughput-gated spatial/shape screen is defined by
[`run_dense_spatial_shape_screen_gh200.sh`](../DenoisingRecursionModels/scripts/run_dense_spatial_shape_screen_gh200.sh)
and queued by
[`queue_dense_spatial_shape_after_highbatch_gh200.sh`](../DenoisingRecursionModels/scripts/queue_dense_spatial_shape_after_highbatch_gh200.sh).
High-batch self-conditioning replication is sequenced by
[`queue_dense_self_conditioning_after_highbatch_gh200.sh`](../DenoisingRecursionModels/scripts/queue_dense_self_conditioning_after_highbatch_gh200.sh).
The final width-1280 handoff is
[`queue_w1280_resume_after_dense_program_gh200.sh`](../DenoisingRecursionModels/scripts/queue_w1280_resume_after_dense_program_gh200.sh).
Dynamic equal-time planning and continuation are implemented by
[`dense_prior_compute_match.py`](../DenoisingRecursionModels/scripts/dense_prior_compute_match.py)
and
[`run_dense_prior_compute_matched.sh`](../DenoisingRecursionModels/scripts/run_dense_prior_compute_matched.sh).
Focused validation lives in:

- [`test_drm_logit_evidence.py`](../DenoisingRecursionModels/tests/test_drm_logit_evidence.py);
- [`test_dense_grid_rope.py`](../DenoisingRecursionModels/tests/test_dense_grid_rope.py);
- [`test_dense_priors.py`](../DenoisingRecursionModels/tests/test_dense_priors.py);
- [`test_dense_prior_integration.py`](../DenoisingRecursionModels/tests/test_dense_prior_integration.py);
- [`test_dense_prior_metrics.py`](../DenoisingRecursionModels/tests/test_dense_prior_metrics.py);
- and
  [`test_dense_prior_compute_match.py`](../DenoisingRecursionModels/tests/test_dense_prior_compute_match.py).
