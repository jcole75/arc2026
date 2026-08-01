# ClockFiLM Attention-Residual and Predictive-Coding Program

**Working date:** 2026-07-28
**Status:** GH200 throughput, 250/1,000-step small-ARC-1 quality, mechanism,
and equal-time comparisons completed; no candidate promoted
**Primary suite:** `arc1_easy24_aug32`, with
`arc1_easy_next24_aug32` reserved for disjoint confirmation
**Dense source:** width-512, two-cycle support-conditioned DRM step 20,000
**ClockFiLM source for incremental tests:** the exact width-512/c2
ClockFiLM checkpoint selected by the routed-loop program
**Default TTT optimizer:** Muon (`muon_lr=0.002`, auxiliary Adam LR
`0.0001`, EMA `0.999`)
**Broad-pretraining optimizer:** the established Adam-atan2 setup on the same
80/15/5 source pools used by the width-1280 program

## Pre-registered Decision

All three ideas are worth testing, but they do not have equal priority.

1. **ClockFiLM + LoopAttnRes is the lead candidate.** ClockFiLM already has a
   positive matched 1,000-step smooth-metric result. Depth attention gives its
   router direct access to earlier recurrent updates instead of forcing every
   later loop to accept only the current call's update.
2. **Precision-Error ClockFiLM is the higher-risk, higher-novelty candidate.**
   It turns recurrence into explicit prediction, error measurement, and
   precision-gated correction. The main risk is a trivial zero-residual
   predictor or an auxiliary loss that improves latent prediction without
   helping ARC.
3. **Pure LoopAttnRes is an essential control.** It isolates depth-memory
   routing from OptionLoop, ClockFiLM, and predictive losses. It is also the
   closest DRM translation of the published Attention Residuals mechanism.

Do not initially combine attention residuals and predictive coding in one
all-in model. First establish whether either addition beats its matched
parent. The combined model is a contingent follow-up only if both mechanisms
show independent value.

## Completed GH200 Result

The pre-registered ranking did not survive the matched experiment. None of the
three additions should advance to 2,000 steps, disjoint confirmation, or broad
pretraining in its present form. Precision-Error ClockFiLM had the lowest
parent-relative overhead and the best 250-step smooth-metric signal, but that
signal reversed by step 1,000. Pure LoopAttnRes produced an initially
interesting pass curve, but it lost decisively once the faster dense parent
received equal training time.

### Exact throughput sweep

The GH200 sweep used 10 warm-up and 25 measured Muon updates per point. The
entries below are measured examples/second; `*` marks the selected point under
the pre-registered rule of being within 3% of peak while retaining at least
10% memory headroom.

| Arm | Examples/s by batch | Selected batch | Headroom | Parent speed at the same batch | First OOM |
| --- | --- | ---: | ---: | ---: | ---: |
| dense | `128:490.638`, `192:496.887`, `256:499.961`, `320:501.927`, `384:502.330`, `448:502.988`, `512:504.115*` | 512 | 15.07% | control | none through 512 |
| pure LoopAttnRes | `128:331.822`, `192:340.091`, `256:343.759`, `320:345.817`, `384:346.917*` | 384 | 12.39% | 69.06% of dense | 448 |
| ClockFiLM | `128:258.930`, `192:277.066`, `256:288.690`, `320:293.692`, `384:298.485*`, `448:301.024` | 384 | 12.19% | control | 512 |
| ClockFiLM + LoopAttnRes | `128:207.338`, `192:219.842`, `256:227.238*`, `320:231.738` | 256 | 24.76% | 78.71% of ClockFiLM | 384 |
| Precision-Error ClockFiLM | `128:229.008`, `192:247.411`, `256:256.653`, `320:261.004*`, `384:263.988` | 320 | 19.80% | 88.87% of ClockFiLM | 448 |

ClockFiLM batch 448 had only 0.94% headroom, conditioned LoopAttnRes batch 320
had 7.42%, and predictive batch 384 had 3.21%, so those higher-throughput
points were not safe selections. Predictive coding was the only addition to
clear the 80% same-batch parent-speed gate. Conditioned LoopAttnRes narrowly
missed it, and pure LoopAttnRes was substantially too slow.

### Batch-88 small-ARC-1 quality

All quality arms then used the requested smaller
`data/arc1_easy24_aug32` set, batch 88, seed 0, Muon LR `0.002`, auxiliary
Adam LR `0.0001`, EMA `0.999`, identical example order, and AIRV batch 256.
The step-1,000 time is cumulative across the exact 0-to-250 and
250-to-1,000 resumed stages. Pass entries are pass@1/pass@2/pass@32 over the
24 tasks.

| Arm | Step | Cumulative train seconds | Mean cell accuracy | LM loss | Pass@1/2/32 |
| --- | ---: | ---: | ---: | ---: | --- |
| dense | 250 | 47.393 | 21.0900% | 5.058118 | 0/24, 0/24, 0/24 |
| pure LoopAttnRes | 250 | 70.378 | 20.2404% | 5.116034 | 0/24, 0/24, 0/24 |
| ClockFiLM | 250 | 96.822 | 8.5658% | 7.626628 | 0/24, 0/24, 0/24 |
| ClockFiLM + LoopAttnRes | 250 | 119.339 | 9.1251% | 7.639335 | 0/24, 0/24, 0/24 |
| Precision-Error ClockFiLM | 250 | 108.532 | 9.3259% | 7.457247 | 0/24, 0/24, 0/24 |
| dense | 1,000 | 187.063 | 63.1217% | 2.211881 | 0/24, 3/24, 3/24 |
| pure LoopAttnRes | 1,000 | 278.225 | 58.4297% | 2.567502 | 2/24, 2/24, 5/24 |
| ClockFiLM | 1,000 | 381.158 | 23.6327% | 6.207923 | 0/24, 0/24, 0/24 |
| ClockFiLM + LoopAttnRes | 1,000 | 477.889 | 19.5252% | 6.535140 | 0/24, 0/24, 0/24 |
| Precision-Error ClockFiLM | 1,000 | 430.919 | 17.1225% | 6.928909 | 0/24, 0/24, 0/24 |

At 250 steps predictive coding was the only addition that improved both
smooth metrics over its parent: `+0.7601` accuracy points and `-0.169381`
loss. The conditioned attention arm improved accuracy by `0.5593` points but
regressed loss by `0.012706`. By 1,000 steps both effects had reversed:
predictive coding trailed ClockFiLM by `6.5102` accuracy points and `0.720986`
loss, while conditioned attention trailed by `4.1075` points and `0.327217`
loss. Pure attention trailed dense by `4.6920` points and `0.355621` loss at
equal steps.

### Mechanism diagnostics

The result is not explained by dead zero-start branches. The new pathways
learned nonzero behavior, but that behavior did not improve the task.

| Arm | Step | Diagnostic |
| --- | ---: | --- |
| pure LoopAttnRes | 250 | correction RMS `0.001329`; mean absolute gate `0.001904`; effective sources `5.9999` |
| pure LoopAttnRes | 1,000 | correction RMS `0.008662`; mean absolute gate `0.012960`; effective sources `5.9912` |
| ClockFiLM + LoopAttnRes | 250 | correction RMS `0.520860`; mean absolute gate `0.083453`; effective sources `5.9088` |
| ClockFiLM + LoopAttnRes | 1,000 | correction RMS `0.385042`; mean absolute gate `0.081374`; effective sources `5.3668` |
| Precision-Error ClockFiLM | 250 | correction/context RMS `0.105703`/`0.064811`; error RMS `0.847536`; NLL `0.348873`; mean precision `2.272855` |
| Precision-Error ClockFiLM | 1,000 | correction/context RMS `0.442483`/`0.192237`; error RMS `0.852802`; NLL `0.808139`; mean precision `4.780178` (range `1.323785`-`5.848959`) |

Pure attention remained almost uniform over roughly six effective sources.
Conditioned attention became somewhat more selective and had a material gate,
yet still hurt quality. Predictive corrections and precision grew strongly
while prediction error did not fall and NLL worsened, matching the
pre-registered “latent mechanism moves but task quality regresses” stop case.

### Equal-time comparison

Equal steps favored the slower additions, so each faster parent was resumed
from its exact step-1,000 optimizer/EMA/RNG/dataloader state to the nearest
whole step matching its candidate's measured cumulative training time. All
extensions stayed on `arc1_easy24_aug32` at batch 88.

| Comparison | Candidate time | Parent target and actual time | Time mismatch | Accuracy, candidate vs parent | Loss, candidate vs parent | Pass@1/2/32, candidate vs parent |
| --- | ---: | --- | ---: | --- | --- | --- |
| pure LoopAttnRes vs dense | 278.225s | dense step 1,487, 281.299s | +3.075s, 1.11% | 58.4297% vs 71.3972% | 2.567502 vs 1.677277 | 2/2/5 vs 4/5/6 of 24 |
| ClockFiLM + LoopAttnRes vs ClockFiLM | 477.889s | ClockFiLM step 1,254, 481.518s | +3.629s, 0.76% | 19.5252% vs 49.9166% | 6.535140 vs 4.047716 | 0/0/0 vs 0/0/0 of 24 |
| Precision-Error ClockFiLM vs ClockFiLM | 430.919s | ClockFiLM step 1,131, 436.524s | +5.604s, 1.30% | 17.1225% vs 41.1456% | 6.928909 vs 4.718056 | 0/0/0 vs 0/0/0 of 24 |

The pure arm's equal-step `2/24`, `2/24`, `5/24` pass curve was misleading:
with equal time, dense reached `4/24`, `5/24`, `6/24` and was also better by
`12.9675` accuracy points and `0.890225` loss. The two ClockFiLM additions
lost by even larger smooth-metric margins. Therefore no arm meets the
promotion rule, and the combined predictive-attention model is not justified
from this lineage.

### Authoritative artifacts and replay

The immutable GH200 artifact root is
`/lambda/nfs/east-3/arc2026-drm/runs/clockfilm_memory_architecture_screen_20260728`.
Within it:

- throughput: `speed/gh200_v1/summary.tsv` and `protocol.json`;
- batch-88 small-ARC-1 mechanics:
  `mechanics/arc1easy24_b88_seed0_memory_v1/summary.tsv`,
  `summary.json`, and `protocol.json`; and
- equal-time results:
  `compute_matched/arc1easy24_b88_seed0_memory_v1_b88_v1/summary.tsv`,
  `summary.json`, and `protocol.json`.

The reusable planner/validator is
[`scripts/clockfilm_memory_compute_match.py`](../DenoisingRecursionModels/scripts/clockfilm_memory_compute_match.py);
the immutable extension/evaluation runner is
[`scripts/run_clockfilm_memory_compute_matched.sh`](../DenoisingRecursionModels/scripts/run_clockfilm_memory_compute_matched.sh);
and their focused regression coverage is
[`tests/test_clockfilm_memory_compute_match.py`](../DenoisingRecursionModels/tests/test_clockfilm_memory_compute_match.py).

## Motivation

The recurrent DRM applies the same transformer block nine times per model
forward under the current width-512/c2 schedule. A standard recurrent update
always commits the newest change. This is a poor fit for ARC when an earlier
localization, symmetry, or support-match update would be more useful than the
current transformation or repair update.

[Attention Residuals](https://arxiv.org/abs/2603.15031) replaces fixed
residual accumulation with attention over earlier sub-layer outputs using a
learned pseudo-query. Its official implementation is available in the
[MoonshotAI repository](https://github.com/MoonshotAI/Attention-Residuals).
The DRM adaptation routes over recurrent-call depth rather than ordinary
transformer-layer depth. The initial implementation uses a zero-initialized
replacement gate around the existing recurrent update so dense or ClockFiLM
checkpoint conversion remains exact.

Two follow-ups sharpen the implementation choice:

- [Low-Rank Attention Residuals](https://arxiv.org/abs/2607.09694) separates
  full-dimensional residual values from small routing keys. Its projected
  rank-32 result motivates the conditioned ClockFiLM hybrid.
- [Delta Attention Residuals](https://arxiv.org/abs/2605.18855) reports that
  cumulative states can be redundant and that routing raw per-layer changes
  can produce more selective depth attention. The implemented primary arms
  therefore route raw recurrent-call deltas rather than cumulative states.

Predictive coding supplies a complementary view of recurrence. PredNet
performs repeated prediction and error correction rather than treating every
recurrent state as an undifferentiated hidden update
([paper](https://arxiv.org/abs/1605.08104)). Precision-weighted predictive
coding interprets learned precision as the strength assigned to different
prediction errors
([paper](https://arxiv.org/abs/2111.06942)). DRM already has repeated latent
updates, support context, and denoising clocks, so it can test a compact
prediction-error loop without replacing the training algorithm with a full
biological predictive-coding procedure.

These papers motivate mechanisms, not an ARC result. Promotion depends only
on matched experiments below.

## Common Integration Contract

There are currently nine recurrent sites per model forward. Let \(h_r\) be the
state arriving at site \(r\), \(\tilde h_r\) the state after an optional
predictive correction, and \(y_r\) the state after the shared recurrent block
and optional ClockFiLM OptionLoop controller. LoopAttnRes records the raw
post-controller update

\[
d_r=y_r-\tilde h_r
\]

and returns the attention-corrected state \(s_r\). That state becomes the
input to the next recurrent site.

The initial modules obey the following requirements:

- memory resets at the start of every model forward;
- the attention source set contains the input-embedding anchor, every eligible
  prior raw recurrent delta, and the current raw delta;
- only grid tokens are changed; support/task-prefix tokens remain exact;
- deltas produced by no-gradient warm-up calls have no retained graph, while
  the configured gradient window retains the graph needed for learning;
- full per-cell histories are not emitted in ordinary outputs;
- diagnostics are reduced to scalar summaries before leaving the core;
- the attention gate, predictive correction output, and predictive
  error-context output are initialized to exactly zero;
- evaluation is deterministic and consumes no remasking RNG; and
- disabling the module produces the pre-existing model without parameter,
  loss, route, or timing changes.

The first implementation deliberately does not carry memory across the 16
outer denoising calls. Cross-denoising memory is a separate experiment because
it changes candidate carry state, evaluation memory, and checkpoint semantics.

## Architecture A: LoopAttnRes-DRM

This is the faithful, low-confound control. Attention is applied after the
recurrent block and any controller. At site \(r\), each grid cell routes over
the input-embedding anchor \(a_i\), all earlier raw post-controller recurrent
deltas, and the current raw delta:

\[
\begin{aligned}
\mathcal V_{r,i}
  &= [a_i,d_{0,i},\ldots,d_{r,i}],\\
\alpha_{r,j,i}
  &= \operatorname{softmax}_{j\in\mathcal V_r}
     \left(q_{\operatorname{slot}(r)}^\top
       \operatorname{RMSNorm}(v_{j,i})/\sqrt{D_k}\right),\\
m_{r,i}
  &= \sum_j\alpha_{r,j,i}v_{j,i},\\
s_{r,i}
  &= y_{r,i}
     +\tanh(g_{\operatorname{slot}(r)})
       (m_{r,i}-d_{r,i}).
\end{aligned}
\]

Here \(i\) is a grid cell. Keys and values use the full hidden width, and each
query is learned but input independent. The subtraction of the current delta
turns the gated term into a learned replacement of the just-computed update,
not an unscaled addition of another full state. A zero gate makes the module
an exact identity even though the initial zero query gives uniform source
weights.

The history is full rather than truncated because there are only nine
recurrent sites. Query and gate parameters use three slots: first THINK,
second THINK, and WRITE. The same slots are reused across the three H cycles
with
\(\operatorname{slot}(r)=r\bmod 3\). The first six recurrent calls execute
under `no_grad` and the final three form the gradient window, so slot sharing
lets those final calls train the parameters also used in the warm-up cycles.

This is "faithful" with respect to full-history, full-key, static-query depth
routing. Routing raw deltas, retaining an embedding anchor and current-delta
source, and using a zero-start replacement gate adapt the published mechanism
to safe continuation from an existing DRM checkpoint.

Initial configuration:

- `loop_attention_residual: true`;
- `loop_attention_key_dim: 0`, meaning full hidden-width keys;
- `loop_attention_conditioned: false`;
- `loop_attention_history_scope: full`; and
- `loop_attention_max_history: 0`, meaning no truncation.

Prepared architecture and evaluation configs:

- `configs/arch/drm_support_w512_c2_loop_attn_residual.yaml`;
- `configs/cfg_local_arc1_easy_support_w512_c2_loop_attn_residual_eval.yaml`;
  and
- `configs/cfg_pretrain_support_idfree_w512_c2_loop_attn_residual_long.yaml`.

The main hypothesis is that selectively reusing earlier loop updates improves
optimization and preserves useful intermediate operations even without a
structured option controller.

## Architecture B: ClockFiLM + LoopAttnRes

This is the primary candidate. It retains the current sticky OptionLoop
controller, four heterogeneous operators, three routed microsteps, task
context, and nine ClockFiLM/controller clocks. It applies depth attention
after the controller and stores the raw post-controller recurrent delta as
the next history source.

Unlike Architecture A, both the query and replacement gate receive an
input-dependent offset:

\[
\begin{aligned}
q_{r}
  &= q_{\operatorname{slot}(r)}
     +U_q\phi(D_q[
       \operatorname{Pool}(\operatorname{RMSNorm}(y_r));
       c_{\mathrm{task}};
       c_{\mathrm{loop}}
     ]),\\
\gamma_r
  &=g_{\operatorname{slot}(r)}
    +U_g\phi(D_q[
       \operatorname{Pool}(\operatorname{RMSNorm}(y_r));
       c_{\mathrm{task}};
       c_{\mathrm{loop}}
     ]),\\
k_{j,i}
  &= W_k\operatorname{RMSNorm}(v_{j,i}),\qquad
     k_{j,i},q_r\in\mathbb{R}^{32},\\
\alpha_{r,j,i}
  &= \operatorname{softmax}_{j\in\mathcal V_r}
     (q_r^\top k_{j,i}/\sqrt{32}),\\
m_{r,i}
  &= \sum_j\alpha_{r,j,i}v_{j,i},\\
s_{r,i}
  &=y_{r,i}+\tanh(\gamma_r)(m_{r,i}-d_{r,i}).
\end{aligned}
\]

The anchor and every raw-delta value remain full width; only their routing
keys are projected to rank 32. This follows the accuracy-oriented projected
low-rank AttnRes result while allowing the support-derived task
representation and the nine-feature loop clock to select different reasoning
updates for different puzzles and phases. The three base query/gate slots are
still shared across H cycles. The conditioned loop clock includes the absolute
call position and therefore distinguishes those cycles.

The execution order is:

1. shared DRM recurrent transformer update;
2. sticky structured OptionLoop microsteps plus ClockFiLM;
3. form the raw post-controller delta relative to the pre-call state;
4. zero-gated loop-attention replacement over anchor, prior deltas, and the
   current delta; and
5. append the unmodified raw current delta to full within-forward history.

This order makes earlier routed computations directly reusable while leaving
the existing OptionLoop/ClockFiLM mechanism intact at conversion.

Initial configuration:

- `loop_attention_residual: true`;
- `loop_attention_key_dim: 32`;
- `loop_attention_conditioned: true`;
- full within-forward history; and
- unchanged ClockFiLM OptionLoop hyperparameters.

Prepared architecture and evaluation configs:

- `configs/arch/drm_support_w512_c2_routed_loop_option_clock_film_attn_residual.yaml`;
- `configs/cfg_local_arc1_easy_support_w512_c2_routed_loop_option_clock_film_attn_residual_eval.yaml`;
  and
- `configs/cfg_pretrain_support_idfree_w512_c2_routed_loop_option_clock_film_attn_residual_long.yaml`.

The main hypothesis is not merely that more residual capacity helps. It is
that the task- and clock-conditioned query learns a useful trajectory such as
"reuse an early localization update during WRITE" or "replace the current
change with a prior repair-compatible update late in denoising."

## Architecture C: Precision-Error ClockFiLM

This candidate keeps the ClockFiLM OptionLoop controller and adds a compact
rank-64 predictor before every recurrent-block call. It asks the normalized
current hidden state to predict the normalized `input_injection` that the
block is about to receive. Both observation tensors are detached from the
base model, while the predictor remains trainable:

\[
\begin{aligned}
z^p_r
  &=\phi(
      D_p\operatorname{sg}[\operatorname{RMSNorm}(h_r)]
      +T_pc_{\mathrm{task}}+C_pc_{\mathrm{loop}}),\\
\hat u_r
  &=\operatorname{sg}[\operatorname{RMSNorm}(h_r)]+U_pz^p_r,\\
e_r
  &=\operatorname{sg}[\operatorname{RMSNorm}(u_r)]-\hat u_r,\\
\log\pi_r
  &=2\tanh(Pz^p_r),\qquad \pi_r=\exp(\log\pi_r),\\
\mathcal L_{\mathrm{pred},r}
  &=\tfrac12\operatorname{mean}
    [\pi_r e_r^2-\log\pi_r].
\end{aligned}
\]

Here \(u_r\) is `input_injection`, not the next recurrent state. Log precision
is bounded to \([-2,2]\). The initial zero predictor output makes
\(\hat u_r=\operatorname{RMSNorm}(h_r)\), while precision starts at one.
Thus the predictor has a defined zero-residual baseline and a nonzero
auxiliary objective even on the first call.

The precision-weighted innovation
\(w_r=\sqrt{\pi_r}\,e_r\) drives a separate corrector:

\[
\begin{aligned}
z^c_r
  &=\phi(D_c\operatorname{sg}[
       \operatorname{ReLU}(w_r);
       \operatorname{ReLU}(-w_r)]
       +T_cc_{\mathrm{task}}+C_cc_{\mathrm{loop}}),\\
c_r
  &=U_c\operatorname{DepthwiseConv}_{3\times3}(z^c_r),\\
\tilde h_r
  &=h_r+c_r.
\end{aligned}
\]

The signed prediction error is detached before the corrector, so task-loss
gradients through \(c_r\) do not train the predictor or precision head. The
rank-64 spatial corrector has a structured depthwise 3x3 stencil, and
\(U_c\) is zero initialized.

Pooled detached \(w_r\), pooled detached \(|w_r|\), task context, and the loop
clock also pass through a zero-output context network. Its result is added to
the controller's normalized pooled-state feature. This lets the existing
structured roles respond to surprise without altering initial controller
logits or route decisions. Execution is therefore:

1. predict normalized `input_injection` from normalized current hidden;
2. estimate precision and the prediction NLL;
3. add a zero-start spatial correction to the hidden state;
4. run the shared recurrent block on the corrected hidden plus the unchanged
   `input_injection`; and
5. add the zero-start error context to the controller feature before routing
   and ClockFiLM.

The prediction NLL weight is `0.01`. The predictor and precision head learn
from that NLL; the corrector and error-context network learn through the ARC
task objective.

Initial configuration:

- `predictive_coding_residual: true`;
- `predictive_coding_rank: 64`;
- `predictive_coding_aux_weight: 0.01`; and
- `predictive_coding_error_context: true`.

Prepared architecture and evaluation configs:

- `configs/arch/drm_support_w512_c2_routed_loop_option_clock_film_predictive_coding.yaml`;
- `configs/cfg_local_arc1_easy_support_w512_c2_routed_loop_option_clock_film_predictive_coding_eval.yaml`;
  and
- `configs/cfg_pretrain_support_idfree_w512_c2_routed_loop_option_clock_film_predictive_coding_long.yaml`.

The key falsifiable hypothesis is that the learned predictor beats its
zero-residual baseline
\(\hat u_r=\operatorname{RMSNorm}(h_r)\) and that precision-weighted
corrections improve the task loss. A small prediction loss by itself is not
evidence of a better ARC model.

## Deferred Architecture D: History and Source Ablations

Raw delta routing is already part of R1 and R3; it is not a deferred feature.
This choice directly follows Delta Attention Residuals. If the primary arms
remain uniform, overuse the anchor/current delta, or collapse to one old call,
change one source property at a time:

- `history_scope: mode`, separating THINK and WRITE histories;
- `max_history: 3` or `6`, bounding the prior-delta window;
- learned null-source versus embedding-anchor control;
- anchor removal; and
- cumulative post-controller states as a negative/control comparison against
  the raw-delta primary.

Keep the query type, key rank, parent checkpoint, optimizer, and example
stream fixed in each ablation. Do not call cumulative-state routing a Delta
AttnRes experiment.

## Deferred Architecture E: Predictive ClockAttnRes

Build the all-in model only if:

- ClockFiLM + LoopAttnRes beats ClockFiLM on a matched smooth metric without a
  material regression on the other;
- Precision-Error ClockFiLM independently beats ClockFiLM; and
- their gains are not explained solely by extra optimizer steps, examples, or
  a favorable AIRV seed.

In the combined model, prediction error may condition the depth-attention
query, but the attention values and predictive correction must remain
separate so their norms and gradients can be audited.

## Checkpoint Compatibility

Checkpoint conversion is part of the experiment, not an incidental loader
convenience.

### Dense to LoopAttnRes

Load every dense tensor unchanged. Initialize only the missing
`loop_attention_residual` tensors from the target model. Because all three
replacement gates start at zero, the converted model must produce
bit-identical states and logits for the same batch in deterministic
evaluation.

### ClockFiLM to hybrid models

Load every existing ClockFiLM, controller, operator, support encoder,
recurrent block, and output-head tensor unchanged. Initialize only the new
attention-residual or predictive-coding tensors. Existing router logits,
selected options, ClockFiLM outputs, and model logits must be exact before
training. For the predictive arm this depends on both the corrector output and
the additive controller error-context output starting at zero.

### Strictness and optimizer state

- If no keys from a new module exist, target initialization may add the whole
  module.
- If only some keys exist, fail strict loading rather than silently replacing
  a partially trained module.
- Width, cycle count, support-prefix layout, and controller configuration must
  match.
- Model-function compatibility does not imply optimizer-state compatibility.
  The prepared continuation configs explicitly set
  `resume_checkpoint_state: false`: they load source weights but intentionally
  ignore the source step and optimizer payload, create fresh optimizers, and
  start a step-zero schedule. Every matched dense or ClockFiLM parent control
  must also set `resume_checkpoint_state: false`. Never compare one of these
  treatments with a parent that resumed the source optimizer.
- After a fresh matched stage has started, continuation from its own 250- or
  1,000-step checkpoint should resume that arm's optimizer/EMA/RNG state
  exactly; do not reset again at internal milestones.
- Record model, EMA, optimizer, source-tree, composed-config, and dataset-tree
  hashes for every promoted run.

Required conversion tests:

1. dense to pure LoopAttnRes exact logits;
2. dense to ClockFiLM + LoopAttnRes exact logits;
3. trained ClockFiLM to ClockFiLM + LoopAttnRes exact logits and routes;
4. trained ClockFiLM to Precision-Error ClockFiLM exact logits and routes;
5. strict failure for partial new-module keys; and
6. attention gates move on the first useful task-loss update and query/key
   parameters subsequently receive gradient; and
7. predictor/precision, corrector, and error-context paths all receive their
   intended losses without cross-path gradient leakage.

## Primary Factorial

All short quality arms use the same width-512/c2 dense step-20,000 source,
seed, example order, TTT batch 88, AIRV batch 256, and checkpoint schedule.
Every new path starts at zero contribution.

| Arm | Depth memory | ClockFiLM OptionLoop | Predictive error | Purpose |
| --- | --- | --- | --- | --- |
| R0 | none | no | no | matched dense continuation |
| R1 | full-key static-query raw-delta AttnRes | no | no | pure depth-memory effect |
| R2 | none | yes | no | matched ClockFiLM parent |
| R3 | projected-r32 conditioned raw-delta AttnRes | yes | no | lead hybrid |
| R4 | none | yes | rank-64 precision/error | predictive-coding effect |

The important paired contrasts are R1-R0, R3-R2, and R4-R2. R3 or R4 must not
claim a gain merely because it beats dense while failing to beat its
ClockFiLM parent.

A second incremental screen starts from the same trained ClockFiLM checkpoint:

| Arm | Conversion | Purpose |
| --- | --- | --- |
| I0 | unchanged ClockFiLM continuation | parent control |
| I1 | add zero-start conditioned LoopAttnRes | memory added to a learned router |
| I2 | add zero-start precision/error loop | error correction added to a learned router |

This incremental screen is especially important because a freshly converted
ClockFiLM controller starts near its parent function, whereas a trained
ClockFiLM source already contains useful clock modulation and routing.

## Stage 0: Local Correctness

Run before any timing or quality comparison:

- focused unit tests for history reset, anchor/prior/current-delta source
  ordering, zero-gate identity, three-slot reuse, prefix preservation, padding
  behavior, static versus conditioned queries, full-width versus rank-32
  keys, and rank-64 predictive corrections;
- exact dense and ClockFiLM conversion tests;
- CPU float32 and local CUDA forward/backward;
- train and evaluation repeatability with fixed RNG;
- finite gradients for new tensors;
- no prediction auxiliary from calls outside the gradient-enabled window;
- no retained full-history tensor in ordinary output dictionaries; and
- checkpoint save/reload after at least one optimizer update.

The zero attention gate initially blocks task-loss gradients to attention
query/key parameters. This is expected on the first update. At least one gate
must move first, followed by nonzero query/key gradients in a multi-step
smoke. The conditioned gate-output rows should likewise move before their
upstream conditioning projection.

The predictive NLL should move the predictor-output and precision heads
immediately. The zero corrector-output and error-context-output matrices
should move from the ARC task loss, followed by their upstream features on
later steps. The detached innovation must prevent the ARC task loss from
training the predictor or precision head through the corrector.

## Stage 1: Local RTX 3090 Mechanics

Use `arc1_easy24_aug32` and the exact step-20,000 source. Run a five-step
forward/backward smoke for every arm, then a 25-step timed screen after warmup.
Test eager execution first because recurrent history and routed control flow
may not compile cleanly.

Candidate TTT batches:

- pure LoopAttnRes: 64, 72, 80, 88, and 96;
- ClockFiLM parent and both hybrids: 48, 56, 64, 72, 80, and 88; and
- stop increasing immediately after OOM, then retest the largest safe batch
  in a fresh process.

For each batch report median and p90 step time, examples/second, peak allocated
and reserved memory, and final memory headroom. Select the largest batch
within 3% of peak examples/second that leaves at least 10% memory headroom.
Retain batch 88 for the matched quality pilot if it fits every arm; otherwise
use the largest common safe batch and rerun the parent baselines at that batch.

Run both:

- AdamW at `1e-4` as a short optimizer-path control; and
- Muon at hidden LR `0.002` with auxiliary Adam LR `0.0001`.

Muon is the primary quality optimizer unless it shows an implementation
failure or a clear short-run loss regression against AdamW. The optimizer
comparison is not multiplied across every long arm.

Local mechanics gates:

1. no NaN/Inf in outputs, losses, gradients, or optimizer state;
2. exact conversion before the first update;
3. all expected new tensors move by step five;
4. no unbounded history growth between model forwards;
5. at least 80% of the matched parent's examples/second; and
6. at least 10% memory headroom at the selected batch.

An arm missing the speed gate may still receive one profiling pass if its
quality signal is unusually strong, but it is not eligible for broad
pretraining until the bottleneck is understood.

## Validation Completed Before GH200 Takeover

The implementation passed the full local unit/integration suite and a focused
copy of the relevant suite in the isolated GH200 source tree. Checkpoint
conversion was also exercised against the actual dense step-20,000 and
ClockFiLM step-50,000 files, with strict loading and no changed source tensor.
For an identical synthetic batch, converted logits are bit exact to their
respective source model.

A real RTX 3090 CUDA run then exercised all five arms with both the production
Muon split (`0.002` hidden-matrix LR and `0.0001` auxiliary Adam LR) and the
AdamW control path. One reproducibility issue was found during this smoke:
random initialization of a zero-output optional module could advance CUDA RNG
even though it preserved the model function, causing later stochastic
augmentations to differ between arms. Optional-module construction now forks
and restores CPU/device RNG, and this is covered by an integration test.

After that fix, the first Muon update is exactly matched within each source
block:

- dense and pure LoopAttnRes both report loss `0.471711` and mean accuracy
  `0.782143`;
- ClockFiLM, ClockFiLM+AttnRes, and ClockFiLM+PC all report loss `0.284014`
  and mean accuracy `0.870238`.

The five-update, batch-8 eager CUDA smoke is deliberately too short and too
small-batch to select an architecture. Its throughput column is a cold-start
whole-loop average, not the later warmup-excluded measurement, but it
establishes executable optimizer and mechanism paths:

| arm | examples/s | peak allocated GiB | source-relative throughput |
| --- | ---: | ---: | ---: |
| dense | 37.39 | 1.32 | control |
| pure LoopAttnRes | 30.96 | 1.77 | 82.8% of dense |
| ClockFiLM | 11.75 | 1.89 | control |
| ClockFiLM+AttnRes | 11.02 | 2.36 | 93.8% of ClockFiLM |
| ClockFiLM+PC | 8.66 | 2.06 | 73.7% of ClockFiLM |

By update five, pure and conditioned attention gates, queries, and corrections
were nonzero. The conditioned hybrid's mean absolute gate was `0.01375` and
correction RMS was `0.04709`. The PC arm had finite auxiliary NLL, mean
precision `0.9866`, correction RMS `0.00495`, and error-context RMS `0.00237`.
All three additions also completed five AdamW updates without NaN/Inf. These
are mechanics observations only; the GH200 batch sweep and matched
250/1,000-step evaluation remain authoritative for speed and quality.

## GH200 Queue Safety

The candidate program must not claim the GH200 merely because the
width-1280 continuation reaches step 500,000.

The durable `w1280_step50k_hard10_20260728` worker is queued to claim the GPU
after width-1280 step 500,000 and run the retained width-1280 step-50,000
ARC-1.5 hard10 zero-shot, TTT, and AIRV comparison. The candidate experiment
runner must wait for that evaluation's authoritative completion marker and
verify that its process has exited.

Before takeover:

1. verify the width-1280 continuation has a valid step-500,000 model,
   optimizer, EMA, and completion marker;
2. inspect the queued hard10 worker, its log, and
   `/lambda/nfs/east-3/arc2026-drm/runs/w1280_step50k_arc15_hard10_20260728/`;
3. if hard10 is active, wait; do not launch a competing process;
4. if hard10 failed, recover or rerun it before the architecture screen unless
   the user explicitly reprioritizes;
5. verify no Python process holds the GPU and check `nvidia-smi`; and
6. create a new durable tmux session and immutable protocol manifest for this
   program.

Do not automatically kill or replace either width-1280 worker. A wait loop
must test explicit completion markers and process ownership, not only low GPU
utilization.

The prepared handoff is
`scripts/queue_clockfilm_memory_speed_after_hard10_gh200.sh`. It may run only
inside its own durable tmux session and only after an explicit queue
acknowledgement. At queue creation it verifies that the protected tmux pane
actually owns `run_w1280_step50k_arc15_hard10_gh200.sh`. After that pane exits,
it requires the exact 4,994-update finetune report, the `step_4994` checkpoint,
and finite final AIRV metrics before delegating to
`run_clockfilm_memory_screen_gh200.sh`. That second script rechecks all tmux,
DRM-process, GPU-process, source-hash, and width-1280 readiness gates and
refuses rather than retrying if anything unexpected exists.

Only the `speed` phase is queued. The 250-step mechanics phase is intentionally
not queued until the measured throughput/memory table identifies a common
batch; otherwise the default batch would silently turn a matched comparison
into a guessed one.

## Stage 2: GH200 Throughput and Memory Sweep

Run production-shaped forward/backward with checkpoint saving disabled inside
the timed interval. The prepared runner performs 10 warm-up updates followed
by exactly 25 measured updates. It synchronizes at both aggregate boundaries,
includes dataloader wait and EMA in aggregate examples/second, and records
asynchronous CUDA-event median/p90 for `train_batch + EMA` separately. W&B,
periodic checkpoints, and step logging are outside the measured interval.
Profile eager first and compiled mode separately only if compilation succeeds
without graph breaks that change semantics.

### TTT sweep

The first-pass common ascending bracket is 128, 192, 256, 320, 384, 448, and
512 for all five arms. Each arm runs in fresh processes and stops testing
larger batches after its first CUDA OOM. The intentionally broad common grid
makes parent-relative throughput and the largest common-safe batch directly
comparable; the low points also protect the heavier hybrids from producing no
measurement at all.

The historical ClockFiLM optimum was batch 384 at 246.47 examples/second with
83.31 GiB reserved. This is a reference, not an assumed optimum for the new
modules. The summary reports peak allocated/reserved memory plus headroom GiB
and fraction. Select the largest batch within 3% of measured peak throughput
with at least 10% of the device free.

### AIRV sweep

Use 198, 264, 396, and 792 views, which align with the 792-view
`arc1_easy24_aug32` suite. Report views/second and end-to-end task latency.
Keep AIRV batch 256 only for historical quality comparability; use the new
headroom-qualified winner for throughput-oriented runs.

### Broad-pretraining sweep

Using Adam-atan2 and the exact 80/15/5 pools, test batches 96, 128, 160, 192,
and 256, stopping after OOM and retesting safe candidates in fresh processes.
Measure at least 50 steady-state updates after dataloader warm-up. Report:

- optimizer steps/second and examples/second;
- tokens/cells processed per second;
- peak allocated/reserved memory;
- dataloader wait fraction;
- forward, backward, and optimizer timing where available; and
- throughput relative to the unchanged parent at its own and the common
  batch.

The inherited batch 128 is provisional. Do not use steps/second alone to
select a batch.

## Stage 3: Matched ARC-1 Quality Pilot

Train R0-R4 for 250 updates on `arc1_easy24_aug32`, then evaluate the EMA
checkpoint with the same AIRV seed and candidate order. Surviving arms
continue to 1,000 updates from their exact optimizer/EMA/RNG state.

Fixed protocol:

- seed 0;
- `resume_checkpoint_state: false` for the initial source conversion in every
  treatment and parent control;
- Muon matrix LR `0.002`;
- auxiliary Adam LR `0.0001`;
- EMA `0.999`;
- flat learning rates;
- TTT batch 88 if common-safe;
- AIRV batch 256;
- identical example stream;
- checkpoints at 250, 500, and 1,000; and
- pass@1, pass@2, and pass@32 always reported.

Pass@5 and pass@10 may also be retained, but they do not replace the required
three pass budgets. Because 24 tasks move in coarse increments and AIRV
candidate streams are stochastic, LM loss and mean cell accuracy are the
primary early promotion signals. Pass@1, pass@2, and pass@32 remain required
outcomes and become increasingly important during confirmation.

At every checkpoint also run a no-attention-contribution ablation by forcing
all replacement gates to zero without changing the base weights. This tests
whether a trained model actually uses its new loop path rather than merely
benefiting from changed optimization.

## Stage 4: Continuation and Disjoint Confirmation

Promote at most two additions beyond 1,000 updates.

1. Continue the promoted arms and their exact parent controls to 2,000 steps.
2. Evaluate all checkpoints under the identical batch-256 AIRV stream.
3. Repeat the promoted paired comparison on
   `arc1_easy_next24_aug32` with seeds 1 and 2.
4. Report solve identities and pairwise overlap, not only aggregate counts.
5. Run a fixed-source/forced-history diagnostic:
   - current raw delta only, which is the attention identity;
   - embedding anchor only;
   - most recent prior raw delta only;
   - oldest prior raw delta only;
   - uniform anchor/prior/current-delta mixture;
   - learned attention; and
   - hidden-label per-candidate oracle for analysis only.
6. For predictive coding, compare learned precision with constant precision
   and the learned predictor with its zero-residual
   \(\hat u_r=\operatorname{RMSNorm}(h_r)\) baseline.

The fixed-history and hidden-label oracle runs are diagnostics, not deployable
accuracy results.

## Stage 5: Matched Broad Continuation

Only the best confirmed candidate receives a longer GH200 continuation.

Run two comparisons:

### Example-matched primary

Process the same number of source examples in the candidate and its unchanged
parent, with the same 80/15/5 mixture, sampler seed, and validation schedule.
If throughput-optimal batches differ, scale the update count and LR schedule
by examples rather than pretending equal steps are equal exposure.

Both arms load their common source with `resume_checkpoint_state: false` and
start fresh optimizers and a step-zero schedule. This is required because the
new architecture parameters do not exist in the source optimizer payload.

The default reference budget is 6.4 million examples, matching 50,000 updates
at batch 128. If the experiment instead starts from an existing ClockFiLM
step-50,000 checkpoint, both parent and treatment must start from that exact
checkpoint and process the same additional examples.

### Wall-clock-matched secondary

Give parent and candidate the same approximately eight-hour GH200 budget at
their own throughput-optimal batches. This measures deployable benefit per
unit compute. It must be reported separately from the example-matched result.

Do not compare one arm by examples and another by elapsed time. Record both
curves as validation loss/cell accuracy versus examples and versus wall-clock.

Queue the same TTT/AIRV protocol behind each broad checkpoint. Never evaluate
only the selected candidate while omitting its matched parent.

## Metrics

### Core quality

- train and validation LM loss;
- mean cell accuracy;
- pass@1, pass@2, and pass@32;
- pass@5/pass@10 when already produced;
- solve identities and pairwise solve overlap;
- calibration/confidence if retained by the evaluator; and
- quality versus examples, active FLOPs, and wall-clock.

### Performance

- examples/second for TTT;
- views/second and end-to-end task latency for AIRV;
- steps/second and examples/second for broad pretraining;
- peak allocated and reserved memory;
- GPU utilization and dataloader wait; and
- parent-relative speed at a common batch and at each arm's optimum.

### Attention-residual diagnostics

- mean normalized source entropy and effective source count by recurrent site;
- maximum attention weight;
- anchor, current-delta, off-diagonal prior-delta, and absolute-call source
  loads;
- expected source age, treating current delta as age zero;
- variation across tasks, cells, THINK/WRITE phase, and outer denoising clock;
- retrieved-delta RMS divided by current-delta RMS;
- signed and absolute replacement-gate values;
- shared-slot query, rank-32 key projection, and conditioning-network gradient
  norms; and
- zero-gate evaluation delta.

Uniform attention is not automatically bad, and concentrated attention is not
automatically good. A learned route matters only if it varies meaningfully or
its removal degrades quality.

### Predictive-coding diagnostics

- prediction auxiliary loss by recurrent site;
- normalized `input_injection` prediction-error RMS and reduction relative to
  the zero-residual predictor;
- precision mean, standard deviation, minimum, maximum, and quantiles;
- correlation of precision with error magnitude and eventual cell error;
- correction RMS divided by state RMS;
- additive controller error-context RMS;
- predictor, precision, correction, and error-context gradient norms;
- learned-precision versus constant-precision evaluation delta; and
- correction-disabled evaluation delta.

### Existing ClockFiLM/controller diagnostics

- option loads, route entropy, and route margin;
- dwell length and option transition matrix;
- ClockFiLM scale/shift RMS;
- fixed-role and hidden-label route-oracle gaps where affordable; and
- whether attention age or predictive error correlates with option choice.

## Promotion Rules

### From mechanics to 250 steps

An arm must:

1. preserve its source function exactly at conversion;
2. pass all unit, reload, and deterministic-evaluation tests;
3. show finite, nonzero learning in every required new path;
4. avoid persistent memory growth;
5. retain at least 80% of its matched parent's peak examples/second; and
6. leave at least 10% GH200 memory headroom at its chosen batch.

### From 250 to 1,000 steps

Stop an arm if it trails its matched parent by more than 5 percentage points
of cell accuracy or 0.30 LM loss without a compensating pass@1/2/32 signal.
Otherwise continue through 1,000 so zero-start pathways have time to activate.

### From 1,000 to 2,000 steps

Promote an addition only if, versus its matched parent:

- cell accuracy improves by at least 1.0 percentage point or LM loss improves
  by at least 0.05;
- the other smooth metric does not regress by more than 0.5 percentage points
  or 0.05 loss;
- pass@1, pass@2, and pass@32 are all reported and show no broad collapse;
- disabling the new path causes a measurable degradation; and
- speed remains within the mechanics gate.

A clear pass@1/pass@2 improvement can break a near-tie in smooth metrics, but
a one-task pass@32 fluctuation on 24 tasks cannot override a substantial loss
or cell-accuracy regression.

### To broad pretraining

Require:

- a positive 2,000-step matched result;
- directionally consistent evidence on the disjoint 24-task set in at least
  two of three total seeds;
- no unexplained attention sink, trivial predictor, or exploding correction;
- acceptable parent-relative throughput; and
- a written immutable protocol before launch.

Only one primary candidate receives the first eight-hour broad-pretraining
slot. On present evidence, the default ordering is ClockFiLM + LoopAttnRes,
then Precision-Error ClockFiLM, then pure LoopAttnRes.

## Stop Rules and Failure Interpretation

Stop or redesign rather than scaling when:

- converted logits or routes differ before training;
- the history survives across independent candidate forwards;
- memory grows with the number of batches rather than bounded recurrent
  depth;
- the new path remains exactly zero after five optimizer steps;
- attention is input-independent in the conditioned arm and removing it has no
  effect;
- the predictor does not beat its zero-residual normalized-hidden forecast by
  step 250;
- precision saturates near zero or one while correction removal has no effect;
- predictive auxiliary loss falls while task loss and cell accuracy regress;
- the candidate misses the 80% parent-speed gate after one focused profiling
  pass; or
- the paired gain disappears on the disjoint set.

Failure modes should guide the next ablation:

- uniform raw-delta attention suggests mode-scoped or bounded history;
- immediate-predecessor collapse suggests a minimum-age mask, anchor/null
  control, or block summaries;
- attention sinks suggest a learned null source before adding more history;
- zero-residual predictor failure suggests stopping this target or separately
  testing prediction of the next raw recurrent delta;
- precision saturation suggests bounded log-precision or a constant-precision
  control; and
- good latent prediction but poor task quality means stop the predictive
  branch rather than increasing its auxiliary weight.

## Required Artifacts

Every completed stage writes:

- exact command and composed YAML;
- git/source-tree and checkpoint hashes;
- dataset-tree hash and task IDs;
- optimizer, LR, batch, seed, EMA, and example count;
- raw timing samples and GPU memory;
- checkpoints plus optimizer/EMA/RNG state;
- evaluator predictions and reports;
- pass@1, pass@2, and pass@32;
- attention, predictive, ClockFiLM, and routing summaries; and
- a concise accepted/rejected decision against the preregistered gate.

Store local and GH200 results under a new dated
`results/clockfilm_attnres_predictive_coding_*` root. Do not overwrite the
existing routed-loop or width-1280 comparison artifacts.

## Original Expected Sequence and Stop Point

1. Let width-1280 reach step 500,000 and verify the checkpoint.
2. Let the already queued width-1280 step-50,000 hard10 evaluation finish.
3. Synchronize the tested source and rerun the focused GH200 correctness smoke.
4. Run TTT, AIRV, and broad-pretraining batch sweeps.
5. Run R0-R4 to 250 steps.
6. Continue mechanics survivors to 1,000 steps.
7. Continue at most two additions and their parents to 2,000 steps.
8. Confirm on `arc1_easy_next24_aug32` with seeds 1 and 2.
9. Select at most one model for example-matched and eight-hour
   wall-clock-matched broad continuation.
10. Queue identical TTT/AIRV evaluation behind both the winner and its parent.

This sequence preserves the outstanding width-1280 control, isolates each new
mechanism, and makes both statistical quality and real compute efficiency
part of the model decision.

The program completed the protected handoff and correctness checks, the TTT
component of step 4, steps 5-6, and the equal-time control requested after the
initial plan. It did not spend time on separate AIRV or broad-pretraining
batch sweeps once the TTT candidates failed. It intentionally stopped before
steps 7-10 because every addition lost to its parent at step 1,000 and again
under equal training time. Spending a 2,000-step, disjoint-set, or
broad-pretraining budget on these unchanged variants would violate the
promotion rules above.
