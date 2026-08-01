# Routed Loop Architecture Program for DRM

**Working date:** 2026-07-27
**Status:** C0-C4 mechanics, matched quality, route-oracle, corrected-RL, and
2,000-step continuation screens complete; ClockFiLM-OptionLoop pretraining
and recovered ARC-2 TTT/AIRV complete, width-1280 continuation active, and
local ARC-1.5 hard10 zero-shot plus 5,000-step transfer evaluation underway
**Primary suite:** `arc1_easy24_aug32`, with `arc1_easy_next24_aug32`
reserved for disjoint confirmation
**Dense source:** width-512, two-cycle support-conditioned DRM step 20,000
**Default optimizer:** Muon (`muon_lr=0.002`, auxiliary Adam LR `0.0001`)

## Objective

Build and compare several genuinely different recurrent architectures for ARC.
Every architecture must be heavy on learned routing and repeated latent
computation, but it must preserve the dense checkpoint exactly at conversion
time. The program deliberately avoids another bank of interchangeable
transformer copies: earlier R2LM and MoLE work showed that balanced load and a
trained router do not help when no expert develops a counterfactual advantage.

The common design is a zero-initialized controller around the existing
support-conditioned DRM recurrent block. The support encoder, decode and
scratch states, outer denoising loop, answer head, and AIRV candidate protocol
remain unchanged. This makes the architectures directly comparable with the
dense and RouteLoop baselines and keeps existing TTT/evaluation tooling valid.

## Historical Routing Audit

The prior R2LM, cooperative-adapter, Local Branch Routing, RouteLoop, and MoLE
work gives a fairly sharp design constraint: balanced use is not evidence of
specialization. Full expert banks learned nontrivial, balanced routers and
sometimes improved LM loss or cell accuracy, but the learned routes did not
produce durable unique solve coverage. The completed MoLE fixed-pair oracle
also found no hidden exact-solve coverage for a better selector to recover.
Repeating that design at greater scale is therefore low value.

Four mechanisms are still worth carrying forward:

1. Zero-start loop-clock IterNorm/FiLM was the one RouteLoop mechanism with a
   replicated disjoint smooth-metric gain, motivating C4.
2. The earlier terminal-loss tournament compared routes from the same latent
   state and RNG stream and trained on sibling-centered, margin-weighted
   targets. It measures whether route identity actually changes the outcome.
3. Local Branch Routing's useful idea was its set-relative sibling critic,
   retained in RouteTree without its token-level rollout tree.
4. Puzzle-coherent assignment and calibrated schedules remain useful controls;
   unconstrained cell routing can fragment a single ARC transformation.

The next selector-learning experiment should be a **rotating single-site
tournament**. Every 32 optimizer steps, select one routed call, hold its
pre-action state and random stream fixed, evaluate the four operator choices,
and train a centered winner/margin target with replay. Adjust frequency to
keep measured overhead near 1%. Report the terminal-loss oracle gap, fraction
of examples with a positive winner margin, winner accuracy, and branch-oracle
recall. Increase the lookahead horizon or start route RL only if this probe
finds a real gap; otherwise the policy would be learning among equivalent
actions.

## Architecture A: OptionLoop-DRM

OptionLoop treats repeated latent updates as temporally extended actions. A
macro router chooses one of four structurally asymmetric roles:

1. **perceive/localize** — pointwise channel update;
2. **relate** — row/column and global-context update;
3. **transform** — spatial convolutional update; and
4. **verify/repair** — state-versus-context critic update.

The selected option persists for multiple microsteps, with a learned
termination probability deciding when another option may take over. The
architecture therefore learns short latent programs rather than independently
rerouting every cell at every layer. A value head estimates the usefulness of
the current option and exposes a route-policy signal for later actor-critic or
group-relative post-training.

Key ablations are one-step routing versus dwell=2, homogeneous versus
structured operators, and hard straight-through versus soft route mixtures.

## Architecture B: PonderRoute-DRM

PonderRoute allocates a bounded number of internal refinement steps to each
example or region. At each microstep, the controller chooses CONTINUE, HALT,
or REOPEN and routes active state through one of the structured operators.
Training always unrolls a fixed maximum number of steps; straight-through
gates and an explicit compute-budget penalty determine which updates are
active. Evaluation is deterministic.

The safe first version uses a fixed total capacity, inspired by
[Mixture-of-Depths](https://arxiv.org/abs/2404.02258), so the maximum graph and
FLOP budget are known in advance. The deeper version uses a PonderNet-style
halting distribution and starts biased toward deeper computation to avoid the
shallow-halting trap. The controller sees both DRM clocks, current mask
fraction, latent change, and task context.

The main measurement is quality versus *real* executed controller updates, not
nominal maximum depth. Report mean depth, depth quantiles, halt/reopen rates,
and speed alongside pass@1/2/32.

## Architecture C: RouteTree-DRM

RouteTree performs bounded latent lookahead. At each internal search step, it
forms several option-conditioned successor states, scores the sibling set with
a shared value critic, and commits one branch (or a straight-through soft
selection during supervised training). Repeating this operation creates a
small route tree without autoregressive token expansion.

This adapts the useful part of the earlier Local Branch Routing work: compare
candidate subtrees relative to their siblings. It avoids LBR's expensive
token-level rollout tree by branching only compact recurrent states. The
policy/value interface is patterned after learned-model planning: the
transition model predicts a useful next latent, the policy proposes routes,
and the critic ranks them. AIRV can optionally retain the best two branches,
but ordinary inference commits one.

Initial screen: branch factor 4, horizon 2, beam 1. Later tests may use beam 2
only if the critic has measurable branch-oracle recall.

## Architecture D: ClockFiLM-OptionLoop

The past RouteLoop work contained one mechanism that replicated on the
disjoint set: zero-initialized loop-conditioned IterNorm/FiLM. The follow-up
OptionLoop variant therefore adds a small shared modulation network over the
normalized pooled latent and the nine controller clocks. At every option
microstep it predicts channel scale and shift for the grid state. The final
projection is zero initialized, so dense conversion remains exact, while the
modulation receives a direct task-loss gradient from the first update.

This is intentionally a narrow fourth architecture rather than a bundle of
changes. It keeps OptionLoop's sticky structured operators, capacity,
microsteps, and auxiliary losses unchanged, isolating whether explicit
loop-clock modulation supplies the missing conditioning. Its configs are
`drm_support_w512_c2_routed_loop_option_clock_film` and
`cfg_local_arc1_easy_support_w512_c2_routed_loop_option_clock_film_eval`.

## Architecture E: Route-Policy Post-Training

The existing mask-aware DRM RL code already samples token values and remasking
positions and trains with group-relative terminal rewards. Extend the action
record with:

- option index;
- continue/terminate/reopen decision;
- dwell duration; and
- value prediction.

Use a terminal ARC verifier reward plus intermediate marginal improvement.
Normalize route advantages within candidates of the same puzzle and couple
equivalent augmented views by their worst-view reward. Train the value head
jointly so inference can spend sequential compute on promising branches
instead of relying only on pass-rate sampling.

The first RL experiment should start only after supervised continuation
creates a nonzero route oracle gap. Otherwise the policy is being asked to
choose among equivalent actions and can learn only calibration noise.

The initial mechanics and supervised-quality screen therefore sets the
policy, value, and entropy loss weights to zero. Its hard decisions use
straight-through gradients from the language-model loss plus balance, router-z,
and compute-budget regularization. A later RL stage must sample route,
termination, and depth actions from their actual categorical policies; an
argmax or exact-capacity assignment must not be treated as a score-function
sample.

That sampled path is implemented behind
`routed_loop_controller_stochastic_policy`. Each optimizer step creates
stateless policy uniforms keyed by seed, optimizer step, and rank with a
dedicated generator, so route exploration does not alter diffusion/remasking
RNG. Route, termination, and depth actions are then true hard categorical
samples with their own log probabilities; evaluation remains deterministic
argmax. Forced dwell steps contribute no option log probability, route credit
is masked when an adaptive update is inactive, and singleton puzzle groups are
excluded from the actor objective. The ready post-training config is
`drm_support_w512_c2_routed_loop_branching_rl`; it should not be promoted
until the supervised model shows a counterfactual route gap.

## Common Engineering Requirements

- Dense conversion must be logit-bit-exact before training.
- Only one new routing family is enabled in the first factorial screen.
- All operator output projections are zero initialized.
- Evaluation routing is deterministic and must not consume the DRM remasking
  RNG stream.
- Optimization auxiliary losses are collected only from gradient-enabled
  recurrent calls; warm-up calls may contribute detached diagnostics.
- Route diagnostics are reduced to scalar metrics before leaving the core.
- Routers must see outer timestep, mask fraction, inner step, THINK/WRITE mode,
  and normalized recurrent-call index.
- Full per-cell routing traces are opt-in; AIRV candidate batches must not
  retain them by default.
- Muon assignment for router/critic matrices is tested explicitly. If policy
  or value heads need auxiliary Adam, exclusion is by name rather than
  accidental tensor rank.

## Preregistered Mechanics Screen

All arms start from the same dense source checkpoint, use seed 0, flat learning
rates, and receive the same example order.

| Arm | Controller | Microsteps | Main routing decision |
| --- | --- | ---: | --- |
| C0 | none | 0 | matched dense continuation |
| C1 | OptionLoop | 3 | sticky role option + termination |
| C2 | PonderRoute | 3 | operator + continue/halt/reopen |
| C3 | RouteTree | 2 | sibling branch policy/value |
| C4 | ClockFiLM-OptionLoop | 3 | sticky option + clock-conditioned FiLM |

C4 is a preregistered follow-up to the primary C0-C3 screen because it was
selected from the historical audit after that screen started. It receives its
own matched dense/OptionLoop comparison and is not spliced retrospectively
into the primary timing table.

Run a production-shaped forward/backward speed sweep first. Candidate batch
sizes are powers of two plus the current width-512 local optimum; keep the
largest batch that is within 3% of peak examples/second and leaves at least
10% memory headroom. Measure compiled and eager execution separately when the
graph supports compilation.

Then train each surviving arm for 250 steps. Gates:

1. no NaNs and finite router/operator/value gradients;
2. at least 80% of dense examples/second for OptionLoop/PonderRoute and at
   least 55% for RouteTree;
3. no expert below 5% load after bootstrap;
4. noncollapsed route entropy;
5. at least one nonzero counterfactual route margin; and
6. competitive mean cell accuracy or validation loss against dense.

Promote all arms meeting mechanics gates to 1,000 steps. Promote the best two
smooth-metric arms to 2,000 steps and run AIRV pass@1/2/32 on the 24-task
suite. A pass-rate difference is descriptive at this stage; loss and mean cell
accuracy are primary promotion signals. Confirm the winner on
`arc1_easy_next24_aug32` with seeds 1 and 2 before a longer 12k run.

## Measured GH200 TTT Mechanics

The first valid eager screen used Muon `0.002`, auxiliary Adam `0.0001`, the
width-512 step-20,000 source, 25 optimizer steps, and no interval checkpoint
inside the timed region. The original controller materialized all four option
successors for every example. Grouped sparse dispatch then made OptionLoop and
PonderRoute execute only the selected heterogeneous operator. RouteTree still
materializes its sibling operator outputs by design, but scores detached
compact summaries without building a duplicate successor-state stack.

| Arm | Recommended batch | Examples/s | Peak reserved GiB | Dense speed |
| --- | ---: | ---: | ---: | ---: |
| dense | 512 | 406.34 | 80.26 | 100.0% |
| OptionLoop | 384 | 261.59 | 80.63 | 64.4% |
| PonderRoute | 384 | 250.95 | 83.66 | 61.8% |
| RouteTree | 320 | 230.46 | 76.89 | 56.7% |

The recommendation is the largest tested batch within 3% of that arm's peak
throughput while retaining at least 10% of the 94.5 GiB device. Batch 448 was
slightly slower for both sparse arms and left less than 2 GiB free. Sparse
dispatch raised peak OptionLoop throughput from 218.92 to 263.22 examples/s
(+20.2%) and PonderRoute from 212.24 to 250.95 (+18.2%). Compact sibling
scoring raised peak RouteTree throughput from 199.26 to 232.91 (+16.9%) while
moving its headroom-qualified batch from 256 to 320. It also exposed the
remaining cost honestly: structured microsteps are still substantial, and
RouteTree pays for explicit counterfactual siblings.

The comparable quality pilots intentionally use batch 88 rather than these
throughput optima, matching the earlier dense/M4 subset protocol. At batch 88,
measured rates are 363.73 dense, 210.19 OptionLoop, 199.95 PonderRoute, and
193.99 RouteTree examples/s.

Local copies of the raw screens are under
`results/routed_loop_architecture_screen_20260727/gh200_summaries/`.

## Measured GH200 AIRV Mechanics

The AIRV screen evaluates the complete 792-view suite (24 tasks times 33 views)
with inference-only eager execution, no prediction retention, and no evaluator
post-processing inside the timed region. Batches 198, 264, 396, and 792 are
exact task-group multiples or the full suite, so a short final batch does not
distort the result. All 16 arm/batch combinations completed successfully.

| Arm | Peak-speed batch | Views/s | Largest batch within 3% | Views/s | Reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 198 | 57.40 | 396 | 56.31 | 11.60 |
| OptionLoop | 396 | 36.20 | 792 | 35.41 | 25.13 |
| PonderRoute | 396 | 34.68 | 792 | 34.14 | 23.06 |
| RouteTree | 396 | 27.93 | 792 | 27.47 | 23.06 |

Batch 396 is the simplest common speed setting: it is the measured peak for
all three routed arms and only 1.9% below dense's peak. Batch 792 is still
within 3% of each routed arm's peak and has ample GH200 memory headroom, but it
is slightly slower. The matched quality pilot keeps evaluation batch 256 to
preserve exact comparability with the earlier dense/M4 runs; use 396 for new
throughput-oriented evaluations.

The immutable local copy, including the protocol manifest and every per-run
report, is
`results/routed_loop_architecture_screen_20260727/gh200_summaries/airv_v2/`.

## Matched GH200 Primary Quality Pilot

The primary C0-C3 screen is complete on the previously used
`arc1_easy24_aug32` 24-task ARC-1 train subset. All arms started from the same
width-512, two-cycle step-20,000 checkpoint and used seed 0, Muon `0.002`,
auxiliary Adam `0.0001`, TTT batch 88, and AIRV batch 256. Checkpoints and
AIRV evaluations were taken at steps 250 and 1,000. At step 250, all four arms
were at 0/24 pass@1, pass@2, and pass@32; dense was also still slightly ahead
on the smooth metrics.

At step 1,000:

| Arm | Cell accuracy | LM loss | pass@1 | pass@2 | pass@32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C0 dense | 55.0308% | 2.821443 | 0/24 | 2/24 | 2/24 |
| C1 OptionLoop | **58.9590%** | **2.600874** | 0/24 | 2/24 | **5/24** |
| C2 PonderRoute | 52.8161% | 3.221797 | 0/24 | 0/24 | 2/24 |
| C3 RouteTree | 51.5806% | 3.176268 | **2/24** | 2/24 | 2/24 |

OptionLoop is the only primary arm promoted. Against its matched dense run it
gains 3.928 percentage points of cell accuracy, lowers LM loss by 0.220569,
and adds three pass@32 solves. RouteTree's 2/24 pass@1 result is retained as a
promising but noisy signal; it does not outweigh its 3.45-point cell-accuracy
deficit, 0.355 loss regression, nearly maximum four-way route entropy, and
small route margin. PonderRoute is not promoted: its smooth metrics regress
and its mean depth is 2.984/3 with only a 0.54% halt rate, so adaptive compute
did not meaningfully activate.

This decision follows the preregistered rule that LM loss and mean cell
accuracy are the primary early signals while still reporting pass@1, pass@2,
and pass@32 explicitly. The next comparable continuation is OptionLoop to
2,000 steps; C4 remains a separate matched architecture pilot rather than
being inserted retrospectively into this table.

### Controller diagnostic scaling caveat

The primary AIRV batch of 256 pads 792 real views to 1,024 batch slots.
Controller diagnostics in this run were reduced against the configured batch
size, inflating raw values by `1024 / 792 = 1.292929`; ARC predictions, cell
accuracy, LM loss, and pass counts are unaffected. The corrected summary
divides scalar diagnostics by this factor and normalizes the four load values
to sum to one:

| Arm | Corrected route entropy | Margin | Mean depth | Halt rate | Corrected option loads |
| --- | ---: | ---: | ---: | ---: | --- |
| OptionLoop | 0.53850 | 0.01204 | 3.000 | 0 | 0.1777 / 0.3193 / 0.3293 / 0.1736 |
| PonderRoute | 1.88381 | 0.02975 | 2.984 | 0.00543 | 0.1908 / 0.1212 / 0.6113 / 0.0768 |
| RouteTree | 1.38580 | 0.00612 | 2.000 | 0 | 0.1349 / 0.3797 / 0.2762 / 0.2093 |

An exact three-batch diagnostic rerun at batch 264 removes padding. It broadly
confirms the interpretation: OptionLoop entropy/margin/depth are
0.54297/0.01019/3.000 with loads
0.1806/0.3691/0.2608/0.1895; PonderRoute still uses mean depth 2.985 with a
0.57% halt rate; and RouteTree entropy is 1.38589, essentially `ln(4)`.
Changing evaluation batching also changes the AIRV stochastic candidate
stream and therefore pass counts, so this batch-264 rerun is for routing
diagnostics only. The batch-256 pass values in the primary table remain the
historically comparable results.

The current auxiliary balance/z accounting can still include route proposals
from forced-dwell or already-halted paths. Those values measure router pressure
rather than exact executed-action frequency until proposal masking is carried
through all auxiliary diagnostics.

### Exact primary protocol

- Source checkpoint SHA-256:
  `ac08ee1195a2e5c2bc58a8afb8adeb2fb78d5d23e5a66e886a6a70ed14ff8155`
  (86,179,639 bytes).
- Dataset tree SHA-256:
  `ae3deaaf1d5445f55837673a6526851f047e4de5bb0922a68e43851d09cc3da2`.
- Runtime source-tree SHA-256:
  `fe2026f4fd91f4e031fc6077a1ecd59920572b1c5206fc2397c20b8797a43229`
  over 282 selected Python, YAML, and routed-loop script files.
- Composed config SHA-256:
  dense `f388cdfcf108040cf014a6997b6d77073651858ae6cb9cddb80ba32ead64a4ec`;
  OptionLoop
  `92db4ef00b8799ca7649b6fc8957200b744553704eb0f0e82937ce1d632c99dd`;
  PonderRoute
  `1c29f8cc14af9cc28765ddd38c1e3637e09a83cb768400982b56fd5d36a2085f`;
  RouteTree
  `029ea156758e59a984173e56d35122820dfbf6a026989bfa1128359d1c310c1b`.

The immutable local result copy, including predictions, reports, both raw and
corrected summaries, and `protocol.json`, is
`results/routed_loop_architecture_screen_20260727/gh200_pilot/arc1easy24_b88_seed0_sparse_v1/`.
The unpadded diagnostic rerun is under
`results/routed_loop_architecture_screen_20260727/gh200_summaries/primary_diag_b264/`.

## OptionLoop 2,000-Step Continuation

The promoted OptionLoop checkpoint was continued from its exact step-1,000
model/optimizer/EMA/RNG state rather than warm-started from an inference
checkpoint. At step 2,000, the historically matched batch-256 AIRV result is:

| Arm | Cell accuracy | LM loss | pass@1 | pass@2 | pass@32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical matched dense 2k | **74.9691%** | **1.580611** | **6/24** | 7/24 | 10/24 |
| OptionLoop 2k | 74.6813% | 1.797463 | 5/24 | 7/24 | 10/24 |

OptionLoop improves substantially over its own 1,000-step result, but its
early smooth-metric lead does not persist against the matched dense
continuation. It ties dense pass@2 and pass@32 while trailing by 0.288
percentage points of cell accuracy, 0.217 loss, and one pass@1 solve. This is
why the architecture claim remains promising rather than settled.

The local checkpoint, prediction, report, and evaluation copy is
`results/routed_loop_architecture_screen_20260727/gh200_continuations/option_critic_seed0_1k_to_2k/`.
The step-2,000 EMA checkpoint SHA-256 is
`eaab5fea0240d1d65b14bf1a91351a8a143f5f974a4fdbd4d0be53a5f3a21755`.

## ClockFiLM-OptionLoop Follow-Up

C4 was screened separately from the primary factorial, exactly as
preregistered. It adds 99,968 parameters and is bit-exact to the dense model
at conversion because the clock-modulation output is zero initialized.

### Speed

| Workload | Recommended batch | Rate | Peak reserved GiB | Relative to OptionLoop |
| --- | ---: | ---: | ---: | ---: |
| TTT forward/backward | 384 | 246.47 examples/s | 83.31 | 94.2% |
| AIRV inference | 396 | 33.70 views/s | 11.61 | 93.1% |

TTT batch 448 is fractionally slower at 246.04 examples/s and leaves only
1.25 GiB free, so batch 384 is the headroom-qualified choice. AIRV batch 792
is also safe but slightly slower at 33.22 views/s. At the matched quality
batch 88, ClockFiLM reaches 190.93 examples/s versus 210.19 for OptionLoop.

### Quality

| Arm, step 1,000 | Cell accuracy | LM loss | pass@1 | pass@2 | pass@32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 55.0308% | 2.821443 | 0/24 | 2/24 | 2/24 |
| OptionLoop | 58.9590% | 2.600874 | 0/24 | 2/24 | **5/24** |
| ClockFiLM-OptionLoop | **61.8869%** | **2.397506** | **1/24** | 2/24 | 4/24 |

ClockFiLM pays a measured 6-9% throughput cost but gains 2.928 percentage
points of cell accuracy and lowers loss by 0.203 versus plain OptionLoop. Its
pass@1 improves by one, pass@2 ties, and pass@32 is one lower. Because smooth
metrics are the preregistered promotion signal and the user explicitly treats
the small-subset pass rate as noisier, C4 is the selected broad-pretraining
candidate.

Artifacts are under
`results/routed_loop_architecture_screen_20260727/gh200_pilot/arc1easy24_b88_seed0_clockfilm_v1/`,
with speed reports under `gh200_summaries/clockfilm_ttt/` and
`gh200_summaries/clockfilm_airv/`.

## Global Forced-Role Oracle

Learned routing and global forced roles 0-3 were evaluated with the same
batch-264, seed-0, 792-view stream. The raw predictions align exactly on
inputs, labels, and puzzle identifiers. The per-view oracle uses hidden labels
and is therefore a diagnostic upper bound, not a deployable policy.

| Arm | Learned view accuracy | Best fixed role | Label oracle | Oracle - learned | Strict winner views |
| --- | ---: | ---: | ---: | ---: | ---: |
| OptionLoop 1k | 58.8733% | 65.7731% (role 2) | 69.8233% | +10.9500 pp | 44.57% |
| RouteTree 1k | 50.9546% | 55.7359% (role 0) | 62.8874% | +11.9328 pp | 52.78% |
| ClockFiLM 1k | 62.0712% | 65.7864% (role 2) | 69.3072% | +7.2360 pp | 39.39% |

For OptionLoop, forcing role 2 also improves aggregate loss from 2.5970 to
2.1433 and pass@1/2/32 from 1/1/4 to 2/3/5 under this oracle seed. The
four-route candidate union produces no additional pass@32 solve beyond the
best fixed route; it is recorded only as a non-budget-matched diagnostic
because it can inspect up to four times as many candidates.

This establishes the missing selector-learning gate: route identity has a
large and frequent counterfactual effect. It also shows that the current
router leaves substantial performance on the table. The next high-value
selector method remains the rotating single-site terminal-loss tournament,
not a larger undifferentiated expert bank.

Complete raw artifacts and analysis are under
`results/routed_loop_architecture_screen_20260727/gh200_oracles/`.

## Sampled Route-Policy Results

The first RouteTree RL configuration completed a real five-step GH200 Muon
smoke at `muon_lr=0.002`. It used stateless categorical route samples rather
than straight-through argmax actions. The policy projection moved from its
zero-initialized conversion state to norm `4.53e-05` with 1,024 nonzero
parameters, and the sibling critic moved to norm `2.03e-05` with 256 nonzero
parameters.

A post-run audit found that this initial smoke paired a summed trajectory log
likelihood with a trajectory-mean/action-conditioned value baseline. That is
not a valid per-decision actor-critic estimator. The implementation now uses
an independent pre-action `V(s_t)` for every sampled decision, masks padded
rows and inactive decisions, refreshes stateless uniforms each optimizer step,
and retains only the committed sampled operator graph. Local tests cover the
per-decision baseline, sampled graph, padding mask, adaptive-budget gradient,
uniform refresh, and halt/reopen trajectory.

Consequently, the old parameter movement verifies only that the sampled
actor/critic pathway was live; it is not accepted as an RL-result validation.
A corrected GH200 smoke now shows movement in all required heads after five
steps: policy projection norm `4.52e-05`, independent pre-action value norm
`1.98e-05`, and sibling critic norm `2.10e-05`. Thus the sampled
actor-critic implementation is mechanically live, and the forced-route screen
supplies a positive oracle gate.

The first controlled OptionLoop policy adaptation starts from the supervised
step-1,000 EMA checkpoint and trains 250 steps at batch 88 with Muon 0.002:

| Branch after 250 steps | Cell accuracy | LM loss | pass@1 | pass@2 | pass@32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| supervised control | **61.3664%** | **2.518595** | **3/24** | 4/24 | 5/24 |
| sampled actor-critic | 60.6329% | 2.525683 | 2/24 | 4/24 | 5/24 |

Both improve over the pre-adaptation checkpoint under the same seed, but the
actor-critic branch does not beat ordinary supervised continuation. Its best
fixed role remains 66.40% and its hidden-label oracle 70.46%, so the negative
result is not caused by a missing route signal. This reward/estimator is
stopped here; route RL is not promoted.

The smoke report is copied under
`results/routed_loop_architecture_screen_20260727/gh200_summaries/rl_smoke/`.
The project test suite passes 273 tests in the repository environment.

## Broad-Pretraining and Evaluation Chain

After the short screens, a fresh ClockFiLM-OptionLoop width-512/c2
broad-pretraining run was launched on the GH200. It uses the exact three source
pools and 80/15/5 weights used by the width-1280 program, batch 128,
Adam-atan2, the shared two-million-step LR schedule, eager execution, and a
step-50,000 stop. A five-step fresh-pretraining smoke saved optimizer state and
moved both the router and clock-FiLM output from zero before launch. Initial
steady throughput is about 2.09 steps/s, putting the candidate stage in the
roughly 6.7-7.6 hour range.

The same durable tmux chain then queues:

1. 5,000-step Muon-0.002 TTT at batch 88 on
   `arc2_holdout30_aug300`;
2. AIRV-300 at batch 396 with pass@1/2/5/10/32/100/300; and
3. exact width-1280 continuation from optimizer checkpoint step 450,000 to
   step 500,000 on the same pretraining pools.

The immutable chain protocol records:

- source tree SHA-256
  `f83738d121fd176df8aa6fde42c394506cdd544f68669aa3991fb6a7ae86c5f0`;
- selected pretrain config SHA-256
  `3c8567af00c6021a7c05b80c7d3c68ee1e833b154c1631e51c6c24c95ce3122c`;
- ARC-2 evaluation config SHA-256
  `5d4fdfd8d727fe1dcbe8f5c083cbb41448e970c66a6f75024515dd1d7a16ec79`;
- pool-manifest hashes `113fb31f...`, `c4706485...`, and
  `3def6c30...`; and
- width-1280 step-450,000 checkpoint SHA-256
  `14813a69f7552cc5dc29971fb663ddf445dfbe0ebf42a69bed5df51850fc2010`.

Remote chain root:
`/lambda/nfs/east-3/arc2026-drm/runs/routed_loop_clockfilm_w512c2_50k_arc2_overnight_20260728/`.
The full chain is expected to take roughly 16 hours because the queued
width-1280 450k-to-500k continuation alone takes about 8.7 hours; the user's
approximately eight-hour request applies to the new candidate-pretraining
stage.

The candidate stage completed successfully at step 50,000 in 6 hours 39
minutes, retaining a valid optimizer checkpoint. The original ARC-2 TTT
process then exited before its first update because its generated W&B name
exceeded W&B's 128-character limit; no evaluation result was lost or partially
accepted. At 2026-07-28 11:15 UTC, the identical 5,000-step Muon TTT and
AIRV-300 protocol was relaunched under the shorter logging ID
`clockfilm50k-arc2-ttt5k-airv300`. It completed all 5,000 optimizer steps.
The final training observation had cell accuracy `0.9605` and LM loss
`0.1059`, while the step-5,000 EMA AIRV result had cell accuracy `0.351396`,
LM loss `5.131289`, and zero pass@1/2/5/10/32/100/300 solves. The complete
AIRV pass counts matter here: this was not a short-TTT run or a truncated
candidate pool.

The recovery worker then created the original chain's authoritative evaluation
marker and handed control back to the immutable orchestrator. The width-1280
continuation is active from its valid optimizer checkpoint at step 450,000
toward step 500,000 in durable tmux session
`clockfilm_eval_then_w1280_20260728`. Recovery log:
`/lambda/nfs/east-3/arc2026-drm/runs/routed_loop_clockfilm_w512c2_50k_arc2_overnight_20260728/eval_recovery_then_w1280.log`.

## Local ARC-1.5 hard10 Transfer Evaluation

The fresh width-512/c2 ClockFiLM-OptionLoop step-50,000 checkpoint was copied
from the GH200 and is being evaluated independently on the exact ARC-1.5
hard10 slice used by the earlier comparison runs. The local checkpoint is
`/media/jcole75/8T/arc2026-data/drm/checkpoints/routed_loop_clockfilm_w512c2_50k_20260728/step_50000`
(108,731,744 bytes; SHA-256
`000e5ce3186651a3719b27845e4f5fb2c43723b1b6264a05254464fe5ff21516`).
The task IDs are `task_11`, `task_20`, `task_21`, `task_24`, `task_34`,
`task_37`, `task_40`, `task_82`, `task_87`, and `task_94`. Each task has four
support pairs and one evaluation query. The derived dataset contains the
original plus 300 augmented views per query (301 views per query; 3,010 views
total) at
`/media/jcole75/8T/arc2026-data/drm/datasets/arc15_hard10_aug300`, with
dataset-tree SHA-256
`aca6e1776b549ae18e3240d59ad50f64b94aab7e70f3515df7db34bb6e4597a6`.

The protocol first evaluates the unadapted source checkpoint, then adapts it
with TTT batch 88, Muon matrix LR `0.002`, auxiliary LR `0.0001`, and EMA
`0.999`. The command is allotted 12,000 logical epochs but hard-capped at
**exactly 5,000 optimizer updates**; the accepted adapted result is the
step-5,000 EMA checkpoint. Twelve 1,000-epoch loader chunks are required
because each chunk drops its partial batch. Both zero-shot and adapted AIRV
use batch 256 and the same 301-view pool, reporting
pass@1/2/5/10/32/100/300 as well as cell accuracy and LM loss.

The zero-shot AIRV-300 baseline completed with cell accuracy `0.219885`, LM
loss `6.274789`, and zero pass@1/2/5/10/32/100/300 solves. The first TTT
attempt ended at step 4,994 because 11 chunks each discarded a partial batch.
Its provisional AIRV result reached cell accuracy `0.677569`, LM loss
`2.292179`, pass@1/2/5/10 of zero, and pass@32/100/300 of 1/10. This result is
not labeled step 5,000. The exact correction resumes the saved optimizer,
EMA, RNG, and dataloader state from step 4,000, repeats the deterministic
suffix, and continues through step 5,000 before rerunning AIRV.

Artifacts are written under
`/media/jcole75/8T/arc2026-data/drm/evals/clockfilm50k_arc15_hard10_20260728/`:

- zero-shot AIRV: `zero_shot_airv300/`;
- TTT checkpoints and report: `adapted_ttt5000_b88_muon2e3/`;
- adapted AIRV: `adapted_airv300_b256/`; and
- durable combined log: `local_full_eval.log`.

This is an exact **task-identity** comparison, not an exact reproduction of
the earlier T5Gemma-family protocol. Those runs used 256 TTT items and 50
inference items, whereas this DRM run uses 5,000 optimizer updates and 301
AIRV views; model family, pretraining, tokenization, adaptation objective, and
candidate generation also differ. Cross-family pass rates are therefore
descriptive, and raw LM losses are not comparable. The strongest controlled
signal is the zero-shot-to-adapted delta within this run. Because the cohort
has only ten tasks, pass counts move in 1/10 increments and remain sensitive
to the fixed candidate stream; pass@1, pass@2, and pass@32 are still required,
but cell accuracy and loss should remain in the interpretation.

### Width-1280 Step-50k Equal-Example Comparison

The retained width-1280/c4 step-50,000 checkpoint completed the same ARC-1.5
hard10 evaluation. Both pretraining checkpoints saw 50,000 batches of 128
examples, or 6.4 million examples. This is example-count and intended-mixture
matched, not exact-stream, parameter, recurrence, FLOP, or wall-clock matched:
the width-1280 checkpoint used the older combined
`drm_hf_80_15_5_diverse2p4m_seed42` dataset, while ClockFiLM used the newer
three-pool 80/15/5 sampler.

The comparison recorded zero-shot AIRV-300, then reproduced the observed
ClockFiLM adaptation exposure: batch 88, Muon matrix LR `0.002`, auxiliary LR
`0.0001`, EMA `0.999`, exactly 4,994 optimizer updates, and AIRV-300 at batch
256. Its source checkpoint SHA-256 is
`64c2f37275beb51b5a3722ddccad4285dfd5502ede5fa6e1cb28ca865bd8a3d7`.
Remote artifacts are under
`/lambda/nfs/east-3/arc2026-drm/runs/w1280_step50k_arc15_hard10_20260728/`.

| Checkpoint and state | Cell accuracy | LM loss | pass@1/2/32 |
| --- | ---: | ---: | --- |
| ClockFiLM width-512/c2 zero-shot | 21.99% | 6.2748 | 0/0/0 |
| ClockFiLM width-512/c2 after 4,994 TTT | 67.76% | 2.2922 | 0/0/1 |
| Dense width-1280/c4 zero-shot | 50.73% | 2.3653 | 0/0/0 |
| Dense width-1280/c4 after 4,994 TTT | **85.48%** | **1.0802** | **2/3/3** |

The larger dense checkpoint is stronger on this evaluation, but it contains
`41,129,058` model parameters versus `9,587,051` for ClockFiLM (`4.29x`) and
uses four rather than two recurrent cycles. This result therefore measures
the combined effect of capacity, recurrence, training implementation, and
architecture under equal example count. It must not be cited as evidence that
the dense architecture itself decisively beats ClockFiLM. The appropriate
causal follow-up is a width-512/c2 dense-versus-ClockFiLM comparison on the
same pretraining stream and budget, followed by a compute-matched scaling
curve if ClockFiLM remains positive.

## Required Reporting

Every milestone records:

- train loss and cell accuracy;
- pass@1, pass@2, and pass@32;
- examples/second, step time, peak allocated/reserved memory;
- route entropy and per-role load;
- option dwell and transition matrix;
- mean/quantile ponder depth and halt/reopen rates;
- RouteTree selected-value calibration and branch-oracle recall;
- pairwise solve overlap versus dense; and
- exact checkpoint, dataset fingerprint, seed, optimizer, and batch size.

## Research Basis

The design combines several established elements without assuming that their
results transfer automatically to ARC:

- [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524): shared recursive
  layers with adaptive token-level recursion depth;
- [Mixture-of-Depths](https://arxiv.org/abs/2404.02258): predictable top-k
  compute budgets;
- [PonderNet](https://arxiv.org/abs/2107.05407): learned adaptive computation;
- [Universal Transformers](https://arxiv.org/abs/1807.03819): recurrent
  self-attention and per-position halting;
- [Option-Critic](https://arxiv.org/abs/1609.05140): learned temporally
  extended actions and termination;
- [Soft MoE](https://arxiv.org/abs/2308.00951) and the
  [vision-router comparison](https://arxiv.org/abs/2401.15969): differentiable
  dispatch and expert-choice routing as controls for token-choice sparsity;
- [Set Transformer](https://arxiv.org/abs/1810.00825): permutation-invariant
  comparison among sibling branches;
- [MuZero](https://arxiv.org/abs/1911.08265): iterative latent transition,
  policy, and value prediction for bounded search;
- [recurrent latent test-time compute](https://arxiv.org/abs/2502.05171):
  scaling reasoning through repeated latent depth; and
- [RL with a jointly trained verifier](https://arxiv.org/abs/2505.04842):
  retaining a value function for parallel and sequential test-time scaling.

These are architectural priors. Promotion depends only on matched local
evidence and disjoint ARC confirmation.
