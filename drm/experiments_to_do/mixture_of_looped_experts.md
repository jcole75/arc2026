# Mixture of Looped Experts for DRM

**Working name:** MoLE-DRM
**Code name:** RouteLoop-DRM
**Status:** M0-M4 Q0 implementation and local RTX 3090 mechanics validation
complete; a 250-step optimizer screen has run, while the preregistered
disjoint-task Q0 comparison remains pending
**Priority:** Medium-high architecture experiment
**Added:** 2026-07-23
**Primary question:** Does sparse cell-level expert routing recover useful
conditional capacity when the same expert bank is revisited across both DRM's
inner recurrent computation and its outer denoising trajectory?

## Verdict

The idea is reasonable and now has direct empirical support in adjacent model
families. Sparse experts add parameter capacity without requiring every
parameter on every pass, while looping adds effective depth without requiring
new weights at every depth. DRM adds a third useful axis: the model repeatedly
rewrites a partially denoised answer. In principle, the active experts can
change as a cell moves from rule discovery to structural construction to local
correction.

However, a naive implementation would duplicate the completed Routed
Recurrent Layer Model (R2LM) experiments. The current DRM fork already supports
an always-active anchor plus routed full experts or adapters, including a
router that can switch experts at each THINK/WRITE recurrent call. Those
experiments produced genuine expert divergence, but the final gain disappeared
against a checkpoint-swept dense-continuation control. The low-rank
step-routing variant also learned a nontrivial router without producing
complementary exact solves.

The worthwhile MoLE experiment is therefore not another whole-block,
per-example R2LM. It should make the following changes:

1. route **cells/tokens through sparse FFN experts**, while keeping spatial
   attention shared and dense;
2. condition routing on both the **outer denoising step** and the **inner
   recurrent step**;
3. give the router both local cell state and puzzle-global context;
4. preserve the pretrained dense function exactly at initialization; and
5. compare against matched dense continuation and fixed-routing controls on
   disjoint tasks.

This is a new controlled pretraining/continuation experiment, not evidence that
the already tested R2LM branch should be reopened unchanged.

## Naming

"Mixture of Looped Experts" is a good description. Two naming collisions are
worth recording:

- `MoLE` is already commonly used for "Mixture of LoRA Experts."
- [LoopMoE](https://arxiv.org/abs/2606.04438) is a June 2026 looped sparse
  language-model architecture very close to the general concept.

Use **MoLE-DRM** in discussion and **RouteLoop-DRM** in configuration and code
names so experiment artifacts remain unambiguous.

## Why This Version Is Different From Existing R2LM

| Property | Existing DRM R2LM | Proposed RouteLoop-DRM |
| --- | --- | --- |
| Routed unit | Whole transformer block or route adapter | FFN expert per grid token/cell |
| Shared computation | Anchor block | Dense grid attention plus shared FFN path |
| Routing granularity | Batch/example, optionally each recurrent call | Cell-local route with puzzle-global coherence |
| Inner-loop conditioning | Task, query, hidden state, microstep, THINK/WRITE | Same plus explicit route history |
| Outer denoising conditioning | Not explicit | Denoising step, mask ratio, confidence/error state |
| Initial function | Dense-to-expert cloning is supported | Exact dense function plus zero-initialized expert deltas |
| Main hypothesis | Different tasks need different full blocks | Different cells and phases need different update operators |

The current route-step counter resets during each outer DRM denoising call.
The model uses the outer timestep to control remasking, but the routed block
does not explicitly see it. The two-clock conditioning is therefore a real
missing variable rather than a renamed configuration option.

## Architecture

Retain the current support encoder, answer state, scratch state, output head,
diffusion schedule, and remasking algorithm. Replace the recurrent transformer's
dense FFN update with a shared path plus sparse expert deltas.

For grid token \(i\), outer denoising step \(d\), and inner recurrent call
\(r\):

\[
\begin{aligned}
u_{d,r,i} &=
  h_{d,r,i} +
  A\left(\operatorname{IterNorm}
    (h_{d,r}; d,r,h_{d,r,i})\right)_i,\\
\ell_{d,r,i,e} &=
  R_e\left(
    u_{d,r,i},
    \bar u_{\mathrm{grid}},
    c_{\mathrm{task}},
    q_{d,r,i},
    \operatorname{emb}(d),
    \operatorname{emb}(r),
    m_{d,r,i}
  \right),\\
h_{d,r+1,i} &= u_{d,r,i}
+ F_{\mathrm{shared}}(\tilde u_{d,r,i})
+ \sum_{e \in \operatorname{TopK}(\ell_{d,r,i})}
   p_{d,r,i,e}\,\Delta F_e(\tilde u_{d,r,i}).
\end{aligned}
\]

Here:

- \(A\) is the existing shared spatial/global attention path;
- \(F_{\mathrm{shared}}\) is the pretrained dense SwiGLU/ConvSwiGLU path;
- \(\Delta F_e\) is a routed expert update;
- \(c_{\mathrm{task}}\) is the support-derived task representation;
- \(q\) contains mask state, token confidence, and optionally local
  disagreement across augmented views;
- \(m\) is optional recurrent router memory; and
- `IterNorm` is a zero-initialized adaptive RMSNorm modulation conditioned on
  the token state and both iteration clocks.

### Initial expert bank

Use four routed experts, top-2 routing, and one always-active shared FFN path.
Four experts are enough to test route diversity without recreating the
seven-expert starvation observed in the first R2LM run.

The first implementation should use either full-rank expert deltas or
moderately bottlenecked FFN experts, not tiny LoRA branches. The earlier
rank-64 cooperative bank learned distinct adapters but did not create new
solves. Initialize every expert delta to zero so the converted checkpoint is
bit-exact to the dense source before training. Expert inputs may be cloned from
the dense FFN, but their contribution must enter through a zero-initialized
residual gate.

### Local routing with global coherence

Pure token routing may assign unrelated operations to neighboring cells and
break a globally coherent ARC transformation. Pure task routing reduces to the
failed fixed-expert R2LM. Blend both:

\[
\ell_{i,e} =
\ell^{\mathrm{local}}_{i,e}
+ \lambda_g \ell^{\mathrm{task}}_e
+ \lambda_n \ell^{\mathrm{neighborhood}}_{i,e}.
\]

Start with a shared task-level shortlist of three experts and select top-2 per
cell from that shortlist. This preserves conditional cell computation while
keeping all augmented views of a puzzle in a common expert subspace.

### Two iteration clocks

The router and adaptive normalization should see:

- outer denoising/remasking step;
- current mask fraction and scheduled next mask fraction;
- inner recurrent-call index;
- THINK versus WRITE mode;
- current cell state and pooled grid state;
- support-derived task state; and
- previous expert choice or a small router-memory state.

The outer clock answers "what kind of correction is useful at this noise
level?" The inner clock answers "what operation should happen next inside this
denoising update?"

Do not add adaptive halting in the first experiment. Fixed loops isolate the
routing question. Early exit is a later ablation if the model shows monotonic
intermediate improvement.

### Transition-aware routing

The literal "loop between experts" hypothesis is stronger than independent
top-k selection. Add a small GRU router only after the memoryless version is
stable:

\[
m_{d,r+1,i} =
\operatorname{GRU}\left(
  m_{d,r,i},
  [u_{d,r,i}, p_{d,r,i}, \Delta h_{d,r,i}]
\right).
\]

Reset router memory at the start of a candidate trajectory, not at every inner
loop. Carrying it across denoising steps allows an expert sequence to become a
small latent program. A weak switch-cost or minimum dwell time can suppress
route chatter, but route diversity should be measured rather than forced.

## Relevant Precedents

- [LoopMoE](https://arxiv.org/abs/2606.04438) combines sparse routing with
  weight-shared iterative depth. Its most relevant contributions are
  token-and-iteration-conditioned adaptive normalization and strict matching
  of total parameters, active FLOPs, and attention-to-FFN capacity.
- [Sparse Layers are Critical to Scaling Looped Language
  Models](https://arxiv.org/abs/2605.09165) attributes the advantage of looped
  MoE models to expert-routing divergence across repeated passes and finds
  useful loop-boundary early exits.
- [The Thinking Pixel](https://arxiv.org/abs/2604.25299) is the closest
  diffusion precedent: it routes visual tokens through recursive sparse
  modules using current token state, diffusion timestep, and conditioning.
- [MoEUT](https://arxiv.org/abs/2405.16039) establishes shared-layer MoE and
  shows that recurrent layer ordering and normalization design matter.
- [Layerwise Recurrent Router for
  MoE](https://arxiv.org/abs/2408.06793) uses recurrent router state to
  coordinate expert choices across depth.
- [MoDr](https://iclr.cc/virtual/2026/poster/10011117) routes a recurrent
  latent model through LoRA branches as a dynamic relay.
- [LLaDA-MoE](https://arxiv.org/abs/2509.24389) establishes sparse MoE inside
  masked diffusion language modeling, but does not combine it with DRM-style
  inner recurrence.

These papers support the components, not the ARC-specific result. The
distinctive research question is whether routing trajectories across DRM's two
iteration axes correspond to useful visual transformation phases.

## Training

### Stage 0: Exact conversion and mechanics

Convert the selected fully pretrained dense checkpoint to RouteLoop-DRM:

- shared attention and shared FFN copy the dense source;
- expert residual outputs and IterNorm projections start at zero;
- the converted model must match source logits bit-exactly;
- forced routes must also match while expert gates remain zero;
- dense and routed inference receive identical post-construction RNG seeds.

Run unit tests plus production-shaped CUDA forward/backward probes before any
long job.

### Stage 1: Balanced expert bootstrap

For the first 10-20% of continuation:

- retain the dense shared path;
- assign puzzle groups to balanced task-level expert shortlists;
- randomize cell-level top-2 choices only within the shortlist;
- keep every puzzle and all its augmentations coherent at the global-routing
  level;
- train expert deltas and router/IterNorm parameters at a higher learning rate
  than the pretrained trunk; and
- use a small dense denoising loss on the shared path so the base model cannot
  be destroyed by poor early routes.

Do not use seven-way full tournaments on every recurrent call. They were
expensive and did not create specialization in R2LM.

### Stage 2: Learned two-clock routing

Enable learned top-2 routing with:

\[
L = L_{\mathrm{DRM}}
+ \lambda_b L_{\mathrm{balance}}
+ \lambda_z L_{\mathrm{router-z}}
+ \lambda_s L_{\mathrm{switch}}
+ \lambda_d L_{\mathrm{dense-anchor}}.
\]

Use puzzle-level capacity balancing rather than batch-level balancing. Anneal
exploration but retain a minimum usage floor. Router logits, load statistics,
and normalization modulation should remain float32 under bfloat16 training.

Do not add an explicit "experts must be different" loss initially. Useful
LoopMoE behavior includes both a stable expert coalition in the middle and
different entry/exit routes. Forcing maximal route divergence could destroy
that structure.

### Stage 3: Optional recurrent router

If the memoryless RouteLoop model beats its controls, add router GRU state and
compare:

- no route history;
- previous-route one-hot only;
- recurrent router memory; and
- recurrent router memory with a small switching cost.

This is the clean test of whether the model benefits from an expert sequence,
not merely a larger sparse FFN.

## Controlled Experiment Matrix

All arms start from the same selected dense pretrained checkpoint and see the
same continuation examples.

| Arm | Sparse experts | Route changes across loops | Two-clock IterNorm | Purpose |
| --- | --- | --- | --- | --- |
| M0 dense continuation | No | No | No | Required checkpoint-swept control |
| M1 fixed MoE | Yes | No; one puzzle-level route | No | Conditional capacity without loop routing |
| M2 cyclic MoE | Yes | Deterministic balanced cycle | No | Expert diversity without a learned router |
| M3 RouteLoop | Yes | Learned cell-level top-2 | No | Sparse rerouting effect |
| M4 MoLE-DRM | Yes | Learned cell-level top-2 | Yes | Full two-clock model |
| M5 stateful MoLE | Yes | Recurrent transition-aware | Yes | Latent expert-program test |

Run M0-M4 first. M5 is conditional on M4 showing a real disjoint-task gain.

For every comparison report both:

1. an **active-FLOP match**, adjusting dense FFN width if necessary; and
2. a **stored-parameter match** or an explicit parameter-efficiency curve.

Tournament/probe forwards count toward training compute. Optimizer steps alone
are not a sufficient match.

## Staged Queue

### Q0: Width-512 integration screen

Dependency: selected fully pretrained dense width-512 checkpoint.

- four experts, top-2, shared dense attention/FFN;
- native recurrent schedule and 16 denoising steps;
- 1,000 continuation updates, preserving checkpoints at 250/500/1,000;
- matched dense continuation at the same checkpoints;
- evaluate on a preregistered disjoint ARC slice with AIRV-32;
- include fixed, cyclic, and learned-route inference diagnostics.

This is a mechanics and signal screen, not a benchmark claim.

### Q1: 5,000-update confirmation

Promote only if Q0 shows route utilization without dead experts and at least
one exact solve or robust dense-accuracy gain unique to learned rerouting.

- repeat M0-M4 for 5,000 updates;
- use at least two training seeds;
- evaluate on both ARC 1.5 hard and ARC-AGI-2 held-out slices;
- preserve checkpoints at 1k/2k/5k;
- compare fixed AIRV candidate budgets and equal wall-clock budgets.

### Q2: Attach to the selected full-scale DRM

Promote only if Q1 beats checkpoint-swept dense continuation on disjoint tasks.
Start with three or four experts. Do not jump directly to seven.

Width-1280 dense c4 already consumes roughly 69 GiB in local TTT, while
width-1536 approaches an 80 GiB GH200's capacity. Full-rank expert optimizer
state can therefore make wide models memory-bound even when active inference
FLOPs remain sparse. Probe batch size, optimizer state, checkpoint size, and
sparse-dispatch throughput before launch.

## Required Metrics

### ARC outcomes

- pass@1, pass@2, pass@5, pass@10, pass@32, and pass@1000;
- exact solve sets, not only counts;
- cell accuracy and dimension accuracy;
- AIRV inference time and candidate count;
- checkpoint-best and final-checkpoint results; and
- original plus disjoint-task replication.

### Routing

- expert load and probability mass by denoising step and recurrent call;
- local versus task-global contribution to router logits;
- route-transition matrices and mean dwell time;
- Jaccard overlap of active experts across adjacent loops;
- route entropy, z-loss, overflow, and dead-expert rate;
- expert usage by mask fraction, confidence, THINK/WRITE mode, task family,
  grid region, and correctness;
- counterfactual route regret on a small held-out probe;
- fixed-expert and fixed-sequence oracle gaps; and
- unique exact solves attributable to a route or route sequence.

### Systems

- total and active parameter counts;
- measured forward/backward FLOPs;
- examples and trajectories per second;
- peak allocated and reserved memory;
- compile graph breaks or eager sparse-dispatch overhead;
- optimizer and checkpoint storage; and
- wall-clock-normalized ARC accuracy.

## Promotion and Stop Rules

Do not scale MoLE-DRM unless all of the following hold:

1. it beats checkpoint-swept dense continuation on a preregistered disjoint
   task set at matched training compute;
2. learned dynamic routing beats both task-fixed and deterministic cyclic
   routing;
3. at least one new exact solve is absent from every fixed-route control, or a
   replicated dense-accuracy gain predicts later exact coverage;
4. no expert receives less than 5% of routed tokens after bootstrap;
5. the router recovers a meaningful fraction of the fixed-sequence oracle gap;
   and
6. the deployment gain survives an equal wall-clock comparison.

Stop or redesign if:

- dynamic routes collapse to one expert;
- experts diverge in weight space but not in solve coverage;
- the oracle route sequence adds no solve over the best fixed expert;
- apparent improvement disappears against dense continuation or checkpoint
  selection; or
- sparse dispatch is slower than a dense compute-matched block without an
  accuracy gain.

## Implementation Map

The current code already supplies most of the infrastructure:

- recurrent model and R2LM routing:
  `drm/DenoisingRecursionModels/models/recursive_reasoning/rm.py`;
- router balance, z-loss, and tournament metrics:
  `drm/DenoisingRecursionModels/models/losses.py`;
- dense-to-routed checkpoint conversion and counterfactual probes:
  `drm/DenoisingRecursionModels/pretrain.py`;
- existing route tests:
  `drm/DenoisingRecursionModels/tests/test_routed_recurrent_layers.py`; and
- completed R2LM design/results:
  `drm/looped_transformer_research.md` and
  `docs/RESULTS_2026_WRITEUP.md`.

Implemented on 2026-07-26:

1. `SparseRoutedSwiGLU` inside `Layer`, with the dense SwiGLU always active and
   zero-output bottleneck expert deltas;
2. explicit normalized outer timestep and mask fraction in `RecurrentState`;
3. zero-initialized token-and-clock iterative norm modulation;
4. puzzle-global top-3 shortlist plus cell-local top-2 dispatch;
5. learned, puzzle-fixed, deterministic cyclic, and forced routing modes;
6. exact dense-to-MoLE checkpoint conversion;
7. router balance/z losses plus entropy and expert-load metrics;
8. M0-M4 width-512 configs and the restartable
   `scripts/run_route_loop_q0.sh` queue; and
9. tests for exact initialization, sparse expert gradients, checkpoint
   conversion, and end-to-end logit equivalence.

Still conditional on a successful M4 result:

1. recurrent router state carried across denoising steps (M5);
2. confidence/disagreement inputs beyond the currently implemented mask
   fraction;
3. route-transition, dwell-time, and active-FLOP instrumentation; and
4. a production sparse-dispatch kernel (the Q0 implementation uses clear eager
   dispatch so correctness can be established before optimization).

### Q0 execution

Set `DRM_SOURCE_CHECKPOINT` to the selected dense width-512 c2 checkpoint and
`DRM_DATA_PATH` to the preregistered disjoint continuation/evaluation slice,
then run:

```bash
drm/DenoisingRecursionModels/scripts/run_route_loop_q0.sh
```

The queue trains M0 dense, M1 fixed, M2 cyclic, M3 learned RouteLoop without
IterNorm, and M4 full MoLE with IterNorm. It preserves and evaluates EMA
checkpoints at 250, 500, and 1,000 updates. Do not interpret the default
`arc1_easy24_aug32` path as preregistration: it is only a local mechanics
fallback and must be overridden for the disjoint-task signal screen.

### Local mechanics result (2026-07-27)

The width-512 c2 dense step-20k checkpoint was converted exactly and trained
on the previously used 24-task ARC-1 train slice:

- TTT batch 88 is the RTX 3090 speed/headroom knee; batch 96 is effectively
  tied and batch 104 OOMs;
- AIRV batch 256 reaches the inference-throughput plateau;
- AdamW at `1e-4` and Muon at hidden LR `0.002` both completed 250 updates;
- Muon matched AdamW wall time and retained 19.83% AIRV cell accuracy versus
  19.58% for the source and 18.57% for AdamW; and
- source, AdamW, and Muon all remained at 0/24 pass@32.

This validates the implementation and selects Muon `0.002` for a longer Q0
pilot, but does not meet any architecture promotion criterion. Full logs,
batch curves, checkpoints, and metrics are under
`results/route_loop_local_optimizer_20260727/`.

### Matched M0-M4 result (2026-07-27)

The 1,000-update matched Q0 has now been completed on the same previously used
24-task ARC-1 train subset. All arms used Muon `0.002`, auxiliary AdamW
`1e-4`, TTT batch 88, AIRV batch 256, seed 0, and checkpoints at
250/500/1,000.

At step 1,000:

| Arm | Cell accuracy | LM loss | pass@1 | pass@32 |
| --- | ---: | ---: | ---: | ---: |
| M0 dense | 53.65% | 2.9209 | 0/24 | 2/24 |
| M1 fixed | 56.42% | 2.6791 | 1/24 | **5/24** |
| M2 cyclic | 57.16% | 2.5995 | **2/24** | 2/24 |
| M3 learned, no IterNorm | 59.35% | 2.4959 | 1/24 | 2/24 |
| M4 full MoLE | **60.23%** | **2.4004** | 1/24 | 3/24 |

M4 improves cell accuracy by 6.58 percentage points over matched dense, but
its three solved tasks are all contained in M1's five-task solve set. M3
solves exactly the same two tasks as dense. All four M4 experts remain active,
but M4 trains at 73.2 examples/s versus dense's 102.0 and its AIRV pass takes
117.1 seconds versus 86.2.

Result: positive late token-accuracy signal, but **do not promote to the full
5,000-update Q1 yet**. The reused/non-disjoint slice, single seed, lack of a
unique learned-route solve, task-fixed pass@32 advantage, and 28-36%
throughput penalty violate the promotion rules. Next repeat only M1/M3/M4 at
1,000 updates on two additional seeds and a disjoint 24-task ARC-1 slice,
with raw candidate diagnostics and route-oracle analysis before scale-up.

Full tables, exact solve identities, timings, checkpoints, and raw candidate
diagnostics are under
`results/route_loop_q0_muon002_20260727/`.

The bounded replication is encoded in
`scripts/run_route_loop_disjoint_replication.sh`. It uses the existing
`arc1_easy_next24_aug32` confirmation suite, whose 24 task IDs have zero
overlap with `arc1_easy24_aug32`, and runs M1/M3/M4 for seeds 1 and 2. The
suite is harder by construction, so interpret it as disjoint confirmation,
not an identically distributed repeat. Every endpoint saves raw candidate
diagnostics for solve-set overlap analysis.

## Bottom Line

The strongest version of the idea is:

> A shared spatial-attention DRM core whose cells repeatedly route through a
> sparse FFN expert bank, with routing and adaptive normalization conditioned
> on task context, cell state, confidence, the denoising step, and the
> recurrent THINK/WRITE step.

That genuinely combines routing, looping, and denoising. It is more precise
than whole-task expert selection, and it directly tests whether ARC solving
benefits from learned expert trajectories such as rule discovery, object
matching, spatial transformation, and final correction.
