# Active-Token Recurrent Routing for Support-Conditioned Denoising Recursion Models on ARC

**Manuscript type:** registered report with completed staged experiments  
**Date:** 2026-08-10  
**Authors:** [to be supplied]

## Abstract

Fixed-depth neural networks couple every input to one computation graph, while
recent layer-routing work suggests that pretrained transformer blocks can be
skipped, repeated, or composed into input-dependent programs. Separately,
recurrent reasoning models benefit from iterative latent refinement and small
persistent memories. We propose the **Active-Token Recurrent Router DRM
(ATRR-DRM)**, a support-conditioned architecture for the Abstraction and
Reasoning Corpus (ARC). A macro controller selects temporally extended latent
operators inside a Denoising Recursion Model (DRM). Within each controller
call, a small set of active tokens persists across microsteps. Each token has a
continuous payload, attends to grid cells as operands, chooses a discrete
`READ`, `COMPARE`, `WRITE`, or `HALT` opcode, and can commit a pointed residual
to the grid. The write path is zero initialized, enabling bit-exact conversion
from a dense checkpoint. We preregister a three-arm comparison between dense
DRM, macro routing alone, and macro routing with active tokens on a
query-solution-blind ARC-AGI-1 development cohort. Search, imitation, and
policy-gradient training are gated on counterfactual evidence that alternative
actions change terminal outcomes. This registered report specifies the method,
causal interventions, local 8 GiB GPU protocol, promotion criteria, and
statistical analysis. In the completed 250-step, three-seed screen, A2 improved
over O1 on seed 42 but regressed on seeds 43 and 44. Mean A2-minus-O1 LM loss
was \(+0.0052\) (positive is worse), mean cell-accuracy change was \(-0.0048\),
and the hierarchical seed/task bootstrap interval for LM loss crossed zero.
Forced-opcode interventions established a real write pathway, but forced
writing was consistently harmful and opcode entropy remained near its
four-way maximum. The registered replication gate therefore stopped this
configuration before policy-gradient training. These results delimit when an
explicit active-token interface is insufficient: adding causally effective
writes does not by itself yield a learned or useful computation policy.
A preregistered follow-up localized one token write to individual recurrent
sites. Two of 24 sites passed a three-batch screen, but both reversed on the
full 20-task cohort. The write-policy branch therefore stopped for futility
before imitation or reinforcement learning. A preregistered synthetic
curriculum then tested whether exact intermediate supervision could ground the
typed interface. A coupled latent workspace learned opcodes, pointers, and
writes but failed all three held-out read-value and comparison gates. A newly
registered factorized workspace separated control, position, and categorical
value channels and computed equality through the shared value bottleneck. It
passed every pooled and family-wise synthetic criterion in all three seeds.
This activated an adapter-only transfer screen: frozen factorized cores
were aligned on 20 ARC training tasks disjoint from the original 20-task
evaluation cohort. Only one of three aligned seeds improved both LM loss and
cell accuracy over its matched all-`HALT` control. The preregistered 2/3 rule
stopped that alignment procedure. A new support-grounding study then derived
unambiguous change and color-correspondence labels solely from ARC
demonstrations, excluded all 80 previously used tasks, and split 106 eligible
tasks by structural family. Its color-permutation-equivariant binder passed
every held-out role-recovery gate in 3/3 seeds. Finally, a separately
registered scalar-only terminal role prior improved both LM loss and cell
accuracy over bit-exact zero-binder and all-`HALT` controls on 37 tasks from
six unseen families in 3/3 seeds. Across seeds, task-mean LM loss changed by
-0.0854 (95% bootstrap CI -0.1025 to -0.0681) and cell accuracy by +0.0078
(+0.0049 to +0.0107). Thus explicit support grounding repaired the unstable
latent-alignment result, although exact solves remained zero and no active
sequential write policy or reinforcement learning was tested. A final
preregistered spatial follow-up excluded all 186 earlier tasks and trained a
component selector plus position binder on a new whole-family split. It failed
the complete recovery gate in 0/3 seeds: selection F1 remained high, but
balanced accuracy, size-weighted mask IoU, and frozen-bottleneck position
accuracy missed their thresholds. The program therefore stopped before any
selective-write transfer or reinforcement learning.
We then removed learning from the spatial interface entirely. An exact,
support-only component compiler passed recovery and equivariance gates in 3/3
frozen cores on a fresh 44-task, family-disjoint cohort. Its conditional
terminal test nevertheless failed 0/3: the compiler selected no cells in any
of 500 materialized scalar-training rows and only five of 80 validation views,
so every sparse arm retained zero gain. The dense role prior improved LM loss
by 0.0901--0.1024 and cell accuracy by 0.0087--0.0100 across the three seeds.
This separates symbolic correctness from applicability: an exact compiler can
still be unusable when its abstaining rules provide no terminal-training
support. The registered stop again prohibited causal action testing and RL.
A subsequent support-only applicability study preregistered a broader
abstaining signature lattice and four whole-family partitions over the
remaining unseen ARC-1 tasks. It restored demonstration coverage and produced
finite nonzero zero-gain derivatives in all three binders, but the frozen hash
assigned 11/4/21/0 tasks to development/coverage/scalar/terminal partitions.
Coverage confirmation was one-class, and scalar query masks selected only six
components across 4/21 tasks. The complete gate failed before the ARC
query-solutions file was loaded; no terminal target, optimizer step, or model
evaluation occurred.

## 1. Introduction

The Abstraction and Reasoning Corpus tests whether a system can infer a novel
grid transformation from a small set of demonstrations [1]. ARC tasks often
appear to require a sequence of operations—localization, comparison,
transformation, verification, and repair—whose length and composition vary by
task. A conventional transformer nevertheless executes the same layers in the
same order for every input.

Recent work challenges this fixed execution assumption. Dr.LLM augments frozen
language models with per-layer skip, execute, and repeat decisions learned from
search supervision [2]. Program-of-Layers (PoLar) predicts input-dependent
programs containing skipped and repeated layer segments [3]. MACRO searches a
broader program space with skips, repetitions, directional movement, and
residual-state additions [4]. These results establish that useful inference
paths need not follow the original layer order exactly. They do not establish
that unconstrained end-to-end reinforcement learning is the right way to find
such paths.

DRMs offer a favorable substrate for studying dynamic computation on ARC.
They learn multi-step recovery trajectories from corrupted targets, aligning
training with iterative inference [5]. This repository further replaces opaque
task identifiers with a representation computed by a support encoder over the
demonstration pairs. The model therefore exposes a task-conditioned recurrent
state, a verifiable terminal grid, and natural repeated decision sites.

We study a stronger concept than dynamic depth alone: an **active token**,
defined here as a persistent state with an explicit action interface that can
point to operands, choose an operation, update a continuous payload, write a
result, and halt. Learned memory tokens can be necessary for recursive
reasoning and can trade off against depth [6], but ordinary memory tokens do
not necessarily select or execute typed operations. Typed Latent Reasoning
(Tyler) provides a complementary precedent: discrete operator tokens invoke
learned latent computation under a budget-aware policy [7]. Our objective is to
combine these lines in a small, auditable ARC model.

The central research question is:

> Does an explicit support-conditioned active-token workspace add causal and
> generalizable value beyond a matched recurrent macro router?

The matched macro-router control is essential. Without it, any gain could be
attributed merely to extra recurrent operators, parameters, or microsteps.

## 2. Related work

### 2.1 Recurrent and denoising reasoning

The Universal Transformer introduced weight-tied depth recurrence and adaptive
computation [8]. Later ARC-oriented recursive models showed that small shared
networks can iteratively refine a latent state and output hypothesis. DRM adds
a denoising curriculum: the model observes corrupted target states and learns
multi-step recovery rather than only a final-state mapping [5]. This creates
intermediate states at which routing or active computation can intervene.

Memory and depth are complementary resources. On Sudoku-Extreme, persistent
memory tokens were necessary for nontrivial performance in a small Universal
Transformer, and increased memory reduced the required ponder depth over a
stable range [6]. That study also reports a shallow-halting initialization
trap, motivating deep-start or fixed-compute mechanics before adaptive halting.

### 2.2 Conditional depth and layer programs

Mixture-of-Depths allocates a fixed total compute budget to dynamically chosen
token positions, retaining a static tensor shape while varying which tokens
receive a block [9]. Dr.LLM instead learns per-input skip/execute/repeat layer
decisions from Monte Carlo tree-search labels [2]. PoLar treats execution as a
whole program over layer segments [3], and MACRO models a distribution over
task-level layer routes [4]. Across these methods, search-derived supervision
is common because terminal rewards are sparse and most arbitrary programs are
unproductive.

The present work differs in three ways. First, recurrence is native to the
backbone rather than retrofitted to a conventional language model. Second,
routing is conditioned on demonstrations through an ARC support encoder.
Third, active tokens carry persistent private state and an explicit operand and
write interface.

### 2.3 Typed latent operations and reinforcement learning

Tyler selects between text generation and typed latent operators for planning,
state update, and procedural abstraction, and learns budget allocation with
group-relative policy optimization [7]. More generally, discrete routing is a
natural reinforcement-learning problem because actions can be non-
differentiable and terminal correctness is verifiable. However, a flat policy
over long action sequences has high variance. We therefore separate the
research into route survivability, counterfactual search, imitation, and only
then on-policy refinement.

## 3. Method

### 3.1 Support-conditioned DRM

Let the ARC demonstrations be
\(D=\{(x_i,y_i)\}_{i=1}^n\). The support encoder produces a task vector

\[
m_D=E_{\mathrm{support}}(D).
\]

The DRM maintains a decoded hypothesis \(Y_t\), a scratch state \(H_t\), and
denoising clocks describing the outer corruption step and masked-cell
fraction. A shared recurrent transformer block updates the state multiple
times before an output head predicts grid symbols.

### 3.2 Macro OptionLoop controller

After each recurrent block, a controller selects one of four heterogeneous
residual operators corresponding approximately to local perception, axial
relation, spatial transformation, and verification/repair. The selected option
can persist across microsteps. Its policy observes pooled recurrent state,
support context, previous option, denoising clocks, inner step, mode, route-call
index, active flag, and latent change.

This controller is already compatible with hard straight-through decisions,
sampled categorical actions, value estimates, and group-relative policy
losses. In the initial registered experiment, policy-gradient weights are zero;
task loss plus balance and router-z regularization train the mechanics.

### 3.3 Active tokens

ATRR-DRM maintains \(K=4\) active tokens
\(Z_t=\{z_{t,i}\}_{i=1}^K\) during the controller's \(M=2\) microsteps. Initial
payloads combine deterministic slot seeds, the support vector, and a pooled
grid summary:

\[
z_{0,i}=e_i+W_Dm_D+W_G\operatorname{mean}_j
\operatorname{RMSNorm}(h_j).
\]

Each token points into the current grid through low-rank attention:

\[
p_{t,ij}=\operatorname{softmax}_j
\frac{q(z_{t,i})^Tk(h_{t,j})}{\sqrt{d_r}},
\qquad
r_{t,i}=W_R\sum_jp_{t,ij}v(h_{t,j}).
\]

The opcode distribution is

\[
\pi_{t,i}=\operatorname{softmax}
f_\pi[\bar z_{t,i},r_{t,i},m_D].
\]

The four opcodes are:

1. `READ`: integrate the attended operand;
2. `COMPARE`: represent differences among payload, operand, and support;
3. `WRITE`: transform the payload and enable a pointed cell write; and
4. `HALT`: preserve the current payload.

For selected opcode \(a_{t,i}\), the private update is

\[
z_{t+1,i}=z_{t,i}+f_{a_{t,i}}
(z_{t,i},r_{t,i},m_D).
\]

`HALT` has a zero private update. A `WRITE` token contributes

\[
\Delta h_{t,j}=\frac{1}{\sqrt K}
\sum_i p_{t,ij}\,
\mathbf 1[a_{t,i}=\texttt{WRITE}]\,
W_{\mathrm{out}}\sigma(W_{\mathrm{down}}z_{t+1,i}).
\]

\(W_{\mathrm{out}}\) is initialized to exactly zero. Thus active tokens may
read and update private state at initialization but cannot change the DRM
output. This supports strict checkpoint conversion and gives the write
projection a direct task gradient on the first training step.

### 3.4 Action learning sequence

The initial opcode choice is hard straight-through. When logits are exactly
tied, token slots and microsteps rotate across opcodes, preventing the zero
policy from starving the write path.

The proposed learning sequence is:

1. supervised continuation under valid hard actions;
2. forced-opcode causal intervention;
3. rotating single-site counterfactual evaluation from a shared pre-action
   state and random stream;
4. behavior cloning and action-value prediction from positive-margin traces;
5. sampled opcode actions with explicit log probabilities; and
6. group-relative on-policy refinement.

Stages 3–6 are prohibited unless earlier stages demonstrate a nonzero,
repeatable action gap.

### 3.5 Reward

For later reinforcement learning, the preregistered reward is

\[
R=R_{\mathrm{exact}}
+\beta R_{\mathrm{progress}}
-\mathbf 1[R_{\mathrm{exact}}\ge\tau]
\lambda_CC/C_0
-\lambda_I I_{\mathrm{invalid}}.
\]

The compute penalty is success-gated; otherwise an untrained policy can obtain
a deceptively good reward by halting immediately. Progress reward must be tied
to query loss during training or support-only reconstruction/invariants during
evaluation, not merely hidden-state movement.

## 4. Registered experimental design

### 4.1 Dataset

The first cohort contains 20 ARC-AGI-1 training tasks selected using only
demonstrations and query inputs. Query solutions are joined after selection.
Four deterministic augmentation views are used. This cohort is a local
development and task-adaptation benchmark, not a final test of broad ARC
generalization.

The cohort manifest records 73 demonstration pairs and 20 held-out queries.
The converted train split contains the demonstrations and the converted test
split contains the queries. Preflight checks both counts and fails if the
solutions file is not explicitly marked as excluded from task selection.

Confirmation uses a disjoint query-blind cohort and two additional random
seeds. Final architecture selection cannot consult the confirmation answers.

### 4.2 Arms

| ID | Model | Active tokens | Scientific role |
| --- | --- | ---: | --- |
| D0 | dense support-conditioned DRM | 0 | continuation control |
| O1 | OptionLoop DRM | 0 | matched macro-routing control |
| A2 | OptionLoop ATRR-DRM | 4 | proposed model |

The primary contrast is A2–O1. D0–O1 measures the already-established value of
the macro controller, and D0–A2 gives the total system effect.

### 4.3 Local protocol

The laptop experiment uses a width-256, four-cycle DRM source checkpoint, BF16
forward computation, batch size 8, learning rate \(3\times10^{-4}\), 25-step
warmup, EMA 0.99, and deterministic seed 42. Compilation is disabled. All arms
receive the same examples and fresh optimizer-step budget.

The phases are five-step mechanics smoke, 250-step pilot, final-EMA evaluation,
forced-opcode screen, seed replication, and disjoint confirmation. The complete
gates are preregistered in the accompanying research program.

### 4.4 Outcomes

Primary outcomes are aggregate cell accuracy and per-task language-model loss
for A2 versus O1. Secondary outcomes are exact pass@1/2/4/8/16/32, unique solve coverage,
throughput, peak VRAM, pointer entropy, opcode entropy/load, write rate, token
update magnitude, and committed residual magnitude.

The unit of analysis is the ARC task. Smooth outcomes use paired task-level
bootstrap intervals. Exact solves use paired contingency tables and exact
McNemar tests when meaningful. Seed-to-seed consistency is reported directly.

### 4.5 Promotion and falsification

A2 is not promoted from the 250-step pilot if it materially regresses both
smooth metrics, fails to write a nonzero residual, or exceeds the laptop memory
budget. Opcode reinforcement learning is rejected if forced actions and
single-site counterfactuals are equivalent. The active-program interpretation
is rejected if gains persist unchanged after support information is shuffled
or removed.

## 5. Results

Authorization was received on 2026-08-09. All three arms passed the five-step
mechanics smoke test and completed 250 optimizer steps on an RTX 4070 Laptop
GPU. All reported values are final-EMA evaluations over the same 20-task,
100-view held-out cohort. Positive A2-minus-O1 deltas favor A2 except for LM
loss, where negative is favorable.

### 5.1 Mechanics and systems

| Arm | Status | Steps/s | Examples/s | Peak VRAM (GiB) | Parameters |
| --- | --- | ---: | ---: | ---: | ---: |
| D0 | complete | 8.235 | 65.88 | 1.135 | 2,023,010 |
| O1 | complete | 2.862 | 22.89 | 1.416 | 2,603,307 |
| A2 | complete | 2.377 | 19.02 | 1.604 | 3,137,295 |

Systems values are the seed-42 training measurements. A2 fit within the 8 GiB
budget but ran 16.9% fewer optimizer steps per second than O1 and used 0.188
GiB more peak-reserved memory.

### 5.2 Quality

| Arm | Seed | LM loss | Cell accuracy | pass@1 | pass@2 | pass@32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 | 42 | 1.9705 | 0.6215 | 0.05 | 0.05 | 0.15 |
| O1 | 42 | 2.0106 | 0.6160 | 0.05 | 0.05 | 0.05 |
| A2 | 42 | 1.9615 | 0.6245 | 0.05 | 0.05 | 0.10 |
| D0 | 43 | 2.0180 | 0.6145 | 0.05 | 0.05 | 0.05 |
| O1 | 43 | 2.0085 | 0.6127 | 0.05 | 0.05 | 0.05 |
| A2 | 43 | 2.0685 | 0.5983 | 0.05 | 0.05 | 0.05 |
| D0 | 44 | 2.0537 | 0.6059 | 0.10 | 0.10 | 0.10 |
| O1 | 44 | 2.0172 | 0.6167 | 0.05 | 0.10 | 0.10 |
| A2 | 44 | 2.0217 | 0.6083 | 0.05 | 0.05 | 0.10 |

The A2-minus-O1 LM-loss deltas were \(-0.0491\), \(+0.0600\), and
\(+0.0045\) for seeds 42, 43, and 44; cell-accuracy deltas were \(+0.0085\),
\(-0.0144\), and \(-0.0084\). Their means were \(+0.0052\) and \(-0.0048\),
respectively. Only one of three seeds favored A2 on either smooth metric, so
the registered requirement of at least two favorable seeds failed. A
hierarchical bootstrap resampling seeds and then paired tasks estimated the
LM-loss delta as \(+0.0052\), 95% interval \([-0.0610,+0.0729]\), with
\(P(\Delta>0)=0.559\). Seed 42 contained one A2-only pass@32 solve
(`fafffa47`), but it did not replicate; exact McNemar \(p=1.0\).

### 5.3 Active-token behavior

| Seed | Opcode entropy | Pointer entropy | Write rate | Residual RMS | Forced-opcode range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 1.386294 | 6.5234 | 0.2611 | 2.16e-5 | 0.00440 LM |
| 43 | 1.386294 | 6.5304 | 0.2180 | 1.22e-5 | not run |
| 44 | 1.386292 | 6.4176 | 0.3615 | 6.03e-5 | not run |

The committed residual was nonzero in every seed, proving that the active
workspace was mechanically connected to the grid. Opcode entropy nevertheless
remained effectively \(\log 4\), which is consistent with an unlearned four-way
policy. On seed 42, globally forcing `READ`, `COMPARE`, or `HALT` produced the
same no-write result (LM loss 1.94244). Forcing `WRITE` increased LM loss to
1.94684, a paired task delta of \(+0.00440\), 95% interval
\([-0.0404,+0.0424]\). A second evaluation random seed reproduced the direction
and increased the damage to \(+0.01220\) LM loss and \(-0.00432\) cell
accuracy. Thus the write action was causally effective but not beneficial.

### 5.4 Conservative localized-write follow-up

We next froze the seed-42 A2 checkpoint and compared an all-`HALT` baseline
against 24 localized interventions spanning controller calls 0, 7, and 14,
both microsteps, and all four token slots. Each intervention allowed exactly
one token to `WRITE` at the selected recurrent site while every other active
token halted. Positive LM gain denotes lower candidate loss than the aligned
no-write trajectory.

Two sites passed the preregistered three-batch screen. Site `c7/m1/t3` obtained
+0.01499 LM gain, +0.00828 cell-accuracy gain, and 29.2% positive-margin task
coverage. Site `c0/m0/t3` obtained +0.01424 LM gain, +0.00048 cell-accuracy
gain, and 41.7% coverage. Interventions at call 14 were exactly neutral,
indicating that their residuals were committed too late to alter the readout.

Full-cohort confirmation reversed both apparent gains:

| Site | Screen LM gain | Full LM gain | Full cell gain | Full positive tasks | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| `c0/m0/t3` | +0.01424 | -0.00118 | +0.00095 | 44.0% | fail |
| `c7/m1/t3` | +0.01499 | -0.01335 | -0.00331 | 39.0% | fail |

Neither site passed confirmation seed 4242. Because the registered rule
required a site to pass both seeds 4242 and 4243, no candidate could remain
eligible and the second seed was stopped for futility. No imitation or
reinforcement-learning result was generated.

### 5.5 Synthetic typed-operation curriculum

The next registered stage isolated the active workspace from ARC and supplied
exact two-step programs on 4x4 grids. A deterministic codec embedded eight
values, sixteen positions, operation types, and comparison outcomes into the
same 256-dimensional, rank-32, four-token parameterization used by the ARC
workspace. Training teacher-forced known opcodes through the action path while
still optimizing opcode logits; pointers, read content, comparison outcome,
written grids, and no-write residuals received direct supervision. Evaluation
executed the learned program without teacher forcing on compositions selected
by a fixed modular holdout rule.

| Seed | Opcode program | Pointer | Read value | Compare | Write value | Collateral RMS | Gate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | 1.0000 | 0.9992 | 0.3827 | 0.3174 | 0.9971 | 0.000216 | fail |
| 43 | 1.0000 | 0.9964 | 0.4998 | 0.2240 | 0.9856 | 0.000629 | fail |
| 44 | 1.0000 | 0.9959 | 0.4354 | 0.2797 | 0.9830 | 0.000925 | fail |

All seeds learned the action sequence, cell pointer, and selective write. Halt
residual RMS was exactly zero and write residual RMS was 0.01975--0.02050, so
the result cannot be attributed to a dead residual path. Yet every seed missed
the registered 0.90 gates for read-value and comparison generalization. The
program required at least two seeds to pass every criterion; the observed
count was zero. We therefore stopped before direct transplantation into the
ARC checkpoint and made no outcome-dependent adjustment to the frozen run.

### 5.6 Factorized typed workspace

The coupled result motivated a distinct registered representation hypothesis,
not a retuning of the observed modular split. The 256-dimensional workspace
was partitioned into 128 control, 64 position, and 64 value channels. A shared
eight-class categorical bottleneck carried value identity across `READ`,
`COMPARE`, and `WRITE`; equality was the dot product of the two categorical
distributions, and writes could modify only the value slice. The fresh
family-wise split withheld read corners, three displacement families,
same-parity unequal comparisons, and a halt nuisance family while retaining
every primitive in training.

| Seed | Opcode | Pointer | Cell value | Read | Compare | Write | Collateral RMS | Gate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 52 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.000092 | PASS |
| 53 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.000093 | PASS |
| 54 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.000093 | PASS |

Every applicable named stratum also exceeded 0.90, halt residual RMS was zero,
and write residual RMS was 0.03091--0.03120. Thus all three seeds passed the
complete conjunction, exceeding the 2/3 gate and authorizing the separately
registered ARC alignment stage.

### 5.7 Disjoint adapter-only ARC alignment

For each synthetic seed, we replaced the coupled workspace in the frozen
seed-42 A2 checkpoint with its frozen factorized core. Only 131,456 adapter
parameters mapped DRM cell/task latents into factorized interfaces and mapped
the value residual back to DRM width. The output adapter was zero initialized.
Adapters trained for 250 steps on `arc1_easy_disjoint20_aug4`; task-ID checks
confirmed zero overlap with the original `arc1_smallest20_aug4` evaluation
cohort. Evaluation compared each candidate against the same checkpoint with
all opcodes forced to `HALT`.

| Seed | Candidate LM | HALT LM | LM delta | Candidate cell | HALT cell | Cell delta | Write rate | Gate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 52 | 1.946074 | 1.942444 | +0.003630 | 0.626281 | 0.627891 | -0.001610 | 0.03125 | fail |
| 53 | 1.940191 | 1.942444 | -0.002253 | 0.628726 | 0.627891 | +0.000835 | 0.33875 | PASS |
| 54 | 1.960427 | 1.942444 | +0.017984 | 0.622058 | 0.627891 | -0.005833 | 0.15625 | fail |

All candidates had nonzero residuals and selective write rates, and exact
tensor audits found no changed frozen A2 or synthetic-core parameter. Only
seed 53 satisfied both primary non-regression criteria. The resulting 1/3
count failed the registered 2/3 promotion threshold, so no reinforcement
learning, full-model fine-tuning, or evaluation-cohort retuning followed.

### 5.8 Support-grounded role recovery

We next registered a different grounding mechanism. The task source was
ARC-AGI-1 training demonstrations, but all 80 task IDs used by the four prior
small ARC cohorts were excluded before eligibility was computed. For each
remaining equal-shape task, one training demonstration was held out and the
others supplied aligned source-to-target color counts. A change label was
admitted only when all support transitions for the source color agreed; a
target-role label was admitted only when the support transition was unique.
The held-out output was used only for scoring. Structural family signatures
combined change density, changed-component count, and active-color count; the
hash split assigned whole families to either training or validation.

Preflight retained 69 training tasks from 14 families and 37 validation tasks
from six different families. These yielded 18,218/7,736 train/validation cell
records and 17,456/7,034 unambiguous correspondence labels. A color-slot-shared
binder predicted change and target role without consuming raw color IDs. Its
role distribution was decoded and reclassified through each frozen
seed-matched factorized value bottleneck.

| Seed | Change balanced | Change F1 | Direct role | Bottleneck role | Equality | Permutation error | Gate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 52 | 0.998053 | 0.992593 | 0.990901 | 0.990901 | 0.997964 | 0 | PASS |
| 53 | 0.996335 | 0.990868 | 0.990617 | 0.992892 | 0.997528 | 0 | PASS |
| 54 | 0.996918 | 0.995413 | 0.993603 | 0.993603 | 0.998182 | 0 | PASS |

All six held-out family strata passed their registered floors, permuting ARC
colors preserved features and predictions exactly, and every frozen synthetic
tensor remained bit-exact. The complete role-recovery conjunction therefore
passed 3/3 seeds and activated a separately preregistered terminal test.

### 5.9 Family-disjoint terminal role transfer

The terminal study attached each frozen binder and synthetic value decoder to
the frozen seed-42 A2 DRM while forcing every active-token opcode to `HALT`.
The binder produced a color prior that interpolated with exact input-copy and
entered terminal color logits through one bounded scalar gain. Only that
zero-initialized scalar was trained for 100 steps on the 69 training-family
tasks. Each final EMA scalar was evaluated on all 37 validation-family tasks
(190 augmented views) against both a forced-zero binder and the unmodified
all-`HALT` source.

| Seed | Candidate LM | Zero LM | LM delta | Candidate cell | Zero cell | Cell delta | Gain | Prior RMS | Gate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 52 | 3.102808 | 3.193220 | -0.090412 | 0.354750 | 0.346619 | +0.008132 | 0.074025 | 0.116941 | PASS |
| 53 | 3.109786 | 3.193220 | -0.083434 | 0.354080 | 0.346619 | +0.007462 | 0.073410 | 0.116357 | PASS |
| 54 | 3.107641 | 3.193220 | -0.085579 | 0.354837 | 0.346619 | +0.008219 | 0.073805 | 0.116546 | PASS |

Every frozen-tensor audit passed and the two control arms were bit-exact per
example. Descriptive task bootstraps found an across-seed mean LM-loss delta
of -0.085434 (95% CI -0.102462 to -0.068124) and cell-accuracy delta of
+0.007822 (+0.004882 to +0.010736); 67.6% of tasks improved jointly. Exact
accuracy remained 0.0 in every arm. The terminal conjunction nevertheless
passed 3/3 seeds because its preregistered endpoints were smooth LM loss and
cell accuracy.

### 5.10 Support-grounded spatial recovery

The positive color-role result motivated a new registered position hypothesis,
not a retuning of the earlier adapter. We excluded the union of all 186 tasks
used by the previous small cohorts and role study, leaving 214 unused ARC
training tasks. For each equal-shape task, one demonstration was held out.
Four-connected nonzero input components were matched to context components by
task-local color role, coarse shape class, and within-grid size rank. A query
component entered the score only when all matching context components agreed
on whether any component cell changed. The held-out output played no role in
inclusion and partially changed query components were retained.

Eligibility yielded 18 tasks and 1,645 component records. A whole-family hash
split assigned 12 tasks from six families to training and six tasks from three
different families to validation. A learned selector predicted component
selection; a second head mapped component centroids to 16 normalized spatial
roles, then decoded and reclassified them through frozen source and target
position projections from each seed-matched factorized workspace.

| Seed | Selection balanced | Selection F1 | Cell IoU | Direct position | Source bottleneck | Target bottleneck | Gate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 52 | 0.886792 | 0.954545 | 0.589242 | 0.877095 | 0.832402 | 0.821229 | fail |
| 53 | 0.877358 | 0.950943 | 0.587805 | 0.888268 | 0.871508 | 0.871508 | fail |
| 54 | 0.867925 | 0.947368 | 0.586375 | 0.865922 | 0.849162 | 0.837989 | fail |

All color-permutation, translation, and frozen-tensor audits passed. The
support-consensus feature itself was a perfect descriptive selector on the
validation records, but the trained shared selector overrode it after exposure
to noisier training families. It produced no false-negative components and
12--14 false positives; those errors covered 168--170 cells, including a large
unselected component in the 109-record task `6d0160f0`, reducing weighted IoU
to about 0.59. Position error remained on all six held-out tasks. No seed passed
the complete conjunction, so the registered stop prevented terminal dataset
construction, selective-write training, or forced-action testing.

### 5.11 Exact deterministic support-program recovery

The failed learned selector motivated a registered nonparametric compiler on a
completely fresh cohort. We excluded all 204 tasks locked by prior studies,
then admitted 44 unused equal-shape ARC-AGI-1 tasks containing 3,073 component
records. A whole-family hash split assigned 28 tasks from six families to
compiler training and 16 tasks from three disjoint families to validation.
Component selection was compiled from unanimous support signatures; normalized
component positions and permitted color correspondences were mapped directly
through the frozen factorized position and value interfaces. The compiler had
zero trainable parameters.

| Seed | Selection bal. | Selection F1 | Cell IoU | Direct pos. | Source pos. | Target pos. | Color/value | Gate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 52 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | PASS |
| 53 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | PASS |
| 54 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | PASS |

All color-permutation, translation, compiled-output, and frozen-tensor audits
were exact. The clean `v2` recovery run therefore passed 3/3 and activated the
separately registered localized terminal comparison. An initial `v1` ledger is
superseded only because its gate used Python truthiness on the valid numeric
permutation error 0.0; no terminal optimization or scoring had begun, and the
fix received a regression test before the clean rerun.

### 5.12 Compiler-localized terminal transfer

The terminal stage materialized the same fresh 28/16 task split with four
augmentations. Every active opcode was forced to `HALT`. For each frozen core,
the dense role prior, a one-row/one-column position scramble, a cyclic
support-bit scramble, and the exact compiled candidate received independent
100-step fits of the same zero-initialized bounded scalar. The unmodified
all-`HALT` source and forced-zero candidate supplied exact controls.

| Seed | Arm | LM loss | Cell accuracy | Gain | Prior RMS | Mask density |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 52 | zero | 3.258700 | 0.297466 | 0 | 0 | 0.005111 |
| 52 | dense | 3.156297 | 0.307409 | 0.073435 | 0.121446 | 0.215764 |
| 52 | candidate | 3.258700 | 0.297466 | 0 | 0 | 0.005111 |
| 53 | zero | 3.258700 | 0.297466 | 0 | 0 | 0.005111 |
| 53 | dense | 3.168581 | 0.306191 | 0.072416 | 0.119719 | 0.215764 |
| 53 | candidate | 3.258700 | 0.297466 | 0 | 0 | 0.005111 |
| 54 | zero | 3.258700 | 0.297466 | 0 | 0 | 0.005111 |
| 54 | dense | 3.161569 | 0.307418 | 0.072462 | 0.119774 | 0.215764 |
| 54 | candidate | 3.258700 | 0.297466 | 0 | 0 | 0.005111 |

Both scrambled arms were also bit-equivalent to zero in every seed. Every
freeze audit and zero/source per-example equality check passed, but each seed
failed candidate-versus-dense dominance and the nonzero-gain/prior conditions.
The complete gate therefore failed 0/3.

Post-hoc support-only coverage analysis explained the zero optimization path
without revising it: the compiler selected zero cells across all 500 training
rows. On validation it selected 368 cells in five augmented views, all from
task `91714a58`; the other 15 tasks had no compiled cells. Candidate versus
zero was bit-exact in all three seeds. By contrast, the dense prior's
across-seed task-mean LM delta was -0.096551 (95% task bootstrap interval
-0.122686 to -0.067818), and its cell-accuracy delta was +0.009540
(+0.003393 to +0.014920). Thus the experiment falsified the applicability of
this exact signature compiler, not the utility of the already established
dense role prior.

### 5.13 Applicability-first support-only gate

We next locked all 248 previously used tasks and preregistered a finite
least-to-most-specific lattice over global, color-role, D4 shape-orbit, and
size-rank component keys. A rule was admitted only with unanimous evidence in
at least two support demonstrations. Before any fresh eligibility result was
computed, coarse structural families were assigned by a frozen SHA salt to
compiler development, coverage confirmation, scalar training, or terminal
validation. The runner read only `arc-agi-1_training_challenges.json`; it had no
query-solution input.

| Partition | Tasks | Families | Queries |
| --- | ---: | ---: | ---: |
| development | 11 | 3 | 11 |
| coverage confirmation | 4 | 2 | 6 |
| scalar training | 21 | 5 | 21 |
| terminal validation | 0 | 0 | 0 |

Development leave-one-demonstration-out recovery was exact over 379 components
(balanced accuracy, F1, and cell IoU all 1.0). Coverage confirmation also had
F1 and IoU of 1.0, but all 17 components were selected: the missing negative
class fixed balanced accuracy at 0.5 and failed the two-class and family gates.
Its test queries selected 10 components and no explicitly unselected
components. Scalar-training queries selected six components across four of 21
tasks (19.05%), below both the 20% task and 20-component floors.

The mechanics were otherwise informative. Color permutation and all eight D4
transforms were exact over all 27 confirmation/training queries, and replay was
byte-identical. Scalar demonstrations had positive masks on 14/65 rows, with
20 selected and 198 unselected components across three families. The analytic
zero-gain cross-entropy derivatives were -7.460694, -7.403891, and -7.432970
for seeds 52, 53, and 54, respectively; all were finite, nonzero, and exactly
replayed. Thus the broader lattice repaired the prior zero-gradient failure,
but the empty validation partition and support-only query coverage conjunction
failed. The program stopped before solution loading or optimization.

## 6. Discussion

The seed-42 result alone would have suggested that the active workspace added
value beyond macro routing. Replication reverses that interpretation: its
smooth-metric gain was not stable, the mean effect was slightly adverse, and
the only extra pass@32 solve did not recur. The appropriate registered decision
is therefore to stop A2 in its present form, not to promote it or tune around
the unfavorable seeds.

The causal screen separates two possible failure modes. This was not a dead
module: its writes changed terminal predictions repeatably. Instead, writing
was harmful when forced, while the learned opcode distribution stayed nearly
uniform. Starting reinforcement learning from this action space would ask a
sparse terminal reward to discover both *when not to write* and what useful
content to write. The current evidence does not justify that expense.

The conservative no-write-default hypothesis was tested in the localized-write
follow-up and also failed. A small screen can identify apparently useful sites,
but those advantages did not survive complete-cohort evaluation. The next
scientifically distinct hypothesis should not tune this gate on the same ARC
cohort. We therefore taught `READ/COMPARE/WRITE` semantics on synthetic tasks
with known intermediate operations. The coupled stage learned routing and
writing but failed its held-out content gates. The subsequent factorized stage
changed the representation and used a fresh family-wise split; it passed 3/3,
showing that the earlier content failure was repairable rather than intrinsic
to typed workspaces.

The contrast between coupled and factorized synthetic workspaces identifies a
specific mechanism: structurally preserving value identity is sufficient for
systematic reuse in the controlled two-step task. It is not sufficient for ARC
alignment. The adapter experiment produced real, selective writes, but their
utility changed sign across frozen synthetic seeds despite identical ARC data
and base checkpoint. The subsequent experiment directly tested the inferred
bottleneck: support-derived, permutation-equivariant role binding generalized
to unseen structural families, and a one-scalar terminal interface delivered a
same-sign benefit in every seed. This narrows the earlier failure to how DRM
latents were aligned, rather than to the factorized value representation itself.

The positive terminal result does not rehabilitate the original active-write
policy. It uses support-grounded terminal color evidence with all opcodes forced
to `HALT`; it does not choose a position, execute a sequence, or modify a
recurrent state. The spatial follow-up directly tested the next link and failed
before transfer. Its most informative contrast is between the perfect analytic
support-consensus baseline and the learned selector's 0/3 gate: learning an
approximation discarded a rule already present in the support demonstrations.
Likewise, oracle one-hot roles traversed all frozen position bottlenecks exactly,
whereas the learned coordinate head generalized poorly across families.

Reinforcement learning therefore remains unsupported. A scientifically
distinct next hypothesis would compile deterministic support rules and analytic
positions into the frozen typed interfaces on a completely fresh cohort,
rather than retune the failed selector on its observed validation families.
Only after such a compiler beats support- and position-scrambled terminal
controls would causal active operations become justified.

The deterministic follow-up sharpens that recommendation. The compiler was
perfect on its registered held-out record ontology, yet its signatures almost
never matched actual terminal query components and never matched a scalar-
training row. Record recovery and query applicability are therefore distinct
gates. Future symbolic interfaces should measure support-only coverage on the
actual query inputs before any target is opened and before a zero-start scalar
is optimized. The consistently beneficial dense control also shows that the
terminal color mechanism remained useful; localization failed because it
abstained, not because the dense role signal ceased to transfer.

The applicability-first result further separates compiler mechanics from
experimental identifiability. Broad support-consistent rules can create valid
demonstration gradients while still yielding too few positive query components
and no balanced held-out family partition. A fixed hash is outcome-blind but
does not guarantee a usable allocation when the remaining ontology contains
few coarse families. Future work must preregister qualification and balanced
whole-family assignment before task inspection, use only new tasks, and retain
class/component floors in every partition. Rehashing the observed families or
lowering the nearly missed 20% threshold would be post-outcome repair and is
not justified.

## 7. Limitations

The initial cohort contains only 20 small ARC-AGI-1 tasks and supports
task-time adaptation; it cannot establish broad general intelligence. Forced
global opcodes are a coarse intervention and may miss state-specific action
value. The active-token module adds parameters as well as structure, so later
parameter-matched generic-token controls may be necessary. Exact solve counts
are low and high variance. Finally, an 8 GiB laptop screen prioritizes rapid
falsification over paper-scale throughput. The evaluator saved per-view LM
loss and task identifiers but not per-task cell accuracy, so the paired
bootstrap is available for LM loss while cell accuracy is reported only in
aggregate. This is a reporting deviation from the initial wording, not an
outcome-dependent exclusion. Support ablations and disjoint-cohort confirmation
were not run because the earlier replication gate failed. The localized
intervention repeats the selected recurrent site at every DRM denoising
timestep rather than isolating one action over the entire trajectory; it is
nevertheless identical to its baseline until the first intervention in each
forward pass. The three-batch screen was intentionally underpowered and served
only as a promotion filter; its reversals on the full cohort illustrate why it
was not treated as confirmatory evidence. The synthetic codecs are fixed and
small; the 3/3 factorized result establishes the registered two-step family
split, not general program induction. The ARC alignment and evaluation cohorts
each contain only 20 tasks. Although they are task-ID disjoint from one
another, the frozen A2 generator predates this stage and was trained on the
evaluation cohort, so the matched candidate-versus-HALT comparison diagnoses
adapter utility rather than clean end-to-end generalization. The adapter
receives terminal denoising supervision but no explicit task-local color-role
or intermediate-operation labels. These limits make the unstable 1/3 transfer
result a falsification of this alignment procedure, not of all factorized ARC
interfaces.

The support-grounded cohorts are larger and family-disjoint but are still
selected from ARC-AGI-1 training tasks, and their ontology covers only
equal-shape transformations with unambiguous support transitions. Structural
family signatures are coarse summaries rather than semantic task taxonomies.
The source A2 checkpoint predates the new split and was originally trained on
the sealed smallest20 cohort, although none of those 80 prior task IDs entered
the new role-binder training or validation sets. The terminal module trains
only one scalar and improves calibration-like smooth metrics; it produces no
exact solves, does not ground positions or objects, and does not demonstrate
sequential typed execution. The original smallest20 cohort was deliberately
not opened for confirmatory evaluation after the gate, so no claim is made
about transfer back to that cohort or to ARC evaluation/test tasks.

The spatial study is smaller still: 18 tasks, with six validation tasks and
coarse families based on component density, count, shape diversity, and size.
It assumes color 0 is background, four-connectivity defines objects, equal
input/output dimensions, and an `any changed` component-selection target.
The 4-by-4 centroid code loses fine position and cannot express displacement or
object correspondence. Validation class and component-size imbalance made
ordinary F1 optimistic: a handful of large false-positive components dominated
cell IoU. The perfect support-consensus baseline is evidence about this narrow
ontology, not a learned or general ARC solver. Because the recovery gate failed,
no claim can be made about whether its masks would improve terminal DRM output.

The deterministic compiler cohort is also narrow. Although it contains 44
fresh tasks and nine disjoint structural families, its exact record metrics
were dominated by one selected validation family: 209 selected records came
from that family while two validation families contained only unselected
records. More importantly, terminal-training query coverage was zero despite
35 selected compiler-training records. This mismatch was not an optimization
failure and cannot be repaired by interpreting the 0/3 terminal outcome as a
trained sparse-prior comparison. It demonstrates that eligibility and family
statistics computed over held-out demonstration records do not guarantee
applicability to the materialized scalar-training examples. The next study
must use new tasks and a preregistered support-only coverage gate rather than
relaxing signatures on the observed 44-task cohort.

The applicability-first follow-up used only 36 of the 152 remaining tasks
under its structural eligibility rules, and the coarse 24-cell family ontology
occupied only ten families among them. Its SHA assignment was intentionally
immutable but produced no terminal-validation family. The exact development
metrics therefore do not establish confirmation generalization, and the
nonzero demonstration derivative does not establish a trainable terminal
effect. Because solutions stayed unopened, this stage provides no LM-loss,
cell-accuracy, or exact-solve result. Its contribution is a clean falsification
of the registered cohort/applicability design, not of coverage-qualified
symbolic localization in general.

## 8. Reproducibility and artifact policy

Before training, an executable validator composes and compares the three arms,
checks the saved source architecture, verifies the demonstration/query split,
and hashes the source checkpoint, complete dataset tree, selected code,
resolved configs, and protocol documents. These values form an immutable
experiment fingerprint stored in `preflight_manifest.json`; a changed
fingerprint requires a new output root. The first `-Go` invocation writes a
separate authorization record. A deterministic summary tool collects all
training reports and evaluations into JSON and Markdown ledgers while leaving
promotion decisions to the preregistered task-level gates.

The runner refuses to silently overwrite incomplete attempts and requires an
explicit `-Go` for training or evaluation. Experiment fingerprints were
`19d3573b...e8a1d` (seed 42), `8fabd9c0...33e6e` (seed 43), and
`f7a18cf7...61077` (seed 44). The source checkpoint hash was
`99bbadec...01c7`; the dataset-tree hash was `ac01c326...908`.

A Google Colab notebook was also created and a Tesla T4 runtime verified. The
actual experiments were executed locally because browser file-upload access
was unavailable; a versioned portable bundle and SHA-256 digest are retained
for independent Colab reproduction. The Colab runtime was disconnected after
verification to avoid consuming credits.

The localized-write follow-up is recorded in
`conservative_write_oracle_program.md`, the per-site screen and confirmation
ledgers, and `active_token_write_oracle_program_20260810.json`. These artifacts
include the corrected per-example cell-accuracy output, source hashes, all 24
screen candidates, and the sequential-futility decision.

The synthetic curriculum is registered in
`synthetic_typed_operation_curriculum.md`. Its executable runner refuses to
train without explicit authorization and writes an immutable manifest hashing
the runner, workspace implementation, and protocol. The completed local-GPU
run is `active_token_synthetic_20260810_v1`; its three checkpoints, per-seed
reports, `summary.json`, and `summary.md` preserve the 0/3 decision and the
mandated stop before ARC transfer.

The factorized follow-up is registered in
`factorized_typed_workspace_program.md`; its completed local-GPU ledger is
`factorized_typed_workspace_20260810_v1`. A separate immutable alignment
registration and manifest cover `factorized_arc_alignment_20260810_v1`.
Per-example LM-loss and cell-accuracy ledgers support paired task inspection,
and checkpoint audits verify exact equality of every non-adapter A2 tensor and
every frozen synthetic-core tensor. The initial evaluations omitted
per-example persistence, so all six arms were replayed once with unchanged
checkpoints, cohort, and seed; aggregate results were identical. The 3/3
synthetic pass and 1/3 ARC transfer decision are preserved in machine-readable
and Markdown summaries.

The support-grounding stage is registered in
`support_grounded_role_binding_program.md` and recorded under
`support_role_binder_20260810_v1`; the conditional terminal registration and
valid run are `support_grounded_terminal_transfer_program.md` and
`support_role_terminal_20260810_v2`. Their manifests freeze task/family
membership, raw data, checkpoints, environment, arguments, and source hashes.
Per-seed checkpoints, family-stratified reports, per-example terminal outputs,
paired task bootstraps, and exact frozen-tensor audits are retained. Exact
pre-optimization source trees reproduce every manifest hash under
`artifacts/research_snapshots`. An initial terminal result root ending in `v1`
is explicitly superseded: its final padded evaluation minibatch exposed a
missing-role mechanics case before candidate validation scoring. The padding
fix received a regression test, and the complete study was rerun under the
new `v2` manifest and root reported here.

The spatial follow-up is registered in
`support_grounded_spatial_recovery_program.md` and recorded under
`support_spatial_binder_20260810_v1`. Its manifest freezes all 186 exclusions,
18 task assignments, nine structural families, coverage, three synthetic
checkpoints, environment, arguments, and exact source hashes. Per-seed binder
checkpoints, aggregate and family-stratified gates, task/size failure analysis,
and permutation/translation/freeze audits preserve the 0/3 decision. The exact
pre-optimization sources are retained under
`artifacts/research_snapshots/support_spatial_binder_20260810_v1`. No terminal
or selective-operation artifact exists because the registered recovery stop
occurred first.

The deterministic compiler recovery is registered in
`deterministic_support_program_compiler_recovery_program.md` and preserved
under `deterministic_support_program_compiler_20260810_v2`. Its zero-parameter
outputs, family metrics, exact permutation/translation audits, and frozen-core
digests establish the 3/3 recovery result. The compiler-localized terminal
stage is separately registered in
`deterministic_compiler_localized_terminal_program.md` and recorded under
`deterministic_compiler_terminal_20260810_v1`. That manifest freezes the fresh
28/16 task split, all four nonzero arms, three training/evaluation seeds,
datasets, source checkpoint, binders, synthetic cores, environment, and source
hashes. Twelve scalar checkpoints, sixteen evaluation ledgers, per-example
predictions, freeze/alignment audits, the 0/3 summary, and the explicitly
post-hoc coverage/task-bootstrap analysis are retained. Exact pre-optimization
sources for both stages are copied and rehashed under
`artifacts/research_snapshots`. The terminal stop was honored: no causal
action, RL, retuning, full-model fine-tuning, or sealed evaluation was run.

The applicability-first extension is registered in
`applicability_first_support_compiler_program.md` and preserved under
`applicability_support_compiler_20260810_v1`. Its manifest locks all 248
exclusions, 36 fresh eligible tasks, exact four-way family assignments,
signature lattice, thresholds, raw challenge hash, binder/core hashes,
environment, and four source hashes. The summary and failure analysis preserve
record recovery, query coverage, family composition, rule levels, exact
color/D4/replay audits, and three analytic gradient replays. The manifest and
runner explicitly record that query solutions were not loaded. Exact source
copies were independently rehashed under `artifacts/research_snapshots`. No
terminal dataset, checkpoint, or prediction ledger exists because the
support-only gate failed first.

## References

1. François Chollet. *On the Measure of Intelligence.* 2019.
   [arXiv:1911.01547](https://arxiv.org/abs/1911.01547)
2. Ahmed Heakl et al. *Dr.LLM: Dynamic Layer Routing in LLMs.* 2025.
   [arXiv:2510.12773](https://arxiv.org/abs/2510.12773)
3. Ziyue Li, Yang Li, and Tianyi Zhou. *Skip a Layer or Loop It? Learning
   Program-of-Layers in LLMs.* 2026.
   [arXiv:2606.06574](https://arxiv.org/abs/2606.06574)
4. Paweł Batorski et al. *MACRO: Markov Chain Routing of Transformer Layers.*
   2026. [arXiv:2608.05872](https://arxiv.org/abs/2608.05872)
5. Chris Cameron et al. *One Step Forward and K Steps Back: Better Reasoning
   with Denoising Recursion Models.* 2026.
   [arXiv:2604.18839](https://arxiv.org/abs/2604.18839)
6. Grigory Sapunov. *Universal Transformers Need Memory: Depth-State
   Trade-offs in Adaptive Recursive Reasoning.* 2026.
   [arXiv:2604.21999](https://arxiv.org/abs/2604.21999)
7. Hanyu Lin et al. *Tyler: Typed Latent Reasoning for Language Models—When to
   Think, What to Compute, and How Much to Allocate.* 2026.
   [arXiv:2606.16360](https://arxiv.org/abs/2606.16360)
8. Mostafa Dehghani et al. *Universal Transformers.* 2018.
   [arXiv:1807.03819](https://arxiv.org/abs/1807.03819)
9. David Raposo et al. *Mixture-of-Depths: Dynamically Allocating Compute in
   Transformer-Based Language Models.* 2024.
   [arXiv:2404.02258](https://arxiv.org/abs/2404.02258)
