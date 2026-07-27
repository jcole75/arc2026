# Executive summary

The strongest conclusion across the looped-transformer literature is **not that hierarchical recurrence is uniquely effective**. The durable pattern is:

> **A small weight-tied network, trained through a useful portion of its recurrent trajectory, with strong local nonlinear mixing and persistent state, can outperform much larger feed-forward-depth models at fixed parameter count.**

For ARC-AGI-2, however, recurrence alone is insufficient. The current systems still depend heavily on per-task optimization, augmentation, opaque puzzle embeddings, or large candidate ensembles. ARC-AGI-2 particularly stresses symbolic interpretation, composition of interacting rules, and context-dependent application—precisely the cases where merely refining a grid hypothesis tends to fail. ([ARC Prize][1])

My recommended direction is therefore:

> **A recurrent 2D Universal Transformer with TRM-style latent/output states, URM/LoopViT local-global blocks, DRM-style structured denoising, persistent object/program memory, and an explicit executor/verifier/search layer.**

The “plus” matters: the transformer should propose abstractions and transformations, while deterministic machinery checks them against every demonstration.

---

# 1. What the model families actually show

Reported ARC numbers below are **not directly comparable**. Papers differ in data, public versus semi-private evaluation, test-time training, number of augmentations, number of candidate samples, checkpoint ensembles, and whether they report pass@1 or pass@2. ARC Prize explicitly distinguishes self-reported public results from verified semi-private results. ([ARC Prize][2])

| Family                                | Main idea                                                                                                                |                                                                                                          Representative reported result | What the result establishes                                                                                                                                                                                              |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Universal Transformer**             | Repeat one shared attention/MLP block over depth; add recurrent-step encoding and optional Adaptive Computation Time     |                                                                                                      No ARC result in the original work | Established weight-tied depth and dynamic per-token computation. It improved algorithmic generalization and showed that recurrence can provide computational depth without new parameters. ([arXiv][3])                  |
| **General looped transformers**       | Reuse a shallow transformer for many latent computation steps                                                            |                                                     Synthetic reasoning and language-model results approach much deeper untied networks | Effective depth, rather than unique parameters at every depth, is often the important resource. Theory also shows that looped transformers can simulate multi-step reasoning procedures. ([arXiv][4])                    |
| **HRM**                               | Separate slow “high-level” and fast “low-level” recurrent modules; outer refinement; ACT-like halting                    |                               Paper headline around 40% ARC-AGI-1; ARC Prize semi-private verification: **32% ARC-AGI-1, 2% ARC-AGI-2** | Recurrence and task-specific refinement work, but independent analysis found little evidence that the explicit two-level hierarchy is the key ingredient. ([arXiv][5])                                                   |
| **TRM**                               | One tiny shared network alternately updates a latent state (z) and output hypothesis (y)                                 |                                                                        **44.6% ARC-AGI-1, 7.8% ARC-AGI-2**, public two-attempt protocol | A 7M-parameter single recurrent model can outperform the more elaborate hierarchy. Carrying both a latent scratch state and an explicit output state is valuable. ([arXiv][6])                                           |
| **URM**                               | Decoder-style Universal Transformer; 4 tied layers × 8 loops; ConvSwiGLU; truncated backpropagation through loops        |                            Public paper protocol: **53.8% ARC-AGI-1, 16.0% ARC-AGI-2 at pass@1**; ARC-AGI-2 rises to 41.3% at pass@1000 | Provides some of the strongest ablation evidence: recurrence, local convolutional mixing, SwiGLU, and multi-loop gradients all matter substantially. ([ar5iv][7])                                                        |
| **DRM**                               | Train a recurrent model to recover the target from partially corrupted target states over multiple differentiable steps  | ARC-AGI-2 public pass@2: **9.6% versus TRM’s 6.3% without pretraining**; **24.9% versus 21.8%** with NVARC-scale data at 14M parameters | The curriculum and trajectory objective matter independently of the recurrent architecture. DRM is principally a training-method improvement over a TRM-like backbone. ([arXiv][8])                                      |
| **LoopViT**                           | Weight-tied vision transformer combining global attention with depthwise 2D ConvGLU; task-time training and entropy exit |                                                                           18M model: public pass@2 **65.8% ARC-AGI-1, 14.2% ARC-AGI-2** | Strengthens the case for treating ARC as a 2D visual-symbolic problem rather than flattening grids into generic sequences. Results include substantial test-time adaptation. ([arXiv][9])                                |
| **Universal Transformer with Memory** | Recurrent transformer plus persistent learned memory tokens and ACT                                                      |                                 Sudoku-Extreme rather than ARC; memory was necessary for nontrivial performance in the reported setting | Small persistent registers can reduce the number of loops and store intermediate variables. It also exposes initialization problems in learned halting. ([arXiv][10])                                                    |
| **FPRM**                              | Stabilize recurrent depth using pre-norm/residual scaling; halt using fixed-point convergence                            |                                                    Public pass@2 **47.5% ARC-AGI-1, 6.2% ARC-AGI-2**; much stronger Sudoku/Maze results | Better recurrent dynamics and convergence-based halting help long algorithmic execution, but have not yet translated into leading ARC-AGI-2 performance. ([arXiv][11])                                                   |
| **DeepLoop / related stability work** | Normalize shared-weight residual accumulation specifically for repeated visits                                           |                                                                            Language-model improvements; not yet convincing ARC evidence | Repeated use of the same weights changes gradient and residual statistics. Loop-aware normalization is a promising implementation detail, but currently an emerging rather than established ARC component. ([arXiv][12]) |

---

# 2. The main lessons

## 2.1 Weight-tied depth is real; HRM-style hierarchy is optional

Universal Transformers established the basic mechanism: a shared block can apply an input-dependent iterative algorithm. Subsequent theoretical and empirical work shows that a (k)-layer block used for (L) loops can approximate capabilities normally associated with a (kL)-layer untied network, while using far fewer parameters. ([arXiv][3])

The ARC Prize HRM reanalysis is especially informative. A simpler recurrent transformer came within roughly five percentage points of HRM despite using less computation, while increasing the number of outer refinement loops produced much larger gains. Training with recurrent refinement was also more important than merely enabling extra loops at inference. This suggests that HRM’s apparent advantage came primarily from **iterative refinement, deep supervision, data augmentation, and task-specific learning**, not from having separate biologically inspired high- and low-level modules. ([ARC Prize][13])

TRM reaches the same conclusion constructively: retain the recurrence, but collapse the hierarchy into one shared network and two state variables.

## 2.2 Two kinds of state are better than one

TRM carries:

* (y_t): the current explicit answer or grid hypothesis.
* (z_t): a latent scratch state.

The shared model first improves (z) using the input, current answer, and previous scratch state, and then improves (y) using the updated scratch state. Ablations found that two states worked better than one and that one shared network worked better than separate networks. ([arXiv][6])

This is a useful computational decomposition:

* The latent state can represent uncertain rules, object correspondences, counters, or candidate programs.
* The output state provides a stable, externally interpretable hypothesis that can be repeatedly corrected.

A good successor should preserve this decomposition, but generalize (z) into multiple structured memories rather than treating it as one undifferentiated sequence.

## 2.3 Training the recurrent trajectory is more important than adding inference loops

This is arguably the most consistent result across the papers.

TRM found that full backpropagation through its final recurrent window greatly outperformed the one-step gradient approximation inherited from HRM. URM’s removal of truncated backpropagation through loops reduced ARC-AGI-1 pass@1 from 53.8% to 40.0%. DRM improves further by constructing useful intermediate states through target corruption and explicitly training multi-step recovery. ([arXiv][6])

Independent TRM analysis also found that much of the test-time benefit saturated after only a few refinement checkpoints, even though deeper recurrence during training was important. This indicates that recurrence often functions as a **training-time regularizer and iterative representation builder**, rather than an unlimited test-time search procedure. ([arXiv][14])

The design implication is:

> Train through enough loops to assign credit to multi-step reasoning, but do not expect blind additional inference loops to discover fundamentally new rules.

## 2.4 Local 2D mixing and strong nonlinearities are unusually important

URM’s short depthwise convolution after the gated MLP expansion was worth approximately 8.5 ARC-AGI-1 points in its ablation. Replacing SwiGLU with simpler SiLU or ReLU formulations caused still larger losses. At matched compute, its tied 4-layer × 8-loop model substantially outperformed a conventional 32-layer transformer. ([ar5iv][7])

LoopViT independently supports the same conclusion using a more explicitly visual architecture: global attention handles distant relationships and correspondence between grids, while depthwise 2D convolution handles neighborhood structure, boundaries, connected shapes, and repeated local motifs. ([arXiv][9])

For ARC, flattening the grid should therefore be considered an interface convenience, not an architectural assumption. The recurrent block should know which tokens are spatial neighbors.

## 2.5 DRM fixes an important training problem, but not search

A model initialized from an entirely blank or random output must simultaneously discover the rule and construct the answer. DRM makes training easier by sampling partially corrupted versions of the true target and asking the recurrent network to recover the target over several steps. It thereby exposes the network to a continuum of intermediate answer states. ([arXiv][8])

The method is most helpful when the hard part is identifying the transformation and the transformation is then straightforward to apply. The DRM authors report weaker relative behavior on tasks where the rule may be understood but completing the answer requires substantial combinatorial search, path construction, or arrangement. ([arXiv][8])

That distinction is central for ARC-AGI-2:

* **Refinement:** “I have nearly the right output; repair it.”
* **Search:** “There are several plausible object mappings or compositions; explore them.”
* **Execution:** “Apply a known procedure for many exact steps.”

Current recurrent denoisers are strongest at the first and sometimes the third, but weak at explicit branching search.

## 2.6 Adaptive computation remains unsolved

ACT is appealing, but the evidence is mixed:

* In HRM, learned halting was only a few points from fixed-loop computation.
* UTM found that ordinary ACT initialization could collapse into a shallow-computation equilibrium; initializing the model to begin with deep computation was necessary.
* Entropy-based exiting in LoopViT appears useful but can mistake confident wrong answers for completed reasoning.
* Fixed-point residuals in FPRM are a more mechanically grounded signal, but a wrong answer can also be a stable fixed point. ([arXiv][5])

The safest approach is to halt only when **multiple conditions agree**: stable hidden state, stable output, exact demonstration consistency, and calibrated confidence.

## 2.7 Some headline ARC results rely on task-specific lookup and very large ensembles

The most consequential diagnostic finding is that HRM/TRM-style implementations use a learned `puzzle_id` embedding. In an independent TRM analysis, replacing that embedding with a blank or random ID reduced performance to zero. A 1,000-sample vote obtained 40.0% ARC-AGI-1, while a canonical single pass obtained 29.25%. ([arXiv][14])

This does not make the evaluation invalid: ARC demonstrations are available and task-time learning is allowed. But it changes what has been demonstrated. The system can train a task-specific embedding that acts as a key for a learned transformation rather than learning a robust, demonstration-conditioned inference process.

For a general ARC-AGI-2 architecture, the opaque ID should be replaced by a representation **computed from the demonstration pairs themselves**.

---

# 3. Proposed architecture: **ARC-Loop+**

I would define “Transformer+” here as:

> **A recurrent transformer used as the learned proposal and representation engine, augmented by structured memory, a small executable transformation language, deterministic verification, and bounded test-time search.**

## 3.1 State and data representation

For a task with demonstrations
[
D={(x_i,y_i)}*{i=1}^{n}
]
and test input (x**), construct four token classes:

1. **Cell tokens**
   One token per grid cell, retaining row, column, grid identity, color, and valid-size masks.

2. **Object tokens**
   Learned slots initialized from connected components, color regions, bounding boxes, repeated motifs, or learned segmentation. These permit reasoning about “the red object,” “the enclosed region,” or “the shape left of the marker” without repeatedly rediscovering objects from cells.

3. **Persistent memory tokens**
   Approximately 8–32 recurrent registers for counters, correspondences, selected objects, inferred dimensions, and partial plans. This borrows the useful part of UTM without depending on its halting mechanism.

4. **Program tokens**
   A small sequence representing candidate operations or relations. These need not always form a complete symbolic program; they can begin as latent operation slots and become discrete only at the executor interface.

The system carries the following recurrent state:

[
S_t=(Y_t,Z_t,O_t,M_t,P_t)
]

where:

* (Y_t): current output-grid distribution,
* (Z_t): dense latent scratch state,
* (O_t): object representations,
* (M_t): persistent registers,
* (P_t): candidate transformation/program state.

Crucially, there is **no puzzle-ID embedding**. A task representation is computed by a permutation-invariant set encoder over the demonstration pairs.

## 3.2 Tied local-global recurrent block

Use a 3- or 4-layer tied block, approximately (d=384)–512, repeated for 8–24 macrosteps.

Each layer contains:

* global multi-head attention over cells, objects, memories, programs, and demonstration summaries;
* cross-grid attention between corresponding demonstration inputs and outputs;
* 2D depthwise **ConvSwiGLU** applied to cell tokens;
* an ordinary SwiGLU path for non-spatial object, memory, and program tokens;
* pre-normalization with learned residual scaling or damping;
* recurrent-step and operating-mode embeddings;
* reinjection of the encoded demonstrations and test input at every loop.

This combines the strongest URM and LoopViT ablations with the recurrent stability lessons from FPRM and recurrent-depth language models. ([ar5iv][7])

## 3.3 Alternating THINK and WRITE microsteps

Rather than separate HRM networks, reuse the same tied block with different mode tokens:

[
(Z_{t+1},O_{t+1},M_{t+1},P_{t+1})
=================================

F_\theta(E,Y_t,Z_t,O_t,M_t,P_t;\text{THINK},t)
]

[
Y_{t+1}
=======

F_\theta(E,Y_t,Z_{t+1},O_{t+1},M_{t+1},P_{t+1};\text{WRITE},t)
]

This preserves TRM’s successful two-state decomposition while permitting richer internal structure.

A weak form of hierarchy can be introduced through **update frequency rather than separate parameters**:

* output and cell states update every loop;
* object state updates every second loop;
* program and persistent memory update every two to four loops.

That provides multiple timescales without paying for two networks or assuming HRM’s hierarchy is intrinsically useful.

## 3.4 Two complementary output routes

### Route A: direct grid transduction

A denoising head predicts the output cell distribution directly. This route is suited to:

* visual completion,
* texture and pattern continuation,
* fuzzy segmentation,
* local copying,
* geometrically obvious transformations.

### Route B: executable transformation induction

A program head proposes a short sequence in a constrained grid-transformation language, for example:

* select/filter objects,
* compute relations,
* recolor,
* copy or move,
* rotate/reflect/translate,
* crop or extend,
* tile or repeat,
* count and construct,
* draw lines, paths, boxes, or intersections,
* compose previously inferred operations.

A deterministic executor runs the program on every demonstration input. Invalid programs or programs that fail even one demonstration receive zero verification score.

Inductive program synthesis and direct transduction have been shown to solve substantially different subsets of ARC tasks, making the combination more compelling than committing to either alone. ([arXiv][15])

The two routes should share the recurrent state:

* The direct route supplies perceptual object hypotheses to the program route.
* The program route supplies exact relational and execution constraints to the direct route.
* Agreement between them is a strong candidate-ranking signal.

---

# 4. Training recipe

## Stage 1: task-agnostic visual and object pretraining

Train the 2D encoder and object slots on transformations such as:

* component extraction,
* bounding boxes,
* symmetry axes,
* relative positions,
* containment,
* repetition,
* object matching,
* color permutation,
* connected-path prediction.

The target is not to teach a fixed ARC ontology. It is to make common visual relations inexpensive to represent.

## Stage 2: structured DRM curriculum

Use DRM’s target-corruption idea, but extend corruption beyond independent masked cells.

Sample a corruption level and apply a mixture of:

* cell masking,
* incorrect colors,
* missing or duplicated objects,
* displaced regions,
* incomplete repetitions,
* wrong rotations or reflections,
* incorrect output dimensions,
* partially applied programs.

Then train the recurrent trajectory to recover the correct target over several steps.

This should include three starting-state distributions:

1. **Target-corrupted states**
   The easiest curriculum and the core DRM mechanism.

2. **Fully blank states**
   Ensures the model can operate under the true inference initialization.

3. **On-policy erroneous states**
   Save intermediate mistakes made by earlier model checkpoints and train recovery from them. This reduces the mismatch between synthetic target corruption and the model’s actual failure distribution.

The last category is important: a model’s own mistakes will rarely resemble uniformly masked ground truth.

## Stage 3: multi-loop credit assignment

A reasonable starting configuration would be:

* 8 recurrent loops during initial training;
* first 2 loops as no-gradient warm-up;
* full backpropagation through the final 6 loops;
* randomized total horizon between roughly 6 and 16 loops;
* detached outer windows for very long rollouts;
* randomly positioned intermediate supervision, not supervision after every single loop.

This combines URM’s moderate truncated-backpropagation result with DRM’s evidence that longer gradient windows are particularly valuable for denoising trajectories. ([ar5iv][7])

Avoid HRM’s one-step gradient approximation as the default. It is cheaper, but the TRM ablation showed a large performance penalty on algorithmic tasks. ([arXiv][6])

## Stage 4: multi-objective training

One possible objective is:

[
\begin{aligned}
\mathcal L ={}&
\mathcal L_{\text{grid}}
+\lambda_d\mathcal L_{\text{demo-LOO}}
+\lambda_e\mathcal L_{\text{equivariance}}\
&+\lambda_p\mathcal L_{\text{program-execution}}
+\lambda_o\mathcal L_{\text{object-relations}}
+\lambda_c\mathcal L_{\text{cross-route-consistency}}
+\lambda_h\mathcal L_{\text{halting-calibration}}.
\end{aligned}
]

Where:

* **Grid loss:** exact target-cell prediction.
* **Demo-LOO loss:** hide one demonstration output and predict it from the remaining pairs.
* **Equivariance loss:** predictions must transform consistently under rotations, reflections, translations, and color permutations.
* **Program-execution loss:** executed program must reproduce all demonstration outputs.
* **Object-relation loss:** correspondence, containment, relative position, count, and symmetry.
* **Cross-route consistency:** direct-grid and program-executed outputs should agree.
* **Halting calibration:** stopping should predict actual correctness, not merely low entropy.

Use exponential moving averages. URM’s optimizer experiments suggest Muon can accelerate convergence, although it did not raise the final performance ceiling; a practical setup would use Muon for large matrix parameters and AdamW or AdamAtan2 for embeddings, normalization parameters, and scalars. ([ar5iv][7])

## Stage 5: synthetic data without generator leakage

Synthetic ARC data is clearly useful: the 2025 ARC competition’s strongest private solution used synthetic data and recursive-refinement components, reaching approximately 24% on the private ARC-AGI-2 set. ([ARC Prize][16])

But evaluation should split data by:

* generator family,
* transformation grammar,
* object vocabulary,
* composition template,
* required program depth,

rather than randomly splitting generated instances from the same generator. Otherwise the model may learn generator recognition rather than abstraction.

---

# 5. Test-time operation

## 5.1 Derive the task state from demonstrations

Encode all demonstration pairs, and perform leave-one-demonstration-out prediction before touching the test input. This produces both:

* a task representation,
* an internal estimate of whether the inferred rule actually generalizes across demonstrations.

No static task ID is needed.

## 5.2 Constrained test-time adaptation

Adapt only a small subset of parameters:

* task tokens,
* low-rank adapters,
* object-slot initialization,
* recurrent residual scales,
* possibly program-head fast weights.

Optimize demonstration reconstruction, leave-one-out accuracy, and equivariance consistency. Updating the entire recurrent core risks memorizing the few demonstrations and destabilizing pretrained reasoning dynamics.

## 5.3 Bounded proposal search

Instead of relying on pass@1000, generate perhaps 8–32 meaningfully diverse candidates using:

* different corruption masks,
* different recurrent horizons,
* alternative object decompositions,
* different program beams,
* dihedral and color-permutation views,
* small latent-state perturbations.

The goal is **structured diversity**, not thousands of nearly identical stochastic samples.

## 5.4 Deterministic verification and ranking

A candidate should be scored by:

1. exact execution on every demonstration;
2. leave-one-out demonstration consistency;
3. agreement between direct and program routes;
4. consistency under inverse-transformed augmented views;
5. program validity and minimum description length;
6. recurrent fixed-point stability;
7. calibrated model confidence.

Candidates that fail demonstration execution should be rejected regardless of neural confidence.

Because ARC accepts two answers, return the two highest-scoring candidates that are also meaningfully nonredundant—for example, candidates arising from different object mappings or program structures.

## 5.5 Conservative adaptive halting

Stop a recurrent trajectory only when all of the following hold:

[
|S_t-S_{t-1}| < \epsilon,
]

the output has remained unchanged for several loops, all demonstration reconstructions are exact, the executor/verifier is satisfied, and the correctness head is well calibrated.

A low fixed-point residual should be treated as evidence that the model has finished changing its mind—not evidence that its answer is correct.

---

# 6. What I would test first

A clean ablation ladder would isolate each claimed contribution:

| Experiment | Addition                                                          |
| ---------- | ----------------------------------------------------------------- |
| A0         | Four-layer tied Universal Transformer, 2D positions, no puzzle ID |
| A1         | TRM-style separate (Y) and (Z) states                             |
| A2         | 2D ConvSwiGLU local-global block                                  |
| A3         | Six-step recurrent gradient window and residual stabilization     |
| A4         | Structured DRM curriculum                                         |
| A5         | Object slots and persistent memory registers                      |
| A6         | Program head plus deterministic executor                          |
| A7         | Leave-one-out task adaptation                                     |
| A8         | Verifier-guided 8–32 candidate search                             |

## 6.1 Implementation and evidence audit, 2026-07-20

The ladder above has **not** been run as a clean A0→A8 cumulative ablation.
Several mechanisms are present in the current DRM fork, several have only
small local screens, and four of the proposed additions remain absent. It is
important not to treat a nearby mechanism as a completed experiment.

| Experiment | Current status | What was actually tested | What remains missing |
| ---------- | -------------- | ------------------------ | -------------------- |
| A0 | Partial baseline | The ID-free DRM uses a weight-tied two-layer recurrent block, a 30×30 flattened grid, RoPE, and a demonstration-derived task prefix instead of a puzzle-ID table. Widths 512–1,536 and recurrent windows 2/4/6 were tested on GH200. | This is not the specified four-layer Universal Transformer and RoPE is applied to the flattened sequence rather than explicit row/column 2D positions. No tied-versus-untied equal-FLOP baseline was run. |
| A1 | Implemented, not isolated | `RecurrentState` contains a decoded answer state (`decode_latent`, analogous to \(Y\)) and an undecoded scratch state (`scratchpad_latent`, analogous to \(Z\)). All current DRM scaling runs use both states. | There is no matched A0 single-state versus A1 two-state causal ablation in the current experiment set. |
| A2 | Implemented and tested locally and on GH200 | `SpatialConvSwiGLU` inserts a zero-initialized 3×3 depthwise convolution into the expanded SwiGLU path while retaining global attention. On the 12k local screen it improved pass@2 from 6/24 to 8/24 and pass@32 from 8/24 to 10/24. | The local gain did not transfer to the pretrained 1,024×2 GH200 checkpoint: pass@2 fell from 11.03% to 10.26% and pass@1000 from 17.95% to 14.87%. A cheaper hidden-channel placement and true pretraining with the spatial block were not tested. |
| A3 | Recurrence tested; stabilization absent | The 512/768×2/4/6 factorial backpropagated through the configured recurrent window. At width 768, four cycles was best: 10.77% pass@2 and 18.72% pass@1000; six cycles fell to 8.72% and 16.41%. | The proposed loop-specific residual stabilization was not implemented. A six-step window by itself is therefore not a completed A3 test, and a 1,024×4 cell is still missing. |
| A4 | Original DRM curriculum only | Pretraining uses the DRM cosine denoising schedule with uniform token corruption and 16 denoising steps. This is a useful trajectory curriculum and is active in the GH200 runs. | The proposed structured corruptions—object/component masks, boundary damage, swaps, broken paths, relational corruption, and on-policy recurrent errors—were not implemented or evaluated. |
| A5 | Persistent-prefix proxy tested; object slots absent | A zero-initialized persistent-prefix memory was tested. It improved the 12k local screen from 6/24 to 8/24 pass@2 and 8/24 to 12/24 pass@32. | The gain failed on the pretrained 1,024×2 GH200 checkpoint: 9.23% versus 11.03% pass@2 and 14.10% versus 17.95% pass@1000. These prefix registers are not object slots; no object discovery, slot binding, or slot persistence experiment exists. |
| A6 | Not implemented | The repository contains target-independent feature heads and external ARC program-solving work elsewhere in the project. | The DRM model has no program decoder, executable DSL, deterministic executor in its recurrent loop, or executor-consistency training loss. External Giotto/NVARC code is not an A6 DRM result. |
| A7 | Mechanism present, not isolated | Training batches construct leave-one-out support sets by excluding the current transformed row, and held-out queries receive only companion training demonstrations. Full-weight TTT and the ID-free support encoder therefore use leave-one-out task evidence. | There is no matched incremental A6→A7 experiment, no explicit demonstration-fit gate, and no isolated comparison against a non-LOO adaptation policy under the same pretrained checkpoint. |
| A8 | Partial infrastructure; validation in progress | AIRV already produces up to 1,000 views and aggregates candidates by voting. Ranked-candidate diagnostics and target-independent critics exist. A mask-aware post-TTT RL policy and inference ablation were running on one GH200 at this snapshot. | Voting is not verifier-guided search. There is not yet a completed learned correctness verifier, diversity-aware 8–32 branch search, executor-backed rejection, or calibrated top-two selector result. |

The practical summary is:

* A1 and the leave-one-out mechanism in A7 are present in the default model,
  but neither was isolated as a clean ladder step.
* A2 and the persistent-memory half of A5 received the strongest tests. Both
  showed local gains at 12k TTT and then regressed on the matched pretrained
  1,024×2 GH200 transfer, so neither is promoted.
* A3 established a recurrence sweet spot near four at width 768, but did not
  test the proposed residual stabilization.
* A4's structured curriculum, A5's object slots, A6, and the full A8 system
  remain genuinely untested.

The second corrected local recurrence sweep also completed. It forced
`L_cycles=1` during all 12,000 TTT steps for both the two-cycle- and
four-cycle-pretrained width-512 checkpoints, then evaluated each adapted model
at 1/2/3/4/6/8/12 inference cycles. One-cycle TTT was faster—about 44 minutes
for either source checkpoint—but worse:

* the two-cycle-pretrained source reached at most 12/24 pass@2 and 15/24
  pass@32 after one-cycle TTT, versus 14/24 and 17/24 when TTT used two cycles;
* the four-cycle-pretrained source reached at most 11/24 pass@2 and 15/24
  pass@32 after one-cycle TTT, versus 13/24 and 17/24 when TTT used four
  cycles; and
* adding inference cycles after under-recurrent TTT did not recover the lost
  quality and generally reduced dense accuracy.

This distinguishes cheap inference recurrence from gradient-window recurrence:
training with at least two recurrent updates was useful even though six to
eight fixed-weight inference updates were sometimes best afterward. It also
weakens the case for immediately training a nominal "no-recurrence" model.

## 6.2 Support-diffmap status and the free-GH200 test

The support-diffmap idea is also **not** represented by the completed GH200
architecture transfers. It augments each demonstration pair with a learned
input→output transition embedding and a binary changed-cell channel before the
support encoder's 2D convolution. This is different from both
`SpatialConvSwiGLU` and the target-independent query change-map auxiliary.

The only completed support-diffmap evidence is from zero-pretraining local
screens:

* on the first 24-task, 2,000-step screen it found 2/24 pass@32 candidates
  while control found none;
* on the disjoint 24-task confirmation both arms were 0/24 through pass@32,
  and diffmap reduced dense accuracy from 0.51020 to 0.29988; and
* it was therefore correctly withheld from the default generator, but these
  runs do not answer whether pretrained features make demonstration
  transitions useful during full TTT.

One GH200 was idle at this snapshot, while the other was running the mask-aware
RL inference ablation. The most controlled use of the idle worker is a
**pretrained support-diffmap transfer**, not another zero-pretraining screen:

1. Start from the raw 768×4 step-20,000 pretraining checkpoint, the strongest
   completed width/recurrence cell.
2. Expand the support encoder in a function-preserving way: copy all compatible
   weights, zero the new first-convolution input channels, and initialize the
   transition embedding so the derived checkpoint exactly matches the parent
   before TTT.
3. Run the same 20,000-step full-weight TTT at batch 160 with EMA 0.999, then
   the same AIRV-1000 suite.
4. Compare directly with the existing 768×4 control at 10.77% pass@2 and
   18.72% pass@1000, including solved-task complementarity and candidate ranks,
   not only dense accuracy.
5. Only if this transfer is positive should diffmap be included during a fresh
   pretraining run; transfer-TTT and from-scratch architecture training answer
   different questions.

This experiment is higher priority than immediately composing A2+A5 or
building a 1,024×4 model because it tests a distinct, cheap, previously local
signal against the strongest completed checkpoint. It should remain a single
addition: do not combine diffmap with query attention, spatial SwiGLU, memory,
or a new curriculum in the same arm.

Relevant evidence and implementation:

* completed width/recurrence tables and local screens:
  `docs/RESULTS_2026_WRITEUP.md`;
* support encoder and separate \(Y/Z\) states:
  `drm/DenoisingRecursionModels/models/recursive_reasoning/rm.py`;
* local-global block:
  `drm/DenoisingRecursionModels/models/layers.py`;
* mask-aware RL/verifier utilities:
  `drm/DenoisingRecursionModels/models/drm_rl.py` and
  `drm/DenoisingRecursionModels/train_drm_rl.py`; and
* completed 1,024 architecture-transfer summary:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1024_c2_pretrained_arch_ttt20k_airv1000_20260720/summary.json`.

## 6.3 Token-weight sharing requires pretraining

The model has three vocabulary-shaped matrices with compatible dimensions:

1. the clean/input token embedding;
2. the noisy-target/label token embedding; and
3. the output vocabulary projection.

The new `token_weight_sharing` setting supports `none`, `input_label`, and
`input_label_output`. The last mode aliases all three parameters to one shared
matrix. This is separate from recurrent block weight tying: it asserts that
clean grid tokens, corrupted output tokens, and decoded output colors should
use the same semantic basis.

The intended local experiment does **not** answer whether this inductive bias
helps pretraining. It loads an already pretrained untied width-512 checkpoint,
averages the existing input, label, and output matrices, aliases them, performs
one-cycle TTT, and evaluates one-cycle inference. That is a deliberately harsh
post-pretraining retrofit: any loss can come from collapsing three specialized
matrices rather than from weight sharing itself.

The first local tied-weight queue exited with
`prerequisite stopped without a done marker` because the completed
one-cycle-TTT sweep wrote its summary but not the marker expected by
`queue_local_gh200_w512_tttc1_token_sharing.sh`. It was subsequently relaunched
as tmux session `drm_local_w512_tttc1_tied_20260720`. At the 13:57 CDT
snapshot, the width-512, two-cycle-pretrained source was at approximately
7,700/12,000 one-cycle TTT steps. No tied local metric should be reported until
that queue writes and validates its summary.

The correct GH200 experiment must tie the matrices from initialization:

1. Use the width-768, four-recurrence ID-free support configuration, which is
   the strongest completed control.
2. Set `arch.token_weight_sharing=input_label_output` before model
   initialization.
3. Run the same 20,000 pretraining steps at batch 128 on the same
   2.4-million-family seed-42 80/15/5 mixture.
4. Preserve the tie through 20,000 full-weight TTT steps at batch 160 with EMA
   0.999. Do not force one-cycle TTT; the completed local result shows that an
   under-recurrent TTT window loses quality.
5. Run the same AIRV-1000 evaluation and compare with the existing untied
   768×4 control: 7.69% pass@1, 10.77% pass@2, 12.56% pass@5, 13.33%
   pass@10, 16.41% pass@100, and 18.72% pass@1000.
6. Verify parameter aliasing in the saved pretraining and adapted checkpoints,
   not merely in the freshly constructed model.

The tied-pretraining arm and the support-diffmap transfer must remain separate.
The tied experiment set is:

1. tied 768×1 pretraining → matched TTT → AIRV-1000;
2. tied 768×2 pretraining → matched TTT → AIRV-1000;
3. tied 768×4 pretraining → matched TTT → AIRV-1000; and
4. tied 1536×1 pretraining → matched TTT → AIRV-1000.

The separate pretrained 768×4 support-diffmap transfer receives the same
matched TTT and AIRV evaluation.

Weight sharing goes first because its scientifically valid test cannot reuse an
existing checkpoint. The 1536×1 arm repeats the widest completed condition
with half as many recurrences and directly tests the observed width-over-loop
trend against the existing untied 1536×2 cell. Diffmap can initially be tested
as an identity-preserving transfer. Combining these changes would make any
result uninterpretable.

The first queue was launched on GH200 `192.222.56.189` at 14:06 CDT on July
20, 2026, in tmux session `drm_tied_scaling_then_diffmap`. Its execution order
is tied 768×4, tied 1536×1, then diffmap 768×4. A guarded tmux session named
`drm_tied_768_c1_c2_followup` waits for the first session to release the GPU,
then runs tied 768×1 and tied 768×2 without overlap. Their shared group ID is
`drm_tied_scaling_then_diffmap_20kpre_20kttt_airv1000_20260720`. The first
active W&B run is
`drm_tied_scaling_then_diffmap_20kpre_20kttt_airv1000_20260720_w768_c4_tied_pretrain`.
All queued arms use pretraining batch 128 where applicable, TTT batch 160, and
AIRV evaluation batch 2048. Before launch, 13 focused local and GH200-side
tests passed, including explicit parameter-alias checks, checkpoint
load-and-retie behavior, and zero-channel identity preservation for the
expanded diffmap convolution.

Each experiment should report:

* canonical pass@1 with no augmentation;
* official two-answer score;
* scores at candidate budgets 1, 8, and 32;
* no-test-time-training and test-time-training variants;
* wall-clock time, FLOPs, and cost per task;
* public and verified semi-private performance;
* performance with all task IDs removed;
* held-out generator-family and held-out composition results;
* accuracy as a function of recurrent steps;
* demonstration-fit rate versus actual test accuracy.

Run matched 7M, 14M, and roughly 25M variants, plus an untied feed-forward-depth baseline at equal FLOPs. That would separate the benefits of recurrence, data, architecture, and inference budget.

## 6.4 Recurrent Layer Model: routed recurrent depth

### Verdict

The Recurrent Layer Model idea is worth testing, with one important change:
the optional layer should be routed during pretraining, not selected only by a
head trained after pretraining. The clean formulation is an always-active
**anchor block** plus a bank of seven **optional recurrent blocks**. Only the
anchor and one optional block are active for a task, and that pair is reused
through all DRM THINK and WRITE recurrences.

This is conditional parameter capacity, not an ordinary eight-layer model. It
stores eight blocks but uses approximately two blocks of transformer compute
per recurrence. It combines three established ideas without being identical
to any of them:

* Universal Transformers repeatedly reuse a block across depth [3].
* Stochastic depth and LayerDrop train subnetworks by varying the active
  layers [17, 18].
* Switch Transformers and Mixture-of-Depths learn sparse routing while
  controlling active compute [19, 20].

For this project, `RLM` is an overloaded acronym because it is also used for
recurrent or recursive language models. **Routed Recurrent Layer Model
(R²LM)** is a more specific working name.

### Architecture

Let `A` be the anchor block, let `E_1 ... E_7` be optional blocks, and let
`r_phi` be the router. For task representation `s`, query representation `q`,
and recurrence metadata `m_t`, the router produces

\[
    p(j \mid s,q,m_t)=\operatorname{softmax}(r_\phi(s,q,m_t)).
\]

For a selected route `j`, one recurrent block call becomes

\[
    u_t=A_\theta(h_t+i_t+e_t), \qquad
    h_{t+1}=E_{j}(u_t+e_{j,t}),
\]

where `i_t` is the existing DRM input/state injection, `e_t` is the recurrent
step/THINK/WRITE conditioning, and `e_{j,t}` is an optional route-role
embedding. In the current implementation this can replace
`RecurrentBlock([Layer, Layer])` without changing the surrounding two-state
DRM algorithm: every call that currently runs two layers instead runs the
anchor followed by the selected expert.

The selected route should initially be **constant for an ARC task** across
all its demonstrations, queries, recurrent steps, and augmented views. A
different route per recurrence is more expressive, but it turns the model
into a learned program over experts and makes credit assignment, compilation,
and interpretation much harder. It is a second-generation experiment.

The router input should start small and task-centered:

1. the support-set task vector;
2. a pooled clean-query embedding;
3. diffusion/noise level; and
4. optionally the THINK/WRITE mode and recurrence index.

The task vector is the most important feature. ARC provides demonstrations at
inference time, so route selection need not be guessed solely from an opaque
query encoding.

### Weight tying

Weight tying makes sense at three different levels, but fully tying all eight
blocks would erase the reason to route:

* **Always tie across recurrence.** The chosen `A -> E_j` pair reuses the same
  parameters at every recurrent step.
* **Tie token semantics.** Share clean-input, noisy-label, and output token
  matrices using `token_weight_sharing=input_label_output` if the ongoing
  tied-pretraining experiment is positive.
* **Partially tie the expert bank.** A parameter-efficient R²LM can give every
  optional layer a shared transformer base plus a small route-specific LoRA,
  adapter, FiLM/norm, or ConvSwiGLU delta. This lets all routes benefit from
  every batch while preserving specialization.

Two variants are useful:

1. **R²LM-Full:** one anchor and seven distinct optional transformer blocks.
   This is the clearest conditional-capacity experiment.
2. **R²LM-Adapter:** one anchor, one shared optional base, and seven
   route-specific low-rank/local adapters. This is the preferred stability and
   parameter-efficiency variant.

If every optional block is exactly tied and receives no route embedding or
adapter, all routes compute the same function and the selector is vacuous.

### Why uniform batch-random selection is not sufficient

Uniformly selecting one optional layer per batch is a good bootstrap and a
valid stochastic-subnetwork regularizer, but it has four problems as the full
training method:

1. the anchor receives every update while each expert receives only about
   one-seventh as many;
2. routes are uncorrelated with task properties, so optional layers tend
   toward redundant generalists rather than specialists;
3. a post-hoc router has no natural target unless every layer is evaluated on
   the same examples; and
4. one route for an entire mixed-task batch is the wrong granularity for ARC.

Use balanced random routing during bootstrap, preferably cycling experts over
gradient-accumulation microbatches so every expert is updated regularly. Route
by task rather than by physical batch whenever a batch contains multiple task
families.

### Training the router during pretraining

The recommended method is periodic counterfactual supervision.

#### Phase 1: balanced random bootstrap

For the first 10–20% of pretraining, sample optional experts uniformly and do
not allow learned hard routing. Train the anchor, experts, DRM state dynamics,
and shared output head. Detach the task vector before the router initially so
router gradients cannot distort the support encoder before useful expert
differences exist.

#### Phase 2: expert tournaments

Every 16–32 optimizer steps, take a small calibration subbatch and run the
same state, noise mask, and examples through all seven optional experts. For
each task compute a counterfactual loss `ell_j`, preferably from
leave-one-demonstration-out prediction plus normal denoising loss. Define a
soft oracle target

\[
    q_j=\operatorname{softmax}(-\ell_j/\tau)
\]

and train the router with `KL(q || p)`. These tournament batches cost more,
but at frequency 1/32 the added average compute is modest and, unlike a
post-hoc selector, they provide direct evidence about every route.

The total objective can be

\[
  L=L_{DRM}+\lambda_r KL(q\|p)
    +\lambda_b K\sum_j(\bar p_j-1/K)^2+\lambda_z L_{router-z}.
\]

The balance term prevents early route collapse; it should decay later so real
specialization is not forced back toward uniform usage. A loss-free moving
router bias is another option. Router logits and losses should remain in
float32 even when the trunk uses bfloat16.

#### Phase 3: learned top-1 routing with exploration

After the router predicts tournament winners better than chance, use its top-1
choice on ordinary batches. Retain epsilon exploration, annealing from roughly
0.25 to 0.05, plus a minimum expert-usage floor. Continue tournament batches
through the end of pretraining to prevent self-confirming collapse: without
counterfactual probes, an expert that is no longer selected cannot demonstrate
that it has become better.

Straight-through Gumbel routing or REINFORCE can train a selector using only
the chosen path, but both give noisier credit assignment here. A fully soft
mixture is differentiable but executes all seven experts on every batch. The
periodic-tournament method is the better first implementation.

### Test-time routing and TTT

At inference, do not trust the router head alone. ARC demonstrations provide a
cheap task-specific validation set:

1. let the router nominate the top two or three experts;
2. score those experts by leave-one-out demonstration reconstruction;
3. select one expert for the task;
4. freeze the route during full-weight TTT; and
5. optionally retain candidates from the runner-up route as a small,
   structured ensemble.

Scoring all seven experts on the demonstrations is also practical and gives
an **oracle-of-seven** diagnostic. If the best expert per task is much better
than the mean expert but the router cannot recover that gain, the architecture
has useful specialization and routing is the bottleneck. If the oracle is no
better than a single expert, the bank has learned redundant copies and no
selector can rescue it.

The first version should freeze route identity during TTT. Allowing the router
to switch experts while weights are adapting makes the optimization target
nonstationary. Later, a soft top-2 route or a route sequence over recurrent
steps could be adapted with a much smaller learning rate.

### Main risks and mitigations

| Risk | Consequence | Mitigation |
| --- | --- | --- |
| Expert starvation | Some optional layers never become useful | Balanced bootstrap, usage floor, periodic tournaments |
| Expert redundancy | Eight stored blocks behave like noisy replicas | Task-conditioned routing, route adapters, pairwise disagreement and oracle-gain measurement |
| Anchor dominance | The anchor solves everything; experts add little | Limit anchor capacity, use route residual scaling, and measure anchor-only inference |
| Router collapse | One expert receives nearly every task | Decaying balance loss or moving expert biases, epsilon exploration |
| Batch-level routing | Route reflects batch composition rather than task | Route by task/support set and keep the route across its views |
| Routing/TTT mismatch | Selected expert changes during adaptation | Select with leave-one-out support loss, then freeze the route |
| Apparent gains from extra parameters | Conditional model wins only because it stores more weights | Report active-FLOP-matched and total-parameter-matched baselines |
| Fixed expert cannot compose skills | A task needs different operations at different steps | Test step-dependent routing only after fixed-task routing succeeds |

### Compute-matched experimental ladder

The prior width/recurrence charts show why this experiment needs two matching
axes. R²LM has roughly two-layer active compute but up to eight-layer parameter
capacity.

1. **R0: DRM control.** The current two-layer recurrent block.
2. **R1: random R²LM.** Anchor plus seven full experts, balanced uniform route,
   no learned selector.
3. **R2: post-hoc router.** Freeze R1 and train a support-encoder route head on
   counterfactual expert labels. This directly tests the original proposal.
4. **R3: joint router.** Tournament-supervised router during pretraining.
5. **R4: adapter-tied R²LM.** Shared optional base plus seven route adapters.
6. **R5: dense parameter control.** A wider or deeper dense model with similar
   total parameters, reported separately from the active-FLOP comparison.

Start with width 512 and the same recurrent schedule, because eight full
768-wide blocks substantially increase checkpoint and optimizer memory despite
activating only two. A 5k-pretraining/5k-TTT AIRV-32 screen is enough to
validate mechanics, expert diversity, and router learnability; a result claim
still requires the full 20k/20k/AIRV-1000 protocol.

Log at minimum:

* wall time and measured FLOPs per stage;
* route frequency, entropy, and changes over training;
* loss and ARC accuracy for every expert;
* oracle-of-seven versus router-selected versus random-expert accuracy;
* router regret, `loss(selected) - min_j loss(j)`;
* pairwise candidate disagreement and generator-family specialization;
* anchor-only accuracy; and
* pass@1, pass@2, pass@32, and pass@1000 at identical candidate budgets.

The decisive gate is specialization. Proceed to a full run only if the
oracle-of-seven meaningfully beats both the mean expert and DRM control, and
the learned router recovers a substantial part of that oracle gap without
collapsing usage. Otherwise the extra layers are dormant parameter storage,
not useful conditional reasoning capacity.

### Implementation status, 2026-07-20

R²LM is implemented in the DRM codebase. The implementation includes:

* `RoutedRecurrentBlock`, with one always-active anchor and sparse dispatch to
  one of seven optional experts;
* a full eight-block variant with distinct expert weights;
* a tied variant with one shared optional block plus seven zero-initialized
  low-rank adapters and route embeddings;
* task/query-conditioned router logits, balanced random bootstrap, hard top-1
  routing, epsilon exploration, and a straight-through selected-gate gradient
  whose forward value is exactly one;
* router balance, z-loss, entropy, confidence, and per-route usage metrics;
* periodic counterfactual tournaments during pretraining, with identical RNG
  state for every expert and soft targets derived from per-example denoising
  loss;
* batch or per-example random routing, exact per-example route overrides, and
  `arch.routed_forced_expert` for controlled expert/oracle evaluation; and
* fully shared input, label, and output token weights in all supplied R²LM
  configurations.

The main implementation files are:

* `drm/DenoisingRecursionModels/models/recursive_reasoning/rm.py`;
* `drm/DenoisingRecursionModels/models/losses.py`;
* `drm/DenoisingRecursionModels/pretrain.py`; and
* `drm/DenoisingRecursionModels/tests/test_routed_recurrent_layers.py`.

Three pretraining configurations are available:

| Configuration | Stored recurrent blocks | Active blocks | Routing |
| --- | ---: | ---: | --- |
| `cfg_pretrain_support_idfree_w512_c4_r2lm_full` | 8 | 2 | joint learned router plus tournaments |
| `cfg_pretrain_support_idfree_w512_c4_r2lm_tied` | 2 full blocks plus 7 adapters | 2 | joint learned router plus tournaments |
| `cfg_pretrain_support_idfree_w512_c4_r2lm_random` | 8 | 2 | one uniform random expert per batch |

Matched full and tied TTT/AIRV configurations are also present. Compilation is
disabled for these initial configurations because sparse per-example dispatch
uses dynamic expert partitions; eager execution avoids hidden recompilation
and graph-break costs until the routing kernels are profiled.

The complete local test suite passes (`89 passed`). CUDA forward/backward
smoke tests passed for both variants, including finite router gradients. At
the actual width-512, 30×30, four-recurrence production shape with batch one:

| Variant | Parameters | Peak allocated CUDA memory | Smoke forward/backward |
| --- | ---: | ---: | ---: |
| Full eight-block R²LM | 27,748,201 | 426 MiB | 0.460s |
| Tied-adapter R²LM | 7,530,345 | 365 MiB | 0.057s |

These timings are single warm smoke measurements on the local RTX 3090, not
benchmark results. They do confirm that only the selected expert participates
in the active path and that both production-shaped models fit comfortably.

#### First long-run protocol, launched 2026-07-20

The initial 130-task worker
`local_r2lm_full_ttt24k_airv1000_20260720` stopped at the first tournament
after router warmup. Tournament ACT counters were created on CPU while labels
were on CUDA. The device bug was fixed and exercised with a real
all-seven-expert CUDA tournament. Because the original runner had no periodic
optimizer/EMA recovery state, its first 2,000 steps were not recoverable.

The replacement run is
`local_arc1_easy_r2lm_full_ttt24k_airv32_20260720`. It uses the same
`arc1_easy24_aug32` distribution as the earlier local architecture screens,
which gives a more interpretable first comparison than changing both the model
and task distribution at once. It starts from a deterministic step-zero
initialization, performs 24,000 full-weight optimizer steps, preserves EMA
checkpoints at steps 12,000 and 24,000, and automatically runs AIRV-32 on both.
The 12,000-step result is directly aligned with the earlier random-init local
control; the 24,000-step point measures whether the larger conditional model
benefits from longer fitting. This is still a zero-broad-pretraining
architecture test and must not be presented as a pretrained comparison.

The router uses random balanced bootstrap for its first 2,000 training calls.
After warmup it receives counterfactual all-seven-expert tournament targets
every 32 optimizer steps on a probe batch of eight, while ordinary steps use
learned top-1 routing with 5% exploration. Input, noisy-label, and output token
matrices are fully tied.

Production-shaped batch probes selected the following settings on the local
RTX 3090:

| Stage | Selected batch | Measured performance | Selection evidence |
| --- | ---: | ---: | --- |
| Full-weight training | 80 | 57.0 examples/s | 20.51 GiB reserved; batch 88 gave effectively no throughput gain with only 1.37 GiB device headroom; 92 and 96 OOM |
| 16-step AIRV inference | 256 | 7.325 trajectories/s | Faster than tested batches 128, 384, 512, and 640; batch 1024 OOM |

The worker logs every optimizer step online to W&B under project
`arc2026-drm-local-architecture`, using the stable run ID
`r2lmfullarc1easy24k20260720`. It writes complete model/optimizer/EMA/RNG
recovery states every 1,000 steps and retains the latest two, so a later worker
restart resumes both training and the same W&B history. Protocol, local logs,
checkpoints, and the eventual summary live under
`results/local_arc1_easy_r2lm_full_ttt24k_airv32_20260720` and
`checkpoints/local_arc1_easy_r2lm_full_ttt24k_airv32_20260720`.

### Cooperative step-routed R²LM proxy, launched 2026-07-21

The forced-expert and loop-drop diagnostics changed the next experiment.  The
full R²LM bank had no oracle gain beyond expert 5, while loop dropout made all
subnetworks competent but did not produce enough complementary exact solves to
win at matched inference compute.  The next model therefore composes routed
updates inside one denoising trajectory instead of treating routes only as
independent candidate generators.

The proxy has one tied anchor, one tied optional transformer, and four
rank-64 residual adapters at width 256.  The adapters define all six unordered
pairs.  A router conditioned on the support-derived task vector, query, current
recurrent state, THINK/WRITE mode, and recurrent-call index chooses one pair at
each of the 15 block calls in a forward pass.  The pair adapters make gated
residual corrections before the shared optional transformer.  This preserves a
common state space and approximately two full blocks of active compute while
allowing a different pair to refine the same item at each step.

Periodic counterfactual tournaments now supervise marginal route choice.  For
each gradient-bearing recurrent call, the runner substitutes each of the six
pairs into an otherwise identical route schedule and trains the router toward
the pair that most reduces final loss.  A 500-optimizer-step balanced-random
bootstrap precedes learned routing, tournaments run every 32 steps on two probe
examples, and a 0.1-weight intermediate denoising loss supervises the four
THINK states.  Random-route evaluation uses a separate deterministic balanced
schedule and does not consume the DRM masking RNG.

The production proxy protocol is:

* 1,981,564 parameters, width 256, four attention heads, four trained
  recurrences, tied input/noisy-label/output token matrices;
* 6,000 optimizer steps on `arc1_easy24_aug32`, EMA 0.999, batch 144;
* EMA checkpoints at steps 3,000 and 6,000;
* AIRV-8 at step 3,000 for the learned router;
* matched AIRV-8 at step 6,000 for learned step routing, balanced random step
  routing, and all six fixed pairs, including a hidden-label fixed-pair oracle;
* learned-router AIRV-32 at step 6,000 for comparison with earlier local rows.

CUDA probing on the RTX 3090 selected batch 144 at 116.81 examples/s and
21.38 GiB reserved; batch 128 reached 115.87 examples/s and batch 160 OOMed.
Evaluation uses batch 512.  The complete test suite passes (`96 passed`),
including real CUDA tournament and fixed-pair inference smoke tests.  The
canonical online W&B run is
`arc2026-drm-local-architecture/coopr2lmw256arc1easy6k20260721b`.  Protocol,
logs, results, and resumable checkpoints live under:

* `drm/DenoisingRecursionModels/results/local_arc1_easy_w256_cooperative_r2lm_6k_20260721`;
* `drm/DenoisingRecursionModels/checkpoints/local_arc1_easy_w256_cooperative_r2lm_6k_20260721`.

#### Cooperative proxy result and balanced-route follow-up, 2026-07-21

The 6,000-step cooperative proxy completed.  At AIRV-8, learned routing solved
`1/24` tasks by pass@5 through pass@32, balanced random routing solved `0/24`,
and the hidden-label best-fixed-pair oracle also solved only `1/24`.  Learned
AIRV-32 improved to `2/24` by pass@2 and stayed there through pass@32.  Dense
accuracy was `0.5418` for the learned router; the best fixed pair, `L1+L2`,
reached `0.5515`.

The apparent learned-routing gain is not yet evidence for cooperative
specialization.  The router selected `L0+L3` for roughly 92% of training
examples at the end and selected it exclusively in evaluation.  Fixed
`L0+L3`, `L1+L2`, and `L2+L3` all covered the same sole AIRV-8 exact task, so
the six routes provided no unique fixed-route solves.  The existing `0.01`
soft-probability balance loss did not control hard utilization, and the
counterfactual tournament targets themselves became nearly one-hot.  This is
consistent with a self-reinforcing loop: a small early advantage causes one
pair to receive most updates, which then makes it the tournament winner.

The next matched run therefore uses uniform random pair execution for all
6,000 optimizer steps, not a larger soft balance coefficient.  It retains the
same seed-42 initialization, width 256, batch 144, data, recurrence schedule,
intermediate loss, router balance/z losses, and tournament supervision.  Thus
all pair adapters receive equal expected training while the router learns
off-policy from counterfactual labels.  Final AIRV-8 again compares the learned
router, deterministic balanced random routing, all six fixed pairs, and the
fixed-pair oracle, followed by learned AIRV-32.  This directly tests whether
balanced exposure can create complementary specialists without the router's
hard choices starving alternatives.  If the fixed-pair oracle still has no
gain or unique solves, the cooperative adapter bank should be stopped rather
than scaled; if it gains but learned routing does not, routing rather than
representation is the remaining bottleneck.

The balanced-exposure run completed with a clear representation gain but no
specialization.  Learned AIRV-32 reached `1/24`, `2/24`, and `3/24` at
pass@1, pass@2, and pass@32, respectively, versus `0/24`, `2/24`, and `2/24`
for the collapsed learned-routing run.  Dense accuracy rose from `0.5531` to
`0.6263` and LM loss fell from `1.9499` to `1.6035`.  The gain came from
training every adapter rather than from successful selection: matched
AIRV-32 for learned, balanced-random, and all six fixed-pair policies produced
the same three-task pass@32 set.  The hidden-label best-fixed-pair oracle also
remained `3/24`, with no unique route solve.  Fixed `L0+L3`, `L1+L3`, and
`L2+L3` each reached `2/24` pass@1, while learned routing reached only `1/24`.

This rejects random balanced exposure as a specialization mechanism.  It
makes every route competent, but because routes see the same task distribution
they converge to redundant generalists.  The learned head cannot recover an
oracle gap that does not exist.  AIRV-32 runtime at batch 512 was 70.5--72.4
seconds for fixed/learned policies and 75.1 seconds for balanced random
routing.  A shared-expert vectorization experiment was also rejected: it took
73.2 seconds at batch 512 and 73.9 seconds at batch 1,024, provided no coverage
gain, and changed candidate ranks through BF16 batch-shape numerics.  The
measured faster sparse-dispatch implementation was retained.

The next small-model iteration uses **loss-free hard-load balancing**.  A
persistent non-gradient route bias is updated from actual hard utilization,
while raw router logits remain free to express task and recurrent-step
preferences.  This is intended to break starvation without destroying the
correlation needed for specialization.  Soft balance weight is reduced from
`0.01` to `0.001`, tournament supervision weight is doubled to `1.0`, and
probe coverage changes from two examples every 32 steps to eight every 64
steps.  The same seed-42 weights, 6,000-step budget, batch 144, and six pair
routes make it a matched test.  The online run is
`arc2026-drm-local-architecture/coopr2lmhardbalw256arc1easy6k20260721`.

That controller was rejected early at optimizer step 1,000.  Across learned
steps 500--999, mean hard utilization was `23.9%`, `12.7%`, `9.0%`, `12.4%`,
`32.5%`, and `9.4%` for routes zero through five.  The controller accumulated
large compensating biases (`-1.10`, `+0.59`, `+1.17`, `+0.65`, `-2.41`,
`+1.11` logits), but utilization merely moved in waves: route four reached
`61.2%` in one batch, after which routes zero, one, and three temporarily
dominated.  Mean raw-router entropy fell from `1.724` over steps 500--749 to
`1.080` over steps 750--999.  Thus a higher bias update rate would make the
oscillation faster, not create stable conditional specialization.  The exact
step-500 optimizer/EMA/RNG recovery state was retained and the failed branch
was stopped rather than consuming the full budget.

The replacement is **capacity-constrained learned routing**.  On every routed
block call, each pair receives exactly one sixth of the batch.  Route priority
rotates with the persisted routed-call counter; in priority order each route
claims its highest-scoring currently unassigned examples.  This makes
starvation impossible while preserving the important conditional signal: a
route still trains on the examples for which its raw learned score is
relatively strongest.  Random scores implement the bootstrap and exploration,
whereas inference uses the ordinary unconstrained learned argmax and pays no
capacity-assignment cost.  The implementation and dense-checkpoint migration
pass the full suite (`108 passed`).  The matched run resumed from the common
step-500 state under W&B ID
`arc2026-drm-local-architecture/coopr2lmcapw256arc1easy6k20260721`; its first
learned log at step 550 was exactly `16.7%` on all six routes.  The initial
startup-inclusive wall-time estimate appeared slightly slower, but matched W&B
timestamps over steps 549--700 measured `0.782` optimizer steps/s versus
`0.776` for the bias controller.  Exact capacity therefore has no measurable
steady-state training penalty and no inference-path cost.

Two short router-supervision branches then isolated a second failure.  With the
original temperature-`0.25` softmax, the tournament target entropy remained at
the exact six-way maximum (`1.792` nats per decision), so the router received
almost no marginal-route signal.  Replacing it with a scale-invariant smoothed
winner target (`0.90` on the argmin route and `0.02` on each alternative)
reduced target entropy to `0.486` nats, but the straight-through main-loss
router still chose route five for 100% of raw argmax decisions through step
700.  That branch was stopped rather than continued.

The selected proxy branch cleanly separates representation and selection:
exact-capacity assignments train the adapters, while the straight-through
router gain is disabled and the routing head is trained only from 4x-weighted
smoothed tournament winners every 32 steps.  Through step 1,000 it keeps exact
`16.7%` executed utilization and near-maximum raw entropy.  Its raw argmax is
still not a useful selector, so evaluation now includes a new
`capacity_learned` policy: within each inference batch, every route receives
an exact quota and claims the candidates it scores most highly.  This uses the
relative within-route ranking learned during training, guarantees that all
folds contribute to AIRV, consumes no RNG, and adds no model evaluations.

Matched steps 700--999 averaged `0.8534` LM loss and `0.7844` token accuracy,
versus `0.8553`/`0.7846` for the soft-capacity control and
`0.8508`/`0.7866` for the rejected oscillating-bias branch.  The important
win is mechanics and speed rather than training loss: tournament-only capacity
ran at `0.858` optimizer steps/s versus `0.775`--`0.777`, about 11% faster,
because it removes the straight-through route-gain backward path even while
doubling tournament frequency.

At step 3,000, a matched AIRV-8 diagnostic found no exact solve under any of
the eleven policies: learned argmax, capacity-learned, centered learned,
coherent fixed-route ensemble, balanced random, or any of the six fixed pair
routes.  Consequently, the hidden-label best-fixed-pair oracle was also
`0/24`, with no unique route solves.  This does not yet distinguish the branch
from the earlier successful 6,000-step proxies, which were likewise at zero
exact solves at step 3,000.  Dense token accuracy does, however, favor
calibration over raw argmax: centered learned reached `0.5415`, followed by
fixed `L0+L1` at `0.5370`, capacity-learned at `0.5361`, and raw learned at
`0.5343`.  Coherent fixed-route and balanced-random reached `0.5271` and
`0.5300`, respectively.  Inference took 32.2--33.6 seconds, versus 35.2--37.7
seconds before the dispatch cleanup, an 8--14% speed improvement with every
new deployable policy inside the runtime gate.

Because the tournament oracle gap grew from `0.00025` at steps 500--999 to
about `0.0010` after step 1,500, and because exact solves are known to emerge
late on this proxy, the selected branch is continuing from its exact step-3,000
optimizer/EMA/RNG state to step 6,000.  The clean continuation is logged under
W&B ID `arc2026-drm-local-architecture/coopr2lmcapto4resume3000w25620260721`;
the original run remains the record for steps 500--3,000 and the step-3,000
policy diagnostic.  The corresponding pretrained width-512/c2 configuration
and lossless dense-checkpoint migration are prepared but remain gated until
the step-6,000 proxy establishes route complementarity.

The continuation also exposed why raw argmax is not yet a deployable router.
Across tournament probes from steps 3,008--3,552, route-zero won `29.3%` of
the counterfactual decisions and the router's conditional winner accuracy was
`29.2%` (chance is `16.7%`).  That apparent gain is entirely explained by the
majority class: raw argmax selected route zero about `98.9%` of the time.
The mean oracle loss gap was `0.00149` (`0.00100` with one large outlier
removed), so the adapter bank has a real but small marginal effect while the
selector learns its global intercept rather than example-dependent advantage.

Two guarded follow-ups are therefore ready.  First, evaluation sweeps adapter
residual scale `1x`, `2x`, and `4x` for centered, capacity, and coherent-fixed
policies; training always remains at `1x`, so this is a checkpoint-preserving
calibration test.  Second, if no one-pass policy beats the best fixed pair at
AIRV-32, the next matched proxy switches to **puzzle-coherent group capacity**
and **centered tournament winners**.  All examples from a sampled puzzle share
one route per call, while loss targets subtract each route's probe-wide mean
before choosing the smoothed winner.  This directly trains comparative
task/step suitability and is invariant to the global per-route loss offsets
that caused the collapse.  The fallback is fully tested but remains behind
the step-6,000 gate so it does not confound the active run.

The selected capacity/tournament-only proxy completed at step 6,000 with final
training loss `0.3782`, token accuracy `0.8794`, and exact `16.7%` executed
utilization on every route.  Its matched AIRV-32 result is mixed.  Raw learned
routing reached `0/24`, `0/24`, `1/24`, and `2/24` at pass@1, pass@2,
pass@5, and pass@10--32 in 63.6 seconds.  Capacity, centered, and standardized
learned policies reached only `1/24` pass@32.  Balanced step cycling and the
coherent fixed-route ensemble both reached `2/24`; cycling did so by pass@5,
whereas the coherent ensemble needed pass@10.  All policies stayed inside the
75-second runtime gate (`63.3`--`65.8` seconds), confirming the dispatch and
calibration additions are cheap.

The adapter-scale screen rejected under-expression as the main problem.  At
AIRV-8, coherent fixed routing at the trained `1x` scale reached `2/24` by
pass@2 in 33.3 seconds.  Every `2x` and `4x` centered, standardized, capacity,
or coherent policy fell to `1/24`; dense accuracy and LM loss also degraded
monotonically with amplification.  Scale `1x` is retained.

Most importantly, the complete AIRV-32 fixed-pair oracle was only `2/24`,
equal to the best individual fixed route, and no pair had a unique pass@32
solve.  Thus the apparent AIRV-8 unique `L1+L3` solve did not survive the full
candidate protocol.  This fails the specialization promotion gate: width-512
scaling would make a redundant bank larger, not repair routing.  The automated
gate instead launched the matched puzzle-coherent group-capacity / centered-
winner proxy from the exact common step-500 state under W&B ID
`arc2026-drm-local-architecture/coopr2lmgcapcentw256arc1easy6k20260721`.

The solve gate also includes a **coherent fixed-route ensemble**.  It assigns
AIRV candidates evenly across the six pair routes and holds each candidate on
the same pair for all recurrent calls.  This preserves a specialist's complete
denoising trajectory while covering the entire bank in one ordinary evaluation
pass.  It is distinct from balanced-random or capacity-learned *step* routing,
which may change the pair during a trajectory, and from six separate fixed
sweeps, which cost six times as much.  Both new inference policies are
deterministic and pass exact-quota/no-RNG tests.

The first puzzle-coherent repair was also stopped early.  Centering removed
the old route-zero intercept, but did not remove the underlying majority-class
shortcut: over probes from steps 1,000--1,499, centered tournament winners
shifted to `25.7%`, `10.3%`, `11.0%`, `9.3%`, `12.5%`, and `31.2%` across
the six routes.  Router accuracy was exactly the route-five majority rate
(`31.2%`), and raw argmax chose route five for `100%` of decisions.  The
median counterfactual gap was only about `0.00026`.  The branch was terminated
after preserving its clean step-1,500 recovery state; centering merely moved
the global prior and did not create conditional selection.

The next repair balanced the **supervision labels**, not only the
executed adapter load.  At each tournament it subtracts route intercepts and
solves a globally minimum-loss linear assignment across all 40 probed
example/step decisions, subject to exact rotating route quotas.  Each probe
has target counts `7,7,7,7,6,6` up to rotation, and the implementation avoids
the route-order bias of a greedy quota fill.  The matched run resumed from the
exact step-1,000 state under W&B ID
`arc2026-drm-local-architecture/coopr2lmgcapbalcentw256arc1easy6k20260722`.
At the step-1,500 gate, aggregate target shares were exactly `16.67%` for
every route, but router accuracy was `16.33%`, supervision loss had not
improved, and raw argmax shares were `1.6%`, `11.7%`, `0%`, `5.6%`, `6.7%`,
and `74.5%`.  The branch was stopped at its clean step-1,500 state.  Exact
class balance removed the majority baseline but 15 sparse selector updates
were not enough to learn the conditional signal.

The active higher-signal branch runs tournaments
every eight rather than 32 steps and margin-weights only assignments for which
the quota-selected route actually beats every alternative.  Quota-forced
labels remain at a small floor but cannot receive a large weight merely
because some *other* route has a clear margin.  A first implementation exposed
another useful failure mode: confidence weights put about `29%` of total
supervision mass on route five despite balanced label counts.  It was stopped
immediately.  The retained implementation normalizes confidence weights
within each target route, preserving balanced class mass while ranking the
clearest examples inside each class.  It runs under W&B ID
`arc2026-drm-local-architecture/coopr2lmgcapbalcentroutenormmarginw256arc1easy6k20260722`.
At the step-3,000 gate, the last 80 tournament probes reached `20.28%`
unweighted and `20.65%` confidence-weighted router accuracy versus `16.67%`
chance.  The signal was noisy but repeatable: the strongest recent 20-probe
window, steps 2,624--2,776, reached `23.25%`/`25.74%`; the final 20 fell to
`19.25%`/`17.20%`.  Across the last 80 probes, raw choices used four routes
substantially (`30.7%`, `31.6%`, `19.4%`, and `14.6%`) rather than copying one
global prior, while route-normalized supervision mass remained balanced.
This is the first repair to demonstrate conditional selection beyond a global
route prior on multiple fresh windows.

The representation-side diagnostic is also positive.  From step 1,000 to
3,000, the Frobenius norms of the four effective low-rank adapter deltas grew
from approximately `0.28--0.29` to `0.77--1.07`.  Final pairwise cosine
similarities ranged from `-0.224` to `0.119`, rather than converging to copies.
After the dataloader crossed into a fresh epoch chunk, the first 21 new-stream
probes reached `18.45%` unweighted and `18.71%` weighted routing accuracy; a
later 20-probe window recovered to `21.62%`/`22.07%`.  This rules out pure
memorization of the first tournament stream while preserving the need for an
exact-solve complementarity test.

The matched step-3,000 AIRV-8 diagnostic found no exact solve under any of 16
policies, including all six fixed routes, so the hidden-label fixed-route
oracle is still `0/24` at this midpoint.  Dense accuracy nevertheless confirms
that route selection is useful: standardized step routing reached `0.54981`,
ahead of the best fixed route (`L0+L1`, `0.54451`), centered routing
(`0.54526`), capacity routing (`0.54301`), and raw learned argmax (`0.54066`).
Task-coherent aggregation did not help; its best variant reached `0.54543`.
All policies took `32.0--33.6` seconds.  Replacing only the EMA router with its
raw step-3,000 weights also failed to improve standardized routing (`0.54943`),
so EMA lag is not masking a newer selector.  Because earlier proxies likewise
had zero exact solves at step 3,000 and only separated by step 6,000, the exact
optimizer/EMA/RNG state is continuing under W&B ID
`arc2026-drm-local-architecture/coopr2lmgcapbalcentroutenormmarginw256arc1easy6kcont3000`.

Per-step telemetry identified a remaining train/inference mismatch.  The
truncated recurrent graph and tournament target mask supervise only route
calls 10--14, but the original learned policies trusted router logits on all
15 calls.  New **supervised-window** policies therefore give candidates
deterministic balanced fixed routes on the ten warm-up calls and enable
standardized learned routing only in the five supervised calls.  A sticky
control holds the step-10 selection through steps 11--14; the dynamic version
allows the strongly step-dependent tournament signal to change it.  Both are
single-pass policies, skip the ten unused warm-up selector MLP evaluations,
and add no transformer compute.  They are fully tested and queued for matched
step-3,000/6,000 solve, routing, and runtime evaluation.

A soft supervised-window control implements the related cooperative-denoising
idea without rerunning the transformer.  Standardized probabilities over the
six pair routes are converted into four adapter weights, all adapter residuals
are blended, and the shared optional transformer executes once on the full
batch.  A one-hot route is exactly equivalent to the corresponding hard pair.
This trades two adapter evaluations per example for four only in calls 10--14,
but can be faster than sparse partitioning and is robust to a router whose
relative scores are useful even when top-1 classification is imperfect.

A cheaper fallback is also implemented and tested but remains inactive.  It
captures detached router inputs on a tournament-labelled forward and performs
eight head-only optimizer repeats without rerunning the transformer.  The next
tournament's pre-replay accuracy distinguishes generalization from replay
memorization.  Evaluation now also includes
task-coherent learned, centered, standardized, and group-capacity policies:
their router scores are averaged over all candidates sharing a puzzle ID, and
one route is used for the whole candidate group at a recurrent step.  This
matches puzzle-coherent training, suppresses candidate-level routing noise,
adds no model evaluations, and caches the group mapping across recurrent
calls.

Promotion is deliberately gated.  Before the width-512 conversion, the proxy
must show (1) a
fixed-route oracle or unique-route solve beyond the best single policy,
(2) a deployable centered, capacity, or coherent-ensemble policy that captures
that complementarity rather than merely improving dense accuracy, and (3)
runtime within 10% of the existing routed AIRV path.  Only then is the
20k-pretrained width-512/c2 conversion promoted.  The scaled target is at
least the established dense baseline's `17/24` pass@32 coverage, at least
`13/24` by pass@2, and no more than roughly 75 seconds for AIRV-32 on the local
evaluation protocol.

#### Route-normalized proxy result and full-rank pivot, 2026-07-22

The route-normalized continuation completed cleanly at step 6,000.  Its final
training batch had loss `0.4094`, token accuracy `0.8749`, router entropy
`1.777`, and exact balanced executed route shares near one sixth.  Late
tournament windows continued to beat the `16.67%` chance selector baseline,
typically reaching about `20--24%` confidence-weighted accuracy.  The four
adapter deltas also remained distinct: at step 4,000 their Frobenius norms
were `1.04--1.18` and their pairwise cosines ranged from `-0.175` to `0.113`.
Thus the balancing and supervision repair worked mechanically; the remaining
question was whether its route effect was large enough to change exact solves.

The complete step-6,000 AIRV-8 screen answered the policy part positively but
the representation part negatively.  Standardized routing and task-coherent
capacity routing both reached `2/24` by pass@2 in `32.9--33.3` seconds.  Raw
learned routing reached the same `2/24` only by pass@10, and balanced random
routing reached `1/24`.  Standardized routing had dense accuracy `0.59240`,
versus `0.58823` for raw learned routing and `0.57525` for random routing.
However, the hidden-label fixed-route oracle was still only `2/24`, equal to
the best individual fixed route, and no route had a unique pass@32 solve.

The supervised-window hypotheses were rejected.  Trusting standardized logits
only on the five tournament-supervised recurrent calls reached `2/24` by
pass@10 but reduced dense accuracy to `0.57156`; sticky and group-warmup
variants reached only `1/24`.  Softly mixing all four adapters in the
supervised window reached `0/24`, dense accuracy `0.57598`, and was slightly
slower (`33.8` seconds).  The midpoint checkpoint showed the same ordering, so
these failures are not a late-training artifact.

The full AIRV-32 confirmation retained the speed win but closed the promotion
gate.  Standardized routing reached `1/24`, `1/24`, `1/24`, `2/24`, and
`2/24` at pass@1/2/5/10/32 with dense accuracy `0.59632` in `64.4` seconds.
Task-coherent capacity reached `2/24` only at pass@32 in `65.5` seconds, and
the coherent fixed-route ensemble reached `1/24` in `65.2` seconds.  Across
all six fixed pairs, the hidden-label oracle remained exactly `2/24` at every
reported rank from pass@1 through pass@32.  This is decisive evidence that the
rank-64 route adapters are redundant generalists despite useful router
calibration; the low-rank branch is stopped and will not be scaled.

The replacement keeps the successful mechanics but increases route effect.
It starts from the proven 12,000-step adapted width-512/c2 dense checkpoint
(`16/24` pass@32 in `64.8` seconds), maps dense layer zero to the anchor, and
clones dense layer one exactly into three full-rank optional experts.  All
three routes therefore reproduce the dense source at step zero.  Puzzle-group
exact-capacity execution, three-way balanced centered tournament labels,
per-route normalized margin mass, and tournament-only router gradients then
train specialization without starving an expert.  Three routes give each
expert twice the exposure of the six-pair proxy and avoid the original
seven-expert selector's severe class problem.

A real every-step-tournament batch probe selected batch `112`: it sustained
`77.6` examples/s with `21.13` GiB reserved.  Batches `120` and `128` reached
only `78.8--79.6` examples/s while reserving about `22.3` GiB, so their
`1.5--2.5%` throughput gain was not worth the reduced device headroom.  The
first post-TTT specialization gate runs for 3,000 steps, pauses for AIRV-8 at
step 1,500, and performs the full nine-policy AIRV-32 fixed-expert diagnostic
at step 3,000.  It logs online under W&B ID
`postw512c2full3r2lmroutenorm3k20260722`.

The step-1,500 AIRV-8 gate is the first strong full-rank result.  Because the
three-expert bank OOMed when all 192 trajectories were evaluated together,
the matched policy screen used inference batch 128; each policy took
`20.2--20.9` seconds.  Results were:

| Policy | pass@1 | pass@2 | pass@5 | pass@10/32 | Dense accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned step router | 8/24 | 10/24 | 15/24 | 15/24 | 0.78607 |
| Task-coherent capacity | 8/24 | 11/24 | 14/24 | 15/24 | 0.79197 |
| Coherent fixed-route ensemble | **10/24** | 11/24 | 15/24 | 16/24 | **0.79574** |
| Balanced random steps | 7/24 | 8/24 | 12/24 | 14/24 | 0.78786 |
| Fixed L1 | 8/24 | 9/24 | 13/24 | 14/24 | 0.78819 |
| Fixed L2 | **10/24** | 10/24 | 14/24 | 15/24 | 0.79431 |
| Fixed L3 | 8/24 | **12/24** | **17/24** | **17/24** | 0.79372 |
| Hidden-label fixed-expert oracle | 10/24 | **14/24** | **17/24** | **17/24** | diagnostic |

This is a meaningful solve-efficiency gain: fixed L3 reaches `17/24` using
only eight views, whereas the dense source reached `16/24` with 32 views in
64.8 seconds.  It is not yet a conditional-routing win.  L3 contains the
complete pass@32 solve set, so the oracle has no unique deep solve beyond that
single expert; the oracle advantage is instead two additional tasks promoted
into pass@2.  The coherent ensemble captures one more deep task than the
learned router but not the pass@2 oracle.  Training therefore continues to
step 3,000 with the midpoint checkpoint preserved.

The fixed-expert path can now be compacted exactly.  The selected full expert
maps back to dense layer one, the anchor maps to dense layer zero, and the
small learned route embedding is retained as a single inter-layer bias vector.
A unit test verifies bit-exact logits between a forced routed expert and its
compacted two-layer model.  This removes the router and two unused experts, so
if the final bank still lacks complementary deep solves, the best specialist
can retain its solve gain with dense-model memory and dispatch speed.

#### Final full-rank result and deployment, 2026-07-22

The three-expert run completed cleanly at step 3,000.  Its last batch had
language-model loss `0.0221`, token accuracy `0.9924`, router entropy `1.0907`,
and balanced executed route shares of `33.8%`, `34.1%`, and `32.0%`.  The EMA
experts are no longer near-identical clones: their changes relative to the
dense source have `8.03--8.32%` relative norm, pairwise delta cosine
`0.198--0.252`, and pairwise expert distance `6.59--6.72`.

The complete matched AIRV-32 diagnostic is:

| Policy | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | Dense acc. | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense source | 11/24 | 13/24 | 15/24 | 16/24 | 16/24 | 0.7944 | 64.8s |
| Learned step router | **13/24** | 13/24 | 14/24 | 14/24 | 15/24 | 0.7983 | 69.2s |
| Standardized learned | 12/24 | **14/24** | 14/24 | 14/24 | 16/24 | **0.8034** | 69.6s |
| Task-coherent capacity | **13/24** | **14/24** | 15/24 | 16/24 | 16/24 | 0.8004 | 70.5s |
| Coherent fixed-route ensemble | 12/24 | **14/24** | 14/24 | **17/24** | **17/24** | 0.7910 | 70.0s |
| Balanced random steps | 10/24 | 11/24 | **16/24** | 16/24 | **17/24** | 0.7959 | 70.1s |
| Fixed L1 | **13/24** | 13/24 | 15/24 | 16/24 | **17/24** | 0.7914 | 68.7s |
| Fixed L2 | 10/24 | 12/24 | 13/24 | 15/24 | 16/24 | 0.7839 | 68.6s |
| Fixed L3 | 10/24 | 11/24 | 14/24 | 14/24 | 15/24 | 0.7923 | 68.6s |
| Hidden-label fixed-route oracle | **13/24** | **14/24** | **16/24** | **17/24** | **17/24** | diagnostic | -- |

This meets the predeclared joint gate.  The coherent fixed ensemble captures
the oracle at pass@2 and pass@32, reaches `17/24` by pass@10, and stays below
the 75-second limit.  Standardization and task-coherent capacity improve the
learned selector from `15/24` to `16/24`, but neither captures the final solve.
The fixed-route oracle contains no unique pass@32 solve for L1, L2, or L3, so
additional selector work cannot raise deep coverage on this bank.  Step 3,000
also changes the best specialist from midpoint L3 to final L1.  The midpoint
L3 checkpoint remains notable for `17/24` with its selected AIRV-8 fold, but it
falls to `16/24` in the larger AIRV-32 candidate pool; extra candidates are not
monotonic under vote-and-score ranking.

Final L1 was compacted exactly into a normal two-layer checkpoint with one
learned inter-layer bias.  Evaluation now reseeds RNG after model construction,
so a routed bank and its compact form receive identical denoising randomness
regardless of how many inactive parameters were initialized.  In a matched
batch-128 comparison, forced routed L1 and compact L1 have identical dense
accuracy `0.7914389968` and identical `[13, 13, 15, 16, 17]` solve counts.
Compaction reduces peak allocated memory from `2.78` to `2.53` GiB and reduced
the back-to-back time from `77.2` to `74.7` seconds.  The checkpoint shrinks
from `56,817,219` to `28,733,927` bytes, a `49.4%` reduction.  Batch 396 is the better
deployment shape because two batches cover all 792 views without padding: it
retains `[13, 13, 15, 16, 17]`, runs in `64.66` seconds, and uses `7.72` GiB
peak allocated memory.  A padded batch-512 run was slower (`83.98` seconds),
and the single padded batch at 1,024 exceeded the 24 GiB card.

The operational choice is therefore explicit.  Use the coherent three-route
ensemble when pass@2/pass@10 quality matters (`14/24`, `17/24`, `70.0s`).  Use
the compact L1 checkpoint for the best pass@1 and deployment efficiency
(`13/24`, `17/24` pass@32, `64.66s`).  Relative to the dense source, compact L1
adds one pass@32 solve at essentially unchanged wall time.  Further training
of this expert bank is stopped: specialization succeeded, routing reaches the
available deep oracle, and exact compaction recovers dense speed.

Primary final artifacts are:

* `results/local_postttt_w512_c2_full3_r2lm_route_normalized3k_20260722/ema_step_3000_airv32/summary.md`;
* `checkpoints/local_postttt_w512_c2_full3_r2lm_route_normalized3k_20260722/compacted/fixed_l1_step_3000`;
* `results/local_postttt_w512_c2_full3_r2lm_route_normalized3k_20260722/seedstable_compacted_step3000_l1_airv32_b128`; and
* `results/local_postttt_w512_c2_full3_r2lm_route_normalized3k_20260722/deployment_compacted_step3000_l1_airv32_b396`.

#### Matched dense-continuation control and R²LM decision, 2026-07-22

The full-rank result still had one major confound: every specialist received
3,000 more optimizer steps after the common 12,000-step dense TTT source.  A
decisive control therefore continued that exact width-512/c2 dense checkpoint
without routing.  It matched the R²LM run's data, batch `112`, learning rate
`1e-4`, 500-step warmup, EMA `0.999`, and 3,000-step budget.  The source,
1,500-step EMA midpoint, and 3,000-step EMA final were evaluated with the
post-construction RNG reseed at AIRV-32 batch `396`, exactly two unpadded
batches.

| Model | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | Dense acc. | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense source, 12k TTT | 11/24 | 13/24 | 13/24 | 15/24 | 16/24 | 0.79495 | 66.73s |
| **Dense +1,500** | **13/24** | **15/24** | **16/24** | **17/24** | **17/24** | **0.80094** | **57.75s** |
| Dense +3,000 | 10/24 | 13/24 | 16/24 | 16/24 | 16/24 | 0.80267 | 66.70s |
| R²LM compact L1 +3,000 | 13/24 | 13/24 | 15/24 | 16/24 | 17/24 | 0.79572 | 64.66s |
| R²LM coherent ensemble +3,000 | 12/24 | 14/24 | 14/24 | 17/24 | 17/24 | 0.79099 | 70.03s |

The task-level result is stronger than the aggregate tie.  Dense +1,500
retains all 16 source pass@32 solves and adds `aedd82e4`.  Its 17-task deep
solve set is identical to compact L1 and the coherent ensemble.  Relative to
compact L1 it adds `0d3d703e` and `6e02f1e3` by pass@2 with no compensating
compact-only solve; relative to the ensemble it has one more pass@1 solve, two
more pass@2 solves, and the identical pass@10/pass@32 set.  The 3,000-step
dense checkpoint raises token accuracy further but loses exact-solve ranking,
so adaptation has an early optimum around 1,500 steps.

This removes the architecture-specific interpretation of the R²LM result.
Ordinary dense continuation reaches the same deep capability and is better at
the earlier ranks, while using the standard two-layer checkpoint and no
router or expert bank.  The R²LM training budget was also favorable to the
new method rather than the control because its every-eight-step tournaments
added counterfactual forward passes.  Its observed training wall time was
shorter in these time-separated runs (`1,571s` versus `3,129s`), so that
number is retained as a systems observation but not treated as a controlled
throughput claim.  At deployment, dense +1,500 is the clear choice.

The routing branch is therefore **stopped, not scaled**.  Keep the code as a
research harness, but reopen the architecture only after a preregistered
disjoint-task replication demonstrates a unique fixed-expert oracle solve and
a gain over checkpoint-swept dense continuation.  The default artifact is
`checkpoints/local_postttt_w512_c2_dense_continue3k_matched_20260722/adapted/dense/step_1500`;
the full comparison is in
`results/local_postttt_w512_c2_dense_continue3k_matched_20260722/summary.md`.

---

# 7. Confidence by component

### Strongest evidence

* Weight-tied recurrent depth.
* Explicit latent and output states.
* Backpropagation through multiple recurrent steps.
* 2D local convolution plus global attention.
* SwiGLU-class nonlinear mixing.
* Denoising or trajectory curricula.
* Demonstration-based test-time adaptation.
* Deterministic consistency checks.

### Promising but less settled

* Persistent learned memory tokens.
* Object slots.
* Fixed-point-based adaptive halting.
* Multi-rate state updates.
* Muon-based optimization.
* Loop-specific residual normalization.

### Higher-risk, higher-upside

* Joint direct-grid and executable-program decoding.
* Neural proposal plus bounded symbolic search.
* On-policy recurrent-error curricula.
* Learned composition of an extensible transformation DSL.

---

# Bottom line

The best-supported ARC-AGI-2 system is unlikely to be a larger HRM or simply a TRM with more loops. A stronger design is:

> **A 14–25M-parameter, 3–4-layer weight-tied 2D transformer; 8–24 recurrent loops; TRM-style output and latent states; URM/LoopViT-style ConvSwiGLU; persistent object and memory tokens; structured DRM training with multi-loop gradients; no puzzle IDs; and verifier-guided test-time adaptation and search.**

The largest potential gain over current URM/DRM-style systems is probably not another recurrent-cell innovation. It is replacing opaque task-specific lookup and brute-force voting with:

1. a representation genuinely inferred from demonstrations,
2. explicit object and transformation hypotheses,
3. executable verification,
4. bounded branching search when refinement alone is insufficient.

That would turn the looped transformer from an iterative answer denoiser into the reasoning core of a broader visual-program synthesis system.

[1]: https://arcprize.org/blog/arc-agi-2-technical-report "ARC-AGI-2 A New Challenge for Frontier AI Reasoning Systems | ARC Prize"
[2]: https://arcprize.org/leaderboard/community "ARC Prize - Community Leaderboard"
[3]: https://arxiv.org/abs/1807.03819?utm_source=chatgpt.com "Universal Transformers"
[4]: https://arxiv.org/abs/2502.17416?utm_source=chatgpt.com "Reasoning with Latent Thoughts: On the Power of Looped Transformers"
[5]: https://arxiv.org/html/2506.21734v2 "Hierarchical Reasoning Model"
[6]: https://arxiv.org/html/2510.04871v1 "Less is More: Recursive Reasoning with Tiny Networks"
[7]: https://ar5iv.labs.arxiv.org/html/2512.14693 "[2512.14693] Universal Reasoning Model"
[8]: https://arxiv.org/html/2604.18839v1 "One Step Forward and K Steps Back: Better Reasoning with Denoising Recursion Models"
[9]: https://arxiv.org/html/2602.02156v1 "LoopViT: Scaling Visual ARC with Looped Transformers"
[10]: https://arxiv.org/html/2604.21999v3 "Universal Transformers Need Memory: Depth-State Trade-offs in Adaptive Recursive Reasoning"
[11]: https://arxiv.org/html/2606.18206v1 "Fixed-Point Reasoners: Stable and Adaptive Deep Looped Transformers"
[12]: https://arxiv.org/html/2607.13491v1 "DeepLoop: Depth Scaling for Looped Transformers"
[13]: https://arcprize.org/blog/hrm-analysis "The Hidden Drivers of HRM's Performance on ARC-AGI | ARC Prize"
[14]: https://arxiv.org/abs/2512.11847 "Tiny Recursive Models on ARC-AGI-1: Inductive Biases, Identity Conditioning, and Test-Time Compute"
[15]: https://arxiv.org/abs/2411.02272?utm_source=chatgpt.com "Combining Induction and Transduction for Abstract Reasoning"
[16]: https://arcprize.org/competitions/2025 "ARC Prize - 2025 Competition Details"
[17]: https://arxiv.org/abs/1909.11556 "Reducing Transformer Depth on Demand with Structured Dropout"
[18]: https://arxiv.org/abs/1603.09382 "Deep Networks with Stochastic Depth"
[19]: https://arxiv.org/abs/2101.03961 "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity"
[20]: https://arxiv.org/abs/2404.02258 "Mixture-of-Depths: Dynamically allocating compute in transformer-based language models"
