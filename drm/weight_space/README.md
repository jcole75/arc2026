# Weight-space programming experiments (2026-11-03)

Prompt: the OfficeChai write-up of an MIT CSAIL "weight-space programming" post
(a frontier model reads, writes and repairs network weights directly instead of
training them). The article gives no method details, code or paper link. Two
questions were tested on the RTX 3090:

1. Can a minimal ARC solver be **written** directly in weights, with no training?
2. Can the trained width-2048 DRM be **improved** by editing its weights without gradients?

Run artifacts: `/media/jcole75/8T/arc2026-runs/wsp_weight_space_20261103/`.

## 1. Hand-written transformer (`handwritten_arc_transformer.py`)

The file is a plain residual transformer: embedding, then 6 blocks (multi-head softmax attention plus ReLU MLP),
then a linear readout. Every weight is set analytically, and nothing is trained. The forward pass has
no task logic. In context, the model:

- block 1: looks up, for 41 index-map rules (8 D4, 15 tilings, 15 up-scalings, 3 mirror
  tilings), which input cell each output cell comes from, and what output size the rule predicts;
- block 2: one attention head per rule copies that source cell's color (a null token absorbs
  out-of-range cells);
- block 3: one head per rule estimates the color map P(out color | source color) from demo cells;
  the MLP scores per-cell disagreement and output-size mismatch;
- block 4: global attention averages each rule's error over all demo output cells;
- blocks 5–6: the first rule with zero error wins. The model then writes the mapped color, keeps the
  color when it never appeared in the demos, and writes pad outside the predicted grid.

Size: 152.6M dense weights, of which **97,350 are nonzero**. Residual width is 6,362.

| Set | Items | Answered | Correct |
|---|---:|---:|---:|
| ARC-AGI-2 evaluation | 172 | 0 | **0** |
| ARC-AGI-1 evaluation | 419 | 1 | 1 |
| ARC-AGI-2 training | 1076 | 23 | 22 |

These numbers equal those of the plain-Python reference checker in `family_ceiling.py`, so the
weights implement that program exactly. The ceiling is set by the rule library, not by the
weights: no ARC-AGI-2 evaluation task is an index-map + color-map rule. Writing weights by hand
works, but it only reaches rules simple enough to write down, and ARC-AGI-2 evaluation tasks are not.

## 2. Gradient-free edits of the trained width-2048 DRM (`build_edit_arms.py`)

- Source: holdout30 TTT-5k model `drm_w2048_ttt5k_20260808/step_5000` (103.4M params).
- TTT base: `w2048_edit_elastic_anchored_headtohead_20260801/step_1600000.ckpt`.
- The local eval reproduces the documented AIRV-32 score exactly: **pass@2 0.1722** (9/50 queries).

What TTT changed in the weights: the recurrent-block matrices moved by 13–18% in relative norm. The
change is **not** low rank: 90% of delta energy needs 300–520 of 2,048 singular directions, which is
close to the base weights' own spectrum.

Diagnosis before editing: the voted top-1 output shape is right on 44/50 queries, and all 6 misses
are on shape-changing tasks. Failures are therefore in content, and there is no single
loop-like failure mode for a targeted direction edit.

### Arms

- `alphaXXX`: base + α·Δ_TTT, with α = 0.5, 1.25 or 1.5
- `deltarankR`: Δ truncated to rank R = 64 or 256 in each block matrix
- `deltatop20`: top 20% of Δ entries by magnitude
- `laser_l1down_r256`: rank-256 LASER on the layer-1 MLP down-projection
- `soup_mc50`: 50/50 average with the separate full-eval TTT run (`w2048_post_ttt_20260810/matched_control/step_6250`)

Holdout30 has 50 queries. Scores are the evaluator's task-weighted pass@k.

| Arm | 1-view exact (/50) | AIRV-8 pass@1 | AIRV-8 pass@2 | AIRV-8 pass@9 |
|---|---:|---:|---:|---:|
| **control (unedited)** | **4** | **0.156** | **0.156** | **0.172** |
| deltarank256 | 4 | 0.106 | 0.139 | 0.172 |
| soup_mc50 | 2 | 0.111 | 0.111 | 0.128 |
| alpha125 | 3 | 0.078 | 0.106 | 0.122 |
| laser_l1down_r256 | 3 | 0.028 | 0.056 | 0.156 |
| alpha050 | 1 | – | – | – |
| alpha150 | 1 | – | – | – |
| deltarank64 | 1 | – | – | – |
| deltatop20 | 2 | – | – | – |

**No gradient-free edit beat the unedited model.**

- The TTT direction is sharply tuned: α = 1 beats 0.5, 1.25 and 1.5.
- Rank-256 compression of the TTT update (about 1/8 of full rank) keeps the AIRV-8 coverage
  (pass@9 is the same) but loses ranking (pass@2 0.139 vs 0.156). It is a storage option, not
  an improvement.
- The soup with an independent TTT run has the highest cell accuracy (0.855 vs 0.843) but fewer
  exact grids. Averaging two TTT solutions blurs them.
- The evidence is one fixed AIRV seed on 50 queries. Differences of one or two queries are
  within noise. The direction, though, is consistent: every arm is at or below the control.

## Takeaways

- Writing weights directly is real and exact for rules that can be stated, but on ARC-AGI-2
  evaluation it reaches 0%. The article's wins (Atari, Go, removing a reasoning loop) are domains
  with simple, known structure or one identifiable failure direction. The DRM on ARC-AGI-2 has
  neither.
- For the trained DRM, the TTT update is already a high-rank, finely balanced solution. Scaling,
  sparsifying, compressing or averaging it all cost accuracy.
