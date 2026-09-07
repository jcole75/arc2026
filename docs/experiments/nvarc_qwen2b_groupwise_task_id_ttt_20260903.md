# NVARC Qwen 2B groupwise task-ID TTT

Status: the original local development frontiers, matched-horizon controls,
AIRV128 recipe-selection replication, and untouched tasks31--40 confirmation
are verified complete. A development-only group-30 scaling extension and the
GH200 continued-pretraining remain active; final holdout evaluation follows.

## Question

Can fresh task/view ID embeddings let one LoRA adapter fit several ARC tasks at
once, so TTT uses fewer global optimizer updates and larger physical batches
without losing the task-local solves?

## Preregistered comparison

- Base: NVARC Qwen 2B NeMo rebuilt BF16 export at step 17,800.
- Fixed panel, in explicit order: `task_3`, `task_4`, `task_5`, `task_7`,
  `task_8`, `task_15`, `task_20`, `task_24`, `task_29`, `task_30`.
- Deterministic consecutive groups of 1, 2, 5, or 10 tasks.
- One fresh LoRA adapter per group, rank 16, LoRA LR `5e-5`.
- Each task contributes all four support pairs on every update. There are 64
  updates per group and four deterministic views, hence 256 support examples
  per task in every arm.
- The no-ID and factorized-ID arms both process 2,560 examples and 640
  task-update contributions. Grouping reduces global optimizer updates from
  640 at group size 1 to 320, 128, and 64 at group sizes 2, 5, and 10.
- Physical batches are 4, 8, 20, and 40. A one-update batch-40 smoke test fit
  in about 11.9 GiB allocated on the RTX 3090.
- The factorized arm gives each task its own group-local task row and its own
  task/view residual. All four support pairs from one task under one view use
  the same composite ID. Rows are zero initialized and additive, so the first
  forward pass matches the corresponding no-ID model.
- ID rows update for the first eight optimizer steps. Their LR is scaled by
  group size (`1e-3 * group_size`) to offset mean-loss dilution of each
  task-local row. This scaling is a hypothesis, not a tuned conclusion.
- Greedy decoding uses four views, batch 64, and at most 256 new tokens.

## Label boundary

The evaluator accepts no solutions argument. It sees only visible support pairs
and test inputs, writes prediction-only artifacts, and records fresh task/view
IDs. All eight arms must finish before `FRONTIER_COMPLETE` is created. Only
then does a separate host-side analyzer open the fixed-panel solutions. A
second verifier checks implementation/model/input hashes, partitions, support
reuse, compute accounting, prediction hashes, and independently recomputes the
scores.

## Interpretation rule

Training loss is diagnostic only. The useful frontier is exact solves and
macro cell accuracy versus total TTT wall time, with group-size-1 task-local
TTT as the reference. If a larger group preserves solves, its lower global
update count is a real throughput win; if it loses solves, shared-LoRA
interference remains despite the task IDs.

## Verified results

| Group | Physical batch | Arm | Exact | Macro cell | TTT seconds | Relative to same-arm group 1 | Peak GiB |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | no ID | 2/10 | 35.30% | 306.55 | 1.00x | 3.74 |
| 1 | 4 | factorized ID | 1/10 | 29.66% | 299.60 | 1.00x | 3.76 |
| 2 | 8 | no ID | 1/10 | 25.50% | 345.60 | 0.89x | 4.65 |
| 2 | 8 | factorized ID | 1/10 | 30.08% | 321.47 | 0.93x | 4.68 |
| 5 | 20 | no ID | 0/10 | 5.00% | 421.95 | 0.73x | 7.38 |
| 5 | 20 | factorized ID | 0/10 | 5.55% | 423.58 | 0.71x | 7.44 |
| 10 | 40 | no ID | 0/10 | 7.41% | 633.37 | 0.48x | 11.91 |
| 10 | 40 | factorized ID | 0/10 | 6.84% | 676.05 | 0.44x | 12.03 |

All arms finalized, both aggregate markers exist, and independent verification
passed. The frontier configuration SHA-256 is
`620ceb7de214c35001a2fe3c7dd2801e1b2b548ca333ba0baa61bde2791ba091`;
the analysis SHA-256 is
`d97a05e9335e1037e8109d8c343cbd8b51b534d22f6be8139fb1abe8b2c7d1ec`;
and the verification SHA-256 is
`e50ad21c2afca161be94585ff9e3ebe58360d30a7dbc5a2870eca4455f2ee20b`.

## Interpretation and correction

This version does **not** support the large-group hypothesis. Shared-LoRA
interference removed the task-local solves by group size 5, and padding made
TTT slower despite the smaller number of global optimizer steps. The factorized
ID rows improved partial accuracy slightly at group size 2 but did not preserve
more exact tasks.

It also exposed a compute-recipe mismatch with the best prior NVARC condition.
The tuned task-local reference used batch 1 and 64 total support examples per
task. This control used all four support pairs on each of 64 updates: batch 4
per task and 256 examples per task. It is therefore a valid equal-compute
groupwise frontier, but not the direct test of whether IDs allow the known
batch-1 stream to be combined across tasks. The next frontier will take exactly
one support example per task on each update, cycle the 16 pair/view combinations
four times, and use physical batches 1, 2, 5, and 10. It will include both
unscaled and group-size-scaled ID learning rates so the group-size conclusion
is not confounded by the `1e-3 * group_size` hypothesis.

## Corrected single-example frontier

The corrected frontier takes exactly one support example per task on each
optimizer update. Over 64 task-local updates, every one of the 16 support-pair
and view combinations occurs four times. Consequently every arm sees exactly
64 examples per task and 640 examples total; only the grouping and IDs differ.
Physical batch is equal to group size. Task IDs and task/view IDs are fresh,
group-local, zero initialized, and never derived from evaluation labels.

| Group | Batch | Arm | Exact | Exact tasks | Macro cell | TTT seconds | TTT speedup | Peak GiB |
| ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1 | no ID | 1/10 | `task_20` | 28.23% | 184.24 | 1.00x | 3.06 |
| 1 | 1 | factorized ID, LR 1e-3 | 2/10 | `task_7`, `task_20` | 38.26% | 181.06 | 1.00x | 3.06 |
| 2 | 2 | no ID | 0/10 | - | 10.38% | 106.20 | 1.73x | 3.29 |
| 2 | 2 | factorized ID, LR 1e-3 | 1/10 | `task_20` | 24.33% | 108.47 | 1.67x | 3.30 |
| 2 | 2 | factorized ID, LR 2e-3 | 1/10 | `task_20` | 24.42% | 108.27 | 1.67x | 3.30 |
| 5 | 5 | no ID | 0/10 | - | 5.00% | 97.88 | 1.88x | 3.97 |
| 5 | 5 | factorized ID, LR 1e-3 | 0/10 | - | 1.79% | 98.32 | 1.84x | 3.99 |
| 5 | 5 | factorized ID, LR 5e-3 | 0/10 | - | 8.84% | 97.55 | 1.86x | 3.99 |
| 10 | 10 | no ID | 0/10 | - | 5.00% | 122.88 | 1.50x | 5.11 |
| 10 | 10 | factorized ID, LR 1e-3 | 0/10 | - | 2.80% | 123.47 | 1.47x | 5.14 |
| 10 | 10 | factorized ID, LR 1e-2 | 0/10 | - | 15.78% | 124.15 | 1.46x | 5.14 |

All 11 arms finalized before solutions were opened. Independent verification
passed, including exact arm definitions, equal per-task example counts, stream
coverage, zero-initialization parity, prediction hashes, and host-side score
recomputation. The corrected frontier configuration SHA-256 is
`ba78662178d3ed78d77cdcc03035b788465ec0d49feb1cc210b6b7f3e752c269`;
the analysis SHA-256 is
`1949335981dd1e27c37bcdd2d528a86cbafab3ce8b9abca3aa8f5d198b5e6cf6`;
and the verification SHA-256 is
`a179c454a16927ce2830dc7d178a286018befb31d394dccdd8399817b1a60fcb`.

### Corrected conclusion

The throughput premise is confirmed, but the solve-preservation premise is
not. Group size 2 reduces TTT time by about 1.7x, and group size 5 reaches the
best measured throughput at about 1.85x, using only 3.3-4.0 GiB. However, the
factorized task IDs recover only one of the two task-local exact solves at
group size 2 and no exact solves at group sizes 5 or 10. Scaling only the ID
learning rate does not repair this.

This points to shared-LoRA update dilution/interference rather than a memory or
batching limitation. In a mean-reduced batch, each task supplies only `1/g` of
the shared LoRA gradient, while this frontier kept LoRA LR fixed at `5e-5`.
The next narrow test should therefore keep the verified single-example stream,
focus first on group size 2, and preregister scaled shared-LoRA learning rates.
Only if that restores both exact solves should larger groups or more ID capacity
be explored. A production-safe alternative is vectorized independent LoRA
states: it preserves task isolation while still batching the base-model
matmuls, but does not reduce adapter count.

## Group-size-2 shared-LoRA LR sweep

The follow-up held the corrected single-example stream, task grouping, rank,
seed, four-view decode, and 64 updates/group fixed. It swept shared LoRA LR in
matched no-ID and factorized-ID arms. Factorized arms used task/task-view LR
`2e-3` for the first eight updates. All ten prediction arms finalized before
labels were opened, and an independent verifier recomputed every score.

The 64 updates here are shared-LoRA updates. In factorized arms the ID
parameters stop after update 8, while LoRA continues through update 64. Thus
this sweep identifies an LoRA LR at a fixed total horizon; it does **not** show
that 64 total updates is optimal for IDs, nor compare each family at its own
best total-update horizon. A separate arm-specific total-horizon frontier is
required before interpreting the runtime comparison as the best attainable
ID-versus-no-ID tradeoff.

| LoRA LR | No-ID exact | No-ID macro | Factorized-ID exact | Factorized-ID macro |
| ---: | ---: | ---: | ---: | ---: |
| 5e-5 | 0/10 | 10.58% | 1/10 | 26.32% |
| 7.5e-5 | 1/10 | 23.19% | 1/10 | 29.61% |
| 1e-4 | **3/10** | **51.98%** | 2/10 | 35.58% |
| 1.5e-4 | 2/10 | 36.97% | 2/10 | 40.57% |
| 2e-4 | 2/10 | 40.47% | **2/10** | **51.58%** |

The group-2 no-ID optimum solved `task_4`, `task_7`, and `task_20`; the best
factorized-ID arm solved `task_4` and `task_20`. This confirms that the earlier
accuracy collapse was substantially caused by unscaled shared-LoRA updates.
It also weakens the claim that IDs are necessary: the best exact result is the
no-ID arm. Still, the ID arm at `2e-4` matches the task-local factorized arm's
2/10 exact count, improves macro cell accuracy from 38.26% to 51.58%, and takes
115.62 seconds of TTT versus 181.06 seconds task-local, a 1.57x speedup. The
solved-task identities differ, so this is count preservation rather than exact
prediction parity.

Timing after the first six arms was affected by an unrelated Android/NDK build
and is not used for the primary throughput estimate; the earlier uncontended
frontier remains authoritative for speed. The sweep configuration SHA-256 is
`d2a1603350802613812bfc7347a50f9454bb940ec276cde928431cc6fda36ad8`;
analysis SHA-256 is
`dae8e70da25b67ca0364c98a5d3c7eb91f7ce4d4196af6828e9027b87ab87779`;
and verification SHA-256 is
`03b054fb4f521df0a1bb3e1a954c2c742240be72c40c4c372b7ab8d4e2281094`.

## Group-size-5 shared-LoRA LR sweep

Because group size 2 recovered task-local performance after scaling the shared
LoRA LR, a second sealed sweep tested group size 5 at `1.5e-4`, `2.5e-4`, and
`5e-4`. Each arm again consumed exactly 64 support examples per task and 640
examples total. Factorized arms used fresh group-local task/task-view IDs with
ID LR `5e-3` for eight updates.

| LoRA LR | No-ID exact | No-ID macro | Factorized-ID exact | Factorized-ID macro |
| ---: | ---: | ---: | ---: | ---: |
| 1.5e-4 | 2/10 | 39.74% | 1/10 | 34.37% |
| 2.5e-4 | **3/10** | **49.49%** | 2/10 | 39.37% |
| 5e-4 | 2/10 | 44.06% | **3/10** | **50.13%** |

The best factorized arm solved `task_3`, `task_20`, and `task_30`; the best
no-ID arm solved `task_4`, `task_7`, and `task_20`. Thus factorized group-5 TTT
now exceeds the task-local factorized result in both exact count (3/10 versus
2/10) and macro cell accuracy (50.13% versus 38.26%). Its TTT took 93.56
seconds versus 181.06 seconds task-local, a 1.94x speedup, with about 3.99 GiB
peak allocation. The matched no-ID arm is essentially tied overall: 3/10 at
49.49% and 93.18 seconds, but with a complementary solved-task set.

This is positive evidence for practical groupwise TTT, including the ID arm,
and shows why the shared LoRA LR must scale with group size. It still does not
show that IDs are required for the speedup or accuracy: no-ID is equally strong
at a different LR. The useful ID effect is conditional on the higher LoRA LR,
not a uniform advantage across the sweep.

All six arms and both completion markers passed independent verification. The
group-5 sweep configuration SHA-256 is
`729b18baf171928fdc22947c4d37f29fb2e8614e83a753ff0c9d989025351600`;
analysis SHA-256 is
`3645205c492cb78b4680b5a552a7cd6f3b70d357ebda3374d080d624510dc277`;
and verification SHA-256 is
`a05af09cb9a9b83140c40c6f82e45cdcf0dbf4c36fecdfd2e43f15a647b6828c`.

## Group-size-10 shared-LoRA LR sweep

The final sealed local sweep placed all ten tasks in a single physical TTT
batch. It tested LoRA LR `5e-4` and `1e-3`, with matched no-ID and factorized-ID
arms. Every arm consumed 64 support examples per task (640 examples total) and
64 shared optimizer updates. Factorized arms used fresh task/task-view IDs,
ID LR `1e-2`, and eight ID updates. All four prediction artifacts finalized
before the solutions file was opened.

| LoRA LR | No-ID exact | No-ID macro | Factorized-ID exact | Factorized-ID macro |
| ---: | ---: | ---: | ---: | ---: |
| 5e-4 | 2/10 | 46.02% | **4/10** | **71.89%** |
| 1e-3 | **3/10** | **59.70%** | 1/10 | 45.06% |

At `5e-4`, factorized IDs solved `task_4`, `task_7`, `task_20`, and `task_24`;
the matched no-ID arm solved only `task_4` and `task_20`. This is the first
controlled local result in which the ID arm clearly beats its matched no-ID
arm in both exact count and partial accuracy. It is also the best exact result
in the groupwise study: 4/10 versus 3/10 for the best no-ID group-10 arm and
2/10 for the task-local factorized reference.

The best factorized arm required 124.32 seconds of TTT, versus 181.06 seconds
for task-local factorized TTT, a 1.46x speedup. Peak TTT allocation was 5.14
GiB. Group size 5 remains faster at 93.56 seconds (1.94x), but group size 10
provides the best accuracy observed on this fixed panel. The sharp reversal at
LoRA LR `1e-3` shows that the ID benefit is not automatic: the joint LoRA/ID
learning-rate ratio has a fairly narrow useful region.

The generic analyzer wrote a complete `analysis.json` before its optional
Markdown formatter encountered a missing group-1 speed-baseline value. The
dedicated verifier subsequently loaded the frozen predictions, independently
recomputed every score, checked the four-arm definitions and label-safety
contract, and wrote `VERIFY_COMPLETE`; therefore the formatting exception does
not affect the experiment or its verification. The sweep configuration
SHA-256 is
`88ef5fd66ea16dd0e541307b288763e535ccf856255aea90d2e68078ec884a00`;
analysis SHA-256 is
`05808bc4a62b05dd9bf2852e4d4303480706a746dee2307265dac81de0dcfcec`;
and verification SHA-256 is
`db846d8a5f20425271c8179340dd20172b85691fb4fc18024c508a4241111e49`.

### Current local conclusion

Groupwise TTT is viable on the 2B checkpoint. Scaling the shared LoRA LR with
group size repairs the earlier collapse, and fresh factorized task/view IDs can
help substantially at the correct joint learning rates. The best throughput
point is group size 5, while the best accuracy point is factorized group size
10. Because no-ID remains competitive at other learning rates and the panel is
only ten tasks, this is positive evidence rather than a settled generalization
claim. These results also hold total LoRA steps fixed at 64 while stopping ID
updates at 8, so they do not yet test whether IDs reach their optimum with fewer
total TTT steps while no-ID benefits from a longer horizon. The
family-specific horizon frontier reported below addresses that question; the
ID-aware continued-pretraining experiment remains the stronger final test.

## Disjoint selected-recipe confirmation

To test whether the development-panel gains generalized, the best group-5 and
group-10 recipes were frozen before opening labels on a disjoint ten-task
panel. The confirmation panel was selected mechanically from challenge data:
the first ten numeric task IDs outside the development panel having exactly
four visible support pairs and one unlabeled test query. It contained
`task_1`, `task_2`, `task_6`, `task_9`, `task_10`, `task_11`, `task_12`,
`task_13`, `task_14`, and `task_16`.

| Frozen recipe | Exact | Macro cell | TTT seconds | Peak TTT GiB |
| --- | ---: | ---: | ---: | ---: |
| Group 5, no ID, LoRA LR 2.5e-4 | **1/10** | **50.60%** | 288.44 | 5.13 |
| Group 5, factorized ID, LoRA LR 5e-4 | 0/10 | 48.38% | 292.03 | 5.16 |
| Group 10, no ID, LoRA LR 1e-3 | **1/10** | **50.60%** | 337.76 | 7.42 |
| Group 10, factorized ID, LoRA LR 5e-4 | **1/10** | **50.60%** | 328.97 | 7.48 |

The three 1/10 arms all solved `task_2`. Consequently, the development-panel
factorized group-10 result of 4/10 at 71.89% did not generalize to this frozen
confirmation panel. At the fixed 64-LoRA/8-ID horizon, the best supported claim
is that group-10 factorized IDs matched no-ID accuracy and were about 2.6%
faster in TTT on this panel; group-5 IDs were slightly worse. The much longer
absolute times than on the development panel reflect longer sequences in the
mechanically selected confirmation tasks and should not be mixed with the
development timing table.

All four arms finalized before labels were opened. Independent verification
passed the disjoint-selection rule, selected recipes, task/view/pair stream
accounting, fresh zero-initialized IDs, frozen artifact hashes, and host-side
score recomputation. Configuration SHA-256 is
`06a6d0c7f53c02660f826695433e35c9f4de6c398e17bd2d754c317d12e360dc`;
analysis SHA-256 is
`a9f8440add0f730decc1a738cce967ea259ec8642c60a72fbe399453673d2a85`;
and verification SHA-256 is
`34b6c2fab15645334c1ce01d713fb8e25b248cbc4a4b22ef341793e9baf2865c`.

## Arm-specific total-TTT horizon frontier

The fixed-64 comparison above did not test the most favorable stopping point
for each family. A separate sealed development sweep therefore varied the
entire LoRA TTT horizon, not merely the number of ID-row updates. Factorized
arms used 8, 16, 32, or 64 total LoRA updates, with fresh factorized ID rows
active for at most the first eight. No-ID arms used 32, 64, 96, or 128 total
LoRA updates. Both families tested shared-LoRA learning rates `5e-4` and
`1e-3`; every update still contained one example from each of the ten tasks.

| Family | LoRA LR | Total steps | ID steps | Exact | Macro cell | TTT seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Factorized ID | 5e-4 | 8 | 8 | 0/10 | 14.32% | 14.79 |
| Factorized ID | 5e-4 | 16 | 8 | 0/10 | 4.44% | 29.33 |
| Factorized ID | 5e-4 | 32 | 8 | 0/10 | 34.49% | 58.46 |
| Factorized ID | 5e-4 | **64** | 8 | **4/10** | **71.89%** | **116.96** |
| Factorized ID | 1e-3 | 8 | 8 | 0/10 | 8.60% | 15.48 |
| Factorized ID | 1e-3 | 16 | 8 | 1/10 | 17.11% | 30.81 |
| Factorized ID | 1e-3 | 32 | 8 | 2/10 | 40.89% | 62.17 |
| Factorized ID | 1e-3 | 64 | 8 | 1/10 | 45.06% | 124.10 |
| No ID | 5e-4 | 32 | 0 | 1/10 | 32.70% | 58.52 |
| No ID | 5e-4 | 64 | 0 | 2/10 | 46.02% | 121.23 |
| No ID | 5e-4 | 96 | 0 | 2/10 | 43.93% | 185.90 |
| No ID | 5e-4 | 128 | 0 | 1/10 | 41.70% | 246.93 |
| No ID | 1e-3 | 32 | 0 | 3/10 | 55.78% | 59.11 |
| No ID | 1e-3 | 64 | 0 | 3/10 | 59.70% | 116.81 |
| No ID | 1e-3 | 96 | 0 | 4/10 | 64.97% | 175.14 |
| No ID | 1e-3 | **128** | 0 | **4/10** | **65.77%** | **233.44** |

This confirms the stopping-point objection. The independently selected no-ID
recipe is the 128-step `1e-3` arm, whereas the selected factorized recipe is
the 64-step `5e-4` arm. They tie at 4/10 exact, but factorized IDs improve
macro cell accuracy by 6.12 percentage points while using half as many total
LoRA updates and half the measured TTT time. The selected exact-task sets are
not identical: factorized solves `task_4`, `task_7`, `task_20`, and `task_24`;
no-ID solves `task_4`, `task_7`, `task_20`, and `task_30`.

The sweep configuration SHA-256 is
`43cedb7f7ebda26e71205db081a82ed8af641acc41342620148037965d288c59`;
analysis SHA-256 is
`1e443cc405ff6c2203a23d3f0cb7785ff9d27e3b9286b049c8cc2a9151798056`;
verification-file SHA-256 is
`4709f5de4fe01363e5f8fa9c1df94c1cd65ce6685c39ba65d2ec213f40749adc`.
All 16 prediction arms finalized before labels were opened, and the
independent verifier checked recipe, stream, compute, frozen hashes, and score
recomputation. The selected-recipe result on a second untouched, disjoint
ten-task panel is reported below.

## Arm-specific horizon confirmation

The independently selected horizon recipes were frozen and evaluated on a
second untouched panel, disjoint from both preceding ten-task panels. The
mechanical challenge-only selection produced `task_17`, `task_18`, `task_19`,
`task_21`, `task_22`, `task_23`, `task_25`, `task_26`, `task_27`, and
`task_28`. Both submissions finalized before the solutions file was opened.

| Frozen selected recipe | Exact | Macro cell | TTT seconds | Peak TTT GiB |
| --- | ---: | ---: | ---: | ---: |
| No ID, LoRA LR 1e-3, 128 steps | **1/10** | **67.29%** | 713.47 | 7.75 |
| Factorized ID, LoRA LR 5e-4, 64 total / 8 ID steps | 0/10 | 66.29% | 365.63 | 7.82 |

No-ID solved `task_23`; factorized ID had no exact solve. Per-task best cell
accuracy was identical on the other nine tasks. On `task_23`, no-ID's two
attempts scored 95% and 100%, whereas factorized ID's attempts scored 90% and
0%. Thus the development-panel exact/macro advantage for factorized IDs did
not generalize. The efficiency result did: the ID recipe used half as many
total optimizer updates and was 1.95x faster, while finishing within one
percentage point of no-ID macro cell accuracy. That is meaningful evidence for
an accuracy/compute tradeoff, but not evidence that the current ID formulation
matches the longer no-ID recipe on exact solves.

Independent verification checked the disjoint-selection rule, frozen recipe
linkage to the preceding frontier, update and stream accounting, fresh
zero-initialized IDs, prediction-before-label ordering, artifact hashes, and
host-side score recomputation. Configuration SHA-256 is
`440b93af1bfccf98a416e37636c6fbdf12548c62bcb474438750c6929a0bd5ed`;
analysis SHA-256 is
`1492c61d177ae245c33212dbbe89d73b4bfa68b000fafbb9717d04f849d86ddb`;
verification-file SHA-256 is
`45534447c093deaa0704f44d79d795bf57b06f727619b115a04e0749404d98d5`.

## Matched AIRV128 shared-ID replication and fresh-panel gate

A sealed eight-arm follow-up is running on the first disjoint panel with a
larger AIRV128 decode. It directly compares no-ID LoRA at 64 and 128 updates;
factorized IDs at 64 LoRA updates and eight ID updates; and task-only shared
IDs at 64 LoRA updates with 4, 8, or 16 ID updates. All arms use one example
per task per update, physical batch 10, four training views, decode batch 64,
and 128 inference views. The task-only shared condition deliberately assigns
the same learned task row to every support pair and augmentation of a task.

This panel is now a replication/recipe-selection panel, not an untouched
confirmation: its labels were opened by the earlier selected-recipe run. The
new prediction processes still receive no solutions and all eight predictions
must finalize before this run's analyzer opens labels, but that procedural
boundary does not erase the panel's prior research use. The first two no-ID
prediction artifacts are complete and independently checked as label-free.
The 128-step loss trajectory reproduces the 64-step trajectory exactly through
update 64, then ends at loss `0.001171`; it took 665.57 seconds for TTT and
437.06 seconds for AIRV128 decode. No score is available until all eight arms
finish.

If the best shared-ID arm passes the frozen competitiveness rule, the next
launcher evaluates it against the independently selected no-ID arm on
`task_31` through `task_40`. Those tasks are disjoint from all three prior
local panels, are selected from challenge structure alone, and receive fresh
zero-initialized task IDs. The gate accepts either a direct quality match
(no fewer exact solves and macro accuracy within one percentage point) or a
near-quality efficiency tradeoff (at most one fewer exact solve, macro within
two points, and at least a 1.33x TTT speedup). Prediction artifacts must again
finalize before host-side scoring. This is fresh relative to the local tuning
sequence, while the separately documented step-17,800 validation-exposure
caveat still applies to the base checkpoint.

### Verified AIRV128 frontier result

All eight prediction arms completed before this run opened the solutions file,
and the dedicated verifier independently recomputed the scores and wrote
`VERIFY_COMPLETE`. The panel is a recipe-selection replication, not an
untouched estimate, because these task labels had been used by an earlier
experiment.

| Arm | Exact | Macro cell | TTT seconds | Decode seconds |
| --- | ---: | ---: | ---: | ---: |
| No ID, LoRA LR 1e-3, 64 steps | 1/10 | 44.53% | 320.52 | 419.07 |
| No ID, LoRA LR 1e-3, 128 steps | 1/10 | 50.60% | 665.57 | 437.06 |
| Factorized ID, LoRA LR 1e-3, 64/8 steps | 1/10 | 50.60% | 329.40 | 404.60 |
| Factorized ID, LoRA LR 5e-4, 64/8 steps | 1/10 | 50.60% | 321.25 | 434.47 |
| Shared task ID, LoRA LR 5e-4, 64/8 steps | 1/10 | 50.60% | 322.01 | 388.27 |
| Shared task ID, LoRA LR 1e-3, 64/4 steps | 1/10 | 50.60% | 330.90 | 421.11 |
| **Shared task ID, LoRA LR 1e-3, 64/8 steps** | **1/10** | **57.95%** | **337.94** | **384.99** |
| Shared task ID, LoRA LR 1e-3, 64/16 steps | 1/10 | 57.83% | 332.27 | 406.43 |

Every arm solved `task_2` and no other task. The selected shared-ID recipe
therefore does not add an exact solve on this panel. It does improve macro cell
accuracy by 7.35 percentage points relative to the independently best no-ID
128-step arm, while using half as many LoRA updates and 1.97x less TTT time.
The 8-ID-update arm also narrowly beats the 16-ID-update arm, which supports
early ID stopping. The result is not explained by augmentation-specific rows:
the selected shared condition has only ten fresh task rows (81,920 prompt
parameters), and every pair/view from a task uses that same row.

The analysis SHA-256 is
`8315cd4384bf362e77e594240d810d990097ed370715d1d4dcaa6cc0690a6571`;
the verification file binds that analysis, the frozen frontier, all eight
submission hashes, the solutions hash, and verifier SHA-256
`a9d55732ae9a9b5d01c55eb53f36a935cddbef2caba098886037f0f22bfe0d5d`.

Both preregistered acceptance rules passed. The follow-up on untouched
`task_31` through `task_40` then ran automatically. Its frozen reference was no
ID, LoRA LR `1e-3`, 128 updates; its candidate was shared task ID, LoRA LR
`1e-3`, ID LR `1e-2`, 64 total LoRA updates, and 8 ID updates. Both used group
size 10, one support example per task/update, four training views, AIRV128, and
decode batch 64.

| Fresh frozen recipe | Exact | Exact tasks | Macro cell | TTT seconds | Decode seconds |
| --- | ---: | --- | ---: | ---: | ---: |
| No ID, 128 steps | 1/10 | `task_40` | 50.13% | 975.85 | 400.27 |
| **Shared task ID, 64/8 steps** | **1/10** | `task_40` | **64.30%** | **482.94** | 407.30 |

The fresh shared-ID arm retained the exact solve, improved macro cell accuracy
by 14.17 percentage points, and reduced TTT wall time by 2.02x. This is a
stronger result than the recipe-selection panel because task IDs 31--40 were
disjoint from all earlier local tuning panels and selected without labels.
Both predictions finalized before the host-side analyzer opened solutions, and
the verifier confirmed fresh zero-initialized local task rows, prior-panel
disjointness, recipe linkage, stream accounting, and both submission hashes.

No-ID submission SHA-256 is
`d270cbe9774de4186664c4f28c4e1350c4ceb7fc5dd350a35fd2c996e9b6c5ac`;
shared-ID submission SHA-256 is
`1365d926b7c13863625ee632697aa50c36304d1451f62dbd012fd9bdc64e1216`;
analysis SHA-256 is
`112936cf3246c744a1b123838ed27fb5abcd65021ad3115095d8ac603064a62c`;
verification-file SHA-256 is
`5f800e2352f54ab23cc28f231305a8316727bde9e606ccf9d81f924cf4ec10b7`;
and verifier-code SHA-256 is
`34da4bdd2702a8820220e7d5a739e97305ea9c1072c991910faa0ffbd22408ca`.

This confirmation promotes shared task IDs as the preferred 2B groupwise-TTT
recipe for the pending continued-checkpoint evaluation. It does not prove that
IDs increase exact solve count: both fresh arms solved only `task_40`. It does
show reproducible exact preservation, substantially better partial accuracy,
and approximately half-cost adaptation against a no-ID arm allowed its own
stronger 128-step horizon.

## Cross-model transfer queue

If the untouched 2B confirmation preserves a useful accuracy/compute tradeoff,
the same design will be transferred to CodeT5-large, NVARC Qwen 4B,
support-free DRM W1280, and T5Gemma. Each transfer must retain the model's own
strong no-ID stopping point and evaluator rather than copying Qwen 2B's LR or
horizon blindly. The common contract is:

- fresh zero-initialized task IDs for every evaluation/private task;
- no augmentation identity folded into a task row; add a separate view row
  only when the model and ablation require it;
- prediction-before-label scoring and fixed challenge-only panels;
- matched support stream, AIRV views, rank/adapter capacity, and decode limits;
- independent horizon/LR selection for no ID and ID;
- wall time, examples/s, peak VRAM, exact tasks, cell accuracy, hashes, and
  solved-task overlap recorded for ensemble decisions.

W1280 evaluation may use its durable checkpoint, but its explicitly stopped
pretraining lineage is not to be restarted. Cross-model promotion requires
either exact-solve preservation with a material speedup or complementary exact
solves at acceptable cost; partial accuracy alone is not sufficient for an
ensemble claim.

## Active maximum-group scaling extension

The idle RTX 3090 is now testing all previously opened development tasks
`task_1` through `task_30` in one shared-LoRA group at physical batch 30. This
is explicitly a scaling/mechanism study, not a fresh confirmation score. All
nine arms use four training views, AIRV128, decode batch 64, rank-16 LoRA, and
the identical ordered task/pair/view stream. Predictions must all finalize
before the analyzer opens labels.

The preregistered no-ID arms use 128 updates at LoRA LR `1e-3`, `2e-3`, and
`3e-3`, plus a 192-update `2e-3` arm. Shared-task-ID arms use 64 updates at the
same three LoRA rates plus a 96-update `2e-3` arm; task rows use LR `3e-2` and
stop after eight updates. A factorized task-plus-view control uses LoRA LR
`2e-3`, 64 total updates, ID LR `3e-2`, and eight ID updates. This deliberately
allows no ID 2--3 times the adaptation horizon instead of comparing it only at
the shorter ID horizon.

The owned service
`arc-local3090-nvarc-qwen2b-group30-airv128-20260903.service` started at
2026-09-03 22:33 CDT after confirming no unrelated compute process occupied
the GPU. The first no-ID arm reached update 1/128 with loss `0.111784`; group
batch 30 used about 19.5/24 GiB device memory and reached 100% utilization,
confirming that the maximum group fits but leaves little room for a larger
physical group on this GPU. The service writes only to approved Acer storage
under
`groupwise_shared_airv128_group30_scaled_horizons_v128_db64_r16`.
At update 16/128, the first no-ID arm's loss had fallen from `0.111784` to
`0.054007`; device use remained about 19.5 GiB with 100% utilization and no
restart. The observed 16.3 seconds/update implies roughly 4.2 hours of TTT
across all 928 preregistered optimizer updates. Including nine AIRV128 decodes,
the conservative whole-frontier ETA is approximately 6--8 hours from launch.
At update 32/128, loss fell further to `0.020520` with the same bounded device
memory. This confirms that batch 30 is not merely allocation-safe: the first
large-group no-ID optimization trajectory is numerically stable and learning.
Because the deterministic four-pair/four-view stream repeats every 16 updates,
updates 16 and 32 are the same position in consecutive stream cycles. Their
`0.054007` to `0.020520` reduction is therefore a meaningful within-example
convergence comparison; update 1's different pair/view position should not be
treated as a strictly matched loss datum.
The third matched stream cycle reached `0.010725` at update 48, giving a
same-position sequence of `0.054007 -> 0.020520 -> 0.010725`. The large shared
adapter is continuing to fit the mixed support stream smoothly; whether this
low training loss preserves task-specific test transformations remains the
central AIRV128 question.
At the 64-update horizon used by the shorter ID arms, the same-position no-ID
loss was `0.009730`. The improvement from update 48 is now small compared with
earlier cycles, so support-stream loss is approaching a floor by 64 updates.
This does not replace the preregistered 128/192-step no-ID accuracy controls:
earlier panels showed that exact or partial test accuracy can keep changing
after training loss has flattened.
The first 31 measured update intervals process about 1.845 examples/s. That is
slightly below the sealed group-10 rates of 1.923 examples/s for no-ID/128 and
1.894 examples/s for shared-ID/64. Projected TTT cost is therefore about 69.4
seconds per task at 128 updates, versus 66.6 seconds per task for group 10.
Thus group 30 has already reached the 3090's throughput plateau: its potential
benefit is consolidating more tasks into one adapter and changing the accuracy
frontier, not a further raw-throughput gain beyond group 10. The 64-update ID
arms can still be approximately twice as fast per task as the stronger
128-update no-ID arm if they preserve accuracy.
The frozen preregistration SHA-256 is
`f608de754229f4ca4a8f8ea2291ab3aa39d68c7a94b3ecf69ed60a9622e4da39`;
the runner, analyzer, and independent verifier hashes are respectively
`38764cab8faaaeb27b63f3ff9939f0eb0cc1a64bf5597190922b6c63fadb9ad4`,
`c7f2375da2bc6651a51164f93179c0af3ee6cb79b65070038a6289ae86c85c4d`,
and `353dc973aa7489ba274d1ca4dfcf2baf8be6ac368242fa47f903a1350e63fa57`.
The live copies match those bound hashes.
An end-to-end synthetic receipt test also exercised all nine configured arms
and all 30 task IDs through the frozen analyzer and independent verifier,
including the label gate, exact rescoring, task/pair/view counts, optimizer
horizons, prompt stopping, code/input hashes, and final marker path. It passed
without altering any preregistered file.

A source-level compute audit confirms that every optimizer update contains
exactly one transformed support example per task, that input tokens are masked
from the loss, and that all arms use the same deterministic pair/view cycle.
The no-ID/shared/factorized comparisons are therefore matched in examples and
updates at each declared horizon. One retained nuance is that the Hugging Face
causal-LM loss is averaged over assistant target tokens, not first averaged per
task. Tasks with larger output grids contribute more gradient tokens. This is
identical across compared arms and does not invalidate their relative result,
but “equal examples per task” should not be described as exactly equal gradient
mass per task.

At update 80/128, the first group-30 no-ID arm reached loss `0.004864`. This is
the fifth observation at the same 16-update stream-cycle position and extends
the sequence `0.054007 -> 0.020520 -> 0.010725 -> 0.009730 -> 0.004864`.
The service remained on its original process with approximately 19.5 GiB
process memory, 20.2/24 GiB device memory, 100% GPU utilization, and no restart.
This remains training evidence only; it is not an accuracy result until the
arm's AIRV128 predictions are sealed.
At update 96/128, the same-position loss fell again to `0.002945`. The local
frontier is therefore three quarters through its first TTT arm with a stable,
monotone six-cycle matched-position loss trajectory and still no restart.
Update 112/128 extended that trajectory to `0.002335`; one training cycle now
remains before the first arm begins its sealed AIRV128 decode.
The live trainer environment contains none of `SOLUTIONS`, `ARC_SOLUTIONS`, or
`ARC_SOLUTION_PATH`, and none of its open file descriptors resolves to a
solution file. Recomputed hashes of the active runner, analyzer, verifier, and
frontier configuration still exactly match the four frozen values above.
The first no-ID arm completed all 128 optimizer updates at 23:08 CDT with final
same-position loss `0.001897` and immediately entered AIRV128 decoding. This is
still explicitly unscored: no completion marker or submission existed at the
transition, and the next arm cannot begin until the current runner atomically
finalizes them.

A separate label-blind per-arm auditor is now available at
`scripts/audit_nvarc_qwen_prediction_only.py` (SHA-256
`16a644c0cb00b5dcf5e3996b4549b0c675ab0a143715e59d6449d6cd16dab893`).
It has no solutions argument and checks the completion/failure markers,
challenge/config/result/submission hashes, exact task and query coverage,
two valid grid attempts per query, null score state, group and optimizer
accounting, per-task pair/view stream counts, AIRV request counts, decode-token
hash presence, timings, and memory peaks. It passed both a prior 128-step
no-ID AIRV128 run and a prior 64-step shared-ID AIRV128 run. The current arm
will be audited with this tool only after its atomic `COMPLETE` marker appears.
As a negative control, the auditor rejected a structurally valid historical
run whose result already contained a score and score receipt, exiting nonzero
with `run was scored`; it therefore cannot silently certify post-label output
as prediction-only.

The first group-30 arm, no ID at LoRA LR `1e-3` for 128 updates, atomically
completed at 23:24 CDT and passed that prediction-only audit before the second
arm began. It processed 3,840 TTT examples in 2,097.42 seconds (1.831
examples/s), then generated all 3,840 requested AIRV attempts in 983.41 seconds;
1,849 attempts parsed as valid grids (48.15%). Peak allocated memory was
18,876,942,336 bytes for TTT and 15,647,939,584 bytes for decode. Total runner
elapsed time was 3,085.26 seconds. The submission SHA-256 is
`1e84d1ce8eeb9fa6d7b66a7801d90fec32bf5badcf45c82b548052ee97f5ab10`,
the result SHA-256 is
`bb081636ad5f2c3bfad7cd9bb5e866db47047174f98d2ded8d364757b2c024ee`,
and the prediction-audit SHA-256 is
`0615e3e406ec0d785448156c025bd8639cb85722c16cdd5a3825e8c1a9a63dc6`.
The audit covers all 30 tasks and records null score state. Labels remain
unopened for this frontier. The second no-ID arm, LoRA LR `2e-3` for 128
updates, started on a new owned process and reproduced the expected reset loss
`0.111784` at update one; its environment and file descriptors again expose no
solution path.
Using the first arm's measured 16.386 seconds/update and 983.41-second decode,
the preregistered 928-update, nine-decode frontier projects to about 6.68 hours
plus small model-reload overhead, or approximately 05:15 CDT on 2026-09-04.
This replaces the earlier broad 6--8 hour estimate without changing any arm.
At the first matched stream-cycle boundary, the second no-ID arm (LoRA LR
`2e-3`) reached loss `0.043669` at update 16, versus `0.054007` for LR `1e-3`.
The higher LR is fitting the support stream faster so far, but the selection
remains based on sealed AIRV128 accuracy rather than training loss.
At update 32, LR `2e-3` remained ahead on matched-position support loss,
`0.018451` versus `0.020520` for LR `1e-3`, although the margin narrowed from
the update-16 comparison. The optimization remains stable.
At update 48, that ordering reversed: LR `2e-3` recorded `0.012785`, versus
`0.010725` for LR `1e-3`. This reinforces why loss snapshots are diagnostic
only and why the sealed AIRV128 comparison is necessary.
At update 64, which is the total-update horizon used by the shorter shared-ID
arms, LR `2e-3` moved below LR `1e-3` again: `0.007963` versus `0.009730`.
Both no-ID recipes continue to 128 updates, so this is a matched intermediate
diagnostic rather than the no-ID selection point.
At update 80, LR `2e-3` was slightly above LR `1e-3` again, `0.005323` versus
`0.004864`. The repeated small crossings show broadly similar support-fit
convergence rather than a decisive loss-based LR winner.
At update 96, LR `2e-3` rose to `0.007105` while the matched LR `1e-3` value
was `0.002945`. Because these observations share the identical stream-cycle
position, this is evidence of greater late-stage oscillation at the higher LR,
not a different support example. It remains possible that the broader update
trajectory decodes better, so the arm continues unchanged to AIRV128.

At 23:55 CDT the second arm remained healthy on its original process with
19,480 MiB process GPU memory, 20,166/24,576 MiB device memory, and 100% GPU
utilization. It had not yet emitted the update-112 boundary, and no label-side
analyzer or solution-bearing process had started. The nine-arm frontier and
its approximately 05:15 CDT completion estimate therefore remain unchanged.

The second no-ID arm reached update 112 at loss `0.007871` and completed update
128 at loss `0.007280` at 00:01 CDT. This is materially above the matched
LR-`1e-3` final-position loss `0.001897`, confirming the higher LR's late-stage
oscillation, but accuracy selection remains deferred. It immediately entered
its preregistered AIRV128 decode with labels still unavailable to the runner.

An independent 00:12 CDT identity audit found the original service main PID
3118542 with zero restarts and the expected decoder child PID 3131903. None of
`SOLUTIONS`, `ARC_SOLUTIONS`, or `ARC_SOLUTION_PATH` was present in that
child's environment, and none of its open file descriptors resolved to a path
containing `solution`. The active evaluator, dependency, runner, correct
group-30 analyzer, and correct group-30 verifier all still match the hashes in
the immutable frontier configuration (`f608de754229f4ca4a8f8ea2291ab3aa39d68c7a94b3ecf69ed60a9622e4da39`).
Only the first arm had a completion marker, `FRONTIER_COMPLETE` was absent,
and therefore the label-side analyzer had not started. The similarly named
generic analyzer/verifier are not part of this run; checking their hashes
would not be evidence about the frozen frontier.

The LR-`2e-3` no-ID arm atomically completed at 00:16 CDT and passed the
solutions-free prediction auditor before the next arm loaded. It processed
3,840 TTT examples in 2,105.27 seconds and all 3,840 AIRV requests in 997.06
seconds; 1,841 generations parsed as valid grids (47.94%). Peak allocated
memory was 18,876,942,336 bytes during TTT and 15,647,939,584 bytes during
decode. Total elapsed time was 3,106.06 seconds. Result, submission, and audit
SHA-256 values are respectively
`bc1b79c00ac62bd1c88c228eec7d5bd60f839d5864b569f8b862c0fe8ae7b526`,
`7bc641ea1fcf7c1e74180fa6ca138f4067df907f0967c51754b605debd693061`,
and `efbbf10538c82caa103b0a828ea6401ec11dd41e42cd82cb8899440049bc4793`.
The audit covers all 30 tasks and retains null score state.

Relative to LR `1e-3`, LR `2e-3` was 0.37% slower in TTT, 1.39% slower in
decode, and 0.67% slower end to end, all operationally equivalent. Its valid
parse rate was 0.21 percentage points lower. A challenge-only output comparison
found identical attempt 1 on 17/30 queries, identical two-attempt records on
14/30, and at least one shared candidate on 20/30. Thus the learning-rate
change materially altered predictions despite matched compute; labels remain
necessary to select between them, and remain unopened until all nine arms
seal. The wrapper then launched the preregistered no-ID LR-`3e-3`, 128-update
arm on a fresh PID with zero service restarts.

The final group-30 verifier was audited specifically against the concern that
the best no-ID recipe may need more steps than the best ID recipe. Its frozen
selection key is exact-task count first, macro best-attempt cell accuracy
second, then fewer optimizer updates, TTT time, and arm name only as
tie-breakers. No-ID and shared-ID are selected from separate mode pools. Five
new regression tests in
`tests/test_verify_nvarc_qwen2b_groupwise_shared_airv128_group30.py`
(SHA-256
`922eddb2bedf46d97089c80560f95708bbdb01b06746bc850080e9c9f120afd1`)
prove that the preregistration contains no-ID horizons 128/192 and shared-ID
horizons 64/96; a 192-step no-ID arm wins if it solves more tasks; a 96-step
ID arm wins on higher macro accuracy; and fewer updates matter only after both
accuracy criteria tie. The test did not modify the active verifier: its
SHA-256 remains the frozen
`353dc973aa7489ba274d1ca4dfcf2baf8be6ac368242fa47f903a1350e63fa57`.

A reusable label-free progress summarizer is now available at
`scripts/summarize_nvarc_prediction_only_frontier.py` (SHA-256
`2173f7551d64b21178eb261a3e36e8ae3fea70af1ae9ce191c36898b54e96c23`).
It accepts no solutions argument and includes an arm only after verifying its
completion marker, prediction-only audit status, null score state, and
config/result/submission hashes. It reports compute, parse rate, and all
pairwise attempt agreements while listing unaudited arms as pending. Three
focused positive/negative/parser tests pass; their SHA-256 is
`45bd6cde493731f1df739c142671d6a0fb9f8e0cbfa3de08f832e0b829ee3094`.
The current two-arm `prediction_progress.json` has SHA-256
`42a51bd8dfd6f3020be0e0ae826eebcfeca4b574f6c8f528a0f00114d850a6f3`,
explicitly records `solutions_opened=false`, and preserves the seven remaining
arms as pending. The first arm's standard in-run audit receipt was recreated
from immutable outputs and exactly reproduced its previously recorded SHA
`0615e3e406ec0d785448156c025bd8639cb85722c16cdd5a3825e8c1a9a63dc6`.

The LR-`3e-3` no-ID arm reached its first matched boundary at update 16 with
loss `0.040064`, below LR `2e-3` at `0.043669` and LR `1e-3` at `0.054007`.
This is early support-fit evidence only; all three continue to sealed AIRV128
outputs before the delayed label-side selection.

At update 32, LR `3e-3` rose relative to the other matched traces: its loss was
`0.023959`, versus `0.018451` for LR `2e-3` and `0.020520` for LR `1e-3`.
Thus the fastest initial fit has already crossed behind both lower learning
rates. This again argues against choosing by one loss boundary; the arm remains
stable and continues unchanged to its sealed decode.

The LR-`3e-3` arm then became clearly unstable at the longer horizon. Its
matched update-48 loss spiked to `3.335573`, compared with `0.010725` for LR
`1e-3` and `0.012785` for LR `2e-3`; at update 64 it remained elevated at
`2.551403`, versus `0.009730` and `0.007963`. Both values were finite, the
runner's process remained alive at 100% utilization, and the service retained
zero restarts, so the preregistered arm was not manually stopped. It continues
to a sealed AIRV128 output for an unbiased failure measurement, but the loss
trace already rejects LR `3e-3` as a stable long-horizon no-ID optimization
setting.

At update 96 the LR-`3e-3` loss was still `2.440421`. The sequence
`3.335573 -> 2.551403 -> 2.476492 -> 2.440421` from updates 48 through 96
shows only slow recovery inside a qualitatively failed high-loss basin, not a
brief spike. The process and service remained healthy, finite, and unrestarted.

The failed LR-`3e-3` trajectory stayed elevated through update 112
(`2.473965`) and ended update 128 at `2.528268`. Its complete matched-boundary
sequence was `0.111784, 0.040064, 0.023959, 3.335573, 2.551403, 2.476492,
2.440421, 2.473965, 2.528268` for updates 1, 16, ..., 128. The runner then
entered AIRV128 decode without opening labels. GH200 simultaneously advanced
from its verified step-2,500 checkpoint to step 2,525 at 10.719 examples/s,
confirming clean continuation after serialization and the low-priority audit.

The divergent LR-`3e-3` arm atomically sealed at 01:10 CDT and passed the
solutions-free auditor. It processed the same 3,840 training examples in
2,106.44 seconds and spent 1,110.92 seconds on all 3,840 AIRV requests, but
**zero generations parsed as valid grids**. This is the expected downstream
signature of the failed adapter rather than merely a poor loss proxy. Peak TTT
and decode allocation remained the matched 18,876,942,336 and 15,647,939,584
bytes. Result, submission, and prediction-audit SHA-256 values are
`3441e1cd534f045e6285d8e3d7a529ca9201e1af3cba8d04084479cb7a0c0581`,
`034150d82b0598c322b818d6d19370b41ab438522c0c9ad472cb2103874433a3`,
and `8596f0dbcf97d7fa1f2a2c6e1ef028533eba29d8c837a09ec9d63f607848c2fd`.
The 1,110.92-second decode was 13.0% slower than LR `1e-3` despite producing no
parseable outputs.

The refreshed three-arm prediction-only progress receipt has SHA-256
`994a292d96c09a82d86ecdd5084deb0fffda4d951024ddacaefdc15651b1f078`.
It records 0/3,840 valid decodes for LR `3e-3` and still carries null score
state. Its apparent candidate overlap with lower-LR arms is partly the common
`[[0]]` fallback used when no grid parses, so it is not evidence that the
divergent arm learned matching solutions. The wrapper next launched the
critical no-ID LR-`2e-3`, 192-update horizon on fresh PID 3155256; update one
again reproduced loss `0.111784`, with zero service restarts.

The 192-step LR-`2e-3` horizon also reproduced update-16 loss `0.043669` to all
six logged decimals, exactly matching the independent 128-step LR-`2e-3` arm.
Because total horizon is the only recipe difference, the shared prefix through
update 128 is an internal determinism check; the eventual full-precision loss
arrays will be compared after this arm seals. Only updates 129--192 constitute
additional training evidence for the longer-horizon question.

Update 32 also replayed exactly to all six logged decimals (`0.018451`). The
192-step arm therefore matches the sealed 128-step arm at updates 1, 16, and
32 while remaining on its original process at full utilization.

Update 48 likewise replayed the shorter arm exactly (`0.012785`). This is also
the boundary where LR `3e-3` jumped to `3.335573`, so the stable LR `2e-3`
long-horizon control cleanly separates total horizon from the excessive-LR
failure.

A dedicated solutions-free horizon auditor is now frozen at
`scripts/audit_nvarc_noid_horizon_prefix.py` (SHA-256
`7bfa6e2c6cf8e3e539de2358e11a00cb87eeb56afeac8553216c06b434cd3e88`).
After both arms have their independent prediction-only audit receipts, it
requires the complete 128-value loss history to equal the first 128 values of
the 192-step arm at full JSON precision. It also requires identical group
seed, initial loss, physical batch, task ordering, and every configuration
field except the two preregistered horizon fields. The output retains null
score state, summarizes only the new 64-loss tail, records prediction
agreement, and binds both arms' config/result/submission hashes. It accepts no
solutions path. Three focused tests prove exact-prefix acceptance, rejection
of a one-float drift, and absence of a solutions argument; the test SHA-256 is
`11603514882415a28643153a2aef49a79a285dee0b880bbdfaf54cb4c2957ad0`.
Together with the three progress-summarizer tests, all six tests pass. The
auditor will run only after the 192-step arm atomically seals and receives its
ordinary prediction-only audit.

At 01:25 CDT the 192-step process remained the original PID 3155256 under
service main PID 3118542, with zero service restarts. The latest completed
boundary was update 48. No label-side analyzer had started, so this added
instrumentation did not disturb the active run or relax delayed scoring.

Update 64 replayed exactly to all six logged decimals as well (`0.007963`).
The longer arm has therefore reproduced every emitted boundary of the shorter
LR-`2e-3` arm from update 1 through 64. Its first additional-horizon update is
still 129; no conclusion about the value of extra no-ID training is drawn
from this shared prefix.

Update 80 subsequently reproduced the shorter arm's logged value `0.005323`.
The six emitted checks at updates 1, 16, 32, 48, 64, and 80 are all matched;
the automated full-precision receipt remains the stronger final test.

Update 96 also replayed exactly (`0.007105`). Seven emitted boundaries now
match the sealed 128-step control, including the same late-horizon oscillation
rather than an artificially smoothed trace. The run remains inside the shared
prefix and continues unchanged.

Update 112 reproduced `0.007871`, matching the shorter arm for the eighth
emitted boundary. One shared-prefix boundary (update 128) remains before the
longer arm begins its 64-update extension.

At 01:45 CDT, update 128 reproduced the shorter arm's final logged value
`0.007280`. All nine emitted boundaries from update 1 through 128 therefore
match to the runner's six-decimal log precision. The arm is now entering its
preregistered updates 129--192, which are the first training work absent from
the shorter control. This establishes the intended experimental transition;
the sidecar will still require all 128 stored float values to match exactly
after the run seals.

The measured update-1 to update-128 interval was 2,691 seconds, or 21.02
seconds/update including initial model setup amortized over this prefix. At the
recent steady 16-update cadence of about 264 seconds, the 64-step extension
projects to finish near 02:03 CDT, followed by roughly 16--19 minutes of
AIRV128 decode. This places the next-arm handoff near 02:20 CDT if decode
throughput remains comparable to the sealed 128-step arms.

The first new tail checkpoint, update 144, reported loss `0.012948`. Because
the 16-example pair/view cycle repeats exactly at each logged boundary, this
is directly comparable to update 128's `0.007280`: the same-position loss rose
77.9% over the first added cycle. It is still finite and far below the
LR-`3e-3` divergence, so the preregistered arm continues. This is early evidence
that more no-ID updates may amplify the LR-`2e-3` oscillation rather than
monotonically improve support fit; AIRV128 accuracy remains decisive.

Update 160 strengthened that warning: same-position loss rose again to
`0.033133`, 2.56x update 144 and 4.55x update 128. This is a three-cycle upward
sequence at an identical stream position (`0.007280 -> 0.012948 -> 0.033133`).
Values remain finite and the run remains healthy, so stopping now would bias
the registered horizon comparison. The arm continues through updates 192 and
sealed decoding, but the training trace currently disfavors extending no-ID
LR `2e-3` beyond 128 steps.

Update 176 continued upward to `0.043786`. The matched-position tail is now
`0.007280 -> 0.012948 -> 0.033133 -> 0.043786` across updates 128, 144, 160,
and 176. The newest increase is smaller than the prior jump, but loss is now
6.01x its value at the selected 128-step boundary. One 16-update cycle remains
before decoding.

The final update 192 partially recovered to `0.013723`, but remained 1.89x the
update-128 same-position loss. The complete logged extension-boundary sequence
is `0.012948, 0.033133, 0.043786, 0.013723` at updates 144, 160, 176, and 192.
Thus extra training did not diverge catastrophically, but ended with worse
same-position support loss than the 128-step stopping point. At 02:03 CDT the
runner entered its sealed AIRV128 decode. No result, completion marker, score,
or horizon receipt is claimed until decode and both sidecar audits finish.

The 192-step arm atomically completed at 02:20 CDT and both solutions-free
sidecars finished successfully. The full-precision receipt status is
`verified_exact_horizon_extension`: all 128 stored prefix losses are exactly
equal, and the only config differences are `steps_per_group` and
`training_examples_per_task` (128 versus 192). The 64 new losses have mean
`0.0883540`, minimum `0.00340283`, maximum `1.42653024`, and final
`0.01372289`. The maximum occurred at update 174; 16/64 tail updates exceeded
0.05, 9 exceeded 0.1, three exceeded 0.5, and one exceeded 1.0. Thus the sparse
logged boundaries understated a genuine mid-tail instability.

The longer arm used 3,160.08 seconds for TTT and 1,031.03 seconds for decode,
4,194.62 seconds total. Relative to the matched 128-step arm, this is 50.10%
more TTT time, 3.41% more decode time, and 35.05% more end-to-end time. Valid
AIRV parses fell from 1,841/3,840 (47.94%) to 1,785/3,840 (46.48%), a decline
of 56 attempts or 1.46 percentage points. Peak allocations remained exactly
matched at 18,876,942,336 bytes for TTT and 15,647,939,584 for decode. The
two submissions retain at least one common candidate on 23/30 queries, but
only 16/30 first attempts and 10/30 full two-attempt records are identical.
This proves that the extra horizon materially changed predictions without
improving parse rate; exact and cell accuracy remain deliberately unscored.

The longer result, submission, prediction-audit, and horizon-audit SHA-256
values are respectively
`ad68a1665aae312786926ae652b7a090cfcee52abe73d72fdf3d4202d1fab36a`,
`4c5c8212d1ea45499173676e6e6089ada5e2a160f0bdd1c55f8ae69a8fe04e63`,
`fb83e10d306f3097ce021650afbf9a8a0bd5d5c4d380f031a66528c5c4aa20dd`,
and `1bfc74e483f55369653f1f5cb5fb1734385b86643106e54c504351dad1a2d2c7`.
The refreshed four-arm prediction-only progress receipt has SHA-256
`ad27aa06f7e0fdfd590a0bebc8c91ed8863f9862f8f982756811fa199dc27a34`
and still records null score state with five arms pending.

The wrapper immediately launched the first shared-task-ID arm, LoRA LR `1e-3`
for 64 updates with prompt LR `3e-2` and only eight prompt-row updates. It
reproduced initial loss `0.111784` on fresh PID 3169412. Process GPU memory is
19,806 MiB, about 324 MiB above the preceding no-ID decoder/trainer process;
the service main PID remains 3118542 with zero restarts.

At update 16 the shared-ID LR-`1e-3` arm reported loss `0.082677`, versus
`0.054007` for the matched no-ID LR-`1e-3` stream, 53.1% higher. The fresh ID
rows stopped updating after step eight as registered, so this boundary already
includes eight subsequent LoRA-only updates. The early conditioning has not
accelerated support fitting in this large group at this LR; later AIRV128
quality may still differ, and the arm continues unchanged.

At update 32, shared-ID loss fell to `0.035845` but remained 74.7% above the
matched no-ID LR-`1e-3` value `0.020520`. The conditioned arm is learning, yet
its support-fit gap widened in relative terms after the ID rows froze. This
continues to argue that any benefit must come from task separation or decoding
quality rather than faster minimization of the shared support objective.

Update 48 reached `0.019435`, 81.2% above the matched no-ID value `0.010725`.
The absolute gap has narrowed since update 16, but the relative gap has widened
at both later boundaries. Sixteen LoRA-only updates remain before the shared-ID
arm enters AIRV128 decode.

The arm finished update 64 at `0.013746`, 41.3% above matched no-ID
`0.009730`. Its matched logged trajectory was worse at every post-initial
boundary, but the relative gap narrowed sharply in the final cycle. At 02:38
CDT it entered AIRV128 decoding. The result remains prediction-only and
unscored until the completion-gated audit seals it.

The first shared-ID arm atomically completed at 02:54 CDT and passed the
solutions-free prediction audit. TTT took 1,056.58 seconds, decode 985.58
seconds, and total runner time 2,046.10 seconds. It produced 1,823/3,840 valid
AIRV grids (47.47%). Against matched no-ID LR `1e-3` at 128 updates, shared ID
used 49.62% less TTT time (**1.99x TTT speedup**) and 33.68% less end-to-end
time (**1.51x**), while decode time was effectively unchanged (+0.22%). Valid
parse rate declined by 26 generations, or 0.68 percentage point. TTT peak
allocation increased by 313.3 MiB and decode peak by 122.8 MiB, the modest
cost of the fresh conditioning tables/path.

Predictions changed materially: 15/30 attempt-1 grids and 14/30 full
two-attempt records match the no-ID LR-`1e-3` output, while 18/30 queries share
at least one candidate. Result, submission, and audit SHA-256 values are
`2ebfd27d0564119fec34425dd75b821119bb5f577493accf50d2b4a9dec1cc0c`,
`c17c0505ed4a7eb578f7005d21fa0596e7e801d6f9829fd635935a42968f0d19`,
and `2dcace08a6c6ea212a501fcf9a65591a3e793ce1d79bac7d4b9edb16273d9387`.
The five-arm prediction-only progress receipt has SHA-256
`14ce7970b01767bde3ba1d1662e520504e6b4b54e289ea0012b168d2f0a90662`
and null score state. This verifies the large-group speed hypothesis but not
accuracy preservation.

The wrapper then launched shared task ID at LoRA LR `2e-3`, the same prompt LR
`3e-2`, 64 total updates, and eight ID updates on fresh PID 3174949. Initial
loss again reset to `0.111784`; the service retains zero restarts.

At update 16, shared-ID LR `2e-3` reached loss `0.063667`. This is 23.0% below
the shared-ID LR-`1e-3` arm's `0.082677`, so the higher LoRA LR improves early
fit within the ID-conditioned family. It remains 45.8% above the matched no-ID
LR-`2e-3` value `0.043669`, however; task IDs again have not accelerated the
support objective by the first post-ID-freeze boundary.

At update 32, shared-ID LR `2e-3` reported `0.037767`. Its update-16 advantage
over shared-ID LR `1e-3` reversed: it is now 5.4% above that arm's `0.035845`.
It is also 2.05x the matched no-ID LR-`2e-3` loss `0.018451`. The two shared-ID
learning rates are converging toward similar support fit, with neither yet
matching its no-ID counterpart.

Update 48 reached `0.020383`, only 4.9% above shared-ID LR `1e-3`
(`0.019435`) but 59.4% above matched no-ID LR `2e-3` (`0.012785`). The two
shared-ID LRs remain nearly tied on late support fit despite their different
early trajectories.

The LR-`2e-3` shared arm ended update 64 at `0.014825`, 7.8% above shared-ID
LR `1e-3` (`0.013746`) and 86.2% above matched no-ID LR `2e-3` (`0.007963`).
It entered AIRV128 decode at 03:12 CDT. On support loss alone, LR `1e-3` is the
slightly better shared-ID setting, but sealed predictions remain the selection
evidence.

The shared-ID LR-`2e-3` arm atomically completed at 03:30 CDT and passed its
prediction-only audit. It used 1,056.86 seconds for TTT, 1,079.84 seconds for
decode, and 2,140.53 seconds total, with the same 19,205,434,368-byte TTT and
15,776,717,824-byte decode peaks as shared LR `1e-3`. TTT time differs by only
0.03%, confirming identical adaptation cost, but decode was 9.56% slower and
end-to-end runtime 4.61% slower. It produced 1,688/3,840 valid grids (43.96%),
135 fewer than shared LR `1e-3`, a 3.52-point drop. Versus matched no-ID
LR `2e-3`, it saves almost half the TTT time but parses 153 fewer generations,
a 3.98-point deficit.

The two shared-ID submissions agree on attempt 1 for 14/30 queries, on both
attempts for 11/30, and retain at least one common candidate for 21/30. Result,
submission, and audit SHA-256 values are
`a2cc976099b670efa08ce2f557ca692ee5ee1b7dbb80290c519ea79ffd3e9fdb`,
`3f68f61379d227ef4fb020408346813f2c9f161c96f6f41fb762796fba06d2cc`,
and `d5d580ff526887d9fe9f94399ac089979003eca2b080d7e73a953df8523a1d62`.
The six-arm prediction-only progress receipt hashes to
`e67b99b02c09074d7649363a859b568a7361110479ed08f87101c6c0e5eb7cbc`.
Without labels, LR `1e-3` is the operational shared-ID favorite because it has
equal TTT cost, faster decode, lower final support loss, and higher parse rate.

The wrapper next launched shared ID at LoRA LR `3e-3`, prompt LR `3e-2`, 64
total/eight ID updates on fresh PID 3180408. Initial loss reset to `0.111784`.
This arm tests whether ID conditioning prevents the LR-`3e-3` failure observed
in the 128-step no-ID arm or merely delays it.

At update 16, shared-ID LR `3e-3` reached `0.060614`: 4.8% below shared LR
`2e-3`, 26.7% below shared LR `1e-3`, but still 51.3% above matched no-ID
LR `3e-3` (`0.040064`). It is currently the fastest-fitting shared-ID LR and
remains stable; the critical divergence comparison begins after update 32.

Update 32 remained stable at `0.031339`, 12.6% below shared LR `1e-3` and
17.0% below shared LR `2e-3`. It is 30.8% above matched no-ID LR `3e-3`
(`0.023959`) but has not shown instability. The next update-48 boundary is the
direct test against the no-ID spike to `3.335573`.

At update 48, shared-ID LR `3e-3` rose to `0.110643`. This is a clear
instability signal—5.69x shared LR `1e-3` at the same boundary—but it is 30.1x
below the catastrophic no-ID LR-`3e-3` spike `3.335573`. Early task conditioning
therefore changes or substantially delays the high-LR failure basin; it does
not make LR `3e-3` cleanly stable. The registered arm continues for one final
cycle and AIRV128 decode.

Update 64 recovered to `0.020337`. That is 48.0% above shared LR `1e-3` and
37.2% above shared LR `2e-3`, but 125x below the matched no-ID LR-`3e-3`
value `2.551403`. The task-ID arm experienced a transient spike rather than
the persistent catastrophic basin of no-ID. It entered AIRV128 decode at 03:48
CDT; parse validity will show whether the recovered terminal loss also restored
syntactically usable generations.

The shared LR-`3e-3` arm atomically completed at 04:05 CDT and passed its
prediction-only audit. TTT took 1,052.63 seconds, decode 1,064.58 seconds, and
total time 2,121.09 seconds. It produced 1,669/3,840 valid grids (43.46%).
Relative to shared LR `1e-3`, TTT was operationally identical (-0.37%), decode
was 8.02% slower, end-to-end time 3.67% slower, and parse rate was 4.01 points
lower. It nevertheless decisively avoided the no-ID LR-`3e-3` outcome of zero
valid parses.

Full loss arrays add an important qualification to sparse logging. Shared
LR `1e-3` peaked at `0.187716` on update 3, LR `2e-3` at `0.716641` on update
19, and LR `3e-3` at `0.372083` on update 20. Thus both higher shared-ID LRs
experienced hidden early spikes, although all recovered by update 64 and none
entered the persistent no-ID collapse. Combined with final loss and parse
rate, LR `1e-3` remains the strongest operational shared-ID setting before
labels.

The LR-`3e-3` result, submission, and audit SHA-256 values are
`898c905549bbcd67098a0c62d02e6a00dd43dc71a5d9b81d823f3336d9986fe8`,
`08209e2eed11b26552d8d8cd4e3abc909b9180028ece7bd1f0feff84b77f867a`,
and `c4ed851f476ca139aa33edf8d4abc6f46ab7465c9570f494ff2947c17d84dc07`.
The seven-arm progress receipt hashes to
`49604eeedc8b699b3db3b25ea07cb3ccbe11067d25f87496f98d307a343726c3`.

The wrapper next launched the 96-step shared-ID LR-`2e-3` horizon on fresh PID
3185498. It retains only eight ID updates, so updates 65--96 test whether extra
shared-LoRA fitting repairs or worsens the lower parse rate without granting
the ID rows more training.

The shared 64-to-96-step comparison now has its own solutions-free exact-prefix
auditor, `scripts/audit_nvarc_shared_horizon_prefix.py` (SHA-256
`9287515f6106255239f47031499ccfd016f9f89d09ca15704fac9346db77323d`).
It requires both ordinary prediction audits, identical shared-ID mode and
eight-step ID stopping, identical configs except the two horizon fields, and
bit-exact equality of all first 64 stored losses. Three focused tests, SHA-256
`585c368031d0145e86992e196e3ec80c3d65605b50b383dad1bee9015f73529c`,
pass. A completion-gated one-shot sidecar started at 04:09 CDT as
`arc-local3090-nvarc-shared-horizon-prefix-audit.service`; its wrapper and two
tests hash to `8f4f023d3eaca4d020d38d12f40855700791393cb69f8dce146d73861eb6ba34`
and `97222328a761d1f1b6b8b949dc510c150061f897214477ccda0d445f34ed20b8`.
All five shared-horizon tests pass, the service uses about 1 MiB while waiting,
and neither component accepts a solutions argument.

The 96-step arm reproduced update-16 loss `0.063667` exactly to logged
precision, matching the sealed 64-step shared LR-`2e-3` control. This is the
first live confirmation that total horizon is the only active difference; the
full 64-value exact test remains deferred until sealing.

Update 32 also replayed exactly to logged precision (`0.037767`). The extended
arm matches both emitted checkpoints of the 64-step control so far.

Update 48 replayed `0.020383` exactly as well. Three emitted boundaries now
match; update 64 is the last shared-prefix checkpoint before the extra horizon.

At 04:23 CDT, update 64 replayed `0.014825` exactly. Every emitted checkpoint
in the 64-step shared-ID prefix matches its sealed control. Updates 65--96 now
begin the genuinely additional shared-LoRA horizon, while task-ID rows remain
frozen at eight updates.

The first added cycle improved same-position loss from `0.014825` at update 64
to `0.011191` at update 80, a 24.5% reduction. Unlike the no-ID 128-to-192 tail,
the shared-ID extension begins with better rather than worse support fit.

Update 96 improved again to `0.006593`, 41.1% below update 80 and 55.5% below
the 64-step stopping point. The 32 additional shared-LoRA updates therefore
produce a clean decreasing logged tail while the ID rows stay frozen. At 04:32
CDT the arm entered AIRV128 decode; parse rate and eventual label-side accuracy
will determine whether this improved fit transfers to outputs.

The 96-step shared arm atomically completed at 04:49 CDT and passed both the
ordinary prediction-only audit and exact shared-horizon audit. All first 64
stored losses match exactly; configs differ only in `steps_per_group` and
`training_examples_per_task`. The 32-step LoRA-only tail has mean loss
`0.0112054`, minimum `0.00567657`, maximum `0.01868855`, and final
`0.00659273`, with no analogue of the no-ID tail instability.

TTT took 1,578.64 seconds, decode 1,056.85 seconds, and total time 2,639.31
seconds. Versus its 64-step LR-`2e-3` control, the longer arm spent 49.37% more
TTT time and 23.30% more end-to-end time, while decode was 2.13% faster. Valid
grids increased by 135, from 1,688/3,840 (43.96%) to 1,823/3,840 (47.47%), a
3.52-point recovery. That is exactly the valid count of shared LR `1e-3` at 64
steps, but the longer arm remains slower; labels are needed to choose whether
its different candidates justify the cost. Between the two LR-`2e-3`
horizons, 15/30 first attempts and 10/30 full records match, with candidate
overlap on 21/30 queries.

The 96-step result, submission, prediction-audit, and shared-horizon-audit
SHA-256 values are
`8fa38005b8cdf6c74680d139a83ec8db34a3422f3bfb7f109fc3b5c8b8232d1d`,
`f2ef1c5ea16e084024aa003c9375644b7e6c43d1953bed8df2f534f795bcddb0`,
`6936dad21db91d02c13031a0b6628ba85086f823b98c02230eeb5e177836f7ee`,
and `cfcff8bf3ead27e53beff20b84d115961a7eba8a0489fa4d6ecfc3654c7920b4`.
The eight-arm prediction-only receipt hashes to
`2472bf6d13c7a9aee264751340f7fe3ab4083062c72c8c2b3a263daf8dbce429`.

The ninth and final arm—factorized task-plus-view ID, LoRA LR `2e-3`, prompt
LR `3e-2`, 64 total/eight ID updates—started on fresh PID 3192319 with initial
loss `0.111784`. Only after it seals will the wrapper create
`FRONTIER_COMPLETE` and allow the analyzer to open development labels.

At its first preregistered boundary, update 16, factorized loss was `0.085976`.
The matched shared-ID LR-`2e-3` arm was lower at the same boundary
(`0.063667`), so factorization had not produced an early optimization
advantage. Predictions and development labels remained unopened at this
intermediate boundary.

The factorized trajectory then improved cleanly to `0.041465` at update 32
and `0.024168` at update 48. It remained stable, but still trailed the matched
shared-ID losses (`0.037767` and `0.020383`) at those boundaries. The focused
prediction-audit, horizon-audit, analyzer, and verifier suite was rerun during
training and passed 20/20 tests in 4.63 seconds without touching the GPU job.

To preserve prediction-only receipts for every remaining arm without changing
the frozen GPU runner, a low-priority CPU sidecar started at 01:30 CDT as
`arc-local3090-nvarc-group30-prediction-audit-watch.service`. It waits for an
arm's atomic `COMPLETE` marker, invokes only the solutions-free auditor, then
refreshes the solutions-free progress summary. It neither reads the solutions
path nor gates, signals, or restarts the experiment service. The watcher is
`scripts/watch_nvarc_group30_prediction_audits.sh`, SHA-256
`c7dcb073291badc389a8077861b4da71a39301e04d97e102ab008460052fe751`;
two shell-syntax and label-boundary tests have SHA-256
`066c3f87b8d2c607043c5847435b8d8729ffd097979fc6dea0177009fb94a646`.
The combined watcher, horizon-audit, and progress-summary suite passes 8/8.
At launch it used approximately 1 MiB and slept between 20-second marker
checks, leaving the GPU-bound trainer undisturbed.

A second one-shot, low-priority sidecar now closes the timing dependency
between those receipts. `arc-local3090-nvarc-noid-horizon-prefix-audit.service`
waits until both LR-`2e-3` horizons have `COMPLETE` and prediction-audit
receipts, rejects either `FAILED` marker, and then writes
`no_id_lora2e3_horizon_prefix_audit.json`. Its wrapper
`scripts/wait_nvarc_noid_horizon_prefix_audit.sh` has SHA-256
`faee0c89da0adde6bb4f1fdcd82d36fa644d09f910415b304d5184ff0e2ed9c3`;
two focused tests (SHA-256
`b893a2ab884e064d4118f8ead66de810fab4515d62580c982d9d7330dae107f2`)
verify shell syntax, completion/audit gating, failure detection, and absence of
a solutions argument. The combined one-shot, watcher, and auditor subset
passes 7/7. The sidecar started at 01:31 CDT using about 1.2 MiB and performs
no GPU work.

## Verified group-30 conclusion

The factorized arm completed at 05:24 CDT. Its final loss was `0.0170419`, TTT
took 1,053.53 seconds, AIRV128 decode took 1,010.98 seconds, and end-to-end
time was 2,068.59 seconds. It produced 1,644/3,840 valid decoded grids
(42.81%). The solutions-free watcher audited all nine arms with no pending
arm before the wrapper opened development labels. The wrapper then created
`FRONTIER_COMPLETE`, scored all sealed submissions host-side, independently
recomputed every score and recipe invariant, and created `VERIFY_COMPLETE`.

| Arm | Updates | ID updates | Exact | Macro cell | TTT s | Total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| no-ID LR `1e-3` | 128 | 0 | 5/30 | 52.54% | 2,097.42 | 3,085.26 |
| **no-ID LR `2e-3`** | 128 | 0 | **6/30** | **58.34%** | 2,105.27 | 3,106.06 |
| no-ID LR `3e-3` | 128 | 0 | 0/30 | 40.12% | 2,106.44 | 3,221.02 |
| no-ID LR `2e-3` | 192 | 0 | 6/30 | 54.24% | 3,160.08 | 4,194.62 |
| shared ID LR `1e-3` | 64 | 8 | 5/30 | 55.33% | 1,056.58 | 2,046.10 |
| shared ID LR `2e-3` | 64 | 8 | 5/30 | 55.92% | 1,056.86 | 2,140.53 |
| shared ID LR `3e-3` | 64 | 8 | 4/30 | 43.20% | 1,052.63 | 2,121.09 |
| shared ID LR `2e-3` | 96 | 8 | 4/30 | 55.04% | 1,578.64 | 2,639.31 |
| **factorized ID LR `2e-3`** | **64** | **8** | **6/30** | **56.89%** | **1,053.53** | **2,068.59** |

The factorized arm therefore matched the best no-ID exact count with 49.96%
less TTT time and 33.40% less end-to-end time. Its macro cell accuracy was
1.45 points lower and its TTT peak was 553 MiB higher (18.12 versus 17.58
GiB), so the gain is compute efficiency rather than an across-the-board
quality win. Relative to the 192-step no-ID arm, factorized ID produced the
identical six-task solved set with 66.66% less TTT time, 50.68% less total
time, and 2.66 points higher macro cell accuracy.

The best 128-step no-ID arm solved tasks 2, 4, 7, 20, 23, and 30. The
factorized arm solved tasks 2, 4, 7, 20, 23, and 24. Their union is 7/30:
factorization adds task 24 but loses task 30. All shared-ID solves were subsets
of these tasks. Thus factorized IDs are a strong high-batch TTT acceleration
mechanism and provide one complementary exact solve, but do not dominate the
no-ID candidates; retaining both in an ensemble is justified.

The factorized config, result, submission, and solutions-free audit hashes are
`1a3c35716104f51439cc7e647bad4c6da8f200a53ae229758de255f31de6225f`,
`9701d5e1cb47e875b7a5baeddabff4a1b72684ed551b2e1b7eac3db3a890798c`,
`740cd2b519c73f677a63a975b885ecf7e383c887ed42292e6a6f63e93741b443`,
and `aab0f805f9d7b8cc4095cc2ad65e390d95b0be92ade5a31d74918a50fbeb1e31`.
The frontier configuration, analysis, and independent verification hashes are
`f608de754229f4ca4a8f8ea2291ab3aa39d68c7a94b3ecf69ed60a9622e4da39`,
`bf4e550d2fc9f5c4759500211ee47f7ac33ddb68e631b50bf1a7d56c9bdfc258`,
and `8b1713b7321767b807580b9f3b675dad3fd1b903a99ad181eb08673c7ce46c54`.

Because the verified factorized result existed only at 64 updates, it did not
yet settle the user's hypothesis that ID-conditioned TTT should stop earlier.
A preregistered extension started at 05:29 CDT with factorized 32- and 48-step
arms, both retaining LR `2e-3`, prompt LR `3e-2`, eight ID-row updates,
physical batch 30, and AIRV128/decode batch 64. It binds the verified 64-step
parent submission and verification hashes and keeps solutions outside both
prediction processes until both arms seal. The runner SHA-256 is
`f001b1f0323209d7c7e155de1250ce41c394fcb6994cf8cab2a68e2eacc4b6e6`;
the preregistration SHA-256 is
`e6974f98218f4662d8b6ac93e47737015212f430a38e861222b7a6bc4be969bd`.
The first arm began from the expected zero-parity loss `0.111784`.
The 32-step prediction sealed at 05:58 CDT and passed its solutions-free
audit. TTT took `555.21` seconds, decode took `1,159.32` seconds, final loss
was `0.0414655`, and 1,643/3,840 AIRV outputs parsed. Its config, result,
submission, and prediction-audit SHA-256 values are
`09a206295581f81e7ef5ae3f0db89260f471e6b93591e7d4be3e9535ec63fd2c`,
`f0e0a3b31248f68bceeb909072c5a26d7e7a7f7b02f827b324ae336d6e1b62d5`,
`4e6350fb8b9d2101aa193f4b68ec275418164750616e89cdea353d08fe2bf8e3`,
and `515615f78be16e36f7f3c77bf764646a74958ab92514a765668c05a98bf491bf`.
The 48-step training phase reached the expected exact prefix endpoint at
06:12 CDT: losses at steps 32, 40, and 48 were `0.041465`, `0.030232`, and
`0.024168`. It sealed at 06:30 CDT with `844.61` seconds TTT, `1,059.83`
seconds decode, and 1,632/3,840 valid AIRV outputs. Its config, result,
submission, and prediction-audit SHA-256 values are
`74831e0fcf505ede3018b3b52f247465c8f0a94a16b36fa8ab34a9105ae150de`,
`84cac99d5ea3d83e0515f2447e9e8ec92e26f307d949850ac6eb9076be5a10d7`,
`a167b26f802b6275a1deadb35231cf80bf5980ca916f83b0e65655267c85f9c6`,
and `fc0c2f99d4f4782301297743c81d70c7c57161f79e4e31b49e101d04330d13fb`.

After both predictions sealed, host-side scoring and independent
verification produced this stopping frontier:

| Factorized-ID horizon | Exact | Macro cell | Exact tasks | TTT s | Decode s |
| ---: | ---: | ---: | --- | ---: | ---: |
| 32 | 3/30 | 46.71% | 2, 20, 23 | 555.21 | 1,159.32 |
| 48 | 4/30 | 49.77% | 2, 4, 20, 23 | 844.61 | 1,059.83 |
| **64** | **6/30** | **56.89%** | 2, 4, 7, 20, 23, 24 | 1,053.53 | 1,010.98 |

The 32/48, 48/64, and 32/64 audits verified exact loss-prefix parity, so the
quality differences cannot be attributed to seed or stream drift. Contrary
to the early-stopping hypothesis, reducing the factorized horizon lost exact
tasks monotonically on this panel. The 64-step arm remains the selected ID
recipe; the result also strengthens the interpretation that task 24 is a
genuine complementary solve at the selected horizon rather than a generic ID
effect at any stopping point.

The independent post-frontier verifier rechecked frozen
code, challenge, model and parent hashes; both prediction-only receipts; all
three exact loss-prefix audits; the host-side analysis label boundary; and
every score by recomputing it from the sealed submissions. It selected the
48-step arm within the extension, while the bound 64-step parent remained
better overall, and wrote `VERIFY_COMPLETE` at 06:31 CDT. The verification
JSON SHA-256 is
`007b24d9c31fa1f65737362e11e5edcee3f7ae3911bc9065ea3fdd19f0a0056f`.
The verifier and wait-wrapper SHA-256 values are
`b254552079a918d1012cdeef64c93ad1fb06dfed086266d98a123ec29f47ec03`
and `6c7231ee54256f1fd72847a37b9151631a773f5cdf357e7585db000c1ee659ac`.

The prediction wrapper exited nonzero only after all immutable outputs,
`FRONTIER_COMPLETE`, host-side `analysis.json`, and prediction audits were
written: its optional Markdown formatter attempted to print the intentionally
undefined group-1 speedup as a float. This does not invalidate the JSON or
score receipts; the separate verifier completed successfully afterward. The
frozen analyzer source was retained unchanged so the preregistered code hash
continues to reproduce the verified analysis.

## Native full-support comparison

The input-only result is not a replacement candidate until it is compared
against the same model's native full-support path. A prediction-only pilot on
fixed tasks 1--5 was queued at 05:52 CDT behind the factorized stopping
extension. It uses full leave-one-out support during task-local TTT, full
support at inference, native batch size 1, eight training augmentations,
AIRV128, LoRA rank 64, LR `2e-5`, and two attempts. The panel contains two
factorized-ID successes (tasks 2 and 4) and three misses, so it can expose both
retention and complementary solves before committing to all 30 tasks.

The notebook runner now has an explicit `--no-score` mode: the prediction
process does not open a solutions file and emits a machine-checkable
label-safety receipt. A separate solutions-free auditor freezes the submission
before a second host-side process can open labels. The runner, auditor, scorer,
and pilot wrapper SHA-256 values are respectively
`630c07949ba2781e8f7a3bb798b540d640b6ee3682b9e355222c98983a7a1e67`,
`b8b1213776a21eef7d33d1b22362a3c8d7f443f859740276a4595bb6b729e089`,
`03fae9e2788bfea8473ea2066396e5adc31c84b554127684e8aa35de6efbcda0`,
and `f0031057cd8014397d03f1c52653efd36ac1632e339c1473513c2f067c591eca`.
The focused label-boundary and scorer tests pass 2/2; the combined new audit
and factorized-prefix subset passes 6/6. One-second GPU utilization and memory
samples are captured throughout the native run so its peak-memory cost is
comparable with the input-only arms.

The post-score comparison is also executable rather than a hand-built table.
`scripts/compare_nvarc_native_full_support_pilot.py` consumes the frozen native
score and prediction summary plus one or more already-scored input-only
analyses. It reports panel-restricted exact/cell scores, exact overlap, each
side's unique solves, union size, and observed per-task throughput; it never
opens labels itself. Its SHA-256 is
`7884fce42ca8b4f23261e4ac59204933d68d1897d05dd4368e521a1c9e704864`.
The focused native boundary, comparison, and factorized-prefix suite passes
7/7. The comparison additionally parses the native trainer's per-task
optimizer steps, training runtime, and reported FLOPs, and retains the
input-only training-example/update counts, so wall-time gains are not reported
without their compute-budget context.

A low-priority post-run sidecar now waits for the native run's sealed manifest
and for both factorized extension/prefix markers, then invokes that comparison
and seals its JSON/Markdown outputs in a separate directory. It performs no
GPU work and cannot open the solutions file. The watcher is
`scripts/wait_compare_nvarc_native_full_support_pilot5.sh`, SHA-256
`5ca973cd5ced8bb4c9e8f3bdfccc2e11fbcd5de36ad36795493ed3e9930a6121`.

This first native arm is a **canonical production-recipe reference**, not an
update-matched claim. The live task-1 build produced 256 supervised examples
from four leave-one-out source prompts; at batch 1 and one epoch this is 256
optimizer updates for that task, versus 64 global batched updates for the
shortlisted factorized-ID arm and 128 for the best no-ID arm. The native
augmenter expands each source prompt beyond the provisional `4 x 8 = 32`
estimate, and full-support examples are also much longer. Therefore the report
will show the observed trainer FLOPs, optimizer updates, and wall time
together; follow-up native tuning is warranted if the canonical arm is clearly
underfit.

The follow-up decision is fixed before pilot labels are opened:

- Expand the canonical recipe to the remaining tasks when it ties or exceeds
  the best input-only exact count on tasks 1--5, or contributes any exact task
  not solved by the input-only candidates.
- Treat it as plausibly underfit when it has fewer exact tasks **and** trails
  both shortlisted input-only arms by more than five macro-cell points. In
  that case, test a stronger native LR/horizon on the same development pilot
  before selecting the full-support reference.
- Compare input-only with the selected native reference along three separately
  named axes: exact-quality win, speed/resource-frontier win (which may trade
  away exact solves), and ensemble-complementarity win from unique exact
  solves. Any one can make the method useful; never relabel a speed tradeoff as
  an accuracy win. A weak canonical pilot alone is not enough to declare any
  of these outcomes.

The machine-readable decision receipt is
`docs/experiments/nvarc_qwen2b_native_full_support_pilot5_decision_20260904.json`,
SHA-256
`7871f5cac5e29f1733f01647d2fecd51d0cf5ba4bbff353029b2fe128b6e6eb4`.

The pilot sealed at 06:48 CDT and passed its prediction-only audit before the
host scorer opened development labels. Native full support solved all five
tasks exactly (`5/5`, 100% macro best-attempt cell accuracy), whereas the
best no-ID and factorized-ID arms each solved tasks 2 and 4 (`2/5`, 75.20%).
Native therefore added tasks 1, 3, and 5 and subsumed the input-only solved
set on this pilot. The factorized-64 arm was `3.00x` faster end-to-end per
task (`68.82` versus `206.46` seconds/task), but that speedup came with a
three-task exact deficit and no unique solve. This is a useful speed/quality
tradeoff, not a quality or ensemble-complementarity win over full support.

The native run used 1,280 batch-1 optimizer updates, 524.70 seconds of
training, and `1.7786e16` reported training FLOPs across the five tasks; its
device-wide peak was 4,221 MiB. Run elapsed time was 1,032.32 seconds. The
native score and run-manifest SHA-256 values are
`34d4f07ac48465fcdaa3319a32badbe31ff4ae2ad65516a6b5300414d96236a2`
and `3208577ff8efe55947dc06e9b8997c3cee9ffce6f2b8c116fb217e15185a2066`.
The comparison and comparison-manifest hashes are
`05e2c749a42f4bb96d2af5b103ab22c9649e84e23c763c834ccc9d672c73dfb3`
and `fa9d4800f2bd457e68cda1f70611da5c01c0dbb7bebc6fa1a5b4b25e2c3a1476`.

The initially staged comparator rejected the live `puzzle task_N` trainer-log
syntax after the native score had sealed. A parser-only recovery, covered by
the real log format in tests, produced the comparison without touching either
submission or score. That recovery comparator had SHA-256
`978236fbb1bc059724a549934e4af5664270992740101af1d60acbb3c0356462`.

Because the preregistered expansion gate passed decisively, an identical
prediction-only continuation covered tasks 6--30 without rerunning the pilot.
Task 17 completed all 256 updates and all four 32-view decode batches but
produced no parseable grid. The notebook correctly emitted its canonical
`[[0]]` fallback, yet the original wrapper mistook zero valid candidates for
an unattempted task and exited after all 25 tasks had finished. The recovery
did not rerun task 17 or grant an extra sample: it preserved the original
directory, verified one finish receipt, 256 updates, and four decode batches
for every task, and sealed a separate prediction-only partition with task 17
explicitly marked as a fallback. The fallback recovery receipt and recovered
manifest SHA-256 values are
`cbb2e287c07cc7de138901a2e0aee58ff5b41775b4074e7c5157158faa6518dc`
and `5277cb2bbb6d651b30799a32e5cf37a4ea6f55e6f36e76d882eb8659e6daadb0`.

The merged native full-support reference scores **22/30 exact** and **81.63%**
macro best-attempt cell accuracy. Its 8,022.27-second elapsed time is 267.41
seconds/task; it used 7,680 batch-1 optimizer updates, 4,018.94 seconds of
trainer time, `1.3361e17` reported training FLOPs, and a 4,734 MiB device-wide
peak. The factorized-ID-64 input-only arm remains 6/30 and 56.89%, but is
**3.89x faster** at 68.82 seconds/task and uniquely solves task 23, which the
native reference misses. Their union is **23/30**. No-ID-128 is also 6/30 and
uniquely solves task 23, but is only 2.59x faster; factorized ID therefore
retains the stronger speed point with the same complementary task. Native
full support wins standalone accuracy decisively, while factorized ID wins on
speed and ensemble complementarity. The memory metrics do not establish an
ID win because native device-wide peak and input-only PyTorch allocation are
not directly comparable, and the latter is larger.

The merged score/comparison SHA-256 values are
`7303004ebf3118cbae99db66d6765f5bf2cd447d1ccd81010f465075d744e261`
and `6302efabb6926066855905916e4ec26dcb03893d73ef93ecddee218cbf215118`;
their manifest hashes are
`caf741cf913cf1c64ddf70249a2311c6ed672c9e1bb2a3ec5b6bf69b451ac296`
and `01c1ecad278321ede3432e5db0fb94d5e8712c23d11e17f40b4b9fb0feb28c7b`.
A separately implemented verifier rehashed both partitions and final
manifests, independently recomputed every cell score, and checked all 11 arms'
overlap, union, and speed arithmetic. Its verification JSON/manifest hashes
are `32fac8eafb4ede775bab067a937df944bdbfb6456f6516d2b5dde0b50fd8ecc5`
and `402725e60c5baf156a2dfc1884cda2eacd7da0693003008ad878f7f81f0d19d4`.
The expanded fallback, audit, merge, comparison, and independent-verification
suite passes 14/14.

### Upper-horizon factorized-ID frontier (launched 2026-09-04)

The earlier 32/48/64-update frontier did not bracket an optimum: exact scores
rose from 3/30 to 4/30 to 6/30, and the 64-update support loss was still
falling. More importantly, each groupwise update contains one example from
each of 30 tasks. Thus 256 group updates correspond to 7,680 task-example
exposures, matching the canonical native run's 256 batch-1 updates for each of
30 tasks, even though the grouped optimizer takes only 256 shared updates.
The earlier factorized arm also updated its fresh task/view rows for only the
first eight steps, so it was not a credible stopping-point test for the ID
parameters.

A prediction-only 256/512/1,024-update frontier is now running on the local
RTX 3090. These horizons are respectively 1x/2x/4x the native task-example
exposure. All three use the same 30-task physical batch, LoRA LR `2e-3`, ID LR
`3e-2`, four training views, AIRV128, and 128 ID-optimizer steps. The identical
128-step ID window makes the three training-loss trajectories exact prefixes
while giving every task-specific augmentation row repeated updates. Labels
remain unopened until all three submissions and prediction-only audits seal;
the fixed selection rule is exact count, macro cell accuracy, then TTT time.
If 1,024 is still improving, the endpoint must be extended rather than called
optimal.

The run is owned by
`arc-nvarc-qwen2b-factorized-long-frontier-20260904.service`. Its preregistration
SHA-256 is
`c34218bce433a3254f4da7fb5dbfe0b9b03f3a76ae25558a8a1557da7246e6fb`.
At 09:28 CDT the first arm reached 64/256 updates without restart or OOM. Its
logged losses at updates 1/16/32/48/64 were
`0.111784/0.067509/0.039092/0.018484/0.016759`; the RTX 3090 was at 100%
utilization with approximately 21.1 GiB allocated device-wide. This is
support-loss evidence only; holdout labels remain unopened.

At 09:47 CDT it reached the end of the independently fixed ID-update window,
128/256, at loss `0.006230`; the process remained at 100% GPU utilization with
about 20.3 GiB attributed to it and zero service restarts. From update 129
through the requested LoRA horizons, the fresh task/view rows are frozen while
the shared LoRA continues. This separates how long each ID needs adaptation
from whether 256 large-group optimizer applications can replace 7,680 batch-1
optimizer applications.

Before any upper-frontier labels were opened, the adaptive stopping policy was
frozen in
`docs/experiments/nvarc_qwen2b_groupwise_adaptive_horizon_policy_20260904.json`
(SHA-256
`d0b5b41a8a9b5d1a2791851b622099af8bbe6bbbfd90f0e8a36ea320163117ff`).
It doubles to 2,048 and then 4,096 only while the endpoint improves in exact
count then macro cell accuracy. After the LoRA horizon is bracketed, a separate
8/32/64/128/256 ID-update frontier is required, filtered to values no greater
than the selected LoRA horizon. The eight-step reference was added before any
upper-frontier scoring because the existing best factorized arm used eight ID
updates and the working hypothesis explicitly predicts earlier ID stopping.
This prevents the fixed 128-ID window from being mistaken for independently
tuned ID stopping.

The adaptive continuation is executable and guarded by that rule. Unit
`arc-nvarc-qwen2b-factorized-adaptive-extension-20260904.service` waits without
using the GPU. It runs 2,048 only if 1,024 improves over 512, then runs 4,096
only if 2,048 improves over 1,024. Each candidate gets a prediction-only audit
and exact loss-prefix audit before its labels are opened. The runner, waiter,
and independent verifier SHA-256 values are respectively
`5aaf9abe90f70f10def27802f3e0165fed97e193c456d5a9d964b9e709382cf3`,
`5f529dfd4a1ac7a7d728ea9aa03ef62aaa768c40270c06e2457039872a1ee9e5`,
and `0fb03316f592b6e8a0460e9198211de70f3c56c498d5afc1bdbd7d4e8191f182`.
The focused horizon, selection, prefix, prompt-freeze, and adaptive-contract
suite passes 13/13.

The GH200 transfer gate now waits for that independent ID-stop frontier as
well as the bracketed LoRA horizon. Its final selection is independently
rescored and can choose 8, 32, 64, 128, or 256 prompt updates at the fixed
selected LoRA horizon. The runner and verifier SHA-256 values are
`da66e7d320f7f843db8a5df5c20f166381f16eb7beec5274c484e4f9f45ef4b0`
and `3392ef0f47f2f921a853bf6f0100a7b10d0a90597c06505e512c4117f581211f`.
