# NVARC Qwen 2B task-ID TTT pilot (2026-09-03)

## Question

Can the trained NVARC Qwen model solve from an input-board-only visible prompt
after per-task TTT, with a newly initialized task embedding acting as compact
task state?  When augmentation is used, should the conditioning be a shared
task ID or a factorized task-plus-view ID?

## Private-test-safe contract

- The checkpoint is fixed before task-local adaptation.
- Every task restores the exact same initial LoRA and ID parameters.
- TTT uses only that task's demonstration input/output pairs.
- The visible TTT and inference prompt contains only one input board.
- All demonstration pairs under one augmentation view share one composite ID.
- Test labels are opened host-side only after `submission.json` is atomically
  written.
- A private submission would create fresh prompt and LoRA state for every test
  task and would never persist state between tasks.

## Implementation

- Model: NVARC Qwen 2B step 17800 BF16 export.
- Adaptation: rank-16 LoRA on attention and MLP projections, optionally joined
  with four learned ID vectors over four existing prompt positions.
- ID injection: zero-initialized additive residual.  This preserves the base
  model's exact behavior and prompt positions before the first update.
- ID modes:
  - `shared`: one task ID is used for every augmentation view.
  - `factorized`: shared task ID plus a view-specific residual; every pair from
    the same task and augmentation receives the same composite ID.
- Pilot optimizer: LoRA LR `5e-5`; safe ID LR `1e-4`; 64 total updates; four
  views, hence 16 updates per view; four support pairs per update.

The first prefix-token implementation was rejected because it increased the
untouched support loss on `task_1` from `0.02049` to `0.06100`.  Additive IDs
start at exactly `0.02049` and therefore provide the compute-matched control
needed here.

## Three-task pilot

Tasks were `task_7`, `task_24`, and `task_30`.  Results below use two attempts.

| Four-view arm | Exact | task_7 | task_24 best cell accuracy | task_30 best cell accuracy |
| --- | ---: | --- | ---: | ---: |
| LoRA only | 1/3 | exact | 61.1% | 0.0% |
| LoRA + shared task ID | 1/3 | exact | 69.4% | 28.0% |
| LoRA + factorized task/view ID | 1/3 | exact | 55.6% | 36.0% |

This is not yet evidence for an exact-score gain.  Augmentation itself creates
the `task_7` exact solution in all three arms.  The IDs do alter the candidate
distribution: the shared ID improves the best partial `task_24` candidate and
the factorized ID improves `task_30`, but the factorized residual also harms
the second `task_24` candidate.

The user's early-stopping concern is supported.  With identity-only inference,
ID LR `1e-3` fits supports faster but loses the `task_30` exact solution at all
checked steps `8, 16, 24, 32, 48, 64`.  ID LR `1e-4` and `1e-5` both preserve
the exact at 64 steps.  Raw step matching is therefore insufficient when the
ID optimizer progresses much faster; ID LR and/or an ID-specific stop rule
must be tuned separately.

## Broader fixed pilot: complete

The repeatable small10 run completed under user service
`arc-nvarc-qwen2b-task-id-small10-20260903.service` and compared, in order:

1. LoRA only.
2. LoRA plus shared task ID.
3. LoRA plus factorized task/view ID.

Fixed task IDs are `task_3,task_4,task_5,task_7,task_8,task_15,task_20,task_24,task_29,task_30`.
The output root is
`/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/small10_s64_v4_r16`.

All three arms have `COMPLETE`, `result.json`, and atomically finalized
`submission.json` files.  Exact accuracy ties, while the shared task ID has the
best macro partial accuracy:

| Arm | Exact tasks | Exact | Macro best-attempt cell accuracy | Elapsed | Submission SHA256 |
| --- | --- | ---: | ---: | ---: | --- |
| LoRA only | `task_7`, `task_20` | 2/10 | 35.35% | 556.41 s | `3d99131ff0d51db0779b83527584212f6b34f4efe3c5f56f90da3464f8ff9150` |
| LoRA + shared task ID | `task_7`, `task_20` | 2/10 | **41.56%** | 539.41 s | `91a7809b7cdf807a7ed7e4650492484d1695f5cfe46d3af49f9a7fd9f816e373` |
| LoRA + factorized task/view ID | `task_7`, `task_20` | 2/10 | 38.35% | 556.43 s | `7bd72193b4a853b82512df7b27f0f5fd4a10b4d8ebeb1779e1c3570eb87b4e00` |

The partial changes are structured rather than a uniform gain.  Relative to
LoRA-only, shared ID improves `task_24` from 61.1% to 69.4%, produces a 28.0%
candidate on `task_30`, and a 26.2% candidate on `task_4`.  Factorized ID
produces the strongest `task_30` candidate at 36.0%, but drops `task_24` to
55.6% and does not improve `task_4`.  `task_3` remains 91.9% under every arm.

This pilot used the runner's original grouped behavior: each optimizer update
contained all four support pairs from one view.  It therefore processed 256
examples per task and is effectively physical batch 4, not the NVARC default
batch 1.  The exact tie is encouraging, but it cannot answer whether IDs retain
quality as physical batch grows.  A corrected frontier is now running with a
single flattened stream of exactly 64 examples per task, partitioned into
physical batches 1, 4, 8, and 16 for both no-ID and factorized-ID arms.  It also
records optimizer updates, TTT/decode time, and phase-specific peak VRAM.

## Fixed-example batch frontier: complete

The five-task frontier completed all eight arms.  Each arm processed exactly
64 examples per task, so larger physical batches received fewer optimizer
updates.  That constraint makes this a useful diagnosis of the update-count
confound, not the final test of accuracy-preserving batching.

| Arm | Batch | Updates/task | Exact | Macro cell | TTT examples/s | Peak train GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No ID | 1 | 64 | 1/5 | **33.31%** | 2.82 | 3.06 |
| Factorized ID | 1 | 64 | 1/5 | 27.78% | 2.91 | 3.06 |
| No ID | 4 | 16 | 0/5 | 10.00% | 7.57 | 3.74 |
| Factorized ID | 4 | 16 | 0/5 | 10.00% | 7.56 | 3.76 |
| No ID | 8 | 8 | 0/5 | 8.89% | 8.98 | 4.65 |
| Factorized ID | 8 | 8 | 0/5 | 8.89% | 8.88 | 4.68 |
| No ID | 16 | 4 | 0/5 | 8.89% | 9.57 | 6.47 |
| Factorized ID | 16 | 4 | 0/5 | 8.89% | 9.53 | 6.51 |

The throughput opportunity is real: batch 16 is about 3.4 times batch 1 on
examples per second.  Accuracy is not preserved when the update horizon falls
from 64 to four updates, and the factorized ID at LR `1e-4` does not compensate
for that loss.  At batch 8, the no-ID and ID submissions are byte-identical,
which is further evidence that the low-rate ID channel has not had enough
updates to matter in this setting.

The decisive follow-up therefore fixes 64 optimizer updates per task and
increases examples with batch size: 256 at batch 4, 512 at batch 8, and 1,024
at batch 16.  A separate input-only inference frontier fixes the adaptation
recipe and varies only decode batch `1, 8, 32, 64, 128`, checking output hashes,
accuracy, latency, throughput, and peak VRAM.

The first decode-frontier draft was preserved but rejected as a causal timing
comparison: it reran TTT independently for each decode batch, and CUDA training
nondeterminism produced slightly different loss traces.  The corrected `v3`
protocol adapts each task exactly once in the batch-1 arm, atomically saves the
task-local LoRA and factorized-ID tensors, and records the cache SHA256.  Every
larger decode arm starts in a fresh process, reloads those exact tensors, and
performs no optimizer updates.  Verification requires the same cache hash for
each task in every arm and compares both finalized submission hashes and a
canonical generated-token hash that removes only post-EOS batch padding.  This
separates decoder batching from adaptation nondeterminism and makes the speed
and memory comparison attributable to inference batch size.

An independent ID-stopping frontier now sits between those two jobs.  LoRA is
held at 64 updates while shared or factorized task IDs stop after 4, 8, 16, 32,
or 64 updates.  It tests ID rates `1e-4` and `1e-3` on the same five-task panel
and selects by exact tasks, macro cell accuracy, then the shorter ID horizon.
This directly separates “the embedding learned too quickly” from “the whole
task adapter needed fewer updates.”

## Update-matched batch frontier: complete

Keeping 64 optimizer updates per task preserves the two exact solves through
batch 16.  This is not fixed compute: examples per task rise with batch size.
It establishes that larger physical batches are viable when the update horizon
is retained, while also showing where the low-rate ID effect saturates.

| Arm | Batch | Examples/task | Exact | Macro cell | Examples/s | TTT seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No ID | 4 | 256 | 2/5 | 52.22% | 7.55 | 169.45 |
| Factorized ID | 4 | 256 | 2/5 | 58.31% | 7.60 | 168.32 |
| No ID | 8 | 512 | 2/5 | 52.78% | 9.28 | 275.84 |
| Factorized ID | 8 | 512 | 2/5 | 62.76% | 9.33 | 274.31 |
| No ID | 16 | 1,024 | 2/5 | 68.36% | 10.10 | 507.05 |
| Factorized ID | 16 | 1,024 | 2/5 | 68.36% | 10.04 | 509.79 |

At batches 4 and 8 the factorized ID improves macro partial accuracy without
changing exact solves or wall time materially.  At batch 16 the ID and no-ID
submissions are byte-identical: the benefit has saturated, and the extra
quality comes from the larger number of examples rather than the ID channel.

## Groupwise TTT with group-specific LoRA tuning

The first groupwise attempt used the task-local LoRA rate and deteriorated as
more tasks shared one adapter. A corrected set kept 64 training examples per
task, limited factorized IDs to eight updates, and tuned the shared LoRA rate
separately at group sizes 2, 5, and 10. The best verified development result in
each family was:

| Group size | Best no-ID LR | No-ID exact / macro | Best ID LR | ID exact / macro | ID TTT time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | `1e-4` | 3/10 / 51.98% | `2e-4` | 2/10 / 51.58% | 115.62 s |
| 5 | `2.5e-4` | 3/10 / 49.49% | `5e-4` | 3/10 / 50.13% | 93.56 s |
| 10 | `1e-3` | 3/10 / 59.70% | `5e-4` | **4/10 / 71.89%** | 124.32 s |

The group-5 recipes solve mostly different tasks: no ID solves
`task_4, task_7, task_20`, while factorized ID solves
`task_3, task_20, task_30`. At group 10 the factorized solve set contains the
three no-ID solves and adds `task_24`. This confirms that IDs can separate ten
tasks inside one shared adapter when the LoRA rate is jointly retuned; it does
not show a universal advantage at smaller groups.

On the first disjoint ten-task confirmation, group-5 no ID scored 1/10 and
factorized ID 0/10. At group 10 both scored 1/10 with identical 50.60% macro
accuracy, solving `task_2`; the factorized arm took 328.97 seconds versus
337.76 seconds for no ID. Thus the group-10 quality survived that confirmation
as a tie, not as the development-panel gain.

- Group-2 verification SHA256:
  `03b054fb4f521df0a1bb3e1a954c2c742240be72c40c4c372b7ab8d4e2281094`
- Group-5 verification SHA256:
  `a05af09cb9a9b83140c40c6f82e45cdcf0dbf4c36fecdfd2e43f15a647b6828c`
- Group-10 verification SHA256:
  `db846d8a5f20425271c8179340dd20172b85691fb4fc18024c508a4241111e49`
- First disjoint confirmation SHA256:
  `34b6c2fab15645334c1ce01d713fb8e25b248cbc4a4b22ef341793e9baf2865c`

## Groupwise total-horizon selection and disjoint confirmation

A later group-10 sweep allowed the two families to choose their LoRA horizon
independently instead of forcing the shorter ID schedule onto no ID. On the
development panel, no ID selected LR `1e-3` and 128 total updates; factorized
ID selected LR `5e-4`, 64 total updates, and only eight ID updates.

| Selected arm | Exact tasks | Exact | Macro cell | TTT time |
| --- | --- | ---: | ---: | ---: |
| No ID | `task_4, task_7, task_20, task_30` | 4/10 | 65.77% | 233.44 s |
| Factorized ID | `task_4, task_7, task_20, task_24` | 4/10 | 71.89% | 116.96 s |

The families share three exact solves and trade one each: no ID uniquely solves
`task_30`, while factorized ID uniquely solves `task_24`. Thus the development
result supports a roughly 2x speed gain and a partial-accuracy gain, but not a
strictly larger solve set.

Those frozen recipes were then run on a second ten-task panel disjoint from all
earlier development tasks. No ID scored 1/10 and 67.29% macro in 713.47 seconds;
factorized ID scored 0/10 and 66.29% in 365.63 seconds. Nine tasks had identical
best-cell scores. The only changed task was `task_23`, where no ID was exact and
factorized ID reached 90% cell accuracy. The speed advantage therefore
replicated, but the development-panel quality advantage did not. One discordant
exact task on ten confirmation tasks is insufficient to claim either method is
generally more accurate.

- Development verification SHA256:
  `4709f5de4fe01363e5f8fa9c1df94c1cd65ce6685c39ba65d2ec213f40749adc`
- Disjoint confirmation verification SHA256:
  `45534447c093deaa0704f44d79d795bf57b06f727619b115a04e0749404d98d5`

## Independent ID stopping: complete

The user's hypothesis that 64 ID updates were excessive is strongly supported.
The independently selected factorized schedule uses ID LR `1e-3` for only eight
updates while LoRA continues for all 64 updates.

| Arm | ID LR | ID updates | Exact | Macro cell |
| --- | ---: | ---: | ---: | ---: |
| LoRA only | — | 0 | 1/5 | 33.31% |
| Best shared ID | 1e-4 | 32 | 1/5 | 34.98% |
| Best factorized ID | 1e-3 | 8 | **2/5** | **53.38%** |

The high-rate factorized arm has a narrow optimum: it falls back to one exact
task by 16 updates and does not recover at 32.  The selected factorized arm
adds `task_7` to the no-ID `task_20` solve and improves macro cell accuracy by
20.07 percentage points.  Selection SHA256 is
`35d8bde4e05177e2822fa611e8af6075774ea1c1196c1ff480056f340cea6ff5`;
independent verification SHA256 is
`687310f184ad9c0c1bc4db54443f0993695d2c6838b69d69c31359a726031315`.

## Cache-controlled input-only decode frontier: complete

One batch-1 TTT pass created three task-local adaptation caches. Every larger
decode batch loaded the same cache SHA256 for each task and performed zero TTT
updates. All arms retained the independently scored 2/3 exact result
(`task_7`, `task_20`) and 95.37% macro best-attempt cell accuracy.

| Decode batch | Views/s | Speedup | Peak GiB | Submission identical to batch 1 | Evaluation score identical |
| ---: | ---: | ---: | ---: | --- | --- |
| 1 | 0.267 | 1.00x | 2.98 | yes | yes |
| 8 | 1.148 | 4.30x | 3.21 | no | yes |
| 32 | 3.299 | 12.34x | 4.74 | no | yes |
| 64 | 5.496 | **20.57x** | 6.78 | **yes** | yes |
| 128 | **8.039** | **30.10x** | 10.86 | no | **yes** |

Batch 64 is the strict byte-identical-output choice. Batch 128 is the largest
tested score-preserving choice and uses less than half of the 3090's 24 GiB.
The non-identical batch-8/32/128 submissions differ only on already-unsolved
`task_24`; both attempts for solved `task_7` and `task_20` are identical to
batch 1. Canonical generated-token hashes are batch-sensitive even when final
grids match, so token identity is a determinism diagnostic rather than a
quality criterion. Verification JSON SHA256 is
`17df061247e378ac8793df9ec1cd44f4a6545da2f8ee4aa51ad7ca46dc27cd98`.

## Pure zero-support baseline: complete

The earlier no-ID arms removed demonstrations from the visible query prompt but
still consumed them through LoRA TTT. A separate fixed-five baseline now tests
the stronger condition: **no task ID, no visible support pairs, no support
examples consumed by optimization, and zero optimizer updates**. It uses the
unchanged step-17800 model and decodes from the input board alone.

| Arm | Exact | Query-weighted best-attempt cell accuracy | Runtime |
| --- | ---: | ---: | ---: |
| Zero support, AIRV4 | 0/5 | 8.89% | 80.78 s |
| Zero support, AIRV128 | 0/5 | 8.89% | 114.96 s |

AIRV128 does not improve the AIRV4 result. On every task the verifier confirms
`optimizer_steps=0`, `prompt_optimizer_steps=0`,
`support_examples_consumed=0`, `training_examples=0`, and null initial/final
losses. Pre-prediction configs contain neither solutions nor scores; labels are
opened only after each submission is atomically finalized. Thus the original
NVARC Qwen 2B checkpoint does not solve this panel from an entirely unadapted
input-only prompt. The one-task no-ID result and two-task tuned factorized-ID
result on the same fixed-five panel depend on support-based TTT.

The 8.89% score is exactly the literal input-copy baseline on this panel. Four
of five copied inputs score zero; `task_24` alone scores 44.44%, whose
five-task mean is 8.89%. In both AIRV arms the selected `task_24` attempt is the
fallback copied input, while every non-copy selected candidate contributes zero
correctly shaped cell accuracy. The zero-support model therefore adds no
measurable value over copying here.

Zero-support receipts:

- Driver SHA256: `6279fe687ce2c78b0dd73ef293751b2c93b2bfdbf3c716a5a56ce8b27b94c81a`
- AIRV4 submission SHA256: `7257661996155f05b383b0d322152ccde21a1d317f4396fbffcd48ce74f1d72c`
- AIRV128 submission SHA256: `f132a7088cedf0c1bcdfa44081c74b122d8b19eba794c1db12e6fb6be68f3bb7`
- Independent verifier SHA256: `732a000df5f695aad23ec834a70fb0904185f49834dca4350a9100544b5a5f9f`
- Final verification JSON SHA256: `1819471aff16be40740a8a94b3563b975bfe2dc70f8f75ac0c3e6109649730e2`

## Reproduction and hashes

- Driver: `scripts/run_nvarc_qwen2b_task_id_small10.sh`
- Joint LoRA/ID runner: `scripts/nvarc_qwen_task_aug_embedding_lora_ttt.py`
- Prompt-only diagnostic runner: `scripts/nvarc_qwen_task_aug_embedding_ttt.py`
- Challenge SHA256: `eaa16c575179ceda0216905c050f334622b088e9ba5a5078524e1ed17f709014`
- Solution SHA256: `a6f5e5f24c874ce39644e7d4043d6d868cc419adf7313f52d1518f0e4b65ccb4`
- Driver SHA256: `6c5cb181ead3011486bcf9ba72b9a8f9622d280e39b4a29e5a51aac434175954`
- Joint runner SHA256 at small10 execution: `5cc1c484a45b4896e51e3713c6f86100dcd0e954c5647b5f656665aad0a4c5e3`
- Prompt-only runner SHA256: `1faa87888c584aaeb3b4732437932ef7b99418da490783dff0659375226e43fe`

The joint runner was subsequently extended in a backward-compatible way with
explicit matched-example training batches, batched decoding, and hashed
task-local adaptation caches. For the queued GH200 continuation evaluation the
staged remote runner also derives a stable 32-bit seed as
SHA256(`base_seed|task_id`), resets
torch, CUDA, Python, and NumPy before every task, and records that seed in both
the task adaptation recipe and task report. Its staged remote SHA256 is
`0877e90a3b9b357ef87bcc53cc678053bdab3655e5701a100604a46aff517219`.
The local runner was subsequently extended to permit explicitly receipted
zero-step evaluation; its post-extension SHA256 is
`313abd13a9f3420e5d7efeb050b6704aa01e949e2ce6dd9cc608d7667877057e`.
The active remote training/evaluation bundle was not modified.
The confirm30 verifier additionally requires the visible input-board-only
prompt contract, exactly 64 TTT examples per task, the batch-derived optimizer
step count, and every task seed; its staged SHA256 is
`b05d47a6da8ace6d0a04f4b91b86a68433f79ff922a3cfa2f68e97b8f580b290`.
The batch-frontier driver SHA256 is
`aefdfd70507f9a43d451da7999be8c714d287b9e4a42e6068c4bf7f6bb9a7eb0`.
The fixed-example analysis SHA256 is
`e55d7d2d84221939c02e5c8f7058cef091cbc73e669eb66e5ff91e7bde88cb0f`.
The update-matched driver SHA256 is
`e9f127912ab448bcd29619f145c58ae7b00c51e873de5963f084640cb589f52c`.
The cache-controlled input-only decode-frontier driver SHA256 is
`68fdacc951ad81a1133686173dd2e4aff7df09751ce2db5f298dde99397c7878`.
Its independent verifier SHA256 is
`2cedc90bf6cd9574ae6ce320e7a8c5702cf3468e7cdbf0c442290d6ccf93b1bb`.

## Shared task-ID joint LR/stopping frontier: verified AIRV4 screen

The first shared-ID stopping sweep varied the stopping point only at ID LR
`1e-4`; factorized ID received the broader learning-rate search. To make the
three-family comparison symmetric, a preregistered local frontier ran on the
same fixed tasks `5, 7, 20, 24, 30`. It crosses shared-ID LR
`1e-4`, `3e-4`, `1e-3`, and `3e-3` with ID stopping at `4`, `8`, `16`, `32`,
and `64` updates while holding LoRA at 64 examples/updates per task. Matched
no-ID and previously selected factorized-ID controls are rerun with AIRV4 and
decode batch 64, for 22 arms total.

Every evaluator receives challenges only with `SOLUTIONS` unset. The analyzer
cannot open labels until all 22 `COMPLETE` markers exist and
`FRONTIER_COMPLETE` is written. The independent verifier checks the frozen
prediction hashes, task-scoped RNG, zero-initialized prompt equivalence,
optimizer accounting, complete LR/stopping grid, and selection policy before
writing `VERIFY_COMPLETE`.

- Run root:
  `/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/shared_id_lr_stop_frontier5_s64_v4_db64_r16`
- Driver SHA256:
  `614b2c6ad0473e6dd45f498b75e3e9125d5f75e6bc3c80baa20d6218f068bbd1`
- Verifier SHA256:
  `d7fb4f623a99259affed1b3890e0bcba73d0bff107b39a295226c677da68de90`

Both matched controls completed first. Despite changing decode batch from 1 to
64, the no-ID control reproduced submission SHA256
`ffb8eef46d940e84c63a3e66da7ca875a023f4f7759d82ee831c5f389887705a`
and the selected factorized control reproduced
`336bfbba6d16e1cb562e9362208fa51fd630aa02fcbaedcf76813d20ffec424e`.
Thus the new shared-ID grid is bridged byte-for-byte to the earlier stopping
frontier rather than relying only on aggregate-score equivalence.

All 22 arms completed without an evaluator receiving the solution path. Labels
were opened only after `FRONTIER_COMPLETE`; the independent verifier then
wrote `VERIFY_COMPLETE`. Grid entries below are exact tasks out of five / macro
best-attempt cell accuracy:

| Shared-ID LR | 4 updates | 8 updates | 16 updates | 32 updates | 64 updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1e-4` | 1 / 33.31% | 1 / 33.31% | 1 / 33.31% | 1 / 33.31% | 1 / 33.31% |
| `3e-4` | 1 / 33.31% | 1 / 27.78% | 2 / 47.78% | 2 / 47.78% | 2 / 47.78% |
| `1e-3` | 2 / 47.78% | 1 / 27.78% | 2 / 54.98% | 2 / 60.58% | 1 / 34.98% |
| `3e-3` | 2 / 60.58% | 2 / 54.98% | 2 / 54.98% | **2 / 67.24%** | 2 / 54.98% |

Matched controls were no ID at 1/5 and 33.31%, and factorized task/view ID at
2/5 and 53.38%. The preregistered shared-ID winner is `LR=3e-3`, 32 ID updates:
2/5 exact (`task_7`, `task_20`) and 67.24% macro, with 87.69 seconds of TTT.
It improves macro accuracy by 13.87 points over factorized ID and 33.93 points
over no ID on this five-task screen. The short `3e-3`, four-update shared arm
already reaches 2/5 and 60.58%, so a small ID-update budget is competitive even
though the AIRV4-selected maximum occurs later. This non-monotone surface is
why equal ID step counts are not a fair comparison.

- Preregistration SHA256:
  `459e70d02ebbf8373f7425e5acd84efbb3c62cfddc0de384102f7f0a865fa484`
- Analysis SHA256:
  `866b9ef61aebcd47097ae6c2697afcbd59d9b5f00ac7f2f2a67b80cb0003c644`
- Verification JSON SHA256:
  `72868b0afe9d64ed4d4e4adad058ab05a635ec6de09e4dd5b754b0f06da5af86`
- Selected submission SHA256:
  `c651fcc6849a88b32f8713c5e3caae37c02957ce1c2637e6c0d42679ee7a0630`

## Full AIRV128 confirmation: verified

AIRV4 is too small to support a final decoding conclusion. A second,
separately preregistered run repeats all 20 shared-ID LR/stopping settings plus
the matched no-ID and factorized controls with AIRV128 and decode batch 64.
TTT remains fixed to the exact four-view stream used by the AIRV4 screen;
the additional 124 augmentation views are decode-only. The wrapper records a
per-task SHA256 over the exact ordered support-pair/view stream. The independent
verifier recomputes that hash and also applies a bounded loss-drift sanity check
against AIRV4, preventing the larger decode from silently changing adaptation.
Every evaluator remains prediction-only; scoring is again delayed until all 22
arms have finalized their submissions. The 128 view specifications are unique
combinations of D4 transforms and seeded color permutations. Every parseable
decoded grid is inverse-transformed, all 128 views participate in an exact-grid
frequency count, and the two most frequent grids become the submitted attempts;
AIRV128 is therefore an actual ensemble vote rather than an AIRV4 result padded
with unused generations.
The AIRV128 preregistration binds the completed AIRV4 verification hash so the
screening evidence cannot be changed after the larger decode begins.

An initial AIRV128 launch was stopped before its first arm completed when live
losses revealed that the unmodified `--views 128` argument also expanded the
TTT stream. Its unscored partial artifacts are preserved under the suffix
`.invalid_confounded_trainviews128`; they are excluded from all comparisons.
A second partial launch was stopped before its first arm completed because its
planned exact BF16 final-loss equality was too brittle across fresh processes;
it is preserved under `.invalid_strict_loss_receipt`. The replacement uses
exact stream hashes and a separately documented numerical sanity tolerance.

All 22 prediction arms completed before the solutions file was opened.  The
best shared-ID arm remained `LR=3e-3`, 32 ID-optimizer updates: **2/5 exact**
(`task_7`, `task_20`) and **66.6889%** macro best-attempt cell accuracy.  The
matched no-ID control reached **1/5**, **34.4444%**, and the factorized-ID
control reached **1/5**, **39.4444%**; both controls solved only `task_20`.
Thus AIRV128 did not add an exact solve over AIRV4, but it confirms that shared
task IDs add `task_7` on this panel while the factorized task-plus-view ID does
not retain that gain under the larger vote.

The stopping curve is informative.  At `LR=1e-3`, only 8 ID updates already
reach the same two exact tasks with **59.4444%** macro cell accuracy; 16 updates
reach **61.6444%**, while 32 falls to **54.4444%** and 64 rises to **66.6444%**.
At `LR=3e-3`, 4/8 updates solve only one task, 16/32 solve two, and 64 regresses
to one.  Therefore fewer ID updates can match the best exact count, but the
highest dense score in this sweep still occurs at 32 updates.  All arms retain
64 LoRA updates, so reducing ID updates alone does not materially reduce TTT
wall time; it is an optimization/regularization result, not yet a compute win.

Before label opening, two independent `LR=3e-3`, 8-update runs produced the
same submission SHA256 and identical training-stream hashes while differing in
terminal support loss.  The original 5%/0.02 cross-process loss sanity bound
was therefore amended, before scoring, to 15%/0.03.  The amendment changes no
training, prediction, scoring, or selection rule; the original rejected run is
preserved.  The final independent verifier checks the amendment hash as well as
all recipe, stream, initialization, prediction-receipt, and label-boundary
invariants.

- Run root:
  `/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903/shared_id_lr_stop_frontier5_s64_v128_db64_r16`
- Runner SHA256:
  `932510e934c2ee339f3cdf619d6c5c0a057a87cab16e8f5223ee25893910742d`
- Decode-only wrapper SHA256:
  `b18af24c28ab3602fcdfb7a18cf2d1b8bb642acb7f12bd8a18a652b062aa849d`
- Verifier SHA256:
  `eae1d533ac7f7899d403021b5ce4477bcd59f53c664897e514b28e582b161ccb`
- Preregistration SHA256:
  `5e5966cbadea66d3727ae52468e690d022fcf89793bae03c668fa461f82ac65f`
- Pre-label amendment SHA256:
  `dd6098bd5ea07aad0b9f572a36d88facc4d925c7f81c1f9a30895273b863593f`
- Analysis SHA256:
  `35fa8e5791c92a9cedf5267e57f7c002bf9a5da532065ce0682e39db86565744`
- Verification SHA256:
  `489bba3320e1778087c3add0d5005577eccaa2a48b2f3ad2c2935161d6c675da`
- Bound AIRV4 verification SHA256:
  `72868b0afe9d64ed4d4e4adad058ab05a635ec6de09e4dd5b754b0f06da5af86`
