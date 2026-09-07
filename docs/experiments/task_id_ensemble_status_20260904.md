# Task-ID TTT and ensemble research: live consolidated status

Last updated: 2026-09-04 16:05 CDT

This is the short operational index. Detailed receipts and interpretation live
in the linked model-specific reports. A row marked **verified** has sealed
outputs and host-side scoring; **prediction-only** has sealed outputs but no
label access; **running** is not a result.

## Verified conclusions so far

| Study | Panel | Best no-ID | Best ID-conditioned | Current conclusion |
|---|---:|---:|---:|---|
| Qwen2B task-local | tasks1--10 | 2/10, 35.35% | shared 2/10, 41.56%; factorized 2/10, 38.35% | IDs changed partial accuracy, not exact count |
| Qwen2B group size 2 | tasks1--10 | **3/10, 51.98%** | factorized 2/10, 51.58% | no-ID won this setting; ID was faster than task-local |
| Qwen2B group size 5 | tasks1--10 | 3/10, 49.49% | **3/10, 50.13%** | count tie with complementary solves |
| Qwen2B group size 10 | tasks1--10 | 3/10, 59.70% | **4/10, 71.89%** | strongest development evidence for grouped IDs |
| Qwen2B untouched confirmation | tasks31--40 | 1/10, 50.13%, 975.85 s | shared 1/10, **64.30%**, **482.94 s** | exact tie; ID doubled TTT throughput and improved macro accuracy |
| Qwen2B group size 30 | tasks1--30 | 6/30, 58.34%, 2,105.27 s | factorized **7/30**, **60.78%**, **1,400.76 s** | factorized ID wins exact/cell, is 1.50x faster in TTT, and uniquely solves task23 versus native full-support |
| mdlARC epoch 400 | holdout30 | AIRV128 0/30, 61.55% | task-local TTT1000+AIRV128 **0.5/30**, **77.08%** | best observed checkpoint; one of 50 queries exact |
| mdlARC epoch 650 endpoint | holdout30 | historical AIRV-only diagnostic 0/30, 51.82% | full-support task-local TTT1000+AIRV128 0/30, 74.14% | endpoint regressed; TTT remained mostly cell similarity |

Percentages are macro best-attempt cell accuracy. The task-local and early
group-size rows are development evidence and must not be read as private-test
estimates. Solved-task identities, hashes, timing, and recipe details are in
`nvarc_qwen2b_groupwise_task_id_ttt_20260903.md` and
`nvarc_qwen2b_task_id_ttt_20260903.md`.

mdlARC exact scoring is query-weighted: epoch 400 solved one query of the
two-query task `78332cb0`, hence 0.5 task credit rather than one completely
solved task. Epoch 500 fell back to 0/30 at 74.82%, so checkpoint quality was
non-monotonic despite declining training loss.
The AIRV-only holdout30 scores predate the corrected protocol and are retained
only as historical diagnostics, not as valid holdout selection arms. A
challenge-only supplementary audit verifies that the final TTT1000 arm used
all 94 original supports in every update (94,000 pair presentations total),
with fresh task IDs and checkpoint reset per task; receipt SHA-256
`02c98009c38805aeeed333ab716bbdf5d85463f9630314445f53da1d29172035`.

## Active experiments

### Local RTX 3090: verified group-30 Qwen2B frontier

- Fixed tasks1--30, physical batch 30, AIRV128, decode batch 64.
- All nine preregistered arms completed, all nine prediction-only audits
  passed, and independent host-side scoring wrote `VERIFY_COMPLETE`.
- Best no-ID: LR `2e-3`, 128 updates, 6/30 exact, 58.34% macro cell, 2,105.27
  seconds TTT.
- Factorized task/view ID: LR `2e-3`, 80 total/eight ID updates, 7/30 exact,
  60.78% macro cell, 1,400.76 seconds TTT.
- Factorized ID improved exact and cell quality while reducing TTT by 33.46%
  versus no-ID 128. The two arms have an 8/30 union: factorized uniquely adds
  tasks 5 and 6 while no-ID uniquely retains task30.
- The original short sweep did not bracket the no-ID stopping point: no-ID 192
  tied 128 at 6/30 with lower cell accuracy, but that single extension is not
  evidence that substantially longer training cannot help. Independent
  prediction-first 256/512/1,024 no-ID and factorized frontiers were therefore
  launched. The no-ID frontier now runs on the accelerator GH200; conditional
  2,048/4,096 extensions remain allowed only when the upper endpoint is still
  improving. Shared-ID 96 did fall from 5/30 to 4/30 despite lower loss.
- Verification SHA-256:
  `8b1713b7321767b807580b9f3b675dad3fd1b903a99ad181eb08673c7ce46c54`.
- The five authoritative local control receipts are also copied to NFS and
  sealed into one independently rehashable evidence bundle. It preserves the
  task-local AIRV4 selection, task-local AIRV128 controls, group-30 AIRV128
  controls, and disjoint-ten shared-ID replication without recomputing any
  predictions or scores. Bundle SHA-256:
  `81fbeac3e141204396adb28376673d4e8d772376dc1030ef5fd9581d5896d3f3`;
  sealer SHA-256:
  `2bcb37f320ae07a43cf4233d6b5bba11d2a2a326e11b025f768880201fe075f7`.
  The final consolidator fails closed unless the exact five-source set, all
  three label-safety assertions, all four local comparison sections, every
  source hash, and the sealer hash agree. Consolidator SHA-256:
  `b32963731987478faf9d6e613f64b152033f9875b14d41da257a553282bd518d`.
- The preregistered factorized stopping extension is verified complete.
  Steps 32/48/64 scored 3/30, 4/30, and 6/30 respectively, with exact
  loss-prefix parity. Earlier stopping therefore did not improve ID quality;
  64 steps remains selected. Extension verification SHA-256:
  `007b24d9c31fa1f65737362e11e5edcee3f7ae3911bc9065ea3fdd19f0a0056f`.
- The longer factorized group-30 frontier stopped safely after the completed
  512-update arm produced zero valid AIRV views and terminal loss 2.790866.
  Its automatically started 1,024 arm was stopped before useful compute and
  preserved as prediction-validity dominated; labels had not been opened.
  Independent scoring then confirmed 256 updates at 6/30 and 48.85% versus
  512 updates at 0/30. Its nominal 40.12% cell score is only overlap from the
  deterministic query-input fallback used when no parseable AIRV candidate
  exists; it is not decoded model quality. The selected 256 arm still trails the
  64-update factorized arm on cell accuracy and is 4.14x slower, with the same
  exact solve set. Early-stop decision, analysis, schedule audit, and final
  verification SHA-256 values are respectively
  `2a0e05174f4bfb2fbdbc445c70eac19b91c5e7e22fa2fecd5805be5127a9ef5c`,
  `49f842bfc0dd51c5cfda0159cbf58eeb70274a158d5984aef78ac4fb2ac369c7`,
  `314c493b619d18aee852c7ed41f0fc621cab7f644aa87ffa5568b87ddc86280e`,
  and `591e6510b430580abad54e0b08184c539023526cba0705226aaf3840acb75d61`.
- The final factorized 80/96/128 refinement completed and independently sealed
  with the same eight ID updates, LoRA LR `2e-3`, physical batch 30, and
  AIRV128. The selected point is **80 updates: 7/30 exact, 60.78% macro cell,
  1,400.76 seconds TTT, and 1,052.58 seconds decode**. It solves tasks 2, 4, 5,
  6, 7, 20, and 23. The 96- and 128-update arms fell to 5/30 and 54.11%/50.69%,
  so the optimum is bracketed and the preregistered 160/192/256 extension was
  correctly skipped. Parseable decode views were 1,905/3,840 at 80 updates,
  1,936/3,840 at 96, and 1,860/3,840 at 128.
  A pre-score configuration diff confirms that the only differing fields are
  `steps_per_group` and the implied `training_examples_per_task` (80/96/128).
  Task order SHA-256 is
  `3a1adf16214ad09e3ca85539bd8118c17193f01ebcac34e1906972de474736e1`
  and the identical 128-view schedule SHA-256 is
  `3c88fa149f6fe64ba998d0527733f9df2ad351e5d67697794df5ec8aa1347c09`.
  The 128-update arm completed training with terminal loss `0.005427`; the
  entire frontier completed with zero service restarts. Verification, analysis,
  and preregistration SHA-256 values are respectively
  `efc666caa73445c985808822aee7d8ddab5cb325e8741a80d9d7e7fcb0b8448a`,
  `d95c890d4f41907ff49fa98305b656b456ba7df66678eeb898bda831893f4259`,
  and `ab28c5388be2e9ddf2ac105143d1977ae60ad69963e5fe0ea2fb359293e331d6`.
  The independent no-ID/fresh-ID selector therefore chose no-ID 128 and
  factorized-ID 80; its transferred receipt SHA-256 is
  `29b7180cbd3c00889f6e342228c50071afc4a9213d1de25b363ce0298099b8d2`.
- The native full-support AIRV128 reference is verified on all 30 tasks:
  **22/30 exact**, **81.63%** macro cell, and 267.41 seconds/task. It used
  7,680 batch-1 optimizer updates, 4,018.94 seconds of trainer time,
  `1.3361e17` reported training FLOPs, and 4,734 MiB peak device-wide memory.
- Against it, factorized-ID-64 is **6/30**, 56.89%, but **3.89x faster** at
  68.82 seconds/task. It uniquely solves task 23, which native full support
  misses, for a **23/30 union**. This is both a speed-frontier and an
  ensemble-complementarity win under the stated criterion, not an accuracy or
  memory win. No-ID-128 also uniquely solves task 23 but is only 2.59x faster.
  The newly selected factorized-ID-80 improves to **7/30** and **60.78%** while
  remaining **3.27x faster end-to-end** than native full-support. It also
  uniquely contributes task 23, preserving the same 23/30 union; this is the
  strongest grouped-ID quality point so far, though it remains far below native
  full-support's exact accuracy.
- Task 17 completed all 256 updates and all four 32-view decode batches but
  produced no parseable grid; its canonical `[[0]]` fallback correctly scores
  zero. A fail-closed recovery preserved the original failed directory and
  required exact per-task finish/update/decode receipts before sealing a
  separate prediction-only partition. No rerun or extra attempt was granted.
- The merged score, comparison, and separately implemented verifier all pass.
  The verifier rehashed both partitions/manifests, independently recomputed
  every cell score, and checked label-boundary, coverage, overlap, union, and
  timing arithmetic across all 11 input-only arms. Verification JSON and
  manifest SHA-256 values are `32fac8eafb4ede775bab067a937df944bdbfb6456f6516d2b5dde0b50fd8ecc5`
  and `402725e60c5baf156a2dfc1884cda2eacd7da0693003008ad878f7f81f0d19d4`.

### GH200: matched continued pretraining

- NVARC rebuilt-v2 all-32-shard mixture, Qwen2B step-17,800 base, batch 128,
  5,000 updates per arm.
- The no-ID arm completed 5,000/5,000 updates in 59,564.05 seconds. Final loss
  was `0.069996`, all-step mean `0.078750`, final-20 mean `0.081307`, and
  final progress throughput 10.75 examples/s. It consumed 405,849,268 tokens;
  peak allocated/reserved memory was 68.03/75.46 GiB.
- Both checkpoint-5,000 and final-model manifests were fully rehashed before
  handoff. Their manifest SHA-256 values are
  `efeda5d9322a1c2f923628eea26c5f0182e1790c1d8a5c6418356d7fa992a156`
  and `67a6439c05c0f35a3b307576d3807850e833203f20204e757e9418e693d132f5`.
- The original handoff guard mistook the completed trainer's zombie process
  under its intentionally stopped wrapper for PID reuse. A scoped recovery
  verified both full manifests, the stopped parent/zombie identities, and an
  empty GPU, then reaped only that owned pair. Recovery receipt SHA-256:
  `4ac30f03036d7455fcaf80a078da2d6c019451da3a1cdde76dc1e2cb899def36`.
- The unchanged matched factorized task-plus-augmentation arm launched at
  09:00 CDT with batch 128, model LR `1e-5`, task/view LR `1e-4`, and zero
  restarts. At the 14:55 CDT snapshot it had reached update 1,600 with loss
  `0.056424`, recent 25-update mean loss `0.075111`, and throughput 10.52
  examples/s; the GPU was healthy at 100% utilization and approximately
  81.0 GB used. Checkpoint 1,500 and its current trainer-state pointer are
  present; checkpoint 2,000 remains the next controlled pause.
- The corrected final driver separates two panels. Zero-update AIRV128 uses 30
  task families sampled during pretraining, with a different exact pair proven
  absent from all 640,000 sampled examples through update 5,000. Batch-1 and
  batch-16 full-support-set TTT with fresh IDs remain on excluded holdout30:
  every demonstration is a gradient example, and every query decode prompt
  contains only its input board. The
  revised runner/verifier pair is staged for atomic promotion at the next owned
  checkpoint pause, so the live trainer shell is not mutated in place.
- A fresh-ID implementation audit confirmed that each holdout task reloads the
  same zero-initialized task/view rows and initial LoRA weights, resets its RNG
  from a deterministic task-specific seed, and creates a new optimizer. The
  transferred projection is frozen, and neither evaluation commands nor the
  private verifier reference the pretraining family/augmentation ID tables.
  The evaluator, continuation verifier, pretraining module, and private replay
  tests pass 43/43.
- The intermediate no-TTT/AIRV32 retention gate was corrected before its first
  checkpoint. Its v4 unseen-task design was invalid for input-only inference
  and was stopped without predictions. The active v7 controller contains ten
  pretraining-seen task families, each evaluated on a different exact pair
  proven absent from the sampled stream through update 2,000. It performs zero
  updates and consumes zero supports. Checkpoints 1,000 and 2,000 use the same
  seen-family retention panel; excluded holdout30 is reserved exclusively for
  the final full-support-set, task-local TTT evaluation with fresh IDs.
  The evaluator now emits per-original-support-pair example counts, and the
  final verifier rejects an arm unless every provided pair has a positive count
  and those counts reconcile to total TTT examples.
- Checkpoint 500 passed that corrected retention gate: both continued no-ID and
  factorized checkpoints achieved **3/10 exact and 55.71% macro cell**, solving
  the same three tasks with byte-identical submissions. The independent
  verifier confirmed zero updates and zero support consumption before the
  factorized trainer resumed exactly from step 500.

## Transfer queue

Cross-model GPU pilots remain gated behind the Qwen2B decision so they inherit
an evidence-based horizon rather than an arbitrary one.

1. NVARC Qwen4B: closest mechanism transfer; metadata staged, full shard hashes
   deferred until the GH200 is free.
2. CodeT5-large: groupwise encoder-residual/LoRA runner and prediction-only
   auditor implemented; 25 focused tests pass; full model manifest pending.
3. DRM W1280: explicit support-free ablation with fresh task IDs for TTT/AIRV,
   retaining native support-conditioned inference as a separate reference.
4. T5Gemma2 1B: encoder task-residual transfer using its established adapter
   and tokenizer contracts.

Every transfer must independently tune no-ID and ID horizons, use AIRV128 for
quality decisions, record solved-task identity for ensemble complementarity,
and generate fresh local rows for unseen/private task IDs.
No input-only ID recipe is promoted until it is compared with a matched native
full-support-prompt condition. We track three separate ways to beat that
reference: higher exact quality, a speed/resource-frontier win even when exact
quality is lower, or different exact items that increase the ensemble union.
The latter two do not require a higher standalone score, but their tradeoff is
reported explicitly rather than described as an accuracy win. Until the
full-30 comparison is present, the verified Qwen2B result establishes TTT
acceleration versus input-only no ID; the five-task pilot suggests a large
speed/resource tradeoff versus complete NVARC but is too small to settle its
full-panel magnitude or complementarity.

The initial 64-update factorized point is not treated as tuned. A sealed
prediction-only local frontier launched at 09:10 CDT on September 4 at
256/512/1,024 grouped updates, with 128 ID-update steps and AIRV128. Because a
grouped update contains 30 task examples, the three arms use 1x/2x/4x the
7,680 task-example exposure of the native 256-updates-per-task reference. The
frontier preregistration SHA-256 is
`c34218bce433a3254f4da7fb5dbfe0b9b03f3a76ae25558a8a1557da7246e6fb`;
no labels will be opened until all three prediction arms are complete.
The 256 arm reached its 128-step ID freeze point at loss `0.006230` with zero
restarts; the shared LoRA now continues alone. A zero-GPU waiter is installed
for the preregistered 2,048/4,096 conditional extension, so an improving 1,024
endpoint cannot be incorrectly reported as the optimum.
The final selector and staging gate also refuse the continued-model GH200
evaluation if 4,096 remains an improving endpoint. A remote zero-GPU watcher
is armed, but cannot launch until both that bracketed selection and the
continued-pretraining verification marker exist. The expanded focused suite
passes 44/44.

The no-ID arm has now been treated symmetrically. Its prediction-first
256/512/1,024 frontier completed, passed both exact schedule-prefix audits,
froze all predictions before label access, and passed independent host-side
verification. Combined with the prior 128-update point, the result is:

| No-ID updates | Exact | Macro cell | TTT seconds | Decode seconds | Exact tasks |
| ---: | ---: | ---: | ---: | ---: | --- |
| **128** | **6/30** | **58.34%** | 2,105.27 | 997.06 | 2, 4, 7, 20, 23, 30 |
| 256 | 5/30 | 52.54% | **808.67** | 939.93 | 2, 4, 7, 20, 23 |
| 512 | 5/30 | 54.59% | 1,615.05 | **842.22** | 2, 4, 7, 20, 23 |
| 1,024 | 0/30 | 40.12% | 3,222.49 | 1,071.48 | none |

The independently selected no-ID horizon therefore remains 128 updates.
Neither 256 nor 512 added a new exact task, and both lost task 30; 1,024
collapsed completely: all 3,840 requested AIRV views were unparseable, so both
submission attempts were the evaluator's deterministic query-input fallback.
Consequently its nominal 40.12% macro-cell score measures fallback input/target
overlap, not model prediction quality; 0/30 exact and zero valid views are the
relevant endpoint evidence. The endpoint is bracketed, and the adaptive service
emitted `EXTENSION_NOT_REQUIRED`, so no 2,048/4,096 compute will be spent.
Verification, analysis, and preregistration SHA-256 values are respectively
`0423d5933756befa81cebb61617fac75d811c71540587d9cdc9131e21c2f9779`,
`414946e337ec86850aea21790307fab47ef70f1369cf3cae8f6627a96749072d`,
and
`65a328903ccad7fec02bdb808cde751547e79e343f617483557016af51ac2ae9`.
The horizon handoff selector was corrected before either live frontier could
reach it: it now accepts the authoritative baseline receipt's
`verified_complete` status in addition to `verified`. Its output also embeds
the selector implementation hash, and final consolidation verifies that hash.
This prevents an otherwise fully completed GPU sequence from failing at the
status spelling mismatch and binds the eventual choice to the corrected code.
Selector SHA-256:
`5bcd382cfdfce8832f1eff639d7e291cc5d1d556b3d70ee937272aa59f56cc3c`;
consolidator SHA-256:
`b32963731987478faf9d6e613f64b152033f9875b14d41da257a553282bd518d`.
If no-ID improves at 1,024, a staged adaptive branch evaluates 2,048 and runs
4,096 only when 2,048 improves on 1,024. An improving 4,096 endpoint blocks
handoff rather than being mislabeled optimal.
The no-ID 1,024 arm completed training and AIRV128 decoding. Its
logged loss rose to `4.668408` at update 576 after remaining below `0.02`
through most of the first 544 updates, and ended at `2.469421` at update
1,024. This is recorded as an optimization-instability warning, not used as a
stopping or quality decision; the sealed AIRV128 predictions independently
confirmed the collapse and prevented any 2,048 extension.
The evaluator uses finite-loss checks and global gradient-norm clipping at
`1.0`; the process remained alive with stable memory and no restart. The LoRA
optimizer is constant-LR AdamW at `2e-3` with zero weight decay and no horizon
scheduler. The abrupt but finite transition is therefore evidence of this
long-horizon optimization recipe leaving its useful basin, rather than an OOM,
NaN, restart, or input-schedule failure.

The GH200 long factorized arm now has early checkpoint safeguards rather than
waiting blindly for update 5,000. At updates 500, 1,000, and 2,000, a fixed
first-ten-task no-support AIRV32 comparison pauses the owned service only after
a complete checkpoint, compares matched no-ID and factorized model states,
and resumes exactly if the conservative retention gate passes. The gate stops
on a severe exact-and-cell regression and fails closed on infrastructure
errors. This pilot is a compute-safety signal, not the final fresh-ID quality
comparison.
It does not run a mechanism gate on excluded holdout30 at checkpoints 1,000 or
2,000. Fresh-ID mechanism and horizon choices are tuned on development or
pretraining-seen panels; holdout30 is used only for the final full-support-set,
task-local TTT comparison.
On the identical data stream, the 16 logged 25-step windows through update 350
have mean factorized-minus-no-ID loss difference `-0.00000106`; the training
trajectories are effectively indistinguishable so far. That is a reassuring
stability check, not solve-quality evidence.

At 12:14 CDT, the independent local 256- and 512-update factorized runs were
found to match their rounded loss history through update 96 but then diverge
at full precision despite identical seeds, configs, and deterministic
task/view/pair schedules. The original frozen verifier incorrectly treated
bit-identical GPU optimizer losses as proof of schedule identity. It remains
unchanged for provenance and is expected to reject the completed frontier.
An armed recovery service will preserve that rejection log, verify all
prediction hashes, audit the exact task/view/pair counts and optimizer
exposures, and only then score and release the queue. The corrected schedule
auditor is SHA-256
`3f8e458f2581c860eb171cec2ae69160563e764b904dad9832fffe4caed5d56d`.
All not-yet-started no-ID and adaptive stages now preregister this corrected
criterion. This does not change any training or prediction artifact; it makes
the comparison one between independently seeded, schedule-matched GPU runs,
not a false claim that the shorter run is a bitwise prefix of the longer one.

At 12:29 CDT, a second authorized Lambda `gpu_1x_gh200` was provisioned as
instance `2dd5ab270c7a4d67ae56541dabf8ef43` at `192.222.51.78`. Its preflight
showed 0 MiB GPU memory, zero utilization, no compute PIDs, the shared
`east-3` NFS mounted, and approximately 12 PB free. It does not touch the
original trainer or the local RTX 3090 run. Service
`arc-nvarc-qwen2b-checkpoint1000-freshid-dev10-20260904.service` is waiting
for the immutable factorized checkpoint-1,000 manifest, then runs a matched
full-support development gate on the previously used ten-task panel. The four
arms are original step-17,800 no ID, checkpoint-1,000 continued no ID,
checkpoint-1,000 factorized model without IDs, and that factorized model with
fresh projected task/view IDs. All use 256 group-10 TTT updates, every visible
support pair, AIRV128, and decode batch 64; predictions freeze before labels
are opened. After three preserved pre-update environment failures exposed the
missing PEFT overlay, one missing staged evaluator dependency, and the
PyTorch-2.7 gradient-checkpoint input hook, a one-update compatibility smoke
completed with finite loss and decode. The final GH200-only wrapper leaves the
frozen base evaluator untouched. Runner and verifier hashes are respectively
`b9c507065e660152f931f2b9d3f641b11e55544f52833d97a3351f9eb3df35e9`
and
`6d30df9997a76fb0828e5557079f3dd6eece8db84d8897e555cce6a6891f09ad`.
The excluded holdout30 is not present in this checkpoint-selection gate. The
four-arm gate is now verified. Original step-17,800 no ID, checkpoint-1,000
continued no ID, and the checkpoint-1,000 factorized model with IDs disabled
were identical at 3/10 exact and 49.7697% macro cell, solving tasks 4, 7, and
20. Fresh projected IDs reached **4/10 exact and 56.9697% macro cell**, adding
task 30 without losing a baseline solve. TTT cost was essentially matched:
105.02 seconds for fresh IDs versus 103.76 seconds for continued no ID; TTT
peak allocation was 5.54 GB versus 5.51 GB. Receipt hashes are preregistration
`2461943b40e142b7498e4bb8e7c43369f6b656eaaacd0612b7e2985d41fc16b9`,
analysis `14fc470485148ed511a42a063fc1598defe5e62dd6aea1b92f11165f92e85570`,
and verification `62a0ac19afefa246041316de069dd2b925ab3c14416518d456dea055eb9c731f`.
All four predictions froze before host-side labels were opened.

The same accelerator now has a second zero-restart service queued behind that
gate, `arc-nvarc-qwen2b-noid-group30-upper-20260904.service`. It will run the
independent no-ID group-30 256/512/1,024-update frontier with AIRV128, exact
schedule audits, and prediction-first scoring. The redundant zero-GPU local
no-ID waiter was stopped after this queue was verified active. After preserving
a zero-update Bash declaration failure, the corrected accelerator arm is now
running at physical batch 30; its first update used 17.5 GB at 100% GPU
utilization. The local RTX 3090 factorized frontier and its recovery verifier
remain undisturbed.

The accelerator no-ID 256-update prediction has since finalized and passed its
prediction-only audit: 808.67 seconds TTT, 939.93 seconds AIRV128 decode,
1,706/3,840 parseable views, 18.75 GB peak TTT allocation, and submission
SHA-256
`96713f7351edfd0cf94b2dee1abd536b4e26fc8e6b9e0171d3b7ab58ced0443f`.
That is a 5.40x TTT speedup versus the local factorized 256-update run. It
remains deliberately unscored until the preregistered no-ID 512 and 1,024
predictions freeze; the 512 arm is running now.

On the original GH200, checkpoint 1,000 also passed the frozen retention gate:
continued no-ID and factorized were identical at 3/10 exact and 55.7091% macro
cell accuracy. The factorized conditioning state was nontrivial (31,876
nonzero augmentation rows, 27,381 nonzero family rows, and 2,048 nonzero
projection parameters). Training resumed exactly from checkpoint 1,000, was
observed at step 1,025 with zero service restarts, and produced resume receipt
SHA-256
`cbe2dfd501fbdafa3b14801bd9f1c75b699283da98d0771461fc6c4a922213b4`.

At 13:54 CDT, the local fresh-ID refinement reached 80/80 updates with loss
`0.009703` and zero restarts; its AIRV128 decode was still running. The second
GH200 no-ID 512 arm had reached 256/512 updates with loss `0.000414`, also at
zero restarts and 100% utilization. These losses are health evidence only;
the independently frozen exact/cell scores select the horizons.

An audit of the queued final path found two stale assumptions before they
could spend evaluation compute: the old continuation driver still contained
seven fixed 64-example task-local arms, and the support-stratified groupwise
runner applied one shared horizon to both no-ID and fresh-ID arms. A corrected
runner/verifier pair is staged as `.next` on the original GH200 for atomic
promotion at the owned checkpoint-2,000 pause. It leaves the matched 5,000-step
training and pretraining-seen zero-support retention gate unchanged, but
defers excluded holdout30 to the groupwise prediction-first runner after the
two development horizons are independently bracketed. Staged runner and
verifier SHA-256 values are
`eb10063acbfbd1d1b68dabf386984361d8f8d0aafb02f5d483733544cabc07cf`
and
`bdf274bc06e26cb5cfabd9c52c36913588d0ab0c57aa6c6a82f821649b04daa0`.
The final groupwise runner now applies separate update counts and separately
selected learning rates to no-ID and projected fresh-ID arms, scales each
group-30 learning rate by the visible support-count stratum size, and its
verifier requires every visible support pair in every training view to have
positive exposure. It uses challenge-only support-count grouping, fresh zero
task/view rows, a frozen transferred projection, AIRV128, and host-side
scoring only after every arm is frozen. Nineteen focused tests pass.

The second GH200 now also has a zero-GPU conditional watcher,
`arc-nvarc-qwen2b-noid-group30-adaptive-20260904.service`. It exits without
GPU work unless the verified 1,024 endpoint improves on 512; only then does it
run 2,048, and it runs 4,096 only if the frozen 2,048 score improves on 1,024.
The runner uses the same no-ID group-30 schedule, LR `2e-3`, AIRV128, and
GH200 compatibility wrapper as the upper frontier. Runner/verifier SHA-256
values are
`c31928e92077fecea1f0515ae99cb3493d1347a59c3497ad54b262c5a11fef0b`
and
`36df31167471b1b47b60640b151a0ba91d44f0947efa0026b8cd9c12e330a61f`.
The local transfer watcher was replaced and restarted so it mirrors the
second-GH results, waits for any required adaptive extension, and transfers
only a receipt whose no-ID and fresh-ID endpoints are both independently
bracketed. The new adaptive/selection path has 11 focused tests passing.

At 14:11 CDT the fresh-ID 80-update arm completed and passed its
prediction-only audit. It used 1,400.76 seconds of TTT, 1,052.58 seconds of
AIRV128 decode, produced 1,905/3,840 parseable views, and froze submission
SHA-256
`039491617d7bcf2b05d4b6bc08f9d69f1468e07145ce1409690e0cbd6928d238`.
The 96-update arm started automatically; no development labels have been
opened. A separate zero-GPU service,
`arc-nvarc-qwen2b-factorized-ps8-adaptive-20260904.service`, now guards the
upper endpoint. It exits if 128 does not win; if 128 wins, it evaluates the
prediction-first 160/192/256 bracket with prompt updates still fixed at eight.
This prevents total LoRA horizon from being conflated with ID stopping.
Runner/verifier SHA-256 values are
`310673eb199cd2c59521a1ff44b34b757f693ef2f10c3627862f0ef52ec65dc1`
and
`598f4fbdb42617678f9751a8e777b3e521a5f1c14f86623ad0022624e821140c`.

At 14:23 CDT all three compute tracks remained healthy and independently
owned. The original GH200 factorized continuation was at update 1,450/5,000,
latest loss `0.066107`, recent mean `0.078135`, current model/ID learning rates
`8.50618e-6`/`8.50618e-5`, 10.57 examples/s, 81,025/97,871 MiB, and 100%
utilization. Its recorded peak allocation is 72.13 GiB. The service has zero
automatic restarts; two earlier controlled checkpoint pauses are preserved in
the system journal and the current process is an exact `--resume` from the
manifested update-1,000 checkpoint. At the current rate, update 5,000 is about
12 hours away, before final retention/frontier evaluation time. The second
GH200 no-ID 512-update arm had completed training and was in AIRV128 decode at
19,741 MiB and 57% utilization; its 256 result remains frozen but unscored.
The local RTX 3090 fresh-ID 96-update arm had reached update 32/96 with loss
`0.041465`, using 21,172/24,576 MiB at 100% utilization. All three services and
both adaptive zero-GPU waiters showed zero restarts; no recovery action was
required.

The final support-stratified runner and verifier were strengthened before
launch to bind and verify each selected model's complete
`SHA256_MANIFEST.json`, including weights, rather than only `config.json`.
Their new staged SHA-256 values are
`a6e8de2936d6dcb131a9ef5128cfcb6c0ffff644f315ada985818a959d3f4272`
and
`6f2dd6def37516b69b638dfad9d0f2b889f3db89ede08f8323b683a30fd37bb6`.
The already-running waiter has not entered evaluation, so this changes no
prediction and will be incorporated into the immutable preregistration when
the gate opens.

A separate reproducible private-test replay is now staged on the shared NFS.
It accepts only an input-only private challenge file plus the verified final
frontier receipt, selects the winning arm without private labels, groups tasks
only by visible support-pair count, scales the independently selected group-30
learning rates, creates fresh zero task/task-view rows, reuses only the frozen
projection when the projected-ID arm wins, consumes every visible support pair
in each of four training views, and performs AIRV128 at decode batch 64. It
emits no scores and independently checks all model, code, stratum, merged
submission, and audit hashes before writing `PRIVATE_VERIFY_COMPLETE` and
`PRIVATE_PREDICTION_COMPLETE`. Runner/verifier SHA-256 values are
`832a74cd2c89f4ea1edb804d400f56c6ebde3a9ec65a421f2f7a4bb5402fd809`
and
`8c62d9932a1f5a90ef0f78d4f42c288e10e7197a0c1ea268142292af80bb583b`.
The focused private/frontier/merge suites pass 11/11 and the staged remote
copies pass Bash syntax and Python byte-compilation checks. No private labels
or private challenge file were available or opened; this is the repeatable
submission procedure, not a claim of a private score.
Both runners verify every manifested model artifact before spending evaluation
compute; their independent post-run verifiers repeat that check before
accepting the result.

At 14:25 CDT the second-GH no-ID 512-update prediction also froze and passed
its prediction-only audit. It used 1,615.05 seconds of TTT and 842.22 seconds
of AIRV128 decode, reached final loss `0.00018913`, produced 1,853/3,840
parseable views, and has submission SHA-256
`0057f742d0b14e75f7bcdf0746199e259525b35cca16653d30c4d7c4f94ed36e`.
The runner immediately started the preregistered 1,024-update arm. Both 256
and 512 remain unscored until that prediction freezes, so the selection still
has no feedback from development labels.

To avoid running the continued pretrain from checkpoint 1,000 to 5,000 with
no intermediate solve-quality evidence, a reusable prediction-first
checkpoint development gate is now staged and waiting on the second GH200 as
service `arc-nvarc-qwen2b-checkpoint2000-freshid-dev10-20260904.service`.
It consumes zero GPU while waiting for the manifested factorized checkpoint
2,000 and for the currently owned horizon work to release the device. It then
replays the fixed previously used dev10 panel at group size/physical batch 10,
256 updates, four training views, and AIRV128 across original no-ID,
checkpoint-2,000 continued no-ID, factorized-model/no-ID, and factorized-model
with fresh projected IDs. Predictions and audits must all freeze before the
development solutions are opened. Every full model manifest and every visible
support pair/view exposure is verified; excluded holdout30 is not used. The
generic runner/verifier hashes are
`23df327a3f93739c5d7f5579d7e6ead4f7be37b9ea00b568c7f9723863b8643f`
and
`e6f89ffd610893b2eed124c2ae48472ec1077f9c282679e79397867f0e114f45`.
The combined focused checkpoint/private/frontier/adaptive suite passes 27/27. This gate
reports a severe-regression signal but does not autonomously stop the original
trainer.
After its first zero-GPU launch, the waiter was intentionally stopped and
restarted once to stage a test-discovered provenance correction: the challenge
path is now carried in the preregistration rather than hard-coded in the
verifier. The owned no-ID 1,024 process remained PID 30213 with 19.7 GB
allocated throughout. The corrected checkpoint verifier now has a complete
synthetic checkpoint-2,000 replay test in addition to the manifest and static
contract tests.

The same generic gate is now using otherwise idle second-GH200 capacity to
evaluate the completed checkpoint 1,500 while checkpoint 2,000 is still being
trained. Its first launch failed closed before GPU allocation because the
runner interpreted a whole-checkpoint manifest relative to the nested `model/`
directory. No artifact was corrupt. The runner now verifies checkpoint
manifests relative to their checkpoint roots and the original model manifest
relative to its model root; 3/3 focused tests and Bash syntax pass. The repaired
checkpoint-1,500 service reached 6.3 GB allocation and 89% utilization with
zero restarts. The checkpoint-2,000 service remains queued behind it and will
start automatically once both its manifest exists and the second GPU is free.

At 14:38 CDT the original trainer's checkpoint-1,500 structural receipt was
also checked without rehashing its 11.88 GB tree during active training:
`trainer_state.step`, `latest_checkpoint.step`, and the resolved latest path
all identify checkpoint 1,500; its 13-entry manifest, conditioning state, and
model config are present. Full artifact hashing remains the responsibility of
the checkpoint controller when it pauses the owned trainer, avoiding extra NFS
I/O in the hot training path. The staged `.next` continuation hashes still
match their recorded values, and its holdout30 evaluator function is uncalled;
the executable path runs only the three pretraining-seen zero-support retention
arms before marking holdout30 deferred to the groupwise frontier.

The superseded monolithic consolidator still expected the removed fixed-64
holdout arms, so a corrected final consolidator and zero-GPU waiter are now
staged on NFS. Service
`arc-nvarc-qwen2b-final-consolidation-20260904.service` waits for the verified
long run, independently bracketed horizons, checkpoint-2,000 development gate,
and final four-arm support-stratified frontier. It then verifies the mdlARC
receipt, horizon transfer, frontier analysis hash, native full-support full30
receipt, and private replay implementation hashes; calculates end-to-end
speed, exact/cell quality, and solved-task complementarity; and writes atomic
JSON/Markdown plus `CONSOLIDATION_COMPLETE`. It fails closed if any required
receipt is absent or unverified. Consolidator/waiter SHA-256 values are
`b32963731987478faf9d6e613f64b152033f9875b14d41da257a553282bd518d`
and
`53250921cc3b7ba13567ee058bb7823ab79f8ff8fd05f801caddf54e06dc0292`.
The verified native full-support receipt was copied to NFS with SHA-256
`32fac8eafb4ede775bab067a937df944bdbfb6456f6516d2b5dde0b50fd8ecc5`;
the copied private staging receipt hash is
`b0afdd72018407a0f342721dc7c1bd180a40b4606e7300385c122792669e96e3`.
The zero-GPU consolidation waiter was safely recreated after each staged
verification revision, most recently to bind the corrected horizon selector
hash. Its current instance has zero restarts. The final JSON and Markdown
preserve all four frontier arms' exact, cell, TTT, decode, and total-time
results rather than only the selected arm. It also renders the four sealed
local-control comparisons as numeric Markdown tables rather than leaving them
only in machine-readable JSON. No trainer or evaluator was restarted.

## Authoritative detailed reports

- `docs/experiments/mdlarc_checkpoint_progression_20260903.md`
- `docs/experiments/nvarc_qwen2b_task_id_ttt_20260903.md`
- `docs/experiments/nvarc_qwen2b_groupwise_task_id_ttt_20260903.md`
- `docs/experiments/nvarc_qwen2b_taskid_continue_v2_plan_20260903.md`
- `docs/experiments/task_id_cross_model_transfer_plan_20260903.md`
- `docs/experiments/task_id_cross_model_staging_20260903.json`
