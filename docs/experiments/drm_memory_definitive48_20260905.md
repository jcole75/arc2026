# Stronger persistent-memory / TTT study

Status: active execution; seeds1–2 are terminal and seed3 is dispatched with frozen settings.

Recovery update at2026-09-06 22:36CDT: the first seed3 continuation failed
before creating any seed20260907 stage because a workstation reboot mounted
the NTFS 8T volume read-only. The error was the initial exclusive log creation,
so no partial native/group output exists. Live mount diagnostics showed the
volume dirty/unclean but not hardware write-protected; a read-only `ntfsfix`
check passed MFT/MFTMirr and alternate-boot-sector checks. With no process using
the mount, it was cleanly unmounted, repaired with `ntfsfix -d`, and normally
remounted read-write. A write probe passed. The frozen retry service
`arc-drm-memory-definitive-seed3-retry1-20260907.service` is active and is
re-auditing the32 completed roots before launching the first fresh seed3 stage.

Continuation update at2026-09-06 22:19CDT: seed20260906 completed all16
group-seed jobs and its bounded service exited successfully. Across seeds
20260905 and20260906,32/32 existing comparison roots have valid structural
audits with `query_scoring=false`; the study is32/48 complete. The final
continuation `arc-drm-memory-definitive-seed3-20260907.service` is active and
is re-auditing those completed boundaries before creating the first fresh
seed20260907 stage. No held-out correctness scoring has occurred.

Continuation update at2026-09-06 06:05CDT: all16 group-seed jobs for paired
seed20260905 passed their existing structural audits with query scoring disabled.
The bounded seed1 service exited successfully after group15. A fresh24-hour
continuation service `arc-drm-memory-definitive-seed2-20260906.service` re-audited
the completed boundary and then launched seed20260906 group00. The native TTT
stage passed the launcher's dual ownership checks and is live at the frozen
1750-update,batch12,pool0-online-augmentation settings. This is16/48 complete
with the seventeenth job running; no held-out correctness scoring has occurred.

Latest terminal at2026-09-05 18:20:13CDT: group05 passed its complete structural audit, bringing the study to6/48 completed group-seed jobs. All six arms used208 inference calls; inference ranged199.32–212.02s. Reset training took37.11–37.13s and memory47.90–48.03s. All four trained arms completed64 updates and changed22 tensors; reset cross-call gradients were zero and memory gradients positive from both starting checkpoints. Native TTT passed1750 updates in1190.09s with25 changed tensors. Group06 native launcher started automatically under the same controller. No query scoring has occurred;42 group-seed jobs remain required. Earlier progress entries below are historical.

Group03 update: native TTT completed1750 updates in1212.33s, changed25 tensors, and passed its separate audit with query scoring disabled. In the live six-arm comparison, post-TTT reset and memory each completed80 updates and changed22 tensors. Reset maximum cross-call memory gradient was0; memory minimum cross-call gradient was1.36229e-7. Minimum parameter gradients were0.00165260 and0.00251737 respectively. Memory inference is active. This is mechanism/execution evidence only; group03 is not yet terminal and no held-out scoring has occurred.

Progress at2026-09-05 15:53CDT: three of48 group-seed jobs are terminal and structurally audited (seed20260905, groups00–02); group03 native TTT is live under the same bounded controller. Group01 comparison wall1763.26s with272 calls/arm and48 updates/trained arm; group02 wall1460.78s with208 calls/arm and72 updates/trained arm. Each of their four trained arms changed22 parameter tensors and passed the required gradient checks. Their native1750-update stages took1220.67s and1188.70s. These are operational/learning results only; no query solution scoring has occurred and the remaining45 group-seed jobs are required.

First group completed2026-09-05 at14:16CDT and passed `STRUCTURAL_AUDIT.json` without query scoring. Six arms each used336 forward calls; four trained arms each completed80 updates and changed22 parameter tensors. Comparison wall2251.41s; native TTT1235.94s; total58.12minutes. Inference325.44–343.19s/arm; curriculum training47.71–48.49s reset and60.22–62.14s memory. Peak allocated12.18GB. This establishes execution validity only, not correctness or benefit.

The next15 group-seed jobs are dispatched under `arc-drm-memory-definitive-seed1-remainder-20260905.service`, with24-hour outer/controller bounds and unchanged5400/7200s per-stage bounds. They finish the first seed's16-group panel; the other two full seed batches remain required. No scoring before all48 jobs finish. First-group extrapolation suggests approximately40–47GPU-hours total, varying with query count; no recipe or panel reduction has been made. Previous paragraphs below record preparation milestones and should not be read as current launch status.

First native stage is now complete and independently audited: all1750 updates,25 changed checkpoint tensors,1235.94s wall, EMA checkpoint SHA`e305ae4f6ba328da4bc91976144ea0f53420fa889a3397d362997fe5a6b90153`. No query scoring occurred. The first six-arm group comparison has launched under `arc-drm-memory-definitive-first-comparison-20260905.service`, with a4-hour outer bound and7200s worker bound. Execution scripts are hash-pinned. Remaining47 jobs are not yet dispatched; the first full group must pass numerical and structural validation first. Native-stage extrapolation alone is approximately16.5hours for48 group-seed jobs, not a complete-study estimate.

Pretrained-start numerical validation has now passed in that live first comparison. Both reset and memory completed80 updates over all10 demonstrations and changed22 parameter tensors. Reset minimum loss/gradient were0.003159/0.010430 with all cross-call memory gradients zero; memory minimum loss/gradient were0.003386/0.040687 with minimum cross-call memory gradient2.5445e-5. Frozen-base and reset generation are finished; memory inference and the three post-TTT arms remain in progress/pending. These are learning/operational checks, not correctness results. The entire six-arm group still requires its terminal structural audit before expansion.

Native first-stage update: `arc-drm-memory-definitive-native-first-20260905.service` is launched with5400s bound. Output `native_seed20260905_group00` under the panel root. It builds separate pool0 training and AIRV128 prompt-only data, then runs the native full1750-update TTT stage without evaluation/scoring. Startup confirmed source_step1600000, fresh_step0,target_steps1750,batch12,EMA0.999,optimizer Adam-Atan2/native CUDA; first loss0.093394. The measured first-group cost and saved EMA checkpoint must be independently audited before full dispatch or reuse. No change has been made to the frozen panel or recipe.

The six-arm generation worker `scripts/drm_memory_definitive_group.py` is now drafted and statically tested but not yet launched. It accepts hash-gated runtime/data and exact base/TTT checkpoints from a job manifest, pairs the three seed values across treatments, rotates arm ordering, retains real-learning checks, and uses AIRV128/batch32. It does not receive a solution path or score queries. Support construction is AST-identical to the validated all-demonstration builder. Full orchestration and pretrained-start numerical preflight remain pending native-stage timing/checkpoint validation.

The separate CPU native-stage auditor checks actual1750 fresh optimizer updates, batch12,LR6e-5,warmup250,Adam-Atan2,EMA0.999, online augmentation settings, runtime/source hashes and finite changed checkpoint tensors. It refuses incomplete stages. The paired-statistics module is implemented with20,000 deterministic group-bootstrap draws; four synthetic tests check ties, effect scaling, intact group resampling and invalid group partitions. Intervals are conditional on the three chosen seeds; per-seed effects are reported separately. No study solution file has been opened for these preparations.

The full sequential controller and terminal scorer are drafted. The controller defaults to one group-seed job for numerical validation, refuses partial-root reuse, pins script hashes, independently audits native weights and six-arm generation, and limits native/group stages to5400/7200seconds respectively. Full dispatch is still gated on the first native checkpoint and six-arm validation. The terminal scorer requires the global completion marker and independently verifies all48 group-seed results before opening solutions; it reports the preregistered primary contrast separately from exploratory secondary comparisons and attributes ordinary-TTT cost to post-TTT scenarios without duplicating it in actual study cost. Neither component has run the full study yet.

## What the previous study actually tested

The previous frozen arm was not pretrained-only DRM. It loaded per-group `adapt/step_1750` checkpoints after ordinary group-of-three TTT. Reset/memory arms then received a short additional StableMax curriculum over the group's demonstrations. That is additional TTT, not global pretraining. Its small-panel top2 gain failed to confirm, but that did not establish equivalence or reject the mechanism generally.

## Frozen panel and analysis

Panel root: `/media/jcole75/8T/arc2026-runs/drm_memory_definitive48_seed3_20260905`.

- 48 tasks /63 queries,16 fixed groups of three, selected by salted task-ID hash from local ARC2 evaluation challenges, without query solutions.
- Excludes all30 historical comparison tasks, including previous memory dev6/confirm12, plus exact demonstration input/output pair reuse with excluded tasks.
- Three paired seeds20260905/20260906/20260907. Seeds are repeated measurements, not144 independent tasks.
- Panel content digest `8b30d02468d9a62a88eb1f4956419e24c8d82c7f4012de11e08d59bacdc105a2`.
- A subsequent visible-demo audit found zero overlaps against the old panel under joint D4 transforms and consistent color renaming (`VISIBLE_DEMO_OVERLAP_AUDIT.json`). Base pretraining provenance is not established. Do not call these globally unseen tasks.
- Primary contrast: ordinary TTT + memory curriculum versus ordinary TTT + reset curriculum.
- Report paired group-bootstrap95% intervals over16 groups, per-seed effects, per-task/query gains and losses, top1/top2 official points and exact solves. Report both matched-forward and measured-wall costs. Do not interpret failure to reject zero as equivalence.
- Deployment support requires a positive primary interval and no negative mean versus ordinary TTT alone. Otherwise report uncertainty or adverse evidence without further tuning on this panel.

## Six arms, two starting points

1. Pretrained checkpoint without adaptation.
2. Pretrained + reset curriculum.
3. Pretrained + persistent-memory curriculum.
4. Ordinary native TTT from pretrained.
5. The same ordinary-TTT checkpoint + reset curriculum.
6. The same ordinary-TTT checkpoint + persistent-memory curriculum.

All start from the same pinned W1280 step1600000 lineage. Within each seed/group, arms5/6 must load the exact same arm4 checkpoint, not independent retrainings. Reset/memory receive identical targets, corruption draws, optimizer settings, and calls; only cross-call memory differs. Rotate arm order across seeds/groups to reduce timing-order confounds.

Ordinary TTT should reproduce the selected local recipe: g3,batch12,pool0, online D4/color/translation,1750 updates,250 warmup steps, native Adam-Atan2/EMA0.999 and configured LR6e-5. Verify effective optimizer updates and support construction, not merely an epoch/cap setting. Do not silently substitute the earlier pool583 notebook configuration.

Use the validated StableMax continuation recipe as the initial locked memory treatment: every demonstration is a target with peer-only support,LR1e-5,32-call ordered MASK episodes,four-call gradient windows, eight updates per demonstration, reset at episode boundaries. The pretrained starting point must pass a representative loss/gradient/weight-change preflight; numerical success on already-adapted weights is not sufficient for this new start. This remains a categorical DRM adaptation of the paper, not a continuous-Gaussian architectural reproduction.

All six arms use standard16-call inference with AIRV128/evaluation batch32. No inference batching sweep is needed. Verify identical view sets and query coverage across arms. Solutions are read by a separate CPU scorer only after the frozen experiment's prediction phase completes; no per-panel tuning or early correctness inspection.

AIRV128 denotes128 requested augmentations plus the identity view, subject to the builder's symmetry deduplication. Group00 realizes129 views/query and645 query-view examples over its five queries. Frozen data hashes ensure the same realized view reservoir across all six arms within a group/seed.

## Implementation and execution gates

- Panel builder and label-independence regression test pass.
- Next: isolate native TTT runtime; verify its effective settings and checkpoint selection; build prompt-only data from frozen challenges.
- Run one bounded representative throughput/numerical preflight without scoring, covering native TTT and both curriculum controls from pretrained. Estimate the complete48-task/three-seed wall cost before dispatch and impose explicit per-job/global bounds.
- Check all local GPU owners/controllers and sustained quiescence before launch. Preserve external jobs and prior sealed artifacts. No remote GPU rental, GH200 use, or Kaggle mutation is authorized by this study.
- Resume only exact completed stage boundaries with hash checks; failed/partial generations are never silently scored as complete.
- Independently audit final predictions, learned weights, code/data/checkpoint hashes, costs and statistical conclusions. Keep this goal active until the full study is executed and audited, or a genuine external blocker is established.

Terminal sealing is prepared in `scripts/seal_drm_memory_definitive_study.py`. It refuses unfinished studies, live study workers and existing seal/partial-seal outputs; reruns the terminal scorer and requires exact report equality; snapshots source/protocol; rejects external symlinks; and writes `SHA256SUMS` plus `FINAL_SEAL.json`. Hash sealing detects subsequent modification and is not a filesystem immutable flag. Unit tests cover early completion/overwrite gates, symlink scope and checksum behavior. It has not been executed on the live study. After sealing, verify `sha256sum -c SHA256SUMS` from the study root before claiming archival completion.
