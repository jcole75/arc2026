# Giotto fork storage repair and 30.14 submission review

## Scored result

The authenticated Kaggle submission listing on 2026-09-08 matched submission
`56096951` to script version `348211396`, version 5 of
`jcole75/qwen93k-drm-w1280-safe-ensemble-4-2-grp3-cleanup`.
Its status is complete, public score is **30.14**, and its description records
**11h50m**, matching the user's reported duration. That duration is not an
independent measurement from hidden runtime logs.

The older 6/2 version 3 scored 25.83. Both the Qwen augmentation recipe and
storage handling changed, so the 4.31 point increase does not isolate cleanup.

## Exact fork repair

Target: `jcole75/fork-of-refact-1e-colp-8-demor-4-cand-40-55562e`.

Frozen source and metadata are in
`eval_out/giotto_fork_fix_20260908/original.ipynb` and
`eval_out/giotto_fork_fix_20260908/original_metadata.json`.

The repair generator changes only the final launch cell. Earlier cells,
including all recipe and timing settings, retain their original source:

- Full fine tuning, one epoch, requested batch 4 with accumulation 2. The later
  implementation audit confirmed that the Kaggle config caps the effective
  microbatch at 2; this notebook preserved that existing behavior.
- Four Giotto worker processes, 40 generation views, two beams, top two.
- Eight color permutations, four demonstration reorders, all D4 transforms.
- Visible validation: 12 tasks, seed 42, one hour with three minute buffer.
- Hidden rerun: all tasks, 12 hours with ten minute buffer.

The final cell installs hash-verified copies of `pipeline_orchestrator.py` and
`distributed_executor.py` before importing the pipeline. It wraps the existing
dataset copier so the second initialization copy also receives the repair
before workers can start. A stale interactive session with already imported
runtime modules is rejected. Original and exact repaired hashes are accepted;
unrecognized source files fail closed before either module is replaced.

`GIOTTO_CLEANUP_AFTER_PERSIST=true` enables cleanup of per-task model,
checkpoint, and prepared dataset paths only after a durable prediction snapshot
and training child shutdown. The executor also terminates the training process
group on failure/timeout, and removes partial prepared datasets on pre-dispatch
serialization/setup failure. The mounted shared dataset is not modified.

The original published runtime inputs were freshly downloaded and verified:

| File | Published SHA256 | Repaired SHA256 |
| --- | --- | --- |
| pipeline_orchestrator.py | 54447c621a1f11d5ec5a61ed0913d51074423f1f099dca9fcbc55c29b6160278 | ec89af147bb535d0272563a93993a0b7710d342db2605f05454fc1b63f9aae52 |
| distributed_executor.py | b0d1cc4f967daebff8af63b07bf0456defb442ae5231fcb660ef71a2b4647d5b | 8b1c12f98133ea4cd3e27a1c432272f73bd61ec3368abe88628556a9efc9506c |

## Local validation

- Giotto overlay/bootstrap plus distributed executor tests: **23 passed**.
- Giotto, submission scoring, ensemble packaging and preservation tests:
  **101 passed**.
- Repeated installation against fresh published runtime inputs passed.
- Recipe cell preservation, compilation, and relevant diff whitespace checks
  passed.

These checks validate storage behavior and packaging. They do not establish a
new hidden score or prove that storage caused the historical 18.47 Giotto score.

## Published state

Published **version 1** of the exact fork using the repository push wrapper.
The wrapper pulled and compared the remote notebook with the exported source,
and verified private visibility, internet disabled, `NvidiaL4` / `nvidiaL4`,
the original Docker image digest, and all four dataset attachments.
The fork's code input is dataset version 222, matching the freshly verified
overlay inputs; the wheelhouse is version 2, model and ARC JSON are version 1.

Remote executable source SHA256:
`0ea177f898f41dad6d67e417b1ebd3960c103f911eae1fa3959ea61fa7355f47`.
The follow-up authenticated kernel status was **RUNNING**. The existing
12-task visible validation has not yet completed, and no new competition entry
was submitted. Pulled artifacts are `published.ipynb` and
`published_metadata.json` in the audit directory.

### Completed smoke inspection

The subsequent status check returned **COMPLETE**. The final kernel log time
was 2,236.35 seconds (37m16s); the final visible report records model output for
all 12 selected challenges / 18 test items and scores 11/12 challenge points,
17/18 test items. This is visible smoke evidence, not a hidden score.

**The storage acceptance check failed. Do not submit version 1 as the repaired
baseline.** All 18 progress snapshots plus the run-completion snapshot failed
the new durable-write check. The guard expected a tuple return, whereas the
normal `make_submission()` returns a dictionary. It therefore rejected
successful sibling writes, left the running submission unchanged, and never
authorized task-model cleanup. The final writer subsequently produced a valid
submission, which explains successful completion despite the storage defect.
There was no visible `ENOSPC` marker in this bounded run.

Evidence: `eval_out/giotto_fork_fix_20260908/completed_smoke/inspection_receipt.json`
and `session_logs/arc_session_1788910994_console.log` beneath that directory.
The kernel stream duplicates these error messages; there were 19 distinct
checks, not 38 independent failures.

The immediate next version should correct only this writer-return contract and
repeat the 12-task smoke, requiring successful progressive snapshots and
per-task cleanup. Keep batch, recipe, and performance changes separate.

The return-contract correction is now implemented locally. The real standard
writer passes atomic snapshot publication; missing files, changed payloads,
and truncated JSON remain rejected. Validation in the repository virtualenv:
**99 Giotto/submission-scoring tests plus eight overlay/bootstrap tests passed**.
The standalone notebook was regenerated with the repository repair script.
Only launch cell 4 changes from published V1; recipe cells are identical and
embedded runtime payloads match the corrected local modules. The executor
payload remains unchanged. No new Kaggle version or smoke was launched, and
no competition entry was submitted during this completed-smoke review.

### Version 2: eight-task smoke passed and competition submission accepted

The user authorized submission and requested a smaller eight-task smoke.
Version 2 was published to the exact same fork, preserving the model recipe,
four inputs, original Docker digest, private/offline settings, and L4x4. The
visible task count changed from 12 to 8; the hidden branch still disables test
mode and processes all challenges with the original 12h/10m timing.

Remote pullback matched the prepared notebook. The actual runtime loaded the
corrected pipeline hash
`f96247dad062493bc5e7fa84bda17442caf101826b3ffed6b9c41717d48a91ed` and unchanged
executor hash. Kaggle completed the smoke; the last log timestamp was
**1,723.12 seconds (28m43s)**. The visible report scored **8/8 challenges and
13/13 test items**. All 13 processed rows survived in the final submission,
which also contained all 120 visible challenge IDs and 172 total test rows.

All 13 task cleanups succeeded, removing **5,160,185,649 bytes** with zero
retained bytes. There were no snapshot-verification or storage failures.
Twelve progress snapshots covered 13 queries because one update safely
published two completed items together; the run-completion snapshot also
succeeded. The audit inspector was corrected to check per-query snapshot
coverage rather than incorrectly demand one write per query; individual and
coalesced snapshot fixtures pass, and the old failed verifier fixture remains
rejected. Full acceptance result: **PASS**.

Competition submission **56110487** was accepted for **kernel version 2** at
2026-09-09 01:20:10 UTC. A fresh submission listing confirmed **PENDING**, with
no public score yet. Description: “Giotto fullFT e1 40x2 V2: durable snapshots
and task cleanup; smoke8 passed”. This is the submitted cleanup baseline;
batch-cap, encoder-reuse, attention, and snake changes were not added to it.

Evidence is under `eval_out/giotto_fork_fix_20260908/v2_smoke8/`: remote source,
downloaded output, `smoke_acceptance.json`, `smoke_summary.json`,
`deployment_receipt.json`, and `competition_submission_receipt.json`.

## Runtime recommendation

Keep the 30.14 primary as the reference recipe. Avoid changing deterministic
Flash attention or DRM AIRV based solely on this result. For a timing-only
experiment, a five minute final buffer is a more cautious first test than one
minute: nine additional minutes would add only about 1.27 percent to a 710 minute
run, and hidden-run shutdown latency has not been measured here.

The repaired standalone Giotto fork provides a useful diagnostic submission
before changing its training recipe or attributing the historical score gap to
disk exhaustion. Keep its ten minute hidden buffer for that comparison.
Afterward, a cascade should preserve the exact V5 Qwen primary (train/inference/
rescore augmentation 4/2/1); the existing older Giotto cascade uses 4/2/2 and
should not be mistaken for the same primary. Preserve Qwen's accepted candidate
slots when adding fallback predictions.

Historical standalone Qwen submission `55175742`, script version `339599002`,
also scored 30.14. Equal rounded totals do not reveal which tasks each system
solved and do not prove that DRM contributed no answers to the new result.
