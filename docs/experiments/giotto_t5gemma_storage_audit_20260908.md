# Historical Giotto and T5Gemma2 storage audit

The user asked whether the earlier standalone Giotto/LongT5 and T5Gemma2
1B competition submissions could have suffered the storage failure found
in standalone DRM. This audit does not launch or submit a new run.

## Giotto: exact 18.47 submission identified

Authenticated Kaggle submission history and the historical notebook page
both identify submission **53378112**, submitted June 5, 2026, as **18.47**:

- Description: `Notebook refact 1e COLP=8, DEMOR=4 CAND=* 40v 2b BATCH 4/2a | Version 6`.
- Script version: `324621978`.
- [Historical notebook](https://www.kaggle.com/code/jcole75/col-4-demor-3-cand-40v-2b-batch-4-2a-6e-6144-2s?scriptVersionId=324621978).
- The historical Input tab pins `jcole75/arc2026-solution-code` version **160**.
- Exact version 160 source files were downloaded individually into
  `eval_out/giotto_submission_audit_20260908/code_v160/`.

The user supplied this new, unexecuted fork:
`jcole75/fork-of-refact-1e-colp-8-demor-4-cand-40-55562e`.
Its API source SHA-256 is
`ad36ef13f3b854fbbf028878d62b5475cdf8f7934c44c0054c6087de65b6cb3f`,
matching the previously frozen Giotto reference used by the cascade builder.
The fork's draft editor showed zero saved versions and its session off.
The fork was not edited or run during this audit.

The recipe uses four task workers, full fine tuning (LoRA disabled), one
epoch, one support pair per prompt, context 4096, 40 generation views,
two beams, eight color permutations, and four demo reorderings.

## Storage conclusion

Normal completion already cleaned up both trainer checkpoint subdirectories
and each task's final model directory. This differs from the old DRM runner,
which retained artifacts for every successfully completed cohort.

There was nevertheless a failure-path leak in the exact historical source:

- `pipeline_orchestrator.py:5209` constructs a separate task reload path.
- At lines 5278-5285, training failure can raise before returning that path.
- The outer worker's cleanup at lines 5780-5784 only knows a successfully
  returned model path; the timeout fallback at lines 5691-5710 instead uses
  the base model. Partial task checkpoints can therefore remain.
- `training_worker.py:4683` enables periodic checkpointing from `SAVE_STEPS`;
  successful training removes its checkpoint subdirectories at line 5644.
- `distributed_executor.py:711` historically killed the immediate training
  process on timeout, without the process-group shutdown added in the recent
  ensemble repair.

Because this Giotto recipe uses full fine tuning, those failed-task leftovers
can be much larger than LoRA adapters. Repeated failures could exhaust disk.
No evidence recovered here establishes that this happened in the scored run.

## Exact historical visible-run evidence

The rendered version 6 notebook completed a **12-challenge / 18-query** test:

- Notebook runtime: **1938.6 seconds (32m 19s)**.
- Pipeline execution: **1878.5 seconds**.
- All 18 selected queries attempted; 36 candidate grids written.
- **12** trainer checkpoint cleanup messages (`checkpoint-32` or `checkpoint-96`).
- **12** task model directory cleanup messages.
- No matches for `ENOSPC`, `No space left`, `PytorchStreamWriter`,
  `Training failed`, or `Training timed out` in the rendered log.

This is the visible TEST_MODE run, not the separate scored hidden rerun.
Its successful cleanup cannot prove complete hidden coverage or exclude
failed-task disk accumulation on a different task set.

The user could not recover the scored run's elapsed time. It remains unknown;
the visible notebook's 32-minute runtime must not be substituted for it.

## Comparison with the original Giotto result

Giotto's [official repository](https://github.com/giotto-ai/giotto-arc-agi-model)
reports approximately 27% on the 2025 semi-private Kaggle evaluation. The
[technical report](https://arxiv.org/html/2603.06590v1) gives **27.08%**.

The user clarified that the 2025 and 2026 competitions use the same test set,
and that our solution was reconstructed from Giotto's writeup. Therefore,
the year difference does not explain the score gap. The original implementation
and our reconstruction are different: for example, our recovered 18.47 recipe
uses one epoch of full fine tuning, whereas the report describes per-task LoRA
adaptation. This audit has not established which implementation differences
account for the accuracy gap, or whether hidden task failures reduced coverage.

## T5Gemma2 1B

Authenticated submission history identifies three relevant entries:

| Version | Submission | Script version | Score | Description |
| --- | --- | --- | --- | --- |
| 3 | 54446373 | 333474562 | 8.33 | ch82; description says it ran too long, 12 hours |
| 4 | 54588710 | 334425995 | 8.75 | ch82, internal TTT/AIRV, SE1 |
| 5 | 54665528 | 334915028 | 10.42 | ch113, internal TTT 192, AIRV 30, SE1 |

The version 5 title says 193 TTT items, but the actual saved configuration
and setup log say **192**. Its exact historical Script tab renders the
executed notebook JSON, including `PRESERVE_FINETUNED_MODEL=false`,
`ARC_PARALLEL_PERSISTENT_LORA_TTT=1`, and
`ARC_PERSISTENT_LORA_INFERENCE=1`.

Persistent workers retain the base model in memory but still call the normal
training worker, which exports an adapter for the group. Therefore, persistent
LoRA does not itself prove that nothing was saved.

The grouped persistent LoRA implementation already had unconditional per-group
reload-directory cleanup in `finally` in repository commit **bdea41f** dated
July 6, before these submissions (`pipeline_orchestrator.py:8148`). This covers
both normal returns and caught training/inference errors. Its training session
also removes the prepared dataset directory in `finally`
(`distributed_executor.py:608`). The model configuration defaults to
`save_adapter_only=true`, and successful training removes trainer checkpoint
subdirectories. The notebook's base runtime uses symlinks where possible and
creates one writable starting-adapter copy, rather than duplicating the base
model for every task.

This is evidence against an unconditional per-task disk buildup in T5Gemma2.
The July 6 Git source is historical implementation evidence; it is not a
byte-for-byte verification of the exact code dataset mounted by every old
submission. Version 5's visible job was canceled during setup, so it cannot
demonstrate task cleanup at runtime. No hidden-run disk failure is established
for any of these three entries. Version 3's submission description provides
a reason to investigate deadline-limited coverage separately.

The audit did find a smaller failure-path gap in the persistent training
session: `dataset.save_to_disk(...)` and reload-directory setup occur before
the cleanup `try/finally`. If serialization raises after partially writing
its temporary directory, that directory can survive. This can worsen existing
disk pressure, although it does not imply that normal tasks steadily leak
adapters. A narrow local repair now includes serialization and setup in the
dataset cleanup scope without terminating an existing worker when a failure
occurs before dispatch. This change is local; no T5Gemma2 notebook or shared
Kaggle dataset was updated as part of this audit.

Validation: the executor suite passed **15 tests**, including two new failure
injection tests for partial serialization and argument setup. The persistent
LoRA suite passed **19 tests**; its separate optional-PEFT compatibility test
(`test_disable_incompatible_torchao_for_peft_patches_dispatcher`) could not run
successfully because this environment lacks `peft`. The combined attempt was
34 passed and that one dependency failure. No GPU experiment was launched.

## Evidence files

`eval_out/giotto_submission_audit_20260908/audit_receipt.json` records the
submission associations, observed visible-run evidence, and historical source
hashes. `submissions_2026.json` preserves the current authenticated submission
history. `user_fork/` preserves the supplied fork's source and metadata.
