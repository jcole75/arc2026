# NVARC / Giotto encoder-reuse ensemble — 2026-09-12

Configured the existing private `jcole75/arc-2026-nvarc4b-giotto-item-fallback`
notebook with the exact three-file Giotto overlay accepted by the September 9
standalone eight-task smoke. The shared code dataset is unchanged; current
mounted sources were downloaded individually and their original hashes verified
before packaging. Deployment details are in
`eval_out/nvarc_giotto_encoder_reuse_20260912/`.

## Recipe

- NVARC Qwen3-4B step 93000, task-local LoRA, rank 64 / alpha 128,
  no embedding/lm_head adaptation, 4/2/1 augmentation passes (32/16/8 effective),
  `score_kgmon` with inference plus rescoring (`both`). Retain valid singleton
  second candidates. No adapter/model/checkpoint writes.
- Giotto full FT, one epoch, requested training batch 4 capped at 2 with
  accumulation 2, evaluation batch 8, four independent workers, 40 generation
  views × 2 beams, D4, eight color permutations, four demo reorders,
  one support pair, row traversal, score-first ranking, all candidates rescored.
  Encoder reuse is enabled with the existing scalar decoder scorer.
- Giotto targets synthetic single-query items with genuinely missing primary
  slots first. A subsequent phase may replace label-free invalid/query-copy
  candidates. Valid primary candidates remain in the submission, and rejected
  candidates remain until a valid replacement commits. Progressive merges are
  atomic.
- Hidden runs: 12-hour ensemble clock, 8.5-hour NVARC allocation with its
  10-minute safety margin, 3.5-hour reserved Giotto window, final 10-minute
  buffer. Earlier primary completion gives Giotto more time.
- Visible smoke: eight fixed evaluation tasks, one-hour NVARC allocation with
  three-minute safety margin, two-hour ensemble clock and three-minute final
  buffer. IDs are recorded in the builder and packaging receipt. No forced
  primary omissions are used to manufacture fallback work.

The Giotto batch cap is intentionally 2, matching the accepted standalone
smoke; the old ensemble explicitly allowed batch 4. Row-only TTT is retained:
the completed corrected-snake trial did not improve exact matches.

## Integration and validation

`create_nvarc_giotto_encoder_reuse_notebook.py` composes the existing item-exact
fallback generator with the frozen accepted overlay. It writes a guarded child
bootstrap into the isolated runtime. The child verifies the installed modules
before import and suppresses the redundant dataset copy into `/kaggle/working`,
so later imports and spawned workers use the repaired runtime. Giotto's child
also disables the unrelated Unsloth model patch; NVARC keeps its existing runtime.

The overlay deletes task checkpoints only after durable prediction snapshots.
All three live mounted source hashes matched their expected originals, and the
complete overlay installed successfully on a disposable copy. The NVARC AST
storage audit confirmed save/eval/logging strategies `no` and no explicit model
save calls.

Validation: 42 existing scorer, merge, storage, and secondary-notebook tests
passed; five new deployment tests passed. All generated code cells compile.
The new tests exercise visible versus hidden budgets, fixed augmentation counts,
actual child bootstrap behavior, suppression of the second copy, frozen payload
identity, and reproducible notebook generation.

This is an uploaded smoke configuration, not evidence of a new hidden score.
The prior standalone smoke's identical predictions and 17.1% shorter runtime
establish the scorer optimization only; the combined runtime must finish its
own smoke before competition submission.

## NVARC speed experiment checked during preparation

The later 32-to-16 training augmentation experiment was not promoted. Its
reported 1.284× wall ratio came with only four of five required results; the
stored gate explicitly rejected it. This deployment retains 32 effective
training augmentations. See
`nvarc93k_trainaug16_positive3_local3090_result_20260901.json`.

## Deployment receipt

Kaggle version **2** uploaded successfully. Fresh pullback verified all notebook
cell sources, private/offline metadata, the original pinned NVARC runtime, and
`NvidiaL4` / `nvidiaL4` (four L4 GPUs). Status after push: **RUNNING**.
No competition submission was created.

## Completed version-2 smoke audit

Functional acceptance **PASS**. Total logged wall time including notebook export
was 3,198.77 seconds (53m19s). NVARC scored 4.0/8 task points and 6/12 exact
queries. The ensemble scored 5.5/8 task points and 9/12 exact queries. Giotto
filled all four targeted second slots; every one of the 20 retained primary
slots was unchanged. All 24 smoke slots contain nonplaceholder grids. Final
output includes all 120 evaluation task IDs and 172 query rows; placeholders
outside the eight-task smoke are expected.

Four distinct encoder-reuse calls completed with eight encoder forwards each
for 88, 336, 512, and 528 likelihood components. No OOM fallback or runtime
error was found. Four cleanup receipts removed 1,591,025,547 bytes in total and
reported zero retained bytes. Reconstructing the merge from the saved phase
submission exactly reproduced the final submission.

A separate visible-budget check failed: the launch cell hard-coded a 12-hour
clock before the visible two-hour settings were loaded. The primary's own
one-hour cap worked, and this run finished under one hour. The local builder
now initializes the clock through `settings.persist_ensemble_clock()`; seven
focused tests pass, including actual startup and persisted-clock checks in
visible and hidden modes. Only launch cell 10 differs from completed version 2.
The correction has not been uploaded or rerun. Hidden mode remains 12 hours,
so this smoke-only discrepancy does not block submitting completed version 2.

Full evidence: `eval_out/nvarc_giotto_encoder_reuse_20260912/completed_run_audit.json`.

## Competition submission

User authorized submission after reviewing the smoke. Submitted completed
version **2** as competition entry **56196132** at 2026-09-13 01:10:57 UTC.
Kaggle independently lists the entry as **PENDING** with no score yet.
The local smoke-clock correction was not uploaded; the scored version is the
exact completed version audited above.
