# Giotto encoder reuse: eight-task Kaggle smoke

Kaggle **version 3** of
[`jcole75/fork-of-refact-1e-colp-8-demor-4-cand-40-55562e`](https://www.kaggle.com/code/jcole75/fork-of-refact-1e-colp-8-demor-4-cand-40-55562e)
was successfully pushed on 2026-09-09 and subsequently completed. The downloaded
smoke passed storage, coverage, runtime-payload, and prediction comparisons.
No competition entry was submitted in this step.

## Change

Encoder reuse is enabled through `GIOTTO_SCORING_ENCODER_REUSE=true` in the
launch cell. The decoder still scores one target at a time. Exact tokenized
encoder inputs, including masks, define the reuse groups. Only one group's
hidden state occupies accelerator memory at a time; all state expires at the
end of the scoring call. A CUDA OOM discards the failed cache call and retries
the complete scalar scorer after releasing the exception traceback.

The notebook generator transplants only the new helper and the existing
scorer's opt-in dispatch branch into the hash-verified published `giotto.py`.
It verifies that the underlying scalar/batched implementation is unchanged.
All other published functions, including serializers, remain intact. The
shared code dataset was reused; the versioned notebook contains the complete
scorer overlay, installed before imports and restored after the second dataset
copy. This follows the existing storage-bootstrap path.

Only notebook cell 4 changed from freshly pulled V2. Its two storage payloads
are byte-identical to V2. Training, generation, ranking, task selection,
cleanup, Docker image, four dataset attachments, and private/offline settings
were preserved. Remote pullback matched the prepared source and verified
`NvidiaL4` / `nvidiaL4`.

- Visible: eight tasks, seed 42, expected 13 query rows; one-hour application
  budget and three-minute final buffer.
- Hidden branch: test mode disabled, all tasks, original 12-hour application
  budget and ten-minute final buffer. This branch was inspected locally, not
  submitted for competition scoring.
- Packaged `giotto.py` SHA-256:
  `2e567d5541964cb2f468b78a6f8c9cc873c7da50af6be85644390bcb432513ac`.

## Validation before push

- 102 scorer/submission tests passed, including encoder reuse, exact score
  agreement after changing weights, variable target lengths, equivalent
  tokenized prompts, OOM fallback, and rejection of training mode/batching.
- 23 storage/bootstrap/distributed-executor tests passed.
- The exact notebook payload was imported and run on the RTX 3090 against all
  three frozen generated-candidate pools from the preceding experiment. All
  candidate dictionaries, component scores, summed scores, and rankings matched
  the scalar baseline exactly.
- Overlay installation, idempotence, restoration after a second copy, and
  rejection of unexpected source before any replacement all passed against
  the downloaded published modules.

## Acceptance after completion

Compare against V2's eight-task smoke: 1,723.12 seconds (28m43s), all 13 query
rows saved, visible score 13/13, and all 13 task cleanups successful. Require:

1. Runtime logs show the expected three overlay hashes and encoder-reuse
   completion records for the processed items. Inspect component counts,
   encoder-call counts, elapsed scoring time, and any scalar OOM fallback.
2. Every selected query survives in progressive snapshots and the final
   submission, with successful cleanup and no retained task artifacts.
3. Compare final selected predictions and visible coverage with V2. A visible
   score is separate from hidden competition performance.
4. Compare end-to-end elapsed time, allowing for Kaggle runtime noise. Local
   scoring speedups do not imply an equal full-pipeline speedup.

The preceding storage inspector lives at
`eval_out/giotto_fork_fix_20260908/inspect_v2_smoke8.py`; for this smoke its
expected overlay map must also include the above `giotto.py` hash. Keep V2's
historical inspector/receipts intact when performing the new audit.

## Artifacts

- [Deployment receipt](../../eval_out/giotto_encoder_reuse_smoke8_20260909/deployment_receipt.json)
- [Packaged GPU parity](../../eval_out/giotto_encoder_reuse_smoke8_20260909/gpu_parity.json)
- [Packaging validation](../../eval_out/giotto_encoder_reuse_smoke8_20260909/packaging_validation.json)
- [Notebook](../../notebooks/arc2026-giotto-fork-encoder-reuse-kaggle.ipynb)
- [Generator](../../scripts/prepare_giotto_encoder_reuse_smoke.py)
- Original/pulled notebooks, metadata, push log, and test logs:
  `eval_out/giotto_encoder_reuse_smoke8_20260909/`.

## Completed smoke result

| Measurement | V2 scalar baseline | V3 encoder reuse |
| --- | ---: | ---: |
| Last kernel log timestamp | 1,723.12 s (28m43s) | 1,428.95 s (23m49s) |
| Visible top-1 / top-2 items | 13/13 | 13/13 |
| Complete processed query rows | 13 | 13 |
| Successful task cleanups | 13 | 13 |

Total runtime fell by **294.17 seconds (4m54s), or 17.07%**; the measured
end-to-end speedup was 1.206×. All 13 processed submission rows, including both
attempts, were exactly equal to V2. All 120 challenge IDs and 172 visible test
rows were present in the final submission.

Runtime logs contain 13 distinct encoder-reuse completion records, each with
eight encoder calls, for 32–552 likelihood components per query. There were
zero encoder-cache OOM fallbacks. Cleanup removed 5,160,185,645 bytes, with
zero retained bytes and no durable-snapshot or processing failures.

The audit uses the full downloaded kernel stream, which includes child-worker
logs. The parent-only session console omits candidate/task-start records and
therefore cannot independently satisfy the query-count gate. The unchanged V2
inspector was loaded with the expected V3 scorer hash added to its map; every
acceptance check passed. This is a visible smoke comparison, not a hidden
competition score or a guarantee of the same speedup on hidden tasks.

Evidence: [smoke summary](../../eval_out/giotto_encoder_reuse_smoke8_20260909/smoke_summary.json)
and [full acceptance](../../eval_out/giotto_encoder_reuse_smoke8_20260909/smoke_acceptance.json).

## Previous scored baseline completed

The authenticated submission listing now reports submission **56110487**,
**kernel V2**, as COMPLETE with public score **16.67**. This entry contains the
storage/snapshot repairs but predates encoder reuse. The user reports that it
used the full runtime; the submission-list API does not expose hidden elapsed
time or task coverage, so neither is independently verified here.

Its configured budget and explicit deadline-stop path make unfinished work
plausible. COMPLETE means Kaggle accepted and scored its output, not that the
solver processed every hidden query. V3's 17.07% visible runtime reduction is
the next measured throughput change; that saving is not a hidden-coverage or
score guarantee. Evidence: `v2_scored_result.json` in the V3 audit directory.
