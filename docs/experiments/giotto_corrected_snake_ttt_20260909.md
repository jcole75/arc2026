# Corrected snake TTT: paired local Hard10 experiment

Status: **complete and scored** on 2026-09-09. All 20 task/arm runs finished
in 2,622.10 seconds (43m42s). The host-side collector scored the frozen outputs;
a separate verification confirmed exact-grid counts, all step/exposure counts,
and the recorded prediction/protocol hashes.

## Question and frozen protocol

Does mixing corrected snake serialization into TTT help the current full-FT
Giotto approach? The prior snake serializer reversed cells but not the row
boundary markers; those earlier negative snake results do not test the repaired
encoding. Existing upstream compatibility tests pass, and the new panel builder
also verifies decoding of every generated snake training target.

Use the previously recorded Hard10 development panel:
`task_11`, `task_20`, `task_21`, `task_24`, `task_34`, `task_37`, `task_40`,
`task_82`, `task_87`, `task_94`. Each has four support examples and one query.
No task selection changes depend on this run's answers.

| Setting | Both arms |
| --- | --- |
| Starting model | Official Giotto checkpoint, fresh restoration for every task/arm |
| Adaptation | Full FT, AdamW, LR 8e-4, no weight decay, linear decay/no warmup |
| Updates | Exactly 128 optimizer updates per task/arm |
| Batch | Microbatch 2, accumulation 1, gradient norm limit 1 |
| Training arithmetic | FP32 weights and optimizer state, BF16 autocast, gradient checkpointing |
| Base augmentations | 128 per task: all D4, two color maps, two demo orders, support cap 1 |
| Exposure | Two visits to every base augmentation, 256 training examples |
| Seeds | 42; identical augmentation/sample order and initial RNG state in both arms |
| Inference | Row-by-row, four views × three beams, support cap 1 |
| Rescoring | Row-by-row D4, four-candidate cap, scalar decoder with encoder reuse |
| Checkpoints | None written; base weights retained on CPU and task weights restored in memory |

The **row** arm uses row-by-row on both visits. The **row_snake** arm uses row
once and corrected snake once for every base augmentation. Which visit uses
snake alternates by base-example index, so each epoch is balanced. This keeps
geometry/color/context samples and optimizer updates matched instead of
doubling the training budget when adding a traversal. Arm order is alternated
across tasks to reduce systematic timing bias.

TTT prompt strings already contain the empty-target EOS suffix and are
tokenized as single sequences, matching production training. Generation and
rescoring retain their existing pair-tokenization path. The model's shared
encoder/decoder input embeddings are repaired after loading while its distinct
trained output head is preserved.

The runner reads challenge inputs and support pairs only. A separate scorer
opens solution labels only after validating the complete, fixed prediction set
and all step counts. No labels feed the optimizer, inference, or run control.

This is a matched single-seed full-FT pilot. It is not an exact rerun of the
earlier LoRA experiments and cannot establish hidden competition improvement.

## Artifacts

- [Frozen protocol](../../eval_out/giotto_corrected_snake_ttt_20260909/protocol.json)
- [Live training status](../../eval_out/giotto_corrected_snake_ttt_20260909/status.json)
- [Collector status](../../eval_out/giotto_corrected_snake_ttt_20260909/collector_state.json)
- Training log: `eval_out/giotto_corrected_snake_ttt_20260909.log`.
- Per-arm outputs and `predictions.jsonl` are saved as each arm finishes.
- On completion, the collector writes `scored_results.json` and `results.md`
  into `eval_out/giotto_corrected_snake_ttt_20260909/`.
- [Training runner](../../scripts/run_giotto_corrected_snake_ttt.py) and
  [separate scorer](../../scripts/score_giotto_snake_probe.py).

## Validation before launch

All ten tasks passed paired-example equivalence and corrected-snake target
decoding assertions. The three focused snake compatibility tests passed. Both
scripts compiled, and a host-scoring fixture checked gain/loss accounting and
rejection of unfinished runs before any solution file is opened. The first
live training arm showed finite losses and sustained GPU work.

## Completed results

| TTT arm | Top-1 | Top-2 | Mean pixel @2 | Training + inference |
| --- | ---: | ---: | ---: | ---: |
| Row-only | 8/10 | 8/10 | 98.05% | 21m54s |
| 50% row / 50% corrected snake | 8/10 | 8/10 | 89.83% | 21m39s |

Both arms solved the same eight tasks and missed `task_37` and `task_82`;
there were no exact-match gains or losses. Mixed TTT slightly improved
`task_37` pixel accuracy (97.83% to 98.31%), but returned wrong-sized grids
for `task_82`, which receives zero under this shape-strict pixel metric. This
one failure accounts for nearly all of the aggregate pixel regression.

Every arm completed exactly 128 optimizer updates. Every mixed arm saw
128 snake and 128 row examples, and every row-only arm saw 256 row examples.
Runtime was similar, so the experiment supplies no evidence to replace
row-only TTT in the current submission. This is a one-seed Hard10 pilot with
4×3 row generation; it does not rule out benefits from other snake mixtures,
more seeds, or a larger inference pool.

[Full scored results](../../eval_out/giotto_corrected_snake_ttt_20260909/scored_results.json)
and [compact results](../../eval_out/giotto_corrected_snake_ttt_20260909/results.md).
