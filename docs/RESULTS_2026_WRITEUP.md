# ARC Prize 2026 Results Writeup Notes

This document collects results that are useful for competition writeups and
system comparisons. Scores below are local validation results, not official
leaderboard scores.

## Latest Model Comparison

On 2026-04-26, a completed sweep compared NVARC Qwen, ARChitects, and a
combined candidate ensemble.

Source artifacts:

- Report JSON: `test_reports/nvarc_architects_model_compare_report_20260425_055607.json`
- Report HTML: `test_reports/nvarc_architects_model_compare_report_20260425_055607.html`
- Qwen run log: `run_logs/run_20260425_055619_c33c21c6.json`
- ARChitects run log: `run_logs/run_20260425_101059_e3ff4fa1.json`
- Ensemble run log: `run_logs/run_20260425_145248_d9b5e27d.json`

Run shape:

- Dataset slice: 29 ARC 1.5 hard split task keys.
- Models:
  - `nvarc_qwen3_4b`: `/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139`
  - `architects_2025`: `/media/jcole75/Acer/arc2026-models/architects/wb55l_nemomini_fulleval`
- Command:

```bash
make grid-nvarc-architects-compare \
  MAX=3 \
  REPEAT=1 \
  VARIANTS=qwen,architects,ensemble \
  NVARC_TRAIN_AUGS=8 \
  NVARC_EVAL_AUGS=2 \
  ARCHITECTS_TRAIN_AUGS=10 \
  ARCHITECTS_INFER_AUGS=1 \
  ARCHITECTS_MIN_PROB=0.13 \
  QWEN_MAX_SEQ_LENGTH=3072 \
  ARCHITECTS_MAX_SEQ_LENGTH=8192
```

The top-line `Top-1`, `Top-2`, and `Top-Max` percentages are over attempted
tasks in the loaded 29-task slice. The `Overall solved` columns report the same
counts as contributions against the 100-task local solution file.

| Variant | Run ID | Duration | Attempted | Top-1 | Top-2 | Top-Max | Pixel Top-2 | Overall solved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | `run_20260425_055619_c33c21c6` | 4h 14m 52s | 27/29 | 5/27, 18.5% | 7/27, 25.9% | 7/27, 25.9% | 80.4% | 5/100 top-1, 7/100 top-2 |
| ARChitects | `run_20260425_101059_e3ff4fa1` | 4h 41m 49s | 24/29 | 5/24, 20.8% | 5/24, 20.8% | 5/24, 20.8% | 81.4% | 5/100 top-1, 5/100 top-2 |
| Ensemble | `run_20260425_145248_d9b5e27d` | 8h 40m 53s | 29/29 | 6/29, 20.7% | 9/29, 31.0% | 12/29, 41.4% | 83.9% | 6/100 top-1, 9/100 top-2 |

Best row: the ensemble, with `top2_score=0.3103` over the attempted 29-task
slice and 9 top-2 solved tasks out of the 100-task local solution set.

## Solved Task Sets

Qwen top-2 solved:

```text
task_28, task_49, task_62, task_75, task_76, task_80, task_82
```

ARChitects top-2 solved:

```text
task_15, task_27, task_50, task_79, task_80
```

Ensemble top-2 solved:

```text
task_27, task_28, task_39, task_49, task_62, task_75, task_76, task_80, task_82
```

Ensemble top-max solved:

```text
task_15, task_27, task_28, task_39, task_49, task_50, task_62, task_75,
task_76, task_79, task_80, task_82
```

Unattempted tasks:

- Qwen: `task_31`, `task_32`
- ARChitects: `task_35`, `task_37`, `task_38`, `task_41`, `task_57`
- Ensemble: none

## Interpretation

The ensemble improved coverage from 27/29 for Qwen and 24/29 for ARChitects to
29/29 attempted tasks. It also improved top-2 solved count from Qwen's 7 and
ARChitects' 5 to 9, while the top-max set reached 12 tasks.

The current ensemble is a simple candidate-pool vote, not a learned ensemble.
Each model contributes final decoded candidate grids, exact duplicate grids get
more votes, and the submission writer keeps the two highest-vote unique grids.
There is no model weighting or confidence calibration. When vote counts tie,
the current ordering tends to preserve the earlier model's candidates first.

The ARChitects entry in this sweep is the public 2025 single-task TTT notebook
adaptation of the ARChitects ARC24 autoregressive approach. It uses the
NeMo/Minitron-derived `wb55l_nemomini_fulleval` model. It should not be
described as the ARChitects final 2025 LLaDA submission.

## ARC 1.5 Hard TTT Task-Mode Experiments

On 2026-05-05, a set of NVARC Qwen test-time-training experiments was run on a
30-task slice from `data/arc-agi-1-5_eval_set_100_hard_challenges.json`, with
solutions from `data/arc-agi-1-5_eval_set_100_hard_solutions.json`. The model
was `/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139`.

Detailed log and hypotheses:
`artifacts/arc15_hard_eval_set_100_hard_nvarc_qwen_experiments/results.md`.

The experiment tested whether TTT puts the model into a task-conditioned mode:
after adapting on the train pairs, can the model solve the test input with much
less prompt context, or even with only the test board?

| Run | TTT prompt | Inference prompt | Score | Decoded | Runtime |
| --- | --- | --- | ---: | ---: | ---: |
| Baseline | normal leave-one-out support pairs | full train pairs + test input | 24/30 | 29/30 | 11088s |
| Normal TTT + query-only inference | normal leave-one-out support pairs | test input only | 20/30 | 23/30 | 9017s |
| Query-only TTT + query-only inference | query only | query only | 19/30 | 24/30 | 5098s |
| Normal TTT + 1 support inference | normal leave-one-out support pairs | 1 support pair + test input | 24/30 | 30/30 | 10410s |
| Normal TTT + 2 support inference | normal leave-one-out support pairs | 2 support pairs + test input | 25/30 | 29/30 | 11072s |
| Support-dropout TTT + query-only inference | stochastic support dropout | query only | 20/30 | 23/30 | 8137s |
| No TTT + full prompt | none | full train pairs + test input | 3/30 | 5/30 | 1138s |
| No TTT + query-only prompt | none | query only | 0/30 | 3/30 | 877s |
| TTT with 1 support + 1 support inference | 1 support pair | 1 support pair + test input | 23/30 | 29/30 | 8552s |
| TTT with 2 supports + 2 support inference | 2 support pairs | 2 support pairs + test input | 23/30 | 28/30 | 10112s |
| Query-only TTT/inference, train augmentations 2 | query only | query only | 18/30 | 22/30 | 4098s |
| Query-only TTT/inference, train augmentations 8 | query only | query only | 20/30 | 25/30 | 7588s |
| Normal TTT + query-only inference, deeper search | normal leave-one-out support pairs | query only, `dfs_min_prob=0.1` | 21/30 | 27/30 | 10590s |

Interpretation:

- The no-TTT controls make the task-mode signal strong. The base model solved
  3/30 with full context and 0/30 with query-only prompts, while normal TTT
  followed by query-only inference solved 20/30.
- TTT appears to move substantial task information into the adapted weights.
  The inference support context still helps, but it is not the only source of
  task information after adaptation.
- The best accuracy point in this slice was normal TTT followed by two support
  pairs at inference: 25/30. One support pair matched the full-context baseline
  at 24/30. This suggests that after TTT, inference context may be best used as
  a small anchor rather than as the full source of the rule.
- Reducing the TTT prompt itself to 1 or 2 support pairs hurt, dropping both
  matching TTT/inference runs to 23/30. TTT context and inference context appear
  to play different roles: rich TTT prompts help create the task-conditioned
  adapter state, while inference can often use less context after that state is
  created.
- Query-only TTT improved with more augmented rows: 18/30 at train
  augmentations 2, 19/30 at augmentations 4, and 20/30 at augmentations 8. It is
  faster than normal TTT, but it has not yet beaten normal TTT on this slice.
- Deeper query-only inference search after normal TTT recovered one extra task
  versus the original query-only inference run, improving from 20/30 to 21/30,
  but it was substantially slower.

The practical next experiment is reduced-context TTT with support-subset
coverage. The prefix-support reduced-context runs were faster but lost accuracy;
enumerating or sampling support choices should test whether reduced-context TTT
is intrinsically weaker or whether the support selection policy was too narrow.

## Qwen 3.5 Multimodal LoRA Benchmark

On 2026-04-26, a Qwen 3.5 multimodal LoRA benchmark path was added for the
local NVARC training data. Each ARC task is rendered as a two-row image: train
inputs and the test input are in the first row, train outputs are in the second
row, and the test output slot is shown as an explicit blank/missing slot rather
than a target grid.

Source artifacts:

- Renderer: `src/modules/arc_multimodal.py`
- Benchmark script: `scripts/benchmark_qwen35_multimodal_lora_training.py`
- Model path: `/media/jcole75/Acer/arc2026-models/qwen/qwen3.5-4b`
- Dataset: `data/pretraining/nvarc_augmented_codet5/nvarc_training.jsonl.gz`

The benchmark used the fast Qwen 3.5 environment at
`/media/jcole75/Acer/arc2026-envs/qwen35-fast`, 4-bit loading, Unsloth LoRA,
`r=16`, `alpha=32`, `672x384` task images, and the local RTX 3090.

| Run | Prompt mode | Max length | Batch | Grad accum | Samples used | Step s | Tokens/s | Peak VRAM MiB | Artifact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen35_multimodal_image_text_3072` | image + text | 3072 | 1 | 2 | 40/64 | 1.387 | 1222.0 | 13460 | `benchmark_results/qwen35_multimodal_lora_benchmark_20260426_161923.json` |
| `qwen35_multimodal_image_only_2048` | image only | 2048 | 1 | 2 | 64/64 | 0.538 | 927.5 | 6851 | `benchmark_results/qwen35_multimodal_lora_benchmark_20260426_162025.json` |
| `qwen35_multimodal_image_only_bs2_ga2` | image only | 2048 | 2 | 2 | 64/64 | 0.799 | 1036.1 | 7091 | `benchmark_results/qwen35_multimodal_lora_benchmark_20260426_162120.json` |
| `qwen35_multimodal_image_only_bs4_ga1` | image only | 2048 | 4 | 1 | 64/64 | 5.829 | 338.0 | 17553 | `benchmark_results/qwen35_multimodal_lora_benchmark_20260426_162339.json` |

Interpretation: image-only at batch size 2 and gradient accumulation 2 is the
best current visual-only throughput point. Batch size 4 fits in memory but is
much slower, likely from the heavier multimodal activation footprint and padding
effects. Image + text gives the highest measured tokens/s, but with
`max_length=3072` it only kept 40 of the 64 sampled rows; it should be treated
as a higher-context, lower-coverage configuration unless the sequence length is
raised or the text prompt is compressed.

### 100-Step Loss Comparison

A longer 100-step comparison was run on 2026-04-26 using the speed-best settings
for each prompt mode. Summary artifact:
`benchmark_results/qwen35_loss_compare_20260426/summary.md`.

For the `672x384` task render, Qwen 3.5 produced `image_grid_thw=(1,24,42)`.
With merge size 2, this is 252 `<|image_pad|>` sequence tokens per image. The
image is also supplied separately as `pixel_values`; `max_length` only caps the
chat/text/image-placeholder sequence.

| Mode | Max length | Batch | Grad accum | Samples used | Step s | Tokens/s | Peak VRAM MiB | First-10 loss | Last-10 loss | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text only | 2048 | 1 | 2 | 47/128 | 0.982 | 1227.4 | 10087 | 0.4729 | 0.1754 | 0.0276 |
| Image + text | 3072 | 1 | 2 | 67/128 | 1.578 | 1193.9 | 13614 | 0.8394 | 0.2250 | 0.4316 |
| Image only | 1000 | 2 | 2 | 123/128 | 1.078 | 926.1 | 9855 | 0.6900 | 0.4578 | 0.4315 |

The text-only run is still the strongest quick loss/speed point, but it keeps
the fewest rows at this sequence cap. Image-only at `max_length=1000` keeps
nearly the full sampled set and is viable for visual-only training, but it needs
more steps or a different schedule before matching text-conditioned loss.

### Held-Out Train/Eval Sample

A larger train/eval sample was run on 2026-04-26. This is not an official ARC
validation score; it is exact parsed target-grid match on held-out rows sampled
from `data/pretraining/nvarc_augmented_codet5/nvarc_training.jsonl.gz`.

Summary artifact:
`benchmark_results/qwen35_multimodal_train_eval_20260426/summary.md`.

| Mode | Max length | Train used | Eval generated | Parse OK | Exact grid | Step s | Tokens/s | Peak VRAM MiB | Last-10 loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text only | 2048 | 396/1024 | 15/32 | 12/15, 80.0% | 2/15, 13.3% | 1.063 | 1195.4 | 10308 | 0.3043 |
| Image only | 1000 | 995/1024 | 32/32 | 21/32, 65.6% | 0/32, 0.0% | 1.093 | 936.3 | 10122 | 0.5001 |
| Image + text | 3072 | 581/1024 | 20/32 | 15/20, 75.0% | 2/20, 10.0% | 1.721 | 1155.8 | 13778 | 0.1897 |

Text-only matched image + text on exact held-out count in this quick sample, but
it had the lowest coverage at `max_length=2048`. Image-only has much better row
coverage but did not solve held-out samples after 200 steps. Image + text loses
coverage at `max_length=3072`, but also produced two exact held-out target
grids. The next useful run is either image + text at `max_length=4096` or a
compressed-text prompt so the text channel keeps more rows without exhausting
context.

### Notebook-Format Re-run

The previous comparison was not fully fair because the legacy compact prompt
forced different row coverage by mode. A follow-up run on 2026-04-26 switched
to the NVARC notebook chat-turn format from
`external/nvarc_notebook/arc_loader.py`: each train input grid is a user turn,
each train output grid is an assistant turn, then the test input grid is the
final user turn. The normal Qwen tokenizer was used; the single-token-per-number
notebook tokenizer constraint was not used.

Summary artifact:
`benchmark_results/qwen35_notebook_format_train_eval_20260426/summary.md`.

At `max_length=10240`, all 1056 sampled rows fit for text-only, image-only, and
image + text. The longest full train sequence was 9708 tokens for text-only and
9976 tokens for image + text. The longest eval prompt was 8902 tokens for
text-only and 9170 tokens for image + text.

| Mode | Max length | Train used | Eval generated | Parse OK | Exact grid | Step s | Tokens/s | Peak VRAM MiB | Last-10 loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text only | 10240 | 1024/1024 | 32/32 | 31/32, 96.9% | 3/32, 9.4% | 1.763 | 1380.9 | 9391 | 0.3082 |
| Image only | 10240 | 1024/1024 | 8/32 | 2/8, 25.0% | 0/8, 0.0% | 0.477 | 975.7 | 4552 | 0.7715 |
| Image + text | 10240 | 1024/1024 | 8/32 | 6/8, 75.0% | 0/8, 0.0% | 2.271 | 1189.5 | 14029 | 0.2549 |

The visual-mode eval was capped to the first 8 held-out prompts and 256 new
tokens because short image-only fine-tunes often did not emit `<|im_end|>` and
could run to the generation cap. Training loss/speed still used all 1024
common-fit train rows. A harness bug found during the run was fixed by casting
Qwen image `pixel_values` to bfloat16 before the forward pass and adding
`<|im_end|>` as a generation stop token.

### Notebook-Format LR Grid

A short learning-rate screen was run on 2026-04-26 with generation eval disabled
so the sweep measured training loss and throughput rather than decoding speed.
The sweep used all 1024 common-fit train rows, `max_length=10240`, batch size 1,
gradient accumulation 2, and 100 micro-steps with 10 warmup steps.

Summary artifact:
`benchmark_results/qwen35_notebook_lr_grid_20260426/summary.md`.

| Mode | LR | Step s | Tokens/s | Peak VRAM MiB | First-10 loss | Last-10 loss | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text only | 5e-5 | 1.699 | 1390.1 | 9378 | 0.5330 | 0.4931 | 1.0435 |
| Text only | 1e-4 | 1.869 | 1263.6 | 9379 | 0.4890 | 0.5047 | 1.1304 |
| Text only | 2e-4 | 1.827 | 1292.9 | 9379 | 0.4647 | 0.5539 | 0.9793 |
| Text only | 4e-4 | 2.468 | 956.9 | 9379 | 0.4705 | 0.5848 | 1.3267 |
| Image only | 5e-5 | 0.638 | 734.4 | 4576 | 0.8324 | 0.8304 | 1.7953 |
| Image only | 1e-4 | 0.476 | 984.2 | 4577 | 0.8425 | 0.8274 | 1.8147 |
| Image only | 2e-4 | 0.494 | 947.4 | 4577 | 0.8132 | 0.8643 | 2.0329 |
| Image only | 4e-4 | 0.717 | 653.5 | 4577 | 0.9189 | 0.8841 | 2.0251 |
| Image + text | 5e-5 | 2.272 | 1157.6 | 9650 | 0.4955 | 0.4844 | 1.0703 |
| Image + text | 1e-4 | 1.961 | 1341.0 | 9650 | 0.4600 | 0.4677 | 0.9526 |
| Image + text | 2e-4 | 2.486 | 1057.7 | 9650 | 0.4516 | 0.5289 | 1.3595 |
| Image + text | 4e-4 | 2.751 | 955.8 | 9650 | 0.4616 | 0.6976 | 1.8521 |

By 100-step last-10 training loss, text-only was best at `5e-5`; image-only and
image + text were best at `1e-4`. The earlier `2e-4` baseline was not the best
short-run LR for any mode, and `4e-4` was clearly too high. If using one setting
for multimodal work, `1e-4` is the current best candidate.

### Clean Qwen3 4B vs Qwen3.5 4B

On 2026-04-27, a matched text-only notebook-format benchmark compared clean base
Qwen3 4B against clean base Qwen3.5 4B. This deliberately avoided the already
trained NVARC Qwen3 grid-token checkpoint at
`/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139`.

Summary artifact:
`benchmark_results/qwen3_vs_qwen35_text_20260427/summary.md`.

Settings: NVARC notebook-format text-only prompts, normal Qwen tokenizer,
Unsloth 4-bit LoRA, `r=16`, `alpha=32`, `lr=5e-5`, batch size 1, gradient
accumulation 2, `max_length=10240`, 200 micro-steps with 20 warmup steps, 1024
common-fit train rows, and full 32-row generation eval with `max_new_tokens=700`.

| Model | Train used | Eval generated | Parse OK | Exact grid | Step s | Tokens/s | Peak VRAM MiB | Last-10 loss | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean Qwen3 4B | 1024/1024 | 32/32 | 29/32, 90.6% | 3/32, 9.4% | 1.518 | 1619.2 | 6640 | 0.4198 | 1.2375 |
| Clean Qwen3.5 4B | 1024/1024 | 32/32 | 29/32, 90.6% | 3/32, 9.4% | 1.920 | 1267.7 | 9400 | 0.3093 | 0.2015 |

Both models solved the same three eval rows exactly:
`08ed6ac7_ef26cbf6`, `99b1bc43_00d62c1b`, and `88a62173_496994bd`. The first
matched signal is therefore accuracy-neutral for Qwen3.5: it reached lower
training loss, but no additional exact eval solves, while running about 21%
slower per step and using about 2.8 GiB more peak VRAM.

Follow-up environment note on 2026-04-27: FlashAttention 2 was fixed in the
Qwen3.5 fast environment by installing the official Dao-AILab
`flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl`
wheel. Direct CUDA smoke testing passed, and Unsloth startup no longer reports
the broken-FA2 fallback. The first longer compact-text suite was stopped because
it incorrectly included Gemma2. The corrected suite uses clean Qwen3 4B, clean
Qwen3.5 4B, regular T5Gemma `google/t5gemma-2b-2b-ul2-it`, T5Gemma 2
`google/t5gemma-2-4b-4b`, and Gemma4 `google/gemma-4-E4B-it`. The runner now
loads `.env`, validates the Hugging Face token without printing it, and waits if
the token is missing/invalid or lacks gated T5Gemma access.

The corrected long compact-text benchmark completed on 2026-04-27 after a power
resume. Summary artifact:
`benchmark_results/qwen_t5gemma_text_long_20260427/summary.md`.

The T5Gemma parse/exact rows below are postprocess-corrected on 2026-04-27
from the saved raw generations. The initial seq2seq eval cleaner failed to
strip T5Gemma `<bos>` tokens before parsing, which undercounted both T5Gemma
rows as zero parseable outputs.

Settings: compact NVARC text rows, local RTX 3090, 4-bit LoRA, `r=16`,
`alpha=32`, `lr=5e-5`, batch size 1, gradient accumulation 2, 512 micro-steps
with 32 warmup steps, 1024 train rows, 16 held-out eval rows, and
`eval_max_new_tokens=700`.

| Model/run | Context | Train used | Eval generated | Parse OK | Exact grid | Step s | Tokens/s | Peak VRAM MiB | Last-10 loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean Qwen3 4B | 10240 | 1024/1024 | 16/16 | 10/16 | 0/16 | 1.623 | 1656.8 | 9199 | 0.1443 |
| Clean Qwen3.5 4B | 10240 | 1024/1024 | 16/16 | 11/16 | 0/16 | 1.866 | 1358.6 | 13324 | 0.1210 |
| T5Gemma 2B-2B UL2 IT | 10240 | 1024/1024 | 16/16 | 5/16 | 1/16 | 1.858 | 1384.8 | 13770 | 0.3338 |
| Gemma4 E4B IT, Unsloth bnb | 6144 | 1010/1024 | 16/16 | 5/16 | 0/16 | 3.579 | 716.8 | 17579 | 0.2950 |
| T5Gemma2 4B-4B | 6144 train, 4096 eval | 1014/1024 | 15/16 | 6/15 | 1/15 | 5.246 | 476.9 | 13931 | 0.4202 |

Strict target-denominator pixel accuracy for the same eval outputs:

| Model/run | Same-shape outputs | Strict pixel matches | Strict pixel accuracy | Same-shape pixel accuracy |
| --- | ---: | ---: | ---: | ---: |
| Clean Qwen3 4B | 5/16 | 140/2881 | 4.86% | 60.61% |
| Clean Qwen3.5 4B | 6/16 | 242/2881 | 8.40% | 71.39% |
| T5Gemma 2B-2B UL2 IT | 4/16 | 100/2881 | 3.47% | 74.07% |
| Gemma4 E4B IT, Unsloth bnb | 5/16 | 122/2881 | 4.23% | 52.81% |
| T5Gemma2 4B-4B | 4/15 | 98/2621 | 3.74% | 74.24% |

Model-specific notes:

- `google/t5gemma-2-4b-4b` does not support FlashAttention 2 in the current
  Transformers model class. Switching to `sdpa` got training running, but the
  10240-token setting OOMed on the RTX 3090. A 6144-token train cap fit 1014 of
  1024 rows; eval also needed a 4096 input cap to avoid a generation-time
  tensor-size error on one held-out prompt.
- `google/gemma-4-E4B-it` is not supported by the current Unsloth loader. The
  successful Gemma4 row used `unsloth/gemma-4-E4B-it-unsloth-bnb-4bit`, the
  Unsloth-quantized variant. It needed `--attn-implementation sdpa`; FA2 failed
  on head dimension, and the 10240-token run still OOMed.
- On this diagnostic, clean Qwen3 4B remains the fastest local LoRA option.
  Clean Qwen3.5 4B had one more parseable eval output than Qwen3 but no extra
  exact solves. The T5Gemma rows produced one exact eval grid each after the
  postprocess fix, but their strict pixel accuracy was still below Qwen3 and
  Qwen3.5. Gemma4 and T5Gemma2 were also much slower under the constrained
  context settings that fit on the RTX 3090.

### Qwen3.5 vs T5Gemma Follow-Up Queue

The two best candidates from the corrected compact-text benchmark are Qwen3.5
4B and T5Gemma 2B-2B UL2 IT. Their 512-step training speed was effectively
tied:

| Model/run | Step s | Tokens/s | Peak VRAM MiB | Train rows fit | Eval signal |
| --- | ---: | ---: | ---: | ---: | --- |
| Clean Qwen3.5 4B | 1.866 | 1358.6 | 13324 | 1024/1024 | best strict pixel accuracy, 8.40%; 0/16 exact |
| T5Gemma 2B-2B UL2 IT | 1.858 | 1384.8 | 13770 | 1024/1024 | 1/16 exact after postprocess fix; 3.47% strict pixel |

T5Gemma 2B was only about 0.4% faster per step and about 1.9% higher
throughput, while using roughly 450 MiB more peak VRAM. In wall-clock terms,
they should be treated as the same speed class.

A follow-up run completed on 2026-04-28. Output root:
`benchmark_results/qwen35_t5gemma_5000_20260427_170956/`.

First, a T5Gemma 2B LR grid over `1e-5`, `3e-5`, `5e-5`, `1e-4`, and `2e-4`
selected `5e-5` by exact-grid count:

| T5Gemma 2B LR | Parse OK | Exact grid | Strict pixel | Step s | Tokens/s | Last-10 loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1e-5 | 5/16 | 1/16 | 5.41% | 2.057 | 1238.6 | 0.4556 |
| 3e-5 | 8/16 | 1/16 | 3.99% | 2.256 | 1154.7 | 0.3227 |
| 5e-5 | 8/16 | 2/16 | 2.78% | 2.172 | 1220.1 | 0.3159 |
| 1e-4 | 6/16 | 1/16 | 1.11% | 2.428 | 1083.2 | 0.3193 |
| 2e-4 | 14/16 | 1/16 | 0.17% | 2.484 | 1009.9 | 0.6450 |

Then 5000-train-row / 5000-micro-step compact-text follow-ups were run:

| Model/run | LR | Train used | Eval generated | Parse OK | Exact grid | Strict pixel | Step s | Tokens/s | Peak VRAM MiB | Last-10 loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean Qwen3.5 4B | 5e-5 | 5000/5000 | 32/32 | 23/32 | 4/32 | 21.89% | 1.912 | 1321.9 | 13328 | 0.2312 |
| T5Gemma 2B-2B UL2 IT | 5e-5 | 5000/5000 | 32/32 | 11/32 | 1/32 | 2.82% | 2.035 | 1239.7 | 13964 | 0.3691 |
| T5Gemma2 1B-1B | 5e-5 | 5000/5000 | 27/32 | 14/27 | 4/27 | 14.67% | 1.689 | 1501.2 | 9667 | 0.2157 |

The best overall row remains Qwen3.5 4B because it tied T5Gemma2 1B on exact
count while keeping full eval coverage and substantially better strict pixel
accuracy. T5Gemma2 1B is the fastest and lowest-memory row, but its eval
coverage was 27/32 because the 4096-token eval input cap skipped five prompts.
T5Gemma 2B did not improve with longer training despite winning one exact row in
the shorter corrected recheck.

Follow-up T5Gemma2 1B adapter eval: the 5000-step LoRA adapter was saved at
`benchmark_results/t5gemma2_1b_full_eval_5000_20260428_061207/adapter`. A full
32-row eval with `eval_max_input_length=10240` and `use_cache=True` failed on
the same T5Gemma2 generation mask/cache bug seen above 4096 tokens. Re-running
from the saved adapter with `use_cache=False` completed all 32 rows but changed
generation behavior and degraded the result. A hybrid eval then used cached
generation for prompts at or below 4096 tokens and no-cache generation only for
the five longer prompts:

| Eval mode | Eval generated | Parse OK | Exact grid | Strict pixel | Row errors | Artifact |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Cached, 4096 input cap | 27/32 | 14/27 | 4/27 | 14.67% | 0 | `qwen35_t5gemma_5000_20260427_170956/long_5000/seq2seq_text_lora_20260428_031617.json` |
| Full eval, no cache | 32/32 | 7/32 | 1/32 | 0.50% | 0 | `t5gemma2_1b_adapter_eval_full_20260428_085236/seq2seq_text_lora_20260428_090808.json` |
| Hybrid: cache <=4096, no-cache >4096 | 32/32 | 10/32 | 3/32 | 5.63% | 0 | `t5gemma2_1b_adapter_eval_hybrid_20260428_095325/seq2seq_text_lora_20260428_095356.json` |

The hybrid run is the fairest full-coverage T5Gemma2 1B score so far, but it
still loses one exact row compared with the 27-row cached-only subset. Qwen3.5
4B therefore remains the stronger 32-row result: 4/32 exact and 21.89% strict
pixel accuracy.

## TEMPO-ARC Qwen 3.5 0.8B Smoke Tests

On 2026-04-26, a lightweight TEMPO-style ARC loop was implemented and tested on
ARC-AGI-1 training tasks. This used `Qwen/Qwen3.5-0.8B`, the easy ARC-AGI-1
training slice with `max_grid_cells <= 80`, chat-template prompts, and an
explicit answer contract:

```text
<grid>
1 2 3
4 5 6
</grid>
```

The parser was updated to handle multiline grid outputs correctly; without an
explicit format contract, many generations were hard to parse or parsed only as
short partial grids.

Source artifacts:

- Implementation: `src/modules/tempo_arc.py`
- Runner: `scripts/run_tempo_arc_qwen35_smoke.py`
- Official reference clone: `external/TEMPO/`
- Relevant official TEMPO entry point:
  `external/TEMPO/examples/ppo_trainer/tempo/run_em_qwen3_14b_aime.sh`

The tested ARC loop is not full TEMPO PPO. It borrows the practical lesson from
TEMPO, but replaces the distributed PPO/EM stack with a much smaller ARC-specific
loop: build leave-one-out prompts from each task's labeled train pairs, generate
candidates, score candidates with exact/shaped ARC rewards, fit/rank with a
local hybrid critic, and optionally run a small weighted LoRA SFT update on
verifiable leave-one-out examples.

The official TEMPO path uses `verl.trainer.main_ppo_em`, vLLM rollouts,
`adv_estimator=em_token`, actor and critic workers, critic value-model updates,
token-level advantages, dynamic batching, `filter_groups`, iterative TTRL flags,
and PPO machinery such as old/new log-prob ratios and KL/reference behavior.
None of that was run here. These numbers should be described as a lightweight
TEMPO-style ARC experiment, not a reproduction of full TEMPO PPO.

| Run | Tasks | Test rollouts | Warmup / update | Top-1 exact | Top-2 exact | Top-1 shape OK | Mean top-k shaped reward | Artifact |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Baseline | 30 | 2 | no multi-task warmup, `r=16`, `alpha=32`, `lr=2e-5`, 4 steps | 1/30 | 1/30 | 15/30 | 0.413 | `benchmark_results/tempo_arc_qwen35_smoke/20260426_215112/summary.json` |
| Multi-task LOO warmup | 30 | 2 | 126 LOO examples from first 30 tasks, `r=8`, `alpha=16`, `lr=5e-5`, 80 steps | 2/30 | 2/30 | 14/30 | 0.389 | `benchmark_results/tempo_arc_qwen35_smoke/20260426_215433/summary.json` |
| Baseline | 100 | 1 | no multi-task warmup, `r=16`, `alpha=32`, `lr=2e-5`, 4 steps | 1/100 | 1/100 | 50/100 | 0.398 | `benchmark_results/tempo_arc_qwen35_smoke/20260426_220012/summary.json` |
| Multi-task LOO warmup | 100 | 1 | 400 LOO examples from first 100 tasks, `r=8`, `alpha=16`, `lr=5e-5`, 160 steps | 9/100 | 9/100 | 42/100 | 0.434 | `benchmark_results/tempo_arc_qwen35_smoke/20260426_220500/summary.json` |

Solved task sets:

- 30-task baseline: `44f52bb0_1`
- 30-task warmup: `25ff71a9_0`, `4c4377d9_0`
- 100-task baseline: `d4469b4b_1`
- 100-task warmup: `6d0aefbc_0`, `6fa7a44f_0`, `794b24be_1`,
  `7b7f7511_0`, `8be77c9e_0`, `a416b8f3_0`, `d10ecb37_0`,
  `d4469b4b_0`, `d4469b4b_1`

Interpretation: the 30-task two-rollout run was noisy: exact solved count rose
from 1 to 2, but the solved set changed and mean shaped reward fell. The
100-task greedy run was the stronger signal: multi-task leave-one-out warmup
improved exact solved count from 1/100 to 9/100 and mean shaped reward from
0.398 to 0.434. Shape-correct top-1 outputs fell from 50/100 to 42/100, so the
warmup improved some exact transformations while making output geometry less
stable on others.

The actionable result is that task-local verifiable labels matter. The safer ARC
version of the TEMPO idea is not to self-train only on unlabeled pseudo-labels;
it is to keep recalibrating a critic or LoRA update using labels that can be
verified, especially leave-one-out labels from the current task and nearby
NVARC/ARC training rows. The next experiment should run the same multi-task LOO
warmup against the local Qwen 3.5 model at
`/media/jcole75/Acer/arc2026-models/qwen/qwen3.5-4b` and the NVARC dataset at
`data/pretraining/nvarc_augmented_codet5/nvarc_training.jsonl.gz`, using the
existing Qwen 3.5 fast environment at
`/media/jcole75/Acer/arc2026-envs/qwen35-fast`.

### ARC2 NVARC Warmup Screen

On 2026-04-27, the TEMPO-ARC runner was extended for ARC-AGI-2 and NVARC
experiments: NVARC JSONL warmup, stage-specific SFT steps, W&B logging, adapter
checkpoints, and shaped-reward metrics in `summary.json`. Earlier trained-arm
rows from `benchmark_results/tempo_arc_qwen35_arc2_nvarc_50/` should be ignored;
the valid trained runs below use the fixed runner.

Settings: local Qwen 3.5 4B at
`/media/jcole75/Acer/arc2026-models/qwen/qwen3.5-4b`, 4-bit loading,
ARC-AGI-2 training tasks, first 50 tasks passing `max_grid_cells <= 120`,
one greedy rollout, chat-template prompts, and `<grid>...</grid>` answer
contract. `Top-1 / Top-2` is exact grid match. Row-wise pixel accuracy averages
target-row overlap accuracy and does not require the predicted grid to have the
correct size; missing rows/cells count wrong, while extra predicted rows/cells
do not add reward. Top-2 pixel accuracy is the same as Top-1 here because these
runs generated one unique greedy candidate.

| Arm | Warmup | Exact Top-1 / Top-2 | Row-wise pixel | Parse OK | Top-1 shape OK | Mean shaped reward | Artifact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline | none | 1/50 | 13.5% | 50/50 | 8/50 | 0.188 | `benchmark_results/tempo_arc_qwen35_arc2_nvarc_50/20260427_084410/summary.json` |
| LOO 80 | 190 leave-one-out examples, 80 SFT steps | 5/50 | 69.3% | 50/50 | 46/50 | 0.676 | `benchmark_results/tempo_arc_qwen35_arc2_nvarc_50_fixed/20260427_165724/summary.json` |
| NVARC 4096 / 160 | 1,634 converted NVARC examples, 160 SFT steps | 4/50 | 67.1% | 50/50 | 47/50 | 0.659 | `benchmark_results/tempo_arc_qwen35_arc2_nvarc_50_fixed/20260427_170417/summary.json` |

Solved task sets:

- Baseline: `239be575_0`
- LOO 80: `1fad071e_0`, `239be575_0`, `25ff71a9_0`, `25ff71a9_1`,
  `27a28665_0`
- NVARC 4096 / 160: `239be575_0`, `239be575_1`, `25ff71a9_0`,
  `25ff71a9_1`

Interpretation: both fixed trained arms improved exact solves and output shape
substantially over the baseline. LOO 80 is currently the best of this small
screen by exact count, while NVARC-only is close and solves one task that LOO
misses (`239be575_1`). The staged NVARC+LOO arm still needs a fresh-process
adapter-load path before it can be compared cleanly.

### Text Encoding Comparison

On 2026-04-27, a four-way text-only encoding comparison was run to separate
prompt format from digit-level decoding constraints:

- `notebook_qwen`: NVARC notebook chat-turn prompt with normal Qwen decoding.
- `notebook_single`: same prompt, but ARC digits are manually encoded one digit
  per Qwen token and generation is constrained to digit/newline/`<|im_end|>`.
- `legacy_qwen`: existing compact NVARC/ARC prompt-completion rows with normal
  Qwen decoding.
- `legacy_single`: compact legacy rows with digit-level encoding and constrained
  digit/space/dot/newline/`<|im_end|>` decoding.

Summary artifact:
`benchmark_results/qwen35_text_encoding_compare_20260427/summary.md`.

Important finding: the Qwen 3.5 tokenizer already encodes ARC digit strings one
digit per token in these prompts. The `*_qwen` and `*_single` variants therefore
had identical sequence lengths; the single-token variants primarily tested
constrained decoding, not a shorter encoding.

Follow-up tokenizer check on 2026-04-27: the actual normal `Qwen/Qwen3-4B`
tokenizer also uses one token per digit for ARC-style numeric strings. It
encodes `"49"` as `["4", "9"]`, `"2026"` as `["2", "0", "2", "6"]`, and
`"3.14"` as `["3", ".", "1", "4"]`, matching the local Qwen 3.5 4B tokenizer.
The tokenizer that behaves differently is the NVARC grid-token Qwen3 checkpoint:
it has `len(tokenizer)=16` and drops most ordinary text, for example `"input1"`
becomes just `["1"]`.

Settings: Qwen 3.5 4B, local RTX 3090, Unsloth 4-bit LoRA, `r=16`,
`alpha=32`, `lr=5e-5`, batch size 1, gradient accumulation 2, `max_length=10240`,
200 micro-steps with 20 warmup steps. All 1024 train rows fit for all variants.
Generated eval was capped to the first 8 held-out rows with `max_new_tokens=700`
because full 32-row long-context generation was too slow for this diagnostic.

| Variant | Format | Token mode | Train used | Eval generated | Parse OK | Exact grid | Step s | Tokens/s | Peak VRAM MiB | Last-10 loss |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `notebook_qwen` | notebook | qwen | 1024/1024 | 8/32 | 7/8, 87.5% | 0/8, 0.0% | 1.846 | 1318.6 | 9378 | 0.3080 |
| `notebook_single` | notebook | single | 1024/1024 | 8/32 | 7/8, 87.5% | 0/8, 0.0% | 1.975 | 1232.3 | 13503 | 0.3125 |
| `legacy_qwen` | legacy | qwen | 1024/1024 | 8/32 | 2/8, 25.0% | 0/8, 0.0% | 2.103 | 1191.8 | 13675 | 0.3138 |
| `legacy_single` | legacy | single | 1024/1024 | 8/32 | 3/8, 37.5% | 0/8, 0.0% | 2.114 | 1185.6 | 13675 | 0.3168 |

The notebook prompt format was clearly better for parseability on this quick
slice. Constrained single-token decoding did not improve notebook parse/exact
rate; it helped the legacy parse rate slightly, but not enough to make the
legacy compact format competitive.

## ARC-AGI-2 Dataset Shape Diagnostics

On 2026-05-05, a small set of ARC-AGI-2 data-shape diagnostics was generated
from the local challenge and solution JSON files:

- Pair-count script: `scripts/plot_arc_agi2_pair_counts.py`
- Board-size script: `scripts/plot_arc_agi2_board_dimensions.py`
- Color-change script: `scripts/analyze_arc_agi2_color_changes.py`
- Pair-count artifacts: `reports/arc_agi2_pair_counts/`
- Board-size artifacts: `reports/arc_agi2_board_dimensions/`
- Color-change artifacts: `reports/arc_agi2_color_changes/`

The reports use `data/arc-agi-2_training_challenges.json`,
`data/arc-agi-2_training_solutions.json`,
`data/arc-agi-2_evaluation_challenges.json`, and
`data/arc-agi-2_evaluation_solutions.json`.

### Pair Counts

ARC-AGI-2 training has 1000 tasks; the public evaluation split in this local
copy has 120 tasks. Training tasks are usually 3-shot, while evaluation tasks
more often have multiple test inputs.

| Split | Tasks | Train pairs per task | Test pairs per task | Total train pairs | Total test pairs |
| --- | ---: | --- | --- | ---: | ---: |
| Training | 1000 | 2:158, 3:575, 4:189, 5:49, 6:18, 7:8, 8:2, 10:1 | 1:931, 2:63, 3:5, 4:1 | 3232 | 1076 |
| Evaluation | 120 | 2:34, 3:62, 4:17, 5:6, 6:1 | 1:71, 2:46, 3:3 | 358 | 172 |

Interpretation: the evaluation split has fewer train examples in absolute
terms, but many more tasks with two test inputs. Evaluation therefore asks for
more test outputs per unit of task context than the training split does.

### Board Area Histograms

The board-dimension histograms include train inputs, train outputs, test
inputs, and test outputs. Test output sizes use the solution files. Area is
`height * width`.

| Split | Board role | Boards | Mean area | Median area | P90 area | Max area | Common peaks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Training | Train input | 3232 | 170.8 | 100 | 400 | 900 | 10x10, 3x3, 9x9, 16x16 |
| Training | Train output | 3232 | 136.9 | 95 | 324 | 900 | 10x10, 3x3, 9x9, 5x5 |
| Training | Test input | 1076 | 226.2 | 144 | 570 | 900 | 10x10, 3x3, 16x16, 9x9 |
| Training | Test output | 1076 | 191.2 | 100 | 494 | 900 | 10x10, 3x3, 16x16, 9x9 |
| Evaluation | Train input | 358 | 352.6 | 299 | 720 | 900 | 20x20, 30x30, 16x16, 10x10 |
| Evaluation | Train output | 358 | 278.2 | 225 | 625 | 900 | 10x10, 20x20, 16x16, 12x12 |
| Evaluation | Test input | 172 | 505.7 | 483 | 900 | 900 | 30x30, 20x20, 29x29, 26x26 |
| Evaluation | Test output | 172 | 416.9 | 380 | 900 | 900 | 30x30, 20x20, 16x16, 26x26 |

The histograms are strongly peaked at square board sizes, especially 3x3,
10x10, 16x16, 20x20, and 30x30. Outputs are usually smaller than inputs on
average, but test boards are larger than train boards, and the evaluation split
is much larger than the training split overall. Evaluation test inputs average
505.7 cells versus 352.6 for evaluation train inputs; training test inputs
average 226.2 cells versus 170.8 for training train inputs.

The task-level test-vs-train area comparison makes the same point:

| Split | Board kind | Mean test area grows | Same | Shrinks | Test above train area range | Within train range | Below train range | Mixed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | Input | 484, 48.4% | 419, 41.9% | 97, 9.7% | 318, 31.8% | 644, 64.4% | 24, 2.4% | 14, 1.4% |
| Training | Output | 485, 48.5% | 423, 42.3% | 92, 9.2% | 318, 31.8% | 647, 64.7% | 20, 2.0% | 15, 1.5% |
| Evaluation | Input | 74, 61.7% | 30, 25.0% | 16, 13.3% | 56, 46.7% | 50, 41.7% | 3, 2.5% | 11, 9.2% |
| Evaluation | Output | 85, 70.8% | 24, 20.0% | 11, 9.2% | 62, 51.7% | 43, 35.8% | 2, 1.7% | 13, 10.8% |

Interpretation: ARC-AGI-2 often tests size extrapolation. This is mild in the
training split, where most test boards still fall within the train area range,
but it is substantial in evaluation: 46.7% of evaluation tasks have test inputs
above the train-input area range, and 51.7% have test outputs above the
train-output area range. Shape and size generalization should therefore be
treated as a first-class failure mode, not just a formatting detail.

### Color Changes

The color-change analysis compares color sets in each test pair against the
task's train pairs. The default pair-level scope is the union of input and
output colors. It also computes a baseline by holding out one deterministic
random train pair per task with seed 0 and comparing that held-out train pair to
the remaining train pairs.

| Split | Comparison | Comparisons | Introduced | Removed | Both | Any change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Training | Test pair vs train pairs | 1076 | 357, 33.2% | 621, 57.7% | 337, 31.3% | 641, 59.6% |
| Training | Random train pair vs rest | 1000 | 434, 43.4% | 616, 61.6% | 413, 41.3% | 637, 63.7% |
| Evaluation | Test pair vs train pairs | 172 | 70, 40.7% | 121, 70.3% | 62, 36.0% | 129, 75.0% |
| Evaluation | Random train pair vs rest | 120 | 63, 52.5% | 91, 75.8% | 56, 46.7% | 98, 81.7% |

Input-only and output-only scopes show the same qualitative pattern. For
example, evaluation output colors changed in 77.9% of test-pair comparisons and
83.3% of random-train comparisons.

Interpretation: color-set differences are common, but they are not uniquely a
test-time phenomenon. A random train example is more likely than a test example
to introduce a color relative to the rest of the training examples. This
suggests that many ARC-AGI-2 tasks have sparse color coverage in individual
examples. A missing color in one pair usually means "this example did not use
all task colors," not necessarily that the transformation semantically removed
that color. Color novelty can still be a useful feature, but it needs a
within-task baseline; raw introduced/removed-color flags are weak difficulty
signals by themselves.

## Writeup Takeaways

- The NVARC Qwen path remains the stronger solo model on this hard slice by
  top-2 solved count.
- ARChitects contributes complementary candidates, especially visible in the
  ensemble top-max set.
- The simple majority-vote ensemble is useful but leaves obvious room for a
  better combiner: model-aware tie-breaking, calibrated confidence, or
  task-conditioned routing could recover some ARChitects-only solved tasks that
  appear in top-max but not top-2.
- The first TEMPO-style ARC experiment is promising only in the lightweight
  sense: leave-one-out supervised recalibration improved 100-task exact solves,
  but this is not a full TEMPO PPO reproduction.
- The fixed ARC2 TEMPO/NVARC screen shows useful transfer: LOO 80 reached 5/50
  and NVARC warmup reached 4/50 on the 50-task ARC2 diagnostic slice, versus
  1/50 for the baseline.
- For local NVARC LoRA training on the RTX 3090, clean Qwen3 4B remains the
  fastest of the clean 4B-class options tested. Qwen3.5 4B is close but slower.
  T5Gemma produced one exact eval grid in the corrected postprocess recheck, but
  lower strict pixel accuracy; Gemma4 E4B and T5Gemma2 4B-4B required
  constrained context and were much slower.
- The NVARC/ARChitects ensemble numbers are from a deliberately hard ARC 1.5
  diagnostic slice, while the TEMPO-ARC smoke tests are ARC-AGI-1 training
  diagnostics. Both are useful for relative comparison but should not be
  presented as official competition scores.
- The ARC 1.5 hard TTT task-mode experiments strongly suggest that NVARC Qwen
  TTT stores task information in the adapted weights: normal TTT plus query-only
  inference solved 20/30, while no-TTT query-only solved 0/30. The strongest
  point tested was normal TTT plus two inference support pairs at 25/30.
- Reducing inference context is more promising than naively reducing TTT
  context. One or two support pairs at inference worked well after full normal
  TTT, but matching 1-support/2-support TTT rows dropped to 23/30. Query-only
  TTT becomes competitive with more augmented rows, but has not yet surpassed
  normal TTT.
- ARC-AGI-2 evaluation tasks are larger and more size-extrapolative than the
  training split in this local copy: evaluation test inputs average 505.7 cells,
  and 46.7% of evaluation tasks have test inputs above the train-input area
  range.
- Color novelty/removal is frequent but not uniquely diagnostic of test-time
  shift. Random held-out train pairs show even higher color-change rates than
  test pairs, so color-set features should be normalized against within-task
  train-pair variability.
