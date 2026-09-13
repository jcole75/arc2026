# DiffusionGemma ARC SFT pilots, September 12

The base `google/diffusiongemma-26B-A4B-it` model was evaluated before training in the code-only OpenCode harness. On the frozen seed-1846 public-evaluation 15-task panel it completed all tasks in 185.8 seconds after serving startup at concurrency four, but scored 0/19 official-equivalent top-1 and top-2 queries. The separate baseline report is `docs/experiments/opencode_diffusiongemma_base_eval15_20260912.md`.

The GH200 training checks use the pinned official BF16 model, not full-weight fine-tuning: an 18.7-million-parameter rank-eight LoRA adapts text encoder/decoder attention and dense MLP linears. The model has 26B total and about 4B active parameters. One synthetic backward/optimizer step passed with a 51.7-GiB peak. On a real 875-token NVIDIA code prompt, a step took 6.0 seconds and peaked at 56.5 GiB. A 2,512-token lowercase-board code prompt took 7.1 seconds and peaked at 71.3 GiB. The original long spaced-digit version ran out of memory.

The training container is `arc/diffusiongemma-train:20260912`, image ID `sha256:6fc83c51e57bfad9797364db7ca1cd3e0dcb1880abb638c6e4bd33d3274a28b7`, with Torch 2.13.0+cu130, Transformers 5.15.1, PEFT 0.20.0, and PyArrow 25.0.1. Its build recipe is `docker/diffusiongemma_train.Dockerfile`. The pinned model revision is `f7f5b7f5fa82ffc52addd066915886d497f5517b`.

## Actual DiffusionGemma tokenization

The same NVIDIA ARC example was formatted four ways using the model's own chat processor. Grid symbols always map to integer colors in the code prompt.

| Grid encoding | Prompt tokens |
| --- | ---: |
| Space-separated digits | 12,442 |
| Joined digits | 6,537 |
| Uppercase `A`–`J` | 2,921 |
| Lowercase `a`–`j` | **2,512** |

Across the first row of each of 32 NVARC v2 parquet shards, median direct-grid prompt tokens were 3,006.5 with joined digits, 1,365.5 with uppercase, and **1,234 with lowercase**. Median target tokens were 206, 92.5, and **93** respectively. These 32 rows are a token-cost sample, not a quality evaluation. The repeatable scripts are `scripts/measure_diffusiongemma_arc_encodings.py` and `scripts/measure_diffusiongemma_nvarc_encodings.py`.

## Frozen four-epoch pilots

The direct arm has 256 rows from 128 distinct source task IDs, two deterministic augmentations per task. The source-ID audit found no fixed-holdout30 tasks in the NVARC v2 rebuilt data; the 90 other public-evaluation IDs remain eligible by user instruction. Names without traceable source IDs were excluded from this pilot. Lowercase letters encode both prompt and target grids; the output decoder must map letters back to integer colors. The trainer accepts targets fitting one 256-token canvas and drops oldest complete demonstration pairs until a prompt fits 2,048 tokens. It uses uniform-random corruption and flat cross-entropy on supervised positions. This pilot omits encoder AR loss and self-conditioning, so it is not an exact replica of [NVIDIA NeMo AutoModel SFT](https://github.com/NVIDIA-NeMo/Automodel/blob/main/docs/guides/dllm/diffusiongemma.md). Source: `scripts/prepare_diffusiongemma_direct_pilot.py`; trainer: `scripts/train_diffusiongemma_direct_pilot.py`. The immutable GH200 run root is `/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_direct_pilot_20260912/`.

The code arm selects 128 short, AST-parseable `transform(grid)` answers from NVIDIA's `small_reasoning_no_tools` split. Lowercase letter grid rows and a color legend replace space-separated digit rows in the prompt; the target remains executable Python over integer grids. The corpus token audit admits 103/128 rows under 2,048 prompt tokens and one 256-token response canvas; long code needs a later multi-block trainer. An exact-grid check found no match against fixed-holdout30 training grids in the selected corpus, but transformed or paraphrased overlap has not been ruled out because the source JSONL has no task IDs. Code corpus: `scripts/prepare_diffusiongemma_code_pilot.py`; trainer: `scripts/train_diffusiongemma_code_pilot.py`. The code job is queued by `scripts/queue_diffusiongemma_code_after_direct_20260912.sh` to start only if all direct epochs complete cleanly. Its GH200 run root is `/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_code_pilot_20260912/`.

The direct pilot completed all four epochs and 952 optimizer steps cleanly. Its mean per-step training loss by epoch was 0.9533, 0.7999, 0.7167, and 0.6690. The code pilot started automatically after the direct checkpoint; its four-epoch training and the subsequent direct held-out evaluation are separately queued. These losses establish neither generalization nor a score.

The direct evaluation uses the fixed holdout30 development half: 15 tasks, 25 test queries, two stochastic grids per query. Only input-only challenges and the panel receipt were deployed to the GH200. The local host scorer fills the complete 25-query denominator as records arrive and retains a score-by-time curve. The confirmation half is reserved.

Before seeing direct-grid held-out predictions, we froze two task-local follow-ups. `scripts/eval_diffusiongemma_direct_airv5.py` applies identity, 90-degree rotation, 180-degree rotation, and horizontal reflection to every visible demonstration and query, inverts each prediction, and selects the two most-voted distinct grids. Its panel is the first five development tasks (eight queries); it uses four generation calls per query versus the baseline's two. `scripts/eval_diffusiongemma_direct_ttt_airv3.py` uses the same views after 32 task-local rank-eight LoRA steps on leave-one-out visible demonstration pairs, at learning rate 2e-5. Its three tasks are `16de56c4`, `247ef758`, and `36a08778` (six queries), chosen before scoring because the first development task has 30x30 target boards beyond the pilot's single 256-token canvas. The TTT arm reloads the starting LoRA weights between tasks. Neither follow-up reads a test answer on the GH200. Both must report all generation calls and total wall time; training-pair loss alone cannot promote an arm.

Training loss and throughput are diagnostics. Neither arm has a held-out ARC solve-rate result yet. Score claims must use prompt-only fixed holdout tasks, local host-side solutions, official query-weighted top-1/top-2, and the complete task denominator. Any code-arm score needs a stronger content-overlap audit before it can count as independent confirmation.
