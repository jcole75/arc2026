# Giotto scoring experiments on RTX 3090 — 2026-09-09

## Result

Encoder input/output reuse is the strongest tested next optimization. It reduced scoring time by **3.75–4.77×** on the fixed synthetic panel and **2.39–3.00×** on model-generated candidate pools. Every component score, summed candidate score, full ranking, and top-two selection matched the scalar baseline exactly in all three repeats. These are scoring-stage measurements; no ARC accuracy improvement or full-submission speedup has been measured.

No production source or Kaggle notebook was changed by these experiments. The prototype is isolated in the benchmark scripts.

## Protocol and provenance

- NVIDIA RTX 3090 24 GB, display-connected workstation, no competing compute job at start. Existing graphics processes remained active; timings are therefore workstation measurements, not isolated-server measurements.
- PyTorch 2.8.0+cu128, Transformers 5.5.0, BF16, four CPU threads, stock uncompiled LongT5. This differs from the prior Kaggle smoke runtime (PyTorch 2.10.0+cu128) and its L4 GPUs.
- Real checkpoint/tokenizer from `jcole75/giotto-longt5-arc-model`, downloaded directly to `/media/jcole75/8T/arc2026-models/giotto-kaggle-v1`. Weights SHA-256: `48a55bb4f2f6b8451ba8742fd1c886cdc9b80b87ca78846cc8767c847985ba20`.
- The loader reports absent encoder/decoder embedding aliases. As in the production loader, the scripts bind both input embeddings to `model.shared` and preserve the distinct trained `lm_head`. Model count after this repair: 198,430,848 parameters.
- Training-challenge prompts only: one support pair and the first query input. No test solutions loaded, no correctness scoring, no fine-tuning, no checkpoints written.
- Three prompt sizes selected deterministically by token/target-size proximity. Scoring uses the real row-by-row serializer and all eight D4 transforms. Synthetic candidates are eight distinct input-grid mutations per task.
- Generated-candidate validation uses four deterministic augmented views × two beams, KV cache enabled, up to 1,024 new tokens, followed by production deduplication and the full production scorer/ranker. All 24 emitted sequences parsed into grids; 12 distinct candidates remained across the three cases. Parsed grids do not establish correct answers.
- Three timed repeats, deterministic shuffled variant order, CUDA synchronization around each timed call, and peak allocated CUDA memory recorded. Synthetic variants receive warmup calls; generated cases receive a complete scalar reference pass first.
- Synthetic timing covers component scoring, including tokenization/cache construction. Generated-case timing also includes production record construction and ranking. Generation is excluded from scoring timings and separately recorded.
- 54 synthetic and 27 generated timed trials completed with no OOM/backoff. Both scripts passed Python compilation.

## Fixed synthetic candidates

Median seconds per scoring call; eight candidates × eight D4 views = 64 components.

| Case / task | Prompt tokens | Scalar | Batch 2 | Batch 4 | Encoder reuse, batch 1 | Reuse speedup | Reuse + batch 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short / `1478ab18` | 252 | 10.149 | 5.838 | 3.562 | 2.127 | 4.77× | 1.295 |
| medium / `1e32b0e9` | 981 | 10.060 | 6.144 | 4.273 | 2.307 | 4.36× | 1.639 |
| long / `484b58aa` | 2709 | 16.229 | 12.466 | 10.599 | 4.324 | 3.75× | 4.147 |

Encoder reuse at batch one had exactly zero component/total score difference for all cases and repeats. Batching changed BF16 scores by up to 1.0 per component and 2.5 after summing D4 components. Batch two swapped fourth/fifth positions in the short synthetic case; the top two remained unchanged. Batch four kept these observed rankings, but its scores were still numerically different.

On the long case, peak allocated memory was 2.07 GiB for scalar scoring and encoder reuse at batch one, 7.11 GiB for ordinary batch four, and 2.32 GiB for encoder reuse plus batch four. These figures exclude allocator reservation, CUDA context, and graphics memory.

## Actual generated candidates

Each pool is frozen and rescored by every variant. Median scoring seconds:

| Case | Distinct / raw candidates | Output shape | Scalar | Encoder reuse, batch 1 | Speedup | Reuse + batch 4 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| short | 4 / 8 | 8×8 | 5.014 | 1.698 | 2.95× | 1.275 |
| medium | 3 / 8 | 17×17 | 3.886 | 1.629 | 2.39× | 1.364 |
| long | 5 / 8 | 29×29 | 10.134 | 3.375 | 3.00× | 3.295 |

Encoder reuse at batch one again matched every component and summed score exactly, and preserved every ranking. Cached batch four retained all observed rankings but introduced component differences up to 0.25. The smaller unique pools explain some of the smaller reuse gains. Candidate shapes happened to agree within each generated pool, so heterogeneous-shape padding is not covered by this follow-up.

## Implementation and next step

The current scalar scorer encodes each task view again for every candidate. The prototype groups by exact encoded inputs, including masks, computes the encoder once per group, and supplies that hidden state to the unchanged decoder likelihood calculation. For the synthetic panel this reduces 64 encoder executions to eight. Cache lifetime is one scoring call/model state; nothing persists across task adaptation.

Recommend integrating encoder reuse with decoder batch size one first, then running the requested **eight-task Kaggle smoke** against the same recipe. Validate scores, saved outputs, cleanup, memory, and end-to-end stage times on the actual Kaggle environment before promoting it. Keep broader batching separate because BF16 numerical differences can reorder close candidates. Do not spend the projected savings on extra epochs or views until actual full-pipeline savings are measured.

These experiments do not measure training throughput, compiled execution, FlashAttention/xformers, task-adapted checkpoints, hidden-task coverage, or leaderboard accuracy. They establish a concrete scoring optimization with numerical parity on this bounded local panel.

## Reproduce

```bash
PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 .venv/bin/python scripts/benchmark_giotto_scoring_3090.py --model /media/jcole75/8T/arc2026-models/giotto-kaggle-v1 --output eval_out/giotto_scoring_3090_repro
PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 .venv/bin/python scripts/benchmark_giotto_generated_scoring_3090.py --model /media/jcole75/8T/arc2026-models/giotto-kaggle-v1 --panel eval_out/giotto_scoring_3090_repro/panel.json --output eval_out/giotto_generated_scoring_3090_repro
```

Use a fresh output directory to regenerate candidates; the generated-candidate script reuses saved candidate pools when present.

Artifacts:

- [Synthetic measurements](../../eval_out/giotto_scoring_3090_20260909/results.json), [frozen panel](../../eval_out/giotto_scoring_3090_20260909/panel.json), [provenance hashes](../../eval_out/giotto_scoring_3090_20260909/provenance.json).
- [Generated measurements](../../eval_out/giotto_generated_scoring_3090_20260909/results.json); candidate JSON files are beside this result.
- [Synthetic/prototype script](../../scripts/benchmark_giotto_scoring_3090.py), [generated-candidate script](../../scripts/benchmark_giotto_generated_scoring_3090.py).
- Full logs: `eval_out/giotto_scoring_3090_20260909.log` and `eval_out/giotto_generated_scoring_3090_20260909.log`.
