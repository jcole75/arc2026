# Flash-Next n-gram PLE precision: FP8 table vs BF16, hot-row cache, NVFP4 (25 Oct 2026)

**Why:** every Flash-Next run on our side (panels, Kaggle entries) uses the public hybrid's FP8 n-gram PLE table
(51 GB pinned host RAM; BF16 is 102 GB). Son chose FP8 to leave host RAM for GDN state and the host KV tier. Nobody has
a BF16 baseline on tasks. One outside draw (same table, another harness, 25 Oct) put FP8 at 221 vs 239 levels for BF16
with equal per-action quality but 1.66× tokens per action; a repeat is running. The FP8 table carries **one global
scale** (vLLM's `Qwen4ExpPLEFp8EmbeddingMethod`: `embeddings * weight_scale`), so small-magnitude rows are coarse.
Jack (25 Oct 08:30): try the hot-row BF16 cache, or NVFP4 if FP8 turns out clean.

**Table layout (vLLM 0.30 `qwen4_exp/nvidia/ngram_embedding.py`, config of the model):** one PLE layer (`ple_layer_ids
[2]`), 3-gram hashing into 16 heads (8 bigram + 8 trigram), each head a prime-sized vocabulary just above 20M rows
of 160 dims → 320,001,446 rows × 160 (102.4 GB bf16 / 51.2 GB fp8). Per token: 16 gathers of 160 values. Hash:
splitmix64 multipliers per n-gram position, xor-mix, `mod` the head's prime, plus the head offset. Pinned-host lookup
through UVA (`_lookup_ple_embedding_from_pinned_kernel`), dequant on the device.

**Row-access desk** (`scratchpad/stopan/ple_rowstats.py`, hash replicated offline; 120 traces of the 10-24/25 harness
runs, 0.8M prompt + 7.1M generated tokens):
| tokens | gathers | distinct rows | coverage by top 100k / 1M / 4M / 16M rows |
|---|---|---|---|
| prompts (grids) | 13.6M | ~ thousands | 1.00 at 100k |
| generated reasoning | 114M | 16.2M (5.1 % of the table) | 0.58 / 0.77 / 0.88 / 0.998 |
Held-out: a hot set of the top 4M rows fitted on half the traces (1.3 GB bf16) hits **81 %** of the other half's
gathers; 16M rows (5.1 GB) hit **85 %**. Grid tokens hit a tiny fixed set; the long tail is reasoning text.

**Design options, in order of cost:**
1. **BF16-vs-FP8 A/B on our model** (the gate for everything else): one RTX box (177 GB host RAM fits the 102 GB pinned
   table), BF16 PLE shards from `Qwen/Qwen3.8-Flash-Next` (shards 5–37, ~100 GB), panel_v60 vs the FP8 build. Needs:
   the overlay manifest's PLE ranges pointed at the BF16 shards, `ple_embedding_dtype` unset, and a one-line plugin
   patch of `from_quant_config` (it raises for a compressed-tensors quant config when the PLE is unquantized).
2. **Per-row FP8 scales** (same 51 GB + 1.3 GB of scales): fixes the global-scale coarseness if that is the loss; a
   dequant that multiplies by `scale[ids]`. Smallest code change after the A/B.
3. **BF16 hot rows + FP8 cold table**: 1.3–5 GB of hot rows (fitted offline on ARC traces) on the GPU or in host RAM,
   81–85 % of gathers served from them; a 20M→slot index per head (1.3 GB int32) or a sorted-id lookup.
4. **NVFP4 cold table** (per-16 scales, ~29 GB): the host-RAM / boot lever if FP8 is clean; no engine supports it, so
   an offline requantizer (from BF16, not from FP8) plus a gather+dequant kernel.
Decision rule: run 1 after the outside repeat (≈ noon) narrows the prior; if FP8 costs ≥ 2 points on panel_v60 ×
2 seeds, build 2 first (cheapest), then 3; if FP8 is clean, 4 is a RAM/boot item for Son's stack.

**Step 1 launched (25 Oct ~08:25 CT):** `FNX_PLE_BF16=1` in the fnx_acc job: after the INT8-dense requant, `arc2vllm/
ple_bf16_swap.py` downloads the 33 BF16 PLE shards of `Qwen/Qwen3.8-Flash-Next` (~100 GB), symlinks them into the served
dir, repoints the index's PLE tensors at them (FP8 table + its global scale leave the index), removes `ple_embedding_dtype`
from config.json; the server runs with `ARC2_FNX_PLE_BF16=1` (plugin `ple_bf16.py`: the unquantized PLE method for the
auto-round quant config). Table: 102 GB pinned host memory (the RTX box has 176 GB; no host KV tier on TP1). Boxes
hs-v60-plebf16-20261031 / -20261032: baseline prompt, panel_v60, both seeds (FP8 baselines 19 and 14 solved, 24 / 28
capped, 62.3k / 66.5k mean). Unit test: `flashnext_vllm/tests/test_ple_bf16_swap.py`.

**Step 1, seed 20261031 (hs-v60-plebf16b-20261031):** BF16 PLE served (swap + plugin worked; 102 GB pinned). All 60
outputs answered (clamp fix). On the 58 the FP8 baseline answered: **BF16 18 vs FP8 19**; capped 29 vs 24; mean tokens
63.3k vs 62.3k. No gain on seed 1; seed 20261032 (FP8 baseline 14) running.

## Verdict (25 Oct 10:30 CT): FP8 PLE is not costing us solves on Flash-Next
| seed | common outputs | FP8 solved / capped / mean | BF16 solved / capped / mean |
|---|---|---|---|
| 20261031 | 58 | 19 / 24 / 62.3k | 18 / 29 / 64.3k |
| 20261032 | 58 | 14 / 28 / 66.5k | 12 / 30 / 65.8k |
| pooled | 116 | **33** | **30** |
BF16 is not better (−3 pooled, inside the ±5 seed noise; slightly more cap-outs). The outside 221-vs-239 draw does not
transfer to our model and harness. So: keep the FP8 table (its RAM saving is free), drop the hot-row BF16 cache, and
per-row FP8 scales have no loss to recover. NVFP4 PLE stays a possible RAM/boot item for Son's stack (29 GB vs 51 GB);
it would need its own panel, and with no accuracy headroom to protect it is low priority.
Cost: 3 RTX boxes ≈ $5.
Outside repeat (ARC-3 harness, GH200, 55-game panel, two draws each): BF16 239 / 233, FP8 221 / 227 (−12 levels per run,
−5 %), equal per-action quality and tokens per action in the second pair (the first draw's 1.66× was run variance). Two
models of evidence point opposite ways at small sizes (ours: FP8 33 vs BF16 30 on 116 outputs). Neither is settled; for
our entry the FP8 table stays (no measured loss on our task, and the host RAM is needed).
