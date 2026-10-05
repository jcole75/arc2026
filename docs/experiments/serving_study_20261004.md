# 27B serving study (started 2026-10-04 10:15 CDT)

Why: on L4x4 our TP=4 NVFP4 vLLM server measured 254–277 tok/s aggregate at c15–16 (Sep 7/13) and ~700 at
c30 (Sep 29, lean loop). At 270 tok/s a 12 h run buys ~140 xhigh attempts for ~340 hidden outputs; the
42–46 band on the leaderboard needs ~1 attempt per output. Throughput is the gap.

## Candidates (artifacts that exist)

| artifact | format | weights | fits TP=1 L4? | kernels on Ada (sm_89) |
|---|---|---|---:|---|
| unsloth/Qwen3.8-27B-NVFP4 (current; Kaggle `sayandeepbhowmick/qwen38-27b-nvfp4`) | NVFP4 | 22.5 GB file (~15 GB active) | yes, little KV | not native (emulated path) |
| RedHatAI/Qwen3.8-27B-INT4 (= Kaggle `jsday96/qwen3-8-27b-awq`, 18.6 GB) | W4A16 int4 g32, compressed-tensors | ~16 GB | yes | Marlin (native, fast) |
| cyankiwi/Qwen3.8-27B-AWQ-INT4 | AWQ int4 | ~16 GB | yes | AWQ-Marlin |
| Qwen/Qwen3.8-27B-FP8 | FP8 W8A8 | ~28 GB | no (TP≥2) | native FP8 |
| unsloth GGUF UD-Q4_K_XL / Q3_K_XL / Q2_K_XL | GGUF | 17.6 / 13.1 / 9.8 GB | yes | llama.cpp CUDA |
| Flash-Next NVFP4 (Kaggle `cihanatak/swift15-flashnext-nvfp4-nonple`, 77 GB) | MoE 3B-active | 77 GB | TP=4 only | unknown; ARC-AGI-2 score unknown |

## Measurements

1. **Speed, real L4 (vast.ai 1×L4, TP=1):** per-replica aggregate tok/s at c1/c4/c8, 64k context, real xhigh
   ARC prompts, for NVFP4, W4A16, AWQ, Q4/Q3/Q2 GGUF; vLLM 0.29 (Kaggle runs 0.27.1 wheels) and llama.cpp.
   TP=1 × 4 replicas is the design the user proposed; TP=2/TP=4 variants need a Kaggle canary afterwards.
2. **Accuracy (GH200, holdout30, direct xhigh 98k ×2):** W4A16 first (download running), then GGUF Q4/Q2 via
   llama.cpp if speed justifies. Reference: NVFP4 18–20/50.
3. **Kaggle canary:** best speed×accuracy candidate at TP=4 c32 and at 4×TP=1 c6.

4. **Layer dropping (deferred):** delete redundant blocks (importance scan, then holdout30 direct arm per
   variant, ~3 h each on the GH200; 56- and 48-layer variants). Only if the serving study leaves us short of
   ~1 attempt per output; long xhigh chains are the first thing pruning breaks.

## Results, single L4 (vast.ai 49883396, vLLM 0.27.1 image, 2026-10-04 10:50 CDT)

| config | result |
|---|---|
| vLLM NVFP4 TP=1 (MarlinNvFp4 weight-only kernel; no bf16 upcast) | **OOM at weight load** on 22 GB usable: weights + bf16 embeddings/MTP + Marlin workspace exceed the card; no TP=1 NVFP4 replica is possible |
| vLLM W4A16 int4 g32 TP=1 (Marlin) | **OOM at weight load** (19 GB on disk incl. bf16 linear-attention layers) |
| llama.cpp Q2_K_XL, 4 slots × 32k | 32.7 tok/s aggregate, 8.2 per stream, TTFT 118 s |
| llama.cpp Q2_K_XL, 8 slots | server failed (memory) |
| llama.cpp Q4_K_XL, 4 slots × 16k | 25.6 tok/s aggregate, 6.4 per stream, TTFT 31 s |

Conclusion: 4 × TP=1 quantized replicas ≈ 100–130 tok/s total, half of the current TP=4 NVFP4 vLLM server
(254–277 at c15–16), and llama.cpp's GDN prefill is very slow. The TP=1 design is closed. Remaining
candidates need ≥2 GPUs: FP8 (native on Ada, 7 GB/GPU at TP=4) and W4A16 Marlin at TP=2/TP=4, c16–c32.

## Research synthesis (2026-10-04 13:00 CDT) — repo audit + outside sources, before more experiments

**Already measured in this repo (do not repeat):** 2×TP2 vs TP4 on Kaggle L4×4 = 1.05× (Aug 29); FP8 TP2 on
vast 2×L4 126–146 tok/s at c8/16k (Aug 28); DFlash2 rejected twice (changes trajectories; 93 vs 100 tok/s);
MTP helps on vLLM 0.27.1 (+41–63%), hurt on 0.26.0; custom all-reduce fails on Kaggle L4 (`invalid argument`);
FP8 KV gives no capacity on 0.27.1 (pool ~1.65M tokens, linear-attention state bound); Kaggle L4×4 NVFP4 TP4:
254–358 tok/s at c16, **720 p50 / 800 p90 at c59–64** (lean loop, Sep 29); per stream ~34 tok/s.

**Outside sources:**
- Single-L4 ceiling (hanxiao/Qwen3.8-27B-UD-Q4_K_XL-L4): one forward reads 15.75 GiB at ~253 GB/s = 67 ms;
  best case ~37–40 tok/s per stream with a trained drafter. **Our 34 tok/s per stream is already near the
  physical ceiling**; no engine change makes a single xhigh attempt much faster.
- HyperQwen (syv-ai, RTX 3090): W4A16 AutoRound + int8 embeddings + int4 lm_head + int8 MLP activations +
  4-draft MTP, vLLM 0.28–0.30 + patches: ~1,035 tok/s at 64 concurrent on one 3090 with ≤64k contexts. Explains
  our TP=1 OOM (bf16 embedding + lm_head ≈ 2.4 GiB each). Ada untested; the win there comes from many short
  contexts per card, which our 85k-token xhigh outputs cannot use (KV/state per card).
- vLLM recipe: MTP `num_speculative_tokens` 3 is the sweet spot (we use 2); Inferact NVFP4 MTP acceptance 0.897
  vs unsloth NVFP4 0.788 at 262k (we run the unsloth checkpoint) — both cheap acceptance levers.
- DGX Spark study: TP2+DP2 beats TP4 only at C32+ (16.8 vs 11.0 tok/s per stream); repo found 1.05× at c8.
- SGLang: no L4/Ada evidence of a gain; its NVFP4 path is Blackwell-oriented. Public Qwen3.6-35B-A3B ARC-2
  notebook: TP4, max-num-seqs 16, 131k ctx, thinking on — MoE decodes faster but its ARC-AGI-2 accuracy is
  unverified.
- vast 2×L4 today: NVFP4 TP2 47/82/117 tok/s at c4/8/16; W4A16 (Marlin int4) TP2 52 at c4 (+10% over NVFP4);
  FP8 TP2 failed to start (OOM at 131k ctx; FP8 already covered in August).

**Conclusions:**
1. The lever is concurrency, not the engine: aggregate on L4×4 went from ~300 (c16) to ~720–800 (c60) with the
   same stack. For direct xhigh the cap is the ~1.65M-token pool: at mixed lengths (median ~80k at finish, far
   less mid-flight) c32 fits with little preemption risk; c48 needs preemption tolerance. Expected ~1.6–2× more
   attempts per hour → next direct build uses c32, max_num_seqs 32.
2. Cheap acceptance levers to stack: MTP 3 (one Kaggle canary), Inferact NVFP4 or W4A16 (GH200 accuracy arm
   queued for W4A16; Inferact needs a Kaggle dataset).
3. Closed without further work: TP=1 replicas, SGLang/TRT-LLM ports, DFlash2, FP8 KV, layer dropping for now.

## Correction (14:10 CDT): the benchmark client undercounts MTP output ~2.6×

`bench_decode.py` counts streamed chunks; with MTP each chunk carries ~2.3 tokens. Server-side generation
throughput (vLLM "Avg generation throughput", bucketed by running requests) on vast 2×L4, vLLM 0.27.1, TP=2:

| quant | 4 running | 8 running | 16 running | ~30 running | KV use at 16 | acceptance length |
|---|---:|---:|---:|---:|---:|---:|
| NVFP4 (unsloth) | 110 | 189 | 307 | 323 (KV 97%, queueing) | 90% | 2.34 |
| W4A16 (RedHatAI) | 122 | 207 | 324 | – | 70% | 2.22 |

- Client-side numbers above (47/82/117, 52/90/131) are ÷2.6; relative W4A16 vs NVFP4 (+5–10% speed, ~20% less
  KV at equal load) stands. llama.cpp numbers had no MTP and are unaffected (TP=1 closure stands: 33 vs ~155
  tok/s per L4).
- TP=2 pool = 408,554 tokens at 131k max length; at 16 running × 16k tokens it is 90% full. **KV capacity is the
  binding constraint** for long xhigh attempts: a TP=2 pair holds ~9 average-length attempts, TP=4 ~2× that.
- c32 at TP=2 did not raise throughput because the pool filled and requests queued, not because the GPU saturated.
- For Kaggle TP=4 (1.65M pool) c32 is at the edge (≈51k tokens per stream average); the canary's KV usage line
  decides c24 vs c32. W4A16 would buy ~20% more streams per pool and ~5–10% speed.

## Speculative decoding at our concurrency (vast 2×L4 #54176678, vLLM 0.29, TP=2, NVFP4, server-side tok/s)

| drafter | 8 running | 16 running | ~32 requested | acceptance length | KV use at 8 |
|---|---:|---:|---:|---:|---:|
| MTP-2 (current) | 197 | 311 | KV 99%, thrash | 2.26 | 44% |
| MTP-3 | 203 | 275 (KV 96%) | thrash | 2.56 | 54% |
| DFlash2 K=4 | 172 | never reached | – | 2.72 | 92% |
| DFlash2 K=7 | 128 | never reached | – | 2.99 | 89% |

DFlash2 accepts more tokens per step but its drafter takes KV memory, so fewer streams fit and aggregate
throughput falls (−13% to −35% at 8 running). MTP-3 is flat at 8 and worse at 16 (extra KV). **Keep MTP-2.**
This settles the user's question on DFlash2: not an output-quality issue, a memory one — at multi-stream on L4
the KV pool is the binding constraint and any drafter that costs KV loses. Capacity sweep (prefix-cache state,
fp8/int8 KV, fp16 SSM state) runs next on the same box.

## Research: memory on hybrid GDN models in vLLM (2026-10-04 15:00 CDT)
- vllm#55196 (RFC): fp8 KV gives **1.84× capacity at 32k context, 1.00× at short context** on Mamba/GDN hybrids,
  because the linear-attention state page stays bf16 (~1.59 MB) regardless of `--kv-cache-dtype`. Our earlier
  "fp8 KV gives no capacity" was a short-context/pool-token reading; our attempts run ~85k tokens, so fp8 KV
  should nearly double concurrent long attempts.
- vllm#45238: with prefix caching on, `mamba_cache_mode=align` charges state bytes to every block; planned
  blocks fell 3,162 → 1,585 in their test. Direct prompting has <1% prefix-cache hits → turn prefix caching off.
- Default SSM state dtype is fp32 on some versions; `--mamba-ssm-cache-dtype float16` halves it (HyperQwen uses
  fp16 DeltaNet state).
- Expected combined effect: ~2× (no prefix-cache state copies) × ~1.8× (fp8 KV at long context) on concurrent
  long attempts; the capacity sweep on vast #54176678 measures "Maximum concurrency for 98,304 tokens".
- ARC Prize's public harness config has no Qwen3.8 entry (run via Baseten). Their cost implies ~174k output
  tokens per task (≈87k per attempt), consistent with our uncapped mean of 85k: their 42.4% is uncapped xhigh ×2.

## Capacity sweep (vast 2×L4, vLLM 0.29, TP=2, NVFP4, max-model-len 98,304, gpu-mem 0.90)

| variant | KV pool tokens | max concurrency at 98k |
|---|---:|---:|
| prefix caching on (current) | 371,961 | 3.78 |
| prefix caching off | 384,908 | 3.92 |
| off + fp8 KV | 387,677 | 3.94 |
| off + fp8 KV + fp16 SSM state | 409,344 | 4.16 |
| off + int8 KV + fp16 SSM state | 402,290 | 4.09 |
| on, mamba-cache-mode none, fp8 KV, fp16 SSM | 399,969 | 4.07 |

All capacity flags together buy ~10%; fp8 KV is inert here (the vllm#55196 gain does not appear on 0.29/L4).
**Design consequence:** for ~85k-token attempts, memory per GPU after weights decides concurrency, and TP=4
splits the weights 4 ways: the TP=4 pool (~1.65M tokens on 4 L4s) is ~2.2× the two TP=2 pools combined
(~0.75M). Two TP=2 servers win only for short requests; **for uncapped xhigh, TP=4 stays**. Levers that remain:
W4A16 (smaller weights → more pool, +5–10% speed), vLLM 0.30 (+~17% per step), fp16 SSM state + prefix caching
off (+~10% pool), and running as many streams as the pool holds (≈ pool / mean in-flight length ≈ 30+).

## lm_head bandwidth (estimate, 2026-10-04 16:20 CDT) — new top sub-lever for limiter 1

Qwen3.8's lm_head is 248k × 5,120 bf16 = 2.54 GB. With MTP-2, each decode step reads it three times (two draft
steps + verify). At TP=4 that is ~1.9 GB per GPU per step versus ~2.6 GB for the 4-bit body + MTP layer:
**~43% of per-step weight traffic** (rough; KV/state reads and compute not included). Options:
- FR-Spec (drafts restricted to ~64k hot tokens; lossless): ~21% fewer step bytes. vLLM PR #59740 is open,
  MRV2-only, measured +27% at c=1 and +5–10% at c=4 on Qwen3.5; SGLang ships it (`--speculative-token-map`).
- int8/int4 lm_head (lossy, calibrated): ~16–32% fewer step bytes; HyperQwen (int4 GPTQ-calibrated lm_head,
  int8 embeddings) reports IFBench −1.2. None of the public 27B quants (RedHat INT4, dbirks AutoRound,
  cyankiwi AWQ, Inferact NVFP4) quantize lm_head — all list it in `ignore`.
Next: on the GH200, requantize lm_head to W8A16 / W4A16 (llm-compressor, RTN then GPTQ) on the W4A16 body,
check vLLM 0.29 loads a quantized ParallelLMHead for compressed-tensors, and measure tok/s and holdout30 solves.
Sources: vllm PR #59740 / issue #58578, HyperQwen (syv-ai), ARC-3 sibling notes (FR-Spec 64k map in use there).

## int8 lm_head checkpoint (built 2026-10-04 18:45 CDT on the GH200 CPU)

`scripts/quant/make_lmhead_quant.py` adds a compressed-tensors pack-quantized lm_head to RedHat's W4A16 27B:
int8 symmetric per-channel (248,320 × 5,120 → int32 packed 248,320 × 1,280 + bf16 scales), removes "lm_head"
from `ignore`, adds config group `group_lm_head`. Relative weight error 1.23%; top-1 agreement on random hidden
states 98.0% (real hidden states give more peaked logits). Output: `/lambda/nfs/east-3/arc2026-drm/models/
Qwen3.8-27B-W4A16-lmhead8` (17.3 GB + MTP shard copied). vLLM 0.29 and 0.30 both route a quantized
ParallelLMHead through CompressedTensorsLinearMethod (source checked). Queued on the GH200 tonight (queue6):
uncapped xhigh ×2 holdout30 → load check, GH200 tok/s vs the W4A16 arm, and solves vs W4A16 (same protocol).
Next if it holds: int4 g128 lm_head, int8 embeddings, then an L4 timing check.

## Corrections (2026-10-04 19:00 CDT)
- **W4A16 loses accuracy:** RedHat W4A16 uncapped xhigh ×2 on holdout30 = 17/50 top-2, 13 top-1, 6/30 full tasks,
  median 98.3k tokens (longer traces), 9.44M tokens, 16,046 s — vs NVFP4 24/50, 15, 10/30, 83.8k, 8.54M,
  13,560 s. Beyond single-run noise (~±3). **NVFP4 stays**; W4A16 is out despite its +5–10% speed.
- **The lm_head estimate does not apply to our checkpoint:** the unsloth NVFP4 checkpoint we serve is
  mixed-precision — `group_0` (FP8 W8A8 per-channel) covers attention q/k/v/o, linear-attention in/out
  projections, the last 8 MLPs **and `lm_head`**; `group_1` (NVFP4) covers the other MLPs. So our lm_head is
  already 8-bit (1.27 GB), not bf16. The 43% figure was for a bf16 lm_head (RedHat W4A16). Remaining lm_head
  options for us: 4-bit lm_head or FR-Spec draft vocab; smaller gain than estimated. The int8-lm_head W4A16 arm
  was stopped after the W4A16 result; checkpoint kept at `.../models/Qwen3.8-27B-W4A16-lmhead8`.

## From the "Qwen 27B speed optimization on 3090" session (2026-10-04 night; its doc: speed3090_longctx_20261004.md)
- 3090, 2 streams × 48k real xhigh traces: llama.cpp Q4_K_XL 38.9 tok/s; vLLM 0.30 + dbirks W4A16-AutoRound +
  int8 lm_head + fp8 KV (FlashInfer) + fp16 GDN state 107.3; 3 × 44k 145.9. NVFP4 cannot load on 24 GB.
- **Lossless memory patches (vLLM 0.30, env-gated, any TP):** embed_tokens in pinned host RAM via UVA
  (`ARC_EMBED_UVA=1`); MTP drafter shares the target's embed/lm_head (`ARC_MTP_SHARE_HEADS=1`; stock vLLM loads a
  3.8 GB duplicate and frees it only after sharing). `scripts/speed3090/patch_vllm030.py`. Candidate for our
  Kaggle build: more KV pool per GPU at TP=4.
- **R-SWA** (attention layers see prompt + last W generated tokens; GDN keeps full history): needed 4 vLLM fixes
  (CUDA-graph capture had R-SWA silently off; preemption crash; MTP drafter metadata; int8 per-token-head
  packing alignment). With fixes: 7 streams ~245 tok/s flat at any depth on one 3090. KV per stream becomes
  bounded → would remove our KV-pool limit on concurrent long attempts. **Quality unknown**: holdout30 run
  (W=8192, 1 attempt, 120k cap) finishes ~07:00 CT 10-05. If solves hold, this is the top throughput lever.
- Other: int8_per_token_head holds no more tokens than fp8; Triton full attention 2.8× slower than FlashInfer at
  48k (we already run FlashInfer on Kaggle L4: "attention backend FlashInferBackend ... cudagraph_mode=PIECEWISE");
  vLLM's memory profiler is not reproducible → pin `--kv-cache-memory-bytes` (we do).
- A plain "lm_head" target in a compressed-tensors config group is not matched under `--language-model-only`
  (use `re:.*lm_head`, as the unsloth NVFP4 config does) — our W4A16-lmhead8 checkpoint used the plain form.
- GH200 queue8 (theirs, after our queue7, under the lock): dbirks W4A16-AutoRound + int8 lm_head, holdout30 xhigh
  ×1 at 120k cap — the AutoRound accuracy reference (RedHat W4A16 lost: 17 vs 24/50).

### R-SWA on Kaggle: answers from the 3090 session (2026-10-05 ~02:30 CDT)
- On L4 (sm89) R-SWA means `TRITON_ATTN` (FlashInfer has no R-SWA in vLLM 0.30; FlashAttention-4 is sm90+). Triton
  cost is bounded because each stream sees prompt + W; sm89 Triton supports per-tensor fp8 KV.
- `scripts/speed3090/patch_vllm030.py --site <dir>` patches a pip `--target` install; written for vLLM 0.30.0 exactly
  (asserted anchors). Env-gated: `ARC_EMBED_UVA` (bit-identical; 0.64 GB/GPU at TP=4), `ARC_MTP_SHARE_HEADS`
  (drafts unchanged; avoids a 3.8 GB transient duplicate). R-SWA via `"rswa_window": W` in config.json (top level +
  text_config) and `ARC_RSWA_PREFIX_CAP=16384` for long max-model-len. Untested at TP>1 and on NVFP4.
- int8 per-token-head KV (aligned) NLL 0.76033 vs fp8 FlashInfer full attention 0.76042 on 16k tokens of real traces.
- Early holdout30 R-SWA (W=8192, 1 attempt, 120k cap): 7/50 outputs done, 2 top-1 vs 1 for NVFP4 first attempts on
  the same outputs (too early). Full result ~07:00 CT; evidence base for training-free sliding windows is a 1.7B model.

### 2026-10-05 ~04:00 CDT (from the 3090 session)
- **AutoRound W4A16 also loses ARC solves:** dbirks W4A16-AutoRound + int8 lm_head, full attention, GH200,
  holdout30 xhigh ×1 at 120k cap = 9/50 top-1, 3/30 full tasks, 10/50 at the cap, mean 88.6k tokens; NVFP4 first
  attempts under the same 120k emulated cap = 14/50. Both W4A16 builds lose ~1/3 of solves → NVFP4's FP8
  attention/projections likely matter. They are testing splices (NVFP4 MLPs + AutoRound attention, and the reverse)
  by teacher-forced NLL on NVFP4 traces.
- **R-SWA interim (3090, W=8192, AutoRound):** 5/20 vs 6/20 for AutoRound full attention on the same outputs, but
  12/20 attempts hit the 120k cap — the window lengthens traces. Full result ~09:00 CT. Not promising so far.

### 2026-10-05 07:30 CDT — R-SWA closed; quant noise (3090 session)
- **R-SWA W=8192 does not pay on ARC:** 6/39 top-1 vs 8/39 full attention (same AutoRound weights, same outputs);
  28/39 attempts hit the 120k cap vs 10/50; 708k vs 492k tokens per solve. With its ~1.7–2.3× throughput gain,
  solves/hour ≈ even. Not pursued for Kaggle (W ≥ 16k would cost more KV).
- **Single-attempt noise (NVFP4, 120k-cap emulation, 6 replicates from our runs):** 14, 18, 18, 14, 7, 16 → mean 14.5,
  SD 4.1 per 50 outputs. AutoRound 9 and splice E 10 are ~1–1.4 SD low; with RedHat W4A16 (17 vs 24 at ×2) the
  4-bit-attention quants keep landing low (~4/50, likely real). NVFP4 stays.
- Splice E (NVFP4 except AutoRound linear-attention projections): 10/50, 4/30 full, 440k tokens/solve.
- Holdout task 8f215267 prompt + 120k exceeds a 131,072 max-model-len; our 262,144 avoids it.

### Block verification (GH200, vLLM 0.29, NVFP4, MTP-2, c16, real xhigh prompts; 2026-10-05 08:10 CDT)
Server-side generation: standard 1,279 tok/s (acceptance length 2.19), block 1,233 tok/s (2.15). No gain
(−4%, within noise) at temperature-1 sampling with 2 draft tokens. Closed.
