# Flash-Next on stock vLLM 0.30, 4x L4 (Team Turducken)

Qwen3.8-Flash-Next served by stock vLLM 0.30 on 4x L4 (TP4 + expert parallel), with env-gated plugins
(`fnx/plugins`, one wheel, each plugin off unless its env var is set). Checkpoint: the W4A16 + FP8-PLE hybrid
`albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE` @ `c6af9fee`. All numbers below were measured on GCP 4x L4 boxes
running Kaggle's GPU image, 19-20 Oct 2026.

## Decode speed at the 64k cap (measured)

Every lane holds a 59k-token prompt and generates 8k tokens, so each lane ends near 67k of context. Lanes = as many
as the KV pool holds at that size (0.95 x pool / 69.2k). tok/s is generation throughput over the window where every
lane is resident and decoding; "engine" is vLLM's own steady decode rate over the same stretch (cross-check).

| Experts kept | Mask | KV pool (tokens) | Lanes | tok/s | engine | per lane | step |
|---|---|---|---|---|---|---|---|
| 384 (prune25) | keep384_speedonly | 1,192,470 | 16 | **364.8** | 377.2 | 22.8 | 43.9 ms |
| 384, repeat on another box | keep384_speedonly | 1,192,470 | 16 | 364.8 | | 22.8 | 43.9 ms |
| 340 | keep340_speed | 1,491,656 | 20 | **433.2** | 444.2 | 21.7 | 46.2 ms |
| 256 | keep256_arc2 | 2,179,784 | 29 | **570.9** | 578.4 | 19.7 | 50.8 ms |
| 256, half the lanes | keep256_arc2 | 2,179,784 | 14 | 373.6 | | 26.7 | 37.5 ms |
| 200 | keep200_speed | 2,632,837 | 36 | (rerun pending) | | | |
| 104 | keep104_speedonly | 3,413,570 | 46 | 685 (engine, 19-Oct run) | | 14.9 | 67 ms |

- Throughput tracks resident lanes; the per-lane rate falls only slowly as lanes grow. The KV pool is the limit.
- On the 0.82x bar: the 27B's ~370 tok/s at 16 streams comes from real puzzles, where contexts start small, and
  includes MTP. These runs hold every lane at 59-67k. A same-workload comparison (both on the dev puzzles) is the
  fair test and is not done yet.
- `max_num_seqs` must stay at 64 or below: at 96, vLLM's startup memory profile under-counts the first 8192-token
  prefill chunk and the engine OOMs (seen on keep-200).

## Kaggle load: 192 s (measured on a Kaggle 4x L4 notebook)

Cell start to a served answer for keep-384 on this stack: **191.9 s** (Jack's SGLang path ~53 min; stock vLLM's
loader alone 39 min). Lossless: every weight byte range is sha256-checked against the materialized prune + requant
output. Recipe, phases and rebuild order: `jobs/fnx_kaggle_load/README.md`.

## Quality status (measured, not final)

- Teacher-forced KL on 20 held-out ARC-2 reasoning traces (297k positions), keep-512, this INT4 stack vs the shipped
  BF16 model: MC KL 0.138, top-1 agreement 86.3%, NLL 0.707 -> 0.844, flat across context depth.
  - That is a large cost. A noise-floor repeat and a per-component split are running: FP8 indexer cache alone,
    INT4 KV + FP8 indexer, INT4 dense alone.
  - Per-component results will decide whether the INT4 dense projections should go back to INT8.
- Batching drift: on this stack, 4 requests at once vs 1 at a time moves logprobs by mean |dlogp| 0.205.
  A box comparing the same test on stock BF16 is running.
- Prune KL (384 / 340 / 256, uniform vs per-layer masks) is running. Routing-mass proxy on held-out tasks:
  - keep-384: your prune25 98.3%, uniform 98.4%, per-layer 98.7%;
  - keep-340: per-layer 97.4%;
  - keep-256: per-layer 92.7%.

## Serving (the configuration measured above)

```bash
VLLM_PLE_CPU_OFFLOAD=1 OMP_NUM_THREADS=4 ARC2_FNX_QSA_FP8KV=1 ARC2_FNX_QUANT_HC=1 \
python -m vllm.entrypoints.openai.api_server --model <pruned + requantized dir> --served-model-name fnx \
  --dtype bfloat16 --tensor-parallel-size 4 --enable-expert-parallel --distributed-executor-backend mp \
  --language-model-only --max-model-len 98304 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.96 --kv-cache-dtype int4_per_token_head --mamba-ssm-cache-dtype bfloat16 \
  --moe-backend marlin --reasoning-parser qwen3 --enable-chunked-prefill --no-enable-prefix-caching \
  --cpu-offload-gb 0 --engram-config '{"cpu_offload": true}' --attention-config '{"indexer_kv_dtype": "fp8"}' \
  --compilation-config '{"cudagraph_capture_sizes": [1, 2, 4, 8, 12, 16]}'
```

- Capture CUDA graphs at exactly the lane counts you run, not just the defaults. Graph memory comes out of the KV
  pool, so capture only the sizes you need.
- Prefix caching was off in every measurement here.

Building the model:
1. `pip wheel fnx/plugins` and install the wheel (vLLM loads it through the `vllm.general_plugins` entry point).
2. `python arc2vllm/prune_experts.py <hybrid dir> masks/keep384_jack.json <pruned dir>` physically removes the
   dropped experts (a mask alone frees no memory).
3. `python arc2vllm/requant_dense.py <pruned dir> <out dir> --bits 4 --modules gdn,qsa,hc_up --clip` writes the
   dense GDN / QSA / hyper-connection-up projections as INT4.

## Plugins (`fnx/plugins/arc2_fnx_plugins`)

| Env var | What it does |
|---|---|
| `ARC2_FNX_QSA_FP8KV=1` | Low-precision QSA main KV: FP8 (`--kv-cache-dtype fp8_e4m3`) or K4V4 INT4 (`int4_per_token_head`), with our Triton sparse-decode kernels |
| `ARC2_FNX_QUANT_HC=1` | Hyper-connection up projections through the model's quant config (INT4/INT8) |
| `ARC2_FNX_PER_LAYER_EXPERTS=1` | Per-layer expert counts, for uneven masks (`masks/cap/*_tau*.json`) |
| `ARC2_FNX_QUANT_LM_HEAD=1` | INT8 lm_head (requant with `--module-bits lm_head=8`); not yet measured |
| `ARC2_FNX_EMBED_HOST=1` | Input embedding in pinned host memory: +6.9% KV pool at keep-384, outputs within the run-to-run floor |
| `ARC2_FNX_ROUTING_CAPTURE=<dir>` | Per-layer routing mass and counts, for building masks (`arc2vllm/make_uneven_masks.py`) |
| `ARC2_FNX_LOAD_DIAG=1`, `ARC2_FNX_PREEMPT_LOG=<file>` | Diagnostics |

## Layout

- `fnx/plugins`: the plugin wheel, kernel check (`check_qsa_fp8.py`) and stub tests.
- `arc2vllm`: byte-level expert pruning, dense requant, mask builders, the 64k load generator (`depth_load.py`) and
  vLLM metrics sampling.
- `jobs/fnx_kaggle_load`: the 192 s Kaggle load. `jobs/fnx_lanes`, `jobs/fnx_boot`, `jobs/fnx_bootlab`: the 64k
  lane measurements and the box harness they run in. `run*.sh` are entry points for our GCP box runner.
- `jobs/fnx_quality`: teacher-forced corpus builder and the KL report.
- `masks`: your prune25 converted (`keep384_jack.json`), our ARC-2 routing capture
  (`cap/routing_arc2_capture_1019.json`), and uniform / per-layer masks for 384, 340 and 256.

DP4 does not work for this model on vLLM 0.30: each data-parallel engine pins its own 47.7 GB PLE table
(4 x 47.7 GB > 188 GB host RAM). DP2 x TP2, which doubles the KV pool, is still being measured and is not in this
branch.
