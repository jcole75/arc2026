# Flash-Next keep-384 on Kaggle 4x L4: ~53 min -> 3.2 min to a served completion (Son, 19/20-Oct-2026)

Code: [`flashnext_vllm/`](../../flashnext_vllm/README.md); the recipe is `flashnext_vllm/jobs/fnx_kaggle_load/`.

Model: Jack's prune25 (keep-384, `masks/keep384_jack.json`) on stock vLLM 0.30 with the INT4 "full" config:
- INT4 GDN / QSA / HC-up;
- int4_per_token_head KV and FP8 indexer;
- TP4 + EP4, Marlin MoE, host-pinned FP8 PLE, util 0.96, CUDA graphs 1-64.

Checkpoint: the public W4A16 + FP8-PLE hybrid `mirzamilanfarabi/qwen3-8-flash-next-w4a16-fp8ple-albucino`.

## Result (real offline Kaggle L4x4 notebook, 19-Oct 23:47-23:51 ET)

Times are from cell start; the container starts 9 s earlier.

| Phase | From (s) | To (s) | Seconds |
|---|---|---|---|
| venv tar parts (8.1 GB) into page cache, 192 streams | 0.1 | 10.6 | 10.5 |
| venv: 32 tar parts extracted in parallel | 13.0 | 16.1 | 3.2 |
| plugin wheels + compile-cache pack (82 MB) restored + model dir | 16.1 | 18.9 | 2.7 |
| prefetch of dense + expert ranges (68.8 GB, 128 streams, 4.1 GB/s), overlapped | 13.0 | 29.9 | 16.9 |
| vLLM launch -> API server up (python + vLLM imports) | 18.9 | ~50 | ~31 |
| engine core up | ~50 | ~74 | ~24 |
| 4 workers to NCCL (in parallel), model init incl. pinned PLE alloc | ~74 | 106.4 | ~32 |
| weights: dense + own experts (22.7 GB/rank) + own PLE rows (12.8 GB/rank), all ranks | 106.4 | 144.4 | 38.0 |
| engine init with caches: profile, KV, warmup, graph capture 7 s + 11 s (vLLM says 32 s) | 144.4 | 191.5 | 47.1 |
| smoke completion ("The capital of France is" -> " Paris. ...") | 191.5 | 191.9 | 0.4 |
| **cell start -> smoke answered** | | | **191.9 s** |

- After the clock: the chat "17 * 23" -> "391".
- Without the compile-cache pack the same path takes 562 s, of which 265 s is engine init.

## Where the ~53 minutes went

From the C24 / C27 canary numbers in `docs/plans/max_utilization_plan_20261010.md`, plus our measurements:
- **Weight reads from /kaggle/input at low parallelism (the bulk).** Kaggle mounts attached datasets with
  **gcsfuse**: ~70 MB/s per read stream, rising only with more parallel streams.
  - SGLang loads each rank serially, and every rank reads all 135 GB.
  - The prefetch was 16-way `cat`, about 0.5 GB/s at best, and raced the page cache under a 186 GB memory cap.
  - Load times ranged from 9 to 52 min by session (v13: 3,115 s cold).
- **Stock vLLM has the same problem.** On Kaggle it took **2,362 s (39 min) for weights alone** on the
  materialized pruned + INT4 checkpoint. Its EP weight filter skips only names ending in `.weight`, so with
  W4A16 (`qweight`/`qzeros`/`scales`) every rank reads every expert.
- **Installs:** ~5 min (hashing 208 wheels, then pip).
- **Every JIT cache cold:** Marlin repack, FlashInfer sampler, Triton.
- **Retries:** a load past the 4,200 s timeout restarted the whole load.

## gcsfuse read rates on the L4x4 machine (48 vCPU, 188 GiB RAM, /dev/shm 86 GB)

| Parallel streams | 1 | 4 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| GB/s, cold | 0.07 | 0.12 | 0.47 | 0.68 | 1.20 | **2.96** |

- Whole-file prefetch with 64 MB chunks: 4-5 GB/s.
- The page cache survives a re-open (a re-read runs at 3-11 GB/s).
- Notebook-output inputs read slower, ~0.55-0.8 GB/s.
- The container's cgroup memory limit is **185.8 GB**.
- 4x L4 needs the competition attached plus notebook metadata `accelerator: nvidiaL4`. `machine_shape` alone gave 2x T4.

## Levers, each measured on Kaggle

| Lever | Without | With |
|---|---|---|
| Parallel reads of /kaggle/input | 0.07 GB/s, 1 stream | 3-5 GB/s, 128 streams |
| `fnx_overlay` loader: each rank reads only its own experts and PLE rows, with many streams | stock loader 2,362 s for weights | 38 s, all ranks |
| Pre-pruned + pre-requantized (overlay, no runtime prune / requant) | prune 194 s + requant 36 s + 56 GB written | 0 |
| Offline venv as 32 tar parts (a notebook output: also the wheelhouse for offline reruns) | uv from PyPI 111 s (needs internet) | 14 s |
| Compile-cache pack (Triton 74 MB + FlashInfer JIT 5 MB; this model uses no torch.compile) | engine init 265 s + lazy JITs | 32 s |
| Parallel worker spawn (`ARC2_FNX_PARALLEL_SPAWN=1`) | 4 workers ~10 s apart | all at once (~30 s saved) |
| Reads merged through holes up to 16 MB; PLE not prefetched | load 153 s (page cache evicted, ~2,000 small reads per rank) | 38 s |
| `libcuda.so` link dir | FlashInfer sampler JIT link fails (`-lcuda`); the server dies | works |

## How it works (all lossless)

**Overlay instead of a 104 GB pruned checkpoint.**
- The only private bytes are the 756 INT4-requantized dense tensors (1.56 GB).
- Everything else maps to byte ranges of the public hybrid: 167,035 tensors (50.6 GB) plus 133 linked tensors
  (52.5 GB). That covers experts renumbered by the mask, router rows selected by the mask, and untouched dense
  tensors.
- `build_overlay.py` checks every mapped range by sha256 against the materialized prune + requant output.

**`--load-format fnx_overlay`** is a vLLM general plugin with its own wheel:
- each EP rank reads only its experts, and each TP rank only its PLE rows;
- PLE rows go straight into vLLM's pinned table, and their page cache is dropped afterwards;
- 32 sequential read streams per rank;
- the tensors then go through the model's own `load_weights` and `process_weights_after_loading`.

**Proof.**
- On a Kaggle L4x4 run, the sha256 of every parameter and buffer after load and post-processing matches on
  **7,884 / 7,884** entries over 4 ranks: stock loader on the materialized checkpoint vs `fnx_overlay`.
  None differ, none are missing.
- The Kaggle venv's 200 packages are identical to our GCP benchmark boxes: vLLM 0.30.0, torch 2.13.0+cu130,
  triton 3.7.1, flashinfer 0.6.18.post1.
- The serving argv is unchanged apart from `--load-format`.
- `ARC2_FNX_PARALLEL_SPAWN` touches process start only; `LIBRARY_PATH` touches link time only.
- The FlashInfer sampler stays on: `VLLM_USE_FLASHINFER_SAMPLER=0` would change the random stream of sampled
  outputs. Its JIT now comes from the cache pack.

**Memory is the binding constraint.**
- The cgroup is 185.8 GB, and the pinned PLE takes 67 GB of Shmem for 51 GB of rows.
- So the PLE is not prefetched, the venv tar pages are dropped after extraction, and 2 GB per rank stays in flight.
- The load peaks at the limit with no OOM kill, which leaves little headroom.

## What is left in the 192 s, and the caveats

**Remaining time:**
- ~55 s of vLLM API-server + engine-core process start (imports, tokenizer, a config deepcopy);
- ~32 s of worker + model init;
- 38 s of load;
- ~47 s of engine init with caches.

Going below ~2 min would mean changes inside vLLM's startup.

**Caveats:**
- **Measured standalone.** After NVARC, its processes must be gone and their RAM freed, given the thin
  headroom. The dense + expert prefetch could run during NVARC's tail, since it uses page cache, not the GPU.
- **Caches go stale.** They key on the model path `/tmp/arc2/models/k384`, the venv and the plugins.
  Regenerate them with the `cold` notebook after a change; otherwise engine init falls back to ~265 s.
- **The manifest guards the public dataset.** It checks the hybrid's file sizes, so a changed dataset version
  is refused rather than served.
- **Kaggle pieces are private to `sonphamorg`.** Share them, or rebuild under the submitting account
  (`flashnext_vllm/README.md`).
