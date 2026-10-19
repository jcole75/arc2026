# Flash-Next on Kaggle 4×L4 — handoff for Son (2026-10-19)

Goal: get **Qwen3.8-Flash-Next with 25% of experts pruned (prune25)** serving fast enough on Kaggle's 4×L4 to replace
the Qwen3.8-27B in our entry. Accuracy is no longer the question; **L4 throughput is.** Nothing Flash-Next has been
submitted to the leaderboard yet.

Detailed sources (read in this order if you want depth): `docs/experiments/flash_next_reassessment_20261011.md`,
`task_c23c_20261015.md` (SGLang desk study), `task_c24_20261016.md`, `task_c26_20261016.md`, `task_c27_20261017.md`,
and the Flash-Next sections of `docs/plans/max_utilization_plan_20261010.md` (search "Flash-Next", "C24", "C27").

## 1. Why it is worth it

Same 172 public-eval outputs, attempt 1, xhigh reasoning, run on a GH200 and truncated at each token cap (tokens spent
are nearly equal per pair, so this is solves per token):

| Cap | Flash-Next prune25 | Qwen3.8-27B | Flash-Next unpruned |
|---|---|---|---|
| 48k | 47 | 42 | 50 |
| **64k** | **64** | **53** | 63 |
| 80k | 71 | 60 | 77 |
| 100k | 75 | 63 | 83 |

A second prune25 seed on 115 shared outputs agrees (47–49 vs 41 at 64k). Deeper pruning hurts: dev40 (40 outputs)
unpruned 23, prune12.5 25/17 (two seeds), prune25 22, prune37.5 19, prune50 12 (reasoning collapses); 27B 20.

**Break-even:** our Kaggle run is coverage-limited (the 27B never reaches all 240 hidden tasks), so Flash-Next wins if
`(its solves per token) × (its L4 tok/s)` beats the 27B's. With a ~20% per-token edge, prune25 needs **≥ ~0.82× the
27B's L4 throughput at the same cap**. The 27B does ~360–490 tok/s aggregate on L4 at a 100k cap (n16–n24); its
64k-cap / 24-stream number is being measured now (tonight's entry).

## 2. Where it stands on L4

Best accuracy-viable configuration so far (`scripts/c24_sglang_canary.py` ~L990–1020):
- **Stock SGLang 0.5.21**, TP4 + **EP4** (EP is required with TP4), RadixArk NVFP4 checkpoint with **physical prune25**
  (experts removed in the loader, router rows sliced: `scripts/c24_sglang_prune.py`), FP8 e4m3 KV, BF16 mamba/GDN state,
  pinned host FP8 PLE (per-layer embedding table, 51 GB in the RadixArk build), Triton GDN, Marlin MoE, mem-fraction
  **0.90**, page 64, radix cache off, prefill chunk 2048, decode CUDA graphs only (`--disable-prefill-cuda-graph`: the
  QSA indexer calls `.tolist()` during capture).
- KV pool ~582k FP8 tokens; resident tensors 15.27 GiB/rank after the C26 repack fix (stock SGLang keeps 1.32 GiB/rank
  of unused swizzled scales).

Measured on Kaggle L4 (all at the old ~100k+ context):

| Config | Resident streams | Aggregate tok/s |
|---|---|---|
| prune25, no MTP, 4 / 8 offered | 4 / 6 | 131 / 163 |
| prune25, MTP-3 | 3 | 152 (53–68 per stream) |
| prune37.5, MTP-3 | 6–8 | 254–288 peak |
| prune50, MTP-3 | 8 | 327–333 (but prune50 is inaccurate) |
| prune50, top-5 routing, no MTP | 8 | 243–252 |

Measured on vast 4×L4 with vLLM 0.30 (C19, unpruned, PLE CPU offload): 94–120 tok/s without MTP, slower with MTP
(45% acceptance). vLLM's QSA path also rejects FP8 KV. SGLang is the better stack.

**Bottlenecks as we understand them:**
1. **KV residency.** ~6.9 KB per token per rank; at ~78k-token contexts only ~6–8 streams stay resident, and MTP's
   draft KV/state cuts that further (MTP-3 at mem 0.90: 5 slots).
2. **Per-step overhead.** Per-stream decode stays ~30 tok/s regardless of prune depth or top-k: host PLE gathers,
   hybrid attention/GDN kernels and TP sync dominate, not expert compute. That is why aggregate speed tracks the number
   of resident streams.
3. **MTP depth** is capped at 3: QSA's compression ratio of 4 limits verify tokens (MTP-6 → NotImplementedError).
   Acceptance on SGLang is good (accept length 2.9–3.7), roughly doubling per-stream speed.
4. **Cold start**: 9–52 min on Kaggle to load the 135 GB public model (206 shards); 16-way shard prefetch helps.

## 3. The new idea to test first: lower cap → more resident streams

The 27B work showed the cap can drop to 64k cheaply (it keeps ~84% of solves for ~80% of tokens), and prune25 keeps
its edge at 64k (table above). For Flash-Next this attacks bottleneck 1 directly: a 64k cap (+ ~5k prompt) instead of
~100k+ context should raise residency from ~6 toward ~10–13 streams on the same ~582k pool (average context is well
below the cap), and with per-step overhead dominant, aggregate tok/s should scale with resident streams.

Suggested first experiment (one Kaggle L4×4 canary, ~1 h):
- Start from the C27 MTP canary builder (`scripts/build_c24_sglang_notebook.py --mask configs/flashnext/prune25_arc2_capture_20261016.json --mask-sha256 <sha> --mtp-steps 3`)
  and set the context length to ~70k and `max_running_requests` to 10–14 (and try MTP-0 with 14–16).
- Drive it with long generations (the canary's direct client with the 64k cap) and record **sustained** aggregate tok/s
  over ≥30 min after the pool fills, preemptions/retractions, and accept length.
- Gate: ≥ ~0.82× the 27B's same-cap L4 number (we'll have the 27B 64k/n24 figure from tonight's entry; ~370–450 tok/s
  expected). If it passes, the full entry is `build_notebook.py --llm flashnext-sglang` (below) with the same settings.

Also worth trying, roughly in order of expected payoff:
- **Admission control instead of a hard stream limit**: over-provision requests and only admit new ones while KV usage
  is below a high-water mark (we built this for the 27B client: `scripts/patch_direct_admission.py`; SGLang exposes
  token usage on its metrics endpoint too). Avoids SGLang retracting/recomputing long requests when the pool fills.
- **Intel INT4 g128 target** (`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`): desk estimate ~11 vs 9 resident streams.
- **Prune the host PLE table** to the tokens ARC prompts actually use: cuts load time and host RAM, not decode speed.
- **TP4-aware FR-Spec** (1–3 days by the C23c estimate) and SGLang's compact-replay SSM spec option.
- Closed already: top-k reduction (ARC-3 measured −13% quality at top-8, −30% at top-6); prune50 + distillation can't
  beat the residency bound in time.

## 4. Pruning: how the masks were made

- **Capture** (`scripts/c23_flashnext_capture_driver.py`, `c23_flashnext_routing.py`): a hook after `select_experts` in
  the GH200 vLLM Marlin runner records the natively selected expert IDs and weights on prefill and decode tokens.
  Data: 60 ARC-2 **training** tasks (`configs/flashnext/c23b_training60_20261015.json`; 48 for ranking, 12 held out),
  xhigh, 24k-token cap. 408k routed tokens; held-out routing mass on dropped experts ≈ 1–4% per layer.
- **Ranking** (`scripts/c23_flashnext_prune.py`): per layer, rank experts by routing mass, then count, then ID; drop the
  lowest. Masks (`configs/flashnext/`): `prune25_arc2_capture_20261016.json` (sha 036eb8cf…), `prune375_…` (af6f07e7…),
  `prune50_…` (09b2b4c8…); `prune12_csaky_20260928.json` is a public mask (e625b8b6…).
- The MTP draft model is pruned to 384 experts with the target's **layer-47** keep-list (`scripts/c27_sglang_mtp.py`).
- On the GH200 we mask router logits (−inf), which saves no memory; on L4 the loader removes experts physically.
- Masks are task-family specific (ARC-3 found our ARC-2 mask hurt ARC-3). A capture on more/longer ARC-2 traffic
  (e.g. 64k-cap traces) might let prune37.5 hold accuracy — untested.

## 5. Building and running

- **Speed/accuracy canaries:** `python3 scripts/build_c24_sglang_notebook.py [--mask F --mask-sha256 H] [--topk N] [--mtp-steps 0|3] [--bundle-dir D]`
  (built examples: `notebooks/arc2026-flashnext-sglang-l4-canary-20261016.ipynb`, `…-mtp-l4-canary-20261017.ipynb`).
- **Submission notebook (NVARC + Flash-Next):** `python3 scripts/build_notebook.py --llm flashnext-sglang --llm-streams N --max-context C --sglang-batched-tokens 2048 --kv-dtype fp8_e4m3 [--prune-mask F --prune-mask-sha256 H] --dry-run --compare <nb>`
  (module `scripts/notebook_flashnext_sglang.py`; built example `notebooks/arc2026-nvarc38-flashnext-sglang-v030-20261016.ipynb`).
  It currently forces `direct_max_tokens=102400`; add a cap option before using 64k.
- **Known bug to fix first:** `scripts/notebook_flashnext_sglang.py:164` sets `mem_fraction_static=.97`. At 0.97 the
  v9 canary OOMed in CUDA-graph capture; the canaries moved to **0.90**. The submission builder was never updated.
- Doc inconsistencies you may hit: the builder docstring says the default mask is prune12, the code defaults to
  prune25; `task_c27` says all 512 draft experts remain, the code prunes the draft to 384.

Kaggle inputs (attach to the notebook):
- Model `keithtyser/qwen3-8-flash-next-nvfp4/PyTorch/radixark-modelopt-fp4/1` (public, 135 GB) and drafter
  `dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1` (public).
- SGLang wheelhouse `jcole75/c24-sglang-0-5-21-cu130-py312-sm89` (private; 208 wheels incl. an FA2 2.8.3 build for
  sm_89 — FA4's head-256 tile does not fit L4). Ask Jack for access.
- Kaggle-specific fixes already in the canary builder (v1–v14): competitions mount path, `venv --without-pip`, caches
  under `/tmp`, unversioned CUDA `.so` symlinks + `libcuda.so`/`LIBRARY_PATH`, in-place repack, mem 0.90, no prefill
  CUDA graphs, 16-way shard prefetch.

## 6. Practicalities

- **Kaggle quota:** an L4×4 session burns ~4 h of the 60 h weekly quota per hour. A 1 h speed canary ≈ 4 h of quota.
  Cold load is a large share of every run.
- **GH200 accuracy runs** (Jack's shared GH200, used with the ARC-3 effort) are run by Jack's ARC-2 session; the
  prune25 seed-3 eval120 run is queued tonight. The GH200 Flash-Next checkpoint is ARC-3's copy, mounted read-only.
- Coordinate entries through Jack: one submission per UTC day for the team; the current entry plan is in
  `docs/SUBMISSION_LEDGER.md`.
- Contacts in the repo: `README.md` (current approach), `docs/plans/team_l4_sweep_plan_20261018.md` (team compute plan).
