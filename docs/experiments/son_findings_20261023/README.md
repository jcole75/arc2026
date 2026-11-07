# Son's session findings, 21-23 Oct 2026

Hand-over notes from Son's Claude Code sessions, copied here as they stood on 23-Oct. Each one is current as of its
date, and later runs may supersede it. Paths like `D:\codex-work\...` are on Son's PC.

| Note | Date | What |
|---|---|---|
| [27b-serving-levers.md](27b-serving-levers.md) | 22-Oct | 27B on 4x L4 (vLLM 0.30): every serving lever ranked on eval120. Recommended: `n32ret_kvmax` (bigger KV pool, lossless, +8.1% steady tok/s) |
| [fn-moe-repair.md](fn-moe-repair.md) | 22-Oct | Flash-Next MoE prune-and-repair loop (512 to 256 experts per layer): code, round-1 status, booting FN on RTX PRO 6000 |
| [fn-tail-time.md](fn-tail-time.md) | 22-23 Oct | Flash-Next v6 after its first pass: about 2 h idle at the end; continuing capped outputs, as a proposal. The box measuring it rescued 17 of the h2h's 75 capped outputs (23%): 15 of 32 that stopped on their own were right, only 2 of 43 forced answers |
| [fn-levers-1022.md](fn-levers-1022.md) | 22-23 Oct | Flash-Next lever ledger. Every eval120 arm (base, stack48, FP8 KV, budget forcing, the skip-1..4 sweep, pause-in-place, the 3-hour head-to-head), the fixed-lane kernel screens and the targets30 gates |
| [fn-compute-levers-1023.md](fn-compute-levers-1023.md) | 23-Oct | Flash-Next decode-step communication and kernel levers: NCCL protocol and transport facts, P2P, top-64 logits, indexer retune, fused router, measured per arm |
| [fn-tps-levers.md](fn-tps-levers.md) | 22-Oct | The ranked Flash-Next tok/s plan built from the 22-Oct step profile and the ARC-3 kernel thread's measurements (ideas only, no ARC-3 code): communication, memory for lanes, kernels, lossy gates |
| [arc2-runs-api.md](arc2-runs-api.md) | 21-Oct | The runs-publishing API (client `tools/arc2runs/arc2runs.py`, doc `docs/RUNS_API.md`). Its status lines are as of 21-Oct |
| [fn-throughput-kv.md](fn-throughput-kv.md) | 23-24 Oct | Flash-Next on 4x L4: eval120 at 48 / 56 / 64 lanes with top-64 logits + P2P + KV levers (48 lanes: 18.7 solved/h, 864 steady tok/s vs the same-day control's 16.0/h, 776 tok/s; 56 lanes: 920 tok/s, same solves; 64 lanes: KV-bound, 23 preemptions, 13.3/h), the KV census and a block-packing waste fix (+5.9% pool). 24-Oct: REAP-256 + MTP-1 at 64 lanes is the best FN setup (1,060 steady tok/s, 21.3 solved/h); lossless indexer sharding (+10.4% pool) pays only at the 80k cap (22.0 solved/h with it vs 20.0 without); rolling-window test at the 64k cap (compressed context solved 2 / 35, 4 with a forced answer, vs 5 / 7 with full context: keep the 80k cap). Per-output CSVs beside it |
| [arc2-jobs-on-demand.md](arc2-jobs-on-demand.md) | 23-Oct | arc2-jobs `--on-demand` / `--prefer-us`; why Jack's first on-demand job never ran (no on-demand 4x L4 capacity, plus a dispatcher bug) and the fix |

## Per-output CSVs

One row per test output: `task, test_index, finish, completion_tokens, parsed, correct, cells_wrong`. An empty
`finish` means the output didn't complete inside the run's window. The numbers for each run are in
[fn-levers-1022.md](fn-levers-1022.md) and [fn-throughput-kv.md](fn-throughput-kv.md).

**eval120 runs: 172 outputs, 90 minutes, client concurrency = lanes + 1.** Rows are Flash-Next keep-340 with INT8
dense on DP2 x TP2 + EP4 unless noted. "stack" means `int8-skip4-fuse-lmh8-hcd-embed-mix`, the v6 config.

| File | Run |
|---|---|
| `fn-perout-e120-base.csv` | INT8 control, 34 lanes |
| `fn-perout-e120-tb60k.csv` | INT8, 34 lanes, thinking budget ~60k (budget forcing) |
| `fn-perout-e120-stack48f.csv` | stack, 48 lanes (the v6 config) |
| `fn-perout-e120-stackfp8f.csv` | stack + FP8 KV and fp32 SSM state, 30 lanes |
| `fn-perout-e120-skip3.csv`, `-skip2`, `-skip1` | stack with skip-3 / skip-2 / skip-1, 48 lanes |
| `fn-perout-e120-skip4k8.csv` | stack with skip-4 capped at 8, 48 lanes |
| `fn-perout-e120-stack48p.csv`, `-stack64p` | stack + strict pause-in-place, 48 / 64 lanes |
| `fn-perout-e120-c48.csv` | stack, 48 lanes: the 23-Oct same-day control |
| `fn-perout-e120-w48m.csv`, `-w56m` | stack + top-64 logits + P2P + KV levers, 48 / 56 lanes |
| `fn-perout-h2h-stack48-cut123min.csv` | stack, 48 lanes, 3-hour head-to-head attempt cut at 123.5 min |
| `fn-perout-h2h-stack48-full180.csv` | stack, 48 lanes, the full 3-hour head-to-head (the 75 capped outputs the continue box resumed) |

**targets30 panel: 30 puzzles, accuracy gates only, not speed.**

| File | Run |
|---|---|
| `fn-perout-t30-int8-1021.csv` | INT8 dense |
| `fn-perout-t30-skip4-1022.csv` | INT8 + skip-4 |
| `fn-perout-t30-hcd-1022b.csv` | INT8 + INT8 HC down/inject |
| `fn-perout-t30-tb60k-1022.csv`, `-tb60k-1022r2` | INT8 + thinking budget 61,440, and a replicate of the same config (15 vs 10 of 30: the panel's run-to-run noise) |
