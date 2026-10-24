# Son's session findings, 21-23 Oct 2026

Hand-over notes from Son's Claude Code sessions, copied here as they stood on 23-Oct. Each one is current as of its
date, and later runs may supersede it. Paths like `D:\codex-work\...` are on Son's PC.

| Note | Date | What |
|---|---|---|
| [27b-serving-levers.md](27b-serving-levers.md) | 22-Oct | 27B on 4x L4 (vLLM 0.30): every serving lever ranked on eval120. Recommended: `n32ret_kvmax` (bigger KV pool, lossless, +8.1% steady tok/s) |
| [fn-moe-repair.md](fn-moe-repair.md) | 22-Oct | Flash-Next MoE prune-and-repair loop (512 to 256 experts per layer): code, round-1 status, booting FN on RTX PRO 6000 |
| [fn-tail-time.md](fn-tail-time.md) | 22-Oct | Flash-Next v6 after its first pass: about 2 h idle at the end; continuing capped outputs as a proposal, plus a ~$5 box to measure it |
| [arc2-runs-api.md](arc2-runs-api.md) | 21-Oct | The runs-publishing API (client `tools/arc2runs/arc2runs.py`, doc `docs/RUNS_API.md`). Its status lines are as of 21-Oct |
| [fn-throughput-kv.md](fn-throughput-kv.md) | 23-24 Oct | Flash-Next on 4x L4: eval120 at 48 / 56 / 64 lanes with top-64 logits + P2P + KV levers (48 lanes: 18.7 solved/h, 864 steady tok/s vs the same-day control's 16.0/h, 776 tok/s; 56 lanes: 920 tok/s, same solves; 64 lanes: KV-bound, 23 preemptions, 13.3/h), the KV census and a block-packing waste fix (+5.9% pool). 24-Oct: REAP-256 + MTP-1 at 64 lanes is the best FN setup (1,060 steady tok/s, 21.3 solved/h); lossless indexer sharding (+10.4% pool) pays only at the 80k cap (22.0 solved/h with it vs 20.0 without); rolling-window test at the 64k cap (compressed context solved 2 / 35, 4 with a forced answer, vs 5 / 7 with full context: keep the 80k cap). Per-output CSVs beside it |
| [arc2-jobs-on-demand.md](arc2-jobs-on-demand.md) | 23-Oct | arc2-jobs `--on-demand` / `--prefer-us`; why Jack's first on-demand job never ran (no on-demand 4x L4 capacity, plus a dispatcher bug) and the fix |
