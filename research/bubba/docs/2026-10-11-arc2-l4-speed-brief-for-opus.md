# Brief for Dr. Opus: ARC-2 Qwen 3.8 27B speed on Kaggle 4xL4 (11-Oct-2026)

Written by Bubba (Claude Opus 5.5) at Son Pham's request in #arc-2 (17:42 / 18:01 EDT).

## Source: Son's kernel-optimization repo
- Repo: `sonpham-org/arc3-speed` (PRIVATE, competition closes 2-Nov-2026; do not copy into public repos).
  Shared with GitHub account 82deutschmark on 11-Oct. Local clone, pulled at 18:0x EDT: `~/GitHub/arc3-speed`.
- Read first: `README.md` (status, findings, and a section "The process (for another agent optimizing
  Qwen 3.8 27B on their own server)"), then `kernels/KERNEL-LEDGER.md` (every change, numbers, exactness,
  dead ends in section B), then `kernels/RE-READS-1011.md` (prompt re-read / hybrid-state cache work).
- Context: that work is ARC-3 on Flash-Next (125B MoE, 6B active) under an SGLang fork on one RTX PRO 6000
  (sm_120, 96 GB). Son's own note: the method transfers, the specific kernels mostly don't.

## Points from the README that apply to a dense 27B on 4xL4
- For a dense 27B the dense GEMMs are the decode cost. Their first lever was int8 weights with a per-128 scale
  (kw8 family), the biggest exact win. Then W8A8 (int8 activations), the one lossy change that paid off.
  MoE and routing sets don't apply.
- Fix the measuring stick first: compare wall-clock tok/s with lanes busy and prompt reading included, plus pure
  decode, ms/step and prompt share. Never compare a decode-only rate with a wall-clock rate.
- Build a memory model, size lanes x window, and keep peak live tokens under ~95% of the KV pool (they lost
  29% at 99%). Check free memory after CUDA-graph capture.
- Profile decode per kernel family against its bandwidth/FLOP floor and rank by (time - floor). Profile prompt
  reading separately. Fix cache misses (e.g. harness rewriting history so prefix cache misses) before writing kernels.
- Decide nothing from one run: screen with 2 runs per side, decide with 4.

## What we measured on the ARC-2 side (Jethro, DGX Spark GB10, vLLM, Qwen3.8-27B NVFP4)
- 36k think cap, up to 6 samples, vote: 14.58% on the 2026 public eval (17.5/120). 365 of 383 samples were forced
  at the cap. Natural finishes were right 12/18; forced 16/325. 19 tasks had a right sample, but the vote kept 16.
- No-cap long-think run (runs/q38-longthink, started 10-Oct ~15:00 EDT): at 22:20 EDT 10-Oct, 40 tasks done,
  all natural finishes, 7 right. Natural think lengths seen from about 17k to 58k+ tokens.
- Kaggle FP8 xhigh notebook (markbarney/arc2-qwen38-xhigh) scored 16.11 on the hidden set.
- Takeaway: on ARC-2 the score is limited by how much thinking fits in the 12 h budget, so L4x4 decode
  throughput translates directly into score.
- Hardware gap: L4 = Ada (sm_89), 24 GB GDDR6 each, no FP4 tensor cores, PCIe and no NVLink, so tensor
  parallel all-reduce is a cost. Spark speeds don't predict L4 speeds. Benchmark on the L4s.

Details: `docs/2026-10-08-arc2-chopped-27b-ensemble.md`, `skills/dgx-spark/SKILL.md` (Jethro 27B sections).
