<!--
Author: Claude Opus 5.5 (Bubba)
Date: 11-October-2026
PURPOSE: Standing program for the ARC-2 TPS autoresearch loop (Son Pham's ask, #arc-2, 11-Oct 20:50 ET).
A scheduled agent runs every 30 minutes, reads this file and LEDGER.md, does ONE iteration, writes the ledger.
SRP/DRY check: Pass - single program file; ledger is separate; reuses tools/kaggle/kaggle_gpu_hours.py and the
kaggle-browser skill instead of new tooling.
-->

# ARC-2 TPS autoresearch: Qwen3.8-27B on Kaggle 4xL4

## Goal (Son Pham, 11-Oct-2026)
Push decode throughput of our ARC-2 Kaggle notebook on 4xL4 toward **1,000 tokens/s overall** (wall clock,
lanes busy, prompt reading included) at **long ARC thinking contexts (60k-130k)**, without hurting answers.
Faster decode = more thinking per puzzle inside the 12 h budget. On Jethro, uncapped thinking took the public eval
from 14.6% to 19% (and 22 puzzles never got a turn). Son expects ~1,000 TPS to get us to around 40.
Alternative models are allowed if they beat Qwen3.8-27B on score per hour.

## Read first, every tick (cheap: skim if unchanged since last tick)
1. `LEDGER.md` in this folder: what's been tried, numbers, what's running, what's next.
2. Son's suggestion list and method: `~/GitHub/arc3-speed` (private; `git -C ~/GitHub/arc3-speed pull -q` each tick).
   README.md ("What we learned", "The process", "Traps"), kernels/KERNEL-LEDGER.md. If Son adds a new note or
   suggestions file there, it outranks this file's ordering. Full improvement list (README + KERNEL-LEDGER +
   RE-READS, verbatim) is copied into `REFERENCE-arc3-speed.md` in this folder. Every set also has its own
   `kernels/<set>/README.md` in the repo with the patch and checks; read the one you're porting.
3. `~/bubba-workspace/docs/2026-10-11-arc2-l4-speed-brief-for-opus.md` (context + Jethro numbers).
4. Baseline notebook: markbarney/arc2-qwen38-xhigh (scored 16.11). Local copy and logs:
   `/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2/ours/qwen38-xhigh/`. Its save-run log: vLLM 0.19,
   TP4, FP8 weights, FP8 KV, max_num_seqs 16, TRITON_ATTN, async_scheduling off, MTP k=6 with mean acceptance ~5,
   381 tok/s overall on SHORT low-thinking prompts (~4.8 steps/s, far below the 4xL4 bandwidth floor, so it's
   overhead-bound: PCIe all-reduce, sequential MTP draft passes, attention backend, launch gaps).
5. Kaggle mechanics: `~/bubba-workspace/skills/kaggle-browser/SKILL.md` (CLI pushes can land on the wrong GPU:
   always confirm 4x L4 in the first minutes of the log). Hours runbook: `~/bubba-workspace/docs/kaggle-gpu-hours.md`.

## One iteration (do exactly this, then stop)
0. **Lock.** If `LOCK` exists in this folder and is under 90 minutes old, another tick is still working: answer
   `NO_REPLY` and stop. Otherwise write `LOCK` with the time, and delete it when you finish (even on failure).
1. **Hours check.** `/Users/macmini/.kaggle-venv/bin/python3.13 ~/bubba-workspace/tools/kaggle/kaggle_gpu_hours.py`.
   Budget (the Boss, 11-Oct 21:22, supersedes earlier): **markbarney ONLY, and only its "spendable now" hours above
   the ARC-2 submission reserve.** Do NOT use sonphamorg (Son's hours are needed for ARC-3) or scizical (Ronen, not on
   ARC-2). If nothing is spendable: log it, post one line saying the loop is paused until the Friday refresh, then
   stop (post that only once; later ticks stay silent).
   12-Oct (the Boss): reserve cut from 24 h to 14 h on markbarney for a bigger speed budget (about 14 h spendable
   this week; still markbarney ONLY). Get the most from each run: one server start, then several measurements in
   the same run where the change allows it (startup is ~16 min of a 40-min run). Jethro is NOT for speed tests any
   more: it does accuracy checks of lossy changes, run by the Opus session in autoresearch-arena (arc2/docs).
2. **Is a bench run live?** At most ONE bench run at a time across all accounts. If one is running and under its
   internal cap + 5 min (the cap is in the ledger's "Running now"; 40 min for the bench builder's default), just note
   it in the ledger and stop (Kaggle serves no log while a run is live; the notebook's gate cell kills itself on a
   wrong card). If it's past that, it's a waste: cancel it.
3. **Harvest** any finished run: overall tok/s, pure decode tok/s, ms/step, MTP acceptance length, lanes, KV dtype,
   context lengths measured at, startup time to first token, and an answer-sanity check (parsed answers, and for
   lossy changes a correctness comparison on a fixed small task set vs the baseline). Write one ledger row.
4. **Profile, then pick the next experiment (Son, 11-Oct 20:55: every loop).** Every bench run must also capture
   a time profile of the current best: a torch profiler window over ~30 decode steps at the target lanes and long
   context (per-kernel-family ms/step, wall vs GPU busy/idle, kernels per step, all-reduce/NCCL time, MTP draft vs
   verify time), plus prompt-read time, plus startup phases (weight load, compile/graph capture, warmup, first token).
   Write the breakdown into the ledger's "Profile" section. For each bucket, estimate its floor (bytes / bandwidth
   or FLOPs / peak), rank buckets by (time - floor), and pick the change that targets the BIGGEST removable bucket.
   The list below is a menu, not an order. The profile decides. One change per run against the current best:
   - Measuring stick first, under REAL CONDITIONS (Son, 11-Oct 21:00): each bench is the actual submission-style
     pipeline on Kaggle 4xL4: the real notebook's server, real ARC-AGI-2 eval puzzles (public set), real xhigh
     thinking at full lane count, timed from kernel start. It reports startup phases (to first token), then overall
     tok/s once lanes fill and as contexts grow past 60k and 100k. Synthetic long-prefill probes are only a
     supplement for profiling, never the headline number.
   - KV cache 4-bit K and V (Son: "start with K4V4"), then KV dtype / lane / window sweeps on score-neutral settings.
   - MTP depth sweep (k=3..8) at long context; acceptance vs cost per draft pass.
   - Overhead: CUDA graphs on, async scheduling on, attention backend (FlashInfer vs Triton vs FlashAttention on
     sm_89), custom all-reduce / NCCL settings over PCIe, TP4 vs TP2x2 / pipeline split, chunked prefill size.
   - Weights: int8 per-128-scale (Son's kw8) and W8A8 on Ada, Marlin W4A16, FP8 variants; prove exactness or
     drift per the arc3-speed process.
   - Startup: compile-cache restore, weight load speed (disk-bound), skip unneeded warmups.
   - Alternative models only after the Qwen path is mapped, compared on score per GPU-hour.
5. **Launch it**: build the variant notebook by script (never hand-edit the shipped notebook), push it as its own
   kernel (slug `markbarney/arc2-tps-bench`), with a hard internal time
   limit of ~30 min so a bench never burns more. Confirm 4x L4 in the first log lines.
6. **Ledger + memory.** Update LEDGER.md (table row, "running now", "next up"). On any NEW BEST or real finding,
   write a provenance event: `python3 ~/bubba-workspace/memory-system/toolMemorySystemWithProvenance.py remember
   --stream-id project:arc3 --payload-type research.finding --payload "..." --actor-id bubba --actor-type agent
   --source-system cli`.

## Rules
- Son's method, verbatim: "No vague theories. Measure, profile, and attack the areas of largest gains. Rinse and
  repeat." Every claim in the ledger is a measured number from a real Kaggle 4xL4 run.
- Startup is a target too. Every run logs its startup phases, and startup wins count like decode wins.
- Never touch the submission notebooks (arc2-public3389-plus, arc2-qwen38-xhigh) or spend a competition submission.
  Shipping a faster notebook to a real submission is the Boss's and Son's call. Bring it to #arc-2 when the ledger
  shows a clear win.
- Decide nothing from one run: screen on 1-2, confirm a new best with a second run before calling it.
- Big local files go under `/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2/tps-bench/`, never the internal drive.
- Jethro (DGX Spark) is a different chip (Blackwell, unified memory, KV-bandwidth-bound at long context). Its
  numbers don't predict L4. Don't use Jethro for this loop.

## Output of a tick (this text is posted to Discord #arc-2)
- If the tick produced a NEW BEST, a finished experiment worth knowing, or a blocker a human must fix: post 2-5
  plain sentences in Bubba's Southern voice: what was tried, overall tok/s before and after, and what's next.
  Son is technical, so tok/s numbers are fine; no code, no paths, no hashes.
- Otherwise (a run still going, nothing new) your entire final answer is exactly `NO_REPLY`.
- Write NO progress narration while working ("startin' the tick", "checkin' X"). Every line of text you write gets
  posted to Discord. Work silently with tools and write text only once, at the end.
