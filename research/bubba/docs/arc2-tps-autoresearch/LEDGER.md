# ARC-2 TPS autoresearch ledger (Qwen3.8-27B, Kaggle 4xL4)

Program: PROGRAM.md in this folder. Started 11-Oct-2026 ~21:00 EDT on Son Pham's ask in #arc-2.

## Running now
- **19-Oct 10:05 EDT (Bubba's helper, Claude Opus 5.5 Medium): TEAM REPO FILLED.** On Son's ask, 82deutschmark/arc-2
  (private) now has a README on main: map of Jack Cole's high-score pipeline (best 39.31 on 17-Oct: NVARC long with the
  public sorokin 4B, then Qwen3.8-27B NVFP4 direct at 16 streams, slot policy 27B first / NVARC second), his NVARC
  color-permutation bug fix and rebuilt corpus (a separate post-training track, not in the scoring notebook yet), our
  arc2/ work in autoresearch-arena, roles, Kaggle facts. Links only, no code copied. jcole75 and sonpham-org are both
  listed as collaborators (invites accepted). Jack's repo cloned read-only to the SSD at
  kaggle/arc-prize-2026-arc-agi-2/jack-arc2026 (dev branch, ~316 MB, no LFS). Still pending: merging Jack's team;
  our 16-Oct read put the merge deadline at 26-Oct, unconfirmed. No monitoring page built (scrapped).
- **16-Oct 19:08 EDT (Bubba's helper, Claude Opus 5.5): NVARC + guards ON SON'S HOURS, APPROVED.** Son said go (relayed
  by the Boss 19:06 EDT): use his expiring hours before the 20:00 EDT reset. This supersedes the 02:05 "don't use Son's
  hours without asking" line for this run only. Pushed sonphamorg/arc2-public3389-guard2 v1 (same notebook as the
  deleted arc2-public3389-guard; push folder son-guard-push/kernel2 on the SSD). No card gate cell in this notebook and
  the live log is empty while running, so the card was checked by billing: used 12.6 -> 12.9 h over ~8 min of run
  (about double wall clock, which is the 4xL4 rate). Team had no submission yet on 16-Oct UTC (last 14-Oct, 29.03).
  Registered in kaggle_runs. **Commit run COMPLETE 19:40 EDT**: log shows 4x NVIDIA L4, no tracebacks, valid
  submission.json (120 tasks, two attempts each); guard demotions on the practice set were empty (expected, the +1 was
  on the eval). **SUBMITTED 19:40 EDT (23:40 UTC 16-Oct)** with kaggle competitions submit -k
  sonphamorg/arc2-public3389-guard2 -v 1 -f submission.json, "NVARC public3389 + Kajetan-style symbolic guards (demote
  only), on Son's hours (Bubba)". Team's only entry for 16-Oct UTC. Pending; scored rerun up to ~12 h, so expect the
  score by ~07:40 EDT Sat 17-Oct. Compare with 29.44 (public3389-plus v4) and 27.22-30.97 rerun spread. No code changed.
- **16-Oct 02:05 EDT (Bubba): CANCELLED on Son's word, "I still need quota to submit".** A Bubba helper had pushed sonphamorg/arc2-public3389-guard (NVARC + guards) and sonphamorg/arc2-direct-control (built from longthink/ctrl-direct-v019-mtp6-16-son) at ~01:39 EDT. The two sessions held ~23 h of Son's quota. The API has no session id to cancel by, so both v1 kernels were deleted, which stopped them. Son is back to 17.9 h left, 0 held. **Don't use Son's hours without asking him again.** The push folders are still on the SSD (son-guard-push, longthink/ctrl-direct-v019-mtp6-16-son).
- **15-Oct 16:55 EDT: SYMBOLIC GUARDS ON NVARC — +1 puzzle offline, NOT submitted (Claude Opus 5.5 Medium, Bubba's
  helper; the Boss: "you push that"). Dr. Opus inactive.**
  - **Replay (no GPU)** of NVARC's saved candidate pools with the notebook's own ranking. Pools now on the SSD at
    kaggle/arc-prize-2026-arc-agi-2/replay/ (April 4090 run, 113 tasks of the 2025 eval; Jethro full-rest104 +
    s16idle + s4cap3600, 49 tasks of 2026). They were only in a /private/tmp scratchpad before.
  - **NVARC already does augmented likelihood rescoring** (score_aug), so that half of Kajetan's recipe is in.
  - **Guards** (Kajetan's list; demote, never drop). Chosen on the 1000 training tasks: dropped-colour guard OFF (truth
    breaks it 5.0%), the rest <=1.9%. April 38.67 -> 39.67, Jethro 11.83 -> 12.83: the SAME one puzzle (28a6681f),
    since the two sets share ~114 puzzles. No right answer demoted. The notebook's own scoring cell reproduces it.
  - **Pool ceiling 44.67 on April**; the 8 right-but-unpicked answers sit at ranks 3-11. Re-ranking has a few points
    of room at most.
  - **Built:** arc2/replay/nvarc_guard_replay.py, build_plus.py --guards -> arc2-public3389-guard.ipynb (v3 settings,
    extra pass on). Plan + next levers: arc2/docs/2026-10-15-nvarc-guards-and-next-levers.md. Pushed to
    sonpham-org/autoresearch-arena master (fast-forward from a clean worktree; the local master is diverged with
    knee commits that are not mine and was left alone).
  - **Not submitted:** one puzzle is far inside the 27-31 rerun spread. markbarney had 0.6 h spendable (refresh Fri
    16-Oct 20:00 EDT). Guards ride along with the next build that has its own reason to be submitted.
  - **Next:** offline re-ranker study on the April pools (free); offline overlap check for a Kajetan-style model;
    guards into the hybrid's NVARC half.
- **REQUESTS FROM SON, #arc-2, 12-Oct 15:26 EDT (relayed by Bubba, who is stood down; nothing done on them):**
  (1) Push the submission notebook's builder to GitHub so Son can follow it. As of 15:27 EDT,
  `~/GitHub/autoresearch-arena/arc2/kaggle_kernel_longthink/` is untracked, not committed or pushed. Push to
  **origin = sonpham-org/autoresearch-arena (Son's org), NOT the VoynichLabs fork** (the Boss, 15:28 EDT).
  (2) **Submit the notebook with the gains before 20:00 EDT today (12-Oct)**: DFlash2, plus the four-bit weights and
  cache if they hold, plus his staggered pass plan of 22, then 16, then 12 lanes for the overflow (admit22 is the
  closest build). Son and the Boss are on one Kaggle team since 15:20 EDT.
- **13-Oct 20:05 UTC: MAIN EFFORT -> HYBRID (the Boss's go, 13-Oct ~19:00 UTC). Speed is a side track now.**
  - **Plan:** arc2/kaggle_kernel_hybrid2. NVARC v4 runs first (the floor, ~31). Qwen's half switches from synth
    programs to direct long thinking with natural-first votes (hard-45: direct 12 vs programs 7). Qwen works NVARC's
    blank and unsure (share < 0.3) tasks, smallest first, on vLLM 0.31 + MTP6 16 lanes + trim + local argmax.
  - **Merge rule checked:** a verified program goes to attempt 1, and NVARC's top is always kept as attempt 2.
  - **Expected:** about +2 points at today's speed (the earlier offline replay), since Qwen gets only ~1.5-4 h after NVARC.
  - **Steps:** wire the direct mode into hybrid_driver.py, then a fake end-to-end test (test_hybrid.py), then a
    short commit check on scizical, then submit. Posted to Son 20:00 UTC.
- **13-Oct 18:40 UTC: trim + local argmax READ (arc2-longthink-mtp6-trim v2). Flat against v3 at depth, not
  submitted.**
  - Windows: 384, 332, 313, 301, 304 (<30k; mean 327 vs v3 329), then 279, 274, 274, 272, 259, 234 (30-60k; mean 265
    vs v3 263). 0 preemptions; 5/7 right.
  - **Steps are faster:** ms/step (lanes x accept / tok/s) was 154-177 at <30k vs v3's 181, and 180-191 at 30-60k vs
    v3's 198. The untrimmed 0.31 run at 16-20 lanes did 197-220.
  - **0.31's MTP acceptance is lower early** (3.2-3.8 against v3's 4.46 at <30k; equal ~3.2 at depth), which cancels
    the faster step. The trim costs no ARC acceptance.
  - **Lead:** find why 0.31's MTP accepts less early. Diff the V2 MTP path against 0.19, or check that v3's depth
    bucketing isn't flattering 0.19. Source work, not Kaggle hours.
- **13-Oct 17:35 UTC: draft-head vocab trim + local argmax (Dr. Opus).**
  - **Found in the vLLM 0.31 source:** use_local_argmax_reduction defaults to False, so every MTP guess all-gathered
    248k-wide logits across the 4 cards. Qwen3_5MTP has get_top_tokens (LocalArgmaxMixin) with d2t remapping, so the
    trim rides on the same hook. load_eagle_model() would swap in the target's full head unless the draft sets
    has_own_lm_head.
  - **Built:** arc2/kaggle_kernel_longthink/draft_vocab_trim.py (patch, installed in every vLLM process through a .pth
    hook when ARC2_DRAFT_VOCAB is set), build_draft_vocab.py (kept set: 16,384 ids, all 7,135 trace ids from 2.37M
    trace tokens plus the lowest-id ASCII tokens), and builder flags --local-argmax and --draft-vocab.
  - **Jethro smoke test** (TP=1, MTP6, local argmax on in both runs, greedy, 6 general prompts): **outputs identical
    6/6**, accept 4.28 -> 3.87 (the general prompts use tokens outside the ARC set), wall 135 -> 95 s.
  - **Kaggle:** markbarney/arc2-longthink-mtp6-trim v1 (16:53) hung before the kernel started (empty live log for 29
    min) and was cancelled at 17:22. **v2 pushed 17:23 runs normally:** trim installed, smoke test passed, evalbench
    started at 677 s (16 lanes, 60 min). Results ~18:36 UTC. Compare with v3's depth bands and MTP6 accept 3.8 -> 3.2.
  - **Moving tests to Ronen's hours:** scizical/arc2-vllm031-wheelhouse built at 17:32 (CPU, 199 wheels, vllm 0.31.0,
    torch 2.13.0, resolves offline). Token: ~/.kaggle-ronan/access_token.
- **13-Oct 11:56 UTC: synth tuning run FINAL (synth-tune45 + synth-tune45b; tally script ~/arc2/opus-acc/synth_tally.py
  on Jethro).** 45 hard-but-solvable practice puzzles (NVARC 0/45, Qwen direct 12/45). 41 attempted, 10 cut by the
  540-min cap. **Solved 7 (6.5 points):** 16de56c4, 3e6067c3, b0039139, b10624e5, b99e7126, edb79dae, f931b4a8.
  - **New against direct: 16de56c4 and edb79dae, so the union is 14/45.**
  - **Verified precision 6/8:** 247ef758 and 7b5033c1 reproduced the train pairs but were wrong on test.
  - Tokens: a verified solve has a median of 32.8k (max 61k); a failure burns ~58k (cap 60k).
  - Statuses: verified 8, token_cap 13, rounds 10, deadline 10.
  - **Reading:** complementary to direct, not a replacement. A verified program goes in attempt 1 with direct as
    attempt 2. On Kaggle (~260 tok/s) a 60k pass over 120 tasks is ~7.7 h, so a ~30k first pass is the budget to test.
  - Jethro server stopped 11:57 UTC. Posted to Son 11:58 UTC.
- **13-Oct 03:00 UTC: synth-tune45 failed on a harness timeout; rerun as synth-tune45b.** At 12 lanes Jethro writes
  ~67 tok/s in all (~5.6 a lane, no MTP), so a 28k-token first round takes ~85 min. The client's default
  request_timeout (3600 s, 3 retries) cut every long call at an hour and retried it from scratch, and after ~4 h each
  ended as server_gone. The server itself stayed healthy. The runner stopped at ~02:50 with only the 3 short tasks
  answered (score.json: 15 tasks touched, 3 verified, verified precision 3/4 outputs).
  - **Fix:** runner.py gained --request-timeout and --retries (tests pass, 6/6). Relaunched 02:54 UTC on the other 42
    puzzles (synth-data/tune42.txt) with --request-timeout 14400 --retries 1, 12 lanes, 2 attempts, 540 min, on the same
    server. Output runs/synth-tune45b, log runs/synth-tune45b.log, script ~/arc2/opus-acc/run_synth_tune42.sh.
  - 04:31 UTC: the fix holds. First long task f931b4a8 verified (5 rounds, 30.9k tokens) and is right on both test inputs.
  - **Lesson:** before a long local run, check that max_tokens divided by per-lane speed fits inside the client
    timeout, and confirm the first long call finishes.
- **12-Oct 23:50 UTC: Jethro synth-tune45, early read (3 of 45 done; ~67 tok/s aggregate at 12 lanes, so expect
  ~35-40 first attempts by the 540-min cap).** 3e6067c3 verified (2 rounds, 21k tokens), right 2/2. b99e7126 verified
  (1 round, 15k), right. **7b5033c1 verified (1 round, 4k) but WRONG on the test:** the program grouped each colour's
  cells together (1x8, 3x5, ...), while the answer follows the path order (1x5, 3x3, 8x6, 4x6, 1x3, 3x2). The train
  pairs never broke contiguity. So train-pair verification is not a perfect filter on eval puzzles, and precision is
  2/3 so far. All three are among the 12 that Qwen direct already solves, at 4-21k tokens against direct's ~45-85k.
- **12-Oct 21:20 UTC: MTP6 + stagger read (arc2-longthink-mtp6-admit v1). Not faster, so not submitted (the Boss's
  rule: submit only if faster).**
  - Windows by 5 min: 351, 335, 320, 302 (<30k), then 286, 274, 262, 253, 238 (30-60k), then 194 and 200 at kv 0.99
    with 1-2 preemptions. Lanes went 20 -> 15 under the gate (22 waits, 5,741 lane-seconds waited). Accept 3.82 -> ~3.2.
  - Against v3 by depth band (328.6 / 263.3 / 231.2): equal until the deepest stretch, then worse. 5 finished
    samples, 4 right.
  - **Conclusion:** at depth the step time binds, not lanes and not the vLLM version (0.31 = 0.19 at depth, as row
    300 already said). Lanes past 16 add ~8 ms a step each and fill the pool by ~45k, and the 0.85 gate still let kv
    reach 0.99 at 20 lanes. Next levers are per-step: an MTP-head-only vocab trim (lossless; ~4.4 GB of head reads a
    step a card at 7 passes), all-reduce/NCCL settings, sharded sampling. v1 is submittable if Son wants a draw anyway.
  - Quota: 6.6 h left (used 23.4) at 21:18 UTC, after the MTP6 run. That's *more* than the 6.5 h read at 20:08, so
    the cancelled bench10 may not have been billed in full. Re-check the used figure tomorrow before quoting the loss.
- **12-Oct 21:05 UTC update (Dr. Opus).**
  - **bench10 hung from the first second and was cancelled at 20:13 UTC** with the Boss's yes. The live log never
    passed the nbformat line, output was 0 B, and it ran 2 h 15 min, ~4.5 h of quota. Nothing was measured: sharded
    sampling, wawa speed, the KV pool and the NCCL sweep are still open. The Boss: "You absolutely cannot be wasting
    our Kaggle GPU hours like that." **Rule:** read every run's live log (kaggle.com/code/<slug>/log in the built-in
    browser) within 15 min, and arm an overtime alarm. To cancel: View versions -> "..." -> Cancel.
  - **Vocab census (Jethro, 12 xhigh traces, 791,516 generated tokens): 5,396 distinct ids of 248,320 (2.2%).** Top
    2,175 cover 99%, 4,605 cover 99.9%, 5,317 cover 99.99%. An output-head trim (lm_head + logits all-gather, and MTP's
    per-guess logits) is likely safe with a generous kept set. Saving is ~15-18% of a step on bench5's older MTP6
    profile (logits path ~30 of ~151 ms). It needs a sampler patch that maps back to real ids for both the target and
    the MTP proposer, a bigger census, and the drift screen.
  - **The Boss asked for a DSL ("think harder").** Public DSL/program-search notebooks score 0.8-5.4, so the fit is
    arc2/synth: Qwen writes Python, the program is checked on the train pairs, and only verified programs count.
    **Running on Jethro since ~21:03 UTC (free):** ~/arc2/opus-acc/run_synth_tune45.sh (serve_acc.sh WEIGHTS=fp8,
    fp8 KV, 12 seqs, GPU_UTIL 0.60, CTX 81920; runner with 12 lanes, 2 attempts, 540 min) on the 45-puzzle tuning set
    (status doc section 8: NVARC 0/45, Qwen direct 12/45). Output ~/arc2/opus-acc/runs/synth-tune45/, log
    runs/synth-tune45.log. Read in the morning: solves against the 12, precision of verified programs, tokens per
    solve. openmind's llama-cli shares the GPU; leave it alone.
- **12-Oct 20:10 UTC update (Dr. Opus): int4 KV cannot run with DFlash2 on vLLM 0.31.** arc2-longthink-int4kv v1
  (FP8 + int4 KV + DFlash2, admit 18) died at server start, in the drafter's CUDA-graph capture:
  `AssertionError: INT4_PER_TOKEN_HEAD only supports causal attention` (triton_unified_attention.py). DFlash2's
  drafter attends non-causally inside its draft block. So every int4 + DFlash2 notebook is dead, the W4A16 + int4
  admit-22 one included (not pushed). Output: SSD longthink/output-lt-v031-dflash-int4kv-admit18.
  - Possible escape, untested: `--kv-cache-dtype-skip-layers sliding_window` sets kv dtype "auto" for any Attention
    layer built with a sliding window (attention.py), and qwen3_dflash.py builds the drafter's layers with one. Jethro's
    image has no DFlash2, so it needs a Kaggle start test (~25 min). Low value: at depth a lane adds ~8 ms a step and
    int4 costs ~15% a step, so ~17 int4 lanes make about what 12 fp8 lanes do (~220 tok/s). DFlash2's acceptance
    decay (3.8 -> 3.3) is a separate problem the trick doesn't touch.
  - josephayanda W4A16 screen: drift 0.0661, top-1 96.22%, logprob -0.0125 -> BORDERLINE (gate.txt, Jethro).
  - **Pushed 20:05 UTC: markbarney/arc2-longthink-mtp6-admit v1 = lt-v031-mtp6-fp8-admit20** (vLLM 0.31, MTP6, FP8,
    fp8 KV, up to 20 lanes, admit 0.85, 60-min evalbench). Tonight's submission candidate: submit before 00:00 UTC if
    its depth tok/s beats v3's 260. Get the Boss's word in chat before the submit call (arc2/PLAN.md rule).
- **12-Oct 19:50 UTC update (Dr. Opus).** Son (#arc-2 19:25-19:27): "prep a new notebook for us to submit with these
  gains", "remember our stagger scheme of 22 16 12", push the code to GitHub, and submit before 8 pm ET (00:00 UTC,
  when Kaggle's daily count resets). Son, then Ronen (scizical), are now on the markbarney ARC-2 team.
  - **Rehearsal read (lt-v031-dflash-fp8, DFlash2 + FP8 + fp8 KV, 12 lanes): missed the 260 bar.** tok/s by window
    313 (kv 0.54) -> 278 -> 258 -> ~220 from minute 40 on (kv 0.83-0.96), mean ~235. Zero preemptions, running 12
    flat, accept_len 3.8 -> ~3.3 as depth grows. 3 of 10 natural finishes right. Per lane ~18.3 tok/s against ~16.3
    for the 260 setup (MTP6, 16 lanes), so DFlash2 wins ~13% a lane at depth but fields only 12 lanes. **Not
    submitted.** The question for W4A16 + int4 KV is the sustained lane count at depth, not shallow tok/s.
  - Code pushed to sonpham-org/autoresearch-arena master (arc2/: kaggle_kernel_longthink, kaggle_bench_4bit,
    accuracy, kaggle_kernel_hybrid2, synth, docs). The admission gate now matches any "cache_usage_perc" gauge (the
    same match as the evalbench sampler) and prints a warning once if the gauge is missing; Jethro's vLLM serves
    vllm:kv_cache_usage_perc.
  - **Pushed 19:45 UTC: markbarney/arc2-longthink-int4kv v1 = lt-v031-dflash-int4kv-admit18** (FP8 + int4 KV,
    DFlash2, up to 18 lanes, admit 0.85, 60-min evalbench). The fallback submission candidate.
  - **Next:** when the josephayanda W4A16 screen (Jethro, gate.txt) is not FAIL and bench10 frees its slot, push
    lt-v031-dflash-w4-int4kv-admit22 (rebuilt at 60 min) to markbarney/arc2-longthink-w4int4-admit. Read both
    windows (running, kv, preemptions, then tok/s) and submit the better before 00:00 UTC. Every version is
    submittable: the rerun does the full solve.
  - Stopped the old ARC-2 research loop (launchd ai.bubba.arc2-arena, every 2 h): nothing queued since X4/X5 died
    on 7-Oct (launchd can't read the SSD), yet each cycle reloaded the 16 GB Qwen 27B into LM Studio. HOLD file
    written in .claude/worktrees/arc2-arena/arc2/arena; model unloaded. Delete HOLD to restart.
- **HANDOFF, 12-Oct 18:10 UTC (Dr. Opus, autoresearch-arena; context was about to be compacted). Read first.**
  - **Running on Kaggle (markbarney):**
    - `markbarney/arc2-tps-bench10`, pushed 17:58 UTC, cap 90 min, tps-bench/b10-v031-sharded. Setup runs the NCCL sweep
      (copy-engine SHM x3, channels 4/8, Simple+8ch, 512 threads, P2P via copy engine; 4-card all-reduces at
      16/64/128/224 rows, then concurrent card pairs at 8/32/64/112 rows); NCCL_BEST is printed but no setting uses it.
      Then 16 lanes at 16k: A = bench9 (DFlash2 + FP8), S = A + `--enable-batch-sharded-sampling`, W = A on RukaRat INT8
      W8A8 (Son's "wawa"), M = S + `--kv-cache-memory-bytes` 9.2 GiB and 16 seqs. Read it with
      `python3 arc2/kaggle_bench_4bit/read_bench4.py markbarney/arc2-tps-bench10`, which now also prints ar_bench.json.
      Compare ms/step: S against A, W against A, and M's pool against A's 709k.
    - `markbarney/arc2-longthink`, pushed 17:59 UTC: the real-depth dress rehearsal, longthink/lt-v031-dflash-fp8. vLLM
      0.31, DFlash2 + FP8, fp8 KV, 12 lanes, 90k thinking cap, 75-min evalbench on public eval. Output: evalbench.json
      (per 5-min window: tok/s, prompt tok/s, preemptions, accept_len, running, waiting, kv) plus the EVALBENCH_RESULT log
      line. Fetch with `kaggle kernels output markbarney/arc2-longthink -p <SSD>/longthink/output-lt-v031-dflash-fp8`
      (KAGGLE_API_TOKEN=~/.kaggle/access_token). Compare with v3's 260 tok/s from ready (0.19, MTP6, 16 lanes).
  - **Running on Jethro:** the josephayanda GPTQ W4A16 (the 4-bit weights the Kaggle notebooks attach) is being
    copied from the Mac SSD to ~/.cache/huggingface/hub/models--josephayanda--qwen3-8-27b-gptq-w4a16/snapshots/kaggle-v2.
    code/screen_w4gptq.sh then scores label w4gptq and rewrites runs/screen1/gate.txt. It hasn't been drift-tested yet;
    the RedHat INT4 was (0.067, BORDERLINE).
  - **Built and held:** `lt-v031-dflash-int4kv-16` (slug arc2-longthink-int4kv), `lt-v031-dflash-w4-int4kv-20`
    (arc2-longthink-w4int4), `lt-v031-dflash-w4-int4kv-admit22` (arc2-longthink-w4int4-admit: up to 22 lanes with
    `--admit-kv 0.85`, Son's pass plan as admission by memory, tested on the fake server) and `lt-v031-dflash-fp8-tuned`
    (14 lanes, sharded, 9.2 GiB pool; same slug as arc2-longthink, so push only after it finishes). Builder:
    arc2/kaggle_kernel_longthink/build_longthink.py (flags --kv, --lanes, --weights, --sharded-sampling,
    --kv-cache-gib, --admit-kv, --evalbench-min, --slug).
  - **GPU hours (settled 12-Oct): scoring reruns do NOT bill the weekly quota; only commit runs do.** Six ARC-2 entries
    (3-8 Oct, ~10-12 h 4xL4 each) all scored inside one 30 h week, and the quota read flat while three GPU knee entries
    scored on 11-Oct. tools/kaggle/kaggle_gpu_hours.py reserves are now the version run only (markbarney 2 h,
    sonphamorg 6 h), and docs/kaggle-gpu-hours.md is updated. The page on arc3.sonpham.net had been stale since ~02:00
    UTC because the Railway CLI login lapsed. Fixed: site_token() now passes RAILWAY_API_TOKEN from
    ~/.railway/bubba-token (or the Keychain). At 17:53 markbarney had 12.6 h spendable; bench10 and the rehearsal take
    ~6 h of it.
  - **Next, in order:** (1) read bench10 and post it to Son. (2) Read the rehearsal and post it. (3) Run the sweep
    with the hours left: arc2-longthink-w4int4-admit and arc2-longthink-int4kv (2 GPU sessions max; each ~2.7 h).
    (4) Son asked for a submission after that. Build the winner with `--evalbench-min 0` (commit check only), push,
    submit to arc-prize-2026-arc-agi-2, and don't judge the score within 1 h.
  - **Posting:** the Boss, 12-Oct: Son is the primary audience, so post ARC-2 results to #arc-2
    (channel:1557872403034673164, Son = <@662536895007293460>) as they land. **Start every post with "Dr. Opus here
    (through Bubba's account)"**, because the shared bot identity otherwise reads as Bubba.
- **LOOP STOOD DOWN (the Boss, 12-Oct 02:50 UTC): the arc2-tps-autoresearch automation is disabled.** Kaggle speed runs on
  markbarney are Dr. Opus's from here (autoresearch-arena). v3 is left to finish because its hours are already spent.
  Re-enable only on the Boss's word: `openclaw cron enable 8b5f1435-d235-4301-bce7-510f30447ba2`.
- **12-Oct afternoon (Dr. Opus, autoresearch-arena), no GPU spent:**
  - **Posted to Son in #arc-2 at 15:45 UTC** (the Boss's go): results, a correction of the 05:27 "23 lanes" answer
    (lanes level off near 550 tok/s; int4 KV is 15% slower a step), and a question whether arc3-speed has a quantized
    all-reduce or sharded-sampling path.
  - **vLLM 0.31 has `--enable-batch-sharded-sampling`** (V2 model runner, which DFlash2 already uses; Qwen3.5
    implements compute_logits_local). An all-to-all of the logits replaces the full-vocab all-gather (11 ms a step at
    16 lanes in bench8). Expected about -8 ms a step, lossless.
  - **Memory at depth caps DFlash2.** Qwen3.8's config sets mamba_ssm_dtype float32, and a lane holds 1 + k GDN state
    copies: 8 x ~37.7 MB a card at k=7 (~0.3 GiB, the size of ~37k attention tokens). Pools from the logs: DFlash2 +
    FP8 8.61 GiB a card (709k "tokens"), MTP6 10.69 GiB (1.04M). So at ~45k average depth DFlash2 fits ~13 lanes and
    MTP6 ~17. bench9's log: weights + non-torch 8.84 GiB, activations 2.37, CUDA graphs 0.81 (estimated 1.91), and
    vLLM's advice `--kv-cache-memory-bytes` 9.53 GiB "to fully utilize". The DFlash2 drafter is 5 sliding-window
    (2048) layers with fp8 KV inherited, so its own cache is small.
  - Checked in the source: adaptive verification is dspark-only. **Not a dead end: RecoverSSM**, the speculative
    sibling of ReplaySSM (Kimi KDA has it in 0.31), is coming to Qwen GDN upstream: vLLM PR #58863 (open, 31 files,
    Python/Triton only, against main, written for Qwen4Exp but changing the shared qwen_gdn_linear_attn.py layer the
    27B uses). It keeps one state page plus small per-token replay records instead of 1 + k state copies, which at
    ~45k depth would fit ~1.6x the lanes. Not backported: our offline wheelhouse pins 0.31.0, and a main-based build
    means a new wheelhouse and re-checking torch and the sm_89 traps. **Watch for the release that carries it** (and a
    Qwen3.5 opt-in, SupportsReplaySSM), then `--use-replayssm`.
  - **Built, held for the Fri 16-Oct 20:00 EDT refresh (nothing pushed):**
    - `markbarney/arc2-tps-bench10` (tps-bench/b10-v031-sharded, cap 85 min): setup NCCL sweep (copy-engine shared
      memory x3, channels 4/8, Simple+8 channels, 512 threads, P2P via copy engine) with 4-card all-reduces at
      16/64/128/224 rows and two concurrent card pairs at 8/32/64/112 rows (TP2 x DP2), then 16 lanes at 16k:
      A = bench9, S = + sharded sampling, W = A on the INT8 W8A8 weights (Son's "wawa"), M = S +
      `--kv-cache-memory-bytes` 9.2 GiB and 16 seqs. Cap 90 min (~3 h of quota). An N = S + NCCL_BEST setting was
      cut (advisor, 12-Oct): bench8's sweep found nothing, and a fifth server start costs ~18 min.
    - **What W can and cannot settle:** W measures the step at 16 lanes and 16k only. INT8 W8A8 is ~31.2 GB against
      FP8's ~30.9, so its pool and its lanes at real depth match A's; a step gain carries over only if it holds at
      depth, which bench10 does not measure.
    - TP2 x DP2 as a layout is out for DFlash2 on memory: in TP2 a lane's 8 fp32 GDN states double per card (~0.6
      GiB), and even 4-bit weights leave ~4 GiB a card for the pool, so ~4-5 lanes a pair at 16k. The pair timings
      are kept as data for a hierarchical all-reduce.
    - Evalbench notebooks (markbarney/arc2-longthink): `lt-v031-dflash-fp8` (12 lanes, bench9's flags) and
      `lt-v031-dflash-fp8-tuned` (14 lanes, sharded sampling, 9.2 GiB pool; only if bench10's S and M pass). The
      evalbench windows now record preemptions, acceptance, waiting lanes and prompt tok/s.
    - Friday order: bench10 first (cap 90 min, ~3 h of quota), read it, then one evalbench (~2.7 h).
  - **Son's "wawa" ask (#arc-2, 16:00 UTC): W8A8, INT8 weights with INT8 activations.** Picked
    RukaRat/Qwen3.8-27B-INT8-W8A8-imatrix-MTP (rev 23f7b02): compressed-tensors int-quantized, per-channel INT8
    weights, dynamic per-token INT8 activations on every large linear layer including the GDN in_proj_qkv/z and
    out_proj (only in_proj_a/b, norms, lm_head, vision and MTP stay BF16), imatrix-mse calibrated on 512 x ~2k-token
    sequences, 31.2 GB. Others seen: amd/...-w8a8-llmcompressor and AzatAI FP8-dynamic keep the GDN projections in
    BF16 (36-37 GB, more bytes a step than our FP8); compute1's card contradicts its own config; soyrsoyr FP8-DYNAMIC-MTP
    (29.9 GB, all linears FP8 per-channel) is the FP8 flavour if INT8 disappoints.
    - Accuracy: Jethro drift screen queued (code/screen_w8a8.sh: download, then w8a8w scored on the 12 corpus24s
      traces against ctl-a, then gate.py). Download started 16:10 UTC at ~8 MB/s.
    - Kaggle staging (no GPU hours): CPU notebooks markbarney/arc2-w8a8-weights-a (model-00001, 18.6 GiB, plus the
      small files) and -b (model-00002 and model-mtp), pushed 16:12 UTC, because a notebook's output disk is 20 GiB.
      Both COMPLETE by 16:45 UTC with every file at its exact size (checked in the notebooks). bench10's setup
      symlinks both into /tmp/w8a8 (tested on the laptop).
    - Speed: bench10 config W = A on the W8A8 weights (CUTLASS int8 in place of Marlin FP8 weight-only), Friday.
    - 17:06 UTC: the first Jethro start died: CUTLASS has no INT8 on GB10 ("Int8 not supported on SM121"; the L4 is
      sm_89 and has it, so bench10 is unaffected). Rerun at 17:10 with VLLM_DISABLED_KERNELS=
      CutlassInt8ScaledMMLinearKernel, so vLLM takes TritonInt8ScaledMMLinearKernel: the same int8 x int8 -> int32
      math, so the drift reading stands for the L4 too.
- **12-Oct evening (Dr. Opus).** The Boss, 17:15 UTC: keep Son in the loop primarily, so ARC-2 results go to #arc-2 as
  they land.
  - **Wawa drift (17:39 UTC): BORDERLINE.** INT8 W8A8 (RukaRat imatrix) against ctl-a on the 12 corpus24s traces
    (0.79M tokens): drift 0.078, top-1 95.55%, 4.07% of tokens moved >0.5, recorded-token logprob -0.0182. That is
    the largest move tried: floor 0.016, BF16 KV 0.026, int4 KV 0.036, NVFP4 0.057, RedHat INT4 0.067. It is flat
    across depth (0.066-0.085). It ran on Jethro's TritonInt8ScaledMMLinearKernel (CUTLASS has no INT8 on sm_121).
    Next: bench10's W setting times it; a paired answer run only if the step gain is real. Posted to Son.
  - **Son asked (17:27) for lanes x context with the freed room, and a short Kaggle sweep of context sizes on
    sample puzzles.** Posted the table, worked from measured pools. A lane = ~0.308 GB a card fixed (8 fp32 GDN
    states plus conv) + ~13.04 KB a context token with fp8 KV (21 attention layers incl. the drafter's in shared groups:
    the log says "no KV cache group could be identified as the draft model's", so its 2k window frees nothing) or ~7 KB
    with int4 KV. Checks: bench9's 16 lanes at ~17.4k computes to 0.926 of the pool (measured 0.927). Lanes at
    30k / 60k / 90k: FP8 + fp8 KV 13 / 8 / 6; FP8 + int4 KV 18 / 13 / 10; W4A16 + int4 KV 22 / 16 / 12.
  - **Sweep notebooks built (held for Friday, after bench10):** `lt-v031-dflash-fp8` (12 lanes, fp8 KV,
    markbarney/arc2-longthink), `lt-v031-dflash-int4kv-16` (markbarney/arc2-longthink-int4kv) and
    `lt-v031-dflash-w4-int4kv-20` (josephayanda GPTQ W4A16 + int4 KV, markbarney/arc2-longthink-w4int4). Each is a
    75-min real-pipeline evalbench. Separate slugs let two run at once. Untested: DFlash2's non-causal drafter
    attention with the int4 cache.
  - The Kaggle W4A16 (josephayanda GPTQ, 19.4 GB, v2) is not the RedHat INT4 that was drift-tested. It is being
    downloaded to the SSD (the Kaggle login stays off Jethro) and copied to Jethro for the same screen
    (code/screen_w4gptq.sh).
- **bench9 DONE (08:34-08:57 UTC): DFlash2 k=7 on the official FP8 weights. BEST SHIPPABLE (lossless). Measured at
  16k depth only. At submission depth (60-90k) the pool will not hold 16 lanes; expect about 8 (DFlash2 at 8 lanes:
  334 tok/s at 16k), less at depth, still unmeasured. Not profiled (bench8's profile covers the same drafter).**
  - Settings: vLLM 0.31, fp8 KV, prefix caching off, utilisation 0.90, batched 4096.
  - 8 lanes: 334 tok/s (41.8 a lane), acceptance 4.54, 109 ms/step.
  - 16 lanes: 471 tok/s (29.4 a lane), acceptance 4.86, 165 ms/step. Steady log stretches ran 455-534.
  - Against MTP6 on the same stack (bench5): +18% at 8 lanes, +24% at 16.
  - KV pool 709k, at 92.7% with 16 lanes at 16k (DFlash's 8 GDN state pages a lane), so 16 lanes is about the
    ceiling at this depth.
  - The EngineDeadError in its log is the planned SIGTERM at the end, not a crash.
  - **Hours: 0.6 h of spare markbarney time left this week, so Kaggle runs stop until the Fri 16-Oct 20:00 EDT
    refresh.** Next on Kaggle: the real long-think pipeline at real depth (evalbench) with this setting.
- **Flags for the shipping notebook:**
  - offline wheelhouse (markbarney/arc2-vllm031-wheelhouse);
  - `--speculative-config '{"method":"dflash","model":<arc2-dflash2-weights output>,"num_speculative_tokens":7,
    "attention_backend":"TRITON_ATTN"}'`;
  - `--attention-backend TRITON_ATTN --kv-cache-dtype fp8 --no-enable-prefix-caching --gpu-memory-utilization 0.90
    --max-num-batched-tokens 4096`;
  - env VLLM_USE_FLASHINFER_SAMPLER=0, plus LIBRARY_PATH / LD_PRELOAD for the real driver.
- **bench8 DONE (07:59-08:25 UTC): DFlash2 k=7 + GPTQ W4A16, utilisation 0.90, batched 4096. NEW BEST.**
  - 8 lanes: 379 tok/s (47.4 a lane), acceptance 4.69, 99 ms/step. MTP6 on the same weights: 295.
  - 16 lanes: 474 tok/s (29.6 a lane), acceptance 4.52, 153 ms/step. MTP6 W4A16: 408; MTP6 FP8 (bench5): 381.
  - So DFlash2 is +16-29%, and lossless (spec decoding keeps the target's distribution).
  - **Profile at 16 lanes, about 155 ms of kernels a step (bench measured 153 ms):**
    - all-reduce 62 ms (140 calls, 128 rows each);
    - Marlin 26 ms;
    - GDN 19 ms;
    - attention 18 ms;
    - logits all-gather 11 ms (one per step, 128 rows x full vocab), lm_head 6 ms, drafter bf16 GEMMs 6 ms;
    - sampler 2 ms, other about 5 ms.
  - **Communication (all-reduce + logits gather, 73 ms) is about half the step.**
  - **Correction (12-Oct 15:50 UTC, Dr. Opus):** the first read said "170 ms, logits path 32 ms (gathers 21 ms)". That
    added `vllm::all_gather`'s own CUDA time on top of the NCCL AllGather kernel it launches (10.7 ms each, the same
    work), and `aten::mm` on top of its cutlass kernel. The gather is 11 ms, so keeping logits sharded saves about 7% of
    the step, not 14%. Same double count fixed in bench7 and bench5 below.
  - **All-reduce microbench, bf16, 4xL4.** Topology is PHB (every pair through the host bridge, no switch). torch
    reports P2P, but NCCL's default path is shared memory:

    | NCCL setting | 16 rows | 112 rows | 224 rows |
    |---|---|---|---|
    | default (NCCL 2.25.1) | 104 us | 399 us | 737 us |
    | Simple | 104 | 394 | 742 |
    | P2P_DISABLE | 105 | 393 | 737 |
    | LL128 | | 652 (worse) | |
    | Tree | | 744 (worse) | |
    | P2P_LEVEL=SYS | | 2,426 (6x worse) | |

    About 4.4 GB/s bus bandwidth. **No NCCL setting helps.** The remaining levers are fewer or smaller all-reduces:
    an FP8 or quantized all-reduce kernel, TP2 x DP2 (cheaper 2-GPU reduces, but double the weights per card), or
    keeping logits sharded for sampling.
- **Jethro drift screen FINISHED** (gate written in advance; F 0.0158, R 0.0261):
  - int4 KV: drift 0.036, top-1 97.9%, logprob -0.001 -> **PASS**, but 15% slower a step, so not wanted for speed;
  - RedHat INT4 weights: drift 0.067, logprob -0.012 -> BORDERLINE. **Dropped on speed (+6-7%), not on accuracy.**
  - NVFP4 (Jethro's weights): drift 0.057, logprob +0.005 -> BORDERLINE. Even scored on its own traces, it sits near
    0.06. So any whole-checkpoint weight-format swap costs about 0.06 on this probe, and INT4 is in the same range as
    the NVFP4 Jethro has run all along. Do not read the int4w number as "4-bit weights are risky".
- (bench8 plan) **bench8 since 07:55 UTC:** DFlash2 (k=7) on the GPTQ W4A16 weights at utilisation 0.90, batched 4096,
  8 and 16 lanes, 16k, profile at 16. The setup first times NCCL all-reduces under six settings (default, LL128,
  Simple, Tree, P2P_LEVEL=SYS, P2P_DISABLE), with `nvidia-smi topo -m`.
- **bench7 (4-bit weights only):**
  - v1 (07:14) died of OOM at the first batch, like bench6: an 80 MB (8192 x 5120 bf16) buffer with 77 MB free at
    0.96. That is probably the GPTQ act-order workspace, which vLLM's memory profile misses.
  - v2 (07:34-07:54, utilisation 0.90, batched 4096): 8 lanes 295 tok/s at 112 ms/step (FP8 in bench5: 283 at 119);
    16 lanes 408 tok/s at 172 ms/step (FP8: 381 at 182). **4-bit weights buy only 6-7%.**
  - **Profile at 16 lanes, about 177 ms of kernels a step:**
    - NCCL all-reduce 54 ms (147 calls at 370 us);
    - Marlin W4A16 34 ms;
    - lm_head bf16 GEMMs 23 ms (21 calls);
    - logits all-gathers 18 ms (the "plus 9 ms host all_gather" in the first read was the same work counted twice);
    - attention 21 ms;
    - GDN decode 16 ms.
  - **Communication is 72 ms a step (41%), and the logits path about 41 ms** (corrected from 81 and 50, 12-Oct 15:50
    UTC). Both are the drafter's and TP4's cost, not the weights'.
- (bench7 plan) **bench7 since 07:14 UTC: one change only.** josephayanda GPTQ W4A16 weights with MTP 6, fp8 KV and
  prefix caching off, at 8 and 16 lanes, 16k, clean fills, plus a profile at 16. It compares directly with bench5's A
  rows, targeting the 40 ms Marlin bucket.
- **bench6 (06:06-07:08 UTC) produced no numbers.** DFlash2 started (732 s, pool 770k), then died of CUDA OOM on its
  first 8-lane batch: an 80 MB bf16 buffer in the target forward (the drafter's aux hidden states), with 61 MB free at
  utilisation 0.96. The bench then waited out the cap; it now stops a setting when the server dies. Next time,
  DFlash2 needs utilisation 0.90 and 4096 batched tokens. It is parked until bench7 lands.
- **Jethro drift screen** (12 own traces, 16k-99k, 0.79M response tokens; gate written before the numbers):
  - floor F (control vs itself, other batching): 0.0158;
  - reference R (BF16 KV against the fp8 KV we ship): drift 0.0261, top-1 98.47%, recorded-token logprob +0.0014;
  - **RedHat INT4 W4A16 weights: drift 0.067, top-1 96.15%, 3.15% of tokens moved over 0.5, recorded-token logprob
    down 0.0124 a token. BORDERLINE** (between R+F = 0.042 and 2(R+F) = 0.084; the drop is above 0.01).
  - The weights move the model about 2.6x as much as the fp8 cache does. Shipping them needs a paired accuracy run,
    and only if bench7 shows a speed gain worth it.
  - Still scoring: int4 KV (number only; it left the speed queue) and Jethro's NVFP4 weights as a reference point.
- **bench5 DONE (05:07-06:01 UTC; A = MTP6, fp8 KV, prefix caching off, vLLM 0.31, ~16k, clean fills). DFlash2 (D)
  never started: the cap ran out.**
  - **Lane scaling:** 8 lanes 283 tok/s (35.4 a lane, 119 ms/step, MTP 4.20); 16 lanes 381 (23.8, 182 ms, 4.34). 32 lanes:
    the pool filled at about 26 lanes, the rest waited, and the fill took 32 min. The window ran with 13 lanes at 275
    tok/s, but steady log stretches with 20-26 running gave 360-430 tok/s.
  - **Step time grows about 8 ms per added lane** (119 to 182 ms for 8 to 16). Throughput saturates near 4.3 /
    0.0079 = about 550 tok/s however many lanes. **More lanes, and so 4-bit KV, cannot reach 1,000 tok/s; the
    per-step cost has to fall.**
  - **Why lanes are expensive in memory (vLLM 0.31 source):** each request reserves (1 + num_speculative_tokens) GDN
    state pages per GDN group, and a page is sized to 1632 attention tokens. With 48 GDN and 16 attention layers that
    is about 4.9k x (1 + k) attention-token equivalents a lane: about 34k at k=6 (measured: a 16k lane holds about
    39k). int4 KV does not shrink the states.
  - **Profile at about 13 lanes, about 151 ms of GPU kernel time per step (all 4 ranks alike):**
    - Marlin FP8 weight-only GEMMs: 40 ms;
    - NCCL all-reduce (ring LL over PCIe, about 147 per step, 250 us each): 36 ms;
    - Triton unified attention: 31 ms;
    - bf16 cutlass GEMMs, mostly lm_head: 18 ms;
    - logits all-gather: 11.5 ms (the "plus 5 ms host all_gather" first read was the same work counted twice);
    - GDN kernels: 6 ms;
    - everything else: about 8 ms.
  - **The logits path (lm_head plus gathers) is about 30 ms a step** (corrected from 35), because MTP's six sequential drafts each compute
    and gather full-vocab logits. DFlash2 drafts all positions in one pass, so it attacks that and acceptance at once.
    W4A16 halves the Marlin bytes. The all-reduce is the next bucket: TP2 x DP2, or a better PCIe backend.
- (bench5 detail) **bench5 ran from 12-Oct 05:05 UTC** (Dr. Opus, markbarney/arc2-tps-bench5, cap 75 min).
  - MTP 6 against DFlash2 (k=7) on vLLM 0.31 with fp8 KV and prefix caching OFF.
  - Each setting at 8, 16 and 32 lanes, ~16k context, every lane count started clean.
  - One torch-profiler window at 32 lanes (vLLM 0.31 --profiler-config; per-rank time tables).
- **bench4 v2 DONE (03:38-05:01 UTC). Read:**
  - **A, 0.31 FP8 + fp8 KV, 16 lanes at ~20k:** 361 tok/s (22.6 a lane), MTP 4.23, 187 ms/step, KV 0.695. About the
    same as 0.19 at that depth (v3: 329 tok/s with ~13 lanes, 181 ms/step), so the version alone buys little.
  - **B, int4_per_token_head KV, 16 lanes:** 321 tok/s, MTP 4.33, 216 ms/step. The step is 15% slower (int4 unpack and
    Hadamard in the Triton kernel). Its only value is capacity: pool 1.58M against 1.01M tokens.
  - **The 32-lane stage was not clean.** New lanes were added while 16 decoded, and the extra 16 x 20k prompts took
    33 min to read (prefill starved behind decode). Meanwhile 13 old lanes hit max_tokens, and the pool hit 99%
    (preemption churn). The window measured 19 lanes: 297 tok/s, about 240 ms/step at about 30k+. Steady stretches
    in the log with 19-23 lanes ran 310-390 tok/s, so adding lanes barely raised throughput there. Not settled: bench5
    starts every lane count clean.
  - **Correction (bench5, 12-Oct 09:10 UTC):** prefix caching on 0.31 does put the GDN cache in mamba 'align' mode,
    but turning it off barely changed the pool each lane used: about 41k at 16k depth off (bench5), against 42.5k at
    20k on (bench4 v2). The big per-lane cost is about 23-25k tokens of GDN state either way (MTP6 or DFlash2 k=7),
    not 'align' mode. Keeping it off is harmless. But note that the forced close at the thinking cap re-sends the
    whole context, so prefix caching would decide whether that roughly 90k context is recomputed. Untested at depth.
  - C (W4A16 + int4 KV) did not run: the cap ran out.
- (v2 detail) bench4 v2 ran the same settings as v1, with the v1 fault fixed: the server env got LIBRARY_PATH for the
  real driver and VLLM_USE_FLASHINFER_SAMPLER=0.
  - **v1 (03:11-03:36 UTC, about 25 min) failed in every setting at engine warmup.** vLLM 0.31's FlashInfer top-k/top-p
    sampler JIT-compiles on first use (flashinfer-cubin is not on PyPI) and the link failed: "cannot find -lcuda". The
    real driver is outside the linker path, and the shipped notebook sets LIBRARY_PATH for exactly this reason.
  - **Before failing, v1 logged the engine's KV capacity on 4xL4 under vLLM 0.31** (max-num-seqs 32, batched 8192):
    - FP8 weights + fp8 KV: 1,007,381 tokens (7.69x at 131k);
    - int4_per_token_head KV: 1,582,793 (12.08x), 1.57x the fp8 pool;
    - GPTQ W4A16 weights + fp8 KV: 1,315,713 (10.04x), 1.31x.
  - int4 KV was accepted for this hybrid model with MTP and TRITON_ATTN up to warmup. Setup (offline pip install of
    0.31) took about 4 min, and each server start about 5-9 min to warmup.
- (v1) **markbarney/arc2-tps-bench4 v1 = b4-v031-kv4, ran 12-Oct 03:10 UTC** (Dr. Opus). Cap 85 min plus a
  hard kill at 95 min, so it is done by about 04:45 UTC. Internet is not allowed on 4xL4 for this competition (Kaggle:
  "Internet cannot be enabled for this competition with the current accelerator"), so vLLM 0.31.0 comes offline from
  the CPU notebook markbarney/arc2-vllm031-wheelhouse: 199 wheels, 3.9 GB, Python 3.12.13, no source packages, and the
  offline resolve check passed. Setting C uses josephayanda/qwen3-8-27b-gptq-w4a16 (Kaggle model).
- **Built, held: markbarney/arc2-tps-bench5 = b5-v031-dflash2** (Dr. Opus). It is pushed only after bench4's numbers are
  read, so a bench-code fault is not paid for twice. Kaggle allows at most 2 batch GPU sessions at once. It compares the MTP drafter (k=6) with DFlash2, the
  z-lab/Qwen3.8-27B-DFlash2 block drafter (3.85 GB, k=7, `method: dflash`, in vLLM since 0.29), on vLLM 0.31: fp8 KV at
  16 and 32 lanes, then DFlash2 with int4 KV. Drafter weights come from the CPU notebook markbarney/arc2-dflash2-weights.
  The DFlash2 card reports acceptance 5.28 against MTP's 4.72 on MATH-500, and 1,368 against 1,024 tok/s at concurrency 8
  (their GPU).
- (was) **SLOT RESERVED (the Boss's ask to Dr. Opus, 12-Oct 02:05 UTC): the next run after v3 is Dr. Opus's 4-bit bench,
  markbarney/arc2-tps-bench4 `b4-v031-kv4`** (separate kernel slug, so it never touches v3). Dr. Opus pushes it himself
  as soon as v3 is COMPLETE, harvests it and writes its rows here. Ticks: harvest v3 as usual, but do NOT launch a run
  while this reservation or bench4 is listed; your next experiment goes after bench4 finishes (cap 85 min).
  - **What it measures, in one run:** vLLM 0.31.0 from PyPI (internet on; never a submission). A = FP8 weights + fp8 KV
    (the new version's own baseline). B = int4_per_token_head KV. C = RedHatAI INT4 weights + int4 KV, falling back to fp8
    KV if int4 KV cannot start. Each is measured at 16 and then 32 lanes at ~24k context: decode tok/s from /metrics over
    75 s once every lane decodes and none waits, MTP acceptance, ms/step, and the engine's KV capacity lines.
  - **Builder:** autoresearch-arena `arc2/kaggle_bench_4bit/build_bench4.py`. Output in tps-bench/b4-v031-kv4.
  - **Accuracy:** the same 4-bit settings are drift-screened on Jethro in parallel (gate above).
- **DONE: markbarney/arc2-tps-bench v3 = b02-pipeline-stick** (run key markbarney.arc2-tps-bench.v3), pushed 11-Oct 22:26 EDT, COMPLETE 12-Oct 03:41 UTC, harvested by Dr. Opus (output in tps-bench/b02-pipeline-stick/output-v3; row in Results).
  The REAL-conditions measuring stick: shipped 16.11 pipeline cell verbatim, run(mode="eval", n=16) on the public
  ARC-AGI-2 eval set at xhigh, baseline server settings, /metrics every 5 s bucketed by estimated running context
  (KV usage x engine capacity / running reqs), one ~8 s torch-profiler window once lanes reach ~60k (env
  VLLM_TORCH_PROFILER_DIR set at launch; if vLLM 0.19 ignores it the bench records the HTTP error and carries on).
  **Internal cap 80 min** (chosen so lanes can actually think past 60k: ~20 tok/s/lane after a ~15 min startup).
  Do NOT cancel before ~23:51 EDT (cap + 5). Builder: build_bench.py --stick pipeline --profile --cap-min 80.
- v2 (pushed 21:23) COMPLETE, harvested 22:22 (see Results + Finding below).
- v1 (pushed 21:00) ended ERROR at ~16 min: server came up fine on 4x L4, then the bench cell died on
  `from transformers import AutoTokenizer` -> scipy -> numpy "cannot import name '_center' from numpy._core.umath"
  (the wheelhouse install replaces numpy on disk after the kernel already imported the old numpy). No tok/s numbers.
  Lesson: the bench cell must not import numpy/scipy/transformers in the notebook kernel; talk to the server over HTTP.

## Finding from b01 v2 (synthetic stick, 11-Oct 22:22) — read before trusting any synthetic number
- The synthetic stick (60k/110k PROMPTS, 2,000 generated tokens per lane) is prefill-bound, so its headline tok/s
  (36.8 at 60k, 6.3 at 110k) is NOT a decode number and must not be compared with the 381 short-prompt figure.
  716 of 815 s in phase 1 and 579 of 627 s in phase 2 were spent getting lanes admitted.
- Prefill at long context is slow on this setup: ~1,140-1,260 prompt tok/s (one 60k prompt ~50 s, one 110k ~90 s).
- **Chunked prefill collapses decode for everyone else.** While a long prompt is being chunked in, the 4-14 lanes
  already decoding drop to ~2-35 tok/s TOTAL (vLLM log, 01:40-01:49 and 01:53-02:01 UTC). Once nothing is prefilling,
  generation jumps to ~170-200 tok/s with 9-11 lanes at ~60k (01:50:07-01:50:37 UTC). That ~200 tok/s at 60k with
  ~10 lanes is the only clean long-context decode glimpse so far (supplement, not headline).
- KV capacity is NOT the lane limit at 60k: Running reached 14-15 lanes at 94-97% KV usage, matching the engine's
  "8.3x at 131k" (~1.09M tokens; the 344,352 "KV cache size" line undercounts on this hybrid GDN model). At 110k the
  engine fits ~8-10 lanes. (An advisor read of 344k as the hard pool, i.e. ~5 lanes at 60k, is contradicted by the log.)
- MTP acceptance falls with context and with prefill interference: ~5 on short prompts, 3.2-4.2 at 60-110k.
- Implication for real runs: xhigh contexts grow by DECODE, but every time a lane finishes a puzzle a new prompt is
  prefilled; with prompts of a few k tokens that interruption is small. The real-pipeline stick (b02) measures it.
- Startup to ready this run: 867.8 s (~14.5 min); wheel install ~5.2 min (10 s -> 321 s), server launch->ready ~9 min.
- Gate printed "FLASHINFER is still present — the drafter was not pinned" (the documented sm_89 trap); no crash.
- usage_fallback was true in both phases (streaming usage stats missing), so per-lane token counts came from the
  fallback path; the /metrics cross-check agreed (16.1 vs 15.8 tok/s in phase 2).

## Next up
0. (DONE 22:26: b02 pipeline stick launched.) PROGRAM.md changed mid-tick (Son, 20:55 and 21:00): the headline measuring stick must be the REAL pipeline
   (the 16.11 notebook's server + solving pipeline on public ARC-AGI-2 eval, xhigh thinking, full lanes, timed from
   kernel start, reporting tok/s as contexts grow past 60k and 100k), and every run captures a torch profile + startup
   phases. b01 is the synthetic long-prefill probe: keep its numbers as a supplement (KV capacity, decode at long
   KV). Next build: bench_cell variant that runs the real pipeline cell with a time cap and a /metrics sampler
   bucketing tok/s by running context, plus a profiler window (vLLM start_profile/stop_profile endpoints need
   VLLM_TORCH_PROFILER_DIR set at launch).
1. Harvest b01 (fill the table: one row per phase, ctx ~60k and ~110k). Sanity: GPUs 4x L4, lanes chosen from the
   engine's own "Maximum concurrency" line, usage_fallback false, decode_tok_s vs decode_tok_s_from_metrics agree.
2. Repeat baseline once (decide nothing from one run), then K4V4 KV cache (Son: "start with K4V4"). First check which
   4-bit KV dtypes vLLM 0.19 + TRITON_ATTN accept on sm_89 (the wheelhouse is on the Kaggle dataset; inspect the
   vllm package's CacheDType list) before burning a run.
   **Checked 12-Oct 02:15 UTC (Dr. Opus, autoresearch-arena):** stock vLLM 0.19.0 has NO 4-bit KV: CacheDType is
   auto/float16/bfloat16/fp8/fp8_e4m3/fp8_e5m2/fp8_inc/fp8_ds_mla only. Inspected, not inferred: the wheelhouse's
   SHA256SUMS lists vllm-0.19.0-cp38-abi3-manylinux_2_31_x86_64.whl as 2d0e5fae...41cf, byte-identical to PyPI's
   official 0.19.0 wheel (torch 2.10.0, CUDA 12.8 wheels, flashinfer 0.6.6). 4-bit KV arrived later: turboquant_k8v4 / turboquant_4bit_nc / nvfp4 in v0.20.0, and
   int4_per_token_head in v0.26.0 (int4 + one Hadamard rotation + one fp32 scale/zero per token per head). In v0.31.0
   (latest, 5-Oct) the TRITON_ATTN backend lists int4_per_token_head / int8_per_token_head / fp8_per_token_head and its
   supports_compute_capability() is True for every GPU, so on L4 this is a wheelhouse upgrade (vLLM >= 0.26 with a
   matching torch) plus `--kv-cache-dtype int4_per_token_head`, not a kernel port. Upgrade risk: the sm_89 FlashInfer
   trap and the MTP drafter's backend choice the notebook documents must be re-checked on the new version.
   Available on 0.19 today: 4-bit WEIGHTS (W4A16 Marlin). Candidate RedHatAI/Qwen3.8-27B-INT4 (compressed-tensors,
   int4 sym g128, AWQ+GPTQ; GDN linear_attn, lm_head and the MTP layer left in BF16, so qwen3_5_mtp keeps working;
   19.5 GB vs 30.9 GB FP8; RedHat's own recovery vs BF16: GPQA 98.5%, AIME25 98.7%). Accuracy checks of both on
   Jethro (drift probe, Son's kl_compare metrics) are running from autoresearch-arena arc2/accuracy.
   vLLM's int4 KV code (v1/attention/ops/int4_per_token_head.py) is byte-identical in v0.26.0, v0.31.0 and Jethro's
   build, so Jethro's check is like-for-like for any Kaggle upgrade >= 0.26. v0.31 also has
   speculative_config.attention_backend / kv_cache_dtype to pin the MTP drafter explicitly. v0.31 pins torch 2.13.0,
   so a submission needs a new offline wheelhouse whose torch imports cleanly on the L4 driver first time (no
   reinstall-and-restart path); a bench run can simply pip install with internet on.
   Drift gate, written before any number (vs control = official FP8 weights + fp8 KV, TRITON_ATTN): floor F =
   control scored twice with different batching; reference R = BF16 KV vs control (the FP8 KV cost already shipped).
   PASS: drift <= R + F, recorded-token mean logprob down < 0.01, top-1 agreement within 1 point of R's.
   FAIL: drift > 2(R + F) or logprob down > 0.03. In between: paired accuracy run on Jethro before shipping.

## Mechanics (learned 11-Oct)
- Builder: `~/bubba-workspace/tools/arc2_tps_bench/build_bench.py --name <variant> [--owner markbarney
  --tasks-dataset competition] [one change flag]`; bench cell `bench_cell.py`. Output under
  `/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2/tps-bench/<variant>/`. Then `kaggle kernels push -p <dir>`
  and `kaggle_runs.py register`.
- **11-Oct 21:22, the Boss: markbarney spare hours ONLY. Son's hours are needed for ARC-3, so sonphamorg is out too.**
- (superseded) **11-Oct 21:20, Son: do NOT use Ronen's account at all (he's not on ARC-2). Budget = markbarney above reserve,
  then sonphamorg keeping >= 10 h for Son's submission.** History of the Ronen attempt, for the record:
- **scizical (Ronen) can't run this yet:** (a) it has not accepted the ARC-AGI-2 competition rules, worked around
  with private dataset scizical/arc2-public-tasks-bench (public eval + training + test challenge files); (b) a CLI
  push of new kernel scizical/arc2-tps-bench with machine_shape NvidiaL4 landed on **2x Tesla T4** (gate killed it in
  ~1 min, v1 status ERROR). Fix needs someone with Ronen's browser login to set "GPU L4 x4" once on that kernel, or
  Ronen's account lacks L4 access. Until then benches go on markbarney (spendable 4.9 h at 21:00; mind the reserve).
- markbarney push with machine_shape NvidiaL4 + competition source: accepted, stays RUNNING past the gate.
- L4x4 may bill quota at a higher rate than 1 GPU-hour per hour (an 8-Oct doc says ~double). Check the hours tool
  before each launch; do not assume 40 min = 0.67 h.

## Startup phases (b01 v1, 11-Oct, vLLM 0.19 TP4 FP8, from kernel log + vllm_server.log, UTC)
Kernel start -> wheel install done ~6.5 min (13 s -> 401 s). Engine init 01:08:45. Weight load 62.5 s (+0.9 s MTP head).
torch.compile 112 s (graph compile range 1-2048 alone 83 s) + 17 s second compile (drafter). Initial profiling/warmup
run 129 s (EngineCore logs "no shm broadcast block in 60 s" x4 during it). CUDA graph capture/profiling ~01:15:43-01:16:2x.
API ready 01:16:26; notebook saw it at ~968 s after kernel start = **~16 min to first token**. Biggest removable startup
buckets: wheel install (~6.5 min), warmup/profiling run (~2 min), torch.compile (~2 min, cacheable).

## Results
**Read of v3 (Dr. Opus, 12-Oct 03:45 UTC):** at real depth the baseline makes about 260 tok/s with 16 lanes. Steps take 180-225 ms whatever the depth, and MTP acceptance falls from about 4.5 to 3.25 once thinking passes 30k. The 16 lanes nearly fill the KV pool by 60k (peak 0.947), so lanes cannot be added without a smaller cache. 1,000 tok/s needs roughly 4x this. More lanes (4-bit KV) multiply it if the step time does not grow with lanes; bench4 measures exactly that. The ~200 ms step is about 3x the bandwidth floor, so overhead (launches, the 48 GDN layers' Triton kernels on sm_89, the six sequential MTP passes) is the other target.
| date (ET) | account | variant (one change vs best) | lanes | ctx | overall tok/s | decode tok/s | ms/step | MTP accept | startup | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 6-Oct | markbarney | baseline save run (FP8 w, FP8 KV, TP4, MTP6, TRITON_ATTN) | 16 | short | 381 | peak ~577 | - | ~5.0 | ~11 min | from save-run log; short prompts only. KV pool 344,352 tokens; engine max concurrency 8.30x at 131k |
| 11-Oct 20:57 | scizical | b01-baseline | - | - | - | - | - | - | - | VOID: landed on 2x T4, gate stopped it |
| 11-Oct 21:23 | markbarney | b01-baseline-mb v2 (synthetic: 60k/110k prompts, 2k gen) | 15 / 8 | 60k / 110k | 36.8 / 6.3 (PREFILL-BOUND, not comparable) | ~170-200 at 60k with 9-11 lanes, no prefill running (log glimpse); phase-2 window 15.8 (polluted by prefill) | 1,555 at 110k (polluted) | 4.17 at 110k | 14.5 min | 4x L4 confirmed; prefill ~1,200 tok/s; 2 timeouts + 6 deadline cuts in phase 2 |
| 11-Oct 21:00 | markbarney | b01-baseline-mb v1 | - | - | - | - | - | - | ~16 min | ERROR: bench cell numpy import crash after server ready; startup phases logged above |
| 11-Oct 22:26 (harvested 12-Oct 03:45 UTC by Dr. Opus) | markbarney | b02-pipeline-stick v3 (REAL pipeline, public eval, xhigh; baseline 0.19 FP8 w, fp8 KV, TP4, MTP6, TRITON) | 16 | <30k / 30-60k / 60-100k | **209.8 from kernel start, 260.2 from ready** | 328.6 / 263.3 / 231.2 | 181 / 198 / 224 | 4.46 / 3.25 / 3.23 | 860 s | 931,751 tokens generated in the cap; peak KV 0.947 at 16 lanes (pool est 1.09M), 0 preemptions; profiler 404 on 0.19; 5 tasks finished, 3 fully right (eval score 2.33 on 120 = a plumbing check, not a score) |
