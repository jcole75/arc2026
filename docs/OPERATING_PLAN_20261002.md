# Operating plan from 2026-10-02 (delegated program)

Mandate (user, 2026-10-02 evening): run submissions and research; one submission per day; GH200 allocated by
evidence; Kaggle L4x4 visible runs ≤ 2 h/day; remaining vast.ai credit (~$13) only; document everything;
notebooks self-contained for open-source release; gather intelligence (Kaggle discussions/code, papers, x.com).

## Position (2026-10-02)

- Best public 30.14 (Sep 8, Qwen93k + DRM ensemble); NVARC-family reruns 27–32; gold line ~34–38.
- Levers with evidence: (1) a fallback that fills NVARC's empty slots in the ~4 h residual: direct prompting
  (9–12/50 on holdout30 per 2 h on 4x4090, ~+2–3 LB points ceiling) or the agent with the 64k cap fix;
  (2) a stronger primary: the 27B NVARC-style continuation (segment-1 eval running), or NVARC at more TTT
  items if L4 time allows; (3) DRM cohort clustering (free on Kaggle, within noise locally).
- Dead ends recorded: low reasoning effort; larger agent context alone; fp8 KV; skill library/retrieval.

## Daily cadence (Central time)

- Morning: read overnight results (watchers), update the ledger, choose the day's candidate, build/push by
  early afternoon so a trimmed canary (≤ 40 min) can run and be inspected; submit by ~5 pm with margin
  before the 7 pm reset. Late-day fallback: resubmit the best known version for a fresh draw.
- Submission watcher per submission (`work/submission_watch/`), polling from T+10 h.
- Evening: GH200 scheduling for the night; intelligence sweep twice a week (Kaggle discussions, code tab,
  arcprize.org, x.com/@arcprize), noted in `docs/experiments/intel_*.md`.

## GH200 decision tree

- Segment-1 eval (TTT10/AIRV10 holdout30) result R vs pre5000 = 0/30:
  - R ≥ 3/30 top-2: continue segments with micro-batch 4 (`driver_from_seg2_mb4.sh` after a 2-step canary);
    eval after each segment; consider r64 from a new line if the curve flattens.
  - R ≤ 1/30: stop the 27B continuation; GH200 goes to fallback research (direct-prompt second attempts,
    100k caps, hole-targeting policies) and NVARC time/accuracy trade-offs (TTT items vs L4 time), plus
    RFT of the 27B on verified ARCsmith trajectories if the agent returns to the plan.
  - 2/30: run the pre5000 baseline under the same protocol and one more segment before deciding.

## Candidate queue for submissions

1. Direct-prompt fallback with whatever the v3 canary shows (fix if the phase failed).
2. Direct fallback + KGMon targeting (holes first, then lowest-KGMon attempt-2 slots) on the v18 machinery.
3. Agent fallback with the 64k cap proxy (built: `arc2026-nvarc-arcsmith-cap64k-fp8-20261002.ipynb`, bf16 KV).
4. NVARC TTT items 64 with the direct fallback, if NVARC's L4 timing leaves ≥ 2 h residual.
5. DRM-cohort-clustered Qwen93k + DRM ensemble (needs the encoder bundled; free on Kaggle).

## State at end of 2026-10-02 (22:20 CDT)

- 27B continuation parked after segment 1 scored 0/50 (full protocol). A 60-step micro-batch-4 speed test is
  running to quantify the faster recipe; the decision whether to restart (mb4, possibly r64, ~1M examples)
  is taken in the morning against the GH200's alternative uses.
- GH200 overnight: direct-prompt ceiling test on holdout30 (xhigh, cap 98,304, 2 attempts, c16,
  `direct_xhigh_96k_a2_gh200_20261002`), to set the fallback's cap and attempt policy.
- Kaggle: direct-fallback v4 (newline fix) queued for its canary; it is the leading candidate for the
  2026-10-03 slot if the canary passes. In parallel, build the original-4B primary with the public recipe
  (r=256, alpha=32, 16 train augs, 1,200 s task cap, full clock) on the v13 lineage as the next primary.
- Local 3090: 4-bit segment-1 eval running under a 280 W cap (crash diagnosis: Xid 79 x3, card trains at
  x8 of x16; reseat/PSU check recommended to the user).

## 2026-10-03 morning plan (written 02:55 CDT)

Overnight findings: GH200 direct prompting at a 96k cap with two attempts scored 18/50 on holdout30
(NVARC-93k: 11/50; union 23/50); NVARC leaves almost no empty slots, so the value is in replacing its
attempt 2 on low-confidence items (NVARC a1 + direct a1 as attempt 2 = 16/50 vs 11/50). Built
`arc2026-nvarc-direct-kgmon-fallback-20261003.ipynb` (v18 base, KGMon fraction 0.30, direct cap 98,304,
2 attempts, first attempts first) and pushed it as `jcole75/nvarc-direct-kgmon-fallback` v1 for a canary.

Submission order for today's slot (deadline 7:00 pm CDT; submit by ~5 pm):
1. direct + KGMon notebook, if its canary passes (acceptance report + DIRECT_FINISHED receipt);
2. else direct holes-only v4, if its canary passes;
3. else resubmit v13 (29.44) for a fresh NVARC draw.
Watcher for whichever is submitted. Next build: original-4B primary with the public recipe (r=256, α=32)
under the same direct+KGMon fallback.
- 03:35 CDT: `jcole75/nvarc-direct-kgmon-fallback` v1 pushed (Kaggle's limit is 1,000,000 characters of
  cell source; the agent-only bundle files were dropped in direct mode: 36 cells, 375k chars). Its canary
  and the holes-only v4 canary are both queued; whichever passes first with a sane DIRECT_FINISHED receipt
  is today's submission, direct+KGMon preferred.
- 05:45 CDT: v4 holes-only canary ran the whole chain but every visible request capped at 24,576 tokens
  (xhigh answers never finish under 32k; L4 ≈ 34 tok/s per stream). Fixes: visible runs use low effort;
  the runner now sizes late launches to the remaining clock (`--hard-deadline-seconds`,
  `--stream-tokens-per-second 30`, skips launches that cannot reach 49,152 tokens). KGMon kernel: v1 still
  queued (4 h in queue, keeps its position), v2 cancelled, v3 (final code) pushed behind it. GH200: direct
  holdout30 at effort=high (same protocol) to see whether high buys more attempts per L4 hour.
- 05:37 CDT: built the original-4B primary on the direct+KGMon machinery
  (`scripts/create_original4b_direct_kgmon_20261003.py` → `notebooks/arc2026-nvarc-orig4b-direct-kgmon-20261003.ipynb`):
  sorokin 4B, r=256 α=32, 128 training items, 1,200 s per task (our 32.36 recipe = public 33.89 recipe),
  direct fallback on whatever residual remains. Pushed as `jcole75/nvarc-original-4b-direct-kgmon-fallback` v1.
  Cancelled the KGMon v1/v3 queue entries and re-pushed KGMon as v4 with a 50-min visible clock so both
  canaries fit the 2 h/day L4 budget. Submission preference for today: original-4B notebook if its canary
  passes, else KGMon v4 if its canary passes, else resubmit v13.
- 05:45 CDT: target-selection analysis (audit doc) showed the lowest-30% KGMon band holds only 2 of the 7
  outputs direct fixes on holdout30; smallest-first ordering beats KGMon ordering at every budget. Both direct
  notebooks now admit every answered item and order targets holes-first, smallest-first. Re-pushed:
  `nvarc-original-4b-direct-kgmon-fallback` v2 (started running immediately) and `nvarc-direct-kgmon-fallback`
  v5 (queued). GH200: `high` run in progress, then a queue (`gh200_direct_queue.sh`) runs an xhigh seed
  replicate and a `medium` run so the box no longer idles between decisions.
- 06:45 CDT: original-4B canary v2: NVARC side healthy (r=256, 1,200 s cap, admission at 1.0 selected all
  eligible items); direct phase hit the 24k visible cap on all 8 requests even at effort=low. Visible runs now
  send no-think requests (`--no-think`, template supports `enable_thinking=false`); v3 pushed (~46 min of L4
  used by v2; v3 ≈ 50 min; the 93k KGMon v5 canary is cancelled to stay inside 2 h). GH200: the NVFP4 chat
  template maps "high" to xhigh, so the `high` run was a same-seed xhigh replicate; stopped it after 31
  requests, queue moves on to the seed-20261003 xhigh replicate and the `medium` run.
- 09:17 CDT: original-4B canary v3 passed (direct phase 10/10 parsed with no-think requests, 6 slots filled,
  COMPLETE in ~43 min). **Submitted v3** (2026-10-03 14:17 UTC) as today's entry; expected hidden finish
  ~9:20 pm CDT. L4 visible use today: v2 46 min + v3 43 min = 89 min. The 93k KGMon direct notebook (v5
  code) keeps its canary for a later day. pre5000 local eval 0/30 (27B continuation stays parked).
- 09:50 CDT: GH200 queue after the direct arms (seed-2 xhigh replicate at 88/100: top-1 14, top-2 18 so
  far; `medium` next): NVARC-93k holdout30 recipe arms via `run_primary_lora.py`
  (`nvarc_ttt_r11/nvarc_queue_20261003.sh`): (1) 128 items with r=256 α=32 — the public LoRA recipe on the
  clean model, against the existing r=64 α=128 arm (11/50); (2) 256 items r=64 α=128 — value of TTT beyond
  128. Rationale: on the 93k, 32 → 128 items moved holdout30 from 6/50 to 11/50, so NVARC time is worth more
  than direct time; the LB gap between 93k and original-4B lineages is confounded with r/α.
- 09:25 CDT: local 3090 arm launched with the same frozen Kaggle component and runtime
  (`/media/jcole75/8T/arc2026-runs/nvarc_ttt_local3090/launch_arm.sh`, bundle copied from the GH200, 93k
  shards hash-identical): `nvarc93k_t16_r64a128_holdout30_3090` = replicate of the GH200 11/50 arm, to
  measure NVARC's own draw-to-draw variance before reading the r=256 α=32 and 256-item arms.
- 10:45 CDT (user question on serving stacks): 27B serving speed is a minor lever while NVARC saturates the
  clock; SGLang parked (Ada NVFP4 kernel support unknown, new Kaggle wheel pack needed). Free lever: the L4
  server is latency-bound (34 tok/s per stream at 5 and at 8 streams), so the next direct canary runs
  `max_num_seqs=16` / `direct_concurrency=16` and reads aggregate tok/s from DIRECT_FINISHED. NVARC inference
  on vLLM is not a drop-in (turbo-DFS over logits + per-task LoRA; ~25–30% of task time). Training throughput
  is the lever: queued `nvarc93k_t16_r64a128_bs4_holdout30` (per-device batch 4) on the GH200 behind the
  recipe arms (`nvarc_queue2_20261003.sh`); the 3090 runs the same config for memory/speed after its replicate.
- 15:20 CDT: NVARC recipe arms so far (93k, holdout30): r=64 α=128 128 items 11/50 (GH200) and 9/50 (3090
  replicate); r=256 α=32 13/50; 256 items 9/50. LoRA settings within noise, more TTT data saturated.
  Timing (3090): median task 352 s at 128 items, training ~106 s of it, so inference/rescoring dominate;
  batch-4 training is only ~24% faster on training. Queued on the GH200: batch-4 accuracy arm, then
  inference views 8 and 32 (`run_primary_relaxed.py` honors `NVARC_INFER_PERMUTE`). The 3090 runs the
  batch-4 arm now and times the 8-view arm next. Submission watcher polls from 7:17 pm.
- 18:50 CDT (user idea: start zero-shot, 0/1/1, escalate): queued GH200 zero-shot arms (no TTT, 8 and 16
  views; `NVARC_ZERO_SHOT=1` no-op trainer in `run_primary_lora.py`) behind the 32-view arm and the 8-view
  math-SDPA rerun, to measure the zero-shot solve rate and how many solves sit in the confident band. Sizing
  note: a zero-shot stage only pays if its confident-correct fraction is large, because escalated tasks pay
  the stage twice unless stage-1 candidates/adapters are reused; the 3090 will time the zero-shot stage next.
- 21:05 CDT: **2026-10-03 submission scored 29.86**, runtime 11.6–11.75 h. One draw of the public recipe,
  inside the 28–30 band of our recent draws; confirms the user's read that 128/16 often lands ~29 on L4 and
  that NVARC saturates the clock. Tomorrow's candidate: same notebook with 8 inference views (holdout30 9/50
  vs 9/50 at 16 views, −35% NVARC time; GH200 second draw pending tonight) and 16 direct streams, so the
  fallback gets several hours; batch 4 dropped (no extra saving at 8 views). Built now, pushed after midnight
  so the canary counts against 2026-10-04's L4 budget; submit by early afternoon if the canary passes.

## 2026-10-04 (written 00:05 CDT)

- Views evidence (93k, holdout30): 16 views 11/9/13 (mean 11), 8 views 9/6/8 (mean 7.7), 32 views 10; so
  8 views costs ~3/50 off-clock while saving ~35% of NVARC time. Zero-shot 3/50 (closed). 256 items 9 (closed).
  Batch 4 no gain at 8 views (closed). r=256 α=32 ≥ r=64 α=128 (13 vs 11, one draw each at 16 views).
- Today's slot: v4 (orig 4B, 128 items, r=256 α=32, **8 views**, 16 direct streams) if its canary passes;
  tests whether freed time + direct beats saturated 16-view NVARC (29.86 yesterday at full clock). If v4
  scores below the 28–30 band, 2026-10-05 reverts to 16 views; if at or above, keep and iterate on the
  direct side. Fallback for today: resubmit v3 (16 views) for a second draw.
- 3090: 16 views with merged 8-prompt DFS batches (speed lever that keeps every view). GH200: zero-shot
  arms (research), then idle → queue a 16-view + `NVARC_INFER_BATCH=8` accuracy arm there too.
- 03:00 CDT: v4 canary still queued after 5.7 h (L4x4 pool jammed). Decision rule for today: if the canary
  has not run by 2 pm CDT, submit v4 without it. Its only untested-on-L4 changes vs the verified v3 are
  8 views (the chunked DFS path, which every public-mode canary already exercises at 2 views) and 16 direct
  streams (run on L4 by the agent notebooks); the direct-phase code is v3's. Merged DFS batches (−18% time,
  all views kept) are the 10-05 candidate once the size-guarded version passes on the 3090.
- 06:05 CDT: **v4 canary failed at 400 s: the 27B dataset `jcole75/qwen38-27b-nvfp4-hf-snapshot` is gone
  from Kaggle** (API 403; Kaggle silently dropped it from v4's inputs; v3's hidden run at 14:17 UTC yesterday
  still had it). NVARC itself completed in 376 s. The exact snapshot (config sha 1b3c7186…) exists only on the
  GH200 (22 GB); the local ThinkingCap NVFP4 copy is a different model. Recovery: rsync GH200 → local, create
  `jcole75/qwen38-27b-nvfp4-hf-snapshot-v2` with the local Kaggle CLI, rebuild with `--model-dataset`, re-push.
  Today's submission slips to whenever the dataset is attachable; fallback is v3 resubmission (its hidden run
  would also lose the direct phase but keeps the NVARC answers).
- 06:45 CDT: snapshot pulled from the GH200 (8-stream ssh range download, 27 min; all checksums match) and
  the upload of `jcole75/qwen38-27b-nvfp4-hf-snapshot-v2` (22 GB) started from this machine. Both direct
  notebooks rebuilt against the new slug (c16; original-4B at 8 views) and staged. Next: when the dataset is
  processed, push the original-4B notebook (v5) and canary; submit today if the canary passes, else v3 resubmit.
- 08:55 CDT: leaderboard profile written (`docs/experiments/leaderboard_profile_20261004.md`). Pivot: the
  27B direct solver becomes the primary candidate (ARC Prize: 42.4% at xhigh; our holdout30 36.7% macro per
  run vs NVARC 22%); throughput on L4x4 is the constraint. GH200 direct queue reordered: low×8, uncapped
  xhigh×2, xhigh 98k×4 new seeds. Next notebook build: direct-primary (27B from minute 0, smallest-first,
  c16), NVARC in the remainder or on a 2+2 GPU split (timing canary needed).
- 09:47 CDT: backup upload `jcole75/qwen38-27b-nvfp4-hf-snapshot-v2` complete (22 GB, 3.3 h), Kaggle
  processing. Today's notebooks use the public byte-identical `sayandeepbhowmick/qwen38-27b-nvfp4`; the v2
  copy is the fallback if that one disappears. v5 canary still queued (pushed 08:15).
- 10:50 CDT: user judged v5 a wasted slot; today's submission is the **93k direct notebook**
  (`nvarc-direct-kgmon-fallback`, 32/16/8 NVARC ≈ 8 h, then the 27B at c16 on all answered outputs + holes,
  public NVFP4 dataset) — the "fixed version" of the 2026-10-02 fallback entry. Push blocked by Kaggle's
  2-session limit (user's ARC-3 kernels); a retry loop pushes when a slot frees, then submit from the editor.
  Serving study: single L4 closed TP=1 (NVFP4/W4A16 OOM at load; llama.cpp Q2 33 tok/s per GPU). 2×L4
  instance (54168542, $0.67/h) running NVFP4/FP8/W4A16 at TP=2, c4–c32. GH200: low×8 closed (1/50, 16%
  parse); uncapped xhigh running, then 4-seed xhigh, then W4A16 accuracy. 3090: 8-view + guarded merge.
- 11:40 CDT: **submitted `nvarc-direct-kgmon-fallback` v7** (93k 32/16/8 + direct c16 admit-all, public
  NVFP4 dataset) from the editor; its visible run is queued as the canary. Cancelled the queued v5 (orig4b
  8-view) and v6 runs. The fast-pass direct-primary notebook
  (`notebooks/arc2026-nvarc-orig4b-fastpass-direct-primary-20261004.ipynb`, 8 items/8 views/180 s cap, then
  the 27B for ~9.5 h) is built but unused; tomorrow's choice depends on tonight's score and the 2×L4 TP=2
  throughput numbers.
- 15:30 CDT: 10-04 submission (v7, 93k + direct) **threw in the hidden run within 1 h**; all inputs verified
  present; v7's visible run (diagnostic) running. Uncapped xhigh measured 24/50 (vs 18–20 at 98k): builders now
  245,760. Serving research + sweeps closed DFlash2, MTP-3, fp8 KV, 2×TP=2; TP=4 stays. Own copies on Kaggle:
  `jcole75/qwen38-27b-nvfp4-hf-snapshot-v2`, `jcole75/vllm0300-cu130-py312-wheelhouse` (vLLM 0.30, 196 wheels).
  Pushed **`jcole75/nvarc-orig4b-direct-v030` v1** for its canary = 10-05 candidate: orig4b NVARC 32 items/8 views
  (~5 h), then 27B uncapped xhigh c32 for ~7 h on vLLM 0.30, fp16 SSM state, prefix caching off. Expected:
  ~60% of tasks get one uncapped 27B attempt on top of NVARC (holdout30: NVARC 11 → union ~19/50).
- 16:50 CDT: **Root cause of v7's hidden failure found** from its visible run: Kaggle now mounts kernel sources
  at `/kaggle/usr/lib/pip-install-unsloth-flash-patch` (was `/kaggle/usr/lib/notebooks/sorokin/
  pip_install_unsloth_flash_patch` on 10-03). `runtime_compat.py`, `starter.py` and the server import probe
  matched only the underscore form, so the utility's packages shadowed the system's compiled numpy/torch and
  NVARC exited in 44 s. Every NVARC notebook of ours (v13/v18 lineage) would fail the same way today. Fixed in the
  base builder (match both spellings; hash gate updated). `jcole75/nvarc-orig4b-direct-v030` v2 pushed with the
  fix; v1 cancelled. Also: vLLM 0.30 loads quantized lm_head and embeddings for compressed-tensors (source
  checked) → lm_head requant is a viable throughput lever (~43% of per-step bytes at TP=4 MTP-2).
- 17:10 CDT: user asked to share the GH200 with the ARC-3 session. Created `/home/ubuntu/GH200_SCHEDULE.md`
  (rules + log) and the shared lock `/home/ubuntu/gh200_gpu.lock`; proposed ARC-3 18:15→08:00 CT nightly,
  ARC-2 08:00→18:15 CT. Stopped ARC-2 queue4 after the running W4A16 arm (4-seed uncapped arm deferred).
  From now on every ARC-2 GPU job on the GH200 runs under `flock /home/ubuntu/gh200_gpu.lock`.
- 18:45 CDT: v030 canary v2 reached the direct phase: NVARC completed (mount fix works for either path),
  vLLM 0.30 wheels installed, server ready at 1,491 s with fp16 SSM + no prefix caching. It then died on
  `KeyError: 'direct_visible_reasoning_effort'`: my c32 edit put a `#` comment mid-line in the builder's settings
  update, commenting out both effort keys, the launch reserve and the deadline-sizing keys (v7 had the same bug
  and would also have failed at the direct phase). Fixed; builder now refuses to build if a required key is
  missing. Pushed v030 v3.
