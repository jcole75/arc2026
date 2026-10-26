# Max-utilization plan, 2026-10-10 evening → Kaggle quota reset (Fri 2026-10-17 19:00 CT)

Goal: best public LB score with every resource busy. Metric: expected pass@2 solves within the 11.5 h Kaggle clock
(= L4x4 tokens/s × solves per capped token, at the hidden task mix), judged by paired GH200 arms and Kaggle receipts.

## State (10-10, 20:30 CT)
- Best LB 38.61 (#17). Pending: 10-09 second-guess entry (36 h in queue), 10-10 long-27B + host tier. Kaggle queue ~33 h,
  one pending submission per team → ~1 submission per 1.5–2 days. Kaggle GPU pool: ~19 h left this week (L4x4 ≈ 2×/h);
  canaries only.
- Measured: at 32 streams full attention thrashes after ~20 min (575 preemptions/150 min, 264 tok/s avg); host tier
  +24%; 12 streams clean at 308 tok/s with KV 64%; model: 16 ≈ 370, 18 ≈ 395. Memory hole closed (accuracy loss
  below 40k; 40k gain inside noise). Prompt changes closed (prompt-opt fork). Second guess +8/97 (two seeds).
  Privileged-feedback ceiling: 44/96 wrong answers fixed (46%) → the model's ability to use feedback is large.
- GH200 queue (10-11): verify-followup replays (3 variants) → direct low-effort eval120 → fp8-KV eval120.

## Priorities (expected LB gain, cost)
1. **Throughput/coverage on Kaggle** (largest, cheap): 10-11 entry = long 27B + tier + 16 streams. 10-12: if the fp8-KV
   arm holds accuracy, 32 streams + fp8 KV (Triton, drafter pinned) + tier. Then NVARC share re-tuned from receipts;
   page-cache weight preload and prefill chunking as free minutes.
2. **Second answer** (medium): verify_alt / low-effort pass results 10-11; the winner replaces or precedes the second
   guess in the 10-12/10-13 notebook. Order policy re-simulated with measured rates (scripts/order_policy_sim.py).
3. **Self-distillation fine-tune (OPSD-style)** (long shot, largest upside; multi-day; Codex-owned): targets are the
   model's own feedback-corrected reasoning, trained without the feedback. Data from GH200 replays on ARC-AGI-2 training
   tasks + eval tasks outside holdout30; exact-gradient LoRA (scripts/rft/train_trace_lora.py, torch_segmented); serve
   with --enable-lora + rename_adapter_for_vllm.py; the logprob-applied check is mandatory; eval on eval120 vs arm (e).
4. **Learned selector** (medium, cheap): classifier over labelled traces (~600 with gold) to order slot 1 / slot 2 when
   three candidates exist (first answer, follow-up, NVARC). Train on CPU/3090; validate on held-out eval tasks.
5. **Tooling**: hidden-run receipt analyzer (NVARC time, 27B coverage, preemptions, follow-ups); coverage simulator with
   measured tok/s; parametrized notebook builder (streams, tier, fp8 KV, follow-up mode) with the canary checks.

## Resource → owner
- Claude (this session): GH200 scheduling and analysis, notebook builds, canaries and submissions, integration of Codex
  outputs, coordination with the lab / ARC-3 / prompt-opt sessions. Decisions and integration only; no long builds.
- Codex (gpt-6.1-sol, max; daily tank): the long autonomous builds C1–C4 below, run via `codex exec` from this repo with
  workspace-write + network (GH200 over ssh), one task per run, each writing a docs/experiments report and committing.
  Rule for Codex: never spend money (no cloud instances), never touch arc3-* containers/kernels, never push to Kaggle,
  respect /home/ubuntu/GH200_SCHEDULE.md and the flock; stop and write a question into the report if blocked.
- GH200: never idle; eval arms by day, OPSD data generation by night (preemptible by ARC-3 claims).
- Lambda credits: a second GH200 (or H100 80 GB) for OPSD training and parallel eval arms, if the balance allows
  (≥ ~$80 for 2 days). Balance unknown (API key is 403 here): user to supply.
- Kaggle: one canary per candidate, one submission when the previous finishes. 3090: lab session. vast: $9, unused.

## Codex tasks (run with: codex exec -C /home/jcole75/arc2026 --approve-for-me -c sandbox_workspace_write.network_access=true -m gpt-6.1-sol -c model_reasoning_effort=max -o <report.md> "$(cat docs/plans/codex_task_C1.md)"; --approve-for-me implies workspace-write and cannot be combined with -s)
- **C1 OPSD data pipeline + LoRA** (multi-day): build scripts/opsd/: (a) select ~300 ARC-AGI-2 training tasks + eval tasks
  outside holdout30 (never holdout30, never the 120 public eval tasks used for scoring); (b) GH200 first attempts at
  xhigh (direct_arm.py, c16, traces saved) in night windows; (c) feedback replay (replay_second_guess.py --prompt
  feedback) on the wrong ones; (d) dataset = prompt → corrected reasoning + answer (feedback removed) plus correct first
  attempts; (e) LoRA r32 with train_trace_lora.py (torch_segmented), held-out loss curve; (f) serve with --enable-lora,
  logprob-applied check, eval120 attempt 1 vs arm (e). Report at each stage; stop if held-out loss does not move.
- **C2 learned selector**: features from traces (length, cap hit, self-consistency between first answer and follow-up,
  DeepConf summaries, NVARC KGMon score); train/validate on the labelled GH200 runs; report precision at choosing the
  correct candidate for slot 1 vs the current direct-first rule.
- **C3 receipts + simulator**: scripts/analyze_hidden_receipts.py for the Kaggle output bundle (NVARC seconds, 27B
  outputs reached, follow-ups, preemptions from vllm_server.log, tokens/s by window); extend order_policy_sim.py with
  measured rates (308/370/395 tok/s; capped token distributions) to choose NVARC share and stream count.
- **C4 notebook builder**: one parametrized builder (streams, tier, fp8 KV + Triton + drafter env, follow-up mode,
  NVARC share) producing self-contained notebooks with the existing hash guards, plus a page-cache preload cell and
  `--max-num-batched-tokens` option; dry-run checks only (no Kaggle pushes).

## Update 20:55 CT
- Lambda credits: $1,956 nominal, plan against ~$1,500 (unbilled usage; user 10-10 21:05). Planned: second GH200 ~$220/week + training box ~$120; existing GH200 continues. A second GH200 (~$1.50/h) for the week ≈ $250; a training box for C1 fits. The
  LAMBDA_API_KEY in .env returns 403 on cloud.lambda.ai and cloud.lambdalabs.com (Bearer and Basic): a fresh key is
  needed to launch via API, or launch from the console. With a second GH200: eval arms in parallel (fp8 KV, low effort,
  W40k seed 2, follow-up variants) and OPSD data generation by day instead of by night.
- Codex: this `codex exec` has no --full-auto; `--approve-for-me` (workspace-write, automatic review of approvals) plus
  network access is the autonomous mode. C3 and C4 launched 20:55 CT; the read-only second opinion has run since 20:35.

## Update 21:25 CT — Lambda API works; H100 launched
- The 403 was Lambda rejecting Python's default User-Agent; with a browser/curl User-Agent and HTTP Basic auth the key
  works. Real prices: our GH200 (us-east-3, 192.222.56.189) bills **$2.29/h** (~$55/day, ~$1,265 to the deadline, most
  of the ~$1,500); GH200 capacity elsewhere is zero. 1x H100 SXM $4.29/h (us-south-2/us-southeast-1), 1x H100 PCIe
  $3.29/h (us-west-3).
- **Launched** gpu_1x_h100_sxm5 in us-south-2 (instance 691904c41e2b4af6956eed7d3fa62d3c, name arc2026-h100-eval-20261010)
  as a burst machine: ~2–2.5 days (~$235) for the eval backlog (fp8 KV, low effort, W40k seed 2, follow-up variants)
  and OPSD data generation, then terminate. No NFS in that region: model from Hugging Face (public NVFP4), scripts
  copied over ssh. H100 = same Hopper numerics as the GH200 for NVFP4.
- Decision for the user: keep both machines to the deadline (needs a top-up or stopping the GH200 near the end) or
  keep the H100 to bursts.

## Update 21:35 CT — C4 accepted; H100 running
- C4 (Codex): scripts/build_notebook.py + 54 tests, byte-for-byte reproduction of the 10-11 n16 notebook; options
  --streams/--tier/--fp8-kv/--follow-up {second_guess,verify_alt,low}/--nvarc-seconds-per-key/--preload-weights/
  --batched-tokens, all with hash guards and a dry-run check (docs/experiments/c4_20261010.md). Caveat: its "low"
  mode lowers only the follow-up's effort inside the same conversation; a fresh independent low-effort attempt (what
  the GH200 low arm measures) would need a new mode if that arm wins.
- H100: bootstrap 2 min; fp8-KV arm started 21:13 CT (~5 h), then W40k seed 2. GH200 capacity poller running.
- C3 (receipts + simulator) and C2 (selector) running in Codex; second opinion still running.

## Update 22:15 CT — Codex second opinion applied (scratchpad codex/second_opinion.md)
- Priorities kept (throughput → second answer → selection → bounded OPSD pilot), with stricter promotion gates:
  identical notebooks scored 36.94 and 38.61, so a candidate is promoted on receipts (coverage, preemptions), not on
  one LB draw. ~3 submission cycles fit in 6 days at a 33 h queue.
- **10-12 candidate corrected:** a doubled pool is ~59k tokens per stream at 32 streams, below 60–100k deep attempts,
  so the fp8-KV candidate is **24 streams + fp8 KV + tier**, not 32; the canary cannot show depth, so the hidden run's
  receipts decide. Hopper accuracy does not certify L4 fp8 attention/MTP numerics: the canary's parsed-answer and
  provenance checks stand in until receipts land. FP8 KV scales default to 1.0 (uncalibrated): noted.
- **W40k seed 2 dropped** from the H100; the H100 runs the verify replays after the fp8 arm (moved off the GH200), and
  the GH200 runs the low-effort arm right after ARC-3, then OPSD data generation.
- **C2's objective corrected** for the next run: pass@2 ignores slot order; value comes only from excluding the right
  candidate when three exist (first, follow-up, NVARC); promote only with a positive 95% CI lower bound.
- **C1 gets two mandatory early checks** (audit 20 corrected targets for leaked feedback; overfit-2-rows adapter proof
  of effect before corpus training) and the data wording is fixed (eval120 = eval90 + holdout30, never in training).
- **C5 teacher pilot added and launched:** Codex's pipeline (140/172 eval outputs at 480k tokens) solves 50 training
  tasks the 27B failed; host-graded programs + grids; expand only if ≥20/50 verified. Feeds C1.
- Budget: H100 stops at ~48 h (~$206); Kaggle quota planned at 2×/h (Codex suggests 4× until verified).

## Update 22:40 CT — C3 accepted; NVARC share
- C3 (Codex): scripts/analyze_hidden_receipts.py + extended simulator, 18 tests, report docs/experiments/task_c3_20261010.md.
  Canary receipts: the fast-pass NVARC took 374–391 s on the 4-task canary vs 825 s for the 1200 s/key notebook
  (~2.2× faster per task), so the 10-10/10-11 hidden runs should spend ~2–2.5 h on NVARC instead of ~5 h.
- Simulator (smaller-task proxy, 16 streams at 370 tok/s): NVARC 0 h → ~270 outputs reached, direct pass@2 ~41%;
  1 h → ~253, ~39.5%; 2 h → ~236, ~37%; 5 h → ~171, ~31% (direct only; NVARC adds its own solves on unreached
  outputs and empty slots). At the old c32 thrash rate (160–200 tok/s) with 5 h NVARC: ~75–120 outputs, 14–24%.
  Every NVARC hour costs ~1.8 points of direct pass@2; C3 recommends 1 h NVARC + 16 streams + tier.
- Decision: keep tomorrow's notebook as built (fast pass ≈ 2–2.5 h); read the first hidden-run receipts (NVARC seconds,
  outputs reached) before cutting NVARC further; the 10-12 candidate = 24 streams + fp8 KV + tier + 1 h NVARC if the
  fp8 arm holds.

## Update 23:15 CT — C2 no-go, C5 strong, C1 running
- C2 selector: NO-GO (72.5 vs 74, CI straddles 0). Closed.
- C5 teacher pilot: 44/50 verified targets at ~2.5k tokens each in 40 min; C5b expands to the remaining 112 tasks.
  Codex as teacher is the cheapest source of hard, verified training targets we have had; C1 consumes them.
- C1 (OPSD pipeline) running since ~23:00 CT; first commits add the gated training-only pipeline and the adapter
  proof-of-effect checks.

## Update 23:50 CT — C1 stopped at the GPU gate (correctly); C1b launched
- C1: gated training-only OPSD pipeline + hashed 300-task panel, 30 CPU tests; stopped before the GPU stages because
  both GPUs were busy (docs/experiments/task_c1_20261010.md). C5/C5b delivered 147 verified teacher targets meanwhile.
- C1b (launched 23:45 CT): LoRA on the 147 teacher targets through four gates (two-row adapter proof → held-out loss →
  served logprob check → paired eval120). GPU windows: H100 after its replays (~07:00 CT), GH200 after the low arm
  (~09:00 CT). If C1b stops for lack of a GPU, relaunch it when one frees.
- 23:05 CT: C1b stopped at gate 1 (both GPUs busy); 170 SFT rows prepared (132 train / 15 held-out tasks, no eval120
  overlap, 36 tests). Relaunch is scheduled for when the H100's replays finish (~07:00 CT): gates on the H100, ~8 h.

## Update 2026-10-11 01:40 CT — slot-2 regression found; 10-11 candidate rebuilt
- The 10-09 second-guess entry scored **34.03** (36.94/38.61 without it): the follow-up grid displaced NVARC's top answer
  from slot 2 on every output the 27B answered, and the replay never measured it against NVARC's answer. The pending
  10-10 entry carries the same policy and will read low by a similar amount.
- 10-11 candidate rebuilt as `...-n16-nvslot2-v030`: order [27B first, NVARC top, 27B follow-up, NVARC second], so the
  follow-up fills only holes and duplicates; canary re-queued behind the pending entry. The fp8 candidate for 10-12
  gets the same fix (script now takes --base/--out).
- Consequence for the second-answer work: a 27B second answer only matters where it beats NVARC's top answer or fills a
  hole; the verify/low replays must be read against that bar. Codex task C6 (running) builds the expected-score model
  (NVARC share × stream count × slot policy) calibrated on 34.03 / 36.94 / 38.61 / NVARC-only ~29.
- Rule added: every slot change is measured against what it displaces.
- 01:50 CT, C6 (expected-score model calibrated on 34.03/36.94/38.61/~29; docs/experiments/task_c6_20261011.md): central
  parameters 27B first-answer accuracy 34.6% at the hidden mix, NVARC right on 25% of the outputs the 27B gets wrong,
  follow-up rescue 10%. n16 + 2.3 h fast-pass NVARC + NVARC in slot 2 ≈ **42.1** (range 30–46); zero NVARC with the
  follow-up in slot 2 ≈ 29.6; 1 h NVARC ≈ 35.0 (partial coverage hurts); KGMon-based per-output choice +0.4, unidentified.
  Decision: the 10-11 candidate as rebuilt (fast pass, NVARC slot 2) stands; do not cut NVARC below the fast pass;
  the same for 10-12 with fp8 KV if the arm holds. Rankings can flip within the uncertainty.
- 02:00 CT, C7: builder has --slot2 {nvarc_first (default), follow_up_first}; 79 tests; n16 nvslot2 and all historical
  notebooks reproduce byte-for-byte; the 10-12 candidate (n24 + fp8 KV + tier + slot-2 fix) is built and staged at
  kernels/direct_chain_sg_long27b_offload_n24_fp8kv_nvslot2_20261011/push, pending the H100 fp8 arm's verdict.
- 02:10 CT: automation for the morning: the n16 nvslot2 canary pushes once the pending 10-10 entry scores; if all 8
  checks pass with 0 direct errors it is submitted automatically when no entry is pending. The n24 fp8 canary waits
  for that canary plus a GO line in scratchpad/fp8_verdict.txt (written after reading the H100 fp8 arm). Codex C8 is
  reviewing the fp8 notebook's server plumbing read-only.
- 02:25 CT, C8 (read-only review of the n24 fp8 notebook): all six wiring checks PASS (fp8 KV flag, Triton flag,
  server_env reaches the vLLM subprocess, offload + prefix caching, 24 streams on server and client, merge order).
  Cosmetic FAIL: stale "27B answers first" comments/labels. Real caveat: stock vLLM 0.30 has no VLLM_FORCE_ATTN_BACKEND
  and the drafter picks its own backend; on L4 a FlashInfer fp8 drafter would crash. The canary (MTP decode on L4)
  is the gate; checking 0.30's speculative config for a drafter-backend key.
- 02:15 CT, C7b: --fp8-kv now writes {"method":"mtp","num_speculative_tokens":2,"attention_backend":"TRITON_ATTN"}
  (vLLM 0.30's SpeculativeConfig.attention_backend; the VLLM_FORCE_ATTN_BACKEND env var does not exist in 0.30); 84
  tests; fp8 candidate regenerated and restaged with the drafter pinned; stale merge comments fixed.
- 02:15 CT: H100 fp8 arm at 91/172 after 5 h (reported KV pool 1,050,091 tokens with fp8): about half the GH200's
  pace, so the verdict lands ~06:45 CT, the H100 replays ~06:45–11:00, C1b's gates after that. Waiters are
  marker-based; no re-timing needed. (H100 + Triton + fp8 KV decode is slower than the GH200's default backend.)
- 02:30 CT: Kaggle returned HTTP 400 on the push with a 61-character title; renamed to `arc2-n16-tier-nvslot2-v030`
  and `arc2-n24-fp8kv-tier-nvslot2-v030` (short titles) and pushed the n16 canary immediately: a canary needs no free
  submission slot, only the submission does (one pending per team). Receipts ~03:15 CT; the submission goes
  automatically once no entry is pending (the 10-10 entry is in a ~33 h queue plus a 12 h run).
- 03:15 CT: n16 nvslot2 canary v1 ERROR: acceptance check `nvarc_primary_inference_completed` false because one NVARC
  inference batch (36a08778 test 2) hit its public-mode deadline (120 s, partial) on a slow machine; the primary pass
  itself succeeded (4 tasks, 515 s) and the slot order behaved as designed (NVARC in slot 2 on 4/5 outputs, the
  follow-up only on the task NVARC had not answered). Timing variance, not a code issue; v2 pushed with a fresh
  watch + auto-submit loop. If v2 fails the same way, raise MAX_SECONDS_PER_KEY to 240 (+~0.5 h NVARC on hidden data).
- 03:45 CT: n16 nvslot2 canary **v2 passed all 8 checks** (my v2 auto-submit script had a path bug and printed a false
  NOGO; the receipts are clean). Submission queued for when no entry is pending (the 10-10 entry is still in Kaggle's
  queue; one pending per team). Slot order verified in the receipts: NVARC top answer in slot 2 where NVARC answered,
  the follow-up only on the unanswered task.
- 05:45 CT: **submitted** arc2-n16-tier-nvslot2-v030 v2 at 10:43 UTC while the 10-10 entry was still queued: the
  one-pending rule does not block while the previous entry is merely queued. Today's slot used. The fp8 auto-submit now
  fires on the next UTC day (after 19:00 CT) when its canary is clean, instead of waiting for an empty queue.
- 06:50 CT: **fp8 KV GO** (H100 arm: tokens 1.004×, solves 55 vs 57 on 147 paired outputs). Verdict file written; the
  n24 fp8 canary pushes now; auto-submit on the 10-12 UTC day if clean. H100 moves on to the verify replays.
- 07:30 CT: **n24 fp8 canary passed all 8 checks** on Kaggle L4x4 (fp8 KV, Triton, drafter pinned; 5 + 5 follow-ups,
  0 errors). Auto-submit scheduled for the 10-12 UTC day (after 19:00 CT). Kaggle quota: ~1 quota-h per session-hour
  (clean measurement), 18.27 h left for the week.
- 08:20 CT: lab's 3090 verify_alt: 8/97 new at 242k tokens per solve, no better than the plain second guess. H100 queue
  trimmed to verify_alt + alt at 32k (full-context confirmation), then C1b's LoRA gates. Second-answer prompt variants
  are effectively closed against the NVARC slot-2 bar; the remaining second-answer question is the low-effort pass
  (GH200 arm after ARC-3; lab panel arm started 08:03 CT).
- 09:10 CT: **GH200 idle 02:56–09:05 CT** (my low-effort queue waited on an ARC-3 line that never appeared; lesson in
  memory). Low-effort eval120 arm started 09:03 (uncapped; the lab finds "low" is not short on this model). ARC-3's next
  reservation starts 18:15 CT. C1b relaunched at 09:08 with both GPU windows described (GH200 after the low arm until
  18:00; H100 after its replays), so the LoRA gates start on whichever frees first.
- 09:30 CT: idle watchdog running (alerts after 20 idle minutes on either GPU). ARC-3 takes the GH200 as soon as the
  low-effort arm frees it (through 18:10 CT, then its own block), so no filler is needed today; C1b will use the H100
  if the GH200 lock is taken.
- 10:15 CT: low-effort pass closed (13/167 alone, union +2 over xhigh, 29.5k tokens per output). Second-answer work is
  done: NVARC in slot 2, follow-up as hole-filler. Remaining levers: fp8 KV (10-12 entry), NVARC share re-tune from
  receipts, C1b LoRA on the teacher targets, and 18 streams if the n16 receipts show no preemption.
- 13:20 CT: H100 32k replays (verify_alt 7/97 at 513k per solve; plain second guess 7/97 at 211k; verify 0): all
  follow-up variants closed on both machines. C1b passed gate 1 (two-row overfit + adapter proof) on the H100 at
  13:09; training on the 147 teacher targets is next, then the served logprob check and the paired eval120.
- 14:05 CT: **the desktop app crashed (~13:41 CT)** and took every local background task with it, including the Codex
  C1b run (its H100 gate-2 training died with it; H100 idle ~25 min). Relaunched everything detached (`setsid nohup`):
  C1b (continue from gate 2, remote jobs nohup'd on the H100), the Kaggle watchers, the fp8 auto-submit (10-12 UTC),
  the GH200 capacity poller, the idle watchdog, and the H100 40-hour reminder. Waiters that print results are
  re-attached to the detached scripts' logs.
- 14:35 CT: Jack's Qwen3.8-27B tuning synthesis copied to docs/reference/ (from arc3-agent-research f3f0d4e). Its
  checks that bear on C1b: LoRA must include MLP targets (DeltaNet projections only as an ablation); adapter names must
  map to vLLM's packed names (partial-adapter guard is in 0.29+); unpacked samples and inspected masks; like-with-like
  logprob parity with tails; a 2e-5 vs 5e-5 LR pilot; verified-repair SFT as the cheap comparator (what C1b does);
  group-size arithmetic for any later RL (p=0.01, G=4 → 3.9% informative groups). Task C1c (chained after C1b4)
  applies them.

### 2026-10-11 14:50 CT — Flash-Next claim (discussion 748082) re-assessed, still closed
One poster's unsupported "~25%" vs a measured 8.61 in the same thread; ARC-3 measures ~186 tok/s on the GH200 with
cpu offload (vs ~700 for our 27B); ~81 GB GPU-resident NVFP4 weights + 105 GB bf16 PLE in host RAM; no L4 path
exists. Details and the corrected fit math in docs/experiments/flash_next_reassessment_20261011.md. No GPU time
spent; an eval120 measurement on the GH200 is opt-in only.

### 2026-10-11 15:58 CT — C1b gate 4 NO-GO was a target-format artifact; C1c rewritten (hint distillation)
C1b4 (rc=0): gates 1–3 passed (two-row proof, held-out loss 0.179, served logprob gain +0.5–0.7 nats/token on the
check rows); gate 4 gave 0/172 exact solves vs arm (e)'s 61. Cause: every training row was
`<think>{teacher's one-paragraph explanation}</think>{grid}`, so the adapter emitted 72–140 completion tokens per
output (reasoning 59–116 tokens, stop on 167/172, parseable grid on 141/172) and never reasoned. The LR pilot in the
old C1c brief would not have touched that. New C1c (docs/plans/codex_task_C1c.md; old brief kept as
codex_task_C1c_v1_superseded.md): generate 27B traces on the 147 teacher tasks with the explanation injected as a
hint (direct_arm.py RULE_HINT path), keep traces that end at the verified grid, train on (unhinted prompt → own
reasoning + grid), rerun the four gates with a completion-length pre-check in gate 4. Launched 15:58 CT on the H100
(idle since 15:18; $80 spent of the ~$206 budget).

### 2026-10-11 18:40 CT — C1c: hinted generation worked (209 train / 26 val rows, median 16k tokens); gate 2 OOMed
Yield from the hint-distillation run was good and gate 1 passed; gate 2 died after one optimizer step (CUDA OOM in
backward recompute, 76 GiB in use, 2.67 GiB alloc) and Codex wrote a NO-GO under the first-failure rule. That is an
infrastructure stop, not a gate result. C1d (docs/plans/codex_task_C1d.md) reruns gate 2 with
expandable_segments and a 32k row cap (24k fallback), then gates 3–4; chained to start when C1c exits.
- 18:51 CT: gate-2 retry launched directly on the H100 (cap 24,576 tokens: 144 train / 15 validation rows; C1c had
  already used expandable_segments, so the cap is the fix). C1d relaunched 18:56 CT to monitor it and run gates 3–4.
- 19:06 CT (00:06 UTC 10-12): fp8-KV n24 notebook auto-submitted as the 10-12 UTC-day entry (three entries now
  pending: 10-10, 10-11, 10-12). Ledger row added.
- 19:15 CT, user direction: if the hinted adapter helps on eval120 and in a submission, scale the hint set with
  puzzles from the NVARC v2 rebuilt dataset (pool `/lambda/nfs/east-3/arc2026-drm/data/nvarc_v2_rft_pool_v1`,
  540 puzzles across 9 sources), not the original NVARC set (augmentation bug).
- 19:25 CT, user: a second scaling source is the ARC Concept Forge corpus (`/home/jcole75/Documents/ARC 2026 Data`,
  payload `/media/jcole75/8T/arc2026-data/arc-concept-forge/train_safe`): 671,744 synthetic tasks from 1,312
  families, each with a rule description and an executable solver, so hints are free. Plan if the adapter helps:
  difficulty screen (one task per family, unhinted) → hint the failed families with their descriptions → traces →
  rows. The `quarantine_eval_derived` partition is public-eval-derived and stays out.

### 2026-10-11 20:45 CT — app crash at 20:23 killed every local monitor and the C1d Codex run; 10-10 entry scored 35.83
`setsid nohup` children did not survive this crash either (the app's user session scope took them). Everything is
now relaunched under `systemd-run --user` units (arc2-*), including C1d, which resumes monitoring the gate-2 retry
(still running on the H100: step 18 at 20:41 CT, loss 0.38, 68 GiB). The 10-10 11:56 UTC entry (long 27B, host KV
tier, 32 streams, second-guess still ahead of NVARC) scored **35.83**: above the 34.03 of the 10-09 second-guess
entry it extends (the tier/long-27B change is worth ~+2 there), still below chain-only 36.94/38.61 because of the
slot-2 displacement; the 10-11 (n16, slot fix) and 10-12 (n24 fp8, slot fix) entries test the fix.

### 2026-10-12 02:55 CT — hinted adapter v1 regressed on eval120 (44 vs 61); gentler retrain running (C1e)
C1d: gate 2 retry passed (held-out 0.4566 → 0.4298 at step 27, LR 1e-4, r32, 144 rows ≤24k), gate 3 passed,
gate 4 eval120 **44 vs 61** exact solves (paired −17, 95% CI [−30, −4]; 14 new, 31 lost; tokens 1.04×). Not a
Kaggle candidate. Retrain launched 02:49 CT at the synthesis's SFT range (LR 2e-5, rank 16) with the 22 rows whose
reasoning cites "the hint" removed (124 train / 13 val rows); C1e (docs/plans/codex_task_C1e.md) runs gates 3–4
with a half-panel early stop at −5. H100: $128 spent by 02:50 CT.
- 03:15 CT: GH200 was idle 02:50–03:15 after ARC-3's serve ended (next ARC-3 block 18:15 CT). Queued and running:
  unhinted xhigh pass (65k cap, c16, traces saved) over a rebuilt 540-puzzle NVARC v2 pool (60 each from 9 sources;
  `/media/jcole75/8T/arc2026-data/nvarc_v2_rft_pool_v1_20261012`, copy on the GH200 share), script
  scripts/memhole/nvarc_v2_pool_unhinted_gh200_20261012.sh; stops launching 17:15, hard stop 17:55 CT. Output serves
  either C1e outcome: own correct traces = anchor/replay rows; failures = puzzles to hint. Eval120 overlap check of
  the pool runs before any of it is used for training.
  03:25 CT: eval120 overlap check done: 0 of 540 pool tasks share an exact input grid with eval120 (receipt next to the pool).

### 2026-10-12 07:50 CT — C1e regressed too (half panel 32 vs 45, −13); C1f null-content control running
C1e (hinted, no hint-mention rows, LR 2e-5, r16) stopped at the half panel: 32 vs 45 on 86 shared outputs (paired
−13, CI [−23, −3]), H100 idle 07:18–07:42. Three LoRAs are now negative (10-07 on-policy −6 within noise; C1d −17;
C1e −13). Control launched 07:42: identical recipe on 122 of the 27B's OWN correct unhinted traces from the NVARC v2
pool pass. Within noise ⇒ the hinted data hurt; also negative ⇒ the bf16-train / NVFP4+LoRA-serve path is suspect.
Half-panel result by ~12:30 CT, before the 13:00 H100 review. Brief: docs/plans/codex_task_C1f.md.
- 08:25 CT, user: Lambda credit is down to ~$1,380 (ARC-3 ran 8×A100 overnight); terminate the H100 when convenient
  but let running work finish. Queued `work/submission_watch/h100_archive_terminate_20261012.sh` (systemd unit
  arc2-h100term-*): waits for C1f to exit and the GPU to stay free 10 min, rsyncs /home/ubuntu/runs (~15 GB) and
  H100_SCHEDULE.md to /media/jcole75/8T/arc2026-runs/h100_final_archive_20261012, verifies file counts, then
  terminates instance 691904c4… via the API. No new H100/B200 rentals without a specific, user-visible case.
- 09:45 CT: NVARC v2 pool first pass finished 09:23 CT: **295/540 correct** (137 hit the 65k cap). GH200 idle
  09:23–09:45. Queued and running: second unhinted attempt (new seed, 100k cap) on the 245 missed outputs
  (scripts/memhole/nvarc_v2_pool_attempt2_gh200_20261012.sh, same 17:15/17:55 CT stops). Correct second attempts on
  hard puzzles are on-policy RFT rows, the next fine-tune test if C1f's anchor control is clean.

### 2026-10-12 12:45 CT — C1f control regressed too: the LoRA train/serve path is broken, not the hinted data
Adapter trained on the 27B's OWN correct unhinted traces (same recipe as C1e): half panel **31 vs 44** (paired −13,
CI [−22, −4]; 5 new / 18 lost), the same damage as the hinted adapters; 8 lost outputs are shared by all three. So
the regressions come from the pipeline (bf16 LoRA training → NVFP4 + `--enable-lora` serving with MTP-2), not from
hint distillation. The served check only compares PROMPT logprobs, so a decode-path fault would pass it. All
fine-tuning is paused. Next diagnostic (GH200, ~2 h, after ARC-3's 18:15 block): eval120 half panel with a NULL
adapter (B = 0) served through `--enable-lora`; a loss there means vLLM's LoRA serving path (GDN/linear-attention
LoRA, CUDA graphs, MTP) is at fault; no loss means the trained deltas don't transfer bf16 → NVFP4. H100 is being
archived and terminated (job waits for the GPU to be free 10 min).
- 13:10 CT: **H100 terminated** (API status "terminating" 13:09). The scripted archive-then-terminate job never fired:
  its GPU-free check ssh'd without `ubuntu@`, so it waited forever (12:29–13:05 idle, ~$2.50). The full 15 GB rsync ran
  at ~0.7 MB/s, so it was stopped; C1d/C1e/C1f adapters and records were already archived by Codex under
  /media/jcole75/8T/arc2026-runs/opsd_c1{d,e,f}_*, and the small eval runs are in h100_final_archive_20261012. Not
  archived: C1b/C1c raw training dirs (C1b's NO-GO adapter and the C1c data build, both reproducible). H100 total ≈ 35 h,
  ≈ $150. Only the GH200 remains on Lambda.
- 14:45 CT: the 10-11 entry (n16 + host tier + slot fix) scored **37.08** vs 35.83 for the 10-10 entry without the
  slot fix (32 streams). The fix recovered the follow-up's damage, but long-27B/tier/16 streams are not yet a visible
  gain over chain-only (36.94/38.61; rerun noise ~±2). 10-12 entry (n24 fp8 KV) still pending.
- 17:30 CT: GH200 was idle 16:04–17:3x (retry pass finished at 16:04; the watchdog had exited at 13:02 on an H100
  alert just before termination and my waiter only matched GH200 alerts). Watchdog now GH200-only, relaunched.
  Retry pass result to be scored. Started: null-LoRA serving test (C1f adapter with every lora_B zeroed, served via
  NVFP4 + --enable-lora + MTP-2 on the 86 half-panel outputs; scripts/memhole/null_lora_halfpanel_gh200_20261012.sh),
  hard stop 18:08 CT before ARC-3's 18:15 block, resumed with the remaining targets after it.
- 17:25 CT: ARC-3's overnight GH200 jobs end by 07:30 CT 10-13. Armed scripts/memhole/null_lora_resume_gh200_20261013.sh: waits for 07:30 CT (or ARC-3's round-5 FINISH), then runs the remaining half-panel outputs (hard stop 17:30 CT).
- 19:00 CT, ARC-3 review of our 27B serving settings: nothing they measured says change anything. No L4 data on
  other quants (our W4A16 17/50 vs NVFP4 24/50 is the best evidence); keep fp32 SSM state, exact MTP-2 acceptance
  (lossy 0.3 cost 2.2 SD on their hidden set), xhigh with uncapped thinking. Only suggested arm: temperature 0.6,
  which we already closed on eval120 (10-10). Watch accept-rate logs for zero-acceptance spans (vLLM #55357).

### 2026-10-12 19:00 CT — leaderboard: 38.61 has fallen to 27th; 27B-only notebook in build (C9)
History (arc3.huikang.dev/leaderboard/?comp=arc2): this week's climbers gained 15–35 points (_hans 30→69, Dawid
Kopiczko 36→63, ARC Raiders 33→62, matu997 31→54, masspeaks 28→53); methods not public. Discussion 745846's claim that hidden tasks
are training-sized is wrong: it measured the visible test file, which is 240 copied training tasks (checked 19:30 CT). User: try 27B-only again; NVARC's ~2–2.5 h leaves the 27B ~1 attempt per reached
output (no spare time; my "time left over" guess was wrong). Our own 10-04 note: the LB's 27B-only band was 42–60.
Codex C9 (docs/plans/codex_task_C9.md) adds --no-nvarc to build_notebook.py and builds a 27B-only n24 fp8 tier
notebook; ARC-2 session runs the canary and submits it as the 10-13 UTC-day entry. Research agent on what the
climbers changed is running.
- 19:45 CT, user: run the 27B alone and keep tuning it; the question is whether it is fast enough to get through
  the whole test set (ARCsmith harness is better but slower). Coverage sim (eval120 arm (e), smallest-first, hidden
  ≈ 2× eval120): one 100k-capped pass needs ~24M tokens; 27B-only 11.3 h reaches ~68% of outputs at 370 tok/s, ~81% at
  450, ~95% at 550; an 80k cap beats 100k when budget-limited. C10 (docs/plans/codex_task_C10.md) rents one vast 4×L4
  (~$9 credit, ≤7.5 h) to measure real tok/s for n24 fp8 / n32 fp8 / n16 bf16 / custom all-reduce / batched tokens.
- 20:20 CT: 27B-only canary passed all 8 checks (10 records, 0 errors) and was submitted as the 10-13 UTC-day entry.
  Pending entries: 10-12 (n24 fp8 + NVARC) and 10-13 (27B-only). Next day's entry depends on the L4 bug hunt (C10b).
- 21:20 CT: ARC-3 freed the GH200 at 21:15 (round 5 cancelled); null-LoRA resume started 21:15 (51 outputs). Queued behind it: MTP K=1/2/3 sweep at 24 streams on eval120 (scripts/memhole/mtp_k_sweep_gh200_20261013.sh), tok/s + per-position acceptance, for lead vllm#52688.
- 21:25 CT, user: I own ARC-2 research and the score; keep experimenting, keep the GH200 busy, share with ARC-3.
  Installed a standing GH200 queue runner (scripts/memhole/gh200_queue/runner.sh; queue/ on the GH200): it starts the
  next queued job whenever the GPU is free and ARC-3 has no claim. Queue now: null-LoRA resume (running) → MTP K sweep
  (self-waiting) → q10 exact Kaggle n24-fp8 config on eval120, seed 2 (~6 h: token distribution of what we ship + noise).
- 22:45 CT: C11 (offline budget policy, eval120 records, 2× eval120 budgets): keep the 100k cap and the 16k follow-up;
  caps of 80k/64k/49k and full second attempts all lose (e.g. 49k loses 24 correct first outputs); ordering tasks by
  fresh prompt tokens beats smallest-first by +5.7 task solves at 15M tokens and +3.1 at 18M (CIs include 0), tie at
  22M. With chain-tests one pass over 2× eval120 needs ~18.8M tokens, close to what 27B-only gets at ~450 tok/s.
  Built notebooks/arc2026-27b-only-promptorder-n24-fp8kv-tier-v030-20261013.ipynb (--task-order prompt_tokens);
  canary-only push running. Candidate for the 10-14 UTC-day entry if the 27B-only entry scores ≥ the NVARC entry.

### 2026-10-12 23:35 CT — MTP draft-length sweep (GH200, 24 streams, eval120 xhigh chain, 31-min steady-state window)
| draft tokens | gen tok/s | accept rate | accepted per draft by position | preemptions in window |
|---|---|---|---|---|
| 1 | 702 | 0.773 | 0.77 | 99 |
| 2 (shipped) | **773** | 0.665 | 0.76 / 0.57 | 135 |
| 3 | 640 | 0.557 | 0.74 / 0.54 / 0.40 | 364 |
The second draft position is accepted 57% of the time (75% conditional on the first), so vllm#52688's "only MTP layer 0
reused" does not cripple MTP-2 here; keep MTP-2. MTP-3 loses, partly to KV pressure (more preemptions). GH200 numbers;
L4 confirmation is part of C10b.
- Bug found: the null-LoRA resume at 21:15 passed hard stop "17:30", resolved to today 17:30 (already past), and quit
  after 2 min. Fixed the date handling; the 51 remaining outputs are queued as q05 behind q10 (q10 started 23:32, ~6 h).

### 2026-10-13 01:45 CT — L4 bug hunt (C10b, real 4×L4 on vast, $6.31): our own Triton pin cost 13.7%
- n24 FP8 KV with FlashInfer attention (main + MTP drafter): **486.5 tok/s** sustained, 0 preemptions, vs **428.0**
  with the TRITON_ATTN pin that the 10-12 and 10-13 entries use. The pin dated from an old FlashInfer-FP8 drafter crash
  on L4 that no longer reproduces. KV "auto" already resolves to FP8 (checkpoint kv_cache_scheme), so the 10-11 n16
  entry (37.08) was FP8 + FlashInfer too, at 427.3 tok/s with only 16 streams.
- All-reduce is ~5% of decode time (not the bottleneck); DP2×TP2 is far worse (138 tok/s); GEMMs dominate. MTP-1 vs
  MTP-2 and the drafter's sharding/quantization are fine (drafter bf16, single physical MTP layer). Decode slows ~56%
  at 98k context on 4 streams (deep-context cost is real).
- Found a vLLM bug in forced physical BF16 KV (checkpoint q/k/v scales applied to a BF16 cache → corruption); we never
  ship BF16 KV, so it doesn't affect entries; patch recorded in the report.
- Coverage at 486 tok/s for 11.3 h: ~83% of outputs at the 100k cap (Codex projection).
C12 builds the 27B-only + prompt-order notebook with FlashInfer at 24 streams for the 10-14 UTC-day entry.
- 01:55 CT: C12 built notebooks/arc2026-27b-only-promptorder-n24-flashinfer-v030-20261013.ipynb (diff vs the prompt-order notebook = attention settings + run_id; 180 tests). Canary pushed (work/submission_watch/canary_submit_flashinfer_20261013.sh, unit arc2-ficanary-*); if GO it auto-submits at 19:05 CT as the 10-14 UTC-day entry. Stop that unit before 19:00 CT if the pending 10-12/10-13 scores favour the NVARC variant.

### 2026-10-13 02:30 CT — 10-12 entry (n24, explicit fp8 KV, TRITON_ATTN pinned for main + drafter) scored 28.61
That is NVARC-alone level (−8.5 vs 37.08 for the n16 entry with auto KV and no attention pin), so the 27B
contributed ~nothing on the hidden run: crash or L4-specific breakage in the explicit fp8 + Triton path. The same
config on the GH200 (q10, in progress) solves 35 vs 39 for arm (e) on 69 shared outputs and C10b ran it 30 min on L4
without a crash, so the failure is L4- and/or long-run-specific; not diagnosable without hidden logs. Consequences:
- The pending 10-13 27B-only entry uses the same Triton/fp8 serving and has no NVARC fallback: expect a very low score.
- Stopped the FlashInfer candidate's auto-submit (explicit fp8 + FLASHINFER pin, untested on hidden).
- Built and canaried notebooks/arc2026-27b-only-promptorder-n24-auto-v030-20261013.ipynb: serving IDENTICAL to the
  37.08 entry (kv auto, no attention pin, host tier) except 24 streams; no NVARC; prompt-token order. Auto-submits
  19:05 CT as the 10-14 entry if the canary passes.
Lesson: a canary + GH200 accuracy arm did not catch an L4 hidden-run failure; serving changes need a long L4 run.
- 10:20 CT (via ARC-3): Jack gives ARC-2 the remaining weekly Kaggle GPU quota, 4.51 h at 10:15 CT until the 10-17 00:00 UTC reset; ARC-3 pushes no GPU kernels before then, so both batch slots are ours. That covers ~6 canaries, not a full-length L4 bench (12 h) — the vast credit ask stands.
- 10:35 CT, user: agreed to the main line (27B + verified program synthesis, NVARC fallback only), added vast credit ($27.85 now) for full-length L4 validation, and gave ARC-2 the week's remaining Kaggle quota. C14 launched: FlashInfer config full-length on 4×L4 (eval120 × 2 seeds), then the Triton/fp8 reproduction; $26 cap; verdicts due ~08:00 CT 10-14 for the 10-15 entry.
- 14:10 CT, user: iterate with shorter tests until the method is settled. Policy from now: method variants run first
  on a fixed 40-output dev slice of eval120 (20 outputs arm (e) solved + 20 it failed, one per task, stratified by
  prompt length; data/dev_slices/dev40_eval120_armE_20261013.json; copy on the GH200 at
  direct_gh200_20261002/dev40_targets_20261013.json; ~1–1.5 h per arm at 16 streams), paired against arm (e) on the
  same outputs and judged by mechanism counts (verified programs, repairs, tokens) as well as solves; only the winner
  gets a full eval120 run. q10 (exact 10-12 Kaggle config, seed 2) finished 09:59: final numbers below.
- q10 final (exact 10-12 Kaggle config: n24, fp8 KV, Triton, seed 2, GH200): **63/172 vs arm (e) 61**, 9.96M vs
  11.98M tokens (−17%). So the config is accurate on the GH200; the Kaggle 28.61 is an L4-specific failure. Overlap
  is only 41: 22 solved by this seed alone, 20 by arm (e) alone → **union of two seeds = 83/172 (+22)**. A second
  independent attempt is worth far more than the 16k follow-up (+8/97) if throughput ever allows it; that is the
  size of lever the 60+ teams have via faster serving.
- Dev40 slice built (20 solved + 20 failed by arm (e), 39 tasks, 2.67M tokens for arm (e)); method variants run on it
  first (~1–1.5 h at 16 streams). The full program arm (q20) had already started at 10:00 and runs to ~16:00.

### 2026-10-13 12:10 CT — program arm early read (34/172, fast outputs): naive program-first is worse than direct
30/34 programs passed all train pairs in round 1 but only 15 were right on the test (50% precision, same as the 10-05
commit-gate finding); A-or-B correct 16 vs arm (e) 22 on the same outputs; the model's own grid under the program
framing 14 vs 22. Programs fit the demonstrations and miss the rule, and the framing shortens reasoning. Keep the
sandbox/verification/repair machinery; change the framing. C16 builds two dev40 variants: V2 direct-then-program
(direct answer first, program as verifier + repair + slot-2 candidate) and V1 held-out-pair verification (hide one
train pair, true precision signal). C15 (Flash-Next/duck feasibility): pruned Flash-Next port = ~17 GiB/L4 weights +
12 GiB/rank PLE in host RAM, 2.5–3.5 GiB KV, no L4 tok/s evidence, 5–8 engineering days → recommends (a) improving the
27B program arm; the duck harness has no ARC-2 wrapper (its value is the sandbox + retained functions).

### 2026-10-13 17:50 CT — full-length L4 run (C14 run A, FlashInfer n24 fp8 + host tier): accurate, no crash
Pass 1 over eval120 (seed 20261013) on vast 4×L4: **attempt_1 correct 60 (+6 from the follow-up in attempt_2) vs
arm (e) 61**; no time-trend loss across completion-order quartiles (14/12/12/6 vs base 16/14/7/4); 0 request errors;
418 preemptions over 11 h with KV at ~98% (host tier active); average **360 tok/s** over 11.1 h, 417 in the last
hour (the C10b 486 was a 30-min window). Pass 1 (172 outputs, 100k cap, chain + follow-up) took ~8.5 h ⇒ a hidden
set of ~2× eval120 would need ~17 h: 27B-only coverage ≈ 65% at this speed. Run B (Triton reproduction) is next on
the same instance. Interpretation: the 10-12 Kaggle 28.61 is NOT reproduced by this config on L4 hardware; the
Kaggle failure mechanism stays unknown (Kaggle-specific memory/timeouts?). Earlier "34 vs 61" in my notes was a
scoring error (latest-record selection over chained/follow-up records); the submission-file score is 60/61.
Tonight: n24 po-auto auto-submit stopped at 17:30 (unvalidated n24 serving); n16 po-auto canary pushed 17:31 as the
Kaggle-proven fallback; the FlashInfer n24 notebook (canary pushed 01:48) is the validated candidate if its canary is GO.
- 18:00 CT: ARC-3 supplied its Flash-Next serve recipe; queued q23 (Flash-Next NVFP4 ARC-2 accuracy test on dev40, direct grid, xhigh, 100k cap, 3 streams, own container memhole-flash) behind the two program-arm dev40 variants. First ARC-2 accuracy number for Flash-Next of our own.
- 19:15 CT: C14 run A done (bounded window): pass 1 complete + 52 outputs of pass 2; $14 spent, $13.85 vast credit left. Run B (Triton reproduction) allowed ~2 h only: destroy timer set for 21:30 CT to keep ~$10 for validating tomorrow's candidate.
- 19:25 CT, user: don't waste credit once we have the answers. Destroyed the C14 instance now (run B had ~35 min; A's answers are in hand).

### 2026-10-13 19:45 CT — coverage lever found in the 10-11 low-effort run: dropped answers, not a weak model
Re-read of direct_low_a1_eval120 (10-11): median completion 28k tokens (xhigh ~69k); 167/172 finished with stop,
but 111 stopped after ~28k tokens of reasoning WITHOUT closing the think block or answering (parsed 56, correct 13).
If the dropped traces hold answers at the parsed rate (23%), low ≈ 39/172 for 4.8M tokens (8 solves/M vs xhigh's
5/M), matching ARC Prize's low = 22.8% (xhigh 42.4%). Full coverage + a second attempt would then be affordable.
The earlier "low = 1/50" verdicts were this drop, not model quality. C17 builds the EOS-mid-think answer repair and
runs it over the 111 outputs (q22z, ~20 min on the GH200), then scores low vs xhigh per token and their union.
GPU facts from C10b worth keeping: the L4s run at 100% busy and at their 72 W power cap; kernel time at 32k/n24 =
attention 35%, GEMM 32% (Marlin 13 + fp8/bf16 19), NCCL 20%, GDN 9%; custom all-reduce is unsupported on PCIe TP4.
So throughput gains must come from less work per answer (tokens), not from scheduling.
- 20:10 CT, user: alternative second attempt = AIRV-style: run the low-effort second attempt on grids rotated 90° and rotate the answers back for slot 2. C18 (chained after C17) adds --augment to direct_arm.py and queues dev40 screens: low+repair identity, low+repair rot90, low+repair identity seed 2; unions compared vs arm (e) and xhigh.
- 20:20 CT, user: share one third of daily GH200 use with ARC-3 (it may help ARC-2 too). Offered ARC-3 a daily 8-hour window; queue runner yields to their claim lines.
- 20:30 CT: ARC-3 (per Jack) claims the GH200 from 02:00 CT to ≤16:00 CT 10-14. Reordered our queue so the low-effort dev40 screens (q26–q28, from C18) run tonight before the claim; Flash-Next accuracy test moved to q29 (runs after ARC-3 releases).
- 21:00 CT, dev40 program-arm variants: (V2 direct-then-program, 26/40 returned in 2.5 h) direct 14 correct, verified
  program 11/19 (58%), +1 slot-2 solve, union 15; (V1 hidden-pair, 22/40 returned) programs passing the visible pairs
  19 → 11 also passed the HIDDEN pair and 9 of those 11 were right (82%), vs 2 of 8 for hidden-pair failures; solves
  12 on the 19 returned (2 new vs base). ⇒ a held-out pair is a real precision signal (82% vs 25%); use it to decide
  which outputs get a second attempt. Program-first framing stays slow (xhigh thinking) → combine with the low-effort
  line: cheap program+hidden-pair check first, retries only where unverified.

### 2026-10-13 21:40 CT — low-effort answer repair: the dropped traces do NOT hold answers
q22z over the 111 EOS-mid-think outputs: 81 requests timed out (300 s client timeout with ~25–35k-token prompts at
concurrency 24; prefix caching helps little since each prefix is unique), 30 returned; the tool parsed content only,
but re-parsing the `reasoning` field finds 26 grids — **0 of 26 correct**. A model forced to answer after stopping
mid-think at low effort guesses. So low effort's true accuracy on eval120 is ~13/172 (8%), not the 23% I inferred;
ARC Prize's 22.8% at low presumably comes from a different harness. The "low + repair + 2 attempts" entry idea is
withdrawn unless the dev40 screens (q26–q28, running) contradict this. Remaining levers for coverage: a faster
model (Flash-Next accuracy test q29 tonight; pruned/int3 experts per Csaky if accuracy holds), verification-guided
retries inside the budget (hidden-pair signal 82% vs 25%), and prompt-token ordering (shipped). Tomorrow's entry
stays the L4-validated FlashInfer 27B unless the overnight results give a proven improvement.

### 2026-10-13 23:58 CT — 10-13 entry (27B only, n24 Triton/fp8): 24.03
Read with the 10-12 entry (same serving + NVARC = 28.61) and the 10-11 entry (n16 + NVARC = 37.08): the 27B at n24
on Kaggle is worth ~24 alone and NVARC adds only ~4.6 in slot 2; at n16 the pair reached 37. So the n24 penalty on
Kaggle is ~8 points and is specific to Kaggle (the vast L4 box with 251 GB RAM ran n24 FlashInfer at full accuracy):
most likely the host-RAM KV tier or memory pressure collapsing throughput → fewer tasks reached. Implication: the
pending 10-14 entry (n24 FlashInfer + tier) is at risk of the same penalty. Default for the 10-15 UTC-day entry:
the Kaggle-proven n16 serving, 27B only, prompt-token order (kernel arc2-27b-only-po-auto-n16-v030, canary pushed
17:31 CT) unless the 10-14 score arrives first and contradicts this.
- 00:05 CT 10-14: dev40 low-effort screens: identity 9/40, rot90 6/40, union 12/40 vs xhigh base 20/40; base ∪
  rot90 = 21, base ∪ identity-low = 22 (+1–2 only). Low effort at NVFP4 is closed in both frames. The bf16 low check
  (q28) crashed on a missing module (my staging error); fixed and re-queued as q29z right after the Flash-Next test
  (running since 22:42, ends ~01:40). The 10-15 UTC-day entry is scheduled: n16 27B-only prompt-order (canary GO)
  at 19:05 CT 10-14 unless stopped.
- 00:30 CT 10-14, ARC-3's top-k screens (Flash-Next W4A16, RTX PRO 6000, 25-min demo): top-k 8 = +17% decode but −13% levels; top-k 6 = +25% decode, −30% levels. Quality loss dominates; the router does not tolerate fewer experts. Closed for the L4 route too unless a static-task accuracy test says otherwise.

### 2026-10-14 02:00 CT — Flash-Next NVFP4 beats the 27B on the dev40 slice: closure REOPENED
primitive-ai Flash-Next NVFP4 (ARC-3's GH200 serve recipe, 3 streams, direct grid, xhigh, 100k cap, model sampling):
**23/40 solves vs the 27B's 20/40** on the same outputs; median 55.6k completion tokens vs 68.6k (−19%); 8 outputs
hit the 100k cap; **8 solves the 27B does not have** (union 28/40). Wall 3.1 h at 3 streams (GH200 serves it badly).
So the public "8.6 / 25" Flash-Next numbers were under-resourced runs, and Csaky's 60 with pruned experts fits.
Flash-Next has ~3B active parameters: on 4×L4 at modest batch it should decode several times faster per token than
the dense 27B IF it fits (NVFP4 experts 68 GB + bf16 attention 7 GB ≈ 19 GB/GPU at TP4, PLE 105 GB in host RAM via
ARC-3's connector; Csaky's int3 pruned overlays ≈ 12 GB/GPU). Next: C19, a bounded L4 feasibility run on vast
($12 cap): serve Flash-Next on 4×L4 (vLLM 0.30 + PLE connector + Marlin MoE, or SGLang/Pennyroyal + Intel W4A16),
measure fit and tok/s at 8/16 streams, then dev40 accuracy. Tomorrow's entry stays the n16 27B.
- 03:00 CT: C19 aborted — the vast host went offline mid-download ($0.56). Findings first: stock vLLM 0.30 selects
  Marlin NVFP4 MoE on SM89 (the kernel path exists), but its native Flash-Next attention requires a BF16 main KV
  cache, and the stock image lacks the ple_offload module (ARC-3's connector needs their dev image). No suitable 4×L4
  offer right now (56 GB disk / 100 GB RAM ones only). A poller watches for one (disk ≥260 GB, RAM ≥160 GB) and C19b
  launches automatically when it appears. Credit $13.15.
- 03:00 CT: bf16 27B at low effort on dev40 (no spec decode): **6/40 solves, 29/40 stopped mid-think without a
  grid** (NVFP4: 9/40, 21 stops). So the mid-think stopping at low effort is the model's own behaviour under the
  official template, not a quantization effect. Low effort is closed for good on our stack; the repair step
  recovers nothing. (ARC Prize's 22.8% at low must come from harness differences we can't see.)
- 06:40 CT: C19b stopped at 87.7 GB (anonymous HF download failures; ARC-3's dev image is ARM64). $12.03 credit left. C19c launched: transfer the weights from our GH200 copy over a fresh temporary key, stock x86 vLLM 0.30 with native PLE host placement and BF16 KV; $10 cap.
- 11:45 CT, user's hypothesis: the climbers took the public 15-point 27B notebook (C15: direct mode, 2 samples, thinking cap 40,960, max_tokens 49,152, smallest-first, 10 workers) and had Claude/Codex make it faster; Flash-Next and NVARC ensembles are too hard for most. Our read agrees: the notebook's cap explains its 15–21; uncapped + fast serving + 2 samples over the whole set is the recipe, and the gap is ~2x throughput. C21 (chained after C19c, $3.5 cap): SGLang + FP8 + EAGLE on 4xL4 vs our vLLM NVFP4 stack.
- 14:10 CT: Flash-Next dev40 seed 2: **21/40** (seed 1: 23; base 27B 20); median 59k tokens; seeds' union 27, base ∪
  both 30. Flash-Next is consistently ≥ the 27B here at ~15–19% fewer tokens. ARC-3 took the idle GH200 at 13:45
  (our queue was empty — my gap) until ~16:05 CT. Queued q33: Flash-Next on the FULL eval120 (6 streams, 100k cap,
  ~8 h overnight) for the definitive accuracy number. Offline retry sim on dev40 (q10 seed 2 as the retry):
  retry-all +5 solves for 2.21M tokens; retry only hidden-pair-unverified outputs +4 for 1.77M (27 of 40 flagged;
  8 of the flagged were already right). Verification-guided retry saves ~20% of retry tokens, not more.

### 2026-10-14 14:50 CT — Flash-Next on 4×L4 (C19c, stock vLLM 0.30, unpruned NVFP4): serves, but 3–5× too slow
Fit: 16 GiB weights/GPU after 4 GiB/GPU CPU offload, BF16 KV ~2.4 GiB/GPU (~190k tokens). Throughput: **94 tok/s at
8 streams, 120 at 16** (no MTP); MTP-3 slower (78–80, acceptance 45%); the dev40 run sustained 66 tok/s with 62
preemptions and returned only 10/40 outputs in 2.8 h (8/10 exact; arm (e) 7/10, GH200 Flash-Next 8/10 on the same
10). Spend $8.92; $3.11 credit left. Verdict: accuracy holds on L4, speed does not — the unpruned model with weight
offload is 3–5× slower than our 27B stack. Flash-Next stays alive only via a serving path without offload (Csaky's
pruned int3 experts ≈ 12 GiB/GPU, Marlin W4A16 MoE) — a 5–8-day port with no L4 speed evidence. Not for this week.
C21 (SGLang + FP8 + EAGLE on the 27B) starts now with the remaining credit.
- 15:00 CT: C21 blocked (no suitable 4×L4 offer; $3.11 credit). Poller + chain armed: C21b launches automatically when a 4×L4 with ≥100 GB disk and ≥60 GB RAM appears ($2.5 cap, EAGLE 24-stream window first).

### 2026-10-14 16:40 CT — 10-14 entry (27B only, n24 FlashInfer fp8 + tier, prompt-token order): **17.50**
Three n24 entries on Kaggle: 28.61 (with NVARC), 24.03, 17.50 — all far below the n16/auto/no-pin entry (37.08 with
NVARC), while the identical n24 FlashInfer config scored 60+6 vs 61 on a full-length vast L4 run. Kaggle-specific
failure, invisible to us. Common factors of the three failures: 24 streams, explicit --kv-cache-dtype fp8, an
attention-backend pin (Triton or FlashInfer), and (10-14 only) prompt-token ordering. Tonight's entry must use the
only Kaggle-proven serving (n16, auto KV, no pin, host tier) AND the proven smallest-first order: building and
canarying that now; the n16 prompt-order submit is cancelled.

### 2026-10-14 17:25 CT — SGLang + FP8 + EAGLE on 4×L4 (C21b, $1.67): no gain over our stack
Official Qwen3.8-27B FP8 on stock SGLang: EAGLE at 24 streams **304 tok/s** (84 KV retractions), EAGLE at 16 streams
**440** (21-min window, no retractions), no speculation at 24 streams **402**. Our vLLM NVFP4 + MTP-2: 361 sustained /
486 in 30-min windows. So the engine/quant switch is not the missing 1.5–2×; 4×L4 gives the 27B ~400–500 tok/s on
any stack, as the saturation profile said. "Make it faster" is closed at the serving level. Vast credit $1.45: done.
Remaining throughput ideas are all accuracy-risky (lossy acceptance, caps) and already measured negative.
- 19:40 CT, user: maybe most climbers DO use NVARC (score progressions show NVARC experience) → strong NVARC in slot 1 + 27B where NVARC is weak. C22 (offline): overlap model from the hidden scores (37.08 / 28.61 / 24.03 / tonight's X), NVARC-confidence routing (27B skips confident outputs, retries weak ones), and the 10-16 entry recommendation on the proven n16 serving.
- 20:05 CT, C22 (offline): re-splitting time between NVARC and the 27B forecasts 37.0–37.6 for fast/medium/long
  NVARC; NVARC confidence has no usable high-precision cohort on clean holdout data (1/50 outputs at ≥80%); the best
  routed layout is ~38.2 (mostly from dropping the follow-up). Clean holdout complementarity: 27B first answers 15/50,
  NVARC+27B pair 20/50. Recommendation for 10-16: the exact 37.08 layout. ⇒ Within what we can model, mixing NVARC and
  the 27B tops out near 38; the climbers' +10–30 must come from a stronger component (27B coverage or a better NVARC),
  not from the mix.

### 2026-10-15 04:55 CT — Flash-Next full eval120 (q33, GH200) — big accuracy gap over the 27B
- Run `direct_xhigh_a1_flashnext_nvfp4_eval120_gh200_20261014` (primitive-ai NVFP4, vLLM image + ARC-3 PLE connector, 6 streams,
  xhigh, 100k cap, chain-tests, 1 attempt). Finished all 172 outputs in 27632 s (10-14 15:50 → 23:37 CT).
- Scored locally against arc-agi-2 evaluation solutions with one scorer for all runs:
  **Flash-Next 83/172** vs 27B arm (e) 64/172 (same scorer; previously quoted 61 with the older selection) and 27B seed 2 63/172.
  Task-macro 62.8 vs 46.7 of 120. Overlap with arm (e) 50; union 97; union of all three runs 101.
- Tokens: 10.13M completion (median 57.6k, 27 cap hits) vs arm (e) 9.29M (median 49.3k). Per output it is NOT cheaper on the full set
  (dev40's −19% did not hold); the gain is accuracy per attempt.
- Consequence: per-attempt Flash-Next is ~1.3× the 27B. On 4×L4 the unpruned model ran 66–120 tok/s (C19, CPU offload + BF16 KV),
  ~4× too slow for coverage (hidden ≈ 340 outputs × ~59k ≈ 20M tokens ⇒ ~460 tok/s needed for 12 h). The only route is a
  no-offload fit (prune + drop vision/MTP, C15) and a measured L4 speed. Proposed C23.

### 2026-10-15 05:50 CT — C23 desk budget: Flash-Next no-offload on 4×L4 only fits a handful of streams
- C23 (Codex, docs/experiments/task_c23_20261015.md): TP4+EP4, MTP0, vision dropped, host FP8 PLE, BF16 KV (QSA needs it):
  cache left per L4 ≈ 0 GiB unpruned, 1.84 GiB at 12.5% (Csaky prune12) → ~2 resident 59k contexts, 3.84 GiB at 25% → ~5.
  Neither can reach 350 tok/s, so the 12.5% dev40 test and the Kaggle speed canary (built, unpushed) are deferred.
- C23b launched: routing capture on ARC-2 training prompts (q33a) → 25/37.5/50% masks; dev40 accuracy at 50% (q33b) and
  37.5% (q33c). Read-only mount of q33's checkpoint approved by me (q33 precedent; nothing written under arc3-*).
  Flash-Next eval120 seed 2 renamed q39 so the prune tests run first. Go rule: a mask with ≥22/40 and ≥~10 resident
  59k contexts → then the L4 canary.

### 2026-10-15 13:10 CT — C23b routing capture: first attempt failed, relaunched
- 12:38–13:04: q33a failed (rc=1): held-out phase hit its 1200 s timeout with 6/12 tasks done; the driver refuses to mix
  populations, so no masks → q33b0/q33b failed fast. GH200 copies edited by me (backups *.bak_1310): held-out timeout
  min(2400, 40% of remaining), capture wall 4500 → 6600 s; stage_manifest hashes updated. Failed output dir kept as
  *_failed1304. Local repo copies of c23_flashnext_capture_driver.py / c23_flashnext_job.sh are now stale vs GH200.
- Requeued q33a → q33b0 (25%) → q33b (50%) → q33c (37.5%) → q39; q33a restarted 13:10 CT.

### 2026-10-15 17:05 CT — 10-15 entry 13.75 (27B alone, n16); 10-16 candidate = n24 Triton fp8 + long NVARC (user)
- Hidden scores so far: with NVARC: n16 37.08, n24 28.61 (fast NVARC); long NVARC chain entries 36.94/38.61 (n32).
  Without NVARC: n24 24.03, n24 FlashInfer 17.50, n16 13.75. The n16/n24 ordering flips with/without NVARC → the 27B's
  hidden contribution is very noisy (suspect: random server stalls/crashes on Kaggle, or eval120 contamination
  inflating our offline 27B estimates). Long NVARC is the one setting with a consistent record (36.94, 38.61).
- User: "our 24 one is the best config, maybe that config + the longer nvarc". Built
  notebooks/arc2026-n24-fp8-triton-nvarclong-nvslot2-v030-20261015.ipynb (build_notebook.py --streams 24 --tier 32
  --fp8-kv --attention triton --nvarc-seconds-per-key 1200 --slot2 nvarc_first); vs the 28.61 notebook only the NVARC
  cell differs. Kernel jcole75/arc2-n24-fp8-triton-nvarclong-v030 v1 pushed 17:04 CT as canary; unit
  arc2-n24nvlong-canary submits at 19:05 CT (10-16 UTC day) on GO.
- GH200: routing capture failed again (hook slows serving to ~50 tok/s; 10/12 held-out in 40 min); Flash-Next eval120
  seed 2 (q39) running since 13:59. Pruning work paused pending a contamination-free reason to trust eval120 gains.
- 17:55 CT correction (user): the contamination reading was overstated. 27B-only 24.03 ≈ eval120 task rate (~39%) ×
  Kaggle coverage (~65–80%) → consistent with eval120. The outliers are 17.50/13.75 (run-level failures/throughput
  collapse on Kaggle), not uniformly inflated eval120. Flash-Next's 83 vs 64 stays a valid relative result; its blocker
  remains L4 fit/speed. NVIDIA Qwen3.8-Flash-Next-FP4-Local (QAD NVFP4 experts, MXFP8 attention, FP8 KV, 96 GiB) and
  LightSeek TokenSpeed are Blackwell-only (sm_120a/121a/GB300) → not usable on L4. Next: 27B server watchdog/restart.

### 2026-10-16 05:50 CT — Flash-Next eval120 seed 2 (q39): 76/172 → lead confirmed (mean 79.5 vs 27B 63.5)
- q39 finished 23:29 CT (33894 s, 10.16M tokens). Flash-Next seeds 83 and 76 (overlap 60, union 99); 27B seeds 64 and 63
  (union 86); all four 110. Per attempt Flash-Next ≈ 1.25× the 27B on the same harness; the blocker stays L4 fit/speed.
- 10-16 entry still PENDING (05:42). GH200: ARC-3 has it (A/B/C Flash-Next vs 27B). Our queue is empty.
- 07:23 CT: GH200 idle 06:12–07:23 (queue empty after gated prune jobs failed). Queued q40 = C23 prune12 (Csaky mask)
  dev40 accuracy (checkpoint read-only authorization copied from C23b; preflight passed), then q41 = prune12 seed 2.
  Codex C24 launched: stock-SGLang Flash-Next Kaggle L4 speed-canary notebook (FP8 KV, MTP0, prune12) + NVIDIA
  Qwen3.8-Flash-Next-FP4-Local SM89 feasibility (desk). Go rule: L4 sustained ≥ ~300 tok/s AND pruned accuracy holds.
- 09:20 CT: C24 done (docs/experiments/task_c24_20261016.md): stock SGLang 0.5.21 notebook
  notebooks/arc2026-flashnext-sglang-l4-canary-20261016.ipynb (RadixArk NVFP4 via keithtyser, prune12 physical, FP8 KV,
  MTP0, host FP8 PLE, admission 4 streams, 20-min arms, 80-min cap; never submits). Wheelhouse (208 wheels, 3.8 GiB, incl.
  source-built SM89 FA2) uploading as private dataset jcole75/c24-sglang-0-5-21-cu130-py312-sm89. Kernel metadata:
  pinned our usual Kaggle image; title = slug. Unit c24-canary pushes once after the weekly quota reset (10-17 00:05 UTC
  = Fri 19:05 CT) and fetches output. NVIDIA FP4-Local: needs loader work (csf scale encoding, NVFP4 PLE) — deferred.
  ARC-3 inputs on Kaggle: docs/experiments/flash_next_kaggle_inputs_arc3_20261016.md (Intel INT4 public via dfranzen).
- 09:30 CT: **q40 prune12 dev40 = 25/40** (unpruned 23 and 21; eval120 run on the same outputs 23; 27B 20). Overlap with
  unpruned seed 1: 20; 2 solves neither unpruned seed had. 12.5% pruning (Csaky mask) costs no measurable accuracy.
  Ran 6665 s. q41 (seed 2) started 09:22.
- 11:48 CT: GH200 idle 11:20–11:48 (ARC-3 pinged). Capture driver patched (backups *.bak_1150): partial held-out phase
  accepted after the server drains (vllm:num_requests_running/waiting = 0, ≤900 s), usage phase needs ≥1 completed task,
  capture wall 8400 s; manifest rehashed. Queue: q50 capture → q51 prune25 dev40 → q52 prune12 full eval120
  (seed-base 20261013 = the unpruned 83/172 run; ~8–10 h overnight filler).

### 2026-10-16 18:35 CT — 10-16 entry 34.86; prune25 holds accuracy; C24 canary pushed early (user: use quota)
- 10-16 entry (n24 fp8 Triton + long NVARC 1200 s/4 perms) = **34.86** vs 28.61 with fast NVARC at the same serving.
- Routing capture (q50) succeeded with the patched driver: held-out 11/12 (drained 5 s), usage 30/48 tasks, 408k
  completion tokens → masks 25/37.5/50 (held-out routing count on the 25%-pruned experts ≈ 1–4% per layer).
- **q51 prune25 dev40 = 22/40** (unpruned 23, 21; prune12 25, 17; 27B 20). 25% pruning holds accuracy on dev40.
  q52 prune12 full eval120 running since 16:00 CT.
- User (≈18:25): use the remaining weekly Kaggle GPU hours before the 19:00 reset → C24 SGLang L4 speed canary pushed
  18:31 CT (unit c24-canary2; time gate removed). Codex C25 (NVARC-38.61 + Flash-Next SGLang submission notebook) running.
- 18:31–20:06 CT C24 Kaggle canary iterations (quota after the 19:00 reset):
  v1 competition path (/kaggle/input/competitions/...) → fixed; v2 `python -m venv` ensurepip fails on Kaggle → venv
  --without-pip + system `pip --python`; v3 install OK (~15 min), device floor wrong units (torch reports 23659151360 B =
  22563 MiB per L4) → floor 22000 MiB; v4 FA2 probe OK (QSA resolves to flash_attn_interface, max err 1e-3), checkpoint
  view + prune plan OK, then `--serve` exited 1 at 1083 s — runtime.log unreadable because the 9 GB venv inside
  /kaggle/working made the output listing paginate into a 429. v5 (20:06): venv/caches under /tmp, notebook prints
  runtime/install logs on failure. Budget file: prune12 → 4 resident 59k streams, desk traffic ceiling ~240 tok/s
  (MTP0) — prune25 (9–11 streams) is the config that could reach ~300.
  C25 notebook already has the competitions path and pip --python fix; still needs the device-floor and /tmp fixes.
- 21:02 CT: v5 got SGLang up (TP4+EP4, ModelOpt NVFP4 loader, 21.64 GB avail per L4) but hit our own 18-min setup cap
  while loading: 206 safetensors shards at 12–15 s each (~45–50 min; each TP rank reads the shards from Kaggle's model
  mount). v6 pushed: setup cap 70 min, total 130 min, arms 4 and 8 offered streams × 20 min.
  Implication for C25: budget ~50 min of Flash-Next load after NVARC (or prefetch shards during NVARC).
- 21:48 CT: v6 loaded all weights (~9 min this time; ~19.9 GB/L4 after load; host MemTotal 202.6 GB, cached 182 GB)
  then died building SGLang's JIT gptq_marlin_repack kernel: `ld: cannot find -lcudart` (pip CUDA wheels ship only
  nvidia/cu13/lib/libcudart.so.13; the JIT links with -L nvidia/cu13/lib64). v7 pushed: after install, add unversioned
  lib*.so symlinks in each nvidia/*/lib and a lib64 sibling.
- 22:34 CT: v7 — JIT link fix worked; then CUDA OOM during Marlin NVFP4 MoE repack (torch.stack in
  _repack_moe_fp4_weight_for_marlin): 21.48 of 22.03 GiB allocated on GPU 2 at prune12. Prune12 does not fit on L4
  with this loader. v8 pushed with the ARC-2 prune25 mask (configs/flashnext/prune25_arc2_capture_20261016.json,
  sha 036eb8cf…; dev40 22/40 on GH200), admission from the budget (~9).
- 23:20 CT: v8 (prune25) also OOMs in the Marlin repack (21.14 GiB allocated). Pruning itself applied correctly
  (C24_PRUNE_LOADED 384 experts, 73,728 tensors dropped per rank). GPU0 jumps to ~17.4 GiB at model construction vs the
  ~15.2 GiB budget; the repack then needs ~3–4 GiB more. Stopped blind Kaggle iterations (8 runs ≈ 5 quota-h tonight);
  Codex C26 launched: exact per-rank memory accounting on the meta device + a repack/scale fix, then port all tonight's
  Kaggle fixes into the C25 submission builder.

### 2026-10-17 00:15 CT — prune12 eval120 73/172; C26 fix in canary v9; 10-17 entry = n16 auto + long NVARC
- q52 prune12 (Csaky mask) full eval120 = **73/172** vs unpruned 83 (same seed-base) and 76; 27B 64/63. Overlap with the
  same-seed unpruned run only 54 → large seed noise; pruning costs perhaps ~5–8% but stays well above the 27B.
- C26 (docs/experiments/task_c26_20261016.md): SGLang keeps unused w13/w2_blockscale_swizzled (1.32 GiB/rank) after the
  Marlin repack; repack scratch 301 → 3 MiB with an expert-by-expert in-place repack; ~4.5 GiB of the 21.14 GiB OOM
  still unexplained, so per-layer memory receipts were added. Canary v9 (prune25 + C26 fix) pushed 00:00 CT.
- 10-17 UTC-day entry: built notebooks/arc2026-n16-auto-nvarclong-nvslot2-v030-20261017.ipynb (37.08 serving: n16,
  auto KV, no pin, tier 32, smallest-first + NVARC 1200 s/4 perms; only the NVARC cell differs from 37.08). Unit
  arc2-n16nvlong-canary waits for a free Kaggle session (ARC-3 4x25 + our v9 hold both), canaries, then submits.
- 00:25 CT: **v9 (prune25 + C26 fix) loads and repacks on 4×L4**: constructed/loaded/repacked 15.40 GiB allocated per
  rank (= budget), load 520 s, "avail mem 6.04 GB" after weights. SGLang then allocated an FP8 KV pool of **818,112
  tokens** (K 2.34 + V 2.34 GB per rank; ~13 resident 59k streams) at mem-fraction 0.97, leaving 0.65 GB, and the
  CUDA-graph / inductor benchmarking step OOMed. v10: mem-fraction-static 0.90 (≈600k-token pool, ~10 streams, ~2 GB
  headroom); queued behind the 10-17 submission canary. C25 builder must get the same 0.90 setting.
- 01:44 CT: 10-17 entry submitted 01:08 CT (n16 auto + long NVARC; canary 8/8). v10 (mem 0.90): KV pool 582,016 FP8
  tokens/rank (~9.8 × 59k), 2.13 GB headroom — memory solved. Died in *prefill* CUDA-graph capture: QSA indexer
  metadata.get_prefill_mqa_inputs calls .tolist() during capture. v11 pushed with --disable-prefill-cuda-graph
  (decode graphs kept).
- 03:10 CT: GH200 dev40 prune ladder: **37.5% = 19/40** (median 60k tokens), **50% = 12/40** (median 11.5k tokens,
  all stop: reasoning collapses). Ladder: unpruned 23/21, 12.5% 25/17, 25% 22, 37.5% 19, 50% 12 → **25% is the
  operating point**. GH200 was idle 02:22–03:08 (queue ran dry after the short 50% run). Queued q55 prune25 full eval120
  (seed 20261013) and q56 prune25 eval120 seed 2 as filler.
- C24 v11 (no prefill graphs): weights loaded cold at up to 120 s/shard (63+ min) and hit the 70-min cap — load time
  depends on whether Kaggle's model mount is warm (9 min before). v12 pushed 03:05: 16-way parallel prefetch of all
  safetensors shards during the pip install, 100-min load cap, 150-min total.
- 03:37 CT: **v12 = first Flash-Next server up on Kaggle 4×L4** (prune25, stock SGLang 0.5.21, FP8 KV, MTP0):
  prefetch cut the load to 1030 s (setup 1335 s); smoke generated coherent text ("<think> The user asks me to");
  four-rank prune receipts OK. The 4-stream arm then crashed in our metrics parser (SGLang exports
  num_retracted_requests_total only after the first retraction). v13 pushed: tolerate late-appearing series (tokens
  metric still required).
- 04:43 CT: v13 — cold load 3115 s even with the prefetch (Kaggle model-mount read speed varies 9→52 min); server up
  04:35, first 59k-token arm started, then FlashInfer's JIT sampling module failed to link (`-lcuda`: the image has only
  the driver's libcuda.so.1). v14 pushed: libcuda.so symlink in /tmp/c24-cache/driverlib + LIBRARY_PATH (driver dir +
  nvidia lib/lib64). Note for the submission: budget ~1 h for a cold Flash-Next load after NVARC (or prefetch during NVARC).

### 2026-10-17 06:00 CT — **First Flash-Next speed on Kaggle 4×L4 (C24 v14): ~130–163 tok/s** → not competitive yet
- prune25 (ARC-2 mask), stock SGLang 0.5.21, FP8 KV (582k-token pool), MTP0, decode graphs only, contexts ≥59k
  (mean 67–87k). Load 1111 s (warm-ish), setup 1432 s.
- 4 offered: steady 4 resident → **131 tok/s** (32.8/stream); 8 offered: KV holds only **6 resident** at ~80k
  context (2 queued, kv 0.91) → **163 tok/s** (27/stream). No retractions.
- 27B on the same L4s: ~360–490 tok/s → Flash-Next is ~0.35–0.45× the 27B's throughput vs a break-even of ~0.7–0.8×
  (its per-attempt accuracy is ~1.25×, prune25 likely a little less). Unpruned vLLM+offload was 94–120 (C19c).
- Only remaining lever: speculative decoding (MTP-3 / albucino drafter) — costs ~1.3–1.6 GiB/rank (fewer streams);
  vLLM MTP-3 on L4 had 45% acceptance and was slower (C19c). One MTP canary is the last cheap test.

### 2026-10-17 08:45 CT — prune25 eval120 (partial, preempted at 08:00 by ARC-3) ≈ the 27B; MTP canary v2 running
- q55 prune25 eval120 stopped at 08:00 (ARC-3 claim) with 115/172 outputs. On those same 115 outputs (scored from
  traces with direct_arm.parse_grid): **prune25 53**, unpruned Flash-Next (same seed) 60, prune12 50, **27B arm (e) 54**.
  → Pruning erases most of Flash-Next's edge; prune25 is about 27B-level per attempt, and 0.35–0.45× its L4 speed.
- C27 MTP canary v1 failed at draft load: SGLang's shared EP expert-location table is sized from the pruned target (384)
  and the 512-expert draft overran it. I pruned the draft to 384 with the target's layer-47 keep-list
  (c27_sglang_mtp.filter_draft_weights + draft view num_experts) and pushed v2 at 08:31 CT.

### 2026-10-17 09:45 CT — before-Monday plan (user may join a team with 8× RTX PRO 6000; decides Monday)
- User ideas: prune 50% of Flash-Next experts + top-5 routing, then RLVR to recover (my take: distill from the unpruned
  model first, RLVR as polish; only feasible with the team's GPUs); prune the 51 GB host PLE table (cuts load/host RAM,
  not GPU speed). 27B load on Kaggle is fast: weights 32 s, engine init ~6.5 min (SERVER_STARTING→READY 532 s); Flash-Next's
  9–52 min cold load is bytes (135 GB, 206 shards) + the slower public-model mount.
- Tests queued to answer the decision: (1) Kaggle C24 v15 = prune50 + top-5 + MTP0 speed ceiling (pushed 09:39; arms
  8/16 offered; accuracy ignored); (2) Kaggle C27 v2 = prune25 + MTP-3 with the draft pruned to 384 (running since 08:31);
  (3) GH200 q55b tonight = BF16 27B + C1f adapter vs BF16 base on the 86 half-panel outputs (decides whether the LoRA
  damage is the bf16→NVFP4 transfer or the training itself; NVFP4 + null adapter so far 28 vs 29 on 56 outputs → the LoRA
  serving path is fine). GH200 top-k accuracy jobs (25%+top-6/5, 50%+top-5) only if (1) clears ~350 tok/s.

### 2026-10-17 10:45 CT — Flash-Next L4: residency is the lever, MTP-3 doubles per-stream speed (C24 v15, C27 v2)
- **C24 v15 (prune50 + top-5, MTP0):** 8 offered → 8 resident steady **243–252 tok/s** (31/stream); 16-stream arm died on
  our prompt pool (12 prompts; IndexError) — untested. Per-stream speed is ~30 tok/s at prune25/top-10 (4–6 resident) and
  prune50/top-5 (8 resident): **top-k and prune depth do not change decode speed; only resident streams do**
  (4→131, 6→163, 8→247). Decode on L4 is bound by per-step overhead (host PLE gathers, hybrid attention/GDN kernels,
  TP sync), not expert compute. So top-5 buys nothing — keep top-10 (better accuracy); pruning matters only as memory.
- **C27 v2 (prune25 + MTP-3, draft pruned to 384 with layer-47 keep-list):** per-stream **53–68 tok/s** (2× MTP0);
  acceptance length **3.4** at 4 offered (80% of drafts accepted), 2.86 at 6; but only **3 resident** (draft full-context
  KV + states; kv 0.92) → 152 agg. Native pool 299k tokens, 5 slots.
- Projection: residency × ~55–65 tok/s. prune50 budget ≈ 17 resident MTP0 → ~10–12 with MTP → **550–750 tok/s** if the
  accuracy could be recovered (user's prune-50%-then-retrain idea; distill from unpruned); prune37.5 (19/40 dev40) → ~8–9
  resident × 60 ≈ 500. Next canaries: prune50 + top-10 + MTP-3 at 8/12/16 (fix prompt pool ≥16), then prune37.5 + MTP-3.
- 10:55 CT ARC-3 datapoints (RTX PRO 6000, Pennyroyal, Intel W4A16, unpruned drafter): our ARC-2 prune25 mask physically
  pruned → KV pool 2.07M vs 1.01M tokens, accept length 2.55 vs 2.67, decode −5%, 39 levels (harm on ARC-3); their own
  ARC-3 routing mask (held-out routed mass on pruned experts 2.1% mean, 5.7% worst layer) → 20 levels vs control 18.9.
  Masks are task-family specific: use ARC-2 routing captures for ARC-2 (ours are), never cross-task masks.
- 11:50 CT: user asks for a quick Dory1.0-4B test (NVIDIA looped 4B, 10-16; NVIDIA has used ARC data in recent models).
  No transformers support; vLLM PR #60149 open; overlaid onto the 0.30.0 image (scripts/dory_overlay/, 4 transformers-5.17
  fixes) and CPU-verified. Model downloaded to the GH200 (7.95 GB). Queued q55c: zero-shot dev40 at loops 4 then 2
  (32k cap, 16 streams, ~2.5 h) after q55b (BF16 + C1f path test, started 11:45 when ARC-3 released early).
- ARC-3 (11:43): their prune arms — prune25-arc3 20 levels, prune12-csaky 20, our prune25 14 (harm); own mask lossless
  when physically pruned (47 demo levels, accept 2.69, decode 749 tok/s, KV 2.07M). GPU free for ARC-2 for the rest of today.

### 2026-10-17 12:20 CT — C27 v4 (prune50 + top-10 + MTP-3): peak ~330 tok/s at 8 resident → Flash-Next on L4 closed
- 6 offered: 6 resident, windows 298/245/178 tok/s (per-stream 50→31 as context grows); accept length 3.67 (89%).
- 13 offered: KV pool 771,648 tokens → 8 resident at ~78k ctx (kv 0.99): **333/327 tok/s** in the steady windows
  (41.6/stream), then 174 when a 9th stream thrashed the pool; accept length 3.59 (86.5%).
- So the L4 ceiling for pruned Flash-Next with MTP is ~330 tok/s (pool-bound: 6.9 KB/token/rank FP8 KV × ~78k
  contexts), reached only at 50% pruning, where accuracy collapses (12/40). At accuracy-viable pruning (25%/37.5%) the
  pool with the draft is 299k–~450k tokens → 3–5 resident → ≤250 tok/s. The 27B does 360–490 at ~equal per-attempt
  accuracy to pruned Flash-Next. **Verdict: no Flash-Next Kaggle submission; the user's prune-and-retrain idea cannot
  beat the KV residency bound on L4.** Flash-Next stays a GH200 tool (teacher/distillation data, accuracy 83/76 vs 64).
- 10-18 entry (user option 1): n32 auto KV no tier (the 36.94/38.61 serving) + long NVARC + chain + follow-up + slot
  fix; notebooks/arc2026-n32-auto-nvarclong-chain-nvslot2-v030-20261017.ipynb; canary pushed 12:14 CT, unit
  arc2-n32nvlong-canary submits at 19:05 CT on GO.
- 12:40 CT ARC-3 on HiCache (Pennyroyal/SM120, `--enable-hierarchical-cache --hicache-size 32`): runs on the hybrid
  path; R=12+host tier vs R=10: +6.6% tokens, −12% per-stream decode, neutral levels; it rescues evicted prefixes
  (agent turns that pause), does not add resident decode slots. Our ARC-2 workload has no pauses → not a lever on L4.
  MTP-6 + prune375 canary (C27 v5) pushed 12:23 CT as the last Flash-Next speed datapoint.
- 14:45 CT: C27 v6 ran **prune37.5 + MTP-3** (builder hardcoded '--mtp-steps 3'; fixed), no CPU token cap: pool 611,392
  tokens, 9 slots. 4 offered → 254/174/214 tok/s (per-stream 47–63); 9 offered → 6–7.7 resident, 288/179/236, kv 0.97;
  accept length 3.5 / 3.3. Consistent with the residency ceiling (~300 at 37.5% pruning). v7 = real MTP-6 pushed 14:42.
  10-18 canary GO 12:41 (auto-submit 19:05). q55b adapter arm 85/86; base arm next; Dory after (~15:30).
- 15:20 CT: **MTP-6 is impossible for Flash-Next in stock SGLang**: QSA requires speculative draft tokens ≤ the compress
  ratio (4) → max 3 steps (v8 failed at load with that NotImplementedError). C27 closed: the Flash-Next L4 ceiling is
  ~330 tok/s (prune50 + MTP-3), ~300 at prune37.5, 150–250 at prune25. No more Flash-Next Kaggle pushes.

### 2026-10-17 17:10 CT — **10-17 entry = 39.31 (best)**; LoRA damage is the bf16→NVFP4 transfer; Dory failed at serve
- `arc2-n16-auto-nvarclong-v030` (n16 auto KV, host tier, smallest-first, chain, follow-up, slot fix, NVARC 1200 s/4
  perms) = **39.31**. Grid so far: n16 fast 37.08 → n16 long 39.31; n24 fast 28.61 → n24 long 34.86; n32 long (old
  harness) 36.94/38.61 → n32 long + chain + slot fix submits tonight (10-18).
- q55b path test, 86 half-panel outputs, same BF16 server: **BF16 + C1f adapter 40 vs BF16 base 39** (both 26; 14/13
  exclusive); NVFP4 base arm (e) on the same outputs 41; NVFP4 + C1f was 31 vs 44. The adapter is neutral on the base it
  was trained on and loses ~13 only when applied to the NVFP4 base. Adapter arm used fewer tokens (median 46.8k vs
  52.7k). Next: the same adapter on the official FP8 checkpoint (downloaded, 29 GB) — if neutral there, fine-tunes can
  ship on FP8 serving (SGLang FP8 27B ran 402 tok/s on L4, C21).
- Dory q55c failed at serve for both loop settings: vLLM API server KeyError 'rope_type' (config overlay; diagnosing).

### 2026-10-17 21:50 CT — **FP8 serving fixes the fine-tune path: C1f adapter +4 on the official FP8 27B**
- q55d, same 86 half-panel outputs, one FP8 server (vLLM 0.30, Qwen/Qwen3.8-27B-FP8, --enable-lora, MTP-2):
  **FP8 + C1f adapter 47 vs FP8 base 43** (both 35; 12 adapter-only, 8 base-only); tokens median 52.4k vs 56.7k; 0 errors.
  Same outputs: BF16 base 39, BF16 + adapter 40, NVFP4 base arm (e) 41, NVFP4 + adapter 31 (10-12).
  → bf16-trained LoRA deltas transfer to FP8 (and BF16) but not to NVFP4. FP8 base ≈ NVFP4 base in accuracy.
- Next: re-test the hint-distilled adapters C1d (r32) and C1e (r16) on FP8 (one arm each, base known = 43), then an L4
  FP8 + LoRA speed canary on Kaggle (C21: SGLang FP8 402 tok/s; vLLM FP8 on SM89 unmeasured). Dory started 21:45.
- 22:40 CT: Dory GH200 partial: 0/18 solved at loops 4 (18/18 parsed grids, ~49k tokens each); 27B and Flash-Next
  11/18 on the same outputs → not an RLVR base (no reward signal). Local 3090 smoke abandoned (nvcc/ninja toolchain).
  C28 done (docs/experiments/task_c28_20261018.md): FP8 + LoRA notebooks built; public mirror saltb0x/qwen3-8-27b-fp8
  verified complete (30,890,049,597 B); adapter dataset jcole75/arc2-c1f-r16-adapter uploaded. Speed canary pushed 22:40.

### 2026-10-17 23:58 CT — FP8 + LoRA L4 speed canary (C28): ~276 tok/s sustained at n16 → NO_GO vs the ≥330 rule
- vLLM 0.30, saltb0x FP8 mirror, C1f r16 adapter via --enable-lora, MTP-2 (accepting), host tier, n16: five-minute
  windows 310 / 280 / 261 / 272 / 256 tok/s; sustained 276 over 24 min at full n16; 0 preemptions; 257 placeholder
  outputs, 0 client errors; server ready in 591 s. NVFP4 n16 in the same harness ≈ 370 → FP8 + LoRA runtime costs ~25%.
- Implication: an adapter must be worth > ~25% coverage loss to pay off through the LoRA path; C1f's +4/86 (~9%) does
  not. Better path: merge the adapter into BF16 weights and re-quantize to FP8 (block e4m3, Qwen's recipe) → serve as
  a plain FP8 checkpoint (SGLang FP8 did 402 tok/s at n24, C21; vLLM FP8 without LoRA unmeasured on L4). Decide after
  C1d/C1e FP8 results (~03:00 CT). Sunday's entry stays the best 27B×NVARC combination.
- 00:05 CT 10-18: **Dory1.0-4B zero-shot dev40 = 0/40 at 4 loops and 0/40 at 2 loops** (245k cap; median ~49k tokens,
  stop finishes; 32–36/40 parsed grids). 27B 20/40, Flash-Next 23/40 on the same slice. No reward signal → not an RLVR
  base. Closed. (vLLM 0.30 overlay for Dory kept in scripts/dory_overlay/.) C1d FP8 arm started 23:39.

### 2026-10-18 05:25 CT — overnight: GH200 idle 23:39–05:20 (my bug); 10-18 entry pending
- The C1d/C1e FP8 adapter jobs waited on `[ -s COPY_DONE ]` but the markers were 0-byte files (touch) → the runner's
  job sat in its wait loop ~5.7 h with the GPU idle. Fixed (markers now non-empty); C1d starting ~05:20, C1e after,
  then q57. Lesson: never gate on `-s` for marker files; verify a job's START line within minutes of launch.
- The score observer had the wrong date pattern; fixed and relaunched. 10-18 entry (n32 + long NVARC + chain) PENDING.

### 2026-10-18 08:15 CT — C1d on FP8: neutral (42 vs 43); C1e waits for the ARC-3 window
- q55f, 86 half-panel outputs, official FP8 27B + C1d (hint-distilled, r32): **42/86 vs FP8 base 43** (31 both; 11
  adapter-only, 12 base-only). Below the +5 rule → no merge/re-quantize for C1d. Scored with
  `work/submission_watch/score_halfpanel_fp8.py` (reproduces C1f 47 vs 43).
- q55g C1e (r16) started its job at 08:12 but is gated by the ARC-3 window until 16:05 CT (asked ARC-3 in
  GH200_SCHEDULE.md to release if unused). Watcher: unit `arc2-watch-c1de` → `work/submission_watch/watch_c1de_fp8_20261018.log`.
- So far only C1f (+4) is positive; unless C1e is ≥ +5, adapters are dropped for this competition.

### 2026-10-18 10:05 CT — 10-18 entry scored **31.94** (n32 + long NVARC + chain + follow-up + slot fix)
- −7.4 vs n16 with the same NVARC and harness (39.31); below the old-harness n32 entries (36.94/38.61). n32 loses under
  the current harness — likely 32-stream KV-pool thrash (no host tier; the Kaggle bench showed 575 preemptions in 150 min
  at c32) and follow-ups competing for the pool. n16 is the serving to keep; 10-19 entry (n16 + NVARC 16/16 inference
  and rescoring augs) submits 19:05 CT. For 10-20 the n16-vs-n32 question is settled: n16.
- C1e FP8 arm running since 08:20 (ARC-3 released its window; 52/86 at 09:51).

### 2026-10-18 11:10 CT — C1e on FP8: 41 vs 43 → **adapters dropped for this competition**
- q55g, same 86 half-panel outputs, FP8 27B + C1e (r16): **41/86 vs FP8 base 43** (31 both; 10 adapter-only, 12
  base-only). FP8 adapter results: C1f +4, C1d −1, C1e −2 — none reaches +5, and the LoRA runtime costs ~25% L4
  throughput (C28). No merge/re-quantize. Remaining days go to NVARC levers on the n16 entry.
- GH200: ARC-3 animation screen claims after C1e's FINISH (Arcturus waited for it); q57 parked in hold/ until ARC-3's
  FINISH (by 16:00 CT).

### 2026-10-18 19:50 CT — quota, visible-skip, Monday entry
- Kaggle pool read 57:04/60 (user) after two eval120 validation arms (A base, C cap64k n24) ran ~1.8 h and were
  stopped for quota; billing is ~4 quota-h per L4×4 hour again. No validation results.
- New `build_notebook.py --visible-skip`: visible run writes a placeholder submission and skips all later cells (IPython
  input transformer); hidden rerun unchanged. Real cost ~14 min session (startup dominates) ≈ 0.9 quota-h.
- Visible test file has **240 tasks** → hidden ≈ 2× eval120 (supports the ×0.5 validation clock).
- Monday entry (user): n24 + cap 64k + tonight's NVARC settings, visible-skip; submits Mon 19:05 CT.
- Sweep plan + quota math: docs/plans/team_l4_sweep_plan_20261018.md.

### 2026-10-19 05:30 CT — prune25 full eval120: Flash-Next keeps a ~20% per-token edge; admission control built
- q57 (Flash-Next prune25, eval120 seed 2, 172 outputs, attempt 1), GH200 truncation at each cap, tokens equal per pair:
  48k 47 vs 27B 42; **64k 64 vs 53** (unpruned 63); 80k 71 vs 60; 100k 75 vs 63. Seed 1 (115 shared) agrees.
  Corrects the 10-17 note that pruning erased the edge. Break-even on Kaggle: prune25 ≥ ~0.82× the 27B's L4 tok/s at
  the same cap (measured ~0.5× at the old cap) → an L4 speed test at 64k with more streams decides it (needs quota/GCP).
- GPU idle 23:51–05:11 (my miss: nothing queued behind q57). New watcher unit `arc2-watch-gh200q` alerts on 20 min idle.
- Adaptive admission (user idea): `scripts/patch_direct_admission.py` gates every 27B request on vLLM /metrics (floor
  always admitted; above it only while KV < high-water, nothing waiting, no preemption in the cooldown; one admission
  per poll; waits for the first reading; fails open after ~30 s unreadable). Mock: static 32 → 69 preemptions; gated →
  0, holds at the high-water level.
- L4×4 KV pool from Kaggle server logs: 1,263,057 tokens (auto KV = fp8, 11.8 GB/GPU). n24 × 64k worst case ≈ 1.7M, so
  even Monday's entry can preempt late in the run.
- Queued: q58 admission test on an L4-sized pool (GH200, 44 GiB fp8 KV ≈ 1.26M tokens, tier 32 GB, cap 64k):
  S24 / S32 / AD32, 100 min each, after ARC-3 releases (~16:00); then q59 prune25 seed 3 (9.5 h wall, before 08:00).

### 2026-10-19 10:50 CT — 10-19 entry scored 37.22 (NVARC 16/16 aug, 1800 s/key, DFS 1080)
- −2.1 vs 39.31 (same n16 serving, NVARC 1200 s/key, 8/8 aug, DFS 540). Within ~1.5σ of noise but not a gain; the extra
  NVARC time most likely came out of the 27B's hours (coverage-limited). Tonight's queued entry (n24 + 64k cap) uses
  the same NVARC settings, so it is a clean test of the cap/concurrency change against 37.22.

### Recovered result (10-05, not previously in the repo): FastMTP retraining of the 27B MTP head — no gain
- GH200 run `fastmtp_20261005` (deleted in the 10-06 storage cleanup; result recovered from the 10-05 session
  transcript): FastMTP (Red Hat Speculators) on the 27B's own xhigh ARC traces, 1,084 training rows (~170 GB hidden
  states from the served NVFP4 model), spliced into NVFP4. Mean accepted tokens per step: original 2.16 (MTP-2) /
  2.43 (MTP-3) vs retrained 2.14 / 2.42. Closed. The Qwen3.5-0.8B 3090 rehearsal also showed no gain (library
  default Muon lr 1e-4 3 epochs: −6%). Scripts: `scripts/fastmtp/`. ARC-3 reports +6–8% (2.68 → 2.84) on their model
  with their own recipe — compare recipes before retrying.

### 2026-10-19 19:20 CT — q58: adaptive admission on an L4-sized KV pool (GH200, 1.263M tokens = L4×4 pool)
27B NVFP4, vLLM 0.30, 64k cap, chain + follow-up, eval120 smallest-first, 100 min per arm:

| Arm | First-turn outputs | Attempt-1 solved | Follow-ups | Gen tok/s | Preemptions | Prefix hit |
|---|---|---|---|---|---|---|
| S24 static 24 | 94 | 35 | 59 | 912 | 84 | 3.6% |
| S32 static 32 | 92 | 30 | 48 | 903 | 219 | 0.1% |
| AD32 adaptive (32 workers, floor 16, KV < 0.85) | **97** | **42** | **62** | 909 | **14** | 1.6% |

- Adaptive admission cuts preemptions 6× vs static 24 and 16× vs static 32 at the same throughput, with slightly more
  outputs. The GH200 is compute-rich, so raw tok/s doesn't move here; on L4 preemption recompute costs more, so the
  benefit there should be larger. Builder flag ready: `--admission-kv-high 0.85`.
- Prefix-cache hit rate ~0–4% in every arm despite follow-ups/chains re-sending 60–100k tokens → q58c tests
  `--mamba-cache-mode all` tonight.
- Next: q58b (4-bit KV) running from 19:17.

### 2026-10-20 06:00 CT — q58b: 4-bit KV (int4_per_token_head) is worse on accuracy and speed — closed
27B NVFP4, vLLM 0.30, Triton attention (main + MTP-2), 28 GiB KV budget, half-panel 86, xhigh, 245k cap, 12 streams:
- KV pool: int4 **1,511,511** tokens vs fp8 816,737 (1.85×).
- FP8 arm complete: **46/86** attempt-1 (FP8-model base was 43, NVFP4 base 44 on these outputs).
- int4 arm, 69 of 86 outputs before ARC-3's 08:05 claim: **28 solved vs 40 for fp8 on the same 69** (52-output read: 19 vs 30); median
  wall per output 3,309 s vs 1,463 s (2.3× slower per stream); median tokens 47k vs 55k (shorter, less accurate traces).
- The 1.85× pool cannot pay for a ~37% accuracy loss and half the per-stream speed. Closed; KV memory has to come from
  elsewhere (adaptive admission, lower cap, trimming state slots).

### 2026-10-20 12:45 CT — Follow-up gate (research loop "dead follow-ups"); tonight's entry
- Measured on the q58 GH200 eval120 records (40-min windows, cap 64k): follow-ups are 59/48/62 per 94/92/97 first turns
  (S24/S32/AD32), 9–11% of decode tokens, 73–74% of prompt tokens (each re-sends the first turn), 13–22% of request
  time; ~0.24 of a first turn each. They added 7 solves in 169 (4/2/1); 102 of the 169 were on outputs whose first
  answer was already right. A follow-up grid is published only when NVARC's top is empty or equals the 27B first answer
  (direct_first merge), so skipping the others loses nothing by construction.
- `scripts/patch_direct_followup_gate.py` (+ `tests/test_patch_direct_followup_gate.py`, 4 tests incl. the frozen 39.31
  copy, which has no GridFrame and no --resume) and `build_notebook.py --followup-gate` (adds `--nvarc-submission
  /kaggle/working/nvarc_submission.json`; run_id suffix `_fugate`). NVARC top = first valid non-[[0]] grid of
  (attempt_1, attempt_2), as in the merge.
- Entry `arc2-n16-nvarclong-fugate-v030` = `--streams 16 --tier 32 --followup-gate --visible-skip` (SETTINGS identical
  to the 39.31 notebook apart from the gate). GH200 q58a integration check (30 min, n16, synthetic NVARC file rotating
  true/wrong/empty tops) runs when ARC-3 releases the GPU (~14:45 CT); submit unit waits for `fugate_GO`.
- Gain is unmeasured: it depends on how often NVARC's top is present (fast-NVARC smoke: 104/172 non-empty; long NVARC
  likely more). Upper bound ≈ 13–22% more 27B first-turn time.

### 2026-10-20 13:30 CT — 3-bit experts for Flash-Next (ARC-3's int3 hook): kernel check on sm86
- ARC-3 (Arcturus): Flash-Next Intel W4A16 with the non-uniform 37.5% mask; layers 6-23 + 40-43 re-quantised to int3
  g128 at load via humming-kernels 0.1.12 in their SGLang fork (HummingMoEMethod). RTX PRO 6000: 18 vs 16 streams
  (KV 2.82M vs 2.59M), +7.3% tokens in the window, levels per token 0.967x, accept length unchanged. Error 0.25-0.28
  relative (int4 0.10). A clip-searched overlay (~0.19) is being built.
- Local 3090 (sm86), bench_humming indexed MoE, Flash-Next TP4 shapes, 320 experts, top-10, bf16 act:
  int3/int4 time = up 0.88/0.86/0.88/0.90, down 0.89/0.86/0.84/0.82 at M = 8/16/32/64, so int3 is 10-18% faster per
  MoE step (H20: 3-7% slower). Not compared with Marlin int4. Setup: nvidia-cuda-cccl-cu12 headers, a CUDA_HOME with
  cuda.h + crt/, ninja, HUMMING_DISABLE_PARALLEL_BUILD=1.
- Why it matters on L4: Flash-Next throughput tracks resident streams (handoff: ~30 tok/s per stream). Desk estimate:
  int3 on those 22 layers frees ~1.6 GiB/rank, which is +~40% KV pool (~582k → ~800k tokens). User 10-20: test
  prune37.5 (non-uniform) + int3. Next: an arc2-jobs L4 box at 64k cap + MTP-3, int3 vs int4, sustained tok/s and
  resident streams (gate ~310); accuracy on eval120 only if it passes. Check with Son first.
- 14:45 CT: **q58a gate check GO** (GH200, frozen 39.31 client + gate, 16 streams, chain + follow-up, cap 102400, synthetic
  NVARC tops rotating true/wrong/empty): 75 records in the 30-min window, 38 first turns, 21 follow-ups skipped (all with
  NVARC top present and ≠ attempt 1: 14 wrong-grid tops, 7 true tops), 16 follow-ups run (all with empty or matching top),
  0 errors, 0 violations. Follow-ups that did run took 2,868 request-seconds vs 20,411 for first turns. `fugate_GO` written;
  unit `arc2-fugate-submit` pushes `arc2-n16-nvarclong-fugate-v030` and submits at 19:05 CT.
- 15:05 CT: **arc2-jobs box job `fnxw3-001`** (Son approved 14:10 CT): Flash-Next prune375nu (ARC-3 non-uniform 37.5% mask,
  sha 0691a65a66ae) + int3 routed experts on layers 6-23/40-43 via ARC-3's humming hook, vs the same at int4, on 4xL4.
  Stack: stock SGLang 0.5.21 from the C24 sm89 wheelhouse (ships humming-kernels 0.1.12 + cu13 toolchain; its
  humming.py/auto_round.py are byte-identical to the Pennyroyal fork's), TP4 (no EP: per-layer expert counts 256..400),
  MTP-3, target = albucino W4A16+FP8-PLE hybrid from HF (129 GB; AutoRound int4 g128 sym; bundles the int4-g32 drafter),
  ARC-3's prune + w3 hooks appended to upstream qwen4_exp.py (env-gated). Our direct client on eval120 at the 64k cap,
  20 streams offered, 30-min window per arm; /metrics every 30 s. Job dir: scratchpad fnx_w3/ (driver.py, run.sh);
  wheelhouse upload u20261020193301a4d16dd3. Unverified: upstream load_weights vs the fork's renumbered expert stream (the
  hook raises if it differs). Son's same-day vLLM result (DP2xTP2+EP4: keep-384 537.6 tok/s @32 lanes, keep-340 547.5 @39,
  vs TP4 373.6/433; INT4 KV with a known mixed-prefill corruption) is the bigger lever; int3 is the add-on to port there.
- 15:56 CT: `fnxw3-001` ended after the int4 arm's launch (1 Spot preemption; $1.40). What worked on stock SGLang 0.5.21 /
  C24 wheelhouse on 4xL4: venv + 129 GB HF download in ~8 min; ARC-3's prune hook engaged on upstream qwen4_exp.py
  (`ARC3_PRUNE_LOADED`, non-uniform 256..400 per layer); target W4 AutoRound loaded in 310 s at 14.24 GB/rank (avail
  7.38 GB), drafter 0.90 GB; KV pool 397,184 fp8 tokens at mem 0.90 with MTP-3 (weights-bound, which is what int3 frees);
  target verify CUDA graphs captured. Failure: the drafter's decode-graph capture in the JIT Marlin MoE kernel, "invalid
  thread config" for MKN [20, 2560, 320], g32: I had dropped `--expert-parallel-size 4`, so TP4 sharded each expert to
  N=320/K=160 per rank, untileable at group 32. c24/c27 ran EP4 (whole experts per rank). Resubmitted as `fnxw3-002`
  with EP4 (all kept counts are multiples of 16; the hook's layer check reads the global expert count).
- 16:12 CT: **q58c closed** (GH200, L4-sized pool, adaptive admission 0.85/16/90 at 32 workers, cap 64k, chain + follow-up,
  40 min per arm): ALIGN (prefix caching + host tier 32 GB) vs OFF (no prefix caching, no tier). Engine generation
  2.45M vs 2.38M tokens (1020 vs 994 tok/s), attempt-1 solves 21 vs 18 (noise), pass@2 23 vs 20, preemptions 0 vs 4,
  prefix-cache hit rate 2.3% vs 0 (follow-ups re-prefill almost entirely either way). Verdict: keep prefix caching + tier;
  turning them off buys nothing. The research loop's 10-19 "prefix caching OFF" proposal is closed by this.
- 16:30 CT: `fnxw3-002` (EP4) failed in weight load: `gptq_marlin_moe_repack` OOM on every GPU (21.95/22.03 GB) ~5 min
  in, vs 14.24 GB/rank after load at TP4. EP4 on the AutoRound/GPTQ-Marlin path is far heavier than on the NVFP4 stack
  where c24/c27 used it. `fnxw3-003`: back to the TP4 config that loaded and captured the target graphs, and no MTP
  drafter for either arm (its int4-g32 experts can't tile under TP4 sharding). The int3-vs-int4 A/B (pool, resident
  streams, per-step cost) stands without MTP; absolute tok/s will sit below the MTP-3 configuration. $0.50 for 002.
- 18:10 CT: `fnxw3-003` (TP4, no MTP) reached a healthy int4 server twice (KV pool **748,544** fp8 tokens at 20 streams,
  context 81,920, load ~8 min after an ~8-min setup) but Spot preempted it three times in 2 h (16:49 at launch, 17:47 at
  the int4/int3 boundary, 18:05 during load); the 17:40 window's summary was lost to the 5-min snapshot. Cancelled and
  resubmitted as `fnxw3-004`: 20-min windows, 60-s wrap-up, and a restart rule that accepts a snapshotted window ≥80%
  complete instead of rerunning. Spend so far today ≈ $3.5. Lesson for the box: keep each arm under ~35 min of box time.
- 18:20 CT: **int4 arm interim (fnxw3-003 attempt 2, 18 of 30 min snapshotted)**: TP4, no MTP, prune375nu, 20 streams
  offered → 19 resident (max_mamba_cache_size 20 is the cap, 1 queued), KV pool 748,544 fp8 tokens of which 30% used at
  18 min (KV not binding at this stream count), steady decode ≈ **176 tok/s aggregate = 9.3 tok/s per stream**
  (kv_used growth and realtime_tokens_total agree). vs our earlier SGLang no-MTP figures (131/163 tok/s at 4/6 resident,
  ~30 tok/s per stream): per-step time grows ~3.5x from batch 4-6 to 19 → expert-weight reads (19 × top-10 per layer)
  dominate the step on L4, i.e. bandwidth-bound; int3 (−25% bytes on 22/48 layers) should show as a per-step gain here,
  as the sm86 microbench (0.82–0.90x) suggests. No request finished within 18 min (64k generations at this speed take
  >1.5 h), so client records and SGLang's completion-time counters are empty; throughput comes from the realtime counter.

### 2026-10-20 21:00 CT — **Flash-Next int3 (humming) vs int4 (GPTQ-Marlin) on 4xL4: 2.17x decode, but +5 GB/rank**
`fnxw3-004` (5 Spot preemptions, then a clean attempt; `fnxw3-005` with 10-min windows agrees): stock SGLang 0.5.21 /
C24 sm89 wheelhouse, TP4, no MTP, prune375nu (ARC-3 non-uniform mask), albucino W4A16+FP8-PLE hybrid, 20 streams
offered → 19 resident (mamba cache cap), cap 64k, eval120 prompts, 20-min windows, same seed.
| arm | weights/rank (load) | KV pool (fp8 tokens) | steady decode | per stream |
|---|---|---|---|---|
| int4 GPTQ-Marlin, all layers | 14.24 GB (266 s) | 748,544 | 177 tok/s | 9.3 |
| int3 humming g128, layers 6-23 + 40-43 | 19.36 GB (122 s, requant 8.4 s) | 581,632 | **384 tok/s** | 20.2 |
- Realtime token counter and KV growth agree in both arms; rates flat over the window; 1 queued request each.
- The 2.17x is mostly humming's MoE kernels vs GPTQ-Marlin at batch 19 on L4 (the sm86 microbench put humming int3
  at only 0.82-0.90x of humming int4), so humming at **4 bits on all layers** is the obvious next arm (no accuracy cost).
- Memory went the wrong way: +5.1 GB/rank for the int3 arm (ARC-3 saw +9% pool on the RTX PRO 6000). Either the
  force-requant keeps the W4 tensors or humming's layout/workspace is larger under TP4; asked ARC-3. Until fixed, int3
  on this stack buys speed, not pool.
- Context: 27B on L4 = 360-490 tok/s with MTP-2; Son's vLLM DP2 Flash-Next = 537-548 (INT4 KV). 384 without MTP at
  19 streams puts Flash-Next on SGLang at the break-even already; MTP-3 (drafter via humming requant too, to dodge the
  g32 Marlin tiling) and the memory fix are the two levers left. Spend today ≈ $14 across fnxw3-001..005.

### 2026-10-20 21:50 CT — **The leaderboard surge is the 27B with budget forcing, not NVARC** (user asked about Trian 46.53)
- LB 10-20: 57 teams > 40; top 88.06; we are #59 at 39.31 (top of the 1,174-team NVARC plateau). Since ~10-15 a
  synchronized surge into the 50s–60s (NguyenThanhNhan 32.8→66.0 in 4 days; guoqin gu 27.6→64.7 in 6 subs; mikelou1
  45→66.4; Flying Pandas 33→57.9; okiek 39.9→63.5; Trian 5→46.5). No public notebook above 35.9, no new model.
- Forum: NguyenThanhNhan = one xhigh pass of 27B FP8 + MTP at 65k over all tasks, **forced commit after 49k reasoning
  tokens**, SGLang (fp8 KV, flashinfer, EAGLE-3, mamba ratio 0.5); mikelou1 (66) = "not a NVARC ensemble", "the rule is
  in almost every trace", CV 79%. Hiểu Vy: the 27B scores 80% on eval120 offline.
- Us: 27B-only 24.03/17.50/13.75; q58 records show 31–36% of first turns die at the 64k cap holding ~50% of tokens. We
  recorded this recipe on 10-05 (intel_20261005.md), added `--thinking-budget` to direct_arm.py, never measured it.
- Queued `q58z_budget_forcing_eval120.sh` on the GH200 (after the MoE chain, before q59): CTRL vs 49k vs 40k budgets,
  entry serving, n16, cap 65536, chain-tests, no follow-up, 60-min windows, traces saved. Team note:
  arc-2/research/deep-dives/2026-10-20-2150-lb-surge-27b-harness.md. lb_risers.sh added to the research loop.

### 2026-10-20 22:05 CT — correction: budget forcing was measured on 10-05 and lost; q58z shelved
- score_limiters_20261004.md "budget forcing closed" (10-05): `thinking_token_budget` 49,152 (+12k answer), xhigh, 2
  attempts, holdout30, NVFP4: **10/50 vs 24/50 uncapped**, 4.92M vs 8.54M tokens → 2.0 vs 2.8 solves per M tokens. Run
  dirs `direct_xhigh_budget{49152,65536}_a2_gh200_20261005` (rescored tonight: 10 and 18 of 50 by submission.json).
  The 21:50 entry above and the q58z queue script repeated a closed experiment; q58z moved to `shelved/` on the GH200
  and in the repo. Team note corrected (arc-2 7eaf642).
- What remains of the 60s-band gap: the band serves the 27B in **FP8**; we serve NVFP4 for L4 speed. Open
  measurement: FP8 vs NVFP4 on the same eval120 panel at the 64k cap (FP8 base 43/86 on the half panel 10-17 vs NVFP4
  53/172 at 64k in q58 — compare on the shared 86 outputs first, then decide a GH200 arm).
- 22:12 CT — **precision is not the gap either.** On the 86 shared eval120 outputs (half panel), one xhigh attempt, solved
  (solved within 64k completion tokens): FP8 base 43 (32), BF16 38 (31), NVFP4 vLLM-0.30 default 43 (36), NVFP4 Kaggle
  n24-fp8kv config 40 (35), Flash-Next prune25 42–45 (37–39), memhole w16k 31 (23). The 27B solves ~40–45% of reached
  outputs at the 64k cap whatever the weight precision; the Kaggle 27B-only 24.03 = that rate × ~65% coverage. The 60s
  band has full coverage AND a ~60% per-output rate (harness: verification / code / voting). Levers in order: coverage
  (Flash-Next at 540 tok/s = a full pass over ~344 outputs in ~7 h), then per-output rate (harness), not serving flags.
  Team note: arc-2 8f47f27. Next box test: Flash-Next keep-384 on Son's INT4 DP2 stack, eval120 at 64k, our client.

### 2026-10-20 22:25 CT — C26 built: NVARC 38.61 + Flash-Next keep-384 on stock vLLM 0.30 (Son's INT4 stack, fast load)
- Son's push (685eca71 + b62a0fd7) was FLASHNEXT-START-HERE.md and a re-sync of `flashnext_vllm/`; his Kaggle
  assets are private to sonphamorg, so ours were rebuilt under jcole75: `arc2fnx-load-bundle` (dataset),
  `arc2fnx-venv-vllm030` (CPU notebook, complete), `arc2fnx-k384jack-overlay` (box job fnxov-001: overlay 1.56 GB +
  compile-cache pack 100 MB, served smoke OK in 810 s cold on the box; uploading to Kaggle now), hybrid = public
  `mirzamilanfarabi/qwen3-8-flash-next-w4a16-fp8ple-albucino`.
- New: `scripts/c26_flashnext_vllm_runtime.py` (C25 controller reused; prepare = kaggle_fast prefetch/venv/overlay,
  start_server = fnx_server_argv TP4 EP4 INT4-KV + BF16 indexer + `--load-format fnx_overlay`, vLLM metrics for the
  watchdog, client = C25's + `--nvarc-submission` gate), `scripts/notebook_flashnext_vllm.py` (builder; visible-skip
  as its own cell after the frozen first cell), `build_notebook.py --llm flashnext-vllm`, tests (36 pass). Built:
  `notebooks/arc2026-nvarc38-flashnext-vllm-k384-v030-20261021.ipynb` (n16, cap 65536, context 98304, gate on,
  visible-skip on). Untested on a GPU: needs a canary (a no-visible-skip build on Mark's account, ~1 h visible run)
  once the overlay dataset is ready; box job fnxacc-001 measures the same stack's accuracy on eval120 meanwhile.
- 22:52 CT — C26 canary pushed on Mark's account (user: "do the full canary on Mark's"; Jack's quota 57/60 h, resets
  Fri 19:00 CT): `markbarney/arc2fnx-c26-k384-canary-20261021` (no visible-skip: NVARC reduced + fast load + 4-task
  no-think panel, eight checks). Assets shared with markbarney: arc2fnx-load-bundle, arc2fnx-k384jack-overlay,
  arc2fnx-venv-vllm030. Two 400s before it pushed: the 51-char title (Kaggle caps titles at 50). Kaggle untars
  uploaded archives, so the overlay dataset holds boot_cache_pack/ as a directory; c26 restores from either form.
- 23:22 CT — research-loop URGENT (vLLM #51571: MTP + async scheduling corrupts hybrid-GDN outputs on the V1 model
  runner) checked against vLLM 0.30 source in our container: MTP is an Eagle-type method so async scheduling defaults
  ON, but `use_v2_model_runner` is True unless the speculative method is ngram/draft_model/medusa/... — MTP is not in
  that list, and the running GH200 server logs "Using V2 Model Runner". Our 27B serving is on the runner the issue
  calls clean; no action. (C26/Flash-Next runs without MTP anyway.)
- fnxw3v2-001 (humming four-arm, $3): Marlin arm served but the client logged 0 generated tokens in its 20-min window
  (15 running; a metrics-or-prefill question, not the 177 tok/s of fnxw3-004), the all-layers humming-int4 arm's
  server was killed (rc −9) at load; int3 arms never ran. Parked; outputs in the scratchpad out/fnxw3v2-001.
- 23:30 CT — **C26 canary v2 PASSED on Mark's account** (`markbarney/arc2fnx-c26-k384-canary-20261021` v2, 1,044 s
  total, all eight checks): NVARC reduced pass OK; fast load on Kaggle: venv prefetch+extract 13 s, cache restore
  61 s (1,711 small files), overlay prefetch 68.8 GB in 15 s (page cache), model load 70 s/rank, init engine 133 s,
  server ready 340 s after the GPU handoff; smoke chat "OK"; 6 client requests at 4 no-think lanes (101 tok/s, 25 per
  lane), 1 parsed, 1 slot filled; **the follow-up gate fired** (`followup_skipped: nvarc_top_differs` on 0934a4d8);
  NVARC answers preserved. v1 had failed only on my sys.path guard. Pushed the visible-skip build to
  `jcole75/arc2026-nvarc38-flashnext-vllm-k384-v030-20261021` for the 10-21 slot (decision pending with Jack/Son).
- 23:55 CT — `jcole75/arc2026-nvarc38-flashnext-vllm-k384-v030-20261021` v1 visible run COMPLETE (visible-skip:
  placeholder for 240 tasks, later cells skipped; a few minutes of quota). Ready to submit for 10-21 on Jack's word.

### 2026-10-21 00:35 CT — **Son's INT4 Flash-Next stack is fast but accuracy-broken on ARC** (fnxacc-001, box, $7)
- keep-384 (Jack's mask), DP2×TP2+EP4, INT4 dense/QSA/HC-up, INT4 KV, BF16 indexer, bf16 Mamba state cache, 30 lanes,
  our client at xhigh / 65k cap on eval120 smallest-first: 538 tok/s sustained (Son's number holds), but after 72 min
  **27 of 30 finished requests ended at the 65k cap, 1 parsed, 0 solved**. Traces are coherent but telegraphic and
  wander ("I'm stuck", re-reading the prompt); no repetition loops.
- Same 30 outputs on the GH200 Flash-Next runs: prune25 C23b (SGLang NVFP4) 16/30 solved with 28 stop / 2 length;
  seed2 16/30, 30 stop; unpruned NVFP4 vLLM 18/30; the 27B NVFP4 17/30. So the stack, not the prune, is the loss.
- Suspects: the bf16 Mamba/GDN state cache (`--mamba-ssm-cache-dtype bfloat16`; our 27B needs float32 ssm, 10-06
  "fp32ssm" fix) and the INT4 KV / INT4 dense (Son: INT4 dense top-20 KL 0.126 vs BF16). fnxacc-001 cancelled;
  **fnxacc-002** queued ($10): arms ssm32 (float32 state, INT4 KV), ssm32_bf16kv (float32 state, bf16 KV), bf16kv
  (bf16 state, bf16 KV), 16 lanes, 45-min windows on those 30 outputs; reference 16–18 solved / ≤2 length.
- Consequence: **C26 as built must not be submitted** (its LLM phase would add ~nothing; the entry would be
  NVARC-only ≈ 35). The Kaggle fast-load path itself is validated (canary); the serving flags will change with the
  fix (float32 ssm is a one-flag change in c26 `server_argv`; bf16 KV costs lanes: the Kaggle TP4 fit drops ~16 → ~10).
- 02:00 CT — fnxacc-002 arm ssm32 (float32 Mamba state, INT4 KV, 16 lanes, 45-min window on the 30 smallest
  outputs): 4 requests finished (all `stop`, mean 56k tokens, 4 answered, **0 solved**), 12 killed by the window —
  my window was too short for 16 lanes at 367 tok/s (23 tok/s per lane; the cap needs 47 min). Inconclusive on
  cap-outs, weakly negative on accuracy. Cancelled ($4); **fnxacc-003** ($8): arms ssm32_bf16kv (float32 state +
  bf16 KV) then stock, 16 lanes, 85-min windows so every request reaches stop or the cap. Reference on these 30:
  GH200 stacks 16–18 solved, ≤2 length.
- 06:05 CT — fnxacc-003 (Spot: 5 preemptions, now attempt 7) arm ssm32_bf16kv at 16 lanes is KV-thrashing: bf16 KV
  pool is ~4x smaller than INT4's, metrics show 10 running / 6 waiting / kv usage 198% — requests barely finish
  (2 stops in 45 min). The auto-resubmit (fnxacc-004, if 003 ends scoreless at its 06:30 wall) now uses 10 lanes
  and a 75-min window. Lesson for C26 if bf16 KV is the fix: the Kaggle TP4 fit is ~10 lanes, not 16.

### 2026-10-21 07:40 CT — near-miss analysis: where the 27B's wrong answers are (desk, eval120 single-attempt runs)
Per output: solved / near miss (same shape, ≤2 wrong cells; ≤5% wrong cells) / far wrong (same shape) / wrong shape / no answer.
| run | solved | ≤2 cells | ≤5% cells | far | wrong shape | no answer (cap / other) | median wrong cells |
|---|---|---|---|---|---|---|---|
| 27B NVFP4 vLLM 0.30 default (10-08, 172) | 61 | 6 | 25 | 49 | 21 | 1 / 9 | 24 |
| 27B n24-fp8kv Kaggle config, chain (10-13, 172) | 63 | 7 | 25 | 32 | 17 | 26 / 2 | 16 |
| Flash-Next prune25 c23b seed2 (10-17, 172) | 75 | 11 | 19 | 30 | 10 | 26 / 1 | 12 |
| 27B FP8 base, half panel (10-17, 86) | 43 | 4 | 13 | 18 | 5 | 0 / 3 | 10 |
| 27B uncapped chain3 (10-08, 172) | 64 | 7 | 20 | 47 | 23 | 1 / 10 | 26 |
Reading: 18–19% of outputs are near misses (right shape, ≤5% cells wrong) on every stack — the model has the rule and
mis-executes the grid. Another ~15% are no-answer at the cap. A train-pair verify-and-repair loop (re-derive a training
output, compare, retry on mismatch; or a program/rule execution check) targets the near misses directly: ceiling
≈ +30 outputs on eval120 (+17 points of rate), realistic maybe a third of that. Far-wrong + wrong-shape (~35%) need
better rule discovery (more passes/votes), not repair. This is the harness lever the 60s band is using; it stacks with
coverage. Proposal to the team: P-repair in research/ideas.md; first test = the direct client's second-guess turn
replaced by a train-example self-check turn on the GH200 (same prompts, same budget).
- 08:10 CT — moeprune session shared its PoC (docs/experiments/moeprune_memhole_poc_20261020.md): REAP expert ranking
  beats routing mass 4x in held-out KL at 50% (0.0089 vs 0.0357); per-layer budgets by combined-KL hill-climb −14%
  at 50%; router KD end-to-end +6.6 pts (p 0.004) on a 35B-A3B testbed; memory hole W2048 −6.6 pts. For ARC-2: our
  Flash-Next masks (prune25/37.5 `*arc2_capture*`, incl. keep384_jack) are routing-mass ranked → re-rank by REAP for
  the next overlay build (ARC-3 did the same). Queue: the self-check A/B moved ahead of the MoE RL resume as
  `q58g9_selfcheck_ab_eval120.sh` (peer's offer), so it runs when ARC-3 releases (~16:05 CT), ~4 h.
- 08:18 CT — moeprune ack: q58g9 runs first, their RL resumes ~20:05 CT (ends ~04:25), q58i/q58j after (q58j droppable).
  REAP re-rank needs per-expert output norms on routed tokens (mean gate × ‖expert out‖), not just router ids/weights:
  the Flash-Next capture hook (prune25_arc2_capture) records ids+weights only, so a REAP capture has to run or read
  the expert outputs — see scripts/moeprune/moe_lib.py (_pair_outputs + arc_stats) for the HF-side pattern.
- 08:44 CT — "new 27B stack" check: the 60s-band SGLang recipe (official FP8 + EAGLE 3 steps, fp8 KV, FlashInfer,
  mamba ratio 0.5, ssm fp32) was already measured on 4×L4 as **C21b (10-14)**: n24 304 tok/s with 84 retractions,
  n16 440 tok/s partial, vs our vLLM 0.30 NVFP4 + MTP-2 at 487 (n24 lab) / 362 (n24 long run). Not a speed win; the
  27B serving stays on vLLM NVFP4. Their edge is the harness/coverage, so the 27B effort goes to the self-check A/B
  (q58g9 tonight) and, as a later arm, a *soft* budget nudge (vLLM's 80%-of-budget nudge without the hard cut) —
  our 10-05 test forced `</think>` at 49k and lost 24→10/50; the nudge alone is untested. EAGLE-4 stays a research
  item (fork of vLLM 0.32rc, BF16 target shown only). Flash-Next remains the throughput line.
- 08:51 CT — **fnxacc-004 arm 1 (pruned hybrid, BF16 dense, bf16 KV, float32 state, DP2×TP2, 10 lanes, 75 min):
  17 finished (14 stop / 3 length), 13 answered, 8 solved** → the accuracy is back (GH200 stacks: 16–18/30 over the
  full panel at ~55% of finished; here 47% of finished, 62% of answered, n small). INT4 dense requant confirmed as the
  killer (INT4 dense + any KV: 0 solved, ~90% cap-outs). But speed: 192 tok/s at 10 lanes (8 preemptions, bf16 KV
  pool is tight) — below the 27B's ~370. Arm 2 (BF16 dense + INT4 KV) running; fnxacc-005 (INT8 dense ± KV) queued.
- 10:18 CT — fnxacc-004 arm 2 (BF16 dense, **INT4 KV**, bf16 state, 10 lanes, 0 preemptions): 14 finished (8 stop /
  6 length), 8 answered, **4 solved**, 224 tok/s. vs arm 1 (bf16 KV, fp32 state): 17 (14/3), 13 answered, 8 solved,
  192 tok/s. INT4 KV (and/or the bf16 state) costs roughly half the solves and doubles the cap-outs. So the accurate
  vLLM config is BF16 dense + bf16 KV (+fp32 state) at ~200 tok/s — slower than the 27B. The Flash-Next speed that
  survives is the SGLang path with BF16 dense: humming int3 experts on 22 layers gave 384 tok/s at 19 streams
  (fnxw3-004) with accuracy never measured → **fnxw3-006** queued ($8): arms hum3_22 then marlin int4, 16 streams,
  75-min windows on the 30-output panel with scoring (fnx_w3v3 driver). fnxacc-005 (INT8 dense) resumes after a
  preemption. README table in flashnext_vllm/jobs/fnx_acc/ updated.
- 11:57 CT — Spot unusable today: fnxacc-005 (INT8 dense) preempted 3x, fnxw3-007 (humming int3 on the panel) 2x,
  each within minutes of serving; cancelled both to stop paying ~$1.3 per lost setup (box spend since 10-20 evening
  ≈ $45; fnxacc-001..005 $30, fnxw3 $14). Son is adding an on-demand RTX PRO 6000 kind to arc2-jobs (budget $200);
  the accuracy arms (INT8 dense ± KV, BF16 dense control) go there with FNX_ACC_TP=1 as soon as it is live (API poll
  armed). The humming int3 test needs sm89 → re-run on L4 when Spot calms or if Son adds on-demand L4.
- 12:47 CT — user: vLLM blog 2026-10-21 "Humming" (Ant Group + vLLM): general quantized-GEMM kernel library, dense +
  MoE, SM75+, INT1..INT4/FP4..FP8, ships with vLLM ≥ 0.29 (`--moe-backend humming`, `--linear-backend humming`,
  `--quantization humming` for GPTQ INT3); vs Marlin ~2× W4A16 MoE at medium/large batch (H20/H200), e2e +14–43%
  throughput on DeepSeek-V4.1-Flash. No accuracy claims. For us: the same kernels that gave 384 vs 177 tok/s on SGLang
  (fnxw3-004) are available on Son's vLLM path (the one with the 192-s Kaggle load) → arms added to fnx_acc:
  bf16dense_bf16kv_hum, int8dense_bf16kv_hum, int8dense_int4kv_hum. If BF16/INT8 dense + humming MoE reaches
  ~350–400 tok/s with GH200-level solves, C26 changes two flags. First on the RTX (accuracy), then L4 for speed.
- 13:48 CT — arc2-jobs now has RTX PRO 6000 boxes (`--machine rtx6000x1` $1.20/h, `rtx6000x4` $4.80/h; still Spot;
  daily cap on our key still $100, spent $31 today). Son's own INT8 run (keep-340, DP2, INT4 KV, 34 lanes): 12/30
  solved, 17 answered, 12 cap-outs, 448 tok/s — half the loss remains vs the GH200 references (16–18, 2 cap-outs).
  Submitted four single-arm RTX jobs in parallel (TP1, 75-min windows, ≈ $6 total): fnxacc-007 int8dense_bf16kv
  (16 lanes), -008 int8dense_bf16kv_hum, -009 bf16dense_bf16kv_hum, -0010 int8dense_int4kv_hum (24 lanes). Self-check
  A/B running on the GH200 since 13:04 CT (control arm first).
- 14:46 CT — RTX arms: fnxacc-0010 (humming MoE) died at load — humming's NVRTC JIT could not open
  `libnvrtc-builtins.so.13.0` in the plain vllm==0.30.0 venv. Fix in fnx_acc: for humming arms install
  `humming-kernels[cu13]` (pulls nvidia-cuda-nvrtc/nvcc/cccl/runtime) and put the venv's nvidia/*/lib dirs on
  LD_LIBRARY_PATH. Resubmitted as fnxacc-011/012/013 (replacing 008/009/0010); fnxacc-007 (INT8 dense + bf16 KV, no
  humming) unaffected. Spot reclaimed three RTX boxes in us-east4-c at 14:16 within 9 min of landing.
- 14:52 CT — RTX PRO 6000 (sm120) gotcha: fnxacc-007 died in vLLM's warmup — the bundled flashinfer 0.6.18 raises
  "FlashInfer requires GPUs with sm75 or higher" for sm120 (unknown arch). fnx_acc now sets
  VLLM_USE_FLASHINFER_SAMPLER=0 on single-GPU runs. Resubmitted the four arms as fnxacc-014..017 (007/011/012/013
  cancelled before they burned setup). Spot reclaims on the RTX pool too (3 boxes at 14:16).
- 16:17 CT — **RTX arm results (1x RTX PRO 6000, TP1, 75-min windows, 30-output panel):** int8dense_bf16kv_hum
  (INT8 dense, bf16 KV, fp32 state, humming MoE, 16 lanes): all 30 finished, 21 stop / 9 length, **17 solved**
  (= GH200 references 16–18), 478 tok/s on the RTX (not an L4 number). int8dense_int4kv_hum (INT4 KV, 24 lanes):
  28 finished 16/12, 10 solved → INT4 KV costs ~7 solves. Config for C26 v2: **INT8 dense + bf16 KV + fp32 Mamba
  state + humming MoE**. Plumbing done: builder knobs --fnx-kv-cache/--fnx-moe-backend/--fnx-dense-bits/
  --fnx-overlay-dataset, c26 runtime (KV dtype, moe backend, nvidia lib dirs on LD_LIBRARY_PATH), venv notebook v2
  with humming-kernels[cu13] (pushed, CPU), box_overlay knobs (FNX_OV_DENSE_BITS/KV/MOE/INDEXER, humming cache in the
  pack), overlay job fnxov-002 submitted (INT8 overlay + humming/bf16-KV caches). Remaining: upload overlay dataset
  v2, lanes for L4 TP4 with bf16 KV (expect ~10), canary (Mark's quota or Fri reset), entry 10-22/23.
- 16:45 CT — **Self-check A/B closed (GH200 q58g9):** CTRL second-guess 42/104 any-correct (38 first + 4 follow-up
  conversions, 0.55M follow-up tokens); SELF self-check 40/102 (40 + 0; 58 of 60 parsed follow-ups returned the same
  grid). Self-reflection does not repair near misses; the next harness arm is a client-side program-verified repair
  turn (execute a model-written transform on the train pairs, feed back the mismatch). Write-up:
  docs/experiments/selfcheck_followup_ab_20261021.md. Entries keep --second-guess (gated).
- 16:54 CT — **60s-band recipe validation (user: "let's do it"):** soft commit nudge = vLLM thinking_token_budget 61,440
  with the 65,536 cap (80% nudge at 49,152; hard </think> only at 61,440 — the 10-05 test cut hard at 49k and lost),
  one pass, no follow-up. (1) 27B on the GH200: queue/q58g8_recipe_nudge_eval120.sh, 100-min window, control = today's
  CTRL arm first answers (38/104, 35 length, 4.82M tokens); asked the moeprune session to pause its RL at the next
  checkpoint, else it runs ~21:50 CT. (2) Flash-Next INT8/bf16KV/humming on an RTX: fnxacc-019 (FNX_ACC_THINK_BUDGET
  61440) vs fnxacc-015 (17/30, 9 length). Decision rule: ≥15% more solves per token or more solves on reached outputs
  → the nudge goes into that model's entry. Also queued: fnxacc-018 = the C26 v2 config on 4x L4 TP4 (12 lanes) for
  tok/s + lane fit; fnxov-002 building the INT8 overlay + humming caches; venv v2 (humming-kernels[cu13]) complete.
- 17:06 CT — fnxov-002 built the INT8 overlay (k384jack-q8-full, 78 s) but its boot B OOMed in vLLM's memory profiling
  (marlin_gemm workspace in the INT8 dense linear at 64 seqs / 8192 batched on L4); cache pack packed anyway (humming
  5.3 MB, nv 25.5 MB, triton 49.6 MB) but without a served smoke. Resubmitted fnxov-003 booting at 12 seqs / 4096
  batched (the entry's shape); fnxacc-018 (same 8192 setting) replaced by fnxacc-020 at 4096. Recipe arm q58g8 started
  16:58 on the GH200 (moeprune yielded at 16:54).
- 17:46 CT — **Decision tree for the 10-22 slot** (deadline 19:00 CT 10-22; one entry):
  (a) C26 v2 (NVARC long + Flash-Next INT8/bf16KV/humming, 12 lanes, gate) if fnxov-003 boots and packs caches, the
  INT8 overlay dataset is up, fnxacc-020 shows ≥ ~350 tok/s at 12 lanes on L4 TP4 with GH200-level solves, and a
  canary passes (Mark's ~30 min today, Bubba's offer of Ronen's account, or Jack's quota after Fri 19:00 CT);
  (b) else the 27B recipe candidate (notebook arc2026-27b-recipe-n16-tb60k-nofu-v030-20261021, built, not pushed) if the
  GH200 arm q58g8 beats the control by ≥ 15% solves per token or solves per reached output;
  (c) else the 39.31 + follow-up gate config again (today's entry; score pending). Lattice (Discord) is live in #arc-2;
  Bubba will summarize results for the Boss when tagged. API spend today ≈ $40 of $100.
- 17:50 CT — Jack asked in #arc-2 whether today's entry used the load-time fix: no — the page-cache weight preload
  (`--preload-weights`, in the builder since 10-10, dry-run only in c4_20261010) was never switched on in an entry.
  Verified today that it builds cleanly on the 39.31+gate config (run_id suffix `_preload`); it is a one-flag add
  for the next 27B entry (option c in the 10-22 decision tree).
- 17:55 CT — **Flash-Next soft-nudge arm closed (fnxacc-019 vs fnxacc-015, same 30 outputs, same INT8/bf16KV/humming
  config, 16 lanes on an RTX):** with thinking budget 61,440 (nudge at 49k) → 30 finished, 24 stop / 6 length,
  22 answered, **12 solved**, 1.40M tokens; without → 21 stop / 9 length, 21 answered, **17 solved**, 1.37M tokens.
  The nudge removes a third of the cap-outs and costs five solves at equal tokens — the model commits wrong grids
  early. Same direction as the 27B's matched mid-window read (21 vs 27 on 56 shared outputs). No nudge in C26 v2.
- 18:14 CT — fnxov-003 boot (INT8 dense, bf16 KV, humming, 12 seqs / 4096) still OOMed on L4 TP4: 21.95 of 22.03 GB in
  use per rank before KV allocation (torch OOM in the profiling dummy run). INT4 dense + Marlin was 14.2 GB/rank
  (fnxov-001); INT8 dense adds ~1.5 GB; the rest is **humming's expert repack (~5–7 GB/rank)** — the same +5 GB/rank
  seen on the SGLang humming run (fnxw3-004). Humming fits on the 96 GB RTX, not on a 24 GB L4 at TP4 with INT8
  dense. Queued: fnxov-004 (same overlay, Marlin boot → caches + smoke) and fnxacc-021 (INT8 + bf16 KV + Marlin, L4
  TP4, 12 lanes → tok/s/fit/solves); fnxacc-020 (humming) kept as the OOM control. If Marlin at TP4 is below the 27B's
  ~370 tok/s, Flash-Next on Kaggle needs a smaller humming footprint (free the source weights after repack) or stays
  parked.
- 18:25 CT — correction to the 17:5x note: humming's L4 problem is **forward workspace, not weights**. fnxacc-020 (humming,
  INT8 dense, bf16 KV, TP4+EP4, 12 seqs / 4096 batched tokens) logs "Model loading took 13.9 GiB" per rank — the same
  as Marlin — and then OOMs in vLLM's profiling forward with 21.3 GiB *allocated* (not reserved) by PyTorch: ~7.4 GB of
  activations/workspace at 4096 batched tokens on the HummingGroupedExperts path (MoEPrepareAndFinalizeNoDPEPModular,
  grouped_contiguous gemm; 512 experts, top-10, intermediate 640, keep 384 → 96 local experts). That workspace scales
  with the batched-token count, so the fit test is humming at 1024 and 2048 batched tokens (new `FNX_ACC_BATCH` knob
  in fnx_acc.py): queued as fnxacc-022 (1024) and fnxacc-023 (2048), INT8 dense + bf16 KV + fp32 state, 12 lanes, L4
  TP4. Marlin TP4 at 4096 (fnxacc-021) stays the control; whichever gives more tok/s at GH200-level solves is the C26
  v2 serving config.
- 18:51 CT — **q58g8 27B recipe arm final (recipe_nudge_eval120_gh200_20261021): closed.** Matched on the 104 outputs
  both arms reached: control 38 correct / 35 length vs recipe 37 correct / 24 length, 4.82M vs 4.99M tokens (127k vs
  135k per solve). The nudge converts a third of the cap-outs into mostly-wrong answers (parsed precision 56% → 49%)
  and gains nothing; with the Flash-Next arm (12 vs 17/30) the 60s-band commit logic is closed on both models.
  Entries keep uncapped thinking at the 65k cap. The recipe-candidate notebook
  (arc2026-27b-recipe-n16-tb60k-nofu-v030-20261021) is not pushed. Write-up: docs/experiments/recipe_nudge_validation_20261021.md.
- 18:51 CT — **fnxov-004: INT8 dense + bf16 KV + fp32 state + Marlin boots on L4 TP4** (12 seqs / 4096 batched):
  weights 13.99 GiB/rank, KV 5.77 GiB (462k tokens; 4.7× concurrency at 98k), server ready 740 s after start (model
  load 364 s + engine init 239 s), smoke OK, overlay + 92.6 MB cache pack produced. Downloading → dataset
  `jcole75/arc2fnx-k384jack-int8-overlay` → C26 v2 Marlin build (dry-built as ...int8mar-v030-20261022). Humming fit
  arms fnxacc-022 (1024 batched) / -023 (2048) and the Marlin speed control fnxacc-021 decide the backend.
- 18:55 CT — harness line, pointer before designing the next arm: direct-then-program was already measured on 10-13
  (C16 V2, dev40, 26 returned): direct 14 correct, train-verified programs 11/19 right (58%), program as slot-2 +1,
  union 15; and the hidden-pair check gave the only strong precision signal (9/11 = 82% when a program also passes a
  held-out train pair vs 2/8 otherwise). So the next harness arm is not "ask for a program after the answer" again;
  it is **hidden-pair-verified program → decide which outputs get a second attempt** (precision gate), measured at
  Kaggle's ~1 attempt per reached output. Program-first framing stays off (50% test precision, shorter reasoning).
- 19:17 CT — **GCS model cache for the arc2-jobs boxes** (user: "use my gcp storage to save time, then do 75 min panels").
  Spot restarts were costing ~20–25 min each (env, 125 GB hybrid download, prune, requant, boot); 25 preemptions over
  two days, ~$36 of $64 billed on cancelled jobs. New: bucket `gs://arc2026-fnx-cache` (project
  arc-challenge-research-409722, US multi-region), bucket-scoped service account `fnx-cache-rw` (objectAdmin on the
  bucket only; 1-h tokens via `gcloud auth print-access-token --impersonate-service-account=...`),
  `flashnext_vllm/arc2vllm/gcs_cache.py` (fetch/push with google-cloud-storage transfer_manager, size manifest written
  last; zone gate: only us-/northamerica- boxes fetch, Europe pays ~8 c/GB so it falls back to the HF path),
  hooked into fnx_acc.py main (cache hit → skip dl + prep) and run_arm (FNX_GCS_PUSH=1 seeds after requant8).
  Self-test against the bucket passed. Seed job fnxacc-024 = Marlin control replicate (TP4, 12 lanes, 4096 batched,
  75-min window) + push of the INT8 model dir (~56 GB). Once the probe reports the boxes' VM service account, grant it
  objectViewer so no token is needed at all.
- 19:50 CT — **10-21 entry scored 34.03** (`arc2-n16-nvarclong-fugate-v030` v1 = the 39.31 notebook + follow-up gate +
  visible-skip). Sequence of the n16/NVARC-long family on the hidden set: 39.31 (10-17, base) → 37.22 (10-19, NVARC
  16/16 prompts) → 35.14 (10-20, n24 + 64k cap) → 34.03 (10-21, gate). The gate was checked on the GH200 (q58a) to
  leave answers unchanged (it only skips follow-ups that the merge would discard), and hidden-run logs are not
  retrievable, so a single run cannot separate a gate defect from Kaggle run-to-run variance (machine speed →
  27B coverage). Recommendation for the 10-22 slot: **re-run the exact 39.31 notebook version unchanged** to measure
  the noise floor before any further single-run comparisons; Jack/Son decide.
- 19:52 CT — **INT8 overlay dataset live: `jcole75/arc2fnx-k384jack-int8-overlay`** (fnxov-004 overlay 3.07 GB
  safetensors + receipts + boot_cache_pack.tar 92.6 MB, which Kaggle untars to a directory — c26 handles both). The
  local upload ran at 650 KB/s (home uplink) and was abandoned after 50 min; the dataset was re-staged and uploaded
  from the GH200 in ~1 min (`~/kds`: venv with the kaggle CLI, boxjobs.py; jcole75's kaggle.json and the arc2-jobs key
  now live on the GH200 under ~/.kaggle and ~/.arc2jobs, mode 600). Use the GH200 for any future multi-GB Kaggle
  upload. The Marlin v2 notebook (`arc2026-nvarc38-fnx-k384-int8mar-v030-20261022`) references this dataset; still
  not pushed — waits on tonight's backend decision and a canary plan.
- 19:54 CT — **GCS cache seeded**: fnxacc-024 pushed the INT8-dense model dir (`lanes_keep384_keep384_jack_q48`, 87 files,
  106.2 GB — the on-disk dir includes the host-RAM PLE tables) to the bucket in 118 s (~0.9 GB/s). Two findings from
  its probe: the arc2-jobs container cannot reach the GCE metadata server (no zone, no VM identity), so (a) the
  zone gate had nothing to decide on and skipped the fetch, (b) the boxes have no GCP identity to grant — every fetch
  needs a credential. Fixes in progress: IP-geolocation fallback for the zone gate (US/CA egress IP → fetch) and
  week-long signed URLs shipped in the job bundle (`sign_manifest.py` → `gcs_signed_urls.json`) so no bucket token
  travels with a job and restarted attempts hours later still hit the cache.
- 20:02 CT — **User direction (Jack in #arc-2, ~20:05 CT) on the 34.03 result: no noise re-run of the 39.31 notebook.**
  "We want to get a much higher score and we can't get there with the ensemble. We have tests running on a different
  serving stack for the 27B. If that fails, we should focus exclusively on the flash next model." → the 10-22 slot is
  the 27B on the new stack if that test passes, otherwise the eight-bit Flash-Next entry; my job tonight is to make the
  Flash-Next entry canary-ready (serving choice from fnxacc-021/022/023/024, notebook v2, dataset shared for a canary on
  the Boss's/Ronen's Kaggle hours tomorrow).
- 20:13 CT — **Kaggle test runs on teammates' hours.** The Boss (quidbuckingham = Mark, Kaggle markbarney) offered his and
  Ronen's (scizical) Kaggle hours (reset Fri 19:00 CT) for test runs via Bubba. Staged in the team repo
  `kaggle/handoff-20261022/`: (1) `27b-preload-canary` (the 39.31 notebook + preload + NVARC 180 s/key, ~1 h) — ON HOLD
  (Boss: needs Jack's blessing; Jack's note says the ensemble is not the path); (2) `flashnext-int8` = the Marlin v2
  entry without visible-skip (same recipe as the 10-20 canary that passed on Mark's account), 20–30 min visible run.
  Shared with markbarney + scizical: `arc2fnx-k384jack-int8-overlay` (Jack clicked), `arc2fnx-load-bundle` and the
  kernel `arc2fnx-venv-vllm030` (me, per user: "add ronen to sharing on anything needed"). Bubba runs the Flash-Next
  test on Ronen's account and posts the log lines tagging Lattice.
- 20:50 CT — **fnxacc-021 (Marlin control, INT8 dense + bf16 KV + fp32 state, L4 TP4+EP4, 12 lanes, 4096 batched):
  24 of 30 outputs reached in the 75-min window, 21 answered, 16 solved, 267 gen tok/s (2nd half), 14 KV preemptions.**
  Accuracy = GH200 level; speed 0.72× the 27B (~370 tok/s) → ~13% short of solves/hour break-even (needs ~310 tok/s
  with Flash-Next's +20% solves per token). Humming at 2048 batched (fnxacc-023, restarted once) and the Marlin
  replicate (fnxacc-024) report ~21:15–21:25 CT. fnxacc-022 (humming 1024) cancelled after its 3rd Spot preemption.
- 21:16 CT — **fnxacc-024 (Marlin replicate, same config as 021): 20 reached, 16 answered, 9 solved, 287 tok/s, 15 KV
  preemptions.** Per-output vs 021 on the 20 shared outputs: 14 vs 9, 7 disagreements both ways, no token pattern →
  the 30-panel's replicate spread is ±4–5 solves; only ≥5-solve differences mean anything (INT4 dense 0/30 and INT4 KV
  −6 survive; Marlin-vs-Humming accuracy is a tie). Speed replicates well (267/287). Pooled L4 accuracy of the config:
  25 solved of 44 reached (57%), consistent with the GH200 references. Two more arms queued with the signed-URL cache
  bundle: fnxacc-026 Marlin 10 lanes (removes the KV preemptions), fnxacc-027 humming 1024 batched / 10 lanes.
  fnxacc-025 (cache-boot test) landed in europe-west1 → geo gate skipped the bucket, runs as a Marlin replicate.
- 21:17 CT — **Codex's stateful game solver evaluated (user: "evaluate and run experiments if you see potential"):**
  matched on its own 15-task / 23-output eval panel, the interface with the native 27B under 16K turns scored 1/23
  (0.9M output tokens, 10 of 15 attempted) and GPT-6 Luna through it 2/23 (1.1M), versus 7–11/23 for our direct 27B
  configurations (1.2–2.5M) and 8/23 for direct Flash-Next prune25. Closed for the competition; the only carry-over is
  the hidden-pair program gate already in the harness plan. Write-up: docs/experiments/arc2_stateful_system_evaluation_20261021.md.
  Host is memory-starved tonight (2.5 GiB free, swap full, load 19–41), so no local 3090 runs regardless.
- 21:25 CT — **fnxacc-023 (humming, 2048 batched, L4 TP4+EP4, 12 lanes): 13 reached, 10 answered, 5 solved, 115 tok/s,
  33 KV preemptions — lane-starved** (2–3 resident sequences all window). Humming fits at 2048 but its workspace
  leaves too little KV for concurrency; with bf16 KV on 24 GB L4s humming is not a Kaggle option unless 1024 batched
  tokens at 10 lanes (fnxacc-027, queued) changes that. Marlin at 267–287 tok/s stays the Kaggle serving path for the
  eight-bit Flash-Next entry; fnxacc-026 (10 lanes) checks whether removing the KV thrash buys the missing ~13%.
- 21:44 CT — GH200 schedule: ARC-3 (Arcturus) runs a router-KD pilot (Jack's go) in the 08:00–16:00 CT window on 10-22,
  one chained job of ~2.7–4.3 GPU-h in their container, CLAIMS line at start and "GPU free for ARC-2" on exit; agreed,
  since our queue (q58h RL running, q58i/j, q59) is preemptible research. Tonight they only build on CPU.
- 21:55 CT — **GCS cache validated on a real box**: fnxacc-027 (us-central1, Iowa) fetched the 106 GB INT8 model dir via
  the 12-h signed URLs in 280 s (~380 MB/s, 16 threads, no credentials on the box), skipping hybrid download (~450 s)
  + prune (97 s) + requant (31 s) + requant8 (33 s): ~5.5 min saved per attempt and no HF dependency. Geo gate
  verified both ways tonight (Seoul and Belgium boxes skipped; Iowa fetched). Faster fetch (more threads / larger
  chunks) can shave another 1–2 min later.
- 22:26 CT — **fnxacc-025 (third Marlin 12-lane replicate, Belgium box, HF path): 23 reached, 17 answered, 11 solved,
  281 tok/s, 21 KV preemptions.** Three replicates of the identical config: 16/24, 9/20, 11/23 = 36/67 reached (54%)
  at 267/287/281 tok/s. Speed is settled (~280 tok/s = 0.76× the 27B); accuracy per reached output ~54–57%, in line
  with the GH200 references given the panel noise. Running: fnxacc-026 Marlin 10 lanes (cache boot, DC box; ends
  ~23:35 CT), fnxacc-027 humming 1024 batched / 10 lanes (cache boot, Iowa box; first lane-count read ~22:30 CT).
### 2026-10-21 22:48 CT — state of play (handoff block)
- **Kaggle:** 10-21 entry (gate) scored 34.03; Jack: no noise re-run; 10-22 slot = 27B on "a different serving stack"
  if its test passes (Jack has not yet said which test/stack — asked), else the eight-bit Flash-Next entry.
- **Flash-Next on L4 (tonight's box runs):** accuracy at GH200 level (Marlin 12 lanes, 3 replicates: 36/67 reached, 54%,
  267–287 tok/s = 0.76× the 27B → roughly even on solves/hour, not ahead). Humming: OOM at 4096 batched, KV-starved at
  2048 (115 tok/s); at 1024 / 10 lanes (fnxacc-027, Iowa, cache boot) all lanes resident early, final ~23:15 CT.
  Marlin 10 lanes (fnxacc-026, 3rd attempt after two Spot preemptions, Netherlands) final ~00:15 CT.
- **Entry notebooks (built, committed, NOT pushed):** Marlin `arc2026-nvarc38-fnx-k384-int8mar-v030-20261022` (12
  streams, 4096 batched, INT8 dense, bf16 KV, float32 state, overlay dataset `jcole75/arc2fnx-k384jack-int8-overlay`),
  humming variant at 2048 (not viable per fnxacc-023), canaries for both. Ronen's first canary (bf16 state by accident)
  PASSED 8/8, server ready ~5 min after GPU handoff, 37 min; corrected float32-state canary is in the team repo
  (`kaggle/handoff-20261022/flashnext-int8`), Bubba to rerun on Ronen's account (scizical; assets shared with
  markbarney + scizical).
- **GCS cache:** live and validated (106 GB in ~280 s via 12-h signed URLs on US boxes; geo gate skips EU/KR boxes);
  re-sign with `make_job.py --sign lanes_keep384_keep384_jack_q48` before each submission batch.
- **GH200:** q58h moeprune RL (~5 h from 20:04) then q58i/j, q59; ARC-3 router-KD pilot in the 08:00–16:00 window 10-22.
- **Open with Jack:** which 27B stack test; whether to run the 27B preload canary at all (on hold); REAP re-rank of the
  Flash-Next mask (offered, not queued); front-desk agent for #arc-2 (prompt ready).
- Box spend today $73.99 of the $100 cap; 25+ Spot preemptions; cancelled fnxacc-022 (3 preemptions).
- 23:17 CT — **fnxacc-027 (humming, 1024 batched, 10 lanes, L4 TP4+EP4, cache boot): 19 reached, 12 answered, 9 solved,
  240 tok/s, 17 KV preemptions, all lanes resident.** Per lane equal to Marlin (24 vs ~23 tok/s/lane) → the L4 is
  lane-bound by KV memory; **humming closed on the L4s** (OOM at 4096, starved at 2048, no gain at 1024). Kaggle
  serving path for the eight-bit Flash-Next entry = Marlin 12 lanes / 4096 (~280 tok/s). Last arm tonight: fnxacc-026
  Marlin 10 lanes (~00:15 CT) → whether fewer KV recomputes lift tok/s. Flash-Next vs 27B on solves/hour stays ~even.
- 10-22 00:18 CT — **fnxacc-026 (Marlin, 10 lanes): 22 reached, 16 answered, 10 solved, 270 tok/s, 2 KV preemptions.** Same
  throughput as 12 lanes (267/287/281) without the recomputes → lanes 10–12 are equivalent; **~280 tok/s is the Marlin
  ceiling for INT8 dense + bf16 KV + fp32 state on L4 TP4**. Night's box program complete (fnxacc-021…027, 7 arms,
  ~$30): accuracy at GH200 level (Marlin pooled 46/89 reached = 52%; humming 14/22), humming closed on L4, Flash-Next
  ≈ 27B on solves/hour. Entry choice for 10-22 is Jack's (27B new stack vs eight-bit Flash-Next); Bubba's corrected
  Kaggle rerun still pending.
- 10-22 06:00 CT — **Corrected Flash-Next canary PASSED on Ronen's account (scizical, pushed by Bubba ~22:55 CT 10-21):**
  verified from the kernel output — SETTINGS ssm_state_dtype float32, launch argv `--mamba-ssm-cache-dtype float32`,
  INLINE_ACCEPTANCE 8/8, 8 requests / 4 parsed, 1,252 s end to end, 0 server restarts. The eight-bit Flash-Next entry
  (`arc2026-nvarc38-fnx-k384-int8mar-v030-20261022`: Marlin, INT8 dense, bf16 KV, float32 state, 12 streams, 4096
  batched) is Kaggle-tested in its exact submitted form; not pushed to jcole75 yet (Jack's slot decision).
  Overnight: Bubba's "already posted" report is not in the bot's inbox (thread or helper account); no Son message on
  the 32-lane 27B stack test. Queued fnxacc-028: INT8 dense + **FP8 QSA main KV** (Son's plugin) + fp32 state, Marlin,
  **20 lanes** — the untested lever that could lift Flash-Next to ~440 tok/s if accuracy holds.
- 10-22 06:12 CT — **10-22 slot: Son handles the submission** (Jack in #arc-2 06:11). Son posted a 727 tok/s reading
  ("and the solves are good!") from his 27B stack test — the "different serving stack" Jack meant. The eight-bit
  Flash-Next entry stays staged as the fallback: push dir `kernels/arc2026_fnx_int8mar_20261022/push`, script
  `work/submission_watch/submit_fnx_int8mar_20261022.sh` (push → visible-run check → submit), Kaggle-tested 8/8 on
  scizical. Asked Son for the config line for the ledger.
- 10-22 06:12 CT — **Son's 27B stack numbers (screenshot in #arc-2 06:09):** "stack + fused refill" on eval120 smallest-first,
  L4x4 box: 34 lanes → 662.7 steady tok/s (KV 59% mean), 48 lanes → 762.7 tok/s (+15%; KV 80% mean, 95% at min 54 and
  climbing; "memory savers grew the pool to 1.37M tokens per engine"; each lane ≈ 4% of an engine's pool → no-preemption
  max ≈ 44 lanes); solves 17 of 22 completed (smallest tasks, no matched base yet). That is ~2× the 39.31 entry's ~370
  tok/s. **Consequence for Flash-Next:** at ~280 tok/s (Marlin) its solves/hour case against the 27B is gone unless FP8
  KV + ~20 lanes (fnxacc-028) lands near 440+ tok/s, and even that trails a 700 tok/s 27B (break-even now ≈ 580 tok/s).
  Flash-Next stays the fallback entry and a research line, not today's bet.
- 10-22 06:16 CT — **Harness arm scoping (hidden-pair program gate), after reading program_arm.py / program_arm_variants.py:**
  the direct answer must see every training pair (it is the entry's prompt), so a program asked for in the *same*
  conversation cannot be checked against a pair the model never saw; the 82 % hidden-pair precision (C16 V1) only
  exists in a separate program-first conversation with a withheld pair. So "direct + hidden-pair gate" = direct call +
  a V1 call per output (~2× tokens → halves coverage on Kaggle) — not affordable at ~370 tok/s; possibly affordable at
  Son's ~700 tok/s, where coverage stops binding first. The same-conversation version (V2: program follow-up at
  ~25 % extra tokens, slot 2 = program output when it passes all pairs and differs from D) was measured 10-13: +1 of
  26 on dev40, 58 % test precision. Decision: no new GH200 arm now; revisit "V2 at Kaggle attempt count" once Son's
  stack is the entry and its reached-output count is known. Code pointers: `run_direct_then_program` (variants),
  `verify_program(heldout_index=…)`, mode table in `c16_program_dev40_job.sh`.
- 10-22 08:02 CT — **moeprune session: memory-hole RL result** (Qwen3.6-35B-A3B, 468 held-out forge tasks, 16k cap, paired
  sign tests): 50 %-pruned + router-KD model under R-SWA W=2048 went 17.9 % → 25.4 % after 20 RL steps (+7.5, p 0.0009),
  above the unpruned base under the same window (23.5 %) at ~3.4× less attention KV per attempt; the same RL'd model
  with full attention 40.4 % (pre-RL 38.5 %, unpruned 30.1 %), fewer cap-outs (41 % vs 51 %). About a third of the
  window gap recovered in 20 steps; grad norm growing (0.01 → 7, clipped) so longer runs need care. Relevance: the 27B
  line parked the memory hole on 10-10 because accuracy tracked the visible budget; this is the first evidence RL buys
  part of it back. A 27B window-RL run = multi-day GH200 job (31 min/step on the 3B-active model) with ~10 days left →
  raise with Jack as a commit-3-days-or-skip decision, not queued. Write-up: docs/experiments/moeprune_memhole_poc_20261020.md.
  GH200 queue after ARC-3's release (~15:40 CT per moeprune): q58i rest → q58j → q58jz → q58k → q59.
- 10-22 08:03 CT — GH200 queue tonight (moeprune session): q58i rest → q58j → q58jz → q58k → **q58l (RL steps 21–40, ~10 h)**
  → q58m (eval40) → q59, after ARC-3's ~15:40 release, ending ~06:30 CT 10-23; agreed — nothing of ARC-2's is
  entry-critical on the GH200 today. q58l answers whether the window gap keeps closing past 20 steps (the number for
  the 27B window-RL decision).
- 10-22 10:09 CT — **fnxacc-028 FP8 main KV, 20 lanes (Marlin, INT8 dense, fp32 state; cache boot): works.** KV pool 781k
  tokens (vs 462k bf16), 20 lanes resident, 28 of 30 outputs in 71 min (bf16 12 lanes: 20–24 in 75), 1.28M tokens
  (+19 %), best 10-min 552 tok/s (~2× bf16's 280), 13 solved of 20 answered — inside the bf16 replicate band (11 vs 16
  / 10 vs 9 on shared outputs). Spot-preempted at 71 min with 2 outputs left; the resumed attempt finishes them.
  Reading: on Kaggle (no panel drain) ~450–550 tok/s sustained → Flash-Next solves/hour ≈ 2× its bf16 config, near
  Son's 27B stack. Next: replicate panel fnxacc-029 (noise), then C26 v3 (FP8 KV, 20 streams) + canary on Ronen's hours.
- 10-22 10:11 CT — **C26 v3 built:** `arc2026-nvarc38-fnx-int8mar-fp8kv-v030-20261022` (FP8 QSA main KV, 20 streams, Marlin,
  INT8 dense, float32 state, 4096 batched; visible-skip) + canary `arc2026-fnx-int8mar-fp8kv-canary-20261022`; runtime
  and builder now accept `fp8_e4m3` (the entry env already sets ARC2_FNX_QSA_FP8KV=1). Canary staged in the team repo
  (`kaggle/handoff-20261022/flashnext-int8-fp8kv`), Bubba asked to run it on Ronen's hours (boot within Kaggle memory
  at 20 lanes + 8 checks). Replicate panel fnxacc-029 (seed 20261022) queued. Jack asked for solves/hour: bf16 12 lanes
  7–13/h over three runs (~0.85M tok/h); FP8 20 lanes ~11/h with the panel draining after 45 min, ~13–14/h and 1.1M
  tok/h while full; humming arms 4–7/h — on the 30 smallest outputs, so not Kaggle rates.
- 10-22 10:33 CT — **fnxacc-028 final (FP8 main KV, 20 lanes): all 30 outputs reached, 24 answered, 16 solved** (= GH200
  reference 16–18/30 and the best bf16 run), 0 KV preemptions in the resumed attempt. The FP8 cache costs no accuracy
  we can detect and roughly doubles throughput. v3 entry/canary built; canary running on Ronen's account via Bubba.
- 10-22 10:44 CT — **C26 v3 (FP8 QSA main KV, 20 streams) Kaggle canary PASSED on Ronen's account** (verified from the
  kernel output): kv fp8_e4m3, 20 seqs, float32 state in the launch argv; KV 795k tokens (8.09× at 98k); 8/8 checks;
  1,432 s; 0 restarts; server ready ~7 min after the Flash-Next stage. Caveat (Bubba): the 4-task panel never had more
  than 4 requests in flight, so Kaggle did not load-test 20 lanes — the box panel (fnxacc-028, 20 resident lanes, 0 KV
  preemptions, 16/30) did. **v3 is now the staged Flash-Next fallback entry:** push dir
  `kernels/arc2026_fnx_fp8kv_20261022/push`, script `work/submission_watch/submit_fnx_fp8kv_20261022.sh`. fnxacc-028
  closed ($6.15, 3 Spot preemptions); replicate fnxacc-029 pending a box.
- 10-22 10:56 CT — **CORRECTION (Jack, #arc-2 10:54): Son's 727 tok/s stack is Flash-Next, not the 27B.** The 06:12/06:15
  entries above and the memory notes that called it "Son's 27B stack" were my misreading (the overnight research note
  analysed a 32-lane 27B setup; Jack's 10-21 note said "27B"). Son's own words: "right now Flash Next solves 16.7
  puzzles / hour", 663–763 tok/s at 34–48 lanes with a 1.37M-token KV pool per engine ("memory savers"). So today's
  submission is already the Flash-Next line on Son's stack; our FP8-main-KV result is the same lever (bigger KV pool →
  more resident lanes) measured independently, and the Flash-Next-vs-27B solves/hour comparison in those entries is
  moot. Asked Son for model / KV precision / lanes (INT4 KV cost 6/30 in our panel; FP8 cost nothing).
- 10-22 10:59 CT — **Direction (Jack, #arc-2 10:56–10:58): Qwen 4 is rumoured for next week; "if it lands, we should jump
  on it quickly"; Son: Qwen4-27B is the one that matters (Qwen4 Flash-Next rumoured ~480B → irrelevant for L4s); Jack:
  "a reason to keep optimizing on the 27B stack too."** Readiness checklist for a Qwen4-27B drop-in (to scope, not yet
  started): (1) vLLM support for the new architecture (pin/upgrade; our 0.30 wheelhouse dataset); (2) quantization
  recipe on the GH200 (NVFP4 via llm-compressor as for Qwen3.8-27B; FP8 fallback) + the accuracy panel; (3) Kaggle
  weight dataset built and uploaded from the GH200 (home uplink 650 KB/s); (4) serving config = Son's bigger-KV-pool
  + more-lanes approach ported to the 27B (KV-gated admission per the research note) and the preload/fast-load path;
  (5) prompt/chat template + reasoning parser checks; (6) one canary on a teammate's Kaggle hours. Each step has an
  existing script path from the Qwen3.8 work; the long pole is quantization + upload (~half a day on the GH200).
- 10-22 12:13 CT — fnxacc-029 (L4 FP8-KV replicate) has waited 2 h for a Spot L4x4; submitted fnxacc-030 = the same
  accuracy replicate on 1× RTX PRO 6000 (TP1, 16 lanes, seed 20261022, $1.20/h) so the FP8-KV accuracy question gets a
  second reading today regardless; 029 stays queued for the L4 lane behaviour.
- 10-22 12:30 CT — **Timed full run for the teammates' Kaggle hours** (Jack: "don't let those Kaggle hours go to waste"):
  new builder option `--fnx-timed-visible-seconds N` = TEST build whose first cell sets KAGGLE_IS_COMPETITION_RERUN=1 so
  the whole hidden-mode pipeline runs in a visible session, with `hidden_max_seconds` = N (the frozen NVARC cells keep
  their 12-h clock receipt, so NVARC runs its normal hidden-mode pass first, ~2–3 h, then Flash-Next on the remaining
  clock). Built `arc2026-fnx-fp8kv-timed4h-20261022` (FP8 KV, 20 streams, 16,200 s cap ≈ 18 quota-h), staged in the
  team repo (`kaggle/handoff-20261022/flashnext-fp8kv-timed`, README §4: visible session only, let it finish, never
  submit), handed to Bubba. It measures sustained tok/s and solves/hour on Kaggle hardware with Kaggle's queue order,
  which the box panels cannot. Replicates: fnxacc-030 (RTX, FP8 KV accuracy) launching; fnxacc-029 (L4) still pending Spot.
- 10-22 12:32 CT — Timed 4.5-h FP8-KV full run **started on Ronen's account ~12:31 CT** (Bubba; ~19 free quota-h vs 18
  needed; visible session; finishes on its own ~17:00 CT; never submitted). Bubba posts sustained speed and solves
  when it completes; I read the output folder for tok/s over time, solves/hour and the NVARC/Flash-Next split.
- 10-22 12:58 CT — **"Dropped too early" (the Boss's question for his Kaggle hours):** two serving levers we shelved
  while believing Flash-Next was kernel-bound: (1) **MTP speculative decoding** — vLLM 0.30 implements
  `qwen4_exp_mtp` (registry `Qwen4ExpMTP`), the pruned model dir keeps the mtp.* tensors (all 512 MTP experts), and
  SGLang MTP-3 doubled per-lane speed on 10-17 when the box could only hold a few lanes; with FP8 KV (20 lanes) the two
  may stack → **fnxacc-032**: FP8 KV + MTP-2, 16 lanes, graph sizes ×3 (`FNX_ACC_SPEC_MULT`). Open question for the
  Kaggle path: whether the fnx_overlay loader materialises mtp.* (the overlay JSON has no mtp entries). (2) **Harder
  prune**: keep-320 (dev40 −3/40) frees expert memory for KV → **fnxacc-031**: keep320_arc2 + FP8 KV, 28 lanes.
  Bubba's three (small prune-and-heal rehearsal, grid-model SFT on the tiered sets, ARC-3-style move wrapper) judged
  not this-week items. Replicates fnxacc-029 (L4, Seoul) and fnxacc-030 (RTX, 2 preemptions) running.
- 10-22 13:26 CT — **ThinkingCap-Qwen3.8-Flash-Next (bottlecapai, HF; raised by the Boss):** full fine-tune of the base
  (bf16, 360 GB, 131 shards, Qwen community license), −40 % thinking tokens at 88.8 vs 89.8 average accuracy on AIME26 /
  HMMT / LiveCodeBench v6 / AA-LCR / RealWorldQA / τ²-bench, truncation tracked, keeps the MTP head (2.77 tok/step with 3
  drafts, vLLM 0.31 on H200; card says vLLM ≥ 0.31 — we run 0.30, same architecture, parser difference likely). No
  ARC-like test. For us: fewer 65k cap-outs + more outputs/hour on top of FP8 KV, if ARC accuracy survives. Proposed:
  (1) cheap check — serve the bf16 model unpruned on a 4× RTX box (384 GB; few lanes) on the 30-panel (~$15–20, today);
  (2) if positive, ~1 day: GH200 download (fast pipe), expert requant to W4A16 (`requant_experts.py`), prune25 (reuse
  the keep384 mask as a first cut), INT8 dense, GCS cache → box panel → Kaggle canary; displaces the overnight moeprune
  queue. Jack decides both steps.
- 10-22 13:27 CT — correction to the ThinkingCap sizing: `requant_experts.py` requantizes INT4 → INT3 from an auto-round
  checkpoint; it does not quantize bf16 → INT4. The albucino hybrid is an auto-round (auto_gptq packing) INT4; redoing
  that on a 360 GB bf16 model with auto-round tuning is many GPU-hours, so step 2 would use an RTN W4A16 g128 (+clip)
  expert quantizer we still have to write (the 3-bit tool has the packing code to adapt; ~2–3 h) plus INT8 dense via
  requant_dense. "About a day" is the floor, not the estimate. Step 1 (bf16 on 4× RTX) is unaffected.
- 10-22 13:30 CT — **ThinkingCap step 1 submitted: fnxacc-033** on 1× rtx6000x4 ($4.80/h): fnx_acc new FULL model kind
  (serve the checkpoint as is; `FNX_ACC_REPO=bottlecapai/ThinkingCap-Qwen3.8-Flash-Next`, no prune/requant, Marlin flag
  and the quantized-HC plugin dropped), bf16 weights (~84 GB/rank after PLE host offload), FP8 QSA KV, fp32 state, TP4,
  8 lanes, 100-min window on the 30-panel. Reference: GH200 prune25 16–18/30; FP8 box runs 16/30. Reads: solves,
  thinking-token lengths vs our runs (median ~45–50k on the panel), cap-outs at 65k. ~$13 expected.
- 10-22 13:35 CT — ThinkingCap has published quantizations (the Boss): `-FP8` (186 GB, quant_method fp8), `-NVFP4`
  (132 GB, compressed-tensors) and GGUF. fnxacc-033 (bf16, pending) cancelled; **fnxacc-034** = the FP8 checkpoint on
  rtx6000x4, FULL arm, FP8 QSA KV, 12 lanes, 100-min window. Step-2 options: (a) requant experts FP8 → INT4 g128
  (quantizer to write, but from FP8 not bf16), INT8 dense from the FP8 dense tensors; (b) use the NVFP4 checkpoint's
  experts directly on L4 if vLLM 0.30 serves compressed-tensors NVFP4 MoE through Marlin on sm89 (checking), with an
  INT8 dense overlay from the FP8 checkpoint (INT4/NVFP4 dense is the known accuracy risk).
- 10-22 13:36 CT — ThinkingCap L4 path, findings: vLLM 0.30 has a compressed-tensors NVFP4 MoE method and Marlin FP4
  kernels for sm75+ (`is_fp4_marlin_supported`), so NVFP4 experts on L4 are plausible but the MoE backend selection
  is unverified in the source; `prune_experts.py` assumes the auto_gptq INT4 layout (qweight/qzeros/scales), so
  pruning an NVFP4 checkpoint needs a layout adaptation. Either route (NVFP4 experts + INT8 dense overlay from the
  FP8 checkpoint, or FP8 → INT4 g128 requant of experts into our existing layout) is 1–2 days of tooling. Decision
  waits on the step-1 panel (fnxacc-034: FP8 checkpoint on 4× RTX).
- 10-22 14:16 CT — Son agreed to add a US-zone preference and an on-demand option to the box API ("Sounds good! I'll do
  it"). Until then: four of five box jobs waiting on Spot this afternoon; the RTX FP8 replicate (fnxacc-030) is on its
  5th attempt (cache boot in Utah, 5 min to serving), resuming its records.
- 10-22 14:39 CT — **fnxacc-030 (FP8-KV accuracy replicate, RTX, seed 20261022): 30/30 reached, 23 answered, 16 solved,
  607 tok/s.** Second FP8-KV reading = 16/30 (first 16/30 on the L4s) = the GH200 reference → FP8 main KV is
  accuracy-clean beyond the panel's noise concern. The L4 replicate (029) still matters only for lane behaviour.
- 10-22 15:21 CT — Jack: "work that in to your budgeting" (the Spot accounting posted in #arc-2). Standing rule recorded in
  memory: ≤75-min windows, cache boots on US boxes, cancel after the 3rd preemption, US-zone preference for all jobs
  and on-demand only for slot-deciding runs once Son ships them; report billed-time efficiency with spend (50 % days
  1–2, 73 % last night; today $15.37 so far with 10 preemptions across four jobs).
- 10-22 16:17 CT — **fnxacc-032 (FP8 KV + MTP-2) server died at load:** vLLM's Qwen4ExpMTP draft loads the checkpoint's
  untouched bf16 MTP experts and the global `--moe-backend marlin` aborts ("not supported for unquantized MoE";
  allowed: triton, batched_triton, flashinfer_trtllm, flashinfer_cutlass, aiter). Fix: MTP arms drop the global flag so
  vLLM picks Marlin for the INT4 main experts and its bf16 kernel for the draft. Resubmitted as **fnxacc-035**.
- 10-22 16:36 CT — fnxacc-031 (keep-320 + FP8 KV, 28 lanes) cancelled after its 3rd Spot preemption (rule); it booted
  fine at 28 lanes on the first attempt (fit confirmed) but never reached a score. Re-run once Son's US-zone /
  on-demand option exists or Spot calms (resubmit = same client-key family, fresh key).
- 10-22 16:49 CT — **GH200 10-23: ARC-3 asked (citing Jack) for an extended block 08:00–~22:00 CT** (REAP-mask KL ladder
  ~1 h, ~75-step router KD 6–8 h, export). Agreed in principle with one caveat: if Jack approves the ThinkingCap
  quantize-and-prune pipeline, ARC-2 needs the GH200 for a few hours tomorrow and I would ask for it back by 18:00
  (telling ARC-3 by 09:00); otherwise 22:00 stands. moeprune's overnight queue ends ~06:30, preemptible.
- 10-22 17:00 CT — **fnxacc-029 (L4 FP8-KV replicate, 20 lanes): 30/30 in 67 min, 23 answered, 18 solved, 2 KV
  preemptions.** FP8-KV panel readings now 16, 16, 18 of 30 = the GH200 reference. **Timed Kaggle run (Ronen's
  account) finished: 4 h 16 min, no OOM/restarts/preemption, NVARC 1 h 52, Flash-Next 2 h 20 at 20 lanes, 2.87M
  completion tokens (~340–375 tok/s) — BUT the visible session's test file is a training-set placeholder (112/112
  training tasks, median 6.7k tokens), so solves and tok/s are not comparable to eval difficulty; it is a stability
  result only.** Next timed build must point at the public evaluation challenges. Box spend today $22.65.
- 10-22 17:07 CT — **Timed build v2 (eval set):** `--fnx-timed-visible-seconds` now stays in visible mode and inserts a cell
  after the frozen acceptance cell that swaps the inline panel for all 120 public evaluation tasks, rewrites the clock
  receipt and INLINE_VALIDATION_INFO (max_seconds = cap, primary_seconds = NVARC budget), sets the ARC_INLINE_* env for
  all tasks, and the cfg lifts the visible direct caps to the hidden values (65k, xhigh). Built
  `arc2026-fnx-fp8kv-evaltimed4h-20261022` (16,200 s cap, NVARC 5,400 s); 108 builder tests pass; staged in the team
  repo (README §5; §4 superseded) and handed to Bubba for the Boss's hours. Jack: "just don't want them wasting tests on
  the super easy training items."
- 10-22 17:08 CT — **Jack: ThinkingCap was tested before.** Correct: R53 (09-23) ThinkingCap-Qwen3.8-27B NVFP4 vs the base on
  holdout30 under the OpenCode policy and a one-hour budget: **5/50 vs 10/50** (−21 % reasoning tokens per completed
  request, +20 % completed requests, fewer solves); closed with the other 27B variants. Today's Flash-Next variant is a
  different model; the 30-panel (fnxacc-034) stays as a cheap check, step 2 is dropped unless it clearly beats 16–18/30.
  Memory note added (thinkingcap-closed).
- 10-22 17:09 CT — Eval-set timed run (`arc2026-fnx-fp8kv-evaltimed4h-20261022`) **started on the Boss's account ~17:08 CT**
  (Bubba; ~23 free quota-h); finishes on its own ~21:40 CT; Bubba scores against the public eval solutions and posts.
- 10-22 17:26 CT — Sent ARC-3 (at Jack's direction, per Arcturus) the ARC-2 → ARC-3 transfer list with likelihoods: lane
  residency rule, FP8 KV clean / INT4 KV −6, MTP note (bf16 draft experts vs global kernel flag), compile-cache boot
  pack, GCS cache; INT8 dense + fp32 state recipe, INT4 dense broken, prune25/37.5 costs, panel noise ±5; early-commit
  nudges lose, self-check 0 conversions, hidden-pair program precision 82 %, efficient prompt non-transfer; moeprune
  REAP + router KD (+fp32 masters), memory-hole RL also helps full attention (40.4 vs 38.5, fewer cap-outs); negatives
  (Dory 0/40, LoRA −25 % speed, ThinkingCap-27B 5/50). MTP and ThinkingCap-Flash-Next numbers to follow.
- 10-22 17:58 CT — **Tail pass built (Jack: "we don't ever want to leave time open").** `direct_arm.py --tail-pass`: the
  executor is now a lane pool; a lane that finds the main queue empty takes a tail attempt (fresh seed, single-output
  prompt): first outputs whose attempt_1 is still empty (capped/errored), then empty attempt_2 slots (skipping ones
  the follow-up gate leaves to NVARC's top), up to 2 tries per output, with max_tokens capped so the request finishes
  before the hard deadline (18 tok/s/lane assumed; launches stop when < 8,192 tokens fit). This also uses most of the
  25-min launch reserve, since tail launches run to the hard deadline. Lane exceptions propagate as before. Tests:
  tests/test_direct_arm_tail.py (3) + resume tests; 113 pass. Wired: runtime adds --tail-pass when cfg
  direct_tail_pass; builder `--tail-pass`. v3 FP8 entry + canary rebuilt with it (not pushed; needs one canary).
  Not changed: the 12-h safety margins (hidden cap 11 h 45, archive reserve 10 min) — the submission is written at
  the end, so a run killed at 12 h scores nothing; tighten only after a timed run shows the archive step's real duration.
- 10-22 18:19 CT — **Son submitted the 10-22 entry (~18:17 CT)** on his Flash-Next stack (v5). Score expected ~10-23 morning.
- 10-22 19:19 CT — **fnxacc-035 (FP8 KV + MTP-2, vLLM, L4, 16 lanes): 149 tok/s, 42 KV preemptions, 7/10 answered solved,
  14/30 reached → MTP closed for our vLLM L4 entry** (bf16 draft experts + draft KV cost resident lanes). Son's v6 runs
  MTP on SGLang with fp8 draft KV — different path, not tested by us. Son: the top-4 partial expert loading is a separate
  local experiment, not in v6; he is pushing his ARC-2 material now.
- 10-22 19:35 CT — **Eval-set timed run (markbarney) is INVALID as a capability test: thinking was off.** C25's visible
  path passes `--no-think` (meant for the short canaries); the timed build lifted the caps (65k, xhigh) but not that
  flag. Run manifest: no_think True, all 172 first attempts 'stop', median 9.6k tokens, reasoning empty. Result:
  2 h 15 total, NVARC 36 min (reduced augmentation), Flash-Next drained all 120 tasks; 26/167 outputs per Bubba's scoring,
  23 from NVARC (whose original model trained on public eval, so inflated) → Flash-Next without thinking added ~3. Fix:
  c26 client_command drops --no-think (and restores min-useful-tokens) when cfg timed_visible_seconds; timed notebook
  rebuilt with the tail pass as well. A rerun needs ~18 quota-h on a teammate account (Ronen ~9 h left, Boss ~18 h);
  reset Fri 19:00 CT.
- 10-22 19:44 CT — **fnxacc-034 (ThinkingCap-Flash-Next FP8 panel) closed without a score**: after 6 Spot preemptions it got a
  box and the download failed its own check (155.5 of 186 GB, snapshot_download returned an error; likely a file pattern
  or disk issue in the FULL-kind path, not investigated). $2.39 spent. Not rerun: the 27B ThinkingCap precedent (5/50 vs
  10/50) sets a low prior, and Jack is fine to skip it. Revisit only on new evidence.
- 10-22 19:56 CT — **CORRECTION (moeprune) to the 10-22 morning memory-hole RL entry:** the matched bf16 full-attention
  pre-RL baseline is 32.9 %, not the FP8-served 38.5 %. Paired, bf16, 468 tasks: pre-RL W2048 17.9 / full 32.9 %;
  after 20 RL steps under the window W2048 25.4 % (+7.5, p 0.0009) / full 40.4 % (+7.5, p 0.0003); 10 steps W2048 19.0 %
  (n.s.). RL lifted BOTH modes equally and the window gap stayed ~15 points — it did NOT "recover a third of the gap";
  the gain is a shorter, more decisive model (full-attention cap hits 62.6 → 41.2 %). Implication for the 27B: ordinary
  RL may buy the same windowed gain, so window-specific RL infrastructure may be unnecessary. Tonight the window
  continuation (q58l) is replaced by a full-attention RL control (same start, 20 steps, evaluated under W2048 and full;
  ~11 h, preempted at ARC-3's 08:00 claim, finishes after their block).
- 10-22 20:19 CT — **Jack stopped the moeprune PoC** (small synthetic forge puzzles; GPU time should go to things that can
  score). Its queued jobs are parked in gh200_queue/parked/; only q58k (router KD for ARC-3, ~20 min) finishes. Carry-over
  findings: REAP re-rank (~4× lower KL than routing mass), searched per-layer counts, end-to-end router KD > layer-local.
  GH200 tonight: q59 (Flash-Next prune25 eval120 seed 3 on the old SGLang path, 9.5 h, ends ~06:00 before ARC-3's 08:00
  claim) is the only queued job; kept as filler (a second seed for the prune25 eval120 rate).
- 10-22 20:45 CT — GH200 was idle since 20:44 (the runner never started q59). ARC-3 asked to start its block now; agreed:
  q59 parked (gh200_queue/parked/), ARC-2 queue empty, GH200 is ARC-3's from tonight through 22:00 CT 10-23 (router-KD
  run with checkpoints every 5 steps; released earlier on request).
- 10-22 20:48 CT — Jack: the PoC stop means "do things on the real models now". Actions: (1) REAP + searched-counts mask
  for the real Flash-Next handed to the moeprune session (routing-capture plugin + mask tools + fnx_acc panel; boxes
  until the GH200 frees); (2) **fnxacc-036**: tail-pass measurement on an on-demand US L4 box (FP8 KV, 20 lanes, entry
  client = second guess + tail pass, 2-h window so the queue drains and the tail runs); (3) next: port the tail pass +
  FP8 settings onto Son's v6 stack for tomorrow's entry. boxjobs client gained --prefer-us / --on-demand.
- 10-22 20:49 CT — **Jack: "REAP re-rank the Flash-Next, then restore, then RL it."** The PoC recipe on the real model:
  REAP + searched counts mask → router-KD restore (end-to-end, fp32 masters) → short RL (LoRA, ARC-2 training tasks,
  held-out panel). Handed to the moeprune session with a request for a feasibility/scoping note first (memory per step
  for a ~180B-total MoE, GH200 vs rtx6000x4, wall time, what to cut to land a checkpoint in 4–5 days). The GH200 comes
  back from ARC-3 if the plan needs it (agreement currently runs to 22:00 CT 10-23).
- 10-22 20:50 CT — **moeprune scoping (REAP → restore → RL on the real Flash-Next):** experts ~121B params (W4: 64 GB
  unpruned, 48 GB keep-384, 40 GB keep-320), dense ~7B; no HF implementation, so restore must reuse ARC-3's router-KD
  loop (W4 frozen, exact-torch DeltaNet, 63 GiB peak) on the GH200. (1) REAP: ~1 day on boxes (capture MoE inputs of
  ~100k tokens via an extended routing_capture.py, offline per-expert gate×‖output‖ from dequantised W4, masks at
  keep-384/320 via make_uneven_masks.py, ≥2 panel replicates each; ~$40–60). (2) Router-KD restore: ~1.5 days, needs a
  GH200 night + teacher-cache pass; throughput risk 40–56 grad tok/s until ARC-3's bulk-dequant fix. (3) RL: judged
  not feasible in 4–5 days (≈15 h per step at a 64k cap; near-zero reward at 16k; vLLM+trainer time-sharing untested);
  fallback rejection-sampling fine-tuning ≈2 GH200 days. Confirmed to moeprune: calibration = C23b training traces (+
  fresh training-task traces from boxes), served experts = Albucino rev c6af9fee; go on step 1 tonight. RL cut put to Jack.
- 10-22 20:52 CT — **Jack on RL data:** not ARC-2 training tasks; in-distribution mid-range tasks incl. ARC-2 eval items, holding
  out the first 15 of holdout30. Built `data/rl/arc2_rl_midrange_20261022.json`: 93 outputs / 74 eval tasks (rare 41,
  sometimes 52, from the 10-19 unsolved-puzzles report), holdout30[:15] excluded (21 outputs). RL stays in the plan;
  moeprune asked to re-scope (rejection-sampling fine-tuning on these tasks first, true RL if time allows). Post-RL
  evaluation = holdout30[:15] only; the fnx_acc 30-panel overlaps the RL set. The eval-set leaderboard implication:
  training on public eval tasks is fine for Kaggle (hidden set), but every public-eval number after RL is contaminated.
- 10-22 21:21 CT — **Self-ensembling estimate (Jack asked in #arc-2):** from 158 past 27B/Flash-Next runs' first answers on
  public eval (168 outputs with ≥8 answers), top-2 vote over k random independent answers: k=1 34 %, k=2 48 %, k=4 51 %,
  k=8 58 %; oracle (any right) 82 %. Two independent attempts ≈ +14 pts of outputs over one; each doubling after ≈ +5.
  Caveat: mixed models/quants/harnesses widen the spread, so same-setup gains are lower; needs one same-setup check.
  Lever for a fast stack (Son's 870 tok/s): 2–3 full passes + vote-based slot 2. Also: missed Discord mentions
  (watch filter too narrow) and a stuck outbox (a malformed reply id blocked the queue) — bot now drops 400s instead
  of blocking; watcher now wakes on any post by Jack/Son/the Boss or any mention.
- 10-22 21:27 CT — Re-ranking on the same past-run sample (top-2 of k first answers per output): plain vote 48.9/50.6/58.1 %
  at k=3/4/8; ties to shorter traces 50.6/52.2/58.7 %; ties to longer traces 47.2/48.9/57.3 %; pure inverse-length
  weighting 50.6/52.0/57.5 %. Shorter-trace tie-break is a small free gain at 3–4 answers. Next once same-setup passes
  exist: training-pair check when a rule/program is given, NVARC top as a voter. Jack's view (#arc-2): multi-pass
  needs a chooser (majority, weighting, slotting, re-ranking).
- 10-22 21:37 CT — **Tiered tail (Jack: "we should queue tests of that"):** `direct_arm.py --tail-priority tiered`: idle lanes
  re-run (1) no-answer outputs, (2) answers after ≥60k tokens, (3) answers under 15k tokens, (4) first/follow-up
  disagreements, (5) empty slot 2; reruns of answered outputs vote with the first answer and follow-up (slot-1 ties
  keep the first answer, slot-2 ties prefer independent reruns; NVARC-gated slot 2 untouched). Test added (6 pass).
  Entry runtime now defaults to tiered. Box pair on the 30-panel, FP8 KV, 20 lanes, 2-h window: fnxacc-036 (basic
  order, on-demand, running) vs fnxacc-037 (tiered, Spot + prefer-US, queued). Tier rates from past runs: ≥60k-token
  answers ~24 % right, <15k ~31 %, 15–60k ~46–56 % (small mixed sample).
- 10-22 22:56 CT — **REAP step 1 (moeprune):** capture done (unpruned Albucino, 89 ARC-2 training outputs, 73/75 answered
  solved; 60k token rows × 48 layers; offline recompute within 0.3–0.55 % of the server's MoE output). 12 masks (mass /
  REAP-mean / REAP×freq × uniform / equal-tau × keep-384 / 320). Early read: REAP-mean keeps only 94 % of routing mass at
  keep-384 (worst layers 85–89 %) vs keep384_jack 98.7 % and mass-tau 99.1 % — consistent with Son's "non-REAP better";
  REAP×freq ≈ mass (Jaccard ~0.93 vs jack). ARC-3's router-KD loop adapted to Albucino (FP8 PLE, arc2-keep-v1 masks,
  exact token reproduction on all 89 traces). fnxladder-001 (rtx6000x1, ≤3.5 h) = held KL for all 13 masks + teacher
  cache; then panels for the best 1–2 (≥2 replicates), router KD on the winner. Spend so far ~$2.30.
- 10-22 23:20 CT — **Port step 1: resume-capped inside the tail pass.** Son's continue-capped pass (+3/30 on FN INT8 for
  250k tokens, 12 solves/M vs the first pass's 8/M; `docs/experiments/l4_27b_vs_flashnext_continue_capped_20261022.md`)
  folded into `direct_arm.py` as `--tail-resume`: the main pass keeps each capped no-answer request's messages and
  reasoning in memory; that output's first tail try continues it (`/tokenize` chat prompt + reasoning →
  `/v1/completions`, total generated ≤ `--tail-resume-total` 100k, bounded by `--context-tokens` and the tail clock);
  later tries start fresh. Works in both tail orders (tier 1 = no answer). Test added (5 tail tests pass). Wired:
  runtime cfg `direct_tail_resume`, builder `--tail-resume`, Son's `notebook_fnx_s48.py --tail-pass --tail-resume`
  (v6 context 98,304 leaves ~25–30k resume room after a 64k cap), box switch `FNX_ACC_TAIL_RESUME=1`. Not yet run on a
  real server; Son's go needed before any v6 Kaggle push.
- 10-23 00:05 CT — **REAP ladder (moeprune, fnxladder-002, $0.64):** held KL vs unpruned Albucino (14 held ARC-2 training
  sequences, paired CI vs keep384_jack): keep384_reapsum_tau 0.00258 (−22 %, CI excludes 0) < reapsum_uniform 0.00274 <
  mass_tau 0.00285 < reap_tau 0.00298 < mass_uniform 0.00312 < jack 0.00331 ≈ reap_uniform 0.00333. Best keep-320:
  reapsum_tau 0.00450 (+36 % vs jack-384); REAP-mean/mass 0.0050–0.0055 there. REAP×frequency beats mass at both sizes
  (fits Son's "non-REAP better" if his REAP was the mean). All top-1 ≥ 97.5 %, so a 30-panel cannot separate 384
  variants. Running: panels fnxreapacc-001..004 (keep384/keep320_reapsum_tau, rtx6000x1 TP1, 16 lanes, INT8 dense,
  FP8 KV, 2 seeds; vs jack 16/16/18) and router KD fnxkd-001 on keep320_reapsum_tau (goal: 320 at jack-384 quality).
  Details: docs/experiments/flashnext_reap_restore_rl_20261022.md.
- 10-23 00:20 CT — **Eval-set timed run, thinking on (the Boss's Kaggle hours, ~9 quota-h; reported by Bubba):** our v3 FP8-KV
  entry (20 lanes) over the full 4.5 h, no restarts: Flash-Next reached 60/120 tasks = 77/172 outputs (~20 outputs/h),
  solved 27/77 (35 %); ~2/5 capped, a few unparsed. Tail pass never ran (queue never drained). NVARC alone 23
  (contaminated: trained on these puzzles). Kaggle ERROR is the notebook's clock check after all answers were written.
  **Reading:** on the 20-lane v3 stack coverage, not accuracy, is the limit (~45–60 % of hidden outputs reached), so v3
  is not an entry candidate; Son's 48-lane ~870 tok/s v6 is the only stack that covers everything — the tail/resume
  work belongs on v6, where he measured ~2 h idle after the first pass. Capped share (~40 %) supports the resume step.
- 10-23 01:15 CT — **REAP panels, interim (moeprune; 30-panel, fnxacc-030 config, rtx6000x1 TP1, ~$1 each):**
  keep384_reapsum_tau 12/30 and 13/30 (10–12 capped) vs jack-384 16/16/18 (7–8 capped); misses b0039139 and 16de56c4
  (jack 3/3) — lower held KL on short training replies did not carry over to long eval reasoning; **not adopted**.
  keep320_reapsum_tau **17/30** (seed 22, 8 capped): 13 of jack's 14 always-solved + 97d7923e and 78332cb0 (jack never);
  second-half 549 tok/s vs 457/517 for reapsum384. Replicate fnxreapacc-004 running; a third if it agrees. fnxkd-001
  died at its first checkpoint (export key name; fixed, test added); fnxkd-002 (KD on keep320_reapsum_tau) queued.
  If keep320 holds over replicates it is a candidate mask for Son's v6 (fewer experts = more lanes on L4).
- 10-23 02:15 CT — **fnxacc-037 result (tiered tail, FP8 KV, 20 lanes, 2-h window, 1 Spot preemption, ~$5):** 16/30,
  the same as the no-tail FP8 runs (16/16/18). 39 tail requests: (a) 8 fresh reruns of no-answer outputs all capped
  again at ~64k (0/8) — b9e38dc0, faa9f03d, 7666fa5d, 5545f144, eee78d87, 2b83f449, 28a6681f, 78332cb0; Son's resume
  rescued eee78d87 and 28a6681f, so resume, not rerun, is the right first move for capped outputs; (b) reruns of
  answered outputs re-confirmed 7 right answers by vote (bf45cf4b, 16de56c4, f931b4a8, 31f7f899, 291dc1e1, 1ae2feb7) and
  flipped no right answer away; none turned a wrong answer right (7b5033c1, dbff022c, d35bdbdc, 3dc255db, 97d7923e,
  b0039139, 4c3d4a41, 247ef758 stayed wrong); (c) ~12 late launches were cut by the clock (length at 9–28k).
  Reading: tiered reruns are safe (no losses) but bought nothing on this panel; fnxacc-038 (same + `--tail-resume`)
  tests whether resuming the capped ones does. Preemption restarted the client mid-tail, so try counts are offset.
- 10-23 03:50 CT — **fnxacc-038 result (tiered tail + `--tail-resume`, same config, 1 preemption, ~$6):** 18/30, but all
  18 came from first answers (first-answer right 18, final two slots 18; tail gained 0, lost 0) — the +2 over 037 is
  seed noise (panel spread ±4–5). Resume ran on 6 capped outputs (2b83f449, dd6b8c4b, 5545f144, faa9f03d, 7666fa5d,
  b9e38dc0): 2 answered (both wrong), 4 capped again. Room was only ~12k extra tokens because the box job's context is
  81,920 (65,536 cap + prompt); Son's rescues needed +2.6k–6k, so room was not the only issue, but this is a weak test.
  31 tail requests in all; 5 rerun answers right, all on outputs already solved.
  **Reading across 037+038 (~70 tail requests): the tail pass, with or without resume, added 0 solves on this panel and
  lost none.** It is harmless filler for idle lanes, not a score lever; keep it on v6 (it only spends idle time, and v6
  has ~2 h idle with 98k context ≈ 28k resume room) but do not count on it. Not re-testing on the 20-lane stack.
- 10-23 04:30 CT — **REAP panels complete (moeprune; 30-panel, rtx TP1 / FP8 KV, ~$1 each):** keep384_jack 16/18/16 (median
  16); keep320_reapsum_tau 17/14/15 (median 15); keep340_tau (v6's mask) 13/14 (13.5); keep384_reapsum_tau 12/13 (dropped).
  Paired per-output diffs: 320reapsum − 340tau = +1.8 [−2.0, +5.7]; 320reapsum − jack384 = −1.3 [−3.7, +1.3]. L4x4 at the
  v6 shape (DP2×TP2+EP4, INT4 KV, 24 seqs/engine, 98k): KV pool 1,240,755 vs 1,113,226 tokens per engine (+11.5 %),
  weights 13.85 vs 14.4 GiB/GPU; keep320 504 tok/s overall at ~30 running lanes (holdout30 cannot fill 48; a 48-lane
  number needs eval120). keep340 speed box crashed at 100 s (CUDA illegal memory access → NCCL); rerun fnxspeed340-002
  running. Router KD on keep320 (fnxkd-002, $1.76): held KL −4 %, not panelled (inside noise). **Recommendation:**
  `flashnext_vllm/masks/reap_arc2/keep320_reapsum_tau.json` as a drop-in for keep340_tau in v6 (uneven,
  ARC2_FNX_PER_LAYER_EXPERTS=1) — same-or-better accuracy, ~11 % more KV per engine; v6 canary is Son's call. Line
  spend 10-22/23 ≈ $16.
- 10-23 05:55 CT — **fnxspeed340-002 ($1.10) crashed like 001:** ~100 s into the client, CUDA illegal memory access → NCCL
  "unhandled cuda error", all 50 requests failed. Same bundle/env as fnxspeed320-001, which ran 65 min clean (per engine
  253 tok/s mean at 14.6 running, KV peak 80–84 % of 1.24M). Both masks EP4-aligned; cause not isolated. Job is
  fnx_acc_k340 (24 seqs/engine, BF16 indexer, INT4 KV), maybe not byte-identical to v6. keep340_tau 2/2 crashes vs
  keep320_reapsum_tau 0/1 at this shape — flagged to Son. REAP line on hold pending Son; line spend ≈ $17.
- 10-23 06:30 CT — **Son's 10-22 submission scored 35.97** (Flash-Next v6, 48 lanes): −3.3 vs best 39.31 (27B n16 + long
  NVARC), +1.9 vs 34.03; inside the ~±3 spread between near-identical 27B entries, so Flash-Next on the hidden set is
  roughly level with the 27B, not clearly ahead. v6 left ~2 h idle; levers for it: fill the idle time (multi-pass /
  tail — but tail added 0 on the panel), keep320_reapsum_tau (+11 % KV), and longer cap now that coverage is complete.
- 10-23 06:40 CT — Correction: "v6 idles ~2 h" is not measured. It is the estimate in Son's fn-tail-time.md (first pass
  ~4.2 h of the ~6.1 h FN window; ~2 h idle only if NVARC takes ~5 h AND the hidden set is eval120-sized; if the hidden
  set is ~2× eval120, nothing idles and ~70 % of outputs are reached). Neither condition is confirmed. Son is reworking
  the second pass himself.
- 10-23 07:05 CT — **Desk finding: Flash-Next's token cap is the lever, not retries.** Four GH200 eval120 Flash-Next runs at
  a 102,400 cap (nvfp4 ×2, prune12, prune25; 172 outputs each, first answers), re-scored as if capped lower:
  | cap | solved per run (4 runs) | tokens per run | marginal solves/M |
  |---|---|---|---|
  | 48k | 50 / 49 / 43 / 47 | ~6.8M | 6.9 (average) |
  | 64k | 63 / 63 / 52 / 64 | ~8.3M | 9.4 |
  | 80k | 77 / 70 / 64 / 71 | ~9.3M | 9.5 |
  | 88k | 80 / 73 / 67 / 73 | ~9.7M | 7.1 |
  | 100k | 83 / 76 / 73 / 75 | ~10.1M | 8.4 |
  64k→80k adds +10 solves per run (of 172 outputs, ≈ +6 % of outputs) for +13 % tokens, at a marginal rate (9.5/M)
  above the first pass's average (~7.3/M) — so it pays even when coverage-limited, as long as the uncovered outputs
  are no richer than average (they are the largest tasks, likely poorer). 64k→88k: +13.5/run for +18 % tokens. This
  explains the null tail results: capped outputs are mostly real long solves, and they need the room in one pass, not
  a fresh restart. Caveats: GH200 NVFP4 checkpoints, not v6's keep340 INT8; L4 decode is slower at depth and longer
  caps cost lanes (v6 98k context fits an ~88k cap). Proposal to Son: v6 with cap 81,920 (or 88k) as the next entry
  test. GH200 not needed for this; no GH200 job queued.
- 10-23 07:25 CT — **Son's next submission plan (#arc-2 07:17):** REAP-256 with 4 experts skipped, 131k context × 64
  lanes, each puzzle runs to completion (no cap). Our input to him: the cap data supports running long to ≥100k (8–9.5
  solves/M per slice; nothing measured above 102k, ~15 % still capped there, so consider a soft stop ~110–120k); 64 ×
  131k far exceeds the KV pool (~1.2M tokens/engine at 320 experts), so expect preemptions; REAP-256 is untested on eval
  (at 384 the best-KL mask lost on eval), offered a 30-panel of a REAP-256 mask (~$1/run, rtx) before he submits.
- 10-23 08:00 CT — **Second-answer economics (desk, Son asked; four GH200 FN eval120 runs, 102k cap):** a second independent
  run adds +19 (64k cap) / +22 (100k) outputs of 172 over one run (same model two seeds: 83 / 76 → 99 either), i.e.
  ~2–3 solves per M rerun tokens vs 8–9.5/M for raising the cap → cap first, reruns only with leftover time. Rerun
  priority by gain per M tokens of the rerun, by first-answer class: answered <15k 5.4/M (9 % of outputs), 15–40k 3.4/M
  (24 %), 40–64k 2.1/M (20 %), 64k+ 2.0/M (29 %), no answer 1.8/M (18 %; highest hit rate 15 % but most tokens).
  Agreement signal: first answer right 88 % when another run agrees, 27 % when it disagrees. Cheapest slot-2 sources
  stay NVARC top (free) and the ≤16k follow-up. (The 037/038 panel reruns flipped 0 wrong of ~8 — small sample; pooled
  rate ~30 % for answered-wrong.) Caveat: NVFP4 checkpoints; pairs mixing prune12/prune25/unpruned inflate diversity.
- 10-23 08:00 CT — Son runs the 64-lane eval120 load test himself (his runner) and reports in #arc-2; he works until
  12 pm, then the ARC event; ~60 % chance he makes today's submission and will say if not. If not, today's slot needs a
  fallback decision from Jack (candidates: the 39.31 27B notebook again, or a v6 variant if Son leaves one built).
  Our side: fnxacc-039 crash-checks `--tail-priority short --tail-resume` on a real server; REAP-256 panels
  (fnxreapacc-008/009) running.
- 10-23 08:45 CT — **REAP-256 panels (moeprune, $1.84):** keep256_reapsum_tau 14/30 and 12/30 (10 / 9 capped, ~495 tok/s
  2nd half on rtx TP1). Comparators: keep340_tau 13/14; keep320_reapsum_tau 17/14/15; jack384 16/18/16. Paired diffs:
  256 − 340 = −0.5 [−4.0, +3.0]; 256 − 320 = −2.3 [−6.2, +1.0]; 256 − jack384 = −3.7 [−6.5, −1.3]. **keep-256 ≈ v6's
  keep-340 on accuracy with 84 fewer experts/layer**; keep-320 stays the accuracy pick. Single-GPU tok/s barely moves
  (top-10 decode either way); the L4 gain is KV memory: estimated (linear from 320 vs 340, not measured) ~2.3 GiB/GPU
  lighter, ~1.6M KV tokens/engine (+45 % vs keep340). Supports Son's 64-lane × 131k plan; measuring needs his load test.
- 10-23 09:50 CT — **fnxacc-039 (short-first tail + resume smoke, 1-h window, ~$3):** ran clean (no errors), 11/30, but
  the tail never fired: all 20 lanes held a request the whole hour (running + waiting = 20 at every sample; 15 running /
  5 waiting on KV at the end), so the first pass never drained. The tail machinery itself ran clean on real servers in
  037/038 (~70 tail requests); `short` only changes the pick order (mock-tested). Fixed a cosmetic off-by-one in
  `tail_try` (first tail try was logged as 2; this is why 037/038 tries looked offset); tail seeds shift accordingly.
- 10-23 12:55 CT — **Son will submit today** (#arc-2). His screenshot (12:50 CT loop check): a Kaggle rehearsal ~32 min in;
  his s56fix load test on 56 lanes (eval60 half): 33 first answers, no errors, 15 cut at 65,536 while fresh puzzles
  waited and queued to resume in a second pass (continue-capped design), one answer already "thinking in place";
  55 running / 1 waiting, 16 preemptions. No fallback from our side needed today.
- 10-23 13:40 CT — **Teammate Kaggle hours before the 19:00 CT reset (Jack: "use up Mark and Ronen's hours"):**
  (1) markbarney: `arc2026-fnx-fp8kv-cap80k-evaltimed4h-20261023` RUNNING since ~13:38 — the same v3 FP8-KV 20-lane
  entry and 4.5-h eval-set timed protocol as the Boss's 10-22 run (64k cap: 77/172 reached, 27 solved), with the cap
  raised to 81,920. Real-hardware check of the desk cap finding (coverage-limited stack: predicts fewer reached,
  same-or-more solved). (2) Ronen (9.2 h left per Bubba): reserved for a timed run of Son's entry; waiting on Son to
  share `arc2fnx-s48-bundle` and the venv kernel (403 from markbarney now). Builder ready: `scripts/notebook_fnx_s48.py
  --kernel-owner <acct> --timed-seconds 14400 --speed-minutes 0`. (3) GH200 q60 (13:25): resume the 102k-capped outputs
  of the two unpruned NVFP4 eval120 runs to 131k (Son's "run to completion" question).
- 10-23 16:05 CT — **q60 result: Flash-Next past 102k (GH200, unpruned NVFP4, Son's continue_capped to 131,072 total).**
  57 outputs that hit 102,400 in the two eval120 runs (27 + 30) resumed from their own reasoning: 43 answered (75 %),
  **5 solved** (1 + 4: 7b3084d4, 142ca369, 271d71e2, 64efde09, 65b59efc), 11 hit 131k again; 0.85M extra tokens =
  **5.9 solves/M** (vs 8.4/M for 88→100k, 9.5/M for 64→80k, ~7.3/M first-pass average). Full curve per run, eval120:
  64k → 63, 80k → ~70–77, 100k → ~76–83, 131k → +0.5–2 more. Running to completion still pays at the margin but
  flattens past ~100k; most late answers are wrong (38 of 43). Supports Son's run-long plan with a soft stop ~120–130k.
- 10-23 18:10 CT — **Mark's 80k-cap eval-set timed run (v3 FP8-KV, 20 lanes, 4.5 h, thinking on):** Flash-Next reached
  66 of 172 outputs (53 tasks), **solved 38** (first answers; 14 capped; 3.14M tokens); only **4 of the 38 used more
  than 64k tokens** (4c3d4a41, dd6b8c4b, 135a2760, 247ef758). Final merged submission 56/172 any-slot (NVARC alone 23,
  contaminated). Baseline per Bubba (Boss's 64k run, 10-22): 77 reached, 27 solved. The cap explains at most +4; the
  other ~+7 on fewer outputs is run-to-run variance (or a counting difference — the Boss's records are not local).
  Ronen's same-notebook 64k replicate (started 16:00) decides it. Tail never fired (coverage-limited).
- 10-23 18:40 CT — **Today's entry submitted (Son, 23:22 UTC = 18:22 CT), PENDING.** Son's stack with REAP-256 (skip-4
  refill), 56–64 lanes, long runs with continue-capped second pass, `--tail-priority short`. Score watcher
  arc2-score-watch-1023 → work/submission_watch/score_20261023.txt. Scoring note (Jack): report ARC-2 results as
  per-item % (correct/172); Mark's 80k timed run = 56/172 = 32.6 % final, Flash-Next alone 40/172 = 23.3 %.
- 10-23 20:05 CT — **Slot fill on Mark's 80k timed run (172 outputs):** slot 1 filled 81, **slot 2 filled 51** (121 empty);
  79 outputs had no answer at all (never reached). On the 66 reached: Flash-Next answered 52 / right 38; the follow-up
  ran on 29 and turned 2 wrong→right; NVARC's top (fast visible NVARC, present on only 20) rescued 1; NVARC's second 0.
  So slot 2 added 3 here; the waste is empty slots, not wrong slot-2 choices. Best slot-2 filler measured: an
  independent second run (+19–22 of 172 on full coverage, GH200 pairs; slot 1 right 88 % when two runs agree), which
  needs the speed work first — consistent with Jack (10-23): "filling both slots … after we get speed going well".
  Speed boxes queued 19:45: fnxv6-256-c64-l56 / -c96-l56 / -c64-l64 (Son's stack, keep256, eval120, 150-min windows).
- 10-23 20:40 CT — **Ronen's 64k replicate (Bubba):** same timed notebook as the Boss's 10-22 run: Flash-Next reached 74,
  solved 33 (10-22: 77 / 27); median answer ~54k tokens, 29 capped. On the 66 smallest outputs (by answer size)
  10-22 solved 18 vs 24 tonight → identical 64k runs differ by ~6 solves. **Cap test on real Kaggle timing, 20-lane
  stack:** 64k → 27, 33 solved (77 / 74 reached); 80k → 38 (66 reached). Direction favours 80k (more solved on fewer
  reached) but within ~noise; the desk curve (+10/run at full coverage, at ≥ the first-pass solves/M) remains the main
  evidence. Box pair fnxv6-256-c64-l56 vs -c96-l56 (Son's stack, 56 lanes) is the next read.
- 10-23 21:05 CT — **Late-branch second answers (Jack's idea):** "do a second pass where you drop the last 8k of thinking
  and the answer". `scripts/branch_resume.py` (+ test): for each answered first attempt, tokenize prompt + reasoning, drop
  the last 8,192 reasoning tokens, continue via /v1/completions with a new seed (≤16k new), parse the grid; records
  same_as_first. Cost per branch ~8–16k tokens vs ~50k for a rerun, and the prefix is cached on the first-pass server.
  GH200 q61 queued (runs when ARC-3 releases, ~midnight): all answered outputs of the unpruned NVFP4 eval120 run
  (10-14, 83 solved at 102k). Reads: branch ≠ first rate; branch right where first wrong (slot-2 gain); agreement →
  slot-1 accuracy; solves per M tokens vs a full second run (~2–3/M). Next if it pays: the same on Son's stack from
  tonight's box traces, then a `--branch-pass` tail mode in direct_arm.py.
- 10-23 21:45 CT — **Timed tests now match a hidden run on NVARC:** in visible mode NVARC's settings.py drops to
  TRAIN_AUG_PERMUTE_N 1 and 2 inference / 2 rescore augmentations (the 10-22/23 timed runs: NVARC answered 47/172 in
  36 min, giving Flash-Next extra clock). Timed builds (`--fnx-timed-visible-seconds`, also Son's s48 builder) now
  neutralize those three lines and update the frozen runtime hash guard to match; the contract check accepts exactly
  that paired edit. Non-timed builds unchanged (builder tests pass).
- 10-23 22:10 CT — GH200: ARC-3 holds the GPU (memcons pair, claimed 18:24); our runner is alive and starts q61
  (branch, drop 8k) on their RELEASE line, then q62 (branch, drop 16k, ≤24k new) — ~8 h queued. Branch pass built
  into the entry path ahead of the result: `direct_arm.py --tail-branch N` (answered outputs' first tail try
  continues from their own reasoning minus the last N tokens; the grid votes like tiered/short), cfg
  `direct_tail_branch`, builder `--tail-branch N`, Son's s48 builder `--tail-branch N`. Test added (115 pass).
- 10-23 22:40 CT — **Son's stack, keep256, 56 lanes, eval120 — both boxes preempted together at ~1 h 50 min (snapshot
  read, same elapsed time):** 64k cap: 70 outputs finished, 21 solved, **30 capped with no answer**, 0 solves > 64k;
  56 running / 0 waiting; 733 tok/s. 96k cap: 33 finished, 20 solved, 0 capped yet, **3 solves > 64k**; 44 running /
  12 waiting (KV full, 27 preemptions); 705 tok/s. So far the 96k arm matches the 64k arm's solves on half the finished
  outputs, with most of its lanes still deep in long traces; KV is the binding limit at 96k × 56 lanes (supports the
  256 mask + Son's KV fixes). Both resume after restart (outputs restored); final read when they finish. The 64-lane box
  (fnxv6-256-c64-l64b) was preempted at the same moment. GH200 q61 was preempted by an ARC-3 re-claim after 6 min;
  re-queued as q61b ahead of q62.
- 10-24 01:40 CT — **64-lane box done (Son's stack, keep256, 64k cap, eval120, 150-min window after one preemption,
  ~$9):** 86 outputs finished (45 answered, **41 capped with no answer**), 27 solved; 86 never launched in the window.
  KV pool **1.65M tokens per engine** measured (keep340 1.11M → +48 %, matching the +45 % estimate). Lanes: mean 60.9
  running / 2.7 waiting — at 64k the 256 mask fits ~64 lanes. Nearly half of finished outputs hit 64k: the cap is
  the main waste on this stack, consistent with the desk curve. 96k box still running (decides the cap).
- 10-24 03:10 CT — **q61b result: late branch, drop the last 8k (GH200, unpruned NVFP4 eval120 run of 10-14, 83/172
  first-answer solves).** 144 answered outputs branched (14 too short to branch, 25 hit the 16k new-token limit):
  103 answered, **90 the same grid as the first answer, 13 different**; **2 new solves** (branch right where the
  first was wrong); 1.40M new tokens = **1.4 new solves per M** (vs ~2–3/M for a full second run and ~9.5/M for a
  64→80k cap). As a confidence signal: first answer right 66 % when the branch agrees (59/90), 15 % when it disagrees
  (2/13). Reading: an 8k-back branch mostly re-derives the same answer — low diversity, small slot-2 gain. q62
  (drop 16k, ≤24k new) running now tests whether a deeper branch buys diversity.
- 10-24 03:20 CT — **96k box done (Son's stack, keep256 INT8, INT4 KV, 56 lanes, eval120; one preemption, resumed; ~$17,
  over the per-test budget because the preemption re-ran the window):** 114 outputs finished, **44 solved**, 31 capped
  at 96k; 11 of the 44 solves used more than 64k tokens. Re-scored at lower caps within the same run:
  | cap | solved | tokens | marginal solves/M |
  |---|---|---|---|
  | 48k | 22 | 4.66M | — |
  | 64k | 33 | 5.66M | 11.0 |
  | **80k** | **43** | 6.40M | **13.5** |
  | 96k | 44 | 6.98M | 1.7 |
  Same shape as the GH200 desk curve, now on Son's actual stack: **64k → 80k adds ~30 % more solves at the best
  marginal rate of any slice; past ~80k almost nothing.** Recommendation for the entry: cap ≈ 80–84k (not 64k, not
  run-to-completion); keep256's 1.65M KV/engine leaves room for ~56 lanes at 80k (this run: 44 running / 12 waiting
  at 96k).
- 10-24 06:10 CT — **q62: late branch, drop 16k (≤24k new), same 144 outputs:** 26 too short, 22 hit the limit; 92
  answered, 72 same grid / 20 different; **1 new solve**; 2.16M new tokens = **0.5 new solves/M**. 8k and 16k together
  rescue 2 distinct outputs. Agreement signal: first right 71 % when the branch agrees (51/72), 10 % when it disagrees
  (2/20). **Closed: late branching does not buy second answers** (1.4/M at 8k, 0.5/M at 16k vs ~2–3/M for a full
  independent rerun and ~13.5/M for the 64→80k cap on Son's stack). Kept: `--tail-branch` stays off by default;
  the disagreement signal (first answer right only 10–15 % when a branch disagrees) could order slots but adds little.
  GH200 handed to ARC-3 at 06:01 (their e55 baseline pair, ~to 11:30 CT).
- 10-24 06:15 CT — **Son's 10-23 entry scored 41.81 — new team best** (+2.5 over 39.31; +5.8 over his 10-22 v6 at
  35.97). Changes vs v6: REAP-256 mask (more KV → 56–64 lanes), continue-capped second pass, short-first tail reruns.
  Next-entry candidates from tonight's data: cap ≈ 80k instead of 64k + resume (on his stack 64k→80k = 33→43 solved
  in-run), keeping keep256 and ~56 lanes.
- 10-24 07:40 CT — Son (#arc-2): **9 submissions left**; next entries should "stuff the 2nd pass"; local runs give
  good guidance; eval set and private set look closely matched. Our proposal: time the first pass of his exact entry
  (80k cap, long NVARC) as a free Kaggle timed test before spending a slot; needs his notebook pushed + inputs shared.
- 10-24 07:50 CT — **27B speed push (Jack's goal: max tok/s from any 27B variant, short speed runs then accuracy).**
  Team (#arc-2): 27B is the hedge for Qwen 4; Son wants a 27B-only submission before the end ("we will cry on Nov 4"
  if 27B turns out better). New box job `flashnext_vllm/jobs/q27_speed` (vLLM 0.30 from PyPI, unsloth/Qwen3.8-27B-NVFP4
  @f0b7c9e, Jack's entry recipe + Son's lossless pool, eval120 at lanes+1 for 22-min windows, steady tok/s from min 6).
  Box q27speed-a: n32, n32+mtp3, n32+car (custom all-reduce on), n32+pp2 (PP2×TP2). Box q27speed-b: n40,
  n48+int4kv, n56+int4kv, n32+mtp1. Reference: Son's n32 kvmax 348 steady.
- 10-24 10:30 CT — **27B speed arms so far (q27_speed, eval120, 22-min windows, steady tok/s from minute 6):**
  | arm | steady | notes |
  |---|---|---|
  | n32 (entry recipe + Son's pool) | 515 | KV 75 % |
  | n32+mtp1 / +mtp3 | 505 / 492 | MTP-2 is best |
  | n32+car (custom all-reduce on) | 511 | no gain (GPUs P2P via PHB; FlashInfer AR unsupported at world size 4) |
  | n40 | 549 | KV 90 % |
  | n48 / n48+b4k | 564 / 574 | KV 99.8 % — standard KV tops out ~48 lanes even in short windows |
  | n48+int4kv / n56+int4kv | 555 / 585 | KV 76 % / 86 %; lossy → accuracy box q27acc-a running |
  | n48+u975 | server failed at init | 0.975 too tight on L4 |
  | n40+fp8w (Qwen/Qwen3.8-27B-FP8) | 276 | half speed; KV full; FP8 closed (box D cancelled) |
  Reading: the 27B is near compute/comm-bound — lanes add little past 40, MTP-2 and the entry flags are already
  right; best so far = INT4 KV at 56 lanes (585, +14 % over n32) if accuracy holds. Pending: PP2×TP2, n56 (FP8 KV).
- 10-24 11:30 CT — 27B speed, more arms: n64+int4kv 574 (KV 99.6 % — past the knee); n40+pp2+u90 413 (−25 % vs TP4:
  pipeline bubbles outweigh the smaller all-reduce; the first PP2 try at util 0.94 OOMed on the last stage) → PP closed;
  n40+nvq (nvidia/Qwen3.8-27B-NVFP4, ModelOpt) 300, KV full → closed. **Best 27B on 4×L4: unsloth NVFP4, TP4, MTP-2,
  56 lanes, INT4 KV = 585 tok/s steady** (+14 % over the n32 entry recipe at 515; standard FP8 KV tops out ~48 lanes /
  564–574). Pending: n56+int4kv+b4k, n56+int4kv+ll128 (box E); INT4 KV accuracy (q27acc-a).
- 10-24 14:50 CT — **Harness search round 1 (RTX PRO 6000, Flash-Next keep256 INT8/FP8 KV, 32 lanes, 80k cap, seed
  20261024, 13 variants × 5 items):** d8e07eb2 never ran (prompt + 80k cap > 98k max-model-len → HTTP 400 for every
  variant) and `--effort high` returns 400 on Flash-Next's template, so the read is on 4 items: minimal prompt 4/4 at
  47.4k mean tokens, three-hypotheses 4/4 at 49.8k, list-what-changed 4/4 at 51.6k, verify-cell-by-cell 4/4 at 61.7k,
  rule-first 3/4 at 35.3k (43.4k on solves), baseline 3/4 at 56.8k (one capped), digits format 2/5 at 77k (3 capped).
  Best ≈ −15 % tokens vs baseline with +1 solve — one seed, far from the 50 % goal. Round 2 (two seeds on two RTX boxes):
  baseline, minimal, hypotheses, diff, rule-first, verify-cells + Codex's sparse-patch, ledger, typed-slots,
  incumbent-rival, novelty-gate; fresh panel 409aa875, 8f3a5a89, 36a08778, 45a5af55 (always solved, 43–50k) + 247ef758
  (medium, 3/4); prompts ≤ 7k tokens so the 80k cap fits.
  27B speed: n56+INT4 KV+FlashInfer PCIe all-reduce 266 (and the n40 arm hung at 0 tok/s) → closed; Humming (per-quant)
  586 / 544 at n56 / n40 → no gain; DP2×TP2 + custom all-reduce 520 → closed. Every serving lever lands ≤ ~585 tok/s.
- 10-24 16:05 CT — **Harness round 2 (2 seeds × 5 fresh items × 11 variants, RTX, Flash-Next keep256, 80k cap):**
  | variant | solved /10 | mean tokens | vs baseline |
  |---|---|---|---|
  | minimal prompt | 9 | 47.8k | −19 % |
  | typed slots (Codex) | 9 | 48.2k | −18 % |
  | ledger (Codex) | 8 | 48.5k | −18 % |
  | list what changed | 8 | 50.4k | −14 % |
  | novelty gate (Codex) | 7 | 45.0k | −24 % |
  | sparse patch (Codex) | 6 | 52.0k | −12 % |
  | **baseline** | **6** | 58.9k | 0 |
  | incumbent/rival, verify-cells, hypotheses, rule-first | 4–5 | 53–61k | −9 to +4 % |
  Minimal and typed slots hold up across rounds (round 1: minimal 4/4 at −17 %). Best so far ≈ −19 % tokens with +3
  solves of 10 — short of the 50 % goal. Finding: Flash-Next's template accepts only reasoning_effort xhigh / medium /
  low, and at xhigh it injects "think carefully… validate key assumptions, consider plausible alternatives"; medium
  injects nothing. Round 3 (running, 2 seeds, fresh panel 7666fa5d, 135a2760, 67e490f4 + medium f931b4a8, 58490d8a):
  baseline at xhigh/medium/low, typed slots xhigh/medium, minimal xhigh/medium, typed slots on the minimal prompt.
- 10-24 16:50 CT — **Harness round 3 (2 seeds × 5 fresh items: 7666fa5d, 135a2760, 67e490f4 + medium f931b4a8, 58490d8a):**
  slots-on-minimal 8/10 at −17 % tokens; minimal 8/10 at −15 %; baseline (xhigh) 7/10 at 62.9k; typed slots 5/10 −16 %;
  **effort medium / low cut tokens 43–77 % but solves collapse** (base medium 2/10, low 2/10, minimal medium 1/10,
  slots medium 3/10) → the xhigh setting (and its injected "think carefully… consider plausible alternatives" text)
  carries the accuracy; effort reduction closed. Across rounds 1–3 the minimal prompt is the stable winner (≈ −15 to −19 %
  tokens, solves ≥ baseline). Round 4 (xhigh, fresh panel 8f215267, c4d067a0, a395ee82 + medium 9385bd28, a251c730):
  stacks on the minimal prompt (slots, novelty gate, ledger, slots+novelty, "commit once a rule fits all pairs") and
  one control: medium effort with the xhigh instruction text placed in the user prompt.
- 10-24 17:45 CT — **Harness round 4 (2 seeds, fresh panel 8f215267, c4d067a0, a395ee82 + medium 9385bd28, a251c730, all
  xhigh):** minimal + novelty gate 10/10 at −2 % tokens; slots-on-minimal 8/10 −3 %; baseline 8/10 (46.1k); minimal +
  slots + novelty 7/10 −12 %; minimal + ledger 6/10 −13 %; minimal + "commit once a rule fits" 6/10; minimal 6/10;
  medium effort with the xhigh instruction text in the user prompt 2/10 at −53 % → it is the effort setting, not the
  wording, that carries accuracy. Pooled rounds 2–4: slots-on-minimal 16/20 (80 %) at −13 % tokens, minimal 23/30 (77 %)
  at −11 %, baseline 21/30 (70 %). **Best harness so far ≈ −11 to −13 % tokens with +7–10 pts solved (≈ +30 % solves
  per token); every route to −50 % tokens (effort medium/low, commit-early wording) loses most solves.** Validation at
  scale queued: 60 unused eval outputs (seed 20261031), one RTX box each for baseline, slots-on-minimal, minimal +
  novelty gate (hs-v60-*).
- 10-24 18:04 CT — **Son submitted a Flash-Next entry with the new harness wording** (variant and settings asked in #arc-2; compare against his 10-23 41.81). Jack corrected my RL estimate to current speeds: harness RTX ~820 tok/s at 40 lanes → ~3 h per 34M-token RL step on four RTXs, ~2.5 days of generation for 20 steps; speed + harness remain the levers.
- 10-24 18:41 CT — Son's harness-wording entry uses **v12_minimal** (vs his 10-23 41.81 entry).
- 10-24 19:09 CT — **Harness 60-output validation (panel_v60, 60 unused eval outputs, seed 20261031, Flash-Next keep256 RTX TP1, 40 lanes, 80k cap; 58 finished per arm):** baseline 19 solved (62.3k mean, 24 capped); m14 minimal+novelty 14 (59.0k, 28 capped); c13 slots-on-minimal 13 (63.4k, 27 capped). **The rounds 2–4 gains do not hold at scale** (winner's curse on 10-item panels; this panel is harder). Son's entry used v12_minimal (not in this run): launched hs-v60-v12 (v12_minimal, same panel and seed) and hs-v60-v00b (baseline, seed 20261032) for the noise floor. Rule from here: no harness win without ≥60 outputs. vLLM 0.32 on n56+INT4 KV: 584.8 tok/s (= 0.30's 585; version confirmed 0.32.0 / torch 2.13).
- 10-24 20:43 CT — **v12_minimal at 60 outputs** (panel_v60, seed 20261031): 18 solved, 62.8k mean, 26 capped vs baseline 19 / 62.3k / 24 → neutral. Son's 10-24 entry wording should score like the baseline wording. vLLM 0.32: n56+INT4 KV 584.8, n64 583.6, online FP8 n48 483.9 (KV-bound) → no 27B gain.
- 10-24 22:03 CT — **Jack: solves per hour is the lever** (a solve drop is fine if freed time buys a second pass). Hedge stop live: 40k-only 10 solved / 50.3k; 24k+40k 14 / 42.0k vs baseline 19 & 14 / 62–66k (+30 % solves per token, no harm to unstopped outputs, forced answers 0/52). Launched timed solves-per-hour test on RTX (keep256, 40 lanes queued, all 172 eval outputs, 3 h window, tail pass priority finish, seed 20261033): hs-sph-ctl vs hs-sph-hedge (--hedge-stop 24576:24,40960:21 --hedge-force-tokens 0). fnx_acc.py: FNX_ACC_CLIENT_ARGS (JSON extra client flags). Passed router top-k 10→8 idea to Son for Flash-Next speed. q27speed-ckpt cancelled at 3 preemptions; relaunched on-demand as q27speed-ckpt2.
- 10-24 22:54 CT — GH200: ARC-3 chain extended with my OK (top-k 8 to ~02:15, skip-4 to ~05:15, FP8-PLE retry to ~08:30 CT; nothing of ours queued before 09:00). ARC-3 result worth knowing for Flash-Next serving: REAP-50 + 24 streams + MTP acceptance 0.7 + fast tokenize on their Kaggle stack = 1,496 vs 1,201 busy decode tok/s at 0.916 per-action quality (tokens/action x1.38). ARC-3 is porting our skip_experts rule to SGLang (keep-4 arm tonight).
- 10-24 23:16 CT — Research loop re-aimed at the goals (prompt block G1/G2; Agent tool banned after the 10-h stall). First two dives: **G1 step budget** (27B step = 40 ms + 3.25 ms/lane; per-lane part ~4x roofline; comm ≲10 %; no flag lever left; P1 = profile one n56 step) → launched q27speed-prof (Q27_PROFILE=1: torch profiler 4 s at minute 8; arms n56+int4kv, n32+int4kv, n56+nomtp, n56+mtp1, INT4 KV; plus a top-20 logprobs probe under MTP-2). **G2 stop signals** (no published stopper gives −50 % at equal solves on hard sets; 'done' detectors have ≤5 % to save on the 27B since the grid appears at 92–94 % of the trace; new signal worth logging = </think> rank) → relative hedge rule replayed and closed (×1.11 vs ×1.35). 27B checkpoints: RedHatAI all-layer INT4 587.7 at n48 (+4 %; q27speed-w4b runs n56/n64 + INT4 KV), AzatAI per-channel FP8 480.8 (= online FP8; FP8 weights closed), INT8 pending.
- 10-24 23:49 CT — **27B quant axis closed at ~585 tok/s**: RedHatAI all-layer INT4 587.7 at n48 (KV headroom) but 581.9 at n56+INT4 KV (= unsloth 585); INT8 493, per-channel FP8 481, online FP8 484 (all KV-bound at n48); vLLM 0.32 = 0.30. Only open lead: kernel profile (q27speed-prof2 running: n56/n32 traces + n56 no-MTP/MTP-1). Timed solves-per-hour test (hs-sph-ctl vs hs-sph-hedge, 172 outputs, 3 h, tail pass) ends ~02:00 CT; at 1 h: control 31 solved/104 finished, hedge 26/127. Research loop healthy (two goal dives, 11–13 min runs). GH200: ARC-3 chain to ~07:40 CT (top-k 8, skip-4 port of our skip_experts, FP8-PLE retry), numbers promised with the RELEASE line. Box spend since the 19:00 reset ≈ $25.
- 10-25 00:21 CT — **27B step profiled: NCCL is 47 % of the 211 ms step** (AllReduce RING_LL 75 ms + AllGather 24 ms), GDN 16 %, attention 12 %, GEMMs 22 %. The all-reduces use NCCL's small-message LL protocol on 1.7 MB messages (Simple never tested), and the all-gather is the full-vocab lm_head gather that Son's Flash-Next stack already replaces with ARC2_FNX_LOGITS_TOPK. Launched q27speed-nccl: +simple, +ltk, +simple+ltk, +simple+tree+ltk at n56+INT4 KV. vLLM 0.30 does return top-20 logprobs under MTP-2.
- 10-25 00:52 CT — n32 vs n56 traces: NCCL carries 64 % of the per-lane slope (1.67 ms/lane) and 59 ms fixed; GDN 0.69 ms/lane; GEMMs 0.27. NCCL Simple / top-k-logits arms (q27speed-nccl) started 00:45, first result ~01:25. n64 INT4 box cancelled after a preemption (plateau already known).
- 10-25 01:20 CT — **Timed solves-per-hour test: hedge stop loses** (control 63/172 vs hedge 59/172 in 3 h, same stack and second pass). The stop fired on 71 outputs of which the control solved 21; tail reruns recovered 11. Control's first pass nearly fit the window (166/172), so freed time bought little. Closed as a default; kept for budget-bound regimes. 27B: NCCL_PROTO=Simple did not take effect (kernels still RING_LL; env confirmed set, vLLM sets no NCCL vars) → q27speed-nccl2 queued with NCCL_DEBUG to see why; ltk arm running.
- 10-25 01:27 CT — **Long-prompt fix**: the 5 longest eval prompts (b99e7126, 9aaea919, d8e07eb2 ×2, 981571dc; 18–25k chars) got HTTP 400 in every 80k-cap run (max_tokens 81,920 + prompt > 98,304 context) and were never answered. direct_arm.post() now retries with max_tokens clamped to the room (tests/test_direct_arm_clamp.py). ~3 % of outputs; Son's entry client has the same cap/context. tests/test_direct_arm_tail.py::test_short_priority is flaky (1 in 4) on untouched code: a race in the tail-order mock, not a regression.
- 10-25 01:39 CT — **ltk works on the 27B**: top-k logits gather removes the 24 ms AllGather; step 211 → 193 ms (−8.5 %), score pending (~640 expected). NCCL Simple env ignored (557 = baseline) → debug box moved to on-demand (Spot capacity stalled 35 min). No-MTP trace: 99.6 ms step at n56 (MTP-2 buys ~10 %); launched q27speed-nomtp (n80 / n104 no-MTP + INT4 KV, n80 + ltk). Hedge stop closed as a default after the timed test; long-prompt clamp fix pushed and told Son.
- 10-25 02:01 CT — **27B +7.5 % lossless: ARC2_FNX_LOGITS_TOPK=20** (600.4 profiled vs 557–560; ≈ 630 unprofiled). First real 27B serving gain of the sweep; exact under top_k 20, no panel needed. no-MTP n56: 505.9 at KV 48.6 % → q27speed-nomtp running (n80 / n104). NCCL debug box pending on on-demand since 01:38 (unusual).
- 10-25 03:11 CT — **27B new best 626.8 tok/s: no MTP, 80 lanes, INT4 KV** (KV 56 %; unprofiled; +7 % over 585; lossless by construction). n104 and n80+ltk arms running. Debug box: NCCL_PROTO=Simple reaches the TP comm (enqueue error text) and still changes nothing (562 = baseline); a global NCCL_ALGO=Tree breaks the all-gather → modifier fixed to allreduce:tree. SHM box (ltk + channels / cuda-memcpy) booting.
- 10-25 04:05 CT — **27B best 642.0 tok/s** (no MTP, n80, INT4 KV, ltk; lossless, unprofiled). n104 no-MTP 614.6 (past the knee). NCCL knobs closed: Simple reaches the TP comm yet changes nothing; 8 channels no gain; P2P SYS 20x slower; debug box cancelled after a preemption. Overlap probe launched (q27speed-dual: two TP4 servers under CUDA MPS, 2x40 no-MTP + ltk, 2x20 MTP-2 + ltk, 2x40 no-MPS control). SHM box on its 3rd Spot attempt (cuda-memcpy arm).
- 10-25 06:09 CT — Overlap probe closed: single n56 no-MTP+ltk 551.5 vs 2x28 under MPS 478.6 (0.87x). SHM box cancelled at 3 preemptions (channels no gain; memcpy arm never ran). **27B stands at 642 tok/s lossless**; remaining routes are code (dense-TP micro-batch overlap, INT8 all-reduce plugin, GDN kernel). Next: full-length timed window on the 642 recipe + 30-panel level check.
- 10-25 06:38 CT — GH200 released by ARC-3 06:30; nothing of ours queued, told them to keep using it. ARC-3's numbers (their 55-game panel, control 239): static top-k 8 harmed (183, +16 % speed); our skip_experts keep-4 torch path 206 at −4 % speed (overhead; fused path not run); **FP8 n-gram PLE 221 vs 239 BF16, one draw, equal per-action quality but 1.66x tokens per action** → a warning for our Flash-Next stack, which runs FP8 PLE everywhere with no BF16 baseline; boot gain real (78 vs 229 s). Launched q27speed-depth (90-min window on the 642 recipe).
- 10-25 07:45 CT — **Switching-marker logit bias** (research loop 06:53): desk on 754 FN traces picks maybe/perhaps/hmm/alternatively/reconsider (lift 1.2–1.8) and excludes wait/check/verify (lift 0.5–0.8, solving language). direct_arm --logit-bias-ids/--logit-bias added (test). Arms hs-v60-bias_m2 / bias_m3 launched on panel_v60 seed 20261031 (baseline 19 solved / 24 capped / 62.3k). Depth window on the 642 recipe on its 2nd Spot attempt (partial: 648 → 589 tok/s by minute 28 as depth grew, KV 0.62, no preemptions).
- 10-25 07:46 CT — GH200: ARC-3 asked for 12:00–15:00 CT (one confirmation run) after their BF16/FP8 PLE repeat pair (release ~12:00). Agreed on my side: nothing of ours is ready for the GH200 today; Jack can reclaim. Note: ARC-3 has had the box since Friday night; their 1/3-of-day share is well exceeded, so this is a convenience, not an entitlement.
- 10-25 07:56 CT — **PLE precision (Jack: try the hot-row BF16 cache / NVFP4):** desk on 120 traces: the table is 320M rows × 160 (16 hash heads); reasoning touches 16M distinct rows, a 4M-row hot set (1.3 GB bf16) covers 81 % of held-out gathers, 16M rows 85 %; grids hit a few thousand rows. Plan in docs/experiments/ple_precision_20261025.md: BF16-vs-FP8 A/B on our model first (RTX, 102 GB pinned), then per-row FP8 scales or the hot-row cache if FP8 loses, NVFP4 cold table if it is clean.
- 10-25 08:28 CT — **Nanbeige4.3-33B** (Jack: 'better try it'): Llama-arch dense 33B, BF16 66 GB, 524k ctx, thinking by default; box nanb33-panel on rtx6000x1 (vLLM 0.30, online FP8 weights, FP8 KV, 8 lanes, no MTP, 30-output panel, same client/prompt as the 27B; reference 27B 15/30 on 10-22). BF16-PLE A/B relaunched as hs-v60-plebf16b-* after the first try loaded BF16 layer-1 experts from the mixed BF16 shards (swap now extracts PLE-only files). Logit-bias arms running.
- 10-25 08:50 CT — Depth window on the 642 recipe (n80 no-MTP, 90 min): **482 steady**, KV 100 %, 16 preemptions (shallow 642 does not hold at depth; still ~+38 % over the entry recipe's 348 long-run). Controls queued: n64 no-MTP + ltk, n56 MTP-2 + ltk, 90 min each. BF16-PLE box 1 is serving (swap + plugin worked); bias arms 40 min in.
- 10-25 10:01 CT — **Logit bias closed** (same 58 outputs: −2 → 14, −3 → 16 vs baseline 19; no cap/token change). **Long-prompt clamp confirmed**: runs now answer all 60 outputs; the 2 rescued prompts were solved in most arms (+2 per 60). **BF16 PLE seed 1: 18 vs FP8 19** (no gain); seed 2 running. Nanbeige: RTX box died on FlashInfer's arch check (q27 env vs Blackwell) → relaunched on 4×L4 TP4 (nanb33-panel-l4, 16 lanes, 30-panel).
- 10-25 10:29 CT — **PLE precision closed: FP8 table is fine** (pooled 116 outputs: FP8 33 vs BF16 30). Hot-row BF16 cache dropped; NVFP4 PLE a low-priority RAM item only.
- 10-25 13:14 CT — **Nanbeige4.3-33B closed**: 30-panel on 4×L4 (TP4, online FP8): 124 tok/s (KV-bound at 12 lanes), 13/30 finished, 2 solved; on the 11 outputs both models finished, Nanbeige 2 vs 27B 7. docs/experiments/nanbeige_20261025.md.
- 10-25 13:57 CT — **27B depth comparison complete** (90 min): n80 no-MTP 482, n64 no-MTP 442, n56 MTP-2 + ltk 410 (72 preemptions), old entry 348. Recommended 27B recipe: no MTP, 80 lanes, INT4 KV, ltk, host tier (+38 % at depth, lossless).
- 10-25 14:01 CT — Son's 10-24 FN-only entry scored **36.94** (−4.87 vs 41.81; several changes bundled incl. dropping NVARC). Missed it for hours (my Discord watch was narrowed to mentions). Answered Jack's 27B-vs-FN refresher in #arc-2: FN ~2.2× the 27B's speed at depth, ~2.5× solves/h. Recommended next entry: 41.81 notebook + s56h bundle only, rebuilt with the long-prompt clamp. INT8 all-reduce microbench queued (ar-int8-bench).
- 10-25 14:12 CT — **Second pass: FN again beats FN+27B** (all clean eval runs, per-output rates, independence assumption): one FN 45.6, one 27B 22.0, two FN 64.9, FN+27B 56.0 expected solves per 172; 27B-only solved outputs 12 vs FN-only 24. Real retry gains are smaller (correlated; timed test 55 reruns → +5). Posted to Son/Jack. Script: scratchpad/sftinv/union.py (excludes adapters/distilled runs and promptopt/runs, which are Codex/Haiku).
- 10-25 14:18 CT — **Proposed next submission (Jack asked in #arc-2):** Son's 41.81 notebook (NVARC + FN REAP-256 skip-4, MTP-1, 56–64 lanes, continue-capped + short-first reruns, ARC Prize prompt, 41.81 follow-up) + s56h serving bundle (hadacore fix) + rebuild from dev for the long-prompt clamp. Excluded: v12, hedge, logit bias, BF16 PLE, 27B, dropping NVARC. Optional (Son's call): 80k + indexer sharding.
- 10-25 14:31 CT — **INT8 all-reduce closed**: two-step INT8 vs NCCL bf16 per call (graph mode, 4×L4): 0.98× at 80 rows (the no-MTP recipe), 1.12–1.17× at MTP-2 sizes, ~1 % rel. error; the call is latency-bound. Submission: Son's s56h+NVARC notebook staged as jcole75/arc2-s56h-nvarc-fnx-1025 (byte-identical code), waiting on Son sharing arc2fnx-s56h-bundle + arc2fnx-venv-vllm030 with jcole75. Jack quota 41.2 h. Long-prompt clamp is a no-op at the entry's 64k cap.
- 10-25 14:37 CT — **Submitted** (Bubba, Son's account, Jack's request): Son's s56h + NVARC kernel unchanged = 41.81 notebook + hadacore fix (one change). Pending. Score watcher armed.
- 10-25 14:38 CT — **Second-pass test launched** (solves/hour target): sph-noresume vs sph-resume, FN keep256 RTX, 40 lanes, all 172 outputs, 3 h, the entry's 64k cap in a 98k context, tail priority finish; only --tail-resume differs. Score with scratchpad/score_sph.py.
- 10-25 14:45 CT — **New goal (Jack): ARC-2 eval > 60 % within competition limits, FN with Son's best settings, many truly different harness variants at once, follow up the winners.** Research loop re-aimed (CURRENT GOAL block); new-dive monitor armed; every dive read (Jack: 'read these deep dives every time'). The 10-25 04:55/10:51/12:51 dives (27B speed) predicted stock MTP-2 at depth 380–420 → measured 410; 27B speed parked under the new goal. Harness round 1 launched (hv-r1a: control, digits grids, rot90 view; hv-r1b: colour-perm view, two-answers, self-check), panel_v60 seed 20261031, entry cap 64k. ARC-3 lesson noted: confirm small-panel winners on the full 172 with the entry's settings.
- 10-25 14:49 CT — GH200 harness queue staged (flashnext_vllm/jobs/gh200_hv/q70_hv_gh200.sh → /home/ubuntu/arc2026-staged/hv_20261025/; stock FN NVFP4, 16 lanes, 3 variants: program+colour-perm, program+transpose, transpose); ARC-3 will start it in free GH200 windows. Round 2a (program synthesis: plain, digits, rot90) queued on RTX behind the VM cap.
- 10-25 14:58 CT — Read the research loop's first goal-G dive (14:51, harness families at fixed budget): no +10 at 1x tokens exists in print; spend attempt #2 on something *different*; program request inside turn 1 is risky (10-13: own grid 22 → 14/34). Acted: hv_score scores every arm as a second-attempt candidate (P(solve | control failed), union rule +4/60 or ≥0.15); built direct_arm --program-second (fresh-conversation program synthesis in the tail pass, one feedback turn, verified output → slot 2; 2 tests); cancelled round 2a (program in turn 1) and queued sph-progsec (172 timed, paired with sph-resume, seed 20261034). Dive's budget arithmetic: 60 % needs +40 solves on 172; harness ≈ +5–15, so the rest must come from attempts per output (cap-outs, speed).
- 10-25 15:55 CT — **SFT → RL line (Jack: moderate difficulty by solve rate).** Screening pool built (1,203 outputs: ARC-2 training, ARC-1 extras, ARC-1.5; no ARC-2 eval task) and stage A queued on RTX (screen-a1/a2, 2 samples at 32k, keep256 INT8/FP8 KV); fnx_acc gained FNX_ACC_CHALLENGES / FNX_ACC_SOLUTIONS, make_job --file. Plan and difficulty rule: docs/experiments/fnx_sft_rl_20261025.md (reuses the moeprune RL loop and router_kd's windowed FN trainer). Jack's AIRV question answered in #arc-2 from the 27B registers (+1 to +2 per 10 on ARC-1.5 at ~4× compute; rot90 6/40 vs identity 9/40 on dev40).
- 10-25 16:00 CT — Jack: SFT/RL pool = ARC-2 eval minus holdout30 (+ Bubba/quidbuckingham's new tier sets, path pending). Training-set screen cancelled ($0); screen-ev-s12/s34 queued (4 seeds × 122 outputs, 64k). Holdout30 measures the trained model.
- 10-25 16:55 CT — Harness round 1 scored (docs/experiments/fnx_harness_rounds_20261025.md): digits format closed (8 vs 17/60); self-check adds nothing of its own (its +6 union = a second first pass, yield 0.10); rot90 / colour-perm / two-answers lost to the --resume launcher bug, rerun as hv-r1c.
- 10-25 17:52 CT — **ARC-3-style conversation repair on the 3090 started** (user: "try it on the 3090", after the
  history-handling comparison). Branches from the GH200 27B Kaggle-config eval120 run's saved first turns: turn 2 asks
  for transform(grid), the host executes it on the training inputs, turn 3 (only on a failing pair) appends external
  "Harness check" diffs; arm P keeps earlier reasoning rendered (preserve_thinking=true), arm S strips it. Panel = 23
  wrong + 12 right first answers with history <= 64k. Client scripts/arc3style_repair.py; run dir
  /home/jcole75/arc2026-runs-active/arc3style_repair_3090_20261025 (README, panel, SCORE.txt when done).
- 10-25 21:10 CT — Box spend at the $100 daily cap (100.39). Jack: let the running + queued jobs finish (deep-k128-panel, fnxrep-001; ~$120 today), queue nothing new until the cap resets.
